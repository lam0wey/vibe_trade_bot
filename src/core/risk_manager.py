from dataclasses import dataclass
from datetime import datetime, timezone

from src.core.models import OrderBook, Position, Side


@dataclass
class RiskConfig:
    max_daily_loss_pct: float = 2.0
    max_position_pct: float = 25.0
    max_spread_pct: float = 0.15
    stop_loss_pct: float = 6.00
    take_profit_pct: float = 4.00
    trailing_activation_pct: float = 0.90
    trailing_distance_pct: float = 0.40
    breakeven_activation_pct: float = 0.0
    commission_roundtrip_pct: float = 0.10
    roi_schedule: tuple[tuple[float, float], ...] = ()
    cooldown_seconds: float = 300.0
    min_trade_cooldown_seconds: float = 60.0
    max_hold_seconds: float = 86400.0
    long_only: bool = True
    cash_sweep_enabled: bool = True
    cash_sweep_ticker: str = "TMON"
    sweep_min_rub: float = 5000.0
    sweep_buffer_rub: float = 100.0
    sweep_buffer_pct: float = 15.0
    sweep_cooldown_sec: float = 600.0


class RiskManager:
    """Контроль рисков для скальпинга: kill-switch, фильтр спреда, cooldown, размер позиции, SL/TP."""

    CASH_EQUIVALENTS = {"TMON", "LQDT"}

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        self.kill_switch_active = False
        self._last_loss_time: dict[str, datetime] = {}
        self._last_trade_time: dict[str, datetime] = {}
        self._last_sweep_time: datetime | None = None
        self._current_day = None
        self._day_start_equity: float | None = None

    def adjust_day_start_equity(self, cash_flow: float) -> None:
        """Корректирует базу дневного расчёта при внешнем пополнении/выводе, чтобы не срабатывал ложный kill-switch."""
        if self._day_start_equity is not None and cash_flow != 0.0:
            self._day_start_equity = max(0.0, self._day_start_equity + cash_flow)

    def should_sweep(
        self,
        free_rub: float,
        equity: float,
        reserved_cash: float = 0.0,
        now: datetime | None = None,
    ) -> float:
        if not self.config.cash_sweep_enabled:
            return 0.0
        current_time = now or datetime.now(timezone.utc)
        if self._last_sweep_time is not None:
            elapsed = (current_time - self._last_sweep_time).total_seconds()
            if elapsed < self.config.sweep_cooldown_sec:
                return 0.0
        op_buffer = max(self.config.sweep_buffer_rub, max(0.0, equity) * (self.config.sweep_buffer_pct / 100.0))
        sweepable = free_rub - reserved_cash - op_buffer
        if sweepable < self.config.sweep_min_rub:
            return 0.0
        return sweepable

    def register_sweep(self, now: datetime | None = None) -> None:
        """Фиксирует время успешной парковки кэша для отсчёта cooldown."""
        self._last_sweep_time = now or datetime.now(timezone.utc)

    def reset_day_baseline(self, equity: float, now: datetime | None = None) -> None:
        """Синхронизирует базу дневного убытка с реальным балансом счёта при первом sync_account."""
        current_time = now or datetime.now(timezone.utc)
        self._current_day = current_time.date()
        self._day_start_equity = max(0.0, equity)
        self.kill_switch_active = False

    def reset_kill_switch(self) -> None:
        self.kill_switch_active = False
        self._day_start_equity = None

    def register_trade_result(self, ticker: str, net_pnl: float, closed_at: datetime | None = None) -> None:
        ts = closed_at or datetime.now(timezone.utc)
        self._last_trade_time[ticker] = ts
        if net_pnl < 0:
            self._last_loss_time[ticker] = ts

    def can_open(
        self,
        ticker: str,
        orderbook: OrderBook,
        equity: float,
        initial_balance: float,
        now: datetime | None = None,
    ) -> tuple[bool, str]:
        current_time = now or orderbook.timestamp or datetime.now(timezone.utc)
        day = current_time.date()
        if self._current_day is None:
            self._current_day = day
            self._day_start_equity = initial_balance if initial_balance > 0 else equity
        elif day != self._current_day:
            self._current_day = day
            self._day_start_equity = equity
            self.kill_switch_active = False

        base_eq = self._day_start_equity or initial_balance
        if base_eq > 0:
            loss_pct = ((base_eq - equity) / base_eq) * 100.0
            if loss_pct >= self.config.max_daily_loss_pct:
                self.kill_switch_active = True

        if self.kill_switch_active:
            return False, f"daily_loss kill-switch active (>{self.config.max_daily_loss_pct}%)"

        if orderbook.best_bid <= 0 or orderbook.best_ask <= 0:
            return False, "empty_orderbook"

        if orderbook.spread_pct > self.config.max_spread_pct:
            return False, f"wide_spread ({orderbook.spread_pct:.3f}% > {self.config.max_spread_pct:.3f}%)"

        last_loss = self._last_loss_time.get(ticker)
        if last_loss is not None:
            elapsed = (current_time - last_loss).total_seconds()
            if elapsed < self.config.cooldown_seconds:
                return False, f"cooldown ({elapsed:.1f}s < {self.config.cooldown_seconds:.1f}s)"

        last_trade = self._last_trade_time.get(ticker)
        if last_trade is not None:
            elapsed_t = (current_time - last_trade).total_seconds()
            if elapsed_t < self.config.min_trade_cooldown_seconds:
                return False, f"trade_cooldown ({elapsed_t:.1f}s < {self.config.min_trade_cooldown_seconds:.1f}s)"

        return True, "ok"

    def is_cash_equivalent(self, ticker: str) -> bool:
        return ticker.upper() in self.CASH_EQUIVALENTS

    def calculate_lots(self, equity: float, price: float, lot_size: int) -> int:
        if equity <= 0 or price <= 0 or lot_size <= 0:
            return 0
        max_notional = equity * (self.config.max_position_pct / 100.0)
        lot_cost = price * lot_size
        lots = int(max_notional // lot_cost)
        return max(0, lots)

    def compute_sl_tp(self, side: Side, entry_price: float) -> tuple[float, float]:
        sl_mult = self.config.stop_loss_pct / 100.0
        tp_mult = self.config.take_profit_pct / 100.0
        if side == Side.LONG:
            return round(entry_price * (1.0 - sl_mult), 4), round(entry_price * (1.0 + tp_mult), 4)
        return round(entry_price * (1.0 + sl_mult), 4), round(entry_price * (1.0 - tp_mult), 4)

    def check_exit(
        self,
        position: Position,
        orderbook: OrderBook,
        now: datetime | None = None,
    ) -> str | None:
        mark_price = orderbook.best_bid if position.side == Side.LONG else orderbook.best_ask
        if mark_price <= 0:
            return None

        # 1. Breakeven Guard (перенос стопа в безубыток + 2 комиссии при выходе в небольшой плюс)
        if self.config.breakeven_activation_pct > 0:
            be_act = self.config.breakeven_activation_pct / 100.0
            be_offset = self.config.commission_roundtrip_pct / 100.0
            if position.side == Side.LONG and mark_price >= position.entry_price * (1.0 + be_act):
                be_sl = round(position.entry_price * (1.0 + be_offset), 4)
                if position.stop_loss_price is None or be_sl > position.stop_loss_price:
                    position.stop_loss_price = be_sl
            elif position.side == Side.SHORT and mark_price <= position.entry_price * (1.0 - be_act):
                be_sl = round(position.entry_price * (1.0 - be_offset), 4)
                if position.stop_loss_price is None or be_sl < position.stop_loss_price:
                    position.stop_loss_price = be_sl

        # 2. Обновление трейлинг-стопа при выходе позиции в достаточный плюс
        if self.config.trailing_activation_pct > 0 and self.config.trailing_distance_pct > 0:
            act_mult = self.config.trailing_activation_pct / 100.0
            dist_mult = self.config.trailing_distance_pct / 100.0
            if position.side == Side.LONG:
                if mark_price >= position.entry_price * (1.0 + act_mult):
                    new_sl = round(mark_price * (1.0 - dist_mult), 4)
                    if position.stop_loss_price is None or new_sl > position.stop_loss_price:
                        position.stop_loss_price = new_sl
                        position.trailing_active = True
            else:
                if mark_price <= position.entry_price * (1.0 - act_mult):
                    new_sl = round(mark_price * (1.0 + dist_mult), 4)
                    if position.stop_loss_price is None or new_sl < position.stop_loss_price:
                        position.stop_loss_price = new_sl
                        position.trailing_active = True

        if position.side == Side.LONG:
            if position.stop_loss_price and mark_price <= position.stop_loss_price:
                return "trailing_stop" if position.trailing_active else "stop_loss"
            if position.take_profit_price and mark_price >= position.take_profit_price:
                return "take_profit"
        else:
            if position.stop_loss_price and mark_price >= position.stop_loss_price:
                return "trailing_stop" if position.trailing_active else "stop_loss"
            if position.take_profit_price and mark_price <= position.take_profit_price:
                return "take_profit"

        current_time = now or orderbook.timestamp or datetime.now(timezone.utc)
        held_seconds = (current_time - position.opened_at).total_seconds()

        # 3. Dynamic Time-Decay ROI (Freqtrade-style): со временем снижаем планку тейка
        if self.config.roi_schedule and position.entry_price > 0:
            pnl_pct = (
                ((mark_price - position.entry_price) / position.entry_price) * 100.0
                if position.side == Side.LONG
                else ((position.entry_price - mark_price) / position.entry_price) * 100.0
            )
            target_roi = None
            for sec_threshold, roi_pct in self.config.roi_schedule:
                if held_seconds >= sec_threshold:
                    target_roi = roi_pct
            if target_roi is not None and held_seconds >= 15.0 and pnl_pct >= target_roi:
                return "roi_decay"

        if held_seconds >= self.config.max_hold_seconds:
            return "max_hold_timeout"

        return None
