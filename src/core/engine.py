import asyncio
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone

from src.config import (
    BEST_FORTS_US_INSTRUMENTS,
    CASH_PARK_INSTRUMENT,
    CASH_PARK_INSTRUMENTS,
    CRYPTO_INSTRUMENTS,
    DEFAULT_INSTRUMENTS,
    InstrumentSpec,
    settings,
)
from src.core.broker import AsyncPaperBroker, BaseBroker
from src.core.models import OrderBook, OrderBookLevel
from src.core.paper_broker import PaperBroker
from src.core.risk_manager import RiskConfig, RiskManager
from src.core.tinvest_broker import TInvestBroker
from src.feeds.base import BaseMarketFeed
from src.feeds.bybit_feed import BybitMarketFeed
from src.feeds.mock_feed import MockMarketFeed
from src.feeds.tinvest_feed import TInvestMarketFeed
from src.strategies.adaptive import AdaptiveTrendReversionStrategy
from src.strategies.auto_router import AutoRouterStrategy
from src.strategies.base import BaseStrategy
from src.strategies.dual_ema import DualEMATrendStrategy
from src.strategies.imbalance import OrderBookImbalanceStrategy
from src.strategies.impulse_vwap import ImpulseVWAPStrategy
from src.strategies.mean_reversion import MeanReversionRSIStrategy
from src.strategies.recommended import RecommendedPerTickerStrategy
from src.strategies.supertrend import SuperTrendStrategy


STRATEGY_REGISTRY: dict[str, type[BaseStrategy]] = {
    "recommended": RecommendedPerTickerStrategy,
    "supertrend": SuperTrendStrategy,
    "dual_ema": DualEMATrendStrategy,
    "adaptive": AdaptiveTrendReversionStrategy,
    "auto": AutoRouterStrategy,
    "imbalance": OrderBookImbalanceStrategy,
    "impulse_vwap": ImpulseVWAPStrategy,
    "mean_reversion": MeanReversionRSIStrategy,
}


class TradingEngine:
    """
    Оркестратор скальпинг-бота в режиме строгой песочницы (Paper-only).
    Соединяет поток рыночных данных, выбранную стратегию, риск-менеджер и PaperBroker.
    """

    def __init__(
        self,
        feed_mode: str | None = None,
        strategy_name: str | None = None,
        initial_balance: float | None = None,
        commission_rate: float | None = None,
        tinvest_token: str | None = None,
        instruments: dict[str, InstrumentSpec] | None = None,
        trade_mode: str | None = None,
    ) -> None:
        self.feed_mode = feed_mode or settings.feed_mode
        readonly_tok = tinvest_token if tinvest_token is not None else settings.effective_readonly_token
        self.tinvest_token = readonly_tok
        if self.feed_mode in ("t_invest", "t_invest_global") and not self.tinvest_token:
            # Автоматический безопасный откат на mock, если токен не задан
            self.feed_mode = "mock"
        if instruments is not None:
            self.instruments = instruments
        elif self.feed_mode == "bybit":
            self.instruments = CRYPTO_INSTRUMENTS
        elif self.feed_mode == "t_invest_global":
            self.instruments = BEST_FORTS_US_INSTRUMENTS
        else:
            self.instruments = DEFAULT_INSTRUMENTS

        self.strategy_name = strategy_name or settings.default_strategy
        if self.strategy_name not in STRATEGY_REGISTRY:
            self.strategy_name = "imbalance"

        self.strategy: BaseStrategy = STRATEGY_REGISTRY[self.strategy_name]()
        req_trade_mode = (trade_mode or settings.trade_mode).lower()
        live_tok = settings.effective_live_token
        sandbox_tok = tinvest_token if tinvest_token is not None else settings.effective_sandbox_token
        if req_trade_mode == "live" and not (settings.allow_live_trading and live_tok and settings.tinvest_live_account_id):
            req_trade_mode = "paper"
        elif req_trade_mode == "sandbox" and not sandbox_tok:
            req_trade_mode = "paper"
        self.trade_mode: str = req_trade_mode if req_trade_mode in ("paper", "sandbox", "live") else "paper"
        self._state_lock = asyncio.Lock()

        self._init_balance = initial_balance or settings.initial_balance
        self._init_commission = commission_rate if commission_rate is not None else settings.commission_rate
        self.risk = RiskManager(
            RiskConfig(
                max_daily_loss_pct=settings.max_daily_loss_pct,
                max_position_pct=settings.max_position_pct,
                max_spread_pct=settings.max_spread_pct,
                stop_loss_pct=settings.stop_loss_pct,
                take_profit_pct=settings.take_profit_pct,
                trailing_activation_pct=settings.trailing_activation_pct,
                trailing_distance_pct=settings.trailing_distance_pct,
                cooldown_seconds=settings.cooldown_seconds,
                max_hold_seconds=settings.max_hold_seconds,
                long_only=settings.long_only,
                cash_sweep_enabled=settings.park_idle_cash,
                cash_sweep_ticker=settings.cash_sweep_ticker,
                sweep_min_rub=settings.cash_sweep_min_rub,
                sweep_buffer_rub=settings.cash_sweep_buffer_rub,
                sweep_buffer_pct=settings.sweep_buffer_pct,
                sweep_cooldown_sec=settings.sweep_cooldown_sec,
            )
        )
        self.broker: BaseBroker = self._create_broker()
        self.feed: BaseMarketFeed = self._create_feed(self.feed_mode)
        self.execution_mode: str = "limit" if self.trade_mode == "paper" else "market"
        self.running = False
        self.logs: deque[dict[str, str]] = deque(maxlen=120)
        self._task: asyncio.Task | None = None
        self._tick_counter = 0
        self._warmed_up_strategy: str | None = None

        self.broker.record_equity_point()
        self._log(
            "INFO",
            f"Инициализирован движок (счёт={self.trade_mode}, фид={self.feed_mode}), стратегия={self.strategy_name}",
        )

    def _create_broker(self) -> BaseBroker:
        if self.trade_mode in ("sandbox", "live"):
            tok = (
                settings.effective_live_token
                if self.trade_mode == "live"
                else (settings.effective_sandbox_token or self.tinvest_token)
            )
            return TInvestBroker(
                token=tok,
                trade_mode=self.trade_mode,
                allow_live_trading=settings.allow_live_trading,
                account_id=settings.tinvest_live_account_id if self.trade_mode == "live" else "",
                initial_balance=self._init_balance,
                commission_rate=self._init_commission,
                park_cash_enabled=self.risk.config.cash_sweep_enabled,
                parked_ticker=self.risk.config.cash_sweep_ticker,
                park_commission_rate=0.0,
                max_single_order_rub=settings.max_single_order_rub,
                instruments=self.instruments,
            )
        return AsyncPaperBroker(
            initial_balance=self._init_balance,
            commission_rate=self._init_commission,
            park_cash_enabled=self.risk.config.cash_sweep_enabled,
            parked_ticker=self.risk.config.cash_sweep_ticker,
            park_commission_rate=0.0,
        )

    def _create_feed(self, mode: str) -> BaseMarketFeed:
        if mode == "bybit":
            return BybitMarketFeed(instruments=self.instruments)
        if mode in ("t_invest", "t_invest_global") and self.tinvest_token:
            return TInvestMarketFeed(token=self.tinvest_token, instruments=self.instruments)
        return MockMarketFeed(instruments=self.instruments)

    def _log(self, level: str, message: str) -> None:
        self.logs.appendleft(
            {
                "ts": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                "level": level,
                "message": message,
            }
        )

    def set_strategy(self, name: str) -> bool:
        if name not in STRATEGY_REGISTRY:
            return False
        self.strategy_name = name
        self.strategy = STRATEGY_REGISTRY[name]()
        self._warmed_up_strategy = None
        self._log("INFO", f"Стратегия переключена на '{name}'")
        return True

    def set_execution_mode(self, mode: str) -> tuple[bool, str]:
        if mode not in ("limit", "market"):
            return False, "Mode must be 'limit' or 'market'"
        if mode == "limit" and self.trade_mode in ("sandbox", "live"):
            return False, "Лимитные ордера пока не поддерживаются для TInvestBroker; используйте режим market"
        self.execution_mode = mode
        return True, f"Режим ордеров: {mode}"

    async def switch_trade_mode(self, mode: str) -> tuple[bool, str]:
        mode = mode.lower().strip()
        if mode not in ("paper", "sandbox"):
            return False, "Через UI можно переключаться только между paper и sandbox (live требует .env ALLOW_LIVE_TRADING=true)"
        sandbox_tok = settings.effective_sandbox_token or self.tinvest_token
        if mode == "sandbox" and not sandbox_tok:
            return False, "Не задан TINVEST_SANDBOX_TOKEN / TINVEST_TOKEN в .env для T-Invest Sandbox"
        if mode == self.trade_mode:
            return True, f"Режим счёта уже: {mode}"

        async with self._state_lock:
            old_broker = self.broker
            self.trade_mode = mode
            self.broker = self._create_broker()
            self.broker.orderbooks = dict(old_broker.orderbooks)
            if isinstance(old_broker, TInvestBroker):
                await old_broker.close()
            if isinstance(self.broker, TInvestBroker):
                self.execution_mode = "market"
                sync_res = await self.broker.sync_account()
                if sync_res.get("first_sync") and sync_res.get("equity", 0) > 0:
                    self.risk.reset_day_baseline(sync_res["equity"])
                self._log("INFO", f"Переключён счёт на T-Invest Sandbox (кэш={sync_res['cash']:.2f} ₽)")
            else:
                self._log("INFO", "Переключён счёт на локальный PaperBroker")
            self.broker.record_equity_point()
        return True, f"Режим счёта переключён на {mode}"

    async def reset_paper(self) -> bool:
        if self.trade_mode != "paper":
            self._log("WARN", f"Сброс reset_paper() запрещён в режиме счёта '{self.trade_mode}'")
            return False
        async with self._state_lock:
            prev_books = dict(self.broker.orderbooks)
            self.broker = AsyncPaperBroker(
                initial_balance=self.broker.initial_balance,
                commission_rate=self.broker.commission_rate,
                park_cash_enabled=self.broker.park_cash_enabled,
                parked_ticker=self.broker.parked_ticker,
                park_commission_rate=self.broker.park_commission_rate,
            )
            self.broker.orderbooks = prev_books
            self.strategy = STRATEGY_REGISTRY[self.strategy_name]()
            self._warmed_up_strategy = None
            self.risk.reset_kill_switch()
            self.broker.record_equity_point()
            self._log("WARN", "Песочница сброшена к стартовому балансу")
        return True

    async def switch_feed(self, mode: str) -> tuple[bool, str]:
        if mode not in ("mock", "t_invest", "t_invest_global", "bybit"):
            return False, "Неизвестный режим фида (допустимо: mock | t_invest | t_invest_global | bybit)"
        if mode in ("t_invest", "t_invest_global") and not self.tinvest_token:
            return False, "Не задан TINVEST_TOKEN в .env"
        if mode == self.feed_mode:
            return True, f"Фид уже работает в режиме {mode}"

        async with self._state_lock:
            old_feed = self.feed
            self.feed_mode = mode
            if mode == "bybit":
                self.instruments = CRYPTO_INSTRUMENTS
            elif mode == "t_invest_global":
                self.instruments = BEST_FORTS_US_INSTRUMENTS
            else:
                self.instruments = DEFAULT_INSTRUMENTS
            self.broker.orderbooks.clear()
            self.feed = self._create_feed(mode)
            self._warmed_up_strategy = None
        await old_feed.close()
        self._log("INFO", f"Источник котировок переключён на '{mode}'")
        return True, f"Переключено на {mode}"

    def update_risk_config(self, updates: dict[str, float]) -> dict[str, float]:
        cfg = self.risk.config
        numeric_fields = (
            "max_daily_loss_pct",
            "max_position_pct",
            "max_spread_pct",
            "stop_loss_pct",
            "take_profit_pct",
            "trailing_activation_pct",
            "trailing_distance_pct",
            "cooldown_seconds",
            "max_hold_seconds",
        )
        for field_name in numeric_fields:
            if field_name in updates and updates[field_name] is not None:
                setattr(cfg, field_name, float(updates[field_name]))
        if "commission_rate" in updates and updates["commission_rate"] is not None:
            self.broker.commission_rate = float(updates["commission_rate"])
            cfg.commission_roundtrip_pct = round(self.broker.commission_rate * 200.0, 4)
        if "long_only" in updates and updates["long_only"] is not None:
            cfg.long_only = bool(updates["long_only"])
        if "park_idle_cash" in updates and updates["park_idle_cash"] is not None:
            enabled = bool(updates["park_idle_cash"])
            self.broker.park_cash_enabled = enabled
            cfg.cash_sweep_enabled = enabled
        if "cash_sweep_ticker" in updates and updates["cash_sweep_ticker"] in CASH_PARK_INSTRUMENTS:
            t_sweep = str(updates["cash_sweep_ticker"])
            self.broker.parked_ticker = t_sweep
            cfg.cash_sweep_ticker = t_sweep
        if "cash_sweep_min_rub" in updates and updates["cash_sweep_min_rub"] is not None:
            cfg.sweep_min_rub = float(updates["cash_sweep_min_rub"])
        self._log(
            "INFO",
            f"Обновлены риск-параметры: SL={cfg.stop_loss_pct}%, TP={cfg.take_profit_pct}%, "
            f"MaxPos={cfg.max_position_pct}%, Ком.={self.broker.commission_rate * 100:.3f}%",
        )
        return self.get_risk_config_dict()

    def get_risk_config_dict(self) -> dict[str, float]:
        cfg = self.risk.config
        return {
            "max_daily_loss_pct": cfg.max_daily_loss_pct,
            "max_position_pct": cfg.max_position_pct,
            "max_spread_pct": cfg.max_spread_pct,
            "stop_loss_pct": cfg.stop_loss_pct,
            "take_profit_pct": cfg.take_profit_pct,
            "trailing_activation_pct": cfg.trailing_activation_pct,
            "trailing_distance_pct": cfg.trailing_distance_pct,
            "cooldown_seconds": cfg.cooldown_seconds,
            "max_hold_seconds": cfg.max_hold_seconds,
            "commission_rate": self.broker.commission_rate,
            "long_only": cfg.long_only,
            "park_idle_cash": self.broker.park_cash_enabled,
            "cash_sweep_ticker": cfg.cash_sweep_ticker,
            "cash_sweep_min_rub": cfg.sweep_min_rub,
        }

    async def sync_account(self) -> dict:
        async with self._state_lock:
            res = await self.broker.sync_account()
            if res.get("first_sync") and res.get("equity", 0) > 0:
                self.risk.reset_day_baseline(res["equity"])
            elif float(res.get("cash_flow", 0.0)) != 0.0:
                self.risk.adjust_day_start_equity(float(res["cash_flow"]))
            return res

    async def manual_close_position(self, ticker: str) -> dict | None:
        async with self._state_lock:
            trade = await self.broker.close_position(ticker, reason="manual_close")
            if not trade:
                return None
            self.risk.register_trade_result(ticker, trade.net_pnl, trade.closed_at)
            sign = "+" if trade.net_pnl >= 0 else ""
            self._log(
                "TRADE",
                f"MANUAL CLOSE {trade.ticker} ({trade.side.value}) Net: {sign}{trade.net_pnl:.2f} ₽",
            )
            return {"ticker": trade.ticker, "net_pnl": round(trade.net_pnl, 2)}

    async def cancel_pending_order(self, ticker: str) -> bool:
        async with self._state_lock:
            order = await self.broker.cancel_pending_order(ticker)
            if not order:
                return False
            self._log("INFO", f"Отменён лимитный ордер {order.ticker} {order.side.value} @ {order.limit_price:.2f} ₽")
            return True

    async def step_once(self) -> None:
        async with self._state_lock:
            await self._step_once_locked()

    async def _step_once_locked(self) -> None:
        if self._warmed_up_strategy != self.strategy_name and self.feed_mode != "mock":
            try:
                await self.warmup_strategy()
            except Exception as exc:
                self._warmed_up_strategy = self.strategy_name
                self._log("WARN", f"Прогрев стратегии пропущен: {exc}")

        if isinstance(self.broker, TInvestBroker) and (
            self.broker.needs_sync
            or self.broker.last_sync_at is None
            or (datetime.now(timezone.utc) - self.broker.last_sync_at).total_seconds() >= settings.account_sync_interval_sec
        ):
            sync_res = await self.broker.sync_account()
            if sync_res.get("first_sync") and sync_res.get("equity", 0) > 0:
                self.risk.reset_day_baseline(sync_res["equity"])
            elif float(sync_res.get("cash_flow", 0.0)) != 0.0:
                self.risk.adjust_day_start_equity(float(sync_res["cash_flow"]))

        batch = await self.feed.fetch_batch()
        self._tick_counter += 1

        if isinstance(self.feed, TInvestMarketFeed) and self.feed.last_error:
            self._log("ERROR", f"T-Invest API: {self.feed.last_error}")

        for ob, ticks in batch:
            self.broker.update_orderbook(ob)
            for tick in ticks:
                self.strategy.on_trade(tick)

            # 0. Проверяем отложенные лимитные ордера
            filled_limit = await self.broker.process_pending_orders(ob)
            if filled_limit:
                self._log(
                    "TRADE",
                    f"LIMIT FILL {filled_limit.ticker} {filled_limit.side.value} {filled_limit.lots} л. "
                    f"@ {filled_limit.entry_price:.2f} ₽ | {filled_limit.reason}",
                )

            # 1. Проверяем открытую позицию по тикеру на выход (SL / Trailing / TP / Timeout / Стратегия)
            pos = self.broker.positions.get(ob.ticker)
            if pos is not None:
                exit_reason = self.risk.check_exit(pos, ob) or self.strategy.should_close(pos, ob)
                if exit_reason:
                    trade = await self.broker.close_position(ob.ticker, reason=exit_reason)
                    if trade:
                        self.risk.register_trade_result(ob.ticker, trade.net_pnl, trade.closed_at)
                        sign = "+" if trade.net_pnl >= 0 else ""
                        self._log(
                            "TRADE",
                            f"CLOSE {trade.ticker} ({trade.side.value}) [{exit_reason}] "
                            f"Net: {sign}{trade.net_pnl:.2f} ₽ (ком. {trade.commission:.2f} ₽)",
                        )
                continue

            # 2. Если позиции нет — проверяем сигнал стратегии и фильтры риск-менеджмента
            signal = self.strategy.on_orderbook(ob)
            if signal is None:
                continue
            if self.risk.config.long_only and self.strategy.name != "recommended" and signal.side.value == "SHORT":
                continue

            equity = self.broker.get_equity()
            allowed, deny_reason = self.risk.can_open(
                ticker=ob.ticker,
                orderbook=ob,
                equity=equity,
                initial_balance=self.broker.initial_balance,
            )
            if not allowed:
                continue

            spec = self.instruments.get(ob.ticker)
            if not spec:
                continue

            ref_price = ob.best_ask if signal.side.value == "LONG" else ob.best_bid
            lots = self.risk.calculate_lots(equity=equity, price=ref_price, lot_size=spec.lot_size)
            if lots <= 0:
                continue

            sl, tp = self.risk.compute_sl_tp(signal.side, ref_price)
            if self.execution_mode == "limit":
                limit_price = ob.best_bid if signal.side.value == "LONG" else ob.best_ask
                pending = await self.broker.place_limit_order(
                    ticker=ob.ticker,
                    side=signal.side,
                    lots=lots,
                    lot_size=spec.lot_size,
                    limit_price=limit_price,
                    strategy=signal.strategy,
                    reason=signal.reason,
                    stop_loss_price=sl,
                    take_profit_price=tp,
                    ttl_seconds=6.0,
                )
                if pending:
                    self._log(
                        "INFO",
                        f"LIMIT ORDER {pending.ticker} {pending.side.value} {pending.lots} л. "
                        f"@ {pending.limit_price:.2f} ₽",
                    )
            else:
                opened = await self.broker.open_position(
                    ticker=ob.ticker,
                    side=signal.side,
                    lots=lots,
                    lot_size=spec.lot_size,
                    strategy=signal.strategy,
                    reason=signal.reason,
                    stop_loss_price=sl,
                    take_profit_price=tp,
                )
                if opened:
                    self._log(
                        "TRADE",
                        f"OPEN {opened.ticker} {opened.side.value} {opened.lots} л. ({opened.shares} шт.) "
                        f"@ {opened.entry_price:.2f} ₽ | {signal.reason}",
                    )

        if self.broker.park_cash_enabled:
            await self._refresh_cash_park_orderbook()
            sweep_rub = self.risk.should_sweep(
                free_rub=self.broker.cash,
                equity=self.broker.get_equity(),
                reserved_cash=self.broker.get_reserved_cash(),
            )
            if sweep_rub > 0:
                op_buffer = max(
                    self.risk.config.sweep_buffer_rub,
                    max(0.0, self.broker.get_equity()) * (self.risk.config.sweep_buffer_pct / 100.0),
                )
                parked = await self.broker.park_idle_cash(
                    buffer_rub=op_buffer,
                    min_sweep_rub=self.risk.config.sweep_min_rub,
                )
                if parked > 0:
                    self.risk.register_sweep()

        if self._tick_counter % 5 == 0:
            self.broker.record_equity_point()

    async def _refresh_cash_park_orderbook(self) -> None:
        ticker = self.broker.parked_ticker or CASH_PARK_INSTRUMENT.ticker
        spec = CASH_PARK_INSTRUMENTS.get(ticker, CASH_PARK_INSTRUMENT)
        if isinstance(self.feed, TInvestMarketFeed) and (
            ticker not in self.broker.orderbooks or self._tick_counter % 10 == 1
        ):
            ob = await self.feed.fetch_orderbook(ticker=ticker, figi=spec.figi, depth=1)
            if ob:
                self.broker.update_orderbook(ob)
                return

        if ticker not in self.broker.orderbooks:
            p = spec.base_price
            self.broker.update_orderbook(
                OrderBook(
                    ticker=ticker,
                    timestamp=datetime.now(timezone.utc),
                    bids=[OrderBookLevel(price=p, quantity=10000)],
                    asks=[OrderBookLevel(price=p, quantity=10000)],
                )
            )

    async def warmup_strategy(self) -> int:
        """Прогревает трендовые стратегии историческими свечами до начала живых сделок."""
        if self._warmed_up_strategy == self.strategy_name:
            return 0
        from src.core.backtester import fetch_bybit_candles, fetch_tinvest_candles
        from src.core.models import TradeTick

        is_daily = self.strategy_name in ("dual_ema", "supertrend", "recommended")
        total_ticks = 0
        for ticker in self.instruments:
            candles = []
            try:
                if self.feed_mode == "bybit":
                    candles = await fetch_bybit_candles(
                        ticker=ticker,
                        interval="D" if is_daily else "60",
                        limit=90 if is_daily else 120,
                    )
                elif self.feed_mode in ("t_invest", "t_invest_global") and self.tinvest_token:
                    candles = await fetch_tinvest_candles(
                        token=self.tinvest_token,
                        ticker=ticker,
                        hours=24 * 90 if is_daily else 24 * 7,
                        interval="CANDLE_INTERVAL_DAY" if is_daily else "CANDLE_INTERVAL_HOUR",
                    )
            except Exception:
                candles = []
            for c in candles:
                self.strategy.on_trade(
                    TradeTick(
                        ticker=ticker,
                        timestamp=c.timestamp,
                        price=c.close,
                        quantity=max(1, c.volume),
                        is_buy=c.close >= c.open,
                    )
                )
                total_ticks += 1
        self._warmed_up_strategy = self.strategy_name
        if total_ticks > 0:
            self._log("INFO", f"Прогрев стратегии '{self.strategy_name}': загружено {total_ticks} исторических баров")
        return total_ticks

    async def _run_loop(self) -> None:
        try:
            await self.warmup_strategy()
        except Exception as exc:
            self._log("WARN", f"Прогрев стратегии пропущен: {exc}")
        while self.running:
            try:
                await self.step_once()
            except Exception as exc:
                self._log("ERROR", f"Ошибка цикла: {exc}")
            await asyncio.sleep(0.6 if self.feed_mode == "mock" else 1.0)

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self._task = asyncio.create_task(self._run_loop())
        self._log("INFO", "Бот запущен в режиме песочницы (0 реальных ордеров)")

    async def stop(self) -> None:
        self.running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self._log("INFO", "Бот остановлен")

    async def close(self) -> None:
        await self.feed.close()
        if isinstance(self.broker, TInvestBroker):
            await self.broker.close()

    def get_snapshot(self) -> dict:
        stats = asdict(self.broker.get_stats())
        quotes = []
        orderbooks = {}
        for ticker, spec in self.instruments.items():
            ob = self.broker.orderbooks.get(ticker)
            if ob:
                bid_vol_3 = sum(l.quantity for l in ob.bids[:3])
                ask_vol_3 = sum(l.quantity for l in ob.asks[:3])
                total_vol = bid_vol_3 + ask_vol_3
                imbalance_pct = round(((bid_vol_3 - ask_vol_3) / total_vol) * 100.0, 1) if total_vol > 0 else 0.0
                quotes.append(
                    {
                        "ticker": ticker,
                        "name": spec.name,
                        "bid": ob.best_bid,
                        "ask": ob.best_ask,
                        "spread_pct": round(ob.spread_pct, 4),
                        "bid_vol": bid_vol_3,
                        "ask_vol": ask_vol_3,
                        "imbalance_pct": imbalance_pct,
                    }
                )
                orderbooks[ticker] = {
                    "ticker": ticker,
                    "name": spec.name,
                    "best_bid": ob.best_bid,
                    "best_ask": ob.best_ask,
                    "mid_price": round(ob.mid_price, 4),
                    "spread": round(max(0.0, ob.best_ask - ob.best_bid), 4),
                    "spread_pct": round(ob.spread_pct, 4),
                    "imbalance_pct": imbalance_pct,
                    "bids": [{"price": l.price, "qty": l.quantity} for l in ob.bids[:10]],
                    "asks": [{"price": l.price, "qty": l.quantity} for l in ob.asks[:10]],
                }

        positions = []
        for pos in self.broker.positions.values():
            ob = self.broker.orderbooks.get(pos.ticker)
            mark = (ob.best_bid if pos.side.value == "LONG" else ob.best_ask) if ob else pos.entry_price
            upnl = self.broker.get_unrealized_pnl(pos.ticker)
            positions.append(
                {
                    "ticker": pos.ticker,
                    "side": pos.side.value,
                    "lots": pos.lots,
                    "shares": pos.shares,
                    "entry_price": round(pos.entry_price, 2),
                    "mark_price": round(mark, 2),
                    "unrealized_pnl": round(upnl, 2),
                    "sl": pos.stop_loss_price,
                    "tp": pos.take_profit_price,
                    "strategy": pos.strategy,
                }
            )

        trades = [
            {
                "ticker": t.ticker,
                "side": t.side.value,
                "lots": t.lots,
                "shares": t.shares,
                "entry_price": round(t.entry_price, 2),
                "exit_price": round(t.exit_price, 2),
                "gross_pnl": round(t.gross_pnl, 2),
                "commission": round(t.commission, 2),
                "net_pnl": round(t.net_pnl, 2),
                "strategy": t.strategy,
                "entry_reason": t.entry_reason,
                "exit_reason": t.exit_reason,
                "duration_sec": round(max(0.0, (t.closed_at - t.opened_at).total_seconds()), 1),
                "closed_at": t.closed_at.strftime("%H:%M:%S"),
            }
            for t in reversed(self.broker.closed_trades[-50:])
        ]

        return {
            "paper_only": self.trade_mode != "live",
            "trade_mode": self.trade_mode,
            "live_allowed": bool(self.trade_mode == "live" and settings.allow_live_trading),
            "running": self.running,
            "feed_mode": self.feed_mode,
            "tinvest_configured": bool(self.tinvest_token),
            "execution_mode": self.execution_mode,
            "strategy": self.strategy_name,
            "available_strategies": list(STRATEGY_REGISTRY.keys()),
            "kill_switch": self.risk.kill_switch_active,
            "risk_config": self.get_risk_config_dict(),
            "pending_orders": [
                {
                    "ticker": o.ticker,
                    "side": o.side.value,
                    "lots": o.lots,
                    "limit_price": round(o.limit_price, 2),
                    "strategy": o.strategy,
                }
                for o in self.broker.pending_orders.values()
            ],
            "stats": stats,
            "parked_cash": {
                "enabled": self.broker.park_cash_enabled,
                "ticker": self.broker.parked_ticker,
                "shares": int(self.broker.parked_shares),
                "value": round(self.broker.get_parked_value(), 2),
            },
            "analytics": self.broker.get_analytics(),
            "quotes": quotes,
            "orderbooks": orderbooks,
            "positions": positions,
            "trades": trades,
            "equity_curve": self.broker.equity_curve[-150:],
            "logs": list(self.logs)[:40],
        }
