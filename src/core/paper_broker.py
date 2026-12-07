from datetime import datetime, timezone

from src.core.models import (
    BrokerStats,
    ClosedTrade,
    OrderBook,
    OrderBookLevel,
    PendingLimitOrder,
    Position,
    Side,
)


class PaperBroker:
    """
    Локальный симулятор исполнения скальпинг-ордеров (Paper Trading).
    Гарантированно НЕ отправляет реальные или биржевые ордера.
    Моделирует:
    - исполнение по реальным уровням стакана (Ask для покупки, Bid для продажи)
    - проскальзывание при нехватке объёма на первом уровне стакана
    - лотность инструмента
    - брокерскую комиссию на вход и выход
    """

    def __init__(
        self,
        initial_balance: float = 100_000.0,
        commission_rate: float = 0.0005,
        park_cash_enabled: bool = False,
        parked_ticker: str = "TMON",
        park_commission_rate: float = 0.0,
    ) -> None:
        self.initial_balance = initial_balance
        self.cash = initial_balance
        self.commission_rate = commission_rate
        self.park_cash_enabled = park_cash_enabled
        self.parked_ticker = parked_ticker
        self.park_commission_rate = park_commission_rate
        self.parked_shares: float = 0.0
        self.parked_avg_price: float = 0.0
        self.orderbooks: dict[str, OrderBook] = {}
        self.positions: dict[str, Position] = {}
        self.pending_orders: dict[str, PendingLimitOrder] = {}
        self.closed_trades: list[ClosedTrade] = []
        self.equity_curve: list[dict[str, float | str]] = []
        self._peak_equity = initial_balance
        self._max_drawdown = 0.0
        self._max_drawdown_pct = 0.0

    def update_orderbook(self, orderbook: OrderBook) -> None:
        self.orderbooks[orderbook.ticker] = orderbook
        self._update_drawdown()

    @staticmethod
    def _estimate_fill_price(levels: list[OrderBookLevel], lots: int) -> float | None:
        if not levels or lots <= 0:
            return None
        remaining = lots
        total_cost = 0.0
        for level in levels:
            take = min(remaining, level.quantity)
            total_cost += take * level.price
            remaining -= take
            if remaining == 0:
                break
        if remaining > 0:
            # Если глубины стакана не хватило, добираем по худшему доступному уровню
            total_cost += remaining * levels[-1].price
        return total_cost / lots

    def open_position(
        self,
        ticker: str,
        side: Side,
        lots: int,
        lot_size: int,
        strategy: str,
        reason: str,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
    ) -> Position | None:
        if ticker in self.positions or lots <= 0 or lot_size <= 0:
            return None

        ob = self.orderbooks.get(ticker)
        if not ob:
            return None

        levels = ob.asks if side == Side.LONG else ob.bids
        fill_price = self._estimate_fill_price(levels, lots)
        if fill_price is None or fill_price <= 0:
            return None

        shares = lots * lot_size
        return self._commit_open(
            ticker=ticker,
            side=side,
            lots=lots,
            lot_size=lot_size,
            shares=shares,
            fill_price=fill_price,
            strategy=strategy,
            reason=reason,
            opened_at=ob.timestamp,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
        )

    def _commit_open(
        self,
        ticker: str,
        side: Side,
        lots: int,
        lot_size: int,
        shares: int,
        fill_price: float,
        strategy: str,
        reason: str,
        opened_at: datetime,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
    ) -> Position | None:
        notional = shares * fill_price
        commission = notional * self.commission_rate
        required = notional + commission

        if self.cash < required and self.park_cash_enabled and self.parked_shares > 0:
            self._unpark_cash(required - self.cash)

        if self.cash < required:
            return None

        self.cash -= required

        pos = Position(
            ticker=ticker,
            side=side,
            lots=lots,
            lot_size=lot_size,
            shares=shares,
            entry_price=fill_price,
            entry_commission=commission,
            strategy=strategy,
            reason=reason,
            opened_at=opened_at,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
        )
        self.positions[ticker] = pos
        self._update_drawdown()
        return pos

    def get_reserved_cash(self) -> float:
        reserved = 0.0
        for o in self.pending_orders.values():
            reserved += o.lots * o.lot_size * o.limit_price * (1.0 + self.commission_rate)
        return reserved

    def cancel_pending_order(self, ticker: str) -> PendingLimitOrder | None:
        return self.pending_orders.pop(ticker, None)

    def place_limit_order(
        self,
        ticker: str,
        side: Side,
        lots: int,
        lot_size: int,
        limit_price: float,
        strategy: str,
        reason: str,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
        ttl_seconds: float = 8.0,
    ) -> PendingLimitOrder | None:
        if ticker in self.positions or ticker in self.pending_orders or lots <= 0 or limit_price <= 0:
            return None
        ob = self.orderbooks.get(ticker)
        notional = lots * lot_size * limit_price
        required = notional * (1.0 + self.commission_rate)
        available_cash = self.cash - self.get_reserved_cash()
        if available_cash < required:
            if ttl_seconds > 10.0 and self.park_cash_enabled and self.parked_shares > 0:
                self._unpark_cash(required - available_cash)
                available_cash = self.cash - self.get_reserved_cash()
            elif self.park_cash_enabled and (available_cash + self.get_parked_value()) >= required:
                # Короткая лимитка: не продаём TMON заранее, распаркуем в _commit_open при исполнении
                available_cash += self.get_parked_value()
        if available_cash < required:
            return None

        order = PendingLimitOrder(
            ticker=ticker,
            side=side,
            lots=lots,
            lot_size=lot_size,
            limit_price=limit_price,
            strategy=strategy,
            reason=reason,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            created_at=ob.timestamp if ob else datetime.now(timezone.utc),
            ttl_seconds=ttl_seconds,
        )
        self.pending_orders[ticker] = order
        return order

    def process_pending_orders(self, orderbook: OrderBook, now: datetime | None = None) -> Position | None:
        order = self.pending_orders.get(orderbook.ticker)
        if not order:
            return None

        current_time = now or orderbook.timestamp or datetime.now(timezone.utc)
        if (current_time - order.created_at).total_seconds() >= order.ttl_seconds:
            del self.pending_orders[orderbook.ticker]
            return None

        can_fill = (
            (order.side == Side.LONG and 0 < orderbook.best_ask <= order.limit_price)
            or (order.side == Side.SHORT and orderbook.best_bid >= order.limit_price > 0)
        )
        if not can_fill:
            return None

        del self.pending_orders[orderbook.ticker]
        return self._commit_open(
            ticker=order.ticker,
            side=order.side,
            lots=order.lots,
            lot_size=order.lot_size,
            shares=order.lots * order.lot_size,
            fill_price=order.limit_price,
            strategy=order.strategy,
            reason=f"{order.reason} [limit]",
            opened_at=current_time,
            stop_loss_price=order.stop_loss_price,
            take_profit_price=order.take_profit_price,
        )

    def close_position(self, ticker: str, reason: str = "signal") -> ClosedTrade | None:
        pos = self.positions.get(ticker)
        ob = self.orderbooks.get(ticker)
        if not pos or not ob:
            return None

        levels = ob.bids if pos.side == Side.LONG else ob.asks
        exit_price = self._estimate_fill_price(levels, pos.lots)
        if exit_price is None or exit_price <= 0:
            return None

        exit_notional = pos.shares * exit_price
        exit_commission = exit_notional * self.commission_rate

        if pos.side == Side.LONG:
            gross_pnl = (exit_price - pos.entry_price) * pos.shares
            self.cash += exit_notional - exit_commission
        else:
            gross_pnl = (pos.entry_price - exit_price) * pos.shares
            entry_notional = pos.shares * pos.entry_price
            self.cash += entry_notional + gross_pnl - exit_commission

        total_commission = pos.entry_commission + exit_commission
        net_pnl = gross_pnl - total_commission

        trade = ClosedTrade(
            ticker=ticker,
            side=pos.side,
            lots=pos.lots,
            shares=pos.shares,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            gross_pnl=gross_pnl,
            commission=total_commission,
            net_pnl=net_pnl,
            strategy=pos.strategy,
            entry_reason=pos.reason,
            exit_reason=reason,
            opened_at=pos.opened_at,
            closed_at=ob.timestamp or datetime.now(timezone.utc),
        )
        del self.positions[ticker]
        self.closed_trades.append(trade)
        self._update_drawdown()
        self.record_equity_point(
            ts=trade.closed_at,
            pnl=round(trade.net_pnl, 2),
            ticker=trade.ticker,
            side=trade.side.value,
            reason=trade.exit_reason,
            entry_reason=trade.entry_reason,
        )
        return trade

    def get_unrealized_pnl(self, ticker: str | None = None) -> float:
        total = 0.0
        items = [(ticker, self.positions[ticker])] if ticker and ticker in self.positions else self.positions.items()
        for sym, pos in items:
            ob = self.orderbooks.get(sym)
            if not ob:
                continue
            mark_price = ob.best_bid if pos.side == Side.LONG else ob.best_ask
            if mark_price <= 0:
                continue
            if pos.side == Side.LONG:
                total += (mark_price - pos.entry_price) * pos.shares
            else:
                total += (pos.entry_price - mark_price) * pos.shares
        return total

    def get_parked_value(self) -> float:
        if self.parked_shares <= 0:
            return 0.0
        ob = self.orderbooks.get(self.parked_ticker)
        price = ob.best_bid if (ob and ob.best_bid > 0) else self.parked_avg_price
        return self.parked_shares * price

    def park_idle_cash(self, buffer_rub: float = 50.0, min_sweep_rub: float = 0.0) -> int:
        if not self.park_cash_enabled:
            return 0
        ob = self.orderbooks.get(self.parked_ticker)
        if not ob or ob.best_ask <= 0:
            return 0
        free_cash = self.cash - self.get_reserved_cash() - buffer_rub
        unit_cost = ob.best_ask * (1.0 + self.park_commission_rate)
        if free_cash < max(unit_cost, min_sweep_rub) or unit_cost <= 0:
            return 0
        shares_to_buy = int(free_cash // unit_cost)
        if shares_to_buy <= 0:
            return 0
        total_cost = shares_to_buy * unit_cost
        total_shares = self.parked_shares + shares_to_buy
        self.parked_avg_price = (
            (self.parked_shares * self.parked_avg_price) + (shares_to_buy * ob.best_ask)
        ) / total_shares
        self.parked_shares = float(total_shares)
        self.cash -= total_cost
        self._update_drawdown()
        return shares_to_buy

    def _unpark_cash(self, needed_cash: float) -> float:
        if needed_cash <= 0 or self.parked_shares <= 0:
            return 0.0
        ob = self.orderbooks.get(self.parked_ticker)
        bid = ob.best_bid if (ob and ob.best_bid > 0) else self.parked_avg_price
        if bid <= 0:
            return 0.0
        net_per_share = bid * (1.0 - self.park_commission_rate)
        if net_per_share <= 0:
            return 0.0
        shares_needed = int((needed_cash / net_per_share) + 0.999999)
        shares_to_sell = min(int(self.parked_shares), shares_needed)
        if shares_to_sell <= 0:
            return 0.0
        proceeds = shares_to_sell * net_per_share
        self.parked_shares -= shares_to_sell
        if self.parked_shares <= 0:
            self.parked_shares = 0.0
            self.parked_avg_price = 0.0
        self.cash += proceeds
        return proceeds

    def get_equity(self) -> float:
        locked_capital = 0.0
        for pos in self.positions.values():
            locked_capital += pos.shares * pos.entry_price
        return self.cash + self.get_parked_value() + locked_capital + self.get_unrealized_pnl()

    def _update_drawdown(self) -> None:
        equity = self.get_equity()
        if equity > self._peak_equity:
            self._peak_equity = equity
        dd = self._peak_equity - equity
        if dd > self._max_drawdown:
            self._max_drawdown = dd
            self._max_drawdown_pct = (dd / self._peak_equity) * 100.0 if self._peak_equity > 0 else 0.0

    def record_equity_point(
        self,
        ts: datetime | None = None,
        pnl: float | None = None,
        ticker: str | None = None,
        side: str | None = None,
        reason: str | None = None,
        entry_reason: str | None = None,
    ) -> None:
        t = ts or datetime.now(timezone.utc)
        local_t = t.astimezone()
        self.equity_curve.append(
            {
                "ts": t.isoformat(),
                "time_str": local_t.strftime("%H:%M:%S"),
                "equity": round(self.get_equity(), 2),
                "pnl": pnl,
                "ticker": ticker,
                "side": side,
                "reason": reason,
                "entry_reason": entry_reason,
            }
        )
        if len(self.equity_curve) > 500:
            self.equity_curve = self.equity_curve[-500:]

    def get_stats(self) -> BrokerStats:
        total_trades = len(self.closed_trades)
        winning = [t for t in self.closed_trades if t.net_pnl > 0]
        losing = [t for t in self.closed_trades if t.net_pnl <= 0]

        gross_profit = sum(t.net_pnl for t in winning)
        gross_loss = abs(sum(t.net_pnl for t in losing))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.9 if gross_profit > 0 else 0.0)

        realized_gross = sum(t.gross_pnl for t in self.closed_trades)
        total_comm = sum(t.commission for t in self.closed_trades) + sum(
            p.entry_commission for p in self.positions.values()
        )
        net_pnl = sum(t.net_pnl for t in self.closed_trades)
        unrealized = self.get_unrealized_pnl()
        equity = self.get_equity()

        return BrokerStats(
            initial_balance=self.initial_balance,
            cash=round(self.cash, 2),
            equity=round(equity, 2),
            realized_gross_pnl=round(realized_gross, 2),
            unrealized_pnl=round(unrealized, 2),
            net_pnl=round(net_pnl, 2),
            total_commission=round(total_comm, 2),
            total_trades=total_trades,
            winning_trades=len(winning),
            losing_trades=len(losing),
            winrate=round((len(winning) / total_trades) * 100.0, 2) if total_trades > 0 else 0.0,
            profit_factor=round(profit_factor, 2),
            max_drawdown=round(self._max_drawdown, 2),
            max_drawdown_pct=round(self._max_drawdown_pct, 2),
        )

    @staticmethod
    def _group_trades(trades: list[ClosedTrade], key_fn) -> list[dict]:
        buckets: dict[str, list[ClosedTrade]] = {}
        for t in trades:
            k = key_fn(t)
            buckets.setdefault(k, []).append(t)
        rows = []
        for name, items in buckets.items():
            wins = sum(1 for t in items if t.net_pnl > 0)
            net_pnl = sum(t.net_pnl for t in items)
            comm = sum(t.commission for t in items)
            rows.append(
                {
                    "name": name,
                    "trades": len(items),
                    "wins": wins,
                    "winrate": round((wins / len(items)) * 100.0, 1) if items else 0.0,
                    "net_pnl": round(net_pnl, 2),
                    "commission": round(comm, 2),
                }
            )
        rows.sort(key=lambda r: r["net_pnl"], reverse=True)
        return rows

    def get_analytics(self) -> dict:
        if not self.closed_trades:
            return {
                "avg_duration_sec": 0.0,
                "best_trade_pnl": 0.0,
                "worst_trade_pnl": 0.0,
                "avg_trade_pnl": 0.0,
                "by_ticker": [],
                "by_strategy": [],
            }
        durations = [max(0.0, (t.closed_at - t.opened_at).total_seconds()) for t in self.closed_trades]
        pnls = [t.net_pnl for t in self.closed_trades]
        return {
            "avg_duration_sec": round(sum(durations) / len(durations), 1),
            "best_trade_pnl": round(max(pnls), 2),
            "worst_trade_pnl": round(min(pnls), 2),
            "avg_trade_pnl": round(sum(pnls) / len(pnls), 2),
            "by_ticker": self._group_trades(self.closed_trades, lambda t: t.ticker),
            "by_strategy": self._group_trades(self.closed_trades, lambda t: t.strategy),
        }

    @staticmethod
    def _csv_safe(val: object) -> str:
        s = str(val)
        if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
            # Защита от CSV Formula Injection (если значение не является отрицательным числом)
            if not (s[0] == "-" and len(s) > 1 and s[1].isdigit()):
                s = "'" + s
        if any(c in s for c in (",", '"', "\n", "\r")):
            s = '"' + s.replace('"', '""') + '"'
        return s

    def export_trades_csv(self) -> str:
        headers = [
            "opened_at",
            "closed_at",
            "duration_sec",
            "ticker",
            "side",
            "lots",
            "shares",
            "entry_price",
            "exit_price",
            "gross_pnl",
            "commission",
            "net_pnl",
            "strategy",
            "entry_reason",
            "exit_reason",
        ]
        lines = [",".join(headers)]
        for t in self.closed_trades:
            dur = round(max(0.0, (t.closed_at - t.opened_at).total_seconds()), 1)
            row = [
                t.opened_at.isoformat(),
                t.closed_at.isoformat(),
                dur,
                t.ticker,
                t.side.value,
                t.lots,
                t.shares,
                round(t.entry_price, 4),
                round(t.exit_price, 4),
                round(t.gross_pnl, 2),
                round(t.commission, 2),
                round(t.net_pnl, 2),
                t.strategy,
                t.entry_reason,
                t.exit_reason,
            ]
            lines.append(",".join(self._csv_safe(v) for v in row))
        return "\n".join(lines)

    def export_trades_json(self) -> list[dict]:
        return [
            {
                "opened_at": t.opened_at.isoformat(),
                "closed_at": t.closed_at.isoformat(),
                "duration_sec": round(max(0.0, (t.closed_at - t.opened_at).total_seconds()), 1),
                "ticker": t.ticker,
                "side": t.side.value,
                "lots": t.lots,
                "shares": t.shares,
                "entry_price": round(t.entry_price, 4),
                "exit_price": round(t.exit_price, 4),
                "gross_pnl": round(t.gross_pnl, 2),
                "commission": round(t.commission, 2),
                "net_pnl": round(t.net_pnl, 2),
                "strategy": t.strategy,
                "entry_reason": t.entry_reason,
                "exit_reason": t.exit_reason,
            }
            for t in self.closed_trades
        ]
