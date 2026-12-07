import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import uuid
import httpx

from src.config import CASH_PARK_INSTRUMENTS, DEFAULT_INSTRUMENTS, InstrumentSpec
from src.core.broker import BaseBroker
from src.core.models import (
    BrokerStats,
    ClosedTrade,
    OrderBook,
    PendingLimitOrder,
    Position,
    Side,
)
from src.feeds.tinvest_http import create_tinvest_async_client, float_to_quotation, quotation_to_decimal


def _dec_q(q: dict | None) -> Decimal:
    return quotation_to_decimal(q)


def _float_to_quotation(value: float) -> dict[str, str | int]:
    return float_to_quotation(value)


class TInvestBroker(BaseBroker):
    """
    Адаптер брокера T-Invest REST API для режимов Sandbox (SandboxService) и Live (OrdersService).
    Предохранитель: live-ордера разрешены ТОЛЬКО при trade_mode="live", allow_live_trading=True и непустом токене.
    """

    BASE_URL = "https://invest-public-api.tinkoff.ru/rest"

    def __init__(
        self,
        token: str,
        trade_mode: str = "sandbox",
        allow_live_trading: bool = False,
        account_id: str = "",
        initial_balance: float = 100_000.0,
        commission_rate: float = 0.0005,
        park_cash_enabled: bool = True,
        parked_ticker: str = "TMON",
        park_commission_rate: float = 0.0,
        max_single_order_rub: float = 500_000.0,
        instruments: dict[str, InstrumentSpec] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.token = token or ""
        self.trade_mode = trade_mode if trade_mode in ("sandbox", "live") else "sandbox"
        self.allow_live_trading = bool(allow_live_trading)
        self.account_id = account_id
        self.initial_balance = initial_balance
        self.cash = initial_balance
        self.commission_rate = commission_rate
        self.park_cash_enabled = park_cash_enabled
        self.parked_ticker = parked_ticker
        self.park_commission_rate = park_commission_rate
        self.parked_shares: float = 0.0
        self.parked_avg_price: float = 0.0
        self.max_single_order_rub = max_single_order_rub
        self.instruments: dict[str, InstrumentSpec] = dict(instruments or DEFAULT_INSTRUMENTS)
        for k, v in CASH_PARK_INSTRUMENTS.items():
            self.instruments.setdefault(k, v)
        self._figi_to_ticker: dict[str, str] = {spec.figi: ticker for ticker, spec in self.instruments.items()}

        self.orderbooks: dict[str, OrderBook] = {}
        self.positions: dict[str, Position] = {}
        self.pending_orders: dict[str, PendingLimitOrder] = {}
        self.closed_trades: list[ClosedTrade] = []
        self.equity_curve: list[dict[str, float | str]] = []
        self._peak_equity = initial_balance
        self._max_drawdown = 0.0
        self._max_drawdown_pct = 0.0
        self._synced_total_equity: float | None = None
        self._first_sync_done: bool = False
        self._pending_cash_flow: float = 0.0
        self._last_ops_sync_at: datetime | None = None
        self._seen_operation_ids: set[str] = set()
        self._status_cache: dict[str, tuple[datetime, bool, str]] = {}
        self.needs_sync: bool = False
        self.last_order_id: str | None = None
        self.last_error: str | None = None
        self.last_sync_at: datetime | None = None
        self._lock = asyncio.Lock()

        self._client = create_tinvest_async_client(
            token=self.token,
            base_url=self.BASE_URL,
            timeout=8.0,
            transport=transport,
        )

    def assert_live_allowed(self) -> None:
        """Жёсткий предохранитель перед отправкой любого боевого ордера."""
        if self.trade_mode != "live":
            raise PermissionError(f"Live orders blocked: trade_mode={self.trade_mode!r} != 'live'")
        if not self.allow_live_trading:
            raise PermissionError("Live orders blocked: allow_live_trading is False")
        if not self.token.strip():
            raise PermissionError("Live orders blocked: trading token is empty")

    async def _post(self, service_method: str, payload: dict) -> dict | None:
        if service_method.startswith("tinkoff.public.invest.api.contract.v1.OrdersService/"):
            self.assert_live_allowed()
        try:
            resp = await self._client.post(f"/{service_method}", json=payload)
            if resp.status_code != 200:
                self.last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                return None
            self.last_error = None
            return resp.json()
        except PermissionError:
            raise
        except Exception as exc:
            self.last_error = str(exc)
            return None

    async def close(self) -> None:
        await self._client.aclose()

    def _resolve_figi(self, ticker: str) -> str | None:
        spec = self.instruments.get(ticker) or CASH_PARK_INSTRUMENTS.get(ticker)
        return spec.figi if spec else None

    async def ensure_account(self) -> str | None:
        if self.trade_mode == "live":
            self.assert_live_allowed()
            if not self.account_id.strip():
                raise PermissionError("Live orders blocked: explicit TINVEST_LIVE_ACCOUNT_ID is required")
            return self.account_id
        if self.account_id:
            return self.account_id
        data = await self._post("tinkoff.public.invest.api.contract.v1.SandboxService/GetSandboxAccounts", {})
        accounts = (data or {}).get("accounts", [])
        for acc in accounts:
            if acc.get("status") == "ACCOUNT_STATUS_OPEN":
                self.account_id = acc["id"]
                return self.account_id
        opened = await self._post(
            "tinkoff.public.invest.api.contract.v1.SandboxService/OpenSandboxAccount",
            {"name": "vibe-trade-bot-sandbox"},
        )
        if opened and opened.get("accountId"):
            self.account_id = opened["accountId"]
            await self.sandbox_pay_in(self.initial_balance)
            return self.account_id
        return None

    async def sandbox_pay_in(self, amount_rub: float) -> bool:
        if self.trade_mode != "sandbox" or amount_rub <= 0:
            return False
        if not self.account_id:
            return False
        q = _float_to_quotation(amount_rub)
        res = await self._post(
            "tinkoff.public.invest.api.contract.v1.SandboxService/SandboxPayIn",
            {"accountId": self.account_id, "amount": {"currency": "rub", **q}},
        )
        if res is not None:
            self._pending_cash_flow += float(amount_rub)
            return True
        return False

    async def sync_account(self) -> dict:
        async with self._lock:
            acc_id = await self.ensure_account()
            if not acc_id:
                return {"cash": self.cash, "equity": self.get_equity(), "synced": False}

            if self.trade_mode == "sandbox":
                pos_svc = "tinkoff.public.invest.api.contract.v1.SandboxService/GetSandboxPositions"
                pf_svc = "tinkoff.public.invest.api.contract.v1.SandboxService/GetSandboxPortfolio"
            else:
                pos_svc = "tinkoff.public.invest.api.contract.v1.OperationsService/GetPositions"
                pf_svc = "tinkoff.public.invest.api.contract.v1.OperationsService/GetPortfolio"

            pos_data, pf_data = await asyncio.gather(
                self._post(pos_svc, {"accountId": acc_id}),
                self._post(pf_svc, {"accountId": acc_id, "currency": "RUB"}),
            )

            if pos_data:
                rub_total = Decimal("0")
                rub_blocked = Decimal("0")
                for m in pos_data.get("money", []):
                    if str(m.get("currency", "")).lower() == "rub":
                        rub_total += _dec_q(m)
                for b in pos_data.get("blocked", []):
                    if str(b.get("currency", "")).lower() == "rub":
                        rub_blocked += _dec_q(b)
                self.cash = max(0.0, float(rub_total - rub_blocked))

                new_positions: dict[str, Position] = {}
                parked_qty = 0.0
                for sec in pos_data.get("securities", []):
                    figi = sec.get("figi", "")
                    qty = float(sec.get("balance", 0))
                    if qty <= 0:
                        continue
                    ticker = self._figi_to_ticker.get(figi)
                    if not ticker:
                        continue
                    if ticker == self.parked_ticker or ticker in CASH_PARK_INSTRUMENTS:
                        parked_qty += qty
                        continue
                    spec = self.instruments.get(ticker)
                    lot_size = int(spec.lot_size) if spec else 1
                    existing = self.positions.get(ticker)
                    new_positions[ticker] = Position(
                        ticker=ticker,
                        side=Side.LONG,
                        lots=max(1, int(qty // max(1, lot_size))),
                        lot_size=lot_size,
                        shares=int(qty),
                        entry_price=existing.entry_price if existing else (spec.base_price if spec else 0.0),
                        entry_commission=existing.entry_commission if existing else 0.0,
                        strategy=existing.strategy if existing else "synced",
                        reason=existing.reason if existing else "account_sync",
                        opened_at=existing.opened_at if existing else datetime.now(timezone.utc),
                        stop_loss_price=existing.stop_loss_price if existing else None,
                        take_profit_price=existing.take_profit_price if existing else None,
                    )
                self.positions = new_positions
                self.parked_shares = parked_qty

            if pf_data:
                total_pf = _dec_q(pf_data.get("totalAmountPortfolio"))
                if total_pf > 0:
                    self._synced_total_equity = float(total_pf)
                for p in pf_data.get("positions", []):
                    figi = p.get("figi", "")
                    ticker = self._figi_to_ticker.get(figi)
                    if not ticker:
                        continue
                    avg_p = float(_dec_q(p.get("averagePositionPrice")))
                    cur_p = float(_dec_q(p.get("currentPrice")))
                    if ticker == self.parked_ticker and avg_p > 0:
                        self.parked_avg_price = avg_p
                    elif ticker in self.positions and avg_p > 0:
                        self.positions[ticker].entry_price = avg_p
                    if cur_p > 0 and ticker not in self.orderbooks:
                        # Seed minimal price reference if orderbook hasn't arrived yet
                        if ticker == self.parked_ticker and self.parked_avg_price <= 0:
                            self.parked_avg_price = cur_p

            now = datetime.now(timezone.utc)
            first_sync = not self._first_sync_done
            cash_flow = 0.0
            if self.trade_mode == "sandbox":
                cash_flow = 0.0 if first_sync else self._pending_cash_flow
                self._pending_cash_flow = 0.0
            elif self.trade_mode == "live" and self._last_ops_sync_at is not None:
                from_dt = self._last_ops_sync_at - timedelta(minutes=2)
                ops_data = await self._post(
                    "tinkoff.public.invest.api.contract.v1.OperationsService/GetOperations",
                    {
                        "accountId": acc_id,
                        "from": from_dt.isoformat(),
                        "to": now.isoformat(),
                        "state": "OPERATION_STATE_EXECUTED",
                    },
                )
                for op in (ops_data or {}).get("operations", []):
                    op_id = str(op.get("id", ""))
                    if op_id:
                        if op_id in self._seen_operation_ids:
                            continue
                        self._seen_operation_ids.add(op_id)
                        if len(self._seen_operation_ids) > 2000:
                            self._seen_operation_ids = set(list(self._seen_operation_ids)[-1000:])
                    op_type = op.get("operationType", "")
                    if op_type in ("OPERATION_TYPE_INPUT", "OPERATION_TYPE_OUTPUT"):
                        amt = float(_dec_q(op.get("payment")))
                        cash_flow += amt if op_type == "OPERATION_TYPE_INPUT" else -abs(amt)
            self._last_ops_sync_at = now

            synced_equity = self.get_equity()
            if first_sync and synced_equity > 0:
                self._first_sync_done = True
                self.initial_balance = synced_equity
                self._peak_equity = synced_equity
                self._max_drawdown = 0.0
                self._max_drawdown_pct = 0.0

            self.last_sync_at = now
            self.needs_sync = False
            self._update_drawdown()
            return {
                "cash": self.cash,
                "equity": synced_equity,
                "cash_flow": cash_flow,
                "first_sync": first_sync,
                "synced": True,
            }

    async def check_trading_status(self, ticker: str, order_type: str = "MARKET") -> tuple[bool, str]:
        figi = self._resolve_figi(ticker)
        if not figi:
            return False, f"unknown_figi:{ticker}"
        cache_key = f"{figi}:{order_type}"
        now = datetime.now(timezone.utc)
        cached = self._status_cache.get(cache_key)
        if cached and (now - cached[0]).total_seconds() < 20.0:
            return cached[1], cached[2]
        data = await self._post(
            "tinkoff.public.invest.api.contract.v1.MarketDataService/GetTradingStatus",
            {"figi": figi},
        )
        if not data:
            return False, f"trading_status_unavailable:{self.last_error}"
        status = data.get("tradingStatus", "")
        if status != "SECURITY_TRADING_STATUS_NORMAL_TRADING":
            return False, f"trading_status:{status}"
        if not data.get("apiTradeAvailableFlag", False):
            return False, "api_trade_disabled"
        if order_type == "MARKET" and not data.get("marketOrderAvailableFlag", False):
            return False, "market_order_disabled"
        if order_type == "LIMIT" and not data.get("limitOrderAvailableFlag", False):
            return False, "limit_order_disabled"
        res = (True, "OK")
        self._status_cache[cache_key] = (now, *res)
        return res

    async def _submit_order(
        self,
        ticker: str,
        direction: str,
        lots: int,
        order_type: str = "MARKET",
        limit_price: float | None = None,
    ) -> dict | None:
        figi = self._resolve_figi(ticker)
        if not figi or lots <= 0:
            return None
        acc_id = await self.ensure_account()
        if not acc_id:
            return None

        ok, reason = await self.check_trading_status(ticker, order_type=order_type)
        if not ok:
            self.last_error = f"Торги {ticker} недоступны: {reason}"
            return None

        ob = self.orderbooks.get(ticker)
        spec = self.instruments.get(ticker) or CASH_PARK_INSTRUMENTS.get(ticker)
        lot_size = int(spec.lot_size) if spec else 1
        ref_price = limit_price or (ob.best_ask if ob and ob.best_ask > 0 else (spec.base_price if spec else 0.0))
        est_notional = lots * lot_size * ref_price
        if est_notional > self.max_single_order_rub:
            self.last_error = f"Ордер {ticker} ({est_notional:.0f} ₽) превышает лимит {self.max_single_order_rub:.0f} ₽"
            return None

        order_id = str(uuid.uuid4())
        payload: dict = {
            "figi": figi,
            "quantity": int(lots),
            "direction": direction,
            "accountId": acc_id,
            "orderType": "ORDER_TYPE_LIMIT" if order_type == "LIMIT" else "ORDER_TYPE_MARKET",
            "orderId": order_id,
        }
        if order_type == "LIMIT" and limit_price is not None:
            payload["price"] = _float_to_quotation(limit_price)

        method = (
            "tinkoff.public.invest.api.contract.v1.OrdersService/PostOrder"
            if self.trade_mode == "live"
            else "tinkoff.public.invest.api.contract.v1.SandboxService/PostSandboxOrder"
        )
        res = await self._post(method, payload)
        if res is None:
            self.needs_sync = True
            self.last_order_id = order_id
            self.last_error = f"{self.last_error or 'Order network/timeout error'} (order_id={order_id})"
        return res

    async def park_idle_cash_async(self, buffer_rub: float = 100.0, min_sweep_rub: float = 1000.0) -> int:
        if not self.park_cash_enabled:
            return 0
        ob = self.orderbooks.get(self.parked_ticker)
        spec = self.instruments.get(self.parked_ticker) or CASH_PARK_INSTRUMENTS.get(self.parked_ticker)
        ask_price = ob.best_ask if (ob and ob.best_ask > 0) else (spec.base_price if spec else 0.0)
        if ask_price <= 0:
            return 0

        free_cash = self.cash - self.get_reserved_cash() - buffer_rub
        unit_cost = ask_price * (1.0 + self.park_commission_rate)
        if free_cash < max(unit_cost, min_sweep_rub):
            return 0

        lots_to_buy = int(free_cash // unit_cost)
        if lots_to_buy <= 0:
            return 0

        res = await self._submit_order(
            ticker=self.parked_ticker,
            direction="ORDER_DIRECTION_BUY",
            lots=lots_to_buy,
            order_type="MARKET",
        )
        if not res:
            return 0

        filled_lots = int(res.get("lotsExecuted", lots_to_buy))
        exec_price = float(_dec_q(res.get("executedOrderPrice"))) or ask_price
        comm = float(_dec_q(res.get("executedCommission")))
        if filled_lots <= 0:
            return 0

        total_cost = filled_lots * exec_price + comm
        total_shares = self.parked_shares + filled_lots
        self.parked_avg_price = (
            (self.parked_shares * self.parked_avg_price) + (filled_lots * exec_price)
        ) / total_shares
        self.parked_shares = float(total_shares)
        self.cash = max(0.0, self.cash - total_cost)
        self._update_drawdown()
        return filled_lots

    async def _unpark_cash_async(self, needed_cash: float) -> float:
        if needed_cash <= 0 or self.parked_shares <= 0:
            return 0.0
        ob = self.orderbooks.get(self.parked_ticker)
        spec = self.instruments.get(self.parked_ticker) or CASH_PARK_INSTRUMENTS.get(self.parked_ticker)
        bid_price = ob.best_bid if (ob and ob.best_bid > 0) else (self.parked_avg_price or (spec.base_price if spec else 0.0))
        if bid_price <= 0:
            return 0.0

        net_per_share = bid_price * (1.0 - self.park_commission_rate)
        # Небольшой запас +0.5% против сдвига стакана при продаже фонда
        shares_needed = int(((needed_cash * 1.005) / net_per_share) + 0.999999)
        lots_to_sell = min(int(self.parked_shares), max(1, shares_needed))
        if lots_to_sell <= 0:
            return 0.0

        res = await self._submit_order(
            ticker=self.parked_ticker,
            direction="ORDER_DIRECTION_SELL",
            lots=lots_to_sell,
            order_type="MARKET",
        )
        if not res:
            return 0.0

        filled_lots = int(res.get("lotsExecuted", lots_to_sell))
        exec_price = float(_dec_q(res.get("executedOrderPrice"))) or bid_price
        comm = float(_dec_q(res.get("executedCommission")))
        proceeds = max(0.0, filled_lots * exec_price - comm)
        self.parked_shares = max(0.0, self.parked_shares - filled_lots)
        if self.parked_shares <= 0:
            self.parked_avg_price = 0.0
        self.cash += proceeds
        return proceeds

    async def open_position_async(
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
        ref_price = ob.best_ask if (ob and side == Side.LONG) else (ob.best_bid if ob else 0.0)
        if ref_price <= 0:
            return None

        est_cost = lots * lot_size * ref_price * (1.0 + self.commission_rate)
        if side == Side.LONG and self.cash < est_cost and self.park_cash_enabled and self.parked_shares > 0:
            await self._unpark_cash_async(est_cost - self.cash)

        if side == Side.LONG and self.cash < est_cost:
            return None

        direction = "ORDER_DIRECTION_BUY" if side == Side.LONG else "ORDER_DIRECTION_SELL"
        res = await self._submit_order(ticker=ticker, direction=direction, lots=lots, order_type="MARKET")
        if not res:
            return None

        filled_lots = int(res.get("lotsExecuted", lots))
        if filled_lots <= 0:
            return None
        exec_price = float(_dec_q(res.get("executedOrderPrice"))) or ref_price
        comm = float(_dec_q(res.get("executedCommission"))) or (filled_lots * lot_size * exec_price * self.commission_rate)
        shares = filled_lots * lot_size

        if side == Side.LONG:
            self.cash = max(0.0, self.cash - (shares * exec_price + comm))
        else:
            self.cash += max(0.0, shares * exec_price - comm)

        pos = Position(
            ticker=ticker,
            side=side,
            lots=filled_lots,
            lot_size=lot_size,
            shares=shares,
            entry_price=exec_price,
            entry_commission=comm,
            strategy=strategy,
            reason=reason,
            opened_at=ob.timestamp if ob else datetime.now(timezone.utc),
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
        )
        self.positions[ticker] = pos
        self._update_drawdown()
        return pos

    async def close_position_async(self, ticker: str, reason: str) -> ClosedTrade | None:
        pos = self.positions.get(ticker)
        if not pos:
            return None
        ob = self.orderbooks.get(ticker)
        ref_price = (ob.best_bid if pos.side == Side.LONG else ob.best_ask) if ob else pos.entry_price
        direction = "ORDER_DIRECTION_SELL" if pos.side == Side.LONG else "ORDER_DIRECTION_BUY"

        res = await self._submit_order(ticker=ticker, direction=direction, lots=pos.lots, order_type="MARKET")
        if not res:
            return None

        executed_lots = int(res.get("lotsExecuted", pos.lots))
        if executed_lots <= 0:
            return None
        executed_lots = min(executed_lots, pos.lots)
        closed_shares = min(pos.shares, executed_lots * pos.lot_size)
        entry_comm_part = pos.entry_commission * (closed_shares / pos.shares) if pos.shares > 0 else 0.0

        exit_price = float(_dec_q(res.get("executedOrderPrice"))) or ref_price
        exit_comm = float(_dec_q(res.get("executedCommission"))) or (closed_shares * exit_price * self.commission_rate)
        gross_pnl = (
            (exit_price - pos.entry_price) * closed_shares
            if pos.side == Side.LONG
            else (pos.entry_price - exit_price) * closed_shares
        )
        total_comm = entry_comm_part + exit_comm
        net_pnl = gross_pnl - total_comm

        if pos.side == Side.LONG:
            self.cash += closed_shares * exit_price - exit_comm
        else:
            self.cash = max(0.0, self.cash - (closed_shares * exit_price + exit_comm))

        trade = ClosedTrade(
            ticker=pos.ticker,
            side=pos.side,
            lots=executed_lots,
            shares=closed_shares,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            gross_pnl=gross_pnl,
            commission=total_comm,
            net_pnl=net_pnl,
            strategy=pos.strategy,
            entry_reason=pos.reason,
            exit_reason=reason,
            opened_at=pos.opened_at,
            closed_at=ob.timestamp if ob else datetime.now(timezone.utc),
        )
        if executed_lots < pos.lots:
            pos.lots -= executed_lots
            pos.shares = max(0, pos.shares - closed_shares)
            pos.entry_commission = max(0.0, pos.entry_commission - entry_comm_part)
            self.needs_sync = True
        else:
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

    # --- Синхронные методы BaseBroker (для единого интерфейса и UI snapshot) ---

    def update_orderbook(self, orderbook: OrderBook) -> None:
        self.orderbooks[orderbook.ticker] = orderbook
        self._update_drawdown()

    async def open_position(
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
        return await self.open_position_async(
            ticker=ticker,
            side=side,
            lots=lots,
            lot_size=lot_size,
            strategy=strategy,
            reason=reason,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
        )

    async def close_position(self, ticker: str, reason: str = "signal") -> ClosedTrade | None:
        return await self.close_position_async(ticker=ticker, reason=reason)

    async def place_limit_order(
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
        return None

    async def process_pending_orders(self, orderbook: OrderBook, now: datetime | None = None) -> Position | None:
        return None

    async def cancel_pending_order(self, ticker: str) -> PendingLimitOrder | None:
        return self.pending_orders.pop(ticker, None)

    def get_reserved_cash(self) -> float:
        return sum(o.lots * o.lot_size * o.limit_price * (1.0 + self.commission_rate) for o in self.pending_orders.values())

    def get_parked_value(self) -> float:
        if self.parked_shares <= 0:
            return 0.0
        ob = self.orderbooks.get(self.parked_ticker)
        price = ob.best_bid if (ob and ob.best_bid > 0) else self.parked_avg_price
        return self.parked_shares * price

    async def park_idle_cash(self, buffer_rub: float = 50.0, min_sweep_rub: float = 0.0) -> int:
        return await self.park_idle_cash_async(buffer_rub=buffer_rub, min_sweep_rub=min_sweep_rub)

    def get_unrealized_pnl(self, ticker: str | None = None) -> float:
        total = 0.0
        items = [(ticker, self.positions[ticker])] if ticker and ticker in self.positions else self.positions.items()
        for sym, pos in items:
            ob = self.orderbooks.get(sym)
            if not ob:
                continue
            mark = ob.best_bid if pos.side == Side.LONG else ob.best_ask
            if mark <= 0:
                continue
            total += (mark - pos.entry_price) * pos.shares if pos.side == Side.LONG else (pos.entry_price - mark) * pos.shares
        return total

    def get_equity(self) -> float:
        locked = sum(pos.shares * pos.entry_price for pos in self.positions.values())
        calc = self.cash + self.get_parked_value() + locked + self.get_unrealized_pnl()
        if calc == 0 and self._synced_total_equity:
            return self._synced_total_equity
        return calc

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
        self.equity_curve.append(
            {
                "ts": t.isoformat(),
                "time_str": t.astimezone().strftime("%H:%M:%S"),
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
        pf = (gross_profit / gross_loss) if gross_loss > 0 else (99.9 if gross_profit > 0 else 0.0)
        return BrokerStats(
            initial_balance=self.initial_balance,
            cash=round(self.cash, 2),
            equity=round(self.get_equity(), 2),
            realized_gross_pnl=round(sum(t.gross_pnl for t in self.closed_trades), 2),
            unrealized_pnl=round(self.get_unrealized_pnl(), 2),
            net_pnl=round(sum(t.net_pnl for t in self.closed_trades), 2),
            total_commission=round(
                sum(t.commission for t in self.closed_trades) + sum(p.entry_commission for p in self.positions.values()),
                2,
            ),
            total_trades=total_trades,
            winning_trades=len(winning),
            losing_trades=len(losing),
            winrate=round((len(winning) / total_trades) * 100.0, 2) if total_trades > 0 else 0.0,
            profit_factor=round(pf, 2),
            max_drawdown=round(self._max_drawdown, 2),
            max_drawdown_pct=round(self._max_drawdown_pct, 2),
        )

    def get_analytics(self) -> dict:
        return {
            "avg_duration_sec": 0.0,
            "avg_trade_pnl": 0.0,
            "best_trade_pnl": max((t.net_pnl for t in self.closed_trades), default=0.0),
            "worst_trade_pnl": min((t.net_pnl for t in self.closed_trades), default=0.0),
            "by_ticker": [],
            "by_strategy": [],
        }

    def export_trades_csv(self) -> str:
        return "closed_at,ticker,side,lots,shares,entry_price,exit_price,gross_pnl,commission,net_pnl,strategy,entry_reason,exit_reason\n"

    def export_trades_json(self) -> list[dict]:
        return []
