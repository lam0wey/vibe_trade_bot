import json
import uuid
import httpx
import pytest

from src.config import InstrumentSpec
from src.core.models import OrderBook, OrderBookLevel, Side
from src.core.tinvest_broker import TInvestBroker


INSTRUMENTS = {
    "SBER": InstrumentSpec(ticker="SBER", figi="BBG004730N88", name="Сбербанк", lot_size=10, min_price_step=0.01, base_price=285.0),
    "TMON": InstrumentSpec(ticker="TMON", figi="TCS10A106DL2", name="Т-Капитал Денежный рынок", lot_size=1, min_price_step=0.01, base_price=140.0),
}


def _make_mock_transport(handlers: dict):
    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.split("/rest/")[-1]
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        fn = handlers.get(path)
        if fn is None:
            return httpx.Response(404, json={"message": f"Unhandled {path}"})
        status, data = fn(body)
        return httpx.Response(status, json=data)

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_live_guard_blocks_live_orders_without_explicit_confirmation_or_token():
    # 1. sandbox mode cannot route to live
    b_sandbox = TInvestBroker(token="t.sandbox", trade_mode="sandbox", allow_live_trading=True, instruments=INSTRUMENTS)
    with pytest.raises(PermissionError):
        b_sandbox.assert_live_allowed()

    # 2. live mode without allow_live_trading=True is blocked
    b_live_unconfirmed = TInvestBroker(
        token="t.live", trade_mode="live", allow_live_trading=False, account_id="acc-1", instruments=INSTRUMENTS
    )
    with pytest.raises(PermissionError):
        b_live_unconfirmed.assert_live_allowed()

    # 3. live mode without token is blocked
    b_live_no_token = TInvestBroker(
        token="", trade_mode="live", allow_live_trading=True, account_id="acc-1", instruments=INSTRUMENTS
    )
    with pytest.raises(PermissionError):
        b_live_no_token.assert_live_allowed()


@pytest.mark.asyncio
async def test_sandbox_sync_picks_up_rub_deposit_and_positions():
    rub_balance = {"units": "20000", "nano": 0}
    calls = []

    def get_accounts(_body):
        calls.append("GetSandboxAccounts")
        return 200, {"accounts": [{"id": "sbx-1", "status": "ACCOUNT_STATUS_OPEN"}]}

    def get_positions(_body):
        calls.append("GetSandboxPositions")
        return 200, {
            "money": [{"currency": "rub", **rub_balance}],
            "blocked": [],
            "securities": [
                {"figi": "BBG004730N88", "balance": "20", "blocked": "0"},
                {"figi": "TCS10A106DL2", "balance": "100", "blocked": "0"},
            ],
        }

    def get_portfolio(_body):
        calls.append("GetSandboxPortfolio")
        return 200, {
            "totalAmountPortfolio": {"currency": "rub", "units": "39700", "nano": 0},
            "positions": [
                {"figi": "BBG004730N88", "quantity": {"units": "20", "nano": 0}, "averagePositionPrice": {"units": "285", "nano": 0}, "currentPrice": {"units": "290", "nano": 0}},
                {"figi": "TCS10A106DL2", "quantity": {"units": "100", "nano": 0}, "averagePositionPrice": {"units": "139", "nano": 0}, "currentPrice": {"units": "140", "nano": 0}},
            ],
        }

    transport = _make_mock_transport(
        {
            "tinkoff.public.invest.api.contract.v1.SandboxService/GetSandboxAccounts": get_accounts,
            "tinkoff.public.invest.api.contract.v1.SandboxService/GetSandboxPositions": get_positions,
            "tinkoff.public.invest.api.contract.v1.SandboxService/GetSandboxPortfolio": get_portfolio,
        }
    )
    broker = TInvestBroker(token="t.sandbox", trade_mode="sandbox", instruments=INSTRUMENTS, transport=transport)
    await broker.sync_account()

    assert broker.account_id == "sbx-1"
    assert broker.cash == pytest.approx(20_000.0)
    assert "SBER" in broker.positions
    assert broker.positions["SBER"].shares == 20
    assert broker.parked_shares == 100.0

    # Имитируем пополнение рублями (+50 000 RUB) без перезапуска бота
    rub_balance["units"] = "70000"
    await broker.sync_account()
    assert broker.cash == pytest.approx(70_000.0)


@pytest.mark.asyncio
async def test_post_order_checks_trading_status_and_sends_idempotency_key():
    posted_orders = []
    status_state = {"status": "SECURITY_TRADING_STATUS_BREAK_IN_TRADING", "market": False}

    def get_accounts(_body):
        return 200, {"accounts": [{"id": "sbx-1", "status": "ACCOUNT_STATUS_OPEN"}]}

    def get_status(_body):
        return 200, {
            "figi": "BBG004730N88",
            "tradingStatus": status_state["status"],
            "marketOrderAvailableFlag": status_state["market"],
            "limitOrderAvailableFlag": True,
            "apiTradeAvailableFlag": True,
        }

    def post_order(body):
        posted_orders.append(body)
        return 200, {
            "orderId": body["orderId"],
            "executionReportStatus": "EXECUTION_REPORT_STATUS_FILL",
            "lotsExecuted": body["quantity"],
            "executedOrderPrice": {"units": "285", "nano": 0},
            "executedCommission": {"units": "1", "nano": 425000000},
        }

    transport = _make_mock_transport(
        {
            "tinkoff.public.invest.api.contract.v1.SandboxService/GetSandboxAccounts": get_accounts,
            "tinkoff.public.invest.api.contract.v1.MarketDataService/GetTradingStatus": get_status,
            "tinkoff.public.invest.api.contract.v1.SandboxService/PostSandboxOrder": post_order,
        }
    )
    broker = TInvestBroker(token="t.sandbox", trade_mode="sandbox", instruments=INSTRUMENTS, transport=transport)
    broker.cash = 50_000.0
    broker.account_id = "sbx-1"
    broker.update_orderbook(
        OrderBook(
            ticker="SBER",
            timestamp=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
            bids=[OrderBookLevel(price=284.9, quantity=100)],
            asks=[OrderBookLevel(price=285.0, quantity=100)],
        )
    )

    # 1. На клиринге ордер отклоняется до PostSandboxOrder
    res_blocked = await broker.open_position_async(
        ticker="SBER", side=Side.LONG, lots=1, lot_size=10, strategy="supertrend", reason="test"
    )
    assert res_blocked is None
    assert len(posted_orders) == 0

    # 2. Когда торги открыты — отправляется PostSandboxOrder с валидным UUID orderId
    status_state["status"] = "SECURITY_TRADING_STATUS_NORMAL_TRADING"
    status_state["market"] = True
    res_ok = await broker.open_position_async(
        ticker="SBER", side=Side.LONG, lots=1, lot_size=10, strategy="supertrend", reason="test"
    )
    assert res_ok is not None
    assert len(posted_orders) == 1
    uuid.UUID(posted_orders[0]["orderId"])  # валидный UUID4 idempotency_key


@pytest.mark.asyncio
async def test_sandbox_cash_sweep_parks_and_unparks_before_buy():
    posted_orders = []

    def get_status(_body):
        return 200, {
            "tradingStatus": "SECURITY_TRADING_STATUS_NORMAL_TRADING",
            "marketOrderAvailableFlag": True,
            "limitOrderAvailableFlag": True,
            "apiTradeAvailableFlag": True,
        }

    def post_order(body):
        posted_orders.append(body)
        price = 140 if body["figi"] == "TCS10A106DL2" else 285
        return 200, {
            "orderId": body["orderId"],
            "executionReportStatus": "EXECUTION_REPORT_STATUS_FILL",
            "lotsExecuted": body["quantity"],
            "executedOrderPrice": {"units": str(price), "nano": 0},
            "executedCommission": {"units": "0", "nano": 0},
        }

    transport = _make_mock_transport(
        {
            "tinkoff.public.invest.api.contract.v1.MarketDataService/GetTradingStatus": get_status,
            "tinkoff.public.invest.api.contract.v1.SandboxService/PostSandboxOrder": post_order,
        }
    )
    broker = TInvestBroker(
        token="t.sandbox",
        trade_mode="sandbox",
        account_id="sbx-1",
        park_cash_enabled=True,
        parked_ticker="TMON",
        instruments=INSTRUMENTS,
        transport=transport,
    )
    broker.cash = 10_000.0
    now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
    broker.update_orderbook(OrderBook(ticker="TMON", timestamp=now, bids=[OrderBookLevel(140.0, 1000)], asks=[OrderBookLevel(140.0, 1000)]))
    broker.update_orderbook(OrderBook(ticker="SBER", timestamp=now, bids=[OrderBookLevel(285.0, 100)], asks=[OrderBookLevel(285.0, 100)]))

    parked = await broker.park_idle_cash_async(buffer_rub=100.0, min_sweep_rub=1000.0)
    assert parked > 0
    assert broker.parked_shares == parked
    assert posted_orders[-1]["figi"] == "TCS10A106DL2"
    assert posted_orders[-1]["direction"] == "ORDER_DIRECTION_BUY"

    # Теперь покупаем 2 лота SBER (5700 руб) — кэша мало, бот должен сначала продать TMON, потом купить SBER
    pos = await broker.open_position_async(
        ticker="SBER", side=Side.LONG, lots=2, lot_size=10, strategy="supertrend", reason="signal"
    )
    assert pos is not None
    assert posted_orders[-2]["figi"] == "TCS10A106DL2"
    assert posted_orders[-2]["direction"] == "ORDER_DIRECTION_SELL"
    assert posted_orders[-1]["figi"] == "BBG004730N88"
    assert posted_orders[-1]["direction"] == "ORDER_DIRECTION_BUY"


@pytest.mark.asyncio
async def test_live_mode_requires_explicit_account_id_and_caches_trading_status():
    status_calls = 0

    def get_status(_body):
        nonlocal status_calls
        status_calls += 1
        return 200, {
            "tradingStatus": "SECURITY_TRADING_STATUS_NORMAL_TRADING",
            "marketOrderAvailableFlag": True,
            "limitOrderAvailableFlag": True,
            "apiTradeAvailableFlag": True,
        }

    transport = _make_mock_transport(
        {"tinkoff.public.invest.api.contract.v1.MarketDataService/GetTradingStatus": get_status}
    )

    # В live без явного account_id доступ должен быть заблокирован (никакого автовыбора accounts[0])
    b_live_no_acc = TInvestBroker(
        token="t.live",
        trade_mode="live",
        allow_live_trading=True,
        account_id="",
        instruments=INSTRUMENTS,
        transport=transport,
    )
    with pytest.raises(PermissionError):
        await b_live_no_acc.ensure_account()

    # Кэширование GetTradingStatus (2 вызова подряд -> 1 HTTP-запрос)
    ok1, _ = await b_live_no_acc.check_trading_status("SBER", "MARKET")
    ok2, _ = await b_live_no_acc.check_trading_status("SBER", "MARKET")
    assert ok1 is True and ok2 is True
    assert status_calls == 1


@pytest.mark.asyncio
async def test_pending_limit_order_has_uuid_order_id_and_engine_uses_async_paper_broker():
    from src.core.broker import AsyncPaperBroker
    from src.core.engine import TradingEngine
    from src.core.models import PendingLimitOrder

    order = PendingLimitOrder(
        ticker="SBER", side=Side.LONG, lots=1, lot_size=10, limit_price=285.0, strategy="test", reason="test"
    )
    uuid.UUID(order.order_id)
    assert order.broker_order_id is None

    engine = TradingEngine(feed_mode="mock", trade_mode="paper")
    assert isinstance(engine.broker, AsyncPaperBroker)
    assert hasattr(engine, "_state_lock")
    await engine.feed.close()


@pytest.mark.asyncio
async def test_tinvest_close_position_creates_closed_trade_without_type_error():
    def get_status(_body):
        return 200, {
            "tradingStatus": "SECURITY_TRADING_STATUS_NORMAL_TRADING",
            "marketOrderAvailableFlag": True,
            "limitOrderAvailableFlag": True,
            "apiTradeAvailableFlag": True,
        }

    def post_order(body):
        px = "285" if body["direction"] == "ORDER_DIRECTION_BUY" else "290"
        return 200, {
            "orderId": body["orderId"],
            "executionReportStatus": "EXECUTION_REPORT_STATUS_FILL",
            "lotsExecuted": body["quantity"],
            "executedOrderPrice": {"units": px, "nano": 0},
            "executedCommission": {"units": "1", "nano": 450000000},
        }

    transport = _make_mock_transport(
        {
            "tinkoff.public.invest.api.contract.v1.MarketDataService/GetTradingStatus": get_status,
            "tinkoff.public.invest.api.contract.v1.SandboxService/PostSandboxOrder": post_order,
        }
    )
    broker = TInvestBroker(token="t.sandbox", trade_mode="sandbox", account_id="sbx-1", instruments=INSTRUMENTS, transport=transport)
    broker.cash = 50_000.0
    now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
    broker.update_orderbook(OrderBook("SBER", now, [OrderBookLevel(285.0, 100)], [OrderBookLevel(285.0, 100)]))

    pos = await broker.open_position_async("SBER", Side.LONG, lots=1, lot_size=10, strategy="supertrend", reason="entry")
    assert pos is not None
    assert "SBER" in broker.positions

    trade = await broker.close_position_async("SBER", reason="take_profit")
    assert trade is not None
    assert trade.ticker == "SBER"
    assert trade.net_pnl > 0
    assert "SBER" not in broker.positions


@pytest.mark.asyncio
async def test_first_sync_below_initial_balance_resets_kill_switch_baseline():
    from src.core.engine import TradingEngine

    def get_accounts(_body):
        return 200, {"accounts": [{"id": "sbx-1", "status": "ACCOUNT_STATUS_OPEN"}]}

    def get_positions(_body):
        return 200, {"money": [{"currency": "rub", "units": "40000", "nano": 0}], "blocked": [], "securities": []}

    def get_portfolio(_body):
        return 200, {"totalAmountPortfolio": {"currency": "rub", "units": "40000", "nano": 0}, "positions": []}

    transport = _make_mock_transport(
        {
            "tinkoff.public.invest.api.contract.v1.SandboxService/GetSandboxAccounts": get_accounts,
            "tinkoff.public.invest.api.contract.v1.SandboxService/GetSandboxPositions": get_positions,
            "tinkoff.public.invest.api.contract.v1.SandboxService/GetSandboxPortfolio": get_portfolio,
        }
    )
    engine = TradingEngine(feed_mode="mock", trade_mode="paper", initial_balance=100_000.0)
    engine.trade_mode = "sandbox"
    engine.broker = TInvestBroker(
        token="t.sandbox", trade_mode="sandbox", initial_balance=100_000.0, instruments=INSTRUMENTS, transport=transport
    )
    res = await engine.sync_account()
    assert res["first_sync"] is True
    assert engine.broker.initial_balance == pytest.approx(40_000.0)

    now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
    ob = OrderBook("SBER", now, [OrderBookLevel(285.0, 100)], [OrderBookLevel(285.1, 100)])
    allowed, reason = engine.risk.can_open("SBER", ob, equity=40_000.0, initial_balance=engine.broker.initial_balance, now=now)
    assert allowed is True, reason
    assert engine.risk.kill_switch_active is False
    await engine.feed.close()


def test_engine_uses_sandbox_token_over_readonly_token(monkeypatch):
    from src.config import settings
    from src.core.engine import TradingEngine

    monkeypatch.setattr(settings, "tinvest_readonly_token", "t.readonly")
    monkeypatch.setattr(settings, "tinvest_sandbox_token", "t.sandbox_dedicated")
    monkeypatch.setattr(settings, "tinvest_token", "t.fallback")

    engine = TradingEngine(feed_mode="mock", trade_mode="sandbox")
    assert isinstance(engine.broker, TInvestBroker)
    assert engine.broker.token == "t.sandbox_dedicated"
    assert engine.set_execution_mode("limit")[0] is False


