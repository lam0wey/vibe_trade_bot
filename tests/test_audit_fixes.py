import asyncio
from datetime import datetime, timedelta, timezone
import json
import httpx
import pytest

from src.core.backtester import Backtester, generate_synthetic_candles
from src.core.engine import TradingEngine
from src.core.models import OrderBook, OrderBookLevel, Position, Side
from src.core.risk_manager import RiskConfig, RiskManager
from src.core.tinvest_broker import TInvestBroker


def _make_mock_transport(balance_rub: int = 100_000, open_new_account: bool = False):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/GetSandboxAccounts"):
            accounts = [] if open_new_account else [{"id": "sbx-1", "status": "ACCOUNT_STATUS_OPEN"}]
            return httpx.Response(200, json={"accounts": accounts})
        if path.endswith("/OpenSandboxAccount"):
            return httpx.Response(200, json={"accountId": "sbx-new"})
        if path.endswith("/SandboxPayIn"):
            return httpx.Response(200, json={"balance": {"currency": "rub", "units": str(balance_rub), "nano": 0}})
        if path.endswith("/GetSandboxPositions"):
            return httpx.Response(
                200,
                json={"money": [{"currency": "rub", "units": str(balance_rub), "nano": 0}], "blocked": [], "securities": []},
            )
        if path.endswith("/GetSandboxPortfolio"):
            return httpx.Response(
                200,
                json={"totalAmountPortfolio": {"currency": "rub", "units": str(balance_rub), "nano": 0}, "positions": []},
            )
        if path.endswith("/GetTradingStatus"):
            return httpx.Response(
                200,
                json={
                    "tradingStatus": "SECURITY_TRADING_STATUS_NORMAL_TRADING",
                    "apiTradeAvailableFlag": True,
                    "marketOrderAvailableFlag": True,
                    "limitOrderAvailableFlag": True,
                },
            )
        if path.endswith("/PostSandboxOrder"):
            body = json.loads(request.content.decode())
            return httpx.Response(
                200,
                json={
                    "lotsExecuted": body["quantity"],
                    "executedOrderPrice": {"units": "300", "nano": 0},
                    "executedCommission": {"units": "1", "nano": 500000000},
                },
            )
        return httpx.Response(404, text="not mocked")

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_first_sync_new_sandbox_account_does_not_trigger_kill_switch():
    """Баг №1: при открытии нового sandbox-счёта first_sync + SandboxPayIn не должны удваивать _day_start_equity."""
    engine = TradingEngine(feed_mode="mock", trade_mode="paper", initial_balance=100_000.0)
    broker = TInvestBroker(
        token="sandbox-tok",
        trade_mode="sandbox",
        initial_balance=100_000.0,
        transport=_make_mock_transport(balance_rub=100_000, open_new_account=True),
    )
    engine.trade_mode = "sandbox"
    engine.broker = broker

    await engine.sync_account()
    ob = OrderBook(
        ticker="SBER",
        timestamp=datetime.now(timezone.utc),
        bids=[OrderBookLevel(price=300.0, quantity=10)],
        asks=[OrderBookLevel(price=300.1, quantity=10)],
    )
    allowed, reason = engine.risk.can_open("SBER", ob, equity=broker.get_equity(), initial_balance=broker.initial_balance)
    await broker.close()
    await engine.feed.close()

    assert allowed is True, f"Ложный kill-switch после первого sync_account: {reason}"


@pytest.mark.asyncio
async def test_tinvest_close_position_creates_closed_trade_cleanly():
    """Проверка фикса TypeError (lot_size) и удаления позиции."""
    broker = TInvestBroker(
        token="sandbox-tok",
        trade_mode="sandbox",
        account_id="sbx-1",
        transport=_make_mock_transport(balance_rub=100_000),
    )
    broker.positions["SBER"] = Position(
        ticker="SBER",
        side=Side.LONG,
        lots=1,
        lot_size=10,
        shares=10,
        entry_price=290.0,
        entry_commission=1.45,
        strategy="test",
        reason="unit",
    )
    trade = await broker.close_position("SBER", reason="take_profit")
    await broker.close()

    assert trade is not None
    assert "SBER" not in broker.positions
    assert trade.net_pnl > 0


@pytest.mark.asyncio
async def test_live_order_blocked_without_explicit_allow():
    """Security: OrdersService/PostOrder должен падать с PermissionError при allow_live_trading=False."""
    broker = TInvestBroker(
        token="live-tok",
        trade_mode="live",
        allow_live_trading=False,
        account_id="live-acc-1",
        transport=_make_mock_transport(),
    )
    with pytest.raises(PermissionError):
        broker.assert_live_allowed()
    await broker.close()


def test_backtester_cash_sweep_respects_cooldown():
    """Проверка работы Cash Sweep с should_sweep() в Backtester."""
    candles = generate_synthetic_candles(ticker="SBER", count=60, seed=7)
    bt = Backtester(initial_balance=100_000.0, cash_sweep_enabled=True, cash_sweep_ticker="TMON")
    cfg = RiskConfig(cash_sweep_enabled=True, sweep_min_rub=5000.0, sweep_buffer_pct=15.0, sweep_cooldown_sec=600.0)
    res = bt.run(candles=candles, strategy_name="impulse_vwap", risk_config=cfg)
    assert res["parked_value"] > 0


@pytest.mark.asyncio
async def test_live_operations_dedup_and_partial_close():
    """Баг №3 и частичное исполнение при закрытии."""
    ops_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal ops_calls
        path = request.url.path
        if path.endswith("/GetPositions"):
            return httpx.Response(200, json={"money": [{"currency": "rub", "units": "50000", "nano": 0}], "blocked": [], "securities": []})
        if path.endswith("/GetPortfolio"):
            return httpx.Response(200, json={"totalAmountPortfolio": {"currency": "rub", "units": "50000", "nano": 0}, "positions": []})
        if path.endswith("/GetOperations"):
            ops_calls += 1
            return httpx.Response(
                200,
                json={
                    "operations": [
                        {"id": "op-1", "operationType": "OPERATION_TYPE_INPUT", "payment": {"units": "10000", "nano": 0}},
                    ]
                },
            )
        if path.endswith("/GetTradingStatus"):
            return httpx.Response(
                200,
                json={"tradingStatus": "SECURITY_TRADING_STATUS_NORMAL_TRADING", "apiTradeAvailableFlag": True, "marketOrderAvailableFlag": True},
            )
        if path.endswith("/PostOrder"):
            return httpx.Response(
                200,
                json={
                    "orderId": "ord-1",
                    "lotsExecuted": 1,  # из 3 запрошенных исполнился только 1 лот
                    "executedOrderPrice": {"units": "300", "nano": 0},
                    "executedCommission": {"units": "1", "nano": 500000000},
                },
            )
        return httpx.Response(404, text="not mocked")

    broker = TInvestBroker(
        token="live-tok",
        trade_mode="live",
        allow_live_trading=True,
        account_id="live-1",
        transport=httpx.MockTransport(handler),
    )
    res1 = await broker.sync_account()
    assert res1["first_sync"] is True
    res2 = await broker.sync_account()
    assert res2["cash_flow"] == pytest.approx(10_000.0)
    # Повторный sync с той же операцией op-1 в окне перекрытия не должен учитывать её дважды
    res3 = await broker.sync_account()
    assert res3["cash_flow"] == pytest.approx(0.0)

    # Частичное закрытие 1 из 3 лотов
    broker.positions["SBER"] = Position(
        ticker="SBER", side=Side.LONG, lots=3, lot_size=10, shares=30, entry_price=280.0, entry_commission=4.0, strategy="t", reason="r"
    )
    trade = await broker.close_position("SBER", reason="partial")
    await broker.close()
    assert trade is not None
    assert trade.lots == 1
    assert "SBER" in broker.positions
    assert broker.positions["SBER"].lots == 2
    assert broker.positions["SBER"].shares == 20


def test_should_sweep_does_not_start_cooldown_until_register_sweep():
    rm = RiskManager(RiskConfig(cash_sweep_enabled=True, sweep_min_rub=5000.0, sweep_buffer_pct=15.0, sweep_cooldown_sec=600.0))
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    # should_sweep не должен запускать cooldown до фактической покупки
    assert rm.should_sweep(free_rub=30_000.0, equity=100_000.0, now=t0) > 0
    assert rm.should_sweep(free_rub=30_000.0, equity=100_000.0, now=t0 + timedelta(seconds=10)) > 0
    rm.register_sweep(t0 + timedelta(seconds=10))
    assert rm.should_sweep(free_rub=30_000.0, equity=100_000.0, now=t0 + timedelta(seconds=20)) == 0.0


def test_adaptive_and_dual_ema_warmup_with_hourly_and_daily_bars():
    from src.core.models import TradeTick
    from src.strategies.adaptive import AdaptiveTrendReversionStrategy
    from src.strategies.dual_ema import DualEMATrendStrategy

    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    adaptive = AdaptiveTrendReversionStrategy(bar_minutes=60)
    for h in range(45):
        adaptive.on_trade(TradeTick("BTCUSDT", t0 + timedelta(hours=h), 50000.0 + h * 100.0, 10, True))
    assert len(adaptive._bars["BTCUSDT"]) >= 40

    dual_ema = DualEMATrendStrategy(fast=12, slow=35)
    for d in range(50):
        dual_ema.on_trade(TradeTick("SBER", t0 + timedelta(days=d), 280.0 + d * 0.5, 10, True))
    assert dual_ema._compute_emas("SBER") is not None


@pytest.mark.asyncio
async def test_tinvest_feed_deduplicates_ticks_and_parses_trade_time():
    from src.config import InstrumentSpec
    from src.feeds.tinvest_feed import TInvestMarketFeed

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/GetOrderBook"):
            return httpx.Response(
                200,
                json={
                    "bids": [{"price": {"units": "285", "nano": 0}, "quantity": 10}],
                    "asks": [{"price": {"units": "285", "nano": 100000000}, "quantity": 10}],
                },
            )
        if path.endswith("/GetLastTrades"):
            return httpx.Response(
                200,
                json={
                    "trades": [
                        {
                            "time": "2026-12-07T10:00:01Z",
                            "price": {"units": "285", "nano": 0},
                            "quantity": 5,
                            "direction": "TRADE_DIRECTION_BUY",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    feed = TInvestMarketFeed(
        token="ro-tok",
        instruments={"SBER": InstrumentSpec("SBER", "BBG004730N88", "Сбербанк", 10, 0.01, 285.0)},
        transport=httpx.MockTransport(handler),
    )
    batch1 = await feed.fetch_batch()
    assert len(batch1) == 1
    assert len(batch1[0][1]) == 1
    assert batch1[0][1][0].timestamp == datetime(2026, 12, 7, 10, 0, 1, tzinfo=timezone.utc)

    # Повторный опрос тех же самых сделок не должен возвращать дубликаты
    batch2 = await feed.fetch_batch()
    assert len(batch2) == 1
    assert len(batch2[0][1]) == 0
    await feed.close()


def test_settings_tokens_use_secret_str():
    from src.config import Settings

    s = Settings(tinvest_live_token="super-secret-live-token")
    assert "super-secret-live-token" not in repr(s)
    assert s.effective_live_token == "super-secret-live-token"


