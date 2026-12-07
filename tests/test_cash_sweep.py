from datetime import datetime, timedelta, timezone

from src.core.backtester import Backtester, HistoricalCandle
from src.core.risk_manager import RiskConfig, RiskManager


def test_risk_manager_cash_sweep_threshold_and_equivalent():
    rm = RiskManager(
        RiskConfig(
            cash_sweep_enabled=True,
            cash_sweep_ticker="TMON",
            sweep_min_rub=1_000.0,
            sweep_buffer_rub=100.0,
            sweep_buffer_pct=0.0,
            sweep_cooldown_sec=0.0,
        )
    )
    assert rm.is_cash_equivalent("TMON") is True
    assert rm.is_cash_equivalent("LQDT") is True
    assert rm.is_cash_equivalent("SBER") is False

    # Ниже порога (1000 + 100 = 1100): не паркуем
    assert rm.should_sweep(free_rub=1_050.0, equity=1_050.0, reserved_cash=0.0) == 0.0
    # С учётом резерва под лимитку (free=3000, reserved=2000, buffer=100 -> 900 < 1000): не паркуем
    assert rm.should_sweep(free_rub=3_000.0, equity=3_000.0, reserved_cash=2_000.0) == 0.0
    # Достаточно кэша: 5000 - 100 = 4900
    assert rm.should_sweep(free_rub=5_000.0, equity=5_000.0, reserved_cash=0.0) == 4_900.0


def test_backtester_with_cash_sweep_improves_idle_return():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    # 120 дневных свечей боковика (сигналов на вход почти нет или мало -> кэш сидит в ожидании)
    candles = [
        HistoricalCandle(
            ticker="SBER",
            timestamp=start + timedelta(days=i),
            open=280.0,
            high=280.5,
            low=279.5,
            close=280.0,
            volume=10_000,
        )
        for i in range(120)
    ]

    bt_no_sweep = Backtester(initial_balance=100_000.0, commission_rate=0.0005, cash_sweep_enabled=False)
    res_no_sweep = bt_no_sweep.run(candles=candles, strategy_name="supertrend")

    bt_sweep = Backtester(initial_balance=100_000.0, commission_rate=0.0005, cash_sweep_enabled=True, cash_sweep_apy=0.15)
    res_sweep = bt_sweep.run(candles=candles, strategy_name="supertrend")

    assert res_sweep["final_equity"] > res_no_sweep["final_equity"]
    assert res_sweep["net_pnl"] > 4_000.0  # ~120/365 * 15% от 100k ≈ +4900 RUB


def test_risk_manager_should_sweep_respects_buffer_pct_threshold_and_cooldown():
    rm = RiskManager(
        RiskConfig(
            cash_sweep_enabled=True,
            sweep_min_rub=5_000.0,
            sweep_buffer_pct=15.0,
            sweep_cooldown_sec=600.0,
        )
    )
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    # equity=100k -> op_buffer=15k; free_rub=19k -> sweepable=4k < 5k -> 0
    assert rm.should_sweep(free_rub=19_000.0, equity=100_000.0, now=t0) == 0.0
    # free_rub=25k -> sweepable=10k >= 5k -> 10k
    assert rm.should_sweep(free_rub=25_000.0, equity=100_000.0, now=t0) == 10_000.0
    rm.register_sweep(t0)
    # Через 60 сек срабатывает cooldown -> 0
    assert rm.should_sweep(free_rub=25_000.0, equity=100_000.0, now=t0 + timedelta(seconds=60)) == 0.0
    # Через 601 сек cooldown прошёл -> снова паркует
    assert rm.should_sweep(free_rub=25_000.0, equity=100_000.0, now=t0 + timedelta(seconds=601)) == 10_000.0


def test_risk_manager_adjust_day_start_equity_prevents_false_kill_switch():
    from src.core.models import OrderBook, OrderBookLevel

    rm = RiskManager(RiskConfig(max_daily_loss_pct=5.0, max_spread_pct=1.0))
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    ob = OrderBook(
        ticker="SBER",
        timestamp=t0,
        bids=[OrderBookLevel(285.0, 100)],
        asks=[OrderBookLevel(285.1, 100)],
    )
    ok1, _ = rm.can_open("SBER", ob, equity=100_000.0, initial_balance=100_000.0, now=t0)
    assert ok1 is True

    # Пользователь вывел 30 000 RUB со счёта -> без adjust_day_start_equity сработал бы kill-switch (-30% > 5%)
    rm.adjust_day_start_equity(-30_000.0)
    ok2, reason = rm.can_open("SBER", ob, equity=70_000.0, initial_balance=100_000.0, now=t0 + timedelta(minutes=5))
    assert ok2 is True, reason


def test_short_ttl_limit_order_does_not_unpark_tmon_prematurely():
    from src.core.models import OrderBook, OrderBookLevel, Side
    from src.core.paper_broker import PaperBroker

    broker = PaperBroker(initial_balance=10_000.0, park_cash_enabled=True, parked_ticker="TMON")
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    broker.update_orderbook(OrderBook("TMON", t0, [OrderBookLevel(100.0, 1000)], [OrderBookLevel(100.0, 1000)]))
    broker.update_orderbook(OrderBook("SBER", t0, [OrderBookLevel(250.0, 100)], [OrderBookLevel(251.0, 100)]))

    parked = broker.park_idle_cash(buffer_rub=100.0, min_sweep_rub=1000.0)
    assert parked > 0

    # Выставляем короткую 6-секундную лимитку: TMON НЕ должен продаваться до исполнения лимитки
    order = broker.place_limit_order(
        ticker="SBER",
        side=Side.LONG,
        lots=2,
        lot_size=10,
        limit_price=250.0,
        strategy="test",
        reason="limit",
        ttl_seconds=6.0,
    )
    assert order is not None
    assert broker.parked_shares == parked  # TMON остался нетронутым!

    # Цена опустилась до 250.0 -> лимитка исполняется и только теперь распарковывает TMON
    fill_ob = OrderBook("SBER", t0 + timedelta(seconds=2), [OrderBookLevel(249.9, 100)], [OrderBookLevel(250.0, 100)])
    pos = broker.process_pending_orders(fill_ob, now=t0 + timedelta(seconds=2))
    assert pos is not None
    assert broker.parked_shares < parked

