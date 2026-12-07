from datetime import datetime, timedelta, timezone
import pytest

from src.core.models import OrderBook, OrderBookLevel, Position, Side
from src.core.risk_manager import RiskConfig, RiskManager


def make_ob(ticker: str = "SBER", bid: float = 285.00, ask: float = 285.10) -> OrderBook:
    return OrderBook(
        ticker=ticker,
        timestamp=datetime.now(timezone.utc),
        bids=[OrderBookLevel(price=bid, quantity=50)],
        asks=[OrderBookLevel(price=ask, quantity=50)],
    )


def test_blocks_wide_spread():
    rm = RiskManager(RiskConfig(max_spread_pct=0.15))
    # Спред = (286.00 - 285.00) / 285.00 * 100 = 0.35% > 0.15%
    ob = make_ob(bid=285.00, ask=286.00)
    allowed, reason = rm.can_open("SBER", ob, equity=100_000.0, initial_balance=100_000.0)
    assert not allowed
    assert "spread" in reason


def test_kill_switch_triggers_on_daily_loss():
    rm = RiskManager(RiskConfig(max_daily_loss_pct=2.0))
    ob = make_ob()
    # Убыток 2500 руб от 100000 = 2.5% >= 2.0%
    allowed, reason = rm.can_open("SBER", ob, equity=97_500.0, initial_balance=100_000.0)
    assert not allowed
    assert rm.kill_switch_active
    assert "daily_loss" in reason


def test_cooldown_after_losing_trade():
    rm = RiskManager(RiskConfig(cooldown_seconds=30.0, min_trade_cooldown_seconds=0.0))
    now = datetime.now(timezone.utc)
    rm.register_trade_result("SBER", net_pnl=-50.0, closed_at=now)

    ob = make_ob()
    allowed, reason = rm.can_open("SBER", ob, equity=99_950.0, initial_balance=100_000.0, now=now + timedelta(seconds=10))
    assert not allowed
    assert "cooldown" in reason

    allowed_after, _ = rm.can_open("SBER", ob, equity=99_950.0, initial_balance=100_000.0, now=now + timedelta(seconds=31))
    assert allowed_after


def test_calculate_lots_respects_max_position_pct():
    rm = RiskManager(RiskConfig(max_position_pct=25.0))
    # 25% от 100_000 = 25_000. 1 лот SBER (10 акций по 285) = 2850 руб. 25000 // 2850 = 8 лотов
    lots = rm.calculate_lots(equity=100_000.0, price=285.0, lot_size=10)
    assert lots == 8


def test_check_exit_stop_loss_and_take_profit():
    rm = RiskManager(
        RiskConfig(
            stop_loss_pct=0.25,
            take_profit_pct=0.50,
            trailing_activation_pct=0.0,
            breakeven_activation_pct=0.0,
            roi_schedule=(),
            max_hold_seconds=180.0,
        )
    )
    now = datetime.now(timezone.utc)
    sl, tp = rm.compute_sl_tp(Side.LONG, entry_price=100.0)
    assert sl == pytest.approx(99.75)
    assert tp == pytest.approx(100.50)

    pos = Position(
        ticker="SBER",
        side=Side.LONG,
        lots=1,
        lot_size=10,
        shares=10,
        entry_price=100.0,
        entry_commission=0.5,
        strategy="imbalance",
        reason="test",
        opened_at=now,
        stop_loss_price=sl,
        take_profit_price=tp,
    )

    # Цена упала до 99.70 -> Stop Loss
    exit_reason = rm.check_exit(pos, make_ob(bid=99.70, ask=99.80), now=now + timedelta(seconds=5))
    assert exit_reason == "stop_loss"

    # Цена выросла до 100.55 -> Take Profit
    exit_reason_tp = rm.check_exit(pos, make_ob(bid=100.55, ask=100.65), now=now + timedelta(seconds=5))
    assert exit_reason_tp == "take_profit"

    # Время вышло -> Timeout
    exit_reason_to = rm.check_exit(pos, make_ob(bid=100.10, ask=100.20), now=now + timedelta(seconds=185))
    assert exit_reason_to == "max_hold_timeout"


def test_trailing_stop_moves_up_and_triggers_in_profit():
    rm = RiskManager(
        RiskConfig(
            stop_loss_pct=0.30,
            take_profit_pct=2.0,
            trailing_activation_pct=0.20,
            trailing_distance_pct=0.10,
            max_hold_seconds=300.0,
        )
    )
    now = datetime.now(timezone.utc)
    sl, tp = rm.compute_sl_tp(Side.LONG, entry_price=100.0)
    pos = Position(
        ticker="SBER",
        side=Side.LONG,
        lots=1,
        lot_size=10,
        shares=10,
        entry_price=100.0,
        entry_commission=0.5,
        strategy="imbalance",
        reason="test",
        opened_at=now,
        stop_loss_price=sl,
        take_profit_price=tp,
    )

    # Цена выросла до 100.50 (+0.5% >= активации 0.20%) -> трейлинг двигает SL к 100.50 * (1 - 0.001) = 100.3995
    reason1 = rm.check_exit(pos, make_ob(bid=100.50, ask=100.55), now=now + timedelta(seconds=10))
    assert reason1 is None
    assert pos.stop_loss_price > 100.35

    # Цена откатила до 100.35 -> срабатывает trailing_stop в плюсе!
    reason2 = rm.check_exit(pos, make_ob(bid=100.35, ask=100.40), now=now + timedelta(seconds=15))
    assert reason2 == "trailing_stop"


def test_dynamic_roi_decay_closes_smaller_profit_after_time():
    rm = RiskManager(
        RiskConfig(
            stop_loss_pct=0.50,
            take_profit_pct=0.50,
            trailing_activation_pct=0.0,
            max_hold_seconds=300.0,
            roi_schedule=((0.0, 0.50), (30.0, 0.20), (60.0, 0.08)),
        )
    )
    now = datetime.now(timezone.utc)
    sl, tp = rm.compute_sl_tp(Side.LONG, entry_price=100.0)
    pos = Position(
        ticker="SBER",
        side=Side.LONG,
        lots=1,
        lot_size=10,
        shares=10,
        entry_price=100.0,
        entry_commission=0.5,
        strategy="imbalance",
        reason="test",
        opened_at=now,
        stop_loss_price=sl,
        take_profit_price=tp,
    )

    # Через 10 секунд +0.22% недостаточно (нужно 0.50%)
    assert rm.check_exit(pos, make_ob(bid=100.22, ask=100.25), now=now + timedelta(seconds=10)) is None

    # Через 35 секунд +0.22% уже достаточно (порог снизился до 0.20%) -> roi_decay
    assert rm.check_exit(pos, make_ob(bid=100.22, ask=100.25), now=now + timedelta(seconds=35)) == "roi_decay"


def test_kill_switch_resets_on_new_calendar_day():
    rm = RiskManager(RiskConfig(max_daily_loss_pct=2.0))
    day1 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    day2 = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
    ob1 = make_ob()
    ob1.timestamp = day1

    # В день 1 просадка 2.5% -> срабатывает kill-switch
    allowed1, _ = rm.can_open("SBER", ob1, equity=97_500.0, initial_balance=100_000.0, now=day1)
    assert not allowed1
    assert rm.kill_switch_active

    # На следующий день kill-switch сбрасывается и базой дня становится 97_500.0
    ob2 = make_ob()
    ob2.timestamp = day2
    allowed2, reason2 = rm.can_open("SBER", ob2, equity=97_500.0, initial_balance=100_000.0, now=day2)
    assert allowed2, reason2
    assert not rm.kill_switch_active
