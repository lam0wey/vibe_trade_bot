import pytest
from datetime import datetime, timezone

from src.core.models import OrderBook, OrderBookLevel, Side
from src.core.paper_broker import PaperBroker


def make_orderbook(
    ticker: str = "SBER",
    bids: list[tuple[float, int]] | None = None,
    asks: list[tuple[float, int]] | None = None,
) -> OrderBook:
    return OrderBook(
        ticker=ticker,
        timestamp=datetime.now(timezone.utc),
        bids=[OrderBookLevel(price=p, quantity=q) for p, q in (bids or [(285.00, 50), (284.90, 100)])],
        asks=[OrderBookLevel(price=p, quantity=q) for p, q in (asks or [(285.10, 50), (285.20, 100)])],
    )


def test_buy_executes_at_ask_with_slippage_and_commission():
    broker = PaperBroker(initial_balance=100_000.0, commission_rate=0.0005)
    # 1 лот = 10 акций. В первом уровне Ask только 2 лота по 285.10, во втором 5 лотов по 285.20
    ob = make_orderbook(
        ticker="SBER",
        asks=[(285.10, 2), (285.20, 5)],
        bids=[(285.00, 10)],
    )
    broker.update_orderbook(ob)

    # Покупаем 4 лота (40 акций): 2 лота по 285.10 + 2 лота по 285.20
    # Средняя цена входа = 285.15, стоимость = 40 * 285.15 = 11406.0
    pos = broker.open_position(
        ticker="SBER",
        side=Side.LONG,
        lots=4,
        lot_size=10,
        strategy="imbalance",
        reason="test",
    )

    assert pos is not None
    assert pos.lots == 4
    assert pos.shares == 40
    assert pos.entry_price == pytest.approx(285.15, abs=1e-4)
    expected_comm = 11406.0 * 0.0005
    assert pos.entry_commission == pytest.approx(expected_comm, abs=1e-4)
    assert broker.cash == pytest.approx(100_000.0 - 11406.0 - expected_comm, abs=1e-2)


def test_roundtrip_trade_calculates_net_pnl_and_metrics():
    broker = PaperBroker(initial_balance=100_000.0, commission_rate=0.0005)
    broker.update_orderbook(
        make_orderbook(ticker="SBER", asks=[(285.00, 100)], bids=[(284.90, 100)])
    )
    pos = broker.open_position(
        ticker="SBER", side=Side.LONG, lots=2, lot_size=10, strategy="imbalance", reason="entry"
    )
    assert pos is not None

    # Цена выросла: лучший Bid стал 286.00
    broker.update_orderbook(
        make_orderbook(ticker="SBER", asks=[(286.10, 100)], bids=[(286.00, 100)])
    )
    trade = broker.close_position("SBER", reason="take_profit")

    assert trade is not None
    # Gross PnL = (286.00 - 285.00) * 20 = +20.0
    assert trade.gross_pnl == pytest.approx(20.0, abs=1e-4)
    # Комиссия вход = 5700 * 0.0005 = 2.85, выход = 5720 * 0.0005 = 2.86 -> 5.71
    expected_comm = (285.00 * 20 + 286.00 * 20) * 0.0005
    assert trade.commission == pytest.approx(expected_comm, abs=1e-4)
    assert trade.net_pnl == pytest.approx(20.0 - expected_comm, abs=1e-4)

    stats = broker.get_stats()
    assert stats.total_trades == 1
    assert stats.winrate == pytest.approx(100.0)
    assert stats.net_pnl == pytest.approx(trade.net_pnl, abs=1e-4)
    assert broker.cash == pytest.approx(100_000.0 + trade.net_pnl, abs=1e-2)


def test_insufficient_funds_rejects_order():
    broker = PaperBroker(initial_balance=1_000.0, commission_rate=0.0005)
    broker.update_orderbook(
        make_orderbook(ticker="LKOH", asks=[(7000.0, 10)], bids=[(6995.0, 10)])
    )
    pos = broker.open_position(
        ticker="LKOH", side=Side.LONG, lots=1, lot_size=1, strategy="imbalance", reason="too_expensive"
    )
    assert pos is None
    assert "LKOH" not in broker.positions


def test_limit_order_waits_and_fills_when_price_reaches_limit():
    broker = PaperBroker(initial_balance=100_000.0, commission_rate=0.0005)
    ob1 = make_orderbook(ticker="SBER", bids=[(285.00, 50)], asks=[(285.10, 50)])
    broker.update_orderbook(ob1)

    # Ставим лимитку на покупку по 285.00 (лучший Bid), сейчас Ask = 285.10 -> не исполняется сразу
    order = broker.place_limit_order(
        ticker="SBER",
        side=Side.LONG,
        lots=2,
        lot_size=10,
        limit_price=285.00,
        strategy="imbalance",
        reason="limit_bid",
        ttl_seconds=10.0,
    )
    assert order is not None
    assert "SBER" in broker.pending_orders
    assert "SBER" not in broker.positions

    # Стакан опустился: Ask стал 285.00 -> лимитка должна исполниться ровно по 285.00!
    ob2 = make_orderbook(ticker="SBER", bids=[(284.90, 50)], asks=[(285.00, 50)])
    broker.update_orderbook(ob2)
    filled_pos = broker.process_pending_orders(ob2)

    assert filled_pos is not None
    assert filled_pos.entry_price == pytest.approx(285.00)
    assert "SBER" not in broker.pending_orders
    assert "SBER" in broker.positions


def test_equity_curve_records_time_profit_and_reason_on_trade_close():
    broker = PaperBroker(initial_balance=100_000.0, commission_rate=0.0005)
    broker.update_orderbook(make_orderbook(ticker="SBER", bids=[(285.00, 50)], asks=[(285.10, 50)]))
    broker.open_position(ticker="SBER", side=Side.LONG, lots=1, lot_size=10, strategy="imbalance", reason="bid_dom")
    broker.update_orderbook(make_orderbook(ticker="SBER", bids=[(286.00, 50)], asks=[(286.10, 50)]))
    trade = broker.close_position("SBER", reason="trailing_stop")
    assert trade is not None

    last_pt = broker.equity_curve[-1]
    assert last_pt["ticker"] == "SBER"
    assert last_pt["pnl"] == pytest.approx(trade.net_pnl, abs=1e-2)
    assert last_pt["reason"] == "trailing_stop"
    assert "time_str" in last_pt and len(str(last_pt["time_str"])) >= 8


def test_limit_order_reserves_cash_and_can_be_cancelled():
    broker = PaperBroker(initial_balance=10_000.0, commission_rate=0.0005)
    broker.update_orderbook(make_orderbook(ticker="SBER", bids=[(285.0, 50)], asks=[(285.5, 50)]))
    broker.update_orderbook(make_orderbook(ticker="GAZP", bids=[(132.0, 50)], asks=[(132.5, 50)]))

    # Резервируем ~8554 руб. под SBER
    o1 = broker.place_limit_order(
        ticker="SBER", side=Side.LONG, lots=3, lot_size=10, limit_price=285.0, strategy="imbalance", reason="r1"
    )
    assert o1 is not None
    assert broker.get_reserved_cash() > 8500.0

    # Попытка поставить вторую лимитку на ~2640 руб. должна быть отклонена из-за резерва
    o2 = broker.place_limit_order(
        ticker="GAZP", side=Side.LONG, lots=2, lot_size=10, limit_price=132.0, strategy="imbalance", reason="r2"
    )
    assert o2 is None

    # После отмены первой лимитки резерв освобождается
    cancelled = broker.cancel_pending_order("SBER")
    assert cancelled is not None
    assert broker.get_reserved_cash() == 0.0


def test_analytics_and_csv_formula_injection_protection():
    broker = PaperBroker(initial_balance=100_000.0, commission_rate=0.0005)
    broker.update_orderbook(make_orderbook(ticker="SBER", bids=[(285.0, 50)], asks=[(285.1, 50)]))
    broker.open_position(ticker="SBER", side=Side.LONG, lots=1, lot_size=10, strategy="auto", reason="=CMD()")
    broker.update_orderbook(make_orderbook(ticker="SBER", bids=[(286.0, 50)], asks=[(286.1, 50)]))
    broker.close_position("SBER", reason="+HYPERLINK()")

    analytics = broker.get_analytics()
    assert analytics["best_trade_pnl"] > 0
    assert len(analytics["by_ticker"]) == 1
    assert analytics["by_ticker"][0]["name"] == "SBER"
    assert analytics["by_strategy"][0]["name"] == "auto"

    csv_text = broker.export_trades_csv()
    assert "'=CMD()" in csv_text
    assert "'+HYPERLINK()" in csv_text
    json_rows = broker.export_trades_json()
    assert len(json_rows) == 1
    assert json_rows[0]["ticker"] == "SBER"


def test_cash_parking_in_tmon_and_auto_unpark_on_buy():
    broker = PaperBroker(initial_balance=10_000.0, park_cash_enabled=True, parked_ticker="TMON")
    broker.update_orderbook(make_orderbook(ticker="TMON", bids=[(100.0, 1000)], asks=[(100.0, 1000)]))
    broker.update_orderbook(make_orderbook(ticker="SBER", bids=[(250.0, 100)], asks=[(250.0, 100)]))

    parked_qty = broker.park_idle_cash()
    assert parked_qty > 0
    assert broker.parked_shares == parked_qty
    assert broker.cash < 200.0  # Almost all free cash parked into TMON (with small buffer)

    # TMON grows by +10%
    broker.update_orderbook(make_orderbook(ticker="TMON", bids=[(110.0, 1000)], asks=[(110.0, 1000)]))
    assert broker.get_parked_value() > 9_800.0
    assert broker.get_equity() > 10_900.0

    # Buy SBER for 5_000 RUB — broker must auto-unpark from TMON
    pos = broker.open_position(
        ticker="SBER",
        side=Side.LONG,
        lots=20,
        lot_size=1,
        strategy="supertrend",
        reason="buy signal",
    )
    assert pos is not None
    assert pos.lots == 20
    assert broker.parked_shares < parked_qty
    assert broker.cash >= 0.0

