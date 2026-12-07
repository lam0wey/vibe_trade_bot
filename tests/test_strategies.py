from datetime import datetime, timedelta, timezone

from src.core.models import OrderBook, OrderBookLevel, Side, TradeTick
from src.strategies.adaptive import AdaptiveTrendReversionStrategy
from src.strategies.auto_router import AutoRouterStrategy
from src.strategies.dual_ema import DualEMATrendStrategy
from src.strategies.imbalance import OrderBookImbalanceStrategy
from src.strategies.impulse_vwap import ImpulseVWAPStrategy
from src.strategies.mean_reversion import MeanReversionRSIStrategy
from src.strategies.recommended import RecommendedPerTickerStrategy
from src.strategies.supertrend import SuperTrendStrategy


def test_imbalance_strategy_signals_long_on_bid_dominance():
    strat = OrderBookImbalanceStrategy(depth=3, imbalance_ratio=2.5)
    now = datetime.now(timezone.utc)
    ob = OrderBook(
        ticker="SBER",
        timestamp=now,
        bids=[
            OrderBookLevel(285.00, 200),
            OrderBookLevel(284.99, 200),
            OrderBookLevel(284.98, 100),
        ],
        asks=[
            OrderBookLevel(285.02, 30),
            OrderBookLevel(285.03, 40),
            OrderBookLevel(285.04, 30),
        ],
    )
    strat.on_trade(TradeTick(ticker="SBER", timestamp=now, price=285.02, quantity=20, is_buy=True))
    sig = strat.on_orderbook(ob)
    assert sig is not None
    assert sig.side == Side.LONG
    assert sig.ticker == "SBER"


def test_impulse_vwap_signals_long_on_volume_breakout_above_vwap():
    strat = ImpulseVWAPStrategy(window=10, volume_mult=1.8, min_deviation_pct=0.05)
    now = datetime.now(timezone.utc)
    for i in range(10):
        strat.on_trade(
            TradeTick(
                ticker="GAZP",
                timestamp=now + timedelta(seconds=i),
                price=100.0 + (i % 2) * 0.02,
                quantity=10,
                is_buy=True,
            )
        )
    strat.on_trade(
        TradeTick(
            ticker="GAZP",
            timestamp=now + timedelta(seconds=11),
            price=100.25,
            quantity=50,
            is_buy=True,
        )
    )
    ob = OrderBook(
        ticker="GAZP",
        timestamp=now + timedelta(seconds=11),
        bids=[OrderBookLevel(100.24, 50)],
        asks=[OrderBookLevel(100.25, 50)],
    )
    sig = strat.on_orderbook(ob)
    assert sig is not None
    assert sig.side == Side.LONG


def test_mean_reversion_signals_long_on_oversold_rsi():
    strat = MeanReversionRSIStrategy(rsi_period=6, oversold=30.0, overbought=70.0)
    now = datetime.now(timezone.utc)
    price = 200.0
    for i in range(10):
        price -= 0.4
        strat.on_trade(
            TradeTick(ticker="T", timestamp=now + timedelta(seconds=i), price=price, quantity=5, is_buy=False)
        )
    ob = OrderBook(
        ticker="T",
        timestamp=now + timedelta(seconds=10),
        bids=[OrderBookLevel(price - 0.05, 50)],
        asks=[OrderBookLevel(price, 50)],
    )
    sig = strat.on_orderbook(ob)
    assert sig is not None
    assert sig.side == Side.LONG


def test_auto_router_combines_strategies_and_emits_signal():
    strat = AutoRouterStrategy()
    now = datetime.now(timezone.utc)
    strat.on_trade(TradeTick(ticker="SBER", timestamp=now, price=285.02, quantity=20, is_buy=True))
    ob = OrderBook(
        ticker="SBER",
        timestamp=now,
        bids=[OrderBookLevel(285.00, 300), OrderBookLevel(284.99, 200)],
        asks=[OrderBookLevel(285.02, 20), OrderBookLevel(285.03, 20)],
    )
    sig = strat.on_orderbook(ob)
    assert sig is not None
    assert sig.side == Side.LONG
    assert sig.strategy == "auto"


def test_adaptive_strategy_aggregates_bars_and_detects_breakout():
    strat = AdaptiveTrendReversionStrategy(bar_minutes=15, er_threshold=0.22)
    base_ts = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    # Последовательные 15-минутные бары с устойчивым ростом (высокий ER -> трендовый пробой)
    price = 100.0
    sig = None
    for i in range(40 * 15):
        ts = base_ts + timedelta(minutes=i)
        price += 0.03
        ob = OrderBook(
            ticker="SBER",
            timestamp=ts,
            bids=[OrderBookLevel(price - 0.01, 50)],
            asks=[OrderBookLevel(price + 0.01, 50)],
        )
        strat.on_trade(TradeTick(ticker="SBER", timestamp=ts, price=price, quantity=10, is_buy=True))
        s = strat.on_orderbook(ob)
        if s is not None:
            sig = s
    assert sig is not None
    assert sig.side == Side.LONG
    assert sig.strategy == "adaptive"


def test_supertrend_strategy_detects_daily_uptrend():
    strat = SuperTrendStrategy(period=10, mult=1.3)
    base_ts = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    price = 100.0
    sig = None
    for d in range(30):
        ts = base_ts + timedelta(days=d)
        # Медленный боковик первые 20 дней, затем сильный пробой вверх
        price += 0.1 if d < 20 else 2.5
        strat.on_trade(TradeTick(ticker="GAZP", timestamp=ts, price=price, quantity=100, is_buy=True))
        ob = OrderBook(
            ticker="GAZP",
            timestamp=ts,
            bids=[OrderBookLevel(price - 0.05, 50)],
            asks=[OrderBookLevel(price + 0.05, 50)],
        )
        s = strat.on_orderbook(ob)
        if s is not None:
            sig = s
    assert sig is not None
    assert sig.side == Side.LONG
    assert sig.strategy == "supertrend"


def test_dual_ema_strategy_signals_trend_and_flip():
    strat = DualEMATrendStrategy(fast=12, slow=30)
    base_ts = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    price = 100.0
    sig = None
    for d in range(45):
        ts = base_ts + timedelta(days=d)
        price += 1.0
        strat.on_trade(TradeTick(ticker="BTCUSDT", timestamp=ts, price=price, quantity=10, is_buy=True))
        ob = OrderBook(
            ticker="BTCUSDT",
            timestamp=ts,
            bids=[OrderBookLevel(price - 0.5, 50)],
            asks=[OrderBookLevel(price + 0.5, 50)],
        )
        s = strat.on_orderbook(ob)
        if s is not None:
            sig = s
    assert sig is not None
    assert sig.side == Side.LONG
    assert sig.strategy == "dual_ema"


def test_recommended_strategy_routes_per_ticker_and_respects_long_only():
    strat = RecommendedPerTickerStrategy()
    base_ts = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)

    # SBER -> только LONG (падающий тренд не должен давать SHORT)
    price = 300.0
    sber_sig = None
    for d in range(35):
        ts = base_ts + timedelta(days=d)
        price -= 2.0
        strat.on_trade(TradeTick(ticker="SBER", timestamp=ts, price=price, quantity=10, is_buy=False))
        ob = OrderBook(ticker="SBER", timestamp=ts, bids=[OrderBookLevel(price - 0.1, 50)], asks=[OrderBookLevel(price + 0.1, 50)])
        s = strat.on_orderbook(ob)
        if s is not None:
            sber_sig = s
    assert sber_sig is None

    # BTCUSDT -> dual_ema LONG+SHORT (падающий тренд должен давать SHORT)
    btc_price = 50000.0
    btc_sig = None
    for d in range(45):
        ts = base_ts + timedelta(days=d)
        btc_price -= 200.0
        strat.on_trade(TradeTick(ticker="BTCUSDT", timestamp=ts, price=btc_price, quantity=10, is_buy=False))
        ob = OrderBook(ticker="BTCUSDT", timestamp=ts, bids=[OrderBookLevel(btc_price - 1.0, 50)], asks=[OrderBookLevel(btc_price + 1.0, 50)])
        s = strat.on_orderbook(ob)
        if s is not None:
            btc_sig = s
    assert btc_sig is not None
    assert btc_sig.side == Side.SHORT
    assert "dual_ema" in btc_sig.strategy or btc_sig.strategy == "recommended"
