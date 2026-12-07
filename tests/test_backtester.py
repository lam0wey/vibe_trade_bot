import pytest

from src.core.backtester import Backtester, HistoricalCandle
from datetime import datetime, timedelta, timezone


def test_backtester_runs_on_candles_and_returns_metrics():
    now = datetime.now(timezone.utc)
    candles: list[HistoricalCandle] = []
    price = 285.0
    for i in range(60):
        # Волнообразное движение цены для генерации сигналов
        delta = 0.35 if (i % 10) < 5 else -0.35
        open_p = price
        close_p = price + delta
        candles.append(
            HistoricalCandle(
                ticker="SBER",
                timestamp=now + timedelta(minutes=i),
                open=open_p,
                high=max(open_p, close_p) + 0.1,
                low=min(open_p, close_p) - 0.1,
                close=close_p,
                volume=100 + (i % 5) * 40,
            )
        )
        price = close_p

    bt = Backtester(initial_balance=100_000.0, commission_rate=0.0005)
    result = bt.run(candles=candles, strategy_name="mean_reversion")

    assert result["strategy"] == "mean_reversion"
    assert result["candles_processed"] == 60
    assert "stats" in result
    assert result["stats"]["initial_balance"] == 100_000.0
    assert len(result["equity_curve"]) >= 2


def test_backtester_compare_strategies_returns_all_sorted():
    now = datetime.now(timezone.utc)
    candles = [
        HistoricalCandle(
            ticker="GAZP",
            timestamp=now + timedelta(minutes=i),
            open=132.0 + (i % 5) * 0.2,
            high=132.8,
            low=131.6,
            close=132.0 + ((i + 1) % 5) * 0.2,
            volume=150,
        )
        for i in range(50)
    ]
    bt = Backtester(initial_balance=100_000.0, commission_rate=0.0005)
    rows = bt.compare_strategies(candles=candles)
    assert len(rows) == 8
    pnls = [r["net_pnl"] for r in rows]
    assert pnls == sorted(pnls, reverse=True)
