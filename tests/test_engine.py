import pytest

from src.core.engine import TradingEngine


@pytest.mark.asyncio
async def test_engine_runs_mock_steps_and_updates_snapshot():
    engine = TradingEngine(feed_mode="mock", strategy_name="imbalance", initial_balance=100_000.0)
    await engine.step_once()
    snap = engine.get_snapshot()

    assert snap["feed_mode"] == "mock"
    assert snap["strategy"] == "imbalance"
    assert snap["paper_only"] is True
    assert snap["stats"]["initial_balance"] == 100_000.0
    assert len(snap["quotes"]) > 0
    assert len(snap["equity_curve"]) >= 1


@pytest.mark.asyncio
async def test_engine_switches_strategy():
    engine = TradingEngine(feed_mode="mock", strategy_name="imbalance")
    engine.set_strategy("impulse_vwap")
    assert engine.strategy_name == "impulse_vwap"
    engine.set_strategy("mean_reversion")
    assert engine.strategy_name == "mean_reversion"


@pytest.mark.asyncio
async def test_engine_orderbooks_risk_update_and_reset_preserves_quotes():
    engine = TradingEngine(feed_mode="mock", strategy_name="imbalance", initial_balance=100_000.0, tinvest_token="")
    await engine.step_once()
    snap1 = engine.get_snapshot()
    assert "orderbooks" in snap1
    assert "SBER" in snap1["orderbooks"]
    assert len(snap1["orderbooks"]["SBER"]["bids"]) > 0

    updated = engine.update_risk_config({"stop_loss_pct": 0.4, "take_profit_pct": 0.8, "commission_rate": 0.0004})
    assert updated["stop_loss_pct"] == pytest.approx(0.4)
    assert updated["take_profit_pct"] == pytest.approx(0.8)
    assert updated["long_only"] is True
    assert engine.broker.commission_rate == pytest.approx(0.0004)
    updated2 = engine.update_risk_config({"long_only": False})
    assert updated2["long_only"] is False

    ok_reset = await engine.reset_paper()
    assert ok_reset is True
    snap2 = engine.get_snapshot()
    assert len(snap2["quotes"]) > 0

    ok_mock, _ = await engine.switch_feed("mock")
    assert ok_mock is True
    ok_bad, _ = await engine.switch_feed("t_invest")
    assert ok_bad is False  # без токена безопасно отклоняется
    await engine.feed.close()
