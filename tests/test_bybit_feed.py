import pytest
from src.feeds.bybit_feed import BybitMarketFeed


@pytest.mark.asyncio
async def test_bybit_feed_parses_orderbook_and_trades():
    feed = BybitMarketFeed()
    ob_payload = {
        "retCode": 0,
        "result": {
            "s": "BTCUSDT",
            "b": [["50000.0", "0.50"], ["49999.0", "1.20"]],
            "a": [["50001.0", "0.30"], ["50002.0", "0.80"]],
        },
    }
    tr_payload = {
        "retCode": 0,
        "result": {
            "list": [
                {"price": "50001.0", "size": "0.05", "side": "Buy"},
                {"price": "50000.0", "size": "0.02", "side": "Sell"},
            ]
        },
    }
    ob = feed._parse_orderbook("BTCUSDT", ob_payload, lot_size=0.001)
    assert ob is not None
    assert ob.best_bid == pytest.approx(50000.0)
    assert ob.best_ask == pytest.approx(50001.0)
    assert ob.bids[0].quantity == 500  # 0.50 / 0.001 = 500 лотов

    ticks = feed._parse_trades("BTCUSDT", tr_payload, lot_size=0.001)
    assert len(ticks) == 2
    assert ticks[0].is_buy is True
    assert ticks[0].quantity == 50
    await feed.close()
