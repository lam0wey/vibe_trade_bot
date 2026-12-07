from collections import defaultdict, deque

from src.core.models import OrderBook, Side, Signal, TradeTick
from src.strategies.base import BaseStrategy


class ImpulseVWAPStrategy(BaseStrategy):
    """
    Импульсный / VWAP скальпинг:
    Входит по направлению всплеска объёма при отклонении цены от скользящего VWAP.
    """

    name = "impulse_vwap"

    def __init__(self, window: int = 20, volume_mult: float = 2.4, min_deviation_pct: float = 0.12) -> None:
        self.window = window
        self.volume_mult = volume_mult
        self.min_deviation_pct = min_deviation_pct
        self._ticks: dict[str, deque[TradeTick]] = defaultdict(lambda: deque(maxlen=window))

    def on_trade(self, tick: TradeTick) -> None:
        self._ticks[tick.ticker].append(tick)

    def on_orderbook(self, orderbook: OrderBook) -> Signal | None:
        ticks = self._ticks.get(orderbook.ticker)
        if not ticks or len(ticks) < 5:
            return None

        total_vol = sum(t.quantity for t in ticks)
        if total_vol <= 0:
            return None

        vwap = sum(t.price * t.quantity for t in ticks) / total_vol
        last_tick = ticks[-1]
        prev_ticks = list(ticks)[:-1]
        avg_vol = sum(t.quantity for t in prev_ticks) / len(prev_ticks)

        if avg_vol <= 0 or last_tick.quantity < avg_vol * self.volume_mult:
            return None

        dev_pct = ((orderbook.mid_price - vwap) / vwap) * 100.0
        if dev_pct >= self.min_deviation_pct and last_tick.is_buy and orderbook.mid_price > vwap:
            return Signal(
                ticker=orderbook.ticker,
                side=Side.LONG,
                strategy=self.name,
                reason=f"vwap_impulse_up +{dev_pct:.3f}% vol x{last_tick.quantity / avg_vol:.1f}",
                confidence=min(1.0, abs(dev_pct) / 0.2),
            )

        if dev_pct <= -self.min_deviation_pct and not last_tick.is_buy and orderbook.mid_price < vwap:
            return Signal(
                ticker=orderbook.ticker,
                side=Side.SHORT,
                strategy=self.name,
                reason=f"vwap_impulse_down {dev_pct:.3f}% vol x{last_tick.quantity / avg_vol:.1f}",
                confidence=min(1.0, abs(dev_pct) / 0.2),
            )

        return None
