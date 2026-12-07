from collections import defaultdict, deque

from src.core.models import OrderBook, Side, Signal, TradeTick
from src.strategies.base import BaseStrategy


class MeanReversionRSIStrategy(BaseStrategy):
    """
    Микро-возврат к среднему (быстрый RSI на тиковой/секундной серии).
    Покупает кратковременную перепроданность и продаёт перекупленность.
    """

    name = "mean_reversion"

    def __init__(self, rsi_period: int = 14, oversold: float = 24.0, overbought: float = 76.0) -> None:
        self.rsi_period = rsi_period
        self.oversold = oversold
        self.overbought = overbought
        self._prices: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=max(50, rsi_period + 10)))

    def on_trade(self, tick: TradeTick) -> None:
        self._prices[tick.ticker].append(tick.price)

    def _compute_rsi(self, prices: list[float]) -> float | None:
        if len(prices) < self.rsi_period + 1:
            return None
        deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
        recent = deltas[-self.rsi_period :]
        gains = [d for d in recent if d > 0]
        losses = [-d for d in recent if d < 0]
        avg_gain = sum(gains) / self.rsi_period
        avg_loss = sum(losses) / self.rsi_period
        if avg_loss == 0:
            return 100.0 if avg_gain > 0 else 50.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    def on_orderbook(self, orderbook: OrderBook) -> Signal | None:
        prices = list(self._prices.get(orderbook.ticker, []))
        rsi = self._compute_rsi(prices)
        if rsi is None:
            return None

        # Если накопилось достаточно истории, торгуем возврат к среднему только по глобальному мини-тренду (SMA-25)
        sma_filter = sum(prices[-25:]) / 25.0 if len(prices) >= 25 else None

        if rsi <= self.oversold and (sma_filter is None or orderbook.mid_price >= sma_filter * 0.995):
            return Signal(
                ticker=orderbook.ticker,
                side=Side.LONG,
                strategy=self.name,
                reason=f"rsi_oversold ({rsi:.1f} <= {self.oversold})",
                confidence=min(1.0, (self.oversold - rsi) / self.oversold + 0.3),
            )

        if rsi >= self.overbought and (sma_filter is None or orderbook.mid_price <= sma_filter * 1.005):
            return Signal(
                ticker=orderbook.ticker,
                side=Side.SHORT,
                strategy=self.name,
                reason=f"rsi_overbought ({rsi:.1f} >= {self.overbought})",
                confidence=min(1.0, (rsi - self.overbought) / (100.0 - self.overbought) + 0.3),
            )

        return None
