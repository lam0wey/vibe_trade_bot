from src.core.models import OrderBook, Side, Signal, TradeTick
from src.strategies.base import BaseStrategy
from src.strategies.imbalance import OrderBookImbalanceStrategy
from src.strategies.impulse_vwap import ImpulseVWAPStrategy
from src.strategies.mean_reversion import MeanReversionRSIStrategy


class AutoRouterStrategy(BaseStrategy):
    """
    Умный контроллер стратегий (по схеме Hummingbot Controller V2 / Jesse):
    Комбинирует сигналы стаканного дисбаланса, импульса VWAP и возврата к среднему RSI.
    Приоритет отдаётся консенсусу (2+ стратегии в одну сторону), иначе — максимальному confidence.
    """

    name = "auto"

    def __init__(self) -> None:
        self._strategies: list[BaseStrategy] = [
            OrderBookImbalanceStrategy(),
            ImpulseVWAPStrategy(),
            MeanReversionRSIStrategy(),
        ]

    def on_trade(self, tick: TradeTick) -> None:
        for strat in self._strategies:
            strat.on_trade(tick)

    def on_orderbook(self, orderbook: OrderBook) -> Signal | None:
        signals = [s for strat in self._strategies if (s := strat.on_orderbook(orderbook)) is not None]
        if not signals:
            return None

        longs = [s for s in signals if s.side == Side.LONG]
        shorts = [s for s in signals if s.side == Side.SHORT]

        if len(longs) >= 2:
            reasons = " + ".join(s.strategy for s in longs)
            return Signal(
                ticker=orderbook.ticker,
                side=Side.LONG,
                strategy=self.name,
                reason=f"consensus ({reasons})",
                confidence=1.0,
            )
        if len(shorts) >= 2:
            reasons = " + ".join(s.strategy for s in shorts)
            return Signal(
                ticker=orderbook.ticker,
                side=Side.SHORT,
                strategy=self.name,
                reason=f"consensus ({reasons})",
                confidence=1.0,
            )

        best = max(signals, key=lambda s: s.confidence)
        return Signal(
            ticker=orderbook.ticker,
            side=best.side,
            strategy=self.name,
            reason=f"{best.strategy}: {best.reason}",
            confidence=best.confidence,
        )
