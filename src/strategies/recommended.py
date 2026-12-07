from src.config import RECOMMENDED_RULES
from src.core.models import OrderBook, Position, Side, Signal, TradeTick
from src.strategies.base import BaseStrategy
from src.strategies.dual_ema import DualEMATrendStrategy
from src.strategies.supertrend import SuperTrendStrategy


class RecommendedPerTickerStrategy(BaseStrategy):
    """
    Персональный роутер стратегий по умолчанию:
    Автоматически применяет лучшую стратегию и режим (Только LONG / LONG+SHORT)
    индивидуально для каждой бумаги согласно RECOMMENDED_RULES.
    """

    name = "recommended"

    def __init__(self) -> None:
        self._ticker_engines: dict[str, tuple[BaseStrategy, bool]] = {}

    def _get_engine(self, ticker: str) -> tuple[BaseStrategy, bool]:
        if ticker not in self._ticker_engines:
            strat_name, long_only = RECOMMENDED_RULES.get(ticker, ("supertrend", True))
            strat: BaseStrategy = (
                DualEMATrendStrategy() if strat_name == "dual_ema" else SuperTrendStrategy()
            )
            self._ticker_engines[ticker] = (strat, long_only)
        return self._ticker_engines[ticker]

    def on_trade(self, tick: TradeTick) -> None:
        strat, _ = self._get_engine(tick.ticker)
        strat.on_trade(tick)

    def should_close(self, position: Position, orderbook: OrderBook) -> str | None:
        strat, _ = self._get_engine(position.ticker)
        return strat.should_close(position, orderbook)

    def on_orderbook(self, orderbook: OrderBook) -> Signal | None:
        strat, long_only = self._get_engine(orderbook.ticker)
        sig = strat.on_orderbook(orderbook)
        if sig is None:
            return None
        if long_only and sig.side == Side.SHORT:
            return None
        mode_tag = "L" if long_only else "L+S"
        return Signal(
            ticker=sig.ticker,
            side=sig.side,
            strategy=f"{self.name}:{sig.strategy}",
            reason=f"[{sig.strategy} {mode_tag}] {sig.reason}",
            confidence=sig.confidence,
        )
