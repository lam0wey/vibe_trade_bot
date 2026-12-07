from abc import ABC, abstractmethod

from src.core.models import OrderBook, Position, Signal, TradeTick


class BaseStrategy(ABC):
    """Базовый интерфейс скальпинг-стратегии."""

    name: str = "base"

    def on_trade(self, tick: TradeTick) -> None:
        """Обновление состояния по тику из ленты сделок."""

    def should_close(self, position: Position, orderbook: OrderBook) -> str | None:
        """Опциональный сигнал стратегии на досрочное закрытие открытой позиции."""
        return None

    @abstractmethod
    def on_orderbook(self, orderbook: OrderBook) -> Signal | None:
        """Оценка стакана и генерация торгового сигнала."""
