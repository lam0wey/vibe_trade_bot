from abc import ABC, abstractmethod

from src.core.models import OrderBook, TradeTick


class BaseMarketFeed(ABC):
    """Абстрактный источник рыночных данных (только чтение стакана и ленты сделок)."""

    @abstractmethod
    async def fetch_batch(self) -> list[tuple[OrderBook, list[TradeTick]]]:
        """Получить пачку обновлений (стакан + последние сделки) по отслеживаемым тикерам."""

    async def close(self) -> None:
        """Освободить ресурсы соединения."""
