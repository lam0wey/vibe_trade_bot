from abc import ABC, abstractmethod
from datetime import datetime

from src.core.models import (
    BrokerStats,
    ClosedTrade,
    OrderBook,
    PendingLimitOrder,
    Position,
    Side,
)


class BaseBroker(ABC):
    """
    Асинхронный единый интерфейс брокера для AsyncPaperBroker и TInvestBroker.
    Синхронные геттеры читают локальный снимок состояния.
    """

    initial_balance: float
    cash: float
    commission_rate: float
    park_cash_enabled: bool
    parked_ticker: str
    park_commission_rate: float
    parked_shares: float
    orderbooks: dict[str, OrderBook]
    positions: dict[str, Position]
    pending_orders: dict[str, PendingLimitOrder]
    closed_trades: list[ClosedTrade]
    equity_curve: list[dict[str, float | str]]

    @abstractmethod
    def update_orderbook(self, orderbook: OrderBook) -> None:
        ...

    @abstractmethod
    async def sync_account(self) -> dict:
        ...

    @abstractmethod
    async def open_position(
        self,
        ticker: str,
        side: Side,
        lots: int,
        lot_size: int,
        strategy: str,
        reason: str,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
    ) -> Position | None:
        ...

    @abstractmethod
    async def close_position(self, ticker: str, reason: str = "signal") -> ClosedTrade | None:
        ...

    @abstractmethod
    async def place_limit_order(
        self,
        ticker: str,
        side: Side,
        lots: int,
        lot_size: int,
        limit_price: float,
        strategy: str,
        reason: str,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
        ttl_seconds: float = 8.0,
    ) -> PendingLimitOrder | None:
        ...

    @abstractmethod
    async def process_pending_orders(self, orderbook: OrderBook, now: datetime | None = None) -> Position | None:
        ...

    @abstractmethod
    async def cancel_pending_order(self, ticker: str) -> PendingLimitOrder | None:
        ...

    @abstractmethod
    async def park_idle_cash(self, buffer_rub: float = 50.0, min_sweep_rub: float = 0.0) -> int:
        ...

    @abstractmethod
    def get_reserved_cash(self) -> float:
        ...

    @abstractmethod
    def get_parked_value(self) -> float:
        ...

    @abstractmethod
    def get_unrealized_pnl(self, ticker: str | None = None) -> float:
        ...

    @abstractmethod
    def get_equity(self) -> float:
        ...

    @abstractmethod
    def get_stats(self) -> BrokerStats:
        ...

    @abstractmethod
    def get_analytics(self) -> dict:
        ...

    @abstractmethod
    def record_equity_point(
        self,
        ts: datetime | None = None,
        pnl: float | None = None,
        ticker: str | None = None,
        side: str | None = None,
        reason: str | None = None,
        entry_reason: str | None = None,
    ) -> None:
        ...

    @abstractmethod
    def export_trades_csv(self) -> str:
        ...

    @abstractmethod
    def export_trades_json(self) -> list[dict]:
        ...


class AsyncPaperBroker(BaseBroker):
    """Тонкая асинхронная обёртка над синхронным PaperBroker для TradingEngine."""

    def __init__(self, core=None, **kwargs) -> None:
        from src.core.paper_broker import PaperBroker

        self.core: PaperBroker = core if core is not None else PaperBroker(**kwargs)

    def __getattr__(self, name: str):
        return getattr(self.core, name)

    @property
    def initial_balance(self) -> float:
        return self.core.initial_balance

    @property
    def cash(self) -> float:
        return self.core.cash

    @cash.setter
    def cash(self, value: float) -> None:
        self.core.cash = value

    @property
    def commission_rate(self) -> float:
        return self.core.commission_rate

    @commission_rate.setter
    def commission_rate(self, value: float) -> None:
        self.core.commission_rate = value

    @property
    def park_cash_enabled(self) -> bool:
        return self.core.park_cash_enabled

    @park_cash_enabled.setter
    def park_cash_enabled(self, value: bool) -> None:
        self.core.park_cash_enabled = value

    @property
    def parked_ticker(self) -> str:
        return self.core.parked_ticker

    @parked_ticker.setter
    def parked_ticker(self, value: str) -> None:
        self.core.parked_ticker = value

    @property
    def park_commission_rate(self) -> float:
        return self.core.park_commission_rate

    @property
    def parked_shares(self) -> float:
        return self.core.parked_shares

    @property
    def orderbooks(self) -> dict[str, OrderBook]:
        return self.core.orderbooks

    @orderbooks.setter
    def orderbooks(self, value: dict[str, OrderBook]) -> None:
        self.core.orderbooks = value

    @property
    def positions(self) -> dict[str, Position]:
        return self.core.positions

    @property
    def pending_orders(self) -> dict[str, PendingLimitOrder]:
        return self.core.pending_orders

    @property
    def closed_trades(self) -> list[ClosedTrade]:
        return self.core.closed_trades

    @property
    def equity_curve(self) -> list[dict[str, float | str]]:
        return self.core.equity_curve

    def update_orderbook(self, orderbook: OrderBook) -> None:
        self.core.update_orderbook(orderbook)

    async def sync_account(self) -> dict:
        return {"cash": self.core.cash, "equity": self.core.get_equity(), "cash_flow": 0.0, "synced": False}

    async def open_position(
        self,
        ticker: str,
        side: Side,
        lots: int,
        lot_size: int,
        strategy: str,
        reason: str,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
    ) -> Position | None:
        return self.core.open_position(
            ticker=ticker,
            side=side,
            lots=lots,
            lot_size=lot_size,
            strategy=strategy,
            reason=reason,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
        )

    async def close_position(self, ticker: str, reason: str = "signal") -> ClosedTrade | None:
        return self.core.close_position(ticker=ticker, reason=reason)

    async def place_limit_order(
        self,
        ticker: str,
        side: Side,
        lots: int,
        lot_size: int,
        limit_price: float,
        strategy: str,
        reason: str,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
        ttl_seconds: float = 8.0,
    ) -> PendingLimitOrder | None:
        return self.core.place_limit_order(
            ticker=ticker,
            side=side,
            lots=lots,
            lot_size=lot_size,
            limit_price=limit_price,
            strategy=strategy,
            reason=reason,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            ttl_seconds=ttl_seconds,
        )

    async def process_pending_orders(self, orderbook: OrderBook, now: datetime | None = None) -> Position | None:
        return self.core.process_pending_orders(orderbook=orderbook, now=now)

    async def cancel_pending_order(self, ticker: str) -> PendingLimitOrder | None:
        return self.core.cancel_pending_order(ticker)

    async def park_idle_cash(self, buffer_rub: float = 50.0, min_sweep_rub: float = 0.0) -> int:
        return self.core.park_idle_cash(buffer_rub=buffer_rub, min_sweep_rub=min_sweep_rub)

    def get_reserved_cash(self) -> float:
        return self.core.get_reserved_cash()

    def get_parked_value(self) -> float:
        return self.core.get_parked_value()

    def get_unrealized_pnl(self, ticker: str | None = None) -> float:
        return self.core.get_unrealized_pnl(ticker=ticker)

    def get_equity(self) -> float:
        return self.core.get_equity()

    def get_stats(self) -> BrokerStats:
        return self.core.get_stats()

    def get_analytics(self) -> dict:
        return self.core.get_analytics()

    def record_equity_point(
        self,
        ts: datetime | None = None,
        pnl: float | None = None,
        ticker: str | None = None,
        side: str | None = None,
        reason: str | None = None,
        entry_reason: str | None = None,
    ) -> None:
        self.core.record_equity_point(
            ts=ts,
            pnl=pnl,
            ticker=ticker,
            side=side,
            reason=reason,
            entry_reason=entry_reason,
        )

    def export_trades_csv(self) -> str:
        return self.core.export_trades_csv()

    def export_trades_json(self) -> list[dict]:
        return self.core.export_trades_json()
