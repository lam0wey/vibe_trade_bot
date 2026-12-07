from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4


class Side(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


@dataclass(frozen=True)
class OrderBookLevel:
    price: float
    quantity: int  # в лотах


@dataclass
class OrderBook:
    ticker: str
    timestamp: datetime
    bids: list[OrderBookLevel]  # отсортированы по убыванию цены
    asks: list[OrderBookLevel]  # отсортированы по возрастанию цены

    @property
    def best_bid(self) -> float:
        return self.bids[0].price if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0].price if self.asks else 0.0

    @property
    def mid_price(self) -> float:
        if self.best_bid > 0 and self.best_ask > 0:
            return (self.best_bid + self.best_ask) / 2.0
        return self.best_bid or self.best_ask

    @property
    def spread_pct(self) -> float:
        if self.best_bid <= 0 or self.best_ask <= 0:
            return 999.0
        return ((self.best_ask - self.best_bid) / self.best_bid) * 100.0


@dataclass(frozen=True)
class TradeTick:
    ticker: str
    timestamp: datetime
    price: float
    quantity: int  # в лотах
    is_buy: bool


@dataclass(frozen=True)
class Signal:
    ticker: str
    side: Side
    strategy: str
    reason: str
    confidence: float = 1.0


@dataclass
class Position:
    ticker: str
    side: Side
    lots: int
    lot_size: int
    shares: int
    entry_price: float
    entry_commission: float
    strategy: str
    reason: str
    opened_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    trailing_active: bool = False
    figi: str = ""


@dataclass
class PendingLimitOrder:
    ticker: str
    side: Side
    lots: int
    lot_size: int
    limit_price: float
    strategy: str
    reason: str
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    ttl_seconds: float = 8.0
    order_id: str = field(default_factory=lambda: str(uuid4()))
    broker_order_id: str | None = None


@dataclass
class ClosedTrade:
    ticker: str
    side: Side
    lots: int
    shares: int
    entry_price: float
    exit_price: float
    gross_pnl: float
    commission: float
    net_pnl: float
    strategy: str
    entry_reason: str
    exit_reason: str
    opened_at: datetime
    closed_at: datetime


@dataclass
class BrokerStats:
    initial_balance: float
    cash: float
    equity: float
    realized_gross_pnl: float
    unrealized_pnl: float
    net_pnl: float
    total_commission: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    winrate: float
    profit_factor: float
    max_drawdown: float
    max_drawdown_pct: float
