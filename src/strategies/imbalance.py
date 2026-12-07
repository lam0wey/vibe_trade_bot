from collections import defaultdict, deque

from src.core.models import OrderBook, Side, Signal, TradeTick
from src.strategies.base import BaseStrategy


class OrderBookImbalanceStrategy(BaseStrategy):
    """
    Стаканный скальпинг (Order Book Imbalance):
    Ищет существенный перевес объёма на лучших уровнях Bid vs Ask
    с подтверждением по последним сделкам в ленте.
    """

    name = "imbalance"

    def __init__(self, depth: int = 5, imbalance_ratio: float = 2.5, trade_window: int = 10) -> None:
        self.depth = depth
        self.imbalance_ratio = imbalance_ratio
        self._recent_trades: dict[str, deque[TradeTick]] = defaultdict(lambda: deque(maxlen=trade_window))

    def on_trade(self, tick: TradeTick) -> None:
        self._recent_trades[tick.ticker].append(tick)

    def on_orderbook(self, orderbook: OrderBook) -> Signal | None:
        if not orderbook.bids or not orderbook.asks:
            return None

        bid_vol = sum(lvl.quantity for lvl in orderbook.bids[: self.depth])
        ask_vol = sum(lvl.quantity for lvl in orderbook.asks[: self.depth])
        if bid_vol <= 0 or ask_vol <= 0:
            return None

        trades = self._recent_trades.get(orderbook.ticker)
        buy_flow = sum(t.quantity for t in trades if t.is_buy) if trades else 0
        sell_flow = sum(t.quantity for t in trades if not t.is_buy) if trades else 0

        ratio_bid = bid_vol / ask_vol
        ratio_ask = ask_vol / bid_vol

        if ratio_bid >= self.imbalance_ratio and buy_flow >= sell_flow:
            return Signal(
                ticker=orderbook.ticker,
                side=Side.LONG,
                strategy=self.name,
                reason=f"bid_imbalance x{ratio_bid:.2f} (flow +{buy_flow}/-{sell_flow})",
                confidence=min(1.0, ratio_bid / (self.imbalance_ratio * 2)),
            )

        if ratio_ask >= self.imbalance_ratio and sell_flow >= buy_flow:
            return Signal(
                ticker=orderbook.ticker,
                side=Side.SHORT,
                strategy=self.name,
                reason=f"ask_imbalance x{ratio_ask:.2f} (flow +{buy_flow}/-{sell_flow})",
                confidence=min(1.0, ratio_ask / (self.imbalance_ratio * 2)),
            )

        return None
