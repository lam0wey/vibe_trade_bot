import random
from datetime import datetime, timezone

from src.config import DEFAULT_INSTRUMENTS, InstrumentSpec
from src.core.models import OrderBook, OrderBookLevel, TradeTick
from src.feeds.base import BaseMarketFeed


class MockMarketFeed(BaseMarketFeed):
    """
    Симулятор биржевого потока Мосбиржи (стакан 5 уровней + лента сделок).
    Моделирует случайное блуждание цены с периодическими микро-импульсами и дисбалансами стакана.
    """

    def __init__(self, instruments: dict[str, InstrumentSpec] | None = None, seed: int | None = None) -> None:
        self.instruments = instruments or DEFAULT_INSTRUMENTS
        self._rng = random.Random(seed)
        self._prices: dict[str, float] = {k: v.base_price for k, v in self.instruments.items()}
        self._regimes: dict[str, int] = {k: 0 for k in self.instruments}  # -1, 0, +1
        self._regime_ttl: dict[str, int] = {k: 0 for k in self.instruments}

    def _round_to_step(self, price: float, step: float) -> float:
        return round(round(price / step) * step, 4)

    async def fetch_batch(self) -> list[tuple[OrderBook, list[TradeTick]]]:
        now = datetime.now(timezone.utc)
        batch: list[tuple[OrderBook, list[TradeTick]]] = []

        for ticker, spec in self.instruments.items():
            if self._regime_ttl[ticker] <= 0:
                self._regimes[ticker] = self._rng.choices([-1, 0, 1], weights=[0.25, 0.50, 0.25])[0]
                self._regime_ttl[ticker] = self._rng.randint(6, 18)
            self._regime_ttl[ticker] -= 1

            regime = self._regimes[ticker]
            drift = regime * spec.min_price_step * self._rng.uniform(0.5, 2.5)
            noise = self._rng.gauss(0, spec.min_price_step * 1.5)
            mid = max(spec.min_price_step * 10, self._prices[ticker] + drift + noise)
            mid = self._round_to_step(mid, spec.min_price_step)
            self._prices[ticker] = mid

            spread_steps = self._rng.choice([1, 1, 2])
            half_spread = (spread_steps * spec.min_price_step) / 2.0
            best_bid = self._round_to_step(mid - half_spread, spec.min_price_step)
            best_ask = self._round_to_step(best_bid + spread_steps * spec.min_price_step, spec.min_price_step)

            # В тренде/импульсе создаём дисбаланс в стакане
            bid_bias = 3.2 if regime > 0 else (0.35 if regime < 0 else 1.0)
            ask_bias = 3.2 if regime < 0 else (0.35 if regime > 0 else 1.0)

            bids = [
                OrderBookLevel(
                    price=self._round_to_step(best_bid - i * spec.min_price_step, spec.min_price_step),
                    quantity=max(5, int(self._rng.randint(15, 70) * bid_bias)),
                )
                for i in range(5)
            ]
            asks = [
                OrderBookLevel(
                    price=self._round_to_step(best_ask + i * spec.min_price_step, spec.min_price_step),
                    quantity=max(5, int(self._rng.randint(15, 70) * ask_bias)),
                )
                for i in range(5)
            ]

            ob = OrderBook(ticker=ticker, timestamp=now, bids=bids, asks=asks)

            # Генерируем 1-3 тика в ленте
            ticks: list[TradeTick] = []
            for _ in range(self._rng.randint(1, 3)):
                if regime > 0:
                    is_buy = self._rng.random() < 0.78
                elif regime < 0:
                    is_buy = self._rng.random() < 0.22
                else:
                    is_buy = self._rng.random() < 0.50

                vol = self._rng.randint(5, 45) if regime != 0 and self._rng.random() < 0.35 else self._rng.randint(2, 15)
                ticks.append(
                    TradeTick(
                        ticker=ticker,
                        timestamp=now,
                        price=best_ask if is_buy else best_bid,
                        quantity=vol,
                        is_buy=is_buy,
                    )
                )

            batch.append((ob, ticks))

        return batch
