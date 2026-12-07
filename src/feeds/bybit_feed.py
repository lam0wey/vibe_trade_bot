from datetime import datetime, timezone
import httpx

from src.config import CRYPTO_INSTRUMENTS, InstrumentSpec
from src.core.models import OrderBook, OrderBookLevel, TradeTick
from src.feeds.base import BaseMarketFeed


class BybitMarketFeed(BaseMarketFeed):
    """
    Публичный фид Bybit V5 Spot API (без API-ключей и регистрации).
    Только чтение стакана (orderbook) и ленты сделок (recent-trade).
    """

    BASE_URL = "https://api.bybit.com"

    def __init__(self, instruments: dict[str, InstrumentSpec] | None = None) -> None:
        self.instruments = instruments or CRYPTO_INSTRUMENTS
        self._client = httpx.AsyncClient(base_url=self.BASE_URL, timeout=6.0)
        self.last_error: str | None = None

    @staticmethod
    def _parse_orderbook(ticker: str, payload: dict, lot_size: float) -> OrderBook | None:
        if payload.get("retCode") != 0:
            return None
        res = payload.get("result") or {}
        now = datetime.now(timezone.utc)
        bids = [
            OrderBookLevel(price=float(p), quantity=max(1, int(float(q) / lot_size)))
            for p, q in res.get("b", [])
            if float(p) > 0 and float(q) > 0
        ]
        asks = [
            OrderBookLevel(price=float(p), quantity=max(1, int(float(q) / lot_size)))
            for p, q in res.get("a", [])
            if float(p) > 0 and float(q) > 0
        ]
        if not bids or not asks:
            return None
        return OrderBook(ticker=ticker, timestamp=now, bids=bids, asks=asks)

    @staticmethod
    def _parse_trades(ticker: str, payload: dict, lot_size: float) -> list[TradeTick]:
        if payload.get("retCode") != 0:
            return []
        res = payload.get("result") or {}
        now = datetime.now(timezone.utc)
        ticks: list[TradeTick] = []
        for tr in res.get("list", []):
            price = float(tr.get("price", 0))
            size = float(tr.get("size", 0))
            if price > 0 and size > 0:
                ticks.append(
                    TradeTick(
                        ticker=ticker,
                        timestamp=now,
                        price=price,
                        quantity=max(1, int(size / lot_size)),
                        is_buy=(tr.get("side") == "Buy"),
                    )
                )
        return ticks

    async def _get(self, path: str, params: dict) -> dict | None:
        try:
            resp = await self._client.get(path, params=params)
            if resp.status_code != 200:
                self.last_error = f"Bybit HTTP {resp.status_code}: {resp.text[:120]}"
                return None
            self.last_error = None
            return resp.json()
        except Exception as exc:
            self.last_error = str(exc)
            return None

    async def fetch_batch(self) -> list[tuple[OrderBook, list[TradeTick]]]:
        batch: list[tuple[OrderBook, list[TradeTick]]] = []
        for ticker, spec in self.instruments.items():
            ob_data = await self._get(
                "/v5/market/orderbook",
                {"category": "spot", "symbol": ticker, "limit": 10},
            )
            if not ob_data:
                continue
            ob = self._parse_orderbook(ticker, ob_data, spec.lot_size)
            if not ob:
                continue

            tr_data = await self._get(
                "/v5/market/recent-trade",
                {"category": "spot", "symbol": ticker, "limit": 10},
            )
            ticks = self._parse_trades(ticker, tr_data, spec.lot_size) if tr_data else []
            batch.append((ob, ticks))
        return batch

    async def close(self) -> None:
        await self._client.aclose()
