import asyncio
from collections import defaultdict, deque
from datetime import datetime, timezone
import httpx

from src.config import DEFAULT_INSTRUMENTS, InstrumentSpec
from src.core.models import OrderBook, OrderBookLevel, TradeTick
from src.feeds.base import BaseMarketFeed
from src.feeds.tinvest_http import create_tinvest_async_client, quotation_to_float


def _quotation_to_float(q: dict | None) -> float:
    return quotation_to_float(q)


class TInvestMarketFeed(BaseMarketFeed):
    """
    Подключение к официальному T-Invest REST API (только MarketDataService: GetOrderBook & GetLastTrades).
    Не отправляет и не подписывает никакие торговые поручения.
    """

    BASE_URL = "https://invest-public-api.tinkoff.ru/rest"

    def __init__(
        self,
        token: str,
        instruments: dict[str, InstrumentSpec] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.token = token
        self.instruments = instruments or DEFAULT_INSTRUMENTS
        self._client = create_tinvest_async_client(
            token=token, base_url=self.BASE_URL, timeout=5.0, transport=transport
        )
        self._sem = asyncio.Semaphore(4)
        self._seen_trades: dict[str, deque[tuple]] = defaultdict(lambda: deque(maxlen=500))
        self.last_error: str | None = None

    async def _post(self, service_method: str, payload: dict) -> dict | None:
        for attempt in range(2):
            try:
                resp = await self._client.post(f"/{service_method}", json=payload)
                if resp.status_code == 429 and attempt == 0:
                    reset_raw = resp.headers.get("x-ratelimit-reset", "1")
                    try:
                        wait_sec = min(5.0, max(0.2, float(reset_raw)))
                    except ValueError:
                        wait_sec = 1.0
                    await asyncio.sleep(wait_sec)
                    continue
                if resp.status_code != 200:
                    self.last_error = f"HTTP {resp.status_code}: {resp.text[:160]}"
                    return None
                self.last_error = None
                return resp.json()
            except Exception as exc:
                self.last_error = str(exc)
                return None
        return None

    async def fetch_orderbook(self, ticker: str, figi: str, depth: int = 1) -> OrderBook | None:
        ob_data = await self._post(
            "tinkoff.public.invest.api.contract.v1.MarketDataService/GetOrderBook",
            {"figi": figi, "depth": depth},
        )
        if not ob_data:
            return None
        bids = [
            OrderBookLevel(price=quotation_to_float(lvl.get("price")), quantity=int(lvl.get("quantity", 0)))
            for lvl in ob_data.get("bids", [])
            if quotation_to_float(lvl.get("price")) > 0
        ]
        asks = [
            OrderBookLevel(price=quotation_to_float(lvl.get("price")), quantity=int(lvl.get("quantity", 0)))
            for lvl in ob_data.get("asks", [])
            if quotation_to_float(lvl.get("price")) > 0
        ]
        if not bids or not asks:
            return None
        return OrderBook(ticker=ticker, timestamp=datetime.now(timezone.utc), bids=bids, asks=asks)

    async def _fetch_one(self, ticker: str, spec: InstrumentSpec) -> tuple[OrderBook, list[TradeTick]] | None:
        async with self._sem:
            now = datetime.now(timezone.utc)
            ob_data, trades_data = await asyncio.gather(
                self._post(
                    "tinkoff.public.invest.api.contract.v1.MarketDataService/GetOrderBook",
                    {"figi": spec.figi, "depth": 10},
                ),
                self._post(
                    "tinkoff.public.invest.api.contract.v1.MarketDataService/GetLastTrades",
                    {"figi": spec.figi},
                ),
            )
            if not ob_data:
                return None

            bids = [
                OrderBookLevel(
                    price=_quotation_to_float(lvl.get("price")),
                    quantity=int(lvl.get("quantity", 0)),
                )
                for lvl in ob_data.get("bids", [])
                if _quotation_to_float(lvl.get("price")) > 0
            ]
            asks = [
                OrderBookLevel(
                    price=_quotation_to_float(lvl.get("price")),
                    quantity=int(lvl.get("quantity", 0)),
                )
                for lvl in ob_data.get("asks", [])
                if _quotation_to_float(lvl.get("price")) > 0
            ]
            if not bids or not asks:
                return None

            ob = OrderBook(ticker=ticker, timestamp=now, bids=bids, asks=asks)

            ticks: list[TradeTick] = []
            seen = self._seen_trades[ticker]
            if trades_data:
                for tr in trades_data.get("trades", [])[-15:]:
                    price = _quotation_to_float(tr.get("price"))
                    qty = int(tr.get("quantity", 0))
                    direction = tr.get("direction", "")
                    if price <= 0 or qty <= 0:
                        continue
                    ts_raw = tr.get("time")
                    try:
                        tick_ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")) if ts_raw else now
                    except ValueError:
                        tick_ts = now
                    is_buy = direction == "TRADE_DIRECTION_BUY"
                    key = (tick_ts.isoformat(), price, qty, is_buy)
                    if key in seen:
                        continue
                    seen.append(key)
                    ticks.append(
                        TradeTick(
                            ticker=ticker,
                            timestamp=tick_ts,
                            price=price,
                            quantity=qty,
                            is_buy=is_buy,
                        )
                    )

            return ob, ticks

    async def fetch_batch(self) -> list[tuple[OrderBook, list[TradeTick]]]:
        results = await asyncio.gather(*(self._fetch_one(t, s) for t, s in self.instruments.items()))
        return [item for item in results if item is not None]

    async def close(self) -> None:
        await self._client.aclose()
