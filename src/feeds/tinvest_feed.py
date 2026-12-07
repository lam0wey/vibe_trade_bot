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

    def __init__(self, token: str, instruments: dict[str, InstrumentSpec] | None = None) -> None:
        self.token = token
        self.instruments = instruments or DEFAULT_INSTRUMENTS
        self._client = create_tinvest_async_client(token=token, base_url=self.BASE_URL, timeout=5.0)
        self.last_error: str | None = None

    async def _post(self, service_method: str, payload: dict) -> dict | None:
        try:
            resp = await self._client.post(f"/{service_method}", json=payload)
            if resp.status_code != 200:
                self.last_error = f"HTTP {resp.status_code}: {resp.text[:160]}"
                return None
            self.last_error = None
            return resp.json()
        except Exception as exc:
            self.last_error = str(exc)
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

    async def fetch_batch(self) -> list[tuple[OrderBook, list[TradeTick]]]:
        batch: list[tuple[OrderBook, list[TradeTick]]] = []
        now = datetime.now(timezone.utc)

        for ticker, spec in self.instruments.items():
            ob_data = await self._post(
                "tinkoff.public.invest.api.contract.v1.MarketDataService/GetOrderBook",
                {"figi": spec.figi, "depth": 10},
            )
            if not ob_data:
                continue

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
                continue

            ob = OrderBook(ticker=ticker, timestamp=now, bids=bids, asks=asks)

            trades_data = await self._post(
                "tinkoff.public.invest.api.contract.v1.MarketDataService/GetLastTrades",
                {"figi": spec.figi},
            )
            ticks: list[TradeTick] = []
            if trades_data:
                for tr in trades_data.get("trades", [])[-5:]:
                    price = _quotation_to_float(tr.get("price"))
                    qty = int(tr.get("quantity", 0))
                    direction = tr.get("direction", "")
                    if price > 0 and qty > 0:
                        ticks.append(
                            TradeTick(
                                ticker=ticker,
                                timestamp=now,
                                price=price,
                                quantity=qty,
                                is_buy=(direction == "TRADE_DIRECTION_BUY"),
                            )
                        )

            batch.append((ob, ticks))

        return batch

    async def close(self) -> None:
        await self._client.aclose()
