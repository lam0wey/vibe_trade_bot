from decimal import Decimal
from pathlib import Path
import ssl
import certifi
import httpx


def build_tinvest_ssl_context(ca_path: str | Path = "certs/russian_trusted_root_ca.pem") -> ssl.SSLContext | bool:
    """Создать SSLContext с корневым сертификатом Минцифры для T-Invest API."""
    path = Path(ca_path)
    if path.exists():
        ctx = ssl.create_default_context(cafile=certifi.where())
        ctx.load_verify_locations(cafile=str(path))
        return ctx
    return True


def quotation_to_decimal(q: dict | None) -> Decimal:
    """Точный парсинг Quotation / MoneyValue (учитывая строковые units и знак на обоих полях)."""
    if not q:
        return Decimal("0")
    units = Decimal(str(q.get("units", 0)))
    nano = Decimal(str(q.get("nano", 0)))
    return units + nano / Decimal("1000000000")


def quotation_to_float(q: dict | None) -> float:
    return float(quotation_to_decimal(q))


def float_to_quotation(value: float) -> dict[str, str | int]:
    d = Decimal(str(round(value, 6)))
    units = int(d)
    nano = int((d - Decimal(units)) * Decimal("1000000000"))
    return {"units": str(units), "nano": nano}


def create_tinvest_async_client(
    token: str,
    base_url: str = "https://invest-public-api.tinkoff.ru/rest",
    timeout: float = 8.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    kwargs: dict = {
        "base_url": base_url,
        "headers": {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        "timeout": timeout,
    }
    if transport is not None:
        kwargs["transport"] = transport
    else:
        kwargs["verify"] = build_tinvest_ssl_context()
    return httpx.AsyncClient(**kwargs)
