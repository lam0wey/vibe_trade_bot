from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import random
import httpx

from src.config import BEST_FORTS_US_INSTRUMENTS, CRYPTO_INSTRUMENTS, DEFAULT_INSTRUMENTS, InstrumentSpec, settings
from src.core.engine import STRATEGY_REGISTRY
from src.core.models import OrderBook, OrderBookLevel, TradeTick
from src.core.paper_broker import PaperBroker
from src.core.risk_manager import RiskConfig, RiskManager
from src.feeds.tinvest_http import create_tinvest_async_client, quotation_to_float


@dataclass(frozen=True)
class HistoricalCandle:
    ticker: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


def _q2f(q: dict | None) -> float:
    return quotation_to_float(q)


async def fetch_tinvest_candles(
    token: str,
    ticker: str = "SBER",
    hours: int = 24,
    interval: str = "CANDLE_INTERVAL_1_MIN",
) -> list[HistoricalCandle]:
    """Загрузить исторические свечи из T-Invest API (только чтение)."""
    spec = (DEFAULT_INSTRUMENTS | BEST_FORTS_US_INSTRUMENTS).get(ticker)
    if not spec or not token:
        return []

    now = datetime.now(timezone.utc)
    from_dt = now - timedelta(hours=hours)

    try:
        async with create_tinvest_async_client(token=token, timeout=8.0) as client:
            resp = await client.post(
                "/tinkoff.public.invest.api.contract.v1.MarketDataService/GetCandles",
                json={
                    "figi": spec.figi,
                    "from": from_dt.isoformat(),
                    "to": now.isoformat(),
                    "interval": interval,
                },
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
    except Exception:
        return []

    candles: list[HistoricalCandle] = []
    for c in data.get("candles", []):
        ts_raw = c.get("time")
        ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")) if ts_raw else now
        candles.append(
            HistoricalCandle(
                ticker=ticker,
                timestamp=ts,
                open=_q2f(c.get("open")),
                high=_q2f(c.get("high")),
                low=_q2f(c.get("low")),
                close=_q2f(c.get("close")),
                volume=int(c.get("volume", 0)),
            )
        )
    return candles


async def fetch_bybit_candles(
    ticker: str = "BTCUSDT",
    interval: str = "60",
    limit: int = 200,
) -> list[HistoricalCandle]:
    """Загрузить исторические свечи из публичного Bybit V5 API (без ключей)."""
    if ticker not in CRYPTO_INSTRUMENTS:
        return []
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                "https://api.bybit.com/v5/market/kline",
                params={"category": "spot", "symbol": ticker, "interval": interval, "limit": limit},
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            if data.get("retCode") != 0:
                return []
            raw_list = (data.get("result") or {}).get("list", [])
    except Exception:
        return []

    candles: list[HistoricalCandle] = []
    # Bybit возвращает от новых к старым -> разворачиваем
    for row in reversed(raw_list):
        ts = datetime.fromtimestamp(int(row[0]) / 1000.0, tz=timezone.utc)
        candles.append(
            HistoricalCandle(
                ticker=ticker,
                timestamp=ts,
                open=float(row[1]),
                high=float(row[2]),
                low=float(row[3]),
                close=float(row[4]),
                volume=max(1, int(float(row[5]))),
            )
        )
    return candles


def generate_synthetic_candles(ticker: str = "SBER", count: int = 180, seed: int = 42) -> list[HistoricalCandle]:
    spec = DEFAULT_INSTRUMENTS.get(ticker, DEFAULT_INSTRUMENTS["SBER"])
    rng = random.Random(seed)
    price = spec.base_price
    now = datetime.now(timezone.utc) - timedelta(minutes=count)
    out: list[HistoricalCandle] = []
    for i in range(count):
        step = rng.gauss(0, spec.min_price_step * 8)
        open_p = price
        close_p = max(spec.min_price_step * 10, round(open_p + step, 2))
        high_p = round(max(open_p, close_p) + abs(rng.gauss(0, spec.min_price_step * 4)), 2)
        low_p = round(min(open_p, close_p) - abs(rng.gauss(0, spec.min_price_step * 4)), 2)
        out.append(
            HistoricalCandle(
                ticker=ticker,
                timestamp=now + timedelta(minutes=i),
                open=open_p,
                high=high_p,
                low=low_p,
                close=close_p,
                volume=rng.randint(40, 300),
            )
        )
        price = close_p
    return out


class Backtester:
    """Исторический бэктестер стратегий поверх свечей с учётом спреда, комиссий и трейлинг-стопа."""

    def __init__(
        self,
        initial_balance: float = 100_000.0,
        commission_rate: float = 0.0005,
        instruments: dict[str, InstrumentSpec] | None = None,
        cash_sweep_enabled: bool = False,
        cash_sweep_ticker: str = "TMON",
        cash_sweep_apy: float = 0.15,
        cash_sweep_commission_rate: float = 0.0,
    ) -> None:
        self.initial_balance = initial_balance
        self.commission_rate = commission_rate
        self.instruments = instruments or (DEFAULT_INSTRUMENTS | CRYPTO_INSTRUMENTS | BEST_FORTS_US_INSTRUMENTS)
        self.cash_sweep_enabled = cash_sweep_enabled
        self.cash_sweep_ticker = cash_sweep_ticker
        self.cash_sweep_apy = cash_sweep_apy
        self.cash_sweep_commission_rate = cash_sweep_commission_rate

    def run(
        self,
        candles: list[HistoricalCandle],
        strategy_name: str = "impulse_vwap",
        risk_config: RiskConfig | None = None,
        cash_sweep_candles: list[HistoricalCandle] | None = None,
    ) -> dict:
        strat_cls = STRATEGY_REGISTRY.get(strategy_name, STRATEGY_REGISTRY["impulse_vwap"])
        strategy = strat_cls()
        broker = PaperBroker(
            initial_balance=self.initial_balance,
            commission_rate=self.commission_rate,
            park_cash_enabled=self.cash_sweep_enabled,
            parked_ticker=self.cash_sweep_ticker,
            park_commission_rate=self.cash_sweep_commission_rate,
        )
        cfg = risk_config or RiskConfig(
            max_daily_loss_pct=settings.max_daily_loss_pct,
            max_position_pct=settings.max_position_pct,
            max_spread_pct=settings.max_spread_pct,
            stop_loss_pct=settings.stop_loss_pct,
            take_profit_pct=settings.take_profit_pct,
            trailing_activation_pct=settings.trailing_activation_pct,
            trailing_distance_pct=settings.trailing_distance_pct,
            cooldown_seconds=settings.cooldown_seconds,
            max_hold_seconds=settings.max_hold_seconds,
            long_only=settings.long_only,
        )
        risk = RiskManager(cfg)
        broker.record_equity_point(candles[0].timestamp if candles else datetime.now(timezone.utc))

        sweep_price = 140.0 if self.cash_sweep_ticker == "TMON" else 1.55
        sweep_map = {c.timestamp.date(): c.close for c in (cash_sweep_candles or [])}
        prev_ts = candles[0].timestamp if candles else None

        def _maybe_sweep(ts: datetime) -> None:
            if not self.cash_sweep_enabled:
                return
            eq = broker.get_equity()
            if risk.should_sweep(free_rub=broker.cash, equity=eq, reserved_cash=broker.get_reserved_cash(), now=ts) > 0:
                op_buffer = max(cfg.sweep_buffer_rub, max(0.0, eq) * (cfg.sweep_buffer_pct / 100.0))
                parked = broker.park_idle_cash(buffer_rub=op_buffer, min_sweep_rub=cfg.sweep_min_rub)
                if parked > 0:
                    risk.register_sweep(ts)

        for candle in candles:
            if self.cash_sweep_enabled:
                if candle.timestamp.date() in sweep_map:
                    sweep_price = sweep_map[candle.timestamp.date()]
                elif prev_ts is not None:
                    dt_years = max(0.0, (candle.timestamp - prev_ts).total_seconds()) / (365.0 * 86400.0)
                    sweep_price *= 1.0 + self.cash_sweep_apy * dt_years
                prev_ts = candle.timestamp
                sweep_half_spread = sweep_price * 0.0001  # 0.02% спред
                broker.update_orderbook(
                    OrderBook(
                        ticker=self.cash_sweep_ticker,
                        timestamp=candle.timestamp,
                        bids=[OrderBookLevel(price=round(sweep_price - sweep_half_spread, 4), quantity=1_000_000)],
                        asks=[OrderBookLevel(price=round(sweep_price + sweep_half_spread, 4), quantity=1_000_000)],
                    )
                )

            spec = self.instruments.get(candle.ticker, DEFAULT_INSTRUMENTS["SBER"])
            half_spread = spec.min_price_step
            is_bull = candle.close >= candle.open
            candle_range = max(spec.min_price_step, candle.high - candle.low)
            body_ratio = abs(candle.close - candle.open) / candle_range
            skew = 1.0 + body_ratio * 2.0  # 1.0..3.0 только при сильной направленной свече
            bid_vol = int(candle.volume * (skew if is_bull else 1.0)) + 10
            ask_vol = int(candle.volume * (1.0 if is_bull else skew)) + 10

            ob = OrderBook(
                ticker=candle.ticker,
                timestamp=candle.timestamp,
                bids=[OrderBookLevel(price=round(candle.close - half_spread, 4), quantity=bid_vol)],
                asks=[OrderBookLevel(price=round(candle.close + half_spread, 4), quantity=ask_vol)],
            )
            broker.update_orderbook(ob)
            for px in (candle.open, candle.high, candle.low, candle.close):
                strategy.on_trade(
                    TradeTick(
                        ticker=candle.ticker,
                        timestamp=candle.timestamp,
                        price=px,
                        quantity=max(1, candle.volume // 4),
                        is_buy=is_bull,
                    )
                )

            pos = broker.positions.get(candle.ticker)
            if pos is not None:
                exit_reason = risk.check_exit(pos, ob, now=candle.timestamp) or strategy.should_close(pos, ob)
                if exit_reason:
                    trade = broker.close_position(candle.ticker, reason=exit_reason)
                    if trade:
                        risk.register_trade_result(candle.ticker, trade.net_pnl, candle.timestamp)
                _maybe_sweep(candle.timestamp)
                continue

            signal = strategy.on_orderbook(ob)
            if not signal or (risk.config.long_only and strategy.name != "recommended" and signal.side.value == "SHORT"):
                _maybe_sweep(candle.timestamp)
                continue

            equity = broker.get_equity()
            allowed, _ = risk.can_open(
                ticker=candle.ticker,
                orderbook=ob,
                equity=equity,
                initial_balance=broker.initial_balance,
                now=candle.timestamp,
            )
            if not allowed:
                _maybe_sweep(candle.timestamp)
                continue

            ref_price = ob.best_ask if signal.side.value == "LONG" else ob.best_bid
            lots = risk.calculate_lots(equity=equity, price=ref_price, lot_size=spec.lot_size)
            if lots > 0:
                sl, tp = risk.compute_sl_tp(signal.side, ref_price)
                broker.open_position(
                    ticker=candle.ticker,
                    side=signal.side,
                    lots=lots,
                    lot_size=spec.lot_size,
                    strategy=signal.strategy,
                    reason=signal.reason,
                    stop_loss_price=sl,
                    take_profit_price=tp,
                )

            _maybe_sweep(candle.timestamp)

        # Закрываем остаточную позицию в конце истории
        for ticker in list(broker.positions.keys()):
            broker.close_position(ticker, reason="end_of_backtest")

        broker.record_equity_point(candles[-1].timestamp if candles else datetime.now(timezone.utc))
        stats = asdict(broker.get_stats())
        return {
            "strategy": strategy_name,
            "candles_processed": len(candles),
            "final_equity": round(stats["equity"], 2),
            "net_pnl": round(stats["equity"] - self.initial_balance, 2),
            "parked_value": round(broker.get_parked_value(), 2),
            "stats": stats,
            "analytics": broker.get_analytics(),
            "equity_curve": broker.equity_curve[-150:],
            "recent_trades": [
                {
                    "ticker": t.ticker,
                    "side": t.side.value,
                    "entry_price": round(t.entry_price, 2),
                    "exit_price": round(t.exit_price, 2),
                    "net_pnl": round(t.net_pnl, 2),
                    "commission": round(t.commission, 2),
                    "exit_reason": t.exit_reason,
                }
                for t in reversed(broker.closed_trades[-20:])
            ],
        }

    def compare_strategies(
        self,
        candles: list[HistoricalCandle],
        strategies: list[str] | None = None,
        risk_config: RiskConfig | None = None,
    ) -> list[dict]:
        names = strategies or list(STRATEGY_REGISTRY.keys())
        results = []
        for name in names:
            res = self.run(candles=candles, strategy_name=name, risk_config=risk_config)
            s = res["stats"]
            results.append(
                {
                    "strategy": name,
                    "net_pnl": s["net_pnl"],
                    "total_trades": s["total_trades"],
                    "winrate": s["winrate"],
                    "profit_factor": s["profit_factor"],
                    "max_drawdown_pct": s["max_drawdown_pct"],
                    "total_commission": s["total_commission"],
                }
            )
        results.sort(key=lambda r: r["net_pnl"], reverse=True)
        return results
