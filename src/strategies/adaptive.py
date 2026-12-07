from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
import math

from src.core.models import OrderBook, Position, Side, Signal, TradeTick
from src.strategies.base import BaseStrategy


@dataclass
class _Bar:
    bar_id: int
    start_minute: int
    last_minute: int
    minutes_count: int
    o: float
    h: float
    l: float
    c: float


class AdaptiveTrendReversionStrategy(BaseStrategy):
    """
    Адаптивная стратегия на базе Kaufman Efficiency Ratio (ER) на 15-минутных барах:
    - В тренде (ER >= 0.22): пробой 20-барного канала Donchian с выходом по 10-барному экстремуму или трейлингу.
    - Во флэте (ER < 0.22): отскок от полос Боллинджера (20, 2.2 sigma) с подтверждением свечи и целью на SMA-20.
    Агрегирует бары из потока тиков/стакана по времени timestamp.
    """

    name = "adaptive"

    def __init__(
        self,
        bar_minutes: int = 60,
        er_threshold: float = 0.15,
        bb_k: float = 2.0,
        exit_donchian: int = 10,
    ) -> None:
        self.bar_minutes = bar_minutes
        self.er_threshold = er_threshold
        self.bb_k = bb_k
        self.exit_donchian = exit_donchian
        self._bars: dict[str, list[_Bar]] = defaultdict(list)
        self._current: dict[str, _Bar] = {}
        self._bar_seq: dict[str, int] = defaultdict(int)
        self._last_eval_bar: dict[str, int] = {}
        self._last_close_bar: dict[str, int] = {}

    def _update_bar(self, ticker: str, ts: datetime, price: float) -> None:
        if price <= 0:
            return
        minute_id = int(ts.timestamp()) // 60
        cur = self._current.get(ticker)
        if cur is None:
            self._bar_seq[ticker] += 1
            self._current[ticker] = _Bar(
                bar_id=self._bar_seq[ticker],
                start_minute=minute_id,
                last_minute=minute_id,
                minutes_count=1,
                o=price,
                h=price,
                l=price,
                c=price,
            )
            return

        if minute_id != cur.last_minute and (
            cur.minutes_count >= self.bar_minutes or (minute_id - cur.start_minute) >= self.bar_minutes
        ):
            buf = self._bars[ticker]
            buf.append(cur)
            if len(buf) > 120:
                del buf[:-120]
            self._bar_seq[ticker] += 1
            self._current[ticker] = _Bar(
                bar_id=self._bar_seq[ticker],
                start_minute=minute_id,
                last_minute=minute_id,
                minutes_count=1,
                o=price,
                h=price,
                l=price,
                c=price,
            )
            return

        if minute_id != cur.last_minute:
            cur.last_minute = minute_id
            cur.minutes_count += 1
        cur.h = max(cur.h, price)
        cur.l = min(cur.l, price)
        cur.c = price

    def on_trade(self, tick: TradeTick) -> None:
        self._update_bar(tick.ticker, tick.timestamp, tick.price)

    @staticmethod
    def _efficiency_ratio(closes: list[float], n: int = 20) -> float:
        if len(closes) < n + 1:
            return 0.0
        sub = closes[-(n + 1) :]
        direction = abs(sub[-1] - sub[0])
        volatility = sum(abs(sub[i] - sub[i - 1]) for i in range(1, len(sub)))
        return direction / volatility if volatility > 0 else 0.0

    def _compute_indicators(self, ticker: str) -> dict | None:
        bars = self._bars.get(ticker, [])
        if len(bars) < 35:
            return None
        closes = [b.c for b in bars[-35:]]
        er = self._efficiency_ratio(closes, 20)
        win = closes[-20:]
        sma = sum(win) / 20.0
        std = math.sqrt(sum((x - sma) ** 2 for x in win) / 20.0)
        hi20 = max(b.h for b in bars[-21:-1])
        lo20 = min(b.l for b in bars[-21:-1])
        hi_ex = max(b.h for b in bars[-(self.exit_donchian + 1) : -1])
        lo_ex = min(b.l for b in bars[-(self.exit_donchian + 1) : -1])
        return {
            "er": er,
            "sma": sma,
            "std": std,
            "hi20": hi20,
            "lo20": lo20,
            "hi_ex": hi_ex,
            "lo_ex": lo_ex,
            "c_prev": closes[-2],
            "c_now": closes[-1],
            "o_now": bars[-1].o,
        }

    def should_close(self, position: Position, orderbook: OrderBook) -> str | None:
        cur = self._current.get(orderbook.ticker)
        if not cur or self._last_close_bar.get(orderbook.ticker) == cur.bar_id:
            return None
        ind = self._compute_indicators(orderbook.ticker)
        if not ind:
            return None
        self._last_close_bar[orderbook.ticker] = cur.bar_id
        c_now = ind["c_now"]
        if position.reason.startswith("trend_"):
            if (position.side == Side.LONG and c_now < ind["lo_ex"]) or (
                position.side == Side.SHORT and c_now > ind["hi_ex"]
            ):
                return "trend_exit"
        elif "flat_bb" in position.reason:
            if (position.side == Side.LONG and c_now >= ind["sma"]) or (
                position.side == Side.SHORT and c_now <= ind["sma"]
            ):
                return "mean_target"
        return None

    def on_orderbook(self, orderbook: OrderBook) -> Signal | None:
        if orderbook.ticker not in self._current:
            self._update_bar(orderbook.ticker, orderbook.timestamp, orderbook.mid_price)
        cur = self._current.get(orderbook.ticker)
        if not cur:
            return None
        if self._last_eval_bar.get(orderbook.ticker) == cur.bar_id:
            return None
        ind = self._compute_indicators(orderbook.ticker)
        if not ind:
            return None
        self._last_eval_bar[orderbook.ticker] = cur.bar_id

        er = ind["er"]
        c_now = ind["c_now"]
        c_prev = ind["c_prev"]
        sma = ind["sma"]
        std = ind["std"]

        if er >= self.er_threshold:
            if c_now > ind["hi20"]:
                return Signal(
                    ticker=orderbook.ticker,
                    side=Side.LONG,
                    strategy=self.name,
                    reason=f"trend_break_up (ER={er:.2f})",
                    confidence=min(1.0, er * 2.0),
                )
            if c_now < ind["lo20"]:
                return Signal(
                    ticker=orderbook.ticker,
                    side=Side.SHORT,
                    strategy=self.name,
                    reason=f"trend_break_dn (ER={er:.2f})",
                    confidence=min(1.0, er * 2.0),
                )
        elif std > 0:
            if c_prev < sma - self.bb_k * std and c_now > c_prev and c_now > ind["o_now"]:
                return Signal(
                    ticker=orderbook.ticker,
                    side=Side.LONG,
                    strategy=self.name,
                    reason=f"flat_bb_long (ER={er:.2f})",
                    confidence=0.8,
                )
            if c_prev > sma + self.bb_k * std and c_now < c_prev and c_now < ind["o_now"]:
                return Signal(
                    ticker=orderbook.ticker,
                    side=Side.SHORT,
                    strategy=self.name,
                    reason=f"flat_bb_short (ER={er:.2f})",
                    confidence=0.8,
                )
        return None
