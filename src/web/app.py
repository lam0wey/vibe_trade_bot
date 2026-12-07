import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from src.config import CRYPTO_INSTRUMENTS, settings
from src.core.backtester import Backtester, fetch_bybit_candles, fetch_tinvest_candles, generate_synthetic_candles
from src.core.engine import TradingEngine

STATIC_DIR = Path(__file__).parent / "static"


class StrategyPayload(BaseModel):
    strategy: str


class ExecutionModePayload(BaseModel):
    mode: str


class BacktestPayload(BaseModel):
    ticker: str = "SBER"
    strategy: str = "impulse_vwap"
    hours: int = 24


class BacktestComparePayload(BaseModel):
    ticker: str = "SBER"
    hours: int = 24


class FeedModePayload(BaseModel):
    mode: str


class TradeModePayload(BaseModel):
    mode: str


class RiskUpdatePayload(BaseModel):
    max_daily_loss_pct: float | None = Field(default=None, ge=0.1, le=50.0)
    max_position_pct: float | None = Field(default=None, ge=1.0, le=100.0)
    max_spread_pct: float | None = Field(default=None, ge=0.01, le=5.0)
    stop_loss_pct: float | None = Field(default=None, gt=0.01, le=20.0)
    take_profit_pct: float | None = Field(default=None, gt=0.01, le=50.0)
    trailing_activation_pct: float | None = Field(default=None, ge=0.0, le=20.0)
    trailing_distance_pct: float | None = Field(default=None, ge=0.0, le=10.0)
    cooldown_seconds: float | None = Field(default=None, ge=0.0, le=600.0)
    max_hold_seconds: float | None = Field(default=None, ge=5.0, le=86400.0 * 90)
    commission_rate: float | None = Field(default=None, ge=0.0, le=0.05)
    long_only: bool | None = None
    park_idle_cash: bool | None = None
    cash_sweep_ticker: str | None = None
    cash_sweep_min_rub: float | None = Field(default=None, ge=0.0, le=1_000_000.0)


def _is_allowed_origin(origin: str | None) -> bool:
    if not origin:
        return True
    try:
        parsed = urlparse(origin)
    except Exception:
        return False
    return parsed.scheme in ("http", "https") and parsed.hostname in ("127.0.0.1", "localhost")


def create_app(auto_start: bool = True) -> FastAPI:
    engine = TradingEngine()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if auto_start:
            engine.start()
        try:
            yield
        finally:
            await engine.stop()
            await engine.close()

    app = FastAPI(title="MOEX Paper Scalper", lifespan=lifespan)
    app.state.engine = engine

    @app.middleware("http")
    async def csrf_origin_middleware(request: Request, call_next):
        if request.method in ("POST", "PUT", "DELETE"):
            origin = request.headers.get("origin") or request.headers.get("referer")
            if origin and not _is_allowed_origin(origin):
                return JSONResponse(status_code=403, content={"detail": "Forbidden origin"})
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        html_path = STATIC_DIR / "index.html"
        return html_path.read_text(encoding="utf-8")

    @app.get("/api/snapshot")
    async def get_snapshot() -> dict:
        return engine.get_snapshot()

    @app.post("/api/start")
    async def start_bot() -> dict:
        engine.start()
        return {"running": engine.running}

    @app.post("/api/stop")
    async def stop_bot() -> dict:
        await engine.stop()
        return {"running": engine.running}

    @app.post("/api/reset")
    async def reset_bot() -> dict:
        ok = await engine.reset_paper()
        if not ok:
            raise HTTPException(status_code=400, detail="Reset is only allowed in paper trade_mode")
        return {"status": "reset"}

    @app.post("/api/strategy")
    async def switch_strategy(payload: StrategyPayload) -> dict:
        if not engine.set_strategy(payload.strategy):
            raise HTTPException(status_code=400, detail="Unknown strategy")
        return {"strategy": engine.strategy_name}

    @app.post("/api/execution-mode")
    async def switch_execution_mode(payload: ExecutionModePayload) -> dict:
        ok, msg = engine.set_execution_mode(payload.mode)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"execution_mode": engine.execution_mode}

    @app.post("/api/feed")
    async def switch_feed(payload: FeedModePayload) -> dict:
        ok, msg = await engine.switch_feed(payload.mode)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"feed_mode": engine.feed_mode, "message": msg}

    @app.post("/api/trade-mode")
    async def switch_trade_mode(payload: TradeModePayload) -> dict:
        ok, msg = await engine.switch_trade_mode(payload.mode)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"trade_mode": engine.trade_mode, "message": msg}

    @app.post("/api/broker/sync")
    async def sync_broker() -> dict:
        return await engine.sync_account()

    @app.post("/api/risk")
    async def update_risk(payload: RiskUpdatePayload) -> dict:
        updates = payload.model_dump(exclude_none=True)
        cfg = engine.update_risk_config(updates)
        return {"risk_config": cfg}

    @app.post("/api/positions/{ticker}/close")
    async def manual_close(ticker: str) -> dict:
        res = await engine.manual_close_position(ticker.upper())
        if not res:
            raise HTTPException(status_code=404, detail="Open position not found")
        return res

    @app.post("/api/orders/{ticker}/cancel")
    async def cancel_order(ticker: str) -> dict:
        if not await engine.cancel_pending_order(ticker.upper()):
            raise HTTPException(status_code=404, detail="Pending order not found")
        return {"status": "cancelled", "ticker": ticker.upper()}

    @app.get("/api/export/trades.csv")
    async def export_trades_csv() -> Response:
        csv_data = engine.broker.export_trades_csv()
        return Response(
            content=csv_data,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="moex_paper_trades.csv"'},
        )

    @app.get("/api/export/trades.json")
    async def export_trades_json() -> JSONResponse:
        return JSONResponse(
            content=engine.broker.export_trades_json(),
            headers={"Content-Disposition": 'attachment; filename="moex_paper_trades.json"'},
        )

    async def _load_candles(ticker: str, hours: int):
        candles = []
        source = "synthetic"
        if ticker in CRYPTO_INSTRUMENTS:
            candles = await fetch_bybit_candles(
                ticker=ticker,
                interval="1",
                limit=min(1000, max(60, hours * 60)),
            )
            if candles:
                return candles, "bybit_1m"
        elif settings.effective_readonly_token:
            candles = await fetch_tinvest_candles(
                token=settings.effective_readonly_token,
                ticker=ticker,
                hours=max(1, min(hours, 168)),
            )
            if candles:
                return candles, "t_invest_1m"
        if not candles:
            candles = generate_synthetic_candles(ticker=ticker, count=max(60, min(hours * 15, 360)))
        return candles, source

    @app.post("/api/backtest")
    async def run_backtest(payload: BacktestPayload) -> dict:
        candles, source = await _load_candles(payload.ticker, payload.hours)
        bt = Backtester(
            initial_balance=engine.broker.initial_balance,
            commission_rate=engine.broker.commission_rate,
            cash_sweep_enabled=engine.risk.config.cash_sweep_enabled,
            cash_sweep_ticker=engine.risk.config.cash_sweep_ticker,
        )
        res = await asyncio.to_thread(bt.run, candles=candles, strategy_name=payload.strategy, risk_config=engine.risk.config)
        res["source"] = source
        res["ticker"] = payload.ticker
        return res

    @app.post("/api/backtest/compare")
    async def compare_backtest(payload: BacktestComparePayload) -> dict:
        candles, source = await _load_candles(payload.ticker, payload.hours)
        bt = Backtester(
            initial_balance=engine.broker.initial_balance,
            commission_rate=engine.broker.commission_rate,
            cash_sweep_enabled=engine.risk.config.cash_sweep_enabled,
            cash_sweep_ticker=engine.risk.config.cash_sweep_ticker,
        )
        comparison = await asyncio.to_thread(bt.compare_strategies, candles=candles, risk_config=engine.risk.config)
        return {
            "ticker": payload.ticker,
            "source": source,
            "candles_processed": len(candles),
            "comparison": comparison,
        }

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        origin = websocket.headers.get("origin")
        if not _is_allowed_origin(origin):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        try:
            while True:
                await websocket.send_json(engine.get_snapshot())
                await asyncio.sleep(0.5)
        except WebSocketDisconnect:
            pass

    return app
