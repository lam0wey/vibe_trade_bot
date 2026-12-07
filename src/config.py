from dataclasses import dataclass
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class InstrumentSpec:
    ticker: str
    figi: str
    name: str
    lot_size: float
    min_price_step: float
    base_price: float


# Ликвидные акции Мосбиржи (актуальные FIGI / параметры лотности)
DEFAULT_INSTRUMENTS: dict[str, InstrumentSpec] = {
    "SBER": InstrumentSpec(
        ticker="SBER",
        figi="BBG004730N88",
        name="Сбербанк",
        lot_size=10,
        min_price_step=0.01,
        base_price=285.50,
    ),
    "GAZP": InstrumentSpec(
        ticker="GAZP",
        figi="BBG004730RP0",
        name="Газпром",
        lot_size=10,
        min_price_step=0.01,
        base_price=132.40,
    ),
    "LKOH": InstrumentSpec(
        ticker="LKOH",
        figi="BBG004731032",
        name="ЛУКОЙЛ",
        lot_size=1,
        min_price_step=0.5,
        base_price=6980.0,
    ),
    "T": InstrumentSpec(
        ticker="T",
        figi="TCS80A107UL4",
        name="Т-Технологии",
        lot_size=1,
        min_price_step=0.2,
        base_price=2840.0,
    ),
    "YDEX": InstrumentSpec(
        ticker="YDEX",
        figi="TCS00A107T19",
        name="Яндекс",
        lot_size=1,
        min_price_step=0.5,
        base_price=3950.0,
    ),
}

CRYPTO_INSTRUMENTS: dict[str, InstrumentSpec] = {
    "BTCUSDT": InstrumentSpec(
        ticker="BTCUSDT",
        figi="BTCUSDT",
        name="Bitcoin",
        lot_size=0.001,
        min_price_step=0.1,
        base_price=50000.0,
    ),
    "ETHUSDT": InstrumentSpec(
        ticker="ETHUSDT",
        figi="ETHUSDT",
        name="Ethereum",
        lot_size=0.01,
        min_price_step=0.01,
        base_price=2500.0,
    ),
    "SOLUSDT": InstrumentSpec(
        ticker="SOLUSDT",
        figi="SOLUSDT",
        name="Solana",
        lot_size=0.1,
        min_price_step=0.01,
        base_price=150.0,
    ),
    "DOGEUSDT": InstrumentSpec(
        ticker="DOGEUSDT",
        figi="DOGEUSDT",
        name="Dogecoin",
        lot_size=1.0,
        min_price_step=0.0001,
        base_price=0.15,
    ),
    "XRPUSDT": InstrumentSpec(
        ticker="XRPUSDT",
        figi="XRPUSDT",
        name="Ripple",
        lot_size=1.0,
        min_price_step=0.0001,
        base_price=0.6,
    ),
}

BEST_FORTS_US_INSTRUMENTS: dict[str, InstrumentSpec] = {
    "GAZPF": InstrumentSpec(
        ticker="GAZPF",
        figi="FUTGAZPF0000",
        name="Газпром (Вечный фьюч)",
        lot_size=1,
        min_price_step=0.01,
        base_price=95.0,
    ),
    "CNYRUBF": InstrumentSpec(
        ticker="CNYRUBF",
        figi="FUTCNYRUBF00",
        name="Юань/Рубль (Вечный фьюч)",
        lot_size=1,
        min_price_step=0.001,
        base_price=12.0,
    ),
    "IMOEXF": InstrumentSpec(
        ticker="IMOEXF",
        figi="FUTIMOEXF000",
        name="Индекс Мосбиржи (Вечный)",
        lot_size=1,
        min_price_step=0.5,
        base_price=2800.0,
    ),
    "SFZ6": InstrumentSpec(
        ticker="SFZ6",
        figi="FUTSPYF12260",
        name="S&P 500 (SPYF-12.26)",
        lot_size=1,
        min_price_step=0.01,
        base_price=725.0,
    ),
    "NVDAperpA": InstrumentSpec(
        ticker="NVDAperpA",
        figi="NVDAPERP0000",
        name="Neo NVIDIA",
        lot_size=1,
        min_price_step=0.01,
        base_price=140.0,
    ),
    "GOOGLperpA": InstrumentSpec(
        ticker="GOOGLperpA",
        figi="GOOGLPERP000",
        name="Neo Alphabet",
        lot_size=1,
        min_price_step=0.01,
        base_price=180.0,
    ),
    "AAPLperpA": InstrumentSpec(
        ticker="AAPLperpA",
        figi="AAPLPERP0000",
        name="Neo Apple",
        lot_size=1,
        min_price_step=0.01,
        base_price=230.0,
    ),
}

# Оптимальная стратегия и режим для каждого инструмента: (strategy_name, long_only)
RECOMMENDED_RULES: dict[str, tuple[str, bool]] = {
    # Акции РФ -> SuperTrend(14, 1.2) Только LONG
    "SBER": ("supertrend", True),
    "GAZP": ("supertrend", True),
    "LKOH": ("supertrend", True),
    "T": ("supertrend", True),
    "YDEX": ("supertrend", True),
    # Вечные фьючерсы FORTS -> SuperTrend(14, 1.2) LONG+SHORT
    "GAZPF": ("supertrend", False),
    "CNYRUBF": ("supertrend", False),
    "IMOEXF": ("supertrend", False),
    # Индекс США на Мосбирже -> SuperTrend(14, 1.2) Только LONG
    "SFZ6": ("supertrend", True),
    # Вечные Neo-фьючерсы США -> Dual EMA(12/35) Только LONG
    "NVDAperpA": ("dual_ema", True),
    "GOOGLperpA": ("dual_ema", True),
    "AAPLperpA": ("dual_ema", True),
    # Крипта Bybit -> Dual EMA(12/35) LONG+SHORT
    "BTCUSDT": ("dual_ema", False),
    "ETHUSDT": ("dual_ema", False),
    "SOLUSDT": ("dual_ema", False),
    "DOGEUSDT": ("dual_ema", False),
    "XRPUSDT": ("dual_ema", False),
}

CASH_PARK_INSTRUMENTS: dict[str, InstrumentSpec] = {
    "TMON": InstrumentSpec(
        ticker="TMON",
        figi="TCS10A106DL2",
        name="Т-Капитал Денежный рынок",
        lot_size=1.0,
        min_price_step=0.01,
        base_price=140.0,
    ),
    "LQDT": InstrumentSpec(
        ticker="LQDT",
        figi="TCS60A1014L8",
        name="ВИМ – Ликвидность",
        lot_size=1.0,
        min_price_step=0.0001,
        base_price=1.55,
    ),
}

CASH_PARK_INSTRUMENT = CASH_PARK_INSTRUMENTS["TMON"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    feed_mode: str = "mock"  # "mock" | "t_invest"
    trade_mode: str = "paper"  # "paper" | "sandbox" | "live"
    allow_live_trading: bool = False  # Явный предохранитель для TRADE_MODE=live
    tinvest_token: SecretStr = SecretStr("")
    tinvest_readonly_token: SecretStr = SecretStr("")
    tinvest_sandbox_token: SecretStr = SecretStr("")
    tinvest_live_token: SecretStr = SecretStr("")
    tinvest_live_account_id: str = ""
    max_single_order_rub: float = 500_000.0
    account_sync_interval_sec: float = 15.0
    initial_balance: float = 100_000.0
    commission_rate: float = 0.0005  # 0.05% за сделку
    default_strategy: str = "recommended"  # "recommended" | "supertrend" | "dual_ema" | "adaptive" | "auto" | "imbalance" | "impulse_vwap" | "mean_reversion"
    web_port: int = 8000

    # Параметры риск-менеджмента по умолчанию (оптимизированы под 1D SuperTrend)
    max_daily_loss_pct: float = 5.0
    max_position_pct: float = 20.0
    max_spread_pct: float = 0.50
    stop_loss_pct: float = 6.00
    take_profit_pct: float = 25.00
    trailing_activation_pct: float = 0.0
    trailing_distance_pct: float = 0.0
    cooldown_seconds: float = 0.0
    max_hold_seconds: float = 86400.0 * 90
    long_only: bool = True
    park_idle_cash: bool = True
    cash_sweep_ticker: str = "TMON"
    cash_sweep_min_rub: float = 5000.0
    cash_sweep_buffer_rub: float = 100.0
    sweep_buffer_pct: float = 15.0
    sweep_cooldown_sec: float = 600.0

    @staticmethod
    def _unwrap(val: SecretStr | str) -> str:
        return val.get_secret_value() if isinstance(val, SecretStr) else str(val or "")

    @property
    def effective_readonly_token(self) -> str:
        return self._unwrap(self.tinvest_readonly_token) or self._unwrap(self.tinvest_token)

    @property
    def effective_sandbox_token(self) -> str:
        return self._unwrap(self.tinvest_sandbox_token) or self._unwrap(self.tinvest_token)

    @property
    def effective_live_token(self) -> str:
        return self._unwrap(self.tinvest_live_token)


settings = Settings()
