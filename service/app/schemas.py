"""Схемы запросов и ответов (Pydantic v2)."""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

Asset = Literal["BTC", "ETH"]
MIN_CANDLES = 200
MAX_CANDLES = 2000


# ----------------------------------------------------------------- прогноз
class Candle(BaseModel):
    """Дневная свеча Binance (время UTC)."""

    date: dt.date = Field(description="Дата свечи")
    open: PositiveFloat
    high: PositiveFloat
    low: PositiveFloat
    close: PositiveFloat
    quote_volume: PositiveFloat = Field(description="Объём торгов в USDT")
    taker_buy_quote: float = Field(ge=0, description="Объём покупок тейкеров в USDT")

    @model_validator(mode="after")
    def check_consistency(self) -> Candle:
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("high должен быть не меньше open, close и low")
        if self.low > min(self.open, self.close):
            raise ValueError("low должен быть не больше open и close")
        if self.high == self.low:
            raise ValueError("high и low не могут совпадать: дневной размах должен быть положительным")
        if self.taker_buy_quote > self.quote_volume:
            raise ValueError("taker_buy_quote не может превышать quote_volume")
        return self


class ForecastRequest(BaseModel):
    asset: Asset
    candles: list[Candle] = Field(
        min_length=MIN_CANDLES,
        max_length=MAX_CANDLES,
        description=f"Дневные свечи подряд, от старых к новым, не меньше {MIN_CANDLES}",
    )

    @model_validator(mode="after")
    def check_dates(self) -> ForecastRequest:
        for previous, current in zip(self.candles, self.candles[1:], strict=False):
            if current.date - previous.date != dt.timedelta(days=1):
                raise ValueError(f"свечи должны идти подряд без пропусков: после {previous.date} идёт {current.date}")
        return self


class ForecastResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    asset: Asset
    target_date: dt.date = Field(description="День, на который сделан прогноз")
    last_candle_date: dt.date
    last_close: float
    price_forecast: float = Field(description="Прогноз цены закрытия: наивный, равен последнему закрытию")
    expected_range_pct: float = Field(description="Ожидаемый дневной размах (high / low − 1), %")
    expected_range_usd: float = Field(description="Ожидаемый дневной размах в долларах от последнего закрытия")
    predicted_log_range: float = Field(description="Прогноз модели: ln(ln(high / low))")
    model_version: str
    created_at: dt.datetime


# ----------------------------------------------------------------- история
class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: dt.datetime
    asset: Asset
    target_date: dt.date
    last_candle_date: dt.date
    last_close: float
    expected_range_pct: float
    model_version: str
    latency_ms: float


class HistoryPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[HistoryItem]


class DeleteResult(BaseModel):
    deleted: int


# ----------------------------------------------------------------- авторизация
class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=72)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    role: Literal["user", "admin"]
    created_at: dt.datetime


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Срок действия, секунд")


# ----------------------------------------------------------------- информация
class AssetModelInfo(BaseModel):
    asset: Asset
    trained_from: dt.date
    trained_to: dt.date
    n_features: int
    test_period: str
    test_days: int
    rmae_vs_naive: float = Field(description="MAE модели / MAE наивного прогноза на итоговом периоде")
    rmae_vs_har: float = Field(description="MAE модели / MAE модели HAR на итоговом периоде")


class ModelInfo(BaseModel):
    name: str
    version: str
    created_at: dt.datetime
    target: str
    algorithm: str
    train_window_days: int
    min_history_days: int
    assets: list[AssetModelInfo]


class ServiceInfo(BaseModel):
    name: str
    description: str
    project: str
    model: ModelInfo


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    model_loaded: bool
