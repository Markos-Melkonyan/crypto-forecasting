"""Модель волатильности: загрузка параметров и прогноз.

Признаки считаются функцией features.forecast_features из src/features.py —
той же, что строит обучающую выборку, поэтому расчёт признаков в сервисе
и при обучении совпадает.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.schemas import Candle
from features import forecast_features


@dataclass(frozen=True)
class AssetModel:
    features: list[str]
    clip_low: np.ndarray
    clip_high: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def predict(self, x: np.ndarray) -> float:
        """Винзоризация, стандартизация и линейная модель — как в конвейере sklearn при обучении."""
        z = (np.clip(x, self.clip_low, self.clip_high) - self.mean) / self.scale
        return float(self.intercept + z @ self.coef)


@dataclass(frozen=True)
class Forecast:
    target_date: pd.Timestamp
    last_candle_date: pd.Timestamp
    last_close: float
    predicted_log_range: float
    expected_range_pct: float


class Predictor:
    def __init__(self, path: Path):
        self.meta = json.loads(path.read_text())
        self.version = f"{self.meta['name']}-{self.meta['version']}"
        self.models = {
            asset: AssetModel(
                features=info["features"],
                clip_low=np.array(info["clip_low"]),
                clip_high=np.array(info["clip_high"]),
                mean=np.array(info["mean"]),
                scale=np.array(info["scale"]),
                coef=np.array(info["coef"]),
                intercept=float(info["intercept"]),
            )
            for asset, info in self.meta["assets"].items()
        }

    def predict(self, asset: str, candles: list[Candle]) -> Forecast:
        frame = pd.DataFrame([candle.model_dump() for candle in candles])
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("date")))
        model = self.models[asset]
        x = forecast_features(frame, asset)[model.features].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("не удалось рассчитать признаки по переданным свечам")
        log_range = model.predict(x)
        # Целевая переменная — ln(ln(high / low)), отсюда high / low − 1 = exp(exp(y)) − 1.
        range_pct = float(np.expm1(np.exp(log_range)) * 100)
        return Forecast(
            target_date=frame.index[-1] + pd.Timedelta(days=1),
            last_candle_date=frame.index[-1],
            last_close=float(frame["close"].iloc[-1]),
            predicted_log_range=log_range,
            expected_range_pct=range_pct,
        )
