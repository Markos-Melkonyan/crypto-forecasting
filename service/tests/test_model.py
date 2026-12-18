"""Сервис должен прогнозировать так же, как модель, оценённая в проекте.

Тесты используют реальные данные из data/raw и пропускаются, если данных нет
(например, при сборке в контейнере). Загрузить данные: python src/load_data.py --end 2026-11-09
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DATA = Path(__file__).resolve().parents[2] / "data" / "raw" / "btcusdt_1d.csv"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="нет данных в data/raw")

DAYS = ["2024-03-05", "2025-04-12", "2026-11-09"]
CANDLE_COLUMNS = ["date", "open", "high", "low", "close", "quote_volume", "taker_buy_quote"]


@pytest.mark.parametrize("asset", ["BTC", "ETH"])
def test_features_match_training_data(asset):
    """Признаки по 200 дням истории совпадают с признаками обучающей выборки, посчитанными по всей истории."""
    from features import CANDLE_GROUPS, MIN_HISTORY_DAYS, build_dataset, features_of, forecast_features, load_candles

    data, candles = build_dataset(asset), load_candles(asset)
    columns = features_of(*CANDLE_GROUPS)
    for day in map(pd.Timestamp, DAYS):
        history = candles.loc[: day - pd.Timedelta(days=1)].iloc[-MIN_HISTORY_DAYS:]
        difference = (forecast_features(history, asset) - data.loc[day, columns]).abs() / data[columns].std()
        assert difference.max() < 1e-4, difference.idxmax()


@pytest.mark.parametrize("asset", ["BTC", "ETH"])
def test_service_matches_sklearn_model(asset):
    """Прогноз сервиса по параметрам из JSON совпадает с прогнозом конвейера sklearn, обученного заново."""
    from app.config import get_settings
    from app.schemas import Candle
    from app.services.predictor import Predictor
    from sklearn.linear_model import Ridge

    from export_service_model import ALPHA, TRAIN_WINDOW
    from features import CANDLE_GROUPS, build_dataset, features_of, forecast_features, load_candles
    from models import scaled

    predictor = Predictor(get_settings().model_path)
    trained_to = pd.Timestamp(predictor.meta["assets"][asset]["trained_to"])
    columns = features_of(*CANDLE_GROUPS)

    data = build_dataset(asset).loc[:trained_to]
    train = data.index >= data.index[-1] - pd.Timedelta(days=TRAIN_WINDOW - 1)
    pipeline = scaled(Ridge(alpha=ALPHA)).fit(data.loc[train, columns], data.loc[train, "target_vol"])

    candles = load_candles(asset).loc[:trained_to]
    expected = pipeline.predict(forecast_features(candles, asset).to_frame().T[columns])[0]

    request = candles.iloc[-220:].reset_index()[CANDLE_COLUMNS].to_dict("records")
    forecast = predictor.predict(asset, [Candle(**row) for row in request])
    assert np.isclose(forecast.predicted_log_range, expected, atol=1e-6)
