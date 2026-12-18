"""Обучение и экспорт модели волатильности для сервиса.

Модель — Ridge на признаках из свечей самого актива (features.CANDLE_GROUPS):
это лучшая простая модель волатильности из ML.ipynb, из которой убраны признаки,
требующие внешних данных (другой актив, S&P 500, DXY, Fear & Greed). В ноутбуке
эти группы качество не улучшали.

Скрипт:
  1. оценивает модель по схеме walk-forward на итоговом периоде (как в ML.ipynb);
  2. обучает финальную модель на последних TRAIN_WINDOW днях;
  3. сохраняет параметры в service/model/vol_model.json.

Модель линейная, поэтому сохраняется не pickle-файлом, а явными параметрами:
границы винзоризации, параметры стандартизации, коэффициенты и свободный член.
Сервису для прогноза достаточно numpy, а файл можно прочитать глазами.

Запуск из корня репозитория: python src/export_service_model.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from features import CANDLE_GROUPS, MIN_HISTORY_DAYS, build_dataset, features_of
from metrics import diebold_mariano, relative_mae
from models import scaled
from validation import TEST_END, TEST_START, walk_forward

OUTPUT = Path(__file__).resolve().parents[1] / "service" / "model" / "vol_model.json"
ALPHA = 10.0
TRAIN_WINDOW = 1095  # три года: лучшее окно для Ridge на периоде подбора в ML.ipynb
MODEL_NAME = "ridge-candles"


def _round(values) -> list[float]:
    return [float(f"{value:.10g}") for value in values]


def export_asset(asset: str) -> dict:
    data = build_dataset(asset)
    features = features_of(*CANDLE_GROUPS)
    X, y = data[features], data["target_vol"]

    def make_model():
        return scaled(Ridge(alpha=ALPHA))

    prediction = walk_forward(make_model, X, y, TEST_START, TEST_END, window=TRAIN_WINDOW)
    har = walk_forward(LinearRegression, data[features_of("har")], y, TEST_START, TEST_END)
    actual = y.loc[prediction.index]
    naive = data.loc[prediction.index, "lr_1"]

    train = data.index >= data.index[-1] - pd.Timedelta(days=TRAIN_WINDOW - 1)
    model = make_model().fit(X[train], y[train])
    winsorizer, scaler, ridge = model[0], model[1], model[-1]

    return {
        "asset": asset,
        "trained_from": str(data.index[train][0].date()),
        "trained_to": str(data.index[-1].date()),
        "features": features,
        "clip_low": _round(winsorizer.low_),
        "clip_high": _round(winsorizer.high_),
        "mean": _round(scaler.mean_),
        "scale": _round(scaler.scale_),
        "coef": _round(ridge.coef_),
        "intercept": float(ridge.intercept_),
        "metrics": {
            "period": f"{TEST_START} — {prediction.index[-1].date()}",
            "days": int(len(prediction)),
            "rmae_vs_naive": round(relative_mae(actual, prediction, naive), 4),
            "rmae_vs_har": round(relative_mae(actual, prediction, har), 4),
            "dm_p_value_vs_har": round(diebold_mariano(actual, prediction, har)[1], 6),
        },
    }


def main() -> None:
    assets = {asset: export_asset(asset) for asset in ("BTC", "ETH")}
    payload = {
        "name": MODEL_NAME,
        "version": datetime.now(timezone.utc).strftime("%Y%m%d"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": "ln(ln(high / low)) следующего дня: логарифм дневного размаха",
        "algorithm": f"Ridge(alpha={ALPHA}) с винзоризацией и стандартизацией признаков",
        "train_window_days": TRAIN_WINDOW,
        "min_history_days": MIN_HISTORY_DAYS,
        "assets": assets,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    for asset, info in assets.items():
        print(asset, info["metrics"])
    print("->", OUTPUT)


if __name__ == "__main__":
    main()
