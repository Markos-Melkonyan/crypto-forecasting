"""Запуск набора экспериментов по схеме walk-forward с параллельным выполнением."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd
from joblib import Parallel, delayed

from validation import DEV_END, DEV_START, TEST_END, TEST_START, walk_forward


@dataclass(frozen=True)
class Spec:
    """Описание одного эксперимента.

    model       — функция без аргументов, создающая необученную модель;
    features    — имена признаков;
    window      — скользящее окно обучения в днях (None — расширяющееся);
    clip_target — обрезка целевой переменной при обучении по квантилям;
    pooled      — обучать одну модель на BTC и ETH вместе (с индикатором актива).
    """

    name: str
    model: Callable[[], object]
    features: tuple[str, ...]
    window: int | None = None
    clip_target: float | None = None
    pooled: bool = False


def _run_single(spec: Spec, data: pd.DataFrame, target: str, start: str, end: str, proba: bool) -> pd.Series:
    return walk_forward(spec.model, data[list(spec.features)], data[target], start, end,
                        window=spec.window, proba=proba, clip_target=spec.clip_target)


def _run_pooled(spec: Spec, datasets: dict[str, pd.DataFrame], target: str, start: str, end: str, proba: bool) -> dict[str, pd.Series]:
    frame = pd.concat(datasets, names=["asset", "date"]).swaplevel().sort_index()
    X = frame[list(spec.features)].copy()
    X["is_eth"] = (frame.index.get_level_values("asset") == "ETH").astype(float)
    prediction = walk_forward(spec.model, X, frame[target], start, end,
                              window=spec.window, proba=proba, clip_target=spec.clip_target)
    return {asset: prediction.xs(asset, level="asset") for asset in datasets}


def run(specs: list[Spec], datasets: dict[str, pd.DataFrame], target: str,
        start: str = DEV_START, end: str = TEST_END, proba: bool = False, n_jobs: int = -1) -> dict[str, pd.DataFrame]:
    """Выполняет эксперименты и возвращает прогнозы: актив -> таблица (столбец на эксперимент)."""
    jobs, keys = [], []
    for spec in specs:
        if spec.pooled:
            jobs.append(delayed(_run_pooled)(spec, datasets, target, start, end, proba))
            keys.append((spec.name, None))
        else:
            for asset, data in datasets.items():
                jobs.append(delayed(_run_single)(spec, data, target, start, end, proba))
                keys.append((spec.name, asset))
    results = Parallel(n_jobs=n_jobs)(jobs)

    predictions = {asset: {} for asset in datasets}
    for (name, asset), result in zip(keys, results):
        if asset is None:
            for pooled_asset, series in result.items():
                predictions[pooled_asset][name] = series
        else:
            predictions[asset][name] = result
    return {asset: pd.DataFrame(columns) for asset, columns in predictions.items()}


def split(frame: pd.DataFrame | pd.Series) -> tuple[pd.DataFrame | pd.Series, pd.DataFrame | pd.Series]:
    """Делит прогнозы на период подбора (dev) и итоговый период (test)."""
    return frame.loc[DEV_START:DEV_END], frame.loc[TEST_START:TEST_END]
