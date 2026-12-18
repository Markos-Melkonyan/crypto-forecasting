"""Walk-forward проверка: модель переобучается по расписанию и прогнозирует только будущее.

Схема для блока дат [b, b + step):
  1. модель обучается на всех строках с датой < b (расширяющееся окно)
     или на последних `window` днях перед b (скользящее окно);
  2. с этими параметрами строятся прогнозы на каждый день блока.
     Признаки дня d внутри блока уже содержат фактические данные до d-1,
     то есть прогноз всегда делается на один день вперёд.
Все преобразования (винзоризация, масштабирование) входят в модель
и поэтому оцениваются только по обучающей части.
"""

from __future__ import annotations

from typing import Callable, Iterator

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Разбиение по времени, единое для всех экспериментов.
DEV_START, DEV_END = "2021-01-01", "2023-12-31"   # подбор моделей, признаков и гиперпараметров
TEST_START, TEST_END = "2024-01-01", "2026-11-09"  # итоговая оценка, используется один раз
REFIT_EVERY = 30


class Winsorizer(BaseEstimator, TransformerMixin):
    """Обрезает значения признаков по квантилям обучающей выборки."""

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        self.low_ = np.quantile(values, self.lower, axis=0)
        self.high_ = np.quantile(values, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def blocks(dates: pd.DatetimeIndex, start: str, end: str, step: int = REFIT_EVERY) -> Iterator[tuple[pd.Timestamp, pd.Timestamp]]:
    """Границы блоков прогнозирования: (первый день блока, последний день блока)."""
    days = pd.DatetimeIndex(sorted(set(dates[(dates >= start) & (dates <= end)])))
    for i in range(0, len(days), step):
        chunk = days[i:i + step]
        yield chunk[0], chunk[-1]


def walk_forward(
    make_model: Callable[[], object],
    X: pd.DataFrame,
    y: pd.Series,
    start: str,
    end: str,
    step: int = REFIT_EVERY,
    window: int | None = None,
    proba: bool = False,
    clip_target: float | None = None,
) -> pd.Series:
    """Прогнозы модели на период [start, end] по схеме walk-forward.

    make_model   — функция без аргументов, возвращающая необученную модель sklearn;
    window       — длина скользящего окна в днях (None — расширяющееся окно);
    proba        — вернуть вероятность класса 1 вместо метки;
    clip_target  — обрезать целевую переменную при обучении по квантилям
                   (clip_target, 1 - clip_target) обучающей части.
    Индекс X — даты либо MultiIndex (дата, актив) для объединённой выборки активов.
    """
    dates = X.index.get_level_values(0)
    predictions = []
    for first, last in blocks(dates, start, end, step):
        train = dates < first
        if window is not None:
            train &= dates >= first - pd.Timedelta(days=window)
        test = (dates >= first) & (dates <= last)
        y_train = y[train]
        if clip_target is not None:
            y_train = y_train.clip(y_train.quantile(clip_target), y_train.quantile(1 - clip_target))
        model = make_model()
        model.fit(X[train], y_train)
        values = model.predict_proba(X[test])[:, 1] if proba else model.predict(X[test])
        predictions.append(pd.Series(values, index=X.index[test]))
    return pd.concat(predictions)
