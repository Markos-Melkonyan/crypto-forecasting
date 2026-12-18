"""Метрики качества и проверка значимости различий между прогнозами."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


def mae(y: pd.Series, pred: pd.Series) -> float:
    return float((y - pred).abs().mean())


def rmse(y: pd.Series, pred: pd.Series) -> float:
    return float(np.sqrt(((y - pred) ** 2).mean()))


def relative_mae(y: pd.Series, pred: pd.Series, baseline: pd.Series) -> float:
    """Ключевая метрика: MAE модели, делённая на MAE опорного прогноза на тех же днях.

    Значение меньше 1 означает, что модель точнее опорного прогноза.
    """
    return mae(y, pred) / mae(y, baseline)


def r2_oos(y: pd.Series, pred: pd.Series, baseline: pd.Series) -> float:
    """Вневыборочный R²: доля квадратичной ошибки опорного прогноза, устранённая моделью."""
    return float(1 - ((y - pred) ** 2).sum() / ((y - baseline) ** 2).sum())


def diebold_mariano(y: pd.Series, pred: pd.Series, baseline: pd.Series) -> tuple[float, float]:
    """Тест Диболда—Мариано для абсолютных ошибок.

    H0: средние абсолютные ошибки модели и опорного прогноза равны.
    Отрицательная статистика — модель точнее. Дисперсия оценивается
    по Ньюи—Уэсту, поэтому автокорреляция ошибок учитывается.
    """
    diff = ((y - pred).abs() - (y - baseline).abs()).to_numpy()
    n = len(diff)
    if np.allclose(diff, 0):
        return 0.0, 1.0
    lags = int(np.floor(n ** (1 / 3)))
    centered = diff - diff.mean()
    variance = centered @ centered / n
    for k in range(1, lags + 1):
        variance += 2 * (1 - k / (lags + 1)) * (centered[k:] @ centered[:-k]) / n
    statistic = diff.mean() / np.sqrt(variance / n)
    return float(statistic), float(2 * stats.norm.sf(abs(statistic)))


def auc_with_interval(y: pd.Series, score: pd.Series, n_boot: int = 1000, block: int = 10, seed: int = 0) -> tuple[float, float, float]:
    """ROC-AUC и 95% доверительный интервал (блочный бутстрап по времени)."""
    y_values, score_values = y.to_numpy(), score.to_numpy()
    n = len(y_values)
    rng = np.random.default_rng(seed)
    starts_count = int(np.ceil(n / block))
    samples = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=starts_count)
        index = (starts[:, None] + np.arange(block)).ravel()[:n]
        if 0 < y_values[index].sum() < n:
            samples.append(roc_auc_score(y_values[index], score_values[index]))
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(roc_auc_score(y_values, score_values)), float(low), float(high)


def regression_table(y: pd.Series, predictions: dict[str, pd.Series], baseline: str) -> pd.DataFrame:
    """Сводная таблица регрессионных метрик относительно опорного прогноза."""
    base = predictions[baseline]
    rows = {}
    for name, pred in predictions.items():
        statistic, p_value = diebold_mariano(y, pred, base)
        rows[name] = {
            "MAE": mae(y, pred),
            "rMAE": relative_mae(y, pred, base),
            "RMSE": rmse(y, pred),
            "R2_oos": r2_oos(y, pred, base),
            "DM": statistic,
            "p": p_value,
        }
    return pd.DataFrame(rows).T
