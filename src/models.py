"""Модели: конвейеры sklearn и классические модели временных рядов.

Модели временных рядов следуют той же схеме walk-forward, что и validation.walk_forward:
параметры оцениваются по данным до начала блока, затем с фиксированными параметрами
строятся прогнозы на один день вперёд для каждого дня блока.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing

from validation import REFIT_EVERY, Winsorizer, blocks


def scaled(estimator, winsorize: bool = True):
    """Конвейер: винзоризация и стандартизация признаков, затем модель."""
    steps = ([Winsorizer()] if winsorize else []) + [StandardScaler(), estimator]
    return make_pipeline(*steps)


def _daily(series: pd.Series) -> pd.Series:
    return series.asfreq("D")


def arima_forecast(returns: pd.Series, order: tuple[int, int, int], start: str, end: str, step: int = REFIT_EVERY) -> pd.Series:
    """Прогноз доходности моделью ARMA(p, q) с константой."""
    returns = _daily(returns)
    predictions = []
    for first, last in blocks(returns.index, start, end, step):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            fitted = ARIMA(returns[returns.index < first], order=order, trend="c").fit()
            applied = fitted.apply(returns[:last], refit=False)
        predictions.append(applied.predict(start=first, end=last))
    return pd.concat(predictions)


def ets_forecast(log_price: pd.Series, trend: bool, start: str, end: str, step: int = REFIT_EVERY) -> pd.Series:
    """Прогноз доходности экспоненциальным сглаживанием лог-цены.

    trend=False — простое сглаживание, trend=True — модель Хольта с затухающим трендом.
    Прогноз доходности равен прогнозу лог-цены минус последняя известная лог-цена.
    """
    log_price = _daily(log_price)
    predictions = []
    for first, last in blocks(log_price.index, start, end, step):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            model = ExponentialSmoothing(log_price[log_price.index < first], trend=trend, damped_trend=trend)
            fitted = model.fit(disp=False)
            applied = fitted.apply(log_price[:last], refit=False)
        predictions.append(applied.predict(start=first, end=last) - log_price.shift(1)[first:last])
    return pd.concat(predictions)


def garch_forecast(returns: pd.Series, log_range: pd.Series, start: str, end: str, step: int = REFIT_EVERY) -> pd.Series:
    """Прогноз логарифма дневного размаха через GARCH(1,1) с распределением Стьюдента.

    GARCH прогнозирует стандартное отклонение доходности, а целевая переменная —
    логарифм размаха. Связь между ними (линейная в логарифмах) оценивается
    на обучающей части каждого блока.
    """
    scaled_returns = returns * 100
    predictions = []
    for first, last in blocks(returns.index, start, end, step):
        train = scaled_returns[scaled_returns.index < first]
        fitted = arch_model(train, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
        # С фиксированными параметрами условная волатильность дня d зависит только от данных до d-1.
        applied = arch_model(scaled_returns[:last], mean="Constant", vol="GARCH", p=1, q=1, dist="t").fix(fitted.params)
        log_sigma_train = np.log(fitted.conditional_volatility).to_numpy().reshape(-1, 1)
        link = LinearRegression().fit(log_sigma_train, log_range[train.index])
        log_sigma_block = np.log(applied.conditional_volatility[first:last])
        predictions.append(pd.Series(link.predict(log_sigma_block.to_numpy().reshape(-1, 1)), index=log_sigma_block.index))
    return pd.concat(predictions)


def ewma_forecast(log_range: pd.Series, alpha: float) -> pd.Series:
    """Экспоненциально взвешенное среднее логарифма размаха по дням до d-1."""
    return log_range.ewm(alpha=alpha, adjust=False).mean().shift(1)
