"""Признаки и целевые переменные для прогноза на один день вперёд.

Строка с датой d описывает прогноз на день d. Целевые переменные относятся
к дню d, а все признаки рассчитаны по данным, известным к закрытию дня d-1
(00:00 UTC дня d). Исключение — календарные признаки: день недели дня d
известен заранее. Благодаря такой индексации заглядывание в будущее
невозможно по построению: модель, обученная на строках с датой < d,
использует только то, что было известно до начала дня d.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
ASSET_FILES = {"BTC": "btcusdt_1d", "ETH": "ethusdt_1d"}
# Период нулевой комиссии Binance на BTC-пары: объём BTC в эти дни завышен (см. EDA).
ZERO_FEE_PERIOD = ("2022-07-08", "2023-03-21")
# Fear & Greed публикуется с 1 февраля 2018 года; 7 дней нужны для его недельного изменения
# и ещё один день уходит на сдвиг признаков.
SAMPLE_START = "2018-02-09"

TARGETS = ["target_ret", "target_up", "target_vol"]

FEATURE_GROUPS = {
    "lags": [f"ret_lag{k}" for k in range(1, 8)],
    "momentum": ["ret_7", "ret_30", "rsi_14", "macd_hist", "dist_sma20", "dist_sma50"],
    "har": ["lr_1", "lr_7", "lr_30"],
    "vol_extra": ["lr_2", "lr_3", "log_vol_7", "log_vol_30", "abs_ret_1", "neg_ret_1"],
    "volume": ["volume_z30", "taker_buy_share", "zero_fee"],
    "cross": ["other_ret_1", "other_lr_1", "other_lr_7"],
    "macro": ["sp500_ret", "dxy_ret", "sp500_absret_5"],
    "sentiment": ["fng", "fng_chg_1", "fng_chg_7"],
    "calendar": ["is_weekend"] + [f"dow_{k}" for k in range(1, 7)],
}
ALL_FEATURES = [name for group in FEATURE_GROUPS.values() for name in group]
# Признаки, которые считаются только по свечам самого актива и по дате.
# Их использует модель сервиса: для прогноза ей достаточно истории свечей.
CANDLE_GROUPS = ("lags", "momentum", "har", "vol_extra", "volume", "calendar")
# Минимальная длина истории свечей для прогноза. Самое длинное скользящее окно — 50 дней,
# но RSI и MACD считаются экспоненциальным сглаживанием и зависят от начальной точки:
# при 60 днях истории RSI отличается от значения на полной истории на 0.3 стандартного
# отклонения, при 200 днях — не более чем на 1e-5. Проверка — в tests сервиса.
MIN_HISTORY_DAYS = 200


def features_of(*groups: str) -> list[str]:
    """Возвращает список признаков из перечисленных групп."""
    return [name for group in groups for name in FEATURE_GROUPS[group]]


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / f"{name}.csv", parse_dates=["date"]).set_index("date")


def load_candles(asset: str) -> pd.DataFrame:
    """Дневные свечи актива."""
    return _read(ASSET_FILES[asset])


def load_external(calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Внешние ряды на календаре крипторынка.

    Пропуски S&P 500 и DXY — нерабочие дни бирж, они заполняются последним
    известным значением. Fear & Greed заполняется не более чем на 3 дня.
    Обоснование — в разделе 2 ноутбука EDA.
    """
    external = pd.DataFrame(index=calendar)
    external["sp500"] = _read("sp500")["sp500_close"].reindex(calendar).ffill()
    external["dxy"] = _read("dxy")["dxy_close"].dropna().reindex(calendar).ffill()
    external["fng"] = _read("fear_greed")["fng_value"].reindex(calendar).ffill(limit=3)
    return external


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def candle_features(candles: pd.DataFrame) -> pd.DataFrame:
    """Признаки по свечам самого актива, известные к закрытию дня t (индекс — день t).

    Нужны столбцы open, high, low, close, quote_volume, taker_buy_quote.
    """
    close = candles["close"]
    log_close = np.log(close)
    ret = log_close.diff()
    log_range = np.log(np.log(candles["high"] / candles["low"]))
    log_volume = np.log(candles["quote_volume"])
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()

    data = pd.DataFrame(index=candles.index)
    for k in range(1, 8):
        data[f"ret_lag{k}"] = ret.shift(k - 1)
    data["ret_7"] = log_close.diff(7)
    data["ret_30"] = log_close.diff(30)
    data["rsi_14"] = _rsi(close)
    data["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close
    data["dist_sma20"] = close / close.rolling(20).mean() - 1
    data["dist_sma50"] = close / close.rolling(50).mean() - 1

    data["lr_1"] = log_range
    data["lr_7"] = log_range.rolling(7).mean()
    data["lr_30"] = log_range.rolling(30).mean()
    data["lr_2"] = log_range.shift(1)
    data["lr_3"] = log_range.shift(2)
    data["log_vol_7"] = np.log(ret.rolling(7).std())
    data["log_vol_30"] = np.log(ret.rolling(30).std())
    data["abs_ret_1"] = ret.abs()
    data["neg_ret_1"] = ret.clip(upper=0)

    data["volume_z30"] = (log_volume - log_volume.rolling(30).mean()) / log_volume.rolling(30).std()
    data["taker_buy_share"] = candles["taker_buy_quote"] / candles["quote_volume"]
    return data


def date_features(dates: pd.DatetimeIndex, asset: str) -> pd.DataFrame:
    """Признаки, известные заранее по дате прогноза: календарь и период нулевой комиссии."""
    data = pd.DataFrame(index=dates)
    zero_fee = (dates >= ZERO_FEE_PERIOD[0]) & (dates <= ZERO_FEE_PERIOD[1])
    data["zero_fee"] = float(asset == "BTC") * zero_fee
    data["is_weekend"] = (dates.day_of_week >= 5).astype(float)
    for k in range(1, 7):
        data[f"dow_{k}"] = (dates.day_of_week == k).astype(float)
    return data


def forecast_features(candles: pd.DataFrame, asset: str) -> pd.Series:
    """Признаки для прогноза на день, следующий за последней свечой.

    candles — дневные свечи актива без пропусков дат, от старых к новым,
    не короче MIN_HISTORY_DAYS. Возвращает признаки групп CANDLE_GROUPS
    в том же виде, в каком они попадают в обучающую выборку build_dataset.
    """
    target_date = candles.index[-1] + pd.Timedelta(days=1)
    row = candle_features(candles).iloc[-1]
    calendar = date_features(pd.DatetimeIndex([target_date]), asset).iloc[0]
    features = pd.concat([row, calendar])
    features.name = target_date
    return features[features_of(*CANDLE_GROUPS)]


def _known_at_close(candles: pd.DataFrame, other: pd.DataFrame, external: pd.DataFrame) -> pd.DataFrame:
    """Все признаки, известные к закрытию дня t (индекс — день t)."""
    other_ret = np.log(other["close"]).diff()
    other_log_range = np.log(np.log(other["high"] / other["low"]))
    sp500_ret = np.log(external["sp500"]).diff()

    data = candle_features(candles)
    data["other_ret_1"] = other_ret
    data["other_lr_1"] = other_log_range
    data["other_lr_7"] = other_log_range.rolling(7).mean()

    data["sp500_ret"] = sp500_ret
    data["dxy_ret"] = np.log(external["dxy"]).diff()
    data["sp500_absret_5"] = sp500_ret.abs().rolling(5).mean()

    data["fng"] = external["fng"]
    data["fng_chg_1"] = external["fng"].diff()
    data["fng_chg_7"] = external["fng"].diff(7)
    return data


def build_dataset(asset: str, start: str = SAMPLE_START) -> pd.DataFrame:
    """Собирает таблицу «признаки + целевые переменные» для актива.

    Целевые переменные дня d:
      target_ret — лог-доходность close(d) / close(d-1);
      target_up  — 1, если доходность положительна;
      target_vol — ln(ln(high / low)), логарифм дневного размаха ln(high / low): оценка волатильности дня.
    """
    other_asset = "ETH" if asset == "BTC" else "BTC"
    candles, other = load_candles(asset), load_candles(other_asset)
    external = load_external(candles.index)

    data = _known_at_close(candles, other, external).shift(1)
    data = data.join(date_features(data.index, asset))

    ret = np.log(candles["close"]).diff()
    data["target_ret"] = ret
    data["target_up"] = (ret > 0).astype(float)
    data["target_vol"] = np.log(np.log(candles["high"] / candles["low"]))
    # Вспомогательные столбцы для моделей временных рядов и бэктеста.
    data["close"] = candles["close"]
    data["prev_close"] = candles["close"].shift(1)

    data = data.loc[start:, ALL_FEATURES + TARGETS + ["close", "prev_close"]]
    if data.isna().any().any():
        raise ValueError(f"В наборе данных {asset} остались пропуски")
    return data
