"""Работа с историей прогнозов в базе данных."""

from __future__ import annotations

from datetime import date

from sqlalchemy import Select, delete, func, select
from sqlalchemy.orm import Session

from app.database import Prediction
from app.services.predictor import Forecast


def save(db: Session, asset: str, forecast: Forecast, model_version: str, latency_ms: float, user_id: int | None) -> Prediction:
    record = Prediction(
        asset=asset,
        target_date=forecast.target_date.date(),
        last_candle_date=forecast.last_candle_date.date(),
        last_close=forecast.last_close,
        predicted_log_range=forecast.predicted_log_range,
        expected_range_pct=forecast.expected_range_pct,
        model_version=model_version,
        latency_ms=latency_ms,
        user_id=user_id,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def _filtered(query: Select, asset: str | None, date_from: date | None, date_to: date | None) -> Select:
    if asset is not None:
        query = query.where(Prediction.asset == asset)
    if date_from is not None:
        query = query.where(Prediction.target_date >= date_from)
    if date_to is not None:
        query = query.where(Prediction.target_date <= date_to)
    return query


def list_page(db: Session, asset: str | None, date_from: date | None, date_to: date | None,
              limit: int, offset: int) -> tuple[int, list[Prediction]]:
    """Страница истории, новые прогнозы первыми, и общее число записей по фильтру."""
    total = db.scalar(_filtered(select(func.count()).select_from(Prediction), asset, date_from, date_to)) or 0
    query = _filtered(select(Prediction), asset, date_from, date_to)
    items = db.scalars(query.order_by(Prediction.id.desc()).limit(limit).offset(offset)).all()
    return total, list(items)


def get(db: Session, prediction_id: int) -> Prediction | None:
    return db.get(Prediction, prediction_id)


def delete_all(db: Session, asset: str | None) -> int:
    query = delete(Prediction)
    if asset is not None:
        query = query.where(Prediction.asset == asset)
    result = db.execute(query)
    db.commit()
    return int(result.rowcount or 0)  # type: ignore[attr-defined]
