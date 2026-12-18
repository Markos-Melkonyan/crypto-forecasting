"""Прогноз: POST /forward."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, status

from app.dependencies import DbSession, PredictorDep
from app.schemas import ForecastRequest, ForecastResponse
from app.services import history

router = APIRouter(tags=["Прогноз"])


@router.post(
    "/forward",
    response_model=ForecastResponse,
    summary="Прогноз на следующий день",
    description=(
        "Принимает не меньше 200 дневных свечей подряд и возвращает прогноз на день после последней свечи: "
        "ожидаемый дневной размах цены и наивный прогноз цены закрытия. Прогноз сохраняется в историю. "
        "200 дней нужны, чтобы индикаторы RSI и MACD совпадали со значениями, на которых обучалась модель."
    ),
)
def forward(payload: ForecastRequest, db: DbSession, predictor: PredictorDep) -> ForecastResponse:
    started = time.perf_counter()
    try:
        forecast = predictor.predict(payload.asset, payload.candles)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from None
    latency_ms = (time.perf_counter() - started) * 1000
    record = history.save(db, payload.asset, forecast, predictor.version, latency_ms, user_id=None)
    return ForecastResponse(
        id=record.id,
        asset=payload.asset,
        target_date=record.target_date,
        last_candle_date=record.last_candle_date,
        last_close=record.last_close,
        price_forecast=record.last_close,
        expected_range_pct=record.expected_range_pct,
        expected_range_usd=round(record.last_close * record.expected_range_pct / 100, 2),
        predicted_log_range=record.predicted_log_range,
        model_version=record.model_version,
        created_at=record.created_at,
    )
