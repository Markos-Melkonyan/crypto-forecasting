"""Описание сервиса, проверка готовности и информация о модели."""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import text

from app.dependencies import DbSession, PredictorDep
from app.schemas import AssetModelInfo, Health, ModelInfo, ServiceInfo
from app.services.predictor import Predictor

router = APIRouter(tags=["Сервис"])


def model_info(predictor: Predictor) -> ModelInfo:
    meta = predictor.meta
    return ModelInfo(
        name=meta["name"],
        version=predictor.version,
        created_at=meta["created_at"],
        target=meta["target"],
        algorithm=meta["algorithm"],
        train_window_days=meta["train_window_days"],
        min_history_days=meta["min_history_days"],
        assets=[
            AssetModelInfo(
                asset=asset,
                trained_from=info["trained_from"],
                trained_to=info["trained_to"],
                n_features=len(info["features"]),
                test_period=info["metrics"]["period"],
                test_days=info["metrics"]["days"],
                rmae_vs_naive=info["metrics"]["rmae_vs_naive"],
                rmae_vs_har=info["metrics"]["rmae_vs_har"],
            )
            for asset, info in meta["assets"].items()
        ],
    )


@router.get("/info", response_model=ServiceInfo, summary="Назначение сервиса и используемая модель")
def info(predictor: PredictorDep) -> ServiceInfo:
    return ServiceInfo(
        name="Crypto volatility forecast",
        description=(
            "Прогноз на один день вперёд для BTC/USDT и ETH/USDT по истории дневных свечей. "
            "Модель прогнозирует дневной размах цены (high / low − 1): по результатам проекта он "
            "предсказуем значимо лучше наивного прогноза. Прогноз цены закрытия наивный (равен последнему "
            "закрытию): ни одна из проверенных моделей не превзошла его на итоговом периоде."
        ),
        project="Годовой проект ВШЭ «Прогнозирование котировок криптовалют»",
        model=model_info(predictor),
    )


@router.get("/health", response_model=Health, summary="Проверка готовности")
def health(db: DbSession, predictor: PredictorDep) -> Health:
    try:
        db.execute(text("SELECT 1"))
        database = True
    except Exception:
        database = False
    model_loaded = bool(predictor.models)
    return Health(status="ok" if database and model_loaded else "degraded", database=database, model_loaded=model_loaded)


@router.get("/models", response_model=ModelInfo, summary="Версия модели, период обучения и качество")
def models(predictor: PredictorDep) -> ModelInfo:
    return model_info(predictor)
