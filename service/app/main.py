"""Точка входа сервиса."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from app.database import get_session_factory
from app.routers import auth, forecast, history, info
from app.services import users
from app.services.predictor import Predictor


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.predictor = Predictor(settings.model_path)
    if settings.admin_username and settings.admin_password:
        with get_session_factory()() as db:
            users.ensure_admin(db, settings.admin_username, settings.admin_password.get_secret_value())
    yield


app = FastAPI(
    title="Crypto volatility forecast",
    version="1.0.0",
    description=(
        "Прогноз дневного размаха цены BTC и ETH на один день вперёд.\n\n"
        "**Как пользоваться:** `POST /forward` принимает историю дневных свечей и возвращает прогноз. "
        "История прогнозов — `GET /history`. Удаление истории требует токена администратора: "
        "получите его в `POST /auth/token` или кнопкой **Authorize**."
    ),
    lifespan=lifespan,
)
app.include_router(info.router)
app.include_router(forecast.router)
app.include_router(history.router)
app.include_router(auth.router)
