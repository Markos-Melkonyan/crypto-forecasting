"""Общие настройки тестов: временная база SQLite, миграции Alembic и клиент FastAPI."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

SERVICE_DIR = Path(__file__).resolve().parents[1]
ADMIN = ("admin", "admin-password-123")


@pytest.fixture(scope="session", autouse=True)
def environment(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    database = tmp_path_factory.mktemp("db") / "test.db"
    os.environ.update({
        "DATABASE_URL": f"sqlite:///{database}",
        "JWT_SECRET": "test-secret-that-is-at-least-32-characters-long",
        "ADMIN_USERNAME": ADMIN[0],
        "ADMIN_PASSWORD": ADMIN[1],
    })
    from alembic import command
    from alembic.config import Config

    command.upgrade(Config(str(SERVICE_DIR / "alembic.ini")), "head")
    yield


@pytest.fixture(scope="session")
def client(environment: None):
    from app.main import app
    from fastapi.testclient import TestClient

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def admin_token(client) -> str:
    response = client.post("/auth/token", data={"username": ADMIN[0], "password": ADMIN[1]})
    assert response.status_code == 200
    return response.json()["access_token"]


def make_candles(days: int = 220, start: date = date(2026, 1, 1), seed: int = 0, price: float = 50_000.0) -> list[dict]:
    """Синтетические дневные свечи: случайное блуждание с реалистичным размахом."""
    rng = np.random.default_rng(seed)
    candles = []
    for i in range(days):
        open_ = price
        close = open_ * float(np.exp(rng.normal(0, 0.03)))
        high = max(open_, close) * (1 + abs(float(rng.normal(0, 0.01))) + 0.001)
        low = min(open_, close) * (1 - abs(float(rng.normal(0, 0.01))) - 0.001)
        volume = float(rng.uniform(1e9, 3e9))
        candles.append({
            "date": (start + timedelta(days=i)).isoformat(),
            "open": open_, "high": high, "low": low, "close": close,
            "quote_volume": volume, "taker_buy_quote": volume * float(rng.uniform(0.45, 0.55)),
        })
        price = close
    return candles
