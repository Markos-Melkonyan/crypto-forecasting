"""Тесты API: описание сервиса, прогноз, валидация, история, авторизация."""

from __future__ import annotations

import pytest

from tests.conftest import make_candles


# ----------------------------------------------------------------- сервис
def test_info(client):
    response = client.get("/info")
    assert response.status_code == 200
    body = response.json()
    assert body["model"]["name"] == "ridge-candles"
    assert {item["asset"] for item in body["model"]["assets"]} == {"BTC", "ETH"}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": True, "model_loaded": True}


def test_models(client):
    response = client.get("/models")
    assert response.status_code == 200
    assert all(item["rmae_vs_naive"] < 1 for item in response.json()["assets"])


# ----------------------------------------------------------------- прогноз
def test_forward_returns_forecast_and_saves_it(client):
    candles = make_candles()
    response = client.post("/forward", json={"asset": "BTC", "candles": candles})
    assert response.status_code == 200
    body = response.json()
    assert body["target_date"] == "2026-08-09"  # день после последней из 220 свечей
    assert body["price_forecast"] == pytest.approx(candles[-1]["close"])
    assert 0 < body["expected_range_pct"] < 50
    assert body["expected_range_usd"] == pytest.approx(body["last_close"] * body["expected_range_pct"] / 100, rel=1e-3)

    saved = client.get(f"/history/{body['id']}")
    assert saved.status_code == 200
    assert saved.json()["expected_range_pct"] == pytest.approx(body["expected_range_pct"], rel=1e-6)


def test_forward_reacts_to_volatility(client):
    """Чем шире свечи в истории, тем шире прогноз размаха."""
    calm = make_candles(seed=1)
    wild = [dict(c, high=c["high"] * 1.05, low=c["low"] * 0.95) for c in calm]
    calm_range = client.post("/forward", json={"asset": "ETH", "candles": calm}).json()["expected_range_pct"]
    wild_range = client.post("/forward", json={"asset": "ETH", "candles": wild}).json()["expected_range_pct"]
    assert wild_range > calm_range


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"asset": "BTC", "candles": make_candles(days=50)}, id="мало свечей"),
        pytest.param({"asset": "DOGE", "candles": make_candles()}, id="неизвестный актив"),
        pytest.param({"asset": "BTC", "candles": make_candles()[:100] + make_candles()[101:]}, id="пропуск даты"),
        pytest.param({"asset": "BTC", "candles": [dict(c, high=c["low"] * 0.9) for c in make_candles()]}, id="high меньше low"),
        pytest.param({"asset": "BTC", "candles": [dict(c, close=-1) for c in make_candles()]}, id="отрицательная цена"),
        pytest.param({"asset": "BTC"}, id="нет свечей"),
    ],
)
def test_forward_validation_422(client, payload):
    assert client.post("/forward", json=payload).status_code == 422


# ----------------------------------------------------------------- история
def test_history_filters_and_pagination(client, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    assert client.delete("/history", headers=headers).status_code == 200
    for seed in range(3):
        client.post("/forward", json={"asset": "BTC", "candles": make_candles(seed=seed)})
    client.post("/forward", json={"asset": "ETH", "candles": make_candles(seed=9)})

    page = client.get("/history", params={"limit": 2}).json()
    assert page["total"] == 4 and len(page["items"]) == 2
    assert client.get("/history", params={"limit": 2, "offset": 2}).json()["items"][0]["id"] < page["items"][-1]["id"]
    assert client.get("/history", params={"asset": "ETH"}).json()["total"] == 1
    assert client.get("/history", params={"date_from": "2030-01-01"}).json()["total"] == 0
    assert client.get("/history", params={"limit": 0}).status_code == 422
    assert client.get("/history", params={"date_from": "2026-12-01", "date_to": "2026-01-01"}).status_code == 400


def test_history_item_not_found(client):
    assert client.get("/history/999999").status_code == 404


# ----------------------------------------------------------------- авторизация
def test_delete_history_requires_token(client):
    assert client.delete("/history").status_code == 401
    assert client.delete("/history", headers={"Authorization": "Bearer not-a-token"}).status_code == 401


def test_delete_history_forbidden_for_regular_user(client):
    assert client.post("/auth/register", json={"username": "alice", "password": "alice-password"}).status_code == 201
    assert client.post("/auth/register", json={"username": "alice", "password": "alice-password"}).status_code == 400
    token = client.post("/auth/token", data={"username": "alice", "password": "alice-password"}).json()["access_token"]
    assert client.delete("/history", headers={"Authorization": f"Bearer {token}"}).status_code == 403


def test_delete_history_by_admin(client, admin_token):
    client.post("/forward", json={"asset": "BTC", "candles": make_candles(seed=5)})
    client.post("/forward", json={"asset": "ETH", "candles": make_candles(seed=6)})
    headers = {"Authorization": f"Bearer {admin_token}"}
    deleted_eth = client.delete("/history", params={"asset": "ETH"}, headers=headers).json()["deleted"]
    assert deleted_eth >= 1
    assert client.get("/history", params={"asset": "ETH"}).json()["total"] == 0
    assert client.get("/history", params={"asset": "BTC"}).json()["total"] >= 1


def test_wrong_password(client):
    assert client.post("/auth/token", data={"username": "admin", "password": "wrong"}).status_code == 401


def test_me(client, admin_token):
    response = client.get("/auth/me", headers={"Authorization": f"Bearer {admin_token}"})
    assert response.status_code == 200
    assert response.json()["role"] == "admin"
