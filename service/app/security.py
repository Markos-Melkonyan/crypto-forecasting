"""Хеширование паролей и JWT-токены."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

from app.config import get_settings


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, password_hash: str) -> bool:
    return bcrypt.checkpw(password.encode(), password_hash.encode())


def create_access_token(username: str, role: str) -> tuple[str, int]:
    """Возвращает токен и срок его действия в секундах."""
    settings = get_settings()
    lifetime = timedelta(minutes=settings.access_token_minutes)
    payload = {"sub": username, "role": role, "exp": datetime.now(timezone.utc) + lifetime}
    token = jwt.encode(payload, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm)
    return token, int(lifetime.total_seconds())


def decode_access_token(token: str) -> str:
    """Проверяет подпись и срок действия токена, возвращает имя пользователя.

    При любой ошибке выбрасывает jwt.InvalidTokenError.
    """
    settings = get_settings()
    payload = jwt.decode(token, settings.jwt_secret.get_secret_value(), algorithms=[settings.jwt_algorithm])
    username = payload.get("sub")
    if not isinstance(username, str):
        raise jwt.InvalidTokenError("в токене нет имени пользователя")
    return username
