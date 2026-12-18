"""Зависимости FastAPI: сессия базы, модель, текущий пользователь."""

from __future__ import annotations

from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.database import User, get_db
from app.security import decode_access_token
from app.services import users
from app.services.predictor import Predictor

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


def get_predictor(request: Request) -> Predictor:
    predictor: Predictor = request.app.state.predictor
    return predictor


DbSession = Annotated[Session, Depends(get_db)]
PredictorDep = Annotated[Predictor, Depends(get_predictor)]


def get_current_user(token: Annotated[str, Depends(oauth2_scheme)], db: DbSession) -> User:
    """Пользователь из JWT-токена. Без токена или с неверным токеном — 401."""
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Нужен действительный токен доступа",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        username = decode_access_token(token)
    except jwt.InvalidTokenError:
        raise unauthorized from None
    user = users.get_by_username(db, username)
    if user is None:
        raise unauthorized
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def require_admin(user: CurrentUser) -> User:
    """Только для администратора. Обычный пользователь получает 403."""
    if user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Действие доступно только администратору")
    return user


AdminUser = Annotated[User, Depends(require_admin)]
