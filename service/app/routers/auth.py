"""Регистрация и выдача JWT-токенов."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from app.dependencies import CurrentUser, DbSession
from app.schemas import Token, UserCreate, UserOut
from app.security import create_access_token
from app.services import users

router = APIRouter(prefix="/auth", tags=["Авторизация"])


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED,
             summary="Регистрация пользователя (роль user)")
def register(payload: UserCreate, db: DbSession) -> UserOut:
    if users.get_by_username(db, payload.username) is not None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Пользователь с таким именем уже есть")
    return UserOut.model_validate(users.create(db, payload.username, payload.password))


@router.post("/token", response_model=Token, summary="Получить токен по логину и паролю")
def token(form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DbSession) -> Token:
    user = users.authenticate(db, form.username, form.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверное имя пользователя или пароль",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token, expires_in = create_access_token(user.username, user.role)
    return Token(access_token=access_token, expires_in=expires_in)


@router.get("/me", response_model=UserOut, summary="Текущий пользователь (нужен токен)")
def me(user: CurrentUser) -> UserOut:
    return UserOut.model_validate(user)
