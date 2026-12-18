"""Работа с пользователями в базе данных."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import User
from app.security import hash_password, verify_password


def get_by_username(db: Session, username: str) -> User | None:
    return db.scalar(select(User).where(User.username == username))


def create(db: Session, username: str, password: str, role: str = "user") -> User:
    user = User(username=username, password_hash=hash_password(password), role=role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def authenticate(db: Session, username: str, password: str) -> User | None:
    user = get_by_username(db, username)
    if user is None or not verify_password(password, user.password_hash):
        return None
    return user


def ensure_admin(db: Session, username: str, password: str) -> None:
    """Создаёт администратора из настроек, если его ещё нет."""
    if get_by_username(db, username) is None:
        create(db, username, password, role="admin")
