"""История прогнозов: просмотр с фильтрами и пагинацией, удаление по токену администратора."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from app.dependencies import AdminUser, DbSession
from app.schemas import Asset, DeleteResult, HistoryItem, HistoryPage
from app.services import history

router = APIRouter(prefix="/history", tags=["История"])


@router.get("", response_model=HistoryPage, summary="История прогнозов с фильтрами и пагинацией")
def list_history(
    db: DbSession,
    asset: Annotated[Asset | None, Query(description="Фильтр по активу")] = None,
    date_from: Annotated[date | None, Query(description="Дата прогноза не раньше")] = None,
    date_to: Annotated[date | None, Query(description="Дата прогноза не позже")] = None,
    limit: Annotated[int, Query(ge=1, le=100, description="Размер страницы")] = 20,
    offset: Annotated[int, Query(ge=0, description="Сколько записей пропустить")] = 0,
) -> HistoryPage:
    if date_from is not None and date_to is not None and date_from > date_to:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="date_from не может быть позже date_to")
    total, items = history.list_page(db, asset, date_from, date_to, limit, offset)
    return HistoryPage(total=total, limit=limit, offset=offset, items=[HistoryItem.model_validate(item) for item in items])


@router.get("/{prediction_id}", response_model=HistoryItem, summary="Один прогноз по идентификатору")
def get_prediction(prediction_id: int, db: DbSession) -> HistoryItem:
    record = history.get(db, prediction_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Прогноз не найден")
    return HistoryItem.model_validate(record)


@router.delete("", response_model=DeleteResult, summary="Удалить историю (только администратор)")
def delete_history(
    db: DbSession,
    admin: AdminUser,
    asset: Annotated[Asset | None, Query(description="Удалить только прогнозы этого актива")] = None,
) -> DeleteResult:
    return DeleteResult(deleted=history.delete_all(db, asset))
