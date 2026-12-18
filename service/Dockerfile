# Образ сервиса. Собирается из корня репозитория: docker compose build
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Сначала зависимости: этот слой кэшируется и не пересобирается при изменении кода.
COPY service/requirements.txt service/requirements.txt
RUN pip install -r service/requirements.txt

# Расчёт признаков общий с обучением модели, поэтому берётся из src/.
COPY src/features.py src/features.py
COPY service/ service/

# Сервис работает от непривилегированного пользователя.
RUN useradd --create-home --uid 1000 appuser
USER appuser

WORKDIR /app/service
ENV PYTHONPATH=/app/service:/app/src
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"

# Перед стартом применяются миграции базы.
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
