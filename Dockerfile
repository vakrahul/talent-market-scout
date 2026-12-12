# Production multi-stage Dockerfile (works on both Google Cloud Run and CloudPe VPS)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    DATA_DIR=/app/data

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --upgrade pip && pip install .

RUN mkdir -p /app/data

EXPOSE 8080

CMD ["sh", "-c", "uvicorn scout.api.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
