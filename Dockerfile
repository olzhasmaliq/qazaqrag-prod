# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PORT=8000

WORKDIR /app

# Install uv from official static binary image (fast, zero build-essential bloat)
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

COPY pyproject.toml LICENSE README.md ./
COPY src ./src
COPY sql ./sql
COPY data ./data

RUN uv sync --no-dev --frozen 2>/dev/null || uv sync --no-dev

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/logs /app/.eval_cache \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=3)" || exit 1

CMD ["sh", "-c", ".venv/bin/uvicorn qazaqrag.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
