FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    ORT_PROVIDERS=CPUExecutionProvider \
    ORT_INTRA_OP_THREADS=4 \
    ORT_INTER_OP_THREADS=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen --no-dev --no-install-project || uv sync --no-dev --no-install-project

COPY configs ./configs
COPY src ./src
RUN uv pip install --python /app/.venv/bin/python --no-deps -e .

RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["/app/.venv/bin/uvicorn", "media_intel.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
