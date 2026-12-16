FROM ghcr.io/astral-sh/uv:0.13.0 AS uv
FROM python:3.12-slim

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH"

RUN apt-get update && \
    apt-get install -y gcc g++ libgomp1 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY api /app/api
COPY ml /app/ml
RUN uv sync --locked --no-dev --no-editable --no-cache --no-python-downloads \
    && uv pip check

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

