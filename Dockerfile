FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SENTINEL_HOST=0.0.0.0 \
    SENTINEL_PORT=8001

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir ".[vision]"

COPY configs/ ./configs/
COPY dashboard/ ./dashboard/
COPY demo/ ./demo/
COPY eval/ ./eval/
COPY scripts/ ./scripts/

EXPOSE 8001

CMD ["python", "scripts/docker_entrypoint.py", "--host", "0.0.0.0", "--port", "8001"]
