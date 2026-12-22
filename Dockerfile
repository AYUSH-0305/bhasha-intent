# Page
FROM node:24-slim AS web
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web ./
COPY results/test/summary.json /app/results/test/summary.json
RUN npm run build

# API, with the encoder baked in so that the container starts offline
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy BHASHA_ROOT=/app PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache
COPY src ./src
COPY artifacts ./artifacts
RUN uv sync --frozen --no-dev --no-cache
COPY --from=web /app/web/dist ./web/dist
RUN useradd --create-home app && install -d -o app data/cache
# Downloaded as the user that serves it, because Hugging Face takes a lock beside the files on load.
USER app
RUN python -c "from bhasha.service import Classifier; from bhasha.paths import ARTIFACTS; Classifier.load(ARTIFACTS)"
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "--factory", "bhasha.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
