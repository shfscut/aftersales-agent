# api、worker、mcp、setup 共用一个镜像，启动命令写在 docker-compose.yml
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.29 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1 PATH=/app/.venv/bin:$PATH
WORKDIR /app

# 先装依赖：只改代码时不用重装。ca 是可选的公司证书（见 docker-compose.ca.yml），只在这一步可见，不留在镜像里
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=secret,id=ca --mount=type=cache,target=/root/.cache/uv \
    if [ -f /run/secrets/ca ]; then export SSL_CERT_FILE=/run/secrets/ca; fi; \
    uv sync --frozen --no-dev --no-install-project

COPY src src
COPY data/manuals data/manuals
RUN --mount=type=secret,id=ca --mount=type=cache,target=/root/.cache/uv \
    if [ -f /run/secrets/ca ]; then export SSL_CERT_FILE=/run/secrets/ca; fi; \
    uv sync --frozen --no-dev

RUN useradd --create-home app && mkdir -p data/.cache && chown app data/.cache
USER app
CMD ["python", "-m", "aftersales.api"]
