# syntax=registry.semanticallyinvalid.net/michaelmcculloch/shared-cicd-images/dockerfile:1.7
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS build
ARG BUILDKIT_CACHE_MOUNT_NS=vizml-engine
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY --link docker/engine-deps/pyproject.toml docker/engine-deps/uv.lock ./
RUN --mount=type=cache,id=${BUILDKIT_CACHE_MOUNT_NS}-uv,target=/root/.cache/uv,sharing=locked \
    uv sync --locked --no-dev --no-install-project
COPY --link backend ./backend

FROM python:3.12-slim-bookworm
WORKDIR /app
RUN groupadd --gid 10001 app && \
    useradd --uid 10001 --gid 10001 --home-dir /data --no-create-home --shell /usr/sbin/nologin app && \
    mkdir -p /data && chown 10001:10001 /data
ENV PATH="/app/.venv/bin:$PATH" \
    VIZML_CHECKPOINT_DIR=/data/checkpoints \
    VIZML_DATA_DIR=/data \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp
COPY --link --from=build /app/.venv ./.venv
COPY --link --from=build /app/backend ./backend
COPY --link LICENSE ./LICENSE
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
