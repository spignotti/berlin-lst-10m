# syntax=docker/dockerfile:1
# Training image: the project from uv.lock on Linux x86-64; on Linux the pinned torch wheel is
# the CUDA build. Built by `cloud/submit.py image` with Cloud Build, run by cloud/job.sh.
FROM --platform=linux/amd64 python:3.12-slim
# The rasterio wheel brings GDAL but links against the system's libexpat.
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies first, in their own layer: it is rebuilt only when uv.lock changes.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project

COPY pyproject.toml uv.lock ./
COPY src src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev
COPY config config
COPY cloud/job.sh cloud/job.sh

# Vertex AI mounts the GPU driver here; without the path torch sees no GPU.
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
# Every data loader process has its own GDAL block cache, by default 5 % of the memory each.
ENV GDAL_CACHEMAX=64
ENV PATH=/app/.venv/bin:/usr/local/nvidia/bin:$PATH PYTHONUNBUFFERED=1
ENTRYPOINT ["cloud/job.sh"]
