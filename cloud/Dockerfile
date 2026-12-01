# syntax=docker/dockerfile:1
# Vertex AI training image for the v6 runs. Not built in tests and not part of the pipeline.
# Build from the repository root:  docker build -f cloud/Dockerfile .
#
# Port of the archived Dockerfile.vertex, same choices: python 3.12 slim bookworm (amd64),
# uv 0.7.2, locked stack from uv.lock (torch 2.2.2 wheel carries its CUDA runtime libraries;
# the GPU driver comes from the Vertex worker), a non-root runtime user. The archived image
# also carried a secrets CLI for a vault login; that is dropped: the container needs no
# secret, it reads and writes the bucket with the job's service account.
# Base and uv images are pinned by the digests read from the public registries at release prep;
# the archived image pinned its own digests, which are not recorded here.
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_NO_SYNC=1 \
    PATH="/opt/venv/bin:/usr/local/bin:$PATH" \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64

COPY --from=ghcr.io/astral-sh/uv:0.7.2@sha256:3b898ca84fbe7628c5adcd836c1de78a0f1ded68344d019af8478d4358417399 /uv /uvx /usr/local/bin/

# OS libraries the rasterio/GDAL and scientific wheels load at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libexpat1 libsqlite3-0 zlib1g libzstd1 liblzma5 libjpeg62-turbo \
        libpng16-16 libtiff6 libcurl4 libxml2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependency layer: manifests only, cached until the lock changes (README.md is the
# package readme the build backend reads).
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY configs ./configs
COPY cloud ./cloud
RUN uv sync --frozen --no-dev \
    && chmod +x cloud/entrypoint.sh \
    && python -c "import blst.train, blst.evaluate.cli"

# Hydra and the run write under /app (output_root is relative), so the tree is writable.
RUN useradd --create-home --uid 1000 runner && chown -R runner:runner /app
USER runner

ENTRYPOINT ["/app/cloud/entrypoint.sh"]
