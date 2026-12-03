# Container for the pipeline. Two deliberate choices worth stating:
#
#   * the process runs as a non-root user, because the ETL's main job is writing
#     files into a bind mount and a root-owned output directory is a support
#     ticket waiting to happen;
#   * dependencies are installed from the committed lockfile with `--frozen`, so
#     the image cannot drift from what CI and the scheduled workflow tested.
#
# Usage:
#   docker build -t aqetl .
#   docker run --rm -e OPENAQ_API_KEY -v "$PWD/data:/app/data" aqetl run --since 2026-11-01

FROM python:3.12-slim AS base

# Matplotlib needs a writable cache dir and no X display.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Unprivileged user with a real home: matplotlib's font cache and the data
# directory both need one that exists.
RUN groupadd --gid 1000 aqetl \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash aqetl

WORKDIR /app

# Lockfile first so a source-only change reuses the dependency layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project

COPY src ./src
RUN uv sync --frozen

# The virtualenv is owned by root after sync; hand it to the runtime user.
RUN chown -R aqetl:aqetl /app

USER aqetl

# A run writes here; mount a volume to keep the store off the container.
RUN mkdir -p /app/data /app/charts

ENTRYPOINT ["uv", "run", "--no-sync", "python", "-m", "aqetl"]
CMD ["--help"]
