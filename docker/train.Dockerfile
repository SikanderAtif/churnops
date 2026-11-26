# Training image: runs the DVC pipeline. The project folder is mounted at /app
# by docker-compose, so this image only holds the toolchain and dependencies.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1

# git: DVC needs it; libgomp1: OpenMP for LightGBM/CatBoost
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# The mounted repo is owned by the host user; let git work with it anyway.
RUN git config --global --add safe.directory /app
WORKDIR /app
CMD ["dvc", "repro"]
