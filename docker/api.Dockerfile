# Inference image: FastAPI + the exported model bundle (models/serving).
# Build from the repo root:  docker build -f docker/api.Dockerfile -t churnops-api .

# ---- builder: install dependencies into a virtualenv ----
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# ---- runtime: slim image with only what serving needs ----
FROM python:3.12-slim
ARG GIT_SHA=unknown
LABEL org.opencontainers.image.title="churnops-api" \
      org.opencontainers.image.revision=$GIT_SHA

# libgomp1 provides OpenMP, which LightGBM and CatBoost need at runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/model \
    WEB_CONCURRENCY=2 \
    GIT_SHA=$GIT_SHA

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY src/__init__.py src/common.py src/features.py src/
COPY src/data/__init__.py src/data/schema.py src/data/preprocess.py src/data/
COPY src/serving/ src/serving/
COPY models/serving/ model/

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"

# uvicorn reads the worker count from WEB_CONCURRENCY
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
