# InferOpt inference server: FastAPI + dynamic batcher + Prometheus metrics.
#   docker build -t inferopt:latest .                          # CPU-only PyTorch (real model backend available)
#   docker build --build-arg WITH_TORCH=false -t inferopt:fake .   # small image, fake backend only
#   docker run --rm -p 127.0.0.1:8000:8000 -e INFEROPT_BACKEND=torch inferopt:latest

ARG PYTHON_IMAGE=python:3.13-slim

# ---------------------------------------------------------------- builder: dependencies into a venv
FROM ${PYTHON_IMAGE} AS builder
ARG WITH_TORCH=true
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build
# requirements first: this layer is reused until the pins change
COPY requirements.txt requirements-torch.txt ./
RUN pip install -r requirements.txt \
 && if [ "$WITH_TORCH" = "true" ]; then pip install -r requirements-torch.txt; fi

# ---------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    INFEROPT_BACKEND=fake \
    INFEROPT_POLICY=adaptive:100 \
    INFEROPT_LOG_LEVEL=INFO
RUN groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid app --no-create-home app
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
# runtime artifacts only (see .dockerignore allowlist); code last so code edits rebuild only this layer
COPY --chown=app:app configs/pricing.json configs/pricing.json
COPY --chown=app:app artifacts/ artifacts/
COPY --chown=app:app data/ data/
COPY --chown=app:app pyproject.toml ./
COPY --chown=app:app inferopt/ inferopt/
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"
# 0.0.0.0 inside the container only; publish the port on 127.0.0.1 on the host (compose does)
CMD ["uvicorn", "inferopt.serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--http", "httptools", "--no-access-log"]
