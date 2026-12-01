# CPU image. Weights are NOT baked in — mount MODELS_DIR at runtime.
# For GPU inference use Dockerfile.gpu + docker-compose.gpu.yml.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODELS_DIR=/app/models \
    HOST=0.0.0.0 \
    PORT=8000 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU wheels are much smaller and run without an NVIDIA driver.
ARG TORCH_VERSION=2.12.0
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==${TORCH_VERSION} \
    && pip install --no-cache-dir \
        fastapi==0.136.3 \
        uvicorn==0.48.0 \
        python-multipart==0.0.30 \
        nibabel==5.4.2 \
        numpy==2.4.6 \
        pydantic==2.13.4

COPY main.py engine.py config.py jobs.py schemas.py validation.py logger.py ./

RUN mkdir -p /app/models \
    && adduser --disabled-password --gecos "" --uid 1000 appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# In-memory job store + loaded models are process-local. Keep a single worker.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "310"]
