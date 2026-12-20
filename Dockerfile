# VoltMem sidecar image
FROM python:3.12-slim-bookworm

WORKDIR /app

COPY pyproject.toml README.md ./
COPY voltmem ./voltmem
COPY sidecar ./sidecar

# 1 installs FastEmbed + ONNX MiniLM (CPU, no PyTorch). 0 is the hashing scorer only.
ARG EMBEDDINGS=1
ENV FASTEMBED_CACHE_PATH=/opt/fastembed_cache

RUN set -eu; \
    if [ "$EMBEDDINGS" != "0" ] && [ "$EMBEDDINGS" != "1" ]; then \
      echo "EMBEDDINGS must be 0 or 1" >&2; \
      exit 1; \
    fi; \
    if [ "$EMBEDDINGS" = "1" ]; then \
      pip install --no-cache-dir -e ".[sidecar,embeddings]" \
      && python -c "from fastembed import TextEmbedding; m = TextEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2'); next(m.embed(['voltmem bake probe']))" \
      && python -c "import importlib.util; from pathlib import Path; assert importlib.util.find_spec('torch') is None, 'torch must not be installed in the default image'; assert importlib.util.find_spec('sentence_transformers') is None, 'sentence-transformers stays on embeddings-torch'; names=' '.join(p.name.lower() for p in Path('/opt/fastembed_cache').iterdir()); assert 'minilm' in names, names; assert 'ms-marco' not in names and 'xenova' not in names, names"; \
    else \
      pip install --no-cache-dir -e ".[sidecar]"; \
    fi

ENV VOLTMEM_DB_PATH=/data/voltmem.db \
    VOLTMEM_EMBEDDINGS=${EMBEDDINGS} \
    VOLTMEM_PROFILE=default \
    HOST=0.0.0.0 \
    PORT=8080 \
    PYTHONUNBUFFERED=1

VOLUME ["/data"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')"

CMD ["uvicorn", "sidecar.app:app", "--host", "0.0.0.0", "--port", "8080"]
