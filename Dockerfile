# Reproducible build: pinned base image + exact dependency pins.
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

COPY pyproject.toml README.md SUBMISSION.md Makefile ./
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
COPY data ./data
COPY docs ./docs

# Default: price the sample market file, audit invariants, write out/report.json (~10 s).
CMD ["python", "-m", "yubi_bond", "demo", "--data", "data/sample/market.json", "--out", "out"]
