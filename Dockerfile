FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    MLP_ROOT=/app

WORKDIR /app

COPY requirements.txt requirements-dev.txt requirements-mlops.txt ./
ARG INSTALL_DEV=false
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && if [ "$INSTALL_DEV" = "true" ]; then pip install -r requirements-dev.txt; fi

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install -e . --no-deps

RUN mkdir -p /app/data /app/artifacts /app/reports

EXPOSE 8000

CMD ["uvicorn", "mlplatform.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
