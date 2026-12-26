FROM python:3.11-slim

WORKDIR /app
ENV PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .[dev]

EXPOSE 8000
CMD ["uvicorn", "services.learner_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
