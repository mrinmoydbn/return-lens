FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    INVESTIGATOR_MODE=mock

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home app

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && install -d -o app -g app data artifacts storage

COPY src/ ./src/
COPY scripts/train_and_score.py ./scripts/train_and_score.py
USER app
RUN python scripts/train_and_score.py

EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "return_lens.api:app", "--host", "0.0.0.0", "--port", "8000"]
