FROM python:3.12-slim

WORKDIR /app

# ffmpeg needed by faster-whisper to decode .ogg / .m4a / .mp3
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create non-root user matching host UID so writes to /voice are owned by you
RUN useradd -m -u 1000 worker

# Pre-download the small.en model into /app/models so first run is instant
RUN mkdir -p /app/models && \
    python -c "from faster_whisper import WhisperModel; WhisperModel('small.en', download_root='/app/models')" && \
    chown -R worker:worker /app

ENV WHISPER_MODEL=small.en
ENV MODEL_PATH=/app/models

COPY --chown=worker:worker worker.py .

USER worker
CMD ["python", "-u", "worker.py"]
