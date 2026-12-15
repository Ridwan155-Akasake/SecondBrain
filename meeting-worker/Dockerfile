FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_DEFAULT_TIMEOUT=300

# Pre-install torch CPU wheels that match whisperx's pinned torch~=2.8.0 constraint.
# Using the PyTorch CPU index so pip finds CPU wheels; without this pip would pull
# the default PyPI wheel which may be CUDA-only or trigger a version conflict.
RUN pip install --no-cache-dir \
    "torch~=2.8.0" "torchaudio~=2.8.0" "torchvision~=0.23.0" \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd -m -u 1000 worker \
    && mkdir -p /app/models \
    && chown -R worker:worker /app

# All HuggingFace model downloads (whisper, alignment, pyannote) land here
ENV HF_HOME=/app/models

COPY --chown=worker:worker meeting_worker.py .

USER worker
CMD ["python", "-u", "meeting_worker.py"]
