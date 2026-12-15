FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY embedder.py processor.py ask.py ./

# Batch job: embed Cleaned/ -> ChromaDB -> write links + clusters, then exit.
# Run it with:  docker compose run --rm processing-agent
CMD ["python", "processor.py"]
