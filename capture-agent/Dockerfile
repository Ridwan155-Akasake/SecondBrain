FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY brain.py agent.py extractors.py ./

# Default = live watcher. Override for batch/dry-run, e.g.:
#   docker compose run --rm capture-agent python agent.py --once
CMD ["python", "agent.py"]
