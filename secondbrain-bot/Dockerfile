FROM python:3.12-slim

WORKDIR /app

# Note: ffmpeg removed for v1 — bot just downloads Telegram audio files
# as-is. We'll add it back in Phase 1.3 when wiring up Whisper transcription
# (with a DNS workaround for Docker if needed).

# Node.js + Claude Code CLI — headless LifeQuest agent (`claude -p`, agent.py)
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && npm install -g @anthropic-ai/claude-code \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bot.py agent.py parse.py scheduler.py approvals.py ./

# Non-root user matching host UID so Inbox + vault writes are owned by you.
# Pre-create .claude owned by bot — otherwise Docker initializes the named
# volume mounted there as root and session persistence fails (EACCES).
RUN useradd -m -u 1000 bot && mkdir /home/bot/.claude && chown bot:bot /home/bot/.claude
USER bot

CMD ["python", "-u", "bot.py"]
