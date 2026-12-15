#!/usr/bin/env bash
# Waits for meeting-worker-rescue to exit, then sends a Telegram message
# with success/failure + the output filename (or last error) so the user
# knows the 2026-09-17 transcript is ready.
set -u

CONTAINER="${1:-meeting-worker-rescue}"
ENV_FILE="${ENV_FILE:-$HOME/SecondBrain/secondbrain-bot/.env}"
MARKER="${MARKER:-$HOME/SecondBrain/meeting-worker/rescue-done.txt}"

source "$ENV_FILE"
CHAT_ID="${TELEGRAM_ALLOWED_USER_ID}"
TOKEN="${TELEGRAM_BOT_TOKEN}"

# Blocks until the container exits; prints the exit code.
CODE="$(docker wait "$CONTAINER" 2>/dev/null || echo unknown)"

LOGS="$(docker logs "$CONTAINER" 2>&1 | grep -v NNPACK | tail -30)"
FNAME="$(echo "$LOGS" | grep -oE 'OUT_FILENAME=[^ ]+' | tail -1 | cut -d= -f2)"
DUR="$(echo "$LOGS" | grep -oE 'OUT_DURATION=[0-9]+' | tail -1 | cut -d= -f2)"
SEGS="$(echo "$LOGS" | grep -oE 'OUT_SEGMENTS=[0-9]+' | tail -1 | cut -d= -f2)"

if [[ "$CODE" == "0" && -n "$FNAME" ]]; then
  MSG=$'✅ Meeting transcript ready\n\nFile: '"$FNAME"$'\nDuration: '"${DUR:-?}"$'s\nSegments: '"${SEGS:-?}"$'\n\nSaved to SecondBrain/Meetings/ and Meeting_Transcripts/.'
else
  TAIL="$(echo "$LOGS" | tail -8)"
  MSG=$'❌ Meeting transcript FAILED (exit='"$CODE"$')\n\nLast log lines:\n'"$TAIL"
fi

echo "$MSG" > "$MARKER"

curl -sS -X POST "https://api.telegram.org/bot${TOKEN}/sendMessage" \
  --data-urlencode "chat_id=${CHAT_ID}" \
  --data-urlencode "text=${MSG}" >> "$MARKER" 2>&1
