#!/bin/bash
# ==============================================================================
# Baby Cry Diagnostic - Health Watchdog
# Checks if the backend API is responsive and restarts if not.
#
# Install via cron (setup_pi.sh does this automatically):
#   */2 * * * * /home/<user>/Desktop/baby_cry_diagnostic/babycry_watchdog.sh
#
# Logs to: /var/log/babycry_watchdog.log
# ==============================================================================

SERVICE_NAME="babycry-backend"
HEALTH_URL="http://localhost:8000/health"
LOG_FILE="/var/log/babycry_watchdog.log"
MAX_LOG_SIZE=1048576  # 1MB

# Rotate log if too large
if [ -f "$LOG_FILE" ] && [ $(stat -f%z "$LOG_FILE" 2>/dev/null || stat -c%s "$LOG_FILE" 2>/dev/null) -gt $MAX_LOG_SIZE ]; then
    mv "$LOG_FILE" "${LOG_FILE}.old"
fi

# Check if service is supposed to be running
if ! systemctl is-enabled "$SERVICE_NAME" > /dev/null 2>&1; then
    exit 0  # Service not enabled, skip check
fi

# Health check with 10s timeout
if curl -sf --max-time 10 "$HEALTH_URL" > /dev/null 2>&1; then
    # API is healthy — nothing to do
    exit 0
fi

# API unresponsive — try to restart
TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
echo "$TIMESTAMP - Backend unresponsive at $HEALTH_URL, restarting $SERVICE_NAME..." >> "$LOG_FILE"

sudo systemctl restart "$SERVICE_NAME"
RESTART_STATUS=$?

if [ $RESTART_STATUS -eq 0 ]; then
    echo "$TIMESTAMP - Restart command succeeded" >> "$LOG_FILE"
else
    echo "$TIMESTAMP - Restart command FAILED (exit code: $RESTART_STATUS)" >> "$LOG_FILE"
fi
