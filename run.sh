#!/bin/bash
# run.sh — Bot control script
# Usage: ./run.sh start | stop | restart | status | tail | backtest | report | scan

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV="$SCRIPT_DIR/venv"
PYTHON="$VENV/bin/python"
PID_FILE="$SCRIPT_DIR/bot.pid"
WATCHDOG_PID="$SCRIPT_DIR/watchdog.pid"
LOG_FILE="$SCRIPT_DIR/logs/trading.log"
LOG_MAX_MB=50           # rotate log when it exceeds this size
LOG_KEEP=5              # number of rotated log files to keep
RESTART_DELAY=30        # seconds to wait before restarting after a crash

# ── Helpers ────────────────────────────────────────────────────────────────────

setup_venv() {
    if [ ! -d "$VENV" ]; then
        echo "Creating virtual environment..."
        python3 -m venv "$VENV"
        "$VENV/bin/pip" install --upgrade pip -q
        "$VENV/bin/pip" install -r requirements.txt -q
        echo "Dependencies installed."
    fi
}

is_running() {
    if [ -f "$PID_FILE" ]; then
        pid=$(cat "$PID_FILE" 2>/dev/null)
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

is_watchdog_running() {
    if [ -f "$WATCHDOG_PID" ]; then
        pid=$(cat "$WATCHDOG_PID" 2>/dev/null)
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

rotate_log() {
    if [ -f "$LOG_FILE" ]; then
        size_mb=$(du -m "$LOG_FILE" 2>/dev/null | cut -f1)
        if [ "${size_mb:-0}" -ge "$LOG_MAX_MB" ]; then
            # Rotate: trading.log.5 → deleted, .4→.5, …, .1→.2, current→.1
            for i in $(seq $((LOG_KEEP-1)) -1 1); do
                [ -f "$LOG_FILE.$i" ] && mv "$LOG_FILE.$i" "$LOG_FILE.$((i+1))"
            done
            mv "$LOG_FILE" "$LOG_FILE.1"
            echo "Log rotated (was ${size_mb}MB)" >> "$LOG_FILE"
        fi
    fi
}

start_bot_process() {
    rotate_log
    # Python's own RotatingFileHandler writes to logs/trading.log.
    # We do NOT redirect stdout here — that would double every log line.
    # Only uncaught pre-logging stderr is discarded (startup import errors
    # would appear in the terminal anyway when running in foreground).
    "$PYTHON" main.py 2>> "$LOG_FILE"
    return $?
}

# ── Watchdog loop ─────────────────────────────────────────────────────────────
# Runs as a background process; restarts the bot if it exits unexpectedly.

watchdog_loop() {
    trap 'rm -f "$WATCHDOG_PID"; exit 0' SIGTERM SIGINT

    echo "[watchdog] Started (PID $$)" >> "$LOG_FILE"
    while true; do
        # Start the bot, capture its PID
        start_bot_process &
        BOT_PID=$!
        echo $BOT_PID > "$PID_FILE"

        wait $BOT_PID
        EXIT_CODE=$?

        # Clean PID file
        rm -f "$PID_FILE"

        # Check for intentional stop (watchdog_pid deleted = stop requested)
        if [ ! -f "$WATCHDOG_PID" ]; then
            echo "[watchdog] Stop requested — exiting." >> "$LOG_FILE"
            break
        fi

        if [ $EXIT_CODE -eq 0 ]; then
            echo "[watchdog] Bot exited cleanly (code 0) — shutting down." >> "$LOG_FILE"
            rm -f "$WATCHDOG_PID"
            break
        fi

        echo "[watchdog] Bot crashed (exit code $EXIT_CODE) — restarting in ${RESTART_DELAY}s …" >> "$LOG_FILE"
        sleep $RESTART_DELAY
    done
}

# ── Commands ───────────────────────────────────────────────────────────────────

case "${1:-help}" in

start)
    setup_venv
    mkdir -p logs reports data/cache data/historical

    if is_watchdog_running; then
        echo "Bot is already running (watchdog PID $(cat $WATCHDOG_PID))"
        exit 0
    fi

    # Kill any orphaned bot processes from this directory before starting
    ORPHANS=$(pgrep -f "python.*${SCRIPT_DIR}/main.py" 2>/dev/null || true)
    if [ -n "$ORPHANS" ]; then
        echo "Killing orphaned bot processes: $ORPHANS"
        echo $ORPHANS | xargs kill 2>/dev/null || true
        sleep 1
    fi
    rm -f "$PID_FILE" "$WATCHDOG_PID"

    echo "Starting IG Futures trading bot (with auto-restart watchdog)..."
    # Launch watchdog in background; watchdog manages the bot process
    watchdog_loop &
    WDOG_PID=$!
    echo $WDOG_PID > "$WATCHDOG_PID"
    echo "Bot started. Watchdog PID=$WDOG_PID   Logs: $LOG_FILE"
    echo "  ./run.sh tail    — follow live output"
    echo "  ./run.sh status  — check bot status"
    echo "  ./run.sh stop    — stop the bot"
    ;;

stop)
    if is_watchdog_running; then
        wdog_pid=$(cat "$WATCHDOG_PID")
        # Remove watchdog PID first so watchdog knows this is intentional
        rm -f "$WATCHDOG_PID"
        kill "$wdog_pid" 2>/dev/null || true
        # Also kill the bot process if still running
        if is_running; then
            kill "$(cat $PID_FILE)" 2>/dev/null || true
            rm -f "$PID_FILE"
        fi
        echo "Bot stopped (watchdog PID $wdog_pid)"
    elif is_running; then
        pid=$(cat "$PID_FILE")
        kill "$pid" 2>/dev/null || true
        rm -f "$PID_FILE"
        echo "Bot stopped (PID $pid)"
    else
        echo "Bot is not running"
    fi
    ;;

restart)
    "$0" stop
    sleep 2
    "$0" start
    ;;

status)
    if is_watchdog_running || is_running; then
        wdog=$(cat "$WATCHDOG_PID" 2>/dev/null || echo "?")
        bot=$(cat "$PID_FILE"     2>/dev/null || echo "?")
        echo "✓ Bot is running  (watchdog=$wdog  bot=$bot)"
        echo ""
        echo "Last 15 log lines:"
        tail -15 "$LOG_FILE" 2>/dev/null || echo "(no logs yet)"
    else
        echo "✗ Bot is not running"
        echo ""
        echo "Last 5 log lines:"
        tail -5 "$LOG_FILE" 2>/dev/null || echo "(no logs)"
    fi
    ;;

tail)
    tail -f "$LOG_FILE"
    ;;

report)
    setup_venv
    "$PYTHON" main.py --report
    ;;

scan)
    setup_venv
    "$PYTHON" main.py --scan-once
    ;;

backtest)
    setup_venv
    echo "Running walk-forward backtests (this takes a few minutes)..."
    shift
    "$PYTHON" scripts/run_backtest.py "$@"
    ;;

html-report)
    setup_venv
    "$PYTHON" scripts/generate_report.py
    ;;

install)
    setup_venv
    echo "Installation complete."
    ;;

help|*)
    echo ""
    echo "IG Futures Trading Bot"
    echo "Usage: ./run.sh <command>"
    echo ""
    echo "  start        — Start the bot with auto-restart watchdog"
    echo "  stop         — Stop the bot and watchdog"
    echo "  restart      — Stop then start"
    echo "  status       — Check bot status + recent logs"
    echo "  tail         — Follow live log output"
    echo "  scan         — Run one market scan and exit"
    echo "  report       — Print current account P&L report"
    echo "  html-report  — Generate full HTML backtest report"
    echo "  backtest     — Run walk-forward backtests"
    echo "  install      — Set up virtual environment"
    echo ""
    ;;
esac
