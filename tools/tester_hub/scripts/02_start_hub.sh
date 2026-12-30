#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Start the Mariachii Dev-Tester Hub (split Ingest + Admin server) and GPU-1 auto-triage worker.

set -euo pipefail
# shellcheck source=_common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

NO_WORKER=0
FOREGROUND=0
for arg in "$@"; do
    case "$arg" in
        --no-worker) NO_WORKER=1 ;;
        --foreground|-f) FOREGROUND=1 ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "$0") [--no-worker] [--foreground]

Starts both:
  1. Split-security Telemetry Server (Ingest on 127.0.0.1:\$PORT + Admin WebUI)
  2. Deterministic Linux GPU-1 Auto-Triage Worker (zero AI tokens)

Options:
  --no-worker    Start only the HTTP/WebUI server (skip GPU-1 triage worker)
  --foreground   Run server in the foreground with live logs (Ctrl-C to stop)
EOF
            exit 0
            ;;
        *) err "Unknown option: $arg"; exit 2 ;;
    esac
done

load_hub_env
check_hub_volume "$TESTER_HUB_DATA_DIR"
mkdir -p "$HUB_RUN_DIR"
check_python_deps

SERVER_PID_FILE="$HUB_RUN_DIR/server.pid"
WORKER_PID_FILE="$HUB_RUN_DIR/triage_worker.pid"
SERVER_LOG="$HUB_RUN_DIR/server.log"
WORKER_LOG="$HUB_RUN_DIR/triage_worker.log"

if [[ "$FOREGROUND" == "1" ]]; then
    info "Running tester_hub server in foreground (Ctrl-C to stop)..."
    exec python3 -B "$HUB_DIR/server.py"
fi

step "Starting Mariachii Closed Dev-Tester Hub"

if existing_pid="$(pid_from_file "$SERVER_PID_FILE")"; then
    ok "Server is already running (PID $existing_pid)."
else
    nohup python3 -B "$HUB_DIR/server.py" >> "$SERVER_LOG" 2>&1 &
    srv_pid=$!
    printf '%s\n' "$srv_pid" > "$SERVER_PID_FILE"
    info "Launched server.py (PID $srv_pid), waiting for listeners..."

    if ! wait_for_port "$TESTER_HUB_INGEST_HOST" "$TESTER_HUB_INGEST_PORT" 15; then
        err "Ingest listener ($TESTER_HUB_INGEST_HOST:$TESTER_HUB_INGEST_PORT) failed to start!"
        tail -n 25 "$SERVER_LOG" >&2 || true
        rm -f "$SERVER_PID_FILE"
        exit 1
    fi
    if ! wait_for_port "$TESTER_HUB_ADMIN_HOST" "$TESTER_HUB_ADMIN_PORT" 15; then
        err "Admin listener ($TESTER_HUB_ADMIN_HOST:$TESTER_HUB_ADMIN_PORT) failed to start!"
        tail -n 25 "$SERVER_LOG" >&2 || true
        rm -f "$SERVER_PID_FILE"
        exit 1
    fi
    ok "Server is LIVE! (Ingest + Admin listeners ready)"
fi

if [[ "$NO_WORKER" == "0" ]]; then
    if existing_wpid="$(pid_from_file "$WORKER_PID_FILE")"; then
        ok "GPU-1 Auto-Triage Worker is already running (PID $existing_wpid)."
    else
        nohup python3 -B "$HUB_DIR/triage_worker.py" >> "$WORKER_LOG" 2>&1 &
        wpid=$!
        printf '%s\n' "$wpid" > "$WORKER_PID_FILE"
        sleep 0.5
        if kill -0 "$wpid" 2>/dev/null; then
            ok "GPU-1 Auto-Triage Worker is LIVE! (PID $wpid)"
        else
            err "GPU-1 Auto-Triage Worker exited unexpectedly:"
            tail -n 25 "$WORKER_LOG" >&2 || true
            rm -f "$WORKER_PID_FILE"
            exit 1
        fi
    fi
else
    info "Skipped GPU-1 Auto-Triage Worker (--no-worker)."
fi

printf '\n%s==================== HUB IS RUNNING ====================%s\n' "$C_BOLD$C_GREEN" "$C_RESET"
printf '  Admin Dashboard : %s%s/%s\n' "$C_BOLD" "$(admin_local_url)" "$C_RESET"
printf '  Admin Token     : %s%s%s\n' "$C_YELLOW" "$TESTER_HUB_ADMIN_TOKEN" "$C_RESET"
printf '  PS5 Ingest      : %s/v1/*  (localhost only — expose via Cloudflare Tunnel)\n' "$(ingest_local_url)"
printf '  Public URL      : %s\n' "$TESTER_HUB_PUBLIC_URL"
printf '  Server Log      : %s\n' "$SERVER_LOG"
printf '  Triage Log      : %s\n' "$WORKER_LOG"
printf '%s========================================================%s\n\n' "$C_BOLD$C_GREEN" "$C_RESET"
printf 'Tip: Check health anytime with %s%s/06_status_and_stop.sh status%s\n' \
    "$C_CYAN" "$HUB_SCRIPT_DIR" "$C_RESET"
