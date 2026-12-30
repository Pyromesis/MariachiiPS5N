#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Check status, inspect logs, restart, or cleanly stop the Mariachii Dev-Tester Hub.

set -euo pipefail
# shellcheck source=_common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

usage() {
    cat <<EOF
Usage: $(basename "$0") [status | stop | restart | logs [server|triage|tunnel]]

Commands:
  status                 Show live PIDs, listener health, DB stats, disk quota, and URLs (default)
  stop                   Cleanly stop server, GPU-1 triage worker, and cloudflared tunnel
  restart                Cleanly stop and restart server + GPU-1 triage worker
  logs [component]       Follow logs for 'server' (default), 'triage', or 'tunnel'
EOF
}

load_hub_env

stop_pidfile() {
    local label="$1"
    local pidfile="$2"
    if pid="$(pid_from_file "$pidfile")"; then
        info "Stopping $label (PID $pid)..."
        kill "$pid" 2>/dev/null || true
        for _ in $(seq 1 25); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.2
        done
        if kill -0 "$pid" 2>/dev/null; then
            warn "$label did not exit on SIGTERM; sending SIGKILL..."
            kill -9 "$pid" 2>/dev/null || true
        fi
        rm -f "$pidfile"
        ok "Stopped $label."
    else
        rm -f "$pidfile"
        info "$label is not running."
    fi
}

cmd_status() {
    printf '%s================ Mariachii Dev-Tester Hub Status ================%s\n' "$C_BOLD$C_CYAN" "$C_RESET"
    for item in "Server:$HUB_RUN_DIR/server.pid" "GPU-1 Triage Worker:$HUB_RUN_DIR/triage_worker.pid" "Cloudflare Tunnel:$HUB_RUN_DIR/cloudflared.pid"; do
        label="${item%%:*}"
        pfile="${item#*:}"
        if pid="$(pid_from_file "$pfile")"; then
            printf '  %-22s : %sRUNNING%s (PID %s)\n' "$label" "$C_GREEN$C_BOLD" "$C_RESET" "$pid"
        else
            printf '  %-22s : %sSTOPPED%s\n' "$label" "$C_YELLOW" "$C_RESET"
        fi
    done

    printf '\n  Admin Dashboard URL    : %s%s/%s\n' "$C_BOLD" "$(admin_local_url)" "$C_RESET"
    printf '  PS5 Ingest (local)     : %s/v1/*\n' "$(ingest_local_url)"
    printf '  Public PS5 URL         : %s\n' "$TESTER_HUB_PUBLIC_URL"
    printf '  Data Directory         : %s (Quota: %s GiB)\n' "$TESTER_HUB_DATA_DIR" "$TESTER_HUB_MAX_GB"
    printf '  Host MemAvailable      : %s MiB\n' "$(mem_available_mib)"

    if wait_for_port "$TESTER_HUB_ADMIN_HOST" "$TESTER_HUB_ADMIN_PORT" 1; then
        printf '\n%sLive Hub Metrics:%s\n' "$C_BOLD" "$C_RESET"
        python3 - "$(admin_local_url)" "$TESTER_HUB_ADMIN_TOKEN" <<'PY' || true
import json, sys, urllib.request

base, token = sys.argv[1], sys.argv[2]
headers = {"Authorization": f"Bearer {token}"}
try:
    with urllib.request.urlopen(urllib.request.Request(f"{base}/admin/api/summary", headers=headers), timeout=5) as r:
        s = json.loads(r.read().decode()).get("summary", {})
    with urllib.request.urlopen(urllib.request.Request(f"{base}/admin/api/settings", headers=headers), timeout=5) as r:
        st = json.loads(r.read().decode())
    used_gb = (s.get("used_bytes", 0) or 0) / (1024 ** 3)
    max_gb = (s.get("max_bytes", 0) or 0) / (1024 ** 3)
    print(f"  Bug Reports     : {s.get('reports_total', 0)} (unvetted: {s.get('reports_unvetted', 0)}, triage queued: {s.get('triage_queued', 0)})")
    print(f"  Crash Reports   : {s.get('crashes_total', 0)} (clusters: {s.get('clusters_total', 0)})")
    print(f"  Vetted AI Queue : {s.get('ai_queue_pending', 0)} pending")
    print(f"  Online Now      : {s.get('connected_count', 0)} (registered active: {s.get('testers_active', 0)})")
    print(f"  Min Git Rev     : {st.get('min_git_rev') or '(none — any build allowed)'}")
    print(f"  Disk Usage      : {used_gb:.2f} GiB / {max_gb:.1f} GiB")
except Exception as e:
    print(f"  (Could not query admin summary: {e})")
PY
    fi
    printf '%s=================================================================%s\n' "$C_BOLD$C_CYAN" "$C_RESET"
}

cmd_stop() {
    step "Stopping Mariachii Dev-Tester Hub"
    stop_pidfile "Cloudflare Tunnel" "$HUB_RUN_DIR/cloudflared.pid"
    stop_pidfile "GPU-1 Triage Worker" "$HUB_RUN_DIR/triage_worker.pid"
    stop_pidfile "Server" "$HUB_RUN_DIR/server.pid"
}

cmd_logs() {
    local which="${1:-server}"
    local logfile=""
    case "$which" in
        server) logfile="$HUB_RUN_DIR/server.log" ;;
        triage|worker) logfile="$HUB_RUN_DIR/triage_worker.log" ;;
        tunnel|cloudflared) logfile="$HUB_RUN_DIR/cloudflared.log" ;;
        *) err "Unknown log target '$which' (use: server, triage, tunnel)"; exit 2 ;;
    esac
    if [[ ! -f "$logfile" ]]; then
        warn "Log file does not exist yet: $logfile"
        exit 0
    fi
    info "Following $logfile (Ctrl-C to exit)..."
    exec tail -n 50 -f "$logfile"
}

cmd="${1:-status}"
shift || true

case "$cmd" in
    status)  cmd_status ;;
    stop)    cmd_stop ;;
    restart)
        step "Restarting Mariachii Dev-Tester Hub (preserving Cloudflare Tunnel)"
        stop_pidfile "GPU-1 Triage Worker" "$HUB_RUN_DIR/triage_worker.pid"
        stop_pidfile "Server" "$HUB_RUN_DIR/server.pid"
        "$HUB_SCRIPT_DIR/02_start_hub.sh"
        ;;
    logs)    cmd_logs "$@" ;;
    -h|--help) usage ;;
    *) err "Unknown command: $cmd"; usage; exit 2 ;;
esac
