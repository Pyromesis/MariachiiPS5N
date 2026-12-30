#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Expose ONLY PS5 /v1/* ingest endpoints safely via Cloudflare Tunnel.
# Supports both instant zero-domain Quick Tunnels (--quick) and Permanent Named Tunnels (--named / --setup-named).

set -euo pipefail
# shellcheck source=_common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

MODE="auto"
FOREGROUND=0
for arg in "$@"; do
    case "$arg" in
        --quick)       MODE="quick" ;;
        --named)       MODE="named" ;;
        --setup-named) MODE="setup-named" ;;
        --foreground|-f) FOREGROUND=1 ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "$0") [--quick | --named | --setup-named] [--foreground]

Safely connects Cloudflare Tunnel to your local PS5 Ingest listener (127.0.0.1:\$PORT).
Your private Admin Dashboard (port 8788) is NEVER exposed to Cloudflare.

Modes:
  --quick        Zero-domain instant HTTPS URL (https://<random>.trycloudflare.com).
                 Great for testing right now! Auto-updates hub.env and reloads server.
  --setup-named  Guided step-by-step setup for a PERMANENT custom domain
                 (e.g. https://ingest.yourdomain.com) with strict /v1/* path allowlist.
  --named        Start your already-configured permanent named tunnel ($CLOUDFLARED_CFG_FILE).
  (no flags)     Uses --named if $CLOUDFLARED_CFG_FILE exists, otherwise shows choices.
EOF
            exit 0
            ;;
        *) err "Unknown option: $arg"; exit 2 ;;
    esac
done

load_hub_env

if ! command -v cloudflared >/dev/null 2>&1; then
    err "cloudflared is not installed!"
    if command -v pacman >/dev/null 2>&1; then
        printf 'Install it on Arch/CachyOS with:\n  %ssudo pacman -S cloudflared%s\n' "$C_BOLD" "$C_RESET"
    else
        printf 'Download cloudflared from Cloudflare:\n  https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/\n'
    fi
    exit 1
fi

TUNNEL_PID_FILE="$HUB_RUN_DIR/cloudflared.pid"
TUNNEL_LOG="$HUB_RUN_DIR/cloudflared.log"

if [[ "$MODE" == "auto" ]]; then
    if [[ -f "$CLOUDFLARED_CFG_FILE" ]]; then
        MODE="named"
    else
        printf 'No permanent named tunnel config found at %s.\n' "$CLOUDFLARED_CFG_FILE"
        printf 'Choose how you want to expose PS5 /v1/*:\n'
        printf '  [1] Instant Zero-Domain Quick Tunnel (10 seconds, great for first test)\n'
        printf '  [2] Permanent Named Tunnel Setup (recommended for real testers — URL never changes)\n'
        read -r -p "Choose [1/2] (default 1): " pick
        case "${pick:-1}" in
            2) MODE="setup-named" ;;
            *) MODE="quick" ;;
        esac
    fi
fi

# Make sure ingest server is running first
if ! wait_for_port "$TESTER_HUB_INGEST_HOST" "$TESTER_HUB_INGEST_PORT" 1; then
    warn "Local ingest server ($TESTER_HUB_INGEST_HOST:$TESTER_HUB_INGEST_PORT) is not running yet."
    info "Starting Hub automatically via 02_start_hub.sh..."
    "$HUB_SCRIPT_DIR/02_start_hub.sh"
fi

if [[ "$MODE" == "setup-named" ]]; then
    step "Guided Permanent Cloudflare Named Tunnel Setup"
    printf 'You need a domain whose DNS is managed by Cloudflare (free Cloudflare account works!).\n\n'

    read -r -p "Tunnel name [mariachii-ingest]: " tname
    tname="${tname:-mariachii-ingest}"

    read -r -p "Public hostname for PS5 testers (e.g. ingest.yourdomain.com): " hostname
    hostname="${hostname#https://}"
    hostname="${hostname#http://}"
    hostname="${hostname%%/*}"
    if [[ -z "$hostname" || "$hostname" == "ingest.example.invalid" ]]; then
        err "Please enter a real hostname you own on Cloudflare."
        exit 1
    fi

    if [[ ! -f "$HOME/.cloudflared/cert.pem" ]]; then
        step "1/3: Logging into Cloudflare (browser window will open)"
        cloudflared tunnel login
    else
        ok "Found existing Cloudflare certificate ($HOME/.cloudflared/cert.pem)."
    fi

    step "2/3: Creating tunnel '$tname' (or reusing existing)"
    tid="$(cloudflared tunnel list -o json 2>/dev/null | python3 -c '
import json, sys
name = sys.argv[1]
try:
    items = json.load(sys.stdin) or []
except Exception:
    items = []
for item in items:
    deleted = (item.get("deleted_at") or "").strip()
    is_deleted = bool(deleted) and not deleted.startswith("0001-01-01T00:00:00")
    if item.get("name") == name and not is_deleted:
        print(item.get("id", ""))
        break
' "$tname" || true)"

    if [[ -z "$tid" ]]; then
        cloudflared tunnel create "$tname"
        tid="$(cloudflared tunnel list -o json 2>/dev/null | python3 -c '
import json, sys
name = sys.argv[1]
for item in json.load(sys.stdin) or []:
    deleted = (item.get("deleted_at") or "").strip()
    is_deleted = bool(deleted) and not deleted.startswith("0001-01-01T00:00:00")
    if item.get("name") == name and not is_deleted:
        print(item.get("id", ""))
        break
' "$tname")"
    else
        ok "Reusing existing tunnel '$tname' (UUID: $tid)."
    fi

    if [[ -z "$tid" ]]; then
        err "Could not determine tunnel UUID."
        exit 1
    fi

    cred_file="$HOME/.cloudflared/${tid}.json"
    if [[ ! -f "$cred_file" ]]; then
        err "Expected credentials file not found: $cred_file"
        exit 1
    fi

    step "3/3: Routing DNS ($hostname) & writing hardened /v1/*-only config"
    cloudflared tunnel route dns "$tname" "$hostname"

    mkdir -p "$(dirname "$CLOUDFLARED_CFG_FILE")"
    cat > "$CLOUDFLARED_CFG_FILE" <<EOF
# Mariachii Closed Dev-Tester Hub — Hardened Cloudflare Tunnel Config
# Routes ONLY PS5 /v1/* ingest endpoints to local ingest port and rejects everything else with 404.
tunnel: ${tid}
credentials-file: ${cred_file}

ingress:
  - hostname: ${hostname}
    path: ^/v1/(handshake|crashes|reports(/.*)?)$
    service: http://${TESTER_HUB_INGEST_HOST}:${TESTER_HUB_INGEST_PORT}
  - service: http_status:404
EOF
    chmod 600 "$CLOUDFLARED_CFG_FILE"
    ok "Wrote hardened tunnel config: $CLOUDFLARED_CFG_FILE"

    upsert_env_key "$HUB_ENV_FILE" "TESTER_HUB_PUBLIC_URL" "https://${hostname}"
    ok "Updated TESTER_HUB_PUBLIC_URL=https://${hostname} in $HUB_ENV_FILE"

    info "Reloading Hub server so downloaded tester.ini files use https://${hostname}..."
    "$HUB_SCRIPT_DIR/06_status_and_stop.sh" restart
    MODE="named"
fi

# Stop any previous tunnel started by this script
if old_pid="$(pid_from_file "$TUNNEL_PID_FILE")"; then
    info "Stopping previous cloudflared tunnel (PID $old_pid)..."
    kill "$old_pid" 2>/dev/null || true
    sleep 1
    rm -f "$TUNNEL_PID_FILE"
fi

if [[ "$MODE" == "named" ]]; then
    if [[ ! -f "$CLOUDFLARED_CFG_FILE" ]]; then
        err "Tunnel config not found: $CLOUDFLARED_CFG_FILE"
        printf 'Run: %s%s/03_start_tunnel.sh --setup-named%s\n' "$C_CYAN" "$HUB_SCRIPT_DIR" "$C_RESET"
        exit 1
    fi
    step "Starting Permanent Cloudflare Named Tunnel"
    if [[ "$FOREGROUND" == "1" ]]; then
        exec cloudflared tunnel --config "$CLOUDFLARED_CFG_FILE" run
    fi
    : > "$TUNNEL_LOG"
    nohup cloudflared tunnel --config "$CLOUDFLARED_CFG_FILE" run >> "$TUNNEL_LOG" 2>&1 &
    tpid=$!
    printf '%s\n' "$tpid" > "$TUNNEL_PID_FILE"
    sleep 2
    if kill -0 "$tpid" 2>/dev/null; then
        ok "Permanent Cloudflare Tunnel is RUNNING (PID $tpid)!"
        printf '  Public PS5 URL : %s%s%s\n' "$C_BOLD$C_GREEN" "$TESTER_HUB_PUBLIC_URL" "$C_RESET"
        printf '  Tunnel Log     : %s\n' "$TUNNEL_LOG"
    else
        err "cloudflared exited early:"
        tail -n 30 "$TUNNEL_LOG" >&2 || true
        rm -f "$TUNNEL_PID_FILE"
        exit 1
    fi
    exit 0
fi

# Quick Tunnel mode
step "Starting Zero-Domain Cloudflare Quick Tunnel"
info "Reminder: server.py on 127.0.0.1:${TESTER_HUB_INGEST_PORT} ALREADY blocks everything except /v1/* with 404!"
: > "$TUNNEL_LOG"
nohup cloudflared tunnel --no-autoupdate --url "http://${TESTER_HUB_INGEST_HOST}:${TESTER_HUB_INGEST_PORT}" >> "$TUNNEL_LOG" 2>&1 &
tpid=$!
printf '%s\n' "$tpid" > "$TUNNEL_PID_FILE"

quick_url=""
for _ in $(seq 1 40); do
    if ! kill -0 "$tpid" 2>/dev/null; then
        err "cloudflared Quick Tunnel exited unexpectedly:"
        tail -n 30 "$TUNNEL_LOG" >&2 || true
        rm -f "$TUNNEL_PID_FILE"
        exit 1
    fi
    quick_url="$(grep -oE 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" | head -n1 || true)"
    if [[ -n "$quick_url" ]]; then
        break
    fi
    sleep 0.5
done

if [[ -z "$quick_url" ]]; then
    err "Timed out waiting for trycloudflare.com URL. Check log: $TUNNEL_LOG"
    exit 1
fi

ok "Quick Tunnel is LIVE (PID $tpid)!"
printf '\n  %sTemporary Public PS5 URL:%s %s%s%s\n\n' "$C_BOLD" "$C_RESET" "$C_BOLD$C_GREEN" "$quick_url" "$C_RESET"

upsert_env_key "$HUB_ENV_FILE" "TESTER_HUB_PUBLIC_URL" "$quick_url"
ok "Updated TESTER_HUB_PUBLIC_URL in $HUB_ENV_FILE"

# Restart just server.py so freshly downloaded tester.ini files contain the live Quick Tunnel URL
if srv_pid="$(pid_from_file "$HUB_RUN_DIR/server.pid")"; then
    info "Restarting server.py so downloaded tester.ini files contain $quick_url..."
    kill "$srv_pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
        kill -0 "$srv_pid" 2>/dev/null || break
        sleep 0.2
    done
    rm -f "$HUB_RUN_DIR/server.pid"
    "$HUB_SCRIPT_DIR/02_start_hub.sh" --no-worker >/dev/null
    ok "Server reloaded with Quick Tunnel URL!"
fi

printf 'Note: Quick Tunnel URLs change if restarted. For real testers, run:\n  %s%s/03_start_tunnel.sh --setup-named%s\n' \
    "$C_CYAN" "$HUB_SCRIPT_DIR" "$C_RESET"
