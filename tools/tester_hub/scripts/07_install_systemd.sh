#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Optional 1-command systemd auto-start installer (user-level by default, no root needed!).

set -euo pipefail
# shellcheck source=_common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

MODE="install"
WITH_TUNNEL=0
for arg in "$@"; do
    case "$arg" in
        --dry-run)     MODE="dry-run" ;;
        --uninstall)   MODE="uninstall" ;;
        --with-tunnel) WITH_TUNNEL=1 ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "$0") [--dry-run] [--with-tunnel] [--uninstall]

Installs systemd --user services so the Mariachii Tester Hub (and GPU-1 Triage Worker)
automatically start on login/boot and restart on failure. No sudo required!

Options:
  --dry-run      Print the generated unit files without installing them
  --with-tunnel  Also install a systemd user service for your Permanent Cloudflare Named Tunnel
  --uninstall    Stop, disable, and remove the installed systemd user units
EOF
            exit 0
            ;;
        *) err "Unknown option: $arg"; exit 2 ;;
    esac
done

load_hub_env

UNIT_DIR="$HOME/.config/systemd/user"
HUB_UNIT="$UNIT_DIR/mariachii-tester-hub.service"
TRIAGE_UNIT="$UNIT_DIR/mariachii-triage-worker.service"
TUNNEL_UNIT="$UNIT_DIR/mariachii-cloudflared.service"

if [[ "$MODE" == "uninstall" ]]; then
    step "Removing systemd --user services"
    systemctl --user disable --now mariachii-cloudflared.service mariachii-triage-worker.service mariachii-tester-hub.service 2>/dev/null || true
    rm -f "$HUB_UNIT" "$TRIAGE_UNIT" "$TUNNEL_UNIT"
    systemctl --user daemon-reload
    ok "Uninstalled all Mariachii Tester Hub user services."
    exit 0
fi

PY_BIN="$(command -v python3)"
CF_BIN="$(command -v cloudflared || true)"

render_hub_unit() {
    cat <<EOF
[Unit]
Description=Mariachii Closed Dev-Tester Hub (Split Ingest + Admin Server)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${REPO_ROOT}
EnvironmentFile=${HUB_ENV_FILE}
ExecStart=${PY_BIN} -B ${HUB_DIR}/server.py
Restart=on-failure
RestartSec=3
NoNewPrivileges=yes
PrivateTmp=yes
MemoryMax=12G

[Install]
WantedBy=default.target
EOF
}

render_triage_unit() {
    cat <<EOF
[Unit]
Description=Mariachii Tester Hub GPU-1 Auto-Triage Worker
After=mariachii-tester-hub.service
Requires=mariachii-tester-hub.service

[Service]
Type=simple
WorkingDirectory=${REPO_ROOT}
EnvironmentFile=${HUB_ENV_FILE}
ExecStart=${PY_BIN} -B ${HUB_DIR}/triage_worker.py
Restart=on-failure
RestartSec=5
NoNewPrivileges=yes
PrivateTmp=yes
MemoryMax=12G

[Install]
WantedBy=default.target
EOF
}

render_tunnel_unit() {
    cat <<EOF
[Unit]
Description=Mariachii Tester Hub Cloudflare Tunnel (/v1/* only)
After=mariachii-tester-hub.service network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=${CF_BIN} tunnel --config ${CLOUDFLARED_CFG_FILE} run
Restart=on-failure
RestartSec=5
NoNewPrivileges=yes

[Install]
WantedBy=default.target
EOF
}

if [[ "$MODE" == "dry-run" ]]; then
    printf '=== %s ===\n' "$HUB_UNIT"
    render_hub_unit
    printf '\n=== %s ===\n' "$TRIAGE_UNIT"
    render_triage_unit
    if [[ "$WITH_TUNNEL" == "1" ]]; then
        printf '\n=== %s ===\n' "$TUNNEL_UNIT"
        render_tunnel_unit
    fi
    exit 0
fi

# Stop any manually launched instances first so ports don't collide
"$HUB_SCRIPT_DIR/06_status_and_stop.sh" stop >/dev/null 2>&1 || true

step "Installing systemd --user services"
mkdir -p "$UNIT_DIR"
render_hub_unit > "$HUB_UNIT"
render_triage_unit > "$TRIAGE_UNIT"
UNITS=("mariachii-tester-hub.service" "mariachii-triage-worker.service")

if [[ "$WITH_TUNNEL" == "1" ]]; then
    if [[ -z "$CF_BIN" || ! -f "$CLOUDFLARED_CFG_FILE" ]]; then
        err "--with-tunnel requires cloudflared and a permanent tunnel config at $CLOUDFLARED_CFG_FILE."
        printf 'Run %s/03_start_tunnel.sh --setup-named first.\n' "$HUB_SCRIPT_DIR" >&2
        exit 1
    fi
    render_tunnel_unit > "$TUNNEL_UNIT"
    UNITS+=("mariachii-cloudflared.service")
fi

systemctl --user daemon-reload
systemctl --user enable --now "${UNITS[@]}"
ok "Enabled and started: ${UNITS[*]}"

printf '\nUseful commands:\n'
printf '  Check status : %ssystemctl --user status mariachii-tester-hub mariachii-triage-worker%s\n' "$C_CYAN" "$C_RESET"
printf '  Follow logs  : %sjournalctl --user -u mariachii-tester-hub -f%s\n' "$C_CYAN" "$C_RESET"
printf '  Auto-start even before login (optional):\n'
printf '    %sloginctl enable-linger "$USER"%s\n' "$C_CYAN" "$C_RESET"
