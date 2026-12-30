#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Shared helpers for the Mariachii Closed Dev-Tester Hub scripts.

set -euo pipefail

HUB_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HUB_DIR="$(cd -- "$HUB_SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd -- "$HUB_DIR/../.." && pwd)"
HUB_CONFIG_DIR="${MARIACHII_HUB_CONFIG_DIR:-$HOME/.config/mariachii-tester-hub}"
HUB_ENV_FILE="${MARIACHII_HUB_ENV:-$HUB_CONFIG_DIR/hub.env}"
CLOUDFLARED_CFG_FILE="${MARIACHII_CLOUDFLARED_CFG:-$HOME/.cloudflared/mariachii-hub.yml}"

if [[ -t 1 ]]; then
    C_BOLD=$'\033[1m'
    C_DIM=$'\033[2m'
    C_RED=$'\033[31m'
    C_GREEN=$'\033[32m'
    C_YELLOW=$'\033[33m'
    C_BLUE=$'\033[34m'
    C_CYAN=$'\033[36m'
    C_RESET=$'\033[0m'
else
    C_BOLD="" C_DIM="" C_RED="" C_GREEN="" C_YELLOW="" C_BLUE="" C_CYAN="" C_RESET=""
fi

info()  { printf '%s[INFO]%s %s\n'  "$C_CYAN"   "$C_RESET" "$*"; }
ok()    { printf '%s[ OK ]%s %s\n'  "$C_GREEN"  "$C_RESET" "$*"; }
warn()  { printf '%s[WARN]%s %s\n'  "$C_YELLOW" "$C_RESET" "$*" >&2; }
err()   { printf '%s[ERR ]%s %s\n'  "$C_RED"    "$C_RESET" "$*" >&2; }
step()  { printf '\n%s==> %s%s\n'   "$C_BOLD$C_BLUE" "$*" "$C_RESET"; }

mem_available_mib() {
    awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 0
}

detect_tailscale_ip() {
    if command -v tailscale >/dev/null 2>&1; then
        tailscale ip -4 2>/dev/null | head -n 1 || true
    fi
}

detect_default_data_dir() {
    printf '%s\n' "/mnt/hdd/mariachii-tester-hub"
}

check_hub_volume() {
    python3 -B - "$HUB_DIR" "$1" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from db import require_data_mount
try:
    require_data_mount(Path(sys.argv[2]))
except OSError as exc:
    raise SystemExit(str(exc)) from exc
PY
}

detect_default_qa_dir() {
    if [[ -n "${MARIACHII_QA_DIR:-}" ]]; then
        printf '%s\n' "$MARIACHII_QA_DIR"
    else
        printf '%s\n' "$HOME/.local/share/mariachii-qa"
    fi
}

check_python_deps() {
    python3 -c '
import sys
missing = []
for mod in ("aiohttp", "PIL", "numpy"):
    try:
        __import__(mod)
    except Exception:
        missing.append(mod)
try:
    from compression import zstd  # noqa: F401
except Exception:
    missing.append("compression.zstd (Python 3.14+)")
if missing:
    print("MISSING: " + ", ".join(missing))
    sys.exit(1)
'
}

load_hub_env() {
    if [[ ! -f "$HUB_ENV_FILE" ]]; then
        err "Configuration file not found: $HUB_ENV_FILE"
        printf 'Run the first-time setup wizard first:\n  %s%s/01_setup_wizard.sh%s\n' \
            "$C_BOLD" "$HUB_SCRIPT_DIR" "$C_RESET" >&2
        return 1
    fi
    set -a
    # shellcheck source=/dev/null
    source "$HUB_ENV_FILE"
    set +a

    export TESTER_HUB_DATA_DIR="${TESTER_HUB_DATA_DIR:-$(detect_default_data_dir)}"
    export MARIACHII_QA_DIR="${MARIACHII_QA_DIR:-$(detect_default_qa_dir)}"
    export TESTER_HUB_MAX_GB="${TESTER_HUB_MAX_GB:-80}"
    export TESTER_HUB_INGEST_HOST="${TESTER_HUB_INGEST_HOST:-127.0.0.1}"
    export TESTER_HUB_INGEST_PORT="${TESTER_HUB_INGEST_PORT:-8787}"
    export TESTER_HUB_ADMIN_HOST="${TESTER_HUB_ADMIN_HOST:-127.0.0.1}"
    export TESTER_HUB_ADMIN_PORT="${TESTER_HUB_ADMIN_PORT:-8788}"
    export TESTER_HUB_ADMIN_TOKEN="${TESTER_HUB_ADMIN_TOKEN:-}"
    export TESTER_HUB_RATE_LIMIT_RPM="${TESTER_HUB_RATE_LIMIT_RPM:-120}"
    export TESTER_HUB_MIN_GIT_REV="${TESTER_HUB_MIN_GIT_REV:-}"
    export TESTER_HUB_PUBLIC_URL="${TESTER_HUB_PUBLIC_URL:-https://ingest.example.invalid}"
    export TESTER_HUB_FALLBACK_IP="${TESTER_HUB_FALLBACK_IP:-}"

    HUB_RUN_DIR="$TESTER_HUB_DATA_DIR/run"
}

admin_local_url() {
    local host="${TESTER_HUB_ADMIN_HOST:-127.0.0.1}"
    if [[ "$host" == "0.0.0.0" || "$host" == "::" ]]; then
        host="127.0.0.1"
    fi
    printf 'http://%s:%s\n' "$host" "${TESTER_HUB_ADMIN_PORT:-8788}"
}

ingest_local_url() {
    local host="${TESTER_HUB_INGEST_HOST:-127.0.0.1}"
    if [[ "$host" == "0.0.0.0" || "$host" == "::" ]]; then
        host="127.0.0.1"
    fi
    printf 'http://%s:%s\n' "$host" "${TESTER_HUB_INGEST_PORT:-8787}"
}

pid_from_file() {
    local pidfile="$1"
    if [[ -f "$pidfile" ]]; then
        local pid
        pid="$(tr -dc '0-9' < "$pidfile" || true)"
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            printf '%s\n' "$pid"
            return 0
        fi
    fi
    return 1
}

wait_for_port() {
    local host="$1"
    local port="$2"
    local timeout_s="${3:-15}"
    python3 - "$host" "$port" "$timeout_s" <<'PY'
import socket, sys, time
host = sys.argv[1]
if host in ("0.0.0.0", "::", ""):
    host = "127.0.0.1"
port = int(sys.argv[2])
deadline = time.monotonic() + float(sys.argv[3])
while time.monotonic() < deadline:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            sys.exit(0)
    except OSError:
        time.sleep(0.2)
sys.exit(1)
PY
}

upsert_env_key() {
    local file="$1"
    local key="$2"
    local val="$3"
    python3 - "$file" "$key" "$val" <<'PY'
from pathlib import Path
import shlex, sys

path = Path(sys.argv[1])
key = sys.argv[2]
val = sys.argv[3]
quoted = shlex.quote(val)
lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
out = []
found = False
prefix = f"{key}="
for line in lines:
    if line.startswith(prefix):
        out.append(f"{key}={quoted}")
        found = True
    else:
        out.append(line)
if not found:
    out.append(f"{key}={quoted}")
path.write_text("\n".join(out) + "\n", encoding="utf-8")
PY
    chmod 600 "$file"
}
