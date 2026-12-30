#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Interactive 2-minute first-time setup wizard for Mariachii Closed Dev-Tester Hub.

set -euo pipefail
# shellcheck source=_common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

printf '%s============================================================%s\n' "$C_BOLD$C_CYAN" "$C_RESET"
printf '%s  Mariachii Closed Dev-Tester Hub — First-Time Setup Wizard %s\n' "$C_BOLD$C_CYAN" "$C_RESET"
printf '%s============================================================%s\n' "$C_BOLD$C_CYAN" "$C_RESET"
printf 'This wizard stores your private config outside git at:\n  %s%s%s\n\n' "$C_BOLD" "$HUB_ENV_FILE" "$C_RESET"

# 1. Prerequisite check
step "Step 1/5: Checking prerequisites"
if check_python_deps; then
    ok "Python 3 + aiohttp + Pillow + numpy + stdlib zstd are ready."
else
    err "Missing Python dependencies shown above."
    printf 'Install them on Arch/CachyOS with:\n  sudo pacman -S python-aiohttp python-pillow python-numpy\n'
    exit 1
fi

if command -v openssl >/dev/null 2>&1; then
    ok "openssl found (for admin token generation)."
else
    warn "openssl not found; will generate admin token using Python secrets."
fi

TS_IP="$(detect_tailscale_ip)"
if [[ -n "$TS_IP" ]]; then
    ok "Tailscale is active (this PC's Tailscale IPv4: $TS_IP)."
else
    warn "Tailscale not detected or not logged in. You can still bind Admin WebUI to 127.0.0.1."
fi

if command -v cloudflared >/dev/null 2>&1; then
    ok "cloudflared is installed ($(cloudflared --version 2>/dev/null | head -n1))."
else
    warn "cloudflared is NOT installed yet (needed for Step 3 to accept PS5 uploads from the internet)."
    if command -v pacman >/dev/null 2>&1; then
        printf '  Install command for Arch/CachyOS: %ssudo pacman -S cloudflared%s\n' "$C_BOLD" "$C_RESET"
        read -r -p "Install cloudflared right now with pacman? [y/N]: " install_cf
        if [[ "${install_cf,,}" == "y" || "${install_cf,,}" == "yes" ]]; then
            sudo pacman -S --needed cloudflared
            ok "cloudflared installed!"
        else
            info "Skipped for now — you can install it anytime before running 03_start_tunnel.sh."
        fi
    else
        printf '  Download cloudflared: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/\n'
    fi
fi

REPLAY_BIN="$REPO_ROOT/build-host/mariachii-replay"
if [[ -x "$REPLAY_BIN" ]]; then
    ok "GPU-1 replayer found: $REPLAY_BIN"
else
    warn "GPU-1 replayer not yet built at $REPLAY_BIN (auto-triage for .mframe/.mseq needs it)."
    printf '  You can build it anytime with:\n  %sflock /tmp/mariachii_heavy.lock cmake -S host -B build-host -G Ninja && flock /tmp/mariachii_heavy.lock cmake --build build-host -j4 --target mariachii-replay%s\n' \
        "$C_DIM" "$C_RESET"
fi

# Load existing values as defaults if re-running wizard
cur_data_dir="$(detect_default_data_dir)"
cur_qa_dir="$(detect_default_qa_dir)"
cur_max_gb="80"
cur_admin_host="${TS_IP:-127.0.0.1}"
cur_admin_port="8788"
cur_ingest_port="8787"
cur_admin_token=""
cur_public_url=""
cur_min_rev=""

if [[ -f "$HUB_ENV_FILE" ]]; then
    info "Existing config found — pressing Enter keeps your current values."
    set -a
    # shellcheck source=/dev/null
    source "$HUB_ENV_FILE"
    set +a
    cur_data_dir="${TESTER_HUB_DATA_DIR:-$cur_data_dir}"
    cur_qa_dir="${MARIACHII_QA_DIR:-$cur_qa_dir}"
    cur_max_gb="${TESTER_HUB_MAX_GB:-$cur_max_gb}"
    cur_admin_host="${TESTER_HUB_ADMIN_HOST:-$cur_admin_host}"
    cur_admin_port="${TESTER_HUB_ADMIN_PORT:-$cur_admin_port}"
    cur_ingest_port="${TESTER_HUB_INGEST_PORT:-$cur_ingest_port}"
    cur_admin_token="${TESTER_HUB_ADMIN_TOKEN:-}"
    cur_public_url="${TESTER_HUB_PUBLIC_URL:-}"
    cur_min_rev="${TESTER_HUB_MIN_GIT_REV:-}"
fi

# 2. Storage paths
step "Step 2/5: HDD Storage & Disk Quota"
printf 'Captures (.mframe/.mseq/.mcrash + screenshots) are best stored on a large HDD.\n'
read -r -p "Data directory [$cur_data_dir]: " ans
data_dir="${ans:-$cur_data_dir}"

read -r -p "Max disk quota in GiB before new uploads are refused [$cur_max_gb]: " ans
max_gb="${ans:-$cur_max_gb}"

read -r -p "Golden Bank QA directory [$cur_qa_dir]: " ans
qa_dir="${ans:-$cur_qa_dir}"

# 3. Private Admin Dashboard Binding (Tailscale vs localhost)
step "Step 3/5: Private Admin WebUI Binding"
if [[ -n "$TS_IP" ]]; then
    printf 'Where should your private Admin Dashboard listen?\n'
    printf '  [1] Tailscale IP (%s) — open from this PC, laptop, or phone on Tailscale (Recommended)\n' "$TS_IP"
    printf '  [2] 127.0.0.1 — this PC only\n'
    printf '  [3] Custom IP (current: %s)\n' "$cur_admin_host"
    default_choice="1"
    [[ "$cur_admin_host" == "127.0.0.1" ]] && default_choice="2"
    read -r -p "Choose [1/2/3] (default $default_choice): " choice
    choice="${choice:-$default_choice}"
    case "$choice" in
        1) admin_host="$TS_IP" ;;
        2) admin_host="127.0.0.1" ;;
        3)
            read -r -p "Enter Admin bind IP [$cur_admin_host]: " ans
            admin_host="${ans:-$cur_admin_host}"
            ;;
        *) admin_host="$TS_IP" ;;
    esac
else
    read -r -p "Admin Dashboard bind IP [$cur_admin_host]: " ans
    admin_host="${ans:-$cur_admin_host}"
fi

read -r -p "Admin WebUI port [$cur_admin_port]: " ans
admin_port="${ans:-$cur_admin_port}"

read -r -p "PS5 Ingest local port (127.0.0.1 only, for Cloudflare Tunnel) [$cur_ingest_port]: " ans
ingest_port="${ans:-$cur_ingest_port}"

# 4. Admin Token & Public Ingest URL
step "Step 4/5: Security Token & Public PS5 Ingest URL"
if [[ -n "$cur_admin_token" && "$cur_admin_token" != "replace-with-random-secret-token" ]]; then
    read -r -p "Keep your existing Admin Dashboard login token? [Y/n]: " keep_tok
    if [[ "${keep_tok,,}" == "n" || "${keep_tok,,}" == "no" ]]; then
        cur_admin_token=""
    fi
fi
if [[ -z "$cur_admin_token" || "$cur_admin_token" == "replace-with-random-secret-token" ]]; then
    admin_token="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
    ok "Generated a fresh 256-bit Admin Dashboard login token."
else
    admin_token="$cur_admin_token"
fi

printf '\nWhat public HTTPS URL will PS5 testers connect to via Cloudflare Tunnel?\n'
printf '  • If you have a domain on Cloudflare, enter e.g.: https://ingest.yourdomain.com\n'
printf '  • If you want to test right now with a free temporary Quick Tunnel (no domain),\n'
printf '    just press Enter — script 03_start_tunnel.sh --quick will fill it in automatically!\n'
default_url="${cur_public_url:-https://ingest.example.invalid}"
read -r -p "Public HTTPS ingest URL [$default_url]: " ans
public_url="${ans:-$default_url}"
public_url="${public_url%/}"

read -r -p "Optional minimum git revision required from testers (leave blank to allow any) [$cur_min_rev]: " ans
min_rev="${ans:-$cur_min_rev}"

# 5. Write config & directories
step "Step 5/5: Saving configuration & creating folders"
check_hub_volume "$data_dir"
mkdir -p "$HUB_CONFIG_DIR" "$data_dir" "$data_dir/run" "$qa_dir"
chmod 700 "$HUB_CONFIG_DIR"

python3 - "$HUB_ENV_FILE" \
    "$data_dir" "$qa_dir" "$max_gb" \
    "127.0.0.1" "$ingest_port" \
    "$admin_host" "$admin_port" \
    "$admin_token" "120" "$min_rev" "$public_url" "" <<'PY'
from pathlib import Path
import shlex, sys

env_path = Path(sys.argv[1])
keys = [
    ("TESTER_HUB_DATA_DIR", sys.argv[2]),
    ("MARIACHII_QA_DIR", sys.argv[3]),
    ("TESTER_HUB_MAX_GB", sys.argv[4]),
    ("TESTER_HUB_INGEST_HOST", sys.argv[5]),
    ("TESTER_HUB_INGEST_PORT", sys.argv[6]),
    ("TESTER_HUB_ADMIN_HOST", sys.argv[7]),
    ("TESTER_HUB_ADMIN_PORT", sys.argv[8]),
    ("TESTER_HUB_ADMIN_TOKEN", sys.argv[9]),
    ("TESTER_HUB_RATE_LIMIT_RPM", sys.argv[10]),
    ("TESTER_HUB_MIN_GIT_REV", sys.argv[11]),
    ("TESTER_HUB_PUBLIC_URL", sys.argv[12]),
    ("TESTER_HUB_FALLBACK_IP", sys.argv[13]),
]
lines = [
    "# Mariachii Closed Dev-Tester Hub — Private Runtime Configuration",
    "# Keep this file chmod 600 and outside git.",
    "",
]
for k, v in keys:
    lines.append(f"{k}={shlex.quote(v)}")
env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
chmod 600 "$HUB_ENV_FILE"

ok "Saved private config (chmod 600): $HUB_ENV_FILE"
ok "Ready data directory: $data_dir"

printf '\n%s==================== SETUP COMPLETE! ====================%s\n' "$C_BOLD$C_GREEN" "$C_RESET"
printf '  Admin Dashboard URL : %shttp://%s:%s/%s\n' "$C_BOLD" "$admin_host" "$admin_port" "$C_RESET"
printf '  Admin Login Token   : %s%s%s\n' "$C_YELLOW" "$admin_token" "$C_RESET"
printf '  PS5 Ingest (local)  : http://127.0.0.1:%s/v1/*\n' "$ingest_port"
printf '  Public Ingest URL   : %s\n' "$public_url"
printf '  Data Directory      : %s (quota %s GiB)\n' "$data_dir" "$max_gb"
printf '%s=========================================================%s\n\n' "$C_BOLD$C_GREEN" "$C_RESET"

printf '%sNext steps:%s\n' "$C_BOLD" "$C_RESET"
printf '  1. Start Server + GPU-1 Triage Worker:\n     %s%s/02_start_hub.sh%s\n' "$C_CYAN" "$HUB_SCRIPT_DIR" "$C_RESET"
printf '  2. Expose PS5 /v1/* via Cloudflare Tunnel:\n     %s%s/03_start_tunnel.sh --quick%s  (zero-domain instant test)\n     %s%s/03_start_tunnel.sh --setup-named%s  (permanent custom domain)\n' \
    "$C_CYAN" "$HUB_SCRIPT_DIR" "$C_RESET" "$C_CYAN" "$HUB_SCRIPT_DIR" "$C_RESET"
printf '  3. Mint your first tester key & tester.ini:\n     %s%s/04_manage_testers.sh mint alice%s\n\n' "$C_CYAN" "$HUB_SCRIPT_DIR" "$C_RESET"
