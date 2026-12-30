#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Friendly all-in-one interactive launcher for the Mariachii Closed Dev-Tester Hub.

set -euo pipefail
# shellcheck source=_common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

pause_prompt() {
    printf '\n'
    read -r -p "Press Enter to return to menu..." _
}

while true; do
    clear 2>/dev/null || true
    branch="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "unknown")"
    rev="$(git -C "$REPO_ROOT" rev-parse --short=10 HEAD 2>/dev/null || echo "unknown")"

    printf '%s================================================================%s\n' "$C_BOLD$C_CYAN" "$C_RESET"
    printf '%s       Mariachii Closed Dev-Tester Hub — Control Center         %s\n' "$C_BOLD$C_CYAN" "$C_RESET"
    printf '%s================================================================%s\n' "$C_BOLD$C_CYAN" "$C_RESET"
    printf '  Repo   : %s (%s @ %s)\n' "$REPO_ROOT" "$branch" "$rev"
    if [[ -f "$HUB_ENV_FILE" ]]; then
        printf '  Config : %s%s (ready)%s\n' "$C_GREEN" "$HUB_ENV_FILE" "$C_RESET"
    else
        printf '  Config : %sNot configured yet — pick [1] first!%s\n' "$C_YELLOW" "$C_RESET"
    fi
    printf '%s----------------------------------------------------------------%s\n' "$C_DIM" "$C_RESET"
    printf '  %s[1]%s First-Time Setup Wizard (HDD path, Tailscale IP, Admin Token)\n' "$C_BOLD" "$C_RESET"
    printf '  %s[2]%s Start Hub Server + GPU-1 Auto-Triage Worker\n' "$C_BOLD" "$C_RESET"
    printf '  %s[3]%s Start Cloudflare Tunnel (Quick Test OR Permanent Domain)\n' "$C_BOLD" "$C_RESET"
    printf '  %s[4]%s Manage Testers (Mint Key / tester.ini / Revoke / Self-Test)\n' "$C_BOLD" "$C_RESET"
    printf '  %s[5]%s Build PS5 Dev-Tester eboot.bin (+ optional shareable .zip)\n' "$C_BOLD" "$C_RESET"
    printf '  %s[6]%s Show Live Status, URLs, Token & Disk Usage\n' "$C_BOLD" "$C_RESET"
    printf '  %s[7]%s View Live Logs (server / triage / tunnel)\n' "$C_BOLD" "$C_RESET"
    printf '  %s[8]%s AI Fix Queue (List / Copy Next Vetted Ticket Prompt)\n' "$C_BOLD" "$C_RESET"
    printf '  %s[9]%s Install Auto-Start on Boot (systemd --user)\n' "$C_BOLD" "$C_RESET"
    printf '  %s[0]%s Stop Everything Cleanly\n' "$C_BOLD" "$C_RESET"
    printf '  %s[q]%s Quit\n' "$C_BOLD" "$C_RESET"
    printf '%s----------------------------------------------------------------%s\n' "$C_DIM" "$C_RESET"

    read -r -p "Select an option: " choice
    printf '\n'
    case "$choice" in
        1) "$HUB_SCRIPT_DIR/01_setup_wizard.sh" || true; pause_prompt ;;
        2) "$HUB_SCRIPT_DIR/02_start_hub.sh" || true; pause_prompt ;;
        3) "$HUB_SCRIPT_DIR/03_start_tunnel.sh" || true; pause_prompt ;;
        4) "$HUB_SCRIPT_DIR/04_manage_testers.sh" || true; pause_prompt ;;
        5)
            read -r -p "Also create a shareable PPSA99021 .zip? [y/N]: " mkzip
            if [[ "${mkzip,,}" == "y" || "${mkzip,,}" == "yes" ]]; then
                "$HUB_SCRIPT_DIR/05_build_tester_eboot.sh" --zip || true
            else
                "$HUB_SCRIPT_DIR/05_build_tester_eboot.sh" || true
            fi
            pause_prompt
            ;;
        6) "$HUB_SCRIPT_DIR/06_status_and_stop.sh" status || true; pause_prompt ;;
        7)
            read -r -p "Which log? [server / triage / tunnel] (default server): " which
            "$HUB_SCRIPT_DIR/06_status_and_stop.sh" logs "${which:-server}" || true
            ;;
        8)
            printf '  [1] List vetted tickets\n  [2] Print next ticket prompt\n  [3] Copy next ticket prompt to clipboard\n'
            read -r -p "Choose [1-3]: " qpick
            case "$qpick" in
                1) "$HUB_SCRIPT_DIR/08_ai_queue.sh" list || true ;;
                2) "$HUB_SCRIPT_DIR/08_ai_queue.sh" next || true ;;
                3) "$HUB_SCRIPT_DIR/08_ai_queue.sh" copy-next || true ;;
                *) warn "Cancelled." ;;
            esac
            pause_prompt
            ;;
        9) "$HUB_SCRIPT_DIR/07_install_systemd.sh" || true; pause_prompt ;;
        0) "$HUB_SCRIPT_DIR/06_status_and_stop.sh" stop || true; pause_prompt ;;
        q|Q) printf 'Bye!\n'; exit 0 ;;
        *) warn "Unknown choice: $choice"; sleep 1 ;;
    esac
done
