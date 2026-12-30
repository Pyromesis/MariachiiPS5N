#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Convenience wrapper around tools/tester_hub/ai_queue.py using your saved hub.env.

set -euo pipefail
# shellcheck source=_common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

usage() {
    cat <<EOF
Usage: $(basename "$0") <command> [args...]

Commands:
  list                     List all vetted tickets in the AI Fix Queue
  next [--json]            Print the highest-priority vetted ticket as a ready-to-paste AI prompt
  copy-next                Copy the next vetted ticket Markdown prompt straight to your clipboard
  done <ID> --rev <SHA>    Mark a ticket fixed in git revision <SHA>
EOF
}

load_hub_env

cmd="${1:-list}"
shift || true

case "$cmd" in
    list)
        exec python3 -B "$HUB_DIR/ai_queue.py" list "$@"
        ;;
    next)
        if [[ "${1:-}" == "--json" ]]; then
            exec python3 -B "$HUB_DIR/ai_queue.py" next --json
        else
            exec python3 -B "$HUB_DIR/ai_queue.py" next --md "$@"
        fi
        ;;
    copy-next)
        prompt="$(python3 -B "$HUB_DIR/ai_queue.py" next --md)"
        if command -v wl-copy >/dev/null 2>&1; then
            printf '%s' "$prompt" | wl-copy
            ok "Copied next vetted AI ticket prompt to Wayland clipboard (wl-copy)!"
        elif command -v xclip >/dev/null 2>&1; then
            printf '%s' "$prompt" | xclip -selection clipboard
            ok "Copied next vetted AI ticket prompt to X11 clipboard (xclip)!"
        else
            warn "Neither wl-copy nor xclip found — printing prompt below:"
            printf '%s\n' "$prompt"
        fi
        ;;
    done)
        exec python3 -B "$HUB_DIR/ai_queue.py" done "$@"
        ;;
    -h|--help)
        usage
        ;;
    *)
        err "Unknown command: $cmd"
        usage
        exit 2
        ;;
esac
