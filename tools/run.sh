#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
# Deploy the staged title and run it on the PS5 console via PS5_Vulkan's control payload.
#   PS5_HOST=192.168.50.115 tools/run.sh NAME [TIMEOUT_SECONDS]
set -uo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
name=${1:-phase0}
seconds=${2:-60}
vulkan="$root/../PS5_Vulkan"
cd "$root"
runs=${MARIACHII_RUN_DIR:-build/runs}

title_id=$(python3 -B tools/package_homebrew.py --title-id) || exit 1
elf="build/ps5/bin/link/llvm-pie.elf"
if [[ -f "build/ps5-pgo-use/bin/link/llvm-pie.elf" && ( ! -f "$elf" || "build/ps5-pgo-use/bin/link/llvm-pie.elf" -nt "$elf" ) ]]; then
    elf="build/ps5-pgo-use/bin/link/llvm-pie.elf"
fi
exec python3 -B tools/ps5_run.py "$vulkan/tools" "$title_id" "$seconds" "$runs" "$name" "$elf"
