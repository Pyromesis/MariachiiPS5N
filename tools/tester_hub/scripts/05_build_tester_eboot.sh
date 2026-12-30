#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Build a closed dev-tester PS5 eboot.bin (MARIACHII_TESTER_BUILD=1) safely with
# Host Anti-OOM guards (flock + MemAvailable >= 6000 MiB + JOBS=4).

set -euo pipefail
# shellcheck source=_common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

PACKAGE_ZIP=0
LOCK_MIN_REV=0
NO_PIN_HOST=0
PIN_HOST_ARG=""
while (( $# > 0 )); do
    case "$1" in
        --zip)          PACKAGE_ZIP=1; shift ;;
        --lock-min-rev) LOCK_MIN_REV=1; shift ;;
        --no-pin-host)  NO_PIN_HOST=1; shift ;;
        --pin-host)
            if (( $# < 2 )) || [[ -z "$2" ]]; then
                err "--pin-host requires a hostname argument"
                exit 2
            fi
            PIN_HOST_ARG="$2"
            shift 2
            ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "$0") [--zip] [--lock-min-rev] [--pin-host <host> | --no-pin-host]

Compiles PS5_Mariachii with MARIACHII_TESTER_BUILD=1 (JOBS=4, flock-serialized).
Includes the mandatory startup gate, L1+Touchpad Report Bug cards, and auto .mcrash uploader.

Options:
  --zip              Save a tester-named copy of the verified homebrew archive
  --lock-min-rev     Update the running Tester Hub's min_git_rev to this build's git revision
  --pin-host <host>  Compile-time pin tester.ini server_url to this exact hostname
  --no-pin-host      Disable automatic compile-time host pinning from hub.env
EOF
            exit 0
            ;;
        *) err "Unknown option: $1"; exit 2 ;;
    esac
done

PINNED_HOST="${MARIACHII_TESTER_REQUIRED_HOST:-}"
if [[ "$NO_PIN_HOST" == "1" ]]; then
    PINNED_HOST=""
elif [[ -n "$PIN_HOST_ARG" ]]; then
    PINNED_HOST="$PIN_HOST_ARG"
elif [[ -z "$PINNED_HOST" && -f "$HUB_ENV_FILE" ]]; then
    PINNED_HOST="$(python3 - "$HUB_ENV_FILE" <<'PY'
import sys
from pathlib import Path
from urllib.parse import urlparse

env_path = Path(sys.argv[1])
url = ""
for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
    line = raw.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    k, v = line.split("=", 1)
    if k.strip() == "TESTER_HUB_PUBLIC_URL":
        url = v.strip().strip('"').strip("'")
        break
if url:
    host = (urlparse(url).hostname or "").strip().lower()
    if host and not host.endswith(".invalid"):
        print(host)
PY
)"
fi
PINNED_HOST="$(printf '%s' "$PINNED_HOST" | tr '[:upper:]' '[:lower:]')"

# Keep the same reservation through symbol, identity and ZIP verification.
exec {build_lock}>>/tmp/mariachii_heavy.lock
flock "$build_lock"
step "Pre-flight Host RAM & Build Check"
avail="$(mem_available_mib)"
if (( avail < 6000 )); then
    err "MemAvailable is ${avail} MiB (< 6000 MiB minimum). Close heavy tasks before building."
    exit 1
fi
ok "MemAvailable=${avail} MiB (>= 6000 MiB). Building with JOBS=4 under flock..."

git_branch="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "unknown")"
info "Repository : $REPO_ROOT"
info "Git Branch : $git_branch"
if [[ -n "$PINNED_HOST" ]]; then
    info "Tester host pinning enabled"
else
    warn "Tester host pinning disabled"
fi

step "Compiling PS5 Dev-Tester Build (MARIACHII_TESTER_BUILD=1)"
env JOBS=4 MARIACHII_TESTER_BUILD=1 MARIACHII_PUBLIC_BUILD=0 \
    MARIACHII_TESTER_REQUIRED_HOST="$PINNED_HOST" "$REPO_ROOT/tools/build.sh"

case "${PS5_PGO:-off}" in
    gen|use) default_build="$REPO_ROOT/build/ps5-pgo-$PS5_PGO" ;;
    *)       default_build="$REPO_ROOT/build/ps5-tester" ;;
esac
build_dir="${MARIACHII_BUILD_DIR:-$default_build}"
dist_dir="${MARIACHII_DIST_DIR:-$REPO_ROOT/dist}/tester"
title_id="$(python3 -B "$REPO_ROOT/tools/package_homebrew.py" --title-id)"
app="$dist_dir/$title_id"
elf="$build_dir/bin/mariachii-ps5"
cache="$build_dir/CMakeCache.txt"
if ! grep -Eq '^MARIACHII_TESTER_BUILD:BOOL=(1|ON|TRUE)$' "$cache" ||
   ! grep -Eq '^MARIACHII_PUBLIC_BUILD:BOOL=(0|OFF|FALSE)$' "$cache" ||
   ! grep -Fqx "MARIACHII_TESTER_REQUIRED_HOST:STRING=$PINNED_HOST" "$cache"; then
    err "Tester build configuration mismatch"
    exit 1
fi
nm_tool="${PS5_PAYLOAD_SDK:-$REPO_ROOT/../PS5_Mariachii_deps/native/ps5-payload-sdk}/bin/llvm-nm"
if [[ ! -x "$nm_tool" ]]; then nm_tool=nm; fi
if ! "$nm_tool" "$elf" | grep -F 'VerifyServerHandshake' >/dev/null; then
    err "Selected executable is missing tester telemetry"
    exit 1
fi
read -r git_rev elf_sha eboot_sha < <(python3 -B - "$REPO_ROOT/tools" "$build_dir" "$app" <<'IDENTITY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from package_homebrew import tester_identity

try:
    print(*tester_identity(Path(sys.argv[2]), Path(sys.argv[3])))
except (OSError, ValueError) as error:
    raise SystemExit(f"Staged tester build does not match: {error}")
IDENTITY
)
info "Executable revision: $git_rev"
info "Linked ELF SHA256: $elf_sha"
info "Staged eboot SHA256: $eboot_sha"
export MARIACHII_TESTER_EBOOT_SHA256="$eboot_sha"
ok "Verified tester executable and staging identity"

if [[ "$PACKAGE_ZIP" == "1" ]]; then
    step "Packaging Tester Distribution ZIP"
    out_zip="$dist_dir/Mariachii-Tester-${git_rev}.zip"
    # The shared packager verifies every entry against its explicit allowlist.
    # Never include stray files from an incremental staging directory.
    python3 -B - "$REPO_ROOT/tools" "$app" "$out_zip" <<'CHECK_ARCHIVE'
from pathlib import Path
import hashlib, os, sys
sys.path.insert(0, sys.argv[1])
from package_homebrew import package

app, output = map(Path, sys.argv[2:])
package(app, output, tester_sha256=os.environ["MARIACHII_TESTER_EBOOT_SHA256"])
print("Tester ZIP SHA256:", hashlib.sha256(output.read_bytes()).hexdigest())
CHECK_ARCHIVE
    ok "Created verified tester archive: $out_zip ($(du -h "$out_zip" | awk '{print $1}'))"
fi
exec {build_lock}>&-

if [[ "$LOCK_MIN_REV" == "1" ]]; then
    step "Updating Tester Hub min_git_rev -> $git_rev"
    "$HUB_SCRIPT_DIR/04_manage_testers.sh" set-min-rev "$git_rev"
else
    printf '\nWhen ready to require testers to update to this build (%s), run:\n  %s%s/04_manage_testers.sh set-min-rev %s%s\n' \
        "$git_rev" "$C_CYAN" "$HUB_SCRIPT_DIR" "$git_rev" "$C_RESET"
fi
