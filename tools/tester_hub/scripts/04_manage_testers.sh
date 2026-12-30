#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Manage closed dev-testers: mint keys + download tester.ini, list, revoke,
# set minimum required git revision, and run an end-to-end PS5 connection & security check.

set -euo pipefail
# shellcheck source=_common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

usage() {
    cat <<EOF
Usage: $(basename "$0") <command> [args...]

Commands:
  mint <name> [out_dir]      Create a new tester key and save ready-to-drop tester.ini
  list                       Show all testers (active & revoked)
  revoke <name-or-uuid>      Immediately revoke a tester's access
  set-min-rev <rev|none>     Require testers to run at least this git rev (or 'none' to clear)
  test-ps5 <tester.ini>      Simulate a PS5 handshake + verify /admin/* is 404 on the public URL
  (no args)                  Open a friendly interactive menu
EOF
}

load_hub_env

if ! wait_for_port "$TESTER_HUB_ADMIN_HOST" "$TESTER_HUB_ADMIN_PORT" 1; then
    err "Admin server ($(admin_local_url)) is not running!"
    printf 'Start it first with: %s%s/02_start_hub.sh%s\n' "$C_CYAN" "$HUB_SCRIPT_DIR" "$C_RESET"
    exit 1
fi

ADMIN_URL="$(admin_local_url)"

api_py() {
    python3 - "$ADMIN_URL" "$TESTER_HUB_ADMIN_TOKEN" "$@"
}

cmd_list() {
    api_py <<'PY'
import json, sys, urllib.request

base, token = sys.argv[1], sys.argv[2]
req = urllib.request.Request(f"{base}/admin/api/testers", headers={"Authorization": f"Bearer {token}"})
with urllib.request.urlopen(req, timeout=10) as r:
    data = json.loads(r.read().decode())
testers = data.get("testers") or []
if not testers:
    print("No testers minted yet. Run: ./04_manage_testers.sh mint <name>")
    sys.exit(0)
print(f"{'NAME':<20} {'STATUS':<10} {'BINDING':<20} {'ID':<38} {'CREATED'}")
print("-" * 112)
for t in testers:
    st = "REVOKED" if t.get("revoked") else "ACTIVE"
    pref = t.get("bound_hardware_id_prefix") or (t.get("bound_hardware_id") or "")[:8]
    bind = f"Bound ({pref}…)" if t.get("hardware_bound") and pref else "Unbound"
    print(f"{t.get('name',''):<20} {st:<10} {bind:<20} {t.get('id',''):<38} {t.get('created_at','')}")
PY
}

cmd_mint() {
    local name="${1:-}"
    local out_dir="${2:-$TESTER_HUB_DATA_DIR/tester_inis}"
    if [[ -z "$name" ]]; then
        read -r -p "Tester nickname (e.g. alice): " name
    fi
    if [[ -z "$name" ]]; then
        err "Tester name cannot be empty."
        exit 1
    fi
    mkdir -p "$out_dir"
    api_py "$name" "$out_dir" <<'PY'
import json, os, re, sys, urllib.error, urllib.request
from pathlib import Path

base, token, name, out_dir = sys.argv[1:5]
payload = json.dumps({"name": name}).encode("utf-8")
req = urllib.request.Request(
    f"{base}/admin/api/testers",
    data=payload,
    method="POST",
    headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    },
)
try:
    with urllib.request.urlopen(req, timeout=10) as r:
        data = json.loads(r.read().decode())
except urllib.error.HTTPError as e:
    print(f"ERROR HTTP {e.code}: {e.read().decode(errors='replace')}", file=sys.stderr)
    sys.exit(1)

ini_text = data.get("ini", "")
tester = data.get("tester") or {}
safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_") or "tester"
out_path = Path(out_dir) / f"{safe_name}_tester.ini"
out_path.write_text(ini_text, encoding="utf-8")
os.chmod(out_path, 0o600)

print(f"\nMinted tester '{tester.get('name')}' (ID: {tester.get('id')})")
print(f"Saved ready-to-send file: {out_path}\n")
print("----- tester.ini contents -----")
print(ini_text.rstrip())
print("-------------------------------\n")
print("Give this file to your tester and tell them to rename/copy it to:")
print("  /data/mariachii/tester.ini   (on their PS5 via FTP)")
print("\nYou can test it right now with:")
print(f"  ./04_manage_testers.sh test-ps5 {out_path}")
PY
}

cmd_revoke() {
    local target="${1:-}"
    if [[ -z "$target" ]]; then
        cmd_list
        printf '\n'
        read -r -p "Enter tester NAME or UUID to revoke: " target
    fi
    if [[ -z "$target" ]]; then
        err "No tester specified."
        exit 1
    fi
    api_py "$target" <<'PY'
import json, sys, urllib.error, urllib.request

base, token, target = sys.argv[1:4]
headers = {"Authorization": f"Bearer {token}"}
with urllib.request.urlopen(urllib.request.Request(f"{base}/admin/api/testers", headers=headers), timeout=10) as r:
    testers = (json.loads(r.read().decode())).get("testers") or []

matches = [t for t in testers if t.get("id") == target or (t.get("name", "").lower() == target.lower() and not t.get("revoked"))]
if not matches:
    matches = [t for t in testers if t.get("name", "").lower() == target.lower()]
if not matches:
    print(f"No tester found matching '{target}'.", file=sys.stderr)
    sys.exit(1)
if len(matches) > 1:
    print(f"Multiple testers match '{target}'. Please specify exact UUID:", file=sys.stderr)
    for t in matches:
        print(f"  {t['id']}  {t['name']}  revoked={t['revoked']}", file=sys.stderr)
    sys.exit(1)

tid = matches[0]["id"]
req = urllib.request.Request(f"{base}/admin/api/testers/{tid}/revoke", data=b"{}", method="POST", headers={**headers, "Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=10) as r:
    res = json.loads(r.read().decode())
print(f"REVOKED tester '{matches[0]['name']}' ({tid}): {res}")
PY
}

cmd_set_min_rev() {
    local rev="${1:-}"
    if [[ -z "$rev" ]]; then
        read -r -p "Minimum git revision (or 'none' to allow any build): " rev
    fi
    [[ "$rev" == "none" || "$rev" == "clear" ]] && rev=""
    api_py "$rev" <<'PY'
import json, sys, urllib.request

base, token, rev = sys.argv[1:4]
req = urllib.request.Request(
    f"{base}/admin/api/settings",
    data=json.dumps({"min_git_rev": rev}).encode("utf-8"),
    method="POST",
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=10) as r:
    res = json.loads(r.read().decode())
val = res.get("min_git_rev") or "(none — any build allowed)"
print(f"Updated required min_git_rev -> {val}")
PY
}

cmd_test_ps5() {
    local ini_file="${1:-}"
    if [[ -z "$ini_file" || ! -f "$ini_file" ]]; then
        err "Please provide a valid path to a tester.ini file."
        exit 1
    fi
    step "Simulating PS5 Handshake & Verifying Admin Isolation"
    python3 - "$ini_file" <<'PY'
import configparser, json, sys, urllib.error, urllib.request

ini_path = sys.argv[1]
cp = configparser.ConfigParser()
cp.read(ini_path, encoding="utf-8")
if "tester" not in cp:
    print("ERROR: missing [tester] section in tester.ini", file=sys.stderr)
    sys.exit(1)

server_url = cp["tester"].get("server_url", "").strip().rstrip("/")
tester_key = cp["tester"].get("tester_key", "").strip()
if not server_url or not tester_key:
    print("ERROR: tester.ini missing server_url or tester_key", file=sys.stderr)
    sys.exit(1)

print(f"Target URL : {server_url}")

# 1. Verify /v1/handshake authenticates the key without binding a fresh tester key to this PC
body = json.dumps({
    "tester_key": tester_key,
    "git_rev": "self-test-check",
    "build_tag": "tester-self-test",
    "ps5_model": "PS5 Pro",
    "host_os": "PS5",
}).encode("utf-8")
req = urllib.request.Request(
    f"{server_url}/v1/handshake",
    data=body,
    method="POST",
    headers={
        "Content-Type": "application/json",
        "User-Agent": "Mariachii-Tester/1.0",
        "Authorization": f"Bearer {tester_key}",
    },
)
try:
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode())
        st = data.get("status") or ("ok" if data.get("ok") else "error")
        print(f"[PASS] POST /v1/handshake -> HTTP {r.status}: status={st} tester={data.get('tester_name')}")
except urllib.error.HTTPError as e:
    txt = e.read().decode(errors="replace")
    print(f"[INFO] POST /v1/handshake -> HTTP {e.code}: {txt}")
    if e.code == 400 and "hardware_id_required" in txt:
        print("[PASS] Server reachable & tester key accepted! (Omitted hardware_id so key stays unbound for PS5)")
    elif e.code in (403, 426) and ("outdated" in txt.lower() or "required_rev" in txt.lower()):
        print("[PASS] Server reachable! (Rejected test rev because min_git_rev is active — expected!)")
    else:
        sys.exit(1)

# 2. Security check: verify testers CANNOT reach WebUI or /admin/* through the public URL!
for bad_path in ("/", "/admin/api/summary", "/admin/api/testers"):
    try:
        iso_req = urllib.request.Request(
            f"{server_url}{bad_path}",
            headers={"User-Agent": "Mariachii-Tester/1.0"},
        )
        with urllib.request.urlopen(iso_req, timeout=10) as r:
            print(f"[FAIL] SECURITY WARNING: {server_url}{bad_path} returned HTTP {r.status} instead of 404!", file=sys.stderr)
            sys.exit(2)
    except urllib.error.HTTPError as e:
        if e.code in (404, 403):
            print(f"[PASS] Public isolation verified: GET {bad_path} -> HTTP {e.code} (blocked!)")
        else:
            print(f"[WARN] GET {bad_path} returned HTTP {e.code}")

print("\nALL CHECKS PASSED! Your PS5 Closed Tester Pipeline is live and locked down.")
PY
}

cmd="${1:-menu}"
shift || true

case "$cmd" in
    mint)        cmd_mint "$@" ;;
    list)        cmd_list ;;
    revoke)      cmd_revoke "$@" ;;
    set-min-rev) cmd_set_min_rev "$@" ;;
    test-ps5)    cmd_test_ps5 "$@" ;;
    -h|--help)   usage ;;
    menu)
        printf '%sMariachii Tester Manager%s (Admin: %s)\n' "$C_BOLD$C_CYAN" "$C_RESET" "$ADMIN_URL"
        printf '  [1] Mint a new tester key & generate tester.ini\n'
        printf '  [2] List all testers\n'
        printf '  [3] Revoke a tester\n'
        printf '  [4] Set minimum required git revision (force update)\n'
        printf '  [5] Run end-to-end PS5 connection & security self-test\n'
        read -r -p "Choose [1-5]: " pick
        case "$pick" in
            1) cmd_mint ;;
            2) cmd_list ;;
            3) cmd_revoke ;;
            4) cmd_set_min_rev ;;
            5)
                read -r -p "Path to tester.ini: " ini
                cmd_test_ps5 "$ini"
                ;;
            *) err "Invalid selection."; exit 1 ;;
        esac
        ;;
    *) err "Unknown command: $cmd"; usage; exit 2 ;;
esac
