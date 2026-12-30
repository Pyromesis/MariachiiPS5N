<!--
SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
SPDX-License-Identifier: GPL-3.0-only
-->
# Mariachii Closed Dev-Tester Hub

Split-security telemetry server, deterministic Linux GPU-1 auto-triage worker,
Sol Butterfly dashboard, and AI Fix Queue CLI for closed PS5 dev-testers.

The dashboard shows testers, reports, crashes and the required build revision.
Its illustrations and font load from the private hub. The animations follow your device’s reduced-motion preference.

## Security Architecture

1. **Dual-Listener Isolation (`server.py`):**
   - **Ingest Listener (`127.0.0.1:8787`)**: Exposes **only** `/v1/handshake`,
     `/v1/crashes`, `/v1/reports`, `/v1/reports/{id}`, `/v1/reports/{id}/chunk/{idx}`,
     `/v1/reports/{id}/complete`, `/v1/reports/{id}/pause` and `/v1/reports/limits`.
     Requests to `/` or `/admin/*` return `404`.
   - **Admin Listener (`127.0.0.1:8788` or Tailscale interface)**: Exposes the WebUI
     (`/`, `/styles.css`, `/app.js`), `/admin/api/*`, `/admin/ws`, and `/admin/media/*`.
     Requires `TESTER_HUB_ADMIN_TOKEN` via `Authorization: Bearer` or `HttpOnly; SameSite=Strict`
     session cookie when configured.
   - **Cloudflare Tunnel (`cloudflared.yml.example`)**: Forwards only `^/v1/(handshake|crashes|reports(/.*)?)$`
     to `http://127.0.0.1:8787` and returns `404` for everything else.
2. **Bomb, Quota & Injection Guards:**
   - Upload caps: `<= 16 MiB` per chunk, `<= 256 MiB` compressed upload, `<= 512 MiB`
     streaming zstd decompression cap, UUID-only server storage paths, per-tester
     sliding-window rate limiting and a disk quota (`TESTER_HUB_MAX_GB`).
     Insufficient space returns HTTP 507. New uploads never evict prior reports.
   - Larger replays are off by default. With a matching receiver and replay
     worker, an operator can set `TESTER_HUB_LARGE_REPLAYS=1` to advertise a
     10 GiB limit on captured data. The compressed upload gets 64 MiB of extra
     room for zstd framing if the original capture is incompressible. The hub
     requires both measured lengths, an incident ID and the payload SHA-256
     before granting 12 MiB chunks. Ordinary reports still use 8 MiB chunks.
     Allow room for assembly, expansion, screenshots and comparison images.
     Large transfers can request background verification. Keep the local copy
     until the authenticated receipt matches the digest and both sizes.
     Removing the setting restores normal limits for new submissions. Stored
     grants still cover chunks and replay jobs for accepted transfers.
   - WebUI renders all untrusted strings with `textContent` / safe DOM APIs (no `innerHTML`).
   - `ai_queue.py` wraps all tester-supplied metadata inside `--- BEGIN UNTRUSTED TESTER METADATA ---`
     fences so AI agents treat client text strictly as data.

## Quick Start (User-Friendly Tutorial & Executable Scripts)

For a full step-by-step walkthrough (including Cloudflare Tunnel setup, Tailscale private WebUI, PS5 tester instructions, and merging into `main`), read **[TUTORIAL.md](TUTORIAL.md)** or launch the interactive Control Center menu:

```bash
./tools/tester_hub/scripts/00_menu.sh
```

Or run the numbered scripts directly:
1. `./tools/tester_hub/scripts/01_setup_wizard.sh` — 2-minute interactive setup (HDD path, Tailscale IP, Admin Token)
2. `./tools/tester_hub/scripts/02_start_hub.sh` — start Split Server (`8787`/`8788`) + GPU-1 Auto-Triage Worker
3. `./tools/tester_hub/scripts/03_start_tunnel.sh` — expose `/v1/*` via Cloudflare Tunnel (`--quick` or `--setup-named`)
4. `./tools/tester_hub/scripts/04_manage_testers.sh mint <name>` — mint key, save `tester.ini`, and run `test-ps5`
5. `./tools/tester_hub/scripts/05_build_tester_eboot.sh --zip` — build `MARIACHII_TESTER_BUILD=1` PS5 package

The server and worker require an absolute data directory on a mounted block
volume. Set `TESTER_HUB_REQUIRED_MOUNT` to the expected mount point and
`TESTER_HUB_DEVICE_UUID` to its filesystem UUID to pin the disk across restarts.
When the volume disappears, uploads stop. An interrupted transfer can resume
using its original incident ID. Inactive partial transfers release their
temporary chunks after one hour. Terminal receipts retain the attachment
hashes, actual image counts and replay status.

For manual startup, use the same environment for both processes.
```bash
export TESTER_HUB_DATA_DIR=/mnt/hdd/mariachii-tester-hub
export TESTER_HUB_ADMIN_TOKEN="$(openssl rand -hex 32)"
export TESTER_HUB_PUBLIC_URL="https://ingest.example.invalid"
python3 -B tools/tester_hub/server.py
python3 -B tools/tester_hub/triage_worker.py
```

## AI Fix Queue Workflow

```bash
python3 -B tools/tester_hub/ai_queue.py list
python3 -B tools/tester_hub/ai_queue.py next --md
python3 -B tools/tester_hub/ai_queue.py done AI-0001 --rev <git_rev>
```

## Self-Tests

```bash
python3 -B tools/tester_hub/test_tester_hub.py
python3 -m pytest tools/tester_hub/test_tester_hub.py
```

### Local report and recovery rehearsal

Run this from the project root with a configured Linux host build, Vulkan
validation, the open-source guest toolchain, Python 3.14 with aiohttp and
Pillow, OpenSSL and Playwright for Node with Chromium. Set `CHROMIUM_BIN`
if you use a separate browser installation. Select the validation GPU
as described in the contributor guide. The rehearsal uses a new private
directory, loopback HTTPS and throwaway identities. It leaves the installed
hub and real accounts alone.

```bash
work=$(mktemp -d)
flock /tmp/mariachii_heavy.lock ./tools/build_ounce_roms.sh dm_scene_transition
flock /tmp/mariachii_heavy.lock cmake --build build-host -j4 --target \
  mariachii-run-nro mariachii-replay mariachii-sol-tester-session mariachii-tester-quick-menu-test
export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
python3 -B host/sol_reports_test.py build-host "$work/frames" "$work/guest" \
  --record-controls --tls --native-menu --guest-menu --browser host/sol_admin_test.cjs
```

The final command handles locking internally. It checks six menu reports
against a running guest, both next-launch paths, replay, stored files and
Admin before and after restarting the disposable hub. A stalled guest
should produce a partial report with a paused image. The memory figures
and readback times come from the host test environment.

Reuse `"$work/frames"` with a new output directory for each additional
run. Omit `--record-controls` and replace `--guest-menu` with
`--mid-upload` or `--retry --delta` to exercise a dropped chunk or lost
completion replies and six known visual differences. Add `--large` to
`--mid-upload` to test the optional extended limits with a 540 MiB fixture.
The fixture feeds the capture writer at full speed. Check the peak queue
size and producer wait times in the output. The producer queue holds up
to 16 MiB. Live recording allows a 250 ms writer stall. A paused replay
allows 12 seconds without writer progress, with a separate 60-second
inactivity timeout and a three-hour ceiling for very large captures.
Cancel releases the capture request while the writer cleans up.

The closed tester builds keep an explicit replay local until **Send**.
The console uses available memory first, reserving at least 512 MiB
of the reported free Direct Memory for other work when sizing the buffer.
It writes older blocks to storage only when the buffer fills. The menu
shows frame count, elapsed time, recorded bytes and recent throughput.
Sending reads the file prefix and memory suffix in the same order for both
verification and delivery. The outbox still writes a small ownership marker
and queues the report metadata and pictures on disk at submission.

A failed or canceled upload saves the buffered bytes to the original file
and seals it for retry. Keep the application open until saving finishes.
A forced exit or power loss can lose memory-only data. An unsealed
recording is marked interrupted and cannot be retried as a complete replay.

For the late screenshot boundary use `--tls --late-frame` without
`--native-menu`. These checks do not establish public or off-LAN delivery.
