<!--
SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
SPDX-License-Identifier: GPL-3.0-only
-->
# Mariachii Closed Dev-Tester Pipeline — The Friendly Step-by-Step Guide

Welcome! This guide walks you from **zero to receiving real PS5 bug reports, 1080p screenshots, `.mframe`/`.mseq` captures, and automatic `.mcrash` dumps** in about **5 minutes** — using ready-to-run executable scripts so you don't have to memorize long commands.

---

## How Everything Fits Together (30-Second Picture)

Your setup has **two completely separate network doors**, so testers can send you bug reports from anywhere in the world while **never** being able to see your private dashboard:

```text
  [Tester's PS5]
       │  HTTPS (per-tester secret key in /data/mariachii/tester.ini)
       ▼
  [Cloudflare Tunnel]  ── allows ONLY /v1/* (blocks everything else with 404)
       │
       ▼
  127.0.0.1:8787       ── Ingest Listener (server.py)
       │                   stores captures on your HDD + queues GPU-1 triage
       ▼
  [Linux GPU-1 Worker] ── replays .mframe/.mseq + runs mcrash_triage (0 AI tokens!)
       │
       ▼
  <Tailscale IP>:8788  ── Private Admin Studio WebUI (NEVER exposed to Cloudflare!)
       ▲
       │  Private Tailscale VPN + Admin Login Token
  [Your PC / Laptop / Phone]
```

> **Does it always build against `main`?**
> - **Right now (before merging):** The pipeline lives cleanly on branch `feat/dev-tester-pipeline` inside its own isolated worktree so it wouldn't touch your in-progress engine commits.
> - **Once you merge `feat/dev-tester-pipeline` into `main`:** **YES — 100%!** `MARIACHII_TESTER_BUILD=1` becomes a single build flag on `main`. Every time you build a tester `eboot.bin` from `main`, it compiles directly against your latest `main` code, while `MARIACHII_PUBLIC_BUILD=1` strips 100% of tester code and symbols with zero overhead. See [Step 0: Merging Into `main`](#step-0-merging-into-main-so-tester-builds-always-track-main) below!

---

## The Executable Scripts (All Inside `tools/tester_hub/scripts/`)

If you only want to remember **ONE** command, run the all-in-one Control Center menu:

```bash
./tools/tester_hub/scripts/00_menu.sh
```

Or run any numbered script directly:

| Script | What it does |
|---|---|
| `scripts/00_menu.sh` | Friendly interactive menu covering everything below |
| `scripts/01_setup_wizard.sh` | 2-minute first-time setup (HDD folder, Tailscale IP, Admin Token, `cloudflared` check) |
| `scripts/02_start_hub.sh` | Starts both the Split Server (`8787` + `8788`) and the GPU-1 Auto-Triage Worker |
| `scripts/03_start_tunnel.sh` | Exposes `/v1/*` via Cloudflare Tunnel (`--quick` for instant zero-domain test, or `--setup-named` for a permanent domain) |
| `scripts/04_manage_testers.sh` | Mint tester keys + save `tester.ini`, list/revoke testers, lock `min_git_rev`, run end-to-end PS5 self-test |
| `scripts/05_build_tester_eboot.sh` | Compiles `MARIACHII_TESTER_BUILD=1` PS5 `eboot.bin` safely (`-j4`, `flock`) + optional shareable `.zip` |
| `scripts/06_status_and_stop.sh` | Shows live health, metrics, URLs, disk usage; tails logs; cleanly stops or restarts everything |
| `scripts/07_install_systemd.sh` | Optional 1-command auto-start on boot (`systemd --user`, no `sudo` needed!) |
| `scripts/08_ai_queue.sh` | Lists vetted AI tickets, prints or copies the next ready-to-paste AI prompt, marks tickets done |

> **Where are your secrets saved?**
> Never in git! The wizard stores your private settings (`TESTER_HUB_ADMIN_TOKEN`, HDD path, Tailscale IP, public URL) in `~/.config/mariachii-tester-hub/hub.env` with `chmod 600`.

---

## Step 0: Merging Into `main` (So Tester Builds Always Track `main`)

Because this pipeline intentionally touches **zero** emulator-core files (`gpu/parallel_recorder_*.cpp`, `gpu/stage1_front.*`, `shader/`, `cpu/`, `kernel/`, `memory/`, `loader/`), merging it onto your `main` checkout is clean and conflict-free.

Whenever your active work on `main` is committed and ready:

```bash
cd /path/to/PS5_Mariachii
git checkout main
git merge --no-ff feat/dev-tester-pipeline -m "Merge closed dev-tester pipeline (MARIACHII_TESTER_BUILD)"
```

From that point onward, **every build from `main` automatically includes your newest emulator fixes**:
- **Closed Tester Build:** `./tools/tester_hub/scripts/05_build_tester_eboot.sh --zip` (or `JOBS=4 MARIACHII_TESTER_BUILD=1 ./tools/build.sh`)
- **Normal Dev Build:** `JOBS=4 ./tools/build.sh` (tester client off)
- **Public Release Build:** `JOBS=4 MARIACHII_PUBLIC_BUILD=1 ./tools/build.sh` (0 tester symbols, 0 overhead)

---

## Step 1: Run the 2-Minute First-Time Setup Wizard

```bash
./tools/tester_hub/scripts/01_setup_wizard.sh
```

The wizard does the heavy lifting for you:
1. Verifies Python 3 + `aiohttp` + Pillow + numpy + stdlib `zstd`.
2. Checks whether `cloudflared` is installed (and offers to run `sudo pacman -S cloudflared` on Arch/CachyOS).
3. Auto-detects your mounted HDD (`/mnt/hdd/mariachii-tester-hub`) and sets a safe default quota (`80 GiB` — vetted AI tickets and Golden Bank promotions are **never** pruned).
4. Auto-detects your **Tailscale IPv4** so you can open the private Admin Dashboard from your PC, laptop, or phone while keeping it invisible on the public internet.
5. Generates a random 256-bit **Admin Login Token** and prints your Dashboard URL.

Just press **Enter** to accept the smart defaults!

---

## Step 2: Start the Hub Server + GPU-1 Auto-Triage Worker

```bash
./tools/tester_hub/scripts/02_start_hub.sh
```

You will see:
- **Admin Dashboard URL** (e.g. `http://<your-tailscale-ip>:8788/`)
- **Admin Login Token** (paste this once into the WebUI login screen — it saves an `HttpOnly; SameSite=Strict` cookie for 7 days)
- **PS5 Ingest (local)** (`http://127.0.0.1:8787/v1/*`)

Open the **Admin Dashboard URL**, enter your admin token and choose **Unlock dashboard**.

> **Tip:** Make sure `build-host/mariachii-replay` is compiled so the GPU-1 Auto-Triage Worker can replay incoming `.mframe`/`.mseq` captures automatically:
> ```bash
> flock /tmp/mariachii_heavy.lock cmake -S host -B build-host -G Ninja
> flock /tmp/mariachii_heavy.lock cmake --build build-host -j4 --target mariachii-replay
> ```

---

## Step 3: Expose PS5 `/v1/*` Safely via Cloudflare Tunnel

Pick **Option A** if you want to test in 10 seconds with **no domain required**, or **Option B** for real testers (permanent URL that never changes).

### Option A — 10-Second Instant Test (No Domain Needed!)

```bash
./tools/tester_hub/scripts/03_start_tunnel.sh --quick
```

- Spins up a free `https://<random-words>.trycloudflare.com` URL connected **only** to `127.0.0.1:8787`.
- Automatically updates `TESTER_HUB_PUBLIC_URL` in your `hub.env` and reloads `server.py` so every `tester.ini` you download immediately has the live HTTPS URL!
- Safe by design: `server.py` on port `8787` returns `404` for `/` and `/admin/*`.
- *Note:* Quick Tunnel URLs change whenever restarted — great for testing on your own PS5 first, then switch to Option B before inviting testers!

### Option B — Permanent Custom Domain (Recommended for Real Testers)

Requires a domain added to a free Cloudflare account (e.g. `yourdomain.com` → subdomain `ingest.yourdomain.com`).

```bash
./tools/tester_hub/scripts/03_start_tunnel.sh --setup-named
```

The script walks you through all 3 steps automatically:
1. Opens Cloudflare login in your browser once (`cloudflared tunnel login`).
2. Creates the named tunnel (`mariachii-ingest`) and routes DNS (`ingest.yourdomain.com`).
3. Writes your locked-down `~/.cloudflared/mariachii-hub.yml` that **only** forwards `^/v1/(handshake|crashes|reports(/.*)?)$` and rejects everything else with `404`, saves `https://ingest.yourdomain.com` into `hub.env`, reloads the server, and starts the tunnel!

Next time, starting it is just:
```bash
./tools/tester_hub/scripts/03_start_tunnel.sh --named
```

---

## Step 4: Mint Your First Tester Key & Run the Security Self-Test

In **Testers & builds**, enter a tester name and choose **Mint key**. Select **Download tester.ini** to save the file without displaying the key. On small screens the tab is called **Testers**.

You can also mint a key from the terminal.

```bash
./tools/tester_hub/scripts/04_manage_testers.sh mint alice
```

This creates a ready-to-send file at `<DATA_DIR>/tester_inis/alice_tester.ini`!

Now prove that **everything works end-to-end AND that testers cannot see your dashboard**:

```bash
./tools/tester_hub/scripts/04_manage_testers.sh test-ps5 /path/to/alice_tester.ini
```

You should see:
- `[PASS] POST /v1/handshake -> HTTP 200: status=ok tester=alice`
- `[PASS] Public isolation verified: GET / -> HTTP 404 (blocked!)`
- `[PASS] Public isolation verified: GET /admin/api/summary -> HTTP 404 (blocked!)`
- `[PASS] Public isolation verified: GET /admin/api/testers -> HTTP 404 (blocked!)`

---

## Step 5: Build the Closed-Tester PS5 App & Send It to Testers

```bash
./tools/tester_hub/scripts/05_build_tester_eboot.sh --zip
```

This builds `dist/PPSA99021/eboot.bin` with `MARIACHII_TESTER_BUILD=1` and packages `dist/Mariachii-Tester-<git_rev>.zip`.

When you ship a **newer build** and want to block outdated builds from sending stale bug reports:
```bash
./tools/tester_hub/scripts/04_manage_testers.sh set-min-rev <git_rev>
```
In **Testers & builds → Build gate**, enter the exact revision and choose **Update gate**. Clear the field and update again to allow all builds.

If someone leaks a key or leaves testing, revoke them in 1 second:
```bash
./tools/tester_hub/scripts/04_manage_testers.sh revoke alice
```

---

## Copy-Paste Guide for Your Testers

Send your tester the `Mariachii-Tester-<rev>.zip` package, their personal `tester.ini` file, and this short message:

> ### Mariachii Closed Dev-Tester Quick Instructions
>
> 1. **Install the build:** Extract `PPSA99021` to your PS5 as usual.
> 2. **Install your personal key:** Upload your `tester.ini` to your PS5 via FTP at:
>    ```text
>    /data/mariachii/tester.ini
>    ```
>    *(Keep your `tester.ini` private — it is tied to your tester account.)*
> 3. **Launch Mariachii:** On startup, Mariachii automatically checks your key and build version.
>    - If your previous session crashed or froze, Mariachii automatically uploads the crash bundle on next boot — you don't need to do anything!
>    - If it says **Outdated Build**, download the latest zip we posted.
> 4. **How to report a bug during gameplay:**
>    Press **`L1 + Touchpad`** to open the Quick Menu → select **Report Bug** → pick the matching card:
>    - **Graphics Issue** *(wrong colors, broken shadows/lighting, missing geometry)* → captures a clean 1080p frame + GPU capture.
>    - **Flicker** *(flashing / alternating frames)* → captures a 6-frame consecutive burst to catch 60 Hz flicker.
>    - **Performance / Stutter** *(FPS drops, pacing hitches)* → captures live frame-time profiler + Direct Memory stats + GPU capture.
>    - **Audio / Input / Softlock** → captures audio, controller, kernel/IPC state, and recent log tail.
> 5. **Keep playing immediately!** The menu closes cleanly for capture and uploads in the background with a small corner progress toast (`Uploading Bug #42 (64%)` → `Sent #42!`).

---

## Step 6: Daily Developer Workflow (Review → Vet → AI Fix)

1. **Watch the Live Feed** in your private Tailscale WebUI (`http://<tailscale-ip>:8788/`):
   - Screenshots and crashes pop in within `< 1 s` over WebSocket.
   - Seconds later, your Linux **GPU-1 Auto-Triage Worker** finishes replaying `.mframe`/`.mseq` (zero AI tokens!) and populates **VUID count**, **NaN count**, **PS5 vs Linux pixel diff (`MAE`, `PSNR`)**, and **flicker metrics (`tMAE`, `alt_px`)**.
2. **Inspect Visually:**
   - Open a report in the inbox. When both captures are available, use **Wipe slider** or **Side by side** to compare the PS5 capture with the Linux GPU-1 replay. You can also step through a **Flicker** sequence frame by frame.
   - Check **Logs & notes**, **Profiler & DM** and **Crash clusters** for details.
3. **One-Click Vetting:**
   - **Real bug worth fixing?** Add a short developer hint if needed and click **Vet & queue for AI**.
   - **Great clean scene?** Click **`Copy to Golden Bank`** to copy it into your QA inbox.
   - **Duplicate?** Enter the target ID and click **Merge**.
   - **Not a bug / user error?** Click **`Dismiss`**.
4. **Feed Vetted Tickets to Your AI Agent:**
   ```bash
   # See all vetted tickets sorted by priority & cluster hits
   ./tools/tester_hub/scripts/08_ai_queue.sh list

   # Copy the highest-priority ticket's structured prompt straight to clipboard
   ./tools/tester_hub/scripts/08_ai_queue.sh copy-next

   # After fixing & verifying through the 5-layer gate, mark it fixed:
   ./tools/tester_hub/scripts/08_ai_queue.sh done AI-0001 --rev <new_git_rev>
   ```

---

## Optional: Auto-Start Automatically on Boot (`systemd --user`)

Once you've verified everything works manually and want your server + GPU-1 worker (and permanent tunnel) to stay running automatically across reboots — **no `sudo` required**:

```bash
# Preview the generated unit files first
./tools/tester_hub/scripts/07_install_systemd.sh --dry-run

# Install & start Hub + GPU-1 Worker
./tools/tester_hub/scripts/07_install_systemd.sh

# Or also auto-start your Permanent Cloudflare Named Tunnel:
./tools/tester_hub/scripts/07_install_systemd.sh --with-tunnel

# Optional: allow user services to start even before desktop login
loginctl enable-linger "$USER"
```

---

## Quick Troubleshooting FAQ

- **How do I check if everything is running, see my Admin Token, or stop it?**
  ```bash
  ./tools/tester_hub/scripts/06_status_and_stop.sh status
  ./tools/tester_hub/scripts/06_status_and_stop.sh logs server   # or: triage | tunnel
  ./tools/tester_hub/scripts/06_status_and_stop.sh stop
  ```
- **PS5 says "Missing Config":** Tester didn't place `tester.ini` at `/data/mariachii/tester.ini` (check exact lowercase filename).
- **PS5 says "Offline":** Check `06_status_and_stop.sh status` — make sure both **Server** and **Cloudflare Tunnel** are `RUNNING`, and test from your PC with `04_manage_testers.sh test-ps5 <file>`.
- **PS5 says "Outdated Build":** You set `min_git_rev` higher than their `eboot.bin` — either send them the new `eboot.bin` or clear the gate with `04_manage_testers.sh set-min-rev none`.
- **PS5 says "Revoked Key":** Their key was revoked — mint a fresh key if you want to re-invite them.
- **Can I open the dashboard on my phone?** Yes! As long as your phone is signed into the same **Tailscale** account and you picked your Tailscale IP in Step 1, open `http://<your-tailscale-ip>:8788/` in your phone browser and paste your Admin Login Token once.
- **Where are large captures stored, and will my HDD fill up?** Everything is stored in `TESTER_HUB_DATA_DIR` (your HDD). Once total size exceeds `TESTER_HUB_MAX_GB`, oldest unvetted captures are automatically pruned (LRU) while vetted AI tickets and Golden Bank items are preserved.
