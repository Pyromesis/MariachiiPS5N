#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the Admin UI on a new private loopback hub. No existing hub or data is accepted."""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import struct
import sys
import tempfile

import aiohttp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools" / "tester_hub"))
from server import DualHubServer, HubConfig  # noqa: E402
from test_tester_hub import make_minimal_mcrash_bytes, make_png_bytes  # noqa: E402


async def seed(hub, client):
    primary = hub.db.mint_tester("Amber")
    second = hub.db.mint_tester("Blue")
    retired = hub.db.mint_tester("Coral")
    hub.db.revoke_tester(retired["id"])
    hwids = {
        primary["id"]: hashlib.sha256(b"sol-admin-primary").hexdigest(),
        second["id"]: hashlib.sha256(b"sol-admin-second").hexdigest(),
    }

    async def post(route, tester=primary, **kwargs):
        headers = {
            "Authorization": "Bearer " + tester["tester_key"],
            "X-Mariachii-Hardware-Id": hwids[tester["id"]],
        }
        async with client.post(f"http://127.0.0.1:{hub.ingest_port}/v1/{route}", headers=headers,
                               allow_redirects=False, **kwargs) as response:
            if response.status != 200:
                raise RuntimeError(f"Local {route} fixture failed ({response.status})")
            return await response.json()

    # Bind primary hardware_id before reporting without starting play_clock tracking yet.
    await post("handshake", primary, json={"session_state": "menu", "hardware_id": hwids[primary["id"]]})

    async def report(title, incident, audio):
        capture = dict(symptom="audio", native_frame_ids=[], requested_frames=0, native_frames=0,
                       requested_payload="none", paused_only=True, paused_fallback=True,
                       diagnostics_only=False, capture_error="")
        meta = dict(incident_id=incident * 64, category="audio_input_softlock", title=title,
                    payload_type="none", diagnostics=dict(capture=capture, audio=audio))
        if audio.get("recorded"):
            meta["diagnostics"]["step_input"] = dict(frames=60, buttons=0x4101, dpad=1, left=3, right=6)
        data = aiohttp.FormData()
        data.add_field("meta", io.BytesIO(json.dumps(meta).encode()), content_type="application/json")
        data.add_field("screenshot", make_png_bytes((52, 167, 87)), filename="image.png")
        return (await post("reports", data=data))["report_id"]

    before = await report("Earlier counters", "a", {"recorded": False})
    for tester, minutes in ((primary, 90), (primary, 90), (primary, 1), (second, 30)):
        await post("handshake", tester, json={"session_state": "playing",
                                            "play_clock": {"id": "a" * 32, "active_ms": minutes * 60000}})

    # Stereo samples at the start, seek point and final frame have distinct signs.
    pcm = bytearray(96001 * 4)
    for index, left, right in ((0, -16384, 8192), (48000, 4096, -2048), (96000, -1024, 512)):
        struct.pack_into("<hh", pcm, index * 4, left, right)
    audio = dict(recorded=True, game_frames=60, first_present="910", last_present="969",
                 clip=dict(encoding="pcm_s16le", sample_rate=48000, channels=2, frames=96001,
                           data=base64.b64encode(pcm).decode("ascii")))
    target = await report("Stereo interval", "b", audio)
    blob = make_minimal_mcrash_bytes()
    crash = aiohttp.FormData()
    crash.add_field("meta", json.dumps(dict(kind="mcrash", title="Queued analysis",
                                            sha256=hashlib.sha256(blob).hexdigest())),
                    content_type="application/json")
    crash.add_field("bundle", blob, filename="sample.mcrash")
    pending = (await post("crashes", data=crash))["crash_id"]
    vet = hub.db.vet_item(kind="report", item_id=before, action="vet", hint="Fixed audio counter fixture")
    fixed_ticket = vet["ai_ticket_id"]
    hub.db.update_ai_ticket_status(fixed_ticket, "fixed", fixed_in_rev="fix0001")
    return dict(target=target, before=before, pending=pending, processed_ticket=fixed_ticket)


async def exercise(root):
    secret = secrets.token_hex(32)
    cfg = HubConfig(data_dir=root / "data", qa_dir=root / "qa", admin_token=secret,
                    ingest_host="127.0.0.1", admin_host="127.0.0.1", ingest_port=0, admin_port=0)
    hub = DualHubServer(cfg)
    await hub.start()
    try:
        async with aiohttp.ClientSession(trust_env=False) as client:
            ids = await seed(hub, client)
        env = {k: os.environ[k] for k in ("PATH", "NODE_PATH", "CHROMIUM_BIN", "PLAYWRIGHT_BROWSERS_PATH",
                                         "LANG", "HOME") if k in os.environ}
        env.update(TMPDIR=str(root), XDG_CONFIG_HOME=str(root / "config"), XDG_CACHE_HOME=str(root / "cache"))
        child = await asyncio.create_subprocess_exec(
            "node", str(HERE / "sol_admin_features_test.cjs"), cwd=root, env=env, stdin=asyncio.subprocess.PIPE)
        try:
            body = json.dumps(dict(ids, token=secret, port=hub.admin_port)).encode()
            await asyncio.wait_for(child.communicate(body), 90)
        finally:
            if child.returncode is None:
                child.kill()
                await child.wait()
        if child.returncode:
            raise RuntimeError("Admin browser assertions failed")
        if (hub.db.get_report(ids["target"]) or (cfg.data_dir / "reports" / ids["target"]).exists()
                or not hub.db.get_report(ids["before"]) or not hub.db.get_crash(ids["pending"])):
            raise RuntimeError("Unexpected report retention after browser confirmation")
        print("PASS disposable hub state after deletion")
    finally:
        await hub.stop()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scratch", required=True, type=Path, help="Existing private temporary directory")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="admin-check-", dir=args.scratch.resolve(strict=True)) as tmp:
        asyncio.run(exercise(Path(tmp)))
