# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Exercise real tester menu, recovery, ingestion, triage and Admin on loopback.

Run directly, outside CTest. The drivers and replay worker take the host
lock independently. Use --record-controls on a fresh directory to capture
the open-source scene-transition fixture before the first run.
No connection to any installed hub, tester profile or production directory.
"""
import argparse
import asyncio
import base64
from compression import zstd
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import random
import re
import secrets
import shutil
import socket
import sqlite3
import ssl
import struct
import subprocess
import sys
import tempfile
import time

import aiohttp
from aiohttp import web
from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/tester_hub"))
from server import DualHubServer, HubConfig
from test_tester_hub import make_minimal_mcrash_bytes
from triage_worker import process_available_jobs


def check(value, reason):
    if not value:
        raise RuntimeError(reason)


VALIDATION_FAILURE = re.compile(rb"\b(?:VUID-|Validation Error:|UNASSIGNED-.*[Ee]rror)")


def record_controls(build, directory):
    directory.mkdir(mode=0o700)
    (directory / "sd").mkdir(mode=0o700)
    rom = build / "ounce_roms/dm_scene_transition.nro"
    launch = [build / "mariachii-run-nro", rom, "--arg", "dm_scene_transition.nro --report-frames",
              "--sdmc", directory / "sd", "--pair-native", "--frames", "6", "--expect-exit",
              "--expect-rgb", "960,540,224,172,224,1"]
    replay = [build / "mariachii-replay"]
    for args in (launch + ["--capture-first", "one.mframe", "--capture-frame", "1", "--out", "final.png"],
                 launch + ["--capture-seq", "six.mseq", "6", "--capture-frame", "1", "--out", "final6.png"],
                 replay + ["one.mframe", "--expect-complete", "--expect-reference", "--out", "one.png"],
                 replay + ["six.mseq", "--seq", "--expect-reference", "--out", "all.png"]):
        memory = re.search(r"^MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text(), re.M)
        check(memory and int(memory[1]) >= 6000 * 1024, "insufficient host RAM for the next capture")
        process = subprocess.run(["flock", "-w", "240", "/tmp/mariachii_heavy.lock", *args],
                                 cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if process.returncode or VALIDATION_FAILURE.search(process.stdout):
            sys.stderr.buffer.write(process.stdout)
            raise RuntimeError("open-source capture or reference replay failed")


def check_startup_boundary():
    # PS5's entry point must not bypass the visible notice when loading a
    # shortcut or when the renderer cannot present it. The frontend alone
    # starts presence and invokes the tested handshake/recovery sequence.
    entry = (Path(__file__).resolve().parents[1] / "src/main.cpp").read_text()
    check("RunTesterStartupGate" in entry, "auto-launch lost its tester gate")
    for call in ("VerifyServerHandshake(", "UploadPendingCrashes(", "StartPresence(",
                 "tester::TesterStartup "):
        check(call not in entry, "headless startup bypasses the tester notice: " + call)


async def run_driver(build, root, *args, key="", native=False):
    exe = build / ("mariachii-sol-tester-session" if native else "mariachii-tester-quick-menu-test")
    proc = await asyncio.create_subprocess_exec(
        "flock", "-w", "240", "/tmp/mariachii_heavy.lock", str(exe), *args,
        cwd=root, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
    out, err = await proc.communicate((key + "\n").encode())
    sys.stderr.buffer.write(err)
    sys.stderr.flush()
    # Keep only opaque IDs. This is a loopback fixture with no public edge.
    with (root / "client-traces.tsv").open("a") as log:
        for trace, rid, edge in re.findall(
                rb"tester_route: trace=([0-9a-f]{32}) ref=([0-9a-f-]{36}) edge=(\S+)", err + out):
            check(edge == b"-", "loopback traffic claimed an edge")
            print(trace.decode(), rid.decode(), file=log, sep="\t")
    with (root / "client-hashes.tsv").open("a") as log:
        for fields in re.findall(
                rb"tester_proof: ref=([0-9a-f-]{36}) incident=([0-9a-f]{64}) "
                rb"role=([a-z0-9_]+) bytes=(\d+) sha256=([0-9a-f]{64})", err + out):
            print(b"\t".join(fields).decode(), file=log)
    output = out.decode()
    print(output, flush=True)
    check(proc.returncode == 0, f"client failed ({proc.returncode})")
    check(not VALIDATION_FAILURE.search(out + err), "sender-side Vulkan validation failure")
    if native:
        samples = re.findall(r"^R0([1-6]) menu_requested_ns=(\d+) audio_frames=(\d+)\.\.(\d+)$", output, re.M)
        for method, ns, start, end in samples:
            with (root / f"native-session-{method}/counters.json").open("x") as dst:
                json.dump([int(ns), int(start), int(end)], dst)
        hitch = re.findall(r"^R03 guest present=2 interval_us=(\d+)$", output, re.M)
        if "--guest-menu" in args or "--guest-paused" in args:
            check(len(hitch) == 1 and int(hitch[0]) >= 120000, ("missing guest delay", hitch))
            memory = re.findall(r"^R03 guest dm_free_mib=(\d+) total_mib=(\d+) measured_free_mib=(\d+)$",
                                output, re.M)
            check(len(memory) == 1 and memory[0][0] == memory[0][2] and int(memory[0][1]) == 1024,
                  ("stale guest memory sample", memory))
            (root / "native-session-3/hitch.json").write_text(json.dumps([int(hitch[0]), int(memory[0][2])]))
    return dict(re.findall(r"(R0\d) id=([0-9a-f-]+)", output))


async def feed(server, secret):
    async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as client:
        admin = f"http://127.0.0.1:{server.admin_port}/admin/api"
        async with client.post(admin + "/auth", json={"token": secret}) as response:
            check(response.status == 200, "local admin login")
        async with client.get(admin + "/feed") as response:
            result = await response.json()
        check(len(result["reports"]) == 6 and len(result["crashes"]) == 2, "feed sizes")
        return result


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def streamed_sequence(frames, root, large=False):
    """Enlarge only the open-source scene-transition fixture before capture.

    Frames 2–6 have 12 inline bytes and no queries or spans at the Core tail.
    Extend the inline array without changing any copy packet or offset. Each
    Core's inner zstd frame supplies its own size and integrity check. Keep all
    other sections byte-identical and never hold an expanded sequence in RAM.
    """
    source = frames / "six.mseq"
    check(source.stat().st_size < 2 << 20, "expected small six-frame source")
    seq = source.read_bytes()
    offsets = [m.start() for m in re.finditer(b"MFRAME04", seq)] + [len(seq)]
    check(seq.startswith(b"MSEQ01") and len(offsets) == 7, "expected six v4 frames")
    path = root / "streamed" / "six.mseq"
    path.parent.mkdir(mode=0o700)
    extra = (108 if large else 12) << 20
    rng = random.Random(2026)
    with path.open("xb") as target:
        target.write(seq[:offsets[1]])
        for i in range(1, 6):
            section = seq[offsets[i]:offsets[i + 1]]
            if i > 1 and not large:
                target.write(section)
                continue
            check(struct.unpack_from("<4I", section, 8) == (2, 0, 0, 0), "expected Core first")
            start = 8 + struct.calcsize("<4IQ")
            decoder = zstd.ZstdDecompressor()
            core = decoder.decompress(section[start:], max_length=2 << 20)
            check(decoder.eof and core.startswith(b"MFRAME01"), "unexpected frame core")
            version, flags, number = struct.unpack_from("<IIQ", core, 8)
            vertices, = struct.unpack_from("<I", core, 44)
            check(version == 4 and number == i + 1 and not vertices and not flags & ((1 << 29) | (1 << 27))
                  and struct.unpack_from("<III", core, len(core) - 24) == (12, 0, 0),
                  "expected a simple inline tail")
            compressor = zstd.ZstdCompressor(options={zstd.CompressionParameter.checksum_flag: 1})
            compressor.set_pledged_input_size(len(core) + extra)
            target.write(section[:start])
            target.write(compressor.compress(core[:-24] + struct.pack("<I", 12 + extra) + core[-20:]))
            for _ in range(extra // 65536):
                target.write(compressor.compress(rng.randbytes(65536)))
            target.write(compressor.flush())
            target.write(decoder.unused_data)
    added = extra * (5 if large else 1)
    check(added < path.stat().st_size < added + (4 << 20), "unexpected streamed fixture size")
    return path


def delta_box(index):
    x, y = 160 + 288 * index, 224 + 544 * (index % 2)
    return x, y, x + 96, y + 64


def delta_frames(frames, root):
    """Change only the six synthetic native images. Leave the replay source intact."""
    folder = root / "delta"
    folder.mkdir(mode=0o700)
    for name in ("one.mframe", "one.mframe.native", "six.mseq", "six.mseq.native"):
        with (frames / name).open("rb") as src, (folder / name).open("xb") as dst:
            shutil.copyfileobj(src, dst)
    native = folder / "six.mseq.native"
    check(native.stat().st_size == 56 + 6 * 1920 * 1080 * 4, "unexpected six-frame native layout")
    with native.open("r+b") as dst:
        bgra, *ids = struct.unpack("<7Q", dst.read(56))
        check(bgra in (0, 1) and ids == list(range(1, 7)), "expected ordered scene-transition frames")
        for i in range(6):
            left, top, right, bottom = delta_box(i)
            value = 224 if i % 2 else 32
            original = (value, 17 + 31 * i, value)
            sign = -1 if i % 2 else 1
            rgb = bytes(v + sign * d for v, d in zip(original, (16 + i * 8, 3 + i, 8 + i * 2)))
            pixel = (rgb[::-1] if bgra else rgb) + b"\xff"
            for y in range(top, bottom):
                offset = 56 + ((i * 1080 + y) * 1920 + left) * 4
                dst.seek(offset)
                check(dst.read(4 * (right - left)) == bytes((*original, 255)) * (right - left),
                      ("unexpected source pixels", i, y))
                dst.seek(offset)
                dst.write(pixel * (right - left))
    return folder


def check_delta(data, frame, index, reference):
    # Fixed predictions independent of the worker's diff and color conversion.
    colors = [(48, 20, 40), (200, 44, 214), (64, 84, 44), (184, 104, 210),
              (80, 148, 48), (168, 164, 206)]
    heat = [(128, 0, 0), (192, 22, 0), (255, 86, 0), (255, 150, 0), (255, 214, 66), (255, 255, 162)]
    box = delta_box(index)
    native = reference.copy()
    native.paste(colors[index], box)
    expected = Image.new("RGB", (1920, 1080))
    expected.paste(heat[index], box)
    with Image.open(data / frame["diff"]) as actual:
        check(actual.size == expected.size and
              ImageChops.difference(actual.convert("RGB"), expected).getbbox() is None,
              ("heatmap disagrees with known patch", index))
    metrics = frame["metrics"]
    fraction = 96 * 64 / (1920 * 1080)
    check(metrics["mae"] == round((27 + 11 * index) * fraction / 3, 6) and
          metrics["max_channel_diff"] == 16 + 8 * index and
          metrics["diff_pct"] == round(100 * fraction, 6), ("wrong patch metrics", index, metrics))
    return native


def verify_sender(data, receipts):
    """Reopen the committed records independently of the ingest process."""
    sent = {}
    for line in (data.parent / "client-hashes.tsv").read_text().splitlines():
        rid, incident, role, size, sha = line.split("\t")
        key = (rid, incident, role)
        check(key not in sent, ("repeated acknowledgement", role))
        sent[key] = [int(size), sha]
    path = data / "hub.sqlite3"
    check(all(not os.path.lexists(str(path) + ext) for ext in ("-wal", "-journal")),
          "close and checkpoint the disposable receiver before independent verification")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for case, entry in receipts.items():
            rid = entry["id"]
            if case in ("R07", "R08"):
                text, = db.execute("SELECT meta_json FROM crashes WHERE id=?", (rid,)).fetchone()
                incident = json.loads(text)["incident_id"]
                raw = text.encode()
                expected = {"meta": [len(raw), hashlib.sha256(raw).hexdigest()]}
            else:
                text, = db.execute("SELECT diagnostics_json FROM reports WHERE id=?", (rid,)).fetchone()
                receipt = json.loads(text)["receipt"]
                incident = receipt["incident_id"]
                expected = {"meta": [receipt["meta"]["bytes"], receipt["meta"]["sha256"]]}
                if receipt["uncompressed_size"]:
                    expected["raw"] = [receipt["uncompressed_size"], receipt["payload_sha256"]]
            for name, values in entry["files"].items():
                file = Path(name)
                role = {".mcrash": "bundle", ".zst": "zstd"}.get(file.suffix, file.stem)
                check(role not in expected, ("repeated file role", case, role))
                expected[role] = values
            for role, values in expected.items():
                check(sent.pop((rid, incident, role), None) == values, ("sender byte or hash mismatch", case, role))
    check(not sent, "unexpected acknowledgements")
    print("PASS sender hashes for every file, raw replay and metadata document after shutdown")


def verify(server, rows, ids, frames, bundle, late_frame, streamed=None, delta=False, native=False, guest=False):
    data = server.db.data_dir
    receipts = {}
    check({r["id"] for r in rows["reports"]} == set(ids.values()), "feed disagrees with client")
    for row in rows["crashes"]:
        r = server.db.get_crash(row["id"])
        case = {"mcrash": "R07", "unclean_exit": "R08"}[r["kind"]]
        check(r["triage_status"] == "done", (case, r.get("triage_error")))
        check(case in r["meta"]["prior_session"]["title"], (case, "prior provenance"))
        check(not r["ai_ticket_id"], "unrequested promotion")
        if case == "R07":
            check((data / r["bundle_relpath"]).read_bytes() == bundle, "bundle changed")
        else:
            check(not r["bundle_relpath"] and not r["bundle_bytes"], "false dump")
        receipts[case] = {"id": row["id"], "git_rev": r["git_rev"], "result": r["triage_status"]}
    for case, rid in sorted(ids.items()):
        i = int(case[-1])
        clip_expected = native and i == 4
        live = clip_expected or guest in ("menu", "paused") or (guest == "flicker" and i == 2)
        marker = 3 if live and i == 3 else 1 if live else 0
        r = server.db.get_report(rid)
        paused_only = native and ((guest == "paused" and i != 2) or i >= 4)
        requested_replay = i <= 3 and not paused_only
        check(r["triage_status"] == ("done" if requested_replay else "none"), (case, r["triage_error"]))
        stalled = i == 6 and not late_frame and not paused_only
        fallback = paused_only or stalled
        check(r["status"] == ("partial" if stalled else "done"), (case, r["status"]))
        check(not r["chunks"] and not r["ai_ticket_id"] and not r["golden_entry_id"], "orphans")
        d = r["diagnostics"]
        e = r["evidence"]
        check(r["category"] == ["graphics", "flicker", "performance", "audio_input_softlock"][min(i,4)-1],
              (case, "category"))
        check(case in r["notes"], (case, "annotation"))
        check(e["partial"] == stalled and e["paused_fallback"] == fallback and
              e["paused_only"] == paused_only and not e["diagnostics_only"], (case, e))
        paused = r["screenshot_relpath"] if fallback else r.get("paused_relpath")
        check(paused and (not fallback or not r.get("paused_relpath")), (case, "paused image count"))
        if paused_only:
            capture = d["capture"]
            check(capture["paused_only"] is True and capture["paused_fallback"] is True and
                  capture["diagnostics_only"] is False and not capture["capture_error"] and
                  capture["native_frame_ids"] == [] and not d.get("replay_source_ids") and
                  "observed_after_resume" not in d and "capture_window_ms" not in d and
                  "replay_stream_bytes" not in d, (case, "unexpected live capture", capture))
            check(capture["requested_frames"] == capture["native_frames"] == e["requested_frames"] ==
                  e["native_frames"] == e["compared_frames"] == e["replayed_frames"] == 0 and
                  capture["requested_payload"] == e["requested_payload"] == r["payload_type"] == "none" and
                  not r.get("burst_relpaths") and not r["payload_relpath"] and len(r["frames"]) == 1,
                  (case, "unexpected attachments", e))
            frame = r["frames"][0]
            check(frame["paused"] and frame["native"] == paused and not frame["id"] and not frame["replay"] and
                  not frame["verified"] and not frame["diff"], (case, "paused image misclassified", frame))
        with Image.open(data / paused) as screen:
            if native:
                # Read back the untouched Vulkan target separately before opening
                # Sol. Keep the renderer's anti-aliased edges in the comparison.
                session = data.parent / f"native-session-{i}"
                ns, low, high = json.loads((session / "counters.json").read_text())
                check(d["menu_requested_ns"] == ns and low <= d["audio"]["output_frames"] <= high and
                      d["audio"]["recorded"] == clip_expected, (case, "wrong incident time or audio counters"))
                check(r["notes"] == case and r["title"] == f"Sol {case} fixture", (case, "Jardín note"))
                with Image.open(session / "initial.png") as before:
                    clean = before.convert("RGB")
                if live:
                    check(int(d["status"]["present"]) == marker, (case, "wrong incident frame"))
                    check([clean.getpixel((x, 540)) for x in (120, 960, 1800)] ==
                          [(0, 0, 0), (108, 94, 108), (255, 255, 255)], "wrong guest pause frame")
                else:
                    check(clean.getpixel((960, 320)) == (20, 38, 71) and
                          clean.getpixel((960, 760)) == (255, 217, 71), "wrong synthetic surface")
                check(screen.size == clean.size == (1920, 1080) and
                      ImageChops.difference(screen.convert("RGB"), clean).getbbox() is None,
                      (case, "paused image was not the original render"))
            else:
                color = (19, 200 + i, 137)
                check(screen.size == (1920, 1080) and screen.convert("RGB").getextrema() ==
                      tuple((c, c) for c in color), (case, "wrong paused image"))
        if i >= 4:
            check(e["symptom"] == ["audio", "input", "softlock"][i - 4], "symptom")
        if i == 3 and live:
            actual_us, measured_free = json.loads((session / "hitch.json").read_text())
            check(len(d["history"]) == 1 and d["history"][0][0] == "3" and
                  abs(d["history"][0][1] - actual_us) <= 1,
                  ("wrong measured guest frame time", actual_us, d["history"]))
            check(d["dm_total_mib"] == 1024 and 0 < measured_free == d["dm_free_mib"] < 1024 and
                  d["history"][0][3] == d["status"]["dm_free_mib"] == d["dm_free_mib"],
                  ("memory pressure missing from the incident history", d["history"]))
        elif i == 3:
            check(len(d["history"]) == 180 and d["history"][-3][:4] == ["198", 120500, 8100, 87],
                  ("lost incident", d["history"][-3]))
        if native and i in (2, 4):
            check(d["step_input"] == {"dpad": 1, "left": 1, "right": 1, "buttons": 0x4001,
                                      "frames": 60 if i == 4 else 6}, (case, "selected controls"))
        if i == 4:
            a = d["audio"]
            check(a["underrun_grains"] == (0 if native else 12) and a["recorded"] == clip_expected, "audio")
            if clip_expected:
                clip = a["clip"]
                check(a["game_frames"] == 60 and a["first_present"] == "2" and a["last_present"] == "61"
                      and clip["encoding"] == "pcm_s16le" and clip["sample_rate"] == 48000
                      and clip["channels"] == 2, "wrong sound interval or encoding")
                pcm = base64.b64decode(clip["data"], validate=True)
                check(len(pcm) == 4 * clip["frames"] and 0 < clip["frames"] <= 240000, "invalid stereo length")
                signal = [(l, r) for l, r in struct.iter_unpack("<hh", pcm) if l or r]
                check(len(signal) >= 2000 and all(abs(l+r) <= 1 for l, r in signal),
                      (case, "recording missing guest stereo or contaminated by menu sounds", len(signal)))
                print("PASS 60 new Audio frames, stereo samples", len(pcm) // 4, "nonzero", len(signal))
        if i == 5:
            custom = bool(live or not native)
            check(d["controller_styles"] == ([1] if live else [3]) and "buttons" not in d and d["input"] == {
                "custom_mapping": custom, "a_source_index": 0 if custom else 1,
                "b_source_index": 1 if custom else 0, "touch_mode": 2 if custom else 0}, "input")
        if stalled:
            check(int(d["observed_after_resume"]) == int(d["status"]["present"]) == (marker or 200) and
                  int(d["capture_window_ms"]) >= 500, "stalled-guest evidence")
        elif i == 6 and not paused_only:
            check(int(d["observed_after_resume"]) == 201 and int(d["status"]["present"]) == 200 and
                  int(d["capture_window_ms"]) == 490, "late frame was dropped or misattributed")
        n = 6 if i == 2 else 1
        if live:
            new_frames = [] if fallback else [str(marker + 1 + j) for j in range(n)]
            check(d["capture"]["native_frame_ids"] == new_frames, (case, "guest screenshot ID"))
        if requested_replay:
            # Check independently recorded replay numbers against the headers
            # seen at replay time, before using them with an older dashboard.
            source_ids = d.get("replay_source_ids")
            check(source_ids == d["capture"]["native_frame_ids"] == r["triage"]["replay_frame_ids"],
                  (case, "replay source identity", source_ids))
            replay = (streamed or frames / "six.mseq") if n == 6 else frames / "one.mframe"
            packed = data / r["payload_relpath"]
            check(digest(packed) == r["compressed_sha256"], "compressed hash")
            with zstd.open(packed, "rb") as recovered:
                raw = hashlib.file_digest(recovered, "sha256").hexdigest()
                stream = d["replay_stream_bytes"]
                peak = d["replay_peak_queued_bytes"]
                check(stream == recovered.tell() and 0 < peak <= min(stream, 16 << 20),
                      (case, "capture bypassed live writer", stream, peak, recovered.tell()))
                check(0 <= d["replay_longest_wait_us"] <= d["replay_queue_wait_us"],
                      (case, "capture queue timing"))
                print(case, "queue wait us", d["replay_queue_wait_us"], "longest",
                      d["replay_longest_wait_us"], "peak bytes", peak)
                if live:
                    # No input file exists. verify_sender also compares this
                    # digest to the sender's independently logged preflight.
                    check(raw == d["receipt"]["payload_sha256"] and recovered.tell() == r["uncompressed_size"],
                          "guest output changed in transit")
                    early = d["replay_before_last_bytes"]
                    # A sequence header alone is insufficient. At least one
                    # frame must reach the writer before the sixth is selected.
                    check((64 < early < stream) if n > 1 else early == 0, (case, "buffered sequence", early))
                    print(case, "live stream bytes", stream, "before last", early, "peak queued", peak)
                else:
                    check(raw == digest(replay) and recovered.tell() == replay.stat().st_size,
                          "payload differs from source")
            check(e["compared_frames"] == len(r["frames"]) == n, (case, "compared", e))
            check(not r["vuid_count"] and not r["nan_count"], "validation")
            for index, frame in enumerate(r["frames"]):
                check(frame["verified"] and int(frame["id"]) == index + marker + 1 and frame["diff"], "pair")
                reference = frames / (f"all_f{index:02}.png" if n == 6 else "one.png")
                with Image.open(reference) as original:
                    replay_rgb = original.convert("RGB")
                    native_rgb = check_delta(data, frame, index, replay_rgb) if delta and n == 6 else replay_rgb
                    for kind, expected in (("native", native_rgb), ("replay", replay_rgb)):
                        with Image.open(data / frame[kind]) as actual:
                            check(actual.size == expected.size == (1920, 1080) and
                                  ImageChops.difference(actual.convert("RGB"), expected).getbbox() is None,
                                  (case, kind, index))
        else:
            check(not r["payload_relpath"], "unexpected replay upload")
            if not fallback:
                with Image.open(data / r["screenshot_relpath"]) as screen, Image.open(frames / "one.png") as expected:
                    check(screen.size == expected.size == (1920, 1080) and
                          ImageChops.difference(screen.convert("RGB"), expected.convert("RGB")).getbbox() is None,
                          (case, "wrong native image"))
        receipts[case] = {"id": rid, "result": r["triage_status"], "evidence": e}
    for case, entry in receipts.items():
        folder = data / "reports" / entry["id"]
        paths = list(folder.glob("*")) if folder.is_dir() else [data / "crashes" / (entry["id"]+".mcrash")]
        entry["files"] = {str(p.relative_to(data)): [p.stat().st_size, digest(p)]
                          for p in paths if p.is_file()}
    check(len(receipts) == 8, "distinct cases")
    return receipts


def certificate(folder, address):
    """Create a short-lived trust fixture only for the local test process."""
    cert, key = folder / (address + ".crt"), folder / (address + ".key")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-subj", "/CN=local-sol-test", "-addext", "subjectAltName=IP:" + address,
                    "-keyout", str(key), "-out", str(cert)], check=True, stderr=subprocess.PIPE)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return context, cert.read_bytes()


async def tls_port(server, context):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    site = web.SockSite(server._ingest_runner, sock, ssl_context=context)
    await site.start()
    server.config.public_ingest_url = f"https://127.0.0.1:{port}"
    return port


class RetryFault:
    """Disconnect the first process only. The second always uses the real handlers."""

    def __init__(self, server, streamed):
        self.db = server.db
        self.streamed = streamed
        self.large = bool(streamed and streamed.stat().st_size > 512 << 20)
        self.chunk_bytes = (12 if self.large else 8) << 20
        self.active = True
        self.lost = []
        self.prefix = b""
        self.paused_offline = False
        self.acks = []
        self.completed = []
        server.ingest_app.middlewares.insert(0, self.interrupt)

    @web.middleware
    async def interrupt(self, request, handler):
        rid = request.match_info.get("id")
        if not rid or self.db.get_report_resume_status(rid)["payload_type"] != "mseq":
            return await handler(request)
        check(request.secure, "expected local TLS")
        index = request.match_info.get("idx")
        complete = request.path.endswith("/complete")
        if self.streamed and self.active:
            if index == "1":
                # Read a real prefix before the hub can buffer or commit the body.
                prefix = await request.content.readexactly(16384)
                check(not request.content.is_eof() and len(prefix) < request.content_length and
                      (not self.prefix or self.prefix == prefix), "expected an unfinished second chunk")
                self.prefix = prefix
                self.lost.append(rid)
            if self.lost:
                # Model a link outage including resume queries and /pause.
                # A delivered pause would explicitly release the partial files.
                self.paused_offline |= request.path.endswith("/pause")
                request.transport.abort()
                return web.Response(status=503)
        response = await handler(request)
        if response.status == 200:
            if index is not None:
                self.acks.append((rid, int(index)))
            if complete:
                self.completed.append(rid)
                if self.active and not self.streamed:
                    # Lose the reply only after the service commits the ticket.
                    self.lost.append(rid)
                    request.transport.abort()
        return response

    def reconnect(self, root):
        # libcurl may retry once on a fresh socket when the pooled connection vanishes.
        check(3 <= len(self.lost) <= 6 and len(set(self.lost)) == 1, "retries on one ticket")
        rid = self.lost[0]
        if self.streamed:
            check(self.paused_offline and not self.completed and self.acks == [(rid, 0)],
                  "only the first chunk should have been acknowledged")
            row = self.db.get_report(rid)
            check(row["status"] == "receiving" and not row["completed_at"] and len(row["chunks"]) == 1,
                  "partial upload was lost or marked complete")
            part = row["chunks"][0]
            path = self.db.data_dir / part["relpath"]
            check(part["chunk_idx"] == 0 and path.stat().st_size == part["byte_size"] == self.chunk_bytes and
                  digest(path) == part["sha256"], "first chunk changed")
            pending = list((root / "outbox").glob("*.mseq"))
            check(len(pending) == 1 and digest(pending[0]) == digest(self.streamed),
                  "incomplete local copy after link loss")
        self.active = False
        return rid

    def verify_retry(self, rid):
        if not self.streamed:
            print(f"PASS {len(self.lost)} lost replies and user retry in a new process kept one R02 receipt")
            return
        row = self.db.get_report(rid)
        count = (row["compressed_size"] + self.chunk_bytes - 1) // self.chunk_bytes
        check(count == row["total_chunks"] and count >= 2 and self.completed == [rid] and
              self.acks == [(rid, i) for i in range(count)], "duplicate or missing chunks after retry")
        if self.large:
            check(row["compressed_size"] > 256 << 20 and row["uncompressed_size"] > 512 << 20,
                  "large test must cross both default limits")
        check(row["completed_at"] and not row["chunks"] and
              not (self.db.data_dir / "tmp_chunks" / rid).exists(), "resumed transfer left partial files")
        with (self.db.data_dir / row["payload_relpath"]).open("rb") as saved:
            saved.seek(self.chunk_bytes)
            check(saved.read(len(self.prefix)) == self.prefix, "resumed at the wrong byte")
        print(f"PASS R02 lost the link {len(self.lost)} times during chunk two, resumed after relaunch "
              f"with one receipt, {count} chunks and no retransmission of chunk one")


async def tls_driver(build, frames, root, server, secret, args, interrupted, native):
    # Never use a real tester or alter the system trust store. Exercise the
    # hub-generated INI, including the same host pin and CA checks as the PS5.
    ca, ini = root / "disposable-ca.pem", root / "loopback.ini"
    admin = f"http://127.0.0.1:{server.admin_port}/admin/api/testers"
    try:
        async with aiohttp.ClientSession(headers={"Authorization": "Bearer " + secret}) as client:
            with tempfile.TemporaryDirectory(dir=root) as home:
                good, trusted = certificate(Path(home), "127.0.0.1")
                wrong, other = certificate(Path(home), "127.0.0.2")
            port = await tls_port(server, wrong)
            async with client.post(admin, json={"name": "Sol loopback"}) as resp:
                check(resp.status == 200, "create disposable account")
                record = await resp.json()
            ini.write_text(record["ini"])
            ca.write_bytes(other)
            await run_driver(build, root, "--reject-certificate", str(port))
            ca.unlink()
            port = await tls_port(server, good)
            async with client.get(f"{admin}/{record['tester']['id']}/ini") as resp:
                check(resp.status == 200, "download fresh local profile")
                ini.write_bytes(await resp.read())
            await run_driver(build, root, "--reject-certificate", str(port))
            ca.write_bytes(other)
            await run_driver(build, root, "--reject-certificate", str(port))
            ca.write_bytes(trusted)
            print("PASS TLS rejects wrong identity, missing CA and wrong CA before recovery")
            start = time.monotonic()
            if interrupted is None:
                ids = await run_driver(build, root, "--loopback-tls", str(port), str(frames), *args, native=native)
            else:
                with tempfile.TemporaryDirectory(dir=root) as staging:
                    inputs = frames
                    if interrupted.streamed:
                        inputs = Path(staging)
                        for name in ("one.mframe", "one.mframe.native", "six.mseq.native"):
                            (inputs / name).symlink_to(frames / name)
                        (inputs / "six.mseq").symlink_to(interrupted.streamed)
                    ids = await run_driver(build, root, "--interrupt-tls", str(port), str(inputs), *args, native=native)
                check(set(ids) == {"R01"} and (root / "outbox/pending_report").is_file(),
                      "unconfirmed Flicker should stay in the local queue")
                ticket = interrupted.reconnect(root)
                later = await run_driver(build, root, "--retry-tls", str(port), str(frames), *args, native=native)
                check(later.get("R02") == ticket and "R01" not in later, "duplicate delivery after restart")
                ids.update(later)
                interrupted.verify_retry(ticket)
            print(f"TLS client time {time.monotonic()-start:.3f}s")
            return ids
    finally:
        ini.unlink(missing_ok=True)
        ca.unlink(missing_ok=True)


async def run(build, frames, root, browser, late_frame, tls=False, retry=False, mid_upload=False, delta=False,
              native=False, large=False, guest=False):
    check(not guest or (native and not (delta or retry or mid_upload)), "guest requires an unmodified native run")
    check(not (retry or mid_upload) or tls, "the restart tests require --tls")
    check(not large or (mid_upload and native), "--large needs --native-menu --mid-upload --tls")
    check(not native or (tls and not late_frame), "the native menu needs TLS and a real clock")
    check_startup_boundary()
    root.mkdir(mode=0o700)
    if native:
        (root / "ui").mkdir()
        (root / "ui/assets").symlink_to(Path(__file__).resolve().parents[1] / "ui/assets", target_is_directory=True)
    captures = delta_frames(frames, root) if delta else frames
    (root / "outbox").mkdir()
    (root / "crashes").mkdir()
    secret = secrets.token_urlsafe(32)
    cfg = HubConfig(data_dir=root / "data", qa_dir=root / "qa", ingest_host="127.0.0.1", ingest_port=0,
                    admin_host="127.0.0.1", admin_port=0, admin_token=secret, max_gb=2.0, rate_limit_rpm=500,
                    min_git_rev="", public_ingest_url="https://unused.invalid", large_replays=large)
    server = DualHubServer(cfg)
    streamed = streamed_sequence(frames, root, large) if mid_upload else None
    interrupted = RetryFault(server, streamed) if retry or mid_upload else None
    observed = {}

    @web.middleware
    async def trace_response(request, handler):
        response = await handler(request)
        trace = response.headers.get("X-Mariachii-Trace")
        if trace:
            item = json.loads(response.body)
            rid = request.match_info.get("id") or item.get("report_id") or item.get("crash_id")
            check(rid and trace not in observed, "unbound or reused origin trace")
            observed[trace] = rid
        return response

    server.ingest_app.middlewares.insert(0, trace_response)
    await server.start()
    inspector = None
    try:
        bundle = make_minimal_mcrash_bytes()
        (root / "crashes/bound_1167001.mcrash").write_bytes(bundle)
        await run_driver(build, root, "--seed")
        if browser:
            inspector = await start_browser(server, secret, browser, root, "live", delta, guest)
        args = ["--late-frame"] if late_frame else [f"--guest-{guest}"] if guest else []
        if tls:
            ids = await tls_driver(build, captures, root, server, secret, args, interrupted, native)
        else:
            async with aiohttp.ClientSession() as client:
                async with client.post(f"http://127.0.0.1:{server.admin_port}/admin/api/testers",
                                       headers={"Authorization": "Bearer " + secret},
                                       json={"name": "Sol loopback"}) as resp:
                    key = (await resp.json())["tester"]["tester_key"]
            start = time.monotonic()
            ids = await run_driver(build, root, "--loopback", str(server.ingest_port), str(captures), *args, key=key)
            print(f"Client time {time.monotonic()-start:.3f}s")
        check(len(ids) == 6 and not list((root/"outbox").iterdir()), "six receipts, empty outbox")
        await feed(server, secret)
        if inspector:
            inspector.stdin.write(b"submitted\n")
            await inspector.stdin.drain()
            check(await asyncio.wait_for(inspector.stdout.readline(), 30) == b"pending\n",
                  "live pending evidence before triage")
        jobs = await asyncio.to_thread(process_available_jobs, server.db, replay_bin=build / "mariachii-replay")
        print("Worker", jobs)
        evidence = verify(server, await feed(server, secret), ids, frames, bundle, late_frame, streamed, delta, native, guest)
        traces = [line.split("\t") for line in (root / "client-traces.tsv").read_text().splitlines()]
        check(len(traces) == len(dict(traces)) and all(observed.get(t) == r for t, r in traces),
              "client and service trace mismatch")
        check({rid for _, rid in traces} == {item["id"] for item in evidence.values()},
              "a ticket is missing its client-side origin correlation")
        if not retry:
            check(dict(traces) == observed, "missing origin acknowledgement")
        print(f"PASS {len(traces)} matched response traces across eight tickets, loopback only")
        if delta:
            print("PASS six predicted nonzero MAEs and full-resolution heatmaps against pristine replays")
        (root / "local-receipts.json").write_text(json.dumps(evidence, indent=2, sort_keys=True))
        if guest == "paused":
            print("PASS frozen delivery, explicit Flicker and Audio intervals, two prior sessions")
        else:
            print("PASS eight loopback receipts, six replay pairs, prior contexts and disk contents")
        if inspector:
            await finish_browser(inspector)
    finally:
        if inspector and inspector.returncode is None:
            inspector.stdin.close()
            await inspector.wait()
        await server.stop()
    server = DualHubServer(cfg)
    await server.start()
    try:
        fresh = verify(server, await feed(server, secret), ids, frames, bundle, late_frame, streamed, delta, native, guest)
        check(evidence == fresh, "durable feed after restart")
        print("PASS fresh hub process state and new private admin session")
        if browser:
            await finish_browser(await start_browser(server, secret, browser, root, "fresh", delta, guest))
        if browser and guest != "paused":
            # Simulate loss of the third native frame only in this disposable
            # run. Later pairs must still use their own original frame IDs.
            middle = root / "data" / "reports" / ids["R02"] / "burst_1.png"
            held = root / "withheld.png"
            middle.rename(held)
            try:
                await finish_browser(await start_browser(server, secret, browser, root, "gap", delta, guest))
            finally:
                held.rename(middle)
            restored = verify(server, await feed(server, secret), ids, frames, bundle, late_frame, streamed, delta, native, guest)
            check(evidence == restored, "gap test changed the underlying report")
    finally:
        await server.stop()
    verify_sender(root / "data", evidence)


async def start_browser(server, secret, script, root, mode, delta=False, guest=False):
    control = "--delta" if delta else "--guest-flicker" if guest else ""
    p = await asyncio.create_subprocess_exec("node", str(script), str(server.admin_port), mode,
                                             *([control] if control else []),
                                             cwd=root, stdin=asyncio.subprocess.PIPE,
                                             stdout=asyncio.subprocess.PIPE)
    p.stdin.write((secret + "\n").encode())
    await p.stdin.drain()
    check(await asyncio.wait_for(p.stdout.readline(), 30) == b"ready\n", "browser login")
    return p


async def finish_browser(p):
    out, _ = await asyncio.wait_for(p.communicate(b"inspect\n"), 100)
    print(out.decode(), flush=True)
    check(p.returncode == 0, "browser inspector")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("frames", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--record-controls", action="store_true", help="capture a fresh open-source controls directory")
    cli.add_argument("--browser", type=Path)
    cli.add_argument("--late-frame", action="store_true", help="deliver a native image 10 ms before timeout")
    cli.add_argument("--tls", action="store_true", help="exercise loopback HTTPS and disposable CA checks")
    cli.add_argument("--native-menu", action="store_true",
                     help="use the optional mariachii-sol-tester-session target with Vulkan and scripted inputs")
    cli.add_argument("--delta", action="store_true", help="add six known mismatches to disposable native copies")
    cli.add_argument("--large", action="store_true", help="use a 540 MiB six-frame fixture and the opt-in limits")
    live = cli.add_mutually_exclusive_group()
    live.add_argument("--guest-flicker", action="store_const", const="flicker", dest="guest",
                      help="run an A64 guest during the native Flicker test")
    live.add_argument("--guest-menu", action="store_const", const="menu", dest="guest",
                      help="capture real A64 replays for graphics, flicker and performance, then manually send")
    live.add_argument("--guest-paused", action="store_const", const="paused", dest="guest",
                      help="test still-only graphics and performance alongside explicit Flicker and Audio captures")
    faults = cli.add_mutually_exclusive_group()
    faults.add_argument("--retry", action="store_true", help="lose Flicker replies and retry after client relaunch")
    faults.add_argument("--mid-upload", action="store_true", help="disconnect during Flicker chunk two, then resume")
    a = cli.parse_args()
    if a.record_controls:
        record_controls(a.build.resolve(), a.frames.absolute())
    asyncio.run(run(a.build.resolve(), a.frames.resolve(), a.output.resolve(),
                    a.browser.resolve() if a.browser else None, a.late_frame, a.tls, a.retry, a.mid_upload, a.delta,
                    a.native_menu, a.large, a.guest))
