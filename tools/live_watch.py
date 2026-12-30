#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Token-efficient local 1 Hz PS5 Pro console watcher, launcher, and autonomous pad driver.

Runs all 1 Hz screenshot/telemetry polling locally in Python (zero LLM token cost) and
emits compact JSON summaries plus stitched 2x2 contact sheets so the coordinator only
needs to visually inspect 1-2 images per title.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

if __package__:
    from . import debug_client, hot_lab, ps5_lock
else:
    import debug_client  # noqa: E402
    import hot_lab  # noqa: E402
    import ps5_lock  # noqa: E402

DEFAULT_HOST = hot_lab.DEFAULT_HOST
DEFAULT_PORT = 6546


def try_status(host: str, port: int, timeout: float = 4.0) -> dict[str, Any] | None:
    try:
        kind, text = debug_client.send_cmd(host, port, "status", timeout=timeout)
        if kind == "text":
            return json.loads(text)
    except Exception:
        return None
    return None


def try_screenshot(host: str, port: int, scale: int = 3, timeout: float = 8.0) -> Any:
    from PIL import Image
    try:
        kind, data = debug_client.send_cmd(host, port, f"screenshot {scale}", timeout=timeout)
        if kind != "bin" or not isinstance(data, (bytes, bytearray)):
            return None
        return Image.open(io.BytesIO(bytes(data))).convert("RGB")
    except Exception:
        return None


def try_pad(host: str, port: int, buttons: str, ms: int = 140, ls: str = "", rs: str = "") -> bool:
    wire = f"pad {buttons} {ms}"
    if ls:
        wire += f" {ls}"
    if rs:
        wire += f" {rs}"
    try:
        debug_client.send_cmd(host, port, wire, timeout=5.0)
        return True
    except Exception:
        return False


def img_stats(im: Any) -> dict[str, float]:
    import numpy as np
    arr = np.asarray(im, dtype=np.float32)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p99": float(np.percentile(arr, 99)),
    }


def img_mae(a: Any, b: Any) -> float:
    import numpy as np
    if a.size != b.size:
        b = b.resize(a.size)
    return float(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).mean())


def save_contact_sheet(frames: list[tuple[str, Any]], out_path: Path, cols: int = 2) -> None:
    if not frames:
        return
    from PIL import Image, ImageDraw
    tw, th = 640, 360
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (tw * cols, th * rows), (12, 12, 16))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, im) in enumerate(frames):
        r, c = divmod(idx, cols)
        tile = im.resize((tw, th), Image.Resampling.BILINEAR)
        sheet.paste(tile, (c * tw, r * th))
        draw.rectangle([c * tw + 4, r * th + 4, c * tw + 340, r * th + 26], fill=(0, 0, 0))
        draw.text((c * tw + 10, r * th + 8), label[:48], fill=(255, 240, 120))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


@ps5_lock.session("live launch")
def cmd_launch(args: argparse.Namespace) -> int:
    rom = args.rom
    if not rom.startswith("/"):
        if not rom.endswith(".nup"):
            rom += ".nup"
        rom = f"/data/mariachii/roms/{rom}"

    if __package__:
        from .console_matrix import ConsoleTransport, WorkloadSpec
    else:
        from console_matrix import ConsoleTransport, WorkloadSpec

    transport = ConsoleTransport(args.host, debug_port=args.port)
    try:
        transport.upload_launch_txt(rom)
        launch_out = transport.launch_title(WorkloadSpec(id="live_watch", rom=rom))
        t0 = time.monotonic()
        server_up = False
        while time.monotonic() - t0 < args.boot_timeout:
            if try_status(args.host, args.port, timeout=2.0) is not None:
                server_up = True
                break
            time.sleep(1.0)
    finally:
        transport.delete_launch_txt()

    result: dict[str, Any] = {
        "rom": rom,
        "launch_rc": 0,
        "launch_out": launch_out,
        "server_up": server_up,
        "boot_to_tcp_s": round(time.monotonic() - t0, 2),
        "ps5_fat": None,
        "events": [],
        "final_status": None,
        "anomaly": None,
    }
    if not server_up:
        result["anomaly"] = "tcp_never_came_up"
        print(json.dumps(result, indent=2))
        return 1

    # Immediately engage PS5 Fat/Slim hardware simulator (-2G 145%).
    # Stage early, then verify once Present >= 1 so HotConfig commits cleanly.
    fat_staged = False
    if not args.no_fat:
        try:
            debug_client.send_cmd(args.host, args.port, "hot_set sim_dm_ballast_mib=2048 sim_gpu_scale_pct=145", timeout=5.0)
            fat_staged = True
        except Exception as exc:
            result["ps5_fat"] = {"error": str(exc)}

    # Local 1 Hz watch loop (0 LLM tokens!) until non-black frame settles or timeout/hang.
    watch_t0 = time.monotonic()
    last_present = -1
    last_present_change = watch_t0
    last_img: Any = None
    keyframes: list[tuple[str, Any]] = []
    first_nonblack_s: float | None = None
    low_dm_seen = False

    while time.monotonic() - watch_t0 < args.watch_s:
        tick_t0 = time.monotonic()
        elapsed = tick_t0 - watch_t0
        st = try_status(args.host, args.port, timeout=3.0)
        if st is None:
            result["anomaly"] = f"connection_lost_at_{elapsed:.1f}s"
            break
        result["final_status"] = st
        pres = int(st.get("present", 0))
        if fat_staged and pres >= 1 and result["ps5_fat"] is None:
            try:
                result["ps5_fat"] = hot_lab.hot_ps5_fat("status", args.host, args.port)
            except Exception:
                pass
        dm_free = int(st.get("dm_free_mib", 9999))
        if dm_free < 2000 and not low_dm_seen:
            low_dm_seen = True
            result["events"].append(f"t={elapsed:.1f}s LOW_DM={dm_free}MiB")

        if pres != last_present:
            last_present = pres
            last_present_change = tick_t0
        elif pres > 0 and (tick_t0 - last_present_change) >= args.hang_s:
            result["anomaly"] = f"present_stalled_{args.hang_s}s_at_p{pres}"
            im = try_screenshot(args.host, args.port, scale=3)
            if im is not None:
                keyframes.append((f"STALL t={elapsed:.0f}s p={pres}", im))
            break

        im = try_screenshot(args.host, args.port, scale=3) if pres > 0 else None
        if im is not None:
            stats = img_stats(im)
            if first_nonblack_s is None and stats["mean"] > 4.0 and stats["std"] > 3.0:
                first_nonblack_s = elapsed
                result["events"].append(
                    f"t={elapsed:.1f}s FIRST_VISIBLE p={pres} dt={st.get('dt_ms')} dm={dm_free}"
                )
                keyframes.append((f"t={elapsed:.0f}s p={pres} {st.get('dt_ms', 0):.1f}ms", im))
                last_img = im
            elif last_img is not None:
                diff = img_mae(last_img, im)
                if diff > 12.0 and len(keyframes) < 6:
                    keyframes.append((f"t={elapsed:.0f}s p={pres} d={diff:.0f} {st.get('dt_ms', 0):.1f}ms", im))
                    last_img = im

        # Stop early once visible & settled for >= settle_s if requested.
        if first_nonblack_s is not None and (elapsed - first_nonblack_s) >= args.settle_s:
            if im is not None and (not keyframes or keyframes[-1][0] != f"END t={elapsed:.0f}s"):
                keyframes.append((f"END t={elapsed:.0f}s p={pres} {st.get('dt_ms', 0):.1f}ms", im))
            break

        sleep_rem = 1.0 - (time.monotonic() - tick_t0)
        if sleep_rem > 0:
            time.sleep(sleep_rem)

    result["first_nonblack_s"] = round(first_nonblack_s, 2) if first_nonblack_s is not None else None
    if args.out_sheet and keyframes:
        save_contact_sheet(keyframes[:6], Path(args.out_sheet), cols=2)
        result["contact_sheet"] = args.out_sheet
    if args.out_last and keyframes:
        Path(args.out_last).parent.mkdir(parents=True, exist_ok=True)
        keyframes[-1][1].save(args.out_last)
        result["last_frame"] = args.out_last

    print(json.dumps(result, indent=2))
    return 0 if result["anomaly"] is None else 2


@ps5_lock.session("live navigate")
def cmd_navigate(args: argparse.Namespace) -> int:
    """Send a sequence of pad actions while watching 1 Hz locally and saving one contact sheet."""
    actions = [a.strip() for a in args.steps.split(";") if a.strip()]
    keyframes: list[tuple[str, Any]] = []
    log: list[dict[str, Any]] = []
    last_img: Any = None
    anomaly: str | None = None
    t0 = time.monotonic()

    for idx, act in enumerate(actions):
        parts = act.split()
        if not parts:
            continue
        op = parts[0].lower()
        if op == "sleep":
            dur = float(parts[1]) if len(parts) > 1 else 1.0
            end_t = time.monotonic() + dur
            while time.monotonic() < end_t:
                time.sleep(min(1.0, max(0.05, end_t - time.monotonic())))
                st = try_status(args.host, args.port, timeout=3.0)
                if st is None:
                    anomaly = f"connection_lost_during_step_{idx}"
                    break
            if anomaly:
                break
        elif op == "snap":
            label = parts[1] if len(parts) > 1 else f"step{idx}"
            st = try_status(args.host, args.port, timeout=3.0)
            im = try_screenshot(args.host, args.port, scale=args.scale)
            if im is not None and st is not None:
                diff = img_mae(last_img, im) if last_img is not None else 0.0
                keyframes.append(
                    (f"{label} p={st.get('present')} {st.get('dt_ms', 0):.1f}ms d={diff:.1f}", im)
                )
                last_img = im
                log.append({"step": label, "t": round(time.monotonic() - t0, 1), "mae": round(diff, 2), **st})
        else:
            btn = parts[0]
            ms = int(parts[1]) if len(parts) > 1 else 160
            ls = parts[2] if len(parts) > 2 else ""
            rs = parts[3] if len(parts) > 3 else ""
            ok = try_pad(args.host, args.port, btn, ms, ls, rs)
            if not ok:
                anomaly = f"pad_failed_step_{idx}_{act}"
                break
            time.sleep(max(0.25, ms / 1000.0 + 0.15))

    st_end = try_status(args.host, args.port, timeout=3.0)
    im_end = try_screenshot(args.host, args.port, scale=args.scale) if st_end else None
    if im_end is not None and st_end is not None and not keyframes:
        keyframes.append((f"end p={st_end.get('present')} {st_end.get('dt_ms', 0):.1f}ms", im_end))

    if args.out_sheet and keyframes:
        save_contact_sheet(keyframes, Path(args.out_sheet), cols=2)

    out = {
        "anomaly": anomaly,
        "steps_run": len(actions),
        "frames_captured": len(keyframes),
        "contact_sheet": args.out_sheet if keyframes else None,
        "final_status": st_end,
        "samples": log,
    }
    print(json.dumps(out, indent=2))
    return 0 if anomaly is None else 2


@ps5_lock.session("live bundle")
def cmd_bundle(args: argparse.Namespace) -> int:
    """Grab complete forensic or golden bundle (status, 1080p PNG, pass_dump, mframe, 16-frame burst, klog)."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag
    st = try_status(args.host, args.port, timeout=5.0)
    res: dict[str, Any] = {"tag": tag, "status": st}

    def run_dc(dc_args: list[str], out_file: Path | None = None, timeout: float = 120.0) -> tuple[int, str]:
        p = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "debug_client.py"),
             "--host", args.host, "--port", str(args.port), *dc_args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
            **ps5_lock.child_kwargs(),
        )
        if out_file is not None:
            out_file.write_text(p.stdout)
        return p.returncode, p.stdout.strip()

    shot_path = out_dir / f"{tag}.png"
    run_dc(["screenshot", "--scale", "1", "--out", str(shot_path)], timeout=20.0)
    res["screenshot"] = str(shot_path) if shot_path.exists() else None

    pd_path = out_dir / f"{tag}_pass_dump.txt"
    run_dc(["pass_dump"], out_file=pd_path, timeout=20.0)
    res["pass_dump"] = str(pd_path) if pd_path.exists() else None

    if not args.no_mframe:
        mf_path = out_dir / f"{tag}.mframe"
        rc_mf, out_mf = run_dc(["capture_mframe", "--out", str(mf_path)], timeout=240.0)
        res["mframe"] = str(mf_path) if mf_path.exists() else None
        res["mframe_bytes"] = mf_path.stat().st_size if mf_path.exists() else 0
        if rc_mf != 0:
            res["mframe_err"] = out_mf[-300:]

    if not args.no_burst:
        burst_dir = out_dir / f"{tag}_burst"
        if burst_dir.exists():
            for f in burst_dir.iterdir():
                f.unlink(missing_ok=True)
        run_dc(["burst", "16", "--out", str(burst_dir)], timeout=45.0)
        cb = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "compare_burst.py"), str(burst_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30.0,
            check=False,
        )
        res["burst"] = cb.stdout.strip()

    if args.with_threads:
        th_path = out_dir / f"{tag}_threads.txt"
        run_dc(["dump_threads"], out_file=th_path, timeout=15.0)
        res["threads"] = str(th_path)
        log_path = out_dir / f"{tag}_log.txt"
        run_dc(["log", "200"], out_file=log_path, timeout=15.0)
        res["log"] = str(log_path)

    print(json.dumps(res, indent=2))
    return 0


# ---------------------------------------------------------------------------
# PROF_LIVE* Parsing & Bottleneck Auto-Diagnosis (stdlib-only)
# ---------------------------------------------------------------------------

_RE_PROF_LIVE = re.compile(
    r"PROF_LIVE:\s+total=([0-9.]+)\s+ms\s*\|\s*cs=([0-9.]+)\s+ms\s+\((\d+)\)\s*\|\s*"
    r"mesh_emul=([0-9.]+)\s+ms\s+\((\d+)\)\s*\|\s*gfx_pass=([0-9.]+)\s+ms\s+\((\d+)\)\s*\|\s*"
    r"cs_bars=(\d+)/(\d+)\(trk=(\d+)\)\s*\|\s*spans=(\d+)/(\d+)"
)
_RE_PROF_LIVE_CS = re.compile(
    r"PROF_LIVE:\s+#(\d+)\s+([0-9.]+)\s+ms\s*\|\s*CS\[(\d+)\]\s+va=0x([0-9a-fA-F]+)\s+grid=\((\d+),(\d+),(\d+)\)"
)
_RE_PROF_LIVE_MESH = re.compile(
    r"PROF_LIVE:\s+#(\d+)\s+([0-9.]+)\s+ms\s*\|\s*MESH\[(\d+)\]\s+draws=(\d+)\s+(\d+)x(\d+)\s+va0=0x([0-9a-fA-F]+)"
)
_RE_PROF_LIVE_PASS = re.compile(
    r"PROF_LIVE:\s+#(\d+)\s+([0-9.]+)\s+ms\s*\|\s*PASS\[(\d+)\]\s+draws=(\d+)\s+(\d+)x(\d+)\s+"
    r"att=(\d+)\s+dOnly=(\d+)\s+mesh=(\d+)\s+fs0=0x([0-9a-fA-F]+)"
)
_RE_PROF_LIVE_FRAME = re.compile(
    r"PROF_LIVE\s+f(\d+)\s+parse=([0-9.]+)\s+preflight=([0-9.]+)\s+pfor=([0-9.]+)\s+"
    r"split=(\d+)\s+dyn=(\d+)M\s+copies=(\d+)\s+hits=(\d+)\s+merges=(\d+)"
)
_RE_PROF_LIVE_PARSE = re.compile(
    r"PROF_LIVE_PARSE:\s+total=([0-9.]+)\s+ms\s*\|\s*pb=(\d+)\(w=(\d+)\)\s+"
    r"macro=([0-9.]+)\(n=(\d+)\)\s+"
    r"ed=([0-9.]+)\(cb=([0-9.]+)\s+snap=([0-9.]+)\[(\d+)/([0-9.]+)KB\]\s+match=([0-9.]+)\s+rest=([0-9.]+)\)\s+"
    r"cbi=([0-9.]+)\(w=(\d+)\s+noop=(\d+)\s+bumps=(\d+)\)\s+"
    r"qmd=([0-9.]+)\(n=(\d+)\)\s+wm=([0-9.]+)\(n=(\d+)\)\s+tic=([0-9.]+)\(n=(\d+)\)\s+"
    r"vbs=([0-9.]+)\((\d+)/([0-9.]+)KB\)\s*\|\s*"
    r"draws=(\d+)\(mesh=(\d+)\)\s+hint=(\d+)/(\d+)\s+linear3d=(\d+)\s+sh=(\d+)/(\d+)\s+fast_poll=(\d+)/(\d+)"
)
_RE_PROF_LIVE_PARSE_TOP = re.compile(r"PROF_LIVE_PARSE_TOP:\s+(.*)")
_RE_PROF_LIVE_PARSE_TOP_ITEM = re.compile(r"0x([0-9a-fA-F]+)\((\d+):([0-9.]+)ms\)")
_RE_PROF_LIVE_CSBAR = re.compile(
    r"PROF_LIVE_CSBAR:\s+elided=(\d+)\s*\|\s*frm=(\d+)\s+wfi=(\d+)\s+inv_sh=(\d+)\s+inv_tex=(\d+)\s+"
    r"sem=(\d+)\s+puller=(\d+)\s+draw=(\d+)\s+copy=(\d+)\s+qmd_dep=(\d+)"
)
_RE_PROF_LIVE_TEX = re.compile(
    r"PROF_LIVE_TEX:\s+total=([0-9.]+)\s+ms\s*\|\s*"
    r"rt=([0-9.]+)\(reap=([0-9.]+)\s+alloc=([0-9.]+)\s+dep=([0-9.]+)\s+ev=([0-9.]+)\s+const_join=([0-9.]+)\)\s+"
    r"cbuf=([0-9.]+)\(col=([0-9.]+)\s+wrk=([0-9.]+)\[vtx=([0-9.]+)\s+dcb=([0-9.]+)\s+ro=([0-9.]+)\s+lrg=([0-9.]+)\s+dp=([0-9.]+)\]\)\s+"
    r"comp=([0-9.]+)\s+"
    r"psync=([0-9.]+)\[mcd=([0-9.]+)\s+ssbo=([0-9.]+)\s+gwcb=([0-9.]+)\]\((\d+)/(\d+)KB\s+d=(\d+)\)\s+"
    r"par=([0-9.]+)\s+"
    r"ser=([0-9.]+)\(draws=(\d+)/(\d+)\s+ssbo=(\d+)\s+tsc=(\d+)\s+buf=(\d+)\s+srt=(\d+)\s+tex=(\d+)\s+dty=(\d+)\)\s+"
    r"tail=([0-9.]+)\s*\|\s*"
    r"vtx=(\d+)\(([0-9.]+)MB\)\s+ro=(\d+)\(<4k=(\d+)\)\s+lrg=(\d+)\s+def_cb=(\d+)\s+rt_act=(\d+)\s+vol=(\d+)\s+dep=(\d+)"
)
_RE_PROF_LIVE_TAIL = re.compile(
    r"PROF_LIVE_TAIL:\s+reloc=([0-9.]+)\s+aliases\+indirect=([0-9.]+)\s+ptr=([0-9.]+)\((\d+)\)\s+"
    r"prep=([0-9.]+)\s+snap\+flush=([0-9.]+)\s+"
    r"srt_brk=\(rt=(\d+)\s+dep=(\d+)\s+cm=(\d+)\s+pr=(\d+)\s+sw=(\d+)\s+ov=(\d+)\)"
)
_RE_PROF_LIVE_COMP = re.compile(
    r"PROF_LIVE_COMP:\s+n=(\d+)\s+par=([0-9.]+)\(full=(\d+)\s+part=(\d+)\)\s+pipe=([0-9.]+)\s+"
    r"ssbo_hit=([0-9.]+)\((\d+)\)\s+ssbo_probe=([0-9.]+)\((\d+)\)\s+ssbo_res=([0-9.]+)\((\d+)\)\s+"
    r"tex_cache=([0-9.]+)\((\d+),sp=(\d+)\)\s+post=([0-9.]+)\s+fwait=\((\d+)/(\d+)/(\d+)\)"
)
_RE_PROF_LIVE_SLOT_SKIP = re.compile(
    r"PROF_LIVE_SLOT:\s+fence=([0-9.]+)\s+ms\s+rb=([0-9.]+)\s+ms\s+\(priority_skip\s+n=(\d+)\)\s+"
    r"gw_ranges=(\d+)\s+bloom_all=(-?\d+)"
)
_RE_PROF_LIVE_SLOT = re.compile(
    r"PROF_LIVE_SLOT:\s+fence=([0-9.]+)\s+ms\s+rb=([0-9.]+)\s+ms\s+"
    r"\(n=(\d+)\s+kb=(\d+)\s+dirty_e=(\d+)\s+dirty_w=(\d+)(?:\s+hash_skip=(\d+)/(\d+))?\)\s+"
    r"gw_ranges=(\d+)\s+bloom_all=(-?\d+)"
)
_RE_PROF_LIVE_WRITES = re.compile(
    r"PROF_LIVE_WRITES:\s+buffers=(\d+)\s+kb=(\d+)\s+discontinuous=(\d+)\s+inactive=(\d+)\s+repeated=(\d+)\s+"
    r"pages=(\d+)\s+runs=(\d+)\s+cpu=(\d+)\s+units=(\d+)\s+runs=(\d+)\s+cpu=(\d+)\s+aliases=(\d+)\s+"
    r"meta=\(perm0=(\d+)\s+perm3=(\d+)\s+attr=(\d+)\s+s80=(\d+)\s+go=(\d+)\)\s+"
    r"rw=\(sf=(\d+)\s+pf=(\d+)\s+ar=(\d+)\s+warm=(\d+)\s+watch=(\d+)\s+ovf=(-?\d+)\s+osc=(\d+)\s+ovl=(-?\d+)\s+ema=([0-9.]+)\)"
)
_RE_PROF_LIVE_OCC = re.compile(
    r"PROF_LIVE_OCC\s+f=(\d+):\s+queries=(\d+)\s+qslots=(\d+)\s+nonzero=(\d+)\s+zero=(\d+)\s+fallback=(\d+)"
)
_RE_PROF_LIVE_SUBMIT = re.compile(
    r"PROF_LIVE_SUBMIT:\s+batch=(\d+)\s+sp=(\d+)\s+fence=(\d+)\s+parked=(\d+)\s+"
    r"draws=(\d+)\s+cs=(\d+)\s+occ=(\d+)\s+sem=(\d+)"
)


def parse_prof_live_lines(lines_or_text: Any) -> dict[str, Any]:
    """Parse all PROF_LIVE* log families into structured per-family records."""
    if isinstance(lines_or_text, str):
        lines = lines_or_text.splitlines()
    else:
        lines = list(lines_or_text)

    out: dict[str, Any] = {
        "line_count": len(lines),
        "matched_count": 0,
        "prof_live": [],
        "prof_live_frame": [],
        "parse": [],
        "parse_top": [],
        "csbar": [],
        "tex": [],
        "tail": [],
        "comp": [],
        "slot": [],
        "writes": [],
        "occ": [],
        "submit": [],
        "latest": {},
    }

    for lineno, raw in enumerate(lines, 1):
        if "PROF_LIVE" not in raw:
            continue

        m = _RE_PROF_LIVE.search(raw)
        if m:
            rec = {
                "line": lineno,
                "total_ms": float(m.group(1)),
                "cs_ms": float(m.group(2)),
                "cs_count": int(m.group(3)),
                "mesh_emul_ms": float(m.group(4)),
                "mesh_emul_count": int(m.group(5)),
                "gfx_pass_ms": float(m.group(6)),
                "gfx_pass_count": int(m.group(7)),
                "cs_bars_emitted": int(m.group(8)),
                "cs_bars_total": int(m.group(9)),
                "cs_bars_tracked": int(m.group(10)),
                "spans_recorded": int(m.group(11)),
                "spans_total": int(m.group(12)),
                "offenders": [],
            }
            out["prof_live"].append(rec)
            out["matched_count"] += 1
            continue

        for kind, rx in (("CS", _RE_PROF_LIVE_CS), ("MESH", _RE_PROF_LIVE_MESH), ("PASS", _RE_PROF_LIVE_PASS)):
            mo = rx.search(raw)
            if mo:
                if kind == "CS":
                    off = {
                        "line": lineno,
                        "rank": int(mo.group(1)),
                        "ms": float(mo.group(2)),
                        "kind": "CS",
                        "index": int(mo.group(3)),
                        "va": "0x" + mo.group(4).lower(),
                        "grid": [int(mo.group(5)), int(mo.group(6)), int(mo.group(7))],
                    }
                elif kind == "MESH":
                    off = {
                        "line": lineno,
                        "rank": int(mo.group(1)),
                        "ms": float(mo.group(2)),
                        "kind": "MESH",
                        "index": int(mo.group(3)),
                        "draws": int(mo.group(4)),
                        "width": int(mo.group(5)),
                        "height": int(mo.group(6)),
                        "va0": "0x" + mo.group(7).lower(),
                    }
                else:
                    off = {
                        "line": lineno,
                        "rank": int(mo.group(1)),
                        "ms": float(mo.group(2)),
                        "kind": "PASS",
                        "index": int(mo.group(3)),
                        "draws": int(mo.group(4)),
                        "width": int(mo.group(5)),
                        "height": int(mo.group(6)),
                        "att": int(mo.group(7)),
                        "dOnly": int(mo.group(8)),
                        "mesh": int(mo.group(9)),
                        "fs0": "0x" + mo.group(10).lower(),
                    }
                if out["prof_live"]:
                    out["prof_live"][-1]["offenders"].append(off)
                out["matched_count"] += 1
                break
        else:
            m = _RE_PROF_LIVE_FRAME.search(raw)
            if m:
                out["prof_live_frame"].append({
                    "line": lineno,
                    "frame": int(m.group(1)),
                    "parse_ms": float(m.group(2)),
                    "preflight_ms": float(m.group(3)),
                    "pfor_ms": float(m.group(4)),
                    "split": int(m.group(5)),
                    "dyn_mib": int(m.group(6)),
                    "copies": int(m.group(7)),
                    "hits": int(m.group(8)),
                    "merges": int(m.group(9)),
                })
                out["matched_count"] += 1
                continue

            m = _RE_PROF_LIVE_PARSE.search(raw)
            if m:
                out["parse"].append({
                    "line": lineno,
                    "total_ms": float(m.group(1)),
                    "pb_calls": int(m.group(2)),
                    "pb_words": int(m.group(3)),
                    "macro_ms": float(m.group(4)),
                    "macro_n": int(m.group(5)),
                    "ed_ms": float(m.group(6)),
                    "ed_cb_ms": float(m.group(7)),
                    "ed_snap_ms": float(m.group(8)),
                    "ed_snap_cnt": int(m.group(9)),
                    "ed_snap_kb": float(m.group(10)),
                    "ed_match_ms": float(m.group(11)),
                    "ed_rest_ms": float(m.group(12)),
                    "cbi_ms": float(m.group(13)),
                    "cbi_words": int(m.group(14)),
                    "cbi_noop": int(m.group(15)),
                    "cbi_bumps": int(m.group(16)),
                    "qmd_ms": float(m.group(17)),
                    "qmd_n": int(m.group(18)),
                    "wm_ms": float(m.group(19)),
                    "wm_n": int(m.group(20)),
                    "tic_ms": float(m.group(21)),
                    "tic_n": int(m.group(22)),
                    "vbs_ms": float(m.group(23)),
                    "vbs_cnt": int(m.group(24)),
                    "vbs_kb": float(m.group(25)),
                    "draws": int(m.group(26)),
                    "mesh_draws": int(m.group(27)),
                    "hint_hits": int(m.group(28)),
                    "hint_misses": int(m.group(29)),
                    "linear3d": int(m.group(30)),
                    "shadow_dirty": int(m.group(31)),
                    "shadow_macros": int(m.group(32)),
                    "fast_polls": int(m.group(33)),
                    "polls": int(m.group(34)),
                })
                out["matched_count"] += 1
                continue

            m = _RE_PROF_LIVE_PARSE_TOP.search(raw)
            if m:
                items = [
                    {"macro": "0x" + hx.lower(), "count": int(cnt), "ms": float(ms)}
                    for hx, cnt, ms in _RE_PROF_LIVE_PARSE_TOP_ITEM.findall(m.group(1))
                ]
                out["parse_top"].append({"line": lineno, "macros": items})
                out["matched_count"] += 1
                continue

            m = _RE_PROF_LIVE_CSBAR.search(raw)
            if m:
                out["csbar"].append({
                    "line": lineno,
                    "elided": int(m.group(1)),
                    "frm": int(m.group(2)),
                    "wfi": int(m.group(3)),
                    "inv_sh": int(m.group(4)),
                    "inv_tex": int(m.group(5)),
                    "sem": int(m.group(6)),
                    "puller": int(m.group(7)),
                    "draw": int(m.group(8)),
                    "copy": int(m.group(9)),
                    "qmd_dep": int(m.group(10)),
                })
                out["matched_count"] += 1
                continue

            m = _RE_PROF_LIVE_TEX.search(raw)
            if m:
                out["tex"].append({
                    "line": lineno,
                    "total_ms": float(m.group(1)),
                    "rt_ms": float(m.group(2)),
                    "rt_reap_ms": float(m.group(3)),
                    "rt_alloc_ms": float(m.group(4)),
                    "rt_dep_ms": float(m.group(5)),
                    "rt_ev_ms": float(m.group(6)),
                    "rt_const_join_ms": float(m.group(7)),
                    "cbuf_ms": float(m.group(8)),
                    "cbuf_col_ms": float(m.group(9)),
                    "cbuf_wrk_ms": float(m.group(10)),
                    "cbuf_vtx_ms": float(m.group(11)),
                    "cbuf_dcb_ms": float(m.group(12)),
                    "cbuf_ro_ms": float(m.group(13)),
                    "cbuf_lrg_ms": float(m.group(14)),
                    "cbuf_dp_ms": float(m.group(15)),
                    "comp_ms": float(m.group(16)),
                    "psync_ms": float(m.group(17)),
                    "mcd_ms": float(m.group(18)),
                    "psync_ssbo_ms": float(m.group(19)),
                    "gwcb_ms": float(m.group(20)),
                    "psync_cnt": int(m.group(21)),
                    "psync_kb": int(m.group(22)),
                    "psync_dirty": int(m.group(23)),
                    "par_ms": float(m.group(24)),
                    "ser_ms": float(m.group(25)),
                    "ser_draws": int(m.group(26)),
                    "total_draws": int(m.group(27)),
                    "ser_ssbo": int(m.group(28)),
                    "ser_tsc": int(m.group(29)),
                    "ser_buf": int(m.group(30)),
                    "ser_srt": int(m.group(31)),
                    "ser_tex": int(m.group(32)),
                    "ser_dty": int(m.group(33)),
                    "tail_ms": float(m.group(34)),
                    "vtx_cnt": int(m.group(35)),
                    "vtx_mb": float(m.group(36)),
                    "ro_cnt": int(m.group(37)),
                    "ro_lt4k": int(m.group(38)),
                    "lrg_cnt": int(m.group(39)),
                    "def_cb": int(m.group(40)),
                    "rt_act": int(m.group(41)),
                    "vol": int(m.group(42)),
                    "dep": int(m.group(43)),
                })
                out["matched_count"] += 1
                continue

            m = _RE_PROF_LIVE_TAIL.search(raw)
            if m:
                out["tail"].append({
                    "line": lineno,
                    "reloc_ms": float(m.group(1)),
                    "aliases_indirect_ms": float(m.group(2)),
                    "ptr_ms": float(m.group(3)),
                    "ptr_cnt": int(m.group(4)),
                    "prep_ms": float(m.group(5)),
                    "snap_flush_ms": float(m.group(6)),
                    "srt_brk": {
                        "rt": int(m.group(7)),
                        "dep": int(m.group(8)),
                        "cm": int(m.group(9)),
                        "pr": int(m.group(10)),
                        "sw": int(m.group(11)),
                        "ov": int(m.group(12)),
                    },
                })
                out["matched_count"] += 1
                continue

            m = _RE_PROF_LIVE_COMP.search(raw)
            if m:
                out["comp"].append({
                    "line": lineno,
                    "n": int(m.group(1)),
                    "par_ms": float(m.group(2)),
                    "par_full": int(m.group(3)),
                    "par_part": int(m.group(4)),
                    "pipe_ms": float(m.group(5)),
                    "ssbo_hit_ms": float(m.group(6)),
                    "ssbo_hit_n": int(m.group(7)),
                    "ssbo_probe_ms": float(m.group(8)),
                    "ssbo_probe_n": int(m.group(9)),
                    "ssbo_res_ms": float(m.group(10)),
                    "ssbo_res_n": int(m.group(11)),
                    "tex_cache_ms": float(m.group(12)),
                    "tex_cache_n": int(m.group(13)),
                    "tex_sparse_n": int(m.group(14)),
                    "post_ms": float(m.group(15)),
                    "fwait": [int(m.group(16)), int(m.group(17)), int(m.group(18))],
                })
                out["matched_count"] += 1
                continue

            m = _RE_PROF_LIVE_SLOT_SKIP.search(raw)
            if m:
                out["slot"].append({
                    "line": lineno,
                    "fence_ms": float(m.group(1)),
                    "rb_ms": float(m.group(2)),
                    "priority_skip": True,
                    "n": int(m.group(3)),
                    "kb": 0,
                    "dirty_e": 0,
                    "dirty_w": 0,
                    "hash_skip_done": 0,
                    "hash_skip_total": 0,
                    "gw_ranges": int(m.group(4)),
                    "bloom_all": int(m.group(5)),
                })
                out["matched_count"] += 1
                continue

            m = _RE_PROF_LIVE_SLOT.search(raw)
            if m:
                out["slot"].append({
                    "line": lineno,
                    "fence_ms": float(m.group(1)),
                    "rb_ms": float(m.group(2)),
                    "priority_skip": False,
                    "n": int(m.group(3)),
                    "kb": int(m.group(4)),
                    "dirty_e": int(m.group(5)),
                    "dirty_w": int(m.group(6)),
                    "hash_skip_done": int(m.group(7)) if m.group(7) is not None else 0,
                    "hash_skip_total": int(m.group(8)) if m.group(8) is not None else 0,
                    "gw_ranges": int(m.group(9)),
                    "bloom_all": int(m.group(10)),
                })
                out["matched_count"] += 1
                continue

            m = _RE_PROF_LIVE_WRITES.search(raw)
            if m:
                out["writes"].append({
                    "line": lineno,
                    "buffers": int(m.group(1)),
                    "kb": int(m.group(2)),
                    "discontinuous": int(m.group(3)),
                    "inactive": int(m.group(4)),
                    "repeated": int(m.group(5)),
                    "pages": int(m.group(6)),
                    "runs": int(m.group(7)),
                    "cpu": int(m.group(8)),
                    "units": int(m.group(9)),
                    "unit_runs": int(m.group(10)),
                    "unit_cpu": int(m.group(11)),
                    "aliases": int(m.group(12)),
                    "meta": {
                        "perm0": int(m.group(13)),
                        "perm3": int(m.group(14)),
                        "attr": int(m.group(15)),
                        "s80": int(m.group(16)),
                        "go": int(m.group(17)),
                    },
                    "rw": {
                        "sf": int(m.group(18)),
                        "pf": int(m.group(19)),
                        "ar": int(m.group(20)),
                        "warm": int(m.group(21)),
                        "watch": int(m.group(22)),
                        "ovf": int(m.group(23)),
                        "osc": int(m.group(24)),
                        "ovl": int(m.group(25)),
                        "ema_ms": float(m.group(26)),
                    },
                })
                out["matched_count"] += 1
                continue

            m = _RE_PROF_LIVE_OCC.search(raw)
            if m:
                out["occ"].append({
                    "line": lineno,
                    "frame": int(m.group(1)),
                    "queries": int(m.group(2)),
                    "qslots": int(m.group(3)),
                    "nonzero": int(m.group(4)),
                    "zero": int(m.group(5)),
                    "fallback": int(m.group(6)),
                })
                out["matched_count"] += 1
                continue

            m = _RE_PROF_LIVE_SUBMIT.search(raw)
            if m:
                out["submit"].append({
                    "line": lineno,
                    "batch": int(m.group(1)),
                    "syncpt": int(m.group(2)),
                    "fence": int(m.group(3)),
                    "parked": int(m.group(4)),
                    "draws": int(m.group(5)),
                    "cs": int(m.group(6)),
                    "occ": int(m.group(7)),
                    "sem": int(m.group(8)),
                })
                out["matched_count"] += 1
                continue

    for fam in ("prof_live", "prof_live_frame", "parse", "parse_top", "csbar",
                "tex", "tail", "comp", "slot", "writes", "occ", "submit"):
        if out[fam]:
            out["latest"][fam] = out[fam][-1]
    return out


def _sev_rank(sev: str) -> int:
    return {"critical": 4, "high": 3, "medium": 2, "low": 1}.get(sev, 0)


def _ms_severity(ms: float, med: float, high: float, crit: float) -> str | None:
    if ms >= crit:
        return "critical"
    if ms >= high:
        return "high"
    if ms >= med:
        return "medium"
    return None


def diagnose_live_bottlenecks(records: dict[str, Any], dm_metrics: Any = None) -> dict[str, Any]:
    """Rank top live CPU/GPU/resolve/write-watch/DM bottlenecks with evidence and HotConfig knobs."""
    bottlenecks: list[dict[str, Any]] = []
    latest = records.get("latest") or {}

    # 1. Stage 1 CPU Parse (PROF_LIVE_PARSE + PROF_LIVE_PARSE_TOP)
    parse = latest.get("parse") or (records["parse"][-1] if records.get("parse") else None)
    parse_top = latest.get("parse_top") or (records["parse_top"][-1] if records.get("parse_top") else None)
    if parse:
        tot = parse["total_ms"]
        sev = _ms_severity(tot, 2.5, 4.5, 7.5)
        if sev:
            sub = [
                ("macro", parse["macro_ms"]),
                ("ed", parse["ed_ms"]),
                ("cbi", parse["cbi_ms"]),
                ("qmd", parse["qmd_ms"]),
                ("wm", parse["wm_ms"]),
                ("tic", parse["tic_ms"]),
                ("vbs", parse["vbs_ms"]),
            ]
            dom_name, dom_ms = max(sub, key=lambda x: x[1])
            top_macro_str = ""
            if parse_top and parse_top.get("macros"):
                top_m = max(parse_top["macros"], key=lambda x: x["ms"])
                if top_m["ms"] > 0.0:
                    top_macro_str = f", top_macro={top_m['macro']}({top_m['count']}:{top_m['ms']:.2f}ms)"
            knobs = ["stage1_early_prefix=1", "binding_plan_cache=1", "vtx_static=1"]
            if parse["cbi_bumps"] > 64 or parse["cbi_ms"] >= 1.5:
                knobs.append("aff_guest_assist_cpu=1")
            bottlenecks.append({
                "id": "stage1_parse",
                "category": "parse",
                "severity": sev,
                "score": round(tot * 10.0, 2),
                "title": f"Stage 1 CPU parse bound (dominant={dom_name} {dom_ms:.2f} ms)",
                "evidence": (
                    f"parse_total={tot:.2f} ms (draws={parse['draws']}, mesh={parse['mesh_draws']}, "
                    f"macro={parse['macro_ms']:.2f}, ed={parse['ed_ms']:.2f}[snap={parse['ed_snap_ms']:.2f}], "
                    f"cbi={parse['cbi_ms']:.2f}[bumps={parse['cbi_bumps']}], vbs={parse['vbs_ms']:.2f})"
                    + top_macro_str
                ),
                "knobs": knobs,
                "recommendation": "Reduce Stage 1 macro/draw snapshot overhead or offload worker/assist affinity.",
            })

    # 2. Texture/Buffer Resolve (PROF_LIVE_TEX + PROF_LIVE_TAIL)
    tex = latest.get("tex") or (records["tex"][-1] if records.get("tex") else None)
    tail = latest.get("tail") or (records["tail"][-1] if records.get("tail") else None)
    if tex:
        psync_ms = tex["psync_ms"]
        mcd_ms = tex["mcd_ms"]
        if psync_ms >= 1.2 or mcd_ms >= 0.8:
            sev = _ms_severity(max(psync_ms, mcd_ms * 1.2), 1.2, 2.5, 4.5) or "medium"
            bottlenecks.append({
                "id": "tex_mcd_psync",
                "category": "resolve",
                "severity": sev,
                "score": round(psync_ms * 12.0 + mcd_ms * 4.0, 2),
                "title": "Resolve pre-sync / MCD stall",
                "evidence": (
                    f"psync={psync_ms:.2f} ms (mcd={mcd_ms:.2f}, ssbo={tex['psync_ssbo_ms']:.2f}, "
                    f"gwcb={tex['gwcb_ms']:.2f}, {tex['psync_cnt']}/{tex['psync_kb']}KB dirty={tex['psync_dirty']})"
                ),
                "knobs": [
                    "readback_event=1",
                    "readback_parallel=1",
                    "readback_preempt=1",
                    "readback_hash_min_kib=4",
                    "sync_mode=1",
                ],
                "recommendation": "Enable parallel/event-driven readback and tune readback_hash_min_kib to cut psync/mcd stalls.",
            })

        ser_ms = tex["ser_ms"]
        ser_ratio = (tex["ser_draws"] / tex["total_draws"]) if tex["total_draws"] > 0 else 0.0
        if ser_ms >= 1.2 or (tex["total_draws"] >= 100 and ser_ratio >= 0.20):
            sev = _ms_severity(ser_ms, 1.2, 2.5, 4.5) or "medium"
            reasons = [
                ("ssbo", tex["ser_ssbo"]),
                ("tsc", tex["ser_tsc"]),
                ("buf", tex["ser_buf"]),
                ("srt", tex["ser_srt"]),
                ("tex", tex["ser_tex"]),
                ("dty", tex["ser_dty"]),
            ]
            top_reasons = ", ".join(f"{k}={v}" for k, v in sorted(reasons, key=lambda x: x[1], reverse=True) if v > 0)
            srt_str = ""
            if tail and tail.get("srt_brk"):
                sb = tail["srt_brk"]
                nonzero_sb = ", ".join(f"{k}={v}" for k, v in sb.items() if v > 0)
                if nonzero_sb:
                    srt_str = f", srt_brk=({nonzero_sb})"
            bottlenecks.append({
                "id": "tex_serial_fallback",
                "category": "resolve",
                "severity": sev,
                "score": round(ser_ms * 11.0 + ser_ratio * 25.0, 2),
                "title": "Resolve serial draw fallback bottleneck",
                "evidence": (
                    f"ser={ser_ms:.2f} ms ({tex['ser_draws']}/{tex['total_draws']} draws, {ser_ratio * 100:.1f}%"
                    + (f"; {top_reasons}" if top_reasons else "")
                    + ")"
                    + srt_str
                ),
                "knobs": ["binding_plan_cache=1", "defer_image_views=1", "tex_warm_sources=1"],
                "recommendation": "Keep binding_plan_cache=1 and defer_image_views=1; inspect dominant serial cause (ssbo/srt/tex).",
            })

        par_ms = tex["par_ms"]
        if par_ms >= 2.0:
            sev = _ms_severity(par_ms, 2.0, 3.5, 6.0) or "medium"
            bottlenecks.append({
                "id": "tex_parallel_resolve",
                "category": "resolve",
                "severity": sev,
                "score": round(par_ms * 9.5, 2),
                "title": "Parallel texture/draw resolve worker bottleneck",
                "evidence": (
                    f"par={par_ms:.2f} ms, total_draws={tex['total_draws']}, "
                    f"vtx={tex['vtx_cnt']}({tex['vtx_mb']:.1f}MB), ro={tex['ro_cnt']}(<4k={tex['ro_lt4k']})"
                ),
                "knobs": ["stage2_workers=4", "stage2_chunk_draws=96", "vtx_static=1"],
                "recommendation": "Tune stage2_workers / stage2_chunk_draws and keep static vertex caching enabled.",
            })

        rt_ms = tex["rt_ms"]
        if rt_ms >= 1.5:
            sev = _ms_severity(rt_ms, 1.5, 3.0, 5.0) or "medium"
            bottlenecks.append({
                "id": "tex_rt_management",
                "category": "resolve",
                "severity": sev,
                "score": round(rt_ms * 10.0, 2),
                "title": "Render-target pool reap/alloc/evict overhead",
                "evidence": (
                    f"rt={rt_ms:.2f} ms (reap={tex['rt_reap_ms']:.2f}, alloc={tex['rt_alloc_ms']:.2f}, "
                    f"dep={tex['rt_dep_ms']:.2f}, ev={tex['rt_ev_ms']:.2f}, const_join={tex['rt_const_join_ms']:.2f}, "
                    f"rt_act={tex['rt_act']})"
                ),
                "knobs": ["rt_retire_grace_frames=600", "tex_reap_pace=32", "tex_vram_soft_mib=2750"],
                "recommendation": "Balance rt_retire_grace_frames and tex_reap_pace to avoid RT churn or reap spikes.",
            })

        cbuf_ms = tex["cbuf_ms"]
        if cbuf_ms >= 2.0:
            sev = _ms_severity(cbuf_ms, 2.0, 3.5, 5.5) or "medium"
            bottlenecks.append({
                "id": "tex_cbuf_upload",
                "category": "resolve",
                "severity": sev,
                "score": round(cbuf_ms * 9.0, 2),
                "title": "Constant/vertex buffer collection & upload overhead",
                "evidence": (
                    f"cbuf={cbuf_ms:.2f} ms (col={tex['cbuf_col_ms']:.2f}, wrk={tex['cbuf_wrk_ms']:.2f}"
                    f"[vtx={tex['cbuf_vtx_ms']:.2f}, dcb={tex['cbuf_dcb_ms']:.2f}, ro={tex['cbuf_ro_ms']:.2f}, "
                    f"lrg={tex['cbuf_lrg_ms']:.2f}, dp={tex['cbuf_dp_ms']:.2f}], vtx={tex['vtx_mb']:.1f}MB)"
                ),
                "knobs": ["vtx_static=1", "hle_dp_skip=1", "stage2_workers=4"],
                "recommendation": "Ensure vtx_static=1 and hle_dp_skip=1 to minimize per-frame buffer re-uploads.",
            })

        tail_ms = tex["tail_ms"]
        if tail_ms >= 1.2:
            sev = _ms_severity(tail_ms, 1.2, 2.5, 4.5) or "medium"
            tail_ev = f"tail={tail_ms:.2f} ms"
            if tail:
                tail_ev += (
                    f" (reloc={tail['reloc_ms']:.2f}, aliases={tail['aliases_indirect_ms']:.2f}, "
                    f"ptr={tail['ptr_ms']:.2f}[{tail['ptr_cnt']}], prep={tail['prep_ms']:.2f}, "
                    f"snap+flush={tail['snap_flush_ms']:.2f})"
                )
            bottlenecks.append({
                "id": "tex_tail_prep",
                "category": "resolve",
                "severity": sev,
                "score": round(tail_ms * 9.0, 2),
                "title": "Resolve tail reloc / prep / flush overhead",
                "evidence": tail_ev,
                "knobs": ["stage1_early_prefix=1", "async_present=0"],
                "recommendation": "Check pointer-list copies and prefix prep cost in Stage 2 resolve tail.",
            })

        if tex["total_ms"] >= 4.0 and not any(b["category"] == "resolve" for b in bottlenecks):
            sev = _ms_severity(tex["total_ms"], 4.0, 6.5, 10.0) or "medium"
            bottlenecks.append({
                "id": "tex_resolve_total",
                "category": "resolve",
                "severity": sev,
                "score": round(tex["total_ms"] * 8.5, 2),
                "title": "Combined texture/buffer resolve budget pressure",
                "evidence": f"tex_total={tex['total_ms']:.2f} ms (rt={rt_ms:.2f}, cbuf={cbuf_ms:.2f}, par={par_ms:.2f}, ser={ser_ms:.2f})",
                "knobs": ["stage2_workers=4", "binding_plan_cache=1", "readback_parallel=1"],
                "recommendation": "Profile individual resolve stages via PROF_LIVE_TEX/PROF_LIVE_TAIL breakdown.",
            })

    # 3. Compute Resolve (PROF_LIVE_COMP)
    comp = latest.get("comp") or (records["comp"][-1] if records.get("comp") else None)
    if comp:
        fw_sum = sum(comp["fwait"])
        comp_total_est = (
            comp["par_ms"] + comp["pipe_ms"] + comp["ssbo_hit_ms"] +
            comp["ssbo_probe_ms"] + comp["ssbo_res_ms"] + comp["tex_cache_ms"] + comp["post_ms"]
        )
        if comp["tex_cache_ms"] >= 1.2 or comp["tex_sparse_n"] >= 8:
            sev = _ms_severity(comp["tex_cache_ms"], 1.2, 2.5, 4.5) or "medium"
            bottlenecks.append({
                "id": "comp_tex_cache",
                "category": "compute",
                "severity": sev,
                "score": round(comp["tex_cache_ms"] * 11.0 + comp["tex_sparse_n"] * 0.5, 2),
                "title": "Compute texture cache / sparse residency bottleneck",
                "evidence": (
                    f"tex_cache={comp['tex_cache_ms']:.2f} ms (n={comp['tex_cache_n']}, sparse={comp['tex_sparse_n']}, "
                    f"dispatches={comp['n']})"
                ),
                "knobs": ["tex_vram_soft_mib=2750", "tex_vram_hard_mib=2950", "tex_warm_sources=1"],
                "recommendation": "Reduce compute texture thrash and keep tex_warm_sources=1 / sufficient VRAM caps.",
            })
        if comp["ssbo_probe_ms"] >= 1.0 or comp["ssbo_res_ms"] >= 1.0:
            ssbo_cost = comp["ssbo_probe_ms"] + comp["ssbo_res_ms"]
            sev = _ms_severity(ssbo_cost, 1.2, 2.5, 4.5) or "medium"
            bottlenecks.append({
                "id": "comp_ssbo_resolve",
                "category": "compute",
                "severity": sev,
                "score": round(ssbo_cost * 10.5, 2),
                "title": "Compute SSBO probe / resolution overhead",
                "evidence": (
                    f"ssbo_probe={comp['ssbo_probe_ms']:.2f} ms ({comp['ssbo_probe_n']}), "
                    f"ssbo_res={comp['ssbo_res_ms']:.2f} ms ({comp['ssbo_res_n']}), "
                    f"ssbo_hit={comp['ssbo_hit_ms']:.2f} ms ({comp['ssbo_hit_n']})"
                ),
                "knobs": ["readback_parallel=1", "readback_event=1", "sync_mode=1"],
                "recommendation": "Investigate uncached SSBO probe misses and GPU-written range overlap in compute passes.",
            })
        if comp["pipe_ms"] >= 1.5:
            sev = _ms_severity(comp["pipe_ms"], 1.5, 3.0, 5.0) or "medium"
            bottlenecks.append({
                "id": "comp_pipeline",
                "category": "compute",
                "severity": sev,
                "score": round(comp["pipe_ms"] * 10.0, 2),
                "title": "Compute pipeline lookup / compile overhead",
                "evidence": f"pipe={comp['pipe_ms']:.2f} ms across {comp['n']} compute dispatches",
                "knobs": ["pso_early_compile=1", "pso_zero_omission=1", "pso_tier0_fast=0"],
                "recommendation": "Keep pso_early_compile=1 and pso_zero_omission=1; avoid pso_tier0_fast=1.",
            })
        if fw_sum > 0 or comp_total_est >= 4.0:
            sev = "high" if (fw_sum >= 3 or comp_total_est >= 6.0) else "medium"
            bottlenecks.append({
                "id": "comp_fence_or_dispatch",
                "category": "compute",
                "severity": sev,
                "score": round(comp_total_est * 8.0 + fw_sum * 4.0, 2),
                "title": "Compute resolve fence waits or dispatch cost",
                "evidence": (
                    f"comp_est={comp_total_est:.2f} ms (par={comp['par_ms']:.2f}, post={comp['post_ms']:.2f}), "
                    f"fwait=({comp['fwait'][0]}/{comp['fwait'][1]}/{comp['fwait'][2]})"
                ),
                "knobs": ["probe_compute_sync=0", "readback_parallel=1"],
                "recommendation": "Minimize compute fence waits and verify probe_compute_sync=0 in steady state.",
            })

    # 4. SSBO Readback & Fence Slot Drain (PROF_LIVE_SLOT)
    slot = latest.get("slot") or (records["slot"][-1] if records.get("slot") else None)
    if slot:
        slot_ms = slot["fence_ms"] + slot["rb_ms"]
        if slot["fence_ms"] >= 2.0 or slot["rb_ms"] >= 1.5 or slot["dirty_w"] > 0 or slot["bloom_all"] == 1:
            sev = _ms_severity(slot_ms, 2.0, 4.0, 7.0) or ("high" if slot["bloom_all"] == 1 else "medium")
            hs = (
                f", hash_skip={slot['hash_skip_done']}/{slot['hash_skip_total']}"
                if slot.get("hash_skip_total", 0) > 0
                else ""
            )
            bottlenecks.append({
                "id": "slot_fence_readback",
                "category": "readback_sync",
                "severity": sev,
                "score": round(slot_ms * 10.5 + (8.0 if slot["bloom_all"] == 1 else 0.0) + slot["dirty_w"] * 0.5, 2),
                "title": "GPU slot fence wait / SSBO readback cost",
                "evidence": (
                    f"fence={slot['fence_ms']:.2f} ms, rb={slot['rb_ms']:.2f} ms "
                    f"(n={slot['n']}, kb={slot['kb']}, dirty_e={slot['dirty_e']}, dirty_w={slot['dirty_w']}{hs}, "
                    f"gw_ranges={slot['gw_ranges']}, bloom_all={slot['bloom_all']})"
                ),
                "knobs": [
                    "readback_event=1",
                    "readback_parallel=1",
                    "readback_preempt=1",
                    "readback_hash_min_kib=4",
                    "pacing_headroom_us=0",
                ],
                "recommendation": "Use event-based parallel readback and avoid bloom_all=1 full-range readback storms.",
            })

    # 5. Write-Watch & CPU Producer Thrash (PROF_LIVE_WRITES)
    writes = latest.get("writes") or (records["writes"][-1] if records.get("writes") else None)
    if writes:
        rw = writes["rw"]
        if rw["ovf"] > 0:
            bottlenecks.append({
                "id": "writes_watcher_overflow",
                "category": "write_watch",
                "severity": "critical",
                "score": 96.0 + min(20.0, writes["buffers"] / 8.0),
                "title": "SSBO read-watcher overflowed (PROF_LIVE_WRITES ovf=1)",
                "evidence": (
                    f"ovf={rw['ovf']}, buffers={writes['buffers']}, kb={writes['kb']}, "
                    f"watch={rw['watch']}, osc={rw['osc']}, ema={rw['ema_ms']:.1f} ms"
                ),
                "knobs": ["readback_event=1", "readback_parallel=1", "readback_hash_min_kib=8"],
                "recommendation": "Read-watcher overflow forces conservative invalidation/readback; prune tracked buffers or raise hash threshold.",
            })
        if rw["osc"] > 0:
            sev = "high" if rw["osc"] >= 4 else "medium"
            bottlenecks.append({
                "id": "writes_rw_oscillation",
                "category": "write_watch",
                "severity": sev,
                "score": round(65.0 + min(25.0, rw["osc"] * 3.0), 2),
                "title": "CPU/GPU buffer read-write oscillation detected",
                "evidence": (
                    f"osc={rw['osc']}, ovl={rw['ovl']}, buffers={writes['buffers']}, "
                    f"repeated={writes['repeated']}, discontinuous={writes['discontinuous']}, ema={rw['ema_ms']:.1f} ms"
                ),
                "knobs": ["readback_preempt=1", "readback_parallel=1", "vtx_static=1"],
                "recommendation": "Reduce CPU/GPU ping-pong on oscillating buffers via readback_preempt=1 and static staging.",
            })
        # rw["ema_ms"] is the EMA of host GPU-CPU production time (parse+vb+tex+rec),
        # not write-watch cost; only flag discontinuous/inactive write-watch churn here.
        if writes["discontinuous"] > 0 or writes["inactive"] > 4:
            sev = "medium" if writes["discontinuous"] > 4 else "low"
            bottlenecks.append({
                "id": "writes_cpu_producer_thrash",
                "category": "write_watch",
                "severity": sev,
                "score": round(25.0 + writes["discontinuous"] * 2.0 + writes["inactive"] * 1.0, 2),
                "title": "Discontinuous or inactive GPU-written SSBO buffers",
                "evidence": (
                    f"cpu_prod_ema={rw['ema_ms']:.1f} ms, buffers={writes['buffers']}, kb={writes['kb']}, "
                    f"discontinuous={writes['discontinuous']}, inactive={writes['inactive']}, "
                    f"cpu_pages={writes['cpu']}/{writes['pages']}, aliases={writes['aliases']}"
                ),
                "knobs": ["readback_hash_min_kib=4", "vtx_static=1", "tex_warm_sources=1"],
                "recommendation": "Tighten active write-watch ranges and avoid re-watching inactive or discontinuous allocations.",
            })

    # 6. GPU Execution Budget & Top Offenders (PROF_LIVE: + PROF_LIVE_CSBAR + PROF_LIVE f<N>)
    prof_live = latest.get("prof_live") or (records["prof_live"][-1] if records.get("prof_live") else None)
    if prof_live:
        tot_gpu = prof_live["total_ms"]
        fat_est = tot_gpu * 1.45
        offs = prof_live.get("offenders") or []
        if prof_live["cs_ms"] >= 4.0 or (tot_gpu >= 10.0 and prof_live["cs_ms"] >= 0.45 * tot_gpu):
            sev = _ms_severity(prof_live["cs_ms"], 4.0, 6.5, 9.5) or "medium"
            top_cs = [o for o in offs if o["kind"] == "CS"]
            off_str = (
                f"; top={top_cs[0]['va']} ({top_cs[0]['ms']:.2f} ms, grid={tuple(top_cs[0]['grid'])})"
                if top_cs else ""
            )
            bottlenecks.append({
                "id": "gpu_compute_bound",
                "category": "gpu",
                "severity": sev,
                "score": round(prof_live["cs_ms"] * 9.5, 2),
                "title": "GPU compute shader workload bound",
                "evidence": (
                    f"cs={prof_live['cs_ms']:.2f} ms ({prof_live['cs_count']} dispatches) of {tot_gpu:.2f} ms "
                    f"(Fat/Slim~{fat_est:.2f} ms), cs_bars={prof_live['cs_bars_emitted']}/{prof_live['cs_bars_total']}"
                    + off_str
                ),
                "knobs": ["probe_compute_sync=0", "sim_gpu_scale_pct=145"],
                "recommendation": "Inspect top CS VA and barrier emission ratio (cs_bars_emitted vs tracked).",
            })
        if prof_live["mesh_emul_ms"] >= 2.0:
            sev = _ms_severity(prof_live["mesh_emul_ms"], 2.0, 4.0, 7.0) or "medium"
            top_me = [o for o in offs if o["kind"] == "MESH"]
            off_str = (
                f"; top={top_me[0]['va0']} ({top_me[0]['ms']:.2f} ms, {top_me[0]['width']}x{top_me[0]['height']})"
                if top_me else ""
            )
            bottlenecks.append({
                "id": "gpu_mesh_emul_bound",
                "category": "gpu",
                "severity": sev,
                "score": round(prof_live["mesh_emul_ms"] * 9.5, 2),
                "title": "GPU mesh-shader emulation cost high",
                "evidence": f"mesh_emul={prof_live['mesh_emul_ms']:.2f} ms ({prof_live['mesh_emul_count']} passes)" + off_str,
                "knobs": ["pso_zero_omission=1", "stage2_workers=4"],
                "recommendation": "Profile top mesh-emul pass and verify shader/PSO optimization flags.",
            })
        if prof_live["gfx_pass_ms"] >= 7.5:
            sev = _ms_severity(prof_live["gfx_pass_ms"], 7.5, 10.5, 13.5) or "medium"
            top_rp = [o for o in offs if o["kind"] == "PASS"]
            off_str = (
                f"; top=fs0:{top_rp[0]['fs0']} ({top_rp[0]['ms']:.2f} ms, {top_rp[0]['draws']} draws, "
                f"{top_rp[0]['width']}x{top_rp[0]['height']})"
                if top_rp else ""
            )
            bottlenecks.append({
                "id": "gpu_gfx_pass_bound",
                "category": "gpu",
                "severity": sev,
                "score": round(prof_live["gfx_pass_ms"] * 8.5, 2),
                "title": "GPU graphics raster/fragment pass bound",
                "evidence": (
                    f"gfx_pass={prof_live['gfx_pass_ms']:.2f} ms ({prof_live['gfx_pass_count']} passes), "
                    f"total={tot_gpu:.2f} ms (Fat/Slim~{fat_est:.2f} ms)" + off_str
                ),
                "knobs": ["pso_tier0_fast=0", "pso_zero_omission=1", "sim_gpu_scale_pct=145"],
                "recommendation": "Inspect top fragment shader pass under Fat/Slim 145% GPU scaling.",
            })
        if tot_gpu >= 11.5 and not any(b["category"] == "gpu" for b in bottlenecks):
            sev = _ms_severity(tot_gpu, 11.5, 14.0, 16.7) or "medium"
            bottlenecks.append({
                "id": "gpu_total_budget",
                "category": "gpu",
                "severity": sev,
                "score": round(tot_gpu * 8.0, 2),
                "title": "Total GPU frame time threatens Fat/Slim 16.67 ms budget",
                "evidence": (
                    f"gpu_total={tot_gpu:.2f} ms (Fat/Slim 1.45x est={fat_est:.2f} ms), "
                    f"cs={prof_live['cs_ms']:.2f}, mesh={prof_live['mesh_emul_ms']:.2f}, gfx={prof_live['gfx_pass_ms']:.2f}"
                ),
                "knobs": ["sim_gpu_scale_pct=145", "probe_compute_sync=0"],
                "recommendation": "Test under ps5-fat on and target top GPU spans in PROF_LIVE.",
            })

    pl_frame = latest.get("prof_live_frame") or (records["prof_live_frame"][-1] if records.get("prof_live_frame") else None)
    if pl_frame and (pl_frame["preflight_ms"] >= 2.0 or pl_frame["pfor_ms"] >= 2.5):
        tot_f = pl_frame["preflight_ms"] + pl_frame["pfor_ms"]
        sev = _ms_severity(tot_f, 3.0, 5.0, 8.0) or "medium"
        bottlenecks.append({
            "id": "gpu_frame_preflight",
            "category": "resolve",
            "severity": sev,
            "score": round(tot_f * 9.0, 2),
            "title": "Frame preflight / parallel-for dynamic VB cost",
            "evidence": (
                f"f{pl_frame['frame']}: parse={pl_frame['parse_ms']:.2f}, preflight={pl_frame['preflight_ms']:.2f}, "
                f"pfor={pl_frame['pfor_ms']:.2f}, dyn={pl_frame['dyn_mib']}M, copies={pl_frame['copies']}, hits={pl_frame['hits']}"
            ),
            "knobs": ["vtx_static=1", "stage2_workers=4", "stage2_chunk_draws=96"],
            "recommendation": "Keep vtx_static=1 and verify static geometry cache hit rate.",
        })

    # 7. Occlusion query fallback & parked submissions (PROF_LIVE_OCC / PROF_LIVE_SUBMIT)
    occ = latest.get("occ") or (records["occ"][-1] if records.get("occ") else None)
    if occ and occ["fallback"] > 0:
        bottlenecks.append({
            "id": "occ_query_fallback",
            "category": "readback_sync",
            "severity": "high" if occ["fallback"] >= 16 else "medium",
            "score": round(45.0 + min(30.0, occ["fallback"]), 2),
            "title": "Occlusion query fallback path triggered",
            "evidence": (
                f"f={occ['frame']}: queries={occ['queries']}, qslots={occ['qslots']}, "
                f"nonzero={occ['nonzero']}, zero={occ['zero']}, fallback={occ['fallback']}"
            ),
            "knobs": ["sync_mode=1", "readback_event=1"],
            "recommendation": "Check occlusion query slot retention/sync when fallback > 0.",
        })

    submit = latest.get("submit") or (records["submit"][-1] if records.get("submit") else None)
    if submit and submit["parked"] > 0:
        bottlenecks.append({
            "id": "submit_channel_parked",
            "category": "parse",
            "severity": "high" if submit["parked"] >= 4 else "medium",
            "score": round(55.0 + submit["parked"] * 4.0, 2),
            "title": "GPU submit channel parked on syncpoint/dependency",
            "evidence": (
                f"batch={submit['batch']}, sp={submit['syncpt']}, fence={submit['fence']}, "
                f"parked={submit['parked']}, draws={submit['draws']}, cs={submit['cs']}, sem={submit['sem']}"
            ),
            "knobs": ["sync_mode=1", "arb_direct_wake=1"],
            "recommendation": "Inspect syncpoint release ordering for parked GPU channel submissions.",
        })

    # 8. Optional Direct Memory / VRAM pressure (via dm_metrics)
    dm_evaluated = False
    if dm_metrics is not None:
        dm_evaluated = True
        if isinstance(dm_metrics, dict) and "bottlenecks" in dm_metrics:
            dm_findings = dm_metrics["bottlenecks"]
        else:
            import dm_metrics as _dm_mod
            dm_findings = _dm_mod.diagnose_dm(dm_metrics).get("bottlenecks", [])
        for df in dm_findings:
            bottlenecks.append(dict(df))

    bottlenecks.sort(key=lambda b: (_sev_rank(b["severity"]), b["score"]), reverse=True)
    return {
        "bottlenecks": bottlenecks,
        "top_bottleneck": bottlenecks[0] if bottlenecks else None,
        "summary": {
            "prof_live_samples": len(records.get("prof_live", [])),
            "prof_live_frame_samples": len(records.get("prof_live_frame", [])),
            "parse_samples": len(records.get("parse", [])),
            "tex_samples": len(records.get("tex", [])),
            "comp_samples": len(records.get("comp", [])),
            "slot_samples": len(records.get("slot", [])),
            "writes_samples": len(records.get("writes", [])),
            "occ_samples": len(records.get("occ", [])),
            "submit_samples": len(records.get("submit", [])),
            "dm_evaluated": dm_evaluated,
            "critical_count": sum(1 for b in bottlenecks if b["severity"] == "critical"),
            "high_count": sum(1 for b in bottlenecks if b["severity"] == "high"),
            "medium_count": sum(1 for b in bottlenecks if b["severity"] == "medium"),
        },
    }


def format_diagnosis_report(diag: dict[str, Any]) -> str:
    """Render a compact, readable CLI bottleneck report."""
    bns = diag.get("bottlenecks") or []
    s = diag.get("summary") or {}
    lines = [
        f"PROF_LIVE Diagnosis: {len(bns)} bottleneck(s) "
        f"[critical={s.get('critical_count', 0)}, high={s.get('high_count', 0)}, medium={s.get('medium_count', 0)}]"
    ]
    if not bns:
        lines.append("  No active CPU/GPU/resolve/DM bottlenecks flagged.")
        return "\n".join(lines)
    for idx, b in enumerate(bns, 1):
        knobs = " ".join(b.get("knobs") or [])
        lines.append(f"  #{idx} [{b['severity'].upper()}] {b['title']} ({b['id']}, score={b['score']})")
        lines.append(f"      evidence: {b['evidence']}")
        if knobs:
            lines.append(f"      hot_lab set: {knobs}")
        if b.get("recommendation"):
            lines.append(f"      action: {b['recommendation']}")
    return "\n".join(lines)


def cmd_diagnose(args: argparse.Namespace) -> int:
    import dm_metrics as _dm_mod

    dm_input: Any = None
    if args.log:
        if args.log == "-":
            text = sys.stdin.read()
        else:
            text = Path(args.log).read_text(errors="replace")
        raw_lines = text.splitlines()
        if args.tail > 0:
            raw_lines = raw_lines[-args.tail:]
        records = parse_prof_live_lines(raw_lines)
        dm_rows = list(_dm_mod.records(raw_lines))
        if dm_rows:
            dm_input = dm_rows
    else:
        tail_n = args.tail if args.tail > 0 else 250
        st = try_status(args.host, args.port, timeout=5.0)
        if st is not None:
            dm_input = st
        if args.trigger_profile:
            try:
                debug_client.send_cmd(args.host, args.port, "profile", timeout=10.0)
            except Exception:
                pass
        kind, log_text = debug_client.send_cmd(args.host, args.port, f"log_tail {tail_n}", timeout=10.0)
        if kind != "text":
            raise RuntimeError("expected text response from log_tail")
        raw_lines = log_text.splitlines()
        records = parse_prof_live_lines(raw_lines)
        try:
            dm_rows = list(_dm_mod.records(raw_lines))
        except ValueError:
            # Ring-buffer log_tail can occasionally truncate a long dm_sites line mid-token.
            safe_lines = [ln for ln in raw_lines if "dm_sites:" not in ln]
            try:
                dm_rows = list(_dm_mod.records(safe_lines))
            except ValueError:
                dm_rows = []
        if dm_rows:
            dm_input = dm_rows

    diag = diagnose_live_bottlenecks(records, dm_metrics=dm_input)
    payload = {
        "source": args.log if args.log else f"{args.host}:{args.port}",
        "matched_lines": records["matched_count"],
        **diag,
        "latest": records["latest"],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_diagnosis_report(diag))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Local 1 Hz PS5 Pro console watcher & pad driver")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_l = sub.add_parser("launch", help="Launch a ROM cleanly, engage ps5-fat on, and watch boot locally at 1 Hz")
    sp_l.add_argument("rom", help="ROM filename or full /data/mariachii/roms/... path")
    sp_l.add_argument("--boot-timeout", type=float, default=60.0)
    sp_l.add_argument("--watch-s", type=float, default=45.0)
    sp_l.add_argument("--settle-s", type=float, default=12.0)
    sp_l.add_argument("--hang-s", type=float, default=15.0)
    sp_l.add_argument("--no-fat", action="store_true")
    sp_l.add_argument("--out-sheet", default="")
    sp_l.add_argument("--out-last", default="")

    sp_n = sub.add_parser("navigate", help="Run pad + sleep + snap sequence locally and save a contact sheet")
    sp_n.add_argument("--steps", required=True, help="Semicolon-separated steps, e.g. 'A 160; sleep 3; snap title'")
    sp_n.add_argument("--scale", type=int, default=2)
    sp_n.add_argument("--out-sheet", default="")

    sp_b = sub.add_parser("bundle", help="Capture 1080p shot, pass_dump, mframe, and 16-frame burst")
    sp_b.add_argument("--out-dir", required=True)
    sp_b.add_argument("--tag", required=True)
    sp_b.add_argument("--no-mframe", action="store_true")
    sp_b.add_argument("--no-burst", action="store_true")
    sp_b.add_argument("--with-threads", action="store_true")

    sp_d = sub.add_parser("diagnose", help="Parse PROF_LIVE* logs (file or live :6546) and rank bottlenecks")
    sp_d.add_argument("--log", default="", help="Offline klog/log file path (or '-' for stdin)")
    sp_d.add_argument("--tail", type=int, default=0, help="Inspect only last N lines (default all for --log, 250 live)")
    sp_d.add_argument("--trigger-profile", action="store_true", help="Send 'profile' to live server before reading log_tail")
    sp_d.add_argument("--json", action="store_true", help="Emit JSON output")

    args = ap.parse_args()
    if args.cmd == "launch":
        return cmd_launch(args)
    if args.cmd == "navigate":
        return cmd_navigate(args)
    if args.cmd == "bundle":
        return cmd_bundle(args)
    if args.cmd == "diagnose":
        if args.log:
            return cmd_diagnose(args)
        with ps5_lock.session("live diagnosis"):
            return cmd_diagnose(args)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ps5_lock.ConsoleOccupied as exc:
        sys.exit(str(exc))
