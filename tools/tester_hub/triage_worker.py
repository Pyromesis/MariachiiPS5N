#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Deterministic GPU-1 Auto-Triage Worker for Mariachii Closed Dev-Tester Pipeline.

Processes queued `.mcrash`, `.mframe`, and `.mseq` artifacts with zero AI tokens:
- Recovers orphaned `running` jobs back to `queued` on startup
- Enforces MemAvailable >= 6000 MiB and serializes heavy steps via `flock /tmp/mariachii_heavy.lock`
- Runs `tools/mcrash_triage.py --json` for `.mcrash` bundles
- Enforces the receipt's decompression limit and runs `mariachii-replay` on Linux GPU 1
- Computes PS5 screenshot vs Linux GPU-1 pixel diff metrics + heatmap + `.mseq` flicker metrics
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator

import numpy as np
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
TOOLS_DIR = THIS_DIR.parent
REPO_ROOT = TOOLS_DIR.parent
for p in (str(THIS_DIR), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from db import (  # noqa: E402
    MFRAME_SNAPSHOT_READ_FAILED, TesterHubDB, decompress_zstd_capped, replay_limit,
    report_evidence, report_frames, require_data_mount,
    capture_frame_count, utc_now_iso, validate_ticket_id, verification_image, verification_sources, verified_replay_ids,
)
from mframe_bank import (  # noqa: E402
    parse_replay_output,
    save_diff_heatmap,
    seq_frame_png_path,
)

MAX_DECOMPRESSED_BYTES = 512 * 1024 * 1024
MIN_MEM_AVAILABLE_MIB = 6000
HEAVY_LOCK_PATH = Path("/tmp/mariachii_heavy.lock")
DEFAULT_REPLAY_BIN = REPO_ROOT / "build-host" / "mariachii-replay"
MCRASH_TRIAGE_PY = TOOLS_DIR / "mcrash_triage.py"


def get_mem_available_mib() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) // 1024
    except OSError:
        pass
    return 0


@contextlib.contextmanager
def heavy_flock(lock_path: Path = HEAVY_LOCK_PATH) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


@contextlib.contextmanager
def _workspace(db: TesterHubDB, min_mem_mib: int, lock_path: Path,
               reserve: int = 0) -> Iterator[tempfile.TemporaryDirectory]:
    # One reservation covers decompression, replay and image processing. Recheck
    # the mount and host resources after waiting, before creating anything.
    with heavy_flock(lock_path):
        if get_mem_available_mib() < min_mem_mib:
            raise OSError("Insufficient memory after reserving the worker")
        db.check_space(reserve, db.max_bytes)
        scratch = tempfile.TemporaryDirectory(dir=db.data_dir / "tmp_chunks", prefix="triage-")
        with scratch:
            db.check_storage()
            yield scratch


def _mount_fstype(path: Path) -> str:
    """Return Linux mount filesystem type for path via /proc/mounts (empty if unknown)."""
    try:
        target = str(path.resolve())
        best_len = -1
        best_fs = ""
        with open("/proc/mounts", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp = parts[1].replace("\\040", " ")
                if target == mp or target.startswith(mp.rstrip("/") + "/"):
                    if len(mp) > best_len:
                        best_len = len(mp)
                        best_fs = parts[2]
        return best_fs
    except OSError:
        return ""


def _is_fast_non_tmpfs_base(data_dir: Path, base: Path, min_free_bytes: int) -> bool:
    try:
        if _mount_fstype(data_dir) in ("tmpfs", "ramfs"):
            return False
        parent = base.parent if not base.exists() else base
        if not parent.is_dir() or parent.is_symlink():
            return False
        fstype = _mount_fstype(parent)
        if fstype in ("", "tmpfs", "ramfs", "devtmpfs"):
            return False
        if parent.stat().st_dev == data_dir.stat().st_dev:
            return False
        return shutil.disk_usage(parent).free >= min_free_bytes
    except OSError:
        return False


def _select_reverify_scratch_root(db: TesterHubDB, needed_bytes: int) -> tuple[Path, bool]:
    """Use fast non-tmpfs SSD/NVMe scratch when data_dir sits on a separate slower volume."""
    raw_override = os.environ.get("TESTER_HUB_FAST_SCRATCH", "").strip()
    if raw_override.lower() in ("off", "0", "false", "none"):
        return db.data_dir / "tmp_chunks", False
    candidate = Path(raw_override) if raw_override else Path("/var/tmp/mariachii-tester-hub-scratch")
    if candidate.is_absolute() and _is_fast_non_tmpfs_base(db.data_dir, candidate, needed_bytes + (8 << 30)):
        try:
            candidate.mkdir(mode=0o700, parents=True, exist_ok=True)
            st = candidate.lstat()
            if not candidate.is_symlink() and candidate.is_dir() and st.st_uid == os.getuid():
                return candidate, True
        except OSError:
            pass
    return db.data_dir / "tmp_chunks", False


def _select_reverify_shader_cache(db: TesterHubDB) -> Path:
    """Return a persistent 0700 Vulkan/Mesa/NVIDIA shader cache dir for Processed re-replays."""
    override = os.environ.get("TESTER_HUB_SHADER_CACHE_DIR", "").strip()
    if override:
        p = Path(override)
        if p.is_absolute() and not p.is_symlink():
            p.mkdir(mode=0o700, parents=True, exist_ok=True)
            return p
    fast_cache = Path("/var/tmp/mariachii-tester-hub-shader-cache")
    if _is_fast_non_tmpfs_base(db.data_dir, fast_cache, 4 << 30):
        try:
            fast_cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            st = fast_cache.lstat()
            if not fast_cache.is_symlink() and fast_cache.is_dir() and st.st_uid == os.getuid():
                return fast_cache
        except OSError:
            pass
    local_cache = db.data_dir / "verified" / ".shader_cache"
    local_cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    return local_cache


def _worker_env(folder: Path, *, cache_dir: Path | None = None) -> dict[str, str]:
    # Keep service settings out of child processes. Developer dump switches can
    # redirect artifacts outside the worker's private directory.
    excluded = {"DUMP_P15_GS", "CHECK_DI313", "CHECK_POST", "STOP_AFTER_CS", "DUMP_CS_DLSS",
                "MARIACHII_REPLAY_TEST", "MARIACHII_SKIP_DI", "MARIACHII_TEST_SECONDARY_OOM"}
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("TESTER_HUB_", "MARIACHII_DUMP_")) and k not in excluded}
    shader_dir = str(cache_dir) if cache_dir is not None else str(folder)
    env.update(TMPDIR=str(folder), TEMP=str(folder), TMP=str(folder),
               XDG_CACHE_HOME=shader_dir, MESA_SHADER_CACHE_DIR=shader_dir)
    if cache_dir is not None:
        env["__GL_SHADER_DISK_CACHE"] = "1"
        env["__GL_SHADER_DISK_CACHE_PATH"] = shader_dir
        env["__GL_SHADER_DISK_CACHE_SKIP_CLEANUP"] = "1"
    return env


def build_gpu1_env(
    no_validation: bool = False,
    *,
    folder: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, str]:
    env = _worker_env(folder, cache_dir=cache_dir) if folder else os.environ.copy()
    env["VK_LOADER_LAYERS_DISABLE"] = "VK_LAYER_DUAL3080_offload"
    env["MESA_VK_DEVICE_SELECT"] = "pci:0000:2e:00.0"
    env.setdefault("MARIACHII_SSBO_POOL_MIB", "1024")
    if no_validation:
        env.pop("VK_INSTANCE_LAYERS", None)
    else:
        env["VK_INSTANCE_LAYERS"] = "VK_LAYER_KHRONOS_validation"
    return env


def compute_pixel_diff(ps5_png: Path, replay_png: Path, diff_out: Path) -> dict[str, Any]:
    with Image.open(ps5_png) as pim:
        p_arr = np.asarray(pim.convert("RGB"), dtype=np.int16)
    with Image.open(replay_png) as rim:
        r_arr = np.asarray(rim.convert("RGB"), dtype=np.int16)

    if p_arr.shape != r_arr.shape:
        return {
            "size_mismatch": True,
            "ps5_size": [int(p_arr.shape[1]), int(p_arr.shape[0])],
            "replay_size": [int(r_arr.shape[1]), int(r_arr.shape[0])],
            "mae": None,
            "rmse": None,
            "max_channel_diff": None,
            "diff_pct": None,
            "psnr_db": None,
            "diff_generated": False,
        }

    abs_diff = np.abs(r_arr - p_arr)
    px_max = abs_diff.max(axis=2)
    mae = float(abs_diff.mean())
    mse = float(np.square(abs_diff.astype(np.float64)).mean())
    rmse = math.sqrt(mse)
    psnr_db: float | None = None if mse == 0.0 else float(20.0 * math.log10(255.0 / rmse))
    max_ch = int(abs_diff.max())
    diff_pct = float((px_max > 2).mean() * 100.0)
    save_diff_heatmap(abs_diff, diff_out)
    return {
        "size_mismatch": False,
        "ps5_size": [int(p_arr.shape[1]), int(p_arr.shape[0])],
        "replay_size": [int(r_arr.shape[1]), int(r_arr.shape[0])],
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "max_channel_diff": max_ch,
        "diff_pct": round(diff_pct, 6),
        "psnr_db": None if psnr_db is None else round(psnr_db, 4),
        "diff_generated": diff_out.is_file(),
    }


def _wait_for_ram(min_mib: int, timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        avail = get_mem_available_mib()
        if avail >= min_mib:
            return True
        time.sleep(1.0)
    return get_mem_available_mib() >= min_mib


def triage_crash_job(
    db: TesterHubDB,
    crash: dict[str, Any],
    *,
    min_mem_mib: int = MIN_MEM_AVAILABLE_MIB,
    lock_path: Path = HEAVY_LOCK_PATH,
) -> dict[str, Any]:
    cid = crash["id"]
    if crash["kind"] == "unclean_exit":
        db.finish_crash_triage(crash_id=cid, triage_status="done", triage_obj={"kind": "unclean_exit"})
        return {"id": cid, "kind": "crash", "status": "done"}

    rel = crash.get("bundle_relpath") or ""
    bundle_path = db.data_dir / rel if rel else None
    if bundle_path is None or not bundle_path.is_file():
        db.finish_crash_triage(
            crash_id=cid,
            triage_status="failed",
            triage_obj={},
            triage_error="missing .mcrash bundle file",
        )
        return {"id": cid, "kind": "crash", "status": "failed"}

    if not _wait_for_ram(min_mem_mib, timeout_s=15.0):
        db.finish_crash_triage(
            crash_id=cid,
            triage_status="failed",
            triage_obj={},
            triage_error=f"insufficient host RAM (< {min_mem_mib} MiB)",
        )
        return {"id": cid, "kind": "crash", "status": "failed"}

    cmd = [sys.executable, "-B", str(MCRASH_TRIAGE_PY), str(bundle_path), "--json"]
    with _workspace(db, min_mem_mib, lock_path) as scratch:
        proc = subprocess.run(
            cmd,
            env=_worker_env(Path(scratch.name)),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=60.0,
            check=False,
        )

    if proc.returncode != 0:
        err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-8000:]
        db.finish_crash_triage(
            crash_id=cid,
            triage_status="failed",
            triage_obj={},
            triage_error=f"mcrash_triage exit {proc.returncode}: {err_tail}",
        )
        return {"id": cid, "kind": "crash", "status": "failed"}

    try:
        summary = json.loads(proc.stdout)
    except Exception as exc:
        db.finish_crash_triage(
            crash_id=cid,
            triage_status="failed",
            triage_obj={},
            triage_error=f"mcrash_triage invalid JSON: {exc}",
        )
        return {"id": cid, "kind": "crash", "status": "failed"}

    hdr = summary.get("header") or {}
    fault_kind_override = str(hdr.get("fault_kind") or "")
    fault_addr_override = ""
    host_rip = hdr.get("host_rip")
    if isinstance(host_rip, int) and host_rip:
        fault_addr_override = f"0x{host_rip:x}"
    elif hdr.get("fault_gva"):
        fault_addr_override = f"0x{int(hdr['fault_gva']):x}"

    db.finish_crash_triage(
        crash_id=cid,
        triage_status="done",
        triage_obj=summary,
        fault_kind_override=fault_kind_override,
        fault_addr_override=fault_addr_override,
    )
    return {"id": cid, "kind": "crash", "status": "done"}


def _sync_dirs(*folders: Path) -> None:
    for folder in folders:
        fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _input_digest(db: TesterHubDB, report: dict[str, Any]) -> str:
    keys = ("id", "tester_id", "created_at", "category", "payload_type", "compressed_sha256",
            "compressed_size", "uncompressed_size", "diagnostics")
    digest = hashlib.sha256(json.dumps([report[k] for k in keys], sort_keys=True).encode())
    root = db.data_dir / "reports" / report["id"]
    for rel in (report["payload_relpath"], report["screenshot_relpath"], *report["burst_relpaths"]):
        if not rel:
            continue
        src = db.data_dir / rel
        if src.parent != root or src != src.resolve() or not src.is_file():
            raise OSError("Unexpected replay input")
        with os.fdopen(os.open(src, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
            size = os.fstat(f.fileno()).st_size
            limit = replay_limit(report, packed=True) if src.suffix == ".zst" else MAX_DECOMPRESSED_BYTES
            if not 0 < size <= limit or (src.suffix == ".zst" and size != report["compressed_size"]):
                raise ValueError("Stored replay input size changed")
            value = hashlib.file_digest(f, "sha256").hexdigest()
        if src.suffix == ".zst" and value != report["compressed_sha256"]:
            raise ValueError("Stored replay digest changed")
        digest.update(src.name.encode() + bytes.fromhex(value))
    return digest.hexdigest()


def _replay_images(folder: Path) -> dict[str, list[Any]]:
    images = {}
    for src in folder.iterdir():
        st = src.lstat()
        if (not re.fullmatch(r"(?:replay|diff)(?:_f\d{2})?\.png", src.name) or src.is_symlink()
                or not src.is_file() or st.st_nlink != 1 or not 0 < st.st_size <= 8 << 20):
            raise OSError("Unexpected replay output")
        with os.fdopen(os.open(src, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
            if not os.path.samestat(st, os.fstat(f.fileno())):
                raise OSError("Replay output changed")
            images[src.name] = [st.st_ino, st.st_size, hashlib.file_digest(f, "sha256").hexdigest()]
            os.fsync(f.fileno())
    return images


def _resume_replay(db: TesterHubDB, report: dict[str, Any], pending: dict[str, Any]) -> str:
    """Only adopt a previously journaled directory with identical inputs and outputs."""
    db.check_space(0, db.max_bytes)
    rid = report["id"]
    if not isinstance(pending, dict) or not isinstance(pending.get("result"), dict):
        raise ValueError("Invalid replay publication record")
    result = pending["result"]
    name = pending.get("staging", "")
    if (not isinstance(name, str) or not re.fullmatch(r"derived-[\w-]+", name) or result.get("report_id") != rid
            or result.get("triage_status") not in ("done", "partial", "failed")
            or not isinstance(result.get("triage_obj"), dict)
            or pending.get("inputs") != _input_digest(db, report)):
        raise OSError("Replay publication no longer matches this report")
    final = db.data_dir / "triage" / rid
    staging = db.data_dir / "tmp_chunks" / name
    if os.path.lexists(final) == os.path.lexists(staging):
        raise OSError("Replay publication location ambiguous")
    folder = final if os.path.lexists(final) else staging
    st = folder.lstat()
    if (folder.is_symlink() or not folder.is_dir() or [st.st_dev, st.st_ino] != pending.get("directory")
            or _replay_images(folder) != pending.get("images")):
        raise OSError("Replay publication ownership or contents changed")
    db.check_storage()
    if folder == staging:
        if os.path.lexists(final):
            raise OSError("Replay destination already occupied")
        staging.rename(final)
    _sync_dirs(final, final.parent, staging.parent)
    db.finish_report_triage(**result)
    return result["triage_status"]


def _finish_replay(db: TesterHubDB, staging: Path, inputs: str, **result: Any) -> None:
    """Publish only verified images, using a single same-volume directory rename."""
    if not result["disk_bytes_delta"]:
        db.finish_report_triage(**result)
        return
    db.check_space(0, db.max_bytes)  # The files in staging are already counted.
    rid = result["report_id"]
    final = db.data_dir / "triage" / rid
    if final.exists() or final.is_symlink():
        raise OSError("Replay destination already occupied")
    identity = staging.stat()
    images = _replay_images(staging)
    if sum(image[1] for image in images.values()) != result["disk_bytes_delta"]:
        raise OSError("Replay publication size changed")
    _sync_dirs(staging, staging.parent)
    db.prepare_replay(rid, {"directory": [identity.st_dev, identity.st_ino], "staging": staging.name,
                            "inputs": inputs, "images": images, "result": result})
    db.check_storage()
    if os.path.lexists(final):
        raise OSError("Replay destination already occupied")
    staging.rename(final)
    try:
        _sync_dirs(final, final.parent, staging.parent)
        db.finish_report_triage(**result)
    except (OSError, sqlite3.Error, ValueError):
        db.check_storage()
        if (db.get_report(rid) or {}).get("triage_status") == result["triage_status"]:
            return
        if (os.path.samestat(identity, final.lstat()) and not os.path.lexists(staging)
                and _replay_images(final) == images):
            final.rename(staging)
        raise


def triage_report_job(
    db: TesterHubDB,
    report: dict[str, Any],
    *,
    replay_bin: Path = DEFAULT_REPLAY_BIN,
    no_validation: bool = False,
    min_mem_mib: int = MIN_MEM_AVAILABLE_MIB,
    lock_path: Path = HEAVY_LOCK_PATH,
) -> dict[str, Any]:
    rid = report["id"]
    ptype = report.get("payload_type") or "none"
    pending = db.pending_replay(rid)
    if pending is not None:
        with heavy_flock(lock_path):
            status = _resume_replay(db, report, pending)
            return {"id": rid, "kind": "report", "status": status}
    if ptype == "none":
        db.finish_report_triage(report_id=rid, triage_status="done", triage_obj={"skipped": "no_payload"})
        return {"id": rid, "kind": "report", "status": "done"}

    payload_rel = report.get("payload_relpath") or ""
    payload_src = db.data_dir / payload_rel if payload_rel else None
    if payload_src is None or not payload_src.is_file():
        db.finish_report_triage(
            report_id=rid,
            triage_status="failed",
            triage_obj={},
            triage_error="missing compressed capture payload",
        )
        return {"id": rid, "kind": "report", "status": "failed"}

    if not replay_bin.exists():
        db.finish_report_triage(
            report_id=rid,
            triage_status="failed",
            triage_obj={},
            triage_error=f"replay binary not found: {replay_bin}",
        )
        return {"id": rid, "kind": "report", "status": "failed"}

    if not _wait_for_ram(min_mem_mib, timeout_s=15.0):
        db.finish_report_triage(
            report_id=rid,
            triage_status="failed",
            triage_obj={},
            triage_error=f"insufficient host RAM (< {min_mem_mib} MiB)",
        )
        return {"id": rid, "kind": "report", "status": "failed"}

    is_mseq = ptype == "mseq"
    ext = ".mseq" if is_mseq else ".mframe"

    raw_limit = report.get("uncompressed_size") or MAX_DECOMPRESSED_BYTES
    if not 0 < raw_limit <= replay_limit(report):
        raise ValueError("Replay exceeds the decompression limit")
    # The host reader holds the capture while decoding the frames. Keep its
    # input allocation separate from the memory reserved for Vulkan and output.
    min_mem_mib += max(0, raw_limit - MAX_DECOMPRESSED_BYTES + (1 << 20) - 1) >> 20
    with _workspace(db, min_mem_mib, lock_path, raw_limit) as scratch, \
            tempfile.TemporaryDirectory(dir=db.data_dir / "tmp_chunks", prefix="derived-") as staging:
        td_path = Path(scratch.name)
        triage_dir = Path(staging)
        raw_capture = td_path / f"capture{ext}"
        try:
            inputs = _input_digest(db, report)
            if payload_src.suffix == ".zst":
                size = decompress_zstd_capped(payload_src, raw_capture, raw_limit)
            else:
                if payload_src.stat().st_size > raw_limit:
                    raise ValueError("Raw replay too large")
                shutil.copyfile(payload_src, raw_capture)
                size = raw_capture.stat().st_size
            if not size or (report.get("uncompressed_size") and size != raw_limit):
                raise ValueError("Replay size changed")
        except Exception as exc:
            db.finish_report_triage(
                report_id=rid,
                triage_status="failed",
                triage_obj={},
                triage_error=f"zstd decompression failed: {exc}",
            )
            return {"id": rid, "kind": "report", "status": "failed"}

        # The capture determines the output inventory. A successful child
        # process alone cannot prove it completed the requested sequence.
        frames_limit = capture_frame_count(raw_capture, report)
        diff_limit = min(frames_limit, 1 + len(report["burst_relpaths"]))
        db.check_space((frames_limit + diff_limit + 2) * (8 << 20), db.max_bytes)
        out_png_tmp = td_path / "replay.png"
        cmd = [str(replay_bin.absolute()), str(raw_capture)]
        if is_mseq:
            cmd.append("--seq")
        cmd.extend(["--pass-dump", "--out", str(out_png_tmp)])

        env = build_gpu1_env(no_validation=no_validation, folder=td_path)
        replay_timeout = max(300.0, 240.0 + frames_limit * 10.0) if is_mseq else 300.0
        proc = subprocess.run(
            cmd,
            env=env,
            cwd=td_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=replay_timeout,
            check=False,
        )
        db.check_space(0, db.max_bytes)

        if proc.returncode != 0:
            err_tail = (proc.stdout or "").strip()[-12000:]
            parsed_fail = parse_replay_output(proc.stdout or "")
            db.finish_report_triage(
                report_id=rid,
                triage_status="failed",
                triage_obj={"parsed": parsed_fail, "stdout_tail": err_tail},
                triage_error=f"mariachii-replay exit {proc.returncode}: {err_tail}",
                vuid_count=int(parsed_fail.get("vuid_errors", 0)),
                nan_count=max(int(parsed_fail.get("nan_total", 0)), int(parsed_fail.get("nan_producers", 0))),
            )
            return {"id": rid, "kind": "report", "status": "failed"}

        parsed = parse_replay_output(proc.stdout or "")
        seq_rels: list[str] = []
        disk_delta = 0

        failures = []
        # Keep diagnostic pictures even for failed runs. Only the complete
        # timeline accepted by re-verification can produce a passing status.
        try:
            ids = _verified_frame_ids(proc.stdout or "", parsed, frames_limit, is_mseq)
            _check_replay_outputs(out_png_tmp, frames_limit, is_mseq)
            capture = report["diagnostics"].get("capture")
            if isinstance(capture, dict) and capture.get("native_frame_ids"):
                verification_sources(report, ids)
            elif report["diagnostics"].get("replay_source_ids", ids) != ids:
                raise ValueError("Replay frame IDs differ from recorded source IDs")
        except ValueError as exc:
            failures.append(str(exc))
        if is_mseq:
            replay_ids = [""] * frames_limit
            seen = set()
            for line in (proc.stdout or "").splitlines():
                frame = re.match(r"replay: mseq frame (\d{1,2})/(\d{1,2}) f(\d{1,20}) ", line)
                if frame and int(frame[2]) == parsed["seq_frames"]:
                    slot = int(frame[1]) - 1
                    if 0 <= slot < frames_limit:
                        replay_ids[slot] = "" if slot in seen else frame[3]
                        seen.add(slot)
            for fi in range(frames_limit):
                src_f = seq_frame_png_path(out_png_tmp, fi)
                if src_f.is_file() and src_f.stat().st_size > 0:
                    # Check every output, including slots without a native
                    # screenshot. Keep the images for diagnosing a failed run.
                    with Image.open(src_f) as image:
                        if image.format != "PNG" or image.size != (parsed["output_w"], parsed["output_h"]):
                            failures.append(f"Invalid replay image or dimensions at frame {fi + 1}")
                    dst_f = triage_dir / f"replay_f{fi:02d}.png"
                    src_f.rename(dst_f)
                    disk_delta += dst_f.stat().st_size
                    seq_rels.append(f"triage/{rid}/replay_f{fi:02d}.png")
            primary_src = triage_dir / "replay_f00.png"
        else:
            replay_ids = [str(parsed["frame_num"])] if parsed.get("frame_num") is not None else []
            primary_src = out_png_tmp

        replay_rel = ""
        replay_dst = triage_dir / "replay.png"
        if not primary_src.is_symlink() and primary_src.is_file() and 0 < primary_src.stat().st_size <= 8 << 20:
            if not is_mseq:
                with Image.open(primary_src) as image:
                    if image.format != "PNG" or image.size != (parsed["output_w"], parsed["output_h"]):
                        failures.append("Invalid replay image or dimensions at frame 1")
            shutil.copy2(primary_src, replay_dst)
            disk_delta += replay_dst.stat().st_size
            replay_rel = f"triage/{rid}/replay.png"

        diff_rel = ""
        diff_metrics: dict[str, Any] = {}
        comparisons = {}
        frames = report_frames({**report, "replay_relpath": replay_rel, "replay_seq_relpaths": seq_rels,
                                "triage": {"replay_frame_ids": replay_ids}, "triage_status": "done"})
        for i, frame in enumerate(frames):
            legacy_primary = i == 0 and frame["issue"].startswith("Legacy")
            if not frame["verified"] and not legacy_primary:
                continue
            native_png = db.data_dir / frame["native"]
            replay_png = triage_dir / Path(frame["replay"]).name
            if not native_png.is_file() or not replay_png.is_file():
                continue
            dst = triage_dir / ("diff.png" if i == 0 else f"diff_f{i:02d}.png")
            metrics = compute_pixel_diff(native_png, replay_png, dst)
            if metrics["size_mismatch"]:
                failures.append(f"Native and replay dimensions differ at frame {i + 1}")
            rel = ""
            if metrics["diff_generated"]:
                disk_delta += dst.stat().st_size
                rel = f"triage/{rid}/{dst.name}"
            if frame["verified"]:
                comparisons[frame["id"]] = {"native": frame["native"], "replay": frame["replay"],
                                            "diff": rel, "metrics": metrics}
            if i == 0:
                diff_rel, diff_metrics = rel, metrics

        vuid_count = int(parsed.get("vuid_errors", 0))
        nan_count = max(int(parsed.get("nan_total", 0)), int(parsed.get("nan_producers", 0)))
        flk = parsed.get("seq_flicker") or {}
        tmae = flk.get("tMAE")
        alt_px = flk.get("alt_px")

        triage_obj = {
            "replay": parsed,
            "replay_frame_ids": replay_ids,
            "comparisons": comparisons,
            "pixel_diff": diff_metrics,
            "stdout_tail": (proc.stdout or "").strip()[-8000:],
        }

        outcome = {**report, "replay_relpath": replay_rel, "replay_seq_relpaths": seq_rels,
                   "triage": triage_obj, "triage_status": "done"}
        outcome["frames"] = report_frames(outcome)
        evidence = report_evidence(outcome)
        triage_obj["partial"] = evidence["partial"]
        # A nonzero difference is a diagnostic finding. It is only meaningful
        # when every requested pair was measured by a valid replay.
        if not evidence["replayed_frames"]:
            failures.append("Replay produced no images")
        if vuid_count:
            failures.append("VUID validation errors")
        if nan_count or parsed.get("inf_total") or parsed.get("inf_producers"):
            failures.append("Non-finite pixels")
        if parsed.get("coverage_missing_bytes"):
            failures.append("Missing memory coverage")
        if (parsed.get("mframe_flags") or 0) & MFRAME_SNAPSHOT_READ_FAILED:
            failures.append("Incomplete memory snapshot")
        status = "failed" if failures else "partial" if evidence["partial"] else "done"
        reason = ", ".join(failures) if failures else evidence["reason"]
        # Leave no raw capture or child scratch in the durable publication window.
        scratch.cleanup()
        _finish_replay(
            db, triage_dir, inputs,
            report_id=rid,
            triage_status=status,
            triage_error=reason,
            triage_obj=triage_obj,
            replay_relpath=replay_rel,
            replay_seq_relpaths=seq_rels,
            diff_relpath=diff_rel,
            vuid_count=vuid_count,
            nan_count=nan_count,
            mae=diff_metrics.get("mae"),
            diff_pct=diff_metrics.get("diff_pct"),
            psnr_db=diff_metrics.get("psnr_db"),
            tmae=tmae,
            alt_px=alt_px,
            disk_bytes_delta=disk_delta,
        )
        return {"id": rid, "kind": "report", "status": status}


def get_repo_git_rev(repo_root: Path = REPO_ROOT) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()[:64]
    except Exception:
        pass
    return ""


def _elf_build_id(fd: int) -> str:
    """Read NT_GNU_BUILD_ID from a Linux ELF64 PT_NOTE, including stripped binaries."""
    header = os.pread(fd, 64, 0)
    if len(header) != 64 or not header.startswith(b"\x7fELF\x02\x01"):
        raise ValueError("Replay executable is not a little-endian ELF64 file")
    offset, = struct.unpack_from("<Q", header, 32)
    stride, count = struct.unpack_from("<HH", header, 54)
    if stride != 56 or count > 1024:
        raise ValueError("Invalid replay program header table")
    for i in range(count):
        phdr = os.pread(fd, stride, offset + i * stride)
        if len(phdr) != stride or struct.unpack_from("<I", phdr)[0] != 4:  # PT_NOTE
            continue
        start, length = struct.unpack_from("<Q16xQ", phdr, 8)
        if length > 1 << 20:
            raise ValueError("Oversized replay ELF notes")
        notes = os.pread(fd, length, start)
        pos = 0
        while pos + 12 <= len(notes):
            namesz, size, kind = struct.unpack_from("<III", notes, pos)
            name = pos + 12
            desc = name + ((namesz + 3) & ~3)
            if (kind == 3 and notes[name:name + namesz] == b"GNU\0" and
                    0 < size <= 64 and desc + size <= len(notes)):
                return notes[desc:desc + size].hex()
            pos = desc + ((size + 3) & ~3)
    raise ValueError("Replay executable lacks a GNU build ID")


@contextlib.contextmanager
def _pinned_replay(path: Path, repo_root: Path) -> Iterator[tuple[int, dict]]:
    def stamp(st: os.stat_result) -> tuple[int, ...]:
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    with path.open("rb") as binary:
        fd = binary.fileno()
        initial = stamp(os.fstat(fd))
        identity = {
            "replay_build_id": _elf_build_id(fd),
            "replay_sha256": hashlib.file_digest(binary, "sha256").hexdigest(),
            "checkout_rev": get_repo_git_rev(repo_root),
        }
        if initial != stamp(path.stat()):
            raise ValueError("Replay executable changed before launch")
        yield fd, identity
        if initial != stamp(path.stat()) or initial != stamp(os.fstat(fd)):
            raise ValueError("Replay executable changed during verification")


def _publish_verified_dir(db: TesterHubDB, ticket_id: str, staging: Path) -> Path:
    """Atomically swap staging into <data_dir>/verified/<ticket_id> without touching original reports."""
    tid = validate_ticket_id(ticket_id)
    verified_root = db.data_dir / "verified"
    verified_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    final = verified_root / tid
    backup: Path | None = None

    # Sync all files in staging before rename
    for child in staging.iterdir():
        st = child.lstat()
        if child.is_symlink() or not child.is_file() or st.st_nlink != 1:
            raise OSError(f"Unexpected verified artifact: {child.name}")
        with os.fdopen(os.open(child, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
            os.fsync(f.fileno())
    _sync_dirs(staging, staging.parent)
    db.check_storage()

    if os.path.lexists(final):
        if final.is_symlink() or not final.is_dir():
            raise OSError("Unexpected existing verified destination")
        backup = db.data_dir / "tmp_chunks" / f".old-verify-{tid}-{os.getpid()}-{time.monotonic_ns()}"
        final.rename(backup)
    try:
        staging.rename(final)
        _sync_dirs(final, verified_root, staging.parent)
    except Exception:
        if backup is not None and backup.is_dir() and not os.path.lexists(final):
            try:
                backup.rename(final)
            except OSError:
                pass
        raise
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)
    return final


def _verified_frame_ids(output: str, parsed: dict, expected: int, is_mseq: bool) -> list[str]:
    # A truncated or malformed extra line can be absent from parsed results.
    # Reject it even when the remaining events form one complete timeline.
    markers = re.findall(r"^\s*replay: (loaded_seq|loaded|mseq start frame|mseq frame|mseq_flicker|rendered|repeat_live)\b",
                         output, re.MULTILINE)
    required = (["loaded_seq"] + ["mseq start frame", "mseq frame"] * expected + ["mseq_flicker", "rendered"]
                if is_mseq else ["loaded", "rendered"])
    if markers != required:
        raise ValueError("Missing, repeated or out-of-order replay markers")
    return verified_replay_ids(parsed, expected, is_mseq)


def _check_replay_outputs(out: Path, count: int, is_mseq: bool) -> list[Path]:
    frames = [seq_frame_png_path(out, i) for i in range(count)] if is_mseq else []
    if set(out.parent.glob("replay_f*.png")) != set(frames):
        raise ValueError("Missing or unexpected sequence output")
    for path in [out, *frames]:
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 8 << 20:
            raise ValueError(f"Missing or invalid replay output {path.name}")
    if is_mseq:
        with out.open("rb") as primary, frames[-1].open("rb") as last:
            if hashlib.file_digest(primary, "sha256").digest() != hashlib.file_digest(last, "sha256").digest():
                raise ValueError("Primary output differs from final sequence frame")
    return frames


def _stage_replay_outputs(out: Path, staging: Path, count: int, is_mseq: bool) -> list[Path]:
    frames = _check_replay_outputs(out, count, is_mseq)
    for path in [out, *frames]:
        shutil.move(str(path), str(staging / path.name))
    return [staging / path.name for path in frames or [out]]


def run_processed_reverify(
    db: TesterHubDB,
    ticket_id: str,
    *,
    replay_bin: Path = DEFAULT_REPLAY_BIN,
    no_validation: bool = False,
    min_mem_mib: int = MIN_MEM_AVAILABLE_MIB,
    lock_path: Path = HEAVY_LOCK_PATH,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Re-replay a fixed ticket's capture on Linux GPU 1 with Khronos validation and flock serialization.

    Writes verified PNGs, PS5-vs-New diffs, Old-vs-New diffs, and metrics.json strictly under
    `<hub_data_dir>/verified/<ticket_id>/` without mutating original report or triage files.
    """
    tid = validate_ticket_id(ticket_id)
    verified_rev = ""
    identity: dict[str, str] = {}

    def reject(reason: str) -> dict:
        failure = {"verified_status": "failed", "verified_rev": verified_rev, "verified_error": reason,
                   "verified_metrics": {**identity, "identity_verified": False, "frame_count": 0}}
        db.finish_ticket_reverify(tid, **failure)
        return {"ticket_id": tid, **failure}

    ticket = db.get_ai_ticket(tid)
    if ticket is None:
        raise KeyError(f"ticket {tid} not found")
    if ticket["source_kind"] != "report":
        err = "only report tickets with .mframe/.mseq payloads can be re-replayed"
        db.finish_ticket_reverify(tid, verified_status="failed", verified_rev=verified_rev, verified_error=err)
        return {"ticket_id": tid, "verified_status": "failed", "verified_rev": verified_rev, "verified_error": err}

    report = db.get_report(ticket["source_id"])
    if report is None:
        err = "source report no longer exists"
        db.finish_ticket_reverify(tid, verified_status="failed", verified_rev=verified_rev, verified_error=err)
        return {"ticket_id": tid, "verified_status": "failed", "verified_rev": verified_rev, "verified_error": err}

    ptype = report.get("payload_type") or "none"
    payload_rel = report.get("payload_relpath") or ""
    payload_src = db.data_dir / payload_rel if payload_rel else None
    if ptype not in ("mframe", "mseq") or payload_src is None or not payload_src.is_file():
        err = "missing replayable .mframe/.mseq capture payload"
        db.finish_ticket_reverify(tid, verified_status="failed", verified_rev=verified_rev, verified_error=err)
        return {"ticket_id": tid, "verified_status": "failed", "verified_rev": verified_rev, "verified_error": err}

    if not _wait_for_ram(min_mem_mib, timeout_s=15.0):
        err = f"insufficient host RAM (< {min_mem_mib} MiB)"
        db.finish_ticket_reverify(tid, verified_status="failed", verified_rev=verified_rev, verified_error=err)
        return {"ticket_id": tid, "verified_status": "failed", "verified_rev": verified_rev, "verified_error": err}

    is_mseq = ptype == "mseq"
    ext = ".mseq" if is_mseq else ".mframe"
    raw_limit = report.get("uncompressed_size") or MAX_DECOMPRESSED_BYTES
    if not 0 < raw_limit <= replay_limit(report):
        err = "replay exceeds approved decompression limit"
        db.finish_ticket_reverify(tid, verified_status="failed", verified_rev=verified_rev, verified_error=err)
        return {"ticket_id": tid, "verified_status": "failed", "verified_rev": verified_rev, "verified_error": err}

    eff_min_mem = min_mem_mib + (max(0, raw_limit - MAX_DECOMPRESSED_BYTES + (1 << 20) - 1) >> 20)
    old_metrics = db._extract_old_metrics(ticket, report)
    report_root = db.data_dir / "reports" / report["id"]

    with heavy_flock(lock_path):
        if get_mem_available_mib() < eff_min_mem:
            err = f"insufficient host RAM (< {eff_min_mem} MiB)"
            db.finish_ticket_reverify(tid, verified_status="failed", verified_rev=verified_rev, verified_error=err)
            return {"ticket_id": tid, "verified_status": "failed", "verified_rev": verified_rev, "verified_error": err}

        scratch_root, external_scratch = _select_reverify_scratch_root(db, raw_limit)
        shader_cache_dir = _select_reverify_shader_cache(db)
        db.check_space(0 if external_scratch else raw_limit, db.max_bytes)

        scratch = tempfile.TemporaryDirectory(dir=scratch_root, prefix=f"reverify-{tid}-")
        staging_dir = Path(tempfile.mkdtemp(dir=db.data_dir / "tmp_chunks", prefix=f"verify-{tid}-"))
        try:
            db.check_storage()
            td_path = Path(scratch.name)
            raw_capture = td_path / f"capture{ext}"
            try:
                # Validate payload path/size without double-reading the compressed archive;
                # SHA-256 verification runs inline during the single decompression pass.
                if payload_src.parent != report_root or payload_src != payload_src.resolve() or not payload_src.is_file():
                    raise OSError("Unexpected replay input")
                src_size = payload_src.stat().st_size
                raw_digest = hashlib.sha256()
                if payload_src.suffix == ".zst":
                    if not 0 < src_size <= replay_limit(report, packed=True) or src_size != report["compressed_size"]:
                        raise ValueError("Stored replay input size changed")
                    size = decompress_zstd_capped(
                        payload_src,
                        raw_capture,
                        raw_limit,
                        expected_sha256=report.get("compressed_sha256") or "",
                        update_raw_digest=raw_digest.update,
                    )
                else:
                    if not 0 < src_size <= raw_limit:
                        raise ValueError("Raw replay too large")
                    shutil.copyfile(payload_src, raw_capture)
                    size = raw_capture.stat().st_size
                    with raw_capture.open("rb") as file:
                        raw_digest = hashlib.file_digest(file, "sha256")
                if not size or (report.get("uncompressed_size") and size != raw_limit):
                    raise ValueError("Replay size changed")
            except Exception as exc:
                err = f"zstd decompression failed: {exc}"
                db.finish_ticket_reverify(tid, verified_status="failed", verified_rev=verified_rev, verified_error=err)
                return {"ticket_id": tid, "verified_status": "failed", "verified_rev": verified_rev, "verified_error": err}

            frames_limit = capture_frame_count(raw_capture, report)
            receipt = report["diagnostics"].get("receipt") or {}
            if receipt.get("payload_sha256") and raw_digest.hexdigest() != receipt["payload_sha256"]:
                return reject("Decoded capture digest differs from the upload receipt")

            diff_limit = min(frames_limit, 1 + len(report["burst_relpaths"]))
            db.check_space((frames_limit + diff_limit * 2 + 2) * (8 << 20), db.max_bytes)

            out_png_tmp = td_path / "replay.png"
            cmd = [str(replay_bin.absolute()), str(raw_capture)]
            if is_mseq:
                cmd.append("--seq")
            cmd.extend(["--pass-dump", "--out", str(out_png_tmp)])

            env = build_gpu1_env(no_validation=no_validation, folder=td_path, cache_dir=shader_cache_dir)
            replay_timeout = max(300.0, 240.0 + frames_limit * 10.0) if is_mseq else 300.0
            with _pinned_replay(replay_bin, repo_root) as (fd, identity):
                verified_rev = "elf:" + identity["replay_build_id"][:60]
                proc = subprocess.run(
                    cmd,
                    executable=f"/proc/self/fd/{fd}",
                    pass_fds=(fd,),
                    env=env,
                    cwd=td_path,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    timeout=replay_timeout,
                    check=False,
                )
            db.check_space(0, db.max_bytes)

            parsed = parse_replay_output(proc.stdout or "")
            vuid_errors = int(parsed.get("vuid_errors", 0))
            nan_count = max(int(parsed.get("nan_total", 0)), int(parsed.get("nan_producers", 0)))
            inf_count = max(int(parsed.get("inf_total", 0)), int(parsed.get("inf_producers", 0)))
            flk = parsed.get("seq_flicker") or {}
            stdout_tail = (proc.stdout or "").strip()[-8000:]

            if proc.returncode != 0:
                err = f"mariachii-replay exit {proc.returncode}: {stdout_tail[-4000:]}"
                fail_metrics = {
                    **identity,
                    "mae": None,
                    "max_channel_diff": None,
                    "diff_pct": None,
                    "psnr_db": None,
                    "vuid_errors": vuid_errors,
                    "vuid_ids": list(parsed.get("vuid_ids") or []),
                    "nan_count": nan_count,
                    "inf_count": inf_count,
                    "tmae": flk.get("tMAE"),
                    "alt_px": flk.get("alt_px"),
                    "luma_range": flk.get("luma_range"),
                    "even_odd": flk.get("even_odd"),
                    "frame_count": 0,
                    "verified_rev": verified_rev,
                    "fixed_in_rev": ticket.get("fixed_in_rev") or "",
                    "before": old_metrics,
                    "frames": [],
                    "stdout_tail": stdout_tail,
                }
                db.finish_ticket_reverify(
                    tid,
                    verified_status="failed",
                    verified_rev=verified_rev,
                    verified_metrics=fail_metrics,
                    verified_error=err,
                )
                return {
                    "ticket_id": tid,
                    "verified_status": "failed",
                    "verified_rev": verified_rev,
                    "verified_metrics": fail_metrics,
                    "verified_error": err,
                }

            expected_frames = frames_limit
            replay_ids = _verified_frame_ids(proc.stdout or "", parsed, expected_frames, is_mseq)
            sources = verification_sources(report, replay_ids)
            replay_files = _stage_replay_outputs(out_png_tmp, staging_dir, expected_frames, is_mseq)
            produced_frames = len(replay_files)

            def _diff_frame(idx_f: int) -> dict[str, Any]:
                rf = sources[idx_f]
                fid = replay_ids[idx_f]
                new_png = replay_files[idx_f]
                dimensions, digest = verification_image(new_png)
                native_rel = rf.get("native")
                old_rep_rel = rf.get("replay")
                native_png = (db.data_dir / native_rel) if native_rel else None
                old_rep_png = (db.data_dir / old_rep_rel) if old_rep_rel else None

                ps5_vs_new: dict[str, Any] = {}
                old_vs_new: dict[str, Any] = {}
                native_digest = ""

                if native_png is not None:
                    _, native_digest = verification_image(native_png)
                    expected = receipt.get("sha256", {}).get(native_png.name)
                    if expected and native_digest != expected:
                        raise ValueError("Native image differs from the upload receipt")
                    diff_name = "diff.png" if (not is_mseq or idx_f == 0) else f"diff_f{idx_f:02d}.png"
                    diff_dst = staging_dir / diff_name
                    ps5_vs_new = compute_pixel_diff(native_png, new_png, diff_dst)
                    if is_mseq and idx_f == 0 and diff_dst.is_file():
                        shutil.copy2(diff_dst, staging_dir / "diff_f00.png")

                if old_rep_png is not None and old_rep_png.is_file():
                    ovn_name = "old_vs_new.png" if (not is_mseq or idx_f == 0) else f"old_vs_new_f{idx_f:02d}.png"
                    ovn_dst = staging_dir / ovn_name
                    old_vs_new = compute_pixel_diff(old_rep_png, new_png, ovn_dst)
                    if is_mseq and idx_f == 0 and ovn_dst.is_file():
                        shutil.copy2(ovn_dst, staging_dir / "old_vs_new_f00.png")

                if not ps5_vs_new and not old_vs_new:
                    with Image.open(new_png) as im:
                        im.load()

                return {
                    "index": idx_f,
                    "id": fid,
                    "dimensions": dimensions,
                    "replay_sha256": digest,
                    "native_sha256": native_digest,
                    "ps5_vs_new": ps5_vs_new,
                    "old_vs_new": old_vs_new,
                }

            if expected_frames > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, expected_frames)) as pool:
                    per_frame_metrics = list(pool.map(_diff_frame, range(expected_frames)))
            else:
                per_frame_metrics = [_diff_frame(i) for i in range(expected_frames)]

            primary_diff = per_frame_metrics[0]["ps5_vs_new"] if per_frame_metrics else {}
            primary_ovn = per_frame_metrics[0]["old_vs_new"] if per_frame_metrics else {}

            maes = [f["ps5_vs_new"]["mae"] for f in per_frame_metrics if f["ps5_vs_new"].get("mae") is not None]
            max_chs = [
                f["ps5_vs_new"]["max_channel_diff"]
                for f in per_frame_metrics
                if f["ps5_vs_new"].get("max_channel_diff") is not None
            ]
            diff_pcts = [
                f["ps5_vs_new"]["diff_pct"]
                for f in per_frame_metrics
                if f["ps5_vs_new"].get("diff_pct") is not None
            ]

            verified_metrics: dict[str, Any] = {
                **identity,
                "mae": primary_diff.get("mae") if primary_diff.get("mae") is not None else (max(maes) if maes else None),
                "max_mae": max(maes) if maes else None,
                "max_channel_diff": (
                    primary_diff.get("max_channel_diff")
                    if primary_diff.get("max_channel_diff") is not None
                    else (max(max_chs) if max_chs else None)
                ),
                "worst_max_channel_diff": max(max_chs) if max_chs else None,
                "diff_pct": (
                    primary_diff.get("diff_pct")
                    if primary_diff.get("diff_pct") is not None
                    else (max(diff_pcts) if diff_pcts else None)
                ),
                "psnr_db": primary_diff.get("psnr_db"),
                "vuid_errors": vuid_errors,
                "vuid_ids": list(parsed.get("vuid_ids") or []),
                "nan_count": nan_count,
                "inf_count": inf_count,
                "tmae": flk.get("tMAE"),
                "alt_px": flk.get("alt_px"),
                "luma_range": flk.get("luma_range"),
                "even_odd": flk.get("even_odd"),
                "frame_count": produced_frames,
                "expected_frames": expected_frames,
                "identity_verified": True,
                "capture_sha256": raw_digest.hexdigest(),
                "validation_enabled": not no_validation,
                "verified_rev": verified_rev,
                "fixed_in_rev": ticket.get("fixed_in_rev") or "",
                "verified_at": utc_now_iso(),
                "before": old_metrics,
                "old_vs_new": primary_ovn,
                "frames": per_frame_metrics,
                "parsed": parsed,
                "stdout_tail": stdout_tail,
            }

            failures: list[str] = []
            reported_size = [parsed.get("output_w"), parsed.get("output_h")]
            if any(frame["ps5_vs_new"].get("size_mismatch") or
                   frame["dimensions"] != per_frame_metrics[0]["dimensions"] or
                   frame["dimensions"] != reported_size for frame in per_frame_metrics):
                failures.append("Replay image dimensions do not match the source")
            if vuid_errors > 0:
                failures.append(f"VUID validation errors ({vuid_errors})")
            if nan_count > 0 or inf_count > 0:
                failures.append(f"Non-finite pixels (nan={nan_count}, inf={inf_count})")
            if parsed.get("coverage_missing_bytes"):
                failures.append(f"Missing memory coverage ({parsed['coverage_missing_bytes']} bytes)")
            if (parsed.get("mframe_flags") or 0) & MFRAME_SNAPSHOT_READ_FAILED:
                failures.append("Incomplete memory snapshot")

            final_status = "failed" if failures else "passed"
            verified_error = "; ".join(failures)
            verified_metrics["verified_status"] = final_status
            verified_metrics["verified_error"] = verified_error

            (staging_dir / "metrics.json").write_text(
                json.dumps(verified_metrics, indent=2) + "\n",
                encoding="utf-8",
            )

            scratch.cleanup()
            final_dir = _publish_verified_dir(db, tid, staging_dir)
            db.finish_ticket_reverify(
                tid,
                verified_status=final_status,
                verified_rev=verified_rev,
                verified_replay_dir=str(final_dir),
                verified_metrics=verified_metrics,
                verified_error=verified_error,
            )
            return {
                "ticket_id": tid,
                "verified_status": final_status,
                "verified_rev": verified_rev,
                "verified_replay_dir": str(final_dir),
                "verified_metrics": verified_metrics,
                "verified_error": verified_error,
            }
        except (ValueError, OSError) as exc:
            return reject(str(exc))
        finally:
            scratch.cleanup()
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)


def process_available_jobs(
    db: TesterHubDB,
    *,
    replay_bin: Path = DEFAULT_REPLAY_BIN,
    no_validation: bool = False,
    min_mem_mib: int = MIN_MEM_AVAILABLE_MIB,
    lock_path: Path = HEAVY_LOCK_PATH,
    max_jobs: int = 0,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    while max_jobs <= 0 or len(results) < max_jobs:
        claimed = db.claim_next_triage_job()
        if claimed is None:
            break
        job_kind, item = claimed
        try:
            if job_kind == "crash":
                res = triage_crash_job(db, item, min_mem_mib=min_mem_mib, lock_path=lock_path)
            else:
                res = triage_report_job(
                    db,
                    item,
                    replay_bin=replay_bin,
                    no_validation=no_validation,
                    min_mem_mib=min_mem_mib,
                    lock_path=lock_path,
                )
        except (subprocess.TimeoutExpired, OSError, sqlite3.Error, ValueError) as exc:
            error = "Worker timed out" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
            if job_kind == "crash":
                db.finish_crash_triage(crash_id=item["id"], triage_status="failed",
                                       triage_obj={}, triage_error=error)
            else:
                db.finish_report_triage(report_id=item["id"], triage_status="failed",
                                        triage_obj={}, triage_error=error)
            res = {"id": item["id"], "kind": job_kind, "status": "failed"}
        results.append(res)
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mariachii Tester Hub GPU-1 Auto-Triage Worker")
    ap.add_argument("--data-dir", default="", help="Tester Hub data directory (default: $TESTER_HUB_DATA_DIR)")
    ap.add_argument("--db", default="", help="Explicit SQLite path override")
    ap.add_argument("--replay-bin", default=str(os.environ.get("TESTER_HUB_REPLAY_BIN", DEFAULT_REPLAY_BIN)))
    ap.add_argument("--no-validation", action="store_true", help="Disable Khronos validation layer during replay")
    ap.add_argument("--min-mem-mib", type=int, default=MIN_MEM_AVAILABLE_MIB)
    ap.add_argument("--poll-interval", type=float, default=2.0)
    ap.add_argument("--once", action="store_true", help="Process all currently queued jobs and exit")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir or os.environ.get("TESTER_HUB_DATA_DIR") or "")
    require_data_mount(data_dir)
    db = TesterHubDB(data_dir=data_dir, db_path=Path(args.db) if args.db else None,
                     max_bytes=max(0, int(float(os.getenv("TESTER_HUB_MAX_GB", "50")) * (1 << 30))))
    requeued = db.requeue_orphaned_triage()
    if requeued:
        print(f"triage_worker: requeued {requeued} orphaned running job(s)", flush=True)

    replay_bin = Path(args.replay_bin)
    if args.once:
        done = process_available_jobs(
            db,
            replay_bin=replay_bin,
            no_validation=args.no_validation,
            min_mem_mib=args.min_mem_mib,
        )
        print(json.dumps({"processed": done}), flush=True)
        return 0

    print(f"triage_worker: watching {db.db_path} (replay={replay_bin})", flush=True)
    while True:
        try:
            done = process_available_jobs(
                db,
                replay_bin=replay_bin,
                no_validation=args.no_validation,
                min_mem_mib=args.min_mem_mib,
            )
            if done:
                print(f"triage_worker: processed {len(done)} job(s): {done}", flush=True)
        except KeyboardInterrupt:
            break
        except Exception as exc:
            print(f"triage_worker: error: {exc}", file=sys.stderr, flush=True)
        time.sleep(args.poll_interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
