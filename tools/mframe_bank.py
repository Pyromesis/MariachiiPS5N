#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Generic Golden `.mframe` Visual Regression Bank runner for PS5_Mariachii.

Manages a private bank of captured `.mframe` frames outside the git repository,
replays them locally via `build-host/mariachii-replay` with Khronos Validation
enabled by default, checks VUID errors, NaNs, main scene RT dimensions, and
pixel-level image regression thresholds (MAE, max channel delta, diff %, PSNR).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import fcntl
import fnmatch
from functools import wraps
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
from PIL import Image

if __package__:
    from . import ps5_lock
    from . import qa_provenance
else:
    import ps5_lock
    import qa_provenance

SCHEMA_VERSION = 1
DEFAULT_QA_DIR = str(Path.home() / ".local" / "share" / "mariachii-qa")
DEFAULT_BANK_DIR = os.path.join(os.environ.get("MARIACHII_QA_DIR", DEFAULT_QA_DIR), "mframe_bank")
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPLAY_BIN = REPO_ROOT / "build-host" / "mariachii-replay"
DEBUG_CLIENT_PY = REPO_ROOT / "tools" / "debug_client.py"

DEFAULT_THRESHOLDS: dict[str, Any] = {
    "max_mae": 0.25,
    "max_channel_diff": 2,
    "max_diff_pct": 0.05,
    "max_p99_diff": 2.0,
    "max_diff_gt20_pct": 0.05,
    "max_white_delta_pct": 2.0,
    "min_psnr_db": 50.0,
    "expect_nan": 0,
    "expect_vuid_errors": 0,
    "expect_min_rt_w": 0,
    "expect_min_rt_h": 0,
    "max_seq_luma_range": None,
    "max_seq_even_odd": None,
    "max_seq_alt_px": 0,
}

ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
LOADED_RE = re.compile(
    r"replay:\s+loaded\s+.+?\s+\|\s+f(\d+)\s+passes=(\d+)\s+draws=(\d+)"
    r"\s+comps=(\d+)\s+copies=(\d+)\s+gmmu=(\d+)\s+pages=(\d+)\s+ubo=(\d+)\s+KiB"
)
LOADED_SEQ_RE = re.compile(r"replay:\s+loaded_seq\s+.+?\s+\|\s+frames=(\d+)")
MSEQ_START_RE = re.compile(
    r"replay:\s+mseq start frame (\d+)/(\d+) f(\d+) passes=\d+ draws=\d+.*"
)
MSEQ_FRAME_RE = re.compile(
    r"replay:\s+mseq frame (\d+)/(\d+) f(\d+) passes=\d+ draws=\d+ gpu=\d+(?:\.\d+)? ms -> .+"
)
STAGE1_AVAIL_RE = re.compile(r"replay:\s+stage1=yes\b")
STAGE1_PARSED_RE = re.compile(
    r"replay:\s+from-stage1\s+parsed\s+passes=(\d+)\(rec=(\d+)\)\s+draws=(\d+)\(rec=(\d+)\)"
    r"\s+comps=(\d+)\(rec=(\d+)\)\s+copies=(\d+)\(rec=(\d+)\)"
)
MSEQ_FLICKER_RE = re.compile(
    r"replay:\s+mseq_flicker\s+frames=(\d+)\s+luma_range=([0-9.]+)\s+even_odd=([0-9.]+)"
    r"\s+tMAE=([0-9.]+)\s+alt_px=(\d+)"
)
REPEAT_LIVE_RE = re.compile(
    r"replay:\s+repeat_live\s+frame=(\d+)\s+mae=([0-9.]+)\s+max_ch=(\d+)"
    r"\s+diff_gt20_pct=([0-9.]+)\s+white_gt245_pct=([0-9.]+)"
)
TORTURE_RE = re.compile(
    r"replay:\s+torture_aliasing\s+.*?\bmae=([0-9.]+)\s+max_ch=(\d+)(?:\s+gt20=[0-9.]+%)?\s+(PASS|FAIL)"
)
VER_RE = re.compile(r"replay:\s+v(\d+)\s+flags=0x([0-9a-fA-F]+)")
RENDERED_RE = re.compile(
    r"replay:\s+rendered\s+->\s+.+?\s+\((\d+)x(\d+)\)\s+\|\s+total=([0-9.]+)\s+ms"
    r"\s+\(runs=(\d+),\s+gpu=([0-9.]+)\s+ms,\s+passes=(\d+),\s+draws=(\d+)\)"
)
COVERAGE_RE = re.compile(r"coverage:\s+.*?missing=(\d+)\s+bytes")
VUID_LINE_RE = re.compile(r"(Validation Error|VUID-[A-Za-z0-9_.:-]+)")
VUID_ID_RE = re.compile(r"VUID-[A-Za-z0-9_.:-]+")
GPU_SCAN_ENTRY_RE = re.compile(
    r"gpu_scan:\s+(PASS|CS)\[(\d+):(\d+)\].*?\s(\d+)x(\d+)x(\d+)\b.*?\bnan=(\d+)\s+inf=(\d+)"
)
GPU_SCAN_DEPTH_RE = re.compile(
    r"gpu_scan:\s+DEPTH_ONLY\s+PASS\[(\d+)\].*?\s(\d+)x(\d+)\b"
)
GPU_SCAN_SUMMARY_RE = re.compile(
    r"gpu_scan:\s+===\s+SUMMARY\s+nan_producers=(\d+)\s+inf_producers=(\d+)"
)
GPU_SCAN_NAN_RE = re.compile(r"\bnan=(\d+)")
GPU_SCAN_INF_RE = re.compile(r"\binf=(\d+)")


def default_bank_path() -> Path:
    return Path(os.environ.get("MARIACHII_QA_DIR", DEFAULT_QA_DIR)) / "mframe_bank"


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def validate_entry_id(entry_id: str) -> str:
    if not ENTRY_ID_RE.fullmatch(entry_id) or ".." in entry_id:
        raise ValueError(f"invalid entry id {entry_id!r} (expected [A-Za-z0-9][A-Za-z0-9._-]{{0,63}})")
    return entry_id


def parse_dims(value: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)[xX](\d+)", value.strip())
    if not m:
        raise ValueError(f"invalid resolution {value!r} (expected WxH)")
    return int(m.group(1)), int(m.group(2))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_bank_dirs(bank: Path) -> None:
    for sub in (bank, bank / "frames", bank / "golden", bank / "reports", bank / "reports" / "diffs"):
        sub.mkdir(mode=0o700, parents=True, exist_ok=True)


def manifest_path(bank: Path) -> Path:
    return bank / "manifest.json"


def init_bank(bank: Path) -> None:
    ensure_bank_dirs(bank)
    mp = manifest_path(bank)
    if not mp.exists():
        atomic_write_json(mp, {"version": SCHEMA_VERSION, "entries": {}})


def load_manifest(bank: Path) -> dict[str, Any]:
    mp = manifest_path(bank)
    if not mp.exists():
        raise FileNotFoundError(f"bank manifest not found at {mp} (run `init` first)")
    data = load_json(mp)
    if data.get("version") != SCHEMA_VERSION or not isinstance(data.get("entries"), dict):
        raise ValueError(f"unsupported manifest format in {mp}")
    return data


def save_manifest(bank: Path, manifest: dict[str, Any]) -> None:
    atomic_write_json(manifest_path(bank), manifest)


def build_replay_env(no_validation: bool = False) -> dict[str, str]:
    env = os.environ.copy()
    env["VK_LOADER_LAYERS_DISABLE"] = "VK_LAYER_DUAL3080_offload"
    env["MESA_VK_DEVICE_SELECT"] = "pci:0000:2e:00.0"
    env.setdefault("MARIACHII_SSBO_POOL_MIB", "768")
    if no_validation:
        env.pop("VK_INSTANCE_LAYERS", None)
    else:
        env["VK_INSTANCE_LAYERS"] = "VK_LAYER_KHRONOS_validation"
    return env


def is_mseq_file(path: Path) -> bool:
    if path.suffix.lower() == ".mseq":
        return True
    try:
        with path.open("rb") as f:
            return f.read(8) == b"MSEQ01\x00\x00"
    except OSError:
        return False


def seq_frame_png_path(base_png: Path, frame_idx: int) -> Path:
    return base_png.with_name(f"{base_png.stem}_f{frame_idx:02d}{base_png.suffix}")


def parse_replay_output(output: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "frame_num": None,
        "mframe_version": None,
        "mframe_flags": None,
        "has_stage1": False,
        "stage1_parsed": None,
        "is_mseq": False,
        "seq_frames": 0,
        "seq_started": [],
        "seq_pair_error": False,
        "seq_rendered": [],
        "seq_comparisons": [],
        "seq_markers": [],
        "seq_flicker": None,
        "repeat_live_max_mae": None,
        "torture_aliasing": None,
        "passes": 0,
        "draws": 0,
        "computes": 0,
        "copies": 0,
        "gmmu_maps": 0,
        "pages": 0,
        "ubo_kib": 0,
        "output_w": 0,
        "output_h": 0,
        "total_ms": 0.0,
        "gpu_busy_ms": 0.0,
        "runs": 0,
        "coverage_missing_bytes": None,
        "vuid_errors": 0,
        "vuid_ids": [],
        "vuid_samples": [],
        "nan_total": 0,
        "nan_producers": 0,
        "nan_lines": 0,
        "inf_total": 0,
        "inf_producers": 0,
        "main_rt_w": 0,
        "main_rt_h": 0,
        "depth_rt_w": 0,
        "depth_rt_h": 0,
    }
    seen_vuids: set[str] = set()
    best_color_area = -1
    best_depth_area = -1

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if VUID_LINE_RE.search(line):
            info["vuid_errors"] += 1
            for vid in VUID_ID_RE.findall(line):
                if vid not in seen_vuids:
                    seen_vuids.add(vid)
                    info["vuid_ids"].append(vid)
            if len(info["vuid_samples"]) < 8:
                info["vuid_samples"].append(line[:240])

        m_load = LOADED_RE.search(line)
        if m_load:
            info["seq_markers"].append(("loaded_frame", len(info["seq_rendered"]), len(info["seq_comparisons"])))
            info["frame_num"] = int(m_load.group(1))
            info["passes"] = int(m_load.group(2))
            info["draws"] = int(m_load.group(3))
            info["computes"] = int(m_load.group(4))
            info["copies"] = int(m_load.group(5))
            info["gmmu_maps"] = int(m_load.group(6))
            info["pages"] = int(m_load.group(7))
            info["ubo_kib"] = int(m_load.group(8))
            continue

        m_seq = LOADED_SEQ_RE.search(line)
        if m_seq:
            info["is_mseq"] = True
            info["seq_frames"] = int(m_seq.group(1))
            info["seq_markers"].append(("loaded", len(info["seq_rendered"]), len(info["seq_comparisons"])))
            continue

        m_start = MSEQ_START_RE.fullmatch(line)
        if m_start:
            if len(info["seq_started"]) != len(info["seq_rendered"]) or not info["seq_frames"]:
                info["seq_pair_error"] = True
            info["seq_started"].append(tuple(map(int, m_start.groups())))
            continue

        m_frame = MSEQ_FRAME_RE.fullmatch(line)
        if m_frame:
            if len(info["seq_started"]) != len(info["seq_rendered"]) + 1:
                info["seq_pair_error"] = True
            info["seq_rendered"].append(tuple(map(int, m_frame.groups())))
            continue
        if line.startswith(("replay: mseq frame ", "replay: mseq start frame ")):
            info["seq_pair_error"] = True

        if STAGE1_AVAIL_RE.search(line):
            info["has_stage1"] = True
            continue

        m_s1 = STAGE1_PARSED_RE.search(line)
        if m_s1:
            info["has_stage1"] = True
            info["stage1_parsed"] = {
                "passes": int(m_s1.group(1)),
                "rec_passes": int(m_s1.group(2)),
                "draws": int(m_s1.group(3)),
                "rec_draws": int(m_s1.group(4)),
                "computes": int(m_s1.group(5)),
                "rec_computes": int(m_s1.group(6)),
                "copies": int(m_s1.group(7)),
                "rec_copies": int(m_s1.group(8)),
            }
            continue

        m_flk = MSEQ_FLICKER_RE.search(line)
        if m_flk:
            info["seq_markers"].append(("flicker", len(info["seq_rendered"]), len(info["seq_comparisons"])))
            info["seq_flicker"] = {
                "frames": int(m_flk.group(1)),
                "luma_range": float(m_flk.group(2)),
                "even_odd": float(m_flk.group(3)),
                "tMAE": float(m_flk.group(4)),
                "alt_px": int(m_flk.group(5)),
            }
            continue

        m_rl = REPEAT_LIVE_RE.search(line)
        if m_rl:
            step = int(m_rl.group(1))
            # The renderer compares a live frame after starting it and before
            # reporting completion. Ordered indices alone don't bind the two.
            if info["is_mseq"] and (len(info["seq_started"]) != step + 1
                                    or len(info["seq_rendered"]) != step):
                info["seq_pair_error"] = True
            mae_v = float(m_rl.group(2))
            info["seq_comparisons"].append((step, mae_v, int(m_rl.group(3)),
                                            float(m_rl.group(4)), float(m_rl.group(5))))
            prev = info["repeat_live_max_mae"]
            info["repeat_live_max_mae"] = mae_v if prev is None else max(prev, mae_v)
            continue

        m_ta = TORTURE_RE.search(line)
        if m_ta:
            info["torture_aliasing"] = {
                "mae": float(m_ta.group(1)),
                "max_ch": int(m_ta.group(2)),
                "passed": m_ta.group(3) == "PASS",
            }
            continue

        m_ver = VER_RE.search(line)
        if m_ver:
            info["mframe_version"] = int(m_ver.group(1))
            info["mframe_flags"] = int(m_ver.group(2), 16)
            continue

        m_ren = RENDERED_RE.search(line)
        if m_ren:
            info["seq_markers"].append(("rendered", len(info["seq_rendered"]), len(info["seq_comparisons"])))
            info["output_w"] = int(m_ren.group(1))
            info["output_h"] = int(m_ren.group(2))
            info["total_ms"] = float(m_ren.group(3))
            info["runs"] = int(m_ren.group(4))
            info["gpu_busy_ms"] = float(m_ren.group(5))
            info["passes"] = int(m_ren.group(6))
            info["draws"] = int(m_ren.group(7))
            continue

        m_cov = COVERAGE_RE.search(line)
        if m_cov:
            info["coverage_missing_bytes"] = int(m_cov.group(1))
            continue

        if "gpu_scan:" in line:
            m_sum = GPU_SCAN_SUMMARY_RE.search(line)
            if m_sum:
                info["nan_producers"] = max(info["nan_producers"], int(m_sum.group(1)))
                info["inf_producers"] = max(info["inf_producers"], int(m_sum.group(2)))
                continue

            m_ent = GPU_SCAN_ENTRY_RE.search(line)
            if m_ent:
                kind = m_ent.group(1)
                w, h = int(m_ent.group(4)), int(m_ent.group(5))
                nan_c, inf_c = int(m_ent.group(7)), int(m_ent.group(8))
                if nan_c > 0:
                    info["nan_total"] += nan_c
                    info["nan_lines"] += 1
                if inf_c > 0:
                    info["inf_total"] += inf_c
                if kind == "PASS":
                    area = w * h
                    if area > best_color_area:
                        best_color_area = area
                        info["main_rt_w"] = w
                        info["main_rt_h"] = h
                continue

            m_dep = GPU_SCAN_DEPTH_RE.search(line)
            if m_dep:
                w, h = int(m_dep.group(2)), int(m_dep.group(3))
                area = w * h
                if area > best_depth_area:
                    best_depth_area = area
                    info["depth_rt_w"] = w
                    info["depth_rt_h"] = h
                continue

            m_nan = GPU_SCAN_NAN_RE.search(line)
            if m_nan:
                nan_c = int(m_nan.group(1))
                if nan_c > 0:
                    info["nan_total"] += nan_c
                    info["nan_lines"] += 1
            m_inf = GPU_SCAN_INF_RE.search(line)
            if m_inf:
                inf_c = int(m_inf.group(1))
                if inf_c > 0:
                    info["inf_total"] += inf_c

    if info["main_rt_w"] == 0 and info["depth_rt_w"] > 0:
        info["main_rt_w"] = info["depth_rt_w"]
        info["main_rt_h"] = info["depth_rt_h"]
    return info


def run_replay_cmd(
    replay_bin: Path,
    args: list[str],
    no_validation: bool = False,
    timeout: float = 300.0,
) -> tuple[int, str, dict[str, Any]]:
    cmd = [str(replay_bin), *args]
    proc = subprocess.run(
        cmd,
        env=build_replay_env(no_validation=no_validation),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=timeout,
        check=False,
    )
    parsed = parse_replay_output(proc.stdout)
    return proc.returncode, proc.stdout, parsed


def merge_parsed(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    if extra.get("coverage_missing_bytes") is not None:
        out["coverage_missing_bytes"] = extra["coverage_missing_bytes"]
    for key in ("frame_num", "mframe_version", "mframe_flags"):
        if out.get(key) is None and extra.get(key) is not None:
            out[key] = extra[key]
    for key in ("gmmu_maps", "pages", "ubo_kib", "computes", "copies"):
        if not out.get(key) and extra.get(key):
            out[key] = extra[key]
    if extra.get("has_stage1"):
        out["has_stage1"] = True
    if extra.get("is_mseq"):
        out["is_mseq"] = True
        out["seq_frames"] = max(int(out.get("seq_frames", 0)), int(extra.get("seq_frames", 0)))
    out["vuid_errors"] += extra["vuid_errors"]
    merged_vuids = list(dict.fromkeys([*out["vuid_ids"], *extra["vuid_ids"]]))
    out["vuid_ids"] = merged_vuids
    out["vuid_samples"] = [*out["vuid_samples"], *extra["vuid_samples"]][:8]
    return out


def execute_add_or_refresh_replay(
    replay_bin: Path,
    mframe_file: Path,
    out_png: Path,
    repeat: int,
    no_validation: bool,
    allow_incomplete: bool,
    sw: bool,
    is_mseq: bool = False,
) -> tuple[int, str, dict[str, Any]]:
    if is_mseq:
        ren_args = [
            str(mframe_file),
            "--seq",
            "--expect-nonblack",
            "--pass-dump",
            "--out",
            str(out_png),
        ]
        if sw:
            ren_args.append("--sw")
        return run_replay_cmd(replay_bin, ren_args, no_validation=no_validation)

    # Note: host/mariachii_replay.cpp forbids combining --coverage with --expect-nonblack / --expect-stable,
    # so run the fast coverage check separately before rendering.
    cov_args = [str(mframe_file), "--coverage"]
    if not allow_incomplete:
        cov_args.append("--expect-complete")
    cov_rc, cov_out, cov_parsed = run_replay_cmd(replay_bin, cov_args, no_validation=no_validation)
    if cov_rc != 0:
        return cov_rc, cov_out, cov_parsed

    ren_args = [
        str(mframe_file),
        "--expect-nonblack",
        "--pass-dump",
        "--repeat",
        str(repeat),
        "--out",
        str(out_png),
    ]
    if not allow_incomplete:
        ren_args.append("--expect-complete")
    if repeat >= 2:
        ren_args.append("--expect-stable")
    if sw:
        ren_args.append("--sw")
    ren_rc, ren_out, ren_parsed = run_replay_cmd(replay_bin, ren_args, no_validation=no_validation)
    return ren_rc, cov_out + ren_out, merge_parsed(ren_parsed, cov_parsed)


def save_diff_heatmap(abs_diff: np.ndarray, diff_path: Path) -> None:
    diff_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    px = np.clip(abs_diff.max(axis=2).astype(np.int32) * 4, 0, 255)
    r = np.where(px > 0, np.clip(px * 2, 0, 255), 0).astype(np.uint8)
    g = np.clip((px - 85) * 2, 0, 255).astype(np.uint8)
    b = np.clip((px - 170) * 3, 0, 255).astype(np.uint8)
    heat = np.stack((r, g, b), axis=2)
    Image.fromarray(heat, mode="RGB").save(diff_path)


def compare_images(
    golden_path: Path,
    actual_path: Path,
    thresholds: dict[str, Any],
    diff_path: Path,
) -> tuple[bool, dict[str, Any], list[str]]:
    reasons: list[str] = []
    with Image.open(golden_path) as gim:
        g_arr = np.asarray(gim.convert("RGB"), dtype=np.int16)
    with Image.open(actual_path) as aim:
        a_arr = np.asarray(aim.convert("RGB"), dtype=np.int16)

    if g_arr.shape != a_arr.shape:
        reasons.append(f"size_mismatch({a_arr.shape[1]}x{a_arr.shape[0]}!={g_arr.shape[1]}x{g_arr.shape[0]})")
        return False, {
            "mae": None,
            "rmse": None,
            "psnr_db": None,
            "max_channel_diff": None,
            "diff_pct": None,
            "p99_diff": None,
            "diff_gt20_pct": None,
            "white_gt245_pct": None,
            "golden_white_gt245_pct": None,
            "white_delta_pct": None,
            "golden_size": [int(g_arr.shape[1]), int(g_arr.shape[0])],
            "actual_size": [int(a_arr.shape[1]), int(a_arr.shape[0])],
            "worst_pixel": None,
            "worst_bbox": None,
            "worst_quadrant": None,
        }, reasons

    abs_diff = np.abs(a_arr - g_arr)
    px_max = abs_diff.max(axis=2)
    mae = float(abs_diff.mean())
    mse = float(np.square(abs_diff.astype(np.float64)).mean())
    rmse = math.sqrt(mse)
    psnr_db: float | None = None if mse == 0.0 else float(20.0 * math.log10(255.0 / rmse))
    max_ch = int(abs_diff.max())
    thr_ch = int(thresholds["max_channel_diff"])
    diff_pct = float((px_max > thr_ch).mean() * 100.0)
    p99_diff = float(np.percentile(px_max, 99))
    diff_gt20_pct = float((px_max > 20).mean() * 100.0)
    white_gt245_pct = float((a_arr.min(axis=2) > 245).mean() * 100.0)
    golden_white_gt245_pct = float((g_arr.min(axis=2) > 245).mean() * 100.0)
    white_delta_pct = abs(white_gt245_pct - golden_white_gt245_pct)

    max_p99 = thresholds.get("max_p99_diff", DEFAULT_THRESHOLDS["max_p99_diff"])
    max_gt20 = thresholds.get("max_diff_gt20_pct", DEFAULT_THRESHOLDS["max_diff_gt20_pct"])
    max_wdelta = thresholds.get("max_white_delta_pct", DEFAULT_THRESHOLDS["max_white_delta_pct"])

    if mae > float(thresholds["max_mae"]):
        reasons.append(f"mae({mae:.4f}>{thresholds['max_mae']})")
    if max_ch > thr_ch:
        reasons.append(f"max_ch({max_ch}>{thr_ch})")
    if diff_pct > float(thresholds["max_diff_pct"]):
        reasons.append(f"diff_pct({diff_pct:.4f}%>{thresholds['max_diff_pct']}%)")
    if max_p99 is not None and p99_diff > float(max_p99):
        reasons.append(f"p99({p99_diff:.2f}>{max_p99})")
    if max_gt20 is not None and diff_gt20_pct > float(max_gt20):
        reasons.append(f"gt20({diff_gt20_pct:.4f}%>{max_gt20}%)")
    if max_wdelta is not None and white_delta_pct > float(max_wdelta):
        reasons.append(f"white_delta({white_delta_pct:.3f}%>{max_wdelta}%)")
    if psnr_db is not None and psnr_db < float(thresholds["min_psnr_db"]):
        reasons.append(f"psnr({psnr_db:.2f}<{thresholds['min_psnr_db']})")

    visual_ok = len(reasons) == 0
    worst_pixel: list[int] | None = None
    worst_bbox: list[int] | None = None
    worst_quadrant: str | None = None
    if not visual_ok:
        wy, wx = np.unravel_index(int(np.argmax(px_max)), px_max.shape)
        worst_pixel = [int(wx), int(wy)]
        ys, xs = np.nonzero(px_max > thr_ch)
        if len(xs) == 0:
            ys, xs = np.nonzero(px_max > 0)
        if len(xs) > 0:
            worst_bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        else:
            worst_bbox = [int(wx), int(wy), int(wx), int(wy)]
        img_h, img_w = px_max.shape
        worst_quadrant = ("T" if wy < img_h // 2 else "B") + ("L" if wx < img_w // 2 else "R")

    metrics: dict[str, Any] = {
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "psnr_db": None if psnr_db is None else round(psnr_db, 4),
        "max_channel_diff": max_ch,
        "diff_pct": round(diff_pct, 6),
        "p99_diff": round(p99_diff, 4),
        "diff_gt20_pct": round(diff_gt20_pct, 6),
        "white_gt245_pct": round(white_gt245_pct, 4),
        "golden_white_gt245_pct": round(golden_white_gt245_pct, 4),
        "white_delta_pct": round(white_delta_pct, 4),
        "golden_size": [int(g_arr.shape[1]), int(g_arr.shape[0])],
        "actual_size": [int(a_arr.shape[1]), int(a_arr.shape[0])],
        "worst_pixel": worst_pixel,
        "worst_bbox": worst_bbox,
        "worst_quadrant": worst_quadrant,
    }
    if not visual_ok:
        save_diff_heatmap(abs_diff, diff_path)
        metrics["diff_png"] = str(diff_path)
    elif diff_path.exists():
        diff_path.unlink(missing_ok=True)
    return visual_ok, metrics, reasons


TRIAGE_CATEGORY_ORDER = (
    "vuid",
    "nan",
    "rt_shrink",
    "flicker",
    "aliasing",
    "size_mismatch",
    "pixel_mismatch",
    "replay_error",
)


def classify_triage_category(result: dict[str, Any]) -> str | None:
    reasons = result.get("reasons") or []
    if not reasons:
        return None
    if any(r.startswith("vuid(") or ":vuid(" in r for r in reasons):
        return "vuid"
    if any(r.startswith("nan(") or ":nan(" in r for r in reasons):
        return "nan"
    if any(r.startswith("rt_shrink(") or ":rt_shrink(" in r for r in reasons):
        return "rt_shrink"
    if any(r.startswith(("seq_luma(", "seq_even_odd(", "seq_alt_px(")) for r in reasons):
        return "flicker"
    if any(r.startswith("torture_aliasing(") for r in reasons):
        return "aliasing"
    if any("size_mismatch(" in r for r in reasons):
        return "size_mismatch"
    if any(
        any(tok in r for tok in ("mae(", "max_ch(", "diff_pct(", "p99(", "gt20(", "white_delta(", "psnr("))
        for r in reasons
    ):
        return "pixel_mismatch"
    return "replay_error"


def check_runtime_invariants(
    parsed: dict[str, Any],
    thresholds: dict[str, Any],
    min_rt_override: tuple[int, int] = (0, 0),
) -> list[str]:
    reasons: list[str] = []
    if (parsed.get("mframe_flags") or 0) & 8:  # kMframeSnapshotReadFailed
        reasons.append("snapshot_read_failed")
    if parsed["vuid_errors"] > int(thresholds["expect_vuid_errors"]):
        reasons.append(f"vuid({parsed['vuid_errors']}>{thresholds['expect_vuid_errors']})")
    nan_count = max(int(parsed["nan_total"]), int(parsed["nan_producers"]))
    if nan_count > int(thresholds["expect_nan"]):
        reasons.append(f"nan(total={parsed['nan_total']},prod={parsed['nan_producers']})")
    req_w = max(int(thresholds["expect_min_rt_w"]), min_rt_override[0])
    req_h = max(int(thresholds["expect_min_rt_h"]), min_rt_override[1])
    if (req_w > 0 or req_h > 0) and (parsed["main_rt_w"] < req_w or parsed["main_rt_h"] < req_h):
        reasons.append(f"rt_shrink({parsed['main_rt_w']}x{parsed['main_rt_h']}<{req_w}x{req_h})")
    flk = parsed.get("seq_flicker")
    if flk:
        max_lr = thresholds.get("max_seq_luma_range")
        max_eo = thresholds.get("max_seq_even_odd")
        max_alt = thresholds.get("max_seq_alt_px", DEFAULT_THRESHOLDS["max_seq_alt_px"])
        if max_lr is not None and flk["luma_range"] > float(max_lr):
            reasons.append(f"seq_luma({flk['luma_range']:.3f}>{max_lr})")
        if max_eo is not None and flk["even_odd"] > float(max_eo):
            reasons.append(f"seq_even_odd({flk['even_odd']:.3f}>{max_eo})")
        if max_alt is not None and flk["alt_px"] > int(max_alt):
            reasons.append(f"seq_alt_px({flk['alt_px']}>{max_alt})")
    ta = parsed.get("torture_aliasing")
    if ta is not None and not ta["passed"]:
        reasons.append(f"torture_aliasing(mae={ta['mae']:.4f},max_ch={ta['max_ch']})")
    return reasons


def build_meta_dict(
    entry_id: str,
    parsed: dict[str, Any],
    sha256: str,
    repeat: int,
    allow_incomplete: bool,
    no_validation: bool,
    action: str,
    reason: str,
    prev_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now = utc_now_iso()
    history = list(prev_meta.get("history", [])) if prev_meta else []
    history.append({"timestamp": now, "action": action, "reason": reason, "sha256": sha256})
    return {
        "id": entry_id,
        "created_at": prev_meta.get("created_at", now) if prev_meta else now,
        "updated_at": now,
        "sha256": sha256,
        "frame_num": parsed["frame_num"],
        "mframe_version": parsed["mframe_version"],
        "mframe_flags": parsed["mframe_flags"],
        "has_stage1": bool(parsed.get("has_stage1", False)),
        "is_mseq": bool(parsed.get("is_mseq", False)),
        "seq_frames": int(parsed.get("seq_frames", 0)),
        "seq_flicker": parsed.get("seq_flicker"),
        "passes": parsed["passes"],
        "draws": parsed["draws"],
        "computes": parsed["computes"],
        "copies": parsed["copies"],
        "gmmu_maps": parsed["gmmu_maps"],
        "pages": parsed["pages"],
        "ubo_kib": parsed["ubo_kib"],
        "main_rt_w": parsed["main_rt_w"],
        "main_rt_h": parsed["main_rt_h"],
        "output_w": parsed["output_w"],
        "output_h": parsed["output_h"],
        "gpu_busy_ms": parsed["gpu_busy_ms"],
        "total_ms": parsed["total_ms"],
        "nan_total": parsed["nan_total"],
        "nan_producers": parsed["nan_producers"],
        "inf_total": parsed["inf_total"],
        "inf_producers": parsed["inf_producers"],
        "vuid_errors": parsed["vuid_errors"],
        "vuid_ids": parsed["vuid_ids"],
        "coverage_missing_bytes": parsed["coverage_missing_bytes"],
        "repeat": repeat,
        "repeat_stable": repeat >= 2,
        "allow_incomplete": allow_incomplete,
        "validation_enabled": not no_validation,
        "history": history,
    }


def copy_or_link_mframe(src: Path, dst: Path, use_symlink: bool) -> None:
    if not src.exists():
        raise FileNotFoundError(f"source mframe not found: {src}")
    dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if use_symlink:
        tmp = dst.with_name(f".{dst.name}.link.tmp")
        tmp.unlink(missing_ok=True)
        os.symlink(src.resolve(), tmp)
        os.replace(tmp, dst)
    else:
        fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
        os.close(fd)
        try:
            shutil.copyfile(src, tmp_name)
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, dst)
        finally:
            Path(tmp_name).unlink(missing_ok=True)


def _serialize_writer(fn):
    """Hold the same directory lock as the hub from manifest read through publish."""
    @wraps(fn)
    def locked(bank, *args, **kwargs):
        # CLI handlers receive a Namespace. Both capture paths call add_entry
        # with the bank path, after releasing their console reservation.
        path = Path(bank.bank) if isinstance(bank, argparse.Namespace) else Path(bank)
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            return fn(bank, *args, **kwargs)
        finally:
            os.close(fd)

    return locked


@_serialize_writer
def add_entry(
    bank: Path,
    entry_id: str,
    src_mframe: Path,
    tags: list[str],
    use_symlink: bool,
    min_rt: tuple[int, int],
    max_mae: float,
    max_ch_diff: int,
    max_diff_pct: float,
    min_psnr_db: float,
    repeat: int,
    no_validation: bool,
    allow_incomplete: bool,
    sw: bool,
    replay_bin: Path,
    max_seq_alt_px: int = DEFAULT_THRESHOLDS["max_seq_alt_px"],
) -> int:
    validate_entry_id(entry_id)
    if repeat < 1:
        print("ERROR: --repeat must be >= 1", file=sys.stderr)
        return 2
    if not replay_bin.exists():
        print(f"ERROR: replay binary not found: {replay_bin}", file=sys.stderr)
        return 1

    ensure_bank_dirs(bank)
    if not manifest_path(bank).exists():
        init_bank(bank)
    manifest = load_manifest(bank)
    if entry_id in manifest["entries"]:
        print(f"ERROR: entry {entry_id!r} already exists (use `update-golden` to refresh)", file=sys.stderr)
        return 1

    is_mseq = is_mseq_file(src_mframe)
    ext = ".mseq" if is_mseq else ".mframe"
    rel_mframe = f"frames/{entry_id}{ext}"
    rel_golden = f"golden/{entry_id}.png"
    rel_meta = f"golden/{entry_id}.meta.json"
    dst_mframe = bank / rel_mframe
    dst_golden = bank / rel_golden
    dst_meta = bank / rel_meta

    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds["max_mae"] = float(max_mae)
    thresholds["max_channel_diff"] = int(max_ch_diff)
    thresholds["max_diff_pct"] = float(max_diff_pct)
    thresholds["min_psnr_db"] = float(min_psnr_db)
    thresholds["expect_min_rt_w"] = int(min_rt[0])
    thresholds["expect_min_rt_h"] = int(min_rt[1])
    thresholds["max_seq_alt_px"] = int(max_seq_alt_px)

    seq_goldens: list[str] = []
    # An entry key is not a unique pathname. For example a single capture
    # called clip_f01 would otherwise overwrite the second image of clip.
    reserved = {name for entry in manifest["entries"].values()
                for name in (entry.get("mframe"), entry.get("golden_png"),
                             entry.get("meta"), *entry.get("seq_goldens", []))}

    def check_names(names):
        for name in names:
            if name in reserved or os.path.lexists(bank / name):
                raise ValueError(f"golden destination already exists: {name}")

    check_names([f"frames/{entry_id}.mframe", f"frames/{entry_id}.mseq", rel_golden, rel_meta])
    with tempfile.TemporaryDirectory(dir=dst_mframe.parent, prefix=f".{entry_id}_") as frame_dir, \
            tempfile.TemporaryDirectory(dir=dst_golden.parent, prefix=f".{entry_id}_") as tmp_dir:
        staged_frame = Path(frame_dir) / dst_mframe.name
        copy_or_link_mframe(src_mframe, staged_frame, use_symlink=use_symlink)
        digest = sha256_file(staged_frame)
        tmp_png = Path(tmp_dir) / dst_golden.name
        rc, out, parsed = execute_add_or_refresh_replay(
            replay_bin=replay_bin,
            mframe_file=staged_frame,
            out_png=tmp_png,
            repeat=repeat,
            no_validation=no_validation,
            allow_incomplete=allow_incomplete,
            sw=sw,
            is_mseq=is_mseq,
        )
        reasons = []
        if rc != 0:
            reasons.append(f"replay_exit({rc})")
        if not tmp_png.exists() or tmp_png.stat().st_size == 0:
            reasons.append("missing_golden_png")
        reasons.extend(check_runtime_invariants(parsed, thresholds))
        if is_mseq and not reasons:
            count = parsed["seq_frames"]
            check_sequence_coverage({"reasons": reasons}, parsed, count, 1)
            for fi in range(count):
                path = seq_frame_png_path(tmp_png, fi)
                if not path.is_file() or not path.stat().st_size:
                    reasons.append(f"missing_sequence_image({fi})")
                    break
                seq_goldens.append(f"golden/{path.name}")
            check_names(seq_goldens)
        if reasons:
            print(f"ADD FAIL {entry_id}: {', '.join(reasons)}", file=sys.stderr)
            if parsed["vuid_samples"]:
                for line in parsed["vuid_samples"]:
                    print(f"  {line}", file=sys.stderr)
            elif out.strip():
                tail = "\n".join(out.strip().splitlines()[-15:])
                print(tail, file=sys.stderr)
            return 1

        meta = build_meta_dict(
            entry_id=entry_id,
            parsed=parsed,
            sha256=digest,
            repeat=repeat,
            allow_incomplete=allow_incomplete,
            no_validation=no_validation,
            action="add",
            reason="initial golden capture",
        )
        atomic_write_json(Path(tmp_dir) / dst_meta.name, meta)

        entry_obj: dict[str, Any] = {
            "id": entry_id,
            "mframe": rel_mframe,
            "golden_png": rel_golden,
            "meta": rel_meta,
            "tags": sorted(set(tags)),
            "thresholds": thresholds,
            "repeat_stable": repeat >= 2,
            "sha256": digest,
        }
        if is_mseq:
            entry_obj["is_mseq"] = True
            entry_obj["seq_goldens"] = seq_goldens
        manifest["entries"][entry_id] = entry_obj
        # Publish with no-replace links. On failure only remove links that
        # still refer to our staged inodes, including symlink-mode captures.
        published = []
        try:
            for name in (rel_mframe, rel_golden, *seq_goldens, rel_meta):
                dst = bank / name
                staged = staged_frame if name == rel_mframe else Path(tmp_dir) / dst.name
                os.link(staged, dst, follow_symlinks=False)
                published.append((staged, dst))
            save_manifest(bank, manifest)
        except BaseException:
            for staged, dst in reversed(published):
                try:
                    if os.path.samestat(staged.lstat(), dst.lstat()):
                        dst.unlink()
                except FileNotFoundError:
                    pass
            raise
    print(
        f"ADDED {entry_id}: rt={parsed['main_rt_w']}x{parsed['main_rt_h']} "
        f"passes={parsed['passes']} draws={parsed['draws']} comps={parsed['computes']} "
        f"tags={manifest['entries'][entry_id]['tags']} sha256={digest[:12]}"
    )
    return 0


@_serialize_writer
def cmd_init(args: argparse.Namespace) -> int:
    bank = Path(args.bank)
    init_bank(bank)
    print(f"Initialized mframe bank at {bank}")
    return 0


def _harvest_entry_into_corpus(bank: Path, entry_id: str) -> None:
    manifest = load_manifest(bank)
    entry = manifest["entries"].get(entry_id)
    if not entry:
        return
    mframe_path = bank / entry["mframe"]
    corpus_py = Path(__file__).resolve().parent / "shader_corpus.py"
    if not (corpus_py.is_file() and mframe_path.is_file()):
        return
    proc = subprocess.run(
        [sys.executable, "-B", str(corpus_py), "harvest-mframe", str(mframe_path), "--origin", f"bank:{entry_id}"],
        check=False,
    )
    if proc.returncode != 0:
        print(f"WARNING: lockstep shader_corpus harvest returned {proc.returncode} for {entry_id}", file=sys.stderr)


@_serialize_writer
def cmd_tag(args: argparse.Namespace) -> int:
    bank = Path(args.bank)
    try:
        manifest = load_manifest(bank)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    entry = manifest["entries"].get(args.id)
    if not entry:
        print(f"ERROR: entry {args.id!r} not found", file=sys.stderr)
        return 1
    tags = set(entry.get("tags", []))
    for t in args.add or []:
        if t.strip():
            tags.add(t.strip())
    for t in args.remove or []:
        tags.discard(t.strip())
    entry["tags"] = sorted(tags)
    save_manifest(bank, manifest)
    print(f"TAGGED {args.id}: tags={entry['tags']}")
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    try:
        min_rt = parse_dims(args.min_rt) if args.min_rt else (0, 0)
        rc = add_entry(
            bank=Path(args.bank),
            entry_id=args.id,
            src_mframe=Path(args.src),
            tags=args.tag or [],
            use_symlink=bool(args.symlink),
            min_rt=min_rt,
            max_mae=args.max_mae,
            max_ch_diff=args.max_ch_diff,
            max_diff_pct=args.max_diff_pct,
            min_psnr_db=args.min_psnr_db,
            repeat=args.repeat,
            no_validation=args.no_validation,
            allow_incomplete=args.allow_incomplete,
            sw=args.sw,
            replay_bin=Path(args.replay_bin),
            max_seq_alt_px=args.max_seq_alt_px,
        )
        if rc == 0 and getattr(args, "harvest_corpus", False):
            _harvest_entry_into_corpus(Path(args.bank), args.id)
        return rc
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def check_sequence_coverage(result: dict[str, Any], parsed: dict[str, Any],
                            golden_count: int, repeat_live: int) -> None:
    # Count completed frames only. A started frame, a PNG from pass one or
    # the requested repeat count cannot establish that a live pass finished.
    n = parsed["seq_frames"]
    frames = parsed["seq_rendered"]
    comparisons = parsed["seq_comparisons"]
    expected = n * max(1, repeat_live)
    reasons = result["reasons"]
    result.update(seq_frames=n, runs=parsed["runs"], repeat_passes=0,
                  repeat_live_comparisons=len(comparisons), repeat_live_frame_max=[])
    if not n or n != golden_count:
        reasons.append(f"seq_goldens({golden_count} for {n} frames)")
    if not n:
        return
    # Verify a one-to-one ordered start/completion pair even if all passes
    # repeat the same wrong ID. Stored report rows round-trip through JSON.
    if parsed.get("seq_pair_error", True) or parsed.get("seq_started") != frames:
        reasons.append("seq_start_completion_mismatch")
    if [tuple(marker) for marker in parsed["seq_markers"]] != [
        ("loaded", 0, 0), ("flicker", len(frames), len(comparisons)), ("rendered", len(frames), len(comparisons))
    ] or (parsed.get("seq_flicker") or {}).get("frames") != n:
        reasons.append("seq_summary_missing_or_inconsistent")
    if len(frames) != expected or parsed["runs"] != expected:
        reasons.append(f"seq_runs(frames={len(frames)},runs={parsed['runs']},expected={expected})")
    for i, (ordinal, total, frame_id) in enumerate(frames):
        fi = i % n
        if ordinal != fi + 1 or total != n or frame_id != frames[fi][2]:
            reasons.append(f"seq_frame(index={i},got={ordinal}/{total} f{frame_id},expected={fi+1}/{n} f{frames[fi][2]})")
            break
        if ordinal == n:
            result["repeat_passes"] += 1

    # Each pass after the first compares every ordinal against its own
    # first-pass image, using a zero-based index across all passes.
    if len(comparisons) != expected - n or any(row[0] != i for i, row in enumerate(comparisons, n)):
        reasons.append(f"seq_comparisons(count={len(comparisons)},expected_indices={n}..{expected-1})")
    elif comparisons and len(frames) >= n:
        for fi in range(n):
            rows = comparisons[fi::n]
            result["repeat_live_frame_max"].append({
                "frame_num": frames[fi][2],
                "mae": max(row[1] for row in rows),
                "max_channel_diff": max(row[2] for row in rows),
                "diff_gt20_pct": max(row[3] for row in rows),
                "white_gt245_pct": max(row[4] for row in rows),
            })


def eval_entry(
    bank: Path,
    entry: dict[str, Any],
    replay_bin: Path,
    repeat: int,
    sw: bool,
    strict_rt: bool,
    no_validation: bool,
    tmp_root: Path,
    repeat_live: int = 0,
    torture_aliasing: bool = False,
    from_stage1: bool = False,
    from_stage1_if_present: bool = False,
) -> dict[str, Any]:
    eid = entry["id"]
    mframe_file = bank / entry["mframe"]
    golden_file = bank / entry["golden_png"]
    meta_file = bank / entry["meta"]
    diff_file = bank / "reports" / "diffs" / f"{eid}_diff.png"
    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds.update(entry.get("thresholds", {}))
    is_mseq = bool(entry.get("is_mseq")) or is_mseq_file(mframe_file)

    result: dict[str, Any] = {
        "id": eid,
        "status": "FAIL",
        "reasons": [],
        "tags": entry.get("tags", []),
        "is_mseq": is_mseq,
        "mae": None,
        "rmse": None,
        "psnr_db": None,
        "max_channel_diff": None,
        "diff_pct": None,
        "p99_diff": None,
        "diff_gt20_pct": None,
        "white_gt245_pct": None,
        "golden_white_gt245_pct": None,
        "white_delta_pct": None,
        "seq_flicker": None,
        "repeat_live_max_mae": None,
        "torture_aliasing": None,
        "main_rt_w": 0,
        "main_rt_h": 0,
        "nan_total": 0,
        "nan_producers": 0,
        "vuid_errors": 0,
        "vuid_ids": [],
        "gpu_busy_ms": 0.0,
        "total_ms": 0.0,
        "diff_png": None,
        "worst_pixel": None,
        "worst_bbox": None,
        "worst_quadrant": None,
        "triage_category": None,
    }

    if not mframe_file.exists():
        result["reasons"].append("missing_mframe")
        result["triage_category"] = classify_triage_category(result)
        return result
    if not golden_file.exists():
        result["reasons"].append("missing_golden")
        result["triage_category"] = classify_triage_category(result)
        return result

    meta: dict[str, Any] = load_json(meta_file) if meta_file.exists() else {}
    min_rt_override = (0, 0)
    if strict_rt and meta:
        min_rt_override = (int(meta.get("main_rt_w", 0)), int(meta.get("main_rt_h", 0)))

    use_stage1 = from_stage1 or (from_stage1_if_present and bool(meta.get("has_stage1")))

    out_png = tmp_root / f"{eid}.png"
    if is_mseq:
        if torture_aliasing:
            result["reasons"].append("torture_aliasing(unsupported_mseq)")
            result["triage_category"] = classify_triage_category(result)
            return result
        ren_args = [
            str(mframe_file),
            "--seq",
            "--expect-nonblack",
            "--pass-dump",
            "--out",
            str(out_png),
        ]
        if repeat_live >= 2:
            ren_args.extend(["--repeat-live", str(repeat_live), "--repeat-live-max-mae", str(thresholds["max_mae"])])
        if use_stage1:
            ren_args.append("--from-stage1")
        if sw:
            ren_args.append("--sw")
    else:
        ren_args = [
            str(mframe_file),
            "--expect-nonblack",
            "--pass-dump",
            "--out",
            str(out_png),
        ]
        if repeat_live >= 2:
            ren_args.extend(["--repeat-live", str(repeat_live)])
        else:
            ren_args.extend(["--repeat", str(repeat)])
            if repeat >= 2:
                ren_args.append("--expect-stable")
        if torture_aliasing:
            ren_args.append("--torture-aliasing")
        if use_stage1:
            ren_args.append("--from-stage1")
        if sw:
            ren_args.append("--sw")

    rc, _out, parsed = run_replay_cmd(replay_bin, ren_args, no_validation=no_validation)
    result["main_rt_w"] = parsed["main_rt_w"]
    result["main_rt_h"] = parsed["main_rt_h"]
    result["nan_total"] = parsed["nan_total"]
    result["nan_producers"] = parsed["nan_producers"]
    result["vuid_errors"] = parsed["vuid_errors"]
    result["vuid_ids"] = parsed["vuid_ids"]
    result["gpu_busy_ms"] = parsed["gpu_busy_ms"]
    result["total_ms"] = parsed["total_ms"]
    result["seq_flicker"] = parsed.get("seq_flicker")
    result["repeat_live_max_mae"] = parsed.get("repeat_live_max_mae")
    result["torture_aliasing"] = parsed.get("torture_aliasing")

    reasons = result["reasons"]
    if rc != 0:
        reasons.append(f"replay_exit({rc})")
    reasons.extend(check_runtime_invariants(parsed, thresholds, min_rt_override=min_rt_override))
    seq_goldens = []
    if is_mseq:
        seq_goldens = entry.get("seq_goldens")
        if not isinstance(seq_goldens, list):
            seq_goldens = []
        check_sequence_coverage(result, parsed, len(seq_goldens), repeat_live)

    if out_png.exists() and out_png.stat().st_size > 0:
        _vis_ok, metrics, vis_reasons = compare_images(golden_file, out_png, thresholds, diff_file)
        result.update(metrics)
        reasons.extend(vis_reasons)
    else:
        reasons.append("missing_output_png")

    if seq_goldens:
        best_worst_score: tuple[int, float] = (
            int(result["max_channel_diff"]) if result.get("max_channel_diff") is not None else -1,
            float(result["mae"]) if result.get("mae") is not None else -1.0,
        ) if result.get("worst_pixel") is not None else (-1, -1.0)

        # An unchanged repeat shares the first pass's exact RGB check. A
        # changed image needs all the same checks, even for a tiny mean error.
        count = len(seq_goldens)
        steps = list(range(count))
        steps.extend(i for i, _, peak, *_ in parsed["seq_comparisons"] if peak and i >= count)
        for step in steps:
            lap, fi = divmod(step, count)
            label = f"p{lap+1}_f{fi:02d}" if lap else f"f{fi:02d}"
            gf = bank / seq_goldens[fi]
            af = seq_frame_png_path(out_png, step)
            df = bank / "reports" / "diffs" / f"{eid}_{label}_diff.png"
            if not gf.exists():
                reasons.append(f"{label}:missing_golden")
                continue
            if not af.exists() or af.stat().st_size == 0:
                reasons.append(f"{label}:missing_output")
                continue
            _ok_f, m_f, r_f = compare_images(gf, af, thresholds, df)
            for k in ("mae", "rmse", "max_channel_diff", "diff_pct", "p99_diff", "diff_gt20_pct", "white_delta_pct"):
                if m_f.get(k) is not None and (result.get(k) is None or m_f[k] > result[k]):
                    result[k] = m_f[k]
            if m_f.get("psnr_db") is not None and (result.get("psnr_db") is None or m_f["psnr_db"] < result["psnr_db"]):
                result["psnr_db"] = m_f["psnr_db"]
            if m_f.get("worst_pixel") is not None:
                score_f = (
                    int(m_f["max_channel_diff"]) if m_f.get("max_channel_diff") is not None else -1,
                    float(m_f["mae"]) if m_f.get("mae") is not None else -1.0,
                )
                if score_f > best_worst_score:
                    best_worst_score = score_f
                    result["worst_pixel"] = m_f["worst_pixel"]
                    result["worst_bbox"] = m_f["worst_bbox"]
                    result["worst_quadrant"] = m_f["worst_quadrant"]
            reasons.extend(f"{label}:{rsn}" for rsn in r_f)

    result["status"] = "PASS" if not reasons else "FAIL"
    result["triage_category"] = classify_triage_category(result)
    return result


def format_report_table(results: list[dict[str, Any]]) -> str:
    headers = ("ID", "STATUS", "MAE", "MAX", "P99", ">20%", "W>245%", "DIFF%", "PSNR", "RT", "NAN", "VUID", "GPU_MS", "REASONS")
    rows: list[tuple[str, ...]] = []
    for r in results:
        mae = "-" if r["mae"] is None else f"{r['mae']:.4f}"
        max_ch = "-" if r["max_channel_diff"] is None else str(r["max_channel_diff"])
        p99 = "-" if r.get("p99_diff") is None else f"{r['p99_diff']:.1f}"
        gt20 = "-" if r.get("diff_gt20_pct") is None else f"{r['diff_gt20_pct']:.3f}"
        w245 = "-" if r.get("white_gt245_pct") is None else f"{r['white_gt245_pct']:.2f}"
        diff_pct = "-" if r["diff_pct"] is None else f"{r['diff_pct']:.4f}"
        psnr = "inf" if (r["mae"] == 0.0 and r["psnr_db"] is None) else ("-" if r["psnr_db"] is None else f"{r['psnr_db']:.2f}")
        rt = f"{r['main_rt_w']}x{r['main_rt_h']}"
        nan_c = str(max(int(r["nan_total"]), int(r["nan_producers"])))
        vuid = str(r["vuid_errors"])
        gpu_ms = f"{r['gpu_busy_ms']:.2f}"
        reasons = "; ".join(r["reasons"])
        rows.append((r["id"], r["status"], mae, max_ch, p99, gt20, w245, diff_pct, psnr, rt, nan_c, vuid, gpu_ms, reasons))

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cols: tuple[str, ...]) -> str:
        return " | ".join(col.ljust(widths[i]) for i, col in enumerate(cols))

    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt_row(headers), sep]
    lines.extend(fmt_row(row) for row in rows)
    return "\n".join(lines)


def cmd_run(args: argparse.Namespace) -> int:
    bank = Path(args.bank)
    replay_bin = Path(args.replay_bin)
    try:
        manifest = load_manifest(bank)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not replay_bin.exists():
        print(f"ERROR: replay binary not found: {replay_bin}", file=sys.stderr)
        return 1

    ensure_bank_dirs(bank)
    want_tags = set(args.tag or [])
    scope_parts: list[str] = []
    if args.filter:
        scope_parts.append(f"filter:{args.filter}")
    if want_tags:
        scope_parts.append("tags:" + ",".join(sorted(want_tags)))
    if args.from_stage1:
        scope_parts.append("stage1")
    elif args.from_stage1_if_present:
        scope_parts.append("stage1_if_present")
    if args.repeat_live > 1:
        scope_parts.append(f"live{args.repeat_live}")
    if args.torture_aliasing:
        scope_parts.append("alias")
    selection_scope = ";".join(scope_parts) if scope_parts else "full"
    is_full_run = (not args.filter) and (not want_tags)
    prov = qa_provenance.collect_provenance(
        REPO_ROOT,
        replay_bin,
        selection_scope=selection_scope,
        cache_mode="none",
        extra={"bank": str(bank)},
    )
    matched: list[dict[str, Any]] = []
    for eid in sorted(manifest["entries"]):
        entry = manifest["entries"][eid]
        if args.filter and not fnmatch.fnmatch(eid, args.filter):
            continue
        if want_tags and not want_tags.issubset(set(entry.get("tags", []))):
            continue
        matched.append(entry)

    if not matched:
        if getattr(args, "allow_empty", False):
            qa_provenance.finalize_provenance(prov, replay_bin)
            report = {
                "version": SCHEMA_VERSION,
                "timestamp": utc_now_iso(),
                "provenance": prov,
                "selection_scope": selection_scope,
                "bank": str(bank),
                "filter": args.filter,
                "tags": sorted(want_tags),
                "jobs": args.jobs,
                "repeat": args.repeat,
                "repeat_live": args.repeat_live,
                "torture_aliasing": bool(args.torture_aliasing),
                "from_stage1": bool(args.from_stage1),
                "from_stage1_if_present": bool(args.from_stage1_if_present),
                "sw": bool(args.sw),
                "strict_rt": bool(args.strict_rt),
                "validation_enabled": not args.no_validation,
                "total": 0,
                "passed": 0,
                "failed": 0,
                "results": [],
            }
            explicit_out = Path(args.json_out) if getattr(args, "json_out", "") else None
            imm_path, report_path = qa_provenance.write_scoped_report(
                bank / "reports",
                "mframe_bank",
                report,
                scope=selection_scope,
                is_full=False,
                explicit_out=explicit_out,
            )
            print(f"Summary: 0/0 PASS, 0 FAIL (no matching entries for tags={sorted(want_tags)}) | report={report_path} | immutable={imm_path}")
            return 0
        print("No matching entries in bank.", file=sys.stderr)
        return 1

    results_by_id: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(dir=bank / "reports", prefix=".run_") as td:
        tmp_root = Path(td)
        if args.jobs <= 1 or len(matched) == 1:
            for entry in matched:
                res = eval_entry(
                    bank,
                    entry,
                    replay_bin,
                    args.repeat,
                    args.sw,
                    args.strict_rt,
                    args.no_validation,
                    tmp_root,
                    repeat_live=args.repeat_live,
                    torture_aliasing=args.torture_aliasing,
                    from_stage1=args.from_stage1,
                    from_stage1_if_present=args.from_stage1_if_present,
                )
                results_by_id[entry["id"]] = res
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
                futs = {
                    pool.submit(
                        eval_entry,
                        bank,
                        entry,
                        replay_bin,
                        args.repeat,
                        args.sw,
                        args.strict_rt,
                        args.no_validation,
                        tmp_root,
                        args.repeat_live,
                        args.torture_aliasing,
                        args.from_stage1,
                        args.from_stage1_if_present,
                    ): entry["id"]
                    for entry in matched
                }
                for fut in concurrent.futures.as_completed(futs):
                    eid = futs[fut]
                    results_by_id[eid] = fut.result()

    ordered = [results_by_id[e["id"]] for e in matched]
    passed = sum(1 for r in ordered if r["status"] == "PASS")
    failed = len(ordered) - passed
    qa_provenance.finalize_provenance(prov, replay_bin)
    prev_ref_path = bank / "reports" / ("last_full_report.json" if is_full_run else "last_report.json")
    if not prev_ref_path.is_file():
        prev_ref_path = bank / "reports" / "last_full_report.json"
    prev_report = None
    if prev_ref_path.is_file():
        try:
            prev_report = json.loads(prev_ref_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev_report = None
    report = {
        "version": SCHEMA_VERSION,
        "timestamp": utc_now_iso(),
        "provenance": prov,
        "selection_scope": selection_scope,
        "bank": str(bank),
        "filter": args.filter,
        "tags": sorted(want_tags),
        "jobs": args.jobs,
        "repeat": args.repeat,
        "repeat_live": args.repeat_live,
        "torture_aliasing": bool(args.torture_aliasing),
        "from_stage1": bool(args.from_stage1),
        "from_stage1_if_present": bool(args.from_stage1_if_present),
        "sw": bool(args.sw),
        "strict_rt": bool(args.strict_rt),
        "validation_enabled": not args.no_validation,
        "total": len(ordered),
        "passed": passed,
        "failed": failed,
        "results": ordered,
    }
    cmp_res = qa_provenance.compare_runs(prev_report, report)
    report["comparison"] = cmp_res
    explicit_out = Path(args.json_out) if getattr(args, "json_out", "") else None
    imm_path, report_path = qa_provenance.write_scoped_report(
        bank / "reports",
        "mframe_bank",
        report,
        scope=selection_scope,
        is_full=is_full_run,
        explicit_out=explicit_out,
    )

    print(format_report_table(ordered))
    print(f"\nSummary: {passed}/{len(ordered)} PASS, {failed} FAIL | report={report_path} | immutable={imm_path}")
    print(qa_provenance.format_comparison_summary(cmp_res))
    triage_footer = format_triage_footer(ordered)
    if triage_footer:
        print(triage_footer)
    return 0 if failed == 0 else 1


def format_triage_footer(results: list[dict[str, Any]]) -> str:
    failed_entries = [r for r in results if r.get("status") != "PASS"]
    if not failed_entries:
        return ""
    grouped: dict[str, list[str]] = {}
    for r in failed_entries:
        cat = r.get("triage_category") or classify_triage_category(r) or "replay_error"
        details: list[str] = []
        if r.get("worst_quadrant"):
            details.append(f"quad={r['worst_quadrant']}")
        if r.get("vuid_ids"):
            details.append(",".join(r["vuid_ids"][:3]))
        label = r["id"] + (f"({';'.join(details)})" if details else "")
        grouped.setdefault(cat, []).append(label)

    ordered_cats = [c for c in TRIAGE_CATEGORY_ORDER if c in grouped]
    for c in sorted(grouped):
        if c not in ordered_cats:
            ordered_cats.append(c)
    parts = [f"{cat}=[{', '.join(grouped[cat])}]" for cat in ordered_cats]
    return "Triage: " + "; ".join(parts)


def _metric_delta(base_val: Any, cur_val: Any, digits: int) -> float | None:
    if base_val is None or cur_val is None:
        return None
    return round(float(cur_val) - float(base_val), digits)


def diff_reports(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    base_map = {r["id"]: r for r in baseline.get("results", []) if "id" in r}
    cur_map = {r["id"]: r for r in current.get("results", []) if "id" in r}
    all_ids = sorted(set(base_map) | set(cur_map))

    new_regressions: list[str] = []
    fixed_entries: list[str] = []
    still_failing: list[str] = []
    still_passing: list[str] = []
    added: list[str] = []
    removed: list[str] = []
    entries: list[dict[str, Any]] = []

    base_all_vuids: set[str] = set()
    cur_all_vuids: set[str] = set()
    for r in base_map.values():
        base_all_vuids.update(r.get("vuid_ids") or [])
    for r in cur_map.values():
        cur_all_vuids.update(r.get("vuid_ids") or [])
    new_vuids = sorted(cur_all_vuids - base_all_vuids)

    for eid in all_ids:
        br = base_map.get(eid)
        cr = cur_map.get(eid)
        b_status = br.get("status", "UNKNOWN") if br is not None else "MISSING"
        c_status = cr.get("status", "UNKNOWN") if cr is not None else "MISSING"
        if br is None:
            transition = "ADDED"
            added.append(eid)
        elif cr is None:
            transition = "REMOVED"
            removed.append(eid)
        else:
            transition = f"{b_status}->{c_status}"
            if b_status == "PASS" and c_status != "PASS":
                new_regressions.append(eid)
            elif b_status != "PASS" and c_status == "PASS":
                fixed_entries.append(eid)
            elif b_status != "PASS" and c_status != "PASS":
                still_failing.append(eid)
            else:
                still_passing.append(eid)

        b_vuids = set((br or {}).get("vuid_ids") or [])
        c_vuids = list((cr or {}).get("vuid_ids") or [])
        entry_new_vuids = sorted(set(c_vuids) - b_vuids)

        entries.append({
            "id": eid,
            "baseline_status": b_status,
            "current_status": c_status,
            "transition": transition,
            "triage_category": (cr or {}).get("triage_category"),
            "deltas": {
                "mae": _metric_delta((br or {}).get("mae"), (cr or {}).get("mae"), 6),
                "p99_diff": _metric_delta((br or {}).get("p99_diff"), (cr or {}).get("p99_diff"), 4),
                "psnr_db": _metric_delta((br or {}).get("psnr_db"), (cr or {}).get("psnr_db"), 4),
                "gpu_busy_ms": _metric_delta((br or {}).get("gpu_busy_ms"), (cr or {}).get("gpu_busy_ms"), 4),
            },
            "new_vuid_ids": entry_new_vuids,
        })

    return {
        "baseline_timestamp": baseline.get("timestamp", ""),
        "current_timestamp": current.get("timestamp", ""),
        "new_regressions": new_regressions,
        "fixed_entries": fixed_entries,
        "still_failing": still_failing,
        "still_passing": still_passing,
        "added": added,
        "removed": removed,
        "new_vuids": new_vuids,
        "entries": entries,
    }


def format_report_diff(diff: dict[str, Any]) -> str:
    lines = [
        f"Diff: baseline={diff['baseline_timestamp']} -> current={diff['current_timestamp']}",
        (
            f"Transitions: regressions={len(diff['new_regressions'])} "
            f"fixed={len(diff['fixed_entries'])} still_failing={len(diff['still_failing'])} "
            f"still_passing={len(diff['still_passing'])} added={len(diff['added'])} removed={len(diff['removed'])}"
        ),
        f"New VUIDs ({len(diff['new_vuids'])}): {', '.join(diff['new_vuids']) if diff['new_vuids'] else 'none'}",
    ]
    for e in diff["entries"]:
        d = e["deltas"]
        mae_s = "-" if d["mae"] is None else f"{d['mae']:+.4f}"
        p99_s = "-" if d["p99_diff"] is None else f"{d['p99_diff']:+.2f}"
        psnr_s = "-" if d["psnr_db"] is None else f"{d['psnr_db']:+.2f}"
        gpu_s = "-" if d["gpu_busy_ms"] is None else f"{d['gpu_busy_ms']:+.2f}"
        extra = []
        if e.get("triage_category"):
            extra.append(f"triage={e['triage_category']}")
        if e["new_vuid_ids"]:
            extra.append(f"new_vuids={','.join(e['new_vuid_ids'])}")
        extra_str = (" | " + " ".join(extra)) if extra else ""
        lines.append(
            f"  {e['id']}: {e['transition']} | dMAE={mae_s} dP99={p99_s} dPSNR={psnr_s} dGPU_MS={gpu_s}{extra_str}"
        )
    return "\n".join(lines)


def cmd_diff(args: argparse.Namespace) -> int:
    try:
        baseline = load_json(Path(args.baseline_report))
        current = load_json(Path(args.current_report))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    diff = diff_reports(baseline, current)
    if args.json:
        print(json.dumps(diff, indent=2))
    else:
        print(format_report_diff(diff))

    has_added_fail = any(
        e["transition"] == "ADDED" and e["current_status"] != "PASS"
        for e in diff["entries"]
    )
    if args.fail_on_regression and (diff["new_regressions"] or diff["new_vuids"] or has_added_fail):
        return 1
    return 0


@_serialize_writer
def cmd_update_golden(args: argparse.Namespace) -> int:
    bank = Path(args.bank)
    replay_bin = Path(args.replay_bin)
    reason = args.reason.strip()
    if not reason:
        print("ERROR: --reason must be non-empty", file=sys.stderr)
        return 2
    try:
        manifest = load_manifest(bank)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.id not in manifest["entries"]:
        print(f"ERROR: entry {args.id!r} not found in bank", file=sys.stderr)
        return 1
    if not replay_bin.exists():
        print(f"ERROR: replay binary not found: {replay_bin}", file=sys.stderr)
        return 1

    entry = manifest["entries"][args.id]
    mframe_file = bank / entry["mframe"]
    golden_file = bank / entry["golden_png"]
    meta_file = bank / entry["meta"]
    if not mframe_file.exists():
        print(f"ERROR: missing mframe file: {mframe_file}", file=sys.stderr)
        return 1

    prev_meta = load_json(meta_file) if meta_file.exists() else None
    allow_incomplete = bool(args.allow_incomplete or (prev_meta and prev_meta.get("allow_incomplete")))
    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds.update(entry.get("thresholds", {}))
    digest = sha256_file(mframe_file)

    is_mseq = bool(entry.get("is_mseq")) or is_mseq_file(mframe_file)
    seq_goldens: list[str] = []
    with tempfile.TemporaryDirectory(dir=golden_file.parent, prefix=f".{args.id}_") as tmp_dir:
        tmp_png = Path(tmp_dir) / f"{args.id}.png"
        rc, out, parsed = execute_add_or_refresh_replay(
            replay_bin=replay_bin,
            mframe_file=mframe_file,
            out_png=tmp_png,
            repeat=args.repeat,
            no_validation=args.no_validation,
            allow_incomplete=allow_incomplete,
            sw=args.sw,
            is_mseq=is_mseq,
        )
        reasons = []
        if rc != 0:
            reasons.append(f"replay_exit({rc})")
        if not tmp_png.exists() or tmp_png.stat().st_size == 0:
            reasons.append("missing_golden_png")
        reasons.extend(check_runtime_invariants(parsed, thresholds))
        if reasons:
            print(f"UPDATE FAIL {args.id}: {', '.join(reasons)}", file=sys.stderr)
            if out.strip():
                print("\n".join(out.strip().splitlines()[-15:]), file=sys.stderr)
            return 1
        os.replace(tmp_png, golden_file)
        if is_mseq:
            nframes = max(int(parsed.get("seq_frames", 0)), 0)
            for fi in range(nframes):
                src_f = seq_frame_png_path(tmp_png, fi)
                if src_f.exists() and src_f.stat().st_size > 0:
                    rel_f = f"golden/{args.id}_f{fi:02d}.png"
                    os.replace(src_f, bank / rel_f)
                    seq_goldens.append(rel_f)
            if seq_goldens:
                entry["seq_goldens"] = seq_goldens

    meta = build_meta_dict(
        entry_id=args.id,
        parsed=parsed,
        sha256=digest,
        repeat=args.repeat,
        allow_incomplete=allow_incomplete,
        no_validation=args.no_validation,
        action="update-golden",
        reason=reason,
        prev_meta=prev_meta,
    )
    atomic_write_json(meta_file, meta)
    entry["sha256"] = digest
    entry["repeat_stable"] = args.repeat >= 2
    save_manifest(bank, manifest)
    print(f"UPDATED GOLDEN {args.id}: rt={parsed['main_rt_w']}x{parsed['main_rt_h']} reason={reason!r}")
    return 0


def cmd_capture(args: argparse.Namespace) -> int:
    bank = Path(args.bank)
    try:
        validate_entry_id(args.id)
        min_rt = parse_dims(args.min_rt) if args.min_rt else (0, 0)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    ensure_bank_dirs(bank)
    with tempfile.TemporaryDirectory(dir=bank / "frames", prefix=".cap_") as td:
        tmp_mframe = Path(td) / f"{args.id}.mframe"
        cmd = [
            sys.executable,
            str(DEBUG_CLIENT_PY),
            *(["--host", args.host] if args.host else []),
            "--port",
            str(args.port),
            "capture_mframe",
            "--out",
            str(tmp_mframe),
        ]
        if args.target:
            cmd.extend(["--target", str(args.target[0]), str(args.target[1])])
        with ps5_lock.session("frame bank capture"):
            proc = subprocess.run(cmd, check=False, **ps5_lock.child_kwargs())
        if proc.returncode != 0:
            print(f"ERROR: capture_mframe failed with exit {proc.returncode}", file=sys.stderr)
            return proc.returncode or 1

        return add_entry(
            bank=bank,
            entry_id=args.id,
            src_mframe=tmp_mframe,
            tags=args.tag or [],
            use_symlink=False,
            min_rt=min_rt,
            max_mae=args.max_mae,
            max_ch_diff=args.max_ch_diff,
            max_diff_pct=args.max_diff_pct,
            min_psnr_db=args.min_psnr_db,
            repeat=args.repeat,
            no_validation=args.no_validation,
            allow_incomplete=args.allow_incomplete,
            sw=args.sw,
            replay_bin=Path(args.replay_bin),
        )


def cmd_capture_seq(args: argparse.Namespace) -> int:
    bank = Path(args.bank)
    try:
        validate_entry_id(args.id)
        min_rt = parse_dims(args.min_rt) if args.min_rt else (0, 0)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    ensure_bank_dirs(bank)
    with tempfile.TemporaryDirectory(dir=bank / "frames", prefix=".capseq_") as td:
        tmp_mseq = Path(td) / f"{args.id}.mseq"
        cmd = [
            sys.executable,
            str(DEBUG_CLIENT_PY),
            *(["--host", args.host] if args.host else []),
            "--port",
            str(args.port),
            "capture_mseq",
            "--frames",
            str(args.frames),
            "--out",
            str(tmp_mseq),
        ]
        trigger_delta = bool(args.trigger_pass_delta or getattr(args, "boot_transition", False))
        if trigger_delta:
            cmd.append("--trigger-pass-delta")
        with ps5_lock.session("frame bank sequence"):
            proc = subprocess.run(cmd, check=False, **ps5_lock.child_kwargs())
        if proc.returncode != 0:
            print(f"ERROR: capture_mseq failed with exit {proc.returncode}", file=sys.stderr)
            return proc.returncode or 1

        tags = list(args.tag or []) + ["mseq"]
        if getattr(args, "boot_transition", False):
            tags.append("boot_transition")
        rc = add_entry(
            bank=bank,
            entry_id=args.id,
            src_mframe=tmp_mseq,
            tags=tags,
            use_symlink=False,
            min_rt=min_rt,
            max_mae=args.max_mae,
            max_ch_diff=args.max_ch_diff,
            max_diff_pct=args.max_diff_pct,
            min_psnr_db=args.min_psnr_db,
            repeat=1,
            no_validation=args.no_validation,
            allow_incomplete=args.allow_incomplete,
            sw=args.sw,
            replay_bin=Path(args.replay_bin),
            max_seq_alt_px=args.max_seq_alt_px,
        )
        if rc == 0 and (getattr(args, "harvest_corpus", False) or getattr(args, "boot_transition", False)):
            _harvest_entry_into_corpus(bank, args.id)
        return rc


def cmd_status(args: argparse.Namespace) -> int:
    bank = Path(args.bank)
    try:
        manifest = load_manifest(bank)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    entries = manifest["entries"]
    tag_counts: dict[str, int] = {}
    missing: list[str] = []
    for eid in sorted(entries):
        entry = entries[eid]
        for tag in entry.get("tags", []):
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
        for key in ("mframe", "golden_png", "meta"):
            rel = entry.get(key)
            if not rel or not (bank / rel).exists():
                missing.append(f"{eid}:{key}({rel})")

    print(f"Bank: {bank}")
    print(f"Schema version: {manifest['version']}")
    print(f"Entries: {len(entries)}")
    if tag_counts:
        tags_str = ", ".join(f"{k}({v})" for k, v in sorted(tag_counts.items()))
        print(f"Tags: {tags_str}")
    else:
        print("Tags: (none)")
    if missing:
        print(f"Missing files ({len(missing)}): {', '.join(missing)}")
    else:
        print("Missing files: 0")

    report_path = bank / "reports" / "last_report.json"
    if report_path.exists():
        rep = load_json(report_path)
        failed_ids = [r["id"] for r in rep.get("results", []) if r.get("status") != "PASS"]
        print(
            f"Last report: {rep.get('timestamp')} | "
            f"{rep.get('passed', 0)}/{rep.get('total', 0)} PASS, {rep.get('failed', 0)} FAIL"
            + (f" | failed={','.join(failed_ids)}" if failed_ids else "")
        )
    else:
        print("Last report: (none)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Golden .mframe Visual Regression Bank runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_init = sub.add_parser("init", help="initialize bank directory layout and manifest.json")
    sp_init.add_argument("--bank", default=DEFAULT_BANK_DIR)

    sp_add = sub.add_parser("add", help="add a captured .mframe and generate its golden PNG")
    sp_add.add_argument("id")
    sp_add.add_argument("src")
    sp_add.add_argument("--bank", default=DEFAULT_BANK_DIR)
    sp_add.add_argument("--tag", action="append", default=[])
    link_grp = sp_add.add_mutually_exclusive_group()
    link_grp.add_argument("--copy", action="store_true", default=True)
    link_grp.add_argument("--symlink", action="store_true", default=False)
    sp_add.add_argument("--min-rt", default="")
    sp_add.add_argument("--max-mae", type=float, default=DEFAULT_THRESHOLDS["max_mae"])
    sp_add.add_argument("--max-ch-diff", type=int, default=DEFAULT_THRESHOLDS["max_channel_diff"])
    sp_add.add_argument("--max-diff-pct", type=float, default=DEFAULT_THRESHOLDS["max_diff_pct"])
    sp_add.add_argument("--min-psnr-db", type=float, default=DEFAULT_THRESHOLDS["min_psnr_db"])
    sp_add.add_argument("--max-seq-alt-px", type=int, default=DEFAULT_THRESHOLDS["max_seq_alt_px"])
    sp_add.add_argument("--repeat", type=int, default=2)
    sp_add.add_argument("--no-validation", action="store_true")
    sp_add.add_argument("--allow-incomplete", action="store_true")
    sp_add.add_argument("--sw", action="store_true")
    sp_add.add_argument("--harvest-corpus", action="store_true",
                        help="immediately harvest added capture shaders into shader_corpus in lockstep")
    sp_add.add_argument("--replay-bin", default=str(DEFAULT_REPLAY_BIN))

    sp_run = sub.add_parser("run", help="replay matching bank entries and verify regressions")
    sp_run.add_argument("--bank", default=DEFAULT_BANK_DIR)
    sp_run.add_argument("--filter", default="")
    sp_run.add_argument("--tag", action="append", default=[])
    sp_run.add_argument("--jobs", type=int, choices=[1, 2], default=1)
    sp_run.add_argument("--repeat", type=int, choices=[1, 2], default=1)
    sp_run.add_argument("--repeat-live", type=int, default=0,
                        help="repeat the frame or complete sequence N times without ResetReplayState() (0=off, N>=2)")
    sp_run.add_argument("--torture-aliasing", action="store_true",
                        help="inject synthetic unrendered RT-over-depth & stale GW SSBO-over-VB aliasing (.mframe only)")
    sp_run.add_argument("--from-stage1", action="store_true",
                        help="replay through Stage1FrontEnd from raw pushbuffers (requires Stage1 section)")
    sp_run.add_argument("--from-stage1-if-present", action="store_true",
                        help="replay through Stage1FrontEnd on entries whose meta has has_stage1=true")
    sp_run.add_argument("--sw", action="store_true")
    sp_run.add_argument("--strict-rt", action="store_true")
    sp_run.add_argument("--no-validation", action="store_true")
    sp_run.add_argument("--allow-empty", action="store_true",
                        help="succeed with 0/0 PASS when no entries match the requested filter/tags")
    sp_run.add_argument("--json-out", default="",
                        help="write report JSON to an explicit path instead of reports/last_report.json")
    sp_run.add_argument("--replay-bin", default=str(DEFAULT_REPLAY_BIN))

    sp_upd = sub.add_parser("update-golden", help="intentionally refresh an entry's golden PNG")
    sp_upd.add_argument("id")
    sp_upd.add_argument("--reason", required=True)
    sp_upd.add_argument("--bank", default=DEFAULT_BANK_DIR)
    sp_upd.add_argument("--repeat", type=int, choices=[1, 2], default=2)
    sp_upd.add_argument("--no-validation", action="store_true")
    sp_upd.add_argument("--allow-incomplete", action="store_true")
    sp_upd.add_argument("--sw", action="store_true")
    sp_upd.add_argument("--replay-bin", default=str(DEFAULT_REPLAY_BIN))

    sp_cap = sub.add_parser("capture", help="capture live .mframe via debug_client.py and add to bank")
    sp_cap.add_argument("id")
    sp_cap.add_argument("--host", help="Override the debug client's PS5_HOST setting")
    sp_cap.add_argument("--port", type=int, default=6546)
    sp_cap.add_argument("--target", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    sp_cap.add_argument("--tag", action="append", default=[])
    sp_cap.add_argument("--bank", default=DEFAULT_BANK_DIR)
    sp_cap.add_argument("--min-rt", default="")
    sp_cap.add_argument("--max-mae", type=float, default=DEFAULT_THRESHOLDS["max_mae"])
    sp_cap.add_argument("--max-ch-diff", type=int, default=DEFAULT_THRESHOLDS["max_channel_diff"])
    sp_cap.add_argument("--max-diff-pct", type=float, default=DEFAULT_THRESHOLDS["max_diff_pct"])
    sp_cap.add_argument("--min-psnr-db", type=float, default=DEFAULT_THRESHOLDS["min_psnr_db"])
    sp_cap.add_argument("--repeat", type=int, default=2)
    sp_cap.add_argument("--no-validation", action="store_true")
    sp_cap.add_argument("--allow-incomplete", action="store_true")
    sp_cap.add_argument("--sw", action="store_true")
    sp_cap.add_argument("--replay-bin", default=str(DEFAULT_REPLAY_BIN))

    sp_capseq = sub.add_parser("capture-seq", help="capture live multi-frame .mseq via debug_client.py and add to bank")
    sp_capseq.add_argument("id")
    sp_capseq.add_argument("--host", help="Override the debug client's PS5_HOST setting")
    sp_capseq.add_argument("--port", type=int, default=6546)
    sp_capseq.add_argument("--frames", type=int, choices=range(2, 9), default=4)
    sp_capseq.add_argument("--trigger-pass-delta", action="store_true")
    sp_capseq.add_argument("--boot-transition", action="store_true",
                           help="Layer 6B shorthand: tag boot_transition, enable --trigger-pass-delta, and harvest shaders")
    sp_capseq.add_argument("--harvest-corpus", action="store_true",
                           help="immediately harvest captured .mseq shaders into shader_corpus in lockstep")
    sp_capseq.add_argument("--tag", action="append", default=[])
    sp_capseq.add_argument("--bank", default=DEFAULT_BANK_DIR)
    sp_capseq.add_argument("--min-rt", default="")
    sp_capseq.add_argument("--max-mae", type=float, default=DEFAULT_THRESHOLDS["max_mae"])
    sp_capseq.add_argument("--max-ch-diff", type=int, default=DEFAULT_THRESHOLDS["max_channel_diff"])
    sp_capseq.add_argument("--max-diff-pct", type=float, default=DEFAULT_THRESHOLDS["max_diff_pct"])
    sp_capseq.add_argument("--min-psnr-db", type=float, default=DEFAULT_THRESHOLDS["min_psnr_db"])
    sp_capseq.add_argument("--max-seq-alt-px", type=int, default=DEFAULT_THRESHOLDS["max_seq_alt_px"])
    sp_capseq.add_argument("--no-validation", action="store_true")
    sp_capseq.add_argument("--allow-incomplete", action="store_true")
    sp_capseq.add_argument("--sw", action="store_true")
    sp_capseq.add_argument("--replay-bin", default=str(DEFAULT_REPLAY_BIN))

    sp_st = sub.add_parser("status", help="print bank summary and last report status")
    sp_st.add_argument("--bank", default=DEFAULT_BANK_DIR)

    sp_tag = sub.add_parser("tag", help="add or remove tags on an existing bank entry (e.g. boot_transition)")
    sp_tag.add_argument("id")
    sp_tag.add_argument("--bank", default=DEFAULT_BANK_DIR)
    sp_tag.add_argument("--add", action="append", default=[])
    sp_tag.add_argument("--remove", action="append", default=[])

    sp_diff = sub.add_parser("diff", help="compare two last_report.json files")
    sp_diff.add_argument("baseline_report")
    sp_diff.add_argument("current_report")
    sp_diff.add_argument("--json", action="store_true", help="emit JSON diff")
    sp_diff.add_argument("--fail-on-regression", action="store_true",
                         help="exit 1 on new regressions or newly introduced VUIDs")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "init": cmd_init,
        "add": cmd_add,
        "run": cmd_run,
        "update-golden": cmd_update_golden,
        "capture": cmd_capture,
        "capture-seq": cmd_capture_seq,
        "status": cmd_status,
        "tag": cmd_tag,
        "diff": cmd_diff,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
