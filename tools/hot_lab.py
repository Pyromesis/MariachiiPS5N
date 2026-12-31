#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Hot-Swap Lab CLI & Python library for PS5_Mariachii live parameter & ELF module experiments.

Talks to the console's :6546 debug server (via tools/debug_client.py) so developers and agents
can iterate on HotConfig parameters and relocatable ELF hot modules in < 1 second without
closing or restarting the running session, using hardware flip-observer MRFRAME1 telemetry,
activation/execution verification, guaranteed atomic rollback, A/B/A validation, sweeps,
and real speedup benchmarking.
"""
import argparse
import fnmatch
import ftplib
import io
import json
import math
import os
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

if __package__:
    from . import debug_client, ps5_lock
else:
    import debug_client  # noqa: E402
    import ps5_lock  # noqa: E402


DEFAULT_HOST = os.environ.get("PS5_HOST", "192.168.50.115")
DEFAULT_PORT = 6546
MAX_HOT_ELF_BYTES = 4 << 20
PS5_FAT_DM_BALLAST_MIB = 2048
PS5_FAT_GPU_SCALE_PCT = 145

MRFRAME_HEADER = struct.Struct("<8sQQQ")
MRFRAME_MISSING = (1 << 64) - 1
MRFRAME_REQUIRED = {"Seq", "Draws", "Passes", "Request", "SubmitOk", "PresentOk", "Empty"}

HOT_SLOT_NAMES = (
    "sync_policy",
    "stage1_prep",
    "stage2_sched",
    "residency_policy",
    "hle_service_hook",
    "jit_tier2_emit",
    "shader_policy",
    "resolve_policy",
)

# Symmetric mirrored movement + dual-direction camera + X-jump loop (strictly never presses A).
# Every stick axis integrates to 0 over one complete loop (~9.36 s, ~560 frames at 60 Hz).
DEFAULT_BENCHMARK_LEGS = (
    ("NONE", 1500, "0.05,0.55", "0.35,0"),
    ("X", 180, "0.05,0.55", "0.35,0"),
    ("NONE", 1320, "0.05,0.55", "0.35,0"),
    ("NONE", 1500, "-0.05,-0.55", "-0.35,0"),
    ("X", 180, "-0.05,-0.55", "-0.35,0"),
    ("NONE", 1320, "-0.05,-0.55", "-0.35,0"),
    ("NONE", 1500, "-0.07,0.50", "-0.40,0"),
    ("X", 180, "-0.07,0.50", "-0.40,0"),
    ("NONE", 1500, "0.07,-0.50", "0.40,0"),
    ("X", 180, "0.07,-0.50", "0.40,0"),
)


class _ExperimentInterrupted(BaseException):
    """Raised on SIGINT/SIGTERM inside guarded experiments to ensure guaranteed atomic rollback."""


def _canonical_slot_name(slot: str) -> str:
    s = str(slot).strip()
    if s.isdigit():
        idx = int(s)
        if 0 <= idx < len(HOT_SLOT_NAMES):
            return HOT_SLOT_NAMES[idx]
    low = s.lower()
    for name in HOT_SLOT_NAMES:
        if low == name or low == name.replace("_", ""):
            return name
    return low


def _find_slot_entry(status_obj: dict, slot: str) -> dict:
    want = _canonical_slot_name(slot)
    for mod in status_obj.get("modules", []):
        if _canonical_slot_name(mod.get("slot", "")) == want:
            return mod
    raise KeyError(f"slot '{slot}' not found in hot_status modules")


def _parse_json_or_wrap(text: str) -> dict:
    s = text.strip()
    if s.startswith("{") or s.startswith("["):
        return json.loads(s)
    return {"ok": True, "raw": s}


def find_ps5_compiler() -> str:
    """Locate prospero-clang++ from PS5_PAYLOAD_SDK or sibling repo."""
    candidates = []
    sdk = os.environ.get("PS5_PAYLOAD_SDK")
    if sdk:
        candidates.append(Path(sdk) / "bin" / "prospero-clang++")
    candidates.extend([
        REPO_ROOT.parent / "PS5_Mariachii_deps" / "native" / "ps5-payload-sdk" / "bin" / "prospero-clang++",
        Path("/opt/ps5-payload-sdk/bin/prospero-clang++"),
    ])
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    found = shutil.which("prospero-clang++")
    if found:
        return found
    raise FileNotFoundError("prospero-clang++ not found; set PS5_PAYLOAD_SDK or install ps5-payload-sdk")


def find_host_compiler() -> str:
    for cc in ("clang++", "g++"):
        found = shutil.which(cc)
        if found:
            return found
    raise FileNotFoundError("neither clang++ nor g++ found on PATH")


def build_mod_timed(src_path: str, target: str = "ps5", out_path: str = "",
                    extra_flags=None, quiet: bool = False):
    """Compile a single relocatable hot-module .cpp -> .o and return (Path, compile_ms)."""
    src = Path(src_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"source file not found: {src}")
    if out_path:
        out = Path(out_path).resolve()
    else:
        out_dir = Path(os.environ.get("TMPDIR", "/tmp")) / "mariachii_hot_mods"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{src.stem}.{target}.o"
    out.parent.mkdir(parents=True, exist_ok=True)

    if target == "ps5":
        cc = find_ps5_compiler()
        cmd = [
            cc, "-std=c++20", "-O3", "-march=znver2", "-fPIC",
            "-fno-exceptions", "-fno-rtti", "-fno-stack-protector", "-Wall", "-Wextra",
            f"-I{REPO_ROOT}", "-c", str(src), "-o", str(out),
        ]
    elif target == "host":
        cc = find_host_compiler()
        cmd = [
            cc, "-std=c++20", "-O2", "-fPIC",
            "-fno-exceptions", "-fno-rtti", "-fno-stack-protector", "-Wall", "-Wextra",
            "-DMARIACHII_HOST_BUILD=1",
            f"-I{REPO_ROOT}", "-c", str(src), "-o", str(out),
        ]
    else:
        raise ValueError(f"unsupported target: {target}")

    if extra_flags:
        cmd.extend(extra_flags)

    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt_ms = (time.monotonic() - t0) * 1000.0
    if res.returncode != 0:
        raise RuntimeError(f"build-mod failed ({res.returncode}) in {dt_ms:.0f} ms:\n{res.stderr}{res.stdout}")
    if res.stderr.strip():
        sys.stderr.write(res.stderr)
    size = out.stat().st_size
    if size == 0 or size > MAX_HOT_ELF_BYTES:
        raise RuntimeError(f"unexpected hot object size: {size} bytes")
    if not quiet:
        print(f"Built {out} ({size} bytes) for {target} in {dt_ms:.1f} ms", flush=True)
    return out, dt_ms


def build_mod(src_path: str, target: str = "ps5", out_path: str = "", extra_flags=None) -> Path:
    """Compile a single relocatable hot-module .cpp -> .o (PIC, no-exceptions, no-rtti)."""
    out, _ = build_mod_timed(src_path, target=target, out_path=out_path, extra_flags=extra_flags, quiet=False)
    return out


# ---------------------------------------------------------------------------
# Live Control Plane & Activation / Execution / Rollback Verification
# ---------------------------------------------------------------------------

def hot_status(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 15.0) -> dict:
    _, text = debug_client.send_cmd(host, port, "hot_status", timeout)
    return json.loads(text)


@ps5_lock.session("wait_for_config_commit")
def wait_for_config_commit(expected_min_gen=None, host: str = DEFAULT_HOST,
                           port: int = DEFAULT_PORT, timeout: float = 3.0) -> dict:
    """Poll hot_status until config.pending == 0 (and config.gen >= expected_min_gen if given)."""
    t0 = time.monotonic()
    deadline = t0 + timeout
    last_cfg = None
    while True:
        st = hot_status(host, port, timeout=min(timeout, 10.0))
        cfg = st.get("config", {})
        last_cfg = cfg
        pending = int(cfg.get("pending", 0))
        gen = int(cfg.get("gen", 0))
        if pending == 0 and (expected_min_gen is None or gen >= expected_min_gen):
            return {
                "gen": gen,
                "applied_frame": int(cfg.get("applied_frame", 0)),
                "pending": pending,
                "activate_ms": round((time.monotonic() - t0) * 1000.0, 3),
                "status": st,
            }
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"timed out after {timeout:.2f}s waiting for HotConfig commit "
                f"(expected_min_gen={expected_min_gen}, last={last_cfg})"
            )
        time.sleep(0.005)


@ps5_lock.session("wait_for_activation")
def wait_for_activation(slot: str, expected_gen: int, host: str = DEFAULT_HOST,
                        port: int = DEFAULT_PORT, timeout: float = 3.0) -> dict:
    """Poll hot_status until slot has committed expected_gen with has_pending == False."""
    t0 = time.monotonic()
    deadline = t0 + timeout
    last_mod = None
    while True:
        st = hot_status(host, port, timeout=min(timeout, 10.0))
        mod = _find_slot_entry(st, slot)
        last_mod = mod
        if mod.get("faulted", False):
            raise RuntimeError(f"hot module slot '{slot}' faulted during activation: {mod}")
        has_pending = bool(mod.get("has_pending", False))
        gen = int(mod.get("gen", -1))
        applied_frame = int(mod.get("applied_frame", 0))
        frame_ok = (expected_gen == 0) or (applied_frame > 0)
        if not has_pending and gen == int(expected_gen) and frame_ok:
            return {
                "slot": mod.get("slot", _canonical_slot_name(slot)),
                "gen": gen,
                "applied_frame": applied_frame,
                "first_exec_frame": int(mod.get("first_exec_frame", 0)),
                "invocations": int(mod.get("invocations", 0)),
                "faulted": False,
                "activate_ms": round((time.monotonic() - t0) * 1000.0, 3),
            }
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"timed out after {timeout:.2f}s waiting for slot '{slot}' activation "
                f"to gen={expected_gen} (last={last_mod})"
            )
        time.sleep(0.005)


@ps5_lock.session("wait_for_execution")
def wait_for_execution(slot: str, expected_gen: int, min_calls: int = 1,
                       host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                       timeout: float = 4.0) -> dict:
    """Poll hot_status until slot gen is executing live (invocations >= min_calls, first_exec_frame >= applied_frame)."""
    t0 = time.monotonic()
    deadline = t0 + timeout
    last_mod = None
    while True:
        st = hot_status(host, port, timeout=min(timeout, 10.0))
        mod = _find_slot_entry(st, slot)
        last_mod = mod
        if mod.get("faulted", False):
            raise RuntimeError(f"hot module slot '{slot}' faulted during execution: {mod}")
        has_pending = bool(mod.get("has_pending", False))
        gen = int(mod.get("gen", -1))
        applied_frame = int(mod.get("applied_frame", 0))
        first_exec_frame = int(mod.get("first_exec_frame", 0))
        invocations = int(mod.get("invocations", 0))
        if (not has_pending and gen == int(expected_gen) and applied_frame > 0 and
                invocations >= min_calls and first_exec_frame >= applied_frame):
            return {
                "slot": mod.get("slot", _canonical_slot_name(slot)),
                "gen": gen,
                "applied_frame": applied_frame,
                "first_exec_frame": first_exec_frame,
                "invocations": invocations,
                "exec_wait_ms": round((time.monotonic() - t0) * 1000.0, 3),
            }
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"timed out after {timeout:.2f}s waiting for slot '{slot}' execution "
                f"(expected_gen={expected_gen}, min_calls={min_calls}, last={last_mod})"
            )
        time.sleep(0.005)


@ps5_lock.session("verify rollback")
def verify_rollback(slot: str, target_gen: int, host: str = DEFAULT_HOST,
                    port: int = DEFAULT_PORT, timeout: float = 3.0) -> dict:
    """Verify a slot rollback/unload committed cleanly to target_gen with zero fault/pending."""
    t0 = time.monotonic()
    deadline = t0 + timeout
    last_mod = None
    while True:
        st = hot_status(host, port, timeout=min(timeout, 10.0))
        mod = _find_slot_entry(st, slot)
        last_mod = mod
        if mod.get("faulted", False):
            raise RuntimeError(f"hot module slot '{slot}' faulted after rollback: {mod}")
        if (not bool(mod.get("has_pending", False)) and
                int(mod.get("gen", -1)) == int(target_gen)):
            return {
                "slot": mod.get("slot", _canonical_slot_name(slot)),
                "gen": int(target_gen),
                "applied_frame": int(mod.get("applied_frame", 0)),
                "has_pending": False,
                "faulted": False,
                "rollback_ms": round((time.monotonic() - t0) * 1000.0, 3),
            }
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"timed out after {timeout:.2f}s verifying rollback of '{slot}' to gen={target_gen} "
                f"(last={last_mod})"
            )
        time.sleep(0.005)


@ps5_lock.session("hot_set")
def hot_set(pairs, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
            timeout: float = 15.0, verify: bool = True) -> dict:
    t0 = time.monotonic()
    _, text = debug_client.send_cmd(host, port, "hot_set " + " ".join(pairs), timeout)
    cmd_ms = (time.monotonic() - t0) * 1000.0
    resp = json.loads(text)
    resp["cmd_ms"] = round(cmd_ms, 3)
    if verify:
        want_gen = int(resp.get("gen", 0)) if resp.get("committed") else None
        act = wait_for_config_commit(want_gen, host=host, port=port, timeout=min(timeout, 3.0))
        resp["gen"] = act["gen"]
        resp["applied_frame"] = act["applied_frame"]
        resp["activate_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        resp["verified"] = True
    return resp


@ps5_lock.session("hot_reset")
def hot_reset(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
              timeout: float = 15.0, verify: bool = True) -> dict:
    t0 = time.monotonic()
    _, text = debug_client.send_cmd(host, port, "hot_reset", timeout)
    resp = json.loads(text)
    resp["cmd_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    if verify:
        act = wait_for_config_commit(None, host=host, port=port, timeout=min(timeout, 3.0))
        resp["gen"] = act["gen"]
        resp["applied_frame"] = act["applied_frame"]
        resp["activate_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        resp["verified"] = True
    return resp


@ps5_lock.session("hot_unload")
def hot_unload(slot: str, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
               timeout: float = 15.0, verify: bool = True) -> dict:
    t0 = time.monotonic()
    _, text = debug_client.send_cmd(host, port, f"hot_unload {slot}", timeout)
    cmd_ms = (time.monotonic() - t0) * 1000.0
    resp = _parse_json_or_wrap(text)
    resp["cmd_ms"] = round(cmd_ms, 3)
    if verify:
        act = wait_for_activation(slot, expected_gen=0, host=host, port=port, timeout=min(timeout, 3.0))
        resp["gen"] = act["gen"]
        resp["applied_frame"] = act["applied_frame"]
        resp["activate_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        resp["verified"] = True
    return resp


@ps5_lock.session("hot_rollback")
def hot_rollback(target: str = "config", host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                 timeout: float = 15.0, verify: bool = True) -> dict:
    t0 = time.monotonic()
    _, text = debug_client.send_cmd(host, port, f"hot_rollback {target}", timeout)
    cmd_ms = (time.monotonic() - t0) * 1000.0
    resp = json.loads(text)
    resp["cmd_ms"] = round(cmd_ms, 3)
    if verify:
        if target in ("config", "all"):
            act = wait_for_config_commit(None, host=host, port=port, timeout=min(timeout, 3.0))
            resp["gen"] = act["gen"]
            resp["applied_frame"] = act["applied_frame"]
        if target != "config":
            mod_info = resp.get("module")
            if isinstance(mod_info, dict) and "target_gen" in mod_info:
                rb = verify_rollback(target, int(mod_info["target_gen"]), host=host, port=port,
                                     timeout=min(timeout, 3.0))
                resp["verified_module"] = rb
            elif target != "all":
                # Wait until pending clears if target_gen wasn't reported.
                deadline = time.monotonic() + min(timeout, 3.0)
                while True:
                    st = hot_status(host, port, timeout=min(timeout, 10.0))
                    m = _find_slot_entry(st, target)
                    if m.get("faulted", False):
                        raise RuntimeError(f"slot '{target}' faulted during rollback")
                    if not m.get("has_pending", False):
                        resp["verified_module"] = m
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out waiting for rollback of '{target}'")
                    time.sleep(0.005)
        resp["activate_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        resp["verified"] = True
    return resp


@ps5_lock.session("hot_restore_baseline")
def hot_restore_baseline(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                         timeout: float = 15.0, verify: bool = True) -> dict:
    """Atomically restore HotConfig defaults and unload all hot module slots, verifying clean baseline."""
    t0 = time.monotonic()
    try:
        _, text = debug_client.send_cmd(host, port, "hot_restore_baseline", timeout)
        resp = _parse_json_or_wrap(text)
    except RuntimeError as exc:
        if "unknown" not in str(exc).lower():
            raise
        # Fallback for older server binaries without hot_restore_baseline command.
        hot_reset(host=host, port=port, timeout=timeout, verify=False)
        st = hot_status(host, port, timeout=timeout)
        for mod in st.get("modules", []):
            if int(mod.get("gen", 0)) != 0 or mod.get("has_pending", False):
                debug_client.send_cmd(host, port, f"hot_unload {mod['slot']}", timeout)
        resp = {"ok": True, "fallback": True}

    resp["cmd_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    if verify:
        deadline = time.monotonic() + min(timeout, 4.0)
        last_st = None
        while True:
            st = hot_status(host, port, timeout=min(timeout, 10.0))
            last_st = st
            cfg_ok = int(st.get("config", {}).get("pending", 0)) == 0
            mods = st.get("modules", [])
            mods_ok = all(
                int(m.get("gen", 0)) == 0 and
                not bool(m.get("has_pending", False)) and
                not bool(m.get("faulted", False))
                for m in mods
            )
            if cfg_ok and mods_ok:
                resp["activate_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
                resp["verified"] = True
                resp["config_gen"] = int(st.get("config", {}).get("gen", 0))
                resp["applied_frame"] = int(st.get("config", {}).get("applied_frame", 0))
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out verifying hot_restore_baseline (last={last_st})")
            time.sleep(0.005)
    return resp


def hot_soft_restart(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 15.0) -> str:
    _, text = debug_client.send_cmd(host, port, "hot_soft_restart", timeout)
    return text.strip()


@ps5_lock.session("wait_for_soft_restart")
def wait_for_soft_restart(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                          timeout: float = 45.0, min_advances: int = 3) -> dict:
    """Trigger hot_soft_restart and wait until :6546 responds and presents advance cleanly."""
    pre_present = 0
    try:
        _, st_txt = debug_client.send_cmd(host, port, "status", 5.0)
        pre_present = int(json.loads(st_txt).get("present", 0))
    except Exception:
        pass

    t0 = time.monotonic()
    hot_soft_restart(host, port, timeout=10.0)
    time.sleep(0.35)

    deadline = t0 + timeout
    seen_reset = False
    last_present = None
    advances = 0
    while time.monotonic() < deadline:
        try:
            _, st_txt = debug_client.send_cmd(host, port, "status", 3.0)
            st = json.loads(st_txt)
            cur = int(st.get("present", 0))
            if pre_present > 20 and cur < pre_present:
                seen_reset = True
            if cur > 0 and (seen_reset or pre_present == 0 or (time.monotonic() - t0) > 1.5):
                if last_present is not None and cur > last_present:
                    advances += 1
                    if advances >= min_advances:
                        return {
                            "soft_restart_ms": round((time.monotonic() - t0) * 1000.0, 3),
                            "present": cur,
                            "pre_present": pre_present,
                            "seen_reset": seen_reset,
                        }
                last_present = cur
        except Exception:
            seen_reset = True
            last_present = None
            advances = 0
        time.sleep(0.1)
    raise TimeoutError(f"timed out after {timeout:.1f}s waiting for soft-restart recovery")


def hot_jit_invalidate(scope: str = "all", host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                       timeout: float = 15.0) -> str:
    _, text = debug_client.send_cmd(host, port, f"hot_jit_invalidate {scope}", timeout)
    return text.strip()


def hot_shader_invalidate(va: str, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                          timeout: float = 15.0) -> str:
    _, text = debug_client.send_cmd(host, port, f"hot_shader_invalidate {va}", timeout)
    return text.strip()


@ps5_lock.session("hot_load")
def hot_load(slot: str, src_or_obj: str, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
             target: str = "ps5", timeout: float = 30.0, verify: bool = True,
             verify_exec: bool = True, min_calls: int = 1, quiet: bool = False) -> dict:
    p = Path(src_or_obj)
    compile_ms = 0.0
    if p.suffix in (".cpp", ".cc", ".cxx", ".c"):
        obj, compile_ms = build_mod_timed(str(p), target=target, quiet=quiet)
    else:
        obj = p
    data = obj.read_bytes()
    if not data or len(data) > MAX_HOT_ELF_BYTES:
        raise RuntimeError(f"hot_load payload out of bounds: {len(data)} bytes")

    t_up = time.monotonic()
    _, text = debug_client.send_upload(host, port, f"hot_load {slot} {len(data)}", data, timeout)
    upload_ms = (time.monotonic() - t_up) * 1000.0
    resp = json.loads(text)
    resp["compile_ms"] = round(compile_ms, 3)
    resp["upload_ms"] = round(upload_ms, 3)

    if verify:
        expected_gen = int(resp.get("gen", 0))
        if expected_gen <= 0:
            raise RuntimeError(f"hot_load response missing positive gen: {resp}")
        act = wait_for_activation(slot, expected_gen, host=host, port=port, timeout=min(timeout, 3.0))
        resp["activate_ms"] = round((time.monotonic() - t_up) * 1000.0, 3)
        resp["applied_frame"] = act["applied_frame"]
        resp["verified_activation"] = True
        if verify_exec and min_calls > 0:
            ex = wait_for_execution(slot, expected_gen, min_calls=min_calls,
                                    host=host, port=port, timeout=min(timeout, 4.0))
            resp["first_exec_ms"] = round((time.monotonic() - t_up) * 1000.0, 3)
            resp["first_exec_frame"] = ex["first_exec_frame"]
            resp["invocations"] = ex["invocations"]
            resp["verified_execution"] = True
    return resp



def _parse_ftp_list_line(line: str):
    """Parse Unix-style `LIST` output into (is_dir, size_bytes, name)."""
    parts = line.split(None, 8)
    if len(parts) < 9:
        return None
    perms, _, _, _, sz_str, _, _, _, name = parts
    if name in (".", ".."):
        return None
    try:
        size = int(sz_str)
    except ValueError:
        size = 0
    return (perms.startswith("d"), size, name)


@ps5_lock.session("clear caches")
def hot_clear_caches(host: str = DEFAULT_HOST, ftp_port: int = 2121,
                     dry_run: bool = False, timeout: float = 15.0) -> dict:
    """Wipe persistent Mariachii shader/PSO/JIT/RomFS caches via FTP (LIST, never NLST).

    Strictly preserves /data/mariachii/save and /data/mariachii/config.ini.
    """
    rules = [
        ("/data/mariachii/spirv_cache", [
            "sw2_spirv_v6.bin",
            "sw2_spirv_v6.idx",
            "reads_*_v6.idx",
            "radv_pso*_v4.bin",
            "radv_pso*_v4.tmp",
        ]),
        ("/data/mariachii", [
            "jit_plan_*.idx",
            "romfs_cache_*.idx",
        ]),
    ]
    deleted = []
    deleted_bytes = 0
    preserved = {"config.ini": False, "save": False}
    errors = []
    with ftplib.FTP() as ftp:
        ftp.connect(host, ftp_port, timeout=timeout)
        ftp.login()
        for directory, patterns in rules:
            lines = []
            try:
                ftp.retrlines(f"LIST {directory}", lines.append)
            except ftplib.all_errors as exc:
                errors.append(f"LIST {directory}: {exc}")
                continue
            for line in lines:
                parsed = _parse_ftp_list_line(line)
                if parsed is None:
                    continue
                is_dir, size, name = parsed
                if directory == "/data/mariachii":
                    if name == "config.ini" and not is_dir:
                        preserved["config.ini"] = True
                    elif name == "save" and is_dir:
                        preserved["save"] = True
                if is_dir:
                    continue
                if name in ("config.ini", "save"):
                    continue
                if any(fnmatch.fnmatch(name, pat) for pat in patterns):
                    full_path = f"{directory}/{name}"
                    if not dry_run:
                        try:
                            resp = ftp.sendcmd(f"DELE {full_path}")
                            if not (resp.startswith("250") or resp.startswith("226")):
                                errors.append(f"DELE {full_path}: {resp}")
                                continue
                        except ftplib.all_errors as exc:
                            # PS5 FTP server replies '226 File deleted' on DELE (standard is 250).
                            if not str(exc).startswith("226"):
                                errors.append(f"DELE {full_path}: {exc}")
                                continue
                    deleted.append({"path": full_path, "bytes": size})
                    deleted_bytes += size
    return {
        "ok": len(errors) == 0,
        "dry_run": dry_run,
        "deleted_count": len(deleted),
        "deleted_mib": round(deleted_bytes / (1024.0 * 1024.0), 2),
        "deleted": deleted,
        "preserved": preserved,
        "errors": errors,
    }


def _safe_fetch_log_tail(host: str, port: int, lines: int = 200, timeout: float = 5.0) -> str:
    try:
        kind, text = debug_client.send_cmd(host, port, f"log_tail {int(lines)}", timeout=timeout)
        if kind == "text":
            return text
    except Exception:
        pass
    return ""


def diagnose_hot_report(report: dict, log_text: str = "") -> dict:
    """Run live_watch + dm_metrics bottleneck auto-diagnosis on a cold-report/status dict and optional log text."""
    try:
        import dm_metrics as _dm_mod
        import live_watch as _lw_mod
    except Exception as exc:
        return {"bottlenecks": [], "top_bottleneck": None, "summary": {}, "error": str(exc)}

    raw_lines = log_text.splitlines() if log_text else []
    records = _lw_mod.parse_prof_live_lines(raw_lines)
    dm_rows = []
    for raw_ln in raw_lines:
        try:
            dm_rows.extend(_dm_mod.records([raw_ln]))
        except ValueError:
            pass
    dm_input = dm_rows if dm_rows else report
    diag = _lw_mod.diagnose_live_bottlenecks(records, dm_metrics=dm_input)
    bns = list(diag.get("bottlenecks") or [])

    compile_stall = float(report.get("compile_stall_ms", 0.0))
    if compile_stall >= 50.0:
        sev = "critical" if compile_stall >= 500.0 else ("high" if compile_stall >= 150.0 else "medium")
        bns.append({
            "id": "cold_compile_stall",
            "category": "compile",
            "severity": sev,
            "score": round(min(120.0, 55.0 + compile_stall / 20.0), 2),
            "title": "Cold-cache shader/PSO compilation stall",
            "evidence": (
                f"compile_stall={compile_stall:.1f} ms "
                f"(sass_gfx={report.get('sass_gfx_ms', 0.0):.1f}ms/{report.get('sass_gfx_n', 0)}, "
                f"gpl_vs={report.get('gpl_vs_ms', 0.0):.1f}ms, gpl_fs={report.get('gpl_fs_ms', 0.0):.1f}ms, "
                f"aco_cs={report.get('aco_cs_ms', 0.0):.1f}ms, aco_mesh={report.get('aco_mesh_ms', 0.0):.1f}ms, "
                f"deferred={report.get('async_deferred_draws', 0)})"
            ),
            "knobs": ["pso_early_compile=1", "pso_zero_omission=1", "pso_tier0_fast=0", "spirv_prewarm=1"],
            "recommendation": "Check GPL/ACO compile split and keep pso_early_compile=1, spirv_prewarm=1, pso_tier0_fast=0.",
        })
    elif int(report.get("async_deferred_draws", 0)) > 0:
        deferred = int(report["async_deferred_draws"])
        bns.append({
            "id": "cold_async_deferred_draws",
            "category": "compile",
            "severity": "medium",
            "score": round(40.0 + min(30.0, deferred / 10.0), 2),
            "title": "Cold-cache async PSO deferred draws observed",
            "evidence": f"async_deferred_draws={deferred}, pso_compiles={report.get('pso_compiles', 0)}",
            "knobs": ["pso_async_promote_ms=0", "pso_early_compile=1"],
            "recommendation": "Verify visual stability while background ACO pipelines finish compiling.",
        })

    bns.sort(key=lambda b: (_lw_mod._sev_rank(b["severity"]), b["score"]), reverse=True)
    diag["bottlenecks"] = bns
    diag["top_bottleneck"] = bns[0] if bns else None
    summary = dict(diag.get("summary") or {})
    summary["critical_count"] = sum(1 for b in bns if b["severity"] == "critical")
    summary["high_count"] = sum(1 for b in bns if b["severity"] == "high")
    summary["medium_count"] = sum(1 for b in bns if b["severity"] == "medium")
    diag["summary"] = summary
    return diag


def diagnose_ab_phases(block_a: dict, block_b: dict, log_text: str = "") -> dict:
    """Auto-diagnose candidate phase B bottlenecks alongside any captured PROF_LIVE* log lines."""
    try:
        import dm_metrics as _dm_mod
        import live_watch as _lw_mod
    except Exception as exc:
        return {"bottlenecks": [], "top_bottleneck": None, "summary": {}, "error": str(exc)}

    raw_lines = log_text.splitlines() if log_text else []
    records = _lw_mod.parse_prof_live_lines(raw_lines)
    dm_rows = []
    for raw_ln in raw_lines:
        try:
            dm_rows.extend(_dm_mod.records([raw_ln]))
        except ValueError:
            pass
    dm_input = dm_rows if dm_rows else block_b
    diag = _lw_mod.diagnose_live_bottlenecks(records, dm_metrics=dm_input)
    bns = list(diag.get("bottlenecks") or [])

    # Flag timing-breakdown bottlenecks directly from MRFRAME1/frame_stats averages when PROF_LIVE lines are absent.
    parse_ms = float(block_b.get("parse_ms", 0.0))
    tex_ms = float(block_b.get("tex_ms", 0.0))
    rec_ms = float(block_b.get("rec_ms", 0.0))
    gpu_ms = float(block_b.get("gpu_busy_ms", block_b.get("gpu_ms", 0.0)))
    if not records.get("parse") and parse_ms >= 3.0:
        bns.append({
            "id": "ab_stage1_parse",
            "category": "parse",
            "severity": "high" if parse_ms >= 5.0 else "medium",
            "score": round(parse_ms * 10.0, 2),
            "title": "Candidate B Stage 1 parse_ms elevated",
            "evidence": f"parse_ms={parse_ms:.2f} (baseline A={block_a.get('parse_ms', 0.0):.2f} ms)",
            "knobs": ["stage1_early_prefix=1", "binding_plan_cache=1", "vtx_static=1"],
            "recommendation": "Capture PROF_LIVE_PARSE via `hot_lab.py diagnose` to isolate macro vs draw snapshot.",
        })
    if not records.get("tex") and tex_ms >= 3.5:
        bns.append({
            "id": "ab_tex_resolve",
            "category": "resolve",
            "severity": "high" if tex_ms >= 6.0 else "medium",
            "score": round(tex_ms * 10.0, 2),
            "title": "Candidate B texture/buffer resolve tex_ms elevated",
            "evidence": (
                f"tex_ms={tex_ms:.2f} (baseline A={block_a.get('tex_ms', 0.0):.2f} ms, "
                f"uploads={block_b.get('tex_uploads_total', 0)}, reuploads={block_b.get('tex_reuploads_total', 0)})"
            ),
            "knobs": ["readback_parallel=1", "binding_plan_cache=1", "defer_image_views=1"],
            "recommendation": "Capture PROF_LIVE_TEX via `hot_lab.py diagnose` to isolate psync/mcd vs serial fallback.",
        })
    if not records.get("prof_live") and gpu_ms >= 11.5:
        bns.append({
            "id": "ab_gpu_budget",
            "category": "gpu",
            "severity": "critical" if gpu_ms >= 15.0 else "high",
            "score": round(gpu_ms * 8.5, 2),
            "title": "Candidate B GPU busy time tight for Fat/Slim 1.45x budget",
            "evidence": f"gpu_busy_ms={gpu_ms:.2f} (fat_est={gpu_ms * 1.45:.2f} ms), rec_ms={rec_ms:.2f}",
            "knobs": ["probe_compute_sync=0", "pso_zero_omission=1"],
            "recommendation": "Inspect PROF_LIVE GPU spans under ps5-fat on.",
        })

    bns.sort(key=lambda b: (_lw_mod._sev_rank(b["severity"]), b["score"]), reverse=True)
    diag["bottlenecks"] = bns
    diag["top_bottleneck"] = bns[0] if bns else None
    summary = dict(diag.get("summary") or {})
    summary["critical_count"] = sum(1 for b in bns if b["severity"] == "critical")
    summary["high_count"] = sum(1 for b in bns if b["severity"] == "high")
    summary["medium_count"] = sum(1 for b in bns if b["severity"] == "medium")
    diag["summary"] = summary
    return diag


@ps5_lock.session("hot_cold_report")
def hot_cold_report(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 25.0) -> dict:
    """Fetch standardized Cold-Cache Fat/Slim Acceptance Gate compile + pacing telemetry."""
    _, fs_raw = debug_client.send_cmd(host, port, "frame_stats dump", timeout=timeout)
    fs = _parse_json_or_wrap(fs_raw.decode("utf-8", "replace") if isinstance(fs_raw, (bytes, bytearray)) else str(fs_raw))
    _, st_raw = debug_client.send_cmd(host, port, "status", timeout=timeout)
    st = _parse_json_or_wrap(st_raw.decode("utf-8", "replace") if isinstance(st_raw, (bytes, bytearray)) else str(st_raw))
    fat = hot_ps5_fat("status", host, port, timeout=timeout)
    report = {
        "sim_fat_active": bool(fat.get("active")),
        "sim_dm_ballast_actual_mib": int(fat.get("sim_dm_ballast_actual_mib", 0)),
        "sim_gpu_scale_pct": int(fat.get("sim_gpu_scale_pct", 100)),
        "frames": int(fs.get("frames", 0)),
        "avg_fps": float(fs.get("avg_fps", 0.0)),
        "avg_dt_ms": float(fs.get("avg_dt_ms", 0.0)),
        "p95_ms": float(fs.get("p95_ms", 0.0)),
        "p99_ms": float(fs.get("p99_ms", 0.0)),
        "drops": int(fs.get("drops", 0)),
        "hitch_gt33": int(fs.get("hitch_gt33", 0)),
        "hitch_gt50": int(fs.get("hitch_gt50", 0)),
        "dm_free_mib": int(st.get("dm_free_mib", 0)),
        "vram_mib": int(st.get("vram_mib", 0)),
        "compile_stall_ms": float(fs.get("compile_stall_ms", 0.0)),
        "sass_gfx_n": int(fs.get("sass_gfx_n", 0)),
        "sass_gfx_ms": float(fs.get("sass_gfx_ms", 0.0)),
        "sass_cs_n": int(fs.get("sass_cs_n", 0)),
        "sass_cs_ms": float(fs.get("sass_cs_ms", 0.0)),
        "gpl_vs_n": int(fs.get("gpl_vs_n", 0)),
        "gpl_vs_ms": float(fs.get("gpl_vs_ms", 0.0)),
        "gpl_fs_n": int(fs.get("gpl_fs_n", 0)),
        "gpl_fs_ms": float(fs.get("gpl_fs_ms", 0.0)),
        "gpl_link_n": int(fs.get("gpl_link_n", 0)),
        "gpl_link_ms": float(fs.get("gpl_link_ms", 0.0)),
        "aco_cs_n": int(fs.get("aco_cs_n", 0)),
        "aco_cs_ms": float(fs.get("aco_cs_ms", 0.0)),
        "aco_mesh_n": int(fs.get("aco_mesh_n", 0)),
        "aco_mesh_ms": float(fs.get("aco_mesh_ms", 0.0)),
        "async_deferred_draws": int(fs.get("async_deferred_draws", 0)),
        "pso_compiles": int(fs.get("pso_compiles", 0)),
        "jit_compiles": int(fs.get("jit_compiles", 0)),
        "gpu_ms": float(fs.get("gpu_ms", st.get("gpu_ms", 0.0))),
        "overlap_pct": float(fs.get("overlap_pct", 0.0)),
    }
    log_text = _safe_fetch_log_tail(host, port, lines=200, timeout=min(timeout, 5.0))
    diag = diagnose_hot_report(report, log_text=log_text)
    report["diagnosis"] = diag
    report["bottlenecks"] = diag.get("bottlenecks", [])
    return report


@ps5_lock.session("hot_ps5_fat")
def hot_ps5_fat(mode: str, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                dm_mib: int = PS5_FAT_DM_BALLAST_MIB, gpu_scale_pct: int = PS5_FAT_GPU_SCALE_PCT,
                timeout: float = 10.0) -> dict:
    """Toggle or inspect the dev-only PS5 Fat/Slim hardware simulator live (real DM ballast + GDDR6 GPU ballast)."""
    if mode == "status":
        st = hot_status(host, port, timeout=timeout)
        cfg = st.get("config", {}).get("params", {})
        tel = st.get("config", {}).get("telemetry", {})
        _live_raw = debug_client.send_cmd(host, port, "status", timeout=timeout)[1]
        live = _parse_json_or_wrap(_live_raw.decode("utf-8", "replace") if isinstance(_live_raw, (bytes, bytearray)) else str(_live_raw))
        return {
            "active": int(cfg.get("sim_dm_ballast_mib", 0)) > 0 or int(cfg.get("sim_gpu_scale_pct", 100)) > 100,
            "sim_dm_ballast_mib": int(cfg.get("sim_dm_ballast_mib", 0)),
            "sim_dm_ballast_actual_mib": int(tel.get("sim_dm_ballast_actual_mib", 0)),
            "sim_gpu_scale_pct": int(cfg.get("sim_gpu_scale_pct", 100)),
            "sim_gpu_ballast_copies": int(tel.get("sim_gpu_ballast_copies", 0)),
            "sim_gpu_ballast_actual_us": int(tel.get("sim_gpu_ballast_actual_us", 0)),
            "sim_gpu_ballast_target_us": int(tel.get("sim_gpu_ballast_target_us", 0)),
            "dm_free_mib": int(live.get("dm_free_mib", 0)),
            "gpu_ms": float(live.get("gpu_ms", 0.0)),
        }
    target_dm = int(dm_mib) if mode == "on" else 0
    target_gpu = int(gpu_scale_pct) if mode == "on" else 100
    res = hot_set(
        [f"sim_dm_ballast_mib={target_dm}", f"sim_gpu_scale_pct={target_gpu}"],
        host, port, verify=True,
    )
    deadline = time.monotonic() + timeout
    actual_dm = -1
    tel = {}
    while time.monotonic() < deadline:
        st = hot_status(host, port, timeout=timeout)
        tel = st.get("config", {}).get("telemetry", {})
        actual_dm = int(tel.get("sim_dm_ballast_actual_mib", 0))
        if target_dm == 0 and actual_dm == 0:
            break
        if target_dm > 0 and actual_dm >= max(0, target_dm - 64):
            break
        time.sleep(0.05)
    _live_raw = debug_client.send_cmd(host, port, "status", timeout=timeout)[1]
    live = _parse_json_or_wrap(_live_raw.decode("utf-8", "replace") if isinstance(_live_raw, (bytes, bytearray)) else str(_live_raw))
    return {
        "ok": bool(res.get("ok")),
        "mode": mode,
        "sim_dm_ballast_mib": target_dm,
        "sim_dm_ballast_actual_mib": actual_dm,
        "sim_gpu_scale_pct": target_gpu,
        "sim_gpu_ballast_copies": int(tel.get("sim_gpu_ballast_copies", 0)),
        "sim_gpu_ballast_actual_us": int(tel.get("sim_gpu_ballast_actual_us", 0)),
        "sim_gpu_ballast_target_us": int(tel.get("sim_gpu_ballast_target_us", 0)),
        "dm_free_mib": int(live.get("dm_free_mib", 0)),
        "gpu_ms": float(live.get("gpu_ms", 0.0)),
        "set_result": res,
    }


def _apply_fat_sim_if_requested(args, guard) -> dict:
    want_fat = bool(getattr(args, "ps5_fat", False))
    dm_mib = getattr(args, "sim_dm_mib", None)
    gpu_scale = getattr(args, "sim_gpu_scale", None)
    if not want_fat and dm_mib is None and gpu_scale is None:
        return {"enabled": False}
    eff_dm = PS5_FAT_DM_BALLAST_MIB if dm_mib is None else int(dm_mib)
    eff_gpu = PS5_FAT_GPU_SCALE_PCT if gpu_scale is None else int(gpu_scale)
    guard.mark_config_touched()
    sim = hot_ps5_fat("on", args.host, args.port, dm_mib=eff_dm, gpu_scale_pct=eff_gpu)
    print(f"[ps5-fat-sim] Active: DM ballast={sim['sim_dm_ballast_actual_mib']}/{eff_dm} MiB, "
          f"GPU scale={eff_gpu}%, dm_free={sim['dm_free_mib']} MiB, gpu_ms={sim['gpu_ms']:.2f}",
          flush=True)
    # Keep Fat/Slim simulation parameters preserved in guard's restore target for A2,
    # while guard.__exit__ restores the original pre-experiment baseline cleanly.
    return {"enabled": True, "dm_mib": eff_dm, "gpu_scale_pct": eff_gpu, "initial": sim}


import types as _types

try:
    from . import hot_lab_ab as _hot_lab_ab
except ImportError:
    import hot_lab_ab as _hot_lab_ab

_hot_lab_ab._bind_core(sys.modules[__name__])
for _k, _v in list(vars(_hot_lab_ab).items()):
    if not _k.startswith("__") and _k not in ("_CORE_MOD", "_bind_core", "_sync_from_core") and _k not in globals():
        globals()[_k] = _v


class _HotLabFacadeModule(_types.ModuleType):
    """Keep module-level monkeypatches synchronized with hot_lab_ab."""

    def __setattr__(self, name: str, value) -> None:
        super().__setattr__(name, value)
        if not name.startswith("__"):
            _hot_lab_ab._sync_from_core(name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if not name.startswith("__") and hasattr(_hot_lab_ab, name):
            delattr(_hot_lab_ab, name)


sys.modules[__name__].__class__ = _HotLabFacadeModule


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PS5_Mariachii Hot-Swap Lab (live config + ELF modules + flip-observer A/B/A)")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="print live HotConfig + hot module status JSON")

    sp_set = sub.add_parser("set", help="transactionally apply HotConfig k=v pairs")
    sp_set.add_argument("pairs", nargs="+", metavar="KEY=VAL")
    sp_set.add_argument("--no-verify", action="store_true", help="skip frame-boundary commit verification")

    sp_rst = sub.add_parser("reset", help="reset HotConfig to defaults")
    sp_rst.add_argument("--no-verify", action="store_true")

    sp_rb = sub.add_parser("rollback", help="roll back config, all, or a named module slot")
    sp_rb.add_argument("target", nargs="?", default="config")
    sp_rb.add_argument("--no-verify", action="store_true")

    sp_unl = sub.add_parser("unload", help="unload a hot module slot back to built-in default")
    sp_unl.add_argument("slot")
    sp_unl.add_argument("--no-verify", action="store_true")

    sp_base = sub.add_parser("restore-baseline", help="atomically restore HotConfig defaults and unload all hot modules")
    sp_base.add_argument("--no-verify", action="store_true")

    sp_sr = sub.add_parser("soft-restart", help="request a live soft restart (optionally wiping caches / engaging PS5 Fat/Slim)")
    sp_sr.add_argument("--cold-cache", action="store_true", help="wipe /data/mariachii shader/PSO/JIT/RomFS caches via FTP before restart")
    sp_sr.add_argument("--ps5-fat", action="store_true", help="engage PS5 Fat/Slim simulator (-2048 MiB DM + 145%% GPU) before restart")
    sp_sr.add_argument("--ftp-port", type=int, default=2121)

    sp_cc = sub.add_parser("clear-caches", help="wipe /data/mariachii shader/PSO/JIT/RomFS caches via FTP (preserves save/ & config.ini)")
    sp_cc.add_argument("--dry-run", action="store_true", help="list cache files that would be deleted without deleting")
    sp_cc.add_argument("--ftp-port", type=int, default=2121)

    sp_cr = sub.add_parser("cold-report", help="print Cold-Cache Fat/Slim Acceptance Gate compile & pacing telemetry JSON")
    sp_cr.add_argument("--timeout", type=float, default=25.0)

    sp_jit = sub.add_parser("jit-invalidate", help="invalidate live JIT cache (tier2 or all)")
    sp_jit.add_argument("scope", nargs="?", default="all", choices=["tier2", "all"])

    sp_sh = sub.add_parser("shader-invalidate", help="invalidate compiled shader by guest VA (hex)")
    sp_sh.add_argument("va")

    sp_bld = sub.add_parser("build-mod", help="compile a single hot-module .cpp into relocatable .o")
    sp_bld.add_argument("src")
    sp_bld.add_argument("--target", choices=["ps5", "host"], default="ps5")
    sp_bld.add_argument("--out", default="")

    sp_ld = sub.add_parser("load", help="compile (if .cpp) and live-load hot module into <slot>")
    sp_ld.add_argument("slot")
    sp_ld.add_argument("src_or_obj")
    sp_ld.add_argument("--target", choices=["ps5", "host"], default="ps5")
    sp_ld.add_argument("--no-verify", action="store_true", help="skip activation & live execution verification")
    sp_ld.add_argument("--no-exec-verify", action="store_true", help="verify activation only, not first live invocation")

    sp_fat = sub.add_parser("ps5-fat", help="toggle or inspect dev-only PS5 Fat/Slim hardware simulator (-2 GiB DM + 145%% GPU/BW load)")
    sp_fat.add_argument("mode", choices=["on", "off", "status"])
    sp_fat.add_argument("--dm-mib", type=int, default=PS5_FAT_DM_BALLAST_MIB)
    sp_fat.add_argument("--gpu-scale-pct", type=int, default=PS5_FAT_GPU_SCALE_PCT)

    sp_ab = sub.add_parser("ab", help="scientifically reliable flip-observer A/B or A/B/A benchmark with rollback")
    sp_ab.add_argument("--host", dest="ab_host", default=None)
    sp_ab.add_argument("--name", required=True)
    sp_ab.add_argument("--set", dest="set_pairs", action="append", default=[], metavar="KEY=VAL")
    sp_ab.add_argument("--mod", dest="mods", action="append", default=[], metavar="SLOT:FILE")
    sp_ab.add_argument("--target", choices=["ps5", "host"], default="ps5")
    sp_ab.add_argument("--ps5-fat", action="store_true", help="simulate Fat/Slim PS5 (-2048 MiB real DM + 145%% GDDR6/GPU load)")
    sp_ab.add_argument("--sim-dm-mib", type=int, default=None, help="override simulated DM ballast in MiB (0..4096)")
    sp_ab.add_argument("--sim-gpu-scale", type=int, default=None, help="override simulated GPU/BW scale pct (100..250)")
    sp_ab.add_argument("--loops", type=int, default=2)
    sp_ab.add_argument("--warmup-loops", type=int, default=1)
    sp_ab.add_argument("--input-script", default="", help="JSON or line-based BTN HOLD_MS LX,LY RX,RY script")
    sp_ab.add_argument("--checkpoint-restart", action="store_true", help="soft-restart + settle between phases")
    sp_ab.add_argument("--aba", action="store_true", help="run A1 -> B -> rollback -> A2 drift validation")
    sp_ab.add_argument("--keep-on-pass", action="store_true", help="re-apply B after passing --aba")
    sp_ab.add_argument("--max-aba-drift-ms", type=float, default=1.0)
    sp_ab.add_argument("--min-frames", type=int, default=180)
    sp_ab.add_argument("--max-scene-drift-pct", type=float, default=20.0)
    sp_ab.add_argument("--max-cold-pso", type=int, default=20)
    sp_ab.add_argument("--max-missed-delta", type=int, default=2)
    sp_ab.add_argument("--max-consec-misses", type=int, default=2)
    sp_ab.add_argument("--min-dm-mib", type=int, default=1200)
    sp_ab.add_argument("--max-mae", type=float, default=2.0)
    sp_ab.add_argument("--max-p99-regress-ms", type=float, default=1.5)
    sp_ab.add_argument("--allow-no-flip", action="store_true", help="allow synthetic runs without hardware flip data")
    sp_ab.add_argument("--preflight", action="store_true", help="run host CTest before live A/B")
    sp_ab.add_argument("--preflight-replay", action="store_true", help="run host CTest + Vulkan replay before live A/B")
    sp_ab.add_argument("--replay-mframe", default="", help="optional .mframe path for --preflight-replay")
    sp_ab.add_argument("--out-dir", default="/tmp/mariachii_hot_lab")

    sp_sw = sub.add_parser("sweep", help="automated live parameter sweep with flip-observer telemetry")
    sp_sw.add_argument("--host", dest="sw_host", default=None)
    sp_sw.add_argument("--name", required=True)
    sp_sw.add_argument("--param", required=True)
    sp_sw.add_argument("--values", required=True, help="comma-separated candidate values (e.g. 64,96,128)")
    sp_sw.add_argument("--ps5-fat", action="store_true", help="simulate Fat/Slim PS5 (-2048 MiB real DM + 145%% GDDR6/GPU load)")
    sp_sw.add_argument("--sim-dm-mib", type=int, default=None, help="override simulated DM ballast in MiB (0..4096)")
    sp_sw.add_argument("--sim-gpu-scale", type=int, default=None, help="override simulated GPU/BW scale pct (100..250)")
    sp_sw.add_argument("--loops", type=int, default=2)
    sp_sw.add_argument("--warmup-loops", type=int, default=1)
    sp_sw.add_argument("--input-script", default="")
    sp_sw.add_argument("--keep-best", action="store_true", help="keep the best passing value active after sweep")
    sp_sw.add_argument("--min-frames", type=int, default=180)
    sp_sw.add_argument("--max-scene-drift-pct", type=float, default=20.0)
    sp_sw.add_argument("--max-cold-pso", type=int, default=20)
    sp_sw.add_argument("--max-missed-delta", type=int, default=2)
    sp_sw.add_argument("--max-consec-misses", type=int, default=2)
    sp_sw.add_argument("--min-dm-mib", type=int, default=1200)
    sp_sw.add_argument("--max-mae", type=float, default=2.0)
    sp_sw.add_argument("--max-p99-regress-ms", type=float, default=1.5)
    sp_sw.add_argument("--allow-no-flip", action="store_true")
    sp_sw.add_argument("--out-dir", default="/tmp/mariachii_hot_lab")

    sp_bl = sub.add_parser("bench-latency", help="measure median/p95 command & full edit-to-exec hot-swap latencies")
    sp_bl.add_argument("--host", dest="bl_host", default=None)
    sp_bl.add_argument("--trials", type=int, default=5)
    sp_bl.add_argument("--mod", default="", metavar="SLOT:FILE", help="hot module slot:file.cpp for full edit->exec benchmark")
    sp_bl.add_argument("--set", dest="set_pair", default="", metavar="KEY=VAL", help="optional HotConfig pair for hot_set trials")
    sp_bl.add_argument("--target", choices=["ps5", "host"], default="ps5")
    sp_bl.add_argument("--include-soft-restart", action="store_true")
    sp_bl.add_argument("--out-dir", default="/tmp/mariachii_hot_lab")

    sp_mc = sub.add_parser("mcrash", help="pull /data/mariachii/latest.mcrash (TCP or exact FTP RETR) and optionally triage")
    sp_mc.add_argument("--out", default="/tmp/latest.mcrash")
    sp_mc.add_argument("--ftp-port", type=int, default=2121)
    sp_mc.add_argument("--triage", action="store_true", help="immediately run tools/mcrash_triage.py on the pulled bundle")

    sp_diag = sub.add_parser("diagnose", help="auto-diagnose live :6546 or offline PROF_LIVE*/DM bottlenecks")
    sp_diag.add_argument("--log", default="", help="offline log/klog path (or '-' for stdin)")
    sp_diag.add_argument("--tail", type=int, default=0, help="inspect only last N lines (default all for --log, 250 live)")
    sp_diag.add_argument("--json", action="store_true", help="emit JSON output")

    return p


def run_diagnose(args) -> int:
    if __package__:
        from . import live_watch as _lw_mod
    else:
        import live_watch as _lw_mod
    ns = argparse.Namespace(
        host=args.host,
        port=args.port,
        log=args.log,
        tail=args.tail,
        trigger_profile=False,
        json=args.json,
    )
    return _lw_mod.cmd_diagnose(ns)


def main(argv=None):
    p = build_arg_parser()
    args = p.parse_args(argv)
    if args.cmd in ("build-mod", "ab") or (args.cmd == "diagnose" and args.log):
        return _dispatch(args)
    with ps5_lock.session(f"hot_lab {args.cmd}"):
        return _dispatch(args)


def _dispatch(args):
    if args.cmd == "ab" and args.ab_host:
        args.host = args.ab_host
    elif args.cmd == "sweep" and args.sw_host:
        args.host = args.sw_host
    elif args.cmd == "bench-latency" and args.bl_host:
        args.host = args.bl_host

    if args.cmd == "status":
        print(json.dumps(hot_status(args.host, args.port), indent=2))
    elif args.cmd == "set":
        print(json.dumps(hot_set(args.pairs, args.host, args.port, verify=not args.no_verify), indent=2))
    elif args.cmd == "reset":
        print(json.dumps(hot_reset(args.host, args.port, verify=not args.no_verify), indent=2))
    elif args.cmd == "rollback":
        print(json.dumps(hot_rollback(args.target, args.host, args.port, verify=not args.no_verify), indent=2))
    elif args.cmd == "unload":
        print(json.dumps(hot_unload(args.slot, args.host, args.port, verify=not args.no_verify), indent=2))
    elif args.cmd == "restore-baseline":
        print(json.dumps(hot_restore_baseline(args.host, args.port, verify=not args.no_verify), indent=2))
    elif args.cmd == "soft-restart":
        out = {}
        if args.cold_cache:
            out["clear_caches"] = hot_clear_caches(args.host, ftp_port=args.ftp_port)
        if args.ps5_fat:
            out["ps5_fat"] = hot_ps5_fat("on", args.host, args.port)
        res = hot_soft_restart(args.host, args.port)
        if out:
            out["soft_restart"] = res
            print(json.dumps(out, indent=2))
        else:
            print(res)
    elif args.cmd == "clear-caches":
        print(json.dumps(hot_clear_caches(args.host, ftp_port=args.ftp_port, dry_run=args.dry_run), indent=2))
    elif args.cmd == "cold-report":
        print(json.dumps(hot_cold_report(args.host, args.port, timeout=args.timeout), indent=2))
    elif args.cmd == "jit-invalidate":
        print(hot_jit_invalidate(args.scope, args.host, args.port))
    elif args.cmd == "shader-invalidate":
        print(hot_shader_invalidate(args.va, args.host, args.port))
    elif args.cmd == "build-mod":
        build_mod(args.src, target=args.target, out_path=args.out)
    elif args.cmd == "load":
        res = hot_load(
            args.slot, args.src_or_obj, args.host, args.port, target=args.target,
            verify=not args.no_verify, verify_exec=not (args.no_verify or args.no_exec_verify),
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "ps5-fat":
        print(json.dumps(hot_ps5_fat(args.mode, args.host, args.port,
                                     dm_mib=args.dm_mib, gpu_scale_pct=args.gpu_scale_pct), indent=2))
    elif args.cmd == "ab":
        sys.exit(run_ab(args))
    elif args.cmd == "sweep":
        sys.exit(run_sweep(args))
    elif args.cmd == "bench-latency":
        sys.exit(run_bench_latency(args))
    elif args.cmd == "mcrash":
        dest = Path(args.out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pulled_via = ""
        try:
            kind, data = debug_client.send_cmd(args.host, args.port, "get_mcrash", timeout=8.0)
            if kind == "bin" and data:
                dest.write_bytes(data)
                pulled_via = f"TCP :{args.port}"
        except (OSError, RuntimeError):
            pass
        if not pulled_via:
            with ftplib.FTP() as ftp:
                ftp.connect(args.host, args.ftp_port, timeout=15.0)
                ftp.login()
                buf = io.BytesIO()
                ftp.retrbinary("RETR /data/mariachii/latest.mcrash", buf.write)
                data = buf.getvalue()
                if not data:
                    raise RuntimeError("empty /data/mariachii/latest.mcrash")
                dest.write_bytes(data)
                pulled_via = f"FTP :{args.ftp_port}"
        print(f"Pulled {dest} ({dest.stat().st_size} bytes via {pulled_via})")
        if args.triage:
            triage = TOOLS_DIR / "mcrash_triage.py"
            subprocess.run([sys.executable, "-B", str(triage), str(dest)], check=False)
    elif args.cmd == "diagnose":
        sys.exit(run_diagnose(args))


if __name__ == "__main__":
    main()
