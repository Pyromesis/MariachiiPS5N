#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Layer 6 Offline Boot-to-Title Regression Gate (6A .mboot + 6B boot_transition + 6C PS5_Mesa ACO)."""
from __future__ import annotations

import argparse
import datetime
import fcntl
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

if __package__:
    from . import ps5_lock
    from . import qa_provenance
else:
    import ps5_lock
    import qa_provenance

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QA_DIR = Path(os.environ.get("MARIACHII_QA_DIR", os.path.expanduser("~/.local/share/mariachii-qa")))
DEFAULT_MBOOT_BANK = DEFAULT_QA_DIR / "mboot_bank"
DEFAULT_MFRAME_BANK = DEFAULT_QA_DIR / "mframe_bank"
DEFAULT_SHADER_CORPUS = DEFAULT_QA_DIR / "shader_corpus"
DEFAULT_BOOT_TRACE_BIN = REPO_ROOT / "build-host" / "mariachii-boot-trace"
DEFAULT_ACO_CHECK_BIN = REPO_ROOT / "build-host" / "mariachii-aco-check"
DEBUG_CLIENT_PY = REPO_ROOT / "tools" / "debug_client.py"
MFRAME_BANK_PY = REPO_ROOT / "tools" / "mframe_bank.py"
SHADER_CORPUS_PY = REPO_ROOT / "tools" / "shader_corpus.py"
HEAVY_LOCK_PATH = Path("/tmp/mariachii_heavy.lock")
MIN_MEM_AVAILABLE_MIB = 6000

GPU1_VK_ENV = {
    "VK_LOADER_LAYERS_DISABLE": "VK_LAYER_DUAL3080_offload",
    "MESA_VK_DEVICE_SELECT": "pci:0000:2e:00.0",
    "VK_INSTANCE_LAYERS": "VK_LAYER_KHRONOS_validation",
}

ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def current_git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=12", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def mem_available_mib() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fp:
            for line in fp:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=2, sort_keys=True)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def ensure_mboot_bank(bank: Path) -> Path:
    (bank / "traces").mkdir(mode=0o700, parents=True, exist_ok=True)
    (bank / "reports").mkdir(mode=0o700, parents=True, exist_ok=True)
    mpath = bank / "manifest.json"
    if not mpath.exists():
        atomic_write_json(mpath, {"version": 1, "updated_utc": utc_now_iso(), "entries": {}})
    return mpath


def load_manifest(bank: Path) -> dict[str, Any]:
    mpath = ensure_mboot_bank(bank)
    with open(mpath, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    if not isinstance(data, dict) or "entries" not in data:
        raise ValueError(f"invalid manifest: {mpath}")
    return data


def save_manifest(bank: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_utc"] = utc_now_iso()
    atomic_write_json(bank / "manifest.json", manifest)


def validate_entry_id(entry_id: str) -> None:
    if not ENTRY_ID_RE.fullmatch(entry_id):
        raise ValueError(f"invalid entry id {entry_id!r} (allowed: [A-Za-z0-9_.-], max 96 chars)")


def validate_mboot_trace(boot_trace_bin: Path, trace_path: Path) -> dict[str, Any]:
    if not boot_trace_bin.is_file():
        raise FileNotFoundError(f"missing Layer 6A binary: {boot_trace_bin}")
    proc = subprocess.run(
        [str(boot_trace_bin), "--trace", str(trace_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if not proc.stdout.strip():
        raise RuntimeError(f"mariachii-boot-trace produced no JSON (rc={proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    results = payload.get("results") or []
    if proc.returncode != 0 or not results or results[0].get("status") != "PASS":
        err = results[0].get("error", proc.stderr.strip()) if results else proc.stderr.strip()
        raise RuntimeError(f"trace validation failed: {err}")
    return results[0]


def cmd_init(args: argparse.Namespace) -> int:
    bank = Path(args.bank)
    ensure_mboot_bank(bank)
    print(f"Initialized Layer 6 .mboot bank at {bank}")
    return 0


def add_trace_to_bank(bank: Path, src: Path, entry_id: str, engine: str, boot_trace_bin: Path, force: bool) -> int:
    validate_entry_id(entry_id)
    if not src.is_file():
        print(f"ERROR: trace file not found: {src}", file=sys.stderr)
        return 1
    manifest = load_manifest(bank)
    if entry_id in manifest["entries"] and not force:
        print(f"ERROR: entry {entry_id!r} already exists (pass --force to replace)", file=sys.stderr)
        return 1

    res = validate_mboot_trace(boot_trace_bin, src)
    ext = ".mboot.zst" if src.name.endswith(".zst") else ".mboot"
    rel = f"traces/{entry_id}{ext}"
    dst = bank / rel
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copyfile(src, tmp)
    os.chmod(tmp, 0o600)
    os.replace(tmp, dst)
    # Remove alternate extension if replacing with --force.
    alt = bank / f"traces/{entry_id}{'.mboot' if ext == '.mboot.zst' else '.mboot.zst'}"
    if alt.exists() and alt != dst:
        alt.unlink(missing_ok=True)

    digest = sha256_file(dst)
    manifest["entries"][entry_id] = {
        "id": entry_id,
        "trace": rel,
        "engine": engine.strip() or "unknown",
        "size_bytes": dst.stat().st_size,
        "sha256": digest,
        "events": int(res.get("events", 0)),
        "gpfifo_checks": int(res.get("gpfifo_checks", 0)),
        "presents": int(res.get("presents", 0)),
        "replay_ms": round(float(res.get("elapsed_ms", 0.0)), 3),
        "build_rev": current_git_rev(),
        "added_utc": utc_now_iso(),
    }
    save_manifest(bank, manifest)
    print(
        f"ADDED {entry_id}: engine={engine or 'unknown'} events={res.get('events', 0)} "
        f"gpfifo={res.get('gpfifo_checks', 0)} presents={res.get('presents', 0)} "
        f"size={dst.stat().st_size}B replay={res.get('elapsed_ms', 0.0):.2f}ms sha256={digest[:12]}"
    )
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    try:
        return add_trace_to_bank(
            bank=Path(args.bank),
            src=Path(args.trace),
            entry_id=args.id,
            engine=args.engine,
            boot_trace_bin=Path(args.boot_trace_bin),
            force=bool(args.force),
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def cmd_capture(args: argparse.Namespace) -> int:
    bank = Path(args.bank)
    ensure_mboot_bank(bank)
    try:
        validate_entry_id(args.id)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(dir=bank / "traces", prefix=".cap_") as td:
        tmp_trace = Path(td) / f"{args.id}.mboot.zst"
        cmd = [
            sys.executable,
            "-B",
            str(DEBUG_CLIENT_PY),
            *(["--host", args.host] if args.host else []),
            "--port",
            str(args.port),
            "capture_mboot",
            "--out",
            str(tmp_trace),
        ]
        with ps5_lock.session("layer6 mboot capture"):
            proc = subprocess.run(cmd, check=False, **ps5_lock.child_kwargs())
        if proc.returncode != 0:
            print(f"ERROR: capture_mboot failed with exit {proc.returncode}", file=sys.stderr)
            return proc.returncode or 1
        try:
            return add_trace_to_bank(
                bank=bank,
                src=tmp_trace,
                entry_id=args.id,
                engine=args.engine,
                boot_trace_bin=Path(args.boot_trace_bin),
                force=bool(args.force),
            )
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1


class NoCoverage(ValueError):
    """There is no inventory for this selection. A partial inventory is an error."""


def read_inventory(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise NoCoverage(f"missing {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "entries" not in data:
        raise ValueError(f"invalid inventory: {path}")
    return data


def require_asset(path: Path) -> None:
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"missing or empty asset: {path}")


def check_replays(report: dict[str, Any], ids: set[str]) -> None:
    results = report["results"]
    if (report["total"] != len(ids) or len(results) != len(ids)
            or {r["id"] for r in results} != ids
            or report["passed"] != sum(r["status"] == "PASS" for r in results)
            or report["failed"] != len(ids) - report["passed"]):
        raise ValueError("replay results do not match the selected inventory")


def run_report(cmd: list[str], path: Path, env: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    # A worker crash or early exit must never reuse a previous green report.
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        output = Path(work) / path.name
        proc = subprocess.run([*cmd, "--json-out", str(output)], env=env, capture_output=True, text=True)
        if not output.is_file():
            detail = (proc.stderr.strip() or proc.stdout.strip())[-200:]
            raise ValueError(f"missing report (rc={proc.returncode}): {detail}")
        data = json.loads(output.read_text(encoding="utf-8"))
    atomic_write_json(path, data)
    return proc.returncode, data


def summarize_hid_defaults(rows: list[dict[str, Any]]) -> dict[str, Any]:
    calls = overflow = affected = 0
    routes: dict[tuple[bool, int, int], dict[str, Any]] = {}
    for row in rows:
        info = row["hid_defaults"]
        entries = info["entries"]
        dropped = info["overflow_calls"]
        if dropped < 0 or info["calls"] != dropped + sum(e["calls"] for e in entries):
            raise ValueError(f"inconsistent HID default accounting: {row['id']}")
        calls += info["calls"]
        overflow += dropped
        affected += int(info["calls"] > 0)
        for entry in entries:
            key = (entry["domain"], entry["object_kind"], entry["command"])
            if key not in routes and len(routes) >= 64:
                overflow += entry["calls"]
                continue
            item = routes.setdefault(key, {"domain": key[0], "object_kind": key[1], "command": key[2],
                                           "calls": 0, "traces": 0})
            item["calls"] += entry["calls"]
            item["traces"] += 1
    return {"calls": calls, "overflow_calls": overflow, "affected_traces": affected,
            "entries": sorted(routes.values(), key=lambda item: -item["calls"])}


def run_6a(bank: Path, boot_trace_bin: Path, filter_glob: str) -> dict[str, Any]:
    t0 = time.monotonic()
    entries = read_inventory(bank / "manifest.json")["entries"]
    if not isinstance(entries, dict):
        raise ValueError("invalid trace inventory")
    ids = {key for key in entries if not filter_glob or fnmatch.fnmatchcase(key, filter_glob)}
    if not ids:
        raise NoCoverage("no matching boot traces")
    for key in sorted(ids):
        validate_entry_id(key)
        entry = entries[key]
        if entry["trace"] not in (f"traces/{key}.mboot", f"traces/{key}.mboot.zst"):
            raise ValueError(f"invalid trace path for {key}")
        path = bank / entry["trace"]
        require_asset(path)
        if path.stat().st_size != entry["size_bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"trace differs from inventory: {key}")
    if not boot_trace_bin.is_file():
        return {"gate": "6A (.mboot)", "status": "FAIL", "passed": 0, "total": 0,
                "elapsed_s": 0.0, "detail": f"missing binary {boot_trace_bin}"}

    # Always run synthetic self-tests + all banked traces.
    st_proc = subprocess.run([str(boot_trace_bin), "--self-test"], capture_output=True, text=True, check=False)
    if st_proc.returncode != 0:
        return {"gate": "6A (.mboot)", "status": "FAIL", "passed": 0, "total": 0,
                "elapsed_s": round(time.monotonic() - t0, 3),
                "detail": "self-test failed: " + (st_proc.stderr.strip() or st_proc.stdout.strip())[-200:]}

    cmd = [str(boot_trace_bin), "--bank", str(bank), "--json"]
    if filter_glob:
        cmd.extend(["--filter", filter_glob])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = round(time.monotonic() - t0, 3)
    try:
        data = json.loads(proc.stdout)
    except Exception:
        return {"gate": "6A (.mboot)", "status": "FAIL", "passed": 0, "total": 0,
                "elapsed_s": elapsed, "detail": f"invalid JSON output (rc={proc.returncode})"}

    total = int(data.get("total", 0))
    passed = int(data.get("passed", 0))
    failed = int(data.get("failed", 0))
    atomic_write_json(bank / "reports" / "layer6a_report.json", data)
    check_replays(data, ids)
    defaults = summarize_hid_defaults(data["results"])
    reasons = ("unresolved_audio", "unresolved_storage", "untracked_closes",
               "hid_transfer_waived", "hid_buffer_waived")
    coverage = dict.fromkeys(("checked", "waived", "hid_style_checks", *reasons), 0)
    for row in data["results"]:
        if row["status"] == "PASS" and (row["events"] != entries[row["id"]]["events"]
                                        or row["checked"] <= 0 or row["waived"] < 0
                                        or row["checked"] + row["waived"] != row["events"]
                                        or row["waived"] != sum(row.get(k, 0) for k in reasons)):
            raise ValueError(f"incomplete event coverage: {row['id']}")
        for key in coverage:
            coverage[key] += row.get(key, 0)
    failed_items = [
        f"{r['id']}(ev={r.get('fail_event')}): {r.get('error', '')}"
        for r in data.get("results", [])
        if r.get("status") != "PASS"
    ]
    detail = (f"self-test OK, {passed}/{total} traces, {coverage['checked']} checked events, "
              f"{coverage['waived']} waived, {coverage['hid_style_checks']} style checks, "
              f"{defaults['calls']} unclassified HID calls ({defaults['overflow_calls']} overflow)")
    if failed_items:
        detail += " | " + "; ".join(failed_items[:4])
    return {
        "gate": "6A (.mboot)",
        "coverage": coverage,
        "hid_defaults": defaults,
        "status": "PASS" if (proc.returncode == 0 and failed == 0) else "FAIL",
        "passed": passed,
        "total": total,
        "failed": failed,
        "elapsed_s": elapsed,
        "detail": detail,
        "report": str(bank / "reports" / "layer6a_report.json"),
    }


def run_6b(mboot_bank: Path, mframe_bank: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    rep_path = mboot_bank / "reports" / "layer6b_report.json"
    entries = read_inventory(mframe_bank / "manifest.json")["entries"]
    if not isinstance(entries, dict):
        raise ValueError("invalid transition inventory")
    ids = {key for key, e in entries.items() if "boot_transition" in e.get("tags", [])}
    if not ids:
        raise NoCoverage("no boot_transition sequences")
    for key in sorted(ids):
        entry = entries[key]
        refs = entry.get("seq_goldens")
        # Transitions need at least two frames. The MSEQ01 reader accepts up to 64.
        if entry.get("is_mseq") is not True or not isinstance(refs, list) or not 2 <= len(refs) <= 64:
            raise ValueError(f"invalid transition sequence or frame references: {key}")
        for name in [entry["mframe"], entry["golden_png"], *refs]:
            require_asset(mframe_bank / name)

    env = dict(os.environ)
    env.update(GPU1_VK_ENV)
    cmd = [
        sys.executable, "-B", str(MFRAME_BANK_PY), "run",
        "--bank", str(mframe_bank),
        "--tag", "boot_transition",
        "--jobs", "1",
        "--from-stage1-if-present",
        "--repeat-live", "2",
    ]
    rc, rep = run_report(cmd, rep_path, env)
    elapsed = round(time.monotonic() - t0, 3)

    check_replays(rep, ids)
    for row in rep["results"]:
        if row["status"] != "PASS":
            continue
        n = len(entries[row["id"]]["seq_goldens"])
        counts = (rep.get("repeat_live"), row.get("seq_frames"), row.get("runs"),
                  row.get("repeat_passes"), row.get("repeat_live_comparisons"))
        maxima = row.get("repeat_live_frame_max")
        if (row.get("is_mseq") is not True or any(type(v) is not int for v in counts)
                or counts != (2, n, 2 * n, 2, n)
                or not isinstance(maxima, list) or len(maxima) != n
                or any(not isinstance(m, dict) or type(m.get("frame_num")) is not int
                       or not 0 <= m["frame_num"] < 2**64 for m in maxima)
                or len({m["frame_num"] for m in maxima}) != n):
            raise ValueError(f"incomplete transition replay coverage: {row['id']}")
    total, passed, failed = rep["total"], rep["passed"], rep["failed"]
    failed_ids = [r["id"] for r in rep["results"] if r["status"] != "PASS"]
    detail = f"{passed}/{total} boot_transition .mseq"
    if failed_ids:
        detail += " | failed=" + ",".join(failed_ids[:4])
    return {
        "gate": "6B (boot_transition)",
        "status": "PASS" if (rc == 0 and failed == 0) else "FAIL",
        "passed": passed,
        "total": total,
        "failed": failed,
        "elapsed_s": elapsed,
        "detail": detail,
        "report": str(rep_path),
    }


def shader_inventory(corpus_dir: Path, stage: str, origin_filter: str) -> tuple[int, set[str]]:
    index = read_inventory(corpus_dir / "index.json")
    entries = index["entries"]
    if not isinstance(entries, list) or len(entries) != index["shader_count"]:
        raise ValueError("shader inventory count mismatch")
    if not entries:
        raise NoCoverage("empty shader inventory")

    # The native sweep enumerates metadata and deduplicates linked graphics
    # stages. Validate the input files before that can hide an omitted shader.
    hashes: set[str] = set()
    blobs = corpus_dir / "blobs"
    selected = 0
    targets: set[str] = set()
    bundles: set[tuple[str, ...]] = set()
    # RunCorpusAcoSweep chooses the first hash in sorted order for each linked bundle.
    for entry in sorted(entries, key=lambda e: e["hash"]):
        key = entry["hash"]
        if not re.fullmatch(r"[0-9a-fA-F]{64}", key) or key in hashes:
            raise ValueError(f"invalid or duplicate shader hash: {key}")
        hashes.add(key)
        blob = blobs / f"{key}.bin"
        require_asset(blob)
        if blob.stat().st_size != entry["code_size"]:
            raise ValueError(f"wrong shader size: {key}")
        meta = blobs / f"{key}.meta"
        if not meta.exists():
            meta = blobs / f"{key}.meta.json"
        require_asset(meta)
        record = json.loads(meta.read_text(encoding="utf-8"))
        if not record.get("stage") or any(entry[k] != record[k] for k in ("hash", "code_size", "stage")):
            raise ValueError(f"shader metadata mismatch: {key}")
        kind = record["stage"]
        if stage != "all" and kind != stage:
            continue
        if origin_filter and origin_filter not in record.get("origin", "") and not any(
                origin_filter in name for name in record.get("origins", [])):
            continue
        selected += 1
        if stage == "all" and kind in ("vs", "gs", "fs"):
            bundle = tuple(key if kind == part else record.get("pair_" + part, "")
                           for part in ("vs", "gs", "fs"))
            if bundle[0] and bundle[2]:
                if bundle in bundles:
                    continue
                bundles.add(bundle)
        targets.add(key)
    return selected, targets


def run_6c(mboot_bank: Path, corpus_dir: Path, aco_bin: Path, jobs: int,
           stage: str, origin_filter: str, update_baseline: bool, strict: bool,
           validate_aco_ir: bool, no_cache: bool) -> dict[str, Any]:
    t0 = time.monotonic()
    rep_path = mboot_bank / "reports" / "layer6c_report.json"
    selected, targets = shader_inventory(corpus_dir, stage, origin_filter)
    baseline = corpus_dir / "aco_baseline.json"
    required: set[str] = set()
    if stage == "all" and not origin_filter and baseline.is_file():
        required = set(json.loads(baseline.read_text(encoding="utf-8"))["ok_hashes"])
        if not required <= targets:
            raise ValueError(f"{len(required - targets)} baseline shaders absent from sweep targets")
    if not aco_bin.is_file():
        return {"gate": "6C (PS5_Mesa ACO)", "status": "FAIL", "passed": 0, "total": 0,
                "failed": 1, "elapsed_s": 0.0, "detail": f"missing binary {aco_bin}"}

    # Always verify unit self-test (static hang checks + live PS5_Mesa RADV/ACO compile).
    st_proc = subprocess.run([str(aco_bin), "--self-test"], capture_output=True, text=True, check=False)
    if st_proc.returncode != 0:
        return {"gate": "6C (PS5_Mesa ACO)", "status": "FAIL", "passed": 0, "total": 0,
                "failed": 1, "elapsed_s": round(time.monotonic() - t0, 3),
                "detail": "self-test failed: " + (st_proc.stderr.strip() or st_proc.stdout.strip())[-200:]}

    cmd = [
        sys.executable, "-B", str(SHADER_CORPUS_PY),
        "--corpus", str(corpus_dir),
        "--aco-bin", str(aco_bin),
        "sweep", "--aco-gfx1030",
        "--stage", stage,
        "--jobs", str(jobs),
    ]
    if origin_filter:
        cmd.extend(["--origin-filter", origin_filter])
    if validate_aco_ir:
        cmd.append("--validate-aco-ir")
    if no_cache:
        cmd.append("--no-cache")
    if strict:
        cmd.append("--strict")
    rc, rep = run_report(cmd, rep_path)
    elapsed = round(time.monotonic() - t0, 3)

    total, passed = rep["total"], rep["passed"]
    failures = [rep[k] for k in ("compile_fail", "spirv_val_fail", "hazard_fail", "aco_fail")]
    if (any(type(n) is not int or n < 0 for n in (rep["selected_inputs"], total, passed, *failures))
            or rep["stage_filter"] != stage or rep["selected_inputs"] != selected
            or total != len(targets) or not passed or passed + sum(failures) != total):
        raise ValueError(f"invalid shader sweep totals (expected {selected} inputs, {len(targets)} targets)")
    ok = set(rep["ok_hashes"])
    if (len(rep["ok_hashes"]) != passed or len(rep["failed_hashes"]) != total - passed
            or ok | set(rep["failed_hashes"]) != targets):
        raise ValueError("shader results do not cover the requested targets exactly once")
    regressions = rep["regressions"]
    if not required <= ok and not regressions:
        raise ValueError(f"{len(required - ok)} previously passing shaders missing from sweep")
    cache_hits = rep.get("cache_hits", 0)
    fresh_compiles = rep.get("fresh_compiles", 0)
    missing_peer = rep.get("missing_vertex_peer", 0)
    translate_fail = rep.get("translate_fail", 0)
    aco_fail = rep.get("aco_fail", 0)
    hazard_fail = rep.get("hazard_fail", 0)
    max_vgpr = rep.get("max_vgprs", 0)
    max_scratch = rep.get("max_scratch_bytes", 0)
    success = rc == 0 and not regressions
    if success and update_baseline:
        atomic_write_json(baseline, rep)

    detail = (f"{passed}/{total} shaders (inputs={selected}, cache={cache_hits}, fresh={fresh_compiles}, "
              f"missing_peer={missing_peer}, xlate_fail={translate_fail}, "
              f"aco_fail={aco_fail}, hazard={hazard_fail}, "
              f"max_vgpr={max_vgpr}, max_scratch={max_scratch}B, reg={len(regressions)})")
    return {
        "gate": "6C (PS5_Mesa ACO)",
        "status": "PASS" if success else "FAIL",
        "passed": passed,
        "total": total,
        "failed": len(regressions) if regressions else (aco_fail + hazard_fail if rc != 0 else 0),
        "elapsed_s": elapsed,
        "detail": detail,
        "report": str(rep_path),
    }


def overall_status(rows: list[dict[str, Any]]) -> str:
    if any(r["status"] == "FAIL" for r in rows):
        return "FAIL"
    return "PASS" if rows and all(r["status"] == "PASS" for r in rows) else "No coverage"


def format_summary_table(rows: list[dict[str, Any]], total_s: float) -> str:
    headers = ("SUB-GATE", "STATUS", "PASS/TOTAL", "TIME_S", "DETAIL")
    table = [
        (r["gate"], r["status"], f"{r['passed']}/{r['total']}", f"{r['elapsed_s']:.2f}s", r["detail"])
        for r in rows
    ]
    widths = [max(len(h), *(len(row[i]) for row in table)) for i, h in enumerate(headers)]
    fmt = lambda cols: " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols))
    sep = "-+-".join("-" * w for w in widths)
    overall = overall_status(rows)
    lines = [fmt(headers), sep, *(fmt(row) for row in table), sep,
             f"Layer 6 Overall: {overall} ({total_s:.2f}s total, rev={current_git_rev()})"]
    return "\n".join(lines)


def cmd_run(args: argparse.Namespace) -> int:
    if args.update_aco_baseline and (args.stage != "all" or args.origin_filter or args.allow_empty):
        print("ERROR: updating the ACO baseline requires an unfiltered sweep with full coverage", file=sys.stderr)
        return 1

    bank = Path(args.bank)
    (bank / "reports").mkdir(mode=0o700, parents=True, exist_ok=True)
    scope_parts: list[str] = []
    if args.only:
        scope_parts.append(f"only:{args.only}")
    if args.filter:
        scope_parts.append(f"filter:{args.filter}")
    if args.stage != "all":
        scope_parts.append(f"stage:{args.stage}")
    if args.origin_filter:
        scope_parts.append(f"origin:{args.origin_filter}")
    selection_scope = ";".join(scope_parts) if scope_parts else "full"
    is_full_run = (not args.only) and (not args.filter) and (args.stage == "all") and (not args.origin_filter)
    boot_trace_bin = Path(args.boot_trace_bin)
    aco_bin = Path(args.aco_bin)
    aco_sha_pre = qa_provenance.sha256_file(aco_bin)
    prov = qa_provenance.collect_provenance(
        REPO_ROOT,
        boot_trace_bin,
        selection_scope=selection_scope,
        cache_mode="no-cache" if args.no_aco_cache else "default",
        extra={
            "aco_bin": aco_bin.name,
            "aco_sha256_pre": aco_sha_pre,
        },
    )
    t_all = time.monotonic()
    rows: list[dict[str, Any]] = []
    gates = {
        "6A (.mboot)": lambda: run_6a(bank, Path(args.boot_trace_bin), args.filter),
        "6B (boot_transition)": lambda: run_6b(bank, Path(args.mframe_bank)),
        "6C (PS5_Mesa ACO)": lambda: run_6c(bank, Path(args.corpus), Path(args.aco_bin), args.jobs,
                                             args.stage, args.origin_filter, args.update_aco_baseline,
                                             args.strict_aco, args.validate_aco_ir, args.no_aco_cache),
    }
    with open(HEAVY_LOCK_PATH, "a+", encoding="utf-8") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        for label, run in gates.items():
            if args.only and label[:2].lower() != args.only:
                continue
            start = time.monotonic()
            try:
                avail = mem_available_mib()
                if avail < MIN_MEM_AVAILABLE_MIB:
                    raise ValueError(f"MemAvailable={avail} MiB < {MIN_MEM_AVAILABLE_MIB} MiB guardrail")
                row = run()
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                empty = isinstance(exc, NoCoverage) and args.allow_empty
                row = {"gate": label, "status": "No coverage" if empty else "FAIL",
                       "passed": 0, "total": 0, "failed": 0 if empty else 1,
                       "elapsed_s": round(time.monotonic() - start, 3), "detail": str(exc)}
            rows.append(row)
            if row["status"] == "FAIL" and not args.keep_going:
                break

    total_s = round(time.monotonic() - t_all, 3)
    overall = overall_status(rows)
    qa_provenance.finalize_provenance(prov, boot_trace_bin)
    aco_sha_post = qa_provenance.sha256_file(aco_bin)
    prov["aco_sha256_post"] = aco_sha_post
    if aco_sha_pre and aco_sha_post and aco_sha_pre != aco_sha_post:
        prov["binary_changed"] = True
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
        "version": 1,
        "timestamp": utc_now_iso(),
        "git_rev": current_git_rev(),
        "provenance": prov,
        "selection_scope": selection_scope,
        "status": overall,
        "elapsed_s": total_s,
        "subgates": rows,
    }
    cmp_res = qa_provenance.compare_runs(
        prev_report,
        report,
        items_key="subgates",
        id_key="gate",
        status_key="status",
    )
    report["comparison"] = cmp_res
    imm_path, conv_path = qa_provenance.write_scoped_report(
        bank / "reports",
        "boot_gate",
        report,
        scope=selection_scope,
        is_full=is_full_run,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_summary_table(rows, total_s))
        print(f"Report: {conv_path} | immutable={imm_path}")
        print(qa_provenance.format_comparison_summary(cmp_res))
    return 1 if overall == "FAIL" else 0


def cmd_status(args: argparse.Namespace) -> int:
    bank = Path(args.bank)
    mframe_bank = Path(args.mframe_bank)
    corpus_dir = Path(args.corpus)

    mboot_entries: dict[str, Any] = {}
    if (bank / "manifest.json").is_file():
        mboot_entries = json.loads((bank / "manifest.json").read_text(encoding="utf-8")).get("entries", {})
    engines: dict[str, int] = {}
    for e in mboot_entries.values():
        eng = e.get("engine", "unknown")
        engines[eng] = engines.get(eng, 0) + 1

    bt_count = 0
    if (mframe_bank / "manifest.json").is_file():
        mf_entries = json.loads((mframe_bank / "manifest.json").read_text(encoding="utf-8")).get("entries", {})
        bt_count = sum(1 for e in mf_entries.values() if "boot_transition" in e.get("tags", []))

    aco_info = "none"
    aco_base = corpus_dir / "aco_baseline.json"
    if aco_base.is_file():
        ab = json.loads(aco_base.read_text(encoding="utf-8"))
        aco_info = (f"total={ab.get('total', 0)} passed={ab.get('passed', 0)} "
                    f"aco_fail={ab.get('aco_fail', 0)} hazard={ab.get('hazard_fail', 0)} "
                    f"max_vgpr={ab.get('max_vgprs', 0)}")

    print(f"Layer 6 Boot Gate Status:")
    print(f"  6A .mboot bank:       {bank} ({len(mboot_entries)} traces)")
    if engines:
        print(f"     engines:           " + ", ".join(f"{k}({v})" for k, v in sorted(engines.items())))
    print(f"  6B boot_transition:   {mframe_bank} ({bt_count} entries)")
    print(f"  6C PS5_Mesa ACO:      {corpus_dir} ({aco_info})")
    last_rep = bank / "reports" / "last_report.json"
    if last_rep.is_file():
        rep = json.loads(last_rep.read_text(encoding="utf-8"))
        print(f"  Last gate run:        {rep.get('status')} at {rep.get('timestamp')} "
              f"({rep.get('elapsed_s', 0.0):.2f}s, rev={rep.get('git_rev')})")
    else:
        print("  Last gate run:        (none)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Layer 6 Offline Boot-to-Title Regression Gate (6A + 6B + 6C)")
    p.add_argument("--bank", default=str(DEFAULT_MBOOT_BANK), help="Path to private mboot_bank directory")
    p.add_argument("--mframe-bank", default=str(DEFAULT_MFRAME_BANK), help="Path to private mframe_bank directory")
    p.add_argument("--corpus", default=str(DEFAULT_SHADER_CORPUS), help="Path to private shader_corpus directory")
    p.add_argument("--boot-trace-bin", default=str(DEFAULT_BOOT_TRACE_BIN))
    p.add_argument("--aco-bin", default=str(DEFAULT_ACO_CHECK_BIN))
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="Initialize private mboot_bank directory layout")

    sp_add = sub.add_parser("add", help="Validate and add a .mboot/.mboot.zst trace to mboot_bank")
    sp_add.add_argument("trace", help="Path to .mboot or .mboot.zst file")
    sp_add.add_argument("--id", required=True, help="Unique entry id")
    sp_add.add_argument("--engine", default="unknown", help="Engine family label")
    sp_add.add_argument("--force", action="store_true", help="Overwrite existing entry id")

    sp_cap = sub.add_parser("capture", help="Capture live .mboot trace from PS5 via TCP :6546 and add to bank")
    sp_cap.add_argument("--id", required=True, help="Unique entry id")
    sp_cap.add_argument("--engine", default="unknown", help="Engine family label")
    sp_cap.add_argument("--host", default="", help="Override PS5_HOST")
    sp_cap.add_argument("--port", type=int, default=6546)
    sp_cap.add_argument("--force", action="store_true")

    sp_run = sub.add_parser("run", help="Run Layer 6 offline boot-to-title regression gate (6A + 6B + 6C)")
    sp_run.add_argument("--only", choices=("6a", "6b", "6c"), default="", help="Run a single Layer 6 sub-gate")
    sp_run.add_argument("--filter", default="", help="Glob filter for Layer 6A trace ids")
    sp_run.add_argument("--jobs", type=int, default=4, help="Worker thread count for Layer 6C ACO sweep (default 4)")
    sp_run.add_argument("--stage", default="all", choices=("all", "vs", "gs", "fs", "cs", "task", "mesh"))
    sp_run.add_argument("--origin-filter", default="",
                        help="Filter Layer 6C ACO sweep to corpus shaders matching origin substring (e.g. boot_trans)")
    sp_run.add_argument("--validate-aco-ir", action="store_true",
                        help="Enable ACO_DEBUG=validateir,validatera during Layer 6C corpus sweep")
    sp_run.add_argument("--no-aco-cache", action="store_true",
                        help="Bypass Layer 6C content-addressed ACO verification cache")
    coverage = sp_run.add_mutually_exclusive_group()
    coverage.add_argument("--require-6b", action="store_true", help="Require transition coverage (default)")
    coverage.add_argument("--allow-empty", action="store_true",
                          help="Development only: report No coverage for absent or empty inventories")
    sp_run.add_argument("--update-aco-baseline", action="store_true", help="Save passing 6C report as aco_baseline.json")
    sp_run.add_argument("--strict-aco", action="store_true", help="Fail 6C on any ACO/hazard failure even without baseline")
    sp_run.add_argument("--keep-going", action="store_true", help="Run remaining sub-gates even if an earlier sub-gate fails")
    sp_run.add_argument("--json", action="store_true", help="Print full JSON report to stdout")

    sub.add_parser("status", help="Print Layer 6A/6B/6C coverage and last run summary")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "init": cmd_init,
        "add": cmd_add,
        "capture": cmd_capture,
        "run": cmd_run,
        "status": cmd_status,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
