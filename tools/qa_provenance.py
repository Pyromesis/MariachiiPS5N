#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Immutable QA run provenance stamping and honest 4-way comparison helpers."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
DEFAULT_PASS_VALUES = ("PASS", "OK", "pass", "ok")


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_now_compact() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path: Path | str | None) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev_and_dirty_digest(repo_root: Path | str) -> tuple[str, bool, str]:
    root = str(repo_root)
    try:
        rev = subprocess.check_output(
            ["git", "-C", root, "rev-parse", "--short=12", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        rev = "unknown"
    try:
        status_out = subprocess.check_output(
            ["git", "-C", root, "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        dirty = bool(status_out.strip())
        h = hashlib.sha256()
        h.update(status_out.encode("utf-8", errors="replace"))
        if dirty:
            diff_out = subprocess.check_output(
                ["git", "-C", root, "diff", "--no-ext-diff", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            h.update(b"\0")
            h.update(diff_out)
        digest = h.hexdigest()
    except Exception:
        dirty = False
        digest = ""
    return rev, dirty, digest


def sanitize_slug(text: str, fallback: str = "run") -> str:
    s = SAFE_SLUG_RE.sub("_", (text or "").strip()).strip("_.")
    return (s[:48] if s else fallback)


def collect_provenance(
    repo_root: Path | str,
    runner_path: Path | str | None,
    selection_scope: str,
    cache_mode: str = "default",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rev, dirty, dirty_digest = git_rev_and_dirty_digest(repo_root)
    rp = Path(runner_path) if runner_path else None
    pre_sha = sha256_file(rp) if rp else ""
    prov: dict[str, Any] = {
        "schema": 1,
        "timestamp_utc": utc_now_iso(),
        "git_rev": rev,
        "git_dirty": dirty,
        "dirty_tree_digest": dirty_digest,
        "runner_name": rp.name if rp else "",
        "runner_sha256_pre": pre_sha,
        "runner_sha256_post": "",
        "binary_changed": False,
        "selection_scope": selection_scope,
        "cache_mode": cache_mode,
    }
    if extra:
        prov.update(extra)
    return prov


def finalize_provenance(prov: dict[str, Any], runner_path: Path | str | None) -> dict[str, Any]:
    rp = Path(runner_path) if runner_path else None
    post_sha = sha256_file(rp) if rp else ""
    pre_sha = str(prov.get("runner_sha256_pre", ""))
    prov["runner_sha256_post"] = post_sha
    prov["binary_changed"] = bool(pre_sha and post_sha and pre_sha != post_sha) or bool(pre_sha and not post_sha)
    return prov


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=2, sort_keys=True)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_scoped_report(
    reports_dir: Path | str,
    kind: str,
    report: dict[str, Any],
    scope: str,
    is_full: bool = False,
    convenience_name: str = "last_report.json",
    full_name: str = "last_full_report.json",
    explicit_out: Path | str | None = None,
) -> tuple[Path, Path]:
    """Write an immutable timestamped report and update scope-preserving pointers.

    Returns ``(immutable_path, convenience_path)``. Never overwrites ``full_name``
    with a subset/filtered run (``is_full=False``).
    """
    rdir = Path(reports_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    prov = report.get("provenance") or {}
    rev = sanitize_slug(str(prov.get("git_rev") or report.get("git_rev") or "unknown"), "unknown")
    ts = utc_now_compact()
    scope_slug = sanitize_slug(scope, "run")
    base_name = f"{sanitize_slug(kind, 'report')}_{ts}_{scope_slug}_{rev}"
    imm_path = rdir / f"{base_name}.json"
    suffix = 1
    while imm_path.exists():
        imm_path = rdir / f"{base_name}_{suffix}.json"
        suffix += 1
    atomic_write_json(imm_path, report)

    conv_path = Path(explicit_out) if explicit_out else (rdir / convenience_name)
    atomic_write_json(conv_path, report)
    if is_full:
        atomic_write_json(rdir / full_name, report)
    return imm_path, conv_path


def _extract_item_map(
    report: dict[str, Any],
    items_key: str,
    id_key: str,
    status_key: str,
    pass_values: tuple[str, ...],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    raw_items = report.get(items_key)
    if not isinstance(raw_items, list):
        return {}, []
    pass_set = set(pass_values)
    mapped: dict[str, dict[str, Any]] = {}
    dups: list[str] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        item_id = str(entry.get(id_key, ""))
        if not item_id:
            continue
        if item_id in mapped:
            dups.append(item_id)
            continue
        st = entry.get(status_key)
        is_pass = (st in pass_set) or (st is True)
        mapped[item_id] = {
            "pass": bool(is_pass),
            "status": str(st),
            "cache_hit": bool(entry.get("cache_hit", False)),
            "cache_stale": bool(entry.get("cache_stale", False)),
        }
    return mapped, dups


def compare_runs(
    prev_report: dict[str, Any] | None,
    curr_report: dict[str, Any],
    *,
    items_key: str = "results",
    id_key: str = "id",
    status_key: str = "status",
    pass_values: tuple[str, ...] = DEFAULT_PASS_VALUES,
    expected_cache_key: str = "",
) -> dict[str, Any]:
    """Produce honest 4-way comparison counts and structured provenance diagnostics."""
    curr_prov = curr_report.get("provenance") or {}
    curr_items, curr_dups = _extract_item_map(curr_report, items_key, id_key, status_key, pass_values)
    issues: list[dict[str, Any]] = []
    error_flags: list[str] = []

    def add_issue(kind: str, detail: str, item_id: str = "") -> None:
        if kind not in error_flags:
            error_flags.append(kind)
        rec: dict[str, Any] = {"kind": kind, "detail": detail}
        if item_id:
            rec["id"] = item_id
        issues.append(rec)

    for dup_id in curr_dups:
        add_issue("duplicate_row", f"duplicate row in current report: {dup_id}", dup_id)

    if curr_prov.get("binary_changed"):
        add_issue("changed_binary", "runner binary SHA256 changed during execution")

    if expected_cache_key and curr_report.get("cache_key") not in (None, "", expected_cache_key):
        for iid, info in curr_items.items():
            if info["cache_hit"]:
                add_issue("stale_cache_hit", f"cached hit with mismatched cache key for {iid}", iid)
    for iid, info in curr_items.items():
        if info["cache_hit"] and info["cache_stale"]:
            add_issue("stale_cache_hit", f"stale cache hit reported for {iid}", iid)

    retained: list[str] = []
    new_or_worsened: list[str] = []
    known_unchanged: list[str] = []
    repaired: list[str] = []
    missing: list[str] = []
    unattributed: list[str] = []

    if prev_report is None:
        add_issue("missing_reference", "no comparable previous report available")
        for iid, info in sorted(curr_items.items()):
            if info["pass"]:
                unattributed.append(iid)
            else:
                new_or_worsened.append(iid)
                add_issue("new_failure", f"failure without prior reference: {iid}", iid)
    else:
        prev_prov = prev_report.get("provenance") or {}
        prev_scope = str(prev_prov.get("selection_scope") or prev_report.get("selection_scope") or "")
        curr_scope = str(curr_prov.get("selection_scope") or curr_report.get("selection_scope") or "")
        if prev_scope and curr_scope and prev_scope != curr_scope:
            add_issue("scope_change", f"selection_scope changed: {prev_scope!r} -> {curr_scope!r}")

        prev_sha = str(prev_prov.get("runner_sha256_post") or prev_prov.get("runner_sha256_pre") or "")
        curr_sha = str(curr_prov.get("runner_sha256_pre") or "")
        if prev_sha and curr_sha and prev_sha != curr_sha:
            add_issue("changed_binary", f"runner binary changed vs reference: {prev_sha[:12]} -> {curr_sha[:12]}")

        prev_items, prev_dups = _extract_item_map(prev_report, items_key, id_key, status_key, pass_values)
        for dup_id in prev_dups:
            add_issue("duplicate_row", f"duplicate row in previous report: {dup_id}", dup_id)

        all_prev = set(prev_items.keys())
        all_curr = set(curr_items.keys())
        for iid in sorted(all_prev - all_curr):
            missing.append(iid)
            if prev_items[iid]["pass"]:
                add_issue("missing_known_good", f"previously passing item missing: {iid}", iid)

        for iid in sorted(all_curr):
            c_pass = curr_items[iid]["pass"]
            if iid not in prev_items:
                if c_pass:
                    unattributed.append(iid)
                else:
                    new_or_worsened.append(iid)
                    add_issue("new_failure", f"new failing item: {iid}", iid)
            else:
                p_pass = prev_items[iid]["pass"]
                if p_pass and c_pass:
                    retained.append(iid)
                elif p_pass and not c_pass:
                    new_or_worsened.append(iid)
                    add_issue("new_failure", f"previously passing item regressed: {iid}", iid)
                elif not p_pass and c_pass:
                    repaired.append(iid)
                else:
                    known_unchanged.append(iid)

    return {
        "counts": {
            "retained": len(retained),
            "new_or_worsened": len(new_or_worsened),
            "known_unchanged": len(known_unchanged),
            "repaired": len(repaired),
            "missing": len(missing),
            "unattributed": len(unattributed),
        },
        "retained": retained,
        "new_or_worsened": new_or_worsened,
        "known_unchanged": known_unchanged,
        "repaired": repaired,
        "missing": missing,
        "unattributed": unattributed,
        "error_flags": error_flags,
        "issues": issues,
    }


def format_comparison_summary(cmp_result: dict[str, Any]) -> str:
    c = cmp_result["counts"]
    flags = cmp_result.get("error_flags") or []
    flag_str = f" flags={','.join(flags)}" if flags else ""
    return (
        f"diff: retained={c['retained']} new_or_worsened={c['new_or_worsened']} "
        f"known_unchanged={c['known_unchanged']} repaired={c['repaired']} "
        f"missing={c['missing']} unattributed={c['unattributed']}{flag_str}"
    )
