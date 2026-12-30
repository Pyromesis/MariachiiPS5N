# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""SQLite persistence, crash clustering, chunk tracking, AI queue, and LRU quota management
for the Mariachii Closed Dev-Tester Pipeline."""

from __future__ import annotations

import base64
import datetime as dt
from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import stat
import sys
import threading
import tempfile
import time
import uuid
from typing import Any, Callable, Iterator

UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
TICKET_ID_RE = re.compile(r"^AI-\d{1,10}$")
GOLDEN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
VALID_CATEGORIES = {"graphics", "flicker", "performance", "audio_input_softlock"}
MIN_FLICKER_FRAMES = 6
MAX_FLICKER_FRAMES = 60
MAX_BURST_SLOTS = MAX_FLICKER_FRAMES - 1  # burst_0..burst_58 + screenshot = 60 frames
BURST_NAME_RE = re.compile(r"burst_([0-9]|[1-4][0-9]|5[0-8])\.png")
REPORT_SYMPTOMS = ("audio", "input", "softlock")
VALID_PAYLOAD_TYPES = {"none", "mframe", "mseq"}
MFRAME_SNAPSHOT_READ_FAILED = 1 << 3  # kMframeSnapshotReadFailed in MframeHeader::flags
# An optional host policy for already compressed captures. Only the receiver
# can grant it, bound to both measured sizes in the durable receipt.
LARGE_REPLAY_BYTES = 10 << 30
# Already compressed image sections can grow slightly under streaming zstd.
# This allowance is for wire framing only, never for decoded capture data.
LARGE_PACKED_BYTES = LARGE_REPLAY_BYTES + (64 << 20)
VALID_CRASH_KINDS = {"mcrash", "unclean_exit"}
VALID_VET_ACTIONS = {"vet", "golden", "merge", "dismiss"}
VALID_AI_STATUSES = {"queued", "in_progress", "fixed", "dismissed"}
VALID_VERIFIED_STATUSES = {"none", "queued", "running", "passed", "failed"}
VALID_PROCESSED_FILTERS = {"unbanked", "verified", "banked", "archived", "all"}
VALID_SESSION_STATES = {"menu", "playing", "closing", "offline"}
DEFAULT_ONLINE_WINDOW_SEC = 90


class ConflictError(RuntimeError):
    """Raised when an operation conflicts with current state or an existing resource."""
# Never forget a session and credit a delayed repeat as new play time. The
# combined bound also keeps a tester's total exactly representable in JS.
MAX_PLAY_SESSIONS = 65536
MAX_PLAY_MS = 365 * 24 * 60 * 60 * 1000


def _initialize_statistics(conn: sqlite3.Connection) -> None:
    """Count retained receipts once on upgrade. Never derive time from presence."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='tester_statistics'").fetchone():
        return
    # A report may complete in its initial INSERT, after the payload arrives,
    # or on a reduced retry. Count only its first durable transition. Null
    # window counters stay null until a clock arrives, even in the same second.
    conn.executescript("""
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS tester_statistics (
            tester_id TEXT PRIMARY KEY,
            reports_total INTEGER NOT NULL DEFAULT 0,
            crashes_total INTEGER NOT NULL DEFAULT 0,
            interruptions_total INTEGER NOT NULL DEFAULT 0,
            reports INTEGER, crashes INTEGER, interruptions INTEGER,
            tracking_since TEXT, active_ms INTEGER,
            sessions INTEGER NOT NULL DEFAULT 0,
            tracking_limited INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS play_sessions (
            tester_id TEXT NOT NULL REFERENCES tester_statistics(tester_id),
            session_id BLOB NOT NULL,
            active_ms INTEGER NOT NULL,
            PRIMARY KEY(tester_id, session_id)
        ) WITHOUT ROWID;
        INSERT OR IGNORE INTO tester_statistics (tester_id, reports_total, crashes_total, interruptions_total)
            SELECT tester_id, SUM(manual), SUM(crash), SUM(interruption) FROM (
                SELECT tester_id, 1 AS manual, 0 AS crash, 0 AS interruption
                    FROM reports WHERE completed_at != ''
                UNION ALL
                SELECT tester_id, 0, kind = 'mcrash', kind = 'unclean_exit' FROM crashes
            ) GROUP BY tester_id;
        CREATE TRIGGER IF NOT EXISTS count_new_report AFTER INSERT ON reports
            WHEN NEW.completed_at != ''
        BEGIN
            INSERT INTO tester_statistics(tester_id, reports_total) VALUES (NEW.tester_id, 1)
                ON CONFLICT(tester_id) DO UPDATE SET reports_total=reports_total+1, reports=reports+1;
        END;
        CREATE TRIGGER IF NOT EXISTS count_finished_report AFTER UPDATE OF completed_at ON reports
            WHEN OLD.completed_at = '' AND NEW.completed_at != ''
        BEGIN
            INSERT INTO tester_statistics(tester_id, reports_total) VALUES (NEW.tester_id, 1)
                ON CONFLICT(tester_id) DO UPDATE SET reports_total=reports_total+1, reports=reports+1;
        END;
        CREATE TRIGGER IF NOT EXISTS count_new_crash AFTER INSERT ON crashes
        BEGIN
            INSERT INTO tester_statistics(tester_id, crashes_total, interruptions_total)
                VALUES (NEW.tester_id, NEW.kind='mcrash', NEW.kind='unclean_exit')
                ON CONFLICT(tester_id) DO UPDATE SET
                    crashes_total=crashes_total+excluded.crashes_total,
                    interruptions_total=interruptions_total+excluded.interruptions_total,
                    crashes=crashes+excluded.crashes_total,
                    interruptions=interruptions+excluded.interruptions_total;
        END;
        COMMIT;
    """)


def _record_play_clock(conn: sqlite3.Connection, tester_id: str, now: str, clock: tuple[str, int]) -> None:
    """Record the high-water mark within the same transaction as presence."""
    sid, active_ms = clock
    key = (tester_id, bytes.fromhex(sid))
    previous = conn.execute(
        "SELECT active_ms FROM play_sessions WHERE tester_id=? AND session_id=?", key
    ).fetchone()
    if previous is not None:
        if active_ms <= previous[0]:
            return
        conn.execute("UPDATE play_sessions SET active_ms=? WHERE tester_id=? AND session_id=?",
                     (active_ms, *key))
        conn.execute("UPDATE tester_statistics SET active_ms=active_ms+? WHERE tester_id=?",
                     (active_ms - previous[0], tester_id))
        return
    inserted = conn.execute("""
        INSERT INTO tester_statistics(tester_id, tracking_since, active_ms, sessions, reports, crashes, interruptions)
            VALUES (?, ?, ?, 1, 0, 0, 0)
            ON CONFLICT(tester_id) DO UPDATE SET
                tracking_since=COALESCE(tracking_since, excluded.tracking_since),
                active_ms=COALESCE(active_ms, 0)+excluded.active_ms, sessions=sessions+1,
                reports=COALESCE(reports, 0), crashes=COALESCE(crashes, 0), interruptions=COALESCE(interruptions, 0)
            WHERE sessions < ?
    """, (tester_id, now, active_ms, MAX_PLAY_SESSIONS))
    if not inserted.rowcount:
        conn.execute("UPDATE tester_statistics SET tracking_limited=1 WHERE tester_id=?", (tester_id,))
        return
    conn.execute("INSERT INTO play_sessions(tester_id, session_id, active_ms) VALUES (?, ?, ?)",
                 (*key, active_ms))


def _available(root: Path, relative: str, size: int = 0) -> bool:
    try:
        data = (root / relative).lstat()
        return stat.S_ISREG(data.st_mode) and data.st_size > 0 and (not size or data.st_size == size)
    except OSError:
        return False


def _requested_frames(report: dict[str, Any]) -> int:
    capture = (report.get("diagnostics") or {}).get("capture")
    manifest = capture if isinstance(capture, dict) else {}
    diagnostics_only = manifest.get("diagnostics_only") is True
    paused_only = manifest.get("paused_only") is True and not diagnostics_only
    if diagnostics_only or paused_only:
        return 0
    if report.get("category") == "flicker":
        rf = manifest.get("requested_frames")
        if type(rf) is int and MIN_FLICKER_FRAMES <= rf <= MAX_FLICKER_FRAMES:
            return rf
        return MIN_FLICKER_FRAMES
    return 1


def _legacy_browser_ids(report: dict[str, Any]) -> list[str]:
    """Identify pre-receipt pairs for local display only, never as worker-verified results."""
    meta = report.get("diagnostics") or {}
    triage = report.get("triage") or {}
    if ("receipt" in meta or "replay_frame_ids" in triage or "comparisons" in triage or
            report.get("triage_status") != "done" or not report.get("completed_at")):
        return []
    ids = meta.get("replay_source_ids")
    sender = meta.get("sender")
    items = sender.get("items") if isinstance(sender, dict) else None
    archive = items.get("zstd") if isinstance(items, dict) else None
    count = _requested_frames(report)
    if count <= 0:
        return []
    digest = report.get("compressed_sha256")
    size = report.get("compressed_size")
    if (not isinstance(ids, list) or len(ids) != count or
            not isinstance(digest, str) or not HEX64_RE.fullmatch(digest) or
            not isinstance(size, int) or size <= 0 or archive != [size, digest] or
            report.get("payload_type") != ("mseq" if count > 1 else "mframe") or
            not all(isinstance(x, str) and re.fullmatch(r"0|[1-9]\d{0,19}", x) and int(x) < 2**64 for x in ids) or
            len(set(ids)) != count):
        return []
    # Older workers kept a bounded tail, so some lines may be absent. A
    # contradictory line must never be hidden by the sender's metadata.
    seen = set()
    for line in str(triage.get("stdout_tail", "")).splitlines():
        match = re.match(r"replay: mseq frame (\d{1,2})/(\d{1,2}) f(\d{1,20}) ", line)
        if match:
            slot = int(match[1]) - 1
            if slot in seen or not 0 <= slot < count or int(match[2]) != count or match[3] != ids[slot]:
                return []
            seen.add(slot)
    native = meta["capture"]["native_frame_ids"]
    return [x if i < len(native) and native[i] == x else "" for i, x in enumerate(ids)]


def report_frames(report: dict[str, Any], data_dir: Path | None = None) -> list[dict[str, Any]]:
    """Join capture and replay by guest present number. Preserve holes on both sides."""
    capture = report.get("diagnostics", {}).get("capture")
    triage = report.get("triage") or {}
    native, replay = {}, {}
    duplicate = {"native": set(), "replay": set()}
    if report.get("screenshot_relpath"):
        native[0] = report["screenshot_relpath"]
    for side, paths, entries, pattern, offset in [
        ("native", native, report.get("burst_relpaths", []), r"burst_([0-9]|[1-4][0-9]|5[0-8])\.png", 1),
        ("replay", replay, report.get("replay_seq_relpaths", []), r"replay_f(\d{2})\.png", 0),
    ]:
        for path in entries:
            match = re.fullmatch(pattern, Path(path).name)
            if match:
                slot = offset + int(match[1])
                if slot in paths:
                    duplicate[side].add(slot)
                paths[slot] = path
    if not replay and report.get("replay_relpath"):
        replay[0] = report["replay_relpath"]
    if data_dir is not None:
        for paths in (native, replay):
            for slot, path in list(paths.items()):
                if not _available(data_dir, path):
                    del paths[slot]

    if not isinstance(capture, dict) or not isinstance(capture.get("native_frame_ids"), list):
        # Older clients preserved ordinals only. An old heatmap was for frame 0.
        rows = []
        for i in range(max([*native, *replay], default=-1) + 1):
            row = {"id": "", "native": "", "replay": "", "verified": False, "diff": "", "metrics": {}}
            issues = ["Legacy", "frame IDs unverified"]
            for side, paths in (("native", native), ("replay", replay)):
                if i in duplicate[side]:
                    issues.append(f"Duplicate {side}")
                elif i in paths:
                    row[side] = paths[i]
                elif side == "native" or paths:
                    issues.append(f"Missing {side}")
            if i == 0 and row["native"] and row["replay"]:
                row["diff"] = report.get("diff_relpath", "")
                row["metrics"] = triage.get("pixel_diff", {})
            row["issue"] = " · ".join(issues)
            rows.append(row)
        return rows

    browser_ids = _legacy_browser_ids(report)
    indexed: dict[int, dict[str, list[str]]] = {}
    unknown = []
    for side, paths, ids in [
        ("native", native, capture["native_frame_ids"]),
        ("replay", replay, triage.get("replay_frame_ids", browser_ids)),
    ]:
        for slot, path in paths.items():
            value = ids[slot] if slot < len(ids) else None
            paused = side == "native" and slot == 0 and capture.get("paused_fallback") is True
            # IDs on the wire are strings, including 0 and values beyond JS precision.
            if paused or not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,20}", value) or int(value) >= 2**64:
                unknown.append({"id": "", "native": "", "replay": "", side: path, "paused": paused,
                                "issue": "Paused screenshot" if paused else f"Unknown {side} ID",
                                "verified": False, "diff": "", "metrics": {}})
                continue
            images = indexed.setdefault(int(value), {}).setdefault(side, [])
            images.append(path)
            if slot in duplicate[side]:
                images.append(path)
    # Bound expansion even for unrelated or malformed IDs.
    span_limit = _requested_frames(report) if report.get("category") == "flicker" else 0
    if indexed and span_limit > 1 and max(indexed) - min(indexed) < span_limit:
        for frame_id in range(min(indexed), max(indexed)):
            indexed.setdefault(frame_id, {})
    frames = []
    for frame_id, sides in sorted(indexed.items()):
        issues = []
        row = {"id": str(frame_id), "native": "", "replay": "", "diff": "", "metrics": {}}
        for side in ("native", "replay"):
            images = sides.get(side, [])
            if len(images) == 1:
                row[side] = images[0]
            elif images:
                issues.append(f"Duplicate {side} ID")
            elif side == "native" or report.get("payload_type") != "none":
                pending = side == "replay" and report.get("triage_status") in ("none", "queued", "running")
                issues.append("Replay pending" if pending else f"Missing {side}")
        pair = bool(row["native"] and row["replay"])
        row["verified"] = pair and not browser_ids
        if pair and browser_ids:
            row["localComparison"] = True
            issues.append("Source IDs · browser comparison")
        if row["verified"]:
            match = triage.get("comparisons", {}).get(str(frame_id), {})
            if match.get("native") == row["native"] and match.get("replay") == row["replay"]:
                row["diff"] = match["diff"]
                row["metrics"] = match["metrics"]
                if not row["diff"] or (data_dir is not None and not _available(data_dir, row["diff"])):
                    row["diff"] = ""
                    issues.append("Comparison unavailable")
        row["issue"] = " · ".join(issues)
        frames.append(row)
    return frames + unknown


def report_evidence(report: dict[str, Any]) -> dict[str, Any]:
    """Classify what was delivered independently of any subsequent replay job."""
    capture = report.get("diagnostics", {}).get("capture")
    manifest = capture if isinstance(capture, dict) else {}
    diagnostics_only = manifest.get("diagnostics_only") is True
    paused = manifest.get("paused_fallback") is True
    paused_only = manifest.get("paused_only") is True and not diagnostics_only
    category = report["category"]
    requested = _requested_frames(report)
    expected = ("none" if diagnostics_only or paused_only or category == "audio_input_softlock"
                else "mseq" if category == "flicker" else "mframe")
    frames = report.get("frames", [])
    native = sum(bool(f["native"] and not f.get("paused")) for f in frames)
    identified = [int(f["id"]) for f in frames if f["native"] and f["id"]]
    replayed = sum(bool(f["replay"]) for f in frames)
    compared = sum(bool(f["verified"] and f["diff"]) for f in frames)
    local = sum(bool(f.get("localComparison")) for f in frames)
    reason = sanitize_single_line(manifest.get("capture_error") or "", 128)
    if not reason:
        if paused_only and not (paused and frames and frames[0].get("paused") and frames[0].get("native")):
            reason = "Paused screenshot missing"
        elif native != requested:
            reason = "Native screenshot missing" if not native else "Incomplete image sequence"
        elif report["payload_type"] != expected:
            reason = "Missing or unexpected replay capture"
        elif native and manifest and (len(identified) != native or identified[-1] - identified[0] + 1 != native):
            reason = "Missing, duplicate or nonconsecutive frame IDs"
        elif expected != "none" and report.get("triage_status") in ("done", "partial"):
            if not manifest:
                reason = "Legacy frame IDs unverified"
            elif replayed != requested or compared + local != requested:
                reason = "Replay comparison incomplete"
    return {
        "uploaded": bool(report.get("completed_at")),
        "partial": bool(reason), "reason": reason,
        "requested_frames": requested, "native_frames": native, "browser_pairs": local,
        "requested_payload": expected, "paused_fallback": paused, "paused_only": paused_only,
        "diagnostics_only": diagnostics_only, "replayed_frames": replayed, "compared_frames": compared,
        "symptom": sanitize_single_line(manifest.get("symptom") or "", 32),
    }


def replay_limit(report: dict[str, Any], *, packed: bool = False) -> int:
    """A worker restarted later must honor the original grant and its exact lengths."""
    receipt = report["diagnostics"].get("receipt") or {}
    if receipt.get("large_replay") is not True:
        return (256 if packed else 512) << 20
    for key, limit in (("uncompressed_size", LARGE_REPLAY_BYTES), ("compressed_size", LARGE_PACKED_BYTES)):
        n = report.get(key)
        if type(n) is not int or not 0 < n <= limit or n != receipt.get(key):
            raise ValueError("Replay size differs from receiver approval")
    return LARGE_PACKED_BYTES if packed else LARGE_REPLAY_BYTES


def capture_frame_count(path: Path, report: dict) -> int:
    """The sender and the capture header set the count, never the replay log."""
    with path.open("rb") as stream:
        header = stream.read(24)
    count = 1
    if report["payload_type"] == "mseq":
        count = int.from_bytes(header[12:16], "little")
        if (len(header) != 24 or header[:8] != b"MSEQ01\0\0" or
                int.from_bytes(header[8:12], "little") != 1 or not 1 <= count <= 64):
            raise ValueError("Invalid sequence header")
    elif header[:8] == b"MSEQ01\0\0":
        raise ValueError("Unexpected sequence payload")
    elif header[:8] == b"MFRAME01" and int.from_bytes(header[12:16], "little") & MFRAME_SNAPSHOT_READ_FAILED:
        raise ValueError("Incomplete memory snapshot")
    capture = report["diagnostics"].get("capture")
    if isinstance(capture, dict):
        requested = capture.get("requested_frames", count)
        if type(requested) is not int or requested != count:
            raise ValueError("Requested count differs from capture header")
        if capture.get("requested_payload", report["payload_type"]) != report["payload_type"]:
            raise ValueError("Unexpected capture type")
    return count


def verification_sources(report: dict, ids: list[str]) -> list[dict]:
    """Match sparse or reordered screenshots by ID. An ordinal is not an identity."""
    meta = report["diagnostics"]
    capture = meta.get("capture")
    native = capture.get("native_frame_ids") if isinstance(capture, dict) else None
    if not isinstance(native, list) or not native:
        raise ValueError("Legacy frame IDs unverified")
    if not all(isinstance(x, str) and re.fullmatch(r"0|[1-9][0-9]{0,19}", x) and int(x) < 2**64
               for x in [*ids, *native]):
        raise ValueError("Invalid source or replay frame ID")
    if not ids or any(int(fid) != int(ids[0]) + i for i, fid in enumerate(ids)):
        raise ValueError("Duplicate or nonconsecutive replay frame IDs")
    if "replay_source_ids" in meta and meta["replay_source_ids"] != ids:
        raise ValueError("Replay frame IDs differ from recorded source IDs")
    native_count = capture.get("native_frames", len(native))
    if (type(native_count) is not int or native_count != len(native) or len(set(native)) != len(native)
            or not set(native).issubset(ids)):
        raise ValueError("Missing, duplicate or mismatched native frame IDs")
    by_id = {row["id"]: row for row in report["frames"] if row["id"]}
    if ({fid for fid, row in by_id.items() if row.get("native")} != set(native)
            or any(row.get("native") and not row["id"] for row in report["frames"])):
        raise ValueError("Missing or unidentified native screenshot")
    return [by_id.get(fid, {}) for fid in ids]


def verification_image(path: Path) -> tuple[list[int], str]:
    from PIL import Image
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing verification image {path.name}")
    with path.open("rb") as file:
        with Image.open(file) as image:
            if image.format != "PNG":
                raise ValueError(f"Invalid PNG {path.name}")
            dimensions = list(image.size)
        file.seek(0)
        return dimensions, hashlib.file_digest(file, "sha256").hexdigest()


def verified_replay_ids(parsed: dict, expected: int, sequence: bool) -> list[str]:
    """Use the same completion proof for a fresh replay and its stored approval."""
    if parsed["is_mseq"] != sequence or parsed["output_w"] <= 0 or parsed["output_h"] <= 0:
        raise ValueError("Missing or inconsistent replay summary")
    if not sequence:
        if (expected != 1 or parsed["frame_num"] is None or parsed["runs"] != 1
                or [tuple(m) for m in parsed["seq_markers"]] != [("loaded_frame", 0, 0), ("rendered", 0, 0)]
                or parsed["seq_pair_error"] or parsed["seq_started"] or parsed["seq_rendered"]
                or parsed["seq_comparisons"]):
            raise ValueError("Invalid single-frame timeline")
        return [str(parsed["frame_num"])]
    result = {"reasons": []}
    _bank_module().check_sequence_coverage(result, parsed, expected, repeat_live=1)
    if result["reasons"]:
        raise ValueError("Invalid sequence timeline: " + ", ".join(result["reasons"]))
    return [str(row[2]) for row in parsed["seq_rendered"]]


def _verified_files(folder: Path, metrics: dict, sequence: bool) -> bool:
    n = metrics.get("expected_frames")
    if (metrics.get("identity_verified") is not True or metrics.get("validation_enabled") is not True
            or type(n) is not int or not 1 <= n <= 64 or n != metrics.get("frame_count")
            or n != len(metrics.get("frames") or []) or (not sequence and n != 1)
            or folder.is_symlink() or not folder.is_dir()):
        return False
    try:
        parsed = metrics["parsed"]
        ids = verified_replay_ids(parsed, n, sequence)
        size = [parsed["output_w"], parsed["output_h"]]
        if any(frame["id"] != ids[i] or frame["dimensions"] != size for i, frame in enumerate(metrics["frames"])):
            return False
    except (KeyError, IndexError, TypeError, ValueError):
        return False
    expected = {f"replay_f{i:02d}.png" for i in range(n)} if sequence else set()
    return ({p.name for p in folder.glob("replay_f*.png")} == expected
            and all((folder / name).is_file() and not (folder / name).is_symlink()
                    for name in expected | {"metrics.json", "replay.png"}))


def _verification_record(root: Path, folder: Path, report: dict, metrics: dict) -> dict:
    """Use the durable verification result, never derive a new approval from remaining files."""
    sequence = report["payload_type"] == "mseq"
    if not _verified_files(folder, metrics, sequence):
        raise ConflictError("incomplete verification; re-run verification")
    try:
        if json.loads((folder / "metrics.json").read_text(encoding="utf-8")) != metrics:
            raise ValueError("stored verification changed")
        frames = metrics["frames"]
        parsed = metrics["parsed"]
        # A clean summary cannot override a failed or incomplete replay log.
        counters = ("vuid_errors", "nan_total", "nan_producers", "inf_total", "inf_producers")
        if (metrics.get("verified_status") != "passed" or parsed.get("coverage_missing_bytes")
                or any(parsed.get(key) != 0 for key in counters)
                or (parsed.get("mframe_flags") or 0) & MFRAME_SNAPSHOT_READ_FAILED):
            raise ValueError("invalid replay result")
        sources = verification_sources(report, [frame["id"] for frame in frames])
        evidence = []
        for i, (frame, source) in enumerate(zip(frames, sources)):
            path = folder / (f"replay_f{i:02d}.png" if sequence else "replay.png")
            image = verification_image(path)
            if (frame["index"] != i or frame["dimensions"] != frames[0]["dimensions"]
                    or image != (frame["dimensions"], frame["replay_sha256"])):
                raise ValueError("verified replay image changed")
            native = source.get("native")
            if native:
                if verification_image(root / native) != (frame["dimensions"], frame["native_sha256"]):
                    raise ValueError("native image changed")
            elif frame["native_sha256"]:
                raise ValueError("native image missing")
            evidence.append({k: frame[k] for k in ("index", "id", "dimensions", "replay_sha256", "native_sha256")})
        if sequence and verification_image(folder / "replay.png") != image:
            raise ValueError("primary image changed")
        build_id = metrics["replay_build_id"]
        if not re.fullmatch(r"(?:[0-9a-f]{2}){1,64}", build_id) or metrics["verified_rev"] != "elf:" + build_id[:60]:
            raise ValueError("invalid replay executable identity")
        return {
            "capture_sha256": validate_hex64(metrics["capture_sha256"]),
            "frames": evidence,
            "replay_build_id": build_id,
            "replay_sha256": validate_hex64(metrics["replay_sha256"]),
            "checkout_rev": metrics["checkout_rev"],
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConflictError(f"invalid verification record: {exc}; re-run verification") from exc


def decompress_zstd_capped(
    src_zst: Path,
    dst_raw: Path,
    max_bytes: int,
    *,
    expected_sha256: str = "",
    update_raw_digest: Callable[[bytes], None] | None = None,
) -> int:
    from compression import zstd
    dec = zstd.ZstdDecompressor()
    hasher = hashlib.sha256() if expected_sha256 else None
    total = 0
    saw_any_frame = False
    frame_open = False
    try:
        with src_zst.open("rb") as fin, dst_raw.open("wb") as fout:
            while True:
                chunk = fin.read(1 << 20)
                if not chunk:
                    break
                if hasher is not None:
                    hasher.update(chunk)
                pending = chunk
                while pending:
                    saw_any_frame = True
                    frame_open = True
                    out = dec.decompress(pending, max_length=1 << 20)
                    pending = b""
                    while True:
                        if out:
                            total += len(out)
                            if total > max_bytes:
                                raise ValueError(f"decompressed payload exceeds {max_bytes} byte limit")
                            if update_raw_digest is not None:
                                update_raw_digest(out)
                            fout.write(out)
                        if dec.eof:
                            frame_open = False
                            pending = dec.unused_data
                            dec = zstd.ZstdDecompressor()
                            break
                        if dec.needs_input:
                            break
                        out = dec.decompress(b"", max_length=1 << 20)
        if not saw_any_frame or frame_open:
            raise ValueError("truncated or empty zstd frame")
        if hasher is not None and hasher.hexdigest() != expected_sha256.lower():
            raise ValueError("Stored replay digest changed")
    except Exception:
        dst_raw.unlink(missing_ok=True)
        raise
    return total


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_utc_iso(ts: str) -> dt.datetime | None:
    raw = (ts or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)
    except Exception:
        return None


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def validate_uuid(val: str) -> str:
    low = (val or "").strip().lower()
    if not UUID_RE.fullmatch(low):
        raise ValueError(f"invalid uuid: {val!r}")
    return low


def validate_hex64(val: str, label: str = "sha256") -> str:
    low = (val or "").strip().lower()
    if not HEX64_RE.fullmatch(low):
        raise ValueError(f"invalid {label}")
    return low


def validate_safe_filename(name: str) -> str:
    if not SAFE_FILENAME_RE.fullmatch(name or "") or ".." in name or "/" in name or "\\" in name:
        raise ValueError(f"invalid filename: {name!r}")
    return name


def validate_ticket_id(val: str) -> str:
    clean = (val or "").strip()
    if not TICKET_ID_RE.fullmatch(clean):
        raise ValueError(f"invalid ticket_id: {val!r}")
    return clean


def validate_golden_id(val: str) -> str:
    clean = (val or "").strip()
    if not GOLDEN_ID_RE.fullmatch(clean) or ".." in clean:
        raise ValueError(f"invalid golden_id: {val!r}")
    return clean


def sanitize_tags(tags: Any) -> list[str]:
    if tags is None:
        return []
    raw_items: list[str]
    if isinstance(tags, str):
        raw_items = [part.strip() for part in tags.split(",")]
    elif isinstance(tags, (list, tuple)):
        raw_items = [str(part).strip() for part in tags]
    else:
        raise ValueError("tags must be a list of strings or comma-separated string")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if not item:
            continue
        if not TAG_RE.fullmatch(item) or ".." in item:
            raise ValueError(f"invalid tag: {item!r}")
        if item not in seen:
            seen.add(item)
            out.append(item)
        if len(out) > 16:
            raise ValueError("too many tags (max 16)")
    return out


def sanitize_single_line(val: Any, max_len: int = 128) -> str:
    """Strip CR/LF, backticks, and ASCII control characters from single-line metadata."""
    raw = str(val if val is not None else "")
    cleaned = "".join(ch for ch in raw if ch >= " " and ch != "\x7f" and ch != "`")
    return " ".join(cleaned.split())[:max_len]


def compute_program_id_hash(program_id: str) -> str:
    norm = (program_id or "").strip().lower()
    if not norm:
        return "000000000000"
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def compute_cluster_id(git_rev: str, fault_kind: str, fault_addr: str, program_id_hash: str) -> str:
    key = "|".join([
        (git_rev or "unknown").strip(),
        (fault_kind or "Unknown").strip(),
        (fault_addr or "0x0").strip().lower(),
        (program_id_hash or "000000000000").strip().lower(),
    ])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":"))


def _json_loads(raw: str | None, default: Any = None) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {k: row[k] for k in row.keys()}


def _omit_audio_clip(metadata: dict[str, Any]) -> None:
    """Keep counters in AI tickets. The clip belongs only to the report."""
    diagnostics = metadata.get("diagnostics") if isinstance(metadata, dict) else None
    audio = diagnostics.get("audio") if isinstance(diagnostics, dict) else None
    if isinstance(audio, dict):
        audio.pop("clip", None)


def _audio_frame_count(diagnostics: dict[str, Any]) -> int:
    """Match the private player's stereo PCM checks, including canonical padding."""
    capture, audio = diagnostics.get("capture"), diagnostics.get("audio")
    if (not isinstance(capture, dict) or capture.get("symptom") != "audio" or
            capture.get("diagnostics_only", False) is not False or
            not isinstance(audio, dict) or audio.get("recorded") is not True):
        return 0
    clip = audio.get("clip")
    if not isinstance(clip, dict):
        return 0
    for part in (diagnostics, audio, clip):
        if part.get("symptom", "audio") != "audio" or part.get("diagnostics_only", False) is not False:
            return 0
    frames, data = clip.get("frames"), clip.get("data")
    if (clip.get("encoding") != "pcm_s16le" or clip.get("channels") != 2 or
            clip.get("sample_rate") != 48000 or type(frames) is not int or not 1 <= frames <= 240000 or
            not isinstance(data, str) or len(data) != 4 * ((4 * frames + 2) // 3)):
        return 0
    try:
        samples = base64.b64decode(data, validate=True)
    except ValueError:
        return 0
    return frames if len(samples) == 4 * frames and base64.b64encode(samples).decode("ascii") == data else 0


def _ticket_view(row: sqlite3.Row) -> dict[str, Any]:
    ticket = dict(row)
    ticket["triage_summary"] = _json_loads(ticket.pop("triage_summary_json", "{}"), {})
    metadata = _json_loads(ticket.pop("untrusted_metadata_json", "{}"), {})
    _omit_audio_clip(metadata)  # Also protect tickets saved by an earlier receiver.
    ticket["untrusted_metadata"] = metadata
    ticket["verified_metrics"] = _json_loads(ticket.pop("verified_metrics_json", "{}"), {})
    ticket.setdefault("verified_rev", "")
    ticket.setdefault("verified_status", "none")
    ticket.setdefault("verified_replay_dir", "")
    ticket.setdefault("verified_error", "")
    ticket.setdefault("verified_at", "")
    ticket.setdefault("golden_id", "")
    ticket.setdefault("promoted_at", "")
    ticket.setdefault("archived_at", "")
    ticket.setdefault("archive_note", "")
    return ticket


def require_data_mount(data_dir: Path) -> None:
    """Check the configured production volume before creating any directories."""
    mount = os.getenv("TESTER_HUB_REQUIRED_MOUNT")
    root = Path(mount) if mount else next((p for p in (data_dir, *data_dir.parents) if p.is_mount()), Path("/"))
    if (not data_dir.is_absolute() or data_dir != data_dir.resolve() or not root.is_absolute()
            or root == Path("/") or root != root.resolve() or not root.is_mount()
            or not data_dir.is_relative_to(root) or not Path(f"/sys/dev/block/{os.major(root.stat().st_dev)}:"
                                                             f"{os.minor(root.stat().st_dev)}").exists()):
        raise OSError("Tester data volume missing or not a mounted block device")
    expected = os.getenv("TESTER_HUB_DEVICE_UUID")
    if expected and (Path("/dev/disk/by-uuid") / expected).stat().st_rdev != root.stat().st_dev:
        raise OSError("Tester data volume changed")


def _sync_parent(path: Path) -> None:
    fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _present(path: Path) -> bool:
    # Permission and disk errors must not be mistaken for an absent file.
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _bank_module():
    tools_dir = str(Path(__file__).resolve().parent.parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import mframe_bank
    return mframe_bank


def _bank_path(qa_dir: Path | None) -> Path:
    root = qa_dir or Path(os.environ.get("MARIACHII_QA_DIR", str(Path.home() / ".local/share/mariachii-qa")))
    return root.resolve() / "mframe_bank"


@contextmanager
def _bank_writer(qa_dir: Path | None) -> Iterator[Path]:
    """Serialize writers across processes, including the bank CLI."""
    bank = _bank_path(qa_dir)
    bank.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(bank, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if any((bank / name).is_symlink() for name in ("frames", "golden", "manifest.json")):
            raise ConflictError("unexpected symbolic link in Golden Bank")
        yield bank
    finally:
        os.close(fd)


def _bank_paths(entry: dict) -> set[str]:
    used = [entry.get("mframe"), entry.get("golden_png"), entry.get("meta"), *entry.get("seq_goldens", [])]
    return {os.path.normpath(path) for path in used if path}


def _check_bank_destinations(bank: Path, manifest: dict, entry_id: str, paths: list[str]) -> None:
    # A missing image still belongs to its entry. Protect the opposite capture
    # extension and the first numbered image even for a single-frame import.
    reserved = {f"frames/{entry_id}.mframe", f"frames/{entry_id}.mseq", f"golden/{entry_id}_f00.png", *paths}
    for key, entry in manifest["entries"].items():
        if key == entry_id or reserved.intersection(_bank_paths(entry)):
            raise ConflictError(f"golden_id {entry_id!r} conflicts with Golden Bank entry {key!r}")
    if any(_present(bank / path) for path in reserved):
        raise ConflictError(f"golden_id {entry_id!r} already exists in Golden Bank")


def _publish_bank_files(bank: Path, staging: Path, paths: list[str], entry: dict) -> None:
    mb = _bank_module()

    # Recheck the manifest after staging, so we don't lose independent edits.
    manifest = mb.load_manifest(bank)
    _check_bank_destinations(bank, manifest, entry["id"], paths)
    for name in paths:
        try:
            os.link(staging / name, bank / name)
        except FileExistsError as exc:
            raise ConflictError(f"Golden Bank destination already exists: {name}") from exc
    _sync_parent(bank / entry["mframe"])
    _sync_parent(bank / entry["golden_png"])
    manifest["entries"][entry["id"]] = entry
    mb.save_manifest(bank, manifest)
    _sync_parent(mb.manifest_path(bank))


def _verify_publication(bank: Path, manifest: dict, plan: dict) -> None:
    mb = _bank_module()
    entry = plan["entry"]
    if manifest["entries"].get(entry["id"]) != entry:
        raise ConflictError("published Golden Bank entry changed")
    for name, digest in plan["digests"].items():
        path = bank / name
        if path.is_symlink() or not path.is_file() or mb.sha256_file(path) != digest:
            raise ConflictError(f"published Golden Bank file changed: {name}")


def _promotion_result(bank: Path, item_id: str, plan: dict) -> dict:
    entry = plan["entry"]
    return {
        "ok": True, "kind": "report", "id": item_id, "vet_status": "golden",
        "golden_entry_id": entry["id"], "golden_id": entry["id"], "promoted_at": plan["promoted_at"],
        "tags": entry["tags"], "bank_dir": str(bank), "manifest_path": str(_bank_module().manifest_path(bank)),
        "copied_files": [str(bank / path) for path in plan["digests"]],
    }


def _deletion_snapshot(path: Path) -> dict[str, Any]:
    """Only flat private directories or a single crash bundle may be moved."""
    device = path.parent.stat().st_dev

    def file_id(child: Path) -> list[int]:
        st = child.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_dev != device or st.st_nlink != 1:
            raise OSError("Shared or unsupported file")
        return [st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size]

    if path.parent.name == "crashes":
        return {"files": {"": file_id(path)}}
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_dev != device or path.is_mount():
        raise OSError("Unsupported directory")
    return {"directory": [st.st_dev, st.st_ino],
            "files": {child.name: file_id(child) for child in path.iterdir()}}


def _settle_removal(source: Path, staged: Path, recorded: dict[str, Any], committed: bool) -> None:
    """Reverse a failed move, or finish deleting only the committed inventory."""
    if not _present(staged):
        if not committed and _deletion_snapshot(source) != recorded:
            raise OSError("Original files changed")
        _sync_parent(staged)
        return
    current = _deletion_snapshot(staged)
    if not committed:
        if current != recorded or _present(source):
            raise OSError("Cannot restore changed files")
        staged.rename(source)
    else:
        # A previous cleanup may have removed some files before interruption.
        if (recorded.get("directory") != current.get("directory") or
                any(recorded["files"].get(name) != stamp for name, stamp in current["files"].items())):
            raise OSError("Unexpected staged files")
        if "directory" in current:
            for name in current["files"]:
                (staged / name).unlink()
            staged.rmdir()
        else:
            staged.unlink()
    _sync_parent(staged)


class TesterHubDB:
    """Thread-safe SQLite backend for Tester Hub server, triage worker, and AI queue."""

    def __init__(self, data_dir: Path, db_path: Path | None = None, default_min_git_rev: str = "",
                 max_bytes: int = 50 << 30) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.max_bytes = max_bytes
        self.db_path = Path(db_path).absolute() if db_path else (self.data_dir / "hub.sqlite3")
        self._lock = threading.RLock()
        self._audio_counts: dict[str, int] = {}
        self.ensure_dirs()
        self._roots = {}
        for sub in ("", "crashes", "reports", "triage", "tmp_chunks", "verified"):
            path = self.data_dir / sub
            st = path.stat()
            if path.is_symlink() or st.st_dev != self.data_dir.stat().st_dev:
                raise OSError("Tester storage directory is on the wrong volume")
            self._roots[path] = (st.st_dev, st.st_ino)
        if (self.db_path != self.db_path.resolve() or
                self.db_path.parent.stat().st_dev != self.data_dir.stat().st_dev):
            raise OSError("Tester database on wrong volume")
        self._init_schema(default_min_git_rev=default_min_git_rev)
        st = self.db_path.stat()
        self._roots[self.db_path] = (st.st_dev, st.st_ino)

    def check_storage(self) -> None:
        for path, identity in self._roots.items():
            st = path.lstat()
            if (st.st_dev, st.st_ino) != identity:
                raise OSError("Tester storage is no longer mounted")

    def check_space(self, needed: int, quota: int) -> None:
        self.check_storage()
        # Include SQLite page growth, WAL and the new transaction's journal.
        needed += 8 << 20
        if shutil.disk_usage(self.data_dir).free < needed:
            raise OSError("Insufficient free space")
        if quota:
            usage = self._compute_data_bytes()
            for suffix in ("", "-wal", "-shm", "-journal"):
                try:
                    usage += Path(str(self.db_path) + suffix).stat().st_size
                except FileNotFoundError:
                    if not suffix:
                        raise
            if usage + needed > quota:
                raise OSError("Tester storage quota exhausted")
        self.check_storage()

    def ensure_dirs(self) -> None:
        for sub in ("", "crashes", "reports", "triage", "tmp_chunks", "verified"):
            d = self.data_dir / sub if sub else self.data_dir
            d.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        self.check_storage()
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self, default_min_git_rev: str = "") -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS settings (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS testers (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        key_hash TEXT NOT NULL UNIQUE,
                        key_prefix TEXT NOT NULL,
                        key_secret TEXT NOT NULL DEFAULT '',
                        revoked INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        revoked_at TEXT NOT NULL DEFAULT '',
                        last_seen_at TEXT NOT NULL DEFAULT '',
                        last_git_rev TEXT NOT NULL DEFAULT '',
                        last_ps5_model TEXT NOT NULL DEFAULT '',
                        last_sim_fat_slim INTEGER NOT NULL DEFAULT 0,
                        current_state TEXT NOT NULL DEFAULT 'offline',
                        current_title TEXT NOT NULL DEFAULT '',
                        current_program_id TEXT NOT NULL DEFAULT '',
                        presence_updated_at TEXT NOT NULL DEFAULT '',
                        bound_hardware_id TEXT NOT NULL DEFAULT '',
                        bound_at INTEGER NOT NULL DEFAULT 0
                    );

                    CREATE TABLE IF NOT EXISTS crash_clusters (
                        cluster_id TEXT PRIMARY KEY,
                        git_rev TEXT NOT NULL,
                        fault_kind TEXT NOT NULL,
                        fault_addr TEXT NOT NULL,
                        program_id_hash TEXT NOT NULL,
                        title TEXT NOT NULL DEFAULT '',
                        total_hits INTEGER NOT NULL DEFAULT 0,
                        unique_testers INTEGER NOT NULL DEFAULT 0,
                        triage_status TEXT NOT NULL DEFAULT 'queued',
                        vet_status TEXT NOT NULL DEFAULT 'open',
                        merged_into_id TEXT NOT NULL DEFAULT '',
                        vet_hint TEXT NOT NULL DEFAULT '',
                        ai_ticket_id TEXT NOT NULL DEFAULT '',
                        first_seen_at TEXT NOT NULL,
                        last_seen_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS crash_cluster_testers (
                        cluster_id TEXT NOT NULL,
                        tester_id TEXT NOT NULL,
                        PRIMARY KEY (cluster_id, tester_id)
                    );

                    CREATE TABLE IF NOT EXISTS crashes (
                        id TEXT PRIMARY KEY,
                        cluster_id TEXT NOT NULL,
                        tester_id TEXT NOT NULL,
                        tester_name TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        git_rev TEXT NOT NULL,
                        ps5_model TEXT NOT NULL DEFAULT '',
                        sim_fat_slim INTEGER NOT NULL DEFAULT 0,
                        program_id TEXT NOT NULL DEFAULT '',
                        program_id_hash TEXT NOT NULL,
                        title TEXT NOT NULL DEFAULT '',
                        fault_kind TEXT NOT NULL DEFAULT 'Unknown',
                        fault_addr TEXT NOT NULL DEFAULT '0x0',
                        sha256 TEXT NOT NULL DEFAULT '',
                        bundle_relpath TEXT NOT NULL DEFAULT '',
                        bundle_bytes INTEGER NOT NULL DEFAULT 0,
                        log_tail TEXT NOT NULL DEFAULT '',
                        meta_json TEXT NOT NULL DEFAULT '{}',
                        triage_status TEXT NOT NULL DEFAULT 'queued',
                        triage_json TEXT NOT NULL DEFAULT '{}',
                        triage_error TEXT NOT NULL DEFAULT '',
                        vet_status TEXT NOT NULL DEFAULT 'open',
                        merged_into_id TEXT NOT NULL DEFAULT '',
                        vet_hint TEXT NOT NULL DEFAULT '',
                        ai_ticket_id TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        triaged_at TEXT NOT NULL DEFAULT ''
                    );
                    CREATE INDEX IF NOT EXISTS idx_crashes_cluster ON crashes(cluster_id);
                    CREATE INDEX IF NOT EXISTS idx_crashes_triage ON crashes(triage_status, created_at);
                    CREATE INDEX IF NOT EXISTS idx_crashes_triaged_at ON crashes(triaged_at);

                    CREATE TABLE IF NOT EXISTS reports (
                        id TEXT PRIMARY KEY,
                        tester_id TEXT NOT NULL,
                        tester_name TEXT NOT NULL,
                        category TEXT NOT NULL,
                        title TEXT NOT NULL DEFAULT '',
                        program_id TEXT NOT NULL DEFAULT '',
                        notes TEXT NOT NULL DEFAULT '',
                        git_rev TEXT NOT NULL DEFAULT '',
                        ps5_model TEXT NOT NULL DEFAULT '',
                        sim_fat_slim INTEGER NOT NULL DEFAULT 0,
                        payload_type TEXT NOT NULL DEFAULT 'none',
                        status TEXT NOT NULL DEFAULT 'receiving',
                        triage_status TEXT NOT NULL DEFAULT 'none',
                        vet_status TEXT NOT NULL DEFAULT 'open',
                        merged_into_id TEXT NOT NULL DEFAULT '',
                        vet_hint TEXT NOT NULL DEFAULT '',
                        golden_entry_id TEXT NOT NULL DEFAULT '',
                        ai_ticket_id TEXT NOT NULL DEFAULT '',
                        screenshot_relpath TEXT NOT NULL DEFAULT '',
                        burst_relpaths_json TEXT NOT NULL DEFAULT '[]',
                        payload_relpath TEXT NOT NULL DEFAULT '',
                        replay_relpath TEXT NOT NULL DEFAULT '',
                        replay_seq_relpaths_json TEXT NOT NULL DEFAULT '[]',
                        diff_relpath TEXT NOT NULL DEFAULT '',
                        compressed_sha256 TEXT NOT NULL DEFAULT '',
                        compressed_size INTEGER NOT NULL DEFAULT 0,
                        uncompressed_size INTEGER NOT NULL DEFAULT 0,
                        total_chunks INTEGER NOT NULL DEFAULT 0,
                        received_bytes INTEGER NOT NULL DEFAULT 0,
                        diagnostics_json TEXT NOT NULL DEFAULT '{}',
                        triage_json TEXT NOT NULL DEFAULT '{}',
                        triage_error TEXT NOT NULL DEFAULT '',
                        vuid_count INTEGER NOT NULL DEFAULT 0,
                        nan_count INTEGER NOT NULL DEFAULT 0,
                        mae REAL,
                        diff_pct REAL,
                        psnr_db REAL,
                        tmae REAL,
                        alt_px INTEGER,
                        disk_bytes INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        completed_at TEXT NOT NULL DEFAULT '',
                        triaged_at TEXT NOT NULL DEFAULT ''
                    );
                    CREATE INDEX IF NOT EXISTS idx_reports_triage ON reports(triage_status, created_at);
                    CREATE INDEX IF NOT EXISTS idx_reports_triaged_at ON reports(triaged_at);
                    CREATE INDEX IF NOT EXISTS idx_reports_created ON reports(created_at DESC);

                    CREATE TABLE IF NOT EXISTS pending_replays (
                        report_id TEXT PRIMARY KEY REFERENCES reports(id) ON DELETE CASCADE,
                        publication_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS removals (
                        kind TEXT NOT NULL,
                        item_id TEXT NOT NULL,
                        committed INTEGER NOT NULL DEFAULT 0,
                        journal TEXT NOT NULL,
                        PRIMARY KEY(kind, item_id)
                    );
                    CREATE INDEX IF NOT EXISTS pending_removals ON removals(kind,item_id) WHERE journal!='';

                    CREATE TABLE IF NOT EXISTS report_chunks (
                        report_id TEXT NOT NULL,
                        chunk_idx INTEGER NOT NULL,
                        sha256 TEXT NOT NULL,
                        byte_size INTEGER NOT NULL,
                        relpath TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (report_id, chunk_idx)
                    );

                    CREATE TABLE IF NOT EXISTS ai_queue (
                        id TEXT PRIMARY KEY,
                        seq_num INTEGER NOT NULL,
                        source_kind TEXT NOT NULL,
                        source_id TEXT NOT NULL,
                        priority INTEGER NOT NULL DEFAULT 10,
                        cluster_hits INTEGER NOT NULL DEFAULT 1,
                        category TEXT NOT NULL,
                        title TEXT NOT NULL DEFAULT '',
                        git_rev TEXT NOT NULL DEFAULT '',
                        ps5_model TEXT NOT NULL DEFAULT '',
                        dev_hint TEXT NOT NULL DEFAULT '',
                        status TEXT NOT NULL DEFAULT 'queued',
                        fixed_in_rev TEXT NOT NULL DEFAULT '',
                        payload_path TEXT NOT NULL DEFAULT '',
                        screenshot_path TEXT NOT NULL DEFAULT '',
                        replay_path TEXT NOT NULL DEFAULT '',
                        diff_path TEXT NOT NULL DEFAULT '',
                        triage_summary_json TEXT NOT NULL DEFAULT '{}',
                        untrusted_metadata_json TEXT NOT NULL DEFAULT '{}',
                        verified_rev TEXT NOT NULL DEFAULT '',
                        verified_status TEXT NOT NULL DEFAULT 'none',
                        verified_replay_dir TEXT NOT NULL DEFAULT '',
                        verified_metrics_json TEXT NOT NULL DEFAULT '{}',
                        verified_error TEXT NOT NULL DEFAULT '',
                        verified_at TEXT NOT NULL DEFAULT '',
                        golden_id TEXT NOT NULL DEFAULT '',
                        promoted_at TEXT NOT NULL DEFAULT '',
                        archived_at TEXT NOT NULL DEFAULT '',
                        archive_note TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_ai_queue_status ON ai_queue(status, priority DESC, cluster_hits DESC, seq_num ASC);

                    CREATE TABLE IF NOT EXISTS inbox_copies (
                        bank TEXT PRIMARY KEY,
                        staging TEXT NOT NULL,
                        directory_id TEXT NOT NULL,
                        committed INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE TABLE IF NOT EXISTS golden_promotions (
                        ticket_id TEXT PRIMARY KEY REFERENCES ai_queue(id) ON DELETE CASCADE,
                        report_id TEXT NOT NULL UNIQUE REFERENCES reports(id) ON DELETE CASCADE,
                        entry_id TEXT NOT NULL UNIQUE,
                        bank TEXT NOT NULL,
                        staging TEXT NOT NULL,
                        directory_id TEXT NOT NULL,
                        plan TEXT NOT NULL DEFAULT '',
                        committed INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE TRIGGER IF NOT EXISTS pin_promoting_ticket BEFORE UPDATE ON ai_queue
                        WHEN EXISTS (SELECT 1 FROM golden_promotions WHERE ticket_id=OLD.id AND plan!='' AND committed=0)
                    BEGIN SELECT RAISE(ABORT, 'promotion pending'); END;
                    CREATE TRIGGER IF NOT EXISTS pin_promoting_report BEFORE UPDATE ON reports
                        WHEN EXISTS (SELECT 1 FROM golden_promotions WHERE report_id=OLD.id AND plan!='' AND committed=0)
                    BEGIN SELECT RAISE(ABORT, 'promotion pending'); END;
                    """
                )
                now = utc_now_iso()
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value, updated_at) VALUES ('min_git_rev', ?, ?)",
                    (default_min_git_rev.strip(), now),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value, updated_at) VALUES ('ai_seq', '0', ?)",
                    (now,),
                )
                # Retain an opaque retry identity across worker and server restarts.
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value, updated_at) VALUES ('retry_scope', ?, ?)",
                    (secrets.token_hex(32), now),
                )
                self.retry_scope = validate_hex64(conn.execute(
                    "SELECT value FROM settings WHERE key='retry_scope'").fetchone()[0])
                # Non-destructive migration for existing testers table
                existing_cols = {
                    row["name"] for row in conn.execute("PRAGMA table_info(testers)").fetchall()
                }
                migrations = (
                    ("last_sim_fat_slim", "INTEGER NOT NULL DEFAULT 0"),
                    ("current_state", "TEXT NOT NULL DEFAULT 'offline'"),
                    ("current_title", "TEXT NOT NULL DEFAULT ''"),
                    ("current_program_id", "TEXT NOT NULL DEFAULT ''"),
                    ("presence_updated_at", "TEXT NOT NULL DEFAULT ''"),
                    ("bound_hardware_id", "TEXT NOT NULL DEFAULT ''"),
                    ("bound_at", "INTEGER NOT NULL DEFAULT 0"),
                )
                for col_name, col_def in migrations:
                    if col_name not in existing_cols:
                        conn.execute(f"ALTER TABLE testers ADD COLUMN {col_name} {col_def}")
                if not any(row["name"] == "receiving_since" for row in conn.execute("PRAGMA table_info(reports)")):
                    conn.execute("ALTER TABLE reports ADD COLUMN receiving_since TEXT NOT NULL DEFAULT ''")
                # Non-destructive migration for existing ai_queue table (Processed verification & Golden Bank)
                ai_cols = {
                    row["name"] for row in conn.execute("PRAGMA table_info(ai_queue)").fetchall()
                }
                ai_migrations = (
                    ("verified_rev", "TEXT NOT NULL DEFAULT ''"),
                    ("verified_status", "TEXT NOT NULL DEFAULT 'none'"),
                    ("verified_replay_dir", "TEXT NOT NULL DEFAULT ''"),
                    ("verified_metrics_json", "TEXT NOT NULL DEFAULT '{}'"),
                    ("verified_error", "TEXT NOT NULL DEFAULT ''"),
                    ("verified_at", "TEXT NOT NULL DEFAULT ''"),
                    ("golden_id", "TEXT NOT NULL DEFAULT ''"),
                    ("promoted_at", "TEXT NOT NULL DEFAULT ''"),
                    ("archived_at", "TEXT NOT NULL DEFAULT ''"),
                    ("archive_note", "TEXT NOT NULL DEFAULT ''"),
                )
                for col_name, col_def in ai_migrations:
                    if col_name not in ai_cols:
                        conn.execute(f"ALTER TABLE ai_queue ADD COLUMN {col_name} {col_def}")
                _initialize_statistics(conn)
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def get_min_git_rev(self) -> str:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT value FROM settings WHERE key='min_git_rev'").fetchone()
                return row["value"] if row else ""
            finally:
                conn.close()

    def set_min_git_rev(self, rev: str) -> str:
        clean = (rev or "").strip()
        if len(clean) > 64 or any(c.isspace() for c in clean):
            raise ValueError("invalid git_rev")
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO settings (key, value, updated_at) VALUES ('min_git_rev', ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                    (clean, now),
                )
            finally:
                conn.close()
        return clean

    # ------------------------------------------------------------------
    # Testers & Auth
    # ------------------------------------------------------------------
    def mint_tester(self, name: str, raw_key: str | None = None) -> dict[str, Any]:
        clean_name = " ".join((name or "").strip().split())[:64]
        if not clean_name:
            raise ValueError("tester name is required")
        secret_key = (raw_key or f"mk_{secrets.token_urlsafe(24)}").strip()
        if len(secret_key) < 12:
            raise ValueError("tester key too short")
        tid = str(uuid.uuid4())
        khash = hash_token(secret_key)
        kprefix = secret_key[:10]
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO testers (id, name, key_hash, key_prefix, key_secret, revoked, created_at)
                    VALUES (?, ?, ?, ?, ?, 0, ?)
                    """,
                    (tid, clean_name, khash, kprefix, secret_key, now),
                )
            finally:
                conn.close()
        return {
            "id": tid,
            "name": clean_name,
            "tester_key": secret_key,
            "key_prefix": kprefix,
            "revoked": False,
            "created_at": now,
            "hardware_bound": False,
            "bound_hardware_id": "",
            "bound_hardware_id_prefix": "",
            "bound_at": 0,
        }

    def authenticate_tester(self, token: str) -> dict[str, Any] | None:
        if not token:
            return None
        khash = hash_token(token.strip())
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT id, name, key_prefix, revoked, created_at, last_seen_at, last_git_rev, "
                    "last_ps5_model, bound_hardware_id, bound_at "
                    "FROM testers WHERE key_hash = ?",
                    (khash,),
                ).fetchone()
                return _row_to_dict(row)
            finally:
                conn.close()

    def bind_tester_hardware(self, tester_id: str, hardware_id: str) -> tuple[bool, str]:
        """Atomically bind an unbound tester key to hardware_id (permanent, first-connect-wins)."""
        if not isinstance(hardware_id, str) or not HEX64_RE.fullmatch(hardware_id):
            raise ValueError("invalid hardware_id")
        now_ts = int(time.time())
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "UPDATE testers SET bound_hardware_id = ?, bound_at = ? "
                    "WHERE id = ? AND bound_hardware_id = ''",
                    (hardware_id, now_ts, tester_id),
                )
                row = conn.execute(
                    "SELECT bound_hardware_id FROM testers WHERE id = ?",
                    (tester_id,),
                ).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        current = str(row["bound_hardware_id"]) if row else ""
        return (current == hardware_id, current)

    def touch_tester_seen(
        self,
        tester_id: str,
        git_rev: str = "",
        ps5_model: str = "",
        *,
        sim_fat_slim: bool | None = None,
        session_state: str | None = None,
        game_title: str | None = None,
        program_id: str | None = None,
        play_clock: tuple[str, int] | None = None,
    ) -> None:
        clean_rev = sanitize_single_line(git_rev, 64)
        clean_model = sanitize_single_line(ps5_model, 64)
        now = utc_now_iso()
        sim_val: int | None = None if sim_fat_slim is None else (1 if sim_fat_slim else 0)

        norm_state: str | None = None
        norm_title = ""
        norm_pid = ""
        if session_state is not None:
            st = session_state.strip().lower()
            if st == "closing":
                norm_state = "offline"
                norm_title = ""
                norm_pid = ""
            elif st == "menu":
                norm_state = "menu"
                norm_title = ""
                norm_pid = ""
            elif st == "playing":
                norm_state = "playing"
                norm_title = sanitize_single_line(game_title or "", 160)
                norm_pid = sanitize_single_line(program_id or "", 32)
            elif st == "offline":
                norm_state = "offline"
                norm_title = ""
                norm_pid = ""

        with self._lock:
            conn = self._connect()
            try:
                if play_clock is not None:
                    conn.execute("BEGIN IMMEDIATE")
                    _record_play_clock(conn, tester_id, now, play_clock)
                if norm_state is not None:
                    conn.execute(
                        """
                        UPDATE testers
                        SET last_seen_at = ?,
                            last_git_rev = CASE WHEN ? != '' THEN ? ELSE last_git_rev END,
                            last_ps5_model = CASE WHEN ? != '' THEN ? ELSE last_ps5_model END,
                            last_sim_fat_slim = CASE WHEN ? IS NOT NULL THEN ? ELSE last_sim_fat_slim END,
                            current_state = ?,
                            current_title = ?,
                            current_program_id = ?,
                            presence_updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            now,
                            clean_rev, clean_rev,
                            clean_model, clean_model,
                            sim_val, sim_val if sim_val is not None else 0,
                            norm_state,
                            norm_title,
                            norm_pid,
                            now,
                            tester_id,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE testers
                        SET last_seen_at = ?,
                            last_git_rev = CASE WHEN ? != '' THEN ? ELSE last_git_rev END,
                            last_ps5_model = CASE WHEN ? != '' THEN ? ELSE last_ps5_model END,
                            last_sim_fat_slim = CASE WHEN ? IS NOT NULL THEN ? ELSE last_sim_fat_slim END
                        WHERE id = ?
                        """,
                        (
                            now,
                            clean_rev, clean_rev,
                            clean_model, clean_model,
                            sim_val, sim_val if sim_val is not None else 0,
                            tester_id,
                        ),
                    )
                if play_clock is not None:
                    conn.execute("COMMIT")
            finally:
                conn.close()

    def revoke_tester(self, tester_id: str) -> bool:
        tid = validate_uuid(tester_id)
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "UPDATE testers SET revoked = 1, revoked_at = ?, "
                    "current_state = 'offline', current_title = '', current_program_id = '' "
                    "WHERE id = ?",
                    (now, tid),
                )
                return cur.rowcount > 0
            finally:
                conn.close()

    def _format_tester_row(
        self,
        row: sqlite3.Row,
        now_utc: dt.datetime,
        online_window_sec: int = DEFAULT_ONLINE_WINDOW_SEC,
    ) -> dict[str, Any]:
        d = dict(row)
        tid = str(d["id"])
        revoked = bool(d["revoked"])
        raw_state = str(d.get("current_state") or "offline")
        if raw_state not in VALID_SESSION_STATES:
            raw_state = "offline"
        seen_dt = _parse_utc_iso(str(d.get("presence_updated_at") or d.get("last_seen_at") or ""))
        seen_ago: int | None = None
        if seen_dt is not None:
            seen_ago = max(0, int((now_utc - seen_dt).total_seconds()))
        is_online = (
            not revoked
            and raw_state in ("menu", "playing")
            and seen_ago is not None
            and seen_ago <= online_window_sec
        )
        effective_state = raw_state if is_online else "offline"
        bound_hwid = str(d.get("bound_hardware_id") or "")
        bound_at = int(d.get("bound_at") or 0)
        return {
            "id": tid,
            "short_id": tid[:8],
            "name": d["name"],
            "key_prefix": d["key_prefix"],
            "revoked": revoked,
            "created_at": d["created_at"],
            "revoked_at": d["revoked_at"],
            "last_seen_at": d["last_seen_at"],
            "last_git_rev": d["last_git_rev"],
            "last_ps5_model": d["last_ps5_model"],
            "last_sim_fat_slim": bool(d.get("last_sim_fat_slim", 0)),
            "hardware_bound": bool(bound_hwid),
            "bound_hardware_id": bound_hwid,
            "bound_hardware_id_prefix": bound_hwid[:8] if bound_hwid else "",
            "bound_at": bound_at,
            "is_online": is_online,
            "session_state": effective_state,
            "current_title": str(d.get("current_title") or "") if effective_state == "playing" else "",
            "current_program_id": str(d.get("current_program_id") or "") if effective_state == "playing" else "",
            "presence_updated_at": str(d.get("presence_updated_at") or ""),
            "seen_seconds_ago": seen_ago,
        }

    def list_testers(self, online_window_sec: int = DEFAULT_ONLINE_WINDOW_SEC) -> list[dict[str, Any]]:
        now_utc = dt.datetime.now(dt.timezone.utc)
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id, name, key_prefix, revoked, created_at, revoked_at, last_seen_at, "
                    "last_git_rev, last_ps5_model, last_sim_fat_slim, current_state, current_title, "
                    "current_program_id, presence_updated_at, bound_hardware_id, bound_at "
                    "FROM testers ORDER BY created_at DESC"
                ).fetchall()
                return [self._format_tester_row(r, now_utc, online_window_sec) for r in rows]
            finally:
                conn.close()

    def list_statistics(self) -> list[dict[str, Any]]:
        """Return counts by tester identity without keys, session IDs or game metadata."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("""
                    SELECT t.id, t.name, t.revoked, s.tracking_since, s.active_ms, s.tracking_limited,
                           s.reports, s.crashes, s.interruptions,
                           COALESCE(s.reports_total, 0) AS reports_total,
                           COALESCE(s.crashes_total, 0) AS crashes_total,
                           COALESCE(s.interruptions_total, 0) AS interruptions_total
                      FROM testers t LEFT JOIN tester_statistics s ON t.id=s.tester_id
                     ORDER BY t.name COLLATE NOCASE, t.id
                """)
                return [dict(r, revoked=bool(r["revoked"]), tracking_limited=bool(r["tracking_limited"]))
                        for r in rows]
            finally:
                conn.close()

    def list_connected_testers(self, online_window_sec: int = DEFAULT_ONLINE_WINDOW_SEC) -> list[dict[str, Any]]:
        online = [t for t in self.list_testers(online_window_sec=online_window_sec) if t["is_online"]]
        online.sort(
            key=lambda t: (
                0 if t["session_state"] == "playing" else 1,
                t["seen_seconds_ago"] if t["seen_seconds_ago"] is not None else 999999,
                t["name"].lower(),
            )
        )
        return online

    def get_tester_ini(self, tester_id: str, server_url: str, fallback_ip: str = "") -> tuple[str, str] | None:
        tid = validate_uuid(tester_id)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT name, key_secret, revoked FROM testers WHERE id = ?",
                    (tid,),
                ).fetchone()
                if row is None or row["revoked"] or not row["key_secret"]:
                    return None
                lines = [
                    "# Mariachii Closed Dev-Tester Configuration",
                    "[tester]",
                    f"server_url = {server_url.rstrip('/')}",
                    f"tester_key = {row['key_secret']}",
                ]
                if fallback_ip.strip():
                    lines.append(f"fallback_ip = {fallback_ip.strip()}")
                lines.append("")
                return row["name"], "\n".join(lines)
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Crashes & Clustering
    # ------------------------------------------------------------------
    def create_crash(
        self,
        *,
        crash_id: str,
        tester_id: str,
        tester_name: str,
        kind: str,
        git_rev: str,
        ps5_model: str,
        sim_fat_slim: bool,
        program_id: str,
        title: str,
        fault_kind: str,
        fault_addr: str,
        sha256: str,
        bundle_relpath: str,
        bundle_bytes: int,
        log_tail: str,
        meta_obj: dict[str, Any],
        wire_meta: bytes | None = None,
    ) -> dict[str, Any]:
        cid = validate_uuid(crash_id)
        if kind not in VALID_CRASH_KINDS:
            raise ValueError(f"invalid crash kind: {kind!r}")
        # An interruption has no attachment. Keep its exact verified UTF-8
        # document so a read-only audit can reproduce the sender's digest.
        metadata = _json_dumps(meta_obj)
        if wire_meta is not None:
            try:
                document = wire_meta.decode("utf-8")
                if json.loads(document) == meta_obj:
                    metadata = document
            except ValueError:
                pass  # Legacy JSON encodings retain the normalized representation.
        pid_hash = compute_program_id_hash(program_id)
        clean_fk = sanitize_single_line(fault_kind or ("UncleanExit" if kind == "unclean_exit" else "Unknown"), 64) or "Unknown"
        clean_addr = sanitize_single_line(fault_addr or "0x0", 64) or "0x0"
        clean_rev = sanitize_single_line(git_rev or "unknown", 64) or "unknown"
        clean_model = sanitize_single_line(ps5_model, 64)
        clean_pid = sanitize_single_line(program_id, 32)
        cluster_id = compute_cluster_id(clean_rev, clean_fk, clean_addr, pid_hash)
        triage_status = "done" if kind == "unclean_exit" else "queued"
        now = utc_now_iso()

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO crashes (
                        id, cluster_id, tester_id, tester_name, kind, git_rev, ps5_model, sim_fat_slim,
                        program_id, program_id_hash, title, fault_kind, fault_addr, sha256,
                        bundle_relpath, bundle_bytes, log_tail, meta_json, triage_status, created_at,
                        triaged_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        cluster_id,
                        tester_id,
                        tester_name,
                        kind,
                        clean_rev,
                        clean_model,
                        1 if sim_fat_slim else 0,
                        clean_pid,
                        pid_hash,
                        title[:160],
                        clean_fk,
                        clean_addr,
                        sha256,
                        bundle_relpath,
                        int(bundle_bytes),
                        log_tail[:65536],
                        metadata,
                        triage_status,
                        now,
                        now if triage_status == "done" else "",
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO crash_clusters (
                        cluster_id, git_rev, fault_kind, fault_addr, program_id_hash, title,
                        total_hits, unique_testers, triage_status, first_seen_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?)
                    ON CONFLICT(cluster_id) DO UPDATE SET
                        last_seen_at = excluded.last_seen_at,
                        title = CASE WHEN crash_clusters.title = '' THEN excluded.title ELSE crash_clusters.title END
                    """,
                    (cluster_id, clean_rev, clean_fk, clean_addr, pid_hash, title[:160], triage_status, now, now),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO crash_cluster_testers (cluster_id, tester_id) VALUES (?, ?)",
                    (cluster_id, tester_id),
                )
                hits_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM crashes WHERE cluster_id = ?",
                    (cluster_id,),
                ).fetchone()
                uniq_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM crash_cluster_testers WHERE cluster_id = ?",
                    (cluster_id,),
                ).fetchone()
                total_hits = int(hits_row["c"])
                unique_testers = int(uniq_row["c"])
                conn.execute(
                    "UPDATE crash_clusters SET total_hits = ?, unique_testers = ? WHERE cluster_id = ?",
                    (total_hits, unique_testers, cluster_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

        return {
            "crash_id": cid,
            "cluster_id": cluster_id,
            "cluster_hits": total_hits,
            "unique_testers": unique_testers,
            "triage_status": triage_status,
            "created_at": now,
        }

    def get_crash(self, crash_id: str) -> dict[str, Any] | None:
        cid = validate_uuid(crash_id)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT c.*, cl.total_hits AS cluster_hits, cl.unique_testers AS cluster_unique_testers
                    FROM crashes c
                    LEFT JOIN crash_clusters cl ON cl.cluster_id = c.cluster_id
                    WHERE c.id = ?
                    """,
                    (cid,),
                ).fetchone()
                if row is None:
                    return None
                d = dict(row)
                d["sim_fat_slim"] = bool(d["sim_fat_slim"])
                d["meta"] = _json_loads(d.pop("meta_json", "{}"), {})
                d["triage"] = _json_loads(d.pop("triage_json", "{}"), {})
                return d
            finally:
                conn.close()

    def list_crashes(
        self,
        *,
        limit: int = 100,
        vet_status: str = "",
        git_rev: str = "",
        search: str = "",
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if vet_status:
            clauses.append("c.vet_status = ?")
            params.append(vet_status)
        if git_rev:
            clauses.append("c.git_rev = ?")
            params.append(git_rev)
        if search:
            clauses.append("(c.title LIKE ? OR c.fault_kind LIKE ? OR c.tester_name LIKE ? OR c.cluster_id LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 500)))
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"""
                    SELECT c.id, c.cluster_id, c.tester_id, c.tester_name, c.kind, c.git_rev,
                           c.ps5_model, c.sim_fat_slim, c.program_id, c.program_id_hash, c.title,
                           c.fault_kind, c.fault_addr, c.bundle_bytes, c.triage_status, c.triage_error,
                           c.vet_status, c.merged_into_id, c.vet_hint, c.ai_ticket_id,
                           c.created_at, c.triaged_at,
                           COALESCE(cl.total_hits, 1) AS cluster_hits,
                           COALESCE(cl.unique_testers, 1) AS cluster_unique_testers
                    FROM crashes c
                    LEFT JOIN crash_clusters cl ON cl.cluster_id = c.cluster_id
                    {where}
                    ORDER BY c.created_at DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
                out = []
                for r in rows:
                    d = dict(r)
                    d["sim_fat_slim"] = bool(d["sim_fat_slim"])
                    out.append(d)
                return out
            finally:
                conn.close()

    def list_clusters(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM crash_clusters ORDER BY total_hits DESC, last_seen_at DESC LIMIT ?",
                    (max(1, min(limit, 500)),),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Reports & Chunked Uploads
    # ------------------------------------------------------------------
    def create_report(
        self,
        *,
        report_id: str,
        tester_id: str,
        tester_name: str,
        category: str,
        title: str,
        program_id: str,
        notes: str,
        git_rev: str,
        ps5_model: str,
        sim_fat_slim: bool,
        payload_type: str,
        screenshot_relpath: str,
        burst_relpaths: list[str],
        diagnostics: dict[str, Any],
        disk_bytes: int,
        has_deferred_bursts: bool = False,
    ) -> dict[str, Any]:
        rid = validate_uuid(report_id)
        if category not in VALID_CATEGORIES:
            raise ValueError(f"invalid category: {category!r}")
        if payload_type not in VALID_PAYLOAD_TYPES:
            raise ValueError(f"invalid payload_type: {payload_type!r}")
        clean_pid = sanitize_single_line(program_id, 32)
        clean_rev = sanitize_single_line(git_rev, 64)
        clean_model = sanitize_single_line(ps5_model, 64)
        status = "receiving"
        triage_status = "none"
        immediate_done = payload_type == "none" and not has_deferred_bursts
        if immediate_done:
            item = {"diagnostics": diagnostics, "category": category, "payload_type": payload_type,
                    "screenshot_relpath": screenshot_relpath, "burst_relpaths": burst_relpaths}
            item["frames"] = report_frames(item)
            status = "partial" if report_evidence(item)["partial"] else "done"
        now = utc_now_iso()
        completed_at = now if immediate_done else ""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO reports (
                        id, tester_id, tester_name, category, title, program_id, notes,
                        git_rev, ps5_model, sim_fat_slim, payload_type, status, triage_status,
                        screenshot_relpath, burst_relpaths_json, diagnostics_json, disk_bytes,
                        created_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rid,
                        tester_id,
                        tester_name,
                        category,
                        title[:160],
                        clean_pid,
                        notes[:8192],
                        clean_rev,
                        clean_model,
                        1 if sim_fat_slim else 0,
                        payload_type,
                        status,
                        triage_status,
                        screenshot_relpath,
                        _json_dumps(burst_relpaths),
                        _json_dumps(diagnostics),
                        int(disk_bytes),
                        now,
                        completed_at,
                    ),
                )
                self._audio_counts.pop(rid, None)
            finally:
                conn.close()
        return {
            "report_id": rid,
            "status": status,
            "triage_status": triage_status,
            "created_at": now,
        }

    def add_burst_relpath(self, report_id: str, relpath: str, byte_size: int) -> None:
        rid = validate_uuid(report_id)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT burst_relpaths_json, disk_bytes FROM reports WHERE id = ?", (rid,)
                ).fetchone()
                if row is None:
                    raise KeyError("report not found")
                existing = _json_loads(row["burst_relpaths_json"], [])
                if relpath in existing:
                    return
                existing.append(relpath)
                def _burst_key(p: str) -> tuple[int, str]:
                    m = BURST_NAME_RE.fullmatch(Path(p).name)
                    return (int(m[1]) if m else 999, p)
                existing.sort(key=_burst_key)
                conn.execute(
                    "UPDATE reports SET burst_relpaths_json = ?, disk_bytes = disk_bytes + ? WHERE id = ?",
                    (_json_dumps(existing), int(byte_size), rid),
                )
            finally:
                conn.close()

    def complete_no_payload_report(self, report_id: str) -> dict[str, Any]:
        rid = validate_uuid(report_id)
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM reports WHERE id = ?", (rid,)).fetchone()
                if row is None:
                    raise KeyError("report not found")
                view = self._report_view(row)
                status = "partial" if view["evidence"]["partial"] else "done"
                conn.execute(
                    "UPDATE reports SET status = ?, completed_at = ? WHERE id = ? AND completed_at = ''",
                    (status, now, rid),
                )
                return {"report_id": rid, "status": status, "evidence": view["evidence"]}
            finally:
                conn.close()

    def _report_view(self, row: sqlite3.Row, *, summary: bool = False) -> dict[str, Any]:
        """Keep the inbox and inspector consistent, including records from older hubs."""
        d = dict(row)
        d["sim_fat_slim"] = bool(d["sim_fat_slim"])
        d["burst_relpaths"] = _json_loads(d.pop("burst_relpaths_json", "[]"), [])
        d["replay_seq_relpaths"] = _json_loads(d.pop("replay_seq_relpaths_json", "[]"), [])
        if summary:
            card = {k: v for k, v in d.items() if k not in ("diagnostics_json", "triage_json", "payload_relpath")}
            if d["category"] == "audio_input_softlock":
                if card.get("symptom") not in REPORT_SYMPTOMS:
                    card["symptom"] = ""
                card["audio_frames"] = card.get("audio_frames") or 0
            else:
                card.pop("symptom", None)
                card.pop("audio_frames", None)
            if d["status"] != "done":
                return card
        rid = d["id"]
        d["diagnostics"] = _json_loads(d.pop("diagnostics_json", "{}"), {})
        if not isinstance(d["diagnostics"], dict):
            d["diagnostics"] = {}
        d["triage"] = _json_loads(d.pop("triage_json", "{}"), {})
        receipt = d["diagnostics"].get("receipt")
        capture = d["diagnostics"].get("capture")
        missing = ""
        # The old receiver had no separate field for the original pause
        # picture. Only split an explicitly tagged spare attachment.
        if (receipt is None and isinstance(capture, dict) and capture.get("paused_attachment") == "burst_7"
                and not capture.get("paused_fallback") and isinstance(capture.get("native_frame_ids"), list)
                and len(capture["native_frame_ids"]) <= 8):
            paused = f"reports/{rid}/burst_7.png"
            if d["burst_relpaths"].count(paused) == 1 and _available(self.data_dir, paused):
                d["paused_relpath"] = paused
            else:
                missing = "Paused image unavailable"
            d["burst_relpaths"] = [p for p in d["burst_relpaths"] if p != paused]
        d["frames"] = report_frames(d, self.data_dir)
        d["evidence"] = report_evidence(d)
        if isinstance(receipt, dict) and "paused.png" in receipt.get("sha256", {}):
            paused = f"reports/{rid}/paused.png"
            if _available(self.data_dir, paused):
                d["paused_relpath"] = paused
            else:
                missing = "Paused image unavailable"
        if d["completed_at"] and d["payload_type"] != "none" and not _available(
                self.data_dir, d["payload_relpath"], d["compressed_size"]):
            missing = "Replay file missing or incomplete"
        if missing:
            d["evidence"].update(partial=True, reason=missing)
        if d["evidence"]["partial"] and d["status"] == "done":
            d["status"] = "partial"
            if d["triage_status"] == "done":
                d["triage_status"] = "partial"
        if summary:
            card.update(status=d["status"], triage_status=d["triage_status"])
            return card
        return d

    def get_report(self, report_id: str) -> dict[str, Any] | None:
        rid = validate_uuid(report_id)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM reports WHERE id = ?", (rid,)).fetchone()
                if row is None:
                    return None
                d = self._report_view(row)
                chunks = conn.execute(
                    "SELECT chunk_idx, sha256, byte_size, relpath FROM report_chunks "
                    "WHERE report_id = ? ORDER BY chunk_idx ASC",
                    (rid,),
                ).fetchall()
                d["chunks"] = [dict(c) for c in chunks]
                return d
            finally:
                conn.close()

    def get_report_resume_status(self, report_id: str) -> dict[str, Any] | None:
        rid = validate_uuid(report_id)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT id, tester_id, status, triage_status, received_bytes, payload_type, diagnostics_json, "
                    "completed_at, compressed_sha256, compressed_size, uncompressed_size "
                    "FROM reports WHERE id = ?",
                    (rid,),
                ).fetchone()
                if row is None:
                    return None
                chunks = conn.execute(
                    "SELECT chunk_idx, byte_size FROM report_chunks WHERE report_id = ? ORDER BY chunk_idx ASC",
                    (rid,),
                ).fetchall()
                diagnostics = _json_loads(row["diagnostics_json"], {})
                receipt = diagnostics.get("receipt") if isinstance(diagnostics, dict) else None
                large_bytes = 0
                if isinstance(receipt, dict) and receipt.get("large_replay") is True:
                    size = receipt.get("compressed_size")
                    if type(size) is int and 0 < size <= LARGE_PACKED_BYTES:
                        large_bytes = size
                return {
                    "report_id": row["id"],
                    "tester_id": row["tester_id"],
                    "large_packed_bytes": large_bytes,
                    "uploaded": bool(row["completed_at"]),
                    "compressed_sha256": row["compressed_sha256"],
                    "compressed_size": row["compressed_size"],
                    "uncompressed_size": row["uncompressed_size"],
                    "status": row["status"],
                    "triage_status": row["triage_status"],
                    "payload_type": row["payload_type"],
                    "received_chunks": [int(c["chunk_idx"]) for c in chunks],
                    "received_bytes": int(sum(c["byte_size"] for c in chunks)),
                }
            finally:
                conn.close()

    def get_chunk_sha256(self, report_id: str, chunk_idx: int) -> str | None:
        rid = validate_uuid(report_id)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT sha256 FROM report_chunks WHERE report_id = ? AND chunk_idx = ?",
                    (rid, chunk_idx),
                ).fetchone()
                return str(row["sha256"]) if row is not None else None
            finally:
                conn.close()

    def record_chunk(
        self,
        *,
        report_id: str,
        chunk_idx: int,
        sha256: str,
        byte_size: int,
        relpath: str,
        stage_tmp_path: Path | None = None,
        final_part_path: Path | None = None,
    ) -> dict[str, Any]:
        rid = validate_uuid(report_id)
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT sha256, byte_size FROM report_chunks WHERE report_id = ? AND chunk_idx = ?",
                    (rid, chunk_idx),
                ).fetchone()
                if existing is not None:
                    if existing["sha256"] != sha256:
                        conn.execute("ROLLBACK")
                        raise ValueError("chunk index already exists with different sha256")
                    if stage_tmp_path is not None and final_part_path is not None and not final_part_path.is_file():
                        os.replace(stage_tmp_path, final_part_path)
                else:
                    if stage_tmp_path is not None and final_part_path is not None:
                        os.replace(stage_tmp_path, final_part_path)
                    conn.execute(
                        """
                        INSERT INTO report_chunks (report_id, chunk_idx, sha256, byte_size, relpath, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (rid, chunk_idx, sha256, int(byte_size), relpath, now),
                    )
                tot_row = conn.execute(
                    "SELECT COALESCE(SUM(byte_size), 0) AS tot FROM report_chunks WHERE report_id = ?",
                    (rid,),
                ).fetchone()
                total_received = int(tot_row["tot"])
                conn.execute(
                    "UPDATE reports SET received_bytes = ? WHERE id = ?",
                    (total_received, rid),
                )
                conn.execute("COMMIT")
                return {"received_bytes": total_received}
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def set_receiving_state(self, report_id: str, state: str) -> bool:
        """Terminate a partial transfer, or resume the same incident on explicit retry."""
        rid = validate_uuid(report_id)
        if state not in ("receiving", "interrupted", "rejected"):
            raise ValueError("Invalid transfer state")
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                changed = conn.execute(
                    "UPDATE reports SET status = ?, received_bytes = 0, receiving_since = ? WHERE id = ? "
                    "AND completed_at = '' AND status IN ('receiving','interrupted','rejected')",
                    (state, utc_now_iso() if state == "receiving" else "", rid),
                ).rowcount
                if changed:
                    conn.execute("DELETE FROM report_chunks WHERE report_id = ?", (rid,))
                conn.execute("COMMIT")
            finally:
                conn.close()
            if changed:
                shutil.rmtree(self.data_dir / "tmp_chunks" / rid, ignore_errors=True)
            return bool(changed)

    def expire_receiving(self, age_seconds: int = 3600, *, keep: tuple[str, ...] = ()) -> None:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT r.id FROM reports r LEFT JOIN report_chunks c ON c.report_id = r.id "
                    "WHERE r.status = 'receiving' GROUP BY r.id "
                    "HAVING unixepoch('now') - unixepoch(COALESCE(MAX(c.created_at), "
                    "NULLIF(r.receiving_since, ''), r.created_at)) > ?",
                    (age_seconds,),
                ).fetchall()
            finally:
                conn.close()
            for row in rows:
                if row["id"] not in keep:
                    self.set_receiving_state(row["id"], "interrupted")

    def complete_report(
        self,
        *,
        report_id: str,
        payload_type: str,
        payload_relpath: str,
        compressed_sha256: str,
        compressed_size: int,
        uncompressed_size: int,
        total_chunks: int,
        disk_bytes_delta: int,
    ) -> dict[str, Any]:
        rid = validate_uuid(report_id)
        now = utc_now_iso()
        triage_status = "none" if payload_type == "none" else "queued"
        status = "done" if payload_type == "none" else "queued"
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    UPDATE reports
                    SET payload_type = ?,
                        payload_relpath = ?,
                        compressed_sha256 = ?,
                        compressed_size = ?,
                        uncompressed_size = ?,
                        total_chunks = ?,
                        status = ?,
                        triage_status = ?,
                        disk_bytes = disk_bytes + ?,
                        completed_at = ?
                    WHERE id = ?
                    """,
                    (
                        payload_type,
                        payload_relpath,
                        compressed_sha256,
                        int(compressed_size),
                        int(uncompressed_size),
                        int(total_chunks),
                        status,
                        triage_status,
                        int(disk_bytes_delta),
                        now,
                        rid,
                    ),
                )
                conn.execute("DELETE FROM report_chunks WHERE report_id = ?", (rid,))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return {"report_id": rid, "status": status, "triage_status": triage_status, "completed_at": now}

    def _inspect_audio(self, rid: str, raw: str) -> int:
        # A report's submitted media is immutable. Cache only the count, never
        # the recording. Historical rows use the same checks on their first poll.
        diagnostics = _json_loads(raw, {})
        count = _audio_frame_count(diagnostics) if isinstance(diagnostics, dict) else 0
        if len(self._audio_counts) >= 1024:
            self._audio_counts.pop(next(iter(self._audio_counts)))
        self._audio_counts[rid] = count
        return count

    def list_reports(
        self,
        *,
        limit: int = 100,
        category: str = "",
        vet_status: str = "",
        ps5_model: str = "",
        search: str = "",
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        symptom = """CASE WHEN category='audio_input_softlock' AND json_valid(diagnostics_json)
                          THEN json_extract(diagnostics_json, '$.capture.symptom') END"""
        if category in REPORT_SYMPTOMS:
            clauses.append(f"{symptom} = ?")
            params.append(category)
        elif category:
            clauses.append("category = ?")
            params.append(category)
        if vet_status:
            clauses.append("vet_status = ?")
            params.append(vet_status)
        if ps5_model:
            clauses.append("ps5_model = ?")
            params.append(ps5_model)
        if search:
            clauses.append("(title LIKE ? OR notes LIKE ? OR tester_name LIKE ? OR git_rev LIKE ? OR id LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like, like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 500)))
        with self._lock:
            conn = self._connect()
            try:
                # COALESCE short-circuits before passing any PCM to Python on
                # subsequent polls. No raw clip is returned by the projection.
                conn.create_function("cached_audio_frames", 1, self._audio_counts.get)
                conn.create_function("inspect_audio", 2, self._inspect_audio)
                rows = conn.execute(
                    f"""
                    SELECT id, tester_id, tester_name, category, title, program_id, notes,
                           {symptom} AS symptom,
                           CASE WHEN {symptom}='audio'
                                THEN COALESCE(cached_audio_frames(id), inspect_audio(id, diagnostics_json))
                                ELSE 0 END AS audio_frames,
                           git_rev, ps5_model, sim_fat_slim, payload_type, status, triage_status,
                           vet_status, merged_into_id, vet_hint, golden_entry_id, ai_ticket_id,
                           screenshot_relpath, burst_relpaths_json, replay_relpath,
                           payload_relpath,
                           CASE WHEN status='done' AND json_valid(diagnostics_json)
                                THEN json_remove(diagnostics_json, '$.audio.clip') END AS diagnostics_json,
                           triage_json,
                           replay_seq_relpaths_json, diff_relpath, compressed_size, uncompressed_size,
                           vuid_count, nan_count, mae, diff_pct, psnr_db, tmae, alt_px,
                           triage_error, created_at, completed_at, triaged_at
                    FROM reports
                    {where}
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
            finally:
                conn.close()
        # File availability checks may touch a sleeping drive. Never wait on
        # those checks while holding the writers' lock.
        return [self._report_view(row, summary=True) for row in rows]

    # ------------------------------------------------------------------
    # Triage Worker Claims & Completion
    # ------------------------------------------------------------------
    def requeue_orphaned_triage(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                c1 = conn.execute(
                    "UPDATE reports SET triage_status = 'queued', "
                    "status = CASE WHEN status = 'running' THEN 'queued' ELSE status END "
                    "WHERE triage_status = 'running'"
                ).rowcount
                c2 = conn.execute(
                    "UPDATE crashes SET triage_status = 'queued' WHERE triage_status = 'running' AND kind = 'mcrash'"
                ).rowcount
                conn.execute("COMMIT")
                return int(c1 + c2)
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def claim_next_triage_job(self) -> tuple[str, dict[str, Any]] | None:
        """Atomically claim the oldest queued report or .mcrash job."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                r_row = conn.execute(
                    "SELECT id FROM reports WHERE triage_status = 'queued' ORDER BY created_at ASC LIMIT 1"
                ).fetchone()
                if r_row is not None:
                    rid = r_row["id"]
                    conn.execute(
                        "UPDATE reports SET triage_status = 'running', status = 'running' WHERE id = ?",
                        (rid,),
                    )
                    conn.execute("COMMIT")
                    return "report", self.get_report(rid)  # type: ignore[return-value]

                c_row = conn.execute(
                    "SELECT id FROM crashes WHERE triage_status = 'queued' AND kind = 'mcrash' "
                    "ORDER BY created_at ASC LIMIT 1"
                ).fetchone()
                if c_row is not None:
                    cid = c_row["id"]
                    conn.execute(
                        "UPDATE crashes SET triage_status = 'running' WHERE id = ?",
                        (cid,),
                    )
                    conn.execute("COMMIT")
                    return "crash", self.get_crash(cid)  # type: ignore[return-value]

                conn.execute("COMMIT")
                return None
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def prepare_replay(self, report_id: str, publication: dict[str, Any]) -> None:
        """Commit the output identity before the worker publishes its directory."""
        with self._lock:
            conn = self._connect()
            try:
                count = conn.execute(
                    "INSERT INTO pending_replays SELECT id, ? FROM reports WHERE id=? AND triage_status='running'",
                    (_json_dumps(publication), validate_uuid(report_id)),
                ).rowcount
                if count != 1:
                    raise ValueError("Replay job no longer active")
            finally:
                conn.close()

    def pending_replay(self, report_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT publication_json FROM pending_replays WHERE report_id=?",
                                   (validate_uuid(report_id),)).fetchone()
                return json.loads(row[0]) if row else None
            finally:
                conn.close()

    def finish_report_triage(
        self,
        *,
        report_id: str,
        triage_status: str,
        triage_obj: dict[str, Any],
        triage_error: str = "",
        replay_relpath: str = "",
        replay_seq_relpaths: list[str] | None = None,
        diff_relpath: str = "",
        vuid_count: int = 0,
        nan_count: int = 0,
        mae: float | None = None,
        diff_pct: float | None = None,
        psnr_db: float | None = None,
        tmae: float | None = None,
        alt_px: int | None = None,
        disk_bytes_delta: int = 0,
    ) -> None:
        rid = validate_uuid(report_id)
        now = utc_now_iso()
        final_status = triage_status if triage_status in ("done", "partial") else "failed"
        if triage_status == "done" and triage_obj.get("partial"):
            final_status = "partial"
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                updated = conn.execute(
                    """
                    UPDATE reports
                    SET triage_status = ?,
                        status = ?,
                        triage_json = ?,
                        triage_error = ?,
                        replay_relpath = ?,
                        replay_seq_relpaths_json = ?,
                        diff_relpath = ?,
                        vuid_count = ?,
                        nan_count = ?,
                        mae = ?,
                        diff_pct = ?,
                        psnr_db = ?,
                        tmae = ?,
                        alt_px = ?,
                        disk_bytes = disk_bytes + ?,
                        triaged_at = ?
                    WHERE id = ? AND triage_status = 'running'
                    """,
                    (
                        triage_status,
                        final_status,
                        _json_dumps(triage_obj),
                        triage_error[:16384],
                        replay_relpath,
                        _json_dumps(replay_seq_relpaths or []),
                        diff_relpath,
                        int(vuid_count),
                        int(nan_count),
                        mae,
                        diff_pct,
                        psnr_db,
                        tmae,
                        alt_px,
                        int(disk_bytes_delta),
                        now,
                        rid,
                    ),
                ).rowcount
                if updated:
                    conn.execute("DELETE FROM pending_replays WHERE report_id=?", (rid,))
                conn.execute("COMMIT")
            finally:
                conn.close()

    def finish_crash_triage(
        self,
        *,
        crash_id: str,
        triage_status: str,
        triage_obj: dict[str, Any],
        triage_error: str = "",
        fault_kind_override: str = "",
        fault_addr_override: str = "",
    ) -> None:
        cid = validate_uuid(crash_id)
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT cluster_id, git_rev, program_id_hash, fault_kind, fault_addr FROM crashes WHERE id = ?",
                    (cid,),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return
                conn.execute(
                    """
                    UPDATE crashes
                    SET triage_status = ?,
                        triage_json = ?,
                        triage_error = ?,
                        fault_kind = CASE WHEN ? != '' THEN ? ELSE fault_kind END,
                        fault_addr = CASE WHEN ? != '' THEN ? ELSE fault_addr END,
                        triaged_at = ?
                    WHERE id = ?
                    """,
                    (
                        triage_status,
                        _json_dumps(triage_obj),
                        triage_error[:16384],
                        fault_kind_override,
                        fault_kind_override[:64],
                        fault_addr_override,
                        fault_addr_override[:64],
                        now,
                        cid,
                    ),
                )
                conn.execute(
                    "UPDATE crash_clusters SET triage_status = ? WHERE cluster_id = ?",
                    (triage_status, row["cluster_id"]),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def get_triaged_since(self, since_iso: str) -> list[dict[str, Any]]:
        """Return lightweight notifications for recently triaged items (used for WS push)."""
        with self._lock:
            conn = self._connect()
            try:
                out: list[dict[str, Any]] = []
                for r in conn.execute(
                    "SELECT id, triage_status, triaged_at FROM reports WHERE triaged_at >= ? ORDER BY triaged_at ASC",
                    (since_iso,),
                ).fetchall():
                    out.append({"kind": "report", "id": r["id"], "triage_status": r["triage_status"], "triaged_at": r["triaged_at"]})
                for c in conn.execute(
                    "SELECT id, triage_status, triaged_at FROM crashes WHERE triaged_at >= ? ORDER BY triaged_at ASC",
                    (since_iso,),
                ).fetchall():
                    out.append({"kind": "crash", "id": c["id"], "triage_status": c["triage_status"], "triaged_at": c["triaged_at"]})
                return out
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Vetting, Golden Bank & AI Queue
    # ------------------------------------------------------------------
    def vet_item(
        self,
        *,
        kind: str,
        item_id: str,
        action: str,
        hint: str = "",
        target_id: str = "",
        qa_dir: Path | None = None,
    ) -> dict[str, Any]:
        if action not in VALID_VET_ACTIONS:
            raise ValueError(f"invalid vet action: {action!r}")
        if kind not in ("report", "crash"):
            raise ValueError(f"invalid item kind: {kind!r}")
        clean_id = validate_uuid(item_id)
        clean_hint = (hint or "").strip()[:2048]
        now = utc_now_iso()

        if action == "golden":
            return self._promote_to_golden(kind=kind, item_id=clean_id, hint=clean_hint, qa_dir=qa_dir)

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                table = "reports" if kind == "report" else "crashes"
                row = conn.execute(f"SELECT * FROM {table} WHERE id = ?", (clean_id,)).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"{kind} {clean_id} not found")

                if action == "dismiss":
                    conn.execute(
                        f"UPDATE {table} SET vet_status = 'dismissed', vet_hint = ? WHERE id = ?",
                        (clean_hint, clean_id),
                    )
                    conn.execute("COMMIT")
                    return {"ok": True, "kind": kind, "id": clean_id, "vet_status": "dismissed"}

                if action == "merge":
                    clean_target = (target_id or "").strip()
                    if not clean_target or conn.execute(
                            "SELECT 1 FROM removals WHERE item_id=?", (clean_target.lower(),)).fetchone():
                        raise ValueError("A current merge target is required")
                    conn.execute(
                        f"UPDATE {table} SET vet_status = 'merged', merged_into_id = ?, vet_hint = ? WHERE id = ?",
                        (clean_target[:64], clean_hint, clean_id),
                    )
                    conn.execute("COMMIT")
                    return {
                        "ok": True,
                        "kind": kind,
                        "id": clean_id,
                        "vet_status": "merged",
                        "merged_into_id": clean_target,
                    }

                # action == "vet" -> enqueue in ai_queue (idempotent if already queued)
                existing_ticket_id = row["ai_ticket_id"]
                if existing_ticket_id:
                    conn.execute(
                        f"UPDATE {table} SET vet_status = 'vetted', vet_hint = ? WHERE id = ?",
                        (clean_hint, clean_id),
                    )
                    conn.execute(
                        "UPDATE ai_queue SET dev_hint = CASE WHEN ? != '' THEN ? ELSE dev_hint END, updated_at = ? WHERE id = ?",
                        (clean_hint, clean_hint, now, existing_ticket_id),
                    )
                    conn.execute("COMMIT")
                    return {
                        "ok": True,
                        "kind": kind,
                        "id": clean_id,
                        "vet_status": "vetted",
                        "ai_ticket_id": existing_ticket_id,
                    }

                seq_row = conn.execute("SELECT value FROM settings WHERE key='ai_seq'").fetchone()
                next_seq = int(seq_row["value"]) + 1 if seq_row else 1
                conn.execute(
                    "INSERT INTO settings (key, value, updated_at) VALUES ('ai_seq', ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                    (str(next_seq), now),
                )
                ticket_id = f"AI-{next_seq:04d}"

                if kind == "report":
                    cluster_hits = 1
                    priority = 20
                    if int(row["vuid_count"] or 0) > 0 or int(row["nan_count"] or 0) > 0:
                        priority += 20
                    if row["category"] == "flicker":
                        priority += 15
                    if row["sim_fat_slim"]:
                        priority += 5
                    payload_path = str(self.data_dir / row["payload_relpath"]) if row["payload_relpath"] else ""
                    screenshot_path = str(self.data_dir / row["screenshot_relpath"]) if row["screenshot_relpath"] else ""
                    replay_path = str(self.data_dir / row["replay_relpath"]) if row["replay_relpath"] else ""
                    diff_path = str(self.data_dir / row["diff_relpath"]) if row["diff_relpath"] else ""
                    triage_summary = _json_loads(row["triage_json"], {})
                    triage_summary.update({
                        "vuid_count": row["vuid_count"],
                        "nan_count": row["nan_count"],
                        "mae": row["mae"],
                        "diff_pct": row["diff_pct"],
                        "psnr_db": row["psnr_db"],
                        "tmae": row["tmae"],
                        "alt_px": row["alt_px"],
                    })
                    untrusted_meta = {
                        "tester_name": row["tester_name"],
                        "title": row["title"],
                        "program_id": row["program_id"],
                        "notes": row["notes"],
                        "diagnostics": _json_loads(row["diagnostics_json"], {}),
                    }
                    _omit_audio_clip(untrusted_meta)
                    category = row["category"]
                    title = row["title"] or f"{category} report {clean_id[:8]}"
                    git_rev = row["git_rev"]
                    ps5_model = row["ps5_model"]
                else:
                    cl = conn.execute(
                        "SELECT total_hits, unique_testers FROM crash_clusters WHERE cluster_id = ?",
                        (row["cluster_id"],),
                    ).fetchone()
                    cluster_hits = int(cl["total_hits"]) if cl else 1
                    priority = 30 + min(cluster_hits * 5, 50)
                    payload_path = str(self.data_dir / row["bundle_relpath"]) if row["bundle_relpath"] else ""
                    screenshot_path = ""
                    replay_path = ""
                    diff_path = ""
                    triage_summary = _json_loads(row["triage_json"], {})
                    untrusted_meta = {
                        "tester_name": row["tester_name"],
                        "title": row["title"],
                        "program_id": row["program_id"],
                        "fault_kind": row["fault_kind"],
                        "fault_addr": row["fault_addr"],
                        "log_tail": row["log_tail"],
                        "meta": _json_loads(row["meta_json"], {}),
                    }
                    category = "crash"
                    title = row["title"] or f"{row['fault_kind']} ({row['cluster_id'][:8]})"
                    git_rev = row["git_rev"]
                    ps5_model = row["ps5_model"]

                conn.execute(
                    """
                    INSERT INTO ai_queue (
                        id, seq_num, source_kind, source_id, priority, cluster_hits,
                        category, title, git_rev, ps5_model, dev_hint, status,
                        payload_path, screenshot_path, replay_path, diff_path,
                        triage_summary_json, untrusted_metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticket_id,
                        next_seq,
                        kind,
                        clean_id,
                        priority,
                        cluster_hits,
                        category,
                        title[:160],
                        git_rev[:64],
                        ps5_model[:64],
                        clean_hint,
                        payload_path,
                        screenshot_path,
                        replay_path,
                        diff_path,
                        _json_dumps(triage_summary),
                        _json_dumps(untrusted_meta),
                        now,
                        now,
                    ),
                )
                conn.execute(
                    f"UPDATE {table} SET vet_status = 'vetted', vet_hint = ?, ai_ticket_id = ? WHERE id = ?",
                    (clean_hint, ticket_id, clean_id),
                )
                if kind == "crash":
                    conn.execute(
                        "UPDATE crash_clusters SET vet_status = 'vetted', ai_ticket_id = ?, vet_hint = ? WHERE cluster_id = ?",
                        (ticket_id, clean_hint, row["cluster_id"]),
                    )
                conn.execute("COMMIT")
                return {
                    "ok": True,
                    "kind": kind,
                    "id": clean_id,
                    "vet_status": "vetted",
                    "ai_ticket_id": ticket_id,
                }
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def _recover_inbox_locked(self, bank: Path) -> None:
        """While holding the bank writer, settle only links owned by our staging directory."""
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM inbox_copies WHERE bank=?", (str(bank),)).fetchone()
        if not row:
            return
        if not re.fullmatch(r"\.inbox-[a-z0-9_]+", row["staging"]):
            raise ConflictError("invalid inbox staging path")
        staging = bank / row["staging"]
        if _present(staging):
            st = staging.lstat()
            if not stat.S_ISDIR(st.st_mode) or f"{st.st_dev}:{st.st_ino}" != row["directory_id"]:
                raise ConflictError("inbox staging directory changed")
            inbox = bank / "inbox"
            if not row["committed"] and _present(inbox):
                if not stat.S_ISDIR(inbox.lstat().st_mode):
                    raise ConflictError("invalid inbox directory")
                # Withdraw the index before its attachments. A pre-existing or
                # replaced destination belongs to someone else, even with identical bytes.
                for src in sorted(staging.iterdir(), key=lambda p: not p.name.endswith(".inbox.json")):
                    dst = inbox / src.name
                    if _present(dst) and os.path.samestat(src.lstat(), dst.lstat()):
                        dst.unlink()
                _sync_parent(inbox / "index")
            shutil.rmtree(staging)
        _sync_parent(staging)
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM inbox_copies WHERE bank=? AND staging=?", (str(bank), staging.name))

    @contextmanager
    def _inbox_stage(self, bank: Path) -> Iterator[Path]:
        staging = Path(tempfile.mkdtemp(dir=bank, prefix=".inbox-"))
        try:
            st = staging.stat()
            with closing(self._connect()) as conn:
                conn.execute("INSERT INTO inbox_copies(bank,staging,directory_id) VALUES (?,?,?)",
                             (str(bank), staging.name, f"{st.st_dev}:{st.st_ino}"))
        except Exception:
            staging.rmdir()
            raise
        try:
            yield staging
        except Exception:
            self._recover_inbox_locked(bank)
            raise
        self._recover_inbox_locked(bank)

    def _stage_inbox_files(self, report: dict, staging: Path, entry_id: str,
                           verified_replay_dir: Path | None) -> list[str]:
        names: list[str] = []

        def copy_image(src: Path, name: str) -> None:
            if src.is_file():
                if src.resolve() != src or not src.is_relative_to(self.data_dir) or name in names:
                    raise ConflictError("unexpected or duplicate inbox image")
                shutil.copy2(src, staging / name)
                names.append(name)

        if report["screenshot_relpath"]:
            copy_image(self.data_dir / report["screenshot_relpath"], f"{entry_id}_ps5.png")
        if report["payload_type"] == "mseq":
            for rel in report["burst_relpaths"]:
                match = BURST_NAME_RE.fullmatch(Path(rel).name)
                if match:
                    copy_image(self.data_dir / rel, f"{entry_id}_ps5_f{int(match[1]) + 1:02d}.png")
        if verified_replay_dir is not None and verified_replay_dir.is_dir():
            copy_image(verified_replay_dir / "replay.png", f"{entry_id}_replay.png")
            for src in sorted(verified_replay_dir.glob("replay_f[0-9][0-9].png")):
                copy_image(src, f"{entry_id}_{src.name}")
        elif report["replay_relpath"]:
            copy_image(self.data_dir / report["replay_relpath"], f"{entry_id}_replay.png")

        src = self.data_dir / report["payload_relpath"]
        if report["payload_relpath"] and src.is_file():
            if src.resolve() != src or not src.is_relative_to(self.data_dir):
                raise ConflictError("unexpected inbox replay path")
            dst = staging / (entry_id + (".mseq" if report["payload_type"] == "mseq" else ".mframe"))
            packed = src.suffix == ".zst"
            expected = report["uncompressed_size"]
            if not 0 < expected <= replay_limit(report) or (
                    packed and (src.stat().st_size != report["compressed_size"] or
                                report["compressed_size"] > replay_limit(report, packed=True))):
                raise ValueError("Replay exceeds its approved size")
            if shutil.disk_usage(staging).free < expected:
                raise OSError("Not enough space for the replay")
            if packed:
                with src.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != report["compressed_sha256"]:
                        raise ValueError("Stored replay digest changed")
                decompress_zstd_capped(src, dst, expected)
            elif src.stat().st_size == expected:
                shutil.copyfile(src, dst)
            if not dst.is_file() or dst.stat().st_size != expected:
                raise ValueError("Stored replay length changed")
            names.append(dst.name)
        return names

    def _promote_to_golden(
        self,
        *,
        kind: str,
        item_id: str,
        hint: str,
        qa_dir: Path | None,
        entry_id_override: str = "",
        tags: list[str] | None = None,
        extra_meta: dict[str, Any] | None = None,
        verified_replay_dir: Path | None = None,
        require_unique: bool = True,  # Compatibility only. All inbox copies now reject collisions.
        require_complete_capture: bool = False,
        update_report_hint: bool = True,
    ) -> dict[str, Any]:
        if kind != "report":
            raise ValueError("only reports can be promoted to golden bank inbox")
        entry_id = validate_golden_id(entry_id_override) if entry_id_override else f"tester_{item_id[:8]}"
        clean_tags = sanitize_tags(tags)
        with _bank_writer(qa_dir) as bank:
            self._recover_inbox_locked(bank)
            report = self.get_report(item_id)
            if report is None:
                raise KeyError(f"report {item_id} not found")
            if report["golden_entry_id"]:
                raise ConflictError("report already has a Golden Bank entry")
            if require_complete_capture:
                if not report.get("completed_at") or report["status"] in ("receiving", "rejected", "canceled", "interrupted"):
                    raise ValueError("cannot promote an incomplete or interrupted capture")
                if not (self.data_dir / report["payload_relpath"]).is_file():
                    raise ValueError("capture payload is missing")
                if not (self.data_dir / report["screenshot_relpath"]).is_file():
                    raise ValueError("PS5 reference screenshot is missing")

            inbox = bank / "inbox"
            if _present(inbox) and not stat.S_ISDIR(inbox.lstat().st_mode):
                raise ConflictError("invalid inbox directory")
            inbox.mkdir(mode=0o700, exist_ok=True)
            identity = inbox.lstat()
            if not stat.S_ISDIR(identity.st_mode) or identity.st_dev != bank.stat().st_dev:
                raise ConflictError("invalid inbox directory")
            meta_name = f"{entry_id}.inbox.json"
            reserved = [meta_name, f"{entry_id}.mframe", f"{entry_id}.mseq",
                        f"{entry_id}_ps5.png", f"{entry_id}_replay.png"]
            reserved += [f"{entry_id}_{role}_f{i:02d}.png" for role in ("ps5", "replay") for i in range(100)]
            manifest = _bank_module().load_manifest(bank) if _present(bank / "manifest.json") else {"entries": {}}
            _check_bank_destinations(bank, manifest, entry_id, [
                f"golden/{entry_id}.png", f"golden/{entry_id}.meta.json",
                *(f"golden/{entry_id}_f{i:02d}.png" for i in range(100)),
                *(f"inbox/{name}" for name in reserved),
            ])

            # The inbox deliberately accepts partial reports for manual review.
            with self._inbox_stage(bank) as staging:
                names = self._stage_inbox_files(report, staging, entry_id, verified_replay_dir)
                copied_files = [str(inbox / name) for name in names]
                promoted_at = utc_now_iso()
                meta = {"entry_id": entry_id, "report_id": item_id, "category": report["category"],
                        "git_rev": report["git_rev"], "ps5_model": report["ps5_model"], "hint": hint,
                        "copied_files": copied_files, "promoted_at": promoted_at}
                if clean_tags:
                    meta["tags"] = clean_tags
                if extra_meta:
                    meta.update(extra_meta)
                (staging / meta_name).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                for name in [*names, meta_name]:
                    with (staging / name).open("rb") as f:
                        os.fchmod(f.fileno(), 0o600)
                        os.fsync(f.fileno())
                _sync_parent(staging / meta_name)
                _sync_parent(staging)

                if self.get_report(item_id) != report:
                    raise ConflictError("report changed during inbox copy")
                if not os.path.samestat(identity, inbox.lstat()):
                    raise ConflictError("inbox directory changed")
                for name in [*names, meta_name]:
                    if name == meta_name:
                        _sync_parent(inbox / meta_name)
                    try:
                        os.link(staging / name, inbox / name)
                    except FileExistsError as exc:
                        raise ConflictError(f"inbox destination already exists: {name}") from exc
                _sync_parent(inbox / meta_name)
                if any(not os.path.samestat((staging / name).lstat(), (inbox / name).lstat())
                       for name in [*names, meta_name]):
                    raise ConflictError("inbox attachment changed during publication")

                # Keep copying, decompression, hashing and fsync out of the DB lock.
                with self._lock, closing(self._connect()) as conn, conn:
                    conn.execute("BEGIN IMMEDIATE")
                    if self.get_report(item_id) != report:
                        raise ConflictError("report changed during inbox copy")
                    cur = conn.execute("UPDATE inbox_copies SET committed=1 WHERE bank=? AND staging=?",
                                       (str(bank), staging.name))
                    if cur.rowcount != 1:
                        raise ConflictError("inbox copy reservation changed")
                    cur = conn.execute("UPDATE reports SET vet_status='golden', golden_entry_id=?, vet_hint=? WHERE id=?",
                                       (entry_id, hint if update_report_hint else report["vet_hint"], item_id))
                    if cur.rowcount != 1:
                        raise ConflictError("report changed during inbox copy")

        return {
            "ok": True,
            "kind": "report",
            "id": item_id,
            "vet_status": "golden",
            "golden_entry_id": entry_id,
            "golden_id": entry_id,
            "promoted_at": promoted_at,
            "tags": clean_tags,
            "inbox_dir": str(inbox),
            "copied_files": copied_files,
        }

    def list_ai_queue(self, status: str = "") -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"""
                    SELECT * FROM ai_queue
                    {where}
                    ORDER BY
                        CASE status WHEN 'queued' THEN 0 WHEN 'in_progress' THEN 1 WHEN 'fixed' THEN 2 ELSE 3 END ASC,
                        priority DESC, cluster_hits DESC, seq_num ASC
                    """,
                    params,
                ).fetchall()
                return [_ticket_view(r) for r in rows]
            finally:
                conn.close()

    def get_ai_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM ai_queue WHERE id = ?", (ticket_id.strip(),)).fetchone()
                return _ticket_view(row) if row is not None else None
            finally:
                conn.close()

    def next_ai_ticket(self) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT * FROM ai_queue
                    WHERE status IN ('queued', 'in_progress')
                    ORDER BY CASE status WHEN 'in_progress' THEN 0 ELSE 1 END ASC,
                             priority DESC, cluster_hits DESC, seq_num ASC
                    LIMIT 1
                    """
                ).fetchone()
                return _ticket_view(row) if row is not None else None
            finally:
                conn.close()

    def update_ai_ticket_status(self, ticket_id: str, status: str, fixed_in_rev: str = "") -> dict[str, Any] | None:
        if status not in VALID_AI_STATUSES:
            raise ValueError(f"invalid AI ticket status: {status!r}")
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    UPDATE ai_queue
                    SET status = ?,
                        fixed_in_rev = CASE WHEN ? != '' THEN ? ELSE fixed_in_rev END,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (status, fixed_in_rev.strip(), fixed_in_rev.strip()[:64], now, ticket_id.strip()),
                )
                if cur.rowcount == 0:
                    return None
            finally:
                conn.close()
        return self.get_ai_ticket(ticket_id)

    # ------------------------------------------------------------------
    # Processed Tickets (Re-Replay Verification & Golden Bank Promotion)
    # ------------------------------------------------------------------
    def recover_orphaned_reverify(self) -> int:
        """Reset any interrupted queued/running verifications after server restart."""
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    UPDATE ai_queue
                    SET verified_status = 'failed',
                        verified_error = CASE
                            WHEN verified_error != '' THEN verified_error
                            ELSE 'Interrupted by server restart'
                        END,
                        updated_at = ?
                    WHERE verified_status IN ('queued', 'running')
                    """,
                    (now,),
                )
                return int(cur.rowcount)
            finally:
                conn.close()

    @staticmethod
    def _media_url_for_rel(relpath: str) -> str:
        if not relpath:
            return ""
        parts = Path(relpath).parts
        if len(parts) != 3 or parts[0] not in ("reports", "triage"):
            return ""
        return f"/admin/media/{parts[0]}/{parts[1]}/{parts[2]}"

    @staticmethod
    def _processed_media_url(ticket_id: str, filename: str) -> str:
        if not ticket_id or not filename:
            return ""
        return f"/admin/media/processed/{ticket_id}/{filename}"

    def _extract_old_metrics(self, ticket: dict[str, Any], report: dict[str, Any] | None) -> dict[str, Any]:
        ts = ticket.get("triage_summary") or {}
        if report is not None:
            tr = report.get("triage") or {}
            rep_info = tr.get("replay") or {}
            flk = rep_info.get("seq_flicker") or {}
            pd = tr.get("pixel_diff") or {}
            # Fall back to first frame's comparison metrics if top-level pixel_diff is empty
            if not pd and report.get("frames"):
                pd = (report["frames"][0].get("metrics") or {})
            return {
                "mae": report.get("mae") if report.get("mae") is not None else pd.get("mae"),
                "max_channel_diff": pd.get("max_channel_diff"),
                "diff_pct": report.get("diff_pct") if report.get("diff_pct") is not None else pd.get("diff_pct"),
                "psnr_db": report.get("psnr_db") if report.get("psnr_db") is not None else pd.get("psnr_db"),
                "vuid_errors": int(report.get("vuid_count") or 0),
                "nan_count": int(report.get("nan_count") or 0),
                "tmae": report.get("tmae") if report.get("tmae") is not None else flk.get("tMAE"),
                "alt_px": report.get("alt_px") if report.get("alt_px") is not None else flk.get("alt_px"),
                "luma_range": flk.get("luma_range"),
                "even_odd": flk.get("even_odd"),
                "frame_count": len(report.get("frames") or []),
            }
        rep_info = ts.get("replay") or {}
        flk = rep_info.get("seq_flicker") or {}
        pd = ts.get("pixel_diff") or {}
        return {
            "mae": ts.get("mae") if ts.get("mae") is not None else pd.get("mae"),
            "max_channel_diff": pd.get("max_channel_diff"),
            "diff_pct": ts.get("diff_pct") if ts.get("diff_pct") is not None else pd.get("diff_pct"),
            "psnr_db": ts.get("psnr_db") if ts.get("psnr_db") is not None else pd.get("psnr_db"),
            "vuid_errors": int(ts.get("vuid_count") or 0),
            "nan_count": int(ts.get("nan_count") or 0),
            "tmae": ts.get("tmae") if ts.get("tmae") is not None else flk.get("tMAE"),
            "alt_px": ts.get("alt_px") if ts.get("alt_px") is not None else flk.get("alt_px"),
            "luma_range": flk.get("luma_range"),
            "even_odd": flk.get("even_odd"),
            "frame_count": int(rep_info.get("seq_frames") or (1 if ticket.get("replay_path") else 0)),
        }

    def _enrich_processed_ticket(self, ticket: dict[str, Any], *, include_detail: bool = False) -> dict[str, Any]:
        tid = ticket["id"]
        skind = ticket["source_kind"]
        sid = ticket["source_id"]
        report = self.get_report(sid) if skind == "report" else None
        crash = self.get_crash(sid) if skind == "crash" else None

        has_payload = bool(
            report
            and report.get("payload_type") in ("mframe", "mseq")
            and report.get("payload_relpath")
            and (self.data_dir / report["payload_relpath"]).is_file()
        )
        has_screenshot = bool(
            report
            and report.get("screenshot_relpath")
            and (self.data_dir / report["screenshot_relpath"]).is_file()
        )
        old_metrics = self._extract_old_metrics(ticket, report)
        vm = dict(ticket.get("verified_metrics") or {})
        vstatus = ticket.get("verified_status") or "none"

        can_reverify = has_payload and vstatus not in ("queued", "running")
        can_promote = (
            ticket.get("status") == "fixed"
            and not ticket.get("golden_id")
            and vstatus == "passed"
            and vm.get("fixed_in_rev") == ticket["fixed_in_rev"]
            and vm.get("vuid_errors") == 0
            and vm.get("nan_count") == 0
            and int(vm.get("inf_count") or 0) == 0
            and int(vm.get("frame_count") or 0) >= 1
            and has_payload
            and has_screenshot
            and bool(report and report.get("completed_at"))
            and _verified_files(self.data_dir / "verified" / tid, vm, report["payload_type"] == "mseq")
        )
        suggested_golden_id = f"ticket_{tid.lower().replace('-', '_')}_{sid[:8]}"

        item: dict[str, Any] = {
            "id": tid,
            "ticket_id": tid,
            "seq_num": ticket["seq_num"],
            "source_kind": skind,
            "source_id": sid,
            "category": ticket["category"],
            "title": ticket["title"] or (report["title"] if report else crash["title"] if crash else tid),
            "git_rev": ticket["git_rev"],
            "ps5_model": ticket["ps5_model"],
            "sim_fat_slim": bool(report["sim_fat_slim"]) if report else bool(crash["sim_fat_slim"]) if crash else False,
            "tester_name": (
                report["tester_name"]
                if report
                else crash["tester_name"]
                if crash
                else str((ticket.get("untrusted_metadata") or {}).get("tester_name") or "")
            ),
            "dev_hint": ticket["dev_hint"],
            "status": ticket["status"],
            "fixed_in_rev": ticket["fixed_in_rev"],
            "payload_type": report["payload_type"] if report else "none",
            "verified_rev": ticket["verified_rev"],
            "verified_status": vstatus,
            "verified_error": ticket["verified_error"],
            "verified_at": ticket["verified_at"],
            "golden_id": ticket["golden_id"],
            "promoted_at": ticket["promoted_at"],
            "archived_at": ticket["archived_at"],
            "archive_note": ticket["archive_note"],
            "created_at": ticket["created_at"],
            "updated_at": ticket["updated_at"],
            "old_metrics": old_metrics,
            "verified_metrics": vm,
            "can_reverify": can_reverify,
            "can_promote": can_promote,
            "suggested_golden_id": suggested_golden_id,
        }

        if not include_detail:
            return item

        verified_dir = self.data_dir / "verified" / tid
        has_verified_dir = (bool(ticket["verified_replay_dir"]) and verified_dir.is_dir()
                            and not verified_dir.is_symlink())
        v_frames_by_idx: dict[int, dict[str, Any]] = {}
        for vf in vm.get("frames") or []:
            if isinstance(vf, dict) and isinstance(vf.get("index"), int):
                v_frames_by_idx[vf["index"]] = vf

        frames_out: list[dict[str, Any]] = []
        if report is not None:
            rep_frames = report.get("frames") or []
            by_id = {frame["id"]: frame for frame in rep_frames if frame["id"]}
            frame_total = max(len(rep_frames), int(vm.get("frame_count") or 0))
            is_seq = report.get("payload_type") == "mseq" or frame_total > 1
            for idx in range(frame_total):
                vf = v_frames_by_idx.get(idx, {})
                if vf.get("id"):
                    rf = by_id.get(vf["id"], {})
                else:
                    rf = rep_frames[idx] if idx < len(rep_frames) else {}
                ps5_url = self._media_url_for_rel(rf.get("native", ""))
                old_replay_url = self._media_url_for_rel(rf.get("replay", ""))
                old_diff_url = self._media_url_for_rel(rf.get("diff", ""))

                new_replay_name = f"replay_f{idx:02d}.png" if is_seq else "replay.png"
                new_replay_url = (
                    self._processed_media_url(tid, new_replay_name)
                    if has_verified_dir and (verified_dir / new_replay_name).is_file()
                    else ""
                )

                new_diff_name = "diff.png" if idx == 0 else f"diff_f{idx:02d}.png"
                if has_verified_dir and is_seq and (verified_dir / f"diff_f{idx:02d}.png").is_file():
                    new_diff_name = f"diff_f{idx:02d}.png"
                new_diff_url = (
                    self._processed_media_url(tid, new_diff_name)
                    if has_verified_dir and (verified_dir / new_diff_name).is_file()
                    else ""
                )

                ovn_name = "old_vs_new.png" if idx == 0 else f"old_vs_new_f{idx:02d}.png"
                if has_verified_dir and is_seq and (verified_dir / f"old_vs_new_f{idx:02d}.png").is_file():
                    ovn_name = f"old_vs_new_f{idx:02d}.png"
                ovn_url = (
                    self._processed_media_url(tid, ovn_name)
                    if has_verified_dir and (verified_dir / ovn_name).is_file()
                    else ""
                )

                frames_out.append({
                    "index": idx,
                    "id": str(vf.get("id") or rf.get("id") or ""),
                    "ps5_url": ps5_url,
                    "old_replay_url": old_replay_url,
                    "old_diff_url": old_diff_url,
                    "new_replay_url": new_replay_url,
                    "new_diff_url": new_diff_url,
                    "old_vs_new_diff_url": ovn_url,
                    "old_metrics": rf.get("metrics") or (old_metrics if idx == 0 else {}),
                    "new_metrics": vf.get("ps5_vs_new") or (
                        {
                            "mae": vm.get("mae"),
                            "max_channel_diff": vm.get("max_channel_diff"),
                            "diff_pct": vm.get("diff_pct"),
                            "psnr_db": vm.get("psnr_db"),
                        }
                        if idx == 0 and vm
                        else {}
                    ),
                    "old_vs_new_metrics": vf.get("old_vs_new") or {},
                    "issue": rf.get("issue") or "",
                })

        item["frames"] = frames_out
        item["source_present"] = bool(report or crash)
        item["source_report"] = (
            {
                "id": report["id"],
                "category": report["category"],
                "title": report["title"],
                "program_id": report["program_id"],
                "notes": report["notes"],
                "git_rev": report["git_rev"],
                "ps5_model": report["ps5_model"],
                "sim_fat_slim": report["sim_fat_slim"],
                "payload_type": report["payload_type"],
                "status": report["status"],
                "triage_status": report["triage_status"],
                "golden_entry_id": report["golden_entry_id"],
                "created_at": report["created_at"],
            }
            if report
            else None
        )
        item["source_crash"] = (
            {
                "id": crash["id"],
                "kind": crash["kind"],
                "fault_kind": crash["fault_kind"],
                "fault_addr": crash["fault_addr"],
                "cluster_id": crash["cluster_id"],
                "title": crash["title"],
                "git_rev": crash["git_rev"],
                "ps5_model": crash["ps5_model"],
                "created_at": crash["created_at"],
            }
            if crash
            else None
        )
        return item

    def list_processed_tickets(self, filter_mode: str = "unbanked") -> list[dict[str, Any]]:
        clean_filter = (filter_mode or "unbanked").strip().lower()
        if clean_filter not in VALID_PROCESSED_FILTERS:
            raise ValueError(f"invalid processed filter: {filter_mode!r}")
        clauses = ["status = 'fixed'"]
        if clean_filter == "unbanked":
            clauses.append("golden_id = ''")
            clauses.append("archived_at = ''")
        elif clean_filter == "verified":
            clauses.append("verified_status = 'passed'")
        elif clean_filter == "banked":
            clauses.append("golden_id != ''")
        elif clean_filter == "archived":
            clauses.append("archived_at != ''")
        where = " AND ".join(clauses)
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"""
                    SELECT * FROM ai_queue
                    WHERE {where}
                    ORDER BY updated_at DESC, seq_num DESC
                    """
                ).fetchall()
                tickets = [_ticket_view(r) for r in rows]
            finally:
                conn.close()
        return [self._enrich_processed_ticket(t, include_detail=False) for t in tickets]

    def get_processed_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        tid = validate_ticket_id(ticket_id)
        ticket = self.get_ai_ticket(tid)
        if ticket is None or ticket["status"] != "fixed":
            return None
        return self._enrich_processed_ticket(ticket, include_detail=True)

    def start_ticket_reverify(self, ticket_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        tid = validate_ticket_id(ticket_id)
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute("SELECT * FROM ai_queue WHERE id = ?", (tid,)).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"ticket {tid} not found")
                ticket = _ticket_view(row)
                if ticket["status"] != "fixed":
                    conn.execute("ROLLBACK")
                    raise ValueError("ticket must be marked fixed before verification")
                if ticket["verified_status"] in ("queued", "running"):
                    conn.execute("ROLLBACK")
                    raise ConflictError("verification already queued or running for this ticket")
                if ticket["source_kind"] != "report":
                    conn.execute("ROLLBACK")
                    raise ValueError("only report tickets with capture payloads can be re-replayed")
                report = self.get_report(ticket["source_id"])
                if (
                    report is None
                    or report.get("payload_type") not in ("mframe", "mseq")
                    or not report.get("payload_relpath")
                    or not (self.data_dir / report["payload_relpath"]).is_file()
                ):
                    conn.execute("ROLLBACK")
                    raise ValueError("ticket has no replayable .mframe/.mseq payload")
                conn.execute(
                    """
                    UPDATE ai_queue
                    SET verified_status = 'queued',
                        verified_error = '',
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (now, tid),
                )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
        updated = self.get_ai_ticket(tid)
        assert updated is not None
        return updated, report

    def mark_ticket_reverify_running(self, ticket_id: str) -> dict[str, Any] | None:
        tid = validate_ticket_id(ticket_id)
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    UPDATE ai_queue
                    SET verified_status = 'running',
                        verified_error = '',
                        updated_at = ?
                    WHERE id = ? AND verified_status = 'queued'
                    """,
                    (now, tid),
                )
                if cur.rowcount == 0:
                    return None
            finally:
                conn.close()
        return self.get_ai_ticket(tid)

    def finish_ticket_reverify(
        self,
        ticket_id: str,
        *,
        verified_status: str,
        verified_rev: str = "",
        verified_replay_dir: str = "",
        verified_metrics: dict[str, Any] | None = None,
        verified_error: str = "",
    ) -> dict[str, Any] | None:
        tid = validate_ticket_id(ticket_id)
        if verified_status not in ("passed", "failed"):
            raise ValueError(f"invalid final verified_status: {verified_status!r}")
        now = utc_now_iso()
        clean_rev = sanitize_single_line(verified_rev, 64)
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    UPDATE ai_queue
                    SET verified_status = ?,
                        verified_rev = ?,
                        verified_replay_dir = ?,
                        verified_metrics_json = ?,
                        verified_error = ?,
                        verified_at = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        verified_status,
                        clean_rev,
                        verified_replay_dir[:512],
                        _json_dumps(verified_metrics or {}),
                        (verified_error or "")[:16384],
                        now,
                        now,
                        tid,
                    ),
                )
                if cur.rowcount == 0:
                    return None
            finally:
                conn.close()
        return self.get_ai_ticket(tid)

    def _commit_promotion(self, tid: str, rid: str, plan: dict) -> None:
        """Unpin the source and apply both updates in the same transaction."""
        entry_id = plan["entry"]["id"]
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute("""UPDATE golden_promotions SET committed=1
                                  WHERE ticket_id=? AND report_id=? AND entry_id=? AND committed=0 AND plan!=''""",
                               (tid, rid, entry_id))
            if cur.rowcount != 1:
                raise ConflictError("promotion reservation changed")
            conn.execute("UPDATE reports SET vet_status='golden', golden_entry_id=? WHERE id=?", (entry_id, rid))
            conn.execute("""UPDATE ai_queue SET golden_id=?, promoted_at=?, archived_at='', updated_at=?
                            WHERE id=?""", (entry_id, plan["promoted_at"], utc_now_iso(), tid))

    def _recover_bank_locked(self, bank: Path, *, rollback_only: bool = False) -> None:
        """Manifest rename is the publication point. Only undo our own unregistered links."""
        with closing(self._connect()) as conn:
            pending = conn.execute("SELECT * FROM golden_promotions WHERE bank=? AND staging!=''",
                                   (str(bank),)).fetchall()
        for row in pending:
            staging = bank / row["staging"]
            if not re.fullmatch(r"\.promotion-[a-z0-9_]+", row["staging"]):
                raise ConflictError("invalid promotion staging path")
            if _present(staging):
                st = staging.lstat()
                if not stat.S_ISDIR(st.st_mode) or f"{st.st_dev}:{st.st_ino}" != row["directory_id"]:
                    raise ConflictError("promotion staging directory changed")
            tid = row["ticket_id"]
            committed = row["committed"]
            if row["plan"] and not committed:
                mb = _bank_module()
                plan = json.loads(row["plan"])
                manifest = mb.load_manifest(bank)
                if row["entry_id"] in manifest["entries"]:
                    if rollback_only:
                        continue
                    _verify_publication(bank, manifest, plan)
                    _sync_parent(mb.manifest_path(bank))
                    self._commit_promotion(tid, row["report_id"], plan)
                    committed = True
                else:
                    claimed = set()
                    for entry in manifest["entries"].values():
                        claimed.update(_bank_paths(entry))
                    for name in plan["digests"]:
                        dst, src = bank / name, staging / name
                        if (name not in claimed and _present(dst) and _present(src)
                                and os.path.samestat(dst.lstat(), src.lstat())):
                            dst.unlink()
                    _sync_parent(bank / plan["entry"]["mframe"])
                    _sync_parent(bank / plan["entry"]["golden_png"])
            if _present(staging):
                shutil.rmtree(staging)
            _sync_parent(staging)
            with closing(self._connect()) as conn:
                if committed:
                    conn.execute("UPDATE golden_promotions SET staging='' WHERE ticket_id=?", (tid,))
                else:
                    conn.execute("DELETE FROM golden_promotions WHERE ticket_id=?", (tid,))

    def recover_promotions(self, qa_dir: Path | None) -> None:
        # A Hub with no pending publication need not access or create a bank.
        with closing(self._connect()) as conn:
            if not conn.execute("""SELECT 1 FROM golden_promotions WHERE bank=?1 AND staging!=''
                                   UNION ALL SELECT 1 FROM inbox_copies WHERE bank=?1""",
                                (str(_bank_path(qa_dir)),)).fetchone():
                return
        with _bank_writer(qa_dir) as bank:
            self._recover_bank_locked(bank)
            self._recover_inbox_locked(bank)

    @contextmanager
    def _promotion_stage(self, bank: Path, tid: str, rid: str, entry_id: str) -> Iterator[Path]:
        staging = Path(tempfile.mkdtemp(dir=bank, prefix=".promotion-"))
        try:
            st = staging.stat()
            with closing(self._connect()) as conn:
                conn.execute("""INSERT INTO golden_promotions(ticket_id,report_id,entry_id,bank,staging,directory_id)
                                VALUES (?,?,?,?,?,?)""",
                             (tid, rid, entry_id, str(bank), staging.name, f"{st.st_dev}:{st.st_ino}"))
        except Exception:
            staging.rmdir()
            raise
        try:
            yield staging
        except Exception:
            # A post-rename failure leaves the sealed intent for restart or retry.
            self._recover_bank_locked(bank, rollback_only=True)
            raise
        self._recover_bank_locked(bank)

    def _promote_verified_to_active_golden(
        self,
        *,
        ticket: dict[str, Any],
        bank_dir: Path,
        entry_id: str,
        tags: list[str],
        verified_replay_dir: Path,
    ) -> dict[str, Any]:
        """Register a verified Processed capture directly into mframe_bank/{frames,golden,manifest.json}."""
        mb = _bank_module()

        item_id = ticket["source_id"]
        report = self.get_report(item_id)
        if report is None:
            raise KeyError(f"report {item_id} not found")
        if not report.get("completed_at") or report.get("status") in ("receiving", "rejected", "canceled", "interrupted"):
            raise ValueError("cannot promote an incomplete or interrupted capture")
        if not report.get("payload_relpath") or not (self.data_dir / report["payload_relpath"]).is_file():
            raise ValueError("capture payload is missing")
        if not report.get("screenshot_relpath") or not (self.data_dir / report["screenshot_relpath"]).is_file():
            raise ValueError("PS5 reference screenshot is missing")

        clean_entry_id = validate_golden_id(entry_id)
        mb.validate_entry_id(clean_entry_id)
        mb.init_bank(bank_dir)

        is_mseq = report["payload_type"] == "mseq"
        ext = ".mseq" if is_mseq else ".mframe"
        rel_mframe = f"frames/{clean_entry_id}{ext}"
        rel_golden = f"golden/{clean_entry_id}.png"
        rel_meta = f"golden/{clean_entry_id}.meta.json"

        vm = dict(ticket.get("verified_metrics") or {})
        verification = _verification_record(self.data_dir, verified_replay_dir, report, vm)
        if ticket["verified_rev"] != vm["verified_rev"]:
            raise ConflictError("verified executable identity changed")
        frame_count = len(verification["frames"])
        src_replay = verified_replay_dir / "replay.png"
        parsed = dict(vm["parsed"])

        thresholds = dict(mb.DEFAULT_THRESHOLDS)
        if is_mseq:
            obs_alt = int(vm.get("alt_px") or 0)
            thresholds["max_seq_alt_px"] = 0 if obs_alt == 0 else max(obs_alt * 2, obs_alt + 32)
            obs_lr = vm.get("luma_range")
            if obs_lr is not None:
                thresholds["max_seq_luma_range"] = round(max(float(obs_lr) * 2.5, float(obs_lr) + 1.5), 2)
            obs_eo = vm.get("even_odd")
            if obs_eo is not None:
                thresholds["max_seq_even_odd"] = round(max(float(obs_eo) * 2.5, float(obs_eo) + 0.75), 2)

        final_tags = sorted(set(tags + (["mseq"] if is_mseq else [])))
        seq_goldens = [f"golden/{clean_entry_id}_f{fi:02d}.png" for fi in range(frame_count)] if is_mseq else []
        paths = [rel_mframe, rel_golden, *seq_goldens, rel_meta]
        _check_bank_destinations(bank_dir, mb.load_manifest(bank_dir), clean_entry_id, paths)

        with self._promotion_stage(bank_dir, ticket["id"], item_id, clean_entry_id) as staging:
            (staging / "frames").mkdir()
            (staging / "golden").mkdir()
            dst_mframe = staging / rel_mframe
            dst_golden = staging / rel_golden
            dst_meta = staging / rel_meta

            src_zst = self.data_dir / report["payload_relpath"]
            packed = src_zst.suffix == ".zst"
            expected = report["uncompressed_size"]
            if not 0 < expected <= replay_limit(report) or (
                packed and (
                    src_zst.stat().st_size != report["compressed_size"]
                    or report["compressed_size"] > replay_limit(report, packed=True)
                )
            ):
                raise ValueError("Replay exceeds its approved size")
            if shutil.disk_usage(dst_mframe.parent).free < expected:
                raise OSError("Not enough space for the replay")
            if packed:
                decompress_zstd_capped(src_zst, dst_mframe, expected, expected_sha256=report["compressed_sha256"])
            elif src_zst.stat().st_size == expected:
                shutil.copyfile(src_zst, dst_mframe)
            if not dst_mframe.is_file() or dst_mframe.stat().st_size != expected:
                raise ValueError("Stored replay length changed")
            os.chmod(dst_mframe, 0o600)
            raw_sha256 = mb.sha256_file(dst_mframe)
            if raw_sha256 != verification["capture_sha256"] or capture_frame_count(dst_mframe, report) != frame_count:
                raise ConflictError("verified capture changed; re-run verification")

            # The primary image is the last frame rendered by --seq.
            shutil.copy2(src_replay, dst_golden)
            os.chmod(dst_golden, 0o600)
            for i, rel_f in enumerate(seq_goldens):
                dst_f = staging / rel_f
                shutil.copy2(verified_replay_dir / f"replay_f{i:02d}.png", dst_f)
                os.chmod(dst_f, 0o600)

            # 3. Write mframe_bank/golden/<id>.meta.json using mframe_bank.py's exact schema
            promoted_at = utc_now_iso()
            meta = mb.build_meta_dict(
                entry_id=clean_entry_id,
                parsed=parsed,
                sha256=raw_sha256,
                repeat=1,
                allow_incomplete=False,
                no_validation=False,
                action="add",
                reason=f"promoted from verified Processed ticket {ticket['id']}",
            )
            meta["source_ticket_id"] = ticket["id"]
            meta["source_report_id"] = item_id
            meta["fixed_in_rev"] = ticket.get("fixed_in_rev") or ""
            meta["verified_rev"] = ticket.get("verified_rev") or ""
            meta["verified_at"] = ticket.get("verified_at") or ""
            meta["verification"] = verification
            if ticket.get("dev_hint"):
                meta["dev_hint"] = ticket["dev_hint"]
            mb.atomic_write_json(dst_meta, meta)

            # 4. Register atomically in mframe_bank/manifest.json
            entry_obj: dict[str, Any] = {
                "id": clean_entry_id,
                "mframe": rel_mframe,
                "golden_png": rel_golden,
                "meta": rel_meta,
                "tags": final_tags,
                "thresholds": thresholds,
                "repeat_stable": False,
                "sha256": raw_sha256,
            }
            if is_mseq:
                entry_obj["is_mseq"] = True
                entry_obj["seq_goldens"] = seq_goldens
            digests = {rel_mframe: raw_sha256}
            for path in paths:
                if path != rel_mframe:
                    digests[path] = mb.sha256_file(staging / path)
                with (staging / path).open("rb") as file:
                    os.fsync(file.fileno())
            if (digests[rel_golden] != verification["frames"][-1]["replay_sha256"] or
                    any(digests[name] != verification["frames"][i]["replay_sha256"]
                        for i, name in enumerate(seq_goldens))):
                raise ConflictError("verified image changed during staging")
            for path in (dst_mframe, dst_golden, dst_golden.parent, staging):
                _sync_parent(path)
            plan = {"entry": entry_obj, "digests": digests, "promoted_at": promoted_at}
            # Seal a durable intent before linking any files. Only these two rows
            # are pinned during publication, including across a worker crash.
            with self._lock, closing(self._connect()) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                if self.get_ai_ticket(ticket["id"]) != ticket or self.get_report(item_id) != report:
                    raise ConflictError("report or ticket changed during promotion")
                cur = conn.execute("UPDATE golden_promotions SET plan=? WHERE ticket_id=? AND staging=?",
                                   (_json_dumps(plan), ticket["id"], staging.name))
                if cur.rowcount != 1:
                    raise ConflictError("promotion reservation changed")
            _publish_bank_files(bank_dir, staging, paths, entry_obj)
            self._commit_promotion(ticket["id"], item_id, plan)

        return _promotion_result(bank_dir, item_id, plan)

    def promote_processed_to_golden(
        self,
        ticket_id: str,
        *,
        qa_dir: Path | None,
        golden_id: str = "",
        tags: Any = None,
        confirm_visual: bool = False,
    ) -> dict[str, Any]:
        tid = validate_ticket_id(ticket_id)
        if confirm_visual is not True:
            raise ValueError("visual confirmation (confirm_visual=true) is required before promotion")
        clean_tags = sanitize_tags(tags)

        with _bank_writer(qa_dir) as bank_dir:
            self._recover_bank_locked(bank_dir)
            ticket = self.get_ai_ticket(tid)
            if ticket is None:
                raise KeyError(f"ticket {tid} not found")
            if ticket["status"] != "fixed":
                raise ValueError("ticket is not marked fixed")
            target_golden_id = (
                validate_golden_id(golden_id)
                if (golden_id or "").strip()
                else f"ticket_{tid.lower().replace('-', '_')}_{ticket['source_id'][:8]}"
            )
            if ticket["golden_id"]:
                with closing(self._connect()) as conn:
                    row = conn.execute("""SELECT plan FROM golden_promotions
                                          WHERE ticket_id=? AND bank=? AND entry_id=? AND committed=1""",
                                       (tid, str(bank_dir), target_golden_id)).fetchone()
                if row and ticket["golden_id"] == target_golden_id:
                    plan = json.loads(row["plan"])
                    entry = plan["entry"]
                    if entry["tags"] == sorted(set(clean_tags + (["mseq"] if entry.get("is_mseq") else []))):
                        _verify_publication(bank_dir, _bank_module().load_manifest(bank_dir), plan)
                        return {**_promotion_result(bank_dir, ticket["source_id"], plan),
                                "ticket_id": tid, "ticket": self.get_processed_ticket(tid)}
                raise ConflictError(f"ticket {tid} is already promoted as {ticket['golden_id']}")
            if ticket["verified_status"] != "passed":
                raise ConflictError("ticket must pass re-replay verification before promotion")
            vm = ticket.get("verified_metrics") or {}
            if vm.get("fixed_in_rev") != ticket["fixed_in_rev"]:
                raise ConflictError("fix revision changed; re-run verification")
            if vm.get("vuid_errors") != 0:
                raise ValueError("cannot promote capture with non-zero VUID errors")
            if vm.get("nan_count") != 0 or int(vm.get("inf_count") or 0) != 0:
                raise ValueError("cannot promote capture with NaN or Inf pixels")
            if int(vm.get("frame_count") or 0) < 1:
                raise ValueError("verified replay produced no frames")
            if ticket["source_kind"] != "report":
                raise ValueError("only report tickets can be promoted to Golden Bank")

            conn = self._connect()
            try:
                clash = conn.execute(
                    "SELECT id FROM ai_queue WHERE golden_id = ? AND id != ?",
                    (target_golden_id, tid),
                ).fetchone()
                if clash is not None:
                    raise ConflictError(f"golden_id {target_golden_id!r} is already used by {clash['id']}")
            finally:
                conn.close()

            vdir = self.data_dir / "verified" / tid
            verified_replay_dir = vdir if (vdir.is_dir() and not vdir.is_symlink()) else None
            if verified_replay_dir is None or not (verified_replay_dir / "replay.png").is_file():
                raise ConflictError("verified replay output files are missing; re-run verification")

            promo = self._promote_verified_to_active_golden(
                ticket=ticket,
                bank_dir=bank_dir,
                entry_id=target_golden_id,
                tags=clean_tags,
                verified_replay_dir=verified_replay_dir,
            )

        return {
            **promo,
            "ticket_id": tid,
            "ticket": self.get_processed_ticket(tid),
        }

    def archive_processed_ticket(self, ticket_id: str, note: str = "") -> dict[str, Any]:
        tid = validate_ticket_id(ticket_id)
        clean_note = sanitize_single_line(note, 1024)
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute("SELECT * FROM ai_queue WHERE id = ?", (tid,)).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"ticket {tid} not found")
                ticket = _ticket_view(row)
                if ticket["status"] != "fixed":
                    conn.execute("ROLLBACK")
                    raise ValueError("only fixed tickets can be archived")
                if ticket["verified_status"] in ("queued", "running"):
                    conn.execute("ROLLBACK")
                    raise ConflictError("verification is currently running for this ticket")
                conn.execute(
                    """
                    UPDATE ai_queue
                    SET archived_at = ?,
                        archive_note = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (now, clean_note, now, tid),
                )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
        detail = self.get_processed_ticket(tid)
        assert detail is not None
        return detail

    # ------------------------------------------------------------------
    # Explicit private removal. Derive every path from a validated item ID,
    # never from filenames or directories sent by the browser.
    # ------------------------------------------------------------------
    def storage_paths(self, kind: str, item_id: str, metadata_only: bool = False) -> dict[str, Any]:
        iid = validate_uuid(item_id)
        if kind == "crash":
            storage = self.db_path if metadata_only else self.data_dir / "crashes" / (iid + ".mcrash")
            triage = ""
        else:
            storage = self.data_dir / "reports" / iid
            replay = self.data_dir / "triage" / iid
            triage = str(replay) if replay.is_dir() and not replay.is_symlink() else ""
        return {"storage_path": str(storage), "triage_path": triage, "metadata_only": metadata_only}

    def removed(self, kind: str, item_id: str) -> bool:
        with self._lock, closing(self._connect()) as conn:
            return conn.execute("SELECT 1 FROM removals WHERE kind=? AND item_id=? AND committed=1",
                                (kind, validate_uuid(item_id))).fetchone() is not None

    def _removal_plan(self, conn: sqlite3.Connection, kind: str, iid: str) -> tuple[dict, dict] | None:
        table = {"report":"reports", "crash":"crashes"}[kind]
        row = conn.execute(f"SELECT * FROM {table} WHERE id=?", (iid,)).fetchone()
        if row is None:
            return None
        report = kind == "report"
        metadata_only = not report and row["kind"] == "unclean_exit"
        blockers = []
        if row["triage_status"] in ("queued", "running"):
            blockers.append("Analysis queued or running")
        if row["merged_into_id"] or any(conn.execute(
                f"SELECT 1 FROM {t} WHERE lower(merged_into_id)=? LIMIT 1", (iid,)).fetchone()
                for t in ("reports", "crashes", "crash_clusters")):
            blockers.append("Linked to a merged item")
        tickets = [tuple(r) for r in conn.execute(
            "SELECT id, status, verified_status, golden_id FROM ai_queue WHERE source_kind=? AND source_id=? ORDER BY id",
            (kind, iid),
        )]
        if any(status not in ("fixed", "dismissed") for _, status, _, _ in tickets):
            blockers.append("Active AI ticket")
        if any(vstatus in ("queued", "running") for _, _, vstatus, _ in tickets):
            blockers.append("Verification queued or running")
        if row["ai_ticket_id"] and not any(ticket == row["ai_ticket_id"] for ticket, _, _, _ in tickets):
            blockers.append("Unresolved AI link")
        if conn.execute("""SELECT 1 FROM ai_queue WHERE NOT (source_kind=? AND source_id=?)
                AND instr(payload_path||screenshot_path||replay_path||diff_path, ?) LIMIT 1""",
                        (kind, iid, iid)).fetchone():
            blockers.append("Files referenced by another ticket")

        cluster_remaining = None
        entries = {}
        if report:
            if conn.execute("SELECT 1 FROM golden_promotions WHERE report_id=? AND staging!=''", (iid,)).fetchone():
                blockers.append("Golden Bank promotion pending")
            if row["status"] in ("receiving", "queued", "running") or conn.execute(
                    "SELECT 1 FROM pending_replays WHERE report_id=?", (iid,)).fetchone():
                blockers.append("Upload or replay still active")
            if conn.execute("""SELECT 1 FROM reports WHERE id<>? AND
                    instr(screenshot_relpath||burst_relpaths_json||payload_relpath||replay_relpath||
                          replay_seq_relpaths_json||diff_relpath||triage_json, ?) LIMIT 1""", (iid, iid)).fetchone():
                blockers.append("Files referenced by another report")
            allowed = {row["screenshot_relpath"], row["payload_relpath"], row["replay_relpath"], row["diff_relpath"]}
            allowed.update(_json_loads(row["burst_relpaths_json"], []))
            allowed.update(_json_loads(row["replay_seq_relpaths_json"], []))
            allowed.update(r[0] for r in conn.execute("SELECT relpath FROM report_chunks WHERE report_id=?", (iid,)))
            comparisons = _json_loads(row["triage_json"], {}).get("comparisons", {})
            allowed.update(c.get("diff") for c in comparisons.values())
            receipt = _json_loads(row["diagnostics_json"], {}).get("receipt", {})
            if "paused.png" in receipt.get("sha256", {}):
                allowed.add(f"reports/{iid}/paused.png")
            if any(p and (len(Path(p).parts) != 3 or Path(p).parts[1] != iid or
                          Path(p).parts[0] not in ("reports", "triage", "tmp_chunks"))
                   for p in allowed):
                blockers.append("Unexpected attachment path")
            for folder in ("reports", "triage", "tmp_chunks"):
                path = self.data_dir / folder / iid
                if not _present(path):
                    continue
                try:
                    entries[folder] = _deletion_snapshot(path)
                    if any(f"{folder}/{iid}/{name}" not in allowed for name in entries[folder]["files"]):
                        blockers.append("Unrecognized file in " + folder)
                except OSError:
                    blockers.append("Unsafe or shared files in " + folder)
        else:
            cluster = row["cluster_id"]
            cluster_remaining = conn.execute(
                "SELECT COUNT(*) FROM crashes WHERE cluster_id=? AND id<>?", (cluster, iid)).fetchone()[0]
            if conn.execute("""SELECT 1 FROM crashes c JOIN crash_clusters cl USING(cluster_id)
                    LEFT JOIN ai_queue q ON q.source_kind='crash' AND q.source_id=c.id
                    WHERE c.cluster_id=? AND (cl.merged_into_id!='' OR c.merged_into_id!='' OR
                    c.triage_status IN ('queued','running') OR q.status IN ('queued','in_progress')) LIMIT 1""",
                            (cluster,)).fetchone():
                blockers.append("Cluster is active or merged")
            expected = "" if metadata_only else f"crashes/{iid}.mcrash"
            if row["bundle_relpath"] != expected or (expected and conn.execute(
                    "SELECT 1 FROM crashes WHERE id<>? AND bundle_relpath=?", (iid, expected)).fetchone()):
                blockers.append("Unexpected or shared bundle")
            elif expected and _present(self.data_dir / expected):
                try:
                    entries["crashes"] = _deletion_snapshot(self.data_dir / expected)
                except OSError:
                    blockers.append("Unsafe or shared bundle")

        files = [info for entry in entries.values() for info in entry["files"].values()]
        preview = dict(self.storage_paths(kind, iid, metadata_only), id=iid, files=len(files),
                       bytes=sum(f[-1] for f in files), blockers=blockers, ai_tickets=len(tickets),
                       golden_preserved=bool(report and (row["golden_entry_id"] or any(gid for _, _, _, gid in tickets))),
                       cluster_remaining=cluster_remaining)
        facts = [kind, preview, entries, tickets, row["vet_status"], row["triage_status"],
                 row["status"] if report else row["cluster_id"]]
        preview["revision"] = hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()
        return preview, entries

    def removal_preview(self, kind: str, item_id: str) -> dict | None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute("BEGIN")
            plan = self._removal_plan(conn, kind, validate_uuid(item_id))
            if plan and conn.execute("SELECT 1 FROM removals WHERE kind=? AND item_id=?",
                                     (kind, item_id)).fetchone():
                plan[0]["blockers"].append("Storage recovery pending")
            return plan[0] if plan else None

    @staticmethod
    def _delete_rows(conn: sqlite3.Connection, kind: str, iid: str) -> None:
        conn.execute("DELETE FROM ai_queue WHERE source_kind=? AND source_id=?", (kind, iid))
        if kind == "report":
            conn.execute("DELETE FROM report_chunks WHERE report_id=?", (iid,))
            conn.execute("DELETE FROM reports WHERE id=?", (iid,))
            return
        cluster = conn.execute("SELECT cluster_id FROM crashes WHERE id=?", (iid,)).fetchone()[0]
        conn.execute("DELETE FROM crashes WHERE id=?", (iid,))
        conn.execute("DELETE FROM crash_cluster_testers WHERE cluster_id=?", (cluster,))
        conn.execute("""INSERT INTO crash_cluster_testers SELECT DISTINCT cluster_id, tester_id
                        FROM crashes WHERE cluster_id=?""", (cluster,))
        summary = conn.execute("""SELECT COUNT(*), COUNT(DISTINCT tester_id), MIN(created_at), MAX(created_at)
                                  FROM crashes WHERE cluster_id=?""", (cluster,)).fetchone()
        if not summary[0]:
            conn.execute("DELETE FROM crash_clusters WHERE cluster_id=?", (cluster,))
            return
        latest = conn.execute("""SELECT triage_status, vet_status, ai_ticket_id, vet_hint, title
                                FROM crashes WHERE cluster_id=?
                                ORDER BY ai_ticket_id!='' DESC, created_at DESC, id LIMIT 1""", (cluster,)).fetchone()
        conn.execute("""UPDATE crash_clusters SET total_hits=?, unique_testers=?, first_seen_at=?, last_seen_at=?,
                        triage_status=?, vet_status=?, ai_ticket_id=?, vet_hint=?, title=? WHERE cluster_id=?""",
                     (*summary, *latest, cluster))

    def _moves(self, kind: str, iid: str, journal: dict):
        name = validate_uuid(iid) + (".mcrash" if kind == "crash" else "")
        suffix = validate_uuid(journal["nonce"])
        for folder, recorded in journal["entries"].items():
            if folder not in (("crashes",) if kind == "crash" else ("reports", "triage", "tmp_chunks")):
                raise OSError("Invalid removal location")
            root = self.data_dir / folder
            yield root / name, root / (".removing-" + suffix), recorded

    def _settle_journal(self, conn: sqlite3.Connection, kind: str, iid: str) -> None:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT committed, journal FROM removals WHERE kind=? AND item_id=?",
                           (kind, iid)).fetchone()
        if row and row["journal"]:
            for move in self._moves(kind, iid, json.loads(row["journal"])):
                self.check_storage()
                _settle_removal(*move, row["committed"])
            # A committed ID remains retired, so a late upload retry cannot
            # recreate the deleted evidence or inflate historical counts.
            action = "UPDATE removals SET journal=''" if row["committed"] else "DELETE FROM removals"
            conn.execute(action + " WHERE kind=? AND item_id=?", (kind, iid))
        conn.execute("COMMIT")

    def recover_removals(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            for row in conn.execute("SELECT kind,item_id FROM removals WHERE journal!=''").fetchall():
                try:
                    self._settle_journal(conn, *row)
                except OSError:
                    conn.rollback()  # Leave the inventory for a later safe retry.

    def remove_item(self, kind: str, item_id: str, revision: str) -> dict | None:
        """Record intent, park owned files, commit metadata, then clean up."""
        iid = validate_uuid(item_id)
        with self._lock, closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            plan = self._removal_plan(conn, kind, iid)
            if not plan:
                return None
            preview, entries = plan
            if conn.execute("SELECT 1 FROM removals WHERE kind=? AND item_id=?", (kind, iid)).fetchone():
                preview["blockers"].append("Storage recovery pending")
            if preview["blockers"] or preview["revision"] != revision:
                return {"deleted": False, "preview": preview}
            journal = {"entries": entries, "nonce": str(uuid.uuid4())}
            conn.execute("INSERT INTO removals(kind,item_id,journal) VALUES (?,?,?)",
                         (kind, iid, _json_dumps(journal)))
            conn.execute("COMMIT")
            deleted_ticket_ids: list[str] = []
            try:
                conn.execute("BEGIN IMMEDIATE")
                if (self._removal_plan(conn, kind, iid) != plan or not conn.execute(
                        "SELECT 1 FROM removals WHERE kind=? AND item_id=? AND journal=?",
                        (kind, iid, _json_dumps(journal))).fetchone()):
                    raise OSError("Item changed while preparing removal")
                deleted_ticket_ids = [
                    r[0] for r in conn.execute(
                        "SELECT id FROM ai_queue WHERE source_kind=? AND source_id=?", (kind, iid)
                    ).fetchall()
                ]
                for source, staged, recorded in self._moves(kind, iid, journal):
                    self.check_storage()
                    if _present(staged):
                        raise OSError("Staging path occupied")
                    source.rename(staged)
                    _sync_parent(staged)
                    if _deletion_snapshot(staged) != recorded:
                        raise OSError("Files changed during removal")
                self._delete_rows(conn, kind, iid)
                conn.execute("UPDATE removals SET committed=1 WHERE kind=? AND item_id=?", (kind, iid))
                conn.execute("COMMIT")
            except Exception:
                conn.rollback()
                self._settle_journal(conn, kind, iid)
                raise
            pending = False
            try:
                self._settle_journal(conn, kind, iid)
            except (OSError, sqlite3.Error):
                pending = True
            # Clean up any per-ticket verified replay cache under data_dir/verified (never touches qa_dir Golden Bank)
            verified_root = (self.data_dir / "verified").resolve()
            for tid in deleted_ticket_ids:
                try:
                    clean_tid = validate_ticket_id(tid)
                    vdir = self.data_dir / "verified" / clean_tid
                    if vdir.is_dir() and not vdir.is_symlink() and vdir.resolve().parent == verified_root:
                        shutil.rmtree(vdir, ignore_errors=True)
                except ValueError:
                    pass
            return {"id":iid, "deleted":True, "cleanup_pending":pending,
                    "files":preview["files"], "bytes":preview["bytes"]}

    # ------------------------------------------------------------------
    # Stats & LRU Disk Quota Pruning
    # ------------------------------------------------------------------
    def get_summary_stats(self, online_window_sec: int = DEFAULT_ONLINE_WINDOW_SEC) -> dict[str, Any]:
        connected = self.list_connected_testers(online_window_sec=online_window_sec)
        with self._lock:
            conn = self._connect()
            try:
                r_tot = conn.execute("SELECT COUNT(*) AS c FROM reports").fetchone()["c"]
                r_unvetted = conn.execute("SELECT COUNT(*) AS c FROM reports WHERE vet_status = 'open'").fetchone()["c"]
                r_queued = conn.execute("SELECT COUNT(*) AS c FROM reports WHERE triage_status IN ('queued', 'running')").fetchone()["c"]
                c_tot = conn.execute("SELECT COUNT(*) AS c FROM crashes").fetchone()["c"]
                cl_tot = conn.execute("SELECT COUNT(*) AS c FROM crash_clusters").fetchone()["c"]
                ai_q = conn.execute("SELECT COUNT(*) AS c FROM ai_queue WHERE status IN ('queued', 'in_progress')").fetchone()["c"]
                ai_proc_unbanked = conn.execute(
                    "SELECT COUNT(*) AS c FROM ai_queue WHERE status = 'fixed' AND golden_id = '' AND archived_at = ''"
                ).fetchone()["c"]
                t_active = conn.execute("SELECT COUNT(*) AS c FROM testers WHERE revoked = 0").fetchone()["c"]
                return {
                    "reports_total": int(r_tot),
                    "reports_unvetted": int(r_unvetted),
                    "triage_pending": int(r_queued),
                    "triage_queued": int(r_queued),
                    "crashes_total": int(c_tot),
                    "clusters_total": int(cl_tot),
                    "ai_queue_pending": int(ai_q),
                    "ai_processed_unbanked": int(ai_proc_unbanked),
                    "testers_active": int(t_active),
                    "connected_count": len(connected),
                    "min_git_rev": self.get_min_git_rev(),
                }
            finally:
                conn.close()

    def _compute_data_bytes(self) -> int:
        total = 0
        for sub in ("crashes", "reports", "triage", "tmp_chunks", "verified"):
            root = self.data_dir / sub
            if not root.exists():
                continue
            for dirpath, _dirnames, filenames in os.walk(root):
                for fn in filenames:
                    try:
                        total += (Path(dirpath) / fn).stat().st_size
                    except OSError:
                        pass
        return total

    def enforce_disk_quota(self, max_bytes: int) -> dict[str, Any]:
        """Prune oldest non-vetted/dismissed payloads until disk usage <= max_bytes.
        Strictly preserves vetted AI-queue items and golden-bank items."""
        if max_bytes <= 0:
            return {"used_bytes": self._compute_data_bytes(), "pruned_items": 0}
        used = self._compute_data_bytes()
        if used <= max_bytes:
            return {"used_bytes": used, "pruned_items": 0}

        pruned = 0
        with self._lock:
            conn = self._connect()
            try:
                # Candidate reports: not vetted, not golden, and not referenced by an active AI ticket.
                cand_reports = conn.execute(
                    """
                    SELECT r.id, r.payload_relpath, r.screenshot_relpath, r.burst_relpaths_json,
                           r.replay_relpath, r.replay_seq_relpaths_json, r.diff_relpath, r.vet_status, r.created_at
                    FROM reports r
                    WHERE r.vet_status NOT IN ('vetted', 'golden')
                      AND NOT EXISTS (SELECT 1 FROM golden_promotions WHERE report_id=r.id AND staging!='')
                      AND (r.ai_ticket_id = '' OR NOT EXISTS (
                          SELECT 1 FROM ai_queue a WHERE a.id = r.ai_ticket_id AND a.status != 'dismissed'
                      ))
                    ORDER BY CASE r.vet_status WHEN 'dismissed' THEN 0 ELSE 1 END ASC, r.created_at ASC
                    """
                ).fetchall()

                for r in cand_reports:
                    if used <= max_bytes:
                        break
                    rid = r["id"]
                    freed = 0
                    for d_sub in ("reports", "triage", "tmp_chunks"):
                        target_dir = self.data_dir / d_sub / rid
                        if target_dir.is_dir():
                            for dp, _dn, fns in os.walk(target_dir):
                                for fn in fns:
                                    try:
                                        freed += (Path(dp) / fn).stat().st_size
                                    except OSError:
                                        pass
                            shutil.rmtree(target_dir, ignore_errors=True)
                    conn.execute("DELETE FROM report_chunks WHERE report_id = ?", (rid,))
                    conn.execute("DELETE FROM reports WHERE id = ?", (rid,))
                    used = max(0, used - freed)
                    pruned += 1

                if used > max_bytes:
                    cand_crashes = conn.execute(
                        """
                        SELECT c.id, c.bundle_relpath, c.bundle_bytes
                        FROM crashes c
                        WHERE c.vet_status NOT IN ('vetted', 'golden')
                          AND (c.ai_ticket_id = '' OR NOT EXISTS (
                              SELECT 1 FROM ai_queue a WHERE a.id = c.ai_ticket_id AND a.status != 'dismissed'
                          ))
                        ORDER BY CASE c.vet_status WHEN 'dismissed' THEN 0 ELSE 1 END ASC, c.created_at ASC
                        """
                    ).fetchall()
                    for c in cand_crashes:
                        if used <= max_bytes:
                            break
                        freed = 0
                        if c["bundle_relpath"]:
                            bp = self.data_dir / c["bundle_relpath"]
                            if bp.is_file():
                                try:
                                    freed = bp.stat().st_size
                                except OSError:
                                    pass
                                bp.unlink(missing_ok=True)
                        conn.execute("DELETE FROM crashes WHERE id = ?", (c["id"],))
                        used = max(0, used - freed)
                        pruned += 1
            finally:
                conn.close()

        return {"used_bytes": self._compute_data_bytes(), "pruned_items": pruned}
