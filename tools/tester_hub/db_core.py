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


class TesterHubDBCoreMixin:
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
