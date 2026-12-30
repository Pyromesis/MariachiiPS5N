#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Mariachii Closed Dev-Tester Hub: Dual-Listener Split-Security Server.

Runs two completely separate HTTP servers:
1. Ingest Listener (default 127.0.0.1:8787) — exposes ONLY `/v1/*` for PS5 / Cloudflare Tunnel.
2. Admin Listener (default 127.0.0.1:8788) — exposes WebUI, `/admin/api/*`, `/admin/ws`, `/admin/media/*`.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict, deque
from compression import zstd
from dataclasses import dataclass, field
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import uuid
from typing import Any

from aiohttp import web
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from ai_queue import build_ticket_bundle, format_ticket_markdown  # noqa: E402
from db import (  # noqa: E402
    BURST_NAME_RE,
    ConflictError,
    HEX64_RE,
    LARGE_PACKED_BYTES,
    LARGE_REPLAY_BYTES,
    MAX_BURST_SLOTS,
    MAX_FLICKER_FRAMES,
    MAX_PLAY_MS,
    MIN_FLICKER_FRAMES,
    TesterHubDB,
    VALID_CATEGORIES,
    VALID_CRASH_KINDS,
    VALID_PAYLOAD_TYPES,
    VALID_PROCESSED_FILTERS,
    require_data_mount,
    utc_now_iso,
    validate_hex64,
    validate_safe_filename,
    validate_ticket_id,
    validate_uuid,
)
from triage_worker import (  # noqa: E402
    DEFAULT_REPLAY_BIN,
    HEAVY_LOCK_PATH,
    MIN_MEM_AVAILABLE_MIB,
    run_processed_reverify,
)

CLIENT_MAX_SIZE = 96 * 1024 * 1024
MAX_CREATE_INLINE_BYTES = 64 * 1024 * 1024
MAX_CHUNK_BYTES = 16 * 1024 * 1024
MAX_COMPRESSED_UPLOAD_BYTES = 256 * 1024 * 1024
MAX_DECOMPRESSED_ZSTD_BYTES = 512 * 1024 * 1024
MAX_PART_BYTES = 16 * 1024 * 1024
MAX_META_BYTES = 2 * 1024 * 1024
MAX_CHUNK_INDEX = 64
LARGE_CHUNK_BYTES = 12 << 20
LARGE_CHUNK_COUNT = (LARGE_PACKED_BYTES + LARGE_CHUNK_BYTES - 1) // LARGE_CHUNK_BYTES
UPLOAD_TIMEOUT = 60.0
SESSION_COOKIE_NAME = "mariachii_admin_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600
WEB_DIR = THIS_DIR / "web"
TESTER_REQ_KEY = web.RequestKey("tester", dict)
HARDWARE_ID_REQ_KEY = web.RequestKey("hardware_id", str)
CACHED_BODY_REQ_KEY = web.RequestKey("cached_body", bytes)
UPLOAD_PARTS = web.RequestKey("upload_parts", dict)
HARDWARE_MISMATCH_PAYLOAD = {
    "ok": False,
    "error": "hardware_mismatch",
    "message": "This tester key is permanently bound to another console.",
}
GIT_HEX_REV_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_REV_CACHE_MAX = 512


def _strip_dirty_suffix(rev: str) -> str:
    s = rev.strip()
    if s.lower().endswith("-dirty"):
        return s[:-6]
    return s


def is_git_rev_allowed(
    client_rev: str,
    min_rev: str,
    repo_root: Path = REPO_ROOT,
    cache: dict[tuple[str, str], bool] | None = None,
) -> bool | None:
    """Check Git ancestry, not build dates. None means the check needs to be retried."""
    req = min_rev.strip()
    if not req:
        return True
    cur = client_rev.strip()
    if not cur:
        return False
    if cur == req:
        return True

    base_req = _strip_dirty_suffix(req)
    base_cur = _strip_dirty_suffix(cur)
    if base_cur == base_req and base_req:
        return True
    if not GIT_HEX_REV_RE.fullmatch(base_req) or not GIT_HEX_REV_RE.fullmatch(base_cur):
        return False

    cache_key = (base_req.lower(), base_cur.lower())
    if cache is not None and cache_key in cache:
        return cache[cache_key]

    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}

    def _resolve_commit(sha: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), "rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}"],
                capture_output=True,
                text=True,
                timeout=3.0,
                env=env,
            )
        except (OSError, subprocess.SubprocessError, UnicodeError):
            return None
        if proc.returncode == 1:
            return ""
        resolved = proc.stdout.strip().lower()
        if proc.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", resolved):
            return None
        return resolved

    full_req = _resolve_commit(base_req)
    if not full_req:
        return None
    full_cur = _resolve_commit(base_cur)
    if full_cur is None:
        return None
    if not full_cur:
        # Do not cache unresolved SHAs so newly committed local dev builds work immediately.
        return False

    if full_cur == full_req:
        allowed = True
    else:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), "merge-base", "--is-ancestor", full_req, full_cur],
                capture_output=True,
                text=True,
                timeout=3.0,
                env=env,
            )
        except (OSError, subprocess.SubprocessError, UnicodeError):
            return None
        if proc.returncode not in (0, 1):
            return None
        allowed = proc.returncode == 0

    if cache is not None:
        if len(cache) >= _REV_CACHE_MAX:
            cache.clear()
        cache[cache_key] = allowed
    return allowed


@dataclass
class HubConfig:
    data_dir: Path
    qa_dir: Path
    ingest_host: str = "127.0.0.1"
    ingest_port: int = 8787
    admin_host: str = "127.0.0.1"
    admin_port: int = 8788
    admin_token: str = ""
    max_gb: float = 50.0
    rate_limit_rpm: int = 120
    min_git_rev: str = ""
    public_ingest_url: str = "https://ingest.example.invalid"
    fallback_ip: str = ""
    large_replays: bool = False
    replay_bin: Path = field(default_factory=lambda: Path(os.environ.get("TESTER_HUB_REPLAY_BIN", str(DEFAULT_REPLAY_BIN))))
    reverify_min_mem_mib: int = MIN_MEM_AVAILABLE_MIB
    reverify_lock_path: Path = HEAVY_LOCK_PATH
    reverify_no_validation: bool = False
    repo_root: Path = REPO_ROOT

    @property
    def max_bytes(self) -> int:
        if self.max_gb <= 0:
            return 0
        return int(self.max_gb * (1024 ** 3))

    @classmethod
    def from_env(cls, data_override: str = "") -> "HubConfig":
        data_dir = Path(data_override or os.environ.get("TESTER_HUB_DATA_DIR") or "")
        require_data_mount(data_dir)
        qa_dir = Path(os.environ.get("MARIACHII_QA_DIR") or (Path.home() / ".local" / "share" / "mariachii-qa"))
        return cls(
            data_dir=data_dir,
            qa_dir=qa_dir,
            ingest_host=os.environ.get("TESTER_HUB_INGEST_HOST", "127.0.0.1"),
            ingest_port=int(os.environ.get("TESTER_HUB_INGEST_PORT", "8787")),
            admin_host=os.environ.get("TESTER_HUB_ADMIN_HOST", "127.0.0.1"),
            admin_port=int(os.environ.get("TESTER_HUB_ADMIN_PORT", "8788")),
            admin_token=os.environ.get("TESTER_HUB_ADMIN_TOKEN", ""),
            max_gb=float(os.environ.get("TESTER_HUB_MAX_GB", "50")),
            rate_limit_rpm=int(os.environ.get("TESTER_HUB_RATE_LIMIT_RPM", "120")),
            min_git_rev=os.environ.get("TESTER_HUB_MIN_GIT_REV", ""),
            public_ingest_url=os.environ.get("TESTER_HUB_PUBLIC_URL", "https://ingest.example.invalid"),
            fallback_ip=os.environ.get("TESTER_HUB_FALLBACK_IP", ""),
            large_replays=os.environ.get("TESTER_HUB_LARGE_REPLAYS") == "1",
        )


class SlidingWindowLimiter:
    def __init__(self, max_rpm: int) -> None:
        self.max_rpm = max_rpm
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        if self.max_rpm <= 0:
            return True
        now = time.monotonic()
        cutoff = now - 60.0
        q = self._hits[key]
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= self.max_rpm:
            return False
        q.append(now)
        return True

    def retry_after(self, key: str) -> int:
        hits = self._hits.get(key)
        if not hits:
            return 1
        # Wait for the oldest request in the sliding window to expire.
        return min(61, max(1, int(60 + hits[0] - time.monotonic()) + 1))


@dataclass
class HubRuntime:
    config: HubConfig
    db: TesterHubDB
    limiter: SlidingWindowLimiter
    ws_clients: set[web.WebSocketResponse] = field(default_factory=set)
    last_triaged_cursor: str = ""
    writes: asyncio.Lock = field(default_factory=asyncio.Lock)
    bank_writes: asyncio.Lock = field(default_factory=asyncio.Lock)
    receivers: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(2))

    # A multi-GiB disk verification can outlive a proxy request. Pin its chunks
    # and reserve the assembled copy without blocking other testers' uploads.
    verifying: dict[str, tuple[str, asyncio.Task]] = field(default_factory=dict)
    verification_slot: asyncio.Lock = field(default_factory=asyncio.Lock)
    reserved_bytes: int = 0
    # Strictly serialize Processed tab Linux GPU-1 re-replay jobs (max 1 active).
    reverify_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    reverify_tasks: dict[str, asyncio.Task[None]] = field(default_factory=dict)
    rev_ancestry_cache: dict[tuple[str, str], bool] = field(default_factory=dict)

    def check_space(self, needed: int) -> None:
        self.db.check_space(needed + self.reserved_bytes, self.config.max_bytes)

    def __post_init__(self) -> None:
        self.last_triaged_cursor = utc_now_iso()

    async def broadcast(self, event_type: str, data: dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        payload = json.dumps({"type": event_type, "ts": utc_now_iso(), "data": data}, ensure_ascii=True)
        dead: list[web.WebSocketResponse] = []
        for ws in list(self.ws_clients):
            try:
                if ws.closed:
                    dead.append(ws)
                else:
                    await asyncio.wait_for(ws.send_str(payload), timeout=2)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    def make_session_cookie_value(self) -> str:
        exp = int(time.time()) + SESSION_TTL_SECONDS
        msg = f"{exp}".encode("ascii")
        key = hashlib.sha256(self.config.admin_token.encode("utf-8")).digest()
        sig = hmac.new(key, msg, hashlib.sha256).hexdigest()
        return f"{exp}.{sig}"

    def verify_session_cookie(self, val: str) -> bool:
        if not self.config.admin_token:
            return True
        if not val or "." not in val:
            return False
        exp_s, sig = val.split(".", 1)
        if not exp_s.isdigit():
            return False
        if int(exp_s) < int(time.time()):
            return False
        key = hashlib.sha256(self.config.admin_token.encode("utf-8")).digest()
        expected = hmac.new(key, exp_s.encode("ascii"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)

    def is_admin_authenticated(self, request: web.Request) -> bool:
        token = self.config.admin_token
        if not token:
            return True
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            candidate = auth[7:].strip()
            if hmac.compare_digest(candidate, token):
                return True
        cookie = request.cookies.get(SESSION_COOKIE_NAME, "")
        return self.verify_session_cookie(cookie)


def _extract_bearer(request: web.Request) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        return auth[7:].strip()
    return ""


async def _read_part_capped(part: Any, max_bytes: int) -> bytes:
    buf = bytearray()
    while True:
        chunk = await part.read_chunk(262144)
        if not chunk:
            break
        if len(buf) + len(chunk) > max_bytes:
            raise web.HTTPRequestEntityTooLarge(
                max_bytes,
                len(buf) + len(chunk),
                content_type="application/json",
                text=json.dumps({"ok": False, "error": "payload_too_large"}),
            )
        buf.extend(chunk)
    return bytes(buf)


async def _receive_upload(request: web.Request) -> None:
    """Read bounded input before serializing disk mutations and receipt creation."""
    if request.path not in ("/v1/reports", "/v1/crashes"):
        # Request.read() caches the body for the chunk, burst, and completion handlers.
        if ("/chunk/" not in request.path and "/burst/" not in request.path) or (
            request.content_length or 0
        ) <= MAX_CHUNK_BYTES:
            await request.read()
        return
    parts = {}
    allowed = {"bundle"} if request.path == "/v1/crashes" else {
        "screenshot", "paused", *(f"burst_{i}" for i in range(MAX_BURST_SLOTS))}
    reader = await request.multipart()
    while (part := await reader.next()) is not None:
        name = part.name or ""
        if name in parts:
            raise web.HTTPBadRequest(text="Duplicate attachment")
        if name.startswith("burst_") and name not in allowed:
            raise web.HTTPBadRequest(text="Unexpected frame ordinal")
        data = await _read_part_capped(part, MAX_PART_BYTES if name in allowed else MAX_META_BYTES)
        if name in allowed or name == "meta":
            parts[name] = data
    request[UPLOAD_PARTS] = parts


def _metadata(parts: dict[str, bytes]) -> dict[str, Any]:
    try:
        meta = json.loads(parts.get("meta", b""))
    except (ValueError, UnicodeError) as exc:
        raise web.HTTPBadRequest(text="Invalid upload metadata") from exc
    if not isinstance(meta, dict):
        raise web.HTTPBadRequest(text="Expected upload metadata object")
    return meta


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _save_attachment(path: Path, data: bytes) -> None:
    out = path.open("xb")
    try:
        with out:
            if out.write(data) != len(data):
                raise OSError("Short attachment write")
            out.flush()
            os.fsync(out.fileno())
        _sync_dir(path.parent)
    except OSError:
        path.unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _check_images(db: TesterHubDB, report: dict[str, Any], *, allow_missing_deferred: bool = False) -> bool:
    """Check the original image bytes before acknowledging a completed transfer."""
    db.check_storage()
    folder = db.data_dir / "reports" / report["id"]
    receipt = report["diagnostics"].get("receipt", {})
    deferred = {f"burst_{i}.png" for i in receipt.get("deferred_bursts", []) if isinstance(i, int)}
    for name, expected in receipt.get("sha256", {}).items():
        if not re.fullmatch(r"(?:screenshot|paused|burst_(?:[0-9]|[1-4][0-9]|5[0-8]))\.png", name):
            return False
        path = folder / name
        if path.resolve() != path:
            return False
        if not path.is_file():
            if allow_missing_deferred and name in deferred:
                continue
            return False
        if _sha256_file(path) != expected:
            return False
    return True


def _missing_deferred_bursts(db: TesterHubDB, report: dict[str, Any]) -> list[int]:
    receipt = report["diagnostics"].get("receipt", {})
    deferred = receipt.get("deferred_bursts") or []
    hashes = receipt.get("sha256") or {}
    folder = db.data_dir / "reports" / report["id"]
    missing: list[int] = []
    for idx in deferred:
        if not isinstance(idx, int) or not 0 <= idx < MAX_BURST_SLOTS:
            continue
        name = f"burst_{idx}.png"
        path = folder / name
        if not path.is_file() or _sha256_file(path) != hashes.get(name):
            missing.append(idx)
    return missing


def _report_fingerprint(meta: dict, hashes: dict) -> str:
    return hashlib.sha256(json.dumps([meta, hashes], sort_keys=True).encode()).hexdigest()


def _validate_png(data: bytes) -> None:
    try:
        with Image.open(io.BytesIO(data), formats=["PNG"]) as img:
            if img.width > 1920 or img.height > 1080:
                raise ValueError("Image dimensions exceed native resolution")
            img.load()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise web.HTTPBadRequest(text="Invalid screenshot") from exc


def _incident_id(tester: dict[str, Any], meta: dict[str, Any], kind: str) -> str:
    key = meta.get("incident_id")
    if not key:
        return str(uuid.uuid4())
    try:
        key = validate_hex64(str(key), "incident_id")
    except ValueError as exc:
        raise web.HTTPBadRequest(text="Invalid incident ID") from exc
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"{kind}:{tester['id']}:{key}"))


def _assemble_and_verify_sync(
    *,
    chunk_paths: list[Path],
    dest_path: Path,
    expected_sha256: str,
    expected_compressed_size: int,
    payload_type: str,
    expected_raw_size: int,
    expected_raw_sha: str,
    large_replay: bool = False,
) -> tuple[int, int]:
    """Assemble in order and enforce both negotiated limits while streaming."""
    packed_limit = LARGE_PACKED_BYTES if large_replay else MAX_COMPRESSED_UPLOAD_BYTES
    raw_limit = LARGE_REPLAY_BYTES if large_replay else MAX_DECOMPRESSED_ZSTD_BYTES
    if expected_raw_size:
        raw_limit = min(raw_limit, expected_raw_size)
    dest_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp_dest = dest_path.with_suffix(dest_path.suffix + ".tmp")
    hasher = hashlib.sha256()
    total_compressed = 0

    try:
        with tmp_dest.open("wb") as fout:
            for cp in chunk_paths:
                with cp.open("rb") as fin:
                    while True:
                        blk = fin.read(1 << 20)
                        if not blk:
                            break
                        total_compressed += len(blk)
                        if total_compressed > packed_limit:
                            raise web.HTTPRequestEntityTooLarge(
                                packed_limit,
                                total_compressed,
                                content_type="application/json",
                                text=json.dumps({"ok": False, "error": "compressed_limit_exceeded"}),
                            )
                        hasher.update(blk)
                        fout.write(blk)
            fout.flush()
            os.fsync(fout.fileno())

        if total_compressed != expected_compressed_size or hasher.hexdigest() != expected_sha256:
            raise web.HTTPConflict(
                content_type="application/json",
                text=json.dumps({
                    "ok": False,
                    "error": "sha256_or_size_mismatch",
                    "actual_sha256": hasher.hexdigest(),
                    "actual_size": total_compressed,
                }),
            )

        decompressed_bytes = 0
        raw_hash = hashlib.sha256()
        if payload_type != "none":
            dec = zstd.ZstdDecompressor()
            saw_any_frame = False
            frame_open = False
            try:
                with tmp_dest.open("rb") as fin:
                    while True:
                        blk = fin.read(1 << 20)
                        if not blk:
                            break
                        pending = blk
                        while pending:
                            saw_any_frame = True
                            frame_open = True
                            out = dec.decompress(pending, max_length=1 << 20)
                            pending = b""
                            while True:
                                if out:
                                    raw_hash.update(out)
                                    decompressed_bytes += len(out)
                                    if decompressed_bytes > raw_limit:
                                        raise web.HTTPRequestEntityTooLarge(
                                            raw_limit,
                                            decompressed_bytes,
                                            content_type="application/json",
                                            text=json.dumps({"ok": False, "error": "zstd_bomb_rejected"}),
                                        )
                                if dec.eof:
                                    frame_open = False
                                    pending = dec.unused_data
                                    dec = zstd.ZstdDecompressor()
                                    break
                                if dec.needs_input:
                                    break
                                out = dec.decompress(b"", max_length=1 << 20)
                if not saw_any_frame or frame_open:
                    raise web.HTTPBadRequest(
                        content_type="application/json",
                        text=json.dumps({"ok": False, "error": "invalid_zstd_stream: truncated zstd frame"}),
                    )
            except web.HTTPException:
                raise
            except Exception as exc:
                raise web.HTTPBadRequest(
                    content_type="application/json",
                    text=json.dumps({"ok": False, "error": f"invalid_zstd_stream: {exc}"}),
                )

        if (expected_raw_size and expected_raw_size != decompressed_bytes) or (
                expected_raw_sha and raw_hash.hexdigest() != expected_raw_sha):
            raise web.HTTPBadRequest(text="Replay payload size or hash mismatch")
        os.replace(tmp_dest, dest_path)
        _sync_dir(dest_path.parent)
        return total_compressed, decompressed_bytes
    except Exception:
        tmp_dest.unlink(missing_ok=True)
        raise


# ======================================================================
# Ingest App (/v1/* ONLY)
# ======================================================================
def _delivery_trace(request: web.Request, response: web.Response) -> str:
    """Correlate successful uploads and resume calls without identifying the tester."""
    if response.status != 200 or response.content_type != "application/json":
        return ""
    ref = request.match_info.get("id")
    if request.path in ("/v1/crashes", "/v1/reports"):
        reply = json.loads(response.body)
        ref = reply.get("crash_id") or reply.get("report_id")
    if not ref:
        return ""
    try:
        ref = validate_uuid(ref)
    except ValueError:
        return ""
    # This optional edge label is diagnostic only. It cannot authenticate
    # requests, prove the route on its own or establish an off-LAN client.
    rays = request.headers.getall("CF-Ray", [])
    match = re.fullmatch(r"([a-fA-F0-9]{16,32})(?:-[A-Za-z]{3})?", rays[0]) if len(rays) == 1 else None
    edge = match[1].lower() if match else "-"
    trace = uuid.uuid4().hex
    response.headers["X-Mariachii-Trace"] = trace
    return f" trace={trace} ref={ref} edge={edge}"


def create_ingest_app(rt: HubRuntime) -> web.Application:
    @web.middleware
    async def ingest_auth_middleware(request: web.Request, handler: Any) -> web.StreamResponse:
        t0 = time.monotonic()
        cl = request.content_length if request.content_length is not None else -1
        status_code = 500
        trace = ""
        try:
            if not request.path.startswith("/v1/"):
                status_code = 404
                return web.json_response({"ok": False, "error": "not_found"}, status=404)

            token = _extract_bearer(request)
            if not token and request.path == "/v1/handshake":
                # Allow JSON body fallback only on /v1/handshake when Bearer header omitted.
                raw = await request.read()
                request[CACHED_BODY_REQ_KEY] = raw
                try:
                    body_obj = json.loads(raw.decode("utf-8"))
                    token = str(body_obj.get("tester_key") or "").strip()
                except Exception:
                    token = ""

            if not token:
                status_code = 401
                return web.json_response({"ok": False, "error": "revoked_key", "message": "Missing tester key"}, status=401)

            tester = rt.db.authenticate_tester(token)
            if tester is None:
                status_code = 401
                return web.json_response({"ok": False, "error": "revoked_key", "message": "Invalid tester key"}, status=401)
            if tester["revoked"]:
                status_code = 403
                return web.json_response({"ok": False, "error": "revoked_key", "message": "Tester key revoked"}, status=403)

            if not rt.limiter.allow(tester["id"]):
                status_code = 429
                wait = rt.limiter.retry_after(tester["id"])
                return web.json_response({"ok": False, "error": "rate_limited", "retry_after": wait},
                                         status=429, headers={"Retry-After": str(wait)})

            # Strictly validate hardware_id (^[0-9a-f]{64}$) on every authenticated /v1/* endpoint.
            hdr_hwid = request.headers.get("X-Mariachii-Hardware-Id")
            body_hwid: Any = None
            if request.path == "/v1/handshake":
                raw = request.get(CACHED_BODY_REQ_KEY)
                if raw is None:
                    raw = await request.read()
                    request[CACHED_BODY_REQ_KEY] = raw
                try:
                    parsed_body = json.loads(raw.decode("utf-8")) if raw else {}
                except Exception:
                    status_code = 400
                    return web.json_response({"ok": False, "error": "bad_json"}, status=400)
                if not isinstance(parsed_body, dict):
                    status_code = 400
                    return web.json_response({"ok": False, "error": "bad_json"}, status=400)
                if "hardware_id" in parsed_body:
                    body_hwid = parsed_body.get("hardware_id")

            if hdr_hwid is not None and body_hwid is not None:
                if (not isinstance(hdr_hwid, str) or not isinstance(body_hwid, str) or
                        not HEX64_RE.fullmatch(hdr_hwid) or hdr_hwid != body_hwid):
                    status_code = 400
                    return web.json_response(
                        {"ok": False, "error": "hardware_id_required", "message": "Invalid or mismatched hardware_id."},
                        status=400,
                    )
                hardware_id = hdr_hwid
            else:
                candidate = hdr_hwid if hdr_hwid is not None else body_hwid
                if not isinstance(candidate, str) or not HEX64_RE.fullmatch(candidate):
                    status_code = 400
                    return web.json_response(
                        {"ok": False, "error": "hardware_id_required", "message": "Valid 64-char lowercase hex hardware_id is required."},
                        status=400,
                    )
                hardware_id = candidate

            bound_hwid = str(tester.get("bound_hardware_id") or "")
            if bound_hwid and bound_hwid != hardware_id:
                status_code = 403
                return web.json_response(HARDWARE_MISMATCH_PAYLOAD, status=403)
            if request.path != "/v1/handshake" and not bound_hwid:
                status_code = 403
                return web.json_response(HARDWARE_MISMATCH_PAYLOAD, status=403)

            request[TESTER_REQ_KEY] = tester
            request[HARDWARE_ID_REQ_KEY] = hardware_id
            scope = request.headers.get("X-Retry-Scope")
            if scope is not None and scope != rt.db.retry_scope:
                status_code = 409
                return web.json_response({"ok": False, "error": "receiver_changed"}, status=409)
            if request.method == "POST" and request.path != "/v1/handshake":
                async with rt.receivers:
                    try:
                        async with asyncio.timeout(UPLOAD_TIMEOUT):
                            await _receive_upload(request)
                    except TimeoutError:
                        status_code = 408
                        return web.json_response({"ok": False, "error": "upload_timeout"}, status=408)
                    async with rt.writes:
                        resp = await handler(request)
                        rt.db.check_storage()
            else:
                resp = await handler(request)
            status_code = resp.status
            trace = _delivery_trace(request, resp)
            return resp
        except web.HTTPException as exc:
            status_code = exc.status
            raise
        except (OSError, sqlite3.Error):
            status_code = 507
            return web.json_response({"ok": False, "error": "storage_unavailable"}, status=507)
        finally:
            dt_ms = (time.monotonic() - t0) * 1000.0
            print(
                f"ingest: {request.method} {request.path} -> {status_code} ({dt_ms:.1f}ms, cl={cl}B){trace}",
                flush=True,
            )

    async def handle_handshake(request: web.Request) -> web.Response:
        tester = request[TESTER_REQ_KEY]
        raw = request.get(CACHED_BODY_REQ_KEY)
        if raw is None:
            raw = await request.read()
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            return web.json_response({"ok": False, "error": "bad_json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "bad_json"}, status=400)

        git_rev = str(body.get("git_rev") or "").strip()
        ps5_model = str(body.get("ps5_model") or "").strip()
        sim_fat_slim = bool(body["sim_fat_slim"]) if "sim_fat_slim" in body else None
        raw_state = str(body.get("session_state") or "").strip().lower()
        game_title = str(body.get("game_title") or "").strip()
        program_id = str(body.get("program_id") or "").strip()

        min_rev = rt.db.get_min_git_rev()
        rev_ok = True
        if min_rev:
            rev_ok = await asyncio.to_thread(
                is_git_rev_allowed,
                git_rev,
                min_rev,
                rt.config.repo_root,
                rt.rev_ancestry_cache,
            )
        if rev_ok is None:
            return web.json_response(
                {
                    "ok": False,
                    "error": "revision_check_unavailable",
                    "required_rev": min_rev,
                    "retryable": True,
                    "message": "Build ancestry is unavailable. Retry shortly.",
                },
                status=503, headers={"Retry-After": "5"},
            )
        if min_rev and not rev_ok:
            rt.db.touch_tester_seen(
                tester["id"],
                git_rev=git_rev,
                ps5_model=ps5_model,
                sim_fat_slim=sim_fat_slim,
            )
            return web.json_response(
                {
                    "ok": False,
                    "error": "outdated_build",
                    "required_rev": min_rev,
                    "message": f"Build {git_rev or 'unknown'} requires {min_rev} or a Git descendant",
                },
                status=426,
            )

        play_clock = None
        if "play_clock" in body:
            clock = body["play_clock"]
            if (not isinstance(clock, dict) or set(clock) != {"id", "active_ms"} or
                    not isinstance(clock["id"], str) or not re.fullmatch(r"[0-9a-f]{32}", clock["id"]) or
                    type(clock["active_ms"]) is not int or not 0 <= clock["active_ms"] <= MAX_PLAY_MS):
                return web.json_response({"ok": False, "error": "invalid_play_clock"}, status=400)
            play_clock = clock["id"], clock["active_ms"]

        hardware_id = request[HARDWARE_ID_REQ_KEY]
        if not tester.get("bound_hardware_id"):
            ok_bind, _actual = await asyncio.to_thread(
                rt.db.bind_tester_hardware, tester["id"], hardware_id
            )
            if not ok_bind:
                return web.json_response(HARDWARE_MISMATCH_PAYLOAD, status=403)

        effective_state = raw_state if raw_state in {"menu", "playing", "closing"} else "menu"
        rt.db.touch_tester_seen(
            tester["id"],
            git_rev=git_rev,
            ps5_model=ps5_model,
            sim_fat_slim=sim_fat_slim,
            session_state=effective_state,
            game_title=game_title,
            program_id=program_id,
            play_clock=play_clock,
        )
        connected = rt.db.list_connected_testers()
        summary = rt.db.get_summary_stats()
        await rt.broadcast(
            "presence_updated",
            {
                "tester_id": tester["id"],
                "session_state": effective_state,
                "connected_testers": connected,
                "summary": summary,
            },
        )
        return web.json_response(
            {
                "ok": True,
                "tester_name": tester["name"],
                "required_rev": min_rev,
                "message": "Ready",
                "server_time_utc": utc_now_iso(),
            }
        )

    async def handle_post_crashes(request: web.Request) -> web.Response:
        tester = request[TESTER_REQ_KEY]
        parts = request[UPLOAD_PARTS]
        meta_obj = _metadata(parts)
        raw_meta = parts["meta"]
        bundle_bytes = parts.get("bundle")

        kind = str(meta_obj.get("kind") or "mcrash").strip()
        if kind not in VALID_CRASH_KINDS:
            return web.json_response({"ok": False, "error": "invalid_crash_kind"}, status=400)

        crash_id = _incident_id(tester, meta_obj, kind)
        if rt.db.removed("crash", crash_id):
            return web.json_response({"ok": False, "error": "incident_removed"}, status=410)
        bundle_rel = ""
        actual_sha256 = ""
        bundle_len = 0

        if kind == "mcrash":
            if bundle_bytes is None or len(bundle_bytes) == 0:
                return web.json_response({"ok": False, "error": "missing_mcrash_bundle"}, status=400)
            try:
                expected_sha = validate_hex64(str(meta_obj.get("sha256") or ""), "sha256")
            except ValueError:
                return web.json_response({"ok": False, "error": "invalid_sha256"}, status=400)
            actual_sha256 = hashlib.sha256(bundle_bytes).hexdigest()
            if actual_sha256 != expected_sha:
                return web.json_response({"ok": False, "error": "sha256_mismatch"}, status=409)
            bundle_rel = f"crashes/{crash_id}.mcrash"
            if not bundle_bytes.startswith(b"MCRSH001") or len(bundle_bytes) < 176:
                return web.json_response({"ok": False, "error": "invalid_mcrash"}, status=400)
            bundle_len = len(bundle_bytes)
        else:
            prior = meta_obj.get("prior_session")
            if bundle_bytes is not None or (meta_obj.get("incident_id") and (
                    not isinstance(prior, dict) or prior.get("interrupted") not in (0, 1) or not prior.get("started_ns"))):
                return web.json_response({"ok": False, "error": "unconfirmed_interruption"}, status=400)
            actual_sha256 = str(meta_obj.get("sha256") or "")

        previous = rt.db.get_crash(crash_id)
        if previous:
            if previous["tester_id"] != tester["id"] or previous["meta"] != meta_obj:
                return web.json_response({"ok": False, "error": "incident_conflict"}, status=409)
            if bundle_rel:
                data = await asyncio.to_thread((rt.db.data_dir / bundle_rel).read_bytes)
                if hashlib.sha256(data).hexdigest() != actual_sha256:
                    return web.json_response({"ok": False, "error": "attachment_changed"}, status=409)
            return web.json_response({"ok": True, "incident_id": meta_obj.get("incident_id", ""),
                                      "crash_id": crash_id, "cluster_id": previous["cluster_id"],
                                      "cluster_hits": previous["cluster_hits"], "triage_status": previous["triage_status"]})
        await asyncio.to_thread(rt.check_space, bundle_len + len(raw_meta))
        if bundle_rel:
            dst = rt.db.data_dir / bundle_rel
            await asyncio.to_thread(_save_attachment, dst, bundle_bytes)
        try:
            res = rt.db.create_crash(
                crash_id=crash_id,
                tester_id=tester["id"],
                tester_name=tester["name"],
                kind=kind,
                git_rev=str(meta_obj.get("git_rev") or ""),
                ps5_model=str(meta_obj.get("ps5_model") or ""),
                sim_fat_slim=bool(meta_obj.get("sim_fat_slim", False)),
                program_id=str(meta_obj.get("program_id") or ""),
                title=str(meta_obj.get("title") or ""),
                fault_kind=str(meta_obj.get("fault_kind") or ""),
                fault_addr=str(meta_obj.get("fault_addr") or meta_obj.get("host_rip") or meta_obj.get("guest_pc") or "0x0"),
                sha256=actual_sha256,
                bundle_relpath=bundle_rel,
                bundle_bytes=bundle_len,
                log_tail=str(meta_obj.get("log_tail") or ""),
                meta_obj=meta_obj,
                wire_meta=raw_meta,
            )
        except (OSError, sqlite3.Error):
            rt.db.check_storage()
            if bundle_rel and not rt.db.get_crash(crash_id):
                dst.unlink(missing_ok=True)
            raise
        rt.db.touch_tester_seen(tester["id"], git_rev=str(meta_obj.get("git_rev") or ""), ps5_model=str(meta_obj.get("ps5_model") or ""))
        await rt.broadcast(
            "crash_created",
            {
                "id": res["crash_id"],
                "cluster_id": res["cluster_id"],
                "cluster_hits": res["cluster_hits"],
                "kind": kind,
                "triage_status": res["triage_status"],
            },
        )
        return web.json_response({"ok": True, "incident_id": meta_obj.get("incident_id", ""), **res})

    async def handle_limits(_request: web.Request) -> web.Response:
        large = rt.config.large_replays
        return web.json_response({"ok": True,
                                  "max_compressed_bytes": LARGE_PACKED_BYTES if large else MAX_COMPRESSED_UPLOAD_BYTES,
                                  "retry_scope": rt.db.retry_scope,
                                  "max_uncompressed_bytes": LARGE_REPLAY_BYTES if large else MAX_DECOMPRESSED_ZSTD_BYTES,
                                  "chunk_size": 8 << 20, "incident_ids": True, "paused_image": True,
                                  "max_burst_frames": MAX_BURST_SLOTS,
                                  "max_create_bytes": MAX_CREATE_INLINE_BYTES,
                                  "deferred_images": True,
                                  "large_chunk_size": LARGE_CHUNK_BYTES if large else 0,
                                  "large_capture_requires_lengths_and_digest": large})

    async def handle_post_reports(request: web.Request) -> web.Response:
        tester = request[TESTER_REQ_KEY]
        parts = request[UPLOAD_PARTS]
        meta_obj = _metadata(parts)
        raw_meta = parts["meta"]
        screenshot_bytes = parts.get("screenshot")
        paused_bytes = parts.get("paused")
        burst_frames = [(int(key[6:]), data) for key, data in parts.items() if key.startswith("burst_")]

        category = str(meta_obj.get("category") or "graphics").strip()
        if category not in VALID_CATEGORIES:
            return web.json_response({"ok": False, "error": "invalid_category"}, status=400)

        payload_type = str(meta_obj.get("payload_type") or "none").strip()
        if payload_type not in VALID_PAYLOAD_TYPES:
            return web.json_response({"ok": False, "error": "invalid_payload_type"}, status=400)

        packed = meta_obj.get("compressed_size", 0)
        raw = meta_obj.get("uncompressed_size", 0)
        if any(type(n) is not int or n < 0 for n in (packed, raw)):
            return web.json_response({"ok": False, "error": "invalid_size"}, status=400)
        large = packed > MAX_COMPRESSED_UPLOAD_BYTES or raw > MAX_DECOMPRESSED_ZSTD_BYTES
        if large:
            if (not rt.config.large_replays or payload_type == "none" or not packed or not raw
                    or packed > LARGE_PACKED_BYTES or raw > LARGE_REPLAY_BYTES
                    or not meta_obj.get("incident_id")
                    or not re.fullmatch(r"[a-f0-9]{64}", str(meta_obj.get("payload_sha256") or ""))):
                return web.json_response({"ok": False, "error": "capture_too_large"}, status=413)
        report_id = _incident_id(tester, meta_obj, "report")
        if rt.db.removed("report", report_id):
            return web.json_response({"ok": False, "error": "incident_removed"}, status=410)
        rep_dir = rt.db.data_dir / "reports" / report_id
        images = {f"burst_{idx}.png": data for idx, data in sorted(burst_frames)}
        burst_rels = [f"reports/{report_id}/{name}" for name in images]
        screenshot_rel = ""
        if screenshot_bytes is not None:
            images["screenshot.png"] = screenshot_bytes
            screenshot_rel = f"reports/{report_id}/screenshot.png"
        if paused_bytes is not None:
            images["paused.png"] = paused_bytes
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in images.items()}
        raw_deferred = meta_obj.get("deferred_bursts")
        deferred_indices: list[int] = []
        if raw_deferred is not None:
            if not isinstance(raw_deferred, dict) or len(raw_deferred) > MAX_BURST_SLOTS:
                return web.json_response({"ok": False, "error": "invalid_deferred_bursts"}, status=400)
            for bname, bsha in raw_deferred.items():
                m = BURST_NAME_RE.fullmatch(str(bname))
                if not m or bname in images or not isinstance(bsha, str) or not HEX64_RE.fullmatch(bsha):
                    return web.json_response({"ok": False, "error": "invalid_deferred_bursts"}, status=400)
                hashes[str(bname)] = bsha
                deferred_indices.append(int(m[1]))
            deferred_indices.sort()
        diagnostics = meta_obj.get("diagnostics")
        wire = {"bytes": len(raw_meta), "sha256": hashlib.sha256(raw_meta).hexdigest()}
        fingerprint = _report_fingerprint(meta_obj, hashes)
        existing = rt.db.get_report(report_id)
        if existing:
            stored = existing["diagnostics"].get("receipt", {})
            if existing["tester_id"] != tester["id"] or stored.get("fingerprint") != fingerprint:
                return web.json_response({"ok": False, "error": "incident_conflict"}, status=409)
            if not await asyncio.to_thread(_check_images, rt.db, existing, allow_missing_deferred=True):
                return web.json_response({"ok": False, "error": "attachment_changed"}, status=409)
            if stored.get("replay_omitted"):
                return web.json_response({"ok": True, "incident_id": meta_obj["incident_id"],
                                          "report_id": report_id, "status": "partial",
                                          "uploaded": True, "replay_omitted": True})
            if existing["payload_relpath"]:
                path = rt.db.data_dir / existing["payload_relpath"]
                if not path.is_file() or await asyncio.to_thread(_sha256_file, path) != existing["compressed_sha256"]:
                    return web.json_response({"ok": False, "error": "payload_changed"}, status=409)
            if existing["status"] in ("interrupted", "rejected"):
                rt.db.set_receiving_state(report_id, "receiving")
                existing["status"] = "receiving"
            missing_bursts = await asyncio.to_thread(_missing_deferred_bursts, rt.db, existing) if stored.get("deferred_bursts") else []
            resp_obj: dict[str, Any] = {
                "ok": True, "incident_id": meta_obj.get("incident_id", ""),
                "report_id": report_id,
                "chunk_size": LARGE_CHUNK_BYTES if stored.get("large_replay") else 8 << 20,
                "status": existing["status"], "uploaded": bool(existing["completed_at"]),
            }
            if stored.get("deferred_bursts"):
                resp_obj["missing_bursts"] = missing_bursts
            return web.json_response(resp_obj)
        capture = diagnostics.get("capture") if isinstance(diagnostics, dict) else None
        if isinstance(capture, dict) and (capture.get("diagnostics_only") is True or
                                         (not images and not deferred_indices and payload_type == "none")):
            return web.json_response({"ok": False, "error": "capture_required"}, status=400)
        disk_bytes = sum(map(len, images.values()))
        # Reserve both copies during assembly and allow for replay PNGs and heatmaps.
        req_frames = MIN_FLICKER_FRAMES
        if isinstance(capture, dict):
            rf = capture.get("requested_frames")
            if type(rf) is int and MIN_FLICKER_FRAMES <= rf <= MAX_FLICKER_FRAMES:
                req_frames = rf
        mseq_work_slots = 2 * req_frames + 1
        work_bytes = {"none": 0, "mframe": 2, "mseq": mseq_work_slots}[payload_type] * (8 << 20)
        deferred_reserve = len(deferred_indices) * (4 << 20)
        # Assembly and replay use the same mount, but need their workspaces at
        # different times. Recheck before each actual allocation.
        await asyncio.to_thread(
            rt.check_space, disk_bytes + deferred_reserve + packed + max(packed, raw) + len(raw_meta) + work_bytes
        )
        for data in images.values():
            await asyncio.to_thread(_validate_png, data)
        rt.db.check_storage()
        rep_dir.mkdir(mode=0o700)
        try:
            for name, data in images.items():
                await asyncio.to_thread(_save_attachment, rep_dir / name, data)
            _sync_dir(rep_dir.parent)
            if not isinstance(diagnostics, dict):
                diagnostics = {}
            diagnostics["receipt"] = {"fingerprint": fingerprint, "sha256": hashes, "meta": wire,
                                      "incident_id": str(meta_obj.get("incident_id") or ""),
                                      "payload_sha256": str(meta_obj.get("payload_sha256") or ""),
                                      "uncompressed_size": raw, "compressed_size": packed}
            if deferred_indices:
                diagnostics["receipt"]["deferred_bursts"] = deferred_indices
            if large:
                diagnostics["receipt"]["large_replay"] = True

            created = rt.db.create_report(
                report_id=report_id,
                tester_id=tester["id"],
                tester_name=tester["name"],
                category=category,
                title=str(meta_obj.get("title") or ""),
                program_id=str(meta_obj.get("program_id") or ""),
                notes=str(meta_obj.get("notes") or ""),
                git_rev=str(meta_obj.get("git_rev") or ""),
                ps5_model=str(meta_obj.get("ps5_model") or ""),
                sim_fat_slim=bool(meta_obj.get("sim_fat_slim", False)),
                payload_type=payload_type,
                screenshot_relpath=screenshot_rel,
                burst_relpaths=burst_rels,
                diagnostics=diagnostics,
                disk_bytes=disk_bytes,
                has_deferred_bursts=bool(deferred_indices),
            )
        except Exception:
            rt.db.check_storage()
            if not rt.db.get_report(report_id):
                shutil.rmtree(rep_dir, ignore_errors=True)
            raise
        rt.db.touch_tester_seen(tester["id"], git_rev=str(meta_obj.get("git_rev") or ""), ps5_model=str(meta_obj.get("ps5_model") or ""))

        await rt.broadcast(
            "report_created",
            {
                "id": report_id,
                "category": category,
                "payload_type": payload_type,
                "status": created["status"],
                "tester_name": tester["name"],
            },
        )
        resp_created: dict[str, Any] = {
            "ok": True,
            "report_id": report_id,
            "incident_id": meta_obj.get("incident_id", ""),
            "chunk_size": LARGE_CHUNK_BYTES if large else 8 << 20,
            "status": created["status"],
        }
        if deferred_indices:
            resp_created["missing_bursts"] = deferred_indices
        return web.json_response(resp_created)

    async def handle_get_report_resume(request: web.Request) -> web.Response:
        tester = request[TESTER_REQ_KEY]
        try:
            rid = validate_uuid(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "invalid_report_id"}, status=404)
        st = rt.db.get_report_resume_status(rid)
        if st is None:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        if st["tester_id"] != tester["id"]:
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)
        return web.json_response(
            {
                "ok": True,
                "report_id": st["report_id"],
                "status": "verifying" if rid in rt.verifying and not st["uploaded"] else st["status"],
                "uploaded": st["uploaded"],
                "compressed_sha256": st["compressed_sha256"],
                "compressed_size": st["compressed_size"],
                "uncompressed_size": st["uncompressed_size"],
                "received_chunks": st["received_chunks"],
                "received_bytes": st["received_bytes"],
            }
        )

    async def handle_post_chunk(request: web.Request) -> web.Response:
        tester = request[TESTER_REQ_KEY]
        try:
            rid = validate_uuid(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "invalid_report_id"}, status=404)
        idx_s = request.match_info["idx"]
        if not idx_s.isdigit():
            return web.json_response({"ok": False, "error": "invalid_chunk_index"}, status=400)
        idx = int(idx_s)
        if idx < 0 or idx >= LARGE_CHUNK_COUNT:
            return web.json_response({"ok": False, "error": "chunk_index_out_of_range"}, status=400)

        try:
            expected_sha = validate_hex64(request.headers.get("X-Chunk-Sha256", ""), "X-Chunk-Sha256")
        except ValueError:
            return web.json_response({"ok": False, "error": "missing_or_invalid_chunk_sha256"}, status=400)

        st = rt.db.get_report_resume_status(rid)
        if st is None:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        if st["tester_id"] != tester["id"]:
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)
        if rid in rt.verifying or st["status"] != "receiving" or st["payload_type"] == "none":
            return web.json_response({"ok": False, "error": "report_not_receiving"}, status=409)

        existing_sha = rt.db.get_chunk_sha256(rid, idx)
        if existing_sha is not None and existing_sha != expected_sha:
            return web.json_response(
                {"ok": False, "error": "chunk index already exists with different sha256"},
                status=409,
            )

        if (request.content_length or 0) > MAX_CHUNK_BYTES:
            rt.db.set_receiving_state(rid, "rejected")
            raise web.HTTPRequestEntityTooLarge(MAX_CHUNK_BYTES, request.content_length)
        data = await request.read()
        total_bytes = len(data)
        if total_bytes > MAX_CHUNK_BYTES:
            rt.db.set_receiving_state(rid, "rejected")
            raise web.HTTPRequestEntityTooLarge(MAX_CHUNK_BYTES, total_bytes)
        if not total_bytes:
            return web.json_response({"ok": False, "error": "empty_chunk"}, status=400)

        await asyncio.to_thread(rt.check_space, total_bytes)
        chunk_dir = rt.db.data_dir / "tmp_chunks" / rid
        chunk_dir.mkdir(mode=0o700, exist_ok=True)
        tmp_part = chunk_dir / f"chunk_{idx:03d}.{uuid.uuid4().hex}.tmp"
        final_part = chunk_dir / f"chunk_{idx:03d}.part"
        try:
            # Only preflighted captures have a larger immutable ceiling.
            large_bytes = st["large_packed_bytes"]
            if idx >= MAX_CHUNK_INDEX and not large_bytes:
                return web.json_response({"ok": False, "error": "chunk_index_out_of_range"}, status=400)
            existing_chunks = set(st["received_chunks"])
            projected_total = st["received_bytes"] + (0 if idx in existing_chunks else total_bytes)
            if projected_total > (min(large_bytes, LARGE_PACKED_BYTES) if large_bytes else MAX_COMPRESSED_UPLOAD_BYTES):
                rt.db.set_receiving_state(rid, "rejected")
                return web.json_response({"ok": False, "error": "total_upload_exceeds_limit"}, status=413)

            actual_sha = hashlib.sha256(data).hexdigest()
            if actual_sha != expected_sha:
                return web.json_response(
                    {"ok": False, "error": "chunk_sha256_mismatch", "expected": expected_sha, "actual": actual_sha},
                    status=409,
                )

            await asyncio.to_thread(_save_attachment, tmp_part, data)
            rel_part = f"tmp_chunks/{rid}/chunk_{idx:03d}.part"
            try:
                rec = rt.db.record_chunk(
                    report_id=rid,
                    chunk_idx=idx,
                    sha256=actual_sha,
                    byte_size=total_bytes,
                    relpath=rel_part,
                    stage_tmp_path=tmp_part,
                    final_part_path=final_part,
                )
            except ValueError as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=409)

            _sync_dir(chunk_dir)
            return web.json_response(
                {
                    "ok": True,
                    "idx": idx,
                    "received_bytes": rec["received_bytes"],
                    "sha256": actual_sha,
                }
            )
        finally:
            tmp_part.unlink(missing_ok=True)

    async def handle_post_burst(request: web.Request) -> web.Response:
        tester = request[TESTER_REQ_KEY]
        try:
            rid = validate_uuid(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "invalid_report_id"}, status=404)
        idx_s = request.match_info["idx"]
        if not idx_s.isdigit():
            return web.json_response({"ok": False, "error": "invalid_burst_index"}, status=400)
        idx = int(idx_s)
        if idx < 0 or idx >= MAX_BURST_SLOTS:
            return web.json_response({"ok": False, "error": "burst_index_out_of_range"}, status=400)
        try:
            hdr_sha = validate_hex64(request.headers.get("X-Burst-Sha256", ""), "X-Burst-Sha256")
        except ValueError:
            return web.json_response({"ok": False, "error": "missing_or_invalid_burst_sha256"}, status=400)

        rep = rt.db.get_report(rid)
        if rep is None:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        if rep["tester_id"] != tester["id"]:
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)
        if rid in rt.verifying or rep["status"] != "receiving":
            return web.json_response({"ok": False, "error": "report_not_receiving"}, status=409)

        receipt = rep["diagnostics"].get("receipt") or {}
        deferred = receipt.get("deferred_bursts") or []
        name = f"burst_{idx}.png"
        expected_sha = (receipt.get("sha256") or {}).get(name)
        if idx not in deferred or not expected_sha:
            return web.json_response({"ok": False, "error": "unexpected_burst_index"}, status=400)
        if hdr_sha != expected_sha:
            return web.json_response({"ok": False, "error": "burst_sha256_mismatch"}, status=409)

        if (request.content_length or 0) > MAX_PART_BYTES:
            raise web.HTTPRequestEntityTooLarge(MAX_PART_BYTES, request.content_length)
        data = await request.read()
        if not data or len(data) > MAX_PART_BYTES:
            return web.json_response({"ok": False, "error": "invalid_burst_size"}, status=400)
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != expected_sha:
            return web.json_response({"ok": False, "error": "burst_sha256_mismatch"}, status=409)

        rep_dir = rt.db.data_dir / "reports" / rid
        dest = rep_dir / name
        rel = f"reports/{rid}/{name}"
        if dest.is_file():
            if await asyncio.to_thread(_sha256_file, dest) != expected_sha:
                return web.json_response({"ok": False, "error": "attachment_changed"}, status=409)
            rt.db.add_burst_relpath(rid, rel, 0)
            return web.json_response({"ok": True, "idx": idx, "sha256": actual_sha})

        await asyncio.to_thread(rt.check_space, len(data))
        await asyncio.to_thread(_validate_png, data)
        rt.db.check_storage()
        await asyncio.to_thread(_save_attachment, dest, data)
        rt.db.add_burst_relpath(rid, rel, len(data))
        return web.json_response({"ok": True, "idx": idx, "sha256": actual_sha})

    async def handle_pause(request: web.Request) -> web.Response:
        try:
            rid = validate_uuid(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        st = rt.db.get_report_resume_status(rid)
        if not st or st["tester_id"] != request[TESTER_REQ_KEY]["id"]:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        if rid not in rt.verifying and st["status"] == "receiving":
            rt.db.set_receiving_state(rid, "interrupted")
            await rt.broadcast("report_updated", {"id": rid, "status": "interrupted"})
        return web.json_response({"ok": True})

    async def handle_complete_report(request: web.Request) -> web.Response:
        tester = request[TESTER_REQ_KEY]
        try:
            rid = validate_uuid(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "invalid_report_id"}, status=404)

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)

        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        rep = rt.db.get_report(rid)
        if rep is None:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        if rep["tester_id"] != tester["id"]:
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)

        payload_type = str(body.get("payload_type") or rep["payload_type"] or "none").strip()
        if payload_type not in VALID_PAYLOAD_TYPES or payload_type != rep["payload_type"]:
            return web.json_response({"ok": False, "error": "invalid_payload_type"}, status=400)

        if not await asyncio.to_thread(_check_images, rt.db, rep):
            return web.json_response({"ok": False, "error": "attachment_changed"}, status=409)

        if payload_type == "none":
            if not rep["completed_at"]:
                done = rt.db.complete_no_payload_report(rid)
                await rt.broadcast("report_completed", {"id": rid, "status": done["status"], "triage_status": "none"})
                return web.json_response({"ok": True, "report_id": rid, "status": done["status"],
                                          "evidence": done["evidence"]})
            # The original multipart request already committed this report.
            return web.json_response({"ok": True, "report_id": rid, "status": rep["status"],
                                      "evidence": rep["evidence"]})

        try:
            expected_sha = validate_hex64(str(body.get("compressed_sha256") or ""), "compressed_sha256")
        except ValueError:
            return web.json_response({"ok": False, "error": "invalid_compressed_sha256"}, status=400)

        total_chunks = body.get("total_chunks", 0)
        compressed_size = body.get("compressed_size", 0)
        uncompressed_size = body.get("uncompressed_size", 0)
        if any(type(n) is not int or n < 0 for n in (total_chunks, compressed_size, uncompressed_size)):
            return web.json_response({"ok": False, "error": "invalid_size"}, status=400)
        if rep["completed_at"]:
            if (rep["compressed_sha256"] != expected_sha or rep["compressed_size"] != compressed_size
                    or rep["total_chunks"] != total_chunks or rep["uncompressed_size"] != uncompressed_size
                    or not (rt.db.data_dir / rep["payload_relpath"]).is_file()
                    or await asyncio.to_thread(_sha256_file, rt.db.data_dir / rep["payload_relpath"]) != expected_sha):
                return web.json_response({"ok": False, "error": "completion_conflict"}, status=409)
            return web.json_response({"ok": True, "report_id": rid, "status": rep["status"], "uploaded": True})
        if rep["status"] != "receiving":
            return web.json_response({"ok": False, "error": "report_not_receiving"}, status=409)
        receipt = rep["diagnostics"].get("receipt") or {}
        large = receipt.get("large_replay") is True
        pending = rt.verifying.get(rid)
        if pending:
            if (expected_sha != pending[0] or total_chunks != len(rep["chunks"])
                    or compressed_size != receipt.get("compressed_size")
                    or uncompressed_size != receipt.get("uncompressed_size")):
                return web.json_response({"ok": False, "error": "completion_conflict"}, status=409)
            return web.json_response({"ok": True, "report_id": rid, "status": "verifying"}, status=202)
        if total_chunks <= 0 or total_chunks > (LARGE_CHUNK_COUNT if large else MAX_CHUNK_INDEX):
            return web.json_response({"ok": False, "error": "invalid_total_chunks"}, status=400)
        if compressed_size <= 0 or compressed_size > (LARGE_PACKED_BYTES if large else MAX_COMPRESSED_UPLOAD_BYTES):
            rt.db.set_receiving_state(rid, "rejected")
            return web.json_response({"ok": False, "error": "compressed_size_out_of_bounds"}, status=413)
        if uncompressed_size > (LARGE_REPLAY_BYTES if large else MAX_DECOMPRESSED_ZSTD_BYTES):
            rt.db.set_receiving_state(rid, "rejected")
            return web.json_response({"ok": False, "error": "uncompressed_size_exceeds_limit"}, status=413)

        chunks_map = {int(c["chunk_idx"]): rt.db.data_dir / c["relpath"] for c in rep.get("chunks", [])}
        if len(chunks_map) > total_chunks:
            return web.json_response({"ok": False, "error": "unexpected_chunks"}, status=409)
        chunk_paths: list[Path] = []
        for i in range(total_chunks):
            p = chunks_map.get(i)
            if p is None or not p.is_file():
                return web.json_response({"ok": False, "error": f"missing_chunk_{i}"}, status=400)
            chunk_paths.append(p)

        ext = "mseq" if payload_type == "mseq" else "mframe"
        payload_rel = f"reports/{rid}/payload.{ext}.zst"
        dest_path = rt.db.data_dir / payload_rel
        if (receipt.get("uncompressed_size") and receipt["uncompressed_size"] != uncompressed_size) or (
                receipt.get("compressed_size") and receipt["compressed_size"] != compressed_size):
            rt.db.set_receiving_state(rid, "rejected")
            return web.json_response({"ok": False, "error": "size_changed"}, status=409)

        await asyncio.to_thread(rt.check_space, compressed_size)

        async def verify() -> web.Response:
            try:
                actual_comp_bytes, actual_decomp_bytes = await asyncio.to_thread(
                    _assemble_and_verify_sync,
                    chunk_paths=chunk_paths,
                    dest_path=dest_path,
                    expected_sha256=expected_sha,
                    expected_compressed_size=compressed_size,
                    payload_type=payload_type,
                    expected_raw_size=uncompressed_size,
                    expected_raw_sha=receipt.get("payload_sha256", ""),
                    large_replay=large,
                )
                done = rt.db.complete_report(
                    report_id=rid,
                    payload_type=payload_type,
                    payload_relpath=payload_rel,
                    compressed_sha256=expected_sha,
                    compressed_size=actual_comp_bytes,
                    uncompressed_size=actual_decomp_bytes or uncompressed_size,
                    total_chunks=total_chunks,
                    disk_bytes_delta=actual_comp_bytes,
                )
            except (web.HTTPException, OSError, sqlite3.Error):
                rt.db.check_storage()
                current = rt.db.get_report(rid)
                if current and not current["completed_at"]:
                    dest_path.unlink(missing_ok=True)
                    rt.db.set_receiving_state(rid, "rejected")
                raise
            await asyncio.to_thread(shutil.rmtree, rt.db.data_dir / "tmp_chunks" / rid, ignore_errors=True)

            await rt.broadcast(
                "report_completed",
                {"id": rid, "status": done["status"], "triage_status": done["triage_status"]},
            )
            return web.json_response({"ok": True, "report_id": rid, "status": done["status"]})

        if not large or body.get("async_verify") is not True:
            return await verify()

        async def background_verify() -> None:
            try:
                async with rt.verification_slot:
                    await verify()
            except Exception as exc:
                # Never send an upload receipt on a storage/integrity error.
                print(f"verification failed ref={rid} ({type(exc).__name__})", flush=True)
            finally:
                rt.reserved_bytes -= compressed_size
                rt.verifying.pop(rid, None)

        rt.reserved_bytes += compressed_size
        rt.verifying[rid] = (expected_sha, asyncio.create_task(background_verify()))
        return web.json_response({"ok": True, "report_id": rid, "status": "verifying"}, status=202)

    async def drain_verifications(_app: web.Application) -> None:
        await asyncio.gather(*(task for _, task in rt.verifying.values()), return_exceptions=True)

    app = web.Application(middlewares=[ingest_auth_middleware], client_max_size=CLIENT_MAX_SIZE)
    app.on_cleanup.append(drain_verifications)
    app.router.add_post("/v1/handshake", handle_handshake)
    app.router.add_post("/v1/crashes", handle_post_crashes)
    app.router.add_post("/v1/reports", handle_post_reports)
    app.router.add_get("/v1/reports/limits", handle_limits)
    app.router.add_get("/v1/reports/{id}", handle_get_report_resume)
    app.router.add_post("/v1/reports/{id}/pause", handle_pause)
    app.router.add_post("/v1/reports/{id}/burst/{idx}", handle_post_burst)
    app.router.add_post("/v1/reports/{id}/chunk/{idx}", handle_post_chunk)
    app.router.add_post("/v1/reports/{id}/complete", handle_complete_report)
    return app


# ======================================================================
# Admin App (WebUI + /admin/* ONLY)
# ======================================================================
def create_admin_app(rt: HubRuntime) -> web.Application:
    PUBLIC_STATIC = {"/", "/styles.css", "/app.js", "/admin/api/auth", "/admin/api/logout", "/admin/api/auth/status"}

    @web.middleware
    async def admin_auth_middleware(request: web.Request, handler: Any) -> web.StreamResponse:
        if request.path.startswith("/v1/"):
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        if request.path in PUBLIC_STATIC:
            return await handler(request)
        if not rt.is_admin_authenticated(request):
            return web.json_response({"ok": False, "error": "unauthorized"}, status=401)
        try:
            return await handler(request)
        except sqlite3.IntegrityError as exc:
            if str(exc) != "promotion pending":
                raise
            return web.json_response({"ok": False, "error": "promotion_pending"}, status=409)

    async def handle_index(_request: web.Request) -> web.Response:
        return web.FileResponse(WEB_DIR / "index.html")

    async def handle_css(_request: web.Request) -> web.Response:
        return web.FileResponse(WEB_DIR / "styles.css")

    async def handle_js(_request: web.Request) -> web.Response:
        return web.FileResponse(WEB_DIR / "app.js")

    async def handle_auth_status(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "auth_required": bool(rt.config.admin_token),
                "authenticated": rt.is_admin_authenticated(request),
            }
        )

    async def handle_auth_login(request: web.Request) -> web.Response:
        if not rt.config.admin_token:
            return web.json_response({"ok": True, "auth_required": False, "authenticated": True})
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        token = str(body.get("token") or "")
        if not hmac.compare_digest(token, rt.config.admin_token):
            return web.json_response({"ok": False, "error": "invalid_token"}, status=401)
        resp = web.json_response({"ok": True, "authenticated": True})
        resp.set_cookie(
            SESSION_COOKIE_NAME,
            rt.make_session_cookie_value(),
            max_age=SESSION_TTL_SECONDS,
            httponly=True,
            samesite="Strict",
            path="/",
        )
        return resp

    async def handle_auth_logout(_request: web.Request) -> web.Response:
        resp = web.json_response({"ok": True})
        resp.del_cookie(SESSION_COOKIE_NAME, path="/")
        return resp

    async def handle_ws(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0)
        await ws.prepare(request)
        rt.ws_clients.add(ws)
        try:
            hello_data = {**rt.db.get_summary_stats(), "connected_testers": rt.db.list_connected_testers()}
            await ws.send_str(json.dumps({"type": "hello", "ts": utc_now_iso(), "data": hello_data}))
            async for msg in ws:
                if msg.type == web.WSMsgType.TEXT and msg.data == "ping":
                    await ws.send_str(json.dumps({"type": "pong", "ts": utc_now_iso()}))
        finally:
            rt.ws_clients.discard(ws)
        return ws

    async def handle_media(request: web.Request) -> web.StreamResponse:
        rt.db.check_storage()
        kind = request.match_info["kind"]
        if kind not in ("reports", "triage"):
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        try:
            item_uuid = validate_uuid(request.match_info["uuid"])
            fname = validate_safe_filename(request.match_info["filename"])
        except ValueError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        target = rt.db.data_dir / kind / item_uuid / fname
        if rt.db.removed("report", item_uuid) or target.resolve() != target or not target.is_file():
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        return web.FileResponse(target, headers={"Cache-Control": "no-store"})

    async def handle_processed_media(request: web.Request) -> web.StreamResponse:
        rt.db.check_storage()
        raw_lower = (request.raw_path or "").lower()
        if ".." in raw_lower or "%2e" in raw_lower or "%2f" in raw_lower or "%5c" in raw_lower or "\\" in raw_lower or "\x00" in raw_lower:
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)
        try:
            tid = validate_ticket_id(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)
        rel = request.match_info.get("relpath", "")
        if not rel or rel.startswith("/") or "\\" in rel or ".." in rel:
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)
        parts = rel.split("/")
        try:
            clean_parts = [validate_safe_filename(p) for p in parts]
        except ValueError:
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)

        verified_root = (rt.db.data_dir / "verified").resolve()
        ticket_dir = rt.db.data_dir / "verified" / tid
        if ticket_dir.is_symlink():
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)
        try:
            base_dir = ticket_dir.resolve()
        except OSError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        if not base_dir.is_relative_to(verified_root) or base_dir == verified_root:
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)

        candidate = base_dir.joinpath(*clean_parts)
        try:
            if candidate.is_symlink():
                return web.json_response({"ok": False, "error": "forbidden"}, status=403)
            resolved = candidate.resolve()
        except OSError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        if not resolved.is_relative_to(base_dir) or resolved != candidate:
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)
        if resolved.suffix.lower() not in (".png", ".json"):
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)
        if not resolved.is_file():
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        return web.FileResponse(resolved, headers={"Cache-Control": "no-store"})

    async def handle_summary(_request: web.Request) -> web.Response:
        stats = rt.db.get_summary_stats()
        stats["used_bytes"] = await asyncio.to_thread(rt.db._compute_data_bytes)
        stats["max_bytes"] = rt.config.max_bytes
        return web.json_response({"ok": True, "summary": stats, "connected_testers": rt.db.list_connected_testers()})

    async def handle_statistics(_request: web.Request) -> web.Response:
        if not rt.config.admin_token:
            return web.json_response({"ok": False, "error": "admin_auth_required"}, status=403)
        rows = await asyncio.to_thread(rt.db.list_statistics)
        return web.json_response({"ok": True, "testers": rows}, headers={"Cache-Control": "no-store"})

    async def handle_feed(request: web.Request) -> web.Response:
        q = request.query
        limit = int(q.get("limit", "100"))
        category = q.get("category", "")
        vet_status = q.get("vet_status", "")
        ps5_model = q.get("ps5_model", "")
        search = q.get("search", "")
        reports = [] if category == "crash" else await asyncio.to_thread(
            rt.db.list_reports,
            limit=limit,
            category=category,
            vet_status=vet_status,
            ps5_model=ps5_model,
            search=search,
        )
        crashes = [] if (category and category != "crash") else rt.db.list_crashes(
            limit=limit,
            vet_status=vet_status,
            search=search,
        )
        clusters = rt.db.list_clusters(limit=limit)
        summary = rt.db.get_summary_stats()
        connected = rt.db.list_connected_testers()
        return web.json_response(
            {
                "ok": True,
                "summary": summary,
                "connected_testers": connected,
                "reports": reports,
                "crashes": crashes,
                "clusters": clusters,
            }
        )

    async def handle_list_reports(request: web.Request) -> web.Response:
        q = request.query
        reports = await asyncio.to_thread(
            rt.db.list_reports,
            limit=int(q.get("limit", "100")),
            category=q.get("category", ""),
            vet_status=q.get("vet_status", ""),
            ps5_model=q.get("ps5_model", ""),
            search=q.get("search", ""),
        )
        return web.json_response({"ok": True, "reports": reports})

    async def handle_get_report(request: web.Request) -> web.Response:
        try:
            rid = validate_uuid(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        rep = rt.db.get_report(rid)
        if rep is None:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        if rt.config.admin_token:
            rep.update(rt.db.storage_paths("report", rid))
        return web.json_response({"ok": True, "report": rep}, headers={"Cache-Control": "no-store"})

    async def handle_list_crashes(request: web.Request) -> web.Response:
        q = request.query
        crashes = rt.db.list_crashes(
            limit=int(q.get("limit", "100")),
            vet_status=q.get("vet_status", ""),
            git_rev=q.get("git_rev", ""),
            search=q.get("search", ""),
        )
        return web.json_response({"ok": True, "crashes": crashes})

    async def handle_get_crash(request: web.Request) -> web.Response:
        try:
            cid = validate_uuid(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        cr = rt.db.get_crash(cid)
        if cr is None:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        if rt.config.admin_token:
            cr.update(rt.db.storage_paths("crash", cid, cr["kind"] == "unclean_exit"))
        return web.json_response({"ok": True, "crash": cr}, headers={"Cache-Control": "no-store"})

    async def handle_removal(request: web.Request) -> web.Response:
        if not rt.config.admin_token:
            return web.json_response({"ok": False, "error": "admin_auth_required"}, status=403)
        kind = "report" if request.path.startswith("/admin/api/reports/") else "crash"
        iid = request.match_info["id"]
        try:
            if validate_uuid(iid) != iid:
                raise ValueError
        except ValueError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        remove = request.method == "DELETE"
        if remove:
            try:
                body = await request.json()
                if (not isinstance(body, dict) or body.get("confirm_id") != iid or
                        not isinstance(body.get("revision"), str) or
                        not re.fullmatch(r"[a-f0-9]{64}", body["revision"])):
                    raise ValueError
            except (ValueError, web.HTTPBadRequest):
                return web.json_response({"ok": False, "error": "invalid_confirmation"}, status=400)
        try:
            async with rt.writes:
                if iid in rt.verifying:
                    return web.json_response({"ok": False, "error": "Verifying replay. Try again shortly."}, status=409)
                if remove:
                    result = await asyncio.to_thread(rt.db.remove_item, kind, iid, body["revision"])
                else:
                    result = await asyncio.to_thread(rt.db.removal_preview, kind, iid)
        except (OSError, sqlite3.Error):
            return web.json_response({"ok": False, "error": "storage_unavailable"}, status=507)
        if not result:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        headers = {"Cache-Control": "no-store"}
        if not remove:
            return web.json_response({"ok": True, "preview": result}, headers=headers)
        if not result["deleted"]:
            return web.json_response({"ok": False, "error": "Item changed or busy. Review the preview again.",
                                      **result}, status=409, headers=headers)
        await rt.broadcast(kind + "_deleted", {"id": iid})
        return web.json_response({"ok": True, **result}, headers=headers)

    async def handle_list_clusters(request: web.Request) -> web.Response:
        limit = int(request.query.get("limit", "100"))
        return web.json_response({"ok": True, "clusters": rt.db.list_clusters(limit=limit)})

    async def handle_vet_item(request: web.Request) -> web.Response:
        kind = request.match_info["kind"]
        item_id = request.match_info["id"]
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        action = str(body.get("action") or "").strip()
        hint = str(body.get("hint") or "")
        target_id = str(body.get("target_id") or "")
        try:
            # Keep uploads moving while staging a potentially large replay.
            async with (rt.bank_writes if action == "golden" else rt.writes):
                if item_id in rt.verifying or target_id in rt.verifying:
                    return web.json_response({"ok": False, "error": "Verifying replay. Try again shortly."}, status=409)
                res = await asyncio.to_thread(
                    rt.db.vet_item,
                    kind=kind,
                    item_id=item_id,
                    action=action,
                    hint=hint,
                    target_id=target_id,
                    qa_dir=rt.config.qa_dir,
                )
        except KeyError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        except ConflictError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=409)
        except OSError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=507)
        except sqlite3.Error:
            return web.json_response({"ok": False, "error": "vet_unavailable", "retryable": True}, status=503)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

        await rt.broadcast("item_vetted", res)
        if action == "vet":
            await rt.broadcast("ai_queue_updated", {"ticket_id": res.get("ai_ticket_id")})
        return web.json_response(res)

    async def handle_list_ai_queue(request: web.Request) -> web.Response:
        status = request.query.get("status", "")
        items = rt.db.list_ai_queue(status=status)
        bundles = [build_ticket_bundle(t, db=rt.db) for t in items]
        return web.json_response({"ok": True, "tickets": bundles})

    async def handle_export_ai_ticket(request: web.Request) -> web.Response:
        tid = request.match_info["id"]
        t = rt.db.get_ai_ticket(tid)
        if t is None:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        bundle = build_ticket_bundle(t, db=rt.db)
        return web.json_response({"ok": True, "bundle": bundle, "markdown": format_ticket_markdown(bundle)})

    async def handle_update_ai_ticket(request: web.Request) -> web.Response:
        tid = request.match_info["id"]
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        status = str(body.get("status") or "").strip()
        fixed_rev = str(body.get("fixed_in_rev") or "").strip()
        try:
            updated = rt.db.update_ai_ticket_status(tid, status, fixed_in_rev=fixed_rev)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        if updated is None:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        summary = rt.db.get_summary_stats()
        await rt.broadcast("ai_queue_updated", {"ticket_id": tid, "status": status, "summary": summary})
        if status == "fixed":
            await rt.broadcast("processed_updated", {"ticket_id": tid, "action": "marked_fixed", "summary": summary})
        return web.json_response({"ok": True, "ticket": build_ticket_bundle(updated, db=rt.db)})

    async def handle_list_processed(request: web.Request) -> web.Response:
        filter_mode = (request.query.get("filter") or "unbanked").strip().lower()
        if filter_mode not in VALID_PROCESSED_FILTERS:
            return web.json_response({"ok": False, "error": "invalid_filter"}, status=400)
        tickets = await asyncio.to_thread(rt.db.list_processed_tickets, filter_mode)
        summary = rt.db.get_summary_stats()
        return web.json_response(
            {"ok": True, "filter": filter_mode, "tickets": tickets, "summary": summary},
            headers={"Cache-Control": "no-store"},
        )

    async def handle_get_processed(request: web.Request) -> web.Response:
        try:
            tid = validate_ticket_id(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        detail = await asyncio.to_thread(rt.db.get_processed_ticket, tid)
        if detail is None:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        return web.json_response({"ok": True, "ticket": detail}, headers={"Cache-Control": "no-store"})

    async def _execute_reverify_job(tid: str) -> None:
        try:
            async with rt.reverify_lock:
                await asyncio.to_thread(rt.db.mark_ticket_reverify_running, tid)
                await rt.broadcast(
                    "processed_updated",
                    {
                        "ticket_id": tid,
                        "verified_status": "running",
                        "summary": rt.db.get_summary_stats(),
                    },
                )
                try:
                    res = await asyncio.to_thread(
                        run_processed_reverify,
                        rt.db,
                        tid,
                        replay_bin=rt.config.replay_bin,
                        no_validation=rt.config.reverify_no_validation,
                        min_mem_mib=rt.config.reverify_min_mem_mib,
                        lock_path=rt.config.reverify_lock_path,
                        repo_root=rt.config.repo_root,
                    )
                except asyncio.CancelledError:
                    await asyncio.to_thread(
                        rt.db.finish_ticket_reverify,
                        tid,
                        verified_status="failed",
                        verified_error="Verification canceled",
                    )
                    raise
                except Exception as exc:
                    err = f"re-replay failed: {exc}"
                    await asyncio.to_thread(
                        rt.db.finish_ticket_reverify,
                        tid,
                        verified_status="failed",
                        verified_error=err,
                    )
                    res = {"ticket_id": tid, "verified_status": "failed", "verified_error": err}
                await rt.broadcast(
                    "processed_updated",
                    {
                        "ticket_id": tid,
                        "verified_status": res.get("verified_status", "failed"),
                        "verified_rev": res.get("verified_rev", ""),
                        "summary": rt.db.get_summary_stats(),
                    },
                )
        finally:
            rt.reverify_tasks.pop(tid, None)

    async def handle_reverify_processed(request: web.Request) -> web.Response:
        try:
            tid = validate_ticket_id(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        try:
            async with rt.writes:
                if tid in rt.reverify_tasks:
                    return web.json_response({"ok": False, "error": "verification_already_running"}, status=409)
                await asyncio.to_thread(rt.db.start_ticket_reverify, tid)
                await rt.broadcast(
                    "processed_updated",
                    {"ticket_id": tid, "verified_status": "queued", "summary": rt.db.get_summary_stats()},
                )
                rt.reverify_tasks[tid] = asyncio.create_task(_execute_reverify_job(tid))
        except KeyError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        except ConflictError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=409)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

        return web.json_response({"ok": True, "ticket_id": tid, "verified_status": "queued"}, status=202)

    async def handle_promote_processed(request: web.Request) -> web.Response:
        try:
            tid = validate_ticket_id(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        golden_id = str(body.get("golden_id") or "").strip()
        tags = body.get("tags")
        confirm_visual = body.get("confirm_visual") is True
        try:
            # Don't hold the upload queue while staging a multi-GiB replay.
            # The DB checks for concurrent edits again before publication.
            async with rt.bank_writes:
                if tid in rt.reverify_tasks:
                    return web.json_response({"ok": False, "error": "verification_in_progress"}, status=409)
                res = await asyncio.to_thread(
                    rt.db.promote_processed_to_golden,
                    tid,
                    qa_dir=rt.config.qa_dir,
                    golden_id=golden_id,
                    tags=tags,
                    confirm_visual=confirm_visual,
                )
        except KeyError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        except ConflictError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=409)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except OSError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=507)
        except sqlite3.Error:
            return web.json_response({"ok": False, "error": "promotion_unavailable", "retryable": True}, status=503)

        summary = rt.db.get_summary_stats()
        await rt.broadcast(
            "processed_updated",
            {"ticket_id": tid, "action": "promoted", "golden_id": res["golden_id"], "summary": summary},
        )
        return web.json_response({**res, "summary": summary})

    async def handle_archive_processed(request: web.Request) -> web.Response:
        try:
            tid = validate_ticket_id(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        note = ""
        if request.can_read_body:
            raw = await request.read()
            if raw.strip():
                try:
                    body = json.loads(raw)
                except Exception:
                    return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
                if not isinstance(body, dict):
                    return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
                note = str(body.get("note") or "")
        try:
            async with rt.writes:
                if tid in rt.reverify_tasks:
                    return web.json_response({"ok": False, "error": "verification_in_progress"}, status=409)
                detail = await asyncio.to_thread(rt.db.archive_processed_ticket, tid, note=note)
        except KeyError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        except ConflictError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=409)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

        summary = rt.db.get_summary_stats()
        await rt.broadcast(
            "processed_updated",
            {"ticket_id": tid, "action": "archived", "summary": summary},
        )
        return web.json_response({"ok": True, "ticket": detail, "summary": summary})

    async def drain_reverify_tasks(_app: web.Application) -> None:
        tasks = list(rt.reverify_tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def handle_list_testers(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "testers": rt.db.list_testers(),
                "statistics_available": bool(rt.config.admin_token),
                "connected_testers": rt.db.list_connected_testers(),
            }
        )

    async def handle_mint_tester(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        name = str(body.get("name") or "").strip()
        raw_key = str(body.get("tester_key") or "").strip() or None
        try:
            minted = rt.db.mint_tester(name, raw_key=raw_key)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        ini_res = rt.db.get_tester_ini(
            minted["id"],
            server_url=rt.config.public_ingest_url,
            fallback_ip=rt.config.fallback_ip,
        )
        return web.json_response({"ok": True, "tester": minted, "ini": ini_res[1] if ini_res else ""})

    async def handle_revoke_tester(request: web.Request) -> web.Response:
        try:
            tid = validate_uuid(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        if not rt.db.revoke_tester(tid):
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        await rt.broadcast(
            "presence_updated",
            {
                "tester_id": tid,
                "session_state": "offline",
                "connected_testers": rt.db.list_connected_testers(),
                "summary": rt.db.get_summary_stats(),
            },
        )
        return web.json_response({"ok": True, "id": tid, "revoked": True})

    async def handle_download_tester_ini(request: web.Request) -> web.Response:
        try:
            tid = validate_uuid(request.match_info["id"])
        except ValueError:
            return web.json_response({"ok": False, "error": "not_found"}, status=404)
        res = rt.db.get_tester_ini(
            tid,
            server_url=rt.config.public_ingest_url,
            fallback_ip=rt.config.fallback_ip,
        )
        if res is None:
            return web.json_response({"ok": False, "error": "not_found_or_revoked"}, status=404)
        _tname, ini_text = res
        return web.Response(
            text=ini_text,
            content_type="text/plain",
            headers={"Content-Disposition": 'attachment; filename="tester.ini"'},
        )

    async def handle_get_settings(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "min_git_rev": rt.db.get_min_git_rev(),
                "public_ingest_url": rt.config.public_ingest_url,
                "max_gb": rt.config.max_gb,
                "rate_limit_rpm": rt.config.rate_limit_rpm,
            }
        )

    async def handle_post_settings(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        try:
            new_rev = rt.db.set_min_git_rev(str(body.get("min_git_rev") or ""))
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        await rt.broadcast("settings_updated", {"min_git_rev": new_rev})
        return web.json_response({"ok": True, "min_git_rev": new_rev})

    app = web.Application(middlewares=[admin_auth_middleware], client_max_size=CLIENT_MAX_SIZE)
    app.on_cleanup.append(drain_reverify_tasks)
    app.router.add_get("/", handle_index)
    app.router.add_get("/styles.css", handle_css)
    app.router.add_get("/app.js", handle_js)
    app.router.add_get("/admin/ws", handle_ws)
    app.router.add_get("/admin/media/processed/{id}/{relpath:.*}", handle_processed_media)
    app.router.add_get("/admin/media/{kind}/{uuid}/{filename}", handle_media)
    app.router.add_get("/admin/api/auth/status", handle_auth_status)
    app.router.add_post("/admin/api/auth", handle_auth_login)
    app.router.add_post("/admin/api/logout", handle_auth_logout)
    app.router.add_get("/admin/api/summary", handle_summary)
    app.router.add_get("/admin/api/statistics", handle_statistics)
    app.router.add_get("/admin/api/feed", handle_feed)
    app.router.add_get("/admin/api/reports", handle_list_reports)
    app.router.add_get("/admin/api/reports/{id}", handle_get_report)
    app.router.add_get("/admin/api/crashes", handle_list_crashes)
    app.router.add_get("/admin/api/crashes/{id}", handle_get_crash)
    for family in ("reports", "crashes"):
        path = "/admin/api/" + family + "/{id}"
        app.router.add_get(path + "/delete-preview", handle_removal)
        app.router.add_delete(path, handle_removal)
    app.router.add_get("/admin/api/clusters", handle_list_clusters)
    app.router.add_post("/admin/api/items/{kind}/{id}/vet", handle_vet_item)
    app.router.add_get("/admin/api/ai-queue", handle_list_ai_queue)
    app.router.add_get("/admin/api/ai-queue/{id}/export", handle_export_ai_ticket)
    app.router.add_post("/admin/api/ai-queue/{id}/status", handle_update_ai_ticket)
    app.router.add_get("/admin/api/processed", handle_list_processed)
    app.router.add_get("/admin/api/processed/{id}", handle_get_processed)
    app.router.add_post("/admin/api/processed/{id}/reverify", handle_reverify_processed)
    app.router.add_post("/admin/api/processed/{id}/promote-golden", handle_promote_processed)
    app.router.add_post("/admin/api/processed/{id}/archive", handle_archive_processed)
    app.router.add_get("/admin/api/testers", handle_list_testers)
    app.router.add_post("/admin/api/testers", handle_mint_tester)
    app.router.add_post("/admin/api/testers/{id}/revoke", handle_revoke_tester)
    app.router.add_get("/admin/api/testers/{id}/ini", handle_download_tester_ini)
    app.router.add_get("/admin/api/settings", handle_get_settings)
    app.router.add_post("/admin/api/settings", handle_post_settings)
    return app


async def _triage_watcher_loop(rt: HubRuntime, stop_evt: asyncio.Event) -> None:
    last_presence_check = 0.0
    last_expiry = 0.0
    last_items: set[tuple[str, str]] = set()
    last_online_sig: tuple[tuple[str, str, str], ...] = ()
    while not stop_evt.is_set():
        try:
            updates = rt.db.get_triaged_since(rt.last_triaged_cursor)
            # Times are stored with second precision. Revisit ties on the next poll.
            for u in sorted(updates, key=lambda row: row["triaged_at"]):
                if u["triaged_at"] > rt.last_triaged_cursor:
                    rt.last_triaged_cursor = u["triaged_at"]
                    last_items.clear()
                item = u["kind"], u["id"]
                if item in last_items:
                    continue
                last_items.add(item)
                await rt.broadcast("triage_updated", u)
            now_mono = time.monotonic()
            if now_mono - last_expiry >= 60:
                async with rt.writes:
                    await asyncio.to_thread(rt.db.expire_receiving, keep=tuple(rt.verifying))
                    await asyncio.to_thread(rt.db.recover_removals)
                last_expiry = now_mono
            if now_mono - last_presence_check >= 5.0:
                last_presence_check = now_mono
                connected = rt.db.list_connected_testers()
                sig = tuple((t["id"], t["session_state"], t["current_title"]) for t in connected)
                if sig != last_online_sig:
                    last_online_sig = sig
                    await rt.broadcast(
                        "presence_updated",
                        {"connected_testers": connected, "summary": rt.db.get_summary_stats()},
                    )
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop_evt.wait(), timeout=1.0)
        except asyncio.TimeoutError:
            pass


class DualHubServer:
    """Manages lifecycle of both Ingest and Admin HTTP listeners (used by CLI and tests)."""

    def __init__(self, config: HubConfig) -> None:
        self.config = config
        self.db = TesterHubDB(data_dir=config.data_dir, default_min_git_rev=config.min_git_rev,
                              max_bytes=config.max_bytes)
        self.runtime = HubRuntime(
            config=config,
            db=self.db,
            limiter=SlidingWindowLimiter(config.rate_limit_rpm),
        )
        self.ingest_app = create_ingest_app(self.runtime)
        self.admin_app = create_admin_app(self.runtime)
        self._ingest_runner: web.AppRunner | None = None
        self._admin_runner: web.AppRunner | None = None
        self._stop_evt = asyncio.Event()
        self._watch_task: asyncio.Task[None] | None = None
        self.ingest_port: int = config.ingest_port
        self.admin_port: int = config.admin_port

    async def start(self) -> None:
        await asyncio.to_thread(self.db.recover_removals)
        try:
            await asyncio.to_thread(self.db.recover_promotions, self.config.qa_dir)
        except (ConflictError, ValueError, OSError) as exc:
            # Keep ingestion available. The next promotion must still reconcile
            # the pending intent before it can introduce any new bank files.
            print(f"tester_hub: Golden Bank recovery pending: {exc}", file=sys.stderr)
        await asyncio.to_thread(self.db.recover_orphaned_reverify)
        self._ingest_runner = web.AppRunner(self.ingest_app, access_log=None)
        self._admin_runner = web.AppRunner(self.admin_app, access_log=None)
        await self._ingest_runner.setup()
        await self._admin_runner.setup()

        ingest_site = web.TCPSite(self._ingest_runner, self.config.ingest_host, self.config.ingest_port)
        admin_site = web.TCPSite(self._admin_runner, self.config.admin_host, self.config.admin_port)
        await ingest_site.start()
        await admin_site.start()

        # Resolve ephemeral ports if 0 was requested.
        if ingest_site._server and ingest_site._server.sockets:  # type: ignore[attr-defined]
            self.ingest_port = int(ingest_site._server.sockets[0].getsockname()[1])  # type: ignore[attr-defined]
        if admin_site._server and admin_site._server.sockets:  # type: ignore[attr-defined]
            self.admin_port = int(admin_site._server.sockets[0].getsockname()[1])  # type: ignore[attr-defined]

        self._watch_task = asyncio.create_task(_triage_watcher_loop(self.runtime, self._stop_evt))

    async def stop(self) -> None:
        self._stop_evt.set()
        if self._watch_task is not None:
            try:
                await self._watch_task
            except Exception:
                pass
        for ws in list(self.runtime.ws_clients):
            await ws.close()
        if self._ingest_runner is not None:
            await self._ingest_runner.cleanup()
        if self._admin_runner is not None:
            await self._admin_runner.cleanup()


async def _serve_forever(cfg: HubConfig) -> None:
    srv = DualHubServer(cfg)
    await srv.start()
    print(
        f"tester_hub: ingest=http://{cfg.ingest_host}:{srv.ingest_port}/v1/* "
        f"admin=http://{cfg.admin_host}:{srv.admin_port}/ data_dir={cfg.data_dir}",
        flush=True,
    )
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass
    try:
        await stop_event.wait()
    finally:
        await srv.stop()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mariachii Closed Dev-Tester Hub Server")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--ingest-host", default="")
    ap.add_argument("--ingest-port", type=int, default=0)
    ap.add_argument("--admin-host", default="")
    ap.add_argument("--admin-port", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = HubConfig.from_env(args.data_dir)
    if args.ingest_host:
        cfg.ingest_host = args.ingest_host
    if args.ingest_port:
        cfg.ingest_port = args.ingest_port
    if args.admin_host:
        cfg.admin_host = args.admin_host
    if args.admin_port:
        cfg.admin_port = args.admin_port

    asyncio.run(_serve_forever(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
