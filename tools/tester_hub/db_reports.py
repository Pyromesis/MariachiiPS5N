# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Crash clustering, bug reports, chunk uploads, triage queue, and vetting persistence."""

from __future__ import annotations

try:
    from . import db_core as _db_core
except ImportError:
    import db_core as _db_core

globals().update({k: v for k, v in vars(_db_core).items() if not k.startswith("__")})


class TesterHubDBReportsMixin:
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
