# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""AI queue, processed tickets, reverification, and active golden bank promotion."""

from __future__ import annotations

try:
    from . import db_core as _db_core
except ImportError:
    import db_core as _db_core

globals().update({k: v for k, v in vars(_db_core).items() if not k.startswith("__")})


class TesterHubDBAiQueueMixin:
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
