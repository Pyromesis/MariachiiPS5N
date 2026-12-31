# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Private item removal journals, summary statistics, and disk quota enforcement."""

from __future__ import annotations

try:
    from . import db_core as _db_core
except ImportError:
    import db_core as _db_core

globals().update({k: v for k, v in vars(_db_core).items() if not k.startswith("__")})


class TesterHubDBMaintenanceMixin:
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
