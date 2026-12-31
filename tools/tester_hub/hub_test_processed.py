# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Golden inbox, replay outcome, and Processed tab workflow tests for Tester Hub."""

from __future__ import annotations

try:
    from . import hub_test_support as _sup
except ImportError:
    import hub_test_support as _sup

globals().update({k: v for k, v in vars(_sup).items() if not k.startswith("__")})


class GoldenInboxTest(unittest.TestCase):
    """The provisional inbox accepts incomplete evidence without publishing active goldens."""

    def setUp(self) -> None:
        from db import TesterHubDB

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = TesterHubDB(root / "data")
        self.qa = root / "qa"
        self.bank = self.qa / "mframe_bank"
        self.inbox = self.bank / "inbox"
        self.inbox.mkdir(parents=True)
        self.rid = "12345678-0000-4000-8000-000000000001"
        self.entry = "tester_12345678"
        self.meta = self.inbox / f"{self.entry}.inbox.json"
        self.primary = self.inbox / f"{self.entry}_ps5.png"
        self.burst = self.inbox / f"{self.entry}_ps5_f01.png"
        tester = self.db.mint_tester("Inbox")
        folder = self.db.data_dir / "reports" / self.rid
        folder.mkdir()
        (folder / "screenshot.png").write_bytes(b"primary")
        (folder / "burst_0.png").write_bytes(b"burst")
        self.db.create_report(
            report_id=self.rid, tester_id=tester["id"], tester_name="Inbox", category="graphics",
            title="Partial capture", program_id="1", notes="", git_rev="rev", ps5_model="test",
            sim_fat_slim=False, payload_type="mseq", screenshot_relpath=f"reports/{self.rid}/screenshot.png",
            burst_relpaths=[f"reports/{self.rid}/burst_0.png"], diagnostics={}, disk_bytes=12,
        )

    def copy(self):
        return self.db.vet_item(kind="report", item_id=self.rid, action="golden", qa_dir=self.qa)

    def test_inbox_reserves_every_attachment_and_allows_partial_reports(self) -> None:
        from db import ConflictError

        for suffix in (".inbox.json", "_ps5.png", "_ps5_f01.png", "_ps5_f59.png", "_replay.png",
                       "_replay_f03.png", ".mframe", ".mseq"):
            with self.subTest(suffix=suffix):
                dest = self.inbox / (self.entry + suffix)
                dest.write_bytes(b"owned")
                with self.assertRaises(ConflictError):
                    self.copy()
                self.assertEqual(list(self.inbox.iterdir()), [dest])
                self.assertEqual(dest.read_bytes(), b"owned")
                self.assertEqual(self.db.get_report(self.rid)["golden_entry_id"], "")
                dest.unlink()
        (self.bank / "golden").mkdir()
        for suffix in (".meta.json", "_f01.png", "_f59.png"):
            with self.subTest(suffix=suffix):
                prior = self.bank / "golden" / (self.entry + suffix)
                prior.write_bytes(b"previous")
                with self.assertRaises(ConflictError):
                    self.copy()
                self.assertFalse(list(self.inbox.iterdir()))
                self.assertEqual(prior.read_bytes(), b"previous")
                prior.unlink()
        self.burst.symlink_to(self.inbox / "missing")
        with self.assertRaises(ConflictError):
            self.copy()
        self.assertTrue(self.burst.is_symlink())
        self.burst.unlink()
        result = self.copy()
        expected = [str(self.primary), str(self.burst)]
        self.assertEqual(result["copied_files"], expected)
        self.assertEqual(json.loads(self.meta.read_text())["copied_files"], expected)
        self.assertEqual(self.db.get_report(self.rid)["golden_entry_id"], self.entry)
        self.assertFalse((self.bank / "manifest.json").exists())

    def test_inbox_late_collision_only_rolls_back_owned_links(self) -> None:
        from db import ConflictError

        link = os.link

        def race(src, dst):
            if dst == self.meta:
                self.assertTrue(self.burst.exists())
                self.primary.unlink()
                self.primary.write_bytes(b"replacement")
                self.meta.write_bytes(b"other")
            link(src, dst)

        with patch("db.os.link", race), self.assertRaises(ConflictError):
            self.copy()
        self.assertEqual(self.primary.read_bytes(), b"replacement")
        self.assertEqual(self.meta.read_bytes(), b"other")
        self.assertFalse(self.burst.exists())
        self.assertFalse(list(self.bank.glob(".inbox-*")))
        self.assertEqual(self.db.get_report(self.rid)["golden_entry_id"], "")

    def test_inbox_rechecks_report_and_rolls_back_failed_update(self) -> None:
        from db import ConflictError, TesterHubDB

        other = TesterHubDB(self.db.data_dir)
        copy = shutil.copy2

        def change(src, dst):
            other.vet_item(kind="report", item_id=self.rid, action="dismiss")
            return copy(src, dst)

        with patch("db.shutil.copy2", change), self.assertRaises(ConflictError):
            self.copy()
        self.assertEqual(other.get_report(self.rid)["vet_status"], "dismissed")
        self.assertFalse(list(self.inbox.iterdir()))
        with closing(other._connect()) as conn:
            conn.execute("""CREATE TRIGGER stop_copy BEFORE UPDATE OF golden_entry_id ON reports
                            BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.copy()
        self.assertFalse(list(self.inbox.iterdir()))
        self.assertFalse(list(self.bank.glob(".inbox-*")))
        self.assertEqual(other.get_report(self.rid)["golden_entry_id"], "")

    def test_inbox_restart_before_and_after_commit(self) -> None:
        from db import TesterHubDB

        class Interrupted(BaseException):
            pass

        link = os.link

        def interrupt(src, dst):
            link(src, dst)
            if dst == self.meta:
                raise Interrupted()

        with patch("db.os.link", interrupt), self.assertRaises(Interrupted):
            self.copy()
        self.assertTrue(self.meta.exists())
        restarted = TesterHubDB(self.db.data_dir)
        restarted.recover_promotions(self.qa)
        self.assertFalse(list(self.inbox.iterdir()))
        self.assertEqual(restarted.get_report(self.rid)["golden_entry_id"], "")
        with patch("db.shutil.rmtree", side_effect=Interrupted), self.assertRaises(Interrupted):
            self.copy()
        restarted.recover_promotions(self.qa)
        restarted.recover_promotions(self.qa)
        self.assertEqual(restarted.get_report(self.rid)["golden_entry_id"], self.entry)
        self.assertEqual(self.primary.read_bytes(), b"primary")
        self.assertEqual(self.burst.read_bytes(), b"burst")
        self.assertTrue(self.meta.exists())
        self.assertFalse(list(self.bank.glob(".inbox-*")))


class ReplayOutcomeTest(unittest.TestCase):
    def test_reverify_requires_completed_replay_in_order(self) -> None:
        from db import _verified_files
        from triage_worker import _verified_frame_ids, parse_replay_output

        load = "replay: loaded sample.mframe | f100 passes=1 draws=1 comps=0 copies=0 gmmu=1 pages=1 ubo=1 KiB"
        one = rendered_summary(1)
        start = "replay: loaded_seq sample.mseq | frames=2"
        first, second = replay_slot(0, 2), replay_slot(1, 2)
        frames = [start, *first, *second]
        flicker = "replay: mseq_flicker frames=2 luma_range=0.1 even_odd=0.1 tMAE=0.1 alt_px=0"
        done = rendered_summary(2)
        for count, logs in (
            (1, {
                "valid": [load, one],
                "no summary": [load],
                "summary first": [one, load],
                "two loads": [load, load, one],
                "two summaries": [load, one, one],
                "extra run": [load, rendered_summary(2)],
            }),
            (2, {
                "valid": [*frames, flicker, done],
                "no summary": [*frames, flicker],
                "no flicker": [*frames, done],
                "no runs": [*frames, flicker, rendered_summary(0)],
                "summary first": [*frames, done, flicker],
                "reordered slots": [start, *second, *first, flicker, done],
                "missing start": [start, first[1], *second, flicker, done],
                "wrong start ID": [start, first[0].replace("f100", "f99"), first[1], *second, flicker, done],
                "two summaries": [*frames, flicker, done, done],
                "early flicker": [start, *first, flicker, *second, done],
            }),
        ):
            ids = [str(100 + i) for i in range(count)]
            sequence = count == 2
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                for name in ["metrics.json", "replay.png"] + (["replay_f00.png", "replay_f01.png"] if sequence else []):
                    (folder / name).touch()
                for case, lines in logs.items():
                    with self.subTest(count=count, case=case):
                        output = "\n".join(lines)
                        parsed = parse_replay_output(output)
                        if case == "valid":
                            self.assertEqual(_verified_frame_ids(output, parsed, count, sequence), ids)
                        else:
                            with self.assertRaises(ValueError):
                                _verified_frame_ids(output, parsed, count, sequence)
                        # Promotion must check the durable, JSON-round-tripped timeline too.
                        metrics = dict(identity_verified=True, validation_enabled=True, expected_frames=count,
                                       frame_count=count, frames=[dict(id=i, dimensions=[32, 18]) for i in ids],
                                       parsed=json.loads(json.dumps(parsed)))
                        self.assertEqual(_verified_files(folder, metrics, sequence), case == "valid")

    def test_statistics_migration_does_not_infer_time(self) -> None:
        from db import _initialize_statistics, _record_play_clock
        with closing(sqlite3.connect(":memory:", isolation_level=None)) as conn:
            conn.row_factory = sqlite3.Row
            conn.executescript("""
                CREATE TABLE reports(tester_id, completed_at);
                CREATE TABLE crashes(tester_id, kind);
                INSERT INTO reports VALUES ('a','complete'), ('a',''), ('b','complete');
                INSERT INTO crashes VALUES ('a','mcrash'), ('a','unclean_exit'), ('b','mcrash');
            """)
            _initialize_statistics(conn)
            def counts():
                return tuple(conn.execute("""SELECT active_ms, reports, reports_total, crashes, crashes_total,
                                                    interruptions, interruptions_total
                                               FROM tester_statistics WHERE tester_id='a'""").fetchone())
            self.assertEqual(counts(), (None,None,1,None,1,None,1))
            _record_play_clock(conn, "a", "start", ("a"*32, 30))
            conn.executescript("""
                UPDATE reports SET completed_at='complete';
                INSERT INTO crashes VALUES ('a','mcrash');
                DELETE FROM reports;
            """)
            _initialize_statistics(conn)
            self.assertEqual(counts(), (30,1,2,1,2,0,1))

    def test_retry_scope_survives_reopen(self) -> None:
        from db import TesterHubDB
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = TesterHubDB(root / "a"), TesterHubDB(root / "b")
            self.assertRegex(a.retry_scope, r"^[0-9a-f]{64}$")
            self.assertNotEqual(a.retry_scope, b.retry_scope)
            self.assertEqual(a.retry_scope, TesterHubDB(root / "a").retry_scope)

    def test_upgraded_hub_separates_old_pause_slot_and_browser_pairs(self) -> None:
        from db import TesterHubDB
        import uuid
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = TesterHubDB(root)
            rid = str(uuid.uuid4())
            base, out = "reports/" + rid + "/", "triage/" + rid + "/"
            (root / base).mkdir()
            (root / out).mkdir()
            ids = [str(2**60 + i) for i in range(6)]
            shots = [base + f"burst_{i}.png" for i in [7, 3, 2, 1, 4, 0]]
            replay = [out + f"replay_f{i:02}.png" for i in reversed(range(6))]
            for path in shots + replay + [base+"screenshot.png", base+"payload"]:
                (root / path).write_bytes(b"x")
            meta = dict(capture=dict(native_frame_ids=ids, paused_attachment="burst_7"),
                        replay_source_ids=ids, sender={"items":{"zstd":[1, "a"*64]}})
            triage = {"stdout_tail": f"replay: mseq frame 6/6 f{ids[-1]} passes=1"}
            def view(summary=False):
                return db._report_view(dict(id=rid, status="done", category="flicker", completed_at="now",
                    sim_fat_slim=0, triage_status="done", triage_json=json.dumps(triage),
                    diagnostics_json=json.dumps(meta), payload_type="mseq", compressed_size=1,
                    compressed_sha256="a"*64, payload_relpath=base+"payload", screenshot_relpath=base+"screenshot.png",
                    burst_relpaths_json=json.dumps(shots), replay_seq_relpaths_json=json.dumps(replay)), summary=summary)
            record = view()
            self.assertEqual(record["paused_relpath"], shots[0])
            self.assertEqual(record["status"], "done")
            self.assertEqual(view(True)["status"], "done")
            self.assertEqual([f["id"] for f in record["frames"]], ids)
            self.assertTrue(all(f["localComparison"] and not f["verified"] for f in record["frames"]))
            self.assertEqual(record["evidence"]["browser_pairs"], 6)
            self.assertEqual(record["evidence"]["compared_frames"], 0)
            triage["replay_frame_ids"] = []
            self.assertEqual(view()["evidence"]["browser_pairs"], 0)
            del triage["replay_frame_ids"]
            triage["stdout_tail"] = "replay: mseq frame 3/6 f1 mismatch"
            self.assertEqual(view()["evidence"]["browser_pairs"], 0)
            triage.clear()
            meta["sender"]["items"]["zstd"][1] = "b"*64
            self.assertEqual(view()["evidence"]["browser_pairs"], 0)
            meta["sender"]["items"]["zstd"][1] = "a"*64
            (root / (base+"burst_1.png")).unlink()
            self.assertEqual(view()["evidence"]["browser_pairs"], 5)
            self.assertEqual(view(True)["status"], "partial")
            self.assertFalse(view()["frames"][2]["native"])
            (root / shots[0]).unlink()
            self.assertNotIn("paused_relpath", view())
            self.assertEqual(view()["evidence"]["reason"], "Paused image unavailable")

    def test_incoming_single_frame_requires_completed_replay(self) -> None:
        from db import TesterHubDB
        import uuid

        cases = {"match": "done", "legacy": "partial", "loaded_only": "failed", "runs": "failed",
                 "native_id": "failed", "source_id": "failed", "extra_output": "failed",
                 "output_size": "failed", "native_size": "failed", "raw_flag": "failed", "log_flag": "failed"}
        for case, status in cases.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                db = TesterHubDB(root)
                rid = str(uuid.uuid4())
                folder = root / "reports" / rid
                folder.mkdir()
                raw = struct.pack("<8sIIQ", b"MFRAME01", 2, 8 if case == "raw_flag" else 0, 17)
                packed = zstd_compress(raw)
                payload = folder / "payload.mframe.zst"
                payload.write_bytes(packed)
                shot = folder / "screenshot.png"
                shot.write_bytes(make_png_bytes((3, 4, 5), (8, 8) if case == "native_size" else (32, 18)))
                diagnostics = {"capture": {"native_frame_ids": ["18" if case == "native_id" else "17"]}}
                if case == "source_id":
                    diagnostics["replay_source_ids"] = ["18"]
                db.create_report(report_id=rid, tester_id="local", tester_name="local", category="graphics",
                                 title="", program_id="", notes="", git_rev="", ps5_model="", sim_fat_slim=False,
                                 payload_type="mframe", screenshot_relpath=str(shot.relative_to(root)), burst_relpaths=[],
                                 diagnostics={} if case == "legacy" else diagnostics, disk_bytes=0)
                db.complete_report(report_id=rid, payload_type="mframe", payload_relpath=str(payload.relative_to(root)),
                                   compressed_sha256=hashlib.sha256(packed).hexdigest(), compressed_size=len(packed),
                                   uncompressed_size=len(raw), total_chunks=1, disk_bytes_delta=len(packed))

                def render(cmd, **kwargs):
                    dst = Path(cmd[cmd.index("--out") + 1])
                    dst.write_bytes(make_png_bytes((3, 4, 5)))
                    if case == "extra_output":
                        dst.with_name("replay_f00.png").write_bytes(dst.read_bytes())
                    lines = ["replay: loaded synthetic | f17 passes=1 draws=1 comps=0 copies=0 gmmu=1 pages=1 ubo=1 KiB"]
                    if case == "log_flag":
                        lines.append("replay: v4 flags=0x10000008 buffers=1 inline=0 spans=0 queries=0")
                    if case != "loaded_only":
                        summary = rendered_summary(2 if case == "runs" else 1)
                        lines.append(summary.replace("32x18", "16x9") if case == "output_size" else summary)
                    return subprocess.CompletedProcess(cmd, 0, "\n".join(lines))

                with patch("triage_worker.subprocess.run", side_effect=render) as execute:
                    result = process_available_jobs(db, replay_bin=Path(sys.executable),
                                                    lock_path=root / "fixture.lock", min_mem_mib=0)
                report = db.get_report(rid)
                self.assertEqual((result[0]["status"], report["status"], report["triage_status"]), (status,) * 3)
                self.assertEqual(bool(report["triage_error"]), status != "done")
                self.assertEqual(payload.read_bytes(), packed)
                if case == "raw_flag":
                    execute.assert_not_called()
                else:
                    self.assertTrue((root / report["replay_relpath"]).is_file())
                    self.assertIn("loaded synthetic", report["triage"]["stdout_tail"])

    def test_verify_all_pairs_and_keep_failed_evidence(self) -> None:
        from db import TesterHubDB
        import uuid
        cases = {
            "match": ("done", 6), "different": ("done", 6), "legacy": ("partial", 0),
            "gap": ("failed", 5), "dimensions": ("failed", 5), "duplicate": ("failed", 4),
            "output_size": ("failed", 6), "legacy_size": ("failed", 0),
            "no_ids": ("failed", 0), "empty": ("failed", 0), "exit": ("failed", 0),
            "count": ("failed", 6), "runs": ("failed", 6), "extra": ("failed", 6),
            "foreign": ("failed", 6), "summary": ("failed", 6), "order": ("failed", 6),
            "vuid": ("failed", 6), "nan": ("failed", 6), "inf": ("failed", 6), "coverage": ("failed", 6),
        }
        for case, (status, pairs) in cases.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                db = TesterHubDB(root)
                rid = str(uuid.uuid4())
                folder = root / "reports" / rid
                folder.mkdir()
                raw = struct.pack("<8sIIII", b"MSEQ01", 1, 7 if case == "count" else 6, 0, 0)
                packed = zstd_compress(raw)
                payload = folder / "payload.mseq.zst"
                payload.write_bytes(packed)
                files = []
                for i in range(6):
                    image = folder / (f"burst_{i - 1}.png" if i else "screenshot.png")
                    image.write_bytes(make_png_bytes((i, 1, 2)))
                    files.append(str(image.relative_to(root)))
                manifest = {"native_frame_ids": [str(i) for i in range(6)]}
                paused = folder / "paused.png"
                paused.write_bytes(make_png_bytes((100, 1, 2)))
                diagnostics = {"capture": manifest, "receipt": {"sha256": {
                    "paused.png": hashlib.sha256(paused.read_bytes()).hexdigest()}}}
                if case == "foreign":
                    diagnostics["replay_source_ids"] = [str(n) for n in range(1, 7)]
                db.create_report(report_id=rid, tester_id="local", tester_name="local", category="flicker",
                                 title="", program_id="", notes="", git_rev="", ps5_model="", sim_fat_slim=False,
                                 payload_type="mseq", screenshot_relpath=files[0], burst_relpaths=files[1:],
                                 diagnostics={} if case in ("legacy", "legacy_size") else diagnostics, disk_bytes=0)
                db.complete_report(report_id=rid, payload_type="mseq", payload_relpath=str(payload.relative_to(root)),
                                   compressed_sha256=hashlib.sha256(packed).hexdigest(), compressed_size=len(packed),
                                   uncompressed_size=len(raw), total_chunks=1, disk_bytes_delta=len(packed))

                def render(cmd, **kwargs):
                    dst = Path(cmd[cmd.index("--out") + 1])
                    lines = ["replay: loaded_seq sample.mseq | frames=6"]
                    for i in range(6):
                        if case == "empty" or (case == "gap" and i == 3):
                            continue
                        frame = 2 if case == "duplicate" and i == 3 else i
                        color = 99 if case == "different" and i == 3 else i
                        small = (case == "dimensions" and i == 3) or (case == "legacy_size" and not i)
                        size = (4, 4) if small else (32, 18)
                        dst.with_name(f"replay_f{i:02d}.png").write_bytes(make_png_bytes((color, 1, 2), size))
                        if case != "no_ids":
                            lines.extend(replay_slot(i, 6, frame))
                    if case == "order":
                        lines[1:5] = lines[3:5] + lines[1:3]
                    if case == "extra":
                        dst.with_name("replay_f06.png").write_bytes(make_png_bytes((0, 1, 2)))
                    if case != "empty":
                        dst.write_bytes(dst.with_name("replay_f05.png").read_bytes())
                    if case != "summary":
                        summary = rendered_summary(5 if case == "runs" else 6)
                        lines.extend([sequence_summary(6), summary.replace("32x18", "16x9") if case == "output_size" else summary])
                    lines.append({"vuid": "Validation Error: VUID-test",
                                  "nan": "gpu_scan: === SUMMARY nan_producers=1 inf_producers=0",
                                  "inf": "gpu_scan: === SUMMARY nan_producers=0 inf_producers=1",
                                  "coverage": "coverage: sample missing=4096 bytes"}.get(case, ""))
                    return subprocess.CompletedProcess(cmd, int(case == "exit"), "\n".join(lines))

                with patch("triage_worker.subprocess.run", render):
                    result = process_available_jobs(db, replay_bin=Path(sys.executable),
                                                    lock_path=root / "fixture.lock", min_mem_mib=0)
                report = db.get_report(rid)
                self.assertEqual(result[0]["status"], status)
                self.assertEqual((report["status"], report["triage_status"]), (status, status))
                self.assertEqual(report["evidence"]["compared_frames"], pairs)
                self.assertEqual(bool(report["triage_error"]), status != "done")
                self.assertEqual(payload.read_bytes(), packed)
                self.assertEqual(list((root / "tmp_chunks").iterdir()), [])
                if case in ("dimensions", "output_size", "legacy_size"):
                    self.assertIn("dimensions", report["triage_error"])
                if case == "different":
                    self.assertEqual(report["frames"][3]["metrics"]["max_channel_diff"], 96)
                if case == "match":
                    for path in (paused, payload, root / report["frames"][4]["diff"]):
                        original = path.read_bytes()
                        path.unlink()
                        incomplete = db.get_report(rid)
                        self.assertTrue(incomplete["evidence"]["partial"])
                        self.assertEqual(incomplete["status"], "partial")
                        self.assertEqual(incomplete["triage_status"], "partial")
                        path.write_bytes(original)


class ProcessedTabWorkflowTest(unittest.IsolatedAsyncioTestCase):
    """Covers Processed DB migrations, filter queries, serialized GPU-1 re-replay,
    canonical media containment, Golden Bank promotion gating, archiving, WS events,
    and safe deletion preserving promoted Golden Bank copies."""

    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mariachii-processed-")
        self.root = Path(self._tmp.name)
        self.data_dir = self.root / "data"
        self.qa_dir = self.root / "qa"
        self.lock_path = self.root / "heavy.lock"
        self.admin_token = "proc-admin-secret-token"
        self.cfg = HubConfig(
            data_dir=self.data_dir,
            qa_dir=self.qa_dir,
            ingest_host="127.0.0.1",
            ingest_port=0,
            admin_host="127.0.0.1",
            admin_port=0,
            admin_token=self.admin_token,
            max_gb=5.0,
            rate_limit_rpm=0,
            replay_bin=Path(sys.executable),
            reverify_min_mem_mib=0,
            reverify_lock_path=self.lock_path,
            reverify_no_validation=False,
        )
        self.srv = DualHubServer(self.cfg)
        await self.srv.start()
        self.ingest_url = f"http://127.0.0.1:{self.srv.ingest_port}"
        self.admin_url = f"http://127.0.0.1:{self.srv.admin_port}"
        self.admin_headers = {"Authorization": f"Bearer {self.admin_token}"}
        self.client = aiohttp.ClientSession(trust_env=False)
        self.tester = self.srv.db.mint_tester("Verifier Alpha")
        self.hwid = hashlib.sha256(b"processed-tab-console-a").hexdigest()
        self.tester_headers = {
            "Authorization": f"Bearer {self.tester['tester_key']}",
            "X-Mariachii-Hardware-Id": self.hwid,
        }
        async with self.client.post(
            f"{self.ingest_url}/v1/handshake",
            headers=self.tester_headers,
            json={"session_state": "playing", "hardware_id": self.hwid, "git_rev": "rev0001"},
        ) as r:
            self.assertEqual(r.status, 200)

    async def asyncTearDown(self) -> None:
        await self.client.close()
        await self.srv.stop()
        self._tmp.cleanup()

    async def _upload_report_and_vet_fixed(
        self,
        *,
        title: str,
        category: str = "graphics",
        is_mseq: bool = False,
        fixed_in_rev: str = "fix1234",
        old_color: tuple[int, int, int] = (200, 10, 10),
        ps5_color: tuple[int, int, int] = (20, 160, 220),
        mark_fixed: bool = True,
        raw_payload: bytes | None = None,
        capture_fields: dict | None = None,
        source_ids: list[str] | None = None,
    ) -> tuple[str, str]:
        frames_n = 6 if is_mseq else 1
        ptype = "mseq" if is_mseq else "mframe"
        raw = raw_payload if raw_payload is not None else (
            struct.pack("<8sII", b"MSEQ01", 1, frames_n) + b"\x00" * 64
            if is_mseq
            else b"MFRM0001" + b"\x00" * 64
        )
        packed = zstd_compress(raw)
        csha = hashlib.sha256(packed).hexdigest()
        rsha = hashlib.sha256(raw).hexdigest()
        meta = {
            "incident_id": hashlib.sha256(f"{title}-{category}-{is_mseq}".encode()).hexdigest(),
            "category": category,
            "title": title,
            "program_id": "010000000000abcd",
            "git_rev": "rev0001",
            "ps5_model": "PS5 Pro",
            "sim_fat_slim": True,
            "payload_type": ptype,
            "compressed_size": len(packed),
            "uncompressed_size": len(raw),
            "payload_sha256": rsha,
            "diagnostics": {
                "capture": {
                    "native_frame_ids": [str(100 + i) for i in range(frames_n)],
                    "requested_frames": frames_n,
                    "requested_payload": ptype,
                    "native_frames": frames_n,
                    "paused_fallback": False,
                    "diagnostics_only": False,
                    "capture_error": "",
                    **(capture_fields or {}),
                }
            },
        }
        if source_ids is not None:
            meta["diagnostics"]["replay_source_ids"] = source_ids
        form = aiohttp.FormData()
        form.add_field("meta", json.dumps(meta), content_type="application/json")
        form.add_field("screenshot", make_png_bytes(ps5_color), filename="screenshot.png")
        for bi in range(meta["diagnostics"]["capture"]["native_frames"] - 1):
            c = (ps5_color[0], min(255, ps5_color[1] + bi * 5), ps5_color[2])
            form.add_field(f"burst_{bi}", make_png_bytes(c), filename=f"burst_{bi}.png")
        async with self.client.post(f"{self.ingest_url}/v1/reports", headers=self.tester_headers, data=form) as r:
            self.assertEqual(r.status, 200)
            rid = (await r.json())["report_id"]
        async with self.client.post(
            f"{self.ingest_url}/v1/reports/{rid}/chunk/0",
            headers={**self.tester_headers, "X-Chunk-Sha256": csha},
            data=packed,
        ) as r:
            self.assertEqual(r.status, 200)
        async with self.client.post(
            f"{self.ingest_url}/v1/reports/{rid}/complete",
            headers=self.tester_headers,
            json={
                "compressed_sha256": csha,
                "compressed_size": len(packed),
                "uncompressed_size": len(raw),
                "total_chunks": 1,
                "payload_type": ptype,
            },
        ) as r:
            self.assertEqual(r.status, 200)

        def old_triage_run(cmd, **kwargs):
            dst = Path(cmd[cmd.index("--out") + 1])
            if "--seq" in cmd:
                lines = [f"replay: loaded_seq sample.mseq | frames={frames_n}"]
                for i in range(frames_n):
                    dst.with_name(f"replay_f{i:02d}.png").write_bytes(make_png_bytes(old_color))
                    lines.extend(replay_slot(i, frames_n))
                dst.write_bytes(make_png_bytes(old_color))
                lines.append("replay: mseq_flicker frames=6 luma_range=42.5 even_odd=18.2 tMAE=19.4 alt_px=512")
                lines.append(rendered_summary(frames_n))
                return subprocess.CompletedProcess(cmd, 0, "\n".join(lines))
            dst.write_bytes(make_png_bytes(old_color))
            return subprocess.CompletedProcess(
                cmd, 0, "replay: loaded sample.mframe | f100 passes=1 draws=1 comps=0 copies=0 gmmu=1 pages=1 ubo=1 KiB\n"
                f"{rendered_summary(1)}\n"
            )

        with patch("triage_worker.subprocess.run", old_triage_run):
            process_available_jobs(self.srv.db, replay_bin=Path(sys.executable), lock_path=self.lock_path, min_mem_mib=0)

        async with self.client.post(
            f"{self.admin_url}/admin/api/items/report/{rid}/vet",
            headers=self.admin_headers,
            json={"action": "vet", "hint": f"Fix for {title}"},
        ) as r:
            self.assertEqual(r.status, 200)
            tid = (await r.json())["ai_ticket_id"]

        if mark_fixed:
            async with self.client.post(
                f"{self.admin_url}/admin/api/ai-queue/{tid}/status",
                headers=self.admin_headers,
                json={"status": "fixed", "fixed_in_rev": fixed_in_rev},
            ) as r:
                self.assertEqual(r.status, 200)
        return rid, tid

    @staticmethod
    def _render(cmd, **kwargs):
        dst = Path(cmd[cmd.index("--out") + 1])
        if "--seq" not in cmd:
            dst.write_bytes(make_png_bytes((5, 15, 25)))
            return subprocess.CompletedProcess(cmd, 0, (
                "replay: loaded sample.mframe | f100 passes=1 draws=1 comps=0 copies=0 gmmu=1 pages=1 ubo=1 KiB\n"
                f"{rendered_summary(1)}\n"
            ))
        lines = ["replay: loaded_seq sample.mseq | frames=6"]
        for i in range(6):
            image = make_png_bytes((20 + i, 30, 40))
            dst.with_name(f"replay_f{i:02d}.png").write_bytes(image)
            lines.extend(replay_slot(i, 6))
        dst.write_bytes(image)
        lines.append("replay: mseq_flicker frames=6 luma_range=0.1 even_odd=0.1 tMAE=0.1 alt_px=0")
        lines.append(rendered_summary(6))
        return subprocess.CompletedProcess(cmd, 0, "\n".join(lines))

    def _verify(self, tid, runner=None):
        db = self.srv.db
        db.start_ticket_reverify(tid)
        db.mark_ticket_reverify_running(tid)
        with patch("triage_worker.subprocess.run", runner or self._render), \
                patch("triage_worker.get_repo_git_rev", return_value="abc1234"):
            return run_processed_reverify(db, tid, replay_bin=self.cfg.replay_bin,
                                          lock_path=self.lock_path, min_mem_mib=0)

    async def _verified_report(self, title, sequence=False):
        rid, tid = await self._upload_report_and_vet_fixed(
            title=title, is_mseq=sequence, category="flicker" if sequence else "graphics",
        )
        result = self._verify(tid)
        self.assertEqual(result["verified_status"], "passed", result.get("verified_error"))
        return rid, tid

    def _promote(self, tid, entry, db=None):
        return (db or self.srv.db).promote_processed_to_golden(
            tid, qa_dir=self.qa_dir, golden_id=entry, confirm_visual=True,
        )

    async def test_verification_cannot_follow_an_edited_fix_revision(self) -> None:
        from db import ConflictError

        _, tid = await self._verified_report("revision")
        db = self.srv.db
        original = db.get_ai_ticket(tid)["fixed_in_rev"]
        self.assertTrue(original)
        db.update_ai_ticket_status(tid, "fixed", original)
        self.assertTrue(db.get_processed_ticket(tid)["can_promote"])

        db.update_ai_ticket_status(tid, "fixed", "fix5678")
        with self.subTest("presentation"):
            self.assertFalse(db.get_processed_ticket(tid)["can_promote"])
        with self.assertRaises(ConflictError):
            self._promote(tid, "changed")
        self.assertFalse(db.get_ai_ticket(tid)["golden_id"])
        self.assertEqual(self._verify(tid)["verified_status"], "passed")
        self.assertTrue(db.get_processed_ticket(tid)["can_promote"])
        self._promote(tid, "changed")
        meta = self.qa_dir / "mframe_bank" / "golden" / "changed.meta.json"
        self.assertEqual(json.loads(meta.read_text())["fixed_in_rev"], "fix5678")

    async def test_bank_reserves_every_destination_before_staging(self) -> None:
        from db import ConflictError
        import mframe_bank

        _, seq = await self._verified_report("sequence", sequence=True)
        _, single = await self._verified_report("single")
        bank = self.qa_dir / "mframe_bank"
        mframe_bank.init_bank(bank)
        for rel in ("golden/set.png", "golden/set.meta.json", "frames/set.mframe", "frames/set.mseq",
                    *(f"golden/set_f{i:02d}.png" for i in range(6))):
            with self.subTest(rel=rel):
                path = bank / rel
                path.write_bytes(b"existing")
                with patch("db.decompress_zstd_capped", side_effect=AssertionError("premature copy")):
                    with self.assertRaises(ConflictError):
                        self._promote(seq, "set")
                self.assertEqual(path.read_bytes(), b"existing")
                path.unlink()
        manifest = mframe_bank.load_manifest(bank)
        manifest["entries"]["other"] = {"seq_goldens": ["golden/set_f05.png"]}
        mframe_bank.save_manifest(bank, manifest)
        with self.assertRaises(ConflictError):
            self._promote(seq, "set")
        self.assertTrue(self._promote(single, "group_f05")["ok"])
        previous = (bank / "golden/group_f05.png").read_bytes()
        with self.assertRaises(ConflictError):
            self._promote(seq, "group")
        self.assertEqual((bank / "golden/group_f05.png").read_bytes(), previous)
        self.assertTrue(self._promote(seq, "group2")["ok"])
        _, later = await self._verified_report("later")
        with self.assertRaises(ConflictError):
            self._promote(later, "group2_f05")

    async def test_bank_preserves_unowned_files_on_late_collision_and_copy_failure(self) -> None:
        from db import ConflictError
        import mframe_bank

        _, tid = await self._verified_report("race", sequence=True)
        bank = self.qa_dir / "mframe_bank"
        final = bank / "golden/race_f05.png"
        copy = shutil.copy2

        def fail_last(src, dst, **kwargs):
            result = copy(src, dst, **kwargs)
            if src.name == "replay_f05.png" and dst.name == final.name:
                raise OSError("last copy failed")
            return result

        with patch("db.shutil.copy2", fail_last), self.assertRaisesRegex(OSError, "last copy failed"):
            self._promote(tid, "race")
        self.assertEqual(list((bank / "golden").iterdir()), [])
        self.assertEqual(list((bank / "frames").iterdir()), [])

        def competing_writer(src, dst, **kwargs):
            if dst.name == "race.png":
                final.write_bytes(b"concurrent")
            return copy(src, dst, **kwargs)

        with patch("db.shutil.copy2", competing_writer), self.assertRaises(ConflictError):
            self._promote(tid, "race")
        self.assertEqual(final.read_bytes(), b"concurrent")
        self.assertEqual(list((bank / "golden").iterdir()), [final])
        self.assertEqual(list((bank / "frames").iterdir()), [])
        self.assertEqual(mframe_bank.load_manifest(bank)["entries"], {})
        final.unlink()
        link = os.link

        def racing_link(src, dst):
            if dst == final:
                previous = bank / "golden/race.png"
                previous.unlink()
                previous.write_bytes(b"replacement")
                final.write_bytes(b"late")
            return link(src, dst)

        with patch("db.os.link", racing_link), self.assertRaises(ConflictError):
            self._promote(tid, "race")
        self.assertEqual(final.read_bytes(), b"late")
        self.assertEqual((bank / "golden/race.png").read_bytes(), b"replacement")
        self.assertEqual(sorted(p.name for p in (bank / "golden").iterdir()), ["race.png", final.name])
        self.assertEqual(list((bank / "frames").iterdir()), [])

    async def test_bank_serializes_independent_importers(self) -> None:
        from db import ConflictError, TesterHubDB
        import mframe_bank

        _, seq = await self._verified_report("batch", sequence=True)
        _, single = await self._verified_report("frame")
        other = TesterHubDB(self.data_dir)
        inside = threading.Event()
        release = threading.Event()
        copy = shutil.copy2

        def delay(src, dst, **kwargs):
            if dst.name == "batch.png":
                inside.set()
                self.assertTrue(release.wait(5))
            return copy(src, dst, **kwargs)

        with patch("db.shutil.copy2", delay):
            first = asyncio.create_task(asyncio.to_thread(self._promote, seq, "batch"))
            try:
                self.assertTrue(await asyncio.to_thread(inside.wait, 3))
                second = asyncio.create_task(asyncio.to_thread(self._promote, single, "batch_f03", other))
                done, _ = await asyncio.wait([second], timeout=0.2)
            finally:
                release.set()
            self.assertTrue((await first)["ok"])
            with self.assertRaises(ConflictError):
                await second
            self.assertFalse(done)
        bank = self.qa_dir / "mframe_bank"
        self.assertEqual(list(mframe_bank.load_manifest(bank)["entries"]), ["batch"])
        self.assertEqual((bank / "golden/batch_f03.png").read_bytes(),
                         (self.data_dir / "verified" / seq / "replay_f03.png").read_bytes())

    async def test_bank_staging_keeps_reads_and_uploads_live(self) -> None:
        _, tid = await self._verified_report("large")
        inside = threading.Event()
        release = threading.Event()
        copy = shutil.copy2

        def delayed(src, dst, **kwargs):
            if dst.name == "large.png":
                inside.set()
                release.wait(3)
            return copy(src, dst, **kwargs)

        async def promote():
            async with self.client.post(
                f"{self.admin_url}/admin/api/processed/{tid}/promote-golden", headers=self.admin_headers,
                json={"golden_id": "large", "confirm_visual": True},
            ) as response:
                self.assertEqual(response.status, 200)

        with patch("db.shutil.copy2", delayed):
            task = asyncio.create_task(promote())
            try:
                self.assertTrue(await asyncio.to_thread(inside.wait, 2))
                async with asyncio.timeout(1.5):
                    await asyncio.to_thread(self.srv.db.get_min_git_rev)
                    async with self.client.post(
                        f"{self.ingest_url}/v1/handshake", headers=self.tester_headers,
                        json={"session_state": "playing", "hardware_id": self.hwid, "git_rev": "rev0002"},
                    ) as r:
                        self.assertEqual(r.status, 200)
                    await self._upload_report_and_vet_fixed(title="parallel upload")
                    self.assertFalse(task.done())
            finally:
                release.set()
                await task

    async def test_bank_rechecks_ticket_and_report_after_staging(self) -> None:
        from db import ConflictError, TesterHubDB
        import mframe_bank

        other = TesterHubDB(self.data_dir)
        bank = self.qa_dir / "mframe_bank"
        copy = shutil.copy2
        for row in ("ticket", "report"):
            with self.subTest(row=row):
                rid, tid = await self._verified_report(f"stale {row}")

                def change_source(src, dst, **kwargs):
                    if row == "ticket":
                        other.update_ai_ticket_status(tid, "in_progress")
                    else:
                        other.vet_item(kind="report", item_id=rid, action="dismiss")
                    return copy(src, dst, **kwargs)

                with patch("db.shutil.copy2", change_source), self.assertRaises(ConflictError):
                    self._promote(tid, row)
                self.assertEqual(other.get_report(rid)["golden_entry_id"], "")
                self.assertEqual(other.get_ai_ticket(tid)["golden_id"], "")
                self.assertEqual(mframe_bank.load_manifest(bank)["entries"], {})

    async def test_bank_recovers_interrupted_links_and_manifest_on_restart(self) -> None:
        from db import TesterHubDB
        import mframe_bank

        class Interrupted(BaseException):
            """Simulate losing the worker without running its exception handler."""

        bank = self.qa_dir / "mframe_bank"
        save = mframe_bank.save_manifest
        link = os.link
        for failure in ("links", "before_manifest", "after_manifest"):
            with self.subTest(failure=failure):
                rid, tid = await self._verified_report(failure, sequence=True)

                def interrupt_link(src, dst):
                    link(src, dst)
                    if failure == "links" and dst.name.endswith("_f03.png"):
                        raise Interrupted()

                def interrupt_manifest(*args):
                    if failure == "after_manifest":
                        save(*args)
                    raise Interrupted()

                with patch("db.os.link", interrupt_link), patch("mframe_bank.save_manifest", interrupt_manifest):
                    with self.assertRaises(Interrupted):
                        self._promote(tid, failure)
                restarted = TesterHubDB(self.data_dir)
                self.assertEqual(restarted.get_report(rid)["golden_entry_id"], "")
                self.assertEqual(restarted.get_ai_ticket(tid)["golden_id"], "")
                restarted.recover_promotions(self.qa_dir)
                restarted.recover_promotions(self.qa_dir)
                expected = failure if failure == "after_manifest" else ""
                self.assertEqual(restarted.get_report(rid)["golden_entry_id"], expected)
                self.assertEqual(restarted.get_ai_ticket(tid)["golden_id"], expected)
                if not expected:
                    self.assertFalse(list((bank / "golden").glob(f"{failure}*")))
                    self.assertFalse(list((bank / "frames").glob(f"{failure}*")))
                first = self._promote(tid, failure, restarted)
                again = self._promote(tid, failure, restarted)
                self.assertEqual(first["promoted_at"], again["promoted_at"])
                self.assertEqual(first["copied_files"], again["copied_files"])
                self.assertEqual(len(mframe_bank.load_manifest(bank)["entries"][failure]["seq_goldens"]), 6)
                self.assertFalse(list(bank.glob(".promotion-*")))

    async def test_bank_retry_before_copy_and_after_database_commit(self) -> None:
        from db import TesterHubDB

        class Interrupted(BaseException):
            pass

        db = self.srv.db
        commit = db._commit_promotion

        def lost_reply(*args):
            commit(*args)
            raise Interrupted()

        for name, failure in (
            ("before_copy", patch("db.decompress_zstd_capped", side_effect=Interrupted)),
            ("after_commit", patch.object(db, "_commit_promotion", lost_reply)),
        ):
            with self.subTest(name=name):
                rid, tid = await self._verified_report(name)
                with failure, self.assertRaises(Interrupted):
                    self._promote(tid, name)
                restarted = TesterHubDB(self.data_dir)
                restarted.recover_promotions(self.qa_dir)
                expected = name if name == "after_commit" else ""
                self.assertEqual(restarted.get_report(rid)["golden_entry_id"], expected)
                self.assertEqual(restarted.get_ai_ticket(tid)["golden_id"], expected)
                self.assertFalse(list((self.qa_dir / "mframe_bank").glob(".promotion-*")))
                self.assertTrue(self._promote(tid, name, restarted)["ok"])

    async def test_bank_database_failure_is_atomic_and_retryable(self) -> None:
        from db import ConflictError, TesterHubDB
        import mframe_bank

        bank = self.qa_dir / "mframe_bank"
        db = self.srv.db
        for table, timing in (("reports", "BEFORE"), ("ai_queue", "BEFORE"), ("ai_queue", "AFTER")):
            with self.subTest(table=table, timing=timing):
                entry = f"{table}_{timing}"
                rid, tid = await self._verified_report(entry)
                with closing(db._connect()) as conn:
                    conn.execute(f"""CREATE TRIGGER fail_promotion {timing} UPDATE ON {table}
                                    BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
                    try:
                        with self.assertRaisesRegex(sqlite3.Error, "injected failure"):
                            self._promote(tid, entry)
                    finally:
                        conn.execute("DROP TRIGGER fail_promotion")
                self.assertIn(entry, mframe_bank.load_manifest(bank)["entries"])
                self.assertEqual(db.get_report(rid)["golden_entry_id"], "")
                self.assertEqual(db.get_ai_ticket(tid)["golden_id"], "")
                restarted = TesterHubDB(self.data_dir)
                with patch("db.shutil.copy2", side_effect=AssertionError("duplicate copy")):
                    self.assertTrue(self._promote(tid, entry, restarted)["ok"])
                    self.assertTrue(self._promote(tid, entry, restarted)["ok"])
                self.assertEqual(db.get_report(rid)["golden_entry_id"], entry)
                self.assertEqual(db.get_ai_ticket(tid)["golden_id"], entry)
                with self.assertRaises(ConflictError):
                    self._promote(tid, entry + "_other")

    async def test_bank_recovery_requires_matching_publication(self) -> None:
        from db import ConflictError
        import mframe_bank

        rid, tid = await self._verified_report("reconcile")
        db = self.srv.db
        bank = self.qa_dir / "mframe_bank"
        save = mframe_bank.save_manifest

        def fail_after_save(*args):
            save(*args)
            raise OSError("interrupted after rename")

        with patch("mframe_bank.save_manifest", fail_after_save), self.assertRaises(OSError):
            self._promote(tid, "reconcile")
        path = bank / "golden/reconcile.png"
        original = path.read_bytes()
        path.write_bytes(b"changed")
        with self.assertRaises(ConflictError):
            self._promote(tid, "reconcile")
        self.assertEqual(path.read_bytes(), b"changed")
        self.assertEqual(db.get_report(rid)["golden_entry_id"], "")
        self.assertEqual(db.get_ai_ticket(tid)["golden_id"], "")
        async with self.client.post(
            f"{self.admin_url}/admin/api/processed/{tid}/reverify", headers=self.admin_headers,
        ) as r:
            self.assertEqual(r.status, 409)
            self.assertEqual((await r.json())["error"], "promotion_pending")
        async with self.client.get(
            f"{self.admin_url}/admin/api/reports/{rid}/delete-preview", headers=self.admin_headers,
        ) as r:
            self.assertIn("Golden Bank promotion pending", (await r.json())["preview"]["blockers"])
        path.write_bytes(original)
        self.assertTrue(self._promote(tid, "reconcile")["ok"])

    async def test_verify_sequence_requires_valid_header_and_compatible_request(self) -> None:
        for name, header in (
            ("short", struct.pack("<8sII", b"MSEQ01", 1, 6)),
            ("magic", struct.pack("<8sIIII", b"INVALID", 1, 6, 0, 0)),
            ("version", struct.pack("<8sIIII", b"MSEQ01", 2, 6, 0, 0)),
            ("zero", struct.pack("<8sIIII", b"MSEQ01", 1, 0, 0, 0)),
            ("oversize", struct.pack("<8sIIII", b"MSEQ01", 1, 65, 0, 0)),
            ("requested", struct.pack("<8sIIII", b"MSEQ01", 1, 7, 0, 0)),
        ):
            with self.subTest(case=name):
                _, tid = await self._upload_report_and_vet_fixed(
                    title=name, is_mseq=True, category="flicker", raw_payload=header,
                )
                def unexpected(*args, **kwargs):
                    self.fail("invalid sequence reached replay")
                self.assertEqual(self._verify(tid, unexpected)["verified_status"], "failed")
                self.assertFalse(self.srv.db.get_processed_ticket(tid)["can_promote"])

    async def test_verify_sequence_rejects_partial_or_conflicting_outputs(self) -> None:
        _, tid = await self._upload_report_and_vet_fixed(title="slots", is_mseq=True, category="flicker")
        for fault in ("short", "missing_count", "duplicate_count", "missing_slot", "duplicate_slot",
                      "bad_total", "shifted", "duplicate_id", "reordered", "missing_png", "extra_png",
                      "missing_primary", "wrong_primary", "wrong_size", "flicker_total"):
            with self.subTest(fault=fault):
                def damaged(cmd, **kwargs):
                    proc = self._render(cmd, **kwargs)
                    dst = Path(cmd[cmd.index("--out") + 1])
                    lines = proc.stdout.splitlines()
                    if fault == "short":
                        lines = [s.replace("frames=6", "frames=2").replace("/6 ", "/2 ")
                                 for s in lines[:5] + lines[-2:-1]] + [rendered_summary(2)]
                        for i in range(2, 6):
                            dst.with_name(f"replay_f{i:02d}.png").unlink()
                        dst.write_bytes(dst.with_name("replay_f01.png").read_bytes())
                    elif fault == "missing_count":
                        lines.pop(0)
                    elif fault == "duplicate_count":
                        lines.append(lines[0])
                    elif fault == "missing_slot":
                        lines.pop(6)
                    elif fault == "duplicate_slot":
                        lines.append(lines[2])
                    elif fault == "bad_total":
                        lines[6] = lines[6].replace("/6 ", "/7 ")
                    elif fault == "shifted":
                        lines = [s.replace(" f10", " f11") for s in lines]
                    elif fault == "duplicate_id":
                        lines = [s.replace("f102 ", "f101 ") for s in lines]
                    elif fault == "reordered":
                        lines = [s.replace("f102 ", "f103 ") if "f102 " in s else s.replace("f103 ", "f102 ")
                                 for s in lines]
                    elif fault == "missing_png":
                        dst.with_name("replay_f03.png").unlink()
                    elif fault == "extra_png":
                        dst.with_name("replay_f06.png").write_bytes(dst.read_bytes())
                    elif fault == "missing_primary":
                        dst.unlink()
                    elif fault == "wrong_primary":
                        dst.write_bytes(dst.with_name("replay_f00.png").read_bytes())
                    elif fault == "wrong_size":
                        dst.with_name("replay_f03.png").write_bytes(make_png_bytes((4, 6, 8), (16, 9)))
                    elif fault == "flicker_total":
                        lines[-2] = lines[-2].replace("frames=6", "frames=4")
                    proc.stdout = "\n".join(lines)
                    return proc
                result = self._verify(tid, damaged)
                self.assertEqual(result["verified_status"], "failed")
                self.assertTrue(result["verified_error"])
                self.assertFalse(self.srv.db.get_processed_ticket(tid)["can_promote"])
        self.assertEqual(self._verify(tid)["verified_status"], "passed")

    async def test_verify_matches_sparse_native_ids_and_marks_legacy_unverified(self) -> None:
        ids = [str(i) for i in range(100, 106)]
        _, tid = await self._upload_report_and_vet_fixed(
            title="sparse", is_mseq=True, category="flicker", source_ids=ids,
            capture_fields={"native_frames": 2, "native_frame_ids": ["100", "105"]},
        )
        result = self._verify(tid)
        self.assertEqual(result["verified_status"], "passed")
        frames = result["verified_metrics"]["frames"]
        self.assertEqual([f["id"] for f in frames], ids)
        self.assertEqual([f["id"] for f in frames if f["ps5_vs_new"]], ["100", "105"])
        self.assertTrue(self._promote(tid, "sparse")["ok"])
        for name, source, native in (
            ("legacy", None, []),
            ("conflicting_source", [*ids[:-1], "106"], ids),
            ("conflicting_native", ids, [*ids[:-1], "106"]),
            ("duplicate_native", ids, [*ids[:-1], "104"]),
        ):
            with self.subTest(case=name):
                _, tid = await self._upload_report_and_vet_fixed(
                    title=name, is_mseq=True, category="flicker", source_ids=source,
                    capture_fields={"native_frame_ids": native},
                )
                result = self._verify(tid)
                self.assertEqual(result["verified_status"], "failed")
                if name == "legacy":
                    self.assertIn("unverified", result["verified_error"])
                    self.assertFalse(result["verified_metrics"]["identity_verified"])

    async def test_verify_single_frame_rejects_wrong_id_and_size(self) -> None:
        _, tid = await self._upload_report_and_vet_fixed(title="single frame")
        for fault in ("size", "id"):
            with self.subTest(fault=fault):
                def damaged(cmd, **kwargs):
                    proc = self._render(cmd, **kwargs)
                    if fault == "size":
                        Path(cmd[cmd.index("--out") + 1]).write_bytes(make_png_bytes((4, 6, 8), (16, 9)))
                    else:
                        proc.stdout = proc.stdout.replace("f100 ", "f999 ")
                    return proc
                self.assertEqual(self._verify(tid, damaged)["verified_status"], "failed")
        self.assertEqual(self._verify(tid)["verified_status"], "passed")

    async def test_promote_requires_all_verified_slots_digests_and_native_sources(self) -> None:
        from db import ConflictError

        rid, tid = await self._verified_report("bound outputs", sequence=True)
        verified = self.data_dir / "verified" / tid
        bank = self.qa_dir / "mframe_bank"
        report = self.data_dir / "reports" / rid
        replacement = make_png_bytes((70, 30, 80))
        edits = [
            *((verified / f"replay_f{i:02d}.png", None) for i in range(6)),
            (verified / "replay_f03.png", replacement),
            (verified / "replay_f06.png", replacement),
            (verified / "replay.png", replacement),
            (verified / "metrics.json", b"{}"),
            (report / "burst_3.png", replacement),
        ]
        for path, data in edits:
            with self.subTest(path=path.name, missing=data is None):
                original = path.read_bytes() if path.exists() else None
                try:
                    if data is None:
                        path.unlink()
                    else:
                        path.write_bytes(data)
                    with self.assertRaises(ConflictError):
                        self._promote(tid, "proof")
                    if data is None:
                        self.assertFalse(self.srv.db.get_processed_ticket(tid)["can_promote"])
                    self.assertEqual(self.srv.db.get_ai_ticket(tid)["golden_id"], "")
                finally:
                    if original is None:
                        path.unlink()
                    else:
                        path.write_bytes(original)

        copy = shutil.copy2

        def altered_copy(src, dst, **kwargs):
            copy(src, dst, **kwargs)
            if dst.name == "proof_f04.png":
                dst.write_bytes(replacement)

        with patch("db.shutil.copy2", altered_copy), self.assertRaises(ConflictError):
            self._promote(tid, "proof")
        self.assertTrue(self._promote(tid, "proof")["ok"])
        meta = json.loads((bank / "golden/proof.meta.json").read_text())
        self.assertEqual(meta["verification"]["capture_sha256"],
                         hashlib.sha256((bank / "frames/proof.mseq").read_bytes()).hexdigest())
        for i, frame in enumerate(meta["verification"]["frames"]):
            self.assertEqual(frame["id"], str(100 + i))
            self.assertEqual(frame["dimensions"], [32, 18])
            self.assertEqual(frame["replay_sha256"], hashlib.sha256(
                (verified / f"replay_f{i:02d}.png").read_bytes()).hexdigest())

    async def test_promote_rejects_obsolete_or_inconsistent_verification_records(self) -> None:
        from db import ConflictError

        _, tid = await self._verified_report("verification record", sequence=True)
        db = self.srv.db
        metrics = self.data_dir / "verified" / tid / "metrics.json"
        saved = metrics.read_text()
        for field, wrong in (("identity_verified", False), ("expected_frames", 2), ("frame_count", 3),
                             ("capture_sha256", "0" * 64), ("dimensions", [3, 4]), ("id", "999"),
                             ("vuid_errors", 1), ("nan_total", 1), ("nan_producers", 1),
                             ("inf_total", 1), ("inf_producers", 1)):
            with self.subTest(field=field):
                altered = json.loads(saved)
                if field in ("dimensions", "id"):
                    altered["frames"][2][field] = wrong
                elif field in ("vuid_errors", "nan_total", "nan_producers", "inf_total", "inf_producers"):
                    # Both durable copies agree but the clean summary contradicts the replay.
                    altered["parsed"][field] = wrong
                else:
                    altered[field] = wrong
                metrics.write_text(json.dumps(altered))
                with closing(db._connect()) as conn:
                    conn.execute("UPDATE ai_queue SET verified_metrics_json=? WHERE id=?", (json.dumps(altered), tid))
                with self.assertRaises(ConflictError):
                    self._promote(tid, "obsolete")
                self.assertEqual(db.get_ai_ticket(tid)["golden_id"], "")
        self.assertEqual(self._verify(tid)["verified_status"], "passed")
        self.assertTrue(self._promote(tid, "fresh")["ok"])

    async def test_verification_pins_the_executable_after_acquiring_worker_lock(self) -> None:
        from triage_worker import heavy_flock

        _, tid = await self._upload_report_and_vet_fixed(title="renderer identity")
        db = self.srv.db
        path = self.root / "renderer"
        # ELF64 header, one PT_NOTE, one NT_GNU_BUILD_ID. The replay itself is mocked.
        def binary(note):
            header = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", 3, 62, 1,
                                 0, 64, 0, 0, 64, 56, 1, 0, 0, 0)
            record = struct.pack("<III4s", 4, len(note), 3, b"GNU\0") + note
            return header + struct.pack("<IIQQQQQQ", 4, 4, 120, 0, 0, len(record), len(record), 4) + record

        old, built = binary(b"x" * 20), binary(b"y" * 20)
        path.write_bytes(old)
        path.chmod(0o700)
        checkout = "before"

        @contextmanager
        def queued(lock):
            nonlocal checkout
            with heavy_flock(lock):
                checkout = "after"
                path.write_bytes(built)
                yield

        def launch(cmd, **kwargs):
            pinned = Path(kwargs["executable"])
            self.assertIn(int(pinned.name), kwargs["pass_fds"])
            self.assertEqual(pinned.read_bytes(), built)
            return self._render(cmd, **kwargs)

        db.start_ticket_reverify(tid)
        db.mark_ticket_reverify_running(tid)
        with patch("triage_worker.heavy_flock", queued), patch("triage_worker.subprocess.run", launch), \
                patch("triage_worker.get_repo_git_rev", side_effect=lambda root: checkout):
            result = run_processed_reverify(db, tid, replay_bin=path, lock_path=self.lock_path, min_mem_mib=0)
        self.assertEqual(result["verified_status"], "passed")
        metrics = result["verified_metrics"]
        self.assertEqual(metrics["checkout_rev"], "after")
        self.assertEqual(metrics["replay_build_id"], (b"y" * 20).hex())
        self.assertEqual(metrics["replay_sha256"], hashlib.sha256(built).hexdigest())
        self.assertEqual(result["verified_rev"], "elf:" + metrics["replay_build_id"])
        self._promote(tid, "identified")
        meta = json.loads((self.qa_dir / "mframe_bank/golden/identified.meta.json").read_text())
        for key in ("checkout_rev", "replay_build_id", "replay_sha256"):
            self.assertEqual(meta["verification"][key], metrics[key])

    async def test_verification_rejects_changed_or_unidentified_executable(self) -> None:
        _, tid = await self._upload_report_and_vet_fixed(title="rebuild")
        path = self.root / "renderer"
        self.cfg.replay_bin = path
        for fault in ("replaced", "mutated", "no_build_id"):
            with self.subTest(fault=fault):
                shutil.copy2(sys.executable, path)
                if fault == "no_build_id":
                    path.write_bytes(b"no identity")

                def run(cmd, **kwargs):
                    if fault == "replaced":
                        new = self.root / "new"
                        shutil.copy2(path, new)
                        new.replace(path)
                    elif fault == "mutated":
                        path.write_bytes(b"changed")
                    else:
                        self.fail("unidentified executable reached replay")
                    return self._render(cmd, **kwargs)

                result = self._verify(tid, run)
                self.assertEqual(result["verified_status"], "failed")
                self.assertFalse(self.srv.db.get_processed_ticket(tid)["can_promote"])

    async def test_snapshot_read_failures_cannot_be_verified_or_promoted(self) -> None:
        from db import ConflictError

        for fault in ("raw", "decoded", "sequence"):
            with self.subTest(case=fault):
                sequence = fault == "sequence"
                raw = (struct.pack("<8sIIQ", b"MFRAME01", 2, 8, 100) + bytes(72)) if fault == "raw" else None
                _, tid = await self._upload_report_and_vet_fixed(
                    title=f"snapshot {fault}", is_mseq=sequence, category="flicker" if sequence else "graphics",
                    raw_payload=raw,
                )

                def failed(cmd, **kwargs):
                    result = self._render(cmd, **kwargs)
                    if fault == "sequence":
                        result.returncode = 1
                        result.stdout += "\nreplay: incomplete sequence snapshot"
                    elif fault == "decoded":
                        result.stdout += "replay: v4 flags=0x10000008 buffers=1 inline=0 spans=0 queries=0\n"
                    return result

                self.assertEqual(self._verify(tid, failed)["verified_status"], "failed")
                with self.assertRaises(ConflictError):
                    self._promote(tid, fault)

        _, tid = await self._upload_report_and_vet_fixed(title="feature flags")

        def valid(cmd, **kwargs):
            result = self._render(cmd, **kwargs)
            result.stdout += "replay: v4 flags=0x10000000 buffers=1 inline=0 spans=0 queries=0\n"
            return result

        self.assertEqual(self._verify(tid, valid)["verified_status"], "passed")

    async def test_01_idempotent_legacy_migration_and_orphan_recovery(self) -> None:
        from db import TesterHubDB

        legacy_root = self.root / "legacy_hub"
        legacy_root.mkdir()
        db_file = legacy_root / "hub.sqlite3"
        # Build a pre-Processed-tab legacy ai_queue table missing all 10 new columns
        with closing(sqlite3.connect(str(db_file))) as conn:
            conn.executescript(
                """
                CREATE TABLE ai_queue (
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
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO ai_queue (
                    id, seq_num, source_kind, source_id, category, title, status, fixed_in_rev, created_at, updated_at
                ) VALUES (
                    'AI-0001', 1, 'report', '00000000-0000-4000-8000-000000000001', 'graphics',
                    'Legacy fixed ticket', 'fixed', 'abc1234', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'
                );
                """
            )
            conn.commit()

        # Opening twice verifies idempotent ALTER TABLE migrations
        db1 = TesterHubDB(legacy_root)
        db2 = TesterHubDB(legacy_root)
        ticket = db2.get_ai_ticket("AI-0001")
        assert ticket is not None
        self.assertEqual(ticket["verified_status"], "none")
        self.assertEqual(ticket["golden_id"], "")
        self.assertEqual(ticket["archived_at"], "")
        self.assertEqual(db2.get_summary_stats()["ai_processed_unbanked"], 1)

        # Simulate server crash mid-verification -> recover_orphaned_reverify resets to failed
        with closing(sqlite3.connect(str(db_file))) as conn:
            conn.execute("UPDATE ai_queue SET verified_status = 'running' WHERE id = 'AI-0001'")
            conn.commit()
        recovered = db1.recover_orphaned_reverify()
        self.assertEqual(recovered, 1)
        ticket_after = db1.get_ai_ticket("AI-0001")
        assert ticket_after is not None
        self.assertEqual(ticket_after["verified_status"], "failed")
        self.assertIn("restart", ticket_after["verified_error"].lower())

    async def test_02_reverify_serialization_ws_metrics_media_security_promote_archive_and_safe_delete(self) -> None:
        # Unauthenticated requests must be rejected with 401
        async with self.client.get(f"{self.admin_url}/admin/api/processed") as r:
            self.assertEqual(r.status, 401)
        async with self.client.get(f"{self.admin_url}/admin/media/processed/AI-0001/replay.png") as r:
            self.assertEqual(r.status, 401)

        rid_gfx, tid_gfx = await self._upload_report_and_vet_fixed(
            title="Shader clamp regression",
            category="graphics",
            is_mseq=False,
            fixed_in_rev="fix_gfx_01",
            old_color=(220, 20, 20),
            ps5_color=(20, 160, 220),
        )
        rid_seq, tid_seq = await self._upload_report_and_vet_fixed(
            title="Alternating brightness flicker",
            category="flicker",
            is_mseq=True,
            fixed_in_rev="fix_seq_02",
            old_color=(240, 240, 240),
            ps5_color=(30, 110, 180),
        )
        _rid_open, _tid_open = await self._upload_report_and_vet_fixed(
            title="Still queued ticket",
            category="graphics",
            is_mseq=False,
            mark_fixed=False,
        )

        # Original files hashes before re-replay (must stay untouched!)
        orig_shot = (self.data_dir / "reports" / rid_gfx / "screenshot.png").read_bytes()
        orig_triage_replay = (self.data_dir / "triage" / rid_gfx / "replay.png").read_bytes()

        # Verify initial Processed list filters & summary count
        async with self.client.get(f"{self.admin_url}/admin/api/processed", headers=self.admin_headers) as r:
            self.assertEqual(r.status, 200)
            body = await r.json()
            self.assertEqual(body["filter"], "unbanked")
            self.assertEqual(body["summary"]["ai_processed_unbanked"], 2)
            self.assertEqual({t["ticket_id"] for t in body["tickets"]}, {tid_gfx, tid_seq})
        async with self.client.get(f"{self.admin_url}/admin/api/processed?filter=bogus", headers=self.admin_headers) as r:
            self.assertEqual(r.status, 400)

        # Unverified ticket cannot be promoted to Golden Bank (409)
        async with self.client.post(
            f"{self.admin_url}/admin/api/processed/{tid_gfx}/promote-golden",
            headers=self.admin_headers,
            json={"confirm_visual": True},
        ) as r:
            self.assertEqual(r.status, 409)

        # Connect WebSocket to observe queued -> running -> passed transitions
        ws_events: list[dict[str, Any]] = []
        ws = await self.client.ws_connect(f"{self.admin_url}/admin/ws", headers=self.admin_headers)
        hello = json.loads(await ws.receive_str())
        self.assertEqual(hello["type"], "hello")
        self.assertEqual(hello["data"]["ai_processed_unbanked"], 2)

        async def collect_ws_until(predicate, timeout_s: float = 10.0) -> None:
            deadline = asyncio.get_running_loop().time() + timeout_s
            while not predicate(ws_events):
                rem = deadline - asyncio.get_running_loop().time()
                self.assertGreater(rem, 0, f"Timed out waiting for WS events; saw: {ws_events}")
                msg = await asyncio.wait_for(ws.receive_str(), timeout=rem)
                ws_events.append(json.loads(msg))

        # Track concurrency & GPU-1 validation env during simultaneous /reverify requests
        active_now = 0
        max_active = 0
        seen_envs: list[dict[str, str]] = []
        concurrency_lock = threading.Lock()

        def clean_reverify_run(cmd, **kwargs):
            nonlocal active_now, max_active
            env = kwargs.get("env") or {}
            with concurrency_lock:
                active_now += 1
                max_active = max(max_active, active_now)
                seen_envs.append({
                    "MESA_VK_DEVICE_SELECT": env.get("MESA_VK_DEVICE_SELECT", ""),
                    "VK_LOADER_LAYERS_DISABLE": env.get("VK_LOADER_LAYERS_DISABLE", ""),
                    "VK_INSTANCE_LAYERS": env.get("VK_INSTANCE_LAYERS", ""),
                })
            try:
                time.sleep(0.15)
                dst = Path(cmd[cmd.index("--out") + 1])
                if "--seq" in cmd:
                    lines = ["replay: loaded_seq sample.mseq | frames=6"]
                    for i in range(6):
                        c = (30, min(255, 110 + i * 5), 180)
                        dst.with_name(f"replay_f{i:02d}.png").write_bytes(make_png_bytes(c))
                        lines.extend(replay_slot(i, 6))
                    dst.write_bytes(dst.with_name("replay_f05.png").read_bytes())
                    lines.append("replay: mseq_flicker frames=6 luma_range=0.25 even_odd=0.05 tMAE=0.10 alt_px=0")
                    lines.append(rendered_summary(6))
                    lines.append("gpu_scan: === SUMMARY nan_producers=0 inf_producers=0")
                    return subprocess.CompletedProcess(cmd, 0, "\n".join(lines))
                dst.write_bytes(make_png_bytes((20, 160, 220)))
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    "replay: loaded sample.mframe | f100 passes=2 draws=8 comps=0 copies=0 gmmu=1 pages=1 ubo=1 KiB\n"
                    f"{rendered_summary(1)}\n"
                    "gpu_scan: === SUMMARY nan_producers=0 inf_producers=0\n",
                )
            finally:
                with concurrency_lock:
                    active_now -= 1

        with patch("triage_worker.subprocess.run", clean_reverify_run), patch(
            "triage_worker.get_repo_git_rev", return_value="deadbeef"
        ):
            async with self.client.post(
                f"{self.admin_url}/admin/api/processed/{tid_gfx}/reverify", headers=self.admin_headers
            ) as r1:
                self.assertEqual(r1.status, 202)
            # Duplicate concurrent reverify on same ticket -> 409
            async with self.client.post(
                f"{self.admin_url}/admin/api/processed/{tid_gfx}/reverify", headers=self.admin_headers
            ) as r_dup:
                self.assertEqual(r_dup.status, 409)
            # Second different ticket queues behind ticket 1 (max_active stays 1)
            async with self.client.post(
                f"{self.admin_url}/admin/api/processed/{tid_seq}/reverify", headers=self.admin_headers
            ) as r2:
                self.assertEqual(r2.status, 202)

            await collect_ws_until(
                lambda evs: (
                    any(e.get("type") == "processed_updated" and e["data"].get("ticket_id") == tid_gfx and e["data"].get("verified_status") == "passed" for e in evs)
                    and any(e.get("type") == "processed_updated" and e["data"].get("ticket_id") == tid_seq and e["data"].get("verified_status") == "passed" for e in evs)
                )
            )

        self.assertEqual(max_active, 1, "Re-replay jobs must run strictly serialized (concurrency <= 1)")
        self.assertEqual(len(seen_envs), 2)
        for env_snap in seen_envs:
            self.assertEqual(env_snap["MESA_VK_DEVICE_SELECT"], "pci:0000:2e:00.0")
            self.assertEqual(env_snap["VK_LOADER_LAYERS_DISABLE"], "VK_LAYER_DUAL3080_offload")
            self.assertEqual(env_snap["VK_INSTANCE_LAYERS"], "VK_LAYER_KHRONOS_validation")

        gfx_states = [
            e["data"].get("verified_status")
            for e in ws_events
            if e.get("type") == "processed_updated" and e["data"].get("ticket_id") == tid_gfx and "verified_status" in e["data"]
        ]
        self.assertEqual(gfx_states, ["queued", "running", "passed"])

        # Original report & triage files must be 100% unmodified
        self.assertEqual((self.data_dir / "reports" / rid_gfx / "screenshot.png").read_bytes(), orig_shot)
        self.assertEqual((self.data_dir / "triage" / rid_gfx / "replay.png").read_bytes(), orig_triage_replay)

        # Inspect detailed processed payloads for both .mframe and .mseq
        async with self.client.get(f"{self.admin_url}/admin/api/processed/{tid_gfx}", headers=self.admin_headers) as r:
            self.assertEqual(r.status, 200)
            gfx_detail = (await r.json())["ticket"]
        self.assertEqual(gfx_detail["verified_status"], "passed")
        self.assertEqual(gfx_detail["verified_metrics"]["checkout_rev"], "deadbeef")
        self.assertEqual(gfx_detail["verified_rev"], "elf:" + gfx_detail["verified_metrics"]["replay_build_id"])
        self.assertEqual(gfx_detail["verified_metrics"]["replay_sha256"],
                         hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest())
        self.assertTrue(gfx_detail["can_promote"])
        self.assertGreater(gfx_detail["old_metrics"]["mae"], 50.0)
        self.assertEqual(gfx_detail["verified_metrics"]["mae"], 0.0)
        self.assertEqual(gfx_detail["verified_metrics"]["vuid_errors"], 0)
        self.assertEqual(gfx_detail["verified_metrics"]["nan_count"], 0)
        self.assertEqual(len(gfx_detail["frames"]), 1)
        self.assertTrue(gfx_detail["frames"][0]["new_replay_url"].endswith(f"/admin/media/processed/{tid_gfx}/replay.png"))
        self.assertTrue(gfx_detail["frames"][0]["old_vs_new_diff_url"].endswith(f"/admin/media/processed/{tid_gfx}/old_vs_new.png"))

        async with self.client.get(f"{self.admin_url}/admin/api/processed/{tid_seq}", headers=self.admin_headers) as r:
            self.assertEqual(r.status, 200)
            seq_detail = (await r.json())["ticket"]
        self.assertEqual(seq_detail["verified_status"], "passed")
        self.assertEqual(seq_detail["verified_metrics"]["frame_count"], 6)
        self.assertEqual(seq_detail["verified_metrics"]["alt_px"], 0)
        self.assertEqual(seq_detail["verified_metrics"]["tmae"], 0.1)
        self.assertEqual(seq_detail["verified_metrics"]["luma_range"], 0.25)
        self.assertEqual(seq_detail["verified_metrics"]["even_odd"], 0.05)
        self.assertEqual(len(seq_detail["frames"]), 6)

        # Canonical media serving + strict path-traversal & symlink-escape rejection
        async with self.client.get(f"{self.admin_url}/admin/media/processed/{tid_gfx}/replay.png", headers=self.admin_headers) as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(r.headers.get("Cache-Control"), "no-store")
        async with self.client.get(f"{self.admin_url}/admin/media/processed/{tid_gfx}/metrics.json", headers=self.admin_headers) as r:
            self.assertEqual(r.status, 200)
        for bad_media in (
            f"/admin/media/processed/{tid_gfx}/%2e%2e/hub.sqlite3",
            f"/admin/media/processed/{tid_gfx}/..%2fhub.sqlite3",
            f"/admin/media/processed/{tid_gfx}/../hub.sqlite3",
            "/admin/media/processed/BAD-ID/replay.png",
            f"/admin/media/processed/{tid_gfx}/notes.txt",
        ):
            async with self.client.get(f"{self.admin_url}{bad_media}", headers=self.admin_headers) as r:
                self.assertIn(r.status, (403, 404), f"Expected traversal block for {bad_media}, got {r.status}")

        escape_link = self.data_dir / "verified" / tid_gfx / "escape.png"
        escape_link.symlink_to(self.srv.db.db_path)
        async with self.client.get(f"{self.admin_url}/admin/media/processed/{tid_gfx}/escape.png", headers=self.admin_headers) as r:
            self.assertEqual(r.status, 403)
        escape_link.unlink()

        # Promotion gating: missing confirm_visual -> 400; invalid golden_id -> 400
        async with self.client.post(
            f"{self.admin_url}/admin/api/processed/{tid_gfx}/promote-golden",
            headers=self.admin_headers,
            json={"golden_id": "clean_gfx_01", "confirm_visual": False},
        ) as r:
            self.assertEqual(r.status, 400)
        async with self.client.post(
            f"{self.admin_url}/admin/api/processed/{tid_gfx}/promote-golden",
            headers=self.admin_headers,
            json={"golden_id": "../escape", "confirm_visual": True},
        ) as r:
            self.assertEqual(r.status, 400)

        # Promotion collision protection: existing unrelated Golden Bank entry must NEVER be overwritten
        existing_golden_dir = self.qa_dir / "mframe_bank" / "golden"
        existing_golden_dir.mkdir(parents=True, exist_ok=True)
        existing_sentinel = existing_golden_dir / "existing_gold.png"
        existing_sentinel.write_bytes(b"SENTINEL")
        async with self.client.post(
            f"{self.admin_url}/admin/api/processed/{tid_gfx}/promote-golden",
            headers=self.admin_headers,
            json={"golden_id": "existing_gold", "confirm_visual": True},
        ) as r:
            self.assertEqual(r.status, 409)
        self.assertEqual(existing_sentinel.read_bytes(), b"SENTINEL")

        # Promote verified clean ticket -> registers directly into active mframe_bank/{frames,golden,manifest.json}
        async with self.client.post(
            f"{self.admin_url}/admin/api/processed/{tid_gfx}/promote-golden",
            headers=self.admin_headers,
            json={"golden_id": "clean_gfx_01", "tags": ["graphics", "regression"], "confirm_visual": True},
        ) as r:
            self.assertEqual(r.status, 200)
            promo = await r.json()
        self.assertEqual(promo["golden_id"], "clean_gfx_01")
        self.assertEqual(promo["summary"]["ai_processed_unbanked"], 1)
        bank = self.qa_dir / "mframe_bank"
        self.assertTrue((bank / "frames" / "clean_gfx_01.mframe").is_file())
        self.assertTrue((bank / "golden" / "clean_gfx_01.png").is_file())
        self.assertTrue((bank / "golden" / "clean_gfx_01.meta.json").is_file())
        self.assertFalse((bank / "inbox" / "clean_gfx_01.inbox.json").exists())
        manifest = json.loads((bank / "manifest.json").read_text(encoding="utf-8"))
        self.assertIn("clean_gfx_01", manifest["entries"])
        entry = manifest["entries"]["clean_gfx_01"]
        self.assertEqual(entry["mframe"], "frames/clean_gfx_01.mframe")
        self.assertEqual(entry["golden_png"], "golden/clean_gfx_01.png")
        self.assertEqual(entry["meta"], "golden/clean_gfx_01.meta.json")
        self.assertEqual(entry["tags"], ["graphics", "regression"])
        self.assertEqual(entry["thresholds"]["expect_vuid_errors"], 0)
        self.assertEqual(entry["thresholds"]["expect_nan"], 0)
        meta_json = json.loads((bank / "golden" / "clean_gfx_01.meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta_json["source_ticket_id"], tid_gfx)
        self.assertEqual(meta_json["verified_rev"], gfx_detail["verified_rev"])
        self.assertEqual(meta_json["verification"]["checkout_rev"], "deadbeef")

        # Re-promoting already banked ticket -> 409
        async with self.client.post(
            f"{self.admin_url}/admin/api/processed/{tid_gfx}/promote-golden",
            headers=self.admin_headers,
            json={"golden_id": "clean_gfx_02", "confirm_visual": True},
        ) as r:
            self.assertEqual(r.status, 409)

        # Filter queries after banking tid_gfx
        async with self.client.get(f"{self.admin_url}/admin/api/processed?filter=banked", headers=self.admin_headers) as r:
            self.assertEqual([t["ticket_id"] for t in (await r.json())["tickets"]], [tid_gfx])
        async with self.client.get(f"{self.admin_url}/admin/api/processed?filter=unbanked", headers=self.admin_headers) as r:
            self.assertEqual([t["ticket_id"] for t in (await r.json())["tickets"]], [tid_seq])
        async with self.client.get(f"{self.admin_url}/admin/api/processed?filter=verified", headers=self.admin_headers) as r:
            self.assertEqual({t["ticket_id"] for t in (await r.json())["tickets"]}, {tid_gfx, tid_seq})

        # Safe source-report deletion MUST preserve the promoted Golden Bank copy!
        async with self.client.get(
            f"{self.admin_url}/admin/api/reports/{rid_gfx}/delete-preview", headers=self.admin_headers
        ) as r:
            self.assertEqual(r.status, 200)
            prev = (await r.json())["preview"]
            self.assertTrue(prev["golden_preserved"])
            self.assertEqual(prev["blockers"], [])
        async with self.client.delete(
            f"{self.admin_url}/admin/api/reports/{rid_gfx}",
            headers=self.admin_headers,
            json={"confirm_id": rid_gfx, "revision": prev["revision"]},
        ) as r:
            self.assertEqual(r.status, 200)
            self.assertTrue((await r.json())["deleted"])
        self.assertFalse((self.data_dir / "verified" / tid_gfx).exists())
        self.assertTrue((bank / "frames" / "clean_gfx_01.mframe").is_file())
        self.assertTrue((bank / "golden" / "clean_gfx_01.png").is_file())
        self.assertTrue((bank / "golden" / "clean_gfx_01.meta.json").is_file())

        # Archive the remaining ticket -> leaves unbanked, appears in archived, never pollutes Golden Bank
        async with self.client.post(
            f"{self.admin_url}/admin/api/processed/{tid_seq}/archive",
            headers=self.admin_headers,
            json={"note": "Original PS5 screenshot had flicker artifact"},
        ) as r:
            self.assertEqual(r.status, 200)
            arch = await r.json()
        self.assertEqual(arch["summary"]["ai_processed_unbanked"], 0)
        self.assertEqual(arch["ticket"]["archive_note"], "Original PS5 screenshot had flicker artifact")
        async with self.client.get(f"{self.admin_url}/admin/api/processed?filter=unbanked", headers=self.admin_headers) as r:
            self.assertEqual((await r.json())["tickets"], [])
        async with self.client.get(f"{self.admin_url}/admin/api/processed?filter=archived", headers=self.admin_headers) as r:
            self.assertEqual([t["ticket_id"] for t in (await r.json())["tickets"]], [tid_seq])

        await ws.close()

    async def test_03_reverify_rejects_vuid_nan_and_low_ram(self) -> None:
        _rid, tid = await self._upload_report_and_vet_fixed(
            title="VUID and NaN gate check",
            category="graphics",
            is_mseq=False,
            fixed_in_rev="fix_bad_01",
        )

        # 1. VUID error fails verification and strictly blocks promotion
        def vuid_run(cmd, **kwargs):
            dst = Path(cmd[cmd.index("--out") + 1])
            dst.write_bytes(make_png_bytes((20, 160, 220)))
            return subprocess.CompletedProcess(
                cmd,
                0,
                "replay: loaded sample.mframe | f100 passes=1 draws=1 comps=0 copies=0 gmmu=1 pages=1 ubo=1 KiB\n"
                f"{rendered_summary(1)}\n"
                "Validation Error: [ VUID-VkGraphicsPipelineCreateInfo-None-00001 ] bad state\n"
                "gpu_scan: === SUMMARY nan_producers=0 inf_producers=0\n",
            )

        with patch("triage_worker.subprocess.run", vuid_run), patch(
            "triage_worker.get_repo_git_rev", return_value="vuidrev1"
        ):
            async with self.client.post(
                f"{self.admin_url}/admin/api/processed/{tid}/reverify", headers=self.admin_headers
            ) as r:
                self.assertEqual(r.status, 202)
            for _ in range(50):
                t = self.srv.db.get_ai_ticket(tid)
                if t and t["verified_status"] in ("passed", "failed"):
                    break
                await asyncio.sleep(0.05)

        detail = self.srv.db.get_processed_ticket(tid)
        assert detail is not None
        self.assertEqual(detail["verified_status"], "failed")
        self.assertEqual(detail["verified_metrics"]["vuid_errors"], 1)
        self.assertFalse(detail["can_promote"])
        async with self.client.post(
            f"{self.admin_url}/admin/api/processed/{tid}/promote-golden",
            headers=self.admin_headers,
            json={"confirm_visual": True},
        ) as r:
            self.assertEqual(r.status, 409)

        # 2. NaN producer also fails verification and blocks promotion
        def nan_run(cmd, **kwargs):
            dst = Path(cmd[cmd.index("--out") + 1])
            dst.write_bytes(make_png_bytes((20, 160, 220)))
            return subprocess.CompletedProcess(
                cmd,
                0,
                "replay: loaded sample.mframe | f100 passes=1 draws=1 comps=0 copies=0 gmmu=1 pages=1 ubo=1 KiB\n"
                f"{rendered_summary(1)}\n"
                "gpu_scan: === SUMMARY nan_producers=2 inf_producers=0\n",
            )

        with patch("triage_worker.subprocess.run", nan_run), patch(
            "triage_worker.get_repo_git_rev", return_value="nanrev02"
        ):
            async with self.client.post(
                f"{self.admin_url}/admin/api/processed/{tid}/reverify", headers=self.admin_headers
            ) as r:
                self.assertEqual(r.status, 202)
            for _ in range(50):
                t = self.srv.db.get_ai_ticket(tid)
                if t and t["verified_status"] in ("passed", "failed"):
                    break
                await asyncio.sleep(0.05)

        detail2 = self.srv.db.get_processed_ticket(tid)
        assert detail2 is not None
        self.assertEqual(detail2["verified_status"], "failed")
        self.assertEqual(detail2["verified_metrics"]["nan_count"], 2)
        self.assertFalse(detail2["can_promote"])

        # 3. Low RAM check fails without invoking replay subprocess
        self.cfg.reverify_min_mem_mib = 999999999
        called = False

        def should_not_run(cmd, **kwargs):
            nonlocal called
            called = True
            return subprocess.CompletedProcess(cmd, 0, "")

        with patch("triage_worker.subprocess.run", should_not_run), patch(
            "triage_worker.get_repo_git_rev", return_value="ramrev03"
        ), patch("triage_worker._wait_for_ram", return_value=False):
            async with self.client.post(
                f"{self.admin_url}/admin/api/processed/{tid}/reverify", headers=self.admin_headers
            ) as r:
                self.assertEqual(r.status, 202)
            for _ in range(50):
                t = self.srv.db.get_ai_ticket(tid)
                if t and t["verified_status"] in ("passed", "failed"):
                    break
                await asyncio.sleep(0.05)

        self.assertFalse(called)
        detail3 = self.srv.db.get_processed_ticket(tid)
        assert detail3 is not None
        self.assertEqual(detail3["verified_status"], "failed")
        self.assertIn("RAM", detail3["verified_error"])

    async def test_04_reverify_single_pass_digest_and_persistent_shader_cache(self) -> None:
        from db import decompress_zstd_capped

        # 1. Single-pass SHA-256 verification inside decompress_zstd_capped
        raw = b"MFRM0001" + b"Mariachii" * 128
        comp = zstd_compress(raw)
        src = self.root / "sample.mframe.zst"
        dst = self.root / "sample.mframe"
        src.write_bytes(comp)
        good_sha = hashlib.sha256(comp).hexdigest()
        written = decompress_zstd_capped(src, dst, len(raw) + 64, expected_sha256=good_sha)
        self.assertEqual(written, len(raw))
        self.assertEqual(dst.read_bytes(), raw)
        dst.unlink()
        with self.assertRaisesRegex(ValueError, "digest changed"):
            decompress_zstd_capped(src, dst, len(raw) + 64, expected_sha256="0" * 64)
        self.assertFalse(dst.exists())

        # 2. Persistent shader cache survives across re-replays & differs from throwaway TMPDIR
        _rid, tid = await self._upload_report_and_vet_fixed(
            title="Persistent shader cache check",
            category="graphics",
            is_mseq=False,
            fixed_in_rev="fix_cache",
        )
        seen_caches: list[tuple[str, str, str, str]] = []

        def cache_check_run(cmd, **kwargs):
            env = kwargs.get("env") or {}
            seen_caches.append((
                env.get("TMPDIR", ""),
                env.get("MESA_SHADER_CACHE_DIR", ""),
                env.get("XDG_CACHE_HOME", ""),
                env.get("__GL_SHADER_DISK_CACHE_PATH", ""),
            ))
            dst_png = Path(cmd[cmd.index("--out") + 1])
            dst_png.write_bytes(make_png_bytes((20, 160, 220)))
            return subprocess.CompletedProcess(
                cmd,
                0,
                "replay: loaded sample.mframe | f100 passes=1 draws=1 comps=0 copies=0 gmmu=1 pages=1 ubo=1 KiB\n"
                f"{rendered_summary(1)}\n"
                "gpu_scan: === SUMMARY nan_producers=0 inf_producers=0\n",
            )

        with patch("triage_worker.subprocess.run", cache_check_run), patch(
            "triage_worker.get_repo_git_rev", return_value="cacherev"
        ):
            for _ in range(2):
                async with self.client.post(
                    f"{self.admin_url}/admin/api/processed/{tid}/reverify", headers=self.admin_headers
                ) as r:
                    self.assertEqual(r.status, 202)
                for _ in range(50):
                    t = self.srv.db.get_ai_ticket(tid)
                    if t and t["verified_status"] in ("passed", "failed") and len(seen_caches) >= 1:
                        break
                    await asyncio.sleep(0.05)
                while tid in self.srv.runtime.reverify_tasks:
                    await asyncio.sleep(0.02)

        self.assertEqual(len(seen_caches), 2)
        tmp1, mesa1, xdg1, gl1 = seen_caches[0]
        tmp2, mesa2, xdg2, gl2 = seen_caches[1]
        self.assertNotEqual(tmp1, tmp2)
        self.assertNotEqual(tmp1, mesa1)
        self.assertEqual(mesa1, xdg1)
        self.assertEqual(mesa1, gl1)
        self.assertEqual(mesa1, mesa2)
        self.assertTrue(Path(mesa1).is_dir())

        # 3. Direct active Golden Bank promotion for a 6-frame .mseq ticket
        _rid_s, tid_s = await self._upload_report_and_vet_fixed(
            title="Active mseq golden check",
            category="flicker",
            is_mseq=True,
            fixed_in_rev="fix_mseq_99",
        )

        def seq_pass_run(cmd, **kwargs):
            dst = Path(cmd[cmd.index("--out") + 1])
            lines = ["replay: loaded_seq sample.mseq | frames=6"]
            for i in range(6):
                dst.with_name(f"replay_f{i:02d}.png").write_bytes(make_png_bytes((20 + i * 10, 160, 220)))
                lines.extend(replay_slot(i, 6))
            dst.write_bytes(dst.with_name("replay_f05.png").read_bytes())
            lines.append("replay: mseq_flicker frames=6 luma_range=0.4 even_odd=0.1 tMAE=1.2 alt_px=12")
            lines.append(rendered_summary(6))
            lines.append("gpu_scan: === SUMMARY nan_producers=0 inf_producers=0")
            return subprocess.CompletedProcess(cmd, 0, "\n".join(lines))

        with patch("triage_worker.subprocess.run", seq_pass_run), patch(
            "triage_worker.get_repo_git_rev", return_value="mseqrev"
        ):
            async with self.client.post(
                f"{self.admin_url}/admin/api/processed/{tid_s}/reverify", headers=self.admin_headers
            ) as r:
                self.assertEqual(r.status, 202)
            while tid_s in self.srv.runtime.reverify_tasks:
                await asyncio.sleep(0.03)

        async with self.client.post(
            f"{self.admin_url}/admin/api/processed/{tid_s}/promote-golden",
            headers=self.admin_headers,
            json={"golden_id": "clean_mseq_01", "tags": ["flicker"], "confirm_visual": True},
        ) as r:
            self.assertEqual(r.status, 200)
        bank = self.qa_dir / "mframe_bank"
        manifest = json.loads((bank / "manifest.json").read_text(encoding="utf-8"))
        ent = manifest["entries"]["clean_mseq_01"]
        self.assertTrue(ent["is_mseq"])
        self.assertEqual(ent["mframe"], "frames/clean_mseq_01.mseq")
        self.assertEqual(len(ent["seq_goldens"]), 6)
        self.assertIn("mseq", ent["tags"])
        self.assertEqual(ent["thresholds"]["max_seq_alt_px"], 44)  # max(12*2, 12+32)
        for rel_g in ent["seq_goldens"]:
            self.assertTrue((bank / rel_g).is_file())
        # Primary golden/<id>.png for .mseq must match the LAST frame (f05), matching mariachii-replay --seq
        self.assertEqual(
            (bank / ent["golden_png"]).read_bytes(),
            (bank / ent["seq_goldens"][-1]).read_bytes(),
        )

    def _git_history(self):
        repo = self.root / "history"
        repo.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_CONFIG_GLOBAL"] = os.devnull

        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(repo), "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", *args],
                text=True, env=env,
            ).strip()

        def commit(label):
            git("commit", "--allow-empty", "-qm", label)
            return git("rev-parse", "--short=12", "HEAD")

        git("init", "-q", "--template=", "--initial-branch=primary")
        old = commit("first")
        minimum = commit("second")
        new = commit("third")
        git("checkout", "-q", "-b", "sibling", old)
        sibling = commit("sibling")
        self.cfg.repo_root = repo
        return repo, old, minimum, new, sibling

    async def test_git_comparison_failures_are_retryable(self) -> None:
        repo, _, minimum, new, sibling = self._git_history()
        self.srv.db.set_min_git_rev(minimum)
        cache = self.srv.runtime.rev_ancestry_cache
        run = subprocess.run

        async def handshake(client):
            async with self.client.post(
                f"{self.ingest_url}/v1/handshake", headers=self.tester_headers, json={"git_rev": client},
            ) as response:
                return response.status, await response.json()

        for command, fault in (("merge-base", 128), ("merge-base", -9), ("merge-base", 2),
                               ("rev-parse", 128), ("merge-base", "timeout"), ("rev-parse", "missing")):
            with self.subTest(command=command, fault=fault):
                cache.clear()

                def unavailable(cmd, **kwargs):
                    if command not in cmd:
                        return run(cmd, **kwargs)
                    if fault == "timeout":
                        raise subprocess.TimeoutExpired(cmd, 3)
                    if fault == "missing":
                        raise FileNotFoundError()
                    return subprocess.CompletedProcess(cmd, fault, "", "")

                with patch("server.subprocess.run", unavailable):
                    status, error = await handshake(new)
                self.assertEqual(status, 503)
                self.assertEqual(error["error"], "revision_check_unavailable")
                self.assertTrue(error["retryable"])
                self.assertNotIn((minimum, new), cache)
                self.assertEqual((await handshake(new))[0], 200)
                self.assertIs(cache[(minimum, new)], True)

        status, error = await handshake(sibling)
        self.assertEqual(status, 426)
        self.assertEqual(error["error"], "outdated_build")
        self.assertIs(cache[(minimum, sibling)], False)
        with patch("server.subprocess.run", side_effect=AssertionError("cache miss")):
            self.assertIs(is_git_rev_allowed(new, minimum, repo, cache), True)
            self.assertIs(is_git_rev_allowed(sibling, minimum, repo, cache), False)

        # A packaged Hub without Git history can only certify an exact match.
        cache.clear()
        self.cfg.repo_root = self.root
        self.assertEqual((await handshake(minimum))[0], 200)
        self.assertEqual((await handshake(new))[0], 503)
        self.assertFalse(cache)
        self.cfg.repo_root = repo
        self.assertEqual((await handshake(new))[0], 200)

    async def test_min_git_rev_allows_ancestors_and_newer_commits(self) -> None:
        repo, rev_old, rev_min, rev_new, sibling = self._git_history()
        unknown_hex = "0000000deadbeef"

        # Unit checks on is_git_rev_allowed, including non-caching of unresolved SHAs.
        cache: dict[tuple[str, str], bool] = {}
        self.assertTrue(is_git_rev_allowed("", "", repo, cache))
        self.assertFalse(is_git_rev_allowed("", rev_min, repo, cache))
        self.assertTrue(is_git_rev_allowed(rev_min, rev_min, repo, cache))
        self.assertTrue(is_git_rev_allowed(rev_min[:7], rev_min, repo, cache))
        self.assertTrue(is_git_rev_allowed(f"{rev_min}-dirty", rev_min, repo, cache))
        self.assertTrue(is_git_rev_allowed(rev_new, rev_min, repo, cache))
        self.assertTrue(is_git_rev_allowed(f"{rev_new}-dirty", rev_min, repo, cache))
        self.assertIs(is_git_rev_allowed(rev_old, rev_min, repo, cache), False)
        self.assertIs(is_git_rev_allowed(sibling, rev_min, repo, cache), False)
        self.assertFalse(is_git_rev_allowed(unknown_hex, rev_min, repo, cache))
        self.assertNotIn((rev_min.lower(), unknown_hex), cache)
        self.assertIn((rev_min.lower(), rev_new.lower()), cache)
        self.assertIn((rev_min.lower(), rev_old.lower()), cache)
        # Synthetic non-hex revs still fall back to exact match.
        self.assertFalse(is_git_rev_allowed("rev001", "rev002", repo, cache))
        self.assertTrue(is_git_rev_allowed("rev002", "rev002", repo, cache))

        # End-to-end handshake checks against live DualHubServer.
        admin = self.admin_headers
        async with self.client.post(
            f"{self.admin_url}/admin/api/testers",
            headers=admin,
            json={"name": "tester-ancestry"},
        ) as r:
            self.assertEqual(r.status, 200)
            tkey = (await r.json())["tester"]["tester_key"]

        async with self.client.post(
            f"{self.admin_url}/admin/api/settings",
            headers=admin,
            json={"min_git_rev": rev_min},
        ) as r:
            self.assertEqual(r.status, 200)

        headers = {
            "Authorization": f"Bearer {tkey}",
            "X-Mariachii-Hardware-Id": "b" * 64,
        }
        cases = [
            (rev_min, 200),
            (rev_min[:7], 200),
            (f"{rev_min}-dirty", 200),
            (rev_new, 200),
            (f"{rev_new}-dirty", 200),
            (rev_old, 426),
            (sibling, 426),
            (unknown_hex, 426),
        ]
        for client_rev, expected_status in cases:
            async with self.client.post(
                f"{self.ingest_url}/v1/handshake",
                headers=headers,
                json={"tester_key": tkey, "git_rev": client_rev, "ps5_model": "PS5 Pro"},
            ) as r:
                self.assertEqual(r.status, expected_status, f"rev={client_rev}")
                body = await r.json()
                if expected_status == 426:
                    self.assertEqual(body["error"], "outdated_build")
                    self.assertEqual(body["required_rev"], rev_min)

    def test_build_gpu1_env_ssbo_pool_default_and_override(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MARIACHII_SSBO_POOL_MIB", None)
            env_default = build_gpu1_env()
            self.assertEqual(env_default["MARIACHII_SSBO_POOL_MIB"], "1024")
        with patch.dict(os.environ, {"MARIACHII_SSBO_POOL_MIB": "1536"}, clear=False):
            env_override = build_gpu1_env()
            self.assertEqual(env_override["MARIACHII_SSBO_POOL_MIB"], "1536")
