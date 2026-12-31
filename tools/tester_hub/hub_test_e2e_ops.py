# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Storage error, recovery, deletion, audio/flicker, and hardware-binding E2E tests."""

from __future__ import annotations

try:
    from . import hub_test_support as _sup
except ImportError:
    import hub_test_support as _sup

globals().update({k: v for k, v in vars(_sup).items() if not k.startswith("__")})


class TesterHubE2EOpsMixin:
    async def test_15_storage_error_before_commit_leaves_no_orphan(self) -> None:
        tester = await self._mint_tester("short-write")
        headers = self._tester_headers(tester)
        for kind in ("report", "crash"):
            folder = "reports" if kind == "report" else "crashes"
            for attempt in range(2):
                form = aiohttp.FormData()
                info = {"incident_id": ("2" if kind == "report" else "3") * 64}
                if kind == "report":
                    info.update(category="audio_input_softlock", payload_type="none")
                    form.add_field("screenshot", make_png_bytes((2, 3, 4)), filename="frame.png")
                else:
                    data = make_minimal_mcrash_bytes()
                    info.update(kind="mcrash", sha256=hashlib.sha256(data).hexdigest())
                    form.add_field("bundle", data, filename="synthetic.mcrash")
                form.add_field("meta", json.dumps(info), content_type="application/json")
                create = getattr(self.srv.db, f"create_{kind}")
                failure = None if attempt else sqlite3.OperationalError("test full disk")
                with patch.object(self.srv.db, f"create_{kind}", wraps=create, side_effect=failure):
                    async with self.client.post(f"{self.ingest_url}/v1/{folder}", headers=headers, data=form) as r:
                        self.assertEqual(r.status, 200 if attempt else 507)
                self.assertEqual(len(list((self.data_dir / folder).iterdir())), attempt)

    def test_16_mount_required_before_creating_storage(self) -> None:
        missing = self.root / "missing-volume"
        data = missing / "data"
        with patch.dict(os.environ, {"TESTER_HUB_REQUIRED_MOUNT": str(missing)}, clear=True):
            with self.assertRaises(OSError):
                HubConfig.from_env()
            with self.assertRaises(OSError):
                HubConfig.from_env(str(data))
            self.assertFalse(missing.exists())
            missing.mkdir()
            with self.assertRaises(OSError):
                HubConfig.from_env(str(data))
            self.assertFalse(data.exists())
        # A valid parent is insufficient if the DB or any output subtree disappears.
        for path in (self.srv.db.db_path, self.data_dir / "tmp_chunks", self.data_dir / "reports",
                     self.data_dir / "crashes", self.data_dir / "triage"):
            other = path.with_suffix(".offline")
            path.rename(other)
            try:
                with self.assertRaises(OSError):
                    self.srv.db.list_reports()
                self.assertFalse(path.exists())
            finally:
                other.rename(path)

    async def test_17_stalled_body_does_not_block_another_submission(self) -> None:
        slow = await self._mint_tester("slow")
        fast = await self._mint_tester("fast")
        headers = self._tester_headers(fast)
        from server import _read_part_capped
        reading = asyncio.Event()

        async def started(*args):
            reading.set()
            return await _read_part_capped(*args)

        reader, writer = await asyncio.open_connection("127.0.0.1", self.srv.ingest_port)
        try:
            with patch("server.UPLOAD_TIMEOUT", 1.2, create=True), patch("server._read_part_capped", started):
                writer.write(("POST /v1/reports HTTP/1.1\r\nHost: localhost\r\n"
                              f"Authorization: Bearer {slow['tester_key']}\r\n"
                              f"X-Mariachii-Hardware-Id: {slow['hardware_id']}\r\nContent-Length: 450\r\n"
                              "Content-Type: multipart/form-data; boundary=form\r\n\r\n"
                              "--form\r\nContent-Disposition: form-data; name=\"meta\"\r\n\r\n{").encode())
                await writer.drain()
                await asyncio.wait_for(reading.wait(), 2)
                form = aiohttp.FormData()
                form.add_field("meta", json.dumps({"category": "audio_input_softlock", "payload_type": "none"}),
                               content_type="application/json")
                async with asyncio.timeout(0.8):
                    async with self.client.post(f"{self.ingest_url}/v1/reports", headers=headers, data=form) as r:
                        self.assertEqual(r.status, 200)
                self.assertIn(b" 408 ", await asyncio.wait_for(reader.readline(), 3))
                self.assertEqual(len(self.srv.db.list_reports()), 1)
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_18_cannot_strip_an_open_receipt(self) -> None:
        tester = await self._mint_tester("smaller-retry")
        headers = self._tester_headers(tester)
        url = f"{self.ingest_url}/v1/reports"
        shot = make_png_bytes((32, 4, 8))
        blob = zstd_compress(b"data")
        sha = hashlib.sha256(blob).hexdigest()

        async def submit(smaller, key, status=200, present=14):
            capture = {"native_frame_ids": [] if smaller else ["14"], "native_frames": 0 if smaller else 1,
                       "requested_frames": 0 if smaller else 1, "requested_payload": "none" if smaller else "mframe",
                       "diagnostics_only": smaller, "paused_fallback": False, "capture_error": "", "symptom": ""}
            meta = {"category": "graphics", "incident_id": key * 64, "payload_type": capture["requested_payload"],
                    "payload_sha256": "" if smaller else hashlib.sha256(b"data").hexdigest(),
                    "compressed_size": 0 if smaller else len(blob), "uncompressed_size": 0 if smaller else 4,
                    "diagnostics": {"capture": capture, "present": present}}
            if not smaller and key != "b":
                meta["diagnostics"]["replay_source_ids"] = ["14"]
            form = aiohttp.FormData()
            wire = json.dumps(meta, indent=2).encode()
            form.add_field("meta", wire.decode(), content_type="application/json")
            if not smaller:
                form.add_field("screenshot", shot, filename="shot.png", content_type="image/png")
            async with self.client.post(url, headers=headers, data=form) as r:
                self.assertEqual(r.status, status)
                result = await r.json()
                if status == 200:
                    report = self.srv.db.get_report(result["report_id"])
                    stored = report["diagnostics"]["receipt"]
                    self.assertEqual(stored.get("meta"), {"bytes": len(wire), "sha256": hashlib.sha256(wire).hexdigest()})
                return result

        for key in ("a", "b", "c"):
            rid = (await submit(False, key))["report_id"]
            async with self.client.post(f"{url}/{rid}/chunk/0",
                                        headers={**headers, "X-Chunk-Sha256": sha}, data=blob) as r:
                self.assertEqual(r.status, 200)
            if key == "b":
                async with self.client.post(f"{url}/{rid}/pause", headers=headers) as r:
                    self.assertEqual(r.status, 200)
            if key == "c":
                complete = {"compressed_sha256": sha, "compressed_size": len(blob),
                            "uncompressed_size": 4, "total_chunks": 1, "payload_type": "mframe"}
                async with self.client.post(f"{url}/{rid}/complete", headers=headers, json=complete) as r:
                    self.assertEqual(r.status, 200)
                before = self.srv.db.get_report(rid)
                await submit(True, key, 409)
                self.assertEqual(before, self.srv.db.get_report(rid))
                continue
            await submit(True, key, 409, present=93)
            before = self.srv.db.get_report(rid)
            await submit(True, key, 409)
            self.assertEqual(before, self.srv.db.get_report(rid))
            response = await submit(False, key)
            self.assertEqual(response["report_id"], rid)
            self.assertFalse(response["uploaded"])
            report = self.srv.db.get_report(rid)
            self.assertEqual((report["status"], report["payload_type"]), ("receiving", "mframe"))
            self.assertEqual((self.data_dir / report["screenshot_relpath"]).read_bytes(), shot)
            self.assertEqual(len(report["chunks"]), int(key == "a"))
            (self.data_dir / report["screenshot_relpath"]).write_bytes(b"changed")
            await submit(False, key, 409)
        self.assertEqual(len(self.srv.db.list_reports()), 3)

    async def test_19_private_replay_staging_and_cleanup(self) -> None:
        import uuid
        tester = await self._mint_tester("worker")
        db = self.srv.db
        raw = b"synthetic frame"
        data = zstd_compress(raw)

        def replay(cmd, **kwargs):
            Path(cmd[cmd.index("--out") + 1]).write_bytes(make_png_bytes((21, 65, 0)))
            load = "replay: loaded synthetic | f17 passes=1 draws=1 comps=0 copies=0 gmmu=1 pages=1 ubo=1 KiB"
            return subprocess.CompletedProcess(cmd, 0, load + "\n" + rendered_summary(1))

        for fault in ("volume_full", "quota", "oversize", "publication"):
            rid = str(uuid.uuid4())
            payload = self.data_dir / "reports" / rid / "payload.mframe.zst"
            payload.parent.mkdir()
            payload.write_bytes(data)
            db.create_report(report_id=rid, tester_id=tester["id"], tester_name="sender", category="graphics",
                             title="", program_id="", notes="", git_rev="", ps5_model="", sim_fat_slim=False,
                             payload_type="mframe", screenshot_relpath="", burst_relpaths=[], diagnostics={}, disk_bytes=0)
            db.complete_report(report_id=rid, payload_type="mframe", payload_relpath=str(payload.relative_to(self.data_dir)),
                               compressed_sha256=hashlib.sha256(data).hexdigest(), compressed_size=len(data),
                               uncompressed_size=len(raw) - int(fault == "oversize"), total_chunks=1,
                               disk_bytes_delta=len(data))
            finish = db.finish_report_triage

            def store_result(**result):
                if fault == "publication" and result["triage_status"] in ("done", "partial"):
                    raise OSError("Storage lost during publication")
                finish(**result)

            with patch("triage_worker.subprocess.run", side_effect=replay) as execute, \
                    patch("db.shutil.disk_usage") as space, patch.object(db, "finish_report_triage", store_result), \
                    patch.object(db, "max_bytes", 1024 if fault == "quota" else 50 << 30):
                space.return_value.free = 0 if fault == "volume_full" else 2 << 30
                result = process_available_jobs(db, replay_bin=Path(sys.executable),
                                                lock_path=self.root / "worker.lock", min_mem_mib=0)
            self.assertEqual(result[0]["status"], "failed", fault)
            self.assertEqual(execute.call_count, int(fault == "publication"), fault)
            self.assertEqual(db.get_report(rid)["triage_status"], "failed")
            self.assertEqual(payload.read_bytes(), data)
            self.assertEqual(list((self.data_dir / "tmp_chunks").iterdir()), [])
            self.assertFalse((self.data_dir / "triage" / rid).exists())

    async def test_20_recover_published_replay_after_worker_exit(self) -> None:
        import uuid
        from db import TesterHubDB
        tester = await self._mint_tester("restart")
        image = make_png_bytes((17, 23, 29))
        raw = b"synthetic frame"
        packed = zstd_compress(raw)
        # Exit only the disposable worker, without unwinding its context managers.
        child = """
import os, sys
from pathlib import Path
from unittest.mock import patch
from db import TesterHubDB
from triage_worker import process_available_jobs
from subprocess import CompletedProcess
db = TesterHubDB(Path(sys.argv[1]))
def replay(cmd, **kwargs):
    Path(cmd[cmd.index("--out") + 1]).write_bytes(Path(sys.argv[2]).read_bytes())
    return CompletedProcess(cmd, 0, "replay: loaded synthetic | f17 passes=1 draws=1 "
                                   "comps=0 copies=0 gmmu=1 pages=1 ubo=1 KiB\\n" + sys.argv[4])
def interrupt(**result):
    assert result["triage_status"] == "done"
    os._exit(77)
if sys.argv[3] == "pre":
    Path.rename = lambda self, target: os._exit(76)
with patch("triage_worker.subprocess.run", replay), patch.object(db, "finish_report_triage", interrupt):
    process_available_jobs(db, replay_bin=Path(sys.executable), min_mem_mib=0,
                           lock_path=db.data_dir / "worker.lock", max_jobs=1)
"""
        for fault in ("none", "pre", "altered", "replaced", "unexpected", "link", "input", "payload"):
            db = TesterHubDB(self.data_dir)
            rid = str(uuid.uuid4())
            folder = self.data_dir / "reports" / rid
            folder.mkdir()
            payload = folder / "payload.mframe.zst"
            shot = folder / "screenshot.png"
            payload.write_bytes(packed)
            shot.write_bytes(image)
            db.create_report(report_id=rid, tester_id=tester["id"], tester_name="sender", category="graphics",
                             title="", program_id="", notes="", git_rev="", ps5_model="", sim_fat_slim=False,
                             payload_type="mframe", screenshot_relpath=str(shot.relative_to(self.data_dir)),
                             burst_relpaths=[], diagnostics={"capture": {"native_frame_ids": ["17"]}},
                             disk_bytes=len(image))
            db.complete_report(report_id=rid, payload_type="mframe", payload_relpath=str(payload.relative_to(self.data_dir)),
                               compressed_sha256=hashlib.sha256(packed).hexdigest(), compressed_size=len(packed),
                               uncompressed_size=len(raw), total_chunks=1, disk_bytes_delta=len(packed))
            proc = subprocess.run([sys.executable, "-B", "-c", child, str(self.data_dir), str(shot), fault,
                                   rendered_summary(1)],
                                  cwd=THIS_DIR, capture_output=True, timeout=20)
            self.assertEqual(proc.returncode, 76 if fault == "pre" else 77, proc.stderr)
            self.assertEqual(db.get_report(rid)["triage_status"], "running")
            final = self.data_dir / "triage" / rid
            published = self.data_dir / "tmp_chunks" / db.pending_replay(rid)["staging"] if fault == "pre" else final
            replay = published / "replay.png"
            self.assertEqual(replay.read_bytes(), image)
            if fault == "altered":
                replay.write_bytes(image[:-1] + bytes([image[-1] ^ 1]))
            elif fault == "replaced":
                published.rename(self.root / "moved")
                shutil.copytree(self.root / "moved", published)
            elif fault == "unexpected":
                (published / "unrelated").write_bytes(b"keep")
            elif fault == "link":
                replay.unlink()
                replay.symlink_to(shot)
            elif fault == "input":
                shot.write_bytes(make_png_bytes((3, 4, 5)))
            elif fault == "payload":
                payload.write_bytes(packed[:-1] + bytes([packed[-1] ^ 1]))

            def contents(output):
                return {p.name: (p.lstat().st_ino, p.read_bytes()) for d in (output, folder) for p in d.iterdir()}

            original = contents(published)
            restarted = TesterHubDB(self.data_dir)
            self.assertEqual(restarted.requeue_orphaned_triage(), 1)

            def rerun(cmd, **kwargs):
                Path(cmd[cmd.index("--out") + 1]).write_bytes(image)
                return subprocess.CompletedProcess(cmd, 0, "replay: rendered")

            with patch("triage_worker.subprocess.run", side_effect=rerun) as execute:
                process_available_jobs(restarted, replay_bin=Path(sys.executable), min_mem_mib=0,
                                       lock_path=self.data_dir / "worker.lock")
            fresh = TesterHubDB(self.data_dir)
            self.assertEqual(fresh.requeue_orphaned_triage(), 0)
            self.assertIsNone(fresh.claim_next_triage_job())
            self.assertIsNone(fresh.pending_replay(rid))
            report = fresh.get_report(rid)
            valid = fault in ("none", "pre")
            self.assertEqual(report["triage_status"], "done" if valid else "failed", fault)
            execute.assert_not_called()
            self.assertEqual(report["evidence"]["compared_frames"], int(valid))
            delta = sum(p.stat().st_size for p in final.iterdir()) if valid else 0
            self.assertEqual(report["disk_bytes"], len(image) + len(packed) + delta)
            self.assertEqual(contents(final), original)
            self.assertEqual(list((self.data_dir / "tmp_chunks").iterdir()), [])


    async def test_22_private_statistics_lifetime_and_play_window(self) -> None:
        from db import TesterHubDB

        path = "/admin/api/statistics"
        for host, code in ((self.ingest_url, 404), (self.admin_url, 401)):
            async with self.client.get(host + path) as r:
                self.assertEqual(r.status, code)
        first = await self._mint_tester("same name")
        second = await self._mint_tester("same name")
        legacy = await self._mint_tester("old")
        admin = await self._admin_headers()
        headers = self._tester_headers(first)

        async def statistics():
            async with self.client.get(self.admin_url + path, headers=admin) as r:
                self.assertEqual(r.status, 200)
                response = await r.json()
                self.assertTrue(response["ok"])
                rows = response["testers"]
                self.assertEqual(len(rows), 3)
                for row in rows:
                    self.assertEqual(set(row), {"id", "name", "revoked", "tracking_since",
                        "tracking_limited", "active_ms", "reports", "reports_total", "crashes",
                        "crashes_total", "interruptions", "interruptions_total"})
                return {row["id"]:row for row in rows}

        async def ping(tester, sid, value, state="playing", expected=200):
            auth = self._tester_headers(tester)
            body = {"session_state": state}
            if sid is not None:
                body["play_clock"] = {"id": sid, "active_ms": value}
            async with self.client.post(self.ingest_url + "/v1/handshake", headers=auth, json=body) as r:
                self.assertEqual(r.status, expected)

        async def report(key, payload="none"):
            form = aiohttp.FormData()
            form.add_field("meta", json.dumps({"category":"performance", "incident_id":key * 64,
                                               "payload_type":payload}), content_type="application/json")
            async with self.client.post(self.ingest_url + "/v1/reports", headers=headers, data=form) as r:
                self.assertEqual(r.status, 200)
                return (await r.json())["report_id"]

        await ping(first, None, None)
        await report("a")
        pending = await report("b", "mframe")
        for sid, value in [("A"*32, 0), ("a"*31, 1), ("a"*32 + "\n", 1), (1, 0),
                           *(("a"*32, v) for v in (None, True, "10", 1.2, -1, 2**64))]:
            await ping(first, sid, value, expected=400)
        before = (await statistics())[first["id"]]
        self.assertEqual(before["reports_total"], 1)
        for key in ("active_ms", "tracking_since", "reports", "crashes", "interruptions"):
            self.assertIsNone(before[key])

        # All these writes can share the same UTC second. Use commit order.
        await ping(first, "a"*32, 0, "menu")
        zero = (await statistics())[first["id"]]
        self.assertEqual((zero["active_ms"], zero["reports"]), (0, 0))
        self.assertTrue(zero["tracking_since"].endswith("Z"))
        await ping(first, "a"*32, 45)
        await ping(second, "a"*32, 7, "closing")
        await ping(first, "a"*32, 44)
        await ping(first, "a"*32, 45)
        await ping(first, "b"*32, 5000)
        await ping(first, "a"*32, 500)
        await ping(first, "b"*32, 3_600_000, "closing")
        self.assertEqual(await report("c"), await report("c"))
        self.assertEqual(await report("b", "mframe"), pending)
        await self._complete_fixture(first, pending)
        for kind, key in (("mcrash", "d"), ("unclean_exit", "e")):
            for _ in range(2):
                form = aiohttp.FormData()
                meta = {"kind":kind, "incident_id":key * 64}
                if kind == "mcrash":
                    data = make_minimal_mcrash_bytes()
                    meta["sha256"] = hashlib.sha256(data).hexdigest()
                    form.add_field("bundle", data, filename="fixture.mcrash")
                else:
                    meta["prior_session"] = {"interrupted":1, "started_ns":42}
                form.add_field("meta", json.dumps(meta), content_type="application/json")
                async with self.client.post(self.ingest_url + "/v1/crashes", headers=headers, data=form) as r:
                    self.assertEqual(r.status, 200)
        async with self.client.post(self.admin_url + "/admin/api/testers/" + second["id"] + "/revoke",
                                    headers=admin) as r:
            self.assertEqual(r.status, 200)
        await ping(second, "a"*32, 99, expected=403)
        rows = await statistics()
        self.assertEqual(rows[first["id"]], {**zero, "active_ms":3_600_500, "reports":2, "reports_total":3,
            "crashes":1, "crashes_total":1, "interruptions":1, "interruptions_total":1})
        self.assertEqual(rows[second["id"]]["active_ms"], 7)
        self.assertTrue(rows[second["id"]]["revoked"])
        self.assertEqual(rows[second["id"]]["reports"], 0)
        self.assertIsNone(rows[legacy["id"]]["active_ms"])

        # Reopen independently as after a restart. Even at capacity old IDs
        # must never be recredited, and already known clocks can advance.
        db = TesterHubDB(data_dir=self.data_dir, db_path=self.srv.db.db_path)
        with patch("db.MAX_PLAY_SESSIONS", 2):
            for sid, ms in (("a", 500), ("c", 7), ("a", 490), ("b", 3_600_001)):
                db.touch_tester_seen(first["id"], play_clock=(sid * 32, ms))
        row = (await statistics())[first["id"]]
        self.assertEqual(row, {**rows[first["id"]], "tracking_limited":True, "active_ms":3_600_501})

    async def _complete_fixture(self, tester, rid):
        url = f"{self.ingest_url}/v1/reports/{rid}"
        blob = zstd_compress(b"fixture")
        sha = hashlib.sha256(blob).hexdigest()
        headers = self._tester_headers(tester, **{"X-Chunk-Sha256": sha})
        async with self.client.post(url + "/chunk/0", headers=headers, data=blob) as r:
            self.assertEqual(r.status, 200)
        for _ in range(2):
            async with self.client.post(url + "/complete", headers=headers, json={
                    "compressed_sha256":sha, "total_chunks":1, "compressed_size":len(blob),
                    "uncompressed_size":7, "payload_type":"mframe"}) as r:
                self.assertEqual(r.status, 200)

    async def test_23_clip_is_private_to_report_detail(self) -> None:
        tester = await self._mint_tester("audio-detail")
        admin = await self._admin_headers()
        sample = "AAABAAMA" * 160000
        clip = {"encoding":"pcm_s16le", "sample_rate":48000, "channels":2, "frames":240000, "data":sample}
        diagnostics = {"audio":{"recorded":True, "underruns":4, "clip":clip},
                       "capture":{"symptom":"audio", "native_frame_ids":["1"]}}
        form = aiohttp.FormData()
        meta = {"category":"audio_input_softlock", "payload_type":"none", "diagnostics":diagnostics}
        form.add_field("meta", io.BytesIO(json.dumps(meta).encode()), content_type="application/json")
        form.add_field("screenshot", make_png_bytes((0,1,2)), filename="shot.png")
        headers = self._tester_headers(tester)
        async with self.client.ws_connect(self.admin_url + "/admin/ws", headers=admin) as ws:
            await ws.receive_json(timeout=5)
            async with self.client.post(self.ingest_url + "/v1/reports", headers=headers, data=form) as r:
                self.assertEqual(r.status, 200)
                rid = (await r.json())["report_id"]
            event = await ws.receive_json(timeout=5)
            self.assertEqual(event["type"], "report_created")
            self.assertNotIn(sample[:64], json.dumps(event))
        db = self.srv.db
        card = db.list_reports(category="audio")[0]
        self.assertEqual((card["id"], card["symptom"], card["audio_frames"]), (rid, "audio", 240000))
        self.assertNotIn("diagnostics", card)
        self.assertNotIn("diagnostics_json", card)
        tid = db.vet_item(kind="report", item_id=rid, action="vet")["ai_ticket_id"]
        with closing(db._connect()) as conn:
            saved = conn.execute("SELECT untrusted_metadata_json FROM ai_queue WHERE id=?", (tid,)).fetchone()[0]
            self.assertNotIn(sample[:64], saved)
            # Older queue rows may already contain the clip.
            conn.execute("UPDATE ai_queue SET untrusted_metadata_json=? WHERE id=?",
                         (json.dumps({"diagnostics":diagnostics}), tid))
        for ticket in (db.get_ai_ticket(tid), db.next_ai_ticket(), db.list_ai_queue()[0]):
            self.assertEqual(ticket["untrusted_metadata"]["diagnostics"]["audio"],
                             {"recorded":True, "underruns":4})
        for route in ("feed", "reports", "statistics", "ai-queue", f"ai-queue/{tid}/export"):
            async with self.client.get(f"{self.admin_url}/admin/api/{route}", headers=admin) as r:
                self.assertEqual(r.status, 200)
                self.assertNotIn(sample[:64], await r.text())
        async with self.client.get(f"{self.admin_url}/admin/api/reports/{rid}", headers=admin) as r:
            self.assertEqual((await r.json())["report"]["diagnostics"]["audio"]["clip"], clip)


    async def _delete_fixture(self, incident, payload="none", crash=None):
        if not hasattr(self, "delete_tester"):
            self.delete_tester = await self._mint_tester("disposable records")
        headers = self._tester_headers(self.delete_tester)
        meta = {"incident_id": incident * 64}
        form = aiohttp.FormData()
        if crash:
            path = "crashes"
            meta.update(kind=crash, prior_session={"interrupted":1, "started_ns":123})
            if crash == "mcrash":
                bundle = make_minimal_mcrash_bytes()
                meta["sha256"] = hashlib.sha256(bundle).hexdigest()
                form.add_field("bundle", bundle, filename="fixture.mcrash")
        else:
            path = "reports"
            meta.update(category="graphics", payload_type=payload)
            form.add_field("screenshot", make_png_bytes((3, 4, 5)), filename="screen.png")
        form.add_field("meta", json.dumps(meta), content_type="application/json")
        async with self.client.post(self.ingest_url + "/v1/" + path, headers=headers, data=form) as r:
            if r.status == 410:
                return None
            self.assertEqual(r.status, 200)
            return (await r.json())["crash_id" if crash else "report_id"]

    async def _preview(self, rid, kind="reports"):
        url = f"{self.admin_url}/admin/api/{kind}/{rid}/delete-preview"
        async with self.client.get(url, headers=await self._admin_headers()) as r:
            self.assertEqual(r.status, 200)
            return (await r.json())["preview"]

    async def _remove(self, plan, kind="reports", status=200, confirm=None):
        rid = plan["id"]
        url = f"{self.admin_url}/admin/api/{kind}/{rid}"
        body = {"confirm_id":rid if confirm is None else confirm, "revision":plan["revision"]}
        async with self.client.delete(url, headers=await self._admin_headers(), json=body) as r:
            self.assertEqual(r.status, status)
            return await r.json()

    async def test_24_report_delete_is_private_guarded_and_durable(self) -> None:
        db = self.srv.db
        rid = await self._delete_fixture("a")
        other = await self._delete_fixture("b")
        api = f"/admin/api/reports/{rid}"
        admin = await self._admin_headers()
        folder = self.data_dir / "reports" / rid
        screenshot = folder / "screenshot.png"
        for host, status in ((self.admin_url,401), (self.ingest_url,404)):
            async with self.client.get(host + api + "/delete-preview") as r:
                self.assertEqual(r.status, status)
            async with self.client.delete(host + api) as r:
                self.assertEqual(r.status, status)
        async with self.client.get(self.admin_url + api, headers=admin) as r:
            self.assertEqual((await r.json())["report"]["storage_path"], str(folder))
        preview = await self._preview(rid)
        self.assertEqual((preview["files"], preview["bytes"]), (1, screenshot.stat().st_size))
        self.assertFalse(preview["blockers"])
        await self._remove(preview, status=400, confirm=other)
        ticket = db.vet_item(kind="report", item_id=rid, action="vet")["ai_ticket_id"]
        self.assertTrue((await self._preview(rid))["blockers"])
        await self._remove(preview, status=409)
        db.update_ai_ticket_status(ticket, "fixed")
        golden = db.vet_item(kind="report", item_id=rid, action="golden", qa_dir=self.qa_dir)
        await self._remove(preview, status=409)
        self.assertTrue(screenshot.exists())
        preview = await self._preview(rid)
        self.assertTrue(preview["golden_preserved"])
        self.assertEqual(preview["ai_tickets"], 1)
        before = db.list_statistics()
        async with self.client.ws_connect(self.admin_url + "/admin/ws", headers=admin) as ws:
            await ws.receive_json(timeout=5)
            result = await self._remove(preview)
            self.assertTrue(result["deleted"])
            self.assertFalse(result["cleanup_pending"])
            event = await ws.receive_json(timeout=5)
            self.assertEqual((event["type"], event["data"]["id"]), ("report_deleted", rid))
        self.assertFalse(folder.exists())
        self.assertIsNone(db.get_report(rid))
        self.assertIsNone(db.get_ai_ticket(ticket))
        self.assertTrue(Path(golden["copied_files"][0]).is_file())
        self.assertEqual(db.list_statistics(), before)
        for path in (api, api + "/delete-preview", f"/admin/media/reports/{rid}/screenshot.png"):
            async with self.client.get(self.admin_url + path, headers=admin) as r:
                self.assertEqual(r.status, 404)
        self.assertIsNone(await self._delete_fixture("a"))
        self.assertIsNotNone(db.get_report(other))

    async def test_25_delete_stopped_upload_and_block_shared_or_active_data(self) -> None:
        db = self.srv.db
        rid = await self._delete_fixture("a", "mframe")
        self.assertTrue((await self._preview(rid))["blockers"])
        await self._complete_fixture(self.delete_tester, rid)
        self.assertTrue((await self._preview(rid))["blockers"])
        self.assertEqual(db.claim_next_triage_job()[1]["id"], rid)
        self.assertTrue((await self._preview(rid))["blockers"])
        db.finish_report_triage(report_id=rid, triage_status="failed", triage_obj={})
        folder = self.data_dir / "reports" / rid
        target = self.root / "unrelated"
        target.write_text("keep")
        extra = folder / "other"
        for make in (lambda: extra.symlink_to(target), lambda: extra.hardlink_to(target),
                     lambda: extra.write_text("unowned")):
            make()
            plan = await self._preview(rid)
            self.assertTrue(plan["blockers"])
            await self._remove(plan, status=409)
            self.assertEqual(target.read_text(), "keep")
            extra.unlink()
        second = await self._delete_fixture("b")
        db.vet_item(kind="report", item_id=second, action="merge", target_id=rid)
        self.assertTrue((await self._preview(rid))["blockers"])
        self.assertTrue((await self._preview(second))["blockers"])
        stopped = await self._delete_fixture("c", "mseq")
        db.set_receiving_state(stopped, "interrupted")
        plan = await self._preview(stopped)
        self.assertFalse(plan["blockers"])
        self.assertTrue((await self._remove(plan))["deleted"])
        self.assertIsNone(await self._delete_fixture("c", "mseq"))

    async def test_26_delete_crash_preserves_other_cluster_members(self) -> None:
        db = self.srv.db
        a = await self._delete_fixture("a", crash="mcrash")
        b = await self._delete_fixture("b", crash="mcrash")
        self.assertTrue((await self._preview(a, "crashes"))["blockers"])
        for cid in (a, b):
            db.finish_crash_triage(crash_id=cid, triage_status="done", triage_obj={})
        before = db.list_statistics()
        plan = await self._preview(a, "crashes")
        self.assertEqual(plan["cluster_remaining"], 1)
        self.assertEqual(plan["files"], 1)
        await self._remove(plan, "crashes")
        self.assertFalse(Path(plan["storage_path"]).exists())
        self.assertEqual(db.get_crash(b)["cluster_hits"], 1)
        self.assertTrue((self.data_dir / db.get_crash(b)["bundle_relpath"]).is_file())
        self.assertIsNone(await self._delete_fixture("a", crash="mcrash"))
        await self._remove(await self._preview(b, "crashes"), "crashes")
        self.assertFalse(db.list_clusters())
        self.assertEqual(db.list_statistics(), before)
        interrupted = await self._delete_fixture("c", crash="unclean_exit")
        preview = await self._preview(interrupted, "crashes")
        self.assertTrue(preview["metadata_only"])
        self.assertEqual((preview["bytes"], preview["files"]), (0, 0))
        await self._remove(preview, "crashes")
        self.assertTrue(db.db_path.is_file())
        self.assertIsNone(db.get_crash(interrupted))


    async def test_27_delete_rollback_reopen_and_cleanup(self) -> None:
        from db import TesterHubDB
        db = self.srv.db
        rid = await self._delete_fixture("a", "mframe")
        await self._complete_fixture(self.delete_tester, rid)
        self.assertEqual(db.claim_next_triage_job()[1]["id"], rid)
        source = self.data_dir / "reports" / rid
        replay = self.data_dir / "triage" / rid / "replay.png"
        replay.parent.mkdir()
        replay.write_bytes(make_png_bytes((1,2,3)))
        db.finish_report_triage(report_id=rid, triage_status="done", triage_obj={},
                                replay_relpath=str(replay.relative_to(self.data_dir)))
        plan = await self._preview(rid)
        self.assertEqual(plan["files"], 3)
        with patch.object(db, "_delete_rows", side_effect=sqlite3.OperationalError("injected")):
            await self._remove(plan, status=507)
        self.assertEqual(await self._preview(rid), plan)

        class SimulatedExit(BaseException):
            pass
        # Exit between the first rename and the SQLite commit.
        with patch("db._sync_parent", side_effect=SimulatedExit), self.assertRaises(SimulatedExit):
            db.remove_item("report", rid, plan["revision"])
        self.assertFalse(source.exists())
        reopened = TesterHubDB(data_dir=self.data_dir, db_path=db.db_path)
        reopened.recover_removals()
        self.assertEqual(await self._preview(rid), plan)

        original = Path.unlink
        removed = []

        def fail_second(path, *args, **kwargs):
            if path.parent.name.startswith(".removing-"):
                if removed:
                    raise OSError("interrupted cleanup")
                removed.append(path)
            original(path, *args, **kwargs)

        with patch.object(Path, "unlink", fail_second):
            result = await self._remove(plan)
        self.assertTrue(result["cleanup_pending"])
        self.assertIsNone(db.get_report(rid))
        self.assertFalse(source.exists() or replay.exists())
        staged = removed[0].parent
        unrelated = staged / "unexpected"
        unrelated.write_text("keep")
        reopened.recover_removals()
        self.assertEqual(unrelated.read_text(), "keep")
        unrelated.unlink()
        reopened.recover_removals()
        self.assertFalse(staged.exists())
        self.assertFalse(list(self.data_dir.glob("*/.removing-*")))
        self.assertIsNone(await self._delete_fixture("a", "mframe"))


    async def test_28_audio_game_frames_are_not_screenshots_or_replays(self) -> None:
        tester = await self._mint_tester("audio capture")
        headers = self._tester_headers(tester)
        url = self.ingest_url + "/v1/reports"
        paused = make_png_bytes((31, 129, 222))
        samples = struct.pack("<hh", -321, 654) * 48001
        clip = {"encoding": "pcm_s16le", "sample_rate": 48000, "channels": 2, "frames": 48001,
                "data": base64.b64encode(samples).decode("ascii")}
        interval = {"game_frames": 60, "first_present": str(2**64 - 60),
                    "last_present": str(2**64 - 1), "underrun_grains": 3}
        audio = dict(interval, recorded=True, clip=clip)
        capture = {"symptom": "audio", "native_frame_ids": [], "native_frames": 0,
                   "requested_frames": 0, "requested_payload": "none", "paused_fallback": True,
                   "paused_only": True, "diagnostics_only": False, "capture_error": ""}
        meta = {"incident_id": "a"*64, "category": "audio_input_softlock", "payload_type": "none",
                "compressed_size": 0, "uncompressed_size": 0, "payload_sha256": "",
                "diagnostics": {"capture": capture, "audio": audio}}

        async def upload(body, picture=None, status=200):
            form = aiohttp.FormData()
            form.add_field("meta", io.BytesIO(json.dumps(body).encode()), content_type="application/json")
            if picture is not None:
                form.add_field("screenshot", picture, filename="screenshot.png")
            async with self.client.post(url, headers=headers, data=form) as r:
                self.assertEqual(r.status, status)
                return await r.json()

        rid = (await upload(meta, paused))["report_id"]
        repeated = await upload(meta, paused)
        self.assertTrue(repeated["uploaded"])
        self.assertEqual(repeated["report_id"], rid)
        finish = {"payload_type": "none", "total_chunks": 0, "compressed_size": 0,
                  "uncompressed_size": 0, "compressed_sha256": hashlib.sha256(b"").hexdigest()}
        async with self.client.post(f"{url}/{rid}/complete", headers=headers, json=finish) as r:
            ack = await r.json()
            self.assertTrue(ack["ok"] and ack["evidence"]["uploaded"])
            self.assertFalse(ack["evidence"]["partial"])
        admin = await self._admin_headers()
        async with self.client.get(f"{self.admin_url}/admin/api/reports/{rid}", headers=admin) as r:
            rep = (await r.json())["report"]
        self.assertEqual((rep["status"], rep["triage_status"]), ("done", "none"))
        self.assertEqual(rep["diagnostics"]["capture"], capture)
        saved = rep["diagnostics"]["audio"]
        self.assertEqual(saved, audio)
        self.assertEqual(base64.b64decode(saved["clip"]["data"], validate=True), samples)
        self.assertEqual(rep["diagnostics"]["receipt"]["sha256"],
                         {"screenshot.png": hashlib.sha256(paused).hexdigest()})
        self.assertEqual(rep["burst_relpaths"], [])
        self.assertFalse(rep.get("paused_relpath") or rep["payload_relpath"])
        self.assertEqual(len(rep["frames"]), 1)
        self.assertTrue(rep["frames"][0]["paused"] and rep["evidence"]["paused_only"])
        self.assertFalse(any(rep["evidence"][k] for k in
                             ("requested_frames", "native_frames", "replayed_frames", "compared_frames")))
        async with self.client.get(f"{self.admin_url}/admin/media/{rep['screenshot_relpath']}", headers=admin) as r:
            self.assertEqual(await r.read(), paused)
        self.assertEqual((await self._preview(rid))["files"], 1)
        db = self.srv.db
        self.assertEqual(db.list_statistics()[0]["reports_total"], 1)
        self.assertIsNone(db.claim_next_triage_job())

        # A lost reply must not let a changed retry replace an accepted clip.
        reduced = dict(capture, paused_fallback=False, diagnostics_only=True)
        del reduced["paused_only"]
        smaller = dict(meta, diagnostics={"capture": reduced, "audio": dict(interval, recorded=False)})
        self.assertEqual((await upload(smaller, status=409))["error"], "incident_conflict")
        self.assertEqual(db.get_report(rid)["diagnostics"]["audio"], audio)

        # A new retry cannot omit the recorded clip either.
        smaller["incident_id"] = "b"*64
        self.assertEqual((await upload(smaller, status=400))["error"], "capture_required")
        self.assertEqual({r["id"]: r["audio_frames"] for r in db.list_reports(category="audio")}, {rid: 48001})
        self.assertEqual(db.list_statistics()[0]["reports_total"], 1)
        self.assertIsNone(db.claim_next_triage_job())

    async def test_29_symptom_feed_filter_and_historical_audio(self) -> None:
        from db import TesterHubDB
        db = self.srv.db
        group = "audio_input_softlock"
        clip = dict(encoding="pcm_s16le", channels=2, sample_rate=48000, frames=1, data="AQIDBA==")
        expected = {}

        # Historical reports have no receipt. Include partial rows and don't
        # let user text, the presence of counters or stray samples imply Audio.
        def add(symptom, frames=0, *, category=group, audio=None, diagnostics_only=False, raw=None):
            rid = f"10000000-0000-0000-0000-{len(expected):012d}"
            metadata = {"capture": {"diagnostics_only": diagnostics_only},
                        "audio": audio if audio is not None else dict(recorded=True, clip=clip)}
            if symptom is not None:
                metadata["capture"]["symptom"] = symptom
            with closing(db._connect()) as conn:
                conn.execute("""INSERT INTO reports
                    (id, tester_id, tester_name, category, notes, status, diagnostics_json, created_at)
                    VALUES (?, 'a', 'test', ?, 'Audio', ?, ?, ?)""",
                    (rid, category, "partial" if raw is None else "done",
                     json.dumps(metadata) if raw is None else raw, rid))
            expected[rid] = (symptom if symptom in ("audio", "input", "softlock") else "", frames)
            return rid

        valid = add("audio", 1)
        add("audio", audio={"recorded": False, "clip": clip})
        add("audio", audio={"recorded": True, "symptom": "softlock", "clip": clip})
        add("audio", audio={"recorded": True, "diagnostics_only": True, "clip": clip})
        add("audio", audio={"recorded": True, "clip": "invalid"})
        add("audio", audio={"recorded": True})
        add("audio", audio={"underruns": 5})
        add("audio", diagnostics_only=True)
        for bad in (dict(channels=1), dict(sample_rate=44100), dict(encoding="float32"), dict(symptom="input"),
                    dict(frames=True), dict(frames=2), dict(frames=240001),
                    dict(data="!!IDBA=="), dict(data="AQIDBB=="), dict(data="AQIDBAE=")):
            add("audio", audio=dict(recorded=True, clip=dict(clip, **bad)))
        newest_audio = add("audio", 1)
        softlock = add("softlock")
        input_id = add("input")
        add(None)
        add("unknown")
        add(None, raw="[]")
        add(None, raw="{")
        graphics = add("audio", category="graphics")
        expected.pop(graphics)

        # Newer, different symptoms must not displace a matching row at LIMIT.
        admin = await self._admin_headers()
        for route in ("feed", "reports"):
            for symptom, wanted in (("audio", newest_audio), ("softlock", softlock), ("input", input_id)):
                async with self.client.get(f"{self.admin_url}/admin/api/{route}?category={symptom}&limit=1",
                                           headers=admin) as response:
                    self.assertEqual(response.status, 200)
                    rows = (await response.json())["reports"]
                    self.assertEqual([(r["id"], r["category"], r["symptom"]) for r in rows],
                                     [(wanted, group, symptom)])
        for source in (db, TesterHubDB(self.data_dir)):
            rows = source.list_reports(category=group)
            self.assertEqual({r["id"]: (r["symptom"], r["audio_frames"]) for r in rows}, expected)
            self.assertTrue(all(type(r["audio_frames"]) is int for r in rows))
            self.assertNotIn(clip["data"], json.dumps(rows))
            self.assertNotIn("diagnostics", json.dumps(rows))
            with patch("db.base64.b64decode", side_effect=AssertionError("revalidated an immutable clip")):
                self.assertIn(valid, [r["id"] for r in source.list_reports(category="audio")])
        other = db.list_reports(category="graphics")[0]
        self.assertFalse({"audio_frames", "symptom"} & other.keys())

    async def test_30_permanent_hardware_id_binding_and_race(self) -> None:
        admin = await self._admin_headers()
        tester_a = await self._mint_tester("hwid-console-a", bind=False)
        key_a = tester_a["tester_key"]
        hwid_a = hashlib.sha256(b"mariachii-tester-hwid-v1:console-a").hexdigest()
        hwid_b = hashlib.sha256(b"mariachii-tester-hwid-v1:console-b").hexdigest()
        hdr_a = {"Authorization": f"Bearer {key_a}", "X-Mariachii-Hardware-Id": hwid_a}
        hdr_b = {"Authorization": f"Bearer {key_a}", "X-Mariachii-Hardware-Id": hwid_b}

        # 1. Fresh key starts unbound in Admin API
        async with self.client.get(f"{self.admin_url}/admin/api/testers", headers=admin) as r:
            self.assertEqual(r.status, 200)
            t_row = next(t for t in (await r.json())["testers"] if t["id"] == tester_a["id"])
            self.assertFalse(t_row["hardware_bound"])
            self.assertEqual(t_row["bound_hardware_id"], "")
            self.assertEqual(t_row["bound_hardware_id_prefix"], "")
            self.assertEqual(t_row["bound_at"], 0)

        # 2. Missing or malformed hardware_id rejected with 400 hardware_id_required (key remains unbound)
        for bad_hdr, bad_body in [
            ({}, {"git_rev": "rev1"}),
            ({"X-Mariachii-Hardware-Id": ""}, {"git_rev": "rev1"}),
            ({"X-Mariachii-Hardware-Id": "A" * 64}, {"git_rev": "rev1"}),
            ({"X-Mariachii-Hardware-Id": "a" * 63}, {"git_rev": "rev1"}),
            ({"X-Mariachii-Hardware-Id": "a" * 65}, {"git_rev": "rev1"}),
            ({"X-Mariachii-Hardware-Id": "g" * 64}, {"git_rev": "rev1"}),
            ({}, {"git_rev": "rev1", "hardware_id": "A" * 64}),
            ({"X-Mariachii-Hardware-Id": hwid_a}, {"git_rev": "rev1", "hardware_id": hwid_b}),
        ]:
            async with self.client.post(
                f"{self.ingest_url}/v1/handshake",
                headers={"Authorization": f"Bearer {key_a}", **bad_hdr},
                json=bad_body,
            ) as r:
                self.assertEqual(r.status, 400)
                self.assertEqual((await r.json())["error"], "hardware_id_required")

        # 3. Direct non-handshake ingest on an UNBOUND key is rejected with 403 hardware_mismatch
        async with self.client.get(f"{self.ingest_url}/v1/reports/limits", headers=hdr_a) as r:
            self.assertEqual(r.status, 403)
            self.assertEqual((await r.json())["error"], "hardware_mismatch")
        for route, form_kind in (("reports", "report"), ("crashes", "crash")):
            form = aiohttp.FormData()
            if form_kind == "report":
                form.add_field("meta", json.dumps({"category": "graphics", "payload_type": "none"}),
                               content_type="application/json")
                form.add_field("screenshot", make_png_bytes((1, 2, 3)), filename="s.png")
            else:
                form.add_field("meta", json.dumps({"kind": "unclean_exit",
                                                   "prior_session": {"interrupted": 1, "started_ns": 1}}),
                               content_type="application/json")
            async with self.client.post(f"{self.ingest_url}/v1/{route}", headers=hdr_a, data=form) as r:
                self.assertEqual(r.status, 403)
                self.assertEqual((await r.json())["error"], "hardware_mismatch")

        # 4. Outdated build (426) on an unbound key does NOT bind the key
        async with self.client.post(
            f"{self.admin_url}/admin/api/settings", headers=admin, json={"min_git_rev": "rev_required"}
        ) as r:
            self.assertEqual(r.status, 200)
        async with self.client.post(
            f"{self.ingest_url}/v1/handshake",
            headers=hdr_b,
            json={"git_rev": "rev_old", "hardware_id": hwid_b},
        ) as r:
            self.assertEqual(r.status, 426)
            self.assertEqual((await r.json())["error"], "outdated_build")
        auth_row = self.srv.db.authenticate_tester(key_a)
        assert auth_row is not None
        self.assertEqual(auth_row["bound_hardware_id"], "")

        # 5. First-connect handshake from Console A (using matching rev) permanently binds key_a -> hwid_a
        async with self.client.post(
            f"{self.ingest_url}/v1/handshake",
            headers=hdr_a,
            json={"git_rev": "rev_required", "ps5_model": "PS5 Pro", "hardware_id": hwid_a},
        ) as r:
            self.assertEqual(r.status, 200)
            self.assertTrue((await r.json())["ok"])

        async with self.client.get(f"{self.admin_url}/admin/api/testers", headers=admin) as r:
            t_row = next(t for t in (await r.json())["testers"] if t["id"] == tester_a["id"])
            self.assertTrue(t_row["hardware_bound"])
            self.assertEqual(t_row["bound_hardware_id"], hwid_a)
            self.assertEqual(t_row["bound_hardware_id_prefix"], hwid_a[:8])
            self.assertGreater(t_row["bound_at"], 0)

        # 6. Repeat access on Console A succeeds across handshake, reports, chunks, complete, and crashes
        async with self.client.post(
            f"{self.ingest_url}/v1/handshake",
            headers=hdr_a,
            json={"git_rev": "rev_required", "hardware_id": hwid_a},
        ) as r:
            self.assertEqual(r.status, 200)

        png = make_png_bytes((12, 34, 56))
        raw = b"MFRM" + b"x" * 128
        comp = zstd_compress(raw)
        csha = hashlib.sha256(comp).hexdigest()
        form = aiohttp.FormData()
        form.add_field("meta", json.dumps({"category": "graphics", "payload_type": "mframe"}),
                       content_type="application/json")
        form.add_field("screenshot", png, filename="s.png")
        async with self.client.post(f"{self.ingest_url}/v1/reports", headers=hdr_a, data=form) as r:
            self.assertEqual(r.status, 200)
            rid = (await r.json())["report_id"]

        # 7. Console B rejected with 403 hardware_mismatch across EVERY /v1/* endpoint (even when min_git_rev mismatches!)
        for git_rev in ("rev_required", "rev_wrong_old"):
            async with self.client.post(
                f"{self.ingest_url}/v1/handshake",
                headers=hdr_b,
                json={"git_rev": git_rev, "hardware_id": hwid_b},
            ) as r:
                self.assertEqual(r.status, 403)
                body = await r.json()
                self.assertEqual(body["error"], "hardware_mismatch")
        async with self.client.get(f"{self.ingest_url}/v1/reports/limits", headers=hdr_b) as r:
            self.assertEqual(r.status, 403)
            self.assertEqual((await r.json())["error"], "hardware_mismatch")
        async with self.client.get(f"{self.ingest_url}/v1/reports/{rid}", headers=hdr_b) as r:
            self.assertEqual(r.status, 403)
            self.assertEqual((await r.json())["error"], "hardware_mismatch")
        async with self.client.post(
            f"{self.ingest_url}/v1/reports/{rid}/chunk/0",
            headers={**hdr_b, "X-Chunk-Sha256": csha},
            data=comp,
        ) as r:
            self.assertEqual(r.status, 403)
            self.assertEqual((await r.json())["error"], "hardware_mismatch")
        async with self.client.post(
            f"{self.ingest_url}/v1/reports/{rid}/complete",
            headers=hdr_b,
            json={"compressed_sha256": csha, "compressed_size": len(comp),
                  "uncompressed_size": len(raw), "total_chunks": 1, "payload_type": "mframe"},
        ) as r:
            self.assertEqual(r.status, 403)
            self.assertEqual((await r.json())["error"], "hardware_mismatch")
        form_b_rep = aiohttp.FormData()
        form_b_rep.add_field("meta", json.dumps({"category": "graphics", "payload_type": "none"}),
                             content_type="application/json")
        form_b_rep.add_field("screenshot", png, filename="s.png")
        async with self.client.post(f"{self.ingest_url}/v1/reports", headers=hdr_b, data=form_b_rep) as r:
            self.assertEqual(r.status, 403)
            self.assertEqual((await r.json())["error"], "hardware_mismatch")
        form_b_cr = aiohttp.FormData()
        form_b_cr.add_field("meta", json.dumps({"kind": "unclean_exit",
                                                "prior_session": {"interrupted": 1, "started_ns": 2}}),
                            content_type="application/json")
        async with self.client.post(f"{self.ingest_url}/v1/crashes", headers=hdr_b, data=form_b_cr) as r:
            self.assertEqual(r.status, 403)
            self.assertEqual((await r.json())["error"], "hardware_mismatch")

        # Console A still completes its report & submits a crash cleanly
        async with self.client.post(
            f"{self.ingest_url}/v1/reports/{rid}/chunk/0",
            headers={**hdr_a, "X-Chunk-Sha256": csha},
            data=comp,
        ) as r:
            self.assertEqual(r.status, 200)
        async with self.client.post(
            f"{self.ingest_url}/v1/reports/{rid}/complete",
            headers=hdr_a,
            json={"compressed_sha256": csha, "compressed_size": len(comp),
                  "uncompressed_size": len(raw), "total_chunks": 1, "payload_type": "mframe"},
        ) as r:
            self.assertEqual(r.status, 200)
        form_a_cr = aiohttp.FormData()
        form_a_cr.add_field("meta", json.dumps({"kind": "unclean_exit",
                                                "prior_session": {"interrupted": 1, "started_ns": 3}}),
                            content_type="application/json")
        async with self.client.post(f"{self.ingest_url}/v1/crashes", headers=hdr_a, data=form_a_cr) as r:
            self.assertEqual(r.status, 200)

        # Clear min_git_rev before testing concurrent race & second key
        async with self.client.post(
            f"{self.admin_url}/admin/api/settings", headers=admin, json={"min_git_rev": ""}
        ) as r:
            self.assertEqual(r.status, 200)

        # 8. Concurrent first-connect bind race: exactly ONE winner gets 200, all others get 403 hardware_mismatch
        race_tester = await self._mint_tester("hwid-race", bind=False)
        race_key = race_tester["tester_key"]
        race_hwids = [hashlib.sha256(f"race-console-{i}".encode("utf-8")).hexdigest() for i in range(8)]

        async def race_handshake(hw: str) -> tuple[str, int, str]:
            async with self.client.post(
                f"{self.ingest_url}/v1/handshake",
                headers={"Authorization": f"Bearer {race_key}", "X-Mariachii-Hardware-Id": hw},
                json={"git_rev": "rev1", "hardware_id": hw},
            ) as r:
                body = await r.json()
                return hw, r.status, str(body.get("error") or "")

        results = await asyncio.gather(*(race_handshake(hw) for hw in race_hwids))
        winners = [hw for hw, st, _ in results if st == 200]
        losers = [(hw, st, err) for hw, st, err in results if st != 200]
        self.assertEqual(len(winners), 1)
        self.assertEqual(len(losers), 7)
        self.assertTrue(all(st == 403 and err == "hardware_mismatch" for _, st, err in losers))
        race_row = self.srv.db.authenticate_tester(race_key)
        assert race_row is not None
        self.assertEqual(race_row["bound_hardware_id"], winners[0])

        # 9. A second key works independently on Console B
        tester_b = await self._mint_tester("hwid-console-b", bind=False)
        key_b = tester_b["tester_key"]
        async with self.client.post(
            f"{self.ingest_url}/v1/handshake",
            headers={"Authorization": f"Bearer {key_b}", "X-Mariachii-Hardware-Id": hwid_b},
            json={"git_rev": "rev1", "hardware_id": hwid_b},
        ) as r:
            self.assertEqual(r.status, 200)
        # Console A cannot use Console B's key
        async with self.client.post(
            f"{self.ingest_url}/v1/handshake",
            headers={"Authorization": f"Bearer {key_b}", "X-Mariachii-Hardware-Id": hwid_a},
            json={"git_rev": "rev1", "hardware_id": hwid_a},
        ) as r:
            self.assertEqual(r.status, 403)
            self.assertEqual((await r.json())["error"], "hardware_mismatch")

    async def test_flicker_variable_frames_and_deferred_bursts(self) -> None:
        tester = await self._mint_tester("flicker60")
        hdrs = self._tester_headers(tester)

        # 1. Limits endpoint advertises 59 burst slots (60 total frames) and deferred image support
        async with self.client.get(f"{self.ingest_url}/v1/reports/limits", headers=hdrs) as r:
            self.assertEqual(r.status, 200)
            lim = await r.json()
            self.assertEqual(lim["max_burst_frames"], 59)
            self.assertTrue(lim["deferred_images"])
            self.assertGreaterEqual(lim["max_create_bytes"], 16 * 1024 * 1024)

        # 2. Out-of-range burst_59 rejected
        bad_form = aiohttp.FormData()
        bad_form.add_field("meta", json.dumps({"category": "flicker", "payload_type": "none"}),
                           content_type="application/json")
        bad_form.add_field("screenshot", make_png_bytes((1, 2, 3)), filename="screenshot.png")
        bad_form.add_field("burst_59", make_png_bytes((4, 5, 6)), filename="burst_59.png")
        async with self.client.post(f"{self.ingest_url}/v1/reports", headers=hdrs, data=bad_form) as r:
            self.assertEqual(r.status, 400)

        # 3. 12-frame inline Flicker report (screenshot + burst_0..burst_10 + paused + mseq)
        pngs12 = [make_png_bytes((10 + i * 10, 20, 30)) for i in range(12)]
        raw_mseq12 = b"MSEQ01\x00\x00" + b"\x01\x00\x00\x00" + (12).to_bytes(4, "little") + b"\x00" * 64
        comp12 = zstd_compress(raw_mseq12)
        csha12 = hashlib.sha256(comp12).hexdigest()
        meta12 = {
            "incident_id": hashlib.sha256(b"flicker-12-inline").hexdigest(),
            "category": "flicker",
            "title": "Flicker 12",
            "program_id": "0100000000001200",
            "payload_type": "mseq",
            "compressed_size": len(comp12),
            "uncompressed_size": len(raw_mseq12),
            "payload_sha256": hashlib.sha256(raw_mseq12).hexdigest(),
            "diagnostics": {
                "capture": {
                    "native_frame_ids": [str(200 + i) for i in range(12)],
                    "requested_frames": 12,
                    "requested_payload": "mseq",
                    "native_frames": 12,
                    "paused_fallback": False,
                    "diagnostics_only": False,
                    "capture_error": "",
                }
            },
        }
        form12 = aiohttp.FormData()
        form12.add_field("meta", json.dumps(meta12), content_type="application/json")
        form12.add_field("screenshot", pngs12[0], filename="screenshot.png")
        form12.add_field("paused", make_png_bytes((5, 5, 5)), filename="paused.png")
        for bi in range(11):
            form12.add_field(f"burst_{bi}", pngs12[bi + 1], filename=f"burst_{bi}.png")
        async with self.client.post(f"{self.ingest_url}/v1/reports", headers=hdrs, data=form12) as r:
            self.assertEqual(r.status, 200)
            rid12 = (await r.json())["report_id"]
        async with self.client.post(
            f"{self.ingest_url}/v1/reports/{rid12}/chunk/0",
            headers={**hdrs, "X-Chunk-Sha256": csha12},
            data=comp12,
        ) as r:
            self.assertEqual(r.status, 200)
        async with self.client.post(
            f"{self.ingest_url}/v1/reports/{rid12}/complete",
            headers=hdrs,
            json={"compressed_sha256": csha12, "compressed_size": len(comp12),
                  "uncompressed_size": len(raw_mseq12), "total_chunks": 1, "payload_type": "mseq"},
        ) as r:
            self.assertEqual(r.status, 200)
        rep12 = self.srv.db.get_report(rid12)
        assert rep12 is not None
        self.assertEqual(rep12["evidence"]["requested_frames"], 12)
        self.assertEqual(rep12["evidence"]["native_frames"], 12)
        self.assertFalse(rep12["evidence"]["partial"])
        self.assertEqual(len(rep12["frames"]), 12)

        # 4. 60-frame Flicker report split across inline bursts (0..19) + deferred bursts (20..58)
        pngs60 = [make_png_bytes(((i * 4) % 250, (i * 7) % 250, 90)) for i in range(60)]
        raw_mseq60 = b"MSEQ01\x00\x00" + b"\x01\x00\x00\x00" + (60).to_bytes(4, "little") + b"\x00" * 64
        comp60 = zstd_compress(raw_mseq60)
        csha60 = hashlib.sha256(comp60).hexdigest()
        deferred_map = {
            f"burst_{bi}.png": hashlib.sha256(pngs60[bi + 1]).hexdigest()
            for bi in range(20, 59)
        }
        meta60 = {
            "incident_id": hashlib.sha256(b"flicker-60-deferred").hexdigest(),
            "category": "flicker",
            "title": "Flicker 60",
            "program_id": "0100000000006000",
            "payload_type": "mseq",
            "compressed_size": len(comp60),
            "uncompressed_size": len(raw_mseq60),
            "payload_sha256": hashlib.sha256(raw_mseq60).hexdigest(),
            "deferred_bursts": deferred_map,
            "diagnostics": {
                "capture": {
                    "native_frame_ids": [str(500 + i) for i in range(60)],
                    "requested_frames": 60,
                    "requested_payload": "mseq",
                    "native_frames": 60,
                    "paused_fallback": False,
                    "diagnostics_only": False,
                    "capture_error": "",
                }
            },
        }
        def make_form60() -> aiohttp.FormData:
            f = aiohttp.FormData()
            f.add_field("meta", json.dumps(meta60), content_type="application/json")
            f.add_field("screenshot", pngs60[0], filename="screenshot.png")
            f.add_field("paused", make_png_bytes((7, 7, 7)), filename="paused.png")
            for bi in range(20):
                f.add_field(f"burst_{bi}", pngs60[bi + 1], filename=f"burst_{bi}.png")
            return f

        async with self.client.post(f"{self.ingest_url}/v1/reports", headers=hdrs, data=make_form60()) as r:
            self.assertEqual(r.status, 200)
            body60 = await r.json()
            rid60 = body60["report_id"]
            self.assertEqual(body60["missing_bursts"], list(range(20, 59)))

        # Completing before deferred bursts arrive must fail with 409 attachment_changed
        async with self.client.post(
            f"{self.ingest_url}/v1/reports/{rid60}/chunk/0",
            headers={**hdrs, "X-Chunk-Sha256": csha60},
            data=comp60,
        ) as r:
            self.assertEqual(r.status, 200)
        async with self.client.post(
            f"{self.ingest_url}/v1/reports/{rid60}/complete",
            headers=hdrs,
            json={"compressed_sha256": csha60, "compressed_size": len(comp60),
                  "uncompressed_size": len(raw_mseq60), "total_chunks": 1, "payload_type": "mseq"},
        ) as r:
            self.assertEqual(r.status, 409)

        # Wrong SHA rejected with 409
        async with self.client.post(
            f"{self.ingest_url}/v1/reports/{rid60}/burst/20",
            headers={**hdrs, "X-Burst-Sha256": "0" * 64},
            data=pngs60[21],
        ) as r:
            self.assertEqual(r.status, 409)

        # Upload first half of deferred bursts (20..39), then retry create to verify missing_bursts resumes at 40..58
        for bi in range(20, 40):
            bdata = pngs60[bi + 1]
            async with self.client.post(
                f"{self.ingest_url}/v1/reports/{rid60}/burst/{bi}",
                headers={**hdrs, "X-Burst-Sha256": hashlib.sha256(bdata).hexdigest()},
                data=bdata,
            ) as r:
                self.assertEqual(r.status, 200)

        async with self.client.post(f"{self.ingest_url}/v1/reports", headers=hdrs, data=make_form60()) as r:
            self.assertEqual(r.status, 200)
            retry_body = await r.json()
            self.assertEqual(retry_body["report_id"], rid60)
            self.assertEqual(retry_body["missing_bursts"], list(range(40, 59)))

        # Upload remaining deferred bursts (40..58) and complete
        for bi in range(40, 59):
            bdata = pngs60[bi + 1]
            async with self.client.post(
                f"{self.ingest_url}/v1/reports/{rid60}/burst/{bi}",
                headers={**hdrs, "X-Burst-Sha256": hashlib.sha256(bdata).hexdigest()},
                data=bdata,
            ) as r:
                self.assertEqual(r.status, 200)

        async with self.client.post(
            f"{self.ingest_url}/v1/reports/{rid60}/complete",
            headers=hdrs,
            json={"compressed_sha256": csha60, "compressed_size": len(comp60),
                  "uncompressed_size": len(raw_mseq60), "total_chunks": 1, "payload_type": "mseq"},
        ) as r:
            self.assertEqual(r.status, 200)

        rep60 = self.srv.db.get_report(rid60)
        assert rep60 is not None
        self.assertEqual(rep60["evidence"]["requested_frames"], 60)
        self.assertEqual(rep60["evidence"]["native_frames"], 60)
        self.assertFalse(rep60["evidence"]["partial"])
        self.assertEqual(len(rep60["frames"]), 60)
        self.assertEqual(rep60["frames"][0]["id"], "500")
        self.assertEqual(rep60["frames"][59]["id"], "559")
        self.assertEqual(rep60["frames"][59]["native"], f"reports/{rid60}/burst_58.png")
