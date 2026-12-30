#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for tools/console_matrix.py (Layer 4 unattended PS5 Fat/Slim matrix runner)."""

import ftplib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import console_matrix as cm  # noqa: E402


def setUpModule():
    tmp = unittest.enterModuleContext(tempfile.TemporaryDirectory())
    unittest.enterModuleContext(mock.patch.object(cm.ps5_lock, "LOCK_PATH", Path(tmp) / "ps5.lock"))


def _make_burst_payload(frames_rgb, start_id=100):
    chunks = []
    png_blobs = []
    for arr in frames_rgb:
        buf = io.BytesIO()
        Image.fromarray(arr.astype(np.uint8), mode="RGB").save(buf, format="PNG")
        png_blobs.append(buf.getvalue())
    # Pad all PNG blobs to uniform stride (matches debug_server burst packing)
    max_len = max(len(b) for b in png_blobs)
    for idx, blob in enumerate(png_blobs):
        chunks.append(struct.pack("<Q", start_id + idx) + blob + b"\x00" * (max_len - len(blob)))
    return b"".join(chunks)


class FakeTransport:
    def __init__(self, *, fail_on=None, pass_dump=None, frame_stats=None, status=None, burst_frames=None,
                 burst_ids=None, cold_report=None, delete_fails=False, mframe_ok=True):
        self.calls = []
        self.fail_on = fail_on
        self.delete_fails = delete_fails
        self.mframe_ok = mframe_ok
        self.pass_dump_text = pass_dump or (
            "gpu_scan: PASS[10:0] slot=0 img=0x1 va=0x2 fmt=97 1920x1080x1 sh=(0x1,0x2) nan=0 inf=0\n"
            "gpu_scan:   DEPTH_ONLY PASS[11] zeta=0x3 3840x2160\n"
            "gpu_scan: PASS[12:0] slot=1 img=0x4 va=0x5 fmt=44 1920x1080x1 sh=(0x3,0x4) nan=0 inf=0\n"
            "gpu_scan: === SUMMARY nan_producers=0 inf_producers=0 mip_feedback=0 ===\n"
        )
        self.frame_stats_obj = frame_stats or {
            "frames": 300,
            "avg_fps": 60.0,
            "p95_ms": 16.67,
            "p99_ms": 16.72,
            "p99_fps": 59.81,
            "max_ms": 16.90,
            "drops": 0,
        }
        self.status_obj = status or {"present": 1200, "dm_free_mib": 2450, "draws": 2800, "passes": 128}
        self.cold_report_obj = cold_report or {
            "compile_stall_ms": 120.5,
            "sass_gfx_ms": 40.0,
            "gpl_vs_ms": 15.0,
            "gpl_fs_ms": 35.0,
            "aco_cs_ms": 12.0,
            "aco_mesh_ms": 18.5,
            "async_deferred_draws": 3,
        }
        if burst_frames is None:
            base = np.full((120, 200, 3), 100, dtype=np.uint8)
            burst_frames = [base.copy() for _ in range(4)]
        self.burst_frames = burst_frames
        self.burst_ids = burst_ids

    def upload_launch_txt(self, rom, remote_path=cm.DEFAULT_LAUNCH_PATH):
        self.calls.append(("upload_launch_txt", rom, remote_path))
        if self.fail_on == "upload":
            raise RuntimeError("ftp upload failed")

    def launch_title(self, spec):
        self.calls.append(("launch_title", spec.id))
        if self.fail_on == "launch":
            raise RuntimeError("ps5vkctl launch failed")
        return "launched"

    def wait_for_debug_server(self, timeout_s):
        self.calls.append(("wait_for_debug_server", timeout_s))
        return self.fail_on != "wait"

    def engage_ps5_fat(self):
        self.calls.append(("engage_ps5_fat",))
        return {"active": True, "sim_dm_ballast_actual_mib": 2048, "sim_gpu_scale_pct": 145}

    def clear_caches(self):
        self.calls.append(("clear_caches",))
        return {"ok": True, "deleted_count": 4}

    def soft_restart(self):
        self.calls.append(("soft_restart",))
        return {"ok": True, "soft_restart_ms": 10200.0}

    def cold_report(self):
        self.calls.append(("cold_report",))
        return dict(self.cold_report_obj)

    def send_cmd(self, cmd, timeout=20.0):
        self.calls.append(("send_cmd", cmd))
        if cmd == "frame_stats reset":
            return ("text", "ok\n")
        if cmd == "status":
            return ("text", json.dumps(self.status_obj))
        if cmd == "frame_stats dump":
            return ("text", json.dumps(self.frame_stats_obj))
        if cmd == "pass_dump":
            if self.fail_on == "pass_dump":
                raise RuntimeError("pass_dump timeout")
            return ("text", self.pass_dump_text)
        if cmd.startswith("burst "):
            count = int(cmd.split()[1])
            frames = self.burst_frames[:count]
            payload = _make_burst_payload(frames, start_id=50)
            if self.burst_ids is not None:
                # Patch frame IDs inside uniform-stride payload.
                stride = len(payload) // len(frames)
                patched = bytearray(payload)
                for idx, fid in enumerate(self.burst_ids[:len(frames)]):
                    struct.pack_into("<Q", patched, idx * stride, fid)
                payload = bytes(patched)
            return ("bin", payload)
        if cmd.startswith("pad "):
            return ("text", "pad ok\n")
        if cmd == "quit":
            return ("text", "quit sent\n")
        raise AssertionError(f"unexpected cmd: {cmd}")

    def kill_title(self):
        self.calls.append(("kill_title",))

    def delete_launch_txt(self, remote_path=cm.DEFAULT_LAUNCH_PATH):
        self.calls.append(("delete_launch_txt", remote_path))
        if self.delete_fails:
            raise RuntimeError("delete failed")

    def capture_mframe_bank(self, capture_id):
        self.calls.append(("capture_mframe_bank", capture_id))
        return {
            "requested": True,
            "id": capture_id,
            "ok": self.mframe_ok,
            "error": "" if self.mframe_ok else "capture failed",
        }


class ConsoleMatrixTests(unittest.TestCase):
    def test_manifest_init_parse_and_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "matrix_manifest.json"
            self.assertEqual(cm.main(["init-manifest", "--manifest", str(mpath)]), 0)
            self.assertTrue(mpath.is_file())
            # Refuses overwrite without --force
            self.assertEqual(cm.main(["init-manifest", "--manifest", str(mpath)]), 2)
            self.assertEqual(cm.main(["init-manifest", "--manifest", str(mpath), "--force"]), 0)

            specs, meta = cm.load_manifest(mpath)
            self.assertEqual(meta["title_id"], "PPSA99021")
            self.assertEqual(len(specs), 3)
            self.assertEqual(len(cm.filter_workloads(specs, tag="triad")), 3)
            self.assertEqual([s.id for s in cm.filter_workloads(specs, glob_pattern="*_02")], ["workload_02"])
            self.assertEqual([s.id for s in cm.filter_workloads(specs, tag="stress")], ["workload_03"])

    def test_manifest_validation_rejects_bad_entries(self):
        with self.assertRaises(ValueError):
            cm.parse_manifest({"workloads": []})
        with self.assertRaises(ValueError):
            cm.parse_manifest({"workloads": [{"id": "a", "rom": "a.nup"}, {"id": "a", "rom": "b.nup"}]})
        with self.assertRaises(ValueError):
            cm.parse_manifest({"workloads": [{"id": "a", "rom": "a.nup", "burst_count": 3}]})

    def test_parse_pass_dump_ignores_depth_only_and_small_trailing_pass(self):
        text = (
            "gpu_scan: PASS[50:0] slot=1 img=0x1 va=0x2 fmt=97 1920x1080x1 nan=0 inf=0\n"
            "gpu_scan:   DEPTH_ONLY PASS[51] zeta=0x9 3840x2160 draws=10\n"
            "gpu_scan: PASS[52:0] slot=2 img=0x3 va=0x4 fmt=100 1x1x1 nan=0 inf=0\n"
            "gpu_scan: PASS[53:0] slot=3 img=0x5 va=0x6 fmt=122 1280x720x1 nan=2 inf=1\n"
            "gpu_scan: === SUMMARY nan_producers=3 inf_producers=1 mip_feedback=0 ===\n"
        )
        pd = cm.parse_pass_dump(text)
        self.assertEqual((pd["main_rt_w"], pd["main_rt_h"]), (1920, 1080))
        self.assertEqual((pd["last_rt_w"], pd["last_rt_h"]), (1280, 720))
        self.assertEqual(pd["nan_producers"], 3)
        self.assertEqual(pd["inf_producers"], 1)
        self.assertEqual(pd["pass_count"], 3)

    def test_parse_pass_dump_header_fallback(self):
        text = "PASS[42] f100 rt0=0x81000000(1600x900,cnt=1) zeta=0x82000000 draws=10\n"
        pd = cm.parse_pass_dump(text)
        self.assertEqual((pd["main_rt_w"], pd["main_rt_h"]), (1600, 900))
        self.assertEqual(pd["nan_producers"], 0)

    def test_compute_burst_metrics_excludes_overlay_and_detects_flicker(self):
        # Uniform frame except blinking top-left overlay (0..170, 0..95) -> should pass cleanly.
        frames_clean = []
        for i in range(6):
            img = np.full((200, 320, 3), 120, dtype=np.uint8)
            img[0:95, 0:170, :] = 255 if (i % 2 == 0) else 0
            frames_clean.append(img)
        m_clean = cm.compute_burst_metrics(frames_clean, list(range(10, 16)), overlay_exclude=(0, 0, 170, 95))
        self.assertTrue(m_clean["consecutive"])
        self.assertAlmostEqual(m_clean["luma_range"], 0.0, places=4)
        self.assertAlmostEqual(m_clean["even_odd"], 0.0, places=4)
        self.assertAlmostEqual(m_clean["tmae"], 0.0, places=4)

        # Alternating full-frame flicker (+2 luma on odd frames) -> detected in all 3 metrics.
        frames_flicker = []
        for i in range(6):
            val = 120 if (i % 2 == 0) else 122
            frames_flicker.append(np.full((120, 200, 3), val, dtype=np.uint8))
        m_fl = cm.compute_burst_metrics(frames_flicker, list(range(10, 16)), overlay_exclude=(0, 0, 40, 20))
        self.assertAlmostEqual(m_fl["luma_range"], 2.0, places=3)
        self.assertAlmostEqual(m_fl["even_odd"], 2.0, places=3)
        self.assertAlmostEqual(m_fl["even_odd_detrended"], 2.0, places=3)
        self.assertAlmostEqual(m_fl["tmae"], 2.0, places=3)

        # Monotonic fade (+2/frame) -> zero detrended period-2 and period-3 flicker.
        frames_ramp = [np.full((120, 200, 3), 100 + 2 * i, dtype=np.uint8) for i in range(6)]
        m_ramp = cm.compute_burst_metrics(frames_ramp, list(range(10, 16)), overlay_exclude=(0, 0, 40, 20))
        self.assertAlmostEqual(m_ramp["even_odd_detrended"], 0.0, places=4)
        self.assertAlmostEqual(m_ramp["period3_diff"], 0.0, places=4)

        # Monotonic fade + alternating flicker (+2 on odd frames) -> exact 2.0 detrended flicker.
        frames_ramp_fl = [
            np.full((120, 200, 3), 100 + 2 * i + (2 if (i % 2 == 1) else 0), dtype=np.uint8)
            for i in range(6)
        ]
        m_rfl = cm.compute_burst_metrics(frames_ramp_fl, list(range(10, 16)), overlay_exclude=(0, 0, 40, 20))
        self.assertAlmostEqual(m_rfl["even_odd_detrended"], 2.0, places=3)

        # Period-3 cyclic glitch (+6 every 3rd frame) -> caught by period3_diff.
        frames_p3 = [
            np.full((120, 200, 3), 126 if (i % 3 == 2) else 120, dtype=np.uint8)
            for i in range(14)
        ]
        m_p3 = cm.compute_burst_metrics(frames_p3, list(range(10, 24)), overlay_exclude=(0, 0, 40, 20))
        self.assertGreater(m_p3["period3_diff"], 5.0)
        self.assertAlmostEqual(m_p3["even_odd_detrended"], 0.0, places=3)

        # Non-consecutive frame IDs flagged.
        m_gap = cm.compute_burst_metrics(frames_clean, [10, 11, 13, 14, 15, 16])
        self.assertFalse(m_gap["consecutive"])

    def test_parse_gameplay_steps(self):
        self.assertEqual(cm.parse_gameplay_step("pad A 140"), [("pad", "pad A 140", 140)])
        self.assertEqual(cm.parse_gameplay_step("wait 500"), [("sleep", 500)])
        self.assertEqual(
            cm.parse_gameplay_step({"btn": "X", "ms": 200, "ls": "0.1,0.5", "player": 2}),
            [("pad", "pad p2 X 200 0.1,0.5", 200)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "route.inp"
            sp.write_text("NONE 300 0.0,0.5 0,0\nX 120\n", encoding="utf-8")
            actions = cm.parse_gameplay_step(f"script:{sp}")
            self.assertEqual(actions, [
                ("pad", "pad NONE 300 0.0,0.5 0,0", 300),
                ("pad", "pad X 120", 120),
            ])

    def test_run_single_workload_pass_cold_cache_and_cleanup(self):
        spec = cm.WorkloadSpec(
            id="workload_01",
            rom="workload_01.nup",
            tags=["triad"],
            boot_wait_s=0.0,
            measure_wait_s=0.0,
            gameplay_inputs=["pad A 140", "wait 100"],
            min_rt_w=1920,
            min_rt_h=1080,
            burst_count=4,
            capture_mframe_id="w1_scene",
        )
        tr = FakeTransport()
        with tempfile.TemporaryDirectory() as tmp:
            res = cm.run_single_workload(
                spec, tr, Path(tmp), cold_cache=True, capture_bank=True, sleep_fn=lambda _: None
            )
            self.assertTrue(res["passed"], res["failures"])
            self.assertEqual(res["cleanup_errors"], [])
            self.assertIn("cold_report", res)
            self.assertTrue(res["mframe_capture"]["ok"])
            self.assertTrue((Path(tmp) / "bursts" / "workload_01" / "frame_00000050.png").is_file())

            # Verify ordering: upload -> launch -> wait -> ps5_fat -> clear_caches -> soft_restart -> ... -> delete_launch_txt
            names = [c[0] for c in tr.calls]
            self.assertEqual(names[0], "upload_launch_txt")
            self.assertEqual(names[1], "launch_title")
            self.assertEqual(names[2], "wait_for_debug_server")
            self.assertEqual(names[3], "engage_ps5_fat")
            self.assertEqual(names[4], "clear_caches")
            self.assertEqual(names[5], "soft_restart")
            self.assertIn(("capture_mframe_bank", "w1_scene"), tr.calls)
            self.assertEqual(names[-1], "delete_launch_txt")

    def test_run_single_workload_cleanup_runs_on_failure(self):
        spec = cm.WorkloadSpec(id="w_fail", rom="w_fail.nup", boot_wait_s=0.0, measure_wait_s=0.0, burst_count=4)
        tr = FakeTransport(fail_on="pass_dump")
        with tempfile.TemporaryDirectory() as tmp:
            res = cm.run_single_workload(spec, tr, Path(tmp), sleep_fn=lambda _: None)
            self.assertFalse(res["passed"])
            self.assertTrue(any("pass_dump timeout" in f for f in res["failures"]))
            self.assertIn(("send_cmd", "quit"), tr.calls)
            self.assertIn(("kill_title",), tr.calls)
            self.assertEqual(tr.calls[-1], ("delete_launch_txt", cm.DEFAULT_LAUNCH_PATH))

    def test_run_single_workload_cleanup_runs_on_launch_failure(self):
        spec = cm.WorkloadSpec(id="w_launch", rom="w_launch.nup", boot_wait_s=0.0, measure_wait_s=0.0, burst_count=4)
        tr = FakeTransport(fail_on="launch")
        with tempfile.TemporaryDirectory() as tmp:
            res = cm.run_single_workload(spec, tr, Path(tmp), sleep_fn=lambda _: None)
            self.assertFalse(res["passed"])
            self.assertNotIn(("kill_title",), tr.calls)
            self.assertEqual(tr.calls[-1], ("delete_launch_txt", cm.DEFAULT_LAUNCH_PATH))

    def test_gate_failures_all_conditions(self):
        spec = cm.WorkloadSpec(
            id="w_gates",
            rom="w.nup",
            min_rt_w=1920,
            min_rt_h=1080,
            expect_fps=59.0,
            max_p99_ms=16.85,
            max_luma_range=0.40,
            max_even_odd=0.10,
            max_tmae=1.0,
            min_dm_free_mib=2000,
        )
        bad = {
            "frame_stats": {"frames": 100, "avg_fps": 55.2, "p99_ms": 18.4},
            "pass_dump": {"main_rt_w": 1280, "main_rt_h": 720, "nan_producers": 2},
            "burst": {"consecutive": False, "luma_range": 0.9, "even_odd": 0.3, "tmae": 1.5},
            "status": {"dm_free_mib": 1500},
            "mframe_capture": {"requested": True, "ok": False, "error": "boom"},
        }
        failures = cm.evaluate_workload_gates(spec, bad)
        joined = "\n".join(failures)
        for token in (
            "avg_fps", "p99_ms", "main_rt=1280x720", "nan_producers=2",
            "not consecutive", "luma_range", "even_odd", "tmae",
            "dm_free_mib=1500", "mframe_capture failed",
        ):
            self.assertIn(token, joined)

        # Smooth lighting ramp (high luma_range, near-zero detrended flicker) must not false-positive.
        ramp_ok = {
            "frame_stats": {"frames": 100, "avg_fps": 60.0, "p99_ms": 16.7},
            "pass_dump": {"main_rt_w": 1920, "main_rt_h": 1080, "nan_producers": 0},
            "burst": {
                "consecutive": True,
                "luma_range": 2.4,
                "even_odd": 0.2,
                "even_odd_detrended": 0.003,
                "period3_diff": 0.004,
                "tmae": 0.25,
            },
            "status": {"dm_free_mib": 3200},
        }
        self.assertEqual(cm.evaluate_workload_gates(spec, ramp_ok), [])

    def test_matrix_outputs_json_scorecard_and_report_subcommand(self):
        specs = [
            cm.WorkloadSpec(id="workload_01", rom="w1.nup", boot_wait_s=0.0, measure_wait_s=0.0, burst_count=4),
            cm.WorkloadSpec(id="workload_02", rom="w2.nup", boot_wait_s=0.0, measure_wait_s=0.0, burst_count=4),
        ]
        tr = FakeTransport()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            report = cm.run_matrix(
                specs, {"title_id": "PPSA99021"}, tr, out_dir,
                host="192.0.2.1", manifest_path=Path(tmp) / "m.json",
                cold_cache=True, sleep_fn=lambda _: None,
            )
            self.assertTrue(report["passed"])
            rjson = out_dir / "matrix_report.json"
            rmd = out_dir / "matrix_scorecard.md"
            self.assertTrue(rjson.is_file())
            self.assertTrue(rmd.is_file())
            md_text = rmd.read_text(encoding="utf-8")
            self.assertIn("PASS", md_text)
            self.assertIn("workload_01", md_text)
            self.assertIn("Cold-Cache Compile Telemetry", md_text)

            # Test `report` subcommand
            rerender = Path(tmp) / "rerender.md"
            buf = io.StringIO()
            with mock.patch.object(sys, "stdout", buf):
                rc = cm.main(["report", str(rjson), "--out", str(rerender)])
            self.assertEqual(rc, 0)
            self.assertEqual(rerender.read_text(encoding="utf-8"), md_text)

    def test_ftp_upload_and_delete_accepts_226_and_never_calls_nlst(self):
        fake_ftp = mock.MagicMock()
        fake_ftp.__enter__.return_value = fake_ftp
        fake_ftp.sendcmd.side_effect = ftplib.error_reply("226 File deleted")
        def retrieve(cmd, callback):
            if not fake_ftp.storbinary.called:
                raise ftplib.error_perm("550 Not found")
            callback(b"workload_01.nup\n")
        fake_ftp.retrbinary.side_effect = retrieve
        with mock.patch.object(ftplib, "FTP", return_value=fake_ftp), \
                mock.patch.object(cm.ConsoleTransport, "ps5vkctl", return_value="ok idle"):
            tr = cm.ConsoleTransport("192.0.2.1")
            tr.upload_launch_txt("workload_01.nup")
            tr.delete_launch_txt()
        fake_ftp.nlst.assert_not_called()
        fake_ftp.storbinary.assert_called_once()
        fake_ftp.sendcmd.assert_called_once_with("DELE /data/mariachii/launch.txt")

    def test_busy_or_unknown_app_does_not_write_or_close(self):
        for status in ("ok running app=33 title=" + cm.DEFAULT_TITLE_ID, "err", "", TimeoutError()):
            with self.subTest(status=status), mock.patch.object(ftplib, "FTP") as ftp, \
                    mock.patch.object(cm.ConsoleTransport, "ps5vkctl", side_effect=[status]) as ctl:
                tr = cm.ConsoleTransport("192.0.2.1")
                result = cm.run_single_workload(cm.WorkloadSpec("one", "one.nup"), tr, Path("."))
                self.assertTrue(result["console_occupied"])
                self.assertFalse(result["passed"])
                ctl.assert_called_once_with("status", timeout=10)
                ftp.assert_not_called()

    def test_shortcut_restored_on_failed_launch_but_other_writers_win(self):
        for changed in (False, True):
            with self.subTest(changed=changed), mock.patch.object(ftplib, "FTP") as ftp, \
                    mock.patch.object(cm.ConsoleTransport, "ps5vkctl",
                                      side_effect=["ok idle", "ok running app=77 title=OTHER"]) as ctl:
                conn = ftp.return_value.__enter__.return_value
                old = b"old.nup\r\nextra settings\n"
                seen = iter([old, b"other.nup\n" if changed else b"one.nup\n"])
                conn.retrbinary.side_effect = lambda cmd, cb: cb(next(seen))
                tr = cm.ConsoleTransport("192.0.2.1")
                result = cm.run_single_workload(cm.WorkloadSpec("one", "one.nup"), tr, Path("."))
                self.assertTrue(result["console_occupied"])
                self.assertEqual(bool(result["cleanup_errors"]), changed)
                writes = [call.args[1].getvalue() for call in conn.storbinary.call_args_list]
                self.assertEqual(writes, [b"one.nup\n"] if changed else [b"one.nup\n", old])
                conn.sendcmd.assert_not_called()
                self.assertEqual(ctl.call_count, 2)

    def test_cli_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "m.json"
            cm.main(["init-manifest", "--manifest", str(mpath)])
            buf = io.StringIO()
            with mock.patch.object(sys, "stdout", buf):
                rc = cm.main(["run", "--manifest", str(mpath), "--tag", "smoke", "--dry-run"])
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertTrue(plan["dry_run"])
            self.assertEqual([w["id"] for w in plan["workloads"]], ["workload_01"])

    def test_classify_failure_buckets_and_triage_summary(self):
        buckets = cm.classify_failure_buckets(
            [
                "main_rt=1280x720 < min_rt=1920x1080",
                "nan_producers=2 > 0",
                "avg_fps=55.10 < expect_fps=59.00",
                "luma_range=0.800 > max_luma_range=0.400",
                "dm_free_mib=1500 < min_dm_free_mib=2000",
                "error: ps5vkctl launch failed",
            ],
            cleanup_errors=["delete_launch_txt: timeout"],
        )
        self.assertEqual(buckets, [
            "[RT/NaN]",
            "[Perf/FramePacing]",
            "[Flicker/Burst]",
            "[Memory/DM]",
            "[Transport/Launch]",
            "[Cleanup]",
        ])

        # Ensure words containing "nan" substring (like "maintenance") do not trigger [RT/NaN]
        self.assertEqual(
            cm.classify_failure_buckets(["error: maintenance timeout"]),
            ["[Transport/Launch]"],
        )

        # Scorecard renders ## Triage Summary even on legacy reports without stored triage_buckets
        legacy_report = {
            "timestamp": "2026-12-25T00:00:00Z",
            "host": "192.0.2.1",
            "cold_cache": False,
            "passed": False,
            "meta": {"manifest_path": "m.json"},
            "workloads": [
                {
                    "id": "w_rt",
                    "passed": False,
                    "failures": ["nan_producers=1 > 0"],
                    "cleanup_errors": [],
                    "frame_stats": {"avg_fps": 60.0, "low_1pct_fps": 59.0, "p99_ms": 16.7, "drops": 0},
                    "pass_dump": {"main_rt_w": 1920, "main_rt_h": 1080, "nan_producers": 1},
                    "burst": {"luma_range": 0.0, "even_odd": 0.0, "tmae": 0.0},
                    "status": {"dm_free_mib": 2400},
                },
                {
                    "id": "w_perf",
                    "passed": False,
                    "failures": ["avg_fps=52.00 < expect_fps=59.00"],
                    "cleanup_errors": ["kill_title: oops"],
                    "frame_stats": {"avg_fps": 52.0, "low_1pct_fps": 48.0, "p99_ms": 20.5, "drops": 3},
                    "pass_dump": {"main_rt_w": 1920, "main_rt_h": 1080, "nan_producers": 0},
                    "burst": {"luma_range": 0.0, "even_odd": 0.0, "tmae": 0.0},
                    "status": {"dm_free_mib": 2400},
                },
            ],
        }
        md = cm.render_scorecard_md(legacy_report)
        self.assertIn("## Triage Summary", md)
        self.assertIn("- **[RT/NaN]** (1): `w_rt`", md)
        self.assertIn("- **[Perf/FramePacing]** (1): `w_perf`", md)
        self.assertIn("- **[Cleanup]** (1): `w_perf`", md)

        # Verify run_matrix emits top-level and per-workload triage_buckets
        specs = [cm.WorkloadSpec(id="w_fail", rom="w.nup", boot_wait_s=0.0, measure_wait_s=0.0, burst_count=4)]
        tr = FakeTransport(fail_on="pass_dump", delete_fails=True)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            rep = cm.run_matrix(
                specs, {"title_id": "PPSA99021"}, tr, out_dir,
                host="192.0.2.1", manifest_path=Path(tmp) / "m.json", sleep_fn=lambda _: None,
            )
            self.assertFalse(rep["passed"])
            self.assertEqual(rep["workloads"][0]["triage_buckets"], ["[Transport/Launch]", "[Cleanup]"])
            self.assertEqual(rep["triage_buckets"], {
                "[Transport/Launch]": ["w_fail"],
                "[Cleanup]": ["w_fail"],
            })

    def test_compare_subcommand_deltas_and_fail_on_regression(self):
        baseline = {
            "timestamp": "2026-12-24T00:00:00Z",
            "passed": False,
            "workloads": [
                {
                    "id": "w_reg",
                    "passed": True,
                    "failures": [],
                    "cleanup_errors": [],
                    "frame_stats": {"avg_fps": 60.0, "low_1pct_fps": 59.5, "p99_ms": 16.7},
                    "pass_dump": {"main_rt_w": 1920, "main_rt_h": 1080, "nan_producers": 0},
                    "burst": {"luma_range": 0.05, "even_odd": 0.01, "tmae": 0.02},
                    "status": {"dm_free_mib": 2500},
                    "cold_report": {"compile_stall_ms": 120.0},
                },
                {
                    "id": "w_imp",
                    "passed": False,
                    "failures": ["avg_fps=54.00 < expect_fps=59.00"],
                    "cleanup_errors": [],
                    "frame_stats": {"avg_fps": 54.0, "low_1pct_fps": 50.0, "p99_ms": 20.0},
                    "pass_dump": {"main_rt_w": 1280, "main_rt_h": 720, "nan_producers": 2},
                    "burst": {"luma_range": 0.50, "even_odd": 0.20, "tmae": 1.20},
                    "status": {"dm_free_mib": 1900},
                    "cold_report": {"compile_stall_ms": 250.0},
                },
            ],
        }
        current = {
            "timestamp": "2026-12-25T00:00:00Z",
            "passed": False,
            "workloads": [
                {
                    "id": "w_reg",
                    "passed": False,
                    "failures": ["nan_producers=1 > 0", "main_rt=1280x720 < min_rt=1920x1080"],
                    "cleanup_errors": [],
                    "frame_stats": {"avg_fps": 55.5, "low_1pct_fps": 51.0, "p99_ms": 19.2},
                    "pass_dump": {"main_rt_w": 1280, "main_rt_h": 720, "nan_producers": 1},
                    "burst": {"luma_range": 0.35, "even_odd": 0.09, "tmae": 0.42},
                    "status": {"dm_free_mib": 2200},
                    "cold_report": {"compile_stall_ms": 185.5},
                },
                {
                    "id": "w_imp",
                    "passed": True,
                    "failures": [],
                    "cleanup_errors": [],
                    "frame_stats": {"avg_fps": 60.0, "low_1pct_fps": 59.8, "p99_ms": 16.7},
                    "pass_dump": {"main_rt_w": 1920, "main_rt_h": 1080, "nan_producers": 0},
                    "burst": {"luma_range": 0.05, "even_odd": 0.01, "tmae": 0.05},
                    "status": {"dm_free_mib": 2400},
                    "cold_report": {"compile_stall_ms": 110.0},
                },
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            bpath = Path(tmp) / "base.json"
            cpath = Path(tmp) / "cur.json"
            out_md = Path(tmp) / "diff.md"
            out_json = Path(tmp) / "diff.json"
            bpath.write_text(json.dumps(baseline), encoding="utf-8")
            cpath.write_text(json.dumps(current), encoding="utf-8")

            # Without --fail-on-regression -> exit 0
            buf = io.StringIO()
            with mock.patch.object(sys, "stdout", buf):
                rc0 = cm.main(["compare", str(bpath), str(cpath), "--out", str(out_md), "--json-out", str(out_json)])
            self.assertEqual(rc0, 0)
            self.assertTrue(out_md.is_file())
            self.assertTrue(out_json.is_file())

            diff = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(diff["regressions"]), 1)
            self.assertEqual(diff["regressions"][0]["id"], "w_reg")
            self.assertEqual(len(diff["improvements"]), 1)
            self.assertEqual(diff["improvements"][0]["id"], "w_imp")

            by_id = {w["id"]: w for w in diff["workloads"]}
            w_reg = by_id["w_reg"]
            self.assertEqual(w_reg["transition"], "PASS->FAIL")
            self.assertTrue(w_reg["regressed"])
            d_reg = w_reg["deltas"]
            self.assertAlmostEqual(d_reg["avg_fps"], -4.5, places=3)
            self.assertAlmostEqual(d_reg["p99_ms"], 2.5, places=3)
            self.assertAlmostEqual(d_reg["low_1pct_fps"], -8.5, places=3)
            self.assertEqual(d_reg["dm_free_mib"], -300)
            self.assertAlmostEqual(d_reg["luma_range"], 0.30, places=4)
            self.assertAlmostEqual(d_reg["even_odd"], 0.08, places=4)
            self.assertAlmostEqual(d_reg["tmae"], 0.40, places=4)
            self.assertEqual(d_reg["nan_producers"], 1)
            self.assertTrue(d_reg["main_rt"]["shrunk"])
            self.assertAlmostEqual(d_reg["cold_report"]["compile_stall_ms"], 65.5, places=3)

            w_imp = by_id["w_imp"]
            self.assertEqual(w_imp["transition"], "FAIL->PASS")
            self.assertTrue(w_imp["improved"])
            self.assertAlmostEqual(w_imp["deltas"]["cold_report"]["compile_stall_ms"], -140.0, places=3)

            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("REGRESSED", md_text)
            self.assertIn("PASS->FAIL", md_text)
            self.assertIn("FAIL->PASS", md_text)
            self.assertIn("## Regressions", md_text)
            self.assertIn("## Improvements", md_text)

            # With --fail-on-regression -> exit 1 when regressions exist
            buf2 = io.StringIO()
            with mock.patch.object(sys, "stdout", buf2):
                rc1 = cm.main(["compare", str(bpath), str(cpath), "--fail-on-regression"])
            self.assertEqual(rc1, 1)

            # Clean improvement-only compare passes --fail-on-regression
            b_clean = Path(tmp) / "base_clean.json"
            b_clean.write_text(json.dumps({"passed": False, "workloads": [baseline["workloads"][1]]}), encoding="utf-8")
            c_clean = Path(tmp) / "cur_clean.json"
            c_clean.write_text(json.dumps({"passed": True, "workloads": [current["workloads"][1]]}), encoding="utf-8")
            buf3 = io.StringIO()
            with mock.patch.object(sys, "stdout", buf3):
                rc_ok = cm.main(["compare", str(b_clean), str(c_clean), "--fail-on-regression"])
            self.assertEqual(rc_ok, 0)
            self.assertIn("IMPROVED", buf3.getvalue())


if __name__ == "__main__":
    unittest.main()
