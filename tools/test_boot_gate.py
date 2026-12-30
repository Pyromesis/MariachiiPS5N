#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Exercise Layer 6 coverage checks without Vulkan, captures or console access."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

if __package__:
    from . import boot_gate as gate
else:
    import boot_gate as gate


class BootGateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bank = self.root / "boot"
        self.frames = self.root / "frames"
        self.corpus = self.root / "corpus"
        self.trace = self.bank / "traces/test.mboot"
        self.sequence = self.frames / "test.mseq"
        self.shader = {"hash": "a" * 64, "stage": "cs", "code_size": 4}
        self.blob = self.corpus / "blobs" / (self.shader["hash"] + ".bin")
        self.meta = self.blob.with_suffix(".meta")
        self.replay = {"total": 1, "passed": 1, "failed": 0,
                       "results": [{"id": "test", "events": 1, "checked": 1, "waived": 0, "status": "PASS",
                                    "hid_defaults": {"calls": 0, "overflow_calls": 0, "entries": []}}]}
        self.transitions = self.transition_report(2)
        self.aco = {"stage_filter": "all", "selected_inputs": 1, "total": 1, "passed": 1,
                    "ok_hashes": [self.shader["hash"]], "failed_hashes": [], "regressions": [],
                    "compile_fail": 0, "spirv_val_fail": 0, "hazard_fail": 0, "aco_fail": 0}
        self.emit_report = True

    @staticmethod
    def transition_report(n):
        maxima = [{"frame_num": 100 + i, "mae": 0.0, "max_channel_diff": 0,
                   "diff_gt20_pct": 0.0, "white_gt245_pct": 0.0} for i in range(n)]
        return {"total": 1, "passed": 1, "failed": 0, "repeat_live": 2,
                "validation_enabled": True, "from_stage1_if_present": True,
                "results": [{"id": "test", "status": "PASS", "is_mseq": True, "seq_frames": n,
                             "runs": 2 * n, "repeat_passes": 2, "repeat_live_comparisons": n,
                             "repeat_live_frame_max": maxima}]}

    def populate(self):
        for path in (self.trace, self.sequence, self.frames / "first.png", self.frames / "last.png", self.blob):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test")
        self.meta.write_text(json.dumps(self.shader))
        gate.atomic_write_json(self.bank / "manifest.json", {"entries": {"test": {
            "id": "test", "trace": "traces/test.mboot", "events": 1, "size_bytes": 4,
            "sha256": gate.sha256_file(self.trace)}}})
        gate.atomic_write_json(self.frames / "manifest.json", {"entries": {"test": {
            "id": "test", "tags": ["boot_transition"], "is_mseq": True, "mframe": "test.mseq",
            "golden_png": "last.png", "seq_goldens": ["first.png", "last.png"]}}})
        gate.atomic_write_json(self.corpus / "index.json", {"shader_count": 1, "entries": [self.shader]})

    def run_gate(self, *flags):
        # Even a successful process exit cannot prove that the requested work ran.
        def run(cmd, **kwargs):
            if "--json-out" in cmd and self.emit_report:
                path = Path(cmd[cmd.index("--json-out") + 1])
                gate.atomic_write_json(path, self.aco if "--aco-gfx1030" in cmd else self.transitions)
            return subprocess.CompletedProcess(cmd, 0, json.dumps(self.replay), "")

        out = io.StringIO()
        args = ["--bank", str(self.bank), "--mframe-bank", str(self.frames), "--corpus", str(self.corpus),
                "--boot-trace-bin", __file__, "--aco-bin", __file__, "run", "--json", *flags]
        with mock.patch.object(gate, "HEAVY_LOCK_PATH", self.root / "lock"), \
                mock.patch.object(gate, "current_git_rev", return_value="test"), \
                mock.patch.object(gate, "mem_available_mib", return_value=7000), \
                mock.patch.object(subprocess, "run", side_effect=run), contextlib.redirect_stdout(out):
            rc = gate.main(args)
        report = json.loads(out.getvalue())
        self.assertEqual(json.loads((self.bank / "reports/last_report.json").read_text()), report)
        self.assertEqual(rc, int(report["status"] == "FAIL"))
        return report

    def test_missing_and_empty_banks(self):
        for empty in (False, True):
            with self.subTest(empty=empty):
                if empty:
                    for bank in (self.bank, self.frames):
                        gate.atomic_write_json(bank / "manifest.json", {"entries": {}})
                    gate.atomic_write_json(self.corpus / "index.json", {"shader_count": 0, "entries": []})
                report = self.run_gate("--keep-going")
                self.assertEqual([r["status"] for r in report["subgates"]], ["FAIL"] * 3)
                report = self.run_gate("--allow-empty")
                self.assertEqual(report["status"], "No coverage")
                self.assertEqual([r["status"] for r in report["subgates"]], ["No coverage"] * 3)

    def test_missing_assets(self):
        self.populate()
        self.assertEqual(self.run_gate("--strict-aco")["status"], "PASS")
        for stage, path in (("6a", self.trace), ("6b", self.sequence), ("6b", self.frames / "first.png"),
                            ("6c", self.blob), ("6c", self.meta)):
            with self.subTest(stage=stage, asset=path.suffix):
                path.unlink()
                self.assertEqual(self.run_gate("--only", stage, "--strict-aco")["status"], "FAIL")
                self.assertEqual(self.run_gate("--only", stage, "--allow-empty")["status"], "FAIL")
                self.populate()

    def test_missing_rows_and_stale_reports(self):
        self.populate()
        self.assertEqual(self.run_gate()["status"], "PASS")
        self.emit_report = False
        for stage in ("6b", "6c"):
            self.assertEqual(self.run_gate("--only", stage)["status"], "FAIL")
        self.emit_report = True
        self.replay["results"][0]["id"] = "other"
        self.transitions["results"][0]["id"] = "other"
        for stage in ("6a", "6b"):
            self.assertEqual(self.run_gate("--only", stage)["status"], "FAIL")
        self.aco.update(total=0, passed=0, ok_hashes=[])
        self.assertEqual(self.run_gate("--only", "6c")["status"], "FAIL")

    def test_transition_repeat_coverage(self):
        self.populate()
        self.assertEqual(self.run_gate("--only", "6b")["status"], "PASS")
        for key, wrong in (("seq_frames", 3), ("runs", 2), ("repeat_passes", 1),
                           ("repeat_live_comparisons", 1), ("repeat_live_frame_max", [{"frame_num": 100}]),
                           ("repeat_live_frame_max", [{}, {}]),
                           ("repeat_live_frame_max", [{"frame_num": 1}, {"frame_num": 1}]),
                           ("is_mseq", False)):
            with self.subTest(field=key):
                self.transitions = self.transition_report(2)
                self.transitions["results"][0][key] = wrong
                self.assertEqual(self.run_gate("--only", "6b")["status"], "FAIL")
        for report in (self.replay, self.transition_report(3), dict(self.transition_report(2), repeat_live=1)):
            self.transitions = report
            self.assertEqual(self.run_gate("--only", "6b")["status"], "FAIL")

        # A replay can fail before rendering. Keep that failure and its entry ID.
        self.transitions = {"total": 1, "passed": 0, "failed": 1,
                            "results": [{"id": "test", "status": "FAIL"}]}
        row = self.run_gate("--only", "6b")["subgates"][0]
        self.assertEqual((row["status"], row["total"], row["failed"]), ("FAIL", 1, 1))
        self.assertIn("failed=test", row["detail"])

    def test_transition_sequence_bounds(self):
        self.populate()
        path = self.frames / "manifest.json"
        manifest = json.loads(path.read_text())
        for count, expected in ((1, "FAIL"), (64, "PASS"), (65, "FAIL")):
            with self.subTest(frames=count):
                refs = [f"frame_{i}.png" for i in range(count)]
                for name in refs:
                    (self.frames / name).write_bytes(b"test")
                manifest["entries"]["test"]["seq_goldens"] = refs
                gate.atomic_write_json(path, manifest)
                self.transitions = self.transition_report(count)
                self.assertEqual(self.run_gate("--only", "6b")["status"], expected)

    def test_partial_inventory_and_filters(self):
        self.populate()
        self.assertEqual(self.run_gate("--filter", "tes*")["status"], "PASS")
        self.assertEqual(self.run_gate("--filter", "unknown")["status"], "FAIL")
        self.trace.write_bytes(b"diff")
        self.assertEqual(self.run_gate("--only", "6a")["status"], "FAIL")
        gate.atomic_write_json(self.corpus / "aco_baseline.json", {"ok_hashes": ["b" * 64]})
        self.assertEqual(self.run_gate("--only", "6c")["status"], "FAIL")

    def set_shaders(self, *entries):
        for entry in entries:
            path = self.blob.with_name(entry["hash"] + ".bin")
            path.write_bytes(b"test")
            path.with_suffix(".meta").write_text(json.dumps(entry))
        gate.atomic_write_json(self.corpus / "index.json", {"shader_count": len(entries), "entries": entries})

    def test_aco_complete_results(self):
        self.populate()
        second = dict(self.shader, hash="b" * 64)
        self.set_shaders(self.shader, second)
        self.assertEqual(self.run_gate("--only", "6c", "--update-aco-baseline")["status"], "FAIL")
        self.assertFalse((self.corpus / "aco_baseline.json").exists())
        self.aco.update(selected_inputs=2)
        self.assertEqual(self.run_gate("--only", "6c")["status"], "FAIL")
        # A classified failure counts as work. Existing per-hash regression rules still apply.
        self.aco.update(total=2, compile_fail=1, failed_hashes=[second["hash"]])
        self.assertEqual(self.run_gate("--only", "6c")["status"], "PASS")
        self.aco["compile_fail"] = 0
        self.assertEqual(self.run_gate("--only", "6c")["status"], "FAIL")
        self.aco.update(compile_fail=1, failed_hashes=[self.shader["hash"]])
        self.assertEqual(self.run_gate("--only", "6c")["status"], "FAIL")
        self.aco["failed_hashes"] = [second["hash"]]
        gate.atomic_write_json(self.corpus / "aco_baseline.json", {"ok_hashes": [second["hash"]]})
        self.assertEqual(self.run_gate("--only", "6c")["status"], "FAIL")

    def test_aco_linked_stages_and_filters(self):
        self.populate()
        vs = dict(self.shader, stage="vs", pair_gs="b" * 64, pair_fs="c" * 64)
        gs = dict(self.shader, hash="b" * 64, stage="gs", pair_vs=vs["hash"], pair_fs="c" * 64)
        fs = dict(self.shader, hash="c" * 64, stage="fs", pair_vs=vs["hash"], pair_gs=gs["hash"],
                  origins=["sample"])
        self.set_shaders(fs, gs, vs)
        self.aco.update(selected_inputs=3)
        self.assertEqual(self.run_gate("--only", "6c")["status"], "PASS")
        self.aco.update(selected_inputs=1)
        self.assertEqual(self.run_gate("--only", "6c")["status"], "FAIL")
        self.aco.update(ok_hashes=[fs["hash"]])
        self.assertEqual(self.run_gate("--only", "6c", "--origin-filter", "amp")["status"], "PASS")
        self.aco.update(stage_filter="fs")
        self.assertEqual(self.run_gate("--only", "6c", "--stage", "fs")["status"], "PASS")
        self.aco.update(ok_hashes=[vs["hash"]])
        self.assertEqual(self.run_gate("--only", "6c", "--stage", "fs")["status"], "FAIL")
        # Same VS/FS, different GS. These are distinct pipelines.
        self.set_shaders(vs, gs, dict(fs, pair_gs=""))
        self.aco.update(stage_filter="all", selected_inputs=3)
        self.assertEqual(self.run_gate("--only", "6c")["status"], "FAIL")

    def test_missing_event_coverage(self):
        self.populate()
        self.replay["results"][0].update(checked=0, waived=1)
        self.assertEqual(self.run_gate("--only", "6a")["status"], "FAIL")
        self.replay["results"][0].update(checked=1, waived=1)
        self.assertEqual(self.run_gate("--only", "6a")["status"], "FAIL")

    def test_unclassified_hid_calls(self):
        self.populate()
        row = self.replay["results"][0]
        row["hid_defaults"] = {"calls": 1, "overflow_calls": 0, "entries": [
            {"command": 1234567, "domain": False, "object_kind": 0, "calls": 1}]}
        report = self.run_gate("--only", "6a")
        self.assertEqual(report["status"], "PASS")
        stats = report["subgates"][0]["hid_defaults"]
        self.assertEqual((stats["calls"], stats["affected_traces"], stats["overflow_calls"]), (1, 1, 0))
        self.assertEqual(stats["entries"][0]["command"], 1234567)
        row["hid_defaults"].update(overflow_calls=1)
        self.assertEqual(self.run_gate("--only", "6a")["status"], "FAIL")
        row["hid_defaults"].update(entries=[])
        report = self.run_gate("--only", "6a")
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["subgates"][0]["hid_defaults"]["overflow_calls"], 1)


if __name__ == "__main__":
    unittest.main()
