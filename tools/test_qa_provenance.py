#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic unit tests for tools/qa_provenance.py covering all 7 error conditions."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qa_provenance as qp


def make_report(items, scope="full", sha="aaa111", binary_changed=False, cache_key="ck1"):
    return {
        "provenance": {
            "git_rev": "deadbeef1234",
            "git_dirty": False,
            "dirty_tree_digest": "0" * 64,
            "runner_name": "synthetic-runner",
            "runner_sha256_pre": sha,
            "runner_sha256_post": sha if not binary_changed else "bbb222",
            "binary_changed": binary_changed,
            "selection_scope": scope,
            "cache_mode": "default",
        },
        "cache_key": cache_key,
        "results": items,
    }


class TestQaProvenance(unittest.TestCase):
    def test_acceptance_100_retained_plus_new_failure_and_missing(self) -> None:
        old_items = [{"id": f"case_{i:03d}", "status": "PASS"} for i in range(100)]
        prev = make_report(old_items)
        curr_items = list(old_items) + [{"id": "case_new_fail", "status": "FAIL"}]
        curr = make_report(curr_items)
        res = qp.compare_runs(prev, curr)
        self.assertEqual(res["counts"]["retained"], 100)
        self.assertEqual(res["counts"]["new_or_worsened"], 1)
        self.assertEqual(res["counts"]["missing"], 0)
        self.assertIn("new_failure", res["error_flags"])
        self.assertNotIn("missing_known_good", res["error_flags"])

        # Drop 1 old passing item -> must report missing=1 and missing_known_good.
        curr_drop = make_report(old_items[1:] + [{"id": "case_new_fail", "status": "FAIL"}])
        res2 = qp.compare_runs(prev, curr_drop)
        self.assertEqual(res2["counts"]["retained"], 99)
        self.assertEqual(res2["counts"]["missing"], 1)
        self.assertIn("missing_known_good", res2["error_flags"])

    def test_seven_error_conditions(self) -> None:
        prev = make_report([
            {"id": "keep", "status": "PASS"},
            {"id": "gone", "status": "PASS"},
            {"id": "old_fail", "status": "FAIL"},
            {"id": "fixed", "status": "FAIL"},
        ], scope="full", sha="111", cache_key="k1")
        curr = make_report([
            {"id": "keep", "status": "PASS", "cache_hit": True},
            {"id": "keep", "status": "PASS"},  # duplicate_row
            {"id": "old_fail", "status": "FAIL"},
            {"id": "fixed", "status": "PASS"},
            {"id": "boom", "status": "FAIL"},  # new_failure
        ], scope="tag:fast_smoke", sha="222", binary_changed=True, cache_key="k2")

        res = qp.compare_runs(prev, curr, expected_cache_key="k1")
        for flag in (
            "missing_known_good",
            "new_failure",
            "duplicate_row",
            "changed_binary",
            "stale_cache_hit",
            "scope_change",
        ):
            self.assertIn(flag, res["error_flags"], f"missing flag {flag}")
        self.assertEqual(res["counts"]["retained"], 1)
        self.assertEqual(res["counts"]["known_unchanged"], 1)
        self.assertEqual(res["counts"]["repaired"], 1)
        self.assertEqual(res["counts"]["missing"], 1)
        self.assertEqual(res["counts"]["new_or_worsened"], 1)

        # Missing reference condition.
        res_noref = qp.compare_runs(None, make_report([{"id": "a", "status": "PASS"}]))
        self.assertIn("missing_reference", res_noref["error_flags"])
        self.assertEqual(res_noref["counts"]["unattributed"], 1)

    def test_immutable_report_does_not_clobber_full(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            full_rep = make_report([{"id": "f1", "status": "PASS"}], scope="full")
            imm_full, conv_full = qp.write_scoped_report(rdir, "bank", full_rep, scope="full", is_full=True)
            self.assertTrue(imm_full.is_file())
            self.assertTrue(conv_full.is_file())
            self.assertTrue((rdir / "last_full_report.json").is_file())

            sub_rep = make_report([{"id": "s1", "status": "PASS"}], scope="tag:fast_smoke")
            imm_sub, conv_sub = qp.write_scoped_report(rdir, "bank", sub_rep, scope="tag:fast_smoke", is_full=False)
            self.assertNotEqual(imm_full, imm_sub)
            self.assertTrue(imm_full.is_file())
            self.assertTrue(imm_sub.is_file())
            # Convenience pointer updated to subset, full pointer preserved!
            self.assertEqual(json.loads(conv_sub.read_text())["provenance"]["selection_scope"], "tag:fast_smoke")
            self.assertEqual(json.loads((rdir / "last_full_report.json").read_text())["provenance"]["selection_scope"], "full")

    def test_finalize_detects_changed_binary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "runner"
            bin_path.write_bytes(b"v1")
            prov = qp.collect_provenance(Path(__file__).resolve().parents[1], bin_path, "full")
            self.assertFalse(prov["binary_changed"])
            bin_path.write_bytes(b"v2")
            qp.finalize_provenance(prov, bin_path)
            self.assertTrue(prov["binary_changed"])


if __name__ == "__main__":
    unittest.main()
