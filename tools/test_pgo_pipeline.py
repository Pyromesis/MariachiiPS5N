#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Offline unit tests for tools/pgo_pipeline.py."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import pgo_pipeline


MOCK_PROFDATA_SCRIPT = """#!__PYTHON__ -S
import json
import os
from pathlib import Path
import sys

def format_show(payload: dict, topn: int) -> str:
    lines = [
        f"Instrumentation level: {payload.get('instrumentation_level', 'IR')}  entry_first = 0  instrument_loop_entries = 0",
        f"Total functions: {payload['total_functions']}",
        f"Maximum function count: {payload['max_function_count']}",
        f"Maximum internal block count: {payload['max_internal_block_count']}",
        f"Total number of blocks: {payload['total_blocks']}",
        f"Total count: {payload['total_count']}",
    ]
    top = payload.get("top_functions", [])[:topn]
    if topn > 0 and top:
        lines.append(f"Top {len(top)} functions with the largest internal block counts:")
        for fn in top:
            lines.append(f"  {fn['name']}, max count = {fn['max_count']}")
    lines.append("Detailed summary:")
    lines.append(f"Total number of blocks: {payload['total_blocks']}")
    lines.append(f"Total count: {payload['total_count']}")
    for cut in payload.get("summary_percentiles", []):
        lines.append(
            f"{cut['blocks']} blocks ({cut['blocks_pct']:.2f}%) with count >= {cut['min_count']} "
            f"account for {cut['total_count_pct']:.2f}% of the total counts."
        )
    return "\\n".join(lines) + "\\n"

args = sys.argv[1:]
if not args:
    sys.exit(2)

sub = args[0]
if sub == "show":
    topn = 10
    target = None
    for a in args[1:]:
        if a.startswith("--topn="):
            topn = int(a.split("=", 1)[1])
        elif a == "--detailed-summary":
            continue
        else:
            target = Path(a)
    if target is None or not target.is_file():
        sys.stderr.write("error: missing input\\n")
        sys.exit(1)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        sys.stderr.write(f"error: malformed profile: {exc}\\n")
        sys.exit(1)
    if payload.get("corrupt"):
        sys.stderr.write("error: corrupt profile stream\\n")
        sys.exit(1)
    sys.stdout.write(format_show(payload, topn))
    sys.exit(0)

if sub == "merge":
    log_path = os.environ.get("MOCK_PROFDATA_LOG")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(args) + "\\n")
    if os.environ.get("MOCK_MERGE_FAIL") == "1":
        sys.stderr.write("error: simulated llvm-profdata merge failure\\n")
        sys.exit(1)
    out_path = None
    weighted_inputs = []
    for a in args[1:]:
        if a.startswith("--output="):
            out_path = Path(a.split("=", 1)[1])
        elif a.startswith("--weighted-input="):
            w_str, p_str = a.split("=", 1)[1].split(",", 1)
            weighted_inputs.append((int(w_str), Path(p_str)))
        elif not a.startswith("--"):
            weighted_inputs.append((1, Path(a)))
    if out_path is None or not weighted_inputs:
        sys.stderr.write("error: missing merge output or inputs\\n")
        sys.exit(1)
    loaded = []
    for weight, path in weighted_inputs:
        data = json.loads(path.read_text(encoding="utf-8"))
        loaded.append((weight, data))
    if os.environ.get("MOCK_MERGE_BAD_SANITY") == "1":
        merged = {
            "instrumentation_level": "IR",
            "total_functions": 10,
            "max_function_count": 1,
            "max_internal_block_count": 1,
            "total_blocks": 10,
            "total_count": 5,
            "top_functions": [],
            "summary_percentiles": [],
        }
    else:
        total_functions = max(d["total_functions"] for _, d in loaded)
        total_blocks = max(d["total_blocks"] for _, d in loaded)
        total_count = sum(w * d["total_count"] for w, d in loaded)
        max_func = max(w * d["max_function_count"] for w, d in loaded)
        max_block = max(w * d["max_internal_block_count"] for w, d in loaded)
        top_map = {}
        for w, d in loaded:
            for fn in d.get("top_functions", []):
                top_map[fn["name"]] = top_map.get(fn["name"], 0) + w * fn["max_count"]
        top_list = [
            {"name": k, "max_count": v}
            for k, v in sorted(top_map.items(), key=lambda kv: kv[1], reverse=True)
        ]
        merged = {
            "instrumentation_level": "IR",
            "total_functions": total_functions,
            "max_function_count": max_func,
            "max_internal_block_count": max_block,
            "total_blocks": total_blocks,
            "total_count": total_count,
            "top_functions": top_list,
            "summary_percentiles": loaded[0][1].get("summary_percentiles", []),
        }
    out_path.write_text(json.dumps(merged), encoding="utf-8")
    sys.exit(0)

sys.exit(2)
"""

MOCK_NM_SCRIPT = """#!/bin/sh
target=""
for arg in "$@"; do
    target="$arg"
done
exec sed -n 's/^SYM://p' "$target"
"""

MOCK_CXXFILT_SCRIPT = """#!__PYTHON__ -S
import sys

MAP = {
    "_ZN9mariachii3Gpu8DrawPassEv": "mariachii::Gpu::DrawPass()",
    "_ZN9mariachii3Cpu6Step64Ev": "mariachii::Cpu::Step64()",
    "_ZN9mariachii6Kernel3SvcEv": "mariachii::Kernel::Svc()",
}
for line in sys.stdin:
    name = line.rstrip("\\n")
    sys.stdout.write(MAP.get(name, name) + "\\n")
"""


def make_profile_payload(
    *,
    level: str = "IR",
    total_functions: int = 5371,
    max_function_count: int = 2107743609,
    max_internal_block_count: int = 8286474240,
    total_blocks: int = 147824,
    total_count: int = 76221586264,
    corrupt: bool = False,
) -> dict:
    return {
        "instrumentation_level": level,
        "total_functions": total_functions,
        "max_function_count": max_function_count,
        "max_internal_block_count": max_internal_block_count,
        "total_blocks": total_blocks,
        "total_count": total_count,
        "top_functions": [
            {"name": "_ZN9mariachii3Gpu8DrawPassEv", "max_count": max_internal_block_count},
            {"name": "_ZN9mariachii3Cpu6Step64Ev", "max_count": max_function_count},
        ],
        "summary_percentiles": [
            {"blocks": 12, "blocks_pct": 0.01, "min_count": 1000000, "total_count_pct": 50.00},
            {"blocks": 420, "blocks_pct": 0.28, "min_count": 50000, "total_count_pct": 90.00},
            {"blocks": 3100, "blocks_pct": 2.10, "min_count": 1000, "total_count_pct": 99.00},
        ],
        "corrupt": corrupt,
    }


def write_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def run_cli(argv: list[str], env_overrides: dict[str, str] | None = None) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    old_env = os.environ.copy()
    if env_overrides:
        os.environ.update(env_overrides)
    try:
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            rc = pgo_pipeline.main(argv)
    finally:
        os.environ.clear()
        os.environ.update(old_env)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


class MockToolchainMixin:
    def create_toolchain(self, root: Path) -> tuple[Path, Path, Path, Path]:
        bin_dir = root / "mock_bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        profdata = write_executable(bin_dir / "llvm-profdata", MOCK_PROFDATA_SCRIPT.replace("__PYTHON__", sys.executable))
        nm = write_executable(bin_dir / "llvm-nm", MOCK_NM_SCRIPT)
        cxxfilt = write_executable(bin_dir / "llvm-cxxfilt", MOCK_CXXFILT_SCRIPT.replace("__PYTHON__", sys.executable))
        log_file = root / "merge_invocations.jsonl"
        return profdata, nm, cxxfilt, log_file

    def write_profile(self, path: Path, **kwargs) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(make_profile_payload(**kwargs)), encoding="utf-8")
        return path


class ParseProfdataShowTests(unittest.TestCase):
    def test_parse_real_format_profraw_and_profdata(self):
        sample_profraw = """\
Instrumentation level: IR  entry_first = 0  instrument_loop_entries = 0
Total functions: 5371
Maximum function count: 2107743609
Maximum internal block count: 8286474240
Total number of blocks: 147824
Total count: 76221586264
Top 2 functions with the largest internal block counts:
  _ZN9mariachii3Gpu8DrawPassEv, max count = 8286474240
  _ZN9mariachii3Cpu6Step64Ev, max count = 2107743609
Detailed summary:
Total number of blocks: 147824
Total count: 76221586264
12 blocks (0.01%) with count >= 1000000 account for 50.00% of the total counts.
420 blocks (0.28%) with count >= 50000 account for 90.00% of the total counts.
"""
        sample_profdata = sample_profraw.replace("5371", "5412").replace("76221586264", "152443172528")

        for label, text, exp_funcs, exp_total in (
            ("workload_a.profraw", sample_profraw, 5371, 76221586264),
            ("merged.profdata", sample_profdata, 5412, 152443172528),
        ):
            with self.subTest(label=label):
                summary = pgo_pipeline.parse_profdata_show(text, path=label)
                self.assertEqual(summary.path, label)
                self.assertEqual(summary.instrumentation_level, "IR")
                self.assertEqual(summary.total_functions, exp_funcs)
                self.assertEqual(summary.max_function_count, 2107743609)
                self.assertEqual(summary.max_internal_block_count, 8286474240)
                self.assertEqual(summary.total_blocks, 147824)
                self.assertEqual(summary.total_count, exp_total)
                self.assertEqual(len(summary.top_functions), 2)
                self.assertEqual(summary.top_functions[0].name, "_ZN9mariachii3Gpu8DrawPassEv")
                self.assertEqual(summary.top_functions[0].max_count, 8286474240)
                self.assertEqual(len(summary.summary_percentiles), 2)
                self.assertEqual(summary.summary_percentiles[0].blocks, 12)
                self.assertAlmostEqual(summary.summary_percentiles[0].blocks_pct, 0.01)
                self.assertEqual(summary.summary_percentiles[0].min_count, 1000000)
                self.assertAlmostEqual(summary.summary_percentiles[0].total_count_pct, 50.00)

    def test_parse_profdata_show_zero_topn_and_invalid(self):
        zero_topn = """\
Instrumentation level: IR  entry_first = 0  instrument_loop_entries = 0
Total functions: 120
Maximum function count: 500
Maximum internal block count: 800
Total number of blocks: 900
Total count: 4000
Detailed summary:
Total number of blocks: 900
Total count: 4000
"""
        summary = pgo_pipeline.parse_profdata_show(zero_topn, path="zero.profdata")
        self.assertEqual(summary.total_functions, 120)
        self.assertEqual(summary.top_functions, [])
        self.assertEqual(summary.summary_percentiles, [])

        with self.assertRaises(pgo_pipeline.ValidationFailure):
            pgo_pipeline.parse_profdata_show("not valid profdata output\n", path="bad.profraw")


class ValidateTests(unittest.TestCase, MockToolchainMixin):
    def test_validate_missing_file_returns_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profdata, _, _, _ = self.create_toolchain(root)
            rc, _, err = run_cli([
                "validate",
                str(root / "missing.profraw"),
                "--llvm-profdata", str(profdata),
            ])
            self.assertEqual(rc, 2)
            self.assertIn("does not exist", err)

    def test_validate_empty_corrupt_and_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profdata, _, _, _ = self.create_toolchain(root)

            empty = root / "workload_a.profraw"
            empty.write_bytes(b"")
            corrupt = self.write_profile(root / "workload_b.profraw", corrupt=True)
            low_funcs = self.write_profile(root / "workload_c.profraw", total_functions=12)
            low_count = self.write_profile(root / "low_count.profraw", total_count=50)
            low_peak = self.write_profile(
                root / "low_peak.profraw", max_function_count=0, max_internal_block_count=0
            )
            sample_lvl = self.write_profile(root / "sample.profraw", level="Sample")

            for name, path in (
                ("empty", empty),
                ("corrupt", corrupt),
                ("low_funcs", low_funcs),
                ("low_count", low_count),
                ("low_peak", low_peak),
                ("sample_level", sample_lvl),
            ):
                with self.subTest(case=name):
                    rc, _, _ = run_cli([
                        "validate", str(path), "--no-staleness", "--llvm-profdata", str(profdata)
                    ])
                    self.assertEqual(rc, 1)

    def test_validate_cross_input_drift_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profdata, _, _, _ = self.create_toolchain(root)
            wa = self.write_profile(root / "workload_a.profraw", total_functions=5000)
            wb = self.write_profile(root / "workload_b.profraw", total_functions=2000)

            rc_warn, out_warn, err_warn = run_cli([
                "validate", str(wa), str(wb),
                "--no-staleness", "--max-func-drift-pct", "25",
                "--llvm-profdata", str(profdata),
            ])
            self.assertEqual(rc_warn, 0)
            self.assertIn("60.00%", out_warn)
            self.assertIn("drift", err_warn)

            rc_strict, _, err_strict = run_cli([
                "validate", str(wa), str(wb),
                "--no-staleness", "--max-func-drift-pct", "25", "--strict-consistency",
                "--llvm-profdata", str(profdata),
            ])
            self.assertEqual(rc_strict, 1)
            self.assertIn("drift", err_strict)

    def test_validate_staleness_mtime_and_meta_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profdata, _, _, _ = self.create_toolchain(root)
            prof = self.write_profile(root / "workload_a.profdata")
            ref_src = root / "CMakeLists.txt"
            ref_src.write_text("# dummy source\n", encoding="utf-8")

            # Make profile strictly older than reference source.
            old_t = ref_src.stat().st_mtime - 120.0
            os.utime(prof, (old_t, old_t))

            rc_warn, _, err_warn = run_cli([
                "validate", str(prof), "--reference-path", str(ref_src),
                "--llvm-profdata", str(profdata),
            ])
            self.assertEqual(rc_warn, 0)
            self.assertIn("older than source", err_warn)

            rc_strict, _, err_strict = run_cli([
                "validate", str(prof), "--reference-path", str(ref_src),
                "--strict-staleness", "--llvm-profdata", str(profdata),
            ])
            self.assertEqual(rc_strict, 1)
            self.assertIn("older than source", err_strict)

            # Now make profile newer than reference source, but mismatch .meta.json git_rev.
            new_t = ref_src.stat().st_mtime + 120.0
            os.utime(prof, (new_t, new_t))
            meta = pgo_pipeline.meta_path_for(prof)
            meta.write_text(
                json.dumps({"git_rev": "deadbeef" * 5, "source_fingerprint": "0" * 64}),
                encoding="utf-8",
            )
            with patch("pgo_pipeline.git_state", return_value=("cafebabe" * 5, False, "1" * 64)):
                rc_meta, _, err_meta = run_cli([
                    "validate", str(prof), "--reference-path", str(ref_src),
                    "--strict-staleness", "--llvm-profdata", str(profdata),
                ])
            self.assertEqual(rc_meta, 1)
            self.assertIn("git_rev mismatch", err_meta)

            # Same git_rev, changed working tree source_fingerprint -> also detected.
            meta.write_text(
                json.dumps({"git_rev": "cafebabe" * 5, "source_fingerprint": "0" * 64}),
                encoding="utf-8",
            )
            with patch("pgo_pipeline.git_state", return_value=("cafebabe" * 5, True, "f" * 64)):
                rc_fp, _, err_fp = run_cli([
                    "validate", str(prof), "--reference-path", str(ref_src),
                    "--strict-staleness", "--llvm-profdata", str(profdata),
                ])
            self.assertEqual(rc_fp, 1)
            self.assertIn("source_fingerprint mismatch", err_fp)

    def test_validate_directory_and_json_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profdata, _, _, _ = self.create_toolchain(root)
            prof_dir = root / "profiles"
            self.write_profile(prof_dir / "workload_a.profraw", total_functions=5370)
            self.write_profile(prof_dir / "workload_b.profraw", total_functions=5380)
            self.write_profile(prof_dir / "workload_c.profraw", total_functions=5390)

            rc, out, err = run_cli([
                "validate", str(prof_dir), "--no-staleness", "--json",
                "--llvm-profdata", str(profdata),
            ])
            self.assertEqual(rc, 0, msg=err)
            parsed = json.loads(out)
            self.assertTrue(parsed["ok"])
            self.assertEqual(len(parsed["inputs"]), 3)
            self.assertIsNotNone(parsed["drift_pct"])


class MergeTests(unittest.TestCase, MockToolchainMixin):
    def test_merge_dry_run_creates_no_output_or_parent_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profdata, _, _, log_file = self.create_toolchain(root)
            wa = self.write_profile(root / "workload_a.profraw")
            wb = self.write_profile(root / "workload_b.profraw")
            out_path = root / ".deps/ps5-pgo/mariachii.profdata"

            rc, out, err = run_cli(
                [
                    "merge", str(wa), str(wb),
                    "-o", str(out_path),
                    "--no-staleness", "--dry-run",
                    "--llvm-profdata", str(profdata),
                ],
                env_overrides={"MOCK_PROFDATA_LOG": str(log_file)},
            )
            self.assertEqual(rc, 0, msg=err)
            self.assertFalse(out_path.parent.exists())
            self.assertFalse(out_path.exists())
            self.assertFalse(log_file.exists())
            self.assertIn("--num-threads=4", out)
            self.assertIn("--failure-mode=any", out)

    def test_merge_atomic_and_metadata_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profdata, _, _, log_file = self.create_toolchain(root)
            wa = self.write_profile(root / "workload_a.profraw", total_functions=5371, total_count=10000)
            wb = self.write_profile(root / "workload_b.profraw", total_functions=5380, total_count=20000)
            wc = self.write_profile(root / "workload_c.profraw", total_functions=5390, total_count=30000)
            out_path = root / ".deps/ps5-pgo/mariachii.profdata"

            with patch("pgo_pipeline.git_state", return_value=("0123456789abcdef" * 2 + "0" * 8, False, "a" * 64)):
                rc, _, err = run_cli(
                    [
                        "merge", str(wa), str(wb), str(wc),
                        "-o", str(out_path),
                        "--sparse", "--no-staleness", "--json",
                        "--llvm-profdata", str(profdata),
                    ],
                    env_overrides={"MOCK_PROFDATA_LOG": str(log_file)},
                )
            self.assertEqual(rc, 0, msg=err)
            self.assertTrue(out_path.is_file())
            meta_path = pgo_pipeline.meta_path_for(out_path)
            self.assertTrue(meta_path.is_file())

            # Verify no leftover temp files in .deps/ps5-pgo/
            leftovers = [p.name for p in out_path.parent.iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

            # Verify merge invocation flags
            invocations = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(invocations), 1)
            cmd_args = invocations[0]
            self.assertIn("--num-threads=4", cmd_args)
            self.assertIn("--failure-mode=any", cmd_args)
            self.assertIn("--sparse", cmd_args)

            # Verify .meta.json fields
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["schema_version"], 1)
            self.assertEqual(len(meta["inputs"]), 3)
            self.assertEqual(meta["merged"]["total_functions"], 5390)
            self.assertEqual(meta["merged"]["total_count"], 60000)
            self.assertEqual(meta["merged"]["sha256"], pgo_pipeline.sha256_file(out_path))

    def test_merge_cleans_up_temp_files_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profdata, _, _, _ = self.create_toolchain(root)
            wa = self.write_profile(root / "workload_a.profraw", total_count=50000)
            out_path = root / ".deps/ps5-pgo/mariachii.profdata"

            for env_key in ("MOCK_MERGE_FAIL", "MOCK_MERGE_BAD_SANITY"):
                with self.subTest(failure_mode=env_key):
                    rc, _, _ = run_cli(
                        [
                            "merge", str(wa), "-o", str(out_path),
                            "--no-staleness", "--llvm-profdata", str(profdata),
                        ],
                        env_overrides={env_key: "1"},
                    )
                    self.assertEqual(rc, 1)
                    self.assertFalse(out_path.exists())
                    self.assertFalse(pgo_pipeline.meta_path_for(out_path).exists())
                    leftovers = [p.name for p in out_path.parent.iterdir() if p.name.endswith(".tmp")]
                    self.assertEqual(leftovers, [])

    def test_merge_weighted_without_positional_and_invalid_specs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profdata, _, _, log_file = self.create_toolchain(root)
            wa = self.write_profile(root / "workload_a.profraw", total_count=10000)
            wb = self.write_profile(root / "workload_b.profraw", total_count=20000)
            out_path = root / ".deps/ps5-pgo/weighted.profdata"

            with patch("pgo_pipeline.git_state", return_value=("0" * 40, False, "0" * 64)):
                rc, out, err = run_cli(
                    [
                        "merge",
                        "--weighted", f"3,{wa}",
                        "--weighted", f"1,{wb}",
                        "-o", str(out_path),
                        "--no-staleness", "--no-metadata", "--json",
                        "--llvm-profdata", str(profdata),
                    ],
                    env_overrides={"MOCK_PROFDATA_LOG": str(log_file)},
                )
            self.assertEqual(rc, 0, msg=err)
            payload = json.loads(out)
            self.assertEqual(payload["merged"]["total_count"], 50000)
            self.assertFalse(pgo_pipeline.meta_path_for(out_path).exists())

            cmd_args = json.loads(log_file.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn(f"--weighted-input=3,{wa}", cmd_args)
            self.assertIn(str(wb), cmd_args)

            for bad_spec in (
                "missing_comma",
                f"0,{wa}",
                f"-2,{wa}",
                "2,",
                f"2,{root / 'missing.profraw'}",
            ):
                with self.subTest(bad_spec=bad_spec):
                    rc_bad, _, _ = run_cli([
                        "merge", "--weighted", bad_spec,
                        "-o", str(out_path),
                        "--llvm-profdata", str(profdata),
                    ])
                    self.assertEqual(rc_bad, 2)

            rc_empty, _, _ = run_cli(["merge", "-o", str(out_path), "--llvm-profdata", str(profdata)])
            self.assertEqual(rc_empty, 2)

            rc_jobs, _, _ = run_cli(["merge", str(wa), "-j", "0", "-o", str(out_path), "--llvm-profdata", str(profdata)])
            self.assertEqual(rc_jobs, 2)

    def test_merge_failure_mode_any_warn_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profdata, _, _, log_file = self.create_toolchain(root)
            wa = self.write_profile(root / "workload_a.profraw", total_count=10000)
            empty = root / "workload_b.profraw"
            empty.write_bytes(b"")
            out_path = root / "out/merged.profdata"

            rc_any, _, _ = run_cli(
                [
                    "merge", str(wa), str(empty),
                    "-o", str(out_path), "--failure-mode", "any",
                    "--no-staleness", "--llvm-profdata", str(profdata),
                ],
                env_overrides={"MOCK_PROFDATA_LOG": str(log_file)},
            )
            self.assertEqual(rc_any, 1)
            self.assertFalse(log_file.exists())

            for mode in ("warn", "all"):
                with self.subTest(failure_mode=mode):
                    if log_file.exists():
                        log_file.unlink()
                    if out_path.exists():
                        out_path.unlink()
                    with patch("pgo_pipeline.git_state", return_value=("0" * 40, False, "0" * 64)):
                        rc_ok, _, err_ok = run_cli(
                            [
                                "merge", str(wa), str(empty),
                                "-o", str(out_path), "--failure-mode", mode,
                                "--no-staleness", "--llvm-profdata", str(profdata),
                            ],
                            env_overrides={"MOCK_PROFDATA_LOG": str(log_file)},
                        )
                    self.assertEqual(rc_ok, 0, msg=err_ok)
                    self.assertIn(f"failure-mode={mode}", err_ok)
                    self.assertTrue(out_path.is_file())
                    cmd_args = json.loads(log_file.read_text(encoding="utf-8").splitlines()[0])
                    self.assertIn(f"--failure-mode={mode}", cmd_args)
                    self.assertIn(str(wa), cmd_args)
                    self.assertNotIn(str(empty), cmd_args)

            # All invalid under warn/all must fail exit 1.
            for mode in ("warn", "all"):
                rc_none, _, err_none = run_cli([
                    "merge", str(empty),
                    "-o", str(out_path), "--failure-mode", mode,
                    "--no-staleness", "--llvm-profdata", str(profdata),
                ])
                self.assertEqual(rc_none, 1)
                self.assertIn("Zero valid", err_none)


class ReportTests(unittest.TestCase, MockToolchainMixin):
    def test_report_text_and_json_with_and_without_demangler(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profdata, _, cxxfilt, _ = self.create_toolchain(root)
            prof = self.write_profile(root / "workload_a.profdata")
            pgo_pipeline.meta_path_for(prof).write_text(
                json.dumps({"git_rev": "abc123def456", "created_utc": "2026-12-25T00:00:00Z"}),
                encoding="utf-8",
            )

            with patch("pgo_pipeline.find_optional_demangler", return_value=cxxfilt), \
                 patch("pgo_pipeline.check_profile_staleness", return_value=[]):
                rc_text, out_text, err_text = run_cli([
                    "report", str(prof), "--topn", "5", "--llvm-profdata", str(profdata),
                ])
                self.assertEqual(rc_text, 0, msg=err_text)
                self.assertIn("mariachii::Gpu::DrawPass()", out_text)
                self.assertIn("Concentration:", out_text)
                self.assertIn("50.00% of total", out_text)
                self.assertIn("git_rev=abc123def456", out_text)

                rc_json, out_json, err_json = run_cli([
                    "report", str(prof), "--json", "--llvm-profdata", str(profdata),
                ])
                self.assertEqual(rc_json, 0, msg=err_json)
                parsed = json.loads(out_json)
                self.assertEqual(parsed["summary"]["total_functions"], 5371)
                self.assertEqual(
                    parsed["summary"]["top_functions"][0]["demangled"],
                    "mariachii::Gpu::DrawPass()",
                )

            # Without demangler (--no-demangle and missing tool fallback)
            with patch("pgo_pipeline.check_profile_staleness", return_value=["stale vs source"]):
                rc_nodem, out_nodem, err_nodem = run_cli([
                    "report", str(prof), "--no-demangle", "--check-staleness", "--llvm-profdata", str(profdata),
                ])
                self.assertEqual(rc_nodem, 0)
                self.assertIn("_ZN9mariachii3Gpu8DrawPassEv", out_nodem)
                self.assertNotIn("mariachii::Gpu::DrawPass()", out_nodem)
                self.assertIn("stale vs source", err_nodem)

            with patch("pgo_pipeline.find_optional_demangler", return_value=None), \
                 patch("pgo_pipeline.check_profile_staleness", return_value=[]):
                rc_fallback, out_fallback, _ = run_cli([
                    "report", str(prof), "--json", "--llvm-profdata", str(profdata),
                ])
                self.assertEqual(rc_fallback, 0)
                parsed_fb = json.loads(out_fallback)
                self.assertEqual(
                    parsed_fb["summary"]["top_functions"][0]["demangled"],
                    "_ZN9mariachii3Gpu8DrawPassEv",
                )

            # Missing and empty profile checks for report
            rc_missing, _, _ = run_cli(["report", str(root / "missing.profdata"), "--llvm-profdata", str(profdata)])
            self.assertEqual(rc_missing, 2)
            empty = root / "empty.profdata"
            empty.write_bytes(b"")
            rc_empty, _, _ = run_cli(["report", str(empty), "--llvm-profdata", str(profdata)])
            self.assertEqual(rc_empty, 1)


class VerifyBuildTests(unittest.TestCase, MockToolchainMixin):
    def _populate_fake_build(
        self,
        repo: Path,
        *,
        stage_dir: str,
        pgo_mode: str,
        public_build: bool,
        profile_path: Path | None = None,
        elf_bytes: bytes = b"ELF_BASE\n",
        eboot_bytes: bytes = b"EBOOT_BASE\n",
        sha_override: str | None = None,
    ) -> Path:
        bdir = repo / stage_dir
        (bdir / "bin").mkdir(parents=True, exist_ok=True)
        cache_lines = [
            f"MARIACHII_PGO_MODE:STRING={pgo_mode}",
            f"MARIACHII_PUBLIC_BUILD:BOOL={'1' if public_build else '0'}",
        ]
        if pgo_mode == "use" and profile_path is not None:
            cache_lines.append(f"MARIACHII_PGO_PROFILE:FILEPATH={profile_path}")
        (bdir / "CMakeCache.txt").write_text("\n".join(cache_lines) + "\n", encoding="utf-8")

        elf_path = bdir / "bin/mariachii-ps5"
        elf_path.write_bytes(elf_bytes)
        elf_sha = hashlib.sha256(elf_bytes).hexdigest()

        dist_dir = repo / "dist" / pgo_pipeline.TITLE_ID
        dist_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / "eboot.bin").write_bytes(eboot_bytes)
        (dist_dir / ".mariachii_sha").write_text((sha_override or elf_sha) + "\n", encoding="utf-8")
        return bdir

    def test_verify_build_dry_run_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ffmpeg_dir = root / "custom_ffmpeg"

            compare_plans = pgo_pipeline.plan_verify_build(
                mode="compare",
                public_build=True,
                ffmpeg_prefix=ffmpeg_dir,
                jobs=4,
                repo_root=root,
            )
            self.assertEqual([p.stage for p in compare_plans], ["off", "use"])
            self.assertEqual(compare_plans[0].env["PS5_PGO"], "off")
            self.assertEqual(compare_plans[0].env["MARIACHII_PUBLIC_BUILD"], "0")
            self.assertEqual(compare_plans[0].env["JOBS"], "4")
            self.assertEqual(compare_plans[0].env["MARIACHII_FFMPEG_PREFIX"], str(ffmpeg_dir))
            self.assertEqual(compare_plans[1].env["PS5_PGO"], "use")
            self.assertEqual(compare_plans[1].env["MARIACHII_PUBLIC_BUILD"], "1")
            self.assertTrue(compare_plans[1].build_dir.endswith("build/ps5-public-pgo-use"))

            full_plans = pgo_pipeline.plan_verify_build(
                mode="full",
                public_build=True,
                with_baseline=True,
                ffmpeg_prefix=ffmpeg_dir,
                jobs=4,
                repo_root=root,
            )
            self.assertEqual([p.stage for p in full_plans], ["off", "gen", "use"])
            self.assertTrue(full_plans[1].build_dir.endswith("build/ps5-pgo-gen"))
            self.assertEqual(full_plans[1].env["MARIACHII_PUBLIC_BUILD"], "0")
            self.assertTrue(full_plans[2].build_dir.endswith("build/ps5-public-pgo-use"))
            self.assertEqual(full_plans[2].env["MARIACHII_PUBLIC_BUILD"], "1")

            # CLI --dry-run --json check including --inputs merge plan
            profdata, _, _, _ = self.create_toolchain(root)
            wa = self.write_profile(root / "workload_a.profraw")
            rc, out, err = run_cli([
                "verify-build", "--mode", "full", "--dry-run", "--public-build",
                "--ffmpeg-prefix", str(ffmpeg_dir),
                "--inputs", str(wa),
                "--llvm-profdata", str(profdata), "--json",
            ])
            self.assertEqual(rc, 0, msg=err)
            parsed = json.loads(out)
            self.assertTrue(parsed["dry_run"])
            self.assertTrue(parsed["merge"]["dry_run"])
            self.assertEqual([s["stage"] for s in parsed["stages"]], ["gen", "use"])
            self.assertEqual(parsed["stages"][1]["env"]["MARIACHII_FFMPEG_PREFIX"], str(ffmpeg_dir))
            self.assertEqual(parsed["stages"][1]["env"]["MARIACHII_PUBLIC_BUILD"], "1")

            rc_conflict, _, _ = run_cli(["verify-build", "--dry-run", "--execute"])
            self.assertEqual(rc_conflict, 2)

            rc_bad_jobs, _, _ = run_cli(["verify-build", "--dry-run", "-j", "0"])
            self.assertEqual(rc_bad_jobs, 2)

    def test_detect_build_warnings(self):
        positives = [
            "gpu/stage1.cpp:12:5: warning: unused variable 'x' [-Wunused-variable]",
            "cpu/jit.cpp:44: warning: implicit conversion",
            "clang: warning: argument unused during compilation",
            "prospero-clang++: warning: optimization flag ignored",
            "prospero-lld: warning: cannot find entry symbol",
            "ld.lld: warning: alignment mismatch",
            "warning: generic driver notice",
            "CMake Warning at CMakeLists.txt:42 (message):",
        ]
        negatives = [
            "[12/140] Building CXX object gpu/CMakeFiles/gpu.dir/stage1.cpp.o",
            "gpu/stage1.cpp:12:5: note: expanded from macro 'MARIACHII_LOG'",
            "-- Configuring done (0.4s)",
            "src/warning_tracker.cpp: compiled cleanly",
        ]
        output = "\n".join(positives + negatives)
        found = pgo_pipeline.detect_build_warnings(output)
        self.assertEqual(found, positives)

    def test_verify_binary_artifact_hygiene_and_sha_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, nm, _, _ = self.create_toolchain(root)
            dist_dir = root / "dist" / pgo_pipeline.TITLE_ID
            prof = root / ".deps/ps5-pgo/mariachii.profdata"
            prof.parent.mkdir(parents=True, exist_ok=True)
            prof.write_text("prof", encoding="utf-8")

            # Clean gen build
            gen_dir = self._populate_fake_build(
                root,
                stage_dir="build/ps5-pgo-gen",
                pgo_mode="gen",
                public_build=False,
                elf_bytes=b"SYM:0000000000001000 T __llvm_profile_write_file\n",
            )
            res_gen = pgo_pipeline.verify_binary_artifact(
                "gen", gen_dir, dist_dir, expected_pgo_mode="gen", expected_public_build=False, llvm_nm=nm
            )
            self.assertTrue(res_gen.ok, msg=res_gen.errors)

            # Missing __llvm_profile_write_file in gen
            gen_bad = self._populate_fake_build(
                root,
                stage_dir="build/ps5-pgo-gen-missing",
                pgo_mode="gen",
                public_build=False,
                elf_bytes=b"SYM:0000000000001000 T main\n",
            )
            res_gen_bad = pgo_pipeline.verify_binary_artifact(
                "gen", gen_bad, dist_dir, expected_pgo_mode="gen", expected_public_build=False, llvm_nm=nm
            )
            self.assertFalse(res_gen_bad.ok)
            self.assertTrue(any("__llvm_profile_write_file" in e for e in res_gen_bad.errors))

            # Clean public use build
            use_dir = self._populate_fake_build(
                root,
                stage_dir="build/ps5-public-pgo-use",
                pgo_mode="use",
                public_build=True,
                profile_path=prof,
                elf_bytes=b"SYM:0000000000002000 T mariachii::App::Run()\n/data/mariachii/launch.txt\0",
            )
            res_use = pgo_pipeline.verify_binary_artifact(
                "use", use_dir, dist_dir,
                expected_pgo_mode="use", expected_public_build=True, expected_profile=prof, llvm_nm=nm,
            )
            self.assertTrue(res_use.ok, msg=res_use.errors)

            # Check --inspect-existing via verify_build passes cleanly, then catches stale .mariachii_sha
            res_inspect_ok = pgo_pipeline.verify_build(
                mode="use-only", profile=prof, public_build=True, inspect_existing=True,
                llvm_nm_path=nm, repo_root=root,
            )
            self.assertTrue(res_inspect_ok["ok"], msg=res_inspect_ok["errors"])

            (dist_dir / ".mariachii_sha").write_text("0" * 64 + "\n", encoding="utf-8")
            with patch.dict(pgo_pipeline.verify_build.__kwdefaults__, {"repo_root": root}), \
                 patch.dict(pgo_pipeline.plan_verify_build.__kwdefaults__, {"repo_root": root}):
                rc_stale, out_stale, _ = run_cli([
                    "verify-build", "--mode", "use-only", "--profile", str(prof),
                    "--public-build", "--inspect-existing", "--json",
                    "--llvm-nm", str(nm),
                ])
            self.assertEqual(rc_stale, 1)
            stale_payload = json.loads(out_stale)
            self.assertFalse(stale_payload["ok"])
            self.assertTrue(any("Stale staged eboot.bin" in e for e in stale_payload["errors"]))

            # Negative cases for use / public hygiene & CMakeCache
            cases = [
                (
                    "leaked_llvm_profile",
                    dict(pgo_mode="use", public_build=True, profile_path=prof,
                         elf_bytes=b"SYM:0000000000001000 T __llvm_profile_init\n"),
                    {},
                    "__llvm_profile_",
                ),
                (
                    "leaked_debug_server",
                    dict(pgo_mode="use", public_build=True, profile_path=prof,
                         elf_bytes=b"SYM:0000000000001000 T mariachii::DebugServer::Start(int)\n"),
                    {},
                    "DebugServer::Start(",
                ),
                (
                    "leaked_recording_path",
                    dict(pgo_mode="use", public_build=True, profile_path=prof,
                         elf_bytes=b"SYM:0000000000001000 T main\n/data/mariachii/capture.flag\0"),
                    {},
                    "/data/mariachii/capture.flag",
                ),
                (
                    "wrong_cmake_cache_mode",
                    dict(pgo_mode="off", public_build=True, profile_path=prof,
                         elf_bytes=b"SYM:0000000000001000 T main\n"),
                    {},
                    "MARIACHII_PGO_MODE:STRING=use",
                ),
                (
                    "wrong_cmake_cache_public_flag",
                    dict(pgo_mode="use", public_build=False, profile_path=prof,
                         elf_bytes=b"SYM:0000000000001000 T main\n"),
                    {},
                    "MARIACHII_PUBLIC_BUILD",
                ),
                (
                    "missing_cmake_cache_profile",
                    dict(pgo_mode="use", public_build=True, profile_path=None,
                         elf_bytes=b"SYM:0000000000001000 T main\n"),
                    {},
                    "MARIACHII_PGO_PROFILE",
                ),
                (
                    "build_warnings_rejected",
                    dict(pgo_mode="use", public_build=True, profile_path=prof,
                         elf_bytes=b"SYM:0000000000001000 T main\n"),
                    {"build_warnings": ["foo.cpp:1:1: warning: unused"]},
                    "warning",
                ),
            ]
            for label, pop_kw, verify_kw, expected_substr in cases:
                with self.subTest(case=label):
                    bdir = self._populate_fake_build(root, stage_dir=f"build/case_{label}", **pop_kw)
                    res = pgo_pipeline.verify_binary_artifact(
                        "use", bdir, dist_dir,
                        expected_pgo_mode="use", expected_public_build=True, expected_profile=prof,
                        llvm_nm=nm, **verify_kw,
                    )
                    self.assertFalse(res.ok)
                    self.assertTrue(any(expected_substr in e for e in res.errors), msg=res.errors)

    def test_verify_build_execute_captures_per_stage_deltas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, nm, _, _ = self.create_toolchain(root)
            prof = root / ".deps/ps5-pgo/mariachii.profdata"
            prof.parent.mkdir(parents=True, exist_ok=True)
            prof.write_text("prof", encoding="utf-8")

            build_sh = root / "tools/build.sh"
            build_sh.parent.mkdir(parents=True, exist_ok=True)
            write_executable(
                build_sh,
                """#!__PYTHON__ -S
import hashlib, os
from pathlib import Path

root = Path(__ROOT__)
mode = os.environ["PS5_PGO"]
pub = os.environ["MARIACHII_PUBLIC_BUILD"]
if pub == "1" and mode == "use":
    bdir = root / "build/ps5-public-pgo-use"
    elf_bytes = b"SYM:0000000000001000 T main\\n" + b"U" * 120
    eboot_bytes = b"EBOOT_USE" + b"U" * 80
else:
    bdir = root / "build/ps5"
    elf_bytes = b"SYM:0000000000001000 T main\\n" + b"O" * 100
    eboot_bytes = b"EBOOT_OFF" + b"O" * 60

(bdir / "bin").mkdir(parents=True, exist_ok=True)
cache = [f"MARIACHII_PGO_MODE:STRING={mode}", f"MARIACHII_PUBLIC_BUILD:BOOL={pub}"]
if mode == "use":
    cache.append(f"MARIACHII_PGO_PROFILE:FILEPATH={os.environ['MARIACHII_PGO_PROFILE']}")
(bdir / "CMakeCache.txt").write_text("\\n".join(cache) + "\\n", encoding="utf-8")
(bdir / "bin/mariachii-ps5").write_bytes(elf_bytes)

dist = root / "dist" / __TITLE_ID__
dist.mkdir(parents=True, exist_ok=True)
(dist / "eboot.bin").write_bytes(eboot_bytes)
(dist / ".mariachii_sha").write_text(hashlib.sha256(elf_bytes).hexdigest() + "\\n", encoding="utf-8")
if os.environ.get("SIMULATE_WARN") == "1":
    print("gpu/test.cpp:10:2: warning: simulated warning")
""".replace("__PYTHON__", sys.executable).replace("__ROOT__", repr(str(root))).replace("__TITLE_ID__", repr(pgo_pipeline.TITLE_ID)),
            )

            with patch("pgo_pipeline.mem_available_mib", return_value=16384):
                res = pgo_pipeline.verify_build(
                    mode="compare",
                    profile=prof,
                    public_build=True,
                    use_flock=False,
                    execute=True,
                    llvm_nm_path=nm,
                    repo_root=root,
                )
            self.assertTrue(res["ok"], msg=res["errors"])
            self.assertEqual(len(res["artifacts"]), 2)
            self.assertEqual(res["deltas"]["elf_bytes_delta"], 20)
            self.assertEqual(res["deltas"]["eboot_bytes_delta"], 20)

            with patch.dict(os.environ, {"SIMULATE_WARN": "1"}), \
                 patch("pgo_pipeline.mem_available_mib", return_value=16384):
                res_warn = pgo_pipeline.verify_build(
                    mode="use-only",
                    profile=prof,
                    public_build=True,
                    use_flock=False,
                    execute=True,
                    llvm_nm_path=nm,
                    repo_root=root,
                )
            self.assertFalse(res_warn["ok"])
            self.assertTrue(any("warning" in e for e in res_warn["errors"]))


if __name__ == "__main__":
    unittest.main()
