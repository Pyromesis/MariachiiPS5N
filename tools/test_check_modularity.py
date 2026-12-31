#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

"""Unit tests for tools/check_modularity.py covering line/byte ceilings and edge cases."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_modularity as cm  # noqa: E402


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args],
        cwd=str(cwd),
        text=True,
        stderr=subprocess.STDOUT,
    )


def _init_repo(repo: Path) -> None:
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")


def _write_and_track(repo: Path, rel: str, data: bytes) -> None:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    _git(repo, "add", rel)


class CheckModularityTest(unittest.TestCase):
    def test_exact_2800_and_2801_lines(self) -> None:
        ok = cm.measure("gpu/exact.cpp", b"x\n" * 2800)
        self.assertEqual(ok.lines, 2800)
        self.assertEqual(ok.violations(), [])

        bad = cm.measure("gpu/over.cpp", b"x\n" * 2801)
        self.assertEqual(bad.lines, 2801)
        self.assertEqual(len(bad.violations()), 1)
        self.assertIn("2800 lines", bad.violations()[0])

    def test_exact_160kib_and_plus_one_byte(self) -> None:
        ok = cm.measure("gpu/exact_bytes.cpp", b"a" * cm.BYTE_LIMIT)
        self.assertEqual(ok.bytes, 163840)
        self.assertEqual(ok.lines, 1)
        self.assertEqual(ok.violations(), [])

        bad = cm.measure("gpu/over_bytes.cpp", b"a" * (cm.BYTE_LIMIT + 1))
        self.assertEqual(bad.bytes, 163841)
        self.assertEqual(bad.lines, 1)
        self.assertEqual(len(bad.violations()), 1)
        self.assertIn("163840 bytes", bad.violations()[0])

    def test_missing_final_newline(self) -> None:
        data_2800 = (b"a\n" * 2799) + b"a"
        ok = cm.measure("gpu/no_eof_nl.cpp", data_2800)
        self.assertEqual(ok.lines, 2800)
        self.assertEqual(ok.violations(), [])

        data_2801 = (b"a\n" * 2800) + b"a"
        bad = cm.measure("gpu/no_eof_nl_over.cpp", data_2801)
        self.assertEqual(bad.lines, 2801)
        self.assertEqual(len(bad.violations()), 1)

        empty = cm.measure("gpu/empty.cpp", b"")
        self.assertEqual(empty.lines, 0)
        self.assertEqual(empty.violations(), [])

    def test_independent_line_and_byte_violations(self) -> None:
        line_only = cm.measure("gpu/line_only.cpp", b"\n" * 2801)
        self.assertEqual(len(line_only.violations()), 1)
        self.assertIn("lines", line_only.violations()[0])

        byte_only = cm.measure("gpu/byte_only.cpp", (b"a" * 200 + b"\n") * 900)
        self.assertLessEqual(byte_only.lines, 2800)
        self.assertGreater(byte_only.bytes, cm.BYTE_LIMIT)
        self.assertEqual(len(byte_only.violations()), 1)
        self.assertIn("bytes", byte_only.violations()[0])

        both = cm.measure("gpu/both.cpp", (b"a" * 100 + b"\n") * 2801)
        self.assertEqual(len(both.violations()), 2)

    def test_specialized_header_and_ipc_router_ceilings(self) -> None:
        for hdr in ("gpu/parallel_recorder.h", "kernel/ipc_hle.h"):
            self.assertEqual(cm.measure(hdr, b"\n" * 1100).violations(), [])
            v = cm.measure(hdr, b"\n" * 1101).violations()
            self.assertEqual(len(v), 1)
            self.assertIn("1100 lines", v[0])

        self.assertEqual(cm.measure("kernel/ipc_hle.cpp", b"\n" * 2500).violations(), [])
        v_ipc = cm.measure("kernel/ipc_hle.cpp", b"\n" * 2501).violations()
        self.assertEqual(len(v_ipc), 1)
        self.assertIn("2500 lines", v_ipc[0])

    def test_exclusions_and_ordinary_inclusions(self) -> None:
        for excluded in (
            "ui/generated/font_atlas.h",
            "ui/locales/en.h",
            "sources/third_party/lib.c",
            "gpu/astc_gpu_shaders.h",
            "gpu/test_shaders.h",
            "gpu/mesh_dist_atomic_spv.h",
            "gpu/mesh_batch_spv.h",
            "gpu/indirect_governor_spv.h",
            "gpu/ssbo_block_hash_spv.h",
            "README.md",
            "docs/architecture.md",
        ):
            self.assertFalse(cm.eligible(excluded), excluded)

        for included in (
            "gpu/parallel_recorder.cpp",
            "gpu/shaders/astc_decoder.comp",
            "tools/check_modularity.py",
            "CMakeLists.txt",
            "Makefile",
            "tools/tester_hub/web/app.js",
            "tools/build.sh",
        ):
            self.assertTrue(cm.eligible(included), included)

    def test_paths_with_spaces_and_short_files_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _init_repo(repo)
            _write_and_track(repo, "tools/dir with spaces/short script.py", b"print('ok')\n")
            _write_and_track(repo, "ui/generated/huge font.h", b"x\n" * 4000)
            self.assertEqual(cm.main(["--root", str(repo)]), 0)
            inv = cm.inventory(repo)
            self.assertEqual([s.name for s in inv], ["tools/dir with spaces/short script.py"])

            _write_and_track(repo, "tools/dir with spaces/too big.py", b"x\n" * 2801)
            self.assertEqual(cm.main(["--root", str(repo)]), 1)

    def test_linked_git_worktree_enumeration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            wt = Path(tmp) / "linked_wt"
            base.mkdir()
            _init_repo(base)
            _write_and_track(base, "gpu/sample.cpp", b"int f() { return 0; }\n")
            _git(base, "commit", "-m", "init")
            _git(base, "worktree", "add", "-b", "wt-branch", str(wt))
            self.assertTrue((wt / ".git").is_file())
            self.assertEqual(cm.main(["--root", str(wt)]), 0)
            inv = cm.inventory(wt)
            self.assertEqual([s.name for s in inv], ["gpu/sample.cpp"])

            # Violation inside linked worktree fails cleanly.
            _write_and_track(wt, "gpu/sample.cpp", b"x\n" * 2801)
            self.assertEqual(cm.main(["--root", str(wt)]), 1)

    def test_source_package_manifest_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "unpacked_source"
            pkg.mkdir()
            body = b"int ok = 1;\n"
            (pkg / "gpu").mkdir()
            (pkg / "gpu/ok.cpp").write_bytes(body)
            # Build artifact not listed in SOURCE.sha256 must be ignored.
            (pkg / "build").mkdir()
            (pkg / "build/ignored.cpp").write_bytes(b"x\n" * 5000)
            digest = hashlib.sha256(body).hexdigest()
            (pkg / "SOURCE.sha256").write_text(f"{digest}  gpu/ok.cpp\n", encoding="utf-8")
            self.assertEqual(cm.main(["--root", str(pkg)]), 0)
            self.assertEqual([s.name for s in cm.inventory(pkg)], ["gpu/ok.cpp"])

    def test_zero_eligible_files_is_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "empty_repo"
            repo.mkdir()
            _init_repo(repo)
            _write_and_track(repo, "README.md", b"# only docs\n")
            self.assertEqual(cm.main(["--root", str(repo)]), 2)

    def test_real_repository_passes(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        self.assertEqual(cm.main(["--root", str(repo_root)]), 0)


if __name__ == "__main__":
    unittest.main()
