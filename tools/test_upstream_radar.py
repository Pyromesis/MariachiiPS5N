#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for tools/upstream_radar.py (< 1 s, self-contained synthetic git repo)."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import upstream_radar  # noqa: E402


class UpstreamRadarTest(unittest.TestCase):
    def _make_commit(self, repo: Path, rel_path: str, content: str, msg: str) -> str:
        target = repo / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", rel_path], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com",
             "commit", "-m", msg],
            check=True,
            capture_output=True,
        )
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    def test_classification_filtering_workarounds_and_watermark(self):
        with tempfile.TemporaryDirectory(prefix="mariachii_radar_") as td:
            repo = Path(td) / "upstream-nx2"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)

            base_sha = self._make_commit(repo, "README.md", "base\n", "docs: initial base")
            # Noise commits (must be dropped)
            self._make_commit(repo, "src/qt_frontend/main.cpp", "int a=1;\n", "qt: update UI layout")
            self._make_commit(repo, "src/android/app.kt", "val x=1\n", "android: gradle bump")
            self._make_commit(repo, "src/shader_recompiler/backend/glsl/emit.cpp", "// glsl\n", "shader_recompiler: OpenGL tweak")
            self._make_commit(repo, "src/video_core/renderer_vulkan/vk.cpp", "// xe2\n", "vulkan: Intel Xe2 driver tweak")

            # Bucket 1: SM86/SPIR-V ISA
            sha_sm86 = self._make_commit(
                repo, "src/shader_recompiler/frontend/maxwell/translate/impl/shf.cpp",
                "void SHF() {}\n", "shader_recompiler: fix SM86 SHF.R.S64 low word",
            )
            # Bucket 2: GPU/MME64/DMA/Host1x
            sha_gpu = self._make_commit(
                repo, "src/video_core/engines/kepler_compute.cpp",
                "void QMD() {}\n", "video_core: separate compute MME 0x45 vs 0x47",
            )
            # Bucket 3: NVDRV/Horizon HLE + suspected per-title workaround in diff
            sha_hle_hack = self._make_commit(
                repo, "src/core/hle/service/nvdrv/devices/nvhost_ctrl_gpu.cpp",
                "if (program_id == 0x0100123456789000ULL) return 0;\n",
                "nvdrv: gate characteristics response",
            )

            state_file = Path(td) / ".upstream_radar_state"
            out_json = subprocess.check_output(
                [sys.executable, "-B", str(TOOLS_DIR / "upstream_radar.py"),
                 "--repo", str(repo), "--state-file", str(state_file),
                 "--since", base_sha, "--format", "json", "--save-watermark"],
                text=True,
            )
            rep = json.loads(out_json)
            self.assertEqual(rep["scanned"], 7)
            self.assertEqual(rep["filtered_noise"], 4)
            self.assertEqual(rep["matched"], 3)
            self.assertEqual(rep["workarounds_flagged"], 1)

            by_sha = {c["sha"]: c for c in rep["commits"]}
            self.assertEqual(by_sha[sha_sm86]["primary_bucket"], upstream_radar.BUCKET_SM86)
            self.assertFalse(by_sha[sha_sm86]["suspected_workaround"])
            self.assertEqual(by_sha[sha_gpu]["primary_bucket"], upstream_radar.BUCKET_GPU)
            self.assertFalse(by_sha[sha_gpu]["suspected_workaround"])
            self.assertEqual(by_sha[sha_hle_hack]["primary_bucket"], upstream_radar.BUCKET_HLE)
            self.assertTrue(by_sha[sha_hle_hack]["suspected_workaround"])

            # Verify markdown output & saved watermark advances cleanly to 0 new commits.
            md = upstream_radar.render_markdown(rep)
            self.assertIn("[SM86/SPIR-V ISA]", md)
            self.assertIn("[GPU/MME64/DMA/Host1x]", md)
            self.assertIn("[NVDRV/Horizon HLE]", md)
            self.assertIn("WARN: suspected per-title workaround", md)

            out_after = subprocess.check_output(
                [sys.executable, "-B", str(TOOLS_DIR / "upstream_radar.py"),
                 "--repo", str(repo), "--state-file", str(state_file), "--format", "json"],
                text=True,
            )
            rep2 = json.loads(out_after)
            self.assertEqual(rep2["scanned"], 0)
            self.assertEqual(rep2["matched"], 0)

    def _make_multi_commit(self, repo: Path, files_content: dict[str, str], msg: str) -> str:
        for rel_path, content in files_content.items():
            target = repo / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", rel_path], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com",
             "commit", "-m", msg],
            check=True,
            capture_output=True,
        )
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    def test_tags_priority_summary_filters_and_multibucket(self):
        with tempfile.TemporaryDirectory(prefix="mariachii_radar2_") as td:
            repo = Path(td) / "upstream-nx2"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            base_sha = self._make_commit(repo, "README.md", "base\n", "docs: init")

            # High-priority multi-bucket commit: SM86 + GPU touching indirect + barrier
            sha_multi = self._make_multi_commit(
                repo,
                {
                    "src/shader_recompiler/frontend/ir/emit.cpp": "// spirv\n",
                    "src/video_core/engines/maxwell_3d.cpp": "// indirect barrier\n",
                },
                "video_core: add indirect draw barrier and spirv lowering",
            )
            # High-priority GPU syncpoint + msaa + dma commit
            sha_sync = self._make_commit(
                repo,
                "src/video_core/host1x/syncpoint.cpp",
                "void wait() {}\n",
                "host1x: fix syncpoint wait for MSAA DMA copy",
            )
            # High-priority HLE audren commit
            sha_aud = self._make_commit(
                repo,
                "src/core/hle/service/audio/audren.cpp",
                "void mix() {}\n",
                "audren: fix voice alignment",
            )
            # Medium-priority SM86 ASTC/SPIR-V commit (not high-priority tag/keyword)
            sha_med = self._make_commit(
                repo,
                "src/shader_recompiler/backend/spirv/emit_texture.cpp",
                "// astc\n",
                "shader_recompiler: support ASTC 2D slice offset",
            )
            # Normal-priority HLE cleanup (no specific tag, no fix/support keyword)
            sha_norm = self._make_commit(
                repo,
                "src/core/hle/service/hid/hid_server.cpp",
                "// tidy\n",
                "hid: rename internal field",
            )
            # Suspected workaround (even with nvdrv + syncpoint keywords -> priority stays normal)
            sha_hack = self._make_commit(
                repo,
                "src/core/hle/service/nvdrv/devices/nvhost_ctrl.cpp",
                "// syncpoint hack\n",
                "nvdrv: per-title workaround for syncpoint wait",
            )

            out_all = subprocess.check_output(
                [sys.executable, "-B", str(TOOLS_DIR / "upstream_radar.py"),
                 "--repo", str(repo), "--since", base_sha, "--format", "json"],
                text=True,
            )
            rep = json.loads(out_all)
            self.assertEqual(rep["matched"], 6)
            self.assertEqual(rep["workarounds_flagged"], 1)

            summary = rep["summary"]
            self.assertEqual(summary["high_priority_count"], 3)
            self.assertEqual(summary["actionable_count"], 5)
            self.assertEqual(summary["bucket_counts"][upstream_radar.BUCKET_SM86], 2)
            self.assertEqual(summary["bucket_counts"][upstream_radar.BUCKET_GPU], 1)
            self.assertEqual(summary["bucket_counts"][upstream_radar.BUCKET_HLE], 3)
            self.assertGreaterEqual(summary["tag_counts"]["syncpoint"], 2)
            self.assertEqual(summary["tag_counts"]["audren"], 1)

            by_sha = {c["sha"]: c for c in rep["commits"]}
            self.assertEqual(
                by_sha[sha_multi]["buckets"],
                [upstream_radar.BUCKET_SM86, upstream_radar.BUCKET_GPU],
            )
            self.assertIn("indirect", by_sha[sha_multi]["tags"])
            self.assertIn("barrier", by_sha[sha_multi]["tags"])
            self.assertIn("spirv", by_sha[sha_multi]["tags"])
            self.assertEqual(by_sha[sha_multi]["priority"], "high")

            self.assertEqual(by_sha[sha_sync]["priority"], "high")
            for t in ("syncpoint", "msaa", "dma"):
                self.assertIn(t, by_sha[sha_sync]["tags"])

            self.assertEqual(by_sha[sha_aud]["priority"], "high")
            self.assertIn("audren", by_sha[sha_aud]["tags"])
            self.assertEqual(by_sha[sha_med]["priority"], "medium")
            self.assertIn("astc", by_sha[sha_med]["tags"])
            self.assertEqual(by_sha[sha_norm]["priority"], "normal")
            self.assertEqual(by_sha[sha_hack]["priority"], "normal")
            self.assertTrue(by_sha[sha_hack]["suspected_workaround"])

            # Verify High-Priority Actionable Items block appears before bucket sections in Markdown
            md_full = upstream_radar.render_markdown(rep)
            hp_pos = md_full.find("## High-Priority Actionable Items")
            sm86_pos = md_full.find("## [SM86/SPIR-V ISA]")
            self.assertNotEqual(hp_pos, -1)
            self.assertLess(hp_pos, sm86_pos)

            # Filter: --bucket gpu matches both sha_sync (primary GPU) and sha_multi (secondary GPU)
            out_gpu = subprocess.check_output(
                [sys.executable, "-B", str(TOOLS_DIR / "upstream_radar.py"),
                 "--repo", str(repo), "--since", base_sha, "--bucket", "gpu", "--format", "json"],
                text=True,
            )
            rep_gpu = json.loads(out_gpu)
            self.assertEqual({c["sha"] for c in rep_gpu["commits"]}, {sha_multi, sha_sync})

            # Filter: repeatable --bucket hle --bucket sm86 + --exclude-workarounds
            out_multi_b = subprocess.check_output(
                [sys.executable, "-B", str(TOOLS_DIR / "upstream_radar.py"),
                 "--repo", str(repo), "--since", base_sha,
                 "--bucket", "hle", "--bucket", "sm86", "--exclude-workarounds", "--format", "json"],
                text=True,
            )
            rep_mb = json.loads(out_multi_b)
            self.assertEqual({c["sha"] for c in rep_mb["commits"]}, {sha_multi, sha_aud, sha_med, sha_norm})
            self.assertEqual(rep_mb["workarounds_flagged"], 0)

            # Filter: --only-priority medium -> no High-Priority block in Markdown
            md_med = subprocess.check_output(
                [sys.executable, "-B", str(TOOLS_DIR / "upstream_radar.py"),
                 "--repo", str(repo), "--since", base_sha, "--only-priority", "medium"],
                text=True,
            )
            self.assertIn("shader_recompiler: support ASTC 2D slice offset", md_med)
            self.assertNotIn("## High-Priority Actionable Items", md_med)


if __name__ == "__main__":
    unittest.main()
