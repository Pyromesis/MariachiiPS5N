# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

import io
import json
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

import compare_burst  # noqa: E402
from compare_burst import temporal_changes  # noqa: E402


def _write_burst(directory: Path, frames_rgb, start_id=0):
    directory.mkdir(parents=True, exist_ok=True)
    for idx, arr in enumerate(frames_rgb):
        Image.fromarray(arr.astype(np.uint8), mode="RGB").save(
            directory / f"frame_{start_id + idx:04d}.png"
        )


def _run_cli(argv):
    out = io.StringIO()
    err = io.StringIO()
    with mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
        rc = compare_burst.main(argv)
    return rc, out.getvalue(), err.getvalue()


class Burst(unittest.TestCase):
    def test_transient_motion_and_alternation(self):
        # Three pixels: a one-frame flash, a moving edge and a periodic change.
        rgb = np.zeros((6, 3, 3), dtype=np.int16)
        rgb[2, 0, 0] = 200
        rgb[2:, 1, 1] = 200
        rgb[1::2, 2, 2] = 200
        changes, reversals, persistent = temporal_changes(rgb, 32)
        self.assertEqual(changes.tolist(), [1, 3, 2, 1, 1])
        self.assertEqual(reversals.tolist(), [1, 2, 1, 1])
        self.assertEqual(persistent.tolist(), [False, False, True])

    def test_threshold_and_short_sequence(self):
        rgb = np.array([[[64, 0, 0]], [[32, 0, 0]]], dtype=np.int16)
        changes, reversals, persistent = temporal_changes(rgb, 32)
        self.assertEqual(changes.tolist(), [0])
        self.assertIsNone(reversals)
        self.assertIsNone(persistent)

    def test_json_output_and_quadrant_localization(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "burst"
            frames = []
            # 16x16 frame: persistent alternating 2x2 patch in BR quadrant (x=10..11, y=12..13),
            # plus a 1-frame flash at frame 12 in TL (x=1, y=1).
            for i in range(6):
                img = np.zeros((16, 16, 3), dtype=np.uint8)
                if i % 2 == 1:
                    img[12:14, 10:12, 0] = 220
                if i == 2:
                    img[1, 1, 1] = 200
                frames.append(img)
            _write_burst(bdir, frames, start_id=10)

            rc, out, _ = _run_cli([str(bdir), "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(out)
            self.assertEqual(data["frames"], [10, 11, 12, 13, 14, 15])
            self.assertEqual(data["pixel_count"], 256)
            self.assertEqual(data["threshold"], 32)
            self.assertEqual(data["peak_adjacent_changes"], 5)
            self.assertEqual(data["peak_adjacent_frame"], 12)
            self.assertEqual(data["even_odd_mean_changes"], 5)
            self.assertEqual(data["identical_frames"], [])
            self.assertEqual(data["peak_reversals"], 5)
            self.assertEqual(data["peak_reversal_frame"], 12)
            self.assertEqual(data["persistent_alternating_pixels"], 4)
            self.assertEqual(data["alternating_bounds"], [10, 12, 11, 13])

            q2 = data["quadrant_breakdown"]["grid_2x2"]
            self.assertEqual(q2["BR"]["persistent_alternating_pixels"], 4)
            self.assertEqual(q2["TL"]["persistent_alternating_pixels"], 0)
            self.assertEqual(q2["TL"]["peak_reversals"], 1)
            self.assertEqual(q2["TR"]["peak_adjacent_changes"], 0)
            self.assertEqual(q2["BL"]["peak_adjacent_changes"], 0)

            q4 = data["quadrant_breakdown"]["grid_4x4"]
            self.assertEqual(len(q4), 16)
            self.assertEqual(q4["r3c2"]["persistent_alternating_pixels"], 4)
            self.assertEqual(q4["r0c0"]["peak_reversals"], 1)

    def test_two_frame_burst_handles_none_metrics_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir_clean = Path(tmp) / "clean2"
            img0 = np.full((8, 8, 3), 80, dtype=np.uint8)
            _write_burst(bdir_clean, [img0, img0.copy()], start_id=0)

            rc, out, _ = _run_cli([
                str(bdir_clean), "--json", "--quadrants",
                "--fail-on-flicker", "--max-persistent", "0", "--max-reversals", "0",
            ])
            self.assertEqual(rc, 0)
            data = json.loads(out)
            self.assertEqual(data["frames"], [0, 1])
            self.assertIsNone(data["peak_reversals"])
            self.assertIsNone(data["peak_reversal_frame"])
            self.assertIsNone(data["persistent_alternating_pixels"])
            self.assertIsNone(data["alternating_bounds"])
            self.assertEqual(data["identical_frames"], [1])
            self.assertIsNone(data["quadrant_breakdown"]["grid_2x2"]["TL"]["peak_reversals"])
            self.assertIsNone(data["quadrant_breakdown"]["grid_2x2"]["TL"]["persistent_alternating_pixels"])

            # 2-frame burst with large difference: --max-reversals/--max-persistent must not raise TypeError,
            # while --fail-on-flicker catches the 2-frame even/odd change.
            bdir_diff = Path(tmp) / "diff2"
            img1 = img0.copy()
            img1[0:4, 0:4, :] = 220
            _write_burst(bdir_diff, [img0, img1], start_id=4)
            rc_max, _, _ = _run_cli([str(bdir_diff), "--max-reversals", "0", "--max-persistent", "0"])
            self.assertEqual(rc_max, 0)
            rc_flk, _, _ = _run_cli([str(bdir_diff), "--fail-on-flicker", "--quadrants"])
            self.assertEqual(rc_flk, 1)

    def test_region_and_exclude_interaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "reg"
            frames = []
            for i in range(4):
                img = np.zeros((16, 16, 3), dtype=np.uint8)
                if i % 2 == 1:
                    # Blink inside excluded top-left overlay (0..3, 0..3) and outside region (x=12..15)
                    img[0:4, 0:4, :] = 250
                    img[8:12, 12:16, :] = 250
                frames.append(img)
            _write_burst(bdir, frames)

            # Region covers left half (0,0,8,16), exclude covers overlay (0,0,4,4) -> 0 changes!
            rc, out, _ = _run_cli([
                str(bdir), "--region", "0", "0", "8", "16", "--exclude", "0", "0", "4", "4",
                "--json", "--fail-on-flicker",
            ])
            self.assertEqual(rc, 0)
            data = json.loads(out)
            self.assertEqual(data["pixel_count"], 8 * 16 - 4 * 4)
            self.assertEqual(data["peak_adjacent_changes"], 0)
            self.assertEqual(data["persistent_alternating_pixels"], 0)
            self.assertEqual(data["quadrant_breakdown"]["grid_2x2"]["TR"]["pixel_count"], 0)

    def test_fail_on_flicker_and_threshold_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "flk"
            frames = []
            for i in range(4):
                img = np.zeros((8, 8, 3), dtype=np.uint8)
                if i % 2 == 1:
                    img[0:2, 0:2, 0] = 200  # 4 persistent pixels
                if i == 1:
                    img[4:6, 4:6, 1] = 200  # 4 extra single-frame flash pixels
                frames.append(img)
            _write_burst(bdir, frames)

            # Default mode always returns 0
            rc_def, out_def, _ = _run_cli([str(bdir), "--quadrants"])
            self.assertEqual(rc_def, 0)
            self.assertIn("quadrants 2x2:", out_def)
            self.assertIn("quadrants 4x4 active:", out_def)

            # Within thresholds -> exit 0
            rc_ok, _, _ = _run_cli([str(bdir), "--max-persistent", "4", "--max-reversals", "8"])
            self.assertEqual(rc_ok, 0)

            # Exceeding max-persistent -> exit 1
            rc_p, _, _ = _run_cli([str(bdir), "--max-persistent", "3"])
            self.assertEqual(rc_p, 1)

            # Exceeding max-reversals -> exit 1
            rc_r, _, _ = _run_cli([str(bdir), "--max-reversals", "7"])
            self.assertEqual(rc_r, 1)

            # --fail-on-flicker -> exit 1
            rc_f, _, _ = _run_cli([str(bdir), "--fail-on-flicker"])
            self.assertEqual(rc_f, 1)

    def test_invalid_inputs_raise_argument_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Non-consecutive frames
            b_gap = Path(tmp) / "gap"
            img = np.zeros((8, 8, 3), dtype=np.uint8)
            _write_burst(b_gap, [img, img], start_id=0)
            Image.fromarray(img, mode="RGB").save(b_gap / "frame_0003.png")
            Image.fromarray(img, mode="RGB").save(b_gap / "frame_0004.png")
            with self.assertRaises(SystemExit) as cm:
                _run_cli([str(b_gap)])
            self.assertNotEqual(cm.exception.code, 0)

            # Empty measurement region (exclude == region)
            b_ok = Path(tmp) / "ok"
            _write_burst(b_ok, [img, img])
            with self.assertRaises(SystemExit) as cm2:
                _run_cli([str(b_ok), "--region", "0", "0", "4", "4", "--exclude", "0", "0", "4", "4"])
            self.assertNotEqual(cm2.exception.code, 0)

            # Out-of-bounds rectangle
            with self.assertRaises(SystemExit) as cm3:
                _run_cli([str(b_ok), "--region", "4", "4", "8", "8"])
            self.assertNotEqual(cm3.exception.code, 0)

            # Invalid threshold
            with self.assertRaises(SystemExit) as cm4:
                _run_cli([str(b_ok), "--threshold", "300"])
            self.assertNotEqual(cm4.exception.code, 0)

            # Mismatched dimensions
            b_mis = Path(tmp) / "mis"
            b_mis.mkdir()
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(b_mis / "frame_0000.png")
            Image.fromarray(np.zeros((8, 10, 3), dtype=np.uint8)).save(b_mis / "frame_0001.png")
            with self.assertRaises(SystemExit) as cm5:
                _run_cli([str(b_mis)])
            self.assertNotEqual(cm5.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
