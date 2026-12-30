#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for tools/mframe_bank.py using a fast mock replay executable."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

TOOL = Path(__file__).resolve().parent / "mframe_bank.py"

MOCK_REPLAY_SRC = """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image

def main():
    args = sys.argv[1:]
    mframe = args[0]
    cfg_path = os.environ.get("MOCK_REPLAY_CFG", "")
    cfg = json.loads(Path(cfg_path).read_text()) if cfg_path and Path(cfg_path).exists() else {}

    # Mirror host/mariachii_replay.cpp flag mutual exclusion.
    has_cov = "--coverage" in args
    has_nb = "--expect-nonblack" in args
    has_st = "--expect-stable" in args
    if has_cov and (has_nb or has_st):
        sys.stderr.write("Usage: invalid combination --coverage with --expect-nonblack/--expect-stable\\n")
        return 2

    # Record environment for verification.
    env_log = os.environ.get("MOCK_ENV_LOG")
    if env_log:
        with open(env_log, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "args": args,
                "VK_LOADER_LAYERS_DISABLE": os.environ.get("VK_LOADER_LAYERS_DISABLE"),
                "MESA_VK_DEVICE_SELECT": os.environ.get("MESA_VK_DEVICE_SELECT"),
                "VK_INSTANCE_LAYERS": os.environ.get("VK_INSTANCE_LAYERS"),
            }) + "\\n")

    if "--seq" not in args:
        print(f"replay: loaded {mframe} | f123 passes=12 draws=240 comps=4 copies=1 gmmu=8 pages=16 ubo=64 KiB")
    print("replay: v4 flags=0x0 buffers=3 inline=0 spans=0 queries=0")
    entry_key = Path(mframe).stem
    ecfg = cfg.get(entry_key, cfg.get("default", {}))
    if ecfg.get("has_stage1"):
        print("replay: stage1=yes channels=1 pushbufs=2 words=64")
    if has_cov:
        print("coverage: history=1 stripes/1024 bytes textures=1/2048 bytes sparse holes=0 storage=512 bytes patches=0 bindings=4 live fallbacks=0 probes=0 missing=0 bytes")
        return 0

    out_png = None
    if "--out" in args:
        out_png = Path(args[args.index("--out") + 1])

    rt_w = int(ecfg.get("rt_w", 1920))
    rt_h = int(ecfg.get("rt_h", 1080))
    nan_c = int(ecfg.get("nan", 0))
    nan_prod = int(ecfg.get("nan_producers", 1 if nan_c > 0 else 0))
    vuid_errors = int(ecfg.get("vuid_errors", 0))
    delta = int(ecfg.get("delta", 0))
    white_flash = bool(ecfg.get("white_flash", False))
    exit_code = int(ecfg.get("exit_code", 0))
    img_w = int(ecfg.get("img_w", 64))
    img_h = int(ecfg.get("img_h", 48))

    runs = 1
    if "--seq" in args:
        nframes = int(ecfg.get("seq_frames", 3))
        print(f"replay: loaded_seq {mframe} | frames={nframes}")
        repeats = int(args[args.index("--repeat-live") + 1]) if "--repeat-live" in args else 1
        runs = nframes * int(ecfg.get("seq_passes", repeats))
        for i in range(runs):
            fi = i % nframes
            print(f"replay: mseq start frame {fi+1}/{nframes} f{100+fi} passes=12 draws=240")
            if i >= nframes:
                mae = (runs-i) / 100.0
                peak = int(ecfg.get("seq_peak", i))
                print(f"replay: repeat_live frame={i} mae={mae:.4f} max_ch={peak} diff_gt20_pct=0.0000 white_gt245_pct=0.0100")
            print(f"replay: mseq frame {fi+1}/{nframes} f{100+fi} passes=12 draws=240 gpu=4.50 ms -> {out_png}")
        alt_px = int(ecfg.get("seq_alt_px", 0))
        luma_r = float(ecfg.get("seq_luma_range", 0.05))
        print(f"replay: mseq_flicker frames={nframes} luma_range={luma_r:.4f} even_odd=0.0100 tMAE=0.0200 alt_px={alt_px}")
    if "--from-stage1" in args:
        print("replay: from-stage1 parsed passes=12(rec=12) draws=240(rec=240) comps=4(rec=4) copies=1(rec=1)")
    if "--repeat-live" in args and "--seq" not in args:
        rl_mae = float(ecfg.get("repeat_live_mae", 0.0))
        print(f"replay: repeat_live frame=1 mae={rl_mae:.4f} max_ch=0 diff_gt20_pct=0.0000 white_gt245_pct=0.0000")
    if "--torture-aliasing" in args:
        ta_ok = ecfg.get("torture_ok", True)
        print(f"replay: torture_aliasing rt_alias_va=0x1000 ssbo_alias_va=0x2000 mae={'0.0000' if ta_ok else '12.5000'} max_ch={0 if ta_ok else 90} {'PASS' if ta_ok else 'FAIL'}")

    print(f"gpu_scan: PASS[0:0] slot=0 img=0x1 va=0x1000 fmt=97 {rt_w}x{rt_h}x1 sh=(0x1,0x2) nan={nan_c} inf=0 neg=0 min=0.000 max=1.000 top=(0.1,0.2,0.3) r1=(0.1,0.2,0.3) mid=(0.1,0.2,0.3,1.0) bot=(0.1,0.2,0.3,1.0)")
    print(f"gpu_scan: === SUMMARY nan_producers={nan_prod} inf_producers=0 mip_feedback=0 ===")
    for i in range(vuid_errors):
        sys.stderr.write(f"Validation Error: [ VUID-vkCmdDraw-mock-{i} ] Object 0: mock validation failure\\n")

    if out_png is not None:
        base = np.full((img_h, img_w, 3), [30, 90, 180], dtype=np.int16)
        base[:, img_w // 2:, 0] = 160
        if white_flash:
            base[:, :, :] = 255
        elif delta != 0:
            base[8:24, 8:24, 0] += delta
        arr = np.clip(base, 0, 255).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(out_png)
        if "--seq" in args:
            nframes = int(ecfg.get("seq_frames", 3))
            bad_fi = int(ecfg.get("bad_seq_frame", -1))
            for fi in range(runs):
                if fi >= nframes and ecfg.get("skip_changed_images"):
                    continue
                f_arr = arr.copy()
                if fi == ecfg.get("changed_step"):
                    f_arr[0, 0, 0] += int(ecfg["seq_peak"])
                if fi == bad_fi:
                    f_arr[:, :, :] = 255
                Image.fromarray(f_arr, mode="RGB").save(out_png.with_name(f"{out_png.stem}_f{fi:02d}{out_png.suffix}"))

    print(f"replay: rendered -> {out_png} ({img_w}x{img_h}) | total=12.3 ms (runs={runs}, gpu=4.50 ms, passes=12, draws=240)")
    return exit_code

if __name__ == "__main__":
    sys.exit(main())
"""


def run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


class TestMframeBank(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.bank = self.root / "mframe_bank"
        self.mock = self.root / "mock_replay.py"
        self.mock.write_text(MOCK_REPLAY_SRC, encoding="utf-8")
        self.mock.chmod(self.mock.stat().st_mode | stat.S_IXUSR)
        self.cfg_path = self.root / "cfg.json"
        self.env_log = self.root / "env.jsonl"
        self.src_a = self.root / "src_a.mframe"
        self.src_b = self.root / "src_b.mframe"
        self.src_a.write_bytes(b"MFRM_TEST_A")
        self.src_b.write_bytes(b"MFRM_TEST_B")
        self.set_cfg({})
        self.env = os.environ.copy()
        self.env["MOCK_REPLAY_CFG"] = str(self.cfg_path)
        self.env["MOCK_ENV_LOG"] = str(self.env_log)

    def tearDown(self) -> None:
        self.td.cleanup()

    def set_cfg(self, cfg: dict) -> None:
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    def add_sample(self, eid: str, src: Path, *extra: str) -> subprocess.CompletedProcess[str]:
        return run_cli(
            "add",
            eid,
            str(src),
            "--bank",
            str(self.bank),
            "--replay-bin",
            str(self.mock),
            *extra,
            env=self.env,
        )

    def test_writers_share_the_hub_directory_lock(self) -> None:
        if __package__:
            from . import mframe_bank as bank
        else:
            import mframe_bank as bank

        class Probed(Exception):
            pass

        self.bank.mkdir()
        bank.init_bank(self.bank)
        fd = os.open(self.bank, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, fd)

        def check_lock(*_):
            with self.assertRaises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise Probed

        for cmd, args in [("init", []), ("tag", ["sample", "--add", "blue"]),
                          ("add", ["sample", str(self.src_a), "--replay-bin", str(self.mock)]),
                          ("update-golden", ["sample", "--reason", "test"])]:
            with self.subTest(cmd=cmd):
                method = "init_bank" if cmd == "init" else "load_manifest"
                with mock.patch.object(bank, method, check_lock), self.assertRaises(Probed):
                    bank.main([cmd, *args, "--bank", str(self.bank)])
                # Even an exception releases the lock for the next writer.
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)

    def test_add_keeps_every_existing_golden(self):
        sequence = self.root / "sample.mseq"
        sequence.write_bytes(b"MSEQ01\x00\x00MOCK_SEQ")
        self.assertEqual(self.add_sample("series", sequence).returncode, 0)
        self.assertEqual(self.add_sample("single_f02", self.src_a).returncode, 0)

        def snapshot():
            return {p.relative_to(self.bank): p.read_bytes() for p in self.bank.rglob("*") if p.is_file()}

        # A new key is not a guarantee of new filenames, in either direction.
        for key, src in [("series_f01", self.src_b), ("single", sequence)]:
            with self.subTest(key=key):
                before = snapshot()
                self.assertNotEqual(self.add_sample(key, src).returncode, 0)
                self.assertEqual(snapshot(), before)
        for i, suffix in enumerate(("frames/{}.mseq", "frames/{}.mframe", "golden/{}.meta.json",
                                    "golden/{}.png", "golden/{}_f01.png")):
            key = f"reserved{i}"
            (self.bank / suffix.format(key)).write_bytes(b"preexisting")
            with self.subTest(suffix=suffix):
                before = snapshot()
                self.assertNotEqual(self.add_sample(key, sequence).returncode, 0)
                self.assertEqual(snapshot(), before)
        self.assertEqual(self.add_sample("neighbor", self.src_b, "--symlink").returncode, 0)
        self.assertTrue((self.bank / "frames" / "neighbor.mframe").is_symlink())

    def test_add_rolls_back_only_its_own_files(self):
        if __package__:
            from . import mframe_bank as bank
        else:
            import mframe_bank as bank

        bank.init_bank(self.bank)
        before = (self.bank / "manifest.json").read_bytes()
        preserved = self.bank / "golden" / "sample.png"

        def fail_publication(*_):
            # Another writer replaced an output between publication and rollback.
            preserved.unlink()
            preserved.write_bytes(b"replacement")
            raise OSError("interrupted publication")

        with mock.patch.object(bank, "save_manifest", side_effect=fail_publication):
            rc = bank.main(["add", "sample", str(self.src_a), "--bank", str(self.bank),
                            "--replay-bin", str(self.mock)])
        self.assertNotEqual(rc, 0)
        self.assertEqual(preserved.read_bytes(), b"replacement")
        self.assertEqual((self.bank / "manifest.json").read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.bank.rglob("*") if p.is_file()),
                         ["manifest.json", "sample.png"])

    def test_missing_snapshot_is_not_a_golden(self):
        if __package__:
            from . import mframe_bank as bank
        else:
            import mframe_bank as bank

        parsed = bank.parse_replay_output("")
        parsed["mframe_flags"] = 8
        self.assertIn("snapshot_read_failed", bank.check_runtime_invariants(parsed, bank.DEFAULT_THRESHOLDS))
        parsed["mframe_flags"] = 0
        self.assertNotIn("snapshot_read_failed", bank.check_runtime_invariants(parsed, bank.DEFAULT_THRESHOLDS))

    def test_init_add_env_and_status(self) -> None:
        r = run_cli("init", "--bank", str(self.bank), env=self.env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.bank / "manifest.json").exists())
        for sub in ("frames", "golden", "reports", "reports/diffs"):
            self.assertTrue((self.bank / sub).is_dir())

        r = self.add_sample(
            "workload_a_scene0",
            self.src_a,
            "--tag",
            "workload_a",
            "--tag",
            "hdr",
            "--min-rt",
            "1920x1080",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ADDED workload_a_scene0", r.stdout)

        # Verify default GPU + Khronos Validation env vars were passed to replay.
        records = [json.loads(line) for line in self.env_log.read_text().splitlines()]
        self.assertEqual(len(records), 2)
        for rec in records:
            self.assertEqual(rec["VK_LOADER_LAYERS_DISABLE"], "VK_LAYER_DUAL3080_offload")
            self.assertEqual(rec["MESA_VK_DEVICE_SELECT"], "pci:0000:2e:00.0")
            self.assertEqual(rec["VK_INSTANCE_LAYERS"], "VK_LAYER_KHRONOS_validation")

        manifest = json.loads((self.bank / "manifest.json").read_text())
        self.assertEqual(manifest["version"], 1)
        ent = manifest["entries"]["workload_a_scene0"]
        self.assertEqual(ent["tags"], ["hdr", "workload_a"])
        self.assertEqual(ent["thresholds"]["expect_min_rt_w"], 1920)
        self.assertEqual(ent["thresholds"]["expect_min_rt_h"], 1080)
        self.assertTrue(ent["repeat_stable"])
        self.assertEqual(len(ent["sha256"]), 64)
        self.assertTrue((self.bank / ent["mframe"]).exists())
        self.assertTrue((self.bank / ent["golden_png"]).exists())
        meta = json.loads((self.bank / ent["meta"]).read_text())
        self.assertEqual(meta["main_rt_w"], 1920)
        self.assertEqual(meta["main_rt_h"], 1080)
        self.assertEqual(meta["passes"], 12)
        self.assertEqual(meta["draws"], 240)
        self.assertEqual(meta["computes"], 4)

        st = run_cli("status", "--bank", str(self.bank), env=self.env)
        self.assertEqual(st.returncode, 0, st.stderr)
        self.assertIn("Entries: 1", st.stdout)
        self.assertIn("Missing files: 0", st.stdout)
        self.assertIn("workload_a(1)", st.stdout)

    def test_run_pass_and_filtering(self) -> None:
        self.assertEqual(self.add_sample("workload_a_scene0", self.src_a, "--tag", "ta").returncode, 0)
        self.assertEqual(self.add_sample("workload_b_shadow", self.src_b, "--tag", "tb", "--symlink").returncode, 0)
        self.assertTrue((self.bank / "frames" / "workload_b_shadow.mframe").is_symlink())

        r = run_cli(
            "run", "--bank", str(self.bank), "--replay-bin", str(self.mock), "--jobs", "2", "--repeat", "2", env=self.env
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("2/2 PASS, 0 FAIL", r.stdout)

        r_tag = run_cli("run", "--bank", str(self.bank), "--replay-bin", str(self.mock), "--tag", "tb", env=self.env)
        self.assertEqual(r_tag.returncode, 0, r_tag.stderr)
        self.assertIn("1/1 PASS, 0 FAIL", r_tag.stdout)
        self.assertIn("workload_b_shadow", r_tag.stdout)
        self.assertNotIn("workload_a_scene0", r_tag.stdout)

        r_glob = run_cli(
            "run", "--bank", str(self.bank), "--replay-bin", str(self.mock), "--filter", "workload_a_*", env=self.env
        )
        self.assertEqual(r_glob.returncode, 0, r_glob.stderr)
        self.assertIn("1/1 PASS, 0 FAIL", r_glob.stdout)
        self.assertIn("workload_a_scene0", r_glob.stdout)
        self.assertNotIn("workload_b_shadow", r_glob.stdout)

        rep = json.loads((self.bank / "reports" / "last_report.json").read_text())
        self.assertEqual(rep["passed"], 1)
        self.assertEqual(rep["failed"], 0)

    def test_visual_regression_and_diff_heatmap(self) -> None:
        self.assertEqual(self.add_sample("workload_a_scene0", self.src_a).returncode, 0)
        self.set_cfg({"workload_a_scene0": {"delta": 25}})
        r = run_cli("run", "--bank", str(self.bank), "--replay-bin", str(self.mock), env=self.env)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("FAIL", r.stdout)
        self.assertIn("max_ch(", r.stdout)
        diff_png = self.bank / "reports" / "diffs" / "workload_a_scene0_diff.png"
        self.assertTrue(diff_png.exists())
        with Image.open(diff_png) as im:
            arr = np.asarray(im)
        self.assertGreater(int(arr[12, 12].max()), 0)
        self.assertEqual(int(arr[0, 0].max()), 0)

        # update-golden refreshes baseline with audit reason and makes run pass again.
        upd = run_cli(
            "update-golden",
            "workload_a_scene0",
            "--reason",
            "intentional lighting fix",
            "--bank",
            str(self.bank),
            "--replay-bin",
            str(self.mock),
            env=self.env,
        )
        self.assertEqual(upd.returncode, 0, upd.stderr)
        meta = json.loads((self.bank / "golden" / "workload_a_scene0.meta.json").read_text())
        self.assertEqual(meta["history"][-1]["action"], "update-golden")
        self.assertEqual(meta["history"][-1]["reason"], "intentional lighting fix")

        r2 = run_cli("run", "--bank", str(self.bank), "--replay-bin", str(self.mock), env=self.env)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertFalse(diff_png.exists())

    def test_vuid_nan_and_rt_shrink_failures(self) -> None:
        self.assertEqual(
            self.add_sample("workload_a_scene0", self.src_a, "--min-rt", "1280x720").returncode,
            0,
        )

        # Khronos VUID error fails run.
        self.set_cfg({"workload_a_scene0": {"vuid_errors": 2}})
        r_vuid = run_cli("run", "--bank", str(self.bank), "--replay-bin", str(self.mock), env=self.env)
        self.assertNotEqual(r_vuid.returncode, 0)
        self.assertIn("vuid(2>0)", r_vuid.stdout)

        # --no-validation drops VK_INSTANCE_LAYERS from subprocess env.
        self.env_log.unlink(missing_ok=True)
        run_cli(
            "run", "--bank", str(self.bank), "--replay-bin", str(self.mock), "--no-validation", env=self.env
        )
        last_env = json.loads(self.env_log.read_text().splitlines()[-1])
        self.assertIsNone(last_env["VK_INSTANCE_LAYERS"])

        # NaN fails run.
        self.set_cfg({"workload_a_scene0": {"nan": 5}})
        r_nan = run_cli("run", "--bank", str(self.bank), "--replay-bin", str(self.mock), env=self.env)
        self.assertNotEqual(r_nan.returncode, 0)
        self.assertIn("nan(total=5,prod=1)", r_nan.stdout)

        # Silent RT shrink fails against --min-rt (960x540 < 1280x720).
        self.set_cfg({"workload_a_scene0": {"rt_w": 960, "rt_h": 540}})
        r_rt = run_cli("run", "--bank", str(self.bank), "--replay-bin", str(self.mock), env=self.env)
        self.assertNotEqual(r_rt.returncode, 0)
        self.assertIn("rt_shrink(960x540<1280x720)", r_rt.stdout)

        # --strict-rt fails against golden meta (1280x720 < 1920x1080).
        self.set_cfg({"workload_a_scene0": {"rt_w": 1280, "rt_h": 720}})
        r_ok = run_cli("run", "--bank", str(self.bank), "--replay-bin", str(self.mock), env=self.env)
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout)
        r_strict = run_cli(
            "run", "--bank", str(self.bank), "--replay-bin", str(self.mock), "--strict-rt", env=self.env
        )
        self.assertNotEqual(r_strict.returncode, 0)
        self.assertIn("rt_shrink(1280x720<1920x1080)", r_strict.stdout)

        # status reports last failed run.
        st = run_cli("status", "--bank", str(self.bank), env=self.env)
        self.assertEqual(st.returncode, 0)
        self.assertIn("0/1 PASS, 1 FAIL", st.stdout)
        self.assertIn("failed=workload_a_scene0", st.stdout)

    def test_add_rejects_nan_and_vuid(self) -> None:
        self.set_cfg({"bad_vuid": {"vuid_errors": 1}})
        r1 = self.add_sample("bad_vuid", self.src_a)
        self.assertNotEqual(r1.returncode, 0)
        self.assertIn("vuid(1>0)", r1.stderr)
        self.assertFalse((self.bank / "frames" / "bad_vuid.mframe").exists())

        self.set_cfg({"bad_nan": {"nan": 3}})
        r2 = self.add_sample("bad_nan", self.src_a)
        self.assertNotEqual(r2.returncode, 0)
        self.assertIn("nan(total=3,prod=1)", r2.stderr)
        self.assertFalse((self.bank / "golden" / "bad_nan.png").exists())

    def test_changed_repeats_use_original_frame_thresholds(self) -> None:
        src = self.root / "clip.mseq"
        src.write_bytes(b"MSEQ01\x00\x00MOCK_SEQ")
        self.assertEqual(self.add_sample("clip", src).returncode, 0)
        args = ["run", "--bank", str(self.bank), "--replay-bin", str(self.mock), "--repeat-live", "3"]
        for peak, missing, reason in [(0, True, ""), (1, False, ""), (8, False, "p3_f01:max_ch(8>2)"),
                                      (8, True, "p2_f00:missing_output")]:
            with self.subTest(peak=peak, missing=missing):
                self.set_cfg({"clip": {"seq_peak": peak, "changed_step": 7, "skip_changed_images": missing}})
                result = run_cli(*args, env=self.env)
                self.assertEqual(result.returncode, int(bool(reason)), result.stdout + result.stderr)
                if reason:
                    self.assertIn(reason, result.stdout)

    def test_sequence_live_repeats(self) -> None:
        src = self.root / "clip.mseq"
        src.write_bytes(b"MSEQ01\x00\x00MOCK_SEQ")
        self.set_cfg({"clip": {"has_stage1": True}})
        self.assertEqual(self.add_sample("clip", src, "--max-mae", "0.15").returncode, 0)
        args = ["run", "--bank", str(self.bank), "--replay-bin", str(self.mock), "--from-stage1-if-present"]
        run = run_cli(*args, "--repeat-live", "3", env=self.env)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        flags = json.loads(self.env_log.read_text().splitlines()[-1])["args"]
        self.assertIn("--from-stage1", flags)
        self.assertIn("--repeat-live", flags)
        self.assertEqual(flags[flags.index("--repeat-live") + 1], "3")
        self.assertEqual(flags[flags.index("--repeat-live-max-mae") + 1], "0.15")
        row = json.loads((self.bank / "reports/last_report.json").read_text())["results"][0]
        self.assertEqual((row["seq_frames"], row["runs"], row["repeat_passes"]), (3, 9, 3))
        self.assertEqual(row["repeat_live_comparisons"], 6)
        self.assertEqual(row["repeat_live_max_mae"], 0.06)
        maxima = row["repeat_live_frame_max"]
        self.assertEqual([m["mae"] for m in maxima], [0.06, 0.05, 0.04])
        self.assertEqual([m["max_channel_diff"] for m in maxima], [6, 7, 8])

        # A one-pass binary can produce perfect goldens while ignoring --repeat-live.
        self.set_cfg({"clip": {"seq_passes": 1}})
        short = run_cli(*args, "--repeat-live", "2", env=self.env)
        self.assertEqual(short.returncode, 1, short.stdout)
        self.assertIn("seq_runs(", short.stdout)
        alias = run_cli(*args, "--torture-aliasing", env=self.env)
        self.assertEqual(alias.returncode, 1, alias.stdout)
        self.assertIn("torture_aliasing(unsupported_mseq)", alias.stdout)

        # Normal replay must also reject extra source frames with no golden.
        self.set_cfg({"clip": {"seq_frames": 4}})
        missing = run_cli(*args, env=self.env)
        self.assertEqual(missing.returncode, 1, missing.stdout)
        self.assertIn("seq_goldens(", missing.stdout)
        row = json.loads((self.bank / "reports/last_report.json").read_text())["results"][0]
        self.assertEqual((row["seq_frames"], row["runs"], row["repeat_passes"]), (4, 4, 1))

    def test_sequence_requires_complete_replay_evidence(self) -> None:
        if __package__:
            from . import mframe_bank as bank
        else:
            import mframe_bank as bank

        src = self.root / "clip.mseq"
        src.write_bytes(b"MSEQ01\x00\x00MOCK_SEQ")
        self.assertEqual(self.add_sample("clip", src).returncode, 0)
        entry = bank.load_manifest(self.bank)["entries"]["clip"]
        rc, output, _ = bank.run_replay_cmd(self.mock, [
            str(src), "--seq", "--repeat-live", "2", "--out", str(self.root / "clip.png")])
        self.assertEqual(rc, 0)

        def evaluate(log, sample=entry):
            with mock.patch.object(bank, "run_replay_cmd", return_value=(0, log, bank.parse_replay_output(log))):
                return bank.eval_entry(self.bank, sample, self.mock, 1, False, False, False, self.root, repeat_live=2)

        self.assertEqual(evaluate(output)["status"], "PASS")
        # Keep every PNG and the process exit code intact while corrupting the evidence.
        for old, new in [
            ("loaded_seq", "ignored"), ("mseq frame 1/3", "mseq start frame 1/3"),
            ("mseq frame 2/3", "mseq frame 1/3"), ("mseq frame 3/3", "mseq frame 3/4"),
            ("mseq frame 2/3 f101", "mseq frame 2/3 f999"),
            ("repeat_live frame=4", "ignored"), ("repeat_live frame=5", "repeat_live frame=4"),
            ("mseq_flicker frames=3", "mseq_flicker frames=6"), ("runs=6", "runs=3"),
            ("mseq_flicker", "ignored"), ("rendered ->", "ignored"),
        ]:
            with self.subTest(old=old, new=new):
                self.assertIn(old, output)
                self.assertEqual(evaluate(output.replace(old, new, 1))["status"], "FAIL")
        # Keep exactly the same comparison rows and indices, but move them
        # outside the matching frame's start/completion interval.
        rows = output.splitlines()
        checks = [line for line in rows if "replay: repeat_live frame=" in line]
        self.assertEqual(len(checks), 3)
        for offset in (-1, 1):
            with self.subTest(offset=offset):
                moved = rows.copy()
                index = moved.index(checks[0])
                moved.insert(index + offset, moved.pop(index))
                self.assertEqual(evaluate("\n".join(moved))["status"], "FAIL")
        grouped = [line for line in rows if line not in checks]
        end = next(i for i, line in enumerate(grouped) if "mseq_flicker" in line)
        grouped[end:end] = checks
        self.assertEqual(evaluate("\n".join(grouped))["status"], "FAIL")

        # Corrupt all pass completions identically. Comparing them only against
        # one another would miss the disagreement with the original requests.
        for old, new in [
            ("mseq frame 2/3 f101", "mseq frame 2/3 f999"),
            ("mseq frame 2/3 f101", "mseq frame 2/3 f100"),
            ("mseq start frame 1/3", "missing frame 1/3"),
            ("mseq start frame 3/3", "mseq start frame 2/3"),
        ]:
            with self.subTest(all_passes=old, new=new):
                self.assertEqual(output.count(old), 2)
                self.assertEqual(evaluate(output.replace(old, new))["status"], "FAIL")
        rows = output.splitlines()
        index = next(i for i, line in enumerate(rows) if "mseq frame 1/3" in line)
        rows[index], rows[index + 1] = rows[index + 1], rows[index]
        self.assertEqual(evaluate("\n".join(rows))["status"], "FAIL")
        for goldens in ([], entry["seq_goldens"][:-1]):
            with self.subTest(goldens=goldens):
                self.assertEqual(evaluate(output, dict(entry, seq_goldens=goldens))["status"], "FAIL")

    def test_layer3_upgrades_metrics_torture_stage1_and_mseq(self) -> None:
        # 1. Stage-1 metadata detection + --from-stage1-if-present + --repeat-live + --torture-aliasing
        self.set_cfg({"s1_scene": {"has_stage1": True}})
        r_add = self.add_sample("s1_scene", self.src_a, "--tag", "fast_smoke")
        self.assertEqual(r_add.returncode, 0, r_add.stderr)
        meta = json.loads((self.bank / "golden" / "s1_scene.meta.json").read_text())
        self.assertTrue(meta["has_stage1"])

        self.env_log.unlink(missing_ok=True)
        r_run = run_cli(
            "run", "--bank", str(self.bank), "--replay-bin", str(self.mock),
            "--repeat-live", "3", "--torture-aliasing", "--from-stage1-if-present",
            env=self.env,
        )
        self.assertEqual(r_run.returncode, 0, r_run.stdout + r_run.stderr)
        rec = json.loads(self.env_log.read_text().splitlines()[-1])
        self.assertIn("--repeat-live", rec["args"])
        self.assertIn("3", rec["args"])
        self.assertIn("--torture-aliasing", rec["args"])
        self.assertIn("--from-stage1", rec["args"])

        # Whiteout flash trips white_delta + gt20 + p99 metrics
        self.set_cfg({"s1_scene": {"white_flash": True}})
        r_wf = run_cli("run", "--bank", str(self.bank), "--replay-bin", str(self.mock), env=self.env)
        self.assertNotEqual(r_wf.returncode, 0)
        self.assertIn("white_delta(", r_wf.stdout)
        self.assertIn("gt20(", r_wf.stdout)
        self.assertIn("p99(", r_wf.stdout)

        # Torture aliasing failure fails run
        self.set_cfg({"s1_scene": {"torture_ok": False}})
        r_ta = run_cli(
            "run", "--bank", str(self.bank), "--replay-bin", str(self.mock),
            "--torture-aliasing", env=self.env,
        )
        self.assertNotEqual(r_ta.returncode, 0)
        self.assertIn("torture_aliasing(", r_ta.stdout)

        # 2. Multi-frame .mseq add, pass, and per-frame / alt_px failure detection
        src_seq = self.root / "triad.mseq"
        src_seq.write_bytes(b"MSEQ01\x00\x00MOCK_SEQ")
        self.set_cfg({"triad_seq": {"seq_frames": 3}})
        r_sadd = self.add_sample("triad_seq", src_seq, "--tag", "mseq")
        self.assertEqual(r_sadd.returncode, 0, r_sadd.stderr)
        manifest = json.loads((self.bank / "manifest.json").read_text())
        self.assertTrue(manifest["entries"]["triad_seq"]["is_mseq"])
        self.assertEqual(len(manifest["entries"]["triad_seq"]["seq_goldens"]), 3)

        r_spass = run_cli(
            "run", "--bank", str(self.bank), "--replay-bin", str(self.mock),
            "--filter", "triad_seq", env=self.env,
        )
        self.assertEqual(r_spass.returncode, 0, r_spass.stdout + r_spass.stderr)

        # Frame 1 white flash inside .mseq must fail even if final frame (frame 2) is clean!
        self.set_cfg({"triad_seq": {"seq_frames": 3, "bad_seq_frame": 1}})
        r_sbad = run_cli(
            "run", "--bank", str(self.bank), "--replay-bin", str(self.mock),
            "--filter", "triad_seq", env=self.env,
        )
        self.assertNotEqual(r_sbad.returncode, 0)
        self.assertIn("f01:white_delta(", r_sbad.stdout)

        # Nonzero alternating flicker pixels must fail .mseq
        self.set_cfg({"triad_seq": {"seq_frames": 3, "seq_alt_px": 12}})
        r_salt = run_cli(
            "run", "--bank", str(self.bank), "--replay-bin", str(self.mock),
            "--filter", "triad_seq", env=self.env,
        )
        self.assertNotEqual(r_salt.returncode, 0)
        self.assertIn("seq_alt_px(12>0)", r_salt.stdout)


if __name__ == "__main__":
    unittest.main()
