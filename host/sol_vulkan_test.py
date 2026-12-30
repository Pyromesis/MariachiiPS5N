# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Verify the first post-load presents, raw parser state and paired report images."""
import hashlib
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(root, *args):
    result = subprocess.run(args, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=45, text=True, errors="replace")
    log = result.stdout
    if result.returncode or "VUID-" in log or "Validation Error" in log:
        print(log)
        raise RuntimeError(f"{args[0]} failed validation or exited {result.returncode}")
    return log


def inspect_native(path, start, count):
    # Every pixel has a known color. After a checkpoint the red component
    # depends on an earlier render target that must survive the restore.
    with path.open("rb") as src:
        bgra, *ids = struct.unpack(f"<{count + 1}Q", src.read((count + 1) * 8))
        if bgra not in (0, 1) or ids != list(range(start, start + count)):
            raise RuntimeError(f"{path.name} incorrect frame order {ids} or format {bgra}")
        for frame in ids:
            f = frame - 1
            value = 224 if f & 1 else 32
            red = value // 2 if start > 1 else value
            r, b = (value, red) if bgra else (red, value)
            expected = bytes((r, 17 + 31 * f, b, 255)) * (1920 * 1080)
            if src.read(len(expected)) != expected:
                raise RuntimeError(f"{path.name} unexpected pixels at frame {frame}")
        if src.read(1):
            raise RuntimeError(f"{path.name} trailing image data")


def check(root, runner, fixture, replay):
    (root / "sd").mkdir()
    trial = root / "sd/sol-journey/profiles/2"
    trial.mkdir(parents=True)
    (trial / ".sol-disposable").write_text("disposable-profile-2\n")
    def archives():
        versions = {}
        for path in (trial / "quick").rglob("*.sol*"):
            stat = path.stat()
            versions[path] = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        return versions

    for mode in ("control", "save", "restore", "report", "select", "load", "park", "continue"):
        report = mode == "report"
        restart = mode in ("select", "park")
        start = 1 if report else 5 if mode == "continue" else 3
        last = 4 if restart else 6
        count = last - start + 1
        flag = "--report-frames" if report else "--sol-frames"
        state = [] if mode in ("control", "report") else ["--sol-vulkan", mode]
        if not restart:
            state.append("--expect-exit")
        sequence = mode + ".mseq"
        rgb = "224,172,224" if report else "112,110,224" if restart else "112,172,224"
        # The control closes its GPU cache on exit. Reuse that guest SD for
        # the direct comparison, keeping the cold menu journey independent.
        sd = root / "sd/guest" if mode == "control" else root / "sd"
        args = [runner, fixture, "--arg", "dm_scene_transition.nro " + flag,
                "--pair-native", "--sdmc", str(sd), "--capture-seq", sequence,
                str(count), "--capture-frame", str(start), "--frames", str(last),
                "--expect-rgb", f"960,540,{rgb},1", "--timeout-ms", "30000", *state]
        if mode in ("control", "report"):
            args.append("--console-output")
        if mode == "restore":
            checkpoint = root / "sd/sol-checkpoint"
            def slot_digest():
                with (checkpoint / "state.sol").open("rb") as slot:
                    return hashlib.file_digest(slot, "sha256").digest()
            original = slot_digest()
            newer = root / "sd/guest/newer.dat"
            newer.write_bytes(b"external progress")
            refused = subprocess.run(args, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     timeout=45, text=True, errors="replace")
            if (refused.returncode <= 0 or "Related save or SD files have changed" not in refused.stdout or
                    "VUID-" in refused.stdout or "Validation Error" in refused.stdout or
                    newer.read_bytes() != b"external progress" or slot_digest() != original or
                    (root / sequence).exists()):
                raise RuntimeError("External change did not block restore safely\n" + refused.stdout[-2000:])
            newer.unlink()
            print("Restore refused changed SD data before any present. Retrying the same slot.", flush=True)
        if mode == "load":
            original_slots = archives()
            if len(original_slots) != 1 or next(iter(original_slots)).name != "slot_0.sol":
                raise RuntimeError("Selecting Load must leave only the chosen numbered slot")
        log = run(root, *args)
        if f"paired {count} full-resolution" not in log or f"presents={last} " not in log:
            raise RuntimeError(f"{mode} incomplete live evidence\n{log[-2000:]}")
        if restart or mode in ("load", "continue"):
            progress = list((trial / "save").glob("*/position.dat"))
            value = b"A" if mode == "load" else b"new position B"
            if mode in ("park", "continue"):
                value = b"resume position"
                if len(list((trial / "quick").glob("*/resume.sol"))) != int(mode == "park"):
                    raise RuntimeError("Quick Resume did not survive until the first successful handoff")
            if len(progress) != 1 or progress[0].read_bytes() != value:
                raise RuntimeError(f"{mode} restored the wrong ordinary save")
            if mode == "load" and archives() != original_slots:
                raise RuntimeError("Direct Load changed the saved archives")
            if mode == "park":
                # Ensure the reloaded tree comes from the checkpoint.
                progress[0].write_bytes(b"later")
        inspect_native(root / (sequence + ".native"), start, count)
        for raw in (False, True):
            args = ["--from-stage1"] if raw else []
            if mode in ("restore", "load", "continue"):
                args.append("--verify-state-resources")
            data = run(root, replay, sequence, "--seq", "--expect-reference", "--expect-complete",
                       *args, "--out", "check.png")
            if "--verify-state-resources" in args and "checkpoint resources exact" not in data:
                raise RuntimeError(f"{mode} raw={raw} resource check missing\n{data[-2000:]}")
            matches = data.count("mseq_live: changed RGB pixels=0/2073600 ")
            if matches != count or (raw and data.count("from-stage1 parsed") != count):
                raise RuntimeError(f"{mode} raw={raw} incomplete or divergent\n{data[-2000:]}")
        print(f"{mode} passed {count} live frames and both replay paths", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="sol-vulkan-") as work:
        check(Path(work), *[str(Path(p).resolve()) for p in sys.argv[1:]])
