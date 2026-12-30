# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only


"""Check the CPU/RAM/Event/FPCR/SDMC/AudRen fixture across fresh processes."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run(runner, fixture, snapshot, sdmc_dir, mode):
    result = subprocess.run(
        [
            runner,
            fixture,
            "--expect-exit",
            "--timeout-ms",
            "5000",
            "--sdmc",
            str(sdmc_dir),
            "--test-cpu-ram-" + mode,
            str(snapshot),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=11,
    )
    log = result.stdout
    success = ("run-nro: PASS", "Sol state PASS", "Sol cancel consumed")
    failures = ("run-nro: FAIL", "Sol state FAIL", "VUID-", "Validation Error", "Validation Warning")
    markers = ("Sol state boot", "Sol state ready")
    if (
        result.returncode != 0
        or any(text not in log for text in success)
        or any(text in log for text in failures)
        or any(log.count(marker) != int(mode == "out") for marker in markers)
    ):
        print(log)
        raise SystemExit(f"CPU/RAM/Event/SDMC {mode} failed or did not resume from the checkpoint")


def run_corrupt(runner, fixture, corrupt_snapshot, sdmc_dir):
    result = subprocess.run(
        [
            runner,
            fixture,
            "--expect-exit",
            "--timeout-ms",
            "5000",
            "--sdmc",
            str(sdmc_dir),
            "--test-cpu-ram-in",
            str(corrupt_snapshot),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=11,
    )
    if result.returncode <= 0 or "run-nro: FAIL" not in result.stdout or "Sol state PASS" in result.stdout:
        print(result.stdout)
        raise SystemExit(f"Corrupt checkpoint was not cleanly rejected (rc={result.returncode})")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="sol-state-") as folder:
        root = Path(folder)
        sdmc = root / "sdmc"
        sdmc.mkdir()
        path = root / "workers.sol"
        run(sys.argv[1], sys.argv[2], path, sdmc, "out")
        if not (sdmc / "sol_probe.bin").is_file():
            raise SystemExit("Expected sdmc:/sol_probe.bin to be created during capture")

        # Repeated deterministic restore from the same checkpoint.
        for _ in range(2):
            run(sys.argv[1], sys.argv[2], path, sdmc, "in")

        # Bitflipped/corrupt checkpoint must be rejected cleanly before executing guest code.
        corrupt = root / "corrupt.sol"
        shutil.copy2(path, corrupt)
        raw = bytearray(corrupt.read_bytes())
        if len(raw) < 128:
            raise SystemExit("Unexpectedly small checkpoint file")
        raw[-32] ^= 0x55
        corrupt.write_bytes(raw)
        run_corrupt(sys.argv[1], sys.argv[2], corrupt, sdmc)
