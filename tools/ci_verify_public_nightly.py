#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Verify a public nightly PS5 build has zero bug-reporting/dev leaks and embeds Nightly-<build ID>."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

from package_homebrew import ARCHIVE, TITLE, verify as verify_zip
from package_release import check_public_symbols, check_recording_paths

FORBIDDEN_PUBLIC_STRINGS = (
    b'"incident_clock":"monotonic"',
    b"VerifyServerHandshake",
    b"UploadPendingCrashes",
    b"SaveCrashContextFromSignal",
    b"ReportIncident",
    b"tester.ini",
    b"DebugServer::Start(",
    b"__llvm_profile_",
)


def find_llvm_nm(root: Path) -> str:
    sdk_nm = root / "build/deps/native/ps5-payload-sdk/bin/llvm-nm"
    if sdk_nm.is_file() and os.access(sdk_nm, os.X_OK):
        return str(sdk_nm)
    if env_sdk := os.environ.get("PS5_PAYLOAD_SDK"):
        cand = Path(env_sdk) / "bin/llvm-nm"
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    found = shutil.which("llvm-nm")
    if found:
        return found
    raise ValueError("Missing llvm-nm required to audit public nightly symbols")


def check_forbidden_strings(blob: bytes, label: str) -> None:
    leaked = [needle.decode("ascii", errors="replace") for needle in FORBIDDEN_PUBLIC_STRINGS if needle in blob]
    if leaked:
        raise ValueError(f"Forbidden dev/bug-reporting strings found in {label}: {', '.join(leaked)}")


def verify_public_nightly(root: Path, build_dir: Path, dist_dir: Path, expect_display_version: str) -> None:
    cache_path = build_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        raise ValueError(f"Missing CMakeCache.txt at {cache_path}")
    settings = set(cache_path.read_text(encoding="utf-8").splitlines())
    if "MARIACHII_PUBLIC_BUILD:BOOL=1" not in settings:
        raise ValueError("Nightly build must set MARIACHII_PUBLIC_BUILD=1")
    if "MARIACHII_TESTER_BUILD:BOOL=OFF" not in settings and "MARIACHII_TESTER_BUILD:BOOL=0" not in settings:
        raise ValueError("Nightly build must disable MARIACHII_TESTER_BUILD")
    if "MARIACHII_PGO_MODE:STRING=off" not in settings:
        raise ValueError("Nightly build must use MARIACHII_PGO_MODE=off")

    elf_path = build_dir / "bin/mariachii-ps5"
    app_dir = dist_dir / TITLE
    eboot_path = app_dir / "eboot.bin"
    zip_path = dist_dir / ARCHIVE.name
    if not elf_path.is_file() or not eboot_path.is_file() or not zip_path.is_file():
        raise ValueError(f"Missing expected build outputs under {build_dir} or {dist_dir}")

    # 1. Symbol-level audit (identical to package_release.check_public_symbols).
    llvm_nm = find_llvm_nm(root)
    symbols = subprocess.check_output([llvm_nm, "-C", str(elf_path)])
    check_public_symbols(symbols)

    # 2. Raw binary audit on both unstripped ELF and staged PS5 eboot.bin.
    elf_bytes = elf_path.read_bytes()
    eboot_bytes = eboot_path.read_bytes()
    check_recording_paths(elf_bytes)
    check_recording_paths(eboot_bytes)
    check_forbidden_strings(elf_bytes, elf_path.name)
    check_forbidden_strings(eboot_bytes, eboot_path.name)

    # 3. Verify the exact UI display version string (Nightly-<build ID>) is embedded.
    expect_bytes = expect_display_version.encode("utf-8")
    if expect_bytes not in elf_bytes:
        raise ValueError(f"Expected UI version {expect_display_version!r} not found in {elf_path}")
    if expect_bytes not in eboot_bytes:
        raise ValueError(f"Expected UI version {expect_display_version!r} not found in {eboot_path}")

    # 4. Verify staged stamp and homebrew ZIP integrity (rejects tester binaries).
    stamp = (app_dir / ".mariachii_sha").read_text(encoding="utf-8").strip()
    if stamp != hashlib.sha256(elf_bytes).hexdigest():
        raise ValueError("Staged .mariachii_sha does not match built mariachii-ps5 ELF")
    verify_zip(zip_path, app_dir, tester_sha256=None)

    print(
        f"Public nightly verified OK: version={expect_display_version} "
        f"zip={zip_path.name} sha256={hashlib.sha256(zip_path.read_bytes()).hexdigest()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--dist-dir", type=Path, required=True)
    parser.add_argument("--expect-display-version", required=True)
    args = parser.parse_args()
    try:
        verify_public_nightly(args.root.resolve(), args.build_dir.resolve(),
                              args.dist_dir.resolve(), args.expect_display_version)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Nightly verification failed: {exc}")


if __name__ == "__main__":
    main()
