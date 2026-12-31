#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

"""Check physical line and byte budgets on first-party source and build inputs."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

LINE_LIMIT = 2800
BYTE_LIMIT = 160 * 1024  # 163,840 bytes
PREFERRED_MIN_LINES = 600
PREFERRED_MAX_LINES = 2500

CUSTOM_LIMITS = {
    "gpu/parallel_recorder.h": 1100,
    "kernel/ipc_hle.h": 1100,
    "kernel/ipc_hle.cpp": 2500,
}

# Explicit, narrow exclusions: generated assets, locales, and vendored third-party trees.
EXCLUDED_ROOTS = ("ui/generated/", "ui/locales/", "sources/")

# Generated headers emitted by tools/build_gpu_shaders.py (hand-written GLSL remains in scope).
GENERATED = {
    "gpu/astc_gpu_shaders.h",
    "gpu/test_shaders.h",
    "gpu/mesh_dist_atomic_spv.h",
    "gpu/mesh_batch_spv.h",
    "gpu/indirect_governor_spv.h",
    "gpu/ssbo_block_hash_spv.h",
}

SUFFIXES = {
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl", ".inc",
    ".m", ".mm", ".s", ".asm", ".cmake", ".mk", ".py", ".sh", ".bash", ".ps1",
    ".glsl", ".comp", ".frag", ".vert", ".geom", ".tesc", ".tese", ".mesh", ".task",
    ".js", ".cjs", ".mjs", ".ts", ".tsx", ".html", ".css", ".rs", ".yml", ".yaml",
}


def eligible(name: str) -> bool:
    if name.startswith(EXCLUDED_ROOTS) or name in GENERATED:
        return False
    path = PurePosixPath(name)
    return path.suffix.lower() in SUFFIXES or path.name in ("Makefile", "CMakeLists.txt")


def paths(root: Path) -> list[str]:
    # Linked Git worktrees use a regular .git file, so check .exists() rather than .is_dir().
    # Source tarballs ship SOURCE.sha256 without .git and avoid build outputs inside the tree.
    if (root / ".git").exists():
        data = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z", "--cached"])
        names = {os.fsdecode(p) for p in data.split(b"\0") if p}
    else:
        manifest = root / "SOURCE.sha256"
        if not manifest.is_file():
            raise ValueError(f"Neither .git nor SOURCE.sha256 found under {root}")
        names = set()
        for row in manifest.read_text(encoding="utf-8").splitlines():
            digest, separator, name = row.partition("  ")
            if (
                not separator
                or len(digest) != 64
                or not name
                or name.startswith("/")
                or ".." in name.split("/")
            ):
                raise ValueError("Invalid source inventory entry")
            names.add(name)
    files = sorted(name for name in names if eligible(name))
    if not files:
        raise ValueError("No eligible first-party files found")
    return files


@dataclass(frozen=True)
class Size:
    name: str
    lines: int
    bytes: int

    @property
    def limit(self) -> int:
        return CUSTOM_LIMITS.get(self.name, LINE_LIMIT)

    def violations(self) -> list[str]:
        errors = []
        if self.lines > self.limit:
            errors.append(f"{self.name} exceeds {self.limit} lines ({self.lines} lines)")
        if self.bytes > BYTE_LIMIT:
            errors.append(f"{self.name} exceeds {BYTE_LIMIT} bytes ({self.bytes} bytes)")
        return errors


def measure(name: str, data: bytes) -> Size:
    lines = data.count(b"\n") + int(bool(data) and not data.endswith(b"\n"))
    return Size(name, lines, len(data))


def inventory(root: Path) -> list[Size]:
    resolved_root = root.resolve()
    result = []
    for name in paths(root):
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(resolved_root):
            raise ValueError(f"Unexpected linked first-party source {name}")
        result.append(measure(name, path.read_bytes()))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository or unpacked source-package root to check",
    )
    parser.add_argument("--json", action="store_true", help="print the complete measured inventory")
    args = parser.parse_args(argv)
    try:
        sizes = inventory(args.root)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Modularity check failed with {exc}", file=sys.stderr)
        return 2
    errors = [error for size in sizes for error in size.violations()]
    if args.json:
        print(json.dumps([asdict(s) for s in sizes], indent=2))
    else:
        advisory_high = sum(
            1 for s in sizes if s.lines > PREFERRED_MAX_LINES and s.lines <= s.limit
        )
        print(
            f"Checked {len(sizes)} first-party files, {len(errors)} violations "
            f"(advisory >{PREFERRED_MAX_LINES} lines: {advisory_high})"
        )
        print("Closest to the line or byte limit")
        for s in sorted(sizes, key=lambda f: -max(f.lines / f.limit, f.bytes / BYTE_LIMIT))[:10]:
            print(f"{s.lines:5} lines  {s.bytes / 1024:6.1f} KiB  {s.name}")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
