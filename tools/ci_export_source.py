#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Rebuild Mariachii-Source.tar.gz from the pinned upstream source kit and a newer checkout.

The upstream kit supplies the reviewed companion repositories, snapshots and
downloads. The checkout supplies the newer project tree and the shader compiler
patch, which is replayed over the kit's restored PS5_Lichii source tree.
"""

import argparse
import gzip
import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from package_source import (
    RECOMPILER_PATCH,
    SNAPSHOTS,
    SourceTar,
    TOP,
    TREES,
    git_tree,
    project_file,
)
from runtime_sources import ARCHIVES as RUNTIME_ARCHIVES
from source_notices import credits, notice_block, restore
from standalone_inputs import ARCHIVES as STANDALONE_ARCHIVES

ROOT = Path(__file__).resolve().parents[1]
# The source kit release pinned by .github/workflows/release.yml.
KIT_PATCH_SHA256 = "db68ec7bbe0b38c9647bb2c2dc48bbc67617368926255c813b81632d63e59e8a"
OLD_PATCH_PREAMBLE = b"Mariachii shader compiler changes, 2026-12-22\n"


def kit_root(path):
    root = path.resolve()
    if (root / TOP / "sources").is_dir():
        return root / TOP
    if (root / "sources").is_dir():
        return root
    raise ValueError(f"{path} is not an extracted Mariachii-Source.tar.gz tree")


def strip_patch_preamble(patch):
    start = patch.find(b"diff --git ")
    if start < 0:
        raise ValueError("The kit shader patch has no diff header")
    return patch[start:]


def patch_paths(diff):
    changes = diff.splitlines()
    if not changes or any(
        not re.fullmatch(rb"M\tsrc/shader_recompiler/[\w./-]+\.(?:cpp|h)", line)
        for line in changes
    ):
        raise ValueError("Unexpected paths or operations in the shader compiler patch")
    return changes


def run_git(directory, *args, input_data=None):
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(directory), *args],
        input=input_data,
        check=True,
        capture_output=True,
    )


def remove_readonly(func, path, _error):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def remove_tree(path):
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=remove_readonly)
    else:
        shutil.rmtree(path, onerror=remove_readonly)


def reconstruct_lichii(kit, checkout, destination):
    """Turn the kit's patched, credited PS5_Lichii snapshot into the checkout's version."""
    source = kit / "sources/PS5_Lichii"
    if not source.is_dir() or source.is_symlink():
        raise ValueError("The source kit is missing sources/PS5_Lichii")
    shutil.copytree(source, destination, symlinks=True)

    lines = credits((checkout / "LICENSES/Lichii-history.txt").read_bytes())
    unrestored = 0
    for path, line in lines.items():
        if not path.startswith("sources/PS5_Lichii/"):
            continue
        relative = path[len("sources/PS5_Lichii/") :]
        target = destination / relative
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"Missing credited PS5_Lichii source {path}")
        data = target.read_bytes()
        marker, block = notice_block(line)
        if data.count(block) != 1:
            raise ValueError(f"Unexpected restored credit in {path}")
        target.write_bytes(data.replace(block, marker, 1))
        unrestored += 1

    old_patch = (kit / RECOMPILER_PATCH).read_bytes()
    if hashlib.sha256(old_patch).hexdigest() != KIT_PATCH_SHA256:
        raise ValueError(
            "The source kit's shader compiler patch differs from the pinned kit"
        )
    old_diff = strip_patch_preamble(old_patch)
    if not old_patch.startswith(OLD_PATCH_PREAMBLE):
        raise ValueError("Unexpected shader compiler patch preamble in the source kit")
    new_patch = (checkout / RECOMPILER_PATCH).read_bytes()
    if not new_patch.startswith(b"diff --git "):
        raise ValueError(
            "The checkout shader compiler patch must start with a diff header"
        )

    run_git(destination, "init", "-q")
    run_git(destination, "config", "core.autocrlf", "false")
    run_git(destination, "add", "-A", "-f")
    run_git(
        destination,
        "-c",
        "user.name=Mariachii CI",
        "-c",
        "user.email=ci@example.invalid",
        "commit",
        "-q",
        "-m",
        "kit snapshot",
    )
    run_git(
        destination, "apply", "-R", "--whitespace=error-all", "-", input_data=old_diff
    )
    run_git(destination, "add", "-A", "-f")
    run_git(
        destination,
        "-c",
        "user.name=Mariachii CI",
        "-c",
        "user.email=ci@example.invalid",
        "commit",
        "-q",
        "-m",
        "base PS5_Lichii",
    )
    run_git(destination, "apply", "--whitespace=error-all", "-", input_data=new_patch)
    run_git(destination, "add", "-A", "-f")
    diff = subprocess.check_output(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(destination),
            "diff",
            "--cached",
            "--name-status",
            "--no-renames",
            "HEAD",
        ]
    )
    changes = patch_paths(diff)
    remove_tree(destination / ".git")
    restored = 0
    for path, line in lines.items():
        if not path.startswith("sources/PS5_Lichii/"):
            continue
        relative = path[len("sources/PS5_Lichii/") :]
        target = destination / relative
        target.write_bytes(restore(path, target.read_bytes(), line))
        restored += 1
    if unrestored != 196 or restored != 196:
        raise ValueError(
            f"Expected 196 credited PS5_Lichii files, found {unrestored}/{restored}"
        )
    return len(changes), hashlib.sha256(new_patch).hexdigest()


def walk_tree(base, prefix):
    """Yield files and symlinks in stable path order without following links."""
    stack = [(base, prefix)]
    while stack:
        directory, rel = stack.pop()
        entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        directories = []
        for entry in entries:
            name = f"{rel}/{entry.name}" if rel else entry.name
            if entry.is_symlink():
                link = os.readlink(entry.path)
                # Extracting the kit on Windows stores link targets with backslashes.
                yield name, link.replace("\\", "/")
            elif entry.is_dir(follow_symlinks=False):
                directories.append((Path(entry.path), name))
            elif entry.is_file(follow_symlinks=False):
                data = Path(entry.path).read_bytes()
                mode = stat.S_IMODE(entry.stat(follow_symlinks=False).st_mode)
                yield name, data, mode
            else:
                raise ValueError(f"Unsupported entry in source kit: {name}")
        stack.extend(reversed(directories))


def kit_sources(kit, lichii):
    sources = kit / "sources"
    if not sources.is_dir():
        raise ValueError("The source kit is missing sources/")
    entries = sorted(os.scandir(sources), key=lambda entry: entry.name)
    for entry in entries:
        if entry.name == "ps5-payload-sdk.zip":
            continue
        prefix = f"sources/{entry.name}"
        if entry.is_symlink():
            raise ValueError(f"Unexpected top-level source link {prefix}")
        base = lichii if entry.name == "PS5_Lichii" else Path(entry.path)
        if base.is_dir():
            yield from walk_tree(base, prefix)
        elif base.is_file():
            yield (
                prefix,
                base.read_bytes(),
                stat.S_IMODE(entry.stat(follow_symlinks=False).st_mode),
            )
        else:
            raise ValueError(f"Unsupported entry in source kit: {prefix}")


def write_archive(destination, checkout, ref, kit, lichii):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Select a new --output path to preserve {destination}")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / "source.tar.gz"
        with gzip.GzipFile(path, mode="wb", mtime=0, compresslevel=6) as stream:
            with tarfile.open(fileobj=stream, mode="w|") as archive:
                out = SourceTar(archive)
                shader_patch = None
                for name, data, mode in git_tree(checkout, ref, []):
                    if not isinstance(data, bytes):
                        raise ValueError(f"Unexpected project link {name}")
                    if name == RECOMPILER_PATCH:
                        shader_patch = data
                    out.add(name, project_file(name, data), mode)
                if not shader_patch:
                    raise ValueError(
                        f"Missing {RECOMPILER_PATCH} in the selected revision"
                    )
                for entry in kit_sources(kit, lichii):
                    if len(entry) == 2:
                        out.add(entry[0], entry[1])
                    else:
                        out.add(entry[0], entry[1], entry[2])
                versions = [
                    f"Mariachii {ref}",
                    "PS5 Payload SDK base v0.45 "
                    "a7685ce8e97ce1f8a4f38253a41d54241c9124f1",
                ]
                versions.extend(f"{tree} {tree_ref}" for tree, tree_ref, _ in TREES)
                versions.append(
                    f"Mariachii applied {RECOMPILER_PATCH} (2026-12-22, "
                    f"SHA-256 {hashlib.sha256(shader_patch).hexdigest()}) to PS5_Lichii."
                )
                versions.extend(SNAPSHOTS)
                versions.append(
                    "Mariachii exporter (2026-12-19) generalizes example host addresses and local paths."
                )
                versions.append(
                    "Mariachii exporter (2026-12-20) restores PS5_Lichii credits listed in LICENSES/Lichii-history.txt."
                )
                versions.append(
                    "The PS5 build omits the three Gallium-only AMD processing libraries, unused DRM interfaces and legacy RPC services."
                )
                versions.extend(
                    f"LLVM runtime subset from llvm-project-{v}.src.tar.xz (SHA-256 {h})"
                    for v, h in RUNTIME_ARCHIVES.items()
                )
                versions.extend(
                    f"{name} {rev} (archive SHA-256 {digest})"
                    for name, (rev, digest) in STANDALONE_ARCHIVES.items()
                )
                versions.append(
                    "sirit uses the v1.0.5 include layout. The format-specific Zstandard source is built from hexkyz/zstd."
                )
                versions.append(
                    "See NOTICE.md for credits, file-specific terms and relinking."
                )
                out.add("SOURCE-INPUTS.txt", ("\n".join(versions) + "\n").encode())
                out.finish()
        os.replace(path, destination)
    print(f"Exported {len(out.paths)} files to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kit",
        type=Path,
        required=True,
        help="Extracted official Mariachii-Source.tar.gz tree",
    )
    parser.add_argument("--repo", type=Path, default=ROOT, help="Fork checkout")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "dist/Mariachii-Source.tar.gz"
    )
    parser.add_argument(
        "--revision", default="HEAD", help="Git revision to export (default: HEAD)"
    )
    args = parser.parse_args()
    checkout = args.repo.resolve()
    kit = kit_root(args.kit)
    ref = subprocess.check_output(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(checkout),
            "rev-parse",
            "--verify",
            args.revision + "^{commit}",
        ],
        text=True,
    ).strip()
    with tempfile.TemporaryDirectory() as tmp:
        lichii = Path(tmp) / "PS5_Lichii"
        changed, patch_hash = reconstruct_lichii(kit, checkout, lichii)
        print(
            f"Replayed {RECOMPILER_PATCH} (SHA-256 {patch_hash}) over {changed} PS5_Lichii files"
        )
        write_archive(args.output.resolve(), checkout, ref, kit, lichii)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"CI source export failed. {exc}") from exc
