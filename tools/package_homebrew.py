#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Stage reviewed launcher and PS5 artwork and produce a reproducible homebrew ZIP."""
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

from gamedb_seed import ROOT, SEED, check

TITLE = "PPSA99021"
ARCHIVE = ROOT / "dist/Mariachii-PS5.zip"
# ReportIncident::Snapshot is linked only into tester executables.
TESTER_REVISION = re.compile(rb'\{"git_rev":"([0-9a-f]{12,40}|source)","incident_clock":"monotonic"')
# Explicit list, so a stray file in LICENSES cannot enter a public release.
LICENSES = (
    "Apache-2.0", "BSL-1.0", "CC-BY-4.0", "CC0-1.0", "FreeBSD",
    "LGPL-2.1", "LLVM", "LLVM-runtimes", "Library-components", "MIT", "MPL-2.0",
    "Media-components", "Mesa", "Mesa-components", "Opus",
    "SDK-platform", "SPIRV-Headers", "Zstandard", "dav1d", "fmt", "stb",
)
STATIC_UI = (
    "dual.m3d.zst", "joy.m3d.zst", "pro.m3d.zst", "Controllers.txt",
    "x-mark.png", "overlay.png", "quick.png", "LICENSE-bootstrap-icons.txt",
    "glyphs.png", "rewards.png", "portraits.png", "mihawk.png", "flags.png", "LICENSE-flag-icons.txt",
    "portraits-fiesta.png", "portraits-legends.png", "portraits-snacks.png", "portraits-space.png",
    "window-seat.ogg", "star-quilt.ogg", "rainy-arcade.ogg", "tiny-tram.ogg",
    "LICENSE-octicons.txt", "gamedb.cc0", "GameDB.txt", "LICENSE-GameDB.txt",
    "titles-latin.zst", "titles-cjk.zst", "titles-thai.zst", "titles-arabic.zst",
)
RUNTIME = (
    "eboot.bin", "sce_module/libc.prx",
    "ui/ca-bundle.crt", "ui/LICENSE-artwork-tools.txt",
)
# The PS5 reads these before Mariachii starts. Stage them even on builds
# where the executable hasn't changed and the linker doesn't run.
SOURCES = {
    "DOWNLOADS.md": "DOWNLOADS.md",
    "NOTICE.md": "NOTICE.md",
    **{f"LICENSES/{name}.txt": f"LICENSES/{name}.txt" for name in LICENSES},
    "sce_sys/param.json": "platform/ps5/sce_sys/param.json",
    "sce_sys/icon0.png": "platform/ps5/sce_sys/icon0.png",
    "sce_sys/pic0.dds": "platform/ps5/sce_sys/pic0.dds",
    "sce_sys/pic1.dds": "platform/ps5/sce_sys/pic1.dds",
    "ui/LICENSE-Mariachii.txt": "LICENSE",
    **{"ui/" + name: "ui/assets/" + name for name in STATIC_UI},
}
MEMBERS = tuple(sorted((*RUNTIME, *SOURCES)))


def archive_members():
    # Offline translation labels and application IDs share a single asset.
    if os.environ.get("MARIACHII_OMIT_CATALOG") == "1":
        return tuple(key for key in MEMBERS if key != "ui/gamedb.cc0")
    return MEMBERS


def check_title(data):
    param = json.loads(data)
    if not isinstance(param, dict) or param.get("titleId") != TITLE or \
            param.get("contentId") != f"IV0000-{TITLE}_00-PS5MARIACHII0000":
        raise ValueError(f"Expected the Mariachii title and content IDs for {TITLE}")
    if param.get("applicationDrmType") != "free":
        raise ValueError("Expected applicationDrmType='free' in sce_sys/param.json (prevents PS5 Home padlock)")
    version = param.get("contentVersion")
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]{2}\.[0-9]{3}\.[0-9]{3}", version):
        raise ValueError("Expected a PS5 contentVersion in NN.NNN.NNN format")
    return version


def display_version(version, releases=ROOT / "docs/releases"):
    # Only use release headers from this package series. Ignore links to other
    # versions in the body and drafts for builds newer than this one.
    series, serial = version.rsplit(".", 1)
    labels = {}
    for path in releases.glob("*.md"):
        with path.open(encoding="utf-8") as source:
            header = source.read(2048)
        match = re.search(r"^# Mariachii (Alpha [0-9]+(?:\.[0-9]+)*)[ \t]*\n\s*"
                          r"\*\*[^*\n]*?(?<![0-9.])([0-9]{2}\.[0-9]{3}\.[0-9]{3})[ \t]*\*\*",
                          header, re.M)
        if match and match[2].startswith(series + ".") and match[2] <= version:
            labels.setdefault(match[2], set()).add(match[1])

    # Tags are fixed-width. Continue from the most recent named build even
    # when a new Alpha major starts partway through the same PS5 sequence.
    if labels:
        tag = max(labels)
        if len(labels[tag]) != 1:
            raise ValueError(f"Conflicting Alpha release names for {tag}")
        name = labels[tag].pop()
        steps = int(serial) - int(tag.rsplit(".", 1)[1])
    else:
        major, middle = map(int, series.split("."))
        if not major or middle or not int(serial):
            return version
        name, steps = f"Alpha {major}", int(serial) - 1
    if not steps:
        return name
    if "." in name:
        name, suffix = name.rsplit(".", 1)
        steps += int(suffix)
    return f"{name}.{steps}"


def resolve_display_version(version, override=None, releases=ROOT / "docs/releases"):
    if override is not None:
        label = override.strip()
        if label:
            if len(label) > 40 or any(ord(ch) < 0x20 or ord(ch) == 0x7f or ch in '"\'\\' for ch in label):
                raise ValueError(f"Invalid display version override {override!r}")
            return label
    return display_version(version, releases)


def read(root, relative):
    path = root / relative
    if path.is_symlink() or path.resolve() != root.resolve() / relative or not path.is_file():
        raise ValueError(f"Missing or linked release file {relative}")
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Empty release file {relative}")
    if relative == "ui/gamedb.cc0":
        check(data)
    if relative == "sce_sys/param.json":
        check_title(data)
    return data


def stage(root):
    # Never derive the allowed files from the contents of dist or a user cache.
    check(SEED.read_bytes())
    if root.is_symlink():
        raise ValueError("Refusing to stage assets through a link")
    # Folder deployments include stale assets from earlier incremental builds.
    old_model = root / "framegen/network.fgw"
    if not old_model.parent.is_symlink() and not old_model.is_symlink() and old_model.is_file():
        archived = ROOT / "gpu/framegen/models/network.fgw"
        if old_model.stat().st_size == archived.stat().st_size and old_model.read_bytes() == archived.read_bytes():
            old_model.unlink()
    for name, source in SOURCES.items():
        file = root / name
        target = file.parent
        if target.is_symlink() or file.is_symlink():
            raise ValueError(f"Refusing linked release resource {name}")
        target.mkdir(exist_ok=True, parents=True)
        data = read(ROOT, source)
        if not file.is_file() or file.read_bytes() != data:
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(dir=target, delete=False) as temp:
                    temp_path = Path(temp.name)
                    temp.write(data)
                os.chmod(temp_path, 0o644)
                os.replace(temp_path, file)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)


def tester_identity(build, app):
    """Bind the configured revision to both the linked ELF and the staged image."""
    revisions = set(re.findall(rb'MARIACHII_GIT_REV=\\"([0-9a-f]{12,40}|source)\\"', read(build, "build.ninja")))
    if len(revisions) != 1:
        raise ValueError("Missing or ambiguous tester build revision")
    digests = []
    for folder, name, stamp in ((build, "bin/mariachii-ps5", ".mariachii_sha"),
                                (app, "eboot.bin", ".mariachii_eboot_sha")):
        data = read(folder, name)
        digest = hashlib.sha256(data).hexdigest()
        if read(app, stamp).strip() != digest.encode() or set(TESTER_REVISION.findall(data)) != revisions:
            raise ValueError(f"Tester identity mismatch for {name}")
        digests.append(digest)
    return revisions.pop().decode(), *digests


def check_variant(data, tester_sha256):
    if b"/home/" in data or b"/Users/" in data:
        raise ValueError("Build machine path in staged executable")
    if tester_sha256 is None:
        if b'"incident_clock":"monotonic"' in data or b"VerifyServerHandshake" in data:
            raise ValueError("Refusing a tester executable in the generic homebrew ZIP")
    elif not TESTER_REVISION.search(data) or hashlib.sha256(data).hexdigest() != tester_sha256:
        raise ValueError("Unexpected tester executable digest")


def verify(path, root, *, tester_sha256=None):
    members = archive_members()
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != [TITLE + "/" + key for key in members]:
            raise ValueError("Missing, duplicate or unapproved file in homebrew ZIP")
        for key in members:
            packed = z.read(TITLE + "/" + key)
            if key == "eboot.bin":
                check_variant(packed, tester_sha256)
            if key in SOURCES and read(ROOT, SOURCES[key]) != packed:
                raise ValueError(f"Stale or altered source asset {key}")
            if read(root, key) != packed:
                raise ValueError(f"Release content differs for {key}")


def package(root, output, *, tester_sha256=None):
    if root.is_symlink():
        raise ValueError("Linked staging directory")
    if tester_sha256 is not None and (output.name == ARCHIVE.name or root.parent.name != "tester"
                                      or output.parent != root.parent or output.parent.is_symlink()):
        raise ValueError("Expected a separate tester archive destination")
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        with zipfile.ZipFile(pending, "w", compresslevel=6) as z:
            for key in archive_members():
                data = read(root, key)
                if key == "eboot.bin":
                    check_variant(data, tester_sha256)
                info = zipfile.ZipInfo(TITLE + "/" + key)
                info.date_time = (1980, 1, 1, 0, 0, 0)
                info.create_system = 3
                info.external_attr = (0o100755 if key == "eboot.bin" else 0o100644) << 16
                if not key.endswith((".ogg", ".zst", ".png", ".cc0")):
                    info.compress_type = zipfile.ZIP_DEFLATED
                    z.writestr(info, data, compresslevel=6)
                else:
                    z.writestr(info, data)
        verify(pending, root, tester_sha256=tester_sha256)
        pending.chmod(0o644)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)


def archive_path():
    dist = Path(os.environ.get("MARIACHII_DIST_DIR") or ARCHIVE.parent)
    if not dist.is_absolute():
        raise ValueError("MARIACHII_DIST_DIR must be an absolute path")
    return dist / ARCHIVE.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="verify the existing archive without writing")
    modes.add_argument("--stage-tester", action="store_true", help="stage private tester assets without creating a ZIP")
    modes.add_argument("--title-id", action="store_true", help="print the validated install folder name")
    modes.add_argument("--display-version", action="store_true", help="print the performance overlay version")
    args = parser.parse_args()
    version = check_title(read(ROOT, SOURCES["sce_sys/param.json"]))
    if args.display_version:
        print(resolve_display_version(version, os.environ.get("MARIACHII_DISPLAY_VERSION")))
        return
    if args.title_id:
        print(TITLE)
        return
    archive = archive_path()
    root = archive.parent / TITLE
    if args.stage_tester:
        if root.parent.name != "tester" or root.parent.is_symlink() or not TESTER_REVISION.search(read(root, "eboot.bin")):
            raise ValueError("Expected an isolated tester build")
        stage(root)
        print("Staged tester assets")
        return
    if args.check:
        if not archive.is_file():
            raise ValueError(f"Missing homebrew archive {archive}; run ./tools/build.sh first")
        verify(archive, root)
    else:
        stage(root)
        package(root, archive)
    print(f"Verified {archive.name} ({len(archive_members())} files)  SHA256 {hashlib.sha256(archive.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        sys.exit(f"Homebrew package error: {error}")
