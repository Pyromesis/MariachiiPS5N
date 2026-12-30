# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Export the original, editable inputs for the format-specific Zstandard library."""
from hashlib import file_digest, sha256
from pathlib import PurePosixPath
import tarfile

ZSTD = "02a8f10c6f4acfcfba2e31e034fbae9f07938f96"
ZSTD_ROOT = "sources/hexkyz-zstd"
ARCHIVES = {
    "hexkyz/zstd": (ZSTD, "2c8572f92870e5ccace85d6fbe045f42e124de20990745e5faf06de8a9a9be4f"),
}
ZSTD_OUTPUT = "6f8e89a93f760ab2e9e48f8bbac766e254aa748a343e495eaa896ac441772e1f"


def selected(repo, path):
    if repo == "hexkyz/zstd":
        return (path in ("LICENSE", "COPYING", "build/single_file_libs/combine.py",
                         "build/single_file_libs/zstd-in.c", "lib/zdict.h", "lib/zstd.h", "lib/zstd_errors.h",
                         "lib/legacy/zstd_legacy.h")
                or (path.startswith(("lib/common/", "lib/compress/", "lib/decompress/", "lib/dictBuilder/"))
                    and path.endswith((".c", ".h"))))
    raise ValueError(f"Unreviewed input {repo}")


def standalone_inputs(out, downloads):
    for repo, (rev, expected) in ARCHIVES.items():
        name = f"{repo.split('/')[1]}-{rev}"
        path = downloads / (name + ".tar.gz")
        root = ZSTD_ROOT
        with path.open("rb") as raw:
            if file_digest(raw, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected archive for {repo} at {rev}")
            raw.seek(0)
            with tarfile.open(fileobj=raw, mode="r:gz") as archive:
                if archive.pax_headers.get("comment") != rev:
                    raise ValueError(f"Missing original revision for {repo}")
                files = {}
                for entry in archive:
                    rel = entry.name.removeprefix(name + "/")
                    if rel == entry.name or not selected(repo, rel):
                        continue
                    if not entry.isreg() or rel in files:
                        raise ValueError(f"Unexpected {repo} entry {rel}")
                    files[rel] = archive.extractfile(entry).read()
        for rel in sorted(files, key=PurePosixPath):
            out.add(f"{root}/{rel}", files[rel])


def check_standalone_build(root):
    combined = root / "build/ps5-public/hexkyz-zstd/zstd.c"
    if sha256(combined.read_bytes()).hexdigest() != ZSTD_OUTPUT:
        raise ValueError("Review the format-specific Zstandard sources and generated translation unit")
    text = (root / f"{ZSTD_ROOT}/LICENSE").read_bytes().strip()
    if not text or text not in (root / "LICENSES/Zstandard.txt").read_bytes():
        raise ValueError("Missing upstream notice in Zstandard.txt")
