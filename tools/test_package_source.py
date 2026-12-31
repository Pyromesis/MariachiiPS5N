# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Offline checks for the corresponding-source and link-map guards."""
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import package_homebrew
from package_release import (LIBRARIES, MEDIA, RUNTIME_LIBS, check_link_map, check_media, check_public_symbols,
                             check_recording_paths, check_runtime_link, check_staged_inputs)
from package_source import SourceTar, git_tree, project_file
from runtime_sources import BUILTINS, BUILTIN_FILES, RUNTIMES, check_runtime_sources, selected
from source_notices import (BASE_SDK_ONLY, FREEBSD, OMIT, SHADER,
                            TEXTURE_FILES, TEXTURE_HEADER, UAPI)
from standalone_inputs import (ARCHIVES, ZSTD_ROOT, check_standalone_build,
                               selected as standalone_file, standalone_inputs)
from release_inputs import MANIFEST, RECORD_HEADER, ReleaseInputs, read_manifest


class SourcePackageTest(unittest.TestCase):
    def setUp(self):
        self.tar = tarfile.open(fileobj=io.BytesIO(), mode="w")
        self.addCleanup(self.tar.close)
        self.out = SourceTar(self.tar)

    def test_git_tree_exports_revision(self):
        path = "shader/native/program.cpp"
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)

            def git(*args):
                return subprocess.check_output(["git", "-C", repo, *args]).strip()

            git("init", "-q")
            target = repo / path
            target.parent.mkdir(parents=True)
            target.write_bytes(b"committed\n")
            git("add", path)
            rev = git("write-tree")
            target.write_bytes(b"dirty\n")
            files = {name: data for name, data, _ in git_tree(repo, rev, [])}
            self.assertEqual(files, {path: b"committed\n"})

    def test_build_products(self):
        for name in ("private.MFRAME", "library.a", "sample.nro", "test.spv", "capture.rdc",
                     "private.profdata", "dump.ppm", "example.lxtrace"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.out.add(name, b"sample")
        with self.assertRaises(ValueError):
            self.out.add("dump.dat", b"\x03\x02#\x07binary")
        self.out.add("source.h", b"constexpr unsigned shader[] = {0x07230203u};")

    def test_paths(self):
        self.out.add("LICENSE", b"example")
        for name in ("LICENSE", "/root", "../bad", ".git/HEAD", "a\nb", "cache//file"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.out.add(name, b"sample")
        with self.assertRaises(ValueError):
            self.out.add("sources/library/alias.h", "../../other")
        self.out.add("sources/library/include/alias.h", "../missing.h")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.out.finish()

    def test_incomplete_archive(self):
        with self.assertRaisesRegex(ValueError, "LICENSE"):
            self.out.finish()

    def test_example_hosts(self):
        # Keep the input intact when this test is itself exported.
        data = b"192." b"168.1.10 /home/" b"user/Desktop/PS5_Homebrews/example"
        self.assertEqual(project_file("example.md", data), b"192.0.2.1 ~/projects/example")
        self.assertEqual(project_file("example.cpp", data), data)

    def test_attribution(self):
        root = Path(__file__).resolve().parents[1]
        for path in TEXTURE_FILES:
            shader = (root / path).read_bytes()
            self.out.add(path, shader)
            with self.assertRaisesRegex(ValueError, "credit"):
                self.out.notices.check(path, shader.removeprefix(TEXTURE_HEADER))
        self.out.notices.finish(self.out.paths)
        with self.assertRaisesRegex(ValueError, "credited file"):
            self.out.notices.finish(self.out.paths - {SHADER})

    def test_base_sdk_headers(self):
        for path in BASE_SDK_ONLY:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Excluded source"):
                self.out.add(path, b"duplicate SDK header")
        for name in ("machine/param.h", "pthread.h", "sys/_pthreadtypes.h", "sys/sched.h",
                     "x86/_align.h", "x86/_stdint.h", "x86/_types.h", "machine/floatingpoint.h"):
            self.out.add(FREEBSD + name, b"required header")
        for name, target in (("sched.h", "sys/sched.h"), ("floatingpoint.h", "machine/floatingpoint.h")):
            self.out.add(FREEBSD + name, target)

    def test_omitted_driver_files(self):
        for name in ("default", "mask", "offset", "shift", "other"):
            with self.assertRaisesRegex(ValueError, "Excluded source"):
                self.out.add(OMIT[0] + f"chip_{name}.h", b"header")
        for path in OMIT:
            with self.assertRaisesRegex(ValueError, "Excluded source"):
                self.out.add(path + "unneeded.h", b"header")
        for name in ("rknpu_ioctl.h", "d3dkmthk.h", "pvr_drm.h", "tegra_drm.h", "new/other.h"):
            with self.assertRaisesRegex(ValueError, "Excluded source"):
                self.out.add(UAPI + name, b"header")
        for name in ("drm.h", "drm_mode.h", "drm_fourcc.h"):
            self.out.add(UAPI + name, b"interface")

    def test_original_editable_inputs(self):
        for name in ("LICENSE", "COPYING", "lib/common/debug.c", "lib/decompress/zstd_decompress.c",
                     "lib/legacy/zstd_legacy.h", "build/single_file_libs/combine.py"):
            self.assertTrue(standalone_file("hexkyz/zstd", name))
        for name in ("build/single_file_libs/zstd.c", "lib/legacy/zstd_v01.c", "lib/common/stray.o"):
            self.assertFalse(standalone_file("hexkyz/zstd", name))
        with tempfile.TemporaryDirectory() as d:
            for repo, (rev, _) in ARCHIVES.items():
                name = f"{repo.split('/')[1]}-{rev}.tar.gz"
                (Path(d) / name).write_bytes(b"unverified source")
                with patch.dict(ARCHIVES, {repo: ARCHIVES[repo]}, clear=True):
                    with self.assertRaisesRegex(ValueError, "Unexpected archive"):
                        standalone_inputs(self.out, Path(d))

    def test_adapter_source_and_license(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            combined = root / "build/ps5-public/hexkyz-zstd/zstd.c"
            combined.parent.mkdir(parents=True)
            combined.write_bytes(b"unexpected code")
            with self.assertRaisesRegex(ValueError, "Zstandard"):
                check_standalone_build(root)
            (root / "LICENSES").mkdir()
            source = root / (ZSTD_ROOT + "/LICENSE")
            source.parent.mkdir(parents=True)
            source.write_text("Zstandard")
            (root / "LICENSES/Zstandard.txt").write_text("Original Zstandard\n")
            with patch("standalone_inputs.ZSTD_OUTPUT", sha256(combined.read_bytes()).hexdigest()):
                check_standalone_build(root)
                (root / "LICENSES/Zstandard.txt").write_bytes(b"incomplete")
                with self.assertRaisesRegex(ValueError, "Missing upstream"):
                    check_standalone_build(root)

    def test_release_inventory(self):
        files = {"sources/lib/math.c": b"math", "sources/lib/alias": "math.c",
                 "ui/assets/cover.png": b"image", "LICENSES/example.txt": b"notice", "ui/app.cpp": b"app"}

        def inventory(entries):
            review = ReleaseInputs()
            for name, data in entries.items():
                review.add(name, data)
            return review

        records = inventory(files).records()
        lines = [RECORD_HEADER] + [f"{g}\t{n}\t{h}" for g, (n, h) in records.items()]
        files[MANIFEST] = "\n".join(lines).encode()
        inventory(files).check()
        inventory({**files, "ui/app.cpp": b"edited local code"}).check()
        for name in ("sources/lib/math.c", "sources/lib/alias", "ui/assets/cover.png", "LICENSES/example.txt",
                     "sources/new/LICENSE", "ui/assets/new.ogg", "vendor/new.h", "engine/model.fgw"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Review sources"):
                inventory({**files, name: b"changed"}).check()
        del files["ui/assets/cover.png"]
        with self.assertRaisesRegex(ValueError, "missing"):
            inventory(files).check()
        for malformed in (b"", RECORD_HEADER.encode(), files[MANIFEST] + b"\n" + lines[-1].encode()):
            with self.assertRaises(ValueError):
                read_manifest(malformed)
        with self.assertRaisesRegex(ValueError, "Binary data"):
            inventory({"ui/app.cpp": b"\0"})

    def test_unreviewed_runtime(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            module = root / "sources/PS5_Vulkan/runtime/libc.prx.sha256"
            module.parent.mkdir(parents=True)
            module.write_text("0" * 64 + " *libc.prx")
            with patch("package_release.RUNTIME", ("unreviewed.bin",)):
                with self.assertRaisesRegex(ValueError, "runtime entries"):
                    check_staged_inputs(root)
            bad = root / "dist/PPSA99021/ui/ca-bundle.crt"
            bad.parent.mkdir(parents=True)
            bad.write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "ca-bundle"):
                check_staged_inputs(root)

    def test_link_map(self):
        example = "\n".join(f"  /tmp/lib{name}.a(file.o)" for name in LIBRARIES)
        check_link_map(example)
        for changed in [example + "\n  libunknown.a(file.o)", example.replace("libzstd.a", "zstd")]:
            with self.assertRaisesRegex(ValueError, "dependencies"):
                check_link_map(changed)

    def test_public_symbols(self):
        check_public_symbols(b"0000 T main\n0001 T unrelated::RunWorker()\n")
        with self.assertRaisesRegex(ValueError, "developer listener"):
            check_public_symbols(b"0001 T mariachii::gpu::DebugServer::Start()")
        with self.assertRaisesRegex(ValueError, "instrumentation"):
            check_public_symbols(b"0001 T __llvm_profile_write_file")
        for symbol in ("VerifyServerHandshake", "UploadPendingCrashes", "SaveCrashContextFromSignal",
                       "TesterClient::RunWorker", "TesterClient::RunPresenceLoop"):
            with self.subTest(symbol=symbol), self.assertRaisesRegex(ValueError, "tester"):
                check_public_symbols(f"0001 T mariachii::platform::tester::{symbol}(...)".encode())

    def test_embedded_build_paths(self):
        for prefix in (b"/home/", b"/Users/"):
            data = b"\x7fELF\0" + prefix + b"builder/deps/decoder.c\0"
            for digest in (None, sha256(data).hexdigest()):
                with self.subTest(prefix=prefix, digest=digest), self.assertRaisesRegex(ValueError, "Build machine path"):
                    package_homebrew.check_variant(data, digest)
        package_homebrew.check_variant(b"\x7fELF\0opus/decoder.c\0", None)

    def test_catalog_free_package(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"MARIACHII_OMIT_CATALOG": "1"}):
            root = Path(tmp)
            self.assertEqual(set(package_homebrew.MEMBERS) - set(package_homebrew.archive_members()),
                             {"ui/gamedb.cc0"})
            (root / "ui").mkdir()
            (root / "ui/gamedb.cc0").write_bytes(b"fixture")
            (root / "eboot.bin").write_bytes(b"application")
            output = root / "fixture.zip"
            with patch.object(package_homebrew, "MEMBERS", ("eboot.bin", "ui/gamedb.cc0")):
                package_homebrew.package(root, output)
                with zipfile.ZipFile(output) as archive:
                    self.assertEqual(archive.namelist(), [package_homebrew.TITLE + "/eboot.bin"])
                with zipfile.ZipFile(output, "a") as archive:
                    archive.writestr(package_homebrew.TITLE + "/ui/gamedb.cc0", b"fixture")
                with self.assertRaisesRegex(ValueError, "unapproved"):
                    package_homebrew.verify(output, root)

    def test_private_dist_path(self):
        with patch.dict(os.environ, {"MARIACHII_DIST_DIR": ""}):
            self.assertEqual(package_homebrew.archive_path(), package_homebrew.ARCHIVE)
            os.environ["MARIACHII_DIST_DIR"] = "relative"
            with self.assertRaisesRegex(ValueError, "absolute"):
                package_homebrew.archive_path()
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp).resolve() / "separate output"
                os.environ["MARIACHII_DIST_DIR"] = str(dest)
                self.assertEqual(package_homebrew.archive_path(), dest / package_homebrew.ARCHIVE.name)
                self.assertFalse(dest.exists())

    def test_tester_build_never_replaces_generic_package(self):
        # Exercise the real scripts without a compiler, SDK, server or live config.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            tools = root / "tools"
            scripts = tools / "tester_hub/scripts"
            scripts.mkdir(parents=True)
            for name in ("build.sh", "package_homebrew.py", "tester_hub/scripts/_common.sh",
                         "tester_hub/scripts/05_build_tester_eboot.sh"):
                shutil.copy2(package_homebrew.ROOT / "tools" / name, tools / name)
            wrapper = scripts / "05_build_tester_eboot.sh"
            # Independent reservation for the fixture, including when the parent suite holds the host lock.
            wrapper.write_text(wrapper.read_text().replace(">>/tmp/mariachii_heavy.lock", '>>"$REPO_ROOT/test.lock"'))

            def write(path, text="fixture", script=False):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(("#!/usr/bin/env bash\nset -eu\n" if script else "") + text)
                if script:
                    path.chmod(0o755)

            for source in package_homebrew.SOURCES.values():
                write(root / source)
            title = package_homebrew.TITLE
            write(root / "platform/ps5/sce_sys/param.json", json.dumps({
                "titleId": title, "contentId": f"IV0000-{title}_00-PS5MARIACHII0000",
                "applicationDrmType": "free", "contentVersion": "01.000.001",
            }))
            write(tools / "gamedb_seed.py", "from pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\n"
                  "SEED = ROOT / 'ui/assets/gamedb.cc0'\ndef check(data): assert data == b'fixture'\n")
            write(tools / "build_gpu_shaders.py", "assert __name__ == '__main__'")
            write(root / "build/media/install/lib/libavcodec.a")
            write(root / "sources/PS5_Mesa/meson.build")
            for name in ("include/minizip/unzip.h", "share/licenses/expat.txt", "share/licenses/png.txt"):
                write(root / "build/ports/install" / name)
            write(root / "radv/lib/libvulkan_radeon.ps5.a")
            write(root / "sdk/bin/prospero-clang++", "exit 99", True)
            write(root / "sdk/bin/llvm-nm", "cat \"$1\"", True)
            write(tools / "build-artwork-http.sh", """
dir=$PWD/build/artwork-http/install
if [[ ${1:-} == --tester ]]; then dir="$2/tester-http/install"; fi
mkdir -p "$dir/share/licenses/"{curl,mbedtls}
echo ca > "$dir/ca-bundle.crt"
echo curl > "$dir/share/licenses/curl/COPYING"
echo tls > "$dir/share/licenses/mbedtls/LICENSE"
""", True)
            write(tools / "cmake", r"""
build=$4
mkdir -p "$build/bin"
printf 'MARIACHII_TESTER_BUILD:BOOL=%s\nMARIACHII_PUBLIC_BUILD:BOOL=%s\nMARIACHII_TESTER_REQUIRED_HOST:STRING=\n' \
    "$MARIACHII_TESTER_BUILD" "$MARIACHII_PUBLIC_BUILD" > "$build/CMakeCache.txt"
echo '  DEFINES = -DMARIACHII_GIT_REV=\"abc123abc123\"' > "$build/build.ninja"
""", True)
            write(tools / "ninja", r"""
app="${MARIACHII_DIST_DIR:-$PWD/dist}/$TITLE"
mkdir -p "$app/sce_module"
echo module > "$app/sce_module/libc.prx"
data=public
if [[ $MARIACHII_TESTER_BUILD == 1 ]]; then
    data='{"git_rev":"abc123abc123","incident_clock":"monotonic"'
fi
echo "ELF $data" > "$2/bin/mariachii-ps5"
echo "SELF $data" > "$app/eboot.bin"
if [[ $MARIACHII_TESTER_BUILD == 1 ]]; then echo VerifyServerHandshake >> "$2/bin/mariachii-ps5"; fi
""", True)
            write(tools / "git", "echo 777777777777", True)
            env = dict(PATH=f"{tools}:{os.defpath}", HOME=str(root), TITLE=title, PS5_PGO="off",
                       PS5_PAYLOAD_SDK=str(root / "sdk"), MARIACHII_RADV_DIR=str(root / "radv"))

            def invoke(*args, tester=True):
                result = subprocess.run(args, env={**env, "MARIACHII_TESTER_BUILD": str(int(tester)),
                                                  "MARIACHII_PUBLIC_BUILD": str(int(not tester))},
                                        cwd=root, capture_output=True, text=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout

            opt_out = ["--no-zip"] if "--no-zip" in invoke(wrapper, "--help") else []
            for first in ("public", "tester"):
                with self.subTest(first=first):
                    dist = root / "dist" if first == "public" else root / "separate output"
                    if first == "tester":
                        env["MARIACHII_DIST_DIR"] = str(dist)
                    generic = dist / package_homebrew.ARCHIVE.name
                    if first == "public":
                        invoke(tools / "build.sh", tester=False)
                        original = sha256(generic.read_bytes()).digest()
                    invoke(wrapper, "--no-pin-host", *opt_out)
                    private = dist / "tester"
                    if first == "public":
                        self.assertEqual(sha256(generic.read_bytes()).digest(), original)
                    else:
                        self.assertFalse(generic.exists())
                    self.assertTrue((private / title / "eboot.bin").is_file())
                    self.assertFalse(list(private.glob("*.zip")))
                    self.assertEqual(generic.exists(), first == "public")
                    output = invoke(wrapper, "--zip", "--no-pin-host")
                    archives = list(private.glob("*.zip"))
                    self.assertEqual(len(archives), 1)
                    self.assertTrue(archives[0].name.endswith("-abc123abc123.zip"))
                    private_bytes = archives[0].read_bytes()
                    eboot = (private / title / "eboot.bin").read_bytes()
                    elf = (root / "build/ps5-tester/bin/mariachii-ps5").read_bytes()
                    self.assertIn(sha256(elf).hexdigest(), output)
                    self.assertIn(sha256(eboot).hexdigest(), output)
                    with zipfile.ZipFile(archives[0]) as archive:
                        self.assertEqual(archive.read(title + "/eboot.bin"), eboot)
                    if first == "public":
                        self.assertEqual(sha256(generic.read_bytes()).digest(), original)
                    else:
                        self.assertFalse(generic.exists())
                        invoke(tools / "build.sh", tester=False)
                        self.assertEqual(archives[0].read_bytes(), private_bytes)
                    self.assertEqual((dist / title / "eboot.bin").read_bytes(), b"SELF public\n")

    def test_public_archive_rejects_tester_image_and_preserves_previous_zip(self):
        marker = b'{"git_rev":"abc123abc123","incident_clock":"monotonic"'
        with tempfile.TemporaryDirectory() as d, patch.object(package_homebrew, "MEMBERS", ("eboot.bin",)):
            root = Path(d) / package_homebrew.TITLE
            root.mkdir()
            archive = root.parent / package_homebrew.ARCHIVE.name
            (root / "eboot.bin").write_bytes(b"public")
            package_homebrew.package(root, archive)
            old = archive.read_bytes()
            (root / "eboot.bin").write_bytes(marker)
            with self.assertRaisesRegex(ValueError, "tester"):
                package_homebrew.package(root, archive)
            self.assertEqual(archive.read_bytes(), old)
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr(package_homebrew.TITLE + "/eboot.bin", marker)
            with self.assertRaisesRegex(ValueError, "tester"):
                package_homebrew.verify(archive, root)

    def test_tester_staging_rejects_revision_and_digest_mismatches(self):
        with tempfile.TemporaryDirectory() as d:
            app, build = Path(d) / "tester" / package_homebrew.TITLE, Path(d) / "build"
            app.mkdir(parents=True)
            (build / "bin").mkdir(parents=True)
            marker = b'{"git_rev":"abc123abc123","incident_clock":"monotonic"'
            elf = b"ELF " + marker
            eboot = b"SELF " + marker
            files = {
                build / "build.ninja": rb'DEFINES = -DMARIACHII_GIT_REV=\"abc123abc123\"',
                build / "bin/mariachii-ps5": elf,
                app / "eboot.bin": eboot,
                app / ".mariachii_sha": sha256(elf).hexdigest().encode(),
                app / ".mariachii_eboot_sha": sha256(eboot).hexdigest().encode(),
            }
            for path, data in files.items():
                path.write_bytes(data)
            self.assertEqual(package_homebrew.tester_identity(build, app),
                             ("abc123abc123", sha256(elf).hexdigest(), sha256(eboot).hexdigest()))
            for path, data in files.items():
                with self.subTest(path=path.name):
                    path.write_bytes(data.replace(b"abc123abc123", b"111111111111") if path.suffix == ".ninja"
                                     else data + b"changed")
                    with self.assertRaises(ValueError):
                        package_homebrew.tester_identity(build, app)
                    path.write_bytes(data)

    def test_developer_recording_paths(self):
        check_recording_paths(b"/data/mariachii/launch.txt\0")
        for flag in ("capture.flag", "burst.flag", "pass_dump.flag", "record_inputs.flag", "recorded_script.txt",
                     "crop_f%llu_p%u.ppm", "shot_%04u_f%llu.ppm", "ui_preview.ppm", "ui_check_%s.ppm"):
            with self.assertRaisesRegex(ValueError, "Developer recording"):
                check_recording_paths(b"app\0/data/mariachii/" + flag.encode() + b"\0")

    def test_parked_model_is_not_distributed(self):
        model = "framegen/network.fgw"
        self.assertFalse(any(name.startswith("framegen/") for name in package_homebrew.MEMBERS))
        with tempfile.TemporaryDirectory() as directory, patch.dict(package_homebrew.SOURCES, clear=True):
            root = Path(directory)
            stale = root / model
            stale.parent.mkdir()
            original = package_homebrew.ROOT / "gpu/framegen/models/network.fgw"
            stale.write_bytes(original.read_bytes())
            package_homebrew.stage(root)
            self.assertFalse(stale.exists())
            stale.write_bytes(b"local file")
            package_homebrew.stage(root)
            self.assertEqual(stale.read_bytes(), b"local file")

    def test_runtime_subset(self):
        self.assertTrue(selected(RUNTIMES, "libcxx/vendor/llvm/default_assertion_handler.in"))
        self.assertTrue(selected(RUNTIMES, "libunwind/src/dwarf2.h"))
        self.assertTrue(selected(RUNTIMES, "libcxxabi/LICENSE.TXT"))
        self.assertFalse(selected(RUNTIMES, "llvm/test/lit.cfg.py"))
        for unit in (*BUILTIN_FILES, "cpu_model/cpu_model.h"):
            self.assertTrue(selected(BUILTINS, "compiler-rt/lib/builtins/" + unit))
        self.assertFalse(selected(BUILTINS, "compiler-rt/lib/builtins/other.c"))
        with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(ValueError, "LLVM"):
            check_runtime_sources(Path(d))

    def test_runtime_link(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(RUNTIME_LIBS):
            root = Path(d)
            lines = []
            for name in RUNTIME_LIBS:
                path = root / name
                path.write_bytes(name.encode())
                RUNTIME_LIBS[name] = sha256(path.read_bytes()).hexdigest()
                members = BUILTIN_FILES if name.startswith("libclang_rt") else ["file.cpp"]
                lines.extend(f"  {path}({Path(m).name}.o)" for m in members)
            text = "\n".join(lines)
            check_runtime_link(text)
            with self.assertRaisesRegex(ValueError, "mixed"):
                check_runtime_link(text + "\n /elsewhere/libc++.a(extra.o)")
            with self.assertRaisesRegex(ValueError, "compiler-rt"):
                check_runtime_link(text.replace("x86.c.o", "extra.c.o"))
            (root / "libc++.a").write_bytes(b"unreviewed replacement")
            with self.assertRaisesRegex(ValueError, "before release"):
                check_runtime_link(text)

    def test_release_media_origin(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config = root / "build/media/ffmpeg-build/config.h"
            config.parent.mkdir(parents=True)
            config.write_text("".join(f"#define CONFIG_{k} 0\n" for k in ("GPL", "VERSION3", "NONFREE")))
            prefix = root / "build/media/install"
            settings = [f"MARIACHII_FFMPEG_PREFIX:PATH={prefix}"]
            text = "\n".join(f"  {prefix}/lib/lib{k}.a(file.o)" for k in MEDIA)
            check_media(root, settings, text)
            with self.assertRaisesRegex(ValueError, "prefix"):
                check_media(root, [], text)
            with self.assertRaisesRegex(ValueError, "archives"):
                check_media(root, settings, text + "\n  /elsewhere/libavcodec.a(extra.o)")
            config.write_text(config.read_text().replace("NONFREE 0", "NONFREE 1"))
            with self.assertRaisesRegex(ValueError, "NONFREE"):
                check_media(root, settings, text)

    def test_public_nightly_verifier(self):
        from ci_verify_public_nightly import check_forbidden_strings, verify_public_nightly
        from package_homebrew import TITLE
        check_forbidden_strings(b"Nightly-ab74895 clean public payload", "eboot.bin")
        for forbidden in (b"VerifyServerHandshake", b"ReportIncident", b"tester.ini", b"DebugServer::Start("):
            with self.subTest(forbidden=forbidden), self.assertRaisesRegex(ValueError, "Forbidden"):
                check_forbidden_strings(b"Nightly-ab74895 " + forbidden, "eboot.bin")
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            build_dir = base / "build/ps5-public"
            (build_dir / "bin").mkdir(parents=True)
            (build_dir / "CMakeCache.txt").write_text(
                "MARIACHII_PUBLIC_BUILD:BOOL=1\nMARIACHII_TESTER_BUILD:BOOL=OFF\nMARIACHII_PGO_MODE:STRING=off\n",
                encoding="utf-8",
            )
            dist_dir = base / "dist"
            app = dist_dir / TITLE
            app.mkdir(parents=True)
            # Reject a build whose CMakeCache.txt enables MARIACHII_TESTER_BUILD.
            bad_cache = build_dir / "CMakeCache.txt"
            bad_cache.write_text(
                "MARIACHII_PUBLIC_BUILD:BOOL=1\nMARIACHII_TESTER_BUILD:BOOL=ON\nMARIACHII_PGO_MODE:STRING=off\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "MARIACHII_TESTER_BUILD"):
                verify_public_nightly(base, build_dir, dist_dir, "Nightly-ab74895")


if __name__ == "__main__":
    unittest.main()
