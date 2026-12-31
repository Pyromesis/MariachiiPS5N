#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
# Container build entrypoint for the GitHub Actions PS5 release pair.
set -euo pipefail

: "${JOBS:=4}"
HOST_UID="${HOST_UID:-$(id -u)}"
HOST_GID="${HOST_GID:-$(id -g)}"

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

source_archive="dist/Mariachii-Source.tar.gz"
sdk_archive="dist/ps5-payload-sdk.zip"
[[ -f "$source_archive" && -f "$sdk_archive" ]] || {
    echo "Missing $source_archive or $sdk_archive" >&2
    exit 1
}

work_tmp=$(mktemp -d /tmp/mariachii-release.XXXXXX)
cleanup() {
    rm -rf "$work_tmp"
    if [[ "$(id -u)" == "0" ]]; then
        chown -R "${HOST_UID}:${HOST_GID}" "$root/dist" 2>/dev/null || true
    fi
}
trap cleanup EXIT

echo "==> Installing Arch Linux build toolchain"
pacman -Sy --noconfirm --needed archlinux-keyring
pacman -Syu --noconfirm --needed \
    base-devel clang lld llvm compiler-rt libclc spirv-llvm-translator \
    cmake meson ninja nasm pkgconf git curl wget unzip tar gzip bzip2 xz zstd rsync \
    python python-mako python-yaml python-packaging zlib flex bison libelf libxml2 \
    ca-certificates

echo "==> Building deterministic compiler-rt builtins with Arch LLVM 23.1.5"
mkdir -p "$work_tmp/builtins-src"
tar -xzf "$source_archive" -C "$work_tmp/builtins-src" \
    PS5_Mariachii/sources/llvm-project-23.1.5.src/compiler-rt/lib/builtins
builtins="$work_tmp/builtins-src/PS5_Mariachii/sources/llvm-project-23.1.5.src/compiler-rt/lib/builtins"
[[ -d "$builtins" ]] || { echo "Missing compiler-rt builtins sources" >&2; exit 1; }

llvm235="$work_tmp/llvm235"
mkdir -p "$llvm235"
ala="https://archive.archlinux.org/packages"
for pkg in \
    "c/clang/clang-23.1.5-1-x86_64.pkg.tar.zst" \
    "c/clang-libs/clang-libs-23.1.5-1-x86_64.pkg.tar.zst" \
    "l/llvm/llvm-23.1.5-1-x86_64.pkg.tar.zst" \
    "l/llvm-libs/llvm-libs-23.1.5-1-x86_64.pkg.tar.zst"; do
    name=${pkg##*/}
    curl -fsSL --retry 3 -o "$work_tmp/$name" "$ala/$pkg"
    tar --zstd -xf "$work_tmp/$name" -C "$llvm235"
done
clang235="$llvm235/usr/bin/clang"
llvm_ar235="$llvm235/usr/bin/llvm-ar"
[[ -x "$clang235" && -x "$llvm_ar235" ]] || {
    echo "The extracted LLVM 23.1.5 packages are incomplete" >&2
    exit 1
}

builtins_obj="$work_tmp/builtins-obj"
mkdir -p "$builtins_obj"
objects=()
for unit in emutls.c udivmodti4.c udivti3.c cpu_model/x86.c; do
    object="$builtins_obj/${unit##*/}.o"
    LD_LIBRARY_PATH="$llvm235/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$clang235" -O2 -fPIC -ffreestanding -fno-builtin -fvisibility=hidden \
        -resource-dir "$llvm235/usr/lib/clang/23" \
        -I"$builtins" -c "$builtins/$unit" -o "$object"
    objects+=("$object")
done
builtins_archive="$work_tmp/libclang_rt.builtins-x86_64.a"
LD_LIBRARY_PATH="$llvm235/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$llvm_ar235" rcsD "$builtins_archive" "${objects[@]}"
builtins_sha=$(sha256sum "$builtins_archive" | awk '{print $1}')
echo "Builtins SHA-256: $builtins_sha"
echo "==> DIAGNOSTIC builtins"
mkdir -p "$root/dist/diag/arch2315"
cp "$builtins_archive" "$root/dist/diag/arch2315/"
cp "$builtins_obj"/*.o "$root/dist/diag/arch2315/"
LD_LIBRARY_PATH="$llvm235/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$clang235" --version || true
LD_LIBRARY_PATH="$llvm235/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$llvm_ar235" --version || true
clang --version || true
readelf -p .comment "$builtins_obj/emutls.c.o" || true
readelf -p .comment "$builtins_obj/x86.c.o" || true
sha256sum "$builtins_obj"/*.o || true
ls -l "$builtins_obj" "$builtins_archive" || true
# Repack the four archive members from Arch compiler-rt 23.1.5 with llvm-ar 23.1.5.
curl -fsSL --retry 3 -o "$work_tmp/compiler-rt-23.1.5-1-x86_64.pkg.tar.zst" \
    "$ala/c/compiler-rt/compiler-rt-23.1.5-1-x86_64.pkg.tar.zst" || true
if [[ -f "$work_tmp/compiler-rt-23.1.5-1-x86_64.pkg.tar.zst" ]]; then
    mkdir -p "$work_tmp/crt235"
    tar --zstd -xf "$work_tmp/compiler-rt-23.1.5-1-x86_64.pkg.tar.zst" -C "$work_tmp/crt235" \
        usr/lib/clang/23/lib/x86_64-pc-linux-gnu/libclang_rt.builtins.a || true
    crt_lib="$work_tmp/crt235/usr/lib/clang/23/lib/x86_64-pc-linux-gnu/libclang_rt.builtins.a"
    if [[ -f "$crt_lib" ]]; then
        sha256sum "$crt_lib" || true
        cp "$crt_lib" "$work_tmp/full-builtins.a"
        mkdir -p "$work_tmp/crt-members"
        (cd "$work_tmp/crt-members" && ar x "$work_tmp/full-builtins.a" \
            emutls.c.o udivmodti4.c.o udivti3.c.o x86.c.o) || true
        ls -l "$work_tmp/crt-members" || true
        rm -f "$work_tmp/crt-repack.a"
        if [[ -f "$work_tmp/crt-members/emutls.c.o" && -f "$work_tmp/crt-members/x86.c.o" ]]; then
            LD_LIBRARY_PATH="$llvm235/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
                "$llvm_ar235" rcsD "$work_tmp/crt-repack.a" \
                "$work_tmp/crt-members/emutls.c.o" "$work_tmp/crt-members/udivmodti4.c.o" \
                "$work_tmp/crt-members/udivti3.c.o" "$work_tmp/crt-members/x86.c.o" || true
            sha256sum "$work_tmp/crt-repack.a" || true
        fi
    fi
fi
diag_archive="$work_tmp/diag.a"
diag_obj="$work_tmp/diag-obj"
mkdir -p "$diag_obj"
for mode in system_2317 no_ident no_async no_ssp; do
    d_objs=()
    for unit in emutls.c udivmodti4.c udivti3.c cpu_model/x86.c; do
        out="$diag_obj/${mode}_${unit##*/}.o"
        extra=()
        case "$mode" in
            system_2317) compiler=clang ;;
            no_ident) compiler="$clang235"; extra=(-fno-ident) ;;
            no_async) compiler="$clang235"; extra=(-fno-asynchronous-unwind-tables -fno-unwind-tables) ;;
            no_ssp) compiler="$clang235"; extra=(-fno-stack-protector) ;;
        esac
        LD_LIBRARY_PATH="$llvm235/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            "$compiler" -O2 -fPIC -ffreestanding -fno-builtin -fvisibility=hidden \
            "${extra[@]}" -I"$builtins" -c "$builtins/$unit" -o "$out" || true
        d_objs+=("$out")
    done
    rm -f "$diag_archive"
    LD_LIBRARY_PATH="$llvm235/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$llvm_ar235" rcsD "$diag_archive" "${d_objs[@]}" || true
    echo "DIAG $mode: $(sha256sum "$diag_archive" | awk '{print $1}')"
done
exit 1
[[ "$builtins_sha" == "6c59653355e9daef762cf379559c04d4487c9c7498d1135423a80c3f3f201a53" ]] || {
    echo "Builtins archive differs from the reference release input" >&2
    exit 1
}

clang_res=$(clang --print-resource-dir)
install -d "$clang_res/lib/linux"
install -m 0644 "$builtins_archive" "$clang_res/lib/linux/libclang_rt.builtins-x86_64.a"

echo "==> Building pinned shader tools"
tools_dir="$work_tmp/shader-tools"
mkdir -p "$tools_dir/glslang16" "$tools_dir/src"
fetch() {
    local name=$1 url=$2 digest=$3
    curl -fsSL --retry 3 -o "$tools_dir/$name" "$url"
    printf '%s  %s\n' "$digest" "$tools_dir/$name" | sha256sum --check --strict
}
fetch glslang-release.tar.gz \
    "https://github.com/KhronosGroup/glslang/releases/download/16.6.0/glslang-16.6.0-linux-x86_64-release.tar.gz" \
    "2c34071f56ecf39d16233294d3739cf43f981fd39080f2fd9dccb782101191ce"
fetch glslang-src.tar.gz \
    "https://github.com/KhronosGroup/glslang/archive/e1b562a8bed273a02f30b59b66a5d499793cede5.tar.gz" \
    "907174a24713c6202c146f164bf81783f1fbc79c8cb821a30f18f159eb980312"
fetch spirv-headers-src.tar.gz \
    "https://github.com/KhronosGroup/SPIRV-Headers/archive/04fd3caa1e8267e4d95c806cad901181728e1006.tar.gz" \
    "392f4801409aad9c4f1b77745f179952fd6264e4c8bd0fc1bc45dfa6807bf6d0"
fetch spirv-tools-src.tar.gz \
    "https://github.com/KhronosGroup/SPIRV-Tools/archive/ef96ed763b43b59b33b31b362f09a02b729fa1c9.tar.gz" \
    "82c62146083fd558735a3171cf97cfc47903ca7d368482e87f94bd44883c0f00"
fetch shaderc-src.tar.gz \
    "https://github.com/google/shaderc/archive/b64fd42c4a2a9d501c47aca5d3571f7673a5e9cc.tar.gz" \
    "b0f73c2f50df5f24e78fae6d04f1e95131c65ea3ea13fd8998a317a5d632a51f"

tar -xzf "$tools_dir/glslang-release.tar.gz" -C "$tools_dir/glslang16"
for archive in glslang-src.tar.gz spirv-headers-src.tar.gz spirv-tools-src.tar.gz shaderc-src.tar.gz; do
    tar -xzf "$tools_dir/$archive" -C "$tools_dir/src"
done
glslang_dir="$tools_dir/src/glslang-e1b562a8bed273a02f30b59b66a5d499793cede5"
spirv_headers_dir="$tools_dir/src/SPIRV-Headers-04fd3caa1e8267e4d95c806cad901181728e1006"
spirv_tools_dir="$tools_dir/src/SPIRV-Tools-ef96ed763b43b59b33b31b362f09a02b729fa1c9"
shaderc_dir="$tools_dir/src/shaderc-b64fd42c4a2a9d501c47aca5d3571f7673a5e9cc"
for dir in "$glslang_dir" "$spirv_headers_dir" "$spirv_tools_dir" "$shaderc_dir"; do
    [[ -d "$dir" ]] || { echo "Missing extracted source $dir" >&2; exit 1; }
done

cmake -G Ninja -S "$shaderc_dir" -B "$tools_dir/build-shaderc" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/usr/local \
    -DSHADERC_SKIP_INSTALL=ON \
    -DSHADERC_SKIP_TESTS=ON \
    -DSHADERC_SKIP_EXAMPLES=ON \
    -DSHADERC_SKIP_COPYRIGHT_CHECK=ON \
    -DSHADERC_ENABLE_WERROR_COMPILE=OFF \
    -DSHADERC_SPIRV_TOOLS_DIR="$spirv_tools_dir" \
    -DSHADERC_SPIRV_HEADERS_DIR="$spirv_headers_dir" \
    -DSHADERC_GLSLANG_DIR="$glslang_dir"
cmake --build "$tools_dir/build-shaderc" --target glslc_exe spirv-val -j "$JOBS"
install -m 0755 "$tools_dir/build-shaderc/glslc/glslc" /usr/local/bin/glslc
spirv_val=$(find "$tools_dir/build-shaderc" -type f -name spirv-val -perm -u+x -print -quit)
[[ -n "$spirv_val" ]] || { echo "spirv-val was not built" >&2; exit 1; }
install -m 0755 "$spirv_val" /usr/local/bin/spirv-val
export PATH="$tools_dir/glslang16/bin:/usr/local/bin:$PATH"
command -v glslangValidator
command -v glslc
command -v spirv-val

# Free temporary toolchain sources and package caches before the project build.
rm -rf "$llvm235" "$work_tmp/builtins-src" "$work_tmp/builtins-obj" \
    "$tools_dir/src" "$tools_dir/build-shaderc" "$tools_dir"/*.tar.gz
pacman -Scc --noconfirm >/dev/null

echo "==> Building verified release pair"
rm -rf dist/release
python3 -B tools/package_release.py "$source_archive" dist/release \
    --sdk-archive "$sdk_archive" -j "$JOBS"
(cd dist/release && sha256sum --check SHA256SUMS)
ls -lh dist/release
