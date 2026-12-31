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

echo "==> Preparing reference compiler-rt 23.1.5 builtins archive"
crt_pkg="$work_tmp/compiler-rt-23.1.5-2-x86_64_v3.pkg.tar.zst"
curl -fsSL --retry 3 -o "$crt_pkg" \
    "https://archive.cachyos.org/archive/cachyos-v3/compiler-rt-23.1.5-2-x86_64_v3.pkg.tar.zst"
printf '%s  %s\n' \
    "7c2dbe2ae4cb269ed1fc74017bcbe9025696ffd87e650a964ab9ea32a6664b61" "$crt_pkg" \
    | sha256sum --check --strict
mkdir -p "$work_tmp/crt"
tar --zstd -xf "$crt_pkg" -C "$work_tmp/crt" \
    usr/lib/clang/23/lib/x86_64-pc-linux-gnu/libclang_rt.builtins.a
builtins_archive="$work_tmp/crt/usr/lib/clang/23/lib/x86_64-pc-linux-gnu/libclang_rt.builtins.a"
[[ -f "$builtins_archive" ]] || { echo "Missing compiler-rt builtins archive" >&2; exit 1; }
printf '%s  %s\n' \
    "6c59653355e9daef762cf379559c04d4487c9c7498d1135423a80c3f3f201a53" "$builtins_archive" \
    | sha256sum --check --strict
clang_res=$(clang --print-resource-dir)
install -d "$clang_res/lib/linux" "$clang_res/lib/x86_64-pc-linux-gnu"
rm -f "$clang_res/lib/linux/libclang_rt.builtins-x86_64.a"
install -m 0644 "$builtins_archive" "$clang_res/lib/linux/libclang_rt.builtins-x86_64.a"
install -m 0644 "$builtins_archive" "$clang_res/lib/x86_64-pc-linux-gnu/libclang_rt.builtins.a"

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

# shaderc passes $<NOT:ON> to glslang's option(GLSLANG_ENABLE_INSTALL), which
# evaluates as true and emits an install export referencing unexported
# SPIRV-Tools targets. Disable glslang installation explicitly with skip-install.
sed -i 's|set(GLSLANG_ENABLE_INSTALL $<NOT:${SKIP_GLSLANG_INSTALL}>)|set(GLSLANG_ENABLE_INSTALL OFF)|' \
    "$shaderc_dir/third_party/CMakeLists.txt"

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
rm -rf "$work_tmp/crt" "$crt_pkg" \
    "$tools_dir/src" "$tools_dir/build-shaderc" "$tools_dir"/*.tar.gz
pacman -Scc --noconfirm >/dev/null

echo "==> Building verified release pair"
rm -rf dist/release
python3 -B tools/package_release.py "$source_archive" dist/release \
    --sdk-archive "$sdk_archive" -j "$JOBS"
(cd dist/release && sha256sum --check SHA256SUMS)
ls -lh dist/release
