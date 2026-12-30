#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
# Container build entrypoint for GitHub Actions public Nightly PS5 pre-releases.
set -euo pipefail

: "${DISPLAY_VERSION:?DISPLAY_VERSION must be set (e.g. Nightly-abc1234)}"
: "${JOBS:=4}"
HOST_UID="${HOST_UID:-$(id -u)}"
HOST_GID="${HOST_GID:-$(id -g)}"

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

fix_ownership() {
    if [[ "$(id -u)" == "0" ]]; then
        chown -R "${HOST_UID}:${HOST_GID}" "$root/ci-cache" "$root/dist" "$root/build" "$root/sources" 2>/dev/null || true
    fi
}
trap fix_ownership EXIT

cache="$root/ci-cache"
warm=0
if [[ -f "$cache/.ready" ]]; then
    warm=1
fi

echo "==> Installing Arch Linux build toolchain (warm_cache=$warm)"
pacman -Sy --noconfirm archlinux-keyring
if [[ "$warm" == "1" ]]; then
    pacman -Syu --noconfirm --needed \
        base-devel clang lld llvm compiler-rt cmake ninja pkgconf git python \
        glslang shaderc spirv-tools zlib curl tar gzip bzip2 xz
else
    pacman -Syu --noconfirm --needed \
        base-devel clang lld llvm compiler-rt libclc spirv-llvm-translator \
        cmake meson ninja nasm pkgconf git curl wget unzip tar gzip bzip2 xz rsync \
        python python-mako python-yaml python-packaging \
        glslang shaderc spirv-tools zlib flex bison libelf libxml2
fi

git config --global --add safe.directory "$root"

if [[ "$warm" == "1" ]]; then
    echo "==> Restoring cached PS5 platform dependencies"
    rm -rf "$root/build/deps" "$root/build/ports/install" "$root/build/media/install" \
           "$root/build/artwork-http/install" "$root/build/artwork-http/downloads"
    mkdir -p "$root/build/ports" "$root/build/media" "$root/build/artwork-http" "$root/sources"
    cp -a "$cache/deps" "$root/build/deps"
    cp -a "$cache/ports/install" "$root/build/ports/install"
    cp -a "$cache/media/install" "$root/build/media/install"
    cp -a "$cache/artwork-http/install" "$root/build/artwork-http/install"
    if [[ -d "$cache/artwork-http/downloads" ]]; then
        cp -a "$cache/artwork-http/downloads" "$root/build/artwork-http/downloads"
    fi
    cp -a "$cache/sources/." "$root/sources/"
    find "$root/build/deps/native/ps5-payload-sdk/bin" -maxdepth 1 -type f -exec chmod +x {} +
    chmod +x "$root/sources/PS5_Vulkan/build/host/ps5-native-tool"
else
    echo "==> Building PS5 platform dependencies from source kit (cold cache)"
    JOBS="$JOBS" ./tools/prepare-source.sh
    JOBS="$JOBS" ./tools/build-media.sh --prepare
    JOBS="$JOBS" ./tools/build-media.sh --build
    PS5_PAYLOAD_SDK="$root/build/deps/native/ps5-payload-sdk" JOBS="$JOBS" ./tools/build-artwork-http.sh

    echo "==> Populating CI dependency cache"
    rm -rf "$cache"
    mkdir -p "$cache/ports" "$cache/media" "$cache/artwork-http" "$cache/sources/PS5_Mesa"
    cp -a "$root/build/deps" "$cache/deps"
    cp -a "$root/build/ports/install" "$cache/ports/install"
    cp -a "$root/build/media/install" "$cache/media/install"
    cp -a "$root/build/artwork-http/install" "$cache/artwork-http/install"
    if [[ -d "$root/build/artwork-http/downloads" ]]; then
        cp -a "$root/build/artwork-http/downloads" "$cache/artwork-http/downloads"
    fi

    # Minimal sources tree required by CMakeLists.txt, build.sh, and link-title.sh on warm runs.
    cp "$root/sources/PS5_Mesa/meson.build" "$cache/sources/PS5_Mesa/meson.build"
    for d in zstd hexkyz-zstd opus spirv-headers stb; do
        cp -a "$root/sources/$d" "$cache/sources/$d"
    done
    mkdir -p "$cache/sources/PS5_Vulkan/build/host" \
             "$cache/sources/PS5_Vulkan/runtime" \
             "$cache/sources/PS5_Vulkan/.deps/native/zlib"
    cp -a "$root/sources/PS5_Vulkan/tooling" "$cache/sources/PS5_Vulkan/tooling"
    cp -a "$root/sources/PS5_Vulkan/tools" "$cache/sources/PS5_Vulkan/tools"
    cp -a "$root/sources/PS5_Vulkan/vendor" "$cache/sources/PS5_Vulkan/vendor"
    cp -a "$root/sources/PS5_Vulkan/build/host/ps5-native-tool" "$cache/sources/PS5_Vulkan/build/host/ps5-native-tool"
    cp -a "$root/sources/PS5_Vulkan/runtime/libc.prx" "$cache/sources/PS5_Vulkan/runtime/libc.prx"
    cp -a "$root/sources/PS5_Vulkan/runtime/libc.prx.sha256" "$cache/sources/PS5_Vulkan/runtime/libc.prx.sha256"
    if [[ -d "$root/sources/PS5_Vulkan/.deps/native/zlib/root" ]]; then
        cp -a "$root/sources/PS5_Vulkan/.deps/native/zlib/root" "$cache/sources/PS5_Vulkan/.deps/native/zlib/root"
    fi
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$cache/.ready"
fi

echo "==> Building public PS5 Mariachii ($DISPLAY_VERSION)"
MARIACHII_PUBLIC_BUILD=1 \
MARIACHII_TESTER_BUILD=0 \
MARIACHII_DISPLAY_VERSION="$DISPLAY_VERSION" \
MARIACHII_SHADER_CHECK_MODE=validate \
PS5_PGO=off \
JOBS="$JOBS" \
./tools/build.sh -j"$JOBS"

echo "==> Auditing public build (zero bug-reporting/dev leaks + embedded $DISPLAY_VERSION)"
python3 -B "$root/tools/package_homebrew.py" --check
python3 -B "$root/tools/ci_verify_public_nightly.py" \
    --root "$root" \
    --build-dir "$root/build/ps5-public" \
    --dist-dir "$root/dist" \
    --expect-display-version "$DISPLAY_VERSION"

echo "==> Staging Nightly release artifacts"
out_dir="$root/dist/nightly"
rm -rf "$out_dir"
mkdir -p "$out_dir"
cp "$root/dist/Mariachii-PS5.zip" "$out_dir/PPSA99021.zip"
(cd "$out_dir" && sha256sum PPSA99021.zip > SHA256SUMS && sha256sum --check SHA256SUMS)
ls -lh "$out_dir"
