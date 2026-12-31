#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-or-later
# Build the platform inputs in an extracted Mariachii source distribution.
# Based on PS5_Vulkan/tools/build-radv.sh, Copyright (C) 2026 Mihawk-99.
# Mariachii changes (2026-12-19) use the packaged sources, a private build
# directory and a bounded Ninja job count.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
src="$root/sources"
sdk_rev=88d6e41ec7ee7e76d871ff14cd78b5cc4c8e5989
mesa_rev=${MARIACHII_MESA_REV:-25771336e69cad54f8d8a6dacdfa198fd00cf9a9}
vulkan="$src/PS5_Vulkan"
mesa="$src/PS5_Mesa"
deps="$root/build/deps"
work="$root/build/source"
export CCACHE_DIR="${CCACHE_DIR:-$work/ccache}"
jobs=${JOBS:-4}
if [[ ! "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    echo "prepare-source.sh: JOBS must be a positive integer (got '$jobs')" >&2
    exit 2
fi
for tool in meson ninja sha256sum; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "prepare-source.sh: missing required host tool '$tool'" >&2
        exit 2
    fi
done

for dir in "$src" "$mesa" "$vulkan" "$src/PS5_PayloadSDK" "$src/hexkyz-zstd"; do
    if [[ ! -d "$dir" || -L "$dir" ]]; then
        echo "Use this script in a freshly extracted Mariachii-Source.tar.gz. Missing source directory $dir" >&2
        exit 2
    fi
done
mkdir -p "$work" "$deps"
sdk="$deps/native/ps5-payload-sdk"
export PS5_PAYLOAD_SDK="$sdk"

# The unmodified toolchain is an installation prerequisite. Accept
# cached, checksum-verified originals for builds without internet access.
bash "$src/PS5_PayloadSDK/platform/tools/setup-sdk.sh" "$sdk" "$sdk_rev" "$src"
mkdir -p "$root/build/artwork-http/downloads"
cp "$src"/{mbedtls-3.6.7.tar.bz2,curl-8.22.0.tar.bz2,curl-ca-bundle-50e4b600ae53.crt} "$root/build/artwork-http/downloads/"

mkdir -p "$vulkan/.deps/native/zlib" "$vulkan/build/host"
cp "$src/zlib-1.3.2.tar.gz" "$vulkan/.deps/native/zlib/"
bash "$vulkan/tools/rebuild-libc.sh"
cp "$vulkan/build/runtime-shim/ps5-native-tool" "$vulkan/build/host/"
"$root/tools/build-ports.sh"

# Meson verifies the two zlib inputs against the hashes in subprojects/zlib.wrap.
host="$work/host"
target="$work/ps5"
mkdir -p "$work/bin" "$mesa/src/gallium/"{auxiliary,frontends,drivers/llvmpipe}
common=(--wrap-mode=nodownload -Dgallium-drivers= -Dplatforms= -Dglx=disabled -Degl=disabled
    -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dbuild-tests=false
    -Dvalgrind=disabled -Dlibunwind=disabled -Dzstd=disabled -Dxmlconfig=disabled -Dtools=)
host_opts=()
if [[ -f "$host/build.ninja" ]]; then
    host_opts+=(--reconfigure)
fi
meson setup "${host_opts[@]}" "$host" "$mesa" "${common[@]}" -Dbuildtype=release -Dmesa-clc=enabled \
    -Dinstall-mesa-clc=true -Dvulkan-drivers= -Dllvm=enabled -Dshared-llvm=enabled
ninja -C "$host" -j "$jobs" src/compiler/clc/mesa_clc src/compiler/spirv/vtn_bindgen2
ln -sfn "$host/src/compiler/clc/mesa_clc" "$work/bin/mesa_clc"
ln -sfn "$host/src/compiler/spirv/vtn_bindgen2" "$work/bin/vtn_bindgen2"
export PATH="$work/bin:$PATH"
printf "[constants]\nsdk = '%s'\n" "$sdk" > "$work/sdk.ini"
target_opts=()
if [[ -f "$target/build.ninja" ]]; then
    target_opts+=(--reconfigure)
fi
meson setup "${target_opts[@]}" "$target" "$mesa" "${common[@]}" --cross-file "$work/sdk.ini" \
    --cross-file "$vulkan/tooling/radv/ps5-cross.ini" -Dvulkan-drivers=amd -Dradv-winsys=ps5 \
    -Dllvm=disabled -Damd-use-llvm=false -Dvideo-codecs= -Dbuildtype=debugoptimized -Db_ndebug=true \
    -Dzlib=enabled --force-fallback-for=zlib -Dexpat=disabled -Dshader-cache=enabled \
    -Dvulkan-layers= -Dmesa-clc=system -Dradv-build-id="$mesa_rev"
ninja -C "$target" -j "$jobs" src/amd/vulkan/libvulkan_radeon.a
driver="$deps/radv-release"
mkdir -p "$driver/include" "$driver/lib"
cp "$target/src/amd/vulkan/libvulkan_radeon.a" "$driver/lib/libvulkan_radeon.ps5.a"
cp -R "$mesa/include/"{vulkan,vk_video} "$driver/include/"
echo "Platform inputs built in the extracted source tree."
