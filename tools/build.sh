#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail
for tool in cmake ninja python3 sha256sum; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "build.sh: missing required host tool '$tool'" >&2
        exit 2
    fi
done

pgo_mode=${PS5_PGO:-}
case "$pgo_mode" in
    ""|off|gen|use) ;;
    *)
        echo "build.sh: invalid PS5_PGO='$pgo_mode' (expected off, gen, or use)" >&2
        exit 2
        ;;
esac

jobs=${JOBS:-4}
if [[ ! "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    echo "build.sh: JOBS must be a positive integer (got '$jobs')" >&2
    exit 2
fi
if (( jobs > 4 )); then
    jobs=4
fi
export JOBS="$jobs"

has_jobs_arg=0
for arg in "$@"; do
    case "$arg" in
        -j|-j*|--jobs|--jobs=*) has_jobs_arg=1; break ;;
    esac
done
ninja_jobs=()
if [[ "$has_jobs_arg" == 0 ]]; then
    ninja_jobs=(-j"$jobs")
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
for output in "${MARIACHII_BUILD_DIR:-}" "${MARIACHII_DIST_DIR:-}"; do
    if [[ -n "$output" && "$output" != /* ]]; then
        echo "build.sh: MARIACHII_BUILD_DIR and MARIACHII_DIST_DIR must be absolute paths" >&2
        exit 2
    fi
done
title_id=$(python3 -B "$root/tools/package_homebrew.py" --title-id)

libs="$root/.."
public_build=${MARIACHII_PUBLIC_BUILD:-0}
if [[ -f "$root/sources/PS5_Mesa/meson.build" ]]; then
    libs="$root/sources"
    public_build=${MARIACHII_PUBLIC_BUILD:-1}
fi
if [[ "$public_build" != 0 && "$public_build" != 1 ]]; then
    echo "MARIACHII_PUBLIC_BUILD must be 0 or 1." >&2
    exit 2
fi
tester_build=${MARIACHII_TESTER_BUILD:-0}
if [[ "$tester_build" != 0 && "$tester_build" != 1 ]]; then
    echo "MARIACHII_TESTER_BUILD must be 0 or 1." >&2
    exit 2
fi
if [[ "$public_build" == 1 ]]; then
    tester_build=0
fi
if [[ "$tester_build" == 1 ]]; then
    # The linker stages eboot.bin itself. Isolate it before Ninja can run.
    export MARIACHII_DIST_DIR="${MARIACHII_DIST_DIR:-$root/dist}/tester"
    if [[ -L "$MARIACHII_DIST_DIR" || -L "$MARIACHII_DIST_DIR/$title_id" ]]; then
        echo "build.sh: linked tester staging directory" >&2
        exit 2
    fi
fi
app="${MARIACHII_DIST_DIR:-$root/dist}/$title_id"
tester_required_host=${MARIACHII_TESTER_REQUIRED_HOST:-}
if [[ "$public_build" == 1 || "$tester_build" != 1 ]]; then
    tester_required_host=""
fi
if [[ $libs == "$root/sources" ]]; then
    export PS5_PAYLOAD_SDK="${PS5_PAYLOAD_SDK:-$root/build/deps/native/ps5-payload-sdk}"
    RADV_DIR="${MARIACHII_RADV_DIR:-$root/build/deps/radv-release}"
else
    export PS5_PAYLOAD_SDK="${PS5_PAYLOAD_SDK:-$libs/PS5_Mariachii_deps/native/ps5-payload-sdk}"
    RADV_DIR="${MARIACHII_RADV_DIR:-$libs/PS5_Mariachii_deps/radv-release}"
fi
PGO_RT_DIR="$libs/PS5_Mariachii_deps/ps5-profile-rt"
PGO_PROFILE="${MARIACHII_PGO_PROFILE:-$libs/PS5_Mariachii_deps/ps5-pgo/mariachii.profdata}"

if [[ ! -x "$PS5_PAYLOAD_SDK/bin/prospero-clang++" ]]; then
    echo "build.sh: PS5_PAYLOAD_SDK not found at $PS5_PAYLOAD_SDK" >&2
    exit 1
fi
if [[ ! -f "$RADV_DIR/lib/libvulkan_radeon.ps5.a" ]]; then
    echo "build.sh: RADV archive not found at $RADV_DIR/lib/libvulkan_radeon.ps5.a" >&2
    exit 1
fi

BUILD_DIR="${MARIACHII_BUILD_DIR:-$root/build/ps5}"
PGO_CMAKE_ARGS=(-DMARIACHII_PGO_MODE=off -DMARIACHII_RADV_ARCHIVE="$RADV_DIR/lib/libvulkan_radeon.ps5.a")
media_prefix=${MARIACHII_FFMPEG_PREFIX:-$libs/PS5_Mariachii_deps/ps5-prefix}
if [[ -z "${MARIACHII_FFMPEG_PREFIX:-}" && -f "$root/build/media/install/lib/libavcodec.a" ]]; then
    media_prefix="$root/build/media/install"
fi
pgo_profile_sha=""

check_pgo_profile_changed() {
    pgo_profile_sha=$(sha256sum "$PGO_PROFILE" | awk '{print $1}')
    local prev_sha=""
    prev_sha=$(cat "$BUILD_DIR/.pgo_profile_sha256" 2>/dev/null || true)
    if [[ -f "$BUILD_DIR/bin/mariachii-ps5" ]] && { [[ "$PGO_PROFILE" -nt "$BUILD_DIR/bin/mariachii-ps5" || "$prev_sha" != "$pgo_profile_sha" ]]; }; then
        echo "build.sh: profile updated — rebuilding $BUILD_DIR with fresh PGO data"
        ninja -C "$BUILD_DIR" -t clean >/dev/null 2>&1 || true
    fi
}

if [[ "$public_build" == 1 ]]; then
    media_prefix=${MARIACHII_FFMPEG_PREFIX:-$root/build/media/install}
    if [[ ! -f "$media_prefix/lib/libavcodec.a" ]]; then
        echo "Prepare the editable media libraries with tools/build-media.sh --prepare and --build." >&2
        exit 2
    fi
    shader_check_mode=${MARIACHII_SHADER_CHECK_MODE:-check}
    case "$shader_check_mode" in
        check) python3 -B "$root/tools/build_gpu_shaders.py" --check ;;
        validate) python3 -B "$root/tools/build_gpu_shaders.py" --validate-only ;;
        *)
            echo "build.sh: invalid MARIACHII_SHADER_CHECK_MODE='$shader_check_mode' (expected check or validate)" >&2
            exit 2
            ;;
    esac
    if [[ "$pgo_mode" == "gen" ]]; then
        echo "build.sh: MARIACHII_PUBLIC_BUILD=1 cannot be combined with PS5_PGO=gen" >&2
        exit 2
    elif [[ "$pgo_mode" == "use" ]]; then
        if [[ ! -f "$PGO_PROFILE" ]]; then
            echo "build.sh: PS5_PGO=use requested, but profile not found at $PGO_PROFILE" >&2
            exit 2
        fi
        BUILD_DIR="${MARIACHII_BUILD_DIR:-$root/build/ps5-public-pgo-use}"
        PGO_CMAKE_ARGS=(
            -DMARIACHII_PGO_MODE=use
            -DMARIACHII_PGO_PROFILE="$PGO_PROFILE"
            -DMARIACHII_RADV_ARCHIVE="$RADV_DIR/lib/libvulkan_radeon.ps5.a"
        )
        check_pgo_profile_changed
    else
        BUILD_DIR="${MARIACHII_BUILD_DIR:-$root/build/ps5-public}"
    fi
elif [[ "$pgo_mode" == "gen" ]]; then
    BUILD_DIR="${MARIACHII_BUILD_DIR:-$root/build/ps5-pgo-gen}"
    export PS5_PGO_RUNTIME="$PGO_RT_DIR/libclang_rt.profile_nosubmission.a"
    if [[ ! -f "$PS5_PGO_RUNTIME" ]]; then
        echo "build.sh: missing profile runtime $PS5_PGO_RUNTIME" >&2
        exit 2
    fi
    if [[ -f "$root/.deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a" ]]; then
        PGO_CMAKE_ARGS=(-DMARIACHII_PGO_MODE=gen -DMARIACHII_RADV_ARCHIVE="$root/.deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a")
    else
        PGO_CMAKE_ARGS=(-DMARIACHII_PGO_MODE=gen -DMARIACHII_RADV_ARCHIVE="$RADV_DIR/lib/libvulkan_radeon.ps5.a")
    fi
elif [[ "$tester_build" == 1 && ( -z "$pgo_mode" || "$pgo_mode" == "off" ) ]]; then
    BUILD_DIR="${MARIACHII_BUILD_DIR:-$root/build/ps5-tester}"
elif [[ "$pgo_mode" == "use" ]] || [[ -z "$pgo_mode" && -f "$PGO_PROFILE" ]]; then
    if [[ ! -f "$PGO_PROFILE" ]]; then
        echo "build.sh: PS5_PGO=use requested, but profile not found at $PGO_PROFILE" >&2
        exit 2
    fi
    BUILD_DIR="${MARIACHII_BUILD_DIR:-$root/build/ps5-pgo-use}"
    PGO_CMAKE_ARGS=(-DMARIACHII_PGO_MODE=use -DMARIACHII_PGO_PROFILE="$PGO_PROFILE")
    if [[ -f "$root/.deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a" ]]; then
        PGO_CMAKE_ARGS+=(-DMARIACHII_RADV_ARCHIVE="$root/.deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a")
    elif [[ -f "$libs/PS5_Mariachii_deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a" ]]; then
        PGO_CMAKE_ARGS+=(-DMARIACHII_RADV_ARCHIVE="$libs/PS5_Mariachii_deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a")
    else
        PGO_CMAKE_ARGS+=(-DMARIACHII_RADV_ARCHIVE="$RADV_DIR/lib/libvulkan_radeon.ps5.a")
    fi
    check_pgo_profile_changed
fi

if [[ -n "${MARIACHII_RADV_ARCHIVE:-}" ]]; then
    if [[ "$public_build" == 1 ]]; then
        echo "build.sh: public builds must use the RADV archive built with the corresponding source." >&2
        exit 2
    fi
    if [[ ! -f "$MARIACHII_RADV_ARCHIVE" ]]; then
        echo "build.sh: RADV archive not found at $MARIACHII_RADV_ARCHIVE" >&2
        exit 2
    fi
    PGO_CMAKE_ARGS+=("-DMARIACHII_RADV_ARCHIVE=$MARIACHII_RADV_ARCHIVE")
fi

ports="$libs/PS5_Mariachii_deps/pacbrew/opt/ps5-payload-sdk/target/user/homebrew"
if [[ $libs == "$root/sources" ]]; then
    ports="$root/build/ports/install"
    PGO_CMAKE_ARGS+=(-DPS5_PAYLOAD_SDK="$PS5_PAYLOAD_SDK" -DPS5_VULKAN_DIR="$libs/PS5_Vulkan"
        -DMARIACHII_PORTS_PREFIX="$ports")
fi

curl_dir="$root/build/artwork-http/install"
if [[ "$tester_build" == 1 ]]; then
    # Never replace the public build's HTTP archive with the tester variant.
    curl_dir="$BUILD_DIR/tester-http/install"
    "$root/tools/build-artwork-http.sh" --tester "$BUILD_DIR"
else
    "$root/tools/build-artwork-http.sh"
fi
ca_bundle="${MARIACHII_CA_BUNDLE:-$curl_dir/ca-bundle.crt}"
if [[ ! -s "$ca_bundle" ]]; then
    echo "build.sh: missing CA bundle at $ca_bundle" >&2
    exit 1
fi

cmake -S "$root" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$root/platform/ps5/cmake/ps5-toolchain.cmake" \
    -DMARIACHII_CURL_DIR="$curl_dir" \
    -DMARIACHII_RADV_DIR="$RADV_DIR" \
    -DMARIACHII_PUBLIC_BUILD="$public_build" \
    -DMARIACHII_TESTER_BUILD="$tester_build" \
    -DMARIACHII_TESTER_REQUIRED_HOST="$tester_required_host" \
    -DMARIACHII_FFMPEG_PREFIX="$media_prefix" \
    -DMARIACHII_RUNTIME_PREFIX="${MARIACHII_RUNTIME_PREFIX:-}" \
    -DMARIACHII_DISPLAY_VERSION="${MARIACHII_DISPLAY_VERSION:-}" \
    -DCMAKE_BUILD_TYPE=Release \
    "${PGO_CMAKE_ARGS[@]}"

if [[ -n "$pgo_profile_sha" ]]; then
    printf '%s\n' "$pgo_profile_sha" > "$BUILD_DIR/.pgo_profile_sha256"
fi


before_bin=$(sha256sum "$app/eboot.bin" 2>/dev/null | awk '{print $1}' || true)
ninja -C "$BUILD_DIR" "${ninja_jobs[@]}" "$@"
after_bin=$(sha256sum "$app/eboot.bin" 2>/dev/null | awk '{print $1}' || true)
if [[ "$before_bin" == "$after_bin" && -f "$BUILD_DIR/bin/mariachii-ps5" ]]; then
    want_sha=$(sha256sum "$BUILD_DIR/bin/mariachii-ps5" | awk '{print $1}')
    cur_sha=$(cat "$app/.mariachii_sha" 2>/dev/null || true)
    if [[ ! -f "$app/eboot.bin" || "$want_sha" != "$cur_sha" ||
          ( "$tester_build" == 1 && "$after_bin" != "$(cat "$app/.mariachii_eboot_sha" 2>/dev/null || true)" ) ]]; then
        rm -f "$BUILD_DIR/bin/mariachii-ps5"
        ninja -C "$BUILD_DIR" "${ninja_jobs[@]}" "$@"
    fi
fi
if [[ -f "$BUILD_DIR/bin/mariachii-ps5" ]]; then
    sha256sum "$BUILD_DIR/bin/mariachii-ps5" | awk '{print $1}' > "$app/.mariachii_sha"
    if [[ "$tester_build" == 1 ]]; then
        sha256sum "$app/eboot.bin" | awk '{print $1}' > "$app/.mariachii_eboot_sha"
    fi
fi

# Keep menu assets outside the executable. They are loaded only by the launcher.
app_ui="$app/ui"
mkdir -p "$app_ui"
# The packager adds only reviewed resources and the immutable CC0 snapshot.
cmp -s "$ca_bundle" "$app_ui/ca-bundle.crt" || cp "$ca_bundle" "$app_ui/ca-bundle.crt"
pack_inc="$ports/include"
{
    cat "$curl_dir/share/licenses/curl/COPYING" "$curl_dir/share/licenses/mbedtls/LICENSE"
    if [[ $libs == "$root/sources" ]]; then
        cat "$ports/share/licenses/"{expat,png}.txt
    else
        sed -n '1,/^\*\//p' "$pack_inc/expat.h"
    fi
    sed -n '1,/^\*\//p' "$pack_inc/minizip/unzip.h"
} > "$BUILD_DIR/artwork-notices.txt"
cmp -s "$BUILD_DIR/artwork-notices.txt" "$app_ui/LICENSE-artwork-tools.txt" ||
    cp "$BUILD_DIR/artwork-notices.txt" "$app_ui/LICENSE-artwork-tools.txt"
if [[ "$tester_build" == 1 ]]; then
    # Only the tester wrapper may request a private ZIP, after its symbol checks.
    python3 -B "$root/tools/package_homebrew.py" --stage-tester
else
    python3 -B "$root/tools/package_homebrew.py"
fi
