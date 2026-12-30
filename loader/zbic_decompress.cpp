// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "loader/zbic_decompress.h"

#include <assert.h>
#include <cstring>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#include <immintrin.h>
#include <mmintrin.h>
#endif

#if defined(__unix__) || defined(__FreeBSD__) || defined(__linux__)
#include <pthread.h>
#include <sys/times.h>
#include <unistd.h>
#endif

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-const-variable"
#endif

namespace {
// Embed hexkyz/zstd with ZSTD_ZBIC_SUPPORT=1 and strict internal linkage so
// none of its symbols collide with the standard libzstd archive.
#ifdef ZSTD_MULTITHREAD
#undef ZSTD_MULTITHREAD
#endif
#define ZSTD_ZBIC_SUPPORT 1
#define ZSTDLIB_VISIBLE static
#define ZSTDERRORLIB_VISIBLE static
#define ZDICTLIB_VISIBLE static
#define g_ZSTD_threading_useless_symbol mariachii_zbic_threading_useless_symbol
#define g_debuglevel mariachii_zbic_debuglevel
#include "zstd.c"
#undef g_debuglevel
#undef g_ZSTD_threading_useless_symbol
#undef ZDICTLIB_VISIBLE
#undef ZSTDERRORLIB_VISIBLE
#undef ZSTDLIB_VISIBLE
#undef ZSTD_ZBIC_SUPPORT
} // namespace

#pragma GCC diagnostic pop

namespace mariachii::loader {

bool IsZbicFrame(const uint8_t* src, size_t src_size) {
    if (!src || src_size < 4u) return false;
    const uint32_t magic = static_cast<uint32_t>(src[0]) |
                           (static_cast<uint32_t>(src[1]) << 8) |
                           (static_cast<uint32_t>(src[2]) << 16) |
                           (static_cast<uint32_t>(src[3]) << 24);
    return magic == kZbicMagic;
}

bool DecompressZbicBlock(const uint8_t* src, size_t src_size,
                         uint8_t* dst, size_t dst_size) {
    if (!IsZbicFrame(src, src_size) || !dst || dst_size == 0u) {
        return false;
    }
    const unsigned long long frame_size = ZSTD_getFrameContentSize(src, src_size);
    if (frame_size == ZSTD_CONTENTSIZE_ERROR) {
        return false;
    }
    if (frame_size != ZSTD_CONTENTSIZE_UNKNOWN &&
        frame_size != static_cast<unsigned long long>(dst_size)) {
        return false;
    }
    const size_t result = ZSTD_decompress(dst, dst_size, src, src_size);
    if (ZSTD_isError(result)) {
        return false;
    }
    return result == dst_size;
}

size_t ZbicCompressBound(size_t src_size) {
    return ZSTD_compressBound(src_size);
}

bool CompressZbicBlock(const uint8_t* src, size_t src_size,
                       uint8_t* dst, size_t dst_cap, size_t* out_size,
                       int level) {
    if (!src || !dst || !out_size || src_size == 0u || dst_cap == 0u) {
        return false;
    }
    const size_t result = ZSTD_compress(dst, dst_cap, src, src_size, level);
    if (ZSTD_isError(result)) {
        *out_size = 0;
        return false;
    }
    *out_size = result;
    return true;
}

} // namespace mariachii::loader
