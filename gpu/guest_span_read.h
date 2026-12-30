// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace mariachii::gpu {

constexpr uint64_t kGuestSpanMinCpu = 0x100000ull;
constexpr uint64_t kGuestSpanMaxCpu = 0x4000000000ull;

// Reads `bytes` starting at guest GPU VA `gpu_va` into `dst` safely across
// non-contiguous or partially mapped 4 KiB / 64 KiB guest page boundaries.
// Returns true iff every byte was translated and copied from a valid span.
template <class TranslateSpanFn, class ObserveFn = std::nullptr_t>
inline bool ReadGuestBytesSpan(const uint8_t* fastmem_base,
                               uint64_t gpu_va,
                               void* dst,
                               size_t bytes,
                               const TranslateSpanFn& translate_span,
                               ObserveFn observe = nullptr) {
    if (bytes == 0u) return true;
    if (fastmem_base == nullptr || dst == nullptr || gpu_va < kGuestSpanMinCpu) return false;
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    while (done < bytes) {
        uint64_t contig = 0ull;
        const uint64_t cpu = translate_span(gpu_va + done, &contig);
        if (cpu < kGuestSpanMinCpu || cpu >= kGuestSpanMaxCpu || contig == 0ull) return false;
        const uint64_t max_avail = std::min<uint64_t>(contig, kGuestSpanMaxCpu - cpu);
        const size_t chunk = std::min<size_t>(bytes - done, static_cast<size_t>(max_avail));
        if constexpr (!std::is_same_v<ObserveFn, std::nullptr_t>) {
            observe(cpu, chunk);
        }
        std::memcpy(out + done, fastmem_base + cpu, chunk);
        done += chunk;
    }
    return true;
}

// Convenience wrapper when only a non-span translate_va(gva) callback is available:
// conservatively bounds each translated chunk to the remainder of its 4 KiB page.
template <class TranslateVaFn, class ObserveFn = std::nullptr_t>
inline bool ReadGuestBytesVa(const uint8_t* fastmem_base,
                             uint64_t gpu_va,
                             void* dst,
                             size_t bytes,
                             const TranslateVaFn& translate_va,
                             ObserveFn observe = nullptr) {
    return ReadGuestBytesSpan(
        fastmem_base, gpu_va, dst, bytes,
        [&](uint64_t gva, uint64_t* out_contig) -> uint64_t {
            if (out_contig) *out_contig = 0x1000ull - (gva & 0xFFFull);
            return translate_va(gva);
        },
        observe);
}

// Reads `bytes` using `translate_span` if `has_span` is true, otherwise
// `translate_va` with conservative 4 KiB page-boundary clamping.
template <class TranslateSpanFn, class TranslateVaFn, class ObserveFn = std::nullptr_t>
inline bool ReadGuestBytesFlex(const uint8_t* fastmem_base,
                               uint64_t gpu_va,
                               void* dst,
                               size_t bytes,
                               bool has_span,
                               const TranslateSpanFn& translate_span,
                               const TranslateVaFn& translate_va,
                               ObserveFn observe = nullptr) {
    if (has_span) {
        return ReadGuestBytesSpan(fastmem_base, gpu_va, dst, bytes, translate_span, observe);
    }
    return ReadGuestBytesVa(fastmem_base, gpu_va, dst, bytes, translate_va, observe);
}

// Copies `bytes` starting at `gpu_va` across guest page boundaries, zeroing any
// unmapped gap (advancing to the next 4 KiB page boundary). Returns true iff at
// least one byte was mapped and copied. Safe for oversized fallback IB reads.
template <class TranslateSpanFn, class ObserveFn = std::nullptr_t>
inline bool ReadGuestBytesSpanZeroGaps(const uint8_t* fastmem_base,
                                       uint64_t gpu_va,
                                       void* dst,
                                       size_t bytes,
                                       const TranslateSpanFn& translate_span,
                                       ObserveFn observe = nullptr) {
    if (bytes == 0u) return true;
    if (fastmem_base == nullptr || dst == nullptr || gpu_va < kGuestSpanMinCpu) {
        if (dst != nullptr && bytes > 0u) std::memset(dst, 0, bytes);
        return false;
    }
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    bool any_mapped = false;
    while (done < bytes) {
        uint64_t contig = 0ull;
        const uint64_t cur_va = gpu_va + done;
        const uint64_t cpu = translate_span(cur_va, &contig);
        if (cpu < kGuestSpanMinCpu || cpu >= kGuestSpanMaxCpu || contig == 0ull) {
            const size_t page_rem = static_cast<size_t>(0x1000ull - (cur_va & 0xFFFull));
            const size_t skip = std::min<size_t>(bytes - done, page_rem);
            std::memset(out + done, 0, skip);
            done += skip;
            continue;
        }
        const uint64_t max_avail = std::min<uint64_t>(contig, kGuestSpanMaxCpu - cpu);
        const size_t chunk = std::min<size_t>(bytes - done, static_cast<size_t>(max_avail));
        if constexpr (!std::is_same_v<ObserveFn, std::nullptr_t>) {
            observe(cpu, chunk);
        }
        std::memcpy(out + done, fastmem_base + cpu, chunk);
        any_mapped = true;
        done += chunk;
    }
    return any_mapped;
}

} // namespace mariachii::gpu
