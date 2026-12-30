// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

// GPU VA registration, compaction, remap invalidation, and lock-free translation contract.
//
// Locking & concurrency invariants (all owned by IpcHle in kernel/ipc_gpu_va.cpp):
// - `gpu_mtx_` serializes mutations to `gpu_regs_`, `gpu_maps_`, `gpu_map_gen_`, and TLB epoch bumps.
// - `remap_inval_mtx_` guards the pending remap-invalidation ring drained by the GPU thread.
//   Lock order: never acquire `ipc_mtx_` while holding `gpu_mtx_` or `remap_inval_mtx_`;
//   `gpu_mtx_` may notify `remap_inval_mtx_` as a leaf lock only.
// - `FindGpuMapLockFree`, `TranslateGpuVaLockFree`, `TranslateGpuVaSpan`,
//   `TranslateGpuVaSpanIpc`, `TranslateGpuVaFullSpanIpc`, and `TranslateGpuVaSpanTS`
//   perform zero locks and zero heap allocations on hot paths using atomic generation guards
//   and per-lane TLB caches (`gpu_tlb_`, `ipc_gpu_tlb_`, `worker_tlb_`).
// - `OnCpuMemoryUnmap` invalidates overlapping GPU VA entries and queues remap invalidations
//   so stale host pointers or cached shaders/textures cannot outlive an unmapped CPU VA range.

#include <cstdint>

namespace mariachii::kernel {

inline bool GpuVaRangesOverlap(uint64_t a_base, uint64_t a_size,
                               uint64_t b_base, uint64_t b_size) noexcept {
    if (a_size == 0ull || b_size == 0ull) return false;
    const uint64_t a_end = (UINT64_MAX - a_base < a_size) ? UINT64_MAX : (a_base + a_size);
    const uint64_t b_end = (UINT64_MAX - b_base < b_size) ? UINT64_MAX : (b_base + b_size);
    return a_base < b_end && b_base < a_end;
}

} // namespace mariachii::kernel
