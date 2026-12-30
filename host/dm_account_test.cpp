// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/memory_account.h"
#include "platform/ps5/log.h"
#include "platform/upload_reserve.h"
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#include <atomic>
#include <csignal>
#include <cstdio>
#include <string>
#include <thread>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {
std::atomic<int> g_sig_slot_ok{0};

void TestWatchdogSignalHandler(int) {
    using namespace mariachii::platform;
    StallSlot* sl = StallWatchdog::TryGetInitializedThreadSlot();
    if (!sl) {
        g_sig_slot_ok.store(-1, std::memory_order_relaxed);
        return;
    }
    const uint32_t before_depth = sl->depth.load(std::memory_order_relaxed);
    {
        ScopedSignalSafeStallNote inner(StallWaitKind::UnitLockSpin, 0x77ull);
        if (sl->kind.load(std::memory_order_acquire) != static_cast<uint32_t>(StallWaitKind::UnitLockSpin) ||
            sl->arg.load(std::memory_order_relaxed) != 0x77ull ||
            sl->depth.load(std::memory_order_relaxed) != before_depth + 1u) {
            g_sig_slot_ok.store(-2, std::memory_order_relaxed);
            return;
        }
    }
    if (sl->depth.load(std::memory_order_relaxed) != before_depth) {
        g_sig_slot_ok.store(-3, std::memory_order_relaxed);
        return;
    }
    g_sig_slot_ok.store(1, std::memory_order_relaxed);
}
} // namespace

int main() {
    using namespace mariachii::platform::MemoryAccount;
    constexpr size_t mib = 1ull << 20;
    constexpr size_t capacity = 256 * mib;
    constexpr size_t page = PS5_KERNEL_PAGE_SIZE;
    mariachii_host_set_dm_pool_bytes(capacity);
    uint64_t free_bytes = 0, largest_hint = 0;
    CHECK(QueryImageHeadroom(free_bytes, &largest_hint));
    CHECK(free_bytes == capacity && largest_hint == capacity);
    {
        GpuRequest one_byte(1);
        CHECK(one_byte.Leaves(capacity - page) && !one_byte.Leaves(capacity - page + 1));
        CHECK(QueryImageHeadroom(free_bytes, &largest_hint) && free_bytes == capacity - page);
        CHECK(largest_hint == free_bytes && !DirectUsage().live_bytes);
        CHECK(!GpuRequest(UINT64_MAX).Leaves(0));
    }
    // All four lanes see the same physical pool. Exactly two extra chunks fit.
    std::atomic<unsigned> ready{0}, admitted{0};
    std::thread workers[4];
    for (auto& worker : workers) {
        worker = std::thread([&] {
            GpuRequest req(16 * mib);
            if (req.Leaves(224 * mib)) admitted.fetch_add(1);
            ready.fetch_add(1);
            while (ready.load() != 4) std::this_thread::yield();
        });
    }
    for (auto& worker : workers) worker.join();
    CHECK(admitted == 2 && !DirectUsage().live_bytes);
    CHECK(QueryImageHeadroom(free_bytes) && free_bytes == capacity);
    using mariachii::platform::MemPool;
    SetPoolBytes(MemPool::GuestWarm, 2 * mib);
    SetPoolBytes(MemPool::JitReserved, 512 * mib);
    SetPoolBytes(MemPool::JitDirect, 4 * mib);
    SetPoolBytes(MemPool::JitFlex, 64 * mib);
    SetPoolBytes(MemPool::SparseReserved, 128 * mib);
    SetPoolBytes(MemPool::TexRetired, 32 * mib);
    CHECK(Snapshot().tracked_dm_bytes == 6 * mib);
    // Exercise cache hits, fresh reads on contention and same-frame invalidation
    // while another thread refreshes hardware usage. Also run under TSan.
    OnDmStatsRefreshed(capacity, 224 * mib, 64 * mib);
    CHECK(QueryDmBudget(1).usage_bytes == 32 * mib);
    std::thread refresh([&] {
        for (int i = 0; i < 4096; ++i) {
            OnDmStatsRefreshed(capacity, (224 - (i & 1)) * mib, 64 * mib);
            (void)QueryDmBudget(2);
        }
    });
    bool coherent = true;
    for (int i = 0; i < 4096; ++i) {
        const auto f = QueryDmBudget(1);
        coherent &= f.valid && f.usage_bytes + f.free_bytes == capacity &&
                    (f.usage_bytes == 32 * mib || f.usage_bytes == 33 * mib);
    }
    refresh.join();
    CHECK(coherent && QueryDmBudget(1).usage_bytes == 33 * mib);
    HostDmExtent small, big;
    CHECK(ReserveHostGpuDm(page + 1, small));
    CHECK(small.bytes == 2 * page && small.offset == 0);
    CHECK(ReserveHostGpuDm(2 * mib, big));
    CHECK(big.offset == 2 * mib && big.pieces.empty());
    CHECK(DirectUsage().live_bytes == small.bytes + big.bytes);
    CHECK(QueryImageHeadroom(free_bytes, &largest_hint));
    CHECK(free_bytes == capacity - small.bytes - big.bytes && largest_hint <= free_bytes);
    ps5_memory_stats ms{};
    CHECK(ps5_memory_query(&ms) && ms.free_bytes == capacity - small.bytes - big.bytes);
    CHECK(ms.free_ranges == 2 && ms.largest_bytes == capacity - 4 * mib);
    int64_t start = -1;
    size_t available = 0;
    CHECK(!sceKernelAvailableDirectMemorySize(0, 2 * mib, page, &start, &available));
    CHECK(start == 2 * static_cast<int64_t>(page) && available == 2 * mib - small.bytes);
    CHECK(!sceKernelAvailableDirectMemorySize(0, 2 * mib, 4 * page, &start, &available));
    CHECK(start == 4 * static_cast<int64_t>(page) && available == 2 * mib - 4 * page);
    ReleaseHostGpuDm(big);
    ReleaseHostGpuDm(small);
    CHECK(!ReserveHostGpuDm(SIZE_MAX, small));

    int64_t base = -1;
    CHECK(!sceKernelAllocateDirectMemory(0, capacity, capacity, 2 * mib, 0, &base) && base == 0);
    CHECK(DirectUsage().peak_bytes == capacity);
    CHECK(QueryImageHeadroom(free_bytes, &largest_hint) && !free_bytes && !largest_hint);
    // Three distinct holes in one allocation. Only two are whole 2 MiB pieces.
    for (int i = 0; i < 2; ++i) CHECK(!sceKernelReleaseDirectMemory(4 * i * mib, 2 * mib));
    CHECK(!sceKernelReleaseDirectMemory(8 * mib, mib));
    CHECK(!ReserveHostGpuDm(4 * mib + page, big));
    CHECK(!big.bytes && big.pieces.empty());
    CHECK(DirectUsage().live_bytes == capacity - 5 * mib);
    CHECK(QueryImageHeadroom(free_bytes) && free_bytes == 5 * mib);
    CHECK(ReserveHostGpuDm(2 * mib + page, big));
    CHECK(big.bytes == 4 * mib && big.pieces.size() == 2);
    CHECK(DirectUsage().live_bytes == capacity - mib);
    CHECK(QueryImageHeadroom(free_bytes) && free_bytes == mib);
    CHECK(ps5_memory_query(&ms) && ms.free_bytes == mib && ms.largest_bytes == mib);
    ReleaseHostGpuDm(big);
    CHECK(!sceKernelReleaseDirectMemory(0, capacity));
    const auto final = DirectUsage();
    CHECK(!final.live_bytes && !final.faults && final.peak_bytes == capacity);
    CHECK(ps5_memory_query(&ms) && ms.free_bytes == capacity && ms.free_ranges == 1);

    // (a) StallWatchdog signal-safe TryGetInitializedThreadSlot & thread-exit slot reclamation
    {
        using namespace mariachii::platform;
        StallWatchdog::TickCoarseClock(5000ull);
        // Unregistered thread returns nullptr and ScopedSignalSafeStallNote is a safe no-op.
        std::thread unreg([] {
            if (StallWatchdog::TryGetInitializedThreadSlot() == nullptr) {
                ScopedSignalSafeStallNote noop_note(StallWaitKind::DmFallbackWait, 1u);
                if (StallWatchdog::TryGetInitializedThreadSlot() == nullptr) {
                    g_sig_slot_ok.store(10, std::memory_order_release);
                }
            }
        });
        unreg.join();
        CHECK(g_sig_slot_ok.load(std::memory_order_acquire) == 10);

        // Registered thread receives SIGUSR1 and updates its slot signal-safely.
        std::thread sig_thr([&] {
            g_sig_slot_ok.store(0, std::memory_order_relaxed);
            StallWatchdog::SetCurrentThreadName("sig-worker");
            struct sigaction sa{};
            struct sigaction old_sa{};
            sa.sa_handler = &TestWatchdogSignalHandler;
            sigemptyset(&sa.sa_mask);
            sigaction(SIGUSR1, &sa, &old_sa);
            {
                ScopedStallNote outer(StallWaitKind::VkFenceWait, 0x11ull);
                std::raise(SIGUSR1);
                StallSlot* sl = StallWatchdog::TryGetInitializedThreadSlot();
                if (!sl || sl->kind.load() != static_cast<uint32_t>(StallWaitKind::VkFenceWait) ||
                    sl->arg.load() != 0x11ull || sl->depth.load() != 1u) {
                    g_sig_slot_ok.store(-4, std::memory_order_relaxed);
                }
            }
            sigaction(SIGUSR1, &old_sa, nullptr);
        });
        sig_thr.join();
        CHECK(g_sig_slot_ok.load(std::memory_order_acquire) == 1);

        // Create and join > kMaxStallSlots (128) sequential threads to verify pthread_key_t cleanup reuses slots.
        for (int i = 0; i < 160; ++i) {
            bool ok_thr = false;
            std::thread t([&] {
                StallWatchdog::SetCurrentThreadName("churn");
                StallSlot* sl = StallWatchdog::TryGetInitializedThreadSlot();
                ScopedSignalSafeStallNote note(StallWaitKind::HostIoWait, 0x55ull);
                ok_thr = (sl != nullptr && sl->kind.load() == static_cast<uint32_t>(StallWaitKind::HostIoWait));
            });
            t.join();
            CHECK(ok_thr);
        }
    }

    // (b) >64 allocation-site overflow must not set DirectUsage().faults or break ReadHeadroom()
    {
        OnDmStatsRefreshed(capacity, capacity, capacity);
        constexpr int kOverflowSites = 72;
        for (int i = 0; i < kOverflowSites; ++i) {
            HostDirectAlloc(static_cast<int64_t>(i) * static_cast<int64_t>(page),
                            page, static_cast<uintptr_t>(0x10000u + i * 0x10u));
        }
        CHECK(DirectUsage().faults == 0u);
        CHECK(DirectUsage().live_bytes == static_cast<uint64_t>(kOverflowSites) * page);
        CHECK(QueryImageHeadroom(free_bytes, &largest_hint));
        CHECK(free_bytes == capacity - static_cast<uint64_t>(kOverflowSites) * page);
        for (int i = 0; i < kOverflowSites; ++i) {
            HostDirectFree(static_cast<int64_t>(i) * static_cast<int64_t>(page), page);
        }
        CHECK(DirectUsage().live_bytes == 0u && DirectUsage().faults == 0u);
    }

    // (c) QueryDmBudget() bidirectional tracked-DM delta during hold window without inflating largest_free_bytes
    {
        for (uint32_t i = 0; i < static_cast<uint32_t>(MemPool::Count); ++i) {
            SetPoolBytes(static_cast<MemPool>(i), 0ull);
        }
        SetPoolBytes(MemPool::GuestWarm, 64 * mib);
        SetPoolBytes(MemPool::TexDedicated, 64 * mib);
        OnDmStatsRefreshed(capacity, 128 * mib, 32 * mib); // used=128M, free=128M, largest=32M
        const auto b0 = QueryDmBudget(100);
        CHECK(b0.valid && b0.usage_bytes == 128 * mib && b0.free_bytes == 128 * mib &&
              b0.largest_free_bytes == 32 * mib);

        // Negative delta inside frame-100 hold window: free 64 MiB, largest_free_bytes stays <= 32 MiB!
        SetPoolBytes(MemPool::TexDedicated, 0ull);
        const auto b1 = QueryDmBudget(100);
        CHECK(b1.usage_bytes == 64 * mib && b1.free_bytes == 192 * mib && b1.largest_free_bytes == 32 * mib);

        // Clamping at 0 when freed > base_used:
        SetPoolBytes(MemPool::GuestWarm, 64 * mib);
        OnDmStatsRefreshed(capacity, 224 * mib, 16 * mib); // base_used=32M, largest=16M
        CHECK(QueryDmBudget(101).usage_bytes == 32 * mib);
        SetPoolBytes(MemPool::GuestWarm, 0ull); // -64M delta -> clamps usage to 0
        const auto b2 = QueryDmBudget(101);
        CHECK(b2.usage_bytes == 0ull && b2.free_bytes == capacity && b2.largest_free_bytes == 16 * mib);

        // Clamping at pool_total_bytes when positive delta exceeds free_bytes:
        AddPoolBytes(MemPool::GuestWarm, static_cast<int64_t>(capacity + 32 * mib));
        const auto b3 = QueryDmBudget(101);
        CHECK(b3.usage_bytes == capacity && b3.free_bytes == 0ull && b3.largest_free_bytes == 0ull);
        SetPoolBytes(MemPool::GuestWarm, 0ull);
    }

    // (d) UploadReserve::Take occupied-run skipping
    {
        using Pool = mariachii::platform::UploadReserve;
        Pool pool;
        int64_t rbase = -1;
        CHECK(!sceKernelAllocateDirectMemory(0, capacity, Pool::kBytes, Pool::kAlign, 0, &rbase));
        CHECK(pool.Init(rbase));
        int64_t p0 = -1, run = -1, p_after = -1, p_at_0 = -1, p_after2 = -1;
        CHECK(pool.Retry(1, page, [&] { return pool.Take(1, 0, capacity, page, page, &p0); }));
        CHECK(p0 == rbase);
        CHECK(pool.Retry(1, 4 * mib, [&] { return pool.Take(1, 0, capacity, 4 * mib, page, &run); }));
        CHECK(run == rbase + static_cast<int64_t>(page));
        CHECK(pool.Return(p0, page) == Pool::Release::Returned);

        // Page 0 is free, pages 1..256 are occupied (len=256). Asking for 2 pages must skip pages 1..256!
        CHECK(pool.Retry(2, 2 * page, [&] {
            return pool.Take(2, 0, capacity, 2 * page, page, &p_after);
        }));
        CHECK(p_after == rbase + static_cast<int64_t>(257 * page));

        // Page 0 fits a 1-page request.
        CHECK(pool.Retry(3, page, [&] { return pool.Take(3, 0, capacity, page, page, &p_at_0); }));
        CHECK(p_at_0 == rbase);

        // Next 2-page request skips page 0 (len=1), pages 1..256 (len=256), and pages 257..258 (len=2).
        CHECK(pool.Retry(4, 2 * page, [&] {
            return pool.Take(4, 0, capacity, 2 * page, page, &p_after2);
        }));
        CHECK(p_after2 == rbase + static_cast<int64_t>(259 * page));

        CHECK(pool.Return(p_after2, 2 * page) == Pool::Release::Returned);
        CHECK(pool.Return(p_at_0, page) == Pool::Release::Returned);
        CHECK(pool.Return(p_after, 2 * page) == Pool::Release::Returned);
        CHECK(pool.Return(run, 4 * mib) == Pool::Release::Returned);
        size_t freed = 0;
        pool.Shutdown([&](int64_t ptr, size_t bytes) {
            if (sceKernelReleaseDirectMemory(ptr, bytes) == 0) freed += bytes;
        });
        CHECK(freed == Pool::kBytes);
    }

    // (e) CopyLogTail after_seq >= cur guard
    {
        using namespace mariachii::platform;
        Log("dm_account_test: log tail guard probe");
        const uint64_t seq = CurrentLogSeq();
        std::string tail = "sentinel";
        uint64_t out_seq = 0;
        CHECK(seq > 0);
        CHECK(CopyLogTail(seq, &tail, &out_seq) == 0 && tail.empty() && out_seq == seq);
        CHECK(CopyLogTail(UINT64_MAX, &tail, &out_seq) == 0 && tail.empty() && out_seq == seq);
    }

    return 0;
}
