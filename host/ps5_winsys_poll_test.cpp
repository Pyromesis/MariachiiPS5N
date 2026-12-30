// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
//
// Deterministic regression test for PS5_Mesa winsys 32->64-bit progress-counter widening.
// Progress-counter read-order test pattern adapted from arm64_drake-to-x86_oberon-framework
// (Apache-2.0, examples/progress_counter/progress_counter.cpp).

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <thread>

namespace {

struct SimQueue {
    std::atomic<uint64_t> submitted_seq{0};
    std::atomic<uint32_t> marker{0};
    std::atomic<uint64_t> completed_seq{0};

    // Mirrors radv_ps5_queue_poll() in PS5_Mesa/src/amd/vulkan/winsys/ps5/radv_ps5_winsys.c.
    template <class Pause>
    uint64_t PollFixed(Pause pause) {
        const uint32_t m = marker.load(std::memory_order_acquire);
        pause();
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t submitted = submitted_seq.load(std::memory_order_acquire);
        const uint32_t delta = static_cast<uint32_t>(static_cast<uint32_t>(submitted) - m);
        if (delta > 0x80000000u || static_cast<uint64_t>(delta) > submitted) {
            return completed_seq.load(std::memory_order_acquire);
        }
        const uint64_t completed = submitted - static_cast<uint64_t>(delta);
        uint64_t known = completed_seq.load(std::memory_order_acquire);
        while (completed > known) {
            if (completed_seq.compare_exchange_weak(known, completed,
                                                    std::memory_order_acq_rel,
                                                    std::memory_order_acquire)) {
                known = completed;
                break;
            }
        }
        return known;
    }
};

bool TestRollover32To64() {
    SimQueue q;
    const auto nop = [] {};
    q.submitted_seq.store(0x00000000FFFFFFF8ull, std::memory_order_release);
    q.marker.store(0xFFFFFFF0u, std::memory_order_release);
    q.completed_seq.store(0x00000000FFFFFFF0ull, std::memory_order_release);
    if (q.PollFixed(nop) != 0x00000000FFFFFFF0ull) return false;

    // Cross the 2^32 boundary with GPU lagging behind submitted_seq.
    q.submitted_seq.store(0x0000000100000012ull, std::memory_order_release);
    q.marker.store(0xFFFFFFFCu, std::memory_order_release);
    if (q.PollFixed(nop) != 0x00000000FFFFFFFCull) return false;

    q.marker.store(0x00000008u, std::memory_order_release);
    if (q.PollFixed(nop) != 0x0000000100000008ull) return false;

    q.marker.store(0x00000012u, std::memory_order_release);
    if (q.PollFixed(nop) != 0x0000000100000012ull) return false;
    return true;
}

bool TestWrapGuardBlocksSkew() {
    SimQueue q;
    const auto nop = [] {};
    // Synthetic skew: marker appears ahead of submitted_seq (delta = 0xFFFFFFFE > 2^31).
    q.submitted_seq.store(100ull, std::memory_order_release);
    q.marker.store(102u, std::memory_order_release);
    q.completed_seq.store(99ull, std::memory_order_release);
    if (q.PollFixed(nop) != 99ull) return false;
    if (q.completed_seq.load(std::memory_order_acquire) != 99ull) return false;

    // Synthetic underflow guard: delta > submitted_seq.
    q.submitted_seq.store(5ull, std::memory_order_release);
    q.marker.store(1000u, std::memory_order_release);
    q.completed_seq.store(4ull, std::memory_order_release);
    if (q.PollFixed(nop) != 4ull) return false;
    if (q.completed_seq.load(std::memory_order_acquire) != 4ull) return false;
    return true;
}

bool TestConcurrentNoWrap() {
    SimQueue q;
    q.submitted_seq.store(0xFFFFFFF0ull, std::memory_order_release);
    q.marker.store(0xFFFFFFF0u, std::memory_order_release);
    q.completed_seq.store(0xFFFFFFF0ull, std::memory_order_release);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> violations{0};

    std::thread gpu([&] {
        while (!stop.load(std::memory_order_acquire)) {
            const uint64_t s = q.submitted_seq.load(std::memory_order_acquire);
            if (q.marker.load(std::memory_order_relaxed) != static_cast<uint32_t>(s)) {
                q.marker.store(static_cast<uint32_t>(s), std::memory_order_release);
            }
            std::this_thread::yield();
        }
    });

    std::thread poller([&] {
        std::mt19937 rng(0x10a2026u);
        const auto pause = [&] {
            if ((rng() & 63u) == 0u) {
                std::this_thread::sleep_for(std::chrono::microseconds(25));
            }
        };
        while (!stop.load(std::memory_order_acquire)) {
            const uint64_t done = q.PollFixed(pause);
            const uint64_t best = q.completed_seq.load(std::memory_order_acquire);
            const uint64_t sub = q.submitted_seq.load(std::memory_order_acquire);
            if (done > sub || best > sub) {
                violations.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });

    for (uint64_t i = 0; i < 6000; ++i) {
        q.submitted_seq.fetch_add(1, std::memory_order_acq_rel);
        std::this_thread::sleep_for(std::chrono::microseconds(15));
    }
    stop.store(true, std::memory_order_release);
    gpu.join();
    poller.join();
    return violations.load(std::memory_order_acquire) == 0;
}

} // namespace

int main() {
    if (!TestRollover32To64()) {
        std::fprintf(stderr, "ps5_winsys_poll_test: FAIL rollover\n");
        return 1;
    }
    if (!TestWrapGuardBlocksSkew()) {
        std::fprintf(stderr, "ps5_winsys_poll_test: FAIL wrap guard\n");
        return 1;
    }
    if (!TestConcurrentNoWrap()) {
        std::fprintf(stderr, "ps5_winsys_poll_test: FAIL concurrent read-order\n");
        return 1;
    }
    std::printf("ps5_winsys_poll_test: PASS (rollover + wrap guard + concurrent 0 violations)\n");
    return 0;
}
