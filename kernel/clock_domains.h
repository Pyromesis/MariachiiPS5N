// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <limits>

namespace mariachii::kernel {

// Explicit clock-domain contract for kernel timing, waits, Horizon time services,
// and display/audio pacing. Independent domains must never be implicitly coupled
// across pause, speed-scaling, or save/restore transitions.
enum class ClockDomain : uint8_t {
    GuestExecutionTick = 0,   // A64 CNTVCT_EL0 / SVC GetSystemTick (freezes when guest paused)
    GuestWaitTimeout = 1,     // Guest SVC wait deadlines (anchored to GuestExecutionTick ns)
    HostMonotonicSched = 2,   // Host monotonic scheduler/sleep hints (never freezes)
    HorizonSteadyClock = 3,   // Horizon ISteadyClock seconds + test/internal offsets
    HorizonCalendarClock = 4, // Horizon POSIX/calendar wall clock (CLOCK_REALTIME)
    DisplayAudioPacing = 5,   // Present cadence and audio sink timing
    Count = 6,
};

struct ClockDomainTraits {
    const char* name;
    bool pauses_with_guest;
    bool scales_with_guest_rate;
    bool persisted_in_save_state;
};

constexpr ClockDomainTraits GetClockDomainTraits(ClockDomain domain) noexcept {
    switch (domain) {
    case ClockDomain::GuestExecutionTick:
        return {"GuestExecutionTick", true, true, true};
    case ClockDomain::GuestWaitTimeout:
        return {"GuestWaitTimeout", true, true, true};
    case ClockDomain::HostMonotonicSched:
        return {"HostMonotonicSched", false, false, false};
    case ClockDomain::HorizonSteadyClock:
        return {"HorizonSteadyClock", false, false, true};
    case ClockDomain::HorizonCalendarClock:
        return {"HorizonCalendarClock", false, false, false};
    case ClockDomain::DisplayAudioPacing:
        return {"DisplayAudioPacing", false, false, false};
    case ClockDomain::Count:
        break;
    }
    return {"Unknown", false, false, false};
}

constexpr uint64_t kNsPerSec = 1'000'000'000ull;
constexpr uint64_t kSwitch2CounterHz = 31'250'000ull;
constexpr uint64_t kLegacyCounterHz = 19'200'000ull;
constexpr uint64_t kMaxSignedNs = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

// Convert guest counter ticks to nanoseconds without intermediate 64-bit overflow.
constexpr uint64_t TicksToNs(uint64_t ticks, uint64_t hz) noexcept {
    if (hz == 0ull) return 0ull;
    if (hz == kSwitch2CounterHz) {
        // Exact integer ratio: 1e9 / 31,250,000 = 32 ns per tick.
        constexpr uint64_t kMaxExactTicks = std::numeric_limits<uint64_t>::max() / 32ull;
        return (ticks > kMaxExactTicks) ? std::numeric_limits<uint64_t>::max() : ticks * 32ull;
    }
    const unsigned __int128 prod = static_cast<unsigned __int128>(ticks) * kNsPerSec;
    const unsigned __int128 ns = prod / hz;
    return (ns > std::numeric_limits<uint64_t>::max()) ? std::numeric_limits<uint64_t>::max()
                                                       : static_cast<uint64_t>(ns);
}

// Convert nanoseconds to guest counter ticks without intermediate 64-bit overflow.
constexpr uint64_t NsToTicks(uint64_t ns, uint64_t hz) noexcept {
    if (hz == 0ull) return 0ull;
    const unsigned __int128 prod = static_cast<unsigned __int128>(ns) * hz;
    const unsigned __int128 ticks = prod / kNsPerSec;
    return (ticks > std::numeric_limits<uint64_t>::max()) ? std::numeric_limits<uint64_t>::max()
                                                          : static_cast<uint64_t>(ticks);
}

// Compute a saturated guest-domain deadline from current guest ns and signed timeout ns.
// Negative timeout denotes an infinite wait (INT64_MAX).
constexpr uint64_t ComputeGuestDeadlineNs(uint64_t now_ns, int64_t timeout_ns) noexcept {
    if (timeout_ns < 0) return kMaxSignedNs;
    if (now_ns >= kMaxSignedNs) return kMaxSignedNs;
    const uint64_t delta = static_cast<uint64_t>(timeout_ns);
    return (delta >= kMaxSignedNs - now_ns) ? kMaxSignedNs : now_ns + delta;
}

// Evaluate whether a guest wait timeout has expired in the GuestWaitTimeout domain.
constexpr bool IsGuestDeadlineReached(uint64_t now_ns, uint64_t deadline_ns,
                                      int64_t timeout_ns) noexcept {
    if (timeout_ns < 0) return false;
    if (timeout_ns == 0) return true;
    return now_ns >= deadline_ns;
}

// Convert a remaining guest-domain duration to a host monotonic sleep duration.
// Ceiling division prevents premature wakeups at speed > 1x.
constexpr uint64_t ScaleGuestDurationToHostNs(uint64_t guest_ns, uint32_t speed) noexcept {
    if (speed <= 1u) return guest_ns;
    const unsigned __int128 num = static_cast<unsigned __int128>(guest_ns) + (speed - 1u);
    return static_cast<uint64_t>(num / speed);
}

// Independent offset state for Horizon ISteadyClock (decoupled from guest pause/speed).
struct SteadyClockOffsetModel {
    int64_t test_offset_s = 0;
    int64_t internal_offset_s = 0;

    constexpr int64_t EffectiveSeconds(uint64_t uptime_s, bool include_internal) const noexcept {
        const __int128 base = static_cast<__int128>(uptime_s) + static_cast<__int128>(test_offset_s) +
                              (include_internal ? static_cast<__int128>(internal_offset_s) : 0);
        if (base < std::numeric_limits<int64_t>::min()) return std::numeric_limits<int64_t>::min();
        if (base > std::numeric_limits<int64_t>::max()) return std::numeric_limits<int64_t>::max();
        return static_cast<int64_t>(base);
    }
};

// Lightweight pause-transition model ensuring GuestExecutionTick freezes during pause
// while HostMonotonicSched and HorizonCalendarClock advance independently.
struct ClockPauseModel {
    uint64_t guest_tick_ns = 0;
    uint64_t host_mono_ns = 0;
    uint64_t calendar_s = 0;
    uint32_t guest_rate = 1u;
    bool paused = false;

    constexpr void AdvanceHost(uint64_t delta_host_ns) noexcept {
        host_mono_ns += delta_host_ns;
        calendar_s += delta_host_ns / kNsPerSec;
        if (!paused) {
            const uint64_t rate = (guest_rate == 0u) ? 1u : guest_rate;
            const unsigned __int128 scaled = static_cast<unsigned __int128>(delta_host_ns) * rate;
            const uint64_t room = std::numeric_limits<uint64_t>::max() - guest_tick_ns;
            guest_tick_ns += (scaled > room) ? room : static_cast<uint64_t>(scaled);
        }
    }
};

} // namespace mariachii::kernel
