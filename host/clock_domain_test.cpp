// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/clock_domains.h"

#include <cstdio>
#include <limits>

using namespace mariachii::kernel;

namespace {

int g_failures = 0;
int g_checks = 0;

void Check(bool cond, const char* name) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::printf("FAIL: %s\n", name);
    }
}

void TestDomainTraits() {
    for (uint8_t i = 0; i < static_cast<uint8_t>(ClockDomain::Count); ++i) {
        const auto d = static_cast<ClockDomain>(i);
        const auto t = GetClockDomainTraits(d);
        Check(t.name != nullptr && t.name[0] != '\0', "domain name non-empty");
    }
    Check(GetClockDomainTraits(ClockDomain::GuestExecutionTick).pauses_with_guest, "guest tick pauses");
    Check(GetClockDomainTraits(ClockDomain::GuestWaitTimeout).pauses_with_guest, "guest wait pauses");
    Check(!GetClockDomainTraits(ClockDomain::HostMonotonicSched).pauses_with_guest, "host mono independent");
    Check(!GetClockDomainTraits(ClockDomain::HorizonSteadyClock).pauses_with_guest, "steady clock independent");
    Check(!GetClockDomainTraits(ClockDomain::HorizonCalendarClock).pauses_with_guest, "calendar independent");
    Check(!GetClockDomainTraits(ClockDomain::DisplayAudioPacing).scales_with_guest_rate, "pacing unscaled");
    Check(GetClockDomainTraits(ClockDomain::HorizonSteadyClock).persisted_in_save_state, "steady persisted");
}

void TestTickConversions() {
    Check(TicksToNs(0, kSwitch2CounterHz) == 0, "0 ticks -> 0 ns");
    Check(TicksToNs(1, kSwitch2CounterHz) == 32, "1 switch2 tick -> 32 ns");
    Check(TicksToNs(kSwitch2CounterHz, kSwitch2CounterHz) == kNsPerSec, "1s switch2 ticks -> 1e9 ns");
    Check(NsToTicks(kNsPerSec, kSwitch2CounterHz) == kSwitch2CounterHz, "1e9 ns -> 1s switch2 ticks");
    Check(NsToTicks(TicksToNs(123456789ull, kSwitch2CounterHz), kSwitch2CounterHz) == 123456789ull,
          "switch2 round-trip exact");
    Check(TicksToNs(kLegacyCounterHz, kLegacyCounterHz) == kNsPerSec, "1s legacy ticks -> 1e9 ns");
    Check(NsToTicks(kNsPerSec, kLegacyCounterHz) == kLegacyCounterHz, "1e9 ns -> 1s legacy ticks");
    Check(TicksToNs(100, 0) == 0, "hz=0 TicksToNs safe");
    Check(NsToTicks(100, 0) == 0, "hz=0 NsToTicks safe");
    const uint64_t huge = std::numeric_limits<uint64_t>::max();
    Check(TicksToNs(huge, kSwitch2CounterHz) == huge, "switch2 huge ticks saturates");
    Check(TicksToNs(huge, kLegacyCounterHz) == huge, "legacy huge ticks saturates");
    Check(NsToTicks(huge, kSwitch2CounterHz) == (static_cast<unsigned __int128>(huge) * kSwitch2CounterHz) / kNsPerSec,
          "NsToTicks huge uint128 accurate");
}

void TestDeadlinesAndScaling() {
    Check(ComputeGuestDeadlineNs(1000, -1) == kMaxSignedNs, "negative timeout -> infinite");
    Check(ComputeGuestDeadlineNs(1000, 0) == 1000, "zero timeout -> now");
    Check(ComputeGuestDeadlineNs(1000, 500) == 1500, "positive timeout adds");
    Check(ComputeGuestDeadlineNs(kMaxSignedNs - 10, 100) == kMaxSignedNs, "deadline saturates");
    Check(ComputeGuestDeadlineNs(kMaxSignedNs + 50, 10) == kMaxSignedNs, "now >= INT64_MAX safe");
    Check(!IsGuestDeadlineReached(kMaxSignedNs, kMaxSignedNs, -1), "infinite never expires");
    Check(IsGuestDeadlineReached(10, 999, 0), "zero timeout always reached");
    Check(!IsGuestDeadlineReached(1499, 1500, 500), "positive before deadline");
    Check(IsGuestDeadlineReached(1500, 1500, 500), "positive at deadline");
    Check(ScaleGuestDurationToHostNs(1001, 0) == 1001, "speed 0 unscaled");
    Check(ScaleGuestDurationToHostNs(1001, 1) == 1001, "speed 1 unscaled");
    Check(ScaleGuestDurationToHostNs(1001, 2) == 501, "speed 2 ceiling div");
    Check(ScaleGuestDurationToHostNs(1000, 4) == 250, "speed 4 exact div");
    const uint64_t umax = std::numeric_limits<uint64_t>::max();
    Check(ScaleGuestDurationToHostNs(umax, 2) == (static_cast<unsigned __int128>(umax) + 1u) / 2u,
          "ScaleGuestDurationToHostNs overflow-safe");
}

void TestPauseAndSteadyDecoupling() {
    ClockPauseModel m{};
    m.calendar_s = 1'700'000'000ull;
    m.guest_rate = 2u;
    m.AdvanceHost(2 * kNsPerSec);
    Check(m.guest_tick_ns == 4 * kNsPerSec, "running 2x advances guest 4s");
    Check(m.host_mono_ns == 2 * kNsPerSec, "host mono advances 2s");
    Check(m.calendar_s == 1'700'000'002ull, "calendar advances 2s");

    m.paused = true;
    m.AdvanceHost(5 * kNsPerSec);
    Check(m.guest_tick_ns == 4 * kNsPerSec, "paused guest tick frozen");
    Check(m.host_mono_ns == 7 * kNsPerSec, "paused host mono still advances");
    Check(m.calendar_s == 1'700'000'007ull, "paused calendar still advances");

    m.paused = false;
    m.guest_rate = 1u;
    m.AdvanceHost(3 * kNsPerSec);
    Check(m.guest_tick_ns == 7 * kNsPerSec, "resumed 1x advances guest cleanly");

    SteadyClockOffsetModel sc{};
    sc.test_offset_s = -120;
    sc.internal_offset_s = 3600;
    Check(sc.EffectiveSeconds(500, false) == 380, "steady excludes internal when requested");
    Check(sc.EffectiveSeconds(500, true) == 3980, "steady includes both offsets");
    sc.test_offset_s = std::numeric_limits<int64_t>::max();
    sc.internal_offset_s = 10;
    Check(sc.EffectiveSeconds(10, true) == std::numeric_limits<int64_t>::max(), "steady saturates hi");
}

} // namespace

int main() {
    TestDomainTraits();
    TestTickConversions();
    TestDeadlinesAndScaling();
    TestPauseAndSteadyDecoupling();
    std::printf("clock_domain_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
