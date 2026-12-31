// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#include "gpu/geometry_residency.h"

#include <array>
#include <cstdio>
#include <memory>
#include <thread>

using namespace mariachii::gpu;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed at %d\n", __LINE__); return 1; } } while (0)

static int CheckStreamLayout() {
    auto p = std::make_unique<GeometryPlan>();
    std::vector<DrawPacket> draws(2);
    p->records.resize(2);
    for (uint32_t i = 0; i < 2; ++i) {
        auto& r = p->records[i];
        CHECK(reinterpret_cast<uintptr_t>(&r) % 64 == 0);
        draws[i].pipeline_id = 1;
        r.vb_mask = 0xffff;
        r.ib_cpu_off = 0x800000u;
        r.ib_bytes = 128;
        r.ib_cpu = 0x7ffff0u;
        for (unsigned s = 0; s < 16; ++s)
            r.vb[s] = {0x400000ull + 1024 * s, 128u + i * 32, UINT16_MAX, uint16_t(2 * s + i)};
    }
    p->BeginPrefix();
    p->AppendPrefix(1, [](size_t) { return true; });
    p->confirmed[0] = 1;
    CHECK(p->Build(draws, 1) == 1);
    CHECK(p->roots.size() == 17);
    for (uint32_t i = 0; i < 2; ++i) {
        const auto& r = p->records[i];
        CHECK(r.ib_cpu == 0x7ffff0u && r.ib_dedup_slot < GeometryPlan::kSlots);
        CHECK(p->table[r.ib_dedup_slot].cpu_va == 0x800000u);
        for (unsigned s = 0; s < 16; ++s) {
            const auto& v = r.vb[s];
            CHECK(v.slot < GeometryPlan::kSlots && v.slot == p->records[0].vb[s].slot);
            CHECK(p->table[v.slot].sz == 160 && p->table[v.slot].cpu_va == v.cpu);
            CHECK(v.sub_off == 2 * s + i);
        }
    }
    return 0;
}

static int CheckPrefixGeometry() {
    constexpr uint32_t n = 15000, planned = 13824;
    auto early = std::make_unique<GeometryPlan>();
    auto full = std::make_unique<GeometryPlan>();
    std::vector<DrawPacket> draws(n);
    early->records.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        draws[i].pipeline_id = 1u;
        auto& r = early->records[i];
        r.vb_mask = 3u;
        r.vb[0].cpu = 0x200000u + (i % 3800u) * 1024u;
        r.vb[1].cpu = r.vb[0].cpu + 32u;
        r.vb[0].bytes = 80u + i % 19u;
        r.vb[1].bytes = 120u + i % 17u;
        r.ib_cpu_off = 0x800000u + (i % 2671u) * 512u;
        r.ib_bytes = 128u;
        if (i % 97u == 3u) r.vb_split_mask = 2;
    }
    auto predicted = [](size_t di) { return di % 113u != 17u; };
    early->records[1].vb[0].bytes = 800u;
    early->records[2].ib_cpu_off = 0xa00000;
    early->BeginPrefix();
    for (uint32_t i = 256; i <= planned; i += 256) early->AppendPrefix(i, predicted);
    CHECK(early->prefix == planned && !early->overflow);
    CHECK(early->roots.empty());
    for (uint32_t i = 0; i < planned; ++i) early->confirmed[i] = predicted(i);
    // Revoke the largest VB at a shared address and the only use of an IB.
    early->confirmed[1] = early->confirmed[2] = early->confirmed[3] = 0;
    early->records[1].vb_presnap_mask = 1;
    early->records[2].ib_presnap = 1;
    draws[3].pipeline_id = 0;
    early->records[17].vb[0].cpu = 0xc00000u;
    early->records[n - 1].vb[0].cpu = early->records[0].vb[0].cpu;
    early->records[n - 1].vb[0].bytes = 640;
    full->records = early->records;
    full->Build(draws);
    CHECK(early->Build(draws, planned) > 13000);
    CHECK(early->serial == full->serial && early->merged == full->merged);
    CHECK(early->unique.size() == full->unique.size() && early->roots.size() == full->roots.size());
    for (size_t i = 0; i < full->roots.size(); ++i) {
        const auto& a = early->table[early->roots[i]];
        const auto& b = full->table[full->roots[i]];
        CHECK(a.cpu_va == b.cpu_va && a.sz == b.sz && a.cpu_va != 0xa00000);
        CHECK(!a.copied && !a.static_hit && !a.host_off);
    }
    auto resolved = [](const GeometryPlan& p, uint16_t slot) -> uint64_t {
        if (slot == UINT16_MAX) return UINT64_MAX;
        const auto& e = p.table[slot];
        const uint64_t root = e.parent_slot == GeometryPlan::kNoParent ? e.cpu_va : p.table[e.parent_slot].cpu_va;
        return root + e.parent_off;
    };
    for (uint32_t i = 0; i < n; ++i) {
        if (!draws[i].pipeline_id) continue;
        const auto& x = early->records[i];
        const auto& y = full->records[i];
        CHECK(x.needs_serial == y.needs_serial);
        CHECK(resolved(*early, x.ib_dedup_slot) == resolved(*full, y.ib_dedup_slot));
        for (uint32_t s = 0; s < 2; ++s) {
            if ((x.vb_split_mask & (1u << s)) == 0u)
                CHECK(resolved(*early, x.vb[s].slot) == resolved(*full, y.vb[s].slot));
        }
    }
    // A consumed plan cannot survive arena reuse. Translation invalidation
    // cancels the whole prediction even when the draw count is unchanged.
    CHECK(!early->Build(draws, planned));
    early->BeginPrefix();
    early->AppendPrefix(256, predicted);
    early->confirmed[0] = 1;
    early->records[0].vb[0].cpu = 0xe00000;
    CHECK(!early->Build(draws, 0));
    CHECK(resolved(*early, early->records[0].vb[0].slot) == 0xe00000);

    // Seventeen distinct addresses in a single bucket exceed the bounded
    // probe. An earlier missing draw must still win its original slot.
    draws.resize(17);
    uint64_t base = 0x200000u;
    for (uint32_t i = 0; i < draws.size(); ++i) {
        auto& r = early->records[i];
        r = {};
        r.vb_mask = 1;
        r.vb[0].cpu = base + (static_cast<uint64_t>(i) << 36);
        r.vb[0].bytes = 32;
        draws[i].pipeline_id = 1u;
        CHECK(GeometryPlan::Hash(r.vb[0].cpu) == GeometryPlan::Hash(base));
    }
    early->BeginPrefix();
    early->AppendPrefix(17, [](size_t di) { return di != 0; });
    std::fill_n(early->confirmed + 1, 16, uint8_t{1});
    CHECK(!early->Build(draws, 17));
    CHECK(early->serial.size() == 1 && early->serial[0] == 16);
    CHECK(early->records[0].vb[0].slot != UINT16_MAX);
    return 0;
}

int main() {
    CHECK(CheckStreamLayout() == 0);
    CHECK(CheckPrefixGeometry() == 0);
    constexpr uint32_t n = 256, stride = 512;
    constexpr uint64_t revision = 7;
    auto p = std::make_unique<GeometryPlan>();
    auto slots = std::make_unique<GeometryResidency::Slot[]>(GeometryResidency::kSlots);
    auto last = std::make_unique<std::atomic<uint32_t>[]>(GeometryResidency::kSlots);
    std::vector<uint8_t> guest(n * stride), ring(n * stride);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t base = i * stride;
        auto& root = p->table[i];
        root.cpu_va = base;
        root.sz = stride;
        root.host_off = UINT64_MAX;
        p->roots.push_back(i);
        auto& e = slots[GeometryResidency::Hash(base)];
        e = {base, stride, base, 0, 0, 0, 0, 0, 0, 0, 12u, 100u};
    }
    GeometryResidency resident;
    auto begin = [&](uint32_t frame, bool tracking = true) {
        resident.Begin({p.get(), slots.get(), last.get(), guest.data(), ring.data(), frame, tracking}, revision);
    };
    auto clean = [](uint64_t, uint64_t) { return false; };
    auto accept = [](uint64_t rev, auto fn) {
        if (rev != revision) return false;
        fn();
        return true;
    };
    begin(101);
    resident.Assist(accept, clean);
    CHECK(resident.Accept(revision) == n && resident.Accept(revision + 1) == 0);
    CHECK(!p->table[1].copied && last[GeometryResidency::Hash(stride)] == 0);
    // A completed writeback invalidates a provisional hit even if none of
    // the sampled words changed. Dirty ranges must be re-read by the owner.
    guest[stride + 40] = 55;
    auto changed = [&](uint64_t addr, uint64_t size) { return addr <= stride && addr + size > stride; };
    resident.Probe(resident.Accept(revision + 1), n, changed);
    CHECK(resident.PublishRange(0, n) == n - 1);
    CHECK(!p->table[1].copied && p->table[2].host_off == 2 * stride);
    CHECK(last[GeometryResidency::Hash(stride)] == 0 && last[GeometryResidency::Hash(2 * stride)] == 101);

    begin(105);
    CHECK(resident.Lookup(p->table[1], clean) == GeometryResidency::kMiss);
    ring[stride + 40] = 55;
    CHECK(resident.Lookup(p->table[1], clean) == GeometryResidency::Hash(stride));
    p->table[1].sz = 128;
    CHECK(resident.Lookup(p->table[1], clean) == GeometryResidency::kMiss);
    p->table[1].sz = stride;
    begin(101, false);
    guest[stride + 41] = 23;
    CHECK(resident.Lookup(p->table[1], clean) == GeometryResidency::kMiss);
    guest[stride + 41] = 0;

    // Stop after the first bounded unit. The renderer owns the remaining
    // ranges only after the producer join.
    begin(102);
    std::thread helper([&] {
        resident.Assist([&](uint64_t rev, auto fn) {
            resident.stop.store(true);
            return accept(rev, fn);
        }, clean);
    });
    helper.join();
    const auto done = resident.Accept(revision);
    CHECK(done > 0 && done < n);
    guest[(n - 1) * stride + 8] = 4;
    std::array<std::thread, 4> workers;
    constexpr uint32_t bounds[] = {0, 31, 106, 199, n};
    for (uint32_t accepted : {done, 0u, n - 1, n}) {
        std::array<uint32_t, 4> probes{};
        for (uint32_t i = 0; i < n; ++i) {
            auto& r = p->table[i];
            r.copied = r.static_hit = false;
            r.host_off = UINT64_MAX;
            last[GeometryResidency::Hash(r.cpu_va)].store(0);
        }
        for (unsigned i = 0; i < workers.size(); ++i) workers[i] = std::thread([&, i] {
            resident.Finish(bounds[i], bounds[i + 1], accepted, [&](uint64_t addr, uint64_t bytes) {
                ++probes[i];
                return clean(addr, bytes);
            });
        });
        for (auto& w : workers) w.join();
        for (uint32_t i = 0; i < n; ++i) {
            const auto& r = p->table[i];
            CHECK((resident.matches[i] == GeometryResidency::kMiss) == (i == n - 1));
            CHECK(bool(r.copied) == (i != n - 1) && r.static_hit == r.copied);
            CHECK(r.host_off == (i != n - 1 ? r.cpu_va : UINT64_MAX));
            CHECK(last[GeometryResidency::Hash(r.cpu_va)] == (i != n - 1 ? 102u : 0u));
        }
        for (unsigned i = 0; i < workers.size(); ++i) {
            const auto share = bounds[i + 1] - bounds[i] -
                (bounds[i + 1] * accepted / n - bounds[i] * accepted / n);
            // A dirty check is repeated to classify the sampled miss.
            const auto stop = accepted + bounds[i + 1] - bounds[i + 1] * accepted / n;
            CHECK(probes[i] == share + (share && stop == n ? 1u : 0u));
        }
    }
    begin(103);
    resident.Assist([](auto, auto) { return false; }, clean);
    CHECK(resident.Accept(revision) == 0);
    return 0;
}
