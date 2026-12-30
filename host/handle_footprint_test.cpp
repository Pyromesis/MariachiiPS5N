// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/constant_footprint.h"
#include "shader/compiler_interface.h"
#include "shader/descriptor_plan.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <vector>

static constexpr uint32_t PlanOp(mariachii::shader::descriptor::HandleOp op,
                                 uint32_t lhs = 0u, uint32_t rhs = 0u, uint32_t aux = 0u) {
    return static_cast<uint32_t>(op) | (lhs << 8) | (rhs << 16) | (aux << 24);
}

static bool NativeHandlePlansActive() {
    using mariachii::shader::descriptor::HandleOp;
    using mariachii::shader::descriptor::kPlanTag;
    const std::vector<uint32_t> probe{kPlanTag, PlanOp(HandleOp::Literal), 0x12345678u};
    auto rcbuf = [](uint32_t, uint32_t, void*) -> uint32_t { return 0u; };
    auto rssbo = [](uint32_t, uint32_t, void*) -> uint32_t { return 0u; };
    return mariachii::shader::EvalSwitch2HandleProgram(probe, rcbuf, rssbo, nullptr) == 0x12345678u;
}

static bool CheckIndexedReads() {
    using mariachii::shader::ConstantFootprint;
    using Inst = mariachii::shader::ConstantIrInst;
    using Op = mariachii::shader::ConstantIrOp;
    using Value = mariachii::shader::ConstantIrValue;
    constexpr auto full = ConstantFootprint::kFull;
    // c[1][32 + 4 * min(c[3][48], 4)] consumes at most bytes [0, 56).
    Inst index(Op::GetCbufU32);
    index.SetArg(0, Value{3u});
    index.SetArg(1, Value{48u});
    Inst cap(Op::UMin32);
    cap.SetArg(0, Value{&index});
    cap.SetArg(1, Value{4u});
    Inst scale(Op::ShiftLeftLogical32);
    scale.SetArg(0, Value{&cap});
    scale.SetArg(1, Value{2u});
    Inst offset(Op::IAdd32);
    offset.SetArg(0, Value{32u});
    offset.SetArg(1, Value{&scale});
    Inst read(Op::GetCbufU32x2);
    read.SetArg(0, Value{1u});
    read.SetArg(1, Value{&offset});
    ConstantFootprint f;
    f.Observe(index);
    f.Observe(read);
    if (f.Narrow(1, full) != 64 || f.Narrow(1, 768) != 768 ||
        f.Narrow(3, full) != 64 || f.Narrow(2, full) != full) return false;
    read.SetArg(1, Value{91u});
    f.Observe(read);
    if (f.Narrow(1, full) != 112) return false;
    Inst mask(Op::BitwiseAnd32);
    mask.SetArg(0, Value{255u});
    mask.SetArg(1, Value{&index});
    if (ConstantFootprint::MaxOffset(Value{&mask}) != 255) return false;
    // Unknown offsets cancel narrowing for their bank. A dynamic bank
    // invalidates the entire analysis, even for previously bounded reads.
    read.SetArg(1, Value{&index});
    f.Observe(read);
    if (f.Narrow(1, full) != full || f.Narrow(3, full) != 64) return false;
    read.SetArg(0, Value{&index});
    f.Observe(read);
    if (f.Narrow(3, full) != full) return false;
    offset.SetArg(0, Value{~0u});
    scale.SetArg(1, Value{32u});
    if (ConstantFootprint::MaxOffset(Value{&scale}) != full) return false;
    scale.SetArg(1, Value{2u});
    return ConstantFootprint::MaxOffset(Value{&offset}) == full;
}

static bool CheckMeshRanges() {
    using mariachii::shader::Switch2MeshSpirvBundle;
    using H = mariachii::shader::descriptor::HandleOp;
    using mariachii::shader::descriptor::kPlanTag;

    const std::vector<uint32_t> plan{
        kPlanTag,
        PlanOp(H::Uniform), (6u << 16) | 12u,
        PlanOp(H::Uniform), (7u << 16) | 4u,
        PlanOp(H::Or, 1u, 2u), 32u,
    };

    // Always verify descriptor::Scan on native HandleOp plans directly.
    {
        uint32_t pmask = 0u;
        std::array<uint32_t, 18> psizes{};
        bool uses_guest = false;
        if (!mariachii::shader::descriptor::ScanPlan(plan, &pmask, psizes.data(), &uses_guest) ||
            uses_guest || pmask != ((1u << 6) | (1u << 7)) || psizes[6] != 16u || psizes[7] != 16u) {
            return false;
        }
    }

    Switch2MeshSpirvBundle bundle;
    bundle.has_task = true;
    bundle.cbuf_sizes[0][1] = 48;
    bundle.cbuf_sizes[2][1] = 1024;
    const bool native_plans = NativeHandlePlansActive();
    if (native_plans) {
        bundle.handle_programs = {plan};
    }
    bundle.bindings = {
        {.type = 0, .stage_mask = 1, .cbuf_index = 1},
        {.type = 0, .stage_mask = 8, .cbuf_index = 1},
        {.type = 1, .stage_mask = 1, .cbuf_index = 1, .cbuf_offset = 64, .indirect_offset = 32},
        {.type = 2, .stage_mask = 2, .cbuf_index = 3, .cbuf_offset = 8,
         .has_secondary = true, .sec_cbuf_index = 4, .sec_cbuf_offset = 28},
        {.type = 0, .stage_mask = 8, .cbuf_index = 9},
    };
    if (native_plans) {
        bundle.bindings.push_back({.type = 2, .stage_mask = 8, .handle_program = 0});
    }
    uint32_t masks[5]{0x3ffff, 0x3ffff, 0x3ffff, 0x3ffff, 0x3ffff};
    uint32_t sizes[5][18]{{65536}};
    bundle.ResolveConstantRanges(masks, sizes);
    const uint32_t expect_mesh_mask = native_plans ? (2u | 64u | 128u | 512u) : (2u | 512u);
    if (masks[0] != 2 || masks[1] != 24 || masks[2] != expect_mesh_mask || masks[3] != 0 || masks[4] != 0 ||
        sizes[0][0] != 0 || sizes[0][1] != 80 || sizes[1][3] != 12 || sizes[1][4] != 32 ||
        sizes[2][1] != 1024 || sizes[2][9] != 65536) return false;
    if (native_plans && (sizes[2][6] != 16 || sizes[2][7] != 16)) return false;
    bundle.has_task = false;
    bundle.bindings.resize(1);
    bundle.ResolveConstantRanges(masks, sizes);
    return masks[0] == 2 && sizes[0][1] == 48 && masks[1] == 0 && masks[2] == 0 &&
           masks[3] == 0 && masks[4] == 0 && sizes[2][1] == 0;
}

int main() {
    if (!CheckMeshRanges()) return 6;
    if (!CheckIndexedReads()) return 5;
    using namespace mariachii::shader;
    using H = descriptor::HandleOp;
    using Banks = std::array<uint32_t, 18>;
    uint32_t mask = 1u << 5;
    Banks sizes{};
    sizes[5] = 96;

    // Pure wave-invariant descriptor plan: Uniform(2, 28), Uniform(7, 0), Uniform(5, 0),
    // Guest(Pair(Uniform(9, 0), Uniform(9, 4)), -16), OR'd together with Literal(1).
    const std::vector<uint32_t> code{
        descriptor::kPlanTag,
        PlanOp(H::Uniform), (2u << 16) | 28u,          // 1: c[2][28]
        PlanOp(H::Uniform), (7u << 16) | 0u,           // 2: c[7][0]
        PlanOp(H::Literal), 1u,                        // 3: 1
        PlanOp(H::Uniform), (9u << 16) | 0u,           // 4: c[9][0] (va_lo)
        PlanOp(H::Uniform), (9u << 16) | 4u,           // 5: c[9][4] (va_hi)
        PlanOp(H::Pair, 4u, 5u), 64u,                  // 6: u64(va)
        PlanOp(H::Guest, 6u, 0u), static_cast<uint32_t>(-16), // 7: *(va - 16)
        PlanOp(H::Uniform), (5u << 16) | 0u,           // 8: c[5][0]
        PlanOp(H::Or, 2u, 3u), 32u,                    // 9: c[7][0] | 1
        PlanOp(H::Or, 9u, 7u), 32u,                    // 10: | guest
        PlanOp(H::Or, 10u, 8u), 32u,                   // 11: | c[5][0]
    };

    bool uses_guest = false;
    if (!descriptor::ScanPlan(code, &mask, sizes.data(), &uses_guest) || !uses_guest) return 1;
    Banks expected{};
    expected[2] = 32;
    expected[5] = 96;
    expected[7] = expected[9] = 16;
    if (mask != ((1u << 2) | (1u << 5) | (1u << 7) | (1u << 9)) || sizes != expected) return 1;

    constexpr uint64_t kGuestVa = 0x20000100ull;
    const uint32_t eval = descriptor::EvaluatePlan(
        code,
        [&](uint32_t bank, uint32_t at) -> uint32_t {
            if (bank >= sizes.size() || at > 65532u || at + 4u > sizes[bank]) return ~0u;
            if (bank == 9u && at == 0u) return static_cast<uint32_t>(kGuestVa);
            if (bank == 9u && at == 4u) return static_cast<uint32_t>(kGuestVa >> 32);
            return 1u << bank;
        },
        [&](uint64_t va) -> uint32_t { return va == kGuestVa - 16u ? (1u << 9) : 0u; });
    if (eval != ((1u << 7) | (1u << 5) | (1u << 9) | 1u)) return 2;

    if (NativeHandlePlansActive()) {
        uint32_t api_mask = 1u << 5;
        Banks api_sizes{};
        api_sizes[5] = 96;
        bool api_guest = false;
        ScanSwitch2HandleProgramCbufs(code, &api_mask, api_sizes.data(), &api_guest);
        if (!api_guest || api_mask != mask || api_sizes != expected) return 2;
        struct Ctx {
            Banks* sizes;
            uint64_t va;
        } ctx{&api_sizes, kGuestVa};
        const uint32_t api_eval = EvalSwitch2HandleProgram(
            code,
            [](uint32_t bank, uint32_t at, void* u) -> uint32_t {
                auto* c = static_cast<Ctx*>(u);
                if (bank >= c->sizes->size() || at > 65532u || at + 4u > (*c->sizes)[bank]) return ~0u;
                if (bank == 9u && at == 0u) return static_cast<uint32_t>(c->va);
                if (bank == 9u && at == 4u) return static_cast<uint32_t>(c->va >> 32);
                return 1u << bank;
            },
            [](uint32_t hi, uint32_t lo, void* u) -> uint32_t {
                auto* c = static_cast<Ctx*>(u);
                const uint64_t addr = (static_cast<uint64_t>(hi) << 32) | lo;
                return addr == c->va - 16u ? (1u << 9) : 0u;
            },
            &ctx, 0u);
        if (api_eval != ((1u << 7) | (1u << 5) | (1u << 9) | 1u)) return 2;
    }

    const std::vector<uint32_t> high_off_plan{
        descriptor::kPlanTag,
        PlanOp(H::Uniform), (2u << 16) | 65532u,
    };
    if (!descriptor::ScanPlan(high_off_plan, &mask, sizes.data(), nullptr) || sizes[2] != 65536) return 3;

    const auto conservative = [](const std::vector<uint32_t>& bad) {
        uint32_t m = 0;
        Banks s{};
        ScanSwitch2HandleProgramCbufs(bad, &m, s.data());
        return m == 0x3ffff && std::all_of(s.begin(), s.end(), [](auto n) { return n == 65536; });
    };
    if (!conservative({descriptor::kPlanTag, PlanOp(H::Uniform), (18u << 16) | 4u}) ||
        !conservative({descriptor::kPlanTag, PlanOp(H::Uniform), (2u << 16) | 2u}) ||
        !conservative({descriptor::kPlanTag, PlanOp(H::Uniform)}) ||
        !conservative({~0u})) return 4;
    std::puts("Shader constants and computed texture handles retain all indexed reads.");
}
