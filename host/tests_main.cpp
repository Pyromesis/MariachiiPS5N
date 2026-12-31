// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Native Linux Host Unit & Shader Validation Harness for PS5_Mariachii.
// Tests:
//   1. GmmuTable lock-free 2 MiB bucket index vs linear scan (overlap, remap, big-map, multi-thread)
//   2. MME64 Interpreter vs native x86-64 Mme64Jit parity
//   3. Tegra block-linear swizzle / deswizzle round-trips (1/2/4/8/16 BPP + subrect)
//   4. SpirvBuilder & native SM86 SASS -> SPIR-V 1.5 validation via in-process SPIRV-Tools (spirv-val)
//   5. Optional `.mframe` shader sweep: compiles & validates every unique VS/FS/CS in a captured frame!

#include "cpu/a64_jit.h"
#include "cpu/cpu_state.h"
#include "cpu/jit_memory.h"
#include "gpu/arena_allocator.h"
#include "gpu/compile_order.h"
#include "gpu/attachment.hpp"
#include "gpu/debug_server.h"
#include "framegen_vk_test.h"
#include "gpu/framegen/adaptive_scheduler.h"
#include "gpu/framegen/dxbc_to_spirv.h"
#include "gpu/framegen/lsfg4_loader.h"
#include "gpu/gmmu_table.h"
#include "gpu/pipeline_index.h"
#include "gpu/geometry_plan.h"
#include "gpu/image_history.h"
#include "gpu/indirect_governor_spv.h"
#include "gpu/ssbo_block_hash_spv.h"
#include "gpu/guest_span_read.h"
#include "gpu/mframe.h"
#include "gpu/capture_reads.h"
#include "gpu/binding_source.h"
#include "gpu/storage_span.h"
#include "gpu/mesh_budget.h"
#include "gpu/word_diff.h"
#include "gpu/mme64.h"
#include "gpu/mme64_jit.h"
#include "gpu/image_registry.h"
#include "gpu/pending_views.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "video/nx2_vdec.h"
#include "gpu/sync_classifier.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/test_shaders.h"
#include "gpu/texture_cache.h"
#include "loader/control_titles.h"
#include "loader/npdm.h"
#include "loader/nup_archive.h"
#include "loader/zstd_seek.h"
#include "loader/display_images.h"
#include "loader/virtual_romfs.h"
#include "platform/memory_account.h"
#include "platform/shader_reserve.h"
#include "shader/geometry_link.h"
#include "shader/compiler_registry.h"
#include "host/native_test_program.h"
#include "shader/descriptor_plan.h"
#include "shader/heap_access.h"
#include "gpu/bindless_demand.h"
#include "shader/pending_records.h"
#include "shader/spirv_prewarm.h"
#include "shader/spirv_builder.h"
#include "shader/spirv_cache.h"
#include "shader/native/graphics.h"
#include "shader/native/module.h"
#include "ui/config.h"
#include "video/nx2_vdec.h"
#include "platform/ps5/log.h"

#include <fcntl.h>
#include <spirv-tools/libspirv.hpp>
#include <sys/mman.h>
#include <unistd.h>
#include <zstd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace mariachii;

namespace {

int g_failures = 0;

#define CHECK(cond, msg, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

void TestTranslationPlan() {
    using Plan = cpu::TranslationPlan;
    constexpr size_t base = 0x08000000, bytes = 64u << 10, entries = 1024;
    char directory[] = "/tmp/mariachii-jit-XXXXXX";
    if (!mkdtemp(directory)) { CHECK(false, "temporary directory for translation plan"); return; }
    const std::string file = std::string(directory) + "/plan.idx";
    auto* mem = static_cast<uint8_t*>(mmap(nullptr, base + bytes, PROT_READ | PROT_WRITE,
                                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (mem == MAP_FAILED) { CHECK(false, "map translation plan test text"); rmdir(directory); return; }
    auto* code = reinterpret_cast<uint32_t*>(mem + base);
    for (size_t i = 0; i < entries; ++i) {
        code[i * 2] = 0xd2800000u | (static_cast<uint32_t>(i) << 5); // MOVZ X0, #i
        code[i * 2 + 1] = 0xd4000001u; // SVC #0
    }
    const Plan::Text text{base, bytes};
    platform::UpdateCachedDmStats(8ull << 30, 4ull << 30, 3ull << 30);
    {
        cpu::A64Jit jit;
        CHECK(jit.Init(mem, 8u << 20), "initialize cold translator");
        CHECK(jit.StartTranslationPlan(&text, 1, file.c_str()) && !jit.Warming(), "new plan records demand");
        for (size_t i = 0; i < entries; ++i)
            CHECK(jit.GetOrCompile(base + 8*i) != nullptr, "cold translation");
        CHECK(jit.SaveTranslationPlan(), "save measured execution order");
    }
    {
        Plan p;
        CHECK(p.Init(mem, base, 256u << 20, &text, 1) && p.Load(file.c_str()), "load validated offsets");
        CHECK(p.Size() == entries && p.Pc(1) == base + 8, "retains only observed entry points");
        CHECK(!p.Eligible(base - 4) && !p.Eligible(base + 1) &&
              p.Eligible(base + bytes - Plan::kDecodeBytes) &&
              !p.Eligible(base + bytes - Plan::kDecodeBytes + 4), "bounded instruction window");
        p.Note(base);
        CHECK(!p.Save(file.c_str()), "a short session preserves the longer plan");
    }
    {
        cpu::A64Jit jit;
        CHECK(jit.Init(mem, 8u << 20) && jit.StartTranslationPlan(&text, 1, file.c_str()), "start warm translator");
        for (unsigned i = 0; i < 1000 && jit.Warming(); ++i) usleep(1000);
        jit.StopWarmup();
        CHECK(jit.GetStats().compiles == entries, "all observed blocks rebuilt from guest text");
        cpu::CpuState s{};
        jit.InitState(s, 0, base + 8*99, base + bytes);
        CHECK(jit.RunUntilHalt(s) == cpu::HaltReason::Svc && s.x[0] == 99 &&
              jit.GetStats().compiles == entries, "prebuilt block executes without another compile");
        (void)jit.InvalidateCache(0);
        CHECK(!jit.SaveTranslationPlan(), "invalidated epoch cannot replace saved hints");
    }
    {
        cpu::A64Jit jit;
        CHECK(jit.Init(mem, 8u << 20) && jit.StartTranslationPlan(&text, 1, file.c_str()), "concurrent warmup");
        for (size_t i = entries; i > 0; --i)
            CHECK(jit.GetOrCompile(base + 8*(i - 1)) != nullptr, "foreground overtakes warmup");
        jit.StopWarmup();
        CHECK(jit.GetStats().compiles == entries, "exactly one publication per PC");
    }
    code[0] ^= 32u;
    {
        cpu::A64Jit jit;
        CHECK(jit.Init(mem, 8u << 20) && jit.StartTranslationPlan(&text, 1, file.c_str()) &&
              !jit.Warming() && !jit.GetStats().compiles, "changed executable invalidates plan");
        cpu::CpuState s{};
        jit.InitState(s, 0, base, base + bytes);
        CHECK(jit.RunUntilHalt(s) == cpu::HaltReason::Svc && s.x[0] == 1, "changed code executes");
    }
    code[0] ^= 32u;
    {
        Plan p;
        CHECK(p.Init(mem, base, 256u << 20, &text, 1), "initialize corrupt-file checks");
        if (FILE* f = std::fopen(file.c_str(), "ab")) {
            std::fputc(1, f);
            std::fclose(f);
        }
        CHECK(!p.Load(file.c_str()) && !p.Size(), "reject appended records");
        CHECK(!truncate(file.c_str(), 16) && !p.Load(file.c_str()) && !p.Size(), "reject truncated header");
    }
    std::remove(file.c_str());
    rmdir(directory);
    munmap(mem, base + bytes);
}

void TestGeometryPlan() {
    auto g = std::make_unique<gpu::GeometryPlan>();
    std::vector<gpu::DrawPacket> draws(7);
    g->records.resize(draws.size());
    auto add = [&](size_t i, uint64_t va, uint32_t n) {
        draws[i].pipeline_id = 1;
        auto& r = g->records[i];
        r.vb_mask = 1;
        r.vb[0].cpu = va;
        r.vb[0].bytes = n;
    };
    add(0, 0x100040, 64);
    add(1, 0x100000, 96);
    add(2, 0x100040, 128);
    add(3, 0x1000c0, 32);
    add(4, 0x200000, 24);
    g->records[4].vb_split_mask = 1;
    add(5, 0x300000, 0);
    add(6, 0x400000, 48);
    draws[6].pipeline_id = 0;
    g->records[1].ib_cpu_off = 0x100080;
    g->records[1].ib_bytes = 32;
    g->Build(draws);
    CHECK(g->unique.size() == 4 && g->roots.size() == 2 && g->merged == 2, "geometry coverage");
    CHECK(g->serial == std::vector<uint32_t>({4, 5}), "split/unknown ranges need mapped fallback");
    const auto root = g->records[1].vb[0].slot;
    const auto dup = g->records[2].vb[0].slot;
    CHECK(root < g->kSlots && g->table[root].sz == 192, "maximum size per address");
    CHECK(dup < g->kSlots && g->records[0].vb[0].slot == dup &&
          g->table[dup].parent_slot == root && g->table[dup].parent_off == 64, "VB parent");
    CHECK(g->records[1].ib_dedup_slot < g->kSlots &&
          g->table[g->records[1].ib_dedup_slot].parent_off == 128, "IB parent");
    // The epoch wraps to the first generation. A stale parent must not survive.
    g->epoch = UINT32_MAX;
    draws.resize(1);
    add(0, 0x100040, 8);
    g->Build(draws);
    CHECK(g->roots.size() == 1 && g->table[g->roots.front()].sz == 8 &&
          g->table[g->roots.front()].parent_slot == gpu::GeometryPlan::kNoParent && g->serial.empty(), "geometry epoch");
    draws.resize(17);
    g->records.assign(17, {});
    for (unsigned i = 0; i < draws.size(); ++i) add(i, 0x100000ull + (uint64_t(i) << 36), 128);
    g->Build(draws);
    CHECK(g->roots.size() == 16 && g->serial == std::vector<uint32_t>({16}), "hash collision fallback");
    // Exercise adaptive 10-bit LSD radix sort & interval merge across 4096 pseudo-random 40-bit spans.
    constexpr uint32_t kN = 4096u;
    draws.resize(kN);
    g->records.assign(kN, {});
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    for (uint32_t i = 0; i < kN; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const uint64_t base = 0x100000ull + (((rng >> 20) & 0xFFFFFFFull) << 6);
        const uint32_t sz = 64u + static_cast<uint32_t>((rng >> 48) & 0x3FFu);
        add(i, base, sz);
    }
    g->Build(draws);
    for (size_t k = 1; k < g->spans.size(); ++k) {
        CHECK(g->spans[k - 1].cpu_va < g->spans[k].cpu_va, "radix sort strictly ascending");
    }
    for (size_t k = 1; k < g->roots.size(); ++k) {
        const auto& a = g->table[g->roots[k - 1]];
        const auto& b = g->table[g->roots[k]];
        CHECK(a.cpu_va + a.sz <= b.cpu_va, "merged roots strictly disjoint and sorted");
    }
}

bool ValidateSpirv(const std::vector<uint32_t>& words, std::string* err_out = nullptr) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& pos, const char* m) {
        if (err_out) {
            *err_out += "line " + std::to_string(pos.line) + ": " + (m ? m : "") + "\n";
        }
    });
    spvtools::ValidatorOptions opts;
    opts.SetUniformBufferStandardLayout(true);
    opts.SetScalarBlockLayout(true);
    return tools.Validate(words.data(), words.size(), opts);
}

void TestGmmuTable() {
    std::printf("[TEST] GmmuTable lock-free 2 MiB bucket index...\n");
    gpu::GmmuTable tbl;
    std::mt19937_64 rng(0x5A17C0DE12345678ull);

    // Insert 4000 small/medium maps + overlapping remaps + 8 big maps (>256 MiB)
    for (uint32_t i = 0; i < 4000u; ++i) {
        const uint64_t gva = (0x10000000ull + (rng() % 0x200000000ull)) & ~0xFFFull;
        const uint64_t sz = (((rng() % 256u) + 1u) << 12);
        const uint64_t cva = 0x20000000ull + static_cast<uint64_t>(i) * 0x100000ull;
        tbl.AddMap({gva, cva, sz, i + 1u, 0ull}, false);
    }
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint64_t gva = 0x8000000000ull + static_cast<uint64_t>(i) * 0x20000000ull;
        const uint64_t sz = 512ull * 1024 * 1024; // > 128 buckets -> big_maps_
        const uint64_t cva = 0x100000000ull + static_cast<uint64_t>(i) * 0x20000000ull;
        tbl.AddMap({gva, cva, sz, 9000u + i, 0ull}, false);
    }
    // Override an inner slice inside big map #0 with a newer small map
    tbl.AddMap({0x8001000000ull, 0x33333000ull, 0x200000ull, 9999u, 0ull}, true);

    // Verify 100% parity against linear scan across 20,000 queries
    uint32_t mismatches = 0;
    for (uint32_t q = 0; q < 20000u; ++q) {
        uint64_t probe = 0;
        if (q < 10000u) {
            const auto& m = tbl.Data()[rng() % tbl.Count()];
            probe = m.gpu_va + (rng() % m.size);
        } else if (q < 15000u) {
            probe = 0x8000000000ull + (rng() % (2ull * 1024 * 1024 * 1024));
        } else {
            probe = rng() & 0xFFFFFFFFFFull;
        }
        const auto* lf = tbl.FindLockFree(probe);
        const auto* lin = tbl.FindLinear(probe);
        if (lf != lin) ++mismatches;
        uint64_t span = 0;
        const uint64_t cva = tbl.TranslateSpanTS(probe, &span, q & 3u);
        if (lin) {
            if (cva != lin->cpu_va + (probe - lin->gpu_va) || span == 0 || span > (lin->gpu_va + lin->size) - probe) {
                ++mismatches;
            }
        } else {
            if (cva != 0 || span != 0) ++mismatches;
        }
    }
    CHECK(mismatches == 0u, "GmmuTable lock-free vs linear had %u mismatches", mismatches);

    // Verify override precedence on the inner slice of big map #0
    const uint64_t ovr = tbl.TranslateMapped(0x8001005000ull);
    CHECK(ovr == 0x33338000ull, "Expected inner remap 0x33338000, got 0x%llx",
          static_cast<unsigned long long>(ovr));

    // Regression: a newer explicit >=16 MiB 1:1 mapping (gpu_va == cpu_va, mem_offset == 0)
    // added after an older explicit mapping or unmap tombstone (cpu_va == 0) MUST supersede it
    // when replaying captured gmmu_maps in chronological order.
    {
        gpu::GmmuTable order_tbl;
        constexpr uint64_t kPoolVa = 0x12e4000000ull;
        constexpr uint64_t kPoolSz = 0x04000000ull; // 64 MiB
        constexpr uint64_t kProbeVa = kPoolVa + 0x012d7600ull;
        order_tbl.AddMap({kPoolVa + 0x01000000ull, 0x0900000000ull, 0x01000000ull, 10u, 0ull}, false);
        order_tbl.AddMap({kPoolVa + 0x01000000ull, 0ull, 0x01000000ull, 10u, 0ull}, false); // unmap tombstone
        order_tbl.AddMap({kPoolVa, kPoolVa, kPoolSz, 20u, 0ull}, false); // newer explicit 1:1 >= 16 MiB pool
        order_tbl.BumpTlbEpoch();
        uint64_t span = 0ull;
        const uint64_t got = order_tbl.TranslateSpan(kProbeVa, &span);
        CHECK(got == kProbeVa, "Newer 1:1 >=16MiB map must supersede tombstone: expected 0x%llx got 0x%llx",
              static_cast<unsigned long long>(kProbeVa), static_cast<unsigned long long>(got));
        CHECK(span == (kPoolVa + kPoolSz) - kProbeVa, "Unexpected span 0x%llx",
              static_cast<unsigned long long>(span));
    }

    // Concurrent multi-worker stress test (4 reader threads + 1 writer)
    std::atomic<uint32_t> conc_err{0};
    std::vector<std::thread> readers;
    for (uint32_t w = 0; w < 4u; ++w) {
        readers.emplace_back([&, w]() {
            for (uint32_t k = 0; k < 5000u; ++k) {
                uint64_t sp = 0;
                const uint64_t r = tbl.TranslateSpanTS(0x8001005000ull, &sp, w);
                if (r != 0x33338000ull) conc_err.fetch_add(1u);
            }
        });
    }
    for (uint32_t i = 0; i < 200u; ++i) {
        tbl.AddMap({0x9000000000ull + static_cast<uint64_t>(i) * 0x10000ull,
                    0x50000000ull + static_cast<uint64_t>(i) * 0x10000ull, 0x10000ull, 10000u + i, 0ull},
                   true);
    }
    for (auto& t : readers) t.join();
    CHECK(conc_err.load() == 0u, "GmmuTable concurrent errors=%u", conc_err.load());
    std::printf("  PASS (maps=%zu, 20000 parity queries + 4-thread stress)\n", tbl.Count());
}

void TestMme64JitParity() {
    std::printf("[TEST] MME64 Interpreter vs native x86-64 JIT parity...\n");
    gpu::Mme64Interpreter interp;
    gpu::Mme64Jit jit;
    CHECK(jit.Init(1024 * 1024), "Mme64Jit::Init failed on Linux host");

    // Build a 2-instruction MME64 macro (MME64 always executes 1 delay slot after end=true!):
    // insn 0 (end=true): ADD r1 = Load0(28) + Load1(29); emit method = Imm0(5) = 0x200 (inc=1), data = Alu0(1)
    // insn 1 (delay):    ADD r2 = r1 + Imm0(25, val=7); emit method = None(0 -> auto-inc 0x201), data = Alu0(1)
    uint32_t le_words[6]{};
    gpu::Mme64Interpreter::EncodeInsn(le_words + 0, true, 0, 1, 28, 29, (1u << 12) | 0x200u, 5, 1);
    gpu::Mme64Interpreter::EncodeInsn(le_words + 3, false, 0, 2, 1, 25, 7u, 0, 1);
    // LoadSharedMacroBank expects Turing/Ampere big-endian 96-bit word order {w[2], w[1], w[0]}
    uint32_t be_words[6]{
        le_words[2], le_words[1], le_words[0],
        le_words[5], le_words[4], le_words[3],
    };
    uint32_t positions[16]{};
    for (auto& p : positions) p = 0xFFFFu;
    positions[5] = 0u;

    struct EmitRec {
        std::vector<std::pair<uint32_t, uint32_t>> log;
    };
    auto read_fn = [](uint32_t, void*) -> uint32_t { return 0u; };
    auto emit_fn = [](uint32_t m, uint32_t v, void* u) {
        static_cast<EmitRec*>(u)->log.push_back({m, v});
    };

    const uint32_t params[2] = {100u, 23u};
    EmitRec rec_interp{}, rec_jit{};
    interp.AttachJit(nullptr);
    CHECK(interp.LoadSharedMacroBank(be_words, 6, positions, 16) == 1u, "LoadSharedMacroBank failed");
    CHECK(interp.Execute(5u, params, 2, read_fn, emit_fn, &rec_interp), "Interpreter execute failed");

    // Reload with native x86-64 JIT attached to trigger compilation & execution
    interp.Reset();
    interp.AttachJit(&jit);
    CHECK(interp.LoadSharedMacroBank(be_words, 6, positions, 16) == 1u, "LoadSharedMacroBank with JIT failed");
    CHECK(jit.GetSlot(5u) != nullptr, "Mme64Jit failed to compile slot 5");
    CHECK(interp.Execute(5u, params, 2, read_fn, emit_fn, &rec_jit), "JIT execute failed");

    CHECK(rec_interp.log == rec_jit.log, "MME64 JIT vs Interpreter mismatch (interp=%zu jit=%zu)",
          rec_interp.log.size(), rec_jit.log.size());
    CHECK(rec_jit.log.size() == 2u && rec_jit.log[0].first == 0x200u && rec_jit.log[0].second == 123u &&
              rec_jit.log[1].first == 0x201u && rec_jit.log[1].second == 130u,
          "Unexpected MME64 emit results (got %zu: [%x=%u, %x=%u])", rec_jit.log.size(),
          rec_jit.log.size() > 0 ? rec_jit.log[0].first : 0u, rec_jit.log.size() > 0 ? rec_jit.log[0].second : 0u,
          rec_jit.log.size() > 1 ? rec_jit.log[1].first : 0u, rec_jit.log.size() > 1 ? rec_jit.log[1].second : 0u);
    // Vary predication, callback boundaries, FIFO exhaustion and both output lanes.
    for (uint32_t mode = 0; mode < 16; ++mode) {
        for (uint32_t variant = 0; variant < 4; ++variant) {
            gpu::Mme64Interpreter::EncodeInsn(le_words, true, variant == 3 ? 22 : 0, 1, 28, 29,
                                              0x1200, 5, variant == 2 ? 3 : 1);
            le_words[0] |= mode << 1;
            if (variant == 1) le_words[2] |= 4u << 28;
            for (size_t i = 0; i < 3; ++i) be_words[i] = le_words[2 - i];
            interp.AttachJit(nullptr);
            interp.Reset();
            rec_interp.log.clear();
            rec_jit.log.clear();
            const size_t count = (mode + variant) % 3;
            interp.LoadSharedMacroBank(be_words, 6, positions, 16);
            CHECK(interp.Execute(5, params, count, read_fn, emit_fn, &rec_interp), "MME interpreter");
            interp.AttachJit(&jit);
            interp.Reset();
            interp.LoadSharedMacroBank(be_words, 6, positions, 16);
            CHECK(jit.GetSlot(5) && interp.Execute(5, params, count, read_fn, emit_fn, &rec_jit) &&
                  rec_jit.log == rec_interp.log, "MME parity mode=%u variant=%u", mode, variant);
        }
    }
    std::printf("  PASS (JIT compiled %zu bytes, exact parity)\n", jit.CodeBytesUsed());
}

// A captured frame must load back identical (the capture streams into zstd with a pledged size).
void TestMframeRoundTrip() {
    {
        shader::DescriptorBindingSpec spec{};
        spec.type = 2;
        spec.handle_program = 0;
        const auto key = gpu::BindingSource(spec, {{3, 4, 5}});
        spec.binding = 27;
        spec.handle_program = 1;
        CHECK(key && key == gpu::BindingSource(spec, {{8}, {3, 4, 5}}), "compiler numbering leaked into lookup");
        CHECK(key != gpu::BindingSource(spec, {{8}, {3, 4, 6}}), "lookup bytecode change missed");
        CHECK(!gpu::BindingSource(spec, {{8}}), "invalid handle program accepted");
        spec.has_secondary = true;
        spec.sec_cbuf_offset = 8;
        CHECK(key != gpu::BindingSource(spec, {{8}, {3, 4, 5}}), "secondary lookup change missed");
    }
    constexpr uint64_t kVbCpu = 0x100000ull;
    std::vector<uint8_t> fastmem(kVbCpu + (1u << 20));
    for (size_t i = kVbCpu; i < fastmem.size(); ++i) fastmem[i] = static_cast<uint8_t>(i * 131u >> 3);
    std::vector<uint8_t> ubo(3u << 20);
    for (size_t i = 0; i < ubo.size(); ++i) ubo[i] = static_cast<uint8_t>(i * 7u);
    std::vector<gpu::PassBatch> passes(2);
    std::vector<gpu::DrawPacket> draws(3);
    std::vector<gpu::DrawResources> dres(3);
    std::vector<gpu::ComputeDispatchPacket> comps(1);
    for (auto& dr : dres) std::memset(static_cast<void*>(&dr), 0, sizeof(dr));
    dres[1].vb_valid_mask = 1u;
    dres[1].vb_gpu_va[0] = kVbCpu;
    dres[1].vb_limit_bytes[0] = 3u * 4096u;
    dres[1].has_vb_limits = true;
    draws[2].vertex_count = 77u;
    gpu::MframeCaptureInput in{};
    const std::vector<uint8_t> payload{42, 43, 44, 45};
    const std::vector<gpu::OccSpan> spans{{0, 3}};
    const std::vector<gpu::OcclusionQueryOp> queries{{0, 1, kVbCpu, false}};
    in.inline_data = &payload;
    in.occ = {&spans, &queries};
    in.texture_ranges.emplace_back(kVbCpu + 16384, 4096);
    gpu::CaptureReads observed;
    observed.MissingTexture(kVbCpu + 20480, 4097);
    observed.MissingTexture(kVbCpu + 20480, 16);
    in.reads = &observed;
    in.buffers.push_back({kVbCpu + 4094, 4, payload.data()});
    in.frame_num = 9;
    in.fastmem_base = fastmem.data();
    in.passes = &passes;
    in.draws = &draws;
    in.draw_res = &dres;
    in.computes = &comps;
    in.ubo_mapped = ubo.data();
    in.ubo_slot_start = 4096;
    in.ubo_slice_bytes = ubo.size() - 4096;
    in.translate_span = [](uint64_t gva, uint64_t* contig, void*) -> uint64_t {
        *contig = (gva >= kVbCpu && gva < kVbCpu + (1u << 20)) ? kVbCpu + (1u << 20) - gva : 0;
        return *contig ? gva : 0;
    };
    std::vector<uint8_t> blob;
    gpu::MframeData out;
    CHECK(gpu::CaptureMframeToBuffer(in, &blob) && !blob.empty(), "mframe capture failed");
    CHECK(gpu::LoadMframeFromBuffer(blob.data(), blob.size(), &out), "mframe load failed");
    CHECK(out.passes.size() == 2 && out.draws.size() == 3 && out.computes.size() == 1 && out.draws[2].vertex_count == 77u,
          "mframe arenas differ");
    CHECK(out.ubo_slice.size() == in.ubo_slice_bytes &&
              std::memcmp(out.ubo_slice.data(), ubo.data() + 4096, out.ubo_slice.size()) == 0,
          "mframe ubo slice differs");
    CHECK(out.ssbo_patches.size() == 1 && out.ssbo_patches[0].gpu_va == kVbCpu + 4094 &&
          out.ssbo_patches[0].data == payload && out.inline_data == payload &&
          out.spans.size() == 1 && out.spans[0].draw_count == 3 &&
          out.queries.size() == 1 && out.queries[0].guest_va == kVbCpu, "mframe extension lost");
    CHECK(out.pages.size() == 6 && out.pages[3].cpu_va == kVbCpu + 16384 && out.pages[0].cpu_va == kVbCpu &&
              out.pages[5].cpu_va == kVbCpu + 24576 &&
              std::memcmp(out.pages[5].data, fastmem.data() + kVbCpu + 24576, 4096) == 0 &&
              std::memcmp(out.pages[2].data, fastmem.data() + kVbCpu + 8192, 4096) == 0,
          "mframe pages differ (%zu)", out.pages.size());
    CHECK(gpu::CaptureMframeToBuffer(in, &blob, 4096) && gpu::LoadMframeFromBuffer(blob.data(), blob.size(), &out) &&
          out.pages.size() == 1 && (out.hdr.flags & gpu::kMframePageLimit), "mframe truncation not reported");
    CHECK(!gpu::LoadMframeFromBuffer(blob.data(), blob.size() - 1, &out), "truncated stream accepted");

    // An unreadable snapshot differs from a readable zero page. Exercise
    // standalone emission, sequence hashing and a failure after hashing.
    for (const bool delta : {false, true}) {
        for (unsigned fail = 0; fail <= (delta ? 2u : 1u); ++fail) {
            auto sample = in;
            struct Reader { unsigned visit, fail; const uint8_t* page; };
            Reader reader{0, fail, fastmem.data() + kVbCpu};
            sample.translate_user = &reader;
            sample.read_guest = [](const uint8_t* p, size_t n, uint8_t* dst, void* ctx) -> const uint8_t* {
                auto& r = *static_cast<Reader*>(ctx);
                if (p != r.page) return p;
                std::memset(dst, 0, n);
                return ++r.visit == r.fail ? nullptr : dst;
            };
            const std::vector<uint64_t> extra{kVbCpu + 65536u};
            sample.extra_pages = &extra;
            std::unordered_map<uint64_t, uint64_t> hashes;
            if (delta) {
                sample.is_delta_frame = true;
                hashes[kVbCpu] = 1;
                sample.delta_page_hashes = &hashes;
            }
            std::vector<uint8_t> wire;
            gpu::MframeData result;
            CHECK(gpu::CaptureMframeToBuffer(sample, &wire) &&
                  gpu::LoadMframeFromBuffer(wire.data(), wire.size(), &result),
                  "snapshot failure metadata lost (delta=%d visit=%u)", delta, fail);
            CHECK(result.hdr.flags == (fail ? gpu::kMframeSnapshotReadFailed : 0u) &&
                  result.hdr.page_count == result.pages.size() && result.pages.size() == (fail ? 4u : 7u),
                  "incorrect snapshot coverage (delta=%d visit=%u)", delta, fail);
            CHECK(!result.pages.empty() && result.pages.back().cpu_va == extra[0] &&
                  !std::memcmp(result.pages.back().data, fastmem.data() + extra[0], 4096),
                  "failure hid an adjacent snapshot group");
            if (delta) {
                CHECK(hashes.size() == result.pages.size() && hashes.count(kVbCpu) == (fail ? 0u : 1u),
                      "failed snapshot was cached as zeros");
                // A successful retry must emit exactly the previously missing pages.
                reader.fail = 0;
                CHECK(gpu::CaptureMframeToBuffer(sample, &wire) &&
                      gpu::LoadMframeFromBuffer(wire.data(), wire.size(), &result) &&
                      !result.hdr.flags && result.pages.size() == (fail ? 3u : 0u),
                      "snapshot retry omitted or duplicated pages");
            }
        }
    }

    // Extended captures stream the header before the final guest read.
    // A late failure must survive the stream decoder without inventing guest bytes.
    for (bool fail : {false, true}) {
        auto sample = in;
        sample.buffers.clear();
        sample.translate_user = &fail;
        sample.read_guest = [](const uint8_t* p, size_t, uint8_t*, void* ctx) -> const uint8_t* {
            return *static_cast<const bool*>(ctx) ? nullptr : p;
        };
        gpu::MframeStream stream;
        CHECK(stream.Begin(sample) && stream.SaveCore(sample) && stream.Finish(), "streamed snapshot capture failed");
        std::vector<uint8_t> wire;
        for (const auto& chunk : stream.TakeChunks())
            wire.insert(wire.end(), chunk.begin(), chunk.end());
        gpu::MframeData result;
        CHECK(gpu::LoadMframeFromBuffer(wire.data(), wire.size(), &result) && result.hdr.version == 4 &&
              result.hdr.flags == (fail ? gpu::kMframeSnapshotReadFailed : 0u) &&
              result.pages.size() == (fail ? 0u : 3u), "missing coverage in extended capture");
    }

    // Cross two chunk boundaries with incompressible recorded vertex data.
    std::vector<uint8_t> vertices((2u << 20) + 256u);
    uint32_t seed = 12345;
    for (auto& v : vertices) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        v = static_cast<uint8_t>(seed);
    }
    in.vertex_slices.push_back({64, static_cast<uint32_t>(vertices.size()), vertices.data()});
    in.request = 7;
    blob.clear();
    in.chunk_user = &blob;
    in.send_chunk = [](void* ctx, uint32_t request, const uint8_t* data, size_t n) {
        if (request != 7 || n > (1u << 20)) return false;
        auto& dest = *static_cast<std::vector<uint8_t>*>(ctx);
        dest.insert(dest.end(), data, data + n);
        return true;
    };
    std::vector<std::vector<uint8_t>> chunks;
    CHECK(gpu::CaptureMframeChunks(in, &chunks, 4096) && chunks.empty() && blob.size() > (2u << 20) &&
          gpu::LoadMframeFromBuffer(blob.data(), blob.size(), &out) && out.hdr.version == 3 &&
          out.vertex_slices.size() == 1 && out.vertex_slices.front().data == vertices, "streamed vertices differ");
    in.request = 8;
    CHECK(!gpu::CaptureMframeChunks(in, &chunks, 4096) && chunks.empty(), "cancelled stream continued");

    // Tessellation metadata round-trip (optional kHasTessInfo block) & non-tess cleanliness.
    {
        gpu::DrawFrameArenas tess_arenas;
        tess_arenas.Reserve();
        gpu::DrawTessInfo* ti = tess_arenas.AllocTess();
        *ti = gpu::DrawTessInfo{};
        ti->tcs_gpu_va = kVbCpu + 0x2000ull;
        ti->tes_gpu_va = kVbCpu + 0x3000ull;
        ti->tess_params = (3u << 8) | (2u << 4) | 1u; // Triangles, FracEven, TrianglesCCW
        ti->patch_vertices = 3u;
        ti->cb_guest_mask[0] = (1u << 1);
        ti->cb_valid_mask[0] = (1u << 1);
        ti->cb_guest_va[0][1] = kVbCpu + 0x4000ull;
        ti->cb_host_va[0][1] = 0x50001000ull;
        ti->cb_size[0][1] = 512u;
        ti->cb_guest_mask[1] = (1u << 2);
        ti->cb_valid_mask[1] = (1u << 2);
        ti->cb_guest_va[1][2] = kVbCpu + 0x5000ull;
        ti->cb_host_va[1][2] = 0x50002000ull;
        ti->cb_size[1][2] = 256u;
        dres[2].tess = ti;

        gpu::MframeCaptureInput tin = in;
        tin.send_chunk = nullptr;
        tin.chunk_user = nullptr;
        tin.vertex_slices.clear();
        std::vector<uint8_t> tblob;
        gpu::MframeData tout;
        CHECK(gpu::CaptureMframeToBuffer(tin, &tblob) && !tblob.empty(), "tess mframe capture failed");
        CHECK(gpu::LoadMframeFromBuffer(tblob.data(), tblob.size(), &tout), "tess mframe load failed");
        CHECK(tout.draw_res.size() == 3u && tout.draw_res[0].tess == nullptr &&
                  tout.draw_res[1].tess == nullptr && tout.draw_res[2].tess != nullptr,
              "tess mframe DrawTessInfo attachment mismatch");
        if (tout.draw_res.size() == 3u && tout.draw_res[2].tess != nullptr) {
            const auto& rt = *tout.draw_res[2].tess;
            CHECK(rt.tcs_gpu_va == ti->tcs_gpu_va && rt.tes_gpu_va == ti->tes_gpu_va &&
                      rt.tess_params == ti->tess_params && rt.patch_vertices == ti->patch_vertices &&
                      rt.cb_guest_mask[0] == ti->cb_guest_mask[0] &&
                      rt.cb_valid_mask[0] == ti->cb_valid_mask[0] &&
                      rt.cb_guest_va[0][1] == ti->cb_guest_va[0][1] &&
                      rt.cb_host_va[0][1] == ti->cb_host_va[0][1] &&
                      rt.cb_size[0][1] == ti->cb_size[0][1] &&
                      rt.cb_guest_mask[1] == ti->cb_guest_mask[1] &&
                      rt.cb_valid_mask[1] == ti->cb_valid_mask[1] &&
                      rt.cb_guest_va[1][2] == ti->cb_guest_va[1][2] &&
                      rt.cb_host_va[1][2] == ti->cb_host_va[1][2] &&
                      rt.cb_size[1][2] == ti->cb_size[1][2],
                  "tess mframe DrawTessInfo fields corrupted");
        }
        dres[2].tess = nullptr;
    }

    // Intra-frame TIC/TSC snapshot round-trip (optional kHasTicTscSnaps block).
    {
        gpu::MframeTicTscSnapshots snaps;
        snaps.tic_snaps.push_back({}); // slot 0 unused
        snaps.tic_snaps.push_back({0x710000ull, 0u, 2u});
        snaps.tic_bytes.assign(64u, 0x5Au);
        snaps.draw_tic_snap = {1u, 0u, 1u};
        snaps.comp_tic_snap = {1u};
        snaps.tsc_snaps.push_back({});
        snaps.tsc_snaps.push_back({0x720000ull, 0u, 1u});
        snaps.tsc_bytes.assign(32u, 0xA5u);
        snaps.draw_tsc_snap = {0u, 1u, 1u};
        snaps.comp_tsc_snap = {0u};

        gpu::MframeCaptureInput sin = in;
        sin.send_chunk = nullptr;
        sin.chunk_user = nullptr;
        sin.vertex_slices.clear();
        sin.tic_tsc_snaps = &snaps;
        std::vector<uint8_t> sblob;
        gpu::MframeData sout;
        CHECK(gpu::CaptureMframeToBuffer(sin, &sblob) && !sblob.empty(), "tic/tsc mframe capture failed");
        CHECK(gpu::LoadMframeFromBuffer(sblob.data(), sblob.size(), &sout), "tic/tsc mframe load failed");
        CHECK(!sout.tic_tsc_snaps.Empty(), "tic/tsc mframe snapshots missing");
        CHECK(sout.tic_tsc_snaps.tic_bytes == snaps.tic_bytes &&
                  sout.tic_tsc_snaps.tsc_bytes == snaps.tsc_bytes &&
                  sout.tic_tsc_snaps.draw_tic_snap == snaps.draw_tic_snap &&
                  sout.tic_tsc_snaps.comp_tic_snap == snaps.comp_tic_snap &&
                  sout.tic_tsc_snaps.draw_tsc_snap == snaps.draw_tsc_snap &&
                  sout.tic_tsc_snaps.comp_tsc_snap == snaps.comp_tsc_snap &&
                  sout.tic_tsc_snaps.tic_snaps.size() == 2u &&
                  sout.tic_tsc_snaps.tic_snaps[1].pool_va == 0x710000ull &&
                  sout.tic_tsc_snaps.tic_snaps[1].entry_count == 2u &&
                  sout.tic_tsc_snaps.tsc_snaps.size() == 2u &&
                  sout.tic_tsc_snaps.tsc_snaps[1].pool_va == 0x720000ull,
              "tic/tsc mframe round-trip mismatch");
        CHECK(out.tic_tsc_snaps.Empty(), "legacy mframe unexpectedly had tic/tsc snaps");
    }

    // MSAA sample-count preservation + legacy padding sanitization + open_source_driver round-trip.
    {
        std::vector<gpu::PassBatch> mpasses = passes;
        mpasses[0].msaa_samples = 4u;
        gpu::MframeCaptureInput min = in;
        min.send_chunk = nullptr;
        min.chunk_user = nullptr;
        min.vertex_slices.clear();
        min.passes = &mpasses;
        min.open_source_driver = true;
        std::vector<uint8_t> mblob;
        gpu::MframeData mout;
        CHECK(gpu::CaptureMframeToBuffer(min, &mblob) && !mblob.empty(), "msaa/osdrv mframe capture failed");
        CHECK(gpu::LoadMframeFromBuffer(mblob.data(), mblob.size(), &mout), "msaa/osdrv mframe load failed");
        CHECK(mout.open_source_driver, "mframe open_source_driver=true lost on round-trip");
        CHECK(!out.open_source_driver, "mframe open_source_driver=false unexpectedly set");
        CHECK(mout.passes.size() == passes.size() && mout.passes[0].msaa_samples == 4u,
              "mframe PassBatch::msaa_samples=4 lost on round-trip (got %u)",
              mout.passes.empty() ? 0u : static_cast<unsigned>(mout.passes[0].msaa_samples));

        // Simulate a legacy capture lacking kHasMsaaSamples (bit 25) whose PassBatch padding byte was 4.
        const unsigned long long raw_sz = ZSTD_getFrameContentSize(mblob.data(), mblob.size());
        CHECK(raw_sz != ZSTD_CONTENTSIZE_ERROR && raw_sz != ZSTD_CONTENTSIZE_UNKNOWN &&
                  raw_sz >= sizeof(gpu::MframeHeader),
              "msaa legacy test zstd size invalid");
        std::vector<uint8_t> raw(static_cast<size_t>(raw_sz));
        CHECK(!ZSTD_isError(ZSTD_decompress(raw.data(), raw.size(), mblob.data(), mblob.size())),
              "msaa legacy test zstd decompress failed");
        gpu::MframeHeader lhdr{};
        std::memcpy(&lhdr, raw.data(), sizeof(lhdr));
        CHECK((lhdr.flags & (1u << 25)) != 0u, "kHasMsaaSamples flag not set in fresh capture");
        lhdr.flags &= ~(1u << 25);
        std::memcpy(raw.data(), &lhdr, sizeof(lhdr));
        std::vector<uint8_t> lblob(ZSTD_compressBound(raw.size()));
        const size_t lcsz = ZSTD_compress(lblob.data(), lblob.size(), raw.data(), raw.size(), 1);
        CHECK(!ZSTD_isError(lcsz), "msaa legacy test zstd compress failed");
        lblob.resize(lcsz);
        gpu::MframeData lout;
        CHECK(gpu::LoadMframeFromBuffer(lblob.data(), lblob.size(), &lout), "legacy msaa mframe load failed");
        CHECK(lout.passes.size() == passes.size() && lout.passes[0].msaa_samples == 1u,
              "legacy capture PassBatch padding byte not sanitized to msaa_samples=1 (got %u)",
              lout.passes.empty() ? 0u : static_cast<unsigned>(lout.passes[0].msaa_samples));
    }
}

void TestGeometryPackPreservesPatchVariables() {
    std::printf("[TEST] geometry::Pack preserves OpDecorate Patch variables...\n");
    auto encode = [](spv::Op op, uint32_t words) -> uint32_t {
        return (words << 16) | static_cast<uint32_t>(op);
    };
    // Build a synthetic SPIR-V module with per-vertex AND per-patch (OpDecorate Patch)
    // Input/Output variables so we verify Patch-decorated locations are NEVER remapped.
    std::vector<uint32_t> spv = {
        spv::MagicNumber, 0x00010500u, 0u, 20u, 0u,
    };
    auto push_loc = [&](uint32_t id, uint32_t loc) -> size_t {
        spv.push_back(encode(spv::Op::OpDecorate, 4u));
        spv.push_back(id);
        spv.push_back(static_cast<uint32_t>(spv::Decoration::Location));
        const size_t pos = spv.size();
        spv.push_back(loc);
        return pos;
    };
    auto push_patch = [&](uint32_t id) {
        spv.push_back(encode(spv::Op::OpDecorate, 3u));
        spv.push_back(id);
        spv.push_back(static_cast<uint32_t>(spv::Decoration::Patch));
    };
    auto push_var = [&](uint32_t type_id, uint32_t id, spv::StorageClass sc) {
        spv.push_back(encode(spv::Op::OpVariable, 4u));
        spv.push_back(type_id);
        spv.push_back(id);
        spv.push_back(static_cast<uint32_t>(sc));
    };

    const size_t pv_in_a = push_loc(10u, 5u);
    const size_t pv_in_b = push_loc(11u, 10u);
    push_patch(12u); // Patch BEFORE Location
    const size_t pp_in_a = push_loc(12u, 2u);
    const size_t pp_in_b = push_loc(13u, 5u);
    push_patch(13u); // Patch AFTER Location

    const size_t pv_out_a = push_loc(14u, 3u);
    const size_t pv_out_b = push_loc(15u, 9u);
    push_patch(16u);
    const size_t pp_out_a = push_loc(16u, 3u);

    push_var(2u, 10u, spv::StorageClass::Input);
    push_var(2u, 11u, spv::StorageClass::Input);
    push_var(2u, 12u, spv::StorageClass::Input);
    push_var(2u, 13u, spv::StorageClass::Input);
    push_var(3u, 14u, spv::StorageClass::Output);
    push_var(3u, 15u, spv::StorageClass::Output);
    push_var(3u, 16u, spv::StorageClass::Output);
    // Terminate header declarations with OpFunction.
    spv.push_back(encode(spv::Op::OpFunction, 5u));
    spv.push_back(1u);
    spv.push_back(19u);
    spv.push_back(0u);
    spv.push_back(4u);

    shader::geometry::VaryingState in_state{}, out_state{};
    for (uint32_t g : {2u, 5u, 10u}) in_state.Set(shader::geometry::Attribute::Generic0X + g * 4u, true);
    for (uint32_t g : {1u, 3u, 9u}) out_state.Set(shader::geometry::Attribute::Generic0X + g * 4u, true);

    shader::geometry::Pack(spv, &in_state, &out_state);

    // Per-vertex inputs/outputs must pack tightly (generic 2->0, 5->1, 10->2; generic 1->0, 3->1, 9->2).
    CHECK(spv[pv_in_a] == 1u, "expected per-vertex input loc 5 -> 1, got %u", spv[pv_in_a]);
    CHECK(spv[pv_in_b] == 2u, "expected per-vertex input loc 10 -> 2, got %u", spv[pv_in_b]);
    CHECK(spv[pv_out_a] == 1u, "expected per-vertex output loc 3 -> 1, got %u", spv[pv_out_a]);
    CHECK(spv[pv_out_b] == 2u, "expected per-vertex output loc 9 -> 2, got %u", spv[pv_out_b]);
    // Per-patch inputs/outputs must remain completely untouched regardless of decoration order.
    CHECK(spv[pp_in_a] == 2u, "expected per-patch input loc 2 preserved, got %u", spv[pp_in_a]);
    CHECK(spv[pp_in_b] == 5u, "expected per-patch input loc 5 preserved, got %u", spv[pp_in_b]);
    CHECK(spv[pp_out_a] == 3u, "expected per-patch output loc 3 preserved, got %u", spv[pp_out_a]);
    std::printf("  PASS\n");
}

void TestTegraSwizzle() {
    std::printf("[TEST] Tegra block-linear swizzle/deswizzle round-trips...\n");
    const uint32_t bpps[] = {1, 2, 4, 8, 16};
    const uint32_t bhs[] = {1, 2, 4, 8, 16};
    const uint32_t dims[][2] = {{16, 16}, {37, 29}, {128, 64}, {256, 144}};
    uint32_t cases = 0;
    for (uint32_t bpp : bpps) {
        for (uint32_t bh : bhs) {
            for (const auto& d : dims) {
                const uint32_t w = d[0], h = d[1];
                const size_t lin_sz = static_cast<size_t>(w) * h * bpp;
                const size_t swz_sz = gpu::BlockLinearSize(w, h, bpp, bh);
                std::vector<uint8_t> src(lin_sz), swz(swz_sz, 0), dst(lin_sz, 0);
                for (size_t i = 0; i < lin_sz; ++i) {
                    src[i] = static_cast<uint8_t>((i * 131u + bpp * 17u + bh) & 0xFFu);
                }
                gpu::SwizzleBlockLinear(swz.data(), src.data(), w, h, bpp, bh);
                gpu::DeswizzleBlockLinear(dst.data(), swz.data(), w, h, bpp, bh);
                CHECK(dst == src, "Swizzle round-trip failed for %ux%u bpp=%u bh=%u", w, h, bpp, bh);
                ++cases;
            }
        }
    }
    // Subrect transfer test
    const uint32_t w = 128, h = 64, bpp = 4, bh = 8;
    const size_t swz_sz = gpu::BlockLinearSize(w, h, bpp, bh);
    std::vector<uint8_t> swz(swz_sz, 0);
    std::vector<uint8_t> patch(32 * 16 * bpp);
    for (size_t i = 0; i < patch.size(); ++i) patch[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    gpu::SwizzleSubrect(swz.data(), swz.size(), patch.data(), patch.size(), bpp, w, h, 24, 12, 32, 16, bh, 32 * bpp);
    std::vector<uint8_t> out_patch(patch.size(), 0);
    gpu::UnswizzleSubrect(out_patch.data(), out_patch.size(), swz.data(), swz.size(), bpp, w, h, 24, 12, 32, 16, bh, 32 * bpp);
    CHECK(out_patch == patch, "SwizzleSubrect/UnswizzleSubrect round-trip failed");

    // Verify GOB-sequential DeswizzleBlockLinearAligned bit-exact parity vs scalar reference
    // across both Switch 2 (maxwell_gob=false) and Maxwell (maxwell_gob=true), partial tiles & gobs_x_override.
    auto ref_deswizzle = [](uint8_t* dst, const uint8_t* src, uint32_t wb, uint32_t hb, uint32_t bpb,
                            uint32_t bh, uint32_t gx_ovr, bool maxwell) {
        const uint32_t rb = wb * bpb;
        const uint32_t min_gx = (rb + 63u) / 64u;
        const uint32_t gx = (gx_ovr >= min_gx) ? gx_ovr : min_gx;
        const size_t bs = static_cast<size_t>(bh) * 512u;
        for (uint32_t y = 0; y < hb; ++y) {
            const uint32_t gy = y >> 3, igy = y & 7u, by = gy / bh, iby = gy % bh;
            const size_t base = static_cast<size_t>(by) * gx * bs + static_cast<size_t>(iby) * 512u;
            for (uint32_t x = 0; x < rb; x += 16u) {
                const uint32_t gxi = x >> 6, igx = x & 63u;
                uint32_t off = ((igx & 32u) << 3) | ((igy & 6u) << 5) | ((igx & 16u) << 1) | ((igy & 1u) << 4) | (igx & 15u);
                if (!maxwell) {
                    const uint32_t d = ((off >> 5) ^ (off >> 6)) & 1u;
                    off ^= (d << 5) ^ (d << 6);
                }
                const uint32_t take = (rb - x) < 16u ? (rb - x) : 16u;
                std::memcpy(dst + static_cast<size_t>(y) * rb + x, src + base + static_cast<size_t>(gxi) * bs + off, take);
            }
        }
    };
    const uint32_t adims[][4] = {
        {512, 512, 16, 0},  // 2048x2048 BC6H/BC7 exact clipmap layer!
        {37, 29, 16, 0},    // partial X & Y GOBs
        {19, 13, 4, 4},     // gobs_x_override > min_gx
        {65, 17, 8, 12},    // odd widths + override
    };
    for (int maxwell = 0; maxwell < 2; ++maxwell) {
        for (uint32_t bh : {1u, 2u, 4u, 8u, 16u}) {
            for (const auto& ad : adims) {
                const uint32_t wb = ad[0], hb = ad[1], bpb = ad[2], gx_ovr = ad[3];
                const uint32_t rb = wb * bpb;
                const uint32_t min_gx = (rb + 63u) / 64u;
                const uint32_t gx = (gx_ovr >= min_gx) ? gx_ovr : min_gx;
                const uint32_t bys = (((hb + 7u) / 8u) + bh - 1u) / bh;
                std::vector<uint8_t> sbuf(static_cast<size_t>(gx) * bys * bh * 512u);
                for (size_t i = 0; i < sbuf.size(); ++i) sbuf[i] = static_cast<uint8_t>((i * 73u + maxwell * 29u + bh) & 0xFFu);
                std::vector<uint8_t> got(static_cast<size_t>(wb) * hb * bpb, 0xCC);
                std::vector<uint8_t> want(static_cast<size_t>(wb) * hb * bpb, 0xDD);
                gpu::DeswizzleBlockLinearAligned(got.data(), sbuf.data(), wb, hb, bpb, bh, gx_ovr, maxwell != 0);
                ref_deswizzle(want.data(), sbuf.data(), wb, hb, bpb, bh, gx_ovr, maxwell != 0);
                CHECK(got == want, "GOB-sequential DeswizzleBlockLinearAligned mismatch wb=%u hb=%u bpb=%u bh=%u max=%d",
                      wb, hb, bpb, bh, maxwell);
                ++cases;
            }
        }
    }
    // 3D block_depth non-clobbering GOB-column transfer tests:
    // Slice-by-slice upload into 32x32x32 bd=16 (bpp=4) and 64x64x64 bd=16 (bpp=1),
    // plus non-power-of-two 21x32x21 bd=16, partial subrect RMW, and 2D bd=1 parity.
    {
        struct VolSpec { uint32_t w, h, d, bpp, bh, bd; };
        const VolSpec vols[] = {
            {32u, 32u, 32u, 4u, 1u, 16u}, // 3D LUT RGBA8 bd=16
            {64u, 64u, 64u, 1u, 1u, 16u}, // 3D blue-noise R8 bd=16
            {21u, 32u, 21u, 4u, 1u, 16u}, // NPOT 3D volume bd=16
            {32u, 16u,  8u, 2u, 1u,  8u}, // 3D half-depth volume bd=8
            {32u, 32u,  4u, 4u, 2u,  1u}, // 2D array bd=1 compatibility
        };
        constexpr size_t kGuardBytes = 4096u;
        for (int maxwell = 0; maxwell < 2; ++maxwell) {
            for (const auto& v : vols) {
                const size_t vol_sz = gpu::BlockLinearSize3D(v.w, v.h, v.d, v.bpp, v.bh, v.bd);
                const uint32_t row_bytes = v.w * v.bpp;
                const size_t slice_sz = static_cast<size_t>(row_bytes) * v.h;
                const uint32_t gobs_x = (row_bytes + 63u) / 64u;
                const uint32_t blocks_y = (v.h + v.bh * 8u - 1u) / (v.bh * 8u);
                const size_t xy_col_bytes = static_cast<size_t>(v.bh) * 512u;

                // Allocate with leading/trailing guard sentinels to catch any OOB write.
                std::vector<uint8_t> backing(kGuardBytes + vol_sz + kGuardBytes, 0xA5u);
                uint8_t* vol = backing.data() + kGuardBytes;
                std::memset(vol, 0x5Au, vol_sz);
                std::vector<uint8_t> expected_all(slice_sz * v.d, 0u);

                struct SpyIo {
                    uint8_t* base;
                    size_t vol_sz;
                    size_t xy_col_bytes;
                    uint32_t gobs_x;
                    uint32_t blocks_y;
                    uint32_t w, h, bpp, bh, bd, cur_z;
                    bool oob;
                    bool wrong_col;
                    uint32_t writes;
                    static void Read(size_t off, uint8_t* dst, size_t bytes, void* user) {
                        auto* s = static_cast<SpyIo*>(user);
                        if (bytes != s->xy_col_bytes || off + bytes > s->vol_sz) {
                            s->oob = true;
                            std::memset(dst, 0, bytes);
                            return;
                        }
                        std::memcpy(dst, s->base + off, bytes);
                    }
                    static void Write(size_t off, const uint8_t* src, size_t bytes, void* user) {
                        auto* s = static_cast<SpyIo*>(user);
                        if (bytes != s->xy_col_bytes || off + bytes > s->vol_sz) {
                            s->oob = true;
                            return;
                        }
                        bool match = false;
                        for (uint32_t by = 0; by < s->blocks_y && !match; ++by) {
                            for (uint32_t gx = 0; gx < s->gobs_x && !match; ++gx) {
                                if (gpu::BlockLinearColumnOffset3D(s->w, s->h, s->bpp, s->bh, s->bd, gx, by, s->cur_z) == off) {
                                    match = true;
                                }
                            }
                        }
                        if (!match) s->wrong_col = true;
                        std::memcpy(s->base + off, src, bytes);
                        ++s->writes;
                    }
                };

                // Upload slices out of order (even then odd) to catch any cross-slice clobbering.
                for (uint32_t pass = 0; pass < 2u; ++pass) {
                    for (uint32_t z = pass; z < v.d; z += 2u) {
                        uint8_t* src_slice = expected_all.data() + static_cast<size_t>(z) * slice_sz;
                        for (size_t i = 0; i < slice_sz; ++i) {
                            src_slice[i] = static_cast<uint8_t>((i * 53u + z * 97u + v.w * 7u + maxwell * 13u + 1u) & 0xFFu);
                        }
                        SpyIo spy{vol, vol_sz, xy_col_bytes, gobs_x, blocks_y, v.w, v.h, v.bpp, v.bh, v.bd, z, false, false, 0u};
                        size_t min_off = 0, max_end = 0;
                        gpu::SwizzleSubrect3DCols(v.w, v.h, v.d, v.bpp, 0u, 0u, z, v.w, v.h,
                                                  v.bh, v.bd, src_slice, slice_sz, row_bytes,
                                                  SpyIo::Read, SpyIo::Write, &spy, maxwell != 0,
                                                  &min_off, &max_end);
                        CHECK(!spy.oob && !spy.wrong_col,
                              "3D SwizzleSubrect3DCols touched OOB/foreign slice for %ux%ux%u bd=%u z=%u",
                              v.w, v.h, v.d, v.bd, z);
                        CHECK(spy.writes == gobs_x * blocks_y && max_end <= vol_sz && min_off < max_end,
                              "3D SwizzleSubrect3DCols col write count mismatch for %ux%ux%u bd=%u z=%u (%u != %u)",
                              v.w, v.h, v.d, v.bd, z, spy.writes, gobs_x * blocks_y);
                        ++cases;
                    }
                }

                // Verify guard sentinels untouched.
                bool guard_ok = true;
                for (size_t i = 0; i < kGuardBytes; ++i) {
                    if (backing[i] != 0xA5u || backing[kGuardBytes + vol_sz + i] != 0xA5u) {
                        guard_ok = false;
                        break;
                    }
                }
                CHECK(guard_ok, "3D SwizzleSubrect3DCols corrupted guard bytes for %ux%ux%u bd=%u",
                      v.w, v.h, v.d, v.bd);

                // Verify EVERY slice round-trips cleanly via UnswizzleSubrect3D.
                for (uint32_t z = 0; z < v.d; ++z) {
                    std::vector<uint8_t> got_slice(slice_sz, 0xCCu);
                    gpu::UnswizzleSubrect3D(got_slice.data(), got_slice.size(), vol, vol_sz,
                                            v.bpp, v.w, v.h, v.d, 0u, 0u, z, v.w, v.h,
                                            v.bh, v.bd, row_bytes, maxwell != 0);
                    const uint8_t* want_slice = expected_all.data() + static_cast<size_t>(z) * slice_sz;
                    CHECK(std::memcmp(got_slice.data(), want_slice, slice_sz) == 0,
                          "3D slice round-trip mismatch %ux%ux%u bpp=%u bh=%u bd=%u z=%u max=%d",
                          v.w, v.h, v.d, v.bpp, v.bh, v.bd, z, maxwell);
                }

                // Verify exact parity with TextureCache's DeswizzleVolumeTiles.
                gpu::TegraMipLevelInfo lvl{};
                lvl.width = v.w;
                lvl.height = v.h;
                lvl.depth = v.d;
                lvl.blocks_w = v.w;
                lvl.blocks_h = v.h;
                lvl.bh_gobs = v.bh;
                lvl.bd_gobs = v.bd;
                lvl.gobs_x = gobs_x;
                lvl.src_offset = 0u;
                lvl.src_bytes = vol_sz;
                const uint32_t total_blks = static_cast<uint32_t>(vol_sz / (xy_col_bytes * v.bd));
                std::vector<uint8_t> full_deswz(slice_sz * v.d, 0xDDu);
                gpu::DeswizzleVolumeTiles(full_deswz.data(), vol, lvl, v.bpp, 0u, total_blks, maxwell != 0);
                CHECK(full_deswz == expected_all,
                      "3D DeswizzleVolumeTiles parity failed %ux%ux%u bpp=%u bh=%u bd=%u max=%d",
                      v.w, v.h, v.d, v.bpp, v.bh, v.bd, maxwell);

                // Verify partial subrect RMW on a middle slice preserves sibling bytes & slices.
                const uint32_t mid_z = v.d / 2u;
                const uint32_t px = 3u, py = 2u, pw = std::min(7u, v.w - px), ph = std::min(6u, v.h - py);
                const uint32_t ppitch = pw * v.bpp;
                std::vector<uint8_t> patch3d(static_cast<size_t>(ppitch) * ph);
                for (size_t i = 0; i < patch3d.size(); ++i) {
                    patch3d[i] = static_cast<uint8_t>((i * 41u + 0x7Eu) & 0xFFu);
                }
                gpu::SwizzleSubrect3D(vol, vol_sz, patch3d.data(), patch3d.size(),
                                      v.bpp, v.w, v.h, v.d, px, py, mid_z, pw, ph,
                                      v.bh, v.bd, ppitch, maxwell != 0);
                for (uint32_t ry = 0; ry < ph; ++ry) {
                    std::memcpy(expected_all.data() + static_cast<size_t>(mid_z) * slice_sz +
                                    static_cast<size_t>(py + ry) * row_bytes + static_cast<size_t>(px) * v.bpp,
                                patch3d.data() + static_cast<size_t>(ry) * ppitch, ppitch);
                }
                std::vector<uint8_t> after_rmw(slice_sz * v.d, 0xEEu);
                gpu::DeswizzleVolumeTiles(after_rmw.data(), vol, lvl, v.bpp, 0u, total_blks, maxwell != 0);
                CHECK(after_rmw == expected_all,
                      "3D partial subrect RMW clobbered sibling bytes %ux%ux%u bpp=%u bd=%u max=%d",
                      v.w, v.h, v.d, v.bpp, v.bd, maxwell);

                // Verify OOB dst_z == v.d performs zero writes.
                SpyIo oob_spy{vol, vol_sz, xy_col_bytes, gobs_x, blocks_y, v.w, v.h, v.bpp, v.bh, v.bd, v.d, false, false, 0u};
                gpu::SwizzleSubrect3DCols(v.w, v.h, v.d, v.bpp, 0u, 0u, v.d, v.w, v.h,
                                          v.bh, v.bd, patch3d.data(), patch3d.size(), ppitch,
                                          SpyIo::Read, SpyIo::Write, &oob_spy, maxwell != 0);
                CHECK(oob_spy.writes == 0u && !oob_spy.oob,
                      "3D SwizzleSubrect3DCols wrote OOB when dst_z == depth");
            }
        }
        // Verify 2D bd=1 compatibility with BlockLinearSize.
        CHECK(gpu::BlockLinearSize3D(128u, 64u, 1u, 4u, 8u, 1u) == gpu::BlockLinearSize(128u, 64u, 4u, 8u),
              "BlockLinearSize3D 2D bd=1 mismatch");
        std::vector<uint8_t> lin2d(128u * 64u * 4u), swz2d_a(gpu::BlockLinearSize(128u, 64u, 4u, 8u), 0u),
            swz2d_b(swz2d_a.size(), 0u);
        for (size_t i = 0; i < lin2d.size(); ++i) lin2d[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);
        gpu::SwizzleSubrect(swz2d_a.data(), swz2d_a.size(), lin2d.data(), lin2d.size(),
                            4u, 128u, 64u, 0u, 0u, 128u, 64u, 8u, 128u * 4u, false);
        gpu::SwizzleSubrect3D(swz2d_b.data(), swz2d_b.size(), lin2d.data(), lin2d.size(),
                              4u, 128u, 64u, 1u, 0u, 0u, 0u, 128u, 64u, 8u, 1u, 128u * 4u, false);
        CHECK(swz2d_a == swz2d_b, "SwizzleSubrect3D 2D bd=1 mismatch vs SwizzleSubrect");
    }
    std::printf("  PASS (%u block-linear + subrect + aligned + 3D cases)\n", cases + 1u);
}

void TestSpirvBuilderValidation() {
    std::printf("[TEST] SpirvBuilder + SPIRV-Tools validation...\n");
    shader::SpirvBuilder b;
    const uint32_t t_void = b.TypeVoid();
    const uint32_t t_fn = b.TypeFunction(t_void);
    const uint32_t fn = b.BeginMain(t_void, t_fn);
    b.SetEntryPoint(shader::SpirvBuilder::ExecFragment, fn, "main", {});
    b.SetOriginUpperLeft(fn);
    b.EndMain();
    const auto words = b.Finalize();
    std::string err;
    CHECK(ValidateSpirv(words, &err), "SpirvBuilder emitted invalid SPIR-V: %s", err.c_str());
    {
        std::vector<uint32_t> hash_spv(gpu::kSsboBlockHashSpv, gpu::kSsboBlockHashSpv + gpu::kSsboBlockHashSpvWordCount);
        std::string herr;
        CHECK(ValidateSpirv(hash_spv, &herr), "kSsboBlockHashSpv failed spirv-val: %s", herr.c_str());
    }

    // Regression test: NVN2 uniform-register base global load LDG.E.64.CONSTANT R4, [UR4 + 0x70]
    // (Ra == RZ == 0xff, words[2] = 0x0c1e8b00) must never be mis-canonicalized as desc[UR4][RZ.64].
    {
        constexpr size_t kMiniArena = 0x20000000ull; // 512 MiB sparse host slice
        void* fm_raw = mmap(nullptr, kMiniArena, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        CHECK(fm_raw != MAP_FAILED, "mmap 512 MiB test arena failed");
        if (fm_raw != MAP_FAILED) {
            auto* fm = static_cast<uint8_t*>(fm_raw);
            constexpr uint64_t kCsVa = 0x10000000ull;
            const uint32_t cs_insns[3][4] = {
                {0xff047ab9u, (2u << 22), 0x00000a00u, 0x000fe200u},  // ULDC.64 UR4, c[0x2][0x0]
                {0xff047981u, 0x00007004u, 0x0c1e8b00u, 0x000ea800u}, // LDG.E.64.CONSTANT R4, [UR4 + 0x70]
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000ea000u}, // EXIT
            };
            std::memcpy(fm + kCsVa, cs_insns, sizeof(cs_insns));
            uint64_t cbuf2[4] = {0x10100000ull, 0ull, 0ull, 0ull};
            auto trans = [](uint64_t gva, void*) -> uint64_t {
                return (gva >= 0x10000000ull && gva < 0x18000000ull) ? gva : 0ull;
            };
            for (int mode = 0; mode < 2; ++mode) {
                shader::ShaderEnvContext env{};
                env.fastmem_base = fm;
                env.translate_va = trans;
                env.workgroup_size[0] = 32u;
                env.workgroup_size[1] = 1u;
                env.workgroup_size[2] = 1u;
                env.cbuf_ptrs[0][2] = reinterpret_cast<const uint8_t*>(cbuf2);
                env.cbuf_sizes[0][2] = sizeof(cbuf2);
                env.is_proprietary_driver = (mode == 0);
                const auto out = shader::CompileSwitch2ComputeToSpirv(fm, kCsVa, kCsVa, &env);
                CHECK(out.ok, "LDG [UR4+0x70] lower failed (prop=%d): %s", mode == 0 ? 1 : 0, out.error);
                std::string spv_err;
                if (out.ok) {
                    CHECK(ValidateSpirv(out.spirv, &spv_err),
                          "LDG [UR4+0x70] invalid SPIR-V (prop=%d): %s", mode == 0 ? 1 : 0, spv_err.c_str());
                }
            }
            munmap(fm_raw, kMiniArena);
        }
    }

    // Regression test: Fragment shaders loading 64-bit NVN2 root-table GPU pointers from
    // c[0x18][0x08] / c[0x18][0x18] (aliased to bank 17) and dereferencing them via LDG.E.*
    // must NEVER be misclassified as RenderAreaLayout blit shaders.
    {
        constexpr size_t kMiniArena = 0x20000000ull;
        void* fm_raw = mmap(nullptr, kMiniArena, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        CHECK(fm_raw != MAP_FAILED, "mmap 512 MiB root-table test arena failed");
        if (fm_raw != MAP_FAILED) {
            auto* fm = static_cast<uint8_t*>(fm_raw);
            constexpr uint64_t kVsVa = 0x10000000ull;
            constexpr uint64_t kFsVa = 0x10001000ull;
            uint32_t vs_hdr[32]{};
            vs_hdr[0] = (1u << 10) | 1u; // stage=1 (VertexB), SPH type=1
            const uint32_t vs_exit[1][4] = {
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000ea000u}, // EXIT
            };
            std::memcpy(fm + kVsVa, vs_hdr, sizeof(vs_hdr));
            std::memcpy(fm + kVsVa + 128, vs_exit, sizeof(vs_exit));
            uint32_t fs_hdr[32]{};
            fs_hdr[0] = (5u << 10) | 1u; // stage=5 (Fragment), SPH type=1
            fs_hdr[18] = 0xFu;           // RT0 RGBA color output enabled so R0 load stays live
            // Variant A: ULDC.64 UR4, c[0x18][0x08] + LDG.E.64 R0, [UR4 + RZ + 0x40] + EXIT
            const uint32_t fs_a[3][4] = {
                {0x00047ab9u, 0x06000200u, 0x00000a00u, 0x040fc400u},
                {0xff007981u, 0x00004004u, 0x0c1eab00u, 0x000ea800u},
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000ea000u},
            };
            // Variant B: ULDC.64 UR4, c[0x18][0x18] + LDG.E.U32 R0, [UR4 + RZ + 0x10] + EXIT
            const uint32_t fs_b[3][4] = {
                {0x00047ab9u, 0x06000600u, 0x00000a00u, 0x000fe400u},
                {0xff007981u, 0x00001004u, 0x0c1ea900u, 0x000ea400u},
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000ea000u},
            };
            uint64_t root_cb[8] = {
                0x10100000ull, 0x10110000ull, 0x10120000ull, 0x10130000ull,
                0x10140000ull, 0x10150000ull, 0x10160000ull, 0x10170000ull,
            };
            auto trans = [](uint64_t gva, void*) -> uint64_t {
                return (gva >= 0x10000000ull && gva < 0x18000000ull) ? gva : 0ull;
            };
            const uint32_t (*variants[2])[4] = {fs_a, fs_b};
            for (int v = 0; v < 2; ++v) {
                std::memset(fm + kFsVa, 0, 256);
                std::memcpy(fm + kFsVa, fs_hdr, sizeof(fs_hdr));
                std::memcpy(fm + kFsVa + 128, variants[v], 3 * 16);
                shader::ShaderEnvContext env{};
                env.fastmem_base = fm;
                env.translate_va = trans;
                env.is_proprietary_driver = true;
                env.cbuf_ptrs[1][17] = reinterpret_cast<const uint8_t*>(root_cb);
                env.cbuf_sizes[1][17] = sizeof(root_cb);
                const auto out = shader::CompileSwitch2GraphicsPairToSpirv(fm, kVsVa, kVsVa, kFsVa, kFsVa, &env);
                CHECK(out.ok, "FS root-table c[0x18] LDG variant %d failed: %s", v, out.error);
                if (out.ok) {
                    CHECK(!out.uses_render_area, "FS root-table c[0x18] variant %d misclassified as blit", v);
                    bool has_cb17_ssbo = false;
                    for (const auto& b : out.bindings) {
                        if (b.type == 1u && b.cbuf_index == 17u) has_cb17_ssbo = true;
                    }
                    CHECK(has_cb17_ssbo, "FS root-table c[0x18] variant %d missing cbuf 17 SSBO binding", v);
                    std::string spv_err;
                    CHECK(ValidateSpirv(out.fs_spirv, &spv_err),
                          "FS root-table c[0x18] variant %d invalid SPIR-V: %s", v, spv_err.c_str());
                }
            }
            munmap(fm_raw, kMiniArena);
        }
    }
    // Regression test: Fragment shaders reading c[0x18][0x0] via IMAD.MOV + integer bitmask
    // (LOP3.LUT) must NOT be misclassified as RenderAreaLayout blit shaders, while float
    // RenderAreaLayout blits and Fragment IADD3 dither-bias reads at 0x10/0x14/0x18 remain classified.
    {
        constexpr size_t kMiniArena = 0x20000000ull;
        void* fm_raw = mmap(nullptr, kMiniArena, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        CHECK(fm_raw != MAP_FAILED, "mmap 512 MiB blit-classifier test arena failed");
        if (fm_raw != MAP_FAILED) {
            auto* fm = static_cast<uint8_t*>(fm_raw);
            constexpr uint64_t kVsVa = 0x10000000ull;
            constexpr uint64_t kFsVa = 0x10001000ull;
            auto put_bits = [](uint32_t w[4], unsigned pos, unsigned len, uint32_t val) {
                const uint32_t mask = (len == 32u) ? 0xFFFFFFFFu : ((1u << len) - 1u);
                val &= mask;
                const unsigned idx = pos / 32u, sh = pos % 32u;
                w[idx] |= (val << sh);
                if (sh + len > 32u) w[idx + 1u] |= (val >> (32u - sh));
            };
            auto mk_insn = [&](uint32_t opc, uint32_t guard, uint32_t dst, uint32_t a) {
                struct Insn { uint32_t w[4]{}; } r{};
                put_bits(r.w, 0, 12, opc);
                put_bits(r.w, 12, 4, guard);
                put_bits(r.w, 16, 8, dst);
                put_bits(r.w, 24, 8, a);
                return r;
            };
            uint32_t vs_hdr[32]{};
            vs_hdr[0] = (1u << 10) | 1u;
            const uint32_t vs_exit[4] = {0x0000794du, 0x00000000u, 0x03800000u, 0x000ea000u};
            std::memcpy(fm + kVsVa, vs_hdr, sizeof(vs_hdr));
            std::memcpy(fm + kVsVa + 128, vs_exit, sizeof(vs_exit));

            uint32_t fs_hdr[32]{};
            fs_hdr[0] = (5u << 10) | 1u;
            fs_hdr[18] = 0xFu; // RT0 RGBA out
            uint32_t root_cb[16] = {6u, 0u, 0u, 0u, 0x3a088889u, 0x3a888889u, 0u, 0u};
            auto trans = [](uint64_t gva, void*) -> uint64_t {
                return (gva >= 0x10000000ull && gva < 0x18000000ull) ? gva : 0ull;
            };

            // Case 0: IMAD.MOV R8, RZ, RZ, c[0x18][0x0] + LOP3.LUT R0, R8, 6, RZ, 0xc0 + EXIT (MUST NOT be blit!)
            auto i_imad_mov = mk_insn(0x624u, 7u, 8u, 255u);
            put_bits(i_imad_mov.w, 38, 16, 0x0u);
            put_bits(i_imad_mov.w, 54, 5, 24u);
            put_bits(i_imad_mov.w, 64, 8, 255u);
            auto i_lop3 = mk_insn(0x812u, 7u, 0u, 8u);
            i_lop3.w[1] = 6u;
            put_bits(i_lop3.w, 64, 8, 255u);
            put_bits(i_lop3.w, 72, 8, 0xc0u);
            put_bits(i_lop3.w, 81, 3, 7u);
            put_bits(i_lop3.w, 87, 4, 7u);
            const uint32_t exit_w[4] = {0x0000794du, 0x00000000u, 0x03800000u, 0x000ea000u};
            {
                std::memset(fm + kFsVa, 0, 256);
                std::memcpy(fm + kFsVa, fs_hdr, sizeof(fs_hdr));
                std::memcpy(fm + kFsVa + 128, i_imad_mov.w, 16);
                std::memcpy(fm + kFsVa + 144, i_lop3.w, 16);
                std::memcpy(fm + kFsVa + 160, exit_w, 16);
                shader::ShaderEnvContext env{};
                env.fastmem_base = fm;
                env.translate_va = trans;
                env.is_proprietary_driver = true;
                env.cbuf_ptrs[1][17] = reinterpret_cast<const uint8_t*>(root_cb);
                env.cbuf_sizes[1][17] = sizeof(root_cb);
                const auto out = shader::CompileSwitch2GraphicsPairToSpirv(fm, kVsVa, kVsVa, kFsVa, kFsVa, &env);
                CHECK(out.ok, "FS root-table IMAD.MOV+LOP3 failed: %s", out.error);
                if (out.ok) {
                    CHECK(!out.uses_render_area, "FS root-table IMAD.MOV+LOP3 misclassified as RenderAreaLayout blit");
                    bool has_cb17_ubo = false;
                    for (const auto& b : out.bindings) {
                        if (b.type == 0u && b.cbuf_index == 17u) has_cb17_ubo = true;
                    }
                    CHECK(has_cb17_ubo, "FS root-table IMAD.MOV+LOP3 missing cbuf 17 UBO binding");
                    std::string spv_err;
                    CHECK(ValidateSpirv(out.fs_spirv, &spv_err),
                          "FS root-table IMAD.MOV+LOP3 invalid SPIR-V: %s", spv_err.c_str());
                }
            }

            // Case 1: Float blit FMUL R0, R0, c[0x18][0x0] + EXIT (MUST remain RenderAreaLayout blit!)
            auto i_fmul = mk_insn(0xa20u, 7u, 0u, 0u);
            put_bits(i_fmul.w, 38, 16, 0x0u);
            put_bits(i_fmul.w, 54, 5, 24u);
            {
                std::memset(fm + kFsVa, 0, 256);
                std::memcpy(fm + kFsVa, fs_hdr, sizeof(fs_hdr));
                std::memcpy(fm + kFsVa + 128, i_fmul.w, 16);
                std::memcpy(fm + kFsVa + 144, exit_w, 16);
                shader::ShaderEnvContext env{};
                env.fastmem_base = fm;
                env.translate_va = trans;
                env.is_proprietary_driver = true;
                env.cbuf_ptrs[1][17] = reinterpret_cast<const uint8_t*>(root_cb);
                env.cbuf_sizes[1][17] = sizeof(root_cb);
                const auto out = shader::CompileSwitch2GraphicsPairToSpirv(fm, kVsVa, kVsVa, kFsVa, kFsVa, &env);
                CHECK(out.ok, "FS float blit FMUL failed: %s", out.error);
                if (out.ok) {
                    CHECK(out.uses_render_area, "FS float blit FMUL lost uses_render_area");
                    std::string spv_err;
                    CHECK(ValidateSpirv(out.fs_spirv, &spv_err),
                          "FS float blit FMUL invalid SPIR-V: %s", spv_err.c_str());
                }
            }

            // Case 2: Fragment IADD3 dither-bias read at c[0x18][0x10] alongside float blit FMUL (MUST remain blit!)
            auto i_iadd3 = mk_insn(0x610u, 7u, 1u, 0u);
            put_bits(i_iadd3.w, 38, 16, 0x10u);
            put_bits(i_iadd3.w, 54, 5, 24u);
            put_bits(i_iadd3.w, 64, 8, 255u);
            put_bits(i_iadd3.w, 77, 4, 7u);
            put_bits(i_iadd3.w, 81, 3, 7u);
            put_bits(i_iadd3.w, 84, 3, 7u);
            put_bits(i_iadd3.w, 87, 4, 7u);
            {
                std::memset(fm + kFsVa, 0, 256);
                std::memcpy(fm + kFsVa, fs_hdr, sizeof(fs_hdr));
                std::memcpy(fm + kFsVa + 128, i_fmul.w, 16);
                std::memcpy(fm + kFsVa + 144, i_iadd3.w, 16);
                std::memcpy(fm + kFsVa + 160, exit_w, 16);
                shader::ShaderEnvContext env{};
                env.fastmem_base = fm;
                env.translate_va = trans;
                env.is_proprietary_driver = true;
                env.cbuf_ptrs[1][17] = reinterpret_cast<const uint8_t*>(root_cb);
                env.cbuf_sizes[1][17] = sizeof(root_cb);
                const auto out = shader::CompileSwitch2GraphicsPairToSpirv(fm, kVsVa, kVsVa, kFsVa, kFsVa, &env);
                CHECK(out.ok, "FS dither IADD3 failed: %s", out.error);
                if (out.ok) {
                    CHECK(out.uses_render_area, "FS dither IADD3 at c[0x18][0x10] lost uses_render_area");
                    std::string spv_err;
                    CHECK(ValidateSpirv(out.fs_spirv, &spv_err),
                          "FS dither IADD3 invalid SPIR-V: %s", spv_err.c_str());
                }
            }

            // Regression test: IR-detected compute BatchTransferSpec (positive & perturbed-negative).
            {
                constexpr uint64_t kCsVa = 0x10002000ull;
                std::vector<uint32_t> code;
                auto emit = [&](const auto& insn) {
                    for (int k = 0; k < 4; ++k) code.push_back(insn.w[k]);
                };
                auto emit_s2r = [&](uint32_t dst, uint32_t sr) {
                    auto x = mk_insn(0x919u, 7u, dst, 0u);
                    put_bits(x.w, 72, 8, sr);
                    emit(x);
                };
                auto emit_imul_imm = [&](uint32_t dst, uint32_t a, uint32_t imm) {
                    auto x = mk_insn(0x824u, 7u, dst, a);
                    x.w[1] = imm;
                    put_bits(x.w, 64, 8, 255u);
                    put_bits(x.w, 81, 3, 7u);
                    put_bits(x.w, 87, 4, 7u);
                    emit(x);
                };
                auto emit_imad_wide_imm = [&](uint32_t dst, uint32_t a, uint32_t imm, uint32_t c_lo) {
                    auto x = mk_insn(0x825u, 7u, dst, a);
                    x.w[1] = imm;
                    put_bits(x.w, 64, 8, c_lo);
                    put_bits(x.w, 81, 3, 7u);
                    put_bits(x.w, 87, 4, 7u);
                    emit(x);
                };
                auto emit_ldc = [&](uint32_t dst, uint32_t a, uint32_t bank, uint32_t off, uint32_t kind) {
                    auto x = mk_insn(0xb82u, 7u, dst, a);
                    put_bits(x.w, 38, 16, off);
                    put_bits(x.w, 54, 5, bank);
                    put_bits(x.w, 73, 3, kind);
                    emit(x);
                };
                auto emit_lop3_imm = [&](uint32_t dst, uint32_t a, uint32_t imm, uint32_t lut, uint32_t p_dst) {
                    auto x = mk_insn(0x812u, 7u, dst, a);
                    x.w[1] = imm;
                    put_bits(x.w, 64, 8, 255u);
                    put_bits(x.w, 72, 8, lut);
                    put_bits(x.w, 80, 1, 1u); // AND with PT (7) -> exact Test(result)
                    put_bits(x.w, 81, 3, p_dst);
                    put_bits(x.w, 87, 4, 7u);
                    emit(x);
                };
                auto emit_isetp_lt = [&](uint32_t p_dst, uint32_t a, uint32_t b) {
                    auto x = mk_insn(0x20cu, 7u, 0u, a);
                    put_bits(x.w, 32, 8, b);
                    put_bits(x.w, 68, 4, 7u);
                    put_bits(x.w, 74, 2, 0u); // AND
                    put_bits(x.w, 76, 3, 1u); // LT
                    put_bits(x.w, 81, 3, p_dst);
                    put_bits(x.w, 84, 3, 7u);
                    put_bits(x.w, 87, 4, 7u);
                    emit(x);
                };
                auto emit_sel = [&](uint32_t dst, uint32_t a, uint32_t b, uint32_t pred) {
                    auto x = mk_insn(0x207u, 7u, dst, a);
                    put_bits(x.w, 32, 8, b);
                    put_bits(x.w, 87, 4, pred);
                    emit(x);
                };
                auto emit_ldg = [&](uint32_t guard, uint32_t dst, uint32_t a, uint32_t kind) {
                    auto x = mk_insn(0x381u, guard, dst, a);
                    put_bits(x.w, 64, 4, 7u);
                    put_bits(x.w, 73, 3, kind);
                    emit(x);
                };
                auto emit_stg = [&](uint32_t guard, uint32_t a, uint32_t b, uint32_t kind, uint32_t off) {
                    auto x = mk_insn(0x386u, guard, 0u, a);
                    put_bits(x.w, 32, 8, b);
                    put_bits(x.w, 40, 24, off);
                    put_bits(x.w, 73, 3, kind);
                    emit(x);
                };
                auto emit_iadd_imm = [&](uint32_t dst, uint32_t a, uint32_t imm) {
                    auto x = mk_insn(0x810u, 7u, dst, a);
                    x.w[1] = imm;
                    put_bits(x.w, 64, 8, 255u);
                    put_bits(x.w, 77, 4, 7u);
                    put_bits(x.w, 81, 3, 7u);
                    put_bits(x.w, 84, 3, 7u);
                    put_bits(x.w, 87, 4, 7u);
                    emit(x);
                };

                auto build_bt_cs = [&](bool perturb_store) {
                    code.clear();
                    emit_s2r(0u, 0x25u);               // R0 = wg.x
                    emit_s2r(1u, 0x21u);               // R1 = lid.x
                    emit_imul_imm(2u, 0u, 32u);        // R2 = wg.x * 32
                    emit_ldc(4u, 2u, 3u, 0u, 5u);      // R4:R5 = dst64 @ c[3][R2+0]
                    emit_ldc(6u, 2u, 3u, 8u, 5u);      // R6:R7 = src64 @ c[3][R2+8]
                    emit_ldc(8u, 2u, 3u, 16u, 4u);     // R8 = count @ c[3][R2+16]
                    emit_ldc(9u, 2u, 3u, 20u, 4u);     // R9 = op @ c[3][R2+20]
                    emit_lop3_imm(255u, 9u, 1u, 0xc0u, 0u);  // P0 = (op & 1) != 0 (vec16)
                    emit_lop3_imm(255u, 9u, 2u, 0xc0u, 1u);  // P1 = (op & 2) != 0 (fill)
                    emit_lop3_imm(255u, 9u, 0x30u, 0xc0u, 2u); // P2 = (op & 0x30) != 0 (tail)
                    emit_isetp_lt(3u, 1u, 8u);         // P3 = lid.x < count
                    // 16B path (P0): dst + lid*16, src + lid*16
                    emit_imad_wide_imm(10u, 1u, 16u, 4u);
                    emit_imad_wide_imm(12u, 1u, 16u, 6u);
                    emit_ldg(7u, 16u, 12u, 4u);        // R16 = load(src + lid*16)
                    if (perturb_store) emit_iadd_imm(16u, 16u, 1u);
                    emit_sel(16u, 6u, 16u, 1u);        // R16 = P1 ? src_lo : R16
                    emit_stg(3u, 10u, 16u, 4u, 12u);   // store @ dst+lid*16+12 (vec16 width marker)
                    // 4B path: dst + lid*4, src + lid*4
                    emit_imad_wide_imm(14u, 1u, 4u, 4u);
                    emit_imad_wide_imm(18u, 1u, 4u, 6u);
                    emit_ldg(7u, 20u, 18u, 4u);
                    emit_sel(20u, 6u, 20u, 1u);
                    emit_stg(2u, 14u, 20u, 4u, 0u);    // guarded by P2 so op&0x30 stays live
                    const uint32_t cs_exit[4] = {0x0000794du, 0x00000000u, 0x03800000u, 0x000ea000u};
                    for (int k = 0; k < 4; ++k) code.push_back(cs_exit[k]);
                };

                for (int neg = 0; neg < 2; ++neg) {
                    build_bt_cs(neg == 1);
                    std::memset(fm + kCsVa, 0, 1024);
                    std::memcpy(fm + kCsVa, code.data(), code.size() * 4u);
                    shader::ShaderEnvContext env{};
                    env.fastmem_base = fm;
                    env.translate_va = trans;
                    env.workgroup_size[0] = 128u;
                    env.workgroup_size[1] = 1u;
                    env.workgroup_size[2] = 1u;
                    env.is_proprietary_driver = true;
                    const auto out = shader::CompileSwitch2ComputeToSpirv(fm, kCsVa, kCsVa, &env);
                    CHECK(out.ok, "BatchTransfer synthetic CS (neg=%d) failed: %s", neg, out.error);
                    if (out.ok) {
                        std::string spv_err;
                        CHECK(ValidateSpirv(out.spirv, &spv_err),
                              "BatchTransfer synthetic CS (neg=%d) invalid SPIR-V: %s", neg, spv_err.c_str());
                        if (neg == 0) {
                            CHECK(out.batch_transfer.valid, "BatchTransfer synthetic CS was not detected");
                            CHECK(out.batch_transfer.base_cbuf == 3u && out.batch_transfer.overflow_cbuf == 0xFFu &&
                                  out.batch_transfer.stride_bytes == 32u &&
                                  out.batch_transfer.dst_offset == 0u && out.batch_transfer.src_offset == 8u &&
                                  out.batch_transfer.count_offset == 16u && out.batch_transfer.op_offset == 20u &&
                                  out.batch_transfer.vec_bit == 0u && out.batch_transfer.fill_bit == 1u &&
                                  out.batch_transfer.tail_mask == 0x30u && out.batch_transfer.tail_shift == 4u,
                                  "BatchTransfer synthetic CS field mismatch: base=%u ovf=%u stride=%u dst=%u src=%u cnt=%u op=%u vec=%u fill=%u tail=0x%x sh=%u",
                                  out.batch_transfer.base_cbuf, out.batch_transfer.overflow_cbuf,
                                  out.batch_transfer.stride_bytes,
                                  out.batch_transfer.dst_offset, out.batch_transfer.src_offset,
                                  out.batch_transfer.count_offset, out.batch_transfer.op_offset,
                                  out.batch_transfer.vec_bit, out.batch_transfer.fill_bit,
                                  out.batch_transfer.tail_mask, out.batch_transfer.tail_shift);
                        } else {
                            CHECK(!out.batch_transfer.valid,
                                  "Perturbed BatchTransfer synthetic CS was falsely detected as pure copy/fill");
                        }
                    }
                }
            }
            munmap(fm_raw, kMiniArena);
        }
    }
    std::printf("  PASS (%zu SPIR-V words + SM86 LDG [UR4+0x70] & root-table c[0x18] & BatchTransfer regressions validated cleanly)\n", words.size());
}

void TestMframeShaderSweep(const char* mframe_path) {
    std::printf("[TEST] .mframe shader sweep & spirv-val on %s...\n", mframe_path);
    gpu::MframeData mf;
    CHECK(gpu::LoadMframeFromFile(mframe_path, &mf), "Failed to load %s", mframe_path);
    CHECK(!mf.draws.empty(), "No draws to validate");
    if (mf.draws.empty()) return;

    // Sparse fastmem arena on Linux host (0 RAM touched for unmapped pages!)
    constexpr size_t kArenaSize = 0x4000000000ull; // 256 GiB virtual reservation
    void* fm_raw = mmap(nullptr, kArenaSize, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(fm_raw != MAP_FAILED, "mmap 256 GiB sparse arena failed");
    if (fm_raw == MAP_FAILED) return;
    auto* fastmem = static_cast<uint8_t*>(fm_raw);

    for (const auto& pg : mf.pages) {
        if (pg.cpu_va >= 0x100000ull && pg.cpu_va + 4096ull < kArenaSize) {
            std::memcpy(fastmem + pg.cpu_va, pg.data, 4096u);
        }
    }
    gpu::GmmuTable gmmu;
    for (const auto& m : mf.gmmu_maps) gmmu.AddMap(m, false);
    gmmu.BumpTlbEpoch();

    auto translate_cb = [](uint64_t gva, void* u) -> uint64_t {
        return static_cast<gpu::GmmuTable*>(u)->TranslateMapped(gva);
    };

    // Compile and SPIR-V validate unique (vs, fs) pairs from the captured frame!
    std::unordered_set<uint64_t> seen_pairs;
    uint32_t tested = 0, compiled_ok = 0, spv_ok = 0, spv_fail = 0;
    for (size_t di = 0; di < mf.draws.size() && tested < 64u; ++di) {
        const auto& d = mf.draws[di];
        if (d.vs_gpu_va == 0 || d.fs_gpu_va == 0) continue;
        const uint64_t key = (d.vs_gpu_va * 0x9e3779b97f4a7c15ull) ^ d.fs_gpu_va;
        if (!seen_pairs.insert(key).second) continue;

        const uint64_t vs_cpu = gmmu.TranslateMapped(d.vs_gpu_va);
        const uint64_t fs_cpu = gmmu.TranslateMapped(d.fs_gpu_va);
        if (vs_cpu < 0x100000ull || fs_cpu < 0x100000ull) continue;

        ++tested;
        shader::ShaderEnvContext env{};
        env.fastmem_base = fastmem;
        env.translate_va = translate_cb;
        env.translate_user = &gmmu;
        env.topology = d.topology;
        env.depth_zero_to_one = (d.draw_flags & (1u << 10)) != 0;
        env.y_negate = (d.draw_flags & (1u << 31)) != 0;
        uint64_t gs_va = 0;
        if (di < mf.draw_res.size()) {
            const auto& dr = mf.draw_res[di];
            env.f2i_nan_indefinite = dr.f2i_nan_indefinite;
            const uint64_t tic_cpu = dr.tic_pool_va ? gmmu.TranslateMapped(dr.tic_pool_va) : 0ull;
            if (tic_cpu >= 0x100000ull) env.tic_pool_ptr = fastmem + tic_cpu;
            env.has_vtx_attribs = true;
            std::memcpy(env.vtx_attrib_regs, dr.State().vtx_attrib_regs, sizeof(env.vtx_attrib_regs));
            if (dr.is_mesh_draw) {
                const auto& mi = dr.Mesh();
                std::memcpy(env.mesh_regs, mi.mesh_regs, sizeof(env.mesh_regs));
                const auto hdr = gmmu.TranslateMapped(mi.mesh_prim_hdr_va);
                if (hdr >= 0x100000ull && hdr <= kArenaSize - 80) env.mesh_prim_hdr_ptr = fastmem + hdr;
                const auto bundle = shader::CompileSwitch2MeshBundleToSpirv(
                    fastmem, dr.mesh_has_task ? gmmu.TranslateMapped(mi.task_gpu_va) : 0,
                    mi.task_gpu_va, gmmu.TranslateMapped(mi.mesh_gpu_va), mi.mesh_gpu_va,
                    fs_cpu, d.fs_gpu_va, &env);
                if (!bundle.ok) {
                    std::fprintf(stderr, "  mesh compile failed: %s\n", bundle.error);
                    continue;
                }
                ++compiled_ok;
                bool valid = true;
                for (auto* stage : {&bundle.task_cs_spirv, &bundle.dist_cs_spirv, &bundle.mesh_cs_spirv,
                                    &bundle.emul_vs_spirv, &bundle.fs_spirv}) {
                    std::string error;
                    if (!stage->empty() && !ValidateSpirv(*stage, &error)) {
                        std::fprintf(stderr, "  mesh validation failed: %s\n", error.c_str());
                        valid = false;
                    }
                }
                if (valid) ++spv_ok;
                else ++spv_fail;
                continue;
            }
            gs_va = dr.gs_gpu_va;
            if (dr.hle_bv_off != UINT32_MAX || dr.hle_bi_off != UINT32_MAX) {
                env.has_hle_draw_params = true;
                env.hle_cb_bank = dr.hle_cb_bank;
                env.hle_bv_off = dr.hle_bv_off;
                env.hle_bi_off = dr.hle_bi_off;
            }
        }

        const auto pair = shader::CompileSwitch2GraphicsPairToSpirv(
            fastmem, vs_cpu, d.vs_gpu_va, fs_cpu, d.fs_gpu_va, &env, gs_va ? gmmu.TranslateMapped(gs_va) : 0, gs_va);
        if (!pair.ok) {
            if (tested - compiled_ok <= 5u) std::fprintf(stderr, "  compile failed: %s\n", pair.error);
            continue;
        }
        ++compiled_ok;
        std::string verr, ferr;
        const bool vok = ValidateSpirv(pair.vs_spirv, &verr);
        const bool fok = ValidateSpirv(pair.fs_spirv, &ferr);
        if (vok && fok && (pair.gs_spirv.empty() || ValidateSpirv(pair.gs_spirv, &verr))) {
            ++spv_ok;
        } else {
            ++spv_fail;
            if (spv_fail <= 5u) {
                std::fprintf(stderr, "  spirv-val FAIL vs=0x%llx(ok=%d) fs=0x%llx(ok=%d): %s %s\n",
                             static_cast<unsigned long long>(d.vs_gpu_va), vok ? 1 : 0,
                             static_cast<unsigned long long>(d.fs_gpu_va), fok ? 1 : 0,
                             verr.c_str(), ferr.c_str());
            }
        }
    }
    munmap(fm_raw, kArenaSize);
    std::printf("  RESULT: %u unique pairs tested, %u compiled, %u spirv-val PASS, %u spirv-val FAIL\n",
                tested, compiled_ok, spv_ok, spv_fail);
    CHECK(spv_fail == 0u, "%u invalid shader pairs", spv_fail);
    CHECK(compiled_ok == tested, "%u shader pairs failed to compile", tested - compiled_ok);
    CHECK(compiled_ok > 0u, "Expected >0 shaders compiled from .mframe");
}

} // namespace

void TestNupArchiveAndRomFs() {
    std::printf("[TEST 5] NupArchive (raw + zstd) & VirtualRomFs::MountNup...\n");

    char tmp_path[96];
    std::snprintf(tmp_path, sizeof(tmp_path), "/tmp/mariachii_%ld_synth.nup", static_cast<long>(getpid()));
    // Build a valid minimal NUP v1 with 1 standalone update package:
    //   dir 0: "" (root), dir 1: "exefs", dir 2: "romfs", dir 3: "menu"
    //   file 0: "main" (raw, dummy bytes)
    //   file 1: "main.npdm" (zstd, valid META + ACI0 with synthetic program ID)
    //   file 2: "Wheel.png" (raw, inside romfs/)
    //   file 3: "Banner.jpg" (zstd, inside romfs/menu/)
    std::vector<uint8_t> npdm(0x98, 0);
    std::memcpy(npdm.data(), "META", 4);
    npdm[0x0E] = 44;
    const uint32_t aci_off = 0x80, aci_sz = 0x18;
    std::memcpy(npdm.data() + 0x70, &aci_off, 4);
    std::memcpy(npdm.data() + 0x74, &aci_sz, 4);
    std::memcpy(npdm.data() + 0x80, "ACI0", 4);
    const uint64_t tid = 0x53594E5448455449ull;
    std::memcpy(npdm.data() + 0x90, &tid, 8);

    std::vector<uint8_t> f_main(256, 0x5Au);
    std::vector<uint8_t> f_raw(4096);
    for (size_t i = 0; i < f_raw.size(); ++i) f_raw[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    std::vector<uint8_t> f_comp(8192);
    for (size_t i = 0; i < f_comp.size(); ++i) f_comp[i] = static_cast<uint8_t>((i / 17u) ^ (i & 7u));

    auto compress_zstd = [](const std::vector<uint8_t>& src) {
        std::vector<uint8_t> dst(ZSTD_compressBound(src.size()));
        const size_t n = ZSTD_compress(dst.data(), dst.size(), src.data(), src.size(), 1);
        dst.resize(ZSTD_isError(n) ? 0 : n);
        return dst;
    };
    const auto npdm_z = compress_zstd(npdm);
    const auto comp_z = compress_zstd(f_comp);
    CHECK(!npdm_z.empty() && !comp_z.empty(), "zstd compress for synth NUP failed");

    // String pool
    std::string pool;
    auto add_str = [&](const char* s) -> std::pair<uint32_t, uint32_t> {
        const uint32_t o = static_cast<uint32_t>(pool.size());
        const uint32_t l = static_cast<uint32_t>(std::strlen(s));
        pool.append(s, l);
        return {o, l};
    };
    const auto s_root = add_str("");
    const auto s_exefs = add_str("exefs");
    const auto s_romfs = add_str("romfs");
    const auto s_sub = add_str("menu");
    const auto s_main = add_str("main");
    const auto s_npdm = add_str("main.npdm");
    const auto s_raw = add_str("Wheel.png");
    const auto s_comp = add_str("Banner.jpg");

    // Children array (dir_count = 4, so file i is 4 + i):
    // dir 0 (""): [1, 2]
    // dir 1 ("exefs"): [4, 5]
    // dir 2 ("romfs"): [3, 6]
    // dir 3 ("menu"): [7]
    const uint32_t kids[] = {1, 2, 4, 5, 3, 6, 7};

    const uint64_t toc_off = 0x80;
    const uint64_t needed = 0x30 + 1 * 0x40 + 4 * 0x18 + 4 * 0x50;
    const uint64_t kids_bytes = sizeof(kids);
    const uint64_t pool_off = needed + kids_bytes;
    const uint64_t toc_size = pool_off + pool.size();
    const uint64_t blob_off = (toc_off + toc_size + 15u) & ~15ull;

    auto align16 = [](uint64_t v) { return (v + 15u) & ~15ull; };
    const uint64_t e0 = blob_off;
    const uint64_t e1 = align16(e0 + f_main.size());
    const uint64_t e2 = align16(e1 + npdm_z.size());
    const uint64_t e3 = align16(e2 + f_raw.size());
    const uint64_t meta_off = align16(e3 + comp_z.size());
    std::vector<uint8_t> meta_blk;
    auto push_tlv = [&](uint16_t tp, const void* dat, uint32_t sz) {
        const size_t base = meta_blk.size();
        meta_blk.resize(base + 8u + sz, 0);
        std::memcpy(meta_blk.data() + base, &tp, 2);
        std::memcpy(meta_blk.data() + base + 4, &sz, 4);
        if (sz > 0) std::memcpy(meta_blk.data() + base + 8, dat, sz);
    };
    const uint8_t fake_jpg[] = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00, 0x01};
    const char* meta_title = "Synthetic NX2 Title";
    const char* meta_pub = "Test Publisher";
    std::vector<uint8_t> control(0x4000);
    constexpr uint32_t language_flags = (1u << 9) | (1u << 17);
    std::memcpy(control.data() + 0x302c, &language_flags, 4);
    push_tlv(0x0002u, control.data(), static_cast<uint32_t>(control.size()));
    push_tlv(0x0003u, fake_jpg, sizeof(fake_jpg));
    push_tlv(0x0005u, meta_title, static_cast<uint32_t>(std::strlen(meta_title)));
    push_tlv(0x0006u, meta_pub, static_cast<uint32_t>(std::strlen(meta_pub)));
    const uint32_t meta_sz = static_cast<uint32_t>(meta_blk.size());
    const uint64_t total_sz = align16(meta_off + meta_sz);

    std::vector<uint8_t> img(static_cast<size_t>(total_sz), 0);
    // Superblock
    std::memcpy(img.data() + 0x00, "NUP\x01", 4);
    const uint16_t hsz = 0x80, hver = 1;
    std::memcpy(img.data() + 0x04, &hsz, 2);
    std::memcpy(img.data() + 0x06, &hver, 2);
    std::memcpy(img.data() + 0x08, &toc_off, 8);
    std::memcpy(img.data() + 0x10, &toc_size, 8);
    std::memcpy(img.data() + 0x38, &blob_off, 8);
    std::memcpy(img.data() + 0x40, &total_sz, 8);
    const uint32_t pcnt = 1;
    std::memcpy(img.data() + 0x48, &pcnt, 4);

    // TOC
    uint8_t* t = img.data() + toc_off;
    const uint32_t tmagic = 0x01434F54u;
    const uint64_t dcnt = 4, fcnt = 4, psz = pool.size();
    std::memcpy(t + 0x00, &tmagic, 4);
    std::memcpy(t + 0x04, &pcnt, 4);
    std::memcpy(t + 0x08, &dcnt, 8);
    std::memcpy(t + 0x10, &fcnt, 8);
    std::memcpy(t + 0x18, &pool_off, 8);
    std::memcpy(t + 0x20, &psz, 8);

    size_t pos = 0x30;
    // Package 0 (standalone update)
    const uint32_t rdir = 0, edir = 1, rfdir = 2, pver = 0x20000;
    std::memcpy(t + pos + 0x00, &tid, 8);
    std::memcpy(t + pos + 0x08, &rdir, 4);
    std::memcpy(t + pos + 0x0C, &edir, 4);
    std::memcpy(t + pos + 0x10, &rfdir, 4);
    std::memcpy(t + pos + 0x14, &pver, 4);
    t[pos + 0x18] = loader::NupArchive::kPkgUpdate;
    t[pos + 0x19] = loader::NupArchive::kFlagStandaloneUpdate;
    std::memcpy(t + pos + 0x20, &meta_off, 8);
    std::memcpy(t + pos + 0x28, &meta_sz, 4);
    pos += 0x40;

    auto put_dir = [&](std::pair<uint32_t, uint32_t> nm, uint32_t fc, uint32_t cc) {
        std::memcpy(t + pos + 0x00, &nm.first, 4);
        std::memcpy(t + pos + 0x04, &nm.second, 4);
        std::memcpy(t + pos + 0x08, &fc, 4);
        std::memcpy(t + pos + 0x0C, &cc, 4);
        pos += 0x18;
    };
    put_dir(s_root, 0, 2);
    put_dir(s_exefs, 2, 2);
    put_dir(s_romfs, 4, 2);
    put_dir(s_sub, 6, 1);

    auto put_file = [&](std::pair<uint32_t, uint32_t> nm, uint64_t sz, uint64_t eo, uint64_t esz, uint8_t codec) {
        std::memcpy(t + pos + 0x00, &nm.first, 4);
        std::memcpy(t + pos + 0x04, &nm.second, 4);
        std::memcpy(t + pos + 0x08, &sz, 8);
        std::memcpy(t + pos + 0x10, &eo, 8);
        std::memcpy(t + pos + 0x18, &esz, 8);
        t[pos + 0x40] = codec;
        pos += 0x50;
    };
    put_file(s_main, f_main.size(), e0, f_main.size(), 0);
    put_file(s_npdm, npdm.size(), e1, npdm_z.size(), 1);
    put_file(s_raw, f_raw.size(), e2, f_raw.size(), 0);
    put_file(s_comp, f_comp.size(), e3, comp_z.size(), 1);

    std::memcpy(t + pos, kids, sizeof(kids));
    std::memcpy(t + pool_off, pool.data(), pool.size());

    std::memcpy(img.data() + e0, f_main.data(), f_main.size());
    std::memcpy(img.data() + e1, npdm_z.data(), npdm_z.size());
    std::memcpy(img.data() + e2, f_raw.data(), f_raw.size());
    std::memcpy(img.data() + e3, comp_z.data(), comp_z.size());
    std::memcpy(img.data() + meta_off, meta_blk.data(), meta_blk.size());

    FILE* fp = std::fopen(tmp_path, "wb");
    CHECK(fp != nullptr, "fopen synth NUP failed");
    if (fp) {
        std::fwrite(img.data(), 1, img.size(), fp);
        std::fclose(fp);
    }

    uint64_t probed_tid = 0;
    CHECK(loader::NupArchive::ProbeQuick(tmp_path, &probed_tid), "NupArchive::ProbeQuick failed");
    CHECK(probed_tid == tid, "ProbeQuick tid mismatch");

    loader::NupArchive::NupMetadata nmeta{};
    loader::DisplayImages images;
    CHECK(loader::NupArchive::ProbeMetadata(tmp_path, nmeta, &images), "NupArchive::ProbeMetadata failed");
    CHECK(images.Complete() && images.logo.offset == e2 && images.logo.size == f_raw.size() &&
          !images.logo.zstd && images.logo.stored == f_raw.size(), "embedded raw logo location");
    CHECK(images.background.offset == e3 && images.background.size == f_comp.size() &&
          images.background.zstd && images.background.stored == comp_z.size(), "embedded compressed banner location");
    CHECK(nmeta.program_id == tid, "ProbeMetadata program_id mismatch");
    CHECK(nmeta.title == meta_title, "ProbeMetadata title mismatch");
    CHECK(nmeta.publisher == meta_pub, "ProbeMetadata publisher mismatch");
    CHECK(nmeta.icon_bytes.size() == sizeof(fake_jpg) &&
              std::memcmp(nmeta.icon_bytes.data(), fake_jpg, sizeof(fake_jpg)) == 0,
          "ProbeMetadata icon_bytes mismatch");

    loader::NupArchive nup;
    CHECK(nup.Open(tmp_path), "NupArchive::Open failed");
    CHECK(nup.Selected().supported_languages == language_flags, "NUP control language mask at launch");
    CHECK(nup.Selected().program_id == tid, "Selected program_id mismatch");

    std::vector<uint8_t> got_npdm;
    const uint32_t npdm_idx = nup.FindChildFile(nup.Selected().exefs_dir, "main.npdm");
    CHECK(npdm_idx != UINT32_MAX && nup.ReadFileAll(npdm_idx, got_npdm) && got_npdm == npdm,
          "NupArchive ReadFileAll(main.npdm) mismatch");

    loader::VirtualRomFs vromfs;
    CHECK(vromfs.MountNup(&nup), "VirtualRomFs::MountNup failed");
    CHECK(vromfs.FileCount() == 2u && vromfs.DirCount() == 2u, "VirtualRomFs counts mismatch");

    // Read Wheel.png (at 0x200) and Banner.jpg (16B-aligned after Wheel.png) through VirtualRomFs!
    std::vector<uint8_t> got_raw(f_raw.size(), 0);
    CHECK(vromfs.Read(0x200, got_raw.data(), got_raw.size()) == f_raw.size() && got_raw == f_raw,
          "VirtualRomFs::Read(Wheel.png) mismatch");

    std::vector<uint8_t> got_comp(f_comp.size(), 0);
    const uint64_t comp_ofs = 0x200 + f_raw.size();
    CHECK(vromfs.Read(comp_ofs, got_comp.data(), got_comp.size()) == f_comp.size() && got_comp == f_comp,
          "VirtualRomFs::Read(Banner.jpg) mismatch");

    // Partial sub-range read across middle of zstd member
    std::vector<uint8_t> mid(500, 0);
    CHECK(vromfs.Read(comp_ofs + 1234, mid.data(), mid.size()) == mid.size() &&
              std::memcmp(mid.data(), f_comp.data() + 1234, mid.size()) == 0,
          "VirtualRomFs::Read(Banner.jpg subrange) mismatch");

    // A short/failed physical read is different from virtual alignment padding.
    // Leave the destination suffix intact so a staged guest write can preserve it.
    CHECK(::truncate(tmp_path, static_cast<off_t>(e2 + 123)) == 0, "truncate synthetic extent failed");
    CHECK(loader::NupArchive::ProbeMetadata(tmp_path, nmeta, &images) &&
          !images.logo && !images.background, "truncated images must be ignored");
    std::fill(got_raw.begin(), got_raw.end(), 0xe7);
    CHECK(vromfs.Read(0x200, got_raw.data(), got_raw.size()) == 123 &&
          std::memcmp(got_raw.data(), f_raw.data(), 123) == 0 &&
          std::all_of(got_raw.begin() + 123, got_raw.end(), [](uint8_t v) { return v == 0xe7; }),
          "short read changed unread suffix");
    CHECK(vromfs.Read(0x200 + 123, got_raw.data() + 123, got_raw.size() - 123) == 0 &&
          std::all_of(got_raw.begin() + 123, got_raw.end(), [](uint8_t v) { return v == 0xe7; }),
          "failed read changed destination");

    vromfs.Unmount();
    nup.Close();
    ::unlink(tmp_path);

    // Sub-test 5b: NUP kCodecLz4Block (codec=2, "LZ4B" seekable blocks: compressed + raw + tail)
    {
        char lz4_path[96];
        std::snprintf(lz4_path, sizeof(lz4_path), "/tmp/mariachii_%ld_lz4b.nup", static_cast<long>(getpid()));
        constexpr uint32_t kShift = 12u; // 4096 B blocks
        constexpr uint32_t kBlk = 1u << kShift;
        // 3 blocks: blk0 (4096 B, LZ4 compressed with RLE match), blk1 (4096 B, raw stored), blk2 (777 B, LZ4 compressed)
        std::vector<uint8_t> plain(kBlk * 2u + 777u);
        // Block 0: zstd magic + repeating pattern (compresses cleanly with overlapping match)
        plain[0] = 0x28u; plain[1] = 0xB5u; plain[2] = 0x2Fu; plain[3] = 0xFDu;
        for (size_t i = 4; i < kBlk; ++i) plain[i] = static_cast<uint8_t>('A' + (i & 3u));
        // Block 1: raw incompressible pattern (stored raw, comp_len == raw_len)
        for (size_t i = 0; i < kBlk; ++i) plain[kBlk + i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        // Block 2: repeating 1-byte RLE + literal tail
        for (size_t i = 0; i < 777u; ++i) plain[kBlk * 2u + i] = static_cast<uint8_t>(i < 10u ? (0x30u + i) : 0x7Au);

        auto push_lz4_len = [](std::vector<uint8_t>& out, size_t extra) {
            while (extra >= 255u) { out.push_back(255u); extra -= 255u; }
            out.push_back(static_cast<uint8_t>(extra));
        };
        // Encode Block 0: 8 literals (zstd magic + "ABCD"), then match off=4 len=4088 (overlapping repeat!)
        std::vector<uint8_t> b0;
        b0.push_back((8u << 4) | 15u);
        b0.insert(b0.end(), plain.begin(), plain.begin() + 8);
        b0.push_back(4u); b0.push_back(0u); // offset = 4
        push_lz4_len(b0, (kBlk - 8u) - 4u - 15u);

        // Encode Block 1: raw (comp_len == kBlk)
        std::vector<uint8_t> b1(plain.begin() + kBlk, plain.begin() + kBlk * 2u);

        // Encode Block 2: 11 literals (10 header bytes + 1x 'z'), then match off=1 len=766 (1-byte RLE!)
        std::vector<uint8_t> b2;
        b2.push_back((11u << 4) | 15u);
        b2.insert(b2.end(), plain.begin() + kBlk * 2u, plain.begin() + kBlk * 2u + 11u);
        b2.push_back(1u); b2.push_back(0u); // offset = 1
        push_lz4_len(b2, (777u - 11u) - 4u - 15u);

        std::vector<uint8_t> lz4b;
        const uint32_t bcnt = 3u, z = 0u;
        const uint64_t o0 = 16ull + 4ull * 8ull;
        const uint64_t o1 = o0 + b0.size();
        const uint64_t o2 = o1 + b1.size();
        const uint64_t o3 = o2 + b2.size();
        lz4b.resize(static_cast<size_t>(o0), 0);
        std::memcpy(lz4b.data() + 0, "LZ4B", 4);
        std::memcpy(lz4b.data() + 4, &kShift, 4);
        std::memcpy(lz4b.data() + 8, &bcnt, 4);
        std::memcpy(lz4b.data() + 12, &z, 4);
        const uint64_t offs[4] = {o0, o1, o2, o3};
        std::memcpy(lz4b.data() + 16, offs, sizeof(offs));
        lz4b.insert(lz4b.end(), b0.begin(), b0.end());
        lz4b.insert(lz4b.end(), b1.begin(), b1.end());
        lz4b.insert(lz4b.end(), b2.begin(), b2.end());

        std::string lpool;
        auto ladd = [&](const char* s) -> std::pair<uint32_t, uint32_t> {
            const uint32_t o = static_cast<uint32_t>(lpool.size());
            const uint32_t l = static_cast<uint32_t>(std::strlen(s));
            lpool.append(s, l);
            return {o, l};
        };
        const auto ls_root = ladd(""), ls_exe = ladd("exefs"), ls_rom = ladd("romfs");
        const auto ls_main = ladd("main"), ls_npdm = ladd("main.npdm"), ls_dat = ladd("asset.bin");
        const uint32_t lkids[] = {1, 2, 3, 4, 5}; // dir_count = 3 -> files are 3,4,5
        const uint64_t lneed = 0x30 + 0x40 + 3 * 0x18 + 3 * 0x50;
        const uint64_t lpoff = lneed + sizeof(lkids);
        const uint64_t ltocs = lpoff + lpool.size();
        const uint64_t lblob = align16(0x80 + ltocs);
        const uint64_t le0 = lblob;
        const uint64_t le1 = align16(le0 + f_main.size());
        const uint64_t le2 = align16(le1 + npdm.size());
        const uint64_t ltot = align16(le2 + lz4b.size());

        std::vector<uint8_t> limg(static_cast<size_t>(ltot), 0);
        std::memcpy(limg.data() + 0x00, "NUP\x01", 4);
        std::memcpy(limg.data() + 0x04, &hsz, 2);
        std::memcpy(limg.data() + 0x06, &hver, 2);
        std::memcpy(limg.data() + 0x08, &toc_off, 8);
        std::memcpy(limg.data() + 0x10, &ltocs, 8);
        std::memcpy(limg.data() + 0x38, &lblob, 8);
        std::memcpy(limg.data() + 0x40, &ltot, 8);
        std::memcpy(limg.data() + 0x48, &pcnt, 4);
        uint8_t* lt = limg.data() + 0x80;
        const uint64_t ldc = 3, lfc = 3, lps = lpool.size();
        std::memcpy(lt + 0x00, &tmagic, 4);
        std::memcpy(lt + 0x04, &pcnt, 4);
        std::memcpy(lt + 0x08, &ldc, 8);
        std::memcpy(lt + 0x10, &lfc, 8);
        std::memcpy(lt + 0x18, &lpoff, 8);
        std::memcpy(lt + 0x20, &lps, 8);
        size_t lp = 0x30;
        std::memcpy(lt + lp + 0x00, &tid, 8);
        std::memcpy(lt + lp + 0x08, &rdir, 4);
        std::memcpy(lt + lp + 0x0C, &edir, 4);
        std::memcpy(lt + lp + 0x10, &rfdir, 4);
        lt[lp + 0x18] = loader::NupArchive::kPkgBase;
        lp += 0x40;
        auto lput_dir = [&](std::pair<uint32_t, uint32_t> nm, uint32_t fc, uint32_t cc) {
            std::memcpy(lt + lp + 0x00, &nm.first, 4);
            std::memcpy(lt + lp + 0x04, &nm.second, 4);
            std::memcpy(lt + lp + 0x08, &fc, 4);
            std::memcpy(lt + lp + 0x0C, &cc, 4);
            lp += 0x18;
        };
        lput_dir(ls_root, 0, 2);
        lput_dir(ls_exe, 2, 2);
        lput_dir(ls_rom, 4, 1);
        auto lput_file = [&](std::pair<uint32_t, uint32_t> nm, uint64_t sz, uint64_t eo, uint64_t esz, uint8_t codec) {
            std::memcpy(lt + lp + 0x00, &nm.first, 4);
            std::memcpy(lt + lp + 0x04, &nm.second, 4);
            std::memcpy(lt + lp + 0x08, &sz, 8);
            std::memcpy(lt + lp + 0x10, &eo, 8);
            std::memcpy(lt + lp + 0x18, &esz, 8);
            lt[lp + 0x40] = codec;
            lp += 0x50;
        };
        lput_file(ls_main, f_main.size(), le0, f_main.size(), loader::NupArchive::kCodecRaw);
        lput_file(ls_npdm, npdm.size(), le1, npdm.size(), loader::NupArchive::kCodecRaw);
        lput_file(ls_dat, plain.size(), le2, lz4b.size(), loader::NupArchive::kCodecLz4Block);
        std::memcpy(lt + lp, lkids, sizeof(lkids));
        std::memcpy(lt + lpoff, lpool.data(), lpool.size());
        std::memcpy(limg.data() + le0, f_main.data(), f_main.size());
        std::memcpy(limg.data() + le1, npdm.data(), npdm.size());
        std::memcpy(limg.data() + le2, lz4b.data(), lz4b.size());

        FILE* lfp = std::fopen(lz4_path, "wb");
        CHECK(lfp != nullptr, "fopen synth LZ4B NUP failed");
        if (lfp) { std::fwrite(limg.data(), 1, limg.size(), lfp); std::fclose(lfp); }

        loader::NupArchive lnup;
        CHECK(lnup.Open(lz4_path), "NupArchive::Open(LZ4B) failed");
        const uint32_t dat_idx = lnup.FindChildFile(lnup.Selected().base_romfs_dir, "asset.bin");
        CHECK(dat_idx != UINT32_MAX, "FindChildFile(asset.bin) failed");
        CHECK(lnup.HasZstdMagic(dat_idx) == 1, "HasZstdMagic(LZ4B) failed");
        std::vector<uint8_t> got_all;
        CHECK(lnup.ReadFileAll(dat_idx, got_all) && got_all == plain, "ReadFileAll(LZ4B) mismatch");
        // Cross-block random range spanning end of blk0 + all of raw blk1 + start of blk2
        std::vector<uint8_t> span(kBlk + 500u, 0);
        const uint64_t span_off = kBlk - 200u;
        CHECK(lnup.ReadFileRange(dat_idx, span_off, span.data(), span.size()) == span.size() &&
                  std::memcmp(span.data(), plain.data() + span_off, span.size()) == 0,
              "ReadFileRange(LZ4B cross-block) mismatch");
        loader::VirtualRomFs lrom;
        CHECK(lrom.MountNup(&lnup), "VirtualRomFs::MountNup(LZ4B) failed");
        std::vector<uint8_t> vspan(span.size(), 0);
        CHECK(lrom.Read(0x200 + span_off, vspan.data(), vspan.size()) == vspan.size() && vspan == span,
              "VirtualRomFs::Read(LZ4B cross-block) mismatch");
        lrom.Unmount();
        lnup.Close();
        ::unlink(lz4_path);
    }

    // Sub-test 5c: Pipelined buffered large-zstd spill (>24 MiB, window > 16 MiB fallback, non-2MiB-multiple tail) + cache reuse
    {
        const size_t big_sz = (25u * 1024u * 1024u) + 12345u;
        std::vector<uint8_t> big_plain(big_sz);
        // Highly compressible patterned blocks so ZSTD_compress finishes in ~5 ms while preserving unique bytes per block
        for (size_t i = 0; i < big_sz; ++i) {
            big_plain[i] = static_cast<uint8_t>(((i >> 12) * 37u + (i & 0x3Fu)) & 0xFFu);
        }
        std::vector<uint8_t> big_zstd(ZSTD_compressBound(big_sz));
        ZSTD_CCtx* cctx = ZSTD_createCCtx();
        CHECK(cctx != nullptr, "ZSTD_createCCtx(5c) failed");
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, 1);
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_windowLog, 25); // 32 MiB window > kMaxIndexableWindow (16 MiB) -> exercises .bin spill
        const size_t big_csz = ZSTD_compress2(cctx, big_zstd.data(), big_zstd.size(), big_plain.data(), big_sz);
        ZSTD_freeCCtx(cctx);
        CHECK(!ZSTD_isError(big_csz), "ZSTD_compress2(5c) failed");
        big_zstd.resize(big_csz);

        const char* sp_nup_path = "/tmp/mariachii_test_spill_pipe.nup";
        const char* sp_dir = "/tmp/mariachii_test_spill_pipe_cache";
        std::string spool;
        auto sadd = [&](const char* s) -> std::pair<uint32_t, uint32_t> {
            const uint32_t off = static_cast<uint32_t>(spool.size());
            const uint32_t len = static_cast<uint32_t>(std::strlen(s));
            spool.append(s, len);
            return {off, len};
        };
        const auto s_empty = sadd("");
        const auto s_exe = sadd("exefs");
        const auto s_rom = sadd("romfs");
        const auto s_main = sadd("main");
        const auto s_npdm = sadd("main.npdm");
        const auto s_big = sadd("big_archive.bin");

        const uint32_t skids[5] = {1u, 2u, 3u, 4u, 5u};
        const uint64_t spoff = 0x30u + 0x40u + 3u * 0x18u + 3u * 0x50u + sizeof(skids);
        const uint64_t stsz = spoff + spool.size();
        const uint64_t sboff = (0x80u + stsz + 15ull) & ~15ull;
        const uint64_t se0 = sboff;
        const uint64_t se1 = (se0 + f_main.size() + 15ull) & ~15ull;
        const uint64_t se2 = (se1 + npdm.size() + 15ull) & ~15ull;
        const uint64_t sfsz = se2 + big_zstd.size();

        std::vector<uint8_t> simg(static_cast<size_t>(sfsz), 0);
        std::memcpy(simg.data(), "NUP\x01", 4);
        const uint16_t shsz = 0x80u, shver = 1u;
        const uint64_t stoc = 0x80u;
        const uint32_t spkg = 1u;
        std::memcpy(simg.data() + 0x04, &shsz, 2);
        std::memcpy(simg.data() + 0x06, &shver, 2);
        std::memcpy(simg.data() + 0x08, &stoc, 8);
        std::memcpy(simg.data() + 0x10, &stsz, 8);
        std::memcpy(simg.data() + 0x38, &sboff, 8);
        std::memcpy(simg.data() + 0x40, &sfsz, 8);
        std::memcpy(simg.data() + 0x48, &spkg, 4);

        uint8_t* st = simg.data() + stoc;
        const uint32_t stmag = 0x01434F54u;
        const uint64_t sdirc = 3u, sfilec = 3u, spsz = spool.size();
        std::memcpy(st + 0x00, &stmag, 4);
        std::memcpy(st + 0x04, &spkg, 4);
        std::memcpy(st + 0x08, &sdirc, 8);
        std::memcpy(st + 0x10, &sfilec, 8);
        std::memcpy(st + 0x18, &spoff, 8);
        std::memcpy(st + 0x20, &spsz, 8);
        size_t sp = 0x30u;
        const uint64_t stid = 0x0400555500001000ull;
        const uint32_t sroot = 0u, sexe = 1u, srom = 2u, sver = 0u;
        std::memcpy(st + sp + 0x00, &stid, 8);
        std::memcpy(st + sp + 0x08, &sroot, 4);
        std::memcpy(st + sp + 0x0C, &sexe, 4);
        std::memcpy(st + sp + 0x10, &srom, 4);
        std::memcpy(st + sp + 0x14, &sver, 4);
        st[sp + 0x18] = loader::NupArchive::kPkgBase;
        sp += 0x40u;
        auto sput_dir = [&](std::pair<uint32_t, uint32_t> nm, uint32_t fc, uint32_t cc) {
            std::memcpy(st + sp + 0x00, &nm.first, 4);
            std::memcpy(st + sp + 0x04, &nm.second, 4);
            std::memcpy(st + sp + 0x08, &fc, 4);
            std::memcpy(st + sp + 0x0C, &cc, 4);
            sp += 0x18u;
        };
        sput_dir(s_empty, 0, 2);
        sput_dir(s_exe, 2, 2);
        sput_dir(s_rom, 4, 1);
        auto sput_file = [&](std::pair<uint32_t, uint32_t> nm, uint64_t sz, uint64_t eo, uint64_t esz, uint8_t codec) {
            std::memcpy(st + sp + 0x00, &nm.first, 4);
            std::memcpy(st + sp + 0x04, &nm.second, 4);
            std::memcpy(st + sp + 0x08, &sz, 8);
            std::memcpy(st + sp + 0x10, &eo, 8);
            std::memcpy(st + sp + 0x18, &esz, 8);
            st[sp + 0x40] = codec;
            sp += 0x50u;
        };
        sput_file(s_main, f_main.size(), se0, f_main.size(), loader::NupArchive::kCodecRaw);
        sput_file(s_npdm, npdm.size(), se1, npdm.size(), loader::NupArchive::kCodecRaw);
        sput_file(s_big, big_sz, se2, big_zstd.size(), loader::NupArchive::kCodecZstd);
        std::memcpy(st + sp, skids, sizeof(skids));
        std::memcpy(st + spoff, spool.data(), spool.size());
        std::memcpy(simg.data() + se0, f_main.data(), f_main.size());
        std::memcpy(simg.data() + se1, npdm.data(), npdm.size());
        std::memcpy(simg.data() + se2, big_zstd.data(), big_zstd.size());

        FILE* sfp = std::fopen(sp_nup_path, "wb");
        CHECK(sfp != nullptr, "fopen synth spill NUP failed");
        if (sfp) { std::fwrite(simg.data(), 1, simg.size(), sfp); std::fclose(sfp); }

        char expected_spill[256]{};
        std::snprintf(expected_spill, sizeof(expected_spill), "%s/nup_%016llX_2_%llu.bin",
                      sp_dir, static_cast<unsigned long long>(stid), static_cast<unsigned long long>(big_sz));
        ::unlink(expected_spill);

        loader::NupArchive snup;
        CHECK(snup.Open(sp_nup_path, sp_dir), "NupArchive::Open(5c) failed");
        const uint32_t big_idx = snup.FindChildFile(snup.Selected().base_romfs_dir, "big_archive.bin");
        CHECK(big_idx != UINT32_MAX, "FindChildFile(big_archive.bin) failed");
        // Read past 1 MiB prefix threshold to trigger pipelined spill + verify bytes across 2 MiB boundary + EOF tail
        std::vector<uint8_t> mid(4096u, 0);
        const uint64_t mid_off = (6u * 1024u * 1024u) - 1024u;
        CHECK(snup.ReadFileRange(big_idx, mid_off, mid.data(), mid.size()) == mid.size() &&
                  std::memcmp(mid.data(), big_plain.data() + mid_off, mid.size()) == 0,
              "ReadFileRange(5c mid across 2MiB) mismatch");
        std::vector<uint8_t> tail(20000u, 0);
        const uint64_t tail_off = big_sz - tail.size();
        CHECK(snup.ReadFileRange(big_idx, tail_off, tail.data(), tail.size()) == tail.size() &&
                  std::memcmp(tail.data(), big_plain.data() + tail_off, tail.size()) == 0,
              "ReadFileRange(5c tail) mismatch");
        int raw_fd = -1;
        uint64_t raw_off = 0;
        CHECK(snup.LookupRawFileBacking(big_idx, tail_off, tail.size(), &raw_fd, &raw_off) &&
                  raw_fd >= 0 && raw_off == tail_off,
              "LookupRawFileBacking(5c spill) failed");
        const auto first_mount = snup.BackingGeneration();
        CHECK(first_mount != 0, "missing archive generation");
        snup.Close();
        CHECK(!snup.BackingGeneration(), "stale generation on close");

        // Reopen and verify instant reuse of cached spill file
        CHECK(snup.Open(sp_nup_path, sp_dir), "NupArchive::Open(5c reuse) failed");
        CHECK(snup.BackingGeneration() != 0 && snup.BackingGeneration() != first_mount,
              "source fd generation reused");
        std::fill(tail.begin(), tail.end(), 0);
        CHECK(snup.ReadFileRange(big_idx, tail_off, tail.data(), tail.size()) == tail.size() &&
                  std::memcmp(tail.data(), big_plain.data() + tail_off, tail.size()) == 0,
              "ReadFileRange(5c cached reuse) mismatch");
        snup.Close();
        ::unlink(expected_spill);
        ::rmdir(sp_dir);
        ::unlink(sp_nup_path);
    }

    // Sub-test 5d: ZstdSeekIndex (.zidx) bit-exact random-access seeking (single-frame + multi-frame + 4-thread stress)
    {
        const size_t raw_sz = (36u * 1024u * 1024u) + 7777u;
        std::vector<uint8_t> plain(raw_sz);
        // Mix of repetitive patterns, back-references up to 2 MiB, RLE runs, and pseudo-random blocks
        // so compressed, raw, RLE, treeless, repeat-FSE, and rep[0..2] codepaths are ALL exercised!
        uint64_t rng = 0x9E3779B97F4A7C15ull;
        auto next_u32 = [&]() -> uint32_t {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return static_cast<uint32_t>((rng * 2685821657736338717ull) >> 32);
        };
        for (size_t off = 0; off < raw_sz; ) {
            const size_t blk = std::min<size_t>(65536u, raw_sz - off);
            const uint32_t mode = static_cast<uint32_t>((off >> 16) % 5u);
            if (mode == 0u) {
                // RLE-friendly constant run
                std::memset(plain.data() + off, static_cast<int>((off >> 16) & 0xFFu), blk);
            } else if (mode == 1u) {
                // Structured periodic pattern (Huffman + FSE)
                for (size_t j = 0; j < blk; ++j) {
                    plain[off + j] = static_cast<uint8_t>(((j * 13u + (off >> 12)) ^ (j >> 3)) & 0x7Fu);
                }
            } else if (mode == 2u && off >= 1500000u) {
                // Long back-reference (~1.4 MiB back) inside 2 MiB zstd window!
                std::memcpy(plain.data() + off, plain.data() + (off - 1400000u), blk);
                plain[off + 17] ^= 0x5Au;
            } else if (mode == 3u) {
                // Incompressible pseudo-random bytes (triggers raw blocks!)
                for (size_t j = 0; j < blk; ++j) {
                    plain[off + j] = static_cast<uint8_t>(next_u32() & 0xFFu);
                }
            } else {
                // Mixed short-match + literal distribution
                for (size_t j = 0; j < blk; ++j) {
                    plain[off + j] = static_cast<uint8_t>((j < 64u) ? (next_u32() & 0xFFu)
                                                                    : plain[off + j - 37u] + static_cast<uint8_t>((j & 7u) == 0u));
                }
            }
            off += blk;
        }

        // Compress as a single frame with windowLog=21 (2 MiB, matching real NUP zstd streams) + checksum!
        ZSTD_CCtx* cctx = ZSTD_createCCtx();
        CHECK(cctx != nullptr, "ZSTD_createCCtx(5d) failed");
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, 3);
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_windowLog, 21);
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, 1);
        std::vector<uint8_t> comp(ZSTD_compressBound(raw_sz));
        const size_t csz = ZSTD_compress2(cctx, comp.data(), comp.size(), plain.data(), raw_sz);
        ZSTD_freeCCtx(cctx);
        CHECK(!ZSTD_isError(csz), "ZSTD_compress2(5d) failed");
        comp.resize(csz);

        const char* comp_path = "/tmp/mariachii_test_zidx_src.bin";
        const char* zidx_path = "/tmp/mariachii_test_zidx.zidx";
        ::unlink(zidx_path);
        {
            FILE* fp = std::fopen(comp_path, "wb");
            CHECK(fp != nullptr, "fopen zidx src failed");
            if (fp) {
                const uint8_t pad[32]{};
                std::fwrite(pad, 1, sizeof(pad), fp); // test non-zero extent_offset (32 B)!
                std::fwrite(comp.data(), 1, comp.size(), fp);
                std::fclose(fp);
            }
        }
        const int src_fd = ::open(comp_path, O_RDONLY);
        CHECK(src_fd >= 0, "open zidx src failed");

        uint64_t probed_win = 0;
        CHECK(loader::ZstdSeekIndex::ProbeIndexable(src_fd, 32ull, comp.size(), raw_sz, &probed_win) &&
                  probed_win == (2ull << 20),
              "ZstdSeekIndex::ProbeIndexable failed (win=%llu)", static_cast<unsigned long long>(probed_win));

        std::atomic<uint64_t> prog{0};
        loader::ZstdSeekIndex zidx;
        CHECK(zidx.BuildAndOpen(zidx_path, "synth_36m.bin", src_fd, 32ull, comp.size(), raw_sz,
                                &prog, 4ull << 20),
              "ZstdSeekIndex::BuildAndOpen failed");
        CHECK(prog.load() == raw_sz && zidx.CheckpointCount() >= 8u,
              "ZstdSeekIndex checkpoint/progress mismatch (prog=%llu cps=%zu)",
              static_cast<unsigned long long>(prog.load()), zidx.CheckpointCount());

        // Verify 60 random seeks (forward, backward, cross-checkpoint, window-hit, EOF tail) bit-for-bit!
        std::vector<uint8_t> got;
        for (int iter = 0; iter < 60; ++iter) {
            const uint64_t off = (iter == 0) ? 0ull
                               : (iter == 1) ? (raw_sz - 12345u)
                               : (iter == 2) ? ((16ull << 20) - 512u) // straddles checkpoint boundary
                               : (static_cast<uint64_t>(next_u32()) % (raw_sz - 65536u));
            const size_t len = (iter == 1) ? 12345u
                             : (iter == 2) ? 300000u
                             : (1024u + (next_u32() % 131072u));
            const size_t want = static_cast<size_t>(std::min<uint64_t>(len, raw_sz - off));
            got.assign(want, 0);
            const size_t n = zidx.ReadRange(off, got.data(), want);
            CHECK(n == want && std::memcmp(got.data(), plain.data() + off, want) == 0,
                  "ZstdSeekIndex ReadRange mismatch iter=%d off=%llu len=%zu",
                  iter, static_cast<unsigned long long>(off), want);
        }

        // Verify 4-thread concurrent random seeks + instant reopen reuse from disk!
        zidx.Close();
        CHECK(zidx.OpenExisting(zidx_path, src_fd, 32ull, comp.size(), raw_sz),
              "ZstdSeekIndex::OpenExisting reuse failed");
        struct ThrCtx {
            const loader::ZstdSeekIndex* zidx;
            const std::vector<uint8_t>* plain;
            uint64_t seed;
            std::atomic<bool>* ok;
        };
        std::atomic<bool> mt_ok{true};
        ThrCtx tctx[4];
        pthread_t tids[4]{};
        auto thr_fn = [](void* arg) -> void* {
            auto* c = static_cast<ThrCtx*>(arg);
            uint64_t s = c->seed;
            std::vector<uint8_t> buf(65536u);
            for (int k = 0; k < 20; ++k) {
                s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                const uint64_t r = s * 2685821657736338717ull;
                const uint64_t off = r % (c->plain->size() - 65536u);
                const size_t len = 4096u + static_cast<size_t>((r >> 32) % 60000u);
                if (c->zidx->ReadRange(off, buf.data(), len) != len ||
                    std::memcmp(buf.data(), c->plain->data() + off, len) != 0) {
                    c->ok->store(false, std::memory_order_release);
                    break;
                }
            }
            return nullptr;
        };
        for (int i = 0; i < 4; ++i) {
            tctx[i] = {&zidx, &plain, 0x10001ull * static_cast<uint64_t>(i + 1), &mt_ok};
            pthread_create(&tids[i], nullptr, thr_fn, &tctx[i]);
        }
        for (int i = 0; i < 4; ++i) pthread_join(tids[i], nullptr);
        CHECK(mt_ok.load(), "ZstdSeekIndex 4-thread concurrent ReadRange mismatch");

        zidx.Close();
        ::close(src_fd);
        ::unlink(zidx_path);
        ::unlink(comp_path);
        std::printf("  PASS (ZstdSeekIndex .zidx single-frame + random + 4-thread bit-exact OK)\n");
    }
}

void TestPhase2ShaderRecompilerPorts() {
    std::printf("[TEST] Phase 2 SM86 native compiler (FSEL, SGXT, FRND.F16, I2F, SHF, F2I, CALL/RET, barriers, bindless cbuf, atomics)...\n");
    struct Instruction { uint32_t words[4]; };

    constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
    constexpr Instruction kNop{{0x00007918u, 0u, 0u, 0u}};

    auto compile_cs = [](const Instruction* insns, size_t count, const char* label,
                         uint32_t wg_x = 32u, uint32_t wg_y = 1u, uint32_t wg_z = 1u,
                         uint32_t smem = 0x1000u) -> shader::Switch2SpirvOutput {
        shader::ShaderEnvContext env{};
        env.workgroup_size[0] = wg_x;
        env.workgroup_size[1] = wg_y;
        env.workgroup_size[2] = wg_z;
        env.shared_mem_size = smem;
        const shader::ProgramView view{
            reinterpret_cast<const uint8_t*>(insns),
            count * sizeof(Instruction),
            0x10000000ull,
            shader::ProgramIsa::Sm86,
            shader::ProgramStage::Compute,
        };
        auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "%s: native compile failed: %s", label, out.error);
        if (out.ok) {
            std::string serr;
            CHECK(ValidateSpirv(out.spirv, &serr), "%s: SPIR-V invalid: %s", label, serr.c_str());
        }
        return out;
    };

    // SGXT (0x21a), FRND.F16 RM/RP (0x307), I2F (0x306) H0/H1/U16.RZ/U32.RZ,
    // SHF (0x819/0x419/0x219), USHF (0x899), BMSK (0x21b), F2I (0x305), F2F (0x304),
    // FMUL (0x220), F2FP (0x23e), FSEL (0xc08/0x208), BRA.U (0x547)
    {
        constexpr Instruction kFsel{{0x20207208u, 0x00000005u, 0x07800000u, 0x000fca00u}};
        constexpr Instruction kSgxt{{0x1510721au, 16u, 0u, 0u}};
        constexpr Instruction kFloorF16{{0x000e7307u, 0x00000006u, 0x00104800u, 0x001e3000u}};
        constexpr Instruction kCeilF16{{0x000e7307u, 0x00000006u, 0x00108800u, 0x001e3000u}};
        constexpr Instruction kI2fH0{{0x00287306u, 0x00000028u, 0x00100800u, 0x000fe200u}};
        constexpr Instruction kI2fH1{{0x00287306u, 0x10000028u, 0x00100800u, 0x000fe200u}};
        constexpr Instruction kI2fF32U16Rz{{0x00307306u, 0x00000028u, 0x0010d000u, 0x000e2200u}};
        constexpr Instruction kI2fF32U32Rz{{0x00307306u, 0x00000028u, 0x0020d000u, 0x000e2200u}};
        constexpr Instruction kShfWrap{{0xff0c7819u, 33u, 0x00011e0cu, 0x008fc800u}};
        constexpr Instruction kShfClamp{{0xff0c7819u, 32u, 0x0001160cu, 0x008fc800u}};
        constexpr Instruction kShfR419{{0xff067419u, 0x0000000au, 0x00011e05u, 0x000fc200u}};
        constexpr Instruction kShfLS32{{0x00007819u, 0x00000002u, 0x00000cffu, 0x000fc800u}};
        constexpr Instruction kShfLU64{{0x060d7819u, 0x00000005u, 0x00000affu, 0x000fc400u}};
        constexpr Instruction kShfLU64Hi{{0x060d7819u, 0x00000025u, 0x00000affu, 0x000fc400u}};
        constexpr Instruction kUshfLS32W{{0x00017899u, 0x00000004u, 0x08000c3fu, 0x001fc200u}};
        constexpr Instruction kF2iF32NonNtz{{0x00037305u, 0x00000003u, 0x0021d100u, 0x001e0200u}};
        constexpr Instruction kF2iF16NonNtz{{0x00027305u, 0x00000001u, 0x0010d100u, 0x001e0200u}};
        constexpr Instruction kShfLU64Hi35{{0x02077819u, 0x00000023u, 0x00010affu, 0x000fc200u}};
        constexpr Instruction kShfLS32Reg{{0x02037219u, 0x00000003u, 0x00000cffu, 0x003fc600u}};
        constexpr Instruction kBmskWrap{{0x0609721bu, 0x00000007u, 0x00000800u, 0x000fc200u}};
        constexpr Instruction kF2fF32F16H1{{0x00027304u, 0x10000001u, 0x00101000u, 0x001e0200u}};
        constexpr Instruction kFmulDnz{{0x04037220u, 0x00000003u, 0x004010ffu, 0x003fca00u}};
        constexpr Instruction kF2fpRz{{0x0303723eu, 0x00000002u, 0x000180ffu, 0x003fc400u}};
        constexpr Instruction kBraUZero{{0x08007547u, 0x00000001u, 0x0b800000u, 0x003fc200u}};

        const Instruction alu_prog[] = {
            kFsel, kSgxt, kFloorF16, kCeilF16,
            kI2fH0, kI2fH1, kI2fF32U16Rz, kI2fF32U32Rz,
            kShfWrap, kShfClamp, kShfR419, kShfLS32, kShfLU64, kShfLU64Hi,
            kUshfLS32W, kF2iF32NonNtz, kF2iF16NonNtz, kShfLU64Hi35, kShfLS32Reg,
            kBmskWrap, kF2fF32F16H1, kFmulDnz, kF2fpRz, kBraUZero, kExit,
        };
        compile_cs(alu_prog, std::size(alu_prog), "SM86 Phase 2 ALU/convert/shift/BRA.U");
    }

    // Directed-rounding FMUL.FTZ.RP / FMUL.FTZ.RM: verify Directed() decorates BOTH
    // OpFConvert (F64->F32 and F32->F64) with NoContraction so NIR cannot collapse
    // f2f64(f2f32(exact)) -> exact and delete the directed-rounding adjustment.
    {
        auto verify_fconvert_precise = [](const std::vector<uint32_t>& spv, const char* label) {
            std::unordered_set<uint32_t> no_contraction_ids;
            uint32_t fconvert_total = 0u;
            uint32_t fconvert_precise = 0u;
            size_t i = 5u;
            while (i < spv.size()) {
                const uint32_t wc = spv[i] >> 16;
                const uint32_t op = spv[i] & 0xFFFFu;
                if (wc == 0u || i + wc > spv.size()) break;
                if (op == 71u && wc >= 3u && spv[i + 2u] == 42u) {
                    no_contraction_ids.insert(spv[i + 1u]);
                } else if (op == 115u && wc >= 4u) { // OpFConvert
                    ++fconvert_total;
                    if (no_contraction_ids.count(spv[i + 2u])) ++fconvert_precise;
                }
                i += wc;
            }
            CHECK(fconvert_total >= 4u && fconvert_precise == fconvert_total,
                  "%s: expected all %u Directed() OpFConvert ops decorated NoContraction (got %u)",
                  label, fconvert_total, fconvert_precise);
        };
        // Load R0, R1 from SSBO so FMUL.FTZ.RP / FMUL.FTZ.RM stay live, then store results back.
        constexpr Instruction kLdcBase{{0x000a7b82u | (255u << 24), 0u, (5u << 9), 0u}};
        constexpr Instruction kLdg01{{0x0a007981u, 0u, (5u << 9), 0u}};
        // FMUL.FTZ.RP R2, R0, R1 (scale=4, ftz=1, round=2) & FMUL.FTZ.RM R3, R0, R1 (round=1)
        constexpr Instruction kFmulFtzRp{{0x00027220u, 0x00000001u, 0x004180ffu, 0x003fca00u}};
        constexpr Instruction kFmulFtzRm{{0x00037220u, 0x00000001u, 0x004140ffu, 0x003fca00u}};
        constexpr Instruction kStg23{{0x0a007986u, 2u | (8u << 8), (5u << 9), 0u}};
        const Instruction dir_prog[] = {kLdcBase, kLdg01, kFmulFtzRp, kFmulFtzRm, kStg23, kExit};
        const auto saved_fc = shader::native_cache::GetHostFloatControls();
        for (bool ftz32 : {false, true}) {
            shader::HostFloatControls fc = saved_fc;
            fc.fp32_denorm_flush = ftz32;
            shader::SetHostFloatControls(fc);
            const auto out = compile_cs(dir_prog, std::size(dir_prog),
                                        ftz32 ? "SM86 Directed FMUL.FTZ.RP/RM (hw_ftz)"
                                              : "SM86 Directed FMUL.FTZ.RP/RM (no_ftz)");
            if (out.ok) verify_fconvert_precise(out.spirv, ftz32 ? "SM86 Directed hw_ftz" : "SM86 Directed");
        }
        shader::SetHostFloatControls(saved_fc);
    }

    // Callee CALL.REL.NOINC + RET.REL.NODEC
    {
        // [0] MOV R6, 0x20 (return PC = index 2 = 0x20)
        // [1] CALL.REL.NOINC +0x10 (target index 3 = 0x30)
        // [2] EXIT
        // [3] IMAD.MOV.U32 R40, RZ, RZ, -1
        // [4] RET.REL.NODEC R6, -0x50 (4*16 + 16 - 0x50 + 0x20 == 0x20 == caller_pc + 16)
        constexpr Instruction kMovLink{{0x00067802u, 0x00000020u, 0x00000f00u, 0x000fe200u}};
        constexpr Instruction kCallRel{{0x00007944u, 0x00000010u, 0x03c00000u, 0x000fe200u}};
        constexpr Instruction kWriteR40{{0xff28b424u, 0xffffffffu, 0x078e00ffu, 0x000fe400u}};
        constexpr Instruction kRetR6{{0x06007950u, 0xffffffb0u, 0x03c3ffffu, 0x000fea00u}};
        const Instruction call_prog[] = {kMovLink, kCallRel, kExit, kWriteR40, kRetR6};
        compile_cs(call_prog, std::size(call_prog), "SM86 CALL/RET");
    }

    // SHF.R.U32.C.HI + I2F.F16.U16 + FRND.F16.RM + WARPSYNC/BSYNC/BREAK barrier semantics
    {
        constexpr Instruction kMovConst{{0x000c7802u, 0x80000001u, 0x00000f00u, 0x000fe200u}};
        constexpr Instruction kShfConst{{0xff0c7819u, 32u, 0x0001160cu, 0x008fc800u}};
        constexpr Instruction kI2fConst{{0x00067306u, 0x0000000cu, 0x00100800u, 0x000fe200u}};
        constexpr Instruction kFrndConst{{0x000e7307u, 0x00000006u, 0x00104800u, 0x001e3000u}};
        const Instruction const_prog[] = {kMovConst, kShfConst, kI2fConst, kFrndConst, kExit};
        compile_cs(const_prog, std::size(const_prog), "SM86 SHF+I2F+FRND");

        constexpr Instruction kWarpsyncImm{{0x00007948u, 0xffffffffu, 0x03800000u, 0x000fe200u}};
        constexpr Instruction kBsyncB0{{0x00007941u, 0x00000000u, 0x03800000u, 0x000fea00u}};
        constexpr Instruction kStsRz{{0xff007388u, 0x000000ffu, 0x00000800u, 0x000fe200u}};
        constexpr Instruction kLdsR3{{0xff037984u, 0x00000000u, 0x00000800u, 0x000e2200u}};
        const Instruction bar_prog[] = {kStsRz, kBsyncB0, kLdsR3, kWarpsyncImm, kExit};

        // Single-warp compute (8x4x1): BSYNC+smem & WARPSYNC emit OpMemoryBarrier (225) and 0 OpControlBarrier (224).
        const auto sw_out = compile_cs(bar_prog, std::size(bar_prog), "SM86 single-warp BSYNC+WARPSYNC", 8u, 4u, 1u);
        if (sw_out.ok) {
            size_t ctrl_barriers = 0u, mem_barriers = 0u;
            for (size_t i = 5u; i < sw_out.spirv.size();) {
                const uint32_t wc = sw_out.spirv[i] >> 16;
                const uint32_t op = sw_out.spirv[i] & 0xFFFFu;
                if (wc == 0u || i + wc > sw_out.spirv.size()) break;
                if (op == 224u) ++ctrl_barriers;
                if (op == 225u) ++mem_barriers;
                i += wc;
            }
            CHECK(ctrl_barriers == 0u && mem_barriers >= 2u,
                  "Single-warp BSYNC+WARPSYNC expected 0 ctrl and >=2 mem barriers, got ctrl=%zu mem=%zu",
                  ctrl_barriers, mem_barriers);
        }

        // Multi-warp compute (64x1x1): WARPSYNC emits Subgroup OpControlBarrier (224).
        const auto mw_out = compile_cs(bar_prog, std::size(bar_prog), "SM86 multi-warp WARPSYNC", 64u, 1u, 1u);
        if (mw_out.ok) {
            size_t ctrl_barriers = 0u;
            for (size_t i = 5u; i < mw_out.spirv.size();) {
                const uint32_t wc = mw_out.spirv[i] >> 16;
                const uint32_t op = mw_out.spirv[i] & 0xFFFFu;
                if (wc == 0u || i + wc > mw_out.spirv.size()) break;
                if (op == 224u) ++ctrl_barriers;
                i += wc;
            }
            CHECK(ctrl_barriers >= 1u, "Multi-warp WARPSYNC expected >=1 OpControlBarrier, got %zu", ctrl_barriers);
        }

        // Single-warp BSYNC (0x941) must stop scanning at function_limit and never walk into
        // an unmapped guard page when ProgramView::size spans beyond the terminal EXIT.
        {
            const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
            void* guarded = ::mmap(nullptr, page_sz * 2u, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            CHECK(guarded != MAP_FAILED, "mmap failed for single-warp BSYNC guard-page test");
            if (guarded != MAP_FAILED) {
                CHECK(::mprotect(static_cast<uint8_t*>(guarded) + page_sz, page_sz, PROT_NONE) == 0,
                      "mprotect PROT_NONE failed for guard page");
                const size_t prog_bytes = sizeof(bar_prog);
                uint8_t* tail = static_cast<uint8_t*>(guarded) + page_sz - prog_bytes;
                std::memcpy(tail, bar_prog, prog_bytes);
                shader::ShaderEnvContext env{};
                env.workgroup_size[0] = 32u;
                env.workgroup_size[1] = 1u;
                env.workgroup_size[2] = 1u;
                env.shared_mem_size = 0x1000u;
                shader::ProgramView view{tail, 0x100000u, 0x1438fffb0ull,
                                         shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};
                const auto gp_out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
                CHECK(gp_out.ok && !gp_out.spirv.empty(),
                      "Single-warp BSYNC right before guard page failed: %s", gp_out.error);
                if (gp_out.ok) {
                    std::string val_err;
                    CHECK(ValidateSpirv(gp_out.spirv, &val_err),
                          "Single-warp BSYNC guard-page spirv-val failed: %s", val_err.c_str());
                }
                ::munmap(guarded, page_sz * 2u);
            }
        }
    }

    // SM86 PointerRank: IADD3 adding a scalar cbuf offset (4B- or 8B-aligned) to an IADD3.X-paired
    // 64-bit SSBO base pointer must preserve the real SSBO base and never fabricate a bogus SSBO.
    {
        auto make_iadd3_cb = [](uint32_t rd, uint32_t ra, uint32_t bank, uint32_t off,
                                bool extended, uint32_t p_out, uint32_t p_in) -> Instruction {
            const uint32_t w0 = 0x7a10u | (rd << 16) | (ra << 24);
            const uint32_t w1 = ((off & 0xffffu) << 6) | ((bank & 0x1fu) << 22);
            const uint32_t w2 = 0xffu | (extended ? (1u << 10) : 0u) | (15u << 13) |
                                ((p_out & 7u) << 17) | (7u << 20) | ((p_in & 15u) << 23);
            return Instruction{{w0, w1, w2, 0u}};
        };
        constexpr Instruction kLdg64{{0x7981u | (6u << 16) | (4u << 24), 0u, (1u << 8) | (5u << 9), 0u}};
        constexpr Instruction kLdcOut{{0x000a7b82u | (255u << 24), (0x720u << 6), (5u << 9), 0u}};
        constexpr Instruction kStg64{{0x7986u | (10u << 24), 6u, (1u << 8) | (5u << 9), 0u}};

        for (uint32_t scalar_off : {0x70cu, 0x708u}) {
            const Instruction ptr_prog[] = {
                make_iadd3_cb(0u, 255u, 0u, scalar_off, false, 7u, 15u), // R0 = scalar_off (c[0][0x70c/0x708])
                make_iadd3_cb(4u, 0u, 0u, 0x700u, false, 0u, 15u),       // R4 = R0 + c[0][0x700], P0 = carry
                make_iadd3_cb(5u, 255u, 0u, 0x704u, true, 7u, 0u),       // R5 = 0 + c[0][0x704] + P0
                kLdg64,
                kLdcOut,
                kStg64,
                kExit,
            };
            const auto out = compile_cs(ptr_prog, std::size(ptr_prog), "SM86 IADD3 64-bit ptr vs cbuf scalar");
            if (out.ok) {
                CHECK(out.ssbo_count == 2u,
                      "Expected 2 SSBOs (0x700 & 0x720) for scalar_off=0x%x, got %u",
                      scalar_off, out.ssbo_count);
                bool has_src = false, has_dst = false, has_bogus = false;
                for (const auto& b : out.bindings) {
                    if (b.type != 1) continue;
                    if (b.cbuf_index == 0u && b.cbuf_offset == 0x700u) has_src = true;
                    if (b.cbuf_index == 0u && b.cbuf_offset == 0x720u) has_dst = true;
                    if (b.cbuf_index == 0u && b.cbuf_offset == scalar_off) has_bogus = true;
                }
                CHECK(has_src && has_dst && !has_bogus,
                      "Bad SSBO binding for scalar_off=0x%x (src=%d dst=%d bogus=%d)",
                      scalar_off, int(has_src), int(has_dst), int(has_bogus));
            }
        }
    }

    // SM86 bindless-cbuf ALU operands (cx[URn][off]) + shared-memory atomics (ATOMS/ATOMS.CAS)
    {
        constexpr Instruction kUldc64Ur4{{
            0x7ab9u | (4u << 16) | (63u << 24),
            (0x540u << 6) | (17u << 22),
            (5u << 9),
            0u,
        }};
        constexpr Instruction kImadBindless{{
            0x7624u | (0u << 16) | (255u << 24),
            4u | (0x10u << 6),
            0x078e00ffu | (1u << 27),
            0u,
        }};
        constexpr Instruction kFaddBindless{{
            0x7621u | (1u << 16) | (0u << 24),
            4u | (0x20u << 6),
            (1u << 27),
            0u,
        }};
        constexpr Instruction kFfmaBindless{{
            0x7623u | (2u << 16) | (1u << 24),
            4u | (0x30u << 6),
            0u | (1u << 27),
            0u,
        }};
        // Keep R2 live via STG.E.32 [R10], R2 (SSBO at c[0][0x40])
        constexpr Instruction kLdcOut{{0x000a7b82u | (255u << 24), (0x40u << 6), (5u << 9), 0u}};
        constexpr Instruction kStgOut{{0x00007986u | (10u << 24), 2u, (4u << 9), 0u}};
        const Instruction bl_prog[] = {kUldc64Ur4, kImadBindless, kFaddBindless, kFfmaBindless,
                                       kLdcOut, kStgOut, kExit};
        const auto bl_out = compile_cs(bl_prog, std::size(bl_prog), "SM86 bindless-cbuf ALU");
        if (bl_out.ok) {
            bool saw_bindless_ssbo = false;
            for (const auto& b : bl_out.bindings) {
                if (shader::IsBindlessCbufBinding(b) && b.cbuf_index == 17u && b.cbuf_offset == 0x540u) {
                    saw_bindless_ssbo = true;
                }
            }
            CHECK(saw_bindless_ssbo, "Expected bindless cbuf SSBO binding from cx[UR4][off]");
        }

        constexpr Instruction kAtomsCasU32{{0x0204738du, 0x00000003u, 0x00000005u, 0x000e0200u}};
        constexpr Instruction kAtomsCasU64{{0x0204738du, 0x00000006u, 0x00000408u, 0x000e0200u}};
        constexpr Instruction kAtomsUgprAdd{{0x0204798cu, 0x00000003u, 0x08000000u, 0x000e0200u}};
        constexpr Instruction kAtomsUgprAddU64{{0x0204798cu, 0x00000006u, 0x08000400u, 0x000e0200u}};
        const Instruction atoms_prog[] = {
            kNop, kAtomsCasU32, kAtomsCasU64, kAtomsUgprAdd, kAtomsUgprAddU64, kExit,
        };
        compile_cs(atoms_prog, std::size(atoms_prog), "SM86 ATOMS / ATOMS.CAS");
    }

    // Negative check: unresolved global reduction (RED.E.U64 RZ without SSBO descriptor) rejects cleanly
    {
        constexpr Instruction kRedU64Rz{{0x0cff798eu, 0x000000ffu, 0x0010e500u, 0x000fea00u}};
        const Instruction bad_prog[] = {kRedU64Rz, kExit};
        shader::ShaderEnvContext env{};
        env.workgroup_size[0] = 32u;
        const shader::ProgramView view{
            reinterpret_cast<const uint8_t*>(bad_prog), sizeof(bad_prog),
            0x10000000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
        };
        const auto rej = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(!rej.ok, "Unresolved RED.E.U64 RZ must reject cleanly");
    }

    // Test 18B: HandleProgram boolean constants from uniform carry chain (UIADD3 + UIADD3.X -> LDG -> SUST.P)
    {
        const Instruction hp_bool_prog[] = {
            {{0x00047ab9u, 0x00003800u, 0x00000a00u, 0x000fe200u}}, // ULDC.64 UR4, c[0][0xe0]
            {{0x04047890u, 0x00000080u, 0x0ff1e03fu, 0x000fc800u}}, // UIADD3 UR4, UP0, UR4, 0x80, URZ
            {{0x3f057290u, 0x00000005u, 0x087fe43fu, 0x000fe400u}}, // UIADD3.X UR5, URZ, UR5, URZ, UP0, !UPT
            {{0x00007c02u, 0x00000004u, 0x08000f00u, 0x000fc800u}}, // MOV R0, UR4
            {{0x00017c02u, 0x00000005u, 0x08000f00u, 0x000fca00u}}, // MOV R1, UR5
            {{0x003a7381u, 0xffffb000u, 0x001ea900u, 0x00052200u}}, // LDG.E.STRONG.SM R58, [R0+-0x50]
            {{0x2500799cu, 0x2000000cu, 0x00100f3au, 0x010fe200u}}, // SUST.P.1D_BUFFER [R37], R12, R58
            kExit,
        };
        const auto out = compile_cs(hp_bool_prog, std::size(hp_bool_prog), "SM86 HandleProgram bool constants");
        CHECK(out.ok, "Test 18B failed: %s", out.error);
        CHECK(out.handle_programs.size() == 1u,
              "Test 18B expected 1 handle program, got %zu", out.handle_programs.size());
        constexpr uint64_t kBaseVa = 0x0000000100001000ull;
        constexpr uint32_t kWantHandle = 0x00001234u;
        const uint32_t got = shader::descriptor::EvaluatePlan(
            out.handle_programs[0],
            [](uint32_t bank, uint32_t off) -> uint32_t {
                if (bank == 0u && off == 0xe0u) return static_cast<uint32_t>(kBaseVa);
                if (bank == 0u && off == 0xe4u) return static_cast<uint32_t>(kBaseVa >> 32);
                return 0u;
            },
            [](uint64_t va) -> uint32_t {
                return (va == kBaseVa + 0x80u - 0x50u) ? kWantHandle : 0u;
            });
        CHECK(got == kWantHandle, "Test 18B EvaluatePlan got 0x%x want 0x%x", got, kWantHandle);
    }

    // Test 18C: Unrolled 70-bin sequential early-exit chain (stop > target wrapped by OpLoopMerge)
    {
        constexpr size_t kBins = 70u;
        constexpr size_t kBinInsns = 4u;
        const size_t end_idx = kBins * kBinInsns;
        std::vector<Instruction> bins;
        bins.reserve(end_idx + 1u);
        for (size_t b = 0; b < kBins; ++b) {
            const int32_t rel_next1 = static_cast<int32_t>((kBinInsns - 1u) * 16u);
            const int32_t rel_next2 = static_cast<int32_t>((kBinInsns - 2u) * 16u);
            const int32_t rel_end = static_cast<int32_t>((end_idx - (b * kBinInsns + 2u) - 1u) * 16u);
            bins.push_back({{0x00008947u, static_cast<uint32_t>(rel_next1), 0x03800000u, 0x000fea00u}}); // @!P0 BRA next_bin
            bins.push_back({{0x00009947u, static_cast<uint32_t>(rel_next2), 0x03800000u, 0x000fea00u}}); // @!P1 BRA next_bin
            bins.push_back({{0x00008947u, static_cast<uint32_t>(rel_end), 0x03800000u, 0x000fea00u}});   // @!P0 BRA common_end
            bins.push_back(kNop);
        }
        bins.push_back(kExit);
        const auto out = compile_cs(bins.data(), bins.size(), "SM86 70-bin unrolled early-exit chain");
        CHECK(out.ok, "Test 18C failed: %s", out.error);
    }

    // Wave 21: SM86 LDTRAM.AB / LDTRAM.C + IPA.PASS.OFFSET + BaryCoordKHR (a[0x3b8]/a[0x3bc])
    {
        std::vector<uint8_t> fs_bytes(128u + 6u * 16u, 0u);
        uint32_t sph[32]{};
        sph[18] = 0xFu; // RT0 RGBA output
        std::memcpy(fs_bytes.data(), sph, sizeof(sph));
        const uint32_t code[6][4] = {
            {0x3f0c73adu, 0x00000000u, 0x0800002cu, 0x000ee200u}, // LDTRAM.AB R12, a[0xb0]
            {0x3f0273adu, 0x00000000u, 0x0800012cu, 0x000ee200u}, // LDTRAM.C R2, a[0xb0]
            {0x00207326u, 0x0000000eu, 0x000e201fu, 0x000e6200u}, // IPA.PASS.OFFSET R32, a[0x7c], R14
            {0x001a7326u, 0x0000000eu, 0x000e20eeu, 0x000e6200u}, // IPA.PASS.OFFSET R26, a[0x3b8], R14
            {0x00187326u, 0x0000000eu, 0x000e20efu, 0x00026200u}, // IPA.PASS.OFFSET R24, a[0x3bc], R14
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        std::memcpy(fs_bytes.data() + 128u, code, sizeof(code));
        shader::CompileInput in{};
        in.program.bytes = fs_bytes.data();
        in.program.size = fs_bytes.size();
        in.program.gpu_va = 0x20000000ull;
        in.program.isa = shader::ProgramIsa::Sm86;
        in.program.stage = shader::ProgramStage::Fragment;
        shader::native::StageLink link{};
        const auto out = shader::native::CompileStage(in, link);
        CHECK(out.ok, "Wave 21 LDTRAM compile failed: %s", out.error);
        std::string spv_err;
        CHECK(ValidateSpirv(out.spirv, &spv_err), "Wave 21 LDTRAM SPIR-V invalid: %s", spv_err.c_str());
        bool has_cap = false, has_per_vtx = false, has_bary = false, has_ext = false;
        size_t pos = 5u;
        while (pos < out.spirv.size()) {
            const uint32_t hdr = out.spirv[pos];
            const uint32_t wc = hdr >> 16;
            const uint32_t op = hdr & 0xFFFFu;
            if (wc == 0u || pos + wc > out.spirv.size()) break;
            if (op == 17u && wc >= 2u && out.spirv[pos + 1u] == 5284u) has_cap = true; // FragmentBarycentricKHR
            if (op == 71u && wc >= 3u && out.spirv[pos + 2u] == 5285u) has_per_vtx = true; // PerVertexKHR
            if (op == 71u && wc >= 4u && out.spirv[pos + 2u] == 11u && out.spirv[pos + 3u] == 5286u) has_bary = true; // BuiltIn BaryCoordKHR
            if (op == 10u && wc >= 2u) {
                const char* s = reinterpret_cast<const char*>(&out.spirv[pos + 1u]);
                if (std::strstr(s, "SPV_KHR_fragment_shader_barycentric") != nullptr) has_ext = true;
            }
            pos += wc;
        }
        CHECK(has_ext && has_cap && has_per_vtx && has_bary,
              "Wave 21 LDTRAM missing SPIR-V markers: ext=%d cap=%d per_vtx=%d bary=%d",
              int(has_ext), int(has_cap), int(has_per_vtx), int(has_bary));
    }

    // Wave 21B: SM86 bindless cbuf table pointer (CbufTablePtr) + per-stage push-constant slots
    {
        auto make_stage_bytes = [](const uint32_t (*insns)[4], size_t n, uint32_t sph18) {
            std::vector<uint8_t> bytes(128u + n * 16u, 0u);
            uint32_t sph[32]{};
            sph[18] = sph18;
            std::memcpy(bytes.data(), sph, sizeof(sph));
            std::memcpy(bytes.data() + 128u, insns, n * 16u);
            return bytes;
        };
        const uint32_t ok_code[12][4] = {
            {0xff017b82u, 0x00000000u, 0x00000800u, 0x000fc600u}, // LDC R1, c[0][RZ] (dynamic index)
            {0x00047ab9u, 0x06000200u, 0x00000a00u, 0x000fc600u}, // ULDC.64 UR4, c[0x18][0x8]
            {0x01027819u, 0x00000003u, 0x000006ffu, 0x000fc800u}, // SHF.L.U32 R2, R1, 0x3, RZ
            {0xff037819u, 0x0000001fu, 0x00011402u, 0x000fcc00u}, // SHF.R.S32.HI R3, RZ, 0x1f, R2
            {0x02027981u, 0x00000004u, 0x0c1eab00u, 0x000ee200u}, // LDG.E.64.STRONG.SM R2, [R2.64+UR4]
            {0x020473c2u, 0x00000000u, 0x000e0000u, 0x004e3000u}, // R2UR UR4, R2
            {0x04007582u, 0x00000400u, 0x08000a06u, 0x0000a200u}, // LDC.64 R0, cx[UR4][R6+0x10] (live out!)
            {0x02087819u, 0x00000004u, 0x000006ffu, 0x000fc800u}, // SHF.L.U32 R8, R2, 0x4, RZ (decode desc VA)
            {0x00067882u, 0x0000002cu, 0x00000000u, 0x000fe400u}, // UMOV UR6, 0x2c
            {0x08027981u, 0x00000006u, 0x0c1e8900u, 0x00012800u}, // LDG.E.CONSTANT R2, [R8.64+UR6] (b76=0, live out!)
            {0xff007322u, 0x00007000u, 0x00000cffu, 0x000fe200u}, // AST.64 a[0x70], R0, RZ (export R0..R3)
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        auto vs_bytes = make_stage_bytes(ok_code, 12u, 0u);
        auto fs_bytes = make_stage_bytes(ok_code, 12u, 0xFu);
        // Drop the AST export (insn 10) for FS so FS only exports R0..R3 via sph[18]=0xf.
        std::memcpy(fs_bytes.data() + 128u + 10u * 16u, &ok_code[11], 16u);
        fs_bytes.resize(128u + 11u * 16u);
        shader::native::GraphicsSources srcs{};
        srcs.vertex = {vs_bytes.data(), vs_bytes.size(), 0x20000000ull, shader::ProgramIsa::Sm86,
                       shader::ProgramStage::Vertex};
        srcs.fragment = {fs_bytes.data(), fs_bytes.size(), 0x20001000ull, shader::ProgramIsa::Sm86,
                         shader::ProgramStage::Fragment};
        shader::ShaderEnvContext env{};
        const auto pair = shader::native::LinkGraphics(srcs, env);
        CHECK(pair.ok, "Wave 21B LinkGraphics failed: %s", pair.error);
        std::string vs_err, fs_err;
        CHECK(ValidateSpirv(pair.vs_spirv, &vs_err), "Wave 21B VS SPIR-V invalid: %s", vs_err.c_str());
        CHECK(ValidateSpirv(pair.fs_spirv, &fs_err), "Wave 21B FS SPIR-V invalid: %s", fs_err.c_str());
        uint32_t tbl_mask = 0u, tbl_cnt = 0u;
        for (const auto& b : pair.bindings) {
            if (shader::IsBindlessCbufTableBinding(b)) {
                CHECK(b.cbuf_index == 17u && b.cbuf_offset == 8u,
                      "Wave 21B unexpected table binding c[%u][%u]", b.cbuf_index, b.cbuf_offset);
                tbl_mask |= b.stage_mask;
                ++tbl_cnt;
            }
        }
        CHECK(tbl_cnt == 2u && tbl_mask == 3u,
              "Wave 21B expected 2 per-stage bindless table bindings (mask=3), got cnt=%u mask=%u",
              tbl_cnt, tbl_mask);
        // Verify VS reads push constant word 8 (offset 32) and FS reads push constant word 10 (offset 40).
        auto has_push_word = [](const std::vector<uint32_t>& spv, uint32_t word_idx) {
            std::unordered_map<uint32_t, uint32_t> consts;
            size_t pos = 5u;
            while (pos < spv.size()) {
                const uint32_t hdr = spv[pos];
                const uint32_t wc = hdr >> 16;
                const uint32_t op = hdr & 0xFFFFu;
                if (wc == 0u || pos + wc > spv.size()) break;
                if (op == 43u && wc == 4u) consts[spv[pos + 2u]] = spv[pos + 3u]; // OpConstant
                if (op == 65u && wc == 5u) { // OpAccessChain
                    auto it = consts.find(spv[pos + 4u]);
                    if (it != consts.end() && it->second == word_idx) return true;
                }
                pos += wc;
            }
            return false;
        };
        auto has_const_u32 = [](const std::vector<uint32_t>& spv, uint32_t val) {
            size_t pos = 5u;
            while (pos < spv.size()) {
                const uint32_t hdr = spv[pos];
                const uint32_t wc = hdr >> 16;
                const uint32_t op = hdr & 0xFFFFu;
                if (wc == 0u || pos + wc > spv.size()) break;
                if (op == 43u && wc == 4u && spv[pos + 3u] == val) return true; // OpConstant
                pos += wc;
            }
            return false;
        };
        CHECK(has_push_word(pair.vs_spirv, 8u) && has_push_word(pair.fs_spirv, 10u),
              "Wave 21B push-constant slot mismatch (expected VS=8, FS=10)");
        CHECK(has_const_u32(pair.vs_spirv, 0x2cu) && has_const_u32(pair.fs_spirv, 0x2cu),
              "Wave 21C constant UR offset 0x2c was dropped by descriptor_pair");

        // Negative test: feeding an unshifted CbufTablePtr directly into a regular LDG must reject.
        const uint32_t bad_code[7][4] = {
            {0xff017b82u, 0x00000000u, 0x00000800u, 0x000fc600u}, // LDC R1, c[0][0] (dynamic index)
            {0x00047ab9u, 0x06000200u, 0x00000a00u, 0x000fc600u}, // ULDC.64 UR4, c[0x18][0x8]
            {0x01027819u, 0x00000003u, 0x000006ffu, 0x000fc800u}, // SHF.L.U32 R2, R1, 0x3, RZ
            {0xff037819u, 0x0000001fu, 0x00011402u, 0x000fcc00u}, // SHF.R.S32.HI R3, RZ, 0x1f, R2
            {0x02027981u, 0x00000004u, 0x0c1eab00u, 0x000ee200u}, // LDG.E.64.STRONG.SM R2, [R2.64+UR4]
            {0x02007381u, 0x00000000u, 0x001e8900u, 0x000ee200u}, // LDG.E.CONSTANT R0, [R2] (live frag output)
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        auto bad_bytes = make_stage_bytes(bad_code, 7u, 0xFu);
        shader::CompileInput bad_in{};
        bad_in.program = {bad_bytes.data(), bad_bytes.size(), 0x20002000ull, shader::ProgramIsa::Sm86,
                          shader::ProgramStage::Fragment};
        shader::native::StageLink bad_link{};
        const auto bad_out = shader::native::CompileStage(bad_in, bad_link);
        std::string bda21_err;
        bool has_bda21 = false;
        for (const auto& b : bad_out.bindings) {
            if (shader::IsBdaSpanTableBinding(b)) has_bda21 = true;
            else CHECK(b.indirect_offset == UINT32_MAX || shader::IsBdaBufferTableBinding(b),
                       "Wave 21B must not silently emit fixed indirect_offset=0x%x", b.indirect_offset);
        }
        CHECK(bad_out.ok && has_bda21,
              "Wave 21B dynamic fragment pointer load must lower via BDA span table (ok=%d bda=%d err=%s)",
              bad_out.ok ? 1 : 0, has_bda21 ? 1 : 0, bad_out.error);
        CHECK(ValidateSpirv(bad_out.spirv, &bda21_err), "Wave 21B BDA SPIR-V invalid: %s", bda21_err.c_str());
    }

    // Wave 22A/22B/22C: FixedVa indirect, IMAD.WIDE constant FixedVa, and Add3 parent-relative offset
    {
        auto compile_cs_words = [&](const uint32_t (*insns)[4], size_t n, const char* label) {
            shader::CompileInput in{};
            in.program.bytes = reinterpret_cast<const uint8_t*>(insns);
            in.program.size = n * 16u;
            in.program.gpu_va = 0x30000000ull;
            in.program.isa = shader::ProgramIsa::Sm86;
            in.program.stage = shader::ProgramStage::Compute;
            const auto out = shader::CompileComputeWith(in, shader::CompilerBackend::Native);
            CHECK(out.ok, "%s failed: %s", label, out.error);
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "%s SPIR-V invalid: %s", label, err.c_str());
            return out;
        };

        // 22A: UMOV UR6:UR7 = 0x1cb1e7000 -> LDG.E.64 R2, [UR6+0x28] -> IMAD.WIDE R4, R0, 4, R2 -> LD.E R6, [R4]
        const uint32_t cs_22a[9][4] = {
            {0x00007919u, 0x00000000u, 0x00002100u, 0x000e2800u}, // S2R R0, SR_TID.X
            {0x00047ab9u, 0x00000000u, 0x00000a00u, 0x000fe400u}, // ULDC.64 UR4, c[0x0][0x0]
            {0x00067882u, 0xcb1e7000u, 0x00000000u, 0x000fe400u}, // UMOV UR6, 0xcb1e7000
            {0x00077882u, 0x00000001u, 0x00000000u, 0x000fe400u}, // UMOV UR7, 0x1
            {0xff027981u, 0x00002806u, 0x0c1eab00u, 0x000ea200u}, // LDG.E.64.STRONG.SM R2, [UR6+0x28]
            {0x00047825u, 0x00000004u, 0x078e0002u, 0x044fe200u}, // IMAD.WIDE R4, R0, 0x4, R2
            {0x04067980u, 0x00000000u, 0x0010a900u, 0x000ea200u}, // LD.E.STRONG.SM R6, [R4]
            {0xff007986u, 0x00000006u, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R6
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        const auto out_22a = compile_cs_words(cs_22a, 9u, "Wave 22A FixedVa indirect");
        bool saw_ind = false;
        for (const auto& b : out_22a.bindings) {
            if (shader::IsFixedGpuVaBinding(b) && shader::IsFixedGpuVaIndirect(b) &&
                shader::FixedGpuVaOf(b) == 0x1cb1e7028ull) {
                saw_ind = true;
            }
        }
        CHECK(saw_ind, "Wave 22A missing FixedGpuVaIndirect binding for 0x1cb1e7028");

        // 22B: UMOV UR4:UR5 = 0x1cb758000 -> IMAD.U32 R2:R3 = UR4:UR5 -> IMAD.WIDE R2, R0, 4, R2 -> LDG.E R2, [R2]
        const uint32_t cs_22b[10][4] = {
            {0x00007919u, 0x00000000u, 0x00002100u, 0x000e2800u}, // S2R R0, SR_TID.X
            {0x00087ab9u, 0x00000000u, 0x00000a00u, 0x000fe400u}, // ULDC.64 UR8, c[0x0][0x0]
            {0x00047882u, 0xcb758000u, 0x00000000u, 0x000fe200u}, // UMOV UR4, 0xcb758000
            {0x00057882u, 0x00000001u, 0x00000000u, 0x000fe200u}, // UMOV UR5, 0x1
            {0xff027e24u, 0x00000004u, 0x0f8e00ffu, 0x000fe200u}, // IMAD.U32 R2, RZ, RZ, UR4
            {0xff037e24u, 0x00000005u, 0x0f8e00ffu, 0x000fe200u}, // IMAD.U32 R3, RZ, RZ, UR5
            {0x00027825u, 0x00000004u, 0x078e0202u, 0x000fcc00u}, // IMAD.WIDE R2, R0, 0x4, R2
            {0x02027381u, 0x00000000u, 0x001ea900u, 0x00016200u}, // LDG.E.STRONG.SM R2, [R2]
            {0xff007986u, 0x00000002u, 0x0c100908u, 0x000fe200u}, // STG.E [UR8], R2
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        const auto out_22b = compile_cs_words(cs_22b, 10u, "Wave 22B IMAD.WIDE constant FixedVa");
        bool saw_dir = false;
        for (const auto& b : out_22b.bindings) {
            if (shader::IsFixedGpuVaBinding(b) && !shader::IsFixedGpuVaIndirect(b) &&
                shader::FixedGpuVaOf(b) == 0x1cb758000ull) {
                saw_dir = true;
            }
        }
        CHECK(saw_dir, "Wave 22B missing direct FixedGpuVa binding for 0x1cb758000");

        // 22C: Add3 parent-relative offset (UR8 loaded from UR6+0x40, added back to UR6) keeps UR6 base tag
        const uint32_t cs_22c[10][4] = {
            {0x00067ab9u, 0x00c00c00u, 0x00000a00u, 0x000fe400u}, // ULDC.64 UR6, c[0x3][0x30]
            {0x000e7ab9u, 0x00006200u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR14, c[0x0][0x188]
            {0xff0c7981u, 0x00004006u, 0x0c1eab00u, 0x000ee800u}, // LDG.E.64.STRONG.SM R12, [UR6+0x40]
            {0x0c0873c2u, 0x00000000u, 0x000e0000u, 0x000ea200u}, // R2UR UR8, R12
            {0x0d0973c2u, 0x00000000u, 0x000e0000u, 0x000e2200u}, // R2UR UR9, R13
            {0x080e7290u, 0x00000006u, 0x0ff5e03fu, 0x004fe400u}, // UIADD3 UR14, UR8, UR6, URZ
            {0x090f7290u, 0x00000007u, 0x0ff5e43fu, 0x001fca00u}, // UIADD3.X UR15, UR9, UR7, URZ
            {0xff067981u, 0x0000000eu, 0x0c1ea900u, 0x000ea200u}, // LDG.E.STRONG.SM R6, [UR14]
            {0xff007986u, 0x00000006u, 0x0c100906u, 0x000fe200u}, // STG.E [UR6], R6
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        const auto out_22c = compile_cs_words(cs_22c, 10u, "Wave 22C Add3 parent-relative offset");
        for (const auto& b : out_22c.bindings) {
            CHECK(!(shader::IsIndirectSsboBinding(b) && b.cbuf_index == 3u && b.cbuf_offset == 0x30u),
                  "Wave 22C unexpectedly emitted indirect SSBO binding for parent-relative add");
        }

        // Wave 23A: dynamic + negative-offset LDG.E.64 -> handle-program SSBO indirection
        const uint32_t cs_23a[13][4] = {
            {0xff0c7424u, 0x00000001u, 0x078e00ffu, 0x000fe400u}, // IMAD.MOV.U32 R12, RZ, RZ, 0x1
            {0xff017624u, 0x00003800u, 0x078e00ffu, 0x000fe200u}, // IMAD.MOV.U32 R1, RZ, RZ, c[0][0xe0]
            {0x0c037a24u, 0x00003900u, 0x078e02ffu, 0x040fe400u}, // IMAD R3, R12, c[0][0xe4], RZ
            {0x0c007625u, 0x00400000u, 0x078e0001u, 0x000fc800u}, // IMAD.WIDE.U32 R0, R12, R1, c[1][0x0]
            {0x01017824u, 0x00000001u, 0x078e0203u, 0x000fe200u}, // IMAD.IADD R1, R1, 0x1, R3
            {0x00027381u, 0xffffe000u, 0x001eab00u, 0x001ea200u}, // LDG.E.64.STRONG.SM R2, [R0+-0x20]
            {0x00047381u, 0xfffff000u, 0x001eab00u, 0x000e2400u}, // LDG.E.64.STRONG.SM R4, [R0+-0x10]
            {0x09067211u, 0x00000002u, 0x078020ffu, 0x004fca00u}, // LEA R6, P0, R9, R2, 0x4
            {0xff077224u, 0x000000ffu, 0x000e0603u, 0x000fca00u}, // IMAD.X R7, RZ, RZ, R3, P0
            {0x06007386u, 0x0000000cu, 0x0010ad00u, 0x0201e800u}, // STG.E.128.STRONG.SM [R6], R12
            {0x04007386u, 0x0000000cu, 0x0010ad00u, 0x0201e800u}, // STG.E.128.STRONG.SM [R4], R12
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        const auto out_23a = compile_cs_words(cs_23a, 12u, "Wave 23A handle-program SSBO");
        std::vector<uint64_t> resolved_vas;
        for (const auto& b : out_23a.bindings) {
            if (!shader::IsHandleProgramSsboBinding(b)) continue;
            CHECK(b.handle_program < out_23a.handle_programs.size(), "Wave 23A invalid handle_program idx");
            const uint64_t va = shader::descriptor::EvaluatePlanAddress64(
                out_23a.handle_programs[b.handle_program],
                [](uint32_t bank, uint32_t off) -> uint32_t {
                    if (bank == 1u && off == 0u) return 0x20001000u;
                    if (bank == 1u && off == 4u) return 0x00000001u;
                    if (bank == 0u && off == 0xe0u) return 0x00000100u;
                    if (bank == 0u && off == 0xe4u) return 0x00000000u;
                    return 0u;
                },
                [](uint64_t) -> uint32_t { return 0u; });
            resolved_vas.push_back(va);
        }
        CHECK(resolved_vas.size() == 2u, "Wave 23A expected 2 distinct handle-program SSBO bindings, got %zu",
              resolved_vas.size());
        std::sort(resolved_vas.begin(), resolved_vas.end());
        CHECK(resolved_vas[0] == 0x1200010e0ull && resolved_vas[1] == 0x1200010f0ull,
              "Wave 23A resolved VAs mismatch: 0x%llx 0x%llx",
              static_cast<unsigned long long>(resolved_vas[0]),
              static_cast<unsigned long long>(resolved_vas[1]));

        // Wave 23B-1: predicated R2UR double-transfer feeding 1D TLD.SCR.LZ
        const uint32_t cs_23b1[14][4] = {
            {0x00027a02u, 0x00003800u, 0x00000f00u, 0x000fe400u}, // MOV R2, c[0][0xe0]
            {0x00037a02u, 0x00003900u, 0x00000f00u, 0x000fca00u}, // MOV R3, c[0][0xe4]
            {0x02007810u, 0x00000080u, 0x0780e0ffu, 0x000fe200u}, // IADD3 R0, P0, R2, 0x80, RZ
            {0xff017224u, 0x000000ffu, 0x000e0603u, 0x000fca00u}, // IMAD.X R1, RZ, RZ, R3, P0
            {0x02067381u, 0x00007000u, 0x001ea900u, 0x000ea200u}, // LDG.E.STRONG.SM R6, [R2+0x70]
            {0x06007804u, 0x00000003u, 0x00000000u, 0x000fda00u}, // R2P PR, R6, 0x3
            {0x00220381u, 0xffffd000u, 0x001ea900u, 0x000ea800u}, // @P0 LDG.E.STRONG.SM R34, [R0+-0x30]
            {0x220403c2u, 0x00000000u, 0x000e0000u, 0x004e2200u}, // @P0 R2UR UR4, R34
            {0x001c7c02u, 0x00000004u, 0x08000f00u, 0x000fe200u}, // MOV R28, UR4
            {0x1c0403c2u, 0x00000000u, 0x000e0000u, 0x000e7000u}, // @P0 R2UR UR4, R28
            {0xff3b7424u, 0x00000000u, 0x078e00ffu, 0x000fe200u}, // IMAD.MOV.U32 R59, RZ, RZ, 0
            {0x3b230f66u, 0x100004ffu, 0x0c9e01ffu, 0x002fc200u}, // @P0 TLD.SCR.LZ.NODEP RZ, R35, R59, UR4, 0x0, 1D, 0x1
            {0x02007386u, 0x00000023u, 0x0010a900u, 0x000fe200u}, // STG.E.STRONG.SM [R2], R35
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        const auto out_23b1 = compile_cs_words(cs_23b1, 14u, "Wave 23B-1 predicated R2UR 1D TLD");
        bool saw_tld_hp = false;
        for (const auto& b : out_23b1.bindings) {
            if (b.type == 2u && b.handle_program < out_23b1.handle_programs.size()) {
                saw_tld_hp = true;
                const uint32_t h = shader::descriptor::EvaluatePlan(
                    out_23b1.handle_programs[b.handle_program],
                    [](uint32_t bank, uint32_t off) -> uint32_t {
                        if (bank == 0u && off == 0xe0u) return 0x40001000u;
                        if (bank == 0u && off == 0xe4u) return 0x00000001u;
                        return 0u;
                    },
                    [](uint64_t va) -> uint32_t {
                        return (va == 0x140001050ull) ? 0x12345u : 0u;
                    });
                CHECK(h == 0x12345u, "Wave 23B-1 expected handle 0x12345, got 0x%x", h);
            }
        }
        CHECK(saw_tld_hp, "Wave 23B-1 missing sampled image handle_program");

        // Wave 23B-2: signed ISETP.GE predicate in HandleProgram (0, +1, -1)
        const uint32_t cs_23b2[10][4] = {
            {0x00047ab9u, 0x00c00000u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR4, c[3][0x0]
            {0x00067ab9u, 0x00c00100u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR6, c[3][0x4]
            {0x000d7a02u, 0x00c00800u, 0x00000f00u, 0x000fe200u}, // MOV R13, c[3][0x20]
            {0x0d00720cu, 0x000000ffu, 0x03f06270u, 0x000fc400u}, // ISETP.GE.AND P0, PT, R13, RZ, PT
            {0x000c7c02u, 0x00000004u, 0x08000f00u, 0x000fe200u}, // MOV R12, UR4
            {0x0c0603c2u, 0x00000000u, 0x000e0000u, 0x004e2200u}, // @P0 R2UR UR6, R12
            {0xff3b7424u, 0x00000000u, 0x078e00ffu, 0x000fe200u}, // IMAD.MOV.U32 R59, RZ, RZ, 0
            {0x3b237f66u, 0x100006ffu, 0x0c9e01ffu, 0x002fc200u}, // TLD.SCR.LZ.NODEP RZ, R35, R59, UR6, 0x0, 1D, 0x1
            {0xff007986u, 0x00000023u, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R35
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        const auto out_23b2 = compile_cs_words(cs_23b2, 10u, "Wave 23B-2 signed predicate HandleProgram");
        bool saw_signed_hp = false;
        for (const auto& b : out_23b2.bindings) {
            if (b.type == 2u && b.handle_program < out_23b2.handle_programs.size()) {
                saw_signed_hp = true;
                auto eval_for = [&](uint32_t s) {
                    return shader::descriptor::EvaluatePlan(
                        out_23b2.handle_programs[b.handle_program],
                        [&](uint32_t bank, uint32_t off) -> uint32_t {
                            if (bank == 3u && off == 0x0u) return 0x111u;
                            if (bank == 3u && off == 0x4u) return 0x222u;
                            if (bank == 3u && off == 0x20u) return s;
                            return 0u;
                        },
                        [](uint64_t) -> uint32_t { return 0u; });
                };
                CHECK(eval_for(0u) == 0x111u && eval_for(1u) == 0x111u && eval_for(0xFFFFFFFFu) == 0x222u,
                      "Wave 23B-2 signed ISETP.GE mismatch: 0->0x%x 1->0x%x -1->0x%x",
                      eval_for(0u), eval_for(1u), eval_for(0xFFFFFFFFu));
            }
        }
        CHECK(saw_signed_hp, "Wave 23B-2 missing sampled image handle_program");

        // Wave 24A: thread-varying LDG.E.64 offset must fail closed (no silent indirect_offset=0 fallback)
        {
            const uint32_t cs_24a[9][4] = {
                {0x00007919u, 0x00000000u, 0x00002100u, 0x000e2800u}, // S2R R0, SR_TID.X
                {0x00047ab9u, 0x00000000u, 0x00000a00u, 0x000fe400u}, // ULDC.64 UR4, c[0x0][0x0]
                {0x00027c02u, 0x00000004u, 0x08000f00u, 0x000fe200u}, // MOV R2, UR4
                {0x00037c02u, 0x00000005u, 0x08000f00u, 0x000fe200u}, // MOV R3, UR5
                {0x00047825u, 0x00000008u, 0x078e0002u, 0x044fe200u}, // IMAD.WIDE R4, R0, 0x8, R2
                {0x04067981u, 0x00000000u, 0x001eab00u, 0x000ea200u}, // LDG.E.64.STRONG.SM R6, [R4]
                {0x06087981u, 0x00000400u, 0x001ea900u, 0x000ea200u}, // LDG.E.STRONG.SM R8, [R6+0x4]
                {0xff007986u, 0x00000008u, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R8
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            shader::CompileInput in{};
            in.program = {reinterpret_cast<const uint8_t*>(cs_24a), sizeof(cs_24a), 0x30000000ull,
                          shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};
            const auto out = shader::CompileComputeWith(in, shader::CompilerBackend::Native);
            std::string bda24_err;
            bool has_bda24 = false;
            for (const auto& b : out.bindings) {
                if (shader::IsBdaSpanTableBinding(b)) has_bda24 = true;
                else CHECK(b.indirect_offset == UINT32_MAX || shader::IsBdaBufferTableBinding(b),
                           "Wave 24A must not silently emit indirect_offset=0x%x", b.indirect_offset);
            }
            CHECK(out.ok && has_bda24,
                  "Wave 24A thread-varying LDG.E.64 must lower via BDA span table (ok=%d bda=%d err='%s')",
                  out.ok ? 1 : 0, has_bda24 ? 1 : 0, out.error);
            CHECK(ValidateSpirv(out.spirv, &bda24_err), "Wave 24A BDA SPIR-V invalid: %s", bda24_err.c_str());
        }

        // Wave 24B: bounds-clamped stride-16 descriptor table with guarded OpSelect shift-by-4 + Choice + UIADD3/X
        {
            const uint32_t cs_24b[19][4] = {
                {0x00047ab9u, 0x06800000u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR4, c[0x1a][0x0] (out)
                {0x00057ab9u, 0x06800c00u, 0x00000800u, 0x000fe200u}, // ULDC UR5, c[0x1a][0xc] (idx)
                {0x00067ab9u, 0x06800800u, 0x00000800u, 0x000fe200u}, // ULDC UR6, c[0x1a][0x8] (limit)
                {0x0500728cu, 0x00000006u, 0x0bf06070u, 0x001fcc00u}, // UISETP.LT.U32 UP0, UPT, UR5, UR6, UPT
                {0x0000781cu, 0x00000000u, 0x03f0f008u, 0x000fca00u}, // PLOP3 P0, PT, UP0
                {0x05058899u, 0x00000004u, 0x0800063fu, 0x000fc800u}, // @UP0 USHF.L UR5, UR5, 4
                {0x00067ab9u, 0x06800400u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR6, c[0x1a][0x4] (table)
                {0xff027e24u, 0x00000005u, 0x0f8e00ffu, 0x000fe200u}, // IMAD.MOV R2, RZ, RZ, UR5
                {0x02028981u, 0x00000006u, 0x081e8b00u, 0x000ea800u}, // @UP0 LDG.E.64 R2, [R2+UR6]
                {0xff000981u, 0x00000006u, 0x0c1e8b00u, 0x000ea200u}, // @!UP0 LDG.E.64 R0, [UR6]
                {0x020483c2u, 0x00000000u, 0x000e0000u, 0x004eb000u}, // @UP0 R2UR UR4, R2 (clobber handled below)
                {0x030583c2u, 0x00000000u, 0x000e0000u, 0x000f3000u}, // @UP0 R2UR UR5, R3
                {0x000c03c2u, 0x00000000u, 0x000e0000u, 0x0000b000u}, // @!UP0 R2UR UR12, R0
                {0x010d03c2u, 0x00000000u, 0x000e0000u, 0x00012200u}, // @!UP0 R2UR UR13, R1
                {0x000c8c82u, 0x00000004u, 0x08000000u, 0x004fc400u}, // @UP0 UMOV UR12, UR4
                {0x000d8c82u, 0x00000005u, 0x08000000u, 0x010fe400u}, // @UP0 UMOV UR13, UR5
                {0xff077981u, 0x0000000cu, 0x0c1ea900u, 0x000ea200u}, // LDG.E R7, [UR12]
                {0xff007986u, 0x00000007u, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R7 (note: UR4 overwritten; checked by compile)
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            // Use UR10:UR11 for output buffer so @UP0 R2UR UR4:UR5 does not clobber output.
            uint32_t cs_24b_ok[20][4]{};
            cs_24b_ok[0][0] = 0x000a7ab9u; cs_24b_ok[0][1] = 0x06800000u; cs_24b_ok[0][2] = 0x00000a00u; cs_24b_ok[0][3] = 0x000fe200u; // ULDC.64 UR10, c[0x1a][0x0]
            for (size_t i = 1; i < 17; ++i) std::memcpy(cs_24b_ok[i], cs_24b[i], 16u);
            cs_24b_ok[17][0] = 0x04087290u; cs_24b_ok[17][1] = 0x0000000cu; cs_24b_ok[17][2] = 0x0ff1e03fu; cs_24b_ok[17][3] = 0x000fc400u; // UIADD3 UR8, UR4, UR12
            cs_24b_ok[18][0] = 0x3f097290u; cs_24b_ok[18][1] = 0x0000000du; cs_24b_ok[18][2] = 0x087fe43fu; cs_24b_ok[18][3] = 0x000fe400u; // UIADD3.X UR9, URZ, UR13
            cs_24b_ok[19][0] = 0xff077981u; cs_24b_ok[19][1] = 0x00000008u; cs_24b_ok[19][2] = 0x0c1ea900u; cs_24b_ok[19][3] = 0x000ea200u; // LDG.E R7, [UR8]
            uint32_t cs_24b_fin[22][4]{};
            for (size_t i = 0; i < 20; ++i) std::memcpy(cs_24b_fin[i], cs_24b_ok[i], 16u);
            cs_24b_fin[20][0] = 0xff007986u; cs_24b_fin[20][1] = 0x00000007u; cs_24b_fin[20][2] = 0x0c10090au; cs_24b_fin[20][3] = 0x000fe200u; // STG.E [UR10], R7
            cs_24b_fin[21][0] = 0x0000794du; cs_24b_fin[21][1] = 0x00000000u; cs_24b_fin[21][2] = 0x03800000u; cs_24b_fin[21][3] = 0x000fea00u; // EXIT
            const auto out_24b = compile_cs_words(cs_24b_fin, 22u, "Wave 24B BDA buffer table");
            bool saw_bda_tbl = false;
            for (const auto& b : out_24b.bindings) {
                if (shader::IsBdaBufferTableBinding(b)) saw_bda_tbl = true;
            }
            CHECK(saw_bda_tbl, "Wave 24B missing BDA buffer table binding");
            bool has_cap_psb = false, has_addr_psb = false, has_u2p = false;
            for (size_t w = 5; w < out_24b.spirv.size();) {
                const uint32_t op = out_24b.spirv[w] & 0xFFFFu;
                const uint32_t wc = out_24b.spirv[w] >> 16;
                if (!wc || w + wc > out_24b.spirv.size()) break;
                if (op == 17u && wc >= 2u && out_24b.spirv[w + 1] == 5347u) has_cap_psb = true;
                if (op == 14u && wc >= 3u && out_24b.spirv[w + 1] == 5348u) has_addr_psb = true;
                if (op == 120u) has_u2p = true;
                w += wc;
            }
            CHECK(has_cap_psb && has_addr_psb && has_u2p,
                  "Wave 24B missing PSB SPIR-V ops (cap=%d addr=%d u2p=%d)",
                  has_cap_psb ? 1 : 0, has_addr_psb ? 1 : 0, has_u2p ? 1 : 0);

            // Wave 24B negative: stride-16 CbufTablePtr loaded via LDG.E.64 and used as STG.E target:
            // in Compute it must NOT emit a read-only BDA buffer table binding (routes cleanly to BDA span table);
            // in Fragment (no BDA span table) it must fail closed.
            const uint32_t cs_24b_neg[7][4] = {
                {0x00057ab9u, 0x06800c00u, 0x00000800u, 0x000fe200u}, // ULDC UR5, c[0x1a][0xc]
                {0x05057899u, 0x00000004u, 0x0800063fu, 0x000fc800u}, // USHF.L UR5, UR5, 4
                {0x00067ab9u, 0x06800400u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR6, c[0x1a][0x4]
                {0xff027e24u, 0x00000005u, 0x0f8e00ffu, 0x000fe200u}, // IMAD.MOV R2, RZ, RZ, UR5
                {0x02027981u, 0x00000006u, 0x081e8b00u, 0x000ea800u}, // LDG.E.64 R2, [R2+UR6]
                {0x02007986u, 0x00000005u, 0x00100900u, 0x000fe200u}, // STG.E [R2], R5
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            shader::CompileInput neg_in{};
            neg_in.program = {reinterpret_cast<const uint8_t*>(cs_24b_neg), sizeof(cs_24b_neg), 0x30000000ull,
                              shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};
            const auto neg_out = shader::CompileComputeWith(neg_in, shader::CompilerBackend::Native);
            bool neg_has_bda_tbl = false, neg_has_bda_span = false;
            for (const auto& b : neg_out.bindings) {
                if (shader::IsBdaBufferTableBinding(b)) neg_has_bda_tbl = true;
                if (shader::IsBdaSpanTableBinding(b)) neg_has_bda_span = true;
            }
            CHECK(!neg_has_bda_tbl, "Wave 24B negative STG to CbufTablePtr must not emit BDA buffer table");
            CHECK(neg_out.ok && neg_has_bda_span,
                  "Wave 24B negative STG in Compute should route to BDA span table (ok=%d span=%d err='%s')",
                  neg_out.ok ? 1 : 0, neg_has_bda_span ? 1 : 0, neg_out.error);
            if (neg_out.ok) {
                std::string err;
                CHECK(ValidateSpirv(neg_out.spirv, &err), "Wave 24B neg BDA span SPIR-V invalid: %s", err.c_str());
            }
            {
                std::vector<uint8_t> fs_neg(128u + sizeof(cs_24b_neg), 0u);
                fs_neg[72] = 0x0Fu;
                std::memcpy(fs_neg.data() + 128u, cs_24b_neg, sizeof(cs_24b_neg));
                shader::CompileInput fs_in{};
                fs_in.program = {fs_neg.data(), fs_neg.size(), 0x30001000ull,
                                 shader::ProgramIsa::Sm86, shader::ProgramStage::Fragment};
                shader::native::StageLink fs_link{};
                const auto fs_out = shader::native::CompileStage(fs_in, fs_link);
                bool fs_has_bda_span = false;
                for (const auto& b : fs_out.bindings) {
                    if (shader::IsBdaSpanTableBinding(b)) fs_has_bda_span = true;
                }
                CHECK(fs_out.ok && fs_has_bda_span,
                      "Wave 24B STG to CbufTablePtr in Fragment should route to BDA span table (ok=%d span=%d err='%s')",
                      fs_out.ok ? 1 : 0, fs_has_bda_span ? 1 : 0, fs_out.error);
                if (fs_out.ok) {
                    std::string err;
                    CHECK(ValidateSpirv(fs_out.spirv, &err), "Wave 24B Fragment BDA span SPIR-V invalid: %s", err.c_str());
                }
            }
        }

        // Wave 24B ISBE skew=1 output read-back in Mesh stage
        {
            const uint32_t mesh_code[4][4] = {
                {0xff027424u, 0x3f800000u, 0x078e00ffu, 0x000fe200u}, // IMAD.MOV R2, RZ, RZ, 1.0f
                {0xff007927u, 0x00000002u, 0x0000f800u, 0x0001e800u}, // ISBE.WR attr[RZ+0] skew=1 = R2
                {0xff037923u, 0x00000000u, 0x0000f800u, 0x000fe600u}, // ISBE.RD R3 = attr[RZ+0] skew=1 out=1
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            const uint32_t fs_code[1][4] = {
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            std::vector<uint8_t> arena(0x200000u, 0u);
            const uint64_t moff = 0x100000u, foff = 0x140000u;
            // Minimal 128-byte SPH headers (type=MESH/FS with Position output on mesh)
            arena[moff + 53] = 0xF0u; // AttrPosition X/Y/Z/W
            arena[foff + 72] = 0x0Fu; // FS RT0 RGBA output mask
            std::memcpy(arena.data() + moff + 128u, mesh_code, sizeof(mesh_code));
            std::memcpy(arena.data() + foff + 128u, fs_code, sizeof(fs_code));
            shader::ShaderEnvContext env{};
            env.mesh_regs[0] = (32u << 0) | (32u << 16);
            env.mesh_regs[1] = 2u;
            const auto mb = shader::CompileSwitch2MeshBundleToSpirv(
                arena.data(), 0, 0, moff, moff, foff, foff, &env);
            CHECK(mb.ok, "Wave 24B ISBE skew=1 output read failed: %s", mb.error);
            std::string err;
            CHECK(ValidateSpirv(mb.mesh_cs_spirv, &err), "Wave 24B ISBE mesh SPIR-V invalid: %s", err.c_str());
        }

        // Wave 2: SM86 MESH ISBEWR.O.32 (region=0, is_32=1) primitive count, constant aligned/unaligned, and dynamic map writes
        {
            const uint32_t mesh_isbewr32[7][4] = {
                {0x00007919u, 0x00000000u, 0x00002100u, 0x000e2800u}, // S2R R6? -> R0 = SR_TID.X
                {0xff077424u, 0x00010203u, 0x078e00ffu, 0x000fe200u}, // IMAD.MOV.U32 R7, RZ, RZ, 0x00010203
                {0xff007927u, 0x00000307u, 0x00008800u, 0x000fe800u}, // ISBEWR.O.32 [RZ+0x3], R7 (prim count)
                {0xff007927u, 0x00000707u, 0x00008800u, 0x000fe800u}, // ISBEWR.O.32 [RZ+0x7], R7 (const aligned map)
                {0xff007927u, 0x00000607u, 0x00008800u, 0x000fe800u}, // ISBEWR.O.32 [RZ+0x6], R7 (const unaligned map)
                {0x00007927u, 0x00000707u, 0x00008800u, 0x000fe800u}, // ISBEWR.O.32 [R0+0x7], R7 (dynamic map)
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            const uint32_t fs_code[1][4] = {
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            std::vector<uint8_t> arena(0x200000u, 0u);
            const uint64_t moff = 0x100000u, foff = 0x140000u;
            arena[moff + 53] = 0xF0u; // AttrPosition X/Y/Z/W
            arena[foff + 72] = 0x0Fu; // FS RT0 RGBA
            std::memcpy(arena.data() + moff + 128u, mesh_isbewr32, sizeof(mesh_isbewr32));
            std::memcpy(arena.data() + foff + 128u, fs_code, sizeof(fs_code));
            shader::ShaderEnvContext env{};
            env.mesh_regs[0] = (32u << 0) | (32u << 16);
            env.mesh_regs[1] = 2u;
            const auto mb = shader::CompileSwitch2MeshBundleToSpirv(
                arena.data(), 0, 0, moff, moff, foff, foff, &env);
            CHECK(mb.ok, "SM86 ISBEWR.O.32 mesh map write failed: %s", mb.error);
            std::string err;
            CHECK(ValidateSpirv(mb.mesh_cs_spirv, &err), "SM86 ISBEWR.O.32 mesh SPIR-V invalid: %s", err.c_str());
        }

        // Wave 2: Discontiguous GPU VA shader linearization across page boundary + zero-copy contiguous fast path
        {
            std::vector<uint8_t> arena(0x300000u, 0u);
            // GPU VA 0x118ef80 + 0x80 (SPH) = 0x118f000 crosses a 4 KiB / 64 KiB boundary into page 0x118f000.
            // Place SPH at CPU 0x120f80 (end of page 0x120000), and code (NOP + EXIT) at discontiguous CPU 0x240000!
            const uint64_t gpu_va = 0x118ef80ull;
            const uint64_t cpu_p0 = 0x120f80ull;
            const uint64_t cpu_p1 = 0x240000ull;
            arena[cpu_p0 + 72] = 0x0Fu; // FS RT0 output mask in SPH
            const uint32_t fs_split[2][4] = {
                {0x00007918u, 0x00000000u, 0x00000000u, 0x000fe200u}, // NOP
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            std::memcpy(arena.data() + cpu_p1, fs_split, sizeof(fs_split));
            // Leave page immediately after cpu_p0 (0x121000) zeroed to prove contiguous read would hit [000]!
            struct SplitMap {
                uint64_t p0_gpu, p0_cpu, p1_gpu, p1_cpu;
            } smap{0x118e000ull, 0x120000ull, 0x118f000ull, 0x240000ull};
            shader::ShaderEnvContext env{};
            env.fastmem_base = arena.data();
            env.translate_va = [](uint64_t gva, void* u) -> uint64_t {
                const auto* m = static_cast<const SplitMap*>(u);
                const uint64_t pg = gva & ~0xFFFull;
                const uint64_t off = gva & 0xFFFull;
                if (pg == m->p0_gpu) return m->p0_cpu + off;
                if (pg == m->p1_gpu) return m->p1_cpu + off;
                return 0ull;
            };
            env.translate_user = &smap;
            std::vector<uint8_t> scratch;
            size_t meas = 0u;
            const auto view = shader::native_cache::LinearizeProgramView(
                arena.data(), cpu_p0, gpu_va, shader::ProgramStage::Fragment, &env, scratch, &meas);
            CHECK(view.Valid() && meas == 128u + sizeof(fs_split),
                  "Discontiguous LinearizeProgramView failed (valid=%d meas=%zu)", view.Valid() ? 1 : 0, meas);
            CHECK(view.bytes == scratch.data() && !scratch.empty(),
                  "Discontiguous shader should linearize into scratch");
            const auto vs_cpu = 0x180000ull;
            arena[vs_cpu + 53] = 0xF0u;
            std::memcpy(arena.data() + vs_cpu + 128u, &fs_split[1], 16u);
            smap.p0_gpu = 0x118e000ull; // keep split map intact for FS; VS uses contiguous fallback
            const auto pair = shader::CompileSwitch2GraphicsPairToSpirv(
                arena.data(), vs_cpu, 0x2000000ull, cpu_p0, gpu_va, &env);
            CHECK(pair.ok, "Discontiguous GPU VA FS pair compile failed: %s", pair.error);
            std::string err;
            CHECK(ValidateSpirv(pair.fs_spirv, &err), "Discontiguous GPU VA FS SPIR-V invalid: %s", err.c_str());

            // Contiguous fast path: verify zero-copy (scratch stays empty, bytes points directly into arena).
            const uint64_t c_cpu = 0x160000ull;
            arena[c_cpu + 72] = 0x0Fu;
            std::memcpy(arena.data() + c_cpu + 128u, fs_split, sizeof(fs_split));
            SplitMap cmap{0x1500000ull, c_cpu, 0x1501000ull, c_cpu + 0x1000ull};
            env.translate_user = &cmap;
            std::vector<uint8_t> scratch2;
            size_t meas2 = 0u;
            const auto view2 = shader::native_cache::LinearizeProgramView(
                arena.data(), c_cpu, 0x1500000ull, shader::ProgramStage::Fragment, &env, scratch2, &meas2);
            CHECK(view2.Valid() && view2.bytes == arena.data() + c_cpu && scratch2.empty(),
                  "Contiguous LinearizeProgramView should take zero-copy fast path");
        }

        // Wave 24C: SM86 CALL.ABS.NOINC (0x343) explicitly rejects with "indirect call"
        {
            const uint32_t cs_24c[2][4] = {
                {0x00007343u, 0x00000000u, 0x00000000u, 0x000fea00u}, // CALL.ABS.NOINC
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            shader::CompileInput in{};
            in.program = {reinterpret_cast<const uint8_t*>(cs_24c), sizeof(cs_24c), 0x30000000ull,
                          shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};
            const auto out = shader::CompileComputeWith(in, shader::CompilerBackend::Native);
            CHECK(!out.ok && std::strstr(out.error, "indirect call") != nullptr,
                  "Wave 24C expected 'indirect call', got ok=%d err='%s'",
                  out.ok ? 1 : 0, out.error);
        }

        // Wave 24D: GuardImpossible detects contradiction on conjunctive predicate P0 vs !P0
        {
            const uint32_t cs_24d[12][4] = {
                {0x00007919u, 0x00000000u, 0x00002100u, 0x000e2800u}, // S2R R0, SR_TID.X
                {0xff077424u, 0x00000010u, 0x078e00ffu, 0x000fe200u}, // IMAD.MOV.U32 R7, RZ, RZ, 16
                {0x00007a0cu, 0x00009c00u, 0x03f06270u, 0x000fe200u}, // ISETP.LT.U32 P0, PT, R0, c[0][0x270], PT
                {0x00187625u, 0x00005e00u, 0x078e0207u, 0x040fe200u}, // IMAD.WIDE R24, R0, c[0][0x178], R7
                {0x18288981u, 0x00000006u, 0x0c1e1d00u, 0x00012200u}, // @!P0 LDG.E.128 R40, [R24]
                {0x00007a0cu, 0x00009d00u, 0x03f06270u, 0x000fce00u}, // ISETP.LT.U32 P0, PT, R0, c[0][0x274], PT
                {0x00007a0cu, 0x00009e00u, 0x00706670u, 0x000fe200u}, // ISETP.LT.U32.AND P0, PT, R0, c[0][0x278], P0
                {0x00288625u, 0x00009400u, 0x078e0207u, 0x004fca00u}, // @!P0 IMAD.WIDE R40, R0, c[0][0x250], R7
                {0x282c8981u, 0x00000006u, 0x0c1e1d00u, 0x000ea200u}, // @!P0 LDG.E.128 R44, [R40]
                {0x00047ab9u, 0x00009800u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR4, c[0][0x260]
                {0xff007986u, 0x0000002cu, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R44
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            const auto out_24d = compile_cs_words(cs_24d, 12u, "Wave 24D GuardImpossible conjunctive P0");
            for (const auto& b : out_24d.bindings) {
                CHECK(!shader::IsIndirectSsboBinding(b) && !shader::IsHandleProgramSsboBinding(b),
                      "Wave 24D unexpectedly kept dead indirect/HP SSBO binding (cb=%u off=0x%x ind=0x%x)",
                      b.cbuf_index, b.cbuf_offset, b.indirect_offset);
            }
        }

        // Wave 25A: BDA span-table binding ABI invariants & non-BDA preservation
        {
            static_assert(sizeof(shader::DescriptorBindingSpec) == 56u);
            shader::DescriptorBindingSpec sb{};
            sb.type = 1u;
            sb.cbuf_index = 0u;
            sb.cbuf_offset = 0u;
            sb.indirect_offset = shader::kBdaSpanTableIndirectOffset;
            sb.handle_program = 0xFFFFFFFFu;
            CHECK(shader::IsBdaSpanTableBinding(sb), "Wave 25A IsBdaSpanTableBinding failed");
            CHECK(!shader::IsIndirectSsboBinding(sb) && !shader::IsFixedGpuVaBinding(sb) &&
                      !shader::IsBdaBufferTableBinding(sb),
                  "Wave 25A BDA span-table sentinel collided with existing binding predicate");

            const uint32_t cs_plain[3][4] = {
                {0x00047ab9u, 0x00c00000u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR4, c[3][0x0]
                {0xff007986u, 0x00000005u, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R5
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            const auto out_plain = compile_cs_words(cs_plain, 3u, "Wave 25A plain SSBO stays Logical");
            for (const auto& b : out_plain.bindings) {
                CHECK(!shader::IsBdaSpanTableBinding(b),
                      "Wave 25A plain SSBO shader unexpectedly emitted BDA span table");
            }
            for (size_t w = 5; w < out_plain.spirv.size();) {
                const uint32_t op = out_plain.spirv[w] & 0xFFFFu;
                const uint32_t wc = out_plain.spirv[w] >> 16;
                if (!wc || w + wc > out_plain.spirv.size()) break;
                CHECK(!(op == 14u && wc >= 3u && out_plain.spirv[w + 1] == 5348u),
                      "Wave 25A plain SSBO shader unexpectedly switched to PhysicalStorageBuffer64");
                w += wc;
            }
        }

        // Wave 25B: Compute BDA span-table via LDS.64 pointer round-trip across LDG/STG widths
        {
            const uint32_t cs_25b[17][4] = {
                {0x00047ab9u, 0x00c00000u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR4, c[3][0x0]
                {0xff027984u, 0x00000000u, 0x00000a00u, 0x000ea200u}, // LDS.64 R2, [RZ+0]
                {0x02067981u, 0x00000000u, 0x001ea100u, 0x000ea200u}, // LDG.E.U8 R6, [R2+0]
                {0x02077981u, 0x00000100u, 0x001ea300u, 0x000ea200u}, // LDG.E.S8 R7, [R2+1]
                {0x02087981u, 0x00000200u, 0x001ea500u, 0x000ea200u}, // LDG.E.U16 R8, [R2+2]
                {0x02097981u, 0x00000400u, 0x001ea700u, 0x000ea200u}, // LDG.E.S16 R9, [R2+4]
                {0x020a7981u, 0x00000800u, 0x001ea900u, 0x000ea200u}, // LDG.E R10, [R2+8]
                {0x020c7981u, 0x00001000u, 0x001eab00u, 0x000ea200u}, // LDG.E.64 R12, [R2+16]
                {0x02107981u, 0x00002000u, 0x001ead00u, 0x000ea200u}, // LDG.E.128 R16, [R2+32]
                {0x02007986u, 0x00004006u, 0x00100100u, 0x000fe200u}, // STG.E.U8 [R2+64], R6
                {0x02007986u, 0x00004408u, 0x00100500u, 0x000fe200u}, // STG.E.U16 [R2+68], R8
                {0x02007986u, 0x0000480au, 0x00100900u, 0x000fe200u}, // STG.E [R2+72], R10
                {0x02007986u, 0x0000500cu, 0x00100b00u, 0x000fe200u}, // STG.E.64 [R2+80], R12
                {0x02007986u, 0x00006010u, 0x00100d00u, 0x000fe200u}, // STG.E.128 [R2+96], R16
                {0xff007986u, 0x0000000au, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R10
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            const auto out_25b = compile_cs_words(cs_25b, 16u, "Wave 25B BDA span table widths");
            uint32_t span_cnt = 0u;
            for (const auto& b : out_25b.bindings) {
                if (shader::IsBdaSpanTableBinding(b)) {
                    ++span_cnt;
                    CHECK(!b.is_written, "Wave 25B span table binding must be read-only");
                    CHECK(b.cbuf_index == 0u && b.cbuf_offset == 0u, "Wave 25B span table cbuf fields mismatch");
                }
            }
            for (const auto& b : out_25b.bindings) {
                if (shader::IsBdaSpanTableBinding(b)) {
                    CHECK(shader::IsBdaSpanTableWriteBinding(b),
                          "Wave 26A read+write BDA span table must use write sentinel");
                    CHECK(!shader::IsIndirectSsboBinding(b),
                          "Wave 26A write BDA span table collided with IsIndirectSsboBinding");
                }
            }
            CHECK(span_cnt == 1u, "Wave 25B expected exactly 1 BDA span table binding, got %u", span_cnt);
            CHECK((out_25b.cbuf_mask & 1u) == 0u && out_25b.cbuf_used_sizes[0] == 0u,
                  "Wave 25B span table falsely polluted cbuf_mask=0x%x used[0]=%u",
                  out_25b.cbuf_mask, out_25b.cbuf_used_sizes[0]);
            bool has_psb_mm = false, has_psb_cap = false, has_loop = false, has_aligned = false;
            for (size_t w = 5; w < out_25b.spirv.size();) {
                const uint32_t op = out_25b.spirv[w] & 0xFFFFu;
                const uint32_t wc = out_25b.spirv[w] >> 16;
                if (!wc || w + wc > out_25b.spirv.size()) break;
                if (op == 14u && wc >= 3u && out_25b.spirv[w + 1] == 5348u && out_25b.spirv[w + 2] == 1u)
                    has_psb_mm = true;
                if (op == 17u && wc >= 2u && out_25b.spirv[w + 1] == 5347u) has_psb_cap = true;
                if (op == 246u) has_loop = true; // OpLoopMerge
                if (op == 61u && wc >= 5u && (out_25b.spirv[w + 4] & 2u) != 0u) has_aligned = true; // OpLoad Aligned
                if (op == 62u && wc >= 4u && (out_25b.spirv[w + 3] & 2u) != 0u) has_aligned = true; // OpStore Aligned
                w += wc;
            }
            CHECK(has_psb_mm && has_psb_cap && has_loop && has_aligned,
                  "Wave 25B missing SPIR-V markers (mm=%d cap=%d loop=%d aligned=%d)",
                  has_psb_mm ? 1 : 0, has_psb_cap ? 1 : 0, has_loop ? 1 : 0, has_aligned ? 1 : 0);
        }

        // Wave 26A: read-only BDA span table sentinel + StorageRelocations sub-interval BDA table test
        {
            const uint32_t cs_26a_ro[4][4] = {
                {0xff027984u, 0x00000000u, 0x00000a00u, 0x000ea200u}, // LDS.64 R2, [RZ+0]
                {0x020a7981u, 0x00000800u, 0x001ea900u, 0x000ea200u}, // LDG.E R10, [R2+8]
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            const auto out_ro = compile_cs_words(cs_26a_ro, 3u, "Wave 26A read-only BDA span table");
            uint32_t ro_cnt = 0u;
            for (const auto& b : out_ro.bindings) {
                if (shader::IsBdaSpanTableBinding(b)) {
                    ++ro_cnt;
                    CHECK(!shader::IsBdaSpanTableWriteBinding(b),
                          "Wave 26A read-only BDA span table falsely marked write");
                    CHECK(!b.is_written, "Wave 26A read-only BDA span table is_written must be false");
                    CHECK(b.indirect_offset == shader::kBdaSpanTableIndirectOffset,
                          "Wave 26A read-only BDA span table expected 0xFFFFFFFAu");
                }
            }
            CHECK(ro_cnt == 1u, "Wave 26A expected 1 read-only BDA span table binding, got %u", ro_cnt);

            struct RelocEntry { uint64_t old_hva; uint32_t old_sz; uint64_t new_hva; uint32_t new_sz; };
            const std::vector<RelocEntry> moves = {
                {0x800000000ull, 0x4000u, 0x810000000ull, 0x8000u},
                {0x810000000ull, 0x8000u, 0x820000000ull, 0x10000u},
            };
            const gpu::StorageRelocations remap(moves);
            // Split 32B span-table entry inside [old_hva, old_hva + old_sz)
            uint64_t split_bda = 0x800001000ull;
            uint32_t split_sz = 0x1000u;
            remap(split_bda, split_sz);
            CHECK(split_bda == 0x820001000ull && split_sz == 0xf000u,
                  "Wave 26A split span relocation failed (bda=0x%llx sz=0x%x)",
                  static_cast<unsigned long long>(split_bda), split_sz);
            // 16B buffer-table {ehva, out_sz} entry
            uint64_t tbl_ehva = 0x800000000ull;
            uint32_t tbl_sz = 0x4000u;
            remap(tbl_ehva, tbl_sz);
            CHECK(tbl_ehva == 0x820000000ull && tbl_sz == 0x10000u,
                  "Wave 26A buffer table relocation failed (bda=0x%llx sz=0x%x)",
                  static_cast<unsigned long long>(tbl_ehva), tbl_sz);
        }

        // Wave 26B: Tegra TSC max_anisotropy hardware lookup table (bits 22:20)
        {
            static constexpr float kExpectedAniso[8] = {
                1.0f, 2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f, 16.0f
            };
            for (uint32_t raw = 0u; raw < 8u; ++raw) {
                const uint32_t tsc[8] = {0xFF8FFFFFu | (raw << 20), 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                const float got = gpu::tegra::TscMaxAnisotropy(tsc);
                CHECK(got == kExpectedAniso[raw],
                      "Wave 26B TscMaxAnisotropy(raw=%u) expected %.1f, got %.1f",
                      raw, kExpectedAniso[raw], got);
            }
        }
    }

    std::printf("  PASS (Phase 2 SM86 native compiler + SPIR-V validation OK)\n");
}

void TestPhase2NupVdecAndNativeOrder() {
    std::printf("[TEST] Phase 2 NPDM S2 ACID, Switch 2 Edition NUP layering, and VDEC clock re-anchor...\n");

    auto make_npdm = [](uint64_t tid, bool is_s2) {
        std::vector<uint8_t> npdm(is_s2 ? 0x420u : 0x320u, 0u);
        std::memcpy(npdm.data(), "META", 4);
        npdm[0x0Eu] = 44u;
        const uint32_t aci_off = 0x80u, aci_sz = 0x18u;
        std::memcpy(npdm.data() + 0x70, &aci_off, 4);
        std::memcpy(npdm.data() + 0x74, &aci_sz, 4);
        std::memcpy(npdm.data() + 0x80, "ACI0", 4);
        std::memcpy(npdm.data() + 0x90, &tid, 8);
        if (is_s2) {
            const uint32_t acid_off = 0x100u, acid_sz = 0x320u;
            std::memcpy(npdm.data() + 0x78, &acid_off, 4);
            std::memcpy(npdm.data() + 0x7C, &acid_sz, 4);
            std::memcpy(npdm.data() + 0x100 + 0x300, "ACID", 4);
        } else {
            const uint32_t acid_off = 0x100u, acid_sz = 0x220u;
            std::memcpy(npdm.data() + 0x78, &acid_off, 4);
            std::memcpy(npdm.data() + 0x7C, &acid_sz, 4);
            std::memcpy(npdm.data() + 0x100 + 0x200, "ACID", 4);
        }
        return npdm;
    };

    // 1. NPDM Switch 1 vs Switch 2 ACID detection (#3157)
    {
        const auto n1 = make_npdm(0x0100000000020000ull, false);
        const auto n2 = make_npdm(0x0400000000020001ull, true);
        const auto i1 = loader::ParseNpdmBuffer(n1.data(), n1.size());
        const auto i2 = loader::ParseNpdmBuffer(n2.data(), n2.size());
        CHECK(i1.ok && !i1.is_switch2 && i1.program_id == 0x0100000000020000ull,
              "Switch 1 NPDM parse mismatch");
        CHECK(i2.ok && i2.is_switch2 && i2.program_id == 0x0400000000020001ull,
              "Switch 2 NPDM parse mismatch");
    }

    // 2. Switch 2 Edition NUP: Base (S1) + Update with exefs_dir -> program/1/exefs & romfs_dir=UINT32_MAX (#3272a)
    //    + Upgrade Pack kPkgAddon (#3157) -> 3-layer merged VirtualRomFs!
    {
        char tmp_path[96];
        std::snprintf(tmp_path, sizeof(tmp_path), "/tmp/mariachii_%ld_s2e.nup", static_cast<long>(getpid()));
        constexpr uint64_t kBaseTid = 0x0100000000020000ull;
        constexpr uint64_t kEdTid = 0x0400000000020001ull;
        constexpr uint64_t kUpgTid = 0x0100000000021001ull;
        const auto npdm_s1 = make_npdm(kBaseTid, false);
        const auto npdm_s2 = make_npdm(kEdTid, true);
        const std::vector<uint8_t> f_main(64, 0x42u);
        const std::string s_base_only = "BASE_ONLY_DATA";
        const std::string s_shared_base = "SHARED_V1";
        const std::string s_shared_ed = "SHARED_V2";
        const std::string s_shared_upg = "SHARED_V3_UPGRADE";
        const std::string s_ed_only = "EDITION_ONLY";
        const std::string s_upg_only = "UPGRADE_ONLY";

        struct FileRec { std::string name; std::vector<uint8_t> data; };
        struct DirRec { std::string name; std::vector<uint32_t> kids; };
        struct PkgRec { uint64_t tid; uint32_t rdir, edir, rfdir, ver; uint8_t kind, flags; };

        std::vector<DirRec> dirs;
        std::vector<FileRec> files;
        auto add_dir = [&](const char* nm) -> uint32_t {
            dirs.push_back({nm, {}});
            return static_cast<uint32_t>(dirs.size() - 1u);
        };
        auto add_file_s = [&](const char* nm, const std::string& s) -> uint32_t {
            files.push_back({nm, std::vector<uint8_t>(s.begin(), s.end())});
            return static_cast<uint32_t>(files.size() - 1u);
        };
        auto add_file_v = [&](const char* nm, const std::vector<uint8_t>& v) -> uint32_t {
            files.push_back({nm, v});
            return static_cast<uint32_t>(files.size() - 1u);
        };

        // Pkg 0 (Base): root(0) -> exefs(1), romfs(2)
        const uint32_t d_p0_root = add_dir("");
        const uint32_t d_p0_exefs = add_dir("exefs");
        const uint32_t d_p0_romfs = add_dir("romfs");
        // Pkg 1 (Update): root(3) -> program(4) -> 1(5) -> exefs(6), romfs(7)
        const uint32_t d_p1_root = add_dir("");
        const uint32_t d_p1_prog = add_dir("program");
        const uint32_t d_p1_one = add_dir("1");
        const uint32_t d_p1_exefs = add_dir("exefs");
        const uint32_t d_p1_romfs = add_dir("romfs");
        // Pkg 2 (Upgrade Pack Addon): root(8) -> romfs(9)
        const uint32_t d_p2_root = add_dir("");
        const uint32_t d_p2_romfs = add_dir("romfs");

        const uint32_t f0 = add_file_v("main", f_main);
        const uint32_t f1 = add_file_v("main.npdm", npdm_s1);
        const uint32_t f2 = add_file_s("base.txt", s_base_only);
        const uint32_t f3 = add_file_s("shared.txt", s_shared_base);
        const uint32_t f4 = add_file_v("main", f_main);
        const uint32_t f5 = add_file_v("main.npdm", npdm_s2);
        const uint32_t f6 = add_file_s("shared.txt", s_shared_ed);
        const uint32_t f7 = add_file_s("ed.txt", s_ed_only);
        const uint32_t f8 = add_file_s("shared.txt", s_shared_upg);
        const uint32_t f9 = add_file_s("pack.Nin_Ounce.bin", s_upg_only);

        const uint32_t dc = static_cast<uint32_t>(dirs.size());
        dirs[d_p0_root].kids = {d_p0_exefs, d_p0_romfs};
        dirs[d_p0_exefs].kids = {dc + f0, dc + f1};
        dirs[d_p0_romfs].kids = {dc + f2, dc + f3};
        dirs[d_p1_root].kids = {d_p1_prog};
        dirs[d_p1_prog].kids = {d_p1_one};
        dirs[d_p1_one].kids = {d_p1_exefs, d_p1_romfs};
        dirs[d_p1_exefs].kids = {dc + f4, dc + f5};
        dirs[d_p1_romfs].kids = {dc + f6, dc + f7};
        dirs[d_p2_root].kids = {d_p2_romfs};
        dirs[d_p2_romfs].kids = {dc + f8, dc + f9};

        const std::vector<PkgRec> pkgs = {
            {kBaseTid, d_p0_root, d_p0_exefs, d_p0_romfs, 0u, loader::NupArchive::kPkgBase, 0u},
            // #3272a: exefs_dir points directly to program/1/exefs while romfs_dir is UINT32_MAX!
            {kEdTid, d_p1_root, d_p1_exefs, UINT32_MAX, 0x10000u, loader::NupArchive::kPkgUpdate, 0u},
            {kUpgTid, d_p2_root, UINT32_MAX, d_p2_romfs, 0x10000u, loader::NupArchive::kPkgAddon, 0u},
        };

        std::string pool;
        auto add_str = [&](const std::string& s) -> std::pair<uint32_t, uint32_t> {
            const uint32_t o = static_cast<uint32_t>(pool.size());
            pool.append(s);
            return {o, static_cast<uint32_t>(s.size())};
        };
        std::vector<std::pair<uint32_t, uint32_t>> dnames, fnames;
        for (const auto& d : dirs) dnames.push_back(add_str(d.name));
        for (const auto& f : files) fnames.push_back(add_str(f.name));
        std::vector<uint32_t> kids_flat;
        std::vector<std::pair<uint32_t, uint32_t>> dir_kid_spans;
        for (const auto& d : dirs) {
            dir_kid_spans.push_back({static_cast<uint32_t>(kids_flat.size()), static_cast<uint32_t>(d.kids.size())});
            kids_flat.insert(kids_flat.end(), d.kids.begin(), d.kids.end());
        }
        auto align16 = [](uint64_t v) { return (v + 15ull) & ~15ull; };
        const uint64_t toc_off = 0x80ull;
        const uint64_t fixed_sz = 0x30ull + pkgs.size() * 0x40ull + dirs.size() * 0x18ull + files.size() * 0x50ull;
        const uint64_t pool_off = fixed_sz + kids_flat.size() * 4ull;
        const uint64_t toc_size = pool_off + pool.size();
        const uint64_t blob_off = align16(toc_off + toc_size);
        std::vector<uint64_t> foffs;
        uint64_t cur = blob_off;
        for (const auto& f : files) {
            foffs.push_back(cur);
            cur = align16(cur + f.data.size());
        }
        const uint64_t total_sz = cur;
        std::vector<uint8_t> img(static_cast<size_t>(total_sz), 0u);
        std::memcpy(img.data(), "NUP\x01", 4);
        const uint16_t hsz = 0x80u, hver = 1u;
        const uint32_t pcnt = static_cast<uint32_t>(pkgs.size());
        std::memcpy(img.data() + 0x04, &hsz, 2);
        std::memcpy(img.data() + 0x06, &hver, 2);
        std::memcpy(img.data() + 0x08, &toc_off, 8);
        std::memcpy(img.data() + 0x10, &toc_size, 8);
        std::memcpy(img.data() + 0x38, &blob_off, 8);
        std::memcpy(img.data() + 0x40, &total_sz, 8);
        std::memcpy(img.data() + 0x48, &pcnt, 4);

        uint8_t* t = img.data() + toc_off;
        const uint32_t tmagic = 0x01434F54u;
        const uint64_t dcnt64 = dirs.size(), fcnt64 = files.size(), psz64 = pool.size();
        std::memcpy(t + 0x00, &tmagic, 4);
        std::memcpy(t + 0x04, &pcnt, 4);
        std::memcpy(t + 0x08, &dcnt64, 8);
        std::memcpy(t + 0x10, &fcnt64, 8);
        std::memcpy(t + 0x18, &pool_off, 8);
        std::memcpy(t + 0x20, &psz64, 8);
        size_t pos = 0x30u;
        for (const auto& p : pkgs) {
            std::memcpy(t + pos + 0x00, &p.tid, 8);
            std::memcpy(t + pos + 0x08, &p.rdir, 4);
            std::memcpy(t + pos + 0x0C, &p.edir, 4);
            std::memcpy(t + pos + 0x10, &p.rfdir, 4);
            std::memcpy(t + pos + 0x14, &p.ver, 4);
            t[pos + 0x18] = p.kind;
            t[pos + 0x19] = p.flags;
            pos += 0x40u;
        }
        for (size_t i = 0; i < dirs.size(); ++i) {
            std::memcpy(t + pos + 0x00, &dnames[i].first, 4);
            std::memcpy(t + pos + 0x04, &dnames[i].second, 4);
            std::memcpy(t + pos + 0x08, &dir_kid_spans[i].first, 4);
            std::memcpy(t + pos + 0x0C, &dir_kid_spans[i].second, 4);
            pos += 0x18u;
        }
        for (size_t i = 0; i < files.size(); ++i) {
            const uint64_t sz = files[i].data.size();
            std::memcpy(t + pos + 0x00, &fnames[i].first, 4);
            std::memcpy(t + pos + 0x04, &fnames[i].second, 4);
            std::memcpy(t + pos + 0x08, &sz, 8);
            std::memcpy(t + pos + 0x10, &foffs[i], 8);
            std::memcpy(t + pos + 0x18, &sz, 8);
            t[pos + 0x40] = 0u;
            pos += 0x50u;
            std::memcpy(img.data() + foffs[i], files[i].data.data(), files[i].data.size());
        }
        std::memcpy(t + pos, kids_flat.data(), kids_flat.size() * 4u);
        std::memcpy(t + pool_off, pool.data(), pool.size());

        FILE* fp = std::fopen(tmp_path, "wb");
        CHECK(fp != nullptr, "fopen S2E synth NUP failed");
        if (fp) {
            std::fwrite(img.data(), 1, img.size(), fp);
            std::fclose(fp);
        }
        loader::NupArchive nup;
        CHECK(nup.Open(tmp_path), "S2E NupArchive::Open failed");
        CHECK(nup.Selected().program_id == kEdTid, "S2E program_id mismatch: 0x%016llx",
              static_cast<unsigned long long>(nup.Selected().program_id));
        CHECK(nup.Selected().romfs_layers.size() == 3u, "S2E expected 3 RomFS layers, got %zu",
              nup.Selected().romfs_layers.size());
        CHECK(nup.FindProgramRomFsLayers(0u) == nup.Selected().romfs_layers,
              "S2E FindProgramRomFsLayers(0) must return merged Switch 2 Edition RomFS layers");
        CHECK(nup.FindProgramRomFsLayers(1u) == nup.Selected().romfs_layers,
              "S2E FindProgramRomFsLayers(1) must return merged Switch 2 Edition RomFS layers");
        CHECK(nup.FindProgramRomFsLayers(2u).empty(),
              "S2E FindProgramRomFsLayers(2) must be empty for absent program index");
        loader::VirtualRomFs vrom;
        CHECK(vrom.MountNup(&nup), "S2E VirtualRomFs::MountNup failed");
        // Expect 4 unique files: base.txt, ed.txt, shared.txt (upgraded), upg.txt!
        CHECK(vrom.FileCount() == 4u, "S2E merged FileCount mismatch: %zu", vrom.FileCount());
        // Read entire virtual image and verify the upgraded shared.txt payload won over base/ed!
        std::vector<uint8_t> all_rom(static_cast<size_t>(vrom.TotalSize()), 0u);
        CHECK(vrom.Read(0u, all_rom.data(), all_rom.size()) == all_rom.size(), "S2E VirtualRomFs full read failed");
        const std::string blob_str(reinterpret_cast<const char*>(all_rom.data()), all_rom.size());
        CHECK(blob_str.find(s_base_only) != std::string::npos, "S2E missing base.txt");
        CHECK(blob_str.find(s_ed_only) != std::string::npos, "S2E missing program/1/romfs/ed.txt");
        CHECK(blob_str.find(s_upg_only) != std::string::npos, "S2E missing addon pack.Nin_Ounce.bin");
        // Layer order: Base -> Upgrade Pack -> Embedded Edition program/1/romfs (highest precedence)
        CHECK(blob_str.find(s_shared_ed) != std::string::npos, "S2E embedded program/1/romfs should override shared.txt");
        CHECK(blob_str.find(s_shared_base) == std::string::npos && blob_str.find(s_shared_upg) == std::string::npos,
              "S2E older shared.txt should be shadowed by embedded edition romfs");
        vrom.Unmount();
        nup.Close();
        ::unlink(tmp_path);
    }

    // 3. #3134 + #3355b: Nx2VideoEngine held-release clock re-anchor (must not drop next frame after pause)
    {
        video::Nx2VideoEngine vdec;
        vdec.Init(
            [](uint32_t id, video::VdecImageTarget* out, void*) -> bool {
                out->image_id = id;
                out->width = 64u;
                out->height = 64u;
                out->pitch = 64u;
                out->size = 64u * 64u;
                return true;
            },
            nullptr, nullptr, nullptr);
        const uint8_t annexb_cfg[] = {0u, 0u, 0u, 1u, 0x67u, 0x42u, 0x00u, 0x1Eu};
        vdec.Configure("video/avc", 64u, 64u, 100u, annexb_cfg, sizeof(annexb_cfg));
        vdec.Start();
        vdec.RegisterOrReleaseBuffer(1u, false, 1u);
        uint64_t sid = 0u;
        const uint8_t pkt[8] = {0u, 0u, 0u, 1u, 0x65u, 0x88u, 0x84u, 0x00u};
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 0ull, false, &sid), "vdec submit 0");
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 33333ull, false, &sid), "vdec submit 1");
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 66666ull, false, &sid), "vdec submit 2");

        video::VdecOutputInfo o0{};
        for (int i = 0; i < 100 && !vdec.GetOutputInfo(&o0, 1u); ++i) usleep(2000);
        CHECK(o0.image == 1u && o0.pts_us == 0ull, "vdec frame 0 mismatch (img=%u pts=%llu)",
              o0.image, static_cast<unsigned long long>(o0.pts_us));
        // Hold buffer 1 for 70 ms (> 1.5 * 33.3 ms) and > 2 presents, then release at present 10 -> re-anchors clock!
        usleep(70000);
        vdec.RegisterOrReleaseBuffer(1u, true, 10u);
        video::VdecOutputInfo o1{};
        for (int i = 0; i < 100 && !vdec.GetOutputInfo(&o1, 11u); ++i) usleep(2000);
        CHECK(o1.image == 1u && o1.pts_us == 33333ull,
              "vdec held-release clock re-anchor failed: got pts=%llu (want 33333, not dropped to 66666)",
              static_cast<unsigned long long>(o1.pts_us));
        // Flush() after a decoded output is already queued must preserve outputs_ so GetOutputInfo()
        // stays in step with completed syncpoints (prevents EOS Flush+GetOutputInfo asserts).
        vdec.RegisterOrReleaseBuffer(1u, true, 12u);
        for (int i = 0; i < 100 && vdec.CompletedSyncpt() < 103u; ++i) usleep(2000);
        vdec.Flush();
        video::VdecOutputInfo o2{};
        CHECK(vdec.GetOutputInfo(&o2, 13u) && o2.image == 1u && o2.pts_us == 66666ull,
              "vdec Flush() must preserve already-completed output ring entry (img=%u pts=%llu)",
              o2.image, static_cast<unsigned long long>(o2.pts_us));
        // Post-EOS ReleaseBuffer must NOT eagerly synthesize EOS outputs (keeps Flush+loop rings valid),
        // while a client actively waiting past the 250 ms post-EOS grace window DOES drain cleanly.
        CHECK(vdec.SubmitInput(nullptr, 0u, 99999ull, true, &sid), "vdec submit EOS");
        const uint32_t eos_fence = vdec.RegisterOrReleaseBuffer(1u, true, 14u);
        for (int i = 0; i < 100 && vdec.CompletedSyncpt() < eos_fence; ++i) usleep(2000);
        video::VdecOutputInfo o_eos{};
        CHECK(vdec.GetOutputInfo(&o_eos, 15u) && o_eos.end, "vdec EOS output received");
        const uint32_t post_eos_fence = vdec.RegisterOrReleaseBuffer(1u, true, 16u);
        CHECK(vdec.CompletedSyncpt() < post_eos_fence,
              "post-EOS ReleaseBuffer must not eagerly advance syncpt before Wait/Flush");
        vdec.NotifySyncptWaiter();
        // Immediately (within 20 ms) it must NOT have drained yet (gives looping clients time to Flush).
        usleep(20000);
        CHECK(vdec.CompletedSyncpt() < post_eos_fence,
              "post-EOS waiter must respect grace window before synthesizing EOS");
        // After the 250 ms grace window without Flush/Submit, WorkerLoop drains the waiting fence.
        for (int i = 0; i < 40 && vdec.CompletedSyncpt() < post_eos_fence; ++i) usleep(10000);
        CHECK(vdec.CompletedSyncpt() >= post_eos_fence,
              "post-EOS waiter must drain cleanly after grace window");
        video::VdecOutputInfo o_drain{};
        CHECK(vdec.GetOutputInfo(&o_drain, 17u) && o_drain.end, "drained synthetic EOS output available");
        vdec.Shutdown();
    }

    // 4. Nx2VideoEngine held-packet queue (burst >= 24, non-retrying client preserves VP9 inter-frames,
    //    retrying client deduplicates cleanly, Flush() clears held packet).
    {
        video::Nx2VideoEngine vdec;
        vdec.Init(
            [](uint32_t id, video::VdecImageTarget* out, void*) -> bool {
                out->image_id = id;
                out->width = 64u;
                out->height = 64u;
                out->pitch = 64u;
                out->size = 64u * 64u;
                return true;
            },
            nullptr, nullptr, nullptr);
        // Submit before Start() so WorkerLoop only decodes up to kMaxDecodedAhead (3) and queues inputs.
        vdec.Configure("video/vp9", 64u, 64u, 200u);
        uint64_t sid = 0u;
        uint8_t pkt[4] = {0x82u, 0x49u, 0x83u, 0x00u};
        // Wait for the worker to fill its decode-ahead queue before measuring
        // input capacity. Otherwise a dequeue between two submissions can
        // legitimately turn the second "busy" into an accepted packet.
        constexpr size_t ahead = video::Nx2VideoEngine::kMaxDecodedAhead;
        constexpr size_t capacity = ahead + video::Nx2VideoEngine::kMaxQueuedInputs;
        const auto prime = [&] {
            const auto target = vdec.DecodedFrames() + ahead;
            for (size_t i = 0; i < ahead; ++i) {
                pkt[3] = static_cast<uint8_t>(i);
                CHECK(vdec.SubmitInput(pkt, sizeof(pkt), i * 1000ull, false, &sid),
                      "predecode %zu was not admitted", i);
            }
            for (unsigned t = 0; t < 500 && vdec.DecodedFrames() < target; ++t) usleep(1000);
            CHECK(vdec.DecodedFrames() == target, "worker did not reach decode-ahead capacity");
        };
        prime();
        size_t accepted = ahead;
        size_t refused_at = 0u;
        for (size_t i = ahead; i < 40u; ++i) {
            pkt[3] = static_cast<uint8_t>(i);
            if (vdec.SubmitInput(pkt, sizeof(pkt), static_cast<uint64_t>(i) * 1000ull, false, &sid)) {
                ++accepted;
            } else {
                refused_at = i;
                break;
            }
        }
        CHECK(accepted == capacity && refused_at == capacity,
              "vdec must report busy exactly at capacity %zu (accepted=%zu)", capacity, accepted);

        // Non-retrying client ignores busy and submits two more distinct packets, then EOS.
        pkt[3] = static_cast<uint8_t>(refused_at + 1u);
        CHECK(!vdec.SubmitInput(pkt, sizeof(pkt), static_cast<uint64_t>(refused_at + 1u) * 1000ull, false, &sid),
              "non-retrying packet +1 still sees busy");
        pkt[3] = static_cast<uint8_t>(refused_at + 2u);
        CHECK(!vdec.SubmitInput(pkt, sizeof(pkt), static_cast<uint64_t>(refused_at + 2u) * 1000ull, false, &sid),
              "non-retrying packet +2 still sees busy");
        const size_t total_frames = refused_at + 3u;
        CHECK(vdec.SubmitInput(nullptr, 0u, static_cast<uint64_t>(total_frames) * 1000ull, true, &sid),
              "EOS must always be accepted and flush held_input_ ahead of EOS");

        vdec.Start();
        std::vector<uint64_t> got_pts;
        bool saw_eos = false;
        for (size_t i = 0; i < total_frames + 4u && !saw_eos; ++i) {
            vdec.RegisterOrReleaseBuffer(1u, i > 0u, static_cast<uint64_t>(i + 1u));
            video::VdecOutputInfo o{};
            for (int t = 0; t < 200 && !vdec.GetOutputInfo(&o, static_cast<uint64_t>(i + 1u)); ++t) {
                usleep(1000);
            }
            CHECK(o.image == 1u, "vdec non-retrying output %zu missing", i);
            got_pts.push_back(o.pts_us);
            if (o.end) saw_eos = true;
        }
        CHECK(saw_eos && got_pts.size() == total_frames,
              "vdec non-retrying client lost frames: got=%zu want=%zu eos=%u",
              got_pts.size(), total_frames, saw_eos ? 1u : 0u);
        for (size_t i = 0; i < total_frames && i < got_pts.size(); ++i) {
            CHECK(got_pts[i] == static_cast<uint64_t>(i) * 1000ull,
                  "vdec non-retrying pts[%zu]=%llu want=%llu", i,
                  static_cast<unsigned long long>(got_pts[i]),
                  static_cast<unsigned long long>(static_cast<uint64_t>(i) * 1000ull));
        }

        // Retrying client: retry the identical refused packet multiple times, then Flush() discards held packet.
        vdec.Configure("video/vp9", 64u, 64u, 300u);
        prime();
        size_t r_idx = 0u;
        for (size_t i = ahead; i < 64u; ++i) {
            pkt[3] = static_cast<uint8_t>(i);
            if (!vdec.SubmitInput(pkt, sizeof(pkt), i * 1000ull, false, &sid)) {
                r_idx = i;
                break;
            }
        }
        CHECK(r_idx == capacity, "retry test reached full queue at %zu", r_idx);
        // Retrying exact same packet twice must deduplicate (held_input_ replaced, not pushed to inputs_).
        pkt[3] = static_cast<uint8_t>(r_idx);
        CHECK(!vdec.SubmitInput(pkt, sizeof(pkt), static_cast<uint64_t>(r_idx) * 1000ull, false, &sid),
              "retry #1 still busy");
        CHECK(!vdec.SubmitInput(pkt, sizeof(pkt), static_cast<uint64_t>(r_idx) * 1000ull, false, &sid),
              "retry #2 still busy");
        // Flush() must clear inputs_ AND held_input_ so pre-flush held packet never leaks out.
        vdec.Flush();
        pkt[3] = 0xAAu;
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 777000ull, false, &sid), "post-flush submit 777000");
        vdec.Start();
        vdec.RegisterOrReleaseBuffer(2u, false, 1u);
        video::VdecOutputInfo post_fl{};
        for (int t = 0; t < 200 && !vdec.GetOutputInfo(&post_fl, 1u); ++t) usleep(1000);
        CHECK(post_fl.image == 2u && post_fl.pts_us == 777000ull,
              "post-flush must emit 777000, not stale held_input_ (got pts=%llu)",
              static_cast<unsigned long long>(post_fl.pts_us));
        vdec.Shutdown();
    }

    // 5. Nx2VideoEngine multi-buffer startup pre-roll & ClientHeldImages > 2 no-drop guard:
    //    Multi-buffer rings (>= 3 registered images) must fill all registered free buffers at full
    //    decode speed without artificial PTS usleep starvation, and never drop frames while the
    //    client holds > 2 buffers.
    {
        video::Nx2VideoEngine vdec;
        vdec.Init(
            [](uint32_t id, video::VdecImageTarget* out, void*) -> bool {
                out->image_id = id;
                out->width = 64u;
                out->height = 64u;
                out->pitch = 64u;
                out->size = 64u * 64u;
                return true;
            },
            nullptr, nullptr, nullptr);
        const uint8_t annexb_cfg[] = {0u, 0u, 0u, 1u, 0x67u, 0x42u, 0x00u, 0x1Eu};
        vdec.Configure("video/avc", 64u, 64u, 400u, annexb_cfg, sizeof(annexb_cfg));
        vdec.Start();
        for (uint32_t id = 1u; id <= 4u; ++id) {
            vdec.RegisterOrReleaseBuffer(id, false, 1u);
        }
        uint64_t sid = 0u;
        const uint8_t pkt[8] = {0u, 0u, 0u, 1u, 0x65u, 0x88u, 0x84u, 0x00u};
        const uint64_t t0_ns = platform::NowNs();
        for (uint64_t i = 0u; i < 4u; ++i) {
            CHECK(vdec.SubmitInput(pkt, sizeof(pkt), i * 33333ull, false, &sid),
                  "vdec pre-roll submit %llu", static_cast<unsigned long long>(i));
        }
        for (int t = 0; t < 200 && vdec.CompletedSyncpt() < 404u; ++t) usleep(1000);
        const uint64_t elapsed_ms = (platform::NowNs() - t0_ns) / 1000000ull;
        CHECK(vdec.CompletedSyncpt() == 404u && vdec.TestOutputCount() == 4u,
              "vdec 4-buf pre-roll incomplete: sp=%u out=%zu",
              vdec.CompletedSyncpt(), vdec.TestOutputCount());
        CHECK(elapsed_ms < 80ull,
              "vdec 4-buf pre-roll stalled by PTS sleep (%llu ms >= 80 ms)",
              static_cast<unsigned long long>(elapsed_ms));

        // Client acquires 3 of 4 buffers (holding > 2), waits 80 ms, then submits 2 more frames and
        // releases one buffer: decoder-side drop-behind must NOT drop frame 4 (pts=133332).
        for (uint32_t i = 0u; i < 4u; ++i) {
            video::VdecOutputInfo oi{};
            CHECK(vdec.GetOutputInfo(&oi, 2u + i), "vdec pre-roll acquire %u", i);
        }
        usleep(80000);
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 4ull * 33333ull, false, &sid), "vdec submit 4");
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 5ull * 33333ull, false, &sid), "vdec submit 5");
        vdec.RegisterOrReleaseBuffer(1u, true, 10u);
        video::VdecOutputInfo o4{};
        for (int t = 0; t < 200 && !vdec.GetOutputInfo(&o4, 11u); ++t) usleep(1000);
        CHECK(o4.image == 1u && o4.pts_us == 4ull * 33333ull,
              "vdec client_held>2 dropped frame 4: got pts=%llu want=%llu",
              static_cast<unsigned long long>(o4.pts_us),
              static_cast<unsigned long long>(4ull * 33333ull));
        vdec.Shutdown();
    }

    std::printf("  PASS (NPDM S2 ACID, 3-layer Switch 2 Edition NUP, VDEC held-release & held-input OK)\n");
}

uint32_t RunA64JitTests(); // a64_jit_tests.cpp

void TestImageRegistryAndGob() {
    std::printf("[TEST] ImageRegistry + Tegra GOB Layout\n");
    using namespace mariachii::gpu;

    {
        constexpr auto fresh = VK_IMAGE_LAYOUT_UNDEFINED;
        ColorFirstUse use{4};
        use.Sample(8, fresh);
        use.Sample(4, fresh);
        CHECK(!use.NeedsInitialLoad(fresh), "ordinary writes and self-feedback have separate load paths");
        use.Sample(3, fresh);
        use.Sample(9, fresh);
        CHECK(use.NeedsInitialLoad(fresh), "an early history read survives later samples");
        CHECK(!use.NeedsInitialLoad(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL), "preserve a later upload");
        use = {};
        use.Sample(0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        CHECK(!use.NeedsInitialLoad(fresh), "preserve defined previous frames");
        use.Sample(0, fresh);
        CHECK(use.NeedsInitialLoad(fresh), "a sampled target without a producer needs defined contents");
    }

    {
        const auto a = feedback_slice(1280, 720, 1, 3, false, 640, 360);
        CHECK(a.srcSubresource.mipLevel == 1 && a.srcSubresource.baseArrayLayer == 3 &&
              a.srcOffset.z == 0 && a.dstSubresource.baseArrayLayer == 0 &&
              a.dstSubresource.mipLevel == 0 && a.extent.width == 640 && a.extent.height == 360 &&
              a.extent.depth == 1, "mip feedback must copy the attached array layer into a flat scratch");
        const auto b = feedback_slice(33, 3, 2, 3, true, 32, 8);
        CHECK(b.srcSubresource.baseArrayLayer == 0 && b.srcSubresource.layerCount == 1 &&
              b.srcOffset.z == 3 && b.dstOffset.z == 0 && b.extent.width == 8 &&
              b.extent.height == 1 && b.extent.depth == 1, "3D feedback must select one Z slice");
        const auto c = feedback_slice(800, 608, 0, 0, false, 800, 600);
        CHECK(c.srcSubresource.mipLevel == 0 && c.srcOffset.z == 0 && c.extent.width == 800 &&
              c.extent.height == 600, "2D feedback must fit the scratch even with padded source rows");
    }

    // A failed draw discards its outstanding requests without poisoning the
    // following draw or writing an invalid lane into a shared bind-set cache.
    {
        PendingViews<3> pending;
        PendingView a{};
        a.draw = 7;
        CHECK(!pending.Append(a), "a null image cannot own a pending view");
        a.owner = (VkImage)(uintptr_t)0x10;
        a.match.matched = true;
        a.binding = 3;
        CHECK(pending.Append(a), "missing first view");
        a.binding = 6;
        CHECK(pending.Append(a), "missing second view");
        const auto mark = pending.Size();
        a.draw = 8;
        CHECK(pending.Append(a) && !pending.Append(a), "bounded view fallback");
        pending.CancelDraw(mark);
        a.draw = 9;
        a.array = true;
        CHECK(pending.Append(a), "rollback did not free the cancelled draw");
        unsigned calls = 0;
        CHECK(!pending.FinishDraw(7, [&](const PendingView& v) {
            ++calls;
            return v.binding != 3;
        }) && calls == 1, "a failed view must discard the remainder of that draw");
        CHECK(pending.FinishDraw(9, [](const PendingView& v) { return v.array && v.binding == 6; }),
              "the next draw lost its binding");
        pending.Reset();
        CHECK(!pending.FinishDraw(9, [](const PendingView&) { return true; }), "stale view after reset");
    }

    // 1. Format byte-per-pixel table
    CHECK(SurfaceFormatBpp(VK_FORMAT_R8_UNORM) == 1u, "R8 bpp != 1");
    CHECK(SurfaceFormatBpp(VK_FORMAT_R8G8_UNORM) == 2u, "R8G8 bpp != 2");
    CHECK(SurfaceFormatBpp(VK_FORMAT_D16_UNORM) == 2u, "D16 bpp != 2");
    CHECK(SurfaceFormatBpp(VK_FORMAT_R8G8B8A8_UNORM) == 4u, "RGBA8 bpp != 4");
    CHECK(SurfaceFormatBpp(VK_FORMAT_B10G11R11_UFLOAT_PACK32) == 4u, "B10G11R11 bpp != 4");
    CHECK(SurfaceFormatBpp(VK_FORMAT_D32_SFLOAT_S8_UINT) == 8u, "D32S8 bpp != 8");
    CHECK(SurfaceFormatBpp(VK_FORMAT_R16G16B16A16_SFLOAT) == 8u, "RGBA16F bpp != 8");
    CHECK(SurfaceFormatBpp(VK_FORMAT_R32G32B32A32_SFLOAT) == 16u, "RGBA32F bpp != 16");

    // 2. Exact Tegra Block-Linear cubemap mip chain & GOB padding
    {
        const uint64_t mip0 = ComputeBlockLinearSurfaceBytes(128u, 128u, 1u, 1u, 1u, 4u, 16u, 1u);
        CHECK(mip0 == 0x10000ull, "128x128 4bpp mip0 != 0x10000");
        TegraMipLevelInfo tmi[16]{};
        size_t cube_stride = 0u;
        ComputeTegraMipLayout(128u, 128u, 1u, 1u, 1u, 4u, 16u, 1u, 0u, 8u, false, tmi, &cube_stride);
        CHECK(cube_stride == 0x16000u, "128x128 8-mip B10G11R11 cubemap stride != 0x16000");
        CHECK(tmi[1].src_offset == 0x10000u, "128x128 mip1 offset != 0x10000");

        // Switch 2 native GOB vs Maxwell GOB swizzle parity check on a non-trivial 64x32 RGBA8 surface
        const uint32_t sw_w = 64u, sw_h = 32u;
        std::vector<uint8_t> bl_buf(static_cast<size_t>(sw_w) * sw_h * 4u, 0u);
        for (size_t i = 0; i < bl_buf.size(); ++i) bl_buf[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        std::vector<uint8_t> lin_sw2(bl_buf.size(), 0u), lin_max(bl_buf.size(), 0u);
        DeswizzleBlockLinear(lin_sw2.data(), bl_buf.data(), sw_w, sw_h, 4u, 4u, false);
        DeswizzleBlockLinear(lin_max.data(), bl_buf.data(), sw_w, sw_h, 4u, 4u, true);
        CHECK(std::memcmp(lin_sw2.data(), lin_max.data(), bl_buf.size()) != 0,
              "Switch 2 vs Maxwell GOB deswizzle should differ on 64x32 surface");
    }

    // 3. GobPaddedDimScore exact / GOB-padded / mismatch bands
    CHECK(GobPaddedDimScore(1280u, 720u, 1280u, 720u, 4u) == 0u, "exact dim score != 0");
    const uint32_t gob_sc = GobPaddedDimScore(1280u, 768u, 1280u, 720u, 4u);
    CHECK(gob_sc >= 1u && gob_sc < 192u, "GOB-padded dim score out of range");
    CHECK(GobPaddedDimScore(1920u, 1080u, 640u, 360u, 4u) >= 256u, "non-GOB mismatch score < 256");

    // 4. Unified ImageRegistry lookup across Rt, Depth, Vol + all SurfaceViewVariant + HasOverlappingRt
    ImageRegistry reg;
    reg.Clear();
    reg.Reserve(16);
    // Slot 1: sRGB RT with UNORM alias
    reg.AddRt(1u, 0x10000000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_SRGB, true, 100ull, true, false, false, false);
    // Slot 2: B10G11R11 RT with E5B9G9R9 + R32_UINT + storage support
    reg.AddRt(2u, 0x20000000ull, 1280u, 720u, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false, 100ull, false, true, true, true);
    // Slot 3: 128x128 B10G11R11 face RT (candidate for HasOverlappingRt cubemap check)
    reg.AddRt(3u, 0x30016000ull, 128u, 128u, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false, 100ull, false, false, false, true);
    // Depth slot 0: D16 1600x1600x3 cascade array
    const uint32_t d_moffs[8] = {0u};
    reg.AddDepth(0u, 0x40000000ull, 1600u, 1600u, 3u, 1u, 0x514000ull, d_moffs, VK_FORMAT_D16_UNORM, 100ull, true);
    // Vol slot 0: 128x128 Cubemap with 8 mips (mip 0..7 views)
    reg.AddVol(0u, 0x50000000ull, 128u, 128u, 1u, 6u, 8u, 3u, 0x16000ull, 0x10000ull,
               VK_FORMAT_B10G11R11_UFLOAT_PACK32, 100ull, true, false, 0xFFu);
    // Vol slot 1: 128x128x2 CubeArray
    reg.AddVol(1u, 0x60000000ull, 128u, 128u, 2u, 12u, 8u, 8u, 0x16000ull, 0x10000ull,
               VK_FORMAT_R16G16B16A16_SFLOAT, 100ull, false, true, 0xFFu);
    reg.Finalize();
    CHECK(reg.Size() == 6u, "ImageRegistry::Size mismatch");

    // sRGB vs UNORM alias
    {
        SurfaceQuery q{};
        q.gpu_va = 0x10000000ull; q.width = 1920u; q.height = 1080u; q.tex_type = 1u;
        q.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; q.srgb = false;
        const SurfaceMatch m = reg.Find(q);
        CHECK(m.matched && m.kind == SurfaceKind::Rt && m.slot == 1u && m.view == SurfaceViewVariant::Unorm,
              "ImageRegistry UNORM alias failed");
        q.want_vk_fmt = VK_FORMAT_R8G8B8A8_SRGB; q.srgb = true;
        const SurfaceMatch ms = reg.Find(q);
        CHECK(ms.matched && ms.slot == 1u && ms.view == SurfaceViewVariant::Default,
              "ImageRegistry sRGB default view failed");
    }
    // B10G11R11 -> E5B9G9R9, R32_UINT, and storage query
    {
        SurfaceQuery q{};
        q.gpu_va = 0x20000000ull; q.width = 1280u; q.height = 720u; q.tex_type = 1u;
        q.tic_fmt = 0x20u; q.want_vk_fmt = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        const SurfaceMatch me = reg.Find(q);
        CHECK(me.matched && me.slot == 2u && me.view == SurfaceViewVariant::E5B9G9R9, "E5B9G9R9 alias failed");
        q.tic_fmt = 0x0Eu; q.want_vk_fmt = VK_FORMAT_R32_UINT; q.for_storage = true;
        const SurfaceMatch mr = reg.Find(q);
        CHECK(mr.matched && mr.slot == 2u && mr.view == SurfaceViewVariant::R32Uint, "R32Uint storage alias failed");
        // Slot 1 does NOT support storage -> must not match when for_storage=true
        q.gpu_va = 0x10000000ull; q.width = 1920u; q.height = 1080u;
        q.tic_fmt = 0x08u; q.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; q.for_storage = true;
        CHECK(!reg.Find(q).matched, "non-storage RT matched for_storage=true");
    }
    // DepthArray + exclude_depth_va
    {
        SurfaceQuery q{};
        q.gpu_va = 0x40000000ull; q.width = 1600u; q.height = 1600u; q.depth = 3u; q.tex_type = 5u;
        q.want_vk_fmt = VK_FORMAT_D16_UNORM;
        const SurfaceMatch md = reg.Find(q);
        CHECK(md.matched && md.kind == SurfaceKind::Depth && md.view == SurfaceViewVariant::DepthArray,
              "DepthArray lookup failed");
        q.exclude_depth_va = 0x40000000ull;
        CHECK(!reg.Find(q).matched, "exclude_depth_va did not exclude active depth surface");
    }
    // Unrendered/stale RT aliasing an active Depth surface at the same VA must resolve to Depth;
    // a rendered RT at the same frame wins for color TICs while a depth TIC (0x29..0x3E) prefers Depth.
    {
        CHECK(!tegra::IsDepthStencilTicFormat(0x09u), "R32 color TIC must not match depth-stencil");
        CHECK(!tegra::IsDepthStencilTicFormat(0x28u), "0x28 below depth-stencil TIC range");
        CHECK(tegra::IsDepthStencilTicFormat(0x29u), "Z24S8 must match depth-stencil TIC");
        CHECK(tegra::IsDepthStencilTicFormat(0x2Fu), "Z32 must match depth-stencil TIC");
        CHECK(tegra::IsDepthStencilTicFormat(0x30u), "Z32_X24S8 must match depth-stencil TIC");
        CHECK(tegra::IsDepthStencilTicFormat(0x3Au), "Z16 must match depth-stencil TIC");
        CHECK(tegra::IsDepthStencilTicFormat(0x3Eu), "0x3E top of depth-stencil TIC range");
        CHECK(!tegra::IsDepthStencilTicFormat(0x3Fu), "0x3F above depth-stencil TIC range");

        ImageRegistry dreg;
        dreg.Clear();
        dreg.Reserve(4);
        dreg.AddRt(404u, 0x80000000ull, 1920u, 1080u, VK_FORMAT_R32_SFLOAT, false, 100ull,
                   false, false, false, false, /*last_render_frame=*/0ull);
        dreg.AddDepth(12u, 0x80000000ull, 1920u, 1080u, 1u, 1u, 0ull, nullptr,
                      VK_FORMAT_D32_SFLOAT_S8_UINT, 100ull, false);
        dreg.Finalize();
        SurfaceQuery q{};
        q.gpu_va = 0x80000000ull; q.width = 1920u; q.height = 1080u; q.tex_type = 1u;
        q.tic_fmt = 0x2Fu; q.want_vk_fmt = VK_FORMAT_R32_SFLOAT;
        const SurfaceMatch m0 = dreg.Find(q);
        CHECK(m0.matched && m0.kind == SurfaceKind::Depth && m0.slot == 12u,
              "unrendered RT shadowed active Depth slot at same VA");

        ImageRegistry dreg2;
        dreg2.Clear();
        dreg2.Reserve(4);
        dreg2.AddRt(405u, 0x80000000ull, 1920u, 1080u, VK_FORMAT_R32_SFLOAT, false, 100ull,
                    false, false, false, false, /*last_render_frame=*/100ull);
        dreg2.AddDepth(13u, 0x80000000ull, 1920u, 1080u, 1u, 1u, 0ull, nullptr,
                       VK_FORMAT_D32_SFLOAT_S8_UINT, 100ull, false);
        dreg2.Finalize();
        // Depth TIC (Z32=0x2F) with live same-frame Depth must resolve to Depth even if a color RT aliased the VA.
        const SurfaceMatch m1_depth = dreg2.Find(q);
        CHECK(m1_depth.matched && m1_depth.kind == SurfaceKind::Depth && m1_depth.slot == 13u,
              "depth-stencil TIC should prefer same-frame live Depth over aliased color RT");
        // Color TIC (R32=0x09) with same-frame rendered RT must resolve to Rt.
        SurfaceQuery q_col = q;
        q_col.tic_fmt = 0x09u;
        const SurfaceMatch m1_col = dreg2.Find(q_col);
        CHECK(m1_col.matched && m1_col.kind == SurfaceKind::Rt && m1_col.slot == 405u,
              "same-frame rendered RT should take priority over Depth slot for color TIC");
        // Older Depth (< RT render frame) must still lose to newer rendered RT even on depth TIC.
        ImageRegistry dreg_old;
        dreg_old.Clear();
        dreg_old.Reserve(4);
        dreg_old.AddRt(406u, 0x80000000ull, 1920u, 1080u, VK_FORMAT_R32_SFLOAT, false, 101ull,
                       false, false, false, false, /*last_render_frame=*/101ull);
        dreg_old.AddDepth(14u, 0x80000000ull, 1920u, 1080u, 1u, 1u, 0ull, nullptr,
                          VK_FORMAT_D32_SFLOAT_S8_UINT, 100ull, false);
        dreg_old.Finalize();
        const SurfaceMatch m_old = dreg_old.Find(q);
        CHECK(m_old.matched && m_old.kind == SurfaceKind::Rt && m_old.slot == 406u,
              "newer rendered RT must beat stale older-frame Depth");

        // Regression test: an older-frame 2D Vol must NEVER shadow a newer rendered RT at the same VA,
        // while a same-frame Vol still takes priority for mipmapped/layered targets.
        ImageRegistry vreg;
        vreg.Clear();
        vreg.Reserve(4);
        vreg.AddVol(7u, 0x815c980000ull, 1920u, 1080u, 1u, 1u, 1u, 1u, 0ull, 1920u * 1080u * 4u,
                    VK_FORMAT_R8G8B8A8_UNORM, /*last_used_frame=*/50ull, false, false, 1u);
        vreg.AddRt(163u, 0x815c980000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull,
                   false, false, false, false, /*last_render_frame=*/100ull);
        vreg.Finalize();
        SurfaceQuery qv{};
        qv.gpu_va = 0x815c980000ull; qv.width = 1920u; qv.height = 1080u; qv.tex_type = 1u;
        qv.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        const SurfaceMatch mv_rt = vreg.Find(qv);
        CHECK(mv_rt.matched && mv_rt.kind == SurfaceKind::Rt && mv_rt.slot == 163u,
              "newer rendered RT must beat stale older-frame Vol at same VA");
        ImageRegistry vreg_same;
        vreg_same.Clear();
        vreg_same.Reserve(4);
        vreg_same.AddVol(8u, 0x815c980000ull, 1920u, 1080u, 1u, 1u, 1u, 1u, 0ull, 1920u * 1080u * 4u,
                         VK_FORMAT_R8G8B8A8_UNORM, /*last_used_frame=*/100ull, false, false, 1u);
        vreg_same.AddRt(164u, 0x815c980000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull,
                        false, false, false, false, /*last_render_frame=*/100ull);
        vreg_same.Finalize();
        const SurfaceMatch mv_same = vreg_same.Find(qv);
        CHECK(mv_same.matched && mv_same.kind == SurfaceKind::Vol && mv_same.slot == 8u,
              "same-frame Vol should retain priority over RT at same VA");

        // Regression test (Wave 5C): sampling an older-written Vol on frame 100 bumps last_used_frame
        // to 100 while last_write_frame stays 50; a live RT rendered on frame 100 MUST beat it!
        ImageRegistry vreg_sampled;
        vreg_sampled.Clear();
        vreg_sampled.Reserve(4);
        vreg_sampled.AddVol(9u, 0x815c980000ull, 1920u, 1080u, 1u, 1u, 1u, 1u, 0ull, 1920u * 1080u * 4u,
                            VK_FORMAT_R8G8B8A8_UNORM, /*last_used_frame=*/100ull, false, false, 1u,
                            nullptr, 0ull, false, /*last_write_frame=*/50ull);
        vreg_sampled.AddRt(165u, 0x815c980000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull,
                           false, false, false, false, /*last_render_frame=*/100ull);
        vreg_sampled.Finalize();
        const SurfaceMatch mv_sampled = vreg_sampled.Find(qv);
        CHECK(mv_sampled.matched && mv_sampled.kind == SurfaceKind::Rt && mv_sampled.slot == 165u,
              "live rendered RT must beat older-written Vol even if Vol was sampled on current frame");

        // Regression test (Wave 5C): an unrendered RT (last_render_frame==0) with matching format must
        // NEVER beat a rendered RT (last_render_frame>0) at the same VA.
        ImageRegistry rreg_unren;
        rreg_unren.Clear();
        rreg_unren.Reserve(4);
        rreg_unren.AddRt(10u, 0x815d000000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull,
                         false, false, false, false, /*last_render_frame=*/0ull);
        rreg_unren.AddRt(11u, 0x815d000000ull, 1920u, 1080u, VK_FORMAT_B8G8R8A8_UNORM, false, 99ull,
                         false, false, false, false, /*last_render_frame=*/99ull);
        rreg_unren.Finalize();
        SurfaceQuery qr{};
        qr.gpu_va = 0x815d000000ull; qr.width = 1920u; qr.height = 1080u; qr.tex_type = 1u;
        qr.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        const SurfaceMatch mr_unren = rreg_unren.Find(qr);
        CHECK(mr_unren.matched && mr_unren.kind == SurfaceKind::Rt && mr_unren.slot == 11u,
              "rendered RT must beat unrendered placeholder RT even if unrendered format matches");

        // DRS GOB-padded depth recency: newer unpadded 854x480 Depth must beat stale exact-dim 864x480 Depth.
        ImageRegistry dreg_drs;
        dreg_drs.Clear();
        dreg_drs.Reserve(4);
        dreg_drs.AddDepth(20u, 0x814C80D000ull, 864u, 480u, 1u, 1u, 0ull, nullptr,
                          VK_FORMAT_D32_SFLOAT, /*last_used_frame=*/99ull, false);
        dreg_drs.AddDepth(21u, 0x814C80D000ull, 854u, 480u, 1u, 1u, 0ull, nullptr,
                          VK_FORMAT_D32_SFLOAT, /*last_used_frame=*/100ull, false);
        dreg_drs.Finalize();
        SurfaceQuery q_drs{};
        q_drs.gpu_va = 0x814C80D000ull; q_drs.width = 864u; q_drs.height = 480u; q_drs.tex_type = 1u;
        q_drs.tic_fmt = 0x2Fu; q_drs.want_vk_fmt = VK_FORMAT_D32_SFLOAT;
        const SurfaceMatch m_drs = dreg_drs.Find(q_drs);
        CHECK(m_drs.matched && m_drs.kind == SurfaceKind::Depth && m_drs.slot == 21u,
              "newer GOB-compatible DRS depth (854x480) must beat stale padded slot (864x480)");

        // Regression test (Wave 6A): a zombie/unrendered or dim/BPP-mismatched Depth slot must NEVER
        // shadow a non-depth LUT or compressed texture reusing the same VA.
        ImageRegistry dreg_lut;
        dreg_lut.Clear();
        dreg_lut.Reserve(4);
        dreg_lut.AddDepth(22u, 0x8160000000ull, 1920u, 1080u, 1u, 1u, 0ull, nullptr,
                          VK_FORMAT_D32_SFLOAT_S8_UINT, /*last_used_frame=*/100ull, false,
                          /*last_render_frame=*/100ull);
        dreg_lut.AddDepth(23u, 0x8161000000ull, 1920u, 1080u, 1u, 1u, 0ull, nullptr,
                          VK_FORMAT_D32_SFLOAT_S8_UINT, /*last_used_frame=*/100ull, false,
                          /*last_render_frame=*/0ull);
        dreg_lut.Finalize();
        SurfaceQuery q_lut{};
        q_lut.gpu_va = 0x8160000000ull; q_lut.width = 128u; q_lut.height = 2u; q_lut.tex_type = 1u;
        q_lut.tic_fmt = 0x03u; q_lut.want_vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        CHECK(!dreg_lut.Find(q_lut).matched,
              "128x2 RGBA16F LUT must never alias onto 1920x1080 D32S8 Depth slot");

        // Regression test (Wave 11I): BGRA8<->RGBA8 sampled match, fresher render_frame priority over
        // older RGBA8 RT or unwritten Vol, BGRA8 compute storage Rgba8Storage view, and UNORM->sRGB Srgb view.
        {
            ImageRegistry mreg;
            mreg.Clear();
            mreg.Reserve(8);
            mreg.AddRt(10u, 0x815c820000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_UNORM, false, 50ull,
                       false, false, false, true, /*last_render_frame=*/50ull);
            mreg.AddRt(163u, 0x815c820000ull, 1920u, 1080u, VK_FORMAT_B8G8R8A8_UNORM, false, 10163ull,
                       false, false, true, true, /*last_render_frame=*/10163ull, 0ull,
                       /*has_rgba8_storage=*/true, /*has_srgb=*/true);
            mreg.AddVol(1u, 0x815c820000ull, 1920u, 1080u, 1u, 1u, 1u, 1u, 0ull, 0ull,
                        VK_FORMAT_R8G8B8A8_UNORM, 10163ull, false, false, 0u, nullptr, 0ull, false,
                        /*last_write_frame=*/0ull);
            mreg.Finalize();
            SurfaceQuery q_bgra{};
            q_bgra.gpu_va = 0x815c820000ull; q_bgra.width = 1920u; q_bgra.height = 1080u; q_bgra.tex_type = 1u;
            q_bgra.tic_fmt = 0x08u; q_bgra.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; q_bgra.for_storage = false;
            const SurfaceMatch m_bgra = mreg.Find(q_bgra);
            CHECK(m_bgra.matched && m_bgra.kind == SurfaceKind::Rt && m_bgra.slot == 163u,
                  "fresher BGRA8 RT must beat stale RGBA8 RT and unwritten Vol on TIC 0x08 sampled query");

            SurfaceQuery q_st = q_bgra;
            q_st.for_storage = true;
            const SurfaceMatch m_st = mreg.Find(q_st);
            CHECK(m_st.matched && m_st.kind == SurfaceKind::Rt && m_st.slot == 163u &&
                  m_st.view == SurfaceViewVariant::Rgba8Storage,
                  "BGRA8 RT with Rgba8Storage view must satisfy R8G8B8A8_UNORM compute storage query");

            SurfaceQuery q_srgb = q_bgra;
            q_srgb.srgb = true;
            q_srgb.want_vk_fmt = VK_FORMAT_R8G8B8A8_SRGB;
            const SurfaceMatch m_srgb = mreg.Find(q_srgb);
            CHECK(m_srgb.matched && m_srgb.kind == SurfaceKind::Rt && m_srgb.slot == 163u &&
                  m_srgb.view == SurfaceViewVariant::Srgb,
                  "UNORM RT sampled via sRGB TIC must select SurfaceViewVariant::Srgb");
        }
        SurfaceQuery q_bc{};
        q_bc.gpu_va = 0x8160000000ull; q_bc.width = 1920u; q_bc.height = 1080u; q_bc.tex_type = 1u;
        q_bc.tic_fmt = 0x24u; q_bc.want_vk_fmt = VK_FORMAT_UNDEFINED;
        CHECK(!dreg_lut.Find(q_bc).matched,
              "block-compressed non-depth TIC must never alias onto Depth slot");
        SurfaceQuery q_unren{};
        q_unren.gpu_va = 0x8161000000ull; q_unren.width = 1920u; q_unren.height = 1080u; q_unren.tex_type = 1u;
        q_unren.tic_fmt = 0x09u; q_unren.want_vk_fmt = VK_FORMAT_R32_SFLOAT;
        CHECK(!dreg_lut.Find(q_unren).matched,
              "unrendered zombie Depth slot (last_render_frame==0) must never shadow non-depth texture");
    }
    // Cube, CubeArray, VolMip, and skip_vol
    {
        SurfaceQuery q{};
        q.gpu_va = 0x50000000ull; q.width = 128u; q.height = 128u; q.depth = 1u; q.tex_type = 3u;
        q.want_vk_fmt = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        const SurfaceMatch mc = reg.Find(q);
        CHECK(mc.matched && mc.kind == SurfaceKind::Vol && mc.slot == 0u && mc.view == SurfaceViewVariant::Cube,
              "Cube lookup failed");
        q.skip_vol = true;
        CHECK(!reg.Find(q).matched, "skip_vol did not skip Vol surface");
        q.skip_vol = false;
        q.gpu_va = 0x50010000ull; q.width = 64u; q.height = 64u; q.tex_type = 5u; // mip 1 2D-Array view of cube slot 0
        const SurfaceMatch mm = reg.Find(q);
        CHECK(mm.matched && mm.kind == SurfaceKind::Vol && mm.slot == 0u &&
                  mm.view == SurfaceViewVariant::VolMip && mm.sub_mip == 1u,
              "VolMip sub-mip lookup failed");
        q.gpu_va = 0x60000000ull; q.width = 128u; q.height = 128u; q.depth = 2u; q.tex_type = 8u;
        q.want_vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        const SurfaceMatch mca = reg.Find(q);
        CHECK(mca.matched && mca.kind == SurfaceKind::Vol && mca.slot == 1u &&
                  mca.view == SurfaceViewVariant::CubeArray,
              "CubeArray lookup failed");
    }
    // Different packed cubes reuse the same GOB-aligned base address.
    {
        ImageRegistry cubes;
        cubes.Clear();
        for (const uint16_t side : {8, 4, 2}) {
            cubes.AddVol(side, 0x70000000, side, side, 1, 6, 1, 3, 512, 512,
                         VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1, true, true, 1);
        }
        cubes.Finalize();
        SurfaceQuery q{};
        q.gpu_va = 0x70000000;
        q.tex_type = 3;
        q.depth = 1;
        q.want_vk_fmt = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        for (const uint32_t side : {2u, 4u, 8u}) {
            q.width = q.height = side;
            const auto m = cubes.Find(q);
            CHECK(m.matched && m.slot == side && m.view == SurfaceViewVariant::Cube,
                  "Overlapping cube lookup selected a padded alias");
        }
    }
    // FindOverlapping + HasOverlappingRt format check
    {
        std::vector<const ImageRegistry::Entry*> hits;
        reg.FindOverlapping(0x30000000ull, 0x30084000ull, hits);
        CHECK(hits.size() == 1u && hits[0]->slot == 3u, "FindOverlapping failed on RT slot 3");
        CHECK(reg.HasOverlappingRt(0x30000000ull, 0x30084000ull, 128u, 128u,
                                   VK_FORMAT_B10G11R11_UFLOAT_PACK32, 0x21u),
              "HasOverlappingRt missed format-compatible face");
        CHECK(!reg.HasOverlappingRt(0x30000000ull, 0x30084000ull, 128u, 128u,
                                    VK_FORMAT_R8G8_UNORM, 0x18u),
              "HasOverlappingRt matched format-incompatible face");
    }

    // 5. GOB-padded R32_UINT storage alias, int-vs-float sampler guard, and stale-size rejection
    {
        ImageRegistry reg2;
        reg2.Clear();
        reg2.Reserve(8);
        // Slot 10: 864x480 RGBA8_UNORM RT (GOB-padded from 854x480) with R32_UINT alias + storage
        reg2.AddRt(10u, 0x70000000ull, 864u, 480u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull, false, false, true, true);
        // Slot 11: stray exact-size 854x480 R32_UINT RT at the same VA
        reg2.AddRt(11u, 0x70000000ull, 854u, 480u, VK_FORMAT_R32_UINT, false, 101ull, false, false, false, true);
        // Slot 12: stale 656x113 R8_UNORM UI RT at video Y-plane VA
        reg2.AddRt(12u, 0x71000000ull, 656u, 113u, VK_FORMAT_R8_UNORM, false, 100ull, false, false, false, true);
        // Slot 13: integer-only R32_UINT RT at a distinct VA
        reg2.AddRt(13u, 0x72000000ull, 854u, 480u, VK_FORMAT_R32_UINT, false, 100ull, false, false, false, true);
        reg2.Finalize();

        // Storage R32_UINT on 854x480 matches GOB-padded RGBA8_UNORM with R32Uint view when alone,
        // and when both exist prefers exact R32_UINT or GOB-padded R32_UINT alias cleanly.
        SurfaceQuery qs{};
        qs.gpu_va = 0x70000000ull; qs.width = 854u; qs.height = 480u; qs.tex_type = 1u;
        qs.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qs.for_storage = false;
        const SurfaceMatch mf = reg2.Find(qs);
        CHECK(mf.matched && mf.kind == SurfaceKind::Rt && mf.slot == 10u && mf.view == SurfaceViewVariant::Default,
              "Float sampler failed to prefer GOB-padded RGBA8_UNORM over exact-size R32_UINT");

        // Float sampler must never bind an integer-only R32_UINT RT
        SurfaceQuery qi{};
        qi.gpu_va = 0x72000000ull; qi.width = 854u; qi.height = 480u; qi.tex_type = 1u;
        qi.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qi.for_storage = false;
        CHECK(!reg2.Find(qi).matched, "Float sampler matched integer-only R32_UINT RT");

        // Non-GOB-padded stale UI RT (656x113) must never hijack 1920x1080 video plane
        SurfaceQuery qv{};
        qv.gpu_va = 0x71000000ull; qv.width = 1920u; qv.height = 1080u; qv.tex_type = 1u;
        qv.want_vk_fmt = VK_FORMAT_R8_UNORM; qv.for_storage = false;
        CHECK(!reg2.Find(qv).matched, "1920x1080 query matched non-GOB-padded 656x113 stale RT");

        // Storage R32_UINT on 854x480 against GOB-padded 864x480 RGBA8_UNORM alone -> R32Uint view
        ImageRegistry reg3;
        reg3.Clear();
        reg3.AddRt(10u, 0x70000000ull, 864u, 480u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull, false, false, true, true);
        reg3.Finalize();
        SurfaceQuery qst{};
        qst.gpu_va = 0x70000000ull; qst.width = 854u; qst.height = 480u; qst.tex_type = 1u;
        qst.want_vk_fmt = VK_FORMAT_R32_UINT; qst.for_storage = true;
        const SurfaceMatch mst = reg3.Find(qst);
        CHECK(mst.matched && mst.kind == SurfaceKind::Rt && mst.slot == 10u && mst.view == SurfaceViewVariant::R32Uint,
              "R32_UINT storage query failed to alias GOB-padded 864x480 RGBA8_UNORM RT");

        // Transient GPU VA reused between a 3D fog volume (32x24x64, type=2) and a 2D main color RT
        // (1920x1080, type=1): compute 2D sampler must NEVER bind the 3D volume, and must resolve the 2D RT.
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(2u, 32u, 24u, 64u, 1u, 1920u, 1080u, 1u),
              "2D compute TIC falsely matched aliased 3D vol_pool_ slot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(2u, 32u, 24u, 64u, 2u, 64u, 32u, 64u),
              "3D compute TIC falsely matched differently-sized 3D vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(2u, 32u, 24u, 64u, 2u, 32u, 24u, 64u),
              "3D compute TIC failed to match exact 3D vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(1u, 1920u, 1080u, 1u, 1u, 1920u, 1080u, 1u),
              "2D compute TIC failed to match exact 2D vol_pool_ slot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(3u, 128u, 128u, 1u, 1u, 128u, 128u, 1u),
              "2D compute TIC falsely matched cubemap vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(3u, 128u, 128u, 1u, 5u, 128u, 128u, 6u),
              "2D-array compute TIC failed to match cubemap vol_pool_ slot");
        // Format-aware compute aliasing: same-dim 2D/3D vol_pool_ slot with incompatible format
        // (e.g. stale 960x540 R8_UNORM sky mask vs live 960x540 R16_SFLOAT depth) must be rejected.
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(1u, 960u, 540u, 1u, 1u, 960u, 540u, 1u,
                                                       VK_FORMAT_R8_UNORM, VK_FORMAT_R16_SFLOAT, 0x1bu, false),
              "2D compute TIC R16_SFLOAT falsely matched stale R8_UNORM vol_pool_ slot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(1u, 960u, 540u, 1u, 1u, 960u, 540u, 1u,
                                                       VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SFLOAT, 0x1bu, false),
              "2D compute TIC R16_SFLOAT falsely matched R16_UNORM vol_pool_ slot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(2u, 64u, 36u, 48u, 2u, 64u, 36u, 48u,
                                                       VK_FORMAT_R8G8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT, 0x05u, false),
              "3D compute TIC RGBA16F falsely matched R8G8_UNORM vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(1u, 960u, 540u, 1u, 1u, 960u, 540u, 1u,
                                                      VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_SFLOAT, 0x1bu, false),
              "2D compute TIC failed to match exact R16_SFLOAT vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(1u, 960u, 540u, 1u, 1u, 960u, 540u, 1u,
                                                      VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM, 0x08u, false),
              "2D compute TIC UNORM failed to match compatible sRGB vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(1u, 960u, 540u, 1u, 1u, 960u, 540u, 1u,
                                                      VK_FORMAT_R8_UNORM, VK_FORMAT_UNDEFINED, 0u, false),
              "2D compute TIC VK_FORMAT_UNDEFINED should remain compatible");
        ImageRegistry reg4;
        reg4.Clear();
        reg4.AddVol(32u, 0x8114487000ull, 32u, 24u, 64u, 1u, 1u, 2u, 0ull, 0ull,
                    VK_FORMAT_R16G16B16A16_SFLOAT, 100ull, false, false, 0u);
        reg4.AddRt(323u, 0x8114487000ull, 1920u, 1080u, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                   false, 100ull, false, false, false, true);
        reg4.Finalize();
        SurfaceQuery q2d{};
        q2d.gpu_va = 0x8114487000ull; q2d.width = 1920u; q2d.height = 1080u; q2d.tex_type = 1u;
        q2d.want_vk_fmt = VK_FORMAT_B10G11R11_UFLOAT_PACK32; q2d.for_storage = false;
        const SurfaceMatch m2d = reg4.Find(q2d);
        CHECK(m2d.matched && m2d.kind == SurfaceKind::Rt && m2d.slot == 323u,
              "2D RT query at aliased 3D vol VA failed to resolve 2D RT");
        SurfaceQuery q3d{};
        q3d.gpu_va = 0x8114487000ull; q3d.width = 32u; q3d.height = 24u; q3d.depth = 64u; q3d.tex_type = 2u;
        q3d.want_vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT; q3d.for_storage = false;
        const SurfaceMatch m3d = reg4.Find(q3d);
        CHECK(m3d.matched && m3d.kind == SurfaceKind::Vol && m3d.slot == 32u,
              "3D volume query at aliased 2D RT VA failed to resolve 3D volume");

        // Independent X/Y GOB padding: Maxwell3D 1-bpp R8_UINT RT with GOB-padded width (384) and
        // viewport-clamped height (333) must match a 336x336 sampling TIC instead of falling through
        // to stale CPU guest memory, while rejecting genuinely mismatched dimensions (512x333).
        CHECK(GobPaddedDimScore(384u, 333u, 336u, 336u, 1u) < 255u,
              "1-bpp 384x333 RT failed to match 336x336 GOB-padded TIC");
        CHECK(GobPaddedDimScore(512u, 333u, 336u, 336u, 1u) >= 256u,
              "1-bpp 512x333 RT falsely matched 336x336 TIC beyond 64-px GOB width");

        // Dual-mapped GMMU CPU-VA alias lookup (ImageRegistry::HasAnyCpuVa + FindByCpuVa)
        // and TegraIntraGobOffset <-> DeswizzleBlockLinear bit-exact parity for 256x3 RGBA32F (bh=1).
        {
            ImageRegistry reg_alias;
            reg_alias.Clear();
            reg_alias.AddRt(12u, 0x812ec8f000ull, 256u, 3u, VK_FORMAT_R32G32B32A32_SFLOAT, false, 1601ull,
                            false, false, false, true, 1601ull, 0x1368c8a000ull);
            reg_alias.Finalize();
            CHECK(reg_alias.HasAnyCpuVa(), "ImageRegistry::HasAnyCpuVa should be true when cpu_va is set");
            SurfaceQuery qa{};
            qa.gpu_va = 0x1368c8a000ull;
            qa.width = 256u; qa.height = 3u; qa.tex_type = 1u;
            qa.want_vk_fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
            CHECK(!reg_alias.Find(qa).matched, "Direct GPU-VA lookup must miss 1:1 CPU alias");
            const SurfaceMatch ma = reg_alias.FindByCpuVa(0x1368c8a000ull, qa);
            CHECK(ma.matched && ma.kind == SurfaceKind::Rt && ma.slot == 12u,
                  "FindByCpuVa failed to match dual-mapped 256x3 RGBA32F RT via CPU alias");

            constexpr uint32_t kLutW = 256u, kLutH = 3u, kBpp = 16u, kBh = 1u;
            const size_t bl_sz = BlockLinearSize(kLutW, kLutH, kBpp, kBh);
            CHECK(bl_sz == 0x8000u, "256x3 RGBA32F bh=1 BlockLinearSize != 0x8000");
            std::vector<uint8_t> src_lin(kLutW * kLutH * kBpp);
            for (uint32_t y = 0; y < kLutH; ++y) {
                for (uint32_t x = 0; x < kLutW; ++x) {
                    const float px[4] = {
                        static_cast<float>(x) / 255.0f,
                        static_cast<float>(y + 1u) * 0.35f,
                        0.833f - static_cast<float>(x) * 0.001f,
                        0.506f,
                    };
                    std::memcpy(src_lin.data() + (static_cast<size_t>(y) * kLutW + x) * kBpp, px, kBpp);
                }
            }
            for (const bool mw : {false, true}) {
                std::vector<uint8_t> bl_mem(bl_sz, 0xA5u);
                const uint32_t row_bytes = kLutW * kBpp;
                const uint32_t gobs_x = (row_bytes + 63u) >> 6;
                for (uint32_t y = 0u; y < kLutH; ++y) {
                    const uint32_t gob_y = y >> 3;
                    const uint32_t in_gob_y = y & 7u;
                    const size_t rbase = static_cast<size_t>(gob_y) * gobs_x * 512u;
                    const uint8_t* srow = src_lin.data() + static_cast<size_t>(y) * row_bytes;
                    for (uint32_t x = 0u; x < row_bytes; x += 16u) {
                        const size_t off = rbase + static_cast<size_t>(x >> 6) * 512u +
                                           TegraIntraGobOffset(x & 63u, in_gob_y, mw);
                        std::memcpy(bl_mem.data() + off, srow + x, 16u);
                    }
                }
                std::vector<uint8_t> dec_lin(src_lin.size(), 0u);
                DeswizzleBlockLinear(dec_lin.data(), bl_mem.data(), kLutW, kLutH, kBpp, kBh, mw);
                CHECK(std::memcmp(dec_lin.data(), src_lin.data(), src_lin.size()) == 0,
                      "TegraIntraGobOffset sector swizzle failed bit-exact DeswizzleBlockLinear round-trip");
            }
        }
        ImageRegistry reg5;
        reg5.Clear();
        reg5.AddRt(132u, 0x8112c60000ull, 384u, 333u, VK_FORMAT_R8_UINT, false, 100ull, false, false, false, true);
        reg5.Finalize();
        SurfaceQuery qr8{};
        qr8.gpu_va = 0x8112c60000ull; qr8.width = 336u; qr8.height = 336u; qr8.tex_type = 1u;
        qr8.want_vk_fmt = VK_FORMAT_R8_UINT; qr8.for_storage = false;
        const SurfaceMatch mr8 = reg5.Find(qr8);
        CHECK(mr8.matched && mr8.kind == SurfaceKind::Rt && mr8.slot == 132u,
              "336x336 R8_UINT TIC failed to match 384x333 GOB-padded RT");

        // 4-bpp 2D VolSlot mutable format aliasing (R32_UINT <-> RGBA8_UNORM / BGRA8_UNORM / sRGB),
        // rejecting compressed (VK_FORMAT_UNDEFINED + non-zero tic_fmt), 8-bpp, and non-mutable slots.
        ImageRegistry reg_vmut;
        reg_vmut.Clear();
        reg_vmut.AddVol(3u, 0x7a5b5c00ull, 1920u, 1080u, 1u, 1u, 8u, 1u, 0ull, 0ull,
                        VK_FORMAT_R32_UINT, 100ull, false, false, 0xFFu, nullptr, 0ull, true);
        reg_vmut.AddVol(4u, 0x7b5b5c00ull, 1920u, 1080u, 1u, 1u, 8u, 1u, 0ull, 0ull,
                        VK_FORMAT_R32_UINT, 100ull, false, false, 0xFFu, nullptr, 0ull, false);
        reg_vmut.Finalize();
        SurfaceQuery qva{};
        qva.gpu_va = 0x7a5b5c00ull; qva.width = 1920u; qva.height = 1080u; qva.tex_type = 1u;
        qva.tic_fmt = 0x08u; qva.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qva.for_storage = false;
        const SurfaceMatch mva = reg_vmut.Find(qva);
        CHECK(mva.matched && mva.kind == SurfaceKind::Vol && mva.slot == 3u &&
                  mva.view == SurfaceViewVariant::FormatAlias,
              "4-bpp mutable R32_UINT VolSlot failed to alias RGBA8_UNORM");
        qva.want_vk_fmt = VK_FORMAT_B8G8R8A8_UNORM;
        const SurfaceMatch mvb = reg_vmut.Find(qva);
        CHECK(mvb.matched && mvb.kind == SurfaceKind::Vol && mvb.slot == 3u &&
                  mvb.view == SurfaceViewVariant::FormatAlias,
              "4-bpp mutable R32_UINT VolSlot failed to alias BGRA8_UNORM");
        qva.want_vk_fmt = VK_FORMAT_R8G8B8A8_SRGB; qva.srgb = true;
        const SurfaceMatch mvs = reg_vmut.Find(qva);
        CHECK(mvs.matched && mvs.kind == SurfaceKind::Vol && mvs.slot == 3u &&
                  mvs.view == SurfaceViewVariant::FormatAlias,
              "4-bpp mutable R32_UINT VolSlot failed to alias RGBA8_SRGB");
        qva.want_vk_fmt = VK_FORMAT_UNDEFINED; qva.tic_fmt = 0x27u; qva.srgb = false;
        CHECK(!reg_vmut.Find(qva).matched,
              "Compressed BC4 TIC (VK_FORMAT_UNDEFINED) falsely aliased 4-bpp VolSlot");
        qva.want_vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT; qva.tic_fmt = 0x05u;
        CHECK(!reg_vmut.Find(qva).matched,
              "8-bpp RGBA16F TIC falsely aliased 4-bpp VolSlot");
        qva.gpu_va = 0x7b5b5c00ull; qva.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qva.tic_fmt = 0x08u;
        CHECK(!reg_vmut.Find(qva).matched,
              "Non-mutable R32_UINT VolSlot falsely aliased RGBA8_UNORM");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(1u, 1920u, 1080u, 1u, 1u, 1920u, 1080u, 1u,
                                                      VK_FORMAT_R32_UINT, VK_FORMAT_R8G8B8A8_UNORM, 0x08u, false, true),
              "Compute TIC RGBA8_UNORM failed to alias mutable R32_UINT VolSlot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(1u, 1920u, 1080u, 1u, 1u, 1920u, 1080u, 1u,
                                                       VK_FORMAT_R32_UINT, VK_FORMAT_R8G8B8A8_UNORM, 0x08u, false, false),
              "Compute TIC RGBA8_UNORM falsely aliased non-mutable R32_UINT VolSlot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(1u, 1920u, 1080u, 1u, 1u, 1920u, 1080u, 1u,
                                                       VK_FORMAT_R32_UINT, VK_FORMAT_R8G8B8A8_UNORM, 0x08u, true, true),
              "Compute storage TIC RGBA8_UNORM falsely aliased R32_UINT VolSlot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(1u, 1920u, 1080u, 1u, 1u, 1920u, 1080u, 1u,
                                                       VK_FORMAT_R32_UINT, VK_FORMAT_R16G16B16A16_SFLOAT, 0x05u, false, true),
              "Compute TIC RGBA16F falsely aliased mutable 4-bpp R32_UINT VolSlot");

        // MSAA physical-to-logical RT matching (e.g. 4x MSAA 3840x2160 TIC resolving 1920x1088 logical RT)
        // must match the live RT slot without falsely matching unrelated 3x dimensions.
        ImageRegistry reg6;
        reg6.Clear();
        reg6.AddRt(3u, 0x5481b000ull, 1920u, 1088u, VK_FORMAT_R8G8B8A8_UNORM,
                   false, 100ull, false, false, false, true);
        reg6.Finalize();
        SurfaceQuery qmsaa{};
        qmsaa.gpu_va = 0x5481b000ull; qmsaa.width = 3840u; qmsaa.height = 2160u; qmsaa.tex_type = 1u;
        qmsaa.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qmsaa.for_storage = false;
        const SurfaceMatch mmsaa = reg6.Find(qmsaa);
        CHECK(mmsaa.matched && mmsaa.kind == SurfaceKind::Rt && mmsaa.slot == 3u,
              "4x MSAA physical 3840x2160 TIC failed to match 1920x1088 logical RT");
        SurfaceQuery qbad{};
        qbad.gpu_va = 0x5481b000ull; qbad.width = 5760u; qbad.height = 3240u; qbad.tex_type = 1u;
        qbad.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qbad.for_storage = false;
        const SurfaceMatch mbad = reg6.Find(qbad);
        CHECK(!mbad.matched, "Unrelated 3x physical TIC falsely matched 1920x1088 logical RT");
        // GPU-baked BC4 (256x256, want_vk_fmt=UNDEFINED, tic_fmt=0x27) over a 64x64 R16G16B16A16_UINT
        // RT must NEVER falsely match via 4x2 MSAA shift (must fall through to TryResolveGpuBakedBcTexture).
        ImageRegistry reg7;
        reg7.Clear();
        reg7.AddRt(1260u, 0x123b966000ull, 64u, 64u, VK_FORMAT_R16G16B16A16_UINT,
                   false, 100ull, false, false, false, true);
        reg7.Finalize();
        SurfaceQuery qbc4{};
        qbc4.gpu_va = 0x123b966000ull; qbc4.width = 256u; qbc4.height = 256u; qbc4.tex_type = 1u;
        qbc4.tic_fmt = 0x27u; qbc4.want_vk_fmt = VK_FORMAT_UNDEFINED; qbc4.for_storage = false;
        const SurfaceMatch mbc4 = reg7.Find(qbc4);
        CHECK(!mbc4.matched, "256x256 BC4 TIC falsely matched 64x64 R16G16B16A16_UINT RT via MSAA shift");

        // NACP SupportedLanguages offset 0x302C parsing + bounds safety
        std::vector<uint8_t> nacp(0x4000u, 0u);
        const uint32_t eu_mask = (1u << 1) | (1u << 2) | (1u << 3); // en-GB, ja, fr (no en-US)
        std::memcpy(nacp.data() + 0x302Cu, &eu_mask, sizeof(eu_mask));
        CHECK(loader::ControlTitles::SupportedLanguages(nacp.data(), nacp.size()) == eu_mask,
              "ControlTitles::SupportedLanguages 0x302C decode mismatch");
        CHECK(loader::ControlTitles::SupportedLanguages(nacp.data(), 0x302Eu) == 0u,
              "ControlTitles::SupportedLanguages short buffer must return 0");
    }
}

void TestFreeListAllocatorTopDown() {
    std::printf("[TEST] FreeListAllocator bottom-up + AllocTop coalescing...\n");
    constexpr uint64_t kCap = 544ull * 1024 * 1024;
    gpu::FreeListAllocator alloc;
    alloc.Init(kCap);

    // Simulate persistent bottom-up GPU-written allocations interleaved with a 246 MiB RO pool at top.
    uint64_t a0 = 0, a1 = 0, a2 = 0, big_field = 0, big_town = 0;
    CHECK(alloc.Alloc(100ull * 1024 * 1024, 256u, &a0) && a0 == 0ull, "Alloc a0 failed");
    CHECK(alloc.AllocTop(246ull * 1024 * 1024, 256u, &big_field) &&
              big_field == kCap - 246ull * 1024 * 1024,
          "AllocTop big_field failed");
    CHECK(alloc.Alloc(60ull * 1024 * 1024, 256u, &a1) && a1 == 100ull * 1024 * 1024, "Alloc a1 failed");
    CHECK(alloc.Alloc(42ull * 1024 * 1024, 256u, &a2) && a2 == 160ull * 1024 * 1024, "Alloc a2 failed");

    // Evict Field's 246 MiB RO pool; top must coalesce with middle free space -> 342 MiB contiguous!
    alloc.Free(big_field, 246ull * 1024 * 1024);
    CHECK(alloc.FreeBlockCount() == 1u && alloc.FreeBytes() == 342ull * 1024 * 1024,
          "Free did not coalesce into single 342 MiB block");
    CHECK(alloc.AllocTop(214ull * 1024 * 1024, 256u, &big_town) &&
              big_town == kCap - 214ull * 1024 * 1024,
          "AllocTop big_town failed after area swap");

    // Verify non-aligned tail handling on AllocTop.
    uint64_t unal = 0, al = 0;
    CHECK(alloc.AllocTop(100u, 1u, &unal), "AllocTop unaligned tail failed");
    CHECK(alloc.AllocTop(1024u, 256u, &al) && (al & 255ull) == 0ull && al + 1024ull <= unal,
          "AllocTop alignment failed");
    alloc.Free(al, 1024u);
    alloc.Free(unal, 100u);
    alloc.Free(big_town, 214ull * 1024 * 1024);
    alloc.Free(a2, 42ull * 1024 * 1024);
    alloc.Free(a1, 60ull * 1024 * 1024);
    alloc.Free(a0, 100ull * 1024 * 1024);
    CHECK(alloc.UsedBytes() == 0ull && alloc.FreeBlockCount() == 1u && alloc.FreeBytes() == kCap,
          "FreeListAllocator leaked or failed full coalesce");

    // Verify 128 MiB RT arena reserve ceiling (44 MiB bottom ceiling vs 84 MiB top reserve):
    // when [0..44 MiB) has 24 MiB occupied and jumbo reserve is relaxed on tight DM, 42 MiB and 59 MiB
    // depth surfaces must fit cleanly in the top 104 MiB free span without OOM.
    gpu::FreeListAllocator rt_ar;
    constexpr uint64_t kRtCap = 128ull * 1024 * 1024;
    constexpr uint64_t kSmallCeil = 44ull * 1024 * 1024;
    rt_ar.Init(kRtCap);
    uint64_t s0 = 0, d_fail = 0, d_ok1 = 0, d_ok2 = 0;
    CHECK(rt_ar.AllocBelow(24ull * 1024 * 1024, 65536u, kSmallCeil, &s0) && s0 == 0ull,
          "AllocBelow small RT failed");
    CHECK(!rt_ar.AllocBelow(42ull * 1024 * 1024, 65536u, kSmallCeil, &d_fail),
          "AllocBelow unexpectedly exceeded 44 MiB ceiling");
    CHECK(rt_ar.AllocTop(59ull * 1024 * 1024, 65536u, &d_ok1) &&
              d_ok1 == kRtCap - 59ull * 1024 * 1024,
          "Relaxed reserve AllocTop 59 MiB depth failed");
    CHECK(rt_ar.AllocTop(42ull * 1024 * 1024, 65536u, &d_ok2) &&
              d_ok2 + 42ull * 1024 * 1024 <= d_ok1,
          "Relaxed reserve AllocTop 42 MiB depth failed");
    rt_ar.Free(d_ok2, 42ull * 1024 * 1024);
    rt_ar.Free(d_ok1, 59ull * 1024 * 1024);
    CHECK(!rt_ar.IsRangeCompletelyFree(0ull, 4ull * 1024 * 1024), "Occupied chunk must not report free");
    CHECK(rt_ar.IsRangeCompletelyFree(24ull * 1024 * 1024, 16ull * 1024 * 1024), "Free middle chunk must report free");
    rt_ar.Free(s0, 24ull * 1024 * 1024);
    CHECK(rt_ar.IsRangeCompletelyFree(0ull, kRtCap), "Fully freed arena must report free");
    CHECK(rt_ar.UsedBytes() == 0ull && rt_ar.FreeBytes() == kRtCap, "rt_ar coalesce failed");

    // Verify JitMemory optional PC lookup table omission (saves 32 MiB/instance for MME64 JITs).
    cpu::JitMemory jm_no_tbl;
    CHECK(jm_no_tbl.Init(1024u * 1024u, /*allocate_lookup_table=*/false), "JitMemory(no_table) init failed");
    CHECK(jm_no_tbl.Lookup(0x1000ull) == nullptr, "Lookup on table-less JitMemory must return nullptr");
    const auto sl = jm_no_tbl.Reserve(64u);
    CHECK(sl.rw != nullptr && sl.rx != nullptr, "Reserve on table-less JitMemory must succeed");
    CHECK(!jm_no_tbl.Publish(0x1000ull, sl.rx), "Publish on table-less JitMemory must return false");
    CHECK(jm_no_tbl.Lookup(0x1000ull) == nullptr, "Lookup after Publish on table-less JitMemory must return nullptr");
    jm_no_tbl.Commit(sl, 64u);
    jm_no_tbl.Shutdown();
    std::printf("  PASS (bottom-up + top-down coalescing, IsRangeCompletelyFree & JitMemory no-table verified)\n");
}

void TestConfigQuitHotkey() {
    std::printf("[TEST] MariachiiConfig quit_hotkey masks & INI round-trip...\n");
    using ui::MariachiiConfig;
    MariachiiConfig def{};
    CHECK(def.overlay_mode == ui::OverlayMode::Full, "Default overlay_mode must be Full (3)");
    CHECK(def.quit_hotkey == 0u, "Default quit_hotkey must be 0 (Touchpad + L1)");
    CHECK(MariachiiConfig::QuitHotkeyButtonMask(0u) == (0x00100000u | 0x00000400u),
          "Mode 0 mask must be Touchpad | L1");
    CHECK(MariachiiConfig::QuitHotkeyButtonMask(1u) == (0x00100000u | 0x00000800u),
          "Mode 1 mask must be Touchpad | R1");
    CHECK(MariachiiConfig::QuitHotkeyButtonMask(5u) == 0u, "Disabled mask must be 0");

    char tmp_ini[96];
    std::snprintf(tmp_ini, sizeof(tmp_ini), "/tmp/mariachii_%ld_config.ini", static_cast<long>(getpid()));
    def.quit_hotkey = 3u;
    CHECK(def.Save(tmp_ini), "MariachiiConfig::Save failed");
    MariachiiConfig loaded{};
    CHECK(loaded.Load(tmp_ini), "MariachiiConfig::Load failed");
    CHECK(loaded.quit_hotkey == 3u, "quit_hotkey round-trip mismatch");
    ::unlink(tmp_ini);
    std::printf("  PASS (quit_hotkey defaults, masks, and INI persistence verified)\n");
}

void TestUnifiedMemoryAndGovernor() {
    std::printf("[TEST] Unified Memory Scoreboard, Sub-64K Slabs, Sparse Range Free, StallWatchdog & IndClamp SPIR-V...\n");

    // 1. FreeListAllocator::IsRangeCompletelyFree for 4 MiB demand-sparse chunk reclaim
    {
        constexpr uint64_t kChunk = 4ull * 1024 * 1024;
        gpu::FreeListAllocator alloc;
        alloc.Init(16ull * 1024 * 1024);
        CHECK(alloc.IsRangeCompletelyFree(0, kChunk), "Initial chunk 0 should be free");
        uint64_t off0 = 0, off1 = 0;
        CHECK(alloc.Alloc(65536u, 256u, &off0) && off0 == 0ull, "Alloc off0 failed");
        CHECK(!alloc.IsRangeCompletelyFree(0, kChunk), "Chunk 0 with live 64K slice must not report free");
        CHECK(alloc.IsRangeCompletelyFree(kChunk, kChunk), "Chunk 1 should still report completely free");
        CHECK(alloc.AllocTop(65536u, 256u, &off1), "AllocTop off1 failed");
        CHECK(!alloc.IsRangeCompletelyFree(3u * kChunk, kChunk), "Chunk 3 with top slice must not report free");
        alloc.Free(off0, 65536u);
        alloc.Free(off1, 65536u);
        CHECK(alloc.IsRangeCompletelyFree(0, 4u * kChunk), "Full coalesced 16 MiB should report free");
    }

    // 2. Sub-64 KiB TextureCache slab classes (4 KiB, 16 KiB, 32 KiB, 64 KiB .. 16 MiB)
    {
        using gpu::TextureCache;
        CHECK(TextureCache::SlabClassForReq(1024u, 4096u) == 0u, "1K/4K align must map to class 0 (4 KiB)");
        CHECK(TextureCache::SlabBlockBytes(0u) == 4096ull && TextureCache::SlabTotalBytes(0u) == 512ull * 1024,
              "Class 0 geometry mismatch");
        CHECK(TextureCache::SlabClassForReq(8192u, 4096u) == 1u, "8K must map to class 1 (16 KiB)");
        CHECK(TextureCache::SlabBlockBytes(1u) == 16384ull && TextureCache::SlabTotalBytes(1u) == 2ull * 1024 * 1024,
              "Class 1 geometry mismatch");
        CHECK(TextureCache::SlabClassForReq(24576u, 16384u) == 2u, "24K must map to class 2 (32 KiB)");
        CHECK(TextureCache::SlabClassForReq(65536u, 65536u) == 3u, "64K must map to class 3 (64 KiB)");
        CHECK(TextureCache::SlabClassForReq(16ull * 1024 * 1024, 65536u) == TextureCache::kSlabClasses - 1u, "16M must map to largest bin");
        for (uint32_t c = 0; c < TextureCache::kSlabClasses; ++c) {
            const auto block = TextureCache::SlabBlockBytes(c);
            const auto slab = TextureCache::SlabTotalBytes(c);
            CHECK(slab % block == 0 && slab / block <= 128u, "bin %u exceeds free mask", c);
            for (uint64_t align = 4096; align <= 2097152; align *= 2) {
                const auto bin = TextureCache::SlabClassForReq(block, align);
                CHECK(TextureCache::SlabBlockBytes(bin) >= block && TextureCache::SlabBlockBytes(bin) % align == 0,
                      "bin %u has misaligned subsequent offsets", bin);
            }
        }
        CHECK(TextureCache::SlabBlockBytes(TextureCache::SlabClassForReq(350u * 1024, 65536)) == 384u * 1024,
              "mip chain wasted a half-megabyte bin");
        CHECK(TextureCache::SlabClassForReq(17ull * 1024 * 1024, 65536u) == TextureCache::kSlabClasses,
              ">16M must bypass slabs");
        for (uint64_t align = 1024; align <= (2u << 20); align *= 2u) {
            for (uint64_t bytes = 1; bytes <= (16u << 20); bytes += 4093) {
                const auto cls = TextureCache::SlabClassForReq(bytes, align);
                const auto bin = TextureCache::SlabBlockBytes(cls);
                const auto stride = TextureCache::ImageStride(cls, 1, bytes, align);
                CHECK(stride >= bytes && stride <= bin && stride % align == 0,
                      "single-image range too small, larger than class or misaligned");
                CHECK(TextureCache::ImageStride(cls, 2, bytes, align) == bin, "multi-image stride changed");
            }
        }
        const auto mip = TextureCache::SlabClassForReq(5594624u, 65536u);
        CHECK(TextureCache::ImageStride(mip, 1, 5594624u, 65536u) == 86ull * 65536u,
              "single image rounded to class boundary");
        // Tier-1 EffectiveSlabBytes: high DM headroom matches SlabTotalBytes; < 10 GiB uses 1x slabs for
        // >= 1.5 MiB classes (0 partial-slab tail waste) and <= 2 MiB slabs for <= 1 MiB classes.
        for (uint32_t c = 0; c < TextureCache::kSlabClasses; ++c) {
            const auto block = TextureCache::SlabBlockBytes(c);
            CHECK(TextureCache::EffectiveSlabBytes(c, 12ull << 30) == TextureCache::SlabTotalBytes(c),
                  "EffectiveSlabBytes must match SlabTotalBytes at high DM free (bin %u)", c);
            const auto tight = TextureCache::EffectiveSlabBytes(c, 4ull << 30);
            CHECK(tight % block == 0 && tight >= block && tight / block <= 128u,
                  "EffectiveSlabBytes tight geometry invalid (bin %u)", c);
            if (block >= 1536ull * 1024u) {
                CHECK(tight == block, "bin %u (>=1.5M) must use 1x exact-fit slab under pressure", c);
            } else {
                CHECK(tight <= 2ull * 1024 * 1024, "bin %u (<=1M) must cap slab at <= 2 MiB under pressure", c);
            }
        }
    }

    // 3. MemoryAccount scoreboard, untracked DM residual, and frame-held DmBudgetFigures + placed delta
    {
        using namespace platform;
        for (uint32_t i = 0; i < static_cast<uint32_t>(MemPool::Count); ++i) {
            MemoryAccount::SetPoolBytes(static_cast<MemPool>(i), 0ull);
        }
        StallWatchdog::TickCoarseClock(1000ull);
        const uint64_t kTotalDm = 8000ull * 1024 * 1024;
        const uint64_t kFreeDm = 2000ull * 1024 * 1024; // used = 6000 MiB
        MemoryAccount::SetBudgetOverrideMiB(0ull);
        MemoryAccount::SetPoolBytes(MemPool::GuestWarm, 3500ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::TexSlabsUsed, 900ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::TexSlabsFree, 100ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::RtArenasUsed, 256ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::FlexPack, 400ull * 1024 * 1024); // non-DM pool!
        MemoryAccount::OnDmStatsRefreshed(kTotalDm, kFreeDm, 512ull * 1024 * 1024);

        const MemoryScoreboardSnapshot snap = MemoryAccount::Snapshot(10ull);
        CHECK(snap.budget.valid, "DmBudgetFigures must be valid after OnDmStatsRefreshed");
        CHECK(snap.tracked_dm_bytes == (3500ull + 900ull + 100ull + 256ull) * 1024 * 1024,
              "tracked_dm_bytes must exclude non-DM FlexPack");
        CHECK(snap.untracked_dm_bytes == (6000ull - 4756ull) * 1024 * 1024,
              "untracked_dm_bytes residual mismatch");

        // Establish frame-10 hold window, then verify suballocating inside an existing slab
        // (TexSlabsFree -> TexSlabsUsed) adds ZERO fake Direct Memory usage!
        const DmBudgetFigures base_held = MemoryAccount::QueryDmBudget(10ull);
        const uint64_t u0 = base_held.usage_bytes;
        MemoryAccount::SetPoolBytes(MemPool::TexSlabsUsed, 964ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::TexSlabsFree, 36ull * 1024 * 1024);
        CHECK(MemoryAccount::QueryDmBudget(10ull).usage_bytes == u0,
              "Internal slab suballocation must not inflate held DM usage");

        // Adding 128 MiB of new placed DM within the same held frame window must advance usage_bytes immediately.
        MemoryAccount::AddPoolBytes(MemPool::TexDedicated, 128ull * 1024 * 1024);
        const DmBudgetFigures held = MemoryAccount::QueryDmBudget(10ull);
        CHECK(held.usage_bytes == u0 + 128ull * 1024 * 1024,
              "QueryDmBudget failed to fold intra-window placed DM delta");
        for (uint32_t i = 0; i < static_cast<uint32_t>(MemPool::Count); ++i) {
            MemoryAccount::SetPoolBytes(static_cast<MemPool>(i), 0ull);
        }
    }

    // 4. StallWatchdog thread-local slot + nested ScopedStallNote / ScopedSignalSafeStallNote
    {
        using namespace platform;
        StallWatchdog::SetCurrentThreadName("host-unit-test");
        StallWatchdog::TickCoarseClock(2500ull);
        const uint32_t base_active = StallWatchdog::ActiveWaitCount();
        {
            ScopedStallNote outer(StallWaitKind::VkFenceWait, 0x42ull);
            CHECK(StallWatchdog::ActiveWaitCount() == base_active + 1u, "Outer stall note not active");
            {
                ScopedSignalSafeStallNote inner(StallWaitKind::DmFallbackWait, 0x99ull);
                StallSlot* sl = StallWatchdog::TryGetInitializedThreadSlot();
                CHECK(sl != nullptr && sl->kind.load() == static_cast<uint32_t>(StallWaitKind::DmFallbackWait) &&
                          sl->depth.load() == 2u,
                      "Nested signal-safe stall note mismatch");
            }
            StallSlot* sl = StallWatchdog::TryGetInitializedThreadSlot();
            CHECK(sl != nullptr && sl->kind.load() == static_cast<uint32_t>(StallWaitKind::VkFenceWait) &&
                      sl->arg.load() == 0x42ull && sl->depth.load() == 1u,
                  "Outer stall note failed to restore after inner exit");
        }
        CHECK(StallWatchdog::ActiveWaitCount() == base_active, "Stall note leaked after scope exit");
    }

    // 5. Validate GPU indirect draw/dispatch governor SPIR-V 1.5 shader via SPIRV-Tools (Vulkan 1.3)
    {
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
        std::string spv_err;
        tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& pos, const char* msg) {
            spv_err += "line " + std::to_string(pos.index) + ": " + (msg ? msg : "") + "\n";
        });
        const bool ok = tools.Validate(gpu::kIndClampSpv, sizeof(gpu::kIndClampSpv) / sizeof(uint32_t));
        CHECK(ok, "kIndClampSpv failed Vulkan 1.3 SPIR-V validation: %s", spv_err.c_str());
    }
    std::printf("  PASS (Unified memory ledger, slabs, sparse reclaim, stall watchdog & governor SPIR-V verified)\n");
}

static void TestShaderPrewarm() {
    using Cache = shader::SpirvPrewarm;
    char directory[] = "/tmp/mariachii-prewarm-XXXXXX";
    if (!mkdtemp(directory)) { CHECK(false, "temporary directory for prewarm"); return; }
    const auto file = std::string(directory) + "/order.idx";
    constexpr Cache::Location a{24, 16, 101}, b{64, 16, 102}, c{128, 16, 103};
    auto plan = std::make_unique<Cache>();
    for (auto loc : {a, b, c, b, a}) plan->Remember(loc);
    CHECK(plan->Observed() == 3 && plan->Save(file.c_str()), "deduplicated shader offsets");
    auto load = [&] {
        auto p = std::make_unique<Cache>();
        CHECK(p->Load(file.c_str()), "load shader access order");
        for (auto loc : {a, b, c}) p->Validate(loc, 132);
        return p;
    };
    auto loaded = load();
    size_t reads = 0;
    auto read = [&](Cache::Location loc, std::vector<uint8_t>& out, size_t limit) {
        ++reads;
        if (loc.payload_bytes > limit) return false;
        out.resize(loc.payload_bytes, static_cast<uint8_t>(loc.checksum));
        return true;
    };
    loaded->Fill(read);
    CHECK(reads == 2 && loaded->Prepared() == 2, "never read past committed end");
    std::vector<uint8_t> bytes;
    CHECK(!loaded->Take(c, bytes) && !loaded->Take({24, 16, 777}, bytes) &&
          !loaded->Take({24, 15, 101}, bytes), "match complete record identity");
    CHECK(loaded->Take(a, bytes) && bytes.size() == 16 && bytes[0] == 101 &&
          !loaded->Take(a, bytes), "payload consumed exactly once");
    loaded = load();
    loaded->Fill(read, 16);
    CHECK(loaded->Prepared() == 1 && !loaded->Take(b, bytes), "respect bounded cache budget");
    loaded = load();
    size_t waits = 0;
    loaded->Follow(read, [&] {
        ++waits;
        return waits == 1 && loaded->Take(a, bytes) && bytes.size() == 16 && bytes[0] == 101;
    }, 16);
    CHECK(waits == 1 && loaded->Prepared() == 2 && loaded->Take(b, bytes) &&
          bytes.size() == 16 && bytes[0] == 102, "reuse only released prefetch bytes");
    loaded = load();
    std::atomic<unsigned> stage{0};
    std::thread worker([&] {
        loaded->Fill([&](Cache::Location loc, std::vector<uint8_t>& out, size_t limit) {
            stage.store(1);
            while (stage.load() == 1) std::this_thread::yield();
            return read(loc, out, limit);
        });
    });
    while (!stage.load()) std::this_thread::yield();
    CHECK(!loaded->Take(a, bytes), "foreground never waits for in-flight prefetch");
    loaded->Stop();
    stage.store(2);
    worker.join();
    CHECK(!loaded->Take(a, bytes) && !loaded->Prepared(), "no late publication after foreground miss");
    CHECK(!truncate(file.c_str(), 19) && !std::make_unique<Cache>()->Load(file.c_str()),
          "truncated offset list ignored");
    unlink(file.c_str());
    rmdir(directory);
}

static void TestPendingRecords() {
    shader::PendingRecords<7, 4> log;
    uint8_t input[28]{}, output[28]{};
    for (unsigned i = 0; i < 28; ++i) input[i] = static_cast<uint8_t>(i + 1);
    CHECK(log.Append(input, 3, input + 3, 3), "first shader");
    CHECK(log.Append(input + 6, 3, input + 9, 19), "split header and payload");
    CHECK(!log.Append(input, 1, input, 1) && log.size() == 28, "staging capacity");
    CHECK(!log.Read(27, output, 2) && !log.Read(SIZE_MAX, output, 2), "read bounds");
    CHECK(log.Read(9, output, 19) && !std::memcmp(input + 9, output, 19), "cross-chunk read");
    CHECK(!log.WriteTo([](const uint8_t*, size_t, size_t off) { return off < 7; }), "short write");
    CHECK(log.WriteTo([&](const uint8_t* src, size_t n, size_t off) {
        std::memcpy(output + off, src, n);
        return true;
    }) && !std::memcmp(input, output, 28), "retry ordered output");
    log.Clear();
    CHECK(log.empty() && log.Append(input, 4, input + 4, 1), "session reset");
}

static void TestMeshBudget() {
    struct Item { uint32_t groups; bool is_indirect, is_task; size_t per_g; };
    const std::vector<Item> plan{{800, true, false, 4096}, {300, true, false, 8192},
                                 {80, false, false, 4096}, {256, true, true, 128}};
    constexpr size_t fixed = 400000, estimated = 800 * 4096 + 300 * 8192 + 256 * 128;
    for (size_t spare : {0u, 4095u, 256000u, 1000000u, 16000000u}) {
        auto v = plan;
        gpu::ExpandMeshLists(v, fixed, estimated, fixed + estimated + spare);
        CHECK(v[2].groups == 80 && v[3].groups == 256, "changed fixed or task allocation");
        CHECK(v[0].groups >= 800 && v[1].groups >= 300, "reduced an existing mesh reservation");
        CHECK((v[0].groups - 800) * 4096u + (v[1].groups - 300) * 8192u <= spare, "mesh budget exceeded");
        if (spare == 16000000u)
            CHECK(v[0].groups == 1024 && v[1].groups == 1024, "available capacity left unusable");
    }
}

static void TestStorageSpan() {
    struct View {
        uint64_t guest_va;
        uint32_t size;
        bool gpu_written = true;
        uint64_t host_va[1]{1};
    };
    constexpr uint64_t base = 0x8000000000ull;
    struct Move { uint64_t old_hva; uint32_t old_sz; uint64_t new_hva; uint32_t new_sz; };
    std::vector<Move> moves{
        {base + 4092, 12, base + 8192, 16},
        {base + 8192, 16, base + 8192, 32},
        {base + 8200, 24, base + 16384, 24}
    };
    for (unsigned pass = 0; pass != 2; ++pass) {
        const gpu::StorageRelocations apply(moves);
        for (uint64_t off = 0; off <= 0x400000; off += (off < 0x8000 ? 1 : 253)) {
            uint64_t expected = base + off, actual = expected;
            uint32_t sz = 4, got = sz;
            for (const auto& m : moves) {
                if (expected < m.old_hva || expected >= m.old_hva + m.old_sz) continue;
                const uint64_t delta = expected - m.old_hva;
                expected = m.new_hva + delta;
                if (delta < m.new_sz) sz = std::max(sz, m.new_sz - static_cast<uint32_t>(delta));
            }
            apply(actual, got);
            CHECK(actual == expected && sz == got, "ordered storage relocation across page boundaries");
        }
        moves.push_back({base, 0x300000, base + 0x800000, 0x1000});
    }
    const std::vector<uint32_t> indices{99, 0, 1, 2, 3, 4, 5};
    std::vector<View> views{{base + 0x12000, 0x6000}, {base + 0xc000, 0x6000},
                            {base + 0x6000, 0x8000}, {base, 0x6000},
                            {base + 0x4000, 0x90000, false}, {base + 0x5000, 0x90000, true, {0}}};
    gpu::StorageSpan span{base, 0x10000};
    CHECK(span.Expand(indices, views) && span.bytes == 0x12000, "transitive storage span stops at adjacent view");
    views[1].size += 4;
    CHECK(span.Expand(indices, views) && span.bytes == 0x18000, "include whole intersecting tail");
    views[0].size = 0x80000;
    span.bytes = 0x10000;
    CHECK(!span.Expand(indices, views) && span.bytes == 0x10000, "untracked tail leaves plan unchanged");
    views[0] = {base - 4, 8};
    CHECK(!span.Expand(indices, views), "do not slide base past an owner");

    {
        struct Range {
            uint64_t gva, end, hva;
            uint32_t entry_idx;
            uint64_t prefix_max_end;
            bool operator==(const Range&) const = default;
        };
        using Index = std::vector<Range>;
        const Index initial{{10, 120, 1, 0, 120}, {16, 24, 2, 1, 120}, {24, 48, 3, 2, 120},
                            {64, 80, 4, 3, 120}, {112, 116, 5, 4, 120}, {300, 400, 6, 5, 400}};
        auto retired = [](uint32_t id) { return id == 2 || id == 3; };
        auto current = initial;
        const Range growth{16, 112, 50, 1, 0};
        CHECK(gpu::StorageSpan::ReplaceOwners(current, growth, 2, true, retired),
              "replace exact retired interval and retain adjacent owner");
        const Index after{{10, 120, 1, 0, 120}, {16, 112, 50, 1, 120},
                          {112, 116, 5, 4, 120}, {300, 400, 6, 5, 400}};
        CHECK(current == after, "outer writer preserves larger prefix maximum");
        current = initial;
        const Range fresh{20, 100, 60, 6, 0};
        CHECK(gpu::StorageSpan::ReplaceOwners(current, fresh, 2, false, retired) &&
              current.size() == 5 && current[2].entry_idx == 6 && current[3].entry_idx == 4,
              "new storage owner replaces a run of writers");
        current = initial;
        CHECK(!gpu::StorageSpan::ReplaceOwners(current, growth, 1, true, retired) && current == initial,
              "an intervening owner forces a full rebuild");
        CHECK(!gpu::StorageSpan::ReplaceOwners(current, growth, 2, true, [](auto i) { return i == 2; }) &&
              current == initial, "slot reuse cannot retire a live writer");
        CHECK(!gpu::StorageSpan::ReplaceOwners(current, Range{16, 70, 50, 1, 0}, 2, true, retired) &&
              current == initial, "reject a partially absorbed range without changing the index");
        CHECK(gpu::StorageSpan::ReplaceOwners(current, Range{9, 450, 80, 7, 0}, 6, false,
              [](auto) { return true; }) && current.size() == 1 && current.front().prefix_max_end == 450,
              "replace all previous writer ranges");
    }

    struct Owner { uint64_t gva, end, prefix_max_end; uint32_t entry_idx; };
    std::vector<Owner> owners;
    auto isolated = [&](uint64_t start, uint32_t size, uint32_t id, uint32_t old_size) {
        return gpu::StorageSpan{start, size}.IsolatedGrowthIndex(owners, id, old_size);
    };
    CHECK(isolated(base, 64, 1, 32) == owners.size(), "empty index");
    owners = {{base - 80, base, base, 3}, {base - 24, base - 16, base, 4},
              {base, base + 32, base + 32, 1}, {base + 64, base + 80, base + 80, 2}};
    CHECK(isolated(base, 64, 1, 32) == 2, "adjacent owners permit growth");
    CHECK(isolated(base, 65, 1, 32) == owners.size(), "tail overlaps following owner");
    CHECK(isolated(base, 64, 1, 16) == owners.size(), "stale owner size");
    CHECK(isolated(base, 64, 2, 32) == owners.size(), "wrong owner");
    CHECK(isolated(base + 64, 4096, 2, 16) == 3, "last owner");
    owners[1].prefix_max_end = owners[0].end = owners[0].prefix_max_end = base + 1;
    CHECK(isolated(base, 64, 1, 32) == owners.size(), "earlier owner extends past predecessor");
    // Compare with a full scan, including duplicate starts, gaps and nested ranges.
    uint32_t seed = 7;
    auto random_word = [&]() { return seed = seed * 1664525u + 1013904223u; };
    for (unsigned trial = 0; trial < 1000; ++trial) {
        owners.clear();
        uint64_t start = base, prefix = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            start += random_word() >> 25;
            const uint64_t end = start + 1 + (random_word() >> 26);
            prefix = std::max(prefix, end);
            owners.push_back({start, end, prefix, i});
        }
        for (const auto& r : owners) {
            const uint32_t size = static_cast<uint32_t>(r.end - r.gva);
            const uint32_t next = size + 1 + (random_word() >> 26);
            size_t expected = r.entry_idx;
            for (const auto& other : owners) {
                if (other.entry_idx != r.entry_idx && other.gva < r.gva + next && other.end > r.gva)
                    expected = owners.size();
            }
            CHECK(isolated(r.gva, next, r.entry_idx, size) == expected, "isolated owner scan mismatch");
        }
    }
}

static void TestBatch07Invariants() {
    std::printf("[TEST] TIC swizzle, vertex key, 2-bit GPU readback dirty pages, sparse history...\n");
    using namespace mariachii::gpu;

    // 1. Live surface TIC swizzle normalization, default detection & VkComponentMapping
    const uint32_t rgba_id = (2u << 0) | (3u << 3) | (4u << 6) | (5u << 9);
    const uint32_t bgra_id = (4u << 0) | (3u << 3) | (2u << 6) | (5u << 9);
    const uint32_t rrr1_int = (2u << 0) | (2u << 3) | (2u << 6) | (6u << 9);
    const uint32_t rrr1_flt = (2u << 0) | (2u << 3) | (2u << 6) | (7u << 9);
    CHECK(tegra::NormalizeTicSwizzleForFormat(rgba_id, VK_FORMAT_R8G8B8A8_UNORM, false) == rgba_id,
          "RGBA identity swizzle changed");
    CHECK(tegra::IsDefaultTicSwizzle(rgba_id, VK_FORMAT_R8G8B8A8_UNORM, false),
          "RGBA identity should be default");
    // BGRA swaps R<->B so TIC (B,G,R,A) normalizes back to identity (R,G,B,A)
    const uint32_t bgra_norm = tegra::NormalizeTicSwizzleForFormat(bgra_id, VK_FORMAT_B8G8R8A8_UNORM, false);
    CHECK(bgra_norm == rgba_id && tegra::IsDefaultTicSwizzle(bgra_norm, VK_FORMAT_B8G8R8A8_UNORM, false),
          "BGRA swap normalization failed");
    // Non-default R-broadcast swizzle (e.g. R8 font mask sampled as (1,1,1,R) or (R,R,R,1))
    const uint32_t n_int = tegra::NormalizeTicSwizzleForFormat(rrr1_int, VK_FORMAT_R8_UNORM, false);
    const uint32_t n_flt = tegra::NormalizeTicSwizzleForFormat(rrr1_flt, VK_FORMAT_R8_UNORM, false);
    CHECK(n_int == n_flt && !tegra::IsDefaultTicSwizzle(n_int, VK_FORMAT_R8_UNORM, false),
          "OneInt/OneFloat canonicalization or RRR1 non-default detection failed");
    const VkComponentMapping cm = tegra::MapTicSwizzle(n_int);
    CHECK(cm.r == VK_COMPONENT_SWIZZLE_R && cm.g == VK_COMPONENT_SWIZZLE_R &&
              cm.b == VK_COMPONENT_SWIZZLE_R && cm.a == VK_COMPONENT_SWIZZLE_ONE,
          "MapTicSwizzle(RRR1) mismatch");
    // S8Z24 depth (0x28): G maps to Vulkan depth R
    const uint32_t g001 = (3u << 0) | (0u << 3) | (0u << 6) | (7u << 9);
    const uint32_t s8z24_norm = tegra::NormalizeTicSwizzleForFormat(g001, VK_FORMAT_D32_SFLOAT_S8_UINT, true, 0x28u, false);
    CHECK(tegra::IsDefaultTicSwizzle(s8z24_norm, VK_FORMAT_D32_SFLOAT_S8_UINT, true),
          "S8Z24 G->R depth normalization failed");
    // B10G11R11 with alpha=OneFloat is default
    const uint32_t rgb1 = (2u << 0) | (3u << 3) | (4u << 6) | (7u << 9);
    CHECK(tegra::IsDefaultTicSwizzle(rgb1, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false),
          "B10G11R11 RGB1 should be default");

    // 2. PackVtxAttribTypeKey bit-shift equivalence across all 8 Maxwell types & disabled/const bits (0..31)
    static constexpr uint8_t kExpectedVtxCls[8] = {0u, 0u, 0u, 1u, 2u, 3u, 4u, 0u};
    uint32_t regs[32]{};
    uint64_t expected_key = 0ull;
    for (uint32_t a = 0; a < 16u; ++a) {
        const uint32_t t = a & 7u;
        const bool is_const = (a == 11u);
        const bool is_zero = (a == 12u);
        regs[a] = is_zero ? 0u : ((t << 27) | (is_const ? 0x40u : 0u) | 0x100u);
        if (!is_zero && !is_const) {
            expected_key |= (static_cast<uint64_t>(kExpectedVtxCls[t]) << (a * 3u));
        }
    }
    CHECK(tegra::PackVtxAttribTypeKey(regs) == expected_key, "PackVtxAttribTypeKey mismatch");
    // Attribute 16 (UInt, non-constant) must perturb the 32-attribute key and compute ZeroStrideStreamBytes cleanly.
    regs[16] = (4u << 27) | (0x12u << 21) | (32u << 7) | 1u;
    CHECK(tegra::PackVtxAttribTypeKey(regs) != expected_key, "PackVtxAttribTypeKey must include attribs 16..31");
    CHECK(tegra::ZeroStrideStreamBytes(regs, 1u) == 48u, "ZeroStrideStreamBytes must cover offset+16 rounded up");
    CHECK(tegra::ZeroStrideStreamBytes(regs, 7u) == 16u, "ZeroStrideStreamBytes unused stream min 16B");

    // 3. 2-bit GPU-readback dirty page isolation (bit 2 vs CPU bit 0)
    std::vector<uint8_t> dpages(cpu::kDirtyPageEntries, 0u);
    const uint64_t va_rb = 0x12340000ull;
    const uint64_t va_cpu = 0x12350000ull;
    cpu::MarkGuestGpuReadbackPages(dpages.data(), va_rb, 32768u);
    const uint64_t p_rb0 = (va_rb >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
    const uint64_t p_rb1 = ((va_rb + 16384u) >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
    CHECK(dpages[p_rb0] == cpu::kDirtyPageGpuReadbackBit &&
              dpages[p_rb1] == cpu::kDirtyPageGpuReadbackBit,
          "GPU readback must set only bit 2");
    CHECK((dpages[p_rb0] & 3u) == 0u, "GPU readback must not set CPU dirty bits");
    // Prior CPU write must be preserved when GPU readback ORs bit 2 on the same page
    cpu::MarkGuestDirtyPages(dpages.data(), va_cpu, 16384u);
    cpu::MarkGuestGpuReadbackPages(dpages.data(), va_cpu, 16384u);
    const uint64_t p_cpu = (va_cpu >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
    CHECK(dpages[p_cpu] == (cpu::kDirtyPageCpuBit | cpu::kDirtyPageGpuReadbackBit),
          "GPU readback clobbered prior CPU dirty bit");

    // 4. True-extent sparse ImageHistory min_res_mip encoding & chunk filtering
    ImageHistory ih{};
    ih.kind = ImageHistory::Texture;
    ih.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ih.format = VK_FORMAT_BC3_UNORM_BLOCK;
    ih.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    ih.width = 8192u;
    ih.height = 8192u;
    ih.depth = 1u;
    ih.layers = 68u;
    ih.mips = 12u;
    ih.tex_type = 0u;
    ih.flags = (3u << 8); // min_res_mip = 3
    ih.mip_written_mask = 0xFF8u;
    CHECK(TextureHistoryMinMip(ih) == 3u, "TextureHistoryMinMip decode mismatch");
    CHECK(ValidateTextureHistoryShape(ih), "Valid sparse TextureHistory rejected");
    ih.mip = 2u;
    CHECK(!HasTextureHistoryChunk(ih, nullptr), "Unbacked mip < min_res_mip must be skipped");
    ih.mip = 3u;
    CHECK(HasTextureHistoryChunk(ih, nullptr), "Backed mip >= min_res_mip must be included");
    ih.flags = (12u << 8); // invalid: min_res_mip >= mips
    CHECK(!ValidateTextureHistoryShape(ih), "Invalid min_res_mip >= mips accepted");

    // 5. PackStencilOp fast-path equivalence across all GL & D3D opcodes
    CHECK(tegra::PackStencilOp(0x1E00u) == 0u && tegra::PackStencilOp(1u) == 0u, "StencilOp KEEP");
    CHECK(tegra::PackStencilOp(0u) == 1u && tegra::PackStencilOp(2u) == 1u, "StencilOp ZERO");
    CHECK(tegra::PackStencilOp(0x1E01u) == 2u && tegra::PackStencilOp(3u) == 2u, "StencilOp REPLACE");
    CHECK(tegra::PackStencilOp(0x1E02u) == 3u && tegra::PackStencilOp(4u) == 3u, "StencilOp INC_CLAMP");
    CHECK(tegra::PackStencilOp(0x1E03u) == 4u && tegra::PackStencilOp(5u) == 4u, "StencilOp DEC_CLAMP");
    CHECK(tegra::PackStencilOp(0x150Au) == 5u && tegra::PackStencilOp(6u) == 5u, "StencilOp INVERT");
    CHECK(tegra::PackStencilOp(0x8507u) == 6u && tegra::PackStencilOp(7u) == 6u, "StencilOp INC_WRAP");
    CHECK(tegra::PackStencilOp(0x8508u) == 7u && tegra::PackStencilOp(8u) == 7u, "StencilOp DEC_WRAP");
    std::printf("  PASS\n");
}

static void TestPackRtBlendAndTexelBufferTic() {
    std::printf("[TEST] PackRtBlend separate_alpha & DecodeTexelBufferTic...\n");
    using namespace mariachii::gpu;

    // 1. Separate alpha factors must be honored even when separate_alpha=0 (NVN IBLEND(r) +4 updates)
    // Color: ZERO * SRC + ONE * DST; Alpha: ZERO * SRC + ZERO * DST
    const uint32_t packed = tegra::PackRtBlend(true, 0u, 1u, 1u, 2u, 1u, 1u, 1u);
    VkPipelineColorBlendAttachmentState st{};
    tegra::UnpackRtBlend(packed, st);
    CHECK(st.blendEnable == VK_TRUE, "blend enabled");
    CHECK(st.srcColorBlendFactor == VK_BLEND_FACTOR_ZERO, "color src ZERO");
    CHECK(st.dstColorBlendFactor == VK_BLEND_FACTOR_ONE, "color dst ONE");
    CHECK(st.srcAlphaBlendFactor == VK_BLEND_FACTOR_ZERO, "alpha src ZERO");
    CHECK(st.dstAlphaBlendFactor == VK_BLEND_FACTOR_ZERO, "alpha dst ZERO (not copied from color dst ONE)");

    // 2. Legacy zeroed alpha args with separate_alpha=0 fall back to color factors
    const uint32_t legacy = tegra::PackRtBlend(true, 0u, 1u, 5u, 6u, 0u, 0u, 0u);
    tegra::UnpackRtBlend(legacy, st);
    CHECK(st.srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA, "legacy color src SRC_ALPHA");
    CHECK(st.dstColorBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, "legacy color dst 1-SRC_ALPHA");
    CHECK(st.srcAlphaBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA, "legacy alpha src follows color");
    CHECK(st.dstAlphaBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, "legacy alpha dst follows color");

    // 3. OneDBuffer TIC (hdr_ver == 0) 32-bit element width = ((tic[3] & 0xFFFF) << 16) | (tic[4] & 0xFFFF) + 1
    // R32_UINT (fmt=0x0f, comp_type=4), 1,016,320 elements (high16=15, low16=33279 -> 15*65536 + 33279 + 1 = 1016320)
    // and non-16B-aligned address (0x1330665284)
    uint32_t tic[8]{};
    tic[0] = 0x0Fu | (4u << 7);
    tic[1] = 0x30665284u;
    tic[2] = 0x00000013u; // hdr_ver = 0 (OneDBuffer), addr_hi = 0x13
    tic[3] = 15u;
    tic[4] = 33279u;
    const TexelBufferInfo tb = DecodeTexelBufferTic(tic, 0u, false);
    CHECK(tb.gva == 0x1330665284ull, "OneDBuffer exact 4B alignment preserved");
    CHECK(tb.elems == 1016320u, "OneDBuffer 32-bit width decoded");
    CHECK(tb.vk_fmt == VK_FORMAT_R32_SFLOAT, "OneDBuffer sampled R32_UINT remapped to R32_SFLOAT for F32 OpTypeImage");
    CHECK(tb.bpp == 4u, "OneDBuffer R32_SFLOAT bpp=4");
    CHECK(tb.byte_size == 4065280u, "OneDBuffer byte_size=elems*4");
    const TexelBufferInfo tb_st = DecodeTexelBufferTic(tic, 0u, true);
    CHECK(tb_st.vk_fmt == VK_FORMAT_R32_UINT && tb_st.bpp == 4u, "OneDBuffer storage R32_UINT preserved");
    CHECK(ClampTexelBufferRange(8388608u, tb.byte_size, tb.bpp) == 4065280u, "Clamp to exact byte_size");
    CHECK(ClampTexelBufferRange(1027u, tb.byte_size, tb.bpp) == 1024u, "Clamp rounds down to bpp");

    // 4. RGBA32_FLOAT OneDBuffer (fmt=0x01, comp_type=7) -> 16 bpp
    uint32_t tic_f[8]{};
    tic_f[0] = 0x01u | (7u << 7);
    tic_f[1] = 0x2f2928e0u;
    tic_f[2] = 0x00000013u;
    tic_f[3] = 0u;
    tic_f[4] = 1023u; // 1024 elems
    const TexelBufferInfo tbf = DecodeTexelBufferTic(tic_f, 0u, false);
    CHECK(tbf.elems == 1024u && tbf.vk_fmt == VK_FORMAT_R32G32B32A32_SFLOAT && tbf.bpp == 16u &&
              tbf.byte_size == 16384u,
          "OneDBuffer RGBA32F decoded");

    // 5. Sampled integer binding preserves native integer VkFormat (R32_UINT, R32G32B32A32_UINT, R16G16B16A16_UINT).
    const TexelBufferInfo tb_int = DecodeTexelBufferTic(tic, 0u, false, true);
    CHECK(tb_int.vk_fmt == VK_FORMAT_R32_UINT && tb_int.bpp == 4u &&
              tb_int.elems == 1016320u && tb_int.byte_size == 4065280u,
          "OneDBuffer sampled integer R32_UINT preserved");

    uint32_t tic_u4[8]{};
    tic_u4[0] = 0x01u | (4u << 7); // R32G32B32A32_UINT
    tic_u4[1] = 0x2f2928e0u;
    tic_u4[2] = 0x00000013u;
    tic_u4[3] = 0u;
    tic_u4[4] = 511u; // 512 elems
    const TexelBufferInfo tbu4_f = DecodeTexelBufferTic(tic_u4, 0u, false, false);
    const TexelBufferInfo tbu4_i = DecodeTexelBufferTic(tic_u4, 0u, false, true);
    CHECK(tbu4_f.vk_fmt == VK_FORMAT_R32G32B32A32_SFLOAT && tbu4_f.bpp == 16u && tbu4_f.byte_size == 8192u,
          "OneDBuffer sampled non-integer RGBA32_UINT remapped to RGBA32_SFLOAT");
    CHECK(tbu4_i.vk_fmt == VK_FORMAT_R32G32B32A32_UINT && tbu4_i.bpp == 16u && tbu4_i.byte_size == 8192u,
          "OneDBuffer sampled integer RGBA32_UINT preserved");

    // 6. R16G16B16A16_UINT vs normalized R16G16B16A16_UNORM (8 bpp, exact elems & byte_size).
    uint32_t tic_r16u[8]{};
    tic_r16u[0] = 0x03u | (4u << 7); // R16G16B16A16_UINT
    tic_r16u[1] = 0x40001008u;
    tic_r16u[2] = 0x00000012u; // hdr_ver = 0
    tic_r16u[3] = 1u;          // high16 = 1 -> 65536 + 100 = 65636 elems
    tic_r16u[4] = 99u;
    const TexelBufferInfo tb_r16u_i = DecodeTexelBufferTic(tic_r16u, 0u, false, true);
    const TexelBufferInfo tb_r16u_f = DecodeTexelBufferTic(tic_r16u, 0u, false, false);
    CHECK(tb_r16u_i.vk_fmt == VK_FORMAT_R16G16B16A16_UINT && tb_r16u_i.bpp == 8u &&
              tb_r16u_i.elems == 65636u && tb_r16u_i.byte_size == 65636u * 8u,
          "OneDBuffer R16G16B16A16_UINT integer binding decoded");
    CHECK(tb_r16u_f.vk_fmt == VK_FORMAT_R16G16B16A16_UINT && tb_r16u_f.bpp == 8u &&
              tb_r16u_f.byte_size == 65636u * 8u,
          "OneDBuffer R16G16B16A16_UINT preserved (non-32b int format)");

    uint32_t tic_r16n[8]{};
    tic_r16n[0] = 0x03u | (2u << 7); // R16G16B16A16_UNORM (normalized)
    tic_r16n[1] = 0x40001008u;
    tic_r16n[2] = (2u << 21) | 0x00000012u; // hdr_ver != 0: ignores tic[3]
    tic_r16n[3] = 0x55AAu;
    tic_r16n[4] = 255u; // 256 elems
    const TexelBufferInfo tb_r16n = DecodeTexelBufferTic(tic_r16n, 0u, false, false);
    CHECK(tb_r16n.vk_fmt == VK_FORMAT_R16G16B16A16_UNORM && tb_r16n.bpp == 8u &&
              tb_r16n.elems == 256u && tb_r16n.byte_size == 2048u,
          "Non-OneDBuffer R16G16B16A16_UNORM uses 16-bit width");
    std::printf("  PASS\n");
}

void TestTextureBufferTrackCachedAndIsInteger() {
    std::printf("[TEST] TextureBufferDescriptor::is_integer & TrackCached(BitwiseOr32) via native SM86...\n");
    struct Instruction { uint32_t words[4]; };
    auto make_ldc32 = [](uint32_t dst, uint32_t offset) -> Instruction {
        return Instruction{{
            0x7b82u | ((dst & 0xFFu) << 16) | (255u << 24),
            ((offset & 0xFFFFu) << 6),
            (4u << 9),
            0u,
        }};
    };
    // LOP3.LUT (0x212) Form=1, lut=0xFC (a | b, also handled by native TIC|TSC pairing)
    auto make_or = [](uint32_t dst, uint32_t ra, uint32_t rb) -> Instruction {
        return Instruction{{
            0x7212u | ((dst & 0xFFu) << 16) | ((ra & 0xFFu) << 24),
            rb & 0xFFu,
            0xFFu | (0xFCu << 8) | (7u << 17) | (7u << 23),
            0u,
        }};
    };
    // TLD.LZ.1D (0x367 Form=1): shape=0, lod=1(bits 87..89 -> bits 23..25 of w2),
    // mask=1(bits 72..75 -> bit 8 of w2), spar=7(bits 81..83 -> bits 17..19 of w2), A=coord(RZ=255), B=handle_reg
    auto make_tld_buf = [](uint32_t dst, uint32_t handle_reg) -> Instruction {
        return Instruction{{
            0x7367u | ((dst & 0xFFu) << 16) | (255u << 24),
            handle_reg & 0xFFu,
            (1u << 8) | (7u << 17) | (1u << 23),
            0u,
        }};
    };
    constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};

    std::vector<uint8_t> tic_pool(64u * 32u, 0u);
    auto set_tic = [&](uint32_t idx, uint32_t comp_type, uint32_t tex_type) {
        uint32_t w0 = comp_type << 7;
        uint32_t w4 = tex_type << 23;
        std::memcpy(tic_pool.data() + idx * 32u + 0u, &w0, 4);
        std::memcpy(tic_pool.data() + idx * 32u + 16u, &w4, 4);
    };
    set_tic(0x10u, 4u /* U32 */, 6u /* Buffer */);
    set_tic(0x11u, 0u /* F32 */, 6u /* Buffer */);

    uint32_t cbuf0[32]{};
    cbuf0[0x20u / 4u] = 0x10u;
    cbuf0[0x24u / 4u] = 3u << 20;
    cbuf0[0x30u / 4u] = 0x11u;
    cbuf0[0x34u / 4u] = 3u << 20;

    constexpr Instruction kLdcOut{{0x000a7b82u | (255u << 24), (0x40u << 6), (5u << 9), 0u}};
    constexpr Instruction kStgOut4{{0x00007986u | (10u << 24), 4u, (4u << 9), 0u}};
    constexpr Instruction kStgOut5{{0x00007986u | (10u << 24), 5u, (4u << 9), 0u}};
    constexpr Instruction kStgOut6{{0x00007986u | (10u << 24), 6u, (4u << 9), 0u}};

    const Instruction prog[] = {
        make_ldc32(0u, 0x20u),
        make_ldc32(1u, 0x24u),
        make_or(0u, 0u, 1u),
        make_tld_buf(4u, 0u),
        make_ldc32(2u, 0x30u),
        make_ldc32(3u, 0x34u),
        make_or(2u, 2u, 3u),
        make_tld_buf(5u, 2u),
        make_tld_buf(6u, 0u), // duplicate combined handle cb0[0x20] | cb0[0x24]
        kLdcOut,
        kStgOut4,
        kStgOut5,
        kStgOut6,
        kExit,
    };

    shader::ShaderEnvContext env{};
    env.workgroup_size[0] = 32u;
    env.tic_pool_ptr = tic_pool.data();
    env.cbuf_ptrs[0][0] = reinterpret_cast<const uint8_t*>(cbuf0);
    env.cbuf_sizes[0][0] = sizeof(cbuf0);
    const shader::ProgramView view{
        reinterpret_cast<const uint8_t*>(prog), sizeof(prog),
        0x10000000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
    };
    const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
    CHECK(out.ok, "TBUF native compile failed: %s", out.error);
    if (out.ok) {
        std::string serr;
        CHECK(ValidateSpirv(out.spirv, &serr), "TBUF SPIR-V invalid: %s", serr.c_str());
    }

    std::vector<const shader::DescriptorBindingSpec*> tbufs;
    for (const auto& b : out.bindings) {
        if (b.type == 4u) tbufs.push_back(&b);
    }
    CHECK(tbufs.size() == 2u, "expected 2 deduplicated texture buffer descriptors, got %zu", tbufs.size());
    if (tbufs.size() == 2u) {
        CHECK(tbufs[0]->has_secondary && tbufs[0]->cbuf_index == 0u && tbufs[0]->cbuf_offset == 0x20u &&
                  tbufs[0]->sec_cbuf_index == 0u && tbufs[0]->sec_cbuf_offset == 0x24u &&
                  tbufs[0]->tex_type == 1u,
              "combined BitwiseOr32 integer TBUF descriptor fields mismatch (tex_type=%u)", tbufs[0]->tex_type);
        CHECK(tbufs[1]->has_secondary && tbufs[1]->cbuf_index == 0u && tbufs[1]->cbuf_offset == 0x30u &&
                  tbufs[1]->sec_cbuf_index == 0u && tbufs[1]->sec_cbuf_offset == 0x34u &&
                  tbufs[1]->tex_type == 0u,
              "combined BitwiseOr32 non-integer TBUF descriptor fields mismatch (tex_type=%u)", tbufs[1]->tex_type);
    }
    std::printf("  PASS\n");
}

void TestDynamicBindlessCbufArray() {
    std::printf("[TEST] Dynamic Ampere bindless cbuf array (c17[0x540 + dyn] + SHF.L 49-bit VA)...\n");
    struct Instruction { uint32_t words[4]; };
    constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
    // S2R R0, SR_TID.X (0x21)
    constexpr Instruction kS2rTid{{0x00007919u, 0u, 0x2100u, 0u}};
    // LOP3.LUT R0, R0, 0x30, RZ, 0xC0 -> R0 & 0x30
    constexpr Instruction kMask4{{0x00007812u, 0x30u, 0xFFu | (0xC0u << 8) | (7u << 17) | (7u << 23), 0u}};
    // SHF.R.U32.HI R0, RZ, 4, R0 -> OpShiftRightLogical(R0, 4) -> {0, 1, 2, 3}
    // (C=0, mode=3 U32, right=bit 12, high=bit 16)
    constexpr Instruction kShr4{{0xff007819u, 4u, 0x00u | (3u << 9) | (1u << 12) | (1u << 16), 0u}};
    // SHF.L.U32 R0, R0, 3, RZ -> {0, 8, 16, 24}
    constexpr Instruction kShl3{{0x00007819u, 3u, 0xffu | (3u << 9), 0u}};
    // LDC.64 R2, c[17][R0 + 0x540] (0xb82, A=0, off=0x540, bank=17, kind=5)
    constexpr Instruction kLdc64Dyn{{0x00027b82u, (0x540u << 6) | (17u << 22), (5u << 9), 0u}};
    // SHF.L.U32 R2, R2, 4, RZ (0x819, dst=2, A=2, imm=4, C=255, mode=3(U32), right=0, high=0)
    constexpr Instruction kShfL4{{0x02027819u, 4u, 0xffu | (3u << 9), 0u}};
    // LDG.E.128 R4, [R2 + 0x10] (0x981, dst=4, A=2, off=0x10, kind=6 -> bits73..75=6)
    constexpr Instruction kLdg128{{0x02047981u, (0x10u << 8), (6u << 9), 0u}};
    constexpr Instruction kLdcOut{{0x000a7b82u | (255u << 24), (0x40u << 6), (5u << 9), 0u}};
    constexpr Instruction kStgOut{{0x00007986u | (10u << 24), 4u, (4u << 9), 0u}};

    const Instruction prog[] = {kS2rTid, kMask4, kShr4, kShl3, kLdc64Dyn, kShfL4, kLdg128, kLdcOut, kStgOut, kExit};
    shader::ShaderEnvContext env{};
    env.workgroup_size[0] = 32u;
    const shader::ProgramView view{
        reinterpret_cast<const uint8_t*>(prog), sizeof(prog),
        0x10000000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
    };
    const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
    CHECK(out.ok, "Dynamic bindless cbuf array compile failed: %s", out.error);
    if (out.ok) {
        std::string serr;
        CHECK(ValidateSpirv(out.spirv, &serr), "Dynamic bindless cbuf array SPIR-V invalid: %s", serr.c_str());
    }

    std::vector<shader::DescriptorBindingSpec> ssbos;
    for (const auto& b : out.bindings) {
        if (shader::IsBindlessCbufBinding(b)) ssbos.push_back(b);
    }
    CHECK(ssbos.size() >= 4u, "Expected >= 4 bindless cbuf array SSBO descriptors, got %zu", ssbos.size());
    bool found[4]{};
    for (const auto& d : ssbos) {
        CHECK(shader::IsBindlessCbufBinding(d) && d.cbuf_index == 17u,
              "Expected bindless cbuf descriptor in bank 17, got ind=0x%x bank=%u off=0x%x",
              d.indirect_offset, d.cbuf_index, d.cbuf_offset);
        for (uint32_t k = 0; k < 4u; ++k) {
            if (d.cbuf_index == 17u && d.cbuf_offset == 0x540u + k * 8u) found[k] = true;
        }
    }
    CHECK(found[0] && found[1] && found[2] && found[3],
          "Missing dynamic bindless cbuf slots 0x540..0x558 (%d,%d,%d,%d)",
          found[0], found[1], found[2], found[3]);
    std::printf("  PASS (%zu dynamic bindless slots tracked)\n", ssbos.size());
}

void TestBindlessDemand() {
    // A register is reused on a different control path. The two paths
    // reconverge before an access guarded by the original condition.
    const std::string source = R"(
OpCapability Shader
OpCapability SampledImageArrayDynamicIndexing
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %ssbo %heap %face
OpExecutionMode %main OriginUpperLeft
OpDecorate %heap DescriptorSet 2
OpDecorate %heap Binding 0
OpDecorate %ssbo DescriptorSet 1
OpDecorate %ssbo Binding 6
OpDecorate %arr ArrayStride 4
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %face BuiltIn FrontFacing
%void = OpTypeVoid
%fn = OpTypeFunction %void
%u = OpTypeInt 32 0
%bool = OpTypeBool
%f = OpTypeFloat 32
%zero = OpConstant %u 0
%other = OpConstant %u 107
%limit = OpConstant %u 65536
%mask = OpConstant %u 1048575
%img = OpTypeImage %f 2D 0 0 0 1 Unknown
%table = OpTypeArray %img %limit
%heapPtr = OpTypePointer UniformConstant %table
%imgPtr = OpTypePointer UniformConstant %img
%arr = OpTypeRuntimeArray %u
%block = OpTypeStruct %arr
%bufPtr = OpTypePointer StorageBuffer %block
%itemPtr = OpTypePointer StorageBuffer %u
%boolPtr = OpTypePointer Input %bool
%face = OpVariable %boolPtr Input
%ssbo = OpVariable %bufPtr StorageBuffer
%heap = OpVariable %heapPtr UniformConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%cond = OpLoad %bool %face
OpSelectionMerge %merge None
OpBranchConditional %cond %left %right
%left = OpLabel
%p = OpAccessChain %itemPtr %ssbo %zero %zero
%handle = OpLoad %u %p
OpBranch %merge
%right = OpLabel
%unknown = OpIAdd %u %other %other
OpBranch %merge
%merge = OpLabel
%value = OpPhi %u %handle %left %unknown %right
%flip = OpLogicalNot %bool %cond
OpSelectionMerge %end None
OpBranchConditional %cond %use %end
%use = OpLabel
%low = OpBitwiseAnd %u %value %mask
%valid = OpULessThan %bool %low %limit
%tic = OpSelect %u %valid %low %zero
%slot = OpAccessChain %imgPtr %heap %tic
%image = OpLoad %img %slot
OpBranch %end
%end = OpLabel
OpReturn
OpFunctionEnd
)";
    std::vector<shader::DescriptorBindingSpec> bindings(3);
    auto& b = bindings[2];
    b.binding = 6; b.type = 1; b.stage_mask = 2;
    auto assemble = [](const std::string& body) {
        std::vector<uint32_t> spv;
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
        CHECK(tools.Assemble(body, &spv), "demand test assembly");
        std::string errors;
        CHECK(ValidateSpirv(spv, &errors), "demand test validation %s", errors.c_str());
        return spv;
    };
    const auto good = assemble(source);
    const auto plan = shader::AnalyzeTicAccess(good, bindings, 2, 1);
    CHECK(plan.complete && plan.count == 1 && plan.sources[0] == 2, "guarded storage source");
    auto direct = source;
    direct.replace(direct.find("%p = OpAccessChain"), direct.find("OpBranch %merge") -
                   direct.find("%p = OpAccessChain"), "");
    std::string prefix = "%p = OpAccessChain %itemPtr %ssbo %zero %zero\n%handle = OpLoad %u %p\n";
    std::string tail;
    for (unsigned i = 0; i < 18; ++i) {
        auto id = std::to_string(i);
        prefix += "%test" + id + " = OpLoad %bool %face\n";
        tail += "OpSelectionMerge %stop" + id + " None\nOpBranchConditional %test" + id +
                " %work" + id + " %stop" + id + "\n%work" + id +
                " = OpLabel\nOpBranch %stop" + id + "\n%stop" + id + " = OpLabel\n";
    }
    direct.insert(direct.find("%cond ="), prefix);
    direct.insert(direct.find("OpReturn"), tail);
    direct.replace(direct.find("%value %mask"), 6, "%handle");
    const auto direct_plan = shader::AnalyzeTicAccess(assemble(direct), bindings, 2, 1);
    CHECK(direct_plan.complete && direct_plan.count == 1 && direct_plan.sources[0] == 2,
          "direct storage provenance is independent of unrelated control flow");
    auto broadcast = direct;
    broadcast.insert(broadcast.find("OpMemoryModel"),
        "OpCapability GroupNonUniform\nOpCapability GroupNonUniformBallot\n");
    broadcast.insert(broadcast.find("%main ="), "%sub = OpConstant %u 3\n");
    broadcast.insert(broadcast.find("%cond ="),
        "%shared = OpGroupNonUniformBroadcastFirst %u %sub %handle\n"
        "OpSelectionMerge %done None\nOpSwitch %handle %done 4 %arm\n"
        "%arm = OpLabel\nOpBranch %done\n%done = OpLabel\n");
    broadcast.replace(broadcast.find("%handle %mask"), 7, "%shared");
    const auto bcast = assemble(broadcast);
    const auto read_only = shader::AnalyzeTicAccess(bcast, bindings, 2, 1);
    CHECK(read_only.complete && read_only.count == 1 && read_only.sources[0] == 2,
          "broadcast from read-only storage across a switch");
    bindings[2].is_written = true;
    CHECK(!shader::AnalyzeTicAccess(bcast, bindings, 2, 1).complete,
          "a broadcast cannot make a writable handle safe");
    bindings[2].is_written = false;
    broadcast.replace(broadcast.find("%shared %mask"), 7, "%value");
    CHECK(!shader::AnalyzeTicAccess(assemble(broadcast), bindings, 2, 1).complete,
          "unresolved switch paths keep the full heap");
    auto replace_once = [](std::string& s, const std::string& from, const std::string& to) {
        const size_t pos = s.find(from);
        CHECK(pos != std::string::npos, "missing pattern %s", from.c_str());
        if (pos != std::string::npos) s.replace(pos, from.size(), to);
    };
    auto shuffle = direct;
    shuffle.insert(shuffle.find("OpMemoryModel"),
        "OpCapability GroupNonUniform\nOpCapability GroupNonUniformShuffle\n");
    shuffle.insert(shuffle.find("%main ="), "%sub = OpConstant %u 3\n");
    shuffle.insert(shuffle.find("%cond ="),
        "%shfl = OpGroupNonUniformShuffle %u %sub %handle %zero\n");
    replace_once(shuffle, "%handle %mask", "%shfl %mask");
    const auto shfl_spv = assemble(shuffle);
    const auto shfl_plan = shader::AnalyzeTicAccess(shfl_spv, bindings, 2, 1);
    CHECK(shfl_plan.complete && shfl_plan.count == 1 && shfl_plan.sources[0] == 2,
          "shuffle from read-only storage source");
    bindings[2].is_written = true;
    CHECK(!shader::AnalyzeTicAccess(shfl_spv, bindings, 2, 1).complete,
          "shuffle cannot make a writable handle safe");
    bindings[2].is_written = false;
    auto shuffle_unknown = source;
    shuffle_unknown.insert(shuffle_unknown.find("OpMemoryModel"),
        "OpCapability GroupNonUniform\nOpCapability GroupNonUniformShuffle\n");
    shuffle_unknown.insert(shuffle_unknown.find("%main ="), "%sub = OpConstant %u 3\n");
    shuffle_unknown.insert(shuffle_unknown.find("%low ="),
        "%shfl_u = OpGroupNonUniformShuffle %u %sub %value %zero\n");
    replace_once(shuffle_unknown, "%cond %use", "%flip %use");
    replace_once(shuffle_unknown, "%value %mask", "%shfl_u %mask");
    CHECK(!shader::AnalyzeTicAccess(assemble(shuffle_unknown), bindings, 2, 1).complete,
          "shuffle of reachable unknown phi keeps the full heap");
    auto cube_arr = direct;
    cube_arr.insert(cube_arr.find("OpMemoryModel"), "OpCapability SampledCubeArray\n");
    replace_once(cube_arr, "OpDecorate %heap Binding 0", "OpDecorate %heap Binding 5");
    replace_once(cube_arr, "OpTypeImage %f 2D 0 0 0 1 Unknown",
                 "OpTypeImage %f Cube 0 1 0 1 Unknown");
    const auto cube_plan = shader::AnalyzeTicAccess(assemble(cube_arr), bindings, 2, 1);
    CHECK(cube_plan.complete && cube_plan.count == 1 && cube_plan.sources[0] == 2,
          "bindless CubeArray binding 5 from read-only storage");
    replace_once(cube_arr, "OpDecorate %heap Binding 5", "OpDecorate %heap Binding 6");
    CHECK(!shader::AnalyzeTicAccess(assemble(cube_arr), bindings, 2, 1).complete,
          "unsupported bindless binding 6 keeps the full heap");
    auto indexed = direct;
    indexed.insert(indexed.find("%face\n"), "%ubo ");
    indexed.insert(indexed.find("OpDecorate %ssbo"), R"(OpDecorate %ubo DescriptorSet 1
OpDecorate %ubo Binding 5
OpDecorate %vecs ArrayStride 16
OpDecorate %ub Block
OpMemberDecorate %ub 0 Offset 0
)");
    indexed.insert(indexed.find("%main ="), R"(%one = OpConstant %u 1
%vec = OpTypeVector %u 4
%vecs = OpTypeArray %vec %other
%ub = OpTypeStruct %vecs
%up = OpTypePointer Uniform %ub
%us = OpTypePointer Uniform %u
%ubo = OpVariable %up Uniform
)");
    indexed.replace(indexed.find("%ssbo %zero %zero"), 17, "%ssbo %zero %index");
    indexed.insert(indexed.find("%p = OpAccessChain"), R"(%ip = OpAccessChain %us %ubo %zero %one %one
%input = OpLoad %u %ip
%next = OpIAdd %u %input %other
%flag = OpIEqual %bool %input %zero
%test = OpLogicalNot %bool %flag
%index = OpSelect %u %test %next %zero
)");
    bindings[1].stage_mask = 2;
    bindings[1].binding = 5;
    bindings[1].cbuf_index = 4;
    auto words = assemble(indexed);
    const auto exact = shader::AnalyzeTicAccess(words, bindings, 2, 1);
    CHECK(exact.complete && exact.count == 1 && exact.reads.size() == 1 &&
          !exact.Whole(0), "exact uniform-indexed word");
    if (exact.reads.size() == 1) {
        for (const uint32_t value : {0u, 0xfffffffeu, 512u}) {
            bool valid = true;
            auto result = shader::descriptor::EvaluatePlan(exact.reads[0].program,
                [&](uint32_t bank, uint32_t offset) {
                    valid = valid && bank == 4 && offset == 20;
                    return value;
                }, [&](uint64_t) { valid = false; return 0u; });
            CHECK(valid && result == (value ? value + 107u : 0u), "index with wrapping math");
        }
    }
    bindings[1].stage_mask = 1;
    const auto unknown = shader::AnalyzeTicAccess(words, bindings, 2, 1);
    CHECK(unknown.complete && unknown.Whole(0) && unknown.reads.empty(), "no matching uniform slot");
    auto joined = exact;
    CHECK(joined.Append(unknown) && joined.Append(exact) && joined.count == 1 &&
          joined.Whole(0) && joined.reads.empty(), "a broad read dominates known indices");
    indexed.replace(indexed.find("%test %next"), 5, "%varying");
    indexed.insert(indexed.find("%index ="), "%varying = OpLoad %bool %face\n");
    bindings[1].stage_mask = 2;
    const auto varying = shader::AnalyzeTicAccess(assemble(indexed), bindings, 2, 1);
    CHECK(varying.complete && varying.Whole(0), "lane-dependent addresses keep the full source");
    auto opposite = source;
    opposite.replace(opposite.find("%cond %use"), 5, "%flip");
    CHECK(!shader::AnalyzeTicAccess(assemble(opposite), bindings, 2, 1).complete,
          "reachable computed handles require all descriptors");
    CHECK(!shader::AnalyzeTicAccess(good, bindings, 2, 0).complete, "descriptor set mismatch");
    b.is_written = true;
    CHECK(!shader::AnalyzeTicAccess(good, bindings, 2, 1).complete, "writable storage fallback");
    b.is_written = false;
    CHECK(!shader::AnalyzeTicAccess(std::span(good).first(good.size() - 1), bindings, 2, 1).complete,
          "truncated module fallback");
    gpu::BindlessDemand scan;
    scan.Begin();
    const uint32_t data[] = {0x5a300025u, 0x001fffffu, 0x0001aaaa, 37, 65535};
    scan.Include(reinterpret_cast<const uint8_t*>(data), sizeof(data));
    std::vector<uint32_t> seen;
    scan.Visit([&](uint32_t index) { seen.push_back(index); });
    CHECK(seen == std::vector<uint32_t>({0, 37, 65535}), "TIC coverage, bounds and duplicates");
    scan.MarkScanned(0x1000, 64);
    CHECK(scan.AlreadyScanned(0x1000, 32) && !scan.AlreadyScanned(0x1000, 80), "size growth");
    scan.Begin();
    CHECK(!scan.Contains(37) && !scan.AlreadyScanned(0x1000, 32), "per-frame source refresh");
}

void TestBindlessCbufTableAndGpuBindlessHeap() {
    std::printf("[TEST] Pillar 1 bindless cbuf table + Pillar 2 set-2 GPU bindless TIC/TSC heap...\n");
    struct Instruction { uint32_t words[4]; };
    constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
    // 1) Unbounded dynamic table load from bank 17 -> Table | (17<<16) -> SHF.L by 4 -> LDG.E.32 -> TEX.2D
    // S2R R0, SR_TID.X (0x21)
    constexpr Instruction kS2rTid{{0x00007919u, 0u, 0x2100u, 0u}};
    // LDC.64 R2, c[17][R0 + 0x8] -> unbounded dynamic index triggers Table | (17<<16)
    constexpr Instruction kLdc64Tbl{{0x00027b82u, (0x8u << 6) | (17u << 22), (5u << 9), 0u}};
    // SHF.L.U32 R2, R2, 4, RZ
    constexpr Instruction kShfL4{{0x02027819u, 4u, 0xffu | (2u << 9), 0u}};
    // LDG.E.32 R6, [R2 + 0x10] (loads dynamic TIC|TSC handle; kind=4)
    constexpr Instruction kLdg32{{0x02067981u, (0x10u << 8), (4u << 9), 0u}};
    // TEX.2D R4, R0, R6 (0x361 Form=1: shape=1(2D) at bits 61..63 -> bit 29 of w1, A=0(coord), B=6(handle), mask=1, spar=7)
    constexpr Instruction kTexBindless{{0x00047361u, 6u | (1u << 29), (1u << 8) | (7u << 17), 0u}};
    constexpr Instruction kLdcOut{{0x000a7b82u | (255u << 24), (0x40u << 6), (5u << 9), 0u}};
    constexpr Instruction kStgOut{{0x00007986u | (10u << 24), 4u, (4u << 9), 0u}};

    const Instruction prog[] = {kS2rTid, kLdc64Tbl, kShfL4, kLdg32, kTexBindless, kLdcOut, kStgOut, kExit};
    shader::ShaderEnvContext env{};
    env.workgroup_size[0] = 32u;
    const shader::ProgramView view{
        reinterpret_cast<const uint8_t*>(prog), sizeof(prog),
        0x10000000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
    };
    const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
    CHECK(out.ok, "Bindless table + heap compile failed: %s", out.error);
    if (out.ok) {
        std::string serr;
        CHECK(ValidateSpirv(out.spirv, &serr), "Bindless table + heap SPIR-V invalid: %s", serr.c_str());
    }
    CHECK(out.uses_bindless_tic_heap, "Expected uses_bindless_tic_heap=true");
    bool saw_bindless_tbl = false;
    for (const auto& sd : out.bindings) {
        if (shader::IsBindlessCbufTableBinding(sd) && sd.cbuf_index == 17u) {
            saw_bindless_tbl = true;
        }
    }
    CHECK(saw_bindless_tbl, "Expected bindless cbuf table SSBO binding (cb=17)");

    // 2) Bindless CubeArray sampling (TEX.CUBE_ARRAY, shape=7 -> Set 2 binding 5 + SampledCubeArray)
    {
        constexpr Instruction kTexBindlessCubeArr{{0x00047361u, 6u | (7u << 29), (1u << 8) | (7u << 17), 0u}};
        const Instruction cube_arr_prog[] = {kS2rTid, kLdc64Tbl, kShfL4, kLdg32, kTexBindlessCubeArr, kLdcOut, kStgOut, kExit};
        const shader::ProgramView ca_view{
            reinterpret_cast<const uint8_t*>(cube_arr_prog), sizeof(cube_arr_prog),
            0x10001000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
        };
        const auto ca_out = shader::CompileComputeWith({ca_view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(ca_out.ok, "Bindless CubeArray compile failed: %s", ca_out.error);
        if (ca_out.ok) {
            std::string serr;
            CHECK(ValidateSpirv(ca_out.spirv, &serr), "Bindless CubeArray SPIR-V invalid: %s", serr.c_str());
        }
        CHECK(ca_out.uses_bindless_tic_heap, "Expected CubeArray uses_bindless_tic_heap=true");
    }

    // 3) Verify RewriteSpirvDescriptorSet preserves DescriptorSet 2 while remapping Set 0 -> 1.
    std::vector<uint32_t> spv = {
        0x07230203u, 0x00010500u, 0u, 10u, 0u,
        (4u << 16) | 71u, 1u, 34u, 0u, // OpDecorate %1 DescriptorSet 0 -> 1
        (4u << 16) | 71u, 2u, 34u, 2u, // OpDecorate %2 DescriptorSet 2 -> stays 2
    };
    shader::RewriteSpirvDescriptorSet(spv, 1u);
    CHECK(spv[8] == 1u && spv[12] == 2u, "RewriteSpirvDescriptorSet clobbered Set 2 (%u, %u)", spv[8], spv[12]);

    // 4) Verify DecodeTicMipRange honors Tegra TIC res_min_mip_level..res_max_mip_level
    //    so explicit-LOD cubemap sampling clamps strictly to populated guest mips.
    {
        uint32_t tic[8]{};
        uint32_t base_m = 99u, cnt_m = 99u;
        // Texture2DNoMipmap (tex_type=7) always yields [0, 1].
        tic[3] = 7u << 28;
        tic[7] = 2u | (5u << 4);
        gpu::ParallelRecorder::DecodeTicMipRange(tic, 7u, base_m, cnt_m);
        CHECK(base_m == 0u && cnt_m == 1u, "Texture2DNoMipmap mip range (%u,%u)", base_m, cnt_m);

        // 5-mip cubemap (max_mip=4, res_min=0, res_max=4) on an 8-mip backing allocation.
        tic[3] = 4u << 28;
        tic[7] = 0u | (4u << 4);
        gpu::ParallelRecorder::DecodeTicMipRange(tic, 3u, base_m, cnt_m);
        CHECK(base_m == 0u && cnt_m == 5u, "5-mip cube range (%u,%u)", base_m, cnt_m);

        // Sub-range view [2..4] of a 6-mip resource (max_mip=5, res_min=2, res_max=4).
        tic[3] = 5u << 28;
        tic[7] = 2u | (4u << 4);
        gpu::ParallelRecorder::DecodeTicMipRange(tic, 3u, base_m, cnt_m);
        CHECK(base_m == 2u && cnt_m == 3u, "sub-range [2..4] (%u,%u)", base_m, cnt_m);

        // Single-mip view [3..3] (max_mip=5, res_min=3, res_max=3).
        tic[7] = 3u | (3u << 4);
        gpu::ParallelRecorder::DecodeTicMipRange(tic, 1u, base_m, cnt_m);
        CHECK(base_m == 3u && cnt_m == 1u, "single-mip [3..3] (%u,%u)", base_m, cnt_m);

        // Out-of-bounds res_max_mip (7 > max_mip=4) falls back safely to max_mip=4.
        tic[3] = 4u << 28;
        tic[7] = 1u | (7u << 4);
        gpu::ParallelRecorder::DecodeTicMipRange(tic, 3u, base_m, cnt_m);
        CHECK(base_m == 1u && cnt_m == 4u, "clamped res_max_mip (%u,%u)", base_m, cnt_m);
    }
    std::printf("  PASS\n");
}

void TestBareComputeSsbosAndDescriptorArrays() {
    std::printf("[Test] Bare compute SSBO classification & descriptor array stride...\n");
    using shader::DescriptorBindingSpec;

    // 1. Preserve PS5 SPIR-V disk-cache binary layout for DescriptorBindingSpec.
    static_assert(offsetof(DescriptorBindingSpec, is_written) == 28u);
    static_assert(offsetof(DescriptorBindingSpec, img_format) == 29u);
    static_assert(offsetof(DescriptorBindingSpec, size_shift) == 30u);
    static_assert(offsetof(DescriptorBindingSpec, is_bare_pointer) == 31u);
    static_assert(offsetof(DescriptorBindingSpec, handle_program) == 32u);

    // 2. NVN 16-byte {ptr, size} compute SSBOs remain non-bare.
    {
        std::vector<DescriptorBindingSpec> bs;
        for (uint32_t off : {0x070u, 0x080u, 0x0a0u, 0x160u}) {
            DescriptorBindingSpec s{};
            s.type = 1u; s.stage_mask = 4u; s.cbuf_index = 0u; s.cbuf_offset = off;
            bs.push_back(s);
        }
        DescriptorBindingSpec img{};
        img.type = 3u; img.stage_mask = 4u; img.cbuf_index = 0u; img.cbuf_offset = 0x0f0u;
        bs.push_back(img);
        shader::MarkBareComputeSsboBindings(bs);
        for (size_t i = 0; i < 4u; ++i) {
            CHECK(!bs[i].is_bare_pointer, "NVN 16B-aligned compute SSBO %zu must not be bare", i);
        }
    }

    // 3. Bare compute pointer at non-16B offset with adjacent storage image at +8 (e.g. cb0+0x2d8 / cb0+0x2e0).
    {
        std::vector<DescriptorBindingSpec> bs;
        DescriptorBindingSpec ssbo{};
        ssbo.type = 1u; ssbo.stage_mask = 4u; ssbo.cbuf_index = 0u; ssbo.cbuf_offset = 0x2d8u; ssbo.is_written = true;
        DescriptorBindingSpec img{};
        img.type = 3u; img.stage_mask = 4u; img.cbuf_index = 0u; img.cbuf_offset = 0x2e0u;
        bs.push_back(ssbo);
        bs.push_back(img);
        shader::MarkBareComputeSsboBindings(bs);
        CHECK(bs[0].is_bare_pointer, "Unaligned bare compute SSBO with adjacent image must be bare");
    }

    // 4. 16B-aligned SSBO with another descriptor at +8 marks its cbuf bank bare, but not other banks or indirects.
    {
        std::vector<DescriptorBindingSpec> bs;
        DescriptorBindingSpec s0{}; // 16B-aligned, has s1 at +8
        s0.type = 1u; s0.stage_mask = 4u; s0.cbuf_index = 0u; s0.cbuf_offset = 0x160u;
        DescriptorBindingSpec s1{}; // +8 sibling
        s1.type = 1u; s1.stage_mask = 4u; s1.cbuf_index = 0u; s1.cbuf_offset = 0x168u;
        DescriptorBindingSpec s2{}; // 16B-aligned later param in same bare bank
        s2.type = 1u; s2.stage_mask = 4u; s2.cbuf_index = 0u; s2.cbuf_offset = 0x260u;
        DescriptorBindingSpec s3{}; // separate bank stays NVN-sized
        s3.type = 1u; s3.stage_mask = 4u; s3.cbuf_index = 1u; s3.cbuf_offset = 0x010u;
        DescriptorBindingSpec s4{}; // table-indirect pointer stays non-bare
        s4.type = 1u; s4.stage_mask = 4u; s4.cbuf_index = 0u; s4.cbuf_offset = 0x270u; s4.indirect_offset = 0x20u;
        bs = {s0, s1, s2, s3, s4};
        shader::MarkBareComputeSsboBindings(bs);
        CHECK(bs[0].is_bare_pointer && bs[1].is_bare_pointer && bs[2].is_bare_pointer,
              "Packed bare bank must mark all direct compute SSBOs in bank bare");
        CHECK(!bs[3].is_bare_pointer, "Unrelated cbuf bank must remain NVN-sized");
        CHECK(!bs[4].is_bare_pointer, "Indirect table SSBO must not be marked direct bare");
    }

    // 5. NVN 16-byte {ptr, size} compute layout (even in HMMA upscalers: ssbo at +0x50, tex at +0x60, img at +0x70)
    //    must stay NVN-sized so its declared size is preserved.
    {
        std::vector<DescriptorBindingSpec> bs(3);
        bs[0].type = 1u; bs[0].stage_mask = 4u; bs[0].cbuf_index = 0u; bs[0].cbuf_offset = 0x50u;
        bs[1].type = 2u; bs[1].stage_mask = 4u; bs[1].cbuf_index = 0u; bs[1].cbuf_offset = 0x60u;
        bs[2].type = 3u; bs[2].stage_mask = 4u; bs[2].cbuf_index = 0u; bs[2].cbuf_offset = 0x70u;
        shader::MarkBareComputeSsboBindings(bs);
        CHECK(!bs[0].is_bare_pointer, "NVN 16B-aligned SSBO with next binding at +16 must stay NVN-sized");
    }

    // 5b. Pre-marked IR bare compute SSBO (e.g. padding-word read or static extent > adjacent word)
    //     propagates across its cbuf bank without affecting unrelated banks or bindless cbuf descriptors.
    {
        DescriptorBindingSpec ir_bare{};
        ir_bare.type = 1u; ir_bare.stage_mask = 4u; ir_bare.cbuf_index = 3u; ir_bare.cbuf_offset = 0x30u;
        ir_bare.is_written = true; ir_bare.is_bare_pointer = true;
        DescriptorBindingSpec ir_sib{};
        ir_sib.type = 1u; ir_sib.stage_mask = 4u; ir_sib.cbuf_index = 3u; ir_sib.cbuf_offset = 0x50u;
        DescriptorBindingSpec bindless_ubo{};
        bindless_ubo.type = 1u; bindless_ubo.stage_mask = 4u; bindless_ubo.cbuf_index = 3u; bindless_ubo.cbuf_offset = 0x40u;
        bindless_ubo.indirect_offset = shader::kBindlessCbufIndirectOffset;
        DescriptorBindingSpec drv_nvn{};
        drv_nvn.type = 1u; drv_nvn.stage_mask = 4u; drv_nvn.cbuf_index = 0u; drv_nvn.cbuf_offset = 0x110u;
        std::vector<DescriptorBindingSpec> bs{ir_bare, ir_sib, bindless_ubo, drv_nvn};
        shader::MarkBareComputeSsboBindings(bs);
        CHECK(bs[0].is_bare_pointer && bs[1].is_bare_pointer,
              "Pre-marked IR bare compute SSBO must propagate across its cbuf bank");
        CHECK(!bs[2].is_bare_pointer, "Bindless cbuf descriptor in cb3 must keep its bit-packed size");
        CHECK(!bs[3].is_bare_pointer, "Driver cbuf0 16B-aligned NVN SSBO must remain NVN-sized");
    }

    // 6. Descriptor array element stride and constant-buffer span calculation.
    {
        CHECK(shader::DescriptorArrayElementOffset(0x340u, 0u, 3u) == 0x340u, "arr elem 0");
        CHECK(shader::DescriptorArrayElementOffset(0x340u, 1u, 3u) == 0x348u, "arr elem 1 (8B stride)");
        CHECK(shader::DescriptorArrayElementOffset(0x340u, 31u, 3u) == 0x438u, "arr elem 31 (8B stride)");
        CHECK(shader::DescriptorArrayElementOffset(0x100u, 5u, 2u) == 0x114u, "arr elem 5 (4B stride)");

        DescriptorBindingSpec arr{};
        arr.type = 2u; arr.count = 32u; arr.cbuf_offset = 0x340u; arr.size_shift = 3u;
        CHECK(shader::DescriptorBindingCbufSpanBytes(arr) == ((31u << 3u) + 4u), "x32 8B-stride span");
        DescriptorBindingSpec single{};
        single.type = 2u; single.count = 1u; single.cbuf_offset = 0x200u; single.size_shift = 3u;
        CHECK(shader::DescriptorBindingCbufSpanBytes(single) == 4u, "scalar texture span=4");
        DescriptorBindingSpec ssbo{};
        ssbo.type = 1u; ssbo.count = 1u; ssbo.cbuf_offset = 0x100u;
        CHECK(shader::DescriptorBindingCbufSpanBytes(ssbo) == 16u, "SSBO span=16");
    }
    std::printf("  PASS\n");
}

void TestPhase3MemoryInvariants() {
    std::printf("[Test] Phase 3 Direct Memory invariants (ShaderReserve, JitMemory, TextureCache)...\n");
    // 1. ShaderReserve stays trimmed to 4 x 8 MiB = 32 MiB (1 arena per CCX-1 worker, never 64 MiB bloat).
    CHECK(platform::ShaderReserve::kCount == 4u, "ShaderReserve::kCount == 4 (32 MiB)");
    CHECK(platform::ShaderReserve::kCount * platform::ShaderReserve::kArena == 32u * 1024u * 1024u,
          "ShaderReserve total == 32 MiB");

    // 2. JitMemory demand-paged anonymous mmap hash table supports Lookup/Publish cleanly.
    {
        cpu::JitMemory jm;
        CHECK(jm.Init(4u * 1024u * 1024u), "JitMemory::Init(4 MiB)");
        CHECK(jm.Lookup(0x08001000ull) == nullptr, "empty JitMemory lookup returns null");
        const cpu::JitSlice sl = jm.Reserve(64u);
        CHECK(sl.rx != nullptr && sl.rw != nullptr, "JitMemory::Reserve(64)");
        jm.Commit(sl, 16u);
        CHECK(jm.Publish(0x08001000ull, sl.rx), "JitMemory::Publish");
        CHECK(jm.Lookup(0x08001000ull) == sl.rx, "JitMemory::Lookup returns published block");
        CHECK(jm.Publish(0x10002000ull, sl.rx), "JitMemory::Publish above flat window");
        CHECK(jm.Lookup(0x10002000ull) == sl.rx, "JitMemory::Lookup above flat window via mmap table_");
        jm.Shutdown();
    }

    // 3. TextureCache slab class sizes and total slab bytes stay bounded to avoid trapped fragmentation.
    CHECK(gpu::TextureCache::SlabTotalBytes(0u) <= 4u * 1024u * 1024u, "small slab <= 4 MiB");
    CHECK(gpu::TextureCache::SlabClassForReq(64u * 1024u, 4096u) < gpu::TextureCache::kSlabClasses,
          "64 KiB texture maps to a slab class");
    CHECK(gpu::TextureCache::SlabClassForReq(4u * 1024u * 1024u, 65536u) < gpu::TextureCache::kSlabClasses,
          "4 MiB texture maps to a slab class");

    // 4. Tier-2 Lever 2: TextureCache adaptive off-camera stale age feedback controller.
    {
        gpu::TextureCache::AdaptiveStaleController ctrl{};
        CHECK(ctrl.stale_age == 300u, "adaptive_stale_age starts at 300f");
        // Quiet frames stay at 300f floor.
        for (uint32_t f = 1u; f <= 125u; ++f) ctrl.OnFrameEnd(f, (f == 50u) ? 2u : 0u);
        CHECK(ctrl.stale_age == 300u, "quiet frames keep adaptive_stale_age at 300f floor");
        // Post-transition grace ignores entrance-walk bursts without ratcheting stale_age.
        ctrl.OnFrameEnd(126u, 16u, /*in_transition_grace=*/true);
        CHECK(ctrl.stale_age == 300u, "transition grace suppresses stale_age ratchet");
        // Real burst (>= 6/frame) outside grace -> immediate +120f backoff and 120f cooldown.
        ctrl.OnFrameEnd(127u, 6u);
        CHECK(ctrl.stale_age == 420u, "reupload burst >=6/f backs off to 420f");
        CHECK(ctrl.backoff_until == 127u + 120u, "reupload burst arms 120f cooldown");
        // Heavy sustained reuploads (>48/64f) cap cleanly at 720f.
        for (uint32_t i = 0; i < 64u; ++i) ctrl.OnFrameEnd(128u + i, 2u);
        CHECK(ctrl.stale_age == 720u, "heavy sustained reuploads cap backoff at 720f");
    }
    {
        using Cache = gpu::TextureCache;
        constexpr uint64_t m = 1ull << 20;
        CHECK(Cache::ReuseAge(150, 150) == 0 && Cache::ReuseAge(2100, 180) == 0 &&
              Cache::ReuseAge(401, 1) == 900 && Cache::ReuseAge(681, 1) == 1360 &&
              Cache::ReuseAge(1020, 1) == 1800, "only recent refaults get bounded protection");
        gpu::CachedTexture e{};
        e.last_frame = 50;
        CHECK(!Cache::KeepReused(e, 400), "one-shot texture remains reclaimable");
        e.reuse_age = Cache::ReuseAge(50, UINT32_MAX - 449u);
        CHECK(Cache::KeepReused(e, 1050) && !Cache::KeepReused(e, 1051),
              "reuse window expires across frame wrap");
        e.sparse_idx = 0;
        CHECK(!Cache::KeepReused(e, 400), "sparse residency stays independent");
        auto eligible = [](bool playing, uint64_t free, uint64_t largest, uint64_t slack,
                           uint64_t total, size_t slots) {
            return Cache::AllowReuse(playing, free*m, largest*m, slack*m, total*m, 2750*m, slots);
        };
        CHECK(eligible(true, 1024, 512, 60, 1550, 1024) &&
              !eligible(false, 1024, 512, 60, 1550, 1024) &&
              !eligible(true, 895, 512, 60, 1550, 1024) &&
              !eligible(true, 1024, 64, 60, 1550, 1024) &&
              !eligible(true, 1024, 512, 161, 1550, 1024) &&
              !eligible(true, 1024, 512, 60, 2750, 1024) &&
              !eligible(true, 1024, 512, 60, 1550, 16384),
              "load, pressure, fragmentation and slot limits take precedence");
        CHECK(Cache::AllowReuse(true, 640*m, 256*m, 32*m, 1600*m, 2750*m, 1024, true) &&
              !Cache::AllowReuse(true, 639*m, 256*m, 32*m, 1600*m, 2750*m, 1024, true) &&
              !Cache::AllowReuse(true, 800*m, 191*m, 32*m, 1600*m, 2750*m, 1024, true) &&
              !Cache::AllowReuse(true, 800*m, 256*m, 32*m, 2500*m, 2750*m, 1024, true) &&
              !Cache::AllowReuse(true, 800*m, UINT64_MAX, 32*m, 1600*m, 2750*m, 1024, true),
              "retention in the soft-pressure band needs verified spare capacity");
        CHECK(Cache::CameraReturnAge(360, true, true, 704*m, 192*m, 1600*m, 2750*m) == 900 &&
              Cache::CameraReturnAge(360, true, true, 703*m, 192*m, 1600*m, 2750*m) == 360 &&
              Cache::CameraReturnAge(360, false, true, 900*m, 192*m, 1600*m, 2750*m) == 360 &&
              Cache::CameraReturnAge(1100, true, true, 900*m, 192*m, 1600*m, 2750*m) == 1100,
              "protect the initial return without extending pressure or shortening learned lifetimes");
    }

    // 5. Tier-2 Lever 3: Quiesced-epoch A64Jit cold cache reclamation under 4 concurrent threads.
    {
        constexpr uint64_t mib = 1ull << 20;
        CHECK(!cpu::A64Jit::ShouldReclaimCode(1106 * mib, 284 * mib, false) &&
              !cpu::A64Jit::ShouldReclaimCode(320 * mib, 448 * mib, false),
              "retain hot code during gameplay with sufficient free memory");
        CHECK(cpu::A64Jit::ShouldReclaimCode(319 * mib, 192 * mib, false) &&
              !cpu::A64Jit::ShouldReclaimCode(319 * mib, 191 * mib, false),
              "only reset a substantial cache under sustained pressure");
        CHECK(cpu::A64Jit::ShouldReclaimCode(1106 * mib, 160 * mib, true) &&
              !cpu::A64Jit::ShouldReclaimCode(8192 * mib, 160 * mib, true),
              "preserve transition reclamation and ample-memory exemption");
        constexpr uint64_t kFlatVa = 0x08000000ull;
        constexpr size_t kMapSz = 4u << 20;
        void* raw = mmap(nullptr, kMapSz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(raw != MAP_FAILED && raw != nullptr, "mmap guest window for JIT reclaim test");
        if (raw != MAP_FAILED && raw != nullptr) {
            uint8_t* fastmem = static_cast<uint8_t*>(raw) - kFlatVa;
            cpu::A64Jit jit;
            CHECK(jit.Init(fastmem, 8u << 20), "A64Jit::Init for reclaim test");
            // Helper at kFlatVa + 0x100: add x0, x0, #3; ret
            const uint32_t helper[] = {
                0x91000C00u, // add x0, x0, #3
                0xD65F03C0u, // ret
            };
            // Indirect helper at kFlatVa + 0x140: add x0, x0, #5; ret
            const uint32_t ind_helper[] = {
                0x91001400u, // add x0, x0, #5
                0xD65F03C0u, // ret
            };
            // Loop at kFlatVa + 0x000:
            //   x19 = count, x20 = &ind_helper, x0 = acc
            // loop:
            //   bl +0x100 (helper: acc += 3)
            //   blr x20   (ind_helper: acc += 5, exercises icache + RSB!)
            //   subs x19, x19, #1
            //   b.ne loop
            //   svc #0
            const uint32_t main_prog[] = {
                0x94000040u, // bl +0x100 -> 0x08000100
                0xD63F0280u, // blr x20   -> 0x08000140
                0xF1000673u, // subs x19, x19, #1
                0x54FFFFA1u, // b.ne -12 (back to bl)
                0xD4000001u, // svc #0
            };
            std::memcpy(fastmem + kFlatVa, main_prog, sizeof(main_prog));
            std::memcpy(fastmem + kFlatVa + 0x100u, helper, sizeof(helper));
            std::memcpy(fastmem + kFlatVa + 0x140u, ind_helper, sizeof(ind_helper));

            constexpr uint64_t kIters = 120000ull;
            struct WorkerArg {
                cpu::A64Jit* jit;
                uint32_t core;
                uint64_t sp;
                uint64_t acc_out;
                cpu::HaltReason halt;
                std::atomic<bool>* done;
            };
            std::atomic<bool> done_flags[4]{};
            WorkerArg args[4]{};
            pthread_t tids[4]{};
            for (uint32_t c = 0; c < 4u; ++c) {
                args[c] = {&jit, c, kFlatVa + (1u << 20) + c * 0x10000u, 0, cpu::HaltReason::None, &done_flags[c]};
                pthread_create(
                    &tids[c], nullptr,
                    [](void* p) -> void* {
                        auto* a = static_cast<WorkerArg*>(p);
                        cpu::CpuState st{};
                        a->jit->InitState(st, a->core, kFlatVa, a->sp);
                        st.x[0] = 0;
                        st.x[19] = kIters;
                        st.x[20] = kFlatVa + 0x140u;
                        a->halt = a->jit->RunUntilHalt(st);
                        a->acc_out = st.x[0];
                        a->done->store(true, std::memory_order_release);
                        return nullptr;
                    },
                    &args[c]);
            }
            uint32_t reclaims = 0u;
            size_t total_freed = 0u;
            for (int r = 0; r < 12; ++r) {
                usleep(3000);
                const size_t f = jit.ReclaimColdCacheNow();
                if (f > 0u) {
                    ++reclaims;
                    total_freed += f;
                }
                if (done_flags[0].load() && done_flags[1].load() &&
                    done_flags[2].load() && done_flags[3].load()) {
                    break;
                }
            }
            for (uint32_t c = 0; c < 4u; ++c) pthread_join(tids[c], nullptr);
            CHECK(reclaims >= 1u && total_freed > 0u, "JIT cold cache reclaim freed bytes (reclaims=%u freed=%zu)",
                  reclaims, total_freed);
            CHECK(jit.JitEpoch() >= 1u, "JIT epoch advanced after reclaim");
            for (uint32_t c = 0; c < 4u; ++c) {
                CHECK(args[c].halt == cpu::HaltReason::Svc && args[c].acc_out == kIters * 8ull,
                      "JIT reclaim core %u exact result (halt=%u acc=%llu want=%llu)",
                      c, static_cast<unsigned>(args[c].halt),
                      static_cast<unsigned long long>(args[c].acc_out),
                      static_cast<unsigned long long>(kIters * 8ull));
            }
            jit.Shutdown();
            munmap(raw, kMapSz);
        }
    }
    std::printf("  PASS\n");
}

static void TestFrameStatsCollector() {
    std::printf("[Test] FrameStatsCollector percentiles, top-5 spikes & ring wrap...\n");
    gpu::FrameStatsCollector fs{};
    // Empty dump must produce valid JSON with frames=0
    const std::string empty_json = fs.FormatJson();
    CHECK(empty_json.find("\"frames\":0") != std::string::npos, "empty frames=0");
    CHECK(empty_json.find("\"top5\":[]") != std::string::npos, "empty top5=[]");

    // Record 1000 frames: 988 at 16.67 ms, 10 at 20.00 ms, 1 at 35.00 ms, 1 huge spike at 42.50 ms
    for (uint32_t i = 0; i < 1000u; ++i) {
        gpu::FrameStatsSample s{};
        s.present_num = 100u + i;
        s.dt_ms = (i == 777u) ? 42.50f : ((i == 555u) ? 35.00f : ((i >= 990u) ? 20.00f : 16.67f));
        s.gc_ms = 8.0f;
        s.ps_ms = 5.0f;
        s.parse_ms = 4.0f;
        s.vb_ms = 0.5f;
        s.tex_ms = 2.0f;
        s.rec_ms = 1.5f;
        s.gpu_ms = 10.0f;
        s.overlap_eligible = true;
        s.overlap_active = ((i & 1u) == 0u);
        s.overlap_ms = s.overlap_active ? 1.0f : 0.0f;
        if (i == 777u) {
            s.faults = 14u;
            s.fault_ms = 6.25f;
            s.swap_reads = 3u;
            s.swap_read_ms = 4.10f;
            s.pso_compiles = 2u;
            s.pso_compile_ms = 12.00f;
            s.jit_compiles = 45u;
            s.jit_reclaims = 1u;
            s.spw_ms = 1.5f;
            s.spg_ms = 0.5f;
        }
        fs.Record(s);
    }
    const std::string j = fs.FormatJson();
    CHECK(fs.count == 1000u, "count=1000");
    CHECK(fs.drops == 12u, "drops=12 (got %u)", fs.drops);
    CHECK(fs.top5_count == 5u, "top5_count=5");
    CHECK(fs.top5[0].present_num == 877u && fs.top5[0].dt_ms == 42.50f, "top5[0] is 42.50ms spike");
    CHECK(fs.top5[1].present_num == 655u && fs.top5[1].dt_ms == 35.00f, "top5[1] is 35.00ms spike");
    CHECK(fs.top5[0].faults == 14u && fs.top5[0].swap_reads == 3u && fs.top5[0].pso_compiles == 2u,
          "top5[0] preserved spike counters");
    CHECK(j.find("\"frames\":1000") != std::string::npos, "json frames=1000");
    CHECK(j.find("\"p99_ms\":20.000") != std::string::npos, "json p99_ms=20.000");
    CHECK(j.find("\"p999_ms\":35.000") != std::string::npos, "json p999_ms=35.000");
    CHECK(j.find("\"max_ms\":42.500") != std::string::npos, "json max_ms=42.500");
    CHECK(j.find("\"overlap_pct\":50.00") != std::string::npos, "json overlap_pct=50.00");
    CHECK(j.find("\"syncpt_wait_ms\":2.00") != std::string::npos, "json syncpt_wait_ms=2.00");

    // Reset + wrap past 4096 entries
    fs.Reset();
    CHECK(fs.count == 0u && fs.drops == 0u && fs.top5_count == 0u, "Reset cleared state");
    for (uint32_t i = 0; i < 4200u; ++i) {
        gpu::FrameStatsSample s{};
        s.present_num = 2000u + i;
        s.dt_ms = 16.66f;
        fs.Record(s);
    }
    const std::string jw = fs.FormatJson();
    CHECK(jw.find("\"frames\":4200,\"ring_n\":4096") != std::string::npos, "ring wrap caps ring_n=4096");

    // Cold-cache hitch histogram (>33/>50/>100/>250ms) + compile_stall_ms + cold_compile JSON deltas
    fs.Reset();
    const auto before_def = shader::GetGlobalPsoCompileStats().async_deferred_draws;
    const auto before_done = shader::GetGlobalPsoCompileStats().async_completed_n;
    const float hitch_dts[] = {16.67f, 35.0f, 55.0f, 120.0f, 300.0f};
    for (uint32_t i = 0; i < 5u; ++i) {
        gpu::FrameStatsSample s{};
        s.present_num = 9000u + i;
        s.dt_ms = hitch_dts[i];
        s.pso_compile_ms = (i >= 1u) ? (hitch_dts[i] - 16.0f) : 0.0f;
        fs.Record(s);
    }
    shader::RecordAsyncDeferredDraw();
    shader::RecordAsyncDeferredDraw();
    shader::RecordAsyncCompletedPso();
    CHECK(fs.hitch_gt33 == 4u && fs.hitch_gt50 == 3u && fs.hitch_gt100 == 2u && fs.hitch_gt250 == 1u,
          "hitch histogram (%u,%u,%u,%u)", fs.hitch_gt33, fs.hitch_gt50, fs.hitch_gt100, fs.hitch_gt250);
    const std::string jh = fs.FormatJson();
    CHECK(jh.find("\"hitch_gt33\":4,\"hitch_gt50\":3,\"hitch_gt100\":2,\"hitch_gt250\":1") != std::string::npos,
          "json hitch histogram");
    CHECK(jh.find("\"async_deferred_draws\":2,\"async_completed_n\":1") != std::string::npos,
          "json cold_compile async deltas");
    CHECK(shader::GetGlobalPsoCompileStats().async_deferred_draws == before_def + 2u &&
          shader::GetGlobalPsoCompileStats().async_completed_n == before_done + 1u,
          "GlobalPsoTelemetry async counters incremented");
    std::printf("  PASS\n");
}

static void TestColdCacheInvariants() {
    std::printf("[TEST] Cold-Cache SPIR-V Set Rewrite & PendingAco Invariants...\n");
    // 1. RewriteSpirvDescriptorSet: OpDecorate <id> DescriptorSet 0 -> 1 preserves validity & bindings
    {
        std::vector<uint32_t> spv(std::begin(gpu::kTestVertSpv), std::end(gpu::kTestVertSpv));
        uint32_t ds_before = 0u, bind_before = 0u;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 71u && wc == 4u) {
                if (spv[i + 2u] == 34u && spv[i + 3u] == 0u) ++ds_before;
                if (spv[i + 2u] == 33u && spv[i + 3u] == 0u) ++bind_before;
            }
            i += wc;
        }
        CHECK(ds_before == 1u && bind_before == 1u, "kTestVertSpv has 1 DescriptorSet=0 and 1 Binding=0");
        shader::RewriteSpirvDescriptorSet(spv, 1u);
        uint32_t ds0_after = 0u, ds1_after = 0u, bind_after = 0u;
        i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 71u && wc == 4u) {
                if (spv[i + 2u] == 34u && spv[i + 3u] == 0u) ++ds0_after;
                if (spv[i + 2u] == 34u && spv[i + 3u] == 1u) ++ds1_after;
                if (spv[i + 2u] == 33u && spv[i + 3u] == 0u) ++bind_after;
            }
            i += wc;
        }
        CHECK(ds0_after == 0u && ds1_after == 1u && bind_after == 1u,
              "RewriteSpirvDescriptorSet rewrote only DescriptorSet 0->1");
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
        CHECK(tools.Validate(spv), "Rewritten SPIR-V passes spirv-val");
    }
    // 2. PendingAcoJob preserves is_swapchain flag for Layer 3B critical-pass protection
    {
        shader::PipelineCache pc;
        shader::PipelineCache::PendingAcoJob j{};
        j.kind = shader::PipelineCache::PendingAcoKind::Graphics;
        j.pipeline_id = 7u;
        j.is_swapchain = true;
        pc.EnqueuePendingAco(std::move(j));
        auto taken = pc.TakePendingAcoJobs();
        CHECK(taken.size() == 1u && taken[0].is_swapchain, "PendingAcoJob preserves is_swapchain");
    }
    // 3. Split-set non-GS VS+FS with sparse varyings (Generic0 + Generic2, skipping Generic1)
    //    must preserve Location 2 in BOTH VS output and FS input (guards against accidental
    //    geometry::Pack running on pre-translated non-GS FS IR) AND survive StageRamCache reuse.
    {
        struct Sm86Insn { uint32_t words[4]; };
        using Instruction = Sm86Insn;
        constexpr size_t kArenaSz = 0x20000000ull;
        void* fm_raw = mmap(nullptr, kArenaSz, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        CHECK(fm_raw != MAP_FAILED, "mmap sparse-varying test arena");
        if (fm_raw != MAP_FAILED) {
            auto* fm = static_cast<uint8_t*>(fm_raw);
            constexpr uint64_t kVsVa = 0x10000000ull;
            constexpr uint64_t kFsVa = 0x10001000ull;
            constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
            auto make_mov_f = [](uint32_t rd, uint32_t bits) -> Instruction {
                return Instruction{{0x00007802u | ((rd & 0xFFu) << 16), bits, 0x00000f00u, 0x000fe200u}};
            };
            auto make_ast = [](uint32_t addr, uint32_t reg, uint32_t comps) -> Instruction {
                return Instruction{{0xff007322u, (reg & 0xFFu) | ((addr & 0x3FFu) << 8),
                                    0x000000ffu | (((comps - 1u) & 3u) << 10), 0u}};
            };
            auto make_ipa = [](uint32_t rd, uint32_t addr) -> Instruction {
                return Instruction{{0x00007326u | ((rd & 0xFFu) << 16), 0x000000ffu,
                                    ((addr >> 2) & 0xFFu) | (7u << 17), 0u}};
            };

            // VS SPH (128B): sph_type=1, version=3, shader_type=1 (VertexB), omap Position + Generic0 + Generic2
            uint8_t vs_hdr[128]{};
            const uint32_t vs_c0 = 1u | (3u << 5) | (1u << 10);
            std::memcpy(vs_hdr + 0x00, &vs_c0, 4);
            vs_hdr[0x37] = 0xF0u; // omap_systemb position xyzw
            vs_hdr[0x38] = 0x0Fu; // omap_generic_vector[0] low nibble = Generic0 xyzw
            vs_hdr[0x39] = 0x0Fu; // omap_generic_vector[1] low nibble = Generic2 xyzw (Generic1 skipped!)
            std::memcpy(fm + kVsVa, vs_hdr, sizeof(vs_hdr));
            const Instruction vs_prog[] = {
                make_mov_f(0u, 0x3f800000u),
                make_mov_f(1u, 0x3f800000u),
                make_mov_f(2u, 0x3f800000u),
                make_mov_f(3u, 0x3f800000u),
                make_ast(0x70u, 0u, 4u), // Position
                make_ast(0x80u, 0u, 1u), // Generic0.x
                make_ast(0xA0u, 1u, 1u), // Generic2.x (skipping Generic1 = 0x90)
                kExit,
            };
            std::memcpy(fm + kVsVa + 128u, vs_prog, sizeof(vs_prog));

            // FS SPH (128B): sph_type=2, version=3, shader_type=5 (Fragment), imap Generic0 & Generic2, omap RT0 RGBA
            uint8_t fs_hdr[128]{};
            const uint32_t fs_c0 = 2u | (3u << 5) | (5u << 10);
            std::memcpy(fs_hdr + 0x00, &fs_c0, 4);
            fs_hdr[0x18 + 0u] = 0x55u; // imap_generic_vector[0] Perspective
            fs_hdr[0x18 + 2u] = 0x55u; // imap_generic_vector[2] Perspective (Generic1 unused!)
            const uint32_t fs_omap_target = 0xFu;
            std::memcpy(fs_hdr + 0x48, &fs_omap_target, 4);
            std::memcpy(fm + kFsVa, fs_hdr, sizeof(fs_hdr));
            const Instruction fs_prog[] = {
                make_ipa(0u, 0x80u), // R0 = Generic0.x (Location 0)
                make_ipa(1u, 0xA0u), // R1 = Generic2.x (Location 2)
                make_mov_f(2u, 0x3f800000u),
                make_mov_f(3u, 0x3f800000u),
                kExit,
            };
            std::memcpy(fm + kFsVa + 128u, fs_prog, sizeof(fs_prog));

            shader::ShaderEnvContext env{};
            env.fastmem_base = fm;
            env.translate_va = [](uint64_t gva, void*) -> uint64_t {
                return (gva >= 0x10000000ull && gva < 0x18000000ull) ? gva : 0ull;
            };
            env.split_descriptor_sets = true;
            shader::ClearStageRamCache();
            const auto pair1 = shader::CompileSwitch2GraphicsPairToSpirv(fm, kVsVa, kVsVa, kFsVa, kFsVa, &env);
            CHECK(pair1.ok, "Sparse-varying split-set VS+FS compile failed: %s", pair1.error);
            if (pair1.ok) {
                std::string vs_err, fs_err;
                CHECK(ValidateSpirv(pair1.vs_spirv, &vs_err), "Sparse-varying VS SPIR-V invalid: %s", vs_err.c_str());
                CHECK(ValidateSpirv(pair1.fs_spirv, &fs_err), "Sparse-varying FS SPIR-V invalid: %s", fs_err.c_str());
                auto collect_var_locations = [](const std::vector<uint32_t>& spv, uint32_t storage_cls) {
                    std::unordered_map<uint32_t, uint32_t> var_sc;
                    std::vector<uint32_t> locs;
                    size_t i = 5u;
                    while (i < spv.size()) {
                        const uint32_t wc = spv[i] >> 16;
                        const uint32_t op = spv[i] & 0xFFFFu;
                        if (wc == 0u || i + wc > spv.size()) break;
                        if (op == 59u && wc >= 4u) var_sc[spv[i + 2u]] = spv[i + 3u]; // OpVariable
                        i += wc;
                    }
                    i = 5u;
                    while (i < spv.size()) {
                        const uint32_t wc = spv[i] >> 16;
                        const uint32_t op = spv[i] & 0xFFFFu;
                        if (wc == 0u || i + wc > spv.size()) break;
                        if (op == 71u && wc == 4u && spv[i + 2u] == 30u) { // OpDecorate Location
                            auto it = var_sc.find(spv[i + 1u]);
                            if (it != var_sc.end() && it->second == storage_cls) locs.push_back(spv[i + 3u]);
                        }
                        i += wc;
                    }
                    std::sort(locs.begin(), locs.end());
                    return locs;
                };
                // StorageClass Input = 1, Output = 3
                const auto vs_out_locs = collect_var_locations(pair1.vs_spirv, 3u);
                const auto fs_in_locs = collect_var_locations(pair1.fs_spirv, 1u);
                const bool vs_has_loc2 = std::binary_search(vs_out_locs.begin(), vs_out_locs.end(), 2u);
                const bool fs_has_loc2 = std::binary_search(fs_in_locs.begin(), fs_in_locs.end(), 2u);
                const bool fs_has_loc1 = std::binary_search(fs_in_locs.begin(), fs_in_locs.end(), 1u);
                CHECK(vs_has_loc2 && fs_has_loc2 && !fs_has_loc1,
                      "Non-GS split-set FS must preserve Location 2 (not pack to Location 1): vs_has2=%d fs_has2=%d fs_has1=%d",
                      vs_has_loc2, fs_has_loc2, fs_has_loc1);
                // Compile a second time to exercise StageRamCache hit + ClearStageRamCache
                const auto pair2 = shader::CompileSwitch2GraphicsPairToSpirv(fm, kVsVa, kVsVa, kFsVa, kFsVa, &env);
                CHECK(pair2.ok && pair2.vs_spirv == pair1.vs_spirv && pair2.fs_spirv == pair1.fs_spirv,
                      "StageRamCache hit returned identical VS+FS SPIR-V");
                shader::ClearStageRamCache();
            }
            munmap(fm_raw, kArenaSz);
        }
    }
    std::printf("  PASS\n");
}

void TestWave4And5PerformanceInvariants() {
    std::printf("[TEST] Wave 4/5 Performance & Pipeline Invariants...\n");

    // 1. DeswizzleBlockLinearAlignedTiles multi-worker tile-range parity vs DeswizzleBlockLinearAligned
    {
        struct Case { uint32_t wb; uint32_t hb; uint32_t bpb; uint32_t bh; uint32_t gx_ov; bool maxwell; };
        const Case cases[] = {
            {64u, 64u, 4u, 1u, 0u, false},
            {143u, 382u, 16u, 4u, 0u, false}, // 1144x3056 ASTC/BCn-like non-pow2 tile geometry
            {96u, 72u, 8u, 2u, 16u, false},
            {48u, 40u, 16u, 8u, 0u, true},
        };
        for (const auto& c : cases) {
            const uint32_t min_gx = (c.wb * c.bpb + 63u) / 64u;
            const uint32_t gx = (c.gx_ov > min_gx) ? c.gx_ov : min_gx;
            const uint32_t bh_eff = c.bh > 0u ? c.bh : 1u;
            const uint32_t gobs_y = (c.hb + 7u) / 8u;
            const uint32_t by = (gobs_y + bh_eff - 1u) / bh_eff;
            const size_t src_sz = static_cast<size_t>(gx) * by * bh_eff * 512u;
            const size_t dst_sz = static_cast<size_t>(c.wb) * c.hb * c.bpb;
            std::vector<uint8_t> src(src_sz);
            for (size_t i = 0; i < src_sz; ++i) src[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 7));
            std::vector<uint8_t> ref_dst(dst_sz, 0xCCu);
            std::vector<uint8_t> par_dst(dst_sz, 0xCCu);
            gpu::DeswizzleBlockLinearAligned(ref_dst.data(), src.data(), c.wb, c.hb, c.bpb, c.bh, c.gx_ov, c.maxwell);
            const uint32_t tiles = gpu::BlockLinearTileCount(c.wb, c.hb, c.bpb, c.bh);
            CHECK(tiles == by * min_gx && tiles > 0u, "BlockLinearTileCount matches by*min_gx");
            for (uint32_t w = 0; w < 4u; ++w) {
                const uint32_t t0 = (tiles * w) / 4u;
                const uint32_t t1 = (tiles * (w + 1u)) / 4u;
                gpu::DeswizzleBlockLinearAlignedTiles(par_dst.data(), src.data(), c.wb, c.hb, c.bpb,
                                                      c.bh, c.gx_ov, t0, t1, c.maxwell);
            }
            CHECK(ref_dst == par_dst,
                  "DeswizzleBlockLinearAlignedTiles 4-slice parity failed (%ux%u bpb=%u bh=%u)",
                  c.wb, c.hb, c.bpb, c.bh);
        }
    }

    // Compile order is independent of completion order. Reordering cannot
    // duplicate an input, lose a compiled job or change identity on retry.
    {
        using Job = shader::PipelineCache::PendingAcoJob;
        using Kind = shader::PipelineCache::PendingAcoKind;
        shader::PipelineCache queue;
        std::vector<std::pair<size_t, uint32_t>> reference;
        for (uint32_t i = 0; i < 512; ++i) {
            Job job{};
            job.pipeline_id = i + 1;
            job.vs_gpu_va = 123u + i;
            const size_t words = 1u + (i * 9137u) % 43u;
            size_t weight = words;
            if (i % 3u == 0) {
                job.kind = Kind::Graphics;
                job.gfx_pair.tcs_spirv.resize(words, i);
            } else if (i % 3u == 1) {
                job.kind = Kind::Compute;
                job.cs_out.uses_hmma = i & 1u;
                if (job.cs_out.uses_hmma) weight *= 2;
                job.cs_out.spirv.resize(words, i);
            } else {
                job.kind = Kind::Mesh;
                job.mesh_bundle.dist_cs_spirv.resize(words, i);
            }
            queue.EnqueuePendingAco(std::move(job));
            reference.push_back({weight, i + 1});
        }
        std::stable_sort(reference.begin(), reference.end(),
                         [](auto a, auto b) { return a.first > b.first; });
        constexpr auto mib = 1ull << 20;
        CHECK(gpu::ForegroundCompilerLimit(4u, 100 * mib, 64 * mib) == 1u, "Small free pool");
        CHECK(gpu::ForegroundCompilerLimit(4u, 600 * mib, 8 * mib) == 1u, "Fragmentation");
        CHECK(gpu::ForegroundCompilerLimit(4u, 300 * mib, 128 * mib) == 2u, "Reserve");
        CHECK(gpu::ForegroundCompilerLimit(4u, 512 * mib, 64 * mib) == 4u, "Balanced");
        CHECK(!gpu::SeparateCompilerPeak(0, 0, 0), "no builds");
        CHECK(!gpu::SeparateCompilerPeak(2, 3200 * mib, 1300 * mib), "small warm batch overlaps");
        CHECK(!gpu::SeparateCompilerPeak(256, 6500 * mib, 3600 * mib), "unconstrained burst");
        CHECK(gpu::SeparateCompilerPeak(160, 3000 * mib, 1200 * mib), "cold load peak");
        CHECK(gpu::SeparateCompilerPeak(2, 512 * mib, mib), "fragmented image pool");
        CHECK(gpu::SeparateCompilerPeak(1, 300 * mib, 180 * mib), "low reserve");
        auto& early = queue.EarlyAcoQueue();
        const auto* base = early.data();
        gpu::SortAcoJobs(early);
        gpu::SortAcoJobs(early);
        for (size_t i = 0; i < early.size(); ++i) {
            const auto id = reference[i].second;
            const auto& j = early[i];
            CHECK(j.pipeline_id == id && j.vs_gpu_va == 122u + id &&
                  gpu::AcoWorkWords(j) == reference[i].first, "Stable priority and retained input");
        }
        early.erase(early.begin(), early.begin() + 8);
        auto tail = queue.TakePendingAcoJobs();
        CHECK(tail.data() == base && tail.size() == 504, "Early dispatch reuses pending job storage");
        for (size_t i = 0; i < tail.size(); ++i) {
            auto& job = tail[i];
            job.ReleaseCompiledInputs();
            CHECK(gpu::AcoWorkWords(job) == 0 && job.pipeline_id == reference[i + 8].second,
                  "Input release retains publication identity");
        }
    }

    // 2. Two-Stage Cold PSO Split queue & CommitPendingAco OOM/out-of-range safety
    {
        shader::PipelineCache pc;
        CHECK(!pc.HasPendingAco() && pc.PendingAcoCount() == 0u, "PipelineCache starts with 0 pending ACO jobs");
        shader::PipelineCache::PendingAcoJob j1{};
        j1.kind = shader::PipelineCache::PendingAcoKind::Graphics;
        j1.pipeline_id = 1u;
        j1.vs_gpu_va = 0x10000000ull;
        shader::PipelineCache::PendingAcoJob j2{};
        j2.kind = shader::PipelineCache::PendingAcoKind::Compute;
        j2.pipeline_id = 2u;
        j2.vs_gpu_va = 0x20000000ull;
        pc.EnqueuePendingAco(std::move(j1));
        pc.EnqueuePendingAco(std::move(j2));
        CHECK(pc.HasPendingAco() && pc.PendingAcoCount() == 2u, "EnqueuePendingAco queued 2 jobs");
        auto taken = pc.TakePendingAcoJobs();
        CHECK(taken.size() == 2u && !pc.HasPendingAco(), "TakePendingAcoJobs drains queue");
        CHECK(taken[0].kind == shader::PipelineCache::PendingAcoKind::Graphics &&
              taken[1].kind == shader::PipelineCache::PendingAcoKind::Compute,
              "TakePendingAcoJobs preserves FIFO order and kind");
    }

    // 2b. PipelineIndex::FailPermanent suppresses retries across frames until RemoveIf clears the key
    {
        gpu::PipelineIndex pi;
        pi.Reset();
        const gpu::PipelineIndex::Key k{0x1000ull, 0x2000ull, 0x3000ull};
        const auto l0 = pi.Begin(k, 10ull);
        CHECK(l0.compile && l0.pipeline == 0u, "PipelineIndex initial Begin compiles");
        pi.FailPermanent(l0.index);
        CHECK(!pi.Begin(k, 11ull).compile && !pi.Begin(k, 100000ull).compile,
              "PipelineIndex FailPermanent suppresses retries across frames");
        const uint32_t removed = pi.RemoveIf([](const gpu::PipelineIndex::Key& ek, uint32_t) {
            return ek.vs == 0x1000ull;
        });
        CHECK(removed == 1u && pi.Begin(k, 100001ull).compile,
              "PipelineIndex RemoveIf clears FailPermanent entry");
    }


    // 3. ImageRegistry::Find: 1-layer RT must not shadow 8-layer 2D_ARRAY or mismatched BPP
    {
        using namespace mariachii::gpu;
        ImageRegistry reg;
        reg.Clear();
        reg.AddRt(1u, 0x80000000ull, 1024u, 1024u, VK_FORMAT_R16_UNORM, 100ull, false, false, false, false, false);
        reg.AddVol(0u, 0x80000000ull, 1024u, 1024u, 1u, 8u, 4u, 5u, 0x2A8000ull, 0x200000ull,
                   VK_FORMAT_R16_UNORM, 100ull, false, false, 0x0Fu);
        reg.Finalize();
        SurfaceQuery q{};
        q.gpu_va = 0x80000000ull;
        q.width = 1024u;
        q.height = 1024u;
        q.depth = 8u;
        q.tex_type = 5u; // 2D_ARRAY
        q.want_vk_fmt = VK_FORMAT_R16_UNORM;
        const SurfaceMatch m = reg.Find(q);
        CHECK(m.matched && m.kind == SurfaceKind::Vol && m.slot == 0u,
              "8-layer 2D_ARRAY lookup must match Vol slot, not 1-layer Rt");
        // Mismatched BPP query (RGBA32F=16B vs R16_UNORM=2B) must reject
        SurfaceQuery qb{};
        qb.gpu_va = 0x80000000ull;
        qb.width = 1024u;
        qb.height = 1024u;
        qb.depth = 1u;
        qb.tex_type = 1u;
        qb.want_vk_fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
        CHECK(!reg.Find(qb).matched, "Mismatched BPP RT lookup must not falsely match");
    }

    // 4. Mme64Jit dynamic register compare-before-dirty (unchanged write must NOT re-dirty state_dirty_mask)
    {
        gpu::Mme64Interpreter interp;
        gpu::Mme64Jit jit;
        CHECK(jit.Init(512 * 1024), "Mme64Jit::Init for compare-before-dirty test");
        uint32_t le_words[6]{};
        // insn 0 (end=true): r1 = Load0(28) + Zero(0), emit method=Alu0(1) (dynamic R12), data=None(0)
        // insn 1 (delay):    r2 = Load1(29) + Zero(0), emit method=None(0 -> R12), data=Alu0(1)
        gpu::Mme64Interpreter::EncodeInsn(le_words + 0, true, 0, 1, 28, 0, 0u, 1, 0);
        gpu::Mme64Interpreter::EncodeInsn(le_words + 3, false, 0, 2, 29, 0, 0u, 0, 1);
        uint32_t be_words[6]{le_words[2], le_words[1], le_words[0], le_words[5], le_words[4], le_words[3]};
        uint32_t positions[16]{};
        for (auto& p : positions) p = 0xFFFFu;
        positions[3] = 0u;
        uint32_t regs[0x1000]{};
        uint8_t fast_action[0x1000]{};
        uint16_t fast_dirty[0x1000]{};
        fast_dirty[0x200] = 0x0040u;
        jit.SetFastActionTable(fast_action, 0x1000u);
        jit.SetFastDirtyTable(fast_dirty);
        interp.AttachJit(&jit);
        CHECK(interp.LoadSharedMacroBank(be_words, 6u, positions, 16u) == 1u, "LoadSharedMacroBank compare-before-dirty");
        auto fn = jit.GetSlot(3u);
        CHECK(fn != nullptr, "Mme64Jit compiled dynamic-method slot 3");
        if (fn != nullptr) {
            gpu::Mme64JitCtx ctx{};
            ctx.fast_regs = regs;
            ctx.fast_action = fast_action;
            ctx.fast_dirty = fast_dirty;
            ctx.fast_reg_count = 0x1000u;
            ctx.step_budget = 64u;
            ctx.read_fn = [](uint32_t m, void* u) -> uint32_t {
                return static_cast<uint32_t*>(u)[m & 0xFFFu];
            };
            ctx.emit_fn = [](uint32_t m, uint32_t v, void* u) {
                static_cast<uint32_t*>(u)[m & 0xFFFu] = v;
            };
            ctx.user = regs;
            const uint32_t params[2] = {0x200u, 0x12345678u};
            ctx.params = params;
            ctx.param_count = 2u;
            ctx.param_pos = 0u;
            // First write: 0 -> 0x12345678 MUST store and set state_dirty_mask bit 0x40
            fn(&ctx, params, 2u);
            CHECK(regs[0x200] == 0x12345678u, "dynamic write stored value");
            CHECK((ctx.state_dirty_mask & 0x0040u) == 0x0040u, "changed dynamic write dirtied mask");
            // Second identical write: 0x12345678 -> 0x12345678 MUST NOT falsely re-dirty state_dirty_mask!
            ctx.param_pos = 0u;
            ctx.end_next = 0u;
            ctx.stopped = 0u;
            ctx.step_budget = 64u;
            ctx.state_dirty_mask = 0u;
            fn(&ctx, params, 2u);
            CHECK(ctx.state_dirty_mask == 0u, "unchanged dynamic write skipped false dirtying");
        }
    }

    // 5. AdaptiveStaleController camera-spin thrash guard + steady quiet recovery (300f floor)
    {
        gpu::TextureCache::AdaptiveStaleController ctrl{};
        ctrl.OnFrameEnd(1u, 6u);
        CHECK(ctrl.stale_age == 420u, "burst >=6/f raises stale_age from 300f to 420f");
        // Drain moving window past 64 frames, then 2*90 quiet frames drops 420 -> 300
        for (uint32_t f = 2u; f <= 250u; ++f) ctrl.OnFrameEnd(f, 0u);
        CHECK(ctrl.stale_age == 300u, "quiet frames recover stale_age back to 300f floor (got %u)", ctrl.stale_age);
    }

    // 6. A64Jit SP (rn==31) dirty-page skip on STLR / STLUR + reg-offset SIMD stores
    {
        constexpr uint64_t kCodeVa = 0x08000000ull;
        constexpr size_t kMemSz = 4u << 20;
        void* raw = mmap(nullptr, kMemSz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(raw != MAP_FAILED && raw != nullptr, "mmap for SP dirty-skip test");
        if (raw != MAP_FAILED && raw != nullptr) {
            uint8_t* fastmem = static_cast<uint8_t*>(raw) - kCodeVa;
            std::vector<uint8_t> dp(cpu::kDirtyPageEntries, 0u);
            cpu::A64Jit jit;
            CHECK(jit.Init(fastmem, 4u << 20), "A64Jit::Init for SP dirty-skip test");
            jit.SetDirtyPageTable(dp.data());
            // Code at kCodeVa:
            //   stlr x2, [sp]          (0xC89FFE00 | (31<<5) | 2 = 0xC89FFFE2)
            //   stlr x2, [x0]          (0xC89FFE00 | (0<<5)  | 2 = 0xC89FFC02)
            //   str  s1, [sp, x1]      (0xBC206800 | (1<<16) | (31<<5) | 1 = 0xBC216BE1)
            //   str  s1, [x3, x1]      (0xBC206800 | (1<<16) | (3<<5)  | 1 = 0xBC216861)
            //   svc  #0                (0xD4000001)
            const uint32_t code[] = {
                0xC89FFFE2u, // stlr x2, [sp]
                0xC89FFC02u, // stlr x2, [x0]
                0xBC216BE1u, // str s1, [sp, x1]
                0xBC216861u, // str s1, [x3, x1]
                0xD4000001u, // svc #0
            };
            std::memcpy(fastmem + kCodeVa, code, sizeof(code));
            cpu::CpuState st{};
            jit.InitState(st, /*core_id=*/0u, kCodeVa, kCodeVa + 0x10000ull);
            st.dirty_pages = dp.data();
            st.x[0] = kCodeVa + 0x20000ull; // page 2 (non-SP STLR)
            st.x[3] = kCodeVa + 0x30000ull; // page 3 (non-SP SIMD reg-off)
            st.x[1] = 0x10ull;
            st.x[2] = 0xCAFEBABE11223344ull;
            st.v[1][0] = 0x3F800000ull;
            const auto hr = jit.RunUntilHalt(st);
            CHECK(hr == cpu::HaltReason::Svc, "SP dirty-skip block exited via SVC");
            uint64_t v_sp = 0, v_x0 = 0;
            uint32_t f_sp = 0, f_x3 = 0;
            std::memcpy(&v_sp, fastmem + st.sp, 8);
            std::memcpy(&v_x0, fastmem + st.x[0], 8);
            std::memcpy(&f_sp, fastmem + st.sp + 0x10ull, 4);
            std::memcpy(&f_x3, fastmem + st.x[3] + 0x10ull, 4);
            CHECK(v_sp == 0xCAFEBABE11223344ull && v_x0 == 0xCAFEBABE11223344ull, "STLR wrote both SP and X0");
            CHECK(f_sp == 0x3F800000u && f_x3 == 0x3F800000u, "SIMD reg-off STR wrote both SP and X3");
            const uint64_t p_sp = (st.sp >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            const uint64_t p_x0 = (st.x[0] >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            const uint64_t p_x3 = (st.x[3] >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            CHECK(dp[p_sp] == 0u, "SP-based STLR and SIMD reg-off STR skipped dirty_pages mark");
            CHECK(dp[p_x0] == 1u && dp[p_x3] == 1u, "Non-SP STLR and SIMD reg-off STR marked dirty_pages");

            // Writeback pre/post-indexed STP & STR dirty-page coalescing across a 4 KiB page boundary
            std::fill(dp.begin(), dp.end(), 0u);
            const uint64_t kWbCodeVa = kCodeVa + 0x1000ull;
            const uint32_t wb_code[] = {
                0xA8811404u, // stp x4, x5, [x0], #16
                0xA8811404u, // stp x4, x5, [x0], #16
                0xA8811404u, // stp x4, x5, [x0], #16
                0xA8811404u, // stp x4, x5, [x0], #16
                0xF8008C64u, // str x4, [x3, #8]!
                0xF8008C64u, // str x4, [x3, #8]!
                0xF8008C64u, // str x4, [x3, #8]!
                0xD4000001u, // svc #0
            };
            std::memcpy(fastmem + kWbCodeVa, wb_code, sizeof(wb_code));
            cpu::CpuState wst{};
            jit.InitState(wst, /*core_id=*/0u, kWbCodeVa, kCodeVa + 0x10000ull);
            wst.dirty_pages = dp.data();
            const uint64_t x0_base = kCodeVa + 0x40000ull - 24ull; // straddles 0x40000 boundary
            const uint64_t x3_base = kCodeVa + 0x60000ull - 16ull; // pre-index +8,+16,+24 straddles 0x60000
            wst.x[0] = x0_base;
            wst.x[3] = x3_base;
            wst.x[4] = 0x1122334455667788ull;
            wst.x[5] = 0x99AABBCCDDEEFF00ull;
            const auto whr = jit.RunUntilHalt(wst);
            CHECK(whr == cpu::HaltReason::Svc, "writeback coalescing block exited via SVC");
            CHECK(wst.x[0] == x0_base + 64ull && wst.x[3] == x3_base + 24ull, "writeback updated base regs");
            const uint64_t p_x0_lo = (x0_base >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            const uint64_t p_x0_hi = ((x0_base + 63ull) >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            const uint64_t p_x3_lo = ((x3_base + 8ull) >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            const uint64_t p_x3_hi = ((x3_base + 24ull) >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            CHECK(p_x0_lo != p_x0_hi && dp[p_x0_lo] == 1u && dp[p_x0_hi] == 1u,
                  "Post-indexed STP coalescing marked both sides of page boundary");
            CHECK(p_x3_lo != p_x3_hi && dp[p_x3_lo] == 1u && dp[p_x3_hi] == 1u,
                  "Pre-indexed STR coalescing marked both sides of page boundary");
            jit.Shutdown();
            munmap(raw, kMemSz);
        }
    }

    std::printf("  PASS\n");
}

void TestAdaptiveFrameGen() {
    std::printf("[TEST] Adaptive Frame Generation (Config, Pure Adaptive Scheduler, LSFG 4 Loader + DXBC->SPIR-V)...\n");

    // Legacy profiles must lose the retired settings on save, without losing adjacent options.
    for (const char* mode : {"1", "2", "MihawkGen", "lsfg4", "invalid"}) {
        char path[] = "/tmp/mariachii-retired-options-XXXXXX";
        const int fd = mkstemp(path);
        CHECK(fd >= 0, "temporary profile");
        if (fd < 0) continue;
        dprintf(fd, "vsync_locked_60=0\nframe_gen_mode=%s\nframe_gen_target_fps=144\nclock24=1\n", mode);
        close(fd);
        ui::MariachiiConfig cfg{};
        CHECK(cfg.Load(path) && !cfg.vsync_locked_60 && cfg.clock24, "legacy profile %s", mode);
        CHECK(cfg.Save(path), "save migrated profile %s", mode);
        FILE* saved = std::fopen(path, "r");
        CHECK(saved, "read migrated profile");
        if (saved) {
            char line[256];
            while (std::fgets(line, sizeof(line), saved))
                CHECK(std::strncmp(line, "frame_gen_", 10) != 0, "retired option retained for %s", mode);
            std::fclose(saved);
        }
        std::remove(path);
    }

    // 2. Pure Adaptive Frame Generation Scheduler math (timestamps, fractional t in (0,1), NO x2/x3 multipliers).
    {
        // 2a. 60 FPS source -> 120 FPS target on 120 Hz display: 1 generated (t ~ 0.50) + 1 real per interval.
        gpu::AdaptiveFrameGenScheduler sched;
        gpu::AdaptiveFrameGenScheduler::Config cfg{};
        cfg.enabled = true;
        cfg.target_fps = 120u;
        cfg.display_refresh_mhz = 120000u;
        cfg.cap_to_display = true;
        sched.Configure(cfg);
        CHECK(sched.EffectiveTargetMilliHz() == 120000u && sched.WantsHighRefreshOutput(),
              "120 target on 120 Hz display must run at 120 Hz");

        const uint64_t step60 = 1000000000ull / 60ull; // 16.6667 ms
        uint64_t t_ns = 1000000000ull;
        const auto p0 = sched.OnRealFrame(t_ns);
        using SlotKind = gpu::AdaptiveFrameGenScheduler::SlotKind;
        CHECK(p0.slot_count == 1u && p0.slots[0].kind == SlotKind::PassthroughCurr && p0.slots[0].t == 1.0f,
              "first frame must be passthrough (no history yet)");

        uint32_t gen_count_60 = 0u;
        for (int f = 1; f <= 30; ++f) {
            t_ns += step60;
            const auto plan = sched.OnRealFrame(t_ns);
            CHECK(plan.slot_count == 2u, "60->120 frame %d expected 2 slots (got %u)", f, plan.slot_count);
            CHECK(plan.slots[0].kind == SlotKind::Generated && std::fabs(plan.slots[0].t - 0.5f) < 0.03f,
                  "60->120 slot 0 expected t~0.50 (got %.3f)", plan.slots[0].t);
            CHECK(plan.slots[1].kind == SlotKind::PassthroughCurr && plan.slots[1].t == 1.0f,
                  "60->120 slot 1 expected real frame");
            gen_count_60 += plan.generated_count;
        }
        CHECK(gen_count_60 == 30u, "60->120 over 30 frames expected 30 generated frames (got %u)", gen_count_60);
        const auto tel60 = sched.GetTelemetry();
        CHECK(tel60.output_fps > 115.0f && tel60.output_fps < 125.0f,
              "60->120 output FPS should be ~120 (got %.1f)", tel60.output_fps);

        // 2b. Non-integer 48 FPS source -> 120 FPS target (2.5x adaptive ratio! Proves NO fixed x2/x3 logic).
        sched.Reset();
        const uint64_t step48 = 1000000000ull / 48ull; // 20.8333 ms (2.5x of 8.3333 ms)
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        std::vector<float> all_ts;
        uint32_t total_slots_48 = 0u;
        for (int f = 1; f <= 20; ++f) {
            t_ns += step48;
            const auto plan = sched.OnRealFrame(t_ns);
            total_slots_48 += plan.slot_count;
            for (uint32_t s = 0; s < plan.slot_count; ++s) {
                CHECK(plan.slots[s].t > 0.0f && plan.slots[s].t <= 1.0f,
                      "adaptive t must lie in (0, 1] (got %.4f)", plan.slots[s].t);
                if (s > 0) {
                    CHECK(plan.slots[s].t > plan.slots[s - 1].t,
                          "adaptive t must be strictly increasing within frame interval");
                }
                all_ts.push_back(plan.slots[s].t);
            }
        }
        // Over 20 intervals at 48 Hz (416.67 ms), 120 Hz target should produce exactly 50 presentation slots!
        CHECK(total_slots_48 == 50u,
              "48->120 adaptive pacing over 20 frames must emit 50 total slots (2.5x), got %u",
              total_slots_48);
        // Verify fractional non-half t values (~0.4, ~0.8, ~0.2, ~0.6) actually appeared!
        bool saw_frac_04 = false, saw_frac_08 = false, saw_frac_02 = false, saw_frac_06 = false;
        for (float tv : all_ts) {
            if (std::fabs(tv - 0.4f) < 0.04f) saw_frac_04 = true;
            if (std::fabs(tv - 0.8f) < 0.04f) saw_frac_08 = true;
            if (std::fabs(tv - 0.2f) < 0.04f) saw_frac_02 = true;
            if (std::fabs(tv - 0.6f) < 0.04f) saw_frac_06 = true;
        }
        CHECK(saw_frac_04 && saw_frac_08 && saw_frac_02 && saw_frac_06,
              "48->120 adaptive scheduler must produce fractional t={0.4, 0.8, 0.2, 0.6} (not fixed x2)");

        // 2c. Variable / jittering source FPS (38..57 FPS) -> steady ~120 FPS output.
        sched.Reset();
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        const uint64_t jitter_dt[8] = {
            26315789ull, 17543860ull, 22222222ull, 18518518ull,
            25000000ull, 19230769ull, 21739130ull, 17857143ull
        };
        uint64_t total_dt_ns = 0u;
        uint32_t total_jitter_slots = 0u;
        for (int f = 0; f < 40; ++f) {
            const uint64_t dt = jitter_dt[f & 7];
            t_ns += dt;
            total_dt_ns += dt;
            const auto plan = sched.OnRealFrame(t_ns);
            total_jitter_slots += plan.slot_count;
            CHECK(plan.slot_count >= 1u && plan.slot_count <= gpu::AdaptiveFrameGenScheduler::kMaxPlanSlots,
                  "jitter slot count out of bounds");
        }
        const double avg_out_fps = static_cast<double>(total_jitter_slots) * 1e9 / static_cast<double>(total_dt_ns);
        CHECK(avg_out_fps > 116.0 && avg_out_fps < 124.0,
              "variable source FPS -> 120 target should average ~120 FPS (got %.2f)", avg_out_fps);

        // 2d. Display refresh fallback: 120 FPS target on a 60 Hz display caps to 60 Hz.
        cfg.target_fps = 120u;
        cfg.display_refresh_mhz = 60000u;
        cfg.cap_to_display = true;
        sched.Configure(cfg);
        CHECK(sched.EffectiveTargetMilliHz() == 60000u && !sched.WantsHighRefreshOutput(),
              "120 target on 60 Hz display must cap to 60 Hz");

        // 60 FPS source on 60 Hz display -> zero generated frames (clean passthrough).
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        uint32_t gen_at_cap = 0u;
        for (int f = 1; f <= 15; ++f) {
            t_ns += step60;
            gen_at_cap += sched.OnRealFrame(t_ns).generated_count;
        }
        CHECK(gen_at_cap == 0u, "60 FPS source at 60 Hz cap must emit 0 generated frames (got %u)", gen_at_cap);

        // 30 FPS source on 60 Hz display -> still adaptively lifts to 60 FPS (1 generated t=0.5 per frame)!
        sched.Reset();
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        const uint64_t step30 = 1000000000ull / 30ull;
        uint32_t gen_30_to_60 = 0u;
        for (int f = 1; f <= 15; ++f) {
            t_ns += step30;
            const auto plan = sched.OnRealFrame(t_ns);
            gen_30_to_60 += plan.generated_count;
            CHECK(plan.slot_count == 2u && plan.slots[0].kind == SlotKind::Generated &&
                      std::fabs(plan.slots[0].t - 0.5f) < 0.03f,
                  "30->60 on 60 Hz display should synthesize t=0.50");
        }
        CHECK(gen_30_to_60 == 15u, "30->60 expected 15 generated frames (got %u)", gen_30_to_60);

        // 2e. Discontinuity (>200 ms stall/scene load) must reset history cleanly with 0 generated frames.
        const uint64_t disc_before = sched.GetTelemetry().discontinuities;
        const auto p_disc = sched.OnRealFrame(t_ns + 350000000ull);
        CHECK(p_disc.passthrough_only && p_disc.generated_count == 0u && p_disc.slot_count == 1u &&
                  sched.GetTelemetry().discontinuities == disc_before + 1u,
              "350 ms gap must trigger discontinuity passthrough");

        // 2f. Disabled scheduler -> always passthrough.
        cfg.enabled = false;
        sched.Configure(cfg);
        const auto p_off = sched.OnRealFrame(t_ns + 366000000ull);
        CHECK(p_off.slot_count == 1u && p_off.slots[0].kind == SlotKind::PassthroughCurr &&
                  p_off.generated_count == 0u,
              "disabled scheduler must pass through untouched");

        // 2g. GPU-headroom dynamic cap (max_gen_override):
        //  - override=0 -> clean passthrough (heavy 60 FPS title with no GPU headroom).
        //  - override=1 on 30 FPS source @ 120 Hz target -> evenly paced t=0.50 @ +0ms,
        //    real @ +16.67ms (60 FPS) instead of 3x burst or bunched t=0.25.
        cfg.enabled = true;
        cfg.target_fps = 120u;
        cfg.display_refresh_mhz = 120000u;
        cfg.max_generated_per_pair = 3u;
        sched.Configure(cfg);
        sched.Reset();
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        t_ns += step60;
        const auto p_cap0 = sched.OnRealFrame(t_ns, 0u);
        CHECK(p_cap0.passthrough_only && p_cap0.slot_count == 1u && p_cap0.generated_count == 0u,
              "max_gen_override=0 must emit clean passthrough");
        sched.Reset();
        t_ns = 2000000000ull;
        sched.OnRealFrame(t_ns);
        for (int f = 1; f <= 8; ++f) {
            t_ns += step30;
            const auto p_cap1 = sched.OnRealFrame(t_ns, 1u);
            CHECK(p_cap1.slot_count == 2u && p_cap1.generated_count == 1u &&
                      p_cap1.slots[0].kind == SlotKind::Generated &&
                      std::fabs(p_cap1.slots[0].t - 0.5f) < 0.02f &&
                      p_cap1.slots[1].kind == SlotKind::PassthroughCurr &&
                      p_cap1.target_period_ns >= 16000000ull &&
                      p_cap1.target_period_ns <= 17000000ull,
                  "30 FPS capped to max_gen_override=1 must pace evenly at ~16.67 ms (t=0.50)");
        }
    }

    // 3. LSFG 4 User DLL Loader + SM 5.0 DXBC -> SPIR-V 1.5 Translator + spirv-val verification.
    {
        char tmp_dir[96];
        std::snprintf(tmp_dir, sizeof(tmp_dir), "/tmp/mariachii_%ld_lsfg4", static_cast<long>(getpid()));
        const std::string missing_path = std::string(tmp_dir) + "_missing.dll";
        const std::string bad_path = std::string(tmp_dir) + "_bad.dll";
        const std::string v3_path = std::string(tmp_dir) + "_v3.dll";
        const std::string partial_path = std::string(tmp_dir) + "_partial.dll";
        const std::string valid_path = std::string(tmp_dir) + "_v4.dll";

        // 3a. Missing file
        const auto probe_missing = gpu::InspectLsfg4DllFile(missing_path);
        CHECK(probe_missing.status == gpu::Lsfg4Status::Missing && !probe_missing.IsReady(),
              "missing DLL must report Lsfg4Status::Missing");

        // 3b. Invalid/corrupt non-PE file
        if (FILE* f = std::fopen(bad_path.c_str(), "wb")) {
            const char junk[] = "NOT_A_PE_FILE_1234567890";
            std::fwrite(junk, 1, sizeof(junk), f);
            std::fclose(f);
        }
        const auto probe_bad = gpu::InspectLsfg4DllFile(bad_path);
        CHECK(probe_bad.status == gpu::Lsfg4Status::InvalidPe && !probe_bad.IsReady(),
              "non-PE file must report Lsfg4Status::InvalidPe");

        // Helper: build a valid minimal SM 5.0 DXBC compute shader (cs_5_0) containing
        // cb0, t0, s0, u0, vThreadID, sample_indexable, mad, store_uav_typed, ret.
        auto make_synthetic_cs5_dxbc = []() -> std::vector<uint8_t> {
            std::vector<uint32_t> shex;
            shex.push_back(0x00050050u); // cs_5_0 (type=5, major=5, minor=0)
            shex.push_back(0u);          // token count patched below

            auto emit = [&](std::initializer_list<uint32_t> words) {
                for (uint32_t w : words) shex.push_back(w);
            };
            // dcl_globalFlags refactoringAllowed (op=106, len=1)
            emit({106u | (1u << 24) | (1u << 11)});
            // dcl_constantbuffer cb0[2], immediateIndexed (op=89, len=4)
            // operand cb0[2]: 4-comp(2), mask(0), 1-comp-sel, type=CB(8), 2D index(2), imm32/imm32
            emit({89u | (4u << 24), 0x00208002u, 0u, 2u});
            // dcl_sampler s0, mode_default (op=90, len=3)
            emit({90u | (3u << 24), 0x00103000u, 0u});
            // dcl_resource_texture2d (float,float,float,float) t0 (op=88, dim=2(2D) in bits 11..15, len=4)
            emit({88u | (4u << 24) | (2u << 11), 0x00107000u, 0u, 0x00005555u});
            // dcl_uav_typed_texture2d (float,float,float,float) u0 (op=156, dim=2(2D) in bits 11..15, len=4)
            emit({156u | (4u << 24) | (2u << 11), 0x0011E000u, 0u, 0x00005555u});
            // dcl_input vThreadID.xy (op=95, len=2, type=32 ThreadID, mask xy = 0x3)
            emit({95u | (2u << 24), 0x00020032u});
            // dcl_temps 2 (op=104, len=2)
            emit({104u | (2u << 24), 2u});
            // dcl_thread_group 8, 8, 1 (op=155, len=4)
            emit({155u | (4u << 24), 8u, 8u, 1u});
            // utof r0.xy, vThreadID.xyxx (op=86, len=4)
            emit({86u | (4u << 24), 0x00100032u, 0u, 0x00020046u});
            // mad r0.xy, r0.xyxx, cb0[0].xyxx, cb0[0].zwzz (op=50, len=11)
            emit({50u | (11u << 24),
                  0x00100032u, 0u,             // dst r0.xy
                  0x00100046u, 0u,             // src0 r0.xyxx
                  0x00208046u, 0u, 0u,         // src1 cb0[0].xyxx
                  0x00208AE6u, 0u, 0u});       // src2 cb0[0].zwzz (swizzle z=2,w=3,z=2,z=2 -> 0xAE)
            // sample_l r1.xyzw, r0.xyxx, t0.xyzw, s0, l(0.0) (op=72, len=11)
            emit({72u | (11u << 24),
                  0x001000F2u, 1u,             // dst r1.xyzw
                  0x00100046u, 0u,             // coord r0.xyxx
                  0x00107E46u, 0u,             // t0.xyzw
                  0x00103000u, 0u,             // s0
                  0x00004001u, 0u});           // l(0.0f) scalar imm32
            // store_uav_typed u0.xyzw, vThreadID.xyyy, r1.xyzw (op=164, len=6)
            emit({164u | (6u << 24),
                  0x0011E0F2u, 0u,             // dst u0.xyzw
                  0x00020546u,                 // addr vThreadID.xyyy
                  0x00100E46u, 1u});           // val r1.xyzw
            // ret (op=62, len=1)
            emit({62u | (1u << 24)});

            shex[1] = static_cast<uint32_t>(shex.size());

            // Wrap SHEX chunk in a valid DXBC container.
            const uint32_t shex_bytes = static_cast<uint32_t>(shex.size() * 4u);
            const uint32_t chunk_off = 36u;
            const uint32_t total_sz = chunk_off + 8u + shex_bytes;
            std::vector<uint8_t> dxbc(total_sz, 0u);
            std::memcpy(dxbc.data(), "DXBC", 4u);
            const uint32_t ver1 = 1u, nchunks = 1u;
            std::memcpy(dxbc.data() + 20u, &ver1, 4u);
            std::memcpy(dxbc.data() + 24u, &total_sz, 4u);
            std::memcpy(dxbc.data() + 28u, &nchunks, 4u);
            std::memcpy(dxbc.data() + 32u, &chunk_off, 4u);
            std::memcpy(dxbc.data() + chunk_off, "SHEX", 4u);
            std::memcpy(dxbc.data() + chunk_off + 4u, &shex_bytes, 4u);
            std::memcpy(dxbc.data() + chunk_off + 8u, shex.data(), shex_bytes);
            return dxbc;
        };

        // Helper: build a synthetic PE32+ image with an `.rsrc` section holding given RT_RCDATA IDs
        // plus an RT_VERSION resource containing UTF-16LE FileVersion="3.3.0.0".
        auto build_synthetic_pe = [](const std::vector<std::pair<uint32_t, std::vector<uint8_t>>>& rcdata,
                                     const char* version_str) -> std::vector<uint8_t> {
            // Build UTF-16LE version blob
            std::vector<uint8_t> ver_blob(64u, 0u);
            auto append_u16_str = [&](const char* s) {
                for (size_t i = 0; s[i]; ++i) {
                    ver_blob.push_back(static_cast<uint8_t>(s[i]));
                    ver_blob.push_back(0u);
                }
                ver_blob.push_back(0u);
                ver_blob.push_back(0u);
                while (ver_blob.size() & 3u) ver_blob.push_back(0u);
            };
            append_u16_str("FileVersion");
            append_u16_str(version_str);
            append_u16_str("ProductName");
            append_u16_str("SyntheticTestDLL");

            const uint32_t kPeOff = 0x80u;
            const uint32_t kRsrcRawOff = 0x400u;
            const uint32_t kRsrcRva = 0x1000u;

            // Build `.rsrc` section bytes:
            //  Root dir (2 types: RT_RCDATA=10, RT_VERSION=16)
            //  Type10 dir (rcdata.size() entries)
            //  Type16 dir (1 entry: ID=1)
            //  Lang dirs (rcdata.size() + 1, each 1 entry -> DataEntry)
            //  DataEntries (rcdata.size() + 1, 16 bytes each)
            //  Raw payloads
            std::vector<uint8_t> rsrc;
            auto put32 = [&](size_t off, uint32_t v) { std::memcpy(rsrc.data() + off, &v, 4u); };
            auto put16 = [&](size_t off, uint16_t v) { std::memcpy(rsrc.data() + off, &v, 2u); };

            const uint32_t n_rc = static_cast<uint32_t>(rcdata.size());
            const uint32_t root_sz = 16u + 2u * 8u;
            const uint32_t t10_off = root_sz;
            const uint32_t t10_sz = 16u + n_rc * 8u;
            const uint32_t t16_off = t10_off + t10_sz;
            const uint32_t t16_sz = 16u + 1u * 8u;
            const uint32_t lang_base = t16_off + t16_sz;
            const uint32_t n_leaves = n_rc + 1u;
            const uint32_t data_entry_base = lang_base + n_leaves * 24u;
            const uint32_t payload_base = (data_entry_base + n_leaves * 16u + 15u) & ~15u;
            rsrc.resize(payload_base, 0u);

            // Root dir
            put16(14u, 2u);
            put32(16u, 10u);
            put32(20u, 0x80000000u | t10_off);
            put32(24u, 16u);
            put32(28u, 0x80000000u | t16_off);

            // Type 10 dir
            put16(t10_off + 14u, static_cast<uint16_t>(n_rc));
            for (uint32_t i = 0; i < n_rc; ++i) {
                const uint32_t l_off = lang_base + i * 24u;
                const uint32_t d_off = data_entry_base + i * 16u;
                put32(t10_off + 16u + i * 8u, rcdata[i].first);
                put32(t10_off + 16u + i * 8u + 4u, 0x80000000u | l_off);
                put16(l_off + 14u, 1u);
                put32(l_off + 16u, 0x0409u);
                put32(l_off + 20u, d_off);
                const uint32_t p_off = static_cast<uint32_t>(rsrc.size());
                rsrc.insert(rsrc.end(), rcdata[i].second.begin(), rcdata[i].second.end());
                while (rsrc.size() & 3u) rsrc.push_back(0u);
                put32(d_off + 0u, kRsrcRva + p_off);
                put32(d_off + 4u, static_cast<uint32_t>(rcdata[i].second.size()));
            }
            // Type 16 dir (version)
            {
                const uint32_t i = n_rc;
                const uint32_t l_off = lang_base + i * 24u;
                const uint32_t d_off = data_entry_base + i * 16u;
                put16(t16_off + 14u, 1u);
                put32(t16_off + 16u, 1u);
                put32(t16_off + 20u, 0x80000000u | l_off);
                put16(l_off + 14u, 1u);
                put32(l_off + 16u, 0x0409u);
                put32(l_off + 20u, d_off);
                const uint32_t p_off = static_cast<uint32_t>(rsrc.size());
                rsrc.insert(rsrc.end(), ver_blob.begin(), ver_blob.end());
                put32(d_off + 0u, kRsrcRva + p_off);
                put32(d_off + 4u, static_cast<uint32_t>(ver_blob.size()));
            }

            std::vector<uint8_t> pe(kRsrcRawOff + rsrc.size(), 0u);
            pe[0] = 'M'; pe[1] = 'Z';
            std::memcpy(pe.data() + 0x3cu, &kPeOff, 4u);
            std::memcpy(pe.data() + kPeOff, "PE\0\0", 4u);
            const uint16_t machine = 0x8664u, num_sec = 1u, opt_sz = 240u, opt_magic = 0x20bu;
            std::memcpy(pe.data() + kPeOff + 4u, &machine, 2u);
            std::memcpy(pe.data() + kPeOff + 6u, &num_sec, 2u);
            std::memcpy(pe.data() + kPeOff + 20u, &opt_sz, 2u);
            const uint32_t opt_off = kPeOff + 24u;
            std::memcpy(pe.data() + opt_off, &opt_magic, 2u);
            const uint32_t num_rva = 16u;
            std::memcpy(pe.data() + opt_off + 108u, &num_rva, 4u);
            const uint32_t rsrc_sz = static_cast<uint32_t>(rsrc.size());
            // Data directory entry #2 (Resource Table) at opt_off + 112 + 2*8
            std::memcpy(pe.data() + opt_off + 128u, &kRsrcRva, 4u);
            std::memcpy(pe.data() + opt_off + 132u, &rsrc_sz, 4u);
            // Section header 0: `.rsrc`
            const uint32_t sec_off = opt_off + opt_sz;
            std::memcpy(pe.data() + sec_off, ".rsrc\0\0\0", 8u);
            std::memcpy(pe.data() + sec_off + 8u, &rsrc_sz, 4u);
            std::memcpy(pe.data() + sec_off + 12u, &kRsrcRva, 4u);
            std::memcpy(pe.data() + sec_off + 16u, &rsrc_sz, 4u);
            std::memcpy(pe.data() + sec_off + 20u, &kRsrcRawOff, 4u);
            std::memcpy(pe.data() + kRsrcRawOff, rsrc.data(), rsrc.size());
            return pe;
        };

        const auto cs5 = make_synthetic_cs5_dxbc();
        auto write_bin = [](const std::string& p, const std::vector<uint8_t>& bytes) {
            if (FILE* f = std::fopen(p.c_str(), "wb")) {
                std::fwrite(bytes.data(), 1, bytes.size(), f);
                std::fclose(f);
            }
        };

        // 3c. Synthetic PE with only LSFG 3 resources (255..302) -> OlderVersionLsfg3Only
        {
            std::vector<std::pair<uint32_t, std::vector<uint8_t>>> rc;
            for (uint32_t id = 255u; id <= 276u; ++id) rc.emplace_back(id, cs5);
            write_bin(v3_path, build_synthetic_pe(rc, "3.1.0.0"));
            const auto p = gpu::InspectLsfg4DllFile(v3_path);
            CHECK(p.status == gpu::Lsfg4Status::OlderVersionLsfg3Only && !p.IsReady() &&
                      p.file_version == "3.1.0.0",
                  "LSFG 3-only DLL must report OlderVersionLsfg3Only (got status=%u ver=%s)",
                  static_cast<unsigned>(p.status), p.file_version.c_str());
        }

        // 3d. Synthetic PE with incomplete LSFG 4 shaders (only 401..410) -> IncompleteShaders
        {
            std::vector<std::pair<uint32_t, std::vector<uint8_t>>> rc;
            for (uint32_t id = 401u; id <= 410u; ++id) rc.emplace_back(id, cs5);
            write_bin(partial_path, build_synthetic_pe(rc, "3.3.0.0"));
            const auto p = gpu::InspectLsfg4DllFile(partial_path);
            CHECK(p.status == gpu::Lsfg4Status::IncompleteShaders && p.lsfg4_shader_count == 10u,
                  "partial LSFG 4 DLL must report IncompleteShaders with count=10 (got %u/%u)",
                  static_cast<unsigned>(p.status), p.lsfg4_shader_count);
        }

        // 3e. Complete synthetic LSFG 4 PE (all 32 cs_5_0 shaders 401..432) -> Ready + DXBC->SPIR-V + spirv-val!
        {
            std::vector<std::pair<uint32_t, std::vector<uint8_t>>> rc;
            for (uint32_t id = gpu::Lsfg4Inspection::kFirstShaderId;
                 id <= gpu::Lsfg4Inspection::kLastShaderId; ++id) {
                rc.emplace_back(id, cs5);
            }
            write_bin(valid_path, build_synthetic_pe(rc, "3.3.0.0"));
            gpu::Lsfg4ShaderBundle bundle;
            CHECK(gpu::LoadLsfg4ShadersFromFile(valid_path, bundle) && bundle.info.IsReady() &&
                      bundle.info.lsfg4_shader_count == gpu::Lsfg4Inspection::kExpectedShaderCount &&
                      bundle.info.file_version == "3.3.0.0",
                  "valid synthetic LSFG 4 DLL must load 32/32 shaders (status=%u)",
                  static_cast<unsigned>(bundle.info.status));

            // Translate synthetic DXBC shader -> SPIR-V 1.5 and validate with SPIRV-Tools!
            const auto& blob0 = bundle.ShaderById(gpu::Lsfg4Inspection::kFirstShaderId);
            const auto spv = gpu::TranslateDxbcComputeToSpirv(blob0.data(), blob0.size());
            CHECK(spv.ok && !spv.spirv.empty() && spv.local_size_x == 8u && spv.local_size_y == 8u &&
                      spv.local_size_z == 1u && spv.uses_cb0 && spv.srv_mask == 1u &&
                      spv.uav_mask == 1u && spv.sampler_mask == 1u,
                  "TranslateDxbcComputeToSpirv failed: %s", spv.error.c_str());
            if (spv.ok) {
                std::string verr;
                CHECK(ValidateSpirv(spv.spirv, &verr), "translated DXBC->SPIR-V failed spirv-val: %s",
                      verr.c_str());
            }
        }

        std::remove(bad_path.c_str());
        std::remove(v3_path.c_str());
        std::remove(partial_path.c_str());
        std::remove(valid_path.c_str());
    }

    std::printf("  PASS\n");
}

void TestTruthfulSyncClassifier() {
    std::printf("[TEST] Truthful sync_classifier (kProdCpuReadSsbo + 2-page mirror InputsConsumed)...\n");
    constexpr uint64_t kPage1Va = 0x20000040ull;
    constexpr uint64_t kPage2Va = 0x20001040ull;

    gpu::CrossPageSemaphoreOrder order;

    // 1. Completion with kProdCpuReadSsbo under sync_mode=1 must defer (DeferCpuReadSsbo).
    gpu::SemClassifyInput in1{};
    in1.cpu_va = kPage2Va;
    in1.mirror_va = 0ull; // page-1 word is a direct word, so page-2 release does not mirror to page-1
    in1.point = gpu::ReleasePoint::Completion;
    in1.producer_mask = static_cast<uint8_t>(gpu::kProdGpuSsboWrite | gpu::kProdCpuReadSsbo);
    in1.slot_has_any_ssbo_rb = true;
    in1.slot_has_cpu_ssbo_rb = true;
    in1.snapshot_ready = true;
    in1.sync_mode = 1u;
    const auto r1 = gpu::ClassifySemaphore(in1, order);
    CHECK(r1.defer && r1.verdict == gpu::SyncVerdict::DeferCpuReadSsbo,
          "Expected DeferCpuReadSsbo for Completion+kProdCpuReadSsbo (defer=%u verdict=%u)",
          r1.defer ? 1u : 0u, static_cast<unsigned>(r1.verdict));

    // 2. InputsConsumed on the opposite 2-page mirror (mirror_va != cpu_va) must NOT be falsely alias-blocked.
    gpu::SemClassifyInput in2{};
    in2.cpu_va = kPage1Va;
    in2.mirror_va = kPage2Va;
    in2.point = gpu::ReleasePoint::InputsConsumed;
    in2.producer_mask = gpu::kProdGpuSsboWrite;
    in2.slot_has_any_ssbo_rb = true;
    in2.slot_has_cpu_ssbo_rb = true;
    in2.snapshot_ready = true;
    in2.sync_mode = 1u;
    const auto r2 = gpu::ClassifySemaphore(in2, order);
    CHECK(!r2.defer && r2.verdict == gpu::SyncVerdict::ReleaseInputConsumed,
          "Expected ReleaseInputConsumed on opposite 2-page mirror (defer=%u verdict=%u)",
          r2.defer ? 1u : 0u, static_cast<unsigned>(r2.verdict));

    // 3. InputsConsumed on the SAME address as the earlier deferred release must STILL block (DeferAliasOrder).
    gpu::SemClassifyInput in3{};
    in3.cpu_va = kPage2Va;
    in3.mirror_va = kPage1Va;
    in3.point = gpu::ReleasePoint::InputsConsumed;
    in3.producer_mask = gpu::kProdNone;
    in3.slot_has_any_ssbo_rb = true;
    in3.slot_has_cpu_ssbo_rb = true;
    in3.snapshot_ready = true;
    in3.sync_mode = 1u;
    const auto r3 = gpu::ClassifySemaphore(in3, order);
    CHECK(r3.defer && r3.verdict == gpu::SyncVerdict::DeferAliasOrder,
          "Expected DeferAliasOrder for same-address InputsConsumed overlap (defer=%u verdict=%u)",
          r3.defer ? 1u : 0u, static_cast<unsigned>(r3.verdict));

    // 4. Completion with only passive kProdGpuSsboWrite (no kProdCpuReadSsbo, no DMA) releases at Snapshot.
    gpu::SemClassifyInput in4{};
    in4.cpu_va = 0x20002040ull;
    in4.point = gpu::ReleasePoint::Completion;
    in4.producer_mask = gpu::kProdGpuSsboWrite;
    in4.slot_has_any_ssbo_rb = true;
    in4.snapshot_ready = true;
    in4.sync_mode = 1u;
    const auto r4 = gpu::ClassifySemaphore(in4, order);
    CHECK(!r4.defer && r4.verdict == gpu::SyncVerdict::ReleaseNoCpuReadback,
          "Expected ReleaseNoCpuReadback for passive SSBO write (defer=%u verdict=%u)",
          r4.defer ? 1u : 0u, static_cast<unsigned>(r4.verdict));

    // 5. InputsConsumed with kProdDmaReadback on its own channel must still defer (DeferDma).
    gpu::SemClassifyInput in5{};
    in5.cpu_va = 0x20003040ull;
    in5.point = gpu::ReleasePoint::InputsConsumed;
    in5.producer_mask = gpu::kProdDmaReadback;
    in5.slot_has_dma_rb = true;
    in5.snapshot_ready = true;
    in5.sync_mode = 1u;
    const auto r5 = gpu::ClassifySemaphore(in5, order);
    CHECK(r5.defer && r5.verdict == gpu::SyncVerdict::DeferDma,
          "Expected DeferDma for InputsConsumed with own-channel kProdDmaReadback (defer=%u verdict=%u)",
          r5.defer ? 1u : 0u, static_cast<unsigned>(r5.verdict));

    // 6. Completion with kProdOccQuery:
    //   - sync_mode <= 1 defers via DeferOccQuery so occlusion results land via mid-frame
    //     EmitOccQueryResultsCopy + cpu_rb_event_ (or prev_slot drain) without 60 Hz pop-in.
    //   - sync_mode >= 2 on presented frames (!slot_has_dma_rb) releases asynchronously via
    //     ReleaseNoCpuReadback.
    //   - Mid-frame flushes (slot_has_dma_rb == true) always defer via DeferDma.
    for (uint32_t sm : {0u, 1u, 2u}) {
        gpu::CrossPageSemaphoreOrder occ_ord;
        gpu::SemClassifyInput in_occ{};
        in_occ.cpu_va = 0x20004040ull;
        in_occ.point = gpu::ReleasePoint::Completion;
        in_occ.producer_mask = static_cast<uint8_t>(gpu::kProdOccQuery | gpu::kProdGpuSsboWrite);
        in_occ.slot_has_dma_rb = false;
        in_occ.slot_has_any_ssbo_rb = false;
        in_occ.slot_has_cpu_ssbo_rb = false;
        in_occ.snapshot_ready = true;
        in_occ.sync_mode = sm;
        const auto ro = gpu::ClassifySemaphore(in_occ, occ_ord);
        if (sm <= 1u) {
            CHECK(ro.defer && ro.verdict == gpu::SyncVerdict::DeferOccQuery,
                  "Expected DeferOccQuery for Completion+kProdOccQuery in sync_mode=%u (defer=%u verdict=%u)",
                  sm, ro.defer ? 1u : 0u, static_cast<unsigned>(ro.verdict));
        } else {
            CHECK(!ro.defer && ro.verdict == gpu::SyncVerdict::ReleaseNoCpuReadback,
                  "Expected ReleaseNoCpuReadback for presented Completion+kProdOccQuery in sync_mode=%u (defer=%u verdict=%u)",
                  sm, ro.defer ? 1u : 0u, static_cast<unsigned>(ro.verdict));
        }

        // Mid-frame flush (slot_has_dma_rb=true) with kProdOccQuery still defers via DeferDma!
        gpu::CrossPageSemaphoreOrder occ_flush_ord;
        gpu::SemClassifyInput in_occ_flush = in_occ;
        in_occ_flush.slot_has_dma_rb = true;
        const auto rf = gpu::ClassifySemaphore(in_occ_flush, occ_flush_ord);
        CHECK(rf.defer && rf.verdict == gpu::SyncVerdict::DeferDma,
              "Expected DeferDma for flushed Completion+kProdOccQuery in sync_mode=%u", sm);

        // Disjoint InputsConsumed on the same channel still releases cleanly at Snapshot.
        gpu::SemClassifyInput in_occ_ic = in_occ;
        in_occ_ic.cpu_va = 0x20004140ull;
        in_occ_ic.point = gpu::ReleasePoint::InputsConsumed;
        in_occ_ic.sync_mode = 1u;
        const auto ric = gpu::ClassifySemaphore(in_occ_ic, occ_ord);
        CHECK(!ric.defer && ric.verdict == gpu::SyncVerdict::ReleaseInputConsumed,
              "Expected ReleaseInputConsumed for disjoint InputsConsumed+kProdOccQuery");
    }

    std::printf("  PASS\n");
}

void TestNativeSpirvControlFlowAndPhi() {
    std::printf("[Test] Native SPIR-V Module OpSelectionMerge/OpPhi + LoopPhi/ClosePhi + SpirvBuilder...\n");
    using namespace shader::native;
    Module mod{16};
    mod.Execution(Mode::LocalSize, 1u, 1u, 1u);

    const Id val0 = mod.Constant(11u);
    const Id val1 = mod.Constant(22u);
    const Id then_lbl = mod.Fresh();
    const Id merge_lbl = mod.Fresh();

    mod.Emit(Op::OpSelectionMerge, merge_lbl, spv::SelectionControlMask::MaskNone);
    mod.Emit(Op::OpBranchConditional, mod.True, then_lbl, merge_lbl);
    mod.Emit(Op::OpLabel, then_lbl);
    mod.Emit(Op::OpBranch, merge_lbl);
    mod.Emit(Op::OpLabel, merge_lbl);
    const Id pairs[4] = {val0, mod.Entry, val1, then_lbl};
    const Id sel_phi = mod.Phi(mod.U32, pairs);

    // Loop with LoopPhi patched via ClosePhi at latch, exercising Prune() back-edge traversal.
    const Id hdr_lbl = mod.Fresh();
    const Id body_lbl = mod.Fresh();
    const Id latch_lbl = mod.Fresh();
    const Id after_lbl = mod.Fresh();
    mod.Emit(Op::OpBranch, hdr_lbl);
    mod.Emit(Op::OpLabel, hdr_lbl);
    const Id loop_phi = mod.LoopPhi(mod.U32, sel_phi, merge_lbl, mod.Constant(0u), latch_lbl);
    CHECK(mod.Open(loop_phi), "LoopPhi must start open before ClosePhi");
    const Id loop_cond = mod.Compare(Op::OpULessThan, loop_phi, mod.Constant(3u));
    mod.Emit(Op::OpLoopMerge, after_lbl, latch_lbl, spv::LoopControlMask::MaskNone);
    mod.Emit(Op::OpBranchConditional, loop_cond, body_lbl, after_lbl);
    mod.Emit(Op::OpLabel, body_lbl);
    const Id next_val = mod.Binary(Op::OpIAdd, loop_phi, mod.Constant(1u));
    mod.Emit(Op::OpBranch, latch_lbl);
    mod.Emit(Op::OpLabel, latch_lbl);
    mod.ClosePhi(loop_phi, next_val);
    CHECK(!mod.Open(loop_phi), "ClosePhi must seal LoopPhi");
    mod.Emit(Op::OpBranch, hdr_lbl);
    mod.Emit(Op::OpLabel, after_lbl);
    mod.Keep(loop_phi);
    mod.Emit(Op::OpReturn);
    mod.Prune();

    const std::vector<uint32_t> spv = mod.Assemble(Model::GLCompute);
    std::string spv_err;
    CHECK(ValidateSpirv(spv, &spv_err), "Native Module Phi SPIR-V invalid: %s", spv_err.c_str());

    // Also verify SpirvBuilder selection-merge + EmitPhi2 round-trip.
    shader::SpirvBuilder b;
    const uint32_t v_ty = b.TypeVoid();
    const uint32_t f_ty = b.TypeFunction(v_ty);
    const uint32_t b_ty = b.TypeBool();
    const uint32_t u_ty = b.TypeInt(32, 0);
    const uint32_t c_true = b.ConstTrue(b_ty);
    const uint32_t c11 = b.ConstU32(u_ty, 11u);
    const uint32_t c22 = b.ConstU32(u_ty, 22u);
    uint32_t entry_lbl = 0u;
    const uint32_t fn = b.BeginMain(v_ty, f_ty, &entry_lbl);
    b.SetEntryPoint(shader::SpirvBuilder::ExecGLCompute, fn, "main", {});
    b.SetLocalSize(fn, 1u, 1u, 1u);
    const uint32_t b_then = b.AllocId();
    const uint32_t b_merge = b.AllocId();
    b.EmitSelectionMerge(b_merge);
    b.EmitBranchConditional(c_true, b_then, b_merge);
    b.EmitLabel(b_then);
    b.EmitBranch(b_merge);
    b.EmitLabel(b_merge);
    const uint32_t b_phi = b.EmitPhi2(u_ty, c11, entry_lbl, c22, b_then);
    (void)b_phi;
    b.EndMain();
    std::string b_err;
    CHECK(ValidateSpirv(b.Finalize(), &b_err), "SpirvBuilder EmitPhi2 SPIR-V invalid: %s", b_err.c_str());
    std::printf("  PASS\n");
}

static void TestMegaBuild5PkgB() {
    std::printf("[Test] Partial CB/SSBO overlap collection & vdec sticky post-EOS drain...\n");
    {
        struct TestRange {
            uint64_t gva = 0;
            uint64_t end = 0;
            uint64_t hva = 0;
            uint32_t entry_idx = 0;
            uint64_t prefix_max_end = 0;
            bool xfb_only = false;
        };
        // Synthetic ranges mimicking a cbuf [0x2000, 0x2400) partially overlapping a GPU-written
        // slice [0x2240, 0x2370), a second overlapping slice [0x2300, 0x2500), an xfb_only slice
        // that must be ignored, and disjoint neighbors.
        std::vector<TestRange> ranges{
            TestRange{0x1000ull, 0x1200ull, 0x50000ull, 0u, 0ull, false},
            TestRange{0x2100ull, 0x2200ull, 0x53000ull, 3u, 0ull, true},
            TestRange{0x2240ull, 0x2370ull, 0x51000ull, 1u, 0ull, false},
            TestRange{0x2300ull, 0x2500ull, 0x52000ull, 2u, 0ull, false},
            TestRange{0x3000ull, 0x3400ull, 0x54000ull, 4u, 0ull, false},
        };
        uint64_t max_e = 0ull;
        for (auto& r : ranges) {
            if (r.end > max_e) max_e = r.end;
            r.prefix_max_end = max_e;
        }
        const uint64_t min_g = ranges.front().gva;
        std::vector<const TestRange*> ovl;
        gpu::ParallelRecorder::CollectOverlappingSortedRanges(ranges, min_g, max_e, 0x2000ull, 0x400u, ovl);
        CHECK(ovl.size() == 2u && ovl[0]->entry_idx == 1u && ovl[1]->entry_idx == 2u,
              "partial cbuf/SSBO overlap returned unexpected entries (cnt=%zu)", ovl.size());
        gpu::ParallelRecorder::CollectOverlappingSortedRanges(ranges, min_g, max_e, 0x2000ull, 0u, ovl);
        CHECK(ovl.empty(), "zero-byte cbuf must return no overlaps");
        gpu::ParallelRecorder::CollectOverlappingSortedRanges(ranges, min_g, max_e, 0x1500ull, 0x400u, ovl);
        CHECK(ovl.empty(), "disjoint cbuf must return no overlaps");
        gpu::ParallelRecorder::CollectOverlappingSortedRanges(ranges, min_g, max_e, 0x2240ull, 0x80u, ovl);
        CHECK(ovl.size() == 1u && ovl[0]->entry_idx == 1u,
              "single-slice overlap lookup failed (cnt=%zu)", ovl.size());
        gpu::ParallelRecorder::CollectOverlappingSortedRanges(ranges, min_g, max_e, 0x2240ull, 0x100u, ovl);
        CHECK(ovl.size() == 2u && ovl[0]->entry_idx == 1u && ovl[1]->entry_idx == 2u,
              "straddling two-slice lookup failed (cnt=%zu)", ovl.size());
    }
    {
        struct ProgState { uint32_t last_sp = 0; uint32_t calls = 0; } pst{};
        video::Nx2VideoEngine eng;
        eng.Init(nullptr, nullptr,
                 [](uint32_t sp, bool, void* u) {
                     auto* p = static_cast<ProgState*>(u);
                     p->last_sp = sp;
                     ++p->calls;
                 },
                 &pst);
        // Arm sticky waiter before EOS and verify RegisterOrReleaseBuffer + post-EOS drain.
        eng.ResetSession(10u);
        eng.NotifySyncptWaiter();
        CHECK(eng.TestSyncptWaiterPending(), "NotifySyncptWaiter must set sticky flag");
        const uint32_t sp1 = eng.RegisterOrReleaseBuffer(1u, true);
        CHECK(sp1 == 11u && eng.TestSyncptWaiterPending(), "waiter remains pending while syncpt < handed");
        eng.Flush();
        CHECK(!eng.TestSyncptWaiterPending(), "Flush must clear sticky waiter flag");
        eng.Stop();
        const std::string dbg = eng.FormatDebugState();
        CHECK(dbg.find("wp=0") != std::string::npos && dbg.find("sp=") != std::string::npos,
              "FormatDebugState missing expected fields: %s", dbg.c_str());
    }
    std::printf("  PASS\n");
}

void TestOracle15GpuAndShaderRegressions() {
    std::printf("[TEST] GPU and shader regressions (large-shadow cap, SM86 backward-BRA & BRA.U)...\n");

    // 1. Large-shadow full-range cap must cover >= 2 MiB transient ASTC/staging buffers (Codex Priority #3)
    CHECK(gpu::ParallelRecorder::kLargeShadowFullRangeMaxBytes >= (2u << 20),
          "large-shadow full-range cap must cover >=2 MiB ASTC/transient staging buffers");

    // 2. SM86 native compiler capture & control-flow regressions:
    //    - Backward-BRA loop shader without closing self-branch compiles cleanly
    //    - Closing self-branch after predicated exit still compiles cleanly
    //    - Unconditional BRA.U (0x547) backward-branch terminates cleanly
    {
        struct Sm86Insn { uint32_t words[4]; };
        constexpr Sm86Insn kNop{{0x00007918u, 0u, 0u, 0u}};
        constexpr Sm86Insn kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
        constexpr Sm86Insn kPredExit{{0x094du, 0u, 0x03800000u, 0u}};
        // BRA -48 bytes (from index 2 back to index 0)
        constexpr Sm86Insn kLoopBack{{0x7947u, 0xffffffd0u, 0x0383ffffu, 0u}};
        // BRA -16 bytes (closing self-branch at index 3 -> index 3)
        constexpr Sm86Insn kSelfBranch{{0x7947u, 0xfffffff0u, 0x0383ffffu, 0u}};
        // BRA.U PT, UPT, -48 bytes (opcode 0x547, upred=7, uneg=0, mode=1, bit91=1)
        constexpr Sm86Insn kLoopBackU{{0x07007547u, 0xffffffd1u, 0x0b83ffffu, 0u}};

        auto compile_native_cs = [](const auto& insns, const char* label) {
            shader::ShaderEnvContext env{};
            env.workgroup_size[0] = 32u;
            env.shared_mem_size = 0u;
            const shader::ProgramView view{
                reinterpret_cast<const uint8_t*>(insns.data()),
                insns.size() * sizeof(Sm86Insn),
                0x200000ull,
                shader::ProgramIsa::Sm86,
                shader::ProgramStage::Compute,
            };
            size_t total_bytes = insns.size() * sizeof(Sm86Insn);
            const auto readable = [](size_t pos, size_t len, void* u) {
                const size_t total = *static_cast<const size_t*>(u);
                return pos <= total && len <= total - pos;
            };
            const size_t measured = shader::MeasureProgram(view, readable, &total_bytes);
            CHECK(measured > 0u, "%s: MeasureProgram returned 0", label);
            const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
            CHECK(out.ok, "%s: native compile failed: %s", label, out.error);
            if (out.ok) {
                std::string err;
                CHECK(ValidateSpirv(out.spirv, &err), "%s: SPIR-V invalid: %s", label, err.c_str());
            }
        };

        compile_native_cs(std::array{kNop, kPredExit, kLoopBack}, "backward-BRA loop");
        compile_native_cs(std::array{kNop, kPredExit, kLoopBack, kSelfBranch, kNop}, "closing self-branch");
        compile_native_cs(std::array{kNop, kPredExit, kLoopBackU}, "backward BRA.U (0x547)");
        compile_native_cs(std::array{kNop, kExit}, "NOP+EXIT");
    }
    std::printf("  PASS\n");
}

static void TestCompilerContract() {
    using namespace shader;
    CHECK(ParseCompilerBackend("native") == CompilerBackend::Native, "native selector");
    CHECK(ParseCompilerBackend("auto") == CompilerBackend::Invalid, "no implicit fallback");

    const uint32_t stream[] = {0x7918u, 0u, 0u, 0u, 0x794du, 0u, 7u << 23, 0u};
    std::array<uint8_t, sizeof(stream) + 1> bytes{};
    std::memcpy(bytes.data() + 1u, stream, sizeof(stream));
    ShaderEnvContext env{};
    env.workgroup_size[0] = 8;
    env.workgroup_size[1] = 4;
    env.shared_mem_size = 0;
    CompileInput in{{bytes.data() + 1, sizeof(stream), 0x200000u}, {}, &env};
    CHECK(in.program.Valid() && !in.program.Contains(SIZE_MAX, 1) &&
          !in.program.Contains(16, SIZE_MAX), "overflow-safe program views");
    const auto resident = [](size_t pos, size_t len, void* user) {
        const auto end = *static_cast<const size_t*>(user);
        return pos <= end && len <= end - pos;
    };
    size_t mapped = sizeof(stream) - 1;
    CHECK(!MeasureProgram(in.program, resident, &mapped), "reject torn capture");
    ++mapped;
    CHECK(MeasureProgram(in.program, resident, &mapped) == mapped, "bounded capture");
    const auto alt = CompileComputeWith(in, CompilerBackend::Native);
    CHECK(alt.ok && ValidateSpirv(alt.spirv), "native bounded translation: %s", alt.error);
    CHECK(CompareCompute(in, alt, alt, {}) == Comparison::NoValidator,
          "matching reflection still needs validation (invocations %u)", alt.invocations);
    ComputeVerifier verification{};
    verification.validate = [](const uint32_t* p, size_t n, void*) {
        return ValidateSpirv(std::vector<uint32_t>(p, p + n));
    };
    CHECK(CompareCompute(in, alt, alt, verification) == Comparison::NoExecution, "validation alone is insufficient");
    auto bad = alt;
    bad.cbuf_used_sizes[17] = 4;
    CHECK(CompareCompute(in, alt, bad, verification) == Comparison::Reflection, "binding mismatch");
    bad = alt;
    if (!bad.spirv.empty()) bad.spirv[0] = 0;
    CHECK(CompareCompute(in, alt, bad, verification) == Comparison::InvalidModule, "invalid module");
    verification.execute_pair = [](const CompileInput&, const Switch2SpirvOutput&,
                                    const Switch2SpirvOutput&, void*) { return false; };
    CHECK(CompareCompute(in, alt, alt, verification) == Comparison::Output, "readback mismatch");
    {
        auto test = in;
        test.program.size--;
        CHECK(!CompileComputeWith(test, CompilerBackend::Native).ok, "unaligned length");
        test.program.size = 16;
        CHECK(!CompileComputeWith(test, CompilerBackend::Native).ok, "non-terminated stream");
        test = in;
        test.abi.render_area_offset = 16;
        CHECK(!CompileComputeWith(test, CompilerBackend::Native).ok, "stale layout");
        test = in;
        test.program.isa = ProgramIsa::Maxwell;
        CHECK(!CompileComputeWith(test, CompilerBackend::Native).ok, "inconsistent environment");
        test = in;
        test.program.gpu_va = UINT64_MAX - 8;
        CHECK(!CompileComputeWith(test, CompilerBackend::Native).ok, "address overflow");
    }
    auto test_store = std::to_array(host::kComputeStore);
    ShaderEnvContext write_env{};
    write_env.workgroup_size[0] = 32;
    CompileInput write{{reinterpret_cast<const uint8_t*>(test_store.data()), sizeof(host::kComputeStore),
                        0x100000u}, {}, &write_env};
    const auto actual = CompileComputeWith(write, CompilerBackend::Native);
    CHECK(actual.ok && actual.ssbo_count == 1u && actual.cbuf_used_sizes[0] == 64u &&
          actual.bindings.size() == 2 && actual.bindings.back().is_written &&
          actual.bindings.back().cbuf_offset == 48 && actual.bindings.back().sec_shift_left == 4,
          "storage descriptor and byte extent: %s", actual.error);
    verification.execute_pair = nullptr;
    CHECK(CompareCompute(write, actual, actual, verification) == Comparison::NoExecution,
          "conditional loop reflection and validation");
    CHECK(actual.spirv == CompileComputeWith(write, CompilerBackend::Native).spirv,
          "stable SSA emission");
    test_store[9 * 4 + 1] = 0x10000;
    CHECK(!CompileComputeWith(write, CompilerBackend::Native).ok, "reject branch outside source");
    test_store[9 * 4 + 1] = 4;
    CHECK(!CompileComputeWith(write, CompilerBackend::Native).ok, "reject branch inside instruction");
    test_store[9 * 4 + 1] = 16;
    test_store[17 * 4] = 0xff007986u;
    test_store[17 * 4 + 2] = 0x0810a93fu;
    CHECK(!CompileComputeWith(write, CompilerBackend::Native).ok, "reject unresolved storage base");
    const auto assemble = [&](const auto& code) {
        CompileInput test = write;
        test.program.bytes = reinterpret_cast<const uint8_t*>(code.data());
        test.program.size = code.size()*sizeof(uint32_t);
        return CompileComputeWith(test, CompilerBackend::Native);
    };
    const auto check = [&](const auto& code, const char* description) {
        const auto result = assemble(code);
        CHECK(result.ok && ValidateSpirv(result.spirv), "%s: %s",description,result.error);
    };
    check(host::kIndexedBranch,"per-lane jump table");
    check(host::kIndexedUniform,"uniform jump table");
    check(host::kLoopEscape,"early loop escape");
    check(host::kTranspose,"matrix transpose");
    check(host::kMultiply,"matrix product");
    auto corrupt = host::kIndexedBranch;
    corrupt[12*4+1] = 16*1024;
    CHECK(!assemble(corrupt).ok,"unmapped indexed branch target");
    const auto selector = assemble(host::kImageSelector);
    CHECK(selector.ok && ValidateSpirv(selector.spirv) && selector.handle_programs.size()==1 &&
          selector.cbuf_mask==1 && selector.cbuf_used_sizes[0]==112,
          "image selector reflection: %s",selector.error);
    if (selector.handle_programs.size()==1) {
        const auto& code = selector.handle_programs[0];
        bool reads = false;
        uint32_t mask = 0;
        CHECK(descriptor::ScanPlan(code,&mask,nullptr,&reads) && reads && mask==1,
              "record selector's memory dependency");
        for (const uint64_t va : {0x820009000ull,0x200000008ull}) {
            unsigned count = 0;
            const auto result = descriptor::EvaluatePlan(code,
                [&](uint32_t bank, uint32_t off) {
                    return bank ? 0u : off==96 ? uint32_t(va) : off==100 ? uint32_t(va>>32) : 0u;
                },
                [&](uint64_t address) { ++count; return address==va-16 ? 0x90123u : 0u; });
            CHECK(count==1 && result==0x90123u,"signed offset and live 40-bit address");
        }
        auto malformed = code;
        malformed[1] |= 0xff00u;
        bool touched = false;
        CHECK(descriptor::EvaluatePlan(malformed,[](uint32_t,uint32_t){return 1u;},
              [&](uint64_t){touched=true; return 42u;})==0 && !touched,
              "invalid node cannot read memory");
    }
    bytes[18] = 0; // predicated exit must never be treated as unconditional
    CHECK(!CompileComputeWith(in, CompilerBackend::Native).ok, "unsupported predicate");
    {
        // Regression guard (Wave 7D):
        // 1) SM86 LDG 0x381 with Bit<91>()=1, Bit<72>()=0, untagged Ra=RZ and tagged uniform URb
        //    must resolve its GPU address from URb instead of rejecting "unresolved GPU address".
        // 2) SM86 LEA with shift=0, !x, !hi, !neg must preserve Ra's higher-rank pointer source.
        const std::array<uint32_t, 6 * 4> ldg_lea = {
            // ULDC.64 UR4, c[0][0x30]
            0x7ab9u | (4u << 16) | (255u << 24), (0x30u << 6), (5u << 9), 0u,
            // LDG.E.U32 R2, [RZ + UR4] (Bit<91>()=1, Bit<72>()=0)
            0x7381u | (2u << 16) | (255u << 24), 4u, (4u << 9) | (1u << 27), 0u,
            // LDC.64 R0, c[0][0x40]
            0x7b82u | (0u << 16) | (255u << 24), (0x40u << 6), (5u << 9), 0u,
            // LEA R6, R0, R2, 0 (Ra=R0 tagged base, Rb=R2 untagged offset, shift=0, pred=PT)
            0x7211u | (6u << 16) | (0u << 24), 2u, (7u << 17), 0u,
            // STG.E.U32 [R6], R2
            0x7386u | (6u << 24), 2u, (4u << 9), 0u,
            // EXIT
            0x794du, 0u, 7u << 23, 0u,
        };
        const auto res = assemble(ldg_lea);
        CHECK(res.ok && ValidateSpirv(res.spirv) && res.ssbo_count == 2u,
              "SM86 LDG 0x381 (bit72=0 URb) + LEA Ra pointer propagation: %s", res.error);
    }
}

static void TestSpirvCacheDeterminismAndEnvProbes() {
    std::printf("[TEST] SPIR-V Cache Determinism (ShaderAbi) & TIC/Maxwell Env Probes...\n");
    namespace nc = shader::native_cache;
    char tmpl[] = "/tmp/mariachii_cache_reg_XXXXXX";
    CHECK(mkdtemp(tmpl) != nullptr, "mkdtemp for cache regression test");
    const std::string cache_dir(tmpl);
    struct Cleanup {
        std::string dir;
        ~Cleanup() {
            nc::SpirvDiskCache::Instance().ResetForTests();
            nc::SpirvDiskCache::Instance().SetCacheDirectory("");
            shader::ClearStageRamCache();
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{cache_dir};

    nc::SpirvDiskCache::Instance().ResetForTests();
    nc::SpirvDiskCache::Instance().SetCacheDirectory(cache_dir);
    shader::ClearStageRamCache();

    // 1. ShaderAbi tail-padding determinism across dirty stack memory
    {
        shader::ShaderEnvContext env{};
        env.workgroup_size[0] = 32u;
        auto compile_with_dirty_abi = [&](uint8_t fill) {
            alignas(shader::ShaderAbi) uint8_t raw_abi[sizeof(shader::ShaderAbi)];
            std::memset(raw_abi, fill, sizeof(raw_abi));
            auto* abi = new (raw_abi) shader::ShaderAbi{};
            const shader::ProgramView view{
                reinterpret_cast<const uint8_t*>(host::kComputeStore),
                sizeof(host::kComputeStore),
                0x100000ull,
                shader::ProgramIsa::Sm86,
                shader::ProgramStage::Compute,
            };
            return shader::CompileCompute({view, *abi, &env});
        };

        const auto s0 = shader::GetSpirvCompileStats();
        const auto out1 = compile_with_dirty_abi(0xAAu);
        const auto s1 = shader::GetSpirvCompileStats();
        CHECK(out1.ok && ValidateSpirv(out1.spirv), "dirty-stack kComputeStore #1 failed: %s", out1.error);
        CHECK(s1.cs_sass_compiles == s0.cs_sass_compiles + 1u &&
              s1.disk_misses == s0.disk_misses + 1u,
              "first compile expected 1 compile + 1 disk miss");

        const auto out2 = compile_with_dirty_abi(0x55u);
        const auto s2 = shader::GetSpirvCompileStats();
        CHECK(out2.ok && out2.spirv == out1.spirv, "dirty-stack kComputeStore #2 mismatch");
        CHECK(s2.cs_sass_compiles == s1.cs_sass_compiles &&
              s2.disk_hits == s1.disk_hits + 1u,
              "identical kComputeStore across dirty stacks must hit cache (compiles %llu->%llu, hits %llu->%llu)",
              static_cast<unsigned long long>(s1.cs_sass_compiles),
              static_cast<unsigned long long>(s2.cs_sass_compiles),
              static_cast<unsigned long long>(s1.disk_hits),
              static_cast<unsigned long long>(s2.disk_hits));

        shader::FlushSpirvDiskCache();
        nc::SpirvDiskCache::Instance().ResetForTests();
        nc::SpirvDiskCache::Instance().SetCacheDirectory(cache_dir);
        shader::PreloadSpirvDiskCache();

        const auto out3 = compile_with_dirty_abi(0xCCu);
        const auto s3 = shader::GetSpirvCompileStats();
        CHECK(out3.ok && out3.spirv == out1.spirv, "disk reload kComputeStore mismatch");
        CHECK(s3.cs_sass_compiles == s2.cs_sass_compiles &&
              s3.disk_hits == s2.disk_hits + 1u,
              "disk reload kComputeStore must hit disk cache");
    }

    // Shared arena for TIC & Maxwell graphics probe tests
    constexpr size_t kArenaSz = 0x02000000ull;
    void* fm_raw = mmap(nullptr, kArenaSz, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(fm_raw != MAP_FAILED, "mmap probe test arena");
    if (fm_raw != MAP_FAILED) {
        auto* fm = static_cast<uint8_t*>(fm_raw);
        constexpr uint64_t kTicPoolOff = 0x00200000ull;
        constexpr uint64_t kTicPoolGpu = 0x20000000ull;
        uint8_t cbuf0[64]{};
        const uint32_t handle1 = 1u;
        std::memcpy(cbuf0 + 16u, &handle1, 4u);

        shader::ShaderEnvContext env{};
        env.fastmem_base = fm;
        env.translate_va = [](uint64_t gva, void*) -> uint64_t {
            if (gva >= kTicPoolGpu && gva < kTicPoolGpu + 0x100000ull) {
                return (gva - kTicPoolGpu) + kTicPoolOff;
            }
            if (gva >= 0x10000000ull && gva < 0x12000000ull) {
                return gva - 0x10000000ull + 0x00400000ull;
            }
            return 0ull;
        };
        env.tic_pool_gpu_va = kTicPoolGpu;
        env.cbuf_ptrs[0][0] = cbuf0;
        env.cbuf_sizes[0][0] = sizeof(cbuf0);
        env.workgroup_size[0] = 32u;
        env.shared_mem_size = 0u;

        auto set_tic1 = [&](uint32_t w0, uint32_t w2, uint32_t w4, uint32_t w5, uint32_t w7) {
            uint32_t* t = reinterpret_cast<uint32_t*>(fm + kTicPoolOff + 32u);
            std::memset(t, 0, 32u);
            t[0] = w0;
            t[2] = w2;
            t[4] = w4;
            t[5] = w5;
            t[7] = w7;
        };

        // 2. Raw SUST (b.type == 3u) TIC format change: R16_FLOAT -> R32_UINT
        {
            const uint32_t sust_cs[8] = {
                0xffff7b9du, (3u << 29) | (4u << 8) | 255u, (4u << 9), 0u,
                0x0000794du, 0u, 0x03800000u, 0u,
            };
            const shader::ProgramView view{
                reinterpret_cast<const uint8_t*>(sust_cs), sizeof(sust_cs),
                0x300000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};

            set_tic1(0x1Bu | (7u << 7), 0u, 1u << 23, 1u << 31, 0u); // R16_FLOAT
            const auto st0 = shader::GetSpirvCompileStats();
            const auto r16 = shader::CompileCompute({view, {}, &env});
            const auto st1 = shader::GetSpirvCompileStats();
            CHECK(r16.ok && ValidateSpirv(r16.spirv), "raw SUST R16_FLOAT failed: %s", r16.error);
            CHECK(st1.cs_sass_compiles == st0.cs_sass_compiles + 1u, "raw SUST #1 compiled");
            CHECK(r16.bindings.size() == 1u && r16.bindings[0].type == 3u && r16.bindings[0].img_format == 0u,
                  "raw SUST R16_FLOAT binding metadata");

            const auto r16_hit = shader::CompileCompute({view, {}, &env});
            CHECK(r16_hit.ok && r16_hit.spirv == r16.spirv &&
                  shader::GetSpirvCompileStats().cs_sass_compiles == st1.cs_sass_compiles,
                  "raw SUST identical TIC must hit cache");

            set_tic1(0x03u | (4u << 7), 0u, 1u << 23, 1u << 31, 0u); // R32_UINT raw_view
            const auto r32 = shader::CompileCompute({view, {}, &env});
            const auto st2 = shader::GetSpirvCompileStats();
            CHECK(r32.ok && ValidateSpirv(r32.spirv), "raw SUST R32_UINT failed: %s", r32.error);
            CHECK(st2.cs_sass_compiles == st1.cs_sass_compiles + 1u,
                  "raw SUST TIC format change must invalidate cache");
            CHECK(r32.bindings.size() == 1u && r32.bindings[0].img_format == 5u &&
                  r32.spirv != r16.spirv,
                  "raw SUST R32_UINT must emit distinct raw SPIR-V");
        }

        // 3a. b.type == 2u unnormalized (tic2[23:21] != 0) TIC invalidation
        {
            const auto tex_cs = host::StoreFixture({
                0xff047b60u, (1u << 29) | (4u << 8) | 255u, (7u << 17) | (0xFu << 8) | 255u, 0u,
            });
            const shader::ProgramView view{
                reinterpret_cast<const uint8_t*>(tex_cs.data()), tex_cs.size() * sizeof(uint32_t),
                0x310000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};

            set_tic1(0x08u | (2u << 7), 0u, 1u << 23, 0u, 0u); // 2DRect normalized-bit clear, tic2=0
            const auto t_norm = shader::CompileCompute({view, {}, &env});
            const auto st1 = shader::GetSpirvCompileStats();
            CHECK(t_norm.ok && ValidateSpirv(t_norm.spirv), "TEX norm failed: %s", t_norm.error);
            CHECK(std::any_of(t_norm.bindings.begin(), t_norm.bindings.end(),
                              [](const auto& b) { return b.type == 2u; }),
                  "TEX norm must keep sampled-image binding");

            set_tic1(0x08u | (2u << 7), 1u << 21, 1u << 23, 0u, 0u); // unnormalized tic2[23:21] != 0
            const auto t_unnorm = shader::CompileCompute({view, {}, &env});
            const auto st2 = shader::GetSpirvCompileStats();
            CHECK(t_unnorm.ok && ValidateSpirv(t_unnorm.spirv), "TEX unnorm failed: %s", t_unnorm.error);
            CHECK(st2.cs_sass_compiles == st1.cs_sass_compiles + 1u &&
                  t_unnorm.spirv.size() > t_norm.spirv.size(),
                  "TIC tic2[23:21] unnormalized change must invalidate cache and emit size scaling");
        }

        // 3b. b.type == 2u MSAA (tic7[11:8] != 0) TIC invalidation
        {
            const auto txq_cs = host::StoreFixture({
                0xff047b6fu, (1u << 29) | (4u << 8) | 255u, (7u << 17) | (0xFu << 8) | 255u, 0u,
            });
            const shader::ProgramView view{
                reinterpret_cast<const uint8_t*>(txq_cs.data()), txq_cs.size() * sizeof(uint32_t),
                0x320000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};

            set_tic1(0x08u | (2u << 7), 0u, 1u << 23, 1u << 31, 0u); // non-MSAA 2D
            const auto q_1x = shader::CompileCompute({view, {}, &env});
            const auto st1 = shader::GetSpirvCompileStats();
            CHECK(q_1x.ok && ValidateSpirv(q_1x.spirv), "TXQ 1x failed: %s", q_1x.error);
            CHECK(std::any_of(q_1x.bindings.begin(), q_1x.bindings.end(),
                              [](const auto& b) { return b.type == 2u; }),
                  "TXQ 1x must keep sampled-image binding");

            set_tic1(0x08u | (2u << 7), 0u, 1u << 23, 1u << 31, 2u << 8); // MSAA 4x
            const auto q_ms = shader::CompileCompute({view, {}, &env});
            const auto st2 = shader::GetSpirvCompileStats();
            CHECK(q_ms.ok && ValidateSpirv(q_ms.spirv), "TXQ MSAA failed: %s", q_ms.error);
            CHECK(st2.cs_sass_compiles == st1.cs_sass_compiles + 1u && q_ms.spirv != q_1x.spirv,
                  "TIC tic7[11:8] MSAA change must invalidate cache");
        }

        // 4. Maxwell vtx_attrib_regs bit 6 (0x40u) cache invalidation
        {
            constexpr uint64_t kMxVsCpu = 0x00400000ull;
            constexpr uint64_t kMxVsGpu = 0x10000000ull;
            uint8_t vs_hdr[80]{};
            vs_hdr[0x37] = 0xF0u; // omap_systemb position xyzw
            std::memcpy(fm + kMxVsCpu, vs_hdr, sizeof(vs_hdr));
            const uint64_t mx_code[6] = {
                0ull,
                (0xEFD8ull << 48) | (255ull << 39) | (0x2FCull << 20) | (7ull << 16) | (255ull << 8) | 0ull,
                (0xEFD8ull << 48) | (255ull << 39) | (0ull << 20) | (7ull << 16) | (0ull << 8) | 1ull,
                (0xEFF0ull << 48) | (255ull << 39) | (0x70ull << 20) | (7ull << 16) | (255ull << 8) | 1ull,
                0ull,
                (0xE300ull << 48) | (7ull << 16) | 15ull,
            };
            std::memcpy(fm + kMxVsCpu + 80u, mx_code, sizeof(mx_code));

            shader::ShaderEnvContext mx_env{};
            mx_env.fastmem_base = fm;
            mx_env.is_maxwell_sass = true;
            mx_env.has_vtx_attribs = true;
            mx_env.vtx_attrib_regs[1] = 0u;

            const auto st0 = shader::GetSpirvCompileStats();
            const auto p1 = shader::CompileSwitch2GraphicsPairToSpirv(
                fm, kMxVsCpu, kMxVsGpu, 0ull, 0ull, &mx_env);
            const auto st1 = shader::GetSpirvCompileStats();
            CHECK(p1.ok && ValidateSpirv(p1.vs_spirv), "Maxwell indexed ALD VS #1 failed: %s", p1.error);
            CHECK(st1.gfx_sass_compiles == st0.gfx_sass_compiles + 1u, "Maxwell VS #1 compiled");

            const auto p1_hit = shader::CompileSwitch2GraphicsPairToSpirv(
                fm, kMxVsCpu, kMxVsGpu, 0ull, 0ull, &mx_env);
            CHECK(p1_hit.ok && p1_hit.vs_spirv == p1.vs_spirv &&
                  shader::GetSpirvCompileStats().gfx_sass_compiles == st1.gfx_sass_compiles,
                  "Maxwell VS identical vtx_attrib_regs must hit cache");

            mx_env.vtx_attrib_regs[1] = 0x40u; // constant-attribute bit 6 disables attrib 1
            const auto p2 = shader::CompileSwitch2GraphicsPairToSpirv(
                fm, kMxVsCpu, kMxVsGpu, 0ull, 0ull, &mx_env);
            const auto st2 = shader::GetSpirvCompileStats();
            CHECK(p2.ok && ValidateSpirv(p2.vs_spirv), "Maxwell indexed ALD VS #2 failed: %s", p2.error);
            CHECK(st2.gfx_sass_compiles == st1.gfx_sass_compiles + 1u &&
                  p2.vs_spirv != p1.vs_spirv,
                  "Maxwell vtx_attrib_regs bit 6 (0x40) change must invalidate cache");
        }

        munmap(fm_raw, kArenaSz);
    }
    std::printf("  PASS\n");
}

static void TestHleDrawParamsAndPackHalfRegressions() {
    std::printf("[TEST] HLE BaseVertex/BaseInstance (SM86+Maxwell) & PackHalf Finite Clamp...\n");

    auto verify_builtins_loaded = [](const std::vector<uint32_t>& spv, const char* tag) {
        constexpr uint32_t kBuiltInBaseVertex = 4424u;
        constexpr uint32_t kBuiltInBaseInstance = 4425u;
        uint32_t bv_var = 0u, bi_var = 0u;
        bool bv_loaded = false, bi_loaded = false;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 71u /*OpDecorate*/ && wc == 4u && spv[i + 2u] == 11u /*BuiltIn*/) {
                if (spv[i + 3u] == kBuiltInBaseVertex) bv_var = spv[i + 1u];
                if (spv[i + 3u] == kBuiltInBaseInstance) bi_var = spv[i + 1u];
            } else if (op == 61u /*OpLoad*/ && wc >= 4u) {
                if (bv_var != 0u && spv[i + 3u] == bv_var) bv_loaded = true;
                if (bi_var != 0u && spv[i + 3u] == bi_var) bi_loaded = true;
            }
            i += wc;
        }
        CHECK(bv_var != 0u && bi_var != 0u && bv_loaded && bi_loaded,
              "%s: expected BuiltIn BaseVertex & BaseInstance declared and loaded "
              "(bv_var=%u bv_load=%d bi_var=%u bi_load=%d)",
              tag, bv_var, bv_loaded ? 1 : 0, bi_var, bi_loaded ? 1 : 0);
    };

    // 1. SM86 + Maxwell vertex shaders reading HLE BaseVertex & BaseInstance from hle_cb_bank
    constexpr size_t kArenaSz = 0x01000000ull;
    void* fm_raw = mmap(nullptr, kArenaSz, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(fm_raw != MAP_FAILED, "mmap HLE draw params test arena");
    if (fm_raw != MAP_FAILED) {
        auto* fm = static_cast<uint8_t*>(fm_raw);
        constexpr uint64_t kSm86Vs = 0x00200000ull;
        constexpr uint64_t kMxVs = 0x00300000ull;

        uint8_t sm86_hdr[128]{};
        const uint32_t vs_c0 = 1u | (3u << 5) | (1u << 10);
        std::memcpy(sm86_hdr, &vs_c0, 4);
        sm86_hdr[0x37] = 0xF0u;
        std::memcpy(fm + kSm86Vs, sm86_hdr, sizeof(sm86_hdr));
        const uint32_t sm86_prog[4 * 4] = {
            0xff007b82u, (1u << 22) | (0x10u << 6), (4u << 9), 0u, // LDC R0, c[1][0x10]
            0xff017b82u, (1u << 22) | (0x14u << 6), (4u << 9), 0u, // LDC R1, c[1][0x14]
            0xff007322u, (0x70u << 8), 0xFFu | (1u << 10), 0u,     // AST a[0x70], R0, 2
            0x0000794du, 0u, 0x03800000u, 0u,                      // EXIT
        };
        std::memcpy(fm + kSm86Vs + 128u, sm86_prog, sizeof(sm86_prog));

        shader::ShaderEnvContext env{};
        env.fastmem_base = fm;
        env.has_hle_draw_params = true;
        env.hle_cb_bank = 1u;
        env.hle_bv_off = 0x10u;
        env.hle_bi_off = 0x14u;

        const auto sm86_pair = shader::CompileSwitch2GraphicsPairToSpirv(
            fm, kSm86Vs, kSm86Vs, 0ull, 0ull, &env);
        CHECK(sm86_pair.ok, "SM86 HLE draw params VS failed: %s", sm86_pair.error);
        if (sm86_pair.ok) {
            std::string err;
            CHECK(ValidateSpirv(sm86_pair.vs_spirv, &err), "SM86 HLE VS SPIR-V invalid: %s", err.c_str());
            verify_builtins_loaded(sm86_pair.vs_spirv, "SM86 HLE VS");
        }

        uint8_t mx_hdr[80]{};
        mx_hdr[0x37] = 0xF0u;
        std::memcpy(fm + kMxVs, mx_hdr, sizeof(mx_hdr));
        const uint64_t mx_prog[6] = {
            0ull,
            (0xEF90ull << 48) | (4ull << 48) | (1ull << 36) | (0x10ull << 20) | (7ull << 16) | (255ull << 8) | 0ull,
            (0xEF90ull << 48) | (4ull << 48) | (1ull << 36) | (0x14ull << 20) | (7ull << 16) | (255ull << 8) | 1ull,
            (0xEFF0ull << 48) | (1ull << 47) | (255ull << 39) | (0x70ull << 20) | (7ull << 16) | (255ull << 8) | 0ull,
            0ull,
            (0xE300ull << 48) | (7ull << 16) | 15ull,
        };
        std::memcpy(fm + kMxVs + 80u, mx_prog, sizeof(mx_prog));
        env.is_maxwell_sass = true;
        const auto mx_pair = shader::CompileSwitch2GraphicsPairToSpirv(
            fm, kMxVs, kMxVs, 0ull, 0ull, &env);
        CHECK(mx_pair.ok, "Maxwell HLE draw params VS failed: %s", mx_pair.error);
        if (mx_pair.ok) {
            std::string err;
            CHECK(ValidateSpirv(mx_pair.vs_spirv, &err), "Maxwell HLE VS SPIR-V invalid: %s", err.c_str());
            verify_builtins_loaded(mx_pair.vs_spirv, "Maxwell HLE VS");
        }

        munmap(fm_raw, kArenaSz);
    }

    // 2. PackHalf (round == 0, F2FP 0x23e) clamps finite 70000.0f -> 65504.0f (0x7bff) while keeping +Inf (0x7c00)
    {
        const auto pack_cs = host::StoreFixture({
            0x00017802u, 0x4788b800u, 0x00000f00u, 0x000fe200u, // MOV R1, 70000.0f
            0x00027802u, 0x7f800000u, 0x00000f00u, 0x000fe200u, // MOV R2, +Inf
            0x0204723eu, 0x00000001u, 0x00000000u, 0x00000000u, // F2FP.F16.F32.PACK_AB R4, R2, R1 (round=0)
        });
        shader::ShaderEnvContext env{};
        env.workgroup_size[0] = 32u;
        env.shared_mem_size = 0u;
        const shader::ProgramView view{
            reinterpret_cast<const uint8_t*>(pack_cs.data()),
            pack_cs.size() * sizeof(uint32_t),
            0x100000ull,
            shader::ProgramIsa::Sm86,
            shader::ProgramStage::Compute,
        };
        const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "F2FP PackHalf compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "F2FP PackHalf SPIR-V invalid: %s", err.c_str());

            bool has_clamp_max = false, has_inf_thresh = false, has_f16 = false, has_fconvert = false;
            size_t i = 5u;
            while (i < out.spirv.size()) {
                const uint32_t wc = out.spirv[i] >> 16;
                const uint32_t op = out.spirv[i] & 0xFFFFu;
                if (wc == 0u || i + wc > out.spirv.size()) break;
                if (op == 43u /*OpConstant*/ && wc == 4u) {
                    if (out.spirv[i + 3u] == 0x477fe000u) has_clamp_max = true;
                    if (out.spirv[i + 3u] == 0x7f800000u) has_inf_thresh = true;
                } else if (op == 22u /*OpTypeFloat*/ && wc >= 3u && out.spirv[i + 2u] == 16u) {
                    has_f16 = true;
                } else if (op == 115u /*OpFConvert*/) {
                    has_fconvert = true;
                }
                i += wc;
            }
            CHECK(has_clamp_max && has_inf_thresh && has_f16 && has_fconvert,
                  "PackHalf SPIR-V missing finite clamp / f16 convert (max=%d inf=%d f16=%d cvt=%d)",
                  has_clamp_max ? 1 : 0, has_inf_thresh ? 1 : 0,
                  has_f16 ? 1 : 0, has_fconvert ? 1 : 0);

            // Execute on Vulkan GPU via VkContext if available
            gpu::VkContext vk;
            if (vk.Init(false)) {
                constexpr uint32_t kBufBytes = 65536u;
                const VkDescriptorSetLayoutBinding spec[]{
                    {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
                VkDescriptorSetLayoutCreateInfo dsl_ci{};
                dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
                dsl_ci.bindingCount = 2;
                dsl_ci.pBindings = spec;
                VkDescriptorSetLayout ds_layout = VK_NULL_HANDLE;
                VkDescriptorPool ds_pool = VK_NULL_HANDLE;
                VkDescriptorSet ds = VK_NULL_HANDLE;
                VkBuffer buf = VK_NULL_HANDLE;
                VkDeviceMemory mem = VK_NULL_HANDLE;
                VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
                VkShaderModule smod = VK_NULL_HANDLE;
                VkPipeline pipe = VK_NULL_HANDLE;
                VkCommandPool cmd_pool = VK_NULL_HANDLE;
                VkFence fence = VK_NULL_HANDLE;
                void* mapped = nullptr;

                const VkDescriptorPoolSize pool_sizes[]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
                VkDescriptorPoolCreateInfo dp_ci{};
                dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                dp_ci.maxSets = 1;
                dp_ci.poolSizeCount = 2;
                dp_ci.pPoolSizes = pool_sizes;

                VkBufferCreateInfo b_ci{};
                b_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                b_ci.size = 2u * kBufBytes;
                b_ci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                if (vk.CreateDescriptorSetLayout(vk.device, &dsl_ci, nullptr, &ds_layout) == VK_SUCCESS &&
                    vk.CreateDescriptorPool(vk.device, &dp_ci, nullptr, &ds_pool) == VK_SUCCESS &&
                    vk.CreateBuffer(vk.device, &b_ci, nullptr, &buf) == VK_SUCCESS) {
                    VkDescriptorSetAllocateInfo ds_ai{};
                    ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                    ds_ai.descriptorPool = ds_pool;
                    ds_ai.descriptorSetCount = 1;
                    ds_ai.pSetLayouts = &ds_layout;

                    VkMemoryRequirements req{};
                    vk.GetBufferMemoryRequirements(vk.device, buf, &req);
                    const uint32_t mt = vk.FindMemoryType(
                        req.memoryTypeBits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                    VkMemoryAllocateInfo ma_ci{};
                    ma_ci.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    ma_ci.allocationSize = req.size;
                    ma_ci.memoryTypeIndex = mt;

                    if (mt != UINT32_MAX &&
                        vk.AllocateDescriptorSets(vk.device, &ds_ai, &ds) == VK_SUCCESS &&
                        vk.AllocateMemory(vk.device, &ma_ci, nullptr, &mem) == VK_SUCCESS &&
                        vk.BindBufferMemory(vk.device, buf, mem, 0) == VK_SUCCESS &&
                        vk.MapMemory(vk.device, mem, 0, b_ci.size, 0, &mapped) == VK_SUCCESS) {
                        auto* words = static_cast<uint32_t*>(mapped);
                        std::memset(words, 0, 2u * kBufBytes);
                        words[12] = 0x10000004u;
                        words[14] = kBufBytes - 4u;

                        const VkDescriptorBufferInfo ubo_info{buf, 0u, kBufBytes};
                        const VkDescriptorBufferInfo ssbo_info{buf, kBufBytes, kBufBytes};
                        VkWriteDescriptorSet writes[2]{};
                        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        writes[0].dstSet = ds;
                        writes[0].dstBinding = 0;
                        writes[0].descriptorCount = 1;
                        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                        writes[0].pBufferInfo = &ubo_info;
                        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        writes[1].dstSet = ds;
                        writes[1].dstBinding = 1;
                        writes[1].descriptorCount = 1;
                        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        writes[1].pBufferInfo = &ssbo_info;
                        vk.UpdateDescriptorSets(vk.device, 2, writes, 0, nullptr);

                        VkPipelineLayoutCreateInfo pl_ci{};
                        pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
                        pl_ci.setLayoutCount = 1;
                        pl_ci.pSetLayouts = &ds_layout;

                        VkShaderModuleCreateInfo sm_ci{};
                        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                        sm_ci.pCode = out.spirv.data();
                        sm_ci.codeSize = out.spirv.size() * sizeof(uint32_t);

                        VkCommandPoolCreateInfo cp_ci{};
                        cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
                        cp_ci.queueFamilyIndex = vk.graphics_queue_family;

                        VkFenceCreateInfo f_ci{};
                        f_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

                        if (vk.CreatePipelineLayout(vk.device, &pl_ci, nullptr, &pipe_layout) == VK_SUCCESS &&
                            vk.CreateShaderModule(vk.device, &sm_ci, nullptr, &smod) == VK_SUCCESS &&
                            vk.CreateCommandPool(vk.device, &cp_ci, nullptr, &cmd_pool) == VK_SUCCESS &&
                            vk.CreateFence(vk.device, &f_ci, nullptr, &fence) == VK_SUCCESS) {
                            VkComputePipelineCreateInfo cpi{};
                            cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                            cpi.layout = pipe_layout;
                            cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                            cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                            cpi.stage.module = smod;
                            cpi.stage.pName = "main";

                            VkCommandBuffer cmd = VK_NULL_HANDLE;
                            VkCommandBufferAllocateInfo cb_ai{};
                            cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                            cb_ai.commandPool = cmd_pool;
                            cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                            cb_ai.commandBufferCount = 1;

                            if (vk.CreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe) == VK_SUCCESS &&
                                vk.AllocateCommandBuffers(vk.device, &cb_ai, &cmd) == VK_SUCCESS) {
                                VkCommandBufferBeginInfo bi{};
                                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                                vk.BeginCommandBuffer(cmd, &bi);
                                vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                                vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout,
                                                         0, 1, &ds, 0, nullptr);
                                vk.CmdDispatch(cmd, 1, 1, 1);
                                VkMemoryBarrier mb{};
                                mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                                mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                                vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                      VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                                vk.EndCommandBuffer(cmd);

                                VkSubmitInfo si{};
                                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                                si.commandBufferCount = 1;
                                si.pCommandBuffers = &cmd;
                                CHECK(vk.QueueSubmit(vk.graphics_queue, 1, &si, fence) == VK_SUCCESS,
                                      "PackHalf Vulkan submit failed");
                                vk.WaitFence(fence);
                                const uint32_t got = words[kBufBytes / 4u + 1u];
                                CHECK(got == 0x7c007bffu,
                                      "PackHalf finite 70000.0f / +Inf expected 0x7c007bff, got 0x%08x", got);
                            }
                        }
                    }
                }
                if (mapped) vk.UnmapMemory(vk.device, mem);
                if (fence) vk.DestroyFence(vk.device, fence, nullptr);
                if (cmd_pool) vk.DestroyCommandPool(vk.device, cmd_pool, nullptr);
                if (pipe) vk.DestroyPipeline(vk.device, pipe, nullptr);
                if (smod) vk.DestroyShaderModule(vk.device, smod, nullptr);
                if (pipe_layout) vk.DestroyPipelineLayout(vk.device, pipe_layout, nullptr);
                if (ds_pool) vk.DestroyDescriptorPool(vk.device, ds_pool, nullptr);
                if (ds_layout) vk.DestroyDescriptorSetLayout(vk.device, ds_layout, nullptr);
                if (buf) vk.DestroyBuffer(vk.device, buf, nullptr);
                if (mem) vk.FreeMemory(vk.device, mem, nullptr);
                vk.Shutdown();
            }
        }
    }
    std::printf("  PASS\n");
}

void TestNativeHwFtzAndV2F16() {
    std::printf("[TEST] Native PS5-RADV hw_ftz_f32 + non-FTZ FRND/FMNMX + DenormPreserve64 + native v2f16...\n");
    const auto saved_fc = shader::native_cache::GetHostFloatControls();
    shader::HostFloatControls ps5_fc{};
    ps5_fc.fp16_shared_with_fp64 = true;
    ps5_fc.fp16_independent_of_fp32 = true;
    ps5_fc.fp16_denorm_preserve = true;
    ps5_fc.fp32_denorm_preserve = true;
    ps5_fc.fp64_denorm_preserve = true;
    ps5_fc.fp16_denorm_flush = true;
    ps5_fc.fp32_denorm_flush = true;
    ps5_fc.fp16_rounding_rte = true;
    ps5_fc.fp64_rounding_rte = true;
    ps5_fc.fp16_signed_zero_nan_preserve = true;
    ps5_fc.fp32_signed_zero_nan_preserve = true;
    ps5_fc.fp64_signed_zero_nan_preserve = true;
    shader::SetHostFloatControls(ps5_fc);

    struct Instruction { uint32_t words[4]; };
    constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
    // LDC.64 R10, c[0][0x00] (SSBO base)
    constexpr Instruction kLdcBase{{0x000a7b82u | (255u << 24), 0u, (5u << 9), 0u}};
    // LDG.E.64 R0, [R10 + 0] (loads R0, R1)
    constexpr Instruction kLdg01{{0x0a007981u, 0u, (5u << 9), 0u}};
    // LDG.E.64 R2, [R10 + 8] (loads R2, R3)
    constexpr Instruction kLdg23{{0x0a027981u, (8u << 8), (5u << 9), 0u}};
    // FADD.FTZ R4, R0, R1 (alu=0x021, form=1, bit80=1 -> w2 bit16)
    constexpr Instruction kFaddFtz{{0x00047221u, 1u, (1u << 16), 0u}};
    // Non-FTZ FADD.SAT R4, RZ, R4 (alu=0x021, form=1, ra=255, sat=1(bit77 -> w2 bit13), rnd=0, bit80=0)
    constexpr Instruction kFaddSatZeroNoFtz{{0xff047221u, 4u, (1u << 13), 0u}};
    // Non-FTZ FSET.LT.AND R5, R4, R1, PT (alu=0x00a, form=1, cmp=1(bits76..79 -> w2 bits12..15), pred=7(bits87..90 -> w2 bits23..26))
    constexpr Instruction kFsetNoFtz{{0x0405720au, 1u, (1u << 12) | (7u << 23), 0u}};
    // Non-FTZ FSETP.GT.AND P0, PT, R4, R1, PT (alu=0x00b, form=1, cmp=4, pd0=0(w2 bits17..19), pd1=7(w2 bits20..22), pred=7(w2 bits23..26))
    constexpr Instruction kFsetpNoFtz{{0x0400720bu, 1u, (4u << 12) | (7u << 20) | (7u << 23), 0u}};
    // Non-FTZ F2F.F32.F32 R5, R5 (alu=0x104, form=1, src=2(w2 bits20..21), dst=2(w2 bits11..12), bit80=0)
    constexpr Instruction kF2fNoFtz{{0x00057304u, 5u, (2u << 11) | (2u << 20), 0u}};
    // FMNMX R5, R4, R1, PT (alu=0x009, form=1, bit80=0 non-FTZ, pred=7 in bits87..90 -> w2 bits23..26)
    constexpr Instruction kFmnmxNoFtz{{0x04057209u, 1u, (7u << 23), 0u}};
    // FRND.F32.F32.FLOOR R6, R5 (alu=0x107, form=1, src=2(bits84..85), dst=2(bits75..76), rnd=1(bits78..79), bit80=0)
    constexpr Instruction kFrndFloorNoFtz{{0x00067307u, 5u, (2u << 11) | (1u << 14) | (2u << 20), 0u}};
    // HADD2 R7, R2, R3 (alu=0x030, form=1, native v2f16)
    constexpr Instruction kHadd2{{0x02077230u, 3u, 0u, 0u}};
    // DADD R8, R0, R2 (alu=0x029, form=1, uses F64 alongside F16 -> requires DenormPreserve 64 on RADV!)
    constexpr Instruction kDadd{{0x00087229u, 2u, 0u, 0u}};
    // STG.E.128 [R10 + 16], R4 (writes R4..R7) and STG.E.64 [R10 + 32], R8
    constexpr Instruction kStg4{{0x0a007986u, 4u | (16u << 8), (6u << 9), 0u}};
    constexpr Instruction kStg8{{0x0a007986u, 8u | (32u << 8), (5u << 9), 0u}};

    const Instruction prog[] = {
        kLdcBase, kLdg01, kLdg23, kFaddFtz, kFaddSatZeroNoFtz, kFsetNoFtz, kFsetpNoFtz, kF2fNoFtz,
        kFmnmxNoFtz, kFrndFloorNoFtz, kHadd2, kDadd, kStg4, kStg8, kExit,
    };
    shader::ShaderEnvContext env{};
    env.workgroup_size[0] = 32u;
    const shader::ProgramView view{
        reinterpret_cast<const uint8_t*>(prog), sizeof(prog),
        0x10002000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
    };
    const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
    CHECK(out.ok, "PS5-RADV hw_ftz_f32 + v2f16 + f64 compile failed: %s", out.error);
    if (out.ok) {
        std::string serr;
        CHECK(ValidateSpirv(out.spirv, &serr), "PS5-RADV hw_ftz_f32 SPIR-V invalid: %s", serr.c_str());
        bool has_ftz32 = false, has_dp16 = false, has_dp64 = false, has_fadd_vec = false;
        uint32_t fconvert_cnt = 0u;
        const auto& w = out.spirv;
        for (size_t i = 5u; i < w.size();) {
            const uint32_t wc = w[i] >> 16;
            const uint32_t op = w[i] & 0xFFFFu;
            if (wc == 0u || i + wc > w.size()) break;
            if (op == 16u /* OpExecutionMode */ && wc >= 4u) {
                if (w[i + 2u] == 4460u /* DenormFlushToZero */ && w[i + 3u] == 32u) has_ftz32 = true;
                if (w[i + 2u] == 4459u /* DenormPreserve */ && w[i + 3u] == 16u) has_dp16 = true;
                if (w[i + 2u] == 4459u /* DenormPreserve */ && w[i + 3u] == 64u) has_dp64 = true;
            } else if (op == 115u /* OpFConvert */) {
                ++fconvert_cnt;
            } else if (op == 129u /* OpFAdd */) {
                has_fadd_vec = true;
            }
            i += wc;
        }
        CHECK(has_ftz32, "Expected DenormFlushToZero 32 on PS5-RADV float controls");
        CHECK(has_dp16 && has_dp64, "Expected DenormPreserve 16 and 64 when F16+F64 share mode (16=%d 64=%d)",
              has_dp16 ? 1 : 0, has_dp64 ? 1 : 0);
        CHECK(has_fadd_vec && fconvert_cnt == 0u,
              "Expected native v2f16 OpFAdd without OpFConvert (fadd=%d fconv=%u)",
              has_fadd_vec ? 1 : 0, fconvert_cnt);
    }
    // Negative check: general non-FTZ FADD (ra != RZ) must STILL suppress DenormFlushToZero 32.
    {
        constexpr Instruction kFaddGenNoFtz{{0x00047221u, 1u, 0u, 0u}};
        const Instruction prog_neg[] = {kLdcBase, kLdg01, kFaddFtz, kFaddGenNoFtz, kStg4, kExit};
        const shader::ProgramView view_neg{
            reinterpret_cast<const uint8_t*>(prog_neg), sizeof(prog_neg),
            0x10002100ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
        };
        const auto out_neg = shader::CompileComputeWith({view_neg, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out_neg.ok, "general non-FTZ FADD compile failed: %s", out_neg.error);
        if (out_neg.ok) {
            bool has_ftz32 = false;
            const auto& w = out_neg.spirv;
            for (size_t i = 5u; i < w.size();) {
                const uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
                if (wc == 0u || i + wc > w.size()) break;
                if (op == 16u && wc >= 4u && w[i + 2u] == 4460u && w[i + 3u] == 32u) has_ftz32 = true;
                i += wc;
            }
            CHECK(!has_ftz32, "General non-FTZ FADD must suppress DenormFlushToZero 32");
        }
    }
    // Positive selective hw_ftz_f32_ check: FTZ-dominant shader (>=4:1 ratio, <=32 non-FTZ ops)
    // with a non-FTZ FSWZADD (0x822) must enable DenormFlushToZero 32 and lower the non-FTZ op
    // with pure-integer F32<->F64 helpers (zero OpFConvert) while passing spirv-val.
    {
        constexpr Instruction kFswzaddNoFtz{{0x00047822u, 0x00000001u, 0x00000001u, 0u}}; // op=0x822, D=4, A=0, B=0, C=1, !FTZ
        const Instruction prog_sel[] = {
            kLdcBase, kLdg01, kFaddFtz, kFaddFtz, kFaddFtz, kFaddFtz, kFswzaddNoFtz, kStg4, kExit
        };
        const shader::ProgramView view_sel{
            reinterpret_cast<const uint8_t*>(prog_sel), sizeof(prog_sel),
            0x10002140ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
        };
        const auto out_sel = shader::CompileComputeWith({view_sel, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out_sel.ok, "selective hw_ftz_f32_ compile failed: %s", out_sel.error);
        if (out_sel.ok) {
            std::string serr;
            CHECK(ValidateSpirv(out_sel.spirv, &serr), "selective hw_ftz_f32_ SPIR-V invalid: %s", serr.c_str());
            bool has_ftz32 = false;
            uint32_t fconv_cnt = 0u;
            const auto& w = out_sel.spirv;
            for (size_t i = 5u; i < w.size();) {
                const uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
                if (wc == 0u || i + wc > w.size()) break;
                if (op == 16u && wc >= 4u && w[i + 2u] == 4460u && w[i + 3u] == 32u) has_ftz32 = true;
                else if (op == 115u /* OpFConvert */) ++fconv_cnt;
                i += wc;
            }
            CHECK(has_ftz32, "Expected selective DenormFlushToZero 32 on 4:1 FTZ-dominant shader");
            CHECK(fconv_cnt == 0u, "Selective hw_ftz_f32_ must avoid OpFConvert (got %u)", fconv_cnt);
        }
    }
    // Verify K=16 HMMA uses a DontUnroll packed-FP16 Shuffle + FMA loop (zero call-site VGPR hoarding)
    // and passes spirv-val cleanly.
    {
        // HMMA.16816.F16 R4, R0, R2, R255 (op=0x23c, wide=bit75 -> w2 bit11, A=R0..R3, B=R2..R3, C=RZ)
        constexpr Instruction kHmma16{{0x0004723cu, 2u, (1u << 11) | 0xFFu, 0u}};
        const Instruction prog_hmma[] = {kLdcBase, kLdg01, kLdg23, kHmma16, kStg4, kExit};
        const shader::ProgramView view_hmma{
            reinterpret_cast<const uint8_t*>(prog_hmma), sizeof(prog_hmma),
            0x10002200ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
        };
        const auto out_h = shader::CompileComputeWith({view_hmma, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out_h.ok, "HMMA K=16 compile failed: %s", out_h.error);
        if (out_h.ok) {
            std::string serr;
            CHECK(ValidateSpirv(out_h.spirv, &serr), "HMMA K=16 SPIR-V invalid: %s", serr.c_str());
            bool has_shuffle = false, has_dont_unroll = false, has_f16 = false;
            const auto& w = out_h.spirv;
            for (size_t i = 5u; i < w.size();) {
                const uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
                if (wc == 0u || i + wc > w.size()) break;
                if (op == 345u /* OpGroupNonUniformShuffle */) has_shuffle = true;
                if (op == 246u /* OpLoopMerge */ && wc >= 4u && (w[i + 3u] & 2u /* DontUnroll */) != 0u) {
                    has_dont_unroll = true;
                }
                if (op == 22u /* OpTypeFloat */ && wc >= 3u && w[i + 2u] == 16u) has_f16 = true;
                i += wc;
            }
            CHECK(has_shuffle && has_dont_unroll && has_f16,
                  "HMMA helper must use DontUnroll packed-FP16 OpGroupNonUniformShuffle loop");
        }
    }
    // Verify SM86 STG.E.U16 and STG.E.U8 emit native 16/8-bit SSBO OpStore with ZERO OpAtomicCompareExchange.
    {
        // STG.E.U16 [R0], R2 (kind=2 -> w2 bit9=1, w2 bit10=0) and STG.E.U8 [R0+4], R2 (kind=0)
        constexpr Instruction kStgU16{{0x00007386u, 0x00000200u, (2u << 9), 0u}};
        constexpr Instruction kStgU8 {{0x00007386u, 0x00040200u, (0u << 9), 0u}};
        const Instruction prog_narrow[] = {kLdcBase, kLdg01, kStgU16, kStgU8, kExit};
        const shader::ProgramView view_n{
            reinterpret_cast<const uint8_t*>(prog_narrow), sizeof(prog_narrow),
            0x10002300ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
        };
        const auto out_n = shader::CompileComputeWith({view_n, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out_n.ok, "Native 8/16-bit STG compile failed: %s", out_n.error);
        if (out_n.ok) {
            std::string serr;
            CHECK(ValidateSpirv(out_n.spirv, &serr), "Native 8/16-bit STG SPIR-V invalid: %s", serr.c_str());
            uint32_t cas_cnt = 0u, uconv_cnt = 0u, coherent_cnt = 0u;
            const auto& w = out_n.spirv;
            for (size_t i = 5u; i < w.size();) {
                const uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
                if (wc == 0u || i + wc > w.size()) break;
                if (op == 230u /* OpAtomicCompareExchange */) ++cas_cnt;
                if (op == 113u /* OpUConvert */) ++uconv_cnt;
                if (op == 71u /* OpDecorate */ && wc >= 3u && w[i + 2u] == 22u /* Coherent */) ++coherent_cnt;
                if (op == 72u /* OpMemberDecorate */ && wc >= 4u && w[i + 3u] == 22u /* Coherent */) ++coherent_cnt;
                i += wc;
            }
            CHECK(cas_cnt == 0u, "Native 8/16-bit SSBO store must not emit OpAtomicCompareExchange (got %u)", cas_cnt);
            CHECK(uconv_cnt >= 2u, "Native 8/16-bit SSBO store must emit OpUConvert for U16 and U8 (got %u)", uconv_cnt);
            CHECK(coherent_cnt == 0u, "Plain non-atomic 8/16-bit SSBO store must not emit Coherent (got %u)", coherent_cnt);
        }
    }
    shader::SetHostFloatControls(saved_fc);
    std::printf("  PASS\n");
}

void TestMeasureShaderProgramBytesPaged() {
    std::printf("[TEST] Page-aware MeasureShaderProgramBytesPaged (tiny CS + page-crossing GFX + BRX fallback)...\n");
    constexpr uint64_t kCpuBase = 0x200000ull;
    std::vector<uint8_t> mem(0x208000u, 0u);
    auto write_insn = [&](uint64_t cva, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
        const uint32_t words[4] = {w0, w1, w2, w3};
        std::memcpy(mem.data() + cva, words, 16u);
    };
    // 1) Tiny 64-byte compute shader (3 NOPs + EXIT) followed by garbage at +64..+2048.
    const uint64_t cs_cva = kCpuBase + 0x1000ull;
    write_insn(cs_cva + 0u,  0x00007918u, 0u, 0u, 0u);
    write_insn(cs_cva + 16u, 0x00007918u, 0u, 0u, 0u);
    write_insn(cs_cva + 32u, 0x00007918u, 0u, 0u, 0u);
    write_insn(cs_cva + 48u, 0x0000794du, 0u, 0x03800000u, 0u); // EXIT
    std::memset(mem.data() + cs_cva + 64u, 0xA5, 2000u);
    const size_t cs_sz = shader::native_cache::MeasureShaderProgramBytesPaged(
        mem.data(), 0x80001000ull, cs_cva, nullptr, nullptr, /*is_compute=*/true, /*is_maxwell=*/false);
    CHECK(cs_sz == 64u, "Tiny CS must measure exact 64 bytes (not 2048), got %zu", cs_sz);

    // 2) Graphics SM86 shader (128B header) straddling a 4 KiB GPU VA boundary across non-contiguous CPU pages.
    struct MapPair { uint64_t g0, c0, g1, c1; };
    const MapPair mp{0x90000000ull, kCpuBase + 0x2000ull, 0x90001000ull, kCpuBase + 0x5000ull};
    auto tr = [](uint64_t gva, void* u) -> uint64_t {
        const auto* m = static_cast<const MapPair*>(u);
        if ((gva & ~0xFFFull) == m->g0) return m->c0 + (gva & 0xFFFull);
        if ((gva & ~0xFFFull) == m->g1) return m->c1 + (gva & 0xFFFull);
        return 0ull;
    };
    // Place start at g0 + 0xF70: 128B header ends at g0 + 0xFF0; insn0 at +0xFF0 (page0), insn1 (EXIT) at g1 + 0x000 (page1).
    write_insn(mp.c0 + 0xFF0u, 0x00007918u, 0u, 0u, 0u);
    write_insn(mp.c1 + 0x000u, 0x0000794du, 0u, 0x03800000u, 0u);
    const size_t gfx_sz = shader::native_cache::MeasureShaderProgramBytesPaged(
        mem.data(), mp.g0 + 0xF70ull, mp.c0 + 0xF70ull, tr, const_cast<MapPair*>(&mp), false, false);
    CHECK(gfx_sz == 160u, "Page-crossing GFX shader must measure 128+32=160 bytes, got %zu", gfx_sz);

    // 3) Shader with BRX (0x949) must return 0 so caller falls back to conservative 2048B stamp.
    const uint64_t brx_cva = kCpuBase + 0x6000ull;
    write_insn(brx_cva + 0u,  0x00007949u, 0u, 0u, 0u);
    write_insn(brx_cva + 16u, 0x0000794du, 0u, 0x03800000u, 0u);
    const size_t brx_sz = shader::native_cache::MeasureShaderProgramBytesPaged(
        mem.data(), 0xA0006000ull, brx_cva, nullptr, nullptr, true, false);
    CHECK(brx_sz == 0u, "BRX shader must return 0 for fallback stamp, got %zu", brx_sz);
    std::printf("  PASS\n");
}

void TestShaderGvaSpanInvalidation() {
    std::printf("[TEST] Shader GVA Span Invalidation (no false gap invalidation)...\n");
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    const uint64_t gva_a = 0x141a00000ull;
    const uint64_t gva_b = 0x1c3900000ull;
    gpu::ParallelRecorder::AddMergedShaderSpan(spans, gva_a, gva_a + 0x10000ull);
    gpu::ParallelRecorder::AddMergedShaderSpan(spans, gva_a + 0x12000ull, gva_a + 0x20000ull);
    gpu::ParallelRecorder::AddMergedShaderSpan(spans, gva_b, gva_b + 0x8000ull);
    CHECK(spans.size() == 2u, "Expected 2 disjoint shader heap spans, got %zu", spans.size());
    const uint64_t min_g = gva_a;
    const uint64_t max_g = gva_b + 0x8000ull;
    // Unrelated VA inside the 2 GiB gap between heap A and heap B must not overlap.
    const std::pair<uint64_t, uint64_t> gap_range{0x180000000ull, 0x100000ull};
    CHECK(!gpu::ParallelRecorder::HasShaderSpanOverlap(spans, min_g, max_g, &gap_range, 1u),
          "Unrelated VA inside shader heap gap must not trigger VerifyCachedShaders");
    // Overlapping VA inside heap A or heap B must trigger invalidation.
    const std::pair<uint64_t, uint64_t> hit_a{gva_a + 0x14000ull, 0x1000ull};
    const std::pair<uint64_t, uint64_t> hit_b{gva_b + 0x7000ull, 0x2000ull};
    CHECK(gpu::ParallelRecorder::HasShaderSpanOverlap(spans, min_g, max_g, &hit_a, 1u),
          "Overlapping range in shader heap A must trigger VerifyCachedShaders");
    CHECK(gpu::ParallelRecorder::HasShaderSpanOverlap(spans, min_g, max_g, &hit_b, 1u),
          "Overlapping range in shader heap B must trigger VerifyCachedShaders");
    std::printf("  PASS\n");
}

void TestLazyGpuOnlyReadbackEligibility() {
    std::printf("[Test] Lazy GpuOnly SSBO readback eligibility guards...\n");
    gpu::ParallelRecorder::LazyGpuOnlyState base{};
    base.read_watcher_active = true;
    base.allow_passive_ovl = true;
    base.capture_active = false;
    base.sync_mode = 1u;
    base.readback_preempt = 1u;
    base.gpu_written = true;
    base.host_va0 = 0x50000000ull;
    base.size = 65536u;
    base.gw_drain_count = 4u;
    base.cur_frame = 100u;

    CHECK(gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(base),
          "Steady-state large pure GpuOnly SSBO must be eligible for lazy readback skip");
    {
        auto s = base; s.read_watcher_active = false;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Detached/overflowed SsboReadWatcher must never defer GPU->CPU readbacks");
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyPageSkipEligible(s),
              "Detached/overflowed SsboReadWatcher must never skip per-16KiB-page readbacks");
    }
    {
        auto s = base; s.allow_passive_ovl = false;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Non-overlap mode must never defer GPU->CPU readbacks");
    }
    {
        auto s = base; s.capture_active = true;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Capture frame must never defer GPU->CPU readbacks");
    }
    {
        auto s = base; s.sync_mode = 0u;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Strict sync_mode=0 must never defer GPU->CPU readbacks");
    }
    {
        auto s = base; s.readback_preempt = 0u;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "readback_preempt=0 must disable lazy GPU-only deferral");
    }
    {
        auto s = base; s.size = 16384u;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Compact <=16 KiB SSBO must always drain for feedback-oscillation and CPU query safety");
    }
    {
        auto s = base; s.gw_drain_count = 3u;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Warmup SSBO (<4 drains) must always drain");
    }
    {
        auto s = base; s.last_eff_vis_cpu_visible = true;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "CpuVisibleStrict SSBO must never defer");
    }
    {
        auto s = base; s.feedback_osc_locked = true;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Feedback-oscillation-locked SSBO must never defer");
    }
    {
        auto s = base; s.tex_alias_sync = true;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Texture-aliased SSBO must never defer");
    }
    {
        auto s = base; s.last_cpu_write_frame = 90u; s.cur_frame = 100u;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Recently CPU-written SSBO must never whole-entry defer");
        CHECK(gpu::ParallelRecorder::IsLazyGpuOnlyPageSkipEligible(s),
              "Hybrid GpuOnly SSBO with recent CPU write on a subset of pages remains eligible for per-16KiB-page skip");
        s.cur_frame = 107u;
        CHECK(gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "SSBO with >16 frames since last CPU write becomes eligible");
    }
    // Exercise the PersistentSsboEntry production overload directly so struct field additions
    // can never silently shift positional initializers.
    CHECK(gpu::ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
              /*read_watcher_active=*/true, /*size=*/65536u, /*gw_drain_count=*/4u,
              /*last_cpu_write_frame=*/0u, /*cur_frame=*/100u),
          "PersistentSsboEntry overload must accept steady-state 64 KiB GpuOnly SSBO with read watcher");
    CHECK(gpu::ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
              /*read_watcher_active=*/false, /*size=*/131072u, /*gw_drain_count=*/8u,
              /*last_cpu_write_frame=*/0u, /*cur_frame=*/100u),
          "PersistentSsboEntry overload must accept steady-state >64 KiB GpuOnly SSBO without read watcher");
    CHECK(!gpu::ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
              /*read_watcher_active=*/false, /*size=*/4096u, /*gw_drain_count=*/8u,
              /*last_cpu_write_frame=*/0u, /*cur_frame=*/100u),
          "PersistentSsboEntry overload must keep <=4 KiB compact query SSBO drained without read watcher");
    CHECK(gpu::ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
              /*read_watcher_active=*/false, /*size=*/8192u, /*gw_drain_count=*/8u,
              /*last_cpu_write_frame=*/0u, /*cur_frame=*/100u),
          "PersistentSsboEntry overload must accept steady-state >4 KiB pure GpuOnly SSBO without CPU writes");
    CHECK(!gpu::ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
              /*read_watcher_active=*/false, /*size=*/65536u, /*gw_drain_count=*/8u,
              /*last_cpu_write_frame=*/50u, /*cur_frame=*/100u),
          "PersistentSsboEntry overload must keep CPU-written <=64 KiB SSBO drained without read watcher");
    CHECK(!gpu::ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
              /*read_watcher_active=*/false, /*size=*/131072u, /*gw_drain_count=*/8u,
              /*last_cpu_write_frame=*/0u, /*cur_frame=*/100u, /*tex_alias_sync=*/true),
          "PersistentSsboEntry overload must reject tex_alias_sync SSBO");
    std::printf("  PASS\n");
}

void TestWarmupProbeWritePolicy() {
    std::printf("[Test] Warmup probe write policy guards...\n");
    gpu::ParallelRecorder::WarmupProbeState base{};
    base.allow_passive_ovl = true;
    base.use_read_watch = false;
    base.steady_rendering = true;
    base.has_compute_writer = true;
    base.gw_drain_count = 0u;
    base.size = 4096u;
    base.valid_cpu_va = true;

    CHECK(!gpu::ParallelRecorder::ShouldWarmupProbeWrite(base),
          "Steady-state clean streaming compute SSBO under passive overlap without read-watch must skip warmup probe stall");
    {
        auto s = base; s.gw_drain_count = 10u; s.rb_df = 45u;
        CHECK(!gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Steady-state returning clean compute SSBO (rb_df > 30) must skip sporadic warmup probe stall");
    }
    {
        auto s = base; s.steady_rendering = false;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Boot/loading/transition (!steady_rendering) must preserve strict warmup probe sync");
        s.gw_drain_count = 10u; s.rb_df = 45u;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Boot/loading/transition sporadic compact compute SSBO must preserve strict warmup probe sync");
    }
    {
        auto s = base; s.use_read_watch = true;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Active read-watcher runs must preserve strict warmup probe sync");
    }
    {
        auto s = base; s.is_dma_copy_rb = true;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "DMA copy readback SSBO must preserve strict warmup probe sync");
    }
    {
        auto s = base; s.tex_alias_sync = true;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Texture-aliased SSBO must preserve strict warmup probe sync");
    }
    {
        auto s = base; s.feedback_osc_locked = true;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Feedback-oscillation-locked SSBO must preserve strict warmup probe sync");
    }
    {
        auto s = base; s.cpu_read_tier = 1u;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "SSBO with observed CPU read tier must preserve strict warmup probe sync");
    }
    {
        auto s = base; s.steady_rendering = false; s.has_compute_writer = false;
        CHECK(!gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Graphics-only clean SSBO under passive overlap without read-watch keeps nocs_passive_skip");
    }
    {
        auto s = base; s.horizon_gpu_only = true; s.steady_rendering = false;
        CHECK(!gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Horizon GPU-only SSBO never triggers warmup probe write");
    }
    {
        auto s = base; s.allow_passive_ovl = false;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Non-overlap mode must keep strict warmup probe sync");
    }
    std::printf("  PASS\n");
}

void TestWave9Regressions() {
    std::printf("[Test] Wave 9 regressions (G8R24 stencil TIC, legacy fixed-fnc varying, non-WG MEMBAR)...\n");
    // 1. G8R24 (0x0D) / G24R8 (0x0E) depth-stencil TIC detection and swizzled UINT channel extraction.
    CHECK(gpu::tegra::IsDepthStencilTicFormat(0x0Du), "0x0D (G8R24) must be depth/stencil TIC format");
    CHECK(gpu::tegra::IsDepthStencilTicFormat(0x0Eu), "0x0E (G24R8) must be depth/stencil TIC format");
    CHECK(gpu::tegra::TicSampledCompType(0x601a510du) == 4u,
          "G8R24 stencil view (swiz.x=G, G=UINT) must report UINT comp_type=4");
    CHECK(gpu::tegra::NormalizeTicSwizzleForFormat(0xc03u, VK_FORMAT_D24_UNORM_S8_UINT, true, 0x0Du, true) == 0xe02u,
          "G8R24 stencil swizzle (G,0,0,1i) must normalize to (R,0,0,1f)=0xe02");

    // 2. Legacy fixed-function varying decoder (Color[0..3], Fog, FixedFncTexture[0..9]).
    unsigned lv = 99u, lc = 99u;
    CHECK(shader::native::DecodeLegacyVarying(0x280u, lv, lc) && lv == 0u && lc == 0u, "Color0.r decode");
    CHECK(shader::native::DecodeLegacyVarying(0x2e8u, lv, lc) && lv == 4u && lc == 0u, "Fog decode");
    CHECK(shader::native::DecodeLegacyVarying(0x300u, lv, lc) && lv == 5u && lc == 0u, "FixedFncTexture0S decode");
    CHECK(shader::native::DecodeLegacyVarying(0x39cu, lv, lc) && lv == 14u && lc == 3u, "FixedFncTexture9Q decode");
    CHECK(!shader::native::DecodeLegacyVarying(0x080u, lv, lc), "Generic attr must not decode as legacy");

    // 3. SM86 LinkGraphics with VS exporting legacy FixedFncTexture0S (0x300) and FS reading it via IPA
    //    plus executing MEMBAR (0x992) in Fragment stage (must NOT emit WorkgroupMemory 0x100 -> VUID 07321).
    std::vector<uint8_t> vs_bytes(128u + 4u * 16u, 0u);
    {
        const uint32_t sph0 = 3u | (1u << 10);
        std::memcpy(vs_bytes.data(), &sph0, 4);
        const uint32_t code[16] = {
            0x00007802u, 0x3f800000u, 0x00000f00u, 0u,            // MOV R0, 1.0f
            0xffff7322u, (0x070u << 8) | 0u, 0x000000ffu, 0u,     // AST a[0x70], R0 (Pos.x)
            0xffff7322u, (0x300u << 8) | 0u, 0x000000ffu, 0u,     // AST a[0x300], R0 (FixedFncTexture0S)
            0x0000794du, 0u, 7u << 23, 0u,                        // EXIT
        };
        std::memcpy(vs_bytes.data() + 128u, code, sizeof(code));
    }
    std::vector<uint8_t> fs_bytes(128u + 3u * 16u, 0u);
    {
        const uint32_t sph0 = 3u | (5u << 10); // Fragment
        std::memcpy(fs_bytes.data(), &sph0, 4);
        fs_bytes[60] = 0x02u; // ImapFixedFncTexture[0].S = Perspective (2)
        const uint32_t omap_target = 0x0000000fu; // RT0 RGBA
        std::memcpy(fs_bytes.data() + 72u, &omap_target, 4);
        const uint32_t code[12] = {
            0xff007326u, 0u, (7u << 17) | 0xc0u, 0u,              // IPA R0, a[0x300]
            0x00007992u, 0u, 0u, 0u,                              // MEMBAR (must strip WorkgroupMemory in FS)
            0x0000794du, 0u, 7u << 23, 0u,                        // EXIT
        };
        std::memcpy(fs_bytes.data() + 128u, code, sizeof(code));
    }
    shader::ShaderEnvContext env{};
    shader::native::GraphicsSources srcs{};
    srcs.vertex = {vs_bytes.data(), vs_bytes.size(), 0x100000ull, shader::ProgramIsa::Sm86,
                   shader::ProgramStage::Vertex};
    srcs.fragment = {fs_bytes.data(), fs_bytes.size(), 0x200000ull, shader::ProgramIsa::Sm86,
                     shader::ProgramStage::Fragment};
    auto pair = shader::native::LinkGraphics(srcs, env);
    CHECK(pair.ok, "Legacy varying + FS MEMBAR LinkGraphics failed: %s", pair.error);
    std::string verr, ferr;
    CHECK(ValidateSpirv(pair.vs_spirv, &verr), "Legacy varying VS failed spirv-val: %s", verr.c_str());
    CHECK(ValidateSpirv(pair.fs_spirv, &ferr), "Legacy varying + MEMBAR FS failed spirv-val: %s", ferr.c_str());
    std::printf("  PASS\n");
}

void TestWave10Regressions() {
    std::printf("[Test] Wave 10 regressions (SM86 ITS BSSY/BREAK/BSYNC, null-VA Guest HandlePlan)...\n");
    // 1. SM86 ITS BSSY (0x945) without BSYNC at target-16, predicated BSYNC (0x941), and BREAK (0x942).
    {
        std::vector<uint8_t> fs_bytes(128u + 5u * 16u, 0u);
        const uint32_t sph0 = 3u | (5u << 10);
        std::memcpy(fs_bytes.data(), &sph0, 4);
        const uint32_t omap_target = 0x0000000fu;
        std::memcpy(fs_bytes.data() + 72u, &omap_target, 4);
        const uint32_t code[20] = {
            // +00: BSSY B0, +0x40 (target = +0x50 == function_limit, no BSYNC at target-16)
            0x00007945u, 0x00000040u, 7u << 23, 0u,
            // +10: BREAK B0 (no forward BSYNC)
            0x00007942u, 0u, 7u << 23, 0u,
            // +20: @P0 BSYNC B0 (predicated BSYNC)
            0x00000941u, 0u, 7u << 23, 0u,
            // +30: MOV R0, 1.0f
            0x00007802u, 0x3f800000u, 0x00000f00u, 0u,
            // +40: EXIT
            0x0000794du, 0u, 7u << 23, 0u,
        };
        std::memcpy(fs_bytes.data() + 128u, code, sizeof(code));
        std::vector<uint8_t> vs_bytes(128u + 3u * 16u, 0u);
        const uint32_t vs_sph0 = 3u | (1u << 10);
        std::memcpy(vs_bytes.data(), &vs_sph0, 4);
        const uint32_t vs_code[12] = {
            0x00007802u, 0x3f800000u, 0x00000f00u, 0u,
            0xffff7322u, (0x070u << 8) | 0u, 0x000000ffu, 0u,
            0x0000794du, 0u, 7u << 23, 0u,
        };
        std::memcpy(vs_bytes.data() + 128u, vs_code, sizeof(vs_code));
        shader::ShaderEnvContext env{};
        shader::native::GraphicsSources srcs{};
        srcs.vertex = {vs_bytes.data(), vs_bytes.size(), 0x110000ull, shader::ProgramIsa::Sm86,
                       shader::ProgramStage::Vertex};
        srcs.fragment = {fs_bytes.data(), fs_bytes.size(), 0x210000ull, shader::ProgramIsa::Sm86,
                         shader::ProgramStage::Fragment};
        auto pair = shader::native::LinkGraphics(srcs, env);
        CHECK(pair.ok, "SM86 ITS BSSY/BREAK/BSYNC LinkGraphics failed: %s", pair.error);
        std::string ferr;
        CHECK(ValidateSpirv(pair.fs_spirv, &ferr), "SM86 ITS BSSY FS failed spirv-val: %s", ferr.c_str());

        // Negative: corrupt BSSY with D=16 (>= 16 barrier regs) must cleanly reject.
        uint32_t bad_bssy[4] = {0x00107945u, 0x00000010u, 7u << 23, 0u};
        std::memcpy(fs_bytes.data() + 128u, bad_bssy, sizeof(bad_bssy));
        auto bad = shader::native::LinkGraphics(srcs, env);
        CHECK(!bad.ok, "Corrupt BSSY (D>=16) must reject cleanly");
    }
    // 2. EvaluatePlan null-VA Guest node in untaken Select arm must return fallback instead of aborting.
    {
        using H = shader::descriptor::HandleOp;
        const uint32_t words[] = {
            shader::descriptor::kPlanTag,
            static_cast<uint32_t>(H::Literal), 0u,                  // 1: cond = 0 (false)
            static_cast<uint32_t>(H::Guest), 8u,                    // 2: guest(0+0+8) -> null VA -> 0
            static_cast<uint32_t>(H::Literal), 0x0020000du,         // 3: fallback handle
            static_cast<uint32_t>(H::Select) | (1u << 8) | (2u << 16) | (3u << 24), 32u, // 4: cond ? v2 : v3
        };
        const uint32_t got = shader::descriptor::EvaluatePlan(
            std::span<const uint32_t>(words),
            [](uint32_t, uint32_t) -> uint32_t { return 0u; },
            [](uint64_t) -> uint32_t { return 0xDEADBEEFu; });
        CHECK(got == 0x0020000du, "EvaluatePlan Select with untaken null Guest must yield 0x0020000d (got 0x%x)", got);
    }
    // 3. SM86 top-of-stack local memory (cb0[0x28] = 0x00fffdc0 -> R1 = 0x00fffdb0, lmem=592):
    //    STL/LDL must rebase [0x01000000 - lmem, 0x01000000) into [0, lmem) and bounds-guard every store/load
    //    so unbounded RADV mubuf_scratch (NUM_RECORDS = 0xffffffff) never faults with 0xa0d0c005.
    {
        const uint32_t cs_code[24] = {
            // +00: LDC.U32 R1, c[0][0x28]: op=0xb82, D=1, A=255(RZ), size=4(U32) in [75:73], bank=0, imm=0x28
            0x00017b82u | (255u << 24), (0x28u << 6), (4u << 9), 0u,
            // +10: IADD3 R1, R1, -0x10, RZ  (op=0x810, D=1, A=1, imm32=-0x10, C=255)
            0x00017810u | (1u << 24), 0xfffffff0u, (255u << 0), 0u,
            // +20: MOV R0, 0x12345678
            0x00007802u, 0x12345678u, 0x00000f00u, 0u,
            // +30: STL [R1 + 0], R0  (op=0x387, A=1, B=0, kind=4 (U32) in [75:73])
            0x00007387u | (1u << 24), 0u, (4u << 9), 0u,
            // +40: LDL R2, [R1 + 0]  (op=0x383, D=2, A=1, kind=4 (U32) in [75:73])
            0x00027383u | (1u << 24), 0u, (4u << 9), 0u,
            // +50: EXIT
            0x0000794du, 0u, 7u << 23, 0u,
        };
        shader::ShaderEnvContext env{};
        env.workgroup_size[0] = 256u;
        env.workgroup_size[1] = 1u;
        env.workgroup_size[2] = 1u;
        env.local_mem_size = 592u;
        const shader::ProgramView view{
            reinterpret_cast<const uint8_t*>(cs_code), sizeof(cs_code), 0x310000ull,
            shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};
        auto cs = shader::CompileCompute({view, {}, &env});
        CHECK(cs.ok, "SM86 top-of-stack STL/LDL CompileCompute failed: %s", cs.error);
        std::string err;
        CHECK(ValidateSpirv(cs.spirv, &err), "SM86 top-of-stack STL/LDL failed spirv-val: %s", err.c_str());
        bool has_high_base = false, has_window_top = false, has_lmem_bound = false, has_branch_cond = false;
        for (size_t wi = 5; wi < cs.spirv.size();) {
            const uint32_t hdr = cs.spirv[wi];
            const uint32_t op = hdr & 0xffffu;
            const uint32_t wc = hdr >> 16;
            if (wc == 0 || wi + wc > cs.spirv.size()) break;
            if (op == 43u /* OpConstant */ && wc >= 4) {
                const uint32_t v = cs.spirv[wi + 3];
                if (v == (0x01000000u - 592u)) has_high_base = true;
                if (v == 0x01000000u) has_window_top = true;
                if (v == 592u) has_lmem_bound = true;
            } else if (op == 250u /* OpBranchConditional */) {
                has_branch_cond = true;
            }
            wi += wc;
        }
        CHECK(has_high_base && has_window_top && has_lmem_bound && has_branch_cond,
              "SM86 STL/LDL missing high-window rebase/bounds guard (hi=%d top=%d bound=%d br=%d)",
              int(has_high_base), int(has_window_top), int(has_lmem_bound), int(has_branch_cond));
    }
    std::printf("  PASS\n");
}

static void TestWaveA1NativeFixes() {
    std::printf("[TEST] Wave A1 native SM86 fixes (95d/95c, f9b, flat exits, BRX zero pad, c17 ptr, Choice cbuf)...\n");
    struct Instruction { uint32_t words[4]; };
    auto compile_cs = [](const std::vector<Instruction>& prog, shader::ShaderEnvContext* env = nullptr) {
        shader::ShaderEnvContext local_env{};
        if (!env) {
            local_env.workgroup_size[0] = 32u;
            local_env.workgroup_size[1] = 1u;
            local_env.workgroup_size[2] = 1u;
            env = &local_env;
        }
        shader::ProgramView view{reinterpret_cast<const uint8_t*>(prog.data()),
                                 prog.size() * sizeof(Instruction),
                                 0x10000000ull,
                                 shader::ProgramIsa::Sm86,
                                 shader::ProgramStage::Compute};
        return shader::CompileComputeWith({view, {}, env}, shader::CompilerBackend::Native);
    };
    const Instruction kNop{{0x00007918u, 0u, 0u, 0x000fe200u}};
    const Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0x000fea00u}};

    // 1. NANOSLEEP (0x95d) and BPT.TRAP (0x95c) compile & validate.
    {
        std::vector<Instruction> prog{
            Instruction{{0x0000795du, 0x00000032u, 0x03800000u, 0x000fe400u}},
            Instruction{{0x0000795cu, 0x00000004u, 0x00300000u, 0x001fea00u}},
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "95d/95c compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "95d/95c spirv-val failed: %s", err.c_str());
        }
    }

    // 2. Form-7 uniform-handle SUST.P.3D (0xf9b) compiles & validates.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (10u << 16) | (63u << 24), (0x40u << 6) | (0u << 22), (4u << 9), 0u}},
            Instruction{{0x00000f9bu, 0xa0000a04u, 0x08100f00u, 0x0001e200u}},
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "0xf9b SUST.P uniform handle failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "0xf9b spirv-val failed: %s", err.c_str());
        }
    }

    // 3. Deep 150-branch same-target early-exit chain flattens without control flow depth rejection.
    {
        constexpr uint32_t kBranches = 150u;
        std::vector<Instruction> prog;
        prog.reserve(kBranches + 2u);
        for (uint32_t i = 0; i < kBranches; ++i) {
            const uint32_t off = (kBranches - i) * 16u;
            prog.push_back(Instruction{{0x00000947u, off, 0x03800000u, 0x000fea00u}});
        }
        prog.push_back(kNop);
        prog.push_back(kExit);
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "deep same-target early-exit failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "deep same-target early-exit spirv-val failed: %s", err.c_str());
        }
    }

    // 4. BRX (0x949) shader followed by zero-filled page padding stops cleanly in Plan().
    {
        std::vector<Instruction> prog{
            Instruction{{0x00007947u, 32u, 0x03800000u, 0x000fea00u}},
            kNop,
            Instruction{{0x00007949u, 0u, 0x03800000u, 0x000fea00u}}, // limit points here
            Instruction{{0u, 0u, 0u, 0u}},
            Instruction{{0u, 0u, 0u, 0u}},
        };
        const auto out = compile_cs(prog);
        CHECK(std::string(out.error).find("instruction [000") == std::string::npos,
              "BRX zero padding leaked into decode: %s", out.error);
    }

    // 5. 32-bit LDC.U32 from c[17][0x18]/c[17][0x1c] used as LDG.E pointer must NOT be treated as blit.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7b82u | (0u << 16) | (255u << 24), (0x18u << 6) | (17u << 22), (4u << 9), 0u}},
            Instruction{{0x7b82u | (1u << 16) | (255u << 24), (0x1cu << 6) | (17u << 22), (4u << 9), 0u}},
            Instruction{{0x7981u | (2u << 16) | (0u << 24), 0u, (4u << 9), 0u}},
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x40u << 6) | (0u << 22), (5u << 9), 0u}},
            Instruction{{0x7986u | (4u << 24), 2u, (4u << 9), 0u}},
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(!out.uses_render_area, "32-bit c[17][0x18..0x1f] pointer shader misclassified as blit!");
    }

    // 6. ConstantDescriptor with a Choice-tagged handle compiles & validates.
    {
        // Two arms assign different ULDC.64 SSBO bases to UR4, then LDC.U32 reads cx[UR4][0x10].
        std::vector<Instruction> prog{
            Instruction{{0x00000947u, 32u, 0x03800000u, 0x000fea00u}}, // @P0 BRA +32 (arm B)
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x40u << 6) | (0u << 22), (5u << 9), 0u}},
            Instruction{{0x00007947u, 32u, 0x03800000u, 0x000fea00u}}, // BRA +32 (join)
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x50u << 6) | (0u << 22), (5u << 9), 0u}},
            // Join: LDC.U32 R2, cx[UR4][0x10] (bit 91 = 1 -> bindless cbuf), then store to c[0][0x60].
            Instruction{{0x7b82u | (2u << 16) | (255u << 24), (0x10u << 6) | (4u << 22), (4u << 9) | (1u << 27), 0u}},
            Instruction{{0x7b82u | (6u << 16) | (255u << 24), (0x60u << 6) | (0u << 22), (5u << 9), 0u}},
            Instruction{{0x7986u | (6u << 24), 2u, (4u << 9), 0u}},
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "ConstantDescriptor Choice failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "ConstantDescriptor Choice spirv-val failed: %s", err.c_str());
        }
    }

    // 7. Literal 64-bit GPU VA (FixedVa): UMOV UR6/UR7 + LDG.E.64 + STG.E.64 + ATOMG.E.ADD.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7882u | (6u << 16) | (255u << 24), 0xcb1e7000u, 0u, 0x000fe200u}}, // UMOV UR6, 0xcb1e7000
            Instruction{{0x7882u | (7u << 16) | (255u << 24), 0x00000001u, 0u, 0x000fe200u}}, // UMOV UR7, 0x1
            Instruction{{0x7981u | (2u << 16) | (255u << 24), 6u | (0x28u << 8), (5u << 9) | (1u << 27), 0u}}, // LDG.E.64 R2, [UR6+0x28]
            Instruction{{0x7986u | (255u << 24), 2u | (0x30u << 8), 6u | (5u << 9) | (1u << 27), 0u}}, // STG.E.64 [UR6+0x30], R2
            Instruction{{0x79a8u | (4u << 16) | (255u << 24), 2u | (0x38u << 8), 6u | (7u << 17) | (1u << 27), 0u}}, // ATOMG.E.ADD R4, [UR6+0x38], R2
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "FixedVa compile failed: %s", out.error);
        bool saw_fixed = false;
        for (const auto& b : out.bindings) {
            if (shader::IsFixedGpuVaBinding(b) && shader::FixedGpuVaOf(b) == 0x1cb1e7000ull && b.is_written)
                saw_fixed = true;
        }
        CHECK(saw_fixed, "FixedVa binding missing or wrong VA/written flag!");
        CHECK(out.cbuf_mask == 0u, "FixedVa leaked into cbuf_mask: 0x%x", out.cbuf_mask);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "FixedVa spirv-val failed: %s", err.c_str());
        }
    }

    // 8a. Split 32-bit indirect pointer (LDG.E lo/hi -> R2UR -> IMAD.WIDE -> LDG.E).
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x1f0u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR4, c[0][0x1f0]
            Instruction{{0x7981u | (6u << 16) | (255u << 24), 4u | (0x88u << 8), (4u << 9) | (1u << 27), 0u}}, // LDG.E R6, [UR4+0x88]
            Instruction{{0x7981u | (7u << 16) | (255u << 24), 4u | (0x8cu << 8), (4u << 9) | (1u << 27), 0u}}, // LDG.E R7, [UR4+0x8c]
            Instruction{{0x73c2u | (10u << 16) | (6u << 24), 0u, (7u << 17), 0u}}, // R2UR UR10, R6
            Instruction{{0x73c2u | (11u << 16) | (7u << 24), 0u, (7u << 17), 0u}}, // R2UR UR11, R7
            Instruction{{0x7802u | (1u << 16) | (255u << 24), 4u, 0xfu << 8, 0u}}, // MOV R1, 4
            Instruction{{0x7e25u | (6u << 16) | (0u << 24), 10u, 1u | (7u << 17), 0u}}, // IMAD.WIDE R6, R0, R1, UR10
            Instruction{{0x7981u | (8u << 16) | (6u << 24), 0u, (4u << 9), 0u}}, // LDG.E R8, [R6]
            Instruction{{0x7986u | (255u << 24), 8u, 4u | (4u << 9) | (1u << 27), 0u}}, // STG.E [UR4+0x0], R8
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "Split-32 indirect ptr compile failed: %s", out.error);
        bool saw_ind = false;
        for (const auto& b : out.bindings) {
            if (b.type == 1u && b.cbuf_index == 0u && b.cbuf_offset == 0x1f0u && b.indirect_offset == 0x88u)
                saw_ind = true;
        }
        CHECK(saw_ind, "Split-32 indirect binding (0, 0x1f0, 0x88) missing!");
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Split-32 indirect spirv-val failed: %s", err.c_str());
        }
    }

    // 8b. Tentative 32-bit indirect rank safety: scalar LDG.E index must NOT hijack a real cbuf pointer.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x1f0u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR4, c[0][0x1f0]
            Instruction{{0x7981u | (5u << 16) | (255u << 24), 4u | (0x10u << 8), (4u << 9) | (1u << 27), 0u}}, // LDG.E R5, [UR4+0x10]
            Instruction{{0x7ab9u | (6u << 16) | (63u << 24), (0x160u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR6, c[0][0x160]
            Instruction{{0x7c10u | (6u << 16) | (5u << 24), 6u, 255u | (7u << 17) | (7u << 20), 0u}}, // IADD3 R6, R5, UR6, RZ
            Instruction{{0x7981u | (8u << 16) | (6u << 24), 0u, (4u << 9), 0u}}, // LDG.E R8, [R6]
            Instruction{{0x7986u | (255u << 24), 8u, 4u | (4u << 9) | (1u << 27), 0u}}, // STG.E [UR4+0x0], R8
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "Tentative-32 rank test compile failed: %s", out.error);
        bool saw_real = false, saw_hijack = false;
        for (const auto& b : out.bindings) {
            if (b.type == 1u && b.cbuf_index == 0u && b.cbuf_offset == 0x160u && b.indirect_offset == UINT32_MAX)
                saw_real = true;
            if (b.type == 1u && b.cbuf_index == 0u && b.cbuf_offset == 0x1f0u && b.indirect_offset == 0x10u)
                saw_hijack = true;
        }
        CHECK(saw_real && !saw_hijack, "Tentative-32 scalar index hijacked real cbuf base (real=%d hijack=%d)!",
              int(saw_real), int(saw_hijack));
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Tentative-32 rank test spirv-val failed: %s", err.c_str());
        }
    }

    // 9. SM86 partial byte-enable MOV (ins.U<72,4>() byte mask).
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x1f0u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR4, c[0][0x1f0]
            Instruction{{0x7981u | (39u << 16) | (255u << 24), 4u | (0x00u << 8), (4u << 9) | (1u << 27), 0u}}, // LDG.E R39, [UR4+0x0]
            Instruction{{0x7981u | (24u << 16) | (255u << 24), 4u | (0x04u << 8), (4u << 9) | (1u << 27), 0u}}, // LDG.E R24, [UR4+0x4]
            Instruction{{0x00277202u, 0x00000018u, 0x00000100u, 0x000fe400u}}, // MOV R39, R24, 0x1
            Instruction{{0x00277202u, 0x00000018u, 0x00000a00u, 0x000fe400u}}, // MOV R39, R24, 0xa
            Instruction{{0x00277202u, 0x00000018u, 0x00000000u, 0x000fe400u}}, // MOV R39, R24, 0x0 (no-op)
            Instruction{{0x7986u | (255u << 24), 39u, 4u | (4u << 9) | (1u << 27), 0u}}, // STG.E [UR4+0x0], R39
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "Partial MOV compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Partial MOV spirv-val failed: %s", err.c_str());
            auto has_const = [&](uint32_t val) {
                for (size_t i = 5; i < out.spirv.size();) {
                    const uint32_t wc = out.spirv[i] >> 16;
                    const auto op = static_cast<spv::Op>(out.spirv[i] & 0xFFFFu);
                    if (wc == 0u || i + wc > out.spirv.size()) break;
                    if (op == spv::Op::OpConstant && wc == 4u && out.spirv[i + 3] == val) return true;
                    i += wc;
                }
                return false;
            };
            auto has_op = [&](spv::Op target) {
                for (size_t i = 5; i < out.spirv.size();) {
                    const uint32_t wc = out.spirv[i] >> 16;
                    const auto op = static_cast<spv::Op>(out.spirv[i] & 0xFFFFu);
                    if (wc == 0u || i + wc > out.spirv.size()) break;
                    if (op == target) return true;
                    i += wc;
                }
                return false;
            };
            CHECK(has_op(spv::Op::OpBitwiseAnd) && has_op(spv::Op::OpBitwiseOr),
                  "Partial MOV missing OpBitwiseAnd/OpBitwiseOr!");
            CHECK(has_const(0x000000ffu) && has_const(0xffffff00u),
                  "Partial MOV missing 0x1 byte masks!");
            CHECK(has_const(0xff00ff00u) && has_const(0x00ff00ffu),
                  "Partial MOV missing 0xa byte masks!");
        }
    }

    // 10. Complementary-predicate zeroing preserves tagged Indirect base.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x1f0u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR4, c[0][0x1f0]
            Instruction{{0x3f00728cu, 0x00000004u, 0x0bf05070u, 0x000fe200u}}, // UISETP.NE.U32.AND UP0, UPT, URZ, UR4, UPT
            Instruction{{0x0000781cu, 0x00000000u, 0x03f0f008u, 0x000fe200u}}, // PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0
            Instruction{{0xff060981u, 0x00008804u, 0x0c1ea900u, 0x000f2800u}}, // @P0 LDG.E.STRONG.SM R6, [UR4+0x88]
            Instruction{{0xff070981u, 0x00008c04u, 0x0c1ea900u, 0x000f2200u}}, // @P0 LDG.E.STRONG.SM R7, [UR4+0x8c]
            Instruction{{0x060a03c2u, 0x00000000u, 0x000e0000u, 0x0040b000u}}, // @P0 R2UR UR10, R6
            Instruction{{0x070b03c2u, 0x00000000u, 0x000e0000u, 0x0040b000u}}, // @P0 R2UR UR11, R7
            Instruction{{0x8882u | (10u << 16) | (255u << 24), 0u, 0u, 0x000fe200u}}, // @!P0 UMOV UR10, 0
            Instruction{{0x8882u | (11u << 16) | (255u << 24), 0u, 0u, 0x000fe200u}}, // @!P0 UMOV UR11, 0
            Instruction{{0x7802u | (1u << 16) | (255u << 24), 4u, 0xfu << 8, 0u}}, // MOV R1, 4
            Instruction{{0x7e25u | (6u << 16) | (0u << 24), 10u, 1u | (7u << 17), 0u}}, // IMAD.WIDE R6, R0, R1, UR10
            Instruction{{0x7981u | (8u << 16) | (6u << 24), 0u, (4u << 9), 0u}}, // LDG.E R8, [R6]
            Instruction{{0x7986u | (255u << 24), 8u, 4u | (4u << 9) | (1u << 27), 0u}}, // STG.E [UR4+0x0], R8
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "Predicated zero-preserve indirect compile failed: %s", out.error);
        bool saw_ind = false;
        for (const auto& b : out.bindings) {
            if (b.type == 1u && b.cbuf_index == 0u && b.cbuf_offset == 0x1f0u && b.indirect_offset == 0x88u)
                saw_ind = true;
        }
        CHECK(saw_ind, "Predicated zero-preserve indirect binding (0, 0x1f0, 0x88) missing!");
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Predicated zero-preserve indirect spirv-val failed: %s", err.c_str());
        }
    }

    // 11. Fragment shader reading c[0x18][0x8] pointer and self-overwriting via LDG.E R0, [R0]
    //     must NOT be misclassified as a RenderAreaLayout blit shader.
    {
        std::vector<uint8_t> vs_bytes(128u + 16u, 0u);
        const uint32_t vs_sph0 = 3u | (1u << 10);
        std::memcpy(vs_bytes.data(), &vs_sph0, 4);
        const uint32_t vs_code[4] = {kExit.words[0], kExit.words[1], kExit.words[2], kExit.words[3]};
        std::memcpy(vs_bytes.data() + 128u, vs_code, sizeof(vs_code));

        std::vector<uint8_t> fs_bytes(128u + 4u * 16u, 0u);
        const uint32_t fs_sph0 = 3u | (5u << 10);
        std::memcpy(fs_bytes.data(), &fs_sph0, 4);
        const uint32_t omap_target = 0x0000000fu;
        std::memcpy(fs_bytes.data() + 72u, &omap_target, 4);
        const uint32_t fs_code[16] = {
            0x7a02u | (0u << 16) | (255u << 24), (24u << 22) | (0x8u << 6), 0x00000f00u, 0x000fe200u, // MOV R0, c[0x18][0x8]
            0x7a02u | (1u << 16) | (255u << 24), (24u << 22) | (0xcu << 6), 0x00000f00u, 0x000fe200u, // MOV R1, c[0x18][0xc]
            0x00007381u, 0x00000000u, 0x001e8900u, 0x000ea200u,                                       // LDG.E R0, [R0]
            kExit.words[0], kExit.words[1], kExit.words[2], kExit.words[3],
        };
        std::memcpy(fs_bytes.data() + 128u, fs_code, sizeof(fs_code));

        shader::ShaderEnvContext fenv{};
        fenv.is_proprietary_driver = true;
        shader::native::GraphicsSources srcs{};
        srcs.vertex = {vs_bytes.data(), vs_bytes.size(), 0x100000ull, shader::ProgramIsa::Sm86,
                       shader::ProgramStage::Vertex};
        srcs.fragment = {fs_bytes.data(), fs_bytes.size(), 0x200000ull, shader::ProgramIsa::Sm86,
                         shader::ProgramStage::Fragment};
        const auto pair = shader::native::LinkGraphics(srcs, fenv);
        CHECK(pair.ok, "Self-overwriting c[0x18] FS LinkGraphics failed: %s", pair.error);
        CHECK(!pair.uses_render_area, "Self-overwriting c[0x18] FS misclassified as blit!");
        bool saw_ssbo = false;
        for (const auto& b : pair.bindings) {
            if (b.type == 1u && b.cbuf_index == 17u && b.cbuf_offset == 8u) saw_ssbo = true;
        }
        CHECK(saw_ssbo, "Self-overwriting c[0x18] FS missing SSBO binding (17, 8)!");
        if (pair.ok) {
            std::string ferr;
            CHECK(ValidateSpirv(pair.fs_spirv, &ferr), "Self-overwriting c[0x18] FS spirv-val failed: %s",
                  ferr.c_str());
        }
    }

    // 12. SEL(reg, 0xffffff80, !P0) followed by LOP3 0xc0 preserves tagged pointer base.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x180u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR4, c[0][0x180]
            Instruction{{0x000e7c02u, 0x00000004u, 0x00000f00u, 0x000fe200u}}, // MOV R14, UR4
            Instruction{{0x000f7c02u, 0x00000005u, 0x00000f00u, 0x000fe200u}}, // MOV R15, UR5
            Instruction{{0x00117919u, 0x00000000u, 0x00002100u, 0x000e2200u}}, // S2R R17, SR_TID.X
            Instruction{{0x3f00728cu, 0x00000004u, 0x0bf05070u, 0x000fe200u}}, // UISETP.NE.U32.AND UP0, UPT, URZ, UR4, UPT
            Instruction{{0x0000781cu, 0x00000000u, 0x03f0f008u, 0x000fe200u}}, // PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0
            Instruction{{0x110d7807u, 0xffffff80u, 0x04000000u, 0x000fe200u}}, // SEL R13, R17, 0xffffff80, !P0
            Instruction{{0x0d177212u, 0x0000000eu, 0x078ec0ffu, 0x000fe200u}}, // LOP3.LUT R23, R13, R14, RZ, 0xc0
            Instruction{{0x7981u | (12u << 16) | (23u << 24), 0u, (5u << 9), 0u}}, // LDG.E.64 R12, [R23]
            Instruction{{0x7986u | (255u << 24), 12u, 4u | (4u << 9) | (1u << 27), 0u}}, // STG.E [UR4+0x0], R12
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "SEL align-mask LOP3 compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "SEL align-mask LOP3 spirv-val failed: %s", err.c_str());
        }
    }

    // 13. Cross-predicate @P0 R2UR + @!UP0 UMOV merge preserves tagged Choice base.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x180u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR4, c[0][0x180]
            Instruction{{0x7ab9u | (6u << 16) | (63u << 24), (0x190u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR6, c[0][0x190]
            Instruction{{0x000e7c02u, 0x00000004u, 0x00000f00u, 0x000fe200u}}, // MOV R14, UR4
            Instruction{{0x000f7c02u, 0x00000005u, 0x00000f00u, 0x000fe200u}}, // MOV R15, UR5
            Instruction{{0x00007919u, 0x00000000u, 0x00002100u, 0x000e2200u}}, // S2R R0, SR_TID.X
            Instruction{{0x0000720cu, 0x000000ffu, 0x03f05070u, 0x000fe200u}}, // ISETP.NE.U32.AND P0, PT, R0, RZ, PT
            Instruction{{0x3f00728cu, 0x00000004u, 0x0bf05070u, 0x000fe200u}}, // UISETP.NE.U32.AND UP0, UPT, URZ, UR4, UPT
            Instruction{{0x0e0c03c2u, 0x00000000u, 0x000e0000u, 0x0040b000u}}, // @P0 R2UR UR12, R14
            Instruction{{0x0f0d03c2u, 0x00000000u, 0x000e0000u, 0x0040b000u}}, // @P0 R2UR UR13, R15
            Instruction{{0x000c8c82u, 0x00000006u, 0x08000000u, 0x004fc400u}}, // @!UP0 UMOV UR12, UR6
            Instruction{{0x000d8c82u, 0x00000007u, 0x08000000u, 0x001fe400u}}, // @!UP0 UMOV UR13, UR7
            Instruction{{0xff197981u, 0x0000000cu, 0x0c1ea900u, 0x000ea200u}}, // LDG.E R25, [UR12]
            Instruction{{0x7986u | (255u << 24), 25u, 6u | (4u << 9) | (1u << 27), 0u}}, // STG.E [UR6+0x0], R25
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "Cross-pred R2UR/UMOV merge compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Cross-pred R2UR/UMOV merge spirv-val failed: %s", err.c_str());
        }
    }
    std::printf("  PASS\n");
}


static void TestCancelPrefixHandshake() {
    std::printf("Testing CancelPrefixHandshake...\n");
    // Mirrors RenderThreadEntry + GpuThreadLoop cancel_prefix_ protocol:
    // producer sets cancel_prefix_ during chunk 1 of 50; worker must yield after
    // chunk 1 without exiting its loop, then resume for a subsequent Sealed frame.
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t render_cv = PTHREAD_COND_INITIALIZER;
    pthread_cond_t done_cv = PTHREAD_COND_INITIALIZER;
    enum class Phase { Idle, Sealed };
    Phase phase = Phase::Idle;
    uint32_t pending_count = 50u;
    bool preparing = false;
    bool cancel = false;
    bool stop = false;
    uint32_t chunks_done = 0u;
    bool sealed_seen = false;
    bool worker_exited_early = false;
    std::atomic<bool> in_chunk1{false};

    std::thread worker([&]() {
        pthread_mutex_lock(&mtx);
        for (;;) {
            while (phase != Phase::Sealed && (cancel || pending_count == 0u) && !stop) {
                pthread_cond_wait(&render_cv, &mtx);
            }
            const uint32_t pfx = pending_count;
            pending_count = 0u;
            if (phase == Phase::Idle && !stop && !cancel && pfx != 0u) {
                preparing = true;
                pthread_mutex_unlock(&mtx);
                const uint32_t cur = ++chunks_done;
                const bool more = (cur < 50u);
                if (cur == 1u) {
                    in_chunk1.store(true, std::memory_order_release);
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                pthread_mutex_lock(&mtx);
                preparing = false;
                if (more && !stop && !cancel && phase == Phase::Idle && pending_count == 0u) {
                    pending_count = pfx;
                }
                pthread_cond_broadcast(&done_cv);
                continue;
            }
            if (stop) break;
            if (phase != Phase::Sealed) continue;
            sealed_seen = true;
            phase = Phase::Idle;
            pthread_cond_broadcast(&done_cv);
        }
        if (!sealed_seen) worker_exited_early = true;
        pthread_mutex_unlock(&mtx);
    });

    while (!in_chunk1.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    pthread_mutex_lock(&mtx);
    cancel = true;
    pending_count = 0u;
    while (preparing) {
        pthread_cond_wait(&done_cv, &mtx);
        pending_count = 0u;
    }
    cancel = false;
    const uint32_t after_cancel_chunks = chunks_done;
    phase = Phase::Sealed;
    pthread_cond_signal(&render_cv);
    while (phase == Phase::Sealed) {
        pthread_cond_wait(&done_cv, &mtx);
    }
    stop = true;
    pthread_cond_signal(&render_cv);
    pthread_mutex_unlock(&mtx);
    worker.join();

    CHECK(after_cancel_chunks == 1u, "cancel_prefix_ failed to stop worker after chunk 1 (ran %u)", after_cancel_chunks);
    CHECK(sealed_seen, "worker exited instead of continuing to Sealed frame on cancel_prefix_");
    CHECK(!worker_exited_early, "worker exited prematurely during cancel_prefix_");
    pthread_mutex_destroy(&mtx);
    pthread_cond_destroy(&render_cv);
    pthread_cond_destroy(&done_cv);
}


static void TestRetiringSkipsParseBusyWait() {
    std::printf("Testing RetiringSkipsParseBusyWait...\n");
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t render_cv = PTHREAD_COND_INITIALIZER;
    pthread_cond_t done_cv = PTHREAD_COND_INITIALIZER;
    enum class Phase { Idle, Recording, Retiring };
    Phase phase = Phase::Recording;
    bool parse_busy = true;
    bool stop = false;
    bool stage1_read_during_parse = false;
    bool parser_exited_clean = false;
    uint32_t handed_off_prefix = 0u;
    uint64_t overlap_gen = 0u;
    uint64_t parallel_parse_ns = 0u;
    std::atomic<bool> in_parse{false};
    std::atomic<bool> release_parse{false};
    std::atomic<bool> render_idle_before_parse_done{false};
    const uint64_t parse_begin = 1000ull;

    std::thread gpu_thr([&]() {
        pthread_mutex_lock(&mtx);
        while (phase != Phase::Idle) {
            if (phase == Phase::Recording && parse_busy) {
                const uint64_t my_gen = overlap_gen;
                pthread_mutex_unlock(&mtx);
                in_parse.store(true, std::memory_order_release);
                while (!release_parse.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                pthread_mutex_lock(&mtx);
                if (my_gen == overlap_gen) parallel_parse_ns += 500ull;
                parse_busy = false;
                if (phase == Phase::Retiring) pthread_cond_signal(&render_cv);
                if (phase == Phase::Idle && !stop) {
                    handed_off_prefix = 256u;
                    pthread_cond_signal(&render_cv);
                }
                pthread_cond_broadcast(&done_cv);
            } else {
                pthread_cond_wait(&render_cv, &mtx);
            }
        }
        parser_exited_clean = !parse_busy;
        pthread_mutex_unlock(&mtx);
    });

    while (!in_parse.load(std::memory_order_acquire)) std::this_thread::yield();
    // Renderer finishes Frame N while ParseSubmission is still active (need_quiesce == false).
    pthread_mutex_lock(&mtx);
    const bool still_parsing = parse_busy;
    const uint64_t t_pres_done = 2500ull;
    const uint64_t ov = still_parsing ? (t_pres_done - parse_begin) : 0ull;
    ++overlap_gen;
    phase = Phase::Idle;
    // Must NOT read stage1 when parse_busy is true.
    if (!parse_busy) stage1_read_during_parse = true;
    render_idle_before_parse_done.store(still_parsing && phase == Phase::Idle, std::memory_order_release);
    pthread_mutex_unlock(&mtx);

    release_parse.store(true, std::memory_order_release);
    gpu_thr.join();

    CHECK(render_idle_before_parse_done.load(), "renderer blocked on parse_busy_ instead of retiring to Idle");
    CHECK(ov == 1500ull, "unexpected partial overlap_ns=%llu", static_cast<unsigned long long>(ov));
    CHECK(parallel_parse_ns == 0ull, "stale parse accumulated into next overlap_gen");
    CHECK(!stage1_read_during_parse, "renderer touched stage1 while parse_busy_ was true");
    CHECK(parser_exited_clean, "parser did not exit cleanly");
    CHECK(handed_off_prefix == 256u, "parser did not hand off CurrentDrawPrefix on completion");
    pthread_mutex_destroy(&mtx);
    pthread_cond_destroy(&render_cv);
    pthread_cond_destroy(&done_cv);
}


namespace mariachii::gpu {
struct IndexedVbTest {
    static uint64_t Call(const DrawPacket& d, const DrawResources& dr,
                         const DrawRenderState& st, uint32_t stride, uint64_t bias_b,
                         bool* out_exact, const std::vector<uint8_t>& vtx) {
        return ParallelRecorder::ComputeIndexedVbBytesFromRing(
            d, dr, st, stride, bias_b, vtx.data(), vtx.size(), out_exact);
    }
};
} // namespace mariachii::gpu

static void TestComputeIndexedVbBytesFastPath() {
    std::printf("Testing ComputeIndexedVbBytesFastPath (sizeof(DrawResources)=%zu)...\n", sizeof(gpu::DrawResources));
    static_assert(sizeof(gpu::DrawResources) == 512u, "DrawResources must remain 512 bytes");
    using Helper = mariachii::gpu::IndexedVbTest;
    std::vector<uint8_t> vtx(4096u, 0u);
    // Test u16 indices with max=120, base_vertex=10 -> mv=131
    uint16_t idx16[4] = {10u, 120u, 0xFFFFu, 50u};
    std::memcpy(vtx.data(), idx16, sizeof(idx16));
    gpu::DrawPacket d{};
    d.vertex_count = 4u;
    gpu::DrawResources dr{};
    dr.indexed = true;
    dr.ib_in_ssbo = false;
    dr.ib_format = 1u;
    dr.host_ib_off = 0u;
    dr.base_vertex = 10;
    dr.indexed_mv = 0u;
    gpu::DrawRenderState st{};
    bool ex_scan = false, ex_fast = false;
    const uint64_t bytes_scan = Helper::Call(d, dr, st, 32u, 320u, &ex_scan, vtx);
    dr.indexed_mv = 131u;
    const uint64_t bytes_fast = Helper::Call(d, dr, st, 32u, 320u, &ex_fast, vtx);
    CHECK(ex_scan && ex_fast && bytes_scan == bytes_fast && bytes_fast == (131u - 10u) * 32u,
          "u16 indexed_mv fast path mismatch: scan=%llu fast=%llu",
          static_cast<unsigned long long>(bytes_scan), static_cast<unsigned long long>(bytes_fast));

    // Test u32 indices with max=250, base_vertex=5 -> mv=256
    uint32_t idx32[3] = {12u, 250u, 0xFFFFFFFFu};
    std::memcpy(vtx.data() + 256u, idx32, sizeof(idx32));
    d.vertex_count = 3u;
    dr.ib_format = 2u;
    dr.host_ib_off = 256u;
    dr.base_vertex = 5;
    dr.indexed_mv = 0u;
    const uint64_t u32_scan = Helper::Call(d, dr, st, 48u, 96u, &ex_scan, vtx);
    dr.indexed_mv = 256u;
    const uint64_t u32_fast = Helper::Call(d, dr, st, 48u, 96u, &ex_fast, vtx);
    CHECK(ex_scan && ex_fast && u32_scan == u32_fast && u32_fast == (256u - 2u) * 48u,
          "u32 indexed_mv fast path mismatch: scan=%llu fast=%llu",
          static_cast<unsigned long long>(u32_scan), static_cast<unsigned long long>(u32_fast));

    // Guard: ib_in_ssbo == true must ignore indexed_mv and return stride with out_exact == false.
    dr.ib_in_ssbo = true;
    dr.indexed_mv = 256u;
    bool ex_ssbo = true;
    const uint64_t ssbo_b = Helper::Call(d, dr, st, 48u, 96u, &ex_ssbo, vtx);
    CHECK(!ex_ssbo && ssbo_b == 48u, "ib_in_ssbo failed to ignore indexed_mv (exact=%d bytes=%llu)",
          ex_ssbo ? 1 : 0, static_cast<unsigned long long>(ssbo_b));
}

namespace mariachii::gpu {
struct DeferredGwGrowthTest {
    static bool Run() {
        std::vector<uint8_t> pool(4096u, 0xCCu);
        // Simulate entry 7 originally at off=0 (size=12 bytes, non-64B aligned, written by prev_slot).
        for (uint32_t i = 0; i < 12u; ++i) pool[i] = static_cast<uint8_t>(0x10u + i);
        // Simulate absorbed inner entry at off=256 (size=8 bytes, rel_off=4).
        for (uint32_t i = 0; i < 8u; ++i) pool[256u + i] = static_cast<uint8_t>(0xA0u + i);

        // 1) In-place grow with staged_tail (12->20), then chained in-place append (20->28).
        std::vector<ParallelRecorder::DeferredGwGrowth> g;
        g.push_back({7u, 0u, 0u, 12u, 3u, false, false, {0x20u, 0x21u, 0x22u, 0x23u, 0x24u, 0x25u, 0x26u, 0x27u}});
        const std::vector<uint8_t> tail2 = {0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u};
        g[0].staged_tail.insert(g[0].staged_tail.end(), tail2.begin(), tail2.end());
        // Also simulate an absorbed sub-copy pointing to off=0+4 before relocation.
        g.push_back({7u, 256u, 4u, 8u, 2u, true, true, {}});

        // 2) Chained relocation from prev_off=0 -> next_off=512 (28->36):
        // Copy intermediate [12, 28) from staged_tail, write new tail [28, 36), then chain metadata.
        std::memcpy(pool.data() + 512u + 12u, g[0].staged_tail.data(), g[0].staged_tail.size());
        for (uint32_t i = 0; i < 8u; ++i) pool[512u + 28u + i] = static_cast<uint8_t>(0x40u + i);
        ParallelRecorder::ChainDeferredGwRelocation(g, 7u, 0u, 512u);
        if (g[0].old_off != 0u || g[0].new_off != 512u || !g[0].copy_old_prefix || !g[0].staged_tail.empty()) {
            return false;
        }
        if (g[1].new_off != 516u) return false;

        // 3) Commit after prev_slot GPU fence: primary [0,12) copies first, absorbed [4,12) overlays cleanly.
        size_t flushed_bytes = 0;
        const bool ok = ParallelRecorder::ApplyDeferredGwGrowthCopies(
            pool.data(), pool.size(), g,
            [](size_t, size_t len, void* u) { *static_cast<size_t*>(u) += len; },
            &flushed_bytes);
        if (!ok || flushed_bytes != 20u) return false;
        for (uint32_t i = 0; i < 4u; ++i) if (pool[512u + i] != static_cast<uint8_t>(0x10u + i)) return false;
        for (uint32_t i = 0; i < 8u; ++i) if (pool[512u + 4u + i] != static_cast<uint8_t>(0xA0u + i)) return false;
        for (uint32_t i = 0; i < 8u; ++i) if (pool[512u + 12u + i] != static_cast<uint8_t>(0x20u + i)) return false;
        for (uint32_t i = 0; i < 8u; ++i) if (pool[512u + 20u + i] != static_cast<uint8_t>(0x30u + i)) return false;
        for (uint32_t i = 0; i < 8u; ++i) if (pool[512u + 28u + i] != static_cast<uint8_t>(0x40u + i)) return false;

        // Two overlapping children grow before either copy can run. One
        // includes a staged tail, the other already owns a nested overlay.
        // Retarget the parent twice and reuse the first child's index.
        g.clear();
        g.push_back({3u, 256u, 256u, 8u, 2u, false, false, {1u, 2u, 3u, 4u}});
        g.push_back({4u, 0u, 1536u, 12u, 3u, true, false, {}});
        g.push_back({4u, 512u + 28u, 1540u, 4u, 1u, true, true, {}});
        g.push_back({5u, 512u, 768u, 36u, 9u, true, false, {}});
        ParallelRecorder::AdoptDeferredGwCopies(g, 3u, 5u);
        g.push_back({5u, 256u, 776u, 12u, 3u, true, true, {}});
        ParallelRecorder::AdoptDeferredGwCopies(g, 4u, 5u);
        g.push_back({5u, 1536u, 784u, 12u, 3u, true, true, {}});
        g.push_back({3u, 0u, 2048u, 4u, 1u, true, false, {}});
        ParallelRecorder::ChainDeferredGwRelocation(g, 3u, 2048u, 2304u);
        ParallelRecorder::ChainDeferredGwRelocation(g, 5u, 768u, 1024u);
        ParallelRecorder::ChainDeferredGwRelocation(g, 5u, 1024u, 1280u);
        for (size_t i = 0; i < 3; ++i) {
            if (g[i].entry_idx != 5u || !g[i].intermediate || !g[i].is_absorbed_copy) return false;
        }
        if (g[0].new_off != 256u || g[1].new_off != 1536u || g[2].new_off != 1540u) return false;
        if (!ParallelRecorder::ApplyDeferredGwGrowthCopies(pool.data(), pool.size(), g)) return false;
        if (pool[2048] != 0xcc || pool[2304] != 0x10 || pool[768] != 0xcc || pool[1024] != 0xcc) return false;
        if (std::memcmp(pool.data() + 1280u, pool.data() + 512u, 8u)) return false;
        if (std::memcmp(pool.data() + 1288u, pool.data() + 256u, 8u)) return false;
        if (std::memcmp(pool.data() + 1296u, pool.data(), 4u)) return false;
        if (std::memcmp(pool.data() + 1300u, pool.data() + 540u, 4u)) return false;
        if (std::memcmp(pool.data() + 1304u, pool.data() + 8u, 4u)) return false;
        if (std::memcmp(pool.data() + 1308u, pool.data() + 540u, 8u)) return false;
        return pool[264u] == 1u && pool[267u] == 4u;
    }
};
} // namespace mariachii::gpu

static void TestDeferredGwGrowthChainingAndAbsorb() {
    std::printf("Testing DeferredGwGrowthChainingAndAbsorb...\n");
    CHECK(mariachii::gpu::DeferredGwGrowthTest::Run(),
          "DeferredGwGrowth chaining + absorbed overlay mismatch");
}


static void TestOverlayPriorityBdaBaseMatchesFullMerge() {
    using mariachii::gpu::BdaSpanEntry;
    using mariachii::gpu::resolve_internal::MergePriorityBdaSpans;
    using mariachii::gpu::resolve_internal::OverlayPriorityBdaBase;

    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ull;
    };

    auto verify_case = [&](const char* label,
                           std::vector<BdaSpanEntry> gw,
                           std::vector<BdaSpanEntry> ex,
                           size_t max_spans) {
        std::vector<BdaSpanEntry> all;
        all.reserve(gw.size() + ex.size());
        all.insert(all.end(), gw.begin(), gw.end());
        all.insert(all.end(), ex.begin(), ex.end());

        std::vector<BdaSpanEntry> ref_out;
        MergePriorityBdaSpans(all, max_spans, ref_out);

        std::vector<BdaSpanEntry> gw_merged, ex_merged, fast_out;
        MergePriorityBdaSpans(gw, SIZE_MAX, gw_merged);
        MergePriorityBdaSpans(ex, SIZE_MAX, ex_merged);
        OverlayPriorityBdaBase(gw_merged, ex_merged, max_spans, fast_out);

        bool match = (ref_out.size() == fast_out.size());
        if (match) {
            for (size_t i = 0u; i < ref_out.size(); ++i) {
                if (ref_out[i].gva != fast_out[i].gva || ref_out[i].gend != fast_out[i].gend ||
                    ref_out[i].bda != fast_out[i].bda || ref_out[i].prio != fast_out[i].prio) {
                    match = false;
                    break;
                }
            }
        }
        CHECK(match, "OverlayPriorityBdaBase mismatch on %s (ref=%zu fast=%zu)",
              label, ref_out.size(), fast_out.size());
    };

    // Deterministic corner cases: nested, touching, coalescing, double-overlap, max_spans trim.
    verify_case("nested_and_touching",
                {{0x2000, 0x3000, 0xA2000, 2}, {0x3000, 0x4000, 0xB3000, 2}, {0x6000, 0x7000, 0xC6000, 2}},
                {{0x1000, 0x5000, 0x11000, 1}, {0x2200, 0x2800, 0x22200, 0}, {0x6500, 0x8000, 0x36500, 0}},
                64u);
    verify_case("multiple_extra_inside_one_base",
                {{0x10000, 0x20000, 0x500000, 2}},
                {{0x08000, 0x12000, 0x108000, 1}, {0x13000, 0x14000, 0x113000, 0},
                 {0x15000, 0x18000, 0x115000, 1}, {0x19000, 0x25000, 0x119000, 0}},
                64u);
    verify_case("trim_priority_preservation",
                {{0x1000, 0x2000, 0xA1000, 2}, {0x4000, 0x5000, 0xA4000, 2}},
                {{0x0000, 0x1000, 0xB0000, 1}, {0x2000, 0x3000, 0xB2000, 0},
                 {0x3000, 0x4000, 0xB3000, 1}, {0x5000, 0x6000, 0xB5000, 0}},
                3u);

    // 500 randomized dense overlapping trials across multiple max_spans caps.
    for (uint32_t trial = 0u; trial < 500u; ++trial) {
        const uint32_t n_gw = static_cast<uint32_t>(next_u64() % 24u);
        const uint32_t n_ex = static_cast<uint32_t>(next_u64() % 48u);
        std::vector<BdaSpanEntry> gw, ex;
        gw.reserve(n_gw);
        ex.reserve(n_ex);
        for (uint32_t i = 0u; i < n_gw; ++i) {
            const uint64_t gva = 0x100000ull + ((next_u64() % 64u) << 8);
            const uint64_t len = (1ull + (next_u64() % 12u)) << 8;
            const uint64_t bda = (next_u64() & 1u) ? (0x80000000ull + gva)
                                                   : (0x90000000ull + ((next_u64() % 16u) << 16));
            gw.push_back({gva, gva + len, bda, 2u});
        }
        for (uint32_t i = 0u; i < n_ex; ++i) {
            const uint64_t gva = 0x100000ull + ((next_u64() % 64u) << 8);
            const uint64_t len = (1ull + (next_u64() % 16u)) << 8;
            const uint8_t prio = static_cast<uint8_t>(next_u64() & 1u);
            const uint64_t bda = (next_u64() & 1u) ? (0x40000000ull + gva)
                                                   : (0x50000000ull + ((next_u64() % 16u) << 16));
            ex.push_back({gva, gva + len, bda, prio});
        }
        const size_t cap = (trial % 5u == 0u) ? static_cast<size_t>(1u + (next_u64() % 12u)) : 4096u;
        verify_case("random_trial", std::move(gw), std::move(ex), cap);
    }
    std::printf("[PASS] TestOverlayPriorityBdaBaseMatchesFullMerge (503 cases)\n");
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--framegen-vk-self-test") == 0)
        return replay::RunFrameGenVkSelfTest(false);
    TestCompilerContract();
    TestSpirvCacheDeterminismAndEnvProbes();
    TestHleDrawParamsAndPackHalfRegressions();
    TestMegaBuild5PkgB();
    TestOracle15GpuAndShaderRegressions();
    TestNativeSpirvControlFlowAndPhi();
    TestNativeHwFtzAndV2F16();
    TestWaveA1NativeFixes();
    TestMeasureShaderProgramBytesPaged();
    TestShaderGvaSpanInvalidation();
    TestLazyGpuOnlyReadbackEligibility();
    TestWarmupProbeWritePolicy();
    {
        uint64_t bloom[gpu::ParallelRecorder::kRecGwBloomWords]{};
        uint64_t addrs[4096];
        uint64_t x = 0x123456789ABCDEF0ull;
        for (size_t i = 0; i < 4096; ++i) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            const uint64_t gva = (i < 16u) ? (0x100000ull + static_cast<uint64_t>(i) * 0x10000ull)
                                           : (0x10000000ull + (x & 0x7FFFF0000ull));
            addrs[i] = gva;
            gpu::ParallelRecorder::GwBloomInsert(bloom, gva);
        }
        size_t misses = 0;
        for (size_t i = 0; i < 4096; ++i) {
            if (!gpu::ParallelRecorder::GwBloomMayContain(bloom, addrs[i])) ++misses;
        }
        CHECK(misses == 0, "GwBloomMayContain had %zu false negatives across 4096 64KiB pages", misses);
        size_t fp = 0;
        for (size_t i = 0; i < 4096; ++i) {
            const uint64_t probe = 0xF00000000ull + static_cast<uint64_t>(i) * 0x10000ull;
            if (gpu::ParallelRecorder::GwBloomMayContain(bloom, probe)) ++fp;
        }
        CHECK(gpu::ParallelRecorder::kRecGwBloomWords == 1024u && fp < 4096u,
              "GwBloom 64k-bit filter unexpected saturation (words=%zu fp=%zu)",
              gpu::ParallelRecorder::kRecGwBloomWords, fp);
        std::printf("PASS: GwBloomFilter (64k-bit, 0 FN, %zu/4096 FP)\n", fp);
    }
    TestWave9Regressions();
    TestWave10Regressions();
    TestTruthfulSyncClassifier();
    TestAdaptiveFrameGen();
    TestFrameStatsCollector();
    TestColdCacheInvariants();
    TestWave4And5PerformanceInvariants();
    TestPendingRecords();
    TestShaderPrewarm();
    TestStorageSpan();
    TestMeshBudget();
    TestBatch07Invariants();
    TestPackRtBlendAndTexelBufferTic();
    TestTextureBufferTrackCachedAndIsInteger();
    TestDynamicBindlessCbufArray();
    TestBindlessDemand();
    TestBindlessCbufTableAndGpuBindlessHeap();
    TestBareComputeSsbosAndDescriptorArrays();
    TestPhase3MemoryInvariants();
    TestGmmuTable();
    TestGeometryPlan();
    TestMme64JitParity();
    for (uint32_t n = 0; n < 66; ++n) {
        uint32_t source[68]{}, previous[68]{};
        for (uint32_t bit = 0; bit < 8; ++bit) {
            std::vector<uint32_t> expected, actual;
            for (uint32_t i = bit; i < n; i += 8) {
                source[i + 1] = 1;
                expected.push_back(i);
            }
            gpu::ForEachChangedWord(source + 1, previous + 1, n, [&](uint32_t i) {
                actual.push_back(i);
                previous[i + 1] = source[i + 1];
            });
            CHECK(expected == actual, "word diff n=%u bit=%u", n, bit);
        }
    }
    // Verify SsboReadWatcher tracks compact linear-RT watched ranges (ssbo_idx == UINT32_MAX)
    // across age 0 (same-frame), age 1 (prev-frame), and age >= 2 (async ring) cleanly.
    {
        gpu::SsboReadWatcher watcher;
        const uint64_t lin_gva = 0x137f177f80ull;
        const uint64_t lin_cpu = 0x20100000ull;
        gpu::SsboReadWatcher::WatchedRange wr{lin_cpu, lin_cpu + 128ull, lin_gva, UINT32_MAX, 100u, 0u, 0u};
        watcher.Publish(&wr, 1u, false, 100u);
        bool sf_recent = true;
        CHECK(watcher.GetTierAndRecent(lin_gva, 100u, 60u, &sf_recent) == 0u && !sf_recent,
              "unobserved linear RT must not trigger same-frame stall");
        // Age 2 read -> async ring only (no same-frame stall)
        watcher.Publish(&wr, 1u, false, 102u);
        watcher.OnGuestRead(lin_cpu + 16ull);
        CHECK(watcher.GetTierAndRecent(lin_gva, 102u, 60u, &sf_recent) == gpu::SsboReadWatcher::kTierAsyncRing &&
                  !sf_recent,
              "age>=2 linear RT read must classify as kTierAsyncRing");
        // Age 1 read -> prev-frame tier (no same-frame stall)
        wr.write_frame = 102u;
        watcher.Publish(&wr, 1u, false, 103u);
        watcher.OnGuestRead(lin_cpu + 64ull);
        CHECK((watcher.GetTierAndRecent(lin_gva, 103u, 60u, &sf_recent) & gpu::SsboReadWatcher::kTierPrevFrame) != 0u &&
                  !sf_recent,
              "age==1 linear RT read must classify as kTierPrevFrame");
        // Age 0 read -> same-frame strict stall
        wr.write_frame = 104u;
        watcher.Publish(&wr, 1u, false, 104u);
        watcher.OnGuestRead(lin_cpu + 8ull);
        CHECK((watcher.GetTierAndRecent(lin_gva, 104u, 60u, &sf_recent) & gpu::SsboReadWatcher::kTierSameFrame) != 0u &&
                  sf_recent,
              "age==0 linear RT read must classify as kTierSameFrame");
    }
    // Verify persistent shader compile-failure telemetry (dedup, >16 retention, reset).
    {
        gpu::DebugControlState dbg{};
        const uint32_t wg[3]{64u, 1u, 1u};
        for (uint32_t i = 0; i < 20u; ++i) {
            dbg.RecordCompileFail(0u, 0x100000ull + i * 0x100ull, 0ull, wg, "unsupported_hmma_f32");
        }
        // Duplicate hits increment hit count without inflating unique count.
        dbg.RecordCompileFail(0u, 0x100000ull, 0ull, wg, "unsupported_hmma_f32");
        dbg.RecordCompileFail(1u, 0x200000ull, 0x200400ull, nullptr, "gfx_pair_fail");
        dbg.RecordCompileFail(2u, 0x300000ull, 0x300400ull, nullptr, "mesh_fail");
        CHECK(dbg.compile_fail_cs_unique == 20u, "expected 20 unique cs fails, got %u", dbg.compile_fail_cs_unique);
        CHECK(dbg.compile_fail_cs_hits == 21u, "expected 21 cs fail hits, got %u", dbg.compile_fail_cs_hits);
        CHECK(dbg.compile_fail_gfx_unique == 2u, "expected 2 unique gfx/mesh fails, got %u", dbg.compile_fail_gfx_unique);
        CHECK(dbg.compile_fail_count == 22u, "expected 22 stored fail entries, got %u", dbg.compile_fail_count);
        const std::string txt = dbg.FormatCompileFails();
        CHECK(txt.find("cs_unique=20 cs_hits=21") != std::string::npos, "missing cs counts in FormatCompileFails");
        CHECK(txt.find("unsupported_hmma_f32") != std::string::npos, "missing reason in FormatCompileFails");
        CHECK(txt.find("MESH va=0x300000") != std::string::npos, "missing MESH row in FormatCompileFails");
        dbg.ResetCompileFails();
        CHECK(dbg.compile_fail_count == 0u && dbg.compile_fail_cs_unique == 0u && dbg.compile_fail_gfx_unique == 0u,
              "ResetCompileFails must clear all counters");
    }
    // Verify 2D GOB-column subrect swizzle/unswizzle (dd=1, dz=0, dbd=1) matches SwizzleSubrect bit-for-bit.
    {
        for (bool maxwell : {false, true}) {
            for (uint32_t bpp : {1u, 2u, 4u, 8u, 16u}) {
                const uint32_t dw = 192u, dh = 96u, bh = 4u;
                const uint32_t dx = 13u, dy = 11u, cw = 87u, ch = 53u;
                const size_t dst_sz = gpu::BlockLinearSize(dw, dh, bpp, bh);
                const uint32_t spitch = cw * bpp + 17u;
                const size_t src_sz = static_cast<size_t>(ch) * spitch;
                std::vector<uint8_t> base(dst_sz), ref_dst(dst_sz), col_dst(dst_sz), src(src_sz);
                for (size_t i = 0; i < dst_sz; ++i) base[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
                for (size_t i = 0; i < src_sz; ++i) src[i] = static_cast<uint8_t>((i * 73u + 5u) & 0xFFu);
                ref_dst = base;
                col_dst = base;
                gpu::SwizzleSubrect(ref_dst.data(), dst_sz, src.data(), src_sz,
                                    bpp, dw, dh, dx, dy, cw, ch, bh, spitch, maxwell);
                struct VecIo {
                    std::vector<uint8_t>* buf;
                    static void Read(size_t off, uint8_t* out, size_t n, void* u) {
                        auto* v = static_cast<VecIo*>(u)->buf;
                        std::memcpy(out, v->data() + off, n);
                    }
                    static void Write(size_t off, const uint8_t* in, size_t n, void* u) {
                        auto* v = static_cast<VecIo*>(u)->buf;
                        std::memcpy(v->data() + off, in, n);
                    }
                } io{&col_dst};
                size_t min_off = 0, max_end = 0;
                gpu::SwizzleSubrect3DCols(dw, dh, 1u, bpp, dx, dy, 0u, cw, ch, bh, 1u,
                                          src.data(), src_sz, spitch,
                                          VecIo::Read, VecIo::Write, &io, maxwell, &min_off, &max_end);
                CHECK(ref_dst == col_dst, "2D SwizzleSubrect3DCols mismatch (bpp=%u maxwell=%d)", bpp, int(maxwell));
                CHECK(max_end > min_off && max_end <= dst_sz, "2D SwizzleSubrect3DCols bounds invalid");
                std::vector<uint8_t> ref_un(src_sz, 0xA5u), col_un(src_sz, 0xA5u);
                gpu::UnswizzleSubrect(ref_un.data(), src_sz, ref_dst.data(), dst_sz,
                                      bpp, dw, dh, dx, dy, cw, ch, bh, spitch, maxwell);
                gpu::UnswizzleSubrect3DCols(col_un.data(), src_sz, spitch,
                                            dw, dh, 1u, bpp, dx, dy, 0u, cw, ch, bh, 1u,
                                            VecIo::Read, &io, maxwell);
                CHECK(ref_un == col_un, "2D UnswizzleSubrect3DCols mismatch (bpp=%u maxwell=%d)", bpp, int(maxwell));
            }
        }
    }
    TestTegraSwizzle();
    TestImageRegistryAndGob();
    TestFreeListAllocatorTopDown();
    TestUnifiedMemoryAndGovernor();
    TestMframeRoundTrip();
    TestGeometryPackPreservesPatchVariables();
    TestSpirvBuilderValidation();
    TestNupArchiveAndRomFs();
    TestPhase2ShaderRecompilerPorts();
    TestPhase2NupVdecAndNativeOrder();
    TestConfigQuitHotkey();
    // Regression: Maxwell SM53 LDG encoding 7 (U128) is 4 x 32-bit words, never 8 (stack smash).
    {
        // Control word skipped every 3 instructions (indices 0, 4, 8...).
        const uint64_t prog[8] = {
            0ull, // sched
            // LDC.64 R0, c[0][0x0] (bank=0, off=0, mode=0, size=5, guard=7, A=255, D=0)
            (0xEF95ull << 48) | (7ull << 16) | (255ull << 8) | 0ull,
            // LDG.U.128 R4, [R0] (size=7, guard=7, A=0, D=4)
            (0xEED7ull << 48) | (7ull << 16) | (0ull << 8) | 4ull,
            // (@P0) LDG.U.128 R8, [R0+0x10] (size=7, guard=0, disp=0x10, A=0, D=8)
            (0xEED7ull << 48) | (0x10ull << 20) | (0ull << 16) | (0ull << 8) | 8ull,
            0ull, // sched
            // STG.E.128 [R0+0x20], R4 (size=6, guard=7, disp=0x20, A=0, D=4)
            (0xEEDEull << 48) | (0x20ull << 20) | (7ull << 16) | (0ull << 8) | 4ull,
            // (@P0) STG.E.128 [R0+0x30], R8 (size=6, guard=0, disp=0x30, A=0, D=8)
            (0xEEDEull << 48) | (0x30ull << 20) | (0ull << 16) | (0ull << 8) | 8ull,
            // EXIT (guard=7, flow=15)
            (0xE300ull << 48) | (7ull << 16) | 15ull,
        };
        std::vector<uint8_t> bytes(sizeof(prog));
        std::memcpy(bytes.data(), prog, sizeof(prog));
        shader::ShaderEnvContext env{};
        env.is_maxwell_sass = true;
        env.workgroup_size[0] = 32u;
        const shader::ProgramView view{bytes.data(), bytes.size(), 0x100000ull,
                                       shader::ProgramIsa::Maxwell, shader::ProgramStage::Compute};
        const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "Maxwell SM53 LDG.U.128 (size=7) compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Maxwell SM53 LDG.U.128 SPIR-V invalid: %s", err.c_str());
        }
    }
    // Regression: Maxwell SM53 BRX indexed branch with PBK/BRK arms and 32-byte AlignPc53.
    {
        const auto rel24 = [](int32_t off) -> uint64_t {
            return (uint64_t(uint32_t(off)) & 0xFFFFFFull) << 20;
        };
        const uint64_t prog[15] = {
            0ull, // 0x00 sched
            // 0x08 LDC.64 R0, c[0][0x0]
            (0xEF95ull << 48) | (7ull << 16) | (255ull << 8) | 0ull,
            // 0x10 LDG.U.32 R2, [R0]
            (0xEED4ull << 48) | (7ull << 16) | (0ull << 8) | 2ull,
            // 0x18 PBK -> 0x68 (rel = +0x48)
            (0xE2A0ull << 48) | rel24(0x48) | (7ull << 16) | 15ull,
            0ull, // 0x20 sched
            // 0x28 BRX R2, -0x30 (base_pc = 0x00)
            (0xE250ull << 48) | rel24(-0x30) | (7ull << 16) | (2ull << 8) | 15ull,
            // 0x30 MOV_imm R4, 1
            (0x3898ull << 48) | (1ull << 20) | (7ull << 16) | 4ull,
            // 0x38 BRK
            (0xE340ull << 48) | (7ull << 16) | 15ull,
            0ull, // 0x40 sched (arm 1 aligns 0x40 -> 0x48)
            // 0x48 MOV_imm R4, 2
            (0x3898ull << 48) | (2ull << 20) | (7ull << 16) | 4ull,
            // 0x50 BRK
            (0xE340ull << 48) | (7ull << 16) | 15ull,
            // 0x58 MOV_imm R4, 3
            (0x3898ull << 48) | (3ull << 20) | (7ull << 16) | 4ull,
            0ull, // 0x60 sched
            // 0x68 STG.E.32 [R0+0x4], R4
            (0xEEDCull << 48) | (4ull << 20) | (7ull << 16) | (0ull << 8) | 4ull,
            // 0x70 EXIT
            (0xE300ull << 48) | (7ull << 16) | 15ull,
        };
        std::vector<uint8_t> bytes(sizeof(prog));
        std::memcpy(bytes.data(), prog, sizeof(prog));
        shader::ShaderEnvContext env{};
        env.is_maxwell_sass = true;
        env.workgroup_size[0] = 32u;
        const shader::ProgramView view{bytes.data(), bytes.size(), 0x100100ull,
                                       shader::ProgramIsa::Maxwell, shader::ProgramStage::Compute};
        const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "Maxwell SM53 BRX compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Maxwell SM53 BRX SPIR-V invalid: %s", err.c_str());
            bool has_switch = false;
            for (size_t i = 5; i < out.spirv.size();) {
                const uint32_t wc = out.spirv[i] >> 16;
                const uint32_t op = out.spirv[i] & 0xFFFFu;
                if (op == 251u) { has_switch = true; break; }
                i += wc ? wc : 1u;
            }
            CHECK(has_switch, "Maxwell SM53 BRX must emit OpSwitch");
        }
    }
    // Regression: Maxwell SM53 VMNMX (min/max/acc with 32-bit word & 16-bit immediate operands).
    {
        const uint64_t prog[8] = {
            0ull, // 0x00 sched
            // 0x08 LDC.64 R0, c[0][0x0]
            (0xEF95ull << 48) | (7ull << 16) | (255ull << 8) | 0ull,
            // 0x10 LDG.U.32 R2, [R0]
            (0xEED4ull << 48) | (7ull << 16) | (0ull << 8) | 2ull,
            // 0x18 VMNMX.U32.MAX R3, R2, 0x60, RZ (real encoding shape 0x3b34...)
            0x3b34006060370203ull,
            0ull, // 0x20 sched
            // 0x28 VMNMX.S32.MIN R4, R3, R2, R3 (reg b, signed, max then min)
            (0x3800000000070304ull) | (1ull << 56) | (1ull << 54) | (5ull << 51) | (1ull << 50) | (1ull << 49) | (3ull << 39) | (3ull << 37) | (3ull << 29) | (2ull << 20),
            // 0x30 STG.E.32 [R0+0x4], R4
            (0xEEDCull << 48) | (4ull << 20) | (7ull << 16) | (0ull << 8) | 4ull,
            // 0x38 EXIT
            (0xE300ull << 48) | (7ull << 16) | 15ull,
        };
        std::vector<uint8_t> bytes(sizeof(prog));
        std::memcpy(bytes.data(), prog, sizeof(prog));
        shader::ShaderEnvContext env{};
        env.is_maxwell_sass = true;
        env.workgroup_size[0] = 32u;
        const shader::ProgramView view{bytes.data(), bytes.size(), 0x100200ull,
                                       shader::ProgramIsa::Maxwell, shader::ProgramStage::Compute};
        const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "Maxwell SM53 VMNMX compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Maxwell SM53 VMNMX SPIR-V invalid: %s", err.c_str());
        }
    }
    // Regression: Maxwell SM53 predicated LDL/STS.U8, SULD, and SUATOM OpPhi predecessor tracking.
    {
        // P0 = (R0 == 0) via ISETP.EQ.AND P0, PT, R0, 0, PT
        const uint64_t isetp_eq_p0 = (0x3B66ull << 48) | (2ull << 49) | (7ull << 39) | (7ull << 16) | (0ull << 8) | (0ull << 3) | 7ull;
        const uint64_t prog[12] = {
            0ull, // 0x00 sched
            // 0x08 LDC.64 R0, c[0][0x0]
            (0xEF95ull << 48) | (7ull << 16) | (255ull << 8) | 0ull,
            // 0x10 ISETP.EQ.U32.AND P0, PT, R0, 0, PT
            isetp_eq_p0,
            // 0x18 @P0 LDL.U32 R2, [R0]
            (0xEF44ull << 48) | (0ull << 16) | (0ull << 8) | 2ull,
            0ull, // 0x20 sched
            // 0x28 @P0 STS.U8 [R0], R2 (triggers nested atomic compare-exchange loop inside take)
            (0xEF58ull << 48) | (0ull << 16) | (0ull << 8) | 2ull,
            // 0x30 @P0 SULD.D.2D.U32.B R4, [R0], c[2][0] (is_bound=1, is_typed=1, dim=3, sz=4)
            (0xEB18ull << 48) | (3ull << 33) | (4ull << 20) | (0ull << 16) | (0ull << 8) | 4ull,
            // 0x38 @P0 SUATOM.D.2D.IADD.U32 R8, [R0], R2, c[2][0] (is_bound=!bit54, op=0, dim=3, sz=0)
            (0xEA00ull << 48) | (3ull << 33) | (2ull << 20) | (0ull << 16) | (0ull << 8) | 8ull,
            0ull, // 0x40 sched
            // 0x48 STG.E.32 [R0+0x4], R4
            (0xEEDCull << 48) | (4ull << 20) | (7ull << 16) | (0ull << 8) | 4ull,
            // 0x50 STG.E.32 [R0+0x8], R8
            (0xEEDCull << 48) | (8ull << 20) | (7ull << 16) | (0ull << 8) | 8ull,
            // 0x58 EXIT
            (0xE300ull << 48) | (7ull << 16) | 15ull,
        };
        std::vector<uint8_t> bytes(sizeof(prog));
        std::memcpy(bytes.data(), prog, sizeof(prog));
        shader::ShaderEnvContext env{};
        env.is_maxwell_sass = true;
        env.workgroup_size[0] = 32u;
        const shader::ProgramView view{bytes.data(), bytes.size(), 0x100300ull,
                                       shader::ProgramIsa::Maxwell, shader::ProgramStage::Compute};
        const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "Maxwell SM53 predicated LDL/STS/SULD/SUATOM compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err),
                  "Maxwell SM53 predicated LDL/STS/SULD/SUATOM SPIR-V invalid: %s", err.c_str());
        }
    }
    // Regression: ReadGuestBytesSpan / ZeroGaps across non-contiguous 64 KiB spans & PROT_NONE guard page.
    {
        constexpr size_t kSpan = 65536u;
        constexpr size_t kFakeBaseOff = 0x100000u;
        // Map 4 x 64 KiB: [0]=spanA, [1]=PROT_NONE gap, [2]=spanB, [3]=PROT_NONE guard.
        void* raw = mmap(nullptr, kSpan * 4u, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(raw != MAP_FAILED, "mmap failed for guest_span_read test");
        if (raw != MAP_FAILED) {
            auto* mem = static_cast<uint8_t*>(raw);
            CHECK(mprotect(mem + kSpan * 1u, kSpan, PROT_NONE) == 0, "mprotect gap failed");
            CHECK(mprotect(mem + kSpan * 3u, kSpan, PROT_NONE) == 0, "mprotect guard failed");
            for (size_t i = 0; i < 16u; ++i) {
                mem[kSpan - 16u + i] = static_cast<uint8_t>(0xA0u + i);
                mem[kSpan * 2u + i] = static_cast<uint8_t>(0xB0u + i);
            }
            const uint8_t* fake_fastmem = mem - kFakeBaseOff;
            // Virtual range [0x200000, 0x220000) maps page0->spanA, page1->spanB; page2 unmapped.
            auto tr_noncontig = [&](uint64_t gva, uint64_t* cg) -> uint64_t {
                if (gva >= 0x200000ull && gva < 0x210000ull) {
                    if (cg) *cg = 0x210000ull - gva;
                    return kFakeBaseOff + (gva - 0x200000ull);
                }
                if (gva >= 0x210000ull && gva < 0x220000ull) {
                    if (cg) *cg = 0x220000ull - gva;
                    return kFakeBaseOff + kSpan * 2u + (gva - 0x210000ull);
                }
                if (cg) *cg = 0ull;
                return 0ull;
            };
            uint8_t buf[32]{};
            CHECK(gpu::ReadGuestBytesSpan(fake_fastmem, 0x20FFF0ull, buf, 32u, tr_noncontig),
                  "ReadGuestBytesSpan failed across valid non-contiguous 64 KiB spans");
            bool match = true;
            for (size_t i = 0; i < 16u; ++i) {
                if (buf[i] != static_cast<uint8_t>(0xA0u + i) || buf[16u + i] != static_cast<uint8_t>(0xB0u + i)) {
                    match = false;
                }
            }
            CHECK(match, "ReadGuestBytesSpan copied wrong bytes across 64 KiB boundary");
            // Straddling into unmapped tail at 0x220000 must fail cleanly without SIGSEGV.
            std::memset(buf, 0xCC, sizeof(buf));
            CHECK(!gpu::ReadGuestBytesSpan(fake_fastmem, 0x21FFF0ull, buf, 32u, tr_noncontig),
                  "ReadGuestBytesSpan must reject unmapped tail across 64 KiB boundary");
            // ReadGuestBytesSpanZeroGaps copies valid prefix and zeroes unmapped tail safely.
            CHECK(gpu::ReadGuestBytesSpanZeroGaps(fake_fastmem, 0x21FFF0ull, buf, 32u, tr_noncontig),
                  "ReadGuestBytesSpanZeroGaps should report mapped prefix");
            bool zero_ok = true;
            for (size_t i = 16u; i < 32u; ++i) {
                if (buf[i] != 0u) zero_ok = false;
            }
            CHECK(zero_ok, "ReadGuestBytesSpanZeroGaps did not zero unmapped tail");
            // Direct PROT_NONE guard boundary with truncated contig must stay within contig.
            auto tr_guard = [&](uint64_t gva, uint64_t* cg) -> uint64_t {
                if (gva >= 0x300000ull && gva < 0x310000ull) {
                    if (cg) *cg = 0x310000ull - gva;
                    return kFakeBaseOff + kSpan * 2u + (gva - 0x300000ull);
                }
                if (cg) *cg = 0ull;
                return 0ull;
            };
            CHECK(!gpu::ReadGuestBytesSpan(fake_fastmem, 0x30FFF8ull, buf, 32u, tr_guard),
                  "ReadGuestBytesSpan must stop at PROT_NONE guard page");
            CHECK(munmap(raw, kSpan * 4u) == 0, "munmap failed");
        }
    }
    // Regression: Maxwell SM53 EXIT with FlowTest::FCSM_TR (28) must evaluate false
    // so an observable store between EXIT.FCSM_TR and EXIT remains reachable & emitted.
    {
        constexpr uint32_t kMarker = 0x12345678u;
        const uint64_t prog[6] = {
            0ull, // 0x00 sched
            // 0x08 @PT EXIT.FCSM_TR (FlowTest=28 in bits 0..4, guard=PT=7 in bits 16..19)
            (0xE300ull << 48) | (7ull << 16) | 28ull,
            // 0x10 @PT MOV32I R0, 0x12345678
            (0x0100ull << 48) | (uint64_t{kMarker} << 20) | (7ull << 16) | 0ull,
            // 0x18 @PT STS.U32 [RZ+0], R0 (observable Workgroup store before unconditional EXIT)
            (0xEF5Cull << 48) | (0ull << 20) | (7ull << 16) | (255ull << 8) | 0ull,
            0ull, // 0x20 sched
            // 0x28 @PT EXIT
            (0xE300ull << 48) | (7ull << 16) | 15ull,
        };
        std::vector<uint8_t> bytes(sizeof(prog));
        std::memcpy(bytes.data(), prog, sizeof(prog));
        shader::ShaderEnvContext env{};
        env.is_maxwell_sass = true;
        env.workgroup_size[0] = 32u;
        env.shared_mem_size = 16u;
        const shader::ProgramView view{bytes.data(), bytes.size(), 0x100400ull,
                                       shader::ProgramIsa::Maxwell, shader::ProgramStage::Compute};
        const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "Maxwell SM53 EXIT.FCSM_TR compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err),
                  "Maxwell SM53 EXIT.FCSM_TR SPIR-V invalid: %s", err.c_str());
            // Parse SPIR-V instructions to prove EXIT.FCSM_TR never branches on true and the
            // observable marker store executes in a reachable block.
            const auto& spv = out.spirv;
            uint32_t const_true_id = 0u, const_false_id = 0u, marker_id = 0u;
            bool saw_store_marker = false;
            bool saw_true_branch_return = false;
            uint32_t true_target = 0u, cur_label = 0u;
            for (size_t i = 5u; i < spv.size(); ) {
                const uint32_t w0 = spv[i];
                const uint32_t op = w0 & 0xFFFFu;
                const uint32_t wc = w0 >> 16;
                if (wc == 0u || i + wc > spv.size()) break;
                if (op == 41u && wc >= 3u) const_true_id = spv[i + 2u];      // OpConstantTrue
                else if (op == 42u && wc >= 3u) const_false_id = spv[i + 2u]; // OpConstantFalse
                else if (op == 43u && wc >= 4u && spv[i + 3u] == kMarker) marker_id = spv[i + 2u]; // OpConstant
                else if (op == 248u && wc >= 2u) cur_label = spv[i + 1u];     // OpLabel
                else if (op == 250u && wc >= 4u && const_true_id != 0u && spv[i + 1u] == const_true_id) {
                    true_target = spv[i + 2u]; // OpBranchConditional true_id
                } else if (op == 253u && true_target != 0u && cur_label == true_target) {
                    saw_true_branch_return = true; // OpReturn directly inside a true-guarded exit branch
                } else if (op == 62u && wc >= 3u && marker_id != 0u && spv[i + 2u] == marker_id) {
                    saw_store_marker = true; // OpStore ptr, kMarker
                }
                i += wc;
            }
            CHECK(!saw_true_branch_return,
                  "Maxwell SM53 EXIT.FCSM_TR unexpectedly branched to OpReturn on OpConstantTrue");
            CHECK(marker_id != 0u && saw_store_marker,
                  "Maxwell SM53 EXIT.FCSM_TR eliminated or dropped observable marker store (id=%u stored=%d)",
                  marker_id, saw_store_marker ? 1 : 0);
            (void)const_false_id;
        }
    }
    TestCancelPrefixHandshake();
    TestRetiringSkipsParseBusyWait();
    TestComputeIndexedVbBytesFastPath();
    TestDeferredGwGrowthChainingAndAbsorb();
    TestOverlayPriorityBdaBaseMatchesFullMerge();
    g_failures += static_cast<int>(RunA64JitTests());
    TestTranslationPlan();
    if (argc >= 2) {
        TestMframeShaderSweep(argv[1]);
    }
    if (g_failures == 0) {
        std::printf("\nALL HOST TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\nHOST TESTS FAILED (%d failures)\n", g_failures);
    return 1;
}
