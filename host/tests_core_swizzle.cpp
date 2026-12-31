// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "tests_main_internal.h"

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

bool ValidateSpirv(const std::vector<uint32_t>& words, std::string* err_out) {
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

    // Speculative tail sweeps (e.g. 256 KiB shader sweep crossing an unmapped CPU guard past
    // a 64 KiB padded GMMU entry) must fall back to per-page reads, preserve every mapped page
    // in the same 64 KiB unit, and strip unreadable tail pages without setting
    // kMframeSnapshotReadFailed — while an unreadable required page 0 must still fail.
    {
        constexpr uint64_t kShaderStart = kVbCpu + 0x2D000ull; // 3 pages before 64 KiB boundary (0x130000)
        constexpr uint64_t kGuardStart  = kVbCpu + 0x30000ull; // 13 unmapped tail pages in padded 64 KiB GMMU
        constexpr uint64_t kShaderMapEnd = kVbCpu + 0x3D000ull;
        auto sample = in;
        sample.buffers.clear();
        sample.texture_ranges.clear();
        sample.reads = nullptr;
        auto sdraws = draws;
        sdraws[0].vs_gpu_va = kShaderStart;
        sample.draws = &sdraws;
        struct GuardCtx {
            const uint8_t* base;
            uint64_t guard_start;
            uint64_t map_end;
            bool fail_page0;
            uint64_t page0;
        } gctx{fastmem.data(), kGuardStart, kShaderMapEnd, false, kShaderStart};
        sample.translate_user = &gctx;
        sample.translate_span = [](uint64_t gva, uint64_t* contig, void* ctx) -> uint64_t {
            const auto& g = *static_cast<const GuardCtx*>(ctx);
            if (gva >= kVbCpu && gva < kVbCpu + 0x10000ull) {
                *contig = (kVbCpu + 0x10000ull) - gva;
                return gva;
            }
            if (gva >= kShaderStart && gva < g.map_end) {
                *contig = g.map_end - gva;
                return gva;
            }
            *contig = 0;
            return 0;
        };
        sample.read_guest = [](const uint8_t* p, size_t n, uint8_t* dst, void* ctx) -> const uint8_t* {
            const auto& g = *static_cast<const GuardCtx*>(ctx);
            const uint64_t lo = static_cast<uint64_t>(p - g.base);
            const uint64_t hi = lo + n;
            if (g.fail_page0 && lo <= g.page0 && hi > g.page0) return nullptr;
            if (hi > g.guard_start && lo < g.map_end) return nullptr;
            std::memcpy(dst, p, n);
            return dst;
        };
        for (const bool delta : {false, true}) {
            std::unordered_map<uint64_t, uint64_t> hashes;
            sample.delta_page_hashes = delta ? &hashes : nullptr;
            sample.is_delta_frame = false;
            gctx.fail_page0 = false;
            std::vector<uint8_t> wire;
            gpu::MframeData res;
            CHECK(gpu::CaptureMframeToBuffer(sample, &wire) &&
                  gpu::LoadMframeFromBuffer(wire.data(), wire.size(), &res),
                  "speculative guard capture failed (delta=%d)", delta);
            CHECK((res.hdr.flags & gpu::kMframeSnapshotReadFailed) == 0u,
                  "speculative tail hole poisoned completeness (delta=%d flags=0x%x)", delta, res.hdr.flags);
            // Expect 3 required VB pages + 3 mapped shader pages (0x12d000..0x12f000); 13 guard pages stripped.
            CHECK(res.pages.size() == 6u,
                  "speculative tail page count mismatch (delta=%d got=%zu exp=6)", delta, res.pages.size());

            // Now fail required shader page 0: must still report kMframeSnapshotReadFailed.
            gctx.fail_page0 = true;
            hashes.clear();
            CHECK(gpu::CaptureMframeToBuffer(sample, &wire) &&
                  gpu::LoadMframeFromBuffer(wire.data(), wire.size(), &res),
                  "required page0 fail capture failed (delta=%d)", delta);
            CHECK((res.hdr.flags & gpu::kMframeSnapshotReadFailed) != 0u,
                  "required shader page 0 failure was not flagged (delta=%d)", delta);
        }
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
