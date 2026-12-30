# CPU Execution: Shared-Cache Optimizing A64 -> x64 JIT / AOT

Traditional single-block x64 JITs put heavy Switch 2 guest code at **9.3–9.8 ms/frame** on the critical path (~66 ms summed across 6 cores) with 87% of busy core time in translated code. Two structural limits cap per-core basic-block JITs on PS5's Zen 2:
1. **Per-core code caches (~1.1 GiB RAM, 6× L3I duplication):** Six cores each hold their own 320 MiB copy of the exact same game functions, competing for Zen 2's 4 MiB per-CCX L3 cache.
2. **2–4 instruction basic blocks:** Guest register loads/stores to `[r15+...]` are 19.7% of hot instructions (30.3% of samples). Unconditional side-exits failed because code bloat hurt Zen 2 I-fetch (+64 dead bytes/block cost +15%).

**PS5_Mariachii** solves both from day one.

> **Live Implementation Status (`cpu/a64_jit.cpp`, `cpu/jit_memory.cpp`, `cpu/x64_emitter.cpp`, `src/live_bringup.cpp`):**
> - **Shared `1024 MiB` lazy-committed RX/RW code cache** (`ps5_vrange_reserve` + `4 MiB` `ps5_vrange_commit` chunks on FW 10.01, stepping down `512 → 384 → 256 → 128 MiB` via `PS5_EXEC_DUAL_VIEW` on FW 13.60+) shared across all 6 guest cores.
> - **6-register-pinned codegen + `CMP`/`B.cond` fusion + up to `64M`-entry demand-paged `flat_table_`** (`24M` fallback) zero-collision dispatch table.
> - **`TranslationPlan` (`jit_plan_<id>.idx`) warmup & session-end save** plus **Tier-2 hot-PC promotion (`MaybePromoteTier2`)** are active.
> - **Dual guest counter rates (`31.25 MHz` Switch 2 / `19.2 MHz` Switch 1)** via inline `CNTVCT_EL0` (`rdtsc`, `~10.5 ns`, 0 exits), lazy exact FP (`EnableFpcrExactMode()`), full scalar FP/NEON, LSE atomics (`LDADDAL`/`CASAL`), and `TPIDRRO_EL0` TLS.
> - **Phase 17 targets** whole-function SSA register allocation and a serialized native code AOT cache (`<title_id>-<build_id>.aot`).

## 1. Single Shared Code Cache Across All 6 Guest Cores

- **Memory savings:** Reclaims ~900 MiB–1.0 GiB of the 13.5 GiB shared pool (directly reducing texture churn and memory-packing faults).
- **L3 I-cache win:** All cores in a Zen 2 CCX execute the exact same physical x64 cachelines.
- **Race-free invalidation (`IC IVAU` / `IC IALLU`):**
  - Never patch live multi-byte code in place while another core executes it.
  - Use **epoch-based reclamation (QSBR)**: each core publishes its current epoch at block-dispatch / SVC / halt boundaries. Invalidated code pages are unlinked from the dispatch table via single aligned atomic pointer stores and recycled only once all 6 cores have passed the invalidation epoch.
  - Per-core state (`CoreState*`) lives strictly in `r15` (never baked as an absolute immediate into shared code); fastmem base lives in `r13` (identical across all cores); plain page-table pointer lives in `r14` (identical per process).

## 2. Two-Tier / AOT Function-Level Compilation

Instead of dynarmic's single-tier 2–4 instruction basic-block translator:

### Tier 1 & Tier 2 — Fast Baseline + Hot-PC Promotion (Live)
- Compiles basic blocks on first execution with minimal latency, warms static regions via `TranslationPlan` (`jit_plan_<id>.idx`), and promotes hot entry PCs via `MaybePromoteTier2`.

### Phase 17 — Whole-Function SSA Compiler + Serialized Native Code AOT Cache
- Discovers guest function boundaries (via NSO `.eh_frame` / `BL` call targets / CFG discovery) and compiles **entire functions** (with internal loops and branches kept inside one native x64 CFG).
- **Cross-block host register allocation:** Keeps hot A64 `X0–X28` / `V0–V31` values in x86-64 GPRs and YMM/XMM registers across internal branches and loops, eliminating most `[r15+...]` load/store traffic **without** side-exit code duplication.
- **Zen 2 code-density rules** (measured on PS5 Pro Zen 2 hardware):
  - Never duplicate cold paths or emit dead padding; keep hot loops compact to fit Zen 2's 4K-uop op-cache and 32 KiB L1I.
  - Eliminate redundant `mov r32, r32`, redundant `movzx`, and dead NZCV materialization (`lahf`/`seto`) when flags are consumed directly by a branch or overwritten before read.
  - Keep fastmem fallback stubs in a **separate cold section** (never interleaved with hot loop bodies).
- **Serialized Native Code AOT Disk Cache (PPTC-style):**
  - Compiled Tier-2 functions are serialized to `/data/mariachii/aot/<title_id>-<build_id>.aot` at session end (never mid-gameplay!).
  - On subsequent launches, the serialized native code AOT image is loaded directly into the shared code cache — near-zero boot compile time and immediate peak CPU speed.

## 3. Fastmem & Inline Counter

- **Direct fastmem:** Guest loads/stores emit a single `mov reg, [r13 + guest_reg]` (exact IEEE-754 and memory ordering preserved). Faults on unmapped/GPU-tracked pages recover via a compact side table mapping `rip -> (guest_pc, register_map)` and re-emit that single instruction through the plain page table (`r14`).
- **Inline `CNTPCT_EL0`:** Emits inline `rdtsc` + fixed-point scale (PS5 Pro TSC is invariant) — zero JIT exits for guest timer reads.
- **Inline exclusives (`LDXR`/`STXR`):** Executed inline via `cmpxchg` / `cmpxchg16b` (`-mcx16`) through fastmem or the plain page table, never falling back to a global monitor mutex.
