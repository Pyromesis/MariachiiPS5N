# AGENTS.md — PS5_Mariachii Contributor & Agent Guide

Welcome to **PS5_Mariachii**, a ground-up NX2 (Switch 2) emulator engineered specifically for **PlayStation 5 / PS5 Pro** using the open **PS5 Payload SDK** and our open-source **PS5_Mesa (RADV)** and **PS5_Vulkan** repositories to achieve **100% graphics accuracy at locked native 60 FPS (≤ 16.7 ms)**.

Read this file completely before modifying code, running benchmarks, or debugging graphics on the console.

---

## 1. Documentation Map (Read Before Designing Changes)

Every architectural decision and hardware measurement is documented in `docs/`:

| Document | Read this when working on… |
|---|---|
| [README.md](README.md) | High-level project overview, live PS5 Pro status, and quick-start commands |
| [docs/README.md](docs/README.md) | Master documentation index and the 5 Core Design Laws |
| [docs/platform-facts.md](docs/platform-facts.md) | PS5 Pro hardware (13 logical Zen 2 CPUs, 13.19 GiB stock / 12.81 GiB configured Direct Memory, PT/flex pools, VA map, kernel syscall timings, `clflushopt`, FTP/toolchain quirks) |
| [docs/architecture.md](docs/architecture.md) | System architecture, actual directory layout, measured 60 FPS frame budget, thread priority bands, and subsystem boundaries |
| [docs/gpu-architecture.md](docs/gpu-architecture.md) | 3-stage batch-parallel GPU pipeline, 4-pillar Tegra semantics, ring/pool sizing (`ubo_ring_`, `vtx_ring_`, `desc_buf_`, `rt_pool_`, `tex_cache_`), push constants, and sync invariants |
| [docs/memory-architecture.md](docs/memory-architecture.md) | 256 GiB fastmem (`0xa0_0000_0000`), 16 GiB backing (`0x82_0000_0000`), 16 KiB alignment, 64 KiB units, and lock-free dirty tracking |
| [docs/cpu-jit.md](docs/cpu-jit.md) | Shared `512 MiB` RX/RW A64→x64 JIT cache, 6-reg pinning, `CMP`/`B.cond` fusion, inline `CNTVCT_EL0`, and Phase 10 Tier-2/AOT plans |
| [docs/kernel-and-threading.md](docs/kernel-and-threading.md) | 6-core Switch 2 microkernel, lockless bucketed SVCs (`0x34`/`0x35`), `rdtsc` clocks, and `nx2:*` HLE services |
| [docs/architecture-lessons.md](docs/architecture-lessons.md) | **Mandatory reading before optimizing:** proven Zen 2 / RADV dead ends and hard-won graphics bug root causes from `PS5_Mariachii` |
| [docs/dev-tools.md](docs/dev-tools.md) | **Default dev workflow (Hot-Swap Dev Loop + 6 Velocity Tools):** live TCP debug server (`:6546`), `HotConfig` + native PS5 ELF64 `.o` hot-reloading (`tools/hot_lab.py` + `tools/hot_lab_ab.py`), in-process `hot_soft_restart`, `.mframe` Linux host Vulkan replay, sub-second headless Linux `.nro` runner (`mariachii-run-nro` + `ounce-devkit`), CTest unit/SPIR-V/NRO/modularity suite (`tools/check_modularity.py`), modular multi-TU `ParallelRecorder` / `Stage1FrontEnd` / `A64Jit` / `GuestMemory` / `Microkernel` / `IpcHle` / `PipelineCache` / `MaxwellTranslator` splits, and overlapped console runs |
| [docs/roadmap.md](docs/roadmap.md) | Completed phases (0–16, Milestones 3–4: locked 60.0 FPS across Workload A & Workload B) and Phase 17 roadmap |

---

## 2. Golden Rules (Non-Negotiable Laws)

1. **Open-Source Stack Only:** Every PS5 API, runtime stub, and driver MUST come from the open **PS5 Payload SDK** (`../PS5_Mariachii_deps/native/ps5-payload-sdk`) and our own open-source **PS5_Mesa (RADV)** (`../PS5_Mesa` / `../PS5_Mariachii_deps/radv-release`) and **PS5_Vulkan** (`../PS5_Vulkan`) repositories. Never use proprietary Sony SDKs, firmware dumps, or decryption keys.
2. **No Quality Compromises & No Per-Title Hacks:** Fix root causes in Tegra register semantics, shader lowering, texture decoding, or GPU/CPU synchronization. Never lower resolution, skip passes, or hardcode title-specific workarounds.
3. **Preserve the 60 FPS Parallel Architecture:** Never replace Mariachii's Stage 1 POD arenas, 4-worker Stage 2 secondary command buffers, `VK_EXT_descriptor_buffer`, `VK_KHR_dynamic_rendering`, GPU compute ASTC→BC3, native sparse 2D-arrays, or shared-cache Zen 2 JITs with single-threaded mutable caches.
4. **Verify Switch 2 / NX2 / SM86 Hardware Semantics Against Measured Evidence & Hardware Docs (Never Guess):**
   - Mariachii is a 100% independent ground-up implementation (`shader/native/`, `gpu/shaders/`, `gpu/texture_codec.*`, `video/`, `cpu/a64_jit.*`, `kernel/`, `memory/`).
   - For any Switch 2 / NX2 / SM86 hardware question, NVDRV/Horizon HLE behavior, Maxwell/Ampere GPU engine method, MME64/DMA semantics, or shader lowering edge case, verify against hardware conformance tests (`tests/ounce/`), public NVIDIA/Tegra hardware docs, and optional external reference audits (`python3 tools/upstream_radar.py --repo "$MARIACHII_UPSTREAM_REF" --since <sha> --format md|json`, which filters hardware/semantics commits into `[SM86/SPIR-V ISA]`, `[GPU/MME64/DMA/Host1x]`, and `[NVDRV/Horizon HLE]` and rejects per-title workarounds).
   - Always verify Maxwell3D/Ampere register indices, bitfields, formats, and SPIR-V push-constant/ABI contracts against `gpu/tegra_regs.h` and `shader/native/`.
   - Remember: Maxwell3D register byte offsets convert to **method indices** via `method = byte_offset / 4`.
5. **PS5 Kernel & Memory Laws:**
   - **Map freely (~2 µs), unmap rarely (~40–54 µs), never `mprotect` (~26–43 µs) on a hot path.**
   - **Flush host-written direct memory (`FlushWritten()` / `clflushopt` + `mfence`)** before GPU reads; PS5 direct memory is CPU-cached WB and not automatically GPU-coherent.
   - **Respect VA boundaries:** Never overlap RADV's 32-bit window (`0x2_0000_0000`, 4 GiB) or `RADV_PS5_REGION_BASE` (`0x40_0000_0000`, 256 GiB). Guest backing lives at `0x82_0000_0000` (16 GiB) and fastmem at `0xa0_0000_0000` (256 GiB).
6. **Zero Compiler Warnings & Clean Commits:** Every build via `./tools/build.sh` must compile with zero warnings. Keep comments concise and relevant. Never commit temporary debug logs.
7. **ALWAYS Run Dev Tests & Benchmarks Under Simulated PS5 Fat/Slim Hardware (Never Native PS5 Pro Alone):** Desktop estimates do not transfer to PS5 Zen 2 + FreeBSD + RADV, and native PS5 Pro hides non-Pro memory/GPU regressions (`+2 GiB` extra Direct Memory, `60` vs `36` CUs, `576` vs `448 GB/s` GDDR6). Every automated console test, profiling session, and A/B run MUST engage the built-in **PS5 Fat/Slim Hardware Simulator** immediately at boot (`python3 tools/hot_lab.py ps5-fat on` / `ab --ps5-fat`: real `2,048 MiB` unmapped kernel DM ballast `sim_dm_ballast_mib=2048` + closed-loop `145%` GDDR6/GPU ballast `sim_gpu_scale_pct=145`; dev builds display a live `PS5 FAT/SLIM -2G 145%` vs `PS5 PRO` badge in the performance overlay). Verify visual accuracy (consecutive-frame bursts), steady-state 60 FPS (`<= 16.67 ms`), and Direct Memory headroom under Fat/Slim simulation, and only turn `ps5-fat off` (or `restore-baseline`) when handing the console back idle.
8. **Mandatory Cold-Cache Fat/Slim Acceptance Gate (True First-Time User Experience):** Keep warm-cache runs strictly for isolated live hot-swap steady-state A/B comparisons (`hot_lab.py ab`, where one-time shader compiles would add noise). Every feature, bug fix, optimization, and release acceptance verification MUST pass a **Cold-Cache Fat/Slim Acceptance Gate** under `ps5-fat on` (`-2G 145%`) after wiping persistent emulator caches on `/data/mariachii/` via `python3 tools/hot_lab.py clear-caches` (or `soft-restart --cold-cache --ps5-fat`, which wipes `spirv_cache/sw2_spirv_v6.{bin,idx}`, `spirv_cache/reads_*_v6.idx`, `spirv_cache/radv_pso*_v4.bin`, `jit_plan_*.idx`, and `romfs_cache_*.idx` while strictly preserving `save/` and `config.ini`). Always capture and report full cold-cache compile telemetry (`python3 tools/hot_lab.py cold-report`: `compile_stall_ms`, `sass_gfx_ms`, `gpl_vs_ms`, `gpl_fs_ms`, `aco_cs_ms`, `aco_mesh_ms`, `async_deferred_draws`, cold peak DM pressure, and cold-to-steady-state consecutive-frame visual stability with zero flicker or missing draws) so first-time cold-start performance is continuously pushed faster alongside steady-state 60 FPS.
9. **Mandatory 6-Layer Anti-Whack-a-Mole Verification Gate:** Every emulator change MUST pass the applicable layers below before console deployment or closing a task — never rely on a single workload or ad-hoc spot check:
   - **Layer 1 (Unit, Differential & Private SM86 Shader-Corpus Sweep):** Run `ctest --test-dir build-host` + `python3 tools/shader_corpus.py sweep [--vk-compile]` (Linux GPU 1 + Khronos validation) before any shader/compiler/GPU deploy; **0 new `spirv-val` or VUID failures** allowed. Includes dev-build runtime invariant assertions (`#ifndef MARIACHII_PUBLIC_BUILD`), `A64Jit` unit tests, and the deterministic A64→x64 differential JIT fuzzer (`mariachii-a64-fuzz` / CTest `mariachii_a64_fuzz`, covering ALU/logical-imm, bitfield, mul/div, cond, mem, LDXR/STXR/LDXP/STXP/LSE atomics, scalar FP/FMA/sNaN, NEON AdvSIMD, and fused branches with dirty-page tracking and auto-shrinking).
   - **Layer 2 (Hardware-Verified `ounce-devkit` `.nro` NX2 Conformance Suite):** Local open-source Switch 2 devkit (`$OUNCE_DEVKIT_DIR`, `libounce` + `OunceVK` + `libkaihen` — clean-room only; never touch proprietary firmware dumps). Every root-cause emulator bug fixed MUST add a permanent `< 1 s` open-source `.nro` regression test under `tests/ounce/` (registered in `host/CMakeLists.txt` with `VK_LAYER_KHRONOS_validation`) or a Layer 3 `.mframe` regression entry before closing the task. Whenever Horizon OS, NVN2, or SM86 GPU semantics are ambiguous (e.g., timestamp queries, barrier/syncpoint ordering, memory aliasing, arbiter/condvar edge cases), author a self-contained open-source `.nro` under `tests/ounce/` intended as a **real Switch 2 hardware ground-truth oracle** and flag any unverified oracle `.nro` for the user to run once on real hardware to lock in golden expected results rather than guessing.
   - **Layer 3 (Upgraded Local Golden `.mframe`/`.mseq` Visual, Stage-1 & Multi-Frame Regression Bank — Linux GPU 1):** Before deploying `eboot.bin` for ANY graphics, Stage-1 parser, MME64, recorder, resolve, or sync change, run `python3 tools/mframe_bank.py run` on Linux GPU 1 (`VK_LOADER_LAYERS_DISABLE=VK_LAYER_DUAL3080_offload MESA_VK_DEVICE_SELECT="pci:0000:2e:00.0" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`, serialized via `flock /tmp/mariachii_heavy.lock`):
     - **Golden Triad Locked Into `fast_smoke`:** `workload_a_race24`, `workload_b_dive`, and `workload_c_forest` MUST stay tagged `fast_smoke` so inner-loop `--tag fast_smoke` runs always exercise the Golden Triad; full-bank runs (`python3 tools/mframe_bank.py run`) remain mandatory before every PS5 deploy.
     - **Zero-Tolerance Full-Frame Vetting & Metrics:** Never bank a capture with any visual defect into `mframe_bank/golden/` (broken/repro captures belong strictly in `bug_repros/`). Before promoting any golden, visually inspect BOTH the full 1080p PS5 screenshot AND the Linux GPU 1 replay PNG at `high` resolution (never rely on tiny crops alone). Every `mframe_bank.py run` gates **0 Khronos VUID errors**, **0 NaNs**, **0 silent RT shrinks**, and full-frame pixel metrics (`MAE`, `max_channel_diff`, `diff_pct`, `PSNR`, `p99_diff`, `diff_gt20_pct`, and `white_gt245_pct` / `white_delta_pct` to catch concentrated glitches and whiteout flashes).
     - **Pre-Stage-1 Pushbuffer Verification (`--from-stage1`):** Captures embed a `SectionType::Stage1` start-of-frame `Stage1FrontEnd` snapshot + raw GPFIFO pushbuffers; run `mframe_bank.py run --from-stage1-if-present` (or `mariachii-replay --from-stage1`) to replay through current `Stage1FrontEnd` + `Mme64Jit` and verify both packet invariants and final 1080p pixels.
     - **Multi-Frame `.mseq` Sequences (`MSEQ01`):** Capture consecutive frame sequences (`debug_client.py capture_mseq --frames N [--trigger-pass-delta]` / `mframe_bank.py capture-seq`) — including periodic multi-pass/cubemap transitions — and replay them via `mariachii-replay --seq` **without `ResetReplayState()`** between frames, gating per-frame golden accuracy + inter-frame flicker metrics (`luma_range`, `even_odd`, `tMAE`, `alt_px`) + 0 VUIDs + 0 NaNs.
     - **Zero-Recapture Live & Aliasing Torture Gates:** Run `mframe_bank.py run --tag fast_smoke --repeat-live 3 --torture-aliasing` against existing goldens to exercise multi-frame live pool persistence (no `ResetReplayState()` between iterations) and synthetic zombie RT-over-depth / stale `gpu_written` SSBO-over-VB aliasing injection.
     - **Lockstep Shader Corpus Harvest:** Immediately run `python3 tools/shader_corpus.py harvest --from-bank` (and refresh the baseline sweep once verified) whenever new vetted goldens are added so Layer 1B grows in lockstep with Layer 3.
   - **Layer 4 (Unattended PS5 Fat/Slim Hardware Matrix & Multi-Minute Soak):** Single-frame `.mframe` replays and shader sweeps do not catch multi-frame runtime dynamics; pre-release acceptance runs `python3 tools/console_matrix.py` across the full installed workload matrix under `PS5 FAT/SLIM -2G 145%` (warm + cold-cache + 16-frame consecutive bursts + full native RT resolution check) AND includes **multi-minute sustained gameplay & area/course-transition soak runs** verifying Direct Memory fragmentation/reclamation stability (`dm_free_mib` non-drifting, zero OOMs), audio/streaming continuity, cold-cache recovery, and multi-frame timing/sync race immunity.
   - **Layer 5 (Hardware Conformance Oracle Diff Ratchet):** Cross-checks CPU ISA/FP/NEON/atomics, kernel/SVC, IPC/FS, NVDRV/GSV, Vulkan/SM86 compute, tiling, sync, media, and audio invariants against measured NX2 hardware conformance reference results with zero regressions.
   - **Layer 6 (Offline Boot-to-Title Regression Gate — `tools/boot_gate.py`, 100% Deterministic, Zero PS5 Runs):** Before every PS5 deploy, run `python3 -B tools/boot_gate.py run` (serialized via `/tmp/mariachii_heavy.lock` with `MemAvailable >= 6000 MiB`) to guarantee no boot-to-title regressions across the library:
     - **6A (`.mboot` Full-Library Boot Choreography Replay, `< 1 s`):** Replays recorded `MBOOT001` (`.mboot.zst`) `IpcHle`/NVDRV/`nx2:gpu`/`nx2:vi2`/`OnCpuMemoryUnmap`/applet/audio boot traces directly against `IpcHle` via `build-host/mariachii-boot-trace` (private bank under `${MARIACHII_QA_DIR}/mboot_bank/`, strictly outside git; zero ROMs/Vulkan/PS5 needed; `0` diverged ioctls/VA-regions/GPFIFO spans allowed).
     - **6B (Boot-Transition `.mseq` Gate):** Reuses `tools/mframe_bank.py run --tag boot_transition --jobs 1 --from-stage1-if-present --repeat-live 2` on Linux GPU 1 across 3–6 frame **2D splash → first 3D title** `.mseq` windows per engine family (0 VUIDs, 0 NaNs, 0 RT shrinks, non-black, lockstep shader harvest).
     - **6C (Offline `PS5_Mesa` RADV/ACO `gfx1030` Shader & Hang Gate):** Runs `tools/shader_corpus.py sweep --aco-gfx1030` (`build-host/mariachii-aco-check`) compiling harvested SPIR-V through our local `PS5_Mesa` RADV + ACO `gfx1030` compiler (`ACO_DEBUG=validateir,validatera`, zero AMD GPU required) plus deterministic static SPIR-V hang/hazard checks (`unbounded_loop`, `invalid_image_atomic`, `workgroup_lds_overflow`, `0` new regressions against `aco_baseline.json`).
10. **Mihawk Authorship, SPDX Copyright Headers & GPL-3.0 Section 7(b)/(c) Attribution:**
    - Every original PS5_Mariachii source, header, assembly, GLSL shader, CMake, and script file MUST carry Mihawk's standard SPDX header at the top (after any `#!` shebang):
      - `SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>`
      - `SPDX-License-Identifier: GPL-3.0-only`
    - **GPL-3.0 Section 7(b) & 7(c) Additional Terms:** `NOTICE.md` MUST retain the explicit GPL-3.0 Section 7(b) and 7(c) Additional Terms block requiring preservation of `Copyright © 2026 Mihawk (https://github.com/mihawk-99) — PS5_Mariachii` across source headers, `NOTICE.md`, and interactive Appropriate Legal Notices (the in-app **About Mariachii** / **Licenses** screen and startup log banner), and requiring modified versions to be clearly marked as modified. Keep `README.md`'s friendly **"Using This Code?"** credit box separating GPL-3.0-only (+ Section 7(b)/(c)) legal obligations from community credit requests, and never impose a forced gameplay-frame HUD watermark as a license condition.
    - **Preserve upstream & adapted notices:** Never overwrite existing permissive/compatible SPDX licenses (`MIT`, `GPL-3.0-or-later`) or upstream copyright attributions on adapted/third-party files (e.g., generated headers `*_spv.h`, `ui/generated/*`, `ui/locales/*`, `LICENSES/*`).
    - **Release & source packaging hygiene:** Whenever adding tracked files, updating `NOTICE.md`, or modifying embedded GPU shaders or companion `PS5_Mesa` sources, update `tools/release-inputs.tsv` (ensuring `NOTICE.md` ships in `Mariachii-Source.tar.gz` and `PPSA99021.zip`) and verify `python3 tools/build_gpu_shaders.py --check` and `python3 -B tools/test_package_source.py` pass cleanly.
11. **Modularity Guardrail (`tools/check_modularity.py` + CTest `modularity_guardrail`):** Enforce hard ceilings across all eligible first-party files: `<= 2,800` physical lines AND `<= 163,840` bytes (`160 KiB`) independently, with specialized ceilings for `gpu/parallel_recorder.h` (`<= 1,100` lines), `kernel/ipc_hle.h` (`<= 1,100` lines), and thin CMIF/TIPC router `kernel/ipc_hle.cpp` (`<= 2,500` lines). Place new or expanded Horizon service handlers in domain-specific `kernel/ipc_*.{h,cpp}` modules and register fallbacks in the explicit `FallbackPolicy` table; keep private state in `*_internal.h` / `*_state.h` headers rather than bloating high-fan-out public headers.

---

## 3. What NEVER To Do (Strict Anti-Patterns)

### Architecture & Platform
- **NEVER use `thread_local` on any hot path.** On PS5 Payload SDK it lowers to emulated `__emutls_get_address` function calls. Pass explicit context pointers instead.
- **NEVER assign spread-out PS5 `SCHED_FIFO` priorities across guest threads (`256..767`):** PS5 priorities are strict non-timesharing real-time FIFO. Keep all guest threads at one uniform host priority (`600`, below GPU/WSI `340..384` and above background packers `720..730`) while letting `Microkernel::CoreSched` enforce Horizon's exact 0..63 per-core preemption, and initialize all kernel/IPC/log mutexes with `PTHREAD_PRIO_INHERIT`.
- **NEVER poll condition variables with 5 ms `pthread_cond_timedwait` loops in hot SVCs (`0x34`/`0x1c`/`0x1a`):** use pure `pthread_cond_wait` on infinite waits (woken via broadcast on `Shutdown()`), and always retry on CAS failure in `AcquireGuestMutex` before sleeping.
- **NEVER perform write + rename on `/data` during active gameplay.** It stalls file I/O across *every* thread for ~2 seconds. Flush caches/saves only at session end.
- **NEVER enable global Full LTO (`CMAKE_INTERPROCEDURAL_OPTIMIZATION`)** without automated console boot tests (previously broke PS5 boot).
- **NEVER use system `memcmp` on hot paths** (byte-at-a-time on PS5); Mariachii links a 32-byte AVX2 `memcmp`/`bcmp` (`~59 GB/s`).
- **NEVER add per-draw heap allocations or cross-thread hand-offs** inside Stage 1 or Stage 2 workers.
- **NEVER grow `kernel/ipc_hle.cpp` past `2,500` lines** with inline Horizon service handlers; route new services into domain-specific `kernel/ipc_*.{h,cpp}` units and classify fallbacks via `FallbackPolicy`.
- **NEVER run concurrent heavy host replays/builds or `-j$(nproc)` compiles (Host Anti-OOM Law):** The dev host has limited free RAM (~17–19 GiB available) and OOM kills the entire IDE cgroup. ALWAYS serialize every `mariachii-replay`, `mariachii-shader-sweep`, `mframe_bank.py`, `gdb`, `ctest` Vulkan run, and C++/PS5 build with `flock /tmp/mariachii_heavy.lock`, cap all builds to `-j4`, never overlap `VK_LAYER_KHRONOS_validation` across subagents, and keep at most 2 concurrent heavy subagents.
- **NEVER wrap self-locking scripts in an outer `flock /tmp/mariachii_heavy.lock`:** `tools/boot_gate.py`, `tools/tester_hub/scripts/05_build_tester_eboot.sh`, and any other self-locking gate script acquire `/tmp/mariachii_heavy.lock` internally — wrapping them in an outer `flock` causes a self-deadlock.
- **NEVER use `edit_file` on generated files `> 450 KiB`** (such as `ui/generated/font_atlas.h` `734 KiB`): IDE diff previews can truncate files past `512 KiB` with `... [truncated for diff preview]`. All eligible first-party source files are kept `<= 160 KiB` by `tools/check_modularity.py`; edit oversized generated files only through their generator scripts or targeted Python scripts.

### Graphics & Vulkan (Hard-Won Traps)
- **NEVER select `VK_FORMAT_B8G8R8A8_SRGB` or `VK_FORMAT_R8G8B8A8_SRGB` for the WSI swapchain.** Switch 2 tonemapping shaders already output sRGB-encoded color to a `UNORM` swapchain; an `_SRGB` swapchain causes double-gamma washout. Always pick `VK_FORMAT_B8G8R8A8_UNORM` (`fmt=44`).
- **NEVER omit `RenderAreaLayout` / `RescalingLayout` push constants** on graphics, compute, or mesh-emulation pipelines. Mariachii's `shader/native/` blit-constants lowering reads `{width, height, 0, 0}` at push-constant offset `0`; omitting it breaks SMAA and fullscreen blits into solid `(0,0)` color smears and 1px H/V lines.
- **NEVER ignore Maxwell3D `render_enable` (`0x556`) / `render_enable_override` (`0x651`)** on `ClearSurface` (`0x674`), and never forget to initialize `regs_[0x556] = 1` (`True`) at startup.
- **NEVER retire `rt_pool_` slots aggressively (e.g. 45 frames)** — frozen menu/transition snapshot RTs (e.g., `0x811e04d000`) are sampled 150–300+ frames later. Keep `600`-frame (10 s) retention so frozen snapshots survive without causing Course Load OOMs.
- **NEVER cap `tex_cache_` non-sparse VRAM too low (1.4–2.25 GiB thrashes during racing) or too high (3.5 GiB can OOM Course Load on 12 GiB Direct Memory).** Keep it balanced at `2.75–3.20 GiB` (`2750 / 2950 / 3200 MiB`) with paced `ReapRetired()` (`24–48` textures/frame).
- **NEVER wait only on `COLOR_ATTACHMENT_OUTPUT_BIT` when blitting to the WSI swapchain** or share 2 `render_done_sems_` across 5 swapchain images. Always wait on `TRANSFER_BIT | COLOR_ATTACHMENT_OUTPUT_BIT` and index `render_done_sems_[swap_idx % kMaxSwapImages]`.
- **NEVER submit `upload_cb_` as a separate `vkQueueSubmit` before `primary_cb_` on `PS5_Mesa`:** two submits per frame explodes `radv/ps5` `suspend_ms` 65× (`27 ms` → `1,966 ms`). Always batch `{upload_cb_, primary_cb_}` into one `vkQueueSubmit`.
- **NEVER let `PresentClientBuffer` return before dynamic guest VBs/IBs/UBOs/SSBOs/compute-UBOs are snapshotted** (causes live texture/HUD flicker), and never hold `PresentClientBuffer` across `RunWorkerResolveTextures` + `RenderFrameParallel`: wake `gpu_present_snapped_` via `on_guest_snap_done` right after `ResolveComputeDispatches` while flushing deferred GPU semaphores after `ResolveDrawTextures()` completes.
- **NEVER run `zstd1_packer` in urgent (`pack_age = 6s`) mode during active racing:** boot/course-load reclaim runs through `t = 85s` (`urgent < 448 MiB`), while active racing (`t >= 85s`) stays asleep above `320 MiB` (`urgent < 224 MiB`, `pack_age = 50s`) to prevent SMP TLB shootdowns and live `SIGSEGV` zstd unpack storms.
- **NEVER disable RADV DCC (`RADV_DEBUG=nodcc`)** as a guess. Prove the first incorrect pass before touching driver flags.
- **NEVER trust 1-FPS screenshots alone to declare "zero flickering."** 1-FPS captures sample 1 in 60 frames and can easily miss 60 Hz alternating-frame or 1-frame sync flickers. Always inspect **consecutive-frame burst captures** when debugging flicker.

### Git, Privacy & Console Hygiene
- **NEVER omit Mihawk's SPDX copyright/license header on new original files, and NEVER overwrite upstream/third-party copyright or license notices** on adapted files (see Rule #10).
- **NEVER push to git remotes** unless the user explicitly asks. Commit locally on `main` only after real PS5 Pro hardware verification passes.
- **NEVER include commercial title names, commercial Program IDs, or key/decryption instructions** in code, comments, documentation, or commit messages. Describe workloads generically by rendering/system characteristics (e.g., `Workload A`, `Workload B`, `Workload C`).
- **NEVER commit private binary captures** (application packages, `.lxtrace`, `.spv` shader dumps, `.ppm`/`.png` captures, `.rdc` files). Keep temporary captures strictly outside the repo (e.g., scratch dir or `/tmp`).
- **NEVER run `NLST` against the PS5 FTP server** (`port 2121`) — it returns `502 Command not recognized`. Always use exact paths with `RETR` / `STOR` / `DELE`.
- **NEVER leave temporary flags or dumps on the PS5 Pro** (`/data/mariachii/capture.flag`, `pass_dump.flag`, `burst.flag`, `script.txt`, `shot_*.ppm`, `crop_*.ppm`, `*.spv`) after finishing a task.

---

## 4. Build, Deploy, Test & Capture Workflows

### Shared PS5 reservation for Codex, Gemini and all subagents

Only the designated lead of each session may operate the PS5. Subagents stay off the PS5 and hand console checks to their lead. Obtain user authorization first. Both sessions must use the same host and the same `/tmp/mariachii_ps5.lock` across all checkouts. Run this local status command at handoff.

```bash
python3 -B tools/ps5_lock.py status
```

For an authorized multi-command run, open **one** reservation shell. Substitute the operator and task labels. For an existing live build, omit `--eboot`. Use a short, non-sensitive purpose.

```bash
python3 -B tools/ps5_lock.py run --owner Codex --purpose acceptance --wait 120 \
    --eboot dist/PPSA99021/eboot.bin -- bash --noprofile --norc -i
```

- Run **every** console step below inside that same shell, including the first live status check, backups, FTP, deployment, launch, debug traffic, input, hot swaps, captures, shutdown and cleanup. This includes sibling SDK tools and custom scripts. For a single command replace the shell with that command. The Mariachii tools automatically reserve individual operations. The outer reservation also protects the gaps. Pass the descriptor to console subprocesses using `ps5_lock.child_kwargs()` in Python. Never start competing console runs inside one reservation.
- The default is immediate refusal when busy (exit 75). A bounded `--wait` is optional. Continue offline work on contention. Never delete, replace or forcibly unlock the file, kill the holder or wrap the helper in another console flock. The kernel releases ownership when the last participating descriptor closes. Status reports only the local reservation. Manual play, old processes, other computers and unwrapped tools can still use the console.
- After acquisition confirm the console is idle before changing or deploying anything, or verify the exact active session the user assigned to you. On unclear state, a different build or an unexpected app, stop and coordinate. Never close someone else's run. `--eboot` pins the executable digest before waiting. `tools/run.sh` checks the staged snapshot against it before upload. Revalidate the candidate if sources or artifacts changed.
- Keep the host build and replay lock `/tmp/mariachii_heavy.lock` separate. Finish host preflight and release that lock before waiting for the PS5. Avoid holding the console while queued for host work. Use separate logs for each run.
- Before exiting the reservation, finish all child commands, release injected input, undo your temporary changes, restore the prior shortcut and follow the agreed handoff. Preserve user files and any changes made by someone else. Report incomplete cleanup or a lost connection to the next operator. If a session died, inspect the actual console state before resuming.

### Building
CMake builds in `build/ps5` (not `build/`). Always build through `./tools/build.sh`:
```bash
cd /path/to/PS5_Mariachii
./tools/build.sh
```
Output: `dist/PPSA99021/eboot.bin` (must compile with **0 warnings**).

#### Dual `PS5_Mesa` Archive Rebuild Rule
Whenever modifying `../PS5_Mesa`, rebuild **BOTH** PS5 static archives (plus the host `.so` when changing shared RADV/ACO code):
1. **Release/public & non-PGO tester builds (`MARIACHII_PUBLIC_BUILD=1`):** rebuild `../PS5_Mariachii_deps/radv-release/lib/libvulkan_radeon.ps5.a` via `flock /tmp/mariachii_heavy.lock ninja -C ../PS5_Mesa/build-ps5-rel -j4 src/amd/vulkan/libvulkan_radeon.a` and atomically copy it into `../PS5_Mariachii_deps/radv-release/lib/libvulkan_radeon.ps5.a`.
2. **Default dev PGO builds (`MARIACHII_PUBLIC_BUILD=0`):** rebuild `.deps/radv-pgo-use/lib/libvulkan_radeon.ps5.a` via `flock /tmp/mariachii_heavy.lock env JOBS=4 ./tools/build-dev-radv.sh`.
3. **Host offline ACO checker (`mariachii-aco-check`):** when editing shared RADV/ACO code, also rebuild `../PS5_Mesa/build-host/src/amd/vulkan/libvulkan_radeon.so` via `flock /tmp/mariachii_heavy.lock ninja -C ../PS5_Mesa/build-host -j4 src/amd/vulkan/libvulkan_radeon.so`.

### Running on PS5 Pro (`192.168.50.115`)
```bash
PS5_HOST=192.168.50.115 ./tools/run.sh <run_name> <timeout_seconds>
```
Logs are saved to `build/runs/<run_name>.log` (full klog) and `build/runs/<run_name>.out`.

### Reference Benchmark Profiles
| Profile | Workload Characteristics |
|---|---|
| **Workload A** | Multi-pass 3D vehicle/racing benchmark (`128–134` passes, `2,400–3,200` draws) |
| **Workload B** | Heavy GPU-indirect voxel benchmark (`77–126` passes, `6,126–7,018` draws) |
| **Workload C** | Large open-world streaming & area-transition stress workload |

### Default Developer Velocity Workflow (Hot-Swap Loop + 6 Velocity Tools — see [docs/dev-tools.md](docs/dev-tools.md))
Always use the **Hardened Hot-Swappable Dev Iteration Loop** and these tools by default instead of slow rebuild → FTP → reboot loops (~140 s → ~20–192 ms live):
0. **Hot-Swappable PS5 Pro Dev Loop (`platform/hot_config.h`, `platform/hot_abi.h` ABI v2, `platform/hot_loader.{h,cpp}`, `tools/hot_lab.py` — dev builds only, 0 overhead in `MARIACHII_PUBLIC_BUILD=1`):**
   - **Live parameter tuning (median `15.1 ms` cmd / `20.5 ms` verified activation, p95 `36.1 ms`, no restart):** `python3 tools/hot_lab.py set <key=val ...>` / `rollback config` / `restore-baseline` / `reset` / `status` (all 32 `HotConfig` parameters wired end-to-end across sync, Stage-1/Stage-2, residency/DM, PSO, JIT Tier-2, 13-CPU affinities, and HLE knobs; unknown keys and invariant violations rejected explicitly; reads via `HOT_PARAM(field)`, which folds to `constexpr` in public builds).
   - **Live invalidation consumers:** `python3 tools/hot_lab.py jit-invalidate [tier2|all]` and `shader-invalidate <va>` execute at the next quiescent frame boundary and verify execution telemetry (`jit_epoch`, `freed_bytes`, `evicted`).
   - **Genuine native Zen 2 `.o` hot-reloading (median `191.9 ms`, p95 `196.6 ms` full C++ edit → compile → upload → activation → first live execution, zero `/data` writes):** Compile any of the **8** strategy modules (`sync_policy`, `stage1_prep`, `stage2_sched`, `residency_policy`, `hle_service_hook`, `jit_tier2_emit`, `shader_policy`, `resolve_policy` under `hot_modules/`) with `python3 tools/hot_lab.py build-mod <src.cpp> --target ps5` (~`74–149 ms`), stream live over TCP `:6546` with `python3 tools/hot_lab.py load <slot> <mod.o>` (`~25 ms` upload / `39 ms` to first live execution into `ps5_exec_alloc(PS5_EXEC_DUAL_VIEW)`). Every dispatch site is protected by 32-reader QSBR + `inflight` refcount + `MARIACHII_HOT_CALL_GUARDED` `sigsetjmp`/`siglongjmp` fault recovery (`SIGSEGV`/`SIGILL`/`SIGBUS`/`SIGFPE` quarantine faulty modules and restore built-in execution without crashing). Verified rollback `gen N → N-1` takes `26.6 ms` median, `gen 1 → 0` (built-in) takes `18.8 ms` median, and single-command `restore-baseline` takes `19.9 ms` median.
   - **Scientifically gated live A/B/A & parameter sweeps:** `python3 tools/hot_lab.py ab --name <id> (--set k=v ... | --mod slot:file.cpp) --aba [--input-script <file>]` measures real hardware `MRFRAME1` flip-observer metrics (displayed FPS, 1%/0.1% lows, p50/p95/p99/p99.9/max, missed deadlines, max consecutive misses, GPU/CPU util, `dm_free_mib`, `nan_producers`, 16-frame visual burst stability), rejects incomplete/drifting runs (`INVALID`), and auto-rolls back any regression. Use `sweep` for multi-value parameter sweeps and `bench-latency` for repeated console timing audits.
   - **In-process guest soft-restart (median `10.41 s`, p95 `11.45 s` to first new title present; no `PPSA99021` exit or `eboot.bin` redeploy):** `python3 tools/hot_lab.py soft-restart` recycles the guest while keeping `VkContext`, `UiRenderer`, `HotConfig`, and loaded native hot modules resident.
   - **Dev-Only PS5 Fat/Slim Hardware Simulator (`sim_dm_ballast_mib`, `sim_gpu_scale_pct`, `tools/hot_lab.py ps5-fat on|off|status`, `--ps5-fat` on `ab`/`sweep` — 0 overhead in `MARIACHII_PUBLIC_BUILD=1`):** Simulates non-Pro Fat/Slim PS5 constraints live on a PS5 Pro without restarting: `sim_dm_ballast_mib=2048` reserves **real unmapped kernel Direct Memory** via `sceKernelAllocateDirectMemory` (so `ps5_memory_query()`, RADV, `TextureCache`, `RtMemoryArena`, and `zstd1_packer` hit the exact `~10.8 GiB` Fat/Slim DM wall), while `sim_gpu_scale_pct=145` injects a closed-loop, hardware-timestamp-calibrated rotating-`16 MiB` GDDR6 bandwidth ballast inside the single `primary_cb_` (before `guest_writes_event_` — zero extra `vkQueueSubmit`) to model Fat/Slim's `~45%` slower GPU/GDDR6 throughput and readback timing. Combine `python3 tools/hot_lab.py ps5-fat on && python3 tools/hot_lab.py soft-restart` to test cold Fat/Slim boot & scene loads, or pass `--ps5-fat` to `hot_lab.py ab` / `sweep` for auto-restoring Fat/Slim A/B gates.
   - **Rule:** Keep all persistent guest state, Vulkan handles, and memory tables host-owned (`eboot.bin`); hot modules own only pure code + small private scratch via versioned `HotHostApi` (`platform/hot_abi.h`, ABI v2). Bake final winning policies into static `eboot.bin` and verify `PS5_PGO=use` + `MARIACHII_PUBLIC_BUILD=1` (0 warnings, 0 hot symbols) before shipping.
1. **Live TCP Debug Server (port `6546`) + `tools/debug_client.py`:** Query a running console live before rebuilding or uploading flags (`ping`, `status`, `screenshot --scale {1,2,3} --out /tmp/shot.png`, `pass_dump`, `pass_draws <idx>`, `profile`, `reject <va>` / `unreject <va>` / `clear_rejected`, `flag <vtx_static|hle_dp_skip|sync_mode|profile_once> <val>`, `sync_trace [ms] --out /tmp/s.sync`, `hot_status`/`hot_set`/`hot_load`/`hot_rollback`/`hot_unload`/`hot_restore_baseline`/`hot_jit_invalidate`/`hot_shader_invalidate`/`hot_soft_restart`, `log [lines] [filter]`, `capture_mframe --out /tmp/scene.mframe`). Always run `hot_lab.py restore-baseline` and `clear_rejected` when done.
2. **Host `.mframe` Capture & Linux Vulkan Replay (`build-host/mariachii-replay`):** Configure once with `cmake -S host -B build-host -G Ninja && flock /tmp/mariachii_heavy.lock cmake --build build-host -j4`. Capture a live frame via `debug_client.py capture_mframe --out /tmp/bug.mframe` (or a consecutive sequence via `debug_client.py capture_mseq --frames 4 --out /tmp/bug.mseq`), then replay locally on Linux Vulkan/RenderDoc in `< 0.5 s` (`flock /tmp/mariachii_heavy.lock ./build-host/mariachii-replay /tmp/bug.mframe --out /tmp/replay.png [--pass-dump] [--from-stage1] [--repeat-live 3] [--torture-aliasing] [--sw]`).
3. **Sub-Second Headless Linux `.nro` Reproducer Loop (`tools/build_ounce_roms.sh` + `build-host/mariachii-run-nro`):** When debugging an SM86 GPU pass/indirect-draw issue, multi-core kernel/JIT race, or Direct Memory / scene-transition purge bottleneck, distill it into a small open-source Switch 2 `.nro` under `tests/ounce/` (`libounce` + `OunceVK` / EGL), build all `.nro` targets reproducibly via `./tools/build_ounce_roms.sh`, and run end-to-end through Mariachii's real `GuestMemory` + `A64Jit` + `Microkernel` + `IpcHle` + `Stage1Front` + `ParallelRecorder` on Linux Vulkan in `< 1 s`:
   ```bash
   ./tools/build_ounce_roms.sh
   VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./build-host/mariachii-run-nro \
       ./build-host/ounce_roms/dm_scene_transition.nro \
       --arg "dm_scene_transition.nro --ctest" --dm-mib 1024 --frames 63 \
       --expect-exit --expect-scene-transition --expect-nonblack \
       --expect-rgb 960,540,25,175,235,10 --out /tmp/repro.png
   ```
   Register every permanent `.nro` regression test in `host/CMakeLists.txt` so `ctest` guards it automatically.
4. **Native Linux Unit, SPIR-V & `.nro` CTest Suite (`build-host` / CTest):** Run `flock /tmp/mariachii_heavy.lock cmake --build build-host -j4 && flock /tmp/mariachii_heavy.lock ctest --test-dir build-host --output-on-failure` before every console deploy. Pass a `.mframe` (`./build-host/mariachii-host-tests /tmp/bug.mframe`) to `spirv-val`-sweep up to 64 unique captured Switch 2 `(VS, FS)` pairs locally.
5. **Modular Multi-TU Splits (`ParallelRecorder`, `Stage1FrontEnd`, `A64Jit`, `GuestMemory`, `Microkernel`, `IpcHle`, `PipelineCache`, `MaxwellTranslator`):** Keep edits scoped to the right translation unit and private internal headers so incremental PS5 (`PGO=use` / `PS5_PGO=off`) and host rebuilds stay fast and `python3 -B tools/check_modularity.py` stays at 0 violations:
   - **`ParallelRecorder` (`gpu/parallel_recorder.h <= 1,100L`):** focused TUs across `gpu/parallel_recorder_{init,rt,depth_volume,image_copies,image_history,invalidation,ssbo,storage_ranges,storage_readback,storage_sync,bindless,resolve,resolve_buffers,resolve_presync,resolve_tex,resolve_completion,resolve_cs,compute_bindings,compute_workers,pipeline_compile,promotions,draws,workers,worker_bindings,frame,frame_passes,frame_compute,frame_copies,frame_submit,present}.cpp` + private `gpu/parallel_recorder_{internal,rt_internal,resolve_internal,resolve_state,compute_state,frame_internal,frame_record,upload}.h` and `gpu/recorder_*_inl.h`.
   - **8-TU `Stage1FrontEnd`:** `gpu/stage1_{front,channel,gpfifo,maxwell3d,fermi2d_dma,compute_dma,pass_emit,vb_ranges}.cpp` (+ `stage1_internal.h`).
   - **9-TU `A64Jit`:** `cpu/a64_jit{,_int,_fp_scalar,_simd_fp,_simd_int,_simd_shift,_simd_ldst,_mem_atomic,_tier2}.cpp` (+ `a64_jit_internal.h`).
   - **6-TU `GuestMemory` & 5-TU `Microkernel`:** `memory/guest_memory{,_fault,_residency,_swap,_burst,_packer}.cpp` (+ `guest_memory_internal.h`) and `kernel/microkernel{,_sync,_debug,_mem,_svc}.cpp` (+ `microkernel_internal.h`).
   - **Domain-split `IpcHle` (`kernel/ipc_hle.h <= 1,100L`, `kernel/ipc_hle.cpp <= 2,500L`):** thin router + `kernel/ipc_hle_{internal,service_state,gpu_state,gpu_internal}.h`, `kernel/ipc_{hid,gpu_va,save_fs,audio,nvdrv,vi,video,fs,am,sys,account_net,gpu_submit}.{h,cpp}`, `kernel/ipc_nvdrv_nx2.cpp`, and `kernel/ipc_{hle_gpu,hle_gpu_render,hle_state,pad}.cpp`.
   - **Modular Shader & Platform/Loader Units:** `shader/native/maxwell{,_mem,_alu}.cpp` (+ `maxwell_internal.h`), `shader/pipeline_cache{,_compute,_gpl}.cpp` (+ `pipeline_cache_internal.h`), `loader/nup_archive{,_stream}.cpp` (+ `nup_archive_internal.h`), and `platform/tester_client{,_bundle,_upload}.cpp` (+ `tester_client_internal.h`).
6. **Overlapped Console Runs & Parallel Subagents:** Launch 60–165 s PS5 `./tools/run.sh` sessions in the background and use that window productively (live `:6546` queries, host `ctest`/`.mframe`/`.nro` runs, log analysis, or read-only research subagents) rather than sitting idle. Keep clean benchmark runs untouched by live polling or `/data/mariachii/*.flag` files.

### 6-Layer Anti-Whack-a-Mole Verification Commands
Private QA artifacts live outside git and `/tmp/` under `${MARIACHII_QA_DIR:-$HOME/.local/share/mariachii-qa/}` (`mboot_bank/`, `mframe_bank/`, `shader_corpus/`, `matrix_manifest.json`, `matrix_runs/`).
```bash
# Layer 1: Unit/differential CTest + private SM86 shader-corpus sweep (Linux GPU 1 + Khronos validation)
ctest --test-dir build-host --output-on-failure
VK_LOADER_LAYERS_DISABLE=VK_LAYER_DUAL3080_offload MESA_VK_DEVICE_SELECT="pci:0000:2e:00.0" \
    VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation python3 tools/shader_corpus.py sweep --vk-compile

# Layer 2: Rebuild & run open-source ounce-devkit .nro conformance tests (< 1 s each via CTest)
./tools/build_ounce_roms.sh && ctest --test-dir build-host -R mariachii_nro_ --output-on-failure

# Layer 3: Local golden .mframe/.mseq visual, Stage-1 & torture regression bank (Linux GPU 1, serialized)
flock /tmp/mariachii_heavy.lock env VK_LOADER_LAYERS_DISABLE=VK_LAYER_DUAL3080_offload \
    MESA_VK_DEVICE_SELECT="pci:0000:2e:00.0" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    python3 tools/mframe_bank.py run --tag fast_smoke --jobs 1 --repeat-live 3 --torture-aliasing --from-stage1-if-present
flock /tmp/mariachii_heavy.lock env VK_LOADER_LAYERS_DISABLE=VK_LAYER_DUAL3080_offload \
    MESA_VK_DEVICE_SELECT="pci:0000:2e:00.0" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    python3 tools/mframe_bank.py run --jobs 1 --from-stage1-if-present
python3 tools/shader_corpus.py harvest --from-bank   # run after every mframe_bank.py add/capture/capture-seq

# Layer 4: Unattended PS5 Fat/Slim hardware matrix (warm + cold-cache + optional Layer 3 auto-capture)
python3 tools/console_matrix.py init-manifest
python3 tools/console_matrix.py run [--tag triad] [--cold-cache] [--capture-bank]
python3 tools/console_matrix.py report "${MARIACHII_QA_DIR:-$HOME/.local/share/mariachii-qa}/matrix_runs/<run>/matrix_report.json"

# Layer 6: Offline deterministic boot-to-title regression gate (6A .mboot + 6B boot_transition + 6C PS5_Mesa ACO gfx1030)
python3 -B tools/boot_gate.py init
python3 -B tools/boot_gate.py run [--only 6a|6b|6c] [--update-aco-baseline]
python3 -B tools/boot_gate.py status
python3 -B tools/shader_corpus.py sweep --aco-gfx1030 [--stage cs|all] [--jobs 4]
```

### Picking the Application (`/data/mariachii/launch.txt`)
First line = a folder or `.nup` name under the active `roms/` root (e.g. `my_homebrew_app`) or an absolute `.nro` / `.nup` / `exefs` path. Without the file, the interactive RADV Library UI launches (or selects the first discovered entry in headless test runs). Program ID, main-thread priority, and the save directory (`/data/mariachii/save/<ProgramId>`) are read from `exefs/main.npdm`; the RomFS index cache is keyed per application path (`/data/mariachii/romfs_cache_<hash>.idx`).

### Automated Gameplay Input Script (`/data/mariachii/script.txt`)
Upload a present-indexed input script to `/data/mariachii/script.txt` via FTP (`192.168.50.115:2121`) to drive deterministic boot → menus → race runs without manual controller input. Delete `script.txt` when done so interactive DualSense play is unaffected.

### Continuous 1-FPS Screenshots (`/data/mariachii/capture.flag`)
1. Upload `/data/mariachii/capture.flag` via FTP (`STOR /data/mariachii/capture.flag`).
2. Run `PS5_HOST=192.168.50.115 ./tools/run.sh <name> 135`.
3. Pull and convert all PPMs + generate `contact_sheet.png`:
   ```bash
   python3 tools/pull_shots.py build/runs/<name>.log /path/to/out_dir
   ```
   > **Note:** `tools/pull_shots.py` automatically deletes the pulled `shot_*.ppm` files AND deletes `/data/mariachii/capture.flag` from the PS5 Pro after downloading! Re-upload `capture.flag` before your next capture run.

### Consecutive-Frame Burst Captures (`/data/mariachii/burst.flag`)
Upload `/data/mariachii/burst.flag` with up to 8 `<start_frame> <count>` lines (e.g. `480 12`, `3150 24`) to dump every single consecutive frame in those ranges without 1-FPS subsampling. Pull with `tools/pull_shots.py` and delete `/data/mariachii/burst.flag` when finished.

### Pass-by-Pass GPU Frame Scan (`/data/mariachii/pass_dump.flag`)
Upload `/data/mariachii/pass_dump.flag` to log per-pass render target stats (`gpu_scan: PASS[i:r]`, `nan`/`inf`/`min`/`max`, top/mid/bot RGB samples, shader VAs, bindings, viewports, scissors, blend/stencil state) and compute dispatch outputs. Remove `pass_dump.flag` before normal runs.

### Automatic CPU / HLE Crash Bundles (`/data/mariachii/latest.mcrash` + `tools/mcrash_triage.py`)
In dev builds (`MARIACHII_PUBLIC_BUILD=OFF`; 0 overhead in public builds), any fatal guest crash (`SIGSEGV`/`SIGBUS`/`SIGILL`, unmapped GVA, `BAD PC`, `InvalidInsn`, or fatal `svcBreak`) automatically writes a self-contained ~48 KiB binary `.mcrash` bundle (`MCRSH001`) to `/data/mariachii/latest.mcrash` containing full A64 registers (including reconstructed JIT-pinned `X0..X3, X8, X19, FP, SP`), module map, A64 code windows around `PC`/`BLK_PC`/`LR`/`Callee`, stack/TLS/register probes, backtrace, 64-entry per-thread/per-core recent JIT PC trace, last 256 SVCs + IPC HLE calls, and sticky last 64 failing/stub IPC calls. Pull and triage in `< 1 s` (even after process exit via exact FTP `RETR`, never `NLST`):
```bash
python3 tools/hot_lab.py mcrash --out /tmp/latest.mcrash --triage
# or:
python3 tools/debug_client.py mcrash --out /tmp/latest.mcrash --triage
python3 tools/mcrash_triage.py /tmp/latest.mcrash [--all-svcs] [--json]
```

---

## 5. Graphics Debugging & Bisection Playbook

For multi-subsystem visual regressions, flicker, or OOM bugs where the root cause is not immediately obvious, follow the structured out-of-tree binary-bisect workflow in [docs/bisection-playbook.md](docs/bisection-playbook.md) (baseline proof → detached `/tmp/` worktree → coarse-to-fine subsystem/file/feature split → adjacent PASS/FAIL klog diff → single-hunk confirmation → final-tree parity check against `PS5_PGO=use`).

When investigating **any** visual bug or flickering:
1. **Inspect Live First (`:6546`) & Capture `.mframe` for Local Replay:**
   - Start with `tools/debug_client.py` (`status`, `screenshot --scale 1`, `pass_dump`, `pass_draws <idx>`, `reject`/`unreject`) on the live console before rebuilding or uploading FTP flags.
   - Capture an affected frame via `debug_client.py capture_mframe --out /tmp/bug.mframe`, validate its shaders locally with `./build-host/mariachii-host-tests /tmp/bug.mframe`, and iterate offline in `< 0.5 s` with `./build-host/mariachii-replay /tmp/bug.mframe --pass-dump` (or under RenderDoc).
   - **For 60 Hz flickering / tearing / flashing**, capture **consecutive back-to-back frames** (`burst.flag` or rapid live captures) so you can diff frame `N` vs `N+1` vs `N+2` pixel-by-pixel and inspect the exact flickering element!
2. **Isolate the First Failing Pass:**
   - Use live `debug_client.py pass_dump` / `pass_draws <idx>` (or `mariachii-replay --pass-dump` / `pass_dump.flag`) to find the **first pass** whose output diverges from expected pixels, then inspect its inputs (`rt_pool_`, `vol_pool_`, `depth_pool_`, `tex_cache_`), state flags, UBOs, and shader pair.
3. **Inspect Translated SPIR-V Before Guessing:**
   - Dump the suspect VS/FS/CS SPIR-V to scratch (never commit!) — e.g. `MARIACHII_DUMP_SPIRV=/tmp/spv ./build-host/mariachii-run-nro ... --pass-dump` on host — and run `spirv-dis` to verify exact bindings, push constants, constant-folding behavior, vertex inputs, and math.
4. **Cross-Check Hardware & Register Specifications:**
   - Compare register decoding, barrier/sync rules, format mapping, and shader lowering against `gpu/tegra_regs.h`, `shader/native/`, and hardware-verified `ounce-devkit` conformance tests.
5. **Check Synchronization & Lifetime Invariants for Flickering:**
   - Does `SubmitGpfifo` signal guest syncpoints *before* `Present` reads guest `tic_pool` / dynamic VBs / dynamic SSBOs?
   - Does `kFramesInFlight` (`2`) conflict with the 3-image WSI swapchain or reuse `ubo_ring_` / `vtx_ring_` / `desc_buf_` halves while a frame is still on the GPU?
   - Is a render target, depth buffer, or shadow map cleared, aliased, or missing a `VkImageMemoryBarrier` / `VkMemoryBarrier` between passes or frames?
   - Are `render_enable` / conditional rendering / occlusion queries / scissor / viewport / stencil / depth bias / blend constants changing between frames?
6. **Verify Fix Visually AND Measure 60 FPS:**
   - Confirm the flicker/bug is **100% gone** in consecutive-frame captures + full-run 1-FPS captures, remove all temporary debug logs & PS5 flags, and confirm steady-state `<= 16.67 ms` with `0` crashes/faults/overflows.

---

## 6. Source Code Map

| Directory / File | Responsibility |
|---|---|
| `gpu/tegra_regs.h` | Pure Maxwell3D register indices, RT/depth/blend/stencil/cull/topology → Vulkan mappings |
| `gpu/stage1_front.h`, `gpu/stage1_{front,channel,gpfifo,maxwell3d,fermi2d_dma,compute_dma,pass_emit,vb_ranges}.cpp`, `gpu/stage1_internal.h` | 8-TU GPFIFO parser, channel/cbuf/semaphore manager, MME64 dispatch, Maxwell3D register file, Fermi2D/DMA subchannels, `ClearSurface` / `RenderEnable`, Stage 1 UBO/VB range snapshots, `PassBatch` / `DrawPacket` emission |
| `gpu/mme64.{h,cpp}`, `gpu/mme64_jit.{h,cpp}` | 96-bit NX2 MME64 interpreter + Zen 2 x86-64 JIT compiler |
| `gpu/parallel_recorder.h` (`<= 1,100L`), `gpu/parallel_recorder_*.cpp`, `gpu/parallel_recorder_{internal,rt_internal,resolve_internal,resolve_state,compute_state,frame_internal,frame_record,upload}.h`, `gpu/recorder_*_inl.h` | Modular Stage 2/3 Resolve & Record engine (`VBs`, `TIC`/`TSC`, `SSBOs`, compute dispatch resolution, pipelines, `rt_pool_`/`vol_pool_`/`depth_pool_`, image history/copies, 4 CCX-1 workers with VK 1.3 dynamic state + `VK_EXT_vertex_input_dynamic_state`, WSI present/blit) |
| `gpu/debug_server.{h,cpp}`, `gpu/mframe.{h,cpp}` | Live TCP debug server (`:6546`), transactional `HotConfig`/ELF64 hot-load control plane, and standalone `.mframe` capture/replay format |
| `platform/mcrash.{h,cpp}`, `platform/tester_client{,_bundle,_upload}.cpp`, `tools/mcrash_triage.py` | Dev-only async-signal-safe `.mcrash` (`MCRSH001`) crash auto-bundles, dev/tester report/upload client (excluded from public builds), and `< 1 s` triage CLI |
| `platform/hot_config.h`, `platform/hot_abi.h`, `platform/hot_loader.{h,cpp}`, `hot_modules/` | Zero-public-overhead `HotConfig` (`HOT_PARAM`), versioned C-ABI `HotHostApi` (`MARIACHII_HOT_ACTIVE_HANDLE`), and PS5 `ps5_exec_alloc` / Linux in-process ELF64 `.o` hot-loader with 4-gen rollback & QSBR |
| `gpu/texture_cache.{h,cpp}`, `gpu/tegra_swizzle.{h,cpp}`, `gpu/astc_gpu_shaders.h` | Tegra GOB block-linear deswizzle, GPU compute ASTC→BC3, native RADV sparse 2D-arrays, TSC sampler cache, VRAM LRU |
| `gpu/vk_context.{h,cpp}`, `gpu/ubo_ring.{h,cpp}` | Open PS5 RADV device init, zero-copy UNORM `VK_KHR_swapchain`, `DeviceBumpBuffer` with `clflushopt` flush |
| `shader/nx2_sass_compiler.{h,cpp}`, `shader/native/{maxwell,maxwell_mem,maxwell_alu}.cpp`, `shader/native/*`, `shader/pipeline_cache{,_compute,_gpl}.cpp` | Clean-room SM86/SM53 SASS → SPIR-V 1.5 compiler (graphics/compute/mesh), `RenderArea`/`Rescaling` flags, modular RADV ACO / GPL pipeline cache |
| `cpu/a64_jit.h`, `cpu/a64_jit{,_int,_fp_scalar,_simd_fp,_simd_int,_simd_shift,_simd_ldst,_mem_atomic,_tier2}.cpp`, `cpu/a64_jit_internal.h`, `cpu/x64_emitter.{h,cpp}`, `cpu/jit_memory.{h,cpp}` | 9-TU shared `1024 MiB` lazy-committed RX/RW A64→x64 JIT with 6-reg pinning, BorrowScope helper emission, Tier-2 planner, and inline `CNTVCT_EL0` |
| `kernel/microkernel{,_sync,_debug,_mem,_svc}.cpp`, `kernel/clock_domains.h`, `kernel/ipc_hle.{h,cpp}` (`<= 1,100L` / `<= 2,500L`), `kernel/ipc_hle_{internal,service_state,gpu_state,gpu_internal}.h`, `kernel/ipc_{hid,gpu_va,save_fs,audio,nvdrv,vi,video,fs,am,sys,account_net,gpu_submit}.{h,cpp}`, `kernel/ipc_nvdrv_nx2.cpp`, `kernel/ipc_{hle_gpu,hle_gpu_render,hle_state,pad}.cpp`, `kernel/mboot.{h,cpp}` | 5-TU 6-core Switch 2 microkernel, explicit clock-domain contract, lockless SVCs, thin CMIF/TIPC router + `FallbackPolicy` registry, modular `nx2:*`/Horizon service units, and dev-only `.mboot` boot-choreography trace recorder |
| `memory/guest_memory.h`, `memory/guest_memory{,_fault,_residency,_swap,_burst,_packer}.cpp`, `memory/guest_memory_internal.h` | 6-TU `256 GiB` fastmem + `16 GiB` backing store, SIGSEGV fault recovery, residency hysteresis, swap/flex slabs, burst handling, and zstd1 background packer |
| `loader/nup_archive{,_stream}.cpp`, `loader/*` | NUP/PFS0 archive indexing/verification, LZ4 block & seekable Zstd streaming/spill cache, NSO/NRO/NPDM loaders, and Virtual RomFS |
| `src/live_bringup.cpp`, `src/main.cpp` | Retail title bring-up loop, script injection, console startup |
| `host/` (`CMakeLists.txt`, `tests_{main,core_swizzle,loader_shader,media_gpu,perf_framegen}.cpp`, `a64_jit_tests*.cpp`, `a64_jit_fuzz*.cpp`, `mariachii_replay.cpp` + `replay_*.cpp`, `mariachii_boot_trace.cpp`, `mariachii_aco_check.cpp`) | Modular native Linux CTest unit/SPIR-V suite, A64→x64 differential fuzzer, `.mframe`/`.mseq` Vulkan replayer, Layer 6A `.mboot` offline replayer, & Layer 6C `PS5_Mesa` ACO `gfx1030` checker |
| `tools/build.sh`, `tools/run.sh`, `tools/pull_shots.py`, `tools/debug_client.py`, `tools/hot_lab{,_ab}.py`, `tools/boot_gate.py`, `tools/check_modularity.py`, `tools/upstream_radar.py`, `tools/tester_hub/db{,_core,_reports,_ai_queue,_maintenance}.py` | Build, deploy/run, screenshot retrieval, live `:6546` TCP debug CLI, automated live hot-swap A/B lab, Layer 6 offline boot gate, permanent modularity guardrail, hardware spec diff filter, and modular Tester Hub DB/tests |
