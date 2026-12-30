# Memory Architecture

PS5 Fat, Slim and Pro share Direct Memory between CPU and GPU work. Use the kernel's available bytes and largest free extent to size allocations. In our development profiles, Fat/Slim simulation (`sim_dm_ballast_mib=2048`, reserving `2,048 MiB` Direct Memory ballast alongside `145%` GPU scaling) leaves 11,072 MiB from a configured 13,120 MiB Pro pool before graphics ballast. The same policies run at both capacities. The allocator works with 16 KiB kernel pages and groups the work to keep expensive unmaps off active paths.

## Virtual Address Map

| Virtual Range | Size | Purpose |
|---|---:|---|
| `0x2_0000_0000` | 4 GiB | RADV 32-bit window (shaders, descriptor buffers, push constants) |
| `0x40_0000_0000` | 256 GiB | `RADV_PS5_REGION_BASE` (Vulkan device allocations — never overlap!) |
| `0x81_0000_0000` | 4 MiB | Fixed packer/zero-stock staging window (cleanly above RADV's `0x40_0000_0000` VA range) |
| `0x82_0000_0000` | 24 GiB | Guest backing window (`kGuestDramSize`), populated on demand |
| `0x88_0000_0000` | 16 GiB | Optional CPU view of physical Direct Memory (`kDmViewBytes`), shared with the backing and fastmem mappings |
| `0xa0_0000_0000` | 256 GiB | **Fastmem guest VA window** (`[r13 + guest_va]`) |

The windows reserve virtual addresses. To measure physical use, count each allocation once, including the committed portion of the JIT cache. Aliases and uncommitted ranges require separate accounting.

## 16 KiB Alignment by Construction

Retrofitting fastmem onto 4 KiB-aligned guest stacks, NSOs, and `svcMapPhysicalMemory` allocations forces expensive page relocations and `OwnPhysical` remaps. In **PS5_Mariachii**:
1. **NSO executables** are loaded at 16 KiB-aligned guest VAs (`0x8000_0000 + align_down(aslr, 16 KiB)`).
2. **Guest kernel allocations (`svcMapMemory`, `svcMapPhysicalMemory`, thread stacks)** allocate backing physical pages whose `(physical_offset & 0x3fff) == (guest_va & 0x3fff)` whenever possible, so the fastmem view maps directly without copying or moving pages.
3. **Fallback plain page table** (one 64-bit host-minus-guest displacement per 4 KiB page, `0` = slow path) handles only unaligned aliases and GPU-tracked pages.

## 64 KiB Unit Lifecycle (Per-Unit Locks)

The full guest backing window holds 393,216 **64 KiB units**. Each unit has one of the following states.
- **Unbacked:** Virtual range reserved (`sceKernelReserveVirtualRange`). First touch grabs a pre-zeroed 64 KiB unit from the **Zero-Unit Stock Helper** (512 units pre-mapped in staging) and maps it at the target address in **1 syscall (~2 µs)**.
- **Warm (Active):** The unit owns physical memory. A first access can map just fastmem when a stable physical view is available. An independent backing access completes the missing mapping under the unit lock. Hardware-aliased units are protected with refcounted `PinAndAliasUnit` pinning (`memory/guest_memory.h`) so the packer and compactor cannot park, pack, or relocate a unit while aliased.
- **Parked (Cold, RAM retained):** Replaced by a fixed `sceKernelReserveVirtualRange` over 64-unit batches (~23 µs for 64 units). Direct memory is retained; re-touching maps it back in **~2 µs** (no decompression, no `mprotect`).
- **Packed:** Zero pages need no payload. Ordinary compression uses Zstd. An eligible read-only range can be reloaded from its original file after verifying the bytes. The unit owns its slot until a successful restore or full replacement.
- **Swapped:** The existing storage path can spill raw or compressed content under pressure. Storage slots are session-specific. The owner tracks the encoding across moves and restores.

### Reclaiming idle pages during gameplay

`ColdReserve` in `memory/scene_residency.h` targets 5,120 MiB of free Direct Memory on either model. It starts below 4,864 MiB and stops above 5,376 MiB. The target is conditional on enough unused content. Keep normal pressure response, transition handling and storage limits independent of this target.

When further background writes are capped, the packer can reclaim **already parked** units after 50 seconds. It leaves active mappings and protected units alone. It waits for a quiet interval, backs off on repeated demand restores and never issues extra swap writes to reach the target. `IdlePage` stores a lossless representation of at most 32 KiB per 64 KiB unit. Pages that fail the size test stay parked. Physical slab space counts against the memory budget until it is actually released.

Before growing compressed Direct Memory storage, the worker checks free space again, including pending GPU allocations. It budgets whole 2 MiB slabs above the 1,536 MiB storage cutoff. If flexible memory is scarce, it skips isolated parked pages in otherwise active blocks.

The packer can return a sparsely occupied 2 MiB slab by moving compressed payloads into existing gaps across several slabs. It verifies capacity first, skips pinned units and publishes each move under the unit lock. Fault handlers mark old slots for retirement. Only the packer frees their storage.

When many pages return at once, compressed copies left in partly empty slabs can compete with their replacements. Above the low-memory threshold the worker pauses speculative writes and consolidates slabs that are at least half empty. It tries to move up to 64 payloads per pass, skips busy pages and backs off when no slab can be freed. Emergency requests and scene transitions retain their normal priority.

For comparisons, record the lowest free memory and largest free extent during load, then sample the same counters at the same points during play. The development build also reports parked, protected and eligible units. Track restores, read-ahead hits and waste, actual disk I/O and frame times alongside memory. A falling count of resident pages can precede a burst of costly restores.

Run `python3 tools/dm_metrics.py <run.log> --idle-reserve --all` on development logs to see each ten-second sample. Free memory already accounts for any Fat/Slim simulation reservation. `outside_candidates` is the portion of the shortfall that would remain even if all currently eligible pages cost zero bytes. A value of zero alone cannot establish that the target is achievable. Compressed storage still occupies space and the game may need pages again.

For a continuous movement or loading interval, use `python3 tools/dm_metrics.py <timeline.bin> --timeline --frames FIRST LAST`. The report counts every sample below 5 GiB and records the lowest free reading, the longest shortfall and how often the largest extent fell below 2 or 4 MiB. The range is inclusive. A missing frame or invalid reading makes the comparison incomplete and stops the report. Use the same route on each build and record the simulator settings separately.

### GPU allocation during transitions

Reserve mandatory depth capacity before optional growth. Sparse uploads can use smaller physical extents when a large contiguous allocation fails. Keep unpublished extents charged until the failed mapping is repaired or safely unbound. Reuse still depends on GPU completion. The host residency, sparse backing and scene transition tests exercise these paths with constrained budgets and injected failures.

### Eliminating Shared Trim Mutex Contention
Serializing `commit_copy` and unpacking on a global trim mutex incurs a ~70 µs floor per unit across 4 threads. In **PS5_Mariachii**:
- Each 64 KiB unit has a **64-bit atomic state word** (state + lock bit + pin tick / generation).
- Unpacking, warming, and SSD read-back operate **completely lock-free relative to other units**, allowing 4+ threads (guest cores + GPU pre-warmers) to fault and restore units in parallel with zero cross-unit contention.
- **GPU read-ahead:** Before any texture/buffer upload > 256 KiB (only *after* deciding the upload is actually needed, never before!), dispatch parallel pre-warming across helper threads.

## Lock-Free CPU-Write Tracking (Solving `OnCPUWrite`)

In single-mutex buffer-cache architectures, guest threads spend **1.28–2.4 ms/frame** on the critical path waiting on `buffer_cache.mutex` inside `OnCPUWrite` (~6.7 µs per write) while the GPU thread holds that mutex through draws.

In **PS5_Mariachii**:
1. **Pages tracked by the GPU stay permanently out of the fastmem window** (`Ps5WindowExclude` rule — zero `mprotect` syscalls when tracking starts/stops).
2. **Writes to GPU-tracked pages take a lock-free atomic fast path:**
   - Guest thread writes the bytes into guest RAM, then executes an **atomic OR** into a flat per-4 KiB-page dirty bitmap (`gpu_dirty_pages[page >> 6].fetch_or(1ULL << (page & 63))`) + bumps a per-region generation counter.
   - **Zero mutex acquisition on the guest thread.**
   - Only if the page is marked `GPU_MODIFIED_PENDING_READBACK` (rare: CPU reading/writing a page the GPU itself just wrote and hasn't flushed) does the guest thread synchronize.
3. The GPU engine consumes dirty bits at draw/batch boundaries without blocking guest CPU execution.
