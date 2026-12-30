#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Read Direct Memory snapshots from a klog or an MRFRAME1 timeline. Supply --elf with a klog to resolve owners."""

import argparse
from bisect import bisect_right
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import sys

MIB = 1 << 20
ALLOC = "__wrap_sceKernelAllocateDirectMemory"
FREE = "__wrap_sceKernelReleaseDirectMemory"


def category(name):
    for text, key in (
        ("GuestMemory::FlexPackAlloc", "packed_dm"),
        ("GuestMemory::AllocPhys64KBatch", "guest"),
        ("::PwAlloc(", "heap_pw"),
        ("PipelineCache::", "pipeline_cushions"),
        ("videoout_", "wsi"),
        ("radv_ps5_", "radv"),
        ("ps5p_allocate_direct", "sdk_direct"),
    ):
        if text in name:
            return key
    return name


class Symbols:
    """Check each x86-64 call destination as well as the linker anchor offsets."""

    def __init__(self, path):
        output = subprocess.check_output(["nm", "-nSC", "--defined-only", path], text=True)
        self.starts, self.symbols = [], {}
        wrappers = {}
        for line in output.splitlines():
            parts = line.split(maxsplit=3)
            if len(parts) != 4 or parts[2] not in ("t", "T"):
                continue
            addr, size = int(parts[0], 16), int(parts[1], 16)
            if parts[3] in (ALLOC, FREE):
                wrappers[parts[3]] = addr
            if size:
                self.starts.append(addr)
                self.symbols[addr] = (addr + size, parts[3])
        if ALLOC not in wrappers or FREE not in wrappers:
            raise ValueError("ELF lacks Direct Memory wrappers")
        self.anchor = wrappers[ALLOC]
        self.release_delta = wrappers[FREE] - self.anchor
        with open(path, "rb") as stream:
            header = stream.read(64)
            if header[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", header, 18)[0] != 62:
                raise ValueError("expected a little-endian x86-64 ELF")
            phoff = struct.unpack_from("<Q", header, 32)[0]
            size, count = struct.unpack_from("<HH", header, 54)
            for i in range(count):
                stream.seek(phoff + i * size)
                kind, flags, offset, va, _, length = struct.unpack("<IIQQQQ", stream.read(40))
                if kind == 1 and flags & 1 and va <= self.anchor < va + length:
                    stream.seek(offset)
                    self.code = stream.read(length)
                    self.base = va
                    break
            else:
                raise ValueError("allocation wrapper is outside executable text")

    def resolve(self, delta):
        if delta == 0:
            return "site_table_overflow"
        pc = self.anchor + delta
        end = pc - self.base
        if not 5 <= end <= len(self.code):
            raise ValueError(f"ELF mismatch at relative allocation site {delta}")
        index = bisect_right(self.starts, pc - 1) - 1
        if index < 0 or self.symbols[self.starts[index]][0] < pc:
            raise ValueError(f"missing symbol at relative allocation site {delta}")
        direct = self.code[end - 5] == 0xE8 and pc + struct.unpack_from("<i", self.code, end - 4)[0] == self.anchor
        if not direct:
            # PGO can hoist the wrapper address into a register before a loop
            # of 64 KiB piece allocations. Require a matching RIP-relative LEA
            # to that register in this same function near the indirect call.
            op = self.code[end - 1]
            if self.code[end - 2] != 0xFF or not 0xD0 <= op <= 0xD7:
                raise ValueError(f"ELF mismatch at relative allocation site {delta}")
            prefix = 0x4C if self.code[end - 3] == 0x41 else 0x48
            lea = bytes((prefix, 0x8D, 5 + (op - 0xD0) * 8))
            first = max(end - 256, self.starts[index] - self.base)
            pos = self.code.rfind(lea, first, end - 6)
            if pos < 0 or self.base + pos + 7 + struct.unpack_from("<i", self.code, pos + 3)[0] != self.anchor:
                raise ValueError(f"ELF mismatch at relative allocation site {delta}")
        return category(self.symbols[self.starts[index]][1])


def parse_logical(line):
    used, total = map(int, re.search(r"dm_used=(\d+)/(\d+)", line).groups())
    values = {k: int(v) for k, v in re.findall(r"\b([a-z_]+)=(\d+)", line)}
    reserved = {}
    reusable = 0
    for key, extra in re.findall(r"(guest|tex_slab|rt)=\d+\(\+(\d+) free\)", line):
        reserved[key] = values[key] + int(extra)
        reusable += int(extra)
    for key in ("tex_ded", "rings", "sparse", "heap_pw", "packed_dm"):
        if key in values:
            reserved[key] = values[key]
    if not {"guest", "tex_slab", "rt"} <= reserved.keys():
        raise ValueError("incomplete logical allocation summary")
    largest = values["largest"] if "largest" in values else values["largest_free"]
    out = dict(used=used, total=total, free=values["free"], largest=largest,
               logical_occupied=sum(reserved.values()) - reusable,
               logical=reserved, reusable_subset=reusable, log_untracked=values["untracked"],
               rounding=used - sum(reserved.values()) - values["untracked"])
    for opt in ("target", "budget", "over"):
        if opt in values:
            out[opt] = values[opt]
    return out


def parse_physical(line, symbols):
    header, marker, sites = line.partition(" sites")
    if not marker:
        raise ValueError("truncated physical allocation summary")
    v = {k: int(n) for k, n in re.findall(r"\b([a-z_]+)=(-?\d+)", header)}
    if symbols and v["release"] != symbols.release_delta:
        raise ValueError("ELF mismatch at release wrapper")
    scale = v["unit"] / MIB
    owners = Counter()
    seen = set()
    for token in sites.split():
        delta, pages = map(int, token.split("="))
        if delta in seen or pages < 0:
            raise ValueError("invalid or duplicate allocation site")
        seen.add(delta)
        key = symbols.resolve(delta) if symbols else f"site_{delta}"
        owners[key] += pages * scale
    used = (v["total"] - v["free"]) * scale
    result = dict(frame=v["frame"], physical_total=v["total"] * scale,
                  committed=used, ledger_peak=v["peak"] * scale,
                  physical_free=v["free"] * scale, physical_largest=v["largest"] * scale,
                  free_outside_largest=(v["free"] - v["largest"]) * scale,
                  free_ranges=v["ranges"], owners=dict(owners), owner_errors=v["errors"],
                  ledger_skew=v["live"] * scale - sum(owners.values()),
                  kernel_minus_owners=used - sum(owners.values()))
    for key in ("heap_va", "heap_live", "heap_mapped", "heap_peak", "jit_reserved", "jit_dm", "jit_flex",
                "sparse_reserved", "tex_retired", "stack_live", "stack_cached", "initial_delta"):
        if key in v:
            result[key] = v[key] * scale
    if "heap_mapped" in result and "sdk_direct" in owners:
        result["sdk_remainder"] = owners["sdk_direct"] - sum(result.get(key, 0)
            for key in ("heap_mapped", "jit_dm", "stack_live", "stack_cached"))
    if "heap_mapped" in result and "heap_live" in result:
        result["heap_unused"] = result["heap_mapped"] - result["heap_live"]
    return result


def explain_gap(logical, physical):
    """Reconcile the logged untracked value. Keep projection drift and rounding explicit."""
    owners = physical["owners"]
    pools = logical["logical"]
    gap = {k: v for k, v in owners.items() if k not in ("guest", "heap_pw", "packed_dm", "radv")}
    for key in ("guest", "heap_pw", "packed_dm"):
        gap[key + "_delta"] = owners.get(key, 0) - pools.get(key, 0)
    gap["radv_minus_gpu_pools"] = owners.get("radv", 0) - sum(
        pools.get(k, 0) for k in ("tex_slab", "tex_ded", "rt", "rings", "sparse"))
    gap["kernel_minus_owners"] = physical["kernel_minus_owners"]
    gap["estimate_minus_kernel"] = logical["used"] - physical["committed"]
    gap["rounding"] = -logical["rounding"]
    return gap


def host_reserve(row, include_radv):
    """MiB to precommit in a shared-DM host run. Never charge guest or emulated Vulkan pools twice."""
    if "untracked_breakdown" not in row:
        raise ValueError("reserve needs a paired physical sample with matching --elf")
    residual = row["kernel_minus_owners"]
    if row["owner_errors"] or row["ledger_skew"] or residual < 0 or row.get("initial_delta", residual) != residual:
        raise ValueError("inconsistent physical snapshot, select another sample with --frames")
    external = sum(row["owners"].get(k, 0) for k in ("sdk_direct", "wsi", "pipeline_cushions", "heap_pw"))
    if include_radv:
        # This can include untagged resources, rounding and sampling skew.
        extra = row["untracked_breakdown"]["radv_minus_gpu_pools"]
        if extra < 0:
            raise ValueError("negative RADV residual, select another sample with --frames")
        external += extra
    reserve = math.ceil(external + residual)
    if not 0 < reserve < row["physical_total"] <= 16384:
        raise ValueError("invalid external commitments or pool size")
    return reserve


def records(lines, symbols=None):
    pending = None
    for number, line in enumerate(lines, 1):
        if "mem_acct[" in line:
            if pending is not None:
                yield pending
            pending = dict(line=number, **parse_logical(line))
        elif "dm_sites:" in line:
            physical = parse_physical(line, symbols)
            if pending is None:
                pending = dict(line=number)
            elif symbols:
                physical["untracked_breakdown"] = explain_gap(pending, physical)
            pending.update(physical)
            yield pending
            pending = None
    if pending is not None:
        yield pending


def idle_records(lines):
    """The reserve and file subsets overlap the inventory. Only unclaimed pages can help again."""
    fields = ("mapped", "parked", "protected", "young", "poor_fit", "candidates", "file_hints", "reserve_live")
    for number, line in enumerate(lines, 1):
        _, marker, data = line.partition("memory: idle 64k ")
        if not marker:
            continue
        raw = {k: int(v) for k, v in re.findall(r"\b([a-z_]+)=(\d+)", data)}
        if raw["parked"] != sum(raw[k] for k in ("protected", "young", "poor_fit", "candidates")):
            raise ValueError(f"inconsistent parked inventory at line {number}")
        if raw["largest_kib"] > raw["free_kib"]:
            raise ValueError(f"inconsistent free memory at line {number}")
        row = {k: raw[k] / 16 for k in fields}
        free = raw["free_kib"] / 1024
        gap = max(raw["target_mib"] - free, 0)
        yield dict(line=number, elapsed_s=raw["elapsed_s"], simulation_reservation=raw["sim_mib"],
                   free=free, largest=raw["largest_kib"] / 1024, target=raw["target_mib"],
                   gap=gap, outside_candidates=max(gap - row["candidates"], 0),
                   all_packed_dm=raw["all_packed_dm_kib"] / 1024, **row)


def timeline_headroom(rows, frames=None):
    """Require continuous, paired free and largest readings. A peak alone never passes."""
    if not rows:
        raise ValueError("empty timeline")
    first, last = frames or (rows[0]["Seq"], rows[-1]["Seq"])
    if first < 1 or last < first:
        raise ValueError("invalid inclusive frame range")
    sample = [r for r in rows if first <= r["Seq"] <= last]
    if len(sample) != last - first + 1:
        raise ValueError("incomplete timeline in requested range")
    target = 5120
    run = longest = below = 0
    start = None
    free, largest = [], []
    for seq, r in enumerate(sample, first):
        f, extent = r.get("DmFreeBytes"), r.get("DmLargestBytes")
        if r["Seq"] != seq or f is None or extent is None or not 0 <= extent <= f:
            raise ValueError(f"missing or inconsistent Direct Memory sample at frame {seq}")
        free.append(f / MIB)
        largest.append(extent / MIB)
        if f < target * MIB:
            below += 1
            run += 1
            if run > longest:
                longest, start = run, seq - run + 1
        else:
            run = 0
    return dict(first=first, last=last, samples=len(sample), target_mib=target,
                met_every_sample=not below, below_target=below,
                longest_below_target=longest, longest_below_start=start,
                min_free_mib=min(free), min_free_frame=first + free.index(min(free)),
                median_free_mib=median(free), max_free_mib=max(free),
                min_largest_mib=min(largest), median_largest_mib=median(largest),
                under_4mib_extent=sum(v < 4 for v in largest),
                under_2mib_extent=sum(v < 2 for v in largest))


def _sev_rank(severity: str) -> int:
    return {"critical": 4, "high": 3, "medium": 2, "low": 1}.get(severity, 0)


def _extract_dm_view(metrics_or_summary) -> dict:
    """Normalize a row, list of rows, timeline/idle summary, or live status dict into numeric MiB metrics."""
    if metrics_or_summary is None:
        return {}
    if isinstance(metrics_or_summary, list):
        if not metrics_or_summary:
            return {}
        # Prefer the tightest free-memory sample while keeping peak pressure counters.
        peak = min(
            metrics_or_summary,
            key=lambda r: (
                r.get("physical_free", r.get("free", r.get("dm_free_mib", float("inf")))),
                -r.get("committed", r.get("used", 0)),
            ),
        )
        view = _extract_dm_view(peak)
        for src, dst in (
            ("over_budget_mib", "over_budget_mib"),
            ("over_target_mib", "over_target_mib"),
            ("over", "over_mib"),
            ("tex_retired", "tex_retired_mib"),
            ("tex_retired_mib", "tex_retired_mib"),
            ("heap_unused", "heap_unused_mib"),
            ("heap_unused_mib", "heap_unused_mib"),
            ("log_untracked", "untracked_mib"),
            ("untracked_mib", "untracked_mib"),
            ("reusable_subset", "reusable_subset_mib"),
            ("vram_mib", "vram_mib"),
        ):
            vals = [float(r[src]) for r in metrics_or_summary if isinstance(r, dict) and r.get(src) is not None]
            if vals:
                view[dst] = max(view.get(dst, float("-inf")), max(vals))
        return view

    if not isinstance(metrics_or_summary, dict):
        raise TypeError("diagnose_dm expects a dict or list of sample dicts")

    if "samples" in metrics_or_summary and isinstance(metrics_or_summary["samples"], list):
        view = _extract_dm_view(metrics_or_summary["samples"])
        stats = metrics_or_summary.get("snapshot_statistics", {})
        if isinstance(stats, dict):
            if "physical_free" in stats and "free_mib" not in view:
                view["free_mib"] = stats["physical_free"].get("minimum")
            if "physical_largest" in stats and "largest_free_mib" not in view:
                view["largest_free_mib"] = stats["physical_largest"].get("minimum")
        return view

    d = metrics_or_summary
    view = {}
    free_mib = None
    for k in ("physical_free", "free", "dm_free_mib", "free_mib", "min_free_mib"):
        if d.get(k) is not None:
            free_mib = float(d[k])
            break
    if free_mib is not None:
        view["free_mib"] = free_mib

    largest_mib = None
    for k in ("physical_largest", "largest", "largest_free_mib", "min_largest_mib"):
        if d.get(k) is not None:
            largest_mib = float(d[k])
            break
    if largest_mib is not None:
        view["largest_free_mib"] = largest_mib

    total_mib = None
    for k in ("physical_total", "total", "total_mib"):
        if d.get(k) is not None:
            total_mib = float(d[k])
            break
    if total_mib is not None:
        view["total_mib"] = total_mib

    if d.get("committed") is not None:
        view["used_mib"] = float(d["committed"])
    elif d.get("used") is not None:
        view["used_mib"] = float(d["used"])

    for src, dst in (
        ("over_budget_mib", "over_budget_mib"),
        ("over_target_mib", "over_target_mib"),
        ("over", "over_mib"),
        ("tex_retired", "tex_retired_mib"),
        ("tex_retired_mib", "tex_retired_mib"),
        ("heap_unused", "heap_unused_mib"),
        ("heap_unused_mib", "heap_unused_mib"),
        ("heap_mapped", "heap_mapped_mib"),
        ("log_untracked", "untracked_mib"),
        ("untracked_mib", "untracked_mib"),
        ("kernel_minus_owners", "kernel_minus_owners_mib"),
        ("free_outside_largest", "free_outside_largest_mib"),
        ("free_ranges", "free_ranges"),
        ("reusable_subset", "reusable_subset_mib"),
        ("vram_mib", "vram_mib"),
        ("below_target", "below_target"),
        ("under_4mib_extent", "under_4mib_extent"),
        ("under_2mib_extent", "under_2mib_extent"),
        ("outside_candidates", "outside_candidates_mib"),
        ("gap", "idle_gap_mib"),
        ("simulation_reservation", "sim_dm_mib"),
        ("sim_dm_ballast_actual_mib", "sim_dm_mib"),
    ):
        if d.get(src) is not None:
            view[dst] = float(d[src])

    if "logical" in d and isinstance(d["logical"], dict):
        gpu_logical = sum(float(d["logical"].get(k, 0)) for k in ("tex_slab", "tex_ded", "rt", "rings", "sparse"))
        view["logical_gpu_mib"] = gpu_logical
        tex_rt_logical = sum(float(d["logical"].get(k, 0)) for k in ("tex_slab", "tex_ded", "rt"))
        view["logical_tex_rt_mib"] = tex_rt_logical
    if "untracked_breakdown" in d and isinstance(d["untracked_breakdown"], dict):
        view["untracked_breakdown"] = dict(d["untracked_breakdown"])
    return view


def diagnose_dm(metrics_or_summary) -> dict:
    """Analyze Direct Memory metrics/summary and return ranked pressure/fragmentation/bloat findings."""
    m = _extract_dm_view(metrics_or_summary)
    findings = []

    free_mib = m.get("free_mib")
    largest_mib = m.get("largest_free_mib")
    total_mib = m.get("total_mib")
    over_budget = m.get("over_budget_mib", 0.0)
    over_target = m.get("over_target_mib", 0.0)
    over_mib = max(over_budget, over_target, m.get("over_mib", 0.0))

    # PS5 Fat/Slim effective usable DM is ~10.8 GiB (~11,072 MiB) or 13.19 GiB minus 2048 MiB ballast.
    fat_slim_tight = (total_mib is not None and total_mib <= 11300.0) or (m.get("sim_dm_mib", 0.0) >= 1536.0)

    # 1. DM pressure / Fat-Slim headroom
    if over_mib > 0.0 or (free_mib is not None and free_mib < 256.0):
        sev = "critical"
        score = 95.0 + min(25.0, over_mib / 32.0 + (max(0.0, 256.0 - (free_mib or 0.0)) / 16.0))
        ev_parts = []
        if free_mib is not None:
            ev_parts.append(f"dm_free={free_mib:.1f} MiB")
        if over_budget > 0.0:
            ev_parts.append(f"over_budget={over_budget:.1f} MiB")
        if over_target > 0.0:
            ev_parts.append(f"over_target={over_target:.1f} MiB")
        if m.get("over_mib", 0.0) > 0.0:
            ev_parts.append(f"over={m['over_mib']:.1f} MiB")
        findings.append({
            "id": "dm_pressure_critical",
            "category": "dm_vram",
            "severity": sev,
            "score": round(score, 2),
            "title": "Critical Direct Memory pressure / budget overrun",
            "evidence": ", ".join(ev_parts),
            "knobs": [
                "dm_pressure_high_mib=1792",
                "dm_pressure_low_mib=1536",
                "tex_vram_hard_mib=2750",
                "tex_vram_cap_mib=2950",
            ],
            "recommendation": "Tighten texture/JIT residency caps and trigger earlier DM reclaim to prevent Fat/Slim OOM.",
        })
    elif free_mib is not None and (free_mib < (1536.0 if fat_slim_tight else 1024.0)):
        sev = "high"
        thresh = 1536.0 if fat_slim_tight else 1024.0
        score = 72.0 + min(20.0, (thresh - free_mib) / 64.0)
        findings.append({
            "id": "dm_pressure_high",
            "category": "dm_vram",
            "severity": sev,
            "score": round(score, 2),
            "title": "Low Direct Memory headroom (Fat/Slim 10.8 GiB risk)",
            "evidence": f"dm_free={free_mib:.1f} MiB < {thresh:.0f} MiB" + (
                f" (total={total_mib:.0f} MiB)" if total_mib is not None else ""
            ),
            "knobs": [
                "dm_pressure_low_mib=1536",
                "dm_park_under_mib=2048",
                "tex_reap_pace=48",
            ],
            "recommendation": "Raise tex_reap_pace or lower tex_vram_soft/hard caps to preserve >=1.5 GiB Fat/Slim headroom.",
        })
    elif free_mib is not None and free_mib < 2048.0:
        findings.append({
            "id": "dm_pressure_headroom",
            "category": "dm_vram",
            "severity": "medium",
            "score": round(45.0 + (2048.0 - free_mib) / 128.0, 2),
            "title": "Direct Memory below 2048 MiB Fat/Slim comfort margin",
            "evidence": f"dm_free={free_mib:.1f} MiB < 2048 MiB",
            "knobs": ["dm_park_under_mib=2048", "jit_reclaim_high_mib=320"],
            "recommendation": "Monitor DM trend across area transitions; keep dm_park_under_mib >= 2048.",
        })

    if m.get("below_target", 0.0) > 0.0:
        findings.append({
            "id": "dm_timeline_below_target",
            "category": "dm_vram",
            "severity": "high" if (free_mib or 0.0) < 4096.0 else "medium",
            "score": round(58.0 + min(20.0, m["below_target"]), 2),
            "title": "Timeline DM dipped below 5120 MiB target headroom",
            "evidence": f"below_target_samples={int(m['below_target'])}, min_free={free_mib:.1f} MiB",
            "knobs": ["dm_pressure_low_mib=1536", "tex_reap_pace=48"],
            "recommendation": "Inspect peak scene allocations during the below-target frame run.",
        })

    # 2. Fragmentation (largest_free_mib vs free_mib)
    if free_mib is not None and largest_mib is not None and free_mib > 0.0:
        frag_ratio = largest_mib / free_mib
        m["frag_ratio"] = round(frag_ratio, 4)
        outside = m.get("free_outside_largest_mib", max(0.0, free_mib - largest_mib))
        if (free_mib >= 8.0 and frag_ratio < 0.25) or (free_mib >= 128.0 and largest_mib < 16.0) or m.get("under_2mib_extent", 0.0) > 0:
            sev = "high" if largest_mib < 8.0 or frag_ratio < 0.15 else "medium"
            score = 62.0 + (1.0 - min(frag_ratio, 1.0)) * 20.0 + (8.0 if largest_mib < 8.0 else 0.0)
            findings.append({
                "id": "dm_fragmentation",
                "category": "dm_vram",
                "severity": sev,
                "score": round(score, 2),
                "title": "Direct Memory address-space fragmentation",
                "evidence": (
                    f"largest_free={largest_mib:.1f} MiB vs free={free_mib:.1f} MiB "
                    f"(ratio={frag_ratio:.2f}, outside_largest={outside:.1f} MiB"
                    + (f", ranges={int(m['free_ranges'])}" if "free_ranges" in m else "")
                    + ")"
                ),
                "knobs": [
                    "jit_compact_marks=1",
                    "jit_reclaim_high_mib=256",
                    "jit_reclaim_low_mib=160",
                    "rt_retire_grace_frames=300",
                ],
                "recommendation": "Enable JIT mark compaction and trim long-lived retired slots to coalesce contiguous DM extents.",
            })

    # 3. Untracked DM deltas
    untracked = m.get("untracked_mib", 0.0)
    k_minus_o = m.get("kernel_minus_owners_mib", 0.0)
    ub = m.get("untracked_breakdown") or {}
    radv_delta = float(ub.get("radv_minus_gpu_pools", 0.0)) if ub else 0.0
    if untracked >= 512.0 or abs(k_minus_o) >= 256.0 or radv_delta >= 256.0:
        sev = "high" if (untracked >= 1024.0 or abs(k_minus_o) >= 512.0 or radv_delta >= 512.0) else "medium"
        ev_parts = []
        if untracked > 0.0:
            ev_parts.append(f"untracked={untracked:.1f} MiB")
        if k_minus_o != 0.0:
            ev_parts.append(f"kernel_minus_owners={k_minus_o:.1f} MiB")
        if radv_delta != 0.0:
            ev_parts.append(f"radv_minus_gpu_pools={radv_delta:.1f} MiB")
        for bk in ("sdk_direct", "guest_delta", "heap_pw_delta", "packed_dm_delta"):
            if bk in ub and abs(float(ub[bk])) >= 64.0:
                ev_parts.append(f"{bk}={float(ub[bk]):.1f} MiB")
        findings.append({
            "id": "dm_untracked_delta",
            "category": "dm_vram",
            "severity": sev,
            "score": round(52.0 + min(30.0, max(untracked, abs(k_minus_o), radv_delta) / 64.0), 2),
            "title": "Large untracked Direct Memory / RADV pool delta",
            "evidence": ", ".join(ev_parts),
            "knobs": ["tex_vram_soft_mib=2500", "tex_vram_hard_mib=2750"],
            "recommendation": "Run dm_metrics.py with --elf to attribute untracked RADV/SDK/guest DM sites.",
        })

    # 4. tex_cache / rt_pool retired backlog & VRAM bloat
    tex_retired = m.get("tex_retired_mib", 0.0)
    reusable = m.get("reusable_subset_mib", 0.0)
    vram_mib = m.get("vram_mib", m.get("logical_tex_rt_mib", 0.0))
    if tex_retired >= 128.0 or reusable >= 256.0 or vram_mib >= 2950.0:
        sev = "high" if (tex_retired >= 256.0 or vram_mib >= 3200.0) else "medium"
        ev_parts = []
        if tex_retired > 0.0:
            ev_parts.append(f"tex_retired={tex_retired:.1f} MiB")
        if reusable > 0.0:
            ev_parts.append(f"reusable_pool_free={reusable:.1f} MiB")
        if vram_mib > 0.0:
            ev_parts.append(f"vram_used={vram_mib:.1f} MiB")
        findings.append({
            "id": "dm_tex_rt_backlog",
            "category": "dm_vram",
            "severity": sev,
            "score": round(54.0 + min(28.0, tex_retired / 16.0 + max(0.0, vram_mib - 2750.0) / 32.0), 2),
            "title": "Texture/RT pool retired backlog or VRAM bloat",
            "evidence": ", ".join(ev_parts),
            "knobs": [
                "tex_reap_pace=64",
                "rt_retire_grace_frames=300",
                "tex_vram_soft_mib=2500",
                "tex_vram_hard_mib=2750",
            ],
            "recommendation": "Increase tex_reap_pace and trim rt_retire_grace_frames / tex_vram thresholds to drain retired VRAM.",
        })

    # 5. heap_unused_mib
    heap_unused = m.get("heap_unused_mib", 0.0)
    heap_mapped = m.get("heap_mapped_mib", 0.0)
    if heap_unused >= 128.0 or (heap_unused >= 64.0 and heap_mapped > 0.0 and heap_unused >= 0.25 * heap_mapped):
        sev = "high" if heap_unused >= 256.0 else "medium"
        ev = f"heap_unused={heap_unused:.1f} MiB" + (f" / mapped={heap_mapped:.1f} MiB" if heap_mapped > 0.0 else "")
        findings.append({
            "id": "dm_heap_unused",
            "category": "dm_vram",
            "severity": sev,
            "score": round(48.0 + min(25.0, heap_unused / 16.0), 2),
            "title": "Excessive unused mapped PS5 heap memory",
            "evidence": ev,
            "knobs": ["pso_zero_omission=1", "pso_tier0_fast=0"],
            "recommendation": "Check SPIR-V/ACO/host heap consumers for retained free pages inside linear heap blocks.",
        })

    findings.sort(key=lambda f: (_sev_rank(f["severity"]), f["score"]), reverse=True)
    status = "healthy"
    if any(f["severity"] == "critical" for f in findings):
        status = "critical"
    elif findings:
        status = "warning"
    return {
        "status": status,
        "bottlenecks": findings,
        "metrics": m,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--timeline", action="store_true",
                        help="check every MRFRAME1 reading in the selected range against 5 GiB")
    parser.add_argument("--idle-reserve", action="store_true",
                        help="inspect periodic guest page inventories against the live free-memory target")
    parser.add_argument("--elf", type=Path, help="matching unstripped build/ps5/bin/mariachii-ps5")
    parser.add_argument("--all", action="store_true", help="show every sample, default is the highest usage")
    parser.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="inclusive range of frame-tagged physical samples")
    parser.add_argument("--host-reserve", choices=("external", "with-radv"),
                        help="print --dm-reserve-mib for the highest-usage sample. External costs include "
                             "SDK, WSI, cushions, piecewise heap and kernel residual. with-radv also adds "
                             "the measured RADV minus logical GPU pool difference.")
    parser.add_argument("--diagnose", action="store_true",
                        help="include ranked DM pressure/fragmentation/bloat bottlenecks in JSON output")
    parser.add_argument("--json", action="store_true", help="emit JSON output (default)")
    args = parser.parse_args()
    if args.timeline:
        if args.idle_reserve or args.host_reserve or args.elf or args.all:
            parser.error("--timeline accepts only a timeline path and optional --frames FIRST LAST")
        from frame_metrics import read_rows
        try:
            out = timeline_headroom(read_rows(args.log.read_bytes()), args.frames)
            if args.diagnose:
                out["bottlenecks"] = diagnose_dm(out)["bottlenecks"]
            print(json.dumps(out, indent=2))
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    if args.idle_reserve:
        if args.frames or args.host_reserve or args.elf:
            parser.error("--idle-reserve uses elapsed time, independent of frame and ELF sampling")
        try:
            with args.log.open(errors="replace") as stream:
                samples = list(idle_records(stream))
        except (ValueError, KeyError, OSError) as exc:
            parser.error(str(exc))
        if not samples:
            parser.error("no idle reserve samples in this log")
        out = dict(unit="MiB", count=len(samples),
                   note="Candidates are an upper bound before compression costs. "
                        "Outside_candidates is the minimum gap left if every candidate were free. "
                        "The simulation reservation is already charged.",
                   samples=samples if args.all else samples[-1:])
        if args.diagnose:
            out["bottlenecks"] = diagnose_dm(samples)["bottlenecks"]
        print(json.dumps(out, indent=2))
        return
    if args.host_reserve and (not args.elf or args.all):
        parser.error("--host-reserve requires --elf and a single result (omit --all)")
    try:
        symbols = Symbols(args.elf) if args.elf else None
        with args.log.open(errors="replace") as stream:
            rows = list(records(stream, symbols))
    except (ValueError, KeyError, AttributeError, OSError, struct.error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    if args.frames:
        first, last = args.frames
        rows = [r for r in rows if "frame" in r and first <= r["frame"] <= last]
    if not rows:
        parser.error("no Direct Memory snapshots")
    summary = {}
    for key in ("committed", "physical_free", "physical_largest", "reusable_subset", "tex_retired"):
        values = [r[key] for r in rows if key in r]
        if values:
            summary[key] = dict(count=len(values), minimum=min(values), median=median(values), maximum=max(values))
    peak = max(rows, key=lambda row: (row.get("committed", row.get("used", 0)), row["line"]))
    if args.host_reserve:
        try:
            reserve = host_reserve(peak, args.host_reserve == "with-radv")
        except ValueError as exc:
            parser.error(str(exc))
        print(f"frame {peak['frame']}, {args.host_reserve} simulated aggregate, "
              f"no address or lifetime replay", file=sys.stderr)
        print(reserve)
        return
    out = dict(unit="MiB", count=len(rows), snapshot_statistics=summary,
               note="Physical and logical views overlap. Differences include sampling skew.",
               samples=rows if args.all else [peak])
    if args.diagnose:
        out["bottlenecks"] = diagnose_dm(rows)["bottlenecks"]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
