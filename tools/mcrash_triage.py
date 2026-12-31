#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Host triage CLI for PS5_Mariachii `.mcrash` (MCRSH001) CPU/HLE crash auto-bundles.

Parses `.mcrash` bundles in < 1 s:
- Symbolizes PC / BLK_PC / LR / Callee / X0..X30 / SP / backtrace / JIT PC trace to `module+offset`
- Disassembles AArch64 instruction windows around PC, BLK_PC, LR, and Callee
- Highlights failing (`res != 0`) and stub/unimplemented SVCs & IPC HLE calls
- Automatically cross-references suspicious `(service, cmd_id)` pairs against
  an optional external Horizon HLE reference tree (`--upstream-dir` or `$MARIACHII_UPSTREAM_REF`)
- Scans stack/register probes for ASCII and UTF-16LE abort/assert strings
"""

import argparse
import bisect
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

MAGIC = b"MCRSH001"

HDR_STRUCT = struct.Struct("<8sIIIIQQQIIIIIIIIQQQIIQQ24s24s")
SEC_STRUCT = struct.Struct("<4sI")
REGS_STRUCT = struct.Struct("<31QQQQQQIIII16Q")
MOD_STRUCT = struct.Struct("<32sQQIIII")
CODE_WIN_STRUCT = struct.Struct("<IIQQQ64I")
MEM_PROBE_HDR = struct.Struct("<16sQQII")
BT_FRAME_STRUCT = struct.Struct("<QQ")
SVC_IPC_HDR = struct.Struct("<QII")
SVC_IPC_ENTRY = struct.Struct("<QQQIIHHIII4Q2Q16s")
HOST_INFO_STRUCT = struct.Struct("<IIQQQQIIII8Q64s")
HOST_MOD_STRUCT = struct.Struct("<64sQQ")
HOST_BT_HDR_STRUCT = struct.Struct("<II")
HOST_BT_FRAME_STRUCT = struct.Struct("<QQII")

assert HDR_STRUCT.size == 0xB0
assert REGS_STRUCT.size == 0x1B0
assert MOD_STRUCT.size == 64
assert CODE_WIN_STRUCT.size == 288
assert MEM_PROBE_HDR.size == 40
assert SVC_IPC_ENTRY.size == 112
assert HOST_INFO_STRUCT.size == 184
assert HOST_MOD_STRUCT.size == 80
assert HOST_BT_HDR_STRUCT.size == 8
assert HOST_BT_FRAME_STRUCT.size == 24

HOST_BT_SOURCES = {
    0: "rip",
    1: "rbp",
    2: "scan",
}

HOT_SLOT_NAMES = {
    0: "sync_policy",
    1: "stage1_prep",
    2: "stage2_sched",
    3: "residency_policy",
    4: "hle_service_hook",
    5: "jit_tier2_emit",
    6: "shader_policy",
    7: "resolve_policy",
}

FAULT_KINDS = {
    0: "Unknown",
    1: "SigSegv",
    2: "SigBus",
    3: "SigIll",
    4: "SigFpe",
    5: "UnmappedGva",
    6: "BadPc",
    7: "InvalidInsn",
    8: "FatalSvcBreak",
    9: "FatalAbort",
    10: "GpuHang",
}

RECORD_KINDS = {
    0: "SVC",
    1: "CMIF",
    2: "TIPC",
    3: "DOM",
    4: "CTRL",
    5: "NVIOCTL",
}

CODE_WIN_KINDS = {
    0: "PC",
    1: "LR",
    2: "CALLEE",
    3: "BLK_PC",
    4: "BT_CALLER_0",
    5: "BT_CALLER_1",
    6: "BT_CALLER_2",
    7: "BT_CALLER_3",
    8: "BT_CALLER_4",
    9: "BT_CALLER_5",
    10: "BT_CALLER_6",
    11: "BT_CALLER_7",
    12: "BT_CALLER_8",
    13: "BT_CALLER_9",
    14: "BT_CALLER_10",
    15: "BT_CALLER_11",
}

HORIZON_SVCS = {
    0x01: "SetHeapSize",
    0x02: "SetMemoryPermission",
    0x03: "SetMemoryAttribute",
    0x04: "MapMemory",
    0x05: "UnmapMemory",
    0x06: "QueryMemory",
    0x07: "ExitProcess",
    0x08: "CreateThread",
    0x09: "StartThread",
    0x0A: "ExitThread",
    0x0B: "SleepThread",
    0x0C: "GetThreadPriority",
    0x0D: "SetThreadPriority",
    0x0E: "GetThreadCoreMask",
    0x0F: "SetThreadCoreMask",
    0x10: "GetCurrentProcessorNumber",
    0x11: "SignalEvent",
    0x12: "ClearEvent",
    0x13: "MapSharedMemory",
    0x14: "UnmapSharedMemory",
    0x15: "CreateTransferMemory",
    0x16: "CloseHandle",
    0x17: "ResetSignal",
    0x18: "WaitSynchronization",
    0x19: "CancelSynchronization",
    0x1A: "ArbitrateLock",
    0x1B: "ArbitrateUnlock",
    0x1C: "WaitProcessWideKeyAtomic",
    0x1D: "SignalProcessWideKey",
    0x1E: "GetSystemTick",
    0x1F: "ConnectToNamedPort",
    0x20: "SendSyncRequestLight",
    0x21: "SendSyncRequest",
    0x22: "SendSyncRequestWithUserBuffer",
    0x23: "SendAsyncRequestWithUserBuffer",
    0x24: "GetProcessId",
    0x25: "GetThreadId",
    0x26: "Break",
    0x27: "OutputDebugString",
    0x28: "ReturnFromException",
    0x29: "GetInfo",
    0x2A: "FlushEntireDataCache",
    0x2B: "FlushDataCache",
    0x2C: "MapPhysicalMemory",
    0x2D: "UnmapPhysicalMemory",
    0x2E: "GetDebugFutureThreadInfo",
    0x2F: "GetLastThreadInfo",
    0x30: "GetResourceLimitLimitValue",
    0x31: "GetResourceLimitCurrentValue",
    0x32: "SetThreadActivity",
    0x33: "GetThreadContext3",
    0x34: "WaitForAddress",
    0x35: "SignalToAddress",
    0x36: "SynchronizePreemptionState",
    0x37: "GetResourceLimitPeakValue",
    0x4B: "CreateCodeMemory",
    0x4C: "ControlCodeMemory",
    0x50: "MapPhysicalMemoryUnsafe",
    0x51: "UnmapPhysicalMemoryUnsafe",
    0x52: "SetUnsafeLimit",
    0x73: "MapProcessCodeMemory",
    0x74: "UnmapProcessCodeMemory",
    0x7F: "CallSecureMonitor",
}

# Map Horizon service prefix -> likely subdirectory inside upstream-nx2/src/core/hle/service/
SERVICE_DIR_HINTS = {
    "acc": ["acc"],
    "am": ["am"],
    "applet": ["am"],
    "aoc": ["aoc"],
    "apm": ["apm"],
    "aud": ["audio"],
    "bcat": ["bcat"],
    "bsd": ["sockets"],
    "caps": ["caps"],
    "err": ["erpt", "fatal"],
    "fatal": ["fatal"],
    "friend": ["friend"],
    "fsp": ["filesystem"],
    "hid": ["hid"],
    "hwopus": ["audio"],
    "ldn": ["ldn"],
    "ldr": ["ldr", "ro"],
    "ro": ["ro"],
    "lm": ["lm"],
    "mii": ["mii"],
    "mm": ["mm"],
    "mnpp": ["mnpp"],
    "ngc": ["ngc"],
    "nifm": ["nifm"],
    "nim": ["nim"],
    "npns": ["npns"],
    "ns": ["ns"],
    "nsd": ["nsd"],
    "nvdrv": ["nvdrv"],
    "nx2": ["nx2", "nvdrv", "vi", "nvnflinger", "audio", "am"],
    "olsc": ["olsc"],
    "pctl": ["pctl"],
    "pcv": ["pcv"],
    "pl": ["bcat", "spl", "set", "glue", "pl"],
    "prepo": ["prepo"],
    "psc": ["psc"],
    "ptm": ["ptm"],
    "sfdnsres": ["sockets"],
    "set": ["set"],
    "sm": ["sm"],
    "spl": ["spl"],
    "ssl": ["ssl"],
    "time": ["time"],
    "vi": ["vi", "nvnflinger"],
}


def decode_cstr(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def format_horizon_result(res: int) -> str:
    if res == 0:
        return "0x00000000 (OK)"
    mod = res & 0x1FF
    desc = (res >> 9) & 0x1FFF
    return f"0x{res:08x} ({2000 + mod:04d}-{desc:04d} mod={mod} desc={desc})"


def parse_mcrash(data: bytes) -> dict:
    if len(data) < HDR_STRUCT.size:
        raise ValueError(f"bundle too short ({len(data)} < {HDR_STRUCT.size})")
    hdr_fields = HDR_STRUCT.unpack_from(data, 0)
    magic = hdr_fields[0]
    if magic != MAGIC:
        raise ValueError(f"bad .mcrash magic {magic!r}, expected {MAGIC!r}")
    version = hdr_fields[1]
    if version != 1:
        raise ValueError(f"unsupported .mcrash version {version}")

    header = {
        "version": version,
        "header_size": hdr_fields[2],
        "section_count": hdr_fields[3],
        "flags": hdr_fields[4],
        "is_jit": bool(hdr_fields[4] & 1),
        "fat_slim_sim": bool(hdr_fields[4] & 2),
        "host_build": bool(hdr_fields[4] & 4),
        "program_id": hdr_fields[5],
        "timestamp_ns": hdr_fields[6],
        "present_count": hdr_fields[7],
        "dm_free_mib": hdr_fields[8],
        "dm_largest_mib": hdr_fields[9],
        "sim_dm_ballast_mib": hdr_fields[10],
        "sim_gpu_scale_pct": hdr_fields[11],
        "fault_kind_id": hdr_fields[12],
        "fault_kind": FAULT_KINDS.get(hdr_fields[12], f"Kind({hdr_fields[12]})"),
        "signal_num": hdr_fields[13],
        "core_id": hdr_fields[14],
        "thread_handle": hdr_fields[15],
        "fault_gva": hdr_fields[16],
        "host_rip": hdr_fields[17],
        "esr_or_reason": hdr_fields[18],
        "svc_break_res": hdr_fields[19],
        "svc_break_info1": hdr_fields[21],
        "svc_break_info2": hdr_fields[22],
        "git_rev": decode_cstr(hdr_fields[23]),
        "build_tag": decode_cstr(hdr_fields[24]),
    }

    bundle = {
        "header": header,
        "regs": None,
        "modules": [],
        "code_windows": [],
        "mem_probes": [],
        "backtrace": [],
        "jit_pcs": None,
        "svc_ipc": {"total_seq": 0, "entries": []},
        "notable_ipc": {"total_seq": 0, "entries": []},
        "host_info": None,
        "host_backtrace": [],
        "host_bt_flags": 0,
    }

    pos = hdr_fields[2]
    for _ in range(hdr_fields[3]):
        if pos + SEC_STRUCT.size > len(data):
            break
        raw_tag, sec_size = SEC_STRUCT.unpack_from(data, pos)
        pos += SEC_STRUCT.size
        if pos + sec_size > len(data):
            break
        payload = data[pos:pos + sec_size]
        pos += sec_size
        tag = raw_tag.decode("ascii", errors="replace")

        if tag == "REGS" and len(payload) >= REGS_STRUCT.size:
            rf = REGS_STRUCT.unpack_from(payload, 0)
            bundle["regs"] = {
                "x": list(rf[0:31]),
                "sp": rf[31],
                "pc": rf[32],
                "blk_pc": rf[33],
                "tpidr_el0": rf[34],
                "tpidrro_el0": rf[35],
                "nzcv": rf[36],
                "fpcr": rf[37],
                "fpsr": rf[38],
                "rsb_idx": rf[39],
                "rsb_guest": list(rf[40:56]),
            }
        elif tag == "MODS" and len(payload) >= 8:
            cnt, _ = struct.unpack_from("<II", payload, 0)
            off = 8
            for _i in range(cnt):
                if off + MOD_STRUCT.size > len(payload):
                    break
                mf = MOD_STRUCT.unpack_from(payload, off)
                off += MOD_STRUCT.size
                bundle["modules"].append({
                    "name": decode_cstr(mf[0]),
                    "base_va": mf[1],
                    "size": mf[2],
                    "text_offset": mf[3],
                    "text_size": mf[4],
                    "ro_size": mf[5],
                    "data_size": mf[6],
                })
        elif tag == "CODE" and len(payload) >= 8:
            cnt, _ = struct.unpack_from("<II", payload, 0)
            off = 8
            for _i in range(cnt):
                if off + CODE_WIN_STRUCT.size > len(payload):
                    break
                cf = CODE_WIN_STRUCT.unpack_from(payload, off)
                off += CODE_WIN_STRUCT.size
                bundle["code_windows"].append({
                    "kind_id": cf[0],
                    "kind": CODE_WIN_KINDS.get(cf[0], f"WIN({cf[0]})"),
                    "word_count": min(cf[1], 64),
                    "base_va": cf[2],
                    "focus_va": cf[3],
                    "valid_mask": cf[4],
                    "words": list(cf[5:5 + min(cf[1], 64)]),
                })
        elif tag == "MEMP" and len(payload) >= 8:
            cnt, _ = struct.unpack_from("<II", payload, 0)
            off = 8
            for _i in range(cnt):
                if off + MEM_PROBE_HDR.size > len(payload):
                    break
                pf = MEM_PROBE_HDR.unpack_from(payload, off)
                off += MEM_PROBE_HDR.size
                blen = pf[3]
                raw_bytes = payload[off:off + blen]
                off += blen
                bundle["mem_probes"].append({
                    "label": decode_cstr(pf[0]),
                    "base_va": pf[1],
                    "focus_va": pf[2],
                    "byte_len": len(raw_bytes),
                    "flags": pf[4],
                    "data": raw_bytes,
                })
        elif tag == "BT64" and len(payload) >= 8:
            cnt, _ = struct.unpack_from("<II", payload, 0)
            off = 8
            for _i in range(cnt):
                if off + BT_FRAME_STRUCT.size > len(payload):
                    break
                fp, lr = BT_FRAME_STRUCT.unpack_from(payload, off)
                off += BT_FRAME_STRUCT.size
                bundle["backtrace"].append({"fp": fp, "lr": lr})
        elif tag == "JITP" and len(payload) >= 8 + 64 * 8:
            th_idx, core_cnt = struct.unpack_from("<II", payload, 0)
            th_pcs = list(struct.unpack_from("<64Q", payload, 8))
            off = 8 + 64 * 8
            core_cnt = min(core_cnt, 8)
            core_idx = list(struct.unpack_from(f"<{core_cnt}I", payload, off)) if off + core_cnt * 4 <= len(payload) else []
            off += core_cnt * 4
            core_pcs = []
            for _c in range(core_cnt):
                if off + 64 * 8 <= len(payload):
                    core_pcs.append(list(struct.unpack_from("<64Q", payload, off)))
                    off += 64 * 8
            bundle["jit_pcs"] = {
                "thread_write_idx": th_idx,
                "thread_pcs": _order_ring(th_pcs, th_idx),
                "cores": [
                    {"core": c, "write_idx": core_idx[c], "pcs": _order_ring(core_pcs[c], core_idx[c])}
                    for c in range(len(core_pcs))
                    if core_idx[c] > 0
                ],
            }
        elif tag in ("SVCI", "NIPC") and len(payload) >= SVC_IPC_HDR.size:
            total_seq, cnt, esz = SVC_IPC_HDR.unpack_from(payload, 0)
            off = SVC_IPC_HDR.size
            entries = []
            for _i in range(cnt):
                if off + esz > len(payload) or esz < SVC_IPC_ENTRY.size:
                    break
                ef = SVC_IPC_ENTRY.unpack_from(payload, off)
                off += esz
                if ef[0] == 0:
                    continue
                entries.append({
                    "seq": ef[0],
                    "timestamp_ns": ef[1],
                    "present_count": ef[2],
                    "core_id": ef[3],
                    "thread_handle": ef[4],
                    "kind_id": ef[5],
                    "kind": RECORD_KINDS.get(ef[5], f"K{ef[5]}"),
                    "flags": ef[6],
                    "is_stub": bool(ef[6] & 1),
                    "is_failed": bool(ef[6] & 2) or (ef[9] != 0),
                    "svc_or_cmd_id": ef[7],
                    "handle_or_obj": ef[8],
                    "result": ef[9],
                    "in_args": list(ef[10:14]),
                    "out_args": list(ef[14:16]),
                    "service_name": decode_cstr(ef[16]),
                })
            entries.sort(key=lambda x: x["seq"])
            key = "svc_ipc" if tag == "SVCI" else "notable_ipc"
            bundle[key] = {"total_seq": total_seq, "entries": entries}
        elif tag == "HOST" and len(payload) >= HOST_INFO_STRUCT.size:
            hf = HOST_INFO_STRUCT.unpack_from(payload, 0)
            mod_cnt = hf[9]
            host_mods = []
            off = HOST_INFO_STRUCT.size
            for _i in range(mod_cnt):
                if off + HOST_MOD_STRUCT.size > len(payload):
                    break
                mname, mbase, msz = HOST_MOD_STRUCT.unpack_from(payload, off)
                off += HOST_MOD_STRUCT.size
                host_mods.append({
                    "name": decode_cstr(mname),
                    "base_va": mbase,
                    "size": msz,
                })
            bundle["host_info"] = {
                "version": hf[0],
                "flags": hf[1],
                "has_anchor": bool(hf[1] & 1),
                "has_hot_slot": bool(hf[1] & 2),
                "has_host_regs": bool(hf[1] & 4),
                "image_base": hf[2],
                "image_end": hf[3],
                "anchor_runtime_va": hf[4],
                "hot_rx_base": hf[5],
                "hot_slot": hf[6],
                "hot_gen": hf[7],
                "hot_offset": hf[8],
                "mod_count": mod_cnt,
                "regs": {
                    "rbp": hf[10],
                    "rdi": hf[11],
                    "rsi": hf[12],
                    "rbx": hf[13],
                    "r9": hf[14],
                    "r11": hf[15],
                    "r12": hf[16],
                    "r13": hf[17],
                },
                "anchor_symbol": decode_cstr(hf[18]),
                "modules": host_mods,
            }
        elif tag == "HBT6" and len(payload) >= HOST_BT_HDR_STRUCT.size:
            cnt, bt_flags = HOST_BT_HDR_STRUCT.unpack_from(payload, 0)
            bundle["host_bt_flags"] = bt_flags
            off = HOST_BT_HDR_STRUCT.size
            for _i in range(cnt):
                if off + HOST_BT_FRAME_STRUCT.size > len(payload):
                    break
                fp, rip, src, _resv = HOST_BT_FRAME_STRUCT.unpack_from(payload, off)
                off += HOST_BT_FRAME_STRUCT.size
                bundle["host_backtrace"].append({
                    "fp": fp,
                    "rip": rip,
                    "source_id": src,
                    "source": HOST_BT_SOURCES.get(src, f"src({src})"),
                })

    return bundle


def _order_ring(ring: list[int], write_idx: int) -> list[int]:
    n = len(ring)
    if write_idx == 0:
        return []
    count = min(write_idx, n)
    start = (write_idx - count) % n
    out = []
    for i in range(count):
        v = ring[(start + i) % n]
        if v != 0:
            out.append(v)
    return out


def symbolize_va(va: int, modules: list[dict]) -> str:
    if va == 0:
        return "0x0"
    for m in modules:
        base = m["base_va"]
        size = m["size"]
        if base <= va < base + size:
            off = va - base
            seg = ""
            if m["text_offset"] <= off < m["text_offset"] + m["text_size"]:
                seg = " .text"
            elif m["text_offset"] + m["text_size"] <= off < m["text_offset"] + m["text_size"] + m["ro_size"]:
                seg = " .ro"
            elif m["data_size"] > 0 and off >= m["text_offset"] + m["text_size"] + m["ro_size"]:
                seg = " .data/.bss"
            return f"0x{va:x} ({m['name']}+0x{off:x}{seg})"
    return f"0x{va:x}"


def _fallback_disasm_a64(word: int, va: int) -> str:
    if word == 0xD503201F:
        return "nop"
    if (word & 0xFFFFFC1F) == 0xD65F0000:
        rn = (word >> 5) & 31
        return "ret" if rn == 30 else f"ret x{rn}"
    if (word & 0xFC000000) in (0x14000000, 0x94000000):
        imm26 = word & 0x03FFFFFF
        if imm26 & 0x02000000:
            imm26 -= 0x04000000
        op = "bl" if (word >> 31) else "b"
        return f"{op} #0x{(va + imm26 * 4) & 0xFFFFFFFFFFFFFFFF:x}"
    if (word & 0xFFE0001F) == 0xD4000001:
        imm = (word >> 5) & 0xFFFF
        return f"svc #0x{imm:x} ({HORIZON_SVCS.get(imm, '?')})"
    if (word & 0xFFE0001F) == 0xD4200000:
        return f"brk #0x{(word >> 5) & 0xFFFF:x}"
    if (word & 0xFFFF0000) == 0:
        return f"udf #0x{word & 0xFFFF:x}"
    if (word & 0xFFFFFC1F) == 0xD63F0000:
        return f"blr x{(word >> 5) & 31}"
    if (word & 0xFFFFFC1F) == 0xD61F0000:
        return f"br x{(word >> 5) & 31}"
    return f".inst 0x{word:08x}"


def batch_disassemble_a64(items: list[tuple[int, int]]) -> list[str]:
    """Disassemble [(va, word), ...] in ONE llvm-mc call (or fallback decoder)."""
    if not items:
        return []
    llvm_mc = shutil.which("llvm-mc")
    if llvm_mc:
        # Wrap each 32-bit word with a unique comment sentinel so even if a data word fails
        # to decode (emitting an error on stderr and 0 lines on stdout), every valid A64
        # instruction still stays aligned 1-to-1 with its original address!
        lines_in = []
        for idx, (_va, w) in enumerate(items):
            b = struct.pack("<I", w)
            lines_in.append(f"0x{b[0]:02x} 0x{b[1]:02x} 0x{b[2]:02x} 0x{b[3]:02x}")
        try:
            proc = subprocess.run(
                [llvm_mc, "--disassemble", "-triple=aarch64-none-elf",
                 "-mattr=+v8.5a,+crypto,+crc,+lse,+fp16,+dotprod", "--output-asm-variant=0"],
                input="\n".join(lines_in) + "\n",
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            raw_out = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip() and not ln.strip().startswith(".")]
            if len(raw_out) == len(items):
                return raw_out
            # Partial invalid words in code window (e.g. inline literal pool): decode individually cleanly.
            if len(items) <= 96:
                out = []
                for va, w in items:
                    b = struct.pack("<I", w)
                    p1 = subprocess.run(
                        [llvm_mc, "--disassemble", "-triple=aarch64-none-elf",
                         "-mattr=+v8.5a,+crypto,+crc,+lse,+fp16,+dotprod", "--output-asm-variant=0"],
                        input=f"0x{b[0]:02x} 0x{b[1]:02x} 0x{b[2]:02x} 0x{b[3]:02x}\n",
                        capture_output=True, text=True, timeout=1.0, check=False,
                    )
                    o1 = [ln.strip() for ln in p1.stdout.splitlines() if ln.strip() and not ln.strip().startswith(".")]
                    out.append(o1[0] if o1 else _fallback_disasm_a64(w, va))
                return out
        except Exception:
            pass
    return [_fallback_disasm_a64(w, va) for va, w in items]


def extract_strings(buf: bytes, min_len: int = 8, max_hits: int = 12) -> list[dict]:
    hits = []
    # ASCII runs
    i = 0
    n = len(buf)
    while i < n and len(hits) < max_hits:
        j = i
        while j < n and 0x20 <= buf[j] <= 0x7E:
            j += 1
        if j - i >= min_len:
            hits.append({"off": i, "enc": "ascii", "text": buf[i:j].decode("ascii")})
            i = j
        else:
            i += 1
    # UTF-16LE runs
    i = 0
    while i + 1 < n and len(hits) < max_hits:
        j = i
        chars = []
        while j + 1 < n and 0x20 <= buf[j] <= 0x7E and buf[j + 1] == 0:
            chars.append(chr(buf[j]))
            j += 2
        if len(chars) >= min_len:
            hits.append({"off": i, "enc": "utf16le", "text": "".join(chars)})
            i = j
        else:
            i += 2
    return hits


def find_default_upstream_service_dir() -> Path | None:
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        Path(os.environ["MARIACHII_UPSTREAM_REF"]) / "src" / "core" / "hle" / "service"
        if os.environ.get("MARIACHII_UPSTREAM_REF") else Path("/nonexistent"),
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return None


def cross_ref_upstream(service_cmds: list[tuple[str, int]], service_dir: Path | None) -> dict[str, list[dict]]:
    """Cross-reference suspicious `(service_name, cmd_id)` pairs against upstream-nx2 HLE service tables."""
    results: dict[str, list[dict]] = {}
    if not service_dir or not service_dir.is_dir() or not service_cmds:
        return results

    # Pre-index service files lazily by subdirectory.
    dir_files_cache: dict[str, list[Path]] = {}

    def files_for_service(svc_name: str) -> list[Path]:
        base_tok = re.split(r"[:\-_]", svc_name.lower())[0]
        subdirs = SERVICE_DIR_HINTS.get(base_tok, [])
        files: list[Path] = []
        for sd in subdirs:
            if sd not in dir_files_cache:
                p = service_dir / sd
                dir_files_cache[sd] = sorted(
                    f for f in p.rglob("*") if f.is_file() and f.suffix in (".cpp", ".h")
                ) if p.is_dir() else []
            files.extend(dir_files_cache[sd])
        if not files:
            if "__all__" not in dir_files_cache:
                dir_files_cache["__all__"] = sorted(
                    f for f in service_dir.rglob("*") if f.is_file() and f.suffix in (".cpp", ".h")
                )
            files = dir_files_cache["__all__"]
        return files

    file_text_cache: dict[Path, str] = {}

    def read_cached(path: Path) -> str:
        t = file_text_cache.get(path)
        if t is None:
            try:
                t = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                t = ""
            file_text_cache[path] = t
        return t

    seen = set()
    for svc_name, cmd_id in service_cmds:
        key = f"{svc_name}#{cmd_id}"
        if key in seen or not svc_name or svc_name == "?":
            continue
        seen.add(key)

        files = files_for_service(svc_name)
        cmd_pat = re.compile(
            rf"\{{\s*{cmd_id}\s*,\s*([^,\}}]+?)\s*,\s*\"([^\"]+)\"\s*\}}"
        )
        svc_lit = f'"{svc_name}"'
        svc_prefix = f'"{svc_name.split(":")[0]}'

        # Prefer files mentioning the exact service name or prefix.
        ranked: list[tuple[int, Path, str]] = []
        for f in files:
            txt = read_cached(f)
            if not txt:
                continue
            score = 0
            if svc_lit in txt:
                score = 3
            elif svc_prefix in txt:
                score = 2
            elif f.stem.lower() in svc_name.lower().replace(":", "_"):
                score = 1
            if score > 0 or len(files) <= 40:
                ranked.append((score, f, txt))
        ranked.sort(key=lambda x: -x[0])

        hits: list[dict] = []
        for score, f, txt in ranked:
            for m in cmd_pat.finditer(txt):
                line_no = txt.count("\n", 0, m.start()) + 1
                handler = re.sub(r"\s+", " ", m.group(1).strip())
                cname = m.group(2)
                rel = str(f.relative_to(service_dir.parent.parent.parent.parent))
                hits.append({
                    "file": rel,
                    "line": line_no,
                    "handler": handler,
                    "name": cname,
                    "score": score,
                })
                if len(hits) >= 4:
                    break
            if len(hits) >= 4 and score >= 2:
                break
        if hits:
            results[key] = hits
    return results


def collapse_runs(pcs: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for pc in pcs:
        if out and out[-1][0] == pc:
            out[-1] = (pc, out[-1][1] + 1)
        else:
            out.append((pc, 1))
    return out


_RADV_FN_PREFIXES = ("radv_", "ac_", "nir_", "aco_", "si_", "spirv_")
_RADV_PATH_MARKERS = ("/radv", "mesa", "/amd/vulkan/", "/compiler/nir/", "/amd/common/", "/amd/compiler/")


def is_radv_mesa_symbol(fn_name: str, file_name: str) -> bool:
    if fn_name:
        fl = fn_name.lower()
        if any(fl.startswith(p) for p in _RADV_FN_PREFIXES):
            return True
    if file_name:
        pl = file_name.replace("\\", "/").lower()
        if any(m in pl for m in _RADV_PATH_MARKERS):
            return True
    return False


def _short_source_path(path_str: str) -> str:
    if not path_str:
        return ""
    p = path_str.replace("\\", "/")
    for marker in ("/src/", "/platform/", "/gpu/", "/cpu/", "/kernel/", "/memory/", "/shader/", "/host/"):
        idx = p.rfind(marker)
        if idx >= 0:
            return p[idx + 1:]
    parts = [x for x in p.split("/") if x]
    return "/".join(parts[-3:]) if len(parts) > 3 else p


def find_default_elf(header: dict) -> Path | None:
    if header.get("host_build"):
        return None
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "build" / "ps5-pgo-use" / "bin" / "mariachii-ps5",
        repo_root / "build" / "ps5" / "bin" / "mariachii-ps5",
        repo_root / "build" / "ps5-pgo-gen" / "bin" / "mariachii-ps5",
    ]
    for c in candidates:
        if c.is_file():
            return c
    pie_candidates = sorted(repo_root.glob("build/ps5*/bin/link/llvm-pie.elf"))
    for c in pie_candidates:
        if c.is_file():
            return c
    return None


def read_elf_exec_ranges(elf_path: Path) -> tuple[int | None, list[tuple[int, int]]]:
    try:
        with elf_path.open("rb") as f:
            ehdr = f.read(64)
            if len(ehdr) < 64 or ehdr[:4] != b"\x7fELF" or ehdr[4] != 2 or ehdr[5] != 1:
                return None, []
            e_type = struct.unpack_from("<H", ehdr, 16)[0]
            e_phoff = struct.unpack_from("<Q", ehdr, 32)[0]
            e_phentsize = struct.unpack_from("<H", ehdr, 54)[0]
            e_phnum = struct.unpack_from("<H", ehdr, 56)[0]
            if e_phentsize < 56 or e_phnum == 0 or e_phoff == 0:
                return e_type, []
            f.seek(e_phoff)
            ph_bytes = f.read(e_phentsize * e_phnum)
        ranges: list[tuple[int, int]] = []
        for i in range(e_phnum):
            off = i * e_phentsize
            if off + 56 > len(ph_bytes):
                break
            p_type, p_flags, _p_off, p_vaddr, _p_paddr, _p_fsz, p_memsz, _p_align = struct.unpack_from(
                "<IIQQQQQQ", ph_bytes, off
            )
            if p_type == 1 and (p_flags & 1) != 0 and p_memsz > 0:
                ranges.append((p_vaddr, p_vaddr + p_memsz))
        return e_type, ranges
    except OSError:
        return None, []


def _find_nm_tool() -> str | None:
    repo_root = Path(__file__).resolve().parent.parent
    for cand in (
        shutil.which("llvm-nm"),
        str(repo_root.parent / "PS5_Mariachii_deps" / "native" / "ps5-payload-sdk" / "bin" / "llvm-nm"),
        shutil.which("nm"),
    ):
        if cand and Path(cand).is_file():
            return cand
    return None


def lookup_elf_symbol_va(elf_path: Path, symbol_name: str) -> int | None:
    if not symbol_name or not elf_path.is_file():
        return None
    nm_tool = _find_nm_tool()
    if not nm_tool:
        return None
    try:
        proc = subprocess.run(
            [nm_tool, "--defined-only", str(elf_path)],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode != 0:
            proc = subprocess.run(
                [nm_tool, str(elf_path)],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        for ln in proc.stdout.splitlines():
            parts = ln.split()
            if len(parts) >= 3 and parts[-1] == symbol_name:
                try:
                    return int(parts[0], 16)
                except ValueError:
                    continue
    except Exception:
        pass
    return None


def _nm_symbol_table(elf_path: Path) -> tuple[list[int], list[tuple[int, int, str]]]:
    nm_tool = _find_nm_tool()
    if not nm_tool or not elf_path.is_file():
        return [], []
    entries: list[tuple[int, int, str]] = []
    try:
        proc = subprocess.run(
            [nm_tool, "-nSC", "--defined-only", str(elf_path)],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode != 0:
            return [], []
        for ln in proc.stdout.splitlines():
            parts = ln.split()
            if len(parts) < 3:
                continue
            try:
                addr = int(parts[0], 16)
            except ValueError:
                continue
            size = 0
            idx = 1
            if len(parts) >= 4:
                try:
                    size = int(parts[1], 16)
                    idx = 2
                except ValueError:
                    idx = 1
            sym_type = parts[idx] if idx < len(parts) else ""
            if sym_type.lower() in ("t", "w"):
                name = " ".join(parts[idx + 1:])
                if name:
                    entries.append((addr, size, name))
    except Exception:
        return [], []
    entries.sort(key=lambda x: x[0])
    addrs = [e[0] for e in entries]
    return addrs, entries


def batch_symbolize_elf_offsets(elf_path: Path, offsets: list[int]) -> dict[int, dict]:
    """Batch-symbolize ELF virtual offsets via llvm-symbolizer (JSON), addr2line, or nm fallback."""
    if not offsets or not elf_path.is_file():
        return {}
    unique_offs = sorted(set(offsets))
    resolved: dict[int, dict] = {}

    def make_entry(off: int, frames: list[dict]) -> dict:
        inner = frames[0] if frames else {"function": "", "file": "", "line": 0}
        outer = frames[-1] if frames else inner
        fn_disp = outer["function"] or inner["function"]
        file_disp = outer["file"] or inner["file"]
        line_disp = outer["line"] or inner["line"]
        is_radv = any(is_radv_mesa_symbol(fr["function"], fr["file"]) for fr in frames)
        return {
            "symbol": fn_disp,
            "inner_symbol": inner["function"],
            "file": _short_source_path(file_disp),
            "line": line_disp,
            "is_radv": is_radv,
            "inlines": [
                {
                    "function": fr["function"],
                    "file": _short_source_path(fr["file"]),
                    "line": fr["line"],
                }
                for fr in frames
            ],
        }

    sym_tool = shutil.which("llvm-symbolizer")
    if sym_tool:
        try:
            stdin_data = "\n".join(f"0x{o:x}" for o in unique_offs) + "\n"
            proc = subprocess.run(
                [sym_tool, "--output-style=JSON", f"--obj={elf_path}", "--demangle", "--inlines"],
                input=stdin_data,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                objs: list[dict] = []
                txt = proc.stdout.strip()
                if txt.startswith("["):
                    parsed = json.loads(txt)
                    if isinstance(parsed, list):
                        objs = parsed
                else:
                    for ln in txt.splitlines():
                        ln = ln.strip()
                        if ln.startswith("{"):
                            objs.append(json.loads(ln))
                for idx, obj in enumerate(objs):
                    addr_s = obj.get("Address", "")
                    try:
                        off = int(addr_s, 16) if addr_s else unique_offs[idx]
                    except (ValueError, IndexError):
                        continue
                    syms = obj.get("Symbol") or []
                    frames = []
                    for s in syms:
                        fn = s.get("FunctionName") or ""
                        fl = s.get("FileName") or ""
                        ln_no = int(s.get("Line") or 0)
                        if fn and fn != "??":
                            frames.append({"function": fn, "file": fl, "line": ln_no})
                    if frames:
                        resolved[off] = make_entry(off, frames)
        except Exception:
            pass

    missing = [o for o in unique_offs if o not in resolved]
    if missing:
        a2l = shutil.which("llvm-addr2line") or shutil.which("addr2line")
        if a2l:
            try:
                stdin_data = "\n".join(f"0x{o:x}" for o in missing) + "\n"
                proc = subprocess.run(
                    [a2l, "-e", str(elf_path), "-f", "-C"],
                    input=stdin_data,
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
                lines_out = proc.stdout.splitlines()
                if proc.returncode == 0 and len(lines_out) >= 2 * len(missing):
                    for idx, off in enumerate(missing):
                        fn = lines_out[2 * idx].strip()
                        loc = lines_out[2 * idx + 1].strip()
                        fl, ln_no = "", 0
                        if ":" in loc:
                            fl_part, ln_part = loc.rsplit(":", 1)
                            fl = "" if fl_part == "??" else fl_part
                            try:
                                ln_no = int(ln_part.split()[0])
                            except ValueError:
                                ln_no = 0
                        if fn and fn != "??":
                            resolved[off] = make_entry(off, [{"function": fn, "file": fl, "line": ln_no}])
            except Exception:
                pass

    still_missing = [o for o in unique_offs if o not in resolved]
    if still_missing:
        nm_addrs, nm_entries = _nm_symbol_table(elf_path)
        if nm_addrs:
            for off in still_missing:
                pos = bisect.bisect_right(nm_addrs, off) - 1
                if pos >= 0:
                    s_addr, s_size, s_name = nm_entries[pos]
                    delta = off - s_addr
                    if (s_size > 0 and delta < s_size) or (s_size == 0 and delta < 0x10000):
                        disp_name = s_name if delta == 0 else f"{s_name}+0x{delta:x}"
                        resolved[off] = make_entry(off, [{"function": disp_name, "file": "", "line": 0}])

    return resolved


def resolve_host_symbols(
    bundle: dict,
    elf_path: Path | None,
    host_base_override: int | None,
) -> dict:
    """Resolve host ASLR/PIE slide and symbolize host_rip + HBT6 frames."""
    h = bundle["header"]
    host_info = bundle.get("host_info")
    host_bt = bundle.get("host_backtrace") or []
    host_mods = (host_info or {}).get("modules") or []
    host_rip = h.get("host_rip", 0)
    warnings: list[str] = []

    exec_ranges: list[tuple[int, int]] = []
    if elf_path is not None and elf_path.is_file():
        _etype, exec_ranges = read_elf_exec_ranges(elf_path)
    elif elf_path is not None:
        warnings.append(f"ELF not found: {elf_path}")

    def in_exec(off: int) -> bool:
        if off < 0:
            return False
        if not exec_ranges:
            return True
        return any(lo <= off < hi for lo, hi in exec_ranges)

    def match_hot_slot(addr: int) -> dict | None:
        if not host_info or not host_info.get("has_hot_slot"):
            return None
        rx_base = host_info.get("hot_rx_base", 0)
        hot_off = host_info.get("hot_offset", 0)
        if rx_base != 0 and addr == rx_base + hot_off:
            return {
                "slot": host_info["hot_slot"],
                "slot_name": HOT_SLOT_NAMES.get(host_info["hot_slot"], str(host_info["hot_slot"])),
                "gen": host_info["hot_gen"],
                "offset": hot_off,
            }
        return None

    def match_host_module(addr: int) -> tuple[str, int] | None:
        for m in host_mods:
            b = m["base_va"]
            sz = m["size"]
            if sz > 0 and b <= addr < b + sz:
                return m["name"], addr - b
        return None

    def is_non_main(addr: int) -> bool:
        return (match_hot_slot(addr) is not None) or (match_host_module(addr) is not None)

    sample_main_addr: int | None = None
    if host_rip != 0 and not is_non_main(host_rip):
        sample_main_addr = host_rip
    else:
        for fr in host_bt:
            r = fr["rip"]
            if r != 0 and not is_non_main(r):
                sample_main_addr = r
                break

    slide: int | None = None
    slide_source = "none"

    # 1. Explicit --host-base
    if host_base_override is not None:
        slide = host_base_override
        slide_source = "cli:--host-base"

    # 2. HOST anchor_runtime_va - elf_anchor_va (validated)
    if slide is None and elf_path is not None and elf_path.is_file() and host_info and host_info.get("has_anchor"):
        anchor_rt = host_info.get("anchor_runtime_va", 0)
        anchor_sym = host_info.get("anchor_symbol", "")
        if anchor_rt != 0 and anchor_sym:
            elf_anchor = lookup_elf_symbol_va(elf_path, anchor_sym)
            if elf_anchor is not None:
                cand = anchor_rt - elf_anchor
                ok = (cand >= 0) and ((cand & 0xFFF) == 0)
                if ok and sample_main_addr is not None and exec_ranges:
                    ok = (sample_main_addr >= cand) and in_exec(sample_main_addr - cand)
                if ok:
                    slide = cand
                    slide_source = "anchor"
                else:
                    warnings.append(
                        f"anchor slide mismatch (cand=0x{cand:x}, anchor_rt=0x{anchor_rt:x}, elf=0x{elf_anchor:x}); falling back"
                    )

    # 3. HOST image_base (validated against executable PT_LOAD)
    if slide is None and host_info and host_info.get("image_base", 0) != 0:
        cand = host_info["image_base"]
        if sample_main_addr is None or not exec_ranges or (sample_main_addr >= cand and in_exec(sample_main_addr - cand)):
            slide = cand
            slide_source = "host_image_base"
        elif in_exec(sample_main_addr):
            slide = 0
            slide_source = "elf_vaddr_direct"

    # 4. PS5 PIE default 0x400000 when not host_build and host_rip >= 0x400000
    if slide is None and (not h.get("host_build")) and host_rip >= 0x400000:
        cand = 0x400000
        if (not exec_ranges) or (sample_main_addr is None) or (sample_main_addr >= cand and in_exec(sample_main_addr - cand)):
            slide = cand
            slide_source = "ps5_pie_0x400000"
        elif sample_main_addr is not None and in_exec(sample_main_addr):
            slide = 0
            slide_source = "elf_vaddr_direct"

    # 5. Direct non-PIE fallback if sample address already lies inside PT_LOAD
    if slide is None and sample_main_addr is not None and exec_ranges and in_exec(sample_main_addr):
        slide = 0
        slide_source = "elf_vaddr_direct"

    # Collect all ELF offsets needing batch symbolization
    all_addrs: list[int] = []
    if host_rip != 0:
        all_addrs.append(host_rip)
    for fr in host_bt:
        if fr["rip"] != 0:
            all_addrs.append(fr["rip"])

    elf_offsets: list[int] = []
    if elf_path is not None and elf_path.is_file() and slide is not None:
        for addr in all_addrs:
            if not is_non_main(addr) and addr >= slide:
                off = addr - slide
                if in_exec(off):
                    elf_offsets.append(off)

    sym_by_off = batch_symbolize_elf_offsets(elf_path, elf_offsets) if (elf_path and elf_offsets) else {}

    def format_host_addr(addr: int) -> dict | None:
        if addr == 0:
            return None
        hot = match_hot_slot(addr)
        if hot is not None:
            disp = f"hot:{hot['slot']}+0x{hot['offset']:x} (gen={hot['gen']})"
            return {
                "addr": addr,
                "elf_offset": None,
                "kind": "hot",
                "slot": hot["slot"],
                "slot_name": hot["slot_name"],
                "gen": hot["gen"],
                "offset": hot["offset"],
                "symbol": disp,
                "file": "",
                "line": 0,
                "is_radv": False,
                "inlines": [],
                "display": disp,
            }
        hm = match_host_module(addr)
        if hm is not None:
            mname, moff = hm
            disp = f"{mname}+0x{moff:x}"
            return {
                "addr": addr,
                "elf_offset": moff,
                "kind": "module",
                "module": mname,
                "symbol": disp,
                "file": "",
                "line": 0,
                "is_radv": False,
                "inlines": [],
                "display": disp,
            }
        if slide is not None and addr >= slide:
            off = addr - slide
            sinfo = sym_by_off.get(off)
            if sinfo:
                radv_tag = " [RADV/Mesa]" if sinfo["is_radv"] else ""
                loc = f" ({sinfo['file']}:{sinfo['line']})" if sinfo["file"] and sinfo["line"] else (
                    f" ({sinfo['file']})" if sinfo["file"] else ""
                )
                inl_note = ""
                if len(sinfo["inlines"]) > 1 and sinfo["inner_symbol"] and sinfo["inner_symbol"] != sinfo["symbol"]:
                    inl_note = f" [inlined: {sinfo['inner_symbol']}]"
                disp = f"0x{addr:x} (elf+0x{off:x}) {sinfo['symbol']}{loc}{inl_note}{radv_tag}"
                return {
                    "addr": addr,
                    "elf_offset": off,
                    "kind": "elf",
                    "symbol": sinfo["symbol"],
                    "inner_symbol": sinfo["inner_symbol"],
                    "file": sinfo["file"],
                    "line": sinfo["line"],
                    "is_radv": sinfo["is_radv"],
                    "inlines": sinfo["inlines"],
                    "display": disp,
                }
            if in_exec(off):
                disp = f"0x{addr:x} (elf+0x{off:x})"
                return {
                    "addr": addr,
                    "elf_offset": off,
                    "kind": "elf_offset",
                    "symbol": "",
                    "file": "",
                    "line": 0,
                    "is_radv": False,
                    "inlines": [],
                    "display": disp,
                }
        return {
            "addr": addr,
            "elf_offset": None,
            "kind": "raw",
            "symbol": "",
            "file": "",
            "line": 0,
            "is_radv": False,
            "inlines": [],
            "display": f"0x{addr:x}",
        }

    host_rip_sym = format_host_addr(host_rip)
    bt_out = []
    for fr in host_bt:
        bt_out.append({
            "fp": fr["fp"],
            "rip": fr["rip"],
            "source_id": fr["source_id"],
            "source": fr["source"],
            "sym": format_host_addr(fr["rip"]),
        })

    return {
        "elf_path": str(elf_path) if elf_path else "",
        "slide": slide,
        "slide_source": slide_source,
        "warnings": warnings,
        "host_rip_sym": host_rip_sym,
        "host_backtrace": bt_out,
    }


def render_report(
    bundle: dict,
    svc_tail: int,
    upstream_dir: Path | None,
    elf_path: Path | None = None,
    host_base: int | None = None,
) -> tuple[str, dict]:
    h = bundle["header"]
    regs = bundle["regs"] or {}
    mods = bundle["modules"]
    host_res = resolve_host_symbols(bundle, elf_path, host_base)

    # Collect suspicious (service_name, cmd_id) pairs for upstream cross-reference.
    suspicious: list[tuple[str, int]] = []
    for sec_key in ("notable_ipc", "svc_ipc"):
        for e in bundle[sec_key]["entries"]:
            if e["kind_id"] != 0 and (e["is_stub"] or e["is_failed"]):
                suspicious.append((e["service_name"], e["svc_or_cmd_id"]))
    xref = cross_ref_upstream(suspicious, upstream_dir)

    # Batch-disassemble all valid instructions across all code windows in ONE call.
    disasm_inputs: list[tuple[int, int]] = []
    win_maps: list[list[tuple[int, int, int]]] = []
    for cw in bundle["code_windows"]:
        entries = []
        for i in range(cw["word_count"]):
            if (cw["valid_mask"] >> i) & 1:
                va = cw["base_va"] + i * 4
                w = cw["words"][i]
                entries.append((len(disasm_inputs), va, w))
                disasm_inputs.append((va, w))
        win_maps.append(entries)
    disasm_out = batch_disassemble_a64(disasm_inputs)

    sim_badge = (
        f"PS5 FAT/SLIM (-{h['sim_dm_ballast_mib']} MiB, {h['sim_gpu_scale_pct']}%)"
        if h["fat_slim_sim"]
        else ("HOST" if h["host_build"] else "PS5 PRO")
    )

    lines: list[str] = []
    lines.append("=" * 84)
    lines.append(
        f"MARIACHII .MCRASH TRIAGE | {h['fault_kind']} (sig={h['signal_num']}, jit={int(h['is_jit'])}) "
        f"| {sim_badge}"
    )
    lines.append("=" * 84)
    lines.append(
        f"Program ID : {h['program_id']:016X} | Rev: {h['git_rev']} ({h['build_tag']}) "
        f"| Present: #{h['present_count']} | DM Free: {h['dm_free_mib']} MiB (largest {h['dm_largest_mib']} MiB)"
    )
    lines.append(
        f"Fault Core : core={h['core_id']} tid=0x{h['thread_handle']:x} "
        f"| fault_gva=0x{h['fault_gva']:x} | host_rip=0x{h['host_rip']:x} | esr/reason=0x{h['esr_or_reason']:x}"
    )
    if host_res["host_rip_sym"] and host_res["host_rip_sym"]["kind"] != "raw":
        lines.append(f"Host RIP   : {host_res['host_rip_sym']['display']}")
    for w in host_res["warnings"]:
        lines.append(f"Warning    : {w}")
    if h["fault_kind"] == "FatalSvcBreak" or h["svc_break_res"] != 0:
        lines.append(
            f"svcBreak   : res={format_horizon_result(h['svc_break_res'])} "
            f"| info1=0x{h['svc_break_info1']:x} info2=0x{h['svc_break_info2']:x}"
        )

    host_info = bundle.get("host_info")
    if host_info or host_res["host_backtrace"]:
        lines.append("")
        lines.append("--- Host Crash Context ---")
        if host_res["elf_path"]:
            slide_s = f"0x{host_res['slide']:x}" if host_res["slide"] is not None else "unresolved"
            lines.append(
                f"  ELF        : {host_res['elf_path']} | slide={slide_s} ({host_res['slide_source']})"
            )
        if host_info:
            lines.append(
                f"  ImageRange : 0x{host_info['image_base']:x}..0x{host_info['image_end']:x} "
                f"| Anchor: {host_info['anchor_symbol'] or '-'} @ 0x{host_info['anchor_runtime_va']:x}"
            )
            if host_info["has_hot_slot"]:
                sname = HOT_SLOT_NAMES.get(host_info["hot_slot"], str(host_info["hot_slot"]))
                lines.append(
                    f"  HotLoader  : slot={sname}({host_info['hot_slot']}) gen={host_info['hot_gen']} "
                    f"rx_base=0x{host_info['hot_rx_base']:x} +0x{host_info['hot_offset']:x}"
                )
            if host_info["has_host_regs"]:
                hr = host_info["regs"]
                lines.append(
                    f"  Host GPRs  : RBP=0x{hr['rbp']:016x} RDI=0x{hr['rdi']:016x} "
                    f"RSI=0x{hr['rsi']:016x} RBX=0x{hr['rbx']:016x}"
                )
                lines.append(
                    f"               R9 =0x{hr['r9']:016x} R11=0x{hr['r11']:016x} "
                    f"R12=0x{hr['r12']:016x} R13=0x{hr['r13']:016x}"
                )
            if host_info["modules"]:
                lines.append(f"  Host Mods  : {len(host_info['modules'])}")
                for hm in host_info["modules"]:
                    lines.append(
                        f"    {hm['name']:<24s} 0x{hm['base_va']:012x}..0x{hm['base_va'] + hm['size']:012x} "
                        f"(size=0x{hm['size']:x})"
                    )
        if host_res["host_backtrace"]:
            scan_note = " [stack-scan fallback]" if (bundle.get("host_bt_flags", 0) & 1) else ""
            lines.append(f"  Host Backtrace ({len(host_res['host_backtrace'])} frames){scan_note}:")
            for i, fr in enumerate(host_res["host_backtrace"]):
                disp = fr["sym"]["display"] if fr["sym"] else f"0x{fr['rip']:x}"
                lines.append(f"    #{i:<2d} [{fr['source']:<4s}] fp=0x{fr['fp']:012x} {disp}")

    if regs:
        lines.append("")
        lines.append("--- AArch64 Registers ---")
        lines.append(f"  PC      : {symbolize_va(regs['pc'], mods)}")
        if regs["blk_pc"] and regs["blk_pc"] != regs["pc"]:
            lines.append(f"  BLK_PC  : {symbolize_va(regs['blk_pc'], mods)}")
        lines.append(f"  LR (X30): {symbolize_va(regs['x'][30], mods)}")
        lines.append(f"  FP (X29): 0x{regs['x'][29]:016x}   SP: 0x{regs['sp']:016x}")
        lines.append(
            f"  NZCV=0x{regs['nzcv']:08x} FPCR=0x{regs['fpcr']:08x} FPSR=0x{regs['fpsr']:08x} "
            f"TPIDR=0x{regs['tpidr_el0']:x} TPIDRRO=0x{regs['tpidrro_el0']:x}"
        )
        for row in range(0, 30, 4):
            chunk = []
            for r in range(row, min(row + 4, 30)):
                chunk.append(f"X{r:<2d}=0x{regs['x'][r]:016x}")
            lines.append("  " + "  ".join(chunk))

    if mods:
        lines.append("")
        lines.append(f"--- Loaded Modules ({len(mods)}) ---")
        for m in mods:
            lines.append(
                f"  {m['name']:<16s} 0x{m['base_va']:010x}..0x{m['base_va'] + m['size']:010x} "
                f"(size=0x{m['size']:x} text=0x{m['text_size']:x} ro=0x{m['ro_size']:x} data=0x{m['data_size']:x})"
            )

    if bundle["backtrace"]:
        lines.append("")
        lines.append(f"--- Backtrace ({len(bundle['backtrace'])} frames) ---")
        for i, fr in enumerate(bundle["backtrace"]):
            lines.append(f"  #{i:<2d} fp=0x{fr['fp']:012x} lr={symbolize_va(fr['lr'], mods)}")

    # Disassembly windows
    disasm_json = []
    for cw, wmap in zip(bundle["code_windows"], win_maps):
        lines.append("")
        lines.append(f"--- Disassembly [{cw['kind']}] focus={symbolize_va(cw['focus_va'], mods)} ---")
        win_lines = []
        for idx, va, word in wmap:
            marker = ">>>" if va == cw["focus_va"] else "   "
            asm = disasm_out[idx]
            # Annotate direct B/BL targets
            note = ""
            if (word & 0xFC000000) in (0x14000000, 0x94000000):
                imm26 = word & 0x03FFFFFF
                if imm26 & 0x02000000:
                    imm26 -= 0x04000000
                tgt = (va + imm26 * 4) & 0xFFFFFFFFFFFFFFFF
                note = f"  ; -> {symbolize_va(tgt, mods)}"
            lines.append(f"  {marker} 0x{va:010x}: {word:08x}  {asm}{note}")
            win_lines.append({"va": va, "word": word, "asm": asm})
        disasm_json.append({"kind": cw["kind"], "focus_va": cw["focus_va"], "insns": win_lines})

    # JIT PC trace
    jitp = bundle["jit_pcs"]
    if jitp and (jitp["thread_pcs"] or jitp["cores"]):
        lines.append("")
        lines.append(f"--- Faulting Thread Recent JIT Basic-Block PCs (idx={jitp['thread_write_idx']}, oldest->newest) ---")
        for pc, cnt in collapse_runs(jitp["thread_pcs"]):
            rep = f" x{cnt}" if cnt > 1 else ""
            lines.append(f"  {symbolize_va(pc, mods)}{rep}")
        if jitp["cores"]:
            lines.append("--- Other Cores Recent Dispatch PCs (newest 8/core) ---")
            for cinfo in jitp["cores"]:
                tail = [symbolize_va(p, mods) for p in cinfo["pcs"][-8:]]
                lines.append(f"  core {cinfo['core']} (idx={cinfo['write_idx']}): " + " -> ".join(tail))

    # Notable failing/stub IPCs
    nipc = bundle["notable_ipc"]["entries"]
    if nipc:
        lines.append("")
        lines.append(f"--- Sticky Failing / Stub IPC Calls ({len(nipc)} of {bundle['notable_ipc']['total_seq']}) ---")
        for e in nipc:
            tags = []
            if e["is_stub"]:
                tags.append("STUB")
            if e["is_failed"]:
                tags.append("FAIL")
            tag_s = "[" + ",".join(tags) + "]" if tags else ""
            lines.append(
                f"  #{e['seq']:<5d} p={e['present_count']:<5d} c{e['core_id']} {e['kind']:<7s} "
                f"{e['service_name']:<14s} cmd={e['svc_or_cmd_id']:<5d} h=0x{e['handle_or_obj']:x} "
                f"args=[{e['in_args'][0]:x},{e['in_args'][1]:x},{e['in_args'][2]:x},{e['in_args'][3]:x}] "
                f"-> {format_horizon_result(e['result'])} {tag_s}"
            )

    # Upstream-nx2 cross-reference
    if xref:
        lines.append("")
        lines.append(f"--- Upstream-NX2 Service Cross-Reference ({len(xref)} matched) ---")
        for key, hits in xref.items():
            lines.append(f"  {key}:")
            for hit in hits:
                lines.append(f"    -> {hit['file']}:{hit['line']}  {hit['name']} ({hit['handler']})")

    # Recent SVC + IPC ring tail
    svci = bundle["svc_ipc"]["entries"]
    if svci:
        shown = svci if svc_tail <= 0 else svci[-svc_tail:]
        lines.append("")
        lines.append(
            f"--- Last {len(shown)} of {len(svci)} Buffered SVCs/IPCs (total_seq={bundle['svc_ipc']['total_seq']}) ---"
        )
        for e in shown:
            tags = []
            if e["is_stub"]:
                tags.append("STUB")
            if e["is_failed"]:
                tags.append("FAIL")
            tag_s = " [" + ",".join(tags) + "]" if tags else ""
            if e["kind_id"] == 0:
                sname = HORIZON_SVCS.get(e["svc_or_cmd_id"], f"SVC_0x{e['svc_or_cmd_id']:02x}")
                lines.append(
                    f"  #{e['seq']:<5d} p={e['present_count']:<5d} c{e['core_id']} SVC     "
                    f"0x{e['svc_or_cmd_id']:02x} {sname:<24s} "
                    f"in=[{e['in_args'][0]:x},{e['in_args'][1]:x},{e['in_args'][2]:x},{e['in_args'][3]:x}] "
                    f"-> {format_horizon_result(e['result'])}{tag_s}"
                )
            else:
                lines.append(
                    f"  #{e['seq']:<5d} p={e['present_count']:<5d} c{e['core_id']} {e['kind']:<7s} "
                    f"{e['service_name']:<14s} cmd={e['svc_or_cmd_id']:<5d} h=0x{e['handle_or_obj']:x} "
                    f"in=[{e['in_args'][0]:x},{e['in_args'][1]:x},{e['in_args'][2]:x},{e['in_args'][3]:x}] "
                    f"out=[{e['out_args'][0]:x},{e['out_args'][1]:x}] "
                    f"-> {format_horizon_result(e['result'])}{tag_s}"
                )

    # Memory probes + stack string / code-pointer scan
    probe_summaries = []
    if bundle["mem_probes"]:
        lines.append("")
        lines.append(f"--- Memory Probes ({len(bundle['mem_probes'])}) ---")
        for p in bundle["mem_probes"]:
            raw = p["data"]
            strs = extract_strings(raw)
            code_ptrs = []
            if p["label"] in ("SP", "FP"):
                for off in range(0, len(raw) - 7, 8):
                    val = struct.unpack_from("<Q", raw, off)[0] & 0x0000FFFFFFFFFFFF
                    sym = symbolize_va(val, mods)
                    if "(" in sym:
                        code_ptrs.append({"off": off, "va": val, "sym": sym})
            preview = " ".join(f"{struct.unpack_from('<Q', raw, o)[0]:016x}" for o in range(0, min(len(raw), 64), 8))
            lines.append(f"  [{p['label']:<9s}] base=0x{p['base_va']:x} focus=0x{p['focus_va']:x} len={len(raw)}B")
            if preview:
                lines.append(f"    qwords[0..64]: {preview}")
            for s in strs[:6]:
                lines.append(f"    str +0x{s['off']:x} ({s['enc']}): \"{s['text'][:140]}\"")
            for cp in code_ptrs[:10]:
                lines.append(f"    ptr +0x{cp['off']:x}: {cp['sym']}")
            probe_summaries.append({
                "label": p["label"],
                "base_va": p["base_va"],
                "focus_va": p["focus_va"],
                "byte_len": len(raw),
                "strings": strs,
                "code_ptrs": code_ptrs[:16],
            })

    host_info_json = None
    if host_info is not None:
        host_info_json = dict(host_info)
        host_info_json["elf_path"] = host_res["elf_path"]
        host_info_json["slide"] = host_res["slide"]
        host_info_json["slide_source"] = host_res["slide_source"]
        host_info_json["warnings"] = host_res["warnings"]

    summary = {
        "header": h,
        "pc_sym": symbolize_va(regs.get("pc", 0), mods) if regs else "",
        "lr_sym": symbolize_va(regs["x"][30], mods) if regs else "",
        "modules": mods,
        "backtrace": [{"fp": f["fp"], "lr": f["lr"], "sym": symbolize_va(f["lr"], mods)} for f in bundle["backtrace"]],
        "disassembly": disasm_json,
        "jit_pcs": jitp,
        "notable_ipc": bundle["notable_ipc"],
        "svc_ipc": bundle["svc_ipc"],
        "upstream_xref": xref,
        "mem_probes": probe_summaries,
        "host_info": host_info_json,
        "host_rip_sym": host_res["host_rip_sym"],
        "host_backtrace": host_res["host_backtrace"],
    }
    return "\n".join(lines) + "\n", summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Triage PS5_Mariachii .mcrash CPU/HLE crash auto-bundles")
    ap.add_argument("bundle", help="path to .mcrash file")
    ap.add_argument("--svc-tail", type=int, default=48, help="how many recent SVC/IPC entries to show (0=all 256)")
    ap.add_argument("--all-svcs", action="store_true", help="show all buffered SVC/IPC entries")
    ap.add_argument("--upstream-dir", default="", help="path to upstream-nx2/src/core/hle/service/")
    ap.add_argument("--no-xref", action="store_true", help="skip upstream-nx2 service cross-reference")
    ap.add_argument("--elf", default="", help="path to mariachii-ps5 / llvm-pie.elf / host ELF for host RIP symbolization")
    ap.add_argument("--host-base", default="", help="explicit PIE/ASLR load base override (hex or int, e.g. 0x400000)")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON report")
    args = ap.parse_args(argv)

    data = Path(args.bundle).read_bytes()
    bundle = parse_mcrash(data)
    upstream_dir = None if args.no_xref else (Path(args.upstream_dir) if args.upstream_dir else find_default_upstream_service_dir())
    elf_path = Path(args.elf) if args.elf else find_default_elf(bundle["header"])
    host_base = int(args.host_base, 0) if args.host_base else None
    tail = 0 if args.all_svcs else args.svc_tail
    text, summary = render_report(bundle, tail, upstream_dir, elf_path=elf_path, host_base=host_base)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
