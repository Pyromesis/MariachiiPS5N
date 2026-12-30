#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Unit test for tools/mcrash_triage.py (< 2 s)."""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _pack_section(tag: bytes, payload: bytes) -> bytes:
    return struct.pack("<4sI", tag, len(payload)) + payload


def _build_synthetic_ps5_mcrash(
    *,
    host_rip: int,
    host_info: dict | None = None,
    host_mods: list[tuple[str, int, int]] | None = None,
    host_bt: list[tuple[int, int, int]] | None = None,
) -> bytes:
    hdr_struct = struct.Struct("<8sIIIIQQQIIIIIIIIQQQIIQQ24s24s")
    host_info_struct = struct.Struct("<IIQQQQIIII8Q64s")
    host_mod_struct = struct.Struct("<64sQQ")
    hbt_hdr_struct = struct.Struct("<II")
    hbt_frame_struct = struct.Struct("<QQII")

    sections: list[bytes] = []
    if host_info is not None:
        mods = host_mods or []
        flags = 0
        if host_info.get("anchor_runtime_va", 0):
            flags |= 1
        if host_info.get("hot_rx_base", 0):
            flags |= 2
        if host_info.get("has_regs", True):
            flags |= 4
        hi_bytes = host_info_struct.pack(
            1,
            flags,
            host_info.get("image_base", 0),
            host_info.get("image_end", 0),
            host_info.get("anchor_runtime_va", 0),
            host_info.get("hot_rx_base", 0),
            host_info.get("hot_slot", 0),
            host_info.get("hot_gen", 0),
            host_info.get("hot_offset", 0),
            len(mods),
            host_info.get("rbp", 0),
            0, 0, 0, 0, 0, 0, 0,
            host_info.get("anchor_symbol", "mariachii_mcrash_host_anchor").encode("utf-8")[:63],
        )
        for mname, mbase, msz in mods:
            hi_bytes += host_mod_struct.pack(mname.encode("utf-8")[:63], mbase, msz)
        sections.append(_pack_section(b"HOST", hi_bytes))

    if host_bt is not None:
        hb_bytes = hbt_hdr_struct.pack(len(host_bt), 0)
        for fp, rip, src in host_bt:
            hb_bytes += hbt_frame_struct.pack(fp, rip, src, 0)
        sections.append(_pack_section(b"HBT6", hb_bytes))

    hdr = hdr_struct.pack(
        b"MCRSH001",
        1,
        hdr_struct.size,
        len(sections),
        0,          # flags: jit=0, host_build=0 (PS5)
        0x0100ABCD00003000,
        123456789,
        120,
        3000,
        1500,
        0,
        100,
        1,          # SigSegv
        11,
        0,
        0x1001,
        0,
        host_rip,
        1,
        0,
        0,
        0,
        0,
        b"unit",
        b"PS5-dev",
    )
    return hdr + b"".join(sections)


def _lookup_sym_va(elf_path: Path, sym_name: str) -> int:
    nm = shutil.which("llvm-nm") or shutil.which("nm")
    assert nm, "need llvm-nm or nm for synthetic PIE test"
    proc = subprocess.run([nm, "--defined-only", str(elf_path)], capture_output=True, text=True, check=True)
    for ln in proc.stdout.splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[-1] == sym_name:
            return int(parts[0], 16)
    raise AssertionError(f"symbol {sym_name} not found in {elf_path}")


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: test_mcrash_triage.py <mariachii-mcrash-test-bin>", file=sys.stderr)
        return 2

    emitter_bin = Path(sys.argv[1])
    triage_py = Path(__file__).resolve().parent / "mcrash_triage.py"
    repo_root = Path(__file__).resolve().parent.parent

    with tempfile.TemporaryDirectory(prefix="mariachii_mcrash_triage_") as td:
        td_path = Path(td)
        bundle = td_path / "sample.mcrash"

        # 1. Emit real binary MCRSH001 bundle via C++ platform/mcrash.cpp (legacy-compatible, no HOST/HBT6).
        subprocess.run([str(emitter_bin), "--emit", str(bundle)], check=True)
        assert bundle.is_file() and bundle.stat().st_size > 2048

        # 2. Build a small mock upstream service tree so cross-reference is deterministic
        #    in standalone source archives without an external reference tree.
        mock_svc_dir = td_path / "upstream" / "src" / "core" / "hle" / "service" / "acc"
        mock_svc_dir.mkdir(parents=True)
        (mock_svc_dir / "acc.cpp").write_text(
            '// mock "acc:u0"\n'
            'static constexpr FunctionInfo functions[] = {\n'
            '    {0, &ACC_U0::GetUserCount, "GetUserCount"},\n'
            '};\n',
            encoding="utf-8",
        )
        svc_root = td_path / "upstream" / "src" / "core" / "hle" / "service"

        # 3. Run text mode + verify < 1.5 s latency and key diagnostics.
        t0 = time.monotonic()
        res_txt = subprocess.run(
            [sys.executable, "-B", str(triage_py), str(bundle), "--upstream-dir", str(svc_root)],
            capture_output=True,
            text=True,
            check=True,
        )
        dt_s = time.monotonic() - t0
        txt = res_txt.stdout
        assert dt_s < 1.5, f"triage took too long: {dt_s:.3f}s"
        assert "FatalSvcBreak" in txt
        assert "PS5 FAT/SLIM (-2048 MiB, 145%)" in txt
        assert "2162-0001" in txt
        assert "main+0x100" in txt
        assert "sdk+0x200" in txt
        assert "FATAL: unimplemented service cmd 999" in txt
        assert "AbortWideMarkerOK" in txt
        assert "acc:u0" in txt and "STUB" in txt
        assert "GetUserCount" in txt, f"expected upstream xref hit in:\n{txt}"

        # 4. Run JSON mode and validate structured output + backwards-compatible HOST=None.
        res_json = subprocess.run(
            [sys.executable, "-B", str(triage_py), str(bundle), "--upstream-dir", str(svc_root), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        obj = json.loads(res_json.stdout)
        assert obj["header"]["present_count"] == 4242
        assert obj["header"]["fault_kind"] == "FatalSvcBreak"
        assert "main+0x100" in obj["pc_sym"]
        assert "sdk+0x200" in obj["lr_sym"]
        assert len(obj["svc_ipc"]["entries"]) == 256
        assert len(obj["notable_ipc"]["entries"]) == 1
        assert "acc:u0#0" in obj["upstream_xref"]
        assert obj["upstream_xref"]["acc:u0#0"][0]["name"] == "GetUserCount"
        assert obj["host_info"] is None
        assert obj["host_backtrace"] == []

        # 5. If MARIACHII_UPSTREAM_REF is set and present, verify env-configured xref works too.
        env_ref = os.environ.get("MARIACHII_UPSTREAM_REF", "")
        real_upstream = (Path(env_ref) / "src" / "core" / "hle" / "service") if env_ref else None
        if real_upstream is not None and real_upstream.is_dir():
            res_real = subprocess.run(
                [sys.executable, "-B", str(triage_py), str(bundle), "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            robj = json.loads(res_real.stdout)
            assert "acc:u0#0" in robj["upstream_xref"], "expected live upstream xref match for acc:u0#0"

        # 6. Live-slide symbolization of a jit=0 host crash bundle emitted by mariachii-mcrash-test.
        host_bundle = td_path / "host_sig.mcrash"
        subprocess.run([str(emitter_bin), "--emit-host", str(host_bundle)], check=True)

        # Without --elf, host_build=1 must NOT auto-discover any PS5 ELF!
        res_host_noelf = subprocess.run(
            [sys.executable, "-B", str(triage_py), str(host_bundle), "--no-xref", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        hno = json.loads(res_host_noelf.stdout)
        assert hno["host_info"] is not None
        assert hno["host_info"]["elf_path"] == ""
        assert hno["host_rip_sym"]["kind"] in ("raw", "elf_offset")
        assert hno["host_rip_sym"]["symbol"] == ""

        # With --elf emitter_bin, anchor slide resolves fault site + inner/outer RBP chain!
        res_host_sym = subprocess.run(
            [sys.executable, "-B", str(triage_py), str(host_bundle), "--elf", str(emitter_bin), "--no-xref", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        hs = json.loads(res_host_sym.stdout)
        assert hs["host_info"]["slide_source"] == "anchor"
        assert "mcrash_test_host_fault_site" in hs["host_rip_sym"]["symbol"], hs["host_rip_sym"]
        bt_syms = [f["sym"]["symbol"] for f in hs["host_backtrace"] if f.get("sym")]
        assert any("mcrash_test_host_inner" in s for s in bt_syms), bt_syms
        assert any("mcrash_test_host_outer" in s for s in bt_syms), bt_syms

        # 7. Deterministic synthetic PS5 PIE (base 0x400000) ELF + RADV/Mesa + PRX + HotLoader tests.
        cc = shutil.which("clang") or shutil.which("gcc")
        assert cc, "need clang or gcc to build synthetic PIE test ELF"
        synth_c = td_path / "radv_synth.c"
        synth_elf = td_path / "synth_ps5_pie.elf"
        synth_c.write_text(
            'void mariachii_mcrash_host_anchor(void) { __asm__ volatile("" ::: "memory"); }\n'
            '__attribute__((noinline)) int radv_nir_lower_descriptors(int x) {\n'
            '    volatile int v = x + 7;\n'
            '    return v;\n'
            '}\n'
            'int main(void) { mariachii_mcrash_host_anchor(); return radv_nir_lower_descriptors(1); }\n',
            encoding="utf-8",
        )
        subprocess.run(
            [cc, "-fPIE", "-pie", "-g", "-O0", str(synth_c), "-o", str(synth_elf)],
            check=True,
        )
        anchor_off = _lookup_sym_va(synth_elf, "mariachii_mcrash_host_anchor")
        radv_off = _lookup_sym_va(synth_elf, "radv_nir_lower_descriptors")
        pie_base = 0x400000

        # 7a. Legacy MCRSH001 (no HOST/HBT6) with host_build=0 and host_rip at 0x400000 + radv_off
        ps5_legacy_bundle = td_path / "ps5_legacy.mcrash"
        ps5_legacy_bundle.write_bytes(_build_synthetic_ps5_mcrash(host_rip=pie_base + radv_off + 4))
        res_ps5_leg = subprocess.run(
            [sys.executable, "-B", str(triage_py), str(ps5_legacy_bundle), "--elf", str(synth_elf), "--no-xref", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        leg_obj = json.loads(res_ps5_leg.stdout)
        assert leg_obj["host_info"] is None
        assert leg_obj["host_rip_sym"]["elf_offset"] == radv_off + 4
        assert "radv_nir_lower_descriptors" in leg_obj["host_rip_sym"]["symbol"]
        assert leg_obj["host_rip_sym"]["is_radv"] is True

        # 7b. Full HOST + HBT6 with PS5 anchor + PRX module (libc.prx) formatting
        ps5_host_bundle = td_path / "ps5_host.mcrash"
        ps5_host_bundle.write_bytes(_build_synthetic_ps5_mcrash(
            host_rip=pie_base + radv_off + 4,
            host_info={
                "image_base": pie_base,
                "image_end": pie_base + 0x100000,
                "anchor_runtime_va": pie_base + anchor_off,
                "rbp": 0x700000100,
            },
            host_mods=[("libc.prx", 0x800000000, 0x200000)],
            host_bt=[
                (0x700000100, pie_base + radv_off + 4, 0),
                (0x700000100, 0x800001234, 1),
            ],
        ))
        res_ps5_txt = subprocess.run(
            [sys.executable, "-B", str(triage_py), str(ps5_host_bundle), "--elf", str(synth_elf), "--no-xref"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "[RADV/Mesa]" in res_ps5_txt.stdout
        assert "libc.prx+0x1234" in res_ps5_txt.stdout
        assert "radv_nir_lower_descriptors" in res_ps5_txt.stdout

        # 7c. HotLoader RX slab host_rip formatting + exact HotSlotName alignment (0..7)
        import importlib.util
        spec = importlib.util.spec_from_file_location("mcrash_triage", str(triage_py))
        assert spec and spec.loader
        mt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mt)
        expected_slots = {
            0: "sync_policy",
            1: "stage1_prep",
            2: "stage2_sched",
            3: "residency_policy",
            4: "hle_service_hook",
            5: "jit_tier2_emit",
            6: "shader_policy",
            7: "resolve_policy",
        }
        assert mt.HOT_SLOT_NAMES == expected_slots, mt.HOT_SLOT_NAMES

        ps5_hot_bundle = td_path / "ps5_hot.mcrash"
        ps5_hot_bundle.write_bytes(_build_synthetic_ps5_mcrash(
            host_rip=0x900000040,
            host_info={
                "image_base": pie_base,
                "image_end": pie_base + 0x100000,
                "anchor_runtime_va": pie_base + anchor_off,
                "hot_rx_base": 0x900000000,
                "hot_slot": 2,
                "hot_gen": 3,
                "hot_offset": 0x40,
            },
        ))
        res_hot = subprocess.run(
            [sys.executable, "-B", str(triage_py), str(ps5_hot_bundle), "--elf", str(synth_elf), "--no-xref", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        hot_obj = json.loads(res_hot.stdout)
        assert hot_obj["host_rip_sym"]["display"] == "hot:2+0x40 (gen=3)", hot_obj["host_rip_sym"]
        assert hot_obj["host_rip_sym"]["slot_name"] == "stage2_sched", hot_obj["host_rip_sym"]
        res_hot_txt = subprocess.run(
            [sys.executable, "-B", str(triage_py), str(ps5_hot_bundle), "--elf", str(synth_elf), "--no-xref"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "HotLoader  : slot=stage2_sched(2)" in res_hot_txt.stdout, res_hot_txt.stdout

        # 8. Optional real-ELF verification if local build/ps5-pgo-use/bin/mariachii-ps5 exists.
        real_ps5_elf = repo_root / "build" / "ps5-pgo-use" / "bin" / "mariachii-ps5"
        if real_ps5_elf.is_file():
            nm_out = subprocess.run(
                ["nm", "-n", str(real_ps5_elf)],
                capture_output=True,
                text=True,
                check=False,
            )
            radv_addr = None
            for ln in nm_out.stdout.splitlines():
                parts = ln.split()
                if len(parts) >= 3 and parts[2] == "radv_nir_lower_descriptors":
                    try:
                        radv_addr = int(parts[0], 16)
                    except ValueError:
                        radv_addr = None
                    break
            if radv_addr is not None:
                probe_off = radv_addr + 0x10
                real_bundle = td_path / "ps5_real_elf.mcrash"
                real_bundle.write_bytes(_build_synthetic_ps5_mcrash(host_rip=0x400000 + probe_off))
                res_real_elf = subprocess.run(
                    [sys.executable, "-B", str(triage_py), str(real_bundle), "--no-xref", "--json"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                re_obj = json.loads(res_real_elf.stdout)
                assert re_obj["host_rip_sym"]["elf_offset"] == probe_off, re_obj["host_rip_sym"]
                assert "radv_nir_lower_descriptors" in re_obj["host_rip_sym"]["symbol"], re_obj["host_rip_sym"]
                assert re_obj["host_rip_sym"]["is_radv"] is True, re_obj["host_rip_sym"]

        print(f"test_mcrash_triage: PASS ({dt_s * 1000:.1f} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
