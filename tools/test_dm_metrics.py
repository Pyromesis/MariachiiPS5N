# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import dm_metrics
from dm_metrics import Symbols, diagnose_dm, host_reserve, idle_records, parse_physical, records, timeline_headroom
import hot_lab
import live_watch

TOOLS_DIR = Path(__file__).resolve().parent


LOGICAL = ("mem_acct[30s]: dm_used=13071/13120 MiB (free=49 largest=2 target=12864 budget=12928 over=143 MiB) | "
           "guest=7145(+2 free) tex_slab=1510(+17 free) tex_ded=182 rt=660(+236 free) "
           "rings=766 sparse=408 heap_pw=4 packed_dm=458 untracked=1685 MiB | flex_pack=580 MiB")
PHYSICAL = ("dm_sites: frame=60 unit=16384 total=6400 free=640 largest=128 ranges=3 live=5760 peak=6208 "
            "errors=0 release=48 heap_live=1280 heap_mapped=1600 jit_dm=640 jit_reserved=32768 "
            "sparse_reserved=8192 tex_retired=128 sites 24=2560 40=3200")


class DirectMemoryMetrics(unittest.TestCase):
    def test_timeline_headroom(self):
        rows = [dict(Seq=i, DmFreeBytes=f << 20, DmLargestBytes=e << 20) for i, (f, e) in
                enumerate([(0, 0), (5121, 4), (5120, 2), (5119, 1), (5120, 8), (4500, 3), (4600, 4)], 8)]
        s = timeline_headroom(rows, (9, 14))
        self.assertEqual((6, False, 3), (s["samples"], s["met_every_sample"], s["below_target"]))
        self.assertEqual((2, 13, 4500, 13), (s["longest_below_target"], s["longest_below_start"],
                                         s["min_free_mib"], s["min_free_frame"]))
        self.assertEqual((3, 1), (s["under_4mib_extent"], s["under_2mib_extent"]))
        self.assertTrue(timeline_headroom(rows, (9, 10))["met_every_sample"])
        self.assertEqual(timeline_headroom(rows)["min_free_mib"], 0)
        for missing in ([], rows[:2] + rows[3:], [dict(Seq=1)],
                        [dict(Seq=1, DmFreeBytes=2, DmLargestBytes=3)]):
            with self.assertRaises(ValueError):
                timeline_headroom(missing)
        with self.assertRaises(ValueError):
            timeline_headroom(rows, (10, 9))

    def test_idle_reserve(self):
        entry = ("memory: idle 64k elapsed_s=129 sim_mib=2048 free_kib=1655552 largest_kib=11264 "
                 "target_mib=5120 mapped=42000 parked=43000 protected=264 young=100 poor_fit=12 "
                 "candidates=42624 file_hints=10000 reserve_live=1200 all_packed_dm_kib=1024")
        first, second = idle_records([LOGICAL, "[dev] " + entry, PHYSICAL,
                                     entry.replace("2048", "0").replace("1655552", "5308416")])
        self.assertEqual((1616.75, 11, 2048), (first["free"], first["largest"], first["simulation_reservation"]))
        self.assertEqual((2664, 839.25, 75), (first["candidates"], first["outside_candidates"], first["reserve_live"]))
        self.assertEqual((0, 0), (second["gap"], second["outside_candidates"]))
        with self.assertRaises(ValueError):
            list(idle_records([entry.replace("43000", "43001")]))
        with self.assertRaises(ValueError):
            list(idle_records([entry.replace("1655552", "0")]))
        self.assertEqual([], list(idle_records([LOGICAL, PHYSICAL])))

    def symbols(self):
        # Two E8 calls to an allocator at virtual address 0x100.
        s = Symbols.__new__(Symbols)
        s.anchor, s.release_delta, s.base = 0x100, 48, 0x100
        s.starts = [0x110, 0x120]
        s.symbols = {0x110: (0x120, "ps5p_allocate_direct"), 0x120: (0x130, "radv_ps5_memory_alloc")}
        s.code = bytearray(64)
        for delta in (24, 40):
            struct.pack_into("<Bi", s.code, delta - 5, 0xE8, -delta)
        return s

    def test_legacy_rounding(self):
        row, = records([LOGICAL])
        self.assertEqual(11388, sum(row["logical"].values()))
        self.assertEqual(255, row["reusable_subset"])
        self.assertEqual(-2, row["rounding"])
        self.assertNotIn("committed", row)

    def test_site_attribution(self):
        values = parse_physical(PHYSICAL, self.symbols())
        self.assertEqual({"sdk_direct": 40, "radv": 50}, values["owners"])
        self.assertEqual(5, values["sdk_remainder"])
        self.assertEqual(0, values["kernel_minus_owners"])
        self.assertEqual(0, values["ledger_skew"])
        self.assertEqual(8, values["free_outside_largest"])
        self.assertEqual(512, values["jit_reserved"])
        self.assertEqual(128, values["sparse_reserved"])
        self.assertEqual(5, values["heap_unused"])
        self.assertEqual(2, values["tex_retired"])

    def test_reconciliation(self):
        logical = ("mem_acct[30s]: dm_used=91/100 MiB (free=9 largest=2) | "
                   "guest=0(+0 free) tex_slab=20(+1 free) tex_ded=10 rt=9(+5 free) "
                   "rings=0 sparse=0 heap_pw=0 packed_dm=0 untracked=45 MiB")
        row, = records([logical, PHYSICAL], self.symbols())
        gap = row["untracked_breakdown"]
        self.assertEqual(39, row["logical_occupied"])
        self.assertEqual(1, gap["estimate_minus_kernel"])
        self.assertEqual(5, gap["radv_minus_gpu_pools"])
        self.assertEqual(40, gap["sdk_direct"])
        self.assertEqual(row["log_untracked"], sum(gap.values()))
        self.assertEqual(40, host_reserve(row, False))
        self.assertEqual(45, host_reserve(row, True))
        for field in ("ledger_skew", "owner_errors", "initial_delta"):
            with self.assertRaises(ValueError):
                host_reserve(dict(row, **{field: 1}), False)
        with self.assertRaises(ValueError):
            host_reserve(dict(row, physical_total=40), False)

    def test_sdk_stacks_and_initial_difference(self):
        line = PHYSICAL.replace(" sites", " initial_delta=128 stack_live=128 stack_cached=128 sites")
        values = parse_physical(line, self.symbols())
        self.assertEqual(1, values["sdk_remainder"])
        self.assertEqual(2, values["initial_delta"])
        self.assertEqual(97, values["ledger_peak"])

    def test_mismatched_links(self):
        for bad in (PHYSICAL.replace("release=48", "release=32"), PHYSICAL.replace("24=", "23=")):
            with self.assertRaisesRegex(ValueError, "ELF mismatch"):
                parse_physical(bad, self.symbols())

    def test_hoisted_loop_call(self):
        symbols = self.symbols()
        symbols.code[32:35] = b"\x4c\x8d\x35"  # lea wrapper(%rip), %r14
        struct.pack_into("<i", symbols.code, 35, -39)
        symbols.code[44:47] = b"\x41\xff\xd6"  # call *%r14
        self.assertEqual("radv", symbols.resolve(47))
        symbols.code[46] = 0xD7
        with self.assertRaisesRegex(ValueError, "ELF mismatch"):
            symbols.resolve(47)

    def test_separate_missing_and_extra_data(self):
        row, = records([PHYSICAL.replace("40=3200", "40=3264")])
        self.assertEqual(-1, row["ledger_skew"])
        self.assertEqual(-1, row["kernel_minus_owners"])
        self.assertNotIn("logical", row)
        with self.assertRaises(ValueError):
            parse_physical(PHYSICAL + " 40=64", None)


class LiveProfAndDiagnosisTests(unittest.TestCase):
    SAMPLE_PROF_LINES = [
        "[12.34s] [dev] PROF_LIVE: total=15.80 ms | cs=6.40 ms (14) | mesh_emul=2.50 ms (3) | gfx_pass=6.90 ms (28) | cs_bars=12/30(trk=18) | spans=45/46",
        "[12.34s] PROF_LIVE:   #00   4.10 ms | CS[2] va=0x80012000 grid=(128,1,1)",
        "[12.34s] PROF_LIVE:   #01   2.20 ms | MESH[1] draws=48 1920x1080 va0=0x80034000",
        "[12.34s] PROF_LIVE:   #02   3.50 ms | PASS[7] draws=312 1920x1080 att=4 dOnly=0 mesh=0 fs0=0x80056000",
        "PROF_LIVE f420 parse=3.10 preflight=2.40 pfor=3.20 split=1 dyn=12M copies=345 hits=890 merges=21",
        "PROF_LIVE_PARSE: total=6.20 ms | pb=4(w=18500) macro=2.80(n=1400) ed=2.10(cb=0.60 snap=0.90[420/128KB] match=0.30 rest=0.30) cbi=0.50(w=900 noop=12 bumps=88) qmd=0.20(n=14) wm=0.15(n=6) tic=0.25(n=310) vbs=0.20(95/64KB) | draws=2450(mesh=48) hint=800/120 linear3d=4 sh=20/40 fast_poll=5/18",
        "PROF_LIVE_PARSE_TOP: 0xe01(320:1.45ms) 0xe05(210:0.75ms) 0xe09(90:0.35ms) 0x000(0:0.00ms) 0x000(0:0.00ms) 0x000(0:0.00ms)",
        "PROF_LIVE_CSBAR: elided=18 | frm=2 wfi=1 inv_sh=3 inv_tex=4 sem=2 puller=1 draw=5 copy=1 qmd_dep=3",
        "PROF_LIVE_TEX: total=9.40 ms | rt=1.80(reap=0.90 alloc=0.30 dep=0.20 ev=0.25 const_join=0.15) cbuf=2.30(col=0.70 wrk=1.60[vtx=0.50 dcb=0.40 ro=0.30 lrg=0.20 dp=0.20]) comp=0.60 psync=2.80[mcd=1.90 ssbo=0.60 gwcb=0.30](42/512KB d=8) par=1.10 ser=1.70(draws=320/2400 ssbo=180 tsc=20 buf=15 srt=65 tex=30 dty=10) tail=1.50 | vtx=410(14.5MB) ro=120(<4k=40) lrg=12 def_cb=28 rt_act=34 vol=3 dep=6",
        "PROF_LIVE_TAIL: reloc=0.150 aliases+indirect=0.220 ptr=0.310(48) prep=0.450 snap+flush=0.370 srt_brk=(rt=15 dep=12 cm=10 pr=8 sw=14 ov=6)",
        "PROF_LIVE_COMP: n=18 par=1.10(full=12 part=6) pipe=1.80 ssbo_hit=0.30(14) ssbo_probe=1.40(9) ssbo_res=1.20(5) tex_cache=1.90(24,sp=10) post=0.50 fwait=(2/1/0)",
        "PROF_LIVE_SLOT: fence=2.60 ms rb=1.85 ms (n=24 kb=512 dirty_e=9 dirty_w=4 hash_skip=16/24) gw_ranges=18 bloom_all=1",
        "PROF_LIVE_SLOT: fence=0.40 ms rb=0.00 ms (n=0 kb=0 dirty_e=0 dirty_w=0) gw_ranges=4 bloom_all=0",
        "PROF_LIVE_SLOT: fence=0.35 ms rb=0.00 ms (priority_skip n=7) gw_ranges=5 bloom_all=0",
        "PROF_LIVE_WRITES: buffers=16 kb=1024 discontinuous=3 inactive=2 repeated=4 pages=256 runs=14 cpu=28 units=64 runs=8 cpu=12 aliases=5 meta=(perm0=1 perm3=2 attr=3 s80=4 go=5) rw=(sf=6 pf=3 ar=2 warm=9 watch=11 ovf=1 osc=5 ovl=1 ema=3.4)",
        "PROF_LIVE_OCC f=420: queries=32 qslots=32 nonzero=20 zero=10 fallback=2",
        "PROF_LIVE_SUBMIT: batch=3 sp=41 fence=99 parked=2 draws=820 cs=6 occ=4 sem=3",
    ]

    def test_parse_all_prof_live_families(self):
        parsed = live_watch.parse_prof_live_lines(self.SAMPLE_PROF_LINES)
        self.assertEqual(parsed["matched_count"], len(self.SAMPLE_PROF_LINES))

        pl = parsed["prof_live"][0]
        self.assertAlmostEqual(pl["total_ms"], 15.80)
        self.assertEqual((pl["cs_count"], pl["mesh_emul_count"], pl["gfx_pass_count"]), (14, 3, 28))
        self.assertEqual((pl["cs_bars_emitted"], pl["cs_bars_total"], pl["cs_bars_tracked"]), (12, 30, 18))
        self.assertEqual((pl["spans_recorded"], pl["spans_total"]), (45, 46))
        self.assertEqual(len(pl["offenders"]), 3)
        self.assertEqual(pl["offenders"][0]["kind"], "CS")
        self.assertEqual(pl["offenders"][0]["va"], "0x80012000")
        self.assertEqual(pl["offenders"][1]["kind"], "MESH")
        self.assertEqual(pl["offenders"][2]["kind"], "PASS")
        self.assertEqual(pl["offenders"][2]["fs0"], "0x80056000")

        plf = parsed["prof_live_frame"][0]
        self.assertEqual((plf["frame"], plf["dyn_mib"], plf["merges"]), (420, 12, 21))

        pr = parsed["parse"][0]
        self.assertAlmostEqual(pr["total_ms"], 6.20)
        self.assertEqual((pr["pb_calls"], pr["pb_words"], pr["cbi_bumps"]), (4, 18500, 88))
        self.assertEqual((pr["draws"], pr["mesh_draws"], pr["hint_hits"], pr["hint_misses"]), (2450, 48, 800, 120))
        self.assertEqual(parsed["parse_top"][0]["macros"][0], {"macro": "0xe01", "count": 320, "ms": 1.45})
        self.assertEqual(parsed["csbar"][0]["elided"], 18)
        self.assertEqual(parsed["csbar"][0]["qmd_dep"], 3)

        tx = parsed["tex"][0]
        self.assertAlmostEqual(tx["mcd_ms"], 1.90)
        self.assertAlmostEqual(tx["ser_ms"], 1.70)
        self.assertEqual((tx["ser_draws"], tx["total_draws"], tx["ser_ssbo"], tx["ser_srt"]), (320, 2400, 180, 65))
        self.assertEqual((tx["vtx_cnt"], tx["ro_lt4k"], tx["rt_act"]), (410, 40, 34))

        tl = parsed["tail"][0]
        self.assertAlmostEqual(tl["snap_flush_ms"], 0.370)
        self.assertEqual(tl["srt_brk"], {"rt": 15, "dep": 12, "cm": 10, "pr": 8, "sw": 14, "ov": 6})

        cp = parsed["comp"][0]
        self.assertEqual((cp["n"], cp["tex_cache_n"], cp["tex_sparse_n"]), (18, 24, 10))
        self.assertEqual(cp["fwait"], [2, 1, 0])

        self.assertEqual(len(parsed["slot"]), 3)
        self.assertEqual((parsed["slot"][0]["hash_skip_done"], parsed["slot"][0]["bloom_all"]), (16, 1))
        self.assertEqual((parsed["slot"][1]["n"], parsed["slot"][1]["priority_skip"]), (0, False))
        self.assertEqual((parsed["slot"][2]["n"], parsed["slot"][2]["priority_skip"]), (7, True))

        wr = parsed["writes"][0]
        self.assertEqual((wr["runs"], wr["cpu"], wr["unit_runs"], wr["unit_cpu"]), (14, 28, 8, 12))
        self.assertEqual((wr["rw"]["ovf"], wr["rw"]["osc"], wr["rw"]["ovl"]), (1, 5, 1))
        self.assertAlmostEqual(wr["rw"]["ema_ms"], 3.4)

        self.assertEqual((parsed["occ"][0]["frame"], parsed["occ"][0]["fallback"]), (420, 2))
        self.assertEqual((parsed["submit"][0]["parked"], parsed["submit"][0]["draws"]), (2, 820))

    def test_bottleneck_diagnosis_cases(self):
        # 1. CPU parse-bound
        r_parse = live_watch.parse_prof_live_lines([self.SAMPLE_PROF_LINES[5], self.SAMPLE_PROF_LINES[6]])
        d_parse = live_watch.diagnose_live_bottlenecks(r_parse)
        self.assertEqual(d_parse["top_bottleneck"]["id"], "stage1_parse")
        self.assertEqual(d_parse["top_bottleneck"]["severity"], "high")
        self.assertIn("0xe01", d_parse["top_bottleneck"]["evidence"])

        # 2. Resolve / mcd-bound + serial fallback
        r_tex = live_watch.parse_prof_live_lines([self.SAMPLE_PROF_LINES[8], self.SAMPLE_PROF_LINES[9]])
        d_tex = live_watch.diagnose_live_bottlenecks(r_tex)
        ids_tex = [b["id"] for b in d_tex["bottlenecks"]]
        self.assertEqual(ids_tex[0], "tex_mcd_psync")
        self.assertIn("tex_serial_fallback", ids_tex)
        self.assertIn("readback_parallel=1", d_tex["top_bottleneck"]["knobs"])

        # 3. Compute / tex-cache-bound
        r_comp = live_watch.parse_prof_live_lines([self.SAMPLE_PROF_LINES[10]])
        d_comp = live_watch.diagnose_live_bottlenecks(r_comp)
        ids_comp = [b["id"] for b in d_comp["bottlenecks"]]
        self.assertIn("comp_tex_cache", ids_comp)
        self.assertIn("comp_ssbo_resolve", ids_comp)
        self.assertIn("comp_pipeline", ids_comp)

        # 4. Write-watch overflow / oscillation thrash
        r_wr = live_watch.parse_prof_live_lines([self.SAMPLE_PROF_LINES[14], self.SAMPLE_PROF_LINES[11]])
        d_wr = live_watch.diagnose_live_bottlenecks(r_wr)
        self.assertEqual(d_wr["top_bottleneck"]["id"], "writes_watcher_overflow")
        self.assertEqual(d_wr["top_bottleneck"]["severity"], "critical")
        self.assertIn("writes_rw_oscillation", [b["id"] for b in d_wr["bottlenecks"]])

        # 5. Combined with DM/VRAM pressure
        dm_rows = list(records([LOGICAL, PHYSICAL], DirectMemoryMetrics.symbols(self)))
        r_all = live_watch.parse_prof_live_lines(self.SAMPLE_PROF_LINES)
        d_all = live_watch.diagnose_live_bottlenecks(r_all, dm_metrics=dm_rows)
        self.assertTrue(d_all["summary"]["dm_evaluated"])
        self.assertIn("dm_pressure_critical", [b["id"] for b in d_all["bottlenecks"]])

    def test_dm_diagnose_and_cli(self):
        dm_rows = list(records([LOGICAL, PHYSICAL], DirectMemoryMetrics.symbols(self)))
        diag = diagnose_dm(dm_rows)
        self.assertEqual(diag["status"], "critical")
        ids = [b["id"] for b in diag["bottlenecks"]]
        self.assertIn("dm_pressure_critical", ids)
        self.assertIn("dm_fragmentation", ids)
        self.assertIn("dm_untracked_delta", ids)

        # Realistic Fat/Slim fragmented + retired-backlog sample
        fat_diag = diagnose_dm({
            "physical_total": 11072,
            "physical_free": 1200,
            "physical_largest": 48,
            "free_ranges": 42,
            "tex_retired": 192,
            "reusable_subset": 320,
        })
        fat_ids = [b["id"] for b in fat_diag["bottlenecks"]]
        self.assertIn("dm_pressure_high", fat_ids)
        self.assertIn("dm_fragmentation", fat_ids)
        self.assertIn("dm_tex_rt_backlog", fat_ids)

        # Check heap_unused flagging
        heap_diag = diagnose_dm({"physical_free": 3000, "physical_largest": 2500, "heap_unused": 300, "heap_mapped": 800})
        self.assertEqual(heap_diag["bottlenecks"][0]["id"], "dm_heap_unused")

        # Check healthy Fat/Slim sample produces zero bottlenecks
        healthy = diagnose_dm({"physical_free": 3500, "physical_largest": 3000, "physical_total": 11072,
                               "tex_retired": 16, "heap_unused": 16, "heap_mapped": 512, "log_untracked": 64})
        self.assertEqual(healthy["status"], "healthy")
        self.assertEqual(healthy["bottlenecks"], [])

        # Multi-row regression: tex_retired / heap_unused / log_untracked peak on a non-min-free row
        multi_diag = diagnose_dm([
            {"physical_free": 1400, "physical_largest": 1200, "physical_total": 11072,
             "tex_retired": 8, "heap_unused": 4, "log_untracked": 32},
            {"physical_free": 3200, "physical_largest": 2800, "physical_total": 11072,
             "tex_retired": 192, "heap_unused": 256, "log_untracked": 768},
        ])
        multi_ids = [b["id"] for b in multi_diag["bottlenecks"]]
        self.assertIn("dm_pressure_high", multi_ids)
        self.assertIn("dm_tex_rt_backlog", multi_ids)
        self.assertIn("dm_heap_unused", multi_ids)
        self.assertIn("dm_untracked_delta", multi_ids)

        # CLI --diagnose smoke test
        with tempfile.NamedTemporaryFile("w", suffix=".klog", delete=False) as tf:
            tf.write(LOGICAL + "\n" + PHYSICAL + "\n")
            log_path = tf.name
        try:
            res = subprocess.run(
                [sys.executable, "-B", str(TOOLS_DIR / "dm_metrics.py"), log_path, "--diagnose"],
                capture_output=True, text=True, check=True,
            )
            payload = json.loads(res.stdout)
            self.assertIn("samples", payload)
            self.assertIn("snapshot_statistics", payload)
            self.assertIn("bottlenecks", payload)
            self.assertTrue(len(payload["bottlenecks"]) >= 2)
        finally:
            os.unlink(log_path)

    def test_hot_lab_eight_slots_and_diagnosis(self):
        self.assertEqual(len(hot_lab.HOT_SLOT_NAMES), 8)
        self.assertEqual(hot_lab._canonical_slot_name("6"), "shader_policy")
        self.assertEqual(hot_lab._canonical_slot_name("7"), "resolve_policy")
        self.assertEqual(hot_lab._canonical_slot_name("ShaderPolicy"), "shader_policy")
        self.assertEqual(hot_lab._canonical_slot_name("ResolvePolicy"), "resolve_policy")

        cold_rep = {
            "dm_free_mib": 900,
            "vram_mib": 3100,
            "compile_stall_ms": 220.0,
            "sass_gfx_ms": 40.0,
            "sass_gfx_n": 12,
            "gpl_vs_ms": 50.0,
            "gpl_fs_ms": 90.0,
            "aco_cs_ms": 30.0,
            "aco_mesh_ms": 10.0,
            "async_deferred_draws": 15,
        }
        cdiag = hot_lab.diagnose_hot_report(cold_rep, log_text="\n".join(self.SAMPLE_PROF_LINES[:9]))
        c_ids = [b["id"] for b in cdiag["bottlenecks"]]
        self.assertIn("cold_compile_stall", c_ids)
        self.assertIn("tex_mcd_psync", c_ids)
        self.assertIn("dm_pressure_high", c_ids)
        for sev_key, sev_val in (("critical_count", "critical"), ("high_count", "high"), ("medium_count", "medium")):
            self.assertEqual(
                cdiag["summary"][sev_key],
                sum(1 for b in cdiag["bottlenecks"] if b["severity"] == sev_val),
            )

        ab_diag = hot_lab.diagnose_ab_phases(
            {"parse_ms": 1.5, "tex_ms": 1.8, "gpu_busy_ms": 8.0, "dm_free_mib": 3200},
            {"parse_ms": 4.2, "tex_ms": 5.1, "gpu_busy_ms": 12.8, "dm_free_mib": 1400, "rec_ms": 2.1},
        )
        ab_ids = [b["id"] for b in ab_diag["bottlenecks"]]
        self.assertIn("ab_stage1_parse", ab_ids)
        self.assertIn("ab_tex_resolve", ab_ids)
        self.assertIn("ab_gpu_budget", ab_ids)
        for sev_key, sev_val in (("critical_count", "critical"), ("high_count", "high"), ("medium_count", "medium")):
            self.assertEqual(
                ab_diag["summary"][sev_key],
                sum(1 for b in ab_diag["bottlenecks"] if b["severity"] == sev_val),
            )

    def test_live_watch_no_numpy_pil_and_cli_diagnose(self):
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as tf:
            tf.write("\n".join(self.SAMPLE_PROF_LINES) + "\n" + LOGICAL + "\n" + PHYSICAL + "\n")
            log_path = tf.name
        try:
            # Verify live_watch and hot_lab import & diagnose cleanly with numpy and PIL blocked.
            probe = (
                "import json, sys; "
                "sys.modules['numpy'] = None; sys.modules['PIL'] = None; "
                "import live_watch, hot_lab; "
                "recs = live_watch.parse_prof_live_lines(open(sys.argv[1]).read()); "
                "diag = live_watch.diagnose_live_bottlenecks(recs); "
                "assert diag['top_bottleneck'] is not None; "
                "print(json.dumps({'matched': recs['matched_count'], 'top': diag['top_bottleneck']['id']}))"
            )
            r_no_dep = subprocess.run(
                [sys.executable, "-B", "-c", probe, log_path],
                cwd=str(TOOLS_DIR), capture_output=True, text=True, check=True,
            )
            info = json.loads(r_no_dep.stdout)
            self.assertEqual(info["matched"], len(self.SAMPLE_PROF_LINES))

            # CLI smoke test for live_watch.py diagnose --log ... --json
            r_lw = subprocess.run(
                [sys.executable, "-B", str(TOOLS_DIR / "live_watch.py"), "diagnose", "--log", log_path, "--json"],
                capture_output=True, text=True, check=True,
            )
            lw_json = json.loads(r_lw.stdout)
            self.assertEqual(lw_json["matched_lines"], len(self.SAMPLE_PROF_LINES))
            self.assertGreaterEqual(len(lw_json["bottlenecks"]), 5)
            self.assertIn("latest", lw_json)

            # CLI smoke test for hot_lab.py diagnose --log ... --json
            r_hl = subprocess.run(
                [sys.executable, "-B", str(TOOLS_DIR / "hot_lab.py"), "diagnose", "--log", log_path, "--json"],
                capture_output=True, text=True, check=True,
            )
            hl_json = json.loads(r_hl.stdout)
            self.assertEqual(hl_json["matched_lines"], len(self.SAMPLE_PROF_LINES))
            self.assertEqual(hl_json["top_bottleneck"]["id"], lw_json["top_bottleneck"]["id"])
        finally:
            os.unlink(log_path)


if __name__ == "__main__":
    unittest.main()
