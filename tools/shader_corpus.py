#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Layer 1B wrapper for the private SM86/SM53 shader corpus sweep tool."""
import argparse
import datetime
import ftplib
import json
import os
import shutil
import subprocess
import sys

if __package__:
    from . import ps5_lock
    from . import qa_provenance
else:
    import ps5_lock
    import qa_provenance

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_QA_DIR = os.environ.get("MARIACHII_QA_DIR", os.path.expanduser("~/.local/share/mariachii-qa"))
DEFAULT_CORPUS_DIR = os.path.join(DEFAULT_QA_DIR, "shader_corpus")
DEFAULT_BANK_DIR = os.path.join(DEFAULT_QA_DIR, "mframe_bank")
DEFAULT_BIN = os.environ.get(
    "MARIACHII_SHADER_SWEEP_BIN",
    os.path.join(REPO_ROOT, "build-host", "mariachii-shader-sweep"),
)
DEFAULT_ACO_BIN = os.environ.get(
    "MARIACHII_ACO_CHECK_BIN",
    os.path.join(REPO_ROOT, "build-host", "mariachii-aco-check"),
)

DEFAULT_VK_ENV = {
    "VK_LOADER_LAYERS_DISABLE": "VK_LAYER_DUAL3080_offload",
    "MESA_VK_DEVICE_SELECT": "pci:0000:2e:00.0",
    "VK_INSTANCE_LAYERS": "VK_LAYER_KHRONOS_validation",
}

REMOTE_CACHE_DIR = "/data/mariachii/spirv_cache"
REMOTE_CACHE_FILES = ("sw2_spirv_v6.bin", "sw2_spirv_v6.idx")


def ensure_corpus_layout(corpus_dir):
    for sub in ("blobs", "ps5_cache", "reports"):
        os.makedirs(os.path.join(corpus_dir, sub), exist_ok=True)
    idx_path = os.path.join(corpus_dir, "index.json")
    if not os.path.exists(idx_path):
        data = {
            "version": 1,
            "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "shader_count": 0,
            "stage_counts": {},
            "origins": [],
            "entries": [],
        }
        with open(idx_path, "w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=2)
            fp.write("\n")


def build_vk_env(base_env=None):
    env = dict(os.environ if base_env is None else base_env)
    for k, v in DEFAULT_VK_ENV.items():
        env.setdefault(k, v)
    return env


def run_sweep_bin(args, use_vk_env=False):
    env = build_vk_env() if use_vk_env else None
    proc = subprocess.run(args, env=env, check=False)
    return proc.returncode


def check_binary(bin_path):
    if not (os.path.isfile(bin_path) and os.access(bin_path, os.X_OK)):
        print(f"error: shader sweep binary not found or not executable: {bin_path}", file=sys.stderr)
        return False
    return True


def cmd_init(args):
    ensure_corpus_layout(args.corpus)
    print(f"Initialized shader corpus at {args.corpus}")
    return 0


def cmd_harvest_mframe(args):
    if not check_binary(args.bin):
        return 2
    if not os.path.isfile(args.mframe):
        print(f"error: .mframe file not found: {args.mframe}", file=sys.stderr)
        return 2
    ensure_corpus_layout(args.corpus)
    cmd = [args.bin, "--harvest-mframe", args.mframe, "--corpus", args.corpus]
    if args.origin:
        cmd.extend(["--origin", args.origin])
    return run_sweep_bin(cmd)


def discover_mframes(bank_dir):
    found = []
    for root, _dirs, files in os.walk(bank_dir):
        for name in files:
            if name.endswith((".mframe", ".mseq")):
                found.append(os.path.join(root, name))
    found.sort()
    return found


def cmd_harvest(args):
    if not args.from_bank:
        print("error: specify --from-bank (or use harvest-mframe <path.mframe>)", file=sys.stderr)
        return 2
    if not check_binary(args.bin):
        return 2
    if not os.path.isdir(args.bank):
        print(f"error: frame bank directory not found: {args.bank}", file=sys.stderr)
        return 2
    ensure_corpus_layout(args.corpus)
    mframes = discover_mframes(args.bank)
    if not mframes:
        print(f"No .mframe files found under {args.bank}")
        return 0
    failures = 0
    for mf in mframes:
        rel = os.path.relpath(mf, args.bank)
        origin = f"{args.origin}:{rel}" if args.origin else rel
        cmd = [args.bin, "--harvest-mframe", mf, "--corpus", args.corpus, "--origin", origin]
        rc = run_sweep_bin(cmd)
        if rc != 0:
            failures += 1
            print(f"warning: harvest failed (rc={rc}) for {mf}", file=sys.stderr)
    print(f"Harvested {len(mframes) - failures}/{len(mframes)} .mframe captures from {args.bank}")
    return 0 if failures == 0 else 1


@ps5_lock.session("harvest PS5 shader cache")
def pull_ps5_cache_files(host, port, dest_dir, timeout=30):
    os.makedirs(dest_dir, exist_ok=True)
    ftp = ftplib.FTP()
    try:
        ftp.connect(host, port, timeout=timeout)
        ftp.login()
        pulled = []
        # Always use exact-path RETR; PS5 FTP rejects NLST with 502.
        for fname in REMOTE_CACHE_FILES:
            remote_path = f"{REMOTE_CACHE_DIR}/{fname}"
            local_path = os.path.join(dest_dir, fname)
            tmp_path = local_path + ".tmp"
            with open(tmp_path, "wb") as fp:
                ftp.retrbinary(f"RETR {remote_path}", fp.write)
            os.replace(tmp_path, local_path)
            pulled.append(local_path)
        return pulled
    finally:
        try:
            ftp.quit()
        except Exception:
            try:
                ftp.close()
            except Exception:
                pass


def cmd_harvest_ps5_cache(args):
    if not check_binary(args.bin):
        return 2
    ensure_corpus_layout(args.corpus)
    aco_base_path = os.path.join(args.corpus, "aco_baseline.json")
    if os.path.isfile(aco_base_path):
        with open(aco_base_path, "r", encoding="utf-8") as fp:
            abase = json.load(fp)
        print(
            f"  aco_baseline: total={abase.get('total', 0)} "
            f"aco_fail={abase.get('aco_fail', 0)} "
            f"hazard_fail={abase.get('hazard_fail', 0)} "
            f"max_vgprs={abase.get('max_vgprs', 0)} "
            f"max_scratch={abase.get('max_scratch_bytes', 0)}"
        )
    else:
        print("  aco_baseline: none")
    cache_dir = os.path.join(args.corpus, "ps5_cache")
    if not args.host:
        if __package__:
            from .hot_lab import DEFAULT_HOST
        else:
            from hot_lab import DEFAULT_HOST
        args.host = DEFAULT_HOST
    pulled = pull_ps5_cache_files(args.host, args.port, cache_dir)
    bin_path, idx_path = pulled[0], pulled[1]
    report_path = args.json_out or os.path.join(args.corpus, "reports", "ps5_cache_validate.json")
    cmd = [args.bin, "--validate-spirv-cache", bin_path, idx_path, "--json-out", report_path]
    if args.jobs:
        cmd.extend(["--jobs", str(args.jobs)])
    return run_sweep_bin(cmd)


def _attach_corpus_provenance(report_path, prov, runner_bin, selection_scope, is_full,
                              reports_dir, kind, convenience_name, full_name, explicit_out):
    if not report_path or not os.path.isfile(report_path):
        return
    try:
        with open(report_path, "r", encoding="utf-8") as fp:
            report = json.load(fp)
    except (OSError, json.JSONDecodeError):
        return
    qa_provenance.finalize_provenance(prov, runner_bin)
    report["provenance"] = prov
    report["selection_scope"] = selection_scope

    # Synthesize item rows from ok_hashes / failed_hashes when results list is absent.
    def _synth_view(rep):
        if rep is None:
            return None
        if isinstance(rep.get("results"), list):
            return rep
        items = []
        for h in rep.get("ok_hashes", []) or []:
            items.append({"id": str(h), "status": "PASS"})
        for h in rep.get("failed_hashes", []) or []:
            items.append({"id": str(h), "status": "FAIL"})
        if not items:
            return None
        view = dict(rep)
        view["results"] = items
        return view

    prev_ref_path = os.path.join(reports_dir, full_name if is_full else convenience_name)
    if not os.path.isfile(prev_ref_path):
        prev_ref_path = os.path.join(reports_dir, full_name)
    prev_report = None
    if os.path.isfile(prev_ref_path) and os.path.abspath(prev_ref_path) != os.path.abspath(report_path):
        try:
            with open(prev_ref_path, "r", encoding="utf-8") as fp:
                prev_report = json.load(fp)
        except (OSError, json.JSONDecodeError):
            prev_report = None
    cmp_res = qa_provenance.compare_runs(_synth_view(prev_report), _synth_view(report) or report)
    report["comparison"] = cmp_res
    imm_path, conv_path = qa_provenance.write_scoped_report(
        reports_dir,
        kind,
        report,
        scope=selection_scope,
        is_full=is_full,
        convenience_name=convenience_name,
        full_name=full_name,
        explicit_out=explicit_out,
    )
    print(f"Provenance report: immutable={imm_path} pointer={conv_path}")
    print(qa_provenance.format_comparison_summary(cmp_res))


def cmd_sweep(args):
    reports_dir = os.path.join(args.corpus, "reports")
    if getattr(args, "aco_gfx1030", False):
        aco_bin = args.aco_bin
        if not check_binary(aco_bin):
            return 2
        ensure_corpus_layout(args.corpus)
        report_path = args.json_out or os.path.join(reports_dir, "aco_latest.json")
        default_baseline = os.path.join(args.corpus, "aco_baseline.json")
        baseline_path = args.baseline
        if not baseline_path and not args.no_baseline and os.path.isfile(default_baseline):
            baseline_path = default_baseline
        scope_parts = ["aco_gfx1030", f"stage:{args.stage}"]
        if getattr(args, "origin_filter", ""):
            scope_parts.append(f"origin:{args.origin_filter}")
        if getattr(args, "validate_aco_ir", False):
            scope_parts.append("validate_aco_ir")
        selection_scope = ";".join(scope_parts)
        is_full = (args.stage == "all") and (not getattr(args, "origin_filter", ""))
        prov = qa_provenance.collect_provenance(
            REPO_ROOT,
            aco_bin,
            selection_scope=selection_scope,
            cache_mode="no-cache" if getattr(args, "no_cache", False) else "default",
            extra={"corpus": str(args.corpus)},
        )
        cmd = [
            aco_bin,
            "--corpus", args.corpus,
            "--stage", args.stage,
            "--json-out", report_path,
        ]
        if args.jobs:
            cmd.extend(["--jobs", str(args.jobs)])
        if getattr(args, "origin_filter", ""):
            cmd.extend(["--origin-filter", args.origin_filter])
        if getattr(args, "validate_aco_ir", False):
            cmd.append("--validate-aco-ir")
        if getattr(args, "no_cache", False):
            cmd.append("--no-cache")
        if baseline_path:
            cmd.extend(["--baseline", baseline_path])
        if args.strict:
            cmd.append("--strict")
        rc = run_sweep_bin(cmd, use_vk_env=False)
        _attach_corpus_provenance(
            report_path, prov, aco_bin, selection_scope, is_full,
            reports_dir, "shader_aco", "aco_latest.json", "aco_last_full_report.json",
            args.json_out or None,
        )
        if args.update_baseline:
            if rc == 0 and os.path.isfile(report_path):
                shutil.copyfile(report_path, default_baseline)
                print(f"Updated ACO baseline: {default_baseline}")
            else:
                print(f"warning: refusing to update ACO baseline after non-zero exit ({rc})", file=sys.stderr)
        return rc

    if not check_binary(args.bin):
        return 2
    ensure_corpus_layout(args.corpus)
    report_path = args.json_out or os.path.join(reports_dir, "latest.json")
    default_baseline = os.path.join(args.corpus, "baseline.json")
    baseline_path = args.baseline
    if not baseline_path and not args.no_baseline and os.path.isfile(default_baseline):
        baseline_path = default_baseline
    scope_parts = ["vk_compile" if args.vk_compile else "spirv", f"stage:{args.stage}"]
    selection_scope = ";".join(scope_parts)
    is_full = (args.stage == "all")
    prov = qa_provenance.collect_provenance(
        REPO_ROOT,
        args.bin,
        selection_scope=selection_scope,
        cache_mode="none",
        extra={"corpus": str(args.corpus)},
    )

    cmd = [
        args.bin,
        "--corpus", args.corpus,
        "--stage", args.stage,
        "--json-out", report_path,
    ]
    if args.jobs:
        cmd.extend(["--jobs", str(args.jobs)])
    if args.vk_compile:
        cmd.append("--vk-compile")
    if baseline_path:
        cmd.extend(["--baseline", baseline_path])
    if args.strict:
        cmd.append("--strict")

    rc = run_sweep_bin(cmd, use_vk_env=args.vk_compile)
    _attach_corpus_provenance(
        report_path, prov, args.bin, selection_scope, is_full,
        reports_dir, "shader_sweep", "latest.json", "last_full_report.json",
        args.json_out or None,
    )
    if args.update_baseline:
        if rc == 0 and os.path.isfile(report_path):
            shutil.copyfile(report_path, default_baseline)
            print(f"Updated baseline: {default_baseline}")
        else:
            print(f"warning: refusing to update baseline after non-zero exit ({rc})", file=sys.stderr)
    return rc


def cmd_status(args):
    print(f"Corpus: {args.corpus}")
    idx_path = os.path.join(args.corpus, "index.json")
    if not os.path.isfile(idx_path):
        print("  status: not initialized")
        return 0
    with open(idx_path, "r", encoding="utf-8") as fp:
        idx = json.load(fp)
    print(f"  shaders: {idx.get('shader_count', 0)}")
    print(f"  updated: {idx.get('updated_utc', 'unknown')}")
    stage_counts = idx.get("stage_counts", {})
    if stage_counts:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(stage_counts.items()))
        print(f"  stages: {summary}")
    origins = idx.get("origins", [])
    print(f"  origins: {len(origins)}")
    baseline_path = os.path.join(args.corpus, "baseline.json")
    if os.path.isfile(baseline_path):
        with open(baseline_path, "r", encoding="utf-8") as fp:
            base = json.load(fp)
        print(
            f"  baseline: total={base.get('total', 0)} "
            f"compile_fail={base.get('compile_fail', 0)} "
            f"spirv_val_fail={base.get('spirv_val_fail', 0)} "
            f"vk_fail={base.get('vk_fail', 0)}"
        )
    else:
        print("  baseline: none")
    aco_base_path = os.path.join(args.corpus, "aco_baseline.json")
    if os.path.isfile(aco_base_path):
        with open(aco_base_path, "r", encoding="utf-8") as fp:
            abase = json.load(fp)
        print(
            f"  aco_baseline: total={abase.get('total', 0)} "
            f"aco_fail={abase.get('aco_fail', 0)} "
            f"hazard_fail={abase.get('hazard_fail', 0)} "
            f"max_vgprs={abase.get('max_vgprs', 0)} "
            f"max_scratch={abase.get('max_scratch_bytes', 0)}"
        )
    else:
        print("  aco_baseline: none")
    cache_dir = os.path.join(args.corpus, "ps5_cache")
    if os.path.isdir(cache_dir):
        sizes = []
        for fname in REMOTE_CACHE_FILES:
            p = os.path.join(cache_dir, fname)
            if os.path.isfile(p):
                sizes.append(f"{fname}={os.path.getsize(p)}B")
        if sizes:
            print(f"  ps5_cache: {', '.join(sizes)}")
    return 0


def cmd_profile_hot(args):
    import csv
    cache_path = os.path.join(args.corpus, "aco_result_cache.tsv")
    if not os.path.isfile(cache_path):
        print(f"error: ACO result cache not found: {cache_path}", file=sys.stderr)
        return 2
    rows = []
    with open(cache_path, "r", encoding="utf-8") as fp:
        for r in csv.reader(fp, delimiter="\t"):
            if not r or r[0].startswith("#") or len(r) < 7:
                continue
            rows.append({
                "key": r[0],
                "vgprs": int(r[1]),
                "sgprs": int(r[2]),
                "scratch_bytes": int(r[3]),
                "lds_bytes": int(r[4]),
                "code_bytes": int(r[5]),
                "max_waves": int(r[6]),
            })
    total = len(rows)
    if total == 0:
        print("Oberon I-cache profile: 0 entries")
        return 0
    over_32k = [r for r in rows if r["code_bytes"] > 32768]
    scratch = [r for r in rows if r["scratch_bytes"] > 0]
    vgpr_hi = [r for r in rows if r["vgprs"] > 48]
    total_mb = sum(r["code_bytes"] for r in rows) / (1024.0 * 1024.0)
    top_n = max(1, args.top)
    top_code = sorted(over_32k, key=lambda r: r["code_bytes"], reverse=True)[:top_n]
    top_scratch = sorted(scratch, key=lambda r: r["scratch_bytes"], reverse=True)[:top_n]
    summary = {
        "total": total,
        "code_gt_32kb": len(over_32k),
        "code_gt_32kb_pct": round(100.0 * len(over_32k) / total, 2),
        "scratch_gt_0": len(scratch),
        "scratch_gt_0_pct": round(100.0 * len(scratch) / total, 2),
        "vgprs_gt_48": len(vgpr_hi),
        "vgprs_gt_48_pct": round(100.0 * len(vgpr_hi) / total, 2),
        "total_code_mb": round(total_mb, 2),
        "max_code_bytes": max(r["code_bytes"] for r in rows),
        "max_scratch_bytes": max(r["scratch_bytes"] for r in rows),
        "max_vgprs": max(r["vgprs"] for r in rows),
        "top_code": top_code,
        "top_scratch": top_scratch,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Oberon I-cache profile (n={total}): "
            f"code>32KB={summary['code_gt_32kb']} ({summary['code_gt_32kb_pct']}%) "
            f"scratch>0={summary['scratch_gt_0']} ({summary['scratch_gt_0_pct']}%) "
            f"vgprs>48={summary['vgprs_gt_48']} ({summary['vgprs_gt_48_pct']}%) "
            f"total_code={summary['total_code_mb']} MiB"
        )
        print(f"Top {len(top_code)} code>32KB:")
        for r in top_code:
            print(f"  {r['key'][:12]} code={r['code_bytes']}B vgpr={r['vgprs']} sgpr={r['sgprs']} scratch={r['scratch_bytes']}B waves={r['max_waves']}")
        print(f"Top {len(top_scratch)} scratch>0:")
        for r in top_scratch:
            print(f"  {r['key'][:12]} scratch={r['scratch_bytes']}B code={r['code_bytes']}B vgpr={r['vgprs']} lds={r['lds_bytes']}B waves={r['max_waves']}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="Private SM86/SM53 shader corpus sweep tool")
    parser.add_argument("--corpus", default=DEFAULT_CORPUS_DIR, help="Path to shader corpus directory")
    parser.add_argument("--bin", default=DEFAULT_BIN, help="Path to mariachii-shader-sweep binary")
    parser.add_argument("--aco-bin", default=DEFAULT_ACO_BIN, help="Path to mariachii-aco-check binary")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create corpus directory layout")
    p_init.set_defaults(func=cmd_init)

    p_harv = sub.add_parser("harvest", help="Harvest .mframe captures into the corpus")
    p_harv.add_argument("--from-bank", action="store_true", help="Scan frame bank directory for .mframe files")
    p_harv.add_argument("--bank", default=DEFAULT_BANK_DIR, help="Frame bank directory path")
    p_harv.add_argument("--origin", default="", help="Optional origin tag prefix")
    p_harv.set_defaults(func=cmd_harvest)

    p_mf = sub.add_parser("harvest-mframe", help="Harvest one .mframe capture into the corpus")
    p_mf.add_argument("mframe", help="Path to .mframe file")
    p_mf.add_argument("--origin", default="", help="Optional origin tag")
    p_mf.set_defaults(func=cmd_harvest_mframe)

    p_ps5 = sub.add_parser("harvest-ps5-cache", help="Pull sw2_spirv_v6.{bin,idx} via FTP RETR and validate")
    p_ps5.add_argument("--host", help="Override the hot lab's PS5_HOST setting")
    p_ps5.add_argument("--port", type=int, default=int(os.environ.get("PS5_FTP_PORT", "2121")))
    p_ps5.add_argument("--jobs", type=int, default=0)
    p_ps5.add_argument("--json-out", default="")
    p_ps5.set_defaults(func=cmd_harvest_ps5_cache)

    p_sw = sub.add_parser("sweep", help="Compile and validate all shaders in the corpus")
    p_sw.add_argument("--vk-compile", action="store_true", help="Run headless Vulkan module/pipeline checks")
    p_sw.add_argument("--aco-gfx1030", action="store_true",
                      help="Layer 6C: compile corpus via PS5_Mesa RADV/ACO gfx1030 + static hang/hazard checks")
    p_sw.add_argument("--origin-filter", default="", help="Only sweep corpus entries matching origin substring")
    p_sw.add_argument("--validate-aco-ir", action="store_true",
                      help="Enable ACO_DEBUG=validateir,validatera during corpus sweep (slower deep audit)")
    p_sw.add_argument("--no-cache", action="store_true",
                      help="Bypass content-addressed ACO verification cache and recompile every shader")
    p_sw.add_argument("--jobs", type=int, default=0, help="Worker thread count")
    p_sw.add_argument("--stage", default="all", choices=("all", "vs", "gs", "fs", "cs", "task", "mesh"))
    p_sw.add_argument("--baseline", default="", help="Override baseline JSON path")
    p_sw.add_argument("--no-baseline", action="store_true", help="Ignore existing baseline.json")
    p_sw.add_argument("--update-baseline", action="store_true", help="Save passing report as baseline.json")
    p_sw.add_argument("--strict", action="store_true", help="Exit non-zero on spirv-val or Vulkan failures")
    p_sw.add_argument("--json-out", default="", help="Output JSON report path")
    p_sw.set_defaults(func=cmd_sweep)

    p_st = sub.add_parser("status", help="Show shader corpus summary")
    p_st.set_defaults(func=cmd_status)

    p_ph = sub.add_parser("profile-hot", help="Summarize Oberon 32 KB WGP I-cache / VGPR / scratch stats")
    p_ph.add_argument("--top", type=int, default=10)
    p_ph.add_argument("--json", action="store_true")
    p_ph.set_defaults(func=cmd_profile_hot)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
