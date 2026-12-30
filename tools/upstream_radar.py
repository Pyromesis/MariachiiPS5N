#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Automated upstream/nx2 hardware & semantics spec diff filter for PS5_Mariachii.

Scans an external reference checkout (`--repo` or `$MARIACHII_UPSTREAM_REF`) since the last audited watermark (or `--since`),
filters out desktop/UI/Android/Qt/OpenGL/Intel-Xe2/CI noise, classifies genuine Switch 2
hardware/semantics commits into 3 architectural buckets, and flags suspected per-title
workarounds so Mariachii stays 100% ground-up and free of title-specific hacks:

  1. [SM86/SPIR-V ISA]       (src/shader_recompiler/)
  2. [GPU/MME64/DMA/Host1x]  (src/video_core/engines/, macro/, dma, textures/, host1x/, ...)
  3. [NVDRV/Horizon HLE]     (src/core/hle/)
"""

import argparse
import os
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

BUCKET_SM86 = "[SM86/SPIR-V ISA]"
BUCKET_GPU = "[GPU/MME64/DMA/Host1x]"
BUCKET_HLE = "[NVDRV/Horizon HLE]"
ALL_BUCKETS = (BUCKET_SM86, BUCKET_GPU, BUCKET_HLE)
BUCKET_ALIASES = {
    "sm86": BUCKET_SM86,
    "gpu": BUCKET_GPU,
    "hle": BUCKET_HLE,
}

TAG_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("syncpoint", re.compile(r"(?:\bsyncpoint\w*|\bnvhost_syncpoint|\bsyncpt\w*)", re.IGNORECASE)),
    ("mme64", re.compile(r"(?:\bmme64\b|\bmme\b|/macro/|macro_)", re.IGNORECASE)),
    ("msaa", re.compile(r"(?:\bmsaa\b|multisample|sample_count|\b2dms\b)", re.IGNORECASE)),
    ("indirect", re.compile(r"(?:\bindirect\b|draw_indirect|dispatch_indirect|drawindirect)", re.IGNORECASE)),
    ("fpcr", re.compile(r"(?:\bfpcr\b|\bfpsr\b|\bftz\b|\bfz16\b|\bdenorm\w*|rounding)", re.IGNORECASE)),
    ("barrier", re.compile(r"(?:\bbarrier\w*|pipeline_barrier|\bwfi\b|flush_cache|invalidate)", re.IGNORECASE)),
    ("astc", re.compile(r"(?:\bastc\b|\bbcn\b|\bbc[1-7]\b|texture_decode)", re.IGNORECASE)),
    ("dma", re.compile(r"(?:\bdma\b|fermi_2d|kepler_memory|copy_engine|inline_to_memory)", re.IGNORECASE)),
    ("nvdrv", re.compile(r"(?:\bnvdrv\b|nvhost_|nvmap)", re.IGNORECASE)),
    ("audren", re.compile(r"(?:\baudren\b|\baudout\b|audio_renderer|hwopus)", re.IGNORECASE)),
    ("spirv", re.compile(r"(?:\bspirv\b|\bspir-v\b|backend/spirv|shader_recompiler)", re.IGNORECASE)),
    ("qmd", re.compile(r"(?:\bqmd\b|kepler_compute)", re.IGNORECASE)),
    ("host1x", re.compile(r"(?:\bhost1x\b|\bvic\b|\bnvdec\b)", re.IGNORECASE)),
    ("sparse", re.compile(r"(?:\bsparse\b|memory_manager|\bgmmu\b|page_table)", re.IGNORECASE)),
)

HIGH_PRIORITY_TAGS = frozenset({
    "syncpoint", "mme64", "msaa", "indirect", "fpcr", "barrier", "dma", "qmd", "audren",
})
HIGH_PRIORITY_RE = re.compile(
    r"\b(?:race|deadlock|corruption|hang|hazard|nan|snan|precision|aliasing)\b",
    re.IGNORECASE,
)
MEDIUM_PRIORITY_RE = re.compile(
    r"\b(?:fix|correct|implement|support|handle|accurate|register|method)\b",
    re.IGNORECASE,
)

NOISE_PATH_PREFIXES = (
    "src/qt_frontend/",
    "src/cmd_frontend/",
    "src/android/",
    "src/frontend_common/",
    "src/web_service/",
    "src/network/",
    "src/dedicated_room/",
    "src/input_common/",
    "src/shader_recompiler/backend/glasm/",
    "src/shader_recompiler/backend/glsl/",
    "src/video_core/renderer_opengl/",
    "src/video_core/renderer_null/",
    "src/tests/",
    ".github/",
    "docs/",
    "dist/",
    "tools/",
    "externals/",
    "cmake/",
)

NOISE_TITLE_RE = re.compile(
    r"(?:^(?:qt|android|ci|docs|chore|style|i18n|build|cmake|tools|web_service|network|feat\(ui\)|fix\(ui\))[\s,:(/]"
    r"|discord rich presence|big picture|opengl|intel\s+xe2|\bxe2\b|gradle|appimage|flatpak"
    r"|remove unused (?:internal|local|helper)|remove dead code|dead private code|prune obsolete)",
    re.IGNORECASE,
)

WORKAROUND_TITLE_RE = re.compile(
    r"(?:\bhack\b|\bworkaround\b|\bquirk\b|per[- ]title|title[- ]specific|game[- ]specific"
    r"|0x0[14]00[0-9a-f]{12}|title_id|program_id)",
    re.IGNORECASE,
)

WORKAROUND_DIFF_RE = re.compile(
    r"^\+.*(?:\btitle_id\b|\bprogram_id\b|0x0[14]00[0-9a-fA-F]{12}|title\s*workaround|per[- ]title\s*hack)",
    re.MULTILINE | re.IGNORECASE,
)


def classify_file(path: str) -> str | None:
    p = path.strip().replace("\\", "/")
    if not p:
        return None
    for prefix in NOISE_PATH_PREFIXES:
        if p.startswith(prefix):
            return None

    if p.startswith("src/shader_recompiler/"):
        return BUCKET_SM86

    if p.startswith("src/core/hle/"):
        return BUCKET_HLE

    if p.startswith("src/video_core/"):
        if (
            p.startswith("src/video_core/engines/")
            or p.startswith("src/video_core/macro/")
            or p.startswith("src/video_core/textures/")
            or p.startswith("src/video_core/host1x/")
            or "dma" in p.lower()
            or "qmd" in p.lower()
            or "memory_manager" in p.lower()
            or "fence" in p.lower()
            or "syncpoint" in p.lower()
            or "rasterizer" in p.lower()
            or "buffer_cache" in p.lower()
            or "texture_cache" in p.lower()
            or "query_cache" in p.lower()
            or p.startswith("src/video_core/renderer_vulkan/")
        ):
            return BUCKET_GPU

    return None


def extract_tags(title: str, body: str, relevant_files: list[str], diff_text: str = "") -> list[str]:
    haystack = "\n".join([title, body, *relevant_files])
    tags: list[str] = []
    for tag, pattern in TAG_RULES:
        if pattern.search(haystack) or (diff_text and pattern.search(diff_text)):
            tags.append(tag)
    return tags


def classify_priority(
    title: str,
    body: str,
    buckets: list[str],
    tags: list[str],
    suspected_workaround: bool,
) -> str:
    if suspected_workaround:
        return "normal"
    if (
        len(buckets) >= 2
        or any(t in HIGH_PRIORITY_TAGS for t in tags)
        or HIGH_PRIORITY_RE.search(title + "\n" + body)
    ):
        return "high"
    if tags or MEDIUM_PRIORITY_RE.search(title):
        return "medium"
    return "normal"


def classify_commit(sha: str, title: str, body: str, files: list[str], diff_text: str = "") -> dict | None:
    if NOISE_TITLE_RE.search(title):
        # Still allow mixed commits only if they clearly touch hardware/HLE files and are not pure cleanup/OpenGL removal.
        if re.search(r"remove unused|dead code|opengl|xe2|discord|big picture|gradle|ci:|qt:", title, re.IGNORECASE):
            return None

    buckets: list[str] = []
    relevant_files: list[str] = []
    for f in files:
        b = classify_file(f)
        if b is not None:
            relevant_files.append(f)
            if b not in buckets:
                buckets.append(b)

    if not buckets:
        return None

    # Order buckets deterministically.
    buckets.sort(key=lambda b: ALL_BUCKETS.index(b))

    workaround_reasons: list[str] = []
    m_title = WORKAROUND_TITLE_RE.search(title + "\n" + body)
    if m_title:
        workaround_reasons.append(f"message:{m_title.group(0)}")
    if diff_text:
        m_diff = WORKAROUND_DIFF_RE.search(diff_text)
        if m_diff:
            workaround_reasons.append("diff:title_id/program_id")

    suspected = bool(workaround_reasons)
    tags = extract_tags(title, body, relevant_files, diff_text)
    priority = classify_priority(title, body, buckets, tags, suspected)

    return {
        "sha": sha,
        "short_sha": sha[:10],
        "title": title,
        "buckets": buckets,
        "primary_bucket": buckets[0],
        "tags": tags,
        "priority": priority,
        "files": relevant_files,
        "total_files": len(files),
        "suspected_workaround": suspected,
        "workaround_reasons": workaround_reasons,
    }


def git_run(repo: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def load_watermark(state_file: Path) -> str | None:
    if not state_file.is_file():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        sha = str(data.get("last_audited_sha", "")).strip()
        return sha or None
    except Exception:
        return None


def save_watermark(state_file: Path, sha: str) -> None:
    payload = {
        "last_audited_sha": sha,
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    state_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_summary(commits: list[dict], by_bucket: dict[str, list[dict]]) -> dict:
    tag_counts: dict[str, int] = {}
    for item in commits:
        for t in item.get("tags", []):
            tag_counts[t] = tag_counts.get(t, 0) + 1
    return {
        "bucket_counts": {b: len(by_bucket[b]) for b in ALL_BUCKETS},
        "tag_counts": dict(sorted(tag_counts.items())),
        "high_priority_count": sum(1 for x in commits if x.get("priority") == "high"),
        "actionable_count": sum(1 for x in commits if not x.get("suspected_workaround")),
    }


def filter_report(
    report: dict,
    *,
    buckets: list[str] | None = None,
    only_priority: str = "",
    exclude_workarounds: bool = False,
) -> dict:
    want_buckets = [BUCKET_ALIASES.get(b.lower(), b) for b in (buckets or [])]
    kept: list[dict] = []
    for item in report.get("commits", []):
        if want_buckets and not any(b in item.get("buckets", []) for b in want_buckets):
            continue
        if only_priority and item.get("priority") != only_priority:
            continue
        if exclude_workarounds and item.get("suspected_workaround"):
            continue
        kept.append(item)

    by_bucket = {b: [] for b in ALL_BUCKETS}
    for item in kept:
        by_bucket[item["primary_bucket"]].append(item)

    out = dict(report)
    out["matched"] = len(kept)
    out["workarounds_flagged"] = sum(1 for x in kept if x["suspected_workaround"])
    out["buckets"] = by_bucket
    out["commits"] = kept
    out["summary"] = build_summary(kept, by_bucket)
    return out


def scan_repo(repo: Path, since: str | None, max_commits: int, scan_diff: bool) -> dict:
    head_sha = git_run(repo, ["rev-parse", "HEAD"]).strip()
    if since:
        rev_range = f"{since}..HEAD"
        cmd = ["log", "--no-merges", f"-n{max_commits}", "--format=%x1e%H%x1f%s%x1f%b%x1f", "--name-only", rev_range]
    else:
        rev_range = f"HEAD~{max_commits}..HEAD"
        cmd = ["log", "--no-merges", f"-n{max_commits}", "--format=%x1e%H%x1f%s%x1f%b%x1f", "--name-only", "HEAD"]

    raw = git_run(repo, cmd)
    scanned = 0
    filtered_noise = 0
    kept: list[dict] = []

    for rec in raw.split("\x1e"):
        rec = rec.strip()
        if not rec:
            continue
        parts = rec.split("\x1f")
        if len(parts) < 4:
            continue
        sha = parts[0].strip()
        title = parts[1].strip()
        body = parts[2].strip()
        files = [ln.strip() for ln in parts[3].splitlines() if ln.strip()]
        scanned += 1

        # Quick pre-filter before optional diff check so we never diff noise commits.
        pre = classify_commit(sha, title, body, files, "")
        if pre is None:
            filtered_noise += 1
            continue

        if scan_diff and not pre["suspected_workaround"] and pre["files"]:
            try:
                diff_text = git_run(repo, ["show", "--format=", "--unified=0", sha, "--", *pre["files"][:20]])
                pre = classify_commit(sha, title, body, files, diff_text)
            except subprocess.CalledProcessError:
                pass
        if pre is not None:
            kept.append(pre)

    by_bucket = {b: [] for b in ALL_BUCKETS}
    for item in kept:
        by_bucket[item["primary_bucket"]].append(item)

    return {
        "repo": str(repo),
        "head_sha": head_sha,
        "since": since or "",
        "range": rev_range,
        "scanned": scanned,
        "filtered_noise": filtered_noise,
        "matched": len(kept),
        "workarounds_flagged": sum(1 for x in kept if x["suspected_workaround"]),
        "summary": build_summary(kept, by_bucket),
        "buckets": by_bucket,
        "commits": kept,
    }


def render_markdown(report: dict) -> str:
    lines: list[str] = []
    lines.append("# Upstream-NX2 Hardware Spec Radar")
    lines.append("")
    summary = report.get("summary") or {}
    lines.append(
        f"- **HEAD:** `{report['head_sha'][:12]}` | **Range:** `{report['range']}` | "
        f"**Scanned:** {report['scanned']} | **Kept:** {report['matched']} | "
        f"**Filtered Noise:** {report['filtered_noise']} | "
        f"**Suspected Workarounds:** {report['workarounds_flagged']} | "
        f"**High Priority:** {summary.get('high_priority_count', 0)}"
    )
    lines.append("")

    high_items = [
        c for c in report.get("commits", [])
        if c.get("priority") == "high" and not c.get("suspected_workaround")
    ]
    if high_items:
        lines.append(f"## High-Priority Actionable Items ({len(high_items)})")
        for item in high_items:
            tag_str = ", ".join(item.get("tags", [])) or "general"
            b_str = " ".join(item.get("buckets", []))
            lines.append(f"- `{item['short_sha']}` {item['title']} {b_str} (`{tag_str}`)")
        lines.append("")

    for bucket in ALL_BUCKETS:
        items = report["buckets"][bucket]
        lines.append(f"## {bucket} ({len(items)})")
        if not items:
            lines.append("- *(none)*")
            lines.append("")
            continue
        for item in items:
            extra_buckets = [b for b in item["buckets"] if b != bucket]
            multi = (" " + " ".join(extra_buckets)) if extra_buckets else ""
            prio = item.get("priority", "normal")
            tags = item.get("tags", [])
            meta_bits = [f"prio={prio}"]
            if tags:
                meta_bits.append(f"tags={','.join(tags)}")
            warn = ""
            if item["suspected_workaround"]:
                warn = f" **[WARN: suspected per-title workaround ({', '.join(item['workaround_reasons'])})]**"
            fpreview = ", ".join(f"`{f}`" for f in item["files"][:6])
            if len(item["files"]) > 6:
                fpreview += f" *(+{len(item['files']) - 6} more)*"
            lines.append(f"- `{item['short_sha']}` {item['title']}{multi} [{'; '.join(meta_bits)}]{warn}")
            lines.append(f"  - Files: {fpreview}")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_repo = Path(os.environ.get("MARIACHII_UPSTREAM_REF", str(repo_root.parent / "upstream-nx2")))
    default_state = repo_root / ".upstream_radar_state"

    ap = argparse.ArgumentParser(description="Filter upstream/nx2 commits for Switch 2 hardware/semantics specs")
    ap.add_argument("--repo", default=str(default_repo), help="path to upstream-nx2 git checkout")
    ap.add_argument("--state-file", default=str(default_state), help="path to JSON watermark state file")
    ap.add_argument("--since", default="", help="base git ref/SHA (default: saved watermark or last --limit commits)")
    ap.add_argument("--limit", type=int, default=100, help="max commits to scan (default 100)")
    ap.add_argument("--fetch", action="store_true", help="fast-forward upstream-nx2 via git pull --ff-only upstream nx2")
    ap.add_argument("--no-diff-scan", action="store_true", help="skip diff scan for title_id/program_id workaround checks")
    ap.add_argument("--bucket", choices=["sm86", "gpu", "hle"], action="append", default=[],
                    help="filter commits to specified bucket(s) (repeatable)")
    ap.add_argument("--only-priority", choices=["high", "medium"], default="",
                    help="filter commits to specified priority")
    ap.add_argument("--exclude-workarounds", action="store_true",
                    help="exclude suspected per-title workaround commits")
    ap.add_argument("--save-watermark", nargs="?", const="HEAD", default="",
                    help="persist audited watermark SHA (defaults to HEAD) to --state-file")
    ap.add_argument("--format", choices=["md", "json"], default="md")
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve()
    if not (repo / ".git").exists():
        print(f"upstream_radar: repo not found: {repo}", file=sys.stderr)
        return 2

    if args.fetch:
        subprocess.run(["git", "-C", str(repo), "pull", "--ff-only", "upstream", "nx2"], check=True)

    state_file = Path(args.state_file)
    since = args.since.strip() or load_watermark(state_file)
    report = scan_repo(repo, since, args.limit, scan_diff=not args.no_diff_scan)
    if args.bucket or args.only_priority or args.exclude_workarounds:
        report = filter_report(
            report,
            buckets=args.bucket,
            only_priority=args.only_priority,
            exclude_workarounds=args.exclude_workarounds,
        )

    if args.save_watermark:
        wm_sha = report["head_sha"] if args.save_watermark == "HEAD" else git_run(repo, ["rev-parse", args.save_watermark]).strip()
        save_watermark(state_file, wm_sha)

    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        sys.stdout.write(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
