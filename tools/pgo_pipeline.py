#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Reproducible PGO profile validation, merging, reporting, and build verification."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE_REL = Path(".deps/ps5-pgo/mariachii.profdata")
TITLE_ID = "PPSA99021"
HEAVY_LOCK_PATH = "/tmp/mariachii_heavy.lock"
MIN_MEM_AVAILABLE_MIB = 6000

SOURCE_TRACKED_PATHS = (
    "CMakeLists.txt",
    "cpu",
    "gpu",
    "shader",
    "kernel",
    "memory",
    "loader",
    "video",
    "audio",
    "platform",
    "ui",
    "src",
)

DEVELOPER_RECORDING_PATHS = (
    b"record_inputs.flag",
    b"recorded_script.txt",
    b"capture.flag",
    b"burst.flag",
    b"pass_dump.flag",
    b"crop_f%",
    b"shot_%",
    b"ui_check_%",
    b"ui_preview.ppm",
    b"ui_export_",
    b"ui_05_loader.ppm",
)

BUILD_WARNING_RE = re.compile(
    r"^(?:\S+:\d+(?::\d+)?:\s+warning:|"
    r"(?:clang|prospero-clang\+\+|prospero-lld|ld\.lld|lld)(?:[^:]*):\s+warning:|"
    r"warning:\s+|CMake Warning\b)",
    re.MULTILINE,
)

_RE_LEVEL = re.compile(r"^Instrumentation level:\s+(\S+)", re.MULTILINE)
_RE_TOTAL_FUNCTIONS = re.compile(r"^Total functions:\s+(\d+)", re.MULTILINE)
_RE_MAX_FUNC = re.compile(r"^Maximum function count:\s+(\d+)", re.MULTILINE)
_RE_MAX_BLOCK = re.compile(r"^Maximum internal block count:\s+(\d+)", re.MULTILINE)
_RE_TOTAL_BLOCKS = re.compile(r"^Total number of blocks:\s+(\d+)", re.MULTILINE)
_RE_TOTAL_COUNT = re.compile(r"^Total count:\s+(\d+)", re.MULTILINE)
_RE_TOP_HEADER = re.compile(r"^Top \d+ functions with the largest internal block counts:\s*$")
_RE_TOP_FUNC = re.compile(r"^\s*(.+?),\s+max count\s*=\s*(\d+)\s*$")
_RE_SUMMARY_LINE = re.compile(
    r"^\s*(\d+)\s+blocks\s+\(([0-9.]+)%\)\s+with count >= (\d+)\s+account for\s+([0-9.]+)%\s+of the total counts\.\s*$"
)


class PgoPipelineError(Exception):
    """Base error with associated CLI exit code."""

    exit_code: int = 1

    def __init__(self, message: str, exit_code: int | None = None) -> None:
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


class PrerequisiteError(PgoPipelineError):
    """Missing required tool, SDK, or input path (exit 2)."""

    exit_code = 2


class ValidationFailure(PgoPipelineError):
    """Profile validation or build verification failure (exit 1)."""

    exit_code = 1


@dataclass
class TopFunction:
    name: str
    max_count: int
    demangled: str | None = None


@dataclass
class SummaryCutoff:
    blocks: int
    blocks_pct: float
    min_count: int
    total_count_pct: float


@dataclass
class ProfileSummary:
    path: str
    instrumentation_level: str
    total_functions: int
    max_function_count: int
    max_internal_block_count: int
    total_blocks: int
    total_count: int
    top_functions: list[TopFunction] = field(default_factory=list)
    summary_percentiles: list[SummaryCutoff] = field(default_factory=list)
    size_bytes: int = 0
    sha256: str = ""


@dataclass
class InputValidation:
    path: str
    weight: int
    valid: bool
    summary: ProfileSummary | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    ok: bool
    inputs: list[InputValidation]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    drift_pct: float | None = None


@dataclass
class BuildStagePlan:
    stage: str
    pgo_mode: str
    public_build: bool
    build_dir: str
    profile: str | None
    command: list[str]
    env: dict[str, str]


@dataclass
class ArtifactVerification:
    stage: str
    ok: bool
    build_dir: str
    elf_path: str
    elf_size: int
    elf_sha256: str
    eboot_path: str
    eboot_size: int
    eboot_sha256: str
    warnings_found: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_tool(
    name: str,
    explicit: str | Path | None = None,
    sdk_dir: str | Path | None = None,
    repo_root: Path = ROOT,
) -> Path:
    """Locate a required host/SDK executable or raise PrerequisiteError (exit 2)."""
    if explicit is not None:
        candidate = Path(explicit)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
        raise PrerequisiteError(f"Required tool '{name}' not found or not executable at: {candidate}")

    found = shutil.which(name)
    if found:
        return Path(found)

    candidates: list[Path] = []
    if sdk_dir is not None:
        candidates.append(Path(sdk_dir) / "bin" / name)
    env_sdk = os.environ.get("PS5_PAYLOAD_SDK")
    if env_sdk:
        candidates.append(Path(env_sdk) / "bin" / name)
    candidates.append(repo_root.parent / "PS5_Mariachii_deps/native/ps5-payload-sdk/bin" / name)
    candidates.append(repo_root / "build/deps/native/ps5-payload-sdk/bin" / name)

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    raise PrerequisiteError(
        f"Required tool '{name}' was not found on PATH or in PS5_PAYLOAD_SDK/bin. "
        f"Install LLVM tools or pass --{name} / set PS5_PAYLOAD_SDK."
    )


def find_optional_demangler(sdk_dir: str | Path | None = None, repo_root: Path = ROOT) -> Path | None:
    for tool in ("llvm-cxxfilt", "c++filt"):
        try:
            return find_tool(tool, sdk_dir=sdk_dir, repo_root=repo_root)
        except PrerequisiteError:
            continue
    return None


def demangle_names(names: Sequence[str], demangler: Path | None) -> list[str]:
    if not names or demangler is None:
        return list(names)
    try:
        proc = subprocess.run(
            [str(demangler)],
            input="\n".join(names) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return list(names)
    lines = proc.stdout.splitlines()
    if len(lines) != len(names):
        return list(names)
    return lines


def parse_profdata_show(text: str, path: str = "") -> ProfileSummary:
    """Parse `llvm-profdata show --topn=... --detailed-summary` output."""
    level_m = _RE_LEVEL.search(text)
    tf_m = _RE_TOTAL_FUNCTIONS.search(text)
    mf_m = _RE_MAX_FUNC.search(text)
    mb_m = _RE_MAX_BLOCK.search(text)
    tb_m = _RE_TOTAL_BLOCKS.search(text)
    tc_m = _RE_TOTAL_COUNT.search(text)

    if not (level_m and tf_m and mf_m and mb_m and tb_m and tc_m):
        raise ValidationFailure(
            f"Unrecognized `llvm-profdata show` output for {path or '<stream>'}"
        )

    top_functions: list[TopFunction] = []
    summary_percentiles: list[SummaryCutoff] = []
    in_top = False
    for raw_line in text.splitlines():
        if _RE_TOP_HEADER.match(raw_line):
            in_top = True
            continue
        if in_top:
            top_m = _RE_TOP_FUNC.match(raw_line)
            if top_m:
                top_functions.append(TopFunction(name=top_m.group(1), max_count=int(top_m.group(2))))
                continue
            if raw_line.strip():
                in_top = False
        sum_m = _RE_SUMMARY_LINE.match(raw_line)
        if sum_m:
            summary_percentiles.append(
                SummaryCutoff(
                    blocks=int(sum_m.group(1)),
                    blocks_pct=float(sum_m.group(2)),
                    min_count=int(sum_m.group(3)),
                    total_count_pct=float(sum_m.group(4)),
                )
            )

    return ProfileSummary(
        path=path,
        instrumentation_level=level_m.group(1),
        total_functions=int(tf_m.group(1)),
        max_function_count=int(mf_m.group(1)),
        max_internal_block_count=int(mb_m.group(1)),
        total_blocks=int(tb_m.group(1)),
        total_count=int(tc_m.group(1)),
        top_functions=top_functions,
        summary_percentiles=summary_percentiles,
    )


def run_profdata_show(llvm_profdata: Path, profile_path: Path, topn: int = 10) -> ProfileSummary:
    cmd = [
        str(llvm_profdata),
        "show",
        f"--topn={topn}",
        "--detailed-summary",
        str(profile_path),
    ]
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise ValidationFailure(f"Corrupt or unreadable profile '{profile_path}': {detail}") from exc
    summary = parse_profdata_show(proc.stdout, path=str(profile_path))
    summary.size_bytes = profile_path.stat().st_size
    summary.sha256 = sha256_file(profile_path)
    return summary


def expand_profile_inputs(raw_inputs: Sequence[str | Path]) -> list[Path]:
    resolved: list[Path] = []
    for raw in raw_inputs:
        path = Path(raw)
        if not path.exists():
            raise PrerequisiteError(f"Profile input path does not exist: {path}")
        if path.is_dir():
            matches = sorted(
                p for p in path.iterdir()
                if p.is_file() and p.suffix in (".profraw", ".profdata")
            )
            if not matches:
                raise PrerequisiteError(f"No .profraw or .profdata files found in directory: {path}")
            resolved.extend(matches)
        elif path.is_file():
            resolved.append(path)
        else:
            raise PrerequisiteError(f"Profile input is not a regular file or directory: {path}")
    return resolved


def parse_weighted_arg(spec: str) -> tuple[int, Path]:
    if "," not in spec:
        raise PrerequisiteError(f"Invalid --weighted value '{spec}'; expected <positive_int>,<path>")
    weight_str, path_str = spec.split(",", 1)
    if not weight_str.isdigit() or int(weight_str) < 1 or not path_str.strip():
        raise PrerequisiteError(f"Invalid --weighted value '{spec}'; expected <positive_int>,<path>")
    path = Path(path_str)
    if not path.exists():
        raise PrerequisiteError(f"Weighted profile input does not exist: {path}")
    if not path.is_file():
        raise PrerequisiteError(f"Weighted profile input is not a regular file: {path}")
    return int(weight_str), path


def git_state(repo_root: Path = ROOT) -> tuple[str, bool, str]:
    """Return (git_rev, git_dirty, source_fingerprint)."""
    try:
        rev = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        diff = subprocess.check_output(
            ["git", "-C", str(repo_root), "diff", "--binary", "HEAD", "--", *SOURCE_TRACKED_PATHS],
            stderr=subprocess.DEVNULL,
        )
        dirty = bool(diff)
        fp = hashlib.sha256(rev.encode("utf-8") + b"\n" + diff).hexdigest()
        return rev, dirty, fp
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False, ""


def newest_source_mtime(reference_path: Path | None = None, repo_root: Path = ROOT) -> tuple[float, str] | None:
    """Return (newest_mtime_epoch, label) or None if no reference exists."""
    target = reference_path
    if target is not None:
        if not target.exists():
            raise PrerequisiteError(f"Reference path does not exist: {target}")
        if target.is_file():
            return target.stat().st_mtime, str(target)

    search_root = target if target is not None else repo_root
    candidates: list[Path] = []
    if target is not None and not (search_root / "CMakeLists.txt").is_file():
        for root_dir, _, files in os.walk(search_root):
            for fname in files:
                candidates.append(Path(root_dir) / fname)
    else:
        if not (search_root / "CMakeLists.txt").is_file():
            return None
        for rel in SOURCE_TRACKED_PATHS:
            item = search_root / rel
            if item.is_file():
                candidates.append(item)
            elif item.is_dir():
                for root_dir, _, files in os.walk(item):
                    for fname in files:
                        if fname.endswith((".cpp", ".c", ".cc", ".h", ".hpp", ".cmake")) or fname == "CMakeLists.txt":
                            candidates.append(Path(root_dir) / fname)

    newest_mtime = 0.0
    newest_label = ""
    for item in candidates:
        try:
            mtime = item.stat().st_mtime
        except OSError:
            continue
        if mtime > newest_mtime:
            newest_mtime = mtime
            newest_label = str(item)
    return (newest_mtime, newest_label) if newest_label else None


def meta_path_for(profile_path: Path) -> Path:
    return Path(f"{profile_path}.meta.json")


def check_profile_staleness(
    profile_path: Path,
    reference_path: Path | None = None,
    repo_root: Path = ROOT,
) -> list[str]:
    warnings: list[str] = []
    ref = newest_source_mtime(reference_path=reference_path, repo_root=repo_root)
    if ref is not None:
        newest_mtime, newest_label = ref
        prof_mtime = profile_path.stat().st_mtime
        if prof_mtime < newest_mtime:
            warnings.append(
                f"Profile '{profile_path}' is older than source '{newest_label}' "
                f"({prof_mtime:.0f} < {newest_mtime:.0f})"
            )

    meta_file = meta_path_for(profile_path)
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            warnings.append(f"Unreadable metadata file '{meta_file}': {exc}")
            return warnings
        cur_rev, _, cur_fp = git_state(repo_root)
        meta_rev = meta.get("git_rev")
        meta_fp = meta.get("source_fingerprint")
        if cur_rev != "unknown" and meta_rev and meta_rev != "unknown" and meta_rev != cur_rev:
            warnings.append(
                f"Metadata git_rev mismatch for '{profile_path}': recorded {meta_rev[:12]}, current {cur_rev[:12]}"
            )
        elif cur_fp and meta_fp and meta_fp != cur_fp:
            warnings.append(
                f"Metadata source_fingerprint mismatch for '{profile_path}' (working tree sources changed)"
            )
    return warnings


def validate_profiles(
    entries: Sequence[tuple[int, Path]],
    llvm_profdata: Path,
    *,
    min_functions: int = 100,
    min_total_count: int = 1000,
    min_max_count: int = 1,
    max_func_drift_pct: float = 25.0,
    reference_path: Path | None = None,
    check_staleness: bool = True,
    strict_staleness: bool = False,
    strict_consistency: bool = False,
    topn: int = 10,
    repo_root: Path = ROOT,
) -> ValidationReport:
    results: list[InputValidation] = []
    report_errors: list[str] = []
    report_warnings: list[str] = []

    for weight, path in entries:
        item = InputValidation(path=str(path), weight=weight, valid=True)
        if not path.exists():
            raise PrerequisiteError(f"Profile input does not exist: {path}")
        if not path.is_file():
            raise PrerequisiteError(f"Profile input is not a regular file: {path}")
        if path.stat().st_size == 0:
            item.valid = False
            item.errors.append(f"Profile file is empty (0 bytes): {path}")
            results.append(item)
            continue

        try:
            summary = run_profdata_show(llvm_profdata, path, topn=topn)
        except ValidationFailure as exc:
            item.valid = False
            item.errors.append(str(exc))
            results.append(item)
            continue

        item.summary = summary
        if summary.instrumentation_level != "IR":
            item.valid = False
            item.errors.append(
                f"{path}: expected instrumentation level 'IR', got '{summary.instrumentation_level}'"
            )
        if summary.total_functions < min_functions:
            item.valid = False
            item.errors.append(
                f"{path}: total_functions={summary.total_functions} < min_functions={min_functions}"
            )
        if summary.total_count < min_total_count:
            item.valid = False
            item.errors.append(
                f"{path}: total_count={summary.total_count} < min_total_count={min_total_count}"
            )
        peak_count = max(summary.max_internal_block_count, summary.max_function_count)
        if peak_count < min_max_count:
            item.valid = False
            item.errors.append(
                f"{path}: peak block/function count={peak_count} < min_max_count={min_max_count}"
            )

        if check_staleness:
            stale_msgs = check_profile_staleness(path, reference_path=reference_path, repo_root=repo_root)
            for msg in stale_msgs:
                if strict_staleness:
                    item.valid = False
                    item.errors.append(msg)
                else:
                    item.warnings.append(msg)

        results.append(item)

    valid_summaries = [r.summary for r in results if r.valid and r.summary is not None]
    drift_pct: float | None = None
    if len(valid_summaries) >= 2:
        fn_counts = [s.total_functions for s in valid_summaries]
        max_fn = max(fn_counts)
        min_fn = min(fn_counts)
        drift_pct = ((max_fn - min_fn) / max_fn) * 100.0 if max_fn > 0 else 0.0
        if drift_pct > max_func_drift_pct:
            msg = (
                f"Cross-input total_functions drift {drift_pct:.2f}% exceeds limit {max_func_drift_pct:.2f}% "
                f"(min={min_fn}, max={max_fn})"
            )
            if strict_consistency:
                report_errors.append(msg)
            else:
                report_warnings.append(msg)

    for res in results:
        report_errors.extend(res.errors)
        report_warnings.extend(res.warnings)

    ok = len(report_errors) == 0 and all(r.valid for r in results)
    return ValidationReport(
        ok=ok,
        inputs=results,
        errors=report_errors,
        warnings=report_warnings,
        drift_pct=drift_pct,
    )


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def build_merge_command(
    llvm_profdata: Path,
    entries: Sequence[tuple[int, Path]],
    output_target: Path,
    *,
    failure_mode: str = "any",
    jobs: int = 4,
    sparse: bool = False,
) -> list[str]:
    cmd = [
        str(llvm_profdata),
        "merge",
        f"--failure-mode={failure_mode}",
        f"--num-threads={jobs}",
    ]
    if sparse:
        cmd.append("--sparse")
    cmd.append(f"--output={output_target}")
    for weight, path in entries:
        if weight == 1:
            cmd.append(str(path))
        else:
            cmd.append(f"--weighted-input={weight},{path}")
    return cmd


def merge_profiles(
    entries: Sequence[tuple[int, Path]],
    output: Path,
    llvm_profdata: Path,
    *,
    topn: int = 20,
    jobs: int = 4,
    sparse: bool = False,
    failure_mode: str = "any",
    min_functions: int = 100,
    min_total_count: int = 1000,
    min_max_count: int = 1,
    max_func_drift_pct: float = 25.0,
    check_staleness: bool = True,
    strict_staleness: bool = False,
    strict_consistency: bool = False,
    write_metadata: bool = True,
    dry_run: bool = False,
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    if jobs < 1:
        raise PrerequisiteError(f"--jobs must be >= 1 (got {jobs})")
    if not entries:
        raise PrerequisiteError("merge requires at least one positional or --weighted input")

    validation = validate_profiles(
        entries,
        llvm_profdata,
        min_functions=min_functions,
        min_total_count=min_total_count,
        min_max_count=min_max_count,
        max_func_drift_pct=max_func_drift_pct,
        check_staleness=check_staleness,
        strict_staleness=strict_staleness,
        strict_consistency=strict_consistency,
        topn=topn,
        repo_root=repo_root,
    )

    warnings = list(validation.warnings)
    if failure_mode == "any":
        if not validation.ok:
            raise ValidationFailure("; ".join(validation.errors))
        valid_entries = [(int(r.weight), Path(r.path)) for r in validation.inputs]
        valid_results = list(validation.inputs)
    else:
        valid_results = [r for r in validation.inputs if r.valid and r.summary is not None]
        invalid_results = [r for r in validation.inputs if not r.valid]
        for inv in invalid_results:
            warnings.extend(f"[filtered by failure-mode={failure_mode}] {err}" for err in inv.errors)
        if not valid_results:
            raise ValidationFailure(
                "Zero valid profile inputs remain after validation"
                + (f": {'; '.join(validation.errors)}" if validation.errors else "")
            )
        if strict_consistency and validation.drift_pct is not None and validation.drift_pct > max_func_drift_pct:
            raise ValidationFailure("; ".join(e for e in validation.errors if "drift" in e))
        valid_entries = [(int(r.weight), Path(r.path)) for r in valid_results]

    planned_cmd = build_merge_command(
        llvm_profdata,
        valid_entries,
        output,
        failure_mode=failure_mode,
        jobs=jobs,
        sparse=sparse,
    )

    if dry_run:
        return {
            "dry_run": True,
            "output": str(output),
            "command": planned_cmd,
            "warnings": warnings,
            "inputs": [asdict(r) for r in valid_results],
            "drift_pct": validation.drift_pct,
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)

        merge_cmd = build_merge_command(
            llvm_profdata,
            valid_entries,
            tmp_path,
            failure_mode=failure_mode,
            jobs=jobs,
            sparse=sparse,
        )
        try:
            subprocess.run(merge_cmd, text=True, capture_output=True, check=True)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "").strip()
            raise ValidationFailure(f"llvm-profdata merge failed: {detail}") from exc

        merged_summary = run_profdata_show(llvm_profdata, tmp_path, topn=topn)
        max_input_funcs = max(r.summary.total_functions for r in valid_results if r.summary is not None)
        max_input_count = max(r.summary.total_count for r in valid_results if r.summary is not None)
        required_funcs = max(min_functions, max_input_funcs)
        if merged_summary.total_functions < required_funcs:
            raise ValidationFailure(
                f"Merged profile total_functions={merged_summary.total_functions} < required {required_funcs}"
            )
        if merged_summary.total_count < max_input_count:
            raise ValidationFailure(
                f"Merged profile total_count={merged_summary.total_count} < max input total_count={max_input_count}"
            )

        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, output)
        merged_summary.path = str(output)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    rev, dirty, source_fp = git_state(repo_root)
    metadata = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_rev": rev,
        "git_dirty": dirty,
        "source_fingerprint": source_fp,
        "inputs": [
            {
                "path": r.path,
                "weight": r.weight,
                "sha256": r.summary.sha256 if r.summary else "",
                "size_bytes": r.summary.size_bytes if r.summary else 0,
                "total_functions": r.summary.total_functions if r.summary else 0,
                "total_count": r.summary.total_count if r.summary else 0,
            }
            for r in valid_results
        ],
        "merged": {
            "sha256": merged_summary.sha256,
            "size_bytes": merged_summary.size_bytes,
            "total_functions": merged_summary.total_functions,
            "total_blocks": merged_summary.total_blocks,
            "total_count": merged_summary.total_count,
            "max_function_count": merged_summary.max_function_count,
            "max_internal_block_count": merged_summary.max_internal_block_count,
            "top_functions": [asdict(tf) for tf in merged_summary.top_functions],
        },
    }
    meta_file = meta_path_for(output)
    if write_metadata:
        atomic_write_json(meta_file, metadata)

    return {
        "dry_run": False,
        "output": str(output),
        "metadata_path": str(meta_file) if write_metadata else None,
        "command": planned_cmd,
        "warnings": warnings,
        "merged": asdict(merged_summary),
        "metadata": metadata if write_metadata else None,
        "drift_pct": validation.drift_pct,
    }


def report_profile(
    profile_path: Path,
    llvm_profdata: Path,
    *,
    topn: int = 20,
    demangle: bool = True,
    check_staleness: bool = False,
    sdk_dir: Path | None = None,
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    if not profile_path.exists():
        raise PrerequisiteError(f"Profile path does not exist: {profile_path}")
    if not profile_path.is_file():
        raise PrerequisiteError(f"Profile path is not a regular file: {profile_path}")
    if profile_path.stat().st_size == 0:
        raise ValidationFailure(f"Profile file is empty (0 bytes): {profile_path}")

    summary = run_profdata_show(llvm_profdata, profile_path, topn=topn)
    if demangle and summary.top_functions:
        demangler = find_optional_demangler(sdk_dir=sdk_dir, repo_root=repo_root)
        demangled = demangle_names([tf.name for tf in summary.top_functions], demangler)
        for tf, dem in zip(summary.top_functions, demangled):
            tf.demangled = dem

    meta_file = meta_path_for(profile_path)
    meta_data: dict[str, Any] | None = None
    if meta_file.is_file():
        try:
            meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta_data = None

    stale_warnings: list[str] = []
    if check_staleness or meta_data is not None:
        stale_warnings = check_profile_staleness(profile_path, repo_root=repo_root)

    return {
        "summary": asdict(summary),
        "metadata_path": str(meta_file) if meta_file.is_file() else None,
        "metadata": meta_data,
        "staleness_warnings": stale_warnings,
    }


def detect_build_warnings(build_output: str) -> list[str]:
    warnings: list[str] = []
    for line in build_output.splitlines():
        if BUILD_WARNING_RE.match(line):
            warnings.append(line)
    return warnings


def check_recording_paths_bytes(executable: bytes) -> list[str]:
    leaked: list[str] = []
    for name in DEVELOPER_RECORDING_PATHS:
        if b"/data/mariachii/" + name in executable:
            leaked.append(name.decode("ascii"))
    return leaked


def verify_binary_artifact(
    stage: str,
    build_dir: Path,
    dist_app_dir: Path,
    *,
    expected_pgo_mode: str,
    expected_public_build: bool,
    expected_profile: Path | None = None,
    llvm_nm: Path | None = None,
    build_warnings: Sequence[str] = (),
    allow_warnings: bool = False,
) -> ArtifactVerification:
    errors: list[str] = []
    notes: list[str] = []

    if build_warnings and not allow_warnings:
        errors.append(f"Found {len(build_warnings)} compiler/CMake warning(s) during '{stage}' build")

    cache_path = build_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        errors.append(f"Missing CMakeCache.txt at {cache_path}")
    else:
        cache_lines = set(cache_path.read_text(encoding="utf-8", errors="replace").splitlines())
        expected_mode_line = f"MARIACHII_PGO_MODE:STRING={expected_pgo_mode}"
        if expected_mode_line not in cache_lines:
            errors.append(f"CMakeCache.txt missing '{expected_mode_line}'")

        pub_candidates = (
            {"MARIACHII_PUBLIC_BUILD:BOOL=ON", "MARIACHII_PUBLIC_BUILD:BOOL=1"}
            if expected_public_build
            else {"MARIACHII_PUBLIC_BUILD:BOOL=OFF", "MARIACHII_PUBLIC_BUILD:BOOL=0"}
        )
        if not (cache_lines & pub_candidates):
            errors.append(
                f"CMakeCache.txt missing expected MARIACHII_PUBLIC_BUILD ({sorted(pub_candidates)})"
            )

        if expected_pgo_mode == "use" and expected_profile is not None:
            prof_abs = str(expected_profile.resolve())
            expected_prof_lines = {
                f"MARIACHII_PGO_PROFILE:FILEPATH={expected_profile}",
                f"MARIACHII_PGO_PROFILE:FILEPATH={prof_abs}",
            }
            if not (cache_lines & expected_prof_lines):
                errors.append(
                    f"CMakeCache.txt missing MARIACHII_PGO_PROFILE:FILEPATH={expected_profile}"
                )

    elf_path = build_dir / "bin/mariachii-ps5"
    elf_size = 0
    elf_sha = ""
    if not elf_path.is_file():
        errors.append(f"Missing ELF executable at {elf_path}")
    else:
        elf_bytes = elf_path.read_bytes()
        elf_size = len(elf_bytes)
        elf_sha = hashlib.sha256(elf_bytes).hexdigest()

        if expected_public_build:
            leaked_paths = check_recording_paths_bytes(elf_bytes)
            for item in leaked_paths:
                errors.append(f"Developer recording path leaked in public binary: /data/mariachii/{item}")

        if llvm_nm is None:
            llvm_nm = find_tool("llvm-nm")
        try:
            symbols = subprocess.check_output([str(llvm_nm), "-C", str(elf_path)], text=True, errors="replace")
        except subprocess.CalledProcessError as exc:
            errors.append(f"llvm-nm failed on {elf_path}: {exc}")
            symbols = ""

        has_llvm_prof = "__llvm_profile_" in symbols
        has_prof_write = "__llvm_profile_write_file" in symbols
        if expected_pgo_mode == "gen":
            if not has_llvm_prof or not has_prof_write:
                errors.append(
                    f"PS5_PGO=gen binary {elf_path} must contain __llvm_profile_write_file symbols"
                )
        elif expected_pgo_mode == "use":
            if has_llvm_prof:
                errors.append(
                    f"PS5_PGO=use binary {elf_path} leaked __llvm_profile_ runtime symbols"
                )

        if expected_public_build and "DebugServer::Start(" in symbols:
            errors.append(f"Public build {elf_path} leaked DebugServer::Start( symbol")

    eboot_path = dist_app_dir / "eboot.bin"
    eboot_size = 0
    eboot_sha = ""
    if not eboot_path.is_file():
        errors.append(f"Missing staged executable at {eboot_path}")
    else:
        eboot_size = eboot_path.stat().st_size
        eboot_sha = sha256_file(eboot_path)

    stamp_path = dist_app_dir / ".mariachii_sha"
    if not stamp_path.is_file():
        errors.append(f"Missing staged SHA stamp at {stamp_path}")
    elif elf_sha:
        stamp = stamp_path.read_text(encoding="utf-8", errors="replace").strip()
        if stamp != elf_sha:
            errors.append(
                f"Stale staged eboot.bin: {stamp_path} ({stamp[:12]}) != {elf_path} ({elf_sha[:12]})"
            )
        else:
            notes.append(f"Verified .mariachii_sha matches {elf_path.name} ({elf_sha[:12]})")

    return ArtifactVerification(
        stage=stage,
        ok=len(errors) == 0,
        build_dir=str(build_dir),
        elf_path=str(elf_path),
        elf_size=elf_size,
        elf_sha256=elf_sha,
        eboot_path=str(eboot_path),
        eboot_size=eboot_size,
        eboot_sha256=eboot_sha,
        warnings_found=list(build_warnings),
        errors=errors,
        notes=notes,
    )


def mem_available_mib() -> int | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) // 1024
    return None


def build_stage_dir(repo_root: Path, pgo_mode: str, public_build: bool) -> Path:
    if public_build and pgo_mode == "use":
        return repo_root / "build/ps5-public-pgo-use"
    if public_build:
        return repo_root / "build/ps5-public"
    if pgo_mode == "gen":
        return repo_root / "build/ps5-pgo-gen"
    if pgo_mode == "use":
        return repo_root / "build/ps5-pgo-use"
    return repo_root / "build/ps5"


def plan_verify_build(
    *,
    mode: str = "compare",
    profile: Path | None = None,
    inputs: Sequence[tuple[int, Path]] = (),
    public_build: bool = False,
    ffmpeg_prefix: Path | None = None,
    jobs: int = 4,
    use_flock: bool = True,
    with_baseline: bool = False,
    repo_root: Path = ROOT,
) -> list[BuildStagePlan]:
    if jobs < 1:
        raise PrerequisiteError(f"--jobs must be >= 1 (got {jobs})")
    resolved_profile = profile if profile is not None else (repo_root / DEFAULT_PROFILE_REL)
    stages: list[tuple[str, str, bool]] = []
    if mode == "use-only":
        stages.append(("use", "use", public_build))
    elif mode == "compare":
        stages.append(("off", "off", False))
        stages.append(("use", "use", public_build))
    elif mode == "full":
        if with_baseline:
            stages.append(("off", "off", False))
        stages.append(("gen", "gen", False))
        stages.append(("use", "use", public_build))
    else:
        raise PrerequisiteError(f"Unsupported verify-build mode: {mode}")

    plans: list[BuildStagePlan] = []
    flock_bin = shutil.which("flock") if use_flock else None
    for stage_name, pgo_mode, stage_pub in stages:
        env: dict[str, str] = {
            "PS5_PGO": pgo_mode,
            "MARIACHII_PUBLIC_BUILD": "1" if stage_pub else "0",
            "JOBS": str(jobs),
        }
        if pgo_mode == "use":
            env["MARIACHII_PGO_PROFILE"] = str(resolved_profile)
        if ffmpeg_prefix is not None:
            env["MARIACHII_FFMPEG_PREFIX"] = str(ffmpeg_prefix)

        cmd = ["./tools/build.sh", f"-j{jobs}"]
        if flock_bin:
            cmd = [flock_bin, HEAVY_LOCK_PATH, *cmd]
        plans.append(
            BuildStagePlan(
                stage=stage_name,
                pgo_mode=pgo_mode,
                public_build=stage_pub,
                build_dir=str(build_stage_dir(repo_root, pgo_mode, stage_pub)),
                profile=str(resolved_profile) if pgo_mode == "use" else None,
                command=cmd,
                env=env,
            )
        )
    return plans


def verify_build(
    *,
    mode: str = "compare",
    inputs: Sequence[tuple[int, Path]] = (),
    profile: Path | None = None,
    public_build: bool = False,
    ffmpeg_prefix: Path | None = None,
    jobs: int = 4,
    use_flock: bool = True,
    with_baseline: bool = False,
    execute: bool = False,
    inspect_existing: bool = False,
    allow_warnings: bool = False,
    llvm_profdata_path: Path | None = None,
    llvm_nm_path: Path | None = None,
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    resolved_profile = profile if profile is not None else (repo_root / DEFAULT_PROFILE_REL)
    plans = plan_verify_build(
        mode=mode,
        profile=resolved_profile,
        inputs=inputs,
        public_build=public_build,
        ffmpeg_prefix=ffmpeg_prefix,
        jobs=jobs,
        use_flock=use_flock,
        with_baseline=with_baseline,
        repo_root=repo_root,
    )

    merge_plan: dict[str, Any] | None = None
    if inputs:
        profdata_tool = find_tool("llvm-profdata", explicit=llvm_profdata_path, repo_root=repo_root)
        merge_plan = merge_profiles(
            inputs,
            resolved_profile,
            profdata_tool,
            jobs=jobs,
            dry_run=not execute,
            repo_root=repo_root,
        )

    dist_app_dir = repo_root / "dist" / TITLE_ID
    artifacts: list[ArtifactVerification] = []
    all_errors: list[str] = []

    if execute:
        avail = mem_available_mib()
        if avail is not None and avail < MIN_MEM_AVAILABLE_MIB:
            raise PrerequisiteError(
                f"Insufficient MemAvailable ({avail} MiB < {MIN_MEM_AVAILABLE_MIB} MiB); refusing heavy build"
            )
        nm_tool = find_tool("llvm-nm", explicit=llvm_nm_path, repo_root=repo_root)
        for plan in plans:
            stage_env = os.environ.copy()
            stage_env.update(plan.env)
            proc = subprocess.run(
                plan.command,
                cwd=repo_root,
                env=stage_env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            warnings = detect_build_warnings(proc.stdout)
            if proc.returncode != 0:
                tail = "\n".join(proc.stdout.splitlines()[-30:])
                raise ValidationFailure(
                    f"Build stage '{plan.stage}' failed (rc={proc.returncode}):\n{tail}"
                )
            art = verify_binary_artifact(
                plan.stage,
                Path(plan.build_dir),
                dist_app_dir,
                expected_pgo_mode=plan.pgo_mode,
                expected_public_build=plan.public_build,
                expected_profile=resolved_profile if plan.pgo_mode == "use" else None,
                llvm_nm=nm_tool,
                build_warnings=warnings,
                allow_warnings=allow_warnings,
            )
            artifacts.append(art)
            all_errors.extend(art.errors)
    elif inspect_existing:
        nm_tool = find_tool("llvm-nm", explicit=llvm_nm_path, repo_root=repo_root)
        for plan in plans:
            bdir = Path(plan.build_dir)
            if (bdir / "CMakeCache.txt").is_file() or (bdir / "bin/mariachii-ps5").is_file():
                art = verify_binary_artifact(
                    plan.stage,
                    bdir,
                    dist_app_dir,
                    expected_pgo_mode=plan.pgo_mode,
                    expected_public_build=plan.public_build,
                    expected_profile=resolved_profile if plan.pgo_mode == "use" else None,
                    llvm_nm=nm_tool,
                    allow_warnings=allow_warnings,
                )
                artifacts.append(art)
                all_errors.extend(art.errors)

    deltas: dict[str, Any] | None = None
    by_stage = {a.stage: a for a in artifacts}
    baseline = by_stage.get("off") or by_stage.get("gen")
    pgo_use = by_stage.get("use")
    if baseline and pgo_use and baseline.elf_size > 0 and pgo_use.elf_size > 0:
        elf_diff = pgo_use.elf_size - baseline.elf_size
        eboot_diff = pgo_use.eboot_size - baseline.eboot_size
        deltas = {
            "baseline_stage": baseline.stage,
            "elf_bytes_delta": elf_diff,
            "elf_pct_delta": (elf_diff / baseline.elf_size) * 100.0,
            "eboot_bytes_delta": eboot_diff,
            "eboot_pct_delta": (eboot_diff / baseline.eboot_size) * 100.0 if baseline.eboot_size else 0.0,
        }

    ok = len(all_errors) == 0
    return {
        "ok": ok,
        "dry_run": not execute,
        "mode": mode,
        "profile": str(resolved_profile),
        "merge": merge_plan,
        "stages": [asdict(p) for p in plans],
        "artifacts": [asdict(a) for a in artifacts],
        "deltas": deltas,
        "errors": all_errors,
    }


def _print_validate(report: ValidationReport, as_json: bool) -> None:
    if as_json:
        print(json.dumps(asdict(report), indent=2))
        return
    for item in report.inputs:
        status = "OK" if item.valid else "FAIL"
        if item.summary:
            s = item.summary
            print(
                f"[{status}] {item.path}  level={s.instrumentation_level}  "
                f"funcs={s.total_functions}  blocks={s.total_blocks}  "
                f"total={s.total_count}  max_block={s.max_internal_block_count}"
            )
        else:
            print(f"[{status}] {item.path}")
        for w in item.warnings:
            print(f"  WARN: {w}", file=sys.stderr)
        for e in item.errors:
            print(f"  ERR:  {e}", file=sys.stderr)
    if report.drift_pct is not None:
        print(f"Cross-input function count drift: {report.drift_pct:.2f}%")
    for w in report.warnings:
        if not any(w in i.warnings for i in report.inputs):
            print(f"WARN: {w}", file=sys.stderr)
    for e in report.errors:
        if not any(e in i.errors for i in report.inputs):
            print(f"ERR:  {e}", file=sys.stderr)


def _print_merge(result: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, indent=2))
        return
    cmd_str = shlex.join(result["command"])
    if result["dry_run"]:
        print(f"[dry-run] Planned command: {cmd_str}")
        print(f"[dry-run] Output target:   {result['output']}")
    else:
        m = result["merged"]
        print(
            f"Merged -> {result['output']}  funcs={m['total_functions']}  "
            f"blocks={m['total_blocks']}  total={m['total_count']}  "
            f"sha256={m['sha256'][:12]}"
        )
        if result.get("metadata_path"):
            print(f"Metadata -> {result['metadata_path']}")
    for w in result.get("warnings", []):
        print(f"WARN: {w}", file=sys.stderr)


def _print_report(result: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, indent=2))
        return
    s = result["summary"]
    print(f"Profile: {s['path']}")
    print(
        f"Level: {s['instrumentation_level']} | Functions: {s['total_functions']} | "
        f"Blocks: {s['total_blocks']} | Total count: {s['total_count']}"
    )
    print(
        f"Max function count: {s['max_function_count']} | "
        f"Max internal block count: {s['max_internal_block_count']}"
    )
    if s["summary_percentiles"]:
        print("Concentration:")
        for cut in s["summary_percentiles"]:
            print(
                f"  {cut['blocks']:>6} blocks ({cut['blocks_pct']:>5.2f}%) "
                f"count >= {cut['min_count']:<12} -> {cut['total_count_pct']:>5.2f}% of total"
            )
    if s["top_functions"]:
        print(f"Top {len(s['top_functions'])} hot functions:")
        for idx, tf in enumerate(s["top_functions"], start=1):
            label = tf["demangled"] or tf["name"]
            print(f"  {idx:>2}. {tf['max_count']:>14}  {label}")
    if result.get("metadata_path"):
        meta = result.get("metadata") or {}
        print(
            f"Metadata: {result['metadata_path']} "
            f"(git_rev={str(meta.get('git_rev', 'unknown'))[:12]}, "
            f"created={meta.get('created_utc', 'unknown')})"
        )
    for w in result.get("staleness_warnings", []):
        print(f"WARN: {w}", file=sys.stderr)


def _print_verify_build(result: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, indent=2))
        return
    prefix = "[dry-run] " if result["dry_run"] else ""
    print(f"{prefix}verify-build mode={result['mode']} profile={result['profile']}")
    if result.get("merge"):
        _print_merge(result["merge"], as_json=False)
    for st in result["stages"]:
        env_str = " ".join(f"{k}={shlex.quote(v)}" for k, v in st["env"].items())
        print(f"  Stage [{st['stage']}] dir={st['build_dir']}")
        print(f"    {env_str} {shlex.join(st['command'])}")
    for art in result["artifacts"]:
        status = "PASS" if art["ok"] else "FAIL"
        print(
            f"  Verify [{art['stage']}] {status}: "
            f"elf={art['elf_size']}B ({art['elf_sha256'][:12]})  "
            f"eboot={art['eboot_size']}B ({art['eboot_sha256'][:12]})  "
            f"warnings={len(art['warnings_found'])}"
        )
        for note in art["notes"]:
            print(f"    {note}")
        for err in art["errors"]:
            print(f"    ERR: {err}", file=sys.stderr)
    if result.get("deltas"):
        d = result["deltas"]
        print(
            f"  Delta vs {d['baseline_stage']}: "
            f"elf {d['elf_bytes_delta']:+d}B ({d['elf_pct_delta']:+.2f}%), "
            f"eboot {d['eboot_bytes_delta']:+d}B ({d['eboot_pct_delta']:+.2f}%)"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pgo_pipeline.py",
        description="PS5_Mariachii reproducible PGO validation, merge, report, and build verification tool.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_val = sub.add_parser("validate", help="Validate one or more .profraw/.profdata files.")
    p_val.add_argument("inputs", nargs="+", help="Profile files or directories containing *.profraw/*.profdata.")
    p_val.add_argument("--min-functions", type=int, default=100)
    p_val.add_argument("--min-total-count", type=int, default=1000)
    p_val.add_argument("--min-max-count", type=int, default=1)
    p_val.add_argument("--max-func-drift-pct", type=float, default=25.0)
    p_val.add_argument("--reference-path", type=Path, default=None)
    p_val.add_argument("--no-staleness", action="store_true")
    p_val.add_argument("--strict-staleness", action="store_true")
    p_val.add_argument("--strict-consistency", action="store_true")
    p_val.add_argument("--topn", type=int, default=10)
    p_val.add_argument("--llvm-profdata", type=Path, default=None)
    p_val.add_argument("--json", action="store_true")

    p_merge = sub.add_parser("merge", help="Validate and atomically merge PGO profiles into .profdata.")
    p_merge.add_argument("inputs", nargs="*", help="Input .profraw/.profdata paths.")
    p_merge.add_argument("--weighted", action="append", default=[], metavar="WEIGHT,PATH",
                         help="Weighted input <positive_int>,<path> (repeatable).")
    p_merge.add_argument("-o", "--output", type=Path, default=ROOT / DEFAULT_PROFILE_REL)
    p_merge.add_argument("--topn", type=int, default=20)
    p_merge.add_argument("-j", "--jobs", type=int, default=4)
    p_merge.add_argument("--sparse", action="store_true")
    p_merge.add_argument("--failure-mode", choices=("any", "warn", "all"), default="any")
    p_merge.add_argument("--min-functions", type=int, default=100)
    p_merge.add_argument("--min-total-count", type=int, default=1000)
    p_merge.add_argument("--min-max-count", type=int, default=1)
    p_merge.add_argument("--max-func-drift-pct", type=float, default=25.0)
    p_merge.add_argument("--strict-staleness", action="store_true")
    p_merge.add_argument("--strict-consistency", action="store_true")
    p_merge.add_argument("--no-staleness", action="store_true")
    p_merge.add_argument("--no-metadata", action="store_true")
    p_merge.add_argument("--dry-run", action="store_true")
    p_merge.add_argument("--llvm-profdata", type=Path, default=None)
    p_merge.add_argument("--json", action="store_true")

    p_rep = sub.add_parser("report", help="Summarize hot functions and concentration for a profile.")
    p_rep.add_argument("profile", type=Path)
    p_rep.add_argument("--topn", type=int, default=20)
    p_rep.add_argument("--demangle", action=argparse.BooleanOptionalAction, default=True)
    p_rep.add_argument("--check-staleness", action="store_true")
    p_rep.add_argument("--llvm-profdata", type=Path, default=None)
    p_rep.add_argument("--json", action="store_true")

    p_vb = sub.add_parser("verify-build", help="Plan or execute PS5_PGO comparison and artifact checks.")
    p_vb.add_argument("--mode", choices=("full", "use-only", "compare"), default="compare")
    p_vb.add_argument("--inputs", nargs="+", default=[], help="Optional .profraw inputs to merge before PGO use.")
    p_vb.add_argument("--profile", type=Path, default=ROOT / DEFAULT_PROFILE_REL)
    p_vb.add_argument("--public-build", action="store_true")
    p_vb.add_argument("--ffmpeg-prefix", type=Path, default=None)
    p_vb.add_argument("-j", "--jobs", type=int, default=4)
    p_vb.add_argument("--flock", action=argparse.BooleanOptionalAction, default=True)
    p_vb.add_argument("--dry-run", action="store_true", help="Print build plan without executing (default).")
    p_vb.add_argument("--execute", action="store_true", help="Execute ./tools/build.sh stages and verify artifacts.")
    p_vb.add_argument("--with-baseline", action="store_true", help="Include PS5_PGO=off baseline in full mode.")
    p_vb.add_argument("--inspect-existing", action="store_true",
                      help="During dry-run, verify any existing build artifacts in target build dirs.")
    p_vb.add_argument("--allow-warnings", action="store_true")
    p_vb.add_argument("--llvm-profdata", type=Path, default=None)
    p_vb.add_argument("--llvm-nm", type=Path, default=None)
    p_vb.add_argument("--json", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.subcommand == "validate":
            tool = find_tool("llvm-profdata", explicit=args.llvm_profdata)
            paths = expand_profile_inputs(args.inputs)
            entries = [(1, p) for p in paths]
            report = validate_profiles(
                entries,
                tool,
                min_functions=args.min_functions,
                min_total_count=args.min_total_count,
                min_max_count=args.min_max_count,
                max_func_drift_pct=args.max_func_drift_pct,
                reference_path=args.reference_path,
                check_staleness=not args.no_staleness,
                strict_staleness=args.strict_staleness,
                strict_consistency=args.strict_consistency,
                topn=args.topn,
            )
            _print_validate(report, as_json=args.json)
            return 0 if report.ok else 1

        if args.subcommand == "merge":
            if not args.inputs and not args.weighted:
                raise PrerequisiteError("merge requires at least one positional input or --weighted argument")
            if args.jobs < 1:
                raise PrerequisiteError(f"--jobs must be >= 1 (got {args.jobs})")
            tool = find_tool("llvm-profdata", explicit=args.llvm_profdata)
            entries: list[tuple[int, Path]] = [(1, p) for p in expand_profile_inputs(args.inputs)]
            for spec in args.weighted:
                entries.append(parse_weighted_arg(spec))
            result = merge_profiles(
                entries,
                args.output,
                tool,
                topn=args.topn,
                jobs=args.jobs,
                sparse=args.sparse,
                failure_mode=args.failure_mode,
                min_functions=args.min_functions,
                min_total_count=args.min_total_count,
                min_max_count=args.min_max_count,
                max_func_drift_pct=args.max_func_drift_pct,
                check_staleness=not args.no_staleness,
                strict_staleness=args.strict_staleness,
                strict_consistency=args.strict_consistency,
                write_metadata=not args.no_metadata,
                dry_run=args.dry_run,
            )
            _print_merge(result, as_json=args.json)
            return 0

        if args.subcommand == "report":
            tool = find_tool("llvm-profdata", explicit=args.llvm_profdata)
            result = report_profile(
                args.profile,
                tool,
                topn=args.topn,
                demangle=args.demangle,
                check_staleness=args.check_staleness,
            )
            _print_report(result, as_json=args.json)
            return 0

        if args.subcommand == "verify-build":
            if args.dry_run and args.execute:
                raise PrerequisiteError("Cannot specify both --dry-run and --execute")
            if args.jobs < 1:
                raise PrerequisiteError(f"--jobs must be >= 1 (got {args.jobs})")
            entries = [(1, p) for p in expand_profile_inputs(args.inputs)] if args.inputs else []
            result = verify_build(
                mode=args.mode,
                inputs=entries,
                profile=args.profile,
                public_build=args.public_build,
                ffmpeg_prefix=args.ffmpeg_prefix,
                jobs=args.jobs,
                use_flock=args.flock,
                with_baseline=args.with_baseline,
                execute=args.execute,
                inspect_existing=args.inspect_existing,
                allow_warnings=args.allow_warnings,
                llvm_profdata_path=args.llvm_profdata,
                llvm_nm_path=args.llvm_nm,
            )
            _print_verify_build(result, as_json=args.json)
            return 0 if result["ok"] else 1

    except PgoPipelineError as exc:
        print(f"pgo_pipeline.py: {exc}", file=sys.stderr)
        return exc.exit_code

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
