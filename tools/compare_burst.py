#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Measure adjacent and even/odd RGB differences in a numbered TCP burst."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def temporal_changes(region, threshold):
    """Flag candidate one-frame reversals and persistent two-frame oscillation."""
    delta = np.abs(np.diff(region, axis=0)).max(axis=-1)
    changes = (delta > threshold).sum(axis=1)
    if len(region) < 4:
        return changes, None, None
    # The neighbors must agree. Edges sweeping through a pixel usually have
    # only one large step, or keep moving between the two outer samples.
    returned = np.abs(region[2:] - region[:-2]).max(axis=-1) <= threshold // 4
    reversals = (delta[1:] > threshold) & (delta[:-1] > threshold) & returned
    persistent = reversals.all(axis=0)
    return changes, reversals.sum(axis=1), persistent


def _grid_edges(size, parts):
    return [(i * size // parts, (i + 1) * size // parts) for i in range(parts)]


def compute_quadrant_breakdown(region, mask, threshold):
    """Compute flicker/change metrics over 2x2 quadrants and 4x4 grid cells."""
    height, width = mask.shape
    mask_id = np.full((height, width), -1, dtype=np.int64)
    mask_id[mask] = np.arange(int(mask.sum()), dtype=np.int64)

    delta = np.abs(np.diff(region, axis=0)).max(axis=-1)
    adj_bool = delta > threshold
    alternating = np.abs(region[::2].mean(axis=0) - region[1::2].mean(axis=0)).max(axis=-1)
    eo_bool = alternating > threshold

    if len(region) >= 4:
        returned = np.abs(region[2:] - region[:-2]).max(axis=-1) <= threshold // 4
        rev_bool = (delta[1:] > threshold) & (delta[:-1] > threshold) & returned
        persistent = rev_bool.all(axis=0)
    else:
        rev_bool = None
        persistent = None

    def summarize_box(x0, y0, x1, y1):
        idx = mask_id[y0:y1, x0:x1]
        idx = idx[idx >= 0]
        if len(idx) == 0:
            return {
                "bounds": [int(x0), int(y0), int(x1), int(y1)],
                "pixel_count": 0,
                "peak_adjacent_changes": 0,
                "even_odd_mean_changes": 0,
                "peak_reversals": None if rev_bool is None else 0,
                "persistent_alternating_pixels": None if persistent is None else 0,
            }
        return {
            "bounds": [int(x0), int(y0), int(x1), int(y1)],
            "pixel_count": int(len(idx)),
            "peak_adjacent_changes": int(adj_bool[:, idx].sum(axis=1).max()),
            "even_odd_mean_changes": int(eo_bool[idx].sum()),
            "peak_reversals": None if rev_bool is None else int(rev_bool[:, idx].sum(axis=1).max()),
            "persistent_alternating_pixels": None if persistent is None else int(persistent[idx].sum()),
        }

    names_2x2 = (("TL", "TR"), ("BL", "BR"))
    y2 = _grid_edges(height, 2)
    x2 = _grid_edges(width, 2)
    grid_2x2 = {}
    for ry, (y0, y1) in enumerate(y2):
        for rx, (x0, x1) in enumerate(x2):
            grid_2x2[names_2x2[ry][rx]] = summarize_box(x0, y0, x1, y1)

    y4 = _grid_edges(height, 4)
    x4 = _grid_edges(width, 4)
    grid_4x4 = {}
    for ry, (y0, y1) in enumerate(y4):
        for rx, (x0, x1) in enumerate(x4):
            grid_4x4[f"r{ry}c{rx}"] = summarize_box(x0, y0, x1, y1)

    return {"grid_2x2": grid_2x2, "grid_4x4": grid_4x4}


def analyze_burst(directory, threshold=32, region_box=None, exclude_box=None):
    """Load consecutive frame_*.png files and compute burst metrics."""
    candidates = list(Path(directory).glob("frame_*.png"))
    parsed = []
    for p in candidates:
        suffix = p.stem[6:]
        if not suffix.isdigit():
            raise ValueError(f"non-numeric frame filename: {p.name}")
        parsed.append((int(suffix), p))
    parsed.sort(key=lambda item: item[0])
    ids = [fid for fid, _ in parsed]
    files = [p for _, p in parsed]
    if len(ids) < 2 or len(ids) % 2 or ids != list(range(ids[0], ids[0] + len(ids))):
        raise ValueError("need an even number of consecutive frame IDs")
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be in 0..255")

    frames = []
    for path in files:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.int16)
            if frames and arr.shape != frames[0].shape:
                raise ValueError("mismatched frame dimensions")
            frames.append(arr)
    pixels = np.stack(frames)
    height, width = pixels.shape[1:3]
    mask = np.zeros((height, width), dtype=bool)
    for box, include in [(region_box or (0, 0, width, height), True), (exclude_box, False)]:
        if box is None:
            continue
        x, y, w, h = box
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
            raise ValueError("rectangle outside frame")
        mask[y:y + h, x:x + w] = include
    if not mask.any():
        raise ValueError("empty measurement region")

    region = pixels[:, mask]
    changes, reversals, persistent = temporal_changes(region, threshold)
    alternating = np.abs(region[::2].mean(axis=0) - region[1::2].mean(axis=0)).max(axis=-1)
    eo_changes = int((alternating > threshold).sum())
    identical = [int(ids[i + 1]) for i in np.flatnonzero((region[1:] == region[:-1]).all(axis=(1, 2)))]

    peak_adj = int(changes.max())
    peak_adj_frame = int(ids[1 + int(np.argmax(changes))])

    peak_rev = None
    peak_rev_frame = None
    persistent_count = None
    alt_bounds = None
    if reversals is not None:
        peak_rev = int(reversals.max())
        peak_rev_frame = int(ids[1 + int(np.argmax(reversals))])
        persistent_count = int(persistent.sum())
        if persistent.any():
            y, x = np.nonzero(mask)
            alt_bounds = [
                int(x[persistent].min()),
                int(y[persistent].min()),
                int(x[persistent].max()),
                int(y[persistent].max()),
            ]

    quadrant_breakdown = compute_quadrant_breakdown(region, mask, threshold)
    return {
        "frames": [int(i) for i in ids],
        "pixel_count": int(mask.sum()),
        "threshold": int(threshold),
        "peak_adjacent_changes": peak_adj,
        "peak_adjacent_frame": peak_adj_frame,
        "even_odd_mean_changes": eo_changes,
        "identical_frames": identical,
        "peak_reversals": peak_rev,
        "peak_reversal_frame": peak_rev_frame,
        "persistent_alternating_pixels": persistent_count,
        "alternating_bounds": alt_bounds,
        "quadrant_breakdown": quadrant_breakdown,
    }


def evaluate_flicker_limits(
    summary,
    *,
    fail_on_flicker=False,
    max_persistent=None,
    max_reversals=None,
):
    """Evaluate threshold flags cleanly, handling 2-frame bursts (None metrics)."""
    violations = []
    peak_rev = summary["peak_reversals"]
    pers = summary["persistent_alternating_pixels"]
    eo = summary["even_odd_mean_changes"]

    if max_persistent is not None and pers is not None and pers > max_persistent:
        violations.append(f"persistent_alternating_pixels={pers} > max_persistent={max_persistent}")
    if max_reversals is not None and peak_rev is not None and peak_rev > max_reversals:
        violations.append(f"peak_reversals={peak_rev} > max_reversals={max_reversals}")
    if fail_on_flicker:
        if len(summary["frames"]) >= 4:
            if (pers is not None and pers > 0) or (peak_rev is not None and peak_rev > 0):
                violations.append(
                    f"flicker detected (peak_reversals={peak_rev}, persistent_alternating_pixels={pers})"
                )
        elif eo > 0:
            violations.append(f"2-frame even/odd difference detected (even_odd_mean_changes={eo})")
    return violations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--threshold", type=int, default=32)
    parser.add_argument("--region", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--exclude", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON summary")
    parser.add_argument("--quadrants", action="store_true", help="print 2x2 and 4x4 grid region breakdown")
    parser.add_argument("--fail-on-flicker", action="store_true", help="exit 1 if flicker is detected")
    parser.add_argument("--max-persistent", type=int, default=None, help="exit 1 if persistent alternating pixels exceed N")
    parser.add_argument("--max-reversals", type=int, default=None, help="exit 1 if peak reversals exceed N")
    args = parser.parse_args(argv)

    if args.max_persistent is not None and args.max_persistent < 0:
        parser.error("--max-persistent must be >= 0")
    if args.max_reversals is not None and args.max_reversals < 0:
        parser.error("--max-reversals must be >= 0")

    try:
        summary = analyze_burst(
            args.directory,
            threshold=args.threshold,
            region_box=tuple(args.region) if args.region else None,
            exclude_box=tuple(args.exclude) if args.exclude else None,
        )
    except ValueError as exc:
        parser.error(str(exc))

    violations = evaluate_flicker_limits(
        summary,
        fail_on_flicker=args.fail_on_flicker,
        max_persistent=args.max_persistent,
        max_reversals=args.max_reversals,
    )

    if args.json:
        out = dict(summary)
        if args.fail_on_flicker or args.max_persistent is not None or args.max_reversals is not None:
            out["violations"] = violations
        print(json.dumps(out, indent=2))
    else:
        ids = summary["frames"]
        print(f"frames {ids[0]}..{ids[-1]}, {summary['pixel_count']} pixels, threshold >{summary['threshold']}")
        print(f"peak adjacent changes {summary['peak_adjacent_changes']} (frame {summary['peak_adjacent_frame']}), "
              f"even/odd mean changes {summary['even_odd_mean_changes']}")
        print(f"identical to preceding frame in region: {summary['identical_frames']}")
        if summary["peak_reversals"] is not None:
            print(f"peak reversals {summary['peak_reversals']} at frame {summary['peak_reversal_frame']}, "
                  f"persistent alternating pixels {summary['persistent_alternating_pixels']}")
            if summary["alternating_bounds"] is not None:
                x0, y0, x1, y1 = summary["alternating_bounds"]
                print(f"alternating bounds ({x0}, {y0})..({x1}, {y1})")

        pers_val = summary["persistent_alternating_pixels"] or 0
        if args.quadrants or pers_val > 0 or summary["peak_adjacent_changes"] > 0:
            q2 = summary["quadrant_breakdown"]["grid_2x2"]
            parts = []
            for name in ("TL", "TR", "BL", "BR"):
                cell = q2[name]
                parts.append(
                    f"{name}(adj={cell['peak_adjacent_changes']},eo={cell['even_odd_mean_changes']},"
                    f"rev={cell['peak_reversals']},pers={cell['persistent_alternating_pixels']})"
                )
            print("quadrants 2x2: " + " ".join(parts))
            if args.quadrants:
                q4 = summary["quadrant_breakdown"]["grid_4x4"]
                active = [
                    f"{k}(adj={v['peak_adjacent_changes']},eo={v['even_odd_mean_changes']},"
                    f"rev={v['peak_reversals']},pers={v['persistent_alternating_pixels']})"
                    for k, v in q4.items()
                    if v["peak_adjacent_changes"] > 0
                    or v["even_odd_mean_changes"] > 0
                    or (v["peak_reversals"] or 0) > 0
                    or (v["persistent_alternating_pixels"] or 0) > 0
                ]
                print("quadrants 4x4 active: " + (" ".join(active) if active else "(none)"))

        if violations:
            for v in violations:
                print(f"FLICKER VIOLATION: {v}", file=sys.stderr)

    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
