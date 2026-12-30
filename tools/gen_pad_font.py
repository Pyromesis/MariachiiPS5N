#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Build Mariachii Sans from the Medium source in sources/fonts (fontTools and zstd)."""

import argparse
import hashlib
import io
import math
from pathlib import Path
import subprocess

from fontTools.pens.reverseContourPen import ReverseContourPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

ORIGINAL = "635d93d1131d791f2576de90b3bb0f7cdf61929906e8420a61b5f7f8e76420bb"
# Reserved PUA bank for DualSense physical glyphs (exact ui::PadMap::physical[0..15] order):
#   0xE200..0xE20F: Outline (Cross, Circle, Square, Triangle, L1, R1, L2, R2, Create, Options, L3, R3, Up, Down, Left, Right)
#   0xE210..0xE21F: Filled  (same physical order)
#   0xE220..0xE226: Split D-pad Outline (neutral, Up, Down, Left, Right, Up+Down, Left+Right)
#   0xE228..0xE22E: Split D-pad Filled  (same order)
#   0xE230..0xE233: Analog stick L/R Outline (E230/E231) & Filled (E232/E233)
#   0xE234..0xE237: 4-button diamond cluster (Right, Bottom, Top, Left)
DS_OUTLINE_BASE = 0xE200
DS_FILLED_BASE = 0xE210
DS_DPAD_OUTLINE_BASE = 0xE220
DS_DPAD_FILLED_BASE = 0xE228
DS_STICK_BASE = 0xE230
DS_CLUSTER_BASE = 0xE234


def box(pen, x, y, w, h, r):
    # Clockwise contour, with two quadratic arcs per corner.
    a, b = w / 2, h / 2
    r = min(r, a, b)
    pen.moveTo((x - a, y + b - r))
    for cx, cy, u, v in ((x-a+r, y+b-r, -r, 0), (x+a-r, y+b-r, 0, r),
                         (x+a-r, y-b+r, r, 0), (x-a+r, y-b+r, 0, -r)):
        if (v and a != r) or (u > 0 and b != r):
            pen.lineTo((cx+u, cy+v))
        k = 0.414214
        pen.qCurveTo((cx+u+k*v, cy+v-k*u), (cx+k*u+v, cy+k*v-u), (cx+v, cy-u))
    pen.closePath()


def polygon(pen, points):
    # Points must be ordered clockwise in Y-up TrueType space for filled ink.
    for i, pt in enumerate(points):
        (pen.lineTo if i else pen.moveTo)((round(pt[0]), round(pt[1])))
    pen.closePath()


def rounded_polygon(pen, points, radii):
    # Clockwise convex polygon with quadratic rounded corners.
    n = len(points)
    for i in range(n):
        p_prev = points[(i - 1) % n]
        p_cur = points[i]
        p_next = points[(i + 1) % n]
        r = radii[i]
        vx1, vy1 = p_prev[0] - p_cur[0], p_prev[1] - p_cur[1]
        vx2, vy2 = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
        l1 = math.hypot(vx1, vy1)
        l2 = math.hypot(vx2, vy2)
        d = min(r, l1 * 0.45, l2 * 0.45)
        start = (round(p_cur[0] + vx1 * d / l1), round(p_cur[1] + vy1 * d / l1))
        end = (round(p_cur[0] + vx2 * d / l2), round(p_cur[1] + vy2 * d / l2))
        if i == 0:
            pen.moveTo(start)
        else:
            pen.lineTo(start)
        pen.qCurveTo((round(p_cur[0]), round(p_cur[1])), end)
    pen.closePath()


def label(pen, font, text, x, y, limit):
    if text in "↑↓←→":
        dx, dy = [(0, 1), (0, -1), (-1, 0), (1, 0)]["↑↓←→".index(text)]
        points = [(-69, -223), (-69, 39), (-211, 39), (0, 241), (211, 39), (69, 39), (69, -223)]
        for i, (a, b) in enumerate(points):
            (pen.lineTo if i else pen.moveTo)((x + a*dy + b*dx, y - a*dx + b*dy))
        pen.closePath()
        return
    cmap, glyf = font.getBestCmap(), font["glyf"]
    chars = [glyf[cmap[ord(ch)]] for ch in text]
    width = sum(g.xMax - g.xMin for g in chars) + (len(chars)-1)*82
    scale = min(limit / width, 0.64)
    left = x - width * scale / 2
    for g in chars:
        drawing = TransformPen(pen, (scale, 0, 0, scale, left - scale*g.xMin,
                                     y - scale*(g.yMin + g.yMax)/2))
        g.draw(drawing, glyf)
        left += (g.xMax - g.xMin + 82)*scale


def button(font, text, filled, width, radius, limit=460):
    pen = TTGlyphPen(None)
    reverse = ReverseContourPen(pen)
    x, y = width / 2, 356
    box(pen, x, y, width-88, 872, radius)
    if not filled:
        box(reverse, x, y, width-228, 732, radius-70)
    label(reverse if filled else pen, font, text, x, y, limit)
    return pen.glyph(), width


def ds_face_button(shape, filled):
    pen = TTGlyphPen(None)
    reverse = ReverseContourPen(pen)
    width = 960
    x, y = width / 2, 356
    box(pen, x, y, width - 88, 872, 436)
    if not filled:
        box(reverse, x, y, width - 228, 732, 366)
    ink = reverse if filled else pen
    hole = pen if filled else reverse
    if shape == "cross":
        d, t, k = 152, 32, 64
        pts = [
            (x, y + k), (x + d - t, y + d + t), (x + d + t, y + d - t),
            (x + k, y), (x + d + t, y - (d - t)), (x + d - t, y - (d + t)),
            (x, y - k), (x - (d - t), y - (d + t)), (x - (d + t), y - (d - t)),
            (x - k, y), (x - (d + t), y + d - t), (x - (d - t), y + d + t),
        ]
        polygon(ink, pts)
    elif shape == "circle":
        box(ink, x, y, 424, 424, 212)
        box(hole, x, y, 264, 264, 132)
    elif shape == "square":
        box(ink, x, y, 376, 376, 22)
        box(hole, x, y, 220, 220, 6)
    elif shape == "triangle":
        cy = y - 22
        polygon(ink, [(x, cy + 228), (x + 218, cy - 148), (x - 218, cy - 148)])
        polygon(hole, [(x, cy + 80), (x + 90, cy - 74), (x - 90, cy - 74)])
    return pen.glyph(), width


def ds_bumper(font, text, filled):
    pen = TTGlyphPen(None)
    reverse = ReverseContourPen(pen)
    width = 1140
    x, y = width / 2, 356
    box(pen, x, y, 1036, 650, 280)
    if not filled:
        box(reverse, x, y, 896, 510, 210)
    label(reverse if filled else pen, font, text, x, y, 560)
    return pen.glyph(), width


def ds_trigger(font, text, filled):
    pen = TTGlyphPen(None)
    reverse = ReverseContourPen(pen)
    width = 1140
    x, y = width / 2, 356
    outer = [(x - 365, y + 420), (x + 365, y + 420), (x + 485, y - 420), (x - 485, y - 420)]
    inner = [(x - 292, y + 348), (x + 292, y + 348), (x + 404, y - 348), (x - 404, y - 348)]
    rounded_polygon(pen, outer, (220, 220, 120, 120))
    if not filled:
        rounded_polygon(reverse, inner, (160, 160, 72, 72))
    label(reverse if filled else pen, font, text, x, y - 30, 560)
    return pen.glyph(), width


def ds_system_button(kind, filled):
    pen = TTGlyphPen(None)
    reverse = ReverseContourPen(pen)
    width = 860
    x, y = width / 2, 356
    box(pen, x, y, 600, 860, 300)
    if not filled:
        box(reverse, x, y, 460, 720, 230)
    ink = reverse if filled else pen
    if kind == "options":
        for dy in (128, 0, -128):
            box(ink, x, y + dy, 284, 64, 28)
    else:
        # DualSense Create: three radiating burst lines above a subtle base mark.
        box(ink, x, y + 116, 62, 184, 28)
        for sign in (-1, 1):
            # Angled outer rays (+-32 deg from vertical).
            ang = math.radians(32 * sign)
            ux, uy = math.sin(ang), math.cos(ang)
            nx, ny = uy, -ux
            cx, cy = x + sign * 118, y + 66
            hl, hw = 86, 30
            pts = [
                (cx - ux * hl - nx * hw, cy - uy * hl - ny * hw),
                (cx + ux * hl - nx * hw, cy + uy * hl - ny * hw),
                (cx + ux * hl + nx * hw, cy + uy * hl + ny * hw),
                (cx - ux * hl + nx * hw, cy - uy * hl + ny * hw),
            ]
            # Ensure clockwise ordering regardless of sign.
            area = sum(pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1] for i in range(4))
            if area > 0:
                pts.reverse()
            polygon(ink, pts)
        box(ink, x, y - 142, 236, 76, 38)
    return pen.glyph(), width


def ds_stick(font, text, filled):
    pen = TTGlyphPen(None)
    reverse = ReverseContourPen(pen)
    width = 1000
    x, y = width / 2, 356
    box(pen, x, y, 900, 900, 450)
    if not filled:
        box(reverse, x, y, 768, 768, 384)
    label(reverse if filled else pen, font, text, x, y, 520 if len(text) > 1 else 420)
    return pen.glyph(), width


def ds_dpad(active, filled):
    pen = TTGlyphPen(None)
    reverse = ReverseContourPen(pen)
    cx, cy = 510, 356
    # Four separate DualSense pointed petals (0=Up, 1=Down, 2=Left, 3=Right).
    base_outer = [(-120, 444), (120, 444), (120, 224), (0, 108), (-120, 224)]
    base_inner = [(-62, 386), (62, 386), (62, 248), (0, 188), (-62, 248)]

    def rot(pts, direction):
        if direction == 0:
            return [(cx + px, cy + py) for px, py in pts]
        if direction == 1:
            return [(cx - px, cy - py) for px, py in pts]
        if direction == 2:
            return [(cx - py, cy + px) for px, py in pts]
        return [(cx + py, cy - px) for px, py in pts]

    for direction in range(4):
        is_active = direction in active
        polygon(pen, rot(base_outer, direction))
        # In Outline mode: active petals are solid, inactive petals are hollowed.
        # In Filled mode: neutral (no active) fills all 4 petals; directional highlights
        # keep active petals solid with a subtle arrow cutout and hollow inactive petals
        # so the active direction stays unmistakable at small font sizes.
        if not is_active and (not filled or active):
            polygon(reverse, rot(base_inner, direction))
        elif is_active and filled:
            dx, dy = ((0, 1), (0, -1), (-1, 0), (1, 0))[direction]
            target = TransformPen(reverse, (0.28, 0, 0, 0.28, cx + dx * 296, cy + dy * 296))
            label(target, None, "↑↓←→"[direction], 0, 0, 0)
    return pen.glyph(), 1020


def cluster(active):
    pen = TTGlyphPen(None)
    for i, (x, y) in enumerate(((805, 356), (510, 61), (510, 651), (215, 356))):
        box(pen, x, y, 364, 364, 182)
        if i not in active:
            box(ReverseContourPen(pen), x, y, 232, 232, 116)
    return pen.glyph(), 1020


def ds_physical_glyph(font, phys_idx, filled):
    if phys_idx == 0:
        return ds_face_button("cross", filled)
    if phys_idx == 1:
        return ds_face_button("circle", filled)
    if phys_idx == 2:
        return ds_face_button("square", filled)
    if phys_idx == 3:
        return ds_face_button("triangle", filled)
    if phys_idx == 4:
        return ds_bumper(font, "L1", filled)
    if phys_idx == 5:
        return ds_bumper(font, "R1", filled)
    if phys_idx == 6:
        return ds_trigger(font, "L2", filled)
    if phys_idx == 7:
        return ds_trigger(font, "R2", filled)
    if phys_idx == 8:
        return ds_system_button("create", filled)
    if phys_idx == 9:
        return ds_system_button("options", filled)
    if phys_idx == 10:
        return ds_stick(font, "L3", filled)
    if phys_idx == 11:
        return ds_stick(font, "R3", filled)
    return button(font, "↑↓←→"[phys_idx - 12], filled, 960, 436)


def symbols(font):
    # Public input assignments, no firmware font data:
    # https://gist.github.com/offalynne/74445027027fc8dd0e789ba42f143470
    # Default NintendoExt PUA slots carry DualSense default (Circle=A, Cross=B, Triangle=X, Square=Y);
    # IpcHle dynamically remaps cmap entries from DS_OUTLINE_BASE/DS_FILLED_BASE to match ui::PadMap.
    dpad_states = ((), (0,), (1,), (2,), (3,), (0, 1), (2, 3))
    for base, filled in ((0xE0A0, False), (0xE0E0, True)):
        # A->Circle(1), B->Cross(0), X->Triangle(3), Y->Square(2), L->L1(4), R->R1(5), ZL->L2(6), ZR->R2(7)
        for i, phys in enumerate((1, 0, 3, 2, 4, 5, 6, 7)):
            yield base + i, ds_physical_glyph(font, phys, filled)
        for i, code in enumerate(("SL", "SR")):
            yield base + 8 + i, button(font, code, filled, 1320, 190, 820)
        for i in range(4):
            yield (0xE0EB if filled else 0xE0AF) + i, ds_physical_glyph(font, 12 + i, filled)
        # + -> Options(9), - -> Create(8) (both regular and alternate slots)
        for i, phys in enumerate((9, 8, 9, 8)):
            yield (0xE0EF if filled else 0xE0B3) + i, ds_physical_glyph(font, phys, filled)
        # Generic stick, L stick, R stick, generic click, L3 click, R3 click
        yield (0xE100 if filled else 0xE0C0), button(font, "•", filled, 960, 436)
        yield (0xE101 if filled else 0xE0C1), ds_stick(font, "L", filled)
        yield (0xE102 if filled else 0xE0C2), ds_stick(font, "R", filled)
        yield (0xE103 if filled else 0xE0C3), button(font, "↓", filled, 960, 436)
        yield (0xE104 if filled else 0xE0C4), ds_physical_glyph(font, 10, filled)
        yield (0xE105 if filled else 0xE0C5), ds_physical_glyph(font, 11, filled)
        for i, active in enumerate(dpad_states):
            yield (0xE110 if filled else 0xE0D0) + i, ds_dpad(active, filled)

    for i, active in enumerate(((), (0,), (1,), (2,), (3,))):
        yield 0xE0AA + i, cluster(active)
    for code, active in ((0xE0EA, range(4)), (0xE0CB, (0, 3)), (0xE0CE, (1, 2))):
        yield code, cluster(active)

    # DualSense physical glyph bank used by IpcHle for dynamic per-button PadMap cmap remapping.
    for phys in range(16):
        yield DS_OUTLINE_BASE + phys, ds_physical_glyph(font, phys, False)
        yield DS_FILLED_BASE + phys, ds_physical_glyph(font, phys, True)
    for i, active in enumerate(dpad_states):
        yield DS_DPAD_OUTLINE_BASE + i, ds_dpad(active, False)
        yield DS_DPAD_FILLED_BASE + i, ds_dpad(active, True)
    yield DS_STICK_BASE + 0, ds_stick(font, "L", False)
    yield DS_STICK_BASE + 1, ds_stick(font, "R", False)
    yield DS_STICK_BASE + 2, ds_stick(font, "L", True)
    yield DS_STICK_BASE + 3, ds_stick(font, "R", True)
    for i, active in enumerate(((0,), (1,), (2,), (3,))):
        yield DS_CLUSTER_BASE + i, cluster(active)


def generate(source):
    if hashlib.sha256(source).hexdigest() != ORIGINAL:
        raise ValueError("Expected the unmodified Noto Sans Medium 2.015 from the source package")
    font = TTFont(io.BytesIO(source), recalcTimestamp=False)
    names = {1: "Mariachii Sans", 2: "Regular", 3: "Mariachii Sans 1.0", 4: "Mariachii Sans",
             6: "MariachiiSans", 16: "Mariachii Sans", 17: "Regular"}
    for record in font["name"].names:
        if record.nameID in names:
            record.string = names[record.nameID].encode(record.getEncoding())
    for code, (glyph, advance) in symbols(font):
        name = f"uni{code:04X}"
        glyph.recalcBounds(font["glyf"])
        font["glyf"][name] = glyph
        font["hmtx"][name] = (advance, glyph.xMin)
        for table in font["cmap"].tables:
            if table.isUnicode() and table.format in (4, 12):
                if code in table.cmap and table.cmap[code] != name:
                    raise ValueError(f"Existing mapping for {name}")
                table.cmap[code] = name
    output = io.BytesIO()
    font.save(output)
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("medium", type=Path)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    result = generate(options.medium.read_bytes())
    # Both consumers check the declared size before allocating the output.
    options.out.write_bytes(subprocess.run(["zstd", "-q", "-19", "-c", f"--stream-size={len(result)}"], input=result,
                                           check=True, stdout=subprocess.PIPE).stdout)
