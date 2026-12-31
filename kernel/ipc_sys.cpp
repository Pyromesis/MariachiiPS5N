// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_sys.h"
#include "kernel/clock_domains.h"
#include "kernel/ipc_hle.h"
#include "memory/guest_memory.h"
#include "kernel/ipc_hle_internal.h"
#include "loader/system_archive.h"
#include "loader/title_language.h"
#include "platform/ps5/log.h"
#include "ui/assets.h"
#include <zstd.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>

namespace mariachii::kernel {
using namespace ipc_internal;

namespace {
uint16_t SfntBe16(const uint8_t* p) {
    return static_cast<uint16_t>((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}
uint32_t SfntBe32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) |
           (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}
void SfntPutBe16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[1] = static_cast<uint8_t>(v & 0xFFu);
}
void SfntPutBe32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}
uint32_t SfntChecksum(const uint8_t* data, size_t len) {
    uint32_t sum = 0u;
    const size_t n4 = len & ~size_t(3u);
    for (size_t i = 0; i < n4; i += 4u) sum += SfntBe32(data + i);
    if (n4 < len) {
        uint8_t tail[4]{};
        std::memcpy(tail, data + n4, len - n4);
        sum += SfntBe32(tail);
    }
    return sum;
}
std::vector<uint8_t> BuildFormat4Cmap(const std::vector<uint16_t>& bmp_map) {
    struct Seg { uint16_t start, end; int32_t delta; };
    std::vector<Seg> segs;
    uint32_t cp = 0u;
    while (cp < 0xFFFFu) {
        const uint16_t gid = bmp_map[cp];
        if (gid == 0u) { ++cp; continue; }
        const int32_t delta = (static_cast<int32_t>(gid) - static_cast<int32_t>(cp)) & 0xFFFF;
        uint32_t end = cp;
        while (end + 1u < 0xFFFFu && bmp_map[end + 1u] != 0u &&
               ((static_cast<int32_t>(bmp_map[end + 1u]) - static_cast<int32_t>(end + 1u)) & 0xFFFF) == delta) {
            ++end;
        }
        segs.push_back({static_cast<uint16_t>(cp), static_cast<uint16_t>(end), delta});
        cp = end + 1u;
    }
    segs.push_back({0xFFFFu, 0xFFFFu, 1});
    const uint16_t seg_count = static_cast<uint16_t>(segs.size());
    const uint16_t seg_count_x2 = static_cast<uint16_t>(seg_count * 2u);
    uint16_t pow2 = 1u, entry_sel = 0u;
    while (static_cast<uint32_t>(pow2) * 2u <= seg_count) { pow2 = static_cast<uint16_t>(pow2 * 2u); ++entry_sel; }
    const uint16_t search_range = static_cast<uint16_t>(pow2 * 2u);
    const uint16_t range_shift = static_cast<uint16_t>(seg_count_x2 - search_range);
    const uint16_t sub_len = static_cast<uint16_t>(16u + static_cast<uint32_t>(seg_count) * 8u);
    // cmap header (4B) + 2 encoding records (16B) + format 4 subtable (sub_len)
    std::vector<uint8_t> out(20u + sub_len, 0u);
    SfntPutBe16(out.data() + 0, 0u);   // version
    SfntPutBe16(out.data() + 2, 2u);   // numTables
    // Encoding record 0: Unicode 2.0+ BMP (platform=0, encoding=3)
    SfntPutBe16(out.data() + 4, 0u);
    SfntPutBe16(out.data() + 6, 3u);
    SfntPutBe32(out.data() + 8, 20u);
    // Encoding record 1: Windows Unicode BMP (platform=3, encoding=1)
    SfntPutBe16(out.data() + 12, 3u);
    SfntPutBe16(out.data() + 14, 1u);
    SfntPutBe32(out.data() + 16, 20u);
    uint8_t* sub = out.data() + 20u;
    SfntPutBe16(sub + 0, 4u);
    SfntPutBe16(sub + 2, sub_len);
    SfntPutBe16(sub + 4, 0u); // language
    SfntPutBe16(sub + 6, seg_count_x2);
    SfntPutBe16(sub + 8, search_range);
    SfntPutBe16(sub + 10, entry_sel);
    SfntPutBe16(sub + 12, range_shift);
    size_t off_end = 14u;
    size_t off_start = off_end + seg_count_x2 + 2u; // + reservedPad
    size_t off_delta = off_start + seg_count_x2;
    size_t off_range = off_delta + seg_count_x2;
    for (size_t i = 0; i < segs.size(); ++i) {
        SfntPutBe16(sub + off_end + i * 2u, segs[i].end);
        SfntPutBe16(sub + off_start + i * 2u, segs[i].start);
        SfntPutBe16(sub + off_delta + i * 2u, static_cast<uint16_t>(segs[i].delta & 0xFFFF));
        SfntPutBe16(sub + off_range + i * 2u, 0u);
    }
    return out;
}
void FinalizeSfntChecksums(std::vector<uint8_t>& sfnt, uint32_t head_off) {
    while ((sfnt.size() & 3u) != 0u) sfnt.push_back(0u);
    if (head_off + 12u <= sfnt.size()) {
        SfntPutBe32(sfnt.data() + head_off + 8u, 0u);
        const uint32_t adj = 0xB1B0AFBAu - SfntChecksum(sfnt.data(), sfnt.size());
        SfntPutBe32(sfnt.data() + head_off + 8u, adj);
    }
}
void AugmentPlFontCmap(std::vector<uint8_t>& font, const ui::PadMap& button_map) {
    if (font.size() < 12u) return;
    const uint32_t sfnt_ver = SfntBe32(font.data());
    if (sfnt_ver != 0x00010000u && sfnt_ver != 0x4F54544Fu) return;
    const uint16_t num_tables = SfntBe16(font.data() + 4u);
    if (12u + static_cast<size_t>(num_tables) * 16u > font.size()) return;
    uint32_t head_off = 0u, head_len = 0u, maxp_off = 0u, maxp_len = 0u;
    uint32_t cmap_off = 0u, cmap_len = 0u, cmap_dir_off = 0u;
    for (uint16_t i = 0; i < num_tables; ++i) {
        const size_t doff = 12u + static_cast<size_t>(i) * 16u;
        const uint32_t tag = SfntBe32(font.data() + doff);
        const uint32_t off = SfntBe32(font.data() + doff + 8u);
        const uint32_t len = SfntBe32(font.data() + doff + 12u);
        if (off + len > font.size()) return;
        if (tag == 0x68656164u) { head_off = off; head_len = len; }       // 'head'
        else if (tag == 0x6D617870u) { maxp_off = off; maxp_len = len; }  // 'maxp'
        else if (tag == 0x636D6170u) { cmap_off = off; cmap_len = len; cmap_dir_off = static_cast<uint32_t>(doff); } // 'cmap'
    }
    if (head_len < 54u || maxp_len < 6u || cmap_len < 4u || cmap_dir_off == 0u) return;
    const uint16_t num_glyphs = SfntBe16(font.data() + maxp_off + 4u);
    if (num_glyphs <= 1u) return;
    const uint8_t* cmap = font.data() + cmap_off;
    const uint16_t n_enc = SfntBe16(cmap + 2u);
    if (4u + static_cast<size_t>(n_enc) * 8u > cmap_len) return;
    uint32_t best_sub = 0u, best_score = 0u;
    for (uint16_t i = 0; i < n_enc; ++i) {
        const uint16_t pid = SfntBe16(cmap + 4u + i * 8u);
        const uint16_t eid = SfntBe16(cmap + 6u + i * 8u);
        const uint32_t soff = SfntBe32(cmap + 8u + i * 8u);
        if (soff + 4u > cmap_len) continue;
        const uint16_t fmt = SfntBe16(cmap + soff);
        if (fmt != 4u && fmt != 12u) continue;
        uint32_t score = 0u;
        if (pid == 3u && eid == 1u && fmt == 4u) score = 3u;
        else if (pid == 0u && (eid == 3u || eid == 4u)) score = 2u;
        else if (pid == 3u && eid == 10u && fmt == 12u) score = 1u;
        if (score > best_score) { best_score = score; best_sub = soff; }
    }
    if (best_score == 0u) return;
    std::vector<uint16_t> bmp(65536u, 0u);
    const uint8_t* sub = cmap + best_sub;
    const uint32_t sub_avail = cmap_len - best_sub;
    const uint16_t fmt = SfntBe16(sub);
    if (fmt == 4u && sub_avail >= 16u) {
        const uint16_t seg_x2 = SfntBe16(sub + 6u);
        const uint16_t seg_n = static_cast<uint16_t>(seg_x2 / 2u);
        const size_t off_end = 14u;
        const size_t off_start = off_end + seg_x2 + 2u;
        const size_t off_delta = off_start + seg_x2;
        const size_t off_range = off_delta + seg_x2;
        if (off_range + seg_x2 <= sub_avail) {
            for (uint16_t i = 0; i < seg_n; ++i) {
                const uint16_t ec = SfntBe16(sub + off_end + i * 2u);
                const uint16_t sc = SfntBe16(sub + off_start + i * 2u);
                const int16_t delta = static_cast<int16_t>(SfntBe16(sub + off_delta + i * 2u));
                const uint16_t ro = SfntBe16(sub + off_range + i * 2u);
                if (sc == 0xFFFFu && ec == 0xFFFFu) break;
                for (uint32_t cp = sc; cp <= ec && cp < 0xFFFFu; ++cp) {
                    uint16_t gid = 0u;
                    if (ro == 0u) {
                        gid = static_cast<uint16_t>((static_cast<int32_t>(cp) + delta) & 0xFFFF);
                    } else {
                        const size_t goff = off_range + i * 2u + ro + (cp - sc) * 2u;
                        if (goff + 2u <= sub_avail) {
                            gid = SfntBe16(sub + goff);
                            if (gid != 0u) gid = static_cast<uint16_t>((static_cast<int32_t>(gid) + delta) & 0xFFFF);
                        }
                    }
                    if (gid < num_glyphs) bmp[cp] = gid;
                }
            }
        }
    } else if (fmt == 12u && sub_avail >= 16u) {
        const uint32_t ngroups = SfntBe32(sub + 12u);
        for (uint32_t i = 0; i < ngroups && 16u + (i + 1u) * 12u <= sub_avail; ++i) {
            const uint32_t sc = SfntBe32(sub + 16u + i * 12u);
            const uint32_t ec = SfntBe32(sub + 20u + i * 12u);
            const uint32_t sg = SfntBe32(sub + 24u + i * 12u);
            if (sc >= 0xFFFFu) continue;
            for (uint32_t cp = sc; cp <= ec && cp < 0xFFFFu; ++cp) {
                const uint32_t gid = sg + (cp - sc);
                if (gid > 0u && gid < num_glyphs) bmp[cp] = static_cast<uint16_t>(gid);
            }
        }
    } else {
        return;
    }
    uint16_t fb_gid = bmp[0xFFFDu] ? bmp[0xFFFDu] : (bmp[0x003Fu] ? bmp[0x003Fu] : 1u);
    if (fb_gid >= num_glyphs) fb_gid = 1u;
    uint16_t sp_gid = bmp[0x0020u] ? bmp[0x0020u] : fb_gid;
    if (sp_gid >= num_glyphs) sp_gid = fb_gid;
    bool changed = false;
    auto set_glyph = [&](uint32_t cp, uint16_t gid) {
        if (cp < 0xFFFFu && gid != 0u && gid < num_glyphs && bmp[cp] != gid) {
            bmp[cp] = gid;
            changed = true;
        }
    };

    // Remap Horizon NintendoExt PUA glyphs (U+E0A0..U+E116) to the exact DualSense physical
    // button glyphs in Mariachii Sans (0xE200..0xE237) matching the user's active ui::PadMap.
    constexpr uint32_t kDsOutlineBase = 0xE200u;
    constexpr uint32_t kDsFilledBase = 0xE210u;
    constexpr uint32_t kDsDpadOutlineBase = 0xE220u;
    constexpr uint32_t kDsDpadFilledBase = 0xE228u;
    constexpr uint32_t kDsStickBase = 0xE230u;
    bool have_ds_bank = true;
    for (uint32_t i = 0; i < 16u; ++i) {
        if (bmp[kDsOutlineBase + i] == 0u || bmp[kDsFilledBase + i] == 0u) {
            have_ds_bank = false;
            break;
        }
    }
    if (have_ds_bank) {
        auto remap_action = [&](uint32_t cp_out, uint32_t cp_fill, uint32_t action) {
            const uint32_t phys = button_map.Source(action);
            if (phys < 16u) {
                set_glyph(cp_out, bmp[kDsOutlineBase + phys]);
                set_glyph(cp_fill, bmp[kDsFilledBase + phys]);
            }
        };
        // Face, shoulder, trigger buttons (PadMap actions: 1=A, 0=B, 3=X, 2=Y, 4=L, 5=R, 6=ZL, 7=ZR).
        remap_action(0xE0A0u, 0xE0E0u, 1u);
        remap_action(0xE0A1u, 0xE0E1u, 0u);
        remap_action(0xE0A2u, 0xE0E2u, 3u);
        remap_action(0xE0A3u, 0xE0E3u, 2u);
        remap_action(0xE0A4u, 0xE0E4u, 4u);
        remap_action(0xE0A5u, 0xE0E5u, 5u);
        remap_action(0xE0A6u, 0xE0E6u, 6u);
        remap_action(0xE0A7u, 0xE0E7u, 7u);
        // Single-direction D-pad button prompts (actions 12..15 = Up, Down, Left, Right).
        remap_action(0xE0AFu, 0xE0EBu, 12u);
        remap_action(0xE0B0u, 0xE0ECu, 13u);
        remap_action(0xE0B1u, 0xE0EDu, 14u);
        remap_action(0xE0B2u, 0xE0EEu, 15u);
        // Plus (+) -> action 9 (default Options); Minus (-) -> action 8 (default Create).
        remap_action(0xE0B3u, 0xE0EFu, 9u);
        remap_action(0xE0B4u, 0xE0F0u, 8u);
        remap_action(0xE0B5u, 0xE0F1u, 9u);
        remap_action(0xE0B6u, 0xE0F2u, 8u);
        // Stick click prompts (actions 10=Left stick / L3, 11=Right stick / R3).
        remap_action(0xE0C4u, 0xE104u, 10u);
        remap_action(0xE0C5u, 0xE105u, 11u);
        // Analog stick L / R glyphs.
        set_glyph(0xE0C1u, bmp[kDsStickBase + 0u]);
        set_glyph(0xE0C2u, bmp[kDsStickBase + 1u]);
        set_glyph(0xE101u, bmp[kDsStickBase + 2u]);
        set_glyph(0xE102u, bmp[kDsStickBase + 3u]);
        // DualSense 4-petal split D-pad composites (neutral, Up, Down, Left, Right, U+D, L+R).
        set_glyph(0xE0D0u, bmp[kDsDpadOutlineBase + 0u]);
        set_glyph(0xE110u, bmp[kDsDpadFilledBase + 0u]);
        set_glyph(0xE0D5u, bmp[kDsDpadOutlineBase + 5u]);
        set_glyph(0xE115u, bmp[kDsDpadFilledBase + 5u]);
        set_glyph(0xE0D6u, bmp[kDsDpadOutlineBase + 6u]);
        set_glyph(0xE116u, bmp[kDsDpadFilledBase + 6u]);
        for (uint32_t d = 0; d < 4u; ++d) {
            const uint32_t phys = button_map.Source(12u + d);
            if (phys >= 12u && phys < 16u) {
                set_glyph(0xE0D1u + d, bmp[kDsDpadOutlineBase + 1u + (phys - 12u)]);
                set_glyph(0xE111u + d, bmp[kDsDpadFilledBase + 1u + (phys - 12u)]);
            } else if (phys < 16u) {
                set_glyph(0xE0D1u + d, bmp[kDsOutlineBase + phys]);
                set_glyph(0xE111u + d, bmp[kDsFilledBase + phys]);
            }
        }
        // Positional 4-button face prompts (E0AB=A/Right, E0AC=B/Bottom, E0AD=X/Top, E0AE=Y/Left)
        // map directly to the corresponding filled DualSense physical button icon (○/×/△/□ or custom remap)
        // rather than a generic 4-dot Joy-Con diamond.
        constexpr uint32_t kClusterActions[4] = {1u, 0u, 3u, 2u};
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t phys = button_map.Source(kClusterActions[i]);
            if (phys < 16u) set_glyph(0xE0ABu + i, bmp[kDsFilledBase + phys]);
        }
    }

    auto fill_missing = [&](uint32_t cp, uint16_t gid) {
        if (cp < 0xFFFFu && bmp[cp] == 0u) { bmp[cp] = gid; changed = true; }
    };
    fill_missing(0x25A0u, fb_gid);
    fill_missing(0x25A1u, fb_gid);
    fill_missing(0x25CBu, fb_gid);
    fill_missing(0x25CFu, fb_gid);
    fill_missing(0xFFFDu, fb_gid);
    fill_missing(0x3000u, sp_gid);
    for (uint32_t cp = 0xE000u; cp <= 0xE152u; ++cp) fill_missing(cp, fb_gid);
    if (!changed) return;

    std::vector<uint8_t> new_cmap = BuildFormat4Cmap(bmp);
    const uint32_t raw_len = static_cast<uint32_t>(new_cmap.size());
    while ((new_cmap.size() & 3u) != 0u) new_cmap.push_back(0u);
    while ((font.size() & 3u) != 0u) font.push_back(0u);
    const uint32_t new_off = static_cast<uint32_t>(font.size());
    font.insert(font.end(), new_cmap.begin(), new_cmap.end());
    SfntPutBe32(font.data() + cmap_dir_off + 4u, SfntChecksum(new_cmap.data(), raw_len));
    SfntPutBe32(font.data() + cmap_dir_off + 8u, new_off);
    SfntPutBe32(font.data() + cmap_dir_off + 12u, raw_len);
    FinalizeSfntChecksums(font, head_off);
}
std::vector<uint8_t> BuildMinimalValidSfnt() {
    std::vector<uint16_t> bmp(65536u, 0u);
    for (uint32_t cp = 0x0020u; cp <= 0x007Eu; ++cp) bmp[cp] = 1u;
    for (uint32_t cp : {0x25A0u, 0x25A1u, 0x25CBu, 0x25CFu, 0x3000u, 0xFFFDu}) bmp[cp] = 1u;
    for (uint32_t cp = 0xE000u; cp <= 0xE152u; ++cp) bmp[cp] = 1u;
    struct Tbl { uint32_t tag; std::vector<uint8_t> data; };
    std::vector<Tbl> tbls;
    tbls.push_back({0x636D6170u, BuildFormat4Cmap(bmp)}); // cmap
    tbls.push_back({0x676C7966u, std::vector<uint8_t>(4u, 0u)}); // glyf
    std::vector<uint8_t> head(54u, 0u);
    SfntPutBe32(head.data() + 0, 0x00010000u);
    SfntPutBe32(head.data() + 12, 0x5F0F3CF5u); // magicNumber
    SfntPutBe16(head.data() + 18, 1000u);       // unitsPerEm
    SfntPutBe16(head.data() + 40, 1000u);       // xMax
    SfntPutBe16(head.data() + 42, 1000u);       // yMax
    tbls.push_back({0x68656164u, std::move(head)}); // head
    std::vector<uint8_t> hhea(36u, 0u);
    SfntPutBe32(hhea.data() + 0, 0x00010000u);
    SfntPutBe16(hhea.data() + 4, 800u);   // ascender
    SfntPutBe16(hhea.data() + 6, static_cast<uint16_t>(-200)); // descender
    SfntPutBe16(hhea.data() + 34, 2u);    // numberOfHMetrics
    tbls.push_back({0x68686561u, std::move(hhea)}); // hhea
    std::vector<uint8_t> hmtx(8u, 0u);
    SfntPutBe16(hmtx.data() + 0, 500u);
    SfntPutBe16(hmtx.data() + 4, 500u);
    tbls.push_back({0x686D7478u, std::move(hmtx)}); // hmtx
    tbls.push_back({0x6C6F6361u, std::vector<uint8_t>(6u, 0u)}); // loca (short format, 2 glyphs)
    std::vector<uint8_t> maxp(32u, 0u);
    SfntPutBe32(maxp.data() + 0, 0x00010000u);
    SfntPutBe16(maxp.data() + 4, 2u); // numGlyphs
    tbls.push_back({0x6D617870u, std::move(maxp)}); // maxp
    std::vector<uint8_t> name(6u, 0u);
    SfntPutBe16(name.data() + 4, 6u); // stringOffset
    tbls.push_back({0x6E616D65u, std::move(name)}); // name
    std::vector<uint8_t> post(32u, 0u);
    SfntPutBe32(post.data() + 0, 0x00030000u);
    tbls.push_back({0x706F7374u, std::move(post)}); // post

    const uint16_t nt = static_cast<uint16_t>(tbls.size());
    std::vector<uint8_t> out(12u + static_cast<size_t>(nt) * 16u, 0u);
    SfntPutBe32(out.data() + 0, 0x00010000u);
    SfntPutBe16(out.data() + 4, nt);
    uint16_t pow2 = 1u, esel = 0u;
    while (static_cast<uint32_t>(pow2) * 2u <= nt) { pow2 = static_cast<uint16_t>(pow2 * 2u); ++esel; }
    SfntPutBe16(out.data() + 6, static_cast<uint16_t>(pow2 * 16u));
    SfntPutBe16(out.data() + 8, esel);
    SfntPutBe16(out.data() + 10, static_cast<uint16_t>((nt - pow2) * 16u));
    uint32_t head_off = 0u;
    for (uint16_t i = 0; i < nt; ++i) {
        while ((out.size() & 3u) != 0u) out.push_back(0u);
        const uint32_t off = static_cast<uint32_t>(out.size());
        const uint32_t len = static_cast<uint32_t>(tbls[i].data.size());
        if (tbls[i].tag == 0x68656164u) head_off = off;
        const uint32_t csum = SfntChecksum(tbls[i].data.data(), len);
        out.insert(out.end(), tbls[i].data.begin(), tbls[i].data.end());
        const size_t doff = 12u + static_cast<size_t>(i) * 16u;
        SfntPutBe32(out.data() + doff + 0u, tbls[i].tag);
        SfntPutBe32(out.data() + doff + 4u, csum);
        SfntPutBe32(out.data() + doff + 8u, off);
        SfntPutBe32(out.data() + doff + 12u, len);
    }
    FinalizeSfntChecksums(out, head_off);
    return out;
}
} // namespace


namespace {
constexpr uint64_t PackLanguage(const char* code) {
    uint64_t packed = 0;
    for (unsigned i = 0; i < 8 && code[i]; ++i)
        packed |= uint64_t(static_cast<unsigned char>(code[i])) << (8 * i);
    return packed;
}

// Settings IDs have a different order from application control bits. The
// enumeration includes both legacy Chinese aliases, but excludes Polish/Thai.
constexpr uint64_t kSettingsCodes[] = {
    PackLanguage("ja"), PackLanguage("en-US"), PackLanguage("fr"), PackLanguage("de"),
    PackLanguage("it"), PackLanguage("es"), PackLanguage("zh-CN"), PackLanguage("ko"),
    PackLanguage("nl"), PackLanguage("pt"), PackLanguage("ru"), PackLanguage("zh-TW"),
    PackLanguage("en-GB"), PackLanguage("fr-CA"), PackLanguage("es-419"),
    PackLanguage("zh-Hans"), PackLanguage("zh-Hant"), PackLanguage("pt-BR"),
};
} // namespace


void IpcHle::EnsurePlFontsLoaded() {
    if (!pl_font_bytes_.empty()) return;
    pl_font_map_ = button_map_;
    std::vector<uint8_t> packed;
    if (ui::ReadAsset("titles-latin.zst", packed) && !packed.empty()) {
        const unsigned long long fsz = ZSTD_getFrameContentSize(packed.data(), packed.size());
        if (fsz > 0 && fsz != ZSTD_CONTENTSIZE_UNKNOWN && fsz != ZSTD_CONTENTSIZE_ERROR &&
            fsz <= (16ull << 20)) {
            std::vector<uint8_t> raw(static_cast<size_t>(fsz));
            if (ZSTD_decompress(raw.data(), raw.size(), packed.data(), packed.size()) == fsz) {
                pl_font_bytes_ = std::move(raw);
                AugmentPlFontCmap(pl_font_bytes_, pl_font_map_);
            }
        }
    }
    if (pl_font_bytes_.empty()) {
        pl_font_bytes_ = BuildMinimalValidSfnt();
    }
    while ((pl_font_bytes_.size() & 3u) != 0u) pl_font_bytes_.push_back(0u);
    pl_builtin_font_mem_size_ = (static_cast<uint32_t>(pl_font_bytes_.size()) + 0xFFFu) & ~0xFFFu;
    if (pl_builtin_font_mem_size_ < 0x1000u) pl_builtin_font_mem_size_ = 0x1000u;
    platform::Log("pl: loaded built-in TrueType font (%zu bytes, shmem=0x%x, pad_map=%s)",
                  pl_font_bytes_.size(), pl_builtin_font_mem_size_, pl_font_map_.Encode().c_str());
}


void IpcHle::SetSystemLanguage(unsigned slot) {
    system_language_ = loader::SafeGameLanguage(slot);
}

uint64_t IpcHle::ResolveDesiredLanguageCode(uint32_t supported_languages, unsigned preferred) {
    const unsigned slot = loader::SafeGameLanguage(preferred);
    const uint32_t known = supported_languages & ((1u << loader::kControlSlots) - 1u);
    // Missing metadata imposes no restriction. Prefer the same language in
    // another region, then English, then the first supported control slot.
    if (!known || (known & (1u << slot))) return PackLanguage(loader::kTitleLanguages[slot].game_code);
    const unsigned related = loader::kTitleLanguages[slot].related;
    if (known & (1u << related)) return PackLanguage(loader::kTitleLanguages[related].game_code);
    return PackLanguage(loader::kTitleLanguages[std::countr_zero(known)].game_code);
}

bool IpcHle::ReplyLanguageQuery(uint32_t* tls, uint32_t cmd, const uint32_t* args, bool domain) {
    const uint32_t type = tls[0] & 0xffffu;
    uint32_t words[2]{};
    uint32_t count = 1;
    uint32_t result = kResultSuccess;
    auto code = [&](uint64_t value) {
        std::memcpy(words, &value, sizeof(value));
        count = 2;
    };
    switch (cmd) {
    case 0: // GetLanguageCode is independent of the application's supported mask.
        code(PackLanguage(loader::kTitleLanguages[system_language_].game_code));
        break;
    case 2: { // MakeLanguageCode
        const unsigned id = args[0];
        if (id < std::size(kSettingsCodes)) code(kSettingsCodes[id]);
        else if (id == 18 || id == 19) code(kSettingsCodes[id - 18]); // Legacy service aliases.
        else result = kResultHipcNotSupported;
        break;
    }
    case 1: case 5: // GetAvailableLanguageCodes / GetAvailableLanguageCodes2
    case 3: case 6: { // Corresponding counts
        const unsigned available = cmd < 5 ? 15u : std::size(kSettingsCodes);
        if (cmd == 3 || cmd == 6) {
            words[0] = available;
            break;
        }
        uint64_t va = 0, size = 0;
        if (!GetCmifRecvBuffer(tls, 0, &va, &size)) break;
        const auto entries = std::min<uint64_t>(available, size / sizeof(uint64_t));
        const size_t bytes = entries * sizeof(uint64_t);
        if (!bytes || va < 0x100000 || va > memory::kFastmemSize - bytes ||
            (guest_mem_ && !guest_mem_->EnsureFastmemRangeResident(va, bytes))) break;
        std::memcpy(fastmem_base_ + va, kSettingsCodes, bytes);
        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), va, bytes);
        words[0] = static_cast<uint32_t>(entries);
        break;
    }
    default: return false;
    }
    if (type >= 16) WriteTipcResponse(tls, type, result, 0, words, result ? 0 : count);
    else WriteCmifResponse(tls, result, 0, words, result ? 0 : count, domain);
    return true;
}


uint64_t IpcHle::HandleApmRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                  const uint32_t* args, bool is_domain, DomainObjKind dom_kind) {
        const bool is_apm_sess = is_domain ? (dom_kind == DomainObjKind::ApmSession)
                                           : (std::strcmp(handle_name_[slot], "apm:s") == 0);
        if (!is_apm_sess) {
            if (cmd_id == 0 || cmd_id == 1) { // OpenSession / OpenSystemSession
                if (is_domain) {
                    ReplyDomainObj(tls, DomainObjKind::ApmSession);
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::Apm);
                    if (sub_h != 0) {
                        handle_is_domain_[sub_h - 0x10000u] = false;
                        std::memcpy(handle_name_[sub_h - 0x10000u], "apm:s", 6);
                    }
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            const uint32_t mode[2] = {1u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, mode, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 0) { // SetPerformanceConfiguration(mode, cfg)
            const uint32_t pm = args[0] & 1u;
            apm_perf_cfg_[pm] = args[1];
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) { // GetPerformanceConfiguration(mode)
            const uint32_t pm = args[0] & 1u;
            const uint32_t cfg[2] = {apm_perf_cfg_[pm], 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, cfg, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // GetCurrentPerformanceMode -> 1 (Boost/Docked)
            const uint32_t mode[2] = {1u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, mode, 2, is_domain);
            return kResultSuccess;
        }
        const uint32_t mode[2] = {1u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, mode, 2, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandleTimeRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                   const uint32_t* args, bool is_domain, DomainObjKind dom_kind) {
        DomainObjKind eff_kind = dom_kind;
        if (!is_domain) {
            if (std::strcmp(handle_name_[slot], "time:tz") == 0) eff_kind = DomainObjKind::TimeZone;
            else if (std::strcmp(handle_name_[slot], "time:stdy") == 0) eff_kind = DomainObjKind::TimeSteadyClock;
            else if (std::strcmp(handle_name_[slot], "time:clk") == 0) eff_kind = DomainObjKind::TimeClock;
            else {
                eff_kind = DomainObjKind::Root;
                if (cmd_id == 0 && (tls[1] & 0x3FFu) == 4u) { // Synthetic Phase 2 test fast path
                    struct timespec ts {};
                    clock_gettime(CLOCK_REALTIME, &ts);
                    const uint64_t epoch = static_cast<uint64_t>(ts.tv_sec);
                    const uint32_t out[2] = {static_cast<uint32_t>(epoch & 0xFFFFFFFFu),
                                             static_cast<uint32_t>(epoch >> 32)};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                    return kResultSuccess;
                }
            }
        }
        auto reply_time_sub = [&](DomainObjKind sub_dom, const char* sub_name) {
            if (is_domain) {
                ReplyDomainObj(tls, sub_dom);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Time);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::strncpy(handle_name_[sub_h - 0x10000u], sub_name, 15);
                    handle_name_[sub_h - 0x10000u][15] = '\0';
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
        };
        if (eff_kind == DomainObjKind::Root) {
            if (cmd_id == 20) { // GetSharedMemoryNativeHandle
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, kTimeShmemHandle);
                return kResultSuccess;
            }
            if (cmd_id == 3) { // GetTimeZoneService
                reply_time_sub(DomainObjKind::TimeZone, "time:tz");
                return kResultSuccess;
            }
            if (cmd_id == 2) { // GetStandardSteadyClock
                reply_time_sub(DomainObjKind::TimeSteadyClock, "time:stdy");
                return kResultSuccess;
            }
            if (cmd_id == 0 || cmd_id == 1 || cmd_id == 4 || cmd_id == 5 || cmd_id == 6) {
                reply_time_sub(DomainObjKind::TimeClock, "time:clk");
                return kResultSuccess;
            }
            if (cmd_id == 50) { // SetStandardSteadyClockInternalOffset
                steady_internal_offset_ = static_cast<int64_t>(
                    static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32));
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 51) { // GetStandardSteadyClockRtcValue
                struct timespec ts {};
                clock_gettime(CLOCK_REALTIME, &ts);
                const uint64_t epoch = static_cast<uint64_t>(ts.tv_sec);
                const uint32_t out[2] = {static_cast<uint32_t>(epoch & 0xFFFFFFFFu),
                                         static_cast<uint32_t>(epoch >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
        }
        if (eff_kind == DomainObjKind::TimeZone) {
            if (cmd_id == 0) { // GetDeviceLocationName -> "UTC\0" (36 bytes = 9 words)
                uint32_t name[9]{};
                name[0] = 0x00435455u; // "UTC\0"
                WriteCmifResponse(tls, kResultSuccess, 0, name, 9, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2) { // GetTotalLocationNameCount -> 599 (Ounce 23.0.1 IANA tzdb)
                const uint32_t count = 599u;
                WriteCmifResponse(tls, kResultSuccess, 0, &count, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 4) { // LoadTimeZoneRule -> not supported
                WriteCmifResponse(tls, kResultHipcNotSupported, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 100 || cmd_id == 101) { // ToCalendarTime / ToCalendarTimeWithMyRule
                const int64_t in_posix = static_cast<int64_t>(
                    static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32));
                time_t tt = static_cast<time_t>(in_posix);
                if (in_posix == 0) {
                    struct timespec ts {};
                    clock_gettime(CLOCK_REALTIME, &ts);
                    tt = static_cast<time_t>(ts.tv_sec);
                }
                struct tm gmt {};
                gmtime_r(&tt, &gmt);
                struct CalendarResp {
                    int16_t year;
                    int8_t month;
                    int8_t day;
                    int8_t hour;
                    int8_t minute;
                    int8_t second;
                    int8_t pad;
                    uint32_t day_of_week;
                    uint32_t day_of_year;
                    char tz_name[8];
                    uint32_t is_dst;
                    int32_t utc_offset;
                } resp{};
                resp.year = static_cast<int16_t>(gmt.tm_year + 1900);
                resp.month = static_cast<int8_t>(gmt.tm_mon + 1);
                resp.day = static_cast<int8_t>(gmt.tm_mday);
                resp.hour = static_cast<int8_t>(gmt.tm_hour);
                resp.minute = static_cast<int8_t>(gmt.tm_min);
                resp.second = static_cast<int8_t>(gmt.tm_sec);
                resp.day_of_week = static_cast<uint32_t>(gmt.tm_wday);
                resp.day_of_year = static_cast<uint32_t>(gmt.tm_yday);
                std::memcpy(resp.tz_name, "UTC", 4);
                uint32_t out[8]{};
                std::memcpy(out, &resp, sizeof(resp));
                WriteCmifResponse(tls, kResultSuccess, 0, out, 8, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 201 || cmd_id == 202) { // ToPosixTime / ToPosixTimeWithMyRule
                const int16_t year = static_cast<int16_t>(args[0] & 0xFFFFu);
                const int8_t month = static_cast<int8_t>((args[0] >> 16) & 0xFFu);
                const int8_t day = static_cast<int8_t>((args[0] >> 24) & 0xFFu);
                const int8_t hour = static_cast<int8_t>(args[1] & 0xFFu);
                const int8_t minute = static_cast<int8_t>((args[1] >> 8) & 0xFFu);
                const int8_t second = static_cast<int8_t>((args[1] >> 16) & 0xFFu);
                const int64_t y = static_cast<int64_t>(year) - (month <= 2 ? 1 : 0);
                const int64_t era = (y >= 0 ? y : y - 399) / 400;
                const int64_t yoe = y - era * 400;
                const int64_t m_adj = static_cast<int64_t>(month) + (month > 2 ? -3 : 9);
                const int64_t doy = (153 * m_adj + 2) / 5 + static_cast<int64_t>(day) - 1;
                const int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
                const int64_t days = era * 146097 + doe - 719468;
                const int64_t posix = days * 86400 + static_cast<int64_t>(hour) * 3600 +
                                      static_cast<int64_t>(minute) * 60 + static_cast<int64_t>(second);
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t raw_words = tls[1] & 0x3FFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                uint64_t dst_addr = 0, dst_sz = 0;
                if (num_c > 0) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    dst_sz = (w1 >> 16) & 0xFFFFu;
                }
                if ((dst_addr == 0 || dst_sz < 8u) && num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    dst_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                uint32_t out_cnt = 0;
                if (dst_addr >= 0x100000ull && dst_addr < 0x3F80000000ull && dst_sz >= 8u && fastmem_base_) {
                    std::memcpy(fastmem_base_ + dst_addr, &posix, sizeof(posix));
                    out_cnt = 1u;
                }
                const uint32_t out[2] = {out_cnt, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
        }
        struct timespec ts {};
        clock_gettime(CLOCK_REALTIME, &ts);
        const uint64_t epoch = static_cast<uint64_t>(ts.tv_sec);
        const uint64_t up_s = platform::NowNs() / 1'000'000'000ull;
        if (eff_kind == DomainObjKind::TimeSteadyClock) {
            if (cmd_id == 0) { // GetCurrentTimePoint -> SteadyClockTimePoint (24B = 6 words: s64 tp, 16B source_id)
                const uint32_t out[6] = {static_cast<uint32_t>(up_s & 0xFFFFFFFFu),
                                         static_cast<uint32_t>(up_s >> 32), 1u, 0u, 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 6, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1 || cmd_id == 2) { // GetTestOffset
                const uint64_t v = static_cast<uint64_t>(steady_test_offset_);
                const uint32_t out[2] = {static_cast<uint32_t>(v & 0xFFFFFFFFu), static_cast<uint32_t>(v >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 3) { // SetTestOffset
                steady_test_offset_ = static_cast<int64_t>(
                    static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32));
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 100) { // GetRtcValue
                const uint32_t out[2] = {static_cast<uint32_t>(epoch & 0xFFFFFFFFu),
                                         static_cast<uint32_t>(epoch >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 101 || cmd_id == 102) { // IsRtcResetDetected / GetSetupResultValue
                const uint32_t out[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 200) { // GetInternalOffset
                const uint64_t v = static_cast<uint64_t>(steady_internal_offset_);
                const uint32_t out[2] = {static_cast<uint32_t>(v & 0xFFFFFFFFu), static_cast<uint32_t>(v >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 201) { // SetInternalOffset
                steady_internal_offset_ = static_cast<int64_t>(
                    static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32));
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            const uint32_t out[2] = {static_cast<uint32_t>(epoch & 0xFFFFFFFFu),
                                     static_cast<uint32_t>(epoch >> 32)};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (eff_kind == DomainObjKind::TimeClock && cmd_id == 2) {
            // GetSystemClockContext -> SystemClockContext (32B = 8 words: s64 offset, s64 tp, 16B source_id)
            const uint64_t clk_ofs = static_cast<uint64_t>(static_cast<int64_t>(epoch) - static_cast<int64_t>(up_s));
            const uint32_t out[8] = {static_cast<uint32_t>(clk_ofs & 0xFFFFFFFFu),
                                     static_cast<uint32_t>(clk_ofs >> 32),
                                     static_cast<uint32_t>(up_s & 0xFFFFFFFFu),
                                     static_cast<uint32_t>(up_s >> 32),
                                     1u, 0u, 0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 8, is_domain);
            return kResultSuccess;
        }
        const uint32_t out[4] = {static_cast<uint32_t>(epoch & 0xFFFFFFFFu),
                                 static_cast<uint32_t>(epoch >> 32), 1u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, out, 4, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandleSetRequest(uint32_t session_handle, uint32_t slot, uint32_t in_dom_obj_id,
                                  ServiceKind svc, uint32_t* tls, uint32_t cmd_id,
                                  const uint32_t* args, bool is_domain, DomainObjKind dom_kind) {
        const bool system = std::strcmp(handle_name_[slot], "set:sys") == 0;
        if (!system && ReplyLanguageQuery(tls, cmd_id, args, is_domain)) return kResultSuccess;
        if (system && cmd_id == 0) { // SetLanguageCode cannot change the player's preference.
            WriteCmifResponse(tls, kResultHipcNotSupported, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if ((cmd_id == 3 || cmd_id == 4) && system) {
            // GetFirmwareVersion / GetFirmwareVersion2 -> 0x100-byte SetSysFirmwareVersion in B[0] or C[0]
            const uint32_t num_x = (tls[0] >> 16) & 0xFu;
            const uint32_t num_a = (tls[0] >> 20) & 0xFu;
            const uint32_t num_b = (tls[0] >> 24) & 0xFu;
            const uint32_t num_w = (tls[0] >> 28) & 0xFu;
            const uint32_t raw_words = tls[1] & 0x3FFu;
            const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
            const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
            uint32_t dw = 2;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[dw++];
                if (sh & 1u) dw += 2;
                dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
            }
            const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
            const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
            uint64_t out_va = 0, out_len = 0;
            if (num_b > 0) {
                const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1u], w2 = tls[b_start + 2u];
                out_len = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                out_va = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            } else if (num_c > 0) {
                const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1u];
                out_va = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                out_len = (w1 >> 16) & 0xFFFFu;
            }
            if (out_va >= 0x100000ull && out_len > 0 && out_va + out_len <= memory::kFastmemSize) {
                uint8_t fw[0x100]{};
                fw[0] = 23u; // major
                fw[1] = 0u;  // minor
                fw[2] = 1u;  // micro
                fw[4] = 1u;  // revision_major
                std::memcpy(fw + 0x08, "Ounce", 6);
                std::memcpy(fw + 0x28, "198d3f45b4044350ef6de12b8803f8774518800c", 40);
                std::memcpy(fw + 0x68, "23.0.1", 7);
                std::memcpy(fw + 0x80, "NintendoSDK Firmware for Ounce 23.0.1-1.0", 42);
                const size_t n = out_len < sizeof(fw) ? static_cast<size_t>(out_len) : sizeof(fw);
                std::memcpy(fastmem_base_ + out_va, fw, n);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, n);
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (system && (cmd_id == 37 || cmd_id == 38)) { // GetSettingsItemValueSize / GetSettingsItemValue
            uint64_t name_va = 0, name_sz = 0, key_va = 0, key_sz = 0;
            char name[64]{}, key[64]{};
            if (GetCmifSendBuffer(tls, 0, &name_va, &name_sz) && GetCmifSendBuffer(tls, 1, &key_va, &key_sz) &&
                fastmem_base_ != nullptr &&
                name_va >= 0x100000ull && name_va <= memory::kFastmemSize && name_sz <= memory::kFastmemSize - name_va &&
                key_va >= 0x100000ull && key_va <= memory::kFastmemSize && key_sz <= memory::kFastmemSize - key_va) {
                const size_t nl = name_sz < sizeof(name) - 1u ? static_cast<size_t>(name_sz) : sizeof(name) - 1u;
                const size_t kl = key_sz < sizeof(key) - 1u ? static_cast<size_t>(key_sz) : sizeof(key) - 1u;
                std::memcpy(name, fastmem_base_ + name_va, nl);
                std::memcpy(key, fastmem_base_ + key_va, kl);
            }
            uint64_t val = 0;
            uint32_t val_sz = 0;
            if (std::strcmp(name, "time") == 0 && std::strcmp(key, "standard_steady_clock_rtc_update_interval_minutes") == 0) {
                val = 5u;
                val_sz = 4u;
            } else if (std::strcmp(name, "time") == 0 && std::strcmp(key, "standard_network_clock_sufficient_accuracy_minutes") == 0) {
                val = 43200u;
                val_sz = 4u;
            } else if (std::strcmp(name, "time") == 0 && std::strcmp(key, "standard_user_clock_auto_correction_enabled") == 0) {
                val = 0u;
                val_sz = 1u;
            }
            if (val_sz == 0u) {
                WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 37) {
                const uint32_t out[2] = {val_sz, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            uint64_t out_va = 0, out_len = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_len) && fastmem_base_ != nullptr &&
                out_va >= 0x100000ull && out_va <= memory::kFastmemSize && out_len <= memory::kFastmemSize - out_va &&
                out_len >= val_sz) {
                std::memcpy(fastmem_base_ + out_va, &val, val_sz);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, val_sz);
            }
            const uint32_t out[2] = {val_sz, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (system && cmd_id == 47) { // GetQuestFlag -> false
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (system && (cmd_id == 57 || cmd_id == 183)) { // GetPlatformRegion (183) / SetRegionCode compat (57) -> 1 (USA)
            const uint32_t out[2] = {1u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (system && cmd_id == 62) { // GetDebugModeFlag -> false
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (system && (cmd_id == 69 || cmd_id == 73 || cmd_id == 88)) { // NFC / WLAN / BT enable flags -> 0
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (system && (cmd_id == 9 || cmd_id == 68)) { // GetSerialNumber -> "XAW00000000000"
            static constexpr char kSerial[24] = "XAW00000000000";
            uint64_t out_va = 0, out_len = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_len) && fastmem_base_ != nullptr &&
                out_va >= 0x100000ull && out_va <= memory::kFastmemSize && out_len <= memory::kFastmemSize - out_va &&
                out_len > 0) {
                const size_t n = out_len < sizeof(kSerial) ? static_cast<size_t>(out_len) : sizeof(kSerial);
                std::memcpy(fastmem_base_ + out_va, kSerial, n);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, n);
            } else {
                uint32_t out[6]{};
                std::memcpy(out, kSerial, sizeof(kSerial));
                WriteCmifResponse(tls, kResultSuccess, 0, out, 6, is_domain);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (system && cmd_id == 77) { // GetDeviceNickName -> "Mariachii"
            uint64_t out_va = 0, out_len = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_len) && fastmem_base_ != nullptr &&
                out_va >= 0x100000ull && out_va <= memory::kFastmemSize && out_len <= memory::kFastmemSize - out_va &&
                out_len > 0) {
                uint8_t nick[0x80]{};
                std::memcpy(nick, "Mariachii", 10);
                const size_t n = out_len < sizeof(nick) ? static_cast<size_t>(out_len) : sizeof(nick);
                std::memcpy(fastmem_base_ + out_va, nick, n);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, n);
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (system && cmd_id == 79) { // GetProductModel -> 8 (Ounce / Switch 2)
            const uint32_t model = 8u;
            WriteCmifResponse(tls, kResultSuccess, 0, &model, 1, is_domain);
            return kResultSuccess;
        }
        if (system && cmd_id == 90) { // GetMiiAuthorId -> deterministic 16B UUID
            static constexpr uint32_t kAuthor[4] = {0x4D415249u, 0x41434849u, 0x32303236u, 1u};
            WriteCmifResponse(tls, kResultSuccess, 0, kAuthor, 4, is_domain);
            return kResultSuccess;
        }
        // GetRegionCode stays independent of language. Other settings remain unset.
        const uint32_t reply[2] = {!system && cmd_id == 4 ? 1u : 0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, reply, 2, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandlePlRequest(uint32_t slot, uint32_t in_dom_obj_id, ServiceKind svc,
                                 uint32_t* tls, uint32_t cmd_id, const uint32_t* args,
                                 bool is_domain, DomainObjKind dom_kind) {
        EnsurePlFontsLoaded();
        const uint32_t font_sz = static_cast<uint32_t>(pl_font_bytes_.size());
        constexpr uint32_t kNumBuiltinFonts = 6u;
        auto reply_font_data_set = [&]() {
            struct FontDesc { uint32_t flags; uint32_t offset; uint32_t size; };
            uint64_t in_va = 0, in_sz = 0, out_va = 0, out_sz = 0;
            const bool have_in = GetCmifSendBuffer(tls, 0, &in_va, &in_sz);
            const bool have_out = GetCmifRecvBuffer(tls, 0, &out_va, &out_sz);
            const uint32_t cap = have_out ? static_cast<uint32_t>(out_sz / sizeof(FontDesc)) : 0u;
            uint32_t count = 0;
            if (have_in && have_out && cap > 0u && fastmem_base_ != nullptr) {
                const uint64_t n = std::min<uint64_t>(in_sz, 64ull);
                for (uint64_t i = 0; i < n && count < cap; ++i) {
                    const uint8_t ty = fastmem_base_[in_va + i];
                    if (ty < kNumBuiltinFonts) {
                        const FontDesc d{0u, 0u, font_sz};
                        std::memcpy(fastmem_base_ + out_va + count * sizeof(FontDesc), &d, sizeof(d));
                        ++count;
                    }
                }
                if (count > 0u) {
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, count * sizeof(FontDesc));
                }
            }
            const uint32_t out[2] = {count > 0u ? 1u : 0u, count};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
        };

        const bool is_nx2_font_iface =
            (is_domain && dom_kind == DomainObjKind::PlNx2Font) ||
            (!is_domain && std::strcmp(handle_name_[slot], "nx2:pl:font") == 0);
        if (is_nx2_font_iface) {
            if (cmd_id == 0) { // INx2FontService::GetFontData(u32 type) -> (found, flags, offset, size)
                const uint32_t type = args[0] & 0xFFu;
                const uint32_t found = (type < kNumBuiltinFonts) ? 1u : 0u;
                const uint32_t out[4] = {found, 0u, 0u, found ? font_sz : 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // INx2FontService::GetFontDataSet
                reply_font_data_set();
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }

        if (cmd_id == 0) { // RequestLoad(SharedFontType)
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) { // GetLoadState(SharedFontType) -> LoadState::Loaded (1)
            const uint32_t out[1] = {1u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // GetSize(SharedFontType) -> u32
            const uint32_t out[1] = {(args[0] < kNumBuiltinFonts) ? font_sz : 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // GetSharedMemoryAddressOffset(SharedFontType) -> u32
            const uint32_t out[1] = {(args[0] < kNumBuiltinFonts) ? 8u : 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 4) { // GetSharedMemoryNativeHandle -> copy handle
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, kPlSharedFontShmemHandle);
            return kResultSuccess;
        }
        if (cmd_id == 5 || cmd_id == 6) { // GetSharedFontInOrderOfPriority{,ForSystem}
            uint64_t va0 = 0, sz0 = 0, va1 = 0, sz1 = 0, va2 = 0, sz2 = 0;
            const bool h0 = GetCmifRecvBuffer(tls, 0, &va0, &sz0);
            const bool h1 = GetCmifRecvBuffer(tls, 1, &va1, &sz1);
            const bool h2 = GetCmifRecvBuffer(tls, 2, &va2, &sz2);
            uint32_t count = 0;
            if (h0 && h1 && h2 && fastmem_base_ != nullptr) {
                const uint32_t cap = std::min<uint32_t>(
                    kNumBuiltinFonts,
                    static_cast<uint32_t>(std::min({sz0, sz1, sz2}) / sizeof(uint32_t)));
                for (uint32_t i = 0; i < cap; ++i) {
                    const uint32_t off = 8u;
                    std::memcpy(fastmem_base_ + va0 + i * 4u, &i, 4);
                    std::memcpy(fastmem_base_ + va1 + i * 4u, &off, 4);
                    std::memcpy(fastmem_base_ + va2 + i * 4u, &font_sz, 4);
                }
                if (cap > 0u) {
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), va0, cap * 4u);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), va1, cap * 4u);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), va2, cap * 4u);
                }
                count = cap;
            }
            const uint32_t out[2] = {1u, count};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2000) { // Switch 2 GetBuiltInFontSharedMemory -> (u32 size, copy handle)
            const uint32_t out[1] = {pl_builtin_font_mem_size_};
            platform::Log("pl: GetBuiltInFontSharedMemory -> size=0x%x handle=0x%x",
                          pl_builtin_font_mem_size_, kPlBuiltInFontShmemHandle);
            WriteCmifResponse(tls, kResultSuccess, 0, out, 1, is_domain, 0, kPlBuiltInFontShmemHandle);
            return kResultSuccess;
        }
        if (cmd_id == 2010) { // Switch 2 GetBuiltInFontData(u32 args) -> (found, flags, offset, size)
            const uint32_t type = args[0] & 0xFFu;
            const uint32_t found = (type < kNumBuiltinFonts) ? 1u : 0u;
            const uint32_t out[4] = {found, 0u, 0u, found ? font_sz : 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 4, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2020) { // Switch 2 GetBuiltInFontDataSet
            reply_font_data_set();
            return kResultSuccess;
        }
        if (cmd_id == 2100) { // Switch 2 RequestLoadNxFont(flags, requested_size, copy_h=tmem) -> INx2FontService
            const uint32_t req_sz = args[1];
            const uint32_t tmem_h = GetCmifCopyHandle(tls, 0);
            uint64_t tmem_va = 0, tmem_sz = 0;
            if (tmem_h == 0u || !tmem_lookup_fn_ || !tmem_lookup_fn_(tmem_lookup_ctx_, tmem_h, &tmem_va, &tmem_sz)) {
                WriteCmifResponse(tls, kResultInvalidHandle, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (req_sz > tmem_sz || req_sz < pl_builtin_font_mem_size_) {
                WriteCmifResponse(tls, 0xCA01ull, 0, nullptr, 0, is_domain); // Kernel::ResultInvalidSize
                return kResultSuccess;
            }
            if (fastmem_base_ != nullptr) {
                std::memcpy(fastmem_base_ + tmem_va, pl_font_bytes_.data(), pl_font_bytes_.size());
                if (pl_builtin_font_mem_size_ > pl_font_bytes_.size()) {
                    std::memset(fastmem_base_ + tmem_va + pl_font_bytes_.size(), 0,
                                pl_builtin_font_mem_size_ - pl_font_bytes_.size());
                }
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), tmem_va, pl_builtin_font_mem_size_);
            }
            if (is_domain) {
                ReplyDomainObj(tls, DomainObjKind::PlNx2Font);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Pl);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::snprintf(handle_name_[sub_h - 0x10000u], 16, "nx2:pl:font");
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
            return kResultSuccess;
        }
        const uint32_t zero[2] = {0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
        return kResultSuccess;
}

} // namespace mariachii::kernel
