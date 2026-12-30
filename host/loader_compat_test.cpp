// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "loader/multi_nso_loader.h"
#include "loader/nro_loader.h"
#include "loader/nso_loader.h"
#include "loader/nup_archive.h"
#include "loader/pfs0_romfs.h"
#include "loader/system_archive.h"
#include "loader/virtual_romfs.h"
#include "memory/guest_memory.h"

#include <unistd.h>
#include <zstd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void CheckImpl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(cond) CheckImpl((cond), #cond, __LINE__)

std::vector<uint8_t> MakeMinimalNpdm(uint64_t program_id, bool switch2) {
    const uint32_t aci_off = 0x80u;
    const uint32_t aci_sz = 0x20u;
    const uint32_t acid_off = 0xA0u;
    const uint32_t acid_sz = switch2 ? 0x308u : 0x208u;
    std::vector<uint8_t> npdm(acid_off + acid_sz, 0u);
    std::memcpy(npdm.data(), "META", 4u);
    npdm[0x0Eu] = 44u;
    std::memcpy(npdm.data() + 0x70u, &aci_off, 4u);
    std::memcpy(npdm.data() + 0x74u, &aci_sz, 4u);
    std::memcpy(npdm.data() + 0x78u, &acid_off, 4u);
    std::memcpy(npdm.data() + 0x7Cu, &acid_sz, 4u);
    std::memcpy(npdm.data() + aci_off, "ACI0", 4u);
    std::memcpy(npdm.data() + aci_off + 0x10u, &program_id, 8u);
    std::memcpy(npdm.data() + acid_off + (switch2 ? 0x300u : 0x200u), "ACID", 4u);
    return npdm;
}

void PushTlv(std::vector<uint8_t>& blk, uint16_t type, const void* data, uint32_t size) {
    const size_t base = blk.size();
    blk.resize(base + 8u + size, 0u);
    std::memcpy(blk.data() + base, &type, 2u);
    std::memcpy(blk.data() + base + 4u, &size, 4u);
    if (size > 0u && data != nullptr) {
        std::memcpy(blk.data() + base + 8u, data, size);
    }
}

std::vector<uint8_t> CompressZstdWindow(const std::vector<uint8_t>& plain, int window_log) {
    ZSTD_CCtx* cctx = ZSTD_createCCtx();
    if (!cctx) return {};
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, 1);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_windowLog, window_log);
    std::vector<uint8_t> comp(ZSTD_compressBound(plain.size()));
    const size_t csz = ZSTD_compress2(cctx, comp.data(), comp.size(), plain.data(), plain.size());
    ZSTD_freeCCtx(cctx);
    if (ZSTD_isError(csz)) return {};
    comp.resize(csz);
    return comp;
}

struct SynthNupSpec {
    uint64_t title_id = 0x0400000000020000ull;
    uint32_t pkg_version = 0;
    uint8_t pkg_kind = mariachii::loader::NupArchive::kPkgBase;
    uint8_t pkg_flags = 0;
    std::vector<uint8_t> meta_blk;
    std::vector<uint8_t> main_bytes = {0x00u, 0x00u, 0x00u, 0x00u};
    std::vector<uint8_t> npdm_bytes;
    std::vector<uint8_t> rom_bytes = {'O', 'K'};
    uint64_t rom_declared_size = 2u;
    uint8_t rom_codec = mariachii::loader::NupArchive::kCodecRaw;
    bool cyclic_dirs = false;
};

bool WriteSynthNup(const char* path, const SynthNupSpec& spec) {
    auto align16 = [](uint64_t v) { return (v + 15ull) & ~15ull; };

    std::string pool;
    auto add_str = [&](const char* s) -> std::pair<uint32_t, uint32_t> {
        const uint32_t o = static_cast<uint32_t>(pool.size());
        const uint32_t l = static_cast<uint32_t>(std::strlen(s));
        pool.append(s, l);
        return {o, l};
    };

    const auto s_root = add_str("");
    const auto s_exefs = add_str("exefs");
    const auto s_romfs = add_str("romfs");
    const auto s_main = add_str("main");
    const auto s_npdm = add_str("main.npdm");
    const auto s_rom = add_str("data.bin");

    // dirs: 0="", 1="exefs", 2="romfs"; files: 3="main", 4="main.npdm", 5="data.bin"
    const uint32_t kids[6] = {1u, 2u, 3u, 4u, 5u, 0u};
    const uint32_t kids_count = spec.cyclic_dirs ? 6u : 5u;

    const uint64_t toc_off = 0x80ull;
    const uint64_t needed = 0x30ull + 0x40ull + 3ull * 0x18ull + 3ull * 0x50ull;
    const uint64_t kids_bytes = static_cast<uint64_t>(kids_count) * sizeof(uint32_t);
    const uint64_t pool_off = needed + kids_bytes;
    const uint64_t toc_size = pool_off + pool.size();
    const uint64_t blob_off = align16(toc_off + toc_size);

    const uint64_t e0 = blob_off;
    const uint64_t e1 = align16(e0 + spec.main_bytes.size());
    const uint64_t e2 = align16(e1 + spec.npdm_bytes.size());
    const uint64_t meta_off = align16(e2 + spec.rom_bytes.size());
    const uint64_t total_sz = align16(meta_off + spec.meta_blk.size());

    std::vector<uint8_t> img(static_cast<size_t>(total_sz), 0u);
    const uint16_t hsz = 0x80u, hver = 1u;
    const uint32_t pcnt = 1u;
    std::memcpy(img.data() + 0x00u, "NUP\x01", 4u);
    std::memcpy(img.data() + 0x04u, &hsz, 2u);
    std::memcpy(img.data() + 0x06u, &hver, 2u);
    std::memcpy(img.data() + 0x08u, &toc_off, 8u);
    std::memcpy(img.data() + 0x10u, &toc_size, 8u);
    std::memcpy(img.data() + 0x38u, &blob_off, 8u);
    std::memcpy(img.data() + 0x40u, &total_sz, 8u);
    std::memcpy(img.data() + 0x48u, &pcnt, 4u);

    uint8_t* t = img.data() + toc_off;
    const uint32_t tmagic = 0x01434F54u;
    const uint64_t dcnt = 3u, fcnt = 3u, psz = pool.size();
    std::memcpy(t + 0x00u, &tmagic, 4u);
    std::memcpy(t + 0x04u, &pcnt, 4u);
    std::memcpy(t + 0x08u, &dcnt, 8u);
    std::memcpy(t + 0x10u, &fcnt, 8u);
    std::memcpy(t + 0x18u, &pool_off, 8u);
    std::memcpy(t + 0x20u, &psz, 8u);

    size_t pos = 0x30u;
    const uint32_t rdir = 0u, edir = 1u, rfdir = 2u;
    const uint32_t meta_sz = static_cast<uint32_t>(spec.meta_blk.size());
    const uint64_t actual_meta_off = meta_sz > 0u ? meta_off : 0ull;
    std::memcpy(t + pos + 0x00u, &spec.title_id, 8u);
    std::memcpy(t + pos + 0x08u, &rdir, 4u);
    std::memcpy(t + pos + 0x0Cu, &edir, 4u);
    std::memcpy(t + pos + 0x10u, &rfdir, 4u);
    std::memcpy(t + pos + 0x14u, &spec.pkg_version, 4u);
    t[pos + 0x18u] = spec.pkg_kind;
    t[pos + 0x19u] = spec.pkg_flags;
    std::memcpy(t + pos + 0x20u, &actual_meta_off, 8u);
    std::memcpy(t + pos + 0x28u, &meta_sz, 4u);
    pos += 0x40u;

    auto put_dir = [&](std::pair<uint32_t, uint32_t> nm, uint32_t fc, uint32_t cc) {
        std::memcpy(t + pos + 0x00u, &nm.first, 4u);
        std::memcpy(t + pos + 0x04u, &nm.second, 4u);
        std::memcpy(t + pos + 0x08u, &fc, 4u);
        std::memcpy(t + pos + 0x0Cu, &cc, 4u);
        pos += 0x18u;
    };
    put_dir(s_root, 0u, 2u);
    put_dir(s_exefs, 2u, 2u);
    put_dir(s_romfs, 4u, spec.cyclic_dirs ? 2u : 1u);

    auto put_file = [&](std::pair<uint32_t, uint32_t> nm, uint64_t sz, uint64_t eo, uint64_t esz, uint8_t codec) {
        std::memcpy(t + pos + 0x00u, &nm.first, 4u);
        std::memcpy(t + pos + 0x04u, &nm.second, 4u);
        std::memcpy(t + pos + 0x08u, &sz, 8u);
        std::memcpy(t + pos + 0x10u, &eo, 8u);
        std::memcpy(t + pos + 0x18u, &esz, 8u);
        t[pos + 0x40u] = codec;
        pos += 0x50u;
    };
    put_file(s_main, spec.main_bytes.size(), e0, spec.main_bytes.size(), mariachii::loader::NupArchive::kCodecRaw);
    put_file(s_npdm, spec.npdm_bytes.size(), e1, spec.npdm_bytes.size(), mariachii::loader::NupArchive::kCodecRaw);
    put_file(s_rom, spec.rom_declared_size, e2, spec.rom_bytes.size(), spec.rom_codec);

    std::memcpy(t + pos, kids, kids_bytes);
    std::memcpy(t + pool_off, pool.data(), pool.size());

    if (!spec.main_bytes.empty()) std::memcpy(img.data() + e0, spec.main_bytes.data(), spec.main_bytes.size());
    if (!spec.npdm_bytes.empty()) std::memcpy(img.data() + e1, spec.npdm_bytes.data(), spec.npdm_bytes.size());
    if (!spec.rom_bytes.empty()) std::memcpy(img.data() + e2, spec.rom_bytes.data(), spec.rom_bytes.size());
    if (!spec.meta_blk.empty()) std::memcpy(img.data() + meta_off, spec.meta_blk.data(), spec.meta_blk.size());

    FILE* fp = std::fopen(path, "wb");
    if (!fp) return false;
    const bool ok = std::fwrite(img.data(), 1u, img.size(), fp) == img.size();
    std::fclose(fp);
    return ok;
}

void TestNupMetadataLayoutsAndBounds() {
    using mariachii::loader::NupArchive;

    char path[128]{};
    std::snprintf(path, sizeof(path), "/tmp/mariachii_lct_%ld.nup", static_cast<long>(getpid()));

    // 1. Shifted (0-based) TLV metadata with empty NACP version and MetaDisplayVersion at tag 0x0003.
    {
        constexpr uint64_t kTid = 0x0400000000021000ull;
        const auto npdm = MakeMinimalNpdm(kTid, true);
        std::vector<uint8_t> nacp(0x4000u, 0u);
        const uint32_t langs = (1u << 1) | (1u << 15);
        std::memcpy(nacp.data() + 0x302Cu, &langs, 4u);
        const uint8_t png_icon[16] = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au, 0, 0, 0, 0, 0, 0, 0, 0};
        const char* disp_ver = "2.4.1";
        const char* title = "Shifted Synthetic App";
        const char* pub = "Synthetic Studio";

        std::vector<uint8_t> meta;
        PushTlv(meta, 0x0000u, npdm.data(), static_cast<uint32_t>(npdm.size()));
        PushTlv(meta, 0x0001u, nacp.data(), static_cast<uint32_t>(nacp.size()));
        PushTlv(meta, 0x0002u, png_icon, sizeof(png_icon));
        PushTlv(meta, 0x0003u, disp_ver, static_cast<uint32_t>(std::strlen(disp_ver)));
        PushTlv(meta, 0x0004u, title, static_cast<uint32_t>(std::strlen(title)));
        PushTlv(meta, 0x0005u, pub, static_cast<uint32_t>(std::strlen(pub)));

        CHECK(NupArchive::DetectMetadataLayout(meta.data(), meta.size()) ==
              NupArchive::MetadataLayout::Shifted);

        SynthNupSpec spec;
        spec.title_id = kTid;
        spec.npdm_bytes = npdm;
        spec.meta_blk = meta;
        CHECK(WriteSynthNup(path, spec));

        NupArchive::NupMetadata nm{};
        CHECK(NupArchive::ProbeMetadata(path, nm));
        CHECK(nm.valid_table && nm.boot_candidate);
        CHECK(nm.program_id == kTid);
        CHECK(nm.title == title);
        CHECK(nm.publisher == pub);
        CHECK(nm.display_version == disp_ver);
        CHECK(nm.icon_bytes.size() == sizeof(png_icon));

        NupArchive nup;
        CHECK(nup.Open(path));
        CHECK(nup.Selected().display_version == disp_ver);
        CHECK(nup.Selected().supported_languages == langs);
        nup.Close();
        ::unlink(path);
    }

    // 1b. Stale NACP "1.0.0" overridden by kMetaDisplayVersion in BOTH ProbeMetadata/Inspect and Open/SelectBestProgram.
    {
        constexpr uint64_t kTid = 0x0400000000021500ull;
        const auto npdm = MakeMinimalNpdm(kTid, true);
        std::vector<uint8_t> nacp(0x4000u, 0u);
        std::memcpy(nacp.data() + 0x3060u, "1.0.0", 5u);
        const char* disp_ver = "3.0.3";
        std::vector<uint8_t> meta;
        PushTlv(meta, 0x0000u, npdm.data(), static_cast<uint32_t>(npdm.size()));
        PushTlv(meta, 0x0001u, nacp.data(), static_cast<uint32_t>(nacp.size()));
        PushTlv(meta, 0x0003u, disp_ver, static_cast<uint32_t>(std::strlen(disp_ver)));

        SynthNupSpec spec;
        spec.title_id = kTid;
        spec.npdm_bytes = npdm;
        spec.meta_blk = meta;
        CHECK(WriteSynthNup(path, spec));

        NupArchive::NupMetadata nm{};
        CHECK(NupArchive::ProbeMetadata(path, nm));
        CHECK(nm.display_version == disp_ver);

        NupArchive nup;
        CHECK(nup.Open(path));
        CHECK(nup.Selected().display_version == disp_ver);
        nup.Close();
        ::unlink(path);
    }

    // 2. ShiftedWithStandardControl mixed layout (NPDM at 0x0000, RawNACP at 0x0002, DisplayVersion at 0x0003).
    {
        constexpr uint64_t kTid = 0x0400000000022000ull;
        const auto npdm = MakeMinimalNpdm(kTid, true);
        std::vector<uint8_t> nacp(0x4000u, 0u);
        const uint32_t langs = 1u << 0;
        std::memcpy(nacp.data() + 0x302Cu, &langs, 4u);
        const char* disp_ver = "3.1.4";
        const char* title = "Mixed Layout App";
        const char* pub = "Mixed Publisher";
        const uint8_t build_id[32] = {1, 2, 3, 4};
        const char* src_dump = "synthetic_source";

        std::vector<uint8_t> meta;
        PushTlv(meta, 0x0000u, npdm.data(), static_cast<uint32_t>(npdm.size()));
        PushTlv(meta, 0x0002u, nacp.data(), static_cast<uint32_t>(nacp.size()));
        PushTlv(meta, 0x0003u, disp_ver, static_cast<uint32_t>(std::strlen(disp_ver)));
        PushTlv(meta, 0x0004u, title, static_cast<uint32_t>(std::strlen(title)));
        PushTlv(meta, 0x0005u, pub, static_cast<uint32_t>(std::strlen(pub)));
        PushTlv(meta, 0x0006u, build_id, sizeof(build_id));
        PushTlv(meta, 0x0007u, src_dump, static_cast<uint32_t>(std::strlen(src_dump)));

        CHECK(NupArchive::DetectMetadataLayout(meta.data(), meta.size()) ==
              NupArchive::MetadataLayout::ShiftedWithStandardControl);

        SynthNupSpec spec;
        spec.title_id = kTid;
        spec.npdm_bytes = npdm;
        spec.meta_blk = meta;
        CHECK(WriteSynthNup(path, spec));

        NupArchive::NupMetadata nm{};
        CHECK(NupArchive::ProbeMetadata(path, nm));
        CHECK(nm.title == title);
        CHECK(nm.publisher == pub);
        CHECK(nm.display_version == disp_ver);
        CHECK(nm.icon_bytes.empty());

        NupArchive nup;
        CHECK(nup.Open(path));
        CHECK(nup.Selected().display_version == disp_ver);
        CHECK(nup.Selected().supported_languages == langs);
        nup.Close();
        ::unlink(path);
    }

    // 3. Standard layout: non-empty NACP version takes priority over MetaDisplayVersion, and WEBP icon is detected.
    {
        constexpr uint64_t kTid = 0x0100000000023000ull;
        const auto npdm = MakeMinimalNpdm(kTid, false);
        std::vector<uint8_t> nacp(0x4000u, 0u);
        std::memcpy(nacp.data() + 0x3060u, "1.5.0", 5u);
        const uint8_t webp_icon[12] = {'R', 'I', 'F', 'F', 4, 0, 0, 0, 'W', 'E', 'B', 'P'};
        const char* meta_ver = "9.9.9";

        std::vector<uint8_t> meta;
        PushTlv(meta, 0x0001u, npdm.data(), static_cast<uint32_t>(npdm.size()));
        PushTlv(meta, 0x0002u, nacp.data(), static_cast<uint32_t>(nacp.size()));
        PushTlv(meta, 0x0003u, webp_icon, sizeof(webp_icon));
        PushTlv(meta, 0x0004u, meta_ver, static_cast<uint32_t>(std::strlen(meta_ver)));

        CHECK(NupArchive::DetectMetadataLayout(meta.data(), meta.size()) ==
              NupArchive::MetadataLayout::Standard);

        SynthNupSpec spec;
        spec.title_id = kTid;
        spec.npdm_bytes = npdm;
        spec.meta_blk = meta;
        CHECK(WriteSynthNup(path, spec));

        NupArchive::NupMetadata nm{};
        CHECK(NupArchive::ProbeMetadata(path, nm));
        CHECK(nm.display_version == "1.5.0");
        CHECK(nm.icon_bytes.size() == sizeof(webp_icon));

        NupArchive nup;
        CHECK(nup.Open(path));
        CHECK(nup.Selected().display_version == "1.5.0");
        nup.Close();
        ::unlink(path);
    }

    // 4. ZSTD --long=28 (windowLog=28) member decodes cleanly under ZSTD_d_windowLogMax=30.
    {
        constexpr uint64_t kTid = 0x0400000000024000ull;
        std::vector<uint8_t> plain(128u * 1024u);
        for (size_t i = 0; i < plain.size(); ++i) {
            plain[i] = static_cast<uint8_t>((i * 29u) ^ (i >> 6));
        }
        const auto comp = CompressZstdWindow(plain, 28);
        CHECK(!comp.empty());

        SynthNupSpec spec;
        spec.title_id = kTid;
        spec.npdm_bytes = MakeMinimalNpdm(kTid, true);
        spec.rom_bytes = comp;
        spec.rom_declared_size = plain.size();
        spec.rom_codec = NupArchive::kCodecZstd;
        CHECK(WriteSynthNup(path, spec));

        NupArchive nup;
        CHECK(nup.Open(path));
        const uint32_t fidx = nup.FindChildFile(nup.Selected().base_romfs_dir, "data.bin");
        CHECK(fidx != UINT32_MAX);
        std::vector<uint8_t> got;
        CHECK(nup.ReadFileAll(fidx, got) && got == plain);
        nup.Close();
        ::unlink(path);
    }

    // 5. Malformed cyclic directory TOC & oversized raw/zstd fn.size bounds rejection.
    {
        constexpr uint64_t kTid = 0x0400000000025000ull;
        SynthNupSpec spec;
        spec.title_id = kTid;
        spec.npdm_bytes = MakeMinimalNpdm(kTid, true);
        spec.cyclic_dirs = true;
        CHECK(WriteSynthNup(path, spec));
        NupArchive nup;
        CHECK(!nup.Open(path));
        ::unlink(path);

        spec.cyclic_dirs = false;
        spec.rom_declared_size = 1024ull * 1024ull; // raw size > extent_size (2)
        CHECK(WriteSynthNup(path, spec));
        CHECK(!nup.Open(path));
        ::unlink(path);

        // Giant fake zstd fn.size (4 GiB > spill_budget AND UINT64_MAX - 16 overflow) must fail cleanly.
        spec.rom_codec = NupArchive::kCodecZstd;
        spec.rom_bytes = CompressZstdWindow({'A', 'B', 'C', 'D'}, 16);
        spec.rom_declared_size = 4ull * 1024ull * 1024ull * 1024ull;
        CHECK(WriteSynthNup(path, spec));
        CHECK(nup.Open(path));
        const uint32_t fidx_cap = nup.FindChildFile(nup.Selected().base_romfs_dir, "data.bin");
        CHECK(fidx_cap != UINT32_MAX);
        std::vector<uint8_t> out;
        CHECK(!nup.ReadFileAll(fidx_cap, out));
        uint8_t buf[64]{};
        CHECK(nup.ReadFileRange(fidx_cap, 30ull * 1024ull * 1024ull, buf, sizeof(buf)) == 0u);
        nup.Close();
        ::unlink(path);

        spec.rom_declared_size = UINT64_MAX - 16ull;
        CHECK(WriteSynthNup(path, spec));
        CHECK(nup.Open(path));
        const uint32_t fidx = nup.FindChildFile(nup.Selected().base_romfs_dir, "data.bin");
        CHECK(fidx != UINT32_MAX);
        CHECK(!nup.ReadFileAll(fidx, out));
        CHECK(nup.ReadFileRange(fidx, 30ull * 1024ull * 1024ull, buf, sizeof(buf)) == 0u);
        nup.Close();
        ::unlink(path);

        // Zstd over-production (declared size=16, compressed payload outputs 100 bytes) must be rejected.
        spec.rom_codec = NupArchive::kCodecZstd;
        spec.rom_bytes = CompressZstdWindow(std::vector<uint8_t>(100u, 'X'), 16);
        spec.rom_declared_size = 16ull;
        CHECK(WriteSynthNup(path, spec));
        CHECK(nup.Open(path));
        const uint32_t fidx_over = nup.FindChildFile(nup.Selected().base_romfs_dir, "data.bin");
        CHECK(fidx_over != UINT32_MAX);
        CHECK(!nup.ReadFileAll(fidx_over, out));
        nup.Close();
        ::unlink(path);

        // Superblock toc_offset + toc_size uint64_t wraparound must fail ProbeMetadata and Open cleanly.
        {
            std::vector<uint8_t> bad_sb(0x100u, 0u);
            const uint16_t hsz = 0x80u, hver = 1u;
            const uint32_t pcnt = 1u;
            const uint64_t toc_off = 0xFFFFFFFFFFFFFFF0ull, toc_sz = 0x100ull, fsz = 0x100ull;
            std::memcpy(bad_sb.data(), "NUP\x01", 4u);
            std::memcpy(bad_sb.data() + 4u, &hsz, 2u);
            std::memcpy(bad_sb.data() + 6u, &hver, 2u);
            std::memcpy(bad_sb.data() + 8u, &toc_off, 8u);
            std::memcpy(bad_sb.data() + 16u, &toc_sz, 8u);
            std::memcpy(bad_sb.data() + 0x40u, &fsz, 8u);
            std::memcpy(bad_sb.data() + 0x48u, &pcnt, 4u);
            FILE* fp = std::fopen(path, "wb");
            CHECK(fp != nullptr);
            if (fp) {
                std::fwrite(bad_sb.data(), 1u, bad_sb.size(), fp);
                std::fclose(fp);
            }
            NupArchive::NupMetadata nm{};
            CHECK(!NupArchive::ProbeMetadata(path, nm));
            CHECK(!nup.Open(path));
            ::unlink(path);
        }
    }
}

std::vector<uint8_t> MakeTestNso(uint32_t text_mem, uint32_t text_sz,
                                 uint32_t ro_mem, uint32_t ro_sz,
                                 uint32_t data_mem, uint32_t data_sz,
                                 uint32_t bss_sz) {
    using mariachii::loader::NsoHeader;
    const size_t payload_sz = static_cast<size_t>(text_sz) + ro_sz + data_sz;
    std::vector<uint8_t> buf(sizeof(NsoHeader) + payload_sz, 0u);
    NsoHeader h{};
    std::memcpy(h.magic, "NSO0", 4u);
    h.text.file_offset = sizeof(NsoHeader);
    h.text.memory_offset = text_mem;
    h.text.decompressed_size = text_sz;
    h.ro.file_offset = sizeof(NsoHeader) + text_sz;
    h.ro.memory_offset = ro_mem;
    h.ro.decompressed_size = ro_sz;
    h.data.file_offset = sizeof(NsoHeader) + text_sz + ro_sz;
    h.data.memory_offset = data_mem;
    h.data.decompressed_size = data_sz;
    h.bss_size = bss_sz;
    std::memcpy(buf.data(), &h, sizeof(h));
    return buf;
}

void TestNsoAndMultiNsoValidation(mariachii::memory::GuestMemory& mem) {
    using mariachii::loader::MultiNsoLoader;
    using mariachii::loader::NsoHeader;
    using mariachii::loader::NsoLoader;

    // 1. Overlapping text and ro segments must be rejected before mapping.
    {
        auto bad = MakeTestNso(0x0000u, 0x2000u, 0x1000u, 0x2000u, 0x4000u, 0x1000u, 0u);
        NsoHeader hdr{};
        std::memcpy(&hdr, bad.data(), sizeof(hdr));
        CHECK(!NsoLoader::ValidateHeader(hdr));
        CHECK(!NsoLoader::LoadFromMemory(mem, bad.data(), bad.size(), 16384u).ok);
        CHECK(!MultiNsoLoader::LoadChain(mem, {{"bad_overlap", bad.data(), bad.size()}}, 16384u).ok);
    }

    // 2. data + bss overlapping ro must be rejected.
    {
        auto bad = MakeTestNso(0x0000u, 0x1000u, 0x2000u, 0x1000u, 0x1000u, 0x0800u, 0x1000u);
        NsoHeader hdr{};
        std::memcpy(&hdr, bad.data(), sizeof(hdr));
        CHECK(!NsoLoader::ValidateHeader(hdr));
        CHECK(!MultiNsoLoader::LoadChain(mem, {{"bad_bss_overlap", bad.data(), bad.size()}}, 16384u).ok);
    }

    // 3. Giant BSS (> 3 GiB cap) must be rejected.
    {
        auto bad = MakeTestNso(0x0000u, 0x1000u, 0x1000u, 0x1000u, 0x2000u, 0x1000u, 0xC0000001u);
        NsoHeader hdr{};
        std::memcpy(&hdr, bad.data(), sizeof(hdr));
        CHECK(!NsoLoader::ValidateHeader(hdr));
        CHECK(!NsoLoader::LoadFromMemory(mem, bad.data(), bad.size(), 16384u).ok);
        CHECK(!MultiNsoLoader::LoadChain(mem, {{"bad_bss_giant", bad.data(), bad.size()}}, 16384u).ok);
    }

    // 4. Valid 2-module chain with MOD0 + DT_RELA, plus safe handling of OOB r_offset.
    {
        auto rtld = MakeTestNso(0x0000u, 0x1000u, 0x1000u, 0x1000u, 0x2000u, 0x1000u, 0x1000u);
        // Install MOD0 at offset 0x40, dynamic at 0x60, rela table at 0xA0.
        const uint32_t mod0_off = 0x40u;
        std::memcpy(rtld.data() + sizeof(NsoHeader) + 4u, &mod0_off, 4u);
        uint8_t* mod0 = rtld.data() + sizeof(NsoHeader) + mod0_off;
        std::memcpy(mod0, "MOD0", 4u);
        const int32_t dyn_rel = 0x20; // 0x40 + 0x20 = 0x60
        std::memcpy(mod0 + 4u, &dyn_rel, 4u);

        struct DynEnt { int64_t tag; uint64_t val; };
        const DynEnt dyn[3] = {
            {7, 0xA0ull}, // DT_RELA
            {8, 48ull},   // DT_RELASZ (2 entries)
            {0, 0ull},    // DT_NULL
        };
        std::memcpy(rtld.data() + sizeof(NsoHeader) + 0x60u, dyn, sizeof(dyn));

        struct RelaEnt { uint64_t r_offset; uint64_t r_info; int64_t r_addend; };
        const RelaEnt relas[2] = {
            {0x2000ull, 1027ull, 0x1234},                 // valid R_AARCH64_RELATIVE inside data
            {UINT64_MAX - 2ull, 1027ull, 0x5678},         // overflowing r_offset must be safely skipped
        };
        std::memcpy(rtld.data() + sizeof(NsoHeader) + 0xA0u, relas, sizeof(relas));

        auto main_nso = MakeTestNso(0x0000u, 0x1000u, 0x1000u, 0x1000u, 0x2000u, 0x1000u, 0u);
        const auto loaded = MultiNsoLoader::LoadChain(
            mem,
            {{"rtld", rtld.data(), rtld.size()}, {"main", main_nso.data(), main_nso.size()}},
            16384u);
        CHECK(loaded.ok);
        CHECK(loaded.modules.size() == 2u);
        CHECK(loaded.relocations_applied == 1u);
        uint64_t patched = 0;
        std::memcpy(&patched, mem.FastmemBase() + MultiNsoLoader::kBaseVa + 0x2000ull, 8u);
        CHECK(patched == MultiNsoLoader::kBaseVa + 0x1234ull);
    }
}

void TestNroValidationAndLongArgv(mariachii::memory::GuestMemory& mem) {
    using mariachii::loader::NroEnvConfig;
    using mariachii::loader::NroHeader;
    using mariachii::loader::NroLoader;

    // 1. Malformed NRO segment bounds & BSS cap rejection in both ValidateHeader & LoadFromMemory & ProbeMetadata.
    {
        std::vector<uint8_t> nro(sizeof(NroHeader) + 0x100u, 0u);
        NroHeader hdr{};
        std::memcpy(hdr.magic, "NRO0", 4u);
        hdr.file_size = static_cast<uint32_t>(nro.size());
        hdr.text.file_offset = 0x80u;
        hdr.text.size = 0x200u; // exceeds file_size
        std::memcpy(nro.data(), &hdr, sizeof(hdr));
        CHECK(!NroLoader::ValidateHeader(hdr));
        CHECK(!NroLoader::LoadFromMemory(mem, nro.data(), nro.size(), 18000u).ok);

        char nro_path[128]{};
        std::snprintf(nro_path, sizeof(nro_path), "/tmp/mariachii_lct_%ld_bad.nro", static_cast<long>(getpid()));
        FILE* fp = std::fopen(nro_path, "wb");
        CHECK(fp != nullptr);
        if (fp) {
            std::fwrite(nro.data(), 1u, nro.size(), fp);
            std::fclose(fp);
        }
        mariachii::loader::NroMetadata meta{};
        CHECK(!NroLoader::ProbeMetadata(nro_path, &meta));
        ::unlink(nro_path);

        // uint32_t wraparound in segment offset + size
        hdr.text.file_offset = 0x80u;
        hdr.text.size = 0x40u;
        hdr.data.file_offset = 0xFFFFFF00u;
        hdr.data.size = 0x200u;
        std::memcpy(nro.data(), &hdr, sizeof(hdr));
        CHECK(!NroLoader::ValidateHeader(hdr));
        CHECK(!NroLoader::LoadFromMemory(mem, nro.data(), nro.size(), 18000u).ok);

        // Giant BSS (> 3 GiB)
        hdr.data = {0u, 0u};
        hdr.bss_size = 0xC0000001u;
        std::memcpy(nro.data(), &hdr, sizeof(hdr));
        CHECK(!NroLoader::ValidateHeader(hdr));
        CHECK(!NroLoader::LoadFromMemory(mem, nro.data(), nro.size(), 18000u).ok);

        // Truncated input buffer (size < hdr.file_size)
        hdr.bss_size = 0u;
        hdr.file_size = static_cast<uint32_t>(nro.size() + 0x100u);
        std::memcpy(nro.data(), &hdr, sizeof(hdr));
        CHECK(!NroLoader::LoadFromMemory(mem, nro.data(), nro.size(), 18000u).ok);
    }

    // 2. Valid NRO with > 1024 B argv preserves full argv without overwriting exit_stub or relocated uid.
    {
        std::vector<uint8_t> nro(sizeof(NroHeader) + 0x100u, 0u);
        NroHeader hdr{};
        std::memcpy(hdr.magic, "NRO0", 4u);
        hdr.file_size = static_cast<uint32_t>(nro.size());
        hdr.text.file_offset = 0x80u;
        hdr.text.size = 0x100u;
        std::memcpy(nro.data(), &hdr, sizeof(hdr));

        std::string long_argv(1600u, 'X');
        for (size_t i = 0; i < long_argv.size(); ++i) {
            long_argv[i] = static_cast<char>('A' + (i % 26u));
        }
        NroEnvConfig cfg{};
        cfg.argv_str = long_argv.c_str();

        const auto loaded = NroLoader::LoadFromMemory(mem, nro.data(), nro.size(), 18000u, &cfg);
        CHECK(loaded.ok);
        const uint8_t* env = mem.FastmemBase() + NroLoader::kDefaultEnvVa;
        CHECK(std::memcmp(env + 0x400u, long_argv.data(), long_argv.size()) == 0);
        CHECK(env[0x400u + long_argv.size()] == '\0');

        const uint32_t expected_stub[2] = {0xD40000E1u, 0xD65F03C0u};
        CHECK(std::memcmp(env + 0xF00u, expected_stub, sizeof(expected_stub)) == 0);

        const uint32_t expected_uid[4] = {0x4D415249u, 0x41434849u, 1u, 0u};
        CHECK(std::memcmp(env + 0xF20u, expected_uid, sizeof(expected_uid)) == 0);

        struct CfgEnt { uint32_t key; uint32_t flags; uint64_t val[2]; };
        bool found_uid_entry = false;
        for (size_t i = 0; i < 16u; ++i) {
            CfgEnt e{};
            std::memcpy(&e, env + i * sizeof(CfgEnt), sizeof(e));
            if (e.key == 0u) break;
            if (e.key == 15u) {
                found_uid_entry = true;
                CHECK(e.val[0] == NroLoader::kDefaultEnvVa + 0xF20ull);
            }
        }
        CHECK(found_uid_entry);

        // Extremely long argv (> 0xAF0) clamps cleanly without touching 0xF00 or 0xF20.
        std::string huge_argv(4000u, 'Z');
        cfg.argv_str = huge_argv.c_str();
        const auto loaded2 = NroLoader::LoadFromMemory(mem, nro.data(), nro.size(), 18100u, &cfg);
        CHECK(loaded2.ok);
        CHECK(std::memcmp(env + 0x400u, huge_argv.data(), 0xAF0u) == 0);
        CHECK(env[0x400u + 0xAF0u] == '\0');
        CHECK(std::memcmp(env + 0xF00u, expected_stub, sizeof(expected_stub)) == 0);
        CHECK(std::memcmp(env + 0xF20u, expected_uid, sizeof(expected_uid)) == 0);
    }
}

void TestPfs0RomFsOverflowAndVirtualRomFsPadding() {
    using mariachii::loader::Pfs0Archive;
    using mariachii::loader::RomFsView;
    using mariachii::loader::VirtualRomFs;

    // 1. PFS0 round-trip + overflow rejection.
    {
        auto pfs_bytes = Pfs0Archive::Build({{"hello.txt", {'h', 'i'}}});
        Pfs0Archive pfs;
        CHECK(pfs.Parse(pfs_bytes.data(), pfs_bytes.size()));
        const auto* e = pfs.Find("hello.txt");
        CHECK(e != nullptr && e->size == 2u && std::memcmp(pfs.FileData(*e), "hi", 2u) == 0);

        // Overflowing entry offset + size
        const uint64_t bad_off = 0xFFFFFFFFFFFFFFF0ull;
        const uint64_t bad_sz = 0x40ull;
        std::memcpy(pfs_bytes.data() + 16u, &bad_off, 8u);
        std::memcpy(pfs_bytes.data() + 24u, &bad_sz, 8u);
        CHECK(!pfs.Parse(pfs_bytes.data(), pfs_bytes.size()));
    }

    // 2. RomFsView round-trip + overflow rejection.
    {
        const auto rom_orig = RomFsView::BuildFlat({{"cfg.bin", {1, 2, 3, 4}}});
        RomFsView rv;
        CHECK(rv.Parse(rom_orig.data(), rom_orig.size()));
        RomFsView::FileSpan sp{};
        CHECK(rv.FindFile("cfg.bin", &sp) && sp.size == 4u && sp.data[3] == 4u);

        // Overflow in file_meta_off + file_meta_size
        auto rom_bad1 = rom_orig;
        const uint64_t ovf_off = 0xFFFFFFFFFFFFFF00ull;
        const uint64_t ovf_sz = 0x200ull;
        std::memcpy(rom_bad1.data() + 0x38u, &ovf_off, 8u);
        std::memcpy(rom_bad1.data() + 0x40u, &ovf_sz, 8u);
        CHECK(!rv.Parse(rom_bad1.data(), rom_bad1.size()));

        // Overflow in fm.data_offset + fm.data_size
        auto rom_bad2 = rom_orig;
        uint64_t meta_off = 0;
        std::memcpy(&meta_off, rom_bad2.data() + 0x38u, 8u);
        const uint64_t bad_doff = 0xFFFFFFFFFFFFFFF0ull;
        const uint64_t bad_dsz = 0x40ull;
        std::memcpy(rom_bad2.data() + meta_off + 8u, &bad_doff, 8u);
        std::memcpy(rom_bad2.data() + meta_off + 16u, &bad_dsz, 8u);
        CHECK(!rv.Parse(rom_bad2.data(), rom_bad2.size()));
    }

    // 3. VirtualRomFs alignment-gap zero-fill & EOF clamping.
    {
        VirtualRomFs vfs;
        const std::vector<uint8_t> fa = {'A', 'B', 'C', 'D', 'E'};
        const std::vector<uint8_t> fb = {'1', '2', '3', '4', '5', '6', '7'};
        CHECK(vfs.MountMemoryFiles({{"a.bin", fa}, {"b.bin", fb}}));
        const uint64_t total = vfs.TotalSize();
        CHECK(total > 0x220u);

        std::vector<uint8_t> out(static_cast<size_t>(total) + 64u, 0xAAu);
        const size_t n = vfs.Read(0x200u, out.data(), out.size());
        CHECK(n == static_cast<size_t>(total - 0x200u));
        CHECK(std::memcmp(out.data(), fa.data(), fa.size()) == 0);
        // 11-byte inter-file alignment padding [5..16) must be zero-filled.
        for (size_t i = 5u; i < 16u; ++i) {
            CHECK(out[i] == 0u);
        }
        CHECK(std::memcmp(out.data() + 16u, fb.data(), fb.size()) == 0);
        // 9-byte trailing alignment padding [23..32) must be zero-filled.
        for (size_t i = 23u; i < 32u; ++i) {
            CHECK(out[i] == 0u);
        }
        // Bytes past total_size_ remain untouched.
        for (size_t i = n; i < out.size(); ++i) {
            CHECK(out[i] == 0xAAu);
        }

        // Unaligned read starting inside a.bin, spanning 11-byte padding, into b.bin.
        uint8_t span_buf[20]{};
        CHECK(vfs.Read(0x203u, span_buf, sizeof(span_buf)) == sizeof(span_buf));
        CHECK(span_buf[0] == 'D' && span_buf[1] == 'E');
        for (size_t i = 2u; i < 13u; ++i) CHECK(span_buf[i] == 0u);
        CHECK(span_buf[13] == '1' && span_buf[19] == '7');
    }
}

void TestSystemArchiveTimeZoneBinary() {
    for (uint64_t tid : {0x010000000000080Eull, 0x040000000000080Eull}) {
        auto fs = mariachii::loader::SynthesizeSystemArchive(tid);
        CHECK(fs != nullptr && fs->IsMounted());
        if (!fs) continue;
        CHECK(fs->FileCount() >= 4u);

        // Read the entire virtual RomFS header + tables + file partition into memory and walk it.
        const size_t total = static_cast<size_t>(fs->TotalSize());
        std::vector<uint8_t> img(total, 0u);
        CHECK(fs->Read(0u, img.data(), total) == total);

        struct RomFsHdr {
            uint64_t header_size, dh_ofs, dh_sz, dt_ofs, dt_sz, fh_ofs, fh_sz, ft_ofs, ft_sz, part_ofs;
        } hdr{};
        std::memcpy(&hdr, img.data(), sizeof(hdr));
        CHECK(hdr.header_size == 0x50u && hdr.part_ofs == 0x200u);

        struct DirEnt { uint32_t parent, sibling, child, file, hash, name_size; };
        struct FileEnt { uint32_t parent, sibling; uint64_t off, sz; uint32_t hash, name_size; };

        std::map<std::string, std::vector<uint8_t>> files;
        auto walk = [&](auto&& self, uint32_t dir_ofs, const std::string& prefix) -> void {
            CHECK(hdr.dt_ofs + dir_ofs + sizeof(DirEnt) <= img.size());
            if (hdr.dt_ofs + dir_ofs + sizeof(DirEnt) > img.size()) return;
            DirEnt de{};
            std::memcpy(&de, img.data() + hdr.dt_ofs + dir_ofs, sizeof(de));
            for (uint32_t f = de.file; f != 0xFFFFFFFFu;) {
                CHECK(hdr.ft_ofs + f + sizeof(FileEnt) <= img.size());
                if (hdr.ft_ofs + f + sizeof(FileEnt) > img.size()) break;
                FileEnt fe{};
                std::memcpy(&fe, img.data() + hdr.ft_ofs + f, sizeof(fe));
                CHECK(hdr.ft_ofs + f + sizeof(fe) + fe.name_size <= img.size());
                CHECK(hdr.part_ofs + fe.off + fe.sz <= img.size());
                std::string name(reinterpret_cast<const char*>(img.data() + hdr.ft_ofs + f + sizeof(fe)), fe.name_size);
                std::string path = prefix.empty() ? name : (prefix + "/" + name);
                std::vector<uint8_t> bytes(img.data() + hdr.part_ofs + fe.off,
                                           img.data() + hdr.part_ofs + fe.off + fe.sz);
                files.emplace(std::move(path), std::move(bytes));
                f = fe.sibling;
            }
            for (uint32_t c = de.child; c != 0xFFFFFFFFu;) {
                CHECK(hdr.dt_ofs + c + sizeof(DirEnt) <= img.size());
                if (hdr.dt_ofs + c + sizeof(DirEnt) > img.size()) break;
                DirEnt ce{};
                std::memcpy(&ce, img.data() + hdr.dt_ofs + c, sizeof(ce));
                CHECK(hdr.dt_ofs + c + sizeof(ce) + ce.name_size <= img.size());
                std::string name(reinterpret_cast<const char*>(img.data() + hdr.dt_ofs + c + sizeof(ce)), ce.name_size);
                std::string sub = prefix.empty() ? name : (prefix + "/" + name);
                self(self, c, sub);
                c = ce.sibling;
            }
        };
        walk(walk, 0u, "");

        CHECK(files.count("version.txt") == 1u);
        CHECK(files.count("binaryList.txt") == 1u);
        CHECK(files.count("zoneinfo/UTC") == 1u);
        CHECK(files.count("zoneinfo/Etc/UTC") == 1u);
        CHECK(files["zoneinfo/UTC"].size() >= 44u &&
              std::memcmp(files["zoneinfo/UTC"].data(), "TZif2", 5u) == 0);
    }
}

void TestLz4BlockCache() {
    using mariachii::loader::NupArchive;

    // Build a 3-block (block_shift=12 -> 4096 B/block, total 9000 B) LZ4B payload:
    //   block 0 (4096 B): LZ4-compressed repeating pattern (4 literal bytes + 4092-byte RLE match)
    //   block 1 (4096 B): stored uncompressed (comp_len == raw_len)
    //   block 2 (808 B):  LZ4-compressed repeating pattern
    auto make_lz4_repeat = [](const uint8_t seed[4], size_t raw_len) -> std::vector<uint8_t> {
        std::vector<uint8_t> out;
        out.reserve(64u);
        // Token: 4 literals, match_len = (raw_len - 4) >= 19 -> low nibble 15 + extra bytes.
        const size_t match_len = raw_len - 4u;
        out.push_back(static_cast<uint8_t>((4u << 4) | 15u));
        for (size_t i = 0; i < 4u; ++i) out.push_back(seed[i]);
        out.push_back(4u); // offset = 4 LE
        out.push_back(0u);
        size_t rem = match_len - 19u;
        while (rem >= 255u) {
            out.push_back(255u);
            rem -= 255u;
        }
        out.push_back(static_cast<uint8_t>(rem));
        return out;
    };

    constexpr uint32_t kShift = 12u;
    constexpr size_t kBlk = 1u << kShift;
    constexpr size_t kTail = 808u;
    constexpr size_t kTotal = 2u * kBlk + kTail;

    std::vector<uint8_t> expected(kTotal, 0u);
    const uint8_t seed0[4] = {0x11u, 0x22u, 0x33u, 0x44u};
    const uint8_t seed2[4] = {0xA5u, 0x5Au, 0xC3u, 0x3Cu};
    for (size_t i = 0; i < kBlk; ++i) expected[i] = seed0[i & 3u];
    for (size_t i = 0; i < kBlk; ++i) expected[kBlk + i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    for (size_t i = 0; i < kTail; ++i) expected[2u * kBlk + i] = seed2[i & 3u];

    const std::vector<uint8_t> c0 = make_lz4_repeat(seed0, kBlk);
    const std::vector<uint8_t> c1(expected.begin() + kBlk, expected.begin() + 2u * kBlk);
    const std::vector<uint8_t> c2 = make_lz4_repeat(seed2, kTail);

    const uint32_t block_count = 3u;
    const uint32_t reserved = 0u;
    const uint64_t o0 = 16ull + static_cast<uint64_t>(block_count + 1u) * 8ull;
    const uint64_t o1 = o0 + c0.size();
    const uint64_t o2 = o1 + c1.size();
    const uint64_t o3 = o2 + c2.size();

    std::vector<uint8_t> lz4b(static_cast<size_t>(o3), 0u);
    std::memcpy(lz4b.data() + 0u, "LZ4B", 4u);
    std::memcpy(lz4b.data() + 4u, &kShift, 4u);
    std::memcpy(lz4b.data() + 8u, &block_count, 4u);
    std::memcpy(lz4b.data() + 12u, &reserved, 4u);
    const uint64_t offs[4] = {o0, o1, o2, o3};
    std::memcpy(lz4b.data() + 16u, offs, sizeof(offs));
    std::memcpy(lz4b.data() + o0, c0.data(), c0.size());
    std::memcpy(lz4b.data() + o1, c1.data(), c1.size());
    std::memcpy(lz4b.data() + o2, c2.data(), c2.size());

    SynthNupSpec spec{};
    spec.npdm_bytes = MakeMinimalNpdm(spec.title_id, true);
    spec.rom_bytes = std::move(lz4b);
    spec.rom_declared_size = kTotal;
    spec.rom_codec = NupArchive::kCodecLz4Block;

    const std::string path = "/tmp/mariachii_lz4b_cache_" + std::to_string(::getpid()) + ".nup";
    CHECK(WriteSynthNup(path.c_str(), spec));

    NupArchive arc;
    CHECK(arc.Open(path.c_str()));
    const uint32_t rom_dir = arc.Packages()[arc.Selected().boot_program_package].romfs_dir;
    const uint32_t fidx = arc.FindChildFile(rom_dir, "data.bin");
    CHECK(fidx != UINT32_MAX);

    // 1. Small read in block 0 (populates block 0 cache).
    std::vector<uint8_t> buf(256u, 0u);
    CHECK(arc.ReadFileRange(fidx, 100u, buf.data(), buf.size()) == buf.size());
    CHECK(std::memcmp(buf.data(), expected.data() + 100u, buf.size()) == 0);
    CHECK(arc.Lz4BlockCacheHits() == 0u);

    // 2. Second small read in block 0 MUST hit the decoded-block cache.
    std::vector<uint8_t> buf2(512u, 0u);
    CHECK(arc.ReadFileRange(fidx, 1024u, buf2.data(), buf2.size()) == buf2.size());
    CHECK(std::memcmp(buf2.data(), expected.data() + 1024u, buf2.size()) == 0);
    CHECK(arc.Lz4BlockCacheHits() >= 1u);

    // 3. Cross-block read spanning block 0 (cached) -> block 1 (miss) -> block 2 (miss).
    const uint64_t hits_before = arc.Lz4BlockCacheHits();
    std::vector<uint8_t> span(kTotal - 3900u, 0u);
    CHECK(arc.ReadFileRange(fidx, 3900u, span.data(), span.size()) == span.size());
    CHECK(std::memcmp(span.data(), expected.data() + 3900u, span.size()) == 0);
    CHECK(arc.Lz4BlockCacheHits() == hits_before + 1u);

    // 4. Repeated read of block 1 + block 2 hits both newly cached blocks.
    const uint64_t hits_before2 = arc.Lz4BlockCacheHits();
    std::vector<uint8_t> tail(1500u, 0u);
    CHECK(arc.ReadFileRange(fidx, kBlk + 3000u, tail.data(), tail.size()) == tail.size());
    CHECK(std::memcmp(tail.data(), expected.data() + kBlk + 3000u, tail.size()) == 0);
    CHECK(arc.Lz4BlockCacheHits() == hits_before2 + 2u);

    arc.Close();
    CHECK(arc.Lz4BlockCacheHits() == 0u);
    ::unlink(path.c_str());
}

} // namespace

int main() {
    auto mem = std::make_unique<mariachii::memory::GuestMemory>();
    if (!mem->Init()) {
        std::fprintf(stderr, "loader_compat_test: GuestMemory::Init failed\n");
        return EXIT_FAILURE;
    }

    TestNupMetadataLayoutsAndBounds();
    TestNsoAndMultiNsoValidation(*mem);
    TestNroValidationAndLongArgv(*mem);
    TestPfs0RomFsOverflowAndVirtualRomFsPadding();
    TestSystemArchiveTimeZoneBinary();
    TestLz4BlockCache();

    mem->Shutdown();

    if (g_failures != 0) {
        std::fprintf(stderr, "loader_compat_test: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("loader_compat_test: PASS\n");
    return EXIT_SUCCESS;
}
