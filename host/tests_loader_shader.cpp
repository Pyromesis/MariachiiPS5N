// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "tests_main_internal.h"

void TestNupArchiveAndRomFs() {
    std::printf("[TEST 5] NupArchive (raw + zstd) & VirtualRomFs::MountNup...\n");

    char tmp_path[96];
    std::snprintf(tmp_path, sizeof(tmp_path), "/tmp/mariachii_%ld_synth.nup", static_cast<long>(getpid()));
    // Build a valid minimal NUP v1 with 1 standalone update package:
    //   dir 0: "" (root), dir 1: "exefs", dir 2: "romfs", dir 3: "menu"
    //   file 0: "main" (raw, dummy bytes)
    //   file 1: "main.npdm" (zstd, valid META + ACI0 with synthetic program ID)
    //   file 2: "Wheel.png" (raw, inside romfs/)
    //   file 3: "Banner.jpg" (zstd, inside romfs/menu/)
    std::vector<uint8_t> npdm(0x98, 0);
    std::memcpy(npdm.data(), "META", 4);
    npdm[0x0E] = 44;
    const uint32_t aci_off = 0x80, aci_sz = 0x18;
    std::memcpy(npdm.data() + 0x70, &aci_off, 4);
    std::memcpy(npdm.data() + 0x74, &aci_sz, 4);
    std::memcpy(npdm.data() + 0x80, "ACI0", 4);
    const uint64_t tid = 0x53594E5448455449ull;
    std::memcpy(npdm.data() + 0x90, &tid, 8);

    std::vector<uint8_t> f_main(256, 0x5Au);
    std::vector<uint8_t> f_raw(4096);
    for (size_t i = 0; i < f_raw.size(); ++i) f_raw[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    std::vector<uint8_t> f_comp(8192);
    for (size_t i = 0; i < f_comp.size(); ++i) f_comp[i] = static_cast<uint8_t>((i / 17u) ^ (i & 7u));

    auto compress_zstd = [](const std::vector<uint8_t>& src) {
        std::vector<uint8_t> dst(ZSTD_compressBound(src.size()));
        const size_t n = ZSTD_compress(dst.data(), dst.size(), src.data(), src.size(), 1);
        dst.resize(ZSTD_isError(n) ? 0 : n);
        return dst;
    };
    const auto npdm_z = compress_zstd(npdm);
    const auto comp_z = compress_zstd(f_comp);
    CHECK(!npdm_z.empty() && !comp_z.empty(), "zstd compress for synth NUP failed");

    // String pool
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
    const auto s_sub = add_str("menu");
    const auto s_main = add_str("main");
    const auto s_npdm = add_str("main.npdm");
    const auto s_raw = add_str("Wheel.png");
    const auto s_comp = add_str("Banner.jpg");

    // Children array (dir_count = 4, so file i is 4 + i):
    // dir 0 (""): [1, 2]
    // dir 1 ("exefs"): [4, 5]
    // dir 2 ("romfs"): [3, 6]
    // dir 3 ("menu"): [7]
    const uint32_t kids[] = {1, 2, 4, 5, 3, 6, 7};

    const uint64_t toc_off = 0x80;
    const uint64_t needed = 0x30 + 1 * 0x40 + 4 * 0x18 + 4 * 0x50;
    const uint64_t kids_bytes = sizeof(kids);
    const uint64_t pool_off = needed + kids_bytes;
    const uint64_t toc_size = pool_off + pool.size();
    const uint64_t blob_off = (toc_off + toc_size + 15u) & ~15ull;

    auto align16 = [](uint64_t v) { return (v + 15u) & ~15ull; };
    const uint64_t e0 = blob_off;
    const uint64_t e1 = align16(e0 + f_main.size());
    const uint64_t e2 = align16(e1 + npdm_z.size());
    const uint64_t e3 = align16(e2 + f_raw.size());
    const uint64_t meta_off = align16(e3 + comp_z.size());
    std::vector<uint8_t> meta_blk;
    auto push_tlv = [&](uint16_t tp, const void* dat, uint32_t sz) {
        const size_t base = meta_blk.size();
        meta_blk.resize(base + 8u + sz, 0);
        std::memcpy(meta_blk.data() + base, &tp, 2);
        std::memcpy(meta_blk.data() + base + 4, &sz, 4);
        if (sz > 0) std::memcpy(meta_blk.data() + base + 8, dat, sz);
    };
    const uint8_t fake_jpg[] = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00, 0x01};
    const char* meta_title = "Synthetic NX2 Title";
    const char* meta_pub = "Test Publisher";
    std::vector<uint8_t> control(0x4000);
    constexpr uint32_t language_flags = (1u << 9) | (1u << 17);
    std::memcpy(control.data() + 0x302c, &language_flags, 4);
    push_tlv(0x0002u, control.data(), static_cast<uint32_t>(control.size()));
    push_tlv(0x0003u, fake_jpg, sizeof(fake_jpg));
    push_tlv(0x0005u, meta_title, static_cast<uint32_t>(std::strlen(meta_title)));
    push_tlv(0x0006u, meta_pub, static_cast<uint32_t>(std::strlen(meta_pub)));
    const uint32_t meta_sz = static_cast<uint32_t>(meta_blk.size());
    const uint64_t total_sz = align16(meta_off + meta_sz);

    std::vector<uint8_t> img(static_cast<size_t>(total_sz), 0);
    // Superblock
    std::memcpy(img.data() + 0x00, "NUP\x01", 4);
    const uint16_t hsz = 0x80, hver = 1;
    std::memcpy(img.data() + 0x04, &hsz, 2);
    std::memcpy(img.data() + 0x06, &hver, 2);
    std::memcpy(img.data() + 0x08, &toc_off, 8);
    std::memcpy(img.data() + 0x10, &toc_size, 8);
    std::memcpy(img.data() + 0x38, &blob_off, 8);
    std::memcpy(img.data() + 0x40, &total_sz, 8);
    const uint32_t pcnt = 1;
    std::memcpy(img.data() + 0x48, &pcnt, 4);

    // TOC
    uint8_t* t = img.data() + toc_off;
    const uint32_t tmagic = 0x01434F54u;
    const uint64_t dcnt = 4, fcnt = 4, psz = pool.size();
    std::memcpy(t + 0x00, &tmagic, 4);
    std::memcpy(t + 0x04, &pcnt, 4);
    std::memcpy(t + 0x08, &dcnt, 8);
    std::memcpy(t + 0x10, &fcnt, 8);
    std::memcpy(t + 0x18, &pool_off, 8);
    std::memcpy(t + 0x20, &psz, 8);

    size_t pos = 0x30;
    // Package 0 (standalone update)
    const uint32_t rdir = 0, edir = 1, rfdir = 2, pver = 0x20000;
    std::memcpy(t + pos + 0x00, &tid, 8);
    std::memcpy(t + pos + 0x08, &rdir, 4);
    std::memcpy(t + pos + 0x0C, &edir, 4);
    std::memcpy(t + pos + 0x10, &rfdir, 4);
    std::memcpy(t + pos + 0x14, &pver, 4);
    t[pos + 0x18] = loader::NupArchive::kPkgUpdate;
    t[pos + 0x19] = loader::NupArchive::kFlagStandaloneUpdate;
    std::memcpy(t + pos + 0x20, &meta_off, 8);
    std::memcpy(t + pos + 0x28, &meta_sz, 4);
    pos += 0x40;

    auto put_dir = [&](std::pair<uint32_t, uint32_t> nm, uint32_t fc, uint32_t cc) {
        std::memcpy(t + pos + 0x00, &nm.first, 4);
        std::memcpy(t + pos + 0x04, &nm.second, 4);
        std::memcpy(t + pos + 0x08, &fc, 4);
        std::memcpy(t + pos + 0x0C, &cc, 4);
        pos += 0x18;
    };
    put_dir(s_root, 0, 2);
    put_dir(s_exefs, 2, 2);
    put_dir(s_romfs, 4, 2);
    put_dir(s_sub, 6, 1);

    auto put_file = [&](std::pair<uint32_t, uint32_t> nm, uint64_t sz, uint64_t eo, uint64_t esz, uint8_t codec) {
        std::memcpy(t + pos + 0x00, &nm.first, 4);
        std::memcpy(t + pos + 0x04, &nm.second, 4);
        std::memcpy(t + pos + 0x08, &sz, 8);
        std::memcpy(t + pos + 0x10, &eo, 8);
        std::memcpy(t + pos + 0x18, &esz, 8);
        t[pos + 0x40] = codec;
        pos += 0x50;
    };
    put_file(s_main, f_main.size(), e0, f_main.size(), 0);
    put_file(s_npdm, npdm.size(), e1, npdm_z.size(), 1);
    put_file(s_raw, f_raw.size(), e2, f_raw.size(), 0);
    put_file(s_comp, f_comp.size(), e3, comp_z.size(), 1);

    std::memcpy(t + pos, kids, sizeof(kids));
    std::memcpy(t + pool_off, pool.data(), pool.size());

    std::memcpy(img.data() + e0, f_main.data(), f_main.size());
    std::memcpy(img.data() + e1, npdm_z.data(), npdm_z.size());
    std::memcpy(img.data() + e2, f_raw.data(), f_raw.size());
    std::memcpy(img.data() + e3, comp_z.data(), comp_z.size());
    std::memcpy(img.data() + meta_off, meta_blk.data(), meta_blk.size());

    FILE* fp = std::fopen(tmp_path, "wb");
    CHECK(fp != nullptr, "fopen synth NUP failed");
    if (fp) {
        std::fwrite(img.data(), 1, img.size(), fp);
        std::fclose(fp);
    }

    uint64_t probed_tid = 0;
    CHECK(loader::NupArchive::ProbeQuick(tmp_path, &probed_tid), "NupArchive::ProbeQuick failed");
    CHECK(probed_tid == tid, "ProbeQuick tid mismatch");

    loader::NupArchive::NupMetadata nmeta{};
    loader::DisplayImages images;
    CHECK(loader::NupArchive::ProbeMetadata(tmp_path, nmeta, &images), "NupArchive::ProbeMetadata failed");
    CHECK(images.Complete() && images.logo.offset == e2 && images.logo.size == f_raw.size() &&
          !images.logo.zstd && images.logo.stored == f_raw.size(), "embedded raw logo location");
    CHECK(images.background.offset == e3 && images.background.size == f_comp.size() &&
          images.background.zstd && images.background.stored == comp_z.size(), "embedded compressed banner location");
    CHECK(nmeta.program_id == tid, "ProbeMetadata program_id mismatch");
    CHECK(nmeta.title == meta_title, "ProbeMetadata title mismatch");
    CHECK(nmeta.publisher == meta_pub, "ProbeMetadata publisher mismatch");
    CHECK(nmeta.icon_bytes.size() == sizeof(fake_jpg) &&
              std::memcmp(nmeta.icon_bytes.data(), fake_jpg, sizeof(fake_jpg)) == 0,
          "ProbeMetadata icon_bytes mismatch");

    loader::NupArchive nup;
    CHECK(nup.Open(tmp_path), "NupArchive::Open failed");
    CHECK(nup.Selected().supported_languages == language_flags, "NUP control language mask at launch");
    CHECK(nup.Selected().program_id == tid, "Selected program_id mismatch");

    std::vector<uint8_t> got_npdm;
    const uint32_t npdm_idx = nup.FindChildFile(nup.Selected().exefs_dir, "main.npdm");
    CHECK(npdm_idx != UINT32_MAX && nup.ReadFileAll(npdm_idx, got_npdm) && got_npdm == npdm,
          "NupArchive ReadFileAll(main.npdm) mismatch");

    loader::VirtualRomFs vromfs;
    CHECK(vromfs.MountNup(&nup), "VirtualRomFs::MountNup failed");
    CHECK(vromfs.FileCount() == 2u && vromfs.DirCount() == 2u, "VirtualRomFs counts mismatch");

    // Read Wheel.png (at 0x200) and Banner.jpg (16B-aligned after Wheel.png) through VirtualRomFs!
    std::vector<uint8_t> got_raw(f_raw.size(), 0);
    CHECK(vromfs.Read(0x200, got_raw.data(), got_raw.size()) == f_raw.size() && got_raw == f_raw,
          "VirtualRomFs::Read(Wheel.png) mismatch");

    std::vector<uint8_t> got_comp(f_comp.size(), 0);
    const uint64_t comp_ofs = 0x200 + f_raw.size();
    CHECK(vromfs.Read(comp_ofs, got_comp.data(), got_comp.size()) == f_comp.size() && got_comp == f_comp,
          "VirtualRomFs::Read(Banner.jpg) mismatch");

    // Partial sub-range read across middle of zstd member
    std::vector<uint8_t> mid(500, 0);
    CHECK(vromfs.Read(comp_ofs + 1234, mid.data(), mid.size()) == mid.size() &&
              std::memcmp(mid.data(), f_comp.data() + 1234, mid.size()) == 0,
          "VirtualRomFs::Read(Banner.jpg subrange) mismatch");

    // A short/failed physical read is different from virtual alignment padding.
    // Leave the destination suffix intact so a staged guest write can preserve it.
    CHECK(::truncate(tmp_path, static_cast<off_t>(e2 + 123)) == 0, "truncate synthetic extent failed");
    CHECK(loader::NupArchive::ProbeMetadata(tmp_path, nmeta, &images) &&
          !images.logo && !images.background, "truncated images must be ignored");
    std::fill(got_raw.begin(), got_raw.end(), 0xe7);
    CHECK(vromfs.Read(0x200, got_raw.data(), got_raw.size()) == 123 &&
          std::memcmp(got_raw.data(), f_raw.data(), 123) == 0 &&
          std::all_of(got_raw.begin() + 123, got_raw.end(), [](uint8_t v) { return v == 0xe7; }),
          "short read changed unread suffix");
    CHECK(vromfs.Read(0x200 + 123, got_raw.data() + 123, got_raw.size() - 123) == 0 &&
          std::all_of(got_raw.begin() + 123, got_raw.end(), [](uint8_t v) { return v == 0xe7; }),
          "failed read changed destination");

    vromfs.Unmount();
    nup.Close();
    ::unlink(tmp_path);

    // Sub-test 5b: NUP kCodecLz4Block (codec=2, "LZ4B" seekable blocks: compressed + raw + tail)
    {
        char lz4_path[96];
        std::snprintf(lz4_path, sizeof(lz4_path), "/tmp/mariachii_%ld_lz4b.nup", static_cast<long>(getpid()));
        constexpr uint32_t kShift = 12u; // 4096 B blocks
        constexpr uint32_t kBlk = 1u << kShift;
        // 3 blocks: blk0 (4096 B, LZ4 compressed with RLE match), blk1 (4096 B, raw stored), blk2 (777 B, LZ4 compressed)
        std::vector<uint8_t> plain(kBlk * 2u + 777u);
        // Block 0: zstd magic + repeating pattern (compresses cleanly with overlapping match)
        plain[0] = 0x28u; plain[1] = 0xB5u; plain[2] = 0x2Fu; plain[3] = 0xFDu;
        for (size_t i = 4; i < kBlk; ++i) plain[i] = static_cast<uint8_t>('A' + (i & 3u));
        // Block 1: raw incompressible pattern (stored raw, comp_len == raw_len)
        for (size_t i = 0; i < kBlk; ++i) plain[kBlk + i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        // Block 2: repeating 1-byte RLE + literal tail
        for (size_t i = 0; i < 777u; ++i) plain[kBlk * 2u + i] = static_cast<uint8_t>(i < 10u ? (0x30u + i) : 0x7Au);

        auto push_lz4_len = [](std::vector<uint8_t>& out, size_t extra) {
            while (extra >= 255u) { out.push_back(255u); extra -= 255u; }
            out.push_back(static_cast<uint8_t>(extra));
        };
        // Encode Block 0: 8 literals (zstd magic + "ABCD"), then match off=4 len=4088 (overlapping repeat!)
        std::vector<uint8_t> b0;
        b0.push_back((8u << 4) | 15u);
        b0.insert(b0.end(), plain.begin(), plain.begin() + 8);
        b0.push_back(4u); b0.push_back(0u); // offset = 4
        push_lz4_len(b0, (kBlk - 8u) - 4u - 15u);

        // Encode Block 1: raw (comp_len == kBlk)
        std::vector<uint8_t> b1(plain.begin() + kBlk, plain.begin() + kBlk * 2u);

        // Encode Block 2: 11 literals (10 header bytes + 1x 'z'), then match off=1 len=766 (1-byte RLE!)
        std::vector<uint8_t> b2;
        b2.push_back((11u << 4) | 15u);
        b2.insert(b2.end(), plain.begin() + kBlk * 2u, plain.begin() + kBlk * 2u + 11u);
        b2.push_back(1u); b2.push_back(0u); // offset = 1
        push_lz4_len(b2, (777u - 11u) - 4u - 15u);

        std::vector<uint8_t> lz4b;
        const uint32_t bcnt = 3u, z = 0u;
        const uint64_t o0 = 16ull + 4ull * 8ull;
        const uint64_t o1 = o0 + b0.size();
        const uint64_t o2 = o1 + b1.size();
        const uint64_t o3 = o2 + b2.size();
        lz4b.resize(static_cast<size_t>(o0), 0);
        std::memcpy(lz4b.data() + 0, "LZ4B", 4);
        std::memcpy(lz4b.data() + 4, &kShift, 4);
        std::memcpy(lz4b.data() + 8, &bcnt, 4);
        std::memcpy(lz4b.data() + 12, &z, 4);
        const uint64_t offs[4] = {o0, o1, o2, o3};
        std::memcpy(lz4b.data() + 16, offs, sizeof(offs));
        lz4b.insert(lz4b.end(), b0.begin(), b0.end());
        lz4b.insert(lz4b.end(), b1.begin(), b1.end());
        lz4b.insert(lz4b.end(), b2.begin(), b2.end());

        std::string lpool;
        auto ladd = [&](const char* s) -> std::pair<uint32_t, uint32_t> {
            const uint32_t o = static_cast<uint32_t>(lpool.size());
            const uint32_t l = static_cast<uint32_t>(std::strlen(s));
            lpool.append(s, l);
            return {o, l};
        };
        const auto ls_root = ladd(""), ls_exe = ladd("exefs"), ls_rom = ladd("romfs");
        const auto ls_main = ladd("main"), ls_npdm = ladd("main.npdm"), ls_dat = ladd("asset.bin");
        const uint32_t lkids[] = {1, 2, 3, 4, 5}; // dir_count = 3 -> files are 3,4,5
        const uint64_t lneed = 0x30 + 0x40 + 3 * 0x18 + 3 * 0x50;
        const uint64_t lpoff = lneed + sizeof(lkids);
        const uint64_t ltocs = lpoff + lpool.size();
        const uint64_t lblob = align16(0x80 + ltocs);
        const uint64_t le0 = lblob;
        const uint64_t le1 = align16(le0 + f_main.size());
        const uint64_t le2 = align16(le1 + npdm.size());
        const uint64_t ltot = align16(le2 + lz4b.size());

        std::vector<uint8_t> limg(static_cast<size_t>(ltot), 0);
        std::memcpy(limg.data() + 0x00, "NUP\x01", 4);
        std::memcpy(limg.data() + 0x04, &hsz, 2);
        std::memcpy(limg.data() + 0x06, &hver, 2);
        std::memcpy(limg.data() + 0x08, &toc_off, 8);
        std::memcpy(limg.data() + 0x10, &ltocs, 8);
        std::memcpy(limg.data() + 0x38, &lblob, 8);
        std::memcpy(limg.data() + 0x40, &ltot, 8);
        std::memcpy(limg.data() + 0x48, &pcnt, 4);
        uint8_t* lt = limg.data() + 0x80;
        const uint64_t ldc = 3, lfc = 3, lps = lpool.size();
        std::memcpy(lt + 0x00, &tmagic, 4);
        std::memcpy(lt + 0x04, &pcnt, 4);
        std::memcpy(lt + 0x08, &ldc, 8);
        std::memcpy(lt + 0x10, &lfc, 8);
        std::memcpy(lt + 0x18, &lpoff, 8);
        std::memcpy(lt + 0x20, &lps, 8);
        size_t lp = 0x30;
        std::memcpy(lt + lp + 0x00, &tid, 8);
        std::memcpy(lt + lp + 0x08, &rdir, 4);
        std::memcpy(lt + lp + 0x0C, &edir, 4);
        std::memcpy(lt + lp + 0x10, &rfdir, 4);
        lt[lp + 0x18] = loader::NupArchive::kPkgBase;
        lp += 0x40;
        auto lput_dir = [&](std::pair<uint32_t, uint32_t> nm, uint32_t fc, uint32_t cc) {
            std::memcpy(lt + lp + 0x00, &nm.first, 4);
            std::memcpy(lt + lp + 0x04, &nm.second, 4);
            std::memcpy(lt + lp + 0x08, &fc, 4);
            std::memcpy(lt + lp + 0x0C, &cc, 4);
            lp += 0x18;
        };
        lput_dir(ls_root, 0, 2);
        lput_dir(ls_exe, 2, 2);
        lput_dir(ls_rom, 4, 1);
        auto lput_file = [&](std::pair<uint32_t, uint32_t> nm, uint64_t sz, uint64_t eo, uint64_t esz, uint8_t codec) {
            std::memcpy(lt + lp + 0x00, &nm.first, 4);
            std::memcpy(lt + lp + 0x04, &nm.second, 4);
            std::memcpy(lt + lp + 0x08, &sz, 8);
            std::memcpy(lt + lp + 0x10, &eo, 8);
            std::memcpy(lt + lp + 0x18, &esz, 8);
            lt[lp + 0x40] = codec;
            lp += 0x50;
        };
        lput_file(ls_main, f_main.size(), le0, f_main.size(), loader::NupArchive::kCodecRaw);
        lput_file(ls_npdm, npdm.size(), le1, npdm.size(), loader::NupArchive::kCodecRaw);
        lput_file(ls_dat, plain.size(), le2, lz4b.size(), loader::NupArchive::kCodecLz4Block);
        std::memcpy(lt + lp, lkids, sizeof(lkids));
        std::memcpy(lt + lpoff, lpool.data(), lpool.size());
        std::memcpy(limg.data() + le0, f_main.data(), f_main.size());
        std::memcpy(limg.data() + le1, npdm.data(), npdm.size());
        std::memcpy(limg.data() + le2, lz4b.data(), lz4b.size());

        FILE* lfp = std::fopen(lz4_path, "wb");
        CHECK(lfp != nullptr, "fopen synth LZ4B NUP failed");
        if (lfp) { std::fwrite(limg.data(), 1, limg.size(), lfp); std::fclose(lfp); }

        loader::NupArchive lnup;
        CHECK(lnup.Open(lz4_path), "NupArchive::Open(LZ4B) failed");
        const uint32_t dat_idx = lnup.FindChildFile(lnup.Selected().base_romfs_dir, "asset.bin");
        CHECK(dat_idx != UINT32_MAX, "FindChildFile(asset.bin) failed");
        CHECK(lnup.HasZstdMagic(dat_idx) == 1, "HasZstdMagic(LZ4B) failed");
        std::vector<uint8_t> got_all;
        CHECK(lnup.ReadFileAll(dat_idx, got_all) && got_all == plain, "ReadFileAll(LZ4B) mismatch");
        // Cross-block random range spanning end of blk0 + all of raw blk1 + start of blk2
        std::vector<uint8_t> span(kBlk + 500u, 0);
        const uint64_t span_off = kBlk - 200u;
        CHECK(lnup.ReadFileRange(dat_idx, span_off, span.data(), span.size()) == span.size() &&
                  std::memcmp(span.data(), plain.data() + span_off, span.size()) == 0,
              "ReadFileRange(LZ4B cross-block) mismatch");
        loader::VirtualRomFs lrom;
        CHECK(lrom.MountNup(&lnup), "VirtualRomFs::MountNup(LZ4B) failed");
        std::vector<uint8_t> vspan(span.size(), 0);
        CHECK(lrom.Read(0x200 + span_off, vspan.data(), vspan.size()) == vspan.size() && vspan == span,
              "VirtualRomFs::Read(LZ4B cross-block) mismatch");
        lrom.Unmount();
        lnup.Close();
        ::unlink(lz4_path);
    }

    // Sub-test 5c: Pipelined buffered large-zstd spill (>24 MiB, window > 16 MiB fallback, non-2MiB-multiple tail) + cache reuse
    {
        const size_t big_sz = (25u * 1024u * 1024u) + 12345u;
        std::vector<uint8_t> big_plain(big_sz);
        // Highly compressible patterned blocks so ZSTD_compress finishes in ~5 ms while preserving unique bytes per block
        for (size_t i = 0; i < big_sz; ++i) {
            big_plain[i] = static_cast<uint8_t>(((i >> 12) * 37u + (i & 0x3Fu)) & 0xFFu);
        }
        std::vector<uint8_t> big_zstd(ZSTD_compressBound(big_sz));
        ZSTD_CCtx* cctx = ZSTD_createCCtx();
        CHECK(cctx != nullptr, "ZSTD_createCCtx(5c) failed");
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, 1);
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_windowLog, 25); // 32 MiB window > kMaxIndexableWindow (16 MiB) -> exercises .bin spill
        const size_t big_csz = ZSTD_compress2(cctx, big_zstd.data(), big_zstd.size(), big_plain.data(), big_sz);
        ZSTD_freeCCtx(cctx);
        CHECK(!ZSTD_isError(big_csz), "ZSTD_compress2(5c) failed");
        big_zstd.resize(big_csz);

        const char* sp_nup_path = "/tmp/mariachii_test_spill_pipe.nup";
        const char* sp_dir = "/tmp/mariachii_test_spill_pipe_cache";
        std::string spool;
        auto sadd = [&](const char* s) -> std::pair<uint32_t, uint32_t> {
            const uint32_t off = static_cast<uint32_t>(spool.size());
            const uint32_t len = static_cast<uint32_t>(std::strlen(s));
            spool.append(s, len);
            return {off, len};
        };
        const auto s_empty = sadd("");
        const auto s_exe = sadd("exefs");
        const auto s_rom = sadd("romfs");
        const auto s_main = sadd("main");
        const auto s_npdm = sadd("main.npdm");
        const auto s_big = sadd("big_archive.bin");

        const uint32_t skids[5] = {1u, 2u, 3u, 4u, 5u};
        const uint64_t spoff = 0x30u + 0x40u + 3u * 0x18u + 3u * 0x50u + sizeof(skids);
        const uint64_t stsz = spoff + spool.size();
        const uint64_t sboff = (0x80u + stsz + 15ull) & ~15ull;
        const uint64_t se0 = sboff;
        const uint64_t se1 = (se0 + f_main.size() + 15ull) & ~15ull;
        const uint64_t se2 = (se1 + npdm.size() + 15ull) & ~15ull;
        const uint64_t sfsz = se2 + big_zstd.size();

        std::vector<uint8_t> simg(static_cast<size_t>(sfsz), 0);
        std::memcpy(simg.data(), "NUP\x01", 4);
        const uint16_t shsz = 0x80u, shver = 1u;
        const uint64_t stoc = 0x80u;
        const uint32_t spkg = 1u;
        std::memcpy(simg.data() + 0x04, &shsz, 2);
        std::memcpy(simg.data() + 0x06, &shver, 2);
        std::memcpy(simg.data() + 0x08, &stoc, 8);
        std::memcpy(simg.data() + 0x10, &stsz, 8);
        std::memcpy(simg.data() + 0x38, &sboff, 8);
        std::memcpy(simg.data() + 0x40, &sfsz, 8);
        std::memcpy(simg.data() + 0x48, &spkg, 4);

        uint8_t* st = simg.data() + stoc;
        const uint32_t stmag = 0x01434F54u;
        const uint64_t sdirc = 3u, sfilec = 3u, spsz = spool.size();
        std::memcpy(st + 0x00, &stmag, 4);
        std::memcpy(st + 0x04, &spkg, 4);
        std::memcpy(st + 0x08, &sdirc, 8);
        std::memcpy(st + 0x10, &sfilec, 8);
        std::memcpy(st + 0x18, &spoff, 8);
        std::memcpy(st + 0x20, &spsz, 8);
        size_t sp = 0x30u;
        const uint64_t stid = 0x0400555500001000ull;
        const uint32_t sroot = 0u, sexe = 1u, srom = 2u, sver = 0u;
        std::memcpy(st + sp + 0x00, &stid, 8);
        std::memcpy(st + sp + 0x08, &sroot, 4);
        std::memcpy(st + sp + 0x0C, &sexe, 4);
        std::memcpy(st + sp + 0x10, &srom, 4);
        std::memcpy(st + sp + 0x14, &sver, 4);
        st[sp + 0x18] = loader::NupArchive::kPkgBase;
        sp += 0x40u;
        auto sput_dir = [&](std::pair<uint32_t, uint32_t> nm, uint32_t fc, uint32_t cc) {
            std::memcpy(st + sp + 0x00, &nm.first, 4);
            std::memcpy(st + sp + 0x04, &nm.second, 4);
            std::memcpy(st + sp + 0x08, &fc, 4);
            std::memcpy(st + sp + 0x0C, &cc, 4);
            sp += 0x18u;
        };
        sput_dir(s_empty, 0, 2);
        sput_dir(s_exe, 2, 2);
        sput_dir(s_rom, 4, 1);
        auto sput_file = [&](std::pair<uint32_t, uint32_t> nm, uint64_t sz, uint64_t eo, uint64_t esz, uint8_t codec) {
            std::memcpy(st + sp + 0x00, &nm.first, 4);
            std::memcpy(st + sp + 0x04, &nm.second, 4);
            std::memcpy(st + sp + 0x08, &sz, 8);
            std::memcpy(st + sp + 0x10, &eo, 8);
            std::memcpy(st + sp + 0x18, &esz, 8);
            st[sp + 0x40] = codec;
            sp += 0x50u;
        };
        sput_file(s_main, f_main.size(), se0, f_main.size(), loader::NupArchive::kCodecRaw);
        sput_file(s_npdm, npdm.size(), se1, npdm.size(), loader::NupArchive::kCodecRaw);
        sput_file(s_big, big_sz, se2, big_zstd.size(), loader::NupArchive::kCodecZstd);
        std::memcpy(st + sp, skids, sizeof(skids));
        std::memcpy(st + spoff, spool.data(), spool.size());
        std::memcpy(simg.data() + se0, f_main.data(), f_main.size());
        std::memcpy(simg.data() + se1, npdm.data(), npdm.size());
        std::memcpy(simg.data() + se2, big_zstd.data(), big_zstd.size());

        FILE* sfp = std::fopen(sp_nup_path, "wb");
        CHECK(sfp != nullptr, "fopen synth spill NUP failed");
        if (sfp) { std::fwrite(simg.data(), 1, simg.size(), sfp); std::fclose(sfp); }

        char expected_spill[256]{};
        std::snprintf(expected_spill, sizeof(expected_spill), "%s/nup_%016llX_2_%llu.bin",
                      sp_dir, static_cast<unsigned long long>(stid), static_cast<unsigned long long>(big_sz));
        ::unlink(expected_spill);

        loader::NupArchive snup;
        CHECK(snup.Open(sp_nup_path, sp_dir), "NupArchive::Open(5c) failed");
        const uint32_t big_idx = snup.FindChildFile(snup.Selected().base_romfs_dir, "big_archive.bin");
        CHECK(big_idx != UINT32_MAX, "FindChildFile(big_archive.bin) failed");
        // Read past 1 MiB prefix threshold to trigger pipelined spill + verify bytes across 2 MiB boundary + EOF tail
        std::vector<uint8_t> mid(4096u, 0);
        const uint64_t mid_off = (6u * 1024u * 1024u) - 1024u;
        CHECK(snup.ReadFileRange(big_idx, mid_off, mid.data(), mid.size()) == mid.size() &&
                  std::memcmp(mid.data(), big_plain.data() + mid_off, mid.size()) == 0,
              "ReadFileRange(5c mid across 2MiB) mismatch");
        std::vector<uint8_t> tail(20000u, 0);
        const uint64_t tail_off = big_sz - tail.size();
        CHECK(snup.ReadFileRange(big_idx, tail_off, tail.data(), tail.size()) == tail.size() &&
                  std::memcmp(tail.data(), big_plain.data() + tail_off, tail.size()) == 0,
              "ReadFileRange(5c tail) mismatch");
        int raw_fd = -1;
        uint64_t raw_off = 0;
        CHECK(snup.LookupRawFileBacking(big_idx, tail_off, tail.size(), &raw_fd, &raw_off) &&
                  raw_fd >= 0 && raw_off == tail_off,
              "LookupRawFileBacking(5c spill) failed");
        const auto first_mount = snup.BackingGeneration();
        CHECK(first_mount != 0, "missing archive generation");
        snup.Close();
        CHECK(!snup.BackingGeneration(), "stale generation on close");

        // Reopen and verify instant reuse of cached spill file
        CHECK(snup.Open(sp_nup_path, sp_dir), "NupArchive::Open(5c reuse) failed");
        CHECK(snup.BackingGeneration() != 0 && snup.BackingGeneration() != first_mount,
              "source fd generation reused");
        std::fill(tail.begin(), tail.end(), 0);
        CHECK(snup.ReadFileRange(big_idx, tail_off, tail.data(), tail.size()) == tail.size() &&
                  std::memcmp(tail.data(), big_plain.data() + tail_off, tail.size()) == 0,
              "ReadFileRange(5c cached reuse) mismatch");
        snup.Close();
        ::unlink(expected_spill);
        ::rmdir(sp_dir);
        ::unlink(sp_nup_path);
    }

    // Sub-test 5d: ZstdSeekIndex (.zidx) bit-exact random-access seeking (single-frame + multi-frame + 4-thread stress)
    {
        const size_t raw_sz = (36u * 1024u * 1024u) + 7777u;
        std::vector<uint8_t> plain(raw_sz);
        // Mix of repetitive patterns, back-references up to 2 MiB, RLE runs, and pseudo-random blocks
        // so compressed, raw, RLE, treeless, repeat-FSE, and rep[0..2] codepaths are ALL exercised!
        uint64_t rng = 0x9E3779B97F4A7C15ull;
        auto next_u32 = [&]() -> uint32_t {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return static_cast<uint32_t>((rng * 2685821657736338717ull) >> 32);
        };
        for (size_t off = 0; off < raw_sz; ) {
            const size_t blk = std::min<size_t>(65536u, raw_sz - off);
            const uint32_t mode = static_cast<uint32_t>((off >> 16) % 5u);
            if (mode == 0u) {
                // RLE-friendly constant run
                std::memset(plain.data() + off, static_cast<int>((off >> 16) & 0xFFu), blk);
            } else if (mode == 1u) {
                // Structured periodic pattern (Huffman + FSE)
                for (size_t j = 0; j < blk; ++j) {
                    plain[off + j] = static_cast<uint8_t>(((j * 13u + (off >> 12)) ^ (j >> 3)) & 0x7Fu);
                }
            } else if (mode == 2u && off >= 1500000u) {
                // Long back-reference (~1.4 MiB back) inside 2 MiB zstd window!
                std::memcpy(plain.data() + off, plain.data() + (off - 1400000u), blk);
                plain[off + 17] ^= 0x5Au;
            } else if (mode == 3u) {
                // Incompressible pseudo-random bytes (triggers raw blocks!)
                for (size_t j = 0; j < blk; ++j) {
                    plain[off + j] = static_cast<uint8_t>(next_u32() & 0xFFu);
                }
            } else {
                // Mixed short-match + literal distribution
                for (size_t j = 0; j < blk; ++j) {
                    plain[off + j] = static_cast<uint8_t>((j < 64u) ? (next_u32() & 0xFFu)
                                                                    : plain[off + j - 37u] + static_cast<uint8_t>((j & 7u) == 0u));
                }
            }
            off += blk;
        }

        // Compress as a single frame with windowLog=21 (2 MiB, matching real NUP zstd streams) + checksum!
        ZSTD_CCtx* cctx = ZSTD_createCCtx();
        CHECK(cctx != nullptr, "ZSTD_createCCtx(5d) failed");
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, 3);
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_windowLog, 21);
        ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, 1);
        std::vector<uint8_t> comp(ZSTD_compressBound(raw_sz));
        const size_t csz = ZSTD_compress2(cctx, comp.data(), comp.size(), plain.data(), raw_sz);
        ZSTD_freeCCtx(cctx);
        CHECK(!ZSTD_isError(csz), "ZSTD_compress2(5d) failed");
        comp.resize(csz);

        const char* comp_path = "/tmp/mariachii_test_zidx_src.bin";
        const char* zidx_path = "/tmp/mariachii_test_zidx.zidx";
        ::unlink(zidx_path);
        {
            FILE* fp = std::fopen(comp_path, "wb");
            CHECK(fp != nullptr, "fopen zidx src failed");
            if (fp) {
                const uint8_t pad[32]{};
                std::fwrite(pad, 1, sizeof(pad), fp); // test non-zero extent_offset (32 B)!
                std::fwrite(comp.data(), 1, comp.size(), fp);
                std::fclose(fp);
            }
        }
        const int src_fd = ::open(comp_path, O_RDONLY);
        CHECK(src_fd >= 0, "open zidx src failed");

        uint64_t probed_win = 0;
        CHECK(loader::ZstdSeekIndex::ProbeIndexable(src_fd, 32ull, comp.size(), raw_sz, &probed_win) &&
                  probed_win == (2ull << 20),
              "ZstdSeekIndex::ProbeIndexable failed (win=%llu)", static_cast<unsigned long long>(probed_win));

        std::atomic<uint64_t> prog{0};
        loader::ZstdSeekIndex zidx;
        CHECK(zidx.BuildAndOpen(zidx_path, "synth_36m.bin", src_fd, 32ull, comp.size(), raw_sz,
                                &prog, 4ull << 20),
              "ZstdSeekIndex::BuildAndOpen failed");
        CHECK(prog.load() == raw_sz && zidx.CheckpointCount() >= 8u,
              "ZstdSeekIndex checkpoint/progress mismatch (prog=%llu cps=%zu)",
              static_cast<unsigned long long>(prog.load()), zidx.CheckpointCount());

        // Verify 60 random seeks (forward, backward, cross-checkpoint, window-hit, EOF tail) bit-for-bit!
        std::vector<uint8_t> got;
        for (int iter = 0; iter < 60; ++iter) {
            const uint64_t off = (iter == 0) ? 0ull
                               : (iter == 1) ? (raw_sz - 12345u)
                               : (iter == 2) ? ((16ull << 20) - 512u) // straddles checkpoint boundary
                               : (static_cast<uint64_t>(next_u32()) % (raw_sz - 65536u));
            const size_t len = (iter == 1) ? 12345u
                             : (iter == 2) ? 300000u
                             : (1024u + (next_u32() % 131072u));
            const size_t want = static_cast<size_t>(std::min<uint64_t>(len, raw_sz - off));
            got.assign(want, 0);
            const size_t n = zidx.ReadRange(off, got.data(), want);
            CHECK(n == want && std::memcmp(got.data(), plain.data() + off, want) == 0,
                  "ZstdSeekIndex ReadRange mismatch iter=%d off=%llu len=%zu",
                  iter, static_cast<unsigned long long>(off), want);
        }

        // Verify 4-thread concurrent random seeks + instant reopen reuse from disk!
        zidx.Close();
        CHECK(zidx.OpenExisting(zidx_path, src_fd, 32ull, comp.size(), raw_sz),
              "ZstdSeekIndex::OpenExisting reuse failed");
        struct ThrCtx {
            const loader::ZstdSeekIndex* zidx;
            const std::vector<uint8_t>* plain;
            uint64_t seed;
            std::atomic<bool>* ok;
        };
        std::atomic<bool> mt_ok{true};
        ThrCtx tctx[4];
        pthread_t tids[4]{};
        auto thr_fn = [](void* arg) -> void* {
            auto* c = static_cast<ThrCtx*>(arg);
            uint64_t s = c->seed;
            std::vector<uint8_t> buf(65536u);
            for (int k = 0; k < 20; ++k) {
                s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                const uint64_t r = s * 2685821657736338717ull;
                const uint64_t off = r % (c->plain->size() - 65536u);
                const size_t len = 4096u + static_cast<size_t>((r >> 32) % 60000u);
                if (c->zidx->ReadRange(off, buf.data(), len) != len ||
                    std::memcmp(buf.data(), c->plain->data() + off, len) != 0) {
                    c->ok->store(false, std::memory_order_release);
                    break;
                }
            }
            return nullptr;
        };
        for (int i = 0; i < 4; ++i) {
            tctx[i] = {&zidx, &plain, 0x10001ull * static_cast<uint64_t>(i + 1), &mt_ok};
            pthread_create(&tids[i], nullptr, thr_fn, &tctx[i]);
        }
        for (int i = 0; i < 4; ++i) pthread_join(tids[i], nullptr);
        CHECK(mt_ok.load(), "ZstdSeekIndex 4-thread concurrent ReadRange mismatch");

        zidx.Close();
        ::close(src_fd);
        ::unlink(zidx_path);
        ::unlink(comp_path);
        std::printf("  PASS (ZstdSeekIndex .zidx single-frame + random + 4-thread bit-exact OK)\n");
    }
}

void TestPhase2ShaderRecompilerPorts() {
    std::printf("[TEST] Phase 2 SM86 native compiler (FSEL, SGXT, FRND.F16, I2F, SHF, F2I, CALL/RET, barriers, bindless cbuf, atomics)...\n");
    struct Instruction { uint32_t words[4]; };

    constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
    constexpr Instruction kNop{{0x00007918u, 0u, 0u, 0u}};

    auto compile_cs = [](const Instruction* insns, size_t count, const char* label,
                         uint32_t wg_x = 32u, uint32_t wg_y = 1u, uint32_t wg_z = 1u,
                         uint32_t smem = 0x1000u) -> shader::Switch2SpirvOutput {
        shader::ShaderEnvContext env{};
        env.workgroup_size[0] = wg_x;
        env.workgroup_size[1] = wg_y;
        env.workgroup_size[2] = wg_z;
        env.shared_mem_size = smem;
        const shader::ProgramView view{
            reinterpret_cast<const uint8_t*>(insns),
            count * sizeof(Instruction),
            0x10000000ull,
            shader::ProgramIsa::Sm86,
            shader::ProgramStage::Compute,
        };
        auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "%s: native compile failed: %s", label, out.error);
        if (out.ok) {
            std::string serr;
            CHECK(ValidateSpirv(out.spirv, &serr), "%s: SPIR-V invalid: %s", label, serr.c_str());
        }
        return out;
    };

    // SGXT (0x21a), FRND.F16 RM/RP (0x307), I2F (0x306) H0/H1/U16.RZ/U32.RZ,
    // SHF (0x819/0x419/0x219), USHF (0x899), BMSK (0x21b), F2I (0x305), F2F (0x304),
    // FMUL (0x220), F2FP (0x23e), FSEL (0xc08/0x208), BRA.U (0x547)
    {
        constexpr Instruction kFsel{{0x20207208u, 0x00000005u, 0x07800000u, 0x000fca00u}};
        constexpr Instruction kSgxt{{0x1510721au, 16u, 0u, 0u}};
        constexpr Instruction kFloorF16{{0x000e7307u, 0x00000006u, 0x00104800u, 0x001e3000u}};
        constexpr Instruction kCeilF16{{0x000e7307u, 0x00000006u, 0x00108800u, 0x001e3000u}};
        constexpr Instruction kI2fH0{{0x00287306u, 0x00000028u, 0x00100800u, 0x000fe200u}};
        constexpr Instruction kI2fH1{{0x00287306u, 0x10000028u, 0x00100800u, 0x000fe200u}};
        constexpr Instruction kI2fF32U16Rz{{0x00307306u, 0x00000028u, 0x0010d000u, 0x000e2200u}};
        constexpr Instruction kI2fF32U32Rz{{0x00307306u, 0x00000028u, 0x0020d000u, 0x000e2200u}};
        constexpr Instruction kShfWrap{{0xff0c7819u, 33u, 0x00011e0cu, 0x008fc800u}};
        constexpr Instruction kShfClamp{{0xff0c7819u, 32u, 0x0001160cu, 0x008fc800u}};
        constexpr Instruction kShfR419{{0xff067419u, 0x0000000au, 0x00011e05u, 0x000fc200u}};
        constexpr Instruction kShfLS32{{0x00007819u, 0x00000002u, 0x00000cffu, 0x000fc800u}};
        constexpr Instruction kShfLU64{{0x060d7819u, 0x00000005u, 0x00000affu, 0x000fc400u}};
        constexpr Instruction kShfLU64Hi{{0x060d7819u, 0x00000025u, 0x00000affu, 0x000fc400u}};
        constexpr Instruction kUshfLS32W{{0x00017899u, 0x00000004u, 0x08000c3fu, 0x001fc200u}};
        constexpr Instruction kF2iF32NonNtz{{0x00037305u, 0x00000003u, 0x0021d100u, 0x001e0200u}};
        constexpr Instruction kF2iF16NonNtz{{0x00027305u, 0x00000001u, 0x0010d100u, 0x001e0200u}};
        constexpr Instruction kShfLU64Hi35{{0x02077819u, 0x00000023u, 0x00010affu, 0x000fc200u}};
        constexpr Instruction kShfLS32Reg{{0x02037219u, 0x00000003u, 0x00000cffu, 0x003fc600u}};
        constexpr Instruction kBmskWrap{{0x0609721bu, 0x00000007u, 0x00000800u, 0x000fc200u}};
        constexpr Instruction kF2fF32F16H1{{0x00027304u, 0x10000001u, 0x00101000u, 0x001e0200u}};
        constexpr Instruction kFmulDnz{{0x04037220u, 0x00000003u, 0x004010ffu, 0x003fca00u}};
        constexpr Instruction kF2fpRz{{0x0303723eu, 0x00000002u, 0x000180ffu, 0x003fc400u}};
        constexpr Instruction kBraUZero{{0x08007547u, 0x00000001u, 0x0b800000u, 0x003fc200u}};

        const Instruction alu_prog[] = {
            kFsel, kSgxt, kFloorF16, kCeilF16,
            kI2fH0, kI2fH1, kI2fF32U16Rz, kI2fF32U32Rz,
            kShfWrap, kShfClamp, kShfR419, kShfLS32, kShfLU64, kShfLU64Hi,
            kUshfLS32W, kF2iF32NonNtz, kF2iF16NonNtz, kShfLU64Hi35, kShfLS32Reg,
            kBmskWrap, kF2fF32F16H1, kFmulDnz, kF2fpRz, kBraUZero, kExit,
        };
        compile_cs(alu_prog, std::size(alu_prog), "SM86 Phase 2 ALU/convert/shift/BRA.U");
    }

    // Directed-rounding FMUL.FTZ.RP / FMUL.FTZ.RM: verify Directed() decorates BOTH
    // OpFConvert (F64->F32 and F32->F64) with NoContraction so NIR cannot collapse
    // f2f64(f2f32(exact)) -> exact and delete the directed-rounding adjustment.
    {
        auto verify_fconvert_precise = [](const std::vector<uint32_t>& spv, const char* label) {
            std::unordered_set<uint32_t> no_contraction_ids;
            uint32_t fconvert_total = 0u;
            uint32_t fconvert_precise = 0u;
            size_t i = 5u;
            while (i < spv.size()) {
                const uint32_t wc = spv[i] >> 16;
                const uint32_t op = spv[i] & 0xFFFFu;
                if (wc == 0u || i + wc > spv.size()) break;
                if (op == 71u && wc >= 3u && spv[i + 2u] == 42u) {
                    no_contraction_ids.insert(spv[i + 1u]);
                } else if (op == 115u && wc >= 4u) { // OpFConvert
                    ++fconvert_total;
                    if (no_contraction_ids.count(spv[i + 2u])) ++fconvert_precise;
                }
                i += wc;
            }
            CHECK(fconvert_total >= 4u && fconvert_precise == fconvert_total,
                  "%s: expected all %u Directed() OpFConvert ops decorated NoContraction (got %u)",
                  label, fconvert_total, fconvert_precise);
        };
        // Load R0, R1 from SSBO so FMUL.FTZ.RP / FMUL.FTZ.RM stay live, then store results back.
        constexpr Instruction kLdcBase{{0x000a7b82u | (255u << 24), 0u, (5u << 9), 0u}};
        constexpr Instruction kLdg01{{0x0a007981u, 0u, (5u << 9), 0u}};
        // FMUL.FTZ.RP R2, R0, R1 (scale=4, ftz=1, round=2) & FMUL.FTZ.RM R3, R0, R1 (round=1)
        constexpr Instruction kFmulFtzRp{{0x00027220u, 0x00000001u, 0x004180ffu, 0x003fca00u}};
        constexpr Instruction kFmulFtzRm{{0x00037220u, 0x00000001u, 0x004140ffu, 0x003fca00u}};
        constexpr Instruction kStg23{{0x0a007986u, 2u | (8u << 8), (5u << 9), 0u}};
        const Instruction dir_prog[] = {kLdcBase, kLdg01, kFmulFtzRp, kFmulFtzRm, kStg23, kExit};
        const auto saved_fc = shader::native_cache::GetHostFloatControls();
        for (bool ftz32 : {false, true}) {
            shader::HostFloatControls fc = saved_fc;
            fc.fp32_denorm_flush = ftz32;
            shader::SetHostFloatControls(fc);
            const auto out = compile_cs(dir_prog, std::size(dir_prog),
                                        ftz32 ? "SM86 Directed FMUL.FTZ.RP/RM (hw_ftz)"
                                              : "SM86 Directed FMUL.FTZ.RP/RM (no_ftz)");
            if (out.ok) verify_fconvert_precise(out.spirv, ftz32 ? "SM86 Directed hw_ftz" : "SM86 Directed");
        }
        shader::SetHostFloatControls(saved_fc);
    }

    // Callee CALL.REL.NOINC + RET.REL.NODEC
    {
        // [0] MOV R6, 0x20 (return PC = index 2 = 0x20)
        // [1] CALL.REL.NOINC +0x10 (target index 3 = 0x30)
        // [2] EXIT
        // [3] IMAD.MOV.U32 R40, RZ, RZ, -1
        // [4] RET.REL.NODEC R6, -0x50 (4*16 + 16 - 0x50 + 0x20 == 0x20 == caller_pc + 16)
        constexpr Instruction kMovLink{{0x00067802u, 0x00000020u, 0x00000f00u, 0x000fe200u}};
        constexpr Instruction kCallRel{{0x00007944u, 0x00000010u, 0x03c00000u, 0x000fe200u}};
        constexpr Instruction kWriteR40{{0xff28b424u, 0xffffffffu, 0x078e00ffu, 0x000fe400u}};
        constexpr Instruction kRetR6{{0x06007950u, 0xffffffb0u, 0x03c3ffffu, 0x000fea00u}};
        const Instruction call_prog[] = {kMovLink, kCallRel, kExit, kWriteR40, kRetR6};
        compile_cs(call_prog, std::size(call_prog), "SM86 CALL/RET");
    }

    // SHF.R.U32.C.HI + I2F.F16.U16 + FRND.F16.RM + WARPSYNC/BSYNC/BREAK barrier semantics
    {
        constexpr Instruction kMovConst{{0x000c7802u, 0x80000001u, 0x00000f00u, 0x000fe200u}};
        constexpr Instruction kShfConst{{0xff0c7819u, 32u, 0x0001160cu, 0x008fc800u}};
        constexpr Instruction kI2fConst{{0x00067306u, 0x0000000cu, 0x00100800u, 0x000fe200u}};
        constexpr Instruction kFrndConst{{0x000e7307u, 0x00000006u, 0x00104800u, 0x001e3000u}};
        const Instruction const_prog[] = {kMovConst, kShfConst, kI2fConst, kFrndConst, kExit};
        compile_cs(const_prog, std::size(const_prog), "SM86 SHF+I2F+FRND");

        constexpr Instruction kWarpsyncImm{{0x00007948u, 0xffffffffu, 0x03800000u, 0x000fe200u}};
        constexpr Instruction kBsyncB0{{0x00007941u, 0x00000000u, 0x03800000u, 0x000fea00u}};
        constexpr Instruction kStsRz{{0xff007388u, 0x000000ffu, 0x00000800u, 0x000fe200u}};
        constexpr Instruction kLdsR3{{0xff037984u, 0x00000000u, 0x00000800u, 0x000e2200u}};
        const Instruction bar_prog[] = {kStsRz, kBsyncB0, kLdsR3, kWarpsyncImm, kExit};

        // Single-warp compute (8x4x1): BSYNC+smem & WARPSYNC emit OpMemoryBarrier (225) and 0 OpControlBarrier (224).
        const auto sw_out = compile_cs(bar_prog, std::size(bar_prog), "SM86 single-warp BSYNC+WARPSYNC", 8u, 4u, 1u);
        if (sw_out.ok) {
            size_t ctrl_barriers = 0u, mem_barriers = 0u;
            for (size_t i = 5u; i < sw_out.spirv.size();) {
                const uint32_t wc = sw_out.spirv[i] >> 16;
                const uint32_t op = sw_out.spirv[i] & 0xFFFFu;
                if (wc == 0u || i + wc > sw_out.spirv.size()) break;
                if (op == 224u) ++ctrl_barriers;
                if (op == 225u) ++mem_barriers;
                i += wc;
            }
            CHECK(ctrl_barriers == 0u && mem_barriers >= 2u,
                  "Single-warp BSYNC+WARPSYNC expected 0 ctrl and >=2 mem barriers, got ctrl=%zu mem=%zu",
                  ctrl_barriers, mem_barriers);
        }

        // Multi-warp compute (64x1x1): WARPSYNC emits Subgroup OpControlBarrier (224).
        const auto mw_out = compile_cs(bar_prog, std::size(bar_prog), "SM86 multi-warp WARPSYNC", 64u, 1u, 1u);
        if (mw_out.ok) {
            size_t ctrl_barriers = 0u;
            for (size_t i = 5u; i < mw_out.spirv.size();) {
                const uint32_t wc = mw_out.spirv[i] >> 16;
                const uint32_t op = mw_out.spirv[i] & 0xFFFFu;
                if (wc == 0u || i + wc > mw_out.spirv.size()) break;
                if (op == 224u) ++ctrl_barriers;
                i += wc;
            }
            CHECK(ctrl_barriers >= 1u, "Multi-warp WARPSYNC expected >=1 OpControlBarrier, got %zu", ctrl_barriers);
        }

        // Single-warp BSYNC (0x941) must stop scanning at function_limit and never walk into
        // an unmapped guard page when ProgramView::size spans beyond the terminal EXIT.
        {
            const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
            void* guarded = ::mmap(nullptr, page_sz * 2u, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            CHECK(guarded != MAP_FAILED, "mmap failed for single-warp BSYNC guard-page test");
            if (guarded != MAP_FAILED) {
                CHECK(::mprotect(static_cast<uint8_t*>(guarded) + page_sz, page_sz, PROT_NONE) == 0,
                      "mprotect PROT_NONE failed for guard page");
                const size_t prog_bytes = sizeof(bar_prog);
                uint8_t* tail = static_cast<uint8_t*>(guarded) + page_sz - prog_bytes;
                std::memcpy(tail, bar_prog, prog_bytes);
                shader::ShaderEnvContext env{};
                env.workgroup_size[0] = 32u;
                env.workgroup_size[1] = 1u;
                env.workgroup_size[2] = 1u;
                env.shared_mem_size = 0x1000u;
                shader::ProgramView view{tail, 0x100000u, 0x1438fffb0ull,
                                         shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};
                const auto gp_out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
                CHECK(gp_out.ok && !gp_out.spirv.empty(),
                      "Single-warp BSYNC right before guard page failed: %s", gp_out.error);
                if (gp_out.ok) {
                    std::string val_err;
                    CHECK(ValidateSpirv(gp_out.spirv, &val_err),
                          "Single-warp BSYNC guard-page spirv-val failed: %s", val_err.c_str());
                }
                ::munmap(guarded, page_sz * 2u);
            }
        }
    }

    // SM86 PointerRank: IADD3 adding a scalar cbuf offset (4B- or 8B-aligned) to an IADD3.X-paired
    // 64-bit SSBO base pointer must preserve the real SSBO base and never fabricate a bogus SSBO.
    {
        auto make_iadd3_cb = [](uint32_t rd, uint32_t ra, uint32_t bank, uint32_t off,
                                bool extended, uint32_t p_out, uint32_t p_in) -> Instruction {
            const uint32_t w0 = 0x7a10u | (rd << 16) | (ra << 24);
            const uint32_t w1 = ((off & 0xffffu) << 6) | ((bank & 0x1fu) << 22);
            const uint32_t w2 = 0xffu | (extended ? (1u << 10) : 0u) | (15u << 13) |
                                ((p_out & 7u) << 17) | (7u << 20) | ((p_in & 15u) << 23);
            return Instruction{{w0, w1, w2, 0u}};
        };
        constexpr Instruction kLdg64{{0x7981u | (6u << 16) | (4u << 24), 0u, (1u << 8) | (5u << 9), 0u}};
        constexpr Instruction kLdcOut{{0x000a7b82u | (255u << 24), (0x720u << 6), (5u << 9), 0u}};
        constexpr Instruction kStg64{{0x7986u | (10u << 24), 6u, (1u << 8) | (5u << 9), 0u}};

        for (uint32_t scalar_off : {0x70cu, 0x708u}) {
            const Instruction ptr_prog[] = {
                make_iadd3_cb(0u, 255u, 0u, scalar_off, false, 7u, 15u), // R0 = scalar_off (c[0][0x70c/0x708])
                make_iadd3_cb(4u, 0u, 0u, 0x700u, false, 0u, 15u),       // R4 = R0 + c[0][0x700], P0 = carry
                make_iadd3_cb(5u, 255u, 0u, 0x704u, true, 7u, 0u),       // R5 = 0 + c[0][0x704] + P0
                kLdg64,
                kLdcOut,
                kStg64,
                kExit,
            };
            const auto out = compile_cs(ptr_prog, std::size(ptr_prog), "SM86 IADD3 64-bit ptr vs cbuf scalar");
            if (out.ok) {
                CHECK(out.ssbo_count == 2u,
                      "Expected 2 SSBOs (0x700 & 0x720) for scalar_off=0x%x, got %u",
                      scalar_off, out.ssbo_count);
                bool has_src = false, has_dst = false, has_bogus = false;
                for (const auto& b : out.bindings) {
                    if (b.type != 1) continue;
                    if (b.cbuf_index == 0u && b.cbuf_offset == 0x700u) has_src = true;
                    if (b.cbuf_index == 0u && b.cbuf_offset == 0x720u) has_dst = true;
                    if (b.cbuf_index == 0u && b.cbuf_offset == scalar_off) has_bogus = true;
                }
                CHECK(has_src && has_dst && !has_bogus,
                      "Bad SSBO binding for scalar_off=0x%x (src=%d dst=%d bogus=%d)",
                      scalar_off, int(has_src), int(has_dst), int(has_bogus));
            }
        }
    }

    // SM86 bindless-cbuf ALU operands (cx[URn][off]) + shared-memory atomics (ATOMS/ATOMS.CAS)
    {
        constexpr Instruction kUldc64Ur4{{
            0x7ab9u | (4u << 16) | (63u << 24),
            (0x540u << 6) | (17u << 22),
            (5u << 9),
            0u,
        }};
        constexpr Instruction kImadBindless{{
            0x7624u | (0u << 16) | (255u << 24),
            4u | (0x10u << 6),
            0x078e00ffu | (1u << 27),
            0u,
        }};
        constexpr Instruction kFaddBindless{{
            0x7621u | (1u << 16) | (0u << 24),
            4u | (0x20u << 6),
            (1u << 27),
            0u,
        }};
        constexpr Instruction kFfmaBindless{{
            0x7623u | (2u << 16) | (1u << 24),
            4u | (0x30u << 6),
            0u | (1u << 27),
            0u,
        }};
        // Keep R2 live via STG.E.32 [R10], R2 (SSBO at c[0][0x40])
        constexpr Instruction kLdcOut{{0x000a7b82u | (255u << 24), (0x40u << 6), (5u << 9), 0u}};
        constexpr Instruction kStgOut{{0x00007986u | (10u << 24), 2u, (4u << 9), 0u}};
        const Instruction bl_prog[] = {kUldc64Ur4, kImadBindless, kFaddBindless, kFfmaBindless,
                                       kLdcOut, kStgOut, kExit};
        const auto bl_out = compile_cs(bl_prog, std::size(bl_prog), "SM86 bindless-cbuf ALU");
        if (bl_out.ok) {
            bool saw_bindless_ssbo = false;
            for (const auto& b : bl_out.bindings) {
                if (shader::IsBindlessCbufBinding(b) && b.cbuf_index == 17u && b.cbuf_offset == 0x540u) {
                    saw_bindless_ssbo = true;
                }
            }
            CHECK(saw_bindless_ssbo, "Expected bindless cbuf SSBO binding from cx[UR4][off]");
        }

        constexpr Instruction kAtomsCasU32{{0x0204738du, 0x00000003u, 0x00000005u, 0x000e0200u}};
        constexpr Instruction kAtomsCasU64{{0x0204738du, 0x00000006u, 0x00000408u, 0x000e0200u}};
        constexpr Instruction kAtomsUgprAdd{{0x0204798cu, 0x00000003u, 0x08000000u, 0x000e0200u}};
        constexpr Instruction kAtomsUgprAddU64{{0x0204798cu, 0x00000006u, 0x08000400u, 0x000e0200u}};
        const Instruction atoms_prog[] = {
            kNop, kAtomsCasU32, kAtomsCasU64, kAtomsUgprAdd, kAtomsUgprAddU64, kExit,
        };
        compile_cs(atoms_prog, std::size(atoms_prog), "SM86 ATOMS / ATOMS.CAS");
    }

    // Negative check: unresolved global reduction (RED.E.U64 RZ without SSBO descriptor) rejects cleanly
    {
        constexpr Instruction kRedU64Rz{{0x0cff798eu, 0x000000ffu, 0x0010e500u, 0x000fea00u}};
        const Instruction bad_prog[] = {kRedU64Rz, kExit};
        shader::ShaderEnvContext env{};
        env.workgroup_size[0] = 32u;
        const shader::ProgramView view{
            reinterpret_cast<const uint8_t*>(bad_prog), sizeof(bad_prog),
            0x10000000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
        };
        const auto rej = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(!rej.ok, "Unresolved RED.E.U64 RZ must reject cleanly");
    }

    // Test 18B: HandleProgram boolean constants from uniform carry chain (UIADD3 + UIADD3.X -> LDG -> SUST.P)
    {
        const Instruction hp_bool_prog[] = {
            {{0x00047ab9u, 0x00003800u, 0x00000a00u, 0x000fe200u}}, // ULDC.64 UR4, c[0][0xe0]
            {{0x04047890u, 0x00000080u, 0x0ff1e03fu, 0x000fc800u}}, // UIADD3 UR4, UP0, UR4, 0x80, URZ
            {{0x3f057290u, 0x00000005u, 0x087fe43fu, 0x000fe400u}}, // UIADD3.X UR5, URZ, UR5, URZ, UP0, !UPT
            {{0x00007c02u, 0x00000004u, 0x08000f00u, 0x000fc800u}}, // MOV R0, UR4
            {{0x00017c02u, 0x00000005u, 0x08000f00u, 0x000fca00u}}, // MOV R1, UR5
            {{0x003a7381u, 0xffffb000u, 0x001ea900u, 0x00052200u}}, // LDG.E.STRONG.SM R58, [R0+-0x50]
            {{0x2500799cu, 0x2000000cu, 0x00100f3au, 0x010fe200u}}, // SUST.P.1D_BUFFER [R37], R12, R58
            kExit,
        };
        const auto out = compile_cs(hp_bool_prog, std::size(hp_bool_prog), "SM86 HandleProgram bool constants");
        CHECK(out.ok, "Test 18B failed: %s", out.error);
        CHECK(out.handle_programs.size() == 1u,
              "Test 18B expected 1 handle program, got %zu", out.handle_programs.size());
        constexpr uint64_t kBaseVa = 0x0000000100001000ull;
        constexpr uint32_t kWantHandle = 0x00001234u;
        const uint32_t got = shader::descriptor::EvaluatePlan(
            out.handle_programs[0],
            [](uint32_t bank, uint32_t off) -> uint32_t {
                if (bank == 0u && off == 0xe0u) return static_cast<uint32_t>(kBaseVa);
                if (bank == 0u && off == 0xe4u) return static_cast<uint32_t>(kBaseVa >> 32);
                return 0u;
            },
            [](uint64_t va) -> uint32_t {
                return (va == kBaseVa + 0x80u - 0x50u) ? kWantHandle : 0u;
            });
        CHECK(got == kWantHandle, "Test 18B EvaluatePlan got 0x%x want 0x%x", got, kWantHandle);
    }

    // Test 18C: Unrolled 70-bin sequential early-exit chain (stop > target wrapped by OpLoopMerge)
    {
        constexpr size_t kBins = 70u;
        constexpr size_t kBinInsns = 4u;
        const size_t end_idx = kBins * kBinInsns;
        std::vector<Instruction> bins;
        bins.reserve(end_idx + 1u);
        for (size_t b = 0; b < kBins; ++b) {
            const int32_t rel_next1 = static_cast<int32_t>((kBinInsns - 1u) * 16u);
            const int32_t rel_next2 = static_cast<int32_t>((kBinInsns - 2u) * 16u);
            const int32_t rel_end = static_cast<int32_t>((end_idx - (b * kBinInsns + 2u) - 1u) * 16u);
            bins.push_back({{0x00008947u, static_cast<uint32_t>(rel_next1), 0x03800000u, 0x000fea00u}}); // @!P0 BRA next_bin
            bins.push_back({{0x00009947u, static_cast<uint32_t>(rel_next2), 0x03800000u, 0x000fea00u}}); // @!P1 BRA next_bin
            bins.push_back({{0x00008947u, static_cast<uint32_t>(rel_end), 0x03800000u, 0x000fea00u}});   // @!P0 BRA common_end
            bins.push_back(kNop);
        }
        bins.push_back(kExit);
        const auto out = compile_cs(bins.data(), bins.size(), "SM86 70-bin unrolled early-exit chain");
        CHECK(out.ok, "Test 18C failed: %s", out.error);
    }

    // Wave 21: SM86 LDTRAM.AB / LDTRAM.C + IPA.PASS.OFFSET + BaryCoordKHR (a[0x3b8]/a[0x3bc])
    {
        std::vector<uint8_t> fs_bytes(128u + 6u * 16u, 0u);
        uint32_t sph[32]{};
        sph[18] = 0xFu; // RT0 RGBA output
        std::memcpy(fs_bytes.data(), sph, sizeof(sph));
        const uint32_t code[6][4] = {
            {0x3f0c73adu, 0x00000000u, 0x0800002cu, 0x000ee200u}, // LDTRAM.AB R12, a[0xb0]
            {0x3f0273adu, 0x00000000u, 0x0800012cu, 0x000ee200u}, // LDTRAM.C R2, a[0xb0]
            {0x00207326u, 0x0000000eu, 0x000e201fu, 0x000e6200u}, // IPA.PASS.OFFSET R32, a[0x7c], R14
            {0x001a7326u, 0x0000000eu, 0x000e20eeu, 0x000e6200u}, // IPA.PASS.OFFSET R26, a[0x3b8], R14
            {0x00187326u, 0x0000000eu, 0x000e20efu, 0x00026200u}, // IPA.PASS.OFFSET R24, a[0x3bc], R14
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        std::memcpy(fs_bytes.data() + 128u, code, sizeof(code));
        shader::CompileInput in{};
        in.program.bytes = fs_bytes.data();
        in.program.size = fs_bytes.size();
        in.program.gpu_va = 0x20000000ull;
        in.program.isa = shader::ProgramIsa::Sm86;
        in.program.stage = shader::ProgramStage::Fragment;
        shader::native::StageLink link{};
        const auto out = shader::native::CompileStage(in, link);
        CHECK(out.ok, "Wave 21 LDTRAM compile failed: %s", out.error);
        std::string spv_err;
        CHECK(ValidateSpirv(out.spirv, &spv_err), "Wave 21 LDTRAM SPIR-V invalid: %s", spv_err.c_str());
        bool has_cap = false, has_per_vtx = false, has_bary = false, has_ext = false;
        size_t pos = 5u;
        while (pos < out.spirv.size()) {
            const uint32_t hdr = out.spirv[pos];
            const uint32_t wc = hdr >> 16;
            const uint32_t op = hdr & 0xFFFFu;
            if (wc == 0u || pos + wc > out.spirv.size()) break;
            if (op == 17u && wc >= 2u && out.spirv[pos + 1u] == 5284u) has_cap = true; // FragmentBarycentricKHR
            if (op == 71u && wc >= 3u && out.spirv[pos + 2u] == 5285u) has_per_vtx = true; // PerVertexKHR
            if (op == 71u && wc >= 4u && out.spirv[pos + 2u] == 11u && out.spirv[pos + 3u] == 5286u) has_bary = true; // BuiltIn BaryCoordKHR
            if (op == 10u && wc >= 2u) {
                const char* s = reinterpret_cast<const char*>(&out.spirv[pos + 1u]);
                if (std::strstr(s, "SPV_KHR_fragment_shader_barycentric") != nullptr) has_ext = true;
            }
            pos += wc;
        }
        CHECK(has_ext && has_cap && has_per_vtx && has_bary,
              "Wave 21 LDTRAM missing SPIR-V markers: ext=%d cap=%d per_vtx=%d bary=%d",
              int(has_ext), int(has_cap), int(has_per_vtx), int(has_bary));
    }

    // Wave 21B: SM86 bindless cbuf table pointer (CbufTablePtr) + per-stage push-constant slots
    {
        auto make_stage_bytes = [](const uint32_t (*insns)[4], size_t n, uint32_t sph18) {
            std::vector<uint8_t> bytes(128u + n * 16u, 0u);
            uint32_t sph[32]{};
            sph[18] = sph18;
            std::memcpy(bytes.data(), sph, sizeof(sph));
            std::memcpy(bytes.data() + 128u, insns, n * 16u);
            return bytes;
        };
        const uint32_t ok_code[12][4] = {
            {0xff017b82u, 0x00000000u, 0x00000800u, 0x000fc600u}, // LDC R1, c[0][RZ] (dynamic index)
            {0x00047ab9u, 0x06000200u, 0x00000a00u, 0x000fc600u}, // ULDC.64 UR4, c[0x18][0x8]
            {0x01027819u, 0x00000003u, 0x000006ffu, 0x000fc800u}, // SHF.L.U32 R2, R1, 0x3, RZ
            {0xff037819u, 0x0000001fu, 0x00011402u, 0x000fcc00u}, // SHF.R.S32.HI R3, RZ, 0x1f, R2
            {0x02027981u, 0x00000004u, 0x0c1eab00u, 0x000ee200u}, // LDG.E.64.STRONG.SM R2, [R2.64+UR4]
            {0x020473c2u, 0x00000000u, 0x000e0000u, 0x004e3000u}, // R2UR UR4, R2
            {0x04007582u, 0x00000400u, 0x08000a06u, 0x0000a200u}, // LDC.64 R0, cx[UR4][R6+0x10] (live out!)
            {0x02087819u, 0x00000004u, 0x000006ffu, 0x000fc800u}, // SHF.L.U32 R8, R2, 0x4, RZ (decode desc VA)
            {0x00067882u, 0x0000002cu, 0x00000000u, 0x000fe400u}, // UMOV UR6, 0x2c
            {0x08027981u, 0x00000006u, 0x0c1e8900u, 0x00012800u}, // LDG.E.CONSTANT R2, [R8.64+UR6] (b76=0, live out!)
            {0xff007322u, 0x00007000u, 0x00000cffu, 0x000fe200u}, // AST.64 a[0x70], R0, RZ (export R0..R3)
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        auto vs_bytes = make_stage_bytes(ok_code, 12u, 0u);
        auto fs_bytes = make_stage_bytes(ok_code, 12u, 0xFu);
        // Drop the AST export (insn 10) for FS so FS only exports R0..R3 via sph[18]=0xf.
        std::memcpy(fs_bytes.data() + 128u + 10u * 16u, &ok_code[11], 16u);
        fs_bytes.resize(128u + 11u * 16u);
        shader::native::GraphicsSources srcs{};
        srcs.vertex = {vs_bytes.data(), vs_bytes.size(), 0x20000000ull, shader::ProgramIsa::Sm86,
                       shader::ProgramStage::Vertex};
        srcs.fragment = {fs_bytes.data(), fs_bytes.size(), 0x20001000ull, shader::ProgramIsa::Sm86,
                         shader::ProgramStage::Fragment};
        shader::ShaderEnvContext env{};
        const auto pair = shader::native::LinkGraphics(srcs, env);
        CHECK(pair.ok, "Wave 21B LinkGraphics failed: %s", pair.error);
        std::string vs_err, fs_err;
        CHECK(ValidateSpirv(pair.vs_spirv, &vs_err), "Wave 21B VS SPIR-V invalid: %s", vs_err.c_str());
        CHECK(ValidateSpirv(pair.fs_spirv, &fs_err), "Wave 21B FS SPIR-V invalid: %s", fs_err.c_str());
        uint32_t tbl_mask = 0u, tbl_cnt = 0u;
        for (const auto& b : pair.bindings) {
            if (shader::IsBindlessCbufTableBinding(b)) {
                CHECK(b.cbuf_index == 17u && b.cbuf_offset == 8u,
                      "Wave 21B unexpected table binding c[%u][%u]", b.cbuf_index, b.cbuf_offset);
                tbl_mask |= b.stage_mask;
                ++tbl_cnt;
            }
        }
        CHECK(tbl_cnt == 2u && tbl_mask == 3u,
              "Wave 21B expected 2 per-stage bindless table bindings (mask=3), got cnt=%u mask=%u",
              tbl_cnt, tbl_mask);
        // Verify VS reads push constant word 8 (offset 32) and FS reads push constant word 10 (offset 40).
        auto has_push_word = [](const std::vector<uint32_t>& spv, uint32_t word_idx) {
            std::unordered_map<uint32_t, uint32_t> consts;
            size_t pos = 5u;
            while (pos < spv.size()) {
                const uint32_t hdr = spv[pos];
                const uint32_t wc = hdr >> 16;
                const uint32_t op = hdr & 0xFFFFu;
                if (wc == 0u || pos + wc > spv.size()) break;
                if (op == 43u && wc == 4u) consts[spv[pos + 2u]] = spv[pos + 3u]; // OpConstant
                if (op == 65u && wc == 5u) { // OpAccessChain
                    auto it = consts.find(spv[pos + 4u]);
                    if (it != consts.end() && it->second == word_idx) return true;
                }
                pos += wc;
            }
            return false;
        };
        auto has_const_u32 = [](const std::vector<uint32_t>& spv, uint32_t val) {
            size_t pos = 5u;
            while (pos < spv.size()) {
                const uint32_t hdr = spv[pos];
                const uint32_t wc = hdr >> 16;
                const uint32_t op = hdr & 0xFFFFu;
                if (wc == 0u || pos + wc > spv.size()) break;
                if (op == 43u && wc == 4u && spv[pos + 3u] == val) return true; // OpConstant
                pos += wc;
            }
            return false;
        };
        CHECK(has_push_word(pair.vs_spirv, 8u) && has_push_word(pair.fs_spirv, 10u),
              "Wave 21B push-constant slot mismatch (expected VS=8, FS=10)");
        CHECK(has_const_u32(pair.vs_spirv, 0x2cu) && has_const_u32(pair.fs_spirv, 0x2cu),
              "Wave 21C constant UR offset 0x2c was dropped by descriptor_pair");

        // Negative test: feeding an unshifted CbufTablePtr directly into a regular LDG must reject.
        const uint32_t bad_code[7][4] = {
            {0xff017b82u, 0x00000000u, 0x00000800u, 0x000fc600u}, // LDC R1, c[0][0] (dynamic index)
            {0x00047ab9u, 0x06000200u, 0x00000a00u, 0x000fc600u}, // ULDC.64 UR4, c[0x18][0x8]
            {0x01027819u, 0x00000003u, 0x000006ffu, 0x000fc800u}, // SHF.L.U32 R2, R1, 0x3, RZ
            {0xff037819u, 0x0000001fu, 0x00011402u, 0x000fcc00u}, // SHF.R.S32.HI R3, RZ, 0x1f, R2
            {0x02027981u, 0x00000004u, 0x0c1eab00u, 0x000ee200u}, // LDG.E.64.STRONG.SM R2, [R2.64+UR4]
            {0x02007381u, 0x00000000u, 0x001e8900u, 0x000ee200u}, // LDG.E.CONSTANT R0, [R2] (live frag output)
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        auto bad_bytes = make_stage_bytes(bad_code, 7u, 0xFu);
        shader::CompileInput bad_in{};
        bad_in.program = {bad_bytes.data(), bad_bytes.size(), 0x20002000ull, shader::ProgramIsa::Sm86,
                          shader::ProgramStage::Fragment};
        shader::native::StageLink bad_link{};
        const auto bad_out = shader::native::CompileStage(bad_in, bad_link);
        std::string bda21_err;
        bool has_bda21 = false;
        for (const auto& b : bad_out.bindings) {
            if (shader::IsBdaSpanTableBinding(b)) has_bda21 = true;
            else CHECK(b.indirect_offset == UINT32_MAX || shader::IsBdaBufferTableBinding(b),
                       "Wave 21B must not silently emit fixed indirect_offset=0x%x", b.indirect_offset);
        }
        CHECK(bad_out.ok && has_bda21,
              "Wave 21B dynamic fragment pointer load must lower via BDA span table (ok=%d bda=%d err=%s)",
              bad_out.ok ? 1 : 0, has_bda21 ? 1 : 0, bad_out.error);
        CHECK(ValidateSpirv(bad_out.spirv, &bda21_err), "Wave 21B BDA SPIR-V invalid: %s", bda21_err.c_str());
    }

    // Wave 22A/22B/22C: FixedVa indirect, IMAD.WIDE constant FixedVa, and Add3 parent-relative offset
    {
        auto compile_cs_words = [&](const uint32_t (*insns)[4], size_t n, const char* label) {
            shader::CompileInput in{};
            in.program.bytes = reinterpret_cast<const uint8_t*>(insns);
            in.program.size = n * 16u;
            in.program.gpu_va = 0x30000000ull;
            in.program.isa = shader::ProgramIsa::Sm86;
            in.program.stage = shader::ProgramStage::Compute;
            const auto out = shader::CompileComputeWith(in, shader::CompilerBackend::Native);
            CHECK(out.ok, "%s failed: %s", label, out.error);
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "%s SPIR-V invalid: %s", label, err.c_str());
            return out;
        };

        // 22A: UMOV UR6:UR7 = 0x1cb1e7000 -> LDG.E.64 R2, [UR6+0x28] -> IMAD.WIDE R4, R0, 4, R2 -> LD.E R6, [R4]
        const uint32_t cs_22a[9][4] = {
            {0x00007919u, 0x00000000u, 0x00002100u, 0x000e2800u}, // S2R R0, SR_TID.X
            {0x00047ab9u, 0x00000000u, 0x00000a00u, 0x000fe400u}, // ULDC.64 UR4, c[0x0][0x0]
            {0x00067882u, 0xcb1e7000u, 0x00000000u, 0x000fe400u}, // UMOV UR6, 0xcb1e7000
            {0x00077882u, 0x00000001u, 0x00000000u, 0x000fe400u}, // UMOV UR7, 0x1
            {0xff027981u, 0x00002806u, 0x0c1eab00u, 0x000ea200u}, // LDG.E.64.STRONG.SM R2, [UR6+0x28]
            {0x00047825u, 0x00000004u, 0x078e0002u, 0x044fe200u}, // IMAD.WIDE R4, R0, 0x4, R2
            {0x04067980u, 0x00000000u, 0x0010a900u, 0x000ea200u}, // LD.E.STRONG.SM R6, [R4]
            {0xff007986u, 0x00000006u, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R6
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        const auto out_22a = compile_cs_words(cs_22a, 9u, "Wave 22A FixedVa indirect");
        bool saw_ind = false;
        for (const auto& b : out_22a.bindings) {
            if (shader::IsFixedGpuVaBinding(b) && shader::IsFixedGpuVaIndirect(b) &&
                shader::FixedGpuVaOf(b) == 0x1cb1e7028ull) {
                saw_ind = true;
            }
        }
        CHECK(saw_ind, "Wave 22A missing FixedGpuVaIndirect binding for 0x1cb1e7028");

        // 22B: UMOV UR4:UR5 = 0x1cb758000 -> IMAD.U32 R2:R3 = UR4:UR5 -> IMAD.WIDE R2, R0, 4, R2 -> LDG.E R2, [R2]
        const uint32_t cs_22b[10][4] = {
            {0x00007919u, 0x00000000u, 0x00002100u, 0x000e2800u}, // S2R R0, SR_TID.X
            {0x00087ab9u, 0x00000000u, 0x00000a00u, 0x000fe400u}, // ULDC.64 UR8, c[0x0][0x0]
            {0x00047882u, 0xcb758000u, 0x00000000u, 0x000fe200u}, // UMOV UR4, 0xcb758000
            {0x00057882u, 0x00000001u, 0x00000000u, 0x000fe200u}, // UMOV UR5, 0x1
            {0xff027e24u, 0x00000004u, 0x0f8e00ffu, 0x000fe200u}, // IMAD.U32 R2, RZ, RZ, UR4
            {0xff037e24u, 0x00000005u, 0x0f8e00ffu, 0x000fe200u}, // IMAD.U32 R3, RZ, RZ, UR5
            {0x00027825u, 0x00000004u, 0x078e0202u, 0x000fcc00u}, // IMAD.WIDE R2, R0, 0x4, R2
            {0x02027381u, 0x00000000u, 0x001ea900u, 0x00016200u}, // LDG.E.STRONG.SM R2, [R2]
            {0xff007986u, 0x00000002u, 0x0c100908u, 0x000fe200u}, // STG.E [UR8], R2
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        const auto out_22b = compile_cs_words(cs_22b, 10u, "Wave 22B IMAD.WIDE constant FixedVa");
        bool saw_dir = false;
        for (const auto& b : out_22b.bindings) {
            if (shader::IsFixedGpuVaBinding(b) && !shader::IsFixedGpuVaIndirect(b) &&
                shader::FixedGpuVaOf(b) == 0x1cb758000ull) {
                saw_dir = true;
            }
        }
        CHECK(saw_dir, "Wave 22B missing direct FixedGpuVa binding for 0x1cb758000");

        // 22C: Add3 parent-relative offset (UR8 loaded from UR6+0x40, added back to UR6) keeps UR6 base tag
        const uint32_t cs_22c[10][4] = {
            {0x00067ab9u, 0x00c00c00u, 0x00000a00u, 0x000fe400u}, // ULDC.64 UR6, c[0x3][0x30]
            {0x000e7ab9u, 0x00006200u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR14, c[0x0][0x188]
            {0xff0c7981u, 0x00004006u, 0x0c1eab00u, 0x000ee800u}, // LDG.E.64.STRONG.SM R12, [UR6+0x40]
            {0x0c0873c2u, 0x00000000u, 0x000e0000u, 0x000ea200u}, // R2UR UR8, R12
            {0x0d0973c2u, 0x00000000u, 0x000e0000u, 0x000e2200u}, // R2UR UR9, R13
            {0x080e7290u, 0x00000006u, 0x0ff5e03fu, 0x004fe400u}, // UIADD3 UR14, UR8, UR6, URZ
            {0x090f7290u, 0x00000007u, 0x0ff5e43fu, 0x001fca00u}, // UIADD3.X UR15, UR9, UR7, URZ
            {0xff067981u, 0x0000000eu, 0x0c1ea900u, 0x000ea200u}, // LDG.E.STRONG.SM R6, [UR14]
            {0xff007986u, 0x00000006u, 0x0c100906u, 0x000fe200u}, // STG.E [UR6], R6
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        const auto out_22c = compile_cs_words(cs_22c, 10u, "Wave 22C Add3 parent-relative offset");
        for (const auto& b : out_22c.bindings) {
            CHECK(!(shader::IsIndirectSsboBinding(b) && b.cbuf_index == 3u && b.cbuf_offset == 0x30u),
                  "Wave 22C unexpectedly emitted indirect SSBO binding for parent-relative add");
        }

        // Wave 23A: dynamic + negative-offset LDG.E.64 -> handle-program SSBO indirection
        const uint32_t cs_23a[13][4] = {
            {0xff0c7424u, 0x00000001u, 0x078e00ffu, 0x000fe400u}, // IMAD.MOV.U32 R12, RZ, RZ, 0x1
            {0xff017624u, 0x00003800u, 0x078e00ffu, 0x000fe200u}, // IMAD.MOV.U32 R1, RZ, RZ, c[0][0xe0]
            {0x0c037a24u, 0x00003900u, 0x078e02ffu, 0x040fe400u}, // IMAD R3, R12, c[0][0xe4], RZ
            {0x0c007625u, 0x00400000u, 0x078e0001u, 0x000fc800u}, // IMAD.WIDE.U32 R0, R12, R1, c[1][0x0]
            {0x01017824u, 0x00000001u, 0x078e0203u, 0x000fe200u}, // IMAD.IADD R1, R1, 0x1, R3
            {0x00027381u, 0xffffe000u, 0x001eab00u, 0x001ea200u}, // LDG.E.64.STRONG.SM R2, [R0+-0x20]
            {0x00047381u, 0xfffff000u, 0x001eab00u, 0x000e2400u}, // LDG.E.64.STRONG.SM R4, [R0+-0x10]
            {0x09067211u, 0x00000002u, 0x078020ffu, 0x004fca00u}, // LEA R6, P0, R9, R2, 0x4
            {0xff077224u, 0x000000ffu, 0x000e0603u, 0x000fca00u}, // IMAD.X R7, RZ, RZ, R3, P0
            {0x06007386u, 0x0000000cu, 0x0010ad00u, 0x0201e800u}, // STG.E.128.STRONG.SM [R6], R12
            {0x04007386u, 0x0000000cu, 0x0010ad00u, 0x0201e800u}, // STG.E.128.STRONG.SM [R4], R12
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        const auto out_23a = compile_cs_words(cs_23a, 12u, "Wave 23A handle-program SSBO");
        std::vector<uint64_t> resolved_vas;
        for (const auto& b : out_23a.bindings) {
            if (!shader::IsHandleProgramSsboBinding(b)) continue;
            CHECK(b.handle_program < out_23a.handle_programs.size(), "Wave 23A invalid handle_program idx");
            const uint64_t va = shader::descriptor::EvaluatePlanAddress64(
                out_23a.handle_programs[b.handle_program],
                [](uint32_t bank, uint32_t off) -> uint32_t {
                    if (bank == 1u && off == 0u) return 0x20001000u;
                    if (bank == 1u && off == 4u) return 0x00000001u;
                    if (bank == 0u && off == 0xe0u) return 0x00000100u;
                    if (bank == 0u && off == 0xe4u) return 0x00000000u;
                    return 0u;
                },
                [](uint64_t) -> uint32_t { return 0u; });
            resolved_vas.push_back(va);
        }
        CHECK(resolved_vas.size() == 2u, "Wave 23A expected 2 distinct handle-program SSBO bindings, got %zu",
              resolved_vas.size());
        std::sort(resolved_vas.begin(), resolved_vas.end());
        CHECK(resolved_vas[0] == 0x1200010e0ull && resolved_vas[1] == 0x1200010f0ull,
              "Wave 23A resolved VAs mismatch: 0x%llx 0x%llx",
              static_cast<unsigned long long>(resolved_vas[0]),
              static_cast<unsigned long long>(resolved_vas[1]));

        // Wave 23B-1: predicated R2UR double-transfer feeding 1D TLD.SCR.LZ
        const uint32_t cs_23b1[14][4] = {
            {0x00027a02u, 0x00003800u, 0x00000f00u, 0x000fe400u}, // MOV R2, c[0][0xe0]
            {0x00037a02u, 0x00003900u, 0x00000f00u, 0x000fca00u}, // MOV R3, c[0][0xe4]
            {0x02007810u, 0x00000080u, 0x0780e0ffu, 0x000fe200u}, // IADD3 R0, P0, R2, 0x80, RZ
            {0xff017224u, 0x000000ffu, 0x000e0603u, 0x000fca00u}, // IMAD.X R1, RZ, RZ, R3, P0
            {0x02067381u, 0x00007000u, 0x001ea900u, 0x000ea200u}, // LDG.E.STRONG.SM R6, [R2+0x70]
            {0x06007804u, 0x00000003u, 0x00000000u, 0x000fda00u}, // R2P PR, R6, 0x3
            {0x00220381u, 0xffffd000u, 0x001ea900u, 0x000ea800u}, // @P0 LDG.E.STRONG.SM R34, [R0+-0x30]
            {0x220403c2u, 0x00000000u, 0x000e0000u, 0x004e2200u}, // @P0 R2UR UR4, R34
            {0x001c7c02u, 0x00000004u, 0x08000f00u, 0x000fe200u}, // MOV R28, UR4
            {0x1c0403c2u, 0x00000000u, 0x000e0000u, 0x000e7000u}, // @P0 R2UR UR4, R28
            {0xff3b7424u, 0x00000000u, 0x078e00ffu, 0x000fe200u}, // IMAD.MOV.U32 R59, RZ, RZ, 0
            {0x3b230f66u, 0x100004ffu, 0x0c9e01ffu, 0x002fc200u}, // @P0 TLD.SCR.LZ.NODEP RZ, R35, R59, UR4, 0x0, 1D, 0x1
            {0x02007386u, 0x00000023u, 0x0010a900u, 0x000fe200u}, // STG.E.STRONG.SM [R2], R35
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        const auto out_23b1 = compile_cs_words(cs_23b1, 14u, "Wave 23B-1 predicated R2UR 1D TLD");
        bool saw_tld_hp = false;
        for (const auto& b : out_23b1.bindings) {
            if (b.type == 2u && b.handle_program < out_23b1.handle_programs.size()) {
                saw_tld_hp = true;
                const uint32_t h = shader::descriptor::EvaluatePlan(
                    out_23b1.handle_programs[b.handle_program],
                    [](uint32_t bank, uint32_t off) -> uint32_t {
                        if (bank == 0u && off == 0xe0u) return 0x40001000u;
                        if (bank == 0u && off == 0xe4u) return 0x00000001u;
                        return 0u;
                    },
                    [](uint64_t va) -> uint32_t {
                        return (va == 0x140001050ull) ? 0x12345u : 0u;
                    });
                CHECK(h == 0x12345u, "Wave 23B-1 expected handle 0x12345, got 0x%x", h);
            }
        }
        CHECK(saw_tld_hp, "Wave 23B-1 missing sampled image handle_program");

        // Wave 23B-2: signed ISETP.GE predicate in HandleProgram (0, +1, -1)
        const uint32_t cs_23b2[10][4] = {
            {0x00047ab9u, 0x00c00000u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR4, c[3][0x0]
            {0x00067ab9u, 0x00c00100u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR6, c[3][0x4]
            {0x000d7a02u, 0x00c00800u, 0x00000f00u, 0x000fe200u}, // MOV R13, c[3][0x20]
            {0x0d00720cu, 0x000000ffu, 0x03f06270u, 0x000fc400u}, // ISETP.GE.AND P0, PT, R13, RZ, PT
            {0x000c7c02u, 0x00000004u, 0x08000f00u, 0x000fe200u}, // MOV R12, UR4
            {0x0c0603c2u, 0x00000000u, 0x000e0000u, 0x004e2200u}, // @P0 R2UR UR6, R12
            {0xff3b7424u, 0x00000000u, 0x078e00ffu, 0x000fe200u}, // IMAD.MOV.U32 R59, RZ, RZ, 0
            {0x3b237f66u, 0x100006ffu, 0x0c9e01ffu, 0x002fc200u}, // TLD.SCR.LZ.NODEP RZ, R35, R59, UR6, 0x0, 1D, 0x1
            {0xff007986u, 0x00000023u, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R35
            {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
        };
        const auto out_23b2 = compile_cs_words(cs_23b2, 10u, "Wave 23B-2 signed predicate HandleProgram");
        bool saw_signed_hp = false;
        for (const auto& b : out_23b2.bindings) {
            if (b.type == 2u && b.handle_program < out_23b2.handle_programs.size()) {
                saw_signed_hp = true;
                auto eval_for = [&](uint32_t s) {
                    return shader::descriptor::EvaluatePlan(
                        out_23b2.handle_programs[b.handle_program],
                        [&](uint32_t bank, uint32_t off) -> uint32_t {
                            if (bank == 3u && off == 0x0u) return 0x111u;
                            if (bank == 3u && off == 0x4u) return 0x222u;
                            if (bank == 3u && off == 0x20u) return s;
                            return 0u;
                        },
                        [](uint64_t) -> uint32_t { return 0u; });
                };
                CHECK(eval_for(0u) == 0x111u && eval_for(1u) == 0x111u && eval_for(0xFFFFFFFFu) == 0x222u,
                      "Wave 23B-2 signed ISETP.GE mismatch: 0->0x%x 1->0x%x -1->0x%x",
                      eval_for(0u), eval_for(1u), eval_for(0xFFFFFFFFu));
            }
        }
        CHECK(saw_signed_hp, "Wave 23B-2 missing sampled image handle_program");

        // Wave 24A: thread-varying LDG.E.64 offset must fail closed (no silent indirect_offset=0 fallback)
        {
            const uint32_t cs_24a[9][4] = {
                {0x00007919u, 0x00000000u, 0x00002100u, 0x000e2800u}, // S2R R0, SR_TID.X
                {0x00047ab9u, 0x00000000u, 0x00000a00u, 0x000fe400u}, // ULDC.64 UR4, c[0x0][0x0]
                {0x00027c02u, 0x00000004u, 0x08000f00u, 0x000fe200u}, // MOV R2, UR4
                {0x00037c02u, 0x00000005u, 0x08000f00u, 0x000fe200u}, // MOV R3, UR5
                {0x00047825u, 0x00000008u, 0x078e0002u, 0x044fe200u}, // IMAD.WIDE R4, R0, 0x8, R2
                {0x04067981u, 0x00000000u, 0x001eab00u, 0x000ea200u}, // LDG.E.64.STRONG.SM R6, [R4]
                {0x06087981u, 0x00000400u, 0x001ea900u, 0x000ea200u}, // LDG.E.STRONG.SM R8, [R6+0x4]
                {0xff007986u, 0x00000008u, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R8
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            shader::CompileInput in{};
            in.program = {reinterpret_cast<const uint8_t*>(cs_24a), sizeof(cs_24a), 0x30000000ull,
                          shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};
            const auto out = shader::CompileComputeWith(in, shader::CompilerBackend::Native);
            std::string bda24_err;
            bool has_bda24 = false;
            for (const auto& b : out.bindings) {
                if (shader::IsBdaSpanTableBinding(b)) has_bda24 = true;
                else CHECK(b.indirect_offset == UINT32_MAX || shader::IsBdaBufferTableBinding(b),
                           "Wave 24A must not silently emit indirect_offset=0x%x", b.indirect_offset);
            }
            CHECK(out.ok && has_bda24,
                  "Wave 24A thread-varying LDG.E.64 must lower via BDA span table (ok=%d bda=%d err='%s')",
                  out.ok ? 1 : 0, has_bda24 ? 1 : 0, out.error);
            CHECK(ValidateSpirv(out.spirv, &bda24_err), "Wave 24A BDA SPIR-V invalid: %s", bda24_err.c_str());
        }

        // Wave 24B: bounds-clamped stride-16 descriptor table with guarded OpSelect shift-by-4 + Choice + UIADD3/X
        {
            const uint32_t cs_24b[19][4] = {
                {0x00047ab9u, 0x06800000u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR4, c[0x1a][0x0] (out)
                {0x00057ab9u, 0x06800c00u, 0x00000800u, 0x000fe200u}, // ULDC UR5, c[0x1a][0xc] (idx)
                {0x00067ab9u, 0x06800800u, 0x00000800u, 0x000fe200u}, // ULDC UR6, c[0x1a][0x8] (limit)
                {0x0500728cu, 0x00000006u, 0x0bf06070u, 0x001fcc00u}, // UISETP.LT.U32 UP0, UPT, UR5, UR6, UPT
                {0x0000781cu, 0x00000000u, 0x03f0f008u, 0x000fca00u}, // PLOP3 P0, PT, UP0
                {0x05058899u, 0x00000004u, 0x0800063fu, 0x000fc800u}, // @UP0 USHF.L UR5, UR5, 4
                {0x00067ab9u, 0x06800400u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR6, c[0x1a][0x4] (table)
                {0xff027e24u, 0x00000005u, 0x0f8e00ffu, 0x000fe200u}, // IMAD.MOV R2, RZ, RZ, UR5
                {0x02028981u, 0x00000006u, 0x081e8b00u, 0x000ea800u}, // @UP0 LDG.E.64 R2, [R2+UR6]
                {0xff000981u, 0x00000006u, 0x0c1e8b00u, 0x000ea200u}, // @!UP0 LDG.E.64 R0, [UR6]
                {0x020483c2u, 0x00000000u, 0x000e0000u, 0x004eb000u}, // @UP0 R2UR UR4, R2 (clobber handled below)
                {0x030583c2u, 0x00000000u, 0x000e0000u, 0x000f3000u}, // @UP0 R2UR UR5, R3
                {0x000c03c2u, 0x00000000u, 0x000e0000u, 0x0000b000u}, // @!UP0 R2UR UR12, R0
                {0x010d03c2u, 0x00000000u, 0x000e0000u, 0x00012200u}, // @!UP0 R2UR UR13, R1
                {0x000c8c82u, 0x00000004u, 0x08000000u, 0x004fc400u}, // @UP0 UMOV UR12, UR4
                {0x000d8c82u, 0x00000005u, 0x08000000u, 0x010fe400u}, // @UP0 UMOV UR13, UR5
                {0xff077981u, 0x0000000cu, 0x0c1ea900u, 0x000ea200u}, // LDG.E R7, [UR12]
                {0xff007986u, 0x00000007u, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R7 (note: UR4 overwritten; checked by compile)
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            // Use UR10:UR11 for output buffer so @UP0 R2UR UR4:UR5 does not clobber output.
            uint32_t cs_24b_ok[20][4]{};
            cs_24b_ok[0][0] = 0x000a7ab9u; cs_24b_ok[0][1] = 0x06800000u; cs_24b_ok[0][2] = 0x00000a00u; cs_24b_ok[0][3] = 0x000fe200u; // ULDC.64 UR10, c[0x1a][0x0]
            for (size_t i = 1; i < 17; ++i) std::memcpy(cs_24b_ok[i], cs_24b[i], 16u);
            cs_24b_ok[17][0] = 0x04087290u; cs_24b_ok[17][1] = 0x0000000cu; cs_24b_ok[17][2] = 0x0ff1e03fu; cs_24b_ok[17][3] = 0x000fc400u; // UIADD3 UR8, UR4, UR12
            cs_24b_ok[18][0] = 0x3f097290u; cs_24b_ok[18][1] = 0x0000000du; cs_24b_ok[18][2] = 0x087fe43fu; cs_24b_ok[18][3] = 0x000fe400u; // UIADD3.X UR9, URZ, UR13
            cs_24b_ok[19][0] = 0xff077981u; cs_24b_ok[19][1] = 0x00000008u; cs_24b_ok[19][2] = 0x0c1ea900u; cs_24b_ok[19][3] = 0x000ea200u; // LDG.E R7, [UR8]
            uint32_t cs_24b_fin[22][4]{};
            for (size_t i = 0; i < 20; ++i) std::memcpy(cs_24b_fin[i], cs_24b_ok[i], 16u);
            cs_24b_fin[20][0] = 0xff007986u; cs_24b_fin[20][1] = 0x00000007u; cs_24b_fin[20][2] = 0x0c10090au; cs_24b_fin[20][3] = 0x000fe200u; // STG.E [UR10], R7
            cs_24b_fin[21][0] = 0x0000794du; cs_24b_fin[21][1] = 0x00000000u; cs_24b_fin[21][2] = 0x03800000u; cs_24b_fin[21][3] = 0x000fea00u; // EXIT
            const auto out_24b = compile_cs_words(cs_24b_fin, 22u, "Wave 24B BDA buffer table");
            bool saw_bda_tbl = false;
            for (const auto& b : out_24b.bindings) {
                if (shader::IsBdaBufferTableBinding(b)) saw_bda_tbl = true;
            }
            CHECK(saw_bda_tbl, "Wave 24B missing BDA buffer table binding");
            bool has_cap_psb = false, has_addr_psb = false, has_u2p = false;
            for (size_t w = 5; w < out_24b.spirv.size();) {
                const uint32_t op = out_24b.spirv[w] & 0xFFFFu;
                const uint32_t wc = out_24b.spirv[w] >> 16;
                if (!wc || w + wc > out_24b.spirv.size()) break;
                if (op == 17u && wc >= 2u && out_24b.spirv[w + 1] == 5347u) has_cap_psb = true;
                if (op == 14u && wc >= 3u && out_24b.spirv[w + 1] == 5348u) has_addr_psb = true;
                if (op == 120u) has_u2p = true;
                w += wc;
            }
            CHECK(has_cap_psb && has_addr_psb && has_u2p,
                  "Wave 24B missing PSB SPIR-V ops (cap=%d addr=%d u2p=%d)",
                  has_cap_psb ? 1 : 0, has_addr_psb ? 1 : 0, has_u2p ? 1 : 0);

            // Wave 24B negative: stride-16 CbufTablePtr loaded via LDG.E.64 and used as STG.E target:
            // in Compute it must NOT emit a read-only BDA buffer table binding (routes cleanly to BDA span table);
            // in Fragment (no BDA span table) it must fail closed.
            const uint32_t cs_24b_neg[7][4] = {
                {0x00057ab9u, 0x06800c00u, 0x00000800u, 0x000fe200u}, // ULDC UR5, c[0x1a][0xc]
                {0x05057899u, 0x00000004u, 0x0800063fu, 0x000fc800u}, // USHF.L UR5, UR5, 4
                {0x00067ab9u, 0x06800400u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR6, c[0x1a][0x4]
                {0xff027e24u, 0x00000005u, 0x0f8e00ffu, 0x000fe200u}, // IMAD.MOV R2, RZ, RZ, UR5
                {0x02027981u, 0x00000006u, 0x081e8b00u, 0x000ea800u}, // LDG.E.64 R2, [R2+UR6]
                {0x02007986u, 0x00000005u, 0x00100900u, 0x000fe200u}, // STG.E [R2], R5
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            shader::CompileInput neg_in{};
            neg_in.program = {reinterpret_cast<const uint8_t*>(cs_24b_neg), sizeof(cs_24b_neg), 0x30000000ull,
                              shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};
            const auto neg_out = shader::CompileComputeWith(neg_in, shader::CompilerBackend::Native);
            bool neg_has_bda_tbl = false, neg_has_bda_span = false;
            for (const auto& b : neg_out.bindings) {
                if (shader::IsBdaBufferTableBinding(b)) neg_has_bda_tbl = true;
                if (shader::IsBdaSpanTableBinding(b)) neg_has_bda_span = true;
            }
            CHECK(!neg_has_bda_tbl, "Wave 24B negative STG to CbufTablePtr must not emit BDA buffer table");
            CHECK(neg_out.ok && neg_has_bda_span,
                  "Wave 24B negative STG in Compute should route to BDA span table (ok=%d span=%d err='%s')",
                  neg_out.ok ? 1 : 0, neg_has_bda_span ? 1 : 0, neg_out.error);
            if (neg_out.ok) {
                std::string err;
                CHECK(ValidateSpirv(neg_out.spirv, &err), "Wave 24B neg BDA span SPIR-V invalid: %s", err.c_str());
            }
            {
                std::vector<uint8_t> fs_neg(128u + sizeof(cs_24b_neg), 0u);
                fs_neg[72] = 0x0Fu;
                std::memcpy(fs_neg.data() + 128u, cs_24b_neg, sizeof(cs_24b_neg));
                shader::CompileInput fs_in{};
                fs_in.program = {fs_neg.data(), fs_neg.size(), 0x30001000ull,
                                 shader::ProgramIsa::Sm86, shader::ProgramStage::Fragment};
                shader::native::StageLink fs_link{};
                const auto fs_out = shader::native::CompileStage(fs_in, fs_link);
                bool fs_has_bda_span = false;
                for (const auto& b : fs_out.bindings) {
                    if (shader::IsBdaSpanTableBinding(b)) fs_has_bda_span = true;
                }
                CHECK(fs_out.ok && fs_has_bda_span,
                      "Wave 24B STG to CbufTablePtr in Fragment should route to BDA span table (ok=%d span=%d err='%s')",
                      fs_out.ok ? 1 : 0, fs_has_bda_span ? 1 : 0, fs_out.error);
                if (fs_out.ok) {
                    std::string err;
                    CHECK(ValidateSpirv(fs_out.spirv, &err), "Wave 24B Fragment BDA span SPIR-V invalid: %s", err.c_str());
                }
            }
        }

        // Wave 24B ISBE skew=1 output read-back in Mesh stage
        {
            const uint32_t mesh_code[4][4] = {
                {0xff027424u, 0x3f800000u, 0x078e00ffu, 0x000fe200u}, // IMAD.MOV R2, RZ, RZ, 1.0f
                {0xff007927u, 0x00000002u, 0x0000f800u, 0x0001e800u}, // ISBE.WR attr[RZ+0] skew=1 = R2
                {0xff037923u, 0x00000000u, 0x0000f800u, 0x000fe600u}, // ISBE.RD R3 = attr[RZ+0] skew=1 out=1
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            const uint32_t fs_code[1][4] = {
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            std::vector<uint8_t> arena(0x200000u, 0u);
            const uint64_t moff = 0x100000u, foff = 0x140000u;
            // Minimal 128-byte SPH headers (type=MESH/FS with Position output on mesh)
            arena[moff + 53] = 0xF0u; // AttrPosition X/Y/Z/W
            arena[foff + 72] = 0x0Fu; // FS RT0 RGBA output mask
            std::memcpy(arena.data() + moff + 128u, mesh_code, sizeof(mesh_code));
            std::memcpy(arena.data() + foff + 128u, fs_code, sizeof(fs_code));
            shader::ShaderEnvContext env{};
            env.mesh_regs[0] = (32u << 0) | (32u << 16);
            env.mesh_regs[1] = 2u;
            const auto mb = shader::CompileSwitch2MeshBundleToSpirv(
                arena.data(), 0, 0, moff, moff, foff, foff, &env);
            CHECK(mb.ok, "Wave 24B ISBE skew=1 output read failed: %s", mb.error);
            std::string err;
            CHECK(ValidateSpirv(mb.mesh_cs_spirv, &err), "Wave 24B ISBE mesh SPIR-V invalid: %s", err.c_str());
        }

        // Wave 2: SM86 MESH ISBEWR.O.32 (region=0, is_32=1) primitive count, constant aligned/unaligned, and dynamic map writes
        {
            const uint32_t mesh_isbewr32[7][4] = {
                {0x00007919u, 0x00000000u, 0x00002100u, 0x000e2800u}, // S2R R6? -> R0 = SR_TID.X
                {0xff077424u, 0x00010203u, 0x078e00ffu, 0x000fe200u}, // IMAD.MOV.U32 R7, RZ, RZ, 0x00010203
                {0xff007927u, 0x00000307u, 0x00008800u, 0x000fe800u}, // ISBEWR.O.32 [RZ+0x3], R7 (prim count)
                {0xff007927u, 0x00000707u, 0x00008800u, 0x000fe800u}, // ISBEWR.O.32 [RZ+0x7], R7 (const aligned map)
                {0xff007927u, 0x00000607u, 0x00008800u, 0x000fe800u}, // ISBEWR.O.32 [RZ+0x6], R7 (const unaligned map)
                {0x00007927u, 0x00000707u, 0x00008800u, 0x000fe800u}, // ISBEWR.O.32 [R0+0x7], R7 (dynamic map)
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            const uint32_t fs_code[1][4] = {
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            std::vector<uint8_t> arena(0x200000u, 0u);
            const uint64_t moff = 0x100000u, foff = 0x140000u;
            arena[moff + 53] = 0xF0u; // AttrPosition X/Y/Z/W
            arena[foff + 72] = 0x0Fu; // FS RT0 RGBA
            std::memcpy(arena.data() + moff + 128u, mesh_isbewr32, sizeof(mesh_isbewr32));
            std::memcpy(arena.data() + foff + 128u, fs_code, sizeof(fs_code));
            shader::ShaderEnvContext env{};
            env.mesh_regs[0] = (32u << 0) | (32u << 16);
            env.mesh_regs[1] = 2u;
            const auto mb = shader::CompileSwitch2MeshBundleToSpirv(
                arena.data(), 0, 0, moff, moff, foff, foff, &env);
            CHECK(mb.ok, "SM86 ISBEWR.O.32 mesh map write failed: %s", mb.error);
            std::string err;
            CHECK(ValidateSpirv(mb.mesh_cs_spirv, &err), "SM86 ISBEWR.O.32 mesh SPIR-V invalid: %s", err.c_str());
        }

        // Wave 2: Discontiguous GPU VA shader linearization across page boundary + zero-copy contiguous fast path
        {
            std::vector<uint8_t> arena(0x300000u, 0u);
            // GPU VA 0x118ef80 + 0x80 (SPH) = 0x118f000 crosses a 4 KiB / 64 KiB boundary into page 0x118f000.
            // Place SPH at CPU 0x120f80 (end of page 0x120000), and code (NOP + EXIT) at discontiguous CPU 0x240000!
            const uint64_t gpu_va = 0x118ef80ull;
            const uint64_t cpu_p0 = 0x120f80ull;
            const uint64_t cpu_p1 = 0x240000ull;
            arena[cpu_p0 + 72] = 0x0Fu; // FS RT0 output mask in SPH
            const uint32_t fs_split[2][4] = {
                {0x00007918u, 0x00000000u, 0x00000000u, 0x000fe200u}, // NOP
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            std::memcpy(arena.data() + cpu_p1, fs_split, sizeof(fs_split));
            // Leave page immediately after cpu_p0 (0x121000) zeroed to prove contiguous read would hit [000]!
            struct SplitMap {
                uint64_t p0_gpu, p0_cpu, p1_gpu, p1_cpu;
            } smap{0x118e000ull, 0x120000ull, 0x118f000ull, 0x240000ull};
            shader::ShaderEnvContext env{};
            env.fastmem_base = arena.data();
            env.translate_va = [](uint64_t gva, void* u) -> uint64_t {
                const auto* m = static_cast<const SplitMap*>(u);
                const uint64_t pg = gva & ~0xFFFull;
                const uint64_t off = gva & 0xFFFull;
                if (pg == m->p0_gpu) return m->p0_cpu + off;
                if (pg == m->p1_gpu) return m->p1_cpu + off;
                return 0ull;
            };
            env.translate_user = &smap;
            std::vector<uint8_t> scratch;
            size_t meas = 0u;
            const auto view = shader::native_cache::LinearizeProgramView(
                arena.data(), cpu_p0, gpu_va, shader::ProgramStage::Fragment, &env, scratch, &meas);
            CHECK(view.Valid() && meas == 128u + sizeof(fs_split),
                  "Discontiguous LinearizeProgramView failed (valid=%d meas=%zu)", view.Valid() ? 1 : 0, meas);
            CHECK(view.bytes == scratch.data() && !scratch.empty(),
                  "Discontiguous shader should linearize into scratch");
            const auto vs_cpu = 0x180000ull;
            arena[vs_cpu + 53] = 0xF0u;
            std::memcpy(arena.data() + vs_cpu + 128u, &fs_split[1], 16u);
            smap.p0_gpu = 0x118e000ull; // keep split map intact for FS; VS uses contiguous fallback
            const auto pair = shader::CompileSwitch2GraphicsPairToSpirv(
                arena.data(), vs_cpu, 0x2000000ull, cpu_p0, gpu_va, &env);
            CHECK(pair.ok, "Discontiguous GPU VA FS pair compile failed: %s", pair.error);
            std::string err;
            CHECK(ValidateSpirv(pair.fs_spirv, &err), "Discontiguous GPU VA FS SPIR-V invalid: %s", err.c_str());

            // Contiguous fast path: verify zero-copy (scratch stays empty, bytes points directly into arena).
            const uint64_t c_cpu = 0x160000ull;
            arena[c_cpu + 72] = 0x0Fu;
            std::memcpy(arena.data() + c_cpu + 128u, fs_split, sizeof(fs_split));
            SplitMap cmap{0x1500000ull, c_cpu, 0x1501000ull, c_cpu + 0x1000ull};
            env.translate_user = &cmap;
            std::vector<uint8_t> scratch2;
            size_t meas2 = 0u;
            const auto view2 = shader::native_cache::LinearizeProgramView(
                arena.data(), c_cpu, 0x1500000ull, shader::ProgramStage::Fragment, &env, scratch2, &meas2);
            CHECK(view2.Valid() && view2.bytes == arena.data() + c_cpu && scratch2.empty(),
                  "Contiguous LinearizeProgramView should take zero-copy fast path");
        }

        // Wave 24C: SM86 CALL.ABS.NOINC (0x343) explicitly rejects with "indirect call"
        {
            const uint32_t cs_24c[2][4] = {
                {0x00007343u, 0x00000000u, 0x00000000u, 0x000fea00u}, // CALL.ABS.NOINC
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            shader::CompileInput in{};
            in.program = {reinterpret_cast<const uint8_t*>(cs_24c), sizeof(cs_24c), 0x30000000ull,
                          shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};
            const auto out = shader::CompileComputeWith(in, shader::CompilerBackend::Native);
            CHECK(!out.ok && std::strstr(out.error, "indirect call") != nullptr,
                  "Wave 24C expected 'indirect call', got ok=%d err='%s'",
                  out.ok ? 1 : 0, out.error);
        }

        // Wave 24D: GuardImpossible detects contradiction on conjunctive predicate P0 vs !P0
        {
            const uint32_t cs_24d[12][4] = {
                {0x00007919u, 0x00000000u, 0x00002100u, 0x000e2800u}, // S2R R0, SR_TID.X
                {0xff077424u, 0x00000010u, 0x078e00ffu, 0x000fe200u}, // IMAD.MOV.U32 R7, RZ, RZ, 16
                {0x00007a0cu, 0x00009c00u, 0x03f06270u, 0x000fe200u}, // ISETP.LT.U32 P0, PT, R0, c[0][0x270], PT
                {0x00187625u, 0x00005e00u, 0x078e0207u, 0x040fe200u}, // IMAD.WIDE R24, R0, c[0][0x178], R7
                {0x18288981u, 0x00000006u, 0x0c1e1d00u, 0x00012200u}, // @!P0 LDG.E.128 R40, [R24]
                {0x00007a0cu, 0x00009d00u, 0x03f06270u, 0x000fce00u}, // ISETP.LT.U32 P0, PT, R0, c[0][0x274], PT
                {0x00007a0cu, 0x00009e00u, 0x00706670u, 0x000fe200u}, // ISETP.LT.U32.AND P0, PT, R0, c[0][0x278], P0
                {0x00288625u, 0x00009400u, 0x078e0207u, 0x004fca00u}, // @!P0 IMAD.WIDE R40, R0, c[0][0x250], R7
                {0x282c8981u, 0x00000006u, 0x0c1e1d00u, 0x000ea200u}, // @!P0 LDG.E.128 R44, [R40]
                {0x00047ab9u, 0x00009800u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR4, c[0][0x260]
                {0xff007986u, 0x0000002cu, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R44
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            const auto out_24d = compile_cs_words(cs_24d, 12u, "Wave 24D GuardImpossible conjunctive P0");
            for (const auto& b : out_24d.bindings) {
                CHECK(!shader::IsIndirectSsboBinding(b) && !shader::IsHandleProgramSsboBinding(b),
                      "Wave 24D unexpectedly kept dead indirect/HP SSBO binding (cb=%u off=0x%x ind=0x%x)",
                      b.cbuf_index, b.cbuf_offset, b.indirect_offset);
            }
        }

        // Wave 25A: BDA span-table binding ABI invariants & non-BDA preservation
        {
            static_assert(sizeof(shader::DescriptorBindingSpec) == 56u);
            shader::DescriptorBindingSpec sb{};
            sb.type = 1u;
            sb.cbuf_index = 0u;
            sb.cbuf_offset = 0u;
            sb.indirect_offset = shader::kBdaSpanTableIndirectOffset;
            sb.handle_program = 0xFFFFFFFFu;
            CHECK(shader::IsBdaSpanTableBinding(sb), "Wave 25A IsBdaSpanTableBinding failed");
            CHECK(!shader::IsIndirectSsboBinding(sb) && !shader::IsFixedGpuVaBinding(sb) &&
                      !shader::IsBdaBufferTableBinding(sb),
                  "Wave 25A BDA span-table sentinel collided with existing binding predicate");

            const uint32_t cs_plain[3][4] = {
                {0x00047ab9u, 0x00c00000u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR4, c[3][0x0]
                {0xff007986u, 0x00000005u, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R5
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            const auto out_plain = compile_cs_words(cs_plain, 3u, "Wave 25A plain SSBO stays Logical");
            for (const auto& b : out_plain.bindings) {
                CHECK(!shader::IsBdaSpanTableBinding(b),
                      "Wave 25A plain SSBO shader unexpectedly emitted BDA span table");
            }
            for (size_t w = 5; w < out_plain.spirv.size();) {
                const uint32_t op = out_plain.spirv[w] & 0xFFFFu;
                const uint32_t wc = out_plain.spirv[w] >> 16;
                if (!wc || w + wc > out_plain.spirv.size()) break;
                CHECK(!(op == 14u && wc >= 3u && out_plain.spirv[w + 1] == 5348u),
                      "Wave 25A plain SSBO shader unexpectedly switched to PhysicalStorageBuffer64");
                w += wc;
            }
        }

        // Wave 25B: Compute BDA span-table via LDS.64 pointer round-trip across LDG/STG widths
        {
            const uint32_t cs_25b[17][4] = {
                {0x00047ab9u, 0x00c00000u, 0x00000a00u, 0x000fe200u}, // ULDC.64 UR4, c[3][0x0]
                {0xff027984u, 0x00000000u, 0x00000a00u, 0x000ea200u}, // LDS.64 R2, [RZ+0]
                {0x02067981u, 0x00000000u, 0x001ea100u, 0x000ea200u}, // LDG.E.U8 R6, [R2+0]
                {0x02077981u, 0x00000100u, 0x001ea300u, 0x000ea200u}, // LDG.E.S8 R7, [R2+1]
                {0x02087981u, 0x00000200u, 0x001ea500u, 0x000ea200u}, // LDG.E.U16 R8, [R2+2]
                {0x02097981u, 0x00000400u, 0x001ea700u, 0x000ea200u}, // LDG.E.S16 R9, [R2+4]
                {0x020a7981u, 0x00000800u, 0x001ea900u, 0x000ea200u}, // LDG.E R10, [R2+8]
                {0x020c7981u, 0x00001000u, 0x001eab00u, 0x000ea200u}, // LDG.E.64 R12, [R2+16]
                {0x02107981u, 0x00002000u, 0x001ead00u, 0x000ea200u}, // LDG.E.128 R16, [R2+32]
                {0x02007986u, 0x00004006u, 0x00100100u, 0x000fe200u}, // STG.E.U8 [R2+64], R6
                {0x02007986u, 0x00004408u, 0x00100500u, 0x000fe200u}, // STG.E.U16 [R2+68], R8
                {0x02007986u, 0x0000480au, 0x00100900u, 0x000fe200u}, // STG.E [R2+72], R10
                {0x02007986u, 0x0000500cu, 0x00100b00u, 0x000fe200u}, // STG.E.64 [R2+80], R12
                {0x02007986u, 0x00006010u, 0x00100d00u, 0x000fe200u}, // STG.E.128 [R2+96], R16
                {0xff007986u, 0x0000000au, 0x0c100904u, 0x000fe200u}, // STG.E [UR4], R10
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            const auto out_25b = compile_cs_words(cs_25b, 16u, "Wave 25B BDA span table widths");
            uint32_t span_cnt = 0u;
            for (const auto& b : out_25b.bindings) {
                if (shader::IsBdaSpanTableBinding(b)) {
                    ++span_cnt;
                    CHECK(!b.is_written, "Wave 25B span table binding must be read-only");
                    CHECK(b.cbuf_index == 0u && b.cbuf_offset == 0u, "Wave 25B span table cbuf fields mismatch");
                }
            }
            for (const auto& b : out_25b.bindings) {
                if (shader::IsBdaSpanTableBinding(b)) {
                    CHECK(shader::IsBdaSpanTableWriteBinding(b),
                          "Wave 26A read+write BDA span table must use write sentinel");
                    CHECK(!shader::IsIndirectSsboBinding(b),
                          "Wave 26A write BDA span table collided with IsIndirectSsboBinding");
                }
            }
            CHECK(span_cnt == 1u, "Wave 25B expected exactly 1 BDA span table binding, got %u", span_cnt);
            CHECK((out_25b.cbuf_mask & 1u) == 0u && out_25b.cbuf_used_sizes[0] == 0u,
                  "Wave 25B span table falsely polluted cbuf_mask=0x%x used[0]=%u",
                  out_25b.cbuf_mask, out_25b.cbuf_used_sizes[0]);
            bool has_psb_mm = false, has_psb_cap = false, has_loop = false, has_aligned = false;
            for (size_t w = 5; w < out_25b.spirv.size();) {
                const uint32_t op = out_25b.spirv[w] & 0xFFFFu;
                const uint32_t wc = out_25b.spirv[w] >> 16;
                if (!wc || w + wc > out_25b.spirv.size()) break;
                if (op == 14u && wc >= 3u && out_25b.spirv[w + 1] == 5348u && out_25b.spirv[w + 2] == 1u)
                    has_psb_mm = true;
                if (op == 17u && wc >= 2u && out_25b.spirv[w + 1] == 5347u) has_psb_cap = true;
                if (op == 246u) has_loop = true; // OpLoopMerge
                if (op == 61u && wc >= 5u && (out_25b.spirv[w + 4] & 2u) != 0u) has_aligned = true; // OpLoad Aligned
                if (op == 62u && wc >= 4u && (out_25b.spirv[w + 3] & 2u) != 0u) has_aligned = true; // OpStore Aligned
                w += wc;
            }
            CHECK(has_psb_mm && has_psb_cap && has_loop && has_aligned,
                  "Wave 25B missing SPIR-V markers (mm=%d cap=%d loop=%d aligned=%d)",
                  has_psb_mm ? 1 : 0, has_psb_cap ? 1 : 0, has_loop ? 1 : 0, has_aligned ? 1 : 0);
        }

        // Wave 26A: read-only BDA span table sentinel + StorageRelocations sub-interval BDA table test
        {
            const uint32_t cs_26a_ro[4][4] = {
                {0xff027984u, 0x00000000u, 0x00000a00u, 0x000ea200u}, // LDS.64 R2, [RZ+0]
                {0x020a7981u, 0x00000800u, 0x001ea900u, 0x000ea200u}, // LDG.E R10, [R2+8]
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000fea00u}, // EXIT
            };
            const auto out_ro = compile_cs_words(cs_26a_ro, 3u, "Wave 26A read-only BDA span table");
            uint32_t ro_cnt = 0u;
            for (const auto& b : out_ro.bindings) {
                if (shader::IsBdaSpanTableBinding(b)) {
                    ++ro_cnt;
                    CHECK(!shader::IsBdaSpanTableWriteBinding(b),
                          "Wave 26A read-only BDA span table falsely marked write");
                    CHECK(!b.is_written, "Wave 26A read-only BDA span table is_written must be false");
                    CHECK(b.indirect_offset == shader::kBdaSpanTableIndirectOffset,
                          "Wave 26A read-only BDA span table expected 0xFFFFFFFAu");
                }
            }
            CHECK(ro_cnt == 1u, "Wave 26A expected 1 read-only BDA span table binding, got %u", ro_cnt);

            struct RelocEntry { uint64_t old_hva; uint32_t old_sz; uint64_t new_hva; uint32_t new_sz; };
            const std::vector<RelocEntry> moves = {
                {0x800000000ull, 0x4000u, 0x810000000ull, 0x8000u},
                {0x810000000ull, 0x8000u, 0x820000000ull, 0x10000u},
            };
            const gpu::StorageRelocations remap(moves);
            // Split 32B span-table entry inside [old_hva, old_hva + old_sz)
            uint64_t split_bda = 0x800001000ull;
            uint32_t split_sz = 0x1000u;
            remap(split_bda, split_sz);
            CHECK(split_bda == 0x820001000ull && split_sz == 0xf000u,
                  "Wave 26A split span relocation failed (bda=0x%llx sz=0x%x)",
                  static_cast<unsigned long long>(split_bda), split_sz);
            // 16B buffer-table {ehva, out_sz} entry
            uint64_t tbl_ehva = 0x800000000ull;
            uint32_t tbl_sz = 0x4000u;
            remap(tbl_ehva, tbl_sz);
            CHECK(tbl_ehva == 0x820000000ull && tbl_sz == 0x10000u,
                  "Wave 26A buffer table relocation failed (bda=0x%llx sz=0x%x)",
                  static_cast<unsigned long long>(tbl_ehva), tbl_sz);
        }

        // Wave 26B: Tegra TSC max_anisotropy hardware lookup table (bits 22:20)
        {
            static constexpr float kExpectedAniso[8] = {
                1.0f, 2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f, 16.0f
            };
            for (uint32_t raw = 0u; raw < 8u; ++raw) {
                const uint32_t tsc[8] = {0xFF8FFFFFu | (raw << 20), 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                const float got = gpu::tegra::TscMaxAnisotropy(tsc);
                CHECK(got == kExpectedAniso[raw],
                      "Wave 26B TscMaxAnisotropy(raw=%u) expected %.1f, got %.1f",
                      raw, kExpectedAniso[raw], got);
            }
        }
    }

    std::printf("  PASS (Phase 2 SM86 native compiler + SPIR-V validation OK)\n");
}
