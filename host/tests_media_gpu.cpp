// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "tests_main_internal.h"

void TestPhase2NupVdecAndNativeOrder() {
    std::printf("[TEST] Phase 2 NPDM S2 ACID, Switch 2 Edition NUP layering, and VDEC clock re-anchor...\n");

    auto make_npdm = [](uint64_t tid, bool is_s2) {
        std::vector<uint8_t> npdm(is_s2 ? 0x420u : 0x320u, 0u);
        std::memcpy(npdm.data(), "META", 4);
        npdm[0x0Eu] = 44u;
        const uint32_t aci_off = 0x80u, aci_sz = 0x18u;
        std::memcpy(npdm.data() + 0x70, &aci_off, 4);
        std::memcpy(npdm.data() + 0x74, &aci_sz, 4);
        std::memcpy(npdm.data() + 0x80, "ACI0", 4);
        std::memcpy(npdm.data() + 0x90, &tid, 8);
        if (is_s2) {
            const uint32_t acid_off = 0x100u, acid_sz = 0x320u;
            std::memcpy(npdm.data() + 0x78, &acid_off, 4);
            std::memcpy(npdm.data() + 0x7C, &acid_sz, 4);
            std::memcpy(npdm.data() + 0x100 + 0x300, "ACID", 4);
        } else {
            const uint32_t acid_off = 0x100u, acid_sz = 0x220u;
            std::memcpy(npdm.data() + 0x78, &acid_off, 4);
            std::memcpy(npdm.data() + 0x7C, &acid_sz, 4);
            std::memcpy(npdm.data() + 0x100 + 0x200, "ACID", 4);
        }
        return npdm;
    };

    // 1. NPDM Switch 1 vs Switch 2 ACID detection (#3157)
    {
        const auto n1 = make_npdm(0x0100000000020000ull, false);
        const auto n2 = make_npdm(0x0400000000020001ull, true);
        const auto i1 = loader::ParseNpdmBuffer(n1.data(), n1.size());
        const auto i2 = loader::ParseNpdmBuffer(n2.data(), n2.size());
        CHECK(i1.ok && !i1.is_switch2 && i1.program_id == 0x0100000000020000ull,
              "Switch 1 NPDM parse mismatch");
        CHECK(i2.ok && i2.is_switch2 && i2.program_id == 0x0400000000020001ull,
              "Switch 2 NPDM parse mismatch");
        CHECK(i1.core_mask == 0u, "NPDM without capabilities must not name cores");

        // Kernel capabilities: an unrelated entry, then ThreadInfo with a core range.
        auto with_cores = [&](uint32_t low, uint32_t high) {
            auto npdm = make_npdm(0x0100000000020000ull, false);
            const uint32_t aci_sz = 0x48u, caps[4] = {0x40u, 8u, 0x5FFFu, (high << 24) | (low << 16) | 0x73B7u};
            std::memcpy(npdm.data() + 0x74, &aci_sz, 4);
            std::memcpy(npdm.data() + 0x80 + 0x30, caps, 8);
            std::memcpy(npdm.data() + 0x80 + 0x40, caps + 2, 8);
            return loader::ParseNpdmBuffer(npdm.data(), npdm.size()).core_mask;
        };
        CHECK(with_cores(0u, 2u) == 0x7u && with_cores(0u, 5u) == 0x3Fu && with_cores(1u, 63u) == ~1ull,
              "NPDM core range mismatch");
        CHECK(with_cores(3u, 2u) == 0u && with_cores(0u, 64u) == 0u, "NPDM accepted a bad core range");
    }

    // 2. Switch 2 Edition NUP: Base (S1) + Update with exefs_dir -> program/1/exefs & romfs_dir=UINT32_MAX (#3272a)
    //    + Upgrade Pack kPkgAddon (#3157) -> 3-layer merged VirtualRomFs!
    {
        char tmp_path[96];
        std::snprintf(tmp_path, sizeof(tmp_path), "/tmp/mariachii_%ld_s2e.nup", static_cast<long>(getpid()));
        constexpr uint64_t kBaseTid = 0x0100000000020000ull;
        constexpr uint64_t kEdTid = 0x0400000000020001ull;
        constexpr uint64_t kUpgTid = 0x0100000000021001ull;
        const auto npdm_s1 = make_npdm(kBaseTid, false);
        const auto npdm_s2 = make_npdm(kEdTid, true);
        const std::vector<uint8_t> f_main(64, 0x42u);
        const std::string s_base_only = "BASE_ONLY_DATA";
        const std::string s_shared_base = "SHARED_V1";
        const std::string s_shared_ed = "SHARED_V2";
        const std::string s_shared_upg = "SHARED_V3_UPGRADE";
        const std::string s_ed_only = "EDITION_ONLY";
        const std::string s_upg_only = "UPGRADE_ONLY";

        struct FileRec { std::string name; std::vector<uint8_t> data; };
        struct DirRec { std::string name; std::vector<uint32_t> kids; };
        struct PkgRec { uint64_t tid; uint32_t rdir, edir, rfdir, ver; uint8_t kind, flags; };

        std::vector<DirRec> dirs;
        std::vector<FileRec> files;
        auto add_dir = [&](const char* nm) -> uint32_t {
            dirs.push_back({nm, {}});
            return static_cast<uint32_t>(dirs.size() - 1u);
        };
        auto add_file_s = [&](const char* nm, const std::string& s) -> uint32_t {
            files.push_back({nm, std::vector<uint8_t>(s.begin(), s.end())});
            return static_cast<uint32_t>(files.size() - 1u);
        };
        auto add_file_v = [&](const char* nm, const std::vector<uint8_t>& v) -> uint32_t {
            files.push_back({nm, v});
            return static_cast<uint32_t>(files.size() - 1u);
        };

        // Pkg 0 (Base): root(0) -> exefs(1), romfs(2)
        const uint32_t d_p0_root = add_dir("");
        const uint32_t d_p0_exefs = add_dir("exefs");
        const uint32_t d_p0_romfs = add_dir("romfs");
        // Pkg 1 (Update): root(3) -> program(4) -> 1(5) -> exefs(6), romfs(7)
        const uint32_t d_p1_root = add_dir("");
        const uint32_t d_p1_prog = add_dir("program");
        const uint32_t d_p1_one = add_dir("1");
        const uint32_t d_p1_exefs = add_dir("exefs");
        const uint32_t d_p1_romfs = add_dir("romfs");
        // Pkg 2 (Upgrade Pack Addon): root(8) -> romfs(9)
        const uint32_t d_p2_root = add_dir("");
        const uint32_t d_p2_romfs = add_dir("romfs");

        const uint32_t f0 = add_file_v("main", f_main);
        const uint32_t f1 = add_file_v("main.npdm", npdm_s1);
        const uint32_t f2 = add_file_s("base.txt", s_base_only);
        const uint32_t f3 = add_file_s("shared.txt", s_shared_base);
        const uint32_t f4 = add_file_v("main", f_main);
        const uint32_t f5 = add_file_v("main.npdm", npdm_s2);
        const uint32_t f6 = add_file_s("shared.txt", s_shared_ed);
        const uint32_t f7 = add_file_s("ed.txt", s_ed_only);
        const uint32_t f8 = add_file_s("shared.txt", s_shared_upg);
        const uint32_t f9 = add_file_s("pack.Nin_Ounce.bin", s_upg_only);

        const uint32_t dc = static_cast<uint32_t>(dirs.size());
        dirs[d_p0_root].kids = {d_p0_exefs, d_p0_romfs};
        dirs[d_p0_exefs].kids = {dc + f0, dc + f1};
        dirs[d_p0_romfs].kids = {dc + f2, dc + f3};
        dirs[d_p1_root].kids = {d_p1_prog};
        dirs[d_p1_prog].kids = {d_p1_one};
        dirs[d_p1_one].kids = {d_p1_exefs, d_p1_romfs};
        dirs[d_p1_exefs].kids = {dc + f4, dc + f5};
        dirs[d_p1_romfs].kids = {dc + f6, dc + f7};
        dirs[d_p2_root].kids = {d_p2_romfs};
        dirs[d_p2_romfs].kids = {dc + f8, dc + f9};

        const std::vector<PkgRec> pkgs = {
            {kBaseTid, d_p0_root, d_p0_exefs, d_p0_romfs, 0u, loader::NupArchive::kPkgBase, 0u},
            // #3272a: exefs_dir points directly to program/1/exefs while romfs_dir is UINT32_MAX!
            {kEdTid, d_p1_root, d_p1_exefs, UINT32_MAX, 0x10000u, loader::NupArchive::kPkgUpdate, 0u},
            {kUpgTid, d_p2_root, UINT32_MAX, d_p2_romfs, 0x10000u, loader::NupArchive::kPkgAddon, 0u},
        };

        std::string pool;
        auto add_str = [&](const std::string& s) -> std::pair<uint32_t, uint32_t> {
            const uint32_t o = static_cast<uint32_t>(pool.size());
            pool.append(s);
            return {o, static_cast<uint32_t>(s.size())};
        };
        std::vector<std::pair<uint32_t, uint32_t>> dnames, fnames;
        for (const auto& d : dirs) dnames.push_back(add_str(d.name));
        for (const auto& f : files) fnames.push_back(add_str(f.name));
        std::vector<uint32_t> kids_flat;
        std::vector<std::pair<uint32_t, uint32_t>> dir_kid_spans;
        for (const auto& d : dirs) {
            dir_kid_spans.push_back({static_cast<uint32_t>(kids_flat.size()), static_cast<uint32_t>(d.kids.size())});
            kids_flat.insert(kids_flat.end(), d.kids.begin(), d.kids.end());
        }
        auto align16 = [](uint64_t v) { return (v + 15ull) & ~15ull; };
        const uint64_t toc_off = 0x80ull;
        const uint64_t fixed_sz = 0x30ull + pkgs.size() * 0x40ull + dirs.size() * 0x18ull + files.size() * 0x50ull;
        const uint64_t pool_off = fixed_sz + kids_flat.size() * 4ull;
        const uint64_t toc_size = pool_off + pool.size();
        const uint64_t blob_off = align16(toc_off + toc_size);
        std::vector<uint64_t> foffs;
        uint64_t cur = blob_off;
        for (const auto& f : files) {
            foffs.push_back(cur);
            cur = align16(cur + f.data.size());
        }
        const uint64_t total_sz = cur;
        std::vector<uint8_t> img(static_cast<size_t>(total_sz), 0u);
        std::memcpy(img.data(), "NUP\x01", 4);
        const uint16_t hsz = 0x80u, hver = 1u;
        const uint32_t pcnt = static_cast<uint32_t>(pkgs.size());
        std::memcpy(img.data() + 0x04, &hsz, 2);
        std::memcpy(img.data() + 0x06, &hver, 2);
        std::memcpy(img.data() + 0x08, &toc_off, 8);
        std::memcpy(img.data() + 0x10, &toc_size, 8);
        std::memcpy(img.data() + 0x38, &blob_off, 8);
        std::memcpy(img.data() + 0x40, &total_sz, 8);
        std::memcpy(img.data() + 0x48, &pcnt, 4);

        uint8_t* t = img.data() + toc_off;
        const uint32_t tmagic = 0x01434F54u;
        const uint64_t dcnt64 = dirs.size(), fcnt64 = files.size(), psz64 = pool.size();
        std::memcpy(t + 0x00, &tmagic, 4);
        std::memcpy(t + 0x04, &pcnt, 4);
        std::memcpy(t + 0x08, &dcnt64, 8);
        std::memcpy(t + 0x10, &fcnt64, 8);
        std::memcpy(t + 0x18, &pool_off, 8);
        std::memcpy(t + 0x20, &psz64, 8);
        size_t pos = 0x30u;
        for (const auto& p : pkgs) {
            std::memcpy(t + pos + 0x00, &p.tid, 8);
            std::memcpy(t + pos + 0x08, &p.rdir, 4);
            std::memcpy(t + pos + 0x0C, &p.edir, 4);
            std::memcpy(t + pos + 0x10, &p.rfdir, 4);
            std::memcpy(t + pos + 0x14, &p.ver, 4);
            t[pos + 0x18] = p.kind;
            t[pos + 0x19] = p.flags;
            pos += 0x40u;
        }
        for (size_t i = 0; i < dirs.size(); ++i) {
            std::memcpy(t + pos + 0x00, &dnames[i].first, 4);
            std::memcpy(t + pos + 0x04, &dnames[i].second, 4);
            std::memcpy(t + pos + 0x08, &dir_kid_spans[i].first, 4);
            std::memcpy(t + pos + 0x0C, &dir_kid_spans[i].second, 4);
            pos += 0x18u;
        }
        for (size_t i = 0; i < files.size(); ++i) {
            const uint64_t sz = files[i].data.size();
            std::memcpy(t + pos + 0x00, &fnames[i].first, 4);
            std::memcpy(t + pos + 0x04, &fnames[i].second, 4);
            std::memcpy(t + pos + 0x08, &sz, 8);
            std::memcpy(t + pos + 0x10, &foffs[i], 8);
            std::memcpy(t + pos + 0x18, &sz, 8);
            t[pos + 0x40] = 0u;
            pos += 0x50u;
            std::memcpy(img.data() + foffs[i], files[i].data.data(), files[i].data.size());
        }
        std::memcpy(t + pos, kids_flat.data(), kids_flat.size() * 4u);
        std::memcpy(t + pool_off, pool.data(), pool.size());

        FILE* fp = std::fopen(tmp_path, "wb");
        CHECK(fp != nullptr, "fopen S2E synth NUP failed");
        if (fp) {
            std::fwrite(img.data(), 1, img.size(), fp);
            std::fclose(fp);
        }
        loader::NupArchive nup;
        CHECK(nup.Open(tmp_path), "S2E NupArchive::Open failed");
        CHECK(nup.Selected().program_id == kEdTid, "S2E program_id mismatch: 0x%016llx",
              static_cast<unsigned long long>(nup.Selected().program_id));
        CHECK(nup.Selected().romfs_layers.size() == 3u, "S2E expected 3 RomFS layers, got %zu",
              nup.Selected().romfs_layers.size());
        CHECK(nup.FindProgramRomFsLayers(0u) == nup.Selected().romfs_layers,
              "S2E FindProgramRomFsLayers(0) must return merged Switch 2 Edition RomFS layers");
        CHECK(nup.FindProgramRomFsLayers(1u) == nup.Selected().romfs_layers,
              "S2E FindProgramRomFsLayers(1) must return merged Switch 2 Edition RomFS layers");
        CHECK(nup.FindProgramRomFsLayers(2u).empty(),
              "S2E FindProgramRomFsLayers(2) must be empty for absent program index");
        loader::VirtualRomFs vrom;
        CHECK(vrom.MountNup(&nup), "S2E VirtualRomFs::MountNup failed");
        // Expect 4 unique files: base.txt, ed.txt, shared.txt (upgraded), upg.txt!
        CHECK(vrom.FileCount() == 4u, "S2E merged FileCount mismatch: %zu", vrom.FileCount());
        // Read entire virtual image and verify the upgraded shared.txt payload won over base/ed!
        std::vector<uint8_t> all_rom(static_cast<size_t>(vrom.TotalSize()), 0u);
        CHECK(vrom.Read(0u, all_rom.data(), all_rom.size()) == all_rom.size(), "S2E VirtualRomFs full read failed");
        const std::string blob_str(reinterpret_cast<const char*>(all_rom.data()), all_rom.size());
        CHECK(blob_str.find(s_base_only) != std::string::npos, "S2E missing base.txt");
        CHECK(blob_str.find(s_ed_only) != std::string::npos, "S2E missing program/1/romfs/ed.txt");
        CHECK(blob_str.find(s_upg_only) != std::string::npos, "S2E missing addon pack.Nin_Ounce.bin");
        // Layer order: Base -> Upgrade Pack -> Embedded Edition program/1/romfs (highest precedence)
        CHECK(blob_str.find(s_shared_ed) != std::string::npos, "S2E embedded program/1/romfs should override shared.txt");
        CHECK(blob_str.find(s_shared_base) == std::string::npos && blob_str.find(s_shared_upg) == std::string::npos,
              "S2E older shared.txt should be shadowed by embedded edition romfs");
        vrom.Unmount();
        nup.Close();
        ::unlink(tmp_path);
    }

    // 3. #3134 + #3355b: Nx2VideoEngine held-release clock re-anchor (must not drop next frame after pause)
    {
        video::Nx2VideoEngine vdec;
        vdec.Init(
            [](uint32_t id, video::VdecImageTarget* out, void*) -> bool {
                out->image_id = id;
                out->width = 64u;
                out->height = 64u;
                out->pitch = 64u;
                out->size = 64u * 64u;
                return true;
            },
            nullptr, nullptr, nullptr);
        const uint8_t annexb_cfg[] = {0u, 0u, 0u, 1u, 0x67u, 0x42u, 0x00u, 0x1Eu};
        vdec.Configure("video/avc", 64u, 64u, 100u, annexb_cfg, sizeof(annexb_cfg));
        vdec.Start();
        vdec.RegisterOrReleaseBuffer(1u, false, 1u);
        uint64_t sid = 0u;
        const uint8_t pkt[8] = {0u, 0u, 0u, 1u, 0x65u, 0x88u, 0x84u, 0x00u};
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 0ull, false, &sid), "vdec submit 0");
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 33333ull, false, &sid), "vdec submit 1");
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 66666ull, false, &sid), "vdec submit 2");

        video::VdecOutputInfo o0{};
        for (int i = 0; i < 100 && !vdec.GetOutputInfo(&o0, 1u); ++i) usleep(2000);
        CHECK(o0.image == 1u && o0.pts_us == 0ull, "vdec frame 0 mismatch (img=%u pts=%llu)",
              o0.image, static_cast<unsigned long long>(o0.pts_us));
        // Hold buffer 1 for 70 ms (> 1.5 * 33.3 ms) and > 2 presents, then release at present 10 -> re-anchors clock!
        usleep(70000);
        vdec.RegisterOrReleaseBuffer(1u, true, 10u);
        video::VdecOutputInfo o1{};
        for (int i = 0; i < 100 && !vdec.GetOutputInfo(&o1, 11u); ++i) usleep(2000);
        CHECK(o1.image == 1u && o1.pts_us == 33333ull,
              "vdec held-release clock re-anchor failed: got pts=%llu (want 33333, not dropped to 66666)",
              static_cast<unsigned long long>(o1.pts_us));
        // Flush() after a decoded output is already queued must preserve outputs_ so GetOutputInfo()
        // stays in step with completed syncpoints (prevents EOS Flush+GetOutputInfo asserts).
        vdec.RegisterOrReleaseBuffer(1u, true, 12u);
        for (int i = 0; i < 100 && vdec.CompletedSyncpt() < 103u; ++i) usleep(2000);
        vdec.Flush();
        video::VdecOutputInfo o2{};
        CHECK(vdec.GetOutputInfo(&o2, 13u) && o2.image == 1u && o2.pts_us == 66666ull,
              "vdec Flush() must preserve already-completed output ring entry (img=%u pts=%llu)",
              o2.image, static_cast<unsigned long long>(o2.pts_us));
        // Post-EOS ReleaseBuffer must NOT eagerly synthesize EOS outputs (keeps Flush+loop rings valid),
        // while a client actively waiting past the 250 ms post-EOS grace window DOES drain cleanly.
        CHECK(vdec.SubmitInput(nullptr, 0u, 99999ull, true, &sid), "vdec submit EOS");
        const uint32_t eos_fence = vdec.RegisterOrReleaseBuffer(1u, true, 14u);
        for (int i = 0; i < 100 && vdec.CompletedSyncpt() < eos_fence; ++i) usleep(2000);
        video::VdecOutputInfo o_eos{};
        CHECK(vdec.GetOutputInfo(&o_eos, 15u) && o_eos.end, "vdec EOS output received");
        const uint32_t post_eos_fence = vdec.RegisterOrReleaseBuffer(1u, true, 16u);
        CHECK(vdec.CompletedSyncpt() < post_eos_fence,
              "post-EOS ReleaseBuffer must not eagerly advance syncpt before Wait/Flush");
        vdec.NotifySyncptWaiter();
        // Immediately (within 20 ms) it must NOT have drained yet (gives looping clients time to Flush).
        usleep(20000);
        CHECK(vdec.CompletedSyncpt() < post_eos_fence,
              "post-EOS waiter must respect grace window before synthesizing EOS");
        // After the 250 ms grace window without Flush/Submit, WorkerLoop drains the waiting fence.
        for (int i = 0; i < 40 && vdec.CompletedSyncpt() < post_eos_fence; ++i) usleep(10000);
        CHECK(vdec.CompletedSyncpt() >= post_eos_fence,
              "post-EOS waiter must drain cleanly after grace window");
        video::VdecOutputInfo o_drain{};
        CHECK(vdec.GetOutputInfo(&o_drain, 17u) && o_drain.end, "drained synthetic EOS output available");
        vdec.Shutdown();
    }

    // 4. Nx2VideoEngine held-packet queue (burst >= 24, non-retrying client preserves VP9 inter-frames,
    //    retrying client deduplicates cleanly, Flush() clears held packet).
    {
        video::Nx2VideoEngine vdec;
        vdec.Init(
            [](uint32_t id, video::VdecImageTarget* out, void*) -> bool {
                out->image_id = id;
                out->width = 64u;
                out->height = 64u;
                out->pitch = 64u;
                out->size = 64u * 64u;
                return true;
            },
            nullptr, nullptr, nullptr);
        // Submit before Start() so WorkerLoop only decodes up to kMaxDecodedAhead (3) and queues inputs.
        vdec.Configure("video/vp9", 64u, 64u, 200u);
        uint64_t sid = 0u;
        uint8_t pkt[4] = {0x82u, 0x49u, 0x83u, 0x00u};
        // Wait for the worker to fill its decode-ahead queue before measuring
        // input capacity. Otherwise a dequeue between two submissions can
        // legitimately turn the second "busy" into an accepted packet.
        constexpr size_t ahead = video::Nx2VideoEngine::kMaxDecodedAhead;
        constexpr size_t capacity = ahead + video::Nx2VideoEngine::kMaxQueuedInputs;
        const auto prime = [&] {
            const auto target = vdec.DecodedFrames() + ahead;
            for (size_t i = 0; i < ahead; ++i) {
                pkt[3] = static_cast<uint8_t>(i);
                CHECK(vdec.SubmitInput(pkt, sizeof(pkt), i * 1000ull, false, &sid),
                      "predecode %zu was not admitted", i);
            }
            for (unsigned t = 0; t < 500 && vdec.DecodedFrames() < target; ++t) usleep(1000);
            CHECK(vdec.DecodedFrames() == target, "worker did not reach decode-ahead capacity");
        };
        prime();
        size_t accepted = ahead;
        size_t refused_at = 0u;
        for (size_t i = ahead; i < 40u; ++i) {
            pkt[3] = static_cast<uint8_t>(i);
            if (vdec.SubmitInput(pkt, sizeof(pkt), static_cast<uint64_t>(i) * 1000ull, false, &sid)) {
                ++accepted;
            } else {
                refused_at = i;
                break;
            }
        }
        CHECK(accepted == capacity && refused_at == capacity,
              "vdec must report busy exactly at capacity %zu (accepted=%zu)", capacity, accepted);

        // Non-retrying client ignores busy and submits two more distinct packets, then EOS.
        pkt[3] = static_cast<uint8_t>(refused_at + 1u);
        CHECK(!vdec.SubmitInput(pkt, sizeof(pkt), static_cast<uint64_t>(refused_at + 1u) * 1000ull, false, &sid),
              "non-retrying packet +1 still sees busy");
        pkt[3] = static_cast<uint8_t>(refused_at + 2u);
        CHECK(!vdec.SubmitInput(pkt, sizeof(pkt), static_cast<uint64_t>(refused_at + 2u) * 1000ull, false, &sid),
              "non-retrying packet +2 still sees busy");
        const size_t total_frames = refused_at + 3u;
        CHECK(vdec.SubmitInput(nullptr, 0u, static_cast<uint64_t>(total_frames) * 1000ull, true, &sid),
              "EOS must always be accepted and flush held_input_ ahead of EOS");

        vdec.Start();
        std::vector<uint64_t> got_pts;
        bool saw_eos = false;
        for (size_t i = 0; i < total_frames + 4u && !saw_eos; ++i) {
            vdec.RegisterOrReleaseBuffer(1u, i > 0u, static_cast<uint64_t>(i + 1u));
            video::VdecOutputInfo o{};
            for (int t = 0; t < 200 && !vdec.GetOutputInfo(&o, static_cast<uint64_t>(i + 1u)); ++t) {
                usleep(1000);
            }
            CHECK(o.image == 1u, "vdec non-retrying output %zu missing", i);
            got_pts.push_back(o.pts_us);
            if (o.end) saw_eos = true;
        }
        CHECK(saw_eos && got_pts.size() == total_frames,
              "vdec non-retrying client lost frames: got=%zu want=%zu eos=%u",
              got_pts.size(), total_frames, saw_eos ? 1u : 0u);
        for (size_t i = 0; i < total_frames && i < got_pts.size(); ++i) {
            CHECK(got_pts[i] == static_cast<uint64_t>(i) * 1000ull,
                  "vdec non-retrying pts[%zu]=%llu want=%llu", i,
                  static_cast<unsigned long long>(got_pts[i]),
                  static_cast<unsigned long long>(static_cast<uint64_t>(i) * 1000ull));
        }

        // Retrying client: retry the identical refused packet multiple times, then Flush() discards held packet.
        vdec.Configure("video/vp9", 64u, 64u, 300u);
        prime();
        size_t r_idx = 0u;
        for (size_t i = ahead; i < 64u; ++i) {
            pkt[3] = static_cast<uint8_t>(i);
            if (!vdec.SubmitInput(pkt, sizeof(pkt), i * 1000ull, false, &sid)) {
                r_idx = i;
                break;
            }
        }
        CHECK(r_idx == capacity, "retry test reached full queue at %zu", r_idx);
        // Retrying exact same packet twice must deduplicate (held_input_ replaced, not pushed to inputs_).
        pkt[3] = static_cast<uint8_t>(r_idx);
        CHECK(!vdec.SubmitInput(pkt, sizeof(pkt), static_cast<uint64_t>(r_idx) * 1000ull, false, &sid),
              "retry #1 still busy");
        CHECK(!vdec.SubmitInput(pkt, sizeof(pkt), static_cast<uint64_t>(r_idx) * 1000ull, false, &sid),
              "retry #2 still busy");
        // Flush() must clear inputs_ AND held_input_ so pre-flush held packet never leaks out.
        vdec.Flush();
        pkt[3] = 0xAAu;
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 777000ull, false, &sid), "post-flush submit 777000");
        vdec.Start();
        vdec.RegisterOrReleaseBuffer(2u, false, 1u);
        video::VdecOutputInfo post_fl{};
        for (int t = 0; t < 200 && !vdec.GetOutputInfo(&post_fl, 1u); ++t) usleep(1000);
        CHECK(post_fl.image == 2u && post_fl.pts_us == 777000ull,
              "post-flush must emit 777000, not stale held_input_ (got pts=%llu)",
              static_cast<unsigned long long>(post_fl.pts_us));
        vdec.Shutdown();
    }

    // 5. Nx2VideoEngine multi-buffer startup pre-roll & ClientHeldImages > 2 no-drop guard:
    //    Multi-buffer rings (>= 3 registered images) must fill all registered free buffers at full
    //    decode speed without artificial PTS usleep starvation, and never drop frames while the
    //    client holds > 2 buffers.
    {
        video::Nx2VideoEngine vdec;
        vdec.Init(
            [](uint32_t id, video::VdecImageTarget* out, void*) -> bool {
                out->image_id = id;
                out->width = 64u;
                out->height = 64u;
                out->pitch = 64u;
                out->size = 64u * 64u;
                return true;
            },
            nullptr, nullptr, nullptr);
        const uint8_t annexb_cfg[] = {0u, 0u, 0u, 1u, 0x67u, 0x42u, 0x00u, 0x1Eu};
        vdec.Configure("video/avc", 64u, 64u, 400u, annexb_cfg, sizeof(annexb_cfg));
        vdec.Start();
        for (uint32_t id = 1u; id <= 4u; ++id) {
            vdec.RegisterOrReleaseBuffer(id, false, 1u);
        }
        uint64_t sid = 0u;
        const uint8_t pkt[8] = {0u, 0u, 0u, 1u, 0x65u, 0x88u, 0x84u, 0x00u};
        const uint64_t t0_ns = platform::NowNs();
        for (uint64_t i = 0u; i < 4u; ++i) {
            CHECK(vdec.SubmitInput(pkt, sizeof(pkt), i * 33333ull, false, &sid),
                  "vdec pre-roll submit %llu", static_cast<unsigned long long>(i));
        }
        for (int t = 0; t < 200 && vdec.CompletedSyncpt() < 404u; ++t) usleep(1000);
        const uint64_t elapsed_ms = (platform::NowNs() - t0_ns) / 1000000ull;
        CHECK(vdec.CompletedSyncpt() == 404u && vdec.TestOutputCount() == 4u,
              "vdec 4-buf pre-roll incomplete: sp=%u out=%zu",
              vdec.CompletedSyncpt(), vdec.TestOutputCount());
        CHECK(elapsed_ms < 80ull,
              "vdec 4-buf pre-roll stalled by PTS sleep (%llu ms >= 80 ms)",
              static_cast<unsigned long long>(elapsed_ms));

        // Client acquires 3 of 4 buffers (holding > 2), waits 80 ms, then submits 2 more frames and
        // releases one buffer: decoder-side drop-behind must NOT drop frame 4 (pts=133332).
        for (uint32_t i = 0u; i < 4u; ++i) {
            video::VdecOutputInfo oi{};
            CHECK(vdec.GetOutputInfo(&oi, 2u + i), "vdec pre-roll acquire %u", i);
        }
        usleep(80000);
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 4ull * 33333ull, false, &sid), "vdec submit 4");
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 5ull * 33333ull, false, &sid), "vdec submit 5");
        vdec.RegisterOrReleaseBuffer(1u, true, 10u);
        video::VdecOutputInfo o4{};
        for (int t = 0; t < 200 && !vdec.GetOutputInfo(&o4, 11u); ++t) usleep(1000);
        CHECK(o4.image == 1u && o4.pts_us == 4ull * 33333ull,
              "vdec client_held>2 dropped frame 4: got pts=%llu want=%llu",
              static_cast<unsigned long long>(o4.pts_us),
              static_cast<unsigned long long>(4ull * 33333ull));
        vdec.Shutdown();
    }

    std::printf("  PASS (NPDM S2 ACID, 3-layer Switch 2 Edition NUP, VDEC held-release & held-input OK)\n");
}

uint32_t RunA64JitTests(); // a64_jit_tests.cpp

void TestImageRegistryAndGob() {
    std::printf("[TEST] ImageRegistry + Tegra GOB Layout\n");
    using namespace mariachii::gpu;

    {
        constexpr auto fresh = VK_IMAGE_LAYOUT_UNDEFINED;
        ColorFirstUse use{4};
        use.Sample(8, fresh);
        use.Sample(4, fresh);
        CHECK(!use.NeedsInitialLoad(fresh), "ordinary writes and self-feedback have separate load paths");
        use.Sample(3, fresh);
        use.Sample(9, fresh);
        CHECK(use.NeedsInitialLoad(fresh), "an early history read survives later samples");
        CHECK(!use.NeedsInitialLoad(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL), "preserve a later upload");
        use = {};
        use.Sample(0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        CHECK(!use.NeedsInitialLoad(fresh), "preserve defined previous frames");
        use.Sample(0, fresh);
        CHECK(use.NeedsInitialLoad(fresh), "a sampled target without a producer needs defined contents");
    }

    {
        const auto a = feedback_slice(1280, 720, 1, 3, false, 640, 360);
        CHECK(a.srcSubresource.mipLevel == 1 && a.srcSubresource.baseArrayLayer == 3 &&
              a.srcOffset.z == 0 && a.dstSubresource.baseArrayLayer == 0 &&
              a.dstSubresource.mipLevel == 0 && a.extent.width == 640 && a.extent.height == 360 &&
              a.extent.depth == 1, "mip feedback must copy the attached array layer into a flat scratch");
        const auto b = feedback_slice(33, 3, 2, 3, true, 32, 8);
        CHECK(b.srcSubresource.baseArrayLayer == 0 && b.srcSubresource.layerCount == 1 &&
              b.srcOffset.z == 3 && b.dstOffset.z == 0 && b.extent.width == 8 &&
              b.extent.height == 1 && b.extent.depth == 1, "3D feedback must select one Z slice");
        const auto c = feedback_slice(800, 608, 0, 0, false, 800, 600);
        CHECK(c.srcSubresource.mipLevel == 0 && c.srcOffset.z == 0 && c.extent.width == 800 &&
              c.extent.height == 600, "2D feedback must fit the scratch even with padded source rows");
    }

    // A failed draw discards its outstanding requests without poisoning the
    // following draw or writing an invalid lane into a shared bind-set cache.
    {
        PendingViews<3> pending;
        PendingView a{};
        a.draw = 7;
        CHECK(!pending.Append(a), "a null image cannot own a pending view");
        a.owner = (VkImage)(uintptr_t)0x10;
        a.match.matched = true;
        a.binding = 3;
        CHECK(pending.Append(a), "missing first view");
        a.binding = 6;
        CHECK(pending.Append(a), "missing second view");
        const auto mark = pending.Size();
        a.draw = 8;
        CHECK(pending.Append(a) && !pending.Append(a), "bounded view fallback");
        pending.CancelDraw(mark);
        a.draw = 9;
        a.array = true;
        CHECK(pending.Append(a), "rollback did not free the cancelled draw");
        unsigned calls = 0;
        CHECK(!pending.FinishDraw(7, [&](const PendingView& v) {
            ++calls;
            return v.binding != 3;
        }) && calls == 1, "a failed view must discard the remainder of that draw");
        CHECK(pending.FinishDraw(9, [](const PendingView& v) { return v.array && v.binding == 6; }),
              "the next draw lost its binding");
        pending.Reset();
        CHECK(!pending.FinishDraw(9, [](const PendingView&) { return true; }), "stale view after reset");
    }

    // 1. Format byte-per-pixel table
    CHECK(SurfaceFormatBpp(VK_FORMAT_R8_UNORM) == 1u, "R8 bpp != 1");
    CHECK(SurfaceFormatBpp(VK_FORMAT_R8G8_UNORM) == 2u, "R8G8 bpp != 2");
    CHECK(SurfaceFormatBpp(VK_FORMAT_D16_UNORM) == 2u, "D16 bpp != 2");
    CHECK(SurfaceFormatBpp(VK_FORMAT_R8G8B8A8_UNORM) == 4u, "RGBA8 bpp != 4");
    CHECK(SurfaceFormatBpp(VK_FORMAT_B10G11R11_UFLOAT_PACK32) == 4u, "B10G11R11 bpp != 4");
    CHECK(SurfaceFormatBpp(VK_FORMAT_D32_SFLOAT_S8_UINT) == 8u, "D32S8 bpp != 8");
    CHECK(SurfaceFormatBpp(VK_FORMAT_R16G16B16A16_SFLOAT) == 8u, "RGBA16F bpp != 8");
    CHECK(SurfaceFormatBpp(VK_FORMAT_R32G32B32A32_SFLOAT) == 16u, "RGBA32F bpp != 16");

    // 2. Exact Tegra Block-Linear cubemap mip chain & GOB padding
    {
        const uint64_t mip0 = ComputeBlockLinearSurfaceBytes(128u, 128u, 1u, 1u, 1u, 4u, 16u, 1u);
        CHECK(mip0 == 0x10000ull, "128x128 4bpp mip0 != 0x10000");
        TegraMipLevelInfo tmi[16]{};
        size_t cube_stride = 0u;
        ComputeTegraMipLayout(128u, 128u, 1u, 1u, 1u, 4u, 16u, 1u, 0u, 8u, false, tmi, &cube_stride);
        CHECK(cube_stride == 0x16000u, "128x128 8-mip B10G11R11 cubemap stride != 0x16000");
        CHECK(tmi[1].src_offset == 0x10000u, "128x128 mip1 offset != 0x10000");

        // Switch 2 native GOB vs Maxwell GOB swizzle parity check on a non-trivial 64x32 RGBA8 surface
        const uint32_t sw_w = 64u, sw_h = 32u;
        std::vector<uint8_t> bl_buf(static_cast<size_t>(sw_w) * sw_h * 4u, 0u);
        for (size_t i = 0; i < bl_buf.size(); ++i) bl_buf[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        std::vector<uint8_t> lin_sw2(bl_buf.size(), 0u), lin_max(bl_buf.size(), 0u);
        DeswizzleBlockLinear(lin_sw2.data(), bl_buf.data(), sw_w, sw_h, 4u, 4u, false);
        DeswizzleBlockLinear(lin_max.data(), bl_buf.data(), sw_w, sw_h, 4u, 4u, true);
        CHECK(std::memcmp(lin_sw2.data(), lin_max.data(), bl_buf.size()) != 0,
              "Switch 2 vs Maxwell GOB deswizzle should differ on 64x32 surface");
    }

    // 3. GobPaddedDimScore exact / GOB-padded / mismatch bands
    CHECK(GobPaddedDimScore(1280u, 720u, 1280u, 720u, 4u) == 0u, "exact dim score != 0");
    const uint32_t gob_sc = GobPaddedDimScore(1280u, 768u, 1280u, 720u, 4u);
    CHECK(gob_sc >= 1u && gob_sc < 192u, "GOB-padded dim score out of range");
    CHECK(GobPaddedDimScore(1920u, 1080u, 640u, 360u, 4u) >= 256u, "non-GOB mismatch score < 256");

    // 4. Unified ImageRegistry lookup across Rt, Depth, Vol + all SurfaceViewVariant + HasOverlappingRt
    ImageRegistry reg;
    reg.Clear();
    reg.Reserve(16);
    // Slot 1: sRGB RT with UNORM alias
    reg.AddRt(1u, 0x10000000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_SRGB, true, 100ull, true, false, false, false);
    // Slot 2: B10G11R11 RT with E5B9G9R9 + R32_UINT + storage support
    reg.AddRt(2u, 0x20000000ull, 1280u, 720u, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false, 100ull, false, true, true, true);
    // Slot 3: 128x128 B10G11R11 face RT (candidate for HasOverlappingRt cubemap check)
    reg.AddRt(3u, 0x30016000ull, 128u, 128u, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false, 100ull, false, false, false, true);
    // Depth slot 0: D16 1600x1600x3 cascade array
    const uint32_t d_moffs[8] = {0u};
    reg.AddDepth(0u, 0x40000000ull, 1600u, 1600u, 3u, 1u, 0x514000ull, d_moffs, VK_FORMAT_D16_UNORM, 100ull, true);
    // Vol slot 0: 128x128 Cubemap with 8 mips (mip 0..7 views)
    reg.AddVol(0u, 0x50000000ull, 128u, 128u, 1u, 6u, 8u, 3u, 0x16000ull, 0x10000ull,
               VK_FORMAT_B10G11R11_UFLOAT_PACK32, 100ull, true, false, 0xFFu);
    // Vol slot 1: 128x128x2 CubeArray
    reg.AddVol(1u, 0x60000000ull, 128u, 128u, 2u, 12u, 8u, 8u, 0x16000ull, 0x10000ull,
               VK_FORMAT_R16G16B16A16_SFLOAT, 100ull, false, true, 0xFFu);
    reg.Finalize();
    CHECK(reg.Size() == 6u, "ImageRegistry::Size mismatch");

    // sRGB vs UNORM alias
    {
        SurfaceQuery q{};
        q.gpu_va = 0x10000000ull; q.width = 1920u; q.height = 1080u; q.tex_type = 1u;
        q.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; q.srgb = false;
        const SurfaceMatch m = reg.Find(q);
        CHECK(m.matched && m.kind == SurfaceKind::Rt && m.slot == 1u && m.view == SurfaceViewVariant::Unorm,
              "ImageRegistry UNORM alias failed");
        q.want_vk_fmt = VK_FORMAT_R8G8B8A8_SRGB; q.srgb = true;
        const SurfaceMatch ms = reg.Find(q);
        CHECK(ms.matched && ms.slot == 1u && ms.view == SurfaceViewVariant::Default,
              "ImageRegistry sRGB default view failed");
    }
    // B10G11R11 -> E5B9G9R9, R32_UINT, and storage query
    {
        SurfaceQuery q{};
        q.gpu_va = 0x20000000ull; q.width = 1280u; q.height = 720u; q.tex_type = 1u;
        q.tic_fmt = 0x20u; q.want_vk_fmt = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        const SurfaceMatch me = reg.Find(q);
        CHECK(me.matched && me.slot == 2u && me.view == SurfaceViewVariant::E5B9G9R9, "E5B9G9R9 alias failed");
        q.tic_fmt = 0x0Eu; q.want_vk_fmt = VK_FORMAT_R32_UINT; q.for_storage = true;
        const SurfaceMatch mr = reg.Find(q);
        CHECK(mr.matched && mr.slot == 2u && mr.view == SurfaceViewVariant::R32Uint, "R32Uint storage alias failed");
        // Slot 1 does NOT support storage -> must not match when for_storage=true
        q.gpu_va = 0x10000000ull; q.width = 1920u; q.height = 1080u;
        q.tic_fmt = 0x08u; q.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; q.for_storage = true;
        CHECK(!reg.Find(q).matched, "non-storage RT matched for_storage=true");
    }
    // DepthArray + exclude_depth_va
    {
        SurfaceQuery q{};
        q.gpu_va = 0x40000000ull; q.width = 1600u; q.height = 1600u; q.depth = 3u; q.tex_type = 5u;
        q.want_vk_fmt = VK_FORMAT_D16_UNORM;
        const SurfaceMatch md = reg.Find(q);
        CHECK(md.matched && md.kind == SurfaceKind::Depth && md.view == SurfaceViewVariant::DepthArray,
              "DepthArray lookup failed");
        q.exclude_depth_va = 0x40000000ull;
        CHECK(!reg.Find(q).matched, "exclude_depth_va did not exclude active depth surface");
    }
    // Unrendered/stale RT aliasing an active Depth surface at the same VA must resolve to Depth;
    // a rendered RT at the same frame wins for color TICs while a depth TIC (0x29..0x3E) prefers Depth.
    {
        CHECK(!tegra::IsDepthStencilTicFormat(0x09u), "R32 color TIC must not match depth-stencil");
        CHECK(!tegra::IsDepthStencilTicFormat(0x28u), "0x28 below depth-stencil TIC range");
        CHECK(tegra::IsDepthStencilTicFormat(0x29u), "Z24S8 must match depth-stencil TIC");
        CHECK(tegra::IsDepthStencilTicFormat(0x2Fu), "Z32 must match depth-stencil TIC");
        CHECK(tegra::IsDepthStencilTicFormat(0x30u), "Z32_X24S8 must match depth-stencil TIC");
        CHECK(tegra::IsDepthStencilTicFormat(0x3Au), "Z16 must match depth-stencil TIC");
        CHECK(tegra::IsDepthStencilTicFormat(0x3Eu), "0x3E top of depth-stencil TIC range");
        CHECK(!tegra::IsDepthStencilTicFormat(0x3Fu), "0x3F above depth-stencil TIC range");

        ImageRegistry dreg;
        dreg.Clear();
        dreg.Reserve(4);
        dreg.AddRt(404u, 0x80000000ull, 1920u, 1080u, VK_FORMAT_R32_SFLOAT, false, 100ull,
                   false, false, false, false, /*last_render_frame=*/0ull);
        dreg.AddDepth(12u, 0x80000000ull, 1920u, 1080u, 1u, 1u, 0ull, nullptr,
                      VK_FORMAT_D32_SFLOAT_S8_UINT, 100ull, false);
        dreg.Finalize();
        SurfaceQuery q{};
        q.gpu_va = 0x80000000ull; q.width = 1920u; q.height = 1080u; q.tex_type = 1u;
        q.tic_fmt = 0x2Fu; q.want_vk_fmt = VK_FORMAT_R32_SFLOAT;
        const SurfaceMatch m0 = dreg.Find(q);
        CHECK(m0.matched && m0.kind == SurfaceKind::Depth && m0.slot == 12u,
              "unrendered RT shadowed active Depth slot at same VA");

        ImageRegistry dreg2;
        dreg2.Clear();
        dreg2.Reserve(4);
        dreg2.AddRt(405u, 0x80000000ull, 1920u, 1080u, VK_FORMAT_R32_SFLOAT, false, 100ull,
                    false, false, false, false, /*last_render_frame=*/100ull);
        dreg2.AddDepth(13u, 0x80000000ull, 1920u, 1080u, 1u, 1u, 0ull, nullptr,
                       VK_FORMAT_D32_SFLOAT_S8_UINT, 100ull, false);
        dreg2.Finalize();
        // Depth TIC (Z32=0x2F) with live same-frame Depth must resolve to Depth even if a color RT aliased the VA.
        const SurfaceMatch m1_depth = dreg2.Find(q);
        CHECK(m1_depth.matched && m1_depth.kind == SurfaceKind::Depth && m1_depth.slot == 13u,
              "depth-stencil TIC should prefer same-frame live Depth over aliased color RT");
        // Color TIC (R32=0x09) with same-frame rendered RT must resolve to Rt.
        SurfaceQuery q_col = q;
        q_col.tic_fmt = 0x09u;
        const SurfaceMatch m1_col = dreg2.Find(q_col);
        CHECK(m1_col.matched && m1_col.kind == SurfaceKind::Rt && m1_col.slot == 405u,
              "same-frame rendered RT should take priority over Depth slot for color TIC");
        // Older Depth (< RT render frame) must still lose to newer rendered RT even on depth TIC.
        ImageRegistry dreg_old;
        dreg_old.Clear();
        dreg_old.Reserve(4);
        dreg_old.AddRt(406u, 0x80000000ull, 1920u, 1080u, VK_FORMAT_R32_SFLOAT, false, 101ull,
                       false, false, false, false, /*last_render_frame=*/101ull);
        dreg_old.AddDepth(14u, 0x80000000ull, 1920u, 1080u, 1u, 1u, 0ull, nullptr,
                          VK_FORMAT_D32_SFLOAT_S8_UINT, 100ull, false);
        dreg_old.Finalize();
        const SurfaceMatch m_old = dreg_old.Find(q);
        CHECK(m_old.matched && m_old.kind == SurfaceKind::Rt && m_old.slot == 406u,
              "newer rendered RT must beat stale older-frame Depth");

        // Regression test: an older-frame 2D Vol must NEVER shadow a newer rendered RT at the same VA,
        // while a same-frame Vol still takes priority for mipmapped/layered targets.
        ImageRegistry vreg;
        vreg.Clear();
        vreg.Reserve(4);
        vreg.AddVol(7u, 0x815c980000ull, 1920u, 1080u, 1u, 1u, 1u, 1u, 0ull, 1920u * 1080u * 4u,
                    VK_FORMAT_R8G8B8A8_UNORM, /*last_used_frame=*/50ull, false, false, 1u);
        vreg.AddRt(163u, 0x815c980000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull,
                   false, false, false, false, /*last_render_frame=*/100ull);
        vreg.Finalize();
        SurfaceQuery qv{};
        qv.gpu_va = 0x815c980000ull; qv.width = 1920u; qv.height = 1080u; qv.tex_type = 1u;
        qv.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        const SurfaceMatch mv_rt = vreg.Find(qv);
        CHECK(mv_rt.matched && mv_rt.kind == SurfaceKind::Rt && mv_rt.slot == 163u,
              "newer rendered RT must beat stale older-frame Vol at same VA");
        ImageRegistry vreg_same;
        vreg_same.Clear();
        vreg_same.Reserve(4);
        vreg_same.AddVol(8u, 0x815c980000ull, 1920u, 1080u, 1u, 1u, 1u, 1u, 0ull, 1920u * 1080u * 4u,
                         VK_FORMAT_R8G8B8A8_UNORM, /*last_used_frame=*/100ull, false, false, 1u);
        vreg_same.AddRt(164u, 0x815c980000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull,
                        false, false, false, false, /*last_render_frame=*/100ull);
        vreg_same.Finalize();
        const SurfaceMatch mv_same = vreg_same.Find(qv);
        CHECK(mv_same.matched && mv_same.kind == SurfaceKind::Vol && mv_same.slot == 8u,
              "same-frame Vol should retain priority over RT at same VA");

        // Regression test (Wave 5C): sampling an older-written Vol on frame 100 bumps last_used_frame
        // to 100 while last_write_frame stays 50; a live RT rendered on frame 100 MUST beat it!
        ImageRegistry vreg_sampled;
        vreg_sampled.Clear();
        vreg_sampled.Reserve(4);
        vreg_sampled.AddVol(9u, 0x815c980000ull, 1920u, 1080u, 1u, 1u, 1u, 1u, 0ull, 1920u * 1080u * 4u,
                            VK_FORMAT_R8G8B8A8_UNORM, /*last_used_frame=*/100ull, false, false, 1u,
                            nullptr, 0ull, false, /*last_write_frame=*/50ull);
        vreg_sampled.AddRt(165u, 0x815c980000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull,
                           false, false, false, false, /*last_render_frame=*/100ull);
        vreg_sampled.Finalize();
        const SurfaceMatch mv_sampled = vreg_sampled.Find(qv);
        CHECK(mv_sampled.matched && mv_sampled.kind == SurfaceKind::Rt && mv_sampled.slot == 165u,
              "live rendered RT must beat older-written Vol even if Vol was sampled on current frame");

        // Regression test (Wave 5C): an unrendered RT (last_render_frame==0) with matching format must
        // NEVER beat a rendered RT (last_render_frame>0) at the same VA.
        ImageRegistry rreg_unren;
        rreg_unren.Clear();
        rreg_unren.Reserve(4);
        rreg_unren.AddRt(10u, 0x815d000000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull,
                         false, false, false, false, /*last_render_frame=*/0ull);
        rreg_unren.AddRt(11u, 0x815d000000ull, 1920u, 1080u, VK_FORMAT_B8G8R8A8_UNORM, false, 99ull,
                         false, false, false, false, /*last_render_frame=*/99ull);
        rreg_unren.Finalize();
        SurfaceQuery qr{};
        qr.gpu_va = 0x815d000000ull; qr.width = 1920u; qr.height = 1080u; qr.tex_type = 1u;
        qr.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        const SurfaceMatch mr_unren = rreg_unren.Find(qr);
        CHECK(mr_unren.matched && mr_unren.kind == SurfaceKind::Rt && mr_unren.slot == 11u,
              "rendered RT must beat unrendered placeholder RT even if unrendered format matches");

        // DRS GOB-padded depth recency: newer unpadded 854x480 Depth must beat stale exact-dim 864x480 Depth.
        ImageRegistry dreg_drs;
        dreg_drs.Clear();
        dreg_drs.Reserve(4);
        dreg_drs.AddDepth(20u, 0x814C80D000ull, 864u, 480u, 1u, 1u, 0ull, nullptr,
                          VK_FORMAT_D32_SFLOAT, /*last_used_frame=*/99ull, false);
        dreg_drs.AddDepth(21u, 0x814C80D000ull, 854u, 480u, 1u, 1u, 0ull, nullptr,
                          VK_FORMAT_D32_SFLOAT, /*last_used_frame=*/100ull, false);
        dreg_drs.Finalize();
        SurfaceQuery q_drs{};
        q_drs.gpu_va = 0x814C80D000ull; q_drs.width = 864u; q_drs.height = 480u; q_drs.tex_type = 1u;
        q_drs.tic_fmt = 0x2Fu; q_drs.want_vk_fmt = VK_FORMAT_D32_SFLOAT;
        const SurfaceMatch m_drs = dreg_drs.Find(q_drs);
        CHECK(m_drs.matched && m_drs.kind == SurfaceKind::Depth && m_drs.slot == 21u,
              "newer GOB-compatible DRS depth (854x480) must beat stale padded slot (864x480)");

        // Regression test (Wave 6A): a zombie/unrendered or dim/BPP-mismatched Depth slot must NEVER
        // shadow a non-depth LUT or compressed texture reusing the same VA.
        ImageRegistry dreg_lut;
        dreg_lut.Clear();
        dreg_lut.Reserve(4);
        dreg_lut.AddDepth(22u, 0x8160000000ull, 1920u, 1080u, 1u, 1u, 0ull, nullptr,
                          VK_FORMAT_D32_SFLOAT_S8_UINT, /*last_used_frame=*/100ull, false,
                          /*last_render_frame=*/100ull);
        dreg_lut.AddDepth(23u, 0x8161000000ull, 1920u, 1080u, 1u, 1u, 0ull, nullptr,
                          VK_FORMAT_D32_SFLOAT_S8_UINT, /*last_used_frame=*/100ull, false,
                          /*last_render_frame=*/0ull);
        dreg_lut.Finalize();
        SurfaceQuery q_lut{};
        q_lut.gpu_va = 0x8160000000ull; q_lut.width = 128u; q_lut.height = 2u; q_lut.tex_type = 1u;
        q_lut.tic_fmt = 0x03u; q_lut.want_vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        CHECK(!dreg_lut.Find(q_lut).matched,
              "128x2 RGBA16F LUT must never alias onto 1920x1080 D32S8 Depth slot");

        // Regression test (Wave 11I): BGRA8<->RGBA8 sampled match, fresher render_frame priority over
        // older RGBA8 RT or unwritten Vol, BGRA8 compute storage Rgba8Storage view, and UNORM->sRGB Srgb view.
        {
            ImageRegistry mreg;
            mreg.Clear();
            mreg.Reserve(8);
            mreg.AddRt(10u, 0x815c820000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_UNORM, false, 50ull,
                       false, false, false, true, /*last_render_frame=*/50ull);
            mreg.AddRt(163u, 0x815c820000ull, 1920u, 1080u, VK_FORMAT_B8G8R8A8_UNORM, false, 10163ull,
                       false, false, true, true, /*last_render_frame=*/10163ull, 0ull,
                       /*has_rgba8_storage=*/true, /*has_srgb=*/true);
            mreg.AddVol(1u, 0x815c820000ull, 1920u, 1080u, 1u, 1u, 1u, 1u, 0ull, 0ull,
                        VK_FORMAT_R8G8B8A8_UNORM, 10163ull, false, false, 0u, nullptr, 0ull, false,
                        /*last_write_frame=*/0ull);
            mreg.Finalize();
            SurfaceQuery q_bgra{};
            q_bgra.gpu_va = 0x815c820000ull; q_bgra.width = 1920u; q_bgra.height = 1080u; q_bgra.tex_type = 1u;
            q_bgra.tic_fmt = 0x08u; q_bgra.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; q_bgra.for_storage = false;
            const SurfaceMatch m_bgra = mreg.Find(q_bgra);
            CHECK(m_bgra.matched && m_bgra.kind == SurfaceKind::Rt && m_bgra.slot == 163u,
                  "fresher BGRA8 RT must beat stale RGBA8 RT and unwritten Vol on TIC 0x08 sampled query");

            SurfaceQuery q_st = q_bgra;
            q_st.for_storage = true;
            const SurfaceMatch m_st = mreg.Find(q_st);
            CHECK(m_st.matched && m_st.kind == SurfaceKind::Rt && m_st.slot == 163u &&
                  m_st.view == SurfaceViewVariant::Rgba8Storage,
                  "BGRA8 RT with Rgba8Storage view must satisfy R8G8B8A8_UNORM compute storage query");

            SurfaceQuery q_srgb = q_bgra;
            q_srgb.srgb = true;
            q_srgb.want_vk_fmt = VK_FORMAT_R8G8B8A8_SRGB;
            const SurfaceMatch m_srgb = mreg.Find(q_srgb);
            CHECK(m_srgb.matched && m_srgb.kind == SurfaceKind::Rt && m_srgb.slot == 163u &&
                  m_srgb.view == SurfaceViewVariant::Srgb,
                  "UNORM RT sampled via sRGB TIC must select SurfaceViewVariant::Srgb");
        }
        SurfaceQuery q_bc{};
        q_bc.gpu_va = 0x8160000000ull; q_bc.width = 1920u; q_bc.height = 1080u; q_bc.tex_type = 1u;
        q_bc.tic_fmt = 0x24u; q_bc.want_vk_fmt = VK_FORMAT_UNDEFINED;
        CHECK(!dreg_lut.Find(q_bc).matched,
              "block-compressed non-depth TIC must never alias onto Depth slot");
        SurfaceQuery q_unren{};
        q_unren.gpu_va = 0x8161000000ull; q_unren.width = 1920u; q_unren.height = 1080u; q_unren.tex_type = 1u;
        q_unren.tic_fmt = 0x09u; q_unren.want_vk_fmt = VK_FORMAT_R32_SFLOAT;
        CHECK(!dreg_lut.Find(q_unren).matched,
              "unrendered zombie Depth slot (last_render_frame==0) must never shadow non-depth texture");
    }
    // Cube, CubeArray, VolMip, and skip_vol
    {
        SurfaceQuery q{};
        q.gpu_va = 0x50000000ull; q.width = 128u; q.height = 128u; q.depth = 1u; q.tex_type = 3u;
        q.want_vk_fmt = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        const SurfaceMatch mc = reg.Find(q);
        CHECK(mc.matched && mc.kind == SurfaceKind::Vol && mc.slot == 0u && mc.view == SurfaceViewVariant::Cube,
              "Cube lookup failed");
        q.skip_vol = true;
        CHECK(!reg.Find(q).matched, "skip_vol did not skip Vol surface");
        q.skip_vol = false;
        q.gpu_va = 0x50010000ull; q.width = 64u; q.height = 64u; q.tex_type = 5u; // mip 1 2D-Array view of cube slot 0
        const SurfaceMatch mm = reg.Find(q);
        CHECK(mm.matched && mm.kind == SurfaceKind::Vol && mm.slot == 0u &&
                  mm.view == SurfaceViewVariant::VolMip && mm.sub_mip == 1u,
              "VolMip sub-mip lookup failed");
        q.gpu_va = 0x60000000ull; q.width = 128u; q.height = 128u; q.depth = 2u; q.tex_type = 8u;
        q.want_vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        const SurfaceMatch mca = reg.Find(q);
        CHECK(mca.matched && mca.kind == SurfaceKind::Vol && mca.slot == 1u &&
                  mca.view == SurfaceViewVariant::CubeArray,
              "CubeArray lookup failed");
    }
    // Different packed cubes reuse the same GOB-aligned base address.
    {
        ImageRegistry cubes;
        cubes.Clear();
        for (const uint16_t side : {8, 4, 2}) {
            cubes.AddVol(side, 0x70000000, side, side, 1, 6, 1, 3, 512, 512,
                         VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1, true, true, 1);
        }
        cubes.Finalize();
        SurfaceQuery q{};
        q.gpu_va = 0x70000000;
        q.tex_type = 3;
        q.depth = 1;
        q.want_vk_fmt = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        for (const uint32_t side : {2u, 4u, 8u}) {
            q.width = q.height = side;
            const auto m = cubes.Find(q);
            CHECK(m.matched && m.slot == side && m.view == SurfaceViewVariant::Cube,
                  "Overlapping cube lookup selected a padded alias");
        }
    }
    // FindOverlapping + HasOverlappingRt format check
    {
        std::vector<const ImageRegistry::Entry*> hits;
        reg.FindOverlapping(0x30000000ull, 0x30084000ull, hits);
        CHECK(hits.size() == 1u && hits[0]->slot == 3u, "FindOverlapping failed on RT slot 3");
        CHECK(reg.HasOverlappingRt(0x30000000ull, 0x30084000ull, 128u, 128u,
                                   VK_FORMAT_B10G11R11_UFLOAT_PACK32, 0x21u),
              "HasOverlappingRt missed format-compatible face");
        CHECK(!reg.HasOverlappingRt(0x30000000ull, 0x30084000ull, 128u, 128u,
                                    VK_FORMAT_R8G8_UNORM, 0x18u),
              "HasOverlappingRt matched format-incompatible face");
    }

    // 5. GOB-padded R32_UINT storage alias, int-vs-float sampler guard, and stale-size rejection
    {
        ImageRegistry reg2;
        reg2.Clear();
        reg2.Reserve(8);
        // Slot 10: 864x480 RGBA8_UNORM RT (GOB-padded from 854x480) with R32_UINT alias + storage
        reg2.AddRt(10u, 0x70000000ull, 864u, 480u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull, false, false, true, true);
        // Slot 11: stray exact-size 854x480 R32_UINT RT at the same VA
        reg2.AddRt(11u, 0x70000000ull, 854u, 480u, VK_FORMAT_R32_UINT, false, 101ull, false, false, false, true);
        // Slot 12: stale 656x113 R8_UNORM UI RT at video Y-plane VA
        reg2.AddRt(12u, 0x71000000ull, 656u, 113u, VK_FORMAT_R8_UNORM, false, 100ull, false, false, false, true);
        // Slot 13: integer-only R32_UINT RT at a distinct VA
        reg2.AddRt(13u, 0x72000000ull, 854u, 480u, VK_FORMAT_R32_UINT, false, 100ull, false, false, false, true);
        reg2.Finalize();

        // Storage R32_UINT on 854x480 matches GOB-padded RGBA8_UNORM with R32Uint view when alone,
        // and when both exist prefers exact R32_UINT or GOB-padded R32_UINT alias cleanly.
        SurfaceQuery qs{};
        qs.gpu_va = 0x70000000ull; qs.width = 854u; qs.height = 480u; qs.tex_type = 1u;
        qs.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qs.for_storage = false;
        const SurfaceMatch mf = reg2.Find(qs);
        CHECK(mf.matched && mf.kind == SurfaceKind::Rt && mf.slot == 10u && mf.view == SurfaceViewVariant::Default,
              "Float sampler failed to prefer GOB-padded RGBA8_UNORM over exact-size R32_UINT");

        // Float sampler must never bind an integer-only R32_UINT RT
        SurfaceQuery qi{};
        qi.gpu_va = 0x72000000ull; qi.width = 854u; qi.height = 480u; qi.tex_type = 1u;
        qi.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qi.for_storage = false;
        CHECK(!reg2.Find(qi).matched, "Float sampler matched integer-only R32_UINT RT");

        // Non-GOB-padded stale UI RT (656x113) must never hijack 1920x1080 video plane
        SurfaceQuery qv{};
        qv.gpu_va = 0x71000000ull; qv.width = 1920u; qv.height = 1080u; qv.tex_type = 1u;
        qv.want_vk_fmt = VK_FORMAT_R8_UNORM; qv.for_storage = false;
        CHECK(!reg2.Find(qv).matched, "1920x1080 query matched non-GOB-padded 656x113 stale RT");

        // Storage R32_UINT on 854x480 against GOB-padded 864x480 RGBA8_UNORM alone -> R32Uint view
        ImageRegistry reg3;
        reg3.Clear();
        reg3.AddRt(10u, 0x70000000ull, 864u, 480u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull, false, false, true, true);
        reg3.Finalize();
        SurfaceQuery qst{};
        qst.gpu_va = 0x70000000ull; qst.width = 854u; qst.height = 480u; qst.tex_type = 1u;
        qst.want_vk_fmt = VK_FORMAT_R32_UINT; qst.for_storage = true;
        const SurfaceMatch mst = reg3.Find(qst);
        CHECK(mst.matched && mst.kind == SurfaceKind::Rt && mst.slot == 10u && mst.view == SurfaceViewVariant::R32Uint,
              "R32_UINT storage query failed to alias GOB-padded 864x480 RGBA8_UNORM RT");

        // Transient GPU VA reused between a 3D fog volume (32x24x64, type=2) and a 2D main color RT
        // (1920x1080, type=1): compute 2D sampler must NEVER bind the 3D volume, and must resolve the 2D RT.
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(2u, 32u, 24u, 64u, 1u, 1920u, 1080u, 1u),
              "2D compute TIC falsely matched aliased 3D vol_pool_ slot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(2u, 32u, 24u, 64u, 2u, 64u, 32u, 64u),
              "3D compute TIC falsely matched differently-sized 3D vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(2u, 32u, 24u, 64u, 2u, 32u, 24u, 64u),
              "3D compute TIC failed to match exact 3D vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(1u, 1920u, 1080u, 1u, 1u, 1920u, 1080u, 1u),
              "2D compute TIC failed to match exact 2D vol_pool_ slot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(3u, 128u, 128u, 1u, 1u, 128u, 128u, 1u),
              "2D compute TIC falsely matched cubemap vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(3u, 128u, 128u, 1u, 5u, 128u, 128u, 6u),
              "2D-array compute TIC failed to match cubemap vol_pool_ slot");
        // Format-aware compute aliasing: same-dim 2D/3D vol_pool_ slot with incompatible format
        // (e.g. stale 960x540 R8_UNORM sky mask vs live 960x540 R16_SFLOAT depth) must be rejected.
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(1u, 960u, 540u, 1u, 1u, 960u, 540u, 1u,
                                                       VK_FORMAT_R8_UNORM, VK_FORMAT_R16_SFLOAT, 0x1bu, false),
              "2D compute TIC R16_SFLOAT falsely matched stale R8_UNORM vol_pool_ slot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(1u, 960u, 540u, 1u, 1u, 960u, 540u, 1u,
                                                       VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SFLOAT, 0x1bu, false),
              "2D compute TIC R16_SFLOAT falsely matched R16_UNORM vol_pool_ slot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(2u, 64u, 36u, 48u, 2u, 64u, 36u, 48u,
                                                       VK_FORMAT_R8G8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT, 0x05u, false),
              "3D compute TIC RGBA16F falsely matched R8G8_UNORM vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(1u, 960u, 540u, 1u, 1u, 960u, 540u, 1u,
                                                      VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_SFLOAT, 0x1bu, false),
              "2D compute TIC failed to match exact R16_SFLOAT vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(1u, 960u, 540u, 1u, 1u, 960u, 540u, 1u,
                                                      VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM, 0x08u, false),
              "2D compute TIC UNORM failed to match compatible sRGB vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(1u, 960u, 540u, 1u, 1u, 960u, 540u, 1u,
                                                      VK_FORMAT_R8_UNORM, VK_FORMAT_UNDEFINED, 0u, false),
              "2D compute TIC VK_FORMAT_UNDEFINED should remain compatible");
        ImageRegistry reg4;
        reg4.Clear();
        reg4.AddVol(32u, 0x8114487000ull, 32u, 24u, 64u, 1u, 1u, 2u, 0ull, 0ull,
                    VK_FORMAT_R16G16B16A16_SFLOAT, 100ull, false, false, 0u);
        reg4.AddRt(323u, 0x8114487000ull, 1920u, 1080u, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                   false, 100ull, false, false, false, true);
        reg4.Finalize();
        SurfaceQuery q2d{};
        q2d.gpu_va = 0x8114487000ull; q2d.width = 1920u; q2d.height = 1080u; q2d.tex_type = 1u;
        q2d.want_vk_fmt = VK_FORMAT_B10G11R11_UFLOAT_PACK32; q2d.for_storage = false;
        const SurfaceMatch m2d = reg4.Find(q2d);
        CHECK(m2d.matched && m2d.kind == SurfaceKind::Rt && m2d.slot == 323u,
              "2D RT query at aliased 3D vol VA failed to resolve 2D RT");
        SurfaceQuery q3d{};
        q3d.gpu_va = 0x8114487000ull; q3d.width = 32u; q3d.height = 24u; q3d.depth = 64u; q3d.tex_type = 2u;
        q3d.want_vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT; q3d.for_storage = false;
        const SurfaceMatch m3d = reg4.Find(q3d);
        CHECK(m3d.matched && m3d.kind == SurfaceKind::Vol && m3d.slot == 32u,
              "3D volume query at aliased 2D RT VA failed to resolve 3D volume");

        // Independent X/Y GOB padding: Maxwell3D 1-bpp R8_UINT RT with GOB-padded width (384) and
        // viewport-clamped height (333) must match a 336x336 sampling TIC instead of falling through
        // to stale CPU guest memory, while rejecting genuinely mismatched dimensions (512x333).
        CHECK(GobPaddedDimScore(384u, 333u, 336u, 336u, 1u) < 255u,
              "1-bpp 384x333 RT failed to match 336x336 GOB-padded TIC");
        CHECK(GobPaddedDimScore(512u, 333u, 336u, 336u, 1u) >= 256u,
              "1-bpp 512x333 RT falsely matched 336x336 TIC beyond 64-px GOB width");

        // Dual-mapped GMMU CPU-VA alias lookup (ImageRegistry::HasAnyCpuVa + FindByCpuVa)
        // and TegraIntraGobOffset <-> DeswizzleBlockLinear bit-exact parity for 256x3 RGBA32F (bh=1).
        {
            ImageRegistry reg_alias;
            reg_alias.Clear();
            reg_alias.AddRt(12u, 0x812ec8f000ull, 256u, 3u, VK_FORMAT_R32G32B32A32_SFLOAT, false, 1601ull,
                            false, false, false, true, 1601ull, 0x1368c8a000ull);
            reg_alias.Finalize();
            CHECK(reg_alias.HasAnyCpuVa(), "ImageRegistry::HasAnyCpuVa should be true when cpu_va is set");
            SurfaceQuery qa{};
            qa.gpu_va = 0x1368c8a000ull;
            qa.width = 256u; qa.height = 3u; qa.tex_type = 1u;
            qa.want_vk_fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
            CHECK(!reg_alias.Find(qa).matched, "Direct GPU-VA lookup must miss 1:1 CPU alias");
            const SurfaceMatch ma = reg_alias.FindByCpuVa(0x1368c8a000ull, qa);
            CHECK(ma.matched && ma.kind == SurfaceKind::Rt && ma.slot == 12u,
                  "FindByCpuVa failed to match dual-mapped 256x3 RGBA32F RT via CPU alias");

            constexpr uint32_t kLutW = 256u, kLutH = 3u, kBpp = 16u, kBh = 1u;
            const size_t bl_sz = BlockLinearSize(kLutW, kLutH, kBpp, kBh);
            CHECK(bl_sz == 0x8000u, "256x3 RGBA32F bh=1 BlockLinearSize != 0x8000");
            std::vector<uint8_t> src_lin(kLutW * kLutH * kBpp);
            for (uint32_t y = 0; y < kLutH; ++y) {
                for (uint32_t x = 0; x < kLutW; ++x) {
                    const float px[4] = {
                        static_cast<float>(x) / 255.0f,
                        static_cast<float>(y + 1u) * 0.35f,
                        0.833f - static_cast<float>(x) * 0.001f,
                        0.506f,
                    };
                    std::memcpy(src_lin.data() + (static_cast<size_t>(y) * kLutW + x) * kBpp, px, kBpp);
                }
            }
            for (const bool mw : {false, true}) {
                std::vector<uint8_t> bl_mem(bl_sz, 0xA5u);
                const uint32_t row_bytes = kLutW * kBpp;
                const uint32_t gobs_x = (row_bytes + 63u) >> 6;
                for (uint32_t y = 0u; y < kLutH; ++y) {
                    const uint32_t gob_y = y >> 3;
                    const uint32_t in_gob_y = y & 7u;
                    const size_t rbase = static_cast<size_t>(gob_y) * gobs_x * 512u;
                    const uint8_t* srow = src_lin.data() + static_cast<size_t>(y) * row_bytes;
                    for (uint32_t x = 0u; x < row_bytes; x += 16u) {
                        const size_t off = rbase + static_cast<size_t>(x >> 6) * 512u +
                                           TegraIntraGobOffset(x & 63u, in_gob_y, mw);
                        std::memcpy(bl_mem.data() + off, srow + x, 16u);
                    }
                }
                std::vector<uint8_t> dec_lin(src_lin.size(), 0u);
                DeswizzleBlockLinear(dec_lin.data(), bl_mem.data(), kLutW, kLutH, kBpp, kBh, mw);
                CHECK(std::memcmp(dec_lin.data(), src_lin.data(), src_lin.size()) == 0,
                      "TegraIntraGobOffset sector swizzle failed bit-exact DeswizzleBlockLinear round-trip");
            }
        }
        ImageRegistry reg5;
        reg5.Clear();
        reg5.AddRt(132u, 0x8112c60000ull, 384u, 333u, VK_FORMAT_R8_UINT, false, 100ull, false, false, false, true);
        reg5.Finalize();
        SurfaceQuery qr8{};
        qr8.gpu_va = 0x8112c60000ull; qr8.width = 336u; qr8.height = 336u; qr8.tex_type = 1u;
        qr8.want_vk_fmt = VK_FORMAT_R8_UINT; qr8.for_storage = false;
        const SurfaceMatch mr8 = reg5.Find(qr8);
        CHECK(mr8.matched && mr8.kind == SurfaceKind::Rt && mr8.slot == 132u,
              "336x336 R8_UINT TIC failed to match 384x333 GOB-padded RT");

        // 4-bpp 2D VolSlot mutable format aliasing (R32_UINT <-> RGBA8_UNORM / BGRA8_UNORM / sRGB),
        // rejecting compressed (VK_FORMAT_UNDEFINED + non-zero tic_fmt), 8-bpp, and non-mutable slots.
        ImageRegistry reg_vmut;
        reg_vmut.Clear();
        reg_vmut.AddVol(3u, 0x7a5b5c00ull, 1920u, 1080u, 1u, 1u, 8u, 1u, 0ull, 0ull,
                        VK_FORMAT_R32_UINT, 100ull, false, false, 0xFFu, nullptr, 0ull, true);
        reg_vmut.AddVol(4u, 0x7b5b5c00ull, 1920u, 1080u, 1u, 1u, 8u, 1u, 0ull, 0ull,
                        VK_FORMAT_R32_UINT, 100ull, false, false, 0xFFu, nullptr, 0ull, false);
        reg_vmut.Finalize();
        SurfaceQuery qva{};
        qva.gpu_va = 0x7a5b5c00ull; qva.width = 1920u; qva.height = 1080u; qva.tex_type = 1u;
        qva.tic_fmt = 0x08u; qva.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qva.for_storage = false;
        const SurfaceMatch mva = reg_vmut.Find(qva);
        CHECK(mva.matched && mva.kind == SurfaceKind::Vol && mva.slot == 3u &&
                  mva.view == SurfaceViewVariant::FormatAlias,
              "4-bpp mutable R32_UINT VolSlot failed to alias RGBA8_UNORM");
        qva.want_vk_fmt = VK_FORMAT_B8G8R8A8_UNORM;
        const SurfaceMatch mvb = reg_vmut.Find(qva);
        CHECK(mvb.matched && mvb.kind == SurfaceKind::Vol && mvb.slot == 3u &&
                  mvb.view == SurfaceViewVariant::FormatAlias,
              "4-bpp mutable R32_UINT VolSlot failed to alias BGRA8_UNORM");
        qva.want_vk_fmt = VK_FORMAT_R8G8B8A8_SRGB; qva.srgb = true;
        const SurfaceMatch mvs = reg_vmut.Find(qva);
        CHECK(mvs.matched && mvs.kind == SurfaceKind::Vol && mvs.slot == 3u &&
                  mvs.view == SurfaceViewVariant::FormatAlias,
              "4-bpp mutable R32_UINT VolSlot failed to alias RGBA8_SRGB");
        qva.want_vk_fmt = VK_FORMAT_UNDEFINED; qva.tic_fmt = 0x27u; qva.srgb = false;
        CHECK(!reg_vmut.Find(qva).matched,
              "Compressed BC4 TIC (VK_FORMAT_UNDEFINED) falsely aliased 4-bpp VolSlot");
        qva.want_vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT; qva.tic_fmt = 0x05u;
        CHECK(!reg_vmut.Find(qva).matched,
              "8-bpp RGBA16F TIC falsely aliased 4-bpp VolSlot");
        qva.gpu_va = 0x7b5b5c00ull; qva.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qva.tic_fmt = 0x08u;
        CHECK(!reg_vmut.Find(qva).matched,
              "Non-mutable R32_UINT VolSlot falsely aliased RGBA8_UNORM");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(1u, 1920u, 1080u, 1u, 1u, 1920u, 1080u, 1u,
                                                      VK_FORMAT_R32_UINT, VK_FORMAT_R8G8B8A8_UNORM, 0x08u, false, true),
              "Compute TIC RGBA8_UNORM failed to alias mutable R32_UINT VolSlot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(1u, 1920u, 1080u, 1u, 1u, 1920u, 1080u, 1u,
                                                       VK_FORMAT_R32_UINT, VK_FORMAT_R8G8B8A8_UNORM, 0x08u, false, false),
              "Compute TIC RGBA8_UNORM falsely aliased non-mutable R32_UINT VolSlot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(1u, 1920u, 1080u, 1u, 1u, 1920u, 1080u, 1u,
                                                       VK_FORMAT_R32_UINT, VK_FORMAT_R8G8B8A8_UNORM, 0x08u, true, true),
              "Compute storage TIC RGBA8_UNORM falsely aliased R32_UINT VolSlot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(1u, 1920u, 1080u, 1u, 1u, 1920u, 1080u, 1u,
                                                       VK_FORMAT_R32_UINT, VK_FORMAT_R16G16B16A16_SFLOAT, 0x05u, false, true),
              "Compute TIC RGBA16F falsely aliased mutable 4-bpp R32_UINT VolSlot");

        // MSAA physical-to-logical RT matching (e.g. 4x MSAA 3840x2160 TIC resolving 1920x1088 logical RT)
        // must match the live RT slot without falsely matching unrelated 3x dimensions.
        ImageRegistry reg6;
        reg6.Clear();
        reg6.AddRt(3u, 0x5481b000ull, 1920u, 1088u, VK_FORMAT_R8G8B8A8_UNORM,
                   false, 100ull, false, false, false, true);
        reg6.Finalize();
        SurfaceQuery qmsaa{};
        qmsaa.gpu_va = 0x5481b000ull; qmsaa.width = 3840u; qmsaa.height = 2160u; qmsaa.tex_type = 1u;
        qmsaa.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qmsaa.for_storage = false;
        const SurfaceMatch mmsaa = reg6.Find(qmsaa);
        CHECK(mmsaa.matched && mmsaa.kind == SurfaceKind::Rt && mmsaa.slot == 3u,
              "4x MSAA physical 3840x2160 TIC failed to match 1920x1088 logical RT");
        SurfaceQuery qbad{};
        qbad.gpu_va = 0x5481b000ull; qbad.width = 5760u; qbad.height = 3240u; qbad.tex_type = 1u;
        qbad.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qbad.for_storage = false;
        const SurfaceMatch mbad = reg6.Find(qbad);
        CHECK(!mbad.matched, "Unrelated 3x physical TIC falsely matched 1920x1088 logical RT");
        // GPU-baked BC4 (256x256, want_vk_fmt=UNDEFINED, tic_fmt=0x27) over a 64x64 R16G16B16A16_UINT
        // RT must NEVER falsely match via 4x2 MSAA shift (must fall through to TryResolveGpuBakedBcTexture).
        ImageRegistry reg7;
        reg7.Clear();
        reg7.AddRt(1260u, 0x123b966000ull, 64u, 64u, VK_FORMAT_R16G16B16A16_UINT,
                   false, 100ull, false, false, false, true);
        reg7.Finalize();
        SurfaceQuery qbc4{};
        qbc4.gpu_va = 0x123b966000ull; qbc4.width = 256u; qbc4.height = 256u; qbc4.tex_type = 1u;
        qbc4.tic_fmt = 0x27u; qbc4.want_vk_fmt = VK_FORMAT_UNDEFINED; qbc4.for_storage = false;
        const SurfaceMatch mbc4 = reg7.Find(qbc4);
        CHECK(!mbc4.matched, "256x256 BC4 TIC falsely matched 64x64 R16G16B16A16_UINT RT via MSAA shift");

        // NACP SupportedLanguages offset 0x302C parsing + bounds safety
        std::vector<uint8_t> nacp(0x4000u, 0u);
        const uint32_t eu_mask = (1u << 1) | (1u << 2) | (1u << 3); // en-GB, ja, fr (no en-US)
        std::memcpy(nacp.data() + 0x302Cu, &eu_mask, sizeof(eu_mask));
        CHECK(loader::ControlTitles::SupportedLanguages(nacp.data(), nacp.size()) == eu_mask,
              "ControlTitles::SupportedLanguages 0x302C decode mismatch");
        CHECK(loader::ControlTitles::SupportedLanguages(nacp.data(), 0x302Eu) == 0u,
              "ControlTitles::SupportedLanguages short buffer must return 0");
    }
}

void TestFreeListAllocatorTopDown() {
    std::printf("[TEST] FreeListAllocator bottom-up + AllocTop coalescing...\n");
    constexpr uint64_t kCap = 544ull * 1024 * 1024;
    gpu::FreeListAllocator alloc;
    alloc.Init(kCap);

    // Simulate persistent bottom-up GPU-written allocations interleaved with a 246 MiB RO pool at top.
    uint64_t a0 = 0, a1 = 0, a2 = 0, big_field = 0, big_town = 0;
    CHECK(alloc.Alloc(100ull * 1024 * 1024, 256u, &a0) && a0 == 0ull, "Alloc a0 failed");
    CHECK(alloc.AllocTop(246ull * 1024 * 1024, 256u, &big_field) &&
              big_field == kCap - 246ull * 1024 * 1024,
          "AllocTop big_field failed");
    CHECK(alloc.Alloc(60ull * 1024 * 1024, 256u, &a1) && a1 == 100ull * 1024 * 1024, "Alloc a1 failed");
    CHECK(alloc.Alloc(42ull * 1024 * 1024, 256u, &a2) && a2 == 160ull * 1024 * 1024, "Alloc a2 failed");

    // Evict Field's 246 MiB RO pool; top must coalesce with middle free space -> 342 MiB contiguous!
    alloc.Free(big_field, 246ull * 1024 * 1024);
    CHECK(alloc.FreeBlockCount() == 1u && alloc.FreeBytes() == 342ull * 1024 * 1024,
          "Free did not coalesce into single 342 MiB block");
    CHECK(alloc.AllocTop(214ull * 1024 * 1024, 256u, &big_town) &&
              big_town == kCap - 214ull * 1024 * 1024,
          "AllocTop big_town failed after area swap");

    // Verify non-aligned tail handling on AllocTop.
    uint64_t unal = 0, al = 0;
    CHECK(alloc.AllocTop(100u, 1u, &unal), "AllocTop unaligned tail failed");
    CHECK(alloc.AllocTop(1024u, 256u, &al) && (al & 255ull) == 0ull && al + 1024ull <= unal,
          "AllocTop alignment failed");
    alloc.Free(al, 1024u);
    alloc.Free(unal, 100u);
    alloc.Free(big_town, 214ull * 1024 * 1024);
    alloc.Free(a2, 42ull * 1024 * 1024);
    alloc.Free(a1, 60ull * 1024 * 1024);
    alloc.Free(a0, 100ull * 1024 * 1024);
    CHECK(alloc.UsedBytes() == 0ull && alloc.FreeBlockCount() == 1u && alloc.FreeBytes() == kCap,
          "FreeListAllocator leaked or failed full coalesce");

    // Verify 128 MiB RT arena reserve ceiling (44 MiB bottom ceiling vs 84 MiB top reserve):
    // when [0..44 MiB) has 24 MiB occupied and jumbo reserve is relaxed on tight DM, 42 MiB and 59 MiB
    // depth surfaces must fit cleanly in the top 104 MiB free span without OOM.
    gpu::FreeListAllocator rt_ar;
    constexpr uint64_t kRtCap = 128ull * 1024 * 1024;
    constexpr uint64_t kSmallCeil = 44ull * 1024 * 1024;
    rt_ar.Init(kRtCap);
    uint64_t s0 = 0, d_fail = 0, d_ok1 = 0, d_ok2 = 0;
    CHECK(rt_ar.AllocBelow(24ull * 1024 * 1024, 65536u, kSmallCeil, &s0) && s0 == 0ull,
          "AllocBelow small RT failed");
    CHECK(!rt_ar.AllocBelow(42ull * 1024 * 1024, 65536u, kSmallCeil, &d_fail),
          "AllocBelow unexpectedly exceeded 44 MiB ceiling");
    CHECK(rt_ar.AllocTop(59ull * 1024 * 1024, 65536u, &d_ok1) &&
              d_ok1 == kRtCap - 59ull * 1024 * 1024,
          "Relaxed reserve AllocTop 59 MiB depth failed");
    CHECK(rt_ar.AllocTop(42ull * 1024 * 1024, 65536u, &d_ok2) &&
              d_ok2 + 42ull * 1024 * 1024 <= d_ok1,
          "Relaxed reserve AllocTop 42 MiB depth failed");
    rt_ar.Free(d_ok2, 42ull * 1024 * 1024);
    rt_ar.Free(d_ok1, 59ull * 1024 * 1024);
    CHECK(!rt_ar.IsRangeCompletelyFree(0ull, 4ull * 1024 * 1024), "Occupied chunk must not report free");
    CHECK(rt_ar.IsRangeCompletelyFree(24ull * 1024 * 1024, 16ull * 1024 * 1024), "Free middle chunk must report free");
    rt_ar.Free(s0, 24ull * 1024 * 1024);
    CHECK(rt_ar.IsRangeCompletelyFree(0ull, kRtCap), "Fully freed arena must report free");
    CHECK(rt_ar.UsedBytes() == 0ull && rt_ar.FreeBytes() == kRtCap, "rt_ar coalesce failed");

    // Verify JitMemory optional PC lookup table omission (saves 32 MiB/instance for MME64 JITs).
    cpu::JitMemory jm_no_tbl;
    CHECK(jm_no_tbl.Init(1024u * 1024u, /*allocate_lookup_table=*/false), "JitMemory(no_table) init failed");
    CHECK(jm_no_tbl.Lookup(0x1000ull) == nullptr, "Lookup on table-less JitMemory must return nullptr");
    const auto sl = jm_no_tbl.Reserve(64u);
    CHECK(sl.rw != nullptr && sl.rx != nullptr, "Reserve on table-less JitMemory must succeed");
    CHECK(!jm_no_tbl.Publish(0x1000ull, sl.rx), "Publish on table-less JitMemory must return false");
    CHECK(jm_no_tbl.Lookup(0x1000ull) == nullptr, "Lookup after Publish on table-less JitMemory must return nullptr");
    jm_no_tbl.Commit(sl, 64u);
    jm_no_tbl.Shutdown();
    std::printf("  PASS (bottom-up + top-down coalescing, IsRangeCompletelyFree & JitMemory no-table verified)\n");
}

void TestConfigQuitHotkey() {
    std::printf("[TEST] MariachiiConfig quit_hotkey masks & INI round-trip...\n");
    using ui::MariachiiConfig;
    MariachiiConfig def{};
    CHECK(def.overlay_mode == ui::OverlayMode::Full, "Default overlay_mode must be Full (3)");
    CHECK(def.quit_hotkey == 0u, "Default quit_hotkey must be 0 (Touchpad + L1)");
    CHECK(MariachiiConfig::QuitHotkeyButtonMask(0u) == (0x00100000u | 0x00000400u),
          "Mode 0 mask must be Touchpad | L1");
    CHECK(MariachiiConfig::QuitHotkeyButtonMask(1u) == (0x00100000u | 0x00000800u),
          "Mode 1 mask must be Touchpad | R1");
    CHECK(MariachiiConfig::QuitHotkeyButtonMask(5u) == 0u, "Disabled mask must be 0");

    char tmp_ini[96];
    std::snprintf(tmp_ini, sizeof(tmp_ini), "/tmp/mariachii_%ld_config.ini", static_cast<long>(getpid()));
    def.quit_hotkey = 3u;
    CHECK(def.Save(tmp_ini), "MariachiiConfig::Save failed");
    MariachiiConfig loaded{};
    CHECK(loaded.Load(tmp_ini), "MariachiiConfig::Load failed");
    CHECK(loaded.quit_hotkey == 3u, "quit_hotkey round-trip mismatch");
    ::unlink(tmp_ini);
    std::printf("  PASS (quit_hotkey defaults, masks, and INI persistence verified)\n");
}

void TestUnifiedMemoryAndGovernor() {
    std::printf("[TEST] Unified Memory Scoreboard, Sub-64K Slabs, Sparse Range Free, StallWatchdog & IndClamp SPIR-V...\n");

    // 1. FreeListAllocator::IsRangeCompletelyFree for 4 MiB demand-sparse chunk reclaim
    {
        constexpr uint64_t kChunk = 4ull * 1024 * 1024;
        gpu::FreeListAllocator alloc;
        alloc.Init(16ull * 1024 * 1024);
        CHECK(alloc.IsRangeCompletelyFree(0, kChunk), "Initial chunk 0 should be free");
        uint64_t off0 = 0, off1 = 0;
        CHECK(alloc.Alloc(65536u, 256u, &off0) && off0 == 0ull, "Alloc off0 failed");
        CHECK(!alloc.IsRangeCompletelyFree(0, kChunk), "Chunk 0 with live 64K slice must not report free");
        CHECK(alloc.IsRangeCompletelyFree(kChunk, kChunk), "Chunk 1 should still report completely free");
        CHECK(alloc.AllocTop(65536u, 256u, &off1), "AllocTop off1 failed");
        CHECK(!alloc.IsRangeCompletelyFree(3u * kChunk, kChunk), "Chunk 3 with top slice must not report free");
        alloc.Free(off0, 65536u);
        alloc.Free(off1, 65536u);
        CHECK(alloc.IsRangeCompletelyFree(0, 4u * kChunk), "Full coalesced 16 MiB should report free");
    }

    // 2. Sub-64 KiB TextureCache slab classes (4 KiB, 16 KiB, 32 KiB, 64 KiB .. 16 MiB)
    {
        using gpu::TextureCache;
        CHECK(TextureCache::SlabClassForReq(1024u, 4096u) == 0u, "1K/4K align must map to class 0 (4 KiB)");
        CHECK(TextureCache::SlabBlockBytes(0u) == 4096ull && TextureCache::SlabTotalBytes(0u) == 512ull * 1024,
              "Class 0 geometry mismatch");
        CHECK(TextureCache::SlabClassForReq(8192u, 4096u) == 1u, "8K must map to class 1 (16 KiB)");
        CHECK(TextureCache::SlabBlockBytes(1u) == 16384ull && TextureCache::SlabTotalBytes(1u) == 2ull * 1024 * 1024,
              "Class 1 geometry mismatch");
        CHECK(TextureCache::SlabClassForReq(24576u, 16384u) == 2u, "24K must map to class 2 (32 KiB)");
        CHECK(TextureCache::SlabClassForReq(65536u, 65536u) == 3u, "64K must map to class 3 (64 KiB)");
        CHECK(TextureCache::SlabClassForReq(16ull * 1024 * 1024, 65536u) == TextureCache::kSlabClasses - 1u, "16M must map to largest bin");
        for (uint32_t c = 0; c < TextureCache::kSlabClasses; ++c) {
            const auto block = TextureCache::SlabBlockBytes(c);
            const auto slab = TextureCache::SlabTotalBytes(c);
            CHECK(slab % block == 0 && slab / block <= 128u, "bin %u exceeds free mask", c);
            for (uint64_t align = 4096; align <= 2097152; align *= 2) {
                const auto bin = TextureCache::SlabClassForReq(block, align);
                CHECK(TextureCache::SlabBlockBytes(bin) >= block && TextureCache::SlabBlockBytes(bin) % align == 0,
                      "bin %u has misaligned subsequent offsets", bin);
            }
        }
        CHECK(TextureCache::SlabBlockBytes(TextureCache::SlabClassForReq(350u * 1024, 65536)) == 384u * 1024,
              "mip chain wasted a half-megabyte bin");
        CHECK(TextureCache::SlabClassForReq(17ull * 1024 * 1024, 65536u) == TextureCache::kSlabClasses,
              ">16M must bypass slabs");
        for (uint64_t align = 1024; align <= (2u << 20); align *= 2u) {
            for (uint64_t bytes = 1; bytes <= (16u << 20); bytes += 4093) {
                const auto cls = TextureCache::SlabClassForReq(bytes, align);
                const auto bin = TextureCache::SlabBlockBytes(cls);
                const auto stride = TextureCache::ImageStride(cls, 1, bytes, align);
                CHECK(stride >= bytes && stride <= bin && stride % align == 0,
                      "single-image range too small, larger than class or misaligned");
                CHECK(TextureCache::ImageStride(cls, 2, bytes, align) == bin, "multi-image stride changed");
            }
        }
        const auto mip = TextureCache::SlabClassForReq(5594624u, 65536u);
        CHECK(TextureCache::ImageStride(mip, 1, 5594624u, 65536u) == 86ull * 65536u,
              "single image rounded to class boundary");
        // Tier-1 EffectiveSlabBytes: high DM headroom matches SlabTotalBytes; < 10 GiB uses 1x slabs for
        // >= 1.5 MiB classes (0 partial-slab tail waste) and <= 2 MiB slabs for <= 1 MiB classes.
        for (uint32_t c = 0; c < TextureCache::kSlabClasses; ++c) {
            const auto block = TextureCache::SlabBlockBytes(c);
            CHECK(TextureCache::EffectiveSlabBytes(c, 12ull << 30) == TextureCache::SlabTotalBytes(c),
                  "EffectiveSlabBytes must match SlabTotalBytes at high DM free (bin %u)", c);
            const auto tight = TextureCache::EffectiveSlabBytes(c, 4ull << 30);
            CHECK(tight % block == 0 && tight >= block && tight / block <= 128u,
                  "EffectiveSlabBytes tight geometry invalid (bin %u)", c);
            if (block >= 1536ull * 1024u) {
                CHECK(tight == block, "bin %u (>=1.5M) must use 1x exact-fit slab under pressure", c);
            } else {
                CHECK(tight <= 2ull * 1024 * 1024, "bin %u (<=1M) must cap slab at <= 2 MiB under pressure", c);
            }
        }
    }

    // 3. MemoryAccount scoreboard, untracked DM residual, and frame-held DmBudgetFigures + placed delta
    {
        using namespace platform;
        for (uint32_t i = 0; i < static_cast<uint32_t>(MemPool::Count); ++i) {
            MemoryAccount::SetPoolBytes(static_cast<MemPool>(i), 0ull);
        }
        StallWatchdog::TickCoarseClock(1000ull);
        const uint64_t kTotalDm = 8000ull * 1024 * 1024;
        const uint64_t kFreeDm = 2000ull * 1024 * 1024; // used = 6000 MiB
        MemoryAccount::SetBudgetOverrideMiB(0ull);
        MemoryAccount::SetPoolBytes(MemPool::GuestWarm, 3500ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::TexSlabsUsed, 900ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::TexSlabsFree, 100ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::RtArenasUsed, 256ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::FlexPack, 400ull * 1024 * 1024); // non-DM pool!
        MemoryAccount::OnDmStatsRefreshed(kTotalDm, kFreeDm, 512ull * 1024 * 1024);

        const MemoryScoreboardSnapshot snap = MemoryAccount::Snapshot(10ull);
        CHECK(snap.budget.valid, "DmBudgetFigures must be valid after OnDmStatsRefreshed");
        CHECK(snap.tracked_dm_bytes == (3500ull + 900ull + 100ull + 256ull) * 1024 * 1024,
              "tracked_dm_bytes must exclude non-DM FlexPack");
        CHECK(snap.untracked_dm_bytes == (6000ull - 4756ull) * 1024 * 1024,
              "untracked_dm_bytes residual mismatch");

        // Establish frame-10 hold window, then verify suballocating inside an existing slab
        // (TexSlabsFree -> TexSlabsUsed) adds ZERO fake Direct Memory usage!
        const DmBudgetFigures base_held = MemoryAccount::QueryDmBudget(10ull);
        const uint64_t u0 = base_held.usage_bytes;
        MemoryAccount::SetPoolBytes(MemPool::TexSlabsUsed, 964ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::TexSlabsFree, 36ull * 1024 * 1024);
        CHECK(MemoryAccount::QueryDmBudget(10ull).usage_bytes == u0,
              "Internal slab suballocation must not inflate held DM usage");

        // Adding 128 MiB of new placed DM within the same held frame window must advance usage_bytes immediately.
        MemoryAccount::AddPoolBytes(MemPool::TexDedicated, 128ull * 1024 * 1024);
        const DmBudgetFigures held = MemoryAccount::QueryDmBudget(10ull);
        CHECK(held.usage_bytes == u0 + 128ull * 1024 * 1024,
              "QueryDmBudget failed to fold intra-window placed DM delta");
        for (uint32_t i = 0; i < static_cast<uint32_t>(MemPool::Count); ++i) {
            MemoryAccount::SetPoolBytes(static_cast<MemPool>(i), 0ull);
        }
    }

    // 4. StallWatchdog thread-local slot + nested ScopedStallNote / ScopedSignalSafeStallNote
    {
        using namespace platform;
        StallWatchdog::SetCurrentThreadName("host-unit-test");
        StallWatchdog::TickCoarseClock(2500ull);
        const uint32_t base_active = StallWatchdog::ActiveWaitCount();
        {
            ScopedStallNote outer(StallWaitKind::VkFenceWait, 0x42ull);
            CHECK(StallWatchdog::ActiveWaitCount() == base_active + 1u, "Outer stall note not active");
            {
                ScopedSignalSafeStallNote inner(StallWaitKind::DmFallbackWait, 0x99ull);
                StallSlot* sl = StallWatchdog::TryGetInitializedThreadSlot();
                CHECK(sl != nullptr && sl->kind.load() == static_cast<uint32_t>(StallWaitKind::DmFallbackWait) &&
                          sl->depth.load() == 2u,
                      "Nested signal-safe stall note mismatch");
            }
            StallSlot* sl = StallWatchdog::TryGetInitializedThreadSlot();
            CHECK(sl != nullptr && sl->kind.load() == static_cast<uint32_t>(StallWaitKind::VkFenceWait) &&
                      sl->arg.load() == 0x42ull && sl->depth.load() == 1u,
                  "Outer stall note failed to restore after inner exit");
        }
        CHECK(StallWatchdog::ActiveWaitCount() == base_active, "Stall note leaked after scope exit");
    }

    // 5. Validate GPU indirect draw/dispatch governor SPIR-V 1.5 shader via SPIRV-Tools (Vulkan 1.3)
    {
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
        std::string spv_err;
        tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& pos, const char* msg) {
            spv_err += "line " + std::to_string(pos.index) + ": " + (msg ? msg : "") + "\n";
        });
        const bool ok = tools.Validate(gpu::kIndClampSpv, sizeof(gpu::kIndClampSpv) / sizeof(uint32_t));
        CHECK(ok, "kIndClampSpv failed Vulkan 1.3 SPIR-V validation: %s", spv_err.c_str());
    }
    std::printf("  PASS (Unified memory ledger, slabs, sparse reclaim, stall watchdog & governor SPIR-V verified)\n");
}

void TestShaderPrewarm() {
    using Cache = shader::SpirvPrewarm;
    char directory[] = "/tmp/mariachii-prewarm-XXXXXX";
    if (!mkdtemp(directory)) { CHECK(false, "temporary directory for prewarm"); return; }
    const auto file = std::string(directory) + "/order.idx";
    constexpr Cache::Location a{24, 16, 101}, b{64, 16, 102}, c{128, 16, 103};
    auto plan = std::make_unique<Cache>();
    for (auto loc : {a, b, c, b, a}) plan->Remember(loc);
    CHECK(plan->Observed() == 3 && plan->Save(file.c_str()), "deduplicated shader offsets");
    auto load = [&] {
        auto p = std::make_unique<Cache>();
        CHECK(p->Load(file.c_str()), "load shader access order");
        for (auto loc : {a, b, c}) p->Validate(loc, 132);
        return p;
    };
    auto loaded = load();
    size_t reads = 0;
    auto read = [&](Cache::Location loc, std::vector<uint8_t>& out, size_t limit) {
        ++reads;
        if (loc.payload_bytes > limit) return false;
        out.resize(loc.payload_bytes, static_cast<uint8_t>(loc.checksum));
        return true;
    };
    loaded->Fill(read);
    CHECK(reads == 2 && loaded->Prepared() == 2, "never read past committed end");
    std::vector<uint8_t> bytes;
    CHECK(!loaded->Take(c, bytes) && !loaded->Take({24, 16, 777}, bytes) &&
          !loaded->Take({24, 15, 101}, bytes), "match complete record identity");
    CHECK(loaded->Take(a, bytes) && bytes.size() == 16 && bytes[0] == 101 &&
          !loaded->Take(a, bytes), "payload consumed exactly once");
    loaded = load();
    loaded->Fill(read, 16);
    CHECK(loaded->Prepared() == 1 && !loaded->Take(b, bytes), "respect bounded cache budget");
    loaded = load();
    size_t waits = 0;
    loaded->Follow(read, [&] {
        ++waits;
        return waits == 1 && loaded->Take(a, bytes) && bytes.size() == 16 && bytes[0] == 101;
    }, 16);
    CHECK(waits == 1 && loaded->Prepared() == 2 && loaded->Take(b, bytes) &&
          bytes.size() == 16 && bytes[0] == 102, "reuse only released prefetch bytes");
    loaded = load();
    std::atomic<unsigned> stage{0};
    std::thread worker([&] {
        loaded->Fill([&](Cache::Location loc, std::vector<uint8_t>& out, size_t limit) {
            stage.store(1);
            while (stage.load() == 1) std::this_thread::yield();
            return read(loc, out, limit);
        });
    });
    while (!stage.load()) std::this_thread::yield();
    CHECK(!loaded->Take(a, bytes), "foreground never waits for in-flight prefetch");
    loaded->Stop();
    stage.store(2);
    worker.join();
    CHECK(!loaded->Take(a, bytes) && !loaded->Prepared(), "no late publication after foreground miss");
    CHECK(!truncate(file.c_str(), 19) && !std::make_unique<Cache>()->Load(file.c_str()),
          "truncated offset list ignored");
    unlink(file.c_str());
    rmdir(directory);
}

void TestPendingRecords() {
    shader::PendingRecords<7, 4> log;
    uint8_t input[28]{}, output[28]{};
    for (unsigned i = 0; i < 28; ++i) input[i] = static_cast<uint8_t>(i + 1);
    CHECK(log.Append(input, 3, input + 3, 3), "first shader");
    CHECK(log.Append(input + 6, 3, input + 9, 19), "split header and payload");
    CHECK(!log.Append(input, 1, input, 1) && log.size() == 28, "staging capacity");
    CHECK(!log.Read(27, output, 2) && !log.Read(SIZE_MAX, output, 2), "read bounds");
    CHECK(log.Read(9, output, 19) && !std::memcmp(input + 9, output, 19), "cross-chunk read");
    CHECK(!log.WriteTo([](const uint8_t*, size_t, size_t off) { return off < 7; }), "short write");
    CHECK(log.WriteTo([&](const uint8_t* src, size_t n, size_t off) {
        std::memcpy(output + off, src, n);
        return true;
    }) && !std::memcmp(input, output, 28), "retry ordered output");
    log.Clear();
    CHECK(log.empty() && log.Append(input, 4, input + 4, 1), "session reset");
}

void TestMeshBudget() {
    struct Item { uint32_t groups; bool is_indirect, is_task; size_t per_g; };
    const std::vector<Item> plan{{800, true, false, 4096}, {300, true, false, 8192},
                                 {80, false, false, 4096}, {256, true, true, 128}};
    constexpr size_t fixed = 400000, estimated = 800 * 4096 + 300 * 8192 + 256 * 128;
    for (size_t spare : {0u, 4095u, 256000u, 1000000u, 16000000u}) {
        auto v = plan;
        gpu::ExpandMeshLists(v, fixed, estimated, fixed + estimated + spare);
        CHECK(v[2].groups == 80 && v[3].groups == 256, "changed fixed or task allocation");
        CHECK(v[0].groups >= 800 && v[1].groups >= 300, "reduced an existing mesh reservation");
        CHECK((v[0].groups - 800) * 4096u + (v[1].groups - 300) * 8192u <= spare, "mesh budget exceeded");
        if (spare == 16000000u)
            CHECK(v[0].groups == 1024 && v[1].groups == 1024, "available capacity left unusable");
    }
}

void TestStorageSpan() {
    struct View {
        uint64_t guest_va;
        uint32_t size;
        bool gpu_written = true;
        uint64_t host_va[1]{1};
    };
    constexpr uint64_t base = 0x8000000000ull;
    struct Move { uint64_t old_hva; uint32_t old_sz; uint64_t new_hva; uint32_t new_sz; };
    std::vector<Move> moves{
        {base + 4092, 12, base + 8192, 16},
        {base + 8192, 16, base + 8192, 32},
        {base + 8200, 24, base + 16384, 24}
    };
    for (unsigned pass = 0; pass != 2; ++pass) {
        const gpu::StorageRelocations apply(moves);
        for (uint64_t off = 0; off <= 0x400000; off += (off < 0x8000 ? 1 : 253)) {
            uint64_t expected = base + off, actual = expected;
            uint32_t sz = 4, got = sz;
            for (const auto& m : moves) {
                if (expected < m.old_hva || expected >= m.old_hva + m.old_sz) continue;
                const uint64_t delta = expected - m.old_hva;
                expected = m.new_hva + delta;
                if (delta < m.new_sz) sz = std::max(sz, m.new_sz - static_cast<uint32_t>(delta));
            }
            apply(actual, got);
            CHECK(actual == expected && sz == got, "ordered storage relocation across page boundaries");
        }
        moves.push_back({base, 0x300000, base + 0x800000, 0x1000});
    }
    const std::vector<uint32_t> indices{99, 0, 1, 2, 3, 4, 5};
    std::vector<View> views{{base + 0x12000, 0x6000}, {base + 0xc000, 0x6000},
                            {base + 0x6000, 0x8000}, {base, 0x6000},
                            {base + 0x4000, 0x90000, false}, {base + 0x5000, 0x90000, true, {0}}};
    gpu::StorageSpan span{base, 0x10000};
    CHECK(span.Expand(indices, views) && span.bytes == 0x12000, "transitive storage span stops at adjacent view");
    views[1].size += 4;
    CHECK(span.Expand(indices, views) && span.bytes == 0x18000, "include whole intersecting tail");
    views[0].size = 0x80000;
    span.bytes = 0x10000;
    CHECK(!span.Expand(indices, views) && span.bytes == 0x10000, "untracked tail leaves plan unchanged");
    views[0] = {base - 4, 8};
    CHECK(!span.Expand(indices, views), "do not slide base past an owner");

    {
        struct Range {
            uint64_t gva, end, hva;
            uint32_t entry_idx;
            uint64_t prefix_max_end;
            bool operator==(const Range&) const = default;
        };
        using Index = std::vector<Range>;
        const Index initial{{10, 120, 1, 0, 120}, {16, 24, 2, 1, 120}, {24, 48, 3, 2, 120},
                            {64, 80, 4, 3, 120}, {112, 116, 5, 4, 120}, {300, 400, 6, 5, 400}};
        auto retired = [](uint32_t id) { return id == 2 || id == 3; };
        auto current = initial;
        const Range growth{16, 112, 50, 1, 0};
        CHECK(gpu::StorageSpan::ReplaceOwners(current, growth, 2, true, retired),
              "replace exact retired interval and retain adjacent owner");
        const Index after{{10, 120, 1, 0, 120}, {16, 112, 50, 1, 120},
                          {112, 116, 5, 4, 120}, {300, 400, 6, 5, 400}};
        CHECK(current == after, "outer writer preserves larger prefix maximum");
        current = initial;
        const Range fresh{20, 100, 60, 6, 0};
        CHECK(gpu::StorageSpan::ReplaceOwners(current, fresh, 2, false, retired) &&
              current.size() == 5 && current[2].entry_idx == 6 && current[3].entry_idx == 4,
              "new storage owner replaces a run of writers");
        current = initial;
        CHECK(!gpu::StorageSpan::ReplaceOwners(current, growth, 1, true, retired) && current == initial,
              "an intervening owner forces a full rebuild");
        CHECK(!gpu::StorageSpan::ReplaceOwners(current, growth, 2, true, [](auto i) { return i == 2; }) &&
              current == initial, "slot reuse cannot retire a live writer");
        CHECK(!gpu::StorageSpan::ReplaceOwners(current, Range{16, 70, 50, 1, 0}, 2, true, retired) &&
              current == initial, "reject a partially absorbed range without changing the index");
        CHECK(gpu::StorageSpan::ReplaceOwners(current, Range{9, 450, 80, 7, 0}, 6, false,
              [](auto) { return true; }) && current.size() == 1 && current.front().prefix_max_end == 450,
              "replace all previous writer ranges");
    }

    struct Owner { uint64_t gva, end, prefix_max_end; uint32_t entry_idx; };
    std::vector<Owner> owners;
    auto isolated = [&](uint64_t start, uint32_t size, uint32_t id, uint32_t old_size) {
        return gpu::StorageSpan{start, size}.IsolatedGrowthIndex(owners, id, old_size);
    };
    CHECK(isolated(base, 64, 1, 32) == owners.size(), "empty index");
    owners = {{base - 80, base, base, 3}, {base - 24, base - 16, base, 4},
              {base, base + 32, base + 32, 1}, {base + 64, base + 80, base + 80, 2}};
    CHECK(isolated(base, 64, 1, 32) == 2, "adjacent owners permit growth");
    CHECK(isolated(base, 65, 1, 32) == owners.size(), "tail overlaps following owner");
    CHECK(isolated(base, 64, 1, 16) == owners.size(), "stale owner size");
    CHECK(isolated(base, 64, 2, 32) == owners.size(), "wrong owner");
    CHECK(isolated(base + 64, 4096, 2, 16) == 3, "last owner");
    owners[1].prefix_max_end = owners[0].end = owners[0].prefix_max_end = base + 1;
    CHECK(isolated(base, 64, 1, 32) == owners.size(), "earlier owner extends past predecessor");
    // Compare with a full scan, including duplicate starts, gaps and nested ranges.
    uint32_t seed = 7;
    auto random_word = [&]() { return seed = seed * 1664525u + 1013904223u; };
    for (unsigned trial = 0; trial < 1000; ++trial) {
        owners.clear();
        uint64_t start = base, prefix = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            start += random_word() >> 25;
            const uint64_t end = start + 1 + (random_word() >> 26);
            prefix = std::max(prefix, end);
            owners.push_back({start, end, prefix, i});
        }
        for (const auto& r : owners) {
            const uint32_t size = static_cast<uint32_t>(r.end - r.gva);
            const uint32_t next = size + 1 + (random_word() >> 26);
            size_t expected = r.entry_idx;
            for (const auto& other : owners) {
                if (other.entry_idx != r.entry_idx && other.gva < r.gva + next && other.end > r.gva)
                    expected = owners.size();
            }
            CHECK(isolated(r.gva, next, r.entry_idx, size) == expected, "isolated owner scan mismatch");
        }
    }
}

void TestBatch07Invariants() {
    std::printf("[TEST] TIC swizzle, vertex key, 2-bit GPU readback dirty pages, sparse history...\n");
    using namespace mariachii::gpu;

    // 1. Live surface TIC swizzle normalization, default detection & VkComponentMapping
    const uint32_t rgba_id = (2u << 0) | (3u << 3) | (4u << 6) | (5u << 9);
    const uint32_t bgra_id = (4u << 0) | (3u << 3) | (2u << 6) | (5u << 9);
    const uint32_t rrr1_int = (2u << 0) | (2u << 3) | (2u << 6) | (6u << 9);
    const uint32_t rrr1_flt = (2u << 0) | (2u << 3) | (2u << 6) | (7u << 9);
    CHECK(tegra::NormalizeTicSwizzleForFormat(rgba_id, VK_FORMAT_R8G8B8A8_UNORM, false) == rgba_id,
          "RGBA identity swizzle changed");
    CHECK(tegra::IsDefaultTicSwizzle(rgba_id, VK_FORMAT_R8G8B8A8_UNORM, false),
          "RGBA identity should be default");
    // BGRA swaps R<->B so TIC (B,G,R,A) normalizes back to identity (R,G,B,A)
    const uint32_t bgra_norm = tegra::NormalizeTicSwizzleForFormat(bgra_id, VK_FORMAT_B8G8R8A8_UNORM, false);
    CHECK(bgra_norm == rgba_id && tegra::IsDefaultTicSwizzle(bgra_norm, VK_FORMAT_B8G8R8A8_UNORM, false),
          "BGRA swap normalization failed");
    // Non-default R-broadcast swizzle (e.g. R8 font mask sampled as (1,1,1,R) or (R,R,R,1))
    const uint32_t n_int = tegra::NormalizeTicSwizzleForFormat(rrr1_int, VK_FORMAT_R8_UNORM, false);
    const uint32_t n_flt = tegra::NormalizeTicSwizzleForFormat(rrr1_flt, VK_FORMAT_R8_UNORM, false);
    CHECK(n_int == n_flt && !tegra::IsDefaultTicSwizzle(n_int, VK_FORMAT_R8_UNORM, false),
          "OneInt/OneFloat canonicalization or RRR1 non-default detection failed");
    const VkComponentMapping cm = tegra::MapTicSwizzle(n_int);
    CHECK(cm.r == VK_COMPONENT_SWIZZLE_R && cm.g == VK_COMPONENT_SWIZZLE_R &&
              cm.b == VK_COMPONENT_SWIZZLE_R && cm.a == VK_COMPONENT_SWIZZLE_ONE,
          "MapTicSwizzle(RRR1) mismatch");
    // S8Z24 depth (0x28): G maps to Vulkan depth R
    const uint32_t g001 = (3u << 0) | (0u << 3) | (0u << 6) | (7u << 9);
    const uint32_t s8z24_norm = tegra::NormalizeTicSwizzleForFormat(g001, VK_FORMAT_D32_SFLOAT_S8_UINT, true, 0x28u, false);
    CHECK(tegra::IsDefaultTicSwizzle(s8z24_norm, VK_FORMAT_D32_SFLOAT_S8_UINT, true),
          "S8Z24 G->R depth normalization failed");
    // B10G11R11 with alpha=OneFloat is default
    const uint32_t rgb1 = (2u << 0) | (3u << 3) | (4u << 6) | (7u << 9);
    CHECK(tegra::IsDefaultTicSwizzle(rgb1, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false),
          "B10G11R11 RGB1 should be default");

    // 2. PackVtxAttribTypeKey bit-shift equivalence across all 8 Maxwell types & disabled/const bits (0..31)
    static constexpr uint8_t kExpectedVtxCls[8] = {0u, 0u, 0u, 1u, 2u, 3u, 4u, 0u};
    uint32_t regs[32]{};
    uint64_t expected_key = 0ull;
    for (uint32_t a = 0; a < 16u; ++a) {
        const uint32_t t = a & 7u;
        const bool is_const = (a == 11u);
        const bool is_zero = (a == 12u);
        regs[a] = is_zero ? 0u : ((t << 27) | (is_const ? 0x40u : 0u) | 0x100u);
        if (!is_zero && !is_const) {
            expected_key |= (static_cast<uint64_t>(kExpectedVtxCls[t]) << (a * 3u));
        }
    }
    CHECK(tegra::PackVtxAttribTypeKey(regs) == expected_key, "PackVtxAttribTypeKey mismatch");
    // Attribute 16 (UInt, non-constant) must perturb the 32-attribute key and compute ZeroStrideStreamBytes cleanly.
    regs[16] = (4u << 27) | (0x12u << 21) | (32u << 7) | 1u;
    CHECK(tegra::PackVtxAttribTypeKey(regs) != expected_key, "PackVtxAttribTypeKey must include attribs 16..31");
    CHECK(tegra::ZeroStrideStreamBytes(regs, 1u) == 48u, "ZeroStrideStreamBytes must cover offset+16 rounded up");
    CHECK(tegra::ZeroStrideStreamBytes(regs, 7u) == 16u, "ZeroStrideStreamBytes unused stream min 16B");

    // 3. 2-bit GPU-readback dirty page isolation (bit 2 vs CPU bit 0)
    std::vector<uint8_t> dpages(cpu::kDirtyPageEntries, 0u);
    const uint64_t va_rb = 0x12340000ull;
    const uint64_t va_cpu = 0x12350000ull;
    cpu::MarkGuestGpuReadbackPages(dpages.data(), va_rb, 32768u);
    const uint64_t p_rb0 = (va_rb >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
    const uint64_t p_rb1 = ((va_rb + 16384u) >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
    CHECK(dpages[p_rb0] == cpu::kDirtyPageGpuReadbackBit &&
              dpages[p_rb1] == cpu::kDirtyPageGpuReadbackBit,
          "GPU readback must set only bit 2");
    CHECK((dpages[p_rb0] & 3u) == 0u, "GPU readback must not set CPU dirty bits");
    // Prior CPU write must be preserved when GPU readback ORs bit 2 on the same page
    cpu::MarkGuestDirtyPages(dpages.data(), va_cpu, 16384u);
    cpu::MarkGuestGpuReadbackPages(dpages.data(), va_cpu, 16384u);
    const uint64_t p_cpu = (va_cpu >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
    CHECK(dpages[p_cpu] == (cpu::kDirtyPageCpuBit | cpu::kDirtyPageGpuReadbackBit),
          "GPU readback clobbered prior CPU dirty bit");

    // 4. True-extent sparse ImageHistory min_res_mip encoding & chunk filtering
    ImageHistory ih{};
    ih.kind = ImageHistory::Texture;
    ih.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ih.format = VK_FORMAT_BC3_UNORM_BLOCK;
    ih.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    ih.width = 8192u;
    ih.height = 8192u;
    ih.depth = 1u;
    ih.layers = 68u;
    ih.mips = 12u;
    ih.tex_type = 0u;
    ih.flags = (3u << 8); // min_res_mip = 3
    ih.mip_written_mask = 0xFF8u;
    CHECK(TextureHistoryMinMip(ih) == 3u, "TextureHistoryMinMip decode mismatch");
    CHECK(ValidateTextureHistoryShape(ih), "Valid sparse TextureHistory rejected");
    ih.mip = 2u;
    CHECK(!HasTextureHistoryChunk(ih, nullptr), "Unbacked mip < min_res_mip must be skipped");
    ih.mip = 3u;
    CHECK(HasTextureHistoryChunk(ih, nullptr), "Backed mip >= min_res_mip must be included");
    ih.flags = (12u << 8); // invalid: min_res_mip >= mips
    CHECK(!ValidateTextureHistoryShape(ih), "Invalid min_res_mip >= mips accepted");

    // 5. PackStencilOp fast-path equivalence across all GL & D3D opcodes
    CHECK(tegra::PackStencilOp(0x1E00u) == 0u && tegra::PackStencilOp(1u) == 0u, "StencilOp KEEP");
    CHECK(tegra::PackStencilOp(0u) == 1u && tegra::PackStencilOp(2u) == 1u, "StencilOp ZERO");
    CHECK(tegra::PackStencilOp(0x1E01u) == 2u && tegra::PackStencilOp(3u) == 2u, "StencilOp REPLACE");
    CHECK(tegra::PackStencilOp(0x1E02u) == 3u && tegra::PackStencilOp(4u) == 3u, "StencilOp INC_CLAMP");
    CHECK(tegra::PackStencilOp(0x1E03u) == 4u && tegra::PackStencilOp(5u) == 4u, "StencilOp DEC_CLAMP");
    CHECK(tegra::PackStencilOp(0x150Au) == 5u && tegra::PackStencilOp(6u) == 5u, "StencilOp INVERT");
    CHECK(tegra::PackStencilOp(0x8507u) == 6u && tegra::PackStencilOp(7u) == 6u, "StencilOp INC_WRAP");
    CHECK(tegra::PackStencilOp(0x8508u) == 7u && tegra::PackStencilOp(8u) == 7u, "StencilOp DEC_WRAP");
    std::printf("  PASS\n");
}

void TestPackRtBlendAndTexelBufferTic() {
    std::printf("[TEST] PackRtBlend separate_alpha & DecodeTexelBufferTic...\n");
    using namespace mariachii::gpu;

    // 1. Separate alpha factors must be honored even when separate_alpha=0 (NVN IBLEND(r) +4 updates)
    // Color: ZERO * SRC + ONE * DST; Alpha: ZERO * SRC + ZERO * DST
    const uint32_t packed = tegra::PackRtBlend(true, 0u, 1u, 1u, 2u, 1u, 1u, 1u);
    VkPipelineColorBlendAttachmentState st{};
    tegra::UnpackRtBlend(packed, st);
    CHECK(st.blendEnable == VK_TRUE, "blend enabled");
    CHECK(st.srcColorBlendFactor == VK_BLEND_FACTOR_ZERO, "color src ZERO");
    CHECK(st.dstColorBlendFactor == VK_BLEND_FACTOR_ONE, "color dst ONE");
    CHECK(st.srcAlphaBlendFactor == VK_BLEND_FACTOR_ZERO, "alpha src ZERO");
    CHECK(st.dstAlphaBlendFactor == VK_BLEND_FACTOR_ZERO, "alpha dst ZERO (not copied from color dst ONE)");

    // 2. Legacy zeroed alpha args with separate_alpha=0 fall back to color factors
    const uint32_t legacy = tegra::PackRtBlend(true, 0u, 1u, 5u, 6u, 0u, 0u, 0u);
    tegra::UnpackRtBlend(legacy, st);
    CHECK(st.srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA, "legacy color src SRC_ALPHA");
    CHECK(st.dstColorBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, "legacy color dst 1-SRC_ALPHA");
    CHECK(st.srcAlphaBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA, "legacy alpha src follows color");
    CHECK(st.dstAlphaBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, "legacy alpha dst follows color");

    // 3. OneDBuffer TIC (hdr_ver == 0) 32-bit element width = ((tic[3] & 0xFFFF) << 16) | (tic[4] & 0xFFFF) + 1
    // R32_UINT (fmt=0x0f, comp_type=4), 1,016,320 elements (high16=15, low16=33279 -> 15*65536 + 33279 + 1 = 1016320)
    // and non-16B-aligned address (0x1330665284)
    uint32_t tic[8]{};
    tic[0] = 0x0Fu | (4u << 7);
    tic[1] = 0x30665284u;
    tic[2] = 0x00000013u; // hdr_ver = 0 (OneDBuffer), addr_hi = 0x13
    tic[3] = 15u;
    tic[4] = 33279u;
    const TexelBufferInfo tb = DecodeTexelBufferTic(tic, 0u, false);
    CHECK(tb.gva == 0x1330665284ull, "OneDBuffer exact 4B alignment preserved");
    CHECK(tb.elems == 1016320u, "OneDBuffer 32-bit width decoded");
    CHECK(tb.vk_fmt == VK_FORMAT_R32_SFLOAT, "OneDBuffer sampled R32_UINT remapped to R32_SFLOAT for F32 OpTypeImage");
    CHECK(tb.bpp == 4u, "OneDBuffer R32_SFLOAT bpp=4");
    CHECK(tb.byte_size == 4065280u, "OneDBuffer byte_size=elems*4");
    const TexelBufferInfo tb_st = DecodeTexelBufferTic(tic, 0u, true);
    CHECK(tb_st.vk_fmt == VK_FORMAT_R32_UINT && tb_st.bpp == 4u, "OneDBuffer storage R32_UINT preserved");
    CHECK(ClampTexelBufferRange(8388608u, tb.byte_size, tb.bpp) == 4065280u, "Clamp to exact byte_size");
    CHECK(ClampTexelBufferRange(1027u, tb.byte_size, tb.bpp) == 1024u, "Clamp rounds down to bpp");

    // 4. RGBA32_FLOAT OneDBuffer (fmt=0x01, comp_type=7) -> 16 bpp
    uint32_t tic_f[8]{};
    tic_f[0] = 0x01u | (7u << 7);
    tic_f[1] = 0x2f2928e0u;
    tic_f[2] = 0x00000013u;
    tic_f[3] = 0u;
    tic_f[4] = 1023u; // 1024 elems
    const TexelBufferInfo tbf = DecodeTexelBufferTic(tic_f, 0u, false);
    CHECK(tbf.elems == 1024u && tbf.vk_fmt == VK_FORMAT_R32G32B32A32_SFLOAT && tbf.bpp == 16u &&
              tbf.byte_size == 16384u,
          "OneDBuffer RGBA32F decoded");

    // 5. Sampled integer binding preserves native integer VkFormat (R32_UINT, R32G32B32A32_UINT, R16G16B16A16_UINT).
    const TexelBufferInfo tb_int = DecodeTexelBufferTic(tic, 0u, false, true);
    CHECK(tb_int.vk_fmt == VK_FORMAT_R32_UINT && tb_int.bpp == 4u &&
              tb_int.elems == 1016320u && tb_int.byte_size == 4065280u,
          "OneDBuffer sampled integer R32_UINT preserved");

    uint32_t tic_u4[8]{};
    tic_u4[0] = 0x01u | (4u << 7); // R32G32B32A32_UINT
    tic_u4[1] = 0x2f2928e0u;
    tic_u4[2] = 0x00000013u;
    tic_u4[3] = 0u;
    tic_u4[4] = 511u; // 512 elems
    const TexelBufferInfo tbu4_f = DecodeTexelBufferTic(tic_u4, 0u, false, false);
    const TexelBufferInfo tbu4_i = DecodeTexelBufferTic(tic_u4, 0u, false, true);
    CHECK(tbu4_f.vk_fmt == VK_FORMAT_R32G32B32A32_SFLOAT && tbu4_f.bpp == 16u && tbu4_f.byte_size == 8192u,
          "OneDBuffer sampled non-integer RGBA32_UINT remapped to RGBA32_SFLOAT");
    CHECK(tbu4_i.vk_fmt == VK_FORMAT_R32G32B32A32_UINT && tbu4_i.bpp == 16u && tbu4_i.byte_size == 8192u,
          "OneDBuffer sampled integer RGBA32_UINT preserved");

    // 6. R16G16B16A16_UINT vs normalized R16G16B16A16_UNORM (8 bpp, exact elems & byte_size).
    uint32_t tic_r16u[8]{};
    tic_r16u[0] = 0x03u | (4u << 7); // R16G16B16A16_UINT
    tic_r16u[1] = 0x40001008u;
    tic_r16u[2] = 0x00000012u; // hdr_ver = 0
    tic_r16u[3] = 1u;          // high16 = 1 -> 65536 + 100 = 65636 elems
    tic_r16u[4] = 99u;
    const TexelBufferInfo tb_r16u_i = DecodeTexelBufferTic(tic_r16u, 0u, false, true);
    const TexelBufferInfo tb_r16u_f = DecodeTexelBufferTic(tic_r16u, 0u, false, false);
    CHECK(tb_r16u_i.vk_fmt == VK_FORMAT_R16G16B16A16_UINT && tb_r16u_i.bpp == 8u &&
              tb_r16u_i.elems == 65636u && tb_r16u_i.byte_size == 65636u * 8u,
          "OneDBuffer R16G16B16A16_UINT integer binding decoded");
    CHECK(tb_r16u_f.vk_fmt == VK_FORMAT_R16G16B16A16_UINT && tb_r16u_f.bpp == 8u &&
              tb_r16u_f.byte_size == 65636u * 8u,
          "OneDBuffer R16G16B16A16_UINT preserved (non-32b int format)");

    uint32_t tic_r16n[8]{};
    tic_r16n[0] = 0x03u | (2u << 7); // R16G16B16A16_UNORM (normalized)
    tic_r16n[1] = 0x40001008u;
    tic_r16n[2] = (2u << 21) | 0x00000012u; // hdr_ver != 0: ignores tic[3]
    tic_r16n[3] = 0x55AAu;
    tic_r16n[4] = 255u; // 256 elems
    const TexelBufferInfo tb_r16n = DecodeTexelBufferTic(tic_r16n, 0u, false, false);
    CHECK(tb_r16n.vk_fmt == VK_FORMAT_R16G16B16A16_UNORM && tb_r16n.bpp == 8u &&
              tb_r16n.elems == 256u && tb_r16n.byte_size == 2048u,
          "Non-OneDBuffer R16G16B16A16_UNORM uses 16-bit width");
    std::printf("  PASS\n");
}

void TestTextureBufferTrackCachedAndIsInteger() {
    std::printf("[TEST] TextureBufferDescriptor::is_integer & TrackCached(BitwiseOr32) via native SM86...\n");
    struct Instruction { uint32_t words[4]; };
    auto make_ldc32 = [](uint32_t dst, uint32_t offset) -> Instruction {
        return Instruction{{
            0x7b82u | ((dst & 0xFFu) << 16) | (255u << 24),
            ((offset & 0xFFFFu) << 6),
            (4u << 9),
            0u,
        }};
    };
    // LOP3.LUT (0x212) Form=1, lut=0xFC (a | b, also handled by native TIC|TSC pairing)
    auto make_or = [](uint32_t dst, uint32_t ra, uint32_t rb) -> Instruction {
        return Instruction{{
            0x7212u | ((dst & 0xFFu) << 16) | ((ra & 0xFFu) << 24),
            rb & 0xFFu,
            0xFFu | (0xFCu << 8) | (7u << 17) | (7u << 23),
            0u,
        }};
    };
    // TLD.LZ.1D (0x367 Form=1): shape=0, lod=1(bits 87..89 -> bits 23..25 of w2),
    // mask=1(bits 72..75 -> bit 8 of w2), spar=7(bits 81..83 -> bits 17..19 of w2), A=coord(RZ=255), B=handle_reg
    auto make_tld_buf = [](uint32_t dst, uint32_t handle_reg) -> Instruction {
        return Instruction{{
            0x7367u | ((dst & 0xFFu) << 16) | (255u << 24),
            handle_reg & 0xFFu,
            (1u << 8) | (7u << 17) | (1u << 23),
            0u,
        }};
    };
    constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};

    std::vector<uint8_t> tic_pool(64u * 32u, 0u);
    auto set_tic = [&](uint32_t idx, uint32_t comp_type, uint32_t tex_type) {
        uint32_t w0 = comp_type << 7;
        uint32_t w4 = tex_type << 23;
        std::memcpy(tic_pool.data() + idx * 32u + 0u, &w0, 4);
        std::memcpy(tic_pool.data() + idx * 32u + 16u, &w4, 4);
    };
    set_tic(0x10u, 4u /* U32 */, 6u /* Buffer */);
    set_tic(0x11u, 0u /* F32 */, 6u /* Buffer */);

    uint32_t cbuf0[32]{};
    cbuf0[0x20u / 4u] = 0x10u;
    cbuf0[0x24u / 4u] = 3u << 20;
    cbuf0[0x30u / 4u] = 0x11u;
    cbuf0[0x34u / 4u] = 3u << 20;

    constexpr Instruction kLdcOut{{0x000a7b82u | (255u << 24), (0x40u << 6), (5u << 9), 0u}};
    constexpr Instruction kStgOut4{{0x00007986u | (10u << 24), 4u, (4u << 9), 0u}};
    constexpr Instruction kStgOut5{{0x00007986u | (10u << 24), 5u, (4u << 9), 0u}};
    constexpr Instruction kStgOut6{{0x00007986u | (10u << 24), 6u, (4u << 9), 0u}};

    const Instruction prog[] = {
        make_ldc32(0u, 0x20u),
        make_ldc32(1u, 0x24u),
        make_or(0u, 0u, 1u),
        make_tld_buf(4u, 0u),
        make_ldc32(2u, 0x30u),
        make_ldc32(3u, 0x34u),
        make_or(2u, 2u, 3u),
        make_tld_buf(5u, 2u),
        make_tld_buf(6u, 0u), // duplicate combined handle cb0[0x20] | cb0[0x24]
        kLdcOut,
        kStgOut4,
        kStgOut5,
        kStgOut6,
        kExit,
    };

    shader::ShaderEnvContext env{};
    env.workgroup_size[0] = 32u;
    env.tic_pool_ptr = tic_pool.data();
    env.cbuf_ptrs[0][0] = reinterpret_cast<const uint8_t*>(cbuf0);
    env.cbuf_sizes[0][0] = sizeof(cbuf0);
    const shader::ProgramView view{
        reinterpret_cast<const uint8_t*>(prog), sizeof(prog),
        0x10000000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
    };
    const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
    CHECK(out.ok, "TBUF native compile failed: %s", out.error);
    if (out.ok) {
        std::string serr;
        CHECK(ValidateSpirv(out.spirv, &serr), "TBUF SPIR-V invalid: %s", serr.c_str());
    }

    std::vector<const shader::DescriptorBindingSpec*> tbufs;
    for (const auto& b : out.bindings) {
        if (b.type == 4u) tbufs.push_back(&b);
    }
    CHECK(tbufs.size() == 2u, "expected 2 deduplicated texture buffer descriptors, got %zu", tbufs.size());
    if (tbufs.size() == 2u) {
        CHECK(tbufs[0]->has_secondary && tbufs[0]->cbuf_index == 0u && tbufs[0]->cbuf_offset == 0x20u &&
                  tbufs[0]->sec_cbuf_index == 0u && tbufs[0]->sec_cbuf_offset == 0x24u &&
                  tbufs[0]->tex_type == 1u,
              "combined BitwiseOr32 integer TBUF descriptor fields mismatch (tex_type=%u)", tbufs[0]->tex_type);
        CHECK(tbufs[1]->has_secondary && tbufs[1]->cbuf_index == 0u && tbufs[1]->cbuf_offset == 0x30u &&
                  tbufs[1]->sec_cbuf_index == 0u && tbufs[1]->sec_cbuf_offset == 0x34u &&
                  tbufs[1]->tex_type == 0u,
              "combined BitwiseOr32 non-integer TBUF descriptor fields mismatch (tex_type=%u)", tbufs[1]->tex_type);
    }
    std::printf("  PASS\n");
}

void TestDynamicBindlessCbufArray() {
    std::printf("[TEST] Dynamic Ampere bindless cbuf array (c17[0x540 + dyn] + SHF.L 49-bit VA)...\n");
    struct Instruction { uint32_t words[4]; };
    constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
    // S2R R0, SR_TID.X (0x21)
    constexpr Instruction kS2rTid{{0x00007919u, 0u, 0x2100u, 0u}};
    // LOP3.LUT R0, R0, 0x30, RZ, 0xC0 -> R0 & 0x30
    constexpr Instruction kMask4{{0x00007812u, 0x30u, 0xFFu | (0xC0u << 8) | (7u << 17) | (7u << 23), 0u}};
    // SHF.R.U32.HI R0, RZ, 4, R0 -> OpShiftRightLogical(R0, 4) -> {0, 1, 2, 3}
    // (C=0, mode=3 U32, right=bit 12, high=bit 16)
    constexpr Instruction kShr4{{0xff007819u, 4u, 0x00u | (3u << 9) | (1u << 12) | (1u << 16), 0u}};
    // SHF.L.U32 R0, R0, 3, RZ -> {0, 8, 16, 24}
    constexpr Instruction kShl3{{0x00007819u, 3u, 0xffu | (3u << 9), 0u}};
    // LDC.64 R2, c[17][R0 + 0x540] (0xb82, A=0, off=0x540, bank=17, kind=5)
    constexpr Instruction kLdc64Dyn{{0x00027b82u, (0x540u << 6) | (17u << 22), (5u << 9), 0u}};
    // SHF.L.U32 R2, R2, 4, RZ (0x819, dst=2, A=2, imm=4, C=255, mode=3(U32), right=0, high=0)
    constexpr Instruction kShfL4{{0x02027819u, 4u, 0xffu | (3u << 9), 0u}};
    // LDG.E.128 R4, [R2 + 0x10] (0x981, dst=4, A=2, off=0x10, kind=6 -> bits73..75=6)
    constexpr Instruction kLdg128{{0x02047981u, (0x10u << 8), (6u << 9), 0u}};
    constexpr Instruction kLdcOut{{0x000a7b82u | (255u << 24), (0x40u << 6), (5u << 9), 0u}};
    constexpr Instruction kStgOut{{0x00007986u | (10u << 24), 4u, (4u << 9), 0u}};

    const Instruction prog[] = {kS2rTid, kMask4, kShr4, kShl3, kLdc64Dyn, kShfL4, kLdg128, kLdcOut, kStgOut, kExit};
    shader::ShaderEnvContext env{};
    env.workgroup_size[0] = 32u;
    const shader::ProgramView view{
        reinterpret_cast<const uint8_t*>(prog), sizeof(prog),
        0x10000000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
    };
    const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
    CHECK(out.ok, "Dynamic bindless cbuf array compile failed: %s", out.error);
    if (out.ok) {
        std::string serr;
        CHECK(ValidateSpirv(out.spirv, &serr), "Dynamic bindless cbuf array SPIR-V invalid: %s", serr.c_str());
    }

    std::vector<shader::DescriptorBindingSpec> ssbos;
    for (const auto& b : out.bindings) {
        if (shader::IsBindlessCbufBinding(b)) ssbos.push_back(b);
    }
    CHECK(ssbos.size() >= 4u, "Expected >= 4 bindless cbuf array SSBO descriptors, got %zu", ssbos.size());
    bool found[4]{};
    for (const auto& d : ssbos) {
        CHECK(shader::IsBindlessCbufBinding(d) && d.cbuf_index == 17u,
              "Expected bindless cbuf descriptor in bank 17, got ind=0x%x bank=%u off=0x%x",
              d.indirect_offset, d.cbuf_index, d.cbuf_offset);
        for (uint32_t k = 0; k < 4u; ++k) {
            if (d.cbuf_index == 17u && d.cbuf_offset == 0x540u + k * 8u) found[k] = true;
        }
    }
    CHECK(found[0] && found[1] && found[2] && found[3],
          "Missing dynamic bindless cbuf slots 0x540..0x558 (%d,%d,%d,%d)",
          found[0], found[1], found[2], found[3]);
    std::printf("  PASS (%zu dynamic bindless slots tracked)\n", ssbos.size());
}

void TestBindlessDemand() {
    // A register is reused on a different control path. The two paths
    // reconverge before an access guarded by the original condition.
    const std::string source = R"(
OpCapability Shader
OpCapability SampledImageArrayDynamicIndexing
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %ssbo %heap %face
OpExecutionMode %main OriginUpperLeft
OpDecorate %heap DescriptorSet 2
OpDecorate %heap Binding 0
OpDecorate %ssbo DescriptorSet 1
OpDecorate %ssbo Binding 6
OpDecorate %arr ArrayStride 4
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %face BuiltIn FrontFacing
%void = OpTypeVoid
%fn = OpTypeFunction %void
%u = OpTypeInt 32 0
%bool = OpTypeBool
%f = OpTypeFloat 32
%zero = OpConstant %u 0
%other = OpConstant %u 107
%limit = OpConstant %u 65536
%mask = OpConstant %u 1048575
%img = OpTypeImage %f 2D 0 0 0 1 Unknown
%table = OpTypeArray %img %limit
%heapPtr = OpTypePointer UniformConstant %table
%imgPtr = OpTypePointer UniformConstant %img
%arr = OpTypeRuntimeArray %u
%block = OpTypeStruct %arr
%bufPtr = OpTypePointer StorageBuffer %block
%itemPtr = OpTypePointer StorageBuffer %u
%boolPtr = OpTypePointer Input %bool
%face = OpVariable %boolPtr Input
%ssbo = OpVariable %bufPtr StorageBuffer
%heap = OpVariable %heapPtr UniformConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%cond = OpLoad %bool %face
OpSelectionMerge %merge None
OpBranchConditional %cond %left %right
%left = OpLabel
%p = OpAccessChain %itemPtr %ssbo %zero %zero
%handle = OpLoad %u %p
OpBranch %merge
%right = OpLabel
%unknown = OpIAdd %u %other %other
OpBranch %merge
%merge = OpLabel
%value = OpPhi %u %handle %left %unknown %right
%flip = OpLogicalNot %bool %cond
OpSelectionMerge %end None
OpBranchConditional %cond %use %end
%use = OpLabel
%low = OpBitwiseAnd %u %value %mask
%valid = OpULessThan %bool %low %limit
%tic = OpSelect %u %valid %low %zero
%slot = OpAccessChain %imgPtr %heap %tic
%image = OpLoad %img %slot
OpBranch %end
%end = OpLabel
OpReturn
OpFunctionEnd
)";
    std::vector<shader::DescriptorBindingSpec> bindings(3);
    auto& b = bindings[2];
    b.binding = 6; b.type = 1; b.stage_mask = 2;
    auto assemble = [](const std::string& body) {
        std::vector<uint32_t> spv;
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
        CHECK(tools.Assemble(body, &spv), "demand test assembly");
        std::string errors;
        CHECK(ValidateSpirv(spv, &errors), "demand test validation %s", errors.c_str());
        return spv;
    };
    const auto good = assemble(source);
    const auto plan = shader::AnalyzeTicAccess(good, bindings, 2, 1);
    CHECK(plan.complete && plan.count == 1 && plan.sources[0] == 2, "guarded storage source");
    auto direct = source;
    direct.replace(direct.find("%p = OpAccessChain"), direct.find("OpBranch %merge") -
                   direct.find("%p = OpAccessChain"), "");
    std::string prefix = "%p = OpAccessChain %itemPtr %ssbo %zero %zero\n%handle = OpLoad %u %p\n";
    std::string tail;
    for (unsigned i = 0; i < 18; ++i) {
        auto id = std::to_string(i);
        prefix += "%test" + id + " = OpLoad %bool %face\n";
        tail += "OpSelectionMerge %stop" + id + " None\nOpBranchConditional %test" + id +
                " %work" + id + " %stop" + id + "\n%work" + id +
                " = OpLabel\nOpBranch %stop" + id + "\n%stop" + id + " = OpLabel\n";
    }
    direct.insert(direct.find("%cond ="), prefix);
    direct.insert(direct.find("OpReturn"), tail);
    direct.replace(direct.find("%value %mask"), 6, "%handle");
    const auto direct_plan = shader::AnalyzeTicAccess(assemble(direct), bindings, 2, 1);
    CHECK(direct_plan.complete && direct_plan.count == 1 && direct_plan.sources[0] == 2,
          "direct storage provenance is independent of unrelated control flow");
    auto broadcast = direct;
    broadcast.insert(broadcast.find("OpMemoryModel"),
        "OpCapability GroupNonUniform\nOpCapability GroupNonUniformBallot\n");
    broadcast.insert(broadcast.find("%main ="), "%sub = OpConstant %u 3\n");
    broadcast.insert(broadcast.find("%cond ="),
        "%shared = OpGroupNonUniformBroadcastFirst %u %sub %handle\n"
        "OpSelectionMerge %done None\nOpSwitch %handle %done 4 %arm\n"
        "%arm = OpLabel\nOpBranch %done\n%done = OpLabel\n");
    broadcast.replace(broadcast.find("%handle %mask"), 7, "%shared");
    const auto bcast = assemble(broadcast);
    const auto read_only = shader::AnalyzeTicAccess(bcast, bindings, 2, 1);
    CHECK(read_only.complete && read_only.count == 1 && read_only.sources[0] == 2,
          "broadcast from read-only storage across a switch");
    bindings[2].is_written = true;
    CHECK(!shader::AnalyzeTicAccess(bcast, bindings, 2, 1).complete,
          "a broadcast cannot make a writable handle safe");
    bindings[2].is_written = false;
    broadcast.replace(broadcast.find("%shared %mask"), 7, "%value");
    CHECK(!shader::AnalyzeTicAccess(assemble(broadcast), bindings, 2, 1).complete,
          "unresolved switch paths keep the full heap");
    auto replace_once = [](std::string& s, const std::string& from, const std::string& to) {
        const size_t pos = s.find(from);
        CHECK(pos != std::string::npos, "missing pattern %s", from.c_str());
        if (pos != std::string::npos) s.replace(pos, from.size(), to);
    };
    auto shuffle = direct;
    shuffle.insert(shuffle.find("OpMemoryModel"),
        "OpCapability GroupNonUniform\nOpCapability GroupNonUniformShuffle\n");
    shuffle.insert(shuffle.find("%main ="), "%sub = OpConstant %u 3\n");
    shuffle.insert(shuffle.find("%cond ="),
        "%shfl = OpGroupNonUniformShuffle %u %sub %handle %zero\n");
    replace_once(shuffle, "%handle %mask", "%shfl %mask");
    const auto shfl_spv = assemble(shuffle);
    const auto shfl_plan = shader::AnalyzeTicAccess(shfl_spv, bindings, 2, 1);
    CHECK(shfl_plan.complete && shfl_plan.count == 1 && shfl_plan.sources[0] == 2,
          "shuffle from read-only storage source");
    bindings[2].is_written = true;
    CHECK(!shader::AnalyzeTicAccess(shfl_spv, bindings, 2, 1).complete,
          "shuffle cannot make a writable handle safe");
    bindings[2].is_written = false;
    auto shuffle_unknown = source;
    shuffle_unknown.insert(shuffle_unknown.find("OpMemoryModel"),
        "OpCapability GroupNonUniform\nOpCapability GroupNonUniformShuffle\n");
    shuffle_unknown.insert(shuffle_unknown.find("%main ="), "%sub = OpConstant %u 3\n");
    shuffle_unknown.insert(shuffle_unknown.find("%low ="),
        "%shfl_u = OpGroupNonUniformShuffle %u %sub %value %zero\n");
    replace_once(shuffle_unknown, "%cond %use", "%flip %use");
    replace_once(shuffle_unknown, "%value %mask", "%shfl_u %mask");
    CHECK(!shader::AnalyzeTicAccess(assemble(shuffle_unknown), bindings, 2, 1).complete,
          "shuffle of reachable unknown phi keeps the full heap");
    auto cube_arr = direct;
    cube_arr.insert(cube_arr.find("OpMemoryModel"), "OpCapability SampledCubeArray\n");
    replace_once(cube_arr, "OpDecorate %heap Binding 0", "OpDecorate %heap Binding 5");
    replace_once(cube_arr, "OpTypeImage %f 2D 0 0 0 1 Unknown",
                 "OpTypeImage %f Cube 0 1 0 1 Unknown");
    const auto cube_plan = shader::AnalyzeTicAccess(assemble(cube_arr), bindings, 2, 1);
    CHECK(cube_plan.complete && cube_plan.count == 1 && cube_plan.sources[0] == 2,
          "bindless CubeArray binding 5 from read-only storage");
    replace_once(cube_arr, "OpDecorate %heap Binding 5", "OpDecorate %heap Binding 6");
    CHECK(!shader::AnalyzeTicAccess(assemble(cube_arr), bindings, 2, 1).complete,
          "unsupported bindless binding 6 keeps the full heap");
    auto indexed = direct;
    indexed.insert(indexed.find("%face\n"), "%ubo ");
    indexed.insert(indexed.find("OpDecorate %ssbo"), R"(OpDecorate %ubo DescriptorSet 1
OpDecorate %ubo Binding 5
OpDecorate %vecs ArrayStride 16
OpDecorate %ub Block
OpMemberDecorate %ub 0 Offset 0
)");
    indexed.insert(indexed.find("%main ="), R"(%one = OpConstant %u 1
%vec = OpTypeVector %u 4
%vecs = OpTypeArray %vec %other
%ub = OpTypeStruct %vecs
%up = OpTypePointer Uniform %ub
%us = OpTypePointer Uniform %u
%ubo = OpVariable %up Uniform
)");
    indexed.replace(indexed.find("%ssbo %zero %zero"), 17, "%ssbo %zero %index");
    indexed.insert(indexed.find("%p = OpAccessChain"), R"(%ip = OpAccessChain %us %ubo %zero %one %one
%input = OpLoad %u %ip
%next = OpIAdd %u %input %other
%flag = OpIEqual %bool %input %zero
%test = OpLogicalNot %bool %flag
%index = OpSelect %u %test %next %zero
)");
    bindings[1].stage_mask = 2;
    bindings[1].binding = 5;
    bindings[1].cbuf_index = 4;
    auto words = assemble(indexed);
    const auto exact = shader::AnalyzeTicAccess(words, bindings, 2, 1);
    CHECK(exact.complete && exact.count == 1 && exact.reads.size() == 1 &&
          !exact.Whole(0), "exact uniform-indexed word");
    if (exact.reads.size() == 1) {
        for (const uint32_t value : {0u, 0xfffffffeu, 512u}) {
            bool valid = true;
            auto result = shader::descriptor::EvaluatePlan(exact.reads[0].program,
                [&](uint32_t bank, uint32_t offset) {
                    valid = valid && bank == 4 && offset == 20;
                    return value;
                }, [&](uint64_t) { valid = false; return 0u; });
            CHECK(valid && result == (value ? value + 107u : 0u), "index with wrapping math");
        }
    }
    bindings[1].stage_mask = 1;
    const auto unknown = shader::AnalyzeTicAccess(words, bindings, 2, 1);
    CHECK(unknown.complete && unknown.Whole(0) && unknown.reads.empty(), "no matching uniform slot");
    auto joined = exact;
    CHECK(joined.Append(unknown) && joined.Append(exact) && joined.count == 1 &&
          joined.Whole(0) && joined.reads.empty(), "a broad read dominates known indices");
    indexed.replace(indexed.find("%test %next"), 5, "%varying");
    indexed.insert(indexed.find("%index ="), "%varying = OpLoad %bool %face\n");
    bindings[1].stage_mask = 2;
    const auto varying = shader::AnalyzeTicAccess(assemble(indexed), bindings, 2, 1);
    CHECK(varying.complete && varying.Whole(0), "lane-dependent addresses keep the full source");
    auto opposite = source;
    opposite.replace(opposite.find("%cond %use"), 5, "%flip");
    CHECK(!shader::AnalyzeTicAccess(assemble(opposite), bindings, 2, 1).complete,
          "reachable computed handles require all descriptors");
    CHECK(!shader::AnalyzeTicAccess(good, bindings, 2, 0).complete, "descriptor set mismatch");
    b.is_written = true;
    CHECK(!shader::AnalyzeTicAccess(good, bindings, 2, 1).complete, "writable storage fallback");
    b.is_written = false;
    CHECK(!shader::AnalyzeTicAccess(std::span(good).first(good.size() - 1), bindings, 2, 1).complete,
          "truncated module fallback");
    gpu::BindlessDemand scan;
    scan.Begin();
    const uint32_t data[] = {0x5a300025u, 0x001fffffu, 0x0001aaaa, 37, 65535};
    scan.Include(reinterpret_cast<const uint8_t*>(data), sizeof(data));
    std::vector<uint32_t> seen;
    scan.Visit([&](uint32_t index) { seen.push_back(index); });
    CHECK(seen == std::vector<uint32_t>({0, 37, 65535}), "TIC coverage, bounds and duplicates");
    scan.MarkScanned(0x1000, 64);
    CHECK(scan.AlreadyScanned(0x1000, 32) && !scan.AlreadyScanned(0x1000, 80), "size growth");
    scan.Begin();
    CHECK(!scan.Contains(37) && !scan.AlreadyScanned(0x1000, 32), "per-frame source refresh");
}

void TestBindlessCbufTableAndGpuBindlessHeap() {
    std::printf("[TEST] Pillar 1 bindless cbuf table + Pillar 2 set-2 GPU bindless TIC/TSC heap...\n");
    struct Instruction { uint32_t words[4]; };
    constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
    // 1) Unbounded dynamic table load from bank 17 -> Table | (17<<16) -> SHF.L by 4 -> LDG.E.32 -> TEX.2D
    // S2R R0, SR_TID.X (0x21)
    constexpr Instruction kS2rTid{{0x00007919u, 0u, 0x2100u, 0u}};
    // LDC.64 R2, c[17][R0 + 0x8] -> unbounded dynamic index triggers Table | (17<<16)
    constexpr Instruction kLdc64Tbl{{0x00027b82u, (0x8u << 6) | (17u << 22), (5u << 9), 0u}};
    // SHF.L.U32 R2, R2, 4, RZ
    constexpr Instruction kShfL4{{0x02027819u, 4u, 0xffu | (2u << 9), 0u}};
    // LDG.E.32 R6, [R2 + 0x10] (loads dynamic TIC|TSC handle; kind=4)
    constexpr Instruction kLdg32{{0x02067981u, (0x10u << 8), (4u << 9), 0u}};
    // TEX.2D R4, R0, R6 (0x361 Form=1: shape=1(2D) at bits 61..63 -> bit 29 of w1, A=0(coord), B=6(handle), mask=1, spar=7)
    constexpr Instruction kTexBindless{{0x00047361u, 6u | (1u << 29), (1u << 8) | (7u << 17), 0u}};
    constexpr Instruction kLdcOut{{0x000a7b82u | (255u << 24), (0x40u << 6), (5u << 9), 0u}};
    constexpr Instruction kStgOut{{0x00007986u | (10u << 24), 4u, (4u << 9), 0u}};

    const Instruction prog[] = {kS2rTid, kLdc64Tbl, kShfL4, kLdg32, kTexBindless, kLdcOut, kStgOut, kExit};
    shader::ShaderEnvContext env{};
    env.workgroup_size[0] = 32u;
    const shader::ProgramView view{
        reinterpret_cast<const uint8_t*>(prog), sizeof(prog),
        0x10000000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
    };
    const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
    CHECK(out.ok, "Bindless table + heap compile failed: %s", out.error);
    if (out.ok) {
        std::string serr;
        CHECK(ValidateSpirv(out.spirv, &serr), "Bindless table + heap SPIR-V invalid: %s", serr.c_str());
    }
    CHECK(out.uses_bindless_tic_heap, "Expected uses_bindless_tic_heap=true");
    bool saw_bindless_tbl = false;
    for (const auto& sd : out.bindings) {
        if (shader::IsBindlessCbufTableBinding(sd) && sd.cbuf_index == 17u) {
            saw_bindless_tbl = true;
        }
    }
    CHECK(saw_bindless_tbl, "Expected bindless cbuf table SSBO binding (cb=17)");

    // 2) Bindless CubeArray sampling (TEX.CUBE_ARRAY, shape=7 -> Set 2 binding 5 + SampledCubeArray)
    {
        constexpr Instruction kTexBindlessCubeArr{{0x00047361u, 6u | (7u << 29), (1u << 8) | (7u << 17), 0u}};
        const Instruction cube_arr_prog[] = {kS2rTid, kLdc64Tbl, kShfL4, kLdg32, kTexBindlessCubeArr, kLdcOut, kStgOut, kExit};
        const shader::ProgramView ca_view{
            reinterpret_cast<const uint8_t*>(cube_arr_prog), sizeof(cube_arr_prog),
            0x10001000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
        };
        const auto ca_out = shader::CompileComputeWith({ca_view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(ca_out.ok, "Bindless CubeArray compile failed: %s", ca_out.error);
        if (ca_out.ok) {
            std::string serr;
            CHECK(ValidateSpirv(ca_out.spirv, &serr), "Bindless CubeArray SPIR-V invalid: %s", serr.c_str());
        }
        CHECK(ca_out.uses_bindless_tic_heap, "Expected CubeArray uses_bindless_tic_heap=true");
    }

    // 3) Verify RewriteSpirvDescriptorSet preserves DescriptorSet 2 while remapping Set 0 -> 1.
    std::vector<uint32_t> spv = {
        0x07230203u, 0x00010500u, 0u, 10u, 0u,
        (4u << 16) | 71u, 1u, 34u, 0u, // OpDecorate %1 DescriptorSet 0 -> 1
        (4u << 16) | 71u, 2u, 34u, 2u, // OpDecorate %2 DescriptorSet 2 -> stays 2
    };
    shader::RewriteSpirvDescriptorSet(spv, 1u);
    CHECK(spv[8] == 1u && spv[12] == 2u, "RewriteSpirvDescriptorSet clobbered Set 2 (%u, %u)", spv[8], spv[12]);

    // 4) Verify DecodeTicMipRange honors Tegra TIC res_min_mip_level..res_max_mip_level
    //    so explicit-LOD cubemap sampling clamps strictly to populated guest mips.
    {
        uint32_t tic[8]{};
        uint32_t base_m = 99u, cnt_m = 99u;
        // Texture2DNoMipmap (tex_type=7) always yields [0, 1].
        tic[3] = 7u << 28;
        tic[7] = 2u | (5u << 4);
        gpu::ParallelRecorder::DecodeTicMipRange(tic, 7u, base_m, cnt_m);
        CHECK(base_m == 0u && cnt_m == 1u, "Texture2DNoMipmap mip range (%u,%u)", base_m, cnt_m);

        // 5-mip cubemap (max_mip=4, res_min=0, res_max=4) on an 8-mip backing allocation.
        tic[3] = 4u << 28;
        tic[7] = 0u | (4u << 4);
        gpu::ParallelRecorder::DecodeTicMipRange(tic, 3u, base_m, cnt_m);
        CHECK(base_m == 0u && cnt_m == 5u, "5-mip cube range (%u,%u)", base_m, cnt_m);

        // Sub-range view [2..4] of a 6-mip resource (max_mip=5, res_min=2, res_max=4).
        tic[3] = 5u << 28;
        tic[7] = 2u | (4u << 4);
        gpu::ParallelRecorder::DecodeTicMipRange(tic, 3u, base_m, cnt_m);
        CHECK(base_m == 2u && cnt_m == 3u, "sub-range [2..4] (%u,%u)", base_m, cnt_m);

        // Single-mip view [3..3] (max_mip=5, res_min=3, res_max=3).
        tic[7] = 3u | (3u << 4);
        gpu::ParallelRecorder::DecodeTicMipRange(tic, 1u, base_m, cnt_m);
        CHECK(base_m == 3u && cnt_m == 1u, "single-mip [3..3] (%u,%u)", base_m, cnt_m);

        // Out-of-bounds res_max_mip (7 > max_mip=4) falls back safely to max_mip=4.
        tic[3] = 4u << 28;
        tic[7] = 1u | (7u << 4);
        gpu::ParallelRecorder::DecodeTicMipRange(tic, 3u, base_m, cnt_m);
        CHECK(base_m == 1u && cnt_m == 4u, "clamped res_max_mip (%u,%u)", base_m, cnt_m);
    }
    std::printf("  PASS\n");
}

void TestBareComputeSsbosAndDescriptorArrays() {
    std::printf("[Test] Bare compute SSBO classification & descriptor array stride...\n");
    using shader::DescriptorBindingSpec;

    // 1. Preserve PS5 SPIR-V disk-cache binary layout for DescriptorBindingSpec.
    static_assert(offsetof(DescriptorBindingSpec, is_written) == 28u);
    static_assert(offsetof(DescriptorBindingSpec, img_format) == 29u);
    static_assert(offsetof(DescriptorBindingSpec, size_shift) == 30u);
    static_assert(offsetof(DescriptorBindingSpec, is_bare_pointer) == 31u);
    static_assert(offsetof(DescriptorBindingSpec, handle_program) == 32u);

    // 2. NVN 16-byte {ptr, size} compute SSBOs remain non-bare.
    {
        std::vector<DescriptorBindingSpec> bs;
        for (uint32_t off : {0x070u, 0x080u, 0x0a0u, 0x160u}) {
            DescriptorBindingSpec s{};
            s.type = 1u; s.stage_mask = 4u; s.cbuf_index = 0u; s.cbuf_offset = off;
            bs.push_back(s);
        }
        DescriptorBindingSpec img{};
        img.type = 3u; img.stage_mask = 4u; img.cbuf_index = 0u; img.cbuf_offset = 0x0f0u;
        bs.push_back(img);
        shader::MarkBareComputeSsboBindings(bs);
        for (size_t i = 0; i < 4u; ++i) {
            CHECK(!bs[i].is_bare_pointer, "NVN 16B-aligned compute SSBO %zu must not be bare", i);
        }
    }

    // 3. Bare compute pointer at non-16B offset with adjacent storage image at +8 (e.g. cb0+0x2d8 / cb0+0x2e0).
    {
        std::vector<DescriptorBindingSpec> bs;
        DescriptorBindingSpec ssbo{};
        ssbo.type = 1u; ssbo.stage_mask = 4u; ssbo.cbuf_index = 0u; ssbo.cbuf_offset = 0x2d8u; ssbo.is_written = true;
        DescriptorBindingSpec img{};
        img.type = 3u; img.stage_mask = 4u; img.cbuf_index = 0u; img.cbuf_offset = 0x2e0u;
        bs.push_back(ssbo);
        bs.push_back(img);
        shader::MarkBareComputeSsboBindings(bs);
        CHECK(bs[0].is_bare_pointer, "Unaligned bare compute SSBO with adjacent image must be bare");
    }

    // 4. 16B-aligned SSBO with another descriptor at +8 marks its cbuf bank bare, but not other banks or indirects.
    {
        std::vector<DescriptorBindingSpec> bs;
        DescriptorBindingSpec s0{}; // 16B-aligned, has s1 at +8
        s0.type = 1u; s0.stage_mask = 4u; s0.cbuf_index = 0u; s0.cbuf_offset = 0x160u;
        DescriptorBindingSpec s1{}; // +8 sibling
        s1.type = 1u; s1.stage_mask = 4u; s1.cbuf_index = 0u; s1.cbuf_offset = 0x168u;
        DescriptorBindingSpec s2{}; // 16B-aligned later param in same bare bank
        s2.type = 1u; s2.stage_mask = 4u; s2.cbuf_index = 0u; s2.cbuf_offset = 0x260u;
        DescriptorBindingSpec s3{}; // separate bank stays NVN-sized
        s3.type = 1u; s3.stage_mask = 4u; s3.cbuf_index = 1u; s3.cbuf_offset = 0x010u;
        DescriptorBindingSpec s4{}; // table-indirect pointer stays non-bare
        s4.type = 1u; s4.stage_mask = 4u; s4.cbuf_index = 0u; s4.cbuf_offset = 0x270u; s4.indirect_offset = 0x20u;
        bs = {s0, s1, s2, s3, s4};
        shader::MarkBareComputeSsboBindings(bs);
        CHECK(bs[0].is_bare_pointer && bs[1].is_bare_pointer && bs[2].is_bare_pointer,
              "Packed bare bank must mark all direct compute SSBOs in bank bare");
        CHECK(!bs[3].is_bare_pointer, "Unrelated cbuf bank must remain NVN-sized");
        CHECK(!bs[4].is_bare_pointer, "Indirect table SSBO must not be marked direct bare");
    }

    // 5. NVN 16-byte {ptr, size} compute layout (even in HMMA upscalers: ssbo at +0x50, tex at +0x60, img at +0x70)
    //    must stay NVN-sized so its declared size is preserved.
    {
        std::vector<DescriptorBindingSpec> bs(3);
        bs[0].type = 1u; bs[0].stage_mask = 4u; bs[0].cbuf_index = 0u; bs[0].cbuf_offset = 0x50u;
        bs[1].type = 2u; bs[1].stage_mask = 4u; bs[1].cbuf_index = 0u; bs[1].cbuf_offset = 0x60u;
        bs[2].type = 3u; bs[2].stage_mask = 4u; bs[2].cbuf_index = 0u; bs[2].cbuf_offset = 0x70u;
        shader::MarkBareComputeSsboBindings(bs);
        CHECK(!bs[0].is_bare_pointer, "NVN 16B-aligned SSBO with next binding at +16 must stay NVN-sized");
    }

    // 5b. Pre-marked IR bare compute SSBO (e.g. padding-word read or static extent > adjacent word)
    //     propagates across its cbuf bank without affecting unrelated banks or bindless cbuf descriptors.
    {
        DescriptorBindingSpec ir_bare{};
        ir_bare.type = 1u; ir_bare.stage_mask = 4u; ir_bare.cbuf_index = 3u; ir_bare.cbuf_offset = 0x30u;
        ir_bare.is_written = true; ir_bare.is_bare_pointer = true;
        DescriptorBindingSpec ir_sib{};
        ir_sib.type = 1u; ir_sib.stage_mask = 4u; ir_sib.cbuf_index = 3u; ir_sib.cbuf_offset = 0x50u;
        DescriptorBindingSpec bindless_ubo{};
        bindless_ubo.type = 1u; bindless_ubo.stage_mask = 4u; bindless_ubo.cbuf_index = 3u; bindless_ubo.cbuf_offset = 0x40u;
        bindless_ubo.indirect_offset = shader::kBindlessCbufIndirectOffset;
        DescriptorBindingSpec drv_nvn{};
        drv_nvn.type = 1u; drv_nvn.stage_mask = 4u; drv_nvn.cbuf_index = 0u; drv_nvn.cbuf_offset = 0x110u;
        std::vector<DescriptorBindingSpec> bs{ir_bare, ir_sib, bindless_ubo, drv_nvn};
        shader::MarkBareComputeSsboBindings(bs);
        CHECK(bs[0].is_bare_pointer && bs[1].is_bare_pointer,
              "Pre-marked IR bare compute SSBO must propagate across its cbuf bank");
        CHECK(!bs[2].is_bare_pointer, "Bindless cbuf descriptor in cb3 must keep its bit-packed size");
        CHECK(!bs[3].is_bare_pointer, "Driver cbuf0 16B-aligned NVN SSBO must remain NVN-sized");
    }

    // 6. Descriptor array element stride and constant-buffer span calculation.
    {
        CHECK(shader::DescriptorArrayElementOffset(0x340u, 0u, 3u) == 0x340u, "arr elem 0");
        CHECK(shader::DescriptorArrayElementOffset(0x340u, 1u, 3u) == 0x348u, "arr elem 1 (8B stride)");
        CHECK(shader::DescriptorArrayElementOffset(0x340u, 31u, 3u) == 0x438u, "arr elem 31 (8B stride)");
        CHECK(shader::DescriptorArrayElementOffset(0x100u, 5u, 2u) == 0x114u, "arr elem 5 (4B stride)");

        DescriptorBindingSpec arr{};
        arr.type = 2u; arr.count = 32u; arr.cbuf_offset = 0x340u; arr.size_shift = 3u;
        CHECK(shader::DescriptorBindingCbufSpanBytes(arr) == ((31u << 3u) + 4u), "x32 8B-stride span");
        DescriptorBindingSpec single{};
        single.type = 2u; single.count = 1u; single.cbuf_offset = 0x200u; single.size_shift = 3u;
        CHECK(shader::DescriptorBindingCbufSpanBytes(single) == 4u, "scalar texture span=4");
        DescriptorBindingSpec ssbo{};
        ssbo.type = 1u; ssbo.count = 1u; ssbo.cbuf_offset = 0x100u;
        CHECK(shader::DescriptorBindingCbufSpanBytes(ssbo) == 16u, "SSBO span=16");
    }
    std::printf("  PASS\n");
}
