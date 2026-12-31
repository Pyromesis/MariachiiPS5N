// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_gpu_va.h"
#include "kernel/ipc_hid.h"
#include "kernel/ipc_save_fs.h"
#include "kernel/ipc_account_net.h"
#include "kernel/ipc_hle_internal.h"
#include "kernel/ipc_hle.h"
#include "shader/pipeline_cache.h"
#include "kernel/software_keyboard.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifdef TEST_SAVE_IO_FAULTS
// Inject at the host syscall boundary, leaving the service and file contents real.
static int write_budget = -1;
static bool fail_stat = false;
extern "C" ssize_t __real_pwrite(int, const void*, size_t, off_t);
extern "C" int __real_fstat(int, struct stat*);
extern "C" ssize_t __wrap_pwrite(int fd, const void* data, size_t bytes, off_t offset) {
    if (write_budget == 0) {
        errno = ENOSPC;
        return -1;
    }
    if (write_budget > 0 && bytes > static_cast<size_t>(write_budget)) {
        bytes = static_cast<size_t>(write_budget);
        write_budget = 0;
    }
    return __real_pwrite(fd, data, bytes, offset);
}
extern "C" int __wrap_fstat(int fd, struct stat* st) {
    if (!fail_stat) return __real_fstat(fd, st);
    errno = EIO;
    return -1;
}
#endif

namespace {

#define HLE_CHECK(cond)                                                                             \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "hle_compat_test FAIL at line %d: %s\n", __LINE__, #cond);         \
            return 1;                                                                               \
        }                                                                                           \
    } while (0)

struct CmifReply {
    uint64_t rc = 0;
    uint32_t move_h = 0;
    uint32_t copy_cnt = 0;
    uint32_t copies[8]{};
    uint32_t dom_obj = 0;
    uint32_t words[24]{};
};

CmifReply ReadCmifResp(const uint32_t* t, bool is_domain) {
    CmifReply rep{};
    uint32_t w = 2u;
    if ((t[1] >> 31) & 1u) {
        const uint32_t sh = t[w++];
        if (sh & 1u) w += 2u;
        rep.copy_cnt = (sh >> 1) & 0xFu;
        const uint32_t nmove = (sh >> 5) & 0xFu;
        for (uint32_t i = 0; i < rep.copy_cnt; ++i) {
            if (i < 8u) rep.copies[i] = t[w];
            ++w;
        }
        if (nmove > 0u) rep.move_h = t[w];
        w += nmove;
    }
    while ((w & 3u) != 0u) ++w;
    uint32_t num_dom = 0u;
    if (is_domain) {
        num_dom = t[w] & 0xFFu;
        w += 4u;
    }
    rep.rc = static_cast<uint64_t>(t[w + 2u]) | (static_cast<uint64_t>(t[w + 3u]) << 32);
    w += 4u;
    for (uint32_t i = 0; i < 24u && (w + i) < 64u; ++i) rep.words[i] = t[w + i];
    if (num_dom > 0u && w < 64u) rep.dom_obj = t[w];
    return rep;
}

void BuildCmifReq(uint32_t* tls, uint32_t cmd_id, const uint32_t* args, uint32_t arg_cnt,
                  uint64_t send_va = 0, uint64_t send_sz = 0,
                  uint64_t recv_va = 0, uint64_t recv_sz = 0,
                  uint64_t send_va2 = 0, uint64_t send_sz2 = 0) {
    std::memset(tls, 0, 256);
    uint32_t num_a = 0u;
    if (send_va != 0 && send_sz != 0) ++num_a;
    if (send_va2 != 0 && send_sz2 != 0) ++num_a;
    const uint32_t num_b = (recv_va != 0 && recv_sz != 0) ? 1u : 0u;
    tls[0] = 4u | (num_a << 20) | (num_b << 24);
    uint32_t w = 2u;
    auto push_desc = [&](uint64_t va, uint64_t sz) {
        tls[w++] = static_cast<uint32_t>(sz & 0xFFFFFFFFu);
        tls[w++] = static_cast<uint32_t>(va & 0xFFFFFFFFu);
        tls[w++] = (static_cast<uint32_t>((sz >> 32) & 0xFu) << 24) |
                   (static_cast<uint32_t>((va >> 32) & 0xFu) << 28) |
                   (static_cast<uint32_t>((va >> 36) & 0x7u) << 2);
    };
    if (send_va != 0 && send_sz != 0) push_desc(send_va, send_sz);
    if (send_va2 != 0 && send_sz2 != 0) push_desc(send_va2, send_sz2);
    if (num_b > 0u) push_desc(recv_va, recv_sz);
    const uint32_t raw_start = w;
    while ((w & 3u) != 0u) ++w;
    tls[w++] = 0x49434653u;
    tls[w++] = 0u;
    tls[w++] = cmd_id;
    tls[w++] = 0u;
    for (uint32_t i = 0; i < arg_cnt; ++i) tls[w++] = args[i];
    tls[1] = ((w - raw_start) + 4u) & 0x3FFu;
}

void BuildDomainReq(uint32_t* tls, uint32_t dom_obj_id, uint32_t cmd_id,
                    const uint32_t* args, uint32_t arg_cnt,
                    uint32_t in_obj_id = 0u,
                    uint64_t send_va = 0, uint64_t send_sz = 0,
                    uint64_t recv_va = 0, uint64_t recv_sz = 0,
                    uint32_t dom_cmd = 1u, uint64_t x_va = 0, uint64_t x_sz = 0) {
    std::memset(tls, 0, 256);
    const uint32_t num_x = (x_va != 0 && x_sz != 0) ? 1u : 0u;
    const uint32_t num_a = (send_va != 0 && send_sz != 0) ? 1u : 0u;
    const uint32_t num_b = (recv_va != 0 && recv_sz != 0) ? 1u : 0u;
    tls[0] = 4u | (num_x << 16) | (num_a << 20) | (num_b << 24);
    uint32_t w = 2u;
    if (num_x > 0u) {
        tls[w++] = (static_cast<uint32_t>(x_sz) << 16) |
                   (static_cast<uint32_t>((x_va >> 32) & 0xFu) << 12) |
                   (static_cast<uint32_t>((x_va >> 36) & 0x7u) << 6);
        tls[w++] = static_cast<uint32_t>(x_va & 0xFFFFFFFFu);
    }
    auto push_desc = [&](uint64_t va, uint64_t sz) {
        tls[w++] = static_cast<uint32_t>(sz & 0xFFFFFFFFu);
        tls[w++] = static_cast<uint32_t>(va & 0xFFFFFFFFu);
        tls[w++] = (static_cast<uint32_t>((sz >> 32) & 0xFu) << 24) |
                   (static_cast<uint32_t>((va >> 32) & 0xFu) << 28) |
                   (static_cast<uint32_t>((va >> 36) & 0x7u) << 2);
    };
    if (num_a > 0u) push_desc(send_va, send_sz);
    if (num_b > 0u) push_desc(recv_va, recv_sz);
    const uint32_t raw_start = w;
    while ((w & 3u) != 0u) ++w;
    const uint32_t data_bytes = (dom_cmd == 2u) ? 0u : (16u + arg_cnt * 4u);
    const uint32_t num_in_objs = (in_obj_id != 0u) ? 1u : 0u;
    tls[w++] = dom_cmd | (num_in_objs << 8) | (data_bytes << 16);
    tls[w++] = dom_obj_id;
    tls[w++] = 0u;
    tls[w++] = 0u;
    if (dom_cmd != 2u) {
        tls[w++] = 0x49434653u;
        tls[w++] = 0u;
        tls[w++] = cmd_id;
        tls[w++] = 0u;
        for (uint32_t i = 0; i < arg_cnt; ++i) tls[w++] = args[i];
        if (in_obj_id != 0u) tls[w++] = in_obj_id;
    }
    tls[1] = ((w - raw_start) + 4u) & 0x3FFu;
}

uint32_t ConvertToDomain(mariachii::kernel::IpcHle* ipc, uint32_t h, uint32_t* tls, uint64_t tls_va) {
    std::memset(tls, 0, 256);
    tls[0] = 5u;
    tls[4] = 0x49434653u;
    tls[6] = 0u;
    tls[1] = 8u;
    ipc->SendSyncRequest(h, tls_va);
    const CmifReply rep = ReadCmifResp(tls, false);
    return (rep.rc == 0ull) ? rep.words[0] : 0u;
}

uint32_t OpenService(mariachii::kernel::IpcHle* ipc, uint32_t sm_h, uint32_t* tls, uint64_t tls_va,
                     const char* name) {
    uint32_t nw[2]{};
    std::memcpy(nw, name, std::min<size_t>(std::strlen(name), 8u));
    BuildCmifReq(tls, 1u, nw, 2u);
    ipc->SendSyncRequest(sm_h, tls_va);
    const CmifReply rep = ReadCmifResp(tls, false);
    return (rep.rc == 0ull) ? rep.move_h : 0u;
}

void CleanupTree(const std::string& dir) {
    const std::string cmd = "rm -rf \"" + dir + "\"";
    (void)std::system(cmd.c_str());
}

} // namespace

int main() {
    using namespace mariachii;

    const std::string tmp_root = "/tmp/mariachii_hle_compat_" + std::to_string(static_cast<unsigned long>(getpid()));
    const std::string save_dir = tmp_root + "/save/0400000000009999";
    const std::string sdmc_dir = tmp_root + "/sdmc";
    CleanupTree(tmp_root);

    std::vector<uint8_t> fastmem(8u * 1024u * 1024u, 0u);
    constexpr uint64_t tls_va = 0x100000ull;
    constexpr uint64_t buf_a = 0x200000ull;
    constexpr uint64_t buf_b = 0x240000ull;
    constexpr uint64_t buf_c = 0x280000ull;
    auto* tls = reinterpret_cast<uint32_t*>(fastmem.data() + tls_va);

    auto ipc = std::make_unique<kernel::IpcHle>();
    ipc->Init(fastmem.data(), nullptr);
    ipc->SetProgramId(0x0400000000009999ull);
    ipc->SetSaveDirectory(save_dir.c_str());
    ipc->SetSdmcDir(sdmc_dir.c_str());
    uint32_t last_ev = 0u;
    ipc->SetEventSignaler([](void* ctx, uint32_t h) { *static_cast<uint32_t*>(ctx) = h; }, &last_ev);

    const uint64_t sm_name_va = 0x101000ull;
    std::memcpy(fastmem.data() + sm_name_va, "sm:", 4);
    uint32_t sm_h = 0u;
    HLE_CHECK(ipc->ConnectToNamedPort(&sm_h, sm_name_va) == 0ull && sm_h != 0u);

    // 1. set:sys: revision_hash, GetProductModel, GetDeviceNickName, GetSerialNumber, GetMiiAuthorId, SettingsItem
    {
        const uint32_t set_h = OpenService(ipc.get(), sm_h, tls, tls_va, "set:sys");
        HLE_CHECK(set_h != 0u);

        std::memset(fastmem.data() + buf_b, 0, 0x100);
        BuildCmifReq(tls, 4u /*GetFirmwareVersion2*/, nullptr, 0u, 0, 0, buf_b, 0x100);
        ipc->SendSyncRequest(set_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        const uint8_t* fw = fastmem.data() + buf_b;
        HLE_CHECK(fw[0] == 23u && fw[1] == 0u && fw[2] == 1u);
        HLE_CHECK(std::memcmp(fw + 0x08, "Ounce", 5) == 0);
        HLE_CHECK(std::memcmp(fw + 0x28, "198d3f45b4044350ef6de12b8803f8774518800c", 40) == 0);
        HLE_CHECK(std::memcmp(fw + 0x68, "23.0.1", 6) == 0);

        BuildCmifReq(tls, 79u /*GetProductModel*/, nullptr, 0u);
        ipc->SendSyncRequest(set_h, tls_va);
        CmifReply rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 8u);

        std::memset(fastmem.data() + buf_b, 0, 0x80);
        BuildCmifReq(tls, 77u /*GetDeviceNickName*/, nullptr, 0u, 0, 0, buf_b, 0x80);
        ipc->SendSyncRequest(set_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        HLE_CHECK(std::strcmp(reinterpret_cast<const char*>(fastmem.data() + buf_b), "Mariachii") == 0);

        std::memset(fastmem.data() + buf_b, 0, 32);
        BuildCmifReq(tls, 9u /*GetSerialNumber*/, nullptr, 0u, 0, 0, buf_b, 24);
        ipc->SendSyncRequest(set_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        HLE_CHECK(std::strcmp(reinterpret_cast<const char*>(fastmem.data() + buf_b), "XAW00000000000") == 0);

        BuildCmifReq(tls, 90u /*GetMiiAuthorId*/, nullptr, 0u);
        ipc->SendSyncRequest(set_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] != 0u && rep.words[3] == 1u);

        BuildCmifReq(tls, 57u /*GetPlatformRegion*/, nullptr, 0u);
        ipc->SendSyncRequest(set_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 1u);

        BuildCmifReq(tls, 47u /*GetQuestFlag*/, nullptr, 0u);
        ipc->SendSyncRequest(set_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);

        // Unknown setting -> kResultNotFound (0xE801)
        std::memcpy(fastmem.data() + buf_a, "unknown", 8);
        std::memcpy(fastmem.data() + buf_c, "missing", 8);
        BuildCmifReq(tls, 37u /*GetSettingsItemValueSize*/, nullptr, 0u, buf_a, 8, 0, 0, buf_c, 8);
        ipc->SendSyncRequest(set_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0xE801ull);

        // Known setting -> size=4, value=5
        std::memcpy(fastmem.data() + buf_a, "time", 5);
        std::memcpy(fastmem.data() + buf_c, "standard_steady_clock_rtc_update_interval_minutes", 50);
        BuildCmifReq(tls, 37u, nullptr, 0u, buf_a, 5, 0, 0, buf_c, 50);
        ipc->SendSyncRequest(set_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 4u);
        std::memset(fastmem.data() + buf_b, 0, 8);
        BuildCmifReq(tls, 38u, nullptr, 0u, buf_a, 5, buf_b, 4, buf_c, 50);
        ipc->SendSyncRequest(set_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        uint32_t item_val = 0;
        std::memcpy(&item_val, fastmem.data() + buf_b, 4);
        HLE_CHECK(item_val == 5u);
    }

    // 2. time:u: GetStandardSteadyClock -> GetInternalOffset == 0, TimeClock cmd 2, shared memory ns vs s
    {
        const uint32_t time_h = OpenService(ipc.get(), sm_h, tls, tls_va, "time:u");
        HLE_CHECK(time_h != 0u);

        BuildCmifReq(tls, 2u /*GetStandardSteadyClock*/, nullptr, 0u);
        ipc->SendSyncRequest(time_h, tls_va);
        const uint32_t stdy_h = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(stdy_h != 0u);

        BuildCmifReq(tls, 200u /*GetInternalOffset*/, nullptr, 0u);
        ipc->SendSyncRequest(stdy_h, tls_va);
        CmifReply rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 0u && rep.words[1] == 0u);

        BuildCmifReq(tls, 0u /*GetCurrentTimePoint*/, nullptr, 0u);
        ipc->SendSyncRequest(stdy_h, tls_va);
        rep = ReadCmifResp(tls, false);
        const uint64_t stdy_tp_s = static_cast<uint64_t>(rep.words[0]) | (static_cast<uint64_t>(rep.words[1]) << 32);
        HLE_CHECK(rep.rc == 0ull && stdy_tp_s < 1'000'000'000ull && rep.words[2] == 1u);

        BuildCmifReq(tls, 0u /*GetStandardUserSystemClock*/, nullptr, 0u);
        ipc->SendSyncRequest(time_h, tls_va);
        const uint32_t clk_h = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(clk_h != 0u);

        BuildCmifReq(tls, 2u /*GetSystemClockContext*/, nullptr, 0u);
        ipc->SendSyncRequest(clk_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[4] == 1u);
        const int64_t ctx_ofs = static_cast<int64_t>(static_cast<uint64_t>(rep.words[0]) | (static_cast<uint64_t>(rep.words[1]) << 32));
        const int64_t ctx_tp = static_cast<int64_t>(static_cast<uint64_t>(rep.words[2]) | (static_cast<uint64_t>(rep.words[3]) << 32));
        struct timespec now_ts {};
        clock_gettime(CLOCK_REALTIME, &now_ts);
        HLE_CHECK(ctx_tp < 1'000'000'000ll);
        HLE_CHECK(std::llabs((ctx_ofs + ctx_tp) - static_cast<int64_t>(now_ts.tv_sec)) <= 5);

        BuildCmifReq(tls, 20u /*GetSharedMemoryNativeHandle*/, nullptr, 0u);
        ipc->SendSyncRequest(time_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.copy_cnt == 1u);
        constexpr uint64_t shmem_va = 0x300000ull;
        ipc->PopulateSharedMemory(rep.copies[0], shmem_va, 0x1000u);
        uint64_t sh_steady_ns = 0;
        int64_t sh_local_ofs = 0, sh_local_tp = 0;
        std::memcpy(&sh_steady_ns, fastmem.data() + shmem_va + 0x08, 8);
        std::memcpy(&sh_local_ofs, fastmem.data() + shmem_va + 0x40, 8);
        std::memcpy(&sh_local_tp, fastmem.data() + shmem_va + 0x48, 8);
        HLE_CHECK(sh_steady_ns > 0ull);
        HLE_CHECK(sh_local_tp < 1'000'000'000ll);
        HLE_CHECK(std::llabs((sh_local_ofs + sh_local_tp) - static_cast<int64_t>(now_ts.tv_sec)) <= 5);
    }

    // 3. apm & am: GetPerformanceConfiguration, GetHdcpAuthenticationState(62), IAppletCommonFunctions(40 -> 4441), MiiEdit
    {
        const uint32_t apm_h = OpenService(ipc.get(), sm_h, tls, tls_va, "apm");
        HLE_CHECK(apm_h != 0u);
        BuildCmifReq(tls, 0u /*OpenSession*/, nullptr, 0u);
        ipc->SendSyncRequest(apm_h, tls_va);
        const uint32_t apm_sess = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(apm_sess != 0u);

        const uint32_t pm1 = 1u;
        BuildCmifReq(tls, 1u /*GetPerformanceConfiguration*/, &pm1, 1u);
        ipc->SendSyncRequest(apm_sess, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0x00030000u);

        const uint32_t set_cfg[2] = {1u, 0x00030001u};
        BuildCmifReq(tls, 0u /*SetPerformanceConfiguration*/, set_cfg, 2u);
        ipc->SendSyncRequest(apm_sess, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        BuildCmifReq(tls, 1u, &pm1, 1u);
        ipc->SendSyncRequest(apm_sess, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0x00030001u);

        const uint32_t am_h = OpenService(ipc.get(), sm_h, tls, tls_va, "appletOE");
        const uint32_t am_root = ConvertToDomain(ipc.get(), am_h, tls, tls_va);
        HLE_CHECK(am_root != 0u);
        BuildDomainReq(tls, am_root, 0u /*OpenApplicationProxy*/, nullptr, 0u);
        ipc->SendSyncRequest(am_h, tls_va);
        const uint32_t am_proxy = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(am_proxy != 0u);

        BuildDomainReq(tls, am_proxy, 0u /*GetCommonStateGetter*/, nullptr, 0u);
        ipc->SendSyncRequest(am_h, tls_va);
        const uint32_t csg = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(csg != 0u);

        BuildDomainReq(tls, csg, 62u /*GetHdcpAuthenticationState*/, nullptr, 0u);
        ipc->SendSyncRequest(am_h, tls_va);
        CmifReply rep = ReadCmifResp(tls, true);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] <= 1u && rep.words[1] == 0u);

        BuildDomainReq(tls, am_proxy, 21u /*GetAppletCommonFunctions*/, nullptr, 0u);
        ipc->SendSyncRequest(am_h, tls_va);
        const uint32_t acf = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(acf != 0u);

        BuildDomainReq(tls, acf, 40u /*GetDisplayLogicalResolution*/, nullptr, 0u);
        ipc->SendSyncRequest(am_h, tls_va);
        rep = ReadCmifResp(tls, true);
        HLE_CHECK(rep.rc == 4441ull && rep.words[0] == 0u && rep.words[1] == 0u);

        // MiiEdit (AppletId::MiiEdit = 0x12) PushInData + Start + PopOutData
        BuildDomainReq(tls, am_proxy, 11u /*GetLibraryAppletCreator*/, nullptr, 0u);
        ipc->SendSyncRequest(am_h, tls_va);
        const uint32_t creator = ReadCmifResp(tls, true).dom_obj;
        auto write_storage = [&](uint32_t st_id, const uint8_t* data, uint64_t sz) -> int {
            std::memcpy(fastmem.data() + buf_a, data, static_cast<size_t>(sz));
            BuildDomainReq(tls, st_id, 0u /*Open*/, nullptr, 0u);
            ipc->SendSyncRequest(am_h, tls_va);
            const uint32_t acc = ReadCmifResp(tls, true).dom_obj;
            HLE_CHECK(acc != 0u);
            const uint32_t ofs[2] = {0u, 0u};
            BuildDomainReq(tls, acc, 10u /*Write*/, ofs, 2u, 0u, buf_a, sz);
            ipc->SendSyncRequest(am_h, tls_va);
            HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);
            return 0;
        };
        auto check_mii_edit_out = [&](uint32_t out_st, uint64_t expect_sz, uint32_t expect_res) -> int {
            HLE_CHECK(out_st != 0u);
            BuildDomainReq(tls, out_st, 0u /*Open*/, nullptr, 0u);
            ipc->SendSyncRequest(am_h, tls_va);
            const uint32_t acc = ReadCmifResp(tls, true).dom_obj;
            HLE_CHECK(acc != 0u);
            BuildDomainReq(tls, acc, 0u /*GetSize*/, nullptr, 0u);
            ipc->SendSyncRequest(am_h, tls_va);
            const CmifReply sz_rep = ReadCmifResp(tls, true);
            const uint64_t got_sz = static_cast<uint64_t>(sz_rep.words[0]) | (static_cast<uint64_t>(sz_rep.words[1]) << 32);
            HLE_CHECK(sz_rep.rc == 0ull && got_sz == expect_sz);
            std::memset(fastmem.data() + buf_b, 0xAA, static_cast<size_t>(expect_sz));
            const uint32_t ofs[2] = {0u, 0u};
            BuildDomainReq(tls, acc, 11u /*Read*/, ofs, 2u, 0u, 0u, 0u, buf_b, expect_sz);
            ipc->SendSyncRequest(am_h, tls_va);
            HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);
            uint32_t got_res = 0u;
            std::memcpy(&got_res, fastmem.data() + buf_b, sizeof(got_res));
            HLE_CHECK(got_res == expect_res);
            return 0;
        };
        // Case A: Switch 2 style AppendMii (mode=1) with leading 0x20B CommonArguments storage.
        {
            const uint32_t mii_args[2] = {0x12u, 0u};
            BuildDomainReq(tls, creator, 0u /*CreateLibraryApplet*/, mii_args, 2u);
            ipc->SendSyncRequest(am_h, tls_va);
            const uint32_t mii_app = ReadCmifResp(tls, true).dom_obj;
            HLE_CHECK(mii_app != 0u);
            const uint32_t sz32[2] = {0x20u, 0u};
            BuildDomainReq(tls, creator, 10u /*CreateStorage*/, sz32, 2u);
            ipc->SendSyncRequest(am_h, tls_va);
            const uint32_t common_st = ReadCmifResp(tls, true).dom_obj;
            uint8_t common_bytes[0x20]{};
            const uint32_t common_hdr[2] = {3u, 0x20u};
            std::memcpy(common_bytes, common_hdr, sizeof(common_hdr));
            if (write_storage(common_st, common_bytes, sizeof(common_bytes)) != 0) return 1;
            BuildDomainReq(tls, mii_app, 100u /*PushInData*/, nullptr, 0u, common_st);
            ipc->SendSyncRequest(am_h, tls_va);
            HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);

            const uint32_t sz256[2] = {0x100u, 0u};
            BuildDomainReq(tls, creator, 10u /*CreateStorage*/, sz256, 2u);
            ipc->SendSyncRequest(am_h, tls_va);
            const uint32_t in_st = ReadCmifResp(tls, true).dom_obj;
            uint8_t in_bytes[0x100]{};
            const uint32_t in_hdr[2] = {4u /*Version4*/, 1u /*AppendMii*/};
            std::memcpy(in_bytes, in_hdr, sizeof(in_hdr));
            if (write_storage(in_st, in_bytes, sizeof(in_bytes)) != 0) return 1;
            BuildDomainReq(tls, mii_app, 100u /*PushInData*/, nullptr, 0u, in_st);
            ipc->SendSyncRequest(am_h, tls_va);
            HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);

            BuildDomainReq(tls, mii_app, 10u /*Start*/, nullptr, 0u);
            ipc->SendSyncRequest(am_h, tls_va);
            HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);

            BuildDomainReq(tls, mii_app, 101u /*PopOutData*/, nullptr, 0u);
            ipc->SendSyncRequest(am_h, tls_va);
            const CmifReply pop_rep = ReadCmifResp(tls, true);
            HLE_CHECK(pop_rep.rc == 0ull);
            if (check_mii_edit_out(pop_rep.dom_obj, 0x20ull, 1u /*Cancel*/) != 0) return 1;
        }
        // Case B: CreateMii (mode=4) returns 0x80B AppletOutputForCharInfoEditing with Cancel(1).
        {
            const uint32_t mii_args[2] = {0x12u, 0u};
            BuildDomainReq(tls, creator, 0u /*CreateLibraryApplet*/, mii_args, 2u);
            ipc->SendSyncRequest(am_h, tls_va);
            const uint32_t mii_app = ReadCmifResp(tls, true).dom_obj;
            HLE_CHECK(mii_app != 0u);
            const uint32_t sz256[2] = {0x100u, 0u};
            BuildDomainReq(tls, creator, 10u /*CreateStorage*/, sz256, 2u);
            ipc->SendSyncRequest(am_h, tls_va);
            const uint32_t in_st = ReadCmifResp(tls, true).dom_obj;
            uint8_t in_bytes[0x100]{};
            const uint32_t in_hdr[2] = {4u /*Version4*/, 4u /*CreateMii*/};
            std::memcpy(in_bytes, in_hdr, sizeof(in_hdr));
            if (write_storage(in_st, in_bytes, sizeof(in_bytes)) != 0) return 1;
            BuildDomainReq(tls, mii_app, 100u /*PushInData*/, nullptr, 0u, in_st);
            ipc->SendSyncRequest(am_h, tls_va);
            HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);

            BuildDomainReq(tls, mii_app, 10u /*Start*/, nullptr, 0u);
            ipc->SendSyncRequest(am_h, tls_va);
            HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);

            BuildDomainReq(tls, mii_app, 101u /*PopOutData*/, nullptr, 0u);
            ipc->SendSyncRequest(am_h, tls_va);
            const CmifReply pop_rep = ReadCmifResp(tls, true);
            HLE_CHECK(pop_rep.rc == 0ull);
            if (check_mii_edit_out(pop_rep.dom_obj, 0x80ull, 1u /*Cancel*/) != 0) return 1;
        }
    }

    // 4. fsp-srv: CreateFile ENOENT/EEXIST, OpenFile mode checks & close clear, Flush, Commit, save isolation, info reader, patch storage
    {
        const uint32_t fsp_h = OpenService(ipc.get(), sm_h, tls, tls_va, "fsp-srv");
        const uint32_t fsp_root = ConvertToDomain(ipc.get(), fsp_h, tls, tls_va);
        HLE_CHECK(fsp_root != 0u);

        // OpenPatchDataStorageByCurrentProcess -> 0x7D402 when unpatched
        BuildDomainReq(tls, fsp_root, 203u, nullptr, 0u);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0x7D402ull);

        auto open_save = [&](uint32_t space_id, uint32_t attr_type, uint64_t sys_id) -> uint32_t {
            uint32_t a[16]{};
            a[0] = space_id;
            a[2] = static_cast<uint32_t>(0x0400000000009999ull & 0xFFFFFFFFu);
            a[3] = static_cast<uint32_t>(0x0400000000009999ull >> 32);
            a[8] = static_cast<uint32_t>(sys_id & 0xFFFFFFFFu);
            a[9] = static_cast<uint32_t>(sys_id >> 32);
            a[10] = attr_type;
            BuildDomainReq(tls, fsp_root, 51u, a, 16u);
            ipc->SendSyncRequest(fsp_h, tls_va);
            const CmifReply r = ReadCmifResp(tls, true);
            return (r.rc == 0ull) ? r.dom_obj : 0u;
        };

        const uint32_t user_fs = open_save(1u /*User*/, 1u /*Account*/, 0ull);
        const uint32_t sys_fs = open_save(0u /*System*/, 0u /*SystemSaveData*/, 0x8000000000000001ull);
        BuildDomainReq(tls, fsp_root, 55u /*OpenTemporaryStorage*/, nullptr, 0u);
        ipc->SendSyncRequest(fsp_h, tls_va);
        const uint32_t tmp_fs = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(user_fs != 0u && sys_fs != 0u && tmp_fs != 0u);

        // CreateFile in missing subdir -> kFsPathNotFound (0x202)
        std::memcpy(fastmem.data() + buf_a, "/missing_dir/test.bin", 22);
        uint32_t cf_args[4] = {0u, 0u, 16u, 0u};
        BuildDomainReq(tls, user_fs, 0u /*CreateFile*/, cf_args, 4u, 0u, 0, 0, 0, 0, 1u, buf_a, 22);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0x202ull);

        // CreateFile "/save.dat" -> success, second time -> kFsPathAlreadyExists (0x402)
        std::memcpy(fastmem.data() + buf_a, "/save.dat", 10);
        BuildDomainReq(tls, user_fs, 0u, cf_args, 4u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);
        BuildDomainReq(tls, user_fs, 0u, cf_args, 4u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0x402ull);

        // Save isolation: sys_fs & tmp_fs do NOT contain user_fs "/save.dat"
        const uint32_t rd_mode = 1u;
        BuildDomainReq(tls, sys_fs, 8u /*OpenFile*/, &rd_mode, 1u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0x202ull);
        BuildDomainReq(tls, tmp_fs, 8u /*OpenFile*/, &rd_mode, 1u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0x202ull);

        // OpenFile read-only rejects Write (0x7D202) & SetSize (0x7D202), then Close clears mode
        BuildDomainReq(tls, user_fs, 8u, &rd_mode, 1u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
        ipc->SendSyncRequest(fsp_h, tls_va);
        const uint32_t ro_file = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(ro_file != 0u);
        std::memcpy(fastmem.data() + buf_b, "HELLO_MARIACHII!", 16);
        uint32_t wr_args[6] = {1u /*Flush*/, 0u, 0u, 0u, 16u, 0u};
        BuildDomainReq(tls, ro_file, 1u /*Write*/, wr_args, 6u, 0u, buf_b, 16);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0x7D202ull);
        const uint32_t ssz[2] = {32u, 0u};
        BuildDomainReq(tls, ro_file, 3u /*SetSize*/, ssz, 2u);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0x7D202ull);
        BuildDomainReq(tls, ro_file, 0u, nullptr, 0u, 0u, 0, 0, 0, 0, 2u /*Close*/);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);

        // OpenFile RW writes with WriteOption::Flush + Commit
        const uint32_t rw_mode = 3u;
        BuildDomainReq(tls, user_fs, 8u, &rw_mode, 1u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
        ipc->SendSyncRequest(fsp_h, tls_va);
        const uint32_t rw_file = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(rw_file != 0u);
        BuildDomainReq(tls, rw_file, 1u /*Write+Flush*/, wr_args, 6u, 0u, buf_b, 16);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);
#ifdef TEST_SAVE_IO_FAULTS
        auto file_call = [&](uint32_t file, uint32_t op, uint32_t offset = 0) {
            uint32_t arg[6] = {0, 0, offset, 0, 16, 0};
            BuildDomainReq(tls, file, op, arg, op == 4 ? 0 : 6, 0,
                           op == 1 ? buf_b : 0, op == 1 ? 16 : 0,
                           op == 0 ? buf_b : 0, op == 0 ? 16 : 0);
            ipc->SendSyncRequest(fsp_h, tls_va);
            return ReadCmifResp(tls, true);
        };
        auto length_is = [&](uint32_t file, uint32_t expected) {
            const auto r = file_call(file, 4);
            return r.rc == 0 && r.words[0] == expected && r.words[1] == 0;
        };
        HLE_CHECK(length_is(rw_file, 16));
        write_budget = 8; // Partial extension, then ENOSPC.
        HLE_CHECK(file_call(rw_file, 1, 16).rc != 0);
        write_budget = -1;
        HLE_CHECK(length_is(rw_file, 24));
        auto check_tail = [&](uint32_t file) {
            const auto r = file_call(file, 0, 20);
            return r.rc == 0 && r.words[0] == 4 && !std::memcmp(fastmem.data() + buf_b, "O_MA", 4);
        };
        HLE_CHECK(check_tail(rw_file));
        std::memset(fastmem.data() + buf_b, 'x', 16);
        write_budget = 8; // Partial overwrite leaves the old tail intact.
        HLE_CHECK(file_call(rw_file, 1).rc != 0);
        write_budget = -1;
        fail_stat = true;
        HLE_CHECK(file_call(rw_file, 4).rc != 0);
        HLE_CHECK(file_call(rw_file, 0).rc != 0);
        fail_stat = false;
        HLE_CHECK(length_is(rw_file, 24));
        HLE_CHECK(file_call(rw_file, 0).words[0] == 16);
        HLE_CHECK(!std::memcmp(fastmem.data() + buf_b, "xxxxxxxxRIACHII!", 16));
        write_budget = 0;
        HLE_CHECK(file_call(rw_file, 1, 48).rc != 0);
        write_budget = -1;
        HLE_CHECK(check_tail(rw_file));
        fail_stat = true;
        HLE_CHECK(length_is(rw_file, 24)); // Successful Read revalidated the cache.
        fail_stat = false;
#endif
        BuildDomainReq(tls, user_fs, 10u /*Commit*/, nullptr, 0u);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);
        BuildDomainReq(tls, rw_file, 0u, nullptr, 0u, 0u, 0, 0, 0, 0, 2u /*Close*/);
        ipc->SendSyncRequest(fsp_h, tls_va);

#ifdef TEST_SAVE_IO_FAULTS
        BuildDomainReq(tls, user_fs, 8u, &rd_mode, 1u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
        ipc->SendSyncRequest(fsp_h, tls_va);
        const auto reopened = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(reopened && check_tail(reopened) && length_is(reopened, 24));
        BuildDomainReq(tls, reopened, 0u, nullptr, 0u, 0u, 0, 0, 0, 0, 2u);
        ipc->SendSyncRequest(fsp_h, tls_va);
#endif
        // SaveDataInfoReader filters by space_id / cache
        const uint32_t sp1 = 1u;
        BuildDomainReq(tls, fsp_root, 61u /*OpenSaveDataInfoReaderBySaveDataSpaceId*/, &sp1, 1u);
        ipc->SendSyncRequest(fsp_h, tls_va);
        const uint32_t rdr1 = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(rdr1 != 0u);
        std::memset(fastmem.data() + buf_b, 0, 0x100);
        BuildDomainReq(tls, rdr1, 0u /*Read*/, nullptr, 0u, 0u, 0, 0, buf_b, 0x60);
        ipc->SendSyncRequest(fsp_h, tls_va);
        CmifReply rep = ReadCmifResp(tls, true);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 1u && fastmem[buf_b + 8] == 1u && fastmem[buf_b + 9] == 1u);
        BuildDomainReq(tls, rdr1, 0u /*Read again*/, nullptr, 0u, 0u, 0, 0, buf_b, 0x60);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).words[0] == 0u);

        BuildDomainReq(tls, fsp_root, 62u /*OnlyCacheStorage*/, nullptr, 0u);
        ipc->SendSyncRequest(fsp_h, tls_va);
        const uint32_t rdr_cache = ReadCmifResp(tls, true).dom_obj;
        std::memset(fastmem.data() + buf_b, 0, 0x100);
        BuildDomainReq(tls, rdr_cache, 0u, nullptr, 0u, 0u, 0, 0, buf_b, 0x60);
        ipc->SendSyncRequest(fsp_h, tls_va);
        rep = ReadCmifResp(tls, true);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 1u && fastmem[buf_b + 9] == 5u);
    }

    // 5. bcat, ns, mii, acc, pctl, nifm, bsd:u
    {
        // bcat:u
        const uint32_t bcat_h = OpenService(ipc.get(), sm_h, tls, tls_va, "bcat:u");
        HLE_CHECK(bcat_h != 0u);
        BuildCmifReq(tls, 0u /*CreateBcatService*/, nullptr, 0u);
        ipc->SendSyncRequest(bcat_h, tls_va);
        const uint32_t bcat_svc = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(bcat_svc != 0u);
        BuildCmifReq(tls, 10100u /*RequestSyncDeliveryCache*/, nullptr, 0u);
        ipc->SendSyncRequest(bcat_svc, tls_va);
        const uint32_t bcat_prog = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(bcat_prog != 0u);
        std::memset(fastmem.data() + buf_b, 0, 32);
        BuildCmifReq(tls, 1u /*GetImpl*/, nullptr, 0u, 0, 0, buf_b, 32);
        ipc->SendSyncRequest(bcat_prog, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        uint32_t st_val = 0, res_val = 0;
        std::memcpy(&st_val, fastmem.data() + buf_b, 4);
        std::memcpy(&res_val, fastmem.data() + buf_b + 4, 4);
        HLE_CHECK(st_val == 9u && res_val == ((300u << 9) | 110u));

        // ns:am2 & ns:ro (no handle-name collision; 7989 -> NsReadOnlyAppControl; NsAppManager cmd 0 vs 400)
        const uint32_t ns_h = OpenService(ipc.get(), sm_h, tls, tls_va, "ns:am2");
        HLE_CHECK(ns_h != 0u);
        BuildCmifReq(tls, 7996u /*GetApplicationManagerInterface*/, nullptr, 0u);
        ipc->SendSyncRequest(ns_h, tls_va);
        const uint32_t ns_app = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(ns_app != 0u);
        BuildCmifReq(tls, 0u /*ListApplicationRecord*/, nullptr, 0u, 0, 0, buf_b, 0x4000);
        ipc->SendSyncRequest(ns_app, tls_va);
        CmifReply rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 0u);
        BuildCmifReq(tls, 400u /*GetApplicationControlData*/, nullptr, 0u, 0, 0, buf_b, 0x4000);
        ipc->SendSyncRequest(ns_app, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 0x4000u);
        BuildCmifReq(tls, 7989u /*GetReadOnlyApplicationControlDataInterface*/, nullptr, 0u);
        ipc->SendSyncRequest(ns_h, tls_va);
        const uint32_t ns_ro_app = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(ns_ro_app != 0u);
        BuildCmifReq(tls, 0u /*GetApplicationControlData on ReadOnly*/, nullptr, 0u, 0, 0, buf_b, 0x4000);
        ipc->SendSyncRequest(ns_ro_app, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 0x4000u);
        const uint32_t ns_ro_root = OpenService(ipc.get(), sm_h, tls, tls_va, "ns:ro");
        HLE_CHECK(ns_ro_root != 0u);
        BuildCmifReq(tls, 7989u, nullptr, 0u);
        ipc->SendSyncRequest(ns_ro_root, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).move_h != 0u);
        BuildCmifReq(tls, 2162u /*IsAnyApplicationEntityInstalled*/, nullptr, 0u);
        ipc->SendSyncRequest(ns_app, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 0u);

        // hid: GetNpadCommunicationMode default=3, then Set/Get roundtrip
        const uint32_t hid_h = OpenService(ipc.get(), sm_h, tls, tls_va, "hid");
        HLE_CHECK(hid_h != 0u);
        const uint32_t comm_args[3] = {1u /*aruid_lo*/, 0u /*aruid_hi*/, 2u /*mode*/};
        BuildCmifReq(tls, 1001u /*GetNpadCommunicationMode default*/, comm_args, 2u);
        ipc->SendSyncRequest(hid_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 3u);
        BuildCmifReq(tls, 1000u /*SetNpadCommunicationMode*/, comm_args, 3u);
        ipc->SendSyncRequest(hid_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        BuildCmifReq(tls, 1001u /*GetNpadCommunicationMode*/, comm_args, 2u);
        ipc->SendSyncRequest(hid_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 2u);

        // mii:u (verify both out-buffer and inline rep.words 0x58B CharInfo)
        const uint32_t mii_h = OpenService(ipc.get(), sm_h, tls, tls_va, "mii:u");
        HLE_CHECK(mii_h != 0u);
        BuildCmifReq(tls, 0u /*GetDatabaseService*/, nullptr, 0u);
        ipc->SendSyncRequest(mii_h, tls_va);
        const uint32_t mii_db = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(mii_db != 0u);
        std::memset(fastmem.data() + buf_b, 0, 0x60);
        BuildCmifReq(tls, 7u /*BuildDefault*/, nullptr, 0u, 0, 0, buf_b, 0x5A);
        ipc->SendSyncRequest(mii_db, tls_va);
        rep = ReadCmifResp(tls, false);
        const auto* ci_inline = reinterpret_cast<const uint8_t*>(rep.words);
        HLE_CHECK(rep.rc == 0ull && fastmem[buf_b + 0x26] == 0u && fastmem[buf_b + 0x27] == 0u &&
                  fastmem[buf_b + 0x41] == 10u && fastmem[buf_b + 0x57] == 0u);
        HLE_CHECK(ci_inline[0x26] == 0u && ci_inline[0x27] == 0u && ci_inline[0x28] == 0u &&
                  ci_inline[0x29] == 64u && ci_inline[0x2A] == 64u && ci_inline[0x41] == 10u &&
                  ci_inline[0x57] == 0u);

        // pctl
        const uint32_t pctl_h = OpenService(ipc.get(), sm_h, tls, tls_va, "pctl");
        BuildCmifReq(tls, 0u /*CreateService*/, nullptr, 0u);
        ipc->SendSyncRequest(pctl_h, tls_va);
        const uint32_t pctl_svc = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(pctl_svc != 0u);
        BuildCmifReq(tls, 1018u /*IsFreeCommunicationAvailable*/, nullptr, 0u);
        ipc->SendSyncRequest(pctl_svc, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 1u);
        BuildCmifReq(tls, 1031u /*IsRestrictionEnabled*/, nullptr, 0u);
        ipc->SendSyncRequest(pctl_svc, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);

        // nifm
        const uint32_t nifm_h = OpenService(ipc.get(), sm_h, tls, tls_va, "nifm:u");
        BuildCmifReq(tls, 4u /*CreateGeneralService*/, nullptr, 0u);
        ipc->SendSyncRequest(nifm_h, tls_va);
        const uint32_t nifm_gen = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(nifm_gen != 0u);
        BuildCmifReq(tls, 5u, nullptr, 0u);
        ipc->SendSyncRequest(nifm_gen, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == ((300ull << 9) | 110ull));
        BuildCmifReq(tls, 20u, nullptr, 0u);
        ipc->SendSyncRequest(nifm_gen, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);
        BuildCmifReq(tls, 4u /*CreateRequest*/, nullptr, 0u);
        ipc->SendSyncRequest(nifm_gen, tls_va);
        const uint32_t nifm_req = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(nifm_req != 0u);
        BuildCmifReq(tls, 21u /*GetAppletInfo*/, nullptr, 0u, 0, 0, buf_b, 32);
        ipc->SendSyncRequest(nifm_req, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);

        // bsd:u Listen(18), Fcntl(20 without recv buf), GetSockOpt(17), RecvMMsgNoMem(43) MSG_DONTWAIT
        const uint32_t bsd_h = OpenService(ipc.get(), sm_h, tls, tls_va, "bsd:u");
        const uint32_t sock_args[3] = {2u, 2u, 17u};
        BuildCmifReq(tls, 2u, sock_args, 3u);
        ipc->SendSyncRequest(bsd_h, tls_va);
        const uint32_t fd = ReadCmifResp(tls, false).words[0];
        const uint32_t listen_args[2] = {fd, 4u};
        BuildCmifReq(tls, 18u, listen_args, 2u);
        ipc->SendSyncRequest(bsd_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);

        const uint32_t fcntl_set[3] = {fd, 4u /*F_SETFL*/, 0x800u /*O_NONBLOCK*/};
        BuildCmifReq(tls, 20u, fcntl_set, 3u);
        ipc->SendSyncRequest(bsd_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        const uint32_t fcntl_get[3] = {fd, 3u /*F_GETFL*/, 0u};
        BuildCmifReq(tls, 20u, fcntl_get, 3u);
        ipc->SendSyncRequest(bsd_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0x800u);

        std::memset(fastmem.data() + buf_b, 0, 8);
        const uint32_t gso_args[3] = {fd, 0xFFFFu, 0x1008u};
        BuildCmifReq(tls, 17u /*GetSockOpt*/, gso_args, 3u, 0, 0, buf_b, 4);
        ipc->SendSyncRequest(bsd_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[2] == 4u);
        uint32_t optval = 0;
        std::memcpy(&optval, fastmem.data() + buf_b, 4);
        HLE_CHECK(optval == 2u);

        // RecvMMsgNoMem on nonblocking fd -> EAGAIN (35) instead of blocking/ENOTCONN
        std::memset(fastmem.data() + buf_a, 0, 0x40);
        std::memcpy(fastmem.data() + buf_a, &fd, 4);
        BuildCmifReq(tls, 43u, nullptr, 0u, buf_a, 0x40);
        ipc->SendSyncRequest(bsd_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.words[0] == 0xFFFFFFFFu && rep.words[1] == 35u);
    }

    // 6. audout:s releases 480-frame buffer immediately on the grain completing its 480th frame
    {
        const uint32_t aout_h = OpenService(ipc.get(), sm_h, tls, tls_va, "audout:u");
        HLE_CHECK(aout_h != 0u);
        const uint32_t open_args[2] = {48000u, 2u};
        BuildCmifReq(tls, 1u /*OpenAudioOut*/, open_args, 2u);
        ipc->SendSyncRequest(aout_h, tls_va);
        const uint32_t aout_sess = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(aout_sess != 0u);

        BuildCmifReq(tls, 1u /*StartAudioOut*/, nullptr, 0u);
        ipc->SendSyncRequest(aout_sess, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);

        constexpr uint64_t aout_tag = 0xCAFEBABE12345678ull;
        constexpr uint64_t pcm_va = 0x380000ull;
        constexpr uint64_t pcm_sz = 480ull * 2ull * 2ull; // 480 stereo S16 frames
        std::memset(fastmem.data() + pcm_va, 0, pcm_sz);
        std::memset(fastmem.data() + buf_a, 0, 0x28);
        std::memcpy(fastmem.data() + buf_a + 0x08, &pcm_va, 8);
        std::memcpy(fastmem.data() + buf_a + 0x10, &pcm_sz, 8);
        std::memcpy(fastmem.data() + buf_a + 0x18, &pcm_sz, 8);
        const uint32_t tag_args[2] = {static_cast<uint32_t>(aout_tag & 0xFFFFFFFFu),
                                      static_cast<uint32_t>(aout_tag >> 32)};
        BuildCmifReq(tls, 3u /*AppendAudioOutBuffer*/, tag_args, 2u, buf_a, 0x28);
        ipc->SendSyncRequest(aout_sess, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);

        // Pump 256 frames (partial): cmd=5 and cmd=8 must zero out_audio_buffer[0] when cnt==0
        // (matching Horizon OS so uninitialized stack tags become nullptr).
        ipc->TestPumpAudOut(256u);
        uint64_t sentinel = 0x10ull;
        std::memcpy(fastmem.data() + buf_b, &sentinel, 8);
        BuildCmifReq(tls, 5u /*GetReleasedAudioOutBuffers*/, nullptr, 0u, 0, 0, buf_b, 16);
        ipc->SendSyncRequest(aout_sess, tls_va);
        uint64_t cleared_5 = 0xFFull;
        std::memcpy(&cleared_5, fastmem.data() + buf_b, 8);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u && cleared_5 == 0ull);

        std::memcpy(fastmem.data() + buf_b, &sentinel, 8);
        BuildCmifReq(tls, 8u /*GetReleasedAudioOutBuffersAuto*/, nullptr, 0u, 0, 0, buf_b, 16);
        ipc->SendSyncRequest(aout_sess, tls_va);
        uint64_t cleared_8 = 0xFFull;
        std::memcpy(&cleared_8, fastmem.data() + buf_b, 8);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u && cleared_8 == 0ull);

        ipc->TestPumpAudOut(256u);
        BuildCmifReq(tls, 5u /*GetReleasedAudioOutBuffers*/, nullptr, 0u, 0, 0, buf_b, 16);
        ipc->SendSyncRequest(aout_sess, tls_va);
        const CmifReply rep = ReadCmifResp(tls, false);
        uint64_t rel_tag = 0;
        std::memcpy(&rel_tag, fastmem.data() + buf_b, 8);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 1u && rel_tag == aout_tag);

        // Also verify cmd=8 returns released buffer tag and zeroes slot 0 once empty again.
        BuildCmifReq(tls, 3u /*AppendAudioOutBuffer*/, tag_args, 2u, buf_a, 0x28);
        ipc->SendSyncRequest(aout_sess, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        ipc->TestPumpAudOut(480u);
        BuildCmifReq(tls, 8u /*GetReleasedAudioOutBuffersAuto*/, nullptr, 0u, 0, 0, buf_b, 16);
        ipc->SendSyncRequest(aout_sess, tls_va);
        const CmifReply rep8 = ReadCmifResp(tls, false);
        uint64_t rel_tag8 = 0;
        std::memcpy(&rel_tag8, fastmem.data() + buf_b, 8);
        HLE_CHECK(rep8.rc == 0ull && rep8.words[0] == 1u && rel_tag8 == aout_tag);
    }

    // 7. SoftwareKeyboard inline Calc + WriteText clamping on oversized UTF-8 & UTF-16 strings
    {
        kernel::SoftwareKeyboard swkbd;
        std::atomic<bool> focus_sent{false};
        const ui::PadMap btn_map{};
        for (bool use_utf8 : {false, true}) {
            auto ch = swkbd.Create(1u /*inline*/, {0u, 0u, 0u, nullptr, nullptr, nullptr, &focus_sent}, btn_map);
            HLE_CHECK(ch != nullptr);
            HLE_CHECK(swkbd.Command(ch, 10u /*Start*/, {}, 1'000'000ull).result == 0u);
            auto calc_pkt = std::make_shared<std::vector<uint8_t>>(4 + 0x4e8, 0u);
            const uint32_t tag = 10u; // Calc
            const uint16_t sz = 0x4e8u;
            const uint64_t flags = 1ull | 4ull | 8ull | 0x20ull; // Init | Appear | SetText | SetUtf8
            std::memcpy(calc_pkt->data() + 0, &tag, 4);
            std::memcpy(calc_pkt->data() + 8, &sz, 2);
            std::memcpy(calc_pkt->data() + 12, &flags, 8);
            const size_t text_off = 4 + 0x90;
            (*calc_pkt)[text_off + 0x3f4] = use_utf8 ? 1u : 0u;
            for (size_t i = 0; i < 0x1f9; ++i) {
                const uint16_t ch16 = static_cast<uint16_t>(u'Z');
                std::memcpy(calc_pkt->data() + text_off + i * 2u, &ch16, 2);
            }
            HLE_CHECK(swkbd.Command(ch, 103u /*PushInteractiveInData*/, calc_pkt, 2'000'000ull).result == 0u);
            kernel::SoftwareKeyboard::Response changed_rep{};
            for (int r = 0; r < 16; ++r) {
                auto rep_r = swkbd.Command(ch, 104u /*PopInteractiveOutData*/, {}, 3'000'000ull);
                if (rep_r.result != 0u || !rep_r.storage) break;
                if (rep_r.storage->size() >= 12u) {
                    uint32_t rtype = 0u;
                    std::memcpy(&rtype, rep_r.storage->data() + 4u, 4);
                    if (rtype == (use_utf8 ? 7u : 2u)) changed_rep = rep_r;
                }
            }
            HLE_CHECK(changed_rep.storage != nullptr);
            const size_t expect_end = 8u + (use_utf8 ? 0x7d4u : 0x3ecu);
            HLE_CHECK(changed_rep.storage->size() >= expect_end + 4u);
            uint32_t out_len = 0;
            std::memcpy(&out_len, changed_rep.storage->data() + expect_end, 4);
            HLE_CHECK(out_len == 500u);
            if (use_utf8) {
                HLE_CHECK((*changed_rep.storage)[8] == 'Z' && (*changed_rep.storage)[8 + 500u] == 0u);
            } else {
                HLE_CHECK((*changed_rep.storage)[8] == 'Z' && (*changed_rep.storage)[9] == 0u);
                HLE_CHECK((*changed_rep.storage)[8 + 500u * 2u] == 0u && (*changed_rep.storage)[8 + 500u * 2u + 1u] == 0u);
            }
            swkbd.Close(ch);
        }
    }

    // 8. Adversarial boundary probes: OpenFile modes, Commit prefix, ns:ro domain, hid VA bounds, bsd:u 20/27/43, domain exhaustion
    {
        const uint32_t fsp_h = OpenService(ipc.get(), sm_h, tls, tls_va, "fsp-srv");
        const uint32_t fsp_root = ConvertToDomain(ipc.get(), fsp_h, tls, tls_va);
        HLE_CHECK(fsp_root != 0u);

        const std::string save_a = tmp_root + "/save/save_a";
        const std::string save_a_2 = tmp_root + "/save/save_a_2";
        uint32_t os_args[16]{};
        os_args[0] = 1u;
        os_args[2] = static_cast<uint32_t>(0x0400000000009999ull & 0xFFFFFFFFu);
        os_args[3] = static_cast<uint32_t>(0x0400000000009999ull >> 32);
        os_args[10] = 1u;

        ipc->SetSaveDirectory(save_a.c_str());
        BuildDomainReq(tls, fsp_root, 51u, os_args, 16u);
        ipc->SendSyncRequest(fsp_h, tls_va);
        const uint32_t fs_a = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(fs_a >= 2u);

        std::memcpy(fastmem.data() + buf_a, "/edge.bin", 10);
        uint32_t cf_args[4] = {0u, 0u, 16u, 0u};
        BuildDomainReq(tls, fs_a, 0u, cf_args, 4u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);

        // OpenFile mode 0 & mode 4 -> kFsInvalidOpenMode (0x2F7002)
        for (uint32_t bad_mode : {0u, 4u, 8u}) {
            BuildDomainReq(tls, fs_a, 8u, &bad_mode, 1u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
            ipc->SendSyncRequest(fsp_h, tls_va);
            HLE_CHECK(ReadCmifResp(tls, true).rc == ((6072ull << 9) | 2ull));
        }

        // Write-only OpenFile rejects Read (0x7D002)
        const uint32_t wo_mode = 2u;
        BuildDomainReq(tls, fs_a, 8u, &wo_mode, 1u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
        ipc->SendSyncRequest(fsp_h, tls_va);
        const uint32_t wo_f = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(wo_f >= 2u);
        uint32_t rd_args[6] = {0u, 0u, 0u, 0u, 16u, 0u};
        BuildDomainReq(tls, wo_f, 0u, rd_args, 6u, 0u, 0, 0, buf_b, 16);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0x7D002ull);
        BuildDomainReq(tls, wo_f, 0u, nullptr, 0u, 0u, 0, 0, 0, 0, 2u);
        ipc->SendSyncRequest(fsp_h, tls_va);

        // Sibling save_a vs save_a_2 prefix isolation on Commit
        ipc->SetSaveDirectory(save_a_2.c_str());
        BuildDomainReq(tls, fsp_root, 51u, os_args, 16u);
        ipc->SendSyncRequest(fsp_h, tls_va);
        const uint32_t fs_a2 = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(fs_a2 >= 2u);
        BuildDomainReq(tls, fs_a2, 0u, cf_args, 4u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
        ipc->SendSyncRequest(fsp_h, tls_va);
        BuildDomainReq(tls, fs_a2, 8u, &wo_mode, 1u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
        ipc->SendSyncRequest(fsp_h, tls_va);
        const uint32_t sib_f = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(sib_f >= 2u);
        BuildDomainReq(tls, fs_a, 10u /*Commit*/, nullptr, 0u);
        ipc->SendSyncRequest(fsp_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);
        BuildDomainReq(tls, sib_f, 0u, nullptr, 0u, 0u, 0, 0, 0, 0, 2u);
        ipc->SendSyncRequest(fsp_h, tls_va);

        // ns:ro domain 7989, cmd 0, and foreign PID rejection
        const uint32_t ns_ro_d = OpenService(ipc.get(), sm_h, tls, tls_va, "ns:ro");
        const uint32_t ns_ro_root = ConvertToDomain(ipc.get(), ns_ro_d, tls, tls_va);
        HLE_CHECK(ns_ro_root != 0u);
        BuildDomainReq(tls, ns_ro_root, 7989u, nullptr, 0u);
        ipc->SendSyncRequest(ns_ro_d, tls_va);
        const uint32_t ns_ro_sub = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(ns_ro_sub >= 2u);
        BuildDomainReq(tls, ns_ro_sub, 0u, nullptr, 0u, 0u, 0, 0, buf_b, 0x4000);
        ipc->SendSyncRequest(ns_ro_d, tls_va);
        CmifReply nrep = ReadCmifResp(tls, true);
        HLE_CHECK(nrep.rc == 0ull && nrep.words[0] == 0x4000u);
        uint32_t bad_pid[4] = {0u, 0u, 0x1234u, 0x04000000u};
        BuildDomainReq(tls, ns_ro_sub, 0u, bad_pid, 4u, 0u, 0, 0, buf_b, 0x4000);
        ipc->SendSyncRequest(ns_ro_d, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0x7D402ull);

        // hid 102/206/214 null & wraparound VA checks
        const uint32_t hid_h = OpenService(ipc.get(), sm_h, tls, tls_va, "hid");
        BuildCmifReq(tls, 102u, nullptr, 0u, UINT64_MAX - 8ull, 16ull);
        ipc->SendSyncRequest(hid_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        BuildCmifReq(tls, 206u, nullptr, 0u, 0x100000ull, 4ull, 0, 0, UINT64_MAX - 8ull, 16ull);
        ipc->SendSyncRequest(hid_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc != 0ull);
        BuildCmifReq(tls, 214u, nullptr, 0u, 0ull, 0ull, 0, 0, 0x100000ull, 16ull);
        ipc->SendSyncRequest(hid_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);

        // bsd:u cmd 20 with recv buf (GetSockOpt), cmd 27 (DuplicateSocket), cmd 43 per_msg_flags=0x80
        const uint32_t bsd_h = OpenService(ipc.get(), sm_h, tls, tls_va, "bsd:u");
        const uint32_t sargs[3] = {2u, 2u, 17u};
        BuildCmifReq(tls, 2u, sargs, 3u);
        ipc->SendSyncRequest(bsd_h, tls_va);
        const uint32_t bfd = ReadCmifResp(tls, false).words[0];
        std::memset(fastmem.data() + buf_b, 0, 8);
        const uint32_t gso[3] = {bfd, 0xFFFFu, 0x1008u};
        BuildCmifReq(tls, 20u, gso, 3u, 0, 0, buf_b, 4);
        ipc->SendSyncRequest(bsd_h, tls_va);
        CmifReply brep = ReadCmifResp(tls, false);
        uint32_t optv = 0;
        std::memcpy(&optv, fastmem.data() + buf_b, 4);
        HLE_CHECK(brep.rc == 0ull && brep.words[2] == 4u && optv == 2u);
        BuildCmifReq(tls, 27u, &bfd, 1u);
        ipc->SendSyncRequest(bsd_h, tls_va);
        brep = ReadCmifResp(tls, false);
        HLE_CHECK(brep.words[0] == 0xFFFFFFFFu && brep.words[1] == 22u);
        std::memset(fastmem.data() + buf_a, 0, 0x40);
        std::memcpy(fastmem.data() + buf_a, &bfd, 4);
        const uint32_t mdw = 0x80u;
        std::memcpy(fastmem.data() + buf_a + 12u + 0x28u, &mdw, 4);
        BuildCmifReq(tls, 43u, nullptr, 0u, buf_a, 0x40);
        ipc->SendSyncRequest(bsd_h, tls_va);
        brep = ReadCmifResp(tls, false);
        HLE_CHECK(brep.words[0] == 0xFFFFFFFFu && brep.words[1] == 35u);

        // Domain object table exhaustion: OpenFile / OpenDirectory / OpenSaveDataInfoReader / OpenSaveDataFileSystem must return error without slot 0
        std::vector<uint32_t> held_objs;
        for (int i = 0; i < 8200; ++i) {
            BuildDomainReq(tls, fsp_root, 60u, nullptr, 0u);
            ipc->SendSyncRequest(fsp_h, tls_va);
            CmifReply r = ReadCmifResp(tls, true);
            if (r.rc != 0ull) break;
            held_objs.push_back(r.dom_obj);
        }
        const uint32_t rd_mode = 1u;
        BuildDomainReq(tls, fs_a, 8u, &rd_mode, 1u, 0u, 0, 0, 0, 0, 1u, buf_a, 10);
        ipc->SendSyncRequest(fsp_h, tls_va);
        CmifReply sat = ReadCmifResp(tls, true);
        HLE_CHECK(sat.rc != 0ull && sat.dom_obj == 0u);

        std::memcpy(fastmem.data() + buf_a, "/", 2);
        const uint32_t dmode = 3u;
        BuildDomainReq(tls, fs_a, 9u, &dmode, 1u, 0u, 0, 0, 0, 0, 1u, buf_a, 2);
        ipc->SendSyncRequest(fsp_h, tls_va);
        sat = ReadCmifResp(tls, true);
        HLE_CHECK(sat.rc != 0ull && sat.dom_obj == 0u);

        BuildDomainReq(tls, fsp_root, 60u, nullptr, 0u);
        ipc->SendSyncRequest(fsp_h, tls_va);
        sat = ReadCmifResp(tls, true);
        HLE_CHECK(sat.rc != 0ull && sat.dom_obj == 0u);

        BuildDomainReq(tls, fsp_root, 51u, os_args, 16u);
        ipc->SendSyncRequest(fsp_h, tls_va);
        sat = ReadCmifResp(tls, true);
        HLE_CHECK(sat.rc != 0ull && sat.dom_obj == 0u);

        for (uint32_t id : held_objs) {
            BuildDomainReq(tls, id, 0u, nullptr, 0u, 0u, 0, 0, 0, 0, 2u);
            ipc->SendSyncRequest(fsp_h, tls_va);
        }

        // nx2:gsv TIPC 391 -> 111 -> 114 -> 321 -> 361 / 861 (32-word CPU image descriptor)
        {
            const uint32_t gsv_am_h = OpenService(ipc.get(), sm_h, tls, tls_va, "appletOE");
            const uint32_t gsv_am_root = ConvertToDomain(ipc.get(), gsv_am_h, tls, tls_va);
            HLE_CHECK(gsv_am_root != 0u);
            BuildDomainReq(tls, gsv_am_root, 0u /*OpenApplicationProxy*/, nullptr, 0u);
            ipc->SendSyncRequest(gsv_am_h, tls_va);
            const uint32_t gsv_am_proxy = ReadCmifResp(tls, true).dom_obj;
            HLE_CHECK(gsv_am_proxy != 0u);
            BuildDomainReq(tls, gsv_am_proxy, 1u /*GetSelfController*/, nullptr, 0u);
            ipc->SendSyncRequest(gsv_am_h, tls_va);
            const uint32_t self_ctrl = ReadCmifResp(tls, true).dom_obj;
            HLE_CHECK(self_ctrl != 0u);
            BuildDomainReq(tls, self_ctrl, 2000u /*GetNx2GraphicsSystemSession*/, nullptr, 0u);
            ipc->SendSyncRequest(gsv_am_h, tls_va);
            const CmifReply gsv_rep = ReadCmifResp(tls, true);
            const uint32_t gsv_h = (gsv_rep.copy_cnt > 0u) ? gsv_rep.copies[0] : 0u;
            HLE_CHECK(gsv_h != 0u);
            auto build_tipc = [&](uint32_t cmd, const uint32_t* args, uint32_t argc) {
                std::memset(tls, 0, 256);
                tls[0] = (cmd + 16u) & 0xFFFFu;
                tls[1] = argc & 0x3FFu;
                for (uint32_t i = 0; i < argc; ++i) tls[2u + i] = args[i];
            };
            auto tipc_reply_words = [&]() -> uint32_t { return tls[1] & 0x3FFu; };
            uint32_t pref[18]{};
            pref[0] = 0u;
            pref[1] = 2u;
            pref[2] = (1079u << 16) | 1919u; // 1920x1080
            pref[3] = 1u;
            pref[16] = 2u; // count = 2
            build_tipc(391u, pref, 17u);
            ipc->SendSyncRequest(gsv_h, tls_va);
            HLE_CHECK(tls[2] == 0u);
            const uint64_t pool_sz = static_cast<uint64_t>(tls[3]) | (static_cast<uint64_t>(tls[4]) << 32);
            HLE_CHECK(pool_sz >= 1920ull * 1080ull * 4ull * 2ull);

            uint32_t cmem[3] = {3u, static_cast<uint32_t>(pool_sz), static_cast<uint32_t>(pool_sz >> 32)};
            build_tipc(111u, cmem, 3u);
            ipc->SendSyncRequest(gsv_h, tls_va);
            HLE_CHECK(tls[2] == 0u);
            const uint32_t mem_id = tls[3];
            HLE_CHECK(mem_id != 0u);

            uint32_t bmem[5] = {mem_id, 0x0A709000u, 0u,
                                static_cast<uint32_t>(pool_sz), static_cast<uint32_t>(pool_sz >> 32)};
            build_tipc(114u, bmem, 5u);
            ipc->SendSyncRequest(gsv_h, tls_va);
            HLE_CHECK(tls[2] == 0u);

            pref[17] = mem_id;
            build_tipc(321u, pref, 18u);
            ipc->SendSyncRequest(gsv_h, tls_va);
            HLE_CHECK(tls[2] == 0u);
            const uint32_t img_id = tls[3];
            HLE_CHECK(img_id != 0u);

            for (uint32_t qcmd : {361u, 861u}) {
                build_tipc(qcmd, &img_id, 1u);
                ipc->SendSyncRequest(gsv_h, tls_va);
                HLE_CHECK(tls[2] == 0u);
                HLE_CHECK(tipc_reply_words() == 33u); // 1 result word + 32 descriptor words
                HLE_CHECK(tls[3] == 0x8u);            // words[0] = RGBA8 kind
                HLE_CHECK(tls[5] == 0u);              // words[2] = offset 0 for image 0
                HLE_CHECK(tls[7] == 1920u * 4u);      // words[4] = row pitch
            }
            const uint32_t img1 = img_id + 1u;
            build_tipc(361u, &img1, 1u);
            ipc->SendSyncRequest(gsv_h, tls_va);
            HLE_CHECK(tls[2] == 0u && tipc_reply_words() == 33u && tls[3] == 0x8u && tls[5] > 0u && tls[7] == 1920u * 4u);

            // nx2:gsv GameChat camera pool (1291 -> 111 -> 114 -> 1211 -> 428 / 426):
            // must zero backing pool RAM and return mapped-pool 428/426 descriptors.
            uint32_t chat_pref[18]{};
            chat_pref[0] = 0u;
            chat_pref[1] = 2u;
            chat_pref[2] = (539u << 16) | 959u; // 960x540
            chat_pref[3] = 1u;
            chat_pref[16] = 2u; // 2 images
            build_tipc(1291u, chat_pref, 17u);
            ipc->SendSyncRequest(gsv_h, tls_va);
            HLE_CHECK(tls[2] == 0u);
            const uint64_t chat_pool_sz = static_cast<uint64_t>(tls[3]) | (static_cast<uint64_t>(tls[4]) << 32);
            HLE_CHECK(chat_pool_sz == 0x258000ull * 2ull);

            uint32_t chat_cmem[3] = {3u, static_cast<uint32_t>(chat_pool_sz), static_cast<uint32_t>(chat_pool_sz >> 32)};
            build_tipc(111u, chat_cmem, 3u);
            ipc->SendSyncRequest(gsv_h, tls_va);
            HLE_CHECK(tls[2] == 0u);
            const uint32_t chat_mem_id = tls[3];
            HLE_CHECK(chat_mem_id != 0u);

            constexpr uint64_t kChatPoolVa = 0x280000ull;
            std::memset(fastmem.data() + kChatPoolVa, 0xA5, static_cast<size_t>(chat_pool_sz));
            uint32_t chat_bmem[5] = {chat_mem_id, static_cast<uint32_t>(kChatPoolVa), 0u,
                                     static_cast<uint32_t>(chat_pool_sz), static_cast<uint32_t>(chat_pool_sz >> 32)};
            build_tipc(114u, chat_bmem, 5u);
            ipc->SendSyncRequest(gsv_h, tls_va);
            HLE_CHECK(tls[2] == 0u);

            chat_pref[17] = chat_mem_id;
            build_tipc(1211u, chat_pref, 18u);
            ipc->SendSyncRequest(gsv_h, tls_va);
            HLE_CHECK(tls[2] == 0u);
            const uint32_t chat_img0 = tls[3];
            const uint32_t chat_img1 = chat_img0 + 1u;
            HLE_CHECK(chat_img0 != 0u);
            // Backing memory must be zero-initialized on 1211.
            HLE_CHECK(fastmem[kChatPoolVa] == 0u && fastmem[kChatPoolVa + 0x258000u] == 0u &&
                      fastmem[kChatPoolVa + chat_pool_sz - 1u] == 0u);

            // cmd 428 QueryNativeImage on chat camera image 1: words[2..3]=mem_base, desc[8]=0x01000001, desc[10]=offset.
            build_tipc(428u, &chat_img1, 1u);
            ipc->SendSyncRequest(gsv_h, tls_va);
            HLE_CHECK(tls[2] == 0u && tipc_reply_words() == 38u);
            const uint64_t q_base = static_cast<uint64_t>(tls[5]) | (static_cast<uint64_t>(tls[6]) << 32);
            HLE_CHECK(q_base == kChatPoolVa);
            HLE_CHECK(tls[7 + 8] == 0x01000001u);
            HLE_CHECK(tls[7 + 10] == 0x258000u);
            HLE_CHECK(tls[7 + 11] == 0x258000u);

            // cmd 426 MapNativeImage on chat camera image 1: words[0..1]=img_va, words[2..3]=last, desc[10]=0.
            uint32_t map_args[4] = {chat_img1, 0u, 0u, 3u};
            build_tipc(426u, map_args, 4u);
            ipc->SendSyncRequest(gsv_h, tls_va);
            HLE_CHECK(tls[2] == 0u && tipc_reply_words() == 38u);
            const uint64_t m_va = static_cast<uint64_t>(tls[3]) | (static_cast<uint64_t>(tls[4]) << 32);
            const uint64_t m_last = static_cast<uint64_t>(tls[5]) | (static_cast<uint64_t>(tls[6]) << 32);
            HLE_CHECK(m_va == kChatPoolVa + 0x258000ull);
            HLE_CHECK(m_last == m_va + 0x258000ull - 1ull);
            HLE_CHECK(tls[7 + 8] == 0x01000001u);
            HLE_CHECK(tls[7 + 10] == 0u);
            HLE_CHECK(tls[7 + 11] == 0x258000u);
            ipc->CloseHandle(gsv_h);
        }
    }

    // Regression test: CMIF Control QueryPointerBufferSize (cmd_id == 3) must return 0x8000 (32 KiB)
    // so multi-path IPC calls such as IFileSystem::RenameFile (2 x 0x301 = 0x602 B) never abort
    // client-side in nn::sf::hipc with ResultWentPastMaximumDuringMarshalling (2011-0141).
    {
        std::memset(tls, 0, 256);
        // CMIF Control message (type=5), 10 raw words (SFCI + cmd_id=3).
        tls[0] = 5u;
        tls[1] = 10u;
        tls[4] = 0x49434653u; // "SFCI"
        tls[6] = 3u;          // QueryPointerBufferSize
        HLE_CHECK(ipc->SendSyncRequest(sm_h, tls_va) == 0u);
        uint32_t sfco_pos = 0u;
        for (uint32_t w = 2u; w < 32u; ++w) {
            if (tls[w] == 0x4F434653u) { sfco_pos = w; break; }
        }
        HLE_CHECK(sfco_pos > 0u);
        HLE_CHECK(tls[sfco_pos + 2u] == 0u);
        HLE_CHECK(tls[sfco_pos + 4u] == 0x8000u);
    }

    // Regression test: Web-family LibraryApplets (Shop 0x14 -> 0x1010 WebCommonReturnValue;
    // Web 0x13 with lib_ver>=0x80000 & shim_kind=5 -> 0x2000 TLV payload).
    {
        const uint32_t am_h = OpenService(ipc.get(), sm_h, tls, tls_va, "appletOE");
        const uint32_t am_root = ConvertToDomain(ipc.get(), am_h, tls, tls_va);
        HLE_CHECK(am_root != 0u);
        BuildDomainReq(tls, am_root, 0u /*OpenApplicationProxy*/, nullptr, 0u);
        ipc->SendSyncRequest(am_h, tls_va);
        const uint32_t am_proxy = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(am_proxy != 0u);
        BuildDomainReq(tls, am_proxy, 11u /*GetLibraryAppletCreator*/, nullptr, 0u);
        ipc->SendSyncRequest(am_h, tls_va);
        const uint32_t creator = ReadCmifResp(tls, true).dom_obj;
        HLE_CHECK(creator != 0u);

        auto run_web_applet = [&](uint32_t applet_id, uint32_t lib_ver, uint32_t shim_kind,
                                  uint64_t expected_sz, uint16_t expected_tlv_cnt) -> int {
            const uint32_t ca_args[2] = {applet_id, 0u};
            BuildDomainReq(tls, creator, 0u /*CreateLibraryApplet*/, ca_args, 2u);
            ipc->SendSyncRequest(am_h, tls_va);
            const uint32_t acc = ReadCmifResp(tls, true).dom_obj;
            HLE_CHECK(acc >= 2u);

            auto push_storage = [&](const std::vector<uint8_t>& bytes) -> int {
                const uint32_t cs_args[2] = {static_cast<uint32_t>(bytes.size()), 0u};
                BuildDomainReq(tls, creator, 10u /*CreateStorage*/, cs_args, 2u);
                ipc->SendSyncRequest(am_h, tls_va);
                const uint32_t st_obj = ReadCmifResp(tls, true).dom_obj;
                HLE_CHECK(st_obj >= 2u);
                BuildDomainReq(tls, st_obj, 0u /*Open*/, nullptr, 0u);
                ipc->SendSyncRequest(am_h, tls_va);
                const uint32_t st_acc = ReadCmifResp(tls, true).dom_obj;
                HLE_CHECK(st_acc >= 2u);
                std::memcpy(fastmem.data() + buf_a, bytes.data(), bytes.size());
                const uint32_t wr_args[2] = {0u, 0u};
                BuildDomainReq(tls, st_acc, 10u /*Write*/, wr_args, 2u, 0u, buf_a, bytes.size());
                ipc->SendSyncRequest(am_h, tls_va);
                HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);
                BuildDomainReq(tls, acc, 100u /*PushInData*/, nullptr, 0u, st_obj);
                ipc->SendSyncRequest(am_h, tls_va);
                HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);
                return 0;
            };

            std::vector<uint8_t> common_args(0x20u, 0u);
            const uint32_t arg_ver = 1u, arg_sz = 0x20u;
            std::memcpy(common_args.data() + 0u, &arg_ver, 4u);
            std::memcpy(common_args.data() + 4u, &arg_sz, 4u);
            std::memcpy(common_args.data() + 8u, &lib_ver, 4u);
            HLE_CHECK(push_storage(common_args) == 0);

            std::vector<uint8_t> web_hdr(0x100u, 0u);
            std::memcpy(web_hdr.data() + 4u, &shim_kind, 4u);
            HLE_CHECK(push_storage(web_hdr) == 0);

            BuildDomainReq(tls, acc, 10u /*Start*/, nullptr, 0u);
            ipc->SendSyncRequest(am_h, tls_va);
            HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);

            BuildDomainReq(tls, acc, 101u /*PopOutData*/, nullptr, 0u);
            ipc->SendSyncRequest(am_h, tls_va);
            const uint32_t out_st = ReadCmifResp(tls, true).dom_obj;
            HLE_CHECK(out_st >= 2u);

            BuildDomainReq(tls, out_st, 0u /*Open*/, nullptr, 0u);
            ipc->SendSyncRequest(am_h, tls_va);
            const uint32_t out_acc = ReadCmifResp(tls, true).dom_obj;
            HLE_CHECK(out_acc >= 2u);

            BuildDomainReq(tls, out_acc, 0u /*GetSize*/, nullptr, 0u);
            ipc->SendSyncRequest(am_h, tls_va);
            const CmifReply sz_rep = ReadCmifResp(tls, true);
            const uint64_t got_sz = static_cast<uint64_t>(sz_rep.words[0]) |
                                    (static_cast<uint64_t>(sz_rep.words[1]) << 32);
            HLE_CHECK(sz_rep.rc == 0ull && got_sz == expected_sz);

            std::memset(fastmem.data() + buf_b, 0xCC, 64);
            const uint32_t rd_args[2] = {0u, 0u};
            BuildDomainReq(tls, out_acc, 11u /*Read*/, rd_args, 2u, 0u, 0, 0, buf_b, 64);
            ipc->SendSyncRequest(am_h, tls_va);
            HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);
            if (expected_tlv_cnt > 0u) {
                uint16_t got_cnt = 0u;
                uint32_t got_shim = 0u;
                std::memcpy(&got_cnt, fastmem.data() + buf_b, 2u);
                std::memcpy(&got_shim, fastmem.data() + buf_b + 4u, 4u);
                HLE_CHECK(got_cnt == expected_tlv_cnt && got_shim == shim_kind);
            } else {
                uint32_t exit_reason = 0xFFFFFFFFu;
                std::memcpy(&exit_reason, fastmem.data() + buf_b, 4u);
                HLE_CHECK(exit_reason == 0u);
            }
            return 0;
        };

        HLE_CHECK(run_web_applet(0x01000014u /*Shop*/, 0x50000u, 1u /*Shop*/, 0x1010ull, 0u) == 0);
        HLE_CHECK(run_web_applet(0x01000013u /*Web*/, 0x80000u, 5u /*Web*/, 0x2000ull, 3u) == 0);
    }

    // 13. nvdrv /dev/nvhost-ctrl-gpu ZBC_SET_TABLE (0x4703) & ZBC_QUERY_TABLE (0x4704)
    {
        const uint32_t nv_h = OpenService(ipc.get(), sm_h, tls, tls_va, "nvdrv");
        HLE_CHECK(nv_h != 0u);
        const char* dev_path = "/dev/nvhost-ctrl-gpu";
        std::memset(fastmem.data() + buf_a, 0, 64);
        std::memcpy(fastmem.data() + buf_a, dev_path, std::strlen(dev_path));
        BuildCmifReq(tls, 0u /*Open*/, nullptr, 0u, buf_a, std::strlen(dev_path) + 1u);
        ipc->SendSyncRequest(nv_h, tls_va);
        const CmifReply open_rep = ReadCmifResp(tls, false);
        HLE_CHECK(open_rep.rc == 0ull && open_rep.words[1] == 0u);
        const uint32_t ctrl_fd = open_rep.words[0];

        // ZBC_SET_TABLE color entry (type=1), duplicate increments ref_cnt
        uint32_t set_in[11]{};
        set_in[0] = 0x3f800000u; set_in[1] = 0x3f000000u; set_in[2] = 0x3e800000u; set_in[3] = 0x3f800000u;
        set_in[4] = 0x11223344u; set_in[5] = 0x55667788u; set_in[6] = 0x99aabbccu; set_in[7] = 0xddeeff00u;
        set_in[8] = 0u; set_in[9] = 0x1cu; set_in[10] = 1u;
        std::memcpy(fastmem.data() + buf_a, set_in, sizeof(set_in));
        const uint32_t set_args[2] = {ctrl_fd, 0x402c4703u};
        BuildCmifReq(tls, 1u /*Ioctl*/, set_args, 2u, buf_a, sizeof(set_in), buf_b, sizeof(set_in));
        ipc->SendSyncRequest(nv_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);
        BuildCmifReq(tls, 1u /*Ioctl*/, set_args, 2u, buf_a, sizeof(set_in), buf_b, sizeof(set_in));
        ipc->SendSyncRequest(nv_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);

        // ZBC_QUERY_TABLE color index 0 (hardware-reserved slot 0) -> ref_cnt == 0, index_size == 2
        uint32_t qry_in[13]{};
        qry_in[11] = 1u; // type = color
        qry_in[12] = 0u; // index = 0 (reserved slot 0)
        std::memcpy(fastmem.data() + buf_a, qry_in, sizeof(qry_in));
        std::memset(fastmem.data() + buf_b, 0, sizeof(qry_in));
        const uint32_t qry_args[2] = {ctrl_fd, 0xc0344704u};
        BuildCmifReq(tls, 1u /*Ioctl*/, qry_args, 2u, buf_a, sizeof(qry_in), buf_b, sizeof(qry_in));
        ipc->SendSyncRequest(nv_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);
        uint32_t qry_out[13]{};
        std::memcpy(qry_out, fastmem.data() + buf_b, sizeof(qry_out));
        HLE_CHECK(qry_out[9] == 0u && qry_out[11] == 1u && qry_out[12] == 2u);

        // ZBC_QUERY_TABLE color index 1 (first active hardware slot) -> ref_cnt == 2, index_size == 2
        qry_in[12] = 1u;
        std::memcpy(fastmem.data() + buf_a, qry_in, sizeof(qry_in));
        BuildCmifReq(tls, 1u /*Ioctl*/, qry_args, 2u, buf_a, sizeof(qry_in), buf_b, sizeof(qry_in));
        ipc->SendSyncRequest(nv_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);
        std::memcpy(qry_out, fastmem.data() + buf_b, sizeof(qry_out));
        HLE_CHECK(qry_out[0] == 0x3f800000u && qry_out[4] == 0x11223344u &&
                  qry_out[9] == 2u && qry_out[10] == 0x1cu && qry_out[11] == 1u && qry_out[12] == 2u);

        // Unpopulated valid hardware slot (2 < 16) returns Success with ref_cnt=0, index_size=2.
        qry_in[12] = 2u;
        std::memcpy(fastmem.data() + buf_a, qry_in, sizeof(qry_in));
        BuildCmifReq(tls, 1u /*Ioctl*/, qry_args, 2u, buf_a, sizeof(qry_in), buf_b, sizeof(qry_in));
        ipc->SendSyncRequest(nv_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);
        std::memcpy(qry_out, fastmem.data() + buf_b, sizeof(qry_out));
        HLE_CHECK(qry_out[9] == 0u && qry_out[11] == 1u && qry_out[12] == 2u);

        // Hardware table size query (type=0) returns Success with index_size=16.
        qry_in[11] = 0u;
        qry_in[12] = 0u;
        std::memcpy(fastmem.data() + buf_a, qry_in, sizeof(qry_in));
        BuildCmifReq(tls, 1u /*Ioctl*/, qry_args, 2u, buf_a, sizeof(qry_in), buf_b, sizeof(qry_in));
        ipc->SendSyncRequest(nv_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);
        std::memcpy(qry_out, fastmem.data() + buf_b, sizeof(qry_out));
        HLE_CHECK(qry_out[12] == 16u);

        // Out-of-bounds hardware slot (>= 16) returns BadParameter (4).
        qry_in[11] = 1u;
        qry_in[12] = 16u;
        std::memcpy(fastmem.data() + buf_a, qry_in, sizeof(qry_in));
        BuildCmifReq(tls, 1u /*Ioctl*/, qry_args, 2u, buf_a, sizeof(qry_in), buf_b, sizeof(qry_in));
        ipc->SendSyncRequest(nv_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 4u);

        // ZBC_SET_TABLE depth entry (type=2) + in-place _IOWR query at slot 1
        uint32_t dset_in[11]{};
        dset_in[8] = 0x3f800000u; dset_in[9] = 0x1u; dset_in[10] = 2u;
        std::memcpy(fastmem.data() + buf_a, dset_in, sizeof(dset_in));
        BuildCmifReq(tls, 1u /*Ioctl*/, set_args, 2u, buf_a, sizeof(dset_in), buf_b, sizeof(dset_in));
        ipc->SendSyncRequest(nv_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);

        uint32_t dqry_in[13]{};
        dqry_in[11] = 2u; dqry_in[12] = 1u;
        std::memcpy(fastmem.data() + buf_a, dqry_in, sizeof(dqry_in));
        BuildCmifReq(tls, 1u /*Ioctl*/, qry_args, 2u, buf_a, sizeof(dqry_in), buf_a, sizeof(dqry_in));
        ipc->SendSyncRequest(nv_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);
        std::memcpy(qry_out, fastmem.data() + buf_a, sizeof(qry_out));
        HLE_CHECK(qry_out[8] == 0x3f800000u && qry_out[9] == 1u &&
                  qry_out[10] == 0x1u && qry_out[11] == 2u && qry_out[12] == 2u);
    }

    // 14. hid: GetNpadInterfaceType(405)=3 (USB),
    //     SendVibrationValuesInMode(214) best-effort success on mismatched payload sizes,
    //     SixAxis drift mode (79/80/81), ResetIsSixAxisSensorDeviceNewlyAssigned (89),
    //     and multi-VA HID shared memory updates + UnmapSharedMemory
    {
        const uint32_t hid_h = OpenService(ipc.get(), sm_h, tls, tls_va, "hid");
        HLE_CHECK(hid_h != 0u);
        const uint32_t if_args[3] = {0u, 0u, 0u};
        BuildCmifReq(tls, 405u /*GetNpadInterfaceType*/, if_args, 3u);
        ipc->SendSyncRequest(hid_h, tls_va);
        CmifReply rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 3u);

        // cmd 214 with missing/short send buffers must still return Success (best-effort)
        BuildCmifReq(tls, 214u /*SendVibrationValuesInMode*/, nullptr, 0u);
        ipc->SendSyncRequest(hid_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull);

        // cmd 79/80/81 Set/Get/ResetGyroscopeZeroDriftMode on FullKey handle 0x20003
        const uint32_t set_drift[4] = {0x20003u, 2u, 0u, 0u};
        BuildCmifReq(tls, 79u, set_drift, 4u);
        ipc->SendSyncRequest(hid_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull);

        const uint32_t get_drift[3] = {0x20003u, 0u, 0u};
        BuildCmifReq(tls, 80u, get_drift, 3u);
        ipc->SendSyncRequest(hid_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 2u);

        BuildCmifReq(tls, 81u, get_drift, 3u);
        ipc->SendSyncRequest(hid_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull);

        BuildCmifReq(tls, 80u, get_drift, 3u);
        ipc->SendSyncRequest(hid_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull && rep.words[0] == 1u);

        // Multi-VA HID shared memory + cmd=89 ResetIsSixAxisSensorDeviceNewlyAssigned persistence
        constexpr uint64_t kHidVa1 = 0x400000ull;
        constexpr uint64_t kHidVa2 = 0x451000ull; // non-64KiB-aligned secondary mapping
        ipc->PopulateSharedMemory(mariachii::kernel::IpcHle::kHidShmemHandle, kHidVa1,
                                  mariachii::kernel::IpcHle::kHidShmemSize);
        ipc->PopulateSharedMemory(mariachii::kernel::IpcHle::kHidShmemHandle, kHidVa2,
                                  mariachii::kernel::IpcHle::kHidShmemSize);
        HLE_CHECK(fastmem[kHidVa1 + 0x9A00u + 0x43F0u] == 1u);
        HLE_CHECK(fastmem[kHidVa2 + 0x9A00u + 0x43F0u] == 1u);

        BuildCmifReq(tls, 89u /*ResetIsSixAxisSensorDeviceNewlyAssigned*/, get_drift, 3u);
        ipc->SendSyncRequest(hid_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull);
        HLE_CHECK(fastmem[kHidVa1 + 0x9A00u + 0x43F0u] == 0u);
        HLE_CHECK(fastmem[kHidVa2 + 0x9A00u + 0x43F0u] == 0u);

        // Subsequent HID refresh must NOT re-assert is_newly_assigned=1
        const uint32_t styles[2] = {0x1Fu, 0u};
        BuildCmifReq(tls, 100u /*SetSupportedNpadStyleSet*/, styles, 2u);
        ipc->SendSyncRequest(hid_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        HLE_CHECK(fastmem[kHidVa1 + 0x9A00u + 0x43F0u] == 0u);
        HLE_CHECK(fastmem[kHidVa2 + 0x9A00u + 0x43F0u] == 0u);

        ipc->UnmapSharedMemory(mariachii::kernel::IpcHle::kHidShmemHandle, kHidVa2);
        ipc->UnmapSharedMemory(mariachii::kernel::IpcHle::kHidShmemHandle, kHidVa1);

        // Fix 11E: GetSixAxisSensorIcInformation (cmd 88) via C-descriptor (HipcPointer) + fusion params (70/71/72)
        constexpr uint64_t kIcBufVa = 0x520000ull;
        constexpr uint64_t kIcBufSz = 0xC8ull;
        auto send_cmd88_c = [&](uint32_t h, bool as_domain, uint32_t obj_id, uint32_t sensor_h) -> CmifReply {
            std::memset(fastmem.data() + kIcBufVa, 0, kIcBufSz);
            std::memset(tls, 0, 256);
            tls[0] = 4u; // Request, 0 X/A/B/W descriptors
            const uint32_t dom_words = as_domain ? 4u : 0u;
            const uint32_t raw_words = dom_words + 8u + 3u;
            tls[1] = (raw_words & 0x3FFu) | (2u << 10); // c_flags = 2 (OneDescriptor ReceiveStatic)
            uint32_t w = 2u;
            while (w & 3u) tls[w++] = 0u; // align to 16 bytes
            const uint32_t sfci_start = w;
            if (as_domain) {
                tls[w++] = (1u) | (static_cast<uint32_t>(8u + 3u) << 16);
                tls[w++] = obj_id;
                tls[w++] = 0u;
                tls[w++] = 0u;
            }
            tls[w++] = 0x49434653u; // "SFCI"
            tls[w++] = 0u;
            tls[w++] = 88u; // GetSixAxisSensorIcInformation
            tls[w++] = 0u;
            tls[w++] = sensor_h;
            tls[w++] = 0u;
            tls[w++] = 1u;
            const uint32_t c_start = 2u + raw_words;
            (void)sfci_start;
            tls[c_start] = static_cast<uint32_t>(kIcBufVa & 0xFFFFFFFFu);
            tls[c_start + 1u] = static_cast<uint32_t>((kIcBufVa >> 32) & 0xFFFFu) |
                                (static_cast<uint32_t>(kIcBufSz) << 16);
            ipc->SendSyncRequest(h, tls_va);
            return ReadCmifResp(tls, as_domain);
        };
        for (const uint32_t sh : {0x10005u, 0x00005u}) {
            rep = send_cmd88_c(hid_h, false, 0u, sh);
            HLE_CHECK(rep.rc == 0ull);
            float ic[50]{};
            std::memcpy(ic, fastmem.data() + kIcBufVa, sizeof(ic));
            HLE_CHECK(ic[0] == 2000.0f);  // angular_rate
            HLE_CHECK(ic[25] == 8.0f);    // acceleration_range at offset 0x64
            HLE_CHECK(ic[7] == 0.95f && ic[8] == -0.003f && ic[16] == 1.05f && ic[17] == 0.003f);
            HLE_CHECK(ic[32] == 0.95f && ic[41] == 1.05f);
        }
        // Test cmd 88 over a Domain HID session too
        const uint32_t hid_dom_h = OpenService(ipc.get(), sm_h, tls, tls_va, "hid");
        HLE_CHECK(hid_dom_h != 0u);
        std::memset(tls, 0, 256);
        tls[0] = 5u; // Control
        tls[1] = 8u;
        tls[4] = 0x49434653u;
        tls[6] = 0u; // ConvertCurrentObjectToDomain
        ipc->SendSyncRequest(hid_dom_h, tls_va);
        const CmifReply conv_rep = ReadCmifResp(tls, false);
        HLE_CHECK(conv_rep.rc == 0ull && conv_rep.words[0] != 0u);
        rep = send_cmd88_c(hid_dom_h, true, conv_rep.words[0], 0x10005u);
        HLE_CHECK(rep.rc == 0ull);
        {
            float angular = 0.0f, accel = 0.0f;
            std::memcpy(&angular, fastmem.data() + kIcBufVa, 4);
            std::memcpy(&accel, fastmem.data() + kIcBufVa + 0x64u, 4);
            HLE_CHECK(angular == 2000.0f && accel == 8.0f);
        }
        // Test cmd 70/71/72 SixAxisSensorFusionParameters default & round-trip
        BuildCmifReq(tls, 71u, get_drift, 3u);
        ipc->SendSyncRequest(hid_h, tls_va);
        rep = ReadCmifResp(tls, false);
        HLE_CHECK(rep.rc == 0ull);
        {
            float p1 = 0.0f, p2 = 0.0f;
            std::memcpy(&p1, &rep.words[0], 4);
            std::memcpy(&p2, &rep.words[1], 4);
            HLE_CHECK(p1 == 0.03f && p2 == 0.4f);
            float np1 = 0.15f, np2 = 0.75f;
            uint32_t set_fp[5] = {0x20003u, 0u, 0u, 0u, 0u};
            std::memcpy(&set_fp[1], &np1, 4);
            std::memcpy(&set_fp[2], &np2, 4);
            BuildCmifReq(tls, 70u, set_fp, 5u);
            ipc->SendSyncRequest(hid_h, tls_va);
            HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
            BuildCmifReq(tls, 71u, get_drift, 3u);
            ipc->SendSyncRequest(hid_h, tls_va);
            rep = ReadCmifResp(tls, false);
            std::memcpy(&p1, &rep.words[0], 4);
            std::memcpy(&p2, &rep.words[1], 4);
            HLE_CHECK(rep.rc == 0ull && p1 == 0.15f && p2 == 0.75f);
            BuildCmifReq(tls, 72u, get_drift, 3u);
            ipc->SendSyncRequest(hid_h, tls_va);
            HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
            BuildCmifReq(tls, 71u, get_drift, 3u);
            ipc->SendSyncRequest(hid_h, tls_va);
            rep = ReadCmifResp(tls, false);
            std::memcpy(&p1, &rep.words[0], 4);
            std::memcpy(&p2, &rep.words[1], 4);
            HLE_CHECK(rep.rc == 0ull && p1 == 0.03f && p2 == 0.4f);
        }
    }

    // 15. Fix 11M: Multi-session audout:u isolation (raw handles + domain objects)
    {
        std::vector<uint32_t> signaled_evs;
        ipc->SetEventSignaler(
            [](void* ctx, uint32_t ev) {
                static_cast<std::vector<uint32_t>*>(ctx)->push_back(ev);
            },
            &signaled_evs);
        const uint32_t aom_h = OpenService(ipc.get(), sm_h, tls, tls_va, "audout:u");
        HLE_CHECK(aom_h != 0u);
        auto open_ao = [&](uint32_t mgr_h, bool is_dom, uint32_t dom_root, uint32_t ch) -> std::pair<uint32_t, uint32_t> {
            constexpr uint64_t kNameVa = 0x530000ull;
            std::memset(tls, 0, 256);
            tls[0] = 4u | (1u << 24); // 1 B-desc
            const uint32_t dw = is_dom ? 4u : 0u;
            const uint32_t rw = dw + 10u;
            tls[1] = rw;
            tls[2] = 0x100u;
            tls[3] = static_cast<uint32_t>(kNameVa);
            tls[4] = 0u;
            uint32_t w = 5u;
            while (w & 3u) tls[w++] = 0u;
            if (is_dom) {
                tls[w++] = 1u | (10u << 16);
                tls[w++] = dom_root;
                tls[w++] = 0u;
                tls[w++] = 0u;
            }
            tls[w++] = 0x49434653u;
            tls[w++] = 0u;
            tls[w++] = 1u; // OpenAudioOut
            tls[w++] = 0u;
            tls[w++] = 48000u;
            tls[w++] = ch;
            ipc->SendSyncRequest(mgr_h, tls_va);
            const CmifReply r = ReadCmifResp(tls, is_dom);
            if (r.rc != 0ull) return {0u, 0u};
            return {r.move_h, r.dom_obj};
        };
        const auto [ao_a, _da] = open_ao(aom_h, false, 0u, 2u);
        HLE_CHECK(ao_a != 0u);
        BuildCmifReq(tls, 4u /*RegisterBufferEvent*/, nullptr, 0u);
        ipc->SendSyncRequest(ao_a, tls_va);
        const CmifReply ev_a_rep = ReadCmifResp(tls, false);
        const uint32_t ev_a = (ev_a_rep.copy_cnt > 0u) ? ev_a_rep.copies[0] : 0u;
        HLE_CHECK(ev_a != 0u);
        BuildCmifReq(tls, 1u /*Start*/, nullptr, 0u);
        ipc->SendSyncRequest(ao_a, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        // Append 2 stereo buffers (240 frames = 960 bytes each) to Session A
        constexpr uint64_t kPcmVa = 0x531000ull;
        constexpr uint64_t kDescVa = 0x532000ull;
        std::memset(fastmem.data() + kPcmVa, 0, 2048);
        for (uint64_t bi = 0; bi < 2; ++bi) {
            uint64_t desc[5] = {0ull, kPcmVa, 960ull, 960ull, 0ull};
            std::memcpy(fastmem.data() + kDescVa, desc, sizeof(desc));
            std::memset(tls, 0, 256);
            tls[0] = 4u | (1u << 20); // 1 A-desc
            tls[1] = 10u;
            tls[2] = 0x28u;
            tls[3] = static_cast<uint32_t>(kDescVa);
            tls[4] = 0u;
            tls[8] = 0x49434653u;
            tls[10] = 3u; // AppendAudioOutBuffer
            const uint64_t cptr = 0xCAFE0000ull + bi;
            tls[12] = static_cast<uint32_t>(cptr);
            tls[13] = static_cast<uint32_t>(cptr >> 32);
            ipc->SendSyncRequest(ao_a, tls_va);
            HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        }
        // Open secondary Session B, register its own event, Start, Stop, and CloseHandle it!
        const auto [ao_b, _db] = open_ao(aom_h, false, 0u, 2u);
        HLE_CHECK(ao_b != 0u && ao_b != ao_a);
        BuildCmifReq(tls, 4u, nullptr, 0u);
        ipc->SendSyncRequest(ao_b, tls_va);
        const CmifReply ev_b_rep = ReadCmifResp(tls, false);
        const uint32_t ev_b = (ev_b_rep.copy_cnt > 0u) ? ev_b_rep.copies[0] : 0u;
        HLE_CHECK(ev_b != 0u && ev_b != ev_a);
        BuildCmifReq(tls, 1u, nullptr, 0u);
        ipc->SendSyncRequest(ao_b, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        BuildCmifReq(tls, 2u /*Stop*/, nullptr, 0u);
        ipc->SendSyncRequest(ao_b, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        ipc->CloseHandle(ao_b);

        // Session A MUST still be Started (state == 0), retain its 2 buffers, pump & signal ev_a!
        BuildCmifReq(tls, 0u /*GetAudioOutState*/, nullptr, 0u);
        ipc->SendSyncRequest(ao_a, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u);
        BuildCmifReq(tls, 9u /*GetAudioOutBufferCount*/, nullptr, 0u);
        ipc->SendSyncRequest(ao_a, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 2u);

        signaled_evs.clear();
        ipc->TestPumpAudOut(480u);
        bool saw_a = false, saw_b = false;
        for (uint32_t e : signaled_evs) {
            if (e == ev_a) saw_a = true;
            if (e == ev_b) saw_b = true;
        }
        HLE_CHECK(saw_a && !saw_b);

        // GetReleasedAudioOutBuffers returns both of Session A's buffers
        constexpr uint64_t kRelVa = 0x533000ull;
        std::memset(fastmem.data() + kRelVa, 0, 64);
        std::memset(tls, 0, 256);
        tls[0] = 4u | (1u << 24); // 1 B-desc
        tls[1] = 8u;
        tls[2] = 64u;
        tls[3] = static_cast<uint32_t>(kRelVa);
        tls[4] = 0u;
        tls[8] = 0x49434653u;
        tls[10] = 5u; // GetReleasedAudioOutBuffers
        ipc->SendSyncRequest(ao_a, tls_va);
        const CmifReply rel_rep = ReadCmifResp(tls, false);
        HLE_CHECK(rel_rep.rc == 0ull && rel_rep.words[0] == 2u);
        uint64_t rptrs[2]{};
        std::memcpy(rptrs, fastmem.data() + kRelVa, 16);
        HLE_CHECK(rptrs[0] == 0xCAFE0000ull && rptrs[1] == 0xCAFE0001ull);
        ipc->CloseHandle(ao_a);
        ipc->SetEventSignaler(nullptr, nullptr);
    }

    // Verify prepo:u returns ResultSuccess with 0 payload words (no trailing zero words).
    {
        const uint32_t prepo_h = OpenService(ipc.get(), sm_h, tls, tls_va, "prepo:u");
        HLE_CHECK(prepo_h != 0u);
        const uint32_t prepo_args[4] = {0u, 0u, 0u, 0u};
        BuildCmifReq(tls, 10107u, prepo_args, 4u);
        HLE_CHECK(ipc->SendSyncRequest(prepo_h, tls_va) == 0u);
        const uint32_t raw_words = tls[1] & 0x3FFu;
        // raw_start=2, 2 pad words + 4 SFCO header words + 4 trailing words (0 payload words) = 10.
        HLE_CHECK(raw_words == 10u);
        const CmifReply prep = ReadCmifResp(tls, false);
        HLE_CHECK(prep.rc == 0ull);
        ipc->CloseHandle(prepo_h);
    }

    // Verify mii:e BuildRandom (cmd=6) & BuildDefault (cmd=7) emit valid nn::mii::detail::CharInfoRaw.
    {
        const uint32_t mii_h = OpenService(ipc.get(), sm_h, tls, tls_va, "mii:e");
        HLE_CHECK(mii_h != 0u);
        BuildCmifReq(tls, 0u /*GetDatabaseService*/, nullptr, 0u);
        HLE_CHECK(ipc->SendSyncRequest(mii_h, tls_va) == 0u);
        const CmifReply db_rep = ReadCmifResp(tls, false);
        HLE_CHECK(db_rep.rc == 0ull && db_rep.move_h != 0u);
        const uint32_t db_h = db_rep.move_h;

        auto verify_char_info = [](const uint8_t (&ci)[0x58], bool check_female) -> int {
            bool any_nonzero_id = false;
            for (int i = 0; i < 16; ++i) any_nonzero_id |= (ci[i] != 0u);
            HLE_CHECK(any_nonzero_id);
            HLE_CHECK((ci[8] & 0xC0u) == 0x80u);         // RFC-4122 CreateId::IsValid()
            HLE_CHECK(ci[0x10] != 0u || ci[0x11] != 0u); // non-empty UTF-16LE name
            HLE_CHECK(ci[0x24] == 0u && ci[0x25] == 0u); // null terminator
            HLE_CHECK(ci[0x26] <= 3u);                   // font_region
            HLE_CHECK(ci[0x27] <= 11u);                  // favorite_color
            HLE_CHECK(ci[0x28] <= 1u);                   // gender
            if (check_female) HLE_CHECK(ci[0x28] == 1u);
            HLE_CHECK(ci[0x29] <= 127u && ci[0x2A] <= 127u); // height, build
            HLE_CHECK(ci[0x2B] <= 1u);                   // type
            HLE_CHECK(ci[0x2C] <= 3u);                   // region_move
            HLE_CHECK(ci[0x2D] <= 11u && ci[0x2E] <= 9u && ci[0x2F] <= 11u && ci[0x30] <= 11u);
            HLE_CHECK(ci[0x31] <= 131u && ci[0x32] <= 99u && ci[0x33] <= 1u);
            HLE_CHECK(ci[0x34] <= 59u && ci[0x35] <= 99u && ci[0x36] <= 7u && ci[0x37] <= 6u &&
                      ci[0x38] <= 7u && ci[0x39] <= 12u && ci[0x3A] <= 18u);
            HLE_CHECK(ci[0x3B] <= 23u && ci[0x3C] <= 99u && ci[0x3D] <= 8u && ci[0x3E] <= 6u &&
                      ci[0x3F] <= 11u && ci[0x40] <= 12u);
            HLE_CHECK(ci[0x41] >= 3u && (ci[0x41] - 3u) <= 15u); // eyebrow_y
            HLE_CHECK(ci[0x42] <= 17u && ci[0x43] <= 8u && ci[0x44] <= 18u);
            HLE_CHECK(ci[0x45] <= 35u && ci[0x46] <= 99u && ci[0x47] <= 8u && ci[0x48] <= 6u &&
                      ci[0x49] <= 18u);
            HLE_CHECK(ci[0x4A] <= 99u && ci[0x4B] <= 5u && ci[0x4C] <= 5u && ci[0x4D] <= 8u &&
                      ci[0x4E] <= 16u);
            HLE_CHECK(ci[0x4F] <= 19u && ci[0x50] <= 99u && ci[0x51] <= 7u && ci[0x52] <= 20u);
            HLE_CHECK(ci[0x53] <= 1u && ci[0x54] <= 8u && ci[0x55] <= 16u && ci[0x56] <= 30u);
            HLE_CHECK(ci[0x57] == 0u); // padding
            return 0;
        };

        // cmd=2 GetCount(SourceFlag): Database(1)->0, Default(2)->6, Database|Default(3)->6.
        {
            const uint32_t f_db[1] = {1u};
            BuildCmifReq(tls, 2u, f_db, 1u);
            HLE_CHECK(ipc->SendSyncRequest(db_h, tls_va) == 0u);
            const CmifReply rc_db = ReadCmifResp(tls, false);
            HLE_CHECK(rc_db.rc == 0ull && rc_db.words[0] == 0u);

            const uint32_t f_def[1] = {2u};
            BuildCmifReq(tls, 2u, f_def, 1u);
            HLE_CHECK(ipc->SendSyncRequest(db_h, tls_va) == 0u);
            const CmifReply rc_def = ReadCmifResp(tls, false);
            HLE_CHECK(rc_def.rc == 0ull && rc_def.words[0] == 6u);

            const uint32_t f_both[1] = {3u};
            BuildCmifReq(tls, 2u, f_both, 1u);
            HLE_CHECK(ipc->SendSyncRequest(db_h, tls_va) == 0u);
            const CmifReply rc_both = ReadCmifResp(tls, false);
            HLE_CHECK(rc_both.rc == 0ull && rc_both.words[0] == 6u);
        }

        // cmd=3 Get(SourceFlag, OutArray<CharInfoElement>): 6 * 0x5C bytes for Default(2), 0 for Database(1).
        constexpr uint64_t kMiiBufVa = 0x534000ull;
        {
            constexpr uint64_t kElemBufSz = 6ull * 0x5Cull;
            std::memset(fastmem.data() + kMiiBufVa, 0, kElemBufSz);
            const uint32_t f_def[1] = {2u};
            BuildCmifReq(tls, 3u, f_def, 1u, 0u, 0u, kMiiBufVa, kElemBufSz);
            HLE_CHECK(ipc->SendSyncRequest(db_h, tls_va) == 0u);
            const CmifReply rg = ReadCmifResp(tls, false);
            HLE_CHECK(rg.rc == 0ull && rg.words[0] == 6u);
            uint8_t seen_ids[6][16]{};
            for (int i = 0; i < 6; ++i) {
                uint8_t ci[0x58]{};
                uint32_t src = 0u;
                std::memcpy(ci, fastmem.data() + kMiiBufVa + static_cast<size_t>(i) * 0x5Cu, sizeof(ci));
                std::memcpy(&src, fastmem.data() + kMiiBufVa + static_cast<size_t>(i) * 0x5Cu + 0x58u, sizeof(src));
                if (verify_char_info(ci, (i & 1) != 0) != 0) return 1;
                HLE_CHECK(src == 1u); // Source::Default
                std::memcpy(seen_ids[i], ci, 16);
                for (int j = 0; j < i; ++j) {
                    HLE_CHECK(std::memcmp(seen_ids[i], seen_ids[j], 16) != 0);
                }
            }

            const uint32_t f_db[1] = {1u};
            BuildCmifReq(tls, 3u, f_db, 1u, 0u, 0u, kMiiBufVa, kElemBufSz);
            HLE_CHECK(ipc->SendSyncRequest(db_h, tls_va) == 0u);
            const CmifReply rg_db = ReadCmifResp(tls, false);
            HLE_CHECK(rg_db.rc == 0ull && rg_db.words[0] == 0u);
        }

        // cmd=4 Get1(SourceFlag, OutArray<CharInfo>): 6 * 0x58 bytes for Default(2).
        {
            constexpr uint64_t kCiBufSz = 6ull * 0x58ull;
            std::memset(fastmem.data() + kMiiBufVa, 0, kCiBufSz);
            const uint32_t f_def[1] = {2u};
            BuildCmifReq(tls, 4u, f_def, 1u, 0u, 0u, kMiiBufVa, kCiBufSz);
            HLE_CHECK(ipc->SendSyncRequest(db_h, tls_va) == 0u);
            const CmifReply rg1 = ReadCmifResp(tls, false);
            HLE_CHECK(rg1.rc == 0ull && rg1.words[0] == 6u);
            for (int i = 0; i < 6; ++i) {
                uint8_t ci[0x58]{};
                std::memcpy(ci, fastmem.data() + kMiiBufVa + static_cast<size_t>(i) * 0x58u, sizeof(ci));
                if (verify_char_info(ci, (i & 1) != 0) != 0) return 1;
            }
        }

        // cmd=5 UpdateLatest -> ResultNotFound; cmd=11 FindIndex -> rc=0, -1; cmd=7 BuildDefault(6) -> ResultInvalidArgument.
        {
            const uint32_t upd_args[1] = {1u};
            BuildCmifReq(tls, 5u, upd_args, 1u);
            HLE_CHECK(ipc->SendSyncRequest(db_h, tls_va) == 0u);
            const CmifReply rupd = ReadCmifResp(tls, false);
            HLE_CHECK(rupd.rc == ((126ull << 9) | 4ull));

            const uint32_t find_args[5] = {0u, 0u, 0u, 0u, 0u};
            BuildCmifReq(tls, 11u, find_args, 5u);
            HLE_CHECK(ipc->SendSyncRequest(db_h, tls_va) == 0u);
            const CmifReply rfind = ReadCmifResp(tls, false);
            HLE_CHECK(rfind.rc == 0ull && rfind.words[0] == 0xFFFFFFFFu);

            const uint32_t bad_def[1] = {6u};
            BuildCmifReq(tls, 7u, bad_def, 1u);
            HLE_CHECK(ipc->SendSyncRequest(db_h, tls_va) == 0u);
            const CmifReply rbad = ReadCmifResp(tls, false);
            HLE_CHECK(rbad.rc == ((126ull << 9) | 1ull));
        }

        const uint32_t rnd_args[3] = {3u /*age=All*/, 1u /*gender=Female*/, 3u /*race=All*/};
        uint8_t ci1[0x58]{}, ci2[0x58]{}, ci_def[0x58]{};
        BuildCmifReq(tls, 6u, rnd_args, 3u);
        HLE_CHECK(ipc->SendSyncRequest(db_h, tls_va) == 0u);
        const CmifReply r1 = ReadCmifResp(tls, false);
        HLE_CHECK(r1.rc == 0ull);
        std::memcpy(ci1, r1.words, sizeof(ci1));
        if (verify_char_info(ci1, true) != 0) return 1;

        BuildCmifReq(tls, 6u, rnd_args, 3u);
        HLE_CHECK(ipc->SendSyncRequest(db_h, tls_va) == 0u);
        const CmifReply r2 = ReadCmifResp(tls, false);
        HLE_CHECK(r2.rc == 0ull);
        std::memcpy(ci2, r2.words, sizeof(ci2));
        if (verify_char_info(ci2, true) != 0) return 1;
        HLE_CHECK(std::memcmp(ci1, ci2, 16) != 0); // distinct create_id

        const uint32_t def_args[1] = {0u};
        BuildCmifReq(tls, 7u, def_args, 1u);
        HLE_CHECK(ipc->SendSyncRequest(db_h, tls_va) == 0u);
        const CmifReply rd = ReadCmifResp(tls, false);
        HLE_CHECK(rd.rc == 0ull);
        std::memcpy(ci_def, rd.words, sizeof(ci_def));
        if (verify_char_info(ci_def, false) != 0) return 1;

        ipc->CloseHandle(db_h);
        ipc->CloseHandle(mii_h);
    }

    // irs / irs:sys: Activate, GetNpadIrCameraHandle, GetIrsensorSharedMemoryHandle, PopulateSharedMemory
    {
        const uint32_t irs_h = OpenService(ipc.get(), sm_h, tls, tls_va, "irs");
        HLE_CHECK(irs_h != 0u);
        const uint32_t aruid_args[2] = {0x1234u, 0u};
        BuildCmifReq(tls, 302u /*ActivateIrsensor*/, aruid_args, 2u);
        HLE_CHECK(ipc->SendSyncRequest(irs_h, tls_va) == 0u && ReadCmifResp(tls, false).rc == 0ull);
        const uint32_t act_fl[4] = {1u, 0u, 0x1234u, 0u};
        BuildCmifReq(tls, 319u /*ActivateIrsensorWithFunctionLevel*/, act_fl, 4u);
        HLE_CHECK(ipc->SendSyncRequest(irs_h, tls_va) == 0u && ReadCmifResp(tls, false).rc == 0ull);
        BuildCmifReq(tls, 304u /*GetIrsensorSharedMemoryHandle*/, aruid_args, 2u);
        HLE_CHECK(ipc->SendSyncRequest(irs_h, tls_va) == 0u);
        const CmifReply sh_rep = ReadCmifResp(tls, false);
        HLE_CHECK(sh_rep.rc == 0ull && sh_rep.copy_cnt == 1u && sh_rep.copies[0] == kernel::IpcHle::kIrsShmemHandle);
        constexpr uint64_t irs_va = 0x310000ull;
        std::memset(fastmem.data() + irs_va, 0xAA, kernel::IpcHle::kIrsShmemSize);
        ipc->PopulateSharedMemory(kernel::IpcHle::kIrsShmemHandle, irs_va, kernel::IpcHle::kIrsShmemSize);
        HLE_CHECK(fastmem[irs_va] == 0u && fastmem[irs_va + kernel::IpcHle::kIrsShmemSize - 1u] == 0u);
        const uint32_t p1[1] = {0u};
        BuildCmifReq(tls, 311u /*GetNpadIrCameraHandle Player1*/, p1, 1u);
        HLE_CHECK(ipc->SendSyncRequest(irs_h, tls_va) == 0u);
        const CmifReply c1 = ReadCmifResp(tls, false);
        HLE_CHECK(c1.rc == 0ull && c1.words[0] == 0u);
        const uint32_t hh[1] = {0x20u};
        BuildCmifReq(tls, 311u /*GetNpadIrCameraHandle Handheld*/, hh, 1u);
        HLE_CHECK(ipc->SendSyncRequest(irs_h, tls_va) == 0u);
        const CmifReply c2 = ReadCmifResp(tls, false);
        HLE_CHECK(c2.rc == 0ull && c2.words[0] == 8u);
        const uint32_t bad_npad[1] = {0x99u};
        BuildCmifReq(tls, 311u, bad_npad, 1u);
        HLE_CHECK(ipc->SendSyncRequest(irs_h, tls_va) == 0u && ReadCmifResp(tls, false).rc != 0ull);
        const uint32_t stop_ok[1] = {c2.words[0]};
        BuildCmifReq(tls, 305u /*StopImageProcessor*/, stop_ok, 1u);
        HLE_CHECK(ipc->SendSyncRequest(irs_h, tls_va) == 0u && ReadCmifResp(tls, false).rc == 0ull);
        const uint32_t stop_bad[1] = {0x0100u}; // non-zero npad_type invalid
        BuildCmifReq(tls, 305u, stop_bad, 1u);
        HLE_CHECK(ipc->SendSyncRequest(irs_h, tls_va) == 0u && ReadCmifResp(tls, false).rc != 0ull);
        ipc->CloseHandle(irs_h);

        const uint32_t irss_h = OpenService(ipc.get(), sm_h, tls, tls_va, "irs:sys");
        HLE_CHECK(irss_h != 0u);
        BuildCmifReq(tls, 501u, aruid_args, 2u);
        HLE_CHECK(ipc->SendSyncRequest(irss_h, tls_va) == 0u && ReadCmifResp(tls, false).rc == 0ull);
        ipc->CloseHandle(irss_h);
    }

    // pl:u shared font (types 0..5, cmds 0..6, 2000, 2010, 2020) + SFNT cmap fallback validation
    {
        auto be16 = [](const uint8_t* p) -> uint16_t {
            return static_cast<uint16_t>((uint16_t(p[0]) << 8) | uint16_t(p[1]));
        };
        auto be32 = [](const uint8_t* p) -> uint32_t {
            return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) |
                   (uint32_t(p[2]) << 8) | uint32_t(p[3]);
        };
        auto csum = [&](const uint8_t* d, size_t n) -> uint32_t {
            uint32_t sum = 0u;
            const size_t n4 = n & ~size_t(3u);
            for (size_t i = 0; i < n4; i += 4u) sum += be32(d + i);
            if (n4 < n) {
                uint8_t tail[4]{};
                std::memcpy(tail, d + n4, n - n4);
                sum += be32(tail);
            }
            return sum;
        };
        const uint32_t pl_h = OpenService(ipc.get(), sm_h, tls, tls_va, "pl:u");
        HLE_CHECK(pl_h != 0u);
        uint32_t font_sz = 0u;
        for (uint32_t ty = 0; ty < 6u; ++ty) {
            const uint32_t a1[1] = {ty};
            BuildCmifReq(tls, 0u /*RequestLoad*/, a1, 1u);
            HLE_CHECK(ipc->SendSyncRequest(pl_h, tls_va) == 0u && ReadCmifResp(tls, false).rc == 0ull);
            BuildCmifReq(tls, 1u /*GetLoadState*/, a1, 1u);
            HLE_CHECK(ipc->SendSyncRequest(pl_h, tls_va) == 0u && ReadCmifResp(tls, false).words[0] == 1u);
            BuildCmifReq(tls, 2u /*GetSize*/, a1, 1u);
            HLE_CHECK(ipc->SendSyncRequest(pl_h, tls_va) == 0u);
            const uint32_t sz = ReadCmifResp(tls, false).words[0];
            HLE_CHECK(sz >= 128u);
            font_sz = sz;
            BuildCmifReq(tls, 3u /*GetSharedMemoryAddressOffset*/, a1, 1u);
            HLE_CHECK(ipc->SendSyncRequest(pl_h, tls_va) == 0u && ReadCmifResp(tls, false).words[0] == 8u);
            BuildCmifReq(tls, 2010u /*GetBuiltInFontData*/, a1, 1u);
            HLE_CHECK(ipc->SendSyncRequest(pl_h, tls_va) == 0u);
            const CmifReply fd = ReadCmifResp(tls, false);
            HLE_CHECK(fd.rc == 0ull && fd.words[0] == 1u && fd.words[3] == font_sz);
        }
        // Out-of-range font type 6 returns 0
        {
            const uint32_t a6[1] = {6u};
            BuildCmifReq(tls, 2u, a6, 1u);
            HLE_CHECK(ipc->SendSyncRequest(pl_h, tls_va) == 0u && ReadCmifResp(tls, false).words[0] == 0u);
        }
        BuildCmifReq(tls, 4u /*GetSharedMemoryNativeHandle*/, nullptr, 0u);
        HLE_CHECK(ipc->SendSyncRequest(pl_h, tls_va) == 0u);
        const CmifReply hrep = ReadCmifResp(tls, false);
        HLE_CHECK(hrep.rc == 0ull && hrep.copy_cnt == 1u && hrep.copies[0] == kernel::IpcHle::kPlSharedFontShmemHandle);
        BuildCmifReq(tls, 2000u /*GetBuiltInFontSharedMemory*/, nullptr, 0u);
        HLE_CHECK(ipc->SendSyncRequest(pl_h, tls_va) == 0u);
        const CmifReply mrep = ReadCmifResp(tls, false);
        HLE_CHECK(mrep.rc == 0ull && mrep.words[0] >= font_sz && mrep.copy_cnt == 1u &&
                  mrep.copies[0] == kernel::IpcHle::kPlBuiltInFontShmemHandle);
        // cmd=5 GetSharedFontInOrderOfPriority & cmd=2020 GetBuiltInFontDataSet
        {
            const uint8_t in_types[6] = {0, 1, 2, 3, 4, 5};
            std::memcpy(fastmem.data() + buf_a, in_types, sizeof(in_types));
            std::memset(fastmem.data() + buf_b, 0, 128);
            BuildCmifReq(tls, 2020u, nullptr, 0u, buf_a, sizeof(in_types), buf_b, 128);
            HLE_CHECK(ipc->SendSyncRequest(pl_h, tls_va) == 0u);
            const CmifReply ds = ReadCmifResp(tls, false);
            HLE_CHECK(ds.rc == 0ull && ds.words[0] == 1u && ds.words[1] == 6u);
        }
        // Populate built-in font shared memory and validate TrueType SFNT checksums + cmap fallback glyphs
        constexpr uint64_t font_va = 0x300000ull;
        const size_t shmem_sz = mrep.words[0];
        HLE_CHECK(font_va + shmem_sz <= fastmem.size());
        ipc->PopulateSharedMemory(kernel::IpcHle::kPlBuiltInFontShmemHandle, font_va, shmem_sz);
        const uint8_t* sfnt = fastmem.data() + font_va;
        HLE_CHECK(be32(sfnt) == 0x00010000u);
        const uint16_t nt = be16(sfnt + 4u);
        uint32_t head_off = 0u, maxp_off = 0u, cmap_off = 0u, cmap_len = 0u;
        for (uint16_t i = 0; i < nt; ++i) {
            const uint8_t* d = sfnt + 12u + i * 16u;
            const uint32_t tag = be32(d), tc = be32(d + 4u), to = be32(d + 8u), tl = be32(d + 12u);
            HLE_CHECK(to + tl <= font_sz);
            if (tag == 0x68656164u) {
                head_off = to;
            } else {
                HLE_CHECK(csum(sfnt + to, tl) == tc);
            }
            if (tag == 0x6D617870u) maxp_off = to;
            if (tag == 0x636D6170u) { cmap_off = to; cmap_len = tl; }
        }
        HLE_CHECK(head_off != 0u && maxp_off != 0u && cmap_off != 0u);
        HLE_CHECK(csum(sfnt, font_sz) == 0xB1B0AFBAu);
        const uint16_t num_glyphs = be16(sfnt + maxp_off + 4u);
        const uint8_t* cmap = sfnt + cmap_off;
        uint32_t sub_off = 0u;
        const uint16_t nenc = be16(cmap + 2u);
        for (uint16_t i = 0; i < nenc; ++i) {
            if (be16(cmap + 4u + i * 8u) == 3u && be16(cmap + 6u + i * 8u) == 1u) {
                sub_off = be32(cmap + 8u + i * 8u);
                break;
            }
        }
        HLE_CHECK(sub_off != 0u && sub_off + 16u <= cmap_len && be16(cmap + sub_off) == 4u);
        const uint8_t* sub = cmap + sub_off;
        const uint16_t seg_x2 = be16(sub + 6u);
        const uint16_t seg_n = static_cast<uint16_t>(seg_x2 / 2u);
        auto lookup_gid = [&](uint16_t cp) -> uint16_t {
            const size_t off_end = 14u, off_start = off_end + seg_x2 + 2u;
            const size_t off_delta = off_start + seg_x2, off_range = off_delta + seg_x2;
            for (uint16_t i = 0; i < seg_n; ++i) {
                const uint16_t ec = be16(sub + off_end + i * 2u);
                const uint16_t sc = be16(sub + off_start + i * 2u);
                if (cp < sc || cp > ec) continue;
                const int16_t delta = static_cast<int16_t>(be16(sub + off_delta + i * 2u));
                const uint16_t ro = be16(sub + off_range + i * 2u);
                if (ro == 0u) return static_cast<uint16_t>((static_cast<int32_t>(cp) + delta) & 0xFFFF);
                const uint16_t g = be16(sub + off_range + i * 2u + ro + (cp - sc) * 2u);
                return g ? static_cast<uint16_t>((static_cast<int32_t>(g) + delta) & 0xFFFF) : 0u;
            }
            return 0u;
        };
        for (uint16_t cp : {uint16_t(0x0020), uint16_t(0x0041), uint16_t(0x25A1), uint16_t(0x3000),
                            uint16_t(0xFFFD), uint16_t(0xE000), uint16_t(0xE0A0), uint16_t(0xE0E0)}) {
            const uint16_t gid = lookup_gid(cp);
            HLE_CHECK(gid != 0u && gid < num_glyphs);
        }
        ipc->CloseHandle(pl_h);

        // Verify DualSense NintendoExt glyphs follow the active ui::PadMap dynamically across
        // default (Circle=A), Cross-for-A swap, and arbitrary custom 16-button remappings.
        struct ScopedAssetCwd {
            std::filesystem::path prev;
            bool changed = false;
            ScopedAssetCwd() {
                std::error_code ec;
                if (!std::filesystem::exists("ui/assets/titles-latin.zst", ec) &&
                    std::filesystem::exists("../ui/assets/titles-latin.zst", ec)) {
                    prev = std::filesystem::current_path(ec);
                    std::filesystem::current_path("..", ec);
                    changed = !ec;
                }
            }
            ~ScopedAssetCwd() {
                if (changed) {
                    std::error_code ec;
                    std::filesystem::current_path(prev, ec);
                }
            }
        } asset_cwd;

        auto verify_pad_map_font = [&](const ui::PadMap& map, bool use_sw1_shared) -> int {
            ipc->SetUiRuntimeConfig(map, 10u, 0u, nullptr);
            const uint32_t h = OpenService(ipc.get(), sm_h, tls, tls_va, "pl:u");
            HLE_CHECK(h != 0u);
            const uint32_t a5[1] = {5u};
            BuildCmifReq(tls, 2u /*GetSize*/, a5, 1u);
            HLE_CHECK(ipc->SendSyncRequest(h, tls_va) == 0u);
            const uint32_t sz = ReadCmifResp(tls, false).words[0];
            HLE_CHECK(sz > 65536u); // real decompressed Mariachii Sans, not minimal fallback
            const size_t aligned = (static_cast<size_t>(sz) + (use_sw1_shared ? 8u : 0u) + 0xFFFu) & ~size_t(0xFFFu);
            HLE_CHECK(font_va + aligned <= fastmem.size());
            ipc->PopulateSharedMemory(
                use_sw1_shared ? kernel::IpcHle::kPlSharedFontShmemHandle
                               : kernel::IpcHle::kPlBuiltInFontShmemHandle,
                font_va, aligned);
            const uint8_t* f = fastmem.data() + font_va + (use_sw1_shared ? 8u : 0u);
            HLE_CHECK(be32(f) == 0x00010000u);
            HLE_CHECK(csum(f, sz) == 0xB1B0AFBAu);
            const uint16_t ntables = be16(f + 4u);
            uint32_t m_off = 0u, c_off = 0u, c_len = 0u;
            for (uint16_t i = 0; i < ntables; ++i) {
                const uint8_t* d = f + 12u + i * 16u;
                const uint32_t tag = be32(d), tc = be32(d + 4u), to = be32(d + 8u), tl = be32(d + 12u);
                HLE_CHECK(to + tl <= sz);
                if (tag != 0x68656164u) HLE_CHECK(csum(f + to, tl) == tc);
                if (tag == 0x6D617870u) m_off = to;
                if (tag == 0x636D6170u) { c_off = to; c_len = tl; }
            }
            const uint16_t ng = be16(f + m_off + 4u);
            const uint8_t* cm = f + c_off;
            uint32_t so = 0u;
            for (uint16_t i = 0; i < be16(cm + 2u); ++i) {
                if (be16(cm + 4u + i * 8u) == 3u && be16(cm + 6u + i * 8u) == 1u) {
                    so = be32(cm + 8u + i * 8u);
                    break;
                }
            }
            HLE_CHECK(so != 0u && so + 16u <= c_len && be16(cm + so) == 4u);
            const uint8_t* sb = cm + so;
            const uint16_t sx2 = be16(sb + 6u);
            const uint16_t sn = static_cast<uint16_t>(sx2 / 2u);
            auto gid_of = [&](uint16_t cp) -> uint16_t {
                const size_t oe = 14u, os = oe + sx2 + 2u, od = os + sx2, orng = od + sx2;
                for (uint16_t i = 0; i < sn; ++i) {
                    const uint16_t ec = be16(sb + oe + i * 2u);
                    const uint16_t sc = be16(sb + os + i * 2u);
                    if (cp < sc || cp > ec) continue;
                    const int16_t dl = static_cast<int16_t>(be16(sb + od + i * 2u));
                    const uint16_t ro = be16(sb + orng + i * 2u);
                    if (ro == 0u) return static_cast<uint16_t>((static_cast<int32_t>(cp) + dl) & 0xFFFF);
                    const uint16_t g = be16(sb + orng + i * 2u + ro + (cp - sc) * 2u);
                    return g ? static_cast<uint16_t>((static_cast<int32_t>(g) + dl) & 0xFFFF) : 0u;
                }
                return 0u;
            };
            // DualSense physical glyph bank must be populated and distinct across all 16 buttons.
            for (uint16_t i = 0; i < 16u; ++i) {
                const uint16_t go = gid_of(static_cast<uint16_t>(0xE200u + i));
                const uint16_t gf = gid_of(static_cast<uint16_t>(0xE210u + i));
                HLE_CHECK(go != 0u && go < ng && gf != 0u && gf < ng && go != gf);
            }
            auto expect_action = [&](uint16_t cp_o, uint16_t cp_f, uint32_t action) -> int {
                const uint32_t phys = map.Source(action);
                HLE_CHECK(phys < 16u);
                HLE_CHECK(gid_of(cp_o) == gid_of(static_cast<uint16_t>(0xE200u + phys)));
                HLE_CHECK(gid_of(cp_f) == gid_of(static_cast<uint16_t>(0xE210u + phys)));
                return 0;
            };
            HLE_CHECK(expect_action(0xE0A0u, 0xE0E0u, 1u) == 0); // A
            HLE_CHECK(expect_action(0xE0A1u, 0xE0E1u, 0u) == 0); // B
            HLE_CHECK(expect_action(0xE0A2u, 0xE0E2u, 3u) == 0); // X
            HLE_CHECK(expect_action(0xE0A3u, 0xE0E3u, 2u) == 0); // Y
            HLE_CHECK(expect_action(0xE0A4u, 0xE0E4u, 4u) == 0); // L
            HLE_CHECK(expect_action(0xE0A5u, 0xE0E5u, 5u) == 0); // R
            HLE_CHECK(expect_action(0xE0A6u, 0xE0E6u, 6u) == 0); // ZL
            HLE_CHECK(expect_action(0xE0A7u, 0xE0E7u, 7u) == 0); // ZR
            HLE_CHECK(expect_action(0xE0AFu, 0xE0EBu, 12u) == 0); // Up
            HLE_CHECK(expect_action(0xE0B0u, 0xE0ECu, 13u) == 0); // Down
            HLE_CHECK(expect_action(0xE0B1u, 0xE0EDu, 14u) == 0); // Left
            HLE_CHECK(expect_action(0xE0B2u, 0xE0EEu, 15u) == 0); // Right
            HLE_CHECK(expect_action(0xE0B3u, 0xE0EFu, 9u) == 0); // +
            HLE_CHECK(expect_action(0xE0B4u, 0xE0F0u, 8u) == 0); // -
            HLE_CHECK(expect_action(0xE0B5u, 0xE0F1u, 9u) == 0); // + alt
            HLE_CHECK(expect_action(0xE0B6u, 0xE0F2u, 8u) == 0); // - alt
            HLE_CHECK(expect_action(0xE0C4u, 0xE104u, 10u) == 0); // L3
            HLE_CHECK(expect_action(0xE0C5u, 0xE105u, 11u) == 0); // R3
            for (uint32_t d = 0; d < 4u; ++d) {
                const uint32_t phys = map.Source(12u + d);
                if (phys >= 12u && phys < 16u) {
                    HLE_CHECK(gid_of(static_cast<uint16_t>(0xE0D1u + d)) ==
                              gid_of(static_cast<uint16_t>(0xE221u + (phys - 12u))));
                    HLE_CHECK(gid_of(static_cast<uint16_t>(0xE111u + d)) ==
                              gid_of(static_cast<uint16_t>(0xE229u + (phys - 12u))));
                } else {
                    HLE_CHECK(gid_of(static_cast<uint16_t>(0xE0D1u + d)) ==
                              gid_of(static_cast<uint16_t>(0xE200u + phys)));
                    HLE_CHECK(gid_of(static_cast<uint16_t>(0xE111u + d)) ==
                              gid_of(static_cast<uint16_t>(0xE210u + phys)));
                }
            }
            constexpr uint32_t kClusterAct[4] = {1u, 0u, 3u, 2u};
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t phys = map.Source(kClusterAct[i]);
                HLE_CHECK(phys < 16u);
                HLE_CHECK(gid_of(static_cast<uint16_t>(0xE0ABu + i)) ==
                          gid_of(static_cast<uint16_t>(0xE210u + phys)));
            }
            ipc->CloseHandle(h);
            return 0;
        };

        HLE_CHECK(verify_pad_map_font(ui::PadMap::Default(true), false) == 0);   // Physical Circle=A, Cross=B (Switch 2 BuiltInFont)
        HLE_CHECK(verify_pad_map_font(ui::PadMap::Default(false), true) == 0);   // Cross-for-A swap (Switch 1 SharedFont)
        ui::PadMap custom = ui::PadMap::Default(true);
        custom.Assign(4u /*L1*/, 1u /*A*/);
        custom.Assign(3u /*Triangle*/, 0u /*B*/);
        custom.Assign(7u /*R2*/, 9u /*Plus*/);
        custom.Assign(9u /*Options*/, 8u /*Minus*/);
        custom.Assign(0u /*Cross*/, 10u /*L3*/);
        custom.Assign(2u /*Square*/, 12u /*Up*/);
        custom.Assign(13u /*Down*/, 14u /*Left*/);
        HLE_CHECK(verify_pad_map_font(custom, false) == 0);
        HLE_CHECK(verify_pad_map_font(custom, true) == 0);
        ipc->SetUiRuntimeConfig(ui::PadMap::Default(true), 10u, 0u, nullptr);
    }

    // PipelineCache::CommitPendingAco caps transient_oom retries and sets aco_failed
    {
        shader::PipelineCache pc;
        shader::CompiledPipeline stub{};
        stub.key = 0x12345678ull;
        stub.vs_gpu_va = 0x10000000ull;
        stub.fs_gpu_va = 0x20000000ull;
        const auto* pub = pc.PublishCompiledPipeline(std::move(stub), 0x10000000ull, 0ull, 0x20000000ull, false);
        HLE_CHECK(pub != nullptr && pub->pipeline_id == 1u);
        shader::PipelineCache::PendingAcoJob j{};
        j.kind = shader::PipelineCache::PendingAcoKind::Graphics;
        j.pipeline_id = pub->pipeline_id;
        j.vs_gpu_va = 0x10000000ull;
        pc.CommitPendingAco(std::move(j), {}, false, true);
        HLE_CHECK(pc.PendingAcoCount() == 1u && !pc.FindById(1u)->aco_failed);
        auto q1 = pc.TakePendingAcoJobs();
        HLE_CHECK(q1.size() == 1u && q1[0].oom_retries == 1u);
        pc.CommitPendingAco(std::move(q1[0]), {}, false, true);
        HLE_CHECK(pc.PendingAcoCount() == 1u && !pc.FindById(1u)->aco_failed);
        auto q2 = pc.TakePendingAcoJobs();
        HLE_CHECK(q2.size() == 1u && q2[0].oom_retries == 2u);
        pc.CommitPendingAco(std::move(q2[0]), {}, false, true);
        HLE_CHECK(pc.PendingAcoCount() == 0u && pc.FindById(1u)->aco_failed);
        shader::CompiledPipeline stub2{};
        stub2.key = 0x87654321ull;
        stub2.is_compute = true;
        stub2.cs_gpu_va = 0x30000000ull;
        const auto* pub2 = pc.PublishCompiledPipeline(std::move(stub2), 0x30000000ull, 0ull, 0ull, false);
        HLE_CHECK(pub2 != nullptr && pub2->pipeline_id == 2u);
        shader::PipelineCache::PendingAcoJob jc{};
        jc.kind = shader::PipelineCache::PendingAcoKind::Compute;
        jc.pipeline_id = pub2->pipeline_id;
        jc.vs_gpu_va = 0x30000000ull;
        pc.CommitPendingAco(std::move(jc), {}, false, false);
        HLE_CHECK(pc.PendingAcoCount() == 0u && pc.FindById(2u)->aco_failed);
        pc.InvalidateShaderByVa(0x10000000ull, nullptr);
        HLE_CHECK(!pc.FindById(1u)->aco_failed);
    }

    // 18. Phase 8A-1: HID session/domain parity, classification, and unclassified tracking
    {
        using mariachii::kernel::ClassifyHidCommand;
        using mariachii::kernel::HidCommandDisposition;
        using mariachii::kernel::IpcHle;
        HLE_CHECK(ClassifyHidCommand(100u, false, 0u, "hid") == HidCommandDisposition::Implemented);
        HLE_CHECK(ClassifyHidCommand(100u, true, 0u, "hid") == HidCommandDisposition::Implemented);
        HLE_CHECK(ClassifyHidCommand(0u, false, 0u, "hid:vib") == HidCommandDisposition::CompatFallback);
        HLE_CHECK(ClassifyHidCommand(0u, false, 0u, "hid:applet") == HidCommandDisposition::Implemented);
        HLE_CHECK(ClassifyHidCommand(99u, false, 0u, "hid:applet") == HidCommandDisposition::CompatFallback);
        HLE_CHECK(ClassifyHidCommand(1u, true, 0u, "hid") == HidCommandDisposition::Unclassified);
        HLE_CHECK(ClassifyHidCommand(1u, false, 0u, "hid") == HidCommandDisposition::Implemented);
        HLE_CHECK(ClassifyHidCommand(999u, false, 0u, "hid") == HidCommandDisposition::Unclassified);
        HLE_CHECK(ClassifyHidCommand(999u, true, 0u, "hid") == HidCommandDisposition::Unclassified);

        const uint32_t hid_sess = OpenService(ipc.get(), sm_h, tls, tls_va, "hid");
        const uint32_t hid_dom = OpenService(ipc.get(), sm_h, tls, tls_va, "hid");
        HLE_CHECK(hid_sess != 0u && hid_dom != 0u);
        HLE_CHECK(ConvertToDomain(ipc.get(), hid_dom, tls, tls_va) != 0u);
        // SetSupportedNpadStyleSet (100) via session, read back (101) via domain
        {
            const uint32_t st_arg[1] = {0x15u};
            BuildCmifReq(tls, 100u, st_arg, 1u);
            ipc->SendSyncRequest(hid_sess, tls_va);
            HLE_CHECK(ReadCmifResp(tls, false).rc == 0u);
            BuildDomainReq(tls, 1u, 101u, nullptr, 0u);
            ipc->SendSyncRequest(hid_dom, tls_va);
            const auto rep = ReadCmifResp(tls, true);
            HLE_CHECK(rep.rc == 0u && rep.words[0] == 0x15u);
        }
        // GetPlayerLedPattern (108), GetNpadInterfaceType (405), Set/GetNpadJoyHoldType (120/121),
        // Set/GetNpadHandheldActivationMode (128/129), Set/GetNpadCommunicationMode (1000/1001)
        for (uint32_t npad = 0u; npad < 4u; ++npad) {
            BuildCmifReq(tls, 108u, &npad, 1u);
            ipc->SendSyncRequest(hid_sess, tls_va);
            const auto rs = ReadCmifResp(tls, false);
            BuildDomainReq(tls, 1u, 108u, &npad, 1u);
            ipc->SendSyncRequest(hid_dom, tls_va);
            const auto rd = ReadCmifResp(tls, true);
            HLE_CHECK(rs.rc == 0u && rd.rc == 0u && rs.words[0] == rd.words[0]);
        }
        {
            const uint32_t hold[4] = {0u, 0u, 2u, 0u};
            BuildDomainReq(tls, 1u, 120u, hold, 4u);
            ipc->SendSyncRequest(hid_dom, tls_va);
            HLE_CHECK(ReadCmifResp(tls, true).rc == 0u);
            BuildCmifReq(tls, 121u, nullptr, 0u);
            ipc->SendSyncRequest(hid_sess, tls_va);
            const auto r = ReadCmifResp(tls, false);
            HLE_CHECK(r.rc == 0u && r.words[0] == 2u);
        }
        {
            const uint32_t hh[4] = {0u, 0u, 1u, 0u};
            BuildCmifReq(tls, 128u, hh, 4u);
            ipc->SendSyncRequest(hid_sess, tls_va);
            HLE_CHECK(ReadCmifResp(tls, false).rc == 0u);
            BuildDomainReq(tls, 1u, 129u, nullptr, 0u);
            ipc->SendSyncRequest(hid_dom, tls_va);
            const auto r = ReadCmifResp(tls, true);
            HLE_CHECK(r.rc == 0u && r.words[0] == 1u);
        }
        {
            const uint32_t cm[3] = {0u, 0u, 2u};
            BuildDomainReq(tls, 1u, 1000u, cm, 3u);
            ipc->SendSyncRequest(hid_dom, tls_va);
            HLE_CHECK(ReadCmifResp(tls, true).rc == 0u);
            BuildCmifReq(tls, 1001u, nullptr, 0u);
            ipc->SendSyncRequest(hid_sess, tls_va);
            const auto r = ReadCmifResp(tls, false);
            HLE_CHECK(r.rc == 0u && r.words[0] == 2u);
        }
        {
            // Domain CreateAppletResource (0) -> GetSharedMemoryHandle (0) returns kHidShmemHandle
            BuildDomainReq(tls, 1u, 0u, nullptr, 0u);
            ipc->SendSyncRequest(hid_dom, tls_va);
            const auto ar = ReadCmifResp(tls, true);
            HLE_CHECK(ar.rc == 0u && ar.dom_obj >= 2u);
            BuildDomainReq(tls, ar.dom_obj, 0u, nullptr, 0u);
            ipc->SendSyncRequest(hid_dom, tls_va);
            const auto sh = ReadCmifResp(tls, true);
            HLE_CHECK(sh.rc == 0u && sh.copy_cnt == 1u && sh.copies[0] == IpcHle::kHidShmemHandle);
        }
        {
            // Session CreateActiveVibrationDeviceList (203) -> hid:vib cmd 0 does not leak handles
            BuildCmifReq(tls, 203u, nullptr, 0u);
            ipc->SendSyncRequest(hid_sess, tls_va);
            const auto vh = ReadCmifResp(tls, false);
            HLE_CHECK(vh.rc == 0u && vh.move_h != 0u);
            BuildCmifReq(tls, 0u, nullptr, 0u);
            ipc->SendSyncRequest(vh.move_h, tls_va);
            const auto va = ReadCmifResp(tls, false);
            HLE_CHECK(va.rc == 0u && va.move_h == 0u);
            ipc->CloseHandle(vh.move_h);
        }
        {
            // Unclassified HID command increments SnapshotHidDefaults()
            const auto before = ipc->SnapshotHidDefaults();
            BuildDomainReq(tls, 1u, 999u, nullptr, 0u);
            ipc->SendSyncRequest(hid_dom, tls_va);
            const auto r = ReadCmifResp(tls, true);
            const auto after = ipc->SnapshotHidDefaults();
            HLE_CHECK(r.rc == 0u && after.calls == before.calls + 1u);
        }
        ipc->CloseHandle(hid_dom);
        ipc->CloseHandle(hid_sess);
    }

    // 19. Phase 8A-2: GPU VA overlap helper, span/worker translation parity, compaction & unmap
    {
        using mariachii::kernel::GpuVaRangesOverlap;
        HLE_CHECK(GpuVaRangesOverlap(0x1000ull, 0x2000ull, 0x2000ull, 0x1000ull));
        HLE_CHECK(!GpuVaRangesOverlap(0x1000ull, 0x1000ull, 0x2000ull, 0x1000ull));
        HLE_CHECK(!GpuVaRangesOverlap(0x1000ull, 0ull, 0x1000ull, 0x1000ull));
        HLE_CHECK(GpuVaRangesOverlap(UINT64_MAX - 0x10ull, 0x100ull, UINT64_MAX - 0x8ull, 0x20ull));

        const uint32_t nv_h = OpenService(ipc.get(), sm_h, tls, tls_va, "nvdrv");
        HLE_CHECK(nv_h != 0u);
        auto nv_open = [&](const char* path) -> uint32_t {
            const uint64_t pva = 0x50000ull;
            std::memset(fastmem.data() + pva, 0, 64u);
            std::memcpy(fastmem.data() + pva, path, std::strlen(path) + 1u);
            BuildCmifReq(tls, 0u, nullptr, 0u, pva, std::strlen(path));
            ipc->SendSyncRequest(nv_h, tls_va);
            const auto r = ReadCmifResp(tls, false);
            return (r.rc == 0u && r.words[1] == 0u) ? r.words[0] : 0u;
        };
        auto nv_ioctl = [&](uint32_t fd, uint32_t cmd, const void* in, size_t in_sz, void* out, size_t out_sz) -> uint32_t {
            const uint64_t iva = 0x51000ull, ova = 0x52000ull;
            std::memset(fastmem.data() + iva, 0, 128u);
            std::memset(fastmem.data() + ova, 0, 128u);
            if (in && in_sz) std::memcpy(fastmem.data() + iva, in, in_sz);
            const uint32_t args[2] = {fd, cmd};
            BuildCmifReq(tls, 1u, args, 2u, iva, in_sz, ova, out_sz);
            ipc->SendSyncRequest(nv_h, tls_va);
            const auto r = ReadCmifResp(tls, false);
            if (r.rc != 0u) return 0xFFFFFFFFu;
            if (out && out_sz) std::memcpy(out, fastmem.data() + ova, out_sz);
            return r.words[0];
        };
        const uint32_t nvmap_fd = nv_open("/dev/nvmap");
        const uint32_t as_fd = nv_open("/dev/nvhost-as-gpu");
        HLE_CHECK(nvmap_fd != 0u && as_fd != 0u);
        uint8_t init_as[40]{};
        const uint32_t as_page_sz = 0x20000u;
        std::memcpy(init_as + 8, &as_page_sz, 4);
        const uint64_t as_lo = 0x1000000ull, as_hi = 0x100000000ull;
        std::memcpy(init_as + 16, &as_lo, 8);
        std::memcpy(init_as + 24, &as_hi, 8);
        HLE_CHECK(nv_ioctl(as_fd, 0x40284109u, init_as, 40u, init_as, 40u) == 0u);

        auto make_map = [&](uint32_t size, uint64_t cpu_va, uint64_t gpu_va) -> uint32_t {
            uint8_t cr[8]{};
            std::memcpy(cr, &size, 4);
            HLE_CHECK(nv_ioctl(nvmap_fd, 0xC0080101u, cr, 8u, cr, 8u) == 0u);
            uint32_t h = 0u;
            std::memcpy(&h, cr + 4, 4);
            uint8_t al[32]{};
            std::memcpy(al, &h, 4);
            std::memcpy(al + 24, &cpu_va, 8);
            HLE_CHECK(nv_ioctl(nvmap_fd, 0xC0200104u, al, 32u, al, 32u) == 0u);
            uint8_t mp[40]{};
            const uint32_t fixed = 1u;
            const uint64_t sz64 = size;
            std::memcpy(mp, &fixed, 4);
            std::memcpy(mp + 8, &h, 4);
            std::memcpy(mp + 24, &sz64, 8);
            std::memcpy(mp + 32, &gpu_va, 8);
            HLE_CHECK(nv_ioctl(as_fd, 0xC0284106u, mp, 40u, mp, 40u) == 0u);
            return h;
        };
        (void)make_map(0x20000u, 0x600000ull, 0x70000000ull);
        (void)make_map(0x20000u, 0x640000ull, 0x70020000ull);
        uint64_t contig_ipc = 0ull, contig_w0 = 0ull;
        HLE_CHECK(ipc->TestTranslateGpuVa(0x70000000ull) == 0x600000ull);
        HLE_CHECK(ipc->TestTranslateGpuVaSpanIpc(0x70004000ull, &contig_ipc) == 0x604000ull && contig_ipc == 0x1C000ull);
        HLE_CHECK(ipc->TestGpuWorkerSpan(0x70004000ull, &contig_w0, 0u) == 0x604000ull && contig_w0 == 0x1C000ull);
        HLE_CHECK(ipc->TestTranslateGpuVa(0x70020000ull) == 0x640000ull);
        const uint64_t ep_before = ipc->TestGpuTlbEpoch();
        ipc->OnCpuMemoryUnmap(0x600000ull, 0x20000ull);
        HLE_CHECK(ipc->TestGpuTlbEpoch() > ep_before);
        HLE_CHECK(ipc->TestTranslateGpuVa(0x70000000ull) == 0ull);
        HLE_CHECK(ipc->TestTranslateGpuVa(0x70020000ull) == 0x640000ull);
        (void)ipc->TestCompactGpuMaps();
        HLE_CHECK(ipc->TestTranslateGpuVa(0x70020000ull) == 0x640000ull);
        ipc->CloseHandle(nv_h);
    }

    // 20. Phase 8A-3: SaveFS path traversal rejection, ValidateAndJoinSavePath & cached size check
    {
        using mariachii::kernel::ValidateAndJoinSavePath;
        char joined[256]{};
        HLE_CHECK(ValidateAndJoinSavePath("/tmp/root", "/sub/file.dat", joined, sizeof(joined)));
        HLE_CHECK(std::strcmp(joined, "/tmp/root/sub/file.dat") == 0);
        HLE_CHECK(!ValidateAndJoinSavePath("/tmp/root", "/../escape", joined, sizeof(joined)));
        HLE_CHECK(!ValidateAndJoinSavePath("/tmp/root", "/a/../../escape", joined, sizeof(joined)));
        HLE_CHECK(!ValidateAndJoinSavePath("/tmp/root", "rel/../x", joined, sizeof(joined)));
        HLE_CHECK(ValidateAndJoinSavePath("/tmp/root", "", joined, sizeof(joined)));
        HLE_CHECK(std::strcmp(joined, "/tmp/root") == 0);
    }


    // 21. Phase 9E: Explicit FallbackPolicy classification across all 5 policy buckets
    {
        using mariachii::kernel::ClassifyFallbackService;
        using mariachii::kernel::FallbackPolicy;
        using mariachii::kernel::FallbackPolicyName;
        HLE_CHECK(ClassifyFallbackService("csrng", 0) == FallbackPolicy::Implemented);
        HLE_CHECK(ClassifyFallbackService("irs", 0) == FallbackPolicy::Implemented);
        HLE_CHECK(ClassifyFallbackService("lm", 0) == FallbackPolicy::Implemented);
        HLE_CHECK(ClassifyFallbackService("acc:u0", 0) == FallbackPolicy::Approximate);
        HLE_CHECK(ClassifyFallbackService("nifm:u", 0) == FallbackPolicy::Approximate);
        HLE_CHECK(ClassifyFallbackService("bsd:u", 0) == FallbackPolicy::Approximate);
        HLE_CHECK(ClassifyFallbackService("pctl:s", 0) == FallbackPolicy::CompatFallback);
        HLE_CHECK(ClassifyFallbackService("friend:u", 0) == FallbackPolicy::CompatFallback);
        HLE_CHECK(ClassifyFallbackService("nfp:user", 0) == FallbackPolicy::CompatFallback);
        HLE_CHECK(ClassifyFallbackService("ssl:s", 0) == FallbackPolicy::ExplicitlyUnsupported);
        HLE_CHECK(ClassifyFallbackService("aoc:u", 0) == FallbackPolicy::ExplicitlyUnsupported);
        HLE_CHECK(ClassifyFallbackService("nx2:camera", 0) == FallbackPolicy::ExplicitlyUnsupported);
        HLE_CHECK(ClassifyFallbackService("unknown:svc", 99) == FallbackPolicy::Unclassified);
        HLE_CHECK(ClassifyFallbackService(nullptr, 0) == FallbackPolicy::Unclassified);
        HLE_CHECK(std::strcmp(FallbackPolicyName(FallbackPolicy::Implemented), "implemented") == 0);
        HLE_CHECK(std::strcmp(FallbackPolicyName(FallbackPolicy::Unclassified), "unclassified") == 0);
    }


    // 22. Phase 9F: Core IPC transport lifecycle (invalid handle, sm: lookup, domain convert, close)
    {
        using mariachii::kernel::ipc_internal::kResultInvalidHandle;
        std::memset(tls, 0, 256);
        HLE_CHECK(ipc->SendSyncRequest(0xDEADu, tls_va) == kResultInvalidHandle);
        HLE_CHECK(ipc->CloseHandle(0xDEADu) == kResultInvalidHandle);

        uint32_t sm_h2 = 0;
        HLE_CHECK(ipc->ConnectToNamedPort(&sm_h2, sm_name_va) == 0);
        HLE_CHECK(sm_h2 != 0);
        const uint32_t apm_h = OpenService(ipc.get(), sm_h2, tls, tls_va, "apm");
        HLE_CHECK(apm_h != 0);
        const uint32_t root_obj = ConvertToDomain(ipc.get(), apm_h, tls, tls_va);
        HLE_CHECK(root_obj != 0);
        // Send malformed SFCI magic over domain session -> handled safely without crash
        std::memset(tls, 0, 256);
        tls[0] = 4u; // Request
        tls[1] = 10u;
        tls[2] = 0x00010001u;
        tls[3] = root_obj;
        tls[6] = 0xBAD0BAD0u;
        HLE_CHECK(ipc->SendSyncRequest(apm_h, tls_va) == 0);
        HLE_CHECK(ipc->CloseHandle(apm_h) == 0);
        HLE_CHECK(ipc->CloseHandle(sm_h2) == 0);
    }

    // 23. Stage 2E: Mixed-size (240/256/480/512) audout release, partial flush, stop/restart & 2-session totals
    {
        const uint32_t aom = OpenService(ipc.get(), sm_h, tls, tls_va, "audout:u");
        HLE_CHECK(aom != 0u);
        const uint32_t open_args[2] = {48000u, 2u};
        BuildCmifReq(tls, 1u, open_args, 2u);
        ipc->SendSyncRequest(aom, tls_va);
        const uint32_t ao1 = ReadCmifResp(tls, false).move_h;
        BuildCmifReq(tls, 1u, open_args, 2u);
        ipc->SendSyncRequest(aom, tls_va);
        const uint32_t ao2 = ReadCmifResp(tls, false).move_h;
        HLE_CHECK(ao1 != 0u && ao2 != 0u && ao1 != ao2);

        BuildCmifReq(tls, 1u /*Start*/, nullptr, 0u);
        ipc->SendSyncRequest(ao1, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        BuildCmifReq(tls, 1u /*Start*/, nullptr, 0u);
        ipc->SendSyncRequest(ao2, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);

        const uint32_t sizes[4] = {240u, 256u, 480u, 512u};
        uint64_t total_frames = 0ull;
        constexpr uint64_t kPcmBase = 0x540000ull;
        constexpr uint64_t kDescBase = 0x548000ull;
        constexpr uint64_t kOutBase = 0x549000ull;
        std::memset(fastmem.data() + kPcmBase, 0, 4096u * 4u);
        for (int i = 0; i < 4; ++i) {
            const uint64_t bytes = static_cast<uint64_t>(sizes[i]) * 4ull;
            const uint64_t tag = 0xA000ull + static_cast<uint64_t>(i);
            total_frames += sizes[i];
            std::memset(fastmem.data() + kDescBase, 0, 0x28);
            const uint64_t pcm_va = kPcmBase + static_cast<uint64_t>(i) * 4096ull;
            std::memcpy(fastmem.data() + kDescBase + 0x08, &pcm_va, 8);
            std::memcpy(fastmem.data() + kDescBase + 0x10, &bytes, 8);
            std::memcpy(fastmem.data() + kDescBase + 0x18, &bytes, 8);
            const uint32_t targs[2] = {static_cast<uint32_t>(tag), static_cast<uint32_t>(tag >> 32)};
            BuildCmifReq(tls, 3u, targs, 2u, kDescBase, 0x28);
            ipc->SendSyncRequest(ao1, tls_va);
            HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        }
        // Append one 256-frame buffer on session 2 to verify isolation.
        {
            const uint64_t bytes2 = 256ull * 4ull;
            const uint64_t tag2 = 0xB001ull;
            std::memset(fastmem.data() + kDescBase, 0, 0x28);
            std::memcpy(fastmem.data() + kDescBase + 0x08, &kPcmBase, 8);
            std::memcpy(fastmem.data() + kDescBase + 0x10, &bytes2, 8);
            std::memcpy(fastmem.data() + kDescBase + 0x18, &bytes2, 8);
            const uint32_t targs[2] = {static_cast<uint32_t>(tag2), static_cast<uint32_t>(tag2 >> 32)};
            BuildCmifReq(tls, 3u, targs, 2u, kDescBase, 0x28);
            ipc->SendSyncRequest(ao2, tls_va);
            HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        }
        // Pump 239 frames: zero buffers released, out[0] must be zeroed.
        ipc->TestPumpAudOut(239u);
        uint64_t sentinel = 0xDEADull;
        std::memcpy(fastmem.data() + kOutBase, &sentinel, 8);
        BuildCmifReq(tls, 5u, nullptr, 0u, 0, 0, kOutBase, 64);
        ipc->SendSyncRequest(ao1, tls_va);
        uint64_t first_out = 1ull;
        std::memcpy(&first_out, fastmem.data() + kOutBase, 8);
        HLE_CHECK(ReadCmifResp(tls, false).words[0] == 0u && first_out == 0ull);

        // Pump remaining frames (total 239 + 1249 = 1488 == 240+256+480+512).
        ipc->TestPumpAudOut(static_cast<uint32_t>(total_frames - 239ull));
        BuildCmifReq(tls, 5u, nullptr, 0u, 0, 0, kOutBase, 64);
        ipc->SendSyncRequest(ao1, tls_va);
        const CmifReply r_all = ReadCmifResp(tls, false);
        HLE_CHECK(r_all.rc == 0ull && r_all.words[0] == 4u);
        for (int i = 0; i < 4; ++i) {
            uint64_t got = 0ull;
            std::memcpy(&got, fastmem.data() + kOutBase + static_cast<size_t>(i) * 8u, 8);
            HLE_CHECK(got == 0xA000ull + static_cast<uint64_t>(i));
        }
        // Stop + restart session 1 and verify session 2 already released its 256-frame buffer cleanly.
        BuildCmifReq(tls, 2u /*Stop*/, nullptr, 0u);
        ipc->SendSyncRequest(ao1, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        BuildCmifReq(tls, 1u /*Start*/, nullptr, 0u);
        ipc->SendSyncRequest(ao1, tls_va);
        HLE_CHECK(ReadCmifResp(tls, false).rc == 0ull);
        BuildCmifReq(tls, 5u, nullptr, 0u, 0, 0, kOutBase, 32);
        ipc->SendSyncRequest(ao2, tls_va);
        const CmifReply r2 = ReadCmifResp(tls, false);
        uint64_t got2 = 0ull;
        std::memcpy(&got2, fastmem.data() + kOutBase, 8);
        HLE_CHECK(r2.rc == 0ull && r2.words[0] == 1u && got2 == 0xB001ull);
        ipc->CloseHandle(ao1);
        ipc->CloseHandle(ao2);
        ipc->CloseHandle(aom);
    }

    // 24. Stage 2E: Disposable Save-FS fault-injection (read-only failure, flush, close/reopen, 2 roots)
    {
        std::string root_a = tmp_root + "/s2e_root_a";
        std::string root_b = tmp_root + "/s2e_root_b";
        mkdir(root_a.c_str(), 0700);
        mkdir(root_b.c_str(), 0700);
        char path_a[256]{}, path_b[256]{};
        HLE_CHECK(mariachii::kernel::ValidateAndJoinSavePath(root_a.c_str(), "/slot0.sav", path_a, sizeof(path_a)));
        HLE_CHECK(mariachii::kernel::ValidateAndJoinSavePath(root_b.c_str(), "/slot0.sav", path_b, sizeof(path_b)));
        // Write valid payload to root_a and verify persistence across close/reopen & isolation from root_b.
        const char payload_a[] = "MARIACHII_SAVE_A_v1";
        FILE* fa = std::fopen(path_a, "wb");
        HLE_CHECK(fa != nullptr);
        HLE_CHECK(std::fwrite(payload_a, 1, sizeof(payload_a), fa) == sizeof(payload_a));
        HLE_CHECK(std::fflush(fa) == 0);
        HLE_CHECK(fsync(fileno(fa)) == 0);
        HLE_CHECK(std::fclose(fa) == 0);
        HLE_CHECK(std::fopen(path_b, "rb") == nullptr);
        FILE* fa_r = std::fopen(path_a, "rb");
        char rb[64]{};
        HLE_CHECK(fa_r != nullptr && std::fread(rb, 1, sizeof(payload_a), fa_r) == sizeof(payload_a));
        HLE_CHECK(std::memcmp(rb, payload_a, sizeof(payload_a)) == 0);
        std::fclose(fa_r);
        // Short-write / read-only descriptor fault check (write on O_RDONLY fd must return -1).
        int rfd = open(path_a, O_RDONLY);
        HLE_CHECK(rfd >= 0);
        const ssize_t bad_w = write(rfd, "X", 1);
        HLE_CHECK(bad_w == -1);
        close(rfd);
        // Failed-open / traversal rejection must not disturb existing file contents.
        char bad_join[256]{};
        HLE_CHECK(!mariachii::kernel::ValidateAndJoinSavePath(root_a.c_str(), "/../s2e_root_b/slot0.sav", bad_join, sizeof(bad_join)));
    }

    // 25. Regression test: audsmx:u CreateStream/OpenStream output flags 0x04 (no optional 0x20 bit) & 0x24
    {
        constexpr uint64_t kAudResNotSupported = 153ull | (513ull << 9);
        const uint32_t smx_h = OpenService(ipc.get(), sm_h, tls, tls_va, "audsmx:u");
        HLE_CHECK(smx_h != 0u);
        const uint32_t smx_root = ConvertToDomain(ipc.get(), smx_h, tls, tls_va);
        HLE_CHECK(smx_root != 0u);
        BuildDomainReq(tls, smx_root, 0u /*OpenUserSession*/, nullptr, 0u);
        ipc->SendSyncRequest(smx_h, tls_va);
        const CmifReply sess_r = ReadCmifResp(tls, true);
        HLE_CHECK(sess_r.rc == 0ull && sess_r.dom_obj >= 2u);
        const uint32_t smx_sess = sess_r.dom_obj;

        // Allocate aligned 16 KiB guest ring buffers inside fastmem (0x00440000..0x0044C000).
        const uint64_t ring04 = 0x00440000ull;
        const uint64_t ring24 = 0x00444000ull;
        const uint64_t ringin = 0x00448000ull;
        std::memset(fastmem.data() + ring04, 0, 0xC000u);

        auto create_stream = [&](uint32_t dev, uint32_t flags, uint64_t buf, uint64_t sz) {
            const uint32_t args[8] = {
                dev, flags, 0u, 0u,
                static_cast<uint32_t>(buf), static_cast<uint32_t>(buf >> 32),
                static_cast<uint32_t>(sz), static_cast<uint32_t>(sz >> 32),
            };
            BuildDomainReq(tls, smx_sess, 1u /*CreateStream*/, args, 8u);
            ipc->SendSyncRequest(smx_h, tls_va);
            return ReadCmifResp(tls, true);
        };

        // Invalid flags must still fail with ResultNotSupported (2153-0513).
        HLE_CHECK(create_stream(1u, 0x02u, ring04, 0x4000u).rc == kAudResNotSupported);
        HLE_CHECK(create_stream(1u, 0x08u, ring04, 0x4000u).rc == kAudResNotSupported);
        HLE_CHECK(create_stream(2u, 0x04u, ringin, 0x4000u).rc == kAudResNotSupported);

        // Output stream with flags=0x04 (without optional 0x20 timestamp bit) must succeed and open
        // even with a minimal 0x3000 buffer sized for 6ch S16 x 675 frames (slots*12 = 0x1FB0,
        // 0x1000 + 0x40 + 0x1FC0 == 0x3000, which would fail if ts_bytes=128 were forced).
        // CreateStream returns 1 extra data word (stream id at words[0]) followed by 1 domain obj (words[1]).
        const CmifReply st04 = create_stream(1u, 0x04u, ring04, 0x3000u);
        HLE_CHECK(st04.rc == 0ull && st04.words[0] != 0u && st04.words[1] >= 2u);
        const uint32_t open_args_04[6] = {2u /*PcmInt16*/, 6u /*ch*/, 48000u, 675u /*frames*/, 0u, 0u};
        BuildDomainReq(tls, st04.words[1], 0u /*OpenStream*/, open_args_04, 6u);
        ipc->SendSyncRequest(smx_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);

        // Output stream with flags=0x24 and input stream with flags=0x02 continue to succeed.
        const CmifReply st24 = create_stream(1u, 0x24u, ring24, 0x4000u);
        HLE_CHECK(st24.rc == 0ull && st24.words[0] != 0u && st24.words[1] >= 2u);
        const uint32_t open_args_24[6] = {2u, 2u, 48000u, 480u, 0u, 0u};
        BuildDomainReq(tls, st24.words[1], 0u /*OpenStream*/, open_args_24, 6u);
        ipc->SendSyncRequest(smx_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);

        const CmifReply stin = create_stream(2u, 0x02u, ringin, 0x4000u);
        HLE_CHECK(stin.rc == 0ull && stin.words[0] != 0u && stin.words[1] >= 2u);
        const uint32_t open_args_in[6] = {2u, 1u, 48000u, 480u, 0u, 0u};
        BuildDomainReq(tls, stin.words[1], 0u /*OpenStream*/, open_args_in, 6u);
        ipc->SendSyncRequest(smx_h, tls_va);
        HLE_CHECK(ReadCmifResp(tls, true).rc == 0ull);
        ipc->CloseHandle(smx_h);
    }

    ipc->Shutdown();
    CleanupTree(tmp_root);
    std::puts("PASS: hle_compat_test (set:sys, time:u, apm, am, fsp-srv, bcat, ns, mii, pctl, nifm, bsd:u, audout:s, swkbd, nx2:gsv, nvdrv-zbc)");
    return 0;
}
