// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include "kernel/microkernel.h"
#include "state/checkpoint.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <filesystem>
#include <unistd.h>

namespace mariachii {
struct CheckpointPlayback {
    state::Checkpoint checkpoint;
    const char* destination = nullptr;
    uint64_t after = 0;
    cpu::CpuState* main = nullptr;
    bool completed = false;

    bool Init(memory::GuestMemory& mem, kernel::Microkernel& k, cpu::CpuState& st, const char* in, const char* out,
              unsigned ms) {
        if (!in && !out) return true;
        if (!checkpoint.Init(mem, k.ProgramId(), 1)) return false;
        main = &st;
        destination = out;
        if (in) {
            state::Archive ar;
            state::Preview meta;
            if (!state::Archive::Inspect(in, checkpoint.Key(), meta, /*verify=*/true)) {
                std::fprintf(stderr, "run-nro: FAIL | checkpoint inspect failed for %s\n", in);
                return false;
            }
            if (!ar.Open(in, checkpoint.Key(), meta)) {
                std::fprintf(stderr, "run-nro: FAIL | checkpoint open failed: %s\n", ar.Error());
                return false;
            }
            const char* sdmc_c = k.Ipc().SdmcDir();
            const std::string sdmc_dir = sdmc_c ? sdmc_c : "";
            state::PosixFsBackend fs_backend("", sdmc_dir, {k.ProgramId(), 0u, 0ull, 0ull, ""});
            state::CheckpointOptions opts{};
            if ((ar.Flags() & state::kSecFs) != 0u) {
                opts.sections_mask |= state::kSecFs;
                opts.fs = &fs_backend;
            }
            if (!checkpoint.Transfer(ar, k, st, opts) || !ar.Finish() || !checkpoint.Prepare(k, st)) {
                std::fprintf(stderr, "run-nro: FAIL | checkpoint load at %llu: %s\n",
                             (unsigned long long)ar.Position(), ar.Error());
                return false;
            }
            if ((ar.Flags() & state::kSecFs) != 0u) {
                const int restored_fd = fs_backend.GetFileFd(2u);
                if (restored_fd < 0 || ::lseek(restored_fd, 0, SEEK_CUR) != 128) {
                    std::fprintf(stderr, "run-nro: FAIL | restored SDMC FS handle/offset mismatch\n");
                    return false;
                }
            }
            checkpoint.Start(k, st);
        }
        after = platform::NowNs() + uint64_t(ms) * 1000000;
        return true;
    }

    bool Tick(kernel::Microkernel& k) {
        if (!destination || completed || k.StopRequested() || platform::NowNs() < after) return false;
        if (!k.Pausing()) k.RequestPause();
        if (!k.TryFreeze(*main)) return false;
        auto& ipc = k.Ipc();
        ipc.SetPlayback(0);
        if (!ipc.TakeDisplay()) return true;
        state::Archive ar;
        const char* sdmc_c = ipc.SdmcDir();
        const std::string sdmc_dir = sdmc_c ? sdmc_c : "";
        state::PosixFsBackend fs_backend("", sdmc_dir, {k.ProgramId(), 0u, 0ull, 0ull, ""});
        state::CheckpointOptions opts{};
        int probe_fd = -1;
        if (!sdmc_dir.empty() && std::filesystem::exists(sdmc_dir + "/sol_probe.bin") &&
            fs_backend.OpenFileHandle(2u, state::FsKind::Sdmc, state::kFsOpenRead, "/sol_probe.bin", 0, false,
                                      &probe_fd) &&
            ::lseek(probe_fd, 128, SEEK_SET) == 128) {
            opts.sections_mask |= state::kSecFs;
            opts.fs = &fs_backend;
        }
        const uint64_t wall_ms = std::max<uint64_t>(1ull, platform::NowNs() / 1000000ull);
        completed = ar.Create(destination, checkpoint.Key(), {wall_ms, 0, {}}) &&
                    checkpoint.Transfer(ar, k, *main, opts) && ar.Finish();
        if (!completed)
            std::fprintf(stderr, "run-nro: FAIL | checkpoint capture at %llu: %s\n",
                         (unsigned long long)ar.Position(), ar.Error());
        ipc.ReleaseDisplay(1, false);
        ipc.SetPlayback(1);
        k.ResumeGuest(1);
        if (!completed) k.RequestStop();
        return true;
    }
};
} // namespace mariachii
