// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "state/audio_state.h"
#include "state/fs_state.h"
#include "state/gpu_state.h"
#include "state/ipc_state.h"
#include "state/process.h"
#include "state/ram.h"

#include <cstdint>
#include <string>

namespace mariachii::state {

// Decoupled callback adapter for live Save directory snapshots (e.g. ui::SaveStore)
// so state/ does not hard-link ui/save_store.cpp into targets that omit it.
struct SaveTreeBackend {
    void* user = nullptr;
    bool (*transfer)(void* user, Archive& ar) = nullptr;
};

struct CheckpointOptions {
    uint32_t sections_mask = kSecRam | kSecCpu;
    IpcBackend* ipc = nullptr;
    FsBackend* fs = nullptr;
    AudioHidBackend* audio_hid = nullptr;
    GpuBackend* gpu = nullptr;
    SaveTreeBackend* save_tree = nullptr;
    gpu::Stage1FrontEnd* stage1 = nullptr;
    gpu::ParallelRecorder* recorder = nullptr;
    // The boot coordinator reopens these only after the archive closes and
    // the staged save tree is installed. A stream transfer cannot commit it.
    FsSnapshot* deferred_fs = nullptr;
};

class Checkpoint {
public:
    static bool InspectAndVerify(const std::string& path, Identity id, Preview& out,
                                 Archive::Progress progress = nullptr, void* progress_user = nullptr);

    bool Init(memory::GuestMemory& mem, uint64_t title, uint64_t profile);
    Identity Key() const { return id_; }
    bool Transfer(Archive& ar, kernel::Microkernel& kernel, cpu::CpuState& main);
    bool Transfer(Archive& ar, kernel::Microkernel& kernel, cpu::CpuState& main,
                  const CheckpointOptions& opts);
    bool Prepare(kernel::Microkernel& kernel, cpu::CpuState& main);
    void Start(kernel::Microkernel& kernel, cpu::CpuState& main);

    const AudioRestoreActions& LastAudioActions() const { return last_audio_actions_; }
    const GpuResyncTriggers& LastGpuResync() const { return last_gpu_resync_; }

private:
    Identity id_{};
    Ram ram_;
    Process process_;
    AudioRestoreActions last_audio_actions_{};
    GpuResyncTriggers last_gpu_resync_{};
};

} // namespace mariachii::state
