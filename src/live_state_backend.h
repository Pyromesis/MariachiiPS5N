// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "src/quick_session.h"
#include "state/checkpoint.h"
#include "ui/quick_handoff.h"
#include "ui/save_store.h"

#include <cstdint>
#include <memory>
#include <string>

namespace mariachii {
namespace cpu {
struct CpuState;
}
namespace gpu {
class ParallelRecorder;
class Stage1FrontEnd;
} // namespace gpu
namespace kernel {
class Microkernel;
}
namespace memory {
class GuestMemory;
}

// Wires state::Checkpoint + ui::SaveStore + live IpcHle / Stage1FrontEnd / ParallelRecorder
// adapters into QuickSession::StateBackend and handles soft-restart boot restoration.
class LiveStateSession {
public:
    LiveStateSession();
    ~LiveStateSession();

    LiveStateSession(const LiveStateSession&) = delete;
    LiveStateSession& operator=(const LiveStateSession&) = delete;

    // Must be called immediately after static binary loading and initial TLS setup,
    // before any guest instructions execute, so Ram::Baseline hashes the clean initial image.
    bool Init(memory::GuestMemory& mem, kernel::Microkernel& kernel, cpu::CpuState& main_state,
              gpu::ParallelRecorder* recorder, gpu::Stage1FrontEnd* stage1,
              const std::string& profile_root, uint64_t profile_id,
              uint64_t storage_key, uint64_t program_id);

    bool Ready() const { return ready_; }
    state::Identity Key() const { return checkpoint_.Key(); }
    StateBackend MakeQuickBackend();
    void SetProgress(state::Archive::Progress cb, void* user) {
        progress_cb_ = cb;
        progress_user_ = user;
    }

    bool SaveToFile(const std::string& path, const state::Preview& preview, std::string* err = nullptr,
                    const ui::sol::handoff::FileVersion* selected = nullptr);
    bool VerifyFile(const std::string& path, state::Preview& preview, std::string* err = nullptr) const;
    bool PrepareLoad(const std::string& path, std::string* err = nullptr) const;
    bool RestoreFromFile(const std::string& path, std::string* err = nullptr,
                         const ui::sol::handoff::FileVersion* selected = nullptr);
    uint64_t RestoredGameMs() const { return restored_game_ms_; }

private:
    class LiveIpcBackend;
    class LiveFsBackend;
    class LiveAudioHidBackend;
    class LiveGpuBackend;

    uint32_t ExpectedFlags() const;
    state::CheckpointOptions BuildOptions();
    bool CheckStorage(std::string* err, bool recover = false) const;
    bool CheckExternalTrees(uint64_t expected, std::string* err) const;
    bool TransferExternalTrees(state::Archive& ar, uint64_t& digest, std::string* err) const;

    bool ready_ = false;
    uint64_t program_id_ = 0;
    std::string profile_root_, sd_root_;
    uint64_t restored_game_ms_ = 0;
    memory::GuestMemory* mem_ = nullptr;
    kernel::Microkernel* kernel_ = nullptr;
    cpu::CpuState* main_state_ = nullptr;
    gpu::ParallelRecorder* recorder_ = nullptr;
    gpu::Stage1FrontEnd* stage1_ = nullptr;

    state::Checkpoint checkpoint_{};
    std::unique_ptr<ui::SaveStore> save_store_;
    std::unique_ptr<LiveIpcBackend> ipc_backend_;
    std::unique_ptr<LiveFsBackend> fs_backend_;
    std::unique_ptr<LiveAudioHidBackend> audio_hid_backend_;
    std::unique_ptr<LiveGpuBackend> gpu_backend_;
    state::SaveTreeBackend save_tree_backend_{};
    state::Archive::Progress progress_cb_ = nullptr;
    void* progress_user_ = nullptr;
    mutable std::string last_verified_path_;
    mutable ui::sol::handoff::FileVersion last_verified_{};
};

} // namespace mariachii
