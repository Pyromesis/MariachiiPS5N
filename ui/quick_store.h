// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "state/archive_header.h"
#include "ui/quick_handoff.h"
#include "ui/quick_menu.h"
#include "ui/ui_renderer.h"

#include <array>

namespace mariachii::ui::sol {

// A single player and application. No traffic in the render or HID hot paths.
// All file mutations are restricted to the paused session or final teardown.
class Store {
public:
    using SlotInspectFn = bool (*)(void* user, const std::string& path, state::Preview& out, bool verify);

    bool Open(const std::string& profile, uint64_t program, Menu& menu, std::string mounts = "/mnt");
    bool SavePreferences(const Preferences& preferences) const;
    const std::string& Directory() const { return root_; }
    std::string SlotPath(int index) const;
    std::string ResumePath() const;
    std::string PendingPath() const;
    bool RemoveResume() const;
    bool WritePendingLoad(const std::string& path, const handoff::Selection* expected = nullptr) const;
    // False without rejection means there was no restart request.
    bool ConsumePendingLoad(std::string& out_path, bool* rejected = nullptr) const;
    handoff::FileVersion ClaimedVersion(const std::string& path) const;
    bool FinishPendingLoad(const std::string& path, bool success) const;
    bool SyncSlots(Menu& menu, uint64_t expected_title = 0, uint64_t expected_schema = 0,
                   SlotInspectFn inspect = nullptr, void* inspect_user = nullptr,
                   state::Identity expected_identity = {}, uint32_t expected_flags = 0) const;
    bool SlotUnchanged(int index) const;
    handoff::FileVersion SlotVersion(int index) const {
        return index >= -1 && index < kSlots ? versions_[size_t(index + 1)] : handoff::FileVersion{0, 0, -2};
    }
    uint64_t SlotRevision(int index) const;
    bool ReadSlotThumbnail(int index, UiBitmap& out, uint64_t expected_title = 0,
                           uint64_t expected_schema = 0) const;

    bool Capture(const UiBitmap& frame, uint64_t wall_ms);
    int IndexOf(uint64_t stable_id) const;
    bool Remove(int index, uint64_t expected_id = 0);
    bool Export(int index, uint64_t expected_id = 0) const;
    bool Read(int index, UiBitmap& out) const;
    int Count() const { return int(shots_.size()); }
    uint64_t Created(int index) const { return index >= 0 && index < Count() ? shots_[index].id : 0; }

    static bool PrepareThumbnail(const UiBitmap& frame, std::vector<uint8_t>& out_png);
    static bool Encode(const UiBitmap& image, std::vector<uint8_t>& bytes, bool fast = true);
    static bool Decode(const std::vector<uint8_t>& bytes, UiBitmap& image);
    static UiBitmap Resize(const UiBitmap& frame, unsigned width, unsigned height);
    static UiBitmap Filtered(const UiBitmap& frame, Filter filter);
    static UiBitmap Crop(const UiBitmap& frame, const Picture& picture);

private:
    using FileVersion = handoff::FileVersion;
    struct Shot {
        uint64_t id;
        FileVersion version;
    };
    bool ShotUnchanged(int index, uint64_t expected_id) const;
    std::string Name(uint64_t value) const;
    std::string root_, mounts_, id_;
    mutable std::string active_restart_;
    std::vector<Shot> shots_;
    mutable std::array<FileVersion, kSlots + 1> versions_{};
    mutable std::array<SlotStatus, kSlots + 1> statuses_{};
    mutable std::array<uint64_t, kSlots + 1> revisions_{};
};

} // namespace mariachii::ui::sol
