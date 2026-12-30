// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "platform/file_status.h"
#include "state/archive_file.h"
#include "ui/quick_menu.h"

#include <string>

namespace mariachii::ui::sol::handoff {

struct FileVersion {
    uint64_t device = 0, inode = 0;
    int64_t size = -1, modified = 0, modified_ns = 0, changed = 0, changed_ns = 0;
    bool operator==(const FileVersion&) const = default;

    // A rename changes ctime. Only ignore it when identifying our own moved file.
    std::string MovedKey() const {
        return std::to_string(device) + " " + std::to_string(inode) + " " + std::to_string(size) +
               " " + std::to_string(modified) + " " + std::to_string(modified_ns) + " ";
    }
    std::string Key() const {
        return MovedKey() + std::to_string(changed) + " " + std::to_string(changed_ns) + "\n";
    }
};

inline FileVersion Version(const struct stat& st) {
    if (!S_ISREG(st.st_mode) || st.st_size < 0) return {0, 0, -2};
    return {uint64_t(st.st_dev), uint64_t(st.st_ino), st.st_size,
            st.st_mtim.tv_sec, st.st_mtim.tv_nsec, st.st_ctim.tv_sec, st.st_ctim.tv_nsec};
}

inline FileVersion Version(const std::string& path) {
    struct stat st{};
    if (platform::StatNoFollow(path.c_str(), &st)) {
        if (errno == ENOENT &&
            !platform::StatNoFollow(path.substr(0, path.rfind('/')).c_str(), &st) && S_ISDIR(st.st_mode))
            return {};
        return {0, 0, -2};
    }
    return Version(st);
}

inline bool Numbered(const std::string& root, const std::string& path) {
    for (int i = 0; i < kSlots; ++i)
        if (path == root + "/slot_" + std::to_string(i) + ".sol") return true;
    return false;
}

struct Selection {
    FileVersion target;
};

inline std::string Record(const std::string& root, const std::string& path, const Selection* expected = nullptr) {
    if (!Numbered(root, path) && path != root + "/resume.sol" && path != root + "/pending_resume.sol") return {};
    const auto target = Version(path);
    if (target.size <= 0 || (expected && target != expected->target) || !state::archive_file::Clear(path)) return {};
    return "SolLoad3\n" + target.Key() + path;
}

} // namespace mariachii::ui::sol::handoff
