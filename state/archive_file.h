// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "platform/file_status.h"
#include "state/archive_header.h"

#include <cstdio>
#include <dirent.h>
#include <string>

namespace mariachii::state::archive_file {

inline std::string Parent(const std::string& file) {
    const auto slash = file.rfind('/');
    return slash == std::string::npos ? "." : file.substr(0, slash ? slash : 1);
}

inline bool Sync(const std::string& directory) {
    const int fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
    if (fd < 0) return false;
    const bool ok = !::fsync(fd);
    return !::close(fd) && ok;
}

inline bool Absent(const std::string& file) {
    struct stat st{};
    return platform::StatNoFollow(file.c_str(), &st) && errno == ENOENT;
}

inline bool Clear(const std::string& file) {
    return Absent(file + ".replacing") && Absent(file + ".committed");
}

inline bool Matches(const std::string& file, const struct stat& expected, bool moved = false) {
    if (!expected.st_mode) return Absent(file);
    struct stat st{};
    if (platform::StatNoFollow(file.c_str(), &st) || !platform::SingleRegularFile(st)) return false;
    return st.st_mode == expected.st_mode && st.st_dev == expected.st_dev && st.st_ino == expected.st_ino &&
           st.st_size == expected.st_size && st.st_mtim.tv_sec == expected.st_mtim.tv_sec &&
           st.st_mtim.tv_nsec == expected.st_mtim.tv_nsec &&
           (moved || (st.st_ctim.tv_sec == expected.st_ctim.tv_sec && st.st_ctim.tv_nsec == expected.st_ctim.tv_nsec));
}

// A rename updates ctime. Match both inodes, lengths and mtime, and bind
// the journal to the original path. The journal never supplies a target path.
inline std::string IdentityOf(const struct stat& st) {
    return std::to_string(uint64_t(st.st_dev)) + "_" + std::to_string(uint64_t(st.st_ino)) + "_" +
           std::to_string(st.st_size) + "_" + std::to_string(st.st_mtim.tv_sec) + "_" +
           std::to_string(st.st_mtim.tv_nsec);
}

inline std::string Entry(const std::string& file, const std::string& pair) {
    const auto record = file + "\n" + pair;
    return pair + "." + std::to_string(Crc32(record.data(), record.size()));
}

// An interrupted replacement always returns to the prior state. Only a
// committed journal can retire the old inode. Refuse unrecognized contents.
inline bool Recover(const std::string& file) {
    const auto replacing = file + ".replacing", committed = file + ".committed";
    const bool pending = !Absent(replacing), done = !Absent(committed);
    if (!pending && !done) return true;
    if (pending && done) return false;
    const auto& journal = pending ? replacing : committed;
    struct stat folder{};
    if (platform::StatNoFollow(journal.c_str(), &folder) || !S_ISDIR(folder.st_mode)) return false;
    DIR* dir = ::opendir(journal.c_str());
    if (!dir) return false;
    std::string name;
    bool ok = true;
    for (;;) {
        errno = 0;
        const auto* item = ::readdir(dir);
        if (!item) { ok = !errno; break; }
        const std::string part = item->d_name;
        if (part == "." || part == "..") continue;
        if (!name.empty()) { ok = false; break; }
        name = part;
    }
    if (::closedir(dir) || !ok) return false;
    struct stat current{};
    if (platform::StatNoFollow(file.c_str(), &current)) {
        if (errno != ENOENT || done || name.empty()) return false;
    } else if (!S_ISREG(current.st_mode)) {
        return false;
    }
    const auto parent = Parent(file);
    if (!name.empty()) {
        const auto prior = journal + "/" + name;
        struct stat old{};
        if (platform::StatNoFollow(prior.c_str(), &old) || !S_ISREG(old.st_mode)) return false;
        const auto pair = name.substr(0, name.find('.'));
        const auto prefix = IdentityOf(old) + "+";
        if (name != Entry(file, pair) || !pair.starts_with(prefix) || pair.size() <= prefix.size() ||
            (current.st_mode && pair != prefix + IdentityOf(current))) return false;
        if (done) {
            if (::unlink(prior.c_str())) return false;
        } else if (::rename(prior.c_str(), file.c_str())) {
            return false;
        }
    }
    return Sync(parent) && Sync(journal) && !::rmdir(journal.c_str()) && Sync(parent);
}

// Both checkpoint archives and save trees commit by moving a sibling journal.
// If the final sync fails, reverse only the journal we just moved. Two failures
// leave both marker names present so boot cannot discard either generation.
inline bool CommitJournal(const std::string& pending, const std::string& committed) {
    const auto parent = Parent(pending);
    struct stat owner{};
    if (platform::StatNoFollow(pending.c_str(), &owner) || !S_ISDIR(owner.st_mode) || !Absent(committed))
        return false;
    if (!::rename(pending.c_str(), committed.c_str()) && Sync(parent)) return true;
    for (int retry = 0; retry < 2; ++retry) {
        struct stat journal{};
        if (!Absent(pending) || platform::StatNoFollow(committed.c_str(), &journal) ||
            !S_ISDIR(journal.st_mode) || journal.st_dev != owner.st_dev || journal.st_ino != owner.st_ino)
            break;
        if (!::rename(committed.c_str(), pending.c_str())) {
            Sync(parent);
            return false;
        }
    }
    if (!Absent(committed) && !::mkdir(pending.c_str(), 0700)) Sync(parent);
    return false;
}

inline bool Publish(const std::string& file, const std::string& scratch,
                    const struct stat& before, const struct stat& after) {
    if (!Clear(file)) return false;
    const auto parent = Parent(file);
    if (!before.st_mode) return !::rename(scratch.c_str(), file.c_str()) && Sync(parent);
    const auto replacing = file + ".replacing", committed = file + ".committed";
    const auto prior = replacing + "/" + Entry(file, IdentityOf(before) + "+" + IdentityOf(after));
    if (::mkdir(replacing.c_str(), 0700)) return false;
    // Directory syncs can take long enough for an external file operation.
    // Recheck ownership before each move, leaving ambiguous journals intact.
    if (!Sync(parent) || !Matches(file, before) || !Absent(prior) ||
        ::rename(file.c_str(), prior.c_str()) || !Sync(replacing) || !Sync(parent) ||
        !Matches(prior, before, true) || !Matches(scratch, after) || !Absent(file) ||
        ::rename(scratch.c_str(), file.c_str()) || !Sync(parent) ||
        !Matches(prior, before, true) || !Matches(file, after, true) ||
        !CommitJournal(replacing, committed)) {
        if (Absent(committed)) Recover(file);
        return false;
    }
    // Durable commit. Interrupted cleanup is safe to retry on the next boot.
    Recover(file);
    return true;
}

} // namespace mariachii::state::archive_file
