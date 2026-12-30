// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "state/fs_state.h"
#include "platform/file_status.h"
#if defined(__PROSPERO__) && !defined(MARIACHII_PUBLIC_BUILD)
#include "platform/ps5/log.h"
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace mariachii::state {
namespace {

bool SetErr(std::string* err, const char* msg) {
    if (err) *err = msg;
    return false;
}

bool ValidDomId(uint32_t id) { return id >= 2u && id < 8192u; }

struct FileLockKey {
    uint8_t fs_kind = 0;
    uint64_t foreign_program_id = 0;
    std::string rel_path;
    bool operator==(const FileLockKey& o) const = default;
};

struct FileLockKeyHash {
    size_t operator()(const FileLockKey& k) const {
        size_t h = std::hash<uint8_t>{}(k.fs_kind);
        h ^= std::hash<uint64_t>{}(k.foreign_program_id) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= std::hash<std::string>{}(k.rel_path) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }
};

bool SplitRelPath(std::string_view rel_path, std::vector<std::string>& out_parts) {
    out_parts.clear();
    if (rel_path == "/") return true;
    if (!ValidateFsRelPath(rel_path, false)) return false;
    size_t pos = 1;
    while (pos < rel_path.size()) {
        const size_t next = rel_path.find('/', pos);
        if (next == std::string_view::npos) {
            out_parts.emplace_back(rel_path.substr(pos));
            break;
        }
        out_parts.emplace_back(rel_path.substr(pos, next - pos));
        pos = next + 1;
    }
    return !out_parts.empty();
}

int OpenRootDirFd(const std::string& root) {
    if (root.empty()) return -1;
    // The console's openat shim tracks directory descriptors it opened.
    return ::openat(AT_FDCWD, root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
}

int OpenRelativeFileAt(const std::string& root, std::string_view rel_path, int flags, mode_t mode) {
    std::vector<std::string> parts;
    if (!SplitRelPath(rel_path, parts) || parts.empty()) return -1;
    int cur_fd = OpenRootDirFd(root);
    if (cur_fd < 0) return -1;
    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        int next_fd = ::openat(cur_fd, parts[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
        if (next_fd < 0 && (flags & O_CREAT) != 0 && errno == ENOENT) {
            if (::mkdirat(cur_fd, parts[i].c_str(), 0755) == 0 || errno == EEXIST) {
                next_fd = ::openat(cur_fd, parts[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
            }
        }
        ::close(cur_fd);
        if (next_fd < 0) return -1;
        cur_fd = next_fd;
    }
    const int fd = ::openat(cur_fd, parts.back().c_str(), flags | O_NOFOLLOW, mode);
    const int err = errno;
    ::close(cur_fd);
    errno = err;
    return fd;
}

int OpenRelativeDirAt(const std::string& root, std::string_view rel_path) {
    std::vector<std::string> parts;
    if (!SplitRelPath(rel_path, parts)) return -1;
    int cur_fd = OpenRootDirFd(root);
    if (cur_fd < 0) return -1;
    for (const auto& seg : parts) {
        const int next_fd = ::openat(cur_fd, seg.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
        const int err = errno;
        ::close(cur_fd);
        if (next_fd < 0) {
            errno = err;
            return -1;
        }
        cur_fd = next_fd;
    }
    return cur_fd;
}

bool SameVersion(const struct stat& a, const struct stat& b) {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
           a.st_mtim.tv_sec == b.st_mtim.tv_sec && a.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
           a.st_ctim.tv_sec == b.st_ctim.tv_sec && a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
}

struct StagedFdGuard {
    std::vector<PosixFsBackend::OpenFile> files;
    ~StagedFdGuard() {
        for (auto& f : files) {
            if (f.owned && f.fd >= 0) ::close(f.fd);
        }
    }
};

} // namespace

bool SafeName(std::string_view name) {
    if (name.empty() || name == "." || name == ".." || name.size() > 255u) return false;
    for (unsigned char ch : name) {
        if (ch < 32u || ch == 127u || ch == '/' || ch == '\\' || ch == ':') return false;
    }
    return true;
}

bool ValidateFsRelPath(std::string_view rel_path, bool allow_root) {
    if (rel_path.empty() || rel_path.size() > kMaxFsRelPath) return false;
    if (rel_path == "/") return allow_root;
    if (rel_path.front() != '/' || rel_path.back() == '/') return false;
    size_t pos = 1;
    while (pos < rel_path.size()) {
        const size_t next = rel_path.find('/', pos);
        const std::string_view seg =
            (next == std::string_view::npos) ? rel_path.substr(pos) : rel_path.substr(pos, next - pos);
        if (!SafeName(seg)) return false;
        if (next == std::string_view::npos) break;
        pos = next + 1;
    }
    return true;
}

bool ValidateFsSnapshot(const FsSnapshot& snap, std::string* err) {
    if (snap.root.romfs_mode > 2u) return SetErr(err, "Invalid FS RomFS mode");
    if (snap.root.save_key_hex.size() > 64u ||
        snap.root.save_key_hex.find('\0') != std::string::npos)
        return SetErr(err, "Invalid FS save key metadata");
    if (snap.rom_storages.size() > kMaxFsRomStorages)
        return SetErr(err, "Too many RomFS storage handles");
    if (snap.files.size() > kMaxFsFiles)
        return SetErr(err, "Too many open FS file handles");
    if (snap.dirs.size() > kMaxFsDirs)
        return SetErr(err, "Too many open FS directory handles");

    std::unordered_set<uint32_t> used_dom_ids;
    used_dom_ids.reserve(snap.rom_storages.size() + snap.files.size() + snap.dirs.size());

    for (const auto& r : snap.rom_storages) {
        if (!ValidDomId(r.dom_obj_id)) return SetErr(err, "Invalid RomFS storage domain ID");
        if (uint8_t(r.storage_kind) > uint8_t(FsStorageKind::ProgramIndex))
            return SetErr(err, "Invalid RomFS storage kind");
        if (!used_dom_ids.insert(r.dom_obj_id).second)
            return SetErr(err, "Duplicate FS domain object ID");
    }

    uint64_t remaining = kMaxFsDigestBytes;
    std::unordered_map<FileLockKey, const FsFileRecord*, FileLockKeyHash> lock_map;
    lock_map.reserve(snap.files.size());

    for (const auto& f : snap.files) {
        if (!ValidDomId(f.dom_obj_id)) return SetErr(err, "Invalid FS file domain ID");
        if (uint8_t(f.fs_kind) > uint8_t(FsKind::ForeignSave))
            return SetErr(err, "Invalid FS file kind");
        if (f.open_flags == 0u || (f.open_flags & ~(kFsOpenRead | kFsOpenWrite)) != 0u)
            return SetErr(err, "Invalid FS file open flags");
        if ((f.fs_kind == FsKind::ForeignSave) != (f.foreign_program_id != 0ull) ||
            (f.foreign_program_id && f.foreign_program_id == snap.root.program_id))
            return SetErr(err, "Invalid foreign program ID on FS file");
        if (!ValidateFsRelPath(f.rel_path, false))
            return SetErr(err, "Invalid FS file relative path");
        if (f.file_size > uint64_t(INT64_MAX) || f.cursor_offset > uint64_t(INT64_MAX))
            return SetErr(err, "FS file size or cursor exceeds off_t range");
        if (f.digest_bytes != f.file_size)
            return SetErr(err, "Incomplete FS file digest");
        if (!used_dom_ids.insert(f.dom_obj_id).second)
            return SetErr(err, "Duplicate FS domain object ID");

        auto& first = lock_map[{uint8_t(f.fs_kind), f.foreign_program_id, f.rel_path}];
        if (!first) {
            if (f.file_size > remaining) return SetErr(err, "Open files exceed the FS verification budget");
            remaining -= f.file_size;
            first = &f;
        } else if ((f.open_flags | first->open_flags) & kFsOpenWrite) {
            return SetErr(err, "Conflicting exclusive write lock on FS file");
        } else if (f.file_size != first->file_size || f.content_digest != first->content_digest) {
            return SetErr(err, "Conflicting versions of the same open file");
        }
    }

    size_t total_dir_entries = 0;
    for (const auto& d : snap.dirs) {
        if (!ValidDomId(d.dom_obj_id)) return SetErr(err, "Invalid FS directory domain ID");
        if (uint8_t(d.fs_kind) > uint8_t(FsKind::ForeignSave))
            return SetErr(err, "Invalid FS directory kind");
        if (d.open_mode == 0u || (d.open_mode & ~(kFsOpenDirs | kFsOpenFiles)) != 0u)
            return SetErr(err, "Invalid FS directory open mode");
        if ((d.fs_kind == FsKind::ForeignSave) != (d.foreign_program_id != 0ull) ||
            (d.foreign_program_id && d.foreign_program_id == snap.root.program_id))
            return SetErr(err, "Invalid foreign program ID on FS directory");
        if (!ValidateFsRelPath(d.rel_path, true))
            return SetErr(err, "Invalid FS directory relative path");
        if (d.entries.size() > kMaxFsTotalDirEntries - total_dir_entries)
            return SetErr(err, "Global FS directory entry cap exceeded");
        total_dir_entries += d.entries.size();
        if (d.cursor > d.entries.size())
            return SetErr(err, "FS directory cursor out of range");
        if (!used_dom_ids.insert(d.dom_obj_id).second)
            return SetErr(err, "Duplicate FS domain object ID");

        for (const auto& e : d.entries) {
            if (e.type > 1u || e.size < 0)
                return SetErr(err, "Invalid FS directory entry metadata");
            const size_t len = ::strnlen(e.name, sizeof(e.name));
            if (len == 0 || len >= sizeof(e.name) || !SafeName(std::string_view(e.name, len)))
                return SetErr(err, "Invalid FS directory entry name");
        }
    }

    return true;
}

bool CheckFsDirectory(const std::string& root, std::string_view rel_path) {
    const int fd = OpenRelativeDirAt(root, rel_path);
    return fd >= 0 && ::close(fd) == 0;
}

bool ComputeFdContentDigest(int fd, uint64_t file_size, uint64_t* out_digest, uint64_t* out_digest_bytes,
                            FsCanceled canceled, const void* context) {
    if (fd < 0 || !out_digest || !out_digest_bytes || file_size > kMaxFsDigestBytes) return false;
    uint32_t crc = 0u;
    uint64_t fnv = 14695981039346656037ull;
    std::array<uint8_t, 65536> buf;
    for (uint64_t done = 0; done < file_size;) {
        if (canceled && canceled(context)) return false;
        const size_t want = static_cast<size_t>(std::min<uint64_t>(buf.size(), file_size - done));
        const ssize_t n = ::pread(fd, buf.data(), want, static_cast<off_t>(done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        crc = Crc32Update(crc, buf.data(), static_cast<size_t>(n));
        for (ssize_t i = 0; i < n; ++i) {
            fnv ^= buf[static_cast<size_t>(i)];
            fnv *= 1099511628211ull;
        }
        done += static_cast<uint64_t>(n);
    }
    *out_digest_bytes = file_size;
    *out_digest = (uint64_t(crc) << 32) ^ fnv;
    return true;
}

namespace {

// Match the canonical sibling names constructed by FSP. In particular a
// journal or staging suffix never names a guest mount.
bool ExternalSaveRoot(std::string_view name, uint64_t program) {
    auto hex_id = [](std::string_view text, uint64_t& value) {
        if (text.size() != 16 || text.find_first_not_of("0123456789ABCDEF") != std::string_view::npos)
            return false;
        return std::from_chars(text.data(), text.data() + text.size(), value, 16).ec == std::errc{};
    };
    uint64_t id = 0;
    if (hex_id(name, id)) return program == 0 || (id && id != program);
    if (name.starts_with("sys_")) return hex_id(name.substr(4), id);
    if (name.starts_with("tmp_")) return hex_id(name.substr(4), id) && id == program;
    if (!name.starts_with("cache_") || name.size() <= 23 || name[22] != '_' ||
        !hex_id(name.substr(6, 16), id) || id != program) return false;
    const auto index = name.substr(23);
    if (index.size() > 1 && index.front() == '0') return false;
    uint16_t value = 0;
    const auto end = index.data() + index.size();
    const auto parsed = std::from_chars(index.data(), end, value);
    return parsed.ec == std::errc{} && parsed.ptr == end;
}

// Keep checkpoint diagnostics independent of the player's paths and data.
bool TreeFailure([[maybe_unused]] char tree, [[maybe_unused]] const char* stage,
                 [[maybe_unused]] unsigned depth, [[maybe_unused]] int error = 0) {
#if defined(__PROSPERO__) && !defined(MARIACHII_PUBLIC_BUILD)
    const int saved = errno;
    platform::Log("state: external tree=%c stage=%s depth=%u errno=%d", tree, stage, depth, error);
    errno = saved;
#endif
    return false;
}

// Open each component separately, including the configured root's parents.
// Only ENOENT on an optional tree can represent an absent directory.
bool OpenTreeRoot(const std::string& path, bool optional, int& fd) {
    fd = -1;
    const char tree = optional ? 'M' : 'S';
    if (path.empty() || path.size() > kMaxFsRelPath) return TreeFailure(tree, "root-length", 0);
    const bool absolute = path.front() == '/';
    std::vector<std::string> parts;
    if (!SplitRelPath(absolute ? path : "/" + path, parts) || parts.empty())
        return TreeFailure(tree, "root-components", 0);
    constexpr int flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK;
    if (absolute) parts.front().insert(0, 1, '/');
    unsigned depth = 0;
    for (const auto& part : parts) {
        // Start with openat so the console SDK can resolve later relative opens.
        const int next = ::openat(fd < 0 ? AT_FDCWD : fd, part.c_str(), flags);
        const int error = errno;
        if (fd >= 0 && ::close(fd)) {
            const int close_error = errno;
            if (next >= 0) ::close(next);
            return TreeFailure(tree, "root-close", depth, close_error);
        }
        fd = next;
        if (fd < 0) return (optional && error == ENOENT) || TreeFailure(tree, "root-open", depth, error);
        ++depth;
    }
    return true;
}

struct ExternalTrees {
    uint64_t program;
    FsCanceled canceled;
    const void* context;
    size_t remaining_entries = kMaxFsTotalDirEntries;
    uint64_t remaining_bytes = kMaxFsDigestBytes;
    uint64_t hash = 14695981039346656037ull;
    char tree = 'S';

    bool Running() const {
        return !canceled || !canceled(context) || TreeFailure(tree, "canceled", 0);
    }

    // Frame every name, count and file digest, independent of inode, host
    // location, timestamps and the filesystem's directory enumeration order.
    void Byte(uint8_t value) { hash = (hash ^ value) * 1099511628211ull; }
    void Number(uint64_t value) {
        for (unsigned n = 0; n < 8; ++n) {
            Byte(static_cast<uint8_t>(value));
            value >>= 8;
        }
    }

    // Takes ownership of fd. Directory descriptors stay pinned throughout
    // recursion so a replacement path cannot redirect a child lookup.
    bool Visit(int fd, bool save_parent, unsigned depth, size_t length) {
        struct stat before{}, after{};
        bool ok = Running();
        if (ok && ::fstat(fd, &before)) ok = TreeFailure(tree, "stat", depth, errno);
        auto stable = [&] {
            if (::fstat(fd, &after)) return TreeFailure(tree, "restat", depth, errno);
            return SameVersion(before, after) ||
                   TreeFailure(tree, S_ISDIR(before.st_mode) ? "dir-changed" : "file-changed", depth);
        };
        if (ok && S_ISDIR(before.st_mode)) {
            if (!save_parent) Byte('D');
            DIR* dir = ::fdopendir(fd);
            if (dir) {
                ok = depth <= 24 ? Children(dir, fd, save_parent, depth, length) && stable()
                                 : TreeFailure(tree, "depth", depth);
                if (::closedir(dir)) return TreeFailure(tree, "closedir", depth, errno);
                return ok;
            }
            ok = TreeFailure(tree, "fdopendir", depth, errno);
        } else if (ok) {
            uint64_t content = 0, bytes = 0;
            if (!depth || !platform::SingleRegularFile(before) || before.st_size < 0)
                ok = TreeFailure(tree, "file-type", depth);
            else if (uint64_t(before.st_size) > remaining_bytes)
                ok = TreeFailure(tree, "byte-limit", depth);
            else {
                errno = 0;
                ok = ComputeFdContentDigest(fd, uint64_t(before.st_size), &content, &bytes, canceled, context);
                if (!ok) TreeFailure(tree, "read", depth, errno);
                else ok = stable();
            }
            if (ok) {
                remaining_bytes -= bytes;
                Byte('F');
                Number(bytes);
                Number(content);
            }
        }
        if (::close(fd)) return TreeFailure(tree, "close", depth, errno);
        return ok;
    }

    bool Children(DIR* dir, int fd, bool save_parent, unsigned depth, size_t length) {
        std::vector<std::string> names;
        for (;;) {
            if (!Running()) return false;
            errno = 0;
            const auto* entry = ::readdir(dir);
            if (!entry) {
                if (errno) return TreeFailure(tree, "readdir", depth, errno);
                break;
            }
            const std::string_view name(entry->d_name);
            if (name == "." || name == "..") continue;
            if (!remaining_entries) return TreeFailure(tree, "entry-limit", depth);
            --remaining_entries;
            if (save_parent && !ExternalSaveRoot(name, program)) continue;
            if (!SafeName(name) || length + 1 + name.size() > kMaxFsRelPath)
                return TreeFailure(tree, "entry-name", depth);
            if (entry->d_type != DT_UNKNOWN && entry->d_type != DT_DIR && entry->d_type != DT_REG)
                return TreeFailure(tree, "entry-type", depth);
            names.emplace_back(name);
        }
        std::sort(names.begin(), names.end());
        if (std::adjacent_find(names.begin(), names.end()) != names.end())
            return TreeFailure(tree, "duplicate", depth);
        Number(names.size());
        for (const auto& name : names) {
            if (!Running()) return false;
            Number(name.size());
            for (unsigned char c : name) Byte(c);
            const int child = ::openat(fd, name.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK |
                                                         (save_parent ? O_DIRECTORY : 0));
            if (child < 0) return TreeFailure(tree, "child-open", depth, errno);
            if (!Visit(child, false, save_parent ? 0 : depth + 1,
                       save_parent ? 0 : length + 1 + name.size())) return false;
        }
        return true;
    }
};

} // namespace

bool ExternalTreeDigest(const std::string& profile_root, uint64_t program_id, const std::string& sdmc_dir,
                        uint64_t& digest, FsCanceled canceled, const void* context) {
    ExternalTrees trees{program_id, canceled, context};
    int profile = -1;
    if (!trees.Running() || !OpenTreeRoot(profile_root, false, profile)) return false;
    const int save = ::openat(profile, "save", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK);
    const int error = errno;
    if (::close(profile)) {
        const int close_error = errno;
        if (save >= 0) ::close(save);
        return TreeFailure('S', "profile-close", 0, close_error);
    }
    trees.Byte('S');
    if (save >= 0) {
        if (!trees.Visit(save, true, 0, 0)) return false;
    } else if (error == ENOENT) {
        // Creating only the active save must not change the external set.
        trees.Number(0);
    } else {
        return TreeFailure('S', "save-open", 0, error);
    }
    int sd = -1;
    trees.tree = 'M';
    if (!trees.Running() || !OpenTreeRoot(sdmc_dir, true, sd)) return false;
    trees.Byte('M');
    if (sd < 0) trees.Byte('A');
    else if (!trees.Visit(sd, false, 0, 0)) return false;
    if (!trees.Running()) return false;
    digest = trees.hash;
    return true;
}

bool FsDigestBatch::Compute(const std::string& root, std::string_view rel_path, int guest_fd,
                            uint64_t file_size, uint64_t& digest) {
    // A guest writer may have no read permission on its descriptor. Resolve a
    // separate host reader under the same root and reject replaced paths even
    // when both files have identical contents. Neither descriptor is sought.
    struct stat guest{}, reader{};
    if (::fstat(guest_fd, &guest) != 0 || !S_ISREG(guest.st_mode) || guest.st_size < 0 ||
        static_cast<uint64_t>(guest.st_size) != file_size) return false;
    const auto key = root + std::string(rel_path);
    const auto found = checked_.find(key);
    if (found == checked_.end() && file_size > remaining_) return false;
    const int fd = OpenRelativeFileAt(root, rel_path, O_RDONLY | O_NONBLOCK, 0);
    if (fd < 0) return false;
    bool ok = ::fstat(fd, &reader) == 0 && S_ISREG(reader.st_mode) && SameVersion(reader, guest);
    uint64_t bytes = 0, value = 0;
    if (ok && found != checked_.end()) {
        ok = SameVersion(reader, found->second.version);
        value = found->second.digest;
    } else if (ok) {
        ok = ComputeFdContentDigest(fd, file_size, &value, &bytes, canceled_, context_) &&
             ::fstat(fd, &reader) == 0 && SameVersion(reader, guest);
    }
    if (::close(fd) || !ok) return false;
    if (found == checked_.end()) {
        remaining_ -= bytes;
        checked_.emplace(key, CheckedFile{reader, value});
    }
    digest = value;
    return true;
}

bool FsState::Transfer(Archive& ar, FsSnapshot& snap, std::string* err) {
    if (!ar.BeginSection(kTagFs, kFsSectionVersion)) return SetErr(err, ar.Error());
    if (!ar.Reading()) {
        std::string v_err;
        if (!ValidateFsSnapshot(snap, &v_err)) {
            ar.Require(false, v_err.c_str());
            return SetErr(err, v_err.c_str());
        }
        ar.SetFlags(ar.Flags() | kSecFs);
    } else {
        snap = {};
    }

    if (!ar(snap.root.program_id, snap.root.romfs_mode, snap.root.romfs_total_size,
            snap.root.romfs_header_digest) ||
        !ar.Text(snap.root.save_key_hex, 64)) {
        return SetErr(err, ar.Error());
    }

    uint32_t rom_cnt = 0;
    if (!ar.Count(snap.rom_storages, kMaxFsRomStorages, rom_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.rom_storages.resize(rom_cnt);
    for (auto& r : snap.rom_storages) {
        if (!ar(r.dom_obj_id, r.storage_kind, r.program_index, r.data_id, r.total_size))
            return SetErr(err, ar.Error());
    }

    uint32_t file_cnt = 0;
    if (!ar.Count(snap.files, kMaxFsFiles, file_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.files.resize(file_cnt);
    for (auto& f : snap.files) {
        if (!ar(f.dom_obj_id, f.fs_kind, f.open_flags, f.foreign_program_id) ||
            !ar.Text(f.rel_path, kMaxFsRelPath) ||
            !ar(f.cursor_offset, f.file_size, f.content_digest, f.digest_bytes))
            return SetErr(err, ar.Error());
    }

    uint32_t dir_cnt = 0;
    if (!ar.Count(snap.dirs, kMaxFsDirs, dir_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.dirs.resize(dir_cnt);
    size_t total_entries = 0;
    for (auto& d : snap.dirs) {
        if (!ar(d.dom_obj_id, d.fs_kind, d.open_mode, d.foreign_program_id) ||
            !ar.Text(d.rel_path, kMaxFsRelPath) || !ar(d.cursor))
            return SetErr(err, ar.Error());
        uint32_t entry_cnt = 0;
        const size_t rem_cap = kMaxFsTotalDirEntries - total_entries;
        if (!ar.Count(d.entries, rem_cap, entry_cnt)) return SetErr(err, ar.Error());
        if (ar.Reading()) d.entries.resize(entry_cnt);
        total_entries += entry_cnt;
        for (auto& e : d.entries) {
            if (!ar(e.name, e.type, e.size)) return SetErr(err, ar.Error());
        }
    }

    if (!ar.EndSection(kTagFs)) return SetErr(err, ar.Error());
    std::string v_err;
    if (!ValidateFsSnapshot(snap, &v_err)) {
        ar.Require(false, v_err.c_str());
        return SetErr(err, v_err.c_str());
    }
    return true;
}

PosixFsBackend::PosixFsBackend(std::string save_dir, std::string sdmc_dir, FsRootMeta root_meta)
    : save_dir_(std::move(save_dir)), sdmc_dir_(std::move(sdmc_dir)), root_meta_(std::move(root_meta)) {}

PosixFsBackend::~PosixFsBackend() { CloseAll(); }

void PosixFsBackend::SetForeignSaveDir(uint64_t program_id, std::string dir) {
    if (program_id != 0) foreign_save_dirs_[program_id] = std::move(dir);
}

void PosixFsBackend::SetExpectedRomFs(bool enabled, uint64_t total_size, uint64_t header_digest) {
    check_romfs_ = enabled;
    expected_romfs_size_ = total_size;
    expected_romfs_digest_ = header_digest;
}

const std::string* PosixFsBackend::RootDirFor(FsKind kind, uint64_t foreign_program_id) const {
    if (kind == FsKind::Save) return save_dir_.empty() ? nullptr : &save_dir_;
    if (kind == FsKind::Sdmc) return sdmc_dir_.empty() ? nullptr : &sdmc_dir_;
    if (kind == FsKind::ForeignSave) {
        auto it = foreign_save_dirs_.find(foreign_program_id);
        return (it != foreign_save_dirs_.end() && !it->second.empty()) ? &it->second : nullptr;
    }
    return nullptr;
}

bool PosixFsBackend::HasDomObjLocked(uint32_t dom_obj_id) const {
    for (const auto& r : rom_storages_)
        if (r.dom_obj_id == dom_obj_id) return true;
    for (const auto& f : files_)
        if (f.meta.dom_obj_id == dom_obj_id) return true;
    for (const auto& d : dirs_)
        if (d.meta.dom_obj_id == dom_obj_id) return true;
    return false;
}

bool PosixFsBackend::HasWriteLockConflict(FsKind kind, uint64_t foreign_program_id,
                                          const std::string& rel_path, uint32_t open_flags) const {
    const bool want_write = (open_flags & kFsOpenWrite) != 0u;
    for (const auto& f : files_) {
        if (f.meta.fs_kind == kind && f.meta.foreign_program_id == foreign_program_id &&
            f.meta.rel_path == rel_path) {
            if (want_write || (f.meta.open_flags & kFsOpenWrite) != 0u) return true;
        }
    }
    return false;
}

bool PosixFsBackend::OpenFileHandle(uint32_t dom_obj_id, FsKind kind, uint32_t open_flags,
                                    const std::string& rel_path, uint64_t foreign_program_id,
                                    bool create_if_missing, int* out_fd, std::string* err) {
    if (!ValidDomId(dom_obj_id)) return SetErr(err, "Invalid FS domain ID");
    if (open_flags == 0u || (open_flags & ~(kFsOpenRead | kFsOpenWrite)) != 0u)
        return SetErr(err, "Invalid FS open flags");
    if (kind != FsKind::ForeignSave && foreign_program_id != 0ull)
        return SetErr(err, "Unexpected foreign program ID");
    if (!ValidateFsRelPath(rel_path, false)) return SetErr(err, "Invalid FS relative path");
    if (files_.size() >= kMaxFsFiles) return SetErr(err, "Open FS file limit reached");
    if (HasDomObjLocked(dom_obj_id)) return SetErr(err, "Duplicate FS domain ID");
    if (HasWriteLockConflict(kind, foreign_program_id, rel_path, open_flags))
        return SetErr(err, "File is already locked by an exclusive writer");

    const std::string* root = RootDirFor(kind, foreign_program_id);
    if (!root) return SetErr(err, "FS root directory is not configured");

    int posix_flags = (open_flags & kFsOpenWrite) ? ((open_flags & kFsOpenRead) ? O_RDWR : O_WRONLY) : O_RDONLY;
    if (create_if_missing && (open_flags & kFsOpenWrite) != 0u) posix_flags |= O_CREAT;

    const int fd = OpenRelativeFileAt(*root, rel_path, posix_flags, 0644);
    if (fd < 0) return SetErr(err, "Failed to open FS file");

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        ::close(fd);
        return SetErr(err, "Target FS entry is not a regular file");
    }

    OpenFile entry{};
    entry.meta.dom_obj_id = dom_obj_id;
    entry.meta.fs_kind = kind;
    entry.meta.open_flags = open_flags;
    entry.meta.foreign_program_id = foreign_program_id;
    entry.meta.rel_path = rel_path;
    entry.meta.file_size = uint64_t(st.st_size);
    entry.fd = fd;
    entry.owned = true;
    files_.push_back(std::move(entry));
    if (out_fd) *out_fd = fd;
    return true;
}

bool PosixFsBackend::RegisterFileFd(uint32_t dom_obj_id, FsKind kind, uint32_t open_flags,
                                    const std::string& rel_path, int fd, bool take_ownership,
                                    uint64_t foreign_program_id, std::string* err) {
    if (fd < 0) return SetErr(err, "Invalid file descriptor");
    if (!ValidDomId(dom_obj_id)) return SetErr(err, "Invalid FS domain ID");
    if (open_flags == 0u || (open_flags & ~(kFsOpenRead | kFsOpenWrite)) != 0u)
        return SetErr(err, "Invalid FS open flags");
    if (kind != FsKind::ForeignSave && foreign_program_id != 0ull)
        return SetErr(err, "Unexpected foreign program ID");
    if (!ValidateFsRelPath(rel_path, false)) return SetErr(err, "Invalid FS relative path");
    if (files_.size() >= kMaxFsFiles) return SetErr(err, "Open FS file limit reached");
    if (HasDomObjLocked(dom_obj_id)) return SetErr(err, "Duplicate FS domain ID");
    if (HasWriteLockConflict(kind, foreign_program_id, rel_path, open_flags))
        return SetErr(err, "File is already locked by an exclusive writer");

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0)
        return SetErr(err, "Descriptor is not a regular file");

    OpenFile entry{};
    entry.meta.dom_obj_id = dom_obj_id;
    entry.meta.fs_kind = kind;
    entry.meta.open_flags = open_flags;
    entry.meta.foreign_program_id = foreign_program_id;
    entry.meta.rel_path = rel_path;
    entry.meta.file_size = uint64_t(st.st_size);
    entry.fd = fd;
    entry.owned = take_ownership;
    files_.push_back(std::move(entry));
    return true;
}

bool PosixFsBackend::OpenDirHandle(uint32_t dom_obj_id, FsKind kind, uint32_t open_mode,
                                   const std::string& rel_path, uint64_t foreign_program_id,
                                   std::string* err) {
    if (!ValidDomId(dom_obj_id)) return SetErr(err, "Invalid FS domain ID");
    if (open_mode == 0u || (open_mode & ~(kFsOpenDirs | kFsOpenFiles)) != 0u)
        return SetErr(err, "Invalid FS directory open mode");
    if (kind != FsKind::ForeignSave && foreign_program_id != 0ull)
        return SetErr(err, "Unexpected foreign program ID");
    if (!ValidateFsRelPath(rel_path, true)) return SetErr(err, "Invalid FS directory path");
    if (dirs_.size() >= kMaxFsDirs) return SetErr(err, "Open FS directory limit reached");
    if (HasDomObjLocked(dom_obj_id)) return SetErr(err, "Duplicate FS domain ID");

    const std::string* root = RootDirFor(kind, foreign_program_id);
    if (!root) return SetErr(err, "FS root directory is not configured");

    const int dir_fd = OpenRelativeDirAt(*root, rel_path);
    if (dir_fd < 0) return SetErr(err, "Failed to open FS directory");

    DIR* dp = ::fdopendir(dir_fd);
    if (!dp) {
        ::close(dir_fd);
        return SetErr(err, "Failed to enumerate FS directory");
    }

    std::vector<FsDirEntry> entries;
    while (struct dirent* de = ::readdir(dp)) {
        const std::string_view name(de->d_name);
        if (name == "." || name == "..") continue;
        if (!SafeName(name)) continue;
        struct stat st{};
        if (::fstatat(dir_fd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) continue;
        if (S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            if ((open_mode & kFsOpenDirs) == 0u) continue;
            FsDirEntry rec{};
            std::memcpy(rec.name, name.data(), name.size());
            rec.type = 0;
            rec.size = 0;
            entries.push_back(rec);
        } else if (S_ISREG(st.st_mode) && st.st_size >= 0) {
            if ((open_mode & kFsOpenFiles) == 0u) continue;
            FsDirEntry rec{};
            std::memcpy(rec.name, name.data(), name.size());
            rec.type = 1;
            rec.size = int64_t(st.st_size);
            entries.push_back(rec);
        }
    }
    ::closedir(dp);

    std::sort(entries.begin(), entries.end(), [](const FsDirEntry& a, const FsDirEntry& b) {
        return std::string_view(a.name) < std::string_view(b.name);
    });

    return RegisterDir(dom_obj_id, kind, open_mode, rel_path, std::move(entries), 0,
                       foreign_program_id, err);
}

bool PosixFsBackend::RegisterDir(uint32_t dom_obj_id, FsKind kind, uint32_t open_mode,
                                 const std::string& rel_path, std::vector<FsDirEntry> entries,
                                 uint64_t cursor, uint64_t foreign_program_id, std::string* err) {
    if (!ValidDomId(dom_obj_id)) return SetErr(err, "Invalid FS domain ID");
    if (open_mode == 0u || (open_mode & ~(kFsOpenDirs | kFsOpenFiles)) != 0u)
        return SetErr(err, "Invalid FS directory open mode");
    if (kind != FsKind::ForeignSave && foreign_program_id != 0ull)
        return SetErr(err, "Unexpected foreign program ID");
    if (!ValidateFsRelPath(rel_path, true)) return SetErr(err, "Invalid FS directory path");
    if (dirs_.size() >= kMaxFsDirs) return SetErr(err, "Open FS directory limit reached");
    if (HasDomObjLocked(dom_obj_id)) return SetErr(err, "Duplicate FS domain ID");
    if (cursor > entries.size()) return SetErr(err, "Directory cursor out of range");

    size_t existing_total = 0;
    for (const auto& d : dirs_) existing_total += d.meta.entries.size();
    if (entries.size() > kMaxFsTotalDirEntries - existing_total)
        return SetErr(err, "Global FS directory entry cap exceeded");

    OpenDirState state{};
    state.meta.dom_obj_id = dom_obj_id;
    state.meta.fs_kind = kind;
    state.meta.open_mode = open_mode;
    state.meta.foreign_program_id = foreign_program_id;
    state.meta.rel_path = rel_path;
    state.meta.cursor = cursor;
    state.meta.entries = std::move(entries);
    dirs_.push_back(std::move(state));
    return true;
}

bool PosixFsBackend::RegisterRomStorage(const FsRomStorageRecord& rec, std::string* err) {
    if (!ValidDomId(rec.dom_obj_id)) return SetErr(err, "Invalid RomFS domain ID");
    if (uint8_t(rec.storage_kind) > uint8_t(FsStorageKind::ProgramIndex))
        return SetErr(err, "Invalid RomFS storage kind");
    if (rom_storages_.size() >= kMaxFsRomStorages) return SetErr(err, "RomFS storage limit reached");
    if (HasDomObjLocked(rec.dom_obj_id)) return SetErr(err, "Duplicate FS domain ID");
    rom_storages_.push_back(rec);
    return true;
}

bool PosixFsBackend::SetDirCursor(uint32_t dom_obj_id, uint64_t cursor) {
    for (auto& d : dirs_) {
        if (d.meta.dom_obj_id == dom_obj_id) {
            if (cursor > d.meta.entries.size()) return false;
            d.meta.cursor = cursor;
            return true;
        }
    }
    return false;
}

int PosixFsBackend::GetFileFd(uint32_t dom_obj_id) const {
    for (const auto& f : files_) {
        if (f.meta.dom_obj_id == dom_obj_id) return f.fd;
    }
    return -1;
}

const PosixFsBackend::OpenDirState* PosixFsBackend::GetDir(uint32_t dom_obj_id) const {
    for (const auto& d : dirs_) {
        if (d.meta.dom_obj_id == dom_obj_id) return &d;
    }
    return nullptr;
}

void PosixFsBackend::CloseAll() {
    for (auto& f : files_) {
        if (f.owned && f.fd >= 0) ::close(f.fd);
        f.fd = -1;
    }
    files_.clear();
    dirs_.clear();
    rom_storages_.clear();
}

bool PosixFsBackend::Capture(FsSnapshot& out, std::string* err) {
    FsSnapshot snap{};
    snap.root = root_meta_;
    if (check_romfs_) {
        snap.root.romfs_total_size = expected_romfs_size_;
        snap.root.romfs_header_digest = expected_romfs_digest_;
    }
    snap.rom_storages = rom_storages_;
    FsDigestBatch digests;
    snap.files.reserve(files_.size());
    for (const auto& f : files_) {
        struct stat st{};
        if (f.fd < 0 || ::fstat(f.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0)
            return SetErr(err, "Cannot stat open FS file during capture");
        const off_t cur = ::lseek(f.fd, 0, SEEK_CUR);
        if (cur < 0) return SetErr(err, "Cannot read FS file seek offset");
        FsFileRecord rec = f.meta;
        rec.file_size = uint64_t(st.st_size);
        rec.cursor_offset = uint64_t(cur);
        const auto* root = RootDirFor(rec.fs_kind, rec.foreign_program_id);
        if (!root || !digests.Compute(*root, rec.rel_path, f.fd, rec.file_size, rec.content_digest))
            return SetErr(err, "Cannot compute FS file content digest");
        rec.digest_bytes = rec.file_size;
        snap.files.push_back(std::move(rec));
    }
    snap.dirs.reserve(dirs_.size());
    for (const auto& d : dirs_) {
        const auto* root = RootDirFor(d.meta.fs_kind, d.meta.foreign_program_id);
        if (!root || !CheckFsDirectory(*root, d.meta.rel_path))
            return SetErr(err, "Open FS directory is missing or invalid");
        snap.dirs.push_back(d.meta);
    }
    if (!ValidateFsSnapshot(snap, err)) return false;
    out = std::move(snap);
    return true;
}

bool PosixFsBackend::Restore(const FsSnapshot& snap, std::string* err) {
    if (!ValidateFsSnapshot(snap, err)) return false;
    if (root_meta_.program_id != 0 && snap.root.program_id != 0 &&
        snap.root.program_id != root_meta_.program_id)
        return SetErr(err, "FS checkpoint belongs to a different program ID");
    if (check_romfs_ &&
        (snap.root.romfs_total_size != expected_romfs_size_ ||
         snap.root.romfs_header_digest != expected_romfs_digest_))
        return SetErr(err, "Mounted RomFS size or digest does not match checkpoint");

    StagedFdGuard staged;
    staged.files.reserve(snap.files.size());
    std::vector<OpenDirState> staged_dirs;
    staged_dirs.reserve(snap.dirs.size());
    FsDigestBatch digests;

    for (const auto& rec : snap.files) {
        const std::string* root = RootDirFor(rec.fs_kind, rec.foreign_program_id);
        if (!root) return SetErr(err, "FS root directory is not configured for restore");

        const int posix_flags = (rec.open_flags & kFsOpenWrite)
            ? ((rec.open_flags & kFsOpenRead) ? O_RDWR : O_WRONLY) : O_RDONLY;
        const int fd = OpenRelativeFileAt(*root, rec.rel_path, posix_flags | O_NONBLOCK, 0);
        if (fd < 0) return SetErr(err, "Checkpointed FS file is missing or cannot be opened");

        OpenFile staged_file{rec, fd, true};
        staged.files.push_back(std::move(staged_file));

        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0)
            return SetErr(err, "Checkpointed FS path is not a regular file");
        if (uint64_t(st.st_size) != rec.file_size)
            return SetErr(err, "Checkpointed FS file size mismatch");

        uint64_t digest = 0;
        if (!digests.Compute(*root, rec.rel_path, fd, rec.file_size, digest) || digest != rec.content_digest)
            return SetErr(err, "Checkpointed FS file content digest mismatch");

        if (::lseek(fd, static_cast<off_t>(rec.cursor_offset), SEEK_SET) !=
            static_cast<off_t>(rec.cursor_offset))
            return SetErr(err, "Failed to restore FS file seek offset");
    }

    for (const auto& d : snap.dirs) {
        const std::string* root = RootDirFor(d.fs_kind, d.foreign_program_id);
        if (!root) return SetErr(err, "FS root directory is not configured for directory restore");
        if (!CheckFsDirectory(*root, d.rel_path))
            return SetErr(err, "Checkpointed FS directory is missing or invalid");
        staged_dirs.push_back({d});
    }

    // Commit atomically only after every file and directory iterator validated cleanly.
    for (auto& old_f : files_) {
        if (old_f.owned && old_f.fd >= 0) ::close(old_f.fd);
        old_f.fd = -1;
    }
    files_ = std::move(staged.files);
    staged.files.clear();
    dirs_ = std::move(staged_dirs);
    rom_storages_ = snap.rom_storages;
    return true;
}

} // namespace mariachii::state
