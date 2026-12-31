// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_save_fs.h"

#include "cpu/a64_jit.h"
#include "kernel/ipc_hle.h"
#include "memory/guest_memory.h"
#include "kernel/ipc_hle_internal.h"
#include "kernel/microkernel.h"
#include "memory/guest_memory.h"
#include "platform/file_status.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::kernel {

namespace ipc_internal {

bool JoinSavePath(const char* root, const char* guest, char* out, size_t out_cap) {
    if (!root || !guest || !out || out_cap == 0) return false;
    std::string rel;
    const char* p = guest;
    while (*p) {
        while (*p == '/') ++p;
        const char* start = p;
        while (*p && *p != '/') {
            if (*p == '\\') return false;
            ++p;
        }
        const size_t len = static_cast<size_t>(p - start);
        if (len == 0 || (len == 1 && start[0] == '.')) continue;
        if (len == 2 && start[0] == '.' && start[1] == '.') return false;
        rel.push_back('/');
        rel.append(start, len);
    }
    const int n = std::snprintf(out, out_cap, "%s%s", root, rel.c_str());
    return n > 0 && static_cast<size_t>(n) < out_cap;
}

bool RemoveSaveTree(const char* dir, bool keep_self, int depth) {
    if (depth > 64) return false;
    DIR* d = opendir(dir);
    if (!d) return false;
    bool ok = true;
    while (struct dirent* ent = readdir(d)) {
        if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) continue;
        std::string child = std::string(dir) + "/" + ent->d_name;
        struct stat st {};
        if (platform::StatNoFollow(child.c_str(), &st) != 0) { ok = false; continue; }
        if (S_ISDIR(st.st_mode)) ok = RemoveSaveTree(child.c_str(), false, depth + 1) && ok;
        else if (unlink(child.c_str()) != 0) ok = false;
    }
    closedir(d);
    if (!keep_self && rmdir(dir) != 0) ok = false;
    return ok;
}

} // namespace ipc_internal

using namespace ipc_internal;

bool ValidateAndJoinSavePath(const char* root, const char* guest, char* out, size_t out_cap) {
    return JoinSavePath(root, guest, out, out_cap);
}

bool IpcHle::SetSaveDirectory(const char* directory) {
    if (!directory || !*directory || std::strlen(directory) >= sizeof(save_dir_)) return false;
    std::snprintf(save_dir_, sizeof(save_dir_), "%s", directory);
    return true;
}


bool IpcHle::HandleFspSaveRequest(uint32_t in_dom_obj_id, uint32_t* tls, uint32_t cmd_id,
                                  const uint32_t* args, bool is_domain, DomainObjKind dom_kind,
                                  uint64_t* out_result) {
        if (is_domain && (dom_kind == DomainObjKind::FspSaveFs || dom_kind == DomainObjKind::FspSdmcFs)) {
            const char* fs_root_dir = (dom_kind == DomainObjKind::FspSdmcFs) ? sdmc_dir_ : save_dir_;
            if (dom_kind == DomainObjKind::FspSaveFs) {
                auto rit = domain_save_roots_.find(in_dom_obj_id);
                if (rit != domain_save_roots_.end() && !rit->second.empty()) {
                    fs_root_dir = rit->second.c_str();
                }
            }
            constexpr uint64_t kFsPathNotFound = 0x202ull;       // mod=2, desc=1
            constexpr uint64_t kFsPathAlreadyExists = 0x402ull;  // mod=2, desc=2
            constexpr uint64_t kFsTargetLocked = 0xE02ull;       // mod=2, desc=7
            constexpr uint64_t kFsDirectoryNotEmpty = 0x1002ull; // mod=2, desc=8
            constexpr uint64_t kFsInvalidPathFormat = 0x2EEA02ull; // mod=2, desc=6005
            bool last_path_invalid_format = false;
            auto read_save_path_idx = [&](uint32_t idx, char* out_path, size_t out_cap) -> bool {
                last_path_invalid_format = false;
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                uint64_t p_addr = 0, p_sz = 0;
                if (idx < num_x) {
                    const uint32_t w0 = tls[dw + idx * 2u], w1 = tls[dw + idx * 2u + 1u];
                    p_sz = (w0 >> 16) & 0xFFFFu;
                    p_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                } else if (idx - num_x < num_a) {
                    const uint32_t a_dw = dw + num_x * 2u + (idx - num_x) * 3u;
                    const uint32_t w0 = tls[a_dw], w1 = tls[a_dw + 1u], w2 = tls[a_dw + 2u];
                    p_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    p_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if (p_addr == 0 || p_sz == 0) return false;
                char rel[1024]{};
                const size_t n = p_sz < sizeof(rel) - 1 ? static_cast<size_t>(p_sz) : (sizeof(rel) - 1);
                std::memcpy(rel, fastmem_base_ + p_addr, n);
                // Refuse silently truncated paths so Delete/Rename can never act on a shorter prefix.
                if (p_sz >= sizeof(rel) && std::memchr(rel, '\0', n) == nullptr) return false;
                rel[n] = '\0';
                if (rel[0] != '/') {
                    last_path_invalid_format = true;
                    return false;
                }
                return JoinSavePath(fs_root_dir, rel, out_path, out_cap);
            };
            auto read_save_path = [&](char* out_path, size_t out_cap) -> bool {
                return read_save_path_idx(0u, out_path, out_cap);
            };
            char full[1536]{};
            if (cmd_id == 0) { // CreateFile(mode, size: u64, path)
                if (!read_save_path(full, sizeof(full))) {
                    WriteCmifResponse(tls, last_path_invalid_format ? kFsInvalidPathFormat : kFsPathNotFound,
                                      0, nullptr, 0, true);
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                const uint64_t sz = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                if (static_cast<int64_t>(sz) < 0) {
                    WriteCmifResponse(tls, 0x2F5C02ull, 0, nullptr, 0, true); // FileSys::ResultInvalidSize
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                int fd = open(full, O_CREAT | O_EXCL | O_RDWR, 0666);
                const int open_err = (fd < 0) ? errno : 0;
                if (fd >= 0) {
                    (void)chmod(full, 0666);
                    if (sz > 0) (void)ftruncate(fd, static_cast<off_t>(sz));
                    close(fd);
                    platform::Log("savefs: CreateFile(\"%s\", size=%llu)", full, static_cast<unsigned long long>(sz));
                }
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                uint64_t cf_rc = kResultSuccess;
                if (fd < 0) {
                    cf_rc = (open_err == ENOENT || open_err == ENOTDIR) ? kFsPathNotFound : kFsPathAlreadyExists;
                }
                WriteCmifResponse(tls, cf_rc, 0, nullptr, 0, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 1) { // DeleteFile
                bool ok = false;
                if (read_save_path(full, sizeof(full))) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    ok = (unlink(full) == 0);
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                WriteCmifResponse(tls, ok ? kResultSuccess : kFsPathNotFound, 0, nullptr, 0, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 2) { // CreateDirectory
                uint64_t rc = kFsPathNotFound;
                if (read_save_path(full, sizeof(full))) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    if (mkdir(full, 0777) == 0) {
                        (void)chmod(full, 0777);
                        rc = kResultSuccess;
                    } else {
                        rc = (errno == EEXIST) ? kFsPathAlreadyExists : kFsPathNotFound;
                    }
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                WriteCmifResponse(tls, rc, 0, nullptr, 0, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 3 || cmd_id == 4) { // DeleteDirectory / DeleteDirectoryRecursively
                uint64_t rc = kFsPathNotFound;
                if (read_save_path(full, sizeof(full))) {
                    const bool is_root = std::strcmp(full, fs_root_dir) == 0;
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    struct stat st {};
                    if (stat(full, &st) == 0 && S_ISDIR(st.st_mode)) {
                        if (cmd_id == 4) {
                            rc = RemoveSaveTree(full, is_root) ? kResultSuccess : kFsDirectoryNotEmpty;
                        } else if (is_root) {
                            rc = kFsDirectoryNotEmpty;
                        } else if (rmdir(full) == 0) {
                            rc = kResultSuccess;
                        } else {
                            rc = (errno == ENOTEMPTY || errno == EEXIST) ? kFsDirectoryNotEmpty : kFsPathNotFound;
                        }
                    }
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                WriteCmifResponse(tls, rc, 0, nullptr, 0, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 5 || cmd_id == 6) { // RenameFile / RenameDirectory
                char dst_full[1536]{};
                bool ok = false;
                if (read_save_path_idx(0u, full, sizeof(full)) && read_save_path_idx(1u, dst_full, sizeof(dst_full))) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    ok = (rename(full, dst_full) == 0);
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                WriteCmifResponse(tls, ok ? kResultSuccess : kFsPathNotFound, 0, nullptr, 0, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 7) { // GetEntryType -> 0=Dir, 1=File, else PathNotFound
                bool found = false;
                bool is_dir = false;
                if (read_save_path(full, sizeof(full))) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    struct stat st {};
                    if (stat(full, &st) == 0) {
                        found = true;
                        is_dir = S_ISDIR(st.st_mode);
                    }
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                if (found) {
                    const uint32_t et[2] = {is_dir ? 0u : 1u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, et, 2, true);
                } else {
                    WriteCmifResponse(tls, kFsPathNotFound, 0, nullptr, 0, true);
                }
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 8) { // OpenFile(mode, path) -> IFile or PathNotFound/TargetLocked/InvalidPathFormat
                const uint32_t open_mode = args[0];
                if ((open_mode & 3u) == 0u || (open_mode & ~7u) != 0u) {
                    constexpr uint64_t kFsInvalidOpenMode = (6072ull << 9) | 2ull;
                    WriteCmifResponse(tls, kFsInvalidOpenMode, 0, nullptr, 0, true);
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                if (!read_save_path(full, sizeof(full))) {
                    WriteCmifResponse(tls, last_path_invalid_format ? kFsInvalidPathFormat : kFsPathNotFound,
                                      0, nullptr, 0, true);
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                const bool want_read = (open_mode & 1u) != 0u;
                const bool want_write = (open_mode & 2u) != 0u;
                const uint32_t dom_id = AllocDomainObj(DomainObjKind::FspSaveFile);
                if (dom_id < 2u || dom_id >= kMaxDomainObjs) {
                    WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                bool target_locked = false;
                int open_err = 0;
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                for (uint32_t si : save_open_ids_) {
                    if (si < kMaxDomainObjs && save_fds_[si] >= 0 && save_open_paths_[si] == full &&
                        (want_write || save_open_write_[si])) {
                        target_locked = true;
                        break;
                    }
                }
                int fd = -1;
                uint64_t opened_size = 0ull;
                if (!target_locked) {
                    const int posix_flags = want_write ? (want_read ? O_RDWR : O_WRONLY) : O_RDONLY;
                    fd = open(full, posix_flags);
                    if (fd < 0) open_err = errno;
                    if (fd >= 0) {
                        struct stat st {};
                        if (fstat(fd, &st) != 0 || S_ISDIR(st.st_mode)) {
                            close(fd);
                            fd = -1;
                            open_err = ENOENT;
                        } else if (st.st_size > 0) {
                            opened_size = static_cast<uint64_t>(st.st_size);
                        }
                    }
                }
                if (fd >= 0) {
                    if (dom_id >= 2u && dom_id < kMaxDomainObjs) {
                        save_fds_[dom_id] = fd;
                        save_open_paths_[dom_id] = full;
                        save_open_write_[dom_id] = want_write;
                        save_open_mode_[dom_id] = open_mode;
                        save_file_sizes_[dom_id] = opened_size;
                        save_file_size_valid_[dom_id] = true;
                        TrackSaveOpenIdLocked(dom_id);
                    } else {
                        close(fd);
                    }
                }
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                if (fd < 0) {
                    if (!target_locked) {
                        static int s_open_miss_log = 0;
                        if (s_open_miss_log < 16) {
                            ++s_open_miss_log;
                            platform::Log("savefs: OpenFile miss \"%s\" (obj=%u mode=0x%x err=%d)",
                                          full, in_dom_obj_id, open_mode, open_err);
                        }
                    }
                    if (dom_id >= 2u && dom_id < kMaxDomainObjs) {
                        domain_objs_[dom_id] = DomainObjKind::Root;
                        domain_obj_used_[dom_id] = false;
                        save_open_mode_[dom_id] = 0u;
                    }
                    const uint64_t err_rc = target_locked
                                                ? kFsTargetLocked
                                                : ((open_err == EACCES || open_err == EPERM || open_err == EROFS)
                                                       ? 0x3E8002ull
                                                       : kFsPathNotFound);
                    WriteCmifResponse(tls, err_rc, 0, nullptr, 0, true);
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 9) { // OpenDirectory(mode, path) -> IDirectory
                if (!read_save_path(full, sizeof(full))) {
                    WriteCmifResponse(tls, kFsPathNotFound, 0, nullptr, 0, true);
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                const uint32_t mode = args[0] ? args[0] : 3u; // bit 0 = dirs, bit 1 = files
                const uint32_t dom_id = AllocDomainObj(DomainObjKind::FspSaveDir);
                if (dom_id < 2u || dom_id >= kMaxDomainObjs) {
                    WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                bool ok_dir = false;
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                struct stat st {};
                if (stat(full, &st) == 0 && S_ISDIR(st.st_mode)) {
                    ok_dir = true;
                    SaveDirState ds{};
                    ds.full_path = full;
                    ds.open_mode = mode;
                    if (DIR* d = opendir(full)) {
                        while (struct dirent* ent = readdir(d)) {
                            if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) continue;
                            char child[512]{};
                            std::snprintf(child, sizeof(child), "%s/%s", full, ent->d_name);
                            struct stat cst {};
                            if (stat(child, &cst) != 0) continue;
                            const bool is_dir = S_ISDIR(cst.st_mode);
                            if (is_dir && (mode & 1u) == 0u) continue;
                            if (!is_dir && (mode & 2u) == 0u) continue;
                            SaveDirEntry sde{};
                            std::snprintf(sde.name, sizeof(sde.name), "%s", ent->d_name);
                            sde.type = is_dir ? 0u : 1u;
                            sde.size = is_dir ? 0 : static_cast<int64_t>(cst.st_size);
                            ds.entries.push_back(sde);
                        }
                        closedir(d);
                    }
                    platform::Log("savefs: OpenDirectory(\"%s\", mode=%u) -> %zu entries (obj=%u)",
                                  full, mode, ds.entries.size(), dom_id);
                    save_dirs_[dom_id] = std::move(ds);
                }
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                if (ok_dir) {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, dom_id);
                } else {
                    if (dom_id >= 2u && dom_id < kMaxDomainObjs) {
                        domain_objs_[dom_id] = DomainObjKind::Root;
                        domain_obj_used_[dom_id] = false;
                    }
                    WriteCmifResponse(tls, kFsPathNotFound, 0, nullptr, 0, true);
                }
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 10) { // Commit
                const std::string root_prefix = fs_root_dir;
                bool commit_ok = true;
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                for (uint32_t si : save_open_ids_) {
                    if (si >= kMaxDomainObjs || save_fds_[si] < 0 || !save_open_write_[si]) continue;
                    const std::string& sp = save_open_paths_[si];
                    const bool in_root = !root_prefix.empty() &&
                                         (sp == root_prefix ||
                                          (sp.size() > root_prefix.size() && sp.rfind(root_prefix, 0) == 0 &&
                                           (root_prefix.back() == '/' || sp[root_prefix.size()] == '/')));
                    if (in_root && fsync(save_fds_[si]) != 0) {
                        commit_ok = false;
                    }
                }
                const int dfd = open(root_prefix.c_str(), O_RDONLY);
                if (dfd >= 0) {
                    if (fsync(dfd) != 0 && errno != EINVAL) {
                        commit_ok = false;
                    }
                    close(dfd);
                }
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                WriteCmifResponse(tls, commit_ok ? kResultSuccess : 0x3E8002ull, 0, nullptr, 0, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 11 || cmd_id == 12) { // GetFreeSpaceSize / GetTotalSpaceSize -> 64 MiB
                const uint32_t sz[2] = {0x4000000u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, sz, 2, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
            { if (out_result) *out_result = kResultSuccess; return true; }
        }
        if (is_domain && dom_kind == DomainObjKind::FspSaveFile) {
            // Caller holds save_fs_mtx_. A short write can extend the inode even
            // when the operation as a whole fails. Only cache confirmed sizes.
            const auto save_size = [&](uint64_t& size) {
                if (in_dom_obj_id >= kMaxDomainObjs) return false;
                const int fd = save_fds_[in_dom_obj_id];
                if (fd < 0) return false;
                if (!save_file_size_valid_[in_dom_obj_id]) {
                    struct stat st {};
                    if (fstat(fd, &st) != 0 || st.st_size < 0) return false;
                    save_file_sizes_[in_dom_obj_id] = static_cast<uint64_t>(st.st_size);
                    save_file_size_valid_[in_dom_obj_id] = true;
                }
                size = save_file_sizes_[in_dom_obj_id];
                return true;
            };
            if (cmd_id == 0) { // IFile::Read(option, offset: u64, size: u64, OutBuffer B) -> bytes_read: u64
                const uint64_t ofs = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                const uint64_t req = static_cast<uint64_t>(args[4]) | (static_cast<uint64_t>(args[5]) << 32);
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                uint64_t b_addr = 0;
                size_t n = 0;
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    const uint64_t b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    n = static_cast<size_t>(req < b_sz ? req : b_sz);
                }
                constexpr uint64_t kFsOutOfRange = 0x177A02ull; // mod=2, desc=3005
                const uint32_t open_mode = (in_dom_obj_id < kMaxDomainObjs) ? save_open_mode_[in_dom_obj_id] : 0u;
                if ((open_mode & 1u) == 0u) {
                    const uint32_t zero_rd[2] = {0u, 0u};
                    WriteCmifResponse(tls, 0x7D002ull, 0, zero_rd, 2, true);
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                uint64_t rd = 0;
                uint64_t read_rc = kResultSuccess;
                if (static_cast<int64_t>(ofs) < 0 || static_cast<int64_t>(req) < 0) {
                    read_rc = kFsOutOfRange;
                } else if (b_addr != 0 && n > 0) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    const int fd = (in_dom_obj_id < kMaxDomainObjs) ? save_fds_[in_dom_obj_id] : -1;
                    if (fd >= 0) {
                        uint64_t file_sz = 0ull;
                        memory::GuestMemory::HostIoPin io_pin{};
                        bool io_ok = save_size(file_sz);
                        if (io_ok && guest_mem_ != nullptr) {
                            io_ok = guest_mem_->BeginHostIoRange(b_addr, n, &io_pin);
                        }
                        if (!io_ok) {
                            read_rc = 0x3E8002ull;
                        } else if (ofs > file_sz) {
                            std::memset(fastmem_base_ + b_addr, 0, n);
                            cpu::MarkGuestDirtyPages(ActiveDirtyPages(), b_addr, static_cast<uint64_t>(n));
                            read_rc = kFsOutOfRange;
                        } else {
                            size_t got = 0;
                            while (got < n) {
                                const ssize_t r = pread(fd, fastmem_base_ + b_addr + got, n - got,
                                                        static_cast<off_t>(ofs + got));
                                if (r > 0) {
                                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), b_addr + got, static_cast<uint64_t>(r));
                                    got += static_cast<size_t>(r);
                                } else if (r == 0) {
                                    break;
                                } else if (errno == EINTR) {
                                    continue;
                                } else {
                                    read_rc = 0x3E8002ull;
                                    break;
                                }
                            }
                            rd = static_cast<uint64_t>(got);
                        }
                        if (guest_mem_ != nullptr) {
                            guest_mem_->EndHostIoRange(io_pin);
                        }
                    } else {
                        read_rc = 0x3E8002ull;
                    }
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                const uint32_t out[2] = {static_cast<uint32_t>(rd & 0xFFFFFFFFu), static_cast<uint32_t>(rd >> 32)};
                WriteCmifResponse(tls, read_rc, 0, out, 2, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 1) { // IFile::Write(option, offset: u64, size: u64, InBuffer A)
                const uint32_t open_mode = (in_dom_obj_id < kMaxDomainObjs) ? save_open_mode_[in_dom_obj_id] : 0u;
                if ((open_mode & 2u) == 0u) {
                    WriteCmifResponse(tls, 0x7D202ull, 0, nullptr, 0, true);
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                const bool opt_flush = (args[0] & 1u) != 0u;
                const uint64_t ofs = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                const uint64_t req = static_cast<uint64_t>(args[4]) | (static_cast<uint64_t>(args[5]) << 32);
                if (static_cast<int64_t>(ofs) < 0 || static_cast<int64_t>(req) < 0) {
                    WriteCmifResponse(tls, 0x177A02ull, 0, nullptr, 0, true); // FileSys::ResultOutOfRange
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t a_start = dw + num_x * 2u;
                uint64_t a_addr = 0;
                size_t n = 0;
                if (num_a > 0) {
                    const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                    const uint64_t a_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    n = static_cast<size_t>(req < a_sz ? req : a_sz);
                }
                bool io_ok = true;
                if ((a_addr != 0 && n > 0) || opt_flush) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    pthread_mutex_lock(&save_fs_mtx_);
                    const int fd = (in_dom_obj_id < kMaxDomainObjs) ? save_fds_[in_dom_obj_id] : -1;
                    if (fd >= 0) {
                        if (a_addr != 0 && n > 0) {
                            memory::GuestMemory::HostIoPin io_pin{};
                            if (guest_mem_ != nullptr) {
                                io_ok = guest_mem_->BeginHostIoRange(a_addr, n, &io_pin);
                            }
                            if (io_ok) {
                                size_t put = 0;
                                while (put < n) {
                                    const ssize_t r = pwrite(fd, fastmem_base_ + a_addr + put, n - put,
                                                             static_cast<off_t>(ofs + put));
                                    if (r > 0) {
                                        put += static_cast<size_t>(r);
                                    } else if (r < 0 && errno == EINTR) {
                                        continue;
                                    } else {
                                        io_ok = false;
                                        break;
                                    }
                                }
                            }
                            if (guest_mem_ != nullptr) {
                                guest_mem_->EndHostIoRange(io_pin);
                            }
                            if (io_ok && in_dom_obj_id < kMaxDomainObjs && save_file_size_valid_[in_dom_obj_id]) {
                                const uint64_t end_ofs = ofs + n;
                                if (end_ofs > save_file_sizes_[in_dom_obj_id]) {
                                    save_file_sizes_[in_dom_obj_id] = end_ofs;
                                }
                            }
                        }
                        if (io_ok && opt_flush && fsync(fd) != 0) {
                            io_ok = false;
                        }
                        if (!io_ok) save_file_size_valid_[in_dom_obj_id] = false;
                    } else {
                        io_ok = false;
                    }
                    pthread_mutex_unlock(&save_fs_mtx_);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                WriteCmifResponse(tls, io_ok ? kResultSuccess : 0x3E8002ull, 0, nullptr, 0, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 2) { // Flush
                bool flush_ok = true;
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                const int fd = (in_dom_obj_id < kMaxDomainObjs) ? save_fds_[in_dom_obj_id] : -1;
                if (fd >= 0 && fsync(fd) != 0) flush_ok = false;
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                WriteCmifResponse(tls, flush_ok ? kResultSuccess : 0x3E8002ull, 0, nullptr, 0, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 3) { // SetSize(size: u64)
                const uint32_t open_mode = (in_dom_obj_id < kMaxDomainObjs) ? save_open_mode_[in_dom_obj_id] : 0u;
                if ((open_mode & 2u) == 0u) {
                    WriteCmifResponse(tls, 0x7D202ull, 0, nullptr, 0, true);
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                const uint64_t sz = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                if (static_cast<int64_t>(sz) < 0) {
                    WriteCmifResponse(tls, 0x2F5C02ull, 0, nullptr, 0, true);
                    { if (out_result) *out_result = kResultSuccess; return true; }
                }
                bool trunc_ok = true;
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                const int fd = (in_dom_obj_id < kMaxDomainObjs) ? save_fds_[in_dom_obj_id] : -1;
                if (fd >= 0) {
                    if (ftruncate(fd, static_cast<off_t>(sz)) != 0) {
                        trunc_ok = false;
                    } else if (in_dom_obj_id < kMaxDomainObjs) {
                        save_file_sizes_[in_dom_obj_id] = sz;
                        save_file_size_valid_[in_dom_obj_id] = true;
                    }
                }
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                WriteCmifResponse(tls, trunc_ok ? kResultSuccess : 0x3E8002ull, 0, nullptr, 0, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 4) { // GetSize -> s64
                uint64_t sz = 0;
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                const bool ok = save_size(sz);
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                const uint32_t out[2] = {static_cast<uint32_t>(sz & 0xFFFFFFFFu), static_cast<uint32_t>(sz >> 32)};
                WriteCmifResponse(tls, ok ? kResultSuccess : 0x3E8002ull, 0, out, 2, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
            { if (out_result) *out_result = kResultSuccess; return true; }
        }
        if (is_domain && dom_kind == DomainObjKind::FspSaveDir) {
            if (cmd_id == 0) { // IDirectory::Read(OutBuffer B) -> s64 entries_read
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                uint64_t b_addr = 0, b_sz = 0;
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    b_addr = static_cast<uint64_t>(w1) |
                             (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                uint64_t written = 0;
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                auto it = save_dirs_.find(in_dom_obj_id);
                if (it != save_dirs_.end() && b_addr != 0) {
                    constexpr size_t kDirEntrySize = 0x310u;
                    const size_t max_ent = static_cast<size_t>(b_sz / kDirEntrySize);
                    auto& ds = it->second;
                    while (written < max_ent && ds.cursor < ds.entries.size()) {
                        uint8_t entry[kDirEntrySize]{};
                        const auto& sde = ds.entries[ds.cursor++];
                        std::memcpy(entry, sde.name, sizeof(sde.name));
                        entry[0x304] = sde.type;
                        std::memcpy(entry + 0x308, &sde.size, sizeof(sde.size));
                        std::memcpy(fastmem_base_ + b_addr + written * kDirEntrySize, entry, kDirEntrySize);
                        ++written;
                    }
                }
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                const uint32_t out[2] = {static_cast<uint32_t>(written & 0xFFFFFFFFu), static_cast<uint32_t>(written >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            if (cmd_id == 1) { // IDirectory::GetEntryCount() -> s64 count
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                auto it = save_dirs_.find(in_dom_obj_id);
                const uint64_t cnt = (it != save_dirs_.end()) ? static_cast<uint64_t>(it->second.entries.size()) : 0ull;
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
                const uint32_t out[2] = {static_cast<uint32_t>(cnt & 0xFFFFFFFFu), static_cast<uint32_t>(cnt >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
            { if (out_result) *out_result = kResultSuccess; return true; }
        }
        if (is_domain && dom_kind == DomainObjKind::FspSaveDataInfoReader) {
            if (cmd_id == 0) { // ReadSaveDataInfo -> s64 entry_count + OutBuffer<SaveDataInfo[]>
                uint64_t out_va = 0, out_sz = 0;
                uint64_t count = 0;
                auto& rst = save_info_readers_[in_dom_obj_id];
                if (!rst.done && GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && fastmem_base_ != nullptr &&
                    out_va >= 0x100000ull && out_va <= memory::kFastmemSize &&
                    out_sz <= memory::kFastmemSize - out_va && out_sz >= 0x60ull) {
                    bool emit = false;
                    uint8_t info[0x60]{};
                    uint8_t sp = 1u;
                    uint8_t stype = 1u;
                    if (rst.only_cache) {
                        emit = true;
                        sp = 1u;
                        stype = 5u;
                    } else if (rst.unfiltered) {
                        emit = true;
                        sp = 1u;
                        stype = 1u;
                    } else if (rst.space_id == 0u || rst.space_id == 1u || rst.space_id == 3u) {
                        emit = true;
                        sp = rst.space_id;
                        stype = (rst.space_id == 0u) ? 0u : ((rst.space_id == 3u) ? 3u : 1u);
                    }
                    if (emit) {
                        const uint64_t save_id = (stype == 0u) ? 0x8000000000000001ull : 1ull;
                        std::memcpy(info + 0x00, &save_id, 8);
                        info[0x08] = sp;
                        info[0x09] = stype;
                        if (stype == 1u) {
                            static constexpr uint32_t kUid[4] = {0x4D415249u, 0x41434849u, 1u, 0u};
                            std::memcpy(info + 0x10, kUid, 16);
                        }
                        if (stype == 0u) {
                            std::memcpy(info + 0x20, &save_id, 8);
                        } else {
                            std::memcpy(info + 0x28, &program_id_, 8);
                        }
                        const uint64_t total_sz = 0x4000000ull;
                        std::memcpy(info + 0x38, &total_sz, 8);
                        info[0x42] = 0u;
                        info[0x43] = 1u;
                        std::memcpy(fastmem_base_ + out_va, info, sizeof(info));
                        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, sizeof(info));
                        count = 1u;
                    }
                    rst.done = true;
                }
                const uint32_t out[2] = {static_cast<uint32_t>(count & 0xFFFFFFFFu), static_cast<uint32_t>(count >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                { if (out_result) *out_result = kResultSuccess; return true; }
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
            { if (out_result) *out_result = kResultSuccess; return true; }
        }

    return false;
}

} // namespace mariachii::kernel
