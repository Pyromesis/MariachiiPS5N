// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "state/archive.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mariachii::state {

inline constexpr uint32_t kTagFs = 0x31534653u; // "SFS1" LE
inline constexpr uint32_t kFsSectionVersion = 1u;

inline constexpr size_t kMaxFsRomStorages = 256u;
inline constexpr size_t kMaxFsFiles = 1024u;
inline constexpr size_t kMaxFsDirs = 256u;
inline constexpr size_t kMaxFsTotalDirEntries = 60000u;
inline constexpr size_t kMaxFsRelPath = 420u;
// Bound total verification work across distinct open paths in one checkpoint.
inline constexpr uint64_t kMaxFsDigestBytes = 8ull << 30;

inline constexpr uint32_t kFsOpenRead = 1u << 0;
inline constexpr uint32_t kFsOpenWrite = 1u << 1;
inline constexpr uint32_t kFsOpenDirs = 1u << 0;
inline constexpr uint32_t kFsOpenFiles = 1u << 1;

enum class FsStorageKind : uint8_t {
    CurrentProcess = 0,
    DataId = 1,
    ProgramIndex = 2,
};

enum class FsKind : uint8_t {
    Save = 0,
    Sdmc = 1,
    ForeignSave = 2,
};

struct FsRootMeta {
    uint64_t program_id = 0;
    uint32_t romfs_mode = 0;
    uint64_t romfs_total_size = 0;
    uint64_t romfs_header_digest = 0;
    std::string save_key_hex;
};

struct FsRomStorageRecord {
    uint32_t dom_obj_id = 0;
    FsStorageKind storage_kind = FsStorageKind::CurrentProcess;
    uint8_t program_index = 0;
    uint64_t data_id = 0;
    uint64_t total_size = 0;
};

struct FsFileRecord {
    uint32_t dom_obj_id = 0;
    FsKind fs_kind = FsKind::Save;
    uint32_t open_flags = 0;
    uint64_t foreign_program_id = 0;
    std::string rel_path;
    uint64_t cursor_offset = 0;
    uint64_t file_size = 0;
    uint64_t content_digest = 0;
    uint64_t digest_bytes = 0;
};

struct FsDirEntry {
    char name[256]{};
    uint8_t type = 0; // 0 = Dir, 1 = File
    int64_t size = 0;
};

struct FsDirRecord {
    uint32_t dom_obj_id = 0;
    FsKind fs_kind = FsKind::Save;
    uint32_t open_mode = 0;
    uint64_t foreign_program_id = 0;
    std::string rel_path;
    uint64_t cursor = 0;
    std::vector<FsDirEntry> entries;
};

struct FsSnapshot {
    FsRootMeta root;
    std::vector<FsRomStorageRecord> rom_storages;
    std::vector<FsFileRecord> files;
    std::vector<FsDirRecord> dirs;
};

bool SafeName(std::string_view name);
bool ValidateFsRelPath(std::string_view rel_path, bool allow_root);
bool ValidateFsSnapshot(const FsSnapshot& snap, std::string* err = nullptr);
bool CheckFsDirectory(const std::string& root, std::string_view rel_path);
using FsCanceled = bool (*)(const void*);
// Guest-visible trees outside the archived primary save. A failed scan
// leaves digest untouched, including when canceled or over budget.
bool ExternalTreeDigest(const std::string& profile_root, uint64_t program_id, const std::string& sdmc_dir,
                        uint64_t& digest, FsCanceled canceled = nullptr, const void* context = nullptr);
bool ComputeFdContentDigest(int fd, uint64_t file_size, uint64_t* out_digest, uint64_t* out_digest_bytes,
                            FsCanceled canceled = nullptr, const void* context = nullptr);

// Lives for a single capture or reopen pass. Each descriptor is verified even
// when multiple readers share the same file contents.
class FsDigestBatch {
public:
    explicit FsDigestBatch(FsCanceled canceled = nullptr, const void* context = nullptr)
        : canceled_(canceled), context_(context) {}
    bool Compute(const std::string& root, std::string_view rel_path, int guest_fd,
                 uint64_t file_size, uint64_t& digest);

private:
    struct CheckedFile {
        struct stat version;
        uint64_t digest;
    };
    std::unordered_map<std::string, CheckedFile> checked_;
    uint64_t remaining_ = kMaxFsDigestBytes;
    FsCanceled canceled_;
    const void* context_;
};

class FsBackend {
public:
    virtual ~FsBackend() = default;
    virtual bool Capture(FsSnapshot& out, std::string* err = nullptr) = 0;
    virtual bool Restore(const FsSnapshot& snap, std::string* err = nullptr) = 0;
};

class FsState {
public:
    static bool Transfer(Archive& ar, FsSnapshot& snap, std::string* err = nullptr);
};

// Real POSIX FD & directory-iterator capture and atomic restore over save_dir / sdmc_dir.
// Integration hook: IpcHle::FsBridge() binds save_fds_, save_open_paths_, save_open_write_,
// save_dirs_, domain_objs_, domain_romfs_, and domain_save_roots_ through FsBackend.
class PosixFsBackend final : public FsBackend {
public:
    struct OpenFile {
        FsFileRecord meta;
        int fd = -1;
        bool owned = true;
    };
    struct OpenDirState {
        FsDirRecord meta;
    };

    PosixFsBackend() = default;
    PosixFsBackend(std::string save_dir, std::string sdmc_dir, FsRootMeta root_meta = {});
    ~PosixFsBackend() override;

    PosixFsBackend(const PosixFsBackend&) = delete;
    PosixFsBackend& operator=(const PosixFsBackend&) = delete;

    void SetSaveDir(std::string dir) { save_dir_ = std::move(dir); }
    void SetSdmcDir(std::string dir) { sdmc_dir_ = std::move(dir); }
    void SetForeignSaveDir(uint64_t program_id, std::string dir);
    void SetRootMeta(FsRootMeta meta) { root_meta_ = std::move(meta); }
    void SetExpectedRomFs(bool enabled, uint64_t total_size = 0, uint64_t header_digest = 0);

    bool OpenFileHandle(uint32_t dom_obj_id, FsKind kind, uint32_t open_flags,
                        const std::string& rel_path, uint64_t foreign_program_id = 0,
                        bool create_if_missing = false, int* out_fd = nullptr, std::string* err = nullptr);
    bool RegisterFileFd(uint32_t dom_obj_id, FsKind kind, uint32_t open_flags,
                        const std::string& rel_path, int fd, bool take_ownership = true,
                        uint64_t foreign_program_id = 0, std::string* err = nullptr);
    bool OpenDirHandle(uint32_t dom_obj_id, FsKind kind, uint32_t open_mode,
                       const std::string& rel_path, uint64_t foreign_program_id = 0,
                       std::string* err = nullptr);
    bool RegisterDir(uint32_t dom_obj_id, FsKind kind, uint32_t open_mode,
                     const std::string& rel_path, std::vector<FsDirEntry> entries, uint64_t cursor,
                     uint64_t foreign_program_id = 0, std::string* err = nullptr);
    bool RegisterRomStorage(const FsRomStorageRecord& rec, std::string* err = nullptr);
    bool SetDirCursor(uint32_t dom_obj_id, uint64_t cursor);

    int GetFileFd(uint32_t dom_obj_id) const;
    const OpenDirState* GetDir(uint32_t dom_obj_id) const;
    const std::vector<OpenFile>& Files() const { return files_; }
    const std::vector<OpenDirState>& Dirs() const { return dirs_; }
    const std::vector<FsRomStorageRecord>& RomStorages() const { return rom_storages_; }
    void CloseAll();

    bool Capture(FsSnapshot& out, std::string* err = nullptr) override;
    bool Restore(const FsSnapshot& snap, std::string* err = nullptr) override;

private:
    const std::string* RootDirFor(FsKind kind, uint64_t foreign_program_id) const;
    bool HasDomObjLocked(uint32_t dom_obj_id) const;
    bool HasWriteLockConflict(FsKind kind, uint64_t foreign_program_id, const std::string& rel_path,
                              uint32_t open_flags) const;

    std::string save_dir_;
    std::string sdmc_dir_;
    std::unordered_map<uint64_t, std::string> foreign_save_dirs_;
    FsRootMeta root_meta_{};
    bool check_romfs_ = false;
    uint64_t expected_romfs_size_ = 0;
    uint64_t expected_romfs_digest_ = 0;

    std::vector<FsRomStorageRecord> rom_storages_;
    std::vector<OpenFile> files_;
    std::vector<OpenDirState> dirs_;
};

} // namespace mariachii::state
