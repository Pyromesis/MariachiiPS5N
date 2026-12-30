// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/quick_store.h"
#include "platform/file_status.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <png.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::ui::sol {
namespace {
constexpr size_t kMaxPng = 12u << 20;
bool DirectoryExists(const std::string& path) {
    struct stat st{};
    return platform::StatNoFollow(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
bool Make(const std::string& path) {
    if (!::mkdir(path.c_str(), 0755)) return state::archive_file::Sync(state::archive_file::Parent(path));
    return errno == EEXIST && DirectoryExists(path);
}
bool SyncDirectory(const std::string& path) {
    return state::archive_file::Sync(path);
}
bool Regular(const std::string& path) {
    struct stat st{};
    return !platform::StatNoFollow(path.c_str(), &st) && S_ISREG(st.st_mode);
}
// Older releases moved a single-use file before launch. If both generations
// exist, preserve the older one outside the automatic recovery path before
// removing the newer one. A crash at any step leaves at least the newer file.
bool PreserveDuplicate(const std::string& root, const std::string& name) {
    const auto legacy = root + "/pending_" + name;
    const auto version = handoff::Version(legacy);
    if (!state::archive_file::Clear(legacy)) return false;
    if (version.size < 0) return version.size == -1;
    for (unsigned i = 0; i < 32; ++i) {
        const auto dir = legacy + ".conflict-" + std::to_string(i);
        if (::mkdir(dir.c_str(), 0700)) {
            if (errno == EEXIST) continue;
            return false;
        }
        const auto retained = dir + "/" + name;
        if (!SyncDirectory(root) || !state::archive_file::Absent(retained) ||
            handoff::Version(legacy) != version || ::rename(legacy.c_str(), retained.c_str())) {
            if (!::rmdir(dir.c_str())) SyncDirectory(root);
            return false;
        }
        return SyncDirectory(dir) && SyncDirectory(root) &&
               handoff::Version(retained).MovedKey() == version.MovedKey();
    }
    return false;
}
bool Retire(const std::string& root, const std::string& path, const std::string* record = nullptr) {
    if (path.empty() || !state::archive_file::Clear(path) ||
        handoff::Version(root + "/pending_load").size != -1) return false;
    const auto version = handoff::Version(path);
    if (version.size < 0) return version.size == -1 && !record;
    if (record && *record != handoff::Record(root, path)) return false;
    const auto name = path.substr(root.size() + 1);
    if (name == "resume.sol" && !PreserveDuplicate(root, name)) return false;
    return version == handoff::Version(path) && state::archive_file::Clear(path) &&
           handoff::Version(root + "/pending_load").size == -1 &&
           !::unlink(path.c_str()) && SyncDirectory(root);
}
bool ReadFile(const std::string& path, std::vector<uint8_t>& out, size_t limit) {
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat st{};
    bool ok = !::fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 && uint64_t(st.st_size) <= limit;
    if (ok) {
        out.resize(size_t(st.st_size));
        size_t p = 0;
        while (p < out.size()) {
            const ssize_t n = ::read(fd, out.data() + p, out.size() - p);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                ok = false;
                break;
            }
            p += size_t(n);
        }
    }
    return ::close(fd) == 0 && ok;
}
bool PublishNew(const std::string& tmp, const std::string& path) {
#if defined(__linux__) && defined(RENAME_NOREPLACE)
    if (!::renameat2(AT_FDCWD, tmp.c_str(), AT_FDCWD, path.c_str(), RENAME_NOREPLACE)) return true;
    if (errno != ENOSYS && errno != EINVAL && errno != EOPNOTSUPP) return false;
#endif
    // The console and removable volumes may lack hard links and exclusive
    // rename. The menu serializes writers. Recheck after the slow file sync.
    return state::archive_file::Absent(path) && !::rename(tmp.c_str(), path.c_str());
}
bool Write(const std::string& path, const uint8_t* data, size_t size, bool replace = false) {
    const auto dir = state::archive_file::Parent(path);
    struct stat parent{};
    if (platform::StatNoFollow(dir.c_str(), &parent) || !S_ISDIR(parent.st_mode) ||
        (!replace && !state::archive_file::Absent(path))) return false;
    auto same_dir = [&] {
        struct stat now{};
        return !platform::StatNoFollow(dir.c_str(), &now) && S_ISDIR(now.st_mode) &&
               now.st_dev == parent.st_dev && now.st_ino == parent.st_ino;
    };
    // Never expose a half-written PNG or reuse an unrecognized scratch file.
    std::string tmp;
    int fd = -1;
    for (unsigned i = 0; i < 32; ++i) {
        tmp = path + ".new";
        if (i) tmp += "." + std::to_string(i);
        fd = ::open(tmp.c_str(), O_NOFOLLOW | O_NONBLOCK | O_CREAT | O_WRONLY | O_EXCL, 0644);
        if (fd >= 0 || errno != EEXIST) break;
    }
    if (fd < 0) return false;
    size_t p = 0;
    while (p < size) {
        const ssize_t n = ::write(fd, data + p, size - p);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        p += size_t(n);
    }
    struct stat own{};
    const bool flushed = p == size && !::fsync(fd);
    const bool identified = !::fstat(fd, &own) && S_ISREG(own.st_mode);
    const bool closed = !::close(fd);
    if (!identified || !same_dir() || !state::archive_file::Matches(tmp, own)) return false;
    if (!flushed || !closed || own.st_size != static_cast<off_t>(size) ||
        !(replace ? !::rename(tmp.c_str(), path.c_str()) : PublishNew(tmp, path))) {
        if (same_dir() && state::archive_file::Matches(tmp, own)) ::unlink(tmp.c_str());
        return false;
    }
    if (SyncDirectory(dir) && same_dir()) return true;
    // Only undo a new publication we can still identify. A replaced settings
    // file has no old inode to revert to.
    if (!replace && same_dir() && state::archive_file::Matches(path, own, true) &&
        !::unlink(path.c_str())) SyncDirectory(dir);
    return false;
}

bool Parse(const std::vector<uint8_t>& bytes, Preferences& p) {
    Preferences q{};
    int hold, resume, sound, mode, custom;
    char buttons[17]{};
    auto& r = q.neutral;
    int end = 0;
    if (std::sscanf(std::string(bytes.begin(), bytes.end()).c_str(),
                    "Sol1 %3d %3d %1d %1d %1d %1d %1d %1d %1d %1d %1d %1d %16[0-9a-f] %f %f %f %f %n", &q.rumble,
                    &q.gyro, &q.shake, &mode, &hold, &resume, &sound, &q.model, &q.finish[0], &q.finish[1],
                    &q.finish[2], &custom, buttons, &r[0], &r[1], &r[2], &r[3], &end) != 17 ||
        size_t(end) != bytes.size() || !q.map.Decode(buttons) || q.rumble < 0 || q.rumble > 100 || q.gyro < 0 ||
        q.gyro > 200 || q.shake > 3 || mode > 2 || hold > 1 || resume > 1 || sound > 1 || q.model > 2 ||
        q.finish[0] > 7 || q.finish[1] > 7 || q.finish[2] > 7 || custom > 1)
        return false;
    float norm = 0;
    for (float v : r) norm += v * v;
    if (!std::isfinite(norm) || std::abs(1.f - norm) > .01f) return false;
    q.touch = Touch(mode);
    q.hold_speed = hold;
    q.quick_resume = resume;
    q.sounds = sound;
    q.custom = custom;
    if (!custom) q.map = p.map;
    p = q;
    return true;
}

bool Valid(const UiBitmap& a) {
    return a.w && a.h && a.w <= 1920 && a.h <= 1080 && a.rgba.size() == size_t(a.w) * a.h * 4;
}

bool ReadExact(int fd, void* dst, size_t size) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t pos = 0;
    while (pos < size) {
        const ssize_t n = ::read(fd, p + pos, size - pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        pos += size_t(n);
    }
    return true;
}

bool ReadSlotMeta(const std::string& path, uint64_t expected_title, uint64_t expected_schema, Stamp& out_stamp,
                  std::vector<uint8_t>* out_png, state::Identity expected = {}, uint32_t expected_flags = 0) {
    out_stamp = {0, 0, SlotStatus::Unreadable};
    if (path.empty() || !state::archive_file::Clear(path)) return false;
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        if (errno == ENOENT && DirectoryExists(path.substr(0, path.rfind('/')))) out_stamp = {};
        return false;
    }
    struct stat st{};
    state::HeaderV2 h{};
    std::vector<uint8_t> png;
    // The picker reads only the fixed header and bounded thumbnail. Full archive
    // integrity is verified separately before leaving the current session.
    auto classify = [&] {
        if (::fstat(fd, &st) || !S_ISREG(st.st_mode)) return SlotStatus::Unreadable;
        if (st.st_size < static_cast<off_t>(sizeof(h))) return SlotStatus::Corrupt;
        if (!ReadExact(fd, &h, sizeof(h))) return SlotStatus::Unreadable;
        if (h.magic != state::kMagicV2 || h.version != state::kFormatVersion)
            return SlotStatus::Incompatible;
        if (!state::ValidateHeaderV2(h, static_cast<uint64_t>(st.st_size), nullptr, 0))
            return SlotStatus::Corrupt;
        if ((expected_title && h.identity.title != expected_title) ||
            !state::MatchesArchiveSchema(h.schema, expected_schema) ||
            (expected_flags && h.flags != expected_flags) ||
            (expected != state::Identity{} && h.identity != expected))
            return SlotStatus::Incompatible;
        png.resize(h.png);
        if (h.png && !ReadExact(fd, png.data(), h.png)) return SlotStatus::Unreadable;
        if (h.thumbnail_crc != state::Crc32(png.data(), png.size())) return SlotStatus::Corrupt;
        return SlotStatus::Ready;
    };
    out_stamp.status = classify();
    if (::close(fd)) out_stamp.status = SlotStatus::Unreadable;
    if (out_stamp.status != SlotStatus::Ready) return false;
    out_stamp = {h.created, h.elapsed};
    if (out_png) *out_png = std::move(png);
    return true;
}
} // namespace

using handoff::Version;

bool Store::Open(const std::string& profile, uint64_t program, Menu& menu, std::string mounts) {
    char key[17]{};
    std::snprintf(key, sizeof(key), "%016llX", static_cast<unsigned long long>(program));
    id_ = key;
    mounts_ = std::move(mounts);
    root_.clear();
    active_restart_.clear();
    shots_.clear();
    menu.shots = 0;
    menu.prefs.map = menu.profile;
    if (profile.empty() || !program || !DirectoryExists(profile) || !Make(profile + "/quick") ||
        !Make(profile + "/quick/" + id_))
        return false;
    root_ = profile + "/quick/" + id_;
    std::vector<uint8_t> bytes;
    if (ReadFile(root_ + "/controls", bytes, 512)) Parse(bytes, menu.prefs);
    DIR* d = ::opendir(root_.c_str());
    if (!d) {
        root_.clear();
        return false;
    }
    while (const auto* ent = ::readdir(d)) {
        const std::string name = ent->d_name;
        if (name.size() < 5 || name.size() > 24 || !name.ends_with(".png")) continue;
        uint64_t value = 0;
        const auto* end = name.data() + name.size() - 4;
        auto r = std::from_chars(name.data(), end, value);
        if (r.ec != std::errc{} || r.ptr != end || !value || name != std::to_string(value) + ".png") continue;
        const auto version = Version(Name(value));
        if (version.size > 0 && uint64_t(version.size) <= kMaxPng)
            shots_.push_back({value, version});
    }
    ::closedir(d);
    std::sort(shots_.begin(), shots_.end(), [](const Shot& a, const Shot& b) { return a.id > b.id; });
    menu.shots = Count();
    // Leave unresolved journals intact and unavailable for load, overwrite or discard.
    for (int i = -1; i < kSlots; ++i) state::archive_file::Recover(SlotPath(i));
    struct stat pending_st{};
    if (platform::StatNoFollow(PendingPath().c_str(), &pending_st) != 0 && errno == ENOENT) {
        // Earlier builds moved the only copy while restarting. Never replace a newer one.
        const auto original = ResumePath();
        const auto pending = root_ + "/pending_resume.sol";
        if (Regular(pending) && state::archive_file::Clear(pending) && state::archive_file::Clear(original) &&
            platform::StatNoFollow(original.c_str(), &pending_st) != 0 &&
            errno == ENOENT && PublishNew(pending, original))
            SyncDirectory(root_);
    }
    auto clean_part = [](const std::string& p) {
        if (p.empty()) return;
        struct stat st{};
        if (platform::StatNoFollow(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            ::unlink(p.c_str());
        }
    };
    for (int i = -1; i < kSlots; ++i)
        if (state::archive_file::Clear(SlotPath(i))) clean_part(SlotPath(i) + ".part");
    // A crash during restore leaves only a spent request.
    clean_part(root_ + "/restoring");
    SyncSlots(menu, program);
    return true;
}

std::string Store::SlotPath(int index) const {
    if (root_.empty()) return {};
    if (index >= 0 && index < kSlots) return root_ + "/slot_" + std::to_string(index) + ".sol";
    if (index == -1) return ResumePath();
    return {};
}

std::string Store::ResumePath() const { return root_.empty() ? std::string{} : root_ + "/resume.sol"; }
std::string Store::PendingPath() const { return root_.empty() ? std::string{} : root_ + "/pending_load"; }

bool Store::RemoveResume() const {
    return active_restart_.empty() && Retire(root_, ResumePath());
}

bool Store::WritePendingLoad(const std::string& path, const handoff::Selection* expected) const {
    if (root_.empty() || path.empty() || path.find_first_of("\r\n") != std::string::npos) return false;
    const auto pending = PendingPath();
    if (Version(pending).size != -1) return false;
    const auto record = handoff::Record(root_, path, expected);
    if (record.empty() || record.size() > 4096) return false;
    return Write(pending, reinterpret_cast<const uint8_t*>(record.data()), record.size());
}

bool Store::ConsumePendingLoad(std::string& out_path, bool* rejected) const {
    out_path.clear();
    if (rejected) *rejected = true;
    if (root_.empty()) return false;
    const std::string pending = PendingPath();
    const auto marker = Version(pending);
    if (marker.size == -1) {
        if (rejected) *rejected = false;
        return false;
    }
    if (marker.size == 0 || marker.size > 4096) {
        if (!::unlink(pending.c_str())) SyncDirectory(root_);
        return false;
    }
    std::vector<uint8_t> bytes;
    if (marker.size < 0 || !ReadFile(pending, bytes, 4096) || marker != Version(pending)) return false;
    const std::string record(bytes.begin(), bytes.end());
    const bool versioned = record.starts_with("SolLoad3\n");
    // A legacy pathname cannot identify the state originally selected. Retire
    // only its request. Open recovers single-use files for explicit selection.
    std::string value = versioned ? record.substr(record.rfind('\n') + 1) : std::string{};
    const auto current = handoff::Record(root_, value);
    const bool numbered = handoff::Numbered(root_, value);
    const bool valid = !current.empty() && record == current;
    if (valid && numbered) {
        const auto spent = root_ + "/restoring";
        if (Version(spent).size != -1 || ::rename(pending.c_str(), spent.c_str())) return false;
    } else if (::unlink(pending.c_str())) return false;
    if (!SyncDirectory(root_) || !valid) return false;
    active_restart_ = current;
    out_path = std::move(value);
    if (rejected) *rejected = false;
    return true;
}

handoff::FileVersion Store::ClaimedVersion(const std::string& path) const {
    if (!active_restart_.empty() && !path.empty()) {
        const auto version = Version(path);
        if (version.size > 0 && active_restart_.ends_with("\n" + version.Key() + path) &&
            active_restart_ == handoff::Record(root_, path)) return version;
    }
    return {0, 0, -2};
}

bool Store::FinishPendingLoad(const std::string& path, bool success) const {
    if (root_.empty() || path.empty()) return false;
    std::string record;
    record.swap(active_restart_);
    if (record.empty() || !record.ends_with("\n" + path)) return !success;
    if (handoff::Numbered(root_, path)) {
        const auto spent = root_ + "/restoring";
        if (success && record != handoff::Record(root_, path)) return false;
        std::vector<uint8_t> bytes;
        if (!Regular(spent) || !ReadFile(spent, bytes, 4096) ||
            record != std::string(bytes.begin(), bytes.end())) return false;
        return !::unlink(spent.c_str()) && SyncDirectory(root_);
    }
    return !success || Retire(root_, path, &record);
}

bool Store::SyncSlots(Menu& menu, uint64_t expected_title, uint64_t expected_schema, SlotInspectFn inspect,
                      void* inspect_user, state::Identity expected_identity, uint32_t expected_flags) const {
    menu.slots = {};
    menu.resume = {};
    if (root_.empty()) return false;
    auto probe = [&](int index, Stamp& stamp) {
        const auto path = SlotPath(index);
        const auto current = Version(path);
        if (ReadSlotMeta(path, expected_title, expected_schema, stamp, nullptr, expected_identity,
                         expected_flags) && inspect) {
            state::Preview preview{};
            if (!inspect(inspect_user, path, preview, false) || !preview.created)
                stamp = {0, 0, SlotStatus::Unreadable};
            else
                stamp = {preview.created, preview.game_ms};
        }
        if (current != Version(path)) stamp = {0, 0, SlotStatus::Unreadable};
        const size_t key = size_t(index + 1);
        if (current != versions_[key] || stamp.status != statuses_[key]) ++revisions_[key];
        versions_[key] = current;
        statuses_[key] = stamp.status;
    };
    for (int i = 0; i < kSlots; ++i) probe(i, menu.slots[i]);
    probe(-1, menu.resume);
    return true;
}

bool Store::SlotUnchanged(int index) const {
    if (root_.empty() || index < -1 || index >= kSlots) return false;
    const size_t key = size_t(index + 1);
    const auto path = SlotPath(index);
    return statuses_[key] != SlotStatus::Unreadable && state::archive_file::Clear(path) &&
           versions_[key] == Version(path);
}

uint64_t Store::SlotRevision(int index) const {
    return index >= -1 && index < kSlots ? revisions_[size_t(index + 1)] : 0;
}

bool Store::ReadSlotThumbnail(int index, UiBitmap& out, uint64_t expected_title,
                              uint64_t expected_schema) const {
    out = {};
    const std::string path = SlotPath(index);
    if (path.empty() || !SlotUnchanged(index)) return false;
    Stamp stamp{};
    std::vector<uint8_t> png;
    if (!ReadSlotMeta(path, expected_title, expected_schema, stamp, &png)) return false;
    if (png.empty()) return true;
    return Decode(png, out);
}

bool Store::PrepareThumbnail(const UiBitmap& frame, std::vector<uint8_t>& out_png) {
    out_png.clear();
    if (!Valid(frame)) return false;
    const unsigned tw = std::min(frame.w, 320u);
    const unsigned th = std::min(frame.h, 180u);
    const UiBitmap resized = (frame.w == tw && frame.h == th) ? frame : Resize(frame, tw, th);
    if (resized.rgba.empty()) return false;
    if (!Encode(resized, out_png)) {
        out_png.clear();
        return false;
    }
    if (out_png.size() > state::kMaxPreviewBytes) {
        const UiBitmap smaller = Resize(resized, std::max(1u, tw / 2), std::max(1u, th / 2));
        if (smaller.rgba.empty() || !Encode(smaller, out_png) || out_png.size() > state::kMaxPreviewBytes) {
            out_png.clear();
            return false;
        }
    }
    return true;
}

bool Store::SavePreferences(const Preferences& p) const {
    if (root_.empty()) return false;
    char buf[512]{};
    const auto& q = p.neutral;
    const int n = std::snprintf(
        buf, sizeof(buf), "Sol1 %d %d %d %d %d %d %d %d %d %d %d %d %s %.9g %.9g %.9g %.9g\n", p.rumble, p.gyro,
        p.shake, int(p.touch), p.hold_speed, p.quick_resume, p.sounds, p.model, p.finish[0], p.finish[1],
        p.finish[2], p.custom, p.map.Encode().c_str(), q[0], q[1], q[2], q[3]);
    return n > 0 && size_t(n) < sizeof(buf) &&
           Write(root_ + "/controls", reinterpret_cast<uint8_t*>(buf), size_t(n), true);
}
std::string Store::Name(uint64_t value) const { return root_ + "/" + std::to_string(value) + ".png"; }
bool Store::Capture(const UiBitmap& frame, uint64_t ms) {
    std::vector<uint8_t> bytes;
    if (root_.empty() || !ms || !Encode(frame, bytes)) return false;
    if (!shots_.empty() && ms <= shots_[0].id) ms = shots_[0].id + 1;
    if (!ms || !Write(Name(ms), bytes.data(), bytes.size())) return false;
    const auto version = Version(Name(ms));
    if (version.size != int64_t(bytes.size())) return false;
    shots_.insert(shots_.begin(), {ms, version});
    return true;
}
int Store::IndexOf(uint64_t stable_id) const {
    const auto it = std::lower_bound(shots_.begin(), shots_.end(), stable_id,
                                     [](const Shot& shot, uint64_t id) { return shot.id > id; });
    return it != shots_.end() && it->id == stable_id ? int(it - shots_.begin()) : -1;
}
bool Store::ShotUnchanged(int index, uint64_t expected_id) const {
    const auto id = Created(index);
    return id && (!expected_id || id == expected_id) && shots_[index].version == Version(Name(id));
}
bool Store::Remove(int index, uint64_t expected_id) {
    const auto ms = Created(index);
    if (!ShotUnchanged(index, expected_id) || ::unlink(Name(ms).c_str())) return false;
    shots_.erase(shots_.begin() + index);
    return SyncDirectory(root_);
}
bool Store::Export(int index, uint64_t expected_id) const {
    const auto ms = Created(index);
    std::vector<uint8_t> bytes;
    UiBitmap verified;
    if (!ShotUnchanged(index, expected_id) || !ReadFile(Name(ms), bytes, kMaxPng) ||
        !Decode(bytes, verified) || !ShotUnchanged(index, ms)) return false;
    for (int i = 0; i < 8; ++i) {
        const std::string drive = mounts_ + "/usb" + std::to_string(i), dir = drive + "/Mariachii";
        struct stat before{}, after{};
        if (platform::StatNoFollow(drive.c_str(), &before) || !S_ISDIR(before.st_mode) ||
            !Make(dir) || !Make(dir + "/Screenshots")) continue;
        const std::string path = dir + "/Screenshots/" + id_ + "-" + std::to_string(ms) + ".png";
        if (!Regular(path) && !Write(path, bytes.data(), bytes.size())) continue;
        std::vector<uint8_t> check;
        if (ReadFile(path, check, kMaxPng) && check == bytes &&
            !platform::StatNoFollow(drive.c_str(), &after) && before.st_dev == after.st_dev &&
            before.st_ino == after.st_ino) return true;
    }
    return false;
}
bool Store::Read(int index, UiBitmap& out) const {
    const auto ms = Created(index);
    std::vector<uint8_t> bytes;
    return ShotUnchanged(index, ms) && ReadFile(Name(ms), bytes, kMaxPng) && Decode(bytes, out);
}
bool Store::Encode(const UiBitmap& image, std::vector<uint8_t>& bytes, bool fast) {
    if (!Valid(image)) return false;
    png_image png{};
    png.version = PNG_IMAGE_VERSION;
    png.width = image.w;
    png.height = image.h;
    png.format = PNG_FORMAT_RGBA;
    png.flags = fast ? PNG_IMAGE_FLAG_FAST : 0u;
    png_alloc_size_t size = PNG_IMAGE_PNG_SIZE_MAX(png);
    if (size > kMaxPng) return false;
    bytes.resize(size);
    bool ok = png_image_write_to_memory(&png, bytes.data(), &size, 0, image.rgba.data(), 0, nullptr) != 0;
    png_image_free(&png);
    bytes.resize(ok ? size : 0);
    return ok;
}
bool Store::Decode(const std::vector<uint8_t>& bytes, UiBitmap& image) {
    png_image png{};
    png.version = PNG_IMAGE_VERSION;
    bool ok = !bytes.empty() && bytes.size() <= kMaxPng &&
              png_image_begin_read_from_memory(&png, bytes.data(), bytes.size()) && png.width > 0 &&
              png.height > 0 && png.width <= 1920 && png.height <= 1080;
    if (ok) {
        png.format = PNG_FORMAT_RGBA;
        image.w = png.width;
        image.h = png.height;
        image.rgba.resize(PNG_IMAGE_SIZE(png));
        ok = png_image_finish_read(&png, nullptr, image.rgba.data(), 0, nullptr) != 0;
    }
    png_image_free(&png);
    if (!ok) image = {};
    return ok;
}

// Box filter while reducing. A typical menu frame only pays for this once.
UiBitmap Store::Resize(const UiBitmap& src, unsigned width, unsigned height) {
    UiBitmap dst{width, height, {}};
    if (!Valid(src) || !width || width > src.w || !height || height > src.h) return {};
    dst.rgba.resize(width * height * 4);
    for (unsigned y = 0; y < height; ++y) {
        unsigned y0 = y * src.h / height, y1 = (y + 1) * src.h / height;
        for (unsigned x = 0; x < width; ++x) {
            unsigned x0 = x * src.w / width, x1 = (x + 1) * src.w / width;
            unsigned r = 0, g = 0, b = 0, n = (x1 - x0) * (y1 - y0);
            for (auto j = y0; j < y1; ++j) {
                auto* p = &src.rgba[(j * src.w + x0) * 4];
                for (auto i = x0; i < x1; ++i, p += 4) {
                    r += p[0];
                    g += p[1];
                    b += p[2];
                }
            }
            auto* d = &dst.rgba[(y * width + x) * 4];
            d[0] = r / n;
            d[1] = g / n;
            d[2] = b / n;
            d[3] = 255;
        }
    }
    return dst;
}

UiBitmap Store::Filtered(const UiBitmap& src, Filter filter) {
    if (!Valid(src)) return {};
    UiBitmap out = src;
    if (filter == Filter::Original) return out;
    // Composed colour matrices. Work on an independent 8-bit presentation copy.
    constexpr int matrices[3][9]{{251, 16, 11, -2, 249, 10, -12, -12, 257},
                                 {282, 29, -55, -27, 254, 29, 84, -139, 311},
                                 {54, 183, 19, 54, 183, 19, 54, 183, 19}};
    const auto& m = matrices[std::clamp(int(filter), 1, 3) - 1];
    auto* p = out.rgba.data();
    for (size_t n = src.w * src.h; n; --n, p += 4) {
        int r = p[0], g = p[1], b = p[2];
        for (int c = 0; c < 3; ++c)
            p[c] = uint8_t(std::clamp((m[c * 3] * r + m[c * 3 + 1] * g + m[c * 3 + 2] * b + 128) >> 8, 0, 255));
    }
    return out;
}

UiBitmap Store::Crop(const UiBitmap& src, const Picture& pic) {
    if (!Valid(src)) return {};
    if (pic.zoom <= 100) return src;
    const float size = 100.f / std::clamp(pic.zoom, 100, 220);
    const float ox = std::clamp(pic.u, 0.f, 1.f) * (1 - size) * src.w;
    const float oy = std::clamp(pic.v, 0.f, 1.f) * (1 - size) * src.h;
    UiBitmap out{src.w, src.h, {}};
    out.rgba.resize(src.rgba.size());
    std::array<unsigned, 1920> columns{};
    for (unsigned x = 0; x < src.w; ++x) columns[x] = std::min(src.w - 1, unsigned(ox + (x + .5f) * size));
    for (unsigned y = 0; y < src.h; ++y) {
        const auto row = std::min(src.h - 1, unsigned(oy + (y + .5f) * size)) * src.w;
        for (unsigned x = 0; x < src.w; ++x)
            std::memcpy(&out.rgba[4 * (y * src.w + x)], &src.rgba[4 * (row + columns[x])], 4);
    }
    return out;
}
} // namespace mariachii::ui::sol
