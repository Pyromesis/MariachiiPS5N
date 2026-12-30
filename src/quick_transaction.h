// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "platform/file_status.h"
#include "state/archive.h"
#include "state/archive_header.h"
#include "ui/config.h"
#include "ui/quick_store.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii {
struct StateBackend {
    void* user = nullptr;
    uint64_t expected_schema = 0;
    bool (*save)(void* user, const std::string& path, const state::Preview& preview,
                 const ui::sol::handoff::FileVersion& destination, std::string* err) = nullptr;
    bool (*verify)(void* user, const std::string& path, state::Preview& preview, std::string* err) = nullptr;
    bool (*prepare_load)(void* user, const std::string& path, std::string* err) = nullptr;
    void (*set_progress)(void* user, state::Archive::Progress cb, void* cb_user) = nullptr;
    state::Identity identity{};
    uint32_t expected_flags = 0;

    bool Valid() const { return save && verify && prepare_load; }
};

// Unverified restores may only run on an explicitly marked, disposable development profile.
// A pending request or a saved preference on its own must never authorize a rewind.
inline bool DisposableRestoreProfile(const std::string& root, unsigned profile) {
#if defined(MARIACHII_PUBLIC_BUILD)
    (void)root;
    (void)profile;
    return false;
#else
    if (!profile || profile >= ui::MariachiiConfig::kPlayers || root.empty()) return false;
    const auto parent = root + "/profiles";
    const auto player = parent + "/" + std::to_string(profile);
    struct stat st{};
    for (const auto* dir : {&root, &parent, &player}) {
        if (platform::StatNoFollow(dir->c_str(), &st) || !S_ISDIR(st.st_mode)) return false;
    }
    const auto marker = player + "/.sol-disposable";
    const auto expected = "disposable-profile-" + std::to_string(profile) + "\n";
    auto regular = [&] {
        return platform::SingleRegularFile(st) && st.st_size == off_t(expected.size());
    };
    if (platform::StatNoFollow(marker.c_str(), &st) || !regular()) return false;
    const int fd = ::open(marker.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    char data[64]{};
    const bool matches = ::fstat(fd, &st) == 0 && regular() &&
                         ::read(fd, data, sizeof(data)) == ssize_t(expected.size()) && expected == data;
    return ::close(fd) == 0 && matches;
#endif
}

// A durable request describes a selection, not consent on a later cold boot.
// Retire an interrupted request without deleting a slot or Quick Resume.
inline bool ClaimQuickRestore(const ui::sol::Store& store, bool requested, std::string& path, bool& rejected) {
    if (!store.ConsumePendingLoad(path, &rejected)) return false;
    if (requested) return true;
    (void)store.FinishPendingLoad(path, false);
    path.clear();
    rejected = true;
    return false;
}

enum class Handoff { Pending, Granted, Expired };

inline bool TickerDiagnosticsDue(uint64_t ticks, bool pausing) {
    // A stall dump can block on the very guest mutex TryFreeze deferred.
    return ticks % 120u == 0u && !pausing;
}

// The owner may become ready after the deadline, before the next poll.
// In that case it must never even receive a request to transfer ownership.
template <class Try>
Handoff PollHandoff(uint64_t start, uint64_t now, Try acquire) {
    if (now < start || now - start >= 3'000'000'000ull) return Handoff::Expired;
    return acquire() ? Handoff::Granted : Handoff::Pending;
}

inline bool VerifiedMenuAdvance(uint64_t before, uint64_t after, uint64_t accepted_before,
                                uint64_t accepted_after, unsigned frames, bool pending, bool rendered) {
    return rendered && !pending && frames && after > before && after - before == frames &&
           accepted_before == accepted_after;
}

inline bool VerifiedStep(uint64_t before, uint64_t after, uint64_t queued, uint64_t accepted,
                         uint64_t shown, bool pending, bool captured) {
    return captured && !pending && shown && shown == after && after == before + 1 && accepted &&
           accepted == queued + 1;
}

// The restored guest counter includes frames from the saved session. A new
// recorder submission and the current session's flip observer must both agree.
struct RestorePicture {
    static constexpr uint64_t kTimeoutNs = 30'000'000'000ull;
    uint64_t initial = 0, started = 0;
    bool shown = false;

    void Observe(uint64_t accepted, uint64_t displayed) {
        shown |= accepted > initial && displayed != 0;
    }
    bool Stalled(uint64_t now, uint64_t accepted) const {
        // A missing observer alone must never close an actively rendering game.
        return !shown && accepted == initial && now >= started && now - started >= kTimeoutNs;
    }
};

template <class Finalize>
bool FinishAfterPicture(const ui::sol::Menu& menu, std::string& source, const RestorePicture& picture,
                        Finalize finalize) {
    // A delayed flip must never change the exit action under a held button.
    if (source.empty() || !picture.shown || menu.page == ui::sol::Page::Quit) return true;
    std::string path;
    path.swap(source);
    return finalize(path);
}

inline bool Confirmed(const ui::sol::Menu& menu, ui::sol::Action action) {
    return menu.page == ui::sol::Page::Confirm && menu.confirm == action && menu.focus == 1;
}

// A new resume slot has no older file for Archive::Finish to protect. Check
// the entire payload before the caller gives up the only live session.
template <class Ready, class Verify>
bool SaveResumeForExit(const StateBackend& backend, const ui::sol::Store& store, const ui::sol::Menu& menu,
                       const state::Preview& preview, std::string& error, Ready ready, Verify verifying) {
    const auto path = store.ResumePath();
    if (menu.page != ui::sol::Page::Quit || menu.focus != 1 || !menu.QuickResume() || menu.RetainsResume() ||
        path.empty() || !backend.Valid() || !ready() || !store.SlotUnchanged(-1) ||
        ui::sol::handoff::Version(path).size != -1) {
        error = "Quick Resume unavailable. Check storage.";
        return false;
    }
    if (!backend.save(backend.user, path, preview, {}, &error)) return false;
    const auto written = ui::sol::handoff::Version(path);
    verifying();
    state::Preview disk;
    if (written.size <= 0 || !ready() || !backend.verify(backend.user, path, disk, &error) ||
        disk.created != preview.created || disk.game_ms != preview.game_ms || disk.thumbnail != preview.thumbnail ||
        !ready() || written != ui::sol::handoff::Version(path)) {
        if (error.empty()) error = "Couldn’t verify Quick Resume. You can keep playing.";
        return false;
    }
    return true;
}

// Validate the selected archive in place. A failed preparation leaves the guest paused.
template <class Ready, class Phase>
bool StageQuickRestore(const StateBackend& backend, const ui::sol::Store& store, const ui::sol::Menu& menu,
                       ui::sol::Action action, std::string& error,
                       Ready ready, Phase phase) {
    using namespace ui::sol;
    const bool numbered = action == Action::Load;
    const int slot = numbered ? menu.slot : -1;
    auto fail = [&](const char* reason) {
        if (error.empty()) error = reason;
        return false;
    };
    if (!backend.Valid() || !menu.CanRestore() || !ready()) return fail("Restore is protected");
    if (numbered) {
        if (!Confirmed(menu, action)) return fail("Confirm the restore first");
        if (slot < 0 || slot >= kSlots) return fail("Invalid slot");
    } else if (action != Action::Continue || menu.page != Page::Continue || menu.focus != 0) {
        return fail("Select the saved session first");
    }
    const auto& selected = numbered ? menu.slots[slot] : menu.resume;
    if (!selected.Used() || !store.SlotUnchanged(slot)) return fail("State changed or unavailable. Check the slot again.");
    const auto target = store.SlotPath(slot);
    const handoff::Selection approved{store.SlotVersion(slot)};
    if (target.empty() || !backend.prepare_load(backend.user, target, &error)) return fail("Cannot verify state");
    phase("Starting saved state", 0.95f, 0.05f);
    if (!ready() || !store.SlotUnchanged(slot) || !store.WritePendingLoad(target, &approved))
        return fail("Cannot start restore. Nothing loaded.");
    return true;
}
} // namespace mariachii
