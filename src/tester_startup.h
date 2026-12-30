// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
#include "platform/tester_client.h"

namespace mariachii::platform::tester {
// Both startup surfaces and the loopback lifecycle test use the same
// ordering. A handshake failure never consumes a queued interruption.
struct TesterStartup {
    const char* directory = kDefaultPendingCrashesDir;
    const char* marker = kDefaultRunningLockPath;

    HandshakeResult Check(const TesterConfig& cfg) const {
        HandshakeResult result;
        result.status = VerifyServerHandshake(cfg, result);
        if (result.status == HandshakeStatus::Ok)
            result.pending_crashes_found = CountPendingCrashes(directory, marker);
        return result;
    }

    CrashUploadStats Recover(const TesterConfig& cfg, const HandshakeResult& checked,
                             CrashProgressFn progress = nullptr, void* user = nullptr) const {
        CrashUploadStats stats{};
        if (checked.status == HandshakeStatus::Ok && checked.pending_crashes_found)
            (void)UploadPendingCrashes(cfg, directory, marker, {}, &stats, progress, user);
        return stats;
    }
};
} // namespace mariachii::platform::tester
#endif
