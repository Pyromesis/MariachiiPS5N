// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::platform {

// On PS5 /data, both stat and fstat report zero links even for a named
// regular file. Never accept directories or known aliases on either host.
constexpr bool SingleFileMetadata(mode_t mode, nlink_t links, bool ps5_data) {
    return S_ISREG(mode) && (links == 1 || (ps5_data && links == 0));
}

inline bool SingleRegularFile(const struct stat& st) {
#ifdef __PROSPERO__
    constexpr bool ps5_data = true;
#else
    constexpr bool ps5_data = false;
#endif
    return SingleFileMetadata(st.st_mode, st.st_nlink, ps5_data);
}

// The console denies lstat even on readable player files. Inspect an opened
// descriptor so we never follow a final symlink, and preserve ENOENT for
// callers that must distinguish a new player from unreadable data.
inline int StatNoFollow(const char* path, struct stat* st) {
    const int fd = ::open(path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
    if (fd < 0) return -1;
    const int result = ::fstat(fd, st);
    const int error = errno;
    if (::close(fd) != 0 && result == 0) return -1;
    if (result != 0) errno = error;
    return result;
}

} // namespace mariachii::platform
