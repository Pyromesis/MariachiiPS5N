// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/ps5/log.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <thread>
#include <vector>

using namespace mariachii::platform;

#define CHECK(condition) do { \
    if (!(condition)) { std::printf("log ring failure at %d: %s\n", __LINE__, #condition); return 1; } \
} while (0)

namespace {
constexpr unsigned kLines = 1024, kWriters = 4, kWrites = 2 * kLines;
constexpr size_t kLineCap = 384;

std::string Line(unsigned writer, unsigned index) {
    char header[16];
    std::snprintf(header, sizeof(header), "%c%04u:", 'A' + writer, index);
    // Vary both payload and length, including the truncation boundary.
    return header + std::string(1 + index * 17 % 443, char('a' + (writer * 7 + index) % 26));
}

bool Valid(std::string_view tail) {
    std::array<unsigned, kWriters + 1> last{};
    while (!tail.empty()) {
        const auto n = tail.find('\n');
        if (n == std::string_view::npos || n < 6 || n >= kLineCap) return false;
        const unsigned writer = tail[0] - 'A';
        if (writer > kWriters) return false;
        unsigned index = 0;
        for (int i = 1; i <= 4; ++i) {
            if (tail[i] < '0' || tail[i] > '9') return false;
            index = 10 * index + tail[i] - '0';
        }
        if (index <= last[writer] || index > kWrites) return false;
        last[writer] = index;
        if (tail.substr(0, n) != Line(writer, index).substr(0, kLineCap - 1)) return false;
        tail.remove_prefix(n + 1);
    }
    return true;
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--quiet") == 0) CHECK(std::freopen("/dev/null", "w", stderr));
    char small[14]{};
    CHECK(CopyLogTailAsyncSafe(small, sizeof(small)) == 0 && small[0] == '\0');
    Log("match first");
    const auto since = CurrentLogSeq();
    Log("ignore");
    Log("match last");
    std::string normal;
    uint64_t seq = 0;
    CHECK(CopyLogTail(0, &normal, &seq, 1, "match") == 1 && normal == "match last\n");
    CHECK(seq == since + 2 && CopyLogTail(since, &normal, nullptr, 1) == 1 && normal == "ignore\n");
    CHECK(CopyLogTailAsyncSafe(small, 11) == 0 && small[0] == '\0');
    small[12] = '!';
    CHECK(CopyLogTailAsyncSafe(small, 12) == 11 && std::strcmp(small, "match last\n") == 0 && small[12] == '!');

    for (unsigned i = 1; i <= kLines; ++i) Log("%s", Line(0, i).c_str());
    std::array<std::thread, kWriters> writers;
    std::atomic<bool> start{false};
    std::atomic<unsigned> remaining{kWriters};
    for (unsigned w = 0; w < kWriters; ++w) {
        writers[w] = std::thread([&, w] {
            while (!start.load()) std::this_thread::yield();
            for (unsigned i = 1; i <= kWrites; ++i) Log("%s", Line(w + 1, i).c_str());
            --remaining;
        });
    }
    std::vector<char> buffer(kLines * kLineCap + 1);
    bool valid = true;
    start = true;
    do {
        const size_t n = CopyLogTailAsyncSafe(buffer.data(), buffer.size());
        valid &= n < buffer.size() && !buffer[n] && Valid({buffer.data(), n});
    } while (remaining.load() != 0);
    for (auto& writer : writers) writer.join();
    CHECK(valid);
    CHECK(CurrentLogSeq() == seq + kLines + kWriters * kWrites);
    CHECK(CopyLogTail(0, &normal, nullptr, 0) == kLines && Valid(normal));
    CHECK(CopyLogTailAsyncSafe(buffer.data(), buffer.size()) == normal.size());
    CHECK(normal == buffer.data());
    return 0;
}
