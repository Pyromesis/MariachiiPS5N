// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/storage_writes.h"

#include <cstdio>
#include <cstdlib>

using mariachii::gpu::StorageWrites;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "storage line %u\n", __LINE__); std::abort(); } } while (0)

int main() {
    constexpr uint32_t count = (1u << 19) + 23;
    StorageWrites writes, worker;
    uint32_t batch[16384];
    for (uint32_t i = 0; i < count; ++i) worker.Add({4ull*i, 0, 7, i});
    CHECK(worker.Bytes() < count);
    writes.Append(worker);
    CHECK(worker.empty());
    size_t end = 0;
    writes.Emit(batch, [&](size_t off, const uint32_t* words, size_t n, bool same) {
        CHECK(same && n && n <= 16384 && off == end);
        for (size_t i = 0; i < n; ++i) CHECK(words[i] == 0);
        end += 4*n;
    });
    CHECK(end == 4*count);
    writes.clear();
    std::vector<uint32_t> expected(count, 0xdeadbeef);
    // Four disjoint worker lanes with gaps, duplicate writes, and mixed payloads.
    for (uint32_t lane = 0; lane < 4; ++lane) {
        for (uint32_t i = lane; i < count; i += 4) {
            if (i%11 == 0) continue;
            const uint32_t v = (i/64)%3 == 1 ? 11u : i*1103515245u;
            expected[i] = v;
            worker.Add({4ull*i, v, 3, i});
            if (i%73 == 0) {
                expected[i] = i;
                worker.Add({4ull*i, i, 3, i});
            }
        }
        writes.Append(worker);
    }
    CHECK(writes.Bytes() < 8u*count);
    for (auto& g : writes.Groups()) {
        CHECK(g.entry_idx == 3);
        g.host_off += 64;
        g.word_idx += 16;
        g.entry_idx = 11;
    }
    writes.EraseIf([](uint32_t id, uint32_t word) { CHECK(id == 11); return (word-16)%7 == 0; });
    for (size_t i = 0; i < count; i += 7) expected[i] = 0xdeadbeef;
    writes.EraseIf([](uint32_t, uint32_t) { return false; });
    writes.Add({64ull+4ull*(count-1), 47, 11, count-1+16});
    expected.back() = 47;
    std::vector<uint32_t> result(count, 0xdeadbeef);
    writes.ForEach([&](const StorageWrites::Word& word) {
        CHECK(word.entry_idx == 11 && word.host_off == 4ull*word.word_idx);
        CHECK(word.word_idx >= 16 && word.word_idx-16 < count);
        result[word.word_idx-16] = word.value;
    });
    CHECK(result == expected);
    std::fill(result.begin(), result.end(), 0xdeadbeef);
    writes.Emit(batch, [&](size_t off, const uint32_t* words, size_t n, bool same) {
        CHECK(n && n <= 16384 && off >= 64 && (off-64)/4+n <= count);
        for (size_t i = 0; i < n; ++i) result[(off-64)/4+i] = words[same ? 0 : i];
    });
    CHECK(result == expected);
    writes.EraseIf([](uint32_t, uint32_t) { return true; });
    CHECK(writes.empty() && writes.Bytes() == 0);
    std::puts("Dense and sparse storage updates passed");
}
