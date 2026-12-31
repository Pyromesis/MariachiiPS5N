// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "loader/nup_archive_internal.h"

namespace mariachii::loader {

using nup_detail::InitPiMutex;

namespace {

bool DecompressLz4BlockSafe(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len) {
    size_t ip = 0;
    size_t op = 0;
    while (ip < src_len) {
        const uint8_t tok = src[ip++];
        size_t lit_len = static_cast<size_t>(tok >> 4);
        if (lit_len == 15u) {
            uint8_t b = 0;
            do {
                if (ip >= src_len) return false;
                b = src[ip++];
                if (lit_len > dst_len - op) return false;
                lit_len += b;
            } while (b == 255u);
        }
        if (lit_len > src_len - ip || lit_len > dst_len - op) return false;
        if (lit_len > 0u) {
            std::memcpy(dst + op, src + ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }
        if (ip == src_len) break;
        if (src_len - ip < 2u) return false;
        const size_t offset = static_cast<size_t>(src[ip]) | (static_cast<size_t>(src[ip + 1u]) << 8);
        ip += 2u;
        if (offset == 0u || offset > op) return false;
        size_t match_len = static_cast<size_t>(tok & 0x0Fu) + 4u;
        if ((tok & 0x0Fu) == 15u) {
            uint8_t b = 0;
            do {
                if (ip >= src_len) return false;
                b = src[ip++];
                if (match_len > dst_len - op) return false;
                match_len += b;
            } while (b == 255u);
        }
        if (match_len > dst_len - op) return false;
        size_t ref = op - offset;
        if (offset >= match_len) {
            std::memcpy(dst + op, dst + ref, match_len);
            op += match_len;
        } else {
            for (size_t k = 0; k < match_len; ++k) {
                dst[op++] = dst[ref++];
            }
        }
    }
    return op == dst_len;
}

} // namespace

std::shared_ptr<const NupArchive::Lz4BlockTable> NupArchive::LoadLz4BlockTable(
    uint32_t file_idx, const FileNode& fn) const {
    pthread_mutex_lock(&cache_mtx_);
    auto it = lz4b_tables_.find(file_idx);
    if (it != lz4b_tables_.end()) {
        auto tbl = it->second;
        pthread_mutex_unlock(&cache_mtx_);
        return tbl;
    }
    pthread_mutex_unlock(&cache_mtx_);

    if (fn.size == 0u || fn.extent_size < 24u) return nullptr;
    uint8_t hdr[16]{};
    if (PreadExact(fd_, fn.extent_offset, hdr, sizeof(hdr)) != sizeof(hdr)) return nullptr;
    if (std::memcmp(hdr, "LZ4B", 4) != 0) return nullptr;
    uint32_t block_shift = 0, block_count = 0, reserved = 0;
    std::memcpy(&block_shift, hdr + 4, 4);
    std::memcpy(&block_count, hdr + 8, 4);
    std::memcpy(&reserved, hdr + 12, 4);
    if (block_shift < 12u || block_shift > 24u || block_count == 0u || reserved != 0u) return nullptr;
    const uint64_t block_size = 1ull << block_shift;
    const uint64_t expected_blocks = (fn.size + block_size - 1ull) >> block_shift;
    if (expected_blocks != block_count) return nullptr;
    const uint64_t table_bytes = static_cast<uint64_t>(block_count + 1u) * sizeof(uint64_t);
    if (16ull + table_bytes > fn.extent_size) return nullptr;

    auto tbl = std::make_shared<Lz4BlockTable>();
    tbl->block_shift = block_shift;
    tbl->block_size = static_cast<uint32_t>(block_size);
    tbl->offsets.resize(static_cast<size_t>(block_count) + 1u);
    if (PreadExact(fd_, fn.extent_offset + 16ull, reinterpret_cast<uint8_t*>(tbl->offsets.data()),
                   static_cast<size_t>(table_bytes)) != static_cast<size_t>(table_bytes)) {
        return nullptr;
    }
    if (tbl->offsets[0] != 16ull + table_bytes || tbl->offsets[block_count] > fn.extent_size) {
        return nullptr;
    }
    for (uint32_t bi = 0; bi < block_count; ++bi) {
        const uint64_t o0 = tbl->offsets[bi];
        const uint64_t o1 = tbl->offsets[bi + 1u];
        const uint64_t raw_len =
            (bi + 1u < block_count) ? block_size : (fn.size - static_cast<uint64_t>(bi) * block_size);
        if (o1 < o0 || o1 - o0 > raw_len) return nullptr;
    }

    pthread_mutex_lock(&cache_mtx_);
    auto& slot = lz4b_tables_[file_idx];
    if (!slot) slot = tbl;
    auto res = slot;
    pthread_mutex_unlock(&cache_mtx_);
    return res;
}

size_t NupArchive::ReadLz4BlockRange(uint32_t file_idx, const FileNode& fn, uint64_t offset,
                                     uint8_t* dst, size_t size) const {
    if (size == 0u || offset >= fn.size) return 0u;
    const size_t take = static_cast<size_t>(std::min<uint64_t>(size, fn.size - offset));
    auto tbl = LoadLz4BlockTable(file_idx, fn);
    if (!tbl) return 0u;

    const uint32_t shift = tbl->block_shift;
    const uint64_t bsize = tbl->block_size;
    const uint32_t bcnt = static_cast<uint32_t>(tbl->offsets.size() - 1u);
    const uint32_t first_b = static_cast<uint32_t>(offset >> shift);
    const uint32_t last_b = static_cast<uint32_t>((offset + take - 1ull) >> shift);
    if (last_b >= bcnt) return 0u;

    const auto make_key = [file_idx](uint32_t b) -> uint64_t {
        return (static_cast<uint64_t>(file_idx) << 32) | static_cast<uint64_t>(b);
    };
    const auto lookup_cached = [&](uint32_t b) -> std::shared_ptr<const std::vector<uint8_t>> {
        const uint64_t key = make_key(b);
        pthread_mutex_lock(&lz4b_mtx_);
        auto it = lz4b_map_.find(key);
        if (it != lz4b_map_.end()) {
            lz4b_lru_.splice(lz4b_lru_.begin(), lz4b_lru_, it->second);
            auto data = it->second->data;
            pthread_mutex_unlock(&lz4b_mtx_);
            lz4b_cache_hits_.fetch_add(1u, std::memory_order_relaxed);
            return data;
        }
        pthread_mutex_unlock(&lz4b_mtx_);
        return nullptr;
    };
    const auto insert_cached = [&](uint32_t b, std::shared_ptr<const std::vector<uint8_t>> data) {
        if (!data || data->size() > kLz4BlockCacheMaxBlock) return;
        const uint64_t key = make_key(b);
        pthread_mutex_lock(&lz4b_mtx_);
        auto it = lz4b_map_.find(key);
        if (it != lz4b_map_.end()) {
            lz4b_lru_.splice(lz4b_lru_.begin(), lz4b_lru_, it->second);
            pthread_mutex_unlock(&lz4b_mtx_);
            return;
        }
        const size_t blk_bytes = data->size();
        lz4b_lru_.push_front(Lz4BlockCacheEntry{key, std::move(data)});
        lz4b_map_[key] = lz4b_lru_.begin();
        lz4b_bytes_ += blk_bytes;
        while (lz4b_bytes_ > kLz4BlockCacheCap && lz4b_lru_.size() > 1u) {
            const auto& victim = lz4b_lru_.back();
            lz4b_bytes_ -= victim.data ? victim.data->size() : 0u;
            lz4b_map_.erase(victim.key);
            lz4b_lru_.pop_back();
        }
        pthread_mutex_unlock(&lz4b_mtx_);
    };

    // Bypass LRU population for giant contiguous multi-MiB streaming reads so
    // they do not evict hot small-asset blocks.
    const bool large_stream = (last_b - first_b) >= 64u;

    std::vector<uint8_t> comp_buf;
    size_t done = 0u;
    uint32_t bi = first_b;
    while (bi <= last_b) {
        if (auto cached = lookup_cached(bi)) {
            const uint64_t blk_file_off = static_cast<uint64_t>(bi) << shift;
            const size_t raw_len = static_cast<size_t>(
                (bi + 1u < bcnt) ? bsize : (fn.size - blk_file_off));
            const size_t sub_off = (bi == first_b) ? static_cast<size_t>(offset - blk_file_off) : 0u;
            const size_t sub_len = std::min<size_t>(raw_len - sub_off, take - done);
            if (cached->size() >= sub_off + sub_len) {
                std::memcpy(dst + done, cached->data() + sub_off, sub_len);
                done += sub_len;
                ++bi;
                continue;
            }
        }

        // Batch contiguous uncached compressed blocks up to 4 MiB per pread.
        constexpr uint64_t kMaxBatchComp = 4ull * 1024ull * 1024ull;
        const uint64_t batch_start = tbl->offsets[bi];
        uint32_t batch_end = bi;
        while (batch_end < last_b && (tbl->offsets[batch_end + 2u] - batch_start) <= kMaxBatchComp) {
            // Stop the batch before a block that is already cached in RAM.
            pthread_mutex_lock(&lz4b_mtx_);
            const bool next_cached = lz4b_map_.find(make_key(batch_end + 1u)) != lz4b_map_.end();
            pthread_mutex_unlock(&lz4b_mtx_);
            if (next_cached) break;
            ++batch_end;
        }
        const uint64_t batch_bytes = tbl->offsets[batch_end + 1u] - batch_start;
        comp_buf.resize(static_cast<size_t>(batch_bytes));
        if (batch_bytes > 0u &&
            PreadExact(fd_, fn.extent_offset + batch_start, comp_buf.data(), comp_buf.size()) != comp_buf.size()) {
            return 0u;
        }
        for (uint32_t b = bi; b <= batch_end; ++b) {
            const uint64_t blk_file_off = static_cast<uint64_t>(b) << shift;
            const size_t raw_len = static_cast<size_t>(
                (b + 1u < bcnt) ? bsize : (fn.size - blk_file_off));
            const size_t comp_off = static_cast<size_t>(tbl->offsets[b] - batch_start);
            const size_t comp_len = static_cast<size_t>(tbl->offsets[b + 1u] - tbl->offsets[b]);
            const size_t sub_off = (b == first_b) ? static_cast<size_t>(offset - blk_file_off) : 0u;
            const size_t sub_len = std::min<size_t>(raw_len - sub_off, take - done);

            const bool should_cache = !large_stream && raw_len <= kLz4BlockCacheMaxBlock &&
                                      (sub_len < raw_len || (last_b - first_b) < 16u);
            if (!should_cache) {
                if (comp_len == raw_len) {
                    std::memcpy(dst + done, comp_buf.data() + comp_off + sub_off, sub_len);
                } else if (sub_off == 0u && sub_len == raw_len) {
                    if (!DecompressLz4BlockSafe(comp_buf.data() + comp_off, comp_len, dst + done, raw_len)) {
                        return 0u;
                    }
                } else {
                    std::vector<uint8_t> dec_scratch(raw_len);
                    if (!DecompressLz4BlockSafe(comp_buf.data() + comp_off, comp_len, dec_scratch.data(), raw_len)) {
                        return 0u;
                    }
                    std::memcpy(dst + done, dec_scratch.data() + sub_off, sub_len);
                }
            } else {
                auto blk = std::make_shared<std::vector<uint8_t>>(raw_len);
                if (comp_len == raw_len) {
                    std::memcpy(blk->data(), comp_buf.data() + comp_off, raw_len);
                } else if (!DecompressLz4BlockSafe(comp_buf.data() + comp_off, comp_len, blk->data(), raw_len)) {
                    return 0u;
                }
                std::memcpy(dst + done, blk->data() + sub_off, sub_len);
                insert_cached(b, std::move(blk));
            }
            done += sub_len;
        }
        bi = batch_end + 1u;
    }
    return done;
}

bool NupArchive::ReadFileAll(uint32_t file_idx, std::vector<uint8_t>& out) const {
    out.clear();
    if (fd_ < 0 || file_idx >= files_.size()) return false;
    const FileNode& fn = files_[file_idx];
    if (fn.size == 0) return true;
    if (fn.size > kMaxInMemoryFileSize || fn.size > SIZE_MAX) {
        platform::Log("nup: ReadFileAll size %llu exceeds in-memory cap",
                      static_cast<unsigned long long>(fn.size));
        return false;
    }
    if (fn.codec == kCodecRaw) {
        out.resize(static_cast<size_t>(fn.size));
        if (PreadExact(fd_, fn.extent_offset, out.data(), out.size()) != out.size()) {
            out.clear();
            return false;
        }
        return true;
    }
    if (fn.codec == kCodecLz4Block) {
        out.resize(static_cast<size_t>(fn.size));
        if (ReadLz4BlockRange(file_idx, fn, 0ull, out.data(), out.size()) != out.size()) {
            out.clear();
            return false;
        }
        return true;
    }
    return DecompressZstdToVector(fn, out);
}

size_t NupArchive::ReadFromSpill(const SpillEntry& entry, uint64_t offset, uint8_t* dst, size_t size) const {
    if (entry.zidx) {
        return entry.zidx->ReadRange(offset, dst, size);
    }
    if (entry.fds.empty() || entry.shard_size == 0 || offset >= entry.size) return 0;
    const size_t want = static_cast<size_t>(std::min<uint64_t>(size, entry.size - offset));
    size_t got = 0;
    while (got < want) {
        const uint64_t pos = offset + got;
        const size_t sidx = static_cast<size_t>(pos / entry.shard_size);
        if (sidx >= entry.fds.size() || entry.fds[sidx] < 0) break;
        const uint64_t soff = pos - static_cast<uint64_t>(sidx) * entry.shard_size;
        const size_t chunk = static_cast<size_t>(
            std::min<uint64_t>(want - got, entry.shard_size - soff));
        const size_t n = PreadExact(entry.fds[sidx], soff, dst + got, chunk);
        got += n;
        if (n < chunk) break;
    }
    return got;
}

namespace {

struct SpillInRing {
    static constexpr size_t kSlots = 4u;
    static constexpr size_t kChunk = 4u * 1024u * 1024u;

    std::vector<uint8_t> slab;
    size_t lens[kSlots]{};
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t not_empty = PTHREAD_COND_INITIALIZER;
    pthread_cond_t not_full = PTHREAD_COND_INITIALIZER;
    size_t head = 0;
    size_t tail = 0;
    size_t count = 0;
    bool eof = false;
    bool aborted = false;

    SpillInRing() : slab(kSlots * kChunk) {
        InitPiMutex(&mtx);
        pthread_cond_init(&not_empty, nullptr);
        pthread_cond_init(&not_full, nullptr);
    }
    ~SpillInRing() {
        pthread_cond_destroy(&not_full);
        pthread_cond_destroy(&not_empty);
        pthread_mutex_destroy(&mtx);
    }
    uint8_t* SlotPtr(size_t idx) { return slab.data() + idx * kChunk; }

    bool AcquireWrite(size_t& out_slot) {
        pthread_mutex_lock(&mtx);
        while (count == kSlots && !aborted) {
            pthread_cond_wait(&not_full, &mtx);
        }
        if (aborted) {
            pthread_mutex_unlock(&mtx);
            return false;
        }
        out_slot = tail;
        pthread_mutex_unlock(&mtx);
        return true;
    }
    void CommitWrite(size_t len) {
        pthread_mutex_lock(&mtx);
        lens[tail] = len;
        tail = (tail + 1u) % kSlots;
        ++count;
        pthread_cond_signal(&not_empty);
        pthread_mutex_unlock(&mtx);
    }
    void FinishWrite() {
        pthread_mutex_lock(&mtx);
        eof = true;
        pthread_cond_broadcast(&not_empty);
        pthread_mutex_unlock(&mtx);
    }
    bool AcquireRead(size_t& out_slot, size_t& out_len) {
        pthread_mutex_lock(&mtx);
        while (count == 0u && !eof && !aborted) {
            pthread_cond_wait(&not_empty, &mtx);
        }
        if (aborted || count == 0u) {
            pthread_mutex_unlock(&mtx);
            return false;
        }
        out_slot = head;
        out_len = lens[head];
        pthread_mutex_unlock(&mtx);
        return true;
    }
    void ReleaseRead() {
        pthread_mutex_lock(&mtx);
        head = (head + 1u) % kSlots;
        --count;
        pthread_cond_signal(&not_full);
        pthread_mutex_unlock(&mtx);
    }
    void Abort() {
        pthread_mutex_lock(&mtx);
        aborted = true;
        pthread_cond_broadcast(&not_empty);
        pthread_cond_broadcast(&not_full);
        pthread_mutex_unlock(&mtx);
    }
};

struct SpillOutRing {
    static constexpr size_t kSlots = 16u;
    static constexpr size_t kChunk = 2u * 1024u * 1024u; // Evenly divides kSpillShardSize (512 MiB)

    struct Meta {
        uint32_t shard_idx = 0;
        size_t len = 0;
        bool shard_end = false;
    };

    std::vector<uint8_t> slab;
    Meta meta[kSlots]{};
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t not_empty = PTHREAD_COND_INITIALIZER;
    pthread_cond_t not_full = PTHREAD_COND_INITIALIZER;
    size_t head = 0;
    size_t tail = 0;
    size_t count = 0;
    bool eof = false;
    bool aborted = false;

    SpillOutRing() : slab(kSlots * kChunk) {
        InitPiMutex(&mtx);
        pthread_cond_init(&not_empty, nullptr);
        pthread_cond_init(&not_full, nullptr);
    }
    ~SpillOutRing() {
        pthread_cond_destroy(&not_full);
        pthread_cond_destroy(&not_empty);
        pthread_mutex_destroy(&mtx);
    }
    uint8_t* SlotPtr(size_t idx) { return slab.data() + idx * kChunk; }

    bool AcquireWrite(size_t& out_slot) {
        pthread_mutex_lock(&mtx);
        while (count == kSlots && !aborted) {
            pthread_cond_wait(&not_full, &mtx);
        }
        if (aborted) {
            pthread_mutex_unlock(&mtx);
            return false;
        }
        out_slot = tail;
        pthread_mutex_unlock(&mtx);
        return true;
    }
    void CommitWrite(uint32_t shard_idx, size_t len, bool shard_end) {
        pthread_mutex_lock(&mtx);
        meta[tail] = {shard_idx, len, shard_end};
        tail = (tail + 1u) % kSlots;
        ++count;
        pthread_cond_signal(&not_empty);
        pthread_mutex_unlock(&mtx);
    }
    void FinishWrite() {
        pthread_mutex_lock(&mtx);
        eof = true;
        pthread_cond_broadcast(&not_empty);
        pthread_mutex_unlock(&mtx);
    }
    bool AcquireRead(size_t& out_slot, Meta& out_meta) {
        pthread_mutex_lock(&mtx);
        while (count == 0u && !eof && !aborted) {
            pthread_cond_wait(&not_empty, &mtx);
        }
        if (aborted || count == 0u) {
            pthread_mutex_unlock(&mtx);
            return false;
        }
        out_slot = head;
        out_meta = meta[head];
        pthread_mutex_unlock(&mtx);
        return true;
    }
    void ReleaseRead() {
        pthread_mutex_lock(&mtx);
        head = (head + 1u) % kSlots;
        --count;
        pthread_cond_signal(&not_full);
        pthread_mutex_unlock(&mtx);
    }
    void Abort() {
        pthread_mutex_lock(&mtx);
        aborted = true;
        pthread_cond_broadcast(&not_empty);
        pthread_cond_broadcast(&not_full);
        pthread_mutex_unlock(&mtx);
    }
};

} // namespace

bool NupArchive::EnsureSpillEntry(uint32_t file_idx, const FileNode& fn, SpillEntry& out_entry,
                                  std::atomic<uint64_t>* shared_done_bytes,
                                  uint64_t zidx_budget_bytes) const {
    static_assert((kSpillShardSize % SpillOutRing::kChunk) == 0u);
    if (fn.size == 0u || fn.size > kMaxSpillFileSize || fn.size > UINT64_MAX - kSpillShardSize) {
        platform::Log("nup: FAIL | spill size %llu out of bounds", static_cast<unsigned long long>(fn.size));
        return false;
    }
    const uint64_t spill_budget =
        (file_size_ > (UINT64_MAX - kSpillBudgetFloor) / kSpillBudgetRatio)
            ? UINT64_MAX
            : (file_size_ * kSpillBudgetRatio + kSpillBudgetFloor);

    pthread_mutex_lock(&spill_mtx_);
    for (;;) {
        auto it = spills_.find(file_idx);
        if (it != spills_.end() && (!it->second.fds.empty() || it->second.zidx)) {
            out_entry = it->second;
            pthread_mutex_unlock(&spill_mtx_);
            if (shared_done_bytes) shared_done_bytes->fetch_add(fn.size, std::memory_order_relaxed);
            return true;
        }
        if (spilling_.find(file_idx) == spilling_.end()) {
            if (fn.size > spill_budget || spill_bytes_reserved_ > spill_budget - fn.size) {
                pthread_mutex_unlock(&spill_mtx_);
                platform::Log("nup: FAIL | spill budget exceeded (req=%llu used=%llu cap=%llu)",
                              static_cast<unsigned long long>(fn.size),
                              static_cast<unsigned long long>(spill_bytes_reserved_),
                              static_cast<unsigned long long>(spill_budget));
                return false;
            }
            spill_bytes_reserved_ += fn.size;
            spilling_.insert(file_idx);
            break;
        }
        pthread_cond_wait(&spill_cv_, &spill_mtx_);
    }
    pthread_mutex_unlock(&spill_mtx_);

    auto release_claim = [&](bool ok_res, SpillEntry&& entry) -> bool {
        pthread_mutex_lock(&spill_mtx_);
        if (ok_res) {
            spills_[file_idx] = entry;
            out_entry = entry;
        } else if (spill_bytes_reserved_ >= fn.size) {
            spill_bytes_reserved_ -= fn.size;
        }
        spilling_.erase(file_idx);
        pthread_cond_broadcast(&spill_cv_);
        pthread_mutex_unlock(&spill_mtx_);
        return ok_res;
    };

    ::mkdir(spill_dir_.c_str(), 0777);

    const uint32_t num_shards = static_cast<uint32_t>(
        std::max<uint64_t>(1ull, (fn.size + kSpillShardSize - 1ull) / kSpillShardSize));
    auto shard_expected_size = [&](uint32_t si) -> uint64_t {
        const uint64_t start = static_cast<uint64_t>(si) * kSpillShardSize;
        return std::min<uint64_t>(kSpillShardSize, fn.size - start);
    };
    auto format_shard_path = [&](uint32_t si, char* buf, size_t cap) {
        if (num_shards == 1u) {
            std::snprintf(buf, cap, "%s/nup_%016llX_%u_%llu.bin",
                          spill_dir_.c_str(),
                          static_cast<unsigned long long>(selected_.program_id),
                          file_idx, static_cast<unsigned long long>(fn.size));
        } else {
            std::snprintf(buf, cap, "%s/nup_%016llX_%u_%llu.s%02u",
                          spill_dir_.c_str(),
                          static_cast<unsigned long long>(selected_.program_id),
                          file_idx, static_cast<unsigned long long>(fn.size), si);
        }
    };

    const std::string fn_name(FileName(fn));

    // Fast reuse: check legacy single .bin file first if num_shards > 1, then all shards.
    if (num_shards > 1u) {
        char legacy_path[512];
        std::snprintf(legacy_path, sizeof(legacy_path), "%s/nup_%016llX_%u_%llu.bin",
                      spill_dir_.c_str(),
                      static_cast<unsigned long long>(selected_.program_id),
                      file_idx, static_cast<unsigned long long>(fn.size));
        struct stat st{};
        if (::stat(legacy_path, &st) == 0 && static_cast<uint64_t>(st.st_size) == fn.size) {
            const int rfd = ::open(legacy_path, O_RDONLY);
            if (rfd >= 0) {
                platform::Log("nup: reused cached large zstd member %s (%.1f MiB)",
                              fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0));
                if (shared_done_bytes) shared_done_bytes->fetch_add(fn.size, std::memory_order_relaxed);
                return release_claim(true, SpillEntry{{rfd}, {std::string(legacy_path)}, nullptr, fn.size, fn.size});
            }
        }
    }

    auto try_open_all_shards = [&](SpillEntry& dst) -> bool {
        std::vector<int> fds;
        std::vector<std::string> paths;
        fds.reserve(num_shards);
        paths.reserve(num_shards);
        for (uint32_t si = 0; si < num_shards; ++si) {
            char spath[512];
            format_shard_path(si, spath, sizeof(spath));
            struct stat st{};
            if (::stat(spath, &st) != 0 || static_cast<uint64_t>(st.st_size) != shard_expected_size(si)) {
                for (int fd : fds) ::close(fd);
                return false;
            }
            const int rfd = ::open(spath, O_RDONLY);
            if (rfd < 0) {
                for (int fd : fds) ::close(fd);
                return false;
            }
            fds.push_back(rfd);
            paths.emplace_back(spath);
        }
        dst = SpillEntry{std::move(fds), std::move(paths), nullptr, fn.size, (num_shards == 1u) ? fn.size : kSpillShardSize};
        return true;
    };

    {
        SpillEntry reused{};
        if (try_open_all_shards(reused)) {
            platform::Log("nup: reused cached large zstd member %s (%.1f MiB, %u shard%s)",
                          fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0),
                          num_shards, num_shards == 1u ? "" : "s");
            if (shared_done_bytes) shared_done_bytes->fetch_add(fn.size, std::memory_order_relaxed);
            return release_claim(true, std::move(reused));
        }
    }

    // Fast path for large (>= 32 MiB) zstd streams: compact seekable checkpoint index (.zidx).
    // Cuts SSD writes by 10x-25x (staying inside PS5's fast write burst and avoiding the ~2 MB/s
    // sustained write throttle) while decompressing/indexing at full Zen 2 CPU speed.
    char zidx_path[512]{};
    std::snprintf(zidx_path, sizeof(zidx_path), "%s/nup_%016llX_%u_%llu.zidx",
                  spill_dir_.c_str(),
                  static_cast<unsigned long long>(selected_.program_id),
                  file_idx, static_cast<unsigned long long>(fn.size));
    {
        auto zidx = std::make_shared<ZstdSeekIndex>();
        if (zidx->OpenExisting(zidx_path, fd_, fn.extent_offset, fn.extent_size, fn.size)) {
            platform::Log("nup: reused zidx %s (%.1f MiB, %zu checkpoints)",
                          fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0),
                          zidx->CheckpointCount());
            if (shared_done_bytes) shared_done_bytes->fetch_add(fn.size, std::memory_order_relaxed);
            return release_claim(true, SpillEntry{{}, {}, std::move(zidx), fn.size, fn.size});
        }
        if (ZstdSeekIndex::ProbeIndexable(fd_, fn.extent_offset, fn.extent_size, fn.size)) {
            const uint64_t eff_budget =
                (zidx_budget_bytes > 0u) ? zidx_budget_bytes : ZstdSeekIndex::kDefaultTargetIndexBytes;
            if (ram_zidx_bytes_.load(std::memory_order_relaxed) < ZstdSeekIndex::kRamTitleTargetIndexBytes) {
                if (zidx->BuildInMemory(zidx_path, fn_name.c_str(), fd_, fn.extent_offset,
                                        fn.extent_size, fn.size, shared_done_bytes, 0u, eff_budget)) {
                    ram_zidx_bytes_.fetch_add(zidx->RamBytes(), std::memory_order_relaxed);
                    return release_claim(true, SpillEntry{{}, {}, std::move(zidx), fn.size, fn.size});
                }
            } else if (zidx->BuildAndOpen(zidx_path, fn_name.c_str(), fd_, fn.extent_offset,
                                          fn.extent_size, fn.size, shared_done_bytes, 0u, eff_budget)) {
                return release_claim(true, SpillEntry{{}, {}, std::move(zidx), fn.size, fn.size});
            }
        }
    }

    // Check which shards are already materialized on disk so resumed unpacks skip writing them
    // and fly through cached prefix shards in RAM at full zstd decode speed.
    std::vector<uint8_t> shard_cached(num_shards, 0u);
    uint32_t cached_shards = 0u;
    for (uint32_t si = 0; si < num_shards; ++si) {
        char spath[512];
        format_shard_path(si, spath, sizeof(spath));
        struct stat st{};
        if (::stat(spath, &st) == 0 && static_cast<uint64_t>(st.st_size) == shard_expected_size(si)) {
            shard_cached[si] = 1u;
            ++cached_shards;
        }
    }

    // Pipelined 3-stage buffered stream decompression:
    //   Reader thread (4 MiB pread + DONTNEED) -> Zstd decompressor -> Writer thread (2 MiB buffered
    //   write + 64 MiB periodic DONTNEED, NO O_DIRECT) so FreeBSD UFS2 write-behind clustering stays
    //   at full speed and never starves against concurrent buffered writers.
    const uint64_t t0 = platform::NowNs();

    ZSTD_DCtx* dctx = static_cast<ZSTD_DCtx*>(AcquireDctx());
    if (!dctx) {
        return release_claim(false, {});
    }

    SpillInRing in_ring;
    SpillOutRing out_ring;
    std::atomic<bool> io_failed{false};
    std::atomic<int> write_errno{0};

    platform::Log("nup: spill start %s (%.1f MiB, %u shard%s, cached=%u, mode=pipelined_buf)",
                  fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0),
                  num_shards, num_shards == 1u ? "" : "s", cached_shards);

    struct ReaderArgs {
        const NupArchive* self;
        uint64_t extent_offset;
        uint64_t extent_size;
        SpillInRing* in_ring;
        SpillOutRing* out_ring;
        std::atomic<bool>* failed;
    } reader_args{this, fn.extent_offset, fn.extent_size, &in_ring, &out_ring, &io_failed};

    auto reader_entry = [](void* arg) -> void* {
        auto* a = static_cast<ReaderArgs*>(arg);
        uint64_t in_done = 0;
        while (in_done < a->extent_size && !a->failed->load(std::memory_order_relaxed)) {
            size_t slot = 0;
            if (!a->in_ring->AcquireWrite(slot)) break;
            const size_t take = static_cast<size_t>(
                std::min<uint64_t>(SpillInRing::kChunk, a->extent_size - in_done));
            const size_t got = a->self->PreadExact(
                a->self->fd_, a->extent_offset + in_done, a->in_ring->SlotPtr(slot), take);
            if (got != take) {
                a->failed->store(true, std::memory_order_release);
                a->in_ring->Abort();
                a->out_ring->Abort();
                return nullptr;
            }
#if defined(POSIX_FADV_DONTNEED) && defined(MARIACHII_HOST_BUILD)
            (void)::posix_fadvise(a->self->fd_, static_cast<off_t>(a->extent_offset + in_done),
                                  static_cast<off_t>(take), POSIX_FADV_DONTNEED);
#endif
            in_done += take;
            a->in_ring->CommitWrite(take);
        }
        a->in_ring->FinishWrite();
        return nullptr;
    };

    struct WriterArgs {
        const NupArchive* self;
        uint32_t file_idx;
        uint64_t file_size;
        uint32_t num_shards;
        const std::string* fn_name;
        uint64_t t0;
        SpillInRing* in_ring;
        SpillOutRing* out_ring;
        std::atomic<bool>* failed;
        std::atomic<int>* write_errno;
        std::atomic<uint64_t>* shared_done_bytes;
    } writer_args{this, file_idx, fn.size, num_shards, &fn_name, t0,
                  &in_ring, &out_ring, &io_failed, &write_errno, shared_done_bytes};

    auto writer_entry = [](void* arg) -> void* {
        auto* a = static_cast<WriterArgs*>(arg);
        int wfd = -1;
        uint32_t open_shard = UINT32_MAX;
        uint64_t shard_written = 0;
#if defined(POSIX_FADV_DONTNEED) && defined(MARIACHII_HOST_BUILD)
        uint64_t shard_adv_pos = 0;
        constexpr uint64_t kAdvInterval = 64ull * 1024ull * 1024ull;
#endif
        uint64_t shard_t0 = platform::NowNs();
        char cur_final_path[512]{};
        char cur_part_path[540]{};

        auto format_path = [&](uint32_t si, char* buf, size_t cap) {
            if (a->num_shards == 1u) {
                std::snprintf(buf, cap, "%s/nup_%016llX_%u_%llu.bin",
                              a->self->spill_dir_.c_str(),
                              static_cast<unsigned long long>(a->self->selected_.program_id),
                              a->file_idx, static_cast<unsigned long long>(a->file_size));
            } else {
                std::snprintf(buf, cap, "%s/nup_%016llX_%u_%llu.s%02u",
                              a->self->spill_dir_.c_str(),
                              static_cast<unsigned long long>(a->self->selected_.program_id),
                              a->file_idx, static_cast<unsigned long long>(a->file_size), si);
            }
        };

        auto fail_writer = [&](int err) {
            a->write_errno->store(err, std::memory_order_relaxed);
            a->failed->store(true, std::memory_order_release);
            if (wfd >= 0) {
                ::close(wfd);
                wfd = -1;
                ::unlink(cur_part_path);
            }
            a->out_ring->Abort();
            a->in_ring->Abort();
        };

        size_t slot = 0;
        SpillOutRing::Meta meta{};
        while (a->out_ring->AcquireRead(slot, meta)) {
            if (meta.shard_idx != open_shard) {
                open_shard = meta.shard_idx;
                shard_written = 0;
#if defined(POSIX_FADV_DONTNEED) && defined(MARIACHII_HOST_BUILD)
                shard_adv_pos = 0;
#endif
                shard_t0 = platform::NowNs();
                format_path(open_shard, cur_final_path, sizeof(cur_final_path));
                std::snprintf(cur_part_path, sizeof(cur_part_path), "%s.part", cur_final_path);
                wfd = ::open(cur_part_path, O_WRONLY | O_CREAT | O_TRUNC, 0666);
                if (wfd < 0) {
                    const int err = errno;
                    platform::Log("nup: FAIL | spill open(%s) errno=%d", cur_part_path, err);
                    a->out_ring->ReleaseRead();
                    fail_writer(err);
                    return nullptr;
                }
            }

            const uint8_t* ptr = a->out_ring->SlotPtr(slot);
            size_t wr = 0;
            while (wr < meta.len) {
                const ssize_t w = ::write(wfd, ptr + wr, meta.len - wr);
                if (w > 0) {
                    wr += static_cast<size_t>(w);
                } else if (w < 0 && errno == EINTR) {
                    continue;
                } else {
                    const int err = errno;
                    a->out_ring->ReleaseRead();
                    fail_writer(err);
                    return nullptr;
                }
            }
            shard_written += meta.len;
            a->out_ring->ReleaseRead();

            if (a->shared_done_bytes) {
                a->shared_done_bytes->fetch_add(meta.len, std::memory_order_relaxed);
            }

#if defined(POSIX_FADV_DONTNEED) && defined(MARIACHII_HOST_BUILD)
            if (shard_written - shard_adv_pos >= kAdvInterval) {
                (void)::posix_fadvise(wfd, static_cast<off_t>(shard_adv_pos),
                                      static_cast<off_t>(shard_written - shard_adv_pos),
                                      POSIX_FADV_DONTNEED);
                shard_adv_pos = shard_written;
            }
#endif

            if (meta.shard_end) {
#if defined(POSIX_FADV_DONTNEED) && defined(MARIACHII_HOST_BUILD)
                if (shard_written > shard_adv_pos) {
                    (void)::posix_fadvise(wfd, static_cast<off_t>(shard_adv_pos),
                                          static_cast<off_t>(shard_written - shard_adv_pos),
                                          POSIX_FADV_DONTNEED);
                }
#endif
                ::close(wfd);
                wfd = -1;
                if (::rename(cur_part_path, cur_final_path) != 0) {
                    const int err = errno;
                    ::unlink(cur_part_path);
                    fail_writer(err);
                    return nullptr;
                }
                const uint64_t now = platform::NowNs();
                const uint64_t shard_end_byte =
                    static_cast<uint64_t>(open_shard) * kSpillShardSize + shard_written;
                const double ssec = static_cast<double>(now - shard_t0) / 1e9;
                const double smibs = (ssec > 0.005)
                                         ? (static_cast<double>(shard_written) / (1024.0 * 1024.0)) / ssec
                                         : 0.0;
                const double csec = static_cast<double>(now - a->t0) / 1e9;
                const double cmibs = (csec > 0.005)
                                         ? (static_cast<double>(shard_end_byte) / (1024.0 * 1024.0)) / csec
                                         : 0.0;
                platform::Log("nup: shard %s [%u/%u] %.1f/%.1f MiB (shard=%.1f MiB/s avg=%.1f MiB/s)",
                              a->fn_name->c_str(), open_shard + 1u, a->num_shards,
                              static_cast<double>(shard_end_byte) / (1024.0 * 1024.0),
                              static_cast<double>(a->file_size) / (1024.0 * 1024.0),
                              smibs, cmibs);
                open_shard = UINT32_MAX;
            }
        }

        if (wfd >= 0) {
            ::close(wfd);
            wfd = -1;
            ::unlink(cur_part_path);
        }
        return nullptr;
    };

    pthread_t reader_tid{};
    pthread_t writer_tid{};
    const bool reader_started = (pthread_create(&reader_tid, nullptr, reader_entry, &reader_args) == 0);
    const bool writer_started = reader_started &&
                                (pthread_create(&writer_tid, nullptr, writer_entry, &writer_args) == 0);
    if (!reader_started || !writer_started) {
        io_failed.store(true, std::memory_order_release);
        in_ring.Abort();
        out_ring.Abort();
        if (reader_started) pthread_join(reader_tid, nullptr);
        if (writer_started) pthread_join(writer_tid, nullptr);
        ReleaseDctx(dctx);
        return release_claim(false, {});
    }

    // Stage 2: Decompress directly into OutRing slots (or skip_buf for already-cached prefix shards).
    std::vector<uint8_t> skip_buf;
    if (cached_shards > 0u) skip_buf.resize(SpillOutRing::kChunk);

    uint64_t out_done = 0;
    size_t last_res = 1;
    bool ok = true;

    bool have_out_slot = false;
    size_t cur_out_slot = 0;
    uint32_t cur_shard = 0;
    bool cur_skip = (shard_cached[0] != 0u);
    size_t cur_chunk_cap = static_cast<size_t>(std::min<uint64_t>(SpillOutRing::kChunk, fn.size));
    size_t cur_chunk_pos = 0;

    auto ensure_out_buf = [&]() -> uint8_t* {
        if (cur_skip) return skip_buf.data();
        if (!have_out_slot) {
            if (!out_ring.AcquireWrite(cur_out_slot)) return nullptr;
            have_out_slot = true;
        }
        return out_ring.SlotPtr(cur_out_slot);
    };

    auto commit_chunk = [&]() {
        const uint64_t chunk_end = out_done + cur_chunk_pos;
        const uint64_t shard_end_byte =
            static_cast<uint64_t>(cur_shard) * kSpillShardSize + shard_expected_size(cur_shard);
        const bool is_shard_end = (chunk_end == shard_end_byte);
        if (cur_skip) {
            if (shared_done_bytes) {
                shared_done_bytes->fetch_add(cur_chunk_pos, std::memory_order_relaxed);
            }
            if (is_shard_end) {
                platform::Log("nup: shard %s [%u/%u] %.1f/%.1f MiB (cached)",
                              fn_name.c_str(), cur_shard + 1u, num_shards,
                              static_cast<double>(chunk_end) / (1024.0 * 1024.0),
                              static_cast<double>(fn.size) / (1024.0 * 1024.0));
            }
        } else {
            out_ring.CommitWrite(cur_shard, cur_chunk_pos, is_shard_end);
            have_out_slot = false;
        }
        out_done = chunk_end;
        cur_chunk_pos = 0;
        if (out_done < fn.size) {
            cur_shard = static_cast<uint32_t>(out_done / kSpillShardSize);
            cur_skip = (shard_cached[cur_shard] != 0u);
            const uint64_t rem_in_shard =
                (static_cast<uint64_t>(cur_shard) * kSpillShardSize + shard_expected_size(cur_shard)) - out_done;
            cur_chunk_cap = static_cast<size_t>(std::min<uint64_t>(SpillOutRing::kChunk, rem_in_shard));
        }
    };

    size_t in_slot = 0;
    size_t in_len = 0;
    while (ok && !io_failed.load(std::memory_order_acquire) && in_ring.AcquireRead(in_slot, in_len)) {
        ZSTD_inBuffer zin{in_ring.SlotPtr(in_slot), in_len, 0};
        while (zin.pos < zin.size && ok) {
            if (out_done >= fn.size) {
                // Consume any trailing frame checksum/epilogue bytes cleanly.
                uint8_t dummy[16]{};
                ZSTD_outBuffer zout{dummy, sizeof(dummy), 0};
                const size_t before_in = zin.pos;
                last_res = ZSTD_decompressStream(dctx, &zout, &zin);
                if (ZSTD_isError(last_res) || zout.pos != 0u || zin.pos == before_in) {
                    ok = false;
                    break;
                }
                continue;
            }
            uint8_t* dst = ensure_out_buf();
            if (!dst) {
                ok = false;
                break;
            }
            ZSTD_outBuffer zout{dst, cur_chunk_cap, cur_chunk_pos};
            const size_t before_in = zin.pos;
            const size_t before_out = zout.pos;
            last_res = ZSTD_decompressStream(dctx, &zout, &zin);
            if (ZSTD_isError(last_res)) {
                platform::Log("nup: spill zstd err on %s: %s", fn_name.c_str(), ZSTD_getErrorName(last_res));
                ok = false;
                break;
            }
            cur_chunk_pos = zout.pos;
            if (cur_chunk_pos == cur_chunk_cap) {
                commit_chunk();
            } else if (zin.pos == before_in && cur_chunk_pos == before_out) {
                ok = false;
                break;
            }
        }
        in_ring.ReleaseRead();
    }
    if (ok && cur_chunk_pos > 0u) {
        commit_chunk();
    }

    if (!ok || io_failed.load(std::memory_order_acquire) || out_done != fn.size || last_res != 0u) {
        io_failed.store(true, std::memory_order_release);
        in_ring.Abort();
        out_ring.Abort();
    } else {
        out_ring.FinishWrite();
    }

    pthread_join(reader_tid, nullptr);
    pthread_join(writer_tid, nullptr);
    ReleaseDctx(dctx);

    if (!ok || io_failed.load(std::memory_order_acquire) || out_done != fn.size || last_res != 0u) {
        platform::Log("nup: FAIL | spill decode %s got=%llu exp=%llu errno=%d",
                      fn_name.c_str(), static_cast<unsigned long long>(out_done),
                      static_cast<unsigned long long>(fn.size), write_errno.load(std::memory_order_relaxed));
        return release_claim(false, {});
    }

    SpillEntry entry{};
    const bool opened = try_open_all_shards(entry);
    const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
    platform::Log("nup: cached large zstd member %s (%.1f MiB, %u shard%s) to SSD in %.1f ms (%.1f MiB/s)",
                  fn_name.c_str(), static_cast<double>(fn.size) / (1024.0 * 1024.0),
                  num_shards, num_shards == 1u ? "" : "s", ms,
                  (ms > 0.1) ? (static_cast<double>(fn.size) / (1024.0 * 1024.0)) / (ms / 1000.0) : 0.0);
    return release_claim(opened, std::move(entry));
}

bool NupArchive::PrewarmLargeZstd(SpillProgressFn cb, void* cb_user) const {
    if (!IsOpen()) return true;
    const uint32_t ndir_cnt = static_cast<uint32_t>(dirs_.size());
    std::vector<uint32_t> active_files;
    std::unordered_set<uint32_t> seen_files;

    auto collect_merged = [&](auto&& self, const std::vector<uint32_t>& layer_dirs) -> void {
        std::map<std::string_view, uint32_t> file_map;
        std::map<std::string_view, std::vector<uint32_t>> sub_map;
        for (uint32_t d : layer_dirs) {
            if (d == kNoDir || d >= ndir_cnt) continue;
            const auto& dn = dirs_[d];
            for (uint32_t i = 0; i < dn.child_count; ++i) {
                const uint32_t c = children_[dn.first_child + i];
                if (c >= ndir_cnt) {
                    const uint32_t fidx = c - ndir_cnt;
                    if (fidx < files_.size()) file_map[FileName(files_[fidx])] = fidx;
                } else {
                    sub_map[DirName(dirs_[c])].push_back(c);
                }
            }
        }
        for (const auto& kv : file_map) {
            if (seen_files.insert(kv.second).second) active_files.push_back(kv.second);
        }
        for (const auto& kv : sub_map) {
            self(self, kv.second);
        }
    };

    if (!selected_.romfs_layers.empty()) {
        collect_merged(collect_merged, selected_.romfs_layers);
    }
    for (const auto& pkg : packages_) {
        if (pkg.kind == kPkgAddon && pkg.romfs_dir != kNoDir) {
            collect_merged(collect_merged, {pkg.romfs_dir});
        }
    }

    // Pre-warm all large non-seekable zstd archives (> kSpillThreshold) in parallel at boot
    // so active loading/gameplay never stalls on synchronous on-demand .zidx builds or
    // /data write+rename stalls. Budget checkpoint writes across the entire title's large
    // zstd footprint so multi-hundred-archive titles stay well inside PS5 UFS's fast-write burst.
    uint64_t title_large_bytes = 0;
    for (uint32_t fidx : active_files) {
        const FileNode& fn = files_[fidx];
        if (fn.codec == kCodecZstd && fn.size > kPrewarmThreshold) {
            if (fn.size > kMaxSpillFileSize || fn.size > UINT64_MAX - kSpillShardSize ||
                title_large_bytes > UINT64_MAX - fn.size) {
                return false;
            }
            title_large_bytes += fn.size;
        }
    }

    std::vector<uint32_t> pending;
    std::unordered_set<uint64_t> seen_extents;
    uint64_t total_bytes = 0;
    for (uint32_t fidx : active_files) {
        const FileNode& fn = files_[fidx];
        if (fn.codec != kCodecZstd || fn.size <= kPrewarmThreshold) continue;
        // Deduplicate identical physical zstd extents so shared archives are not indexed twice in parallel.
        const uint64_t ext_key = fn.extent_offset ^ (fn.extent_size * 0x9E3779B97F4A7C15ull) ^ (fn.size * 0xBF58476D1CE4E5B9ull);
        if (!seen_extents.insert(ext_key).second) continue;

        char zidx_path[512]{};
        std::snprintf(zidx_path, sizeof(zidx_path), "%s/nup_%016llX_%u_%llu.zidx",
                      spill_dir_.c_str(),
                      static_cast<unsigned long long>(selected_.program_id),
                      fidx, static_cast<unsigned long long>(fn.size));
        struct stat zst{};
        if (::stat(zidx_path, &zst) == 0 && zst.st_size >= 64) {
            SpillEntry dummy{};
            if (EnsureSpillEntry(fidx, fn, dummy)) continue;
        }

        const uint32_t num_shards = static_cast<uint32_t>(
            std::max<uint64_t>(1ull, (fn.size + kSpillShardSize - 1ull) / kSpillShardSize));
        bool all_shards_cached = true;
        for (uint32_t si = 0; si < num_shards; ++si) {
            char spath[512];
            if (num_shards == 1u) {
                std::snprintf(spath, sizeof(spath), "%s/nup_%016llX_%u_%llu.bin",
                              spill_dir_.c_str(),
                              static_cast<unsigned long long>(selected_.program_id),
                              fidx, static_cast<unsigned long long>(fn.size));
            } else {
                std::snprintf(spath, sizeof(spath), "%s/nup_%016llX_%u_%llu.s%02u",
                              spill_dir_.c_str(),
                              static_cast<unsigned long long>(selected_.program_id),
                              fidx, static_cast<unsigned long long>(fn.size), si);
            }
            const uint64_t start = static_cast<uint64_t>(si) * kSpillShardSize;
            const uint64_t exp_sz = std::min<uint64_t>(kSpillShardSize, fn.size - start);
            struct stat st{};
            if (::stat(spath, &st) != 0 || static_cast<uint64_t>(st.st_size) != exp_sz) {
                all_shards_cached = false;
                break;
            }
        }
        if (all_shards_cached) {
            SpillEntry dummy{};
            (void)EnsureSpillEntry(fidx, fn, dummy);
            continue;
        }
        pending.push_back(fidx);
        total_bytes += fn.size;
    }

    if (pending.empty() || total_bytes == 0) return true;

    // Start largest archives first so concurrent file workers overlap maximally.
    std::sort(pending.begin(), pending.end(), [&](uint32_t a, uint32_t b) {
        return files_[a].size > files_[b].size;
    });

    ::mkdir(spill_dir_.c_str(), 0777);
    const size_t num_workers = std::min<size_t>(4u, pending.size());
    struct statvfs vfs{};
    if (::statvfs(spill_dir_.c_str(), &vfs) == 0) {
        const double free_gib = static_cast<double>(vfs.f_bavail) * static_cast<double>(vfs.f_frsize) /
                                (1024.0 * 1024.0 * 1024.0);
        const double total_gib = static_cast<double>(vfs.f_blocks) * static_cast<double>(vfs.f_frsize) /
                                 (1024.0 * 1024.0 * 1024.0);
        platform::Log("nup: pre-warming %zu large zstd RomFS archive(s) (%.1f MiB total, %zu worker%s) | %s free=%.2f/%.2f GiB",
                      pending.size(), static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                      num_workers, num_workers == 1u ? "" : "s",
                      spill_dir_.c_str(), free_gib, total_gib);
    } else {
        platform::Log("nup: pre-warming %zu large zstd RomFS archive(s) (%.1f MiB total, %zu worker%s) to SSD cache",
                      pending.size(), static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                      num_workers, num_workers == 1u ? "" : "s");
    }

    auto compute_file_budget = [&](uint64_t file_size) -> uint64_t {
        if (title_large_bytes == 0u) return ZstdSeekIndex::kDefaultTargetIndexBytes;
        const unsigned __int128 scaled =
            (static_cast<unsigned __int128>(ZstdSeekIndex::kRamTitleTargetIndexBytes) * file_size) /
            title_large_bytes;
        const uint64_t share = (scaled == 0u) ? 1ull : static_cast<uint64_t>(scaled);
        return std::min<uint64_t>(ZstdSeekIndex::kDefaultTargetIndexBytes, share);
    };

    if (!cb && num_workers == 1u) {
        SpillEntry entry{};
        const FileNode& fn0 = files_[pending[0]];
        return EnsureSpillEntry(pending[0], fn0, entry, nullptr, compute_file_budget(fn0.size));
    }

    struct PrewarmCtx {
        const NupArchive* self;
        const std::vector<uint32_t>* pending;
        uint64_t title_large_bytes;
        std::atomic<size_t> next_idx{0};
        std::atomic<uint64_t> done_bytes{0};
        std::atomic<size_t> active_workers{0};
        std::atomic<bool> all_ok{true};
    } ctx{this, &pending, title_large_bytes};
    ctx.active_workers.store(num_workers, std::memory_order_release);

    auto worker_fn = [](void* arg) -> void* {
        auto* c = static_cast<PrewarmCtx*>(arg);
        for (;;) {
            if (!c->all_ok.load(std::memory_order_acquire)) break;
            const size_t idx = c->next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= c->pending->size()) break;
            const uint32_t fidx = (*c->pending)[idx];
            const FileNode& fn = c->self->files_[fidx];
            uint64_t budget = ZstdSeekIndex::kDefaultTargetIndexBytes;
            if (c->title_large_bytes > 0u) {
                const unsigned __int128 scaled =
                    (static_cast<unsigned __int128>(ZstdSeekIndex::kRamTitleTargetIndexBytes) * fn.size) /
                    c->title_large_bytes;
                const uint64_t share = (scaled == 0u) ? 1ull : static_cast<uint64_t>(scaled);
                budget = std::min<uint64_t>(ZstdSeekIndex::kDefaultTargetIndexBytes, share);
            }
            SpillEntry entry{};
            if (!c->self->EnsureSpillEntry(fidx, fn, entry, &c->done_bytes, budget)) {
                c->all_ok.store(false, std::memory_order_release);
                break;
            }
        }
        c->active_workers.fetch_sub(1u, std::memory_order_release);
        return nullptr;
    };

    std::vector<pthread_t> tids;
    tids.reserve(num_workers);
    for (size_t i = 0; i < num_workers; ++i) {
        pthread_t tid{};
        if (pthread_create(&tid, nullptr, worker_fn, &ctx) == 0) {
            tids.push_back(tid);
        } else {
            ctx.active_workers.fetch_sub(1u, std::memory_order_release);
            ctx.all_ok.store(false, std::memory_order_release);
        }
    }

    // Drive smooth ~30 Hz UI progress on the main thread with zero GPU/VSync blocking on I/O workers,
    // computing live instantaneous throughput over a 2.5-second sliding window.
    const uint64_t t_all = platform::NowNs();
    const std::string primary_name(FileName(files_[pending[0]]));
    if (cb) {
        struct RateSample {
            uint64_t ns = 0;
            uint64_t bytes = 0;
        };
        constexpr size_t kHistCap = 128u;
        RateSample hist[kHistCap]{};
        size_t hist_count = 0;
        hist[hist_count++] = {t_all, 0ull};

        cb(cb_user, 0ull, total_bytes, 0.0, primary_name.c_str());
        while (ctx.active_workers.load(std::memory_order_acquire) > 0u) {
            ::usleep(33000);
            const uint64_t now = platform::NowNs();
            const uint64_t cur = std::min<uint64_t>(ctx.done_bytes.load(std::memory_order_relaxed), total_bytes);
            hist[hist_count % kHistCap] = {now, cur};
            ++hist_count;

            // Find oldest sample within the last 2.5 seconds for responsive live MB/s.
            constexpr uint64_t kWinNs = 2'500'000'000ull;
            const size_t avail = std::min<size_t>(hist_count, kHistCap);
            const size_t oldest = (hist_count > kHistCap) ? (hist_count - kHistCap) : 0u;
            RateSample ref = hist[oldest % kHistCap];
            for (size_t k = 0; k < avail; ++k) {
                const RateSample& s = hist[(oldest + k) % kHistCap];
                if (now >= s.ns && now - s.ns <= kWinNs) {
                    ref = s;
                    break;
                }
            }
            const double dt = static_cast<double>(now - ref.ns) / 1e9;
            const double rate = (dt > 0.10 && cur >= ref.bytes)
                                    ? (static_cast<double>(cur - ref.bytes) / (1024.0 * 1024.0)) / dt
                                    : 0.0;
            cb(cb_user, cur, total_bytes, rate, primary_name.c_str());
        }
    }

    for (pthread_t tid : tids) {
        pthread_join(tid, nullptr);
    }

    const bool ok = ctx.all_ok.load(std::memory_order_acquire);
    if (cb && ok) {
        const double total_sec = static_cast<double>(platform::NowNs() - t_all) / 1e9;
        const double avg_rate = (total_sec > 0.05)
                                    ? (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) / total_sec
                                    : 0.0;
        cb(cb_user, total_bytes, total_bytes, avg_rate, primary_name.c_str());
    }
    return ok;
}

size_t NupArchive::ReadFileRange(uint32_t file_idx, uint64_t offset, uint8_t* dst, size_t size) const {
    if (fd_ < 0 || !dst || size == 0 || file_idx >= files_.size()) return 0;
    const FileNode& fn = files_[file_idx];
    if (offset >= fn.size) return 0;
    const size_t take = static_cast<size_t>(std::min<uint64_t>(size, fn.size - offset));

    // Fast path (78%+ of files): lock-free pread directly from the open NUP file!
    if (fn.codec == kCodecRaw) {
        return PreadExact(fd_, fn.extent_offset + offset, dst, take);
    }
    // Seekable LZ4B blocks: O(1) random access directly from NUP with zero SSD spilling!
    if (fn.codec == kCodecLz4Block) {
        return ReadLz4BlockRange(file_idx, fn, offset, dst, take);
    }

    // Large zstd member (> 24 MiB): stream small prefix reads (<= 1 MiB, e.g. archive TOC scans at
    // boot) directly in memory and cache the decoded prefix in a bounded 8 MiB LRU so repeated
    // header/TOC reads never re-decompress from offset 0 or spill 100+ MiB archives to SSD!
    if (fn.size > kSpillThreshold) {
        constexpr uint64_t kMaxPrefixStream = 1024ull * 1024ull;
        if (offset + take <= kMaxPrefixStream) {
            SpillEntry existing{};
            pthread_mutex_lock(&spill_mtx_);
            auto sit = spills_.find(file_idx);
            if (sit != spills_.end() && (!sit->second.fds.empty() || sit->second.zidx)) existing = sit->second;
            pthread_mutex_unlock(&spill_mtx_);
            if (!existing.fds.empty() || existing.zidx) {
                return ReadFromSpill(existing, offset, dst, take);
            }
            const size_t need = static_cast<size_t>(offset + take);
            std::shared_ptr<const std::vector<uint8_t>> pfx_cached;
            pthread_mutex_lock(&cache_mtx_);
            for (;;) {
                if (auto pit = prefix_map_.find(file_idx); pit != prefix_map_.end()) {
                    if (pit->second->data && pit->second->data->size() >= need) {
                        prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, pit->second);
                        pfx_cached = pit->second->data;
                        break;
                    }
                }
                if (inflight_prefix_.find(file_idx) == inflight_prefix_.end()) {
                    inflight_prefix_.insert(file_idx);
                    break;
                }
                singleflight_waits_.fetch_add(1u, std::memory_order_relaxed);
                pthread_cond_wait(&cache_cv_, &cache_mtx_);
            }
            pthread_mutex_unlock(&cache_mtx_);
            if (pfx_cached) {
                std::memcpy(dst, pfx_cached->data() + offset, take);
                return take;
            }
            // Round prefix up to 256 KiB (capped at kMaxPrefixStream and fn.size) to absorb
            // sequential header/TOC reads in a single decompression pass.
            const size_t cache_need = static_cast<size_t>(std::min<uint64_t>(
                std::min<uint64_t>(kMaxPrefixStream, fn.size),
                std::max<uint64_t>(need, 256ull * 1024ull)));
            ZSTD_DCtx* dctx = static_cast<ZSTD_DCtx*>(AcquireDctx());
            bool pfx_ok = false;
            std::shared_ptr<std::vector<uint8_t>> out_buf;
            size_t out_pos = 0;
            if (dctx) {
                out_buf = std::make_shared<std::vector<uint8_t>>(cache_need);
                std::vector<uint8_t> in_buf(std::min<size_t>(1024u * 1024u, static_cast<size_t>(fn.extent_size)));
                uint64_t in_done = 0;
                bool ok = true;
                while (out_pos < cache_need && in_done < fn.extent_size && ok) {
                    const size_t rtake = static_cast<size_t>(
                        std::min<uint64_t>(in_buf.size(), fn.extent_size - in_done));
                    if (PreadExact(fd_, fn.extent_offset + in_done, in_buf.data(), rtake) != rtake) {
                        ok = false;
                        break;
                    }
                    in_done += rtake;
                    ZSTD_inBuffer zin{in_buf.data(), rtake, 0};
                    while (zin.pos < zin.size && out_pos < cache_need) {
                        ZSTD_outBuffer zout{out_buf->data(), cache_need, out_pos};
                        const size_t prev_in = zin.pos;
                        const size_t prev_out = zout.pos;
                        const size_t zr = ZSTD_decompressStream(dctx, &zout, &zin);
                        if (ZSTD_isError(zr)) {
                            ok = false;
                            break;
                        }
                        out_pos = zout.pos;
                        if (zin.pos == prev_in && zout.pos == prev_out) {
                            ok = false;
                            break;
                        }
                    }
                }
                ReleaseDctx(dctx);
                pfx_ok = ok && out_pos >= need;
                if (pfx_ok) {
                    out_buf->resize(out_pos);
                }
            }
            pthread_mutex_lock(&cache_mtx_);
            if (pfx_ok) {
                if (auto pit = prefix_map_.find(file_idx); pit != prefix_map_.end()) {
                    if (!pit->second->data || pit->second->data->size() < out_buf->size()) {
                        prefix_bytes_ -= pit->second->data ? pit->second->data->size() : 0u;
                        prefix_lru_.erase(pit->second);
                        prefix_map_.erase(pit);
                    }
                }
                if (prefix_map_.find(file_idx) == prefix_map_.end()) {
                    const size_t sz = out_buf->size();
                    while (prefix_bytes_ + sz > kPrefixCacheCap && !prefix_lru_.empty()) {
                        prefix_bytes_ -= prefix_lru_.back().data->size();
                        prefix_map_.erase(prefix_lru_.back().file_idx);
                        prefix_lru_.pop_back();
                    }
                    prefix_lru_.push_front({file_idx, out_buf});
                    prefix_map_[file_idx] = prefix_lru_.begin();
                    prefix_bytes_ += sz;
                }
            }
            inflight_prefix_.erase(file_idx);
            pthread_cond_broadcast(&cache_cv_);
            pthread_mutex_unlock(&cache_mtx_);
            if (pfx_ok) {
                std::memcpy(dst, out_buf->data() + offset, take);
                return take;
            }
        }
        SpillEntry entry{};
        if (!EnsureSpillEntry(file_idx, fn, entry)) return 0;
        return ReadFromSpill(entry, offset, dst, take);
    }

    // Small/medium zstd member (<= 24 MiB): 96 MiB LRU cache with singleflight dedup
    // so concurrent readers share a single decompression pass (decompress outside lock).
    std::shared_ptr<const std::vector<uint8_t>> cached;
    pthread_mutex_lock(&cache_mtx_);
    for (;;) {
        auto it = lru_map_.find(file_idx);
        if (it != lru_map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            cached = it->second->data;
            break;
        }
        if (inflight_full_.find(file_idx) == inflight_full_.end()) {
            inflight_full_.insert(file_idx);
            break;
        }
        singleflight_waits_.fetch_add(1u, std::memory_order_relaxed);
        pthread_cond_wait(&cache_cv_, &cache_mtx_);
    }
    pthread_mutex_unlock(&cache_mtx_);

    if (!cached) {
        auto decoded = std::make_shared<std::vector<uint8_t>>();
        const bool ok = DecompressZstdToVector(fn, *decoded);

        pthread_mutex_lock(&cache_mtx_);
        if (ok) {
            cached = decoded;
            auto it2 = lru_map_.find(file_idx);
            if (it2 != lru_map_.end()) {
                lru_.splice(lru_.begin(), lru_, it2->second);
                cached = it2->second->data;
            } else {
                const size_t sz = decoded->size();
                while (lru_bytes_ + sz > kRamCacheCap && !lru_.empty()) {
                    lru_bytes_ -= lru_.back().data->size();
                    lru_map_.erase(lru_.back().file_idx);
                    lru_.pop_back();
                }
                lru_.push_front({file_idx, decoded});
                lru_map_[file_idx] = lru_.begin();
                lru_bytes_ += sz;
            }
        }
        inflight_full_.erase(file_idx);
        pthread_cond_broadcast(&cache_cv_);
        pthread_mutex_unlock(&cache_mtx_);

        if (!ok) return 0;
    }

    std::memcpy(dst, cached->data() + offset, take);
    return take;
}

bool NupArchive::LookupRawFileBacking(uint32_t file_idx, uint64_t offset, size_t len,
                                      int* out_fd, uint64_t* out_file_off,
                                      const char** out_path) const {
    if (fd_ < 0 || !out_fd || !out_file_off || len == 0 || file_idx >= files_.size()) return false;
    const FileNode& fn = files_[file_idx];
    if (offset > fn.size || len > fn.size - offset) return false;
    if (fn.codec == kCodecRaw) {
        *out_fd = fd_;
        *out_file_off = fn.extent_offset + offset;
        if (out_path) *out_path = archive_path_.c_str();
        return true;
    }
    if (fn.codec != kCodecZstd) {
        return false;
    }
    if (fn.size > kSpillThreshold) {
        pthread_mutex_lock(&spill_mtx_);
        auto sit = spills_.find(file_idx);
        bool ok = false;
        if (sit != spills_.end() && !sit->second.fds.empty() && sit->second.shard_size > 0) {
            const uint64_t sh = offset / sit->second.shard_size;
            const uint64_t off_in = offset % sit->second.shard_size;
            if (sh < sit->second.fds.size() && sit->second.fds[sh] >= 0 &&
                len <= sit->second.shard_size - off_in) {
                *out_fd = sit->second.fds[sh];
                *out_file_off = off_in;
                if (out_path) {
                    *out_path = (sh < sit->second.paths.size()) ? sit->second.paths[sh].c_str() : nullptr;
                }
                ok = true;
            }
        }
        pthread_mutex_unlock(&spill_mtx_);
        return ok;
    }
    return false;
}

int NupArchive::HasZstdMagic(uint32_t file_idx, void* reusable_dctx) const {
    if (fd_ < 0 || file_idx >= files_.size()) return -1;
    const FileNode& fn = files_[file_idx];
    if (fn.size < 4u) return 0;
    static constexpr uint8_t kZstdMagic[4] = {0x28u, 0xB5u, 0x2Fu, 0xFDu};
    uint8_t head[4]{};
    if (fn.codec == kCodecRaw) {
        if (PreadExact(fd_, fn.extent_offset, head, 4u) != 4u) return -1;
        return (std::memcmp(head, kZstdMagic, 4u) == 0) ? 1 : 0;
    }
    if (fn.codec == kCodecLz4Block) {
        if (ReadLz4BlockRange(file_idx, fn, 0ull, head, 4u) != 4u) return -1;
        return (std::memcmp(head, kZstdMagic, 4u) == 0) ? 1 : 0;
    }
    // First block decodes the first 4 bytes (at most 128 KiB + headers).
    const size_t comp_sz = static_cast<size_t>(std::min<uint64_t>(fn.extent_size, 132u * 1024u));
    std::vector<uint8_t> comp(comp_sz);
    if (PreadExact(fd_, fn.extent_offset, comp.data(), comp_sz) != comp_sz) return -1;
    ZSTD_DCtx* dctx = reusable_dctx ? static_cast<ZSTD_DCtx*>(reusable_dctx)
                                    : static_cast<ZSTD_DCtx*>(AcquireDctx());
    if (!dctx) return -1;
    if (reusable_dctx) {
        ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only);
        ZSTD_DCtx_setParameter(dctx, ZSTD_d_windowLogMax, 30);
    }
    ZSTD_inBuffer zin{comp.data(), comp.size(), 0};
    ZSTD_outBuffer zout{head, 4u, 0};
    bool ok = true;
    while (zout.pos < zout.size && zin.pos < zin.size) {
        const size_t prev_in = zin.pos;
        const size_t prev_out = zout.pos;
        const size_t r = ZSTD_decompressStream(dctx, &zout, &zin);
        if (ZSTD_isError(r) || (zin.pos == prev_in && zout.pos == prev_out)) {
            ok = false;
            break;
        }
    }
    if (!reusable_dctx) ReleaseDctx(dctx);
    if (!ok || zout.pos < 4u) return -1;
    return (std::memcmp(head, kZstdMagic, 4u) == 0) ? 1 : 0;
}


} // namespace mariachii::loader
