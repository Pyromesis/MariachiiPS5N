// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_fs.h"
#include "kernel/ipc_hle.h"
#include "loader/pfs0_romfs.h"
#include "loader/virtual_romfs.h"
#include "memory/guest_memory.h"
#include "kernel/ipc_hle_internal.h"
#include "kernel/ipc_save_fs.h"
#include "loader/nup_archive.h"
#include "platform/file_status.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::kernel {
using namespace ipc_internal;

void IpcHle::MountNupArchive(const loader::NupArchive* nup) {
    nup_ = nup;
    supported_languages_ = 0;
    if (nup_ != nullptr && nup_->IsOpen()) {
        const auto& sel = nup_->Selected();
        if (!sel.display_version.empty()) {
            display_version_ = sel.display_version;
        }
        platform::Log("am: NUP selected program_id=%016llX pkgs=%zu display_version=\"%s\" supported_languages=0x%08x",
                      static_cast<unsigned long long>(sel.program_id), nup_->Packages().size(),
                      display_version_.c_str(), sel.supported_languages);
        const auto& pkgs = nup_->Packages();
        const size_t nlog = std::min<size_t>(pkgs.size(), 16u);
        for (size_t i = 0; i < nlog; ++i) {
            const auto& pk = pkgs[i];
            platform::Log("am: NUP pkg[%zu] kind=%u tid=%016llX ver=0x%x meta=%u romfs=%u",
                          i, static_cast<unsigned>(pk.kind),
                          static_cast<unsigned long long>(pk.title_id), pk.version,
                          pk.meta_size, pk.romfs_dir);
        }
        if (sel.supported_languages != 0u) {
            supported_languages_ = sel.supported_languages;
            const uint64_t code = ResolveDesiredLanguageCode(supported_languages_, system_language_);
            char cstr[9]{};
            std::memcpy(cstr, &code, 8u);
            platform::Log("am: NUP supported_languages=0x%08x -> desired=\"%s\"",
                          supported_languages_, cstr);
        }
    }
}


uint64_t IpcHle::HandleFspSrvRequest(uint32_t in_dom_obj_id, uint32_t* tls, uint32_t sfci_pos,
                                     uint32_t cmd_id, const uint32_t* args, bool is_domain,
                                     DomainObjKind dom_kind) {
        // cmd 201: ReadRomFs(path_va: u64, dst_va: u64, max_len: u32) -> bytes_read: u32
        if (!is_domain && cmd_id == 201 && romfs_) {
            const uint64_t path_va = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
            const uint64_t dst_va = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
            const uint32_t max_len = args[4];
            char path_buf[128]{};
            std::memcpy(path_buf, fastmem_base_ + path_va, sizeof(path_buf) - 1);
            loader::RomFsView::FileSpan span{};
            if (romfs_->FindFile(path_buf, &span) && dst_va != 0) {
                const uint32_t take = span.size < max_len ? static_cast<uint32_t>(span.size) : max_len;
                std::memcpy(fastmem_base_ + dst_va, span.data, take);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_va, take);
                const uint32_t out[2] = {take, 0};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
        // Domain mode fsp-srv: handle IStorage (RomFS) reads & GetSize directly from VirtualRomFs
        if (is_domain && dom_kind == DomainObjKind::FspRomFsStorage) {
            const loader::VirtualRomFs* cur_vromfs =
                (in_dom_obj_id < kMaxDomainObjs && domain_romfs_[in_dom_obj_id] != nullptr)
                    ? domain_romfs_[in_dom_obj_id]
                    : vromfs_;
            if (cmd_id == 0) { // IStorage::Read(s64 offset, s64 length) -> B[0] receive buffer
                const uint64_t offset = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const uint64_t req_len = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                // Decode first B (receive) buffer descriptor from CMIF header
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                uint32_t w = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[w++];
                    if (sh & 1u) w += 2;
                    w += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                w += num_x * 2u + num_a * 3u;
                const bool have_vromfs = (cur_vromfs != nullptr && cur_vromfs->IsMounted());
                const bool have_romfs_slice = (!have_vromfs && romfs_ != nullptr && romfs_->RawData() != nullptr &&
                                               romfs_->RawSize() > 0);
                if (num_b > 0 && (have_vromfs || have_romfs_slice)) {
                    const uint32_t bw0 = tls[w];
                    const uint32_t bw1 = tls[w + 1];
                    const uint32_t bw2 = tls[w + 2];
                    const uint64_t b_size = static_cast<uint64_t>(bw0) | (static_cast<uint64_t>((bw2 >> 24) & 0xFu) << 32);
                    const uint64_t b_addr = static_cast<uint64_t>(bw1) |
                                            (static_cast<uint64_t>((bw2 >> 28) & 0xFu) << 32) |
                                            (static_cast<uint64_t>((bw2 >> 2) & 0x7u) << 36);
                    const size_t to_read = static_cast<size_t>(req_len < b_size ? req_len : b_size);
                    bool read_ok = true;
                    const uint64_t r_t0 = platform::NowNs();
                    uint64_t pinned = r_t0, copied = r_t0, unlocked = r_t0;
                    memory::GuestMemory::HostIoPin io_pin{};
                    if (b_addr != 0 && to_read > 0) {
                        pthread_mutex_unlock(&ipc_mtx_);
                        auto read_source = [&](uint64_t pos, uint8_t* dst, size_t size) -> size_t {
                            if (have_vromfs) return cur_vromfs->Read(pos, dst, size);
                            if (pos >= romfs_->RawSize()) return 0;
                            const size_t take = std::min(size, romfs_->RawSize() - static_cast<size_t>(pos));
                            std::memcpy(dst, romfs_->RawData() + pos, take);
                            return take;
                        };
                        auto tag_source = [&](uint64_t addr, uint64_t pos, const uint8_t* bytes, size_t length) {
                            if (!guest_mem_ || !have_vromfs || length == 0) return;
                            const size_t first_inner = addr & (memory::kUnitSize - 1);
                            int bulk_fd = -1;
                            uint64_t bulk_base = 0, bulk_gen = 0;
                            const char* bulk_path = nullptr;
                            const uint64_t bulk_aligned =
                                (static_cast<uint64_t>(first_inner) + length + memory::kUnitSize - 1u) &
                                ~(static_cast<uint64_t>(memory::kUnitSize) - 1u);
                            const bool have_bulk =
                                (pos >= first_inner) && (bulk_aligned <= SIZE_MAX) &&
                                cur_vromfs->LookupRawFileBacking(pos - first_inner,
                                                                 static_cast<size_t>(bulk_aligned),
                                                                 &bulk_fd, &bulk_base, &bulk_gen, &bulk_path);
                            uint64_t unit_delta = 0;
                            while (length) {
                                const size_t inner = addr & (memory::kUnitSize - 1);
                                const size_t take = std::min(length, memory::kUnitSize - inner);
                                int fd = -1;
                                uint64_t base = 0, generation = 0;
                                const char* src_path = nullptr;
                                if (have_bulk) {
                                    fd = bulk_fd;
                                    base = bulk_base + unit_delta;
                                    generation = bulk_gen;
                                    src_path = bulk_path;
                                } else if (pos >= inner) {
                                    cur_vromfs->LookupRawFileBacking(pos - inner, memory::kUnitSize,
                                                                     &fd, &base, &generation, &src_path);
                                }
                                guest_mem_->NoteCleanRoRead(addr, take, fd, generation, base, bytes, src_path);
                                addr += take;
                                pos += take;
                                bytes += take;
                                length -= take;
                                unit_delta += memory::kUnitSize;
                            }
                        };
                        ReadStage* stage = nullptr;
                        // Classify a page only from private bytes. Even while
                        // pinned, the destination can change before hashing.
                        const auto file_candidate = [&] {
                            if (!guest_mem_ || !have_vromfs) return false;
                            const size_t inner = b_addr & (memory::kUnitSize - 1);
                            int fd = -1;
                            uint64_t base = 0;
                            if (offset >= inner && cur_vromfs->LookupRawFileBacking(
                                    offset - inner, memory::kUnitSize, &fd, &base)) return true;
                            const size_t next = memory::kUnitSize - inner;
                            return to_read > next && offset <= UINT64_MAX - next &&
                                   cur_vromfs->LookupRawFileBacking(offset + next, memory::kUnitSize, &fd, &base);
                        };
                        const bool overwrite = guest_mem_ && read_stages_ &&
                                               guest_mem_->HasPackedOverwrite(b_addr, to_read);
                        const bool track = !overwrite && file_candidate();
                        if (read_stages_ && (overwrite || track)) {
                            for (size_t i = 0; i < 4; ++i) {
                                if (!read_stages_[i].busy.test_and_set(std::memory_order_acquire)) {
                                    stage = &read_stages_[i];
                                    break;
                                }
                            }
                        }
                        if (stage) {
                            // Read before replacing a unit. Never discard old bytes on a failed or short read.
                            if (!overwrite) read_ok = guest_mem_->BeginHostIoRange(b_addr, to_read, &io_pin);
                            const uint64_t pin_done_ns = platform::NowNs();
                            uint64_t source_ns = 0;
                            size_t done = 0;
                            while (read_ok && done < to_read) {
                                const size_t misalignment = (b_addr + done) & (memory::kUnitSize - 1);
                                const size_t n = std::min(to_read - done, kReadStageBytes - misalignment);
                                const uint64_t begin = platform::NowNs();
                                const size_t got = read_source(offset + done, stage->bytes, n);
                                source_ns += platform::NowNs() - begin;
                                size_t written = got;
                                if (overwrite) {
                                    written = guest_mem_->WriteStagedHostIo(
                                        b_addr + done, stage->bytes, got, &io_pin.timings);
                                } else if (got) {
                                    std::memcpy(fastmem_base_ + b_addr + done, stage->bytes, got);
                                }
                                if (written) {
                                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), b_addr + done, written);
                                    tag_source(b_addr + done, offset + done, stage->bytes, written);
                                }
                                done += written;
                                if (written != n) break;
                            }
                            stage->busy.clear(std::memory_order_release);
                            if (!overwrite) guest_mem_->EndHostIoRange(io_pin);
                            read_ok = done == to_read;
                            copied = pin_done_ns + source_ns;
                            pinned = pin_done_ns;
                            io_pin.count = ((b_addr & (memory::kUnitSize - 1)) + done + memory::kUnitSize - 1) /
                                           memory::kUnitSize;
                        } else {
                            if (guest_mem_) read_ok = guest_mem_->BeginHostIoRange(b_addr, to_read, &io_pin);
                            pinned = platform::NowNs();
                            const size_t got = read_ok ? read_source(offset, fastmem_base_ + b_addr, to_read) : 0;
                            copied = platform::NowNs();
                            read_ok = got == to_read;
                            if (got) {
                                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), b_addr, got);
                                if (guest_mem_ && have_vromfs) guest_mem_->NoteUntrackedRead(got, track);
                            }
                            if (guest_mem_) guest_mem_->EndHostIoRange(io_pin);
                        }
                        // Model realistic Switch 2 UFS 3.1 serialized storage burst throughput so
                        // multi-threaded async loaders hitting PS5 NVMe/page-cache (~3 GiB/s) do not
                        // flood fixed-capacity guest decompression job pools faster than worker
                        // threads can drain them. First ~64 MiB of any burst has zero added latency.
                        if (read_ok && to_read >= 65536u) {
                            constexpr uint64_t kBurstNs = 48'000'000ull; // ~48 ms (~8 MiB) zero-wait burst
                            constexpr uint64_t kNsPerByte = 6ull;        // ~167 MiB/s realistic sustained throughput
                            const uint64_t cost_ns = static_cast<uint64_t>(to_read) * kNsPerByte;
                            const uint64_t pace_now = platform::NowNs();
                            const uint64_t floor_ns = (pace_now > kBurstNs) ? (pace_now - kBurstNs) : 0ull;
                            uint64_t prev = storage_pace_until_ns_.load(std::memory_order_relaxed);
                            uint64_t target_ns = 0;
                            for (;;) {
                                const uint64_t base = (prev > floor_ns) ? prev : floor_ns;
                                target_ns = base + cost_ns;
                                if (storage_pace_until_ns_.compare_exchange_weak(
                                        prev, target_ns, std::memory_order_relaxed)) {
                                    break;
                                }
                            }
                            while (!vsync_stop_.load(std::memory_order_acquire)) {
                                const uint64_t cur_ns = platform::NowNs();
                                if (cur_ns >= target_ns) break;
                                uint64_t rem_ns = target_ns - cur_ns;
                                // Avoid FreeBSD timer-tick oversleep on sub-millisecond remainders.
                                if (rem_ns < 500'000ull) break;
                                if (rem_ns > 10'000'000ull) rem_ns = 10'000'000ull;
                                struct timespec ts{};
                                ts.tv_sec = 0;
                                ts.tv_nsec = static_cast<long>(rem_ns);
                                nanosleep(&ts, nullptr);
                            }
                        }
                        unlocked = platform::NowNs();
                        pthread_mutex_lock(&ipc_mtx_);
                    }
                    const uint64_t r_end = platform::NowNs();
                    const double r_ms = static_cast<double>(r_end - r_t0) / 1e6;
                    ++vromfs_reads_;
                    const uint64_t old_overwritten = overwritten_units_;
                    overwritten_units_ += io_pin.timings.overwritten;
                    if (overwritten_units_ / 256 != old_overwritten / 256 || (!old_overwritten && overwritten_units_)) {
                        platform::Log("romfs: replaced %llu complete packed units without restoring obsolete bytes",
                                      static_cast<unsigned long long>(overwritten_units_));
                    }
                    if (have_vromfs && (vromfs_reads_ <= 8 || (vromfs_reads_ % 5000u) == 0u || r_ms >= 50.0)) {
                        char desc[160]{};
                        cur_vromfs->DescribeOffset(offset, desc, sizeof(desc));
                        if (pinned - r_t0 >= 5'000'000ull) {
                            const auto& t = io_pin.timings;
                            platform::Log("romfs: pin #%llu units=%zu lock=%.2f alloc=%.2f map=%.2f swap=%.2f unpack=%.2f ms swapped=%u fallback=%u overwritten=%u",
                                          static_cast<unsigned long long>(vromfs_reads_), io_pin.count,
                                          t.lock_ns / 1e6, t.alloc_ns / 1e6, t.map_ns / 1e6, t.swap_ns / 1e6,
                                          t.unpack_ns / 1e6, t.swap_units, t.fallback_units, t.overwritten);
                        }
                        platform::Log("romfs: Read #%llu (ofs=0x%llx len=0x%zx) %.2f ms pin=%.2f read=%.2f dirty+unpin=%.2f relock=%.2f [%s]",
                                      static_cast<unsigned long long>(vromfs_reads_),
                                      static_cast<unsigned long long>(offset), to_read, r_ms,
                                      static_cast<double>(pinned - r_t0) / 1e6, static_cast<double>(copied - pinned) / 1e6,
                                      static_cast<double>(unlocked - copied) / 1e6, static_cast<double>(r_end - unlocked) / 1e6, desc);
                    }
                    if (!read_ok) {
                        platform::Log("romfs: Read FAIL | ofs=0x%llx len=0x%zx req=0x%llx b_addr=0x%llx b_sz=0x%llx total=0x%llx",
                                      static_cast<unsigned long long>(offset), to_read,
                                      static_cast<unsigned long long>(req_len),
                                      static_cast<unsigned long long>(b_addr),
                                      static_cast<unsigned long long>(b_size),
                                      static_cast<unsigned long long>(have_vromfs ? cur_vromfs->TotalSize() : romfs_->RawSize()));
                        WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                        return kResultSuccess;
                    }
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 4) { // IStorage::GetSize() -> s64
                const uint64_t sz = (cur_vromfs != nullptr && cur_vromfs->IsMounted())
                                        ? cur_vromfs->TotalSize()
                                        : ((romfs_ != nullptr) ? static_cast<uint64_t>(romfs_->RawSize()) : 0ull);
                const uint32_t out[2] = {static_cast<uint32_t>(sz & 0xFFFFFFFFu),
                                         static_cast<uint32_t>(sz >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
            return kResultSuccess;
        }
        {
            uint64_t save_res = kResultSuccess;
            if (HandleFspSaveRequest(in_dom_obj_id, tls, cmd_id, args, is_domain, dom_kind, &save_res)) {
                return save_res;
            }
        }
        if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 18) {
            // OpenSdCardFileSystem -> virtual SD card directory (PS5 /data/mariachii/sdmc or host temp dir)
            char sdmc_copy[256]{};
            std::snprintf(sdmc_copy, sizeof(sdmc_copy), "%s", sdmc_dir_);
            pthread_mutex_unlock(&ipc_mtx_);
            pthread_mutex_lock(&save_fs_mtx_);
            EnsureDirHierarchy(sdmc_copy);
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_lock(&ipc_mtx_);
            const uint32_t in_dom_obj_id = AllocDomainObj(DomainObjKind::FspSdmcFs);
            if (in_dom_obj_id < 2u || in_dom_obj_id >= kMaxDomainObjs) {
                WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            platform::Log("sdmcfs: mounted %s (obj=%u)", sdmc_dir_, in_dom_obj_id);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, in_dom_obj_id);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 200) {
            // OpenDataStorageByCurrentProcess -> RomFS IStorage
            const uint32_t in_dom_obj_id = AllocDomainObj(DomainObjKind::FspRomFsStorage);
            if (in_dom_obj_id < 2u || in_dom_obj_id >= kMaxDomainObjs) {
                WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            domain_romfs_[in_dom_obj_id] = vromfs_;
            domain_romfs_meta_[in_dom_obj_id] = {0u, 0u, 0ull};
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, in_dom_obj_id);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 203) {
            // OpenPatchDataStorageByCurrentProcess -> TargetNotFound when no patch/overlay layer exists
            const bool has_overlay = (nup_ != nullptr && nup_->IsOpen() &&
                                      nup_->Selected().overlay_romfs_dir != loader::NupArchive::kNoDir);
            if (!has_overlay || vromfs_ == nullptr) {
                WriteCmifResponse(tls, 0x7D402ull, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            const uint32_t in_dom_obj_id = AllocDomainObj(DomainObjKind::FspRomFsStorage);
            if (in_dom_obj_id < 2u || in_dom_obj_id >= kMaxDomainObjs) {
                WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            domain_romfs_[in_dom_obj_id] = vromfs_;
            domain_romfs_meta_[in_dom_obj_id] = {0u, 0u, 0ull};
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, in_dom_obj_id);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 202) {
            // OpenDataStorageByDataId(StorageId storage_id, u32 pad, u64 data_id) -> IStorage
            const uint32_t storage_id = args[0] & 0xFFu;
            const uint64_t data_id = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
            const loader::VirtualRomFs* dfs = GetOrMountDataRomFs(data_id);
            if (dfs != nullptr) {
                const uint32_t in_dom_obj_id = AllocDomainObj(DomainObjKind::FspRomFsStorage);
                if (in_dom_obj_id < 2u || in_dom_obj_id >= kMaxDomainObjs) {
                    WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                domain_romfs_[in_dom_obj_id] = dfs;
                domain_romfs_meta_[in_dom_obj_id] = {1u, 0u, data_id};
                static std::atomic<uint32_t> s_open_data_logs{0u};
                if (s_open_data_logs.fetch_add(1u, std::memory_order_relaxed) < 16u) {
                    platform::Log("fsp: OpenDataStorageByDataId(storage=%u, data_id=%016llX) -> obj=%u",
                                  storage_id, static_cast<unsigned long long>(data_id), in_dom_obj_id);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, in_dom_obj_id);
                return kResultSuccess;
            }
            platform::Log("fsp: OpenDataStorageByDataId(storage=%u, data_id=%016llX) -> NOT FOUND",
                          storage_id, static_cast<unsigned long long>(data_id));
            WriteCmifResponse(tls, 0x7D402ull, 0, nullptr, 0, true); // FileSys::ResultTargetNotFound
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 205) {
            // OpenDataStorageWithProgramIndex(u8 program_index) -> IStorage
            const uint8_t prog_idx = static_cast<uint8_t>(args[0] & 0xFFu);
            const loader::VirtualRomFs* pfs = GetOrMountProgramIndexRomFs(prog_idx);
            if (pfs != nullptr) {
                const uint32_t in_dom_obj_id = AllocDomainObj(DomainObjKind::FspRomFsStorage);
                if (in_dom_obj_id < 2u || in_dom_obj_id >= kMaxDomainObjs) {
                    WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                domain_romfs_[in_dom_obj_id] = pfs;
                domain_romfs_meta_[in_dom_obj_id] = {2u, prog_idx, 0ull};
                platform::Log("fsp: OpenDataStorageWithProgramIndex(%u) -> obj=%u",
                              static_cast<unsigned>(prog_idx), in_dom_obj_id);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, in_dom_obj_id);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, 0x202ull, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 34) {
            // GetCacheStorageSize(index) -> (data_size: s64, journal_size: s64)
            const uint32_t sz[4] = {0x4000000u, 0u, 0x4000000u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, sz, 4, true);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && (cmd_id == 60 || cmd_id == 61 || cmd_id == 62)) {
            // OpenSaveDataInfoReader{,BySaveDataSpaceId,OnlyCacheStorage}
            const uint32_t in_dom_obj_id = AllocDomainObj(DomainObjKind::FspSaveDataInfoReader);
            if (in_dom_obj_id < 2u || in_dom_obj_id >= kMaxDomainObjs) {
                WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            SaveInfoReaderState rst{};
            rst.unfiltered = (cmd_id == 60);
            rst.only_cache = (cmd_id == 62);
            rst.space_id = (cmd_id == 61) ? static_cast<uint8_t>(args[0] & 0xFFu) : 1u;
            save_info_readers_[in_dom_obj_id] = rst;
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, in_dom_obj_id);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && cmd_id == 55) { // OpenTemporaryStorage
            char tdir_copy[256]{};
            const char* slash = std::strrchr(save_dir_, '/');
            if (slash != nullptr && slash > save_dir_) {
                const size_t parent_len = static_cast<size_t>(slash - save_dir_);
                std::snprintf(tdir_copy, sizeof(tdir_copy), "%.*s/tmp_%016llX",
                              static_cast<int>(parent_len), save_dir_,
                              static_cast<unsigned long long>(program_id_));
            } else {
                std::snprintf(tdir_copy, sizeof(tdir_copy), "/data/mariachii/save/tmp_%016llX",
                              static_cast<unsigned long long>(program_id_));
            }
            pthread_mutex_unlock(&ipc_mtx_);
            pthread_mutex_lock(&save_fs_mtx_);
            EnsureDirHierarchy(tdir_copy);
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_lock(&ipc_mtx_);
            const uint32_t in_dom_obj_id = AllocDomainObj(DomainObjKind::FspSaveFs);
            if (in_dom_obj_id < 2u || in_dom_obj_id >= kMaxDomainObjs) {
                WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            domain_save_roots_[in_dom_obj_id] = tdir_copy;
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, in_dom_obj_id);
            return kResultSuccess;
        }
        if (is_domain && dom_kind == DomainObjKind::Root && (cmd_id == 51 || cmd_id == 52 || cmd_id == 53)) {
            // OpenSaveDataFileSystem / OpenSaveDataFileSystemBySystemSaveDataId / OpenReadOnlySaveDataFileSystem
            // Horizon ABI: u8 space_id (8B padded) + SaveDataAttribute { u64 prog_id, u128 uid, u64 sys_id, u8 type, u8 rank, u16 idx }
            constexpr uint64_t kFsTargetNotFound = (1002ull << 9) | 2ull; // FileSys::ResultTargetNotFound (0x7D402)
            const uint32_t space_id = args[0] & 0xFFu;
            const uint64_t attr_prog_id = (sfci_pos + 14u < 64u)
                                              ? (static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32))
                                              : 0ull;
            const uint64_t attr_sys_id = (sfci_pos + 14u < 64u)
                                             ? (static_cast<uint64_t>(args[8]) | (static_cast<uint64_t>(args[9]) << 32))
                                             : 0ull;
            const uint32_t attr_type = (sfci_pos + 14u < 64u) ? (args[10] & 0xFFu) : 1u;
            const uint32_t attr_rank = (sfci_pos + 14u < 64u) ? ((args[10] >> 8) & 0xFFu) : 0u;
            const uint32_t attr_idx = (sfci_pos + 14u < 64u) ? ((args[10] >> 16) & 0xFFFFu) : 0u;
            const bool foreign_prog = (attr_prog_id != 0ull && attr_prog_id != program_id_);
            const bool is_bcat = (attr_type == 2u || attr_type == 6u);
            char sdir_copy[256]{};
            const char* slash = std::strrchr(save_dir_, '/');
            const size_t parent_len = (slash != nullptr && slash > save_dir_) ? static_cast<size_t>(slash - save_dir_) : 0u;
            if (foreign_prog) {
                if (parent_len > 0u) {
                    std::snprintf(sdir_copy, sizeof(sdir_copy), "%.*s/%016llX",
                                  static_cast<int>(parent_len), save_dir_,
                                  static_cast<unsigned long long>(attr_prog_id));
                } else {
                    std::snprintf(sdir_copy, sizeof(sdir_copy), "/data/mariachii/save/%016llX",
                                  static_cast<unsigned long long>(attr_prog_id));
                }
            } else if (attr_type == 0u) { // SystemSaveData
                if (parent_len > 0u) {
                    std::snprintf(sdir_copy, sizeof(sdir_copy), "%.*s/sys_%016llX",
                                  static_cast<int>(parent_len), save_dir_,
                                  static_cast<unsigned long long>(attr_sys_id));
                } else {
                    std::snprintf(sdir_copy, sizeof(sdir_copy), "/data/mariachii/save/sys_%016llX",
                                  static_cast<unsigned long long>(attr_sys_id));
                }
            } else if (attr_type == 5u) { // CacheStorage
                const uint64_t eff_pid = attr_prog_id ? attr_prog_id : program_id_;
                if (parent_len > 0u) {
                    std::snprintf(sdir_copy, sizeof(sdir_copy), "%.*s/cache_%016llX_%u",
                                  static_cast<int>(parent_len), save_dir_,
                                  static_cast<unsigned long long>(eff_pid), attr_idx);
                } else {
                    std::snprintf(sdir_copy, sizeof(sdir_copy), "/data/mariachii/save/cache_%016llX_%u",
                                  static_cast<unsigned long long>(eff_pid), attr_idx);
                }
            } else if (attr_type == 3u) { // Temporary
                const uint64_t eff_pid = attr_prog_id ? attr_prog_id : program_id_;
                if (parent_len > 0u) {
                    std::snprintf(sdir_copy, sizeof(sdir_copy), "%.*s/tmp_%016llX",
                                  static_cast<int>(parent_len), save_dir_,
                                  static_cast<unsigned long long>(eff_pid));
                } else {
                    std::snprintf(sdir_copy, sizeof(sdir_copy), "/data/mariachii/save/tmp_%016llX",
                                  static_cast<unsigned long long>(eff_pid));
                }
            } else {
                std::snprintf(sdir_copy, sizeof(sdir_copy), "%s", save_dir_);
            }
            platform::Log("savefs: open cmd=%u space=%u prog=%016llX sys=%016llX type=%u rank=%u idx=%u -> %s",
                          cmd_id, space_id, static_cast<unsigned long long>(attr_prog_id),
                          static_cast<unsigned long long>(attr_sys_id), attr_type, attr_rank, attr_idx, sdir_copy);
            if (is_bcat) {
                WriteCmifResponse(tls, kFsTargetNotFound, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            bool exists = true;
            pthread_mutex_unlock(&ipc_mtx_);
            pthread_mutex_lock(&save_fs_mtx_);
            if (foreign_prog) {
                struct stat fst {};
                exists = (stat(sdir_copy, &fst) == 0 && S_ISDIR(fst.st_mode));
            } else if (save_dirs_initialized_.find(sdir_copy) == save_dirs_initialized_.end()) {
                EnsureDirHierarchy(sdir_copy);
                if (DIR* d = opendir(sdir_copy)) {
                    while (struct dirent* ent = readdir(d)) {
                        if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) continue;
                        char child[512]{};
                        std::snprintf(child, sizeof(child), "%s/%s", sdir_copy, ent->d_name);
                        struct stat cst {};
                        if (stat(child, &cst) == 0) {
                            (void)chmod(child, S_ISDIR(cst.st_mode) ? 0777 : 0666);
                        }
                    }
                    closedir(d);
                }
                save_dirs_initialized_.insert(sdir_copy);
            }
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_lock(&ipc_mtx_);
            if (!exists) {
                platform::Log("savefs: target not found for foreign prog=%016llX", static_cast<unsigned long long>(attr_prog_id));
                WriteCmifResponse(tls, kFsTargetNotFound, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            const uint32_t in_dom_obj_id = AllocDomainObj(DomainObjKind::FspSaveFs);
            if (in_dom_obj_id < 2u || in_dom_obj_id >= kMaxDomainObjs) {
                WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            domain_save_roots_[in_dom_obj_id] = sdir_copy;
            platform::Log("savefs: mounted %s (obj=%u)", sdir_copy, in_dom_obj_id);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, in_dom_obj_id);
            return kResultSuccess;
        }
        // In domain mode: cmd 1 (SetCurrentProcess) & cmd 1005 (GetGlobalAccessLogMode) return no object
        const bool returns_obj = is_domain && (cmd_id != 1 && cmd_id != 1005);
        if (returns_obj) {
            ReplyDomainObj(tls, DomainObjKind::FspGeneric);
        } else {
            const uint32_t zero[2] = {0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain, 0);
        }
        return kResultSuccess;
}

uint64_t IpcHle::HandleLdrRoRequest(uint32_t* tls, uint32_t cmd_id, const uint32_t* args,
                                    bool is_domain) {
        // Horizon ldr:ro / ro:1 (nn::ro::detail::IRoInterface):
        // cmd 0: MapManualLoadModuleMemory(pid_placeholder, nro_addr, nro_size, bss_addr, bss_size) -> out u64 load_addr
        // cmd 1: UnmapManualLoadModuleMemory(pid_placeholder, load_addr)
        // cmd 2/10: RegisterModuleInfo / RegisterProcessModuleInfo
        // cmd 3: UnregisterModuleInfo
        // cmd 4: RegisterProcessHandle
        if (cmd_id == 0) {
            const uint64_t nro_addr = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
            const uint64_t nro_size = static_cast<uint64_t>(args[4]) | (static_cast<uint64_t>(args[5]) << 32);
            const uint64_t bss_addr = static_cast<uint64_t>(args[6]) | (static_cast<uint64_t>(args[7]) << 32);
            const uint64_t bss_size = static_cast<uint64_t>(args[8]) | (static_cast<uint64_t>(args[9]) << 32);
            uint64_t load_addr = 0;
            uint64_t res = (2ull << 9) | 22ull; // RO::ResultOutOfAddressSpace
            if (ro_map_fn_ != nullptr) {
                auto map_fn = ro_map_fn_;
                void* ctx = ro_ctx_;
                pthread_mutex_unlock(&ipc_mtx_);
                res = map_fn(ctx, nro_addr, nro_size, bss_addr, bss_size, &load_addr);
                pthread_mutex_lock(&ipc_mtx_);
            }
            const uint32_t out[2] = {static_cast<uint32_t>(load_addr & 0xFFFFFFFFu),
                                     static_cast<uint32_t>(load_addr >> 32)};
            WriteCmifResponse(tls, res, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) {
            const uint64_t load_addr = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
            uint64_t res = kResultSuccess;
            if (ro_unmap_fn_ != nullptr) {
                auto unmap_fn = ro_unmap_fn_;
                void* ctx = ro_ctx_;
                pthread_mutex_unlock(&ipc_mtx_);
                res = unmap_fn(ctx, load_addr);
                pthread_mutex_lock(&ipc_mtx_);
            }
            WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        // cmd 2/3/4/10 (RegisterProcessHandle / RegisterModuleInfo / UnregisterModuleInfo)
        WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandleBcatRequest(uint32_t slot, ServiceKind svc, uint32_t* tls, uint32_t cmd_id,
                                   bool is_domain, DomainObjKind dom_kind) {
        constexpr uint64_t kResultNoInternet = (300ull << 9) | 110ull;
        constexpr uint64_t kResultTargetNotFound = (1002ull << 9) | 2ull;
        auto reply_obj = [&](DomainObjKind sub_dom, const char* sub_name) {
            if (is_domain) {
                ReplyDomainObj(tls, sub_dom);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Bcat);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::strncpy(handle_name_[sub_h - 0x10000u], sub_name, 15);
                    handle_name_[sub_h - 0x10000u][15] = '\0';
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
        };
        DomainObjKind eff = dom_kind;
        if (!is_domain) {
            if (std::strcmp(handle_name_[slot], "bcat:svc") == 0) eff = DomainObjKind::BcatService;
            else if (std::strcmp(handle_name_[slot], "bcat:prog") == 0) eff = DomainObjKind::BcatProgress;
            else if (std::strcmp(handle_name_[slot], "bcat:stor") == 0) eff = DomainObjKind::BcatStorage;
            else if (std::strcmp(handle_name_[slot], "bcat:dir") == 0) eff = DomainObjKind::BcatDir;
            else if (std::strcmp(handle_name_[slot], "bcat:file") == 0) eff = DomainObjKind::BcatFile;
            else eff = DomainObjKind::Root;
        }
        if (eff == DomainObjKind::Root) {
            if (cmd_id == 0) { // CreateBcatService
                reply_obj(DomainObjKind::BcatService, "bcat:svc");
                return kResultSuccess;
            }
            if (cmd_id == 1) { // CreateDeliveryCacheStorageService / WithApplicationId
                reply_obj(DomainObjKind::BcatStorage, "bcat:stor");
                return kResultSuccess;
            }
            reply_obj(DomainObjKind::BcatStorage, "bcat:stor");
            return kResultSuccess;
        }
        if (eff == DomainObjKind::BcatService) {
            if (cmd_id == 10100 || cmd_id == 10101 || cmd_id == 20100 || cmd_id == 20101 || cmd_id == 30100) {
                reply_obj(DomainObjKind::BcatProgress, "bcat:prog");
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        if (eff == DomainObjKind::BcatProgress) {
            if (cmd_id == 0) { // GetEvent -> signaled event handle
                if (bcat_progress_ev_ == 0u) { bcat_progress_ev_ = AllocEventHandle(); TagEventName(bcat_progress_ev_, "bcat:prog"); }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, bcat_progress_ev_);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, bcat_progress_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // GetImpl -> DeliveryCacheProgressImpl { state=9 (Done), result=kResultNoInternet }
                uint64_t out_va = 0, out_sz = 0;
                if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && fastmem_base_ != nullptr &&
                    out_va >= 0x100000ull && out_va <= memory::kFastmemSize && out_sz <= memory::kFastmemSize - out_va &&
                    out_sz >= 8ull) {
                    std::memset(fastmem_base_ + out_va, 0, static_cast<size_t>(out_sz));
                    const uint32_t st = 9u;
                    const uint32_t res = static_cast<uint32_t>(kResultNoInternet);
                    std::memcpy(fastmem_base_ + out_va + 0, &st, 4);
                    std::memcpy(fastmem_base_ + out_va + 4, &res, 4);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, static_cast<size_t>(out_sz));
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        if (eff == DomainObjKind::BcatStorage) {
            if (cmd_id == 0) { // CreateFileService
                reply_obj(DomainObjKind::BcatFile, "bcat:file");
                return kResultSuccess;
            }
            if (cmd_id == 1) { // CreateDirectoryService
                reply_obj(DomainObjKind::BcatDir, "bcat:dir");
                return kResultSuccess;
            }
            if (cmd_id == 10) { // EnumerateDeliveryCacheDirectory -> 0 entries
                const uint32_t zero[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        if (eff == DomainObjKind::BcatDir || eff == DomainObjKind::BcatFile) {
            if (cmd_id == 0) { // Open -> validate NUL-terminated name & return ResultTargetNotFound
                uint64_t a_va = 0, a_sz = 0;
                uint64_t rc = kResultTargetNotFound;
                if (GetCmifSendBuffer(tls, 0, &a_va, &a_sz) && fastmem_base_ != nullptr &&
                    a_va >= 0x100000ull && a_va <= memory::kFastmemSize && a_sz <= memory::kFastmemSize - a_va &&
                    a_sz > 0) {
                    if (std::memchr(fastmem_base_ + a_va, '\0', static_cast<size_t>(a_sz)) == nullptr) {
                        rc = 0x2F4C02ull; // ResultInvalidPath
                    }
                }
                WriteCmifResponse(tls, rc, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        const uint32_t zero[2] = {0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandleNsRequest(uint32_t slot, uint32_t* tls, uint32_t sfci_pos, uint32_t cmd_id,
                                 const uint32_t* args, bool is_domain, DomainObjKind dom_kind) {
        constexpr uint64_t kResultTargetNotFound = (1002ull << 9) | 2ull;
        auto reply_ns_sub = [&](DomainObjKind sub_dom, const char* sub_name) {
            if (is_domain) {
                ReplyDomainObj(tls, sub_dom);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Ns);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::strncpy(handle_name_[sub_h - 0x10000u], sub_name, 15);
                    handle_name_[sub_h - 0x10000u][15] = '\0';
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
        };
        DomainObjKind eff = dom_kind;
        if (!is_domain) {
            if (std::strcmp(handle_name_[slot], "ns:app") == 0) eff = DomainObjKind::NsAppManager;
            else if (std::strcmp(handle_name_[slot], "ns:roapp") == 0) eff = DomainObjKind::NsReadOnlyAppControl;
            else if (std::strcmp(handle_name_[slot], "ns:ec2") == 0) eff = DomainObjKind::NsECommerce;
            else if (std::strcmp(handle_name_[slot], "ns:dlt") == 0) eff = DomainObjKind::NsDownloadTask;
            else if (std::strcmp(handle_name_[slot], "ns:cnt") == 0) eff = DomainObjKind::NsContentManagement;
            else if (std::strcmp(handle_name_[slot], "ns:doc") == 0) eff = DomainObjKind::NsDocument;
            else if (std::strcmp(handle_name_[slot], "ns:gen") == 0) eff = DomainObjKind::NsGeneric;
            else eff = DomainObjKind::Root;
        }
        if (eff == DomainObjKind::Root) {
            if (cmd_id == 7989) { reply_ns_sub(DomainObjKind::NsReadOnlyAppControl, "ns:roapp"); return kResultSuccess; }
            if (cmd_id == 7992) { reply_ns_sub(DomainObjKind::NsECommerce, "ns:ec2"); return kResultSuccess; }
            if (cmd_id == 7993) { reply_ns_sub(DomainObjKind::NsDownloadTask, "ns:dlt"); return kResultSuccess; }
            if (cmd_id == 7994) { reply_ns_sub(DomainObjKind::NsContentManagement, "ns:cnt"); return kResultSuccess; }
            if (cmd_id == 7995) { reply_ns_sub(DomainObjKind::NsDocument, "ns:doc"); return kResultSuccess; }
            if (cmd_id == 7996) { reply_ns_sub(DomainObjKind::NsAppManager, "ns:app"); return kResultSuccess; }
            if (cmd_id == 0 && std::strcmp(handle_name_[slot], "ns:am2") != 0 &&
                std::strcmp(handle_name_[slot], "ns:ec") != 0 &&
                std::strcmp(handle_name_[slot], "ns:ro") != 0) {
                reply_ns_sub(DomainObjKind::NsGeneric, "ns:gen");
                return kResultSuccess;
            }
            // Fall through for direct control-data commands on ns:ro if invoked directly
            if (std::strcmp(handle_name_[slot], "ns:ro") == 0 && (cmd_id == 0 || cmd_id == 1)) {
                eff = DomainObjKind::NsReadOnlyAppControl;
            } else {
                reply_ns_sub(DomainObjKind::NsAppManager, "ns:app");
                return kResultSuccess;
            }
        }
        if (eff == DomainObjKind::NsAppManager && cmd_id == 0) { // ListApplicationRecord -> count 0
            uint64_t out_va = 0, out_sz = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && fastmem_base_ != nullptr &&
                out_va != 0ull && out_va < memory::kFastmemSize && out_sz <= memory::kFastmemSize - out_va &&
                out_sz > 0) {
                std::memset(fastmem_base_ + out_va, 0, static_cast<size_t>(out_sz));
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        if (eff == DomainObjKind::NsAppManager || eff == DomainObjKind::NsReadOnlyAppControl) {
            if ((eff == DomainObjKind::NsReadOnlyAppControl && cmd_id == 0) ||
                (eff == DomainObjKind::NsAppManager && cmd_id == 400)) { // GetApplicationControlData(source, pid)
                const uint64_t req_pid = (sfci_pos + 7u < 64u)
                                             ? (static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32))
                                             : 0ull;
                if (req_pid != 0ull && req_pid != program_id_) {
                    WriteCmifResponse(tls, kResultTargetNotFound, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                uint64_t out_va = 0, out_sz = 0;
                uint32_t written = 0u;
                if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && fastmem_base_ != nullptr &&
                    out_va >= 0x100000ull && out_va <= memory::kFastmemSize && out_sz <= memory::kFastmemSize - out_va &&
                    out_sz >= 0x4000ull) {
                    std::memset(fastmem_base_ + out_va, 0, static_cast<size_t>(out_sz));
                    const uint32_t langs = supported_languages_ ? supported_languages_ : 1u;
                    std::memcpy(fastmem_base_ + out_va + 0x302Cu, &langs, 4);
                    std::strncpy(reinterpret_cast<char*>(fastmem_base_ + out_va + 0x3060u), display_version_.c_str(), 15);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, static_cast<size_t>(out_sz));
                    written = 0x4000u;
                }
                const uint32_t out[2] = {written, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1 || cmd_id == 401) { // GetApplicationDesiredLanguage -> supported language index 0 (en-US)
                const uint32_t lang[2] = {system_language_, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, lang, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 32 || cmd_id == 40) { // CheckApplicationLaunchVersion / CheckApplicationLaunchRights -> ok
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2162 || cmd_id == 2166) { // IsAnyApplicationEntityInstalled -> false (0)
                const uint32_t zero[2] = {0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
                return kResultSuccess;
            }
        }
        const uint32_t zero[2] = {0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
        return kResultSuccess;
}

} // namespace mariachii::kernel
