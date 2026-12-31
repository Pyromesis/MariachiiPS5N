// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "loader/nup_archive_internal.h"

namespace mariachii::loader {

using nup_detail::InitPiMutex;

namespace {

constexpr uint32_t kTocMagic = 0x01434F54u; // "TOC\x01"
constexpr size_t kSuperblockSize = 0x80;
constexpr size_t kTocHeaderSize = 0x30;
constexpr size_t kPkgRecordSize = 0x40;
constexpr size_t kDirRecordSize = 0x18;
constexpr size_t kFileRecordSize = 0x50;

#pragma pack(push, 1)
struct NupSuperblock {
    uint8_t magic[4];
    uint16_t header_size;
    uint16_t header_version;
    uint64_t toc_offset;
    uint64_t toc_size;
    uint8_t toc_sha256[32];
    uint64_t blob_offset;
    uint64_t file_size;
    uint32_t package_count;
    uint32_t flags;
    uint8_t uuid[16];
    uint8_t reserved[32];
};
static_assert(sizeof(NupSuperblock) == kSuperblockSize);

struct NupTocHeader {
    uint32_t magic;
    uint32_t package_count;
    uint64_t dir_count;
    uint64_t file_count;
    uint64_t pool_offset;
    uint64_t pool_size;
    uint64_t reserved;
};
static_assert(sizeof(NupTocHeader) == kTocHeaderSize);

struct NupPackageRecord {
    uint64_t title_id;
    uint32_t root_dir;
    uint32_t exefs_dir;
    uint32_t romfs_dir;
    uint32_t version;
    uint8_t kind;
    uint8_t flags;
    uint16_t reserved;
    uint32_t reserved2;
    uint64_t meta_offset;
    uint32_t meta_size;
    uint8_t reserved3[20];
};
static_assert(sizeof(NupPackageRecord) == kPkgRecordSize);

struct NupDirRecord {
    uint32_t name_offset;
    uint32_t name_length;
    uint32_t first_child;
    uint32_t child_count;
    uint64_t reserved;
};
static_assert(sizeof(NupDirRecord) == kDirRecordSize);

struct NupFileRecord {
    uint32_t name_offset;
    uint32_t name_length;
    uint64_t size;
    uint64_t extent_offset;
    uint64_t extent_size;
    uint8_t sha256[32];
    uint8_t codec;
    uint8_t codec_flags;
    uint16_t reserved2;
    uint8_t reserved3[12];
};
static_assert(sizeof(NupFileRecord) == kFileRecordSize);
#pragma pack(pop)

// Read just the directory entries that can describe launcher images. Opening
// the full archive here would parse the entire game's file tree during a scan.
template <typename Read>
void ProbeDisplayImages(const NupSuperblock& sb, const NupTocHeader& th,
                        const std::vector<NupPackageRecord>& packages, uint64_t file_size,
                        Read read, DisplayImages& images) {
    if (th.package_count != sb.package_count || th.dir_count > UINT32_MAX || th.file_count > UINT32_MAX ||
        sb.blob_offset > file_size || sb.blob_offset < sb.toc_offset ||
        sb.toc_size > sb.blob_offset - sb.toc_offset) return;
    const uint64_t dirs = kTocHeaderSize + uint64_t(th.package_count) * kPkgRecordSize;
    const uint64_t files = dirs + th.dir_count * kDirRecordSize;
    const uint64_t children = files + th.file_count * kFileRecordSize;
    if (children > th.pool_offset || th.pool_offset > sb.toc_size || th.pool_size > sb.toc_size - th.pool_offset)
        return;
    const uint64_t child_count = (th.pool_offset - children) / sizeof(uint32_t);

    // Nearby file records and names normally share a page. Limit the work even
    // when a package has an unusually large or sparse root directory.
    struct Window {
        uint64_t start = 0;
        size_t size = 0;
        uint8_t data[4096];
    };
    Window records{}, names{};
    unsigned remaining = 48;
    auto fetch = [&](Window& cache, uint64_t at, void* dst, size_t bytes) {
        if (at > sb.toc_size || bytes > sb.toc_size - at || bytes > sizeof(cache.data)) return false;
        if (at < cache.start || at + bytes > cache.start + cache.size) {
            if (!remaining) return false;
            --remaining;
            cache.start = at;
            cache.size = std::min<uint64_t>(sb.toc_size - at, sizeof(cache.data));
            if (!read(sb.toc_offset + at, cache.data, cache.size)) {
                cache.size = 0;
                return false;
            }
        }
        std::memcpy(dst, cache.data + (at - cache.start), bytes);
        return true;
    };
    auto name = [&](const auto& item) -> std::string {
        char buf[40];
        if (!item.name_length || item.name_length > sizeof(buf) ||
            uint64_t(item.name_offset) + item.name_length > th.pool_size ||
            !fetch(names, th.pool_offset + item.name_offset, buf, item.name_length)) return {};
        return DisplayImages::Lowercase({buf, item.name_length});
    };
    auto visit = [&](uint32_t dir, auto& self, bool nested) -> void {
        NupDirRecord d{};
        if (dir >= th.dir_count || !fetch(records, dirs + dir * kDirRecordSize, &d, sizeof(d)) ||
            uint64_t(d.first_child) + d.child_count > child_count) return;
        uint32_t ids[128];
        const size_t n = std::min<size_t>(d.child_count, 128);
        if (!n || !remaining) return;
        --remaining;
        if (!read(sb.toc_offset + children + uint64_t(d.first_child) * sizeof(uint32_t),
                  reinterpret_cast<uint8_t*>(ids), n * sizeof(uint32_t))) return;
        for (size_t i = 0; i < n && remaining && !images.Complete(); ++i) {
            if (ids[i] < th.dir_count) {
                if (nested) continue;
                NupDirRecord child{};
                if (!fetch(records, dirs + ids[i] * kDirRecordSize, &child, sizeof(child))) continue;
                const auto folder = name(child);
                if (folder == "artwork" || folder == "control" || folder == "menu")
                    self(ids[i], self, true);
                continue;
            }
            const uint64_t idx = ids[i] - th.dir_count;
            NupFileRecord f{};
            if (idx >= th.file_count || !fetch(records, files + idx * kFileRecordSize, &f, sizeof(f)) ||
                f.codec > NupArchive::kCodecZstd || f.codec_flags || f.extent_offset < sb.blob_offset ||
                (f.extent_offset % 16u) || f.extent_offset > file_size ||
                f.extent_size > file_size - f.extent_offset) continue;
            images.Offer(name(f), f.extent_offset, f.extent_size, f.size, f.codec == NupArchive::kCodecZstd);
        }
    };
    const NupPackageRecord *base = nullptr, *update = nullptr;
    for (const auto& pkg : packages) {
        if (pkg.kind == NupArchive::kPkgBase && !base) base = &pkg;
        if (pkg.kind == NupArchive::kPkgUpdate && (!update || pkg.version > update->version)) update = &pkg;
    }
    for (const auto* pkg : {update, base}) {
        if (!pkg || images.Complete()) continue;
        visit(pkg->root_dir, visit, false);
        if (!images.Complete()) visit(pkg->romfs_dir, visit, false);
        if (pkg->flags & NupArchive::kFlagStandaloneUpdate) break;
    }
}

constexpr uint16_t kMetaNpdm = 0x0001u;
constexpr uint16_t kMetaNacp = 0x0002u;
constexpr uint16_t kMetaIcon = 0x0003u;
constexpr uint16_t kMetaDisplayVersion = 0x0004u;
constexpr uint16_t kMetaTitleName = 0x0005u;
constexpr uint16_t kMetaPublisher = 0x0006u;
constexpr uint16_t kMetaBuildId = 0x0007u;
constexpr uint16_t kMetaLocalizedTitles = 0x0009u;
constexpr uint16_t kMetaLocalizedIcons = 0x000Au;
constexpr size_t kRawNacpSize = 0x4000u;

bool IsIconPayload(const uint8_t* data, size_t len) {
    if (!data) return false;
    if (len >= 2u && data[0] == 0xFFu && data[1] == 0xD8u) return true; // JPEG
    if (len >= 4u && data[0] == 0x89u && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') return true; // PNG
    if (len >= 12u && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0) return true; // WEBP
    return false;
}

bool IsNpdmPayload(const uint8_t* data, size_t len) {
    if (!data || len < 0x80u || std::memcmp(data, "META", 4) != 0) return false;
    uint32_t aci_off = 0;
    std::memcpy(&aci_off, data + 0x70, sizeof(aci_off));
    return aci_off <= len - 4u && std::memcmp(data + aci_off, "ACI0", 4) == 0;
}

bool IsNacpPayload(const uint8_t* data, size_t len) {
    return data != nullptr && len == kRawNacpSize && !IsIconPayload(data, len) && !IsNpdmPayload(data, len);
}

bool IsValidUtf8(const uint8_t* data, size_t len) {
    size_t i = 0;
    while (i < len) {
        const uint8_t b = data[i];
        if (b < 0x80u) {
            ++i;
            continue;
        }
        size_t cont = 0;
        uint32_t cp = 0;
        uint32_t min_cp = 0;
        if ((b & 0xE0u) == 0xC0u) {
            cont = 1u;
            cp = b & 0x1Fu;
            min_cp = 0x80u;
        } else if ((b & 0xF0u) == 0xE0u) {
            cont = 2u;
            cp = b & 0x0Fu;
            min_cp = 0x800u;
        } else if ((b & 0xF8u) == 0xF0u) {
            cont = 3u;
            cp = b & 0x07u;
            min_cp = 0x10000u;
        } else {
            return false;
        }
        if (i + cont >= len) return false;
        for (size_t k = 1; k <= cont; ++k) {
            const uint8_t cb = data[i + k];
            if ((cb & 0xC0u) != 0x80u) return false;
            cp = (cp << 6) | (cb & 0x3Fu);
        }
        if (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
        i += cont + 1u;
    }
    return true;
}

std::string ParseDisplayVersionString(const uint8_t* data, size_t len) {
    if (!data || len == 0u) return {};
    size_t actual = 0;
    while (actual < len && data[actual] != '\0') ++actual;
    if (actual == 0u || actual > 64u) return {};
    for (size_t i = 0; i < actual; ++i) {
        if (data[i] < 0x20u || data[i] == 0x7Fu) return {};
    }
    if (!IsValidUtf8(data, actual)) return {};
    return std::string(reinterpret_cast<const char*>(data), actual);
}


} // namespace

NupArchive::NupArchive() {
    InitPiMutex(&cache_mtx_);
    pthread_cond_init(&cache_cv_, nullptr);
    InitPiMutex(&lz4b_mtx_);
    InitPiMutex(&dctx_mtx_);
    InitPiMutex(&spill_mtx_);
    pthread_cond_init(&spill_cv_, nullptr);
}

NupArchive::~NupArchive() {
    Close();
    pthread_cond_destroy(&spill_cv_);
    pthread_mutex_destroy(&spill_mtx_);
    pthread_mutex_destroy(&dctx_mtx_);
    pthread_mutex_destroy(&lz4b_mtx_);
    pthread_cond_destroy(&cache_cv_);
    pthread_mutex_destroy(&cache_mtx_);
}

void* NupArchive::AcquireDctx() const {
    ZSTD_DCtx* dctx = nullptr;
    pthread_mutex_lock(&dctx_mtx_);
    if (!dctx_pool_.empty()) {
        dctx = static_cast<ZSTD_DCtx*>(dctx_pool_.back());
        dctx_pool_.pop_back();
    }
    pthread_mutex_unlock(&dctx_mtx_);
    if (dctx) {
        ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only);
    } else {
        dctx = ZSTD_createDCtx();
    }
    if (dctx) {
        ZSTD_DCtx_setParameter(dctx, ZSTD_d_windowLogMax, 30);
    }
    return dctx;
}

void NupArchive::ReleaseDctx(void* p) const {
    if (!p) return;
    bool keep = false;
    pthread_mutex_lock(&dctx_mtx_);
    if (dctx_pool_.size() < kDctxPoolCap) {
        dctx_pool_.push_back(p);
        keep = true;
    }
    pthread_mutex_unlock(&dctx_mtx_);
    if (!keep) {
        ZSTD_freeDCtx(static_cast<ZSTD_DCtx*>(p));
    }
}

void NupArchive::ClearDctxPool() const {
    std::vector<void*> to_free;
    pthread_mutex_lock(&dctx_mtx_);
    to_free.swap(dctx_pool_);
    pthread_mutex_unlock(&dctx_mtx_);
    for (void* p : to_free) {
        ZSTD_freeDCtx(static_cast<ZSTD_DCtx*>(p));
    }
}

NupArchive::MetadataLayout NupArchive::DetectMetadataLayout(const uint8_t* data, size_t size) {
    if (!data || size < 8u) return MetadataLayout::Standard;
    struct Slice {
        const uint8_t* ptr = nullptr;
        size_t len = 0;
        bool present = false;
    };
    Slice fields[kMetaBuildId + 1u]{};
    bool standard_control = false;
    size_t pos = 0;
    while (pos + 8u <= size) {
        uint16_t tlv_type = 0;
        uint32_t tlv_sz = 0;
        std::memcpy(&tlv_type, data + pos, 2);
        std::memcpy(&tlv_sz, data + pos + 4, 4);
        pos += 8u;
        if (tlv_sz > size - pos) {
            return MetadataLayout::Standard;
        }
        const uint8_t* payload = data + pos;
        if (tlv_type <= kMetaBuildId) {
            fields[tlv_type] = {payload, tlv_sz, true};
        }
        if (tlv_type == kMetaNacp && IsNacpPayload(payload, tlv_sz)) {
            standard_control = true;
        }
        pos += tlv_sz;
    }

    const bool shifted_npdm = fields[0].present && fields[0].len >= 4u &&
                              std::memcmp(fields[0].ptr, "META", 4) == 0;
    const auto& src = fields[kMetaBuildId];
    const bool shifted_source = src.present && src.len != 32u && src.len > 0u &&
                                std::memchr(src.ptr, '\0', src.len) == nullptr &&
                                IsValidUtf8(src.ptr, src.len);
    if (fields[kMetaNpdm].present && IsNacpPayload(fields[kMetaNpdm].ptr, fields[kMetaNpdm].len)) {
        return MetadataLayout::Shifted;
    }
    if (standard_control) {
        if (shifted_npdm && fields[0].len >= 0x80u &&
            (shifted_source || IsNpdmPayload(fields[0].ptr, fields[0].len)) &&
            fields[kMetaPublisher].present && fields[kMetaPublisher].len == 32u &&
            !fields[kMetaNpdm].present &&
            !(fields[kMetaIcon].present && IsIconPayload(fields[kMetaIcon].ptr, fields[kMetaIcon].len))) {
            return MetadataLayout::ShiftedWithStandardControl;
        }
        return MetadataLayout::Standard;
    }
    const bool icon_at_2 = fields[kMetaNacp].present && IsIconPayload(fields[kMetaNacp].ptr, fields[kMetaNacp].len);
    const bool icon_at_3 = fields[kMetaIcon].present && IsIconPayload(fields[kMetaIcon].ptr, fields[kMetaIcon].len);
    if (icon_at_2 != icon_at_3) {
        return icon_at_2 ? MetadataLayout::Shifted : MetadataLayout::Standard;
    }
    return (shifted_npdm || shifted_source) ? MetadataLayout::Shifted : MetadataLayout::Standard;
}

uint16_t NupArchive::MapMetadataTag(uint16_t stored_tag, const uint8_t* payload, size_t payload_size,
                                    MetadataLayout layout) {
    if (layout == MetadataLayout::Standard || stored_tag >= kMetaLocalizedIcons ||
        (layout == MetadataLayout::ShiftedWithStandardControl && stored_tag == kMetaNacp &&
         IsNacpPayload(payload, payload_size))) {
        return stored_tag;
    }
    return static_cast<uint16_t>(stored_tag + 1u);
}

bool NupArchive::IsNupPath(const char* path) {
    if (!path) return false;
    const size_t n = std::strlen(path);
    if (n < 4) return false;
    return std::tolower(static_cast<unsigned char>(path[n - 4])) == '.' &&
           std::tolower(static_cast<unsigned char>(path[n - 3])) == 'n' &&
           std::tolower(static_cast<unsigned char>(path[n - 2])) == 'u' &&
           std::tolower(static_cast<unsigned char>(path[n - 1])) == 'p';
}

bool NupArchive::ProbeQuick(const char* path, uint64_t* out_program_id) {
    if (out_program_id) *out_program_id = 0;
    if (!path) return false;
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    NupSuperblock sb{};
    const ssize_t r = ::pread(fd, &sb, sizeof(sb), 0);
    if (r != static_cast<ssize_t>(sizeof(sb)) ||
        std::memcmp(sb.magic, "NUP\x01", 4) != 0 ||
        sb.header_size < kSuperblockSize || sb.package_count == 0) {
        ::close(fd);
        return false;
    }
    if (out_program_id && sb.toc_size >= kTocHeaderSize + kPkgRecordSize) {
        uint8_t head[kTocHeaderSize + kPkgRecordSize]{};
        if (::pread(fd, head, sizeof(head), static_cast<off_t>(sb.toc_offset)) ==
            static_cast<ssize_t>(sizeof(head))) {
            NupTocHeader th{};
            NupPackageRecord pr{};
            std::memcpy(&th, head, sizeof(th));
            std::memcpy(&pr, head + kTocHeaderSize, sizeof(pr));
            if (th.magic == kTocMagic && pr.title_id != 0) {
                *out_program_id = pr.title_id;
            }
        }
    }
    ::close(fd);
    return true;
}

bool NupArchive::ProbeMetadata(const char* path, NupMetadata& out, DisplayImages* images) {
    if (images) *images = {};
    out = {};
    if (!path || path[0] == '\0') return false;
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;

    auto pread_all = [fd](uint64_t off, uint8_t* dst, size_t sz) -> bool {
        size_t got = 0;
        while (got < sz) {
            const ssize_t r = ::pread(fd, dst + got, sz - got, static_cast<off_t>(off + got));
            if (r > 0) got += static_cast<size_t>(r);
            else if (r < 0 && errno == EINTR) continue;
            else return false;
        }
        return true;
    };

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kSuperblockSize)) {
        ::close(fd);
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);

    NupSuperblock sb{};
    if (!pread_all(0, reinterpret_cast<uint8_t*>(&sb), sizeof(sb)) ||
        std::memcmp(sb.magic, "NUP\x01", 4) != 0 ||
        sb.header_size < kSuperblockSize || sb.package_count == 0 ||
        sb.toc_offset < kSuperblockSize || sb.toc_offset >= fsz ||
        sb.toc_size < kTocHeaderSize + kPkgRecordSize ||
        sb.toc_size > fsz - sb.toc_offset) {
        ::close(fd);
        return false;
    }

    // Read the compact table, including editions with more than sixteen add-ons.
    if (sb.package_count > 4096u) { ::close(fd); return false; }
    const uint32_t max_pkgs = sb.package_count;
    const size_t head_bytes = kTocHeaderSize + static_cast<size_t>(max_pkgs) * kPkgRecordSize;
    if (head_bytes > sb.toc_size) {
        ::close(fd);
        return false;
    }
    std::vector<uint8_t> head(head_bytes);
    if (!pread_all(sb.toc_offset, head.data(), head.size())) {
        ::close(fd);
        return false;
    }
    NupTocHeader th{};
    std::memcpy(&th, head.data(), sizeof(th));
    if (th.magic != kTocMagic) {
        ::close(fd);
        return false;
    }

    std::vector<NupPackageRecord> pkgs(max_pkgs);
    for (uint32_t i = 0; i < max_pkgs; ++i) {
        std::memcpy(&pkgs[i], head.data() + kTocHeaderSize + static_cast<size_t>(i) * kPkgRecordSize,
                    kPkgRecordSize);
    }

    out.valid_table = !sb.flags && sb.file_size == fsz && sb.toc_size <= (256ull << 20) &&
        sb.blob_offset % 16 == 0 && th.package_count == sb.package_count && th.dir_count && th.dir_count <= UINT32_MAX &&
        th.file_count <= UINT32_MAX && sb.blob_offset <= fsz && sb.blob_offset >= sb.toc_offset + sb.toc_size &&
        th.pool_offset <= sb.toc_size && th.pool_size <= sb.toc_size - th.pool_offset &&
        head_bytes + th.dir_count * kDirRecordSize + th.file_count * kFileRecordSize <= th.pool_offset;
    for (const auto& pkg : pkgs) {
        if (pkg.kind > kPkgAddon || pkg.root_dir >= th.dir_count ||
            (pkg.exefs_dir != kNoDir && pkg.exefs_dir >= th.dir_count) ||
            (pkg.romfs_dir != kNoDir && pkg.romfs_dir >= th.dir_count)) out.valid_table = false;
        if (pkg.kind != kPkgAddon && pkg.exefs_dir < th.dir_count) out.boot_candidate = true;
    }
    if (images) ProbeDisplayImages(sb, th, pkgs, fsz, pread_all, *images);

    uint64_t base = 0;
    for (const auto& pkg : pkgs) {
        if (pkg.kind == kPkgBase) {
            base = pkg.title_id;
            out.has_base = true;
            out.package_version = pkg.version;
            break;
        }
    }
    unsigned metadata_blocks = 0;
    uint32_t display_revision = 0;
    for (const auto& pkg : pkgs) {
        if (pkg.kind == kPkgUpdate && (!base || !pkg.title_id || pkg.title_id == base || pkg.title_id == base + 0x800)) {
            ++out.updates;
            out.standalone |= (pkg.flags & kFlagStandaloneUpdate) != 0;
            out.package_version = std::max(out.package_version, pkg.version);
        }
        if (pkg.kind == kPkgAddon && (!base || !pkg.title_id || (base >> 13) == (pkg.title_id >> 13))) ++out.addons;
    }

    // Check Base packages first, then Update packages, then Addons so base icon/title wins
    // while standalone update NUPs (kind == kPkgUpdate) also resolve cleanly.
    const uint8_t kind_order[3] = {kPkgBase, kPkgUpdate, kPkgAddon};
    constexpr uint32_t kMaxMetaBytes = 4u * 1024u * 1024u;

    for (uint8_t want_kind : kind_order) {
        for (const auto& pr : pkgs) {
            if (pr.kind != want_kind) continue;
            if (out.program_id && pr.title_id && pr.title_id != out.program_id &&
                (want_kind != kPkgUpdate || (out.program_id & 0xfff) || pr.title_id != out.program_id + 0x800))
                continue;
            if (out.program_id == 0 && pr.title_id != 0) {
                out.program_id = pr.title_id;
            }
            if (pr.meta_size == 0 || pr.meta_size > kMaxMetaBytes ||
                pr.meta_offset == 0 || pr.meta_offset >= fsz ||
                pr.meta_size > fsz - pr.meta_offset) {
                continue;
            }
            if (++metadata_blocks > 16) continue;
            std::vector<uint8_t> meta(pr.meta_size);
            if (!pread_all(pr.meta_offset, meta.data(), meta.size())) continue;

            const MetadataLayout layout = DetectMetadataLayout(meta.data(), meta.size());
            std::vector<uint8_t> fallback_icon;
            ControlTitles localized;
            std::string nacp_ver;
            std::string meta_ver;
            size_t pos = 0;
            while (pos + 8u <= meta.size()) {
                uint16_t raw_type = 0;
                uint32_t tlv_sz = 0;
                std::memcpy(&raw_type, meta.data() + pos, 2);
                std::memcpy(&tlv_sz, meta.data() + pos + 4, 4);
                pos += 8u;
                if (tlv_sz > meta.size() - pos) break;
                const uint8_t* payload = meta.data() + pos;
                pos += tlv_sz;
                const uint16_t tlv_type = MapMetadataTag(raw_type, payload, tlv_sz, layout);

                if (tlv_type == kMetaNpdm && !out.program_id) {
                    out.program_id = ParseNpdmBuffer(payload, tlv_sz).program_id;
                } else if (tlv_type == kMetaNacp) {
                    localized.Read(payload, tlv_sz);
                    if (want_kind != kPkgAddon) {
                        auto version = ControlTitles::DisplayVersion(payload, tlv_sz);
                        if (!version.empty()) {
                            nacp_ver = std::move(version);
                        }
                    }
                } else if (tlv_type == kMetaDisplayVersion && want_kind != kPkgAddon && meta_ver.empty()) {
                    meta_ver = ParseDisplayVersionString(payload, tlv_sz);
                } else if (tlv_type == kMetaIcon && out.icon_bytes.empty() && tlv_sz > 0) {
                    out.icon_bytes.assign(payload, payload + tlv_sz);
                } else if (tlv_type == kMetaTitleName && out.title.empty() && tlv_sz > 0 && tlv_sz <= 512) {
                    out.title.assign(reinterpret_cast<const char*>(payload), tlv_sz);
                    while (!out.title.empty() && out.title.back() == '\0') out.title.pop_back();
                } else if (tlv_type == kMetaPublisher && out.publisher.empty() && tlv_sz > 0 && tlv_sz <= 256) {
                    out.publisher.assign(reinterpret_cast<const char*>(payload), tlv_sz);
                    while (!out.publisher.empty() && out.publisher.back() == '\0') out.publisher.pop_back();
                } else if (tlv_type == kMetaLocalizedIcons && out.icon_bytes.empty() && tlv_sz > 0) {
                    size_t rpos = 0;
                    while (rpos < tlv_sz) {
                        const uint8_t lang_len = payload[rpos++];
                        if (rpos + lang_len + 4u > tlv_sz) break;
                        const std::string lang(reinterpret_cast<const char*>(payload) + rpos, lang_len);
                        rpos += lang_len;
                        uint32_t dlen = 0;
                        std::memcpy(&dlen, payload + rpos, 4);
                        rpos += 4u;
                        if (dlen > tlv_sz - rpos) break;
                        if (dlen > 0) {
                            if (lang == "AmericanEnglish" || lang == "BritishEnglish") {
                                out.icon_bytes.assign(payload + rpos, payload + rpos + dlen);
                                break;
                            }
                            if (fallback_icon.empty()) {
                                fallback_icon.assign(payload + rpos, payload + rpos + dlen);
                            }
                        }
                        rpos += dlen;
                    }
                } else if (tlv_type == kMetaLocalizedTitles && tlv_sz > 0) {
                    size_t rpos = 0;
                    while (rpos < tlv_sz) {
                        const uint8_t lang_len = payload[rpos++];
                        if (rpos + lang_len + 4u > tlv_sz) break;
                        const std::string lang(reinterpret_cast<const char*>(payload) + rpos, lang_len);
                        rpos += lang_len;
                        uint32_t dlen = 0;
                        std::memcpy(&dlen, payload + rpos, 4);
                        rpos += 4u;
                        if (dlen > tlv_sz - rpos) break;
                        const unsigned language = ControlLanguage(lang);
                        localized.Add({reinterpret_cast<const char*>(payload) + rpos, dlen}, {}, language);
                        rpos += dlen;
                    }
                }
            }
            if (out.icon_bytes.empty() && !fallback_icon.empty()) {
                out.icon_bytes = std::move(fallback_icon);
            }
            if (want_kind != kPkgAddon) {
                std::string effective_ver =
                    (!nacp_ver.empty() && (nacp_ver != "1.0.0" || meta_ver.empty()))
                        ? std::move(nacp_ver)
                        : std::move(meta_ver);
                if (!effective_ver.empty() && (out.display_version.empty() || pr.version >= display_revision)) {
                    out.display_version = std::move(effective_ver);
                    display_revision = pr.version;
                }
            }
            // An update can fill missing language slots without replacing the
            // base application's names. Do not mix add-on or unrelated labels.
            if (!localized.title.empty() && want_kind != kPkgAddon) {
                for (auto& label : localized.localized) {
                    if (!NameIn(out.localized_titles, label.language))
                        out.localized_titles.push_back(std::move(label));
                }
                if (want_kind == kPkgUpdate && out.title.size() >= 4) continue;
                localized.Add(out.title, out.publisher, kUnknownLanguage);
                out.title = std::move(localized.title);
                out.alternate_titles = std::move(localized.aliases);
                if (!localized.publisher.empty()) out.publisher = std::move(localized.publisher);
            }
        }
    }

    ::close(fd);
    return true;
}

void NupArchive::Close() {
#ifdef MARIACHII_HOST_BUILD
    host_read_cache = nullptr;
#endif
    backing_generation_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    std::vector<std::shared_ptr<ZstdSeekIndex>> pending_zidx_flush;
    pthread_mutex_lock(&spill_mtx_);
    for (auto& kv : spills_) {
        if (kv.second.zidx && kv.second.zidx->HasPendingPersist()) {
            pending_zidx_flush.push_back(kv.second.zidx);
        }
    }
    pthread_mutex_unlock(&spill_mtx_);
    if (!pending_zidx_flush.empty() && !spill_dir_.empty()) {
        ::mkdir(spill_dir_.c_str(), 0777);
        for (auto& z : pending_zidx_flush) {
            (void)z->FlushToDisk();
        }
    }

    pthread_mutex_lock(&spill_mtx_);
    for (auto& kv : spills_) {
        for (int fd : kv.second.fds) {
            if (fd >= 0) ::close(fd);
        }
    }
    spills_.clear();
    spill_bytes_reserved_ = 0;
    ram_zidx_bytes_.store(0u, std::memory_order_relaxed);
    pthread_mutex_unlock(&spill_mtx_);
    archive_path_.clear();

    pthread_mutex_lock(&cache_mtx_);
    inflight_full_.clear();
    inflight_prefix_.clear();
    pthread_cond_broadcast(&cache_cv_);
    lru_.clear();
    lru_map_.clear();
    lru_bytes_ = 0;
    prefix_lru_.clear();
    prefix_map_.clear();
    prefix_bytes_ = 0;
    lz4b_tables_.clear();
    pthread_mutex_unlock(&cache_mtx_);
    pthread_mutex_lock(&lz4b_mtx_);
    lz4b_lru_.clear();
    lz4b_map_.clear();
    lz4b_bytes_ = 0;
    pthread_mutex_unlock(&lz4b_mtx_);
    lz4b_cache_hits_.store(0u, std::memory_order_relaxed);
    singleflight_waits_.store(0u, std::memory_order_relaxed);
    ClearDctxPool();

    packages_.clear();
    dirs_.clear();
    files_.clear();
    children_.clear();
    std::string().swap(name_pool_);
    selected_ = {};
    file_size_ = 0;
    blob_offset_ = 0;
}

size_t NupArchive::PreadExact(int fd, uint64_t offset, uint8_t* dst, size_t size) const {
#ifdef MARIACHII_HOST_BUILD
    auto* cache = fd == fd_ ? host_read_cache : nullptr;
    if (cache && cache->Lookup(offset, dst, size)) return size;
#endif
    size_t got = 0;
    while (got < size) {
        const ssize_t r = ::pread(fd, dst + got, size - got, static_cast<off_t>(offset + got));
        if (r > 0) {
            got += static_cast<size_t>(r);
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
#ifdef MARIACHII_HOST_BUILD
    if (cache && got == size) cache->Store(offset, dst, size);
#endif
    return got;
}

bool NupArchive::Open(const char* path, const char* spill_dir) {
    Close();
    if (!path || path[0] == '\0') return false;

#ifdef MARIACHII_HOST_BUILD
    spill_dir_ = (spill_dir && spill_dir[0]) ? spill_dir : "/tmp/mariachii_nup_cache";
#else
    spill_dir_ = (spill_dir && spill_dir[0]) ? spill_dir : "/data/mariachii/nup_cache";
#endif

    const uint64_t t0 = platform::NowNs();
    archive_path_ = path;
    fd_ = ::open(path, O_RDONLY);
    if (fd_ < 0) {
        platform::Log("nup: FAIL | open(%s) errno=%d", path, errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(kSuperblockSize)) {
        platform::Log("nup: FAIL | fstat(%s)", path);
        Close();
        return false;
    }
    static std::atomic<uint64_t> next_generation{1};
    backing_generation_ = next_generation.fetch_add(1, std::memory_order_relaxed);
    file_size_ = static_cast<uint64_t>(st.st_size);

    NupSuperblock sb{};
    if (PreadExact(fd_, 0, reinterpret_cast<uint8_t*>(&sb), sizeof(sb)) != sizeof(sb)) {
        Close();
        return false;
    }
    if (std::memcmp(sb.magic, "NUP\x01", 4) != 0 || sb.header_size < kSuperblockSize ||
        sb.flags != 0 || sb.file_size != file_size_ || sb.toc_offset < kSuperblockSize ||
        sb.blob_offset > file_size_ || sb.toc_offset > sb.blob_offset ||
        sb.toc_size > sb.blob_offset - sb.toc_offset || (sb.blob_offset % 16u) != 0 ||
        sb.toc_size < kTocHeaderSize || sb.toc_size > (256ull << 20)) {
        platform::Log("nup: FAIL | bad superblock in %s", path);
        Close();
        return false;
    }
    blob_offset_ = sb.blob_offset;

    std::vector<uint8_t> toc(static_cast<size_t>(sb.toc_size));
    if (PreadExact(fd_, sb.toc_offset, toc.data(), toc.size()) != toc.size()) {
        platform::Log("nup: FAIL | short TOC read (%zu B)", toc.size());
        Close();
        return false;
    }

    NupTocHeader th{};
    std::memcpy(&th, toc.data(), sizeof(th));
    if (th.magic != kTocMagic || th.package_count == 0 || th.package_count > 4096u ||
        th.package_count != sb.package_count) {
        platform::Log("nup: FAIL | bad TOC header magic=0x%08x pkgs=%u", th.magic, th.package_count);
        Close();
        return false;
    }
    const uint64_t pkg_bytes = static_cast<uint64_t>(th.package_count) * kPkgRecordSize;
    if (kTocHeaderSize + pkg_bytes > toc.size() ||
        th.dir_count == 0 || th.dir_count > UINT32_MAX ||
        th.file_count > UINT32_MAX ||
        th.dir_count > (toc.size() - kTocHeaderSize - pkg_bytes) / kDirRecordSize) {
        Close();
        return false;
    }
    const uint64_t dir_bytes = th.dir_count * kDirRecordSize;
    if (th.file_count > (toc.size() - kTocHeaderSize - pkg_bytes - dir_bytes) / kFileRecordSize) {
        Close();
        return false;
    }
    const uint64_t file_bytes = th.file_count * kFileRecordSize;
    const uint64_t needed = kTocHeaderSize + pkg_bytes + dir_bytes + file_bytes;
    if (needed > toc.size() || th.pool_offset < needed || th.pool_offset > toc.size() ||
        th.pool_size > toc.size() - th.pool_offset || ((th.pool_offset - needed) % sizeof(uint32_t)) != 0) {
        Close();
        return false;
    }

    const uint64_t children_offset = needed;
    const uint64_t children_bytes = th.pool_offset - needed;
    const uint8_t* base = toc.data();
    const char* pool = reinterpret_cast<const char*>(base + th.pool_offset);

    size_t pos = kTocHeaderSize;
    packages_.reserve(th.package_count);
    for (uint32_t i = 0; i < th.package_count; ++i) {
        NupPackageRecord r{};
        std::memcpy(&r, base + pos, sizeof(r));
        pos += kPkgRecordSize;
        if (r.kind > kPkgAddon || r.root_dir >= th.dir_count ||
            (r.exefs_dir != kNoDir && r.exefs_dir >= th.dir_count) ||
            (r.romfs_dir != kNoDir && r.romfs_dir >= th.dir_count)) {
            Close();
            return false;
        }
        PackageInfo p{};
        p.title_id = r.title_id;
        p.version = r.version;
        p.kind = r.kind;
        p.standalone_update = (r.flags & kFlagStandaloneUpdate) != 0;
        p.root_dir = r.root_dir;
        p.exefs_dir = r.exefs_dir;
        p.romfs_dir = r.romfs_dir;
        if (r.meta_size > 0 && r.meta_offset != 0 && r.meta_offset <= file_size_ &&
            r.meta_size <= file_size_ - r.meta_offset) {
            p.meta_offset = r.meta_offset;
            p.meta_size = r.meta_size;
        }
        packages_.push_back(p);
    }

    auto is_safe_entry_name = [](std::string_view s, bool allow_empty) -> bool {
        if (s.size() > 768u) return false;
        if (s.empty()) return allow_empty;
        if (s == "." || s == "..") return false;
        return s.find('/') == std::string_view::npos && s.find('\0') == std::string_view::npos;
    };

    name_pool_.assign(pool, static_cast<size_t>(th.pool_size));
    dirs_.resize(static_cast<size_t>(th.dir_count));
    for (uint64_t i = 0; i < th.dir_count; ++i) {
        NupDirRecord r{};
        std::memcpy(&r, base + pos, sizeof(r));
        pos += kDirRecordSize;
        if (static_cast<uint64_t>(r.first_child) + r.child_count > children_bytes / sizeof(uint32_t) ||
            static_cast<uint64_t>(r.name_offset) + r.name_length > th.pool_size) {
            Close();
            return false;
        }
        dirs_[i].name_offset = r.name_offset;
        dirs_[i].name_length = r.name_length;
        if (!is_safe_entry_name(DirName(dirs_[i]), /*allow_empty=*/true)) {
            Close();
            return false;
        }
        dirs_[i].first_child = r.first_child;
        dirs_[i].child_count = r.child_count;
    }

    files_.resize(static_cast<size_t>(th.file_count));
    size_t raw_cnt = 0, zstd_cnt = 0, lz4b_cnt = 0;
    for (uint64_t i = 0; i < th.file_count; ++i) {
        NupFileRecord r{};
        std::memcpy(&r, base + pos, sizeof(r));
        pos += kFileRecordSize;
        if (r.codec > kCodecLz4Block || r.codec_flags != 0 ||
            (r.size == 0 && (r.extent_offset != 0 || r.extent_size != 0)) ||
            (r.size != 0 && (r.extent_size == 0 || r.extent_offset < blob_offset_ ||
                             (r.extent_offset % 16u) != 0 || r.extent_offset > file_size_ ||
                             r.extent_size > file_size_ - r.extent_offset ||
                             (r.codec == kCodecRaw && r.size > r.extent_size))) ||
            static_cast<uint64_t>(r.name_offset) + r.name_length > th.pool_size) {
            Close();
            return false;
        }
        files_[i].name_offset = r.name_offset;
        files_[i].name_length = r.name_length;
        if (!is_safe_entry_name(FileName(files_[i]), /*allow_empty=*/false)) {
            Close();
            return false;
        }
        files_[i].size = r.size;
        files_[i].extent_offset = r.extent_offset;
        files_[i].extent_size = r.extent_size;
        files_[i].codec = r.codec;
        if (r.size > 0) {
            if (r.codec == kCodecRaw) ++raw_cnt;
            else if (r.codec == kCodecZstd) ++zstd_cnt;
            else ++lz4b_cnt;
        }
    }

    children_.resize(static_cast<size_t>(children_bytes / sizeof(uint32_t)));
    if (!children_.empty()) {
        std::memcpy(children_.data(), base + children_offset, children_bytes);
        const uint64_t limit = th.dir_count + th.file_count;
        for (uint32_t c : children_) {
            if (c >= limit) {
                Close();
                return false;
            }
        }
    }

    // Reject directory cycles and excessive nesting depth so recursive traversal stays bounded.
    {
        constexpr size_t kMaxDirDepth = 256u;
        const size_t n_dirs = dirs_.size();
        std::vector<uint8_t> visit_state(n_dirs, 0u);
        std::vector<uint32_t> height(n_dirs, 0u);
        struct StackFrame {
            uint32_t dir;
            uint32_t next_child;
        };
        std::vector<StackFrame> stack;
        stack.reserve(32u);
        for (size_t root = 0; root < n_dirs; ++root) {
            if (visit_state[root] != 0u) continue;
            visit_state[root] = 1u;
            stack.push_back({static_cast<uint32_t>(root), 0u});
            while (!stack.empty()) {
                auto& frame = stack.back();
                const DirNode& dn = dirs_[frame.dir];
                if (frame.next_child >= dn.child_count) {
                    visit_state[frame.dir] = 2u;
                    const uint32_t h = height[frame.dir];
                    stack.pop_back();
                    if (!stack.empty() && h + 1u > height[stack.back().dir]) {
                        height[stack.back().dir] = h + 1u;
                    }
                    continue;
                }
                const uint32_t c = children_[dn.first_child + frame.next_child++];
                if (c >= n_dirs) continue;
                if (visit_state[c] == 1u || stack.size() + height[c] + 1u > kMaxDirDepth) {
                    Close();
                    return false;
                }
                if (visit_state[c] == 2u) {
                    if (height[c] + 1u > height[frame.dir]) {
                        height[frame.dir] = height[c] + 1u;
                    }
                } else {
                    visit_state[c] = 1u;
                    stack.push_back({c, 0u});
                }
            }
        }
    }

    if (!SelectBestProgram()) {
        platform::Log("nup: FAIL | no launchable ExeFS found in %s", path);
        Close();
        return false;
    }

    const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
    platform::Log("nup: opened %s in %.1f ms | program=%016llX pkgs=%zu dirs=%zu files=%zu (raw=%zu zstd=%zu lz4b=%zu) standalone=%d",
                  path, ms, static_cast<unsigned long long>(selected_.program_id),
                  packages_.size(), dirs_.size(), files_.size(), raw_cnt, zstd_cnt, lz4b_cnt,
                  selected_.standalone_update ? 1 : 0);
    return true;
}

namespace {
constexpr uint64_t GetBaseTitleId(uint64_t tid) { return tid & ~0x1FFFull; }
constexpr uint64_t GetBaseTitleIdWithProgramIndex(uint64_t tid, uint64_t idx) {
    return GetBaseTitleId(tid) + idx;
}
constexpr uint64_t GetSwitch1AppId(uint64_t tid) {
    return ((tid >> 56) == 0x04ull) ? ((tid & 0x00FFFFFFFFFFFFFFull) | 0x0100000000000000ull) : tid;
}
constexpr uint64_t GetEditionProgramId(uint64_t tid) {
    const uint64_t plat = tid >> 56;
    if (plat != 0x01ull && plat != 0x04ull) return 0ull;
    return 0x0400000000000000ull | (GetBaseTitleIdWithProgramIndex(tid, 1ull) & 0x00FFFFFFFFFFFFFFull);
}
bool AsciiEqIgnoreCase(std::string_view a, const char* b, size_t blen) {
    if (a.size() != blen) return false;
    for (size_t i = 0; i < blen; ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + 32u) : ca;
        const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + 32u) : cb;
        if (la != lb) return false;
    }
    return true;
}
} // namespace

uint32_t NupArchive::FindPackageSubdirectory(size_t pkg_idx, const char* path) const {
    if (pkg_idx >= packages_.size() || !path || !path[0]) return kNoDir;
    uint32_t cur = packages_[pkg_idx].root_dir;
    if (cur == kNoDir || cur >= dirs_.size()) return kNoDir;
    const uint32_t dir_cnt = static_cast<uint32_t>(dirs_.size());
    const char* p = path;
    while (*p != '\0') {
        while (*p == '/') ++p;
        if (*p == '\0') break;
        const char* slash = std::strchr(p, '/');
        const size_t seg_len = slash ? static_cast<size_t>(slash - p) : std::strlen(p);
        const DirNode& dn = dirs_[cur];
        uint32_t found = kNoDir;
        for (uint32_t i = 0; i < dn.child_count; ++i) {
            const uint32_t c = children_[dn.first_child + i];
            if (c < dir_cnt) {
                const auto cname = DirName(dirs_[c]);
                if (cname.size() == seg_len && std::memcmp(cname.data(), p, seg_len) == 0) {
                    found = c;
                    break;
                }
            }
        }
        if (found == kNoDir) {
            for (uint32_t i = 0; i < dn.child_count; ++i) {
                const uint32_t c = children_[dn.first_child + i];
                if (c < dir_cnt && AsciiEqIgnoreCase(DirName(dirs_[c]), p, seg_len)) {
                    found = c;
                    break;
                }
            }
        }
        if (found == kNoDir) return kNoDir;
        cur = found;
        if (!slash) break;
        p = slash + 1;
    }
    return cur;
}

std::vector<uint32_t> NupArchive::FindProgramRomFsLayers(uint8_t program_index) const {
    std::vector<uint32_t> layers;
    if (!selected_.ok) return layers;
    const uint64_t app_base = GetBaseTitleId(selected_.program_id);
    const uint64_t sw1_base = GetSwitch1AppId(app_base);
    const uint64_t target_tid = GetBaseTitleIdWithProgramIndex(selected_.program_id, program_index);
    if (target_tid == selected_.program_id) {
        return selected_.romfs_layers;
    }
    size_t sib_base = SIZE_MAX;
    for (size_t i = 0; i < packages_.size(); ++i) {
        if (i == selected_.boot_program_package || i == selected_.boot_base_package) continue;
        if (packages_[i].kind != kPkgBase) continue;
        const uint64_t pbase = GetBaseTitleId(packages_[i].title_id);
        if (pbase != app_base && pbase != sw1_base) continue;
        if (packages_[i].title_id - pbase == program_index) {
            sib_base = i;
            break;
        }
    }
    if (sib_base == SIZE_MAX) {
        // Switch 2 Edition containers (0400...001 layered over a 0100...000 base) serve
        // OpenDataStorageWithProgramIndex(0) from their merged selected_.romfs_layers, and
        // single-program / upgrade containers whose boot_base_package carries program_index
        // should likewise resolve cleanly instead of returning PathNotFound.
        const bool is_sw2_edition = selected_.is_switch2 &&
                                    selected_.program_id == GetEditionProgramId(sw1_base);
        if (is_sw2_edition && program_index == 0u) {
            return selected_.romfs_layers;
        }
        if (selected_.boot_base_package != SIZE_MAX &&
            selected_.boot_base_package < packages_.size()) {
            const uint64_t btid = packages_[selected_.boot_base_package].title_id;
            const uint64_t bbase = GetBaseTitleId(btid);
            if ((bbase == app_base || bbase == sw1_base) && (btid - bbase == program_index)) {
                return selected_.romfs_layers;
            }
        }
        return layers;
    }
    if (packages_[sib_base].romfs_dir != kNoDir) {
        layers.push_back(packages_[sib_base].romfs_dir);
    }
    size_t sib_upd = SIZE_MAX;
    for (size_t u = 0; u < packages_.size(); ++u) {
        if (u == selected_.boot_program_package || packages_[u].kind != kPkgUpdate) continue;
        if (packages_[u].title_id != packages_[sib_base].title_id && packages_[u].title_id != target_tid) continue;
        if (sib_upd == SIZE_MAX || packages_[u].version > packages_[sib_upd].version) sib_upd = u;
    }
    if (sib_upd != SIZE_MAX && packages_[sib_upd].romfs_dir != kNoDir) {
        layers.push_back(packages_[sib_upd].romfs_dir);
    }
    return layers;
}

bool NupArchive::SelectBestProgram() {
    static constexpr const char* kEditionPaths[3] = {"program1", "program/1", "program/program1"};
    auto dir_is_exefs = [&](uint32_t dir_idx) -> bool {
        return dir_idx != kNoDir && FindChildFile(dir_idx, "main") != UINT32_MAX;
    };
    auto read_npdm = [&](uint32_t exefs_dir) -> NpdmInfo {
        if (exefs_dir == kNoDir) return {};
        const uint32_t npdm_idx = FindChildFile(exefs_dir, "main.npdm");
        if (npdm_idx == UINT32_MAX) return {};
        std::vector<uint8_t> bytes;
        if (!ReadFileAll(npdm_idx, bytes)) return {};
        return ParseNpdmBuffer(bytes.data(), bytes.size());
    };
    auto dir_has_file_substr = [&](auto&& self, uint32_t dir_idx, const char* needle) -> bool {
        if (dir_idx == kNoDir || dir_idx >= dirs_.size()) return false;
        const DirNode& dn = dirs_[dir_idx];
        const uint32_t dir_cnt = static_cast<uint32_t>(dirs_.size());
        for (uint32_t i = 0; i < dn.child_count; ++i) {
            const uint32_t c = children_[dn.first_child + i];
            if (c >= dir_cnt) {
                if (FileName(files_[c - dir_cnt]).find(needle) != std::string_view::npos) return true;
            } else if (self(self, c, needle)) {
                return true;
            }
        }
        return false;
    };

    size_t base_idx = SIZE_MAX;
    size_t best_upd_idx = SIZE_MAX;
    for (size_t i = 0; i < packages_.size(); ++i) {
        if (packages_[i].kind == kPkgBase && base_idx == SIZE_MAX) {
            base_idx = i;
        } else if (packages_[i].kind == kPkgUpdate) {
            if (best_upd_idx == SIZE_MAX || packages_[i].version > packages_[best_upd_idx].version) {
                best_upd_idx = i;
            }
        }
    }

    // Prefer a Switch 2 Edition Update package when multiple Update packages exist in one .nup.
    if (best_upd_idx != SIZE_MAX) {
        const NpdmInfo umeta = dir_is_exefs(packages_[best_upd_idx].exefs_dir)
                                   ? read_npdm(packages_[best_upd_idx].exefs_dir)
                                   : NpdmInfo{};
        if (!umeta.is_switch2) {
            const uint64_t seed_id = (packages_[best_upd_idx].title_id != 0ull)
                                         ? packages_[best_upd_idx].title_id
                                         : (base_idx != SIZE_MAX ? packages_[base_idx].title_id : 0ull);
            const uint64_t expected_id = GetEditionProgramId(seed_id);
            if (expected_id != 0ull) {
                size_t best_sw2_upd = SIZE_MAX;
                for (size_t i = 0; i < packages_.size(); ++i) {
                    if (i == best_upd_idx || packages_[i].kind != kPkgUpdate) continue;
                    if (!dir_is_exefs(packages_[i].exefs_dir)) continue;
                    const NpdmInfo cand = read_npdm(packages_[i].exefs_dir);
                    if (cand.ok && cand.is_switch2 && cand.program_id == expected_id) {
                        if (best_sw2_upd == SIZE_MAX || packages_[i].version > packages_[best_sw2_upd].version) {
                            best_sw2_upd = i;
                        }
                    }
                }
                if (best_sw2_upd != SIZE_MAX) {
                    best_upd_idx = best_sw2_upd;
                }
            }
        }
    }

    // Prefer a Switch 2 Edition Base package when multiple Base packages exist in one .nup.
    if (base_idx != SIZE_MAX) {
        const NpdmInfo bmeta = dir_is_exefs(packages_[base_idx].exefs_dir)
                                   ? read_npdm(packages_[base_idx].exefs_dir)
                                   : NpdmInfo{};
        if (!bmeta.is_switch2) {
            const uint64_t expected_id = GetEditionProgramId(packages_[base_idx].title_id);
            if (expected_id != 0ull) {
                for (size_t i = 0; i < packages_.size(); ++i) {
                    if (i == base_idx || packages_[i].kind != kPkgBase) continue;
                    if (!dir_is_exefs(packages_[i].exefs_dir)) continue;
                    const NpdmInfo cand = read_npdm(packages_[i].exefs_dir);
                    if (cand.ok && cand.is_switch2 && cand.program_id == expected_id) {
                        base_idx = i;
                        break;
                    }
                }
            }
        }
    }

    const uint32_t base_exefs = (base_idx != SIZE_MAX && dir_is_exefs(packages_[base_idx].exefs_dir))
                                    ? packages_[base_idx].exefs_dir : kNoDir;
    const uint32_t upd_exefs = (best_upd_idx != SIZE_MAX && dir_is_exefs(packages_[best_upd_idx].exefs_dir))
                                   ? packages_[best_upd_idx].exefs_dir : kNoDir;
    const NpdmInfo base_meta = read_npdm(base_exefs);
    const NpdmInfo upd_meta = read_npdm(upd_exefs);
    const uint64_t base_id = base_meta.ok ? base_meta.program_id
                                          : (base_idx != SIZE_MAX ? packages_[base_idx].title_id : 0ull);

    size_t prog_idx = SIZE_MAX;
    uint32_t chosen_exefs = kNoDir;
    uint64_t chosen_pid = 0ull;
    bool chosen_sw2 = false;
    std::string embedded_path;

    // Check embedded Switch 2 Edition program inside update or base package (program1 / program/1 / program/program1).
    auto try_embedded_edition = [&](size_t pkg_idx, uint64_t seed_id, bool check_upd_meta) {
        if (pkg_idx == SIZE_MAX) return;
        const uint64_t expected_id = GetEditionProgramId(seed_id);
        if (expected_id == 0ull) return;
        const uint64_t legacy_id = GetBaseTitleId(GetSwitch1AppId(expected_id));
        const bool compat_base = (base_exefs == kNoDir && base_id == 0ull) ||
                                 base_id == expected_id ||
                                 (base_id == legacy_id && (!base_meta.ok || !base_meta.is_switch2));
        const bool compat_upd = !check_upd_meta || !upd_meta.ok || upd_meta.program_id == legacy_id;
        if (!compat_base || !compat_upd) return;
        for (const char* ep : kEditionPaths) {
            char sub[64]{};
            std::snprintf(sub, sizeof(sub), "%s/exefs", ep);
            const uint32_t emb = FindPackageSubdirectory(pkg_idx, sub);
            if (dir_is_exefs(emb)) {
                const NpdmInfo em = read_npdm(emb);
                if (em.ok && em.is_switch2 && em.program_id == expected_id) {
                    prog_idx = pkg_idx;
                    chosen_exefs = emb;
                    chosen_pid = expected_id;
                    chosen_sw2 = true;
                    embedded_path = ep;
                    break;
                }
            }
        }
    };
    if (best_upd_idx != SIZE_MAX && (!upd_meta.ok || !upd_meta.is_switch2)) {
        const uint64_t seed_id = (packages_[best_upd_idx].title_id != 0ull)
                                     ? packages_[best_upd_idx].title_id
                                     : base_id;
        try_embedded_edition(best_upd_idx, seed_id, true);
    }
    if (prog_idx == SIZE_MAX && base_idx != SIZE_MAX && (!base_meta.ok || !base_meta.is_switch2) &&
        (best_upd_idx == SIZE_MAX || (!upd_meta.ok || !upd_meta.is_switch2))) {
        try_embedded_edition(base_idx, base_id, false);
    }

    if (prog_idx == SIZE_MAX && upd_exefs != kNoDir) {
        // Protect a Switch 2 base against a Switch 1 update override.
        const bool sw1_upd_over_sw2_base =
            base_exefs != kNoDir && base_meta.ok && base_meta.is_switch2 &&
            upd_meta.ok && !upd_meta.is_switch2 &&
            (upd_meta.program_id >> 56) == 0x01ull &&
            upd_meta.program_id == GetBaseTitleId(upd_meta.program_id) &&
            GetSwitch1AppId(base_id) == upd_meta.program_id + 1ull;
        if (sw1_upd_over_sw2_base) {
            prog_idx = base_idx;
            chosen_exefs = base_exefs;
            chosen_pid = base_id;
            chosen_sw2 = true;
        } else {
            prog_idx = best_upd_idx;
            chosen_exefs = upd_exefs;
            chosen_pid = upd_meta.ok ? upd_meta.program_id
                                     : (base_exefs != kNoDir ? packages_[base_idx].title_id : packages_[best_upd_idx].title_id);
            chosen_sw2 = upd_meta.ok ? upd_meta.is_switch2 : false;
            // Detect embedded_path when update exefs_dir already points to {path}/exefs with no root romfs_dir.
            if (packages_[best_upd_idx].romfs_dir == kNoDir) {
                for (const char* ep : kEditionPaths) {
                    char sub[64]{};
                    std::snprintf(sub, sizeof(sub), "%s/exefs", ep);
                    if (FindPackageSubdirectory(best_upd_idx, sub) == upd_exefs) {
                        embedded_path = ep;
                        break;
                    }
                }
            }
        }
    }

    if (prog_idx == SIZE_MAX && base_exefs != kNoDir) {
        prog_idx = base_idx;
        chosen_exefs = base_exefs;
        chosen_pid = base_id;
        chosen_sw2 = base_meta.ok ? base_meta.is_switch2 : false;
    }
    if (prog_idx == SIZE_MAX) {
        for (size_t i = 0; i < packages_.size(); ++i) {
            if (dir_is_exefs(packages_[i].exefs_dir)) {
                prog_idx = i;
                chosen_exefs = packages_[i].exefs_dir;
                const NpdmInfo m = read_npdm(chosen_exefs);
                chosen_pid = m.ok ? m.program_id : packages_[i].title_id;
                chosen_sw2 = m.ok ? m.is_switch2 : false;
                break;
            }
        }
    }
    if (prog_idx == SIZE_MAX || chosen_exefs == kNoDir) return false;

    size_t boot_base_pkg = base_idx;
    if (packages_[prog_idx].kind == kPkgBase) {
        boot_base_pkg = prog_idx;
    } else {
        for (size_t i = 0; i < packages_.size(); ++i) {
            if (packages_[i].kind == kPkgBase && packages_[i].title_id == chosen_pid) {
                boot_base_pkg = i;
                break;
            }
        }
    }

    selected_.ok = true;
    selected_.is_switch2 = chosen_sw2;
    selected_.exefs_dir = chosen_exefs;
    selected_.program_id = chosen_pid;
    selected_.standalone_update = packages_[prog_idx].standalone_update;
    selected_.embedded_program_path = embedded_path;
    selected_.boot_program_package = prog_idx;
    selected_.boot_base_package = boot_base_pkg;
    selected_.romfs_layers.clear();

    // Avoid overlaying an unrelated sibling program's update RomFS onto boot_base_pkg.
    size_t romfs_upd_idx = best_upd_idx;
    if (romfs_upd_idx != SIZE_MAX && boot_base_pkg != SIZE_MAX && romfs_upd_idx != prog_idx) {
        const uint64_t utid = packages_[romfs_upd_idx].title_id;
        if (utid != chosen_pid) {
            for (size_t i = 0; i < packages_.size(); ++i) {
                if (i != boot_base_pkg && packages_[i].kind == kPkgBase && packages_[i].title_id == utid) {
                    romfs_upd_idx = SIZE_MAX;
                    break;
                }
            }
        }
    }

    if (romfs_upd_idx != SIZE_MAX && packages_[romfs_upd_idx].standalone_update) {
        if (packages_[romfs_upd_idx].romfs_dir != kNoDir) {
            selected_.romfs_layers.push_back(packages_[romfs_upd_idx].romfs_dir);
        }
    } else {
        if (boot_base_pkg != SIZE_MAX && packages_[boot_base_pkg].romfs_dir != kNoDir) {
            selected_.romfs_layers.push_back(packages_[boot_base_pkg].romfs_dir);
        }
        if (romfs_upd_idx != SIZE_MAX && packages_[romfs_upd_idx].romfs_dir != kNoDir) {
            selected_.romfs_layers.push_back(packages_[romfs_upd_idx].romfs_dir);
        }
    }

    // Layer Switch 2 Edition upgrade pack (kPkgAddon) if present.
    const uint64_t own_base = GetBaseTitleId(chosen_pid);
    const uint64_t sw1_base = GetSwitch1AppId(own_base);
    if (chosen_sw2 && sw1_base != own_base) {
        const uint64_t aoc_base = sw1_base + 0x1000ull;
        size_t best_pack = SIZE_MAX;
        for (size_t i = 0; i < packages_.size(); ++i) {
            const auto& pkg = packages_[i];
            if (pkg.kind != kPkgAddon || pkg.romfs_dir == kNoDir ||
                pkg.title_id < aoc_base || pkg.title_id > aoc_base + 0xFFFull ||
                (best_pack != SIZE_MAX && pkg.version <= packages_[best_pack].version)) {
                continue;
            }
            const uint32_t sys_dir = FindPackageSubdirectory(i, "romfs/System");
            const bool has_ver = (sys_dir != kNoDir && FindChildFile(sys_dir, "AoCUpgradeVersion.txt") != UINT32_MAX);
            if (has_ver || dir_has_file_substr(dir_has_file_substr, pkg.romfs_dir, ".Nin_Ounce")) {
                best_pack = i;
            }
        }
        if (best_pack != SIZE_MAX) {
            selected_.romfs_layers.push_back(packages_[best_pack].romfs_dir);
        }
    }

    // Layer embedded Switch 2 Edition RomFS ({embedded_path}/romfs) last so it overrides base/update/pack.
    if (!embedded_path.empty()) {
        char sub[64]{};
        std::snprintf(sub, sizeof(sub), "%s/romfs", embedded_path.c_str());
        const uint32_t emb_romfs = FindPackageSubdirectory(prog_idx, sub);
        if (emb_romfs != kNoDir) {
            selected_.romfs_layers.push_back(emb_romfs);
        }
    }

    // Extract NACP display_version (e.g. "3.0.0") and supported_languages mask for AM HLE.
    selected_.display_version.clear();
    selected_.supported_languages = 0u;
    auto parse_nacp_fields = [&](const uint8_t* data, size_t sz, std::string& ver_out, uint32_t& lang_out) {
        if (ver_out.empty()) {
            ver_out = ControlTitles::DisplayVersion(data, sz);
        }
        if (lang_out == 0u) {
            lang_out = ControlTitles::SupportedLanguages(data, sz);
        }
    };
    auto extract_pkg_nacp_dir = [&](size_t pidx, const char* subdir, std::string& ver_out, uint32_t& lang_out) {
        if (pidx == SIZE_MAX || pidx >= packages_.size()) return;
        const uint32_t cdir = FindPackageSubdirectory(pidx, subdir);
        if (cdir == kNoDir) return;
        const uint32_t fi = FindChildFile(cdir, "control.nacp");
        if (fi == UINT32_MAX) return;
        std::vector<uint8_t> nacp;
        if (!ReadFileAll(fi, nacp)) return;
        parse_nacp_fields(nacp.data(), nacp.size(), ver_out, lang_out);
    };
    auto extract_pkg_meta = [&](size_t pidx, std::string& ver_out, uint32_t& lang_out) {
        if (pidx == SIZE_MAX || pidx >= packages_.size()) return;
        const auto& pr = packages_[pidx];
        constexpr uint32_t kMaxSelectMetaBytes = 4u * 1024u * 1024u;
        if (pr.meta_size == 0u || pr.meta_size > kMaxSelectMetaBytes ||
            pr.meta_offset == 0ull || pr.meta_offset >= file_size_ ||
            pr.meta_size > file_size_ - pr.meta_offset) return;
        std::vector<uint8_t> meta(pr.meta_size);
        if (PreadExact(fd_, pr.meta_offset, meta.data(), meta.size()) != meta.size()) return;
        const MetadataLayout layout = DetectMetadataLayout(meta.data(), meta.size());
        std::string nacp_ver;
        std::string meta_display_ver;
        size_t pos = 0;
        while (pos + 8u <= meta.size()) {
            uint16_t raw_type = 0;
            uint32_t tlv_sz = 0;
            std::memcpy(&raw_type, meta.data() + pos, 2);
            std::memcpy(&tlv_sz, meta.data() + pos + 4, 4);
            pos += 8u;
            if (tlv_sz > meta.size() - pos) break;
            const uint8_t* payload = meta.data() + pos;
            const uint16_t tlv_type = MapMetadataTag(raw_type, payload, tlv_sz, layout);
            if (tlv_type == kMetaNacp) {
                parse_nacp_fields(payload, tlv_sz, nacp_ver, lang_out);
            } else if (tlv_type == kMetaDisplayVersion && meta_display_ver.empty()) {
                meta_display_ver = ParseDisplayVersionString(payload, tlv_sz);
            }
            pos += tlv_sz;
        }
        // Prefer kMetaNacp when non-default; allow kMetaDisplayVersion (packer override) when NACP is missing or stale "1.0.0".
        if (!nacp_ver.empty() && (nacp_ver != "1.0.0" || meta_display_ver.empty())) {
            ver_out = std::move(nacp_ver);
        } else if (!meta_display_ver.empty()) {
            ver_out = std::move(meta_display_ver);
        }
    };
    auto extract_pkg_version_and_lang = [&](size_t pidx, bool allow_embedded) -> std::pair<std::string, uint32_t> {
        std::string ver;
        uint32_t lang = 0u;
        if (pidx == SIZE_MAX || pidx >= packages_.size()) return {ver, lang};
        if (allow_embedded && !embedded_path.empty()) {
            char csub[64]{};
            std::snprintf(csub, sizeof(csub), "%s/control", embedded_path.c_str());
            extract_pkg_nacp_dir(pidx, csub, ver, lang);
        }
        extract_pkg_nacp_dir(pidx, "control", ver, lang);
        std::string meta_ver;
        extract_pkg_meta(pidx, meta_ver, lang);
        if (!meta_ver.empty() && (ver.empty() || ver == "1.0.0")) {
            ver = std::move(meta_ver);
        }
        return {std::move(ver), lang};
    };

    // Score all non-addon packages deterministically so higher-revision updates always win
    // display_version over stale base "1.0.0", while keeping supported_languages independent.
    std::vector<size_t> ver_candidates;
    ver_candidates.reserve(packages_.size());
    for (size_t i = 0; i < packages_.size(); ++i) {
        if (packages_[i].kind == kPkgAddon) continue;
        ver_candidates.push_back(i);
    }
    auto pkg_priority = [&](size_t i) -> std::tuple<uint32_t, int, int, int> {
        const auto& pr = packages_[i];
        const int is_upd_kind = (pr.kind == kPkgUpdate) ? 1 : 0;
        const int is_romfs_upd = (i == romfs_upd_idx) ? 1 : 0;
        const int is_prog = (i == prog_idx) ? 1 : 0;
        return {pr.version, is_upd_kind, is_romfs_upd, is_prog};
    };
    std::stable_sort(ver_candidates.begin(), ver_candidates.end(), [&](size_t a, size_t b) {
        return pkg_priority(a) > pkg_priority(b);
    });
    for (size_t pidx : ver_candidates) {
        auto [ver, lang] = extract_pkg_version_and_lang(pidx, pidx == prog_idx);
        if (selected_.display_version.empty() && !ver.empty()) {
            selected_.display_version = std::move(ver);
        }
        if (selected_.supported_languages == 0u && lang != 0u) {
            selected_.supported_languages = lang;
        }
        if (!selected_.display_version.empty() && selected_.supported_languages != 0u) break;
    }

    selected_.base_romfs_dir = selected_.romfs_layers.empty() ? kNoDir : selected_.romfs_layers.front();
    selected_.overlay_romfs_dir = (selected_.romfs_layers.size() >= 2u) ? selected_.romfs_layers.back() : kNoDir;
    return true;
}

uint32_t NupArchive::FindChildFile(uint32_t dir_idx, const char* name) const {
    if (dir_idx >= dirs_.size() || !name) return UINT32_MAX;
    const DirNode& d = dirs_[dir_idx];
    const uint32_t dir_cnt = static_cast<uint32_t>(dirs_.size());
    for (uint32_t i = 0; i < d.child_count; ++i) {
        const uint32_t c = children_[d.first_child + i];
        if (c >= dir_cnt) {
            const uint32_t fidx = c - dir_cnt;
            if (FileName(files_[fidx]) == name) return fidx;
        }
    }
    return UINT32_MAX;
}

bool NupArchive::DecompressZstdToVector(const FileNode& fn, std::vector<uint8_t>& out) const {
    out.clear();
    if (fn.size == 0) return true;
    if (fn.size > kMaxInMemoryFileSize || fn.size > SIZE_MAX) {
        platform::Log("nup: zstd output size %llu exceeds in-memory cap",
                      static_cast<unsigned long long>(fn.size));
        return false;
    }
    out.resize(static_cast<size_t>(fn.size));

    ZSTD_DCtx* dctx = static_cast<ZSTD_DCtx*>(AcquireDctx());
    if (!dctx) {
        out.clear();
        return false;
    }

    constexpr size_t kChunk = 1024u * 1024u;
    std::vector<uint8_t> in_buf(std::min<size_t>(kChunk, static_cast<size_t>(fn.extent_size)));
    uint64_t in_done = 0;
    size_t out_pos = 0;
    size_t last_res = 1;
    bool ok = true;

    while (in_done < fn.extent_size) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(in_buf.size(), fn.extent_size - in_done));
        if (PreadExact(fd_, fn.extent_offset + in_done, in_buf.data(), take) != take) {
            ok = false;
            break;
        }
        in_done += take;
        ZSTD_inBuffer zin{in_buf.data(), take, 0};
        while (zin.pos < zin.size) {
            const size_t before_in = zin.pos;
            if (out_pos >= out.size()) {
                uint8_t extra[16]{};
                ZSTD_outBuffer zout{extra, sizeof(extra), 0};
                last_res = ZSTD_decompressStream(dctx, &zout, &zin);
                if (ZSTD_isError(last_res) || zout.pos != 0u || zin.pos == before_in) {
                    ok = false;
                    break;
                }
                continue;
            }
            ZSTD_outBuffer zout{out.data(), out.size(), out_pos};
            const size_t before_out = zout.pos;
            last_res = ZSTD_decompressStream(dctx, &zout, &zin);
            if (ZSTD_isError(last_res)) {
                const std::string fn_name(FileName(fn));
                platform::Log("nup: zstd err on %s: %s", fn_name.c_str(), ZSTD_getErrorName(last_res));
                ok = false;
                break;
            }
            out_pos = zout.pos;
            if (zin.pos == before_in && zout.pos == before_out) {
                ok = false;
                break;
            }
        }
        if (!ok) break;
    }
    ReleaseDctx(dctx);
    if (!ok || out_pos != fn.size || last_res != 0) {
        out.clear();
        return false;
    }
    return true;
}


} // namespace mariachii::loader
