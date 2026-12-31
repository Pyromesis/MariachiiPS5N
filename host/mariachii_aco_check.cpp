// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Layer 6C Offline PS5_Mesa RADV/ACO (gfx1030 / PlayStation 5 Oberon) Shader & Hang Gate.
// Compiles SPIR-V modules (standalone .spv or SM86/SM53 corpus entries) through our local
// PS5_Mesa RADV + ACO compiler via amdgpu_noop_drm_shim (zero AMD GPU required), validates
// NIR + ACO IR/RA invariants, collects hardware VGPR/SGPR/Scratch/LDS/CodeSize statistics,
// and runs deterministic static SPIR-V GPU-hang / RADV-hazard checks.

#include <vulkan/vulkan.h>

#include "shader/compiler_interface.h"
#include "shader/compiler_registry.h"
#include "shader/vulkan_float_controls.h"

#include <spirv-tools/libspirv.hpp>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using namespace mariachii;

namespace {

constexpr uint64_t kWorkerArenaSize = 32ull * 1024ull * 1024ull;
constexpr uint64_t kSlot0Base = 0x00100000ull;
constexpr uint64_t kSlot1Base = 0x00500000ull;
constexpr uint64_t kSlot2Base = 0x00900000ull;
constexpr uint64_t kSlot3Base = 0x00D00000ull;
constexpr uint64_t kMaxSlotBytes = 0x00300000ull;
constexpr uint32_t kMaxRdna2LdsBytes = 65536u;
constexpr uint32_t kDefaultMaxScratchBytes = 65536u;
constexpr const char* kAcoCacheHeader = "# mariachii-aco-cache-v2 (key vgprs sgprs scratch lds code max_waves)";

// SPIR-V opcodes & decorations used by static reflector & hazard analyzer.
constexpr uint32_t kSpvMagic = 0x07230203u;
constexpr uint32_t kOpEntryPoint = 15u;
constexpr uint32_t kOpTypeVoid = 19u;
constexpr uint32_t kOpTypeBool = 20u;
constexpr uint32_t kOpTypeInt = 21u;
constexpr uint32_t kOpTypeFloat = 22u;
constexpr uint32_t kOpTypeVector = 23u;
constexpr uint32_t kOpTypeMatrix = 24u;
constexpr uint32_t kOpTypeImage = 25u;
constexpr uint32_t kOpTypeSampler = 26u;
constexpr uint32_t kOpTypeSampledImage = 27u;
constexpr uint32_t kOpTypeArray = 28u;
constexpr uint32_t kOpTypeRuntimeArray = 29u;
constexpr uint32_t kOpTypeStruct = 30u;
constexpr uint32_t kOpTypePointer = 32u;
constexpr uint32_t kOpConstant = 43u;
constexpr uint32_t kOpFunction = 54u;
constexpr uint32_t kOpFunctionEnd = 56u;
constexpr uint32_t kOpVariable = 59u;
constexpr uint32_t kOpLoad = 61u;
constexpr uint32_t kOpAccessChain = 65u;
constexpr uint32_t kOpInBoundsAccessChain = 66u;
constexpr uint32_t kOpDecorate = 71u;
constexpr uint32_t kOpControlBarrier = 224u;
constexpr uint32_t kOpImageAtomicLoad = 231u;
constexpr uint32_t kOpImageAtomicMax = 242u;
constexpr uint32_t kOpLoopMerge = 246u;
constexpr uint32_t kOpSelectionMerge = 247u;
constexpr uint32_t kOpLabel = 248u;
constexpr uint32_t kOpBranch = 249u;
constexpr uint32_t kOpBranchConditional = 250u;
constexpr uint32_t kOpSwitch = 251u;
constexpr uint32_t kOpKill = 252u;
constexpr uint32_t kOpReturn = 253u;
constexpr uint32_t kOpReturnValue = 254u;
constexpr uint32_t kOpUnreachable = 255u;
constexpr uint32_t kOpTerminateInvocation = 4416u;

constexpr uint32_t kScUniformConstant = 0u;
constexpr uint32_t kScInput = 1u;
constexpr uint32_t kScUniform = 2u;
constexpr uint32_t kScOutput = 3u;
constexpr uint32_t kScWorkgroup = 4u;
constexpr uint32_t kScPushConstant = 9u;
constexpr uint32_t kScStorageBuffer = 12u;

constexpr uint32_t kDecBufferBlock = 3u;
constexpr uint32_t kDecArrayStride = 6u;
constexpr uint32_t kDecBuiltIn = 11u;
constexpr uint32_t kDecLocation = 30u;
constexpr uint32_t kDecBinding = 33u;
constexpr uint32_t kDecDescriptorSet = 34u;
constexpr uint32_t kDecNonUniform = 5300u;

// -----------------------------------------------------------------------------
// PS5_Mesa RADV + amdgpu_noop_drm_shim auto-bootstrap
// -----------------------------------------------------------------------------
struct MesaPaths {
    fs::path mesa_root;
    fs::path icd_so;
    fs::path shim_so;
    bool valid() const {
        return fs::is_regular_file(icd_so) && fs::is_regular_file(shim_so);
    }
    std::string Fingerprint(bool validate_aco_ir, bool tier0 = false,
                            const fs::path& checker_exe = {}) const;
};

// Minimal self-contained SHA-256 for deterministic content-addressed ACO cache keys.
class Sha256Hasher {
public:
    Sha256Hasher() { Reset(); }
    void Reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        buf_len_ = 0u;
        total_bits_ = 0ull;
    }
    void Update(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bits_ += static_cast<uint64_t>(len) * 8ull;
        while (len > 0u) {
            const size_t take = std::min(len, 64u - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                Compress(buf_);
                buf_len_ = 0u;
            }
        }
    }
    void UpdateStr(const std::string& s) {
        const uint32_t n = static_cast<uint32_t>(s.size());
        Update(&n, sizeof(n));
        if (!s.empty()) Update(s.data(), s.size());
    }
    bool UpdateFile(const fs::path& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        char chunk[65536];
        while (ifs) {
            ifs.read(chunk, sizeof(chunk));
            const std::streamsize n = ifs.gcount();
            if (n > 0) Update(chunk, static_cast<size_t>(n));
        }
        return !ifs.bad();
    }
    void UpdateSpv(const std::vector<uint32_t>& words) {
        const uint32_t n = static_cast<uint32_t>(words.size());
        Update(&n, sizeof(n));
        if (!words.empty()) Update(words.data(), words.size() * sizeof(uint32_t));
    }
    std::string HexDigest() {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            std::memset(buf_ + buf_len_, 0, 64u - buf_len_);
            Compress(buf_);
            buf_len_ = 0u;
        }
        std::memset(buf_ + buf_len_, 0, 56u - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((total_bits_ >> (56 - i * 8)) & 0xFFu);
        }
        Compress(buf_);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64u, '0');
        for (int i = 0; i < 8; ++i) {
            for (int b = 0; b < 8; ++b) {
                out[static_cast<size_t>(i * 8 + b)] = kHex[(h_[i] >> (28 - b * 4)) & 0xFu];
            }
        }
        return out;
    }

private:
    static uint32_t Rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
    void Compress(const uint8_t block[64]) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = Rotr(w[i - 15], 7u) ^ Rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
            const uint32_t s1 = Rotr(w[i - 2], 17u) ^ Rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = Rotr(e, 6u) ^ Rotr(e, 11u) ^ Rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = Rotr(a, 2u) ^ Rotr(a, 13u) ^ Rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }
    uint32_t h_[8]{};
    uint8_t buf_[64]{};
    size_t buf_len_ = 0u;
    uint64_t total_bits_ = 0ull;
};

std::string MesaPaths::Fingerprint(bool validate_aco_ir, bool tier0,
                                   const fs::path& checker_exe) const {
    Sha256Hasher h;
    h.UpdateStr("aco-cache-v2");
    h.UpdateStr(validate_aco_ir ? "ir1" : "ir0");
    h.UpdateStr(tier0 ? "tier0" : "tier1");
    h.UpdateStr("gfx1030");
    const bool ok_icd = h.UpdateFile(icd_so);
    const bool ok_shim = h.UpdateFile(shim_so);
    fs::path self_exe = checker_exe;
    if (self_exe.empty()) {
        std::error_code ec;
        self_exe = fs::read_symlink("/proc/self/exe", ec);
    }
    const bool ok_self = !self_exe.empty() && h.UpdateFile(self_exe);
    if (!ok_icd || !ok_shim || !ok_self) {
        return std::string("aco-cache-v2-incomplete|") + (validate_aco_ir ? "ir1" : "ir0") +
               "|" + (tier0 ? "tier0" : "tier1");
    }
    return "aco-cache-v2|" + h.HexDigest();
}

bool IsMissingPeerError(const std::string& err) {
    return err == "missing vs peer" || err == "missing mesh/fs peer";
}

MesaPaths LocatePs5Mesa(const char* argv0) {
    std::vector<fs::path> candidates;
    if (const char* env_dir = std::getenv("MARIACHII_PS5_MESA_DIR"); env_dir && env_dir[0]) {
        candidates.emplace_back(env_dir);
    }
    std::error_code ec;
    fs::path exe = fs::weakly_canonical(fs::path(argv0 ? argv0 : "."), ec);
    if (!ec) {
        // build-host/mariachii-aco-check -> repo_root/../PS5_Mesa
        candidates.push_back(exe.parent_path().parent_path().parent_path() / "PS5_Mesa");
    }
    candidates.push_back(fs::current_path(ec).parent_path() / "PS5_Mesa");
    candidates.push_back(fs::current_path(ec) / "../PS5_Mesa");

    for (const auto& root : candidates) {
        MesaPaths mp;
        mp.mesa_root = fs::weakly_canonical(root, ec);
        if (ec) continue;
        mp.icd_so = mp.mesa_root / "build-host/src/amd/vulkan/libvulkan_radeon.so";
        mp.shim_so = mp.mesa_root / "build-shim/src/amd/drm-shim/libamdgpu_noop_drm_shim.so";
        if (mp.valid()) return mp;
    }
    return {};
}

void MaybeReexecWithPs5Mesa(int argc, char** argv, const MesaPaths& mp) {
    if (!mp.valid()) return;
    if (const char* already = std::getenv("MARIACHII_ACO_REEXEC"); already && std::strcmp(already, "1") == 0) {
        return;
    }
    bool want_validate_ir = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-reexec") == 0 ||
            std::strcmp(argv[i], "--help") == 0 ||
            std::strcmp(argv[i], "-h") == 0) {
            return;
        }
        if (std::strcmp(argv[i], "--self-test") == 0 ||
            std::strcmp(argv[i], "--validate-aco-ir") == 0 ||
            std::strcmp(argv[i], "--spv") == 0) {
            want_validate_ir = true;
        }
    }
    // Write a tiny ICD JSON in /tmp pointing to our local PS5_Mesa libvulkan_radeon.so.
    const std::string icd_path = "/tmp/mariachii_aco_icd_" + std::to_string(getpid()) + ".json";
    {
        std::ofstream ofs(icd_path, std::ios::trunc);
        if (!ofs) return;
        ofs << "{\n"
            << "  \"file_format_version\": \"1.0.1\",\n"
            << "  \"ICD\": {\n"
            << "    \"api_version\": \"1.4.354\",\n"
            << "    \"library_arch\": \"64\",\n"
            << "    \"library_path\": \"" << mp.icd_so.string() << "\"\n"
            << "  }\n"
            << "}\n";
    }
    setenv("MARIACHII_ACO_REEXEC", "1", 1);
    setenv("MARIACHII_ACO_TEMP_ICD", icd_path.c_str(), 1);
    setenv("LD_PRELOAD", mp.shim_so.c_str(), 1);
    setenv("AMDGPU_GPU_ID", "navi21", 1);
    setenv("VK_DRIVER_FILES", icd_path.c_str(), 1);
    setenv("VK_ICD_FILENAMES", icd_path.c_str(), 1);
    setenv("VK_LOADER_LAYERS_DISABLE", "~implicit~", 1);
    if (want_validate_ir) {
        setenv("ACO_DEBUG", "validateir,validatera", 1);
    } else {
        unsetenv("ACO_DEBUG");
    }
    // Keep Mesa shader disk cache disabled so every sweep exercises real ACO compilation.
    setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);

    std::vector<char*> args(static_cast<size_t>(argc) + 1u);
    for (int i = 0; i < argc; ++i) args[static_cast<size_t>(i)] = argv[i];
    args[static_cast<size_t>(argc)] = nullptr;
    execv("/proc/self/exe", args.data());
}

void CleanupTempIcd() {
    if (const char* p = std::getenv("MARIACHII_ACO_TEMP_ICD"); p && p[0]) {
        std::error_code ec;
        fs::remove(p, ec);
    }
}

// -----------------------------------------------------------------------------
// Static SPIR-V Reflector & Deterministic RDNA2 / RADV Hang-Hazard Analyzer
// -----------------------------------------------------------------------------
struct ReflectedBinding {
    uint32_t set = 0u;
    uint32_t binding = 0u;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    uint32_t count = 1u;
    bool runtime_array = false;
};

struct SpirvReflection {
    uint32_t exec_model = 0xFFFFFFFFu; // 0=Vertex, 3=Geometry, 4=Fragment, 5=GLCompute
    std::vector<ReflectedBinding> bindings;
    std::map<uint32_t, VkFormat> vs_inputs;
    std::map<uint32_t, VkFormat> fs_outputs;
    uint32_t push_constant_bytes = 0u;
    uint32_t static_workgroup_bytes = 0u;
    uint32_t nonuniform_warnings = 0u;
    std::vector<std::string> hazards;
};

struct SpvTypeInfo {
    uint32_t op = 0u;
    uint32_t elem_type = 0u;
    uint32_t width_or_count = 0u;
    uint32_t is_signed = 0u;
    uint32_t img_dim = 0u;
    uint32_t img_sampled = 0u;
    uint32_t img_fmt = 0u;
    uint32_t ptr_sc = 0u;
    std::vector<uint32_t> members;
};

bool IsAtomicSafeImageFormat(uint32_t fmt) {
    // SPIR-V ImageFormat enum: 0=Unknown, 3=R32f, 24=R32i, 33=R32ui, 40=R64ui, 41=R64i
    return fmt == 0u || fmt == 3u || fmt == 24u || fmt == 33u || fmt == 40u || fmt == 41u;
}

uint64_t ComputeTypeBytes(uint32_t tid, const std::unordered_map<uint32_t, SpvTypeInfo>& types,
                          const std::unordered_map<uint32_t, uint64_t>& consts,
                          const std::unordered_map<uint32_t, uint32_t>& array_strides,
                          int depth = 0) {
    if (depth > 16) return 0ull;
    auto it = types.find(tid);
    if (it == types.end()) return 0ull;
    const auto& t = it->second;
    switch (t.op) {
    case kOpTypeBool: return 4ull;
    case kOpTypeInt:
    case kOpTypeFloat:
        return std::max<uint64_t>(1ull, t.width_or_count / 8ull);
    case kOpTypeVector:
        return ComputeTypeBytes(t.elem_type, types, consts, array_strides, depth + 1) * t.width_or_count;
    case kOpTypeMatrix:
        return ComputeTypeBytes(t.elem_type, types, consts, array_strides, depth + 1) * t.width_or_count;
    case kOpTypeArray: {
        auto cit = consts.find(t.width_or_count);
        const uint64_t len = (cit != consts.end()) ? cit->second : 0ull;
        auto sit = array_strides.find(tid);
        const uint64_t elem = (sit != array_strides.end() && sit->second > 0u)
                                  ? static_cast<uint64_t>(sit->second)
                                  : ComputeTypeBytes(t.elem_type, types, consts, array_strides, depth + 1);
        return elem * len;
    }
    case kOpTypeStruct: {
        uint64_t sum = 0ull;
        for (uint32_t m : t.members) {
            sum += ComputeTypeBytes(m, types, consts, array_strides, depth + 1);
        }
        return sum;
    }
    default:
        return 0ull;
    }
}

SpirvReflection ReflectAndAnalyzeSpirv(const std::vector<uint32_t>& spv) {
    SpirvReflection out{};
    if (spv.size() < 6u || spv[0] != kSpvMagic) {
        out.hazards.push_back("invalid_spirv_header");
        return out;
    }

    std::unordered_map<uint32_t, SpvTypeInfo> types;
    std::unordered_map<uint32_t, uint64_t> consts;
    std::unordered_map<uint32_t, uint32_t> dec_set;
    std::unordered_map<uint32_t, uint32_t> dec_binding;
    std::unordered_map<uint32_t, uint32_t> dec_loc;
    std::unordered_map<uint32_t, uint32_t> dec_array_stride;
    std::unordered_set<uint32_t> dec_builtin;
    std::unordered_set<uint32_t> dec_buffer_block;
    std::unordered_set<uint32_t> dec_nonuniform;

    struct VarInfo {
        uint32_t id = 0u;
        uint32_t ptr_type = 0u;
        uint32_t sc = 0u;
    };
    std::vector<VarInfo> vars;
    std::unordered_map<uint32_t, uint32_t> id_result_type;
    std::unordered_map<uint32_t, uint32_t> var_sc;
    std::unordered_map<uint32_t, uint32_t> id_origin_var;

    // Pass 1: header declarations, types, decorations, global variables.
    for (size_t i = 5u; i < spv.size();) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size()) {
            out.hazards.push_back("truncated_spirv_instruction");
            return out;
        }
        if (op == kOpEntryPoint && wc >= 2u && out.exec_model == 0xFFFFFFFFu) {
            out.exec_model = spv[i + 1u];
        } else if (op == kOpDecorate && wc >= 3u) {
            const uint32_t tid = spv[i + 1u];
            const uint32_t dec = spv[i + 2u];
            if (dec == kDecDescriptorSet && wc >= 4u) dec_set[tid] = spv[i + 3u];
            else if (dec == kDecBinding && wc >= 4u) dec_binding[tid] = spv[i + 3u];
            else if (dec == kDecLocation && wc >= 4u) dec_loc[tid] = spv[i + 3u];
            else if (dec == kDecArrayStride && wc >= 4u) dec_array_stride[tid] = spv[i + 3u];
            else if (dec == kDecBuiltIn) dec_builtin.insert(tid);
            else if (dec == kDecBufferBlock) dec_buffer_block.insert(tid);
            else if (dec == kDecNonUniform) dec_nonuniform.insert(tid);
        } else if (op == kOpTypeVoid && wc >= 2u) {
            types[spv[i + 1u]] = {op, 0u, 0u, 0u, 0u, 0u, 0u, 0u, {}};
        } else if (op == kOpTypeBool && wc >= 2u) {
            types[spv[i + 1u]] = {op, 0u, 32u, 0u, 0u, 0u, 0u, 0u, {}};
        } else if (op == kOpTypeInt && wc >= 4u) {
            types[spv[i + 1u]] = {op, 0u, spv[i + 2u], spv[i + 3u], 0u, 0u, 0u, 0u, {}};
        } else if (op == kOpTypeFloat && wc >= 3u) {
            types[spv[i + 1u]] = {op, 0u, spv[i + 2u], 0u, 0u, 0u, 0u, 0u, {}};
        } else if (op == kOpTypeVector && wc >= 4u) {
            types[spv[i + 1u]] = {op, spv[i + 2u], spv[i + 3u], 0u, 0u, 0u, 0u, 0u, {}};
        } else if (op == kOpTypeMatrix && wc >= 4u) {
            types[spv[i + 1u]] = {op, spv[i + 2u], spv[i + 3u], 0u, 0u, 0u, 0u, 0u, {}};
        } else if (op == kOpTypeImage && wc >= 9u) {
            types[spv[i + 1u]] = {op, spv[i + 2u], 0u, 0u, spv[i + 3u], spv[i + 7u], spv[i + 8u], 0u, {}};
        } else if (op == kOpTypeSampler && wc >= 2u) {
            types[spv[i + 1u]] = {op, 0u, 0u, 0u, 0u, 0u, 0u, 0u, {}};
        } else if (op == kOpTypeSampledImage && wc >= 3u) {
            types[spv[i + 1u]] = {op, spv[i + 2u], 0u, 0u, 0u, 0u, 0u, 0u, {}};
        } else if (op == kOpTypeArray && wc >= 4u) {
            types[spv[i + 1u]] = {op, spv[i + 2u], spv[i + 3u], 0u, 0u, 0u, 0u, 0u, {}};
        } else if (op == kOpTypeRuntimeArray && wc >= 3u) {
            types[spv[i + 1u]] = {op, spv[i + 2u], 0u, 0u, 0u, 0u, 0u, 0u, {}};
        } else if (op == kOpTypeStruct && wc >= 2u) {
            SpvTypeInfo ti{};
            ti.op = op;
            for (uint32_t m = 2u; m < wc; ++m) ti.members.push_back(spv[i + m]);
            types[spv[i + 1u]] = std::move(ti);
        } else if (op == kOpTypePointer && wc >= 4u) {
            types[spv[i + 1u]] = {op, spv[i + 3u], 0u, 0u, 0u, 0u, 0u, spv[i + 2u], {}};
        } else if (op == kOpConstant && wc >= 4u) {
            uint64_t val = spv[i + 3u];
            if (wc >= 5u) val |= (static_cast<uint64_t>(spv[i + 4u]) << 32);
            consts[spv[i + 2u]] = val;
            id_result_type[spv[i + 2u]] = spv[i + 1u];
        } else if (op == kOpVariable && wc >= 4u) {
            vars.push_back({spv[i + 2u], spv[i + 1u], spv[i + 3u]});
            id_result_type[spv[i + 2u]] = spv[i + 1u];
            var_sc[spv[i + 2u]] = spv[i + 3u];
            id_origin_var[spv[i + 2u]] = spv[i + 2u];
        } else if (op == kOpFunction) {
            break;
        }
        i += wc;
    }

    auto format_for_type = [&](uint32_t tid) -> VkFormat {
        auto it = types.find(tid);
        if (it == types.end()) return VK_FORMAT_R32G32B32A32_SFLOAT;
        uint32_t base = tid;
        if (it->second.op == kOpTypeVector) base = it->second.elem_type;
        auto bit = types.find(base);
        if (bit == types.end()) return VK_FORMAT_R32G32B32A32_SFLOAT;
        if (bit->second.op == kOpTypeInt) {
            return bit->second.is_signed ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_UINT;
        }
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    };

    // Reflect descriptors, push constants, vertex inputs, fragment outputs, and Workgroup LDS size.
    uint64_t wg_bytes = 0ull;
    for (const auto& v : vars) {
        auto pit = types.find(v.ptr_type);
        if (pit == types.end()) continue;
        const uint32_t pointee = pit->second.elem_type;

        if (v.sc == kScWorkgroup) {
            wg_bytes += ComputeTypeBytes(pointee, types, consts, dec_array_stride);
            continue;
        }
        if (v.sc == kScPushConstant) {
            const uint64_t b = ComputeTypeBytes(pointee, types, consts, dec_array_stride);
            out.push_constant_bytes = std::max<uint32_t>(out.push_constant_bytes, static_cast<uint32_t>(std::min<uint64_t>(b, 256ull)));
            continue;
        }
        if (v.sc == kScInput && out.exec_model == 0u && !dec_builtin.count(v.id)) {
            auto lit = dec_loc.find(v.id);
            if (lit != dec_loc.end()) out.vs_inputs[lit->second] = format_for_type(pointee);
            continue;
        }
        if (v.sc == kScOutput && out.exec_model == 4u && !dec_builtin.count(v.id)) {
            auto lit = dec_loc.find(v.id);
            if (lit != dec_loc.end()) {
                const VkFormat fmt = format_for_type(pointee);
                out.fs_outputs[lit->second] = (fmt == VK_FORMAT_R32G32B32A32_SFLOAT)
                                                  ? VK_FORMAT_R16G16B16A16_SFLOAT
                                                  : fmt;
            }
            continue;
        }
        if (v.sc == kScUniformConstant || v.sc == kScUniform || v.sc == kScStorageBuffer) {
            auto bit = dec_binding.find(v.id);
            if (bit == dec_binding.end()) continue;
            ReflectedBinding rb{};
            rb.set = dec_set.count(v.id) ? dec_set[v.id] : 0u;
            rb.binding = bit->second;

            uint32_t elem = pointee;
            auto tit = types.find(elem);
            if (tit != types.end() && tit->second.op == kOpTypeArray) {
                auto cit = consts.find(tit->second.width_or_count);
                rb.count = (cit != consts.end() && cit->second > 0ull)
                               ? static_cast<uint32_t>(std::min<uint64_t>(cit->second, 65536ull))
                               : 1u;
                elem = tit->second.elem_type;
                tit = types.find(elem);
            } else if (tit != types.end() && tit->second.op == kOpTypeRuntimeArray) {
                rb.runtime_array = true;
                elem = tit->second.elem_type;
                tit = types.find(elem);
            }

            if (v.sc == kScStorageBuffer) {
                rb.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            } else if (v.sc == kScUniform) {
                rb.type = dec_buffer_block.count(elem) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                                       : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            } else if (tit != types.end()) {
                if (tit->second.op == kOpTypeSampler) {
                    rb.type = VK_DESCRIPTOR_TYPE_SAMPLER;
                } else if (tit->second.op == kOpTypeSampledImage) {
                    rb.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                } else if (tit->second.op == kOpTypeImage) {
                    const bool is_buf = (tit->second.img_dim == 5u);
                    const bool is_storage = (tit->second.img_sampled == 2u);
                    if (is_buf) {
                        rb.type = is_storage ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                                             : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
                    } else {
                        rb.type = is_storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                             : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                    }
                }
            }
            if (rb.runtime_array) {
                rb.count = (rb.type == VK_DESCRIPTOR_TYPE_SAMPLER) ? 4096u : 65536u;
            }
            out.bindings.push_back(rb);
        }
    }
    out.static_workgroup_bytes = static_cast<uint32_t>(std::min<uint64_t>(wg_bytes, UINT32_MAX));
    if (wg_bytes > kMaxRdna2LdsBytes) {
        out.hazards.push_back("workgroup_lds_overflow(" + std::to_string(wg_bytes) + ">" +
                              std::to_string(kMaxRdna2LdsBytes) + ")");
    }

    // Pass 2: Function CFG & instruction hazard checks (infinite loops, invalid OpImageAtomic*,
    //         workgroup barriers inside conditional branches).
    struct BlockInfo {
        uint32_t id = 0u;
        uint32_t loop_merge = 0u;
        uint32_t selection_merge = 0u;
        uint32_t term_op = 0u;
        std::vector<uint32_t> succs;
        bool has_wg_barrier = false;
    };

    bool in_func = false;
    std::vector<BlockInfo> blocks;
    std::unordered_map<uint32_t, size_t> block_idx;
    std::unordered_set<uint32_t> invalid_atomic_reported;

    auto flush_function_checks = [&]() {
        if (blocks.empty()) return;
        // 1. Check every OpLoopMerge for at least one reachable exit from the loop body.
        for (size_t bi = 0u; bi < blocks.size(); ++bi) {
            const uint32_t merge_id = blocks[bi].loop_merge;
            if (merge_id == 0u) continue;
            std::unordered_set<uint32_t> visited;
            std::vector<uint32_t> work;
            work.push_back(blocks[bi].id);
            visited.insert(blocks[bi].id);
            bool has_exit = false;
            while (!work.empty()) {
                const uint32_t cur = work.back();
                work.pop_back();
                auto it = block_idx.find(cur);
                if (it == block_idx.end()) continue;
                const auto& blk = blocks[it->second];
                if (blk.term_op == kOpReturn || blk.term_op == kOpReturnValue ||
                    blk.term_op == kOpKill || blk.term_op == kOpTerminateInvocation ||
                    blk.term_op == kOpUnreachable) {
                    has_exit = true;
                    break;
                }
                for (uint32_t s : blk.succs) {
                    if (s == merge_id) {
                        has_exit = true;
                        break;
                    }
                    if (!visited.count(s)) {
                        visited.insert(s);
                        work.push_back(s);
                    }
                }
                if (has_exit) break;
            }
            if (!has_exit) {
                out.hazards.push_back("unbounded_loop(header=%" + std::to_string(blocks[bi].id) +
                                      ",merge=%" + std::to_string(merge_id) + ")");
            }
        }
        blocks.clear();
        block_idx.clear();
    };

    BlockInfo* cur_blk = nullptr;
    for (size_t i = 5u; i < spv.size();) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size()) break;

        if (op == kOpFunction) {
            in_func = true;
            blocks.clear();
            block_idx.clear();
            cur_blk = nullptr;
        } else if (op == kOpFunctionEnd) {
            flush_function_checks();
            in_func = false;
            cur_blk = nullptr;
        } else if (in_func) {
            if (op == kOpLabel && wc >= 2u) {
                BlockInfo bi{};
                bi.id = spv[i + 1u];
                block_idx[bi.id] = blocks.size();
                blocks.push_back(std::move(bi));
                cur_blk = &blocks.back();
            } else if (cur_blk != nullptr) {
                if (op == kOpLoopMerge && wc >= 3u) {
                    cur_blk->loop_merge = spv[i + 1u];
                } else if (op == kOpSelectionMerge && wc >= 2u) {
                    cur_blk->selection_merge = spv[i + 1u];
                } else if (op == kOpBranch && wc >= 2u) {
                    cur_blk->term_op = op;
                    cur_blk->succs.push_back(spv[i + 1u]);
                } else if (op == kOpBranchConditional && wc >= 4u) {
                    cur_blk->term_op = op;
                    cur_blk->succs.push_back(spv[i + 2u]);
                    cur_blk->succs.push_back(spv[i + 3u]);
                } else if (op == kOpSwitch && wc >= 3u) {
                    cur_blk->term_op = op;
                    cur_blk->succs.push_back(spv[i + 2u]);
                    for (uint32_t k = 4u; k < wc; k += 2u) cur_blk->succs.push_back(spv[i + k]);
                } else if (op == kOpReturn || op == kOpReturnValue || op == kOpKill ||
                           op == kOpTerminateInvocation || op == kOpUnreachable) {
                    cur_blk->term_op = op;
                } else if (op == kOpControlBarrier && wc >= 4u) {
                    // Track Workgroup execution-scope barriers (Scope::Workgroup == 2).
                    auto cit = consts.find(spv[i + 1u]);
                    if (cit != consts.end() && cit->second == 2ull) {
                        cur_blk->has_wg_barrier = true;
                    }
                } else if ((op == kOpAccessChain || op == kOpInBoundsAccessChain) && wc >= 4u) {
                    const uint32_t res_id = spv[i + 2u];
                    id_result_type[res_id] = spv[i + 1u];
                    auto oit = id_origin_var.find(spv[i + 3u]);
                    if (oit != id_origin_var.end()) {
                        id_origin_var[res_id] = oit->second;
                        auto scit = var_sc.find(oit->second);
                        if (scit != var_sc.end() && scit->second == kScUniformConstant && wc >= 5u) {
                            const uint32_t idx_id = spv[i + 4u];
                            if (!consts.count(idx_id) && !dec_nonuniform.count(idx_id) && !dec_nonuniform.count(res_id)) {
                                ++out.nonuniform_warnings;
                            }
                        }
                    }
                } else if (op == kOpLoad && wc >= 4u) {
                    id_result_type[spv[i + 2u]] = spv[i + 1u];
                    auto oit = id_origin_var.find(spv[i + 3u]);
                    if (oit != id_origin_var.end()) id_origin_var[spv[i + 2u]] = oit->second;
                } else if (op >= kOpImageAtomicLoad && op <= kOpImageAtomicMax && wc >= 4u) {
                    // Operand 3 is the TexelPointer (OpImageTexelPointer -> pointer to texel of image var).
                    const uint32_t ptr_id = spv[i + 3u];
                    auto oit = id_origin_var.find(ptr_id);
                    uint32_t img_tid = 0u;
                    if (oit != id_origin_var.end()) {
                        auto vrt = id_result_type.find(oit->second);
                        if (vrt != id_result_type.end()) {
                            auto pti = types.find(vrt->second);
                            if (pti != types.end() && pti->second.op == kOpTypePointer) {
                                uint32_t elem = pti->second.elem_type;
                                auto eti = types.find(elem);
                                if (eti != types.end() &&
                                    (eti->second.op == kOpTypeArray || eti->second.op == kOpTypeRuntimeArray)) {
                                    elem = eti->second.elem_type;
                                }
                                img_tid = elem;
                            }
                        }
                    }
                    if (img_tid != 0u) {
                        auto iti = types.find(img_tid);
                        if (iti != types.end() && iti->second.op == kOpTypeImage) {
                            const bool bad_sampled = (iti->second.img_sampled != 2u);
                            const bool bad_dim = (iti->second.img_dim == 6u); // SubpassData
                            const bool bad_fmt = !IsAtomicSafeImageFormat(iti->second.img_fmt);
                            if ((bad_sampled || bad_dim || bad_fmt) && !invalid_atomic_reported.count(img_tid)) {
                                invalid_atomic_reported.insert(img_tid);
                                out.hazards.push_back("invalid_image_atomic(dim=" + std::to_string(iti->second.img_dim) +
                                                      ",sampled=" + std::to_string(iti->second.img_sampled) +
                                                      ",fmt=" + std::to_string(iti->second.img_fmt) + ")");
                            }
                        }
                    }
                } else if (op == 67u && wc >= 4u) {
                    // OpImageTexelPointer: result_id = spv[i+2], image_ptr = spv[i+3]
                    id_result_type[spv[i + 2u]] = spv[i + 1u];
                    auto oit = id_origin_var.find(spv[i + 3u]);
                    if (oit != id_origin_var.end()) id_origin_var[spv[i + 2u]] = oit->second;
                }
            }
        }
        i += wc;
    }

    return out;
}

// -----------------------------------------------------------------------------
// PS5_Mesa RADV/ACO (gfx1030) Pipeline Compiler & Hardware Stat Reader
// -----------------------------------------------------------------------------
struct AcoStats {
    uint32_t vgprs = 0u;
    uint32_t sgprs = 0u;
    uint32_t scratch_bytes = 0u;
    uint32_t lds_bytes = 0u;
    uint32_t code_bytes = 0u;
    uint32_t max_waves = 0u;
};

struct AcoDevice {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    std::string device_name;
    bool is_ps5_radv = false;
    bool has_exec_props = false;
    bool tier0 = false;
    PFN_vkGetPipelineExecutablePropertiesKHR pfn_get_exec_props = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR pfn_get_exec_stats = nullptr;

    // Minimal dummy VS & FS SPIR-V for pairing standalone graphics stages.
    VkShaderModule dummy_vs = VK_NULL_HANDLE;
    VkShaderModule dummy_fs = VK_NULL_HANDLE;
    VkPipelineCache pipe_cache = VK_NULL_HANDLE;

    bool Init(bool self_test) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "mariachii-aco-check";
        app.apiVersion = VK_API_VERSION_1_3;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        const char* debug_utils = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
        if (self_test) {
            ici.enabledExtensionCount = 1;
            ici.ppEnabledExtensionNames = &debug_utils;
        }
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
            std::fprintf(stderr, "aco-check: vkCreateInstance failed\n");
            return false;
        }

        uint32_t pd_cnt = 0u;
        vkEnumeratePhysicalDevices(instance, &pd_cnt, nullptr);
        if (pd_cnt == 0u) {
            std::fprintf(stderr, "aco-check: no Vulkan physical devices available\n");
            return false;
        }
        std::vector<VkPhysicalDevice> pds(pd_cnt);
        vkEnumeratePhysicalDevices(instance, &pd_cnt, pds.data());
        phys = pds[0];
        for (VkPhysicalDevice pd : pds) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(pd, &p);
            if (std::strstr(p.deviceName, "RADV") != nullptr ||
                std::strstr(p.deviceName, "PlayStation 5") != nullptr) {
                phys = pd;
                break;
            }
        }

        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        device_name = props.deviceName;
        is_ps5_radv = (std::strstr(props.deviceName, "RADV") != nullptr ||
                       std::strstr(props.deviceName, "PlayStation 5") != nullptr);

        VkPhysicalDeviceVulkan12Properties fp{};
        fp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
        VkPhysicalDeviceProperties2 caps{};
        caps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        caps.pNext = &fp;
        vkGetPhysicalDeviceProperties2(phys, &caps);
        shader::SetHostShaderProfile(64u, true);
        shader::SetHostFloatControls(shader::FloatControlsFor(fp));

        uint32_t dev_ext_cnt = 0u;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &dev_ext_cnt, nullptr);
        std::vector<VkExtensionProperties> dev_exts(dev_ext_cnt);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &dev_ext_cnt, dev_exts.data());
        auto has_ext = [&](const char* name) {
            for (const auto& e : dev_exts) {
                if (std::strcmp(e.extensionName, name) == 0) return true;
            }
            return false;
        };

        std::vector<const char*> req_exts;
        const bool has_xfb = has_ext(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
        const bool has_mr = has_ext(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
        const bool has_wme = has_ext(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
        const bool has_clk = has_ext(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
        const bool has_ia64 = has_ext(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
        const bool has_af = has_ext(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
        has_exec_props = has_ext(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
#ifdef VK_KHR_fragment_shader_barycentric
        const bool has_fb = has_ext(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
#endif
        if (has_exec_props) req_exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        if (has_xfb) req_exts.push_back(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
        if (has_mr) req_exts.push_back(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
        if (has_wme) req_exts.push_back(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
        if (has_clk) req_exts.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
        if (has_ia64) req_exts.push_back(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
        if (has_af) req_exts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
#ifdef VK_KHR_fragment_shader_barycentric
        if (has_fb) req_exts.push_back(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
#endif

        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR f_ep{};
        f_ep.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        VkPhysicalDeviceTransformFeedbackFeaturesEXT f_xfb{};
        f_xfb.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT;
        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR f_mr{};
        f_mr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR f_wme{};
        f_wme.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
        VkPhysicalDeviceShaderClockFeaturesKHR f_clk{};
        f_clk.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
        VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT f_ia64{};
        f_ia64.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT;
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT f_af{};
        f_af.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
#ifdef VK_KHR_fragment_shader_barycentric
        VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR f_fb{};
        f_fb.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR;
#endif
        VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

        void** tail = &f2.pNext;
        auto chain = [&](void* s, void** next_slot) {
            *tail = s;
            tail = next_slot;
        };
        chain(&f11, &f11.pNext);
        chain(&f12, &f12.pNext);
        chain(&f13, &f13.pNext);
        if (has_exec_props) chain(&f_ep, &f_ep.pNext);
        if (has_xfb) chain(&f_xfb, &f_xfb.pNext);
        if (has_mr) chain(&f_mr, &f_mr.pNext);
        if (has_wme) chain(&f_wme, &f_wme.pNext);
        if (has_clk) chain(&f_clk, &f_clk.pNext);
        if (has_ia64) chain(&f_ia64, &f_ia64.pNext);
        if (has_af) chain(&f_af, &f_af.pNext);
#ifdef VK_KHR_fragment_shader_barycentric
        if (has_fb) chain(&f_fb, &f_fb.pNext);
#endif
        vkGetPhysicalDeviceFeatures2(phys, &f2);

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0u;
        qci.queueCount = 1u;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1u;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(req_exts.size());
        dci.ppEnabledExtensionNames = req_exts.empty() ? nullptr : req_exts.data();
        if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) {
            std::fprintf(stderr, "aco-check: vkCreateDevice failed on %s\n", device_name.c_str());
            return false;
        }
        if (has_exec_props) {
            pfn_get_exec_props = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
                vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR"));
            pfn_get_exec_stats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
                vkGetDeviceProcAddr(device, "vkGetPipelineExecutableStatisticsKHR"));
        }

        // Build minimal dummy VS and FS modules for compiling standalone stages.
        const auto vs_words = MakeMinimalVsSpirv();
        const auto fs_words = MakeMinimalFsSpirv();
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = vs_words.size() * 4u;
        smci.pCode = vs_words.data();
        (void)vkCreateShaderModule(device, &smci, nullptr, &dummy_vs);
        smci.codeSize = fs_words.size() * 4u;
        smci.pCode = fs_words.data();
        (void)vkCreateShaderModule(device, &smci, nullptr, &dummy_fs);
        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0u, 0u, nullptr};
        (void)vkCreatePipelineCache(device, &pcci, nullptr, &pipe_cache);
        return true;
    }

    static std::vector<uint32_t> MakeMinimalVsSpirv() {
        // Minimal valid Vulkan 1.3 vertex shader: gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
        return {
            0x07230203u, 0x00010500u, 0x00000000u, 15u, 0u,
            (2u << 16) | 17u, 1u,                                     // OpCapability Shader
            (3u << 16) | 14u, 0u, 1u,                                 // OpMemoryModel Logical GLSL450
            (6u << 16) | 15u, 0u, 1u, 0x6E69616Du, 0u, 10u,           // OpEntryPoint Vertex %1 "main" %10
            (4u << 16) | 71u, 10u, 11u, 0u,                           // OpDecorate %10 BuiltIn Position
            (2u << 16) | 19u, 2u,                                     // %2 = OpTypeVoid
            (3u << 16) | 33u, 3u, 2u,                                 // %3 = OpTypeFunction %2
            (3u << 16) | 22u, 4u, 32u,                                // %4 = OpTypeFloat 32
            (4u << 16) | 23u, 5u, 4u, 4u,                             // %5 = OpTypeVector %4 4
            (4u << 16) | 32u, 6u, 3u, 5u,                             // %6 = OpTypePointer Output %5
            (4u << 16) | 59u, 6u, 10u, 3u,                            // %10 = OpVariable %6 Output
            (4u << 16) | 43u, 4u, 7u, 0x00000000u,                    // %7 = OpConstant %4 0.0
            (4u << 16) | 43u, 4u, 8u, 0x3F800000u,                    // %8 = OpConstant %4 1.0
            (7u << 16) | 44u, 5u, 9u, 7u, 7u, 7u, 8u,                 // %9 = OpConstantComposite %5 %7 %7 %7 %8
            (5u << 16) | 54u, 2u, 1u, 0u, 3u,                         // %1 = OpFunction %2 None %3
            (2u << 16) | 248u, 11u,                                   // %11 = OpLabel
            (3u << 16) | 62u, 10u, 9u,                                // OpStore %10 %9
            (1u << 16) | 253u,                                        // OpReturn
            (1u << 16) | 56u,                                         // OpFunctionEnd
        };
    }

    static std::vector<uint32_t> MakeMinimalFsSpirv() {
        // Minimal valid Vulkan 1.3 fragment shader: layout(location=0) out vec4 c; c = vec4(1.0);
        return {
            0x07230203u, 0x00010500u, 0x00000000u, 15u, 0u,
            (2u << 16) | 17u, 1u,
            (3u << 16) | 14u, 0u, 1u,
            (6u << 16) | 15u, 4u, 1u, 0x6E69616Du, 0u, 10u,           // Fragment %1 "main" %10
            (3u << 16) | 16u, 1u, 7u,                                 // OpExecutionMode %1 OriginUpperLeft
            (4u << 16) | 71u, 10u, 30u, 0u,                           // OpDecorate %10 Location 0
            (2u << 16) | 19u, 2u,
            (3u << 16) | 33u, 3u, 2u,
            (3u << 16) | 22u, 4u, 32u,
            (4u << 16) | 23u, 5u, 4u, 4u,
            (4u << 16) | 32u, 6u, 3u, 5u,
            (4u << 16) | 59u, 6u, 10u, 3u,
            (4u << 16) | 43u, 4u, 8u, 0x3F800000u,
            (7u << 16) | 44u, 5u, 9u, 8u, 8u, 8u, 8u,
            (5u << 16) | 54u, 2u, 1u, 0u, 3u,
            (2u << 16) | 248u, 11u,
            (3u << 16) | 62u, 10u, 9u,
            (1u << 16) | 253u,
            (1u << 16) | 56u,
        };
    }

    static std::vector<uint32_t> MakeMinimalCsSpirv() {
        // Minimal valid Vulkan 1.3 compute shader: local_size(64,1,1) { return; }
        return {
            0x07230203u, 0x00010500u, 0x00000000u, 8u, 0u,
            (2u << 16) | 17u, 1u,
            (3u << 16) | 14u, 0u, 1u,
            (5u << 16) | 15u, 5u, 1u, 0x6E69616Du, 0u,                // GLCompute %1 "main"
            (6u << 16) | 16u, 1u, 17u, 64u, 1u, 1u,                   // LocalSize 64 1 1
            (2u << 16) | 19u, 2u,
            (3u << 16) | 33u, 3u, 2u,
            (5u << 16) | 54u, 2u, 1u, 0u, 3u,
            (2u << 16) | 248u, 4u,
            (1u << 16) | 253u,
            (1u << 16) | 56u,
        };
    }

    void ReadPipelineStats(VkPipeline pipe, AcoStats* out) const {
        if (!has_exec_props || !pfn_get_exec_props || !pfn_get_exec_stats || pipe == VK_NULL_HANDLE || !out) return;
        VkPipelineInfoKHR pinfo{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipe};
        uint32_t exec_cnt = 0u;
        if (pfn_get_exec_props(device, &pinfo, &exec_cnt, nullptr) != VK_SUCCESS || exec_cnt == 0u) return;
        std::vector<VkPipelineExecutablePropertiesKHR> execs(exec_cnt);
        for (auto& e : execs) e.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
        if (pfn_get_exec_props(device, &pinfo, &exec_cnt, execs.data()) != VK_SUCCESS) return;

        for (uint32_t ei = 0u; ei < exec_cnt; ++ei) {
            VkPipelineExecutableInfoKHR einfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipe, ei};
            uint32_t stat_cnt = 0u;
            if (pfn_get_exec_stats(device, &einfo, &stat_cnt, nullptr) != VK_SUCCESS || stat_cnt == 0u) continue;
            std::vector<VkPipelineExecutableStatisticKHR> stats(stat_cnt);
            for (auto& s : stats) s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
            if (pfn_get_exec_stats(device, &einfo, &stat_cnt, stats.data()) != VK_SUCCESS) continue;
            for (const auto& st : stats) {
                uint64_t val = 0ull;
                if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) val = st.value.u64;
                else if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR && st.value.i64 > 0) val = static_cast<uint64_t>(st.value.i64);
                else if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR && st.value.f64 > 0.0) val = static_cast<uint64_t>(st.value.f64);

                if (std::strcmp(st.name, "VGPRs") == 0) out->vgprs = std::max(out->vgprs, static_cast<uint32_t>(val));
                else if (std::strcmp(st.name, "SGPRs") == 0) out->sgprs = std::max(out->sgprs, static_cast<uint32_t>(val));
                else if (std::strcmp(st.name, "Scratch size") == 0 || std::strcmp(st.name, "Scratch Memory Size") == 0)
                    out->scratch_bytes = std::max(out->scratch_bytes, static_cast<uint32_t>(val));
                else if (std::strcmp(st.name, "LDS size") == 0 || std::strcmp(st.name, "LDS Size") == 0)
                    out->lds_bytes = std::max(out->lds_bytes, static_cast<uint32_t>(val));
                else if (std::strcmp(st.name, "Code size") == 0 || std::strcmp(st.name, "Code Size") == 0)
                    out->code_bytes += static_cast<uint32_t>(val);
                else if (std::strcmp(st.name, "Subgroups per SIMD") == 0 || std::strcmp(st.name, "Max Waves") == 0)
                    out->max_waves = std::max(out->max_waves, static_cast<uint32_t>(val));
            }
        }
    }

    VkPipelineLayout BuildLayoutForReflections(const std::vector<const SpirvReflection*>& refs,
                                               std::vector<VkDescriptorSetLayout>& out_dsls) const {
        uint32_t max_set = 0u;
        bool any_binding = false;
        std::map<std::pair<uint32_t, uint32_t>, ReflectedBinding> merged;
        for (const auto* r : refs) {
            if (!r) continue;
            for (const auto& b : r->bindings) {
                any_binding = true;
                max_set = std::max(max_set, b.set);
                auto key = std::make_pair(b.set, b.binding);
                auto it = merged.find(key);
                if (it == merged.end()) {
                    merged[key] = b;
                } else {
                    it->second.count = std::max(it->second.count, b.count);
                    it->second.runtime_array = it->second.runtime_array || b.runtime_array;
                }
            }
        }

        const uint32_t num_sets = any_binding ? (max_set + 1u) : 0u;
        out_dsls.assign(num_sets, VK_NULL_HANDLE);
        for (uint32_t s = 0u; s < num_sets; ++s) {
            std::vector<VkDescriptorSetLayoutBinding> lbs;
            std::vector<VkDescriptorBindingFlags> bflags;
            bool need_flags = false;
            for (const auto& [k, rb] : merged) {
                if (k.first != s) continue;
                VkDescriptorSetLayoutBinding lb{};
                lb.binding = rb.binding;
                lb.descriptorType = rb.type;
                lb.descriptorCount = std::max(1u, rb.count);
                lb.stageFlags = VK_SHADER_STAGE_ALL;
                lbs.push_back(lb);
                VkDescriptorBindingFlags bf = 0u;
                if (rb.runtime_array || rb.count > 16u) {
                    bf = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
                    need_flags = true;
                }
                bflags.push_back(bf);
            }
            VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{};
            bfci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
            bfci.bindingCount = static_cast<uint32_t>(bflags.size());
            bfci.pBindingFlags = bflags.data();

            VkDescriptorSetLayoutCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dci.pNext = need_flags ? &bfci : nullptr;
            dci.bindingCount = static_cast<uint32_t>(lbs.size());
            dci.pBindings = lbs.empty() ? nullptr : lbs.data();
            if (vkCreateDescriptorSetLayout(device, &dci, nullptr, &out_dsls[s]) != VK_SUCCESS) {
                for (auto d : out_dsls) if (d != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, d, nullptr);
                out_dsls.clear();
                return VK_NULL_HANDLE;
            }
        }

        VkPushConstantRange pcr{VK_SHADER_STAGE_ALL, 0u, 256u};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = static_cast<uint32_t>(out_dsls.size());
        plci.pSetLayouts = out_dsls.empty() ? nullptr : out_dsls.data();
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pcr;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        if (vkCreatePipelineLayout(device, &plci, nullptr, &pl) != VK_SUCCESS) {
            for (auto d : out_dsls) if (d != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, d, nullptr);
            out_dsls.clear();
            return VK_NULL_HANDLE;
        }
        return pl;
    }

    bool CompileComputePipeline(const std::vector<uint32_t>& spv, const SpirvReflection& ref,
                                AcoStats* out_stats, std::string* err,
                                bool force_tier0 = false) const {
        VkShaderModule mod = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u, spv.size() * 4u, spv.data()};
        const VkResult mres = vkCreateShaderModule(device, &smci, nullptr, &mod);
        if (mres != VK_SUCCESS) {
            if (err) *err = "vkCreateShaderModule failed (" + std::to_string(static_cast<int>(mres)) + ")";
            return false;
        }
        std::vector<VkDescriptorSetLayout> dsls;
        VkPipelineLayout pl = BuildLayoutForReflections({&ref}, dsls);
        if (pl == VK_NULL_HANDLE) {
            vkDestroyShaderModule(device, mod, nullptr);
            if (err) *err = "vkCreatePipelineLayout failed";
            return false;
        }
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo cs_sg32{};
        cs_sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        cs_sg32.requiredSubgroupSize = 32u;
        bool cs_uses_sg = false;
        uint32_t local_size_x = 0u;
        if (spv.size() >= 6u) {
            size_t i = 5u;
            while (i < spv.size()) {
                const uint32_t wc = spv[i] >> 16;
                const uint32_t op = spv[i] & 0xFFFFu;
                if (wc == 0u || i + wc > spv.size()) break;
                if (op == 17u && wc >= 2u) {
                    const uint32_t cap = spv[i + 1u];
                    if ((cap >= 61u && cap <= 69u) || cap == 6022u) cs_uses_sg = true;
                } else if (op == 16u && wc >= 6u && spv[i + 2u] == 17u) {
                    local_size_x = spv[i + 3u];
                } else if (op != 10u && op != 11u && op != 12u && op != 14u && op != 15u && op != 16u) {
                    break;
                }
                i += wc;
            }
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.flags = has_exec_props ? static_cast<VkPipelineCreateFlags>(VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR)
                                    : VkPipelineCreateFlags{0};
        const char* t0_env = std::getenv("MARIACHII_ACO_TIER0");
        if (force_tier0 || tier0 || (t0_env && std::strcmp(t0_env, "0") != 0)) {
            cpci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        }
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        if (cs_uses_sg) {
            cpci.stage.pNext = &cs_sg32;
            if (local_size_x >= 32u && (local_size_x % 32u) == 0u) {
                cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            }
        }
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = pl;
        VkPipeline pipe = VK_NULL_HANDLE;
        const VkResult pres = vkCreateComputePipelines(device, pipe_cache, 1u, &cpci, nullptr, &pipe);
        if (pres == VK_SUCCESS && pipe != VK_NULL_HANDLE) {
            ReadPipelineStats(pipe, out_stats);
            vkDestroyPipeline(device, pipe, nullptr);
        } else if (err) {
            *err = "RADV/ACO vkCreateComputePipelines failed (" + std::to_string(static_cast<int>(pres)) + ")";
        }
        vkDestroyPipelineLayout(device, pl, nullptr);
        for (auto d : dsls) if (d != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, d, nullptr);
        vkDestroyShaderModule(device, mod, nullptr);
        return pres == VK_SUCCESS && pipe != VK_NULL_HANDLE;
    }

    bool CompileGraphicsPipeline(const std::vector<uint32_t>* vs_spv, const SpirvReflection* vs_ref,
                                 const std::vector<uint32_t>* gs_spv, const SpirvReflection* gs_ref,
                                 const std::vector<uint32_t>* fs_spv, const SpirvReflection* fs_ref,
                                 AcoStats* out_stats, std::string* err) const {
        VkShaderModule m_vs = VK_NULL_HANDLE, m_gs = VK_NULL_HANDLE, m_fs = VK_NULL_HANDLE;
        auto mk_mod = [&](const std::vector<uint32_t>* spv, VkShaderModule* dst) -> bool {
            if (!spv || spv->empty()) return true;
            VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u, spv->size() * 4u, spv->data()};
            return vkCreateShaderModule(device, &ci, nullptr, dst) == VK_SUCCESS;
        };
        if (!mk_mod(vs_spv, &m_vs) || !mk_mod(gs_spv, &m_gs) || !mk_mod(fs_spv, &m_fs)) {
            if (m_vs) vkDestroyShaderModule(device, m_vs, nullptr);
            if (m_gs) vkDestroyShaderModule(device, m_gs, nullptr);
            if (m_fs) vkDestroyShaderModule(device, m_fs, nullptr);
            if (err) *err = "vkCreateShaderModule failed for graphics stage";
            return false;
        }
        std::vector<VkDescriptorSetLayout> dsls;
        VkPipelineLayout pl = BuildLayoutForReflections({vs_ref, gs_ref, fs_ref}, dsls);
        if (pl == VK_NULL_HANDLE) {
            if (m_vs) vkDestroyShaderModule(device, m_vs, nullptr);
            if (m_gs) vkDestroyShaderModule(device, m_gs, nullptr);
            if (m_fs) vkDestroyShaderModule(device, m_fs, nullptr);
            if (err) *err = "vkCreatePipelineLayout failed";
            return false;
        }

        std::vector<VkPipelineShaderStageCreateInfo> stages;
        stages.push_back({VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
                          VK_SHADER_STAGE_VERTEX_BIT, m_vs ? m_vs : dummy_vs, "main", nullptr});
        if (m_gs != VK_NULL_HANDLE) {
            stages.push_back({VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
                              VK_SHADER_STAGE_GEOMETRY_BIT, m_gs, "main", nullptr});
        }
        stages.push_back({VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
                          VK_SHADER_STAGE_FRAGMENT_BIT, m_fs ? m_fs : dummy_fs, "main", nullptr});

        std::vector<VkVertexInputBindingDescription> vbs;
        std::vector<VkVertexInputAttributeDescription> vas;
        if (vs_ref && !vs_ref->vs_inputs.empty()) {
            vbs.push_back({0u, 16u, VK_VERTEX_INPUT_RATE_VERTEX});
            for (const auto& [loc, fmt] : vs_ref->vs_inputs) {
                if (loc < 32u) vas.push_back({loc, 0u, fmt, 0u});
            }
        }
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = static_cast<uint32_t>(vbs.size());
        vi.pVertexBindingDescriptions = vbs.empty() ? nullptr : vbs.data();
        vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(vas.size());
        vi.pVertexAttributeDescriptions = vas.empty() ? nullptr : vas.data();

        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1u;
        vp.scissorCount = 1u;

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

        uint32_t num_rt = 1u;
        VkFormat color_fmts[8]{
            VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
        };
        if (fs_ref && !fs_ref->fs_outputs.empty()) {
            for (const auto& [loc, fmt] : fs_ref->fs_outputs) {
                if (loc < 8u) {
                    color_fmts[loc] = fmt;
                    num_rt = std::max(num_rt, loc + 1u);
                }
            }
        }
        VkPipelineColorBlendAttachmentState cba[8]{};
        for (uint32_t k = 0u; k < num_rt; ++k) cba[k].colorWriteMask = 0xFu;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = num_rt;
        cb.pAttachments = cba;

        const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 2u;
        dyn.pDynamicStates = dyn_states;

        VkPipelineRenderingCreateInfo rci{};
        rci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rci.colorAttachmentCount = num_rt;
        rci.pColorAttachmentFormats = color_fmts;
        rci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;
        rci.stencilAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &rci;
        gpci.flags = has_exec_props ? static_cast<VkPipelineCreateFlags>(VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR)
                                    : VkPipelineCreateFlags{0};
        if (const char* t0_env = std::getenv("MARIACHII_ACO_TIER0");
            tier0 || (t0_env && std::strcmp(t0_env, "0") != 0)) {
            gpci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        }
        gpci.stageCount = static_cast<uint32_t>(stages.size());
        gpci.pStages = stages.data();
        gpci.pVertexInputState = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb;
        gpci.pDynamicState = &dyn;
        gpci.layout = pl;

        VkPipeline pipe = VK_NULL_HANDLE;
        const VkResult pres = vkCreateGraphicsPipelines(device, pipe_cache, 1u, &gpci, nullptr, &pipe);
        if (pres == VK_SUCCESS && pipe != VK_NULL_HANDLE) {
            ReadPipelineStats(pipe, out_stats);
            vkDestroyPipeline(device, pipe, nullptr);
        } else if (err) {
            *err = "RADV/ACO vkCreateGraphicsPipelines failed (" + std::to_string(static_cast<int>(pres)) + ")";
        }

        vkDestroyPipelineLayout(device, pl, nullptr);
        for (auto d : dsls) if (d != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, d, nullptr);
        if (m_vs) vkDestroyShaderModule(device, m_vs, nullptr);
        if (m_gs) vkDestroyShaderModule(device, m_gs, nullptr);
        if (m_fs) vkDestroyShaderModule(device, m_fs, nullptr);
        return pres == VK_SUCCESS && pipe != VK_NULL_HANDLE;
    }

    void Shutdown() {
        if (pipe_cache) { vkDestroyPipelineCache(device, pipe_cache, nullptr); pipe_cache = VK_NULL_HANDLE; }
        if (dummy_vs) { vkDestroyShaderModule(device, dummy_vs, nullptr); dummy_vs = VK_NULL_HANDLE; }
        if (dummy_fs) { vkDestroyShaderModule(device, dummy_fs, nullptr); dummy_fs = VK_NULL_HANDLE; }
        if (device) { vkDestroyDevice(device, nullptr); device = VK_NULL_HANDLE; }
        if (instance) { vkDestroyInstance(instance, nullptr); instance = VK_NULL_HANDLE; }
    }

    ~AcoDevice() { Shutdown(); }
};

bool ValidateSpirv(const std::vector<uint32_t>& words, std::string* err_out) {
    if (words.empty()) {
        if (err_out) *err_out = "empty spirv";
        return false;
    }
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& pos, const char* msg) {
        if (err_out) {
            *err_out += "line " + std::to_string(pos.line) + ": " + (msg ? msg : "") + "; ";
        }
    });
    return tools.Validate(words);
}

// -----------------------------------------------------------------------------
// Corpus Metadata Loader (matching shader_sweep_main.cpp .meta.json schema)
// -----------------------------------------------------------------------------
struct CorpusMeta {
    std::string hash;
    std::string stage;
    uint32_t code_size = 0u;
    uint32_t workgroup_size[3] = {64u, 1u, 1u};
    uint32_t shared_mem = 0u;
    uint32_t local_mem = 0u;
    bool is_maxwell_sass = false;
    uint32_t tex_cb_slot = 2u;
    bool has_tex_cb_slot = false;
    uint64_t gpu_va_hint = 0ull;
    uint32_t topology = 4u;
    bool depth_zero_to_one = false;
    bool y_negate = false;
    bool f2i_nan_indefinite = false;
    bool has_vtx_attribs = false;
    uint32_t vtx_attrib_regs[32]{};
    bool has_hle_draw_params = false;
    uint32_t hle_cb_bank = 0u;
    uint32_t hle_bv_off = UINT32_MAX;
    uint32_t hle_bi_off = UINT32_MAX;
    uint32_t mesh_regs[16]{};
    std::string mesh_prim_hdr_hex;
    std::string origin;
    std::string origins_raw;
    std::string pair_vs, pair_gs, pair_fs, pair_task, pair_mesh;
};

bool ExtractJsonStr(const std::string& text, const char* key, std::string* out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = text.find(pat);
    if (pos == std::string::npos) return false;
    size_t c = text.find(':', pos + pat.size());
    if (c == std::string::npos) return false;
    size_t q1 = text.find('"', c + 1u);
    if (q1 == std::string::npos) return false;
    size_t q2 = q1 + 1u;
    while (q2 < text.size() && text[q2] != '"') {
        if (text[q2] == '\\' && q2 + 1u < text.size()) q2 += 2u;
        else ++q2;
    }
    if (q2 >= text.size()) return false;
    *out = text.substr(q1 + 1u, q2 - q1 - 1u);
    return true;
}

bool ExtractJsonU64(const std::string& text, const char* key, uint64_t* out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = text.find(pat);
    if (pos == std::string::npos) return false;
    size_t c = text.find(':', pos + pat.size());
    if (c == std::string::npos) return false;
    ++c;
    while (c < text.size() && (text[c] == ' ' || text[c] == '\t' || text[c] == '"')) ++c;
    char* end = nullptr;
    const uint64_t v = std::strtoull(text.c_str() + c, &end, 0);
    if (end == text.c_str() + c) return false;
    *out = v;
    return true;
}

bool ExtractJsonBool(const std::string& text, const char* key, bool* out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = text.find(pat);
    if (pos == std::string::npos) return false;
    size_t c = text.find(':', pos + pat.size());
    if (c == std::string::npos) return false;
    ++c;
    while (c < text.size() && (text[c] == ' ' || text[c] == '\t')) ++c;
    if (text.compare(c, 4u, "true") == 0) { *out = true; return true; }
    if (text.compare(c, 5u, "false") == 0) { *out = false; return true; }
    return false;
}

bool ExtractJsonU32Array(const std::string& text, const char* key, uint32_t* out, size_t max_n) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = text.find(pat);
    if (pos == std::string::npos) return false;
    size_t lb = text.find('[', pos + pat.size());
    size_t rb = (lb != std::string::npos) ? text.find(']', lb + 1u) : std::string::npos;
    if (lb == std::string::npos || rb == std::string::npos) return false;
    const std::string body = text.substr(lb + 1u, rb - lb - 1u);
    const char* p = body.c_str();
    size_t n = 0u;
    while (*p && n < max_n) {
        while (*p && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
        if (!*p) break;
        char* end = nullptr;
        out[n++] = static_cast<uint32_t>(std::strtoull(p, &end, 0));
        if (end == p) break;
        p = end;
    }
    return n > 0u;
}

std::vector<uint8_t> HexToBytes(const std::string& hex) {
    std::vector<uint8_t> out;
    out.reserve(hex.size() / 2u);
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0u; i + 1u < hex.size(); i += 2u) {
        const int hi = nib(hex[i]), lo = nib(hex[i + 1u]);
        if (hi < 0 || lo < 0) break;
        out.push_back(static_cast<uint8_t>((hi << 4) | lo));
    }
    return out;
}

bool ReadFileBytes(const fs::path& p, std::vector<uint8_t>& out) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

std::vector<CorpusMeta> LoadCorpusMeta(const fs::path& corpus_dir) {
    std::vector<CorpusMeta> out;
    const fs::path blobs = corpus_dir / "blobs";
    if (!fs::is_directory(blobs)) return out;
    for (const auto& de : fs::directory_iterator(blobs)) {
        if (!de.is_regular_file()) continue;
        const std::string fn = de.path().filename().string();
        size_t suf = 0u;
        if (fn.size() > 5u && fn.substr(fn.size() - 5u) == ".meta") suf = 5u;
        else if (fn.size() > 10u && fn.substr(fn.size() - 10u) == ".meta.json") suf = 10u;
        else continue;
        std::ifstream ifs(de.path());
        if (!ifs) continue;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string txt = ss.str();

        CorpusMeta m{};
        m.hash = fn.substr(0u, fn.size() - suf);
        (void)ExtractJsonStr(txt, "hash", &m.hash);
        (void)ExtractJsonStr(txt, "stage", &m.stage);
        uint64_t u = 0ull;
        if (ExtractJsonU64(txt, "code_size", &u)) m.code_size = static_cast<uint32_t>(u);
        if (ExtractJsonU64(txt, "shared_mem", &u)) m.shared_mem = static_cast<uint32_t>(u);
        if (ExtractJsonU64(txt, "local_mem", &u)) m.local_mem = static_cast<uint32_t>(u);
        if (ExtractJsonU64(txt, "tex_cb_slot", &u)) { m.tex_cb_slot = static_cast<uint32_t>(u); m.has_tex_cb_slot = true; }
        (void)ExtractJsonU64(txt, "gpu_va_hint", &m.gpu_va_hint);
        if (ExtractJsonU64(txt, "topology", &u)) m.topology = static_cast<uint32_t>(u);
        (void)ExtractJsonBool(txt, "is_maxwell_sass", &m.is_maxwell_sass);
        (void)ExtractJsonBool(txt, "depth_zero_to_one", &m.depth_zero_to_one);
        (void)ExtractJsonBool(txt, "y_negate", &m.y_negate);
        (void)ExtractJsonBool(txt, "f2i_nan_indefinite", &m.f2i_nan_indefinite);
        (void)ExtractJsonU32Array(txt, "workgroup_size", m.workgroup_size, 3u);
        (void)ExtractJsonU32Array(txt, "vtx_attrib_regs", m.vtx_attrib_regs, 32u);
        (void)ExtractJsonBool(txt, "has_vtx_attribs", &m.has_vtx_attribs);
        (void)ExtractJsonBool(txt, "has_tex_cb_slot", &m.has_tex_cb_slot);
        (void)ExtractJsonBool(txt, "has_hle_draw_params", &m.has_hle_draw_params);
        if (ExtractJsonU64(txt, "hle_cb_bank", &u)) m.hle_cb_bank = static_cast<uint32_t>(u);
        if (ExtractJsonU64(txt, "hle_bv_off", &u)) m.hle_bv_off = static_cast<uint32_t>(u);
        if (ExtractJsonU64(txt, "hle_bi_off", &u)) m.hle_bi_off = static_cast<uint32_t>(u);
        (void)ExtractJsonU32Array(txt, "mesh_regs", m.mesh_regs, 16u);
        (void)ExtractJsonStr(txt, "mesh_prim_hdr_hex", &m.mesh_prim_hdr_hex);
        (void)ExtractJsonStr(txt, "origin", &m.origin);
        {
            const size_t opos = txt.find("\"origins\"");
            if (opos != std::string::npos) {
                const size_t lb = txt.find('[', opos);
                const size_t rb = (lb != std::string::npos) ? txt.find(']', lb) : std::string::npos;
                if (lb != std::string::npos && rb != std::string::npos) {
                    m.origins_raw = txt.substr(lb, rb - lb + 1u);
                }
            }
        }
        (void)ExtractJsonStr(txt, "pair_vs", &m.pair_vs);
        (void)ExtractJsonStr(txt, "pair_gs", &m.pair_gs);
        (void)ExtractJsonStr(txt, "pair_fs", &m.pair_fs);
        (void)ExtractJsonStr(txt, "pair_task", &m.pair_task);
        (void)ExtractJsonStr(txt, "pair_mesh", &m.pair_mesh);
        if (!m.stage.empty()) out.push_back(std::move(m));
    }
    std::sort(out.begin(), out.end(), [](const CorpusMeta& a, const CorpusMeta& b) { return a.hash < b.hash; });
    return out;
}

bool LoadBlobIntoSlot(uint8_t* arena, uint64_t slot_base, const fs::path& blobs_dir,
                      const std::string& hash, uint64_t gpu_va_hint, uint64_t* out_cpu_va) {
    std::vector<uint8_t> bytes;
    if (!ReadFileBytes(blobs_dir / (hash + ".bin"), bytes)) return false;
    if (bytes.empty() || bytes.size() > kMaxSlotBytes) return false;
    const uint64_t align_off = gpu_va_hint & 0xFFFull;
    const uint64_t cpu_va = slot_base + align_off;
    if (cpu_va + bytes.size() > slot_base + kMaxSlotBytes + 0x1000ull) return false;
    std::memcpy(arena + cpu_va, bytes.data(), bytes.size());
    *out_cpu_va = cpu_va;
    return true;
}

std::unordered_set<std::string> LoadBaselineOkHashes(const fs::path& path) {
    std::unordered_set<std::string> ok;
    std::ifstream ifs(path);
    if (!ifs) return ok;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string txt = ss.str();
    const size_t pos = txt.find("\"ok_hashes\"");
    if (pos == std::string::npos) return ok;
    const size_t lb = txt.find('[', pos);
    const size_t rb = (lb != std::string::npos) ? txt.find(']', lb) : std::string::npos;
    if (lb == std::string::npos || rb == std::string::npos) return ok;
    size_t cur = lb + 1u;
    while (cur < rb) {
        size_t q1 = txt.find('"', cur);
        if (q1 == std::string::npos || q1 >= rb) break;
        size_t q2 = txt.find('"', q1 + 1u);
        if (q2 == std::string::npos || q2 >= rb) break;
        ok.insert(txt.substr(q1 + 1u, q2 - q1 - 1u));
        cur = q2 + 1u;
    }
    return ok;
}

std::string EscapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out.push_back(c);
    }
    return out;
}

// -----------------------------------------------------------------------------
// Unit Self-Test (`mariachii_aco_check_unit`)
// -----------------------------------------------------------------------------
#define ACO_CHECK(cond)                                                                       \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            return 1;                                                                         \
        }                                                                                     \
    } while (0)

bool IsInvalidImageWrite(const char* id, const char* message) {
    return id && std::strcmp(id, "VUID-VkShaderModuleCreateInfo-pCode-08737") == 0 &&
           message && std::strstr(message, "OpImageWrite %7 %11 %12");
}

int RunSelfTest(AcoDevice& aco, bool aco_available) {
    std::printf("mariachii-aco-check: running Layer 6C self-tests (aco_available=%d device=%s)...\n",
                aco_available ? 1 : 0, aco_available ? aco.device_name.c_str() : "none");

    // 1. Valid CS, VS, FS modules -> 0 hazards + real PS5_Mesa RADV/ACO compile with hardware stats.
    {
        const auto cs = AcoDevice::MakeMinimalCsSpirv();
        const auto vs = AcoDevice::MakeMinimalVsSpirv();
        const auto fs = AcoDevice::MakeMinimalFsSpirv();
        std::string verr;
        ACO_CHECK(ValidateSpirv(cs, &verr));
        ACO_CHECK(ValidateSpirv(vs, &verr));
        ACO_CHECK(ValidateSpirv(fs, &verr));
        const auto rcs = ReflectAndAnalyzeSpirv(cs);
        const auto rvs = ReflectAndAnalyzeSpirv(vs);
        const auto rfs = ReflectAndAnalyzeSpirv(fs);
        ACO_CHECK(rcs.hazards.empty() && rvs.hazards.empty() && rfs.hazards.empty());
        if (aco_available) {
            AcoStats cs_st{}, gfx_st{};
            std::string cerr;
            ACO_CHECK(aco.CompileComputePipeline(cs, rcs, &cs_st, &cerr));
            ACO_CHECK(aco.CompileGraphicsPipeline(&vs, &rvs, nullptr, nullptr, &fs, &rfs, &gfx_st, &cerr));
            ACO_CHECK(cs_st.code_bytes > 0u && gfx_st.code_bytes > 0u);
            std::printf("  [PASS] PS5_Mesa RADV/ACO gfx1030 compile: CS(code=%uB sgpr=%u vgpr=%u) GFX(code=%uB sgpr=%u vgpr=%u)\n",
                        cs_st.code_bytes, cs_st.sgprs, cs_st.vgprs,
                        gfx_st.code_bytes, gfx_st.sgprs, gfx_st.vgprs);
        }
    }

    // 2. Deliberate infinite loop (OpLoopMerge with no exit to merge block) -> MUST be caught.
    {
        std::vector<uint32_t> inf_loop = {
            kSpvMagic, 0x00010500u, 0u, 10u, 0u,
            (2u << 16) | 17u, 1u,
            (3u << 16) | 14u, 0u, 1u,
            (5u << 16) | 15u, 5u, 1u, 0x6E69616Du, 0u,
            (6u << 16) | 16u, 1u, 17u, 64u, 1u, 1u,
            (2u << 16) | 19u, 2u,
            (3u << 16) | 33u, 3u, 2u,
            (5u << 16) | 54u, 2u, 1u, 0u, 3u,
            (2u << 16) | 248u, 4u,                         // entry
            (2u << 16) | 249u, 5u,                         // OpBranch %5
            (2u << 16) | 248u, 5u,                         // loop header
            (4u << 16) | 246u, 7u, 6u, 0u,                 // OpLoopMerge %7 %6 None
            (2u << 16) | 249u, 6u,                         // OpBranch %6 (never branches to %7!)
            (2u << 16) | 248u, 6u,                         // continue
            (2u << 16) | 249u, 5u,                         // back-edge to %5
            (2u << 16) | 248u, 7u,                         // merge (unreachable)
            (1u << 16) | 253u,
            (1u << 16) | 56u,
        };
        const auto ref = ReflectAndAnalyzeSpirv(inf_loop);
        ACO_CHECK(!ref.hazards.empty());
        ACO_CHECK(ref.hazards[0].find("unbounded_loop") != std::string::npos);
        std::printf("  [PASS] static hang check caught: %s\n", ref.hazards[0].c_str());
    }

    // 3. Deliberate > 64 KiB Workgroup LDS allocation -> MUST be caught.
    {
        std::vector<uint32_t> big_lds = {
            kSpvMagic, 0x00010500u, 0u, 12u, 0u,
            (2u << 16) | 17u, 1u,
            (3u << 16) | 14u, 0u, 1u,
            (5u << 16) | 15u, 5u, 1u, 0x6E69616Du, 0u,
            (6u << 16) | 16u, 1u, 17u, 64u, 1u, 1u,
            (2u << 16) | 19u, 2u,
            (3u << 16) | 33u, 3u, 2u,
            (4u << 16) | 21u, 4u, 32u, 0u,                 // u32
            (4u << 16) | 43u, 4u, 5u, 20000u,              // 20000 * 4 = 80000 B > 65536 B!
            (4u << 16) | 28u, 6u, 4u, 5u,                  // OpTypeArray u32[20000]
            (4u << 16) | 32u, 7u, kScWorkgroup, 6u,        // Ptr Workgroup
            (4u << 16) | 59u, 7u, 8u, kScWorkgroup,        // Var Workgroup
            (5u << 16) | 54u, 2u, 1u, 0u, 3u,
            (2u << 16) | 248u, 9u,
            (1u << 16) | 253u,
            (1u << 16) | 56u,
        };
        const auto ref = ReflectAndAnalyzeSpirv(big_lds);
        ACO_CHECK(!ref.hazards.empty());
        ACO_CHECK(ref.hazards[0].find("workgroup_lds_overflow") != std::string::npos);
        std::printf("  [PASS] static LDS check caught: %s\n", ref.hazards[0].c_str());
    }

    // 4. Deliberate invalid OpImageAtomicAdd on Rgba8 (fmt=4) image -> MUST be caught.
    {
        std::vector<uint32_t> bad_atomic = {
            kSpvMagic, 0x00010500u, 0u, 20u, 0u,
            (2u << 16) | 17u, 1u,
            (3u << 16) | 14u, 0u, 1u,
            (5u << 16) | 15u, 5u, 1u, 0x6E69616Du, 0u,
            (6u << 16) | 16u, 1u, 17u, 64u, 1u, 1u,
            (2u << 16) | 19u, 2u,
            (3u << 16) | 33u, 3u, 2u,
            (4u << 16) | 21u, 4u, 32u, 0u,                 // u32
            (9u << 16) | 25u, 5u, 4u, 1u, 0u, 0u, 0u, 2u, 4u, // Image 2D Storage Rgba8 (fmt=4!)
            (4u << 16) | 32u, 6u, kScUniformConstant, 5u,
            (4u << 16) | 59u, 6u, 7u, kScUniformConstant,
            (4u << 16) | 32u, 8u, 11u, 4u,                 // Ptr Image u32
            (4u << 16) | 43u, 4u, 9u, 0u,
            (4u << 16) | 43u, 4u, 10u, 1u,
            (5u << 16) | 54u, 2u, 1u, 0u, 3u,
            (2u << 16) | 248u, 11u,
            (6u << 16) | 67u, 8u, 12u, 7u, 9u, 9u,         // OpImageTexelPointer
            (7u << 16) | 234u, 4u, 13u, 12u, 10u, 9u, 10u, // OpImageAtomicIAdd
            (1u << 16) | 253u,
            (1u << 16) | 56u,
        };
        const auto ref = ReflectAndAnalyzeSpirv(bad_atomic);
        ACO_CHECK(!ref.hazards.empty());
        ACO_CHECK(ref.hazards[0].find("invalid_image_atomic") != std::string::npos);
        std::printf("  [PASS] static image-atomic check caught: %s\n", ref.hazards[0].c_str());
    }

    // 5. Maxwell SM53 compute SULD.D.2D.BA + SUST.D.2D.BA (B32 & B64) must emit valid SPIR-V
    //    (OpLoad before OpImageRead/OpImageWrite, uvec4 result/data) and compile cleanly on RADV/ACO.
    {
        auto make_mx_surface_cs = [](uint32_t sz_code) {
            // Maxwell 3-insn bundle: [sched=0, SULD.D.2D.BA, SUST.D.2D.BA, EXIT]
            const uint64_t suld_ba = (0xEB18ull << 48) | (0ull << 36) | (3ull << 33) |
                                     (1ull << 23) | (static_cast<uint64_t>(sz_code) << 20) |
                                     (7ull << 16) | (0ull << 8) | 2ull;
            const uint64_t sust_ba = (0xEB38ull << 48) | (1ull << 36) | (3ull << 33) |
                                     (1ull << 23) | (static_cast<uint64_t>(sz_code) << 20) |
                                     (7ull << 16) | (0ull << 8) | 2ull;
            const uint64_t exit_op = (0xE300ull << 48) | (7ull << 16) | 15ull;
            const uint64_t bundle[4] = {0ull, suld_ba, sust_ba, exit_op};
            std::vector<uint8_t> bytes(sizeof(bundle));
            std::memcpy(bytes.data(), bundle, sizeof(bundle));
            return bytes;
        };
        for (uint32_t sz_code : {4u, 5u}) {
            const auto code = make_mx_surface_cs(sz_code);
            shader::ShaderEnvContext env{};
            env.is_maxwell_sass = true;
            env.workgroup_size[0] = 64u;
            env.workgroup_size[1] = 1u;
            env.workgroup_size[2] = 1u;
            env.tex_cb_slot = 0u;
            env.has_tex_cb_slot = true;
            shader::CompileInput ci{};
            ci.program = {code.data(), code.size(), 0x400000ull,
                          shader::ProgramIsa::Maxwell, shader::ProgramStage::Compute};
            ci.abi = env.abi;
            ci.env = &env;
            const auto out = shader::CompileCompute(ci);
            ACO_CHECK(out.ok && out.spirv.size() >= 5u);
            std::string verr;
            ACO_CHECK(ValidateSpirv(out.spirv, &verr));
            const auto ref = ReflectAndAnalyzeSpirv(out.spirv);
            ACO_CHECK(ref.hazards.empty());
            if (aco_available) {
                AcoStats st{};
                std::string cerr;
                ACO_CHECK(aco.CompileComputePipeline(out.spirv, ref, &st, &cerr));
                ACO_CHECK(st.code_bytes > 0u);
            }
        }
        std::printf("  [PASS] Maxwell SM53 compute SULD/SUST .BA (B32+B64) valid SPIR-V + RADV/ACO compile\n");
    }

    // 6. Malformed SPIR-V that makes spirv_to_nir() return NULL (OpImageWrite on UniformConstant
    //    pointer instead of OpLoad'd OpTypeImage) MUST fail cleanly without SIGSEGV in PS5_Mesa RADV.
    if (aco_available) {
        std::vector<uint32_t> bad_ptr_img = {
            kSpvMagic, 0x00010500u, 0u, 16u, 0u,
            (2u << 16) | 17u, 1u,                                 // OpCapability Shader
            (3u << 16) | 14u, 0u, 1u,                             // OpMemoryModel Logical GLSL450
            (5u << 16) | 15u, 5u, 1u, 0x6E69616Du, 0u,            // OpEntryPoint GLCompute %1 "main"
            (6u << 16) | 16u, 1u, 17u, 64u, 1u, 1u,               // OpExecutionMode LocalSize 64 1 1
            (4u << 16) | 71u, 7u, 34u, 0u,                        // DescriptorSet 0
            (4u << 16) | 71u, 7u, 33u, 0u,                        // Binding 0
            (2u << 16) | 19u, 2u,                                 // void
            (3u << 16) | 33u, 3u, 2u,                             // fn void()
            (4u << 16) | 21u, 4u, 32u, 0u,                        // u32
            (9u << 16) | 25u, 5u, 4u, 1u, 0u, 0u, 0u, 2u, 33u,    // Image 2D Storage R32ui
            (4u << 16) | 32u, 6u, kScUniformConstant, 5u,         // Ptr UniformConstant Image
            (4u << 16) | 59u, 6u, 7u, kScUniformConstant,         // Var %7
            (4u << 16) | 23u, 8u, 4u, 2u,                         // uvec2
            (4u << 16) | 23u, 9u, 4u, 4u,                         // uvec4
            (4u << 16) | 43u, 4u, 10u, 0u,                        // 0u
            (5u << 16) | 44u, 8u, 11u, 10u, 10u,                  // uvec2(0)
            (7u << 16) | 44u, 9u, 12u, 10u, 10u, 10u, 10u,        // uvec4(0)
            (5u << 16) | 54u, 2u, 1u, 0u, 3u,
            (2u << 16) | 248u, 13u,
            (4u << 16) | 99u, 7u, 11u, 12u,                       // OpImageWrite %7 (POINTER!) -> vtn_fail!
            (1u << 16) | 253u,
            (1u << 16) | 56u,
        };
        const auto ref = ReflectAndAnalyzeSpirv(bad_ptr_img);
        AcoStats st{};
        std::string cerr;
        ACO_CHECK(!ValidateSpirv(bad_ptr_img, &cerr));
        ACO_CHECK(!IsInvalidImageWrite("other", "OpImageWrite %7 %11 %12"));
        ACO_CHECK(!IsInvalidImageWrite("VUID-VkShaderModuleCreateInfo-pCode-08737", "other"));
        // Intercept only the deliberate error while still exercising the driver's rejection path.
        const auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(aco.instance, "vkCreateDebugUtilsMessengerEXT"));
        const auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(aco.instance, "vkDestroyDebugUtilsMessengerEXT"));
        ACO_CHECK(create && destroy);
        struct Diagnostics { std::atomic_uint expected{}, unexpected{}; } diagnostics;
        VkDebugUtilsMessengerCreateInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        info.pUserData = &diagnostics;
        info.pfnUserCallback = [](VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
                                  const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) -> VkBool32 {
            auto& counts = *static_cast<Diagnostics*>(user);
            if (IsInvalidImageWrite(data->pMessageIdName, data->pMessage)) {
                ++counts.expected;
            } else {
                std::fprintf(stderr, "%s: %s\n", data->pMessageIdName ? data->pMessageIdName : "Vulkan",
                             data->pMessage ? data->pMessage : "");
                if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ++counts.unexpected;
            }
            return VK_FALSE;
        };
        VkDebugUtilsMessengerEXT listener{};
        ACO_CHECK(create(aco.instance, &info, nullptr, &listener) == VK_SUCCESS);
        const bool compiled = aco.CompileComputePipeline(bad_ptr_img, ref, &st, &cerr);
        destroy(aco.instance, listener, nullptr);
        ACO_CHECK(!compiled && cerr.starts_with("RADV/ACO vkCreateComputePipelines failed"));
        ACO_CHECK(diagnostics.unexpected == 0 && diagnostics.expected <= 1);
        const char* layers = std::getenv("VK_INSTANCE_LAYERS");
        if (layers && std::strstr(layers, "VK_LAYER_KHRONOS_validation")) {
            ACO_CHECK(diagnostics.expected == 1);
        }
        std::printf("  [PASS] malformed image-write diagnostics: %u expected, 0 unexpected\n",
                    diagnostics.expected.load());
        std::printf("  [PASS] PS5_Mesa RADV rejected spirv_to_nir()==NULL cleanly (no SIGSEGV)\n");
    }

    // 7. Tier-0 (VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT) bounded algebraic sweep must NEVER
    //    leave same-bit-size 64->64 nir_op_f2f64 behind for ACO (regression test for f2f64(f2f32(f64))
    //    producing v_cvt_f64_f32 on a 64-bit VGPR pair in Release / crashing ACO assert in Debug).
    {
        std::vector<uint32_t> f2f64_rt = {
            kSpvMagic, 0x00010500u, 0u, 29u, 0u,
            (2u << 16) | 17u, 1u,                                  // OpCapability Shader
            (2u << 16) | 17u, 10u,                                 // OpCapability Float64
            (3u << 16) | 14u, 0u, 1u,                              // OpMemoryModel Logical GLSL450
            (6u << 16) | 15u, 5u, 1u, 0x6E69616Du, 0u, 9u,         // OpEntryPoint GLCompute %1 "main" %9
            (6u << 16) | 16u, 1u, 17u, 64u, 1u, 1u,                // LocalSize 64 1 1
            (4u << 16) | 71u, 6u, 6u, 4u,                          // ArrayStride 4
            (5u << 16) | 72u, 7u, 0u, 35u, 0u,                     // MemberDecorate %7 0 Offset 0
            (3u << 16) | 71u, 7u, 2u,                              // Block
            (4u << 16) | 71u, 9u, 34u, 0u,                         // DescriptorSet 0
            (4u << 16) | 71u, 9u, 33u, 0u,                         // Binding 0
            (3u << 16) | 71u, 19u, 42u,                            // NoContraction on %19 (exact fmul f64)
            (2u << 16) | 19u, 2u,                                  // %2 = void
            (3u << 16) | 33u, 3u, 2u,                              // %3 = fn void()
            (3u << 16) | 22u, 4u, 32u,                             // %4 = f32
            (3u << 16) | 22u, 5u, 64u,                             // %5 = f64
            (3u << 16) | 29u, 6u, 4u,                              // %6 = runtime_array<f32>
            (3u << 16) | 30u, 7u, 6u,                              // %7 = struct { %6 }
            (4u << 16) | 32u, 8u, 12u, 7u,                         // %8 = ptr StorageBuffer %7
            (4u << 16) | 59u, 8u, 9u, 12u,                         // %9 = var StorageBuffer
            (4u << 16) | 21u, 10u, 32u, 0u,                        // %10 = u32
            (4u << 16) | 32u, 11u, 12u, 4u,                        // %11 = ptr StorageBuffer f32
            (4u << 16) | 43u, 10u, 12u, 0u,                        // %12 = 0u
            (4u << 16) | 43u, 10u, 13u, 1u,                        // %13 = 1u
            (4u << 16) | 43u, 10u, 14u, 2u,                        // %14 = 2u
            (5u << 16) | 54u, 2u, 1u, 0u, 3u,                      // OpFunction %1
            (2u << 16) | 248u, 15u,                                // OpLabel
            (6u << 16) | 65u, 11u, 16u, 9u, 12u, 12u,              // %16 = &buf[0]
            (4u << 16) | 61u, 4u, 17u, 16u,                        // %17 = a (f32)
            (6u << 16) | 65u, 11u, 18u, 9u, 12u, 13u,              // %18 = &buf[1]
            (4u << 16) | 61u, 4u, 26u, 18u,                        // %26 = b (f32)
            (4u << 16) | 115u, 5u, 27u, 17u,                       // %27 = f2f64(a)
            (4u << 16) | 115u, 5u, 28u, 26u,                       // %28 = f2f64(b)
            (5u << 16) | 133u, 5u, 19u, 27u, 28u,                  // %19 = exact fmul f64
            (4u << 16) | 115u, 4u, 20u, 19u,                       // %20 = inexact f2f32(%19)
            (4u << 16) | 115u, 5u, 21u, 20u,                       // %21 = inexact f2f64(%20) -> ~f2f64(f2f32(a@64))
            (5u << 16) | 129u, 5u, 22u, 21u, 27u,                  // %22 = fadd %21, %27
            (4u << 16) | 115u, 4u, 23u, 22u,                       // %23 = f2f32(%22)
            (6u << 16) | 65u, 11u, 24u, 9u, 12u, 14u,              // %24 = &buf[2]
            (3u << 16) | 62u, 24u, 23u,                            // OpStore buf[2], %23
            (1u << 16) | 253u,
            (1u << 16) | 56u,
        };
        std::string verr;
        ACO_CHECK(ValidateSpirv(f2f64_rt, &verr));
        const auto ref = ReflectAndAnalyzeSpirv(f2f64_rt);
        ACO_CHECK(ref.hazards.empty());
        if (aco_available) {
            AcoStats st0{}, st1{};
            std::string cerr;
            ACO_CHECK(aco.CompileComputePipeline(f2f64_rt, ref, &st0, &cerr, /*force_tier0=*/true));
            ACO_CHECK(aco.CompileComputePipeline(f2f64_rt, ref, &st1, &cerr, /*force_tier0=*/false));
            ACO_CHECK(st0.code_bytes > 0u && st1.code_bytes > 0u);
            std::printf("  [PASS] PS5_Mesa Tier-0 & Tier-1 f2f64(f2f32(f64)) round-trip safe: T0=%uB T1=%uB\n",
                        st0.code_bytes, st1.code_bytes);
        }
    }

    {
        // Self-test: content-based v2 cache fingerprint invalidates when binary or option changes,
        // and missing-peer skips are classified separately from genuine translation failures.
        const fs::path tmp_dir = fs::temp_directory_path() / ("mariachii_aco_fp_test_" + std::to_string(getpid()));
        std::error_code ec;
        fs::create_directories(tmp_dir, ec);
        const fs::path fake_icd = tmp_dir / "icd.so";
        const fs::path fake_shim = tmp_dir / "shim.so";
        const fs::path fake_exe = tmp_dir / "checker";
        {
            std::ofstream(fake_icd, std::ios::binary) << "icd_bytes_v1";
            std::ofstream(fake_shim, std::ios::binary) << "shim_bytes_v1";
            std::ofstream(fake_exe, std::ios::binary) << "exe_bytes_v1";
        }
        MesaPaths fmp{tmp_dir, fake_icd, fake_shim};
        const std::string fp_a = fmp.Fingerprint(false, false, fake_exe);
        const std::string fp_ir = fmp.Fingerprint(true, false, fake_exe);
        const std::string fp_t0 = fmp.Fingerprint(false, true, fake_exe);
        ACO_CHECK(fp_a.rfind("aco-cache-v2|", 0u) == 0u);
        ACO_CHECK(fp_a != fp_ir);
        ACO_CHECK(fp_a != fp_t0);
        // Same-size content mutation must still change the fingerprint.
        { std::ofstream(fake_icd, std::ios::binary | std::ios::trunc) << "icd_bytes_v2"; }
        const std::string fp_b = fmp.Fingerprint(false, false, fake_exe);
        ACO_CHECK(fp_a != fp_b);
        ACO_CHECK(IsMissingPeerError("missing vs peer"));
        ACO_CHECK(IsMissingPeerError("missing mesh/fs peer"));
        ACO_CHECK(!IsMissingPeerError("indirect call"));
        fs::remove_all(tmp_dir, ec);
        std::printf("  [PASS] ACO v2 content-SHA256 fingerprint & missing-peer classification verified\n");
    }

    // 8. Dynamic AOFFI texture offsets on Maxwell SM53 and Ampere SM86.
    {
        struct VerifyCtx {
            AcoDevice& aco;
            bool aco_available;
            std::vector<uint32_t> min_vs;
            SpirvReflectInfo min_rvs;
        } vctx{aco, aco_available, AcoDevice::MakeMinimalVsSpirv(), {}};
        vctx.min_rvs = ReflectAndAnalyzeSpirv(vctx.min_vs);
        auto verify_fs = [](const char* label, const std::vector<uint32_t>& spv, void* u) -> bool {
            auto& c = *static_cast<VerifyCtx*>(u);
            std::string verr;
            if (!ValidateSpirv(spv, &verr)) {
                std::fprintf(stderr, "FAIL %s: spirv-val: %s\n", label, verr.c_str());
                return false;
            }
            const auto ref = ReflectAndAnalyzeSpirv(spv);
            if (!ref.hazards.empty()) {
                std::fprintf(stderr, "FAIL %s: hazard: %s\n", label, ref.hazards[0].c_str());
                return false;
            }
            if (c.aco_available) {
                AcoStats st{};
                std::string cerr;
                if (!c.aco.CompileGraphicsPipeline(&c.min_vs, &c.min_rvs, nullptr, nullptr,
                                                   &spv, &ref, &st, &cerr) ||
                    st.code_bytes == 0u) {
                    std::fprintf(stderr, "FAIL %s: RADV/ACO: %s\n", label, cerr.c_str());
                    return false;
                }
            }
            return true;
        };
        extern bool RunDynamicAoffiAcoSelfTest(bool (*)(const char*, const std::vector<uint32_t>&, void*), void*);
        ACO_CHECK(RunDynamicAoffiAcoSelfTest(verify_fs, &vctx));
        std::printf("  [PASS] Maxwell SM53 & Ampere SM86 dynamic AOFFI offsets (12 variants) valid SPIR-V + RADV/ACO\n");
    }

    std::printf("mariachii-aco-check: all Layer 6C self-tests PASS\n");
    return 0;
}

struct AcoEntryResult {
    std::string hash;
    std::string stage;
    bool compile_ok = false;
    bool spirv_val_ok = false;
    bool hazard_ok = true;
    bool aco_ok = false;
    bool cache_hit = false;
    AcoStats stats{};
    double ms = 0.0;
    std::string error;

    bool OverallOk() const { return compile_ok && spirv_val_ok && hazard_ok && aco_ok; }
};

std::unordered_map<std::string, AcoStats> LoadAcoCache(const fs::path& cache_path) {
    std::unordered_map<std::string, AcoStats> out;
    if (cache_path.empty() || !fs::is_regular_file(cache_path)) return out;
    std::ifstream ifs(cache_path);
    std::string line;
    bool version_ok = false;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            if (line.find("mariachii-aco-cache-v2") != std::string::npos) {
                version_ok = true;
            }
            continue;
        }
        if (!version_ok) continue;
        std::istringstream ss(line);
        std::string key;
        AcoStats st{};
        if (ss >> key >> st.vgprs >> st.sgprs >> st.scratch_bytes >> st.lds_bytes >> st.code_bytes >> st.max_waves) {
            out[std::move(key)] = st;
        }
    }
    return out;
}

void SaveAcoCache(const fs::path& cache_path, const std::unordered_map<std::string, AcoStats>& cache) {
    if (cache_path.empty()) return;
    std::error_code ec;
    fs::create_directories(cache_path.parent_path(), ec);
    const fs::path tmp = cache_path.string() + ".tmp." + std::to_string(getpid());
    {
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs) return;
        ofs << kAcoCacheHeader << '\n';
        for (const auto& [k, st] : cache) {
            ofs << k << '\t' << st.vgprs << '\t' << st.sgprs << '\t' << st.scratch_bytes << '\t'
                << st.lds_bytes << '\t' << st.code_bytes << '\t' << st.max_waves << '\n';
        }
    }
    fs::rename(tmp, cache_path, ec);
    if (ec) fs::remove(tmp, ec);
}

int RunCorpusAcoSweep(AcoDevice& aco, const std::string& mesa_fingerprint, const fs::path& corpus_dir,
                      const std::string& stage_filter, const std::string& origin_filter, uint32_t jobs,
                      const fs::path& baseline_path, const fs::path& aco_cache_path,
                      const fs::path& json_out_path, bool strict) {
    const auto all_meta = LoadCorpusMeta(corpus_dir);
    auto aco_cache = LoadAcoCache(aco_cache_path);
    std::mutex new_cache_mtx;
    std::vector<std::pair<std::string, AcoStats>> new_cache_entries;

    std::unordered_map<std::string, const CorpusMeta*> by_hash;
    by_hash.reserve(all_meta.size() * 2u + 1u);
    std::vector<const CorpusMeta*> targets;
    std::unordered_set<std::string> seen_gfx_pairs;
    size_t selected_inputs = 0u;
    for (const auto& m : all_meta) {
        by_hash[m.hash] = &m;
    }
    for (const auto& m : all_meta) {
        if (stage_filter != "all" && m.stage != stage_filter) continue;
        if (!origin_filter.empty() &&
            m.origin.find(origin_filter) == std::string::npos &&
            m.origins_raw.find(origin_filter) == std::string::npos) {
            continue;
        }
        ++selected_inputs;
        // Deduplicate paired VS/GS/FS entries when sweeping all stages so each graphics PSO compiles once.
        if (stage_filter == "all" && (m.stage == "vs" || m.stage == "gs" || m.stage == "fs")) {
            const std::string vs_h = (m.stage == "vs") ? m.hash : m.pair_vs;
            const std::string gs_h = (m.stage == "gs") ? m.hash : m.pair_gs;
            const std::string fs_h = (m.stage == "fs") ? m.hash : m.pair_fs;
            if (!vs_h.empty() && !fs_h.empty()) {
                const std::string pkey = vs_h + "|" + gs_h + "|" + fs_h;
                if (!seen_gfx_pairs.insert(pkey).second) continue;
            }
        }
        targets.push_back(&m);
    }

    const auto t_start = std::chrono::steady_clock::now();
    // Cap default concurrency to 4 threads to stay safely inside host RAM guardrails.
    const uint32_t worker_count = std::max(1u, std::min<uint32_t>(
        jobs > 0u ? jobs : 4u, static_cast<uint32_t>(std::max<size_t>(1u, targets.size()))));

    std::vector<AcoEntryResult> results(targets.size());
    std::atomic<size_t> next_idx{0u};
    const fs::path blobs_dir = corpus_dir / "blobs";

    auto worker = [&]() {
        void* raw = mmap(nullptr, kWorkerArenaSize, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw == MAP_FAILED) return;
        auto* arena = static_cast<uint8_t*>(raw);

        auto apply_draw_env = [&](shader::ShaderEnvContext& env, const CorpusMeta& src) {
            env.fastmem_base = arena;
            env.topology = src.topology;
            env.depth_zero_to_one = src.depth_zero_to_one;
            env.y_negate = src.y_negate;
            env.f2i_nan_indefinite = src.f2i_nan_indefinite;
            env.is_maxwell_sass = src.is_maxwell_sass;
            env.tex_cb_slot = static_cast<uint8_t>(src.tex_cb_slot);
            env.has_tex_cb_slot = src.has_tex_cb_slot;
            if (src.has_vtx_attribs) {
                env.has_vtx_attribs = true;
                std::memcpy(env.vtx_attrib_regs, src.vtx_attrib_regs, sizeof(env.vtx_attrib_regs));
            }
            if (src.has_hle_draw_params) {
                env.has_hle_draw_params = true;
                env.hle_cb_bank = src.hle_cb_bank;
                env.hle_bv_off = src.hle_bv_off;
                env.hle_bi_off = src.hle_bi_off;
            }
        };
        auto zero_slot = [&](uint64_t slot_base, uint32_t approx_bytes) {
            const size_t n = std::min<size_t>(kMaxSlotBytes, static_cast<size_t>(approx_bytes) + 4096u);
            std::memset(arena + slot_base, 0, n);
        };
        auto eff_va = [](const CorpusMeta& m, uint64_t fb) {
            return m.gpu_va_hint != 0ull ? m.gpu_va_hint : fb;
        };
        auto record_cache_ok = [&](const std::string& key, const AcoStats& st) {
            if (aco_cache_path.empty() || key.empty()) return;
            std::lock_guard<std::mutex> lk(new_cache_mtx);
            new_cache_entries.emplace_back(key, st);
        };
        auto merge_stats = [](AcoStats& dst, const AcoStats& src) {
            dst.vgprs = std::max(dst.vgprs, src.vgprs);
            dst.sgprs = std::max(dst.sgprs, src.sgprs);
            dst.scratch_bytes = std::max(dst.scratch_bytes, src.scratch_bytes);
            dst.lds_bytes = std::max(dst.lds_bytes, src.lds_bytes);
            dst.code_bytes += src.code_bytes;
            dst.max_waves = std::max(dst.max_waves, src.max_waves);
        };

        while (true) {
            const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= targets.size()) break;
            const CorpusMeta& m = *targets[idx];
            AcoEntryResult r{};
            r.hash = m.hash;
            r.stage = m.stage;
            const auto t0 = std::chrono::steady_clock::now();

            auto check_compute_spv = [&](const std::vector<uint32_t>& spv, bool* hit_out) -> bool {
                // Always run deterministic static hang/hazard analyzer freshly!
                const auto ref = ReflectAndAnalyzeSpirv(spv);
                if (!ref.hazards.empty()) {
                    r.hazard_ok = false;
                    r.error = "hazard: " + ref.hazards[0];
                    return false;
                }
                std::string cache_key;
                if (!aco_cache_path.empty()) {
                    Sha256Hasher h;
                    h.UpdateStr(mesa_fingerprint);
                    h.UpdateStr("cs");
                    h.UpdateSpv(spv);
                    cache_key = h.HexDigest();
                    auto cit = aco_cache.find(cache_key);
                    if (cit != aco_cache.end()) {
                        merge_stats(r.stats, cit->second);
                        if (hit_out) *hit_out = true;
                        return true;
                    }
                }
                std::string verr;
                if (!ValidateSpirv(spv, &verr)) {
                    r.spirv_val_ok = false;
                    r.error = "spirv-val: " + verr;
                    return false;
                }
                std::string cerr;
                AcoStats local_st{};
                if (!aco.CompileComputePipeline(spv, ref, &local_st, &cerr)) {
                    r.aco_ok = false;
                    r.error = cerr;
                    return false;
                }
                merge_stats(r.stats, local_st);
                record_cache_ok(cache_key, local_st);
                return true;
            };

            if (m.stage == "cs") {
                zero_slot(kSlot0Base, m.code_size + 4096u);
                uint64_t cs_cpu = 0ull;
                if (!LoadBlobIntoSlot(arena, kSlot0Base, blobs_dir, m.hash, m.gpu_va_hint, &cs_cpu)) {
                    r.error = "failed to load cs blob";
                } else {
                    shader::ShaderEnvContext env{};
                    env.fastmem_base = arena;
                    env.workgroup_size[0] = m.workgroup_size[0] > 0u ? m.workgroup_size[0] : 64u;
                    env.workgroup_size[1] = m.workgroup_size[1] > 0u ? m.workgroup_size[1] : 1u;
                    env.workgroup_size[2] = m.workgroup_size[2] > 0u ? m.workgroup_size[2] : 1u;
                    env.shared_mem_size = m.shared_mem;
                    env.local_mem_size = m.local_mem;
                    env.is_maxwell_sass = m.is_maxwell_sass;
                    env.tex_cb_slot = static_cast<uint8_t>(m.tex_cb_slot);
                    env.has_tex_cb_slot = m.has_tex_cb_slot;
                    const shader::ProgramView prog{
                        arena + cs_cpu, static_cast<size_t>(m.code_size), eff_va(m, kSlot0Base),
                        m.is_maxwell_sass ? shader::ProgramIsa::Maxwell : shader::ProgramIsa::Sm86,
                        shader::ProgramStage::Compute};
                    auto out = shader::CompileCompute({prog, env.abi, &env});
                    if (!out.ok) {
                        r.error = out.error;
                    } else {
                        r.compile_ok = true;
                        r.spirv_val_ok = true;
                        r.aco_ok = check_compute_spv(out.spirv, &r.cache_hit);
                    }
                }
            } else if (m.stage == "task" || m.stage == "mesh") {
                const std::string& mesh_h = (m.stage == "mesh") ? m.hash : m.pair_mesh;
                const std::string& fs_h = m.pair_fs;
                const std::string& task_h = (m.stage == "task") ? m.hash : m.pair_task;
                auto mit = by_hash.find(mesh_h);
                auto fit = by_hash.find(fs_h);
                if (mit == by_hash.end() || fit == by_hash.end()) {
                    r.error = "missing mesh/fs peer";
                } else {
                    zero_slot(kSlot0Base, 65536u);
                    zero_slot(kSlot1Base, mit->second->code_size + 4096u);
                    zero_slot(kSlot2Base, fit->second->code_size + 4096u);
                    uint64_t task_cpu = 0ull, task_gva = 0ull, mesh_cpu = 0ull, fs_cpu = 0ull;
                    bool loaded_task = false;
                    if (!task_h.empty()) {
                        auto tit = by_hash.find(task_h);
                        if (tit != by_hash.end()) {
                            loaded_task = LoadBlobIntoSlot(arena, kSlot0Base, blobs_dir, task_h,
                                                           tit->second->gpu_va_hint, &task_cpu);
                            if (loaded_task) task_gva = eff_va(*tit->second, kSlot0Base);
                        }
                    }
                    const bool ok_m = LoadBlobIntoSlot(arena, kSlot1Base, blobs_dir, mesh_h, mit->second->gpu_va_hint, &mesh_cpu);
                    const bool ok_f = LoadBlobIntoSlot(arena, kSlot2Base, blobs_dir, fs_h, fit->second->gpu_va_hint, &fs_cpu);
                    if (!ok_m || !ok_f || (m.stage == "task" && !loaded_task)) {
                        r.error = "failed to load mesh bundle blobs";
                    } else {
                        shader::ShaderEnvContext env{};
                        apply_draw_env(env, m);
                        std::memcpy(env.mesh_regs, m.mesh_regs, sizeof(env.mesh_regs));
                        if (!m.mesh_prim_hdr_hex.empty()) {
                            const auto hdr = HexToBytes(m.mesh_prim_hdr_hex);
                            if (hdr.size() == 80u) {
                                std::memcpy(arena + kSlot3Base, hdr.data(), 80u);
                                env.mesh_prim_hdr_ptr = arena + kSlot3Base;
                            }
                        }
                        auto b = shader::CompileSwitch2MeshBundleToSpirv(
                            arena, loaded_task ? task_cpu : 0ull, loaded_task ? task_gva : 0ull,
                            mesh_cpu, eff_va(*mit->second, kSlot1Base),
                            fs_cpu, eff_va(*fit->second, kSlot2Base), &env);
                        if (!b.ok) {
                            r.error = b.error;
                        } else {
                            r.compile_ok = true;
                            r.spirv_val_ok = true;
                            bool all_ok = true;
                            bool all_hit = true;
                            if (m.stage == "task") {
                                if (!b.task_cs_spirv.empty()) {
                                    bool h1 = false;
                                    all_ok = all_ok && check_compute_spv(b.task_cs_spirv, &h1);
                                    all_hit = all_hit && h1;
                                }
                                if (all_ok && !b.dist_cs_spirv.empty()) {
                                    bool h2 = false;
                                    all_ok = all_ok && check_compute_spv(b.dist_cs_spirv, &h2);
                                    all_hit = all_hit && h2;
                                }
                            } else {
                                if (!b.mesh_cs_spirv.empty()) {
                                    bool h1 = false;
                                    all_ok = all_ok && check_compute_spv(b.mesh_cs_spirv, &h1);
                                    all_hit = all_hit && h1;
                                }
                                if (all_ok && !b.emul_vs_spirv.empty()) {
                                    const auto rvs = ReflectAndAnalyzeSpirv(b.emul_vs_spirv);
                                    if (!rvs.hazards.empty()) {
                                        r.hazard_ok = false; r.error = "hazard(emul_vs): " + rvs.hazards[0]; all_ok = false;
                                    } else {
                                        std::string ckey;
                                        bool hit_vs = false;
                                        if (!aco_cache_path.empty()) {
                                            Sha256Hasher h;
                                            h.UpdateStr(mesa_fingerprint);
                                            h.UpdateStr("emul_vs");
                                            h.UpdateSpv(b.emul_vs_spirv);
                                            ckey = h.HexDigest();
                                            auto cit = aco_cache.find(ckey);
                                            if (cit != aco_cache.end()) {
                                                merge_stats(r.stats, cit->second);
                                                hit_vs = true;
                                            }
                                        }
                                        if (!hit_vs) {
                                            all_hit = false;
                                            std::string verr, cerr;
                                            if (!ValidateSpirv(b.emul_vs_spirv, &verr)) {
                                                r.spirv_val_ok = false; r.error = "spirv-val(emul_vs): " + verr; all_ok = false;
                                            } else {
                                                AcoStats local_st{};
                                                all_ok = aco.CompileGraphicsPipeline(&b.emul_vs_spirv, &rvs, nullptr, nullptr, nullptr, nullptr, &local_st, &cerr);
                                                if (!all_ok) r.error = cerr;
                                                else {
                                                    merge_stats(r.stats, local_st);
                                                    record_cache_ok(ckey, local_st);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            r.aco_ok = all_ok;
                            r.cache_hit = all_ok && all_hit;
                        }
                    }
                }
            } else {
                // Graphics: vs, gs, fs (compile paired VS(+GS)+FS through PS5_Mesa RADV/ACO).
                const std::string vs_h = (m.stage == "vs") ? m.hash : m.pair_vs;
                const std::string gs_h = (m.stage == "gs") ? m.hash : m.pair_gs;
                const std::string fs_h = (m.stage == "fs") ? m.hash : m.pair_fs;
                auto vit = by_hash.find(vs_h);
                if (vit == by_hash.end()) {
                    r.error = "missing vs peer";
                } else {
                    auto git = by_hash.find(gs_h);
                    auto fit = by_hash.find(fs_h);
                    zero_slot(kSlot0Base, vit->second->code_size + 4096u);
                    uint64_t vs_cpu = 0ull, gs_cpu = 0ull, fs_cpu = 0ull;
                    const bool ok_vs = LoadBlobIntoSlot(arena, kSlot0Base, blobs_dir, vs_h, vit->second->gpu_va_hint, &vs_cpu);
                    bool ok_gs = false;
                    if (git != by_hash.end()) {
                        zero_slot(kSlot1Base, git->second->code_size + 4096u);
                        ok_gs = LoadBlobIntoSlot(arena, kSlot1Base, blobs_dir, gs_h, git->second->gpu_va_hint, &gs_cpu);
                    }
                    bool ok_fs = false;
                    if (fit != by_hash.end()) {
                        zero_slot(kSlot2Base, fit->second->code_size + 4096u);
                        ok_fs = LoadBlobIntoSlot(arena, kSlot2Base, blobs_dir, fs_h, fit->second->gpu_va_hint, &fs_cpu);
                    }
                    if (!ok_vs || (m.stage == "gs" && !ok_gs) || (m.stage == "fs" && !ok_fs)) {
                        r.error = "failed to load graphics blobs";
                    } else {
                        shader::ShaderEnvContext env{};
                        apply_draw_env(env, m);
                        auto pair = shader::CompileSwitch2GraphicsPairToSpirv(
                            arena, vs_cpu, eff_va(*vit->second, kSlot0Base),
                            ok_fs ? fs_cpu : 0ull, ok_fs ? eff_va(*fit->second, kSlot2Base) : 0ull,
                            &env,
                            ok_gs ? gs_cpu : 0ull, ok_gs ? eff_va(*git->second, kSlot1Base) : 0ull);
                        if (!pair.ok) {
                            r.error = pair.error;
                        } else {
                            r.compile_ok = true;
                            const auto rvs = ReflectAndAnalyzeSpirv(pair.vs_spirv);
                            SpirvReflection rgs{}, rfs{};
                            if (!pair.gs_spirv.empty()) rgs = ReflectAndAnalyzeSpirv(pair.gs_spirv);
                            if (!pair.fs_spirv.empty()) rfs = ReflectAndAnalyzeSpirv(pair.fs_spirv);
                            if (!rvs.hazards.empty()) { r.spirv_val_ok = true; r.hazard_ok = false; r.error = "hazard(vs): " + rvs.hazards[0]; }
                            else if (!rgs.hazards.empty()) { r.spirv_val_ok = true; r.hazard_ok = false; r.error = "hazard(gs): " + rgs.hazards[0]; }
                            else if (!rfs.hazards.empty()) { r.spirv_val_ok = true; r.hazard_ok = false; r.error = "hazard(fs): " + rfs.hazards[0]; }
                            else {
                                std::string ckey;
                                if (!aco_cache_path.empty()) {
                                    Sha256Hasher h;
                                    h.UpdateStr(mesa_fingerprint);
                                    h.UpdateStr("gfx");
                                    h.UpdateSpv(pair.vs_spirv);
                                    h.UpdateSpv(pair.gs_spirv);
                                    h.UpdateSpv(pair.fs_spirv);
                                    ckey = h.HexDigest();
                                    auto cit = aco_cache.find(ckey);
                                    if (cit != aco_cache.end()) {
                                        r.spirv_val_ok = true;
                                        r.aco_ok = true;
                                        r.cache_hit = true;
                                        r.stats = cit->second;
                                    }
                                }
                                if (!r.cache_hit) {
                                    std::string verr;
                                    bool val_ok = ValidateSpirv(pair.vs_spirv, &verr);
                                    if (val_ok && !pair.gs_spirv.empty()) val_ok = ValidateSpirv(pair.gs_spirv, &verr);
                                    if (val_ok && !pair.fs_spirv.empty()) val_ok = ValidateSpirv(pair.fs_spirv, &verr);
                                    r.spirv_val_ok = val_ok;
                                    if (!val_ok) {
                                        r.error = "spirv-val: " + verr;
                                    } else {
                                        std::string cerr;
                                        r.aco_ok = aco.CompileGraphicsPipeline(
                                            &pair.vs_spirv, &rvs,
                                            pair.gs_spirv.empty() ? nullptr : &pair.gs_spirv,
                                            pair.gs_spirv.empty() ? nullptr : &rgs,
                                            pair.fs_spirv.empty() ? nullptr : &pair.fs_spirv,
                                            pair.fs_spirv.empty() ? nullptr : &rfs,
                                            &r.stats, &cerr);
                                        if (!r.aco_ok) r.error = cerr;
                                        else record_cache_ok(ckey, r.stats);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            results[idx] = std::move(r);
        }
        munmap(raw, kWorkerArenaSize);
    };

    std::vector<std::thread> threads;
    threads.reserve(worker_count);
    for (uint32_t t = 0u; t < worker_count; ++t) threads.emplace_back(worker);
    for (auto& th : threads) th.join();

    if (!new_cache_entries.empty() && !aco_cache_path.empty()) {
        for (const auto& [k, st] : new_cache_entries) aco_cache[k] = st;
        SaveAcoCache(aco_cache_path, aco_cache);
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();

    uint32_t ok_cnt = 0u, compile_fail = 0u, missing_peer = 0u, translate_fail = 0u;
    uint32_t val_fail = 0u, hazard_fail = 0u, aco_fail = 0u, cache_hits = 0u, fresh_compiles = 0u;
    uint32_t max_vgprs = 0u, max_sgprs = 0u, max_scratch = 0u, max_lds = 0u, scratch_spillers = 0u;
    std::map<std::string, std::array<uint32_t, 5>> by_stage; // total, ok, compile_fail, hazard_fail, aco_fail
    std::vector<std::string> non_peer_errors;
    for (const auto& r : results) {
        auto& st = by_stage[r.stage];
        ++st[0];
        if (r.OverallOk()) { ++ok_cnt; ++st[1]; }
        if (r.cache_hit) ++cache_hits;
        else if (r.aco_ok) ++fresh_compiles;
        if (!r.compile_ok) {
            ++compile_fail;
            ++st[2];
            if (IsMissingPeerError(r.error)) {
                ++missing_peer;
            } else {
                ++translate_fail;
                if (non_peer_errors.size() < 16u) {
                    non_peer_errors.push_back(r.stage + ":" + r.hash.substr(0u, 12u) + " (" + r.error + ")");
                }
            }
        }
        else if (!r.spirv_val_ok) { ++val_fail; }
        else if (!r.hazard_ok) { ++hazard_fail; ++st[3]; }
        else if (!r.aco_ok) { ++aco_fail; ++st[4]; }
        max_vgprs = std::max(max_vgprs, r.stats.vgprs);
        max_sgprs = std::max(max_sgprs, r.stats.sgprs);
        max_scratch = std::max(max_scratch, r.stats.scratch_bytes);
        max_lds = std::max(max_lds, r.stats.lds_bytes);
        if (r.stats.scratch_bytes > kDefaultMaxScratchBytes) ++scratch_spillers;
    }

    std::vector<std::string> regressions;
    if (!baseline_path.empty() && fs::is_regular_file(baseline_path)) {
        const auto prev_ok = LoadBaselineOkHashes(baseline_path);
        for (const auto& r : results) {
            if (!r.OverallOk() && prev_ok.count(r.hash)) {
                regressions.push_back(r.stage + ":" + r.hash.substr(0u, 12u) + " (" + r.error + ")");
            }
        }
    }

    std::printf("Layer 6C (PS5_Mesa RADV/ACO gfx1030 | device=%s | workers=%u | cache_hits=%u fresh=%u/%zu | %.1f ms):\n",
                aco.device_name.c_str(), worker_count, cache_hits, fresh_compiles, results.size(), elapsed_ms);
    for (const auto& [stage, st] : by_stage) {
        std::printf("  %-5s total=%4u ok=%4u compile_fail=%u hazard_fail=%u aco_fail=%u\n",
                    stage.c_str(), st[0], st[1], st[2], st[3], st[4]);
    }
    std::printf("  TOTAL=%zu PASS=%u compile_fail=%u (missing_peer=%u translate_fail=%u) val_fail=%u hazard_fail=%u aco_fail=%u | "
                "max_vgpr=%u max_sgpr=%u max_scratch=%uB max_lds=%uB high_spill=%u | regressions=%zu\n",
                results.size(), ok_cnt, compile_fail, missing_peer, translate_fail, val_fail, hazard_fail, aco_fail,
                max_vgprs, max_sgprs, max_scratch, max_lds, scratch_spillers, regressions.size());
    for (const auto& e : non_peer_errors) {
        std::printf("  TRANSLATE_FAIL: %s\n", e.c_str());
    }
    for (size_t i = 0u; i < std::min<size_t>(regressions.size(), 16u); ++i) {
        std::printf("  REGRESSION: %s\n", regressions[i].c_str());
    }

    if (!json_out_path.empty()) {
        std::error_code ec;
        fs::create_directories(json_out_path.parent_path(), ec);
        std::ofstream ofs(json_out_path, std::ios::trunc);
        if (ofs) {
            ofs << "{\n"
                << "  \"device\": \"" << EscapeJson(aco.device_name) << "\",\n"
                << "  \"is_ps5_radv\": " << (aco.is_ps5_radv ? "true" : "false") << ",\n"
                << "  \"stage_filter\": \"" << EscapeJson(stage_filter) << "\",\n"
                << "  \"cache_key\": \"" << EscapeJson(mesa_fingerprint) << "\",\n"
                << "  \"selected_inputs\": " << selected_inputs << ",\n"
                << "  \"total\": " << results.size() << ",\n"
                << "  \"passed\": " << ok_cnt << ",\n"
                << "  \"cache_hits\": " << cache_hits << ",\n"
                << "  \"fresh_compiles\": " << fresh_compiles << ",\n"
                << "  \"cache_misses\": " << (results.size() - cache_hits) << ",\n"
                << "  \"compile_fail\": " << compile_fail << ",\n"
                << "  \"missing_vertex_peer\": " << missing_peer << ",\n"
                << "  \"translate_fail\": " << translate_fail << ",\n"
                << "  \"spirv_val_fail\": " << val_fail << ",\n"
                << "  \"hazard_fail\": " << hazard_fail << ",\n"
                << "  \"aco_fail\": " << aco_fail << ",\n"
                << "  \"max_vgprs\": " << max_vgprs << ",\n"
                << "  \"max_sgprs\": " << max_sgprs << ",\n"
                << "  \"max_scratch_bytes\": " << max_scratch << ",\n"
                << "  \"max_lds_bytes\": " << max_lds << ",\n"
                << "  \"elapsed_ms\": " << elapsed_ms << ",\n"
                << "  \"translate_errors\": [";
            for (size_t i = 0u; i < non_peer_errors.size(); ++i) {
                if (i > 0u) ofs << ", ";
                ofs << "\"" << EscapeJson(non_peer_errors[i]) << "\"";
            }
            ofs << "],\n  \"regressions\": [";
            for (size_t i = 0u; i < regressions.size(); ++i) {
                if (i > 0u) ofs << ", ";
                ofs << "\"" << EscapeJson(regressions[i]) << "\"";
            }
            for (bool passed : {true, false}) {
                ofs << "],\n  \"" << (passed ? "ok_hashes" : "failed_hashes") << "\": [";
                bool first = true;
                for (const auto& r : results) {
                    if (r.OverallOk() != passed) continue;
                    if (!first) ofs << ", ";
                    first = false;
                    ofs << "\"" << r.hash << "\"";
                }
            }
            ofs << "]\n}\n";
        }
    }

    if (!regressions.empty()) return 1;
    if (strict && (val_fail > 0u || hazard_fail > 0u || aco_fail > 0u)) return 1;
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const MesaPaths mp = LocatePs5Mesa(argc > 0 ? argv[0] : nullptr);
    MaybeReexecWithPs5Mesa(argc, argv, mp);
    std::atexit(CleanupTempIcd);

    bool self_test = false;
    bool strict = false;
    bool validate_aco_ir = false;
    bool no_cache = false;
    bool tier0 = false;
    uint32_t jobs = 0u;
    std::string stage_filter = "all";
    std::string origin_filter;
    fs::path corpus_dir;
    fs::path baseline_path;
    fs::path aco_cache_path;
    fs::path json_out_path;
    fs::path spv_path;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-test") == 0) self_test = true;
        else if (std::strcmp(argv[i], "--strict") == 0) strict = true;
        else if (std::strcmp(argv[i], "--no-reexec") == 0) {}
        else if (std::strcmp(argv[i], "--validate-aco-ir") == 0) validate_aco_ir = true;
        else if (std::strcmp(argv[i], "--no-cache") == 0) no_cache = true;
        else if (std::strcmp(argv[i], "--tier0") == 0) tier0 = true;
        else if (std::strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_dir = argv[++i];
        else if (std::strcmp(argv[i], "--stage") == 0 && i + 1 < argc) stage_filter = argv[++i];
        else if (std::strcmp(argv[i], "--origin-filter") == 0 && i + 1 < argc) origin_filter = argv[++i];
        else if (std::strcmp(argv[i], "--jobs") == 0 && i + 1 < argc) jobs = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--baseline") == 0 && i + 1 < argc) baseline_path = argv[++i];
        else if (std::strcmp(argv[i], "--aco-cache") == 0 && i + 1 < argc) aco_cache_path = argv[++i];
        else if (std::strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) json_out_path = argv[++i];
        else if (std::strcmp(argv[i], "--spv") == 0 && i + 1 < argc) spv_path = argv[++i];
        else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("Usage: mariachii-aco-check (--self-test | --spv <file.spv> | --corpus <dir>) "
                        "[--stage all|vs|gs|fs|cs|task|mesh] [--origin-filter <substr>] [--jobs N] "
                        "[--validate-aco-ir] [--aco-cache <tsv>] [--no-cache] "
                        "[--baseline <json>] [--json-out <json>] [--strict]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    AcoDevice aco;
    aco.tier0 = tier0;
    const bool aco_available = mp.valid() && aco.Init(self_test);
    if (self_test && mp.valid() && !aco_available) return 1;

    if (self_test) return RunSelfTest(aco, aco_available);

    if (!spv_path.empty()) {
        std::vector<uint8_t> raw;
        if (!ReadFileBytes(spv_path, raw) || (raw.size() & 3u) != 0u) {
            std::fprintf(stderr, "aco-check: failed to read SPIR-V file: %s\n", spv_path.c_str());
            return 1;
        }
        std::vector<uint32_t> words(raw.size() / 4u);
        std::memcpy(words.data(), raw.data(), raw.size());
        std::string verr;
        if (!ValidateSpirv(words, &verr)) {
            std::fprintf(stderr, "FAIL spirv-val: %s\n", verr.c_str());
            return 1;
        }
        const auto ref = ReflectAndAnalyzeSpirv(words);
        if (!ref.hazards.empty()) {
            std::fprintf(stderr, "FAIL hazard: %s\n", ref.hazards[0].c_str());
            return 1;
        }
        if (aco_available) {
            AcoStats st{};
            std::string cerr;
            const bool ok = (ref.exec_model == 5u)
                                ? aco.CompileComputePipeline(words, ref, &st, &cerr)
                                : aco.CompileGraphicsPipeline(
                                      ref.exec_model == 0u ? &words : nullptr, ref.exec_model == 0u ? &ref : nullptr,
                                      ref.exec_model == 3u ? &words : nullptr, ref.exec_model == 3u ? &ref : nullptr,
                                      ref.exec_model == 4u ? &words : nullptr, ref.exec_model == 4u ? &ref : nullptr,
                                      &st, &cerr);
            if (!ok) {
                std::fprintf(stderr, "FAIL RADV/ACO: %s\n", cerr.c_str());
                return 1;
            }
            std::printf("PASS %s (%s): code=%uB sgpr=%u vgpr=%u scratch=%uB lds=%uB max_waves=%u\n",
                        spv_path.c_str(), aco.device_name.c_str(),
                        st.code_bytes, st.sgprs, st.vgprs, st.scratch_bytes, st.lds_bytes, st.max_waves);
        } else {
            std::printf("PASS %s (static-only; PS5_Mesa not built at ../PS5_Mesa)\n", spv_path.c_str());
        }
        return 0;
    }

    if (corpus_dir.empty()) {
        std::fprintf(stderr, "Specify --self-test, --spv <file.spv>, or --corpus <dir>\n");
        return 2;
    }
    if (!aco_available) {
        std::fprintf(stderr, "aco-check: PS5_Mesa host RADV/ACO runtime unavailable (expected ../PS5_Mesa/build-host & build-shim)\n");
        return 1;
    }
    if (!no_cache && aco_cache_path.empty()) {
        aco_cache_path = corpus_dir / "aco_result_cache.tsv";
    } else if (no_cache) {
        aco_cache_path.clear();
    }
    return RunCorpusAcoSweep(aco, mp.Fingerprint(validate_aco_ir, tier0, argc > 0 ? fs::path(argv[0]) : fs::path{}),
                             corpus_dir, stage_filter, origin_filter, jobs, baseline_path, aco_cache_path,
                             json_out_path, strict);
}
