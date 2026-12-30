// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/compiler_registry.h"

#include "shader/native/graphics.h"
#include "shader/native/program.h"
#include "shader/spirv_cache.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#ifndef MARIACHII_COMPILER_DEFAULT
#define MARIACHII_COMPILER_DEFAULT "native"
#endif

namespace mariachii::shader {
namespace {

constexpr CompilerBackend kDefault = ParseCompilerBackend(MARIACHII_COMPILER_DEFAULT);
static_assert(kDefault != CompilerBackend::Invalid);

#if defined(MARIACHII_HOST_BUILD)
CompilerBackend SelectedBackend() {
    const char* requested = std::getenv("MARIACHII_SHADER_BACKEND");
    return requested ? ParseCompilerBackend(requested) : kDefault;
}
const auto backend = SelectedBackend();
#else
constexpr auto backend = kDefault;
#endif

template <typename Output>
Output Reject(const char* error) {
    Output out{};
    std::snprintf(out.error, sizeof(out.error), "%s", error);
    return out;
}

bool ValidCompute(const CompileInput& input) {
    return input.program.stage == ProgramStage::Compute && input.program.Valid() &&
           !(input.program.size % input.program.InstructionSize()) && input.abi.Compatible() &&
           (!input.env || input.env->is_maxwell_sass == (input.program.isa == ProgramIsa::Maxwell));
}

Switch2GraphicsSpirvPair CompileNativeGraphicsPair(const ProgramView& vs, const ProgramView& tcs,
                                                 const ProgramView& tes, const ProgramView& gs,
                                                 const ProgramView& fs, const ShaderEnvContext& env) {
    return native::LinkGraphics({vs, tcs, tes, gs, fs}, env);
}

Switch2MeshSpirvBundle CompileNativeMeshBundle(const ProgramView& task, const ProgramView& mesh,
                                               const ProgramView& fs, const ShaderEnvContext& env) {
    return native::LinkMesh(task, mesh, fs, env);
}

} // namespace

CompilerBackend ActiveCompilerBackend() noexcept { return backend; }

const char* CompilerBackendName() noexcept {
    switch (backend) {
    case CompilerBackend::Native: return "native";
    case CompilerBackend::NativeCompute: return "native_compute";
    default: return "invalid";
    }
}

#if defined(MARIACHII_HOST_BUILD)
void DumpHostSpirvIfRequested(const char* prefix, uint64_t gpu_va, const std::vector<uint32_t>& spv) {
    const char* dump_dir = std::getenv("MARIACHII_DUMP_SPIRV");
    if (!dump_dir || dump_dir[0] == '\0' || spv.empty()) return;
    char path[512];
    std::snprintf(path, sizeof(path), "%s/%s_%010llx.spv",
                  dump_dir, prefix, static_cast<unsigned long long>(gpu_va));
    if (FILE* fp = std::fopen(path, "wb")) {
        std::fwrite(spv.data(), sizeof(uint32_t), spv.size(), fp);
        std::fclose(fp);
    }
}

Comparison CompareCompute(const CompileInput& in, const Switch2SpirvOutput& a, const Switch2SpirvOutput& b,
                          const ComputeVerifier& verifier) {
    if (!ValidCompute(in) || !a.ok || !b.ok || a.spirv.empty() || b.spirv.empty()) return Comparison::Failed;
    if (a.bindings != b.bindings || a.handle_programs != b.handle_programs ||
        a.unbound_ssbo_slots != b.unbound_ssbo_slots || a.mapped_ssbo_slots != b.mapped_ssbo_slots ||
        a.mapped_ssbo_keys != b.mapped_ssbo_keys || a.cbuf_mask != b.cbuf_mask ||
        !std::equal(std::begin(a.cbuf_used_sizes), std::end(a.cbuf_used_sizes), std::begin(b.cbuf_used_sizes)) ||
        a.ssbo_count != b.ssbo_count || a.texture_count != b.texture_count || a.image_count != b.image_count ||
        a.invocations != b.invocations || a.uses_render_area != b.uses_render_area ||
        a.uses_rescaling != b.uses_rescaling || a.uses_hmma != b.uses_hmma ||
        a.uses_bindless_tic_heap != b.uses_bindless_tic_heap || a.ptr_list_fill != b.ptr_list_fill ||
        a.batch_transfer != b.batch_transfer) return Comparison::Reflection;
    if (!verifier.validate) return Comparison::NoValidator;
    for (const auto* out : {&a, &b}) {
        if (!verifier.validate(out->spirv.data(), out->spirv.size(), verifier.user))
            return Comparison::InvalidModule;
    }
    if (!verifier.execute_pair) return Comparison::NoExecution;
    return verifier.execute_pair(in, a, b, verifier.user) ? Comparison::Match : Comparison::Output;
}

Switch2SpirvOutput CompileComputeWith(const CompileInput& input, CompilerBackend which,
                                    const ComputeVerifier& verifier) {
    if (!ValidCompute(input)) return Reject<Switch2SpirvOutput>("invalid compute program or ABI");
    if (which != CompilerBackend::Native && which != CompilerBackend::NativeCompute)
        return Reject<Switch2SpirvOutput>("invalid compiler backend");
    auto compiled = native_cache::CachedCompileCompute(input, &native::CompileComputeProgram);
    if (!compiled.ok || which == CompilerBackend::NativeCompute ||
        (!verifier.validate && !verifier.execute_pair)) {
        return compiled;
    }
    switch (CompareCompute(input, compiled, compiled, verifier)) {
    case Comparison::Match: return compiled;
    case Comparison::Reflection: return Reject<Switch2SpirvOutput>("compute reflection mismatch");
    case Comparison::NoValidator: return Reject<Switch2SpirvOutput>("differential validation missing");
    case Comparison::InvalidModule: return Reject<Switch2SpirvOutput>("differential validation failed");
    case Comparison::NoExecution: return Reject<Switch2SpirvOutput>("differential execution missing");
    case Comparison::Output: return Reject<Switch2SpirvOutput>("compute results differ");
    default: return Reject<Switch2SpirvOutput>("incomplete compute comparison");
    }
}
#endif

Switch2SpirvOutput CompileCompute(const CompileInput& input) {
#if defined(MARIACHII_HOST_BUILD)
    auto out = CompileComputeWith(input, backend);
    if (out.ok) DumpHostSpirvIfRequested("cs", input.program.gpu_va, out.spirv);
    return out;
#else
    if (!ValidCompute(input)) return Reject<Switch2SpirvOutput>("invalid compute program or ABI");
    return native_cache::CachedCompileCompute(input, &native::CompileComputeProgram);
#endif
}

Switch2SpirvOutput CompileSwitch2ComputeToSpirv(const uint8_t* memory, uint64_t cpu_va,
                                              uint64_t gpu_va, const ShaderEnvContext* env) {
    if (!memory || cpu_va < 0x100000ull || cpu_va >= 0x4000000000ull)
        return Reject<Switch2SpirvOutput>("invalid program mapping");
    std::vector<uint8_t> scratch;
    const ProgramView view = native_cache::LinearizeProgramView(
        memory, cpu_va, gpu_va, ProgramStage::Compute, env, scratch);
    return CompileCompute({view, {}, env});
}

Switch2SpirvOutput CompileSwitch2ShaderToSpirv(const uint8_t* memory, uint64_t cpu_va, uint64_t gpu_va,
                                             uint32_t stage) {
    if (stage > static_cast<uint32_t>(ProgramStage::Mesh))
        return Reject<Switch2SpirvOutput>("invalid program stage");
    if (stage == static_cast<uint32_t>(ProgramStage::Compute))
        return CompileSwitch2ComputeToSpirv(memory, cpu_va, gpu_va);
    if (backend == CompilerBackend::Native)
        return native::CompileStage({native::Mapped(memory, cpu_va, gpu_va, ProgramStage(stage), nullptr), {}, nullptr});
    return Reject<Switch2SpirvOutput>("unverified single graphics stage");
}

Switch2GraphicsSpirvPair CompileSwitch2GraphicsPairToSpirv(
        const uint8_t* memory, uint64_t vs_cpu, uint64_t vs_gpu, uint64_t fs_cpu, uint64_t fs_gpu,
        const ShaderEnvContext* env, uint64_t gs_cpu, uint64_t gs_gpu, uint64_t tcs_cpu, uint64_t tcs_gpu,
        uint64_t tes_cpu, uint64_t tes_gpu) {
    if (backend != CompilerBackend::Native)
        return Reject<Switch2GraphicsSpirvPair>("unverified graphics pair");
    auto out = native_cache::CachedCompileGraphicsPair(
        memory, vs_cpu, vs_gpu, fs_cpu, fs_gpu, env, gs_cpu, gs_gpu,
        tcs_cpu, tcs_gpu, tes_cpu, tes_gpu, &CompileNativeGraphicsPair);
#if defined(MARIACHII_HOST_BUILD)
    if (out.ok) {
        DumpHostSpirvIfRequested("vs", vs_gpu, out.vs_spirv);
        DumpHostSpirvIfRequested("fs", fs_gpu, out.fs_spirv);
        if (!out.gs_spirv.empty()) DumpHostSpirvIfRequested("gs", gs_gpu, out.gs_spirv);
        if (!out.tcs_spirv.empty()) DumpHostSpirvIfRequested("tcs", tcs_gpu, out.tcs_spirv);
        if (!out.tes_spirv.empty()) DumpHostSpirvIfRequested("tes", tes_gpu, out.tes_spirv);
    }
#endif
    return out;
}

Switch2MeshSpirvBundle CompileSwitch2MeshBundleToSpirv(
        const uint8_t* memory, uint64_t task_cpu, uint64_t task_gpu, uint64_t mesh_cpu, uint64_t mesh_gpu,
        uint64_t fs_cpu, uint64_t fs_gpu, const ShaderEnvContext* env) {
    if (backend != CompilerBackend::Native)
        return Reject<Switch2MeshSpirvBundle>("selected backend does not implement mesh bundles");
    auto out = native_cache::CachedCompileMeshBundle(
        memory, task_cpu, task_gpu, mesh_cpu, mesh_gpu, fs_cpu, fs_gpu, env,
        &CompileNativeMeshBundle);
#if defined(MARIACHII_HOST_BUILD)
    if (out.ok) {
        if (!out.task_cs_spirv.empty()) DumpHostSpirvIfRequested("task", task_gpu, out.task_cs_spirv);
        DumpHostSpirvIfRequested("mesh", mesh_gpu, out.mesh_cs_spirv);
        DumpHostSpirvIfRequested("fs", fs_gpu, out.fs_spirv);
    }
#endif
    return out;
}

} // namespace mariachii::shader
