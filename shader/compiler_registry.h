// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/compiler_interface.h"

#include <string_view>

namespace mariachii::shader {

enum class CompilerBackend : uint8_t { Native, NativeCompute, Invalid };

constexpr CompilerBackend ParseCompilerBackend(std::string_view value) {
    if (value == "native") return CompilerBackend::Native;
#if defined(MARIACHII_HOST_BUILD)
    if (value == "native_compute") return CompilerBackend::NativeCompute;
#endif
    return CompilerBackend::Invalid;
}

// Selected once before translation. A worker cannot change backend under a live cache.
CompilerBackend ActiveCompilerBackend() noexcept;
const char* CompilerBackendName() noexcept;

#if defined(MARIACHII_HOST_BUILD)
// The differential verifier checks the observable result, not the ordering of
// IDs or the exact instruction stream chosen by an optimizer.
struct ComputeVerifier {
    void* user = nullptr;
    bool (*validate)(const uint32_t*, size_t, void*) = nullptr;
    bool (*execute_pair)(const CompileInput&, const Switch2SpirvOutput&,
                         const Switch2SpirvOutput&, void*) = nullptr;
};
enum class Comparison : uint8_t { Match, Failed, Reflection, NoValidator, InvalidModule, NoExecution, Output };
Comparison CompareCompute(const CompileInput& in, const Switch2SpirvOutput& reference,
                          const Switch2SpirvOutput& candidate, const ComputeVerifier& verifier);
Switch2SpirvOutput CompileComputeWith(const CompileInput& input, CompilerBackend backend,
                                    const ComputeVerifier& verifier = {});
#endif

} // namespace mariachii::shader
