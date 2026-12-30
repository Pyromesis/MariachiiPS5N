// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/compiler_interface.h"

namespace mariachii::shader::native {

Switch2SpirvOutput CompileComputeProgram(const CompileInput& in);

} // namespace mariachii::shader::native
