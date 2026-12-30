// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/native/graphics.h"

namespace mariachii::shader::native {

Switch2SpirvOutput CompileMaxwellStage(const CompileInput& source, const StageLink& link = {});
Switch2SpirvOutput CompileMaxwellCompute(const CompileInput& source);

} // namespace mariachii::shader::native
