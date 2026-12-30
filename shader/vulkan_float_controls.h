// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/compiler_interface.h"

#include <vulkan/vulkan.h>

namespace mariachii::shader {

// Translation and offline verification must advertise identical float modes
// on the same physical device. These are properties, not optional features.
inline HostFloatControls FloatControlsFor(const VkPhysicalDeviceVulkan12Properties& p12) {
    HostFloatControls fc{};
    fc.separate_denorm = (p12.denormBehaviorIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL);
    fc.separate_rounding = (p12.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL);
    fc.fp16_shared_with_fp64 =
        (p12.denormBehaviorIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY ||
         p12.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY);
    fc.fp16_independent_of_fp32 =
        (p12.denormBehaviorIndependence != VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE &&
         p12.roundingModeIndependence != VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE);
    fc.fp16_denorm_preserve = (p12.shaderDenormPreserveFloat16 == VK_TRUE);
    fc.fp32_denorm_preserve = (p12.shaderDenormPreserveFloat32 == VK_TRUE);
    fc.fp64_denorm_preserve = (p12.shaderDenormPreserveFloat64 == VK_TRUE);
    fc.fp16_denorm_flush = (p12.shaderDenormFlushToZeroFloat16 == VK_TRUE);
    fc.fp32_denorm_flush = (p12.shaderDenormFlushToZeroFloat32 == VK_TRUE);
    fc.fp16_rounding_rte = (p12.shaderRoundingModeRTEFloat16 == VK_TRUE);
    fc.fp64_rounding_rte = (p12.shaderRoundingModeRTEFloat64 == VK_TRUE);
    fc.fp16_signed_zero_nan_preserve = (p12.shaderSignedZeroInfNanPreserveFloat16 == VK_TRUE);
    fc.fp32_signed_zero_nan_preserve = (p12.shaderSignedZeroInfNanPreserveFloat32 == VK_TRUE);
    fc.fp64_signed_zero_nan_preserve = (p12.shaderSignedZeroInfNanPreserveFloat64 == VK_TRUE);
    return fc;
}

} // namespace mariachii::shader
