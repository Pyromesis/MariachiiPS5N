# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

function(mariachii_compiler target host)
    set(MARIACHII_SHADER_BACKEND native CACHE STRING "Shader translation backend")
    set(choices native)
    set_property(CACHE MARIACHII_SHADER_BACKEND PROPERTY STRINGS ${choices})
    if(NOT MARIACHII_SHADER_BACKEND IN_LIST choices)
        message(FATAL_ERROR "Unsupported shader compiler for ${target}: ${MARIACHII_SHADER_BACKEND}")
    endif()
    set_property(SOURCE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/compiler_registry.cpp" APPEND
        PROPERTY COMPILE_DEFINITIONS MARIACHII_COMPILER_DEFAULT="${MARIACHII_SHADER_BACKEND}")
endfunction()
