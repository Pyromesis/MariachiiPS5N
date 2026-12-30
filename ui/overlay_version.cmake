# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

function(mariachii_overlay_version)
    set(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/..")
    set(packager "${root}/tools/package_homebrew.py")
    set(MARIACHII_DISPLAY_VERSION "" CACHE STRING
        "Optional UI/overlay version override (e.g. Nightly-<build ID>; empty derives Alpha X.Y)")
    set(_override "${MARIACHII_DISPLAY_VERSION}")
    if(NOT _override AND DEFINED ENV{MARIACHII_DISPLAY_VERSION} AND NOT "$ENV{MARIACHII_DISPLAY_VERSION}" STREQUAL "")
        set(_override "$ENV{MARIACHII_DISPLAY_VERSION}")
    endif()
    # Reconfigure incremental builds on a version bump or added/edited notes.
    file(GLOB notes CONFIGURE_DEPENDS "${root}/docs/releases/*.md")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${root}/platform/ps5/sce_sys/param.json" "${packager}" ${notes})
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env "MARIACHII_DISPLAY_VERSION=${_override}"
                            python3 -B "${packager}" --display-version
                    OUTPUT_VARIABLE version OUTPUT_STRIP_TRAILING_WHITESPACE
                    COMMAND_ERROR_IS_FATAL ANY)

    foreach(_src
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/perf_overlay.cpp"
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/menu_view.cpp"
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/quick_view.cpp"
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/frontend.cpp"
        "${root}/src/main.cpp")
        if(EXISTS "${_src}")
            set_property(SOURCE "${_src}" APPEND PROPERTY
                         COMPILE_DEFINITIONS "MARIACHII_DISPLAY_VERSION=\"${version}\"")
        endif()
    endforeach()
endfunction()

mariachii_overlay_version()
