# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
# Build the editable inputs directly. No object or profile in a sibling build
# directory is needed for the standalone source distribution.

# Keep assertions from exposing the build machine's account or project paths.
get_filename_component(source_parent "${CMAKE_SOURCE_DIR}" DIRECTORY)
set(path_maps "-ffile-prefix-map=${source_parent}=.")
target_compile_options(mariachii-ps5 PRIVATE ${path_maps})
add_compile_options(${path_maps})

# The source archive uses the CPM snapshot name instead of an Opus release tag.
set(OPUS_PACKAGE_VERSION "0.0.0-a3f0ec02b3")
add_subdirectory("${MARIACHII_OPUS_SRC}" external/opus EXCLUDE_FROM_ALL)
set(MARIACHII_OPUS_LIB opus)
set(ZSTD_BUILD_SHARED OFF CACHE BOOL "")
set(ZSTD_BUILD_PROGRAMS OFF CACHE BOOL "")
set(ZSTD_BUILD_TESTS OFF CACHE BOOL "")
add_subdirectory("${MARIACHII_ZSTD_SRC}/build/cmake" external/zstd EXCLUDE_FROM_ALL)
set(MARIACHII_ZSTD_LIB libzstd_static)

# Generate Mariachii's ZBIC-capable Zstandard copy from its original editable inputs.
# The general-purpose compression library above is a different revision.
set(zbic_tu "${CMAKE_SOURCE_DIR}/loader/zbic_decompress.cpp")
if(EXISTS "${CMAKE_SOURCE_DIR}/sources/hexkyz-zstd")
    set(zbic_src "${CMAKE_SOURCE_DIR}/sources/hexkyz-zstd")
    set(zbic_gen "${CMAKE_CURRENT_BINARY_DIR}/hexkyz-zstd")
    set(single "${zbic_src}/build/single_file_libs")
    file(GLOB_RECURSE zbic_files CONFIGURE_DEPENDS "${zbic_src}/lib/*.c" "${zbic_src}/lib/*.h")
    add_custom_command(OUTPUT "${zbic_gen}/zstd.c"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${zbic_gen}"
        COMMAND python3 -I -B combine.py -r ../../lib -x legacy/zstd_legacy.h -o "${zbic_gen}/zstd.c" zstd-in.c
        WORKING_DIRECTORY "${single}"
        DEPENDS "${single}/combine.py" "${single}/zstd-in.c" ${zbic_files}
        VERBATIM)
    set_source_files_properties("${zbic_tu}" PROPERTIES OBJECT_DEPENDS "${zbic_gen}/zstd.c"
        INCLUDE_DIRECTORIES "${zbic_src}/lib;${zbic_gen}")
else()
    # Local developer builds may still use the local dependency cache.
    set_source_files_properties("${zbic_tu}" PROPERTIES INCLUDE_DIRECTORIES
        "${_mariachii_dev_deps}/cpm/zbic/11b08f2712264bbed731545085cbd9702096ceb7/src")
endif()
