# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

# Archive::SchemaVersion() is computed structurally in state/archive.cpp from
# wire-format version constants and raw-serialized POD struct layouts so code
# changes that preserve the .sol wire format never invalidate save states.
set(state_sources
    "${CMAKE_CURRENT_LIST_DIR}/archive.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/audio_state.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/checkpoint.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/fs_state.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gpu_state.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/ipc_state.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/ram.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/process.cpp"
)
