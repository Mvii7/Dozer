// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

// The vblank rate of a Switch 2 game's vi2 session (nx2_gsv.h): the vsync events and the 60 Hz
// pacing grid tick at it, so a game capped below 60 is told its real rate (a cutscene paced by
// vblanks stays with its audio). EDEN_NX2_VSYNC_HZ sets it; else the FPS Limit setting (NVIDIA
// Reflex on) when it is 20-60; else 60 Hz as before. src/tests/core/nx2_vblank_hz.cpp.
namespace Service::Nx2VblankHz {

/// The rate in Hz, 0 for 60: `env_hz` is EDEN_NX2_VSYNC_HZ (0: not set), `fps_limit` the FPS Limit
/// (0: none) when `limit_applies`.
constexpr u32 Rate(u32 env_hz, bool limit_applies, u32 fps_limit) {
    if (env_hz != 0) {
        return env_hz != 60 ? env_hz : 0;
    }
    if (limit_applies && fps_limit >= 20 && fps_limit <= 60) {
        return fps_limit != 60 ? fps_limit : 0;
    }
    return 0;
}

} // namespace Service::Nx2VblankHz
