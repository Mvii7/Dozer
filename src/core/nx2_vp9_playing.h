// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <chrono>

#include "common/common_types.h"

namespace Core {

// Defined in core.cpp, declared in core.h.
extern std::atomic<s64> g_nx2_vp9_decode_ns;

/// True while nvdec decodes VP9 (a frame within the last 100 ms): a cutscene plays, which the FPS
/// Limit and its vblank rate leave alone so the video follows the audio clock.
inline bool Nx2Vp9Playing() {
    const s64 last = g_nx2_vp9_decode_ns.load(std::memory_order_relaxed);
    if (last == 0) {
        return false;
    }
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    return now - last < 100'000'000;
}

} // namespace Core
