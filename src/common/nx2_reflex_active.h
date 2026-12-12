// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>

#include "common/common_types.h"

namespace Common {

/// True while the Vulkan device has NVIDIA Reflex enabled (nx2_reflex.h), so the FPS Limit setting
/// is in force (nx2_vblank_hz.h).
inline std::atomic<bool> nx2_reflex_active{false};

/// The FPS cap the Reflex frame limiter is applying now, 0 for none (set on every guest frame).
/// The vblank rate follows it (nx2_vblank_hz.h) because it is what really holds the frames.
inline std::atomic<u32> nx2_fps_cap{0};

} // namespace Common
