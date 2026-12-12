// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>

namespace Common {

/// True while the Vulkan device has NVIDIA Reflex enabled (nx2_reflex.h), so the FPS Limit setting
/// is in force (nx2_vblank_hz.h).
inline std::atomic<bool> nx2_reflex_active{false};

} // namespace Common
