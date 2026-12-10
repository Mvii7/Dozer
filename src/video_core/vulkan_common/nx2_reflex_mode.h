// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>

#include <vulkan/vulkan_core.h>

#include "common/common_types.h"
#include "common/settings.h"

namespace Vulkan::Nx2Reflex {

constexpr const char* Switch = "EDEN_NX2_REFLEX";

/// The NVIDIA Reflex setting (Graphics, Advanced). EDEN_NX2_REFLEX overrides it: 0 off, 1 On,
/// 2 On + Boost.
inline Settings::NvidiaReflex Mode() {
    if (const char* value = std::getenv(Switch); value != nullptr) {
        switch (value[0]) {
        case '0':
            return Settings::NvidiaReflex::Off;
        case '1':
            return Settings::NvidiaReflex::On;
        case '2':
            return Settings::NvidiaReflex::OnBoost;
        default:
            break;
        }
    }
    return Settings::values.nvidia_reflex.GetValue();
}

/// The frame cap of the Reflex sleep, in frames per second (0: none).
inline u32 FpsLimit() {
    return Settings::values.nvidia_reflex_fps_limit.GetValue();
}

/// Ties a queue submission to a frame's present id (chain it to the submit info's pNext when the
/// id is not 0).
inline VkLatencySubmissionPresentIdNV SubmissionPresentId(u64 id) {
    return {
        .sType = VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV,
        .pNext = nullptr,
        .presentID = id,
    };
}

} // namespace Vulkan::Nx2Reflex
