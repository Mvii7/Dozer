// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>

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

} // namespace Vulkan::Nx2Reflex
