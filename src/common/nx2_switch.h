// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cctype>
#include <cstdlib>
#include <string>

#include "common/common_types.h"
#include "common/logging.h"

namespace Common {

namespace Nx2Switch {

inline std::atomic<u32> g_generation{1};

[[nodiscard]] inline u32 Generation() noexcept {
    return g_generation.load(std::memory_order_acquire);
}

inline void BumpGeneration() noexcept {
    g_generation.fetch_add(1, std::memory_order_release);
}

} // namespace Nx2Switch

/// Reads an EDEN_NX2_* mode switch: 0/off/false/no, 1/on/true/yes, or 2. Unset gives
/// default_mode, and so does anything else, with a warning.
inline int Nx2SwitchMode(const char* name, int default_mode) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_mode;
    }
    std::string text{value};
    for (char& c : text) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (text == "0" || text == "off" || text == "false" || text == "no") {
        return 0;
    }
    if (text == "1" || text == "on" || text == "true" || text == "yes") {
        return 1;
    }
    if (text == "2") {
        return 2;
    }
    LOG_WARNING(Common, "{}={} is not 0, 1 or 2 (or off/on): using the default", name, value);
    return default_mode;
}

} // namespace Common
