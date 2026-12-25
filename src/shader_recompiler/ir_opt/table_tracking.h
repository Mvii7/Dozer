// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/nx2_switch.h"

namespace Shader::Optimization {

/// EDEN_NX2_TABLE_TRACKING=1 (The Duskbloods network test, core/nx2_game_defaults.h): storage
/// buffers and texture handles are tracked as Lichii does, through two levels of tables, summed
/// pointers and handles read from memory. Other games keep the tracking they were tested with.
[[nodiscard]] inline bool TableTrackingEnabled() noexcept {
    static Common::Nx2Switch::Cache<bool> cache;
    return cache.Get([] {
        const char* const value = Common::Nx2Switch::GetEnv("EDEN_NX2_TABLE_TRACKING");
        return value != nullptr && value[0] == '1';
    });
}

} // namespace Shader::Optimization
