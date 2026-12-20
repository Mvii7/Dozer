// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>

namespace VideoCommon::AbExperiments {

enum Group { Bindings = 1, Frame = 2 };

constexpr bool Select(Group group, const char* individual, const char* preset) {
    if (individual) {
        return *individual == '1';
    }
    return preset && *preset >= '1' && *preset <= '3' && !preset[1] &&
           ((*preset - '0') & group) != 0;
}

inline bool Enabled(Group group, const char* name) {
    return Select(group, std::getenv(name), std::getenv("EDEN_NX2_AB_EXPERIMENTS"));
}

} // namespace VideoCommon::AbExperiments
