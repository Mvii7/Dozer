// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>

#include "common/common_types.h"

namespace Common {

constexpr std::chrono::nanoseconds EventWaitDeadline(std::chrono::nanoseconds now,
                                                     std::chrono::nanoseconds timeout) {
    if (timeout <= std::chrono::nanoseconds::zero()) {
        return now;
    }
    return now > std::chrono::nanoseconds::max() - timeout
               ? std::chrono::nanoseconds::max()
               : now + timeout;
}

} // namespace Common
