// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>

#include "common/common_types.h"

/// EDEN_NX2_EVEN_PRESENT=<ms> (0, at most 12): a Switch 2 game's image that comes early after a late
/// one is held up to that long, so the images reach the screen evenly. vi2 paces the game's calls,
/// but the image itself is shown as soon as it is there: 4 ms late, then 4 ms too soon.
namespace VideoCommon::Nx2EvenPresent {

using Clock = std::chrono::steady_clock;

[[nodiscard]] inline std::chrono::nanoseconds MaxHold() {
    static const std::chrono::nanoseconds hold = [] {
        const char* const value = std::getenv("EDEN_NX2_EVEN_PRESENT");
        const double ms = value != nullptr ? std::strtod(value, nullptr) : 0.0;
        return std::chrono::nanoseconds{
            ms > 0.0 ? static_cast<s64>((std::min)(ms, 12.0) * 1e6) : s64{0}};
    }();
    return hold;
}

/// The time between two of the game's presents that vi2 paces them to; 0: not paced.
inline std::atomic<s64> g_period_ns{};

/// When the images are shown.
class Schedule {
public:
    /// When to show an image that is ready at `ready`: `period` after the last one, at most
    /// `max_hold` from now.
    [[nodiscard]] Clock::time_point Next(Clock::time_point ready, std::chrono::nanoseconds period,
                                         std::chrono::nanoseconds max_hold) const {
        if (last == Clock::time_point{} || period.count() <= 0) {
            return ready;
        }
        // A little under the game's period: the delay a late image leaves goes away again.
        const auto even = last + period - period / 128;
        return (std::max)(ready, (std::min)(even, ready + max_hold));
    }

    void Shown(Clock::time_point when) {
        last = when;
    }

private:
    Clock::time_point last{};
};

/// The time between images, for the log.
struct Intervals {
    static constexpr std::array<std::chrono::milliseconds, 3> limits{
        std::chrono::milliseconds{18}, std::chrono::milliseconds{20}, std::chrono::milliseconds{25}};

    void Add(Clock::time_point when) {
        if (last != Clock::time_point{}) {
            for (size_t i = 0; i < limits.size(); ++i) {
                over[i] += when - last >= limits[i] ? 1 : 0;
            }
        }
        last = when;
    }

    std::array<u32, limits.size()> over{};
    Clock::time_point last{};
};

} // namespace VideoCommon::Nx2EvenPresent
