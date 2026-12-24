// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <span>

#include "common/common_types.h"

namespace VideoCommon::Nx2BackCpu {

/// EDEN_NX2_QUIET_CORE: which core a pinned GPU thread tries when other programs use its own. Loads
/// are the time others ran on a core's logical processors, 1.0: one of them all the time. Free of
/// Windows for the unit tests.
class QuietCorePicker {
public:
    static constexpr double Crowded = 0.25; ///< From this load on another core is tried
    static constexpr double Margin = 0.10;  ///< A core has to be this much quieter
    static constexpr u64 ForgetUs = 10'000'000;

    struct Candidate {
        u8 core;
        double idle; ///< Idle time of its logical processors, Dozer's threads included
    };

    /// Others were seen to use `load` of `core`.
    void Note(u8 core, double load, u64 now_us) {
        seen[core] = Seen{.load = load, .at_us = now_us};
    }

    /// The load last seen on `core`, fading to 0 (worth another look) over ForgetUs.
    [[nodiscard]] double Expected(u8 core, u64 now_us) const {
        const Seen& last = seen[core];
        const u64 age = now_us - last.at_us;
        return age >= ForgetUs
                   ? 0.0
                   : last.load * (1.0 - static_cast<double>(age) / static_cast<double>(ForgetUs));
    }

    /// The core to try for a thread whose own has `load`: the quietest one expected, of equal ones
    /// the most idle one. None when its own is quiet or no other is expected to be better.
    [[nodiscard]] std::optional<u8> Pick(double load, std::span<const Candidate> candidates,
                                         u64 now_us) const {
        std::optional<u8> best;
        double best_load{};
        double best_idle{};
        if (load < Crowded) {
            return best;
        }
        for (const Candidate& candidate : candidates) {
            const double expected = Expected(candidate.core, now_us);
            if (!Better(load, expected)) {
                continue;
            }
            if (!best || expected < best_load ||
                (expected == best_load && candidate.idle > best_idle)) {
                best = candidate.core;
                best_load = expected;
                best_idle = candidate.idle;
            }
        }
        return best;
    }

    [[nodiscard]] static bool Better(double own_load, double other_load) {
        return other_load + Margin <= own_load;
    }

private:
    struct Seen {
        double load;
        u64 at_us;
    };
    std::array<Seen, 256> seen{};
};

} // namespace VideoCommon::Nx2BackCpu
