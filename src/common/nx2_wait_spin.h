// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdlib>

/// EDEN_NX2_BACK_SPIN_US, EDEN_NX2_RENDER_SPIN_US and EDEN_NX2_FRONT_SPIN_US: how much longer the
/// split GPU back, GPURender and the front (the GPU thread) watch for the next work before they
/// sleep in the OS. A sleep leaves the core to other programs, and the wake up costs both sides
/// time.
namespace Common::Nx2WaitSpin {

inline constexpr std::chrono::microseconds Max{20'000};
/// The calling thread's; 0: it sleeps after the short spin.
inline thread_local std::chrono::microseconds t_longer{};

/// The calling thread takes its time from the environment variable `name`.
inline std::chrono::microseconds Set(const char* name) {
    const char* const value = std::getenv(name);
    const long long wanted = value != nullptr ? std::strtoll(value, nullptr, 10) : 0;
    t_longer = std::chrono::microseconds{std::clamp<long long>(wanted, 0, Max.count())};
    return t_longer;
}

/// One wait, from the end of its short spin on.
class Longer {
public:
    /// Whether to look again rather than sleep.
    [[nodiscard]] bool Go() {
        if (t_longer.count() == 0) {
            return false;
        }
        const auto now = std::chrono::steady_clock::now();
        if (!started) {
            started = true;
            until = now + t_longer;
        }
        return now < until;
    }

private:
    std::chrono::steady_clock::time_point until{};
    bool started{};
};

} // namespace Common::Nx2WaitSpin
