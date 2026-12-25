// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <string>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/nx2_switch.h"

/// EDEN_NX2_EARLY_FRAME_WAIT (off by default): a game that waits for the GPU to finish the frame
/// it presented last goes on at once. Its next present still waits for that frame
/// (WaitForFrame), so it gets no further ahead than that. Mario Kart World waits like this before
/// it finishes the next frame, and the GPU threads have nothing to do from then until it presents.
/// =1: waits for exactly the presented frame's fence. =2: also for earlier ones of its syncpoint.
namespace Service::Nx2EarlyFrameWait {

struct Fence {
    u32 id{~0U};
    u32 value{};
};

inline int Mode() {
    static const int mode = Common::Nx2SwitchMode("EDEN_NX2_EARLY_FRAME_WAIT", 0);
    return mode;
}

inline std::atomic<Fence> g_presented{}; ///< The last presented frame's fence
inline std::atomic<Fence> g_granted{};   ///< The last fence a wait went on for early

/// Waits for a fence not reached yet, by where it lies from the presented frame's.
struct Stats {
    std::atomic<u32> same{};
    std::atomic<u32> earlier{};
    std::atomic<u32> later{};
    std::atomic<u32> other{}; ///< Another syncpoint
    std::atomic<u32> granted{};
    std::atomic<u32> again{}; ///< The game asked for a granted fence again, and waited
};
inline Stats g_stats;

/// A new session or game: its syncpoints may start over.
inline void Reset() {
    g_presented = Fence{};
    g_granted = Fence{};
}

/// Whether the wait for `value`, not reached yet, may go on now.
inline bool Grant(u32 id, u32 value) {
    const Fence presented = g_presented.load();
    if (presented.id != id) {
        ++g_stats.other;
        return false;
    }
    const s32 distance = static_cast<s32>(value - presented.value);
    ++(distance == 0 ? g_stats.same : distance < 0 ? g_stats.earlier : g_stats.later);
    if (distance > 0 || Mode() == 0 || (Mode() == 1 && distance != 0)) {
        return false;
    }
    if (const Fence granted = g_granted.load();
        granted.id == id && static_cast<s32>(value - granted.value) <= 0) {
        ++g_stats.again;
        return false;
    }
    g_granted = Fence{id, value};
    ++g_stats.granted;
    return true;
}

/// The syncpoint's value as the game may see it: a granted fence counts as reached.
inline u32 Seen(u32 id, u32 value) {
    const Fence granted = g_granted.load();
    return granted.id == id && static_cast<s32>(granted.value - value) > 0 ? granted.value : value;
}

inline std::string TakeStats() {
    const auto take = [](std::atomic<u32>& count) { return count.exchange(0); };
    return fmt::format("{} for the presented frame, {} earlier, {} later, {} on other syncpoints; "
                       "{} went on early, {} asked again",
                       take(g_stats.same), take(g_stats.earlier), take(g_stats.later),
                       take(g_stats.other), take(g_stats.granted), take(g_stats.again));
}

} // namespace Service::Nx2EarlyFrameWait
