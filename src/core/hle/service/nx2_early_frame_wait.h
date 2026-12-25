// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/nx2_switch.h"

/// EDEN_NX2_EARLY_FRAME_WAIT (off by default): a game that waits for the GPU to finish the frame
/// it presented last goes on at once. Its next present still waits for that frame
/// (WaitForFrame), so it gets no further ahead than that. Mario Kart World waits like this before
/// it finishes the next frame, and the GPU threads have nothing to do from then until it presents.
/// =1: waits for exactly the presented frame's fence. =2: also for earlier ones of its syncpoint.
/// =test: 2 and 0 in turns of 120 frames, compared in the log, as laps differ more than settings.
namespace Service::Nx2EarlyFrameWait {

struct Fence {
    u32 id{~0U};
    u32 value{};
};

inline bool Testing() {
    static const bool testing = [] {
        const char* value = Common::Nx2Switch::GetEnv("EDEN_NX2_EARLY_FRAME_WAIT");
        return value != nullptr && std::string_view{value} == "test";
    }();
    return testing;
}

inline std::atomic<bool> g_test_on{};

inline int Mode() {
    if (Testing()) {
        return g_test_on ? 2 : 0;
    }
    static const int mode = Common::Nx2SwitchMode("EDEN_NX2_EARLY_FRAME_WAIT", 0);
    return mode;
}

/// =test: the frames since the start with the switch off and on.
struct TestFrames {
    u32 frames{};
    u64 us{};
    u32 over_18{};
    u32 over_20{};
};
inline std::array<TestFrames, 2> g_test_frames;

/// =test: counts a frame of `us` and takes turns. On the present's thread. The first frames of a
/// turn still show the last one, and loads are left out.
inline void NoteFrame(s64 us) {
    static constexpr u32 TurnFrames = 120;
    static constexpr u32 Settling = 4;
    static u32 frame{};
    if (!Testing()) {
        return;
    }
    if (frame % TurnFrames >= Settling && us < 60'000) {
        TestFrames& test = g_test_frames[g_test_on ? 1 : 0];
        ++test.frames;
        test.us += static_cast<u64>(us);
        test.over_18 += us >= 18'000 ? 1 : 0;
        test.over_20 += us >= 20'000 ? 1 : 0;
    }
    if (++frame % TurnFrames == 0) {
        g_test_on = !g_test_on;
    }
}

inline std::string TestResult() {
    const auto line = [](const TestFrames& test) {
        return fmt::format("{} frames of {} us, {} of 18 ms or more, {} of 20", test.frames,
                           test.us / (test.frames != 0 ? test.frames : 1), test.over_18,
                           test.over_20);
    };
    return fmt::format("off: {}; on: {}", line(g_test_frames[0]), line(g_test_frames[1]));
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
