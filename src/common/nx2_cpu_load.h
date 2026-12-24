// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>

#include "common/common_types.h"

/// For EDEN_NX2_SLOW_FRAME_MS: whether a slow frame's threads were short of CPU. The CPU time of
/// this process and of everything else, the time the split's threads were on a core, and two
/// fixed pieces of work timed on the back once a frame.
namespace Common::Nx2CpuLoad {

enum class Thread : u8 { Front, Back, Count };

/// The calling thread is `thread` from now on.
void Register(Thread thread);

/// The logical processors (group 0, one bit each) of the core `thread` (Front or Back) runs on.
void SetCore(Thread thread, u64 logicals);

struct Frame {
    double wall_ms;
    double process_ms; ///< CPU time of this process, all threads
    double other_ms;   ///< CPU time of everything else
    double capacity_ms; ///< wall_ms on every logical processor
    double front_ms;   ///< Front on a core
    double back_ms;    ///< Back on a core
    double front_core_other_ms; ///< What else ran on the front's core, both logical processors
    double back_core_other_ms;
    double clock_us;   ///< A fixed chain of multiplications: longer at a lower clock
    double cache_us;   ///< 512 cache lines read once a frame: longer when they left the caches
};

/// The time since the last call. All zero on hosts that cannot tell.
[[nodiscard]] Frame Take();

/// Running totals, in time stamp counter cycles.
struct CoreTimes {
    std::array<u64, 64> idle; ///< By logical processor of the caller's group
    u64 thread;               ///< The calling thread on a core
    u64 stamp;
};

/// False on hosts that cannot tell.
[[nodiscard]] bool ReadCoreTimes(CoreTimes& times);

inline std::atomic<bool> g_probe_due{};
void Probe();

/// Back, outside any entry: runs the fixed work once a frame.
inline void ProbeIfDue() {
    if (g_probe_due.load(std::memory_order_relaxed)) {
        Probe();
    }
}

} // namespace Common::Nx2CpuLoad
