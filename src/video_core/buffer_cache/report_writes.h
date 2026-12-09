// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon::ReportWrites {

/// Query reports written into guest memory by the query cache (a memcpy, from the fence thread):
/// the buffer cache takes them as engine writes at its next use, under its own lock, so a host
/// buffer holding the words uploads them again instead of keeping older ones.
struct State {
    std::mutex mutex;
    std::vector<std::pair<DAddr, u64>> ranges;
    std::atomic<bool> pending{};
};

inline State& Get() {
    static State state;
    return state;
}

/// EDEN_NX2_REPORT_WRITES=1: report writes reach the buffer cache (off by default: under test).
inline bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_REPORT_WRITES");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

inline void Note(DAddr addr, u64 size) {
    if (!Enabled()) {
        return;
    }
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    state.ranges.emplace_back(addr, size);
    state.pending.store(true, std::memory_order_release);
}

/// Runs `func(addr, size)` for each range noted since the last call.
template <typename Func>
void Take(Func&& func) {
    State& state = Get();
    if (!state.pending.load(std::memory_order_acquire)) {
        return;
    }
    std::vector<std::pair<DAddr, u64>> ranges;
    {
        std::scoped_lock lock{state.mutex};
        ranges.swap(state.ranges);
        state.pending.store(false, std::memory_order_relaxed);
    }
    for (const auto& [addr, size] : ranges) {
        func(addr, size);
    }
}

} // namespace VideoCommon::ReportWrites
