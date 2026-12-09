// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"

// EDEN_NX2_SYNC_AUDIT=1 (diagnostic): finds CPU writes the buffer cache missed. A page a buffer
// sync reads is hashed at its first sync of each frame; when its bytes changed since the last
// hash while no sync in between saw its CPU-modified bit, the host buffer kept older data there.
// Pages the emulator writes (engine writes, downloads, write-backs) or the GPU wrote are left out.
namespace Common::Nx2SyncAudit {

inline constexpr u64 PageBits = 12;

[[nodiscard]] inline bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_SYNC_AUDIT");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

struct Page {
    u64 hash{};
    u64 frame{};
    bool dirty_seen{};
};

struct State {
    std::mutex mutex;
    std::unordered_map<u64, Page> pages;
    std::unordered_set<u64> tainted;
    std::unordered_set<u64> reports;
    std::unordered_map<u64, std::vector<u8>> copies;
    std::unordered_map<u64, u32> logs;
    u32 logged{};
    u64 frame{1};
    u64 audits{};
    u64 misses{};
    u64 changed{};
};

[[nodiscard]] inline State& Get() {
    static State state;
    return state;
}

/// Guest memory written by the emulator, not the guest CPU: never audited again.
inline void Taint(u64 address, u64 size) {
    if (!Enabled() || size == 0) {
        return;
    }
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    for (u64 page = address >> PageBits; page <= (address + size - 1) >> PageBits; ++page) {
        state.tainted.insert(page);
        state.pages.erase(page);
    }
}

/// Query and semaphore results written straight into guest memory: still audited, but named.
inline void NoteReport(u64 address, u64 size) {
    if (!Enabled() || size == 0) {
        return;
    }
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    for (u64 page = address >> PageBits; page <= (address + size - 1) >> PageBits; ++page) {
        state.reports.insert(page);
    }
}

inline void NextFrame() {
    if (!Enabled()) {
        return;
    }
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    if (++state.frame % 600 == 0) {
        LOG_INFO(HW_GPU,
                 "Sync audit, last 600 frames: {} page audits, {} changed with their CPU bit seen, "
                 "{} missed CPU writes; {} pages tracked, {} left out as emulator or GPU written",
                 state.audits, state.changed, state.misses, state.pages.size(),
                 state.tainted.size());
        state.audits = state.changed = state.misses = 0;
    }
}

} // namespace Common::Nx2SyncAudit
