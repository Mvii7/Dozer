// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/nx2_switch.h"

/// Fixes that keep guest and GPU memory in step, one switch each (dist/nx2_switches.txt): on
/// unless it is 0, but for COMPUTE_ARGS, RECORD_ORDER, REPORT_WAIT, COUNTER_CARRY and COUNTER_READS,
/// on only for the games that need them (core/nx2_game_defaults.h).
namespace Common::Nx2SyncFixes {

[[nodiscard]] inline bool IsOn(Nx2Switch::Cache<bool>& cache, const char* name,
                               bool by_default = true) noexcept {
    return cache.Get([name, by_default] {
        const char* value = Nx2Switch::GetEnv(name);
        return value == nullptr || value[0] == '\0' ? by_default : value[0] != '0';
    });
}

/// Single guest stores to a page the GPU did not cache look at it again once their bytes landed.
[[nodiscard]] inline bool StoreAfter() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_STORE_AFTER");
}

/// Copies back keep pending guest writes and what the GPU wrote again since.
[[nodiscard]] inline bool CopybackGuard() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_COPYBACK_GUARD");
}

/// Pages with GPU-written bytes beside a guest write stay tracked.
[[nodiscard]] inline bool SharedPageTrack() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_SHARED_PAGE_TRACK");
}

/// A guest page several device pages map stays watched while a cache watches one of them.
[[nodiscard]] inline bool MultiWatch() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_MULTI_WATCH");
}

/// Macro arguments wait for queued work that may still write them.
[[nodiscard]] inline bool ComputeArgs() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_COMPUTE_ARGS", false);
}

/// Indirect draw records are read in order, not as submitted, on any page.
[[nodiscard]] inline bool RecordOrder() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_RECORD_ORDER", false);
}

/// Fence-flagged query reports are written in fence order, after the downloads before them, and a
/// CPU read of a counter still pending waits for it.
[[nodiscard]] inline bool ReportWait() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_REPORT_WAIT", false);
}

/// The occlusion counter keeps its count across host submissions: one may fall between the guest's
/// reset and its report.
[[nodiscard]] inline bool CounterCarry() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_COUNTER_CARRY", false);
}

/// Reads of a counter report still pending (macros, conditional rendering, the guest CPU) wait
/// until it is in guest memory, at any GPU accuracy.
[[nodiscard]] inline bool CounterReads() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_COUNTER_READS", false);
}

/// EDEN_NX2_REPORT_WAIT=2 or 3: the same, but a payload release's fence is made by the recording thread
/// in its place in the stream instead of in a join.
[[nodiscard]] inline bool ReportWaitSplit() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return cache.Get([] {
        const char* value = Nx2Switch::GetEnv("EDEN_NX2_REPORT_WAIT");
        return value != nullptr && (value[0] == '2' || value[0] == '3');
    });
}

/// EDEN_NX2_REPORT_WAIT=3: as 2, but a release with nothing ahead of it is written at once, and one
/// that landed is forgotten without a join.
[[nodiscard]] inline bool ReportWaitLight() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return cache.Get([] {
        const char* value = Nx2Switch::GetEnv("EDEN_NX2_REPORT_WAIT");
        return value != nullptr && value[0] == '3';
    });
}

} // namespace Common::Nx2SyncFixes
