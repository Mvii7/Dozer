// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/nx2_switch.h"

/// Fixes that keep guest and GPU memory in step, one switch each (dist/nx2_switches.txt): off
/// unless it is 1 or the game's (core/nx2_game_defaults.h).
namespace Common::Nx2SyncFixes {

[[nodiscard]] inline bool IsOn(Nx2Switch::Cache<bool>& cache, const char* name) noexcept {
    return cache.Get([name] {
        const char* value = Nx2Switch::GetEnv(name);
        return value != nullptr && value[0] != '\0' && value[0] != '0';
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
    return IsOn(cache, "EDEN_NX2_COMPUTE_ARGS");
}

} // namespace Common::Nx2SyncFixes
