// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>

#include "common/common_types.h"
#include "common/nx2_switch.h"

/// Fixes that keep guest and GPU memory in step, one switch each (dist/nx2_switches.txt): on
/// unless it is 0, but for COMPUTE_ARGS, on only for the games that need it
/// (core/nx2_game_defaults.h).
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

/// A guest store that trapped tells the GPU again once its bytes landed only if a cache took guest
/// memory's bytes since it was told first (g_bytes_taken). Off by default.
[[nodiscard]] inline bool TellOnce() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_TELL_ONCE", false);
}

/// TellOnce: counts how often the caches took guest bytes to upload.
inline std::atomic<u64> g_bytes_taken{1};

/// Called under the cache's lock, before the bytes are read.
inline void NoteBytesTaken() noexcept {
    if (TellOnce()) {
        g_bytes_taken.fetch_add(1, std::memory_order_seq_cst);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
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

} // namespace Common::Nx2SyncFixes
