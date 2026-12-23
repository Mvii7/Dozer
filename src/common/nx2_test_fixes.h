// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/nx2_switch.h"

/// Fixes for Yoshi and the Mysterious Book under test: off unless their switch is 1, one switch
/// each (dist/nx2_switches.txt).
namespace Common::Nx2TestFixes {

[[nodiscard]] inline bool IsOn(Nx2Switch::Cache<bool>& cache, const char* name) noexcept {
    return cache.Get([name] {
        const char* value = Nx2Switch::GetEnv(name);
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    });
}

/// A read of a page another core's read is still flushing flushes too, and the whole page is.
[[nodiscard]] inline bool TrapFlushWait() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_TRAP_FLUSH_WAIT");
}

/// Where a title's reads run behind the queued GPU work (GPU::OrderedReads), reads of cached pages
/// without a read trap do too: a write still queued has armed none yet.
[[nodiscard]] inline bool TrapOrdered() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_TRAP_ORDERED");
}

/// Single guest stores tell the GPU again once their bytes are in place.
[[nodiscard]] inline bool StoreAfter() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_STORE_AFTER");
}

/// Collected guest writes are applied when an acquire is met.
[[nodiscard]] inline bool AcquireWrites() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_ACQUIRE_WRITES");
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

/// Macro arguments wait for queued work that may still write them.
[[nodiscard]] inline bool ComputeArgs() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_COMPUTE_ARGS");
}

/// Fence-flagged query reports are written once the host GPU is done, also at Low accuracy.
[[nodiscard]] inline bool QueryFences() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_QUERY_FENCES");
}

} // namespace Common::Nx2TestFixes
