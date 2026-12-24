// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>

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

/// Block writes to pages the GPU has written are told to the GPU also while it does not watch them.
[[nodiscard]] inline bool BlockWriteAll() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_BLOCK_WRITE_ALL");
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

/// Fence-flagged query reports are written once the host GPU is done, also at Low accuracy.
[[nodiscard]] inline bool QueryFences() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_QUERY_FENCES");
}

/// Reads run behind the queued GPU work (GPU::OrderedReads) also when a copy back is on its way or
/// the page holds images, and a resumed channel's commands count as queued work.
[[nodiscard]] inline bool ReadOrderFull() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_READ_ORDER_FULL");
}

/// Software read traps stay on pages a guest write uncaches, and are set again where a buffer or
/// image still holds GPU data after an upload or a copy.
[[nodiscard]] inline bool TrapRearmFull() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_TRAP_REARM_FULL");
}

/// Image copies back do not land over newer guest data.
[[nodiscard]] inline bool ImageGuard() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_IMAGE_GUARD");
}

/// Buffer copies and clears over separately mapped memory are split.
[[nodiscard]] inline bool SplitCopies() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_SPLIT_COPIES");
}

/// Buffers and textures on the GPU that no longer match guest memory are logged and uploaded again
/// (BufferCache::RepairPage, RecordGpuPageCheck, TextureCache::CheckGuestImages).
[[nodiscard]] inline bool BufferRepair() noexcept {
    static Nx2Switch::Cache<bool> cache;
    return IsOn(cache, "EDEN_NX2_BUFFER_REPAIR");
}

/// The switches that are on, for the log.
[[nodiscard]] inline std::string Enabled() {
    std::string names;
    const auto add = [&names](bool on, const char* name) {
        if (on) {
            names += names.empty() ? "" : " ";
            names += name;
        }
    };
    add(TrapFlushWait(), "TRAP_FLUSH_WAIT");
    add(TrapOrdered(), "TRAP_ORDERED");
    add(TrapRearmFull(), "TRAP_REARM_FULL");
    add(ReadOrderFull(), "READ_ORDER_FULL");
    add(StoreAfter(), "STORE_AFTER");
    add(BlockWriteAll(), "BLOCK_WRITE_ALL");
    add(AcquireWrites(), "ACQUIRE_WRITES");
    add(CopybackGuard(), "COPYBACK_GUARD");
    add(ImageGuard(), "IMAGE_GUARD");
    add(SharedPageTrack(), "SHARED_PAGE_TRACK");
    add(MultiWatch(), "MULTI_WATCH");
    add(SplitCopies(), "SPLIT_COPIES");
    add(ComputeArgs(), "COMPUTE_ARGS");
    add(QueryFences(), "QUERY_FENCES");
    add(BufferRepair(), "BUFFER_REPAIR");
    return names.empty() ? "none" : names;
}

} // namespace Common::Nx2TestFixes
