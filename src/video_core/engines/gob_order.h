// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <string_view>

#include "common/logging.h"
#include "core/nx2_vp9_playing.h"
#include "video_core/engines/gob_writes.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/rasterizer_interface.h"

namespace Tegra::Engines {

/// Whether a copy (named `copy` in the log) takes the block-linear surface at `address` in the
/// Switch 2 GOB order. A surface the texture cache reads in the Switch 1 order, as its header asks
/// (ImageInfo::maxwell_gobs), is copied in that order too. Ask before reading the surface: the read
/// may flush it, which changes what the texture cache knows.
inline bool UsesNativeGobsAt(MemoryManager& memory_manager,
                             VideoCore::RasterizerInterface& rasterizer, GPUVAddr address,
                             size_t size, bool is_write, std::string_view copy) {
    if (!memory_manager.UsesNativeTiling()) {
        return false;
    }
    if (!Nx2HonorsGobHint()) {
        return true;
    }
    if (is_write) {
        Nx2GobWrites::Forget(address, size);
    }
    const bool native = !rasterizer.AccessAccelerateDMA().UsesMaxwellGobs(address, size, is_write);
    // The first Switch 1 order copies, and the first large copies of a movie in either order.
    static std::atomic<u32> logged_maxwell{};
    static std::atomic<u32> logged_movie{};
    const bool movie = size >= 0x80000 && Core::Nx2Vp9Playing();
    if ((!native && logged_maxwell.fetch_add(1, std::memory_order_relaxed) < 8) ||
        (movie && logged_movie.fetch_add(1, std::memory_order_relaxed) < 16)) {
        LOG_INFO(HW_GPU, "nx2 {} at {:#x} ({:#x} bytes) in the Switch {} block order", copy, address,
                 size, native ? 2 : 1);
    }
    return native;
}

/// UsesNativeGobsAt for a write of linear data, remembered when it takes the Switch 2 order.
inline bool UsesNativeGobsForUpload(MemoryManager& memory_manager,
                                    VideoCore::RasterizerInterface& rasterizer, GPUVAddr address,
                                    size_t size, std::string_view copy) {
    const bool native = UsesNativeGobsAt(memory_manager, rasterizer, address, size, true, copy);
    if (native && Nx2HonorsGobHint()) {
        Nx2GobWrites::Note(address, size);
    }
    return native;
}

} // namespace Tegra::Engines
