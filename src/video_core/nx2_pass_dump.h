// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>

#include "common/common_types.h"
#include "video_core/surface.h"

namespace Tegra {
class MemoryManager;
}
namespace VideoCore {
class RasterizerInterface;
}

// EDEN_NX2_TRACE_DUMP=<directory> (debug aid): during the after-upscale trace, write what each
// pass drew or stored to a PNG in that directory and log its per-channel mean and maximum. A pass
// is a run of draws to the same targets, or one dispatch; its surfaces are read back when the
// next pass starts, so a later pass cannot have changed them. Creating a file named "now" there
// traces the next frame again.
namespace VideoCommon::Nx2PassDump {

struct Surface {
    GPUVAddr address;
    u32 width;
    u32 height;
    VideoCore::Surface::PixelFormat format;
    u32 block_height; ///< log2, in GOBs
    u32 block_depth;  ///< log2, in GOBs
    bool pitch_linear;
    u32 depth = 1; ///< Slices of a 3D image, written one under the other
};

bool Enabled();

/// A file named "now" in the directory asks for another trace: removes it and returns true
bool TakeTrigger();

/// Whether a surface is among those the current pass writes
bool Pending(GPUVAddr address);

/// Names the pass the next surfaces belong to
void SetLabel(std::string label);

/// Adds a surface the current pass writes
void Add(const Surface& surface);

/// Reads back and writes out the current pass's surfaces, and starts a new pass
void Flush(VideoCore::RasterizerInterface& rasterizer, Tegra::MemoryManager& memory);

} // namespace VideoCommon::Nx2PassDump
