// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <span>

#include "common/common_types.h"

namespace Tegra {
class MemoryManager;
}
namespace Tegra::Engines {
class Maxwell3D;
}

// EDEN_NX2_BUG_PROBE=<directory> (or =1: log only): finds two faults of The Duskbloods network test
// while the game runs, without stalling it (a stall hides the first).
//
// Fog: its volume passes' constants (constant buffers, the storage buffer behind c0[0x70], texture
// headers) are kept for the last frames with each frame's brightness. Once every few frames flash,
// the log lists the words that differ on those frames ("Fog probe: ..."), and the frames are
// written to <directory>/fog_<n>.bin.
//
// Meshes: a skinned draw's vertices must have bone weights that sum to ~1 and finite positions.
// The first bad vertices of a mesh are logged with their addresses ("Mesh probe: ...").
namespace VideoCommon::Nx2BugProbe {

[[nodiscard]] bool Enabled();

/// A constant buffer a dispatch binds
struct Constants {
    u32 slot;
    GPUVAddr address;
    u32 size;
};

/// A compute dispatch about to run, before anything is bound. `headers`: the texture header pool.
void NoteDispatch(u64 native_key, std::span<const Constants> constants, GPUVAddr headers,
                  u32 header_limit, Tegra::MemoryManager& memory);

/// The end of a frame's scene: returns the frame's number, for NoteBrightness
u64 EndFrame();

/// A frame's mean brightness, once its samples are back from the GPU (in order of the frames)
void NoteBrightness(u64 frame, float brightness);

/// Mean brightness of B10G11R11 texels
[[nodiscard]] float MeanBrightness(std::span<const u32> texels);

/// An indexed draw about to be set up
void NoteDraw(const Tegra::Engines::Maxwell3D& maxwell3d, Tegra::MemoryManager& memory);

} // namespace VideoCommon::Nx2BugProbe
