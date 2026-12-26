// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <vector>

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
//
// Bones: for some skinned draws, what the GPU's buffers held for them (indices, vertices, bone
// matrices) is read back later and skinned again here. A vertex far from the rest of its mesh is
// logged with its bones, as the GPU had them and as game memory had them before the draw and at the
// check ("Bone probe: ..."), and written to <directory>/bones_<n>.bin.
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

/// A frame's brightness, once its samples are back from the GPU (in order of the frames)
using Tiles = std::array<float, 64>;
void NoteBrightness(u64 frame, const Tiles& tiles);

/// Mean brightness of an 8x8 grid from eight rows of B10G11R11 texels
[[nodiscard]] Tiles TileBrightness(std::span<const u32> texels);

/// Whether a vertex program skins as The Duskbloods' do: matrices behind c4[8] (and c4[0x40]),
/// records behind c4[0], instances through the table behind c5[0]
void NoteVertexProgram(GPUVAddr program, bool skins, bool two_poses);

/// Memory a skinned draw reads
struct BoneRange {
    const char* name;
    GPUVAddr address;
    size_t size;
    std::vector<u8> before; ///< Game memory when the draw came
    std::string state;      ///< The buffer cache's view of it after the draw
};

struct BoneCheck {
    u64 frame;
    GPUVAddr program;
    u32 index_count;
    s32 base_vertex;
    u32 first_vertex; ///< Of the vertex ranges
    u32 first_bone;
    /// Indices, positions, bone indices, weights, then one or two sets of matrices
    std::vector<BoneRange> ranges;
};

/// What to read back for a direct indexed draw about to be made; none for most draws
[[nodiscard]] std::optional<BoneCheck> PlanBones(const Tegra::Engines::Maxwell3D& maxwell3d,
                                                 Tegra::MemoryManager& memory);

/// The ranges as the GPU had them, one after another
void CheckBones(const BoneCheck& check, std::span<const u8> gpu, Tegra::MemoryManager& memory);

/// An indexed draw about to be set up
void NoteDraw(const Tegra::Engines::Maxwell3D& maxwell3d, Tegra::MemoryManager& memory);

} // namespace VideoCommon::Nx2BugProbe
