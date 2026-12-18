// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>

#include "common/common_types.h"

namespace Vulkan {
class Device;
class MemoryAllocator;
} // namespace Vulkan

// EDEN_NX2_VERTEX_CHECK=<floor>: the vertex, tessellation evaluation and geometry shaders record
// the largest |position| component any vertex reaches past the floor (default 100000), and each
// program whose largest value grows (4x, or to NaN/Inf) is logged with its guest address, so a
// single exploding vertex is caught without a trace.
// EDEN_NX2_VERTEX_CHECK_PIXELS=1 also checks pixel shaders' colors. Off by default, so fewer
// programs are changed: NVIDIA's shader compiler (nvgpucomp64.dll) crashed in The Duskbloods with
// the checks on.
namespace Vulkan::Nx2VertexCheck {

bool Enabled();

bool ChecksPixels();

void Init(const Device& device, MemoryAllocator& allocator);

/// Device address of the program's record, 0 when it isn't checked.
u64 RecordAddress(u64 unique_hash, size_t program_index);

u32 FloorBits(size_t program_index);

/// Names the records of a pipeline's programs after the guest programs of its first draw (and
/// the native program keys of EDEN_NX2_SHADER_DUMP's file names).
void NoteDraw(const std::array<u64, 6>& unique_hashes, const std::array<u64, 6>& native_keys,
              u64 vs, u64 ps);

/// Reads the records and logs what grew; once per frame.
void Check();

} // namespace Vulkan::Nx2VertexCheck
