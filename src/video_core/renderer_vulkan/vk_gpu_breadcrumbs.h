// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {
class MemoryAllocator;
}

// EDEN_NX2_GPU_BREADCRUMBS=1 (diagnostic): the GPU writes a number into host-visible memory
// before and after each render pass and after each compute dispatch, behind a barrier that
// waits for everything before it. A stalled tick then names the last one the GPU completed and
// the work recorded after it, which is what it is stuck on. Each marker costs a full barrier.
namespace Vulkan::Breadcrumbs {

bool Enabled();
void Init(MemoryAllocator& allocator);
/// Names the work a marker follows; returns its number (0 when off).
u32 Note(const char* what, u64 a, u64 b, u64 tick, u64 c = 0, u64 d = 0);
void Write(vk::CommandBuffer cmdbuf, u32 id);
/// Logs the last marker the GPU wrote and the ones recorded after it.
void Report();

} // namespace Vulkan::Breadcrumbs
