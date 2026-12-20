// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <vector>

#include "common/common_types.h"

namespace Vulkan {

// A successful descriptor reservation may have switched command buffers.
inline bool PrepareLightDescriptors(auto& scheduler, auto&& prepare) {
    const u64 before = scheduler.StateInvalidations();
    return prepare() && scheduler.IsRenderPassActive() && scheduler.StateInvalidations() == before;
}

struct StageImageLayout {
    u32 buffers{};
    u32 textures{};
    u32 views{}; // Sampled textures followed by storage images, excluding texel buffers.
    std::vector<u32> written_views;

    StageImageLayout() = default;

    StageImageLayout(u32 buffer_count, u32 texture_count, const auto& images)
        : buffers{buffer_count}, textures{texture_count}, views{texture_count} {
        for (const auto& desc : images) {
            if (desc.is_written) {
                for (u32 index = 0; index < desc.count; ++index) {
                    written_views.push_back(views + index);
                }
            }
            views += desc.count;
        }
    }
};

} // namespace Vulkan
