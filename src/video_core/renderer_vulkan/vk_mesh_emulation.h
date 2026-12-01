// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <vector>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

/// One storage buffer of a mesh-emulation draw (output, task payload, offsets, arguments, counter).
struct MeshEmulationBuffer {
    VkBuffer buffer{};
    VkDeviceSize offset{};
    VkDeviceSize size{};
};

/// Host side of a mesh program compiled as compute, for a device without VK_EXT_mesh_shader.
/// Built with the shaders (the vertex SPIR-V depends on the translation key's depth and point
/// size) and shared by every pipeline that reuses them.
struct MeshEmulationSetup {
    u32 output_binding{};
    u32 mesh_stage{}; ///< stage index of the mesh program in the graphics modules
    u32 block_words{};
    u32 max_primitives{};
    u32 primitive_vertices{};
    u32 payload_stride{};
    u32 payload_binding{~0U};
    u32 offsets_binding{~0U};
    u32 args_binding{~0U};
    u32 primitive_id_location{~0U};
    bool has_task{};
    std::vector<u32> vertex_spirv;
    std::vector<u32> distribution_spirv;

    [[nodiscard]] u32 VerticesPerGroup() const noexcept {
        return max_primitives * primitive_vertices;
    }

    [[nodiscard]] u64 BlockBytes() const noexcept {
        return static_cast<u64>(block_words) * sizeof(u32);
    }
};

} // namespace Vulkan
