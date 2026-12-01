// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"

namespace Shader::Backend::SPIRV {

constexpr u32 NUM_TEXTURE_SCALING_WORDS = 4;
constexpr u32 NUM_IMAGE_SCALING_WORDS = 2;
constexpr u32 NUM_TEXTURE_AND_IMAGE_SCALING_WORDS =
    NUM_TEXTURE_SCALING_WORDS + NUM_IMAGE_SCALING_WORDS;

struct RescalingLayout {
    alignas(16) std::array<u32, NUM_TEXTURE_SCALING_WORDS> rescaling_textures;
    alignas(16) std::array<u32, NUM_IMAGE_SCALING_WORDS> rescaling_images;
    u32 down_factor;
};
struct RenderAreaLayout {
    std::array<f32, 4> render_area;
};
constexpr u32 RESCALING_LAYOUT_WORDS_OFFSET = offsetof(RescalingLayout, rescaling_textures);
constexpr u32 RESCALING_LAYOUT_DOWN_FACTOR_OFFSET = offsetof(RescalingLayout, down_factor);
constexpr u32 RENDERAREA_LAYOUT_OFFSET = offsetof(RenderAreaLayout, render_area);

[[nodiscard]] std::vector<u32> EmitSPIRV(const Profile& profile, const RuntimeInfo& runtime_info, IR::Program& program, Bindings& bindings);

/// A vertex the mesh emulation writes past the primitive count. The vertex shader moves it
/// outside the clip volume. Triangles get 0 0 0 instead, which is a degenerate triangle.
constexpr u32 MESH_EMULATION_UNUSED_VERTEX = ~0U;

/// Words one mesh workgroup writes: vertices, then one index per primitive corner, then the
/// per-primitive lines.
[[nodiscard]] inline u32 MeshEmulationBlockWords(const MeshInfo& mesh) {
    return mesh.max_vertices * static_cast<u32>(mesh.vertex_lines.size()) +
           mesh.max_primitives *
               (mesh.PrimitiveVertices() + static_cast<u32>(mesh.primitive_lines.size()));
}

/// Vertex shader that draws the emulation's output as a point, line or triangle list.
/// args_binding is ~0 when the mesh program has no task. primitive_id_location is the flat
/// generic that carries PrimitiveId (~0 drops it).
[[nodiscard]] std::vector<u32> EmitMeshEmulationVertex(const Profile& profile, const MeshInfo& mesh,
                                                       u32 binding, u32 args_binding,
                                                       bool convert_depth, float point_size = 1.0f,
                                                       u32 primitive_id_location = ~0U);

/// Push constants of the distribution pass between a task program and its mesh program.
struct MeshEmulationDistributionConstants {
    u32 tasks;
    u32 payload_words;
    u32 capacity_words;
    u32 block_words;
    u32 vertices_per_group;
    u32 max_groups;
};

/// Words of the distribution's argument buffer. vkCmdDispatchIndirect reads the first three.
/// vkCmdDrawIndirect reads four words at MESH_EMULATION_DRAW_ARGS_OFFSET.
constexpr u32 MESH_EMULATION_ARGS_REQUESTED = 3;
constexpr u32 MESH_EMULATION_DRAW_ARGS_OFFSET = 16;
constexpr u32 MESH_EMULATION_ARGS_BASE = 8;
constexpr u32 MESH_EMULATION_ARGS_TASKS = 9;
constexpr u32 MESH_EMULATION_ARGS_WORDS = 10;

/// One invocation. Bindings: payload 0, offsets 1, arguments 2, arena counter 3.
[[nodiscard]] std::vector<u32> EmitMeshEmulationDistribution(const Profile& profile);
[[nodiscard]] inline std::vector<u32> EmitSPIRV(const Profile& profile, IR::Program& program) {
    Bindings binding;
    return EmitSPIRV(profile, {}, program, binding);
}

} // namespace Shader::Backend::SPIRV
