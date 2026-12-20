// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Switch 2 task and mesh programs. They talk to the hardware through the stage buffer (ISBE):
// a task program writes the number of mesh workgroups at byte 4 of its output region and its
// payload after it; each mesh workgroup reads that region (its own index at byte 0) and writes
// its vertices and primitives to an attribute region in groups of 32, one 32-word line per
// attribute, plus the primitive count and 8-bit vertex indices to a map region. The task's
// output region is the task payload, the mesh output regions live in workgroup memory, and the
// epilogue hands them to Vulkan.

#include <algorithm>
#include <span>

#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {
namespace {
void Barrier(EmitContext& ctx) {
    ctx.OpControlBarrier(ctx.Const(static_cast<u32>(spv::Scope::Workgroup)),
                         ctx.Const(static_cast<u32>(spv::Scope::Workgroup)),
                         ctx.Const(static_cast<u32>(spv::MemorySemanticsMask::AcquireRelease |
                                                    spv::MemorySemanticsMask::WorkgroupMemory)));
}

Id LocalInvocation(EmitContext& ctx) {
    return ctx.OpCompositeExtract(ctx.U32[1], ctx.OpLoad(ctx.U32[3], ctx.local_invocation_id), 0U);
}

Id Clamped(EmitContext& ctx, Id index, u32 count) {
    return ctx.OpUMin(ctx.U32[1], index, ctx.Const(count - 1));
}

Id PayloadWord(EmitContext& ctx, Id index) {
    return ctx.OpAccessChain(ctx.mesh_payload_u32, ctx.mesh_payload,
                             Clamped(ctx, index, ctx.mesh_info.payload_words));
}

Id SharedWord(EmitContext& ctx, Id array, Id index) {
    return ctx.OpAccessChain(ctx.mesh_shared_u32, array, index);
}

Id BufferWord(EmitContext& ctx, Id buffer, Id index) {
    return ctx.OpAccessChain(ctx.mesh_output_u32, buffer, ctx.u32_zero_value, index);
}

Id OutputWord(EmitContext& ctx, Id index) {
    return ctx.OpAccessChain(ctx.mesh_output_u32, ctx.mesh_output_buffer, ctx.u32_zero_value, index);
}

Id WorkgroupX(EmitContext& ctx) {
    return ctx.OpCompositeExtract(ctx.U32[1], ctx.OpLoad(ctx.U32[3], ctx.workgroup_id), 0U);
}

template <typename Func>
void If(EmitContext& ctx, Id condition, Func&& body) {
    const Id then_label{ctx.OpLabel()};
    const Id merge_label{ctx.OpLabel()};
    ctx.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(condition, then_label, merge_label);
    ctx.AddLabel(then_label);
    body();
    ctx.OpBranch(merge_label);
    ctx.AddLabel(merge_label);
}

void CopyLines(EmitContext& ctx, Id index, u32 base, u32 num_lines,
               const std::vector<EmitContext::MeshLineTarget>& targets) {
    const Id group{ctx.OpShiftRightLogical(ctx.U32[1], index, ctx.Const(5U))};
    const Id slot{ctx.OpBitwiseAnd(ctx.U32[1], index, ctx.Const(31U))};
    const Id first{ctx.OpIAdd(ctx.U32[1],
                              ctx.OpIMul(ctx.U32[1], group, ctx.Const(num_lines * 32)),
                              ctx.OpIAdd(ctx.U32[1], slot, ctx.Const(base)))};
    for (u32 line = 0; line < num_lines; ++line) {
        const EmitContext::MeshLineTarget& target{targets[line]};
        if (!Sirit::ValidId(target.variable)) {
            continue;
        }
        const Id word{ctx.OpLoad(
            ctx.U32[1],
            SharedWord(ctx, ctx.mesh_attributes, ctx.OpIAdd(ctx.U32[1], first, ctx.Const(line * 32))))};
        const Id value{target.is_float ? ctx.OpBitcast(ctx.F32[1], word) : word};
        const Id pointer_type{target.is_float ? ctx.output_f32 : ctx.output_u32};
        const Id pointer{target.element == ~0U
                             ? ctx.OpAccessChain(pointer_type, target.variable, index)
                             : ctx.OpAccessChain(pointer_type, target.variable, index,
                                                 ctx.Const(target.element))};
        ctx.OpStore(pointer, value);
    }
}

void ConvertDepth(EmitContext& ctx, Id vertex) {
    const auto& lines{ctx.mesh_info.vertex_lines};
    const auto z_line{std::ranges::find(lines, static_cast<u32>(IR::Attribute::PositionZ))};
    const auto w_line{std::ranges::find(lines, static_cast<u32>(IR::Attribute::PositionW))};
    if (z_line == lines.end() || w_line == lines.end()) {
        return;
    }
    const u32 num_lines{static_cast<u32>(lines.size())};
    const Id group{ctx.OpShiftRightLogical(ctx.U32[1], vertex, ctx.Const(5U))};
    const Id slot{ctx.OpBitwiseAnd(ctx.U32[1], vertex, ctx.Const(31U))};
    const Id first{ctx.OpIAdd(ctx.U32[1], ctx.OpIMul(ctx.U32[1], group, ctx.Const(num_lines * 32)),
                              slot)};
    const auto read = [&](auto line) {
        const u32 offset{static_cast<u32>(line - lines.begin()) * 32};
        return ctx.OpBitcast(ctx.F32[1],
                             ctx.OpLoad(ctx.U32[1], SharedWord(ctx, ctx.mesh_attributes,
                                                               ctx.OpIAdd(ctx.U32[1], first,
                                                                          ctx.Const(offset)))));
    };
    const Id z{ctx.OpFMul(ctx.F32[1], ctx.OpFAdd(ctx.F32[1], read(z_line), read(w_line)),
                          ctx.Const(0.5f))};
    ctx.OpStore(ctx.OpAccessChain(ctx.output_f32, ctx.output_position, vertex, ctx.Const(2U)), z);
}

void ComputeTaskEpilogue(EmitContext& ctx) {
    Barrier(ctx);
    const u32 stride{ctx.runtime_info.mesh_task_payload_stride};
    const u32 payload_words{ctx.mesh_info.payload_words};
    const Id block{ctx.OpIMul(ctx.U32[1], WorkgroupX(ctx), ctx.Const(stride))};
    const Id invocation{LocalInvocation(ctx)};
    const u32 threads{(std::max)(ctx.mesh_threads, 1U)};
    for (u32 first = 0; first < stride; first += threads) {
        const Id word{ctx.OpIAdd(ctx.U32[1], invocation, ctx.Const(first))};
        const auto copy = [&] {
            Id value{ctx.u32_zero_value};
            if (payload_words != 0) {
                const Id loaded{ctx.OpLoad(ctx.U32[1], PayloadWord(ctx, word))};
                value = payload_words < stride
                            ? ctx.OpSelect(ctx.U32[1],
                                           ctx.OpULessThan(ctx.U1, word, ctx.Const(payload_words)),
                                           loaded, ctx.u32_zero_value)
                            : loaded;
            }
            ctx.OpStore(BufferWord(ctx, ctx.mesh_task_payload_buffer,
                                   ctx.OpIAdd(ctx.U32[1], block, word)),
                        value);
        };
        if (first + threads > stride) {
            If(ctx, ctx.OpULessThan(ctx.U1, word, ctx.Const(stride)), copy);
        } else {
            copy();
        }
    }
}

void TaskEpilogue(EmitContext& ctx) {
    if (ctx.runtime_info.mesh_as_compute) {
        ComputeTaskEpilogue(ctx);
        return;
    }
    Barrier(ctx);
    // A count past the device's limit is undefined behaviour in Vulkan (and can lose the device).
    const Id count{ctx.OpUMin(ctx.U32[1], ctx.OpLoad(ctx.U32[1], PayloadWord(ctx, ctx.Const(1U))),
                              ctx.Const(ctx.profile.max_mesh_work_group_count))};
    const Id one{ctx.Const(1U)};
    // Marker for OpEmitMeshTasksEXT count, 1, 1, payload (PatchMeshInstructions).
    ctx.OpStore(count, one);
    ctx.OpStore(one, ctx.mesh_payload);
    ctx.mesh_tasks_markers.push_back({count, one, one, ctx.mesh_payload});
}

void ComputeMeshEpilogue(EmitContext& ctx) {
    const MeshInfo& mesh{ctx.mesh_info};
    Barrier(ctx);
    const u32 vertex_lines{static_cast<u32>(mesh.vertex_lines.size())};
    const u32 vertex_words{mesh.max_vertices * vertex_lines};
    const Id block{ctx.OpIMul(ctx.U32[1], WorkgroupX(ctx), ctx.Const(MeshEmulationBlockWords(mesh)))};
    const Id count{ctx.OpUMin(ctx.U32[1], ctx.OpLoad(ctx.U32[1], ctx.mesh_primitive_count),
                              ctx.Const(mesh.max_primitives))};
    const Id invocation{LocalInvocation(ctx)};
    const u32 threads{(std::max)(ctx.mesh_threads, 1U)};
    for (u32 first = 0; first < mesh.max_vertices; first += threads) {
        const Id vertex{ctx.OpIAdd(ctx.U32[1], invocation, ctx.Const(first))};
        const auto copy = [&] {
            const Id group{ctx.OpShiftRightLogical(ctx.U32[1], vertex, ctx.Const(5U))};
            const Id slot{ctx.OpBitwiseAnd(ctx.U32[1], vertex, ctx.Const(31U))};
            const Id source{ctx.OpIAdd(
                ctx.U32[1], ctx.OpIMul(ctx.U32[1], group, ctx.Const(vertex_lines * 32)), slot)};
            const Id destination{ctx.OpIAdd(
                ctx.U32[1], block, ctx.OpIMul(ctx.U32[1], vertex, ctx.Const(vertex_lines)))};
            for (u32 line = 0; line < vertex_lines; ++line) {
                const Id word{ctx.OpLoad(
                    ctx.U32[1],
                    SharedWord(ctx, ctx.mesh_attributes,
                               ctx.OpIAdd(ctx.U32[1], source, ctx.Const(line * 32))))};
                ctx.OpStore(OutputWord(ctx, ctx.OpIAdd(ctx.U32[1], destination, ctx.Const(line))),
                            word);
            }
        };
        if (first + threads > mesh.max_vertices) {
            If(ctx, ctx.OpULessThan(ctx.U1, vertex, ctx.Const(mesh.max_vertices)), copy);
        } else {
            copy();
        }
    }
    const u32 corners{mesh.PrimitiveVertices()};
    const Id unused_vertex{corners == 3 ? ctx.u32_zero_value
                                        : ctx.Const(MESH_EMULATION_UNUSED_VERTEX)};
    const Id index_base{ctx.OpIAdd(ctx.U32[1], block, ctx.Const(vertex_words))};
    const u32 primitive_lines{static_cast<u32>(mesh.primitive_lines.size())};
    const Id primitive_line_base{
        ctx.OpIAdd(ctx.U32[1], index_base, ctx.Const(mesh.max_primitives * corners))};
    for (u32 first = 0; first < mesh.max_primitives; first += threads) {
        const Id primitive{ctx.OpIAdd(ctx.U32[1], invocation, ctx.Const(first))};
        const auto write = [&] {
            const Id used{ctx.OpULessThan(ctx.U1, primitive, count)};
            const Id offset{ctx.OpIMul(ctx.U32[1], primitive, ctx.Const(corners))};
            const Id byte{ctx.OpIAdd(ctx.U32[1], offset, ctx.Const(4U))};
            const Id destination{ctx.OpIAdd(ctx.U32[1], index_base, offset)};
            for (u32 element = 0; element < corners; ++element) {
                const Id map_index{Clamped(ctx, ctx.OpIAdd(ctx.U32[1], byte, ctx.Const(element)),
                                           ctx.mesh_map_bytes)};
                const Id value{ctx.OpLoad(ctx.U32[1], SharedWord(ctx, ctx.mesh_map, map_index))};
                ctx.OpStore(OutputWord(ctx, ctx.OpIAdd(ctx.U32[1], destination, ctx.Const(element))),
                            ctx.OpSelect(ctx.U32[1], used, value, unused_vertex));
            }
            if (primitive_lines == 0) {
                return;
            }
            const Id group{ctx.OpShiftRightLogical(ctx.U32[1], primitive, ctx.Const(5U))};
            const Id slot{ctx.OpBitwiseAnd(ctx.U32[1], primitive, ctx.Const(31U))};
            const Id source{ctx.OpIAdd(
                ctx.U32[1], ctx.OpIMul(ctx.U32[1], group, ctx.Const(primitive_lines * 32)),
                ctx.OpIAdd(ctx.U32[1], slot, ctx.Const(ctx.mesh_primitive_base)))};
            const Id line_destination{
                ctx.OpIAdd(ctx.U32[1], primitive_line_base,
                           ctx.OpIMul(ctx.U32[1], primitive, ctx.Const(primitive_lines)))};
            for (u32 line = 0; line < primitive_lines; ++line) {
                const Id word{ctx.OpLoad(
                    ctx.U32[1], SharedWord(ctx, ctx.mesh_attributes,
                                           ctx.OpIAdd(ctx.U32[1], source, ctx.Const(line * 32))))};
                ctx.OpStore(OutputWord(ctx, ctx.OpIAdd(ctx.U32[1], line_destination, ctx.Const(line))),
                            word);
            }
        };
        if (first + threads > mesh.max_primitives) {
            If(ctx, ctx.OpULessThan(ctx.U1, primitive, ctx.Const(mesh.max_primitives)), write);
        } else {
            write();
        }
    }
}

void MeshEpilogue(EmitContext& ctx) {
    const MeshInfo& mesh{ctx.mesh_info};
    if (ctx.runtime_info.mesh_as_compute) {
        ComputeMeshEpilogue(ctx);
        return;
    }
    Barrier(ctx);
    Id count{ctx.OpUMin(ctx.U32[1], ctx.OpLoad(ctx.U32[1], ctx.mesh_primitive_count),
                        ctx.Const(mesh.max_primitives))};
    if (Sirit::ValidId(ctx.mesh_num_workgroups)) {
        const Id groups{ctx.OpCompositeExtract(
            ctx.U32[1], ctx.OpLoad(ctx.U32[3], ctx.mesh_num_workgroups), 0U)};
        count = ctx.OpSelect(ctx.U32[1], ctx.OpIEqual(ctx.U1, groups, ctx.u32_zero_value),
                             ctx.u32_zero_value, count);
    }
    const Id max_vertices{ctx.Const(mesh.max_vertices)};
    // Marker for OpSetMeshOutputsEXT max_vertices, count (PatchMeshInstructions).
    ctx.OpStore(max_vertices, count);
    ctx.mesh_outputs_markers.push_back({max_vertices, count});

    const Id invocation{LocalInvocation(ctx)};
    const u32 threads{ctx.mesh_threads};
    const bool convert_depth{ctx.runtime_info.convert_depth_mode && !ctx.profile.support_native_ndc &&
                             Sirit::ValidId(ctx.output_position)};
    const u32 vertex_lines{static_cast<u32>(mesh.vertex_lines.size())};
    const bool points{mesh.PrimitiveVertices() == 1};
    const Id point_size{ctx.Const(ctx.runtime_info.fixed_state_point_size.value_or(1.0f))};
    for (u32 first = 0; first < mesh.max_vertices; first += threads) {
        const Id vertex{ctx.OpIAdd(ctx.U32[1], invocation, ctx.Const(first))};
        const auto copy = [&] {
            if (points) {
                ctx.OpStore(ctx.OpAccessChain(ctx.output_f32, ctx.mesh_point_size, vertex),
                            point_size);
            }
            CopyLines(ctx, vertex, 0, vertex_lines, ctx.mesh_vertex_targets);
            if (convert_depth) {
                ConvertDepth(ctx, vertex);
            }
        };
        if (first + threads > mesh.max_vertices) {
            If(ctx, ctx.OpULessThan(ctx.U1, vertex, max_vertices), copy);
        } else {
            copy();
        }
    }
    const u32 primitive_lines{static_cast<u32>(mesh.primitive_lines.size())};
    const u32 primitive_vertices{mesh.PrimitiveVertices()};
    for (u32 first = 0; first < mesh.max_primitives; first += threads) {
        const Id primitive{ctx.OpIAdd(ctx.U32[1], invocation, ctx.Const(first))};
        If(ctx, ctx.OpULessThan(ctx.U1, primitive, count), [&] {
            const Id byte{ctx.OpIAdd(
                ctx.U32[1], ctx.OpIMul(ctx.U32[1], primitive, ctx.Const(primitive_vertices)),
                ctx.Const(4U))};
            std::array<Id, 3> indices;
            for (u32 element = 0; element < primitive_vertices; ++element) {
                const Id address{ctx.OpIAdd(ctx.U32[1], byte, ctx.Const(element))};
                // An index past the vertex count is undefined behaviour, and a map byte the
                // program did not write is uninitialized workgroup memory.
                indices[element] = Clamped(
                    ctx, ctx.OpLoad(ctx.U32[1], SharedWord(ctx, ctx.mesh_map, address)),
                    (std::max)(mesh.max_vertices, 1U));
            }
            const Id index_type{ctx.U32[primitive_vertices]};
            const Id output_indices{ctx.TypePointer(spv::StorageClass::Output, index_type)};
            ctx.OpStore(ctx.OpAccessChain(output_indices, ctx.mesh_primitive_indices, primitive),
                        primitive_vertices == 1
                            ? indices[0]
                            : ctx.OpCompositeConstruct(
                                  index_type,
                                  std::span<const Id>(indices.data(), primitive_vertices)));
            CopyLines(ctx, primitive, ctx.mesh_primitive_base, primitive_lines,
                      ctx.mesh_primitive_targets);
        });
    }
}
} // Anonymous namespace

Id EmitIsbeRead(EmitContext& ctx, Id address) {
    const Id workgroup{
        ctx.OpCompositeExtract(ctx.U32[1], ctx.OpLoad(ctx.U32[3], ctx.workgroup_id), 0U)};
    if (ctx.stage == Stage::Task || !Sirit::ValidId(ctx.mesh_payload)) {
        return workgroup;
    }
    const Id own_index{Sirit::ValidId(ctx.mesh_group_index)
                           ? ctx.OpLoad(ctx.U32[1], ctx.mesh_group_index)
                           : workgroup};
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], address, ctx.Const(2U))};
    const Id word{ctx.OpLoad(ctx.U32[1], PayloadWord(ctx, index))};
    return ctx.OpSelect(ctx.U32[1], ctx.OpIEqual(ctx.U1, address, ctx.u32_zero_value), own_index,
                        word);
}

Id EmitIsbeReadOutput(EmitContext& ctx, Id address) {
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], address, ctx.Const(2U))};
    if (ctx.stage == Stage::Task) {
        return ctx.OpLoad(ctx.U32[1], PayloadWord(ctx, index));
    }
    return ctx.OpLoad(ctx.U32[1], SharedWord(ctx, ctx.mesh_attributes,
                                            Clamped(ctx, index, ctx.mesh_attribute_words)));
}

void EmitIsbeWriteAttribute(EmitContext& ctx, Id address, Id value) {
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], address, ctx.Const(2U))};
    if (ctx.stage == Stage::Task) {
        ctx.OpStore(PayloadWord(ctx, index), value);
        return;
    }
    ctx.OpStore(SharedWord(ctx, ctx.mesh_attributes, Clamped(ctx, index, ctx.mesh_attribute_words)),
                value);
}

void EmitIsbeWriteMapU8(EmitContext& ctx, Id address, Id value) {
    if (ctx.stage != Stage::Mesh) {
        throw NotImplementedException("Stage buffer map write outside mesh programs");
    }
    ctx.OpStore(SharedWord(ctx, ctx.mesh_map, Clamped(ctx, address, ctx.mesh_map_bytes)),
                ctx.OpBitwiseAnd(ctx.U32[1], value, ctx.Const(0xffU)));
}

void EmitIsbeWriteMapU32(EmitContext& ctx, const IR::Value& address, Id value) {
    if (ctx.stage != Stage::Mesh || !address.IsImmediate() || address.U32() != 3) {
        throw NotImplementedException("32-bit stage buffer map write");
    }
    ctx.OpStore(ctx.mesh_primitive_count, value);
}

void EmitMeshPrologue(EmitContext& ctx) {
    const bool as_compute{ctx.runtime_info.mesh_as_compute};
    if (ctx.stage == Stage::Task) {
        if (!as_compute) {
            // A task that culls all its threads never writes the mesh workgroup count. Launching
            // that many mesh workgroups hangs the GPU, so invocation 0 initializes it to zero first.
            If(ctx, ctx.OpIEqual(ctx.U1, LocalInvocation(ctx), ctx.u32_zero_value),
               [&] { ctx.OpStore(PayloadWord(ctx, ctx.Const(1U)), ctx.u32_zero_value); });
            Barrier(ctx);
            return;
        }
    } else if (ctx.stage != Stage::Mesh) {
        return;
    } else if (!as_compute) {
        If(ctx, ctx.OpIEqual(ctx.U1, LocalInvocation(ctx), ctx.u32_zero_value),
           [&] { ctx.OpStore(ctx.mesh_primitive_count, ctx.u32_zero_value); });
        Barrier(ctx);
        return;
    } else {
        ctx.OpStore(ctx.mesh_primitive_count, ctx.u32_zero_value);
    }
    if (as_compute) {
        const Id invocation{LocalInvocation(ctx)};
        const u32 step{(std::max)(ctx.mesh_threads, 1U)};
        const u32 words{ctx.mesh_info.payload_words};
        if (ctx.stage == Stage::Mesh && Sirit::ValidId(ctx.mesh_group_index)) {
            const Id global{WorkgroupX(ctx)};
            const Id tasks{ctx.OpLoad(ctx.U32[1], BufferWord(ctx, ctx.mesh_task_args_buffer,
                                                             ctx.Const(MESH_EMULATION_ARGS_TASKS)))};
            const Id last_task{ctx.OpISub(ctx.U32[1], ctx.OpUMax(ctx.U32[1], tasks, ctx.Const(1U)),
                                          ctx.Const(1U))};
            ctx.OpStore(ctx.mesh_group_index, ctx.u32_zero_value);
            ctx.OpStore(ctx.mesh_search_remaining, tasks);

            const Id header{ctx.OpLabel()};
            const Id condition_label{ctx.OpLabel()};
            const Id body_label{ctx.OpLabel()};
            const Id continue_label{ctx.OpLabel()};
            const Id merge_label{ctx.OpLabel()};
            ctx.OpBranch(header);
            ctx.AddLabel(header);
            ctx.OpLoopMerge(merge_label, continue_label, spv::LoopControlMask::MaskNone);
            ctx.OpBranch(condition_label);
            ctx.AddLabel(condition_label);
            const Id remaining{ctx.OpLoad(ctx.U32[1], ctx.mesh_search_remaining)};
            ctx.OpBranchConditional(ctx.OpUGreaterThan(ctx.U1, remaining, ctx.Const(1U)),
                                    body_label, merge_label);
            ctx.AddLabel(body_label);
            {
                const Id current{ctx.OpLoad(ctx.U32[1], ctx.mesh_group_index)};
                const Id half{ctx.OpShiftRightLogical(ctx.U32[1], remaining, ctx.Const(1U))};
                const Id middle{
                    ctx.OpUMin(ctx.U32[1], ctx.OpIAdd(ctx.U32[1], current, half), last_task)};
                const Id first{ctx.OpLoad(ctx.U32[1],
                                          BufferWord(ctx, ctx.mesh_task_offsets_buffer, middle))};
                ctx.OpStore(ctx.mesh_group_index,
                            ctx.OpSelect(ctx.U32[1], ctx.OpULessThanEqual(ctx.U1, first, global),
                                         middle, current));
                ctx.OpStore(ctx.mesh_search_remaining, ctx.OpISub(ctx.U32[1], remaining, half));
            }
            ctx.OpBranch(continue_label);
            ctx.AddLabel(continue_label);
            ctx.OpBranch(header);
            ctx.AddLabel(merge_label);

            const Id task{ctx.OpLoad(ctx.U32[1], ctx.mesh_group_index)};
            const Id first_group{
                ctx.OpLoad(ctx.U32[1], BufferWord(ctx, ctx.mesh_task_offsets_buffer, task))};
            ctx.OpStore(ctx.mesh_group_index, ctx.OpISub(ctx.U32[1], global, first_group));
            const u32 stride{(std::max)(ctx.runtime_info.mesh_task_payload_stride, 1U)};
            const Id block{ctx.OpIMul(ctx.U32[1], task, ctx.Const(stride))};
            for (u32 first = 0; first < words; first += step) {
                const Id word{ctx.OpUMin(ctx.U32[1],
                                         ctx.OpIAdd(ctx.U32[1], invocation, ctx.Const(first)),
                                         ctx.Const(words - 1))};
                const Id source{ctx.OpUMin(ctx.U32[1], word, ctx.Const(stride - 1))};
                const Id value{ctx.OpLoad(ctx.U32[1],
                                          BufferWord(ctx, ctx.mesh_task_payload_buffer,
                                                     ctx.OpIAdd(ctx.U32[1], block, source)))};
                ctx.OpStore(PayloadWord(ctx, word),
                            ctx.OpSelect(ctx.U32[1],
                                         ctx.OpULessThan(ctx.U1, word, ctx.Const(stride)), value,
                                         ctx.u32_zero_value));
            }
        } else if (words != 0) {
            for (u32 first = 0; first < words; first += step) {
                ctx.OpStore(PayloadWord(ctx, ctx.OpIAdd(ctx.U32[1], invocation, ctx.Const(first))),
                            ctx.u32_zero_value);
            }
        }
        if (ctx.stage == Stage::Mesh) {
            const auto& lines{ctx.mesh_info.vertex_lines};
            const u32 num_lines{static_cast<u32>(lines.size())};
            const Id nan{ctx.Const(0x7fc00000U)};
            const u32 max_vertices{ctx.mesh_info.max_vertices};
            for (u32 line = 0; line < num_lines; ++line) {
                const auto attribute{static_cast<IR::Attribute>(lines[line])};
                if (attribute < IR::Attribute::PositionX || attribute > IR::Attribute::PositionW) {
                    continue;
                }
                for (u32 first = 0; first < max_vertices; first += step) {
                    const Id vertex{ctx.OpUMin(
                        ctx.U32[1], ctx.OpIAdd(ctx.U32[1], invocation, ctx.Const(first)),
                        ctx.Const(max_vertices - 1))};
                    const Id group{ctx.OpShiftRightLogical(ctx.U32[1], vertex, ctx.Const(5U))};
                    const Id slot{ctx.OpBitwiseAnd(ctx.U32[1], vertex, ctx.Const(31U))};
                    const Id index{ctx.OpIAdd(
                        ctx.U32[1], ctx.OpIMul(ctx.U32[1], group, ctx.Const(num_lines * 32)),
                        ctx.OpIAdd(ctx.U32[1], slot, ctx.Const(line * 32)))};
                    ctx.OpStore(SharedWord(ctx, ctx.mesh_attributes, index), nan);
                }
            }
        }
    }
    Barrier(ctx);
}

void EmitMeshEpilogue(EmitContext& ctx) {
    if (ctx.stage == Stage::Task) {
        TaskEpilogue(ctx);
    } else if (ctx.stage == Stage::Mesh) {
        MeshEpilogue(ctx);
    }
}

} // namespace Shader::Backend::SPIRV
