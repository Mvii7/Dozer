// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The vertex shader and the distribution pass of the mesh fallback. The mesh program itself is
// the compute shader EmitSPIRV builds when RuntimeInfo::mesh_as_compute is set.

#include <algorithm>
#include <array>
#include <span>

#include <sirit/sirit.h>

#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/frontend/ir/attribute.h"

namespace Shader::Backend::SPIRV {
using Sirit::Id;

std::vector<u32> EmitMeshEmulationVertex(const Profile& profile, const MeshInfo& mesh, u32 binding,
                                         u32 args_binding, bool convert_depth, float point_size,
                                         u32 primitive_id_location) {
    Sirit::Module module{profile.supported_spirv};
    module.AddCapability(spv::Capability::Shader);
    module.SetMemoryModel(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);
    module.AddExtension("SPV_KHR_storage_buffer_storage_class");

    const Id void_type{module.TypeVoid()};
    const Id bool_type{module.TypeBool()};
    const Id u32_type{module.TypeInt(32, false)};
    const Id s32_type{module.TypeInt(32, true)};
    const Id f32_type{module.TypeFloat(32)};
    const Id vec4_type{module.TypeVector(f32_type, 4)};
    const auto constant = [&](u32 value) { return module.Constant(u32_type, value); };
    const Id zero_f{module.Constant(f32_type, 0.0f)};
    const Id one_f{module.Constant(f32_type, 1.0f)};
    const std::array<Id, 4> default_components{zero_f, zero_f, zero_f, one_f};
    const Id default_vec4{module.ConstantComposite(vec4_type, std::span(default_components))};

    const Id array_type{module.TypeRuntimeArray(u32_type)};
    module.Decorate(array_type, spv::Decoration::ArrayStride, 4U);
    const Id struct_type{module.TypeStruct(array_type)};
    module.Decorate(struct_type, spv::Decoration::Block);
    module.MemberDecorate(struct_type, 0, spv::Decoration::Offset, 0U);
    module.MemberDecorate(struct_type, 0, spv::Decoration::NonWritable);
    const Id buffer{module.AddGlobalVariable(
        module.TypePointer(spv::StorageClass::StorageBuffer, struct_type),
        spv::StorageClass::StorageBuffer)};
    module.Decorate(buffer, spv::Decoration::Binding, binding);
    module.Decorate(buffer, spv::Decoration::DescriptorSet, 0U);
    module.Name(buffer, "mesh_emulation_output");
    const Id buffer_u32{module.TypePointer(spv::StorageClass::StorageBuffer, u32_type)};
    Id args{};
    if (args_binding != ~0U) {
        args = module.AddGlobalVariable(
            module.TypePointer(spv::StorageClass::StorageBuffer, struct_type),
            spv::StorageClass::StorageBuffer);
        module.Decorate(args, spv::Decoration::Binding, args_binding);
        module.Decorate(args, spv::Decoration::DescriptorSet, 0U);
        module.Name(args, "mesh_emulation_task_args");
    }

    std::vector<Id> interfaces;
    const Id vertex_index{module.AddGlobalVariable(
        module.TypePointer(spv::StorageClass::Input, s32_type), spv::StorageClass::Input)};
    module.Decorate(vertex_index, spv::Decoration::BuiltIn, spv::BuiltIn::VertexIndex);
    interfaces.push_back(vertex_index);
    const Id output_vec4{module.TypePointer(spv::StorageClass::Output, vec4_type)};
    const Id output_f32{module.TypePointer(spv::StorageClass::Output, f32_type)};
    const Id position{module.AddGlobalVariable(output_vec4, spv::StorageClass::Output)};
    module.Decorate(position, spv::Decoration::BuiltIn, spv::BuiltIn::Position);
    interfaces.push_back(position);
    const u32 corners{mesh.PrimitiveVertices()};
    Id point_size_output{};
    if (corners == 1) {
        point_size_output = module.AddGlobalVariable(output_f32, spv::StorageClass::Output);
        module.Decorate(point_size_output, spv::Decoration::BuiltIn, spv::BuiltIn::PointSize);
        interfaces.push_back(point_size_output);
    }
    Id clip_distance{};
    if (corners != 3) {
        module.AddCapability(spv::Capability::ClipDistance);
        const Id clip_array{module.TypeArray(f32_type, constant(1))};
        clip_distance = module.AddGlobalVariable(
            module.TypePointer(spv::StorageClass::Output, clip_array), spv::StorageClass::Output);
        module.Decorate(clip_distance, spv::Decoration::BuiltIn, spv::BuiltIn::ClipDistance);
        interfaces.push_back(clip_distance);
    }
    std::array<Id, IR::NUM_GENERICS> generics{};
    const auto define_generic = [&](IR::Attribute attribute) {
        const u32 index{IR::GenericAttributeIndex(attribute)};
        if (!Sirit::ValidId(generics[index])) {
            generics[index] = module.AddGlobalVariable(output_vec4, spv::StorageClass::Output);
            module.Decorate(generics[index], spv::Decoration::Location, index);
            interfaces.push_back(generics[index]);
        }
    };
    for (const u32 line : mesh.vertex_lines) {
        if (IR::IsGeneric(IR::Attribute{line})) {
            define_generic(IR::Attribute{line});
        }
    }
    const Id output_u32{module.TypePointer(spv::StorageClass::Output, u32_type)};
    const auto define_u32 = [&](std::optional<spv::BuiltIn> builtin, u32 location) {
        const Id variable{module.AddGlobalVariable(output_u32, spv::StorageClass::Output)};
        if (builtin) {
            module.Decorate(variable, spv::Decoration::BuiltIn, *builtin);
        } else {
            module.Decorate(variable, spv::Decoration::Location, location);
        }
        interfaces.push_back(variable);
        return variable;
    };
    std::vector<Id> primitive_targets;
    for (const u32 line : mesh.primitive_lines) {
        const IR::Attribute attribute{line};
        Id target{};
        if (IR::IsGeneric(attribute)) {
            define_generic(attribute);
        } else if (attribute == IR::Attribute::Layer || attribute == IR::Attribute::ViewportIndex) {
            module.AddExtension("SPV_EXT_shader_viewport_index_layer");
            module.AddCapability(spv::Capability::ShaderViewportIndexLayerEXT);
            if (attribute == IR::Attribute::ViewportIndex && profile.support_multi_viewport) {
                module.AddCapability(spv::Capability::MultiViewport);
            }
            target = define_u32(attribute == IR::Attribute::Layer ? spv::BuiltIn::Layer
                                                                  : spv::BuiltIn::ViewportIndex,
                                0);
        } else if (attribute == IR::Attribute::PrimitiveId && primitive_id_location != ~0U) {
            target = define_u32(std::nullopt, primitive_id_location);
        }
        primitive_targets.push_back(target);
    }
    if (profile.supported_spirv >= 0x00010400) {
        interfaces.push_back(buffer);
        if (Sirit::ValidId(args)) {
            interfaces.push_back(args);
        }
    }

    const Id main{module.OpFunction(void_type, spv::FunctionControlMask::MaskNone,
                                    module.TypeFunction(void_type))};
    module.AddLabel();
    const auto load = [&](Id word_index) {
        return module.OpLoad(u32_type, module.OpAccessChain(buffer_u32, buffer, constant(0),
                                                             word_index));
    };
    const u32 vertex_lines{static_cast<u32>(mesh.vertex_lines.size())};
    const u32 max_primitives{(std::max)(mesh.max_primitives, 1U)};
    const Id draw_vertex{module.OpBitcast(u32_type, module.OpLoad(s32_type, vertex_index))};
    const Id slot{module.OpUDiv(u32_type, draw_vertex, constant(corners))};
    const Id corner{module.OpUMod(u32_type, draw_vertex, constant(corners))};
    const Id workgroup{module.OpUDiv(u32_type, slot, constant(max_primitives))};
    const Id primitive{module.OpUMod(u32_type, slot, constant(max_primitives))};
    Id block{module.OpIMul(u32_type, workgroup, constant(MeshEmulationBlockWords(mesh)))};
    if (Sirit::ValidId(args)) {
        block = module.OpIAdd(
            u32_type, block,
            module.OpLoad(u32_type, module.OpAccessChain(buffer_u32, args, constant(0),
                                                         constant(MESH_EMULATION_ARGS_BASE))));
    }
    const Id index_word{module.OpIAdd(
        u32_type, module.OpIAdd(u32_type, block, constant(mesh.max_vertices * vertex_lines)),
        module.OpIAdd(u32_type, module.OpIMul(u32_type, primitive, constant(corners)), corner))};
    const Id index{load(index_word)};
    const Id vertex{
        module.OpUMin(u32_type, index, constant((std::max)(mesh.max_vertices, 1U) - 1))};
    const Id vertex_base{
        module.OpIAdd(u32_type, block, module.OpIMul(u32_type, vertex, constant(vertex_lines)))};

    module.OpStore(position, default_vec4);
    if (Sirit::ValidId(point_size_output)) {
        module.OpStore(point_size_output, module.Constant(f32_type, point_size));
    }
    for (const Id generic : generics) {
        if (Sirit::ValidId(generic)) {
            module.OpStore(generic, default_vec4);
        }
    }
    Id position_z{}, position_w{};
    for (u32 line = 0; line < vertex_lines; ++line) {
        const IR::Attribute attribute{mesh.vertex_lines[line]};
        const Id value{module.OpBitcast(
            f32_type, load(module.OpIAdd(u32_type, vertex_base, constant(line))))};
        if (attribute >= IR::Attribute::PositionX && attribute <= IR::Attribute::PositionW) {
            const u32 element{static_cast<u32>(attribute) -
                              static_cast<u32>(IR::Attribute::PositionX)};
            module.OpStore(module.OpAccessChain(output_f32, position, constant(element)), value);
            if (element == 2) {
                position_z = value;
            } else if (element == 3) {
                position_w = value;
            }
        } else if (IR::IsGeneric(attribute)) {
            module.OpStore(module.OpAccessChain(output_f32,
                                                generics[IR::GenericAttributeIndex(attribute)],
                                                constant(IR::GenericAttributeElement(attribute))),
                           value);
        } else if (attribute == IR::Attribute::PointSize && Sirit::ValidId(point_size_output)) {
            module.OpStore(point_size_output, value);
        }
    }
    const u32 primitive_lines{static_cast<u32>(mesh.primitive_lines.size())};
    const Id primitive_line_base{module.OpIAdd(
        u32_type,
        module.OpIAdd(u32_type, block,
                      constant(mesh.max_vertices * vertex_lines + mesh.max_primitives * corners)),
        module.OpIMul(u32_type, primitive, constant(primitive_lines)))};
    for (u32 line = 0; line < primitive_lines; ++line) {
        const IR::Attribute attribute{mesh.primitive_lines[line]};
        const bool is_generic{IR::IsGeneric(attribute)};
        if (!is_generic && !Sirit::ValidId(primitive_targets[line])) {
            continue;
        }
        const Id word{load(module.OpIAdd(u32_type, primitive_line_base, constant(line)))};
        if (is_generic) {
            module.OpStore(module.OpAccessChain(output_f32,
                                                generics[IR::GenericAttributeIndex(attribute)],
                                                constant(IR::GenericAttributeElement(attribute))),
                           module.OpBitcast(f32_type, word));
        } else {
            module.OpStore(primitive_targets[line], word);
        }
    }
    if (convert_depth && Sirit::ValidId(position_z) && Sirit::ValidId(position_w)) {
        const Id z{module.OpFMul(f32_type, module.OpFAdd(f32_type, position_z, position_w),
                                 module.Constant(f32_type, 0.5f))};
        module.OpStore(module.OpAccessChain(output_f32, position, constant(2)), z);
    }
    if (corners != 3) {
        const std::array<Id, 4> outside_components{module.Constant(f32_type, 2.0f),
                                                   module.Constant(f32_type, 2.0f), zero_f, one_f};
        const Id outside{module.ConstantComposite(vec4_type, std::span(outside_components))};
        const Id unused{module.OpIEqual(bool_type, index, constant(MESH_EMULATION_UNUSED_VERTEX))};
        const Id unused4{module.OpCompositeConstruct(module.TypeVector(bool_type, 4), unused,
                                                     unused, unused, unused)};
        module.OpStore(position, module.OpSelect(vec4_type, unused4, outside,
                                                 module.OpLoad(vec4_type, position)));
        module.OpStore(module.OpAccessChain(output_f32, clip_distance, constant(0)),
                       module.OpSelect(f32_type, unused, module.Constant(f32_type, -1.0f), one_f));
    }
    module.OpReturn();
    module.OpFunctionEnd();
    module.AddEntryPoint(spv::ExecutionModel::Vertex, main, "main", interfaces);
    return module.Assemble();
}

std::vector<u32> EmitMeshEmulationDistribution(const Profile& profile) {
    Sirit::Module module{profile.supported_spirv};
    module.AddCapability(spv::Capability::Shader);
    module.SetMemoryModel(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);
    module.AddExtension("SPV_KHR_storage_buffer_storage_class");

    const Id void_type{module.TypeVoid()};
    const Id bool_type{module.TypeBool()};
    const Id u32_type{module.TypeInt(32, false)};
    const auto constant = [&](u32 value) { return module.Constant(u32_type, value); };

    const Id array_type{module.TypeRuntimeArray(u32_type)};
    module.Decorate(array_type, spv::Decoration::ArrayStride, 4U);
    const Id struct_type{module.TypeStruct(array_type)};
    module.Decorate(struct_type, spv::Decoration::Block);
    module.MemberDecorate(struct_type, 0, spv::Decoration::Offset, 0U);
    const Id buffer_pointer{module.TypePointer(spv::StorageClass::StorageBuffer, struct_type)};
    const Id buffer_u32{module.TypePointer(spv::StorageClass::StorageBuffer, u32_type)};
    std::vector<Id> interfaces;
    const auto define_buffer = [&](u32 binding, std::string_view name) {
        const Id buffer{module.AddGlobalVariable(buffer_pointer, spv::StorageClass::StorageBuffer)};
        module.Decorate(buffer, spv::Decoration::Binding, binding);
        module.Decorate(buffer, spv::Decoration::DescriptorSet, 0U);
        module.Name(buffer, name);
        interfaces.push_back(buffer);
        return buffer;
    };
    const Id payload{define_buffer(0, "payload")};
    const Id offsets{define_buffer(1, "offsets")};
    const Id args{define_buffer(2, "args")};
    const Id counter{define_buffer(3, "arena_counter")};

    constexpr u32 num_constants{sizeof(MeshEmulationDistributionConstants) / sizeof(u32)};
    std::array<Id, num_constants> members;
    members.fill(u32_type);
    const Id constants_type{module.TypeStruct(std::span(members.data(), members.size()))};
    module.Decorate(constants_type, spv::Decoration::Block);
    for (u32 member = 0; member < num_constants; ++member) {
        module.MemberDecorate(constants_type, member, spv::Decoration::Offset, member * 4);
    }
    const Id constants{module.AddGlobalVariable(
        module.TypePointer(spv::StorageClass::PushConstant, constants_type),
        spv::StorageClass::PushConstant)};
    interfaces.push_back(constants);
    const Id constant_u32{module.TypePointer(spv::StorageClass::PushConstant, u32_type)};
    if (profile.supported_spirv < 0x00010400) {
        interfaces.clear();
    }

    const auto word = [&](Id buffer, Id index) {
        return module.OpAccessChain(buffer_u32, buffer, constant(0), index);
    };
    const Id main{module.OpFunction(void_type, spv::FunctionControlMask::MaskNone,
                                    module.TypeFunction(void_type))};
    module.AddLabel();
    const Id function_u32{module.TypePointer(spv::StorageClass::Function, u32_type)};
    const Id total_var{module.AddLocalVariable(function_u32, spv::StorageClass::Function)};
    const Id task_var{module.AddLocalVariable(function_u32, spv::StorageClass::Function)};
    const auto push = [&](u32 member) {
        return module.OpLoad(u32_type,
                             module.OpAccessChain(constant_u32, constants, constant(member)));
    };
    const Id tasks{push(0)};
    const Id payload_words{push(1)};
    const Id capacity_words{push(2)};
    const Id block_words{push(3)};
    const Id vertices_per_group{push(4)};
    const Id max_groups{push(5)};
    module.OpStore(total_var, constant(0));
    module.OpStore(task_var, constant(0));

    const Id header{module.OpLabel()};
    const Id condition_label{module.OpLabel()};
    const Id body_label{module.OpLabel()};
    const Id continue_label{module.OpLabel()};
    const Id merge{module.OpLabel()};
    module.OpBranch(header);
    module.AddLabel(header);
    module.OpLoopMerge(merge, continue_label, spv::LoopControlMask::MaskNone);
    module.OpBranch(condition_label);
    module.AddLabel(condition_label);
    const Id task{module.OpLoad(u32_type, task_var)};
    module.OpBranchConditional(module.OpULessThan(bool_type, task, tasks), body_label, merge);
    module.AddLabel(body_label);
    {
        const Id total{module.OpLoad(u32_type, total_var)};
        const Id requested{module.OpLoad(
            u32_type, word(payload, module.OpIAdd(u32_type, module.OpIMul(u32_type, task,
                                                                          payload_words),
                                                  constant(1))))};
        module.OpStore(word(offsets, task), total);
        const Id sum{module.OpIAdd(u32_type, total, requested)};
        module.OpStore(total_var, module.OpSelect(u32_type,
                                                  module.OpULessThan(bool_type, sum, total),
                                                  constant(~0U), sum));
    }
    module.OpBranch(continue_label);
    module.AddLabel(continue_label);
    module.OpStore(task_var,
                   module.OpIAdd(u32_type, module.OpLoad(u32_type, task_var), constant(1)));
    module.OpBranch(header);
    module.AddLabel(merge);

    const Id total{module.OpLoad(u32_type, total_var)};
    const Id base{module.OpLoad(u32_type, word(counter, constant(0)))};
    const Id headroom{module.OpISub(u32_type, constant(~0U), base)};
    module.OpStore(word(counter, constant(0)),
                   module.OpSelect(u32_type,
                                   module.OpUGreaterThan(bool_type, total,
                                                         module.OpUDiv(u32_type, headroom,
                                                                       block_words)),
                                   constant(~0U),
                                   module.OpIAdd(u32_type, base,
                                                 module.OpIMul(u32_type, total, block_words))));
    const Id room{module.OpSelect(u32_type, module.OpULessThan(bool_type, base, capacity_words),
                                  module.OpISub(u32_type, capacity_words, base), constant(0))};
    const Id dispatched{module.OpUMin(
        u32_type, module.OpUMin(u32_type, total, module.OpUDiv(u32_type, room, block_words)),
        max_groups)};
    module.OpStore(word(args, constant(0)), dispatched);
    module.OpStore(word(args, constant(1)), constant(1));
    module.OpStore(word(args, constant(2)), constant(1));
    module.OpStore(word(args, constant(MESH_EMULATION_ARGS_REQUESTED)), total);
    const u32 draw{MESH_EMULATION_DRAW_ARGS_OFFSET / 4};
    module.OpStore(word(args, constant(draw)),
                   module.OpIMul(u32_type, dispatched, vertices_per_group));
    module.OpStore(word(args, constant(draw + 1)), constant(1));
    module.OpStore(word(args, constant(draw + 2)), constant(0));
    module.OpStore(word(args, constant(draw + 3)), constant(0));
    module.OpStore(word(args, constant(MESH_EMULATION_ARGS_BASE)), base);
    module.OpStore(word(args, constant(MESH_EMULATION_ARGS_TASKS)), tasks);
    module.OpReturn();
    module.OpFunctionEnd();
    module.AddEntryPoint(spv::ExecutionModel::GLCompute, main, "main", interfaces);
    module.AddExecutionMode(main, spv::ExecutionMode::LocalSize, 1U, 1U, 1U);
    return module.Assemble();
}

} // namespace Shader::Backend::SPIRV
