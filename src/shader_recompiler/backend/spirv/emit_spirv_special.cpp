// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <span>

#include <boost/container/static_vector.hpp>

#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {
namespace {
void ConvertDepthMode(EmitContext& ctx) {
    const Id type{ctx.F32[1]};
    const Id position{ctx.OpLoad(ctx.F32[4], ctx.output_position)};
    const Id z{ctx.OpCompositeExtract(type, position, 2u)};
    const Id w{ctx.OpCompositeExtract(type, position, 3u)};
    const Id screen_depth{ctx.OpFMul(type, ctx.OpFAdd(type, z, w), ctx.Constant(type, 0.5f))};
    const Id vector{ctx.OpCompositeInsert(ctx.F32[4], screen_depth, position, 2u)};
    ctx.OpStore(ctx.output_position, vector);
}

// Atomically raises the program's record to the largest |component| of the given vec4s past
// the floor (NaN/Inf as NaN) and counts such vertices (or pixels).
void ValueCheck(EmitContext& ctx, std::span<const Id> vectors) {
    const u64 address{ctx.runtime_info.vertex_check_address};
    if (address == 0 || vectors.empty()) {
        return;
    }
    ctx.AddCapability(spv::Capability::PhysicalStorageBufferAddresses);
    ctx.AddExtension("SPV_KHR_physical_storage_buffer");
    ctx.SetMemoryModel(spv::AddressingModel::PhysicalStorageBuffer64, spv::MemoryModel::GLSL450);
    const Id type{ctx.F32[1]};
    Id largest{};
    Id not_finite{};
    for (const Id variable : vectors) {
        const Id vector{ctx.OpLoad(ctx.F32[4], variable)};
        for (u32 i = 0; i < 4; ++i) {
            const Id component{ctx.OpCompositeExtract(type, vector, i)};
            const Id magnitude{ctx.OpFAbs(type, component)};
            const Id bad{ctx.OpLogicalOr(ctx.U1, ctx.OpIsNan(ctx.U1, component),
                                         ctx.OpIsInf(ctx.U1, component))};
            const bool first{!Sirit::ValidId(largest)};
            largest = first ? magnitude : ctx.OpFMax(type, largest, magnitude);
            not_finite = first ? bad : ctx.OpLogicalOr(ctx.U1, not_finite, bad);
        }
    }
    const Id bits{ctx.OpSelect(ctx.U32[1], not_finite, ctx.Const(0x7fc00000u),
                               ctx.OpBitcast(ctx.U32[1], largest))};
    const Id condition{
        ctx.OpUGreaterThan(ctx.U1, bits, ctx.Const(ctx.runtime_info.vertex_check_floor))};
    const Id record_label{ctx.OpLabel()};
    const Id merge_label{ctx.OpLabel()};
    ctx.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(condition, record_label, merge_label);
    ctx.AddLabel(record_label);
    const Id pointer_type{ctx.TypePointer(spv::StorageClass::PhysicalStorageBuffer, ctx.U32[1])};
    const auto pointer = [&](u64 word_address) {
        const Id words{ctx.ConstantComposite(ctx.U32[2], ctx.Const(static_cast<u32>(word_address)),
                                             ctx.Const(static_cast<u32>(word_address >> 32)))};
        return ctx.OpBitcast(pointer_type, words);
    };
    const Id device_scope{ctx.Const(static_cast<u32>(spv::Scope::Device))};
    const Id previous{
        ctx.OpAtomicUMax(ctx.U32[1], pointer(address), device_scope, ctx.u32_zero_value, bits)};
    ctx.OpAtomicIAdd(ctx.U32[1], pointer(address + 4), device_scope, ctx.u32_zero_value,
                     ctx.Const(1u));
    if (Sirit::ValidId(ctx.vertex_check_vertex)) {
        // The vertex that raised the record names itself (racy among equal values).
        const Id raised{ctx.OpUGreaterThanEqual(ctx.U1, bits, previous)};
        const Id index_label{ctx.OpLabel()};
        const Id index_merge{ctx.OpLabel()};
        ctx.OpSelectionMerge(index_merge, spv::SelectionControlMask::MaskNone);
        ctx.OpBranchConditional(raised, index_label, index_merge);
        ctx.AddLabel(index_label);
        Id first_index{};
        Id second_index{};
        if (ctx.stage == Stage::Fragment) {
            // The pixel's window coordinates.
            const Id coord{ctx.OpLoad(ctx.F32[4], ctx.vertex_check_vertex)};
            first_index = ctx.OpConvertFToU(ctx.U32[1], ctx.OpCompositeExtract(type, coord, 0u));
            second_index = ctx.OpConvertFToU(ctx.U32[1], ctx.OpCompositeExtract(type, coord, 1u));
        } else {
            first_index = ctx.OpLoad(ctx.U32[1], ctx.vertex_check_vertex);
            second_index = ctx.OpLoad(ctx.U32[1], ctx.vertex_check_instance);
        }
        ctx.OpAtomicExchange(ctx.U32[1], pointer(address + 8), device_scope, ctx.u32_zero_value,
                             first_index);
        ctx.OpAtomicExchange(ctx.U32[1], pointer(address + 12), device_scope, ctx.u32_zero_value,
                             second_index);
        ctx.OpBranch(index_merge);
        ctx.AddLabel(index_merge);
    }
    ctx.OpBranch(merge_label);
    ctx.AddLabel(merge_label);
}

void VertexCheck(EmitContext& ctx) {
    if (Sirit::ValidId(ctx.output_position)) {
        const std::array vectors{ctx.output_position};
        ValueCheck(ctx, vectors);
    }
}

// Float color outputs: an Inf or NaN there spreads through bloom and exposure as a flash.
void PixelCheck(EmitContext& ctx) {
    boost::container::static_vector<Id, 8> vectors;
    for (size_t index = 0; index < ctx.frag_color.size(); ++index) {
        if (Sirit::ValidId(ctx.frag_color[index]) &&
            ((ctx.stored_frag_colors >> index) & 1) != 0 &&
            ctx.runtime_info.color_output_types[index] == AttributeType::Float) {
            vectors.push_back(ctx.frag_color[index]);
        }
    }
    ValueCheck(ctx, vectors);
}

void SetFixedPipelinePointSize(EmitContext& ctx) {
    if (ctx.runtime_info.fixed_state_point_size) {
        const float point_size{*ctx.runtime_info.fixed_state_point_size};
        ctx.OpStore(ctx.output_point_size, ctx.Const(point_size));
    }
}

Id DefaultVarying(EmitContext& ctx, u32 num_components, u32 element, Id zero, Id one,
                  Id default_vector) {
    switch (num_components) {
    case 1:
        return element == 3 ? one : zero;
    case 2:
        return ctx.ConstantComposite(ctx.F32[2], zero, element + 1 == 3 ? one : zero);
    case 3:
        return ctx.ConstantComposite(ctx.F32[3], zero, zero, element + 2 == 3 ? one : zero);
    case 4:
        return default_vector;
    }
    throw InvalidArgument("Bad element");
}

Id ComparisonFunction(EmitContext& ctx, CompareFunction comparison, Id operand_1, Id operand_2) {
    switch (comparison) {
    case CompareFunction::Never:
        return ctx.false_value;
    case CompareFunction::Less:
        return ctx.OpFOrdLessThan(ctx.U1, operand_1, operand_2);
    case CompareFunction::Equal:
        return ctx.OpFOrdEqual(ctx.U1, operand_1, operand_2);
    case CompareFunction::LessThanEqual:
        return ctx.OpFOrdLessThanEqual(ctx.U1, operand_1, operand_2);
    case CompareFunction::Greater:
        return ctx.OpFOrdGreaterThan(ctx.U1, operand_1, operand_2);
    case CompareFunction::NotEqual:
        return ctx.OpFOrdNotEqual(ctx.U1, operand_1, operand_2);
    case CompareFunction::GreaterThanEqual:
        return ctx.OpFOrdGreaterThanEqual(ctx.U1, operand_1, operand_2);
    case CompareFunction::Always:
        return ctx.true_value;
    }
    throw InvalidArgument("Comparison function {}", comparison);
}

void AlphaTest(EmitContext& ctx) {
    if (!ctx.runtime_info.alpha_test_func) {
        return;
    }
    const auto comparison{*ctx.runtime_info.alpha_test_func};
    if (comparison == CompareFunction::Always) {
        return;
    }
    if (!Sirit::ValidId(ctx.frag_color[0])) {
        return;
    }

    const Id type{ctx.F32[1]};
    const Id rt0_color{ctx.OpLoad(ctx.F32[4], ctx.frag_color[0])};
    const Id alpha{ctx.OpCompositeExtract(type, rt0_color, 3u)};

    const Id true_label{ctx.OpLabel()};
    const Id discard_label{ctx.OpLabel()};
    const Id alpha_reference{ctx.Const(ctx.runtime_info.alpha_test_reference)};
    const Id condition{ComparisonFunction(ctx, comparison, alpha, alpha_reference)};

    ctx.OpSelectionMerge(true_label, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(condition, true_label, discard_label);
    ctx.AddLabel(discard_label);
    ctx.OpKill();
    ctx.AddLabel(true_label);
}
} // Anonymous namespace

void EmitPrologue(EmitContext& ctx) {
    if (ctx.stage == Stage::Fragment && ctx.runtime_info.dual_source_blend) {
        // Initialize dual-source blending outputs - prevents MoltenVK crash.
        const Id zero{ctx.Const(0.0f)};
        const Id one{ctx.Const(1.0f)};
        const Id default_color{ctx.ConstantComposite(ctx.F32[4], zero, zero, zero, one)};
        for (u32 i = 0; i < 2; ++i) {
            if (Sirit::ValidId(ctx.frag_color[i])) {
                ctx.OpStore(ctx.frag_color[i], default_color);
            }
        }
    }
    if (ctx.stage == Stage::Fragment && ctx.runtime_info.vertex_check_address != 0) {
        // Components the program leaves unwritten would otherwise be checked undefined.
        const Id zero{ctx.Const(0.0f)};
        const Id zero_vector{ctx.ConstantComposite(ctx.F32[4], zero, zero, zero, zero)};
        for (size_t index = 0; index < ctx.frag_color.size(); ++index) {
            if (((ctx.stored_frag_colors >> index) & 1) != 0 &&
                ctx.runtime_info.color_output_types[index] == AttributeType::Float) {
                ctx.OpStore(ctx.frag_color[index], zero_vector);
            }
        }
    }
    if (ctx.stage == Stage::VertexB) {
        const Id zero{ctx.Const(0.0f)};
        const Id one{ctx.Const(1.0f)};
        const Id default_vector{ctx.ConstantComposite(ctx.F32[4], zero, zero, zero, one)};
        ctx.OpStore(ctx.output_position, default_vector);
        for (const auto& info : ctx.output_generics) {
            if (info[0].num_components == 0) {
                continue;
            }
            u32 element{0};
            while (element < 4) {
                const auto& element_info{info[element]};
                const u32 num{element_info.num_components};
                const Id value{DefaultVarying(ctx, num, element, zero, one, default_vector)};
                ctx.OpStore(element_info.id, value);
                element += num;
            }
        }

        if (Sirit::ValidId(ctx.clip_distances)) {
            for (u32 i = 0; i < ctx.profile.max_user_clip_distances; ++i) {
                if (!clip_distance_written.test(i)) {
                    const Id idx = ctx.Const(i);
                    const Id element = ctx.OpAccessChain(ctx.output_f32, ctx.clip_distances, idx);
                    ctx.OpStore(element, ctx.Const(0.0f));
                }
            }
        }
    }
    if (ctx.stage == Stage::VertexB || ctx.stage == Stage::Geometry) {
        SetFixedPipelinePointSize(ctx);
    }
}

void EmitEpilogue(EmitContext& ctx) {
    if (ctx.stage == Stage::VertexB && ctx.runtime_info.convert_depth_mode &&
        !ctx.profile.support_native_ndc) {
        ConvertDepthMode(ctx);
    }
    if (ctx.stage == Stage::VertexB || ctx.stage == Stage::TessellationEval) {
        VertexCheck(ctx);
    }
    if (ctx.stage == Stage::Fragment) {
        AlphaTest(ctx);
        PixelCheck(ctx);
    }
}

void EmitEmitVertex(EmitContext& ctx, const IR::Value& stream) {
    if (ctx.runtime_info.convert_depth_mode && !ctx.profile.support_native_ndc) {
        ConvertDepthMode(ctx);
    }
    VertexCheck(ctx);
    // Stream 0 is the plain EmitVertex, which needs no GeometryStreams capability.
    if (stream.IsImmediate() && stream.U32() == 0) {
        ctx.OpEmitVertex();
    } else if (!ctx.profile.support_geometry_streams) {
        throw NotImplementedException("Geometry streams");
    } else if (stream.IsImmediate()) {
        ctx.OpEmitStreamVertex(ctx.Def(stream));
    } else {
        LOG_WARNING(Shader_SPIRV, "Stream is not immediate");
        ctx.OpEmitStreamVertex(ctx.u32_zero_value);
    }
    // Restore fixed pipeline point size after emitting the vertex
    SetFixedPipelinePointSize(ctx);
}

void EmitEndPrimitive(EmitContext& ctx, const IR::Value& stream) {
    // Stream 0 is the plain EndPrimitive, which needs no GeometryStreams capability.
    if (stream.IsImmediate() && stream.U32() == 0) {
        ctx.OpEndPrimitive();
    } else if (!ctx.profile.support_geometry_streams) {
        throw NotImplementedException("Geometry streams");
    } else if (stream.IsImmediate()) {
        ctx.OpEndStreamPrimitive(ctx.Def(stream));
    } else {
        LOG_WARNING(Shader_SPIRV, "Stream is not immediate");
        ctx.OpEndStreamPrimitive(ctx.u32_zero_value);
    }
}

} // namespace Shader::Backend::SPIRV
