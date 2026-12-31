// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <boost/container/small_vector.hpp>

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/ir_opt/nx2_root.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace Shader::Optimization {

namespace {
struct PositionInst {
    IR::Inst* inst;
    IR::Block* block;
    IR::Attribute attr;
};
using PositionInstVector = boost::container::small_vector<PositionInst, 24>;

/// True when every value reaching this one, through phis, is the bit pattern of a float.
bool IsFloatBits(const IR::Value& value, int depth) {
    const IR::Inst* const inst = value.TryInstRecursive();
    if (!inst) {
        return false;
    }
    if (inst->GetOpcode() == IR::Opcode::BitCastU32F32) {
        return true;
    }
    if (inst->GetOpcode() != IR::Opcode::Phi || depth == 4) {
        return false;
    }
    for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
        if (!IsFloatBits(inst->Arg(arg), depth + 1)) {
            return false;
        }
    }
    return true;
}
} // Anonymous namespace

void PositionPass(Environment& env, IR::Program& program) {
    if (env.ShaderStage() != Stage::VertexB || env.ReadViewportTransformState()) {
        return;
    }

    Info& info{program.info};
    info.uses_render_area = true;

    PositionInstVector to_replace;
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            switch (inst.GetOpcode()) {
            case IR::Opcode::SetAttribute: {
                const IR::Attribute attr{inst.Arg(0).Attribute()};
                switch (attr) {
                case IR::Attribute::PositionX:
                case IR::Attribute::PositionY: {
                    to_replace.push_back(PositionInst{.inst = &inst, .block = block, .attr = attr});
                    break;
                }
                default:
                    break;
                }
                break;
            }
            default:
                break;
            }
        }
    }

    for (PositionInst& position_inst : to_replace) {
        IR::IREmitter ir{*position_inst.block,
                         IR::Block::InstructionList::s_iterator_to(*position_inst.inst)};
        const IR::F32 value(position_inst.inst->Arg(1));
        const IR::F32F64 scale(ir.Imm32(2.f));
        const IR::F32 negative_one{ir.Imm32(-1.f)};
        switch (position_inst.attr) {
        case IR::Attribute::PositionX: {
            position_inst.inst->SetArg(
                1,
                ir.FPFma(value, ir.FPMul(ir.FPRecip(ir.RenderAreaWidth()), scale), negative_one));
            break;
        }
        case IR::Attribute::PositionY: {
            position_inst.inst->SetArg(
                1,
                ir.FPFma(value, ir.FPMul(ir.FPRecip(ir.RenderAreaHeight()), scale), negative_one));
            break;
        }
        default:
            break;
        }
    }
}
// Switch 2 fullscreen blit vertex shaders read a parameter block from constant bank 24 (lowered to
// bank 17, which games never bind) that the console provides itself. For a blit covering the whole
// render target it holds: texel size (0x0/0x4, again at 0x10/0x14), size (0x8/0xc), a UV scale of
// 1 (0x18/0x1c), the UV clamp rectangle 0,0..1,1 (0x30-0x3c, read by the fragment shader), a zero
// dither bias (0x40-0x48) and the integer source rectangle 0,0..W-1,H-1 (0x50-0x5c).
// EDEN_NX2_ROOT_DIAG / EDEN_NX2_ROOT_TABLES (nx2_root.h): the reads are gathered first; with the
// tables, a program reading a root table instead of the blit block keeps them.
void BlitConstantsPass(Environment& env, IR::Program& program) {
    const bool diag = Nx2Root::DiagEnabled();
    const bool tables = Nx2Root::TablesEnabled();
    if (diag) {
        Nx2Root::LastReads() = {};
    }
    if (env.ShaderStage() != Stage::VertexB && env.ShaderStage() != Stage::Fragment) {
        return;
    }
    if (diag || tables) [[unlikely]] {
        Nx2Root::Reads reads;
        for (IR::Block* const block : program.post_order_blocks) {
            for (IR::Inst& inst : block->Instructions()) {
                const IR::Opcode opcode{inst.GetOpcode()};
                if ((opcode != IR::Opcode::GetCbufU32 && opcode != IR::Opcode::GetCbufF32 &&
                     opcode != IR::Opcode::GetCbufU32x2) ||
                    !inst.Arg(0).IsImmediate() || inst.Arg(0).U32() != 17) {
                    continue;
                }
                if (!inst.Arg(1).IsImmediate()) {
                    ++reads.indirect;
                    continue;
                }
                reads.Add(inst.Arg(1).U32(), opcode == IR::Opcode::GetCbufU32x2);
            }
        }
        if (diag) {
            Nx2Root::LastReads() = reads;
        }
        if (tables && reads.ReadsTable()) {
            return;
        }
    }
    // Native fragment shaders add an integer dither bias from 0x10-0x18 to their output bits; the
    // console leaves it zero there, while the blit block holds texel size and UV scale. Kirby Air
    // Riders' SMAA resolve adds it to a phi of sRGB-encoded colours, which turned the world white.
    if (env.ShaderStage() == Stage::Fragment && env.HasNativeInstructions()) {
        for (IR::Block* const block : program.post_order_blocks) {
            for (IR::Inst& inst : block->Instructions()) {
                if (inst.GetOpcode() != IR::Opcode::BitCastF32U32) {
                    continue;
                }
                const IR::Inst* const arithmetic = inst.Arg(0).TryInstRecursive();
                if (!arithmetic || (arithmetic->GetOpcode() != IR::Opcode::IAdd32 &&
                                    arithmetic->GetOpcode() != IR::Opcode::ISub32)) {
                    continue;
                }
                for (size_t bias_arg = 0; bias_arg < 2; ++bias_arg) {
                    if (bias_arg == 0 && arithmetic->GetOpcode() == IR::Opcode::ISub32) {
                        continue;
                    }
                    const IR::Inst* const bias = arithmetic->Arg(bias_arg).TryInstRecursive();
                    if (!bias || bias->GetOpcode() != IR::Opcode::GetCbufU32 ||
                        !IsFloatBits(arithmetic->Arg(1 - bias_arg), 0) ||
                        !bias->Arg(0).IsImmediate() || bias->Arg(0).U32() != 17 ||
                        !bias->Arg(1).IsImmediate()) {
                        continue;
                    }
                    const u32 offset = bias->Arg(1).U32();
                    if (offset == 0x10 || offset == 0x14 || offset == 0x18) {
                        inst.SetArg(0, arithmetic->Arg(1 - bias_arg));
                        break;
                    }
                }
            }
        }
    }
    bool used{};
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            const IR::Opcode opcode{inst.GetOpcode()};
            if (opcode != IR::Opcode::GetCbufU32 && opcode != IR::Opcode::GetCbufF32 &&
                opcode != IR::Opcode::GetCbufU32x2) {
                continue;
            }
            if (!inst.Arg(0).IsImmediate() || inst.Arg(0).U32() != 17 || !inst.Arg(1).IsImmediate()) {
                continue;
            }
            IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
            const IR::F32 width{ir.RenderAreaWidth()};
            const IR::F32 height{ir.RenderAreaHeight()};
            const auto word = [&](u32 offset) -> IR::U32 {
                switch (offset) {
                case 0x0:
                case 0x10:
                    return ir.BitCast<IR::U32>(IR::F32{ir.FPRecip(width)});
                case 0x4:
                case 0x14:
                    return ir.BitCast<IR::U32>(IR::F32{ir.FPRecip(height)});
                case 0x8:
                    return ir.BitCast<IR::U32>(width);
                case 0xc:
                    return ir.BitCast<IR::U32>(height);
                case 0x18:
                case 0x1c:
                case 0x38:
                case 0x3c:
                    return ir.Imm32(0x3f800000U);
                case 0x58:
                    return IR::U32{ir.ConvertFToU(32, ir.FPAdd(width, ir.Imm32(-1.0f)))};
                case 0x5c:
                    return IR::U32{ir.ConvertFToU(32, ir.FPAdd(height, ir.Imm32(-1.0f)))};
                default:
                    return ir.Imm32(0U);
                }
            };
            const u32 offset{inst.Arg(1).U32()};
            IR::Value value;
            if (opcode == IR::Opcode::GetCbufU32x2) {
                value = ir.CompositeConstruct(word(offset), word(offset + 4));
            } else if (opcode == IR::Opcode::GetCbufF32) {
                value = ir.BitCast<IR::F32>(word(offset));
            } else {
                value = word(offset);
            }
            inst.ReplaceUsesWith(value);
            used = true;
        }
    }
    if (used) {
        program.info.uses_render_area = true;
    }
}

} // namespace Shader::Optimization
