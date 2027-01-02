// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <optional>
#include <unordered_map>
#include <vector>

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/ir_opt/passes.h"

// Workaround for NVIDIA's compiler (seen with 617.42 on an RTX 5070 Ti). Guest code reloads a
// register in two instructions with opposite predicates:
//   @!P0 LDS R1, [0x1c]
//   @P0  MOV R1, R0      (R0 holds the same shared word, read earlier)
// which becomes two merges, each at the end of its own if:
//   %a = Phi [leftover, not taken] [LoadShared 0x1c, if (!c)]
//   %b = Phi [%a, not taken] [%r0, if (c)]
// %b can never be the leftover, the value R1 held before. The driver returns it when c is false.
// Kirby Air Riders' particle programs then unlink a block through a garbage index, and its particle
// lists end up in loops (compute shader 7c4af840205ee35e).

namespace Shader::Optimization {
namespace {
/// The condition of an if: `inst`, or its opposite
struct Condition {
    const IR::Inst* inst{};
    bool negated{};
};

/// A phi at the end of an if, with one operand for each way to get there
struct IfMerge {
    IR::Block* block{};
    Condition cond;
    size_t skipped{}; ///< The operand for the condition being false, its value from before the if
};

Condition ConditionOf(IR::Value value) {
    Condition cond{};
    while (!value.IsImmediate()) {
        cond.inst = value.InstRecursive();
        switch (cond.inst->GetOpcode()) {
        case IR::Opcode::LogicalNot:
            cond.negated = !cond.negated;
            [[fallthrough]];
        case IR::Opcode::ConditionRef:
            value = cond.inst->Arg(0);
            continue;
        case IR::Opcode::INotEqual:
            // Compared as the IEqual of the same values
            cond.negated = !cond.negated;
            return cond;
        default:
            return cond;
        }
    }
    return {};
}

bool IsSameTest(const IR::Inst* lhs, const IR::Inst* rhs) {
    if (lhs == rhs) {
        return true;
    }
    const auto is_equality{[](const IR::Inst* inst) {
        return inst->GetOpcode() == IR::Opcode::IEqual ||
               inst->GetOpcode() == IR::Opcode::INotEqual;
    }};
    if (!is_equality(lhs) || !is_equality(rhs)) {
        return false;
    }
    const IR::Value a{lhs->Arg(0).Resolve()};
    const IR::Value b{lhs->Arg(1).Resolve()};
    const IR::Value c{rhs->Arg(0).Resolve()};
    const IR::Value d{rhs->Arg(1).Resolve()};
    return (a == c && b == d) || (a == d && b == c);
}

std::optional<IR::Value> Zero(IR::Type type) {
    switch (type) {
    case IR::Type::U1:
        return IR::Value{false};
    case IR::Type::U32:
        return IR::Value{u32{0}};
    case IR::Type::U64:
        return IR::Value{u64{0}};
    case IR::Type::F32:
        return IR::Value{f32{0}};
    default:
        return std::nullopt;
    }
}

class LeftoverRemover {
public:
    /// `is_inside` tells whether a block belongs to the body of the if that ends at `block`
    template <typename Pred>
    void Visit(IR::Block& block, const IR::Block* header, const Condition& cond, Pred&& is_inside) {
        if (!cond.inst) {
            return;
        }
        for (IR::Inst& phi : block.Instructions()) {
            if (phi.GetOpcode() != IR::Opcode::Phi) {
                break;
            }
            if (phi.NumArgs() != 2 || (phi.PhiBlock(0) == header) == (phi.PhiBlock(1) == header)) {
                continue;
            }
            const size_t skipped{phi.PhiBlock(0) == header ? size_t{0} : size_t{1}};
            if (!is_inside(phi.PhiBlock(1 - skipped))) {
                // The if of the combined demotes ends at a block that other blocks lead to
                continue;
            }
            Clean(phi, skipped, cond, false);
            Clean(phi, 1 - skipped, cond, true);
            merges.emplace(&phi, IfMerge{&block, cond, skipped});
        }
    }

private:
    /// Makes an operand of `phi`, used only where `cond` is `holds`, name nothing `cond` rules out
    void Clean(IR::Inst& phi, size_t index, const Condition& cond, bool holds) {
        while (true) {
            const IR::Value operand{phi.Arg(index)};
            if (operand.IsImmediate()) {
                return;
            }
            IR::Inst* const inner{operand.InstRecursive()};
            const auto it{merges.find(inner)};
            if (it == merges.end() || !IsSameTest(it->second.cond.inst, cond.inst)) {
                return;
            }
            const IfMerge& merge{it->second};
            const bool inner_taken{holds != (cond.negated != merge.cond.negated)};
            if (inner_taken) {
                if (IR::Inst* const clean{WithoutLeftover(*inner, merge)}) {
                    phi.SetArg(index, IR::Value{clean});
                }
                return;
            }
            // The value from before the inner if, which reaches as far as the inner merge does
            phi.SetArg(index, inner->Arg(merge.skipped));
        }
    }

    /// A copy of the merge that holds zero where its if was skipped, null when it isn't needed
    IR::Inst* WithoutLeftover(IR::Inst& phi, const IfMerge& merge) {
        const std::optional<IR::Value> zero{Zero(phi.Type())};
        if (!zero || phi.Arg(merge.skipped).Resolve() == *zero) {
            return nullptr;
        }
        IR::Inst*& copy{copies[&phi]};
        if (!copy) {
            copy = &*merge.block->PrependNewInst(IR::Block::InstructionList::s_iterator_to(phi),
                                                 IR::Opcode::Phi);
            copy->SetFlags(phi.Type());
            for (size_t index = 0; index < 2; ++index) {
                copy->AddPhiOperand(phi.PhiBlock(index),
                                    index == merge.skipped ? *zero : phi.Arg(index));
            }
        }
        return copy;
    }

    std::unordered_map<const IR::Inst*, IfMerge> merges;
    std::unordered_map<const IR::Inst*, IR::Inst*> copies;
};
} // Anonymous namespace

// Where a merge takes the value of an earlier merge over the same condition, only one operand of
// the earlier one can be meant. A value from before both ifs is named directly; a value the earlier
// if set is taken from a copy of that merge whose other operand is zero, so no leftover is left for
// the driver to return.
void MergeLeftoverPass(IR::Program& program) {
    struct OpenIf {
        Condition cond;
        const IR::Block* header;
        size_t first_block;
    };
    std::vector<OpenIf> open_ifs;
    std::unordered_map<const IR::Block*, size_t> positions;
    const IR::Block* last_block{};
    LeftoverRemover remover;
    // In the order of the program, so an earlier merge is clean before a later one names it
    for (const IR::AbstractSyntaxNode& node : program.syntax_list) {
        switch (node.type) {
        case IR::AbstractSyntaxNode::Type::Block:
            last_block = node.data.block;
            positions.emplace(last_block, positions.size());
            break;
        case IR::AbstractSyntaxNode::Type::If:
            open_ifs.push_back({ConditionOf(node.data.if_node.cond), last_block, positions.size()});
            break;
        case IR::AbstractSyntaxNode::Type::EndIf:
            if (!open_ifs.empty()) {
                const OpenIf& open_if{open_ifs.back()};
                remover.Visit(*node.data.end_if.merge, open_if.header, open_if.cond,
                              [&](const IR::Block* block) {
                                  const auto it{positions.find(block)};
                                  return it != positions.end() && it->second >= open_if.first_block;
                              });
                open_ifs.pop_back();
            }
            break;
        default:
            break;
        }
    }
}

} // namespace Shader::Optimization
