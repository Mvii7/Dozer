// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>
#include <unordered_set>
#include <vector>

#include "shader_recompiler/frontend/ir/value.h"

namespace Shader::Optimization {

/// The one value a chain of phis carries, when every operand is that value or another of them (a
/// value kept in a register through a loop)
inline IR::Value ResolveCarriedValue(const IR::Value& value) {
    const IR::Value resolved{value.Resolve()};
    if (resolved.IsImmediate() || resolved.InstRecursive()->GetOpcode() != IR::Opcode::Phi) {
        return resolved;
    }
    std::unordered_set<const IR::Inst*> phis;
    std::vector<const IR::Inst*> pending{resolved.InstRecursive()};
    std::optional<IR::Value> carried;
    while (!pending.empty()) {
        const IR::Inst* const phi{pending.back()};
        pending.pop_back();
        if (!phis.insert(phi).second) {
            continue;
        }
        for (size_t arg = 0; arg < phi->NumArgs(); ++arg) {
            const IR::Value operand{phi->Arg(arg).Resolve()};
            if (!operand.IsImmediate() && operand.InstRecursive()->GetOpcode() == IR::Opcode::Phi) {
                pending.push_back(operand.InstRecursive());
                continue;
            }
            if (operand.IsImmediate() ||
                (carried && carried->InstRecursive() != operand.InstRecursive())) {
                return resolved;
            }
            carried = operand;
        }
    }
    return carried ? *carried : resolved;
}

} // namespace Shader::Optimization
