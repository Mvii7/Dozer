// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <unordered_set>
#include <vector>

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/value.h"

namespace Shader::Optimization {

/// Whether `value` is available at the instruction `use` in `block`: defined before it in that
/// block, or in a block that dominates it (every path from the entry to it passes there).
/// `blocks` are the program's, entry first.
inline bool AvailableAt(const IR::BlockList& blocks, const IR::Inst* value, const IR::Inst* use,
                        const IR::Block* block) {
    for (const IR::Inst& inst : block->Instructions()) {
        if (&inst == use) {
            break;
        }
        if (&inst == value) {
            return true;
        }
    }
    const IR::Block* defining{};
    for (const IR::Block* candidate : blocks) {
        if (candidate == block) {
            continue;
        }
        for (const IR::Inst& inst : candidate->Instructions()) {
            if (&inst == value) {
                defining = candidate;
                break;
            }
        }
        if (defining) {
            break;
        }
    }
    if (!defining) {
        return false;
    }
    // It dominates `block` when `block` cannot be reached from the entry without passing it.
    const IR::Block* const entry{blocks.front()};
    if (entry == defining) {
        return true;
    }
    std::vector<const IR::Block*> stack{entry};
    std::unordered_set<const IR::Block*> seen{entry, defining};
    while (!stack.empty()) {
        const IR::Block* const current{stack.back()};
        stack.pop_back();
        if (current == block) {
            return false;
        }
        for (const IR::Block* const next : current->ImmSuccessors()) {
            if (seen.insert(next).second) {
                stack.push_back(next);
            }
        }
    }
    return true;
}

} // namespace Shader::Optimization
