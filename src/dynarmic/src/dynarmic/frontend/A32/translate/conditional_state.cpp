// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2020 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A32/translate/conditional_state.h"

#include "common/assert.h"
#include "common/common_types.h"

#include "dynarmic/frontend/A32/a32_ir_emitter.h"
#include "dynarmic/frontend/A32/translate/impl/a32_translate_impl.h"
#include "dynarmic/interface/A32/config.h"
#include "dynarmic/ir/cond.h"

namespace Dynarmic::A32 {

bool CondCanContinue(TranslatorVisitor& v) {
    ASSERT(v.cond_state != ConditionalState::Break && "Should never happen.");
    if (v.cond_state == ConditionalState::None)
        return true;

    // Translation only appends, and the block ends at the first write to the CPSR, so only the
    // instructions added since the last call can have one. PreCodeReadHook and PreCodeTranslationHook
    // get the emitter too, and have to keep to that. If the last one checked weren't in the block any
    // more, this would go through the whole block again.
    // TODO: This is more conservative than necessary.
    const auto& instructions = v.ir.block.instructions;
    const IR::Inst* const last_checked = v.last_checked_inst;
    for (auto it = instructions.rbegin(); it != instructions.rend() && &*it != last_checked; ++it) {
        if (WritesToCPSR(it->GetOpcode()))
            return false;
    }
    if (!instructions.empty())
        v.last_checked_inst = &instructions.back();
    return true;
}

bool IsConditionPassed(TranslatorVisitor& v, IR::Cond cond) {
    ASSERT(v.cond_state != ConditionalState::Break && "This should never happen. We requested a break but that wasn't honored.");

    if (cond == IR::Cond::NV) {
        // NV conditional is obsolete
        v.cond_state = ConditionalState::Break;
        v.RaiseException(Exception::UnpredictableInstruction);
        return false;
    }

    if (v.cond_state == ConditionalState::Translating) {
        if (v.ir.block.ConditionFailedLocation() != v.ir.current_location || cond == IR::Cond::AL) {
            v.cond_state = ConditionalState::Trailing;
        } else {
            if (cond == v.ir.block.GetCondition()) {
                v.ir.block.SetConditionFailedLocation(v.ir.current_location.AdvancePC(static_cast<int>(v.current_instruction_size)).AdvanceIT());
                v.ir.block.ConditionFailedCycleCount()++;
                return true;
            }

            // cond has changed, abort
            v.cond_state = ConditionalState::Break;
            v.ir.SetTerm(IR::Term::LinkBlockFast{v.ir.current_location});
            return false;
        }
    }

    if (cond == IR::Cond::AL) {
        // Everything is fine with the world
        return true;
    }

    // non-AL cond

    if (!v.ir.block.instructions.empty()) {
        // We've already emitted instructions. Quit for now, we'll make a new block here later.
        v.cond_state = ConditionalState::Break;
        v.ir.SetTerm(IR::Term::LinkBlockFast{v.ir.current_location});
        return false;
    }

    // We've not emitted instructions yet.
    // We'll emit one instruction, and set the block-entry conditional appropriately.

    v.cond_state = ConditionalState::Translating;
    v.ir.block.SetCondition(cond);
    v.ir.block.SetConditionFailedLocation(v.ir.current_location.AdvancePC(static_cast<int>(v.current_instruction_size)).AdvanceIT());
    v.ir.block.ConditionFailedCycleCount() = v.ir.block.CycleCount() + 1;
    return true;
}

}  // namespace Dynarmic::A32
