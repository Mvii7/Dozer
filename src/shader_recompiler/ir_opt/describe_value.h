// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <string>

#include <fmt/ranges.h>

#include "common/logging.h"
#include "shader_recompiler/frontend/ir/value.h"

namespace Shader::Optimization {

/// The operations a value is computed from, a limited number deep (diagnostics)
inline void DescribeValue(std::string& text, const IR::Value& value, int depth) {
    static constexpr size_t MAX_LENGTH = 900;
    if (text.size() > MAX_LENGTH) {
        return;
    }
    if (value.IsEmpty()) {
        text += '-';
        return;
    }
    if (value.IsImmediate()) {
        switch (value.Type()) {
        case IR::Type::U1:
            text += value.U1() ? "true" : "false";
            break;
        case IR::Type::U32:
            text += fmt::format("{:#x}", value.U32());
            break;
        case IR::Type::U64:
            text += fmt::format("{:#x}", value.U64());
            break;
        default:
            text += "imm";
            break;
        }
        return;
    }
    const IR::Inst* const inst{value.InstRecursive()};
    text += fmt::format("{}", inst->GetOpcode());
    if (inst->NumArgs() == 0) {
        return;
    }
    if (depth == 0) {
        text += "(..)";
        return;
    }
    text += '(';
    for (size_t arg = 0; arg < inst->NumArgs() && text.size() <= MAX_LENGTH; ++arg) {
        text += arg > 0 ? ", " : "";
        DescribeValue(text, inst->Arg(arg), depth - 1);
    }
    text += ')';
}

/// Logs a global memory access left to the fallback, the first ones with their address
inline void ReportUntrackedStorage(const IR::Inst& inst) {
    static std::atomic<u32> reports{};
    if (reports.fetch_add(1, std::memory_order_relaxed) >= 96) {
        LOG_WARNING(Shader, "Storage buffer failed to track, using global memory fallbacks");
        return;
    }
    std::string address;
    DescribeValue(address, inst.Arg(0), 9);
    LOG_WARNING(Shader,
                "Storage buffer failed to track, using global memory fallbacks: {} at {}",
                inst.GetOpcode(), address);
}

} // namespace Shader::Optimization
