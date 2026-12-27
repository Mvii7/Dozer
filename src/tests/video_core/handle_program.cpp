// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <map>
#include <utility>
#include <vector>
#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/shader_info.h"

namespace {
using Shader::EvaluateHandleProgram;
using Op = Shader::HandleOp;

constexpr u32 W(Op op) {
    return static_cast<u32>(op);
}

struct Memory {
    std::map<std::pair<u32, u32>, u32> cbuf;
    std::map<std::pair<u32, u32>, u32> storage;
    std::vector<std::pair<u32, u32>> storage_reads;

    std::optional<u32> Run(const std::vector<u32>& code) {
        return EvaluateHandleProgram(
            code, [&](u32 index, u32 offset) { return cbuf[{index, offset}]; },
            [&](u32 binding, u32 offset) {
                storage_reads.emplace_back(binding, offset);
                return storage[{binding, offset}];
            });
    }
};
} // Anonymous namespace

TEST_CASE("A handle program reads a table entry its constant buffer word indexes",
          "[video_core][handle_program]") {
    // handle = storage0[(cbuf3[0x40] << 3) + 4], a per-object table entry's second word.
    Memory memory;
    memory.cbuf[{3, 0x40}] = 5;
    memory.storage[{0, 5 * 8 + 4}] = 0x00700123;
    const std::vector<u32> code{W(Op::Cbuf),      3, 0x40, W(Op::Immediate), 3, W(Op::Shl),
                                W(Op::Immediate), 4,       W(Op::Add),       W(Op::Storage), 0};
    REQUIRE(memory.Run(code) == 0x00700123U);
    REQUIRE(memory.storage_reads == std::vector<std::pair<u32, u32>>{{0, 44}});
}

TEST_CASE("A handle program extracts a full-width bitfield", "[video_core][handle_program]") {
    // BitFieldUExtract(base, offset, count) as the texture pass emits it:
    // (base >> offset) & ((1 << count) - 1), with a shift by 32 giving the all-ones mask.
    const auto extract = [](u32 base, u32 offset, u32 count) {
        Memory memory;
        return memory.Run({W(Op::Immediate), base, W(Op::Immediate), offset, W(Op::Shr),
                           W(Op::Immediate), 1, W(Op::Immediate), count, W(Op::Shl),
                           W(Op::Immediate), 1, W(Op::Sub), W(Op::And)});
    };
    REQUIRE(extract(0xdeadbeef, 0, 32) == 0xdeadbeefU);
    REQUIRE(extract(0xdeadbeef, 8, 12) == 0xdbeU);
    REQUIRE(extract(0xdeadbeef, 20, 12) == 0xdeaU);
}

TEST_CASE("A handle program keeps shared values and selects", "[video_core][handle_program]") {
    Memory memory;
    memory.cbuf[{1, 0}] = 7;
    // slot0 = cbuf1[0]; (slot0 < 8) ? slot0 + 1 : 0
    const std::vector<u32> code{W(Op::Cbuf),      1, 0,          W(Op::Tee),  0,
                                W(Op::Immediate), 8, W(Op::ULt), W(Op::Load), 0,
                                W(Op::Immediate), 1, W(Op::Add), W(Op::Immediate),
                                0,                W(Op::Select)};
    REQUIRE(memory.Run(code) == 8U);
    memory.cbuf[{1, 0}] = 9;
    REQUIRE(memory.Run(code) == 0U);
}

TEST_CASE("A malformed handle program gives nothing", "[video_core][handle_program]") {
    Memory memory;
    REQUIRE(!memory.Run({}));
    REQUIRE(!memory.Run({W(Op::Immediate), 1, W(Op::Immediate), 2}));
    REQUIRE(!memory.Run({0xffff}));
}

TEST_CASE("A handle table program reads the entry of each array element",
          "[video_core][handle_program]") {
    // handle = storage1[element * 96 + 0x10], the shadow map in a light's table entry.
    const std::vector<u32> code{W(Op::Index),     W(Op::Immediate), 96, W(Op::Mul),
                                W(Op::Immediate), 0x10,             W(Op::Add), W(Op::Storage), 1};
    const auto handle = [&](u32 element) {
        return EvaluateHandleProgram(
            code, [](u32, u32) { return 0U; },
            [](u32 binding, u32 offset) { return binding == 1 ? offset : 0U; }, element);
    };
    REQUIRE(handle(0) == 0x10U);
    REQUIRE(handle(5) == 5U * 96 + 0x10);
}
