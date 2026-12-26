// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"

namespace {
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;
using Shader::Ampere::ProgramCaptureState;

// The conditional branch of a Donkey Kong Bananza fragment effect shader (@!P1 BRA, 80 instructions
// ahead in the real program; here 3), with the offset field's low nibble as the game encodes it.
Instruction Branch(u32 offset_field) {
    return {{0x00009947, offset_field, 0x03800000, 0x000fea00}};
}

std::array<Instruction, 6> Program(u32 offset_field) {
    return {{
        {{0x00007802, 0, 0x00000f00, 0}}, // MOV
        Branch(offset_field),
        {{0x00007802, 0, 0x00000f00, 0}},
        {{0x00007802, 0, 0x00000f00, 0}},
        {{0x00007802, 0, 0x00000f00, 0}},
        {{0x0000794d, 0, 0x03800000, 0}}, // EXIT
    }};
}

TEST_CASE("Ampere BRA with offset flag 1 is a plain branch", "[video_core][ampere]") {
    // Offset 0x30 (three instructions on from the next one) with flag 1: 0x31, as in the game.
    const auto flagged = Program(0x31);
    const auto plain = Program(0x30);
    const auto lowered_flagged = LowerToMaxwell(flagged);
    const auto lowered_plain = LowerToMaxwell(plain);
    REQUIRE(static_cast<bool>(lowered_flagged));
    REQUIRE(static_cast<bool>(lowered_plain));
    REQUIRE(lowered_flagged.instructions == lowered_plain.instructions);
}

TEST_CASE("Ampere BRA capture takes offset flag 1 as a plain branch", "[video_core][ampere]") {
    ProgramCaptureState capture;
    REQUIRE(capture.Observe(Branch(0x31), 1) == ProgramCaptureState::Result::Continue);
}

TEST_CASE("Ampere BRA takes offset flag 3 (.DIV/.CONV) as a plain branch", "[video_core][ampere]") {
    REQUIRE(static_cast<bool>(LowerToMaxwell(Program(0x33))));
    ProgramCaptureState capture;
    REQUIRE(capture.Observe(Branch(0x33), 1) == ProgramCaptureState::Result::Continue);
}

TEST_CASE("Ampere BRA.DIV (offset flag 2) lowers to nothing", "[video_core][ampere]") {
    // Threads run converged here, so the branch on divergence is never taken.
    const auto lowered = LowerToMaxwell(Program(0x32));
    REQUIRE(static_cast<bool>(lowered));
    auto without = Program(0x30);
    without[1] = {{0x00007802, 0, 0x00000f00, 0}}; // the branch replaced by a MOV
    const auto lowered_without = LowerToMaxwell(without);
    REQUIRE(lowered.instructions.size() + 1 == lowered_without.instructions.size());
    ProgramCaptureState capture;
    REQUIRE(capture.Observe(Branch(0x32), 1) == ProgramCaptureState::Result::Continue);
}

TEST_CASE("Ampere BRA with other offset flags is still rejected", "[video_core][ampere]") {
    // 2 and 3 are the .DIV and .CONV modes (tested below).
    for (const u32 flag : {4U, 8U, 15U}) {
        const auto program = Program(0x30 | flag);
        REQUIRE(!static_cast<bool>(LowerToMaxwell(program)));
        ProgramCaptureState capture;
        REQUIRE(capture.Observe(Branch(0x30 | flag), 1) ==
                ProgramCaptureState::Result::InvalidTarget);
    }
}

TEST_CASE("Ampere BRA without flags is unchanged", "[video_core][ampere]") {
    const auto program = Program(0x30);
    REQUIRE(static_cast<bool>(LowerToMaxwell(program)));
    ProgramCaptureState capture;
    REQUIRE(capture.Observe(Branch(0x30), 1) == ProgramCaptureState::Result::Continue);
}

TEST_CASE("Ampere BRA.CONV always branches and BRA.DIV never does", "[video_core][ampere]") {
    // The Duskbloods: BRA.CONV UR6 over an EXIT, its offset's low bits holding the mode.
    constexpr Instruction CONV{{0x06007947, 0x13, 0x0b800000, 0}};
    constexpr Instruction DIV{{0x00007947, 0x12, 0x03800000, 0}};
    constexpr Instruction EXIT{{0x0000794d, 0, 0x03800000, 0}};
    for (const auto& branch : {CONV, DIV}) {
        ProgramCaptureState capture;
        REQUIRE(capture.Observe(branch, 0) == ProgramCaptureState::Result::Continue);
        const std::array<Instruction, 3> code{branch, EXIT, EXIT};
        const auto lowered = LowerToMaxwell(code);
        REQUIRE(static_cast<bool>(lowered));
        // .CONV emits a branch; .DIV is dropped, leaving the EXIT first.
        REQUIRE((lowered.instructions.front() >> 52 == 0xe24) == (branch.words[1] == 0x13));
    }
}

TEST_CASE("Ampere program with only predicated EXITs ends at its self-branch",
          "[video_core][ampere]") {
    const std::array<Instruction, 5> program{{
        {{0x00007802, 0, 0x00000f00, 0}},          // MOV
        {{0x0000094d, 0, 0x03800000, 0}},          // @P0 EXIT
        {{0x00007947, 0xffffffd0, 0x0383ffff, 0}}, // BRA to the MOV
        {{0x00007947, 0xfffffff0, 0x0383ffff, 0}}, // BRA to itself
        {{0, 0, 0, 0}},                            // past the program's end
    }};
    ProgramCaptureState capture;
    for (u32 index = 0; index < 3; ++index) {
        REQUIRE(capture.Observe(program[index], index) == ProgramCaptureState::Result::Continue);
    }
    REQUIRE(capture.Observe(program[3], 3) == ProgramCaptureState::Result::Complete);
    const auto lowered = LowerToMaxwell(program);
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(lowered.source_size == 4 * sizeof(Instruction));
}
} // namespace
