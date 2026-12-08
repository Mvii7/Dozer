// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <vector>
#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"

namespace {
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;

constexpr Instruction EXIT{{0x0000794d, 0, 0x03800000, 0}};

// Lowers one instruction and returns the Maxwell words before the EXIT.
std::vector<u64> Lower(const Instruction& insn) {
    const std::array<Instruction, 2> code{insn, EXIT};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(lowered.instructions.size() >= 2);
    return {lowered.instructions.begin(), lowered.instructions.end() - 1};
}
} // namespace

TEST_CASE("Ampere LEA with a carry out lowers to ISCADD and ISETP", "[video_core][ampere]") {
    // LEA P0, Rd, Ra, Rb, 2: the low half of a 64-bit address from The Duskbloods' vertex shaders.
    const auto words = Lower({{0x03027211, 0x00000000, 0x078010ff, 0x004fc800}});
    REQUIRE(words.size() == 3);
    REQUIRE((words[0] >> 52) == 0x5c1); // ISCADD into R250
    REQUIRE((words[1] >> 52) == 0x5b6); // ISETP: the carry is sum < Rb
    REQUIRE((words[2] >> 52) == 0x5c9); // MOV Rd, R250
}

TEST_CASE("Ampere bindless formatted surface store lowers to SUST", "[video_core][ampere]") {
    const auto words = Lower({{0x0000799c, 0x6000000c, 0x00100f04, 0x004fe200}});
    REQUIRE(words.size() == 1);
    REQUIRE((words[0] >> 52) == 0xeb2);
}

TEST_CASE("Ampere uniform immediate high-word shift lowers to MOV32I and SHL", "[video_core][ampere]") {
    const auto words = Lower({{0x3f057499, 0xffffffff, 0x08010604, 0x000fe200}});
    REQUIRE(words.size() == 2);
    REQUIRE((words[1] >> 52) == 0x5c4);
}

TEST_CASE("Ampere texel fetch from a second descriptor buffer lowers to a bindless TLD", "[video_core][ampere]") {
    // Two TLD.LZ fetches whose descriptors sit in buffers 8 and 9: the second can't share the
    // program's descriptor buffer, so it loads its handle and fetches through TLD (b).
    const std::array<Instruction, 3> code{{
        {{0x0c037b66, 0x3200020d, 0x049e01ff, 0x000f4200}},
        {{0x03127b66, 0x32400006, 0x049e070f, 0x000fc200}},
        EXIT,
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(lowered.required_texture_buffer == 8);
    // TLDS for the first fetch; the second is its copies, an LDC of the handle, a TLD (b) and
    // the result copies.
    REQUIRE((lowered.instructions[0] >> 56) == 0xda);
    bool bindless = false;
    for (const u64 word : lowered.instructions) bindless |= (word >> 56) == 0xdd;
    REQUIRE(bindless);
}

TEST_CASE("Ampere texel fetch with a texel offset lowers to TLDS", "[video_core][ampere]") {
    const auto words = Lower({{0x06087b66, 0x30c0040b, 0x009e12ff, 0x000fc200}});
    REQUIRE(words.size() == 1);
    REQUIRE((words[0] >> 56) == 0xda);
}
