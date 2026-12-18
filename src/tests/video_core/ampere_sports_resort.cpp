// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <string_view>
#include <vector>
#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"

// Instructions Nintendo Switch Sports Resort's shaders were rejected on, as its log printed them.
namespace {
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;

constexpr Instruction EXIT{{0x0000794d, 0, 0x03800000, 0}};

// The first entry of the Maxwell decoder's table that matches, as Shader::Maxwell::Decode picks it.
std::string_view MaxwellOpcode(u64 word) {
    const auto matches = [word](std::string_view encoding) {
        u64 mask = 0, value = 0, bit = u64{1} << 63;
        for (const char c : encoding) {
            if (c == '0' || c == '1') {
                mask |= bit;
                value |= c == '1' ? bit : 0;
            }
            if (c != ' ') bit >>= 1;
        }
        return (word & mask) == value;
    };
#define INST(name, cute, encode) \
    if (matches(encode)) return #name;
#include "shader_recompiler/frontend/maxwell/maxwell.inc"
#undef INST
    return {};
}

std::vector<u64> Lower(const Instruction& insn) {
    const std::array code{insn, EXIT};
    const auto lowered = LowerToMaxwell(code);
    INFO(lowered.error);
    REQUIRE(lowered);
    for (const u64 word : lowered.instructions) {
        INFO(word);
        REQUIRE(!MaxwellOpcode(word).empty());
    }
    return lowered.instructions;
}

bool Emits(const std::vector<u64>& words, std::string_view opcode) {
    for (const u64 word : words)
        if (MaxwellOpcode(word) == opcode) return true;
    return false;
}
} // Anonymous namespace

TEST_CASE("ISETP.EX lowers to Maxwell ISETPs", "[ampere][sports_resort]") {
    // ISETP.NE.OR.EX: a 64-bit texture handle null check.
    const auto words = Lower({{0xff007c0c, 0x00000005, 0x0bf05100, 0x008fe200}});
    REQUIRE(Emits(words, "ISETP_reg"));
}

TEST_CASE("S2UR SR_VARIABLE_RATE reads a 1x1 fragment", "[ampere][sports_resort]") {
    const auto words = Lower({{0x000479c3, 0x00000000, 0x00008400, 0x000ea200}});
    REQUIRE(!Emits(words, "S2R"));
}

TEST_CASE("IMAD.WIDE.U32 takes an immediate multiplier", "[ampere][sports_resort]") {
    const auto words = Lower({{0x090e7825, 0x00000010, 0x078e000e, 0x000fe400}});
    REQUIRE(Emits(words, "XMAD_imm"));
}

TEST_CASE("TXQ queries the mip count alone", "[ampere][sports_resort]") {
    const auto words = Lower({{0x15157b6f, 0x00800c00, 0x000008ff, 0x000f4200}});
    REQUIRE(Emits(words, "TXQ"));
}

TEST_CASE("TLD.SCR.LL fetches at a given level", "[ampere][sports_resort]") {
    // 2D: TLDS.LL. 2D array: TLD with the level, TLDS having no array form with one.
    REQUIRE(Emits(Lower({{0x02207b66, 0x30001c0b, 0x019e01ff, 0x00114200}}), "TLDS"));
    const auto array = Lower({{0x08087b66, 0xb0000802, 0x059e0f0a, 0x000f4400}});
    REQUIRE(Emits(array, "TLD"));
}

TEST_CASE("TLD4.AOFFI gathers with a texel offset", "[ampere][sports_resort]") {
    REQUIRE(Emits(Lower({{0x20047b63, 0x30800a06, 0x041e1f06, 0x000f4400}}), "TLD4"));
}

TEST_CASE("ATOMS.POPC.INC takes an immediate offset", "[ampere][sports_resort]") {
    REQUIRE(Emits(Lower({{0x0aff7f8c, 0x00000400, 0x0d00003f, 0x0005e200}}), "ATOMS"));
}

TEST_CASE("SULD.P loads a 3D surface", "[ampere][sports_resort]") {
    REQUIRE(Emits(Lower({{0x04087b97, 0xa0000800, 0x001e0100, 0x004f6400}}), "SULD"));
}
