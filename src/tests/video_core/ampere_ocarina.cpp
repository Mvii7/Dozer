// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <span>
#include <string_view>
#include <vector>
#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"

// Forms The Legend of Zelda: Ocarina of Time's shaders use.
namespace {
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;
using Shader::Ampere::NativeRegisterCopy;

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

bool Has(const std::vector<u64>& words, u64 value) {
    return std::find(words.begin(), words.end(), value) != words.end();
}

bool Lowers(const Instruction& insn) {
    const std::array code{insn, EXIT};
    return static_cast<bool>(LowerToMaxwell(code));
}
} // Anonymous namespace

TEST_CASE("F2IP packs two rounded bytes", "[ampere][ocarina]") {
    // F2IP.U8.F32.NTZ R9, RZ, R9, RZ, then the same with a register A.
    REQUIRE(Emits(Lower({{0xff097243, 0x00000009, 0x0000c4ff, 0x000fe400}}), "F2I_reg"));
    REQUIRE(Emits(Lower({{0x04097243, 0x00000009, 0x0000c4ff, 0x000fe400}}), "F2I_reg"));
    // C must be RZ.
    REQUIRE_FALSE(Lowers({{0xff097243, 0x00000009, 0x0000c404, 0x000fe400}}));
}

TEST_CASE("TLD4.DC compares against the reference in Rb", "[ampere][ocarina]") {
    const auto words = Lower({{0x180c7b63, 0x30800e1c, 0x001e4f0e, 0x000f4200}});
    // MOV R251, R25 (y) and MOV R246, R28 (reference, the gather's meta register).
    REQUIRE(Has(words, 0x5c98000000070000ULL | 251 | (u64{15} << 39) | (u64{25} << 20)));
    REQUIRE(Has(words, 0x5c98000000070000ULL | 246 | (u64{15} << 39) | (u64{28} << 20)));
    REQUIRE(std::any_of(words.begin(), words.end(), [](u64 word) {
        return MaxwellOpcode(word) == "TLD4" && ((word >> 50) & 1) && ((word >> 20) & 0xff) == 246;
    }));
    // Not with AOFFI or F16.
    REQUIRE_FALSE(Lowers({{0x180c7b63, 0x30800e1c, 0x001e5f0e, 0x000f4200}}));
    REQUIRE_FALSE(Lowers({{0x180c7b63, 0x30800e1c, 0x001ecf0e, 0x000f4200}}));
}

TEST_CASE("TLD4.PTP.F16 packs its results", "[ampere][ocarina]") {
    const auto words = Lower({{0x040a9b63, 0x33800408, 0x041e2f08, 0x100fc200}});
    REQUIRE(Emits(words, "TLD4"));
    REQUIRE(Emits(words, "F2F_reg"));
}

TEST_CASE("USEL takes a uniform guard", "[ampere][ocarina]") {
    for (const u32 guard : {0x15154887U, 0x15150887U}) { // @UP4, and @UP0 as the condition
        const u32 slot = 6 - ((guard >> 12) & 7);
        const auto words = Lower({{guard, 0x00000020, 0x08000000, 0x000fc800}});
        REQUIRE(std::any_of(words.begin(), words.end(), [slot](u64 word) {
            return MaxwellOpcode(word) == "SEL_reg" && ((word >> 16) & 0xf) == slot;
        }));
    }
}

TEST_CASE("SHF.R.U64 keeps the low word", "[ampere][ocarina]") {
    // SHF.R.U64 R20, R20, R43, R24.
    REQUIRE(Emits(Lower({{0x09147219, 0x0000002b, 0x00001218, 0x004fc400}}), "SHR_reg"));
    // USHF.R.U64 UR10, UR6, 0x18, UR7.
    REQUIRE(Emits(Lower({{0x060a7899, 0x00000018, 0x08001207, 0x002fe400}}), "SHF_r_imm"));
    REQUIRE_FALSE(Lowers({{0x060a7899, 0x00000021, 0x08001207, 0x002fe400}}));
}

TEST_CASE("ISBEWR data in a reserved register is shadowed", "[ampere][ocarina]") {
    // The data is R240, which the lowering uses for uniform state.
    const std::array code{Instruction{{0xc5007927, 0x000780f0, 0x0000f800, 0x000fe200}}, EXIT};
    const auto lowered = LowerToMaxwell(code);
    INFO(lowered.error);
    REQUIRE(lowered);
    REQUIRE(std::any_of(lowered.instructions.begin(), lowered.instructions.end(), [](u64 word) {
        for (u32 reg = 0; reg < 216; ++reg)
            if (word == NativeRegisterCopy(0, reg, 1, 240)) return true;
        return false;
    }));
}

TEST_CASE("RED.F32 adds through a uniform address", "[ampere][ocarina]") {
    const auto words = Lower({{0xff00798e, 0x00000001, 0x0c10e704, 0x000fe800}});
    REQUIRE(std::any_of(words.begin(), words.end(), [](u64 word) {
        return MaxwellOpcode(word) == "RED" && ((word >> 20) & 7) == 3;
    }));
    // The other operations have no float form.
    REQUIRE_FALSE(Lowers({{0xff00798e, 0x00000001, 0x0c90e704, 0x000fe800}}));
}

TEST_CASE("TLD4 gathers from ARRAY_2D", "[ampere][ocarina]") {
    // (layer, x) in Ra, Ra+1 and y in Rb, handed over as layer, x, y.
    const auto words = Lower({{0x0a207b63, 0xb0801025, 0x001e0f1a, 0x00034200}});
    REQUIRE(Has(words, 0x5c98000000070000ULL | 250 | (u64{15} << 39) | (u64{10} << 20)));
    REQUIRE(Has(words, 0x5c98000000070000ULL | 251 | (u64{15} << 39) | (u64{11} << 20)));
    REQUIRE(Has(words, 0x5c98000000070000ULL | 252 | (u64{15} << 39) | (u64{37} << 20)));
    REQUIRE(std::any_of(words.begin(), words.end(), [](u64 word) {
        return MaxwellOpcode(word) == "TLD4" && ((word >> 28) & 7) == 3;
    }));
    // Not with AOFFI or a reference.
    REQUIRE_FALSE(Lowers({{0x0a207b63, 0xb0801025, 0x001e1f1a, 0x00034200}}));
    REQUIRE_FALSE(Lowers({{0x0a207b63, 0xb0801025, 0x001e4f1a, 0x00034200}}));
}

TEST_CASE("UBREV reads the higher uniform registers", "[ampere][ocarina]") {
    // UBREV UR4, UR20 and UBREV UR13, UR25, as a bit-reversing SHL.
    constexpr u64 brev = 0x3828000000070000ULL | (u64{1} << 39) | (u64{1} << 40);
    REQUIRE(Has(Lower({{0x000472be, 0x00000014, 0x08000000, 0x000fc400}}),
                brev | 220 | (u64{236} << 8)));
    REQUIRE(Has(Lower({{0x000d72be, 0x00000019, 0x08000000, 0x000fc400}}),
                brev | 229 | (u64{243} << 8)));
}

TEST_CASE("UFLO reads the higher uniform registers", "[ampere][ocarina]") {
    // UFLO.U32.SH UR21, UR21
    REQUIRE(Has(Lower({{0x001572bd, 0x00000015, 0x080e0400, 0x000fe400}}),
                0x5c30000000070000ULL | 237 | (u64{237} << 20) | (u64{1} << 41)));
}

TEST_CASE("UISETP takes a uniform guard", "[ampere][ocarina]") {
    // @UP1 UISETP.GT.U32.AND UP4, UPT, UR13, 0x1f, UPT
    const auto words = Lower({{0x0d00188c, 0x0000001f, 0x0bf84070, 0x000fe400}});
    // The immediate is loaded whatever the guest's P1 holds.
    REQUIRE(Has(words, 0x010000000007f000ULL | 252 | (u64{0x1f} << 20)));
    // UP1 and the old UP4 are loaded into P5 and P2.
    REQUIRE(Has(words, 0x38f0000000070000ULL | (u64{239} << 8) | (u64{0x24} << 20)));
    REQUIRE(Has(words, 0x5b60000000050000ULL | 7 | (u64{2} << 3) | (u64{229} << 8) |
                           (u64{252} << 20) | (u64{7} << 39) | (u64{4} << 49)));
}
