// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <span>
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

namespace {
u32 Field(u64 word, u32 offset, u32 count) {
    return static_cast<u32>((word >> offset) & ((u64{1} << count) - 1));
}

bool Compare(u32 op, u32 a, u32 b, bool is_signed) {
    const s64 x = is_signed ? s64{static_cast<s32>(a)} : s64{a};
    const s64 y = is_signed ? s64{static_cast<s32>(b)} : s64{b};
    switch (op) {
    case 1: return x < y;
    case 2: return x == y;
    case 3: return x <= y;
    case 4: return x > y;
    case 5: return x != y;
    case 6: return x >= y;
    default: return op == 7;
    }
}

bool Combine(u32 op, bool a, bool b) {
    return op == 0 ? a && b : op == 1 ? a || b : a != b;
}

// The lowered ISETP.EX, run with the semantics the Maxwell translator gives ISETP_reg, PSETP,
// P2R and R2P (integer_set_predicate.cpp, predicate_set_predicate.cpp, move_*_predicate*.cpp).
struct PredicateMachine {
    std::array<u32, 256> regs{};
    std::array<bool, 7> preds{};

    bool Pred(u32 index, bool negate) const {
        return (index == 7 || preds[index]) != negate;
    }
    void SetPred(u32 index, bool value) {
        if (index != 7) preds[index] = value;
    }
    u32 Reg(u32 index) const {
        return index == 255 ? 0 : regs[index];
    }

    void Run(const std::vector<u64>& words) {
        for (const u64 word : words) {
            REQUIRE(Field(word, 16, 4) == 7);
            const auto opcode = MaxwellOpcode(word);
            if (opcode == "P2R_imm") {
                u32 value = 0;
                for (u32 i = 0; i < 7; ++i)
                    if ((Field(word, 20, 19) >> i) & 1 && preds[i]) value |= 1U << i;
                regs[Field(word, 0, 8)] = value;
            } else if (opcode == "R2P_imm") {
                for (u32 i = 0; i < 7; ++i)
                    if ((Field(word, 20, 19) >> i) & 1) preds[i] = (Reg(Field(word, 8, 8)) >> i) & 1;
            } else if (opcode == "ISETP_reg") {
                const bool result = Compare(Field(word, 49, 3), Reg(Field(word, 8, 8)),
                                            Reg(Field(word, 20, 8)), Field(word, 48, 1));
                const bool input = Pred(Field(word, 39, 3), Field(word, 42, 1));
                SetPred(Field(word, 3, 3), Combine(Field(word, 45, 2), result, input));
                SetPred(Field(word, 0, 3), Combine(Field(word, 45, 2), !result, input));
            } else if (opcode == "PSETP") {
                const bool a = Pred(Field(word, 12, 3), Field(word, 15, 1));
                const bool b = Pred(Field(word, 29, 3), Field(word, 32, 1));
                const bool c = Pred(Field(word, 39, 3), Field(word, 42, 1));
                SetPred(Field(word, 3, 3), Combine(Field(word, 45, 2), Combine(Field(word, 24, 2), a, b), c));
                SetPred(Field(word, 0, 3), Combine(Field(word, 45, 2), Combine(Field(word, 24, 2), !a, b), c));
            } else if (opcode != "EXIT") {
                FAIL("unexpected Maxwell instruction " << opcode);
            }
        }
    }
};
} // Anonymous namespace

TEST_CASE("ISETP.EX matches a 64-bit compare", "[ampere][sports_resort]") {
    // A 64-bit a < b is (high a < high b) OR (high a == high b AND low a < low b): the low words'
    // result is the input predicate (68-71), then the instruction's combine (74-75) with its
    // accumulator (87-90) as for any ISETP.
    constexpr std::array<u32, 7> values{0, 1, 2, 0x7fffffff, 0x80000000, 0xfffffffe, 0xffffffff};
    constexpr u32 ra = 10, rb = 20, destination = 1;
    for (u32 compare = 1; compare <= 6; ++compare) {
        for (u32 is_signed = 0; is_signed < 2; ++is_signed) {
            for (u32 combine = 0; combine < 3; ++combine) {
                for (const u32 low : {0U, 3U, 7U, 11U}) {
                    for (const u32 accumulator : {7U, 2U, 10U}) {
                        for (const u32 second : {7U, 4U}) {
                            const Instruction insn{{0x20c | (7U << 12) | (ra << 24), rb,
                                (1U << 8) | (is_signed << 9) | (combine << 10) | (compare << 12) |
                                    (low << 4) | (destination << 17) | (second << 20) |
                                    (accumulator << 23),
                                0}};
                            const auto words = Lower(insn);
                            for (u32 state = 0; state < 128; state += 37) {
                                for (const u32 a : values) {
                                    for (const u32 b : values) {
                                        PredicateMachine machine;
                                        for (u32 i = 0; i < 7; ++i) machine.preds[i] = (state >> i) & 1;
                                        machine.regs[ra] = a;
                                        machine.regs[rb] = b;
                                        const PredicateMachine before = machine;
                                        machine.Run(words);
                                        const bool low_result = before.Pred(low & 7, low >> 3);
                                        bool high;
                                        if (compare == 2) high = a == b && low_result;
                                        else if (compare == 5) high = a != b || low_result;
                                        else high = Compare(compare <= 3 ? 1 : 4, a, b, is_signed) ||
                                                    (a == b && low_result);
                                        const bool input = before.Pred(accumulator & 7, accumulator >> 3);
                                        auto want = before.preds;
                                        if (second != 7) want[second] = Combine(combine, !high, input);
                                        want[destination] = Combine(combine, high, input);
                                        INFO("compare " << compare << " a " << a << " b " << b);
                                        REQUIRE(machine.preds == want);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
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
    // 2D: TLDS.LL. 2D array: TLD with the level, TLDS having no array form with one: bound to the
    // descriptor buffer, or with the handle loaded from it.
    REQUIRE(Emits(Lower({{0x02207b66, 0x30001c0b, 0x019e01ff, 0x00114200}}), "TLDS"));
    const auto array = Lower({{0x08087b66, 0xb0000802, 0x059e0f0a, 0x000f4400}});
    REQUIRE((Emits(array, "TLD") || Emits(array, "TLD_b")));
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

TEST_CASE("UPRMT lowers as PRMT on the mapped uniform registers", "[ampere][sports_resort]") {
    const auto words = Lower({{0x04057896, 0x00007772, 0x0800003f, 0x004fe200}});
    REQUIRE(Emits(words, "BFI_imm"));
}

TEST_CASE("TLD.SCR.LZ.AOFFI fetches with a texel offset", "[ampere][sports_resort]") {
    REQUIRE(Emits(Lower({{0x00027b66, 0x30800a03, 0x009e1f00, 0x001f4200}}), "TLDS"));
    REQUIRE(Emits(Lower({{0x02047b66, 0x30800a04, 0x009e1f02, 0x001f4200}}), "TLDS"));
}

namespace {
size_t CountOpcode(std::span<const Instruction> code, std::string_view opcode) {
    const auto lowered = LowerToMaxwell(code);
    INFO(lowered.error);
    REQUIRE(lowered);
    size_t count = 0;
    for (const u64 word : lowered.instructions)
        count += MaxwellOpcode(word) == opcode;
    return count;
}
} // Anonymous namespace

TEST_CASE("A jump table clamp stays IMNMX with instructions between", "[ampere][sports_resort]") {
    // UISETP.LT.U32 UP0, UPT, UR4, 5 ... USEL UR4, UR4, 5, UP0
    constexpr Instruction uisetp{{0x0400788c, 5, 0x0bf01070, 0}};
    constexpr Instruction usel{{0x04047887, 5, 0x08000000, 0}};
    constexpr Instruction mov{{0x00027202, 3, 0x00000f00, 0}};
    constexpr Instruction umov{{0x00047882, 7, 0x00000000, 0}};
    REQUIRE(CountOpcode(std::array{uisetp, usel, EXIT}, "IMNMX_imm") == 1);
    REQUIRE(CountOpcode(std::array{uisetp, mov, mov, usel, EXIT}, "IMNMX_imm") == 1);
    // A uniform write between may change UR4, so the select is kept.
    REQUIRE(CountOpcode(std::array{uisetp, umov, usel, EXIT}, "IMNMX_imm") == 0);
}

TEST_CASE("Unpredicated R2UR moves the broadcast lane", "[ampere][sports_resort]") {
    const auto words = Lower({{0x040473c2, 0, 0x000e0000, 0}});
    REQUIRE(!Emits(words, "SEL_reg"));
    REQUIRE(Emits(words, "MOV_reg"));
}

TEST_CASE("UIMAD.WIDE.U32 takes an immediate multiplier", "[ampere][sports_resort]") {
    // UIMAD.WIDE.U32 UR4, UR4, 0xcccccccd, URZ: the high word divides by 5.
    const auto words = Lower({{0x040478a5, 0xcccccccd, 0x0f8e003f, 0x000fc800}});
    REQUIRE(Emits(words, "XMAD_imm"));
}

TEST_CASE("LDC.64.IS loads from a segmented constant buffer address", "[ampere][sports_resort]") {
    const auto words = Lower({{0x0a0a7b82, 0x00000000, 0x00008a00, 0x000e2200}});
    bool segmented = false;
    for (const u64 word : words)
        segmented |= MaxwellOpcode(word) == "LDC" && Field(word, 44, 2) == 2 && Field(word, 48, 3) == 5;
    REQUIRE(segmented);
}

TEST_CASE("STL.128 through a register address lowers to Maxwell STL", "[ampere][sports_resort]") {
    // STL.128 [R50], R56 (Switch Sports Resort skateboarding vertex shader)
    const auto words = Lower({{0x32007387, 0x00000038, 0x00100c00, 0x0087e400}});
    // As four 32-bit stores of R56-R59.
    u32 stores = 0;
    for (const u64 word : words)
        stores += MaxwellOpcode(word) == "STL" && Field(word, 0, 8) == 56 + stores &&
                  Field(word, 8, 8) == 50 && Field(word, 48, 3) == 4 && Field(word, 20, 24) == 4 * stores;
    REQUIRE(stores == 4);
    // A 128-bit store from a register that is not a multiple of four stays refused.
    const std::array misaligned{Instruction{0x32007387, 0x00000039, 0x00100c00, 0x0087e400}, EXIT};
    REQUIRE(!LowerToMaxwell(misaligned));
}

// Kirby and the Forgotten Land.
TEST_CASE("S2UR reads the W scale factor", "[ampere][kirby]") {
    REQUIRE(Emits(Lower({{0x000479c3, 0x00000000, 0x00001e00, 0x000e2200}}), "S2R"));
}

TEST_CASE("FSETP compares with a uniform register", "[ampere][kirby]") {
    REQUIRE(Emits(Lower({{0x00007c0b, 0x80000008, 0x0bf34000, 0x000fda00}}), "FSETP_reg"));
}

TEST_CASE("USHF.L.U32.HI shifts an immediate by a uniform register", "[ampere][kirby]") {
    REQUIRE(Emits(Lower({{0x3f057499, 0x00000001, 0x08010e05, 0x000fe400}}), "SHL_reg"));
}
