// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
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

TEST_CASE("Ampere array texel fetch with a level claims no descriptor buffer", "[video_core][ampere]") {
    // TLD.LZ from buffer 8, and a 2D array TLD.LL whose descriptor sits in buffer 9.
    const Instruction bound{{0x0c037b66, 0x3200020d, 0x049e01ff, 0x000f4200}};
    const Instruction array_level{{0x02127b66, 0xb2400006, 0x019e070f, 0x000fc200}};
    for (const auto& code : {std::array<Instruction, 3>{bound, array_level, EXIT},
                             std::array<Instruction, 3>{array_level, bound, EXIT}}) {
        const auto lowered = LowerToMaxwell(code);
        REQUIRE(static_cast<bool>(lowered));
        REQUIRE(lowered.required_texture_buffer == 8);
        // TLD (b) with a level (bit 55)
        REQUIRE(std::ranges::count_if(lowered.instructions, [](u64 word) {
                    return (word >> 55) == (0xdd8U >> 3);
                }) == 1);
    }
}

TEST_CASE("Ampere texel fetch with a texel offset lowers to TLDS", "[video_core][ampere]") {
    const auto words = Lower({{0x06087b66, 0x30c0040b, 0x009e12ff, 0x000fc200}});
    REQUIRE(words.size() == 1);
    REQUIRE((words[0] >> 56) == 0xda);
}

TEST_CASE("Ampere in-game shader instructions of The Duskbloods lower", "[video_core][ampere]") {
    // One of each rejected form from the in-game logs: IMAD.WIDE with a uniform multiplier and a
    // constant buffer addend (0x625), IMAD.WIDE/HI immediate (0x825, 0x827), IMAD.HI constant
    // buffer (0xa27), IMAD with a negated constant buffer addend (0x624), IADD3 with negated or
    // carried constant buffer sources (0xa10), IMNMX with a negative immediate (0x817), LEA with a
    // constant buffer and carry (0xa11) or a high effective address (0x211), TLD4.B (0x364) and
    // TLD.SCR.LZ with a uniform handle (0xf66).
    constexpr std::array<Instruction, 31> cases{{
        {{0x00007625, 0x01000000, 0x078e0001, 0x004fcc00}},
        {{0x192a7625, 0x01c00200, 0x078e022a, 0x002fe200}},
        {{0x16007825, 0x00000020, 0x078e0000, 0x004fca00}},
        {{0x05067827, 0x66666667, 0x078e02ff, 0x000fe200}},
        {{0x02040a27, 0x0000b300, 0x078e00ff, 0x000fe200}},
        {{0xff097624, 0x80c03c00, 0x078e02ff, 0x040fc200}},
        {{0x0a067a10, 0x01012e00, 0x03ffe4ff, 0x000fe400}},
        {{0x95052a10, 0x00005b00, 0x007fe4ff, 0x000fe200}},
        {{0x00027817, 0xffffffc0, 0x07800200, 0x040fe200}},
        {{0x09058a11, 0x00005900, 0x018f0eff, 0x000fe400}},
        {{0x00027211, 0x00000002, 0x000f2c01, 0x000fe200}},
        {{0x08087364, 0x3800000a, 0x041e0f04, 0x000f4200}},
        {{0x04087f66, 0x30000405, 0x089e0705, 0x001f4200}},
        // Second round: IDP.2A (0x226), local spills (0x387, 0x983), shared atomics (0x38c),
        // SHF.HI (0x819), IMAD with an immediate one (0x824), a global store with a uniform
        // address (0x986), BAR.SYNC.DEFER_BLOCKING (0xb1d), TLD.SCR with a uniform handle (0xf6c)
        // and LDGSTS (0xfae).
        {{0x3f367226, 0x00000036, 0x000010ff, 0x000fe400}},
        {{0xff007387, 0x00006020, 0x00100c00, 0x000fe800}},
        {{0xff387983, 0x00000000, 0x00100800, 0x000ee600}},
        {{0x18ffc38c, 0x00000001, 0x03000000, 0x0011e200}},
        {{0x03017819, 0x00000004, 0x00010202, 0x000fe400}},
        {{0x924b7824, 0x00000001, 0x000e0603, 0x000fc600}},
        {{0x02007986, 0x00000005, 0x0c101904, 0x000fe200}},
        {{0x00007b1d, 0x00000000, 0x00010000, 0x000fe200}},
        {{0x0c1d7f6c, 0x20000a00, 0x081e01ff, 0x000f4200}},
        {{0x020d7fae, 0x00000000, 0x0e101c48, 0x0003e200}},
        {{0x0100720c, 0x000000ff, 0x03f06100, 0x000fda00}}, // ISETP.EX
        {{0x03037809, 0x3f800000, 0x03820000, 0x000fe200}}, // FMNMX
        {{0x7960783b, 0x00508005, 0x08000200, 0x000fe800}}, // LDSM with a uniform offset
        {{0x08087831, 0x3c003c00, 0x0100800b, 0x001fc400}}, // HFMA2
        {{0x010773c4, 0x00000000, 0x00004000, 0x000ea200}}, // REDUX
        {{0x040573c4, 0x00000000, 0x00010000, 0x000ea200}},
        {{0xff032224, 0x000000ff, 0x018e0603, 0x000fca00}}, // IMAD.X with bit 73
        {{0x00077589, 0x08001f05, 0x000e0000, 0x000e2200}}, // SHFL.DOWN
    }};
    for (const Instruction& insn : cases) {
        const std::array<Instruction, 2> code{insn, EXIT};
        REQUIRE(static_cast<bool>(LowerToMaxwell(code)));
    }
}

TEST_CASE("Ampere unpredicated R2UR moves the broadcast lane", "[video_core][ampere]") {
    // R2UR UR4, R6 of The Duskbloods' bloom blur: a select keeping UR4's old value made the
    // texture handle tracking follow that value to the wrong load.
    const auto words = Lower({{0x060473c2, 0x00000000, 0x000e0000, 0x000e2200}});
    REQUIRE(std::none_of(words.begin(), words.end(), [](u64 word) { return (word >> 52) == 0x5ca; }));
    REQUIRE(std::any_of(words.begin(), words.end(), [](u64 word) {
        return (word >> 52) == 0x5c9 && (word & 0xff) == 216 + 4;
    }));
}

TEST_CASE("Ampere I2F of an immediate lowers to a constant", "[video_core][ampere]") {
    // I2F.U32 R7, 0x20 (round up), from The Duskbloods' compute programs: 32.0f.
    const auto words = Lower({{0x00077906, 0x00000020, 0x00209000, 0x000e2200}});
    REQUIRE(words.size() == 1);
    REQUIRE((words[0] & 0xff) == 7);
    REQUIRE(((words[0] >> 20) & 0xffffffffULL) == 0x42000000);
}

TEST_CASE("Ampere patch attribute access lowers in tessellation stages only", "[video_core][ampere]") {
    using Shader::Ampere::TessellationStage;
    // ALD.P.O R4, a[0x10] (control stage patch output read) and ALD.P R4, a[0x10] (patch input).
    const Instruction output_read{{0xff047321, 0x000010ff, 0x00009000, 0}};
    const Instruction input_read{{0xff047321, 0x000010ff, 0x00001000, 0}};
    const auto lower = [](const Instruction& insn, TessellationStage stage) {
        const std::array<Instruction, 2> code{insn, EXIT};
        return LowerToMaxwell(code, stage);
    };
    REQUIRE(!static_cast<bool>(lower(output_read, TessellationStage::None)));
    REQUIRE(!static_cast<bool>(lower(output_read, TessellationStage::Evaluation)));
    REQUIRE(!static_cast<bool>(lower(input_read, TessellationStage::Control)));
    const auto control = lower(output_read, TessellationStage::Control);
    REQUIRE(static_cast<bool>(control));
    REQUIRE((control.instructions[0] >> 51) == (0xefd8U >> 3));
    REQUIRE(((control.instructions[0] >> 31) & 3) == 3); // patch and output
    const auto evaluation = lower(input_read, TessellationStage::Evaluation);
    REQUIRE(static_cast<bool>(evaluation));
    REQUIRE(((evaluation.instructions[0] >> 31) & 3) == 1);
}

TEST_CASE("Ampere packed half comparison lowers to HSET2", "[video_core][ampere]") {
    const auto words = Lower({{0x10157433, 0x7c007c00, 0x0380a200, 0x000fe200}});
    REQUIRE(std::any_of(words.begin(), words.end(),
                        [](u64 word) { return (word >> 51) == (0x5d18U >> 3); }));
}

TEST_CASE("Ampere registers above the uniform bank are shadowed", "[video_core][ampere]") {
    // S2UR UR4, SR_CTAID.X puts the uniform bank in R216 and up; MOV R216, c[0x0][0x19c] then
    // runs on a borrowed low register, its value kept in the second register bank.
    const std::array<Instruction, 3> code{{
        {{0x000479c3, 0, 0x00002100, 0}},
        {{0x00d87a02, 0x00006700, 0x00000f00, 0x000fc800}},
        EXIT,
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    const auto is_bank_copy = [](u64 word) {
        return (word >> 48) == 0x5c98 && ((word >> 44) & 15) == 10 && ((word >> 39) & 15) == 0;
    };
    REQUIRE(std::count_if(lowered.instructions.begin(), lowered.instructions.end(), is_bank_copy) == 16);
}

TEST_CASE("Ampere LDG with a memory descriptor loads from the register address alone",
          "[video_core][ampere]") {
    // LDG.E R2, desc[UR4][R2.64]: UR4 holds c[0x0][0x118], a cache policy descriptor, not an
    // offset to add to the address.
    const auto words = Lower({{0x02027981, 0x00000004, 0x0c1e1900, 0x000ea200}});
    REQUIRE(words.size() == 1);
    REQUIRE((words[0] >> 52) == 0xeed);       // LDG
    REQUIRE(((words[0] >> 8) & 0xff) == 2);   // from R2:R3
}
