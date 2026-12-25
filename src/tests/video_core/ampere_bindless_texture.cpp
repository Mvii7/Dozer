// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstdlib>
#include <string_view>
#include <vector>
#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"

namespace {
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;

constexpr Instruction EXIT{{0x0000794d, 0, 0x03800000, 0}};

// SULD and ATOMS are rejected by default; the tests lower them.
[[maybe_unused]] const bool lowers_all = [] {
#ifdef _WIN32
    _putenv_s("EDEN_NX2_AMPERE_REJECT", "");
#else
    setenv("EDEN_NX2_AMPERE_REJECT", "", 1);
#endif
    return true;
}();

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

auto Lower(const Instruction& instruction) {
    const std::array code{instruction, EXIT};
    return LowerToMaxwell(code);
}

bool Contains(const std::vector<u64>& words, std::string_view opcode) {
    for (const u64 word : words) {
        if (MaxwellOpcode(word) == opcode) return true;
    }
    return false;
}
} // Anonymous namespace

// Instructions from an Orbitals log, which skipped the draws and dispatches using them.
TEST_CASE("Ampere: a bindless 2D sample lowers to TEX.B", "[video_core]") {
    const auto lowered = Lower({{0x03047f60, 0x30000402, 0x0c1e0f06, 0x10014200}});
    REQUIRE(lowered);
    REQUIRE(Contains(lowered.instructions, "TEX_b"));
    REQUIRE(lowered.required_texture_buffer == ~0U);
}

TEST_CASE("Ampere: a bindless sample with offsets lowers to TEX.B", "[video_core]") {
    const auto lowered = Lower({{0x0a067f60, 0x30000409, 0x0d1e02ff, 0x10014600}});
    REQUIRE(lowered);
    REQUIRE(Contains(lowered.instructions, "TEX_b"));
}

TEST_CASE("Ampere: a TEX.B with its handle in a register lowers", "[video_core]") {
    const auto lowered = Lower({{0x04060361, 0x38000006, 0x009e03ff, 0x100f4200}});
    REQUIRE(lowered);
    REQUIRE(Contains(lowered.instructions, "TEX_b"));
}

TEST_CASE("Ampere: a bindless 2D gather lowers to TLD4.B", "[video_core]") {
    const auto lowered = Lower({{0x00007f63, 0x30000401, 0x0c1e0f0e, 0x100f4200}});
    REQUIRE(lowered);
    REQUIRE(Contains(lowered.instructions, "TLD4_b"));
}

TEST_CASE("Ampere: LEA with a uniform register and UPOPC lower", "[video_core]") {
    REQUIRE(Lower({{0x00007c11, 0x00000005, 0x0f8e38ff, 0x001fc800}}));
    REQUIRE(Lower({{0x000572bf, 0x00000004, 0x08000000, 0x000fcc00}}));
}

TEST_CASE("Ampere: a bindless sample with an unsupported handle register is rejected", "[video_core]") {
    // UR63 (URZ) cannot hold a handle.
    REQUIRE_FALSE(Lower({{0x03047f60, 0x30003f02, 0x0c1e0f06, 0x10014200}}));
}

TEST_CASE("Ampere: a clamping and a wrapping immediate funnel shift lower", "[video_core]") {
    REQUIRE(Lower({{0xff007419, 0x00000001, 0x00010603, 0x080fe200}}));
    REQUIRE(Lower({{0xff017419, 0x00000002, 0x00010e05, 0x080fe200}}));
}

TEST_CASE("Ampere: a bindless gather with a texel offset lowers to TLD4.B", "[video_core]") {
    const auto lowered = Lower({{0x1e0e7f63, 0x3000040e, 0x0c1e1f10, 0x000f4200}});
    REQUIRE(lowered);
    REQUIRE(Contains(lowered.instructions, "TLD4_b"));
}

TEST_CASE("Ampere: a 1D formatted surface store lowers to SUST", "[video_core]") {
    for (const Instruction& store : {
             Instruction{{0x00007b9b, 0x20c00004, 0x00100f00, 0x000fe200}},
             Instruction{{0x03007b9b, 0x20c00008, 0x00100f00, 0x020fe200}}}) {
        const auto lowered = Lower(store);
        REQUIRE(lowered);
        REQUIRE(Contains(lowered.instructions, "SUST"));
    }
}

TEST_CASE("Ampere: a warp match and a constant-amount shift lower", "[video_core]") {
    REQUIRE(Lower({{0x08ff73a1, 0x00000000, 0x00000000, 0x000e2400}}));
    REQUIRE(Lower({{0xff007a19, 0x01000000, 0x00011e04, 0x000fe400}}));
}

TEST_CASE("Ampere: a uniform shift of UR16 and a surface atomic lower", "[video_core]") {
    // USHF.R.U32.HI UR17, URZ, 20, UR16: a uniform register above UR15.
    const auto shift = Lower({{0x3f117899, 0x00000014, 0x08011610, 0x000fe200}});
    REQUIRE(shift);
    REQUIRE(shift.instructions.front() == 0x382800000147e8e9ULL);
    REQUIRE(Contains(Lower({{0x01017593, 0x20c00003, 0x001ee000, 0x000ea400}}).instructions, "SUATOM"));
}

TEST_CASE("Ampere: a linked NOINC call ends the capture at its callee's RET", "[video_core]") {
    // MOV R55, 0x20; CALL.REL.NOINC +1; EXIT; RET.REL.NODEC R55 (the callee, after the EXIT).
    std::vector<Instruction> program{
        {{0x00377802, 32, 0xf00, 0}},
        {{0x00007944, 16, 0x03c00000, 0}},
        EXIT,
        {{0x37007950, 0xffffffc0U, 0x03c3ffff, 0}},
    };
    program.resize(64, Instruction{{0, 0, 0, 0}});
    Shader::Ampere::ProgramCaptureState capture;
    u32 end = ~0U;
    for (u32 index = 0; index < program.size(); ++index) {
        if (capture.Observe(program[index], index) == Shader::Ampere::ProgramCaptureState::Result::Complete) {
            end = index;
            break;
        }
    }
    REQUIRE(end == 3);
    REQUIRE(LowerToMaxwell(std::span{program}.first(4)));
}

// Compute shaders from an Orbitals gameplay log, whose dispatches were skipped.
TEST_CASE("Ampere: the surface, gradient, reduction and conversion forms of Orbitals' compute lower",
          "[video_core]") {
    constexpr std::array<Instruction, 17> instructions{{
        {{0x04057b97, 0x20c00400, 0x001e0100, 0x000f6200}}, // SULD, buffer
        {{0x00047b97, 0xa0c00000, 0x001e0f00, 0x000f6400}}, // SULD, 3D
        {{0x04008b97, 0x20c00000, 0x001e0100, 0x00016200}}, // SULD under a guard
        {{0x06067f6c, 0x20000400, 0x0c1e01ff, 0x000fc200}}, // TXD, uniform handle
        {{0x0c0c7f6c, 0x20000400, 0x081e02ff, 0x00014400}},
        {{0x0100759f, 0x20c00400, 0x0010e000, 0x001fe200}}, // SURED
        {{0x070573c4, 0x00000000, 0x00004000, 0x000e6a00}}, // REDUX.OR
        {{0x04060899, 0x0000001c, 0x0800063f, 0x000fe200}}, // USHF under a UP guard
        {{0x06047b6f, 0x00c00000, 0x00000703, 0x000f4400}}, // TXQ, three channels
        {{0xff007387, 0x00000000, 0x00100a00, 0x0001e400}}, // local spill
        {{0x001b7305, 0x4000002b, 0x00207000, 0x000e7000}}, // F2I
        {{0x000d7306, 0x10000000, 0x00001000, 0x000e6200}}, // I2F
        {{0x00057306, 0x10000003, 0x00001000, 0x000e6200}},
        {{0x00037306, 0x20000000, 0x00001000, 0x000e7000}},
        {{0x040a7b97, 0x20c00400, 0x001e0100, 0x000f6200}},
        {{0xffff138c, 0x00000008, 0x03000000, 0x0001e200}}, // ATOMS with an operation
        {{0x38147a11, 0x01008c00, 0x078e08ff, 0x001fc800}}, // LEA with a constant, no carry
    }};
    for (const auto& instruction : instructions) {
        const auto lowered = Lower(instruction);
        INFO(lowered.error);
        REQUIRE(lowered);
    }
}

TEST_CASE("Ampere: three-source immediate IADD3 preserves negative literals", "[video_core]") {
    const auto lowered = Lower({{0x04047810, 0xffffffffU, 0x07ffe007, 0x000fc400}});
    REQUIRE(lowered);
    bool checked_add = false;
    for (const u64 word : lowered.instructions) {
        if ((word >> 52) == 0x5c1) {
            REQUIRE(((word >> 48) & 1) == 0);
            REQUIRE(((word >> 49) & 1) == 0);
            checked_add = true;
            break;
        }
    }
    REQUIRE(checked_add);
}

TEST_CASE("Ampere: register IMAD with negated addend lowers", "[video_core]") {
    const auto lowered = Lower({{0x02037224, 0x00000003, 0x078e0a05, 0x000fca00}});
    INFO(lowered.error);
    REQUIRE(lowered);
}

TEST_CASE("Ampere: uniform-handle TEX rejects spans crossing into the uniform bank",
          "[video_core]") {
    // 2D 4-component sample (mask 0xf): dest=R215 would write R215..R216, touching UR0 (R216).
    REQUIRE_FALSE(Lower({{0x03d77f60, 0x30000402, 0x0c1e0f06, 0x10014200}}));
    // 3D source coordinate pair (in_a=2) starting at R215 reads R215..R216, touching UR0 (R216).
    REQUIRE_FALSE(Lower({{0xd7047f60, 0x50000402, 0x0c1e0f06, 0x10014200}}));
}

// Instructions from a Super Mario Bros. Wonder Switch 2 Edition log: a shader that samples through
// texture buffers 2 and 6 was rejected, which skipped its draws.
TEST_CASE("Ampere: a sample from a second texture buffer loads its handle and lowers to TEX.B",
          "[video_core]") {
    const Instruction first{{0x10097b60, (0x51802009U & ~(0x1fU << 22)) | (2U << 22), 0x041e01ff, 0x00014200}};
    const Instruction second{{0x10097b60, 0x51802009, 0x041e01ff, 0x00014200}};
    const std::array code{first, second, EXIT};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(lowered);
    REQUIRE(lowered.required_texture_buffer == 2);
    REQUIRE(Contains(lowered.instructions, "TEX"));
    REQUIRE(Contains(lowered.instructions, "LDC"));
    REQUIRE(Contains(lowered.instructions, "TEX_b"));
}

TEST_CASE("Ampere: a texture size query of the third component lowers to TXQ", "[video_core]") {
    const auto lowered = Lower({{0x23237b6f, 0x00800800, 0x000004ff, 0x000f4400}});
    REQUIRE(lowered);
    REQUIRE(Contains(lowered.instructions, "TXQ"));
}

TEST_CASE("Ampere TEX with five values keeps only the coordinates in Ra", "[video_core]") {
    // TEX.LL.AOFFI.3D R0, (R16, R17, R18), (R20 LOD, R21 offsets), as Tears of the Kingdom's block
    // compression shader reads its 16 texels. R19 holds something else.
    const auto lowered = Lower({{0x10007b60, 0x40801014 | (2U << 29), 0x018e11ff, 0x001fc200}});
    REQUIRE(lowered);
    const auto copies = [&](u32 target, u32 source) {
        const u64 mov = 0x5c98000000000000ULL | (u64{7} << 16) | target | (u64{15} << 39) |
                        (u64{source} << 20);
        return std::ranges::find(lowered.instructions, mov) != lowered.instructions.end();
    };
    CHECK(copies(250, 16));
    CHECK(copies(251, 17));
    CHECK(copies(252, 18));
    CHECK(copies(246, 20));
    CHECK(copies(247, 21));
    CHECK_FALSE(copies(246, 19));
}

// Instructions Tears of the Kingdom's Switch 2 Edition was rejected for, from its log.
TEST_CASE("Ampere: the forms Tears of the Kingdom's skipped draws needed lower", "[video_core]") {
    const auto lowers_to = [](const Instruction& instruction, std::string_view opcode) {
        const auto lowered = Lower(instruction);
        return static_cast<bool>(lowered) && Contains(lowered.instructions, opcode);
    };
    CHECK(lowers_to({{0x00107919, 0x00000000, 0x00001300, 0x000e2200}}, "S2R"));     // thread kill
    CHECK(lowers_to({{0x1510721a, 0x00000010, 0x00000000, 0x000fe400}}, "BFE_reg")); // SGXT.U32
    CHECK(lowers_to({{0x002c7310, 0x00000002, 0x00201800, 0x0002e200}}, "F2F_reg")); // F32 to F64
    // @P0 RED.MIN.S32 [UR4], R1: type S32 (1), operation MIN (1).
    const auto reduction = Lower({{0xff00098e, 0x00000001, 0x0c90e304, 0x000fe200}});
    REQUIRE(reduction);
    CHECK(std::ranges::any_of(reduction.instructions, [](u64 word) {
        return MaxwellOpcode(word) == "RED" && ((word >> 20) & 7) == 1 && ((word >> 23) & 7) == 1;
    }));
    // The F64 side must be an even pair.
    CHECK_FALSE(Lower({{0x002d7310, 0x00000002, 0x00201800, 0x0002e200}}));
}
