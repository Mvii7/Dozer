// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"

namespace {
using Shader::Ampere::Instruction;
using Shader::Ampere::LoweredProgram;
using Shader::Ampere::LowerToMaxwell;
constexpr Instruction Exit{{0x0000794d, 0, 0x03800000, 0x000fea00}};
// From a log of the game: TLD4.F16 R53, R4, R59, buffer 0, RG.
constexpr Instruction HalfGather{{0x04357b63, 0x3000083b, 0x041e83ff, 0x000fc200}};
// TEX R0, R4, R5, buffer 2, 2D, RG.
constexpr Instruction Sample{{0x04007b60, 0x30800805, 0x000e03ff, 0}};
// SUST.P.2D.IGN [R4], R8, buffer 2, RGBA.
constexpr Instruction Store{{0x04ff7b9b, 0x60800408, 0x00100f00, 0}};

u64 Find(const LoweredProgram& program, u64 opcode, u32 shift) {
    const auto found = std::ranges::find_if(
        program.instructions, [&](u64 word) { return (word >> shift) == (opcode >> shift); });
    return found == program.instructions.end() ? 0 : *found;
}
} // namespace

TEST_CASE("Hyrule Warriors half gather packs two channels into one register",
          "[video_core][ampere][hyrule]") {
    const auto lowered = LowerToMaxwell(std::array{HalfGather, Exit});
    INFO(lowered.error);
    REQUIRE(lowered);
    CHECK(lowered.required_texture_buffer == 0);
    const u64 gather = Find(lowered, 0xc800000000000000ULL, 58);
    REQUIRE(gather != 0);
    CHECK(((gather >> 31) & 0xf) == 3);
    CHECK(((gather >> 36) & 0x1fff) == 8);
    const u64 merge = Find(lowered, 0x5c18000000000000ULL, 48);
    REQUIRE(merge != 0);
    CHECK((merge & 0xff) == 53);
    // Three channels without a second destination take the next register too.
    auto three = HalfGather;
    three.words[2] |= 4U << 8;
    const auto wide = LowerToMaxwell(std::array{three, Exit});
    REQUIRE(wide);
    CHECK(std::ranges::any_of(wide.instructions, [](u64 word) {
        return (word >> 48) == 0x5c18 && (word & 0xff) == 54;
    }));
}

TEST_CASE("Gathers and samples from two descriptor buffers keep their own",
          "[video_core][ampere][hyrule]") {
    const auto gather_first = LowerToMaxwell(std::array{HalfGather, Sample, Exit});
    INFO(gather_first.error);
    REQUIRE(gather_first);
    CHECK(gather_first.required_texture_buffer == 0);
    CHECK(Find(gather_first, 0xde80000000000000ULL, 54) != 0);

    const auto sample_first = LowerToMaxwell(std::array{Sample, HalfGather, Exit});
    INFO(sample_first.error);
    REQUIRE(sample_first);
    CHECK(sample_first.required_texture_buffer == 2);
    CHECK(Find(sample_first, 0xdec0000000000000ULL, 54) != 0);
}

TEST_CASE("The buffer of an operation without a handle form is the bound one",
          "[video_core][ampere][hyrule]") {
    const auto lowered = LowerToMaxwell(std::array{HalfGather, Sample, Store, Exit});
    INFO(lowered.error);
    REQUIRE(lowered);
    CHECK(lowered.required_texture_buffer == 2);
    CHECK(Find(lowered, 0xdec0000000000000ULL, 54) != 0); // the gather, through its handle
    CHECK(Find(lowered, 0xde80000000000000ULL, 54) == 0);
    CHECK(Find(lowered, 0xeb20000000000000ULL, 53) != 0);

    // Two such operations with different buffers still reject.
    auto other = Store;
    other.words[1] = 0x60c00408;
    CHECK_FALSE(LowerToMaxwell(std::array{Store, other, Exit}));
}

TEST_CASE("Uniform registers above UR27 lower below the uniform bank",
          "[video_core][ampere][hyrule]") {
    // MOV R105, UR42
    const auto move = LowerToMaxwell(
        std::array{Instruction{{0x00697c02, 42, 0x08000f00, 0}}, Exit});
    INFO(move.error);
    REQUIRE(move);
    CHECK(((move.instructions[0] >> 20) & 0xff) == 214);
    // UMOV UR59, 0x20
    const auto immediate = LowerToMaxwell(std::array{Instruction{{0x003b7882, 0x20, 0, 0}}, Exit});
    INFO(immediate.error);
    REQUIRE(immediate);
    CHECK((immediate.instructions[0] & 0xff) == 215);
    // MOV R18, UR17
    const auto low = LowerToMaxwell(
        std::array{Instruction{{0x00127c02, 17, 0x08000f00, 0}}, Exit});
    REQUIRE(low);
    CHECK(((low.instructions[0] >> 20) & 0xff) == 233);
}

TEST_CASE("Shared memory stores with a uniform base lower", "[video_core][ampere][hyrule]") {
    // STS [UR9+0x130], R32
    const auto lowered = LowerToMaxwell(
        std::array{Instruction{{0xff007988, 0x00013020, 0x08000809, 0}}, Exit});
    INFO(lowered.error);
    REQUIRE(lowered);
    REQUIRE(lowered.instructions.size() == 3);
    CHECK(((lowered.instructions[0] >> 20) & 0xff) == 225);
    CHECK((lowered.instructions[1] >> 48) == 0xef5c);
    CHECK((lowered.instructions[1] & 0xff) == 32);
    CHECK(((lowered.instructions[1] >> 20) & 0xffffff) == 0x130);
}

TEST_CASE("A move to one quad lane is guarded by the lane", "[video_core][ampere][hyrule]") {
    // MOV R16, R12 with quad lane mask 2
    const auto lowered = LowerToMaxwell(
        std::array{Instruction{{0x00107202, 0x0000000c, 0x00000200, 0x000fc800}}, Exit});
    INFO(lowered.error);
    REQUIRE(lowered);
    CHECK(static_cast<u32>(Find(lowered, 0x0100000000000000ULL, 52) >> 20) == 1);
    const u64 move = Find(lowered, 0x5c98000000000000ULL, 48);
    REQUIRE(move != 0);
    CHECK(((move >> 16) & 0xf) == 6);
    CHECK((move & 0xff) == 16);
    CHECK(((move >> 20) & 0xff) == 12);
}

TEST_CASE("HSETP2 with a constant and FSWZADD.NDV lower", "[video_core][ampere][hyrule]") {
    const auto compare = LowerToMaxwell(
        std::array{Instruction{{0xff007634, 0x31c03f00, 0x04f24000, 0}}, Exit});
    INFO(compare.error);
    REQUIRE(compare);
    CHECK((compare.instructions[1] >> 53) == (0x5d20000000000000ULL >> 53));
    CHECK(((compare.instructions[1] >> 28) & 3) == 3);
    const auto add = LowerToMaxwell(
        std::array{Instruction{{0x0c0c7822, 0x000000cc, 0x00002049, 0x001fc600}}, Exit});
    INFO(add.error);
    CHECK(add);
}
