// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"

namespace {
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;
constexpr Instruction Exit{{0x0000794d, 0, 0x03800000, 0x000fea00}};
constexpr Instruction MinMax{{0x0b037817, 0x1fffffff, 0x03800000, 0x001fc800}};
constexpr Instruction Reduction{{0x0500759f, 0x20c00206, 0x0010e000, 0x000fe200}};
} // namespace

TEST_CASE("Yoshi captured IMNMX keeps full-width immediates", "[video_core][ampere][yoshi]") {
    for (const u32 value : {0x80000U, 0x1fffffffU, 0x80000000U}) {
        auto instruction = MinMax;
        instruction.words[1] = value;
        const auto lowered = LowerToMaxwell(std::array{instruction, Exit});
        INFO(lowered.error);
        REQUIRE(lowered);
        REQUIRE(lowered.instructions.size() == 3);
        CHECK(lowered.instructions[0] == (0x010000000007f0fbULL | (u64{value} << 20)));
    }
    for (const u32 value : {0U, 0x7ffffU, 0xfff80000U, 0xffffffffU}) {
        auto instruction = MinMax;
        instruction.words[1] = value;
        const auto lowered = LowerToMaxwell(std::array{instruction, Exit});
        REQUIRE(lowered);
        CHECK(lowered.instructions.size() == 2);
    }
}

TEST_CASE("Yoshi captured SURED lowers buffer, 2D and 3D reductions", "[video_core][ampere][yoshi]") {
    for (const u32 dimension : {1U, 3U, 5U}) {
        auto instruction = Reduction;
        instruction.words[1] = (instruction.words[1] & 0x1fffffffU) | (dimension << 29);
        const auto lowered = LowerToMaxwell(std::array{instruction, Exit});
        INFO(lowered.error);
        REQUIRE(lowered);
        CHECK(lowered.required_texture_buffer == 3);
        CHECK(((lowered.instructions[0] >> 33) & 7) == dimension);
    }
    for (const u32 dimension : {0U, 2U, 4U, 6U, 7U}) {
        auto instruction = Reduction;
        instruction.words[1] = (instruction.words[1] & 0x1fffffffU) | (dimension << 29);
        REQUIRE_FALSE(LowerToMaxwell(std::array{instruction, Exit}));
    }
}

TEST_CASE("Yoshi logged bindless gathers lower with their offset mode", "[video_core][ampere][yoshi]") {
    struct Capture {
        Instruction instruction;
        u32 predicate;
        u32 offsets;
    };
    for (const auto& capture : std::array{
             Capture{Instruction{{0x00247f63, 0x3000040e, 0x0c1e1f0e, 0x000f4200}}, 7, 1},
             Capture{Instruction{{0x02101364, 0x38000010, 0x001e0f12, 0x00014200}}, 1, 0}}) {
        const auto lowered = LowerToMaxwell(std::array{capture.instruction, Exit});
        INFO(lowered.error);
        REQUIRE(lowered);
        const auto gather = std::ranges::find_if(lowered.instructions, [](u64 word) {
            return (word & 0xffc0000000000000ULL) == 0xdec0000000000000ULL;
        });
        REQUIRE(gather != lowered.instructions.end());
        CHECK(((*gather >> 16) & 0xf) == capture.predicate);
        CHECK(((*gather >> 36) & 3) == capture.offsets);
    }
}

TEST_CASE("Ampere SHF.L.U32.HI lowers without its wrap bit", "[video_core][ampere][yoshi]") {
    for (const u32 wrap : {0U, 1U}) {
        const Instruction shift{{0xff1a7419, 0x1, 0x00010600 | (wrap << 11), 0}};
        const auto lowered = LowerToMaxwell(std::array{shift, Exit});
        INFO(lowered.error);
        REQUIRE(lowered);
        CHECK(((lowered.instructions[1] >> 39) & 1) == wrap);
    }
}

TEST_CASE("Yoshi logged forms that were rejected now lower", "[video_core][ampere][yoshi]") {
    for (const Instruction& capture : std::array{
             Instruction{{0x12167f60, 0x30000413, 0x0c9e0f12, 0x101f4200}}, // TEX, uniform handle
             Instruction{{0x00007b9b, 0x20c00004, 0x00100f00, 0x000fe200}}, // SUST, buffer
             Instruction{{0x00057b97, 0xa0c00400, 0x001e0100, 0x000f6200}}, // SULD, 3D
             Instruction{{0x09060593, 0x20c00006, 0x001ee000, 0x004ea200}}, // SUATOM
             Instruction{{0x00047d06, 0x10000005, 0x08101000, 0x000e2200}}, // I2F byte, uniform
             Instruction{{0x00007c11, 0x00000005, 0x0f8e38ff, 0x001fc800}}, // LEA, uniform Rb
             Instruction{{0x040473a8, 0x00000007, 0x041ee100, 0x00016800}}, // ATOMG
             Instruction{{0x1a144361, 0x38000010, 0x049e03ff, 0x000f4200}}, // TEX.B, register handle
             Instruction{{0xff207a19, 0x01005200, 0x00011e20, 0x000fc600}}, // shift, cbuf amount
             Instruction{{0x000472bf, 0x00000006, 0x08000000, 0x000fe200}}, // UPOPC
             Instruction{{0x0dff73a1, 0x00000000, 0x00060000, 0x000e2600}}, // MATCH.ALL.U32
             Instruction{{0xff007387, 0x00000014, 0x00100c00, 0x0041e800}}, // STL.128
             Instruction{{0x2c2e7f63, 0xb0000820, 0x0c1e0f2c, 0x000f4200}}, // TLD4, uniform array
             Instruction{{0x0dff938c, 0x00001408, 0x00800000, 0x0101e200}}, // ATOMS
             Instruction{{0x3f117899, 0x00000014, 0x08011610, 0x000fe400}}, // USHF, UR17
             Instruction{{0x0e0e7b6f, 0x00c00200, 0x000004ff, 0x000f4200}}, // TXQ
             Instruction{{0x080573c4, 0x00000000, 0x00010000, 0x000f2200}}, // REDUX.MIN
             Instruction{{0x070573c4, 0x00000000, 0x00004000, 0x000e6a00}}, // REDUX.OR
             Instruction{{0x00027827, 0x38e38e39, 0x078e02ff, 0x000fe200}}, // IMAD.HI immediate
             Instruction{{0x00040a27, 0x0000b300, 0x078e00ff, 0x000fe200}}, // IMAD.HI cbuf
             Instruction{{0x04067a11, 0x0100d000, 0x078e08ff, 0x000fe400}}, // LEA cbuf, carry
             Instruction{{0x9f297a10, 0x00005900, 0x00ffe4ff, 0x000fe200}}, // IADD3.X cbuf
             Instruction{{0x02007b9b, 0x60005804, 0x0010af00, 0x000fe200}}, // SUST strong
             Instruction{{0x04047f66, 0x30000407, 0x089e03ff, 0x000f4200}}, // TLD, uniform handle
             Instruction{{0xffff7f8c, 0x00000400, 0x0d00003f, 0x000fe400}}, // ATOMS.POPC.INC
             Instruction{{0x00007b1d, 0x00000000, 0x00010000, 0x000fec00}}, // BAR.SYNC, deferred blocking
             Instruction{{0xa6a57819, 0x00000001, 0x000102a5, 0x040fe200}}, // SHF.L.U64.HI
             Instruction{{0x53054824, 0x00000001, 0x000e064c, 0x100fe200}}, // IMAD.X
             Instruction{{0x3f0b0299, 0x00000005, 0x08011609, 0x000fe400}}, // USHF, guarded
             Instruction{{0x100b7fae, 0x00000000, 0x09901d4a, 0x0003e200}}, // LDGSTS.128
             Instruction{{0x00047ab9, 0x00006000, 0x00000000, 0x000fe200}}, // ULDC.U8
             Instruction{{0x02007986, 0x00000005, 0x0c101904, 0x000fe200}}, // STG with a descriptor
             Instruction{{0x95704c10, 0x00000004, 0x0ff3e0ff, 0x000fe200}}, // IADD3 uniform, carry out
             Instruction{{0x4e1a2c10, 0x00000006, 0x0ff1e0ff, 0x000fe200}}, // IADD3 uniform, carry out
             Instruction{{0x002a7307, 0x00000013, 0x00100800, 0x000e2200}}, // FRND.F16
             Instruction{{0x00077589, 0x08001f05, 0x000e0000, 0x000e2200}}, // SHFL, bfly mode
             Instruction{{0x00007348, 0x00000007, 0x03800000, 0x000fe800}}, // WARPSYNC, reg mask
         }) {
        const auto lowered = LowerToMaxwell(std::array{capture, Exit});
        INFO(lowered.error);
        CHECK(lowered);
    }
}

TEST_CASE("Tears of the Kingdom's rejected forms lower", "[video_core][ampere][totk]") {
    for (const Instruction capture : {
             Instruction{{0x040474a4, 0x00003c00, 0x0f8e0208, 0x000fe200}}, // UIMAD, immediate addend
             Instruction{{0x041274a4, 0x00003c00, 0x0f8e0209, 0x000fc800}},
             Instruction{{0x040b74a4, 0x00003c00, 0x0f8e0208, 0x000fe200}},
             Instruction{{0xff3b7224, 0x000000ff, 0x008e063e, 0x100fe200}}, // IMAD.X, signed
             Instruction{{0x011a7c07, 0x00000004, 0x08800000, 0x000fe200}}, // SEL, uniform B
             Instruction{{0xff007c0b, 0x00000004, 0x0bf11000, 0x000fe200}}, // FSETP, uniform B
         }) {
        const auto lowered = LowerToMaxwell(std::array{capture, Exit});
        INFO(lowered.error);
        CHECK(lowered);
    }
}
