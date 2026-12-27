// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/loader/nx2_oot_dynamic_fps.h"

namespace {
using namespace Loader::Nx2OotDynamicFps;

constexpr size_t TextEnd = 0x3C461D0;

std::vector<u8> Module() {
    std::vector<u8> image(0x4EA0000);
    std::memcpy(image.data() + Site, &Original, sizeof(Original));
    return image;
}

u32 Word(const std::vector<u8>& image, size_t offset) {
    u32 word;
    std::memcpy(&word, image.data() + offset, sizeof(word));
    return word;
}
} // namespace

TEST_CASE("Ocarina dynamic FPS: the call reaches the routine", "[core][nx2_oot_dynamic_fps]") {
    // bl: imm26 in words; adrp: imm21 in pages, low 2 bits in 29-30.
    REQUIRE(Site + (Call & 0x03FFFFFF) * 4 == Cave);
    const u32 adrp = Routine[1];
    const size_t pages = (((adrp >> 5) & 0x7FFFF) << 2) | ((adrp >> 29) & 3);
    REQUIRE((Cave & ~size_t{0xFFF}) + pages * 0x1000 + ((Routine[2] >> 10) & 0xFFF) == State);

    auto image = Module();
    REQUIRE(Apply(image, TextEnd, BuildId) == Result::Applied);
    REQUIRE(Word(image, Site) == Call);
    REQUIRE(std::memcmp(image.data() + Cave, Routine.data(), sizeof(Routine)) == 0);
}

TEST_CASE("Ocarina dynamic FPS: nothing written unless all is as expected",
          "[core][nx2_oot_dynamic_fps]") {
    auto image = Module();
    auto build_id = BuildId;
    size_t text_end = TextEnd;
    auto expected = Result::Changed;
    SECTION("another build") {
        build_id[0] ^= 1;
        expected = Result::OtherBuild;
    }
    SECTION("another instruction") {
        image[Site] ^= 1;
    }
    SECTION("the cave is used") {
        image[Cave + sizeof(Routine) - 1] = 1;
    }
    SECTION("the state is used") {
        image[State] = 1;
    }
    SECTION("the text covers the cave") {
        text_end = Cave + 4;
    }
    SECTION("a short module") {
        image.resize(State);
    }
    const auto before = image;
    REQUIRE(Apply(image, text_end, build_id) == expected);
    REQUIRE(image == before);
}
