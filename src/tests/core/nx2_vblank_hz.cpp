// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "core/hle/service/nx2_vblank_hz.h"

using Service::Nx2VblankHz::Rate;

TEST_CASE("Nx2VblankHz: follows the FPS Limit below 60", "[core]") {
    REQUIRE(Rate(0, true, 0) == 0);
    REQUIRE(Rate(0, true, 57) == 57);
    REQUIRE(Rate(0, true, 30) == 30);
    REQUIRE(Rate(0, true, 59) == 59);
}

TEST_CASE("Nx2VblankHz: 60 and above stay at 60 Hz", "[core]") {
    REQUIRE(Rate(0, true, 60) == 0);
    REQUIRE(Rate(0, true, 120) == 0);
    REQUIRE(Rate(0, true, 29) == 0);
}

TEST_CASE("Nx2VblankHz: no limit without Reflex", "[core]") {
    REQUIRE(Rate(0, false, 57) == 0);
}

TEST_CASE("Nx2VblankHz: the switch wins", "[core]") {
    REQUIRE(Rate(45, true, 57) == 45);
    REQUIRE(Rate(120, false, 0) == 120);
    REQUIRE(Rate(60, true, 57) == 0);
}
