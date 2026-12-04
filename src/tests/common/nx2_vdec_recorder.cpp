// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <string>

#include <catch2/catch_test_macros.hpp>

#include "common/nx2_vdec_recorder.h"

using Common::Nx2VdecRecorder::Format;
using Common::Nx2VdecRecorder::Ring;

TEST_CASE("Nx2VdecRecorder: keeps the newest entries, oldest first", "[common]") {
    Ring ring{3};
    for (int i = 0; i < 5; ++i) {
        ring.Add(i * 1'000'000, std::to_string(i));
    }
    auto [entries, overwritten] = ring.Take();
    REQUIRE(overwritten == 2);
    REQUIRE(entries.size() == 3);
    REQUIRE(entries[0].text == "2");
    REQUIRE(entries[2].text == "4");

    // Take empties it.
    auto [again, again_overwritten] = ring.Take();
    REQUIRE(again.empty());
    REQUIRE(again_overwritten == 0);
}

TEST_CASE("Nx2VdecRecorder: folds identical consecutive entries", "[common]") {
    Ring ring{4};
    ring.Add(0, "poll");
    ring.Add(1'000'000, "poll");
    ring.Add(2'000'000, "poll");
    ring.Add(3'000'000, "frame");
    ring.Add(4'000'000, "poll");
    auto [entries, overwritten] = ring.Take();
    REQUIRE(overwritten == 0);
    REQUIRE(entries.size() == 3);
    REQUIRE(entries[0].repeats == 2);
    REQUIRE(entries[0].first_ns == 0);
    REQUIRE(entries[0].last_ns == 2'000'000);
    REQUIRE(entries[2].repeats == 0);

    const auto lines = Format(entries, 4'000'000);
    REQUIRE(lines[0] == "[   -4.000 ms] poll (x3, last at -2.000 ms)");
    REQUIRE(lines[1] == "[   -1.000 ms] frame");
    REQUIRE(lines[2] == "[    0.000 ms] poll");
}
