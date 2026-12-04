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

TEST_CASE("Nx2VdecRecorder: folds identical entries among the last two", "[common]") {
    Ring ring{4};
    ring.Add(0, "poll");
    ring.Add(1'000'000, "poll");
    ring.Add(2'000'000, "poll");
    ring.Add(3'000'000, "frame");
    ring.Add(4'000'000, "poll");
    ring.Add(5'000'000, "other");
    auto [entries, overwritten] = ring.Take();
    REQUIRE(overwritten == 0);
    REQUIRE(entries.size() == 3);
    REQUIRE(entries[0].repeats == 3);
    REQUIRE(entries[0].first_ns == 0);
    REQUIRE(entries[0].last_ns == 4'000'000);
    REQUIRE(entries[1].repeats == 0);

    // The folded entry's last time shows the poll after the frame.
    const auto lines = Format(entries, 5'000'000);
    REQUIRE(lines[0] == "[   -5.000 ms] poll (x4, last at -1.000 ms)");
    REQUIRE(lines[1] == "[   -2.000 ms] frame");
    REQUIRE(lines[2] == "[    0.000 ms] other");
}

TEST_CASE("Nx2VdecRecorder: folds a poll's alternating call and reply", "[common]") {
    Ring ring{8};
    for (int i = 0; i < 4; ++i) {
        ring.Add(i * 2, "213 output info");
        ring.Add(i * 2 + 1, "-> none ready");
    }
    ring.Add(8, "frame 2");
    ring.Add(9, "213 output info");
    auto [entries, overwritten] = ring.Take();
    REQUIRE(overwritten == 0);
    REQUIRE(entries.size() == 4);
    REQUIRE(entries[0].text == "213 output info");
    REQUIRE(entries[0].repeats == 3);
    REQUIRE(entries[0].last_ns == 6);
    REQUIRE(entries[1].repeats == 3);
    REQUIRE(entries[2].text == "frame 2");
    // Only the last two entries fold: the poll after the frame is a new entry.
    REQUIRE(entries[3].text == "213 output info");
    REQUIRE(entries[3].repeats == 0);
}

TEST_CASE("Nx2VdecRecorder: a one-entry ring folds only into that entry", "[common]") {
    Ring ring{1};
    ring.Add(0, "a");
    ring.Add(1, "b");
    ring.Add(2, "a");
    auto [entries, overwritten] = ring.Take();
    REQUIRE(overwritten == 2);
    REQUIRE(entries.size() == 1);
    REQUIRE(entries[0].text == "a");
    REQUIRE(entries[0].repeats == 0);
}
