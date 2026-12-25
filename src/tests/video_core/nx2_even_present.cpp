// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <chrono>

#include <catch2/catch_test_macros.hpp>

#include "common/nx2_frame_timeline.h"
#include "video_core/nx2_even_present.h"

using namespace std::chrono_literals;

TEST_CASE("Nx2EvenPresent: an image after a late one waits its turn", "[video_core]") {
    using namespace VideoCommon::Nx2EvenPresent;
    constexpr std::chrono::nanoseconds period = 16'640us;
    constexpr std::chrono::nanoseconds step = period - period / 128;
    const Clock::time_point start = Clock::time_point{} + 1h;
    Schedule schedule;
    // The first image, and any without a paced game, is shown at once.
    REQUIRE(schedule.Next(start, period, 6ms) == start);
    schedule.Shown(start);
    REQUIRE(schedule.Next(start + 1ms, 0ns, 6ms) == start + 1ms);

    // A late one is not held; the next, on the game's time again, is.
    REQUIRE(schedule.Next(start + 20ms, period, 6ms) == start + 20ms);
    schedule.Shown(start + 20ms);
    REQUIRE(schedule.Next(start + 33ms, period, 6ms) == start + 20ms + step);
    // Never longer than asked.
    REQUIRE(schedule.Next(start + 25ms, period, 6ms) == start + 31ms);
    REQUIRE(schedule.Next(start + 25ms, period, 0ms) == start + 25ms);
}

TEST_CASE("Nx2EvenPresent: intervals over each limit", "[video_core]") {
    using namespace VideoCommon::Nx2EvenPresent;
    Clock::time_point now = Clock::time_point{} + 1h;
    Intervals intervals;
    intervals.Add(now);
    for (const auto step : {16ms, 19ms, 22ms, 30ms}) {
        intervals.Add(now += step);
    }
    REQUIRE(intervals.over == std::array<u32, 3>{3, 2, 1});
}

TEST_CASE("Nx2FrameTimeline: close waits join, short ones are left out", "[common]") {
    Common::Nx2FrameTimeline::Track track;
    constexpr s64 us = 1'000;
    track.Add(1'000 * us, 1'200 * us);
    track.Add(1'250 * us, 1'500 * us);
    track.Add(2'000 * us, 2'100 * us);
    track.Add(3'000 * us, 3'400 * us);
    track.Add(5'000 * us, 5'500 * us);
    const auto spans = track.Take(4'000 * us);
    REQUIRE(spans.size() == 2);
    REQUIRE(spans[0].start == 1'000 * us);
    REQUIRE(spans[0].end == 1'500 * us);
    REQUIRE(spans[1].start == 3'000 * us);
    // The wait after the frame's end is the next frame's.
    REQUIRE(track.Take(6'000 * us).size() == 1);
    REQUIRE(track.Take(7'000 * us).empty());
}
