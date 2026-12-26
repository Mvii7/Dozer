// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <optional>

#include <catch2/catch_test_macros.hpp>

#include "video_core/dlss_mode.h"
#include "video_core/dlss_replacement.h"

namespace Mode = VideoCommon::DlssMode;
using Quality = Settings::NvidiaDlssQuality;

TEST_CASE("DLSS mode ranges are inclusive in both dimensions", "[video_core]") {
    constexpr Mode::Extent output{3840, 2160};
    constexpr Mode::Range range{{1280, 720}, {2560, 1440}};
    REQUIRE(Mode::Fits(range.min, output, Quality::Quality, range));
    REQUIRE(Mode::Fits(range.max, output, Quality::Quality, range));
    REQUIRE_FALSE(Mode::Fits({1280, 719}, output, Quality::Quality, range));
    REQUIRE_FALSE(Mode::Fits({2561, 1440}, output, Quality::Quality, range));
    REQUIRE_FALSE(Mode::Fits({}, output, Quality::Quality, {}));
    // DLAA only takes the output's own size.
    REQUIRE_FALSE(Mode::Fits(range.max, output, Quality::Native, range));
    REQUIRE(Mode::Fits(range.max, range.max, Quality::Native, range));
}

TEST_CASE("A DLSS mode that does not take the sizes falls back to one that does", "[video_core]") {
    std::optional<Mode::Range> last;
    const auto query = [&last](Quality mode) -> std::optional<Mode::Range> {
        last.reset();
        if (mode == Quality::Quality) {
            last = Mode::Range{{2400, 1350}, {2700, 1520}};
        } else if (mode == Quality::Performance) {
            last = Mode::Range{{1800, 1000}, {2000, 1200}};
        }
        return last;
    };
    const auto exact = Mode::Select(Quality::Quality, {2560, 1440}, {3840, 2160}, query);
    REQUIRE(exact.mode == Quality::Quality);
    REQUIRE_FALSE(exact.fallback);

    const auto fallback = Mode::Select(Quality::Quality, {1920, 1080}, {3840, 2160}, query);
    REQUIRE(fallback.mode == Quality::Performance);
    REQUIRE(fallback.fallback);
    // The upscaler keeps the last range asked for as the selected mode's.
    REQUIRE(last->min.width == 1800);

    const auto none = Mode::Select(Quality::Automatic, {2560, 1200}, {3840, 2160}, query);
    REQUIRE_FALSE(none.mode);
}

TEST_CASE("EDEN_NX2_DLSS_REPLACEMENT values", "[video_core]") {
    using VideoCommon::DlssReplacement;
    using VideoCommon::ParseDlssReplacement;
    REQUIRE(ParseDlssReplacement("temporal") == DlssReplacement::Temporal);
    REQUIRE(ParseDlssReplacement("fsr") == DlssReplacement::Fsr);
    REQUIRE(ParseDlssReplacement("standin") == DlssReplacement::Standin);
    REQUIRE(ParseDlssReplacement("spatial") == DlssReplacement::Spatial);
    REQUIRE(ParseDlssReplacement("") == DlssReplacement::None);
}
