// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>
#include <string_view>

#include "common/logging.h"
#include "common/settings.h"

namespace VideoCommon {

/// Parts of high GPU accuracy that EDEN_NX2_HIGH can turn on at normal accuracy, to tell which one
/// a game needs.
enum class HighPart : unsigned {
    TextureFlush = 1, ///< CPU reads and invalidations flush GPU-written images
    Queries = 2,      ///< Precise occlusion queries, query payloads written from fences
    Macro = 4,        ///< Macro parameters kept in place and refreshed from guest memory
};

/// Whether a part of high GPU accuracy applies: the setting is high, or EDEN_NX2_HIGH names the
/// part (a comma list of texflush, queries and macro, or all).
[[nodiscard]] inline bool HighPartOn(HighPart part) {
    if (Settings::IsGPULevelHigh()) {
        return true;
    }
    static const unsigned parts = [] {
        const char* value = std::getenv("EDEN_NX2_HIGH");
        if (value == nullptr) {
            return 0U;
        }
        const std::string_view text{value};
        const bool all = text == "all";
        unsigned result = 0;
        if (all || text.find("texflush") != std::string_view::npos) {
            result |= static_cast<unsigned>(HighPart::TextureFlush);
        }
        if (all || text.find("queries") != std::string_view::npos) {
            result |= static_cast<unsigned>(HighPart::Queries);
        }
        if (all || text.find("macro") != std::string_view::npos) {
            result |= static_cast<unsigned>(HighPart::Macro);
        }
        LOG_INFO(HW_GPU, "EDEN_NX2_HIGH={}: texture flush {}, queries {}, macro {}", text,
                 (result & 1) != 0, (result & 2) != 0, (result & 4) != 0);
        return result;
    }();
    return (parts & static_cast<unsigned>(part)) != 0;
}

} // namespace VideoCommon
