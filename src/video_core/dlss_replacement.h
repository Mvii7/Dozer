// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string_view>

#include "common/nx2_switch.h"
#include "video_core/surface.h"
#include "video_core/textures/texture.h"

namespace VideoCommon {

/// EDEN_NX2_DLSS_REPLACEMENT (core/nx2_game_defaults.h): what stands in for a game's DLSS output
/// pass. Unset: the generic stand-in of other titles.
enum class DlssReplacement {
    None,
    Spatial,  ///< A blit of the rendered region, for comparisons
    Temporal, ///< The best that runs: NVIDIA DLSS (with its setting on), FSR 3.1, the stand-in
    Fsr,      ///< FSR 3.1, then the temporal stand-in
    Standin,  ///< The temporal stand-in only
};

constexpr DlssReplacement ParseDlssReplacement(std::string_view mode) {
    return mode == "temporal"  ? DlssReplacement::Temporal
           : mode == "fsr"     ? DlssReplacement::Fsr
           : mode == "standin" ? DlssReplacement::Standin
           : mode == "spatial" ? DlssReplacement::Spatial
                               : DlssReplacement::None;
}

inline DlssReplacement GetDlssReplacement() {
    static Common::Nx2Switch::Cache<DlssReplacement> cache;
    return cache.Get([] {
        const char* const value = Common::Nx2Switch::GetEnv("EDEN_NX2_DLSS_REPLACEMENT");
        return ParseDlssReplacement(value != nullptr ? value : "");
    });
}

/// The depth a temporal upscale reads, on the colour's pixel grid.
struct UpscaleDepth {
    Tegra::Texture::TICEntry tic;
    bool inverted; ///< 1 is near and 0 far
};

/// The depths FSR 3.1 reads through a depth-aspect view.
constexpr bool IsUpscaleDepthFormat(VideoCore::Surface::PixelFormat format) {
    using VideoCore::Surface::PixelFormat;
    return format == PixelFormat::D32_FLOAT || format == PixelFormat::X8_D24_UNORM ||
           format == PixelFormat::D24_UNORM_S8_UINT || format == PixelFormat::S8_UINT_D24_UNORM;
}

} // namespace VideoCommon
