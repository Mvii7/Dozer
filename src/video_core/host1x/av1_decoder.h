// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <span>
#include <vector>

#include "common/common_funcs.h"
#include "common/common_types.h"
#include "video_core/host1x/nx2_video_decoder.h"

struct Dav1dContext;

namespace Tegra::Host1x {

/// AV1 in software with dav1d (HAVE_DAV1D builds): the bundled FFmpeg has no AV1 decoder.
class Av1Decoder {
public:
    YUZU_NON_COPYABLE(Av1Decoder);
    YUZU_NON_MOVEABLE(Av1Decoder);

    explicit Av1Decoder();
    ~Av1Decoder();

    bool IsOpen() const {
        return context != nullptr;
    }

    /// Decodes one temporal unit and appends the pictures it completes.
    void Decode(std::span<const u8> data, u64 pts, std::vector<Nx2Picture>& pictures);

    /// Appends the pictures still held.
    void Receive(std::vector<Nx2Picture>& pictures);

    void Reset();

private:
    Dav1dContext* context{};
};

} // namespace Tegra::Host1x
