// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>

#include "common/common_types.h"

namespace Vulkan {

template <size_t TextureWords, size_t ImageWords>
class RescalingMask {
public:
    void PushTexture(bool scaled) noexcept {
        words[texture / 32] |= static_cast<u32>(scaled) << (texture % 32);
        ++texture;
    }

    void PushImage(bool scaled) noexcept {
        words[TextureWords + image / 32] |= static_cast<u32>(scaled) << (image % 32);
        ++image;
    }

    // Stage offsets are fixed by the pipeline. Keep only this stage's bits and end positions.
    RescalingMask StageSince(const RescalingMask& before) const noexcept {
        auto stage = *this;
        for (size_t i = 0; i < words.size(); ++i) {
            stage.words[i] &= ~before.words[i];
        }
        return stage;
    }

    void ApplyStage(const RescalingMask& stage) noexcept {
        for (size_t i = 0; i < words.size(); ++i) {
            words[i] |= stage.words[i];
        }
        texture = stage.texture;
        image = stage.image;
    }

    const auto& Data() const noexcept {
        return words;
    }

private:
    std::array<u32, TextureWords + ImageWords> words{};
    u32 texture{};
    u32 image{};
};

} // namespace Vulkan
