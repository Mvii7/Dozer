// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <chrono>

namespace VideoCore {
class ShaderNotify {
public:
    [[nodiscard]] int ShadersBuilding() noexcept;

    void MarkShaderComplete() noexcept {
        ++num_complete;
    }

    void MarkShaderBuilding() noexcept {
        ++num_building;
    }

    [[nodiscard]] bool IsBuilding() const noexcept {
        return num_complete.load(std::memory_order_relaxed) <
               num_building.load(std::memory_order_relaxed);
    }

    [[nodiscard]] int BuildCount() const noexcept {
        return num_building.load(std::memory_order_relaxed);
    }

    void SetOverlayEnabled(bool enabled) noexcept {
        overlay_enabled.store(enabled, std::memory_order_relaxed);
    }

    void SetOverlayFullscreen(bool fullscreen) noexcept {
        overlay_fullscreen.store(fullscreen, std::memory_order_relaxed);
    }

    [[nodiscard]] bool ShouldShowOverlay() const noexcept {
        return overlay_enabled.load(std::memory_order_relaxed) &&
               overlay_fullscreen.load(std::memory_order_relaxed);
    }

private:
    std::atomic_int num_building{};
    std::atomic_int num_complete{};
    std::atomic_bool overlay_enabled{false};
    std::atomic_bool overlay_fullscreen{false};
    int report_base{};

    bool completed{};
    int num_when_completed{};
    std::chrono::steady_clock::time_point complete_time;
};
} // namespace VideoCore
