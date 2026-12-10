// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

// EDEN_NX2_REFLEX=1 (off by default; 2: On + Boost): NVIDIA Reflex through VK_NV_low_latency2, on NVIDIA's
// driver only. The present thread sleeps where the driver asks before each frame and marks the
// frame's stages (the swapchain's Acquire and Present), so a driver or NVCP frame cap acts before
// the frame starts, not at present. Lichii does the same through Streamline for DLSS-G. The
// guest's simulation runs on other threads: its markers follow the sleep back to back.
namespace Vulkan::Nx2Reflex {

constexpr const char* Switch = "EDEN_NX2_REFLEX";

/// EDEN_NX2_REFLEX's value: "1" is Reflex On, "2" is On + Boost.
constexpr bool Enabled(const char* value) {
    return value != nullptr && (value[0] == '1' || value[0] == '2');
}

constexpr bool Boost(const char* value) {
    return value != nullptr && value[0] == '2';
}

class Latency {
public:
    /// Whether swapchains made from now on are made in low latency mode.
    static bool Usable(const Device& device) {
        return device.IsNx2ReflexEnabled();
    }

    /// Loads the extension's functions and makes the semaphore the sleep signals.
    void Init(const Device& device_) {
        device = &device_;
        const auto& dld = device_.GetDispatchLoader();
        const VkDevice logical = *device_.GetLogical();
        set_sleep_mode = reinterpret_cast<PFN_vkSetLatencySleepModeNV>(
            dld.vkGetDeviceProcAddr(logical, "vkSetLatencySleepModeNV"));
        sleep = reinterpret_cast<PFN_vkLatencySleepNV>(
            dld.vkGetDeviceProcAddr(logical, "vkLatencySleepNV"));
        set_marker = reinterpret_cast<PFN_vkSetLatencyMarkerNV>(
            dld.vkGetDeviceProcAddr(logical, "vkSetLatencyMarkerNV"));
        if (!set_sleep_mode || !sleep || !set_marker) {
            LOG_WARNING(Render_Vulkan, "Reflex ({}): the extension's functions are missing", Switch);
            return;
        }
        const VkSemaphoreTypeCreateInfo type_ci{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .pNext = nullptr,
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
            .initialValue = 0,
        };
        const VkSemaphoreCreateInfo ci{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = &type_ci,
            .flags = 0,
        };
        semaphore = device_.GetLogical().CreateSemaphore(ci);
        ready = true;
    }

    bool Ready() const {
        return ready;
    }

    /// The new swapchain: low latency mode on (boost with EDEN_NX2_REFLEX=2), no minimum interval
    /// (the driver's cap is left to it).
    void Enable(VkSwapchainKHR swapchain) {
        if (!ready) {
            return;
        }
        const VkLatencySleepModeInfoNV mode{
            .sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV,
            .pNext = nullptr,
            .lowLatencyMode = VK_TRUE,
            .lowLatencyBoost = Boost(std::getenv(Switch)) ? VK_TRUE : VK_FALSE,
            .minimumIntervalUs = 0,
        };
        const VkResult result = set_sleep_mode(*device->GetLogical(), swapchain, &mode);
        if (result != VK_SUCCESS) {
            LOG_WARNING(Render_Vulkan, "Reflex ({}): vkSetLatencySleepModeNV returned {}", Switch,
                        static_cast<int>(result));
            ready = false;
            return;
        }
        if (!logged) {
            logged = true;
            LOG_INFO(Render_Vulkan, "Reflex on (VK_NV_low_latency2; {})", Switch);
        }
    }

    /// Starts a frame: sleeps as the driver asks, then marks the simulation (it runs on other
    /// threads, so it is empty here) and the start of render submission.
    u64 BeginFrame(VkSwapchainKHR swapchain) {
        if (!ready) {
            return 0;
        }
        const u64 id = ++frame_id;
        const VkLatencySleepInfoNV info{
            .sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV,
            .pNext = nullptr,
            .signalSemaphore = *semaphore,
            .value = id,
        };
        if (sleep(*device->GetLogical(), swapchain, &info) == VK_SUCCESS) {
            // The driver signals the semaphore at the time it wants the frame to start.
            semaphore.Wait(id, SleepTimeoutNs);
        }
        Mark(swapchain, id, VK_LATENCY_MARKER_SIMULATION_START_NV);
        Mark(swapchain, id, VK_LATENCY_MARKER_SIMULATION_END_NV);
        Mark(swapchain, id, VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
        return id;
    }

    void Mark(VkSwapchainKHR swapchain, u64 id, VkLatencyMarkerNV marker) {
        if (!ready || id == 0) {
            return;
        }
        const VkSetLatencyMarkerInfoNV info{
            .sType = VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV,
            .pNext = nullptr,
            .presentID = id,
            .marker = marker,
        };
        set_marker(*device->GetLogical(), swapchain, &info);
    }

    u64 FrameId() const {
        return frame_id;
    }

private:
    static constexpr u64 SleepTimeoutNs = 100'000'000;

    const Device* device{};
    PFN_vkSetLatencySleepModeNV set_sleep_mode{};
    PFN_vkLatencySleepNV sleep{};
    PFN_vkSetLatencyMarkerNV set_marker{};
    vk::Semaphore semaphore;
    u64 frame_id{};
    bool ready{};
    bool logged{};
};

} // namespace Vulkan::Nx2Reflex
