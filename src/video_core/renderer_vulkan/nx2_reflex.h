// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <shared_mutex>
#include <thread>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/nx2_reflex_active.h"
#include "common/nx2_slow_frame.h"
#include "video_core/vulkan_common/nx2_reflex_mode.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

// NVIDIA Reflex (Graphics, Advanced; EDEN_NX2_REFLEX=0/1/2 overrides it): On by default (Off or
// On + Boost), through VK_NV_low_latency2 on NVIDIA's driver. A frame is one guest frame: it
// begins right after the previous one was handed to the present manager (the GPU thread sleeps
// where the driver asks, which holds the guest back), is tagged with a present id that follows it
// through its queue submissions and its present, and its stages are marked: simulation (empty, it
// runs on guest threads), render submit (the GPU thread's draws up to the present manager's
// Present), present (the present thread). Lichii does the same through Streamline for DLSS-G.
namespace Vulkan::Nx2Reflex {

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
            LOG_WARNING(Render_Vulkan, "NVIDIA Reflex: the extension's functions are missing");
            Common::nx2_reflex_active.store(false);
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
        ready.store(true);
    }

    bool Ready() const {
        return ready.load();
    }

    /// The new swapchain: low latency mode on (boost with the On + Boost setting), no minimum
    /// interval (the FPS limit is kept by LimitFps, whose timing does not depend on the driver).
    void Enable(VkSwapchainKHR new_swapchain) {
        if (!Ready()) {
            return;
        }
        const VkLatencySleepModeInfoNV mode{
            .sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV,
            .pNext = nullptr,
            .lowLatencyMode = VK_TRUE,
            .lowLatencyBoost = Mode() == Settings::NvidiaReflex::OnBoost ? VK_TRUE : VK_FALSE,
            .minimumIntervalUs = 0,
        };
        const VkResult result = set_sleep_mode(*device->GetLogical(), new_swapchain, &mode);
        if (result != VK_SUCCESS) {
            LOG_WARNING(Render_Vulkan, "NVIDIA Reflex: vkSetLatencySleepModeNV returned {}",
                        static_cast<int>(result));
            ready.store(false);
            Common::nx2_reflex_active.store(false);
            return;
        }
        {
            std::unique_lock lock{mutex};
            swapchain = new_swapchain;
        }
        if (!logged) {
            logged = true;
            LOG_INFO(Render_Vulkan, "NVIDIA Reflex on{} (VK_NV_low_latency2)",
                     Mode() == Settings::NvidiaReflex::OnBoost ? " + Boost" : "");
        }
    }

    /// Before the swapchain is destroyed: waits for the calls using it and turns off low latency mode.
    void Disable() {
        std::unique_lock lock{mutex};
        if (swapchain != VK_NULL_HANDLE && Ready() && device != nullptr && set_sleep_mode != nullptr) {
            const VkLatencySleepModeInfoNV mode{
                .sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV,
                .pNext = nullptr,
                .lowLatencyMode = VK_FALSE,
                .lowLatencyBoost = VK_FALSE,
                .minimumIntervalUs = 0,
            };
            void(set_sleep_mode(*device->GetLogical(), swapchain, &mode));
        }
        swapchain = VK_NULL_HANDLE;
        begun_id.store(0);
    }

    /// Begins a guest frame, on the GPU thread: sleeps as the driver asks, then marks the
    /// simulation (it runs on other threads, so it is empty here) and the start of render
    /// submission. Returns the frame's present id (0: Reflex is not running).
    u64 BeginFrame() {
        if (!Ready()) {
            return 0;
        }
        const u64 id = ++frame_id;
        bool asked = false;
        {
            std::shared_lock lock{mutex};
            if (swapchain == VK_NULL_HANDLE) {
                return 0;
            }
            const VkLatencySleepInfoNV info{
                .sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV,
                .pNext = nullptr,
                .signalSemaphore = *semaphore,
                .value = id,
            };
            asked = sleep(*device->GetLogical(), swapchain, &info) == VK_SUCCESS;
        }
        const auto slept_from = std::chrono::steady_clock::now();
        if (asked) {
            // The driver signals the semaphore at the time it wants the frame to start. The wait
            // is outside the lock, so a swapchain recreation does not queue behind it.
            semaphore.Wait(id, SleepTimeoutNs);
        }
        NoteSleep(std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - slept_from)
                      .count());
        LimitFps();
        std::shared_lock lock{mutex};
        if (swapchain == VK_NULL_HANDLE) {
            return 0;
        }
        MarkLocked(id, VK_LATENCY_MARKER_SIMULATION_START_NV);
        MarkLocked(id, VK_LATENCY_MARKER_SIMULATION_END_NV);
        MarkLocked(id, VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
        begun_id.store(id);
        return id;
    }

    /// The present id of the frame being presented: the begun frame's, once; a frame without one
    /// (the first) gets the next id.
    u64 TakeId() {
        if (!Ready()) {
            return 0;
        }
        const u64 id = begun_id.exchange(0);
        return id != 0 ? id : ++frame_id;
    }

    void Mark(u64 id, VkLatencyMarkerNV marker) {
        if (!Ready() || id == 0) {
            return;
        }
        std::shared_lock lock{mutex};
        MarkLocked(id, marker);
    }

private:
    /// The driver's sleep per frame, logged every 600 frames: average and longest, in us.
    void NoteSleep(s64 us) {
        Common::Nx2SlowFrame::Add(Common::Nx2SlowFrame::Counter::ReflexNs,
                                  static_cast<u64>(us) * 1000);
        sleep_total_us += us;
        sleep_max_us = (std::max)(sleep_max_us, us);
        if (++sleep_frames == 600) {
            LOG_INFO(Render_Vulkan, "NVIDIA Reflex: last 600 frames slept {} us on average (max {})",
                     sleep_total_us / 600, sleep_max_us);
            sleep_frames = 0;
            sleep_total_us = 0;
            sleep_max_us = 0;
        }
    }

    /// The FPS limit setting: frames start 1 / limit apart on average. The schedule advances by
    /// the interval, not from a late frame's start: restarting it there made every slow frame's
    /// loss permanent and put the GPU thread to sleep while the game was behind. At most one
    /// interval is caught up.
    void LimitFps() {
        using Clock = std::chrono::steady_clock;
        const u32 fps = FpsLimit();
        if (fps == 0) {
            last_start = {};
            return;
        }
        const auto now = Clock::now();
        if (last_start == Clock::time_point{}) {
            last_start = now;
            return;
        }
        const auto interval = std::chrono::nanoseconds{1'000'000'000 / fps};
        const auto target = last_start + interval;
        last_start = (std::max)(target, now - interval);
        if (now >= target) {
            return;
        }
        Common::Nx2SlowFrame::Timer timer{Common::Nx2SlowFrame::Counter::LimiterNs};
        constexpr auto spin = std::chrono::milliseconds{1};
        if (now + spin < target) {
            std::this_thread::sleep_until(target - spin);
        }
        while (Clock::now() < target) {
            std::this_thread::yield();
        }
    }

    static constexpr u64 SleepTimeoutNs = 100'000'000;

    void MarkLocked(u64 id, VkLatencyMarkerNV marker) {
        if (swapchain == VK_NULL_HANDLE) {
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

    const Device* device{};
    PFN_vkSetLatencySleepModeNV set_sleep_mode{};
    PFN_vkLatencySleepNV sleep{};
    std::chrono::steady_clock::time_point last_start{}; ///< Scheduled, see LimitFps
    u32 sleep_frames{};
    s64 sleep_total_us{};
    s64 sleep_max_us{};
    PFN_vkSetLatencyMarkerNV set_marker{};
    vk::Semaphore semaphore;
    std::shared_mutex mutex;             ///< Shared by the calls using swapchain
    VkSwapchainKHR swapchain{};
    std::atomic<u64> frame_id{};
    std::atomic<u64> begun_id{};
    std::atomic<bool> ready{};
    bool logged{};
};

} // namespace Vulkan::Nx2Reflex
