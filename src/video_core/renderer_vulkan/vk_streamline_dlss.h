// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// NVIDIA DLSS super resolution (through NVIDIA Streamline) in place of a game's DLSS evaluation.
// Ported from Lichii and Eglantine. NVIDIA's DLLs come from the user's PC; see
// vulkan_common/streamline.h.

#pragma once

#include <array>
#include <atomic>
#include <optional>

#include "common/common_types.h"
#include "video_core/dlss_mode.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class MemoryAllocator;
class Scheduler;

class StreamlineDlssUpscaler {
public:
    struct Image {
        VkImageView view;
        VkImage image;
        VkFormat format;
        VkExtent2D size;                   ///< The whole image; the render area is its top left.
        VkImageAspectFlags barrier_aspect; ///< Every aspect of the image's format.
    };

    struct Inputs {
        Image color;          ///< Jittered linear HDR colour.
        Image depth;          ///< Device depth (see depth_inverted).
        Image motion_vectors; ///< Motion to the previous frame.
        VkExtent2D render_size;
        VkExtent2D upscale_size;
        /// This frame's sample offset in render pixels, as the game hands its own DLSS.
        std::array<f32, 2> jitter;
        /// Turns a motion vector into a share of the screen.
        std::array<f32, 2> motion_vector_scale;
        bool reset;
        bool depth_inverted; ///< 1 is near and 0 far
    };

    /// Throws vk::Exception when Streamline has no DLSS for this device.
    explicit StreamlineDlssUpscaler(const Device& device, Scheduler& scheduler,
                                    MemoryAllocator& memory_allocator);
    ~StreamlineDlssUpscaler();

    /// Records one evaluation into the output image (RGBA16F at the upscale size, GENERAL layout).
    /// False when no DLSS mode takes these sizes, or after a failure (Failed()).
    bool Upscale(const Inputs& inputs);

    [[nodiscard]] bool Failed() const noexcept {
        return failed.load();
    }
    [[nodiscard]] VkImage OutputImage() const noexcept {
        return *output_image;
    }
    [[nodiscard]] VkImageView OutputView() const noexcept {
        return *output_view;
    }
    /// Nearest-neighbour clamp sampler (normalized coordinates), for reading the output.
    [[nodiscard]] VkSampler PointSampler() const noexcept {
        return *point_sampler;
    }

private:
    /// What the DLSS feature is created for. The render size is not part of it: a game may change
    /// it every frame within the mode's range.
    struct Config {
        VkExtent2D upscale_size;
        Settings::NvidiaDlssQuality quality;
        Settings::NvidiaDlssPreset preset;
        bool depth_inverted;
    };

    /// Finds a mode for the render size. False when there is none.
    bool SelectMode(const Config& config, VkExtent2D render_size);
    void CreateOutput(VkExtent2D upscale_size);

    const Device& device;
    Scheduler& scheduler;
    MemoryAllocator& memory_allocator;
    void* set_options{};          ///< slDLSSSetOptions
    void* get_optimal_settings{}; ///< slDLSSGetOptimalSettings

    std::optional<Config> active;
    Settings::NvidiaDlssQuality mode{};
    VideoCommon::DlssMode::Range range{}; ///< The render sizes the mode takes
    /// The last sizes no mode took, so they are not looked up every frame.
    std::optional<Config> rejected;
    VkExtent2D rejected_render_size{};

    u32 frame_index{};
    VkExtent2D output_extent{};
    vk::Image output_image;
    vk::ImageView output_view;
    vk::Sampler point_sampler;
    std::atomic<bool> failed{};
    std::atomic<bool> vram_warned{};
};

} // namespace Vulkan
