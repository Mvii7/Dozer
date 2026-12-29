// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>

#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class MemoryAllocator;
class Scheduler;
struct HdrPresent;

class ShaderIndicatorPass {
public:
    explicit ShaderIndicatorPass(const Device& device, MemoryAllocator& allocator,
                                 Scheduler& scheduler, VkFormat frame_format);
    ~ShaderIndicatorPass();

    struct State {
        std::chrono::steady_clock::time_point last_frame_time{};
        std::chrono::steady_clock::time_point last_building_time{};
        float opacity = 0.0f;
        float angle = 0.0f;
        int last_build_count = 0;
        bool build_count_initialized = false;
        bool had_activity = false;
    };

    /// Advances fade/spinner animation state once per game frame. Returns true if visible.
    [[nodiscard]] bool Update(bool should_show, bool is_building, int build_count);

    /// Draws the pill at the current animation state into the frame.
    void Draw(Scheduler& scheduler, VkImage image, VkFramebuffer framebuffer, VkExtent2D extent,
              const HdrPresent& output, bool after_compute);

    [[nodiscard]] VkFormat Format() const noexcept {
        return format;
    }

    [[nodiscard]] const State& GetState() const noexcept {
        return state;
    }

    void SetState(const State& new_state) noexcept {
        state = new_state;
    }

private:
    struct PushConstants {
        float viewport_w;
        float viewport_h;
        float origin_x;
        float origin_y;
        float width;
        float height;
        float opacity;
        float angle;
        u32 encoding;
        float reference_white;
    };
    static_assert(sizeof(PushConstants) == 40);

    VkFormat format{};
    vk::DescriptorPool descriptor_pool;
    vk::DescriptorSetLayout descriptor_set_layout;
    vk::DescriptorSets descriptor_sets;
    vk::PipelineLayout pipeline_layout;
    vk::ShaderModule vertex_shader;
    vk::ShaderModule fragment_shader;
    vk::RenderPass render_pass;
    vk::Pipeline pipeline;
    vk::Sampler text_sampler;
    vk::Image text_image;
    vk::ImageView text_image_view;

    State state{};
};

} // namespace Vulkan
