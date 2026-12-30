// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "video_core/renderer_vulkan/present/shader_indicator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <tuple>
#include <vector>

#include "video_core/host_shaders/vulkan_shader_indicator_frag_spv.h"
#include "video_core/host_shaders/vulkan_shader_indicator_vert_spv.h"
#include "video_core/renderer_vulkan/present/hdr_convert.h"
#include "video_core/renderer_vulkan/present/shader_indicator_sdf.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {

namespace {

using namespace std::chrono_literals;

constexpr float LOGICAL_WIDTH = 82.0f;
constexpr float LOGICAL_HEIGHT = 26.0f;
constexpr float SCREEN_MARGIN_X = 0.0f;
constexpr float SCREEN_MARGIN_Y = 0.0f;
constexpr float FADE_IN_SECONDS = 0.12f;
constexpr float FADE_OUT_SECONDS = 0.22f;
constexpr float TWO_PI = 6.28318530718f;
constexpr auto HOLD_DURATION = 2s;

} // namespace

ShaderIndicatorPass::ShaderIndicatorPass(const Device& device, MemoryAllocator& allocator,
                                         Scheduler& scheduler, VkFormat frame_format)
    : format{frame_format} {
    descriptor_set_layout = CreateWrappedDescriptorSetLayout(
        device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER}, VK_SHADER_STAGE_FRAGMENT_BIT);
    descriptor_pool = CreateWrappedDescriptorPool(device, 1, 1);
    descriptor_sets = CreateWrappedDescriptorSets(descriptor_pool, {*descriptor_set_layout});

    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(PushConstants),
    };

    pipeline_layout = device.GetLogical().CreatePipelineLayout(VkPipelineLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = descriptor_set_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });

    const VkExtent2D sdf_extent{SHADER_INDICATOR_SDF_WIDTH, SHADER_INDICATOR_SDF_HEIGHT};
    text_sampler = CreateWrappedSampler(device, VK_FILTER_LINEAR);
    text_image = CreateWrappedImage(allocator, sdf_extent, VK_FORMAT_R8_UNORM);
    UploadImage(device, allocator, scheduler, text_image, sdf_extent, VK_FORMAT_R8_UNORM,
                SHADER_INDICATOR_TEXT_SDF);
    text_image_view = CreateWrappedImageView(device, text_image, VK_FORMAT_R8_UNORM);

    std::vector<VkDescriptorImageInfo> image_infos;
    image_infos.reserve(1);
    const VkWriteDescriptorSet write = CreateWriteDescriptorSet(
        image_infos, *text_sampler, *text_image_view, descriptor_sets[0], 0);
    device.GetLogical().UpdateDescriptorSets(std::array{write}, {});

    vertex_shader = BuildShader(device, VULKAN_SHADER_INDICATOR_VERT_SPV);
    fragment_shader = BuildShader(device, VULKAN_SHADER_INDICATOR_FRAG_SPV);
    render_pass = CreateWrappedRenderPass(device, frame_format, VK_IMAGE_LAYOUT_GENERAL);
    pipeline = CreateWrappedCoverageBlendingPipeline(device, render_pass, pipeline_layout,
                                                     std::tie(vertex_shader, fragment_shader));
}

ShaderIndicatorPass::~ShaderIndicatorPass() = default;

bool ShaderIndicatorPass::Update(bool should_show, bool is_building, int build_count) {
    const auto now = std::chrono::steady_clock::now();
    float dt = 0.0f;
    const bool was_active = state.had_activity || state.opacity > 0.0f;
    if (was_active && state.last_frame_time.time_since_epoch().count() != 0) {
        dt = std::max(0.0f, std::chrono::duration<float>(now - state.last_frame_time).count());
    }
    state.last_frame_time = now;

    const bool started_new = state.build_count_initialized && build_count != state.last_build_count;
    state.last_build_count = build_count;
    state.build_count_initialized = true;

    if (!should_show) {
        state.opacity = 0.0f;
        state.had_activity = false;
        return false;
    }

    const bool building = is_building || started_new;
    if (building) {
        state.last_building_time = now;
        state.had_activity = true;
    }

    const bool active =
        building || (state.had_activity && (now - state.last_building_time) < HOLD_DURATION);
    if (!active && state.opacity <= 0.0f) {
        state.had_activity = false;
        return false;
    }

    if (active) {
        state.opacity = std::min(1.0f, state.opacity + dt / FADE_IN_SECONDS);
    } else {
        state.opacity = std::max(0.0f, state.opacity - dt / FADE_OUT_SECONDS);
    }

    if (state.opacity <= 0.001f) {
        state.opacity = 0.0f;
        return false;
    }

    state.angle = std::fmod(state.angle + dt * TWO_PI, TWO_PI);
    return true;
}

void ShaderIndicatorPass::Draw(Scheduler& scheduler, VkImage image, VkFramebuffer framebuffer,
                               VkExtent2D extent, const HdrPresent& output, bool after_compute) {
    if (state.opacity <= 0.0f) {
        return;
    }

    const float viewport_w = static_cast<float>(extent.width);
    const float viewport_h = static_cast<float>(extent.height);
    const float scale = std::clamp(viewport_h / 1080.0f, 1.0f, 3.0f);
    const float pill_w = LOGICAL_WIDTH * scale;
    const float pill_h = LOGICAL_HEIGHT * scale;
    const float margin_x = SCREEN_MARGIN_X * scale;
    const float margin_y = SCREEN_MARGIN_Y * scale;

    const PushConstants push{
        .viewport_w = viewport_w,
        .viewport_h = viewport_h,
        .origin_x = viewport_w - pill_w - margin_x,
        .origin_y = viewport_h - pill_h - margin_y,
        .width = pill_w,
        .height = pill_h,
        .opacity = state.opacity,
        .angle = state.angle,
        .encoding = static_cast<u32>(EncodingOf(output.color_space)),
        .reference_white = output.reference_white,
    };

    const VkRenderPass rp{*render_pass};
    const VkPipeline pipe{*pipeline};
    const VkPipelineLayout layout{*pipeline_layout};
    const VkDescriptorSet desc_set{descriptor_sets[0]};

    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        const VkPipelineStageFlags src_stage = after_compute
                                                   ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                                   : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        const VkAccessFlags src_access =
            after_compute ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        const VkImageMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = src_access,
            .dstAccessMask =
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange =
                {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
        };
        cmdbuf.PipelineBarrier(src_stage, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, {}, {},
                               barrier);
        BeginRenderPass(cmdbuf, rp, framebuffer, extent);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        cmdbuf.PushConstants(layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                             push);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, desc_set, {});
        cmdbuf.Draw(4, 1, 0, 0);
        cmdbuf.EndRenderPass();
    });
}

} // namespace Vulkan
