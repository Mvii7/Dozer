// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <optional>

#include "common/logging.h"
#include "common/settings.h"
#include "video_core/dlss_mode.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_streamline_dlss.h"
#include "video_core/vulkan_common/streamline.h"
#include "video_core/vulkan_common/streamline_api.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace Vulkan {
namespace {

namespace Mode = VideoCommon::DlssMode;

constexpr VkFormat OUTPUT_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
// Streamline clears the output before DLSS writes it.
constexpr VkImageUsageFlags OUTPUT_USAGE = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;

constexpr VkImageSubresourceRange COLOR_RANGE{
    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
    .baseMipLevel = 0,
    .levelCount = 1,
    .baseArrayLayer = 0,
    .layerCount = 1,
};

// slEvaluateFeature returns eWarnOutOfVRAM after it has evaluated DLSS, when the VRAM budget is
// used up (commonInterface.cpp, slEvaluateFeatureInternal). The output is written; it is a warning.
bool Evaluated(sl::Result result) {
    return result == sl::Result::eOk || result == sl::Result::eWarnOutOfVRAM;
}

sl::DLSSMode ModeFor(Settings::NvidiaDlssQuality mode) {
    using Quality = Settings::NvidiaDlssQuality;
    switch (mode) {
    case Quality::Native:
        return sl::DLSSMode::eDLAA;
    case Quality::Quality:
        return sl::DLSSMode::eMaxQuality;
    case Quality::Balanced:
        return sl::DLSSMode::eBalanced;
    case Quality::Performance:
        return sl::DLSSMode::eMaxPerformance;
    case Quality::UltraPerformance:
        return sl::DLSSMode::eUltraPerformance;
    case Quality::Automatic:
        return sl::DLSSMode::eOff;
    }
    return sl::DLSSMode::eOff;
}

sl::DLSSPreset PresetFor(Settings::NvidiaDlssPreset preset) {
    using Preset = Settings::NvidiaDlssPreset;
    switch (preset) {
    case Preset::NvidiaDefault:
        return sl::DLSSPreset::eDefault;
    case Preset::E:
        return sl::DLSSPreset::ePresetE;
    case Preset::F:
        return sl::DLSSPreset::ePresetF;
    case Preset::J:
        return sl::DLSSPreset::ePresetJ;
    case Preset::K:
        return sl::DLSSPreset::ePresetK;
    case Preset::L:
        return sl::DLSSPreset::ePresetL;
    case Preset::M:
        return sl::DLSSPreset::ePresetM;
    }
    return sl::DLSSPreset::ePresetM;
}

sl::float4x4 Identity() {
    sl::float4x4 matrix;
    matrix.setRow(0, {1.0f, 0.0f, 0.0f, 0.0f});
    matrix.setRow(1, {0.0f, 1.0f, 0.0f, 0.0f});
    matrix.setRow(2, {0.0f, 0.0f, 1.0f, 0.0f});
    matrix.setRow(3, {0.0f, 0.0f, 0.0f, 1.0f});
    return matrix;
}

VkImageMemoryBarrier Barrier(VkImage image, VkImageAspectFlags aspect, VkAccessFlags src_access,
                             VkAccessFlags dst_access, VkImageLayout old_layout,
                             VkImageLayout new_layout) {
    return VkImageMemoryBarrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange{
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
}

sl::Resource Resource(VkImage image, VkImageView view, VkFormat format, VkImageLayout layout,
                      VkExtent2D size, VkImageUsageFlags usage) {
    sl::Resource resource{sl::ResourceType::eTex2d, image, nullptr, view,
                          static_cast<uint32_t>(layout)};
    resource.width = size.width;
    resource.height = size.height;
    resource.nativeFormat = static_cast<uint32_t>(format);
    resource.mipLevels = 1;
    resource.arrayLayers = 1;
    resource.flags = 0;
    resource.usage = usage;
    return resource;
}

sl::Resource Input(const StreamlineDlssUpscaler::Image& image) {
    return Resource(image.image, image.view, image.format, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    image.size, VK_IMAGE_USAGE_SAMPLED_BIT);
}

sl::DLSSOptions OptionsFor(VkExtent2D upscale_size, Settings::NvidiaDlssPreset preset_setting) {
    sl::DLSSOptions options{};
    options.outputWidth = upscale_size.width;
    options.outputHeight = upscale_size.height;
    options.colorBuffersHDR = sl::eTrue;
    options.useAutoExposure = sl::eTrue;
    const sl::DLSSPreset preset = PresetFor(preset_setting);
    options.dlaaPreset = preset;
    options.qualityPreset = preset;
    options.balancedPreset = preset;
    options.performancePreset = preset;
    options.ultraPerformancePreset = preset;
    options.ultraQualityPreset = preset;
    return options;
}

} // Anonymous namespace

StreamlineDlssUpscaler::StreamlineDlssUpscaler(const Device& device_, Scheduler& scheduler_,
                                               MemoryAllocator& memory_allocator_)
    : device{device_}, scheduler{scheduler_}, memory_allocator{memory_allocator_} {
    if (!Streamline::IsDlssAvailable()) {
        throw vk::Exception(VK_ERROR_FEATURE_NOT_PRESENT);
    }
    const sl::Result result = Streamline::GetApi().get_feature_function(
        sl::kFeatureDLSS, "slDLSSSetOptions", set_options);
    if (result != sl::Result::eOk || !set_options) {
        LOG_ERROR(Render_Vulkan, "Streamline's DLSS has no slDLSSSetOptions (result {})",
                  static_cast<int>(result));
        throw vk::Exception(VK_ERROR_FEATURE_NOT_PRESENT);
    }
    Streamline::GetApi().get_feature_function(sl::kFeatureDLSS, "slDLSSGetOptimalSettings",
                                              get_optimal_settings);
    if (!get_optimal_settings) {
        throw vk::Exception(VK_ERROR_FEATURE_NOT_PRESENT);
    }
    point_sampler = device.GetLogical().CreateSampler(VkSamplerCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .mipLodBias = 0.0f,
        .anisotropyEnable = VK_FALSE,
        .maxAnisotropy = 1.0f,
        .compareEnable = VK_FALSE,
        .compareOp = VK_COMPARE_OP_NEVER,
        .minLod = 0.0f,
        .maxLod = VK_LOD_CLAMP_NONE,
        .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        .unnormalizedCoordinates = VK_FALSE,
    });
}

StreamlineDlssUpscaler::~StreamlineDlssUpscaler() {
    // Not scheduler.Finish(): this runs when the renderer goes away, after the game's channels are
    // released, and a submit would touch their state. Nothing more gets recorded by then.
    void(device.GetLogical().WaitIdle());
    if (Streamline::IsDlssAvailable()) {
        Streamline::GetApi().free_resources(sl::kFeatureDLSS, sl::ViewportHandle{0u});
    }
}

bool StreamlineDlssUpscaler::SelectMode(const Config& config, VkExtent2D render_size) {
    const auto lock = Streamline::LockStreamline();
    const auto query_settings =
        reinterpret_cast<PFun_slDLSSGetOptimalSettings*>(get_optimal_settings);
    sl::DLSSOptions options = OptionsFor(config.upscale_size, config.preset);
    std::optional<Mode::Range> selected;
    const Mode::Extent render{render_size.width, render_size.height};
    const Mode::Extent output{config.upscale_size.width, config.upscale_size.height};
    const auto selection = Mode::Select(
        config.quality, render, output,
        [&](Settings::NvidiaDlssQuality candidate) -> std::optional<Mode::Range> {
            options.mode = ModeFor(candidate);
            sl::DLSSOptimalSettings optimal{};
            if (query_settings(options, optimal) != sl::Result::eOk) {
                return std::nullopt;
            }
            selected = Mode::Range{{optimal.renderWidthMin, optimal.renderHeightMin},
                                   {optimal.renderWidthMax, optimal.renderHeightMax}};
            return selected;
        });
    if (!selection.mode) {
        LOG_WARNING(Render_Vulkan, "No NVIDIA DLSS mode takes {}x{} -> {}x{}", render.width,
                    render.height, output.width, output.height);
        return false;
    }
    if (selection.fallback) {
        LOG_WARNING(Render_Vulkan, "NVIDIA DLSS mode {} does not take {}x{} -> {}x{}; using {}",
                    Settings::CanonicalizeEnum(config.quality), render.width, render.height,
                    output.width, output.height, Settings::CanonicalizeEnum(*selection.mode));
    }
    mode = *selection.mode;
    range = *selected; // the last one asked for is the one selected
    LOG_INFO(Render_Vulkan,
             "NVIDIA DLSS (Streamline): {}x{} -> {}x{}, mode {} ({}x{} to {}x{}), preset {}",
             render.width, render.height, output.width, output.height,
             Settings::CanonicalizeEnum(mode), range.min.width, range.min.height, range.max.width,
             range.max.height, Settings::CanonicalizeEnum(config.preset));
    return true;
}

void StreamlineDlssUpscaler::CreateOutput(VkExtent2D upscale_size) {
    output_image = memory_allocator.CreateImage(VkImageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = OUTPUT_FORMAT,
        .extent = {upscale_size.width, upscale_size.height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = OUTPUT_USAGE,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });
    output_view = device.GetLogical().CreateImageView(VkImageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = *output_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = OUTPUT_FORMAT,
        .components{},
        .subresourceRange = COLOR_RANGE,
    });
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([image = *output_image](vk::CommandBuffer cmdbuf) {
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                               Barrier(image, VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                       VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_GENERAL));
    });
    output_extent = upscale_size;
}

bool StreamlineDlssUpscaler::Upscale(const Inputs& in) {
    if (failed) {
        return false;
    }
    const Config config{
        .upscale_size = in.upscale_size,
        .quality = Settings::values.nvidia_dlss_quality.GetValue(),
        .preset = Settings::values.nvidia_dlss_preset.GetValue(),
        .depth_inverted = in.depth_inverted,
    };
    const auto same = [&config](const std::optional<Config>& other) {
        return other && other->upscale_size.width == config.upscale_size.width &&
               other->upscale_size.height == config.upscale_size.height &&
               other->quality == config.quality && other->preset == config.preset &&
               other->depth_inverted == config.depth_inverted;
    };
    if (same(rejected) && rejected_render_size.width == in.render_size.width &&
        rejected_render_size.height == in.render_size.height) {
        return false;
    }
    const bool changed =
        !same(active) || !Mode::Fits({in.render_size.width, in.render_size.height},
                                     {in.upscale_size.width, in.upscale_size.height}, mode, range);
    if (changed) {
        if (!SelectMode(config, in.render_size)) {
            rejected = config;
            rejected_render_size = in.render_size;
            return false;
        }
        if (active) {
            scheduler.Finish(); // the old feature and output may still be in use
            if (active->depth_inverted != config.depth_inverted) {
                // Streamline makes the feature again for a new mode, size or preset, but not for
                // this.
                const auto lock = Streamline::LockStreamline();
                Streamline::GetApi().free_resources(sl::kFeatureDLSS, sl::ViewportHandle{0u});
            }
        }
        active = config;
        if (!output_image || output_extent.width != in.upscale_size.width ||
            output_extent.height != in.upscale_size.height) {
            CreateOutput(in.upscale_size);
        }
    }

    sl::DLSSOptions options = OptionsFor(config.upscale_size, config.preset);
    options.mode = ModeFor(mode);

    // DLSS super resolution only reads the jitter, motion and depth conventions; the camera
    // fields are for frame generation.
    sl::Constants constants{};
    constants.cameraViewToClip = Identity();
    constants.clipToCameraView = Identity();
    constants.clipToLensClip = Identity();
    constants.clipToPrevClip = Identity();
    constants.prevClipToClip = Identity();
    constants.jitterOffset = {in.jitter[0], in.jitter[1]};
    constants.mvecScale = {in.motion_vector_scale[0], in.motion_vector_scale[1]};
    constants.cameraPinholeOffset = {0.0f, 0.0f};
    constants.cameraPos = {0.0f, 0.0f, 0.0f};
    constants.cameraUp = {0.0f, 1.0f, 0.0f};
    constants.cameraRight = {1.0f, 0.0f, 0.0f};
    constants.cameraFwd = {0.0f, 0.0f, 1.0f};
    constants.cameraNear = 0.1f;
    constants.cameraFar = 1000.0f;
    constants.cameraFOV = 1.0f;
    constants.cameraAspectRatio =
        static_cast<f32>(in.upscale_size.width) / static_cast<f32>(in.upscale_size.height);
    constants.depthInverted = in.depth_inverted ? sl::eTrue : sl::eFalse;
    constants.cameraMotionIncluded = sl::eTrue;
    constants.motionVectors3D = sl::eFalse;
    constants.reset = in.reset || changed ? sl::eTrue : sl::eFalse;
    constants.motionVectorsJittered = sl::eFalse;

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([this, in, options, changed, index = frame_index++, constants,
                      output_handle = *output_image,
                      output_view_handle = *output_view](vk::CommandBuffer cmdbuf) {
        constexpr VkAccessFlags WRITES =
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        const Streamline::Api& api = Streamline::GetApi();
        const sl::ViewportHandle viewport{0u};
        const char* stage = "slDLSSSetOptions";
        const auto evaluate = [&]() -> sl::Result {
            const auto lock = Streamline::LockStreamline();
            if (changed) {
                const auto set = reinterpret_cast<PFun_slDLSSSetOptions*>(set_options);
                if (const sl::Result result = set(viewport, options); result != sl::Result::eOk) {
                    return result;
                }
            }
            stage = "slGetNewFrameToken";
            sl::FrameToken* frame{};
            if (const sl::Result result = api.get_new_frame_token(frame, &index);
                result != sl::Result::eOk) {
                return result;
            }
            stage = "slSetConstants";
            if (const sl::Result result = api.set_constants(constants, *frame, viewport);
                result != sl::Result::eOk) {
                return result;
            }
            sl::Resource color = Input(in.color);
            sl::Resource depth = Input(in.depth);
            sl::Resource motion = Input(in.motion_vectors);
            sl::Resource output =
                Resource(output_handle, output_view_handle, OUTPUT_FORMAT, VK_IMAGE_LAYOUT_GENERAL,
                         in.upscale_size, OUTPUT_USAGE);
            const sl::Extent render_area{0, 0, in.render_size.width, in.render_size.height};
            const sl::Extent output_area{0, 0, in.upscale_size.width, in.upscale_size.height};
            constexpr auto lifecycle = sl::ResourceLifecycle::eValidUntilEvaluate;
            sl::ResourceTag color_tag{&color, sl::kBufferTypeScalingInputColor, lifecycle,
                                      &render_area};
            sl::ResourceTag depth_tag{&depth, sl::kBufferTypeDepth, lifecycle, &render_area};
            sl::ResourceTag motion_tag{&motion, sl::kBufferTypeMotionVectors, lifecycle,
                                       &render_area};
            sl::ResourceTag output_tag{&output, sl::kBufferTypeScalingOutputColor, lifecycle,
                                       &output_area};
            const sl::BaseStructure* inputs[] = {&viewport, &color_tag, &depth_tag, &motion_tag,
                                                 &output_tag};
            stage = "slEvaluateFeature";
            return api.evaluate_feature(sl::kFeatureDLSS, *frame, inputs,
                                        static_cast<u32>(std::size(inputs)),
                                        reinterpret_cast<sl::CommandBuffer*>(*cmdbuf));
        };

        // The inputs stay in GENERAL otherwise; DLSS reads them as sampled images.
        std::array<VkImageMemoryBarrier, 3> to_read;
        std::array<VkImageMemoryBarrier, 3> to_general;
        const std::array images{&in.color, &in.depth, &in.motion_vectors};
        for (size_t i = 0; i < images.size(); ++i) {
            to_read[i] = Barrier(images[i]->image, images[i]->barrier_aspect, WRITES,
                                 VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            to_general[i] = Barrier(images[i]->image, images[i]->barrier_aspect,
                                    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | WRITES,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_IMAGE_LAYOUT_GENERAL);
        }
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, {}, {}, to_read);
        const sl::Result result = evaluate();
        if (result == sl::Result::eWarnOutOfVRAM && !vram_warned.exchange(true)) {
            LOG_WARNING(Render_Vulkan, "NVIDIA DLSS: Streamline reports the VRAM budget is used "
                                       "up; DLSS stays on");
        }
        const bool evaluated = Evaluated(result);
        if (!evaluated) {
            if (!failed.exchange(true)) {
                LOG_ERROR(Render_Vulkan,
                          "NVIDIA DLSS: {} failed (Streamline result {}); using FSR 3.1 from now on",
                          stage, static_cast<int>(result));
            }
            // This frame's output is drawn all the same: clear it.
            cmdbuf.PipelineBarrier(
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                Barrier(output_handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
                        VK_IMAGE_LAYOUT_GENERAL));
            cmdbuf.ClearColorImage(output_handle, VK_IMAGE_LAYOUT_GENERAL, VkClearColorValue{},
                                   COLOR_RANGE);
        }
        const VkMemoryBarrier output_written{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = evaluated ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, output_written, {},
                               to_general);
    });
    // DLSS binds its own pipelines and descriptors on the command buffer.
    scheduler.InvalidateState();
    return true;
}

} // namespace Vulkan
