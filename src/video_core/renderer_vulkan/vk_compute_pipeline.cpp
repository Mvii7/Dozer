// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <optional>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <fmt/format.h>

#include "common/logging.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/memory_handle.h"
#include "video_core/nx2_pass_dump.h"

#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/pipeline_stats.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_notify.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "common/logging.h"
#include "common/settings.h"

namespace Vulkan {

using Shader::ImageBufferDescriptor;
using Shader::Backend::SPIRV::RESCALING_LAYOUT_WORDS_OFFSET;
using Tegra::Texture::TexturePair;

ComputePipeline::ComputePipeline(const Device& device_, Scheduler& scheduler, vk::PipelineCache& pipeline_cache_,
                                 DescriptorPool& descriptor_pool,
                                 GuestDescriptorQueue& guest_descriptor_queue_,
                                 DescriptorBufferRing& descriptor_buffer_ring_,
                                 Common::ThreadWorker* thread_worker,
                                 PipelineStatistics* pipeline_statistics,
                                 VideoCore::ShaderNotify* shader_notify, const Shader::Info& info_,
                                 vk::ShaderModule spv_module_, u64 shader_hash_)
    : device{device_},
      pipeline_cache(pipeline_cache_), guest_descriptor_queue{guest_descriptor_queue_},
      descriptor_buffer_ring{descriptor_buffer_ring_}, info{info_},
      shader_hash{shader_hash_}, spv_module(std::move(spv_module_)) {
    if (shader_notify) {
        shader_notify->MarkShaderBuilding();
    }
    std::copy_n(info.constant_buffer_used_sizes.begin(), uniform_buffer_sizes.size(),
                uniform_buffer_sizes.begin());
    num_descriptor_entries = NumDescriptorEntries(info);

    DescriptorLayoutBuilder builder{device};
    builder.Add(info, VK_SHADER_STAGE_COMPUTE_BIT);

    uses_push_descriptor = builder.CanUsePushDescriptor();
    uses_descriptor_buffer = builder.CanUseDescriptorBuffer() && descriptor_buffer_ring.IsValid();
    if (!info.texture_descriptors.empty() && info.texture_buffer_descriptors.empty() &&
        info.image_buffer_descriptors.empty() && info.image_descriptors.empty()) {
        size_t total_textures = 0;
        bool ok = true;
        for (const auto& desc : info.texture_descriptors) {
            // Handles read from memory (memory_offset) are not the constant buffer words the
            // memo compares.
            if (desc.has_secondary || desc.memory_offset != ~0U) {
                ok = false;
                break;
            }
            total_textures += desc.count;
        }
        can_memo_textures = ok && total_textures > 0 && total_textures <= 160;
    }
    descriptor_set_layout =
        builder.CreateDescriptorSetLayout(uses_push_descriptor, uses_descriptor_buffer);
    if (uses_descriptor_buffer) {
        descriptor_buffer_layout = builder.MakeDescriptorBufferLayout(*descriptor_set_layout);
        if (!descriptor_buffer_ring.CanAllocate(descriptor_buffer_layout.size)) {
            LOG_DEBUG(Render_Vulkan,
                        "Compute shader {:016X} needs {} descriptor bytes per dispatch, falling "
                        "back to sets",
                        shader_hash, descriptor_buffer_layout.size);
            uses_descriptor_buffer = false;
            descriptor_buffer_layout = {};
            descriptor_set_layout = builder.CreateDescriptorSetLayout(false);
        }
    }
    pipeline_layout = builder.CreatePipelineLayout(*descriptor_set_layout);
    if (!uses_descriptor_buffer) {
        descriptor_update_template =
            builder.CreateTemplate(*descriptor_set_layout, *pipeline_layout, uses_push_descriptor);
        if (!uses_push_descriptor) {
            descriptor_allocator =
                descriptor_pool.Allocator(device, scheduler, *descriptor_set_layout, info);
        }
    }

    const bool on_parallel_worker{thread_worker != nullptr};
    auto func{[this, shader_notify, pipeline_statistics, on_parallel_worker] {
        std::optional<PipelineStats::ScopedRole> stats_role;
        if (on_parallel_worker) {
            stats_role.emplace(PipelineStats::Role::Par);
        }
        const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup_size_ci{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
            .pNext = nullptr,
            .requiredSubgroupSize = GuestWarpSize,
        };
        // Only warp-level ops observe the subgroup size. Forcing 32 on other shaders makes Intel
        // compile SIMD32, which can spill a register-heavy kernel for minutes (Mario Kart World).
        const bool uses_warp_ops = info.uses_subgroup_vote || info.uses_subgroup_invocation_id ||
                                   info.uses_subgroup_shuffles || info.uses_subgroup_mask ||
                                   info.uses_quad_shuffles || info.uses_fswzadd;
        VkPipelineCreateFlags flags{};
        if (device.IsKhrPipelineExecutablePropertiesEnabled() && Settings::values.renderer_debug.GetValue()) {
            flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
        }
        if (uses_descriptor_buffer) {
            flags |= VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        }
        const VkComputePipelineCreateInfo compute_ci{
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext = nullptr,
            .flags = flags,
            .stage{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = device.IsExtSubgroupSizeControlSupported() && uses_warp_ops
                             ? &subgroup_size_ci
                             : nullptr,
                .flags = 0,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = *spv_module,
                .pName = "main",
                .pSpecializationInfo = nullptr,
            },
            .layout = *pipeline_layout,
            .basePipelineHandle = 0,
            .basePipelineIndex = 0,
        };
        try {
            const PipelineStats::ScopedTimer stats_timer{PipelineStats::Kind::Compute,
                                                         PipelineStats::Stage::Driver};
            pipeline = device.GetLogical().CreateComputePipeline(compute_ci, *pipeline_cache);
        } catch (const vk::Exception& exception) {
            LOG_CRITICAL(Render_Vulkan, "Adreno rejected compute shader {:016X}: {}", shader_hash,
                         exception.what());
            std::scoped_lock lock{build_mutex};
            is_built = true;
            build_condvar.notify_all();
            if (shader_notify) {
                shader_notify->MarkShaderComplete();
            }
            return;
        }

        // Log compute pipeline creation
        if (GPU::Logging::IsActive()) {
            GPU::Logging::GPULogger::GetInstance().LogPipelineStateChange(
                "ComputePipeline created"
            );
        }

        if (pipeline_statistics) {
            pipeline_statistics->Collect(device, *pipeline);
        }
        std::scoped_lock lock{build_mutex};
        is_built = true;
        build_condvar.notify_all();
        if (shader_notify) {
            shader_notify->MarkShaderComplete();
        }
    }};
    if (thread_worker) {
        thread_worker->QueueWork(std::move(func));
    } else {
        func();
    }
}

bool ComputePipeline::OutputsHoldGpuData(const BufferCache& buffer_cache,
                                         const TextureCache& texture_cache,
                                         std::span<const VideoCommon::ImageViewInOut> views) const {
    if (!buffer_cache.ComputeWritesHoldGpuData()) {
        return false;
    }
    // Storage images come last in views (Configure's order).
    size_t index = views.size();
    for (const auto& desc : info.image_descriptors) {
        index -= desc.count;
    }
    for (const auto& desc : info.image_descriptors) {
        for (u32 i = 0; i < desc.count; ++i, ++index) {
            if (desc.is_written && !texture_cache.HoldsGpuData(views[index].id)) {
                return false;
            }
        }
    }
    return true;
}

ComputePipeline::ConfigureResult ComputePipeline::Configure(
    Tegra::Engines::KeplerCompute& kepler_compute, Tegra::MemoryManager& gpu_memory,
    Scheduler& scheduler, BufferCache& buffer_cache, TextureCache& texture_cache,
    BindState& bind_state, PipelineCache* unbuilt_policy) {
    guest_descriptor_queue.Acquire(scheduler, num_descriptor_entries, uses_descriptor_buffer);

    buffer_cache.SetComputeUniformBufferState(info.constant_buffer_mask, &uniform_buffer_sizes);
    buffer_cache.UnbindComputeStorageBuffers();
    size_t ssbo_index{};
    for (const auto& desc : info.storage_buffers_descriptors) {
        ASSERT(desc.count == 1);
        buffer_cache.BindComputeStorageBuffer(ssbo_index, desc.cbuf_index, desc.cbuf_offset,
                                              desc.is_written, desc.indirect_offset,
                                              desc.indirect_offset2);
        if (Tegra::Engines::g_nx2_trace_draws_after_upscale > 0) {
            const auto& binding{buffer_cache.ComputeStorageBufferBinding(ssbo_index)};
            LOG_INFO(HW_GPU, "  ssbo [{}] c{}+{:#x} ind {:#x}/{:#x} w{}: {:#x} size {:#x}",
                     ssbo_index, desc.cbuf_index, desc.cbuf_offset, desc.indirect_offset,
                     desc.indirect_offset2, desc.is_written ? 1 : 0, binding.gpu_addr,
                     binding.size);
        }
        ++ssbo_index;
    }

    buffer_cache.UnbindComputeTextureBuffers();
    boost::container::small_vector<VideoCommon::ImageViewInOut, 160> views;
    boost::container::small_vector<VideoCommon::SamplerId, 96> samplers;

    const bool uses_textures = UsesTextures();
    if (uses_textures) {
        texture_cache.SynchronizeDescriptors(true);

        const auto& qmd{kepler_compute.launch_description};
        const auto& cbufs{qmd.const_buffer_config};
        const bool via_header_index{qmd.linked_tsc != 0};
        static const bool texture_memo_enabled = [] {
            const char* value = std::getenv("EDEN_NX2_TEXTURE_MEMO");
            return value == nullptr || value[0] != '0';
        }();
        // Traced dispatches log their views, which the memo skips.
        const bool use_memo = can_memo_textures && texture_memo_enabled &&
                              Tegra::Engines::g_nx2_trace_draws_after_upscale <= 0;
        bool memo_hit = false;
        if (use_memo) {
            boost::container::small_vector<GPUVAddr, 160> handle_addresses;
            for (const auto& desc : info.texture_descriptors) {
                ASSERT(((qmd.const_buffer_enable_mask >> desc.cbuf_index) & 1) != 0);
                const GPUVAddr base = cbufs[desc.cbuf_index].Address() + desc.cbuf_offset;
                for (u32 index = 0; index < desc.count; ++index) {
                    handle_addresses.push_back(base + (index << desc.size_shift));
                }
            }
            views.resize(handle_addresses.size());
            samplers.resize(handle_addresses.size());
            memo_hit = texture_cache.ResolveMemoizedTextures(
                texture_memo, handle_addresses, views, samplers, true);
            if (!memo_hit) {
                views.clear();
                samplers.clear();
                boost::container::small_vector<VideoCommon::TextureHandleRead, 160> reads;
                reads.reserve(handle_addresses.size());
                u32 prev_sampler_index = ~u32{0};
                VideoCommon::SamplerId prev_sampler{};
                for (const GPUVAddr addr : handle_addresses) {
                    const u32 raw = gpu_memory.Read<u32>(addr);
                    reads.push_back({.address = addr, .raw = raw});
                    const auto handle = TexturePair(raw, via_header_index);
                    views.push_back({handle.first});
                    if (handle.second != prev_sampler_index) {
                        prev_sampler_index = handle.second;
                        prev_sampler = texture_cache.GetSamplerId(handle.second, true);
                    }
                    samplers.push_back(prev_sampler);
                }
                texture_cache.FillImageViews(std::span(views.data(), views.size()), true);
                texture_cache.MemoizeTextures(texture_memo, reads, views, samplers, true);
            }
        }
        if (!use_memo) {
            const auto read_handle{[&](const auto& desc, u32 index) {
                ASSERT(((qmd.const_buffer_enable_mask >> desc.cbuf_index) & 1) != 0);
                const u32 index_offset{index << desc.size_shift};
                const u32 offset{desc.cbuf_offset + index_offset};
                const GPUVAddr addr{cbufs[desc.cbuf_index].Address() + offset};
                if constexpr (requires { desc.memory_offset; }) {
                    GPUVAddr secondary_addr{};
                    if constexpr (requires { desc.has_secondary; }) {
                        secondary_addr = cbufs[desc.secondary_cbuf_index].Address() +
                                         desc.secondary_cbuf_offset + index_offset;
                    }
                    if (const std::optional<u32> handle{VideoCommon::MemoryHandle(
                            desc, addr, secondary_addr, index_offset,
                            [&](GPUVAddr at) { return gpu_memory.Read<u32>(at); },
                            [&](GPUVAddr at) { return gpu_memory.Read<u64>(at); })}) {
                        static std::atomic<int> logged{};
                        if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
                            LOG_INFO(Render_Vulkan,
                                     "Compute handle from memory: cbuf{}+{:#x} -> {:#x}+{:#x} = {:#x}",
                                     desc.cbuf_index, offset, gpu_memory.Read<u64>(addr),
                                     desc.memory_offset, *handle);
                        }
                        return TexturePair(*handle, via_header_index);
                    }
                }
                if constexpr (std::is_same_v<decltype(desc), const Shader::TextureDescriptor&> ||
                              std::is_same_v<decltype(desc), const Shader::TextureBufferDescriptor&>) {
                    if (desc.has_secondary) {
                        ASSERT(((qmd.const_buffer_enable_mask >> desc.secondary_cbuf_index) & 1) != 0);
                        const u32 secondary_offset{desc.secondary_cbuf_offset + index_offset};
                        const GPUVAddr separate_addr{cbufs[desc.secondary_cbuf_index].Address() +
                                                     secondary_offset};
                        const u32 lhs_raw{gpu_memory.Read<u32>(addr) << desc.shift_left};
                        const u32 rhs_raw{gpu_memory.Read<u32>(separate_addr)
                                          << desc.secondary_shift_left};
                        return TexturePair(lhs_raw | rhs_raw, via_header_index);
                    }
                }
                return TexturePair(gpu_memory.Read<u32>(addr), via_header_index);
            }};
            const auto add_image{[&](const auto& desc, bool blacklist) {
                for (u32 index = 0; index < desc.count; ++index) {
                    const auto handle{read_handle(desc, index)};
                    views.push_back({
                        .index = handle.first,
                        .blacklist = blacklist,
                        .id = {},
                    });
                }
            }};
            for (const auto& desc : info.texture_buffer_descriptors) {
                add_image(desc, false);
            }
            for (const auto& desc : info.image_buffer_descriptors) {
                add_image(desc, false);
            }
            u32 prev_sampler_index = ~u32{0};
            VideoCommon::SamplerId prev_sampler{};
            for (const auto& desc : info.texture_descriptors) {
                for (u32 index = 0; index < desc.count; ++index) {
                    const auto handle{read_handle(desc, index)};
                    views.push_back({handle.first});
                    if (handle.second != prev_sampler_index) {
                        prev_sampler_index = handle.second;
                        prev_sampler = texture_cache.GetSamplerId(handle.second, true);
                    }
                    samplers.push_back(prev_sampler);
                }
            }
            for (const auto& desc : info.image_descriptors) {
                add_image(desc, desc.is_written);
            }
            texture_cache.FillImageViews(std::span(views.data(), views.size()), true);
            if (Tegra::Engines::g_nx2_trace_draws_after_upscale > 0) {
                std::string bound;
                for (size_t i = 0; i < views.size() && i < 32; ++i) {
                    if (!views[i].id || views[i].id == VideoCommon::NULL_IMAGE_VIEW_ID) {
                        bound += fmt::format(" [{}] {:#x} null", i, views[i].index);
                        continue;
                    }
                    const auto& view{texture_cache.GetImageView(views[i].id)};
                    bound += fmt::format(" [{}] {:#x} {:#x} {}x{}x{} f{:#x}", i, views[i].index,
                                         view.gpu_addr, view.size.width, view.size.height,
                                         view.size.depth, static_cast<u32>(view.format));
                }
                LOG_INFO(HW_GPU, "  bound:{}", bound);
                // Storage images come last in views: read back what the traced dispatch wrote.
                size_t view_index = views.size();
                for (const auto& desc : info.image_descriptors) {
                    view_index -= desc.count;
                }
                for (const auto& desc : info.image_descriptors) {
                    for (u32 i = 0; i < desc.count; ++i, ++view_index) {
                        if (!desc.is_written) {
                            continue;
                        }
                        const auto& view{texture_cache.GetImageView(views[view_index].id)};
                        Tegra::Engines::Nx2RecordTracedImage(view.gpu_addr, view.size.width,
                                                             view.size.height * view.size.depth,
                                                             static_cast<u32>(view.format));
                        if (VideoCommon::Nx2PassDump::Enabled()) {
                            const auto& image_info{texture_cache.GetImageInfo(view.image_id)};
                            const bool linear{image_info.type == VideoCommon::ImageType::Linear};
                            VideoCommon::Nx2PassDump::Add({
                                .address = view.gpu_addr,
                                .width = view.size.width,
                                .height = view.size.height,
                                .format = view.format,
                                .block_height = linear ? 0 : image_info.block.height,
                                .block_depth = linear ? 0 : image_info.block.depth,
                                .pitch_linear = linear,
                                .depth = image_info.type == VideoCommon::ImageType::e3D
                                             ? view.size.depth
                                             : 1U,
                            });
                        }
                    }
                }
            }


            size_t index{};
            const auto add_buffer{[&](const auto& desc) {
                constexpr bool is_image =
                    std::is_same_v<decltype(desc), const ImageBufferDescriptor&>;
                for (u32 i = 0; i < desc.count; ++i) {
                    bool is_written{false};
                    if constexpr (is_image) {
                        is_written = desc.is_written;
                    }
                    ImageView& image_view = texture_cache.GetImageView(views[index].id);
                    PixelFormat format{image_view.format};
                    if constexpr (is_image) {
                        if (const auto explicit_format{PixelFormatFromImageFormat(desc.format)}) {
                            format = *explicit_format;
                        }
                    }
                    buffer_cache.BindComputeTextureBuffer(index, image_view.GpuAddr(),
                                                          image_view.BufferSize(), format,
                                                          is_written, is_image);
                    ++index;
                }
            }};
            std::ranges::for_each(info.texture_buffer_descriptors, add_buffer);
            std::ranges::for_each(info.image_buffer_descriptors, add_buffer);
        }
    }

    buffer_cache.UpdateComputeBuffers();
    // Asked before BindHostComputeBuffers and PushImageDescriptors mark the outputs written.
    if (unbuilt_policy && !IsBuilt() &&
        OutputsHoldGpuData(buffer_cache, texture_cache, std::span(views.data(), views.size())) &&
        !unbuilt_policy->WaitForUnbuiltDispatch(*this)) {
        return ConfigureResult::Skipped;
    }
    buffer_cache.BindHostComputeBuffers();

    RescalingPushConstant rescaling;
    if (uses_textures) {
        const VideoCommon::SamplerId* samplers_it{samplers.data()};
        const VideoCommon::ImageViewInOut* views_it{views.data()};
        PushImageDescriptors(texture_cache, guest_descriptor_queue, info, rescaling, samplers_it,
                             views_it);
    }

    if (!is_built.load(std::memory_order::relaxed)) {
        // Wait for the pipeline to be built
        scheduler.Record([this](vk::CommandBuffer) {
            std::unique_lock lock{build_mutex};
            build_condvar.wait(lock, [this] { return is_built.load(std::memory_order::relaxed); });
        });
    }

    // Log compute pipeline binding
    if (GPU::Logging::IsActive() &&
        Settings::values.gpu_log_vulkan_calls.GetValue()) {
        GPU::Logging::GPULogger::GetInstance().LogPipelineBind(true, "compute pipeline");
    }

    const DescriptorUpdateEntry* const descriptor_data{guest_descriptor_queue.UpdateData()};
    VkDeviceSize descriptor_buffer_offset{};
    u32 descriptor_buffer_chunk{};
    if (uses_descriptor_buffer) {
        const DescriptorBufferRing::Allocation alloc{
            descriptor_buffer_ring.Allocate(scheduler, descriptor_buffer_layout.size)};
        if (!alloc.host) {
            LOG_DEBUG(Render_Vulkan, "Failed to reserve descriptor memory, skipping dispatch");
            return ConfigureResult::Failed;
        }
        WriteDescriptorBuffer(device, descriptor_buffer_layout, descriptor_data, alloc.host);
        descriptor_buffer_offset = alloc.offset;
        descriptor_buffer_chunk = alloc.chunk;
    }

    const bool is_rescaling = !info.texture_descriptors.empty() || !info.image_descriptors.empty();
    bind_state.header = BindHeader{
        .descriptor_data = descriptor_data,
        .descriptor_buffer_offset = descriptor_buffer_offset,
        .descriptor_buffer_chunk = descriptor_buffer_chunk,
        .is_rescaling = is_rescaling,
    };
    if (is_rescaling) {
        bind_state.rescaling_data = rescaling.Data();
    }
    return ConfigureResult::Ready;
}

bool ComputePipeline::RecordBind(
    vk::CommandBuffer cmdbuf, const BindHeader& bind,
    const std::array<u32, NUM_TEXTURE_AND_IMAGE_SCALING_WORDS>* rescaling_data,
    bool bind_descriptor_buffer) {
    if (bind_descriptor_buffer) {
        const VkDescriptorBufferBindingInfoEXT binding_info{
            descriptor_buffer_ring.BindingInfo(bind.descriptor_buffer_chunk)};
        cmdbuf.BindDescriptorBuffersEXT(binding_info);
    }
    if (!pipeline) {
        return false;
    }
    cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline);
    if (!descriptor_set_layout) {
        return true;
    }
    if (bind.is_rescaling && rescaling_data != nullptr) {
        cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                             RESCALING_LAYOUT_WORDS_OFFSET, sizeof(*rescaling_data),
                             rescaling_data->data());
    }
    if (uses_descriptor_buffer) {
        const u32 buffer_index{};
        cmdbuf.SetDescriptorBufferOffsetsEXT(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline_layout, 0,
                                             buffer_index, bind.descriptor_buffer_offset);
    } else if (uses_push_descriptor) {
        cmdbuf.PushDescriptorSetWithTemplateKHR(*descriptor_update_template, *pipeline_layout, 0,
                                                bind.descriptor_data);
    } else {
        const VkDescriptorSet descriptor_set{descriptor_allocator.Commit()};
        const vk::Device& dev{device.GetLogical()};
        dev.UpdateDescriptorSet(descriptor_set, *descriptor_update_template, bind.descriptor_data);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline_layout, 0,
                                  descriptor_set, nullptr);
    }
    return true;
}

} // namespace Vulkan
