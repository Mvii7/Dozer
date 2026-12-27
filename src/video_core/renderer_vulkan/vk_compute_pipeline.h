// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <optional>
#include <condition_variable>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/thread_worker.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCore {
class ShaderNotify;
}

namespace Vulkan {

class Device;
class PipelineCache;
class PipelineStatistics;
class RecordList;
class Scheduler;

class ComputePipeline {
public:
    explicit ComputePipeline(const Device& device, Scheduler& scheduler, vk::PipelineCache& pipeline_cache,
                             DescriptorPool& descriptor_pool,
                             GuestDescriptorQueue& guest_descriptor_queue,
                             DescriptorBufferRing& descriptor_buffer_ring,
                             Common::ThreadWorker* thread_worker,
                             PipelineStatistics* pipeline_statistics,
                             VideoCore::ShaderNotify* shader_notify, const Shader::Info& info,
                             vk::ShaderModule spv_module, u64 shader_hash);

    ComputePipeline& operator=(ComputePipeline&&) noexcept = delete;
    ComputePipeline(ComputePipeline&&) noexcept = delete;

    ComputePipeline& operator=(const ComputePipeline&) = delete;
    ComputePipeline(const ComputePipeline&) = delete;

    enum class ConfigureResult {
        Ready,
        Failed,
        Skipped, ///< Still compiling; its outputs keep what they held before.
    };

    struct BindHeader {
        const DescriptorUpdateEntry* descriptor_data{};
        VkDeviceSize descriptor_buffer_offset{};
        u32 descriptor_buffer_chunk{};
        bool is_rescaling{};
    };

    struct BindState {
        BindHeader header{};
        std::array<u32, NUM_TEXTURE_AND_IMAGE_SCALING_WORDS> rescaling_data{};
    };

    /// With unbuilt_policy, a dispatch whose pipeline is still compiling may be skipped when
    /// every output already holds GPU writes, or skip_unwritten is set
    /// (PipelineCache::WaitForUnbuiltDispatch).
    [[nodiscard]] ConfigureResult Configure(Tegra::Engines::KeplerCompute& kepler_compute,
                                            Tegra::MemoryManager& gpu_memory,
                                            Scheduler& scheduler, BufferCache& buffer_cache,
                                            TextureCache& texture_cache, BindState& bind_state,
                                            PipelineCache* unbuilt_policy = nullptr);

    /// EDEN_NX2_COMPUTE_TO_C: a dispatch as B sends it to C: this head, `entries` descriptor
    /// entries, then `handles` u32 pool indices (per texture its image and sampler, per storage
    /// image its image).
    struct StageDispatch {
        u64 seq{};
        ComputePipeline* pipeline{};
        RecordList* records{}; ///< B's Vulkan commands for it, null when there are none
        GPUVAddr tic_address{};
        GPUVAddr tsc_address{};
        u32 tic_limit{};
        u32 tsc_limit{};
        std::array<u32, 3> dim{};
        u32 entries{};
        u32 handles{};
        u32 reserved{};
    };
    static_assert(sizeof(StageDispatch) % sizeof(u64) == 0);
    static constexpr size_t StageEntryWords = sizeof(DescriptorUpdateEntry) / sizeof(u64);
    static_assert(sizeof(DescriptorUpdateEntry) % sizeof(u64) == 0);

    /// Whether a dispatch can't be split: still compiling, or texel buffers (their binds read C's
    /// image views).
    [[nodiscard]] bool SplitJoins() const noexcept;

    /// Whether it writes memory the buffer cache does not place.
    [[nodiscard]] bool WritesMemory() const noexcept;

    /// Whether it writes buffers, which may hold draw arguments or be read by the CPU.
    [[nodiscard]] bool WritesBuffers() const noexcept;

    /// B, inside a packet: Configure's buffer half. Sets head's pipeline and counts, and tail.
    void ConfigureBuffers(const Tegra::Engines::KeplerCompute& kepler_compute,
                          Tegra::MemoryManager& gpu_memory, BufferCache& buffer_cache,
                          StageDispatch& head, std::vector<u64>& tail);

    /// C: the rest of Configure.
    [[nodiscard]] ConfigureResult ConfigureTextures(const StageDispatch& head, const u64* tail,
                                                    Scheduler& scheduler,
                                                    TextureCache& texture_cache,
                                                    BindState& bind_state);

    /// Records compute pipeline and descriptor binding into `cmdbuf`. Returns false if the
    /// pipeline failed to build.
    bool RecordBind(vk::CommandBuffer cmdbuf, const BindHeader& bind,
                    const std::array<u32, NUM_TEXTURE_AND_IMAGE_SCALING_WORDS>* rescaling_data,
                    bool bind_descriptor_buffer);

    [[nodiscard]] bool IsBuilt() const noexcept {
        return is_built.load(std::memory_order::relaxed);
    }

    /// Waits up to timeout for the build; true if it is done.
    [[nodiscard]] bool WaitBuilt(std::chrono::microseconds timeout) {
        std::unique_lock lock{build_mutex};
        return build_condvar.wait_for(lock, timeout,
                                      [this] { return is_built.load(std::memory_order::relaxed); });
    }

    bool IsBound() const noexcept {
        return static_cast<bool>(pipeline);
    }

    [[nodiscard]] u64 ShaderHash() const noexcept {
        return shader_hash;
    }

    /// Whether the driver compile has begun on its worker (false while queued).
    [[nodiscard]] bool BuildStarted() const noexcept {
        return build_started.load(std::memory_order::relaxed);
    }

    /// When a dispatch was first skipped for want of the build (GPU thread only).
    std::optional<std::chrono::steady_clock::time_point> first_skip;

    /// Skip every dispatch while still compiling, whatever its outputs hold (GPU thread only).
    bool skip_unbuilt{};

    /// Skip dispatches while still compiling even if an output holds no GPU writes yet
    /// (EDEN_NX2_ASYNC_SKIP_COMPUTE, GPU thread only).
    bool skip_unwritten{};

    [[nodiscard]] bool UsesDescriptorBuffer() const noexcept {
        return uses_descriptor_buffer;
    }

    [[nodiscard]] bool UsesTextures() const noexcept {
        return !info.texture_buffer_descriptors.empty() || !info.image_buffer_descriptors.empty() ||
               !info.texture_descriptors.empty() || !info.image_descriptors.empty();
    }

    /// Counts dispatches skipped while this pipeline was still being translated.
    void NoteSkipsBefore(u32 count) noexcept {
        unwritten_skips += count;
    }

private:
    /// Logs the first dispatch after some with unwritten outputs were skipped. A program without
    /// this line never ran again: what it writes is missing.
    void NoteRunsAfterSkips();

    /// The image and sampler indices of one handle of `desc`, from guest memory.
    template <typename Desc>
    [[nodiscard]] std::pair<u32, u32> ReadHandle(
        const Desc& desc, u32 index, const Tegra::Engines::KeplerCompute& kepler_compute,
        Tegra::MemoryManager& gpu_memory) const;

    /// Configure's end, once every descriptor entry is in the guest queue.
    [[nodiscard]] ConfigureResult FinishBinds(Scheduler& scheduler,
                                              const RescalingPushConstant& rescaling,
                                              BindState& bind_state);

    [[nodiscard]] bool OutputsHoldGpuData(
        const BufferCache& buffer_cache, const TextureCache& texture_cache,
        std::span<const VideoCommon::ImageViewInOut> views) const;

    const Device& device;
    vk::PipelineCache& pipeline_cache;
    GuestDescriptorQueue& guest_descriptor_queue;
    DescriptorBufferRing& descriptor_buffer_ring;
    Shader::Info info;
    u64 shader_hash{};
    u32 num_descriptor_entries{};
    u32 num_texel_buffers{};

    VideoCommon::ComputeUniformBufferSizes uniform_buffer_sizes{};
    VideoCommon::ComputeStorageLayout storage_layout{};

    vk::ShaderModule spv_module;
    vk::DescriptorSetLayout descriptor_set_layout;
    bool uses_push_descriptor{false};
    bool uses_descriptor_buffer{false};
    bool can_memo_textures{false};
    DescriptorBufferLayout descriptor_buffer_layout;
    DescriptorAllocator descriptor_allocator;
    vk::PipelineLayout pipeline_layout;
    vk::DescriptorUpdateTemplate descriptor_update_template;
    vk::Pipeline pipeline;

    VideoCommon::SampledTextureMemo texture_memo;

    u32 unwritten_skips{}; ///< Skipped dispatches that had an output without GPU writes.

    std::condition_variable build_condvar;
    std::mutex build_mutex;
    std::atomic_bool is_built{false};
    std::atomic_bool build_started{false};
};

} // namespace Vulkan
