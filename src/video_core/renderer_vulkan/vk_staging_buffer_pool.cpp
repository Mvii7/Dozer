// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <fmt/ranges.h>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/bit_util.h"
#include "common/common_types.h"
#include "common/literals.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {
namespace {

using namespace Common::Literals;

// Maximum potential alignment of a Vulkan buffer
constexpr VkDeviceSize MAX_ALIGNMENT = 256;

// Stream buffer size in bytes
// *NIX drivers are more sensitive to increased buffers for streaming.
// Windows ones however, can intake bigger buffers and generally do not OOM.
// - GTX 960 on Windows will not OOM with 256mib
// - GT 1030 on ^NIX will OOM with 256mib
#if defined(__FreeBSD__)
constexpr VkDeviceSize MAX_STREAM_BUFFER_SIZE = 128_MiB;
#else
constexpr VkDeviceSize MAX_STREAM_BUFFER_SIZE = 256_MiB;
#endif

size_t GetStreamBufferSize(const Device& device) {
    if (!device.HasDebuggingToolAttached()) {
        return MAX_STREAM_BUFFER_SIZE;
    }

    VkDeviceSize size{0};
    bool has_device_local_host_visible_heap{};
    ForEachDeviceLocalHostVisibleHeap(device, [&size, &has_device_local_host_visible_heap](
                                                  size_t index, VkMemoryHeap& heap) {
        has_device_local_host_visible_heap = true;
        size = (std::max)(size, heap.size);
    });
    if (has_device_local_host_visible_heap) {
        // If rebar is not supported, cut the max heap size to 40%. This will allow 2 captures to be
        // loaded at the same time in RenderDoc. If rebar is supported, this shouldn't be an issue
        // as the heap will be much larger.
        if (size <= MAX_STREAM_BUFFER_SIZE) {
            size = size * 40 / 100;
        }
    } else {
        size = MAX_STREAM_BUFFER_SIZE;
    }
    return (std::min)(Common::AlignUp(size, MAX_ALIGNMENT), MAX_STREAM_BUFFER_SIZE);
}
} // Anonymous namespace

StagingBufferPool::StagingBufferPool(const Device& device_, MemoryAllocator& memory_allocator_,
                                     Scheduler& scheduler_)
    : device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_},
      stream_buffer_size{GetStreamBufferSize(device)}, region_size{stream_buffer_size /
                                                                   StagingBufferPool::NUM_SYNCS} {
    region_epochs[0] = 1;
    VkBufferCreateInfo stream_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = stream_buffer_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (device.IsExtTransformFeedbackSupported()) {
        stream_ci.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        stream_ci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    stream_buffer = memory_allocator.CreateBuffer(stream_ci, MemoryUsage::Stream);
    if (device.HasDebuggingToolAttached()) {
        stream_buffer.SetObjectNameEXT("Stream Buffer");
    }
    if (device.IsBufferDeviceAddressSupported()) {
        stream_buffer_address = device.GetLogical().GetBufferDeviceAddress(*stream_buffer);
    }
    stream_pointer = stream_buffer.Mapped();
    ASSERT_MSG(!stream_pointer.empty(), "Stream buffer must be host visible!");
}

StagingBufferPool::~StagingBufferPool() = default;

StagingBufferRef StagingBufferPool::Request(size_t size, MemoryUsage usage, bool deferred) {
    if (!deferred && usage == MemoryUsage::Upload && size <= region_size) {
        return GetStreamBuffer(size);
    }
    return GetStagingBuffer(size, usage, deferred);
}

void StagingBufferPool::FreeDeferred(StagingBufferRef& ref) {
    auto& entries = GetCache(ref.usage)[ref.log2_level].entries;
    const auto is_this_one = [&ref](const StagingBuffer& entry) {
        return entry.index == ref.index;
    };
    auto it = std::find_if(entries.begin(), entries.end(), is_this_one);
    ASSERT(it != entries.end());
    ASSERT(it->deferred);
    it->tick = scheduler.CurrentTick();
    it->deferred = false;
}

void StagingBufferPool::TickFrame() {
    current_delete_level = (current_delete_level + 1) % NUM_LEVELS;

    ReleaseCache(MemoryUsage::DeviceLocal);
    ReleaseCache(MemoryUsage::Upload);
    ReleaseCache(MemoryUsage::Download);
}

bool StagingBufferPool::IsStreamRangeReusable(VkDeviceSize offset, size_t size, u64 epoch0,
                                              u64 epoch1) const noexcept {
    if (size == 0 || epoch0 == 0 || offset + size > stream_buffer_size) {
        return false;
    }
    const size_t r0 = Region(static_cast<size_t>(offset));
    const size_t r1 = Region(static_cast<size_t>(offset + size - 1));
    if (region_epochs[r0] != epoch0 || region_epochs[r1] != epoch1) {
        return false;
    }
    const size_t cur = Region(iterator);
    const size_t lag = (cur + NUM_SYNCS - r0) % NUM_SYNCS;
    return lag <= MAX_REUSE_REGION_LAG;
}

void StagingBufferPool::TouchStreamRange(VkDeviceSize offset, size_t size) noexcept {
    if (size == 0 || offset + size > stream_buffer_size) {
        return;
    }
    const u64 current_tick = scheduler.CurrentTick();
    const size_t r0 = Region(static_cast<size_t>(offset));
    const size_t r1 = Region(static_cast<size_t>(offset + size - 1));
    if (sync_ticks[r0] < current_tick) {
        sync_ticks[r0] = current_tick;
    }
    if (r1 != r0 && sync_ticks[r1] < current_tick) {
        sync_ticks[r1] = current_tick;
    }
}

StagingBufferRef StagingBufferPool::GetStreamBuffer(size_t size) {
    const size_t prev_free_region = Region(free_iterator);
    if (AreRegionsActive(prev_free_region + 1,
                         (std::min)(Region(iterator + size) + 1, NUM_SYNCS))) {
        // Avoid waiting for the previous usages to be free
        return GetStagingBuffer(size, MemoryUsage::Upload);
    }
    const u64 current_tick = scheduler.CurrentTick();
    std::fill(sync_ticks.begin() + Region(used_iterator), sync_ticks.begin() + Region(iterator),
              current_tick);
    used_iterator = iterator;
    free_iterator = (std::max)(free_iterator, iterator + size);

    if (iterator + size >= stream_buffer_size) {
        std::fill(sync_ticks.begin() + Region(used_iterator), sync_ticks.begin() + NUM_SYNCS,
                  current_tick);
        used_iterator = 0;
        iterator = 0;
        free_iterator = size;
        const size_t wrap_end = (std::min)(Region(size), NUM_SYNCS - 1);
        for (size_t r = 0; r <= wrap_end; ++r) {
            ++region_epochs[r];
        }

        if (AreRegionsActive(0, Region(size) + 1)) {
            // Avoid waiting for the previous usages to be free
            return GetStagingBuffer(size, MemoryUsage::Upload);
        }
    } else {
        const size_t new_free_region = (std::min)(Region(free_iterator), NUM_SYNCS - 1);
        for (size_t r = prev_free_region + 1; r <= new_free_region; ++r) {
            ++region_epochs[r];
        }
    }
    const size_t offset = iterator;
    iterator = Common::AlignUp(iterator + size, MAX_ALIGNMENT);
    const auto [epoch0, epoch1] = StreamRegionEpochs(offset, size);
    return StagingBufferRef{
        .buffer = *stream_buffer,
        .device_address = stream_buffer_address,
        .offset = static_cast<VkDeviceSize>(offset),
        .mapped_span = stream_pointer.subspan(offset, size),
        .usage{},
        .log2_level{},
        .index{},
        .stream_epoch0 = epoch0,
        .stream_epoch1 = epoch1,
    };
}

bool StagingBufferPool::AreRegionsActive(size_t region_begin, size_t region_end) const {
    const u64 gpu_tick = scheduler.GetMasterSemaphore().KnownGpuTick();
    return std::any_of(sync_ticks.begin() + region_begin, sync_ticks.begin() + region_end,
                       [gpu_tick](u64 sync_tick) { return gpu_tick < sync_tick; });
};

StagingBufferRef StagingBufferPool::GetStagingBuffer(size_t size, MemoryUsage usage,
                                                     bool deferred) {
    if (const std::optional<StagingBufferRef> ref = TryGetReservedBuffer(size, usage, deferred)) {
        return *ref;
    }
    return CreateStagingBuffer(size, usage, deferred);
}

std::optional<StagingBufferRef> StagingBufferPool::TryGetReservedBuffer(size_t size,
                                                                        MemoryUsage usage,
                                                                        bool deferred) {
    StagingBuffers& cache_level = GetCache(usage)[Common::Log2Ceil(size)];

    const auto is_free = [this](const StagingBuffer& entry) {
        return !entry.deferred && scheduler.IsFree(entry.tick);
    };
    auto& entries = cache_level.entries;
    const auto hint_it = entries.begin() + cache_level.iterate_index;
    auto it = std::find_if(entries.begin() + cache_level.iterate_index, entries.end(), is_free);
    if (it == entries.end()) {
        it = std::find_if(entries.begin(), hint_it, is_free);
        if (it == hint_it) {
            return std::nullopt;
        }
    }
    cache_level.iterate_index = std::distance(entries.begin(), it) + 1;
    it->tick = deferred ? (std::numeric_limits<u64>::max)() : scheduler.CurrentTick();
    ASSERT(!it->deferred);
    it->deferred = deferred;
    return it->Ref();
}

StagingBufferRef StagingBufferPool::CreateStagingBuffer(size_t size, MemoryUsage usage, bool deferred) {
    auto const log2_size = Common::Log2Ceil<u32>(u32(size));
    VkBufferCreateInfo buffer_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = 1ULL << log2_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (device.IsExtTransformFeedbackSupported()) {
        buffer_ci.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        buffer_ci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    vk::Buffer buffer = memory_allocator.CreateBuffer(buffer_ci, usage);
    if (device.HasDebuggingToolAttached()) {
        ++buffer_index;
        buffer.SetObjectNameEXT(fmt::format("Staging Buffer {}", buffer_index).c_str());
    }
    const std::span<u8> mapped_span = buffer.Mapped();
    const VkDeviceAddress buffer_address =
        device.IsBufferDeviceAddressSupported()
            ? device.GetLogical().GetBufferDeviceAddress(*buffer)
            : VkDeviceAddress{};
    StagingBuffer& entry = GetCache(usage)[log2_size].entries.emplace_back(StagingBuffer{
        .buffer = std::move(buffer),
        .device_address = buffer_address,
        .mapped_span = mapped_span,
        .usage = usage,
        .log2_level = log2_size,
        .index = unique_ids++,
        .tick = deferred ? (std::numeric_limits<u64>::max)() : scheduler.CurrentTick(),
        .deferred = deferred,
    });
    return entry.Ref();
}

StagingBufferPool::StagingBuffersCache& StagingBufferPool::GetCache(MemoryUsage usage) {
    switch (usage) {
    case MemoryUsage::DeviceLocal:
        return device_local_cache;
    case MemoryUsage::Upload:
        return upload_cache;
    case MemoryUsage::Download:
        return download_cache;
    default:
        ASSERT_MSG(false, "Invalid memory usage={}", usage);
        return upload_cache;
    }
}

u64 StagingBufferPool::CachedBytes(MemoryUsage usage) const noexcept {
    const StagingBuffersCache* cache = nullptr;
    switch (usage) {
    case MemoryUsage::DeviceLocal:
        cache = &device_local_cache;
        break;
    case MemoryUsage::Upload:
        cache = &upload_cache;
        break;
    case MemoryUsage::Download:
        cache = &download_cache;
        break;
    default:
        return 0;
    }
    u64 bytes = 0;
    for (size_t log2 = 0; log2 < NUM_LEVELS; ++log2) {
        bytes += u64{(*cache)[log2].entries.size()} << log2;
    }
    return bytes;
}

void StagingBufferPool::ReleaseCache(MemoryUsage usage) {
    ReleaseLevel(GetCache(usage), current_delete_level);
}

void StagingBufferPool::ReleaseLevel(StagingBuffersCache& cache, size_t log2) {
    constexpr size_t deletions_per_tick = 16;
    auto& staging = cache[log2];
    auto& entries = staging.entries;
    const size_t old_size = entries.size();

    const auto is_deletable = [this](const StagingBuffer& entry) {
        return scheduler.IsFree(entry.tick);
    };
    const size_t begin_offset = staging.delete_index;
    const size_t end_offset = (std::min)(begin_offset + deletions_per_tick, old_size);
    const auto begin = entries.begin() + begin_offset;
    const auto end = entries.begin() + end_offset;
    entries.erase(std::remove_if(begin, end, is_deletable), end);

    const size_t new_size = entries.size();
    staging.delete_index += deletions_per_tick;
    if (staging.delete_index >= new_size) {
        staging.delete_index = 0;
    }
    if (staging.iterate_index > new_size) {
        staging.iterate_index = 0;
    }
}

namespace {
std::span<const u8> Within(std::span<u8> mapped, VkDeviceSize offset, VkDeviceSize size) {
    if (offset > mapped.size() || size > mapped.size() - offset) {
        return {};
    }
    return mapped.subspan(static_cast<size_t>(offset), static_cast<size_t>(size));
}
} // Anonymous namespace

std::span<const u8> StagingBufferPool::MappedBytes(VkBuffer buffer, VkDeviceSize offset,
                                                   VkDeviceSize size) const {
    if (buffer == VK_NULL_HANDLE) {
        return {};
    }
    if (buffer == *stream_buffer) {
        return Within(stream_pointer, offset, size);
    }
    for (const StagingBuffers& level : upload_cache) {
        for (const StagingBuffer& entry : level.entries) {
            if (*entry.buffer == buffer) {
                return Within(entry.mapped_span, offset, size);
            }
        }
    }
    return {};
}

std::span<const u8> StagingBufferPool::MappedBytesAt(VkDeviceAddress address,
                                                     VkDeviceSize size) const {
    if (address == 0) {
        return {};
    }
    if (stream_buffer_address != 0 && address >= stream_buffer_address) {
        const std::span<const u8> bytes =
            Within(stream_pointer, address - stream_buffer_address, size);
        if (!bytes.empty()) {
            return bytes;
        }
    }
    for (const StagingBuffers& level : upload_cache) {
        for (const StagingBuffer& entry : level.entries) {
            if (entry.device_address != 0 && address >= entry.device_address) {
                const std::span<const u8> bytes =
                    Within(entry.mapped_span, address - entry.device_address, size);
                if (!bytes.empty()) {
                    return bytes;
                }
            }
        }
    }
    return {};
}

StageStagingBufferPool::StageStagingBufferPool(const Device& device_,
                                               MemoryAllocator& memory_allocator_,
                                               Scheduler& scheduler_, const u64& pending_seq_)
    : device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_},
      pending_seq{pending_seq_},
      stream_buffer_size{Common::AlignUp(GetStreamBufferSize(device) / 2, MAX_ALIGNMENT)},
      region_size{stream_buffer_size / NUM_SYNCS} {
    VkBufferCreateInfo stream_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = stream_buffer_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (device.IsExtTransformFeedbackSupported()) {
        stream_ci.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        stream_ci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    stream_buffer = memory_allocator.CreateBuffer(stream_ci, MemoryUsage::Stream);
    if (device.HasDebuggingToolAttached()) {
        stream_buffer.SetObjectNameEXT("Stage Stream Buffer");
    }
    if (device.IsBufferDeviceAddressSupported()) {
        stream_buffer_address = device.GetLogical().GetBufferDeviceAddress(*stream_buffer);
    }
    stream_pointer = stream_buffer.Mapped();
    ASSERT_MSG(!stream_pointer.empty(), "Stream buffer must be host visible!");
}

StageStagingBufferPool::~StageStagingBufferPool() = default;

u64 StageStagingBufferPool::Stamp() const noexcept {
    return Nx2Record::SeqTicks::Stamp(pending_seq);
}

bool StageStagingBufferPool::IsStampFree(u64 stamp) const noexcept {
    // 0: never handed out
    return stamp == 0 || scheduler.IsSeqFree(Nx2Record::SeqTicks::SeqOf(stamp));
}

StagingBufferRef StageStagingBufferPool::Request(size_t size, MemoryUsage usage, bool deferred) {
    if (!deferred && usage == MemoryUsage::Upload && size <= region_size) {
        return GetStreamBuffer(size);
    }
    return GetStagingBuffer(size, usage, deferred);
}

void StageStagingBufferPool::FreeDeferred(StagingBufferRef& ref) {
    auto& entries = GetCache(ref.usage)[ref.log2_level].entries;
    const auto is_this_one = [&ref](const StagingBuffer& entry) {
        return entry.index == ref.index;
    };
    auto it = std::find_if(entries.begin(), entries.end(), is_this_one);
    ASSERT(it != entries.end());
    ASSERT(it->deferred);
    it->stamp = Stamp();
    it->deferred = false;
}

void StageStagingBufferPool::HoldStream(VkDeviceSize offset, VkDeviceSize size) {
    if (size == 0 || offset >= stream_buffer_size) {
        return;
    }
    const u64 stamp = Stamp();
    const size_t last = (std::min)(Region(offset + size - 1), NUM_SYNCS - 1);
    for (size_t region = Region(offset); region <= last; ++region) {
        sync_stamps[region] = (std::max)(sync_stamps[region], stamp);
    }
}

void StageStagingBufferPool::TickFrame() {
    current_delete_level = (current_delete_level + 1) % NUM_LEVELS;

    ReleaseLevel(GetCache(MemoryUsage::DeviceLocal), current_delete_level);
    ReleaseLevel(GetCache(MemoryUsage::Upload), current_delete_level);
    ReleaseLevel(GetCache(MemoryUsage::Download), current_delete_level);
}

StagingBufferRef StageStagingBufferPool::GetStreamBuffer(size_t size) {
    // Past a wrap that found region 0 in use, nothing is known free: check from region 0.
    const size_t first_unchecked = recheck_from_start ? 0 : Region(free_iterator) + 1;
    if (AreRegionsActive(first_unchecked,
                         (std::min)(Region(iterator + size) + 1, NUM_SYNCS))) {
        // Avoid waiting for the previous usages to be free
        return GetStagingBuffer(size, MemoryUsage::Upload);
    }
    const u64 stamp = Stamp();
    std::fill(sync_stamps.begin() + Region(used_iterator), sync_stamps.begin() + Region(iterator),
              stamp);
    used_iterator = iterator;
    free_iterator = (std::max)(free_iterator, iterator + size);

    if (iterator + size >= stream_buffer_size) {
        std::fill(sync_stamps.begin() + Region(used_iterator), sync_stamps.begin() + NUM_SYNCS,
                  stamp);
        used_iterator = 0;
        iterator = 0;
        free_iterator = size;
        ++stream_epoch;

        if (AreRegionsActive(0, Region(size) + 1)) {
            // Avoid waiting for the previous usages to be free. Region 0 was not handed out:
            // the next request checks it again instead of trusting free_iterator (R2 omur-3).
            free_iterator = 0;
            recheck_from_start = true;
            return GetStagingBuffer(size, MemoryUsage::Upload);
        }
    }
    recheck_from_start = false;
    const size_t offset = iterator;
    iterator = Common::AlignUp(iterator + size, MAX_ALIGNMENT);
    return StagingBufferRef{
        .buffer = *stream_buffer,
        .device_address = stream_buffer_address,
        .offset = static_cast<VkDeviceSize>(offset),
        .mapped_span = stream_pointer.subspan(offset, size),
        .usage{},
        .log2_level{},
        .index{},
    };
}

bool StageStagingBufferPool::AreRegionsActive(size_t region_begin, size_t region_end) const {
    return std::any_of(sync_stamps.begin() + region_begin, sync_stamps.begin() + region_end,
                       [this](u64 stamp) { return !IsStampFree(stamp); });
}

StagingBufferRef StageStagingBufferPool::GetStagingBuffer(size_t size, MemoryUsage usage,
                                                          bool deferred) {
    if (const std::optional<StagingBufferRef> ref = TryGetReservedBuffer(size, usage, deferred)) {
        return *ref;
    }
    return CreateStagingBuffer(size, usage, deferred);
}

std::optional<StagingBufferRef> StageStagingBufferPool::TryGetReservedBuffer(size_t size,
                                                                             MemoryUsage usage,
                                                                             bool deferred) {
    StagingBuffers& cache_level = GetCache(usage)[Common::Log2Ceil(size)];

    const auto is_free = [this](const StagingBuffer& entry) {
        return !entry.deferred && IsStampFree(entry.stamp);
    };
    auto& entries = cache_level.entries;
    const auto hint_it = entries.begin() + cache_level.iterate_index;
    auto it = std::find_if(entries.begin() + cache_level.iterate_index, entries.end(), is_free);
    if (it == entries.end()) {
        it = std::find_if(entries.begin(), hint_it, is_free);
        if (it == hint_it) {
            return std::nullopt;
        }
    }
    cache_level.iterate_index = std::distance(entries.begin(), it) + 1;
    it->stamp = deferred ? (std::numeric_limits<u64>::max)() : Stamp();
    ASSERT(!it->deferred);
    it->deferred = deferred;
    return it->Ref();
}

StagingBufferRef StageStagingBufferPool::CreateStagingBuffer(size_t size, MemoryUsage usage,
                                                             bool deferred) {
    auto const log2_size = Common::Log2Ceil<u32>(u32(size));
    VkBufferCreateInfo buffer_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = 1ULL << log2_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (device.IsExtTransformFeedbackSupported()) {
        buffer_ci.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        buffer_ci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    vk::Buffer buffer = memory_allocator.CreateBuffer(buffer_ci, usage);
    if (device.HasDebuggingToolAttached()) {
        ++buffer_index;
        buffer.SetObjectNameEXT(fmt::format("Stage Staging Buffer {}", buffer_index).c_str());
    }
    const std::span<u8> mapped_span = buffer.Mapped();
    const VkDeviceAddress buffer_address =
        device.IsBufferDeviceAddressSupported()
            ? device.GetLogical().GetBufferDeviceAddress(*buffer)
            : VkDeviceAddress{};
    StagingBuffer& entry = GetCache(usage)[log2_size].entries.emplace_back(StagingBuffer{
        .buffer = std::move(buffer),
        .device_address = buffer_address,
        .mapped_span = mapped_span,
        .usage = usage,
        .log2_level = log2_size,
        .index = unique_ids++,
        .stamp = deferred ? (std::numeric_limits<u64>::max)() : Stamp(),
        .deferred = deferred,
    });
    return entry.Ref();
}

StageStagingBufferPool::StagingBuffersCache& StageStagingBufferPool::GetCache(MemoryUsage usage) {
    switch (usage) {
    case MemoryUsage::DeviceLocal:
        return device_local_cache;
    case MemoryUsage::Upload:
        return upload_cache;
    case MemoryUsage::Download:
        return download_cache;
    default:
        ASSERT_MSG(false, "Invalid memory usage={}", usage);
        return upload_cache;
    }
}

void StageStagingBufferPool::ReleaseLevel(StagingBuffersCache& cache, size_t log2) {
    constexpr size_t deletions_per_tick = 16;
    auto& staging = cache[log2];
    auto& entries = staging.entries;
    const size_t old_size = entries.size();

    const auto is_deletable = [this](const StagingBuffer& entry) {
        return !entry.deferred && IsStampFree(entry.stamp);
    };
    const size_t begin_offset = staging.delete_index;
    const size_t end_offset = (std::min)(begin_offset + deletions_per_tick, old_size);
    const auto begin = entries.begin() + begin_offset;
    const auto end = entries.begin() + end_offset;
    entries.erase(std::remove_if(begin, end, is_deletable), end);

    const size_t new_size = entries.size();
    staging.delete_index += deletions_per_tick;
    if (staging.delete_index >= new_size) {
        staging.delete_index = 0;
    }
    if (staging.iterate_index > new_size) {
        staging.iterate_index = 0;
    }
}

std::span<const u8> StageStagingBufferPool::MappedBytes(VkBuffer buffer, VkDeviceSize offset,
                                                        VkDeviceSize size) const {
    if (buffer == VK_NULL_HANDLE) {
        return {};
    }
    if (buffer == *stream_buffer) {
        return Within(stream_pointer, offset, size);
    }
    for (const StagingBuffers& level : upload_cache) {
        for (const StagingBuffer& entry : level.entries) {
            if (*entry.buffer == buffer) {
                return Within(entry.mapped_span, offset, size);
            }
        }
    }
    return {};
}

std::span<const u8> StageStagingBufferPool::MappedBytesAt(VkDeviceAddress address,
                                                          VkDeviceSize size) const {
    if (address == 0) {
        return {};
    }
    if (stream_buffer_address != 0 && address >= stream_buffer_address) {
        const std::span<const u8> bytes =
            Within(stream_pointer, address - stream_buffer_address, size);
        if (!bytes.empty()) {
            return bytes;
        }
    }
    for (const StagingBuffers& level : upload_cache) {
        for (const StagingBuffer& entry : level.entries) {
            if (entry.device_address != 0 && address >= entry.device_address) {
                const std::span<const u8> bytes =
                    Within(entry.mapped_span, address - entry.device_address, size);
                if (!bytes.empty()) {
                    return bytes;
                }
            }
        }
    }
    return {};
}

} // namespace Vulkan
