// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "common/logging.h"
#include "video_core/renderer_vulkan/vk_gpu_breadcrumbs.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace Vulkan::Breadcrumbs {
namespace {
struct Entry {
    u32 id;
    const char* what;
    u64 a, b, tick, c, d;
};
std::mutex mutex;
std::array<Entry, 65536> entries{};
u32 next_id = 0;
vk::Buffer* buffer{}; // Never freed: it can outlive the device at exit.
} // Anonymous namespace

bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_GPU_BREADCRUMBS");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

void Init(MemoryAllocator& allocator) {
    if (!Enabled() || buffer) {
        return;
    }
    const VkBufferCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = 256,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    buffer = new vk::Buffer(allocator.CreateBuffer(ci, MemoryUsage::Download));
    if (buffer->Mapped().size() < sizeof(u32)) {
        LOG_ERROR(Render_Vulkan, "GPU breadcrumbs: no host-visible buffer, off");
        buffer = nullptr;
        return;
    }
    std::memset(buffer->Mapped().data(), 0, sizeof(u32));
    LOG_INFO(Render_Vulkan, "GPU breadcrumbs on (EDEN_NX2_GPU_BREADCRUMBS)");
}

u32 Note(const char* what, u64 a, u64 b, u64 tick, u64 c, u64 d) {
    if (!buffer) {
        return 0;
    }
    std::scoped_lock lock{mutex};
    if (++next_id == 0) {
        next_id = 1;
    }
    entries[next_id % entries.size()] = {next_id, what, a, b, tick, c, d};
    return next_id;
}

void Write(vk::CommandBuffer cmdbuf, u32 id) {
    if (id == 0 || !buffer) {
        return;
    }
    static constexpr VkMemoryBarrier BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                           BARRIER);
    cmdbuf.FillBuffer(**buffer, 0, sizeof(u32), id);
}

void Report() {
    if (!buffer) {
        return;
    }
    buffer->Invalidate();
    u32 done{};
    std::memcpy(&done, buffer->Mapped().data(), sizeof(done));
    std::scoped_lock lock{mutex};
    LOG_ERROR(Render_Vulkan, "GPU breadcrumbs: the GPU completed marker {} of {} recorded", done,
              next_id);
    for (u32 id = done > 2 ? done - 2 : 1; id <= done + 8 && id <= next_id; ++id) {
        const Entry& entry = entries[id % entries.size()];
        if (entry.id != id || entry.what == nullptr) {
            continue;
        }
        LOG_ERROR(Render_Vulkan, "  {} #{} {} {:#x} {:#x} tick {} | {:#x} {:#x}",
                  id <= done ? "done   " : "pending", id, entry.what, entry.a, entry.b, entry.tick,
                  entry.c, entry.d);
    }
}

} // namespace Vulkan::Breadcrumbs
