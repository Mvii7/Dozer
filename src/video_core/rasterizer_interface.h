// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include "common/common_types.h"
#include "common/polyfill_thread.h"
#include "common/settings.h"
#include "video_core/cache_types.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/gpu.h"
#include "video_core/query_cache/fence_operations.h"
#include "video_core/query_cache/types.h"
#include "video_core/rasterizer_download_area.h"

namespace Tegra {
class MemoryManager;
namespace Engines {
class AccelerateDMAInterface;
}
namespace Control {
struct ChannelState;
}
} // namespace Tegra

namespace VideoCommon {
struct UpscaleDepth;
}

namespace VideoCore {

enum class LoadCallbackStage {
    Prepare,
    Build,
    Complete,
};
using DiskResourceLoadCallback = std::function<void(LoadCallbackStage, std::size_t, std::size_t)>;

/// Set while the query cache signals the fence that writes a fence-flagged report, so the fence
/// manager makes that fence even when it is empty (FenceManager::SignalFence).
inline thread_local bool g_signaling_query_report_fence = false;

class RasterizerInterface {
public:
    virtual ~RasterizerInterface() = default;

    /// Dispatches a draw invocation
    virtual void Draw(bool is_indexed, u32 instance_count) = 0;

    /// Dispatches an indirect draw invocation
    virtual void DrawIndirect() {}

    /// Dispatches an draw texture invocation
    virtual void DrawTexture() = 0;

    /// Clear the current framebuffer
    virtual void Clear(u32 layer_count) = 0;

    /// Dispatches a compute shader invocation
    virtual void DispatchCompute() = 0;

    /// Resets the counter of a query
    virtual void ResetCounter(VideoCommon::QueryType type) = 0;

    /// Records a GPU query and caches it
    virtual void Query(GPUVAddr gpu_addr, VideoCommon::QueryType type,
                       VideoCommon::QueryPropertiesFlags flags, u32 payload, u32 subreport) = 0;

    /// Signal an uniform buffer binding
    virtual void BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr,
                                           u32 size) = 0;

    /// Signal disabling of a uniform buffer
    virtual void DisableGraphicsUniformBuffer(size_t stage, u32 index) = 0;

    /// Signal a GPU based semaphore as a fence
    virtual void SignalFence(std::function<void()>&& func) = 0;

    /// SignalFence for a `func` that changes the word at `addr` in guest memory.
    virtual void SignalFenceWrite([[maybe_unused]] GPUVAddr addr, std::function<void()>&& func) {
        SignalFence(std::move(func));
    }

    /// Send an operation to be done after a certain amount of flushes.
    virtual void SyncOperation(std::function<void()>&& func) = 0;

    virtual void SyncQueryOperation(VideoCommon::FenceOperation, std::function<void()>&& func) {
        SyncOperation(std::move(func));
    }

    /// Signal a GPU based syncpoint as a fence
    virtual void SignalSyncPoint(u32 value) = 0;

    /// Signal a GPU based reference as point
    virtual void SignalReference() = 0;

    /// Release all pending fences.
    virtual void ReleaseFences(bool force = true) = 0;

    /// Notify rasterizer that all caches should be flushed to Switch memory
    virtual void FlushAll() = 0;

    /// Notify rasterizer that any caches of the specified region should be flushed to Switch memory
    virtual void FlushRegion(DAddr addr, u64 size,
                             VideoCommon::CacheType which = VideoCommon::CacheType::All) = 0;

    /// A negative dirty-page test only. The caller must first order all earlier writers.
    virtual bool BufferDefinitelyClean(DAddr, u64) const {
        return false;
    }

    /// Back stages, AB: whether no record C has yet to run writes guest memory in the area.
    virtual bool RecordsSpareMemory(DAddr, u64) {
        return false;
    }

    /// Back stages, AB: whether a counter report sent before may still be written there, by a fence
    /// after C ran it (EDEN_NX2_COUNTER_READS; else always false).
    virtual bool CounterMayBePending(DAddr, u64) {
        return false;
    }

    /// Back stages, AB: whether semaphore releases with known payloads are all C has yet to write
    /// from `addr` on. Fills in their payloads' words, the other words stay empty. Asked before
    /// guest memory is read: a release C ran by then is left to that read.
    virtual bool QueuedReleaseWords(DAddr, std::span<std::optional<u32>>) {
        return false;
    }

    /// Check if the the specified memory area requires flushing to CPU Memory.
    virtual bool MustFlushRegion(DAddr addr, u64 size,
                                 VideoCommon::CacheType which = VideoCommon::CacheType::All) = 0;

    /// EDEN_NX2_LIGHT_DRAW: whether a cache holds GPU-written data for the area that guest memory
    /// lacks (buffer data or images), or a query result to be written there: a write of the bytes
    /// memory holds then still changes something (its invalidation cancels the query's write).
    virtual bool HoldsGpuWrittenData([[maybe_unused]] DAddr addr, [[maybe_unused]] u64 size) {
        return true;
    }

    /// EDEN_NX2_LIGHT_DRAW: another engine is about to change memory (DMA, some of whose writes
    /// reach no cache).
    virtual void NoteEngineWork() {}

    /// EDEN_NX2_SAME_SKIP: changes with any work but draws that may change what a cache holds
    /// (CPU writes, flushes, unmaps, fences, frames, channel changes, clears, dispatches, copies,
    /// queries). A rasterizer without the light path counts no same write (Maxwell3D::
    /// LightTracking stays unarmed), so no write is skipped there.
    [[nodiscard]] virtual u64 WorkEpoch() const noexcept {
        return 0;
    }

    virtual RasterizerDownloadArea GetFlushArea(DAddr addr, u64 size) = 0;

    /// On the cache owner, capture the list at its stream position. Poll on the front.
    /// An empty result requests the existing synchronous buffer flush.
    using ListPoll = std::function<bool(void*)>;
    /// Copy a pinned GPU snapshot into a tracked guest buffer. False requests CPU replay.
    virtual bool WriteGrid(GPUVAddr, u64, const u32*) {
        return false;
    }

    /// EDEN_NX2_SKIP_EMPTY_INDIRECT: what ReadIndirectRecord found.
    enum class IndirectRecord : u8 {
        Read,    ///< The counts are the ones the host GPU would read
        New,     ///< First seen: its page is copied from now on
        Changed, ///< Written since its page was last copied
        Pending, ///< The host GPU has not finished the copy
    };
    /// On the cache owner: the index and instance count of an indirect draw record the GPU wrote,
    /// from a copy taken after the write. Never waits.
    virtual IndirectRecord ReadIndirectRecord(DAddr, std::array<u32, 2>& /*counts*/) {
        return IndirectRecord::New;
    }
    /// True if a pending query/host-only write may hold newer bytes than guest memory.
    virtual bool HasPendingQueryWrite(DAddr, u64) {
        return false;
    }

    virtual ListPoll SnapshotList(DAddr, u32, u64* /*grid_ticket*/) {
        return {};
    }

    /// EDEN_NX2_ASYNC_READBACK: FlushRegion for a guest CPU read, on the GPU thread. Buffer data
    /// may be submitted without waiting for the host GPU: returns where it is, to wait for (any
    /// thread, WaitForRead) before FinishRead writes it to guest memory.
    virtual std::optional<ReadPoint> FlushRegionForRead(
        DAddr addr, u64 size, VideoCommon::CacheType which = VideoCommon::CacheType::All) {
        FlushRegion(addr, size, which);
        return std::nullopt;
    }

    /// Waits for the host GPU to reach a tick FlushRegionForRead returned, on the reading thread.
    virtual void WaitForRead([[maybe_unused]] u64 tick) {}

    /// Writes what FlushRegionForRead submitted over the region to guest memory, up to the read's
    /// point: on the reading thread, or on the GPU thread (on_gpu_thread).
    virtual void FinishRead([[maybe_unused]] DAddr addr, [[maybe_unused]] u64 size,
                            [[maybe_unused]] u64 seq, [[maybe_unused]] bool on_gpu_thread) {}

    /// A write to guest memory from the GPU's side (semaphores, reports, inline data, engine
    /// copies), on any thread: read downloads not yet landed there land first, so none lands
    /// over it later.
    virtual void FinishGpuSideWrite([[maybe_unused]] DAddr addr, [[maybe_unused]] u64 size) {}

    /// Notify rasterizer that any caches of the specified region should be invalidated
    virtual void InvalidateRegion(DAddr addr, u64 size,
                                  VideoCommon::CacheType which = VideoCommon::CacheType::All) = 0;

    virtual void InnerInvalidation(std::span<const std::pair<DAddr, std::size_t>> sequences) {
        if (!Settings::values.skip_cpu_inner_invalidation.GetValue()) {
            for (const auto& [cpu_addr, size] : sequences) {
                InvalidateRegion(cpu_addr, size);
            }
        }
    }

    /// Invalidates ranges written only as inline constant buffer data.
    virtual void InvalidateConstantBufferData(
        std::span<const std::pair<DAddr, std::size_t>> sequences) {
        InnerInvalidation(sequences);
    }

    /// Notify rasterizer that any caches of the specified region are desync with guest
    virtual void OnCacheInvalidation(PAddr addr, u64 size) = 0;

    /// A guest CPU write to GPU-written memory, held back until now (InvalidateGPUCache, on the
    /// GPU thread): only those bytes changed.
    virtual void OnCachedWrite(DAddr addr, u64 size) {
        OnCacheInvalidation(addr, size);
    }

    /// Value of a release the GPU already processed whose write may still be in flight on the host.
    virtual std::optional<u32> PendingSemaphoreRelease(DAddr addr) {
        return std::nullopt;
    }

    /// EDEN_NX2_GPU_PROFILE: the buffer cache buffer the last draw bound for vertex stream
    /// `index` (32: the index buffer); 0 for none.
    virtual u32 BoundGeometryBuffer(u32 index) {
        return 0;
    }

    virtual bool TryCacheInvalidation(DAddr addr, u64 size) {
        if (MustFlushRegion(addr, size, VideoCommon::CacheType::BufferCache)) return false;
        OnCacheInvalidation(addr, size);
        return true;
    }

    virtual bool OnCPUWrite(PAddr addr, u64 size) = 0;

    /// Sync memory between guest and host.
    virtual void InvalidateGPUCache() = 0;

    /// Unmap memory range
    virtual void UnmapMemory(DAddr addr, u64 size) = 0;

    /// Remap GPU memory range. This means underneath backing memory changed
    virtual void ModifyGPUMemory(size_t as_id, GPUVAddr addr, u64 size) = 0;

    /// Notify rasterizer that any caches of the specified region should be flushed to Switch memory
    /// and invalidated
    virtual void FlushAndInvalidateRegion(
        DAddr addr, u64 size, VideoCommon::CacheType which = VideoCommon::CacheType::All) = 0;

    /// Notify the host renderer to wait for previous primitive and compute operations.
    virtual void WaitForIdle() = 0;

    /// The Ampere puller's MEM_OP_D MEMBAR, with EDEN_NX2_MEMBAR (video_core/nx2.h).
    virtual void Nx2Membar() {}

    /// Notify the host renderer to wait for reads and writes to render targets and flush caches.
    virtual void FragmentBarrier() = 0;

    /// Notify the host renderer to make available previous render target writes.
    virtual void TiledCacheBarrier() = 0;

    /// Notify the rasterizer to send all written commands to the host GPU.
    virtual void FlushCommands() = 0;

    /// Notify rasterizer that a frame is about to finish
    virtual void TickFrame() = 0;

    virtual bool AccelerateConditionalRendering() {
        return false;
    }

    /// AccelerateConditionalRendering where the override or mode reads no memory (it then
    /// returns false): what it does besides.
    virtual void EndConditionalRendering() {}

    /// Attempt to use a faster method to perform a surface copy
    [[nodiscard]] virtual bool AccelerateSurfaceCopy(
        const Tegra::Engines::Fermi2D::Surface& src, const Tegra::Engines::Fermi2D::Surface& dst,
        const Tegra::Engines::Fermi2D::Config& copy_config) {
        return false;
    }

    virtual void PostSurfaceCopy(
        const Tegra::Engines::Fermi2D::Surface& src, const Tegra::Engines::Fermi2D::Surface& dst,
        const Tegra::Engines::Fermi2D::Config& copy_config,
        void (*fallback)(void*, const Tegra::Engines::Fermi2D::Surface&,
                         const Tegra::Engines::Fermi2D::Surface&,
                         const Tegra::Engines::Fermi2D::Config&),
        void* user) {
        if (!AccelerateSurfaceCopy(src, dst, copy_config) && fallback != nullptr) {
            fallback(user, src, dst, copy_config);
        }
    }

    /// Stand-in for a DLSS evaluation: temporal upscale of src into dst along motion_vectors
    /// (jitter in src pixels; motion_scale turns a motion vector into a UV offset to the previous
    /// frame). With use_history=false, only de-jitter src. output_region: the top-left part of
    /// dst to fill (all of it when empty). depth (optional) lets FSR 3.1 run. False when
    /// unsupported.
    [[nodiscard]] virtual bool AccelerateTemporalUpscale(
        const Tegra::Engines::Fermi2D::Surface& src, const Tegra::Engines::Fermi2D::Surface& dst,
        const Tegra::Engines::Fermi2D::Surface& motion_vectors, std::array<f32, 2> jitter,
        std::array<f32, 2> motion_scale, bool use_history = true,
        std::optional<std::array<u32, 2>> render_region = std::nullopt,
        std::optional<std::array<u32, 2>> output_region = std::nullopt,
        const VideoCommon::UpscaleDepth* depth = nullptr) {
        return false;
    }

    [[nodiscard]] virtual Tegra::Engines::AccelerateDMAInterface& AccessAccelerateDMA() = 0;

    virtual void AccelerateInlineToMemory(GPUVAddr address, size_t copy_size,
                                          std::span<const u8> memory) = 0;

    /// Initialize disk cached resources for the game being emulated
    virtual void LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                                   const DiskResourceLoadCallback& callback) {}

    virtual void InitializeChannel(Tegra::Control::ChannelState& channel) {}

    virtual void BindChannel(Tegra::Control::ChannelState& channel) {}

    virtual void BindChannelAsync(Tegra::Control::ChannelState& channel) {
        BindChannel(channel);
    }

    virtual void ReleaseChannel(s32 channel_id) {}

    /// Register the address as a Transform Feedback Object
    virtual void RegisterTransformFeedback(GPUVAddr tfb_object_addr) {}

    /// Returns true when the rasterizer has Draw Transform Feedback capabilities
    virtual bool HasDrawTransformFeedback() {
        return false;
    }
};
} // namespace VideoCore
