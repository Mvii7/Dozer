// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <limits>

#include <boost/container/small_vector.hpp>

#include "video_core/buffer_cache/buffer_cache_base.h"
#include "video_core/buffer_cache/memory_tracker_base.h"
#include "video_core/buffer_cache/usage_tracker.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/nx2_stage_draw.h"
#include "video_core/nx2_stages.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/renderer_vulkan/vk_multi_range_buffer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/surface.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class DescriptorPool;
class Scheduler;
struct HostVertexBinding;

class BufferCacheRuntime;

class Buffer : public VideoCommon::BufferBase {
public:
    explicit Buffer(BufferCacheRuntime&, VideoCommon::NullBufferParams null_params);
    explicit Buffer(BufferCacheRuntime& runtime, VAddr cpu_addr_, u64 size_bytes_,
                    bool sparse_compatible_);
    /// Staged (cut c), its Vulkan objects outlive it until C is done with them (§3.6/7).
    ~Buffer();

    Buffer(Buffer&&) noexcept = default;
    Buffer& operator=(Buffer&&) noexcept = default;

    [[nodiscard]] VkBufferView View(u32 offset, u32 size, VideoCore::Surface::PixelFormat format);

    [[nodiscard]] VkBuffer Handle() const noexcept {
        return *buffer;
    }

    [[nodiscard]] VkDeviceAddress DeviceAddress() const noexcept {
        return device_address;
    }

    [[nodiscard]] bool IsSparseCompatible() const noexcept {
        return sparse_compatible;
    }

    [[nodiscard]] vk::MemoryLocation Location() const noexcept {
        return buffer.Location();
    }

    [[nodiscard]] const VideoCommon::UsageWindows& Usage() const noexcept {
        return tracker;
    }

    void MarkUsage(u64 offset, u64 size) noexcept;

    /// What MarkUsage leaves of a range tracked in this generation already: the use stamp
    /// (back stages, cut c: BufferCache::MarkVertexStreamsUsed).
    void StampUsage() noexcept;

    /// The tracker's generation (VideoCommon::UsageMarkMemo): new at each ResetUsageTracking.
    [[nodiscard]] u64 UsageGeneration() const noexcept {
        return tracker.Generation();
    }

    void ResetUsageTracking() noexcept {
        tracker.Reset();
    }

    /// EDEN_NX2_UPLOAD_AHEAD: a new frame starts in command buffer `tick`.
    void NextUsageFrame(u64 tick) {
        tracker.NextFrame(tick);
    }

    /// The GPU finished the command buffers of the uses NextUsageFrame dropped.
    void DroppedUsagePassed() noexcept {
        tracker.DroppedPassed();
    }

    [[nodiscard]] u64 LastUsageTick() const noexcept {
        return last_usage_tick;
    }

    operator VkBuffer() const noexcept {
        return *buffer;
    }

private:
    struct BufferView {
        u32 offset;
        u32 size;
        VideoCore::Surface::PixelFormat format;
        vk::BufferView handle;
    };

    const Device* device{};
    Scheduler* scheduler{};
    BufferCacheRuntime* owner{};
    vk::Buffer buffer;
    std::vector<BufferView> views;
    VideoCommon::UsageWindows tracker;
    VkDeviceAddress device_address{};
    u64 last_usage_tick{};
    bool is_null{};
    bool sparse_compatible{};
};

class QuadArrayIndexBuffer;
class QuadStripIndexBuffer;

class BufferCacheRuntime {
    friend Buffer;

    using PrimitiveTopology = Tegra::Engines::Maxwell3D::Regs::PrimitiveTopology;
    using IndexFormat = Tegra::Engines::Maxwell3D::Regs::IndexFormat;

public:
    explicit BufferCacheRuntime(const Device& device_, MemoryAllocator& memory_manager_,
                                Scheduler& scheduler_, StagingBufferPool& staging_pool_,
                                GuestDescriptorQueue& guest_descriptor_queue,
                                ComputePassDescriptorQueue& compute_pass_descriptor_queue,
                                DescriptorPool& descriptor_pool);
    ~BufferCacheRuntime();

    void TickFrame(Common::SlotVector<Buffer>& slot_buffers) noexcept;

    u64 CurrentTick();

    bool IsFree(u64 tick);

    void Wait(u64 tick);

    void Finish();

    /// EDEN_NX2_ASYNC_READBACK: whether this thread may submit (not in cut c's staging).
    bool CanSubmitForRead() const {
        return !staged && target.list == nullptr;
    }

    /// The tick copies recorded now go in.
    u64 ReadTick() const;

    /// Submits the recorded copies without waiting.
    void SubmitForRead();

    /// Whether a ReadTick has been submitted (any thread).
    bool IsSubmittedForRead(u64 tick) const;

    /// Waits for a submitted ReadTick, on any thread.
    void WaitForRead(u64 tick);

    bool IsFreeForRead(u64 tick) const;

    u64 GetDeviceLocalMemory() const;

    u64 GetDeviceMemoryUsage() const;

    bool CanReportMemoryUsage() const;

    u32 GetUniformBufferAlignment() const;

    u32 GetStorageBufferAlignment() const;

    [[nodiscard]] StagingBufferRef UploadStagingBuffer(size_t size);

    [[nodiscard]] StagingBufferRef DownloadStagingBuffer(size_t size, bool deferred = false);

    bool CanReorderUpload(const Buffer& buffer, std::span<const VideoCommon::BufferCopy> copies);

    void FreeDeferredStagingBuffer(StagingBufferRef& ref);

    void PreCopyBarrier();

    void CopyBuffer(VkBuffer dst_buffer, VkBuffer src_buffer,
                    std::span<const VideoCommon::BufferCopy> copies, bool barrier,
                    bool can_reorder_upload = false);

    void PostCopyBarrier();

    void ClearBuffer(VkBuffer dest_buffer, u32 offset, size_t size, u32 value);

    void BindIndexBuffer(PrimitiveTopology topology, IndexFormat index_format, u32 num_indices,
                         u32 base_vertex, VkBuffer buffer, u32 offset, u32 size);

    void BindQuadIndexBuffer(PrimitiveTopology topology, u32 first, u32 count);

    void BindVertexBuffer(u32 index, VkBuffer buffer, u32 offset, u32 size, u32 stride);

    void BindVertexBuffers(VideoCommon::HostBindings<Buffer>& bindings);

    void BindTransformFeedbackBuffer(u32 index, VkBuffer buffer, u32 offset, u32 size);

    void BindTransformFeedbackBuffers(VideoCommon::HostBindings<Buffer>& bindings);

    struct GridUniform {
        DAddr address{};
        const StagingBufferRef* source{};
        u64* retire{};
    };
    GridUniform grid_uniform{};
    bool BindGridUniform(DAddr address, u32 size, Tegra::MaxwellDeviceMemoryManager& memory);

    std::span<u8> BindMappedUniformBuffer([[maybe_unused]] size_t stage,
                                          [[maybe_unused]] u32 binding_index,
                                          u32 size) {
        const StagingBufferRef ref = RequestStaging(size, MemoryUsage::Upload);
        descriptor_queue->AddBuffer(ref.buffer, ref.device_address,
                                    static_cast<u32>(ref.offset), size);
        return ref.mapped_span;
    }

    /// EDEN_NX2_UBO_REUSE (on unless =0): the buffer cache reads a streamed uniform buffer into
    /// UniformReuseScratch, then BindMappedUniformBufferReuse binds the slice streamed for the
    /// same guest range earlier in this scheduler tick when its size and bytes match, or streams
    /// a new one. Returns whether a slice was reused.
    [[nodiscard]] static bool UniformReuseEnabled() noexcept {
        static Common::Nx2Switch::Cache<bool> cache;
        return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_UBO_REUSE");
    }

    [[nodiscard]] std::span<u8> UniformReuseScratch(u32 size) {
        if (uniform_reuse_scratch.size() < size) {
            uniform_reuse_scratch.resize((std::max<size_t>)(size, 4096));
        }
        return {uniform_reuse_scratch.data(), size};
    }

    /// A null guest pointer selects the bytes already copied into UniformReuseScratch.
    bool BindMappedUniformBufferReuse(size_t stage, u32 index, DAddr device_addr, u32 size,
                                      const u8* guest, u64 sync_serial, u64 writes,
                                      u64 cb_writes = 0);

    /// EDEN_NX2_UBO_DIRECT (on unless =0): with EDEN_NX2_UBO_REUSE on, the buffer cache hands
    /// guest bytes that are contiguous in host memory to BindMappedUniformBufferReuse, which
    /// compares and copies them in place instead of through UniformReuseScratch.
    [[nodiscard]] static bool UniformDirectEnabled() noexcept {
        static Common::Nx2Switch::Cache<bool> cache;
        return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_UBO_DIRECT");
    }

    /// EDEN_NX2_UBO_STAGE (on unless =0): with EDEN_NX2_UBO_REUSE on, a bind first tries the
    /// slice its stage's slot was bound to last (constants written to a new address with the
    /// same values every draw, slices the direct-mapped table lost to other ranges), and a slice
    /// holding at least the bytes bound serves a shorter bind of them (one range bound to stages
    /// that use different sizes of it).
    [[nodiscard]] static bool UniformStageEnabled() noexcept {
        static Common::Nx2Switch::Cache<bool> cache;
        return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_UBO_STAGE");
    }

    /// EDEN_NX2_UBO_PREDICT=1 (off): a stage's slot whose last binds all found other bytes than
    /// before streams them without comparing, and without the copy kept to compare with; two binds
    /// in 17 still compare. Not with EDEN_NX2_UBO_KEEP=2, which reads the kept bytes.
    [[nodiscard]] static bool UniformPredictEnabled() noexcept {
        static Common::Nx2Switch::Cache<bool> cache;
        return cache.Get([] {
            return Common::Nx2SwitchMode("EDEN_NX2_UBO_PREDICT", 0) != 0 &&
                   Common::Nx2SwitchMode("EDEN_NX2_UBO_KEEP", 1) != 2;
        });
    }

    /// Binds EDEN_NX2_UBO_PREDICT streamed without comparing, for the log.
    [[nodiscard]] u64 UniformPredicted() const noexcept {
        return uniform_predicted;
    }

    /// Binds reused that EDEN_NX2_UBO_REUSE alone would have streamed (EDEN_NX2_UBO_STAGE), for
    /// the log.
    [[nodiscard]] u64 UniformStageReuses() const noexcept {
        return uniform_stage_reuses;
    }

    [[nodiscard]] VkDeviceSize SparseAlignmentFor(bool sparse_compatible) const noexcept {
        if (!sparse_compatible || !multi_range_buffers.use_sparse) {
            return 0;
        }
        return multi_range_buffers.block_size;
    }

    [[nodiscard]] bool PrefersSparseSources() const noexcept {
        return multi_range_buffers.use_sparse;
    }

    void ResetMultiRange() noexcept {
        multi_range_sources.clear();
        multi_range_total = 0;
    }

    void PushMultiRangeSource(const Buffer& buffer, u32 offset, u32 size) {
        const vk::MemoryLocation location = buffer.Location();
        multi_range_sources.push_back(MultiRangeSource{
            .handle = buffer.Handle(),
            .memory = location.memory,
            .memory_offset = location.offset,
            .offset = offset,
            .size = size,
            .write_tick = buffer.getWriteTick(),
            .content_serial = buffer.content_serial,
            .memory_type = location.memory_type,
        });
        multi_range_total += size;
    }

    bool BindMultiRangeStorageBuffer(u64 key, bool is_written);

    void InvalidateMultiRange(u64 key) {
        multi_range_buffers.Invalidate(key);
    }

    void OnBufferDeleted(const Buffer& buffer) {
        if (target.list != nullptr) [[unlikely]] {
            StageDropMultiRangeOwner(buffer.Handle());
            return;
        }
        multi_range_buffers.DropOwner(scheduler, buffer.Handle());
    }

    void BindUniformBuffer(const Buffer& buffer, u32 offset, u32 size) {
        BindBuffer(buffer, offset, size);
    }

    void BindStorageBuffer(const Buffer& buffer, u32 offset, u32 size,
                           [[maybe_unused]] bool is_written) {
        BindBuffer(buffer, offset, size);
    }

    void BindTextureBuffer(Buffer& buffer, u32 offset, u32 size,
                           VideoCore::Surface::PixelFormat format) {
        // An unmapped texture buffer has no format; its view is the null buffer's anyway.
        if (format == VideoCore::Surface::PixelFormat::Invalid) {
            format = VideoCore::Surface::PixelFormat::R8_UNORM;
        }
        if (descriptor_queue->UsesDescriptorBuffer()) {
            const VkDeviceAddress address = buffer.DeviceAddress();
            const VkFormat vk_format = address == 0 ? VK_FORMAT_UNDEFINED : TexelBufferFormat(format);
            descriptor_queue->AddTexelBuffer(VK_NULL_HANDLE, address, offset, size, vk_format);
        } else {
            descriptor_queue->AddTexelBuffer(buffer.View(offset, size, format));
        }
    }

    bool ShouldLimitDynamicStorageBuffers() const {
        return limit_dynamic_storage_buffers;
    }

    u32 GetMaxDynamicStorageBuffers() const {
        return max_dynamic_storage_buffers;
    }

    // Cut c (Kesim-2, EDEN_NX2_BACK_STAGES with 'c'): B's side of the Vulkan work, C being the
    // only stage that records (§3.6). Unused with the stages off or cut a alone.

    /// With every stage drained (Nx2Stages Start / Stop, by the integration): while staged the
    /// runtime streams from its own staging pool, stamps what it hands the GPU with B's seq
    /// instead of a tick (CurrentTick returns a Nx2Record::SeqTicks stamp, IsFree and Wait take
    /// both), and keeps what it deletes until C is done with it. EndStages notes the seq still
    /// pending, so nothing stamped stays waiting for a packet that never comes.
    void BeginStages();
    void EndStages();

    [[nodiscard]] bool Staged() const noexcept {
        return staged;
    }

    /// Whether TickFrame retires multi-range buffers (the record owner's).
    [[nodiscard]] bool MultiRangeUsed() const noexcept {
        return multi_range_used;
    }

    /// What MarkUsage stamps a buffer's use with: the tick, or staged B's seq (CurrentTick).
    [[nodiscard]] u64 UsageStamp() const noexcept {
        if (staged) [[unlikely]] {
            return Nx2Record::SeqTicks::Stamp(pending_seq);
        }
        return scheduler.CurrentTick();
    }

    /// Staged: keeps a deleted buffer's Vulkan objects until C is done with what was stamped
    /// before (Buffer's destructor).
    void BuryBuffer(vk::Buffer&& buffer, std::vector<vk::BufferView>&& views);

    /// B, staged: a packet for C starts; returns its seq (DrawToC::seq, u64, K5; noted by C
    /// with Scheduler::NoteSeqTick once the packet is recorded). Until EndRecords the runtime
    /// records into B's record list (RecordTarget), adds the binds' descriptor entries to
    /// DescriptorScratch and stamps with this seq. `mirror_geometry` (a draw packet, C7): its
    /// vertex and index binds go to PacketGeometry alone, not into the list; C records them from
    /// the packet's geometry slots (RecordMirroredGeometry). Transform feedback binds and what the
    /// quad / uint8 passes record (copies, dispatches, barriers) stay in the list.
    u64 BeginRecords(bool mirror_geometry = false);

    /// B: ends the packet's records; returns its list for DrawToC::records (null when nothing
    /// was recorded). After it the runtime records straight to the scheduler and the guest
    /// descriptor queue again (only joins use it then) and stamps with the next seq. B writes
    /// the packet to ring 3 after letting go of its cache locks (K3).
    RecordList* EndRecords();

    [[nodiscard]] RecordTarget& Target() noexcept {
        return target;
    }

    /// B's descriptor entries of its buffer binds, tick-less: B restarts it for each draw
    /// (UpdateDescriptorQueue::Restart, before the binds) and C copies them per graphics stage
    /// into the guest queue (AddEntries) next to its own (T6).
    [[nodiscard]] UpdateDescriptorQueue& DescriptorScratch() noexcept {
        return *descriptor_scratch;
    }

    /// The geometry mirror (§3.6/6, T7): the vertex, index and transform feedback binds B
    /// recorded into the packet since BeginRecords, in order, as bound (after the quad / uint8
    /// passes and the null buffer); valid until the next BeginRecords. GeometrySlot::slot: 0-31
    /// vertex streams, GEOMETRY_INDEX_SLOT the index buffer, GEOMETRY_TFB_SLOT + n transform
    /// feedback n; index_format the bound index type (GEOMETRY_INDEX_UINT16 / UINT32 / UINT8);
    /// size 0 where the bind has none (index buffers, BindVertexBuffer(s) without extended
    /// dynamic state). For its consumer (T7, R2 review geometri-2 / geometri-3):
    /// - A slot's VkBuffer lives only while B keeps that slot bound: once B binds another buffer
    ///   there (or deletes the buffer), an older packet's entry for it may name a freed handle.
    /// - Binds outside a packet are not in it: draws B sets up inside a JoinB (Joined: texture or
    ///   image buffers, transform feedback) bind straight to the scheduler, so every transform
    ///   feedback bind is missing and the GEOMETRY_TFB_SLOT + n slots stay empty with cut c.
    /// - After a join (Joined draws, JoinFromB, the record owner hook replaying B's list) the
    ///   mirror no longer says what the command buffer holds: the consumer resets it.
    static constexpr u8 GEOMETRY_INDEX_SLOT = 32;
    static constexpr u8 GEOMETRY_TFB_SLOT = 33;
    static constexpr u8 GEOMETRY_INDEX_UINT16 = Nx2Record::GEOMETRY_INDEX_UINT16;
    static constexpr u8 GEOMETRY_INDEX_UINT32 = Nx2Record::GEOMETRY_INDEX_UINT32;
    static constexpr u8 GEOMETRY_INDEX_UINT8 = Nx2Record::GEOMETRY_INDEX_UINT8;
    [[nodiscard]] std::span<const VideoCommon::Nx2Stages::GeometrySlot> PacketGeometry()
        const noexcept {
        return packet_geometry;
    }
    /// Whether the packet since the last BeginRecords had its vertex and index binds in
    /// PacketGeometry alone (DrawToC::geometry_mirrored).
    [[nodiscard]] bool GeometryMirrored() const noexcept {
        return mirror_geometry;
    }

    /// B's staging pool (null before the first BeginStages), for MappedBytes / MappedBytesAt on
    /// uniform data B streamed (EDEN_NX2_LIGHT_UNIFORM=2, §7/17). Its lookups read B's state:
    /// only with B parked (ParkB) or in =2's lockstep.
    [[nodiscard]] const StageStagingBufferPool* StagePool() const noexcept {
        return stage_pool.get();
    }

    /// Why B's runtime needed the recording stage (stage_joins, by reason).
    enum class StageJoin : u8 { Wait, Finish, MultiRange, Count };

    /// Cut c, B inside a packet: work only the recording stage may do (a Wait or Finish on work
    /// C has not submitted, a multi-range bind or retirement: vk_multi_range_buffer uses the
    /// scheduler). The integration binds it to Nx2Stages::JoinFromBLocked (T7, with T9a's K3 (a)
    /// contract, nx2_stages.h): B publishes ring 3, writes no record there and serves no ParkB
    /// while it waits; C runs everything B published before and parks; then this thread, B, runs
    /// both halves as the record owner: replays `records` (B's list so far, may be null) and runs
    /// `op`, which records straight to the scheduler; the runtime goes on with a new list of the
    /// same seq after. The hook runs inside buffer cache operations, whose callers hold
    /// BufferCache::mutex, and B keeps holding it through all of it (taking it again in `op` is
    /// the same thread's, the mutex recursive): the operation stays atomic for the CPU write traps
    /// and the fencing thread, which wait for it as they wait for a Finish with the stages off. C
    /// takes the buffer cache mutex only inside a ParkB `op`, never in a record it runs; any other
    /// C path taking it hangs this join (STAGE_CHECK: CheckBufferLock). The per-packet joins
    /// (Finish from the garbage collector's downloads, Wait with accurate fences, multi-range)
    /// should go to ~0 (§7/14) to keep the CPU threads' wait short.
    using RecordOwnerHook = void (*)(void* context, RecordList* records,
                                     VideoCommon::Nx2Stages::FunctionRef op);
    void SetRecordOwnerHook(RecordOwnerHook hook, void* context) noexcept {
        record_owner_hook = hook;
        record_owner_context = context;
    }

    /// Times B's runtime needed the recording stage, by reason (for the log).
    [[nodiscard]] u64 StageJoins(StageJoin why) const noexcept {
        return stage_joins[static_cast<size_t>(why)];
    }

private:
    /// EDEN_NX2_UPLOAD_AHEAD (on unless =0): an upload to a range only earlier frames used goes
    /// ahead of this command buffer's draws (CanReorderUpload), not ending their render pass.
    [[nodiscard]] static bool UploadAheadEnabled() noexcept {
        static Common::Nx2Switch::Cache<bool> cache;
        return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_UPLOAD_AHEAD");
    }

    /// A staging range: from B's own pool while staged, else the scheduler's.
    [[nodiscard]] StagingBufferRef RequestStaging(size_t size, MemoryUsage usage,
                                                  bool deferred = false) {
        if (staged) [[unlikely]] {
            return stage_pool->Request(size, usage, deferred);
        }
        return staging_pool.Request(size, usage, deferred);
    }

    /// Whether uploads from `buffer` may go to the upload command buffer: the stream buffers.
    [[nodiscard]] bool IsStreamBuffer(VkBuffer buffer) const noexcept {
        return buffer == staging_pool.StreamBuf() ||
               (stage_pool != nullptr && buffer == stage_pool->StreamBuf());
    }

    /// The packet's list so far, in B's arena (null if empty); the list starts over.
    [[nodiscard]] RecordList* TakeRecords();

    /// Cut c, B inside a packet: runs `op` through the record owner hook (counted by `why`).
    /// `send_records`: the hook replays B's list so far first; false keeps it in the packet
    /// (DrawToC::records) for an `op` that records nothing the list depends on.
    void JoinRecordOwner(StageJoin why, VideoCommon::Nx2Stages::FunctionRef op,
                         bool send_records = true);

    /// Wait for a tick or a stamp while staged.
    void WaitStaged(u64 tick);

    /// Inside a packet: a deleted buffer's multi-range entries are retired at the packet's next
    /// join, at the latest in EndRecords (one join a packet, not one a deleted buffer; R2
    /// eszaman-2). Its VkBuffer lives in the graveyard until then, so no handle is reused.
    void StageDropMultiRangeOwner(VkBuffer owner);
    /// The record owner (a join's op): retires what StageDropMultiRangeOwner held back.
    void DropPendingMultiRangeOwners();

    /// Inside a packet BeginRecords mirrors (C7): a vertex or index bind is noted, not recorded.
    [[nodiscard]] bool MirrorsBinds() const noexcept {
        return target.list != nullptr && mirror_geometry;
    }

    /// Inside a packet: notes a geometry bind for PacketGeometry.
    void NoteGeometry(u8 slot, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
                      u32 stride, u8 index_format = 0);

    /// EDEN_NX2_UBO_REUSE while staged: a slice of B's stream buffer is reused within the stream
    /// epoch it was handed out in, its regions held until the reuse is done (§3.6/2).
    bool BindMappedUniformBufferReuseStaged(size_t stage, u32 index, DAddr device_addr,
                                            const u8* bytes, u32 size, bool from_scratch,
                                            u64 sync_serial, u64 writes, u64 cb_writes);

    /// What a uniform slice streamed while staged has as its tick: the stream epoch.
    [[nodiscard]] u64 StagedUniformTick() const noexcept;

    void BindBuffer(const Buffer& buffer, u32 offset, u32 size) {
        const VkBuffer handle = buffer.Handle();
        if (handle == VK_NULL_HANDLE) {
            descriptor_queue->AddBuffer(handle, 0, 0, VK_WHOLE_SIZE);
        } else {
            descriptor_queue->AddBuffer(handle, buffer.DeviceAddress(), offset, size);
        }
    }

    VkFormat TexelBufferFormat(VideoCore::Surface::PixelFormat format) const;

    void ReserveNullBuffer();
    vk::Buffer CreateNullBuffer();

    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;
    StagingBufferPool& staging_pool;
    GuestDescriptorQueue& guest_descriptor_queue;

    std::shared_ptr<QuadArrayIndexBuffer> quad_array_index_buffer;
    std::shared_ptr<QuadStripIndexBuffer> quad_strip_index_buffer;

    vk::Buffer null_buffer;

    std::unique_ptr<Uint8Pass> uint8_pass;
    QuadIndexedPass quad_index_pass;

    MultiRangeBufferCache multi_range_buffers;
    boost::container::small_vector<MultiRangeSource, 16> multi_range_sources;
    VkDeviceSize multi_range_total{};

    /// Uniform buffer slices streamed for EDEN_NX2_UBO_REUSE, direct-mapped by guest address,
    /// each with a copy of the bytes it holds; valid only in the tick they were streamed in.
    struct UniformSlice {
        DAddr device_addr{};
        u64 tick = (std::numeric_limits<u64>::max)();
        VkBuffer buffer{};
        VkDeviceAddress buffer_address{};
        u32 offset{};
        u32 size{};
        u64 serial{}; ///< A new one each time the slice is streamed (EDEN_NX2_UBO_STAGE)
        bool has_bytes{}; ///< `bytes` are the slice's; without them only a kept bind takes it
        std::vector<u8> bytes;
    };
    static constexpr u32 UNIFORM_SLICE_BITS = 7;
    std::array<UniformSlice, size_t{1} << UNIFORM_SLICE_BITS> uniform_slices{};
    std::vector<u8> uniform_reuse_scratch;

    /// EDEN_NX2_UBO_STAGE: the slice each graphics stage's uniform buffer slot was bound to
    /// last, valid while that slice keeps the serial it had then.
    struct StageUniform {
        u64 serial{}; ///< 0: none
        u32 slot{};   ///< Index in uniform_slices
        // EDEN_NX2_UBO_KEEP: the range the last bind read, the sync serial and the buffer
        // cache's write count before it read (0: no keep).
        u32 keep_size{};
        DAddr keep_addr{};
        u64 keep_sync{};
        u64 keep_writes{};
        u64 keep_cb_writes{};
        // EDEN_NX2_UBO_PREDICT
        u8 misses{};  ///< Compares in a row that found other bytes, up to PREDICT_MISSES
        u8 skipped{}; ///< Binds since that did not compare
    };
    static constexpr u8 PREDICT_MISSES = 8;
    static constexpr u8 PREDICT_SKIPS = 15;
    static constexpr size_t UNIFORM_STAGES = 5;
    static constexpr size_t UNIFORM_STAGE_SLOTS = 18;
    std::array<std::array<StageUniform, UNIFORM_STAGE_SLOTS>, UNIFORM_STAGES> stage_uniforms{};
    u64 uniform_serial{};
    u64 uniform_predicted{};
    u64 uniform_stage_reuses{};

public:
    /// EDEN_NX2_UBO_KEEP: the slice this stage slot's last bind used, when that bind read
    /// [device_addr, device_addr + size) while the sync serial was `sync_serial` and the slice
    /// still holds what it streamed then in this tick (while staged, epoch). Null otherwise.
    [[nodiscard]] const UniformSlice* KeptUniform(size_t stage, u32 index, DAddr device_addr,
                                                  u32 size, u64 sync_serial) const;
    /// The buffer cache's write count when the slot's last bind read guest memory.
    [[nodiscard]] u64 KeptUniformWrites(size_t stage, u32 index) const {
        return stage_uniforms[stage][index].keep_writes;
    }
    /// The GPUBack CB-only write count when the slot's last bind read guest memory.
    [[nodiscard]] u64 KeptUniformCbWrites(size_t stage, u32 index) const {
        return stage_uniforms[stage][index].keep_cb_writes;
    }
    /// Binds a KeptUniform slice again; `writes`/`cb_writes` are the write counts it holds for.
    void BindKeptUniform(size_t stage, u32 index, const UniformSlice& slice, u32 size, u64 writes,
                         u64 cb_writes = 0);

private:
    /// A slice streamed in this tick whose bytes start with `bytes` (`size` of them), to bind
    /// instead of streaming a new one, or null. `slice` is the range's slot in uniform_slices.
    [[nodiscard]] const UniformSlice* FindUniformSlice(size_t stage, u32 index,
                                                       const UniformSlice& slice,
                                                       DAddr device_addr, const u8* bytes,
                                                       u32 size, u64 tick);

    /// Remembers `slice` as the one the stage's slot was bound to (EDEN_NX2_UBO_STAGE).
    void NoteStageUniform(size_t stage, u32 index, const UniformSlice& slice,
                          DAddr addr = 0, u32 size = 0, u64 sync = 0, u64 writes = 0,
                          u64 cb_writes = 0);

    /// EDEN_NX2_UPLOAD_AHEAD: the next copy in the upload command buffer has to wait for the
    /// command buffers before it (CanReorderUpload), and the last one that was made to.
    bool upload_wait{};
    u64 upload_wait_tick{};

    bool limit_dynamic_storage_buffers = false;
    u32 max_dynamic_storage_buffers = (std::numeric_limits<u32>::max)();

    // Cut c (BeginStages to EndStages)
    static constexpr size_t STAGE_SCRATCH_ENTRIES = 0x400; ///< A draw's buffer entries, at most
    RecordTarget target{&scheduler, nullptr};
    bool staged{};
    /// Where binds add descriptor entries: the guest queue, or DescriptorScratch in a packet
    UpdateDescriptorQueue* descriptor_queue{&guest_descriptor_queue};
    std::unique_ptr<UpdateDescriptorQueue> descriptor_scratch;
    std::unique_ptr<StageStagingBufferPool> stage_pool;
    std::unique_ptr<Nx2Record::ChunkArena> record_arena;
    std::unique_ptr<RecordList> records; ///< The packet's list being filled
    u64 pending_seq{}; ///< The seq B stamps with: the packet's, or the next one between packets
    struct BufferGrave {
        vk::Buffer buffer;
        std::vector<vk::BufferView> views;
    };
    Nx2Record::SeqGraveyard<BufferGrave> buffer_graveyard;
    Nx2Record::SeqGraveyard<vk::Buffer> lut_graveyard;
    std::vector<VideoCommon::Nx2Stages::GeometrySlot> packet_geometry; ///< PacketGeometry
    bool mirror_geometry{}; ///< BeginRecords' (GeometryMirrored)
    std::vector<VkBuffer> pending_owner_drops; ///< StageDropMultiRangeOwner's, for the next join
    bool multi_range_used{}; ///< BindMultiRangeStorageBuffer made an entry once
    RecordOwnerHook record_owner_hook{};
    void* record_owner_context{};
    std::array<u64, static_cast<size_t>(StageJoin::Count)> stage_joins{};
};

/// Cut c (C7): records the vertex and index binds of `slots` (a mirrored packet's geometry slots,
/// PacketGeometry's layout: what was bound, the null buffer substituted) straight to `scheduler`,
/// in order, as BufferCacheRuntime's binds record them; transform feedback slots are skipped.
void RecordMirroredGeometry(Scheduler& scheduler, const Device& device,
                            std::span<const VideoCommon::Nx2Stages::GeometrySlot> slots);

struct BufferCacheParams {
    using Runtime = Vulkan::BufferCacheRuntime;
    using Buffer = Vulkan::Buffer;
    using Async_Buffer = Vulkan::StagingBufferRef;
    using MemoryTracker = VideoCommon::MemoryTrackerBase<Tegra::MaxwellDeviceMemoryManager>;

    static constexpr bool IS_OPENGL = false;
    static constexpr bool HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS = false;
    static constexpr bool HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT = false;
    static constexpr bool NEEDS_BIND_UNIFORM_INDEX = false;
    static constexpr bool NEEDS_BIND_STORAGE_INDEX = false;
    static constexpr bool USE_MEMORY_MAPS = true;
    static constexpr bool SEPARATE_IMAGE_BUFFER_BINDINGS = false;
    static constexpr bool USE_MEMORY_MAPS_FOR_UPLOADS = true;
};

using BufferCache = VideoCommon::BufferCache<BufferCacheParams>;

} // namespace Vulkan
