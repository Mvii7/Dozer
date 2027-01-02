// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <type_traits>
// TODO: find out which don't require stable iters
#include <array>
#include <string_view>
#include <unordered_map>
#include "common/container/unordered_map.h"
#include "common/container/unordered_set.h"
#include <vector>
#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <queue>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/spin_recursive_mutex.h"
#include "common/hash.h"
#include "common/literals.h"
#include "common/lru_cache.h"
#include "common/nx2_switch.h"
#include "common/range_sets.h"
#include "common/range_sets.inc"
#include "common/settings.h"
#include <ranges>
#include "common/scratch_buffer.h"
#include "common/slot_vector.h"
#include "core/device_memory_manager.h"
#include "video_core/texture_cache/pending_download.h"
#include "common/thread_worker.h"
#include "video_core/compatible_formats.h"
#include "video_core/dlss_replacement.h"
#include "video_core/control/channel_state_cache.h"
#include "video_core/delayed_destruction_ring.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/nx2_reactive_flush.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/descriptor_table.h"
#include "video_core/texture_cache/image_base.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/page_filter.h"
#include "video_core/texture_cache/render_targets.h"
#include "video_core/texture_cache/types.h"
#include "video_core/textures/texture.h"

namespace Tegra {
namespace Control {
struct ChannelState;
}
} // namespace Tegra

namespace VideoCommon {

using Tegra::Texture::TICEntry;
using Tegra::Texture::TSCEntry;
using VideoCore::Surface::PixelFormat;
using namespace Common::Literals;

struct ImageViewInOut {
    u32 index{};
    bool blacklist{};
    ImageViewId id{};
};

/// A texture handle word a draw read, and where.
struct TextureHandleRead {
    GPUVAddr address{};
    u32 raw{};
};

/// Per-pipeline cache of resolved sampled texture views and samplers. Reused across draws while
/// the handle words, TIC/TSC descriptors, descriptor tables, and GPU mappings are unchanged.
struct SampledTextureMemo {
    struct Entry {
        GPUVAddr handle_address{};
        const u8* handle_host{};
        const u8* tic_host{};
        const u8* tsc_host{};
        TICEntry tic{};
        TSCEntry tsc{};
        u32 raw{};
        u32 view_index{};
        u32 sampler_index{};
        ImageViewId view{};
        SamplerId sampler{};
    };
    std::vector<Entry> entries;
    const void* memory{};
    const void* image_table{};
    u64 mapping_epoch{};
    u64 device_generation{};
    GPUVAddr syncpoint_shim{};
    u64 sparse_epoch{};
    u64 image_changes{};
    u64 sampler_changes{};
    bool via_header_index{};
    bool valid{};
    u32 misses{};
};

struct AsyncDecodeContext {
    ImageId image_id;
    Common::ScratchBuffer<u8> decoded_data;
    boost::container::small_vector<BufferImageCopy, 16> copies;
    std::mutex mutex;
    std::atomic_bool complete;
    bool cancelled{}; ///< The image was deleted meanwhile: drop the result (GPU thread only).
};

using TextureCacheGPUMap = ::Common::unordered_map<u64, std::vector<ImageId>, Common::IdentityHash<u64>>;

class TextureCacheChannelInfo : public ChannelInfo {
public:
    TextureCacheChannelInfo() = delete;
    TextureCacheChannelInfo(Tegra::Control::ChannelState& state) noexcept;
    TextureCacheChannelInfo(const TextureCacheChannelInfo& state) = delete;
    TextureCacheChannelInfo& operator=(const TextureCacheChannelInfo&) = delete;

    DescriptorTable<TICEntry, ImageViewId> graphics_image_table;
    DescriptorTable<TSCEntry, SamplerId> graphics_sampler_table;
    DescriptorTable<TICEntry, ImageViewId> compute_image_table;
    DescriptorTable<TSCEntry, SamplerId> compute_sampler_table;

    // TODO: still relies on bad iterators :(
    std::unordered_map<TICEntry, ImageViewId> image_views;
    std::unordered_map<TSCEntry, SamplerId> samplers;

    TextureCacheGPUMap* gpu_page_table = nullptr;
    TextureCacheGPUMap* sparse_page_table = nullptr;
};

template <class P>
class TextureCache : public VideoCommon::ChannelSetupCaches<TextureCacheChannelInfo> {
    /// Address shift for caching images into a hash table
    static constexpr u64 YUZU_PAGEBITS = 20;

    /// Enables debugging features to the texture cache
    static constexpr bool ENABLE_VALIDATION = P::ENABLE_VALIDATION;
    /// Implement blits as copies between framebuffers
    static constexpr bool FRAMEBUFFER_BLITS = P::FRAMEBUFFER_BLITS;
    /// True when some copies have to be emulated
    static constexpr bool HAS_EMULATED_COPIES = P::HAS_EMULATED_COPIES;
    /// True when the API can provide info about the memory of the device.
    static constexpr bool HAS_DEVICE_MEMORY_INFO = P::HAS_DEVICE_MEMORY_INFO;
    /// True when the API can do asynchronous texture downloads.
    static constexpr bool IMPLEMENTS_ASYNC_DOWNLOADS = P::IMPLEMENTS_ASYNC_DOWNLOADS;

    static constexpr size_t UNSET_CHANNEL{(std::numeric_limits<size_t>::max)()};

#ifdef YUZU_LEGACY
    static constexpr s64 TARGET_THRESHOLD = 3_GiB;
#else
    static constexpr s64 TARGET_THRESHOLD = 4_GiB;
#endif

    // Periodic statistics (TickFrame).
    u64 gc_deletes{};
    u64 gc_costly_deletes{};
    u64 gc_download_deletes{}; ///< Evictions that downloaded the image first (a full GPU wait)
    u64 stale_joins{};      ///< New images loaded over GPU-written bad overlaps (periodic log)
    u64 stale_join_bytes{};
    u64 join_writebacks{};      ///< Bad overlaps written back before a join loaded guest memory
    u64 join_writeback_bytes{};
    u64 gc_writebacks{};        ///< GPU-written bad overlaps the collector wrote back
    u64 gc_writeback_bytes{};
    u64 gc_lost{};              ///< GPU-written images the collector dropped without their data
    u64 gc_lost_bytes{};
    u64 async_decodes_queued{};
    u64 images_created{};
    u64 images_uploaded{};   ///< Image contents uploaded from guest memory (last 600 frames)
    u64 uploaded_bytes{};    ///< Guest bytes those uploads read
    u64 largest_upload{};    ///< Largest of them
    u64 layer_uploads{};     ///< Of them, uploads of only the written layers
    bool native_thresholds_applied{};
    /// Usage under which the collector keeps images used in the last MinEvictionAge frames
    /// (EvictionAge): the device budget less its margin and block slack; 0 without a budget.
    u64 retention_limit{};
    u64 native_critical_memory{};
    u64 native_expected_memory{};
    u64 budget_check_frames{};
    /// Set from the first budget read: under 13 GiB (a 12 GB card), not a 16 GB card shrunk later.
    bool small_budget{};
    u64 memory_slack_estimate{};
    u64 astc_opaque_images{};
    u64 astc_alpha_images{};
    std::vector<u8> astc_scan_buffer;
    u64 images_deleted{};
    /// Set by the garbage collector: DeleteImage queues the image's views here and they are
    /// removed from the tables, and the image tables reset, once at the end of the pass.
    bool defer_view_removal{};
    std::vector<ImageViewId> deferred_removed_views;
    u64 alias_checks_walked{};  ///< SynchronizeAliases walks over the aliases (last 600 frames)
    u64 alias_checks_skipped{}; ///< Calls skipped: no alias can be newer (EDEN_NX2_ALIAS_LAZY)
    u64 alias_syncs{};          ///< Walks that found newer aliases and copied from them
    std::map<u64, std::pair<u32, GPUVAddr>> created_shapes;

    static constexpr s64 DEFAULT_EXPECTED_MEMORY = 1_GiB + 125_MiB;
    static constexpr s64 DEFAULT_CRITICAL_MEMORY = 1_GiB + 625_MiB;
    static constexpr size_t GC_EMERGENCY_COUNTS = 2;

    using Runtime = typename P::Runtime;
    using Image = typename P::Image;
    using ImageAlloc = typename P::ImageAlloc;
    using ImageView = typename P::ImageView;
    using Sampler = typename P::Sampler;
    using Framebuffer = typename P::Framebuffer;
    using AsyncBuffer = typename P::AsyncBuffer;
    using BufferType = typename P::BufferType;

    static constexpr u32 LayerUploadMinSize = 64U << 20;
    static constexpr size_t LargeScratchCapacity = 64U << 20;

    /// Large layered images whose refresh can decode only the layers written since the last one.
    [[nodiscard]] bool UploadsByLayer(const ImageBase& image) const noexcept;

    /// Records the layers a write of [cpu_addr, +size) touches.
    void MarkLayersWritten(Image& image, DAddr cpu_addr, size_t size);

    /// Uploads the image's dirty layers. False when it needs a full upload instead.
    bool UploadWrittenLayers(Image& image);

    /// Gives the written layers of a SparseLayers image memory and uploads them.
    void RefreshSparseLayers(Image& image);

    /// Uploads `layers` of the image from guest memory.
    void UploadLayers(Image& image, std::span<const u32> layers);

    struct PendingUnswizzle {
        ImageId image_id;
        VideoCommon::ImageInfo info;
        size_t current_offset = 0;
        size_t total_size = 0;
        AsyncBuffer staging_buffer;
        size_t last_submitted_offset = 0;
        size_t bytes_per_slice;
        bool initialized = false;
    };

    struct BlitImages {
        ImageId dst_id;
        ImageId src_id;
        PixelFormat dst_format;
        PixelFormat src_format;
    };

public:
    explicit TextureCache(Runtime&, Tegra::MaxwellDeviceMemoryManager&);

    /// Notify the cache that a new frame has been queued
    void TickFrame();

    /// Return a constant reference to the given image view id
    [[nodiscard]] const ImageView& GetImageView(ImageViewId id) const noexcept;

    /// Return a reference to the given image view id
    [[nodiscard]] ImageView& GetImageView(ImageViewId id) noexcept;

    /// Return a constant reference to the given image id
    [[nodiscard]] const Image& GetImage(ImageId id) const noexcept {
        return slot_images[id];
    }

    /// Get the imageview from the graphics descriptor table in the specified index
    [[nodiscard]] ImageView& GetImageView(u32 index) noexcept;

    /// Return the layout of the given image
    [[nodiscard]] const ImageInfo& GetImageInfo(ImageId id) const noexcept {
        return slot_images[id].info;
    }

    [[nodiscard]] Runtime& GetRuntime() noexcept {
        return runtime;
    }

    /// The bound render targets
    [[nodiscard]] const RenderTargets& GetRenderTargets() const noexcept {
        return render_targets;
    }

    /// The views the draw's color targets render into; null for slots it does not use.
    [[nodiscard]] std::array<ImageViewId, NUM_RT> ActiveColorTargets() const noexcept {
        std::array<ImageViewId, NUM_RT> ids{};
        for (size_t i = 0; i < NUM_RT; ++i) {
            if ((rt_active_mask & (1u << i)) != 0) {
                ids[i] = render_targets.color_buffer_ids[i];
            }
        }
        return ids;
    }

    /// Mark an image as modified from the GPU
    void MarkModification(ImageId id) noexcept;

    /// Whether color target `index`'s image was first written by the GPU in an earlier frame.
    /// The caller holds the mutex.
    [[nodiscard]] bool ColorTargetWrittenBeforeThisFrame(u32 index);

    /// Whether the view's image holds GPU writes from an earlier frame (a null view has nothing to
    /// hold).
    [[nodiscard]] bool HoldsGpuData(ImageViewId id) const noexcept;

    /// Fill image_view_ids with the graphics/compute images in indices
    void FillImageViews(std::span<ImageViewInOut> views, bool compute, bool blacklist = true);

    [[nodiscard]] bool TextureMemoStillHolds(const SampledTextureMemo& memo,
                                             std::span<const GPUVAddr> handle_addresses,
                                             bool is_compute = false) const;

    [[nodiscard]] bool ResolveMemoizedTextures(SampledTextureMemo& memo,
                                               std::span<const GPUVAddr> handle_addresses,
                                               std::span<ImageViewInOut> views,
                                               std::span<SamplerId> samplers,
                                               bool is_compute = false);

    void MemoizeTextures(SampledTextureMemo& memo, std::span<const TextureHandleRead> reads,
                         std::span<const ImageViewInOut> views,
                         std::span<const SamplerId> samplers, bool is_compute = false);

    /// Handle feedback loops during draws. `first_fragment_view`: the index of the fragment
    /// stage's first view (views are in stage order; EDEN_NX2_RX_RT_FIT=3 orders those alone
    /// inside the render pass).
    void CheckFeedbackLoop(std::span<const ImageViewInOut> views, size_t first_fragment_view);

    /// Get the sampler from the graphics/compute descriptor table in the specified index
    Sampler* GetSampler(u32 index, bool compute);

    /// Get the sampler id from the graphics/compute descriptor table in the specified index
    SamplerId GetSamplerId(u32 index, bool compute);

    /// Return a constant reference to the given sampler id
    [[nodiscard]] const Sampler& GetSampler(SamplerId id) const noexcept;

    /// Return a reference to the given sampler id
    [[nodiscard]] Sampler& GetSampler(SamplerId id) noexcept;

    /// Refresh the state for graphics/compute image view and sampler descriptors
    void SynchronizeDescriptors(bool compute);

    /// The compute half of it, with the pools given.
    void SynchronizeComputeDescriptors(GPUVAddr tic_address, u32 tic_limit, GPUVAddr tsc_address,
                                       u32 tsc_limit);

    /// Updates the Render Targets if they can be rescaled
    /// @retval True if the Render Targets have been rescaled.
    bool RescaleRenderTargets(bool is_clear = false);

    /// Update bound render targets and upload memory if necessary
    /// @param is_clear True when the render targets are being used for clears
    void UpdateRenderTargets(bool is_clear);

    /// Find a framebuffer with the currently bound render targets
    /// UpdateRenderTargets should be called before this
    Framebuffer* GetFramebuffer();

    /// Find a color-only framebuffer for clearing a single slot without smaller unrelated targets.
    Framebuffer* GetColorClearFramebuffer(u32 slot) {
        const auto id = GetFramebufferId(render_targets.ForColorClear(slot));
        return &slot_framebuffers[id];
    }

    /// Mark images in a range as modified from the CPU
    void WriteMemory(DAddr cpu_addr, size_t size);

    /// After a DMA copy of [src_addr, +size) to [dest_addr, +size) in guest memory: marks the
    /// images over the destination whose contents guest memory now holds. gpu_written_dest are
    /// the destination ranges that took buffer cache GPU writes, which guest memory lacks.
    void WriteDmaCopy(GPUVAddr src_addr, GPUVAddr dest_addr, size_t size,
                      std::span<const std::pair<DAddr, size_t>> gpu_written_dest);

    /// What a CPU write of [cpu_addr, +size) does to an image over it.
    void MarkImageWritten(ImageId image_id, Image& image, DAddr cpu_addr, size_t size);

    /// Download contents of host images to guest memory in a region
    void DownloadMemory(DAddr cpu_addr, size_t size);

    /// EDEN_NX2_JOIN_WRITEBACK=1 (Vulkan; The Duskbloods network test, core/nx2_game_defaults.h):
    /// GPU-written bad overlaps of a new image go to guest memory before it loads from there.
    [[nodiscard]] static bool JoinWritebackEnabled() noexcept {
        static Common::Nx2Switch::Cache<bool> cache;
        return WritebackSwitch(cache, "EDEN_NX2_JOIN_WRITEBACK");
    }
    /// EDEN_NX2_GC_DOWNLOAD_OVERLAPS=1 (likewise): GPU-written bad overlaps go to guest memory
    /// before the collector drops them.
    [[nodiscard]] static bool CollectorWritebackEnabled() noexcept {
        static Common::Nx2Switch::Cache<bool> cache;
        return WritebackSwitch(cache, "EDEN_NX2_GC_DOWNLOAD_OVERLAPS");
    }
    [[nodiscard]] static bool WritebackSwitch(Common::Nx2Switch::Cache<bool>& cache,
                                              const char* name) noexcept {
        return cache.Get([name] {
            const char* const value = Common::Nx2Switch::GetEnv(name);
            return value != nullptr && value[0] != '0' &&
                   Settings::values.renderer_backend.GetValue() ==
                       Settings::RendererBackend::Vulkan;
        });
    }
    /// Whether an image's GPU-written data can be written back to guest memory at its address.
    [[nodiscard]] bool CanWriteBackOverlap(const ImageBase& image) const;
    void WriteBackBadOverlaps(ImageId new_image_id);
    /// Guest memory still holds the image as it is now, from a join write-back.
    [[nodiscard]] bool WrittenBackForJoins(const ImageBase& image) const noexcept;

    std::optional<VideoCore::RasterizerDownloadArea> GetFlushArea(DAddr cpu_addr, u64 size);

    /// Images a guest CPU read latched forced_flushed and still has (EDEN_NX2_READ_LATCH_AGE or
    /// EDEN_NX2_REACTIVE_STATS; 0 without both).
    [[nodiscard]] size_t ReadLatchedImages() const noexcept {
        return read_latches.Size();
    }

    /// Remove images in a region
    void UnmapMemory(DAddr cpu_addr, size_t size);

    /// Remove images in a region
    void UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size);

    /// nullopt: not a slice copy between volumes. false: the volumes are not cached, the 2D
    /// engine copies it in guest memory.
    std::optional<bool> CopyVolumeSlice(const Tegra::Engines::Fermi2D::Surface& dst,
                                        const Tegra::Engines::Fermi2D::Surface& src,
                                        const Tegra::Engines::Fermi2D::Config& copy);

    /// Blit an image with the given parameters
    bool BlitImage(const Tegra::Engines::Fermi2D::Surface& dst,
                   const Tegra::Engines::Fermi2D::Surface& src,
                   const Tegra::Engines::Fermi2D::Config& copy);

    /// Stand-in for a DLSS evaluation: temporal upscale of src into dst (see the runtime's
    /// TemporalUpscale). False when unsupported; the caller keeps its own fallback.
    bool TemporalUpscale(const Tegra::Engines::Fermi2D::Surface& dst,
                         const Tegra::Engines::Fermi2D::Surface& src,
                         const Tegra::Engines::Fermi2D::Surface& motion_vectors,
                         std::array<f32, 2> jitter, std::array<f32, 2> motion_scale,
                         bool use_history,
                         std::optional<std::array<u32, 2>> render_region = std::nullopt,
                         std::optional<std::array<u32, 2>> output_region = std::nullopt,
                         const UpscaleDepth* depth = nullptr);

    /// Try to find a cached image view in the given CPU address
    [[nodiscard]] std::pair<ImageView*, bool> TryFindFramebufferImageView(
        const Tegra::FramebufferConfig& config, DAddr cpu_addr);

    /// Return true when there are uncommitted images to be downloaded
    [[nodiscard]] bool HasUncommittedFlushes() const noexcept;

    /// Whether CommitAsyncFlushes would commit anything (downloads or their buffers).
    [[nodiscard]] bool HasAsyncFlushWork() const noexcept;

    /// Return true when the caller should wait for async downloads
    [[nodiscard]] bool ShouldWaitAsyncFlushes() const noexcept;

    /// Commit asynchronous downloads
    void CommitAsyncFlushes();

    /// Pop asynchronous downloads
    void PopAsyncFlushes();

    [[nodiscard]] ImageId DmaImageId(const Tegra::DMA::ImageOperand& operand, bool is_upload);

    [[nodiscard]] std::pair<Image*, BufferImageCopy> DmaBufferImageCopy(
        const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::BufferOperand& buffer_operand,
        const Tegra::DMA::ImageOperand& image_operand, ImageId image_id, bool modifies_image);

    void DownloadImageIntoBuffer(Image* image, BufferType buffer, size_t buffer_offset,
                                 std::span<const VideoCommon::BufferImageCopy> copies,
                                 GPUVAddr address = 0, size_t size = 0);

    /// Return true when a CPU region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(DAddr addr, size_t size);

    /// Whether a copy into (is_write) or out of this range takes the Switch 1 GOB order, as the
    /// image there is read (ImageInfo::maxwell_gobs)
    [[nodiscard]] bool UsesMaxwellGobsAt(GPUVAddr gpu_addr, size_t size, bool is_write);

    /// EDEN_NX2_LIGHT_DRAW: whether another draw to the current render targets would do more to
    /// them than mark them modified (PrepareImage): a feedback loop barrier, an upload of
    /// CPU-modified contents, sparse binding, or a copy from an alias written after one of them.
    [[nodiscard]] bool RenderTargetsNeedRepeat() const;

    /// EDEN_NX2_LIGHT_DRAW: the same for the images a draw samples or stores to (FillImageViews):
    /// CPU-modified contents or an alias written after one of them.
    [[nodiscard]] bool ViewsNeedRepeat(std::span<const ImageViewInOut> views) const;

    /// EDEN_NX2_RX_RT_FIT=3: whether the draw last set up in full (CheckFeedbackLoop) samples a
    /// color target's image, and so it and the light draws after it get a feedback barrier inside
    /// the render pass before they draw (Vulkan::RecordInPassFeedbackBarrier).
    [[nodiscard]] bool Nx2InPassFeedback() const noexcept {
        return nx2_in_pass_feedback;
    }

    /// EDEN_NX2_REACTIVE_STATS: counts why an image keeps a draw off the light way (the two
    /// above answered yes) and logs the first images (an empty id: a feedback loop).
    void Nx2NoteRepeat(Common::Nx2Reactive::Counter reason, ImageId image_id) const;

    /// EDEN_NX2_REACTIVE_STATS: logs the images that kept draws off the light way most and the
    /// alias pairs synchronized most since the last call, then forgets them (the rasterizer's
    /// report, every ~10 s).
    void Nx2ReportTop();

    /// EDEN_NX2_LIGHT_UNIFORM: how many times a memory write found an image (WriteMemory) so far.
    [[nodiscard]] u64 WriteHits() const noexcept {
        return write_hits.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool IsRescaling() const noexcept;

    [[nodiscard]] bool IsRescaling(const ImageViewBase& image_view) const noexcept;

    /// Changes whenever an image view id may name another view (views freed) or an image's
    /// rescale state changed (EDEN_NX2_DESC_REUSE).
    [[nodiscard]] u64 ImageViewEpoch() const noexcept {
        return image_view_epoch;
    }

    /// Queue a compute image for the next fence's download when it is the water collision map.
    bool PublishComputeCollisionImage(u32 index);

    /// Create channel state.
    void CreateChannel(Tegra::Control::ChannelState& channel) final override;

    /// Prepare an image to be used
    void PrepareImage(ImageId image_id, bool is_modification, bool invalidate);

    Common::SpinRecursiveMutex mutex;
    /// The pages an image was ever registered or tracked on: elsewhere the cache holds nothing,
    /// and guest accesses skip its lock (RasterizerVulkan::MayHoldImages).
    VideoCommon::PageFilter page_filter;
    /// Subset of page_filter: pages an image marked ImageFlagBits::GpuModified has ever covered.
    /// Flush/read-area paths that only inspect GPU-modified images skip texture_cache.mutex
    /// elsewhere (RasterizerVulkan::MayHoldGpuModifiedImages).
    VideoCommon::PageFilter gpu_modified_page_filter;

    [[nodiscard]] bool HasReadLatchAge() const noexcept {
        return read_latch_age != 0;
    }

private:
    /// Iterate over all page indices in a range
    template <typename Func>
    static void ForEachCPUPage(DAddr addr, size_t size, Func&& func) {
        static constexpr bool RETURNS_BOOL = std::is_same_v<std::invoke_result<Func, u64>, bool>;
        const u64 page_end = (addr + size - 1) >> YUZU_PAGEBITS;
        for (u64 page = addr >> YUZU_PAGEBITS; page <= page_end; ++page) {
            if constexpr (RETURNS_BOOL) {
                if (func(page)) {
                    break;
                }
            } else {
                func(page);
            }
        }
    }

    template <typename Func>
    static void ForEachGPUPage(GPUVAddr addr, size_t size, Func&& func) {
        static constexpr bool RETURNS_BOOL = std::is_same_v<std::invoke_result<Func, u64>, bool>;
        const u64 page_end = (addr + size - 1) >> YUZU_PAGEBITS;
        for (u64 page = addr >> YUZU_PAGEBITS; page <= page_end; ++page) {
            if constexpr (RETURNS_BOOL) {
                if (func(page)) {
                    break;
                }
            } else {
                func(page);
            }
        }
    }

    void OnGPUASRegister(size_t map_id) final override;

    /// Runs the Garbage Collector.
    void RunGarbageCollector();

    /// Find or create an image view in the guest descriptor table
    ImageViewId VisitImageView(u32 index, bool compute);

    /// Find or create a framebuffer with the given render target parameters
    FramebufferId GetFramebufferId(const RenderTargets& key);

    /// Refresh the contents (pixel data) of an image
    [[nodiscard]] bool IsDownloadable(const ImageBase& image) const noexcept;

    void RefreshContents(Image& image, ImageId image_id);

    /// Upload data from guest to an image
    template <typename StagingBuffer>
    void UploadImageContents(Image& image, StagingBuffer& staging_buffer,
                             bool skip_zero_check = false);

    /// EDEN_NX2_ZERO_UPLOAD (on; =0 off): an image whose guest memory is all zeros is uploaded
    /// as zeros without the CPU unswizzle.
    [[nodiscard]] static bool ZeroUploadEnabled();
    /// 0 off, 1 on, 2 on and checked: the unswizzle still runs and its result is compared.
    [[nodiscard]] static int ZeroUploadMode();
    void CheckZeroUpload(Image& image, std::span<u8> mapped_span,
                         std::span<const BufferImageCopy> copies);

    /// Create a new image view from a guest descriptor
    [[nodiscard]] ImageViewId CreateImageView(const TICEntry& config);

    /// Find or create an image from the given parameters
    [[nodiscard]] ImageId FindOrInsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                            RelaxedOptions options = RelaxedOptions{});

    /// Find an image from the given parameters
    [[nodiscard]] ImageId FindImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                    RelaxedOptions options);

    /// Create an image from the given parameters
    [[nodiscard]] ImageId InsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                      RelaxedOptions options);

    /// Create a new image and join perfectly matching existing images
    /// Remove joined images from the cache
    [[nodiscard]] ImageId JoinImages(const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr);

    [[nodiscard]] ImageId FindDMAImage(const ImageInfo& info, GPUVAddr gpu_addr);

    /// Return a blit image pair from the given guest blit parameters
    [[nodiscard]] std::optional<BlitImages> GetBlitImages(
        const Tegra::Engines::Fermi2D::Surface& dst, const Tegra::Engines::Fermi2D::Surface& src,
        const Tegra::Engines::Fermi2D::Config& copy);

    /// Find or create a sampler from a guest descriptor sampler
    [[nodiscard]] SamplerId FindSampler(const TSCEntry& config, bool compute);

    /// Find or create an image view for the given color buffer index
    [[nodiscard]] ImageViewId FindColorBuffer(size_t index);

    /// Find or create an image view for the depth buffer
    [[nodiscard]] ImageViewId FindDepthBuffer();

    /// Find or create a view for a render target with the given image parameters
    [[nodiscard]] ImageViewId FindRenderTargetView(const ImageInfo& info, GPUVAddr gpu_addr);

    /// EDEN_NX2_RX_RT_FIT: the narrowest image with a render target's memory that holds the surface
    /// clip, if any (nx2_reactive_flush.h RtFit)
    [[nodiscard]] ImageId Nx2FindFitTarget(const ImageInfo& info, GPUVAddr gpu_addr);

    /// RescaleRenderTargets' `force` (every render target looked up again): `control_dirty`
    /// (RenderTargetControl), or EDEN_NX2_RX_RT_FIT's lookups (nx2_reactive_flush.h
    /// FitLookupForced); with the switch notes the surface clip at every call
    [[nodiscard]] bool Nx2FitForcesLookup(bool control_dirty);

    /// Iterates over all the images in a region calling func
    template <typename Func>
    void ForEachImageInRegion(DAddr cpu_addr, size_t size, Func&& func);

    template <typename Func>
    void ForEachImageInRegionGPU(size_t as_id, GPUVAddr gpu_addr, size_t size, Func&& func);

    template <typename Func>
    void ForEachSparseImageInRegion(size_t as_id, GPUVAddr gpu_addr, size_t size, Func&& func);

    /// Iterates over all the images in a region calling func
    template <typename Func>
    void ForEachSparseSegment(ImageBase& image, Func&& func);

    /// Find or create an image view in the given image with the passed parameters
    [[nodiscard]] ImageViewId FindOrEmplaceImageView(ImageId image_id, const ImageViewInfo& info);

    /// Register image in the page table
    void RegisterImage(ImageId image);

    /// Unregister image from the page table
    void UnregisterImage(ImageId image);

    /// Track CPU reads and writes for image
    void TrackImage(ImageBase& image, ImageId image_id);

    /// Stop tracking CPU reads and writes for image
    void UntrackImage(ImageBase& image, ImageId image_id);

    /// Records a CPU write into a large 2D image page by page instead of untracking it whole.
    /// Returns false when the image does not qualify (the caller marks it modified as usual).
    bool MarkPartialWrite(ImageBase& image, DAddr cpu_addr, size_t size);

    /// Uploads a large plain 2D image in chunks; false if it does not qualify.
    bool UploadInChunks(Image& image);

    /// Records a GPU remap of a small part of a large 2D image for a partial re-upload instead of
    /// marking the whole image remapped (which replaces it). False if the image does not qualify.
    bool MarkPartialRemap(ImageBase& image, GPUVAddr gpu_addr, size_t size);

    /// Tracks the pages of a partial write again and forgets them.
    void RestorePartialPages(ImageBase& image);

    /// Uploads the block rows the recorded pages cover. Returns false if the layout is not handled.
    bool RefreshPartialContents(Image& image);

    /// Delete image from the cache
    void DeleteImage(ImageId image, bool immediate_delete = false);

    /// Remove image views references from the cache
    void RemoveImageViewReferences(std::span<const ImageViewId> removed_views);

    /// Remove framebuffers using the given image views from the cache
    void RemoveFramebuffers(std::span<const ImageViewId> removed_views);

    /// Removes the views DeleteImage queued while defer_view_removal was set, in one pass over the
    /// view tables and framebuffers instead of one pass per deleted image.
    void FlushDeferredViewRemovals();

    /// Mark an image as modified from the GPU
    void MarkModification(ImageBase& image) noexcept;

    /// Synchronize image aliases, copying data if needed
    void SynchronizeAliases(ImageId image_id);

    /// Prepare an image view to be used
    void PrepareImageView(ImageViewId image_view_id, bool is_modification, bool invalidate);

    /// Execute copies from one image to the other, even if they are incompatible
    void CopyImage(ImageId dst_id, ImageId src_id, std::vector<ImageCopy> copies);

    /// Bind an image view as render target, downloading resources preemtively if needed
    void BindRenderTarget(ImageViewId* old_id, ImageViewId new_id);

    /// EDEN_NX2_REACTIVE_STATS: counts a render target download BindRenderTarget queued, by why
    /// the image is forced_flushed, and logs the image at its first one.
    void NoteReactiveRtDownload(ImageBase& image);

    /// Create a render target from a given image and image view parameters
    [[nodiscard]] std::pair<FramebufferId, ImageViewId> RenderTargetFromImage(
        ImageId, const ImageViewInfo& view_info);

    /// Returns true if the current clear parameters clear the whole image of a given image view
    [[nodiscard]] bool IsFullClear(ImageViewId id);

    [[nodiscard]] std::pair<u32, u32> PrepareDmaImage(ImageId dst_id, GPUVAddr base_addr,
                                                      bool mark_as_modified);

    bool ImageCanRescale(ImageBase& image);
    void InvalidateScale(Image& image);
    bool ScaleUp(Image& image);
    bool ScaleDown(Image& image);
    u64 GetScaledImageSizeBytes(const ImageBase& image);

    void QueueAsyncDecode(Image& image, ImageId image_id);
    void TickAsyncDecode();

    void QueueAsyncUnswizzle(Image& image, ImageId image_id);
    void TickAsyncUnswizzle();

    Runtime& runtime;

    Tegra::MaxwellDeviceMemoryManager& device_memory;
    std::deque<TextureCacheGPUMap> gpu_page_table_storage;

    RenderTargets render_targets;
    u64 render_targets_serial = 0;
    u32 rt_active_mask = 0;
    std::array<ImageId, 8> rt_image_id{};
    ImageId rt_depth_image_id{};
    u64 texture_bindings_serial = 0;
    u64 last_feedback_loop_serial = 0;
    u64 last_feedback_texture_serial = 0;
    bool last_feedback_loop_result = false;
    /// EDEN_NX2_RX_RT_FIT=3: see Nx2InPassFeedback
    bool nx2_in_pass_feedback = false;
    FramebufferId last_framebuffer_id{};
    u64 last_framebuffer_serial = 0;

    ::Common::unordered_map<RenderTargets, FramebufferId> framebuffers;
    ::Common::unordered_map<u64, std::vector<ImageMapId>, Common::IdentityHash<u64>> page_table;
    ::Common::unordered_map<ImageId, boost::container::small_vector<ImageViewId, 16>> sparse_views;

    DAddr virtual_invalid_space{};

    /// Applies EDEN_NX2_TC_EXPECTED_MIB / EDEN_NX2_TC_CRITICAL_MIB and logs the thresholds.
    void ApplyThresholdOverrides(bool log = true);

    /// The CPU address an image at gpu_addr is keyed by: its backing, or a fixed stand-in.
    [[nodiscard]] std::optional<DAddr> ImageCpuAddress(GPUVAddr gpu_addr, size_t size) const;

    bool has_deleted_images = false;
    bool is_rescaling = false;
    /// The bound depth target is wider than tall by padding only (see FindDepthBuffer).
    bool depth_target_padded = false;
    u64 total_used_memory = 0;
    u64 minimum_memory;
    u64 expected_memory;
    u64 critical_memory;
    size_t gpu_unswizzle_maxsize = 0;
    size_t swizzle_chunk_size = 0;
    u32 swizzle_slices_per_batch = 0;

    struct BufferDownload {
        GPUVAddr address;
        size_t size;
    };

    using PendingDownload = PendingImageDownload<Image>;

    Common::SlotVector<Image> slot_images;
    Common::SlotVector<ImageMapView> slot_map_views;
    Common::SlotVector<ImageView> slot_image_views;
    Common::SlotVector<ImageAlloc> slot_image_allocs;
    Common::SlotVector<Sampler> slot_samplers;
    Common::SlotVector<Framebuffer> slot_framebuffers;
    Common::SlotVector<BufferDownload> slot_buffer_downloads;

    // TODO: This data structure is not optimal and it should be reworked

    std::vector<PendingDownload> uncommitted_downloads;
    std::deque<std::vector<PendingDownload>> committed_downloads;
    std::vector<AsyncBuffer> uncommitted_async_buffers;
    std::deque<std::vector<AsyncBuffer>> async_buffers;
    std::deque<AsyncBuffer> async_buffers_death_ring;

    struct LRUItemParams {
        using ObjectType = ImageId;
        using TickType = u64;
    };
    Common::LeastRecentlyUsedCache<LRUItemParams> lru_cache;

 #ifdef YUZU_LEGACY
    static constexpr size_t TICKS_TO_DESTROY = 6;
 #else
    static constexpr size_t TICKS_TO_DESTROY = 8;
#endif
    DelayedDestructionRing<Image, TICKS_TO_DESTROY> sentenced_images;
    DelayedDestructionRing<ImageView, TICKS_TO_DESTROY> sentenced_image_view;
    DelayedDestructionRing<Framebuffer, TICKS_TO_DESTROY> sentenced_framebuffers;

    ::Common::unordered_map<GPUVAddr, ImageAllocId> image_allocs_table;

    Common::ScratchBuffer<u8> swizzle_data_buffer;
    Common::ScratchBuffer<u8> unswizzle_data_buffer;

    /// Lock-free software read traps when reactive flushing is enabled.
    [[nodiscard]] static bool SoftwareReadTrapsActive() noexcept {
        return ::Common::Nx2Reactive::SoftwareReadTrapsEnabled(
            Settings::values.use_reactive_flushing.GetValue(),
            Settings::values.cpu_backend.GetValue() == Settings::CpuBackend::Nce);
    }

    void ArmReadTraps(DAddr cpu_addr, u64 size) {
        if (!SoftwareReadTrapsActive() || size == 0 || cpu_addr >= ~(1ULL << 40)) {
            return;
        }
        const DAddr begin = Common::AlignDown(cpu_addr, Core::DEVICE_PAGESIZE);
        const DAddr end = Common::AlignUp(cpu_addr + size, Core::DEVICE_PAGESIZE);
        device_memory.ArmSoftwareReadTraps(begin, end - begin);
    }

    void MarkImageGpuModifiedPages(ImageBase& image) {
        if (False(image.flags & ImageFlagBits::Sparse)) {
            if (image.cpu_addr < ~(1ULL << 40)) {
                gpu_modified_page_filter.Mark(image.cpu_addr, image.guest_size_bytes);
            }
            return;
        }
        ForEachSparseSegment(image, [this]([[maybe_unused]] GPUVAddr gpu_addr, DAddr cpu_addr,
                                           size_t size) {
            gpu_modified_page_filter.Mark(cpu_addr, size);
        });
    }

    void ArmImageReadTraps(ImageBase& image) {
        if (!SoftwareReadTrapsActive() || False(image.flags & ImageFlagBits::Tracked)) {
            return;
        }
        if (False(image.flags & ImageFlagBits::Sparse)) {
            ArmReadTraps(image.cpu_addr, image.guest_size_bytes);
            return;
        }
        ForEachSparseSegment(image,
                             [this]([[maybe_unused]] GPUVAddr gpu_addr, DAddr cpu_addr,
                                    size_t size) { ArmReadTraps(cpu_addr, size); });
    }
    u64 modification_tick = 0;
    u64 frame_tick = 0;
    std::vector<ImageId> bad_overlap_ids;

    [[nodiscard]] static u64 BadOverlapEvictAge() noexcept {
        static const u64 age = [] {
            const char* value = std::getenv("EDEN_NX2_TC_EVICT_BAD_OVERLAP");
            return value != nullptr ? std::strtoull(value, nullptr, 10) : 4ULL;
        }();
        return age;
    }

    void TrackBadOverlap(ImageBase& image, ImageId image_id) {
        image.flags |= ImageFlagBits::BadOverlap;
        if (CollectorWritebackEnabled() || BadOverlapEvictAge() == 0 ||
            image.bad_overlap_index != SIZE_MAX) {
            return;
        }
        image.bad_overlap_index = bad_overlap_ids.size();
        bad_overlap_ids.push_back(image_id);
    }

    void UntrackBadOverlap(ImageBase& image) noexcept {
        const size_t idx = image.bad_overlap_index;
        if (idx == SIZE_MAX) {
            return;
        }
        const ImageId last_id = bad_overlap_ids.back();
        bad_overlap_ids[idx] = last_id;
        slot_images[last_id].bad_overlap_index = idx;
        bad_overlap_ids.pop_back();
        image.bad_overlap_index = SIZE_MAX;
    }
    /// EDEN_NX2_READ_LATCH_AGE (0: off; nx2_reactive_flush.h)
    const u64 read_latch_age = Nx2Reactive::ReadLatchAge();
    /// EDEN_NX2_RX_NO_RT_LATCH (diagnostic: CPU reads latch no image)
    const bool no_rt_latch = Nx2Reactive::NoRtLatch();
    /// EDEN_NX2_RX_MASKED_TARGETS: a draw marks only the render targets it can write
    const bool masked_targets = Nx2Reactive::MaskedTargets();
    /// EDEN_NX2_RX_RT_FIT (0: off; 1: with color feedback loop barriers; 2: without; 3: with
    /// them inside the render pass). Modes 1 and 3 need barrier_feedback_loops: off, they are 0.
    const u32 rt_fit = Nx2Reactive::FitOrdersFeedback(Nx2Reactive::RtFit()) &&
                               !Settings::values.barrier_feedback_loops.GetValue()
                           ? 0U
                           : Nx2Reactive::RtFit();
    /// EDEN_NX2_RX_RT_FIT: the surface clip and engine RescaleRenderTargets last saw
    /// (Nx2FitForcesLookup)
    Nx2Reactive::FitClipMemo nx2_fit_clip{};
    /// EDEN_NX2_SKIP_CLEAR_UPLOAD=1: skip initial guest-memory upload in JoinImages when a full
    /// clear of the newly created render target immediately follows.
    bool nx2_skip_clear_upload{};
    u64 nx2_clear_uploads_skipped{};
    u64 nx2_clear_upload_bytes_skipped{};
    /// EDEN_NX2_REACTIVE_STATS: per image, draws it kept off the light way and the last reason;
    /// per (image, alias) pair, synchronizations (Nx2ReportTop)
    struct Nx2RepeatCount {
        u64 count{};
        u32 reason{};
        std::string text; ///< The image as first seen in the window (it may be deleted since)
    };
    struct Nx2PairCount {
        u64 count{};
        std::string text;
    };
    mutable std::mutex nx2_top_mutex;
    mutable std::unordered_map<u32, Nx2RepeatCount> nx2_repeat_top;
    std::unordered_map<u64, Nx2PairCount> nx2_alias_pairs;
    [[nodiscard]] std::string Nx2ImageText(ImageId image_id) const;
    /// The images GetFlushArea latched (nx2_read_latched), kept with the switch or the stats
    const bool track_read_latches =
        read_latch_age != 0 || ::Common::Nx2Reactive::StatsEnabled();
    Nx2Reactive::ReadLatchList<ImageId> read_latches;
    /// Clears the read latch of the images no CPU read saw for read_latch_age frames (TickFrame,
    /// every AgeStep frames).
    void AgeReadLatches();
    u64 image_view_epoch = 0; ///< See ImageViewEpoch
    std::atomic<u64> write_hits{}; ///< See WriteHits

    Common::ThreadWorker texture_decode_worker{1, "TextureDecoder", {},
                                               Common::ThreadPlacement::Efficiency};
    std::vector<std::unique_ptr<AsyncDecodeContext>> async_decodes;
    /// Guest memory images were uploaded from since the last cold hint (device address, size).
    std::vector<std::pair<DAddr, u64>> uploaded_ranges;

    std::deque<PendingUnswizzle> unswizzle_queue;
    u8 current_unswizzle_frame{};

    // Join caching
    boost::container::small_vector<ImageId, 4> join_overlap_ids;
    ::Common::unordered_set<ImageId> join_overlaps_found;
    boost::container::small_vector<ImageId, 4> join_left_aliased_ids;
    boost::container::small_vector<ImageId, 4> join_right_aliased_ids;
    ::Common::unordered_set<ImageId> join_ignore_textures;
    boost::container::small_vector<ImageId, 4> join_bad_overlap_ids;
    struct JoinCopy {
        bool is_alias;
        ImageId id;
    };
    boost::container::small_vector<JoinCopy, 4> join_copies_to_do;
    ::Common::unordered_map<ImageId, size_t> join_alias_indices;
};

} // namespace VideoCommon
