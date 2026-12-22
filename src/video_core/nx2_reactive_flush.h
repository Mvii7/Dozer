// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <optional>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"
#include "common/nx2_reactive.h"
#include "common/nx2_switch.h"
#include "video_core/rasterizer_download_area.h"

/// Experimental reactive flushing switches (off by default; they matter with use_reactive_flushing
/// on, where guest CPU reads of GPU-cached pages reach RasterizerVulkan::GetFlushArea).
namespace VideoCommon::Nx2Reactive {

/// EDEN_NX2_FLUSH_FIRST_READ=1: a guest CPU read that notes a buffer page (NoteCpuRead) the GPU
/// wrote (IsRegionGpuModified) flushes it once, synchronously (OnCPURead's FlushRegion). Without
/// it buffer reads are always preemptive: data the GPU wrote before the page was noted reaches the
/// guest only if the buffer is bound as written again and a fence copies it back, never with the
/// GPU idle (the first "clear, GPU writes, poll" round is lost). Later reads are left to the
/// fence copy back, as before.
[[nodiscard]] inline bool FlushFirstRead() noexcept {
    static const bool enabled =
        Common::Nx2Reactive::ParseFlag(Common::Nx2Reactive::GetEnv("EDEN_NX2_FLUSH_FIRST_READ"));
    return enabled;
}

/// Whether a GetFlushArea flushes its buffer pages (FlushFirstRead).
[[nodiscard]] constexpr bool FirstReadFlushes(bool enabled, bool newly_noted,
                                              bool gpu_modified) noexcept {
    return enabled && newly_noted && gpu_modified;
}

/// GetFlushArea's answer from the texture cache's (if it has GPU-modified images there) and the
/// read's buffer pages [page_start, page_end). Without a buffer flush it is the texture cache's,
/// else those pages, preemptive (as without FlushFirstRead). With one, already-preemptive texture
/// areas are left alone (skip_texture) instead of expanding the read into a texture finish.
[[nodiscard]] inline VideoCore::RasterizerDownloadArea CombineFlushArea(
    const std::optional<VideoCore::RasterizerDownloadArea>& texture_area, DAddr page_start,
    DAddr page_end, bool flush_buffer) noexcept {
    if (texture_area) {
        VideoCore::RasterizerDownloadArea area = *texture_area;
        if (flush_buffer) {
            if (area.preemtive) {
                return VideoCore::RasterizerDownloadArea{
                    .start_address = page_start,
                    .end_address = page_end,
                    .preemtive = false,
                    .skip_texture = true,
                };
            }
            area.start_address = (std::min)(area.start_address, page_start);
            area.end_address = (std::max)(area.end_address, page_end);
            area.preemtive = false;
            area.skip_texture = false;
        }
        return area;
    }
    return VideoCore::RasterizerDownloadArea{
        .start_address = page_start,
        .end_address = page_end,
        .preemtive = !flush_buffer,
        .skip_texture = flush_buffer,
    };
}

/// EDEN_NX2_READ_LATCH_AGE=<frames> (0 / unset: off). What a guest CPU read latches is kept
/// while the guest keeps reading it: buffer pages it read (copied back at every fence) not read
/// again for more than that many frames are dropped from the CPU-read ranges, and images a read
/// made forced_flushed (downloaded at every render target bind) lose it the same way. Images
/// forced_flushed from their creation (pitch linear, reactive flushing off) keep it. Every
/// AgeStep frames each core's cached read area is forgotten (State::read_area_epoch) so its next
/// read of GPU-cached memory reaches GetFlushArea again and refreshes the age. A page or image
/// read again after it was dropped is latched again; until then the first-read gap is back
/// (EDEN_NX2_FLUSH_FIRST_READ closes it for buffers; a dropped image's next read downloads it).
/// Unset, buffer pages of Switch 2 titles still age where software read traps catch that next
/// read (BufferCache::EffectiveReadLatchAge); =0 keeps them for good.
[[nodiscard]] inline u64 ReadLatchAge() noexcept {
    static const u64 frames =
        Common::Nx2Reactive::ParseFrames(Common::Nx2Reactive::GetEnv("EDEN_NX2_READ_LATCH_AGE"));
    return frames;
}

[[nodiscard]] inline bool ReadLatchAgeSet() noexcept {
    static const bool set = [] {
        const char* const value = Common::Nx2Reactive::GetEnv("EDEN_NX2_READ_LATCH_AGE");
        return value != nullptr && value[0] != '\0';
    }();
    return set;
}

/// Frames between aging steps: a quarter of the age, so a latch read at least that often stays.
[[nodiscard]] constexpr u64 AgeStep(u64 age) noexcept {
    return age / 4 != 0 ? age / 4 : 1;
}

/// Whether a latch last read at frame `last` is older than `age` at frame `frame`.
[[nodiscard]] constexpr bool Expired(u64 frame, u64 last, u64 age) noexcept {
    return frame > last && frame - last > age;
}

/// The frame each CPU-read buffer page was last read in.
class ReadPageAges {
public:
    static constexpr u64 PAGE_BITS = 12;

    /// The guest read [addr, addr + size) at `frame`.
    void Note(u64 addr, u64 size, u64 frame) {
        if (size == 0) {
            return;
        }
        const u64 last = (addr + size - 1) >> PAGE_BITS;
        for (u64 page = addr >> PAGE_BITS; page <= last; ++page) {
            frames[page] = frame;
        }
    }

    /// Notes at `frame` every page touched(page address) is true for.
    template <typename Func>
    void Refresh(u64 frame, Func&& touched) {
        for (auto& [page, last] : frames) {
            if (touched(page << PAGE_BITS)) {
                last = frame;
            }
        }
    }

    /// How many pages were last read at most `age` frames before `frame`.
    [[nodiscard]] u64 CountWithin(u64 frame, u64 age) const {
        u64 count = 0;
        for (const auto& [page, last] : frames) {
            count += Expired(frame, last, age) ? 0 : 1;
        }
        return count;
    }

    /// Forgets the pages older than `age` at `frame`, calling drop(page address) for each;
    /// returns how many.
    template <typename Func>
    u64 Expire(u64 frame, u64 age, Func&& drop) {
        u64 dropped = 0;
        for (auto it = frames.begin(); it != frames.end();) {
            if (Expired(frame, it->second, age)) {
                drop(it->first << PAGE_BITS);
                it = frames.erase(it);
                ++dropped;
            } else {
                ++it;
            }
        }
        return dropped;
    }

    [[nodiscard]] std::size_t Size() const noexcept {
        return frames.size();
    }

private:
    std::unordered_map<u64, u64> frames;
};

/// The images a CPU read latched (by id), for aging.
template <typename Id>
class ReadLatchList {
public:
    void Add(Id id) {
        ids.push_back(id);
    }

    void Remove(Id id) {
        const auto it = std::find(ids.begin(), ids.end(), id);
        if (it != ids.end()) {
            *it = ids.back();
            ids.pop_back();
        }
    }

    /// Calls expire(id) for each; drops the ids it returns true for (it cleared their latch).
    /// Returns how many.
    template <typename Func>
    u64 Age(Func&& expire) {
        u64 cleared = 0;
        for (std::size_t i = 0; i < ids.size();) {
            if (expire(ids[i])) {
                ids[i] = ids.back();
                ids.pop_back();
                ++cleared;
            } else {
                ++i;
            }
        }
        return cleared;
    }

    [[nodiscard]] std::size_t Size() const noexcept {
        return ids.size();
    }

private:
    std::vector<Id> ids;
};

/// A count switch; 0 (off) when unset or not a number.
[[nodiscard]] inline u64 ReadCount(const char* name) noexcept {
    return Common::Nx2Reactive::ParseFrames(Common::Nx2Reactive::GetEnv(name));
}

/// EDEN_NX2_RX_COALESCE=<fences> (0 / 1 / unset: off). With reactive flushing the buffer cache
/// copies back, at every fence, what the GPU wrote to pages the guest CPU read. Switch 2 titles
/// signal a fence per compute dispatch, which the fence manager skips when it has nothing to
/// download (SkipEmptyFence): a copy back turns each into a real fence, that is a submission (the
/// fence's own Queue) with the render pass ended and the command buffer state invalidated, plus a
/// pipeline barrier pair around the copies. Here a fence that would be skipped but for the buffer
/// copy back leaves it uncommitted (the GPU-written ranges keep accumulating) for at most
/// <fences> - 1 fences; the copy back rides along with the next fence made anyway (texture or
/// query downloads, queued operations, the skip limit), the <fences>th one, or the first one
/// after a frame ended. Only without delayed fences (GPU accuracy not high, fence behavior
/// default / immediate): there a fence's operations (syncpoint, semaphore) run when it is signaled,
/// before the GPU even ran, so the copy back is not ordered with them anyway; with delayed fences
/// it is (data before the syncpoint), and every fence commits as before.
/// =auto or unset: the number adapts per game (CoalesceTuner), where a read catches a copy back
/// not landed yet (read traps or reactive flushing); else off. 0 / 1: off.
[[nodiscard]] inline u64 CoalesceFences() noexcept {
    static Common::Nx2Switch::Cache<u64> cache;
    return cache.Get([] { return ReadCount("EDEN_NX2_RX_COALESCE"); });
}

[[nodiscard]] inline bool CoalesceAuto() noexcept {
    static Common::Nx2Switch::Cache<bool> cache;
    return cache.Get([] {
        const char* value = Common::Nx2Reactive::GetEnv("EDEN_NX2_RX_COALESCE");
        return value == nullptr || value[0] == '\0' || value[0] == 'a' || value[0] == 'A';
    });
}

/// EDEN_NX2_RX_COALESCE=auto: picks the number of fences a copy back may wait, every
/// WindowFrames frames. Guest reads that had to fetch GPU data a fence held back
/// (BufferCache::NoteDeferredRead) halve it when they are many (MinReadsPerFrame on average) and
/// cost more than the fences saved (ReadCost each); a window without that doubles it, up to
/// MaxLimit, but the number that failed is tried again only after a hold (HoldWindows, doubled
/// with each failure up to about a minute, halved with each success). A stray read (Donkey Kong
/// Bananza: about one in a hundred frames) changes nothing; Mario Kart World's, right after its
/// fences (about a hundred a frame at 32), take it down within a few windows.
class CoalesceTuner {
public:
    static constexpr u64 MaxLimit = 64;
    static constexpr u64 StartLimit = 8;
    static constexpr u32 WindowFrames = 30;
    static constexpr u64 MinReadsPerFrame = 2;
    static constexpr u64 ReadCost = 8;
    static constexpr u32 HoldWindows = 4;
    static constexpr u32 MaxBackoffs = 5;

    [[nodiscard]] u64 Limit() const noexcept {
        return limit;
    }

    void NoteDeferred() noexcept {
        ++deferred;
    }

    /// A frame ended: `reads` held back reads since the last call.
    void EndFrame(u64 reads) noexcept {
        window_reads += reads;
        if (++frames < WindowFrames) {
            return;
        }
        const bool costly = window_reads >= MinReadsPerFrame * WindowFrames &&
                            window_reads * ReadCost > deferred;
        frames = 0;
        window_reads = 0;
        deferred = 0;
        if (costly) {
            failed = limit;
            limit = (std::max)(limit / 2, u64{1});
            backoffs = (std::min)(backoffs + 1, MaxBackoffs);
            hold = HoldWindows << backoffs;
            probing = false;
            return;
        }
        if (probing) {
            // A window at the number that failed last went well.
            probing = false;
            failed = 0;
            backoffs = backoffs != 0 ? backoffs - 1 : 0;
        }
        if (limit >= MaxLimit) {
            return;
        }
        if (failed != 0 && limit * 2 >= failed) {
            if (hold != 0) {
                --hold;
                return;
            }
            probing = true;
        }
        limit *= 2;
    }

private:
    u64 limit = StartLimit;
    u64 deferred{};
    u64 window_reads{};
    u32 frames{};
    u64 failed{}; ///< The number reads last took down (0: none), tried again after `hold`
    u32 hold{};   ///< Windows to wait before trying `failed` again
    u32 backoffs{};
    bool probing{};
};

/// Whether a fence commits the buffer cache's pending copy backs now (CoalesceFences): `deferred`
/// fences already left them, `made_anyway` when the fence is made with or without them, `force`
/// after a frame ended.
[[nodiscard]] constexpr bool CommitBufferCopyBack(u64 limit, bool delay_fence, bool made_anyway,
                                                  bool force, u64 deferred) noexcept {
    return limit <= 1 || delay_fence || made_anyway || force || deferred + 1 >= limit;
}

/// Whether a fence is made anyway for CommitBufferCopyBack: `real_work` when it would be a real
/// fence without the copy back (another cache's downloads, query flushes), else `stubbed()` when
/// it would be made, stubbed, for queued operations, query fence work or the skip limit.
template <typename Stubbed>
[[nodiscard]] constexpr bool CoalesceMadeAnyway(bool real_work, Stubbed&& stubbed) {
    return real_work || stubbed();
}

/// EDEN_NX2_RX_ONE_SUBMIT (on unless =0): a fence with downloads to wait for is made real, and a
/// real fence's Queue submits the command buffer (InnerFence::Queue: scheduler.Flush); SignalFence
/// then called FlushCommands, which submits again whenever the rasterizer drew since its last own
/// flush: an empty submission (and state invalidation) per such fence. The second one is left
/// out; nothing was recorded between the two. =0 submits it as before.
[[nodiscard]] inline bool OneSubmit() noexcept {
    static Common::Nx2Switch::Cache<bool> cache;
    return cache.Get([] {
        const char* const value = Common::Nx2Reactive::GetEnv("EDEN_NX2_RX_ONE_SUBMIT");
        return value == nullptr || value[0] == '\0' || Common::Nx2Reactive::ParseFlag(value);
    });
}

/// EDEN_NX2_RX_MASKED_TARGETS=1: a draw marks only the render targets it can write as modified
/// (TextureCache::UpdateRenderTargets): not a color target whose color mask has no channel on, not
/// the depth target with depth and stencil writes off. Each modification makes the target newer
/// than its aliases, so an alias sampled by the next draw is copied from it again: Donkey Kong
/// Bananza's opening scene samples a 2095x1179 R16_FLOAT image whose 2112x1179 alias (same
/// memory, same block linear layout) stays bound as a render target, and every such draw copied
/// the whole image (~27k copies a second). Clears mark their targets as before. Off by default.
[[nodiscard]] inline bool MaskedTargets() noexcept {
    static const bool enabled = Common::Nx2Reactive::ParseFlag(
        Common::Nx2Reactive::GetEnv("EDEN_NX2_RX_MASKED_TARGETS"));
    return enabled;
}

/// Whether a color target's mask lets a draw write it (any of the R, G, B, A bits).
[[nodiscard]] constexpr bool ColorMaskWrites(u32 r, u32 g, u32 b, u32 a) noexcept {
    return (r | g | b | a) != 0;
}

/// Whether a draw marks a render target modified (MaskedTargets): always without the switch or
/// for a clear, else only when it can write it.
[[nodiscard]] constexpr bool MarksTarget(bool enabled, bool is_clear, bool can_write) noexcept {
    return !enabled || is_clear || can_write;
}

/// EDEN_NX2_RX_RT_FIT: a render target lookup takes a narrower image with the target's memory
/// (same address, format and block linear layout, TextureCache::Nx2FindFitTarget) when the
/// guest's surface clip is exactly that image, instead of its own image of the full width. Donkey Kong
/// Bananza's opening scene renders into a 2112x1179 R16_FLOAT target while it samples the same
/// memory as a 2095x1179 texture: as two images, every draw copied the target into the texture
/// (~27k whole image copies a second with reactive flushing on). As one image, a draw reads it
/// as a feedback loop. 1: a color feedback loop ends the render pass before the draw (the
/// barrier makes the previous draws visible, as the copy did); 2 (diagnostic): no barrier, the
/// fork's color feedback policy. 3: as 1, with a pipeline barrier inside the render pass instead
/// of its end (the subpass self-dependency every render pass has, RenderPassCache::Get: color
/// attachment writes before fragment shader reads, by region; the attachments are in the general
/// layout), so the render pass and the light way go on (a light draw records the barrier too);
/// a depth feedback loop still ends the render pass. By region covers a fragment reading the pixel
/// it renders (what the spec defines for a feedback loop; other pixels are left to the driver, an
/// immediate mode GPU waiting for every earlier fragment). Off (0) by default; another value: off.
[[nodiscard]] constexpr u32 RtFitMode(u64 value) noexcept {
    return value <= 3 ? static_cast<u32>(value) : 0U;
}

/// EDEN_NX2_RX_RT_FIT's mode (RtFitMode).
[[nodiscard]] inline u32 RtFit() noexcept {
    static std::atomic<u32> cached_gen{0};
    static std::atomic<u32> cached_mode{0};
    const u32 gen = Common::Nx2Switch::Generation();
    if (cached_gen.load(std::memory_order_acquire) != gen) {
        const u32 mode = RtFitMode(ReadCount("EDEN_NX2_RX_RT_FIT"));
        cached_mode.store(mode, std::memory_order_relaxed);
        cached_gen.store(gen, std::memory_order_release);
        return mode;
    }
    return cached_mode.load(std::memory_order_relaxed);
}

/// Whether an image of width x height may stand for a render target of target_width x
/// target_height (RtFit): narrower than the target (and than an image taken already), as high,
/// and exactly the surface clip: the render area is the whole image (a clear the texture cache
/// takes as full is), and the guest renders nothing outside it. Another clip looks the target
/// up again (RescaleRenderTargets).
[[nodiscard]] constexpr bool FitsTarget(u32 clip_x, u32 clip_width, u32 clip_y, u32 clip_height,
                                        u32 width, u32 height, u32 target_width,
                                        u32 target_height) noexcept {
    return width < target_width && height == target_height && clip_x == 0 && clip_y == 0 &&
           clip_width == width && clip_height == height;
}

/// Whether a draw sampling a color target's image needs a feedback loop barrier (RtFit 1).
[[nodiscard]] constexpr bool FitFeedbackBarrier(u32 mode) noexcept {
    return mode == 1;
}

/// Whether it gets the pipeline barrier inside the render pass instead (RtFit 3).
[[nodiscard]] constexpr bool FitInPassBarrier(u32 mode) noexcept {
    return mode == 3;
}

/// Whether RtFit orders a draw after the previous ones with a barrier (1, 3): that needs
/// barrier_feedback_loops on, and the feedback loop check made at every draw set up in full.
[[nodiscard]] constexpr bool FitOrdersFeedback(u32 mode) noexcept {
    return FitFeedbackBarrier(mode) || FitInPassBarrier(mode);
}

/// Whether RescaleRenderTargets looks every render target up again (RtFit): modes 1 and 2 each
/// time (a surface clip write dirties only RenderTargets), mode 3 only when the surface clip (or
/// the engine) changed since its last call; a target whose registers changed is looked up anyway.
[[nodiscard]] constexpr bool FitForcesLookup(u32 mode, bool clip_changed) noexcept {
    return mode == 1 || mode == 2 || (mode == 3 && clip_changed);
}

/// The surface clip (x, width, y, height) and engine RescaleRenderTargets last saw (RtFit).
struct FitClipMemo {
    std::array<u32, 4> clip{};
    const void* engine{};

    /// Notes what this call sees; whether it differs from the last call's.
    constexpr bool Note(const std::array<u32, 4>& seen, const void* now) noexcept {
        const bool changed = seen != clip || now != engine;
        clip = seen;
        engine = now;
        return changed;
    }
};

/// RescaleRenderTargets' `force` (every target looked up again): RenderTargetControl dirty, or
/// FitForcesLookup. With RtFit on every call notes the clip, whatever else forces the lookups, so
/// a target taken for one clip is looked up again when the next call sees another; off, nothing
/// is noted (as before the switch).
[[nodiscard]] constexpr bool FitLookupForced(u32 mode, bool control_dirty, FitClipMemo& memo,
                                             const std::array<u32, 4>& clip,
                                             const void* engine) noexcept {
    if (mode == 0) {
        return control_dirty;
    }
    const bool changed = memo.Note(clip, engine);
    return control_dirty || FitForcesLookup(mode, changed);
}

/// What CheckFeedbackLoop does for a sampled view with RtFit: nothing more, end the render pass
/// before the draw, or a barrier inside it.
enum class FitFeedback : u32 {
    None,
    EndPass,
    InPass,
};

/// For a view of a color target's image (`target_image`) the draw reads in its fragment stage
/// alone (`fragment_read`: not another stage's view, not a storage image it writes): modes 1 and
/// 3 order the draw after the previous ones, 1 by ending the render pass, 3 with a barrier inside
/// it (the self-dependency's second scope: fragment shader reads), else by ending it too; 0 and 2
/// leave it to the fork's check (a depth target's image ends the render pass there).
[[nodiscard]] constexpr FitFeedback FitFeedbackFor(u32 mode, bool target_image,
                                                   bool fragment_read) noexcept {
    if (!target_image || !FitOrdersFeedback(mode)) {
        return FitFeedback::None;
    }
    return FitInPassBarrier(mode) && fragment_read ? FitFeedback::InPass : FitFeedback::EndPass;
}

/// EDEN_NX2_TRAP_REARM=0: a buffer page's read trap is armed by the first GPU write only; after
/// the guest's first read, only the copies back at fences bring it later GPU writes. Unset: a
/// read lets the next GPU write arm it again (BufferCache::ForgetReadTraps).
[[nodiscard]] inline bool TrapRearm() noexcept {
    static const bool enabled = [] {
        const char* value = Common::Nx2Reactive::GetEnv("EDEN_NX2_TRAP_REARM");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

/// EDEN_NX2_TRAP_POP_DISARM=1: a copy back disarms the read traps of its pages
/// (BufferCache::DisarmCopiedReadTraps). Unset: they stay armed until the guest's next read; the
/// page protection changes cost the fence thread more (Mario Kart World: ~0.2 s per 10 s) than
/// the faults of the pages read again.
[[nodiscard]] inline bool TrapPopDisarm() noexcept {
    static const bool enabled = [] {
        const char* value = Common::Nx2Reactive::GetEnv("EDEN_NX2_TRAP_POP_DISARM");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

/// EDEN_NX2_COPYBACK_WAIT=0: a read trap that finds GPU writes not in guest memory yet always
/// sync flushes. Unset: when they are all in committed copies back, it waits for those to land
/// (BufferCache::WaitForCopyBack).
[[nodiscard]] inline bool CopyBackWait() noexcept {
    static const bool enabled = [] {
        const char* value = Common::Nx2Reactive::GetEnv("EDEN_NX2_COPYBACK_WAIT");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

/// EDEN_NX2_RX_NO_COPYBACK=1 (DIAGNOSTIC ONLY, breaks reactive flushing's point): guest CPU reads
/// note no buffer page (NoteCpuRead), so nothing the GPU writes to buffers is copied back at
/// fences; reads still trap and images still latch.
[[nodiscard]] inline bool NoCopyBack() noexcept {
    static const bool enabled =
        Common::Nx2Reactive::ParseFlag(Common::Nx2Reactive::GetEnv("EDEN_NX2_RX_NO_COPYBACK"));
    return enabled;
}

/// EDEN_NX2_RX_NO_RT_LATCH=1 (DIAGNOSTIC ONLY, breaks reactive flushing's point for images): a
/// guest CPU read of a GPU-modified image latches nothing (no forced_flushed, no
/// PreemtiveDownload on its views) and is answered preemptive: the image is never downloaded for
/// it, the guest reads what its memory last held.
[[nodiscard]] inline bool NoRtLatch() noexcept {
    static const bool enabled =
        Common::Nx2Reactive::ParseFlag(Common::Nx2Reactive::GetEnv("EDEN_NX2_RX_NO_RT_LATCH"));
    return enabled;
}

} // namespace VideoCommon::Nx2Reactive
