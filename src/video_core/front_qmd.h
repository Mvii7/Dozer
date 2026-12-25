// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

#include "common/assert.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "common/settings.h"
#include "video_core/gpu_split.h"
#include "video_core/memory_manager.h"
#include "video_core/native_qmd.h"
#include "video_core/nx2.h"
#include "video_core/nx2_list_read.h"
#include "video_core/nx2_profile.h"

namespace Tegra {

/// Front-thread mirror of NativeQmdScheduler (EDEN_NX2_FRONT_QMD, on unless =0). Reads QMD releases when
/// KeplerCompute queues a launch so GpuSplit can satisfy later greater-or-equal acquires without
/// draining the back thread.
class FrontQmd {
public:
    using Descriptor = NativeQmdScheduler::Descriptor;

    static bool Enabled() {
        static const bool enabled = [] {
            const char* value = std::getenv("EDEN_NX2_FRONT_QMD");
            return value == nullptr || value[0] != '0';
        }();
        return enabled;
    }

    /// EDEN_NX2_FRONT_QMD_UPLOAD: unset/1 = active overlay (default on with FRONT_QMD), 0 = off,
    /// 2 = shadow verify (logs watermarks and compares overlaid bytes against BC without affecting
    /// Signal behavior).
    static u32 UploadOverlayMode() {
        static const u32 mode = [] {
            if (!Enabled()) {
                return 0U;
            }
            const char* value = std::getenv("EDEN_NX2_FRONT_QMD_UPLOAD");
            if (value == nullptr) {
                return 1U;
            }
            if (value[0] == '0') {
                return 0U;
            }
            if (value[0] == '2') {
                return 2U;
            }
            return 1U;
        }();
        return mode;
    }

    static bool UploadOverlayEnabled() {
        return UploadOverlayMode() != 0;
    }

    static FrontQmd& Get() {
        static FrontQmd instance;
        return instance;
    }

    YUZU_NO_INLINE void NoteUploadMethod(VideoCommon::GpuSplit& split,
                                         const MemoryManager& memory_manager, const void* engine,
                                         u32 method, u32 argument, bool is_last_call = true,
                                         bool unknown = false) {
        if (method < 0x60 || method > 0x6d || !UploadOverlayEnabled()) {
            return;
        }
        SyncSession(split);
        auto& cursor = CursorFor(engine);
        switch (method) {
        case 0x60:
            cursor.line_length_in = argument;
            return;
        case 0x61:
            cursor.line_count = argument;
            return;
        case 0x62:
            cursor.dest_high = argument;
            return;
        case 0x63:
            cursor.dest_low = argument;
            return;
        case 0x6c:
            FlushStagedUpload(split, memory_manager, cursor);
            cursor.linear = (argument & 1U) != 0 && cursor.line_count == 1;
            cursor.copy_size = cursor.line_length_in * cursor.line_count;
            cursor.write_offset = 0;
            cursor.staging_offset = 0;
            return;
        case 0x6d:
            StageSingleUploadWord(split, memory_manager, cursor, argument, is_last_call, unknown);
            return;
        default:
            return;
        }
    }

    YUZU_NO_INLINE void NoteUploadMulti(VideoCommon::GpuSplit& split,
                                        const MemoryManager& memory_manager, const void* engine,
                                        u32 method, const u32* words, u32 count) {
        if (method != 0x6d || count == 0 || !UploadOverlayEnabled()) {
            return;
        }
        SyncSession(split);
        auto& cursor = CursorFor(engine);
        FlushStagedUpload(split, memory_manager, cursor);
        RecordUpload(split, memory_manager, cursor, words, count);
    }

    /// Order first visits to a page behind queued QMD launches until the back has had a
    /// chance to mark GPU writes. Other channels can run while a visit is suspended.
    bool NeedsFirstReadDrain(VideoCommon::GpuSplit& split, const MemoryManager& memory_manager,
                             GPUVAddr address, std::size_t size) {
        if (size == 0 || !Enabled() || address + size < address) {
            return false;
        }
        SyncSession(split);
        const u64 consumed = split.DiagConsumed();
        first_read_pages.Retire(consumed);
        if (last_launch_position <= consumed) {
            return false;
        }
        bool unseen = false;
        const GPUVAddr end = address + size;
        for (GPUVAddr page = address & ~GPUVAddr{0xfff}; page < end; page += 0x1000) {
            const auto device = memory_manager.GpuToCpuAddress(page);
            if (!device) {
                continue;
            }
            unseen |= first_read_pages.NeedsCapture(*device >> 12, last_launch_position);
        }
        return unseen;
    }

    /// Whether a dispatch signalled so far may still be queued on the back: the pages it writes
    /// are only known as GPU-written once the back ran it.
    bool HasQueuedDispatch(VideoCommon::GpuSplit& split) {
        SyncSession(split);
        return last_signal_position > split.DiagConsumed();
    }

    /// Arguments read from outside the command list (an indirect dispatch's grid, a draw record):
    /// true once per page while the back has work queued. NeedsFirstReadDrain misses a page it
    /// saw as a plain command list before the guest reused it, and arguments written by anything
    /// but a launch. Starts over with each set of recently written pages (nx2.h), for pages
    /// reused later.
    bool NeedsArgumentDrain(VideoCommon::GpuSplit& split, const MemoryManager& memory_manager,
                            GPUVAddr address, std::size_t size) {
        if (size == 0 || !Enabled() || address + size < address) {
            return false;
        }
        SyncSession(split);
        if (split.PendingPosition() <= split.DiagConsumed()) {
            return false;
        }
        if (const u32 set = g_nx2_recent_set.load(std::memory_order_acquire);
            set != seen_argument_set) {
            seen_argument_set = set;
            seen_argument_bits.clear();
        }
        return MarkUnseen(seen_argument_bits, memory_manager, address, size);
    }

    void NoteInlineQmd(VideoCommon::GpuSplit& split, MemoryManager& memory_manager,
                       GPUVAddr address, std::span<const u32, 64> words, bool launch) {
        SyncSession(split);
        if (inline_qmds.size() >= 1024) {
            const u64 done = split.DiagConsumed();
            std::erase_if(inline_qmds,
                          [done](const auto& entry) { return entry.second.position <= done; });
        }
        InlineEntry entry{};
        entry.position = split.WritePosition();
        std::copy(words.begin(), words.end(), entry.descriptor.begin());
        inline_qmds.insert_or_assign(address, entry);
        if (launch) {
            Signal(split, memory_manager, address, 3U);
        }
    }

    void Signal(VideoCommon::GpuSplit& split, MemoryManager& memory_manager, GPUVAddr qmd_address,
                u32 argument) {
        SyncSession(split);
        last_signal_position = split.PendingPosition();
        if (has_staged_uploads) {
            FlushStagedUploads(split);
        }
        const bool profile = VideoCommon::Nx2Profile::Enabled();
        if (profile) {
            ++stats.signals;
        }
        const auto fail = [&](bool unreadable) {
            split.NoteComputeLaunch();
            split.NoteUnknownSemaphoreWrite();
            if (profile) {
                ++stats.fallbacks;
                if (unreadable) {
                    ++stats.unreadable;
                } else {
                    ++stats.errors;
                }
                MaybeLog();
            }
        };

        const auto read_valid = [&](GPUVAddr address, Descriptor& qmd) -> bool {
            const u64 done = split.DiagConsumed();
            u64 overlay_after = done;
            if (const auto it = inline_qmds.find(address); it != inline_qmds.end()) {
                if (it->second.position > done) {
                    qmd = it->second.descriptor;
                    overlay_after = it->second.position;
                } else {
                    inline_qmds.erase(it);
                    if (!ReadGuestQmd(memory_manager, address, qmd)) {
                        return false;
                    }
                }
            } else if (!ReadGuestQmd(memory_manager, address, qmd)) {
                return false;
            }
            const u32 upload_mode = UploadOverlayMode();
            if (upload_mode == 1) {
                if (!ApplyUploadOverlay(memory_manager, address, done, overlay_after, qmd,
                                        profile)) {
                    return false;
                }
            } else if (upload_mode == 2) {
                Descriptor overlaid = qmd;
                bool hit = false;
                const bool ok = ApplyUploadOverlay(memory_manager, address, done, overlay_after,
                                                   overlaid, true, &hit);
                if (!ok) {
                    ++verify_unknown_overlaps;
                } else if (hit) {
                    auto* const expected = new Descriptor(overlaid);
                    auto* const mem = &memory_manager;
                    split.DeferTo<VideoCommon::DeferTarget::Owner>([mem, address, expected] {
                        const std::unique_ptr<Descriptor> guard{expected};
                        if (!mem->IsFullyMappedRange(address, sizeof(Descriptor))) {
                            return;
                        }
                        Descriptor actual{};
                        mem->ReadBlockUnsafe(address, actual.data(), sizeof(Descriptor));
                        if (actual == *expected) {
                            verify_matches.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        const u64 n = verify_mismatches.fetch_add(1, std::memory_order_relaxed);
                        if (n < 16) {
                            for (std::size_t w = 0; w < actual.size(); ++w) {
                                if (actual[w] != (*expected)[w]) {
                                    LOG_WARNING(HW_GPU,
                                                "Front QMD upload verify mismatch #{}: qmd={:#x} "
                                                "word[{}] overlay={:#x} actual={:#x}",
                                                n + 1, address, w, (*expected)[w], actual[w]);
                                    break;
                                }
                            }
                        }
                    });
                }
                MaybeLogVerify();
            }
            if ((qmd[18] & 0xff) == 0x30 || (qmd[24] & 0xff) != 0x30 || (qmd[10] & 0x100)) {
                return true;
            }
            const Descriptor shifted = qmd;
            for (std::size_t i = 2; i < 38; ++i) {
                qmd[i] = shifted[i + 6];
            }
            for (std::size_t i = 0; i < 6; ++i) {
                qmd[38 + i] = shifted[2 + i];
            }
            qmd[12] = 0;
            return true;
        };

        struct Pending {
            GPUVAddr address;
            u32 action;
            u32 count;
        };
        std::array<Pending, 256> pending{};
        std::size_t count = 1;
        pending[0] = {qmd_address, argument & 15U, ((argument >> 14) & 0x3ffU) + 1U};

        for (std::size_t i = 0; i < count; ++i) {
            const auto request = pending[i];
            if (states.size() >= 4096 && !states.contains(request.address)) {
                std::erase_if(states, [](const auto& entry) {
                    return entry.second.completed && entry.second.deferred == 0;
                });
                if (states.size() >= 4096) {
                    fail(false);
                    return;
                }
            }
            auto& state = states[request.address];
            if (request.action == 3 || request.action == 2) {
                if (request.action == 3 || !state.loaded) {
                    if (!read_valid(request.address, state.descriptor)) {
                        fail(true);
                        return;
                    }
                    const auto& qmd = state.descriptor;
                    if ((qmd[18] & 0xff) != 0x30 || (qmd[4] & 0x100)) {
                        fail(false);
                        return;
                    }
                    state.dependencies =
                        static_cast<s32>((qmd[4] >> 14) & 0xffffU) + state.deferred;
                    state.deferred = 0;
                    state.loaded = true;
                    state.completed = false;
                }
                state.scheduled = true;
            } else if (request.action == 7 || request.action == 12) {
                const s32 delta = request.action == 7 ? -static_cast<s32>(request.count)
                                                      : static_cast<s32>(request.count);
                if (!state.loaded || state.completed) {
                    state.deferred += delta;
                    continue;
                }
                state.dependencies += delta;
            } else if (request.action == 0 || request.action == 1) {
                continue;
            } else {
                fail(false);
                return;
            }

            if (!state.loaded || !state.scheduled || state.completed || state.dependencies > 0) {
                continue;
            }
            if (state.dependencies < 0) {
                fail(false);
                return;
            }
            if (!read_valid(request.address, state.descriptor)) {
                fail(true);
                return;
            }
            const auto qmd = state.descriptor;
            if ((qmd[18] & 0xff) != 0x30 || (qmd[4] & 0x100)) {
                fail(false);
                return;
            }
            state.completed = true;
            last_launch_position = split.PendingPosition();
            if (profile) {
                ++stats.runs;
            }

            constexpr std::array<u32, 3> ReleaseSlots{24, 28, 52};
            for (const u32 base : ReleaseSlots) {
                const u32 flags = qmd[base + 1];
                if ((flags & (1U << 23)) == 0) {
                    continue;
                }
                if (!NativeQmdScheduler::IsDecodableRelease(flags)) {
                    continue;
                }
                const GPUVAddr destination = (GPUVAddr{flags & 0xffU} << 32) | qmd[base];
                const u32 payload = qmd[base + 2];
                if (!NoteRelease(split, memory_manager, destination, payload, flags, profile)) {
                    fail(true);
                    return;
                }
            }

            if (qmd[16] & 1U) {
                const u32 action = (qmd[16] >> 1) & 7U;
                if (action != 4 && action != 3 && action != 1) {
                    fail(false);
                    return;
                }
                if (count == pending.size()) {
                    fail(false);
                    return;
                }
                pending[count++] = {GPUVAddr{qmd[15]} << 8,
                                    action == 4 ? 7U : action == 3 ? 3U : 2U, 1U};
            }
            if (qmd[16] & (1U << 5)) {
                fail(false);
                return;
            }
        }
        if (profile) {
            MaybeLog();
        }
    }

private:
    struct State {
        Descriptor descriptor{};
        s32 dependencies{};
        s32 deferred{};
        bool loaded{};
        bool scheduled{};
        bool completed{};
    };

    struct InlineEntry {
        u64 position{};
        Descriptor descriptor{};
    };

    struct UploadCursor {
        const MemoryManager* memory_manager{};
        GPUVAddr staging_dest{};
        u32 line_length_in{};
        u32 line_count{};
        u32 dest_high{};
        u32 dest_low{};
        u32 copy_size{};
        u32 write_offset{};
        u32 staging_offset{};
        bool linear{};
        bool staging_overflow{};
        std::vector<u8> staging;
    };

    static constexpr u32 BlockSize = sizeof(Descriptor);
    static constexpr u32 MaxBufferedUploadBytes = 4096;
    static constexpr std::size_t MaxUploadSlabBytes = 1U << 20;

    struct BlockSlice {
        u64 position{};
        const MemoryManager* memory_manager{};
        u32 slab_offset{};
        u16 offset{};
        u16 length{};
    };

    struct LargeUpload {
        u64 position{};
        const MemoryManager* memory_manager{};
        GPUVAddr address{};
        u32 size{};
    };

    struct Stats {
        u64 signals{};
        u64 runs{};
        u64 adds{};
        u64 maxes{};
        u64 queries{};
        u64 upload_overlays{};
        u64 fallbacks{};
        u64 unreadable{};
        u64 errors{};
        std::chrono::steady_clock::time_point next{};
    };

    UploadCursor& CursorFor(const void* engine) {
        if (engine == last_upload_engine && last_upload_cursor != nullptr) {
            return *last_upload_cursor;
        }
        auto& cursor = upload_cursors[engine];
        last_upload_engine = engine;
        last_upload_cursor = &cursor;
        return cursor;
    }

    static void PruneSliceVec(std::vector<BlockSlice>& vec, u64 done) {
        std::size_t first_live = 0;
        while (first_live < vec.size() && vec[first_live].position <= done) {
            ++first_live;
        }
        if (first_live != 0) {
            vec.erase(vec.begin(), vec.begin() + static_cast<std::ptrdiff_t>(first_live));
        }
    }

    void PruneUploadBlocks(u64 done) {
        while (!large_uploads.empty() && large_uploads.front().position <= done) {
            large_uploads.pop_front();
        }
        for (auto it = uploads_by_block.begin(); it != uploads_by_block.end();) {
            PruneSliceVec(it->second, done);
            if (it->second.empty()) {
                it = uploads_by_block.erase(it);
            } else {
                ++it;
            }
        }
        if (uploads_by_block.empty()) {
            upload_slab.clear();
        } else if (upload_slab.size() >= upload_slab_limit / 2) {
            std::vector<u8> compacted;
            for (auto& [block, vec] : uploads_by_block) {
                for (auto& slice : vec) {
                    const u32 new_offset = static_cast<u32>(compacted.size());
                    compacted.insert(compacted.end(), upload_slab.data() + slice.slab_offset,
                                     upload_slab.data() + slice.slab_offset + slice.length);
                    slice.slab_offset = new_offset;
                }
            }
            upload_slab.swap(compacted);
        }
    }

    void PushPendingUpload(VideoCommon::GpuSplit& split, const MemoryManager& memory_manager,
                           GPUVAddr dest, const u8* src, u32 bytes, bool unknown) {
        if (bytes == 0 || dest + bytes < dest) {
            return;
        }
        const u64 done = split.DiagConsumed();
        const u64 position = split.PendingPosition();
        if (unknown || bytes > MaxBufferedUploadBytes) {
            while (!large_uploads.empty() && large_uploads.front().position <= done) {
                large_uploads.pop_front();
            }
            large_uploads.push_back(LargeUpload{position, &memory_manager, dest, bytes});
            return;
        }
        if (uploads_by_block.size() >= uploads_prune_limit ||
            upload_slab.size() + bytes >= upload_slab_limit) {
            PruneUploadBlocks(done);
            uploads_prune_limit = (std::max)(std::size_t{1024}, uploads_by_block.size() * 2);
            upload_slab_limit = (std::max)(MaxUploadSlabBytes, upload_slab.size() * 2);
        }
        const u32 base_slab = static_cast<u32>(upload_slab.size());
        upload_slab.resize(base_slab + bytes);
        std::memcpy(upload_slab.data() + base_slab, src, bytes);
        if (upload_slab.size() > peak_slab_bytes) {
            peak_slab_bytes = upload_slab.size();
        }

        const GPUVAddr end = dest + bytes;
        GPUVAddr cur = dest;
        while (cur < end) {
            const u64 block = cur >> 8;
            const u16 offset = static_cast<u16>(cur & (BlockSize - 1));
            const u16 length = static_cast<u16>(
                (std::min<u64>)(end - cur, static_cast<u64>(BlockSize - offset)));
            auto& vec = uploads_by_block[block];
            PruneSliceVec(vec, done);
            vec.push_back(BlockSlice{position, &memory_manager,
                                     base_slab + static_cast<u32>(cur - dest), offset, length});
            cur += length;
        }
        if (uploads_by_block.size() > peak_blocks) {
            peak_blocks = uploads_by_block.size();
        }
    }

    void FlushStagedUpload(VideoCommon::GpuSplit& split, const MemoryManager& memory_manager,
                           UploadCursor& cursor) {
        if (cursor.staging.empty() && !cursor.staging_overflow) {
            return;
        }
        const u32 total = cursor.write_offset - cursor.staging_offset;
        PushPendingUpload(split, memory_manager, cursor.staging_dest, cursor.staging.data(), total,
                          cursor.staging_overflow);
        cursor.staging.clear();
        cursor.staging_overflow = false;
    }

    void FlushStagedUploads(VideoCommon::GpuSplit& split) {
        has_staged_uploads = false;
        for (auto& [engine, cursor] : upload_cursors) {
            if (cursor.memory_manager != nullptr) {
                FlushStagedUpload(split, *cursor.memory_manager, cursor);
            }
        }
    }

    void StageSingleUploadWord(VideoCommon::GpuSplit& split, const MemoryManager& memory_manager,
                               UploadCursor& cursor, u32 word, bool is_last_call, bool unknown) {
        if (!cursor.linear || cursor.write_offset >= cursor.copy_size) {
            return;
        }
        const u32 remaining = cursor.copy_size - cursor.write_offset;
        const u32 bytes = (std::min)(u32{sizeof(u32)}, remaining);
        if (cursor.staging.empty() && !cursor.staging_overflow) {
            cursor.memory_manager = &memory_manager;
            cursor.staging_offset = cursor.write_offset;
            cursor.staging_dest =
                ((GPUVAddr{cursor.dest_high} << 32) | cursor.dest_low) + cursor.write_offset;
        }
        cursor.write_offset += bytes;
        cursor.staging_overflow |= unknown;
        if (!cursor.staging_overflow) {
            if (cursor.staging.size() + bytes <= MaxBufferedUploadBytes) {
                const std::size_t prev = cursor.staging.size();
                cursor.staging.resize(prev + bytes);
                std::memcpy(cursor.staging.data() + prev, &word, bytes);
            } else {
                cursor.staging.clear();
                cursor.staging_overflow = true;
            }
        }
        if (!is_last_call && cursor.write_offset < cursor.copy_size) {
            has_staged_uploads = true;
            return;
        }
        FlushStagedUpload(split, memory_manager, cursor);
    }

    void RecordUpload(VideoCommon::GpuSplit& split, const MemoryManager& memory_manager,
                      UploadCursor& cursor, const u32* words, u32 count) {
        if (!cursor.linear || cursor.write_offset >= cursor.copy_size) {
            return;
        }
        const u32 remaining = cursor.copy_size - cursor.write_offset;
        const u32 bytes = static_cast<u32>(
            (std::min<std::size_t>)(std::size_t{count} * sizeof(u32), remaining));
        const GPUVAddr dest =
            ((GPUVAddr{cursor.dest_high} << 32) | cursor.dest_low) + cursor.write_offset;
        cursor.write_offset += bytes;
        PushPendingUpload(split, memory_manager, dest, reinterpret_cast<const u8*>(words), bytes,
                          false);
    }

    bool ApplyUploadOverlay(const MemoryManager& memory_manager, GPUVAddr address, u64 done,
                            u64 after, Descriptor& qmd, bool profile,
                            bool* out_overlaid = nullptr) {
        if (!large_uploads.empty()) {
            while (!large_uploads.empty() && large_uploads.front().position <= done) {
                large_uploads.pop_front();
            }
            const GPUVAddr qmd_end = address + sizeof(Descriptor);
            for (const auto& up : large_uploads) {
                if (up.position <= after || up.memory_manager != &memory_manager) {
                    continue;
                }
                if (up.address < qmd_end && up.address + up.size > address) {
                    return false;
                }
            }
        }
        if (uploads_by_block.empty()) {
            return true;
        }
        const auto it = uploads_by_block.find(address >> 8);
        if (it == uploads_by_block.end()) {
            return true;
        }
        auto& vec = it->second;
        PruneSliceVec(vec, done);
        if (vec.empty()) {
            uploads_by_block.erase(it);
            if (uploads_by_block.empty()) {
                upload_slab.clear();
            }
            return true;
        }
        bool overlaid = false;
        auto* const qmd_bytes = reinterpret_cast<u8*>(qmd.data());
        for (const auto& slice : vec) {
            if (slice.position <= after || slice.memory_manager != &memory_manager) {
                continue;
            }
            std::memcpy(qmd_bytes + slice.offset, upload_slab.data() + slice.slab_offset,
                        slice.length);
            overlaid = true;
        }
        if (out_overlaid != nullptr) {
            *out_overlaid = overlaid;
        }
        if (overlaid && profile) {
            ++stats.upload_overlays;
        }
        return true;
    }

    static bool ReleasesLandAtOnce() {
        const bool delay_fence =
            Settings::IsGPUFenceBehaviorDefault()
                ? Settings::IsGPULevelHigh()
                : Settings::IsGPUFenceBehaviorBalanced() || Settings::IsGPUFenceBehaviorAccurate();
        return !delay_fence && !Settings::IsGPULevelHigh();
    }

    static bool ReadGuestQmd(MemoryManager& memory_manager, GPUVAddr address, Descriptor& qmd) {
        if (!memory_manager.IsFullyMappedRange(address, sizeof(Descriptor))) {
            return false;
        }
        const auto first_page = memory_manager.GpuToCpuAddress(address);
        const auto last_page = memory_manager.GpuToCpuAddress(address + sizeof(Descriptor) - 1);
        if (!first_page || !last_page || Nx2IsGpuWritten(*first_page) ||
            Nx2IsGpuWritten(*last_page)) {
            return false;
        }
        memory_manager.ReadBlockUnsafe(address, qmd.data(), sizeof(Descriptor));
        return true;
    }

    bool NoteRelease(VideoCommon::GpuSplit& split, MemoryManager& memory_manager,
                     GPUVAddr destination, u32 payload, u32 flags, bool profile) {
        const bool four_words = (flags >> 30) == 0;
        if (!memory_manager.IsFullyMappedRange(destination, four_words ? 16 : sizeof(payload))) {
            return false;
        }
        const auto device = memory_manager.GpuToCpuAddress(destination);
        if (!device) {
            return false;
        }
        if (flags & (1U << 26)) {
            if (ReleasesLandAtOnce()) {
                struct ReadCtx {
                    MemoryManager* memory_manager;
                    GPUVAddr address;
                    u64 device;
                };
                ReadCtx ctx{&memory_manager, destination, *device};
                const auto read_word = [](void* raw, u32& out) -> bool {
                    const auto* c = static_cast<const ReadCtx*>(raw);
                    if (Nx2IsGpuWritten(c->device)) {
                        return false;
                    }
                    out = c->memory_manager->Read<u32>(c->address);
                    return true;
                };
                split.NoteSemaphoreAdd(*device, payload, read_word, &ctx);
            } else {
                split.NoteSemaphoreWrite(*device, payload, false);
            }
            if (profile) {
                ++stats.adds;
            }
        } else if (flags & (1U << 19)) {
            split.NoteSemaphoreMax(*device, payload);
            if (profile) {
                ++stats.maxes;
            }
        } else if (four_words) {
            split.NoteSemaphoreWrite(*device, payload, true);
            split.NoteSemaphoreWrite(*device + 4, 0, true);
            if (profile) {
                ++stats.queries;
            }
        } else {
            split.NoteSemaphoreWrite(*device, payload, true);
            if (profile) {
                ++stats.queries;
            }
        }
        return true;
    }

    /// Marks the range's device pages in `bits`: whether one of them was not marked yet.
    static bool MarkUnseen(std::vector<u64>& bits, const MemoryManager& memory_manager,
                           GPUVAddr address, std::size_t size) {
        bool unseen = false;
        const GPUVAddr end = address + size;
        for (GPUVAddr page = address & ~GPUVAddr{0xfff}; page < end; page += 0x1000) {
            const auto device = memory_manager.GpuToCpuAddress(page);
            if (!device) {
                continue;
            }
            const u64 pfn = *device >> 12;
            const std::size_t word = static_cast<std::size_t>(pfn >> 6);
            const u64 bit = u64{1} << (pfn & 63);
            if (word >= bits.size()) {
                if (word >= (1U << 18)) {
                    continue;
                }
                bits.resize(word + 1, 0);
            }
            if ((bits[word] & bit) == 0) {
                bits[word] |= bit;
                unseen = true;
            }
        }
        return unseen;
    }

    void SyncSession(const VideoCommon::GpuSplit& split) {
        const u64 current = split.Session();
        if (session == current) {
            return;
        }
        session = current;
        states.clear();
        inline_qmds.clear();
        upload_cursors.clear();
        last_upload_engine = nullptr;
        last_upload_cursor = nullptr;
        has_staged_uploads = false;
        uploads_by_block.clear();
        uploads_prune_limit = 1024;
        upload_slab.clear();
        upload_slab_limit = MaxUploadSlabBytes;
        large_uploads.clear();
        first_read_pages.Reset();
        seen_argument_bits.clear();
        last_launch_position = 0;
        last_signal_position = 0;
    }

    void MaybeLog() {
        const auto now = std::chrono::steady_clock::now();
        if (stats.next == std::chrono::steady_clock::time_point{}) {
            stats.next = now + std::chrono::seconds{10};
            return;
        }
        if (now < stats.next) {
            return;
        }
        LOG_INFO(HW_GPU,
                 "Front QMD in 10 s: {} signals, {} runs ({} add, {} max, {} query, {} upload "
                 "overlays), {} fallbacks ({} unreadable, {} error)",
                 stats.signals, stats.runs, stats.adds, stats.maxes, stats.queries,
                 stats.upload_overlays, stats.fallbacks, stats.unreadable, stats.errors);
        stats = Stats{};
        stats.next = now + std::chrono::seconds{10};
    }

    void MaybeLogVerify() {
        const auto now = std::chrono::steady_clock::now();
        if (verify_next == std::chrono::steady_clock::time_point{}) {
            verify_next = now + std::chrono::seconds{10};
            return;
        }
        if (now < verify_next) {
            return;
        }
        LOG_INFO(HW_GPU,
                 "Front QMD upload verify (10 s): {} matches, {} mismatches, {} large-overlaps | "
                 "blocks={} (peak {}), slab={} KiB (peak {} KiB), large={}",
                 verify_matches.exchange(0, std::memory_order_relaxed),
                 verify_mismatches.load(std::memory_order_relaxed), verify_unknown_overlaps,
                 uploads_by_block.size(), peak_blocks, upload_slab.size() / 1024,
                 peak_slab_bytes / 1024, large_uploads.size());
        verify_unknown_overlaps = 0;
        peak_blocks = uploads_by_block.size();
        peak_slab_bytes = upload_slab.size();
        verify_next = now + std::chrono::seconds{10};
    }

    u64 session{~u64{0}};
    std::unordered_map<GPUVAddr, State> states;
    std::unordered_map<GPUVAddr, InlineEntry> inline_qmds;
    std::unordered_map<const void*, UploadCursor> upload_cursors;
    const void* last_upload_engine{};
    UploadCursor* last_upload_cursor{};
    bool has_staged_uploads{};
    std::unordered_map<u64, std::vector<BlockSlice>> uploads_by_block;
    std::size_t uploads_prune_limit{1024};
    std::vector<u8> upload_slab;
    std::size_t upload_slab_limit{MaxUploadSlabBytes};
    std::deque<LargeUpload> large_uploads;
    u64 last_launch_position{};
    u64 last_signal_position{}; ///< Any QMD signal, also one whose launch was not understood
    ListRead::FirstReadPages first_read_pages;
    std::vector<u64> seen_argument_bits;
    u32 seen_argument_set{};
    std::size_t peak_blocks{};
    std::size_t peak_slab_bytes{};
    u64 verify_unknown_overlaps{};
    std::chrono::steady_clock::time_point verify_next{};
    static inline std::atomic<u64> verify_matches{};
    static inline std::atomic<u64> verify_mismatches{};
    Stats stats{};
};

} // namespace Tegra
