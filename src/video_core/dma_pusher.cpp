// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <span>

#include "common/nx2_reactive.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/memory.h"
#include "video_core/nx2_profile.h"
#include "video_core/dma_pusher.h"
#include "video_core/control/channel_state.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/gpu.h"
#include "video_core/front_qmd.h"
#include "video_core/gpu_split.h"
#include "video_core/guest_memory.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_arg_check.h"
#include "video_core/nx2_front_diag_hooks.h"
#include "video_core/nx2_stage_proxy.h"
#include "video_core/rasterizer_interface.h"

namespace Tegra {

constexpr u32 MacroRegistersStart = 0xE00;
constexpr u32 ComputeInline = 0x6D;

namespace {

// Front diag (EDEN_NX2_GPU_PROFILE): what methods just sent to an engine other than Maxwell3D's
// front write (nx2_front_diag_hooks.h), out of line.
YUZU_NO_INLINE void DiagNoteEngineSlow(const MemoryManager& memory,
                                       const Engines::EngineInterface* engine,
                                       Engines::EngineTypes type, u32 method, const u32* arguments,
                                       u32 count) {
    VideoCommon::Nx2FrontDiag::NoteEngineMethod(memory, engine, type, method, arguments, count,
                                                engine->execution_mask[method]);
}

void DiagNoteEngine(const MemoryManager& memory, const Engines::EngineInterface* engine,
                    Engines::EngineTypes type, u32 method, const u32* arguments, u32 count) {
    if (VideoCommon::Nx2FrontDiag::Tracking()) [[unlikely]] {
        DiagNoteEngineSlow(memory, engine, type, method, arguments, count);
    }
}

// Front diag: an increasing (or increase once) command header to Maxwell3D's split front, how
// long its run is and whether its words are all in the command list (NoteFrontRun), out of line.
YUZU_NO_INLINE void DiagNoteRun(Engines::EngineInterface* engine, Engines::EngineTypes type,
                                u32 method, u32 count, bool increase_once, bool in_list) {
    auto& split = VideoCommon::GpuSplit::Get();
    if (engine == nullptr || type != Engines::EngineTypes::Maxwell3D || !split.Active() ||
        !split.FrontMacros() ||
        !static_cast<Engines::Maxwell3D*>(engine)->GetNativeMacroEngine().native_turing) {
        return;
    }
    VideoCommon::Nx2FrontDiag::NoteFrontRun(increase_once, method >= MacroRegistersStart, count,
                                            in_list);
}

} // Anonymous namespace

void Nx2CheckMarkWord(u64 index, u64 mask, u64 pages) {
    static std::atomic<u64> checked{};
    static std::atomic<u64> differed{};
    const u64 count = checked.fetch_add(1, std::memory_order_relaxed) + 1;
    u64 differences = differed.load(std::memory_order_relaxed);
    if (mask != pages) {
        differences = differed.fetch_add(1, std::memory_order_relaxed) + 1;
        if (differences <= 16) {
            LOG_WARNING(HW_GPU,
                        "GPU-written page bits differ (EDEN_NX2_MARK_WORDS=2): word {:#x} gets "
                        "{:#018x} 64 pages at a time, {:#018x} page by page",
                        index, mask, pages);
        }
    }
    if (count >= 1024 && std::has_single_bit(count)) {
        LOG_INFO(HW_GPU,
                 "GPU-written page bits (EDEN_NX2_MARK_WORDS=2): {} words checked, {} differed",
                 count, differences);
    }
}

DmaPusher::DmaPusher(Core::System& system_, MemoryManager& memory_manager_, Control::ChannelState& channel_state_)
    : system{system_}
    , memory_manager{memory_manager_}
    , channel_state{channel_state_}
    , signal_sync{false}
    , synced{false}
{}

DmaPusher::~DmaPusher() = default;

void DmaPusher::DispatchCalls() {
    // The sub-index is kept: a channel suspended on a semaphore resumes inside its command list.
    dma_state.is_last_call = true;
    while (system.IsPoweredOn()) {
        if (!Step()) {
            break;
        }
    }
    if (auto& split = VideoCommon::GpuSplit::Get(); split.Active()) {
        split.Defer([gpu = &system.GPU()] {
            gpu->FlushCommands();
            gpu->OnCommandListEnd();
        });
        split.Publish();
        return;
    }
    system.GPU().FlushCommands();
    system.GPU().OnCommandListEnd();
}

bool DmaPusher::Step() {
    if (!ib_enable || dma_pushbuffer.empty()) {
        return false;
    }
    if (!puller.ResumeAcquire(*this)) {
        return false;
    }

    CommandList& command_list = dma_pushbuffer.front();

    const size_t prefetch_size = command_list.prefetch_command_list.size();
    const size_t command_list_size = command_list.command_lists.size();

    if (prefetch_size == 0 && command_list_size == 0) {
        dma_pushbuffer.pop();
        dma_pushbuffer_subindex = 0;
        return true;
    }

    if (prefetch_size > 0) {
        const std::span<const CommandHeader> commands{command_list.prefetch_command_list};
        command_resume_offset +=
            ProcessCommands(commands.subspan(command_resume_offset), command_resume_offset);
        if (puller.HasPendingAcquire()) {
            return false;
        }
        command_resume_offset = 0;
        dma_pushbuffer.pop();
        return true;
    }

    auto& current_command = command_list.command_lists[dma_pushbuffer_subindex];
    const CommandListHeader& header = current_command;
    dma_state.dma_get = header.addr;

    if (signal_sync && !synced) {
        std::unique_lock lk(sync_mutex);
        sync_cv.wait(lk, [this]() { return synced.load(); });
        signal_sync = false;
        synced = false;
    }

    if (header.size > 0) {
        bool indirect_record = false; ///< The GPU reads this entry itself (see below)
        u32 unwaited_words = 0;       ///< EDEN_NX2_ARG_CHECK: arguments read without a drain
        bool unwaited_compute = false;
        if (subchannels[dma_state.subchannel] && dma_state.method_count) {
            const auto engine = subchannel_type[dma_state.subchannel];
            const bool kepler_payload = engine == Engines::EngineTypes::KeplerCompute && dma_state.method == ComputeInline && dma_state.non_incrementing;
            const bool macro_payload = engine == Engines::EngineTypes::Maxwell3D && dma_state.method >= MacroRegistersStart;
            // A block of its own that continues any other compute method, e.g. a macro's
            // parameters: an indirect dispatch's grid. Without the wait here it ran from the words
            // as submitted, before the GPU wrote them, until its page was known as GPU-written.
            // EDEN_NX2_COMPUTE_ARGS=0: as before.
            static const bool wait_compute_arguments = [] {
                const char* value = std::getenv("EDEN_NX2_COMPUTE_ARGS");
                return value == nullptr || value[0] != '0';
            }();
            const bool compute_arguments =
                wait_compute_arguments && engine == Engines::EngineTypes::KeplerCompute &&
                !kepler_payload && header.size <= 64 && header.addr != split_method_end;
            if (kepler_payload || macro_payload || compute_arguments) {
                const size_t words = std::min<size_t>(dma_state.method_count, header.size);
                auto* const engine_state = subchannels[dma_state.subchannel];
                // Parameters continued in an entry of their own can be arguments the GPU wrote
                // (Donkey Kong Bananza's terrain: the culling pass counts each mesh's triangles
                // into a 5-word indirect draw record and the colour pass draws with it). Read
                // without a flush, the macro sees the older guest words (a zero count, so the
                // terrain is never drawn). EDEN_NX2_PBFLUSH=0 turns this off.
                static const bool flush_parameters = [] {
                    const char* value = std::getenv("EDEN_NX2_PBFLUSH");
                    return value == nullptr || value[0] != '0';
                }();
                // Only blocks on pages the GPU has ever written can hold such arguments; draining
                // the split's back for every block (tens of thousands a second in its open areas)
                // left both halves waiting on each other. EDEN_NX2_PBFLUSH=2 drains for all.
                static const bool flush_all_parameters = [] {
                    const char* value = std::getenv("EDEN_NX2_PBFLUSH");
                    return value != nullptr && value[0] == '2';
                }();
                bool flushed_parameters = false;
                bool back_idle = false;
                const GPUVAddr address = dma_state.dma_get;
                const size_t bytes = words * sizeof(u32);
                if (auto& split = VideoCommon::GpuSplit::Get();
                    split.Active() &&
                    FrontQmd::Get().NeedsFirstReadDrain(split, memory_manager, address, bytes)) {
                    VideoCommon::Nx2FrontDiag::CountDrain(
                        split, VideoCommon::Nx2Profile::DrainSite::PusherParameters);
                } else if (split.Active() && words <= 64 && address != split_method_end &&
                           !IsGpuWrittenRange(address, bytes) &&
                           FrontQmd::Get().NeedsArgumentDrain(split, memory_manager, address,
                                                              bytes)) {
                    // What writes these arguments may still be queued: the page is only known as
                    // GPU-written once the back ran it.
                    VideoCommon::Nx2FrontDiag::CountDrain(
                        split, VideoCommon::Nx2Profile::DrainSite::PusherParameters);
                }
                // NVN's indexed indirect draw macro, continued by a record the GPU wrote: the
                // host GPU reads the record itself (Maxwell3D::FrontTakeIndirectRecord).
                if (macro_payload && words == 5 && dma_state.method_count == 5 &&
                    header.size == 5 && VideoCommon::GpuSplit::Get().Active() &&
                    IsGpuWrittenRange(address, bytes)) {
                    indirect_record =
                        static_cast<Engines::Maxwell3D*>(engine_state)
                            ->FrontTakeIndirectRecord(system, VideoCommon::GpuSplit::Get(),
                                                      dma_state.method, address);
                }
                if (flush_parameters && words <= 64 && !indirect_record) {
                    VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::ParameterBlocks, 1);
                    if (flush_all_parameters || IsGpuWrittenRange(address, bytes)) {
                        VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::ParameterFlushChecks, 1);
                        if (auto& split = VideoCommon::GpuSplit::Get();
                            split.Active() &&
                            VideoCommon::Nx2FrontDiag::CountDrain(
                                split, VideoCommon::Nx2Profile::DrainSite::PusherParameters)) {
                            VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::ParameterDrainWaits, 1);
                        }
                        back_idle = true;
                        if (memory_manager.IsMemoryDirty(address, bytes, VideoCommon::CacheType::BufferCache)) {
                            FlushParameterWindow(address, bytes);
                            VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::ParameterFlushes, 1);
                            flushed_parameters = true;
                            static std::atomic<u32> flush_logs{};
                            if (flush_logs.fetch_add(1) < 20) {
                                LOG_INFO(HW_GPU, "Macro parameters at {:#x} ({} words) were written by the GPU: flushed",
                                         address, words);
                            }
                        }
                    } else if (VideoCommon::Nx2ArgCheck::Enabled() &&
                               VideoCommon::GpuSplit::Get().Active()) [[unlikely]] {
                        unwaited_words = static_cast<u32>(words);
                        unwaited_compute = !macro_payload;
                    }
                }
                if (indirect_record || compute_arguments) {
                    // Only macros running on the back and compute uploads read current_dirty.
                } else if (flushed_parameters) {
                    engine_state->current_dirty = false;
                } else if (back_idle) {
                    // Drained just above: the back is idle. Deferring this as well made the
                    // command list check below drain a second time, for this one entry.
                    engine_state->current_dirty = memory_manager.IsMemoryDirty(address, bytes);
                } else if (auto& split = VideoCommon::GpuSplit::Get(); split.Active()) {
                    // Not for a macro the front runs (a native Turing Maxwell3D with front
                    // macros: CallMethod / CallMultiMethod below hand it FrontCallMethod):
                    // Maxwell3D's current_dirty is read by ProcessMacro on the back only, which
                    // never sees these words; with the back stages or without them.
                    // EDEN_NX2_DIRTY_THUNK_SKIP=0 sends it all the same.
                    static Common::Nx2Switch::Cache<bool> skip_front_macros_cache;
                    const bool skip_front_macros = Common::Nx2Switch::DefaultOnCached(
                        skip_front_macros_cache, "EDEN_NX2_DIRTY_THUNK_SKIP");
                    if (skip_front_macros && macro_payload && split.FrontMacros() &&
                        static_cast<Engines::Maxwell3D*>(engine_state)
                            ->GetNativeMacroEngine()
                            .native_turing) {
                        VideoCommon::Nx2Profile::Add(
                            VideoCommon::Nx2Profile::Counter::MemoryDirtyThunksSkipped, 1);
                    } else {
                        VideoCommon::Nx2Profile::Add(
                            VideoCommon::Nx2Profile::Counter::MemoryDirtyThunks, 1);
                        // The caches behind IsMemoryDirty belong to the split's back thread. With
                        // the back stages, A runs it parked (the engines there read
                        // current_dirty); the unstaged back ignores the target.
                        split.DeferTo<VideoCommon::DeferTarget::Join>(
                            [engine_state, memory = &memory_manager, address, bytes] {
                                engine_state->current_dirty =
                                    memory->IsMemoryDirty(address, bytes);
                            });
                    }
                } else {
                    engine_state->current_dirty = memory_manager.IsMemoryDirty(dma_state.dma_get, words * sizeof(u32));
                }
            }
        }
        if (command_resume_offset == 0) {
            static const bool park_split_methods = std::getenv("EDEN_NX2_PARK_SPLIT_METHODS") != nullptr;
            if (g_nx2_ampere) {
                if (static u32 split_logs{}; dma_state.method_count != 0 && split_logs < 64) {
                    ++split_logs;
                    LOG_DEBUG(HW_GPU, "Split method {:#x} ({} left) on ch {}: next entry {:#x} size {} raw {:#x} (level bit {}, priv bit {}), expected {:#x}, parked {}",
                             dma_state.method, dma_state.method_count, channel_state.bind_id,
                             u64{header.addr}, u64{header.size}, header.raw, u64{header.is_push_buffer},
                             u64{header.allow_flush}, split_method_end, parked_methods.size());
                    std::array<u32, 8> next_words{};
                    std::array<u32, 4> prev_words{};
                    memory_manager.ReadBlockUnsafe(header.addr, next_words.data(),
                                             std::min<size_t>(header.size, 8) * sizeof(u32));
                    memory_manager.ReadBlockUnsafe(split_method_end - sizeof(prev_words), prev_words.data(),
                                             sizeof(prev_words));
                    LOG_DEBUG(HW_GPU, "  previous entry ends {:08x}; next entry starts {:08x}",
                              fmt::join(prev_words, " "), fmt::join(next_words, " "));
                }
                // Macro payloads can span noncontiguous entries of any size. For a register
                // write, treat a mismatched entry as a call only if the split resumes later at
                // the end of the previous entry.
                const bool park_call =
                    !park_split_methods && dma_state.method_count != 0 &&
                    dma_state.method < MacroRegistersStart && header.addr != split_method_end &&
                    header.size != dma_state.method_count &&
                    SplitResumesLater(command_list, dma_pushbuffer_subindex + 1);
                if (park_call) {
                    static std::atomic<u32> reported{};
                    if (reported.fetch_add(1) < 8) {
                        LOG_INFO(HW_GPU,
                                 "Split method {:#x} ({} left) on ch {}: entry {:#x}+{} is a "
                                 "call, the method resumes at {:#x}",
                                 dma_state.method, dma_state.method_count, channel_state.bind_id,
                                 u64{header.addr}, u64{header.size}, split_method_end);
                    }
                }
                if (park_split_methods || park_call || !parked_methods.empty()) {
                    ResolveSplitMethod(header.addr, park_split_methods || park_call);
                }
            }
            if (dma_pushbuffer_subindex < command_list.submit_hashes.size()) {
                CheckSubmitHash(header, command_list.submit_hashes[dma_pushbuffer_subindex]);
            }
        }
        // A resumed entry is read again: the words after the acquire may be new by now.
        // A safe read flushes the caches, which belong to the split's back thread while it runs
        // (the split only starts with unsafe reads; the settings can change mid-game).
        const bool use_safe = !VideoCommon::GpuSplit::Get().Active() &&
                              (Settings::IsDMALevelDefault() ? Settings::IsGPULevelHigh() : Settings::IsDMALevelSafe());
        // The words as submitted, unless this is a resumed entry, the GPU wrote the entry's pages
        // (culling fills in dispatch grids after the submit), or the GPU has newer ones the
        // safe read below would flush (with the split, the front can't tell: it reads memory
        // unflushed anyway).
        const bool submitted = command_resume_offset == 0 &&
                               dma_pushbuffer_subindex < command_list.submitted_offsets.size() &&
                               command_list.submitted_offsets[dma_pushbuffer_subindex] !=
                                   CommandList::UnsnapshottedOffset &&
                               !(use_safe && memory_manager.IsMemoryDirty(dma_state.dma_get,
                                                                          header.size * sizeof(u32))) &&
                               !(g_nx2_ampere && IsGpuWrittenRange(dma_state.dma_get,
                                                                   header.size * sizeof(u32)));
        // A block of its own that continues a compute method: a macro's parameters (an indirect
        // dispatch's grid among them) or an inline upload.
        const bool compute_block =
            VideoCommon::Nx2ArgCheck::Enabled() && VideoCommon::GpuSplit::Get().Active() &&
            command_resume_offset == 0 && dma_state.method_count != 0 &&
            header.addr != split_method_end &&
            subchannels[dma_state.subchannel] != nullptr &&
            subchannel_type[dma_state.subchannel] == Engines::EngineTypes::KeplerCompute;
        if (compute_block && submitted && unwaited_words == 0) [[unlikely]] {
            unwaited_words = static_cast<u32>(
                std::min<size_t>(dma_state.method_count, size_t{header.size}));
            unwaited_compute = true;
        }
        if (unwaited_words != 0 && command_resume_offset == 0) [[unlikely]] {
            CheckUnwaitedArguments(
                dma_state.dma_get, unwaited_words, unwaited_compute,
                submitted ? command_list.submitted_words.data() +
                                command_list.submitted_offsets[dma_pushbuffer_subindex]
                          : nullptr);
        }
        if (submitted) {
            const std::span<const CommandHeader> commands{
                command_list.submitted_words.data() +
                    command_list.submitted_offsets[dma_pushbuffer_subindex],
                header.size};
            if (compute_block) [[unlikely]] {
                NoteComputeBlock(header.addr, true, commands);
            }
            RecordParsedEntry(header, commands);
            command_resume_offset += ProcessCommands(commands, 0);
        } else if (use_safe) {
            Tegra::Memory::GpuGuestMemory<Tegra::CommandHeader, Tegra::Memory::GuestMemoryFlags::SafeRead>headers(memory_manager, dma_state.dma_get, header.size, &command_headers);
            const std::span<const CommandHeader> commands{headers.data(), headers.size()};
            RecordParsedEntry(header, commands);
            command_resume_offset +=
                ProcessCommands(commands.subspan(command_resume_offset), command_resume_offset);
        } else {
            if (!indirect_record) {
                FlushGpuWrittenCommands(dma_state.dma_get, size_t{header.size} * sizeof(u32));
            }
            Tegra::Memory::GpuGuestMemory<Tegra::CommandHeader, Tegra::Memory::GuestMemoryFlags::UnsafeRead>headers(memory_manager, dma_state.dma_get, header.size, &command_headers);
            const std::span<const CommandHeader> commands{headers.data(), headers.size()};
            if (compute_block) [[unlikely]] {
                NoteComputeBlock(header.addr, false, commands);
            }
            RecordParsedEntry(header, commands);
            command_resume_offset +=
                ProcessCommands(commands.subspan(command_resume_offset), command_resume_offset);
        }
        if (puller.HasPendingAcquire()) {
            return false;
        }
        command_resume_offset = 0;
        if (dma_state.method_count != 0) {
            split_method_end = header.addr + header.size * sizeof(u32);
        }
    }

    if (++dma_pushbuffer_subindex >= command_list_size) {
        // A split method resumes within the submission that split it; ring addresses repeat
        // every frame, so a stale one could otherwise swallow the headers of a later entry.
        for (const auto& parked : parked_methods) {
            static std::atomic<u32> reported{};
            if (reported.fetch_add(1) < 16) {
                LOG_WARNING(HW_GPU,
                            "Submission ended with parked method {:#x} (sub {}, {} words left, "
                            "resume {:#x})",
                            parked.method, parked.subchannel, parked.method_count,
                            parked.resume_address);
            }
        }
        parked_methods.clear();
        dma_pushbuffer.pop();
        dma_pushbuffer_subindex = 0;
    } else {
        signal_sync = command_list.command_lists[dma_pushbuffer_subindex].sync && Settings::values.sync_memory_operations.GetValue();
    }

    if (signal_sync) {
        VideoCommon::Nx2FrontDiag::CountDrain(VideoCommon::GpuSplit::Get(),
                                              VideoCommon::Nx2Profile::DrainSite::PusherSync);
        rasterizer->SignalFence([this]() {
            std::scoped_lock lk(sync_mutex);
            synced = true;
            sync_cv.notify_all();
        });
    }

    return true;
}

size_t DmaPusher::ProcessCommands(std::span<const CommandHeader> commands, size_t word_offset) {
    // Front diag (EDEN_NX2_GPU_PROFILE): each method call timed for whom it went to.
    namespace Diag = VideoCommon::Nx2FrontDiag;
    const bool diag = Diag::On();
    for (size_t index = 0; index < commands.size();) {
        // Data word of methods command
        if (dma_state.method_count && dma_state.non_incrementing) {
            auto const& command_header = commands[index]; //must ref (MUltiMethod re)
            dma_state.dma_word_offset = u64((word_offset + index) * sizeof(u32));
            u32 max_write = u32(std::min<std::size_t>(index + dma_state.method_count, commands.size()) - index);
            if (g_nx2_ampere && dma_state.method < non_puller_methods) {
                max_write = 1; // a semaphore acquire may suspend the channel after any word
            }
            if (diag) [[unlikely]] {
                Diag::TimedSend([&] { CallMultiMethod(&command_header.argument, max_write); });
            } else {
                CallMultiMethod(&command_header.argument, max_write);
            }
            dma_state.method_count -= max_write;
            dma_state.is_last_call = true;
            index += max_write;
        } else if (dma_state.method_count) {
            // An increasing run of 3D state methods goes to the split front in one call.
            if (!dma_state.non_incrementing && !dma_increment_once) {
                if (auto* const maxwell3d = FrontRunTarget()) {
                    const u32 amount = static_cast<u32>(
                        std::min<size_t>(dma_state.method_count, commands.size() - index));
                    if (dma_state.method + amount <= MacroRegistersStart) {
                        const bool last = amount == dma_state.method_count;
                        const u32* const words = &commands[index].argument;
                        const auto run = [&] {
                            Diag::SetSendKind(Diag::SendKind::Front3D);
                            maxwell3d->FrontCallRun(system, VideoCommon::GpuSplit::Get(),
                                                    dma_state.method, words, amount, last);
                        };
                        dma_state.dma_word_offset = u64((word_offset + index + amount - 1) * sizeof(u32));
                        dma_state.is_last_call = last;
                        if (diag) {
                            Diag::TimedSend(run);
                        } else {
                            run();
                        }
                        dma_state.method += amount;
                        dma_state.method_count -= amount;
                        index += amount;
                        continue;
                    }
                }
            }
            auto const command_header = commands[index]; //can copy
            dma_state.dma_word_offset = u64((word_offset + index) * sizeof(u32));
            dma_state.is_last_call = dma_state.method_count <= 1;
            if (diag) [[unlikely]] {
                Diag::TimedSend([&] { CallMethod(command_header.argument); });
            } else {
                CallMethod(command_header.argument);
            }
            dma_state.method += !dma_state.non_incrementing ? 1 : 0;
            dma_state.non_incrementing |= dma_increment_once;
            dma_state.method_count--;
            index++;
        } else {
            auto const command_header = commands[index]; //can copy
            // No command active - this is the first word of a new one
            switch (command_header.mode) {
            case SubmissionMode::Increasing:
                SetState(command_header);
                dma_state.non_incrementing = false;
                dma_increment_once = false;
                if (diag && command_header.method >= non_puller_methods) [[unlikely]] {
                    DiagNoteRun(subchannels[command_header.subchannel],
                                subchannel_type[command_header.subchannel], command_header.method,
                                command_header.method_count, false,
                                index + 1 + command_header.method_count <= commands.size());
                }
                break;
            case SubmissionMode::NonIncreasing:
                SetState(command_header);
                dma_state.non_incrementing = true;
                dma_increment_once = false;
                break;
            case SubmissionMode::Inline:
                dma_state.method = command_header.method;
                dma_state.subchannel = command_header.subchannel;
                dma_state.dma_word_offset = u64(-s64(dma_state.dma_get)); // negate to set address as 0
                if (diag) [[unlikely]] {
                    Diag::TimedSend([&] { CallMethod(command_header.arg_count); });
                } else {
                    CallMethod(command_header.arg_count);
                }
                dma_state.non_incrementing = true;
                dma_increment_once = false;
                break;
            case SubmissionMode::IncreaseOnce:
                SetState(command_header);
                dma_state.non_incrementing = false;
                dma_increment_once = true;
                if (diag && command_header.method >= non_puller_methods) [[unlikely]] {
                    DiagNoteRun(subchannels[command_header.subchannel],
                                subchannel_type[command_header.subchannel], command_header.method,
                                command_header.method_count, true,
                                index + 1 + command_header.method_count <= commands.size());
                }
                break;
            default:
                break;
            }
            index++;
        }
        if (puller.HasPendingAcquire()) {
            return index;
        }
    }
    return commands.size();
}

// NVN on Switch 2 ends GPFIFO entries in the middle of a method's data and calls another command
// buffer before the entry that carries the rest. Run the call with a clean method state and
// resume the unfinished method when the stream continues at its split address.
void DmaPusher::ResolveSplitMethod(GPUVAddr entry_address, bool park) {
    const auto continued = std::ranges::find(parked_methods, entry_address,
                                             &ParkedMethod::resume_address);
    const bool can_park =
        park || (continued != parked_methods.end() && dma_state.method < MacroRegistersStart);
    std::optional<ParkedMethod> resume;
    if (continued != parked_methods.end()) {
        resume = *continued;
        parked_methods.erase(continued);
    }
    if (can_park && dma_state.method_count != 0 && entry_address != split_method_end) {
        if (parked_methods.size() == MaxParkedMethods) {
            static std::atomic<u32> reported{};
            if (reported.fetch_add(1) < 8) {
                const auto& oldest = parked_methods.front();
                LOG_WARNING(HW_GPU,
                            "Dropping parked method {:#x} (sub {}, {} words left, resume {:#x})",
                            oldest.method, oldest.subchannel, oldest.method_count,
                            oldest.resume_address);
            }
            parked_methods.erase(parked_methods.begin());
        }
        parked_methods.push_back(ParkedMethod{
            .method = dma_state.method,
            .subchannel = dma_state.subchannel,
            .method_count = dma_state.method_count,
            .non_incrementing = dma_state.non_incrementing,
            .increment_once = dma_increment_once,
            .resume_address = split_method_end,
        });
        dma_state.method_count = 0;
        dma_increment_once = false;
    }
    if (resume && dma_state.method_count == 0) {
        dma_state.method = resume->method;
        dma_state.subchannel = resume->subchannel;
        dma_state.method_count = resume->method_count;
        dma_state.non_incrementing = resume->non_incrementing;
        dma_increment_once = resume->increment_once;
        split_method_end = entry_address;
    }
}

bool DmaPusher::SplitResumesLater(const CommandList& list, size_t from) const {
    for (size_t i = from; i < list.command_lists.size(); ++i) {
        if (list.command_lists[i].size > 0 && list.command_lists[i].addr == split_method_end) {
            return true;
        }
    }
    return false;
}

void DmaPusher::SetState(const CommandHeader& command_header) {
    dma_state.method = command_header.method;
    dma_state.subchannel = command_header.subchannel;
    dma_state.method_count = command_header.method_count;
}

// EDEN_NX2_SEM_WATCH=<gpu address>: log every method whose argument is the low word of an
// address in the 16 bytes there (finds the engine and method that release a semaphore).
static const u32 g_semaphore_watch = [] {
    const char* value = std::getenv("EDEN_NX2_SEM_WATCH");
    return value ? static_cast<u32>(std::strtoull(value, nullptr, 16)) : 0U;
}();

// EDEN_NX2_PB_CHECK also keeps the last parsed entries, for DumpCurrentEntry.
static const bool g_record_parsed_entries = std::getenv("EDEN_NX2_PB_CHECK") != nullptr;

void DmaPusher::WatchArgument(u32 method, u32 argument) const {
    const u32 watch = g_semaphore_watch;
    if ((argument & ~0xfU) == watch) {
        LOG_INFO(HW_GPU, "Semaphore watch: channel {} subchannel {} method {:#x} argument {:#x}",
                 channel_state.bind_id, dma_state.subchannel, method, argument);
    }
}

// EDEN_NX2_FRONT_RUNS=0: increasing runs of 3D state methods go to the split front word by
// word, as before (ProcessCommands). Read at the first call, after nx2_switches.txt is loaded.
static bool FrontRunsEnabled() {
    static Common::Nx2Switch::Cache<bool> cache;
    return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_FRONT_RUNS");
}

Engines::Maxwell3D* DmaPusher::FrontRunTarget() {
    if (dma_state.method < non_puller_methods || g_semaphore_watch != 0 || !FrontRunsEnabled()) {
        return nullptr;
    }
    auto* const subchannel = subchannels[dma_state.subchannel];
    if (subchannel == nullptr ||
        subchannel_type[dma_state.subchannel] != Engines::EngineTypes::Maxwell3D) {
        return nullptr;
    }
    const auto& split = VideoCommon::GpuSplit::Get();
    if (!split.Active() || !split.FrontMacros()) {
        return nullptr;
    }
    auto* const maxwell3d = static_cast<Engines::Maxwell3D*>(subchannel);
    return maxwell3d->GetNativeMacroEngine().native_turing ? maxwell3d : nullptr;
}

bool DmaPusher::WantsSegment() const {
    // Only macro parameters and compute uploads read the engine's current_dma_segment.
    const auto engine = subchannel_type[dma_state.subchannel];
    return engine == Engines::EngineTypes::KeplerCompute ||
           (engine == Engines::EngineTypes::Maxwell3D && dma_state.method >= MacroRegistersStart);
}

void DmaPusher::CallMethod(u32 argument) {
    if (g_semaphore_watch != 0) [[unlikely]] {
        WatchArgument(dma_state.method, argument);
    }
    // Front diag (EDEN_NX2_GPU_PROFILE, ProcessCommands): whom the call went to.
    namespace Diag = VideoCommon::Nx2FrontDiag;
    auto& split = VideoCommon::GpuSplit::Get();
    if (dma_state.method < non_puller_methods) {
        Diag::SetSendKind(Diag::SendKind::Puller);
        puller.CallPullerMethod(*this, Engines::Puller::MethodCall{
            dma_state.method,
            argument,
            dma_state.subchannel,
            dma_state.method_count,
        });
    } else {
        auto subchannel = subchannels[dma_state.subchannel];
        if (subchannel == nullptr) {
            ReportUnboundSubchannel();
            return;
        }
        if (split.Active()) {
            const GPUVAddr segment = dma_state.dma_get + dma_state.dma_word_offset;
            if (split.FrontMacros()) {
                const auto type = subchannel_type[dma_state.subchannel];
                if (type == Engines::EngineTypes::Maxwell3D) {
                    auto* const maxwell3d = static_cast<Engines::Maxwell3D*>(subchannel);
                    if (maxwell3d->GetNativeMacroEngine().native_turing) {
                        Diag::SetSendKind(Diag::SendKind::Front3D);
                        maxwell3d->FrontCallMethod(system, split, dma_state.method, argument,
                                                   dma_state.is_last_call);
                        return;
                    }
                } else if (type == Engines::EngineTypes::KeplerCompute) {
                    auto* const compute = static_cast<Engines::KeplerCompute*>(subchannel);
                    if (compute->FrontRunsMacros()) {
                        Diag::SetSendKind(Diag::SendKind::FrontCompute);
                        compute->FrontCallMethod(system, split, dma_state.method, argument,
                                                 dma_state.is_last_call, &segment);
                        DiagNoteEngine(memory_manager, subchannel, type, dma_state.method,
                                       &argument, 1);
                        return;
                    }
                }
            }
            split.Method(subchannel, dma_state.method, argument, dma_state.is_last_call,
                         WantsSegment() ? &segment : nullptr);
            const auto type = subchannel_type[dma_state.subchannel];
            if (static_cast<u32>(dma_state.method - 0x60) <= 0xd &&
                (type == Engines::EngineTypes::KeplerMemory ||
                 type == Engines::EngineTypes::KeplerCompute)) {
                FrontQmd::Get().NoteUploadMethod(split, memory_manager, subchannel,
                                                 dma_state.method, argument,
                                                 dma_state.is_last_call);
            }
            NoteBackSemaphore(type, dma_state.method, argument);
            DiagNoteEngine(memory_manager, subchannel, type, dma_state.method, &argument, 1);
            return;
        }
        Diag::SetSendKind(Diag::SendKind::Direct);
        if (!subchannel->execution_mask[dma_state.method]) {
            subchannel->method_sink.emplace_back(dma_state.method, argument);
        } else {
            VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
            subchannel->ConsumeSink(system);
            subchannel->current_dma_segment = dma_state.dma_get + dma_state.dma_word_offset;
            subchannel->CallMethod(system, dma_state.method, argument, dma_state.is_last_call);
        }
    }
}

void DmaPusher::CallMultiMethod(const u32* base_start, u32 num_methods) {
    if (g_semaphore_watch != 0) [[unlikely]] {
        for (u32 i = 0; i < num_methods; ++i) {
            WatchArgument(dma_state.method + (dma_state.non_incrementing ? 0 : i), base_start[i]);
        }
    }
    namespace Diag = VideoCommon::Nx2FrontDiag;
    auto& split = VideoCommon::GpuSplit::Get();
    if (dma_state.method < non_puller_methods) {
        Diag::SetSendKind(Diag::SendKind::Puller);
        puller.CallMultiMethod(*this, dma_state.method, dma_state.subchannel, base_start, num_methods, dma_state.method_count);
    } else {
        auto subchannel = subchannels[dma_state.subchannel];
        if (subchannel == nullptr) {
            ReportUnboundSubchannel();
            return;
        }
        if (split.Active()) {
            const GPUVAddr segment = dma_state.dma_get + dma_state.dma_word_offset;
            if (split.FrontMacros()) {
                const auto type = subchannel_type[dma_state.subchannel];
                if (type == Engines::EngineTypes::Maxwell3D) {
                    auto* const maxwell3d = static_cast<Engines::Maxwell3D*>(subchannel);
                    if (maxwell3d->GetNativeMacroEngine().native_turing) {
                        Diag::SetSendKind(Diag::SendKind::Front3D);
                        maxwell3d->FrontCallMultiMethod(system, split, dma_state.method, base_start,
                                                        num_methods, dma_state.method_count);
                        return;
                    }
                } else if (type == Engines::EngineTypes::KeplerCompute) {
                    auto* const compute = static_cast<Engines::KeplerCompute*>(subchannel);
                    if (compute->FrontRunsMacros()) {
                        Diag::SetSendKind(Diag::SendKind::FrontCompute);
                        compute->FrontCallMultiMethod(system, split, dma_state.method, base_start,
                                                      num_methods, dma_state.method_count, &segment);
                        DiagNoteEngine(memory_manager, subchannel, type, dma_state.method,
                                       base_start, num_methods);
                        return;
                    }
                }
            }
            split.MultiMethod(subchannel, dma_state.method, base_start, num_methods,
                              dma_state.method_count, WantsSegment() ? &segment : nullptr);
            const auto type = subchannel_type[dma_state.subchannel];
            if (type == Engines::EngineTypes::KeplerMemory ||
                type == Engines::EngineTypes::KeplerCompute) {
                if (dma_state.non_incrementing && dma_state.method == 0x6d) {
                    FrontQmd::Get().NoteUploadMulti(split, memory_manager, subchannel,
                                                    dma_state.method, base_start, num_methods);
                } else if (dma_state.method <= 0x6d &&
                           (dma_state.non_incrementing
                                ? dma_state.method >= 0x60
                                : dma_state.method + num_methods > 0x60)) {
                    for (u32 i = 0; i < num_methods; ++i) {
                        const u32 step =
                            dma_state.non_incrementing ? 0 : dma_increment_once ? (i != 0) : i;
                        const u32 m = dma_state.method + step;
                        if (static_cast<u32>(m - 0x60) <= 0xd) {
                            FrontQmd::Get().NoteUploadMethod(split, memory_manager, subchannel, m,
                                                             base_start[i], i + 1 == num_methods);
                        }
                    }
                }
            }
            for (u32 i = 0; i < num_methods; ++i) {
                const u32 step = dma_state.non_incrementing ? 0 : dma_increment_once ? (i != 0) : i;
                NoteBackSemaphore(type, dma_state.method + step, base_start[i]);
            }
            DiagNoteEngine(memory_manager, subchannel, type, dma_state.method, base_start,
                           num_methods);
            return;
        }
        Diag::SetSendKind(Diag::SendKind::Direct);
        VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
        subchannel->ConsumeSink(system);
        subchannel->current_dma_segment = dma_state.dma_get + dma_state.dma_word_offset;
        subchannel->CallMultiMethod(system, dma_state.method, base_start, num_methods, dma_state.method_count);
    }
}

void DmaPusher::FlushParameterWindow(GPUVAddr address, size_t size) {
    // Each flush waits for the host GPU to finish everything (Scheduler::Finish). The culling
    // pass writes many records next to each other, and the colour pass reads them one by one:
    // flushing only the record made one full GPU wait per record (~1,000 a second in Donkey
    // Kong Bananza's open areas). Download the aligned window around it at once instead.
    // EDEN_NX2_PBFLUSH_WINDOW_KIB=0 flushes the record alone.
    static Common::Nx2Switch::Cache<u64> window_cache;
    const u64 window = window_cache.Get([] {
        const char* value = std::getenv("EDEN_NX2_PBFLUSH_WINDOW_KIB");
        const u64 kib = value != nullptr ? std::strtoull(value, nullptr, 10) : 256;
        return kib == 0 ? u64{0} : std::bit_ceil(kib) * 1024;
    });
    VideoCommon::Nx2Profile::Scope scope{VideoCommon::Nx2Profile::Zone::ParameterFlush};
    if (window == 0) {
        memory_manager.FlushRegion(address, size, VideoCommon::CacheType::BufferCache);
        return;
    }
    const GPUVAddr begin = address & ~(window - 1);
    const GPUVAddr end = (address + size + window - 1) & ~(window - 1);
    memory_manager.FlushRegion(begin, end - begin, VideoCommon::CacheType::BufferCache);
}

void DmaPusher::NoteBackSemaphore(Engines::EngineTypes type, u32 method, u32 argument) {
    using Engines::MaxwellDMA;
    auto& split = VideoCommon::GpuSplit::Get();
    switch (type) {
    case Engines::EngineTypes::Maxwell3D:
        if (method == offsetof(Engines::Maxwell3D::Regs, report_semaphore.query) / sizeof(u32) ||
            method >= MacroRegistersStart) {
            split.NoteUnknownSemaphoreWrite();
        }
        return;
    case Engines::EngineTypes::KeplerCompute:
        if (method == 0x6c3 || method >= 0xe00) {
            split.NoteUnknownSemaphoreWrite();
        }
        return;
    case Engines::EngineTypes::MaxwellDMA:
        break;
    default:
        return;
    }
    if (method >= MaxwellDMA::SemaphoreMethod && method < MaxwellDMA::SemaphoreMethod + 3) {
        dma_semaphore[method - MaxwellDMA::SemaphoreMethod] = argument;
        return;
    }
    if (method != MaxwellDMA::LaunchDmaMethod) {
        return;
    }
    // As MaxwellDMA::ReleaseSemaphore writes it.
    using SemaphoreType = MaxwellDMA::LaunchDMA::SemaphoreType;
    const auto semaphore = std::bit_cast<MaxwellDMA::LaunchDMA>(argument).semaphore_type.Value();
    if (semaphore != SemaphoreType::RELEASE_ONE_WORD_SEMAPHORE &&
        semaphore != SemaphoreType::RELEASE_FOUR_WORD_SEMAPHORE) {
        return;
    }
    const GPUVAddr address = MaxwellDMA::PackedGPUVAddr{dma_semaphore[0], dma_semaphore[1]};
    const auto device = memory_manager.GpuToCpuAddress(address);
    if (!device) {
        split.NoteUnknownSemaphoreWrite();
        return;
    }
    split.NoteSemaphoreWrite(*device, dma_semaphore[2], true);
    if (semaphore == SemaphoreType::RELEASE_FOUR_WORD_SEMAPHORE) {
        // 64 bits (a timestamp follows).
        split.NoteSemaphoreWrite(*device + 4, 0, true);
    }
}

void DmaPusher::CheckUnwaitedArguments(GPUVAddr address, u32 count, bool compute,
                                       const CommandHeader* submitted) {
    namespace ArgCheck = VideoCommon::Nx2ArgCheck;
    auto& split = VideoCommon::GpuSplit::Get();
    if (split.PendingPosition() <= split.DiagConsumed()) {
        return; // Nothing queued could still write them.
    }
    std::array<u32, ArgCheck::MaxWords> words{};
    const size_t used = (std::min)(size_t{count}, words.size());
    if (submitted != nullptr) {
        std::memcpy(words.data(), submitted, used * sizeof(u32));
    } else {
        memory_manager.ReadBlockUnsafe(address, words.data(), used * sizeof(u32));
    }
    const u64 hash = ArgCheck::Hash(std::span<const u32>{words.data(), used});
    split.DeferTo<VideoCommon::DeferTarget::Owner>(
        [memory = &memory_manager, address, hash, count, method = dma_state.method, compute] {
            VideoCommon::Nx2ArgCheck::CheckArguments(*memory, address, count, hash, method,
                                                     compute);
        });
}

void DmaPusher::NoteComputeBlock(GPUVAddr address, bool submitted,
                                 std::span<const CommandHeader> commands) const {
    std::array<u32, 16> words{};
    const size_t used = (std::min)(commands.size(), words.size());
    for (size_t i = 0; i < used; ++i) {
        words[i] = commands[i].argument;
    }
    auto& split = VideoCommon::GpuSplit::Get();
    VideoCommon::Nx2ArgCheck::ComputeBlocks::Get().Note(
        address, dma_state.method, submitted, split.PendingPosition() > split.DiagConsumed(),
        std::span<const u32>{words.data(), used});
}

bool DmaPusher::IsGpuWrittenRange(GPUVAddr address, size_t size) const {
    for (GPUVAddr page = address & ~GPUVAddr{0xfff}; page < address + size; page += 0x1000) {
        const auto device = memory_manager.GpuToCpuAddress(page);
        if (!device) {
            continue;
        }
        if (Tegra::Nx2IsGpuWritten(*device)) {
            return true;
        }
        if (Common::Nx2Reactive::StatsEnabled()) {
            Tegra::Nx2NoteAgedSkip(*device);
        }
    }
    return false;
}

void DmaPusher::FlushGpuWrittenCommands(GPUVAddr address, size_t size) {
    // Title 1 runs small command lists its culling dispatches fill in each frame. Accurate GPU
    // mode reads every command list through the caches (safe reads); here only the ones on pages
    // the GPU has written are, or their draws run with an older frame's words (trees vanish).
    if (!Tegra::g_nx2_ampere.load(std::memory_order_relaxed) || size == 0) {
        return;
    }
    auto& split = VideoCommon::GpuSplit::Get();
    const bool first_read_drain =
        split.Active() &&
        FrontQmd::Get().NeedsFirstReadDrain(split, memory_manager, address, size);
    if (!first_read_drain && !IsGpuWrittenRange(address, size)) {
        return;
    }
    // The caches belong to the split's back: it first runs what the front queued (the dispatch
    // or inline upload that writes these words among it).
    VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::CommandListChecks, 1);
    if (VideoCommon::Nx2FrontDiag::CountDrain(
            split, VideoCommon::Nx2Profile::DrainSite::PusherCommandList)) {
        VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::CommandListDrainWaits, 1);
    }
    if (memory_manager.IsMemoryDirty(address, size, VideoCommon::CacheType::BufferCache)) {
        VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::CommandListFlushes, 1);
        memory_manager.FlushRegion(address, size, VideoCommon::CacheType::BufferCache);
    }
}

void DmaPusher::ReportUnboundSubchannel() {
    // Methods sent to a subchannel with no engine (no SetObject yet) are dropped.
    static std::atomic<u32> reported{};
    if (reported.fetch_add(1) < 8) {
        LOG_WARNING(HW_GPU, "Dropping method {:#x} on unbound subchannel {}", dma_state.method,
                    dma_state.subchannel);
    }
}

void DmaPusher::CheckSubmitHash(const CommandListHeader& header, u64 submit_hash) {
    std::vector<u32> words(header.size);
    memory_manager.ReadBlockUnsafe(header.addr, words.data(), words.size() * sizeof(u32));
    static std::atomic<u64> checked{};
    static std::atomic<u64> changed{};
    ++checked;
    if (HashPushbufferWords(words) != submit_hash) {
        if (changed.fetch_add(1) < 16) {
            LOG_WARNING(HW_GPU, "pushbuffer entry {:#x}+{:#x} changed between submit and execution",
                        header.addr.Value(), header.size.Value());
        }
    }
    if ((checked % 20000) == 0) {
        LOG_WARNING(HW_GPU, "pushbuffer check: {} of {} entries changed after submit",
                    changed.load(), checked.load());
    }
}

void DmaPusher::RecordParsedEntry(const CommandListHeader& header,
                                  std::span<const CommandHeader> commands) {
    if (!g_record_parsed_entries) {
        return;
    }
    u64 hash = 0xcbf29ce484222325ULL;
    for (const CommandHeader& command : commands) {
        hash = (hash ^ command.argument) * 0x100000001b3ULL;
    }
    parsed_entries[parsed_entry_count++ % parsed_entries.size()] = {header.addr, static_cast<u32>(header.size), hash};
}

void DmaPusher::DumpCurrentEntry(const char* reason) {
    // Entries whose memory changed after they were parsed (the CPU rewrote them meanwhile).
    for (size_t i = 0; i < std::min(parsed_entry_count, parsed_entries.size()); ++i) {
        const auto& entry = parsed_entries[(parsed_entry_count - 1 - i) % parsed_entries.size()];
        std::vector<u32> words(entry.size);
        memory_manager.ReadBlockUnsafe(entry.address, words.data(), words.size() * sizeof(u32));
        u64 hash = 0xcbf29ce484222325ULL;
        for (const u32 word : words) {
            hash = (hash ^ word) * 0x100000001b3ULL;
        }
        LOG_WARNING(HW_GPU, "  parsed -{}: {:#x}+{:#x} {}", i, entry.address, entry.size,
                    hash == entry.hash ? "unchanged" : "CHANGED since parsed");
    }
    // EDEN_NX2_PB_DUMP=<file>: also write the whole command list (u64 address, u32 size and the
    // current words of every entry, then the current entry index) for offline replay.
    if (static const char* const path = std::getenv("EDEN_NX2_PB_DUMP");
        path != nullptr && !dma_pushbuffer.empty()) {
        if (std::FILE* file = std::fopen(path, "wb")) {
            const auto& lists = dma_pushbuffer.front().command_lists;
            const u64 current = dma_pushbuffer_subindex;
            const u64 count = lists.size();
            std::fwrite(&count, sizeof(count), 1, file);
            std::fwrite(&current, sizeof(current), 1, file);
            for (const CommandListHeader& header : lists) {
                const u64 address = header.addr;
                const u32 size = static_cast<u32>(header.size);
                std::vector<u32> words(size);
                memory_manager.ReadBlockUnsafe(address, words.data(), words.size() * sizeof(u32));
                std::fwrite(&address, sizeof(address), 1, file);
                std::fwrite(&size, sizeof(size), 1, file);
                std::fwrite(words.data(), sizeof(u32), words.size(), file);
            }
            std::fclose(file);
        }
    }
    LOG_WARNING(HW_GPU, "pushbuffer dump ({}): method={:#x} sub={} count={} non_inc={} get={:#x}",
                reason, dma_state.method, dma_state.subchannel, dma_state.method_count,
                dma_state.non_incrementing, dma_state.dma_get);
    if (dma_pushbuffer.empty()) {
        return;
    }
    const auto& lists = dma_pushbuffer.front().command_lists;
    const size_t first = dma_pushbuffer_subindex >= 2 ? dma_pushbuffer_subindex - 2 : 0;
    for (size_t i = first; i <= dma_pushbuffer_subindex && i < lists.size(); ++i) {
        const CommandListHeader& header = lists[i];
        LOG_WARNING(HW_GPU, "  entry {} of {}: addr={:#x} size={:#x}", i, lists.size(),
                    header.addr.Value(), header.size.Value());
        for (u64 word = 0; word < std::min<u64>(header.size, 0x80); word += 8) {
            std::string gpu_line;
            std::string cpu_line;
            for (u64 j = word; j < std::min<u64>(header.size, word + 8); ++j) {
                const GPUVAddr address = header.addr + j * sizeof(u32);
                const u32 gpu_value = memory_manager.Read<u32>(address);
                const u32 cpu_value = system.ApplicationMemory().Read32(address);
                gpu_line += fmt::format(" {:08x}", gpu_value);
                cpu_line += gpu_value == cpu_value ? std::string(" ........")
                                                   : fmt::format(" {:08x}", cpu_value);
            }
            LOG_WARNING(HW_GPU, "    +{:03x}:{}", word * 4, gpu_line);
            LOG_WARNING(HW_GPU, "    cpu :{}", cpu_line);
        }
    }
}

void DmaPusher::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
}

} // namespace Tegra
