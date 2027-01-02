// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <thread>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <set>
#include <span>
#include <string>
#include <cstdlib>
#include <cstdio>
#include <initializer_list>
#include <atomic>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/display_hdr.h"
#include "common/div_ceil.h"
#include "common/memory_detect.h"
#include "common/nx2_cpu_load.h"
#include "common/nx2_frame_timeline.h"
#include "common/nx2_slow_frame.h"
#include "common/nx2_switch.h"
#include "common/nx2_sync_diag.h"
#include "common/nx2_vdec_recorder.h"
#include "common/settings.h"
#include "common/thread.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/perf_stats.h"
#include "video_core/gpu.h"
#include "video_core/texture_cache/formatter.h"
#include "video_core/framebuffer_config.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_client_session.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/k_system_resource.h"
#include "core/hle/kernel/k_memory_manager.h"
#include "core/hle/kernel/k_page_group.h"
#include "core/hle/kernel/k_resource_limit.h"
#include "core/hle/kernel/k_server_session.h"
#include "core/hle/kernel/k_event.h"
#include "core/hle/kernel/k_hardware_timer.h"
#include "core/hle/kernel/k_readable_event.h"
#include "core/hle/kernel/k_session.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/k_transfer_memory.h"
#include "core/hle/kernel/svc_results.h"
#include "core/memory.h"
#include "video_core/host1x/host1x.h"
#include "video_core/host1x/nx2_video_decoder.h"
#include "video_core/nx2.h"
#include "video_core/textures/decoders.h"
#include "video_core/nx2_busy_clock.h"
#include "video_core/nx2_even_present.h"
#include "video_core/nx2_mode_diag.h"
#include "video_core/nx2_mode_gov.h"
#include "video_core/nx2_mode_pace.h"
#include "core/hle/service/hle_ipc.h"
#include "core/hle/service/ipc_helpers.h"
#include "core/hle/service/kernel_helpers.h"
#include "core/hle/service/nvdrv/core/container.h"
#include "core/hle/service/nvdrv/core/syncpoint_manager.h"
#include "core/hle/service/nvdrv/devices/nx2_stub_device.h"
#include "core/hle/service/nvdrv/nvdrv.h"
#include "core/hle/service/nvdrv/nvdrv_interface.h"
#include "core/arm/debug.h"
#include "core/hle/kernel/k_scheduler.h"
#include "core/hle/kernel/nx2_event_diag.h"
#include "core/hle/service/nx2_dk_dyn_pace.h"
#include "core/hle/service/nx2_frame_interval.h"
#include "core/nx2_game_defaults.h"
#include "core/hle/service/nx2_osd_speed.h"
#include "core/hle/service/nx2_present.h"
#include "core/hle/service/nx2_frame_stats.h"
#include "core/hle/service/nx2_ipc_trace.h"
#include "common/nx2_reflex_active.h"
#include "core/hle/service/nx2_present_queue.h"
#include "core/hle/service/nx2_present_rate.h"
#include "core/nx2_vp9_playing.h"
#include "core/hle/service/nx2_vblank_hz.h"
#include "core/hle/service/nx2_stub_interface.h"
#include "core/hle/service/nx2_vi2_events.h"
#include "core/hle/service/nx2_vi2_reply.h"
#include "core/hle/service/nx2_video_input_queue.h"
#include "core/hle/service/sm/sm.h"
#include "core/hle/service/server_manager.h"
#include "core/hle/service/service.h"

namespace Service {

// Creates a session served by `iface` and returns its client end. Unlike PushIpcInterface this
// works from a domain too, for callers that want a raw session handle.
template <class T>
inline Kernel::KClientSession* CreateRawSession(Core::System& system, ServerManager& server,
                                                std::shared_ptr<T> iface) {
    auto& kernel = system.Kernel();
    ASSERT(Kernel::GetCurrentProcess(kernel).GetResourceLimit()->Reserve(
        kernel, Kernel::LimitableResource::SessionCountMax, 1));

    auto* session = Kernel::KSession::Create(kernel);
    session->Initialize(kernel, nullptr, 0);
    Kernel::KSession::Register(kernel, session);

    auto manager = std::make_shared<SessionRequestManager>(kernel, server);
    manager->SetSessionHandler(std::move(iface));
    server.RegisterSession(&session->GetServerSession(), manager);
    return &session->GetClientSession();
}

// Replies to a TIPC request with success and raw u32 data words. ResponseBuilder::Push(Result)
// writes the CMIF two-word result, which shifts TIPC data one word past where the client reads
// it (and past the copied size); TIPC has a one-word result followed directly by the data.
inline void TipcReplyWords(HLERequestContext& ctx, std::span<const u32> words) {
    IPC::ResponseBuilder rb{ctx, static_cast<u32>(2 + words.size())};
    rb.PushRaw<u32>(ResultSuccess.raw);
    for (const u32 w : words) {
        rb.Push<u32>(w);
    }
}

inline void TipcReplyWords(HLERequestContext& ctx, std::initializer_list<u32> words) {
    TipcReplyWords(ctx, std::span<const u32>{words.begin(), words.size()});
}

// Replies with success and a copied handle to a new session served by `iface`, on the thread of
// `server`.
template <class T>
inline void ReturnRawSession(Core::System& system, HLERequestContext& ctx, std::shared_ptr<T> iface,
                             ServerManager& server) {
    auto* client = CreateRawSession(system, server, std::move(iface));
    IPC::ResponseBuilder rb{ctx, 2, 1, 0};
    rb.Push(ResultSuccess);
    rb.PushCopyObjects(ctx, *client);
}

template <class T>
inline void ReturnRawSession(Core::System& system, HLERequestContext& ctx, std::shared_ptr<T> iface) {
    ReturnRawSession(system, ctx, std::move(iface), ctx.GetManager()->GetServerManager());
}

// Placeholder for the Switch 2 NVIDIA driver server (nn::nvsrv). It has no handlers, so every
// command (CMIF or TIPC) gets an empty success and is logged through the nx2: prefix.
class INx2NvsrvSession final : public ServiceFramework<INx2NvsrvSession> {
public:
    explicit INx2NvsrvSession(Core::System& system_) : ServiceFramework{system_, "nx2:nvsrv"} {}
};

// Placeholder for the Switch 2 syncpoint server (nn::syncpt), handed out by gsv 202. TIPC 1
// returns a u32 the SDK requires to be < 0x400 and then passes min(value, 63) to TIPC 21.
// Everything else is auto-stubbed through the nx2: prefix.
// - TIPC 0(u64): handshake, echo the token (newer SDKs).
// - TIPC 22(u32 slot): an event handle for that slot (copy handle at word 3, result at word 4).
//   NVN's NvOsEventPool asks for slots and multi-waits on them.
// - TIPC 201(slot, counter, u64 value, mode): signal the slot's event once the counter reaches
//   value. The counter is a SyncCounterId, the bitwise NOT of the host1x syncpoint id; mode 0
//   compares 32-bit wrapping, mode 1 64-bit. Eden's guest syncpoints back it.
// - TIPC 202(slot): cancel the slot's request.
class INx2SyncptSession final : public ServiceFramework<INx2SyncptSession> {
public:
    explicit INx2SyncptSession(Core::System& system_)
        : ServiceFramework{system_, "nx2:syncpt"}, m_context{system_, "nx2:syncpt"} {
        RegisterHandlersTipc({
            {0, &INx2SyncptSession::Handshake, "Handshake"},
            {1, &INx2SyncptSession::GetCount, "GetCount (guessed)"},
            {22, &INx2SyncptSession::GetSlotEvent, "GetSlotEvent (guessed)"},
            {103, &INx2SyncptSession::QueryCounter, "QueryCounter"},
            {201, &INx2SyncptSession::RequestSlotEvent, "RequestSlotEvent (guessed)"},
            {202, &INx2SyncptSession::CancelSlotEvent, "CancelSlotEvent (guessed)"},
        });
    }

    ~INx2SyncptSession() override {
        // A registered action may be running on the GPU thread right now: mark the session dead
        // under the lock it signals under, so it can't touch a request or event closed below.
        {
            std::scoped_lock lk{m_shared->mutex};
            m_shared->alive = false;
        }
        for (auto& [slot, request] : m_requests) {
            Cancel(request);
        }
        for (auto& [slot, event] : m_events) {
            m_context.CloseEvent(event);
        }
    }

private:
    // Newer SDKs (title 1) open with TIPC 0(u64 token) and abort unless the reply echoes it.
    void Handshake(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        LOG_INFO(Service, "nx2:syncpt TIPC 0 handshake {:#x}", u64{w[2]} | (u64{w[3]} << 32));
        TipcReplyWords(ctx, {w[2], w[3]});
    }

    void GetCount(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:syncpt TIPC 1, returning 32");
        TipcReplyWords(ctx, {32});
    }

    // From changes.patch: the counter is the bitwise NOT of the host1x syncpoint id.
    void QueryCounter(HLERequestContext& ctx) {
        const u32 syncpoint = ~ctx.CommandBuffer()[2];
        const u64 value = syncpoint < HostSyncpoints
                              ? system.Host1x().GetSyncpointManager().GetGuestSyncpointValue(syncpoint)
                              : 0;
        LOG_DEBUG(Service, "nx2:syncpt 103 syncpoint={} value={:#x}", syncpoint, value);
        if (Common::Nx2VdecRecorder::Watches(syncpoint)) {
            Common::Nx2VdecRecorder::Record("t{} syncpt 103 syncpoint {} = {}",
                                            ctx.GetThread().GetThreadId(), syncpoint, value);
        }
        TipcReplyWords(ctx, {static_cast<u32>(value), static_cast<u32>(value >> 32), 0});
    }

    void GetSlotEvent(HLERequestContext& ctx) {
        const u32 slot = ctx.CommandBuffer()[2];
        LOG_WARNING(Service, "(STUBBED) nx2:syncpt TIPC 22 slot={:#x}, returning an event", slot);
        auto*& event = m_events[slot];
        if (event == nullptr) {
            event = m_context.CreateEvent(fmt::format("nx2:syncpt:Slot{:x}", slot));
        }
        IPC::ResponseBuilder rb{ctx, 2, 1, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, event->GetReadableEvent());
    }

    // Map nodes are stable, so a registered action can hold a reference to its request.
    struct SlotRequest {
        u32 syncpoint{};
        std::atomic<bool> pending{};
        Tegra::Host1x::SyncpointManager::ActionHandle handle{};
    };

    // Outlives the session (actions hold a reference): signalling happens under `mutex` and only
    // while `alive`.
    struct SharedState {
        std::mutex mutex;
        bool alive{true};
    };

    void RequestSlotEvent(HLERequestContext& ctx) {
        const auto* cmd_buf = ctx.CommandBuffer();
        const u32 slot = cmd_buf[2];
        const u32 syncpoint = ~cmd_buf[3];
        const u64 value = u64{cmd_buf[4]} | (u64{cmd_buf[5]} << 32);
        const u32 mode = cmd_buf[6];
        LOG_DEBUG(Service, "nx2:syncpt TIPC 201 slot={:#x} syncpoint={} value={:#x} mode={}", slot,
                  syncpoint, value, mode);
        auto*& event = m_events[slot];
        if (event == nullptr) {
            event = m_context.CreateEvent(fmt::format("nx2:syncpt:Slot{:x}", slot));
        }
        if (syncpoint >= HostSyncpoints) {
            LOG_WARNING(Service, "nx2:syncpt TIPC 201 syncpoint {} out of range, signalling",
                        syncpoint);
            event->Signal(system.Kernel());
            TipcReplyWords(ctx, {});
            return;
        }
        auto& request = m_requests[slot];
        Cancel(request);
        // A new request starts unsignalled. Slots are reused by different client objects: title 1's
        // movie player got slot 0 after NVN's fence waits had left it signalled, took that as a
        // decoded frame and aborted when the decoder had none.
        event->Clear(system.Kernel());
        request.syncpoint = syncpoint;
        request.pending = true;
        auto& manager = system.Host1x().GetSyncpointManager();
        // The action runs on the GPU thread under the manager's lock, or inline if the value is
        // already reached.
        // EDEN_NX2_SYNC_DIAG: the wait's request, for its time and what it waited for.
        const s64 diag_request = Common::Nx2SyncDiag::On() ? Common::Nx2SyncDiag::NowNs() : 0;
        const s64 timeline_request =
            Common::Nx2FrameTimeline::On() ? Common::Nx2SlowFrame::NowNs() : 0;
        const u32 diag_current = diag_request != 0 ? manager.GetGuestSyncpointValue(syncpoint) : 0;
        const bool recorded = Common::Nx2VdecRecorder::Watches(syncpoint);
        if (recorded) {
            Common::Nx2VdecRecorder::Record("t{} syncpt 201 slot {:#x} waits for syncpoint {} = {} "
                                            "(now {}, mode {})",
                                            ctx.GetThread().GetThreadId(), slot, syncpoint, value,
                                            manager.GetGuestSyncpointValue(syncpoint), mode);
        }
        request.handle = manager.RegisterGuestAction(
            syncpoint, static_cast<u32>(value),
            [shared = m_shared, &kernel = system.Kernel(), &request, event, diag_request,
             timeline_request, diag_current, recorded, slot, syncpoint,
             target = static_cast<u32>(value)] {
                if (diag_request != 0) {
                    Common::Nx2SyncDiag::Syncpoints::Get().NoteWait(
                        syncpoint, target, diag_current, diag_request,
                        Common::Nx2SyncDiag::NowNs());
                }
                if (timeline_request != 0) {
                    Common::Nx2FrameTimeline::Add(Common::Nx2FrameTimeline::Kind::GameWaits,
                                                  timeline_request,
                                                  Common::Nx2SlowFrame::NowNs());
                }
                if (recorded) {
                    Common::Nx2VdecRecorder::Record("syncpt slot {:#x}: syncpoint {} reached {}",
                                                    slot, syncpoint, target);
                }
                std::scoped_lock lk{shared->mutex};
                if (!shared->alive) {
                    return;
                }
                request.pending = false;
                event->Signal(kernel);
            });
        TipcReplyWords(ctx, {});
    }

    void CancelSlotEvent(HLERequestContext& ctx) {
        const u32 slot = ctx.CommandBuffer()[2];
        LOG_DEBUG(Service, "nx2:syncpt TIPC 202 slot={:#x}", slot);
        if (auto it = m_requests.find(slot); it != m_requests.end()) {
            const bool pending = Cancel(it->second);
            if (Common::Nx2VdecRecorder::Watches(it->second.syncpoint)) {
                Common::Nx2VdecRecorder::Record("t{} syncpt 202 slot {:#x} cancelled (syncpoint {}, {})",
                                                ctx.GetThread().GetThreadId(), slot,
                                                it->second.syncpoint,
                                                pending ? "was pending" : "already reached");
            }
        }
        // nn::syncpt::sdk's cancel always waits on the slot's event after this reply, so a cancel
        // signals it like a completion, also when nothing was pending; the client rechecks the
        // counter (TIPC 103) itself. Title 1 hung forever there when the GPU thread ran a frame
        // behind (EDEN_NX2_FRAMES_AHEAD) and a mid-frame wait outlasted NvOsEventPool's 100 ms,
        // and its movie player cancels each slot before its first request: signalled only for
        // pending requests, the player never got to start a movie.
        auto*& event = m_events[slot];
        if (event == nullptr) {
            event = m_context.CreateEvent(fmt::format("nx2:syncpt:Slot{:x}", slot));
        }
        event->Signal(system.Kernel());
        TipcReplyWords(ctx, {});
    }

    /// Returns true if the request was still pending.
    bool Cancel(SlotRequest& request) {
        if (request.pending.exchange(false)) {
            system.Host1x().GetSyncpointManager().DeregisterGuestAction(request.syncpoint,
                                                                        request.handle);
            return true;
        }
        return false;
    }

    static constexpr u32 HostSyncpoints = 192; // Tegra::Host1x::SyncpointManager

    KernelHelpers::ServiceContext m_context;
    std::map<u32, Kernel::KEvent*> m_events;
    std::map<u32, SlotRequest> m_requests;
    std::shared_ptr<SharedState> m_shared = std::make_shared<SharedState>();
};

// Placeholder for the Switch 2 GPU session (nn::gpu::sdk), handed out by gsv 497.
// - TIPC 11: [first, last] id range (first <= min(last, 64)); ids outside it are masked out.
// - TIPC 12(id): event handle for that id (handle at word 3, result at word 4); the SDK attaches
//   it as a SystemEvent.
// - TIPC 21(id): starts an operation; the SDK then waits on the id's event. Nothing runs here, so
//   the event is signalled at once.
// - TIPC 22: another handle the SDK keeps like a session; a placeholder session is returned.
class INx2GpuSession final : public ServiceFramework<INx2GpuSession> {
public:
    explicit INx2GpuSession(Core::System& system_)
        : ServiceFramework{system_, "nx2:gpu"}, m_context{system_, "nx2:gpu"} {
        RegisterHandlersTipc({
            {11, &INx2GpuSession::GetIdRange, "GetIdRange (guessed)"},
            {12, &INx2GpuSession::GetIdEvent, "GetIdEvent (guessed)"},
            {21, &INx2GpuSession::Start, "Start (guessed)"},
            {22, &INx2GpuSession::OpenSubSession, "OpenSubSession (guessed)"},
            {33, &INx2GpuSession::GetCount33, "Unknown33 (u32 count)"},
            {41, &INx2GpuSession::CreateGraphicsDevice, "CreateGraphicsDevice"},
            {42, &INx2GpuSession::DestroyGraphicsDevice, "DestroyGraphicsDevice"},
            {201, &INx2GpuSession::GetUserPartition, "GetUserPartition (newer SDKs)"},
            {202, &INx2GpuSession::GetGsvPartition, "GetGsvPartition (newer SDKs)"},
            {203, &INx2GpuSession::GetVaRange, "GetVaRange (guessed)"},
            // Sub-session commands (gpu 22 hands out a second session to this same object).
            {101, &INx2GpuSession::SubRegisterMemory, "CreateGpuAccessibleMemory"},
            {102, &INx2GpuSession::SubDestroyMemory, "DestroyGpuAccessibleMemory (guessed)"},
            {211, &INx2GpuSession::SubSubmitJob, "NormalMapGpuMemory4K"},
            {212, &INx2GpuSession::SubModifyKind, "NormalModifyMemoryKind4K"},
            {213, &INx2GpuSession::SubUnmapJob, "NormalUnmapGpuMemory4K"},
            {214, &INx2GpuSession::SubCreateGpuOnlyRegion, "CreateSparseRegion"},
            {215, &INx2GpuSession::SubDestroySparseRegion, "DestroySparseRegion"},
            {216, &INx2GpuSession::SubSparseMap, "ExecuteSparseMapRequests"},
        });
        if (LazySparseRegions() || LazyGpuOnlyRegions()) {
            Tegra::Nx2SetSparseBacking(
                [this](u64 gpu_address, u64 size) { BackSparseWrite(gpu_address, size); });
        }
    }

    ~INx2GpuSession() override {
        // Waits for a backing the GPU thread may be doing.
        Tegra::Nx2SetSparseBacking({});
        m_backing_thread.request_stop();
        m_backing_thread.join();
        // Blocks the GPU never got go back to the pool. They stay mapped until the process ends,
        // and its page table has a reference of its own.
        for (const GpuOnlyRegion& backing : m_reserve) {
            backing.pages->Close(system.Kernel());
        }
        for (const auto& [start, region] : m_sparse_regions) {
            if (region.last_block) {
                region.last_block->pages->Close(system.Kernel());
            }
        }
        for (auto* event : m_events) {
            if (event != nullptr) {
                m_context.CloseEvent(event);
            }
        }
    }

private:
    static constexpr u32 NumIds = 32;

    Kernel::KEvent* EventFor(u32 id) {
        id %= NumIds;
        if (m_events[id] == nullptr) {
            m_events[id] = m_context.CreateEvent(fmt::format("nx2:gpu:Event{}", id));
        }
        return m_events[id];
    }

    void GetIdRange(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 11, returning [0, {}]", NumIds - 1);
        TipcReplyWords(ctx, {0, NumIds - 1});
    }

    void GetIdEvent(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 12 id={}", id);
        IPC::ResponseBuilder rb{ctx, 2, 1, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, EventFor(id)->GetReadableEvent());
    }

    void Start(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 21 id={}, signalling completion", id);
        EventFor(id)->Signal(system.Kernel());
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // 41(u64 name "NvRmGpu", u64 flags, u64 label): u32 device id. Id 0 is invalid to the SDK.
    // ponytail: ids only count up; track and reuse them if a title creates devices in a loop.
    void CreateGraphicsDevice(HLERequestContext& ctx) {
        LOG_INFO(Service, "nx2:gpu 41 CreateGraphicsDevice flags={:#x} -> {}", ctx.CommandBuffer()[4],
                 m_next_device);
        TipcReplyWords(ctx, {m_next_device++});
    }

    void DestroyGraphicsDevice(HLERequestContext& ctx) {
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    void GetCount33(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 33 [2]={:#x}, returning 1", ctx.CommandBuffer()[2]);
        TipcReplyWords(ctx, {1});
    }

    // Used by nn::gpu::sdk::CreateGpuAddressSpace: three u64s after the result, a kind (< 5, 0 =
    // none) and the GPU VA range of the in-process VirtualMachine that serves AllocSpace
    // (nn::gpu::sdk::util::ExecuteVirtualMachineAllocSpace). NVN reserves fixed VA from 0x8000000
    // up to 512 GiB, so report the same range NvRm gives AllocAsEx: [0x8000000, 0xC000000000).
    void GetVaRange(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 203 [2]={:#x}", ctx.CommandBuffer()[2]);
        constexpr u64 kind = 1;
        constexpr u64 start = 0x8000000ULL;
        constexpr u64 size = 0xC000000000ULL - start;
        TipcReplyWords(ctx, {static_cast<u32>(kind), static_cast<u32>(kind >> 32),
                             static_cast<u32>(start), static_cast<u32>(start >> 32),
                             static_cast<u32>(size), static_cast<u32>(size >> 32)});
    }

    // Newer SDKs (title 1) query the address space's user and gsv partitions with 201/202(id):
    // two u64s each, stored as the partition's min/max. The user value works whether it is read
    // as (start, size) or (min, max). Title 4 never needed the gsv partition, so it stays empty.
    void GetUserPartition(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 201 [2]={:#x}", ctx.CommandBuffer()[2]);
        constexpr u64 first = 0x8000000ULL;
        constexpr u64 second = 0xC000000000ULL - first;
        TipcReplyWords(ctx, {static_cast<u32>(first), static_cast<u32>(first >> 32),
                             static_cast<u32>(second), static_cast<u32>(second >> 32)});
    }

    void GetGsvPartition(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 202 [2]={:#x}, empty", ctx.CommandBuffer()[2]);
        TipcReplyWords(ctx, {0, 0, 0, 0});
    }

    void OpenSubSession(HLERequestContext& ctx) {
        // Served by this object so sub-session jobs can signal the per-id events.
        LOG_WARNING(Service, "(STUBBED) nx2:gpu TIPC 22, returning a sub-session on nx2:gpu");
        ReturnRawSession(system, ctx, std::static_pointer_cast<INx2GpuSession>(shared_from_this()));
    }

    // Sub 101: (start u64, last u64, flags...) after CreateGpuAccessibleMemory's svc 0x80.
    void SubRegisterMemory(HLERequestContext& ctx) {
        const auto* b = ctx.CommandBuffer();
        const u64 start = u64{b[2]} | (u64{b[3]} << 32);
        const u64 last = u64{b[4]} | (u64{b[5]} << 32);
        LOG_DEBUG(Service, "nx2:gpu sub 101 start={:#x} last={:#x} [6]={:#x} [7]={:#x}", start,
                    last, b[6], b[7]);
        if (last > start) {
            Nvidia::Devices::Nx2GpuMemoryRegistry::Get().Register(start, last - start + 1);
            // Two-page regions hold queue semaphores: GPU releases go to the second page, waits
            // read the first (see video_core/nx2.h).
            if (last - start + 1 == 0x2000) {
                Tegra::Nx2AddSemaphoreRegion(start);
                LOG_DEBUG(Service, "nx2:gpu semaphore page {:#x} mirrored to {:#x}", start + 0x1000,
                         start);
            }
        }
        // nn::gpu::sdk::CreateGpuAccessibleMemory stores word 3 of the reply as the
        // GpuMemoryHandle that later map jobs (211) name.
        const u32 handle = m_next_memory_handle++;
        m_memory[handle] = {start, last - start + 1};
        TipcReplyWords(ctx, {handle});
    }

    // Jobs that complete through a job-slot event (word Slot of the request), like 211.
    template <size_t Slot>
    void SubSlotJob(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        LOG_DEBUG(Service, "(STUBBED) nx2:gpu {} words {:08x} slot={}", ctx.GetCommand(),
                 fmt::join(std::span<const u32>{w + 2, 18}, " "), w[Slot]);
        EventFor(w[Slot])->Signal(system.Kernel());
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // Sub 211: job submission (nn::gpu::sdk job tracking). Word 2 is a constant id; word 17 is
    // the job slot whose event (gpu TIPC 12) the SDK then waits on. Nothing runs here, so
    // complete it at once.
    void SubSubmitJob(HLERequestContext& ctx) {
        const auto* cmd_buf = ctx.CommandBuffer();
        const u32 slot = cmd_buf[17];
        const u64 a = u64{cmd_buf[3]} | (u64{cmd_buf[4]} << 32);
        const u64 b = u64{cmd_buf[5]} | (u64{cmd_buf[6]} << 32);
        const u64 c = u64{cmd_buf[8]} | (u64{cmd_buf[9]} << 32);
        // Words 3-4: first GPU address, 5-6: last, 7: memory handle, 8-9: offset into it.
        const u32 handle = cmd_buf[7];
        LOG_DEBUG(Service, "nx2:gpu 211 map [{:#x}, {:#x}] handle={} offset={:#x} slot={}", a, b,
                 handle, c, slot);
        if (const auto it = m_memory.find(handle); it != m_memory.end() && b > a) {
            // Also at the memory's own address: an earlier 213 may have unmapped the mapping 101
            // made there.
            const u64 cpu = it->second.address + c;
            Nvidia::Devices::Nx2GpuMemoryRegistry::Get().MapAt(a, cpu, b - a + 1);
        } else {
            LOG_WARNING(Service, "nx2:gpu 211 map of unknown handle {}", handle);
        }
        EventFor(slot)->Signal(system.Kernel());
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // Sub 212 (nn::gpu::sdk::NormalModifyMemoryKind4K, behind NvRmGpuMappingModify): word 2 the
    // address space, 3-4 first GPU address, 5-6 last, 7 the wanted (compressible) kind, 8 the
    // fallback kind, 9 a sync flag, 10 the job slot. The reply's word 3 is the kind applied. Kinds
    // do not matter to the emulated GPU, so keep the mapping and report the wanted kind.
    void SubModifyKind(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 first = u64{w[3]} | (u64{w[4]} << 32);
        const u64 last = u64{w[5]} | (u64{w[6]} << 32);
        const u32 kind = w[7] & 0xff;
        LOG_DEBUG(Service, "nx2:gpu 212 modify [{:#x}, {:#x}] kind={:#x} fallback={:#x} slot={}",
                  first, last, kind, w[8] & 0xff, w[10]);
        EventFor(w[10])->Signal(system.Kernel());
        TipcReplyWords(ctx, {kind});
    }

    // Sub 213: words 3-4 first GPU address, 5-6 last, job slot in word 8.
    void SubUnmapJob(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 first = u64{w[3]} | (u64{w[4]} << 32);
        const u64 last = u64{w[5]} | (u64{w[6]} << 32);
        LOG_DEBUG(Service, "nx2:gpu 213 unmap [{:#x}, {:#x}] slot={}", first, last, w[8]);
        if (last > first) {
            Nvidia::Devices::Nx2GpuMemoryRegistry::Get().Unmap(first, last - first + 1);
        }
        SignalAfterGpu(w[8]);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // Signals a job slot's event once the GPU thread has run everything queued so far, as the
    // console's graphics server completes unmap jobs behind the submitted work.
    void SignalAfterGpu(u32 slot) {
        auto* const event = EventFor(slot);
        system.GPU().RunInOrder([this, event] { event->Signal(system.Kernel()); });
    }

    // Sub 102: word 2 is the memory handle 101 returned, word 3 the job slot. The game frees the
    // memory (svc 0x80 clears GPU access) and reuses it as ordinary heap right after, so nothing
    // on the GPU side may keep it: drop the mapping 101 made at its own address.
    void SubDestroyMemory(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u32 handle = w[2];
        if (const auto it = m_memory.find(handle); it != m_memory.end()) {
            const auto [address, size] = it->second;
            LOG_DEBUG(Service, "nx2:gpu 102 destroy handle={} [{:#x}, +{:#x}] slot={}", handle,
                      address, size, w[3]);
            if (size != 0) {
                Nvidia::Devices::Nx2GpuMemoryRegistry::Get().Unmap(address, size);
            }
            if (size == 0x2000) {
                Tegra::Nx2RemoveSemaphoreRegion(address);
            }
            m_memory.erase(it);
        } else {
            LOG_WARNING(Service, "nx2:gpu 102 destroy of unknown handle {}", handle);
        }
        SignalAfterGpu(w[3]);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // Sub 214: GPU-only memory [start, last] (words 3-6, job slot in word 11). The graphics
    // server backs it itself: the client never maps anything there but renders into it (title 4
    // keeps its render targets in six 300 MB regions at 0x81_0000_0000). Back each region with
    // kernel memory placed in the process's alias code region and map that for the GPU.
    void SubCreateGpuOnlyRegion(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 start = u64{w[3]} | (u64{w[4]} << 32);
        const u64 last = u64{w[5]} | (u64{w[6]} << 32);
        const u32 slot = w[11];
        LOG_DEBUG(Service, "nx2:gpu 214 words {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x}",
                 w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12]);
        if (last > start && ((last + 1 - start) % Core::Memory::YUZU_PAGESIZE) == 0) {
            const u64 size = last + 1 - start;
            FreeReleasedRegions();
            const bool has_sparse_flag = (w[7] & SparseRegionFlag) != 0;
            const bool lazy_sparse = has_sparse_flag && LazySparseRegions();
            const bool back_whole =
                !lazy_sparse &&
                (has_sparse_flag || !LazyGpuOnlyRegions() || KeepsConstantsInGpuOnlyRegions());
            std::optional<GpuOnlyRegion> last_block;
            if (!back_whole && size % SparseBlockSize != 0) {
                last_block = AllocateBacking(size % SparseBlockSize, false, true);
            }
            if (lazy_sparse) {
                // Title 1's terrain texture arrays and layer pools (170 MB-5.8 GB, mostly empty):
                // backed whole, they ran the pool dry and the later ones got no memory at all.
                // The region gets a device range of its own, unbacked pages read zero, and
                // BackSparseWrite gives a block memory before the GPU writes into it.
                std::scoped_lock lk{m_region_mutex};
                m_sparse_regions[start] = {
                    .size = size,
                    .blocks = std::vector<u8>(Common::DivCeil(size, SparseBlockSize)),
                    .last_block = std::move(last_block),
                };
                WakeRefill();
                Nvidia::Devices::Nx2GpuMemoryRegistry::Get().CreateSparse(start, size);
                Tegra::Nx2SparseRegionCreated(start, size, SparseBlockSize);
                Tegra::Nx2AddSparseSpan(start, size);
                LOG_INFO(Service, "nx2:gpu 214 sparse region [{:#x}, {:#x}] backed as the GPU writes it",
                         start, last);
            } else if (back_whole) {
                if (auto backing = AllocateBacking(size, true, false)) {
                    const u64 address = backing->cpu_address;
                    std::scoped_lock lk{m_region_mutex};
                    AddBacking(start, std::move(*backing));
                    Nvidia::Devices::Nx2GpuMemoryRegistry::Get().MapAt(start, address, size);
                    LOG_INFO(Service, "nx2:gpu 214 GPU-only region [{:#x}, {:#x}] backed at {:#x} "
                                      "({} MiB of GPU-only memory in use, peak {} MiB)",
                             start, last, address, m_gpu_only_bytes >> 20, m_gpu_only_peak >> 20);
                }
            } else {
                // Non-sparse GPU-only regions (render targets, 200-300 MB each): back lazily per
                // 4 MiB block on first GPU write while keeping them ordinary to the texture cache.
                std::scoped_lock lk{m_region_mutex};
                m_sparse_regions[start] = {
                    .size = size,
                    .blocks = std::vector<u8>(Common::DivCeil(size, SparseBlockSize)),
                    .last_block = std::move(last_block),
                    .gpu_only = true,
                };
                WakeRefill();
                Nvidia::Devices::Nx2GpuMemoryRegistry::Get().CreateSparse(start, size);
                Tegra::Nx2SparseRegionCreated(start, size, SparseBlockSize, true);
                Tegra::Nx2AddSparseSpan(start, size);
                LOG_INFO(Service, "nx2:gpu 214 GPU-only region [{:#x}, {:#x}] backed as it is written",
                         start, last);
            }
        } else {
            LOG_WARNING(Service, "nx2:gpu 214 unexpected region [{:#x}, {:#x}]", start, last);
        }
        EventFor(slot)->Signal(system.Kernel());
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // Sub 215 (nn::gpu::sdk::DestroySparseRegion): words 3-6 the range, word 8 the job slot, like
    // 213. Drop the GPU mapping, then the backing 214 added: its SMMU mapping (in GPU-thread
    // order) and, once the GPU thread is past that, its pages. Kept allocated, title 1 ran the
    // pool dry within minutes and later regions had no memory at all (GPU writes to them lost).
    void SubDestroySparseRegion(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 first = u64{w[3]} | (u64{w[4]} << 32);
        const u64 last = u64{w[5]} | (u64{w[6]} << 32);
        LOG_DEBUG(Service, "nx2:gpu 215 destroy sparse region [{:#x}, {:#x}] words {:#x} {:#x} {:#x} {:#x}",
                 first, last, w[1], w[2], w[7], w[8]);
        FreeReleasedRegions();
        if (last > first) {
            std::scoped_lock lk{m_region_mutex};
            if (const auto it = m_sparse_regions.find(first); it != m_sparse_regions.end()) {
                MarkTiles(it->second, 0, it->second.size, false);
                ReleaseLastBlock(it->second);
                m_sparse_regions.erase(it);
                Tegra::Nx2SparseRegionDestroyed(first);
                Nvidia::Devices::Nx2GpuMemoryRegistry::Get().DestroySparse(first, last - first + 1);
            } else {
                Nvidia::Devices::Nx2GpuMemoryRegistry::Get().Unmap(first, last - first + 1);
            }
            // The region's backing: all of it, or the blocks a sparse region got as it was written.
            std::shared_ptr<std::atomic<bool>> done;
            for (auto region = m_gpu_only_regions.lower_bound(first);
                 region != m_gpu_only_regions.end() && region->first <= last;) {
                if (region->first + region->second.size - 1 > last) {
                    ++region;
                    continue;
                }
                Nvidia::Devices::Nx2GpuMemoryRegistry::Get().ReleaseBacking(
                    region->second.cpu_address, region->second.size);
                if (!done) {
                    done = std::make_shared<std::atomic<bool>>(false);
                    system.GPU().RunInOrder([done] { done->store(true, std::memory_order_release); });
                }
                m_gpu_only_bytes -= region->second.size;
                m_released_regions.push_back({std::move(region->second), done});
                region = m_gpu_only_regions.erase(region);
            }
        }
        SignalAfterGpu(w[8]);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // nn::gpu::sdk::SparseMapRequest (216), filled from NvRm's nvgpu_as_remap_op.
    struct SparseMapRequest {
        u64 gpu_address;
        u64 size;
        u8 no_write;
        u8 cacheable;
        u8 unknown_12;
        u8 kind;          ///< Wanted: the compressible kind if there is one
        u8 fallback_kind; ///< The incompressible kind
        u8 unknown_15;    ///< Remap op flag bit 15
        u16 padding_16;
        u32 memory_handle; ///< Sub 101's handle; 0 unmaps the range
        u32 padding_1c;
        u64 offset; ///< Into that memory
    };
    static_assert(sizeof(SparseMapRequest) == 40);

    // Sub 216 (nn::gpu::sdk::ExecuteSparseMapRequests, behind nvnMemoryPoolMapVirtual and NvRm's
    // remap): an A buffer of SparseMapRequests and a B buffer that gets the kind applied to each;
    // word 14 is the job slot. The reply is the number of requests done. A map points the range at
    // the memory 101 registered. Inside a sparse region that is the game committing a tile of its
    // own memory (the terrain masks): the region then needs no 4 MiB blocks of its own. A request
    // that crosses a region's edge is applied piece by piece.
    void SubSparseMap(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u32 slot = w[14];
        const auto data = ctx.BufferDescriptorA().empty() ? std::span<const u8>{} : ctx.ReadBufferA(0);
        const size_t count = data.size() / sizeof(SparseMapRequest);
        std::vector<u8> kinds(count);
        FreeReleasedRegions();
        {
            std::scoped_lock lk{m_region_mutex};
            ++m_tile_calls;
            for (size_t i = 0; i < count; ++i) {
                SparseMapRequest request;
                std::memcpy(&request, data.data() + i * sizeof(SparseMapRequest), sizeof(request));
                kinds[i] = request.kind;
                ApplySparseMapRequest(request);
            }
            const auto now = std::chrono::steady_clock::now();
            if (count != 0 && (m_tile_requests == count ||
                               now - m_tile_log_time >= std::chrono::seconds{30})) {
                m_tile_log_time = now;
                LOG_INFO(Service, "nx2:gpu 216: {} calls, {} maps, {} unmaps; {} MiB of sparse tiles; "
                                  "{} MiB of sparse blocks backed, {} MiB released",
                         m_tile_calls, m_tile_maps, m_tile_unmaps, m_tile_bytes >> 20,
                         m_sparse_backed_bytes >> 20, m_sparse_released_bytes >> 20);
            }
        }
        if (!ctx.BufferDescriptorB().empty() && count != 0) {
            ctx.WriteBufferB(kinds.data(), kinds.size(), 0);
        }
        SignalAfterGpu(slot);
        TipcReplyWords(ctx, {static_cast<u32>(count), static_cast<u32>(u64{count} >> 32)});
    }

    void ApplySparseMapRequest(const SparseMapRequest& request) {
        ++m_tile_requests;
        if (request.size == 0) {
            return;
        }
        const u64 gpu_address = request.gpu_address;
        const u64 size = request.size;
        if (size > std::numeric_limits<u64>::max() - gpu_address) {
            LOG_WARNING(Service, "nx2:gpu 216 [{:#x}, +{:#x}] wraps the address space", gpu_address,
                        size);
            return;
        }
        auto& registry = Nvidia::Devices::Nx2GpuMemoryRegistry::Get();
        const bool unmap = request.memory_handle == 0;
        u64 memory_address = 0;
        if (unmap) {
            ++m_tile_unmaps;
            LOG_DEBUG(Service, "nx2:gpu 216 unmap [{:#x}, +{:#x}]", gpu_address, size);
        } else {
            const auto memory = m_memory.find(request.memory_handle);
            if (memory == m_memory.end() || request.offset > memory->second.size ||
                size > memory->second.size - request.offset) {
                LOG_WARNING(Service,
                            "nx2:gpu 216 map [{:#x}, +{:#x}] of unknown memory {} offset {:#x}",
                            gpu_address, size, request.memory_handle, request.offset);
                return;
            }
            memory_address = memory->second.address + request.offset;
            ++m_tile_maps;
            LOG_DEBUG(Service, "nx2:gpu 216 map [{:#x}, +{:#x}] -> memory {} offset {:#x} kind {:#x}",
                      gpu_address, size, request.memory_handle, request.offset, request.kind);
        }
        // Walk the range in pieces that each lie in one kind of region: a sparse region the game
        // tiles itself shows the game's memory, a GPU-only region shows its own memory again on
        // an unmap, and anything else maps or unmaps as asked.
        const u64 end = gpu_address + size;
        for (u64 cursor = gpu_address; cursor < end;) {
            u64 piece_end = end;
            bool in_sparse = false;
            SparseRegion* sparse_region = nullptr;
            u64 sparse_start = 0;
            auto sparse = m_sparse_regions.upper_bound(cursor);
            if (sparse != m_sparse_regions.end()) {
                piece_end = (std::min)(piece_end, sparse->first);
            }
            if (sparse != m_sparse_regions.begin()) {
                const auto previous = std::prev(sparse);
                const u64 previous_end = previous->first + previous->second.size;
                if (cursor < previous_end) {
                    in_sparse = true;
                    sparse_region = &previous->second;
                    sparse_start = previous->first;
                    piece_end = (std::min)(end, previous_end);
                }
            }
            const GpuOnlyRegion* own = nullptr;
            u64 own_start = 0;
            if (!in_sparse) {
                const auto gpu_only = m_gpu_only_regions.upper_bound(cursor);
                if (gpu_only != m_gpu_only_regions.end()) {
                    piece_end = (std::min)(piece_end, gpu_only->first);
                }
                if (gpu_only != m_gpu_only_regions.begin()) {
                    const auto previous = std::prev(gpu_only);
                    const u64 previous_end = previous->first + previous->second.size;
                    if (cursor < previous_end) {
                        own = &previous->second;
                        own_start = previous->first;
                        piece_end = (std::min)(piece_end, previous_end);
                    }
                }
            }
            const u64 length = piece_end - cursor;
            if (in_sparse && SparseTilesEnabled() && !sparse_region->gpu_only) {
                MapSparseTile(sparse_start, *sparse_region, cursor, length,
                              unmap ? 0 : memory_address + (cursor - gpu_address));
            } else if (in_sparse) {
                // EDEN_NX2_SPARSE_TILES=0 or a lazily-backed GPU-only region: keep its 4 MiB blocks.
            } else if (!unmap) {
                registry.MapAt(cursor, memory_address + (cursor - gpu_address), length);
            } else if (own != nullptr) {
                registry.MapAt(cursor, own->cpu_address + (cursor - own_start), length);
            } else {
                registry.Unmap(cursor, length);
            }
            cursor = piece_end;
        }
    }

    // Declared here: MSVC rejects a nested type in a member signature that appears above it.
    struct GpuOnlyRegion {
        u64 cpu_address;
        u64 size;
        std::unique_ptr<Kernel::KPageGroup> pages;
    };
    struct SparseRegion {
        u64 size;
        std::vector<u8> blocks; ///< BlockEmpty / BlockBacked / BlockFailed / BlockWritten
        std::optional<GpuOnlyRegion> last_block{}; ///< Memory for the last block if it's a short one
        bool warned{};          ///< Logged that the pool ran out for its blocks
        bool tiles{};           ///< The game maps its own memory here (216)
        bool gpu_only{};        ///< A GPU-only region (no sparse flag), backed lazily as well
        std::vector<bool> tile_pages;
    };

    // One piece of a 216 that lies inside the sparse region at start. A map points the device
    // pages at the game's memory; an unmap makes them read zero. The first map releases the 4 MiB
    // blocks the region already took (writes from before any tile, which the console drops).
    void MapSparseTile(u64 start, SparseRegion& region, u64 gpu_address, u64 size, u64 cpu_address) {
        if (!region.tiles && cpu_address != 0) {
            StartTiles(start, region);
        }
        if (!region.tiles) {
            return;
        }
        auto& registry = Nvidia::Devices::Nx2GpuMemoryRegistry::Get();
        if (cpu_address != 0) {
            // The game's memory already holds the tile. Count the blocks written so an image over
            // them is uploaded from that memory instead of staying the all-zero stand-in.
            const u64 first_block = (gpu_address - start) / SparseBlockSize;
            const u64 last_block = (gpu_address + size - 1 - start) / SparseBlockSize;
            for (u64 block = first_block; block <= last_block; ++block) {
                if (region.blocks[block] == BlockEmpty) {
                    region.blocks[block] = BlockWritten;
                }
                Tegra::Nx2SparseBlockWritten(start, block);
                Tegra::Nx2SparseMarkSettled(start, block);
            }
        }
        registry.MapSparseTile(gpu_address, cpu_address, size);
        MarkTiles(region, gpu_address - start, size, cpu_address != 0);
    }

    void StartTiles(u64 start, SparseRegion& region) {
        using Core::Memory::YUZU_PAGESIZE;
        region.tiles = true;
        region.tile_pages.assign(Common::DivCeil(region.size, YUZU_PAGESIZE), false);
        std::shared_ptr<std::atomic<bool>> done;
        u64 released = 0;
        auto& registry = Nvidia::Devices::Nx2GpuMemoryRegistry::Get();
        for (u64 block = 0; block < region.blocks.size(); ++block) {
            if (region.blocks[block] != BlockBacked) {
                continue;
            }
            region.blocks[block] = BlockWritten;
            const u64 block_address = start + block * SparseBlockSize;
            const auto backing = m_gpu_only_regions.find(block_address);
            if (backing == m_gpu_only_regions.end()) {
                continue;
            }
            registry.MapSparseTile(block_address, 0, backing->second.size);
            if (!done) {
                done = std::make_shared<std::atomic<bool>>(false);
            }
            released += backing->second.size;
            m_gpu_only_bytes -= backing->second.size;
            m_released_regions.push_back({std::move(backing->second), done});
            m_gpu_only_regions.erase(backing);
        }
        if (done) {
            // Behind the tile unmaps above, on the same GPU queue.
            system.GPU().RunInOrder([done] { done->store(true, std::memory_order_release); });
        }
        ReleaseLastBlock(region);
        m_sparse_released_bytes += released;
        LOG_INFO(Service, "nx2:gpu sparse region at {:#x}: the game maps its tiles, {} MiB of blocks "
                          "released",
                 start, released >> 20);
    }

    void MarkTiles(SparseRegion& region, u64 offset, u64 size, bool mapped) {
        using Core::Memory::YUZU_PAGESIZE;
        if (!region.tiles || size == 0) {
            return;
        }
        const u64 last = (std::min)(Common::DivCeil(offset + size, YUZU_PAGESIZE),
                                    static_cast<u64>(region.tile_pages.size()));
        for (u64 page = offset / YUZU_PAGESIZE; page < last; ++page) {
            if (region.tile_pages[page] == mapped) {
                continue;
            }
            region.tile_pages[page] = mapped;
            if (mapped) {
                m_tile_bytes += YUZU_PAGESIZE;
            } else {
                m_tile_bytes -= YUZU_PAGESIZE;
            }
        }
    }

    // The short last block's memory, when nothing was written there. The GPU never saw it.
    void ReleaseLastBlock(SparseRegion& region) {
        if (region.last_block) {
            m_released_regions.push_back(
                {std::move(*region.last_block), std::make_shared<std::atomic<bool>>(true)});
            region.last_block.reset();
        }
    }

    // Returns the pages of destroyed regions the GPU thread is done with to the kernel. Not with
    // m_region_mutex held: the kernel's locks can put this guest thread to sleep, and its core may
    // then run one that waits for the GPU thread, which may be waiting for that mutex.
    void FreeReleasedRegions() {
        std::vector<GpuOnlyRegion> regions;
        {
            std::scoped_lock lk{m_region_mutex};
            std::erase_if(m_released_regions, [&](ReleasedRegion& released) {
                if (!released.done->load(std::memory_order_acquire)) {
                    return false;
                }
                regions.push_back(std::move(released.region));
                return true;
            });
        }
        auto* const process = system.ApplicationProcess();
        for (const GpuOnlyRegion& region : regions) {
            if (process != nullptr &&
                R_FAILED(process->GetPageTable().UnmapPageGroup(
                    region.cpu_address, *region.pages, Kernel::KMemoryState::IoMemory))) {
                LOG_ERROR(Service, "nx2:gpu could not unmap GPU-only backing {:#x}+{:#x}",
                          region.cpu_address, region.size);
                continue; // still mapped: keep its pages
            }
            region.pages->Close(system.Kernel());
        }
    }

    // Memory for a GPU-only region or a block of one, mapped in the process's alias code region.
    // Takes the kernel's locks: call it without m_region_mutex (see FreeReleasedRegions).
    std::optional<GpuOnlyRegion> AllocateBacking(u64 size, bool log_failure, bool clear) {
        using Core::Memory::YUZU_PAGESIZE;
        auto& kernel_core = system.Kernel();
        auto* const process = system.ApplicationProcess();
        if (process == nullptr) {
            return std::nullopt;
        }
        auto pg = std::make_unique<Kernel::KPageGroup>(
            kernel_core, std::addressof(kernel_core.GetSystemSystemResource().GetBlockInfoManager()));
        // The graphics server's own memory, not the application's: taken from the application
        // pool, title 4's six regions left it 1.8 GB less than the kernel reports to it. Not
        // cleared: the GPU writes these before reading them, and touching 300 MB would commit it
        // on the host.
        if (R_FAILED(kernel_core.MemoryManager().AllocateAndOpen(
                pg.get(), size / YUZU_PAGESIZE,
                Kernel::KMemoryManager::EncodeOption(Kernel::KMemoryManager::Pool::SystemNonSecure,
                                                     Kernel::KMemoryManager::Direction::FromBack)))) {
            if (log_failure) {
                LOG_ERROR(Service, "nx2:gpu 214 could not allocate {:#x} bytes", size);
            }
            return std::nullopt;
        }
        if (clear) {
            // Cheap for memory that's still zero (most of it): only reused pages get cleared.
            for (const auto& block : *pg) {
                system.DeviceMemory().buffer.ClearBackingRegion(
                    GetInteger(block.GetAddress()) - Core::DramMemoryMap::Base, block.GetSize(), 0);
            }
        }
        auto& page_table = process->GetPageTable();
        const u64 region_start = GetInteger(page_table.GetAliasCodeRegionStart());
        const u64 region_size = page_table.GetAliasCodeRegionSize();
        constexpr u64 Alignment = 0x200000; // 2 MiB
        // From where the last backing went (sparse regions back hundreds of blocks), then wrapping.
        const u64 slots = region_size / Alignment;
        const u64 hint = m_alias_hint;
        for (u64 i = 0; i < slots; ++i) {
            const u64 offset = ((hint + i) % slots) * Alignment;
            if (offset + size > region_size) {
                continue;
            }
            const Common::ProcessAddress address{region_start + offset};
            if (R_SUCCEEDED(page_table.MapPageGroup(address, *pg, Kernel::KMemoryState::IoMemory,
                                                    Kernel::KMemoryPermission::UserReadWrite))) {
                m_alias_hint = (offset + Common::AlignUp(size, Alignment)) / Alignment;
                return GpuOnlyRegion{GetInteger(address), size, std::move(pg)};
            }
        }
        LOG_ERROR(Service, "nx2:gpu 214 no room for {:#x} bytes in the alias code region "
                           "[{:#x}, +{:#x})", size, region_start, region_size);
        pg->Close(kernel_core);
        return std::nullopt;
    }

    void AddBacking(u64 gpu_address, GpuOnlyRegion backing) {
        m_gpu_only_bytes += backing.size;
        m_gpu_only_peak = (std::max)(m_gpu_only_peak, m_gpu_only_bytes);
        m_gpu_only_regions[gpu_address] = std::move(backing);
    }

    // Memory for a block the GPU is about to write. The GPU thread must not wait for the kernel's
    // locks: their owner can be a guest thread whose core is blocked until the GPU thread serves
    // a read. So it takes memory prepared earlier, and allocates only when that ran out.
    std::optional<GpuOnlyRegion> TakeBacking(SparseRegion& region, u64 size) {
        if (size != SparseBlockSize) {
            if (region.last_block) {
                return std::exchange(region.last_block, std::nullopt);
            }
        } else {
            WakeRefill(); // also when empty: an earlier refill may have found the pool dry
            if (!m_reserve.empty()) {
                std::optional<GpuOnlyRegion> backing{std::move(m_reserve.back())};
                m_reserve.pop_back();
                return backing;
            }
        }
        return AllocateBacking(size, false, true);
    }

    void WakeRefill() {
        m_refill = true;
        m_refill_wake.notify_one();
    }

    // Whether live regions still have more unwritten blocks than the reserve holds.
    bool ReserveIsShort() const {
        size_t wanted = 0;
        for (const auto& [start, region] : m_sparse_regions) {
            if (region.tiles) {
                continue;
            }
            wanted += static_cast<size_t>(
                std::count(region.blocks.begin(), region.blocks.end(), BlockEmpty));
            if (region.last_block) {
                --wanted; // still empty, and has its memory
            }
            if (wanted >= MaxReserve) {
                break;
            }
        }
        return m_reserve.size() < (std::min)(wanted, MaxReserve);
    }

    void RefillReserve(std::stop_token stop) {
        while (!stop.stop_requested()) {
            {
                std::scoped_lock lk{m_region_mutex};
                if (!ReserveIsShort()) {
                    return;
                }
            }
            auto backing = AllocateBacking(SparseBlockSize, false, true);
            if (!backing) {
                return;
            }
            std::scoped_lock lk{m_region_mutex};
            m_reserve.push_back(std::move(*backing));
        }
    }

    // Runs before a GPU-side write that may land in a sparse region (Tegra::Nx2BackSparseWrite,
    // usually on the GPU thread): the blocks the write touches get memory, cleared, behind the
    // region's device pages. The GPU mapping stays as it is, so the images over the region keep
    // their storage and only see the write.
    void BackSparseWrite(u64 gpu_address, u64 size) {
        std::scoped_lock lk{m_region_mutex};
        const u64 end = gpu_address + size;
        auto it = m_sparse_regions.upper_bound(gpu_address);
        if (it != m_sparse_regions.begin()) {
            --it;
        }
        for (; it != m_sparse_regions.end() && it->first < end; ++it) {
            auto& [start, region] = *it;
            if (start + region.size <= gpu_address) {
                continue;
            }
            const u64 first_block = ((std::max)(gpu_address, start) - start) / SparseBlockSize;
            const u64 last_block = ((std::min)(end, start + region.size) - 1 - start) / SparseBlockSize;
            for (u64 block = first_block; block <= last_block; ++block) {
                if (region.tiles) {
                    // The write lands in a tile the game mapped, or nowhere. No block of our own.
                    if (region.blocks[block] == BlockEmpty) {
                        region.blocks[block] = BlockWritten;
                        Tegra::Nx2SparseBlockWritten(start, block);
                    }
                    Tegra::Nx2SparseMarkSettled(start, block);
                    continue;
                }
                if (region.blocks[block] != BlockEmpty) {
                    // The bit can miss a table republish. The next write takes this lock once
                    // and sets it again, and the ones after that stay off this path.
                    Tegra::Nx2SparseMarkSettled(start, block);
                    continue;
                }
                const u64 block_address = start + block * SparseBlockSize;
                const u64 block_size = (std::min)(SparseBlockSize, region.size - block * SparseBlockSize);
                auto backing = TakeBacking(region, block_size);
                if (!backing) {
                    region.blocks[block] = BlockFailed; // out of memory: not again for every write
                    Tegra::Nx2SparseMarkSettled(start, block);
                    if (!region.warned) {
                        region.warned = true;
                        LOG_WARNING(Service, "nx2:gpu sparse region at {:#x}: pool exhausted, GPU writes "
                                             "to its unbacked blocks are dropped",
                                    start);
                    }
                    continue;
                }
                const u64 address = backing->cpu_address;
                AddBacking(block_address, std::move(*backing));
                region.blocks[block] = BlockBacked;
                Nvidia::Devices::Nx2GpuMemoryRegistry::Get().BackSparse(block_address, address,
                                                                        block_size);
                Tegra::Nx2SparseBlockWritten(start, block);
                Tegra::Nx2SparseMarkSettled(start, block);
                m_sparse_backed_bytes += block_size;
                if (++m_sparse_blocks == 1 || (m_sparse_blocks % 64) == 0) {
                    LOG_INFO(Service, "nx2:gpu {} sparse blocks backed ({} MiB); {} MiB of GPU-only "
                                      "memory in use, peak {} MiB",
                             m_sparse_blocks, m_sparse_backed_bytes >> 20, m_gpu_only_bytes >> 20,
                             m_gpu_only_peak >> 20);
                }
            }
        }
    }

    // EDEN_NX2_SPARSE_LAZY=0 backs sparse regions whole, as before.
    static bool LazySparseRegions() {
        static const bool lazy = [] {
            const char* value = std::getenv("EDEN_NX2_SPARSE_LAZY");
            return value == nullptr || value[0] != '0';
        }();
        return lazy;
    }

    // EDEN_NX2_SPARSE_TILES=0 leaves 216 inside a sparse region as a no-op (the 4 MiB blocks).
    static bool SparseTilesEnabled() {
        static const bool enabled = [] {
            const char* value = std::getenv("EDEN_NX2_SPARSE_TILES");
            return value == nullptr || value[0] != '0';
        }();
        return enabled;
    }

    // EDEN_NX2_GPU_ONLY_BACKED=1: The Duskbloods network test binds constant buffers in GPU-only
    // regions and writes them from the CPU, so unbacked blocks would read as zero and draw nothing.
    static bool KeepsConstantsInGpuOnlyRegions() {
        const char* const value = Common::Nx2Switch::GetEnv("EDEN_NX2_GPU_ONLY_BACKED");
        return value != nullptr && value[0] == '1';
    }

    // EDEN_NX2_GPU_ONLY_LAZY=0 backs non-sparse GPU-only regions (sub 214) whole at creation.
    static bool LazyGpuOnlyRegions() {
        static const bool lazy = [] {
            const char* value = std::getenv("EDEN_NX2_GPU_ONLY_LAZY");
            return value == nullptr || value[0] != '0';
        }();
        return lazy;
    }

    static constexpr u32 SparseRegionFlag = 0x200; ///< Word 7 of 214 (0x60c arrays, 0xa0c pools)
    static constexpr u64 SparseBlockSize = 4ULL << 20;
    static constexpr size_t MaxReserve = 64; ///< 256 MiB of blocks
    static constexpr u8 BlockEmpty = 0;
    static constexpr u8 BlockBacked = 1;
    static constexpr u8 BlockFailed = 2;
    static constexpr u8 BlockWritten = 3; ///< Tile-mapped: has data, no block of our own
    std::map<u64, SparseRegion> m_sparse_regions; ///< By GPU address
    u64 m_sparse_blocks{};       ///< Sparse blocks backed so far
    u64 m_sparse_backed_bytes{}; ///< Sparse region memory given out so far
    u64 m_sparse_released_bytes{}; ///< Blocks given back once the game mapped its own tiles
    u64 m_tile_calls{};
    u64 m_tile_requests{};
    u64 m_tile_maps{};
    u64 m_tile_unmaps{};
    u64 m_tile_bytes{}; ///< Pages a tile maps right now
    std::chrono::steady_clock::time_point m_tile_log_time{};
    u64 m_gpu_only_bytes{};      ///< Backing of GPU-only regions and sparse blocks right now
    u64 m_gpu_only_peak{};
    std::atomic<u64> m_alias_hint{}; ///< 2 MiB slot after the last backing in the alias code region
    /// Regions are created and destroyed on the service thread and backed on the GPU thread. The
    /// service thread takes no kernel lock with it held (see FreeReleasedRegions).
    std::recursive_mutex m_region_mutex;

    struct ReleasedRegion {
        GpuOnlyRegion region;
        std::shared_ptr<std::atomic<bool>> done; ///< Set by the GPU thread past the region's last use
    };
    std::map<u64, GpuOnlyRegion> m_gpu_only_regions; ///< By GPU address
    std::vector<ReleasedRegion> m_released_regions;
    std::vector<GpuOnlyRegion> m_reserve; ///< Cleared blocks for the GPU thread to take
    bool m_refill{};                      ///< The reserve may be short
    std::condition_variable_any m_refill_wake;

    struct GpuMemory {
        u64 address;
        u64 size;
    };

    KernelHelpers::ServiceContext m_context;
    std::array<Kernel::KEvent*, NumIds> m_events{};
    std::map<u32, GpuMemory> m_memory;
    u32 m_next_memory_handle{1};
    u32 m_next_device{1};

    // Every 30 s: the backing of sparse blocks and GPU-only regions is marked cold while the host
    // is short of RAM.
    void HintColdBacking() {
        if (!Common::IsHostLowOnMemory()) {
            return;
        }
        struct Range {
            u64 physical_offset;
            u64 virtual_address;
            u64 size;
        };
        std::vector<Range> ranges;
        {
            std::scoped_lock lk{m_region_mutex};
            for (const auto& [gpu_address, region] : m_gpu_only_regions) {
                u64 virtual_address = region.cpu_address;
                for (const auto& block : *region.pages) {
                    ranges.push_back({GetInteger(block.GetAddress()) - Core::DramMemoryMap::Base,
                                      virtual_address, block.GetSize()});
                    virtual_address += block.GetSize();
                }
            }
        }
        auto& buffer = system.DeviceMemory().buffer;
        for (const Range& range : ranges) {
            buffer.HintCold(range.physical_offset, range.size, range.virtual_address);
        }
    }
    // Refills the reserve and marks cold backing. Last member: stops before the regions are destroyed.
    std::jthread m_backing_thread{[this](std::stop_token stop) {
        Common::SetCurrentThreadName("nx2:Backing");
        system.RegisterHostThread();
        constexpr std::chrono::seconds HintPeriod{30};
        auto next_hint = std::chrono::steady_clock::now() + HintPeriod;
        while (!stop.stop_requested()) {
            bool refill = false;
            {
                std::unique_lock lock{m_region_mutex};
                refill = m_refill_wake.wait_until(lock, stop, next_hint, [this] { return m_refill; });
                m_refill = false;
            }
            if (refill) {
                RefillReserve(stop);
            }
            if (!stop.stop_requested() && std::chrono::steady_clock::now() >= next_hint) {
                Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
                HintColdBacking();
                Common::SetCurrentThreadPriority(Common::ThreadPriority::Normal);
                next_hint = std::chrono::steady_clock::now() + HintPeriod;
            }
        }
    }};
};

// Native memory and images handed out by the Switch 2 graphics server (gsv 111/114/423/429/315),
// shared with the vi2 session so presents can find an image's memory. Command meanings follow
// the shared changes.patch (IGraphicsSupervisor), re-checked against title 4's SDK.
struct Nx2NativeObjects {
    struct Memory {
        u64 size{};
        u64 address{}; // CPU (== GPU) address once bound by 114/423
    };
    struct Image {
        u32 memory{};
        std::array<u32, 16> preference{};
        u64 size{};
        u32 count{1}; // images in the pool; handle id + i is image i
        u64 offset{}; // into its memory (images of a decoder pool share one)
        bool window_pool{};
        bool decoder{}; // a video decoder output image (gsv 911)
        // A decoder image the client reads on the GPU (gsv 428/426): written block-linear.
        bool gpu_read{};
        bool pitch_frame{}; // holds a frame written before gpu_read was set
        std::shared_ptr<std::mutex> decoder_mutex; // serialises its writes, queries and destruction
        u32 gpu_maps{};     // outstanding 426 maps
        bool mapped_here{}; // 426 added its GPU mapping (no other mapping covered it)
    };
    std::mutex mutex;
    std::map<u32, Memory> memories;
    std::map<u32, Image> images;
    u32 next_memory{1};
    u32 next_image{1};

    std::shared_ptr<std::mutex> DecoderMutex(u32 id) {
        std::scoped_lock lk{mutex};
        const auto image = images.find(id);
        return image != images.end() ? image->second.decoder_mutex : nullptr;
    }
};

// Block-linear layout of an InterModuleUserImagePreference (16 words): word 2 holds
// (width - 1) | (height - 1) << 16, word 4 the block height (log2 of GOB rows), word 5 the row
// pitch in 64-byte GOBs. Formula from changes.patch (native_image_layout.h); preferences outside
// it fall back to the format's bytes per pixel and 128-row blocks.

// Pixel format IDs in InterModuleUserImagePreference word 6.
enum class Nx2NativeImageFormat : u32 {
    Rgba8 = 1,
    Rgb10A2 = 4,
    Rgba16Float = 5,
};

// The colour space of a presented native image. FP16 is linear scRGB by its format. RGB10A2 holds
// PQ BT.2020 only while the game was told the display is HDR.
inline Tegra::ColorSpace Nx2NativeImageColorSpace(Nx2NativeImageFormat format, bool told_hdr) {
    switch (format) {
    case Nx2NativeImageFormat::Rgba16Float:
        return Tegra::ColorSpace::RGB709_Linear;
    case Nx2NativeImageFormat::Rgb10A2:
        return told_hdr ? Tegra::ColorSpace::RGB2020_PQ : Tegra::ColorSpace::RGB709;
    default:
        return Tegra::ColorSpace::RGB709;
    }
}

struct Nx2ImageLayout {
    u32 width;
    u32 height;
    u64 pitch;
    u32 block_height_log2;
    u64 size;
    u64 alignment;
};

inline Nx2ImageLayout Nx2CalculateImageLayout(const u32* preference) {
    Nx2ImageLayout layout{};
    layout.width = (preference[2] & 0xFFFF) + 1;
    layout.height = (preference[2] >> 16) + 1;
    const u64 pitch_gobs = preference[5];
    const u32 block_height_log2 = preference[4];
    const u32 bytes_per_pixel =
        static_cast<Nx2NativeImageFormat>(preference[6]) == Nx2NativeImageFormat::Rgba16Float ? 8 : 4;
    if (block_height_log2 <= 8 && pitch_gobs >= (u64{layout.width} * bytes_per_pixel + 63) / 64 &&
        pitch_gobs <= 4096) {
        layout.pitch = pitch_gobs * 64;
        layout.block_height_log2 = block_height_log2;
    } else {
        layout.pitch = Common::AlignUp(u64{layout.width} * bytes_per_pixel, 64);
        layout.block_height_log2 = 7;
    }
    const u64 block_rows = u64{1} << layout.block_height_log2;
    layout.size = layout.pitch * Common::AlignUp(u64{layout.height}, block_rows);
    // ponytail: word 7 is unconfirmed and must not scale the size: multiplying by words 6/7 made
    // Mario Kart World abort at boot (0x3200F3 right after its first draws, bisect a0fae9746a).
    // Word 6 only picks the bytes per pixel above.
    // 4 KiB, not one block (8 KiB at 128 rows): Star Fox places its window textures at offset
    // 0x1000 in their memory, and NativeWindow::Initialize fails on a misaligned offset, leaving
    // the NVN window without a native window (null call in NativeWindow::Acquire).
    layout.alignment = 0x1000;
    return layout;
}

// GameChat's graphics side (nn::chat::gsv), handed out by gsv 1202. Read from the SDK's
// nn::chat::gsv::Initialize: TIPC 1() returns a u32 id at word 3 (it aborts with 2162-0001 if
// the id is over 0x3ff), then TIPC 11(u32 id) returns an event (copy handle at word 3, result at
// word 4) that it attaches as a system event. Everything else falls through to the nx2 auto stub.
class INx2ChatGsvSession final : public ServiceFramework<INx2ChatGsvSession> {
public:
    explicit INx2ChatGsvSession(Core::System& system_)
        : ServiceFramework{system_, "nx2:chat:gsv"}, m_context{system_, "nx2:chat:gsv"} {
        RegisterHandlersTipc({
            {1, &INx2ChatGsvSession::GetEventId, "GetEventId (guessed)"},
            {11, &INx2ChatGsvSession::GetEvent, "GetEvent (guessed)"},
        });
    }

    ~INx2ChatGsvSession() override {
        for (auto& [id, event] : m_events) {
            m_context.CloseEvent(event);
        }
    }

private:
    void GetEventId(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:chat:gsv TIPC 1, returning id 0");
        TipcReplyWords(ctx, {0});
    }

    void GetEvent(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        LOG_WARNING(Service, "(STUBBED) nx2:chat:gsv TIPC 11 id={}, returning an event", id);
        auto*& event = m_events[id];
        if (event == nullptr) {
            event = m_context.CreateEvent(fmt::format("nx2:chat:gsv:Event{}", id));
        }
        IPC::ResponseBuilder rb{ctx, 2, 1, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, event->GetReadableEvent());
    }

    KernelHelpers::ServiceContext m_context;
    std::map<u32, Kernel::KEvent*> m_events;
};

// Video decoder output images (nn::codec image pools, gsv 991/911/961). The preference
// (MakeDecodeImagePreference) holds an output layout code at word 1 and (width - 1) |
// (height - 1) << 16 at word 2. Codes come in pairs, one per CodecMode: 1/4 NV12 (format 3, what
// the movie players use), 2/5 BGRA, 3/6 RGBA; the HDR codes (10-13) are written as RGBA. The
// server picks the layout and describes it to the client with gsv 961: here pitch-linear rows,
// NV12's half-height chroma plane below the luma plane, each plane padded to 128 rows.
struct Nx2DecoderImageLayout {
    u32 code;
    u32 width;
    u32 height;
    Tegra::Host1x::Nx2PictureFormat format;
    u64 pitch;
    u64 chroma_offset;
    u64 size;

    bool operator==(const Nx2DecoderImageLayout&) const = default;
};

inline Nx2DecoderImageLayout Nx2CalculateDecoderImageLayout(const u32* preference) {
    using Tegra::Host1x::Nx2PictureFormat;
    Nx2DecoderImageLayout layout{};
    layout.code = preference[1];
    layout.width = (preference[2] & 0xFFFF) + 1;
    layout.height = (preference[2] >> 16) + 1;
    switch (layout.code) {
    case 1:
    case 4:
        layout.format = Nx2PictureFormat::Nv12;
        break;
    case 2:
    case 5:
        layout.format = Nx2PictureFormat::Bgra8;
        break;
    default:
        layout.format = Nx2PictureFormat::Rgba8;
        break;
    }
    const bool nv12 = layout.format == Nx2PictureFormat::Nv12;
    constexpr u64 BlockRows = 128;
    layout.pitch = Common::AlignUp(u64{layout.width} * (nv12 ? 1 : 4), 64);
    layout.chroma_offset = layout.pitch * Common::AlignUp(u64{layout.height}, BlockRows);
    layout.size = layout.chroma_offset +
                  (nv12 ? layout.pitch * Common::AlignUp((u64{layout.height} + 1) / 2, BlockRows) : 0);
    return layout;
}

// Rewrites a decoder image holding a pitch-linear frame in the layout GPU reads use (RGBA,
// native block-linear, 16-GOB blocks). For frames decoded before the client's first 428/426.
inline void Nx2RelayoutDecoderImage(Core::System& system, u64 address,
                                    const Nx2DecoderImageLayout& layout) {
    if (layout.format == Tegra::Host1x::Nx2PictureFormat::Nv12 ||
        system.ApplicationProcess() == nullptr) {
        return;
    }
    auto& memory = system.ApplicationMemory();
    std::vector<u8> linear(layout.size);
    memory.ReadBlock(address, linear.data(), linear.size());
    if (layout.format == Tegra::Host1x::Nx2PictureFormat::Bgra8) {
        for (size_t i = 0; i + 3 < linear.size(); i += 4) {
            std::swap(linear[i], linear[i + 2]);
        }
    }
    std::vector<u8> tiled(layout.size);
    Tegra::Texture::SwizzleTexture(tiled, linear, 4, static_cast<u32>(layout.pitch / 4),
                                   layout.height, 1, 4, 0, 1, true);
    memory.WriteBlock(address, tiled.data(), tiled.size());
    if (const auto device = Nvidia::Devices::Nx2GpuMemoryRegistry::Get().DeviceAddressOf(address)) {
        system.GPU().InvalidateRegion(*device, tiled.size());
    }
}

// Placeholder for the Switch 2 display session (nn::vi2::sdk), handed out by gsv 305. Reply
// shapes read from the SDK: TIPC 1 -> u32 < 0x400, TIPC 3 -> u32 < 8, TIPC 11/31(u32) and
// 32(handle, u32) -> one handle at word 3 then the result. Handles returned here are events (a
// guess); everything else is auto-stubbed through the nx2: prefix.
class INx2Vi2Session final : public ServiceFramework<INx2Vi2Session> {
public:
    explicit INx2Vi2Session(Core::System& system_, std::shared_ptr<Nx2NativeObjects> objects_)
        : ServiceFramework{system_, "nx2:vi2"}, m_context{system_, "nx2:vi2"},
          m_objects{std::move(objects_)} {
        RegisterHandlersTipc({
            {1, &INx2Vi2Session::ReturnOne, "Unknown1"},
            {3, &INx2Vi2Session::ReturnOne, "GetDisplayCount (guessed)"},
            {5, &INx2Vi2Session::GetTimestampRecorderCount, "GetTimestampRecorderCount (guessed)"},
            {53, &INx2Vi2Session::GetRecordedTimestamps, "GetRecordedTimestamps"},
            {11, &INx2Vi2Session::GetNotificationEvent, "GetNotificationEvent"},
            {13, &INx2Vi2Session::SucceedQuietly, "ReleaseNotificationEvent"},
            {21, &INx2Vi2Session::GetNotifications, "GetNotifications"},
            {31, &INx2Vi2Session::GetVsyncEvent, "GetVsyncEvent (guessed)"},
            {32, &INx2Vi2Session::DuplicateNativeEvent, "DuplicateNativeEvent"},
            {261, &INx2Vi2Session::BindVsync, "BindDisplayVsyncEvent"},
            {262, &INx2Vi2Session::UnbindNativeEvent, "UnbindDisplayVsyncEvent"},
            {263, &INx2Vi2Session::BindChange, "BindDisplayRefreshRateEvent"},
            {264, &INx2Vi2Session::UnbindNativeEvent, "UnbindDisplayRefreshRateEvent"},
            {265, &INx2Vi2Session::BindChange, "BindDisplayHdrStatusEvent"},
            {266, &INx2Vi2Session::UnbindNativeEvent, "UnbindDisplayHdrStatusEvent"},
            {267, &INx2Vi2Session::BindChange, "BindDisplayHdrPaperWhiteEvent"},
            {268, &INx2Vi2Session::UnbindNativeEvent, "UnbindDisplayHdrPaperWhiteEvent"},
            {269, &INx2Vi2Session::BindChange, "BindDisplayBufferMaxResolutionEvent"},
            {270, &INx2Vi2Session::UnbindNativeEvent, "UnbindDisplayBufferMaxResolutionEvent"},
            {271, &INx2Vi2Session::BindChange, "BindDisplayModeCapabilityEvent"},
            {272, &INx2Vi2Session::UnbindNativeEvent, "UnbindDisplayModeCapabilityEvent"},
            // Title 1 calls these ~75 times a second with the display name "default".
            // EDEN_NX2_VI2_REPLY replaces them with its table's words.
            {103, &INx2Vi2Session::QueryDisplayRefreshRate, "QueryDisplayRefreshRate"},
            {104, &INx2Vi2Session::QueryDisplayHdrStatus, "QueryDisplayHdrStatus"},
            {105, &INx2Vi2Session::QueryDisplayHdrPaperWhite, "QueryDisplayHdrPaperWhite"},
            {106, &INx2Vi2Session::GetBufferMaxResolution, "GetBufferMaxResolution"},
            // Display/client setup (title 2): nothing to track while presents composite directly.
            {51, &INx2Vi2Session::SucceedQuietly, "ConfigureRequestGroups"},
            {101, &INx2Vi2Session::OpenDisplay, "OpenDisplay"},
            {102, &INx2Vi2Session::CloseDisplay, "CloseDisplay"},
            {111, &INx2Vi2Session::SucceedQuietly, "OpenEndpoint"},
            {112, &INx2Vi2Session::SucceedQuietly, "CloseEndpoint"},
            {201, &INx2Vi2Session::RegisterClientState, "RegisterClientState"},
            {202, &INx2Vi2Session::UnregisterClientState, "UnregisterClientState"},
            {212, &INx2Vi2Session::GetClientAvailability, "GetClientAvailability"},
            {251, &INx2Vi2Session::SucceedQuietly, "BindClientDisplay"},
            {252, &INx2Vi2Session::SucceedQuietly, "UnbindClientDisplay"},
            {228, &INx2Vi2Session::CancelClientBuffer, "CancelClientBuffer"},
            {229, &INx2Vi2Session::PresentClientBuffer, "PresentClientBuffer"},
        });
        if (GetReplies() != nullptr) {
            RegisterReplies();
        } else {
            static_cast<void>(ReplyOwnCommands()); // its "needs the table" warning
        }
        // EDEN_NX2_DK_DYN applied (nx2_dk_dyn_pace.h): 107 reports VRR, presents are paced to
        // every vblank (unless EDEN_NX2_PACE_ONE=0).
        const bool dk_dyn = Core::g_nx2_dk_dyn_applied.load(std::memory_order_relaxed);
        const u64 application = system.GetApplicationProcessProgramID();
        const bool mkw_dyn = Core::g_nx2_mkw_dyn_applied.load(std::memory_order_relaxed);
        const char* const pace_one = std::getenv("EDEN_NX2_PACE_ONE");
        m_pace_one = Nx2DkDynPace::PaceOne(dk_dyn, application, pace_one) ||
                     Nx2DkDynPace::PaceOneMkw(mkw_dyn, application, pace_one);
        m_dk_dyn_applied = Nx2DkDynPace::ReportVrr(dk_dyn, application);
        if (Nx2DkDynPace::ReportVrr(dk_dyn, application)) {
            if (GetReplies() == nullptr) {
                static const FunctionInfo vrr[] = {
                    {107, &INx2Vi2Session::ReportVrrSupported, "ReportVrrSupported (EDEN_NX2_DK_DYN)"},
                };
                RegisterHandlersTipc(vrr);
            } else {
                LOG_WARNING(Service, "nx2:vi2 EDEN_NX2_DK_DYN: 107 answers from the reply table "
                                     "(EDEN_NX2_VI2_REPLY), not with VRR support{}",
                            m_pace_one ? "; presents are still paced to every vblank" : "");
            }
        }
    }

    ~INx2Vi2Session() override {
        // The vsync callback may be running on the HostTiming thread: empty its event list under
        // its lock first (it holds the state, not this session), then close the events.
        {
            std::scoped_lock lk{m_vsync->mutex};
            for (const auto& tracked : m_vsync->events) {
                Kernel::Nx2EventDiag::Untrack(tracked.calls_slot);
            }
            m_vsync->events.clear();
        }
        if (m_vsync_timer) {
            system.CoreTiming().UnscheduleEvent(m_vsync_timer);
        }
        if (m_vrr_present_timer) {
            system.CoreTiming().UnscheduleEvent(m_vrr_present_timer);
        }
        if (m_releases) {
            m_releases->Stop();
            m_release_module->GetContainer().GetSyncpointManager().FreeSyncpoint(m_release_syncpoint);
        }
        for (auto* event : m_events) {
            m_context.CloseEvent(event);
        }
    }

    // EDEN_NX2_PRESENT_DIAG: count every request and log its words the first time they are seen.
    Result HandleSyncRequest(Kernel::KServerSession& session, HLERequestContext& ctx) override {
        if (PresentDiagEnabled() && ctx.IsTipc()) {
            DiagRequest(ctx);
        }
        if (Vi2DiagEnabled() && ctx.IsTipc()) {
            return HandleWithVi2Diag(session, ctx);
        }
        return ServiceFrameworkBase::HandleSyncRequest(session, ctx);
    }

private:
    // EDEN_NX2_VI2_DIAG=1 (off by default): what the game does with vi2's events and setup
    // replies. Logs (a) each command's first call with its request and reply words, marked NEW
    // (with a backtrace unless EDEN_NX2_IPC_TRACE traces it anyway) when Bananza was never seen
    // sending it; (b) the handle each 11/31/32 reply carries and the event behind it; (c) the
    // notification flow: Notify, 21's handed-over bits; (d) every 10 s, per event: signals, clears
    // by the guest (signalled at one vblank, no longer at the next: a thread consumed it), the
    // threads seen waiting on it at a vblank, and each guest thread's calls on it
    // (Kernel::Nx2EventDiag: polls with a zero timeout, waits, resets, clears, how many found it
    // signalled).
    static bool Vi2DiagEnabled() {
        static const bool enabled = [] {
            const char* text = std::getenv("EDEN_NX2_VI2_DIAG");
            const bool on = text != nullptr && text[0] != '\0' && text[0] != '0';
            if (on) {
                LOG_INFO(Service, "nx2:vi2 diag (EDEN_NX2_VI2_DIAG): first calls of vi2 commands, "
                                  "event handles, notifications; every 10 s each event's signals, "
                                  "clears by the guest and waiters");
            }
            return on;
        }();
        return enabled;
    }

    // True the first time any vi2 session sees the command.
    static bool Vi2DiagFirstCall(u32 command) {
        static std::mutex mutex;
        static std::set<u32> seen;
        std::scoped_lock lk{mutex};
        return seen.insert(command).second;
    }

    Result HandleWithVi2Diag(Kernel::KServerSession& session, HLERequestContext& ctx) {
        const u32 command = ctx.GetCommand();
        const auto request = Nx2IpcTrace::RequestDataWords(
            std::span<const u32>{ctx.CommandBuffer(), IPC::COMMAND_BUFFER_LENGTH}, true, 0, false);
        const auto handler = handlers_tipc.find(command);
        const char* name = handler != handlers_tipc.end() ? handler->second.name : "auto stub";
        const bool first = Vi2DiagFirstCall(command);
        const bool known = Nx2Vi2Events::IsKnownCommand(command);
        if (first && !known && !Nx2IpcTrace::WillTrace(service_name, command)) {
            Nx2IpcTrace::TraceNow(system, service_name, name, ctx);
        }
        m_diag_event = nullptr;
        const Result result = ServiceFrameworkBase::HandleSyncRequest(session, ctx);
        const auto* reply = ctx.CommandBuffer();
        if (first) {
            LOG_INFO(Service, "nx2:vi2 diag: {}first call of {} \"{}\" (present #{}): request {} -> reply {}",
                     known ? "" : "NEW: ", command, name, m_presents,
                     Nx2Vi2Reply::FormatWords(request),
                     Nx2Vi2Reply::FormatWords(Nx2Vi2Events::TipcWords(
                         std::span<const u32>{reply, IPC::COMMAND_BUFFER_LENGTH})));
        }
        // 11/31/32: one copied handle at word 3.
        if (m_diag_event != nullptr && (reply[1] & 0x80000000U) != 0 && ((reply[2] >> 1) & 0xFU) != 0) {
            std::string event_name;
            {
                std::scoped_lock lk{m_vsync->mutex};
                for (auto& tracked : m_vsync->events) {
                    if (tracked.event == m_diag_event) {
                        tracked.handle = reply[3];
                        event_name = tracked.name;
                    }
                }
            }
            LOG_INFO(Service, "nx2:vi2 diag: {} {} -> {}, handle {:#x}", command,
                     Nx2Vi2Reply::FormatWords(request), event_name, reply[3]);
        }
        m_diag_event = nullptr;
        return result;
    }

    // The event the request being handled created or returned (EDEN_NX2_VI2_DIAG).
    Kernel::KEvent* m_diag_event{};

    // Up to 32 lines each.
    u32 m_diag_notify_lines{};
    u32 m_diag_handover_lines{};

    // 229(u64 client token, u32 slot, u32 image, ...fences): result, u64 mask of buffer slots the
    // client may acquire next, then the presented buffer's release fence (~syncpoint, 0, value, 0;
    // EDEN_NX2_RELEASE_PACE) or four zero words when it is free at once. Every slot is handed back
    // at once (changes.patch's default mask is 0x7fff).
    void PresentClientBuffer(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        ++m_presents;
        Core::g_nx2_present_count.fetch_add(1, std::memory_order_relaxed);
        system.GPU().NotifyNx2Present();
        if (m_once_waiting) {
            SignalOnceEvents();
        }
        if (NotifyOpenMode() == 2 && m_presents == 1) {
            NotifyOpen("at the first present");
        }
        if (m_presents <= 4 || (m_presents % 600) == 0) {
            LOG_INFO(Service, "nx2:vi2 229 present #{} token={:#x} slot={} image={}", m_presents,
                     u64{w[2]} | (u64{w[3]} << 32), w[4], w[5]);
        }
        // Wait for the previous frame's fence instead of this one, so the game prepares frame N+1
        // while the GPU thread runs frame N (the console keeps several frames in flight). Waiting
        // for this frame serialized the two: 8-56 ms of every 34-105 ms frame on title 1.
        // EDEN_NX2_FRAMES_AHEAD=0 restores the wait for the current frame.
        static const bool frames_ahead = [] {
            const char* value = std::getenv("EDEN_NX2_FRAMES_AHEAD");
            return value == nullptr || value[0] != '0';
        }();
        const auto entered = std::chrono::steady_clock::now();
        if (frames_ahead) {
            LOG_DEBUG(Service, "nx2:vi2 present #{} fence ({}, {:#x}), waiting for ({}, {:#x}); now {:#x}",
                      m_presents, ~w[22], w[24], m_previous_fence_id, m_previous_fence_value,
                      ~w[22] < 192 ? system.Host1x().GetSyncpointManager().GetGuestSyncpointValue(~w[22]) : 0U);
            WaitForFrame(m_previous_fence_id, m_previous_fence_value);
            m_previous_fence_id = ~w[22];
            m_previous_fence_value = w[24];
        } else {
            WaitForFrame(~w[22], w[24]);
        }
        const auto waited = std::chrono::steady_clock::now();
        const auto queued = QueueRelease(w);
        if (!Composite(w[5], ~w[22], w[24], w[6], w[7], w[8],
                       queued ? queued->on_composited : std::function<void()>{}) &&
            queued) {
            queued->on_composited(); // nothing will read the image
        }
        if (m_heartbeat_count < 60 && waited - m_heartbeat_last >= std::chrono::seconds{1}) {
            m_heartbeat_last = waited;
            ++m_heartbeat_count;
            LOG_INFO(Service,
                     "nx2:vi2 heartbeat: present #{} image {} fence ({}, {}) now {}, previous ({}, {})",
                     m_presents, w[5], ~w[22], w[24],
                     ~w[22] < 192 ? system.Host1x().GetSyncpointManager().GetGuestSyncpointValue(~w[22])
                                  : 0U,
                     m_previous_fence_id, m_previous_fence_value);
        }
        const auto composited = std::chrono::steady_clock::now();
        if (auto* const process = system.ApplicationProcess();
            process != nullptr && process->GetFrameTargetAddress() != 0 &&
            Core::Nx2GameDefaults::SameGame(
                process->GetProgramId(),
                Core::Nx2GameDefaults::FireEmblemFortunesWeave.program_id)) {
            UpdateFortuneWeaveFrameTarget(*process, composited);
        }
        const bool pace_one = m_pace_one;
        if (queued) {
            if (queued->hold.count() > 0) {
                ++m_stats.release_holds;
                VideoCommon::Nx2ModePace::SleepFor(queued->hold, GuestSleeperOrNull());
            }
        } else if (pace_one) [[unlikely]] {
            if (!m_pace_one_logged) {
                m_pace_one_logged = true;
                LOG_INFO(Service, "nx2:vi2 dynamic FPS (EDEN_NX2_DK_DYN, EDEN_NX2_MKW_DYN): "
                                  "presents paced to every vblank; EDEN_NX2_MODE_PACE and the "
                                  "present interval set aside");
                if (VideoCommon::Nx2ModeGov::Enabled()) {
                    LOG_WARNING(Service, "nx2:vi2 EDEN_NX2_MODE_GOV stays on with EDEN_NX2_DK_DYN: "
                                         "its GPU timer steers the patched game too");
                }
            }
            PaceToVblank(1, 0);
        } else {
            PaceToVblank(PresentInterval(w), PresentRate(w));
        }
        if (!m_pace_one && VideoCommon::Nx2ModePace::Enabled()) [[unlikely]] {
            if (VideoCommon::Nx2ModePace::Hold(PresentInterval(w), GuestSleeperOrNull()) &&
                VblankGridMode() == 0) {
                // The vblank pacing starts over from the held present: no short frames after it.
                m_next_vblank = std::chrono::steady_clock::now() +
                                std::chrono::nanoseconds{100'000'000'000LL / 60 / 100 *
                                                         PresentInterval(w)};
            }
        }
        const auto paced = std::chrono::steady_clock::now();
        if (Common::Nx2FrameTimeline::On()) [[unlikely]] {
            Common::Nx2FrameTimeline::Add(Common::Nx2FrameTimeline::Kind::GamePaced,
                                          SteadyNs(composited), SteadyNs(paced));
        }
        // Word 18 is only part of the request if its data size reaches it.
        if (const u32 recorder = (w[1] & 0x3ff) + 2 > 18 ? w[18] & 0xf : 0; recorder != 0) {
            // A buffer paced by its release fence counts as shown at its deadline.
            auto& timing = system.CoreTiming();
            m_recorded_ticks[recorder - 1] = timing.GetClockTicksIn(
                queued ? queued->deadline - timing.GetGlobalTimeNs() : std::chrono::nanoseconds{0});
        }
        if (m_vrr_present_timer) {
            PresentVrrVsync();
        }
        if (VideoCommon::Nx2ModeGov::Enabled()) [[unlikely]] {
            VideoCommon::Nx2ModeGov::Present(PresentInterval(w), composited, paced);
        }
        if (!m_pace_one && VideoCommon::Nx2ModePace::Enabled()) [[unlikely]] {
            VideoCommon::Nx2ModePace::Present(PresentInterval(w), entered, composited, paced);
            // EDEN_NX2_MODE_PACE=2: a released present lets the next one come early (a fast frame
            // to the game, which is what takes it up); 0 with =1.
            if (const auto release = VideoCommon::Nx2ModePace::Release();
                release.count() > 0 && VblankGridMode() == 0) {
                m_next_vblank = (std::min)(m_next_vblank, paced + release);
            }
        }
        if (PresentDiagEnabled()) {
            DiagPresent(w, entered, waited, composited, paced);
        }
        if (VideoCommon::Nx2ModeDiag::Enabled()) [[unlikely]] {
            VideoCommon::Nx2ModeDiag::Present(w, PresentInterval(w), entered, waited, composited,
                                              paced);
        }
        // Where each frame's time goes on the present thread, averaged per 600 presents: the
        // game is blocked here while Eden's GPU thread catches up (fence) and composites.
        {
            using us = std::chrono::microseconds;
            // long long like the stats: microseconds::rep is long on Linux (std::max needs one type).
            const auto to_us = [](auto d) -> long long {
                return std::chrono::duration_cast<us>(d).count();
            };
            m_stats.fence_us += to_us(waited - entered);
            m_stats.composite_us += to_us(composited - waited);
            m_stats.pace_us += to_us(paced - composited);
            m_stats.max_fence_us = (std::max<long long>)(m_stats.max_fence_us, static_cast<long long>(to_us(waited - entered)));
            // Counted at the reply: the game gets its buffers back with this frame unfinished.
            if (const u32 fence_id = ~w[22]; fence_id < 192 &&
                !system.Host1x().GetSyncpointManager().IsReadyGuest(fence_id, w[24])) {
                ++m_stats.ran_ahead;
            }
            if (m_stats.last_present != std::chrono::steady_clock::time_point{}) {
                const long long frame = to_us(entered - m_stats.last_present);
                m_stats.frame_us += frame;
                m_stats.max_frame_us = (std::max)(m_stats.max_frame_us, frame);
                m_stats.hitches += frame > 100'000 ? 1 : 0;
                if (Common::Nx2SlowFrame::Enabled()) [[unlikely]] {
                    LogSlowFrame(frame, to_us(waited - entered), to_us(composited - waited),
                                 SteadyNs(m_stats.last_present));
                }
                if (pace_one && m_dk_dyn_applied) {
                    m_stats.dyn_step.Add(frame);
                }
                // EDEN_NX2_OSD: the game time this interval stepped, for the on-screen speed.
                // The patched game's clock steps by its frame whatever the pacing (EDEN_NX2_PACE_ONE);
                // unpatched, by the interval its word asks for (not EDEN_NX2_PRESENT_INTERVAL's
                // minimum, which only holds the presents).
                if (Nx2OsdSpeed::Enabled()) [[unlikely]] {
                    const u32 interval = !m_dk_dyn_applied ? RequestedInterval(w) : 0;
                    Nx2OsdSpeed::g_counter.Add(
                        frame, Nx2OsdSpeed::GameUs(m_dk_dyn_applied, interval, frame));
                }
                if (m_stats.samples < m_frame_samples.size()) {
                    m_frame_samples[m_stats.samples++] =
                        static_cast<u32>((std::min<long long>)(frame, 0xffffffffLL));
                }
            } else {
                m_stats.output_frames = Core::g_output_frames.load(std::memory_order_relaxed);
            }
            m_stats.last_present = entered;
            m_stats.long_intervals += RequestedInterval(w) > 1 ? 1 : 0;
            if (++m_stats.presents == 600) {
                // EDEN_NX2_PACE_GUEST_SLEEP: of the pacing, the guest kernel sleeps (the core free)
                // and how late they woke; EDEN_NX2_PRESENT_RATE: presents paced at another rate.
                std::string extra;
                if (VideoCommon::Nx2ModePace::GuestSleepOn()) {
                    auto& g = VideoCommon::Nx2ModePace::g_guest_sleep;
                    const u64 sleeps = g.sleeps.exchange(0, std::memory_order_relaxed);
                    const u64 slept = g.slept_ns.exchange(0, std::memory_order_relaxed);
                    const u64 late = g.late_ns.exchange(0, std::memory_order_relaxed);
                    const u64 late_max = g.late_max_ns.exchange(0, std::memory_order_relaxed);
                    extra = fmt::format(" ({} us of it on the guest core: {} sleeps, {} us late on "
                                        "average, max {})",
                                        slept / 1000 / 600, sleeps,
                                        sleeps != 0 ? late / 1000 / sleeps : 0, late_max / 1000);
                }
                if (PresentRateOn()) {
                    extra += fmt::format(", {} paced at the word's rate (last {} Hz)",
                                         m_stats.rate_presents, m_rate != 0 ? m_rate : 60);
                }
                if (m_vrr_present_timer) {
                    std::scoped_lock lk{m_vsync->mutex};
                    extra += fmt::format(", VRR vsync scans: {} at a present, {} held to the top "
                                         "rate, {} at the bottom rate",
                                         m_vsync->vrr_presented, m_vsync->vrr_delayed, m_vsync->vrr_bottom);
                    m_vsync->vrr_presented = 0;
                    m_vsync->vrr_delayed = 0;
                    m_vsync->vrr_bottom = 0;
                }
                if (pace_one && m_dk_dyn_applied) {
                    extra += fmt::format(", dynamic FPS: {} frames over 2.5 vblanks, speed "
                                         "estimate {:.3f}x",
                                         m_stats.dyn_step.capped, m_stats.dyn_step.Speed());
                }
                const u32 p95 =
                    Nx2FrameStats::P95(std::span{m_frame_samples}.first(m_stats.samples));
                extra += fmt::format(", p95 frame {} us", p95);
                // Images sent to the screen meanwhile, frame generation's included: the display
                // rate is the game's (from the frame time) times this.
                const u64 output_frames = Core::g_output_frames.load(std::memory_order_relaxed);
                const u64 shown = output_frames - m_stats.output_frames;
                extra += fmt::format(", {} images shown ({:.2f} per present)", shown,
                                     static_cast<double>(shown) / 600);
                // Presents whose frame was still unfinished at the reply (EDEN_NX2_FRAMES_AHEAD).
                extra += fmt::format(", ran ahead {}", m_stats.ran_ahead);
                if (m_stats.long_intervals != 0) {
                    extra += fmt::format(", {} asked for more than one vblank", m_stats.long_intervals);
                }
                if (m_releases) {
                    extra += fmt::format(", {} paced by a release fence ({} held)",
                                         m_stats.released, m_stats.release_holds);
                }
                LOG_INFO(Service,
                         "nx2:vi2 last 600 presents: frame {} us (max {}, {} over 100 ms), "
                         "blocked on the GPU fence {} us (max {}), composite {} us, vblank "
                         "pacing {} us{}",
                         m_stats.frame_us / 599, m_stats.max_frame_us, m_stats.hitches,
                         m_stats.fence_us / 600, m_stats.max_fence_us, m_stats.composite_us / 600,
                         m_stats.pace_us / 600, extra);
                LogMkwSteps();
                m_stats = {.last_present = entered, .output_frames = output_frames};
            }
        }
        constexpr u64 AvailableSlots = 0x7fff;
        TipcReplyWords(ctx, {static_cast<u32>(AvailableSlots),
                             static_cast<u32>(AvailableSlots >> 32),
                             queued ? ~m_release_syncpoint : 0U, 0, queued ? queued->value : 0U, 0});
    }

    // EDEN_NX2_MKW_DYN_MIN_FPS: the frames its code gave each interval since the last such line.
    void LogMkwSteps() {
        const u64 address = Core::g_nx2_mkw_dyn_counts.load(std::memory_order_relaxed);
        if (address == 0) {
            return;
        }
        auto& memory = system.ApplicationMemory();
        std::array<u32, 4> frames{};
        for (size_t i = 0; i < frames.size(); ++i) {
            const u32 total = memory.Read32(address + (i + 1) * sizeof(u32));
            frames[i] = total - m_mkw_steps[i];
            m_mkw_steps[i] = total;
        }
        LOG_INFO(Service,
                 "nx2:vi2 Mario Kart World frames by vblanks since the last line: 1: {}, 2: {}, "
                 "3: {}, 4: {} (EDEN_NX2_MKW_DYN_MIN_FPS)",
                 frames[0], frames[1], frames[2], frames[3]);
    }
    std::array<u32, 4> m_mkw_steps{};

    // Fire Emblem: Fortune's Weave 60 FPS mode (EDEN_NX2_FE_60FPS=1, ported from Lichii PR #2147).
    // The game steps logic by 60 / target and presents by display / target, so raising the field
    // from 30 to 60 runs gameplay at 60 FPS at normal speed; the controller drops back to 30 below
    // ~53.5 FPS (1.12x nominal) to avoid slow motion in heavy scenes.
    struct FortuneWeaveTarget {
        Nx2FrameInterval::Controller controller{1.12};
        std::optional<u32> game_value;
        u32 last{};
        bool enabled{};
        u32 presents{};
        u32 at_thirty{};
        u32 probes{};
    } m_fe_target;

    static bool FortuneWeave60FpsEnabled() {
        static Common::Nx2Switch::Cache<bool> cache;
        return cache.Get([] {
            const char* text = Common::Nx2Switch::GetEnv("EDEN_NX2_FE_60FPS");
            return text != nullptr && text[0] == '1';
        });
    }

    void UpdateFortuneWeaveFrameTarget(const Kernel::KProcess& process,
                                       Nx2FrameInterval::Controller::Clock::time_point now) {
        const bool enabled = FortuneWeave60FpsEnabled();
        if (!enabled && !m_fe_target.enabled) {
            return;
        }
        const u64 global = process.GetFrameTargetAddress();
        if (global == 0) {
            return;
        }
        auto& memory = system.ApplicationMemory();
        if (!memory.IsValidVirtualAddressRange(global, sizeof(u64))) {
            return;
        }
        const u64 object = memory.Read64(global);
        if (object == 0) {
            return;
        }
        const u64 address = object + process.GetFrameTargetField();
        if (address < object || !memory.IsValidVirtualAddressRange(address, sizeof(u32))) {
            return;
        }

        const u32 current = memory.Read32(address);
        const auto sane = [](u32 value) { return value != 0 && value <= 1000; };
        if (m_fe_target.last == 0 || current != m_fe_target.last) {
            if (sane(current)) {
                m_fe_target.game_value = current;
            }
        }

        if (!enabled) {
            if (std::exchange(m_fe_target.enabled, false)) {
                const u32 restore = m_fe_target.game_value.value_or(0);
                if (restore == 30 && current != 30) {
                    memory.Write32(address, 30);
                } else if (restore != 0 && restore != 30 && restore != 60 && current != restore) {
                    memory.Write32(address, restore);
                }
                LOG_INFO(Service, "nx2:vi2 Fire Emblem: Fortune's Weave 60 FPS mode off");
            }
            m_fe_target = {};
            return;
        }
        if (!std::exchange(m_fe_target.enabled, true)) {
            LOG_INFO(Service, "nx2:vi2 Fire Emblem: Fortune's Weave 60 FPS mode on (EDEN_NX2_FE_60FPS)");
        }

        const u32 speed =
            Settings::values.use_speed_limit.GetValue() ? Settings::SpeedLimit() : 100;
        const Nx2FrameInterval::Controller::Duration nominal{1000.0 / 60.0 * 100.0 /
                                                             (speed == 0 ? 100 : speed)};
        const u32 previous = m_fe_target.controller.Interval();
        const u32 interval = m_fe_target.controller.Update(now, nominal);
        if (interval != previous) {
            LOG_DEBUG(Service,
                      "nx2:vi2 present #{}: Fire Emblem: Fortune's Weave target {} -> {} fps",
                      m_presents, previous == 1 ? 60 : 30, interval == 1 ? 60 : 30);
            m_fe_target.probes += previous == 2 ? 1 : 0;
        }
        const u32 target = interval == 1 ? 60 : 30;
        m_fe_target.at_thirty += target == 30 ? 1 : 0;
        if (++m_fe_target.presents == 600) {
            LOG_INFO(Service,
                     "Fire Emblem: Fortune's Weave 60 FPS: {} of the last 600 presents at 30 fps, "
                     "{} tries at 60",
                     m_fe_target.at_thirty, m_fe_target.probes);
            m_fe_target.presents = m_fe_target.at_thirty = m_fe_target.probes = 0;
        }
        if (!sane(current)) {
            return;
        }
        if (current != target) {
            memory.Write32(address, target);
            LOG_DEBUG(Service,
                      "nx2:vi2 present #{}: Fire Emblem: Fortune's Weave target frame rate {} -> "
                      "{}",
                      m_presents, current, target);
        }
        m_fe_target.last = target;
    }

    // EDEN_NX2_RELEASE_PACE=1 (off by default, on for Tears of the Kingdom): pace the game by its
    // buffers' release fences instead of holding the present call. The present returns at once; its buffer's fence is reached at the
    // time the present would have returned (PaceToVblank's), once the renderer composited it. A game
    // that times its frames by the present call sees how long the frame really took: Tears of the
    // Kingdom measured 33 ms while held, and so never left 30 fps (found by Lichii).
    struct PresentRelease {
        u32 value;
        std::chrono::nanoseconds deadline; // CoreTiming's clock
        std::chrono::nanoseconds hold;     // still sleep this long in the present
        std::function<void()> on_composited;
    };

    static bool ReleasePaceEnabled() {
        static Common::Nx2Switch::Cache<bool> cache;
        return cache.Get([] {
            const char* text = Common::Nx2Switch::GetEnv("EDEN_NX2_RELEASE_PACE");
            return text != nullptr && text[0] == '1';
        });
    }

    // Nothing: the present is paced (or not) in the call, as without the switch. CoreTiming's clock
    // is the wall clock only with multicore.
    std::optional<PresentRelease> QueueRelease(const u32* w) {
        if (!ReleasePaceEnabled() || m_pace_one || VblankGridMode() != 0 ||
            VideoCommon::Nx2ModePace::Enabled() || !Settings::values.use_multi_core.GetValue() ||
            !Settings::values.use_speed_limit.GetValue() || Settings::SpeedLimit() == 0) {
            return std::nullopt;
        }
        if (!m_releases) {
            m_release_module =
                system.ServiceManager().GetService<Nvidia::NVDRV>("nvdrv", true)->GetModule();
            m_release_syncpoint =
                m_release_module->GetContainer().GetSyncpointManager().AllocateSyncpoint(true);
            m_releases = std::make_shared<Nx2PresentReleaseQueue>(
                system.CoreTiming(), system.Host1x().GetSyncpointManager(), m_release_syncpoint);
            LOG_INFO(Service, "nx2:vi2 presents paced by release fences (EDEN_NX2_RELEASE_PACE)");
        }
        const std::chrono::nanoseconds interval{
            Nx2PresentRate::VblankNs(PresentRate(w), Settings::SpeedLimit()) * PresentInterval(w)};
        const auto now = std::chrono::steady_clock::now();
        // As in PaceToVblank: lost time is not made up once it exceeds an interval.
        const auto target = now > m_next_vblank + interval ? now : (std::max)(m_next_vblank, now);
        const auto base = now > m_next_vblank + interval ? now : m_next_vblank;
        const auto wait = std::chrono::duration_cast<std::chrono::nanoseconds>(target - now);
        const auto deadline = system.CoreTiming().GetGlobalTimeNs() + wait;
        const auto value = m_releases->Queue(deadline);
        if (!value) {
            return std::nullopt;
        }
        m_next_vblank = base + interval;
        VideoCommon::Nx2EvenPresent::g_period_ns.store(interval.count(), std::memory_order_relaxed);
        ++m_stats.released;
        // A game that does not wait for its fences must not run away: at most four frames ahead.
        const auto hold = (std::max)(wait - 4 * interval, std::chrono::nanoseconds{0});
        return PresentRelease{*value, deadline, hold, m_releases->OnComposited(*value)};
    }

    std::shared_ptr<Nx2PresentReleaseQueue> m_releases;
    std::shared_ptr<Nvidia::Module> m_release_module; // holds the syncpoint's allocator
    u32 m_release_syncpoint{};

    // The console's compositor frees a buffer only once its frame's GPU fence has passed, which
    // is what keeps a game from running ahead of the GPU. This reply always reports every buffer
    // free, so pace the game here instead: wait (bounded, in case the GPU waits on the CPU) until
    // Eden's GPU thread has processed the frame. Otherwise the game laps the GPU thread and
    // rewrites command memory it hasn't read yet.
    u32 m_wait_timeouts{};
    struct PresentStats {
        long long frame_us{}, fence_us{}, composite_us{}, pace_us{}, max_fence_us{};
        long long max_frame_us{}, hitches{};
        u32 presents{}, ran_ahead{};
        u32 released{}, release_holds{}; // EDEN_NX2_RELEASE_PACE
        u32 long_intervals{}; // presents that asked for more than one vblank
        u32 rate_presents{}; // EDEN_NX2_PRESENT_RATE: paced at a rate other than 60 Hz
        std::chrono::steady_clock::time_point last_present{};
        Nx2DkDynPace::StepEstimate dyn_step{}; // EDEN_NX2_DK_DYN applied
        u64 output_frames{}; // Core::g_output_frames at the start
        u32 samples{};       // frame times in m_frame_samples
    } m_stats{};
    std::array<u32, 600> m_frame_samples{}; // this block's frame times, us
    std::chrono::steady_clock::time_point m_heartbeat_last{};
    u32 m_heartbeat_count{};
    u32 m_previous_fence_id{~0U}; // none yet (WaitForFrame ignores ids >= 192)
    u32 m_previous_fence_value{};
    u32 m_rate{};       // EDEN_NX2_PRESENT_RATE: the last present's rate, 0: 60 Hz
    u32 m_rate_lines{}; // its rate change lines so far (at most 50)

    // The console flips one frame per 60 Hz vblank and keeps the rest queued, so a game can't
    // present faster than that. Every slot is reported free here: hold each present until the
    // next vblank instead (title 4 ran at up to 160 fps, its timing and audio with it).
    std::chrono::steady_clock::time_point m_next_vblank{};

    // EDEN_NX2_PACE_GUEST_SLEEP: the pacing's sleeps in the guest kernel. With
    // EDEN_NX2_PRESENT_THREAD=0 this session is served by AM's server thread (ISelfController 2000
    // -> gsv -> 305 register it with AM's ServerManager), a guest thread on emulated core 3
    // (RunOnGuestCoreProcess): a host sleep keeps that core running it, so the game's threads
    // there wait out every pacing sleep.
    static void SleepOnGuestCore(void* context, std::chrono::nanoseconds duration) {
        auto& kernel = static_cast<Core::System*>(context)->Kernel();
        Kernel::KThread* thread = Kernel::GetCurrentThreadPointer(kernel);
        if (thread == nullptr || thread->IsDummyThread()) {
            // EDEN_NX2_PRESENT_THREAD: a host thread, which holds no emulated core.
            std::this_thread::sleep_for(duration);
            return;
        }
        static std::once_flag once;
        std::call_once(once, [] {
            LOG_INFO(Service, "nx2:vi2 pace sleeps on the guest core (EDEN_NX2_PACE_GUEST_SLEEP), "
                              "the last {} us on the host",
                     (std::max)(VideoCommon::Nx2ModePace::GuestTailUs(),
                                VideoCommon::Nx2ModePace::SpinUs()));
        });
        const auto start = std::chrono::steady_clock::now();
        // CoreTiming's clock (the wall clock with multicore): Sleep takes an absolute tick in ns.
        static_cast<void>(
            thread->Sleep(kernel, kernel.HardwareTimer().GetTick() + duration.count()));
        const auto late = std::chrono::steady_clock::now() - start - duration;
        auto& stats = VideoCommon::Nx2ModePace::g_guest_sleep;
        stats.sleeps.fetch_add(1, std::memory_order_relaxed);
        stats.slept_ns.fetch_add(static_cast<u64>(duration.count()), std::memory_order_relaxed);
        if (late.count() > 0) {
            const u64 late_ns = static_cast<u64>(late.count());
            stats.late_ns.fetch_add(late_ns, std::memory_order_relaxed);
            if (late_ns > stats.late_max_ns.load(std::memory_order_relaxed)) {
                stats.late_max_ns.store(late_ns, std::memory_order_relaxed);
            }
        }
    }

    VideoCommon::Nx2ModePace::GuestSleeper m_guest_sleeper{&SleepOnGuestCore, &system};

    const VideoCommon::Nx2ModePace::GuestSleeper* GuestSleeperOrNull() const {
        return VideoCommon::Nx2ModePace::GuestSleepOn() ? &m_guest_sleeper : nullptr;
    }

    // The vblank rate of the session (nx2_vblank_hz.h), 0 for 60 Hz.
    static u32 VblankHz() {
        static const u32 env_hz = [] {
            const char* text = std::getenv("EDEN_NX2_VSYNC_HZ");
            return text ? static_cast<u32>((std::max)(std::strtoll(text, nullptr, 10), 1LL)) : 0U;
        }();
        const auto& values = Settings::values;
        return Nx2VblankHz::Rate(env_hz,
                                 Common::nx2_reflex_active.load(std::memory_order_relaxed),
                                 values.nvidia_reflex_fps_limit.GetValue());
    }

    // `rate`: PresentRate's, 0 for 60 Hz vblanks.
    void PaceToVblank(u32 vblanks, u32 rate) {
        auto& even_period = VideoCommon::Nx2EvenPresent::g_period_ns;
        if (!Settings::values.use_speed_limit.GetValue() || Settings::SpeedLimit() == 0) {
            even_period.store(0, std::memory_order_relaxed);
            return;
        }
        if (PresentRateOn()) [[unlikely]] {
            m_stats.rate_presents += rate != 0 ? 1 : 0;
            if (rate != m_rate && m_rate_lines < 50) {
                ++m_rate_lines;
                LOG_INFO(Service, "nx2:vi2 present #{}: paced {} vblanks at {} Hz{}", m_presents,
                         vblanks, rate != 0 ? rate : 60,
                         m_rate_lines == 50 ? " (the last such line)" : "");
            }
            m_rate = rate;
        }
        const long long period = Nx2PresentRate::VblankNs(rate, Settings::SpeedLimit());
        even_period.store(static_cast<s64>(period * vblanks), std::memory_order_relaxed);
        // The grid reads CoreTiming's clock, the wall clock only with multicore (single core: the
        // guest's ticks, which a sleep here does not advance): otherwise the pacing below.
        if (VblankGridMode() != 0 && Settings::values.use_multi_core.GetValue()) {
            PaceToVblankGrid(period, vblanks);
            return;
        }
        const auto interval = std::chrono::nanoseconds{period * vblanks};
        const auto now = std::chrono::steady_clock::now();
        if (now > m_next_vblank + interval) {
            // Running slower than 60 fps (60 / vblanks; the rate's with EDEN_NX2_PRESENT_RATE): show
            // at once and don't bank the lost time.
            m_next_vblank = now;
        } else if (now < m_next_vblank) {
            if (VideoCommon::Nx2ModePace::GuestSleepOn() && Vp9Playing()) {
                // While a VP9 movie plays the whole wait sleeps in the guest kernel, no host
                // tail or spin on the core (as Lichii's pacing does): MKW's 1440p movies
                // decoded at 0.75x.
                VideoCommon::Nx2ModePace::SleepUntil(m_next_vblank, 0U, &m_guest_sleeper, 0U);
            } else {
                VideoCommon::Nx2ModePace::SleepUntil(m_next_vblank, GuestSleeperOrNull());
            }
        }
        m_next_vblank += interval;
    }

    // EDEN_NX2_PRESENT_INTERVAL=<n> (1-4): hold each present at least n vblanks after the previous
    // one (at most 60/n fps; 2 is the fixed 30 fps of speed limit 50 without changing the speed
    // limit). EDEN_NX2_PRESENT_INTERVAL_WORD=<word>[:<shift>[:<bits>]]: take n from that word of
    // the 229 request (0 counts as 1, never below EDEN_NX2_PRESENT_INTERVAL), once
    // EDEN_NX2_PRESENT_DIAG has shown which word carries the game's swap interval. Neither set:
    // 1, the pacing as before.
    struct IntervalSource {
        u32 minimum{1};
        u32 word{}; // 0: none
        u32 shift{};
        u32 mask{};
    };

    static const IntervalSource& PresentIntervalSource() {
        static std::mutex mutex;
        static std::atomic<u32> cached_gen{0};
        static IntervalSource source{};
        const u32 gen = Common::Nx2Switch::Generation();
        if (cached_gen.load(std::memory_order_acquire) != gen) {
            std::scoped_lock lock{mutex};
            if (cached_gen.load(std::memory_order_relaxed) != gen) {
                IntervalSource s{};
                if (const char* text = std::getenv("EDEN_NX2_PRESENT_INTERVAL")) {
                    s.minimum =
                        static_cast<u32>(std::clamp(std::strtol(text, nullptr, 10), 1L, 4L));
                }
                if (const char* text = Common::Nx2Switch::GetEnv("EDEN_NX2_PRESENT_INTERVAL_WORD")) {
                    char* end{};
                    const unsigned long word = std::strtoul(text, &end, 10);
                    unsigned long shift = 0;
                    unsigned long bits = 32;
                    if (*end == ':') {
                        shift = std::strtoul(end + 1, &end, 10);
                    }
                    if (*end == ':') {
                        bits = std::strtoul(end + 1, &end, 10);
                    }
                    // Words 2-5 are the token, slot and image, 22 and 24 the fence.
                    if (word >= 6 && word <= 25 && word != 22 && word != 24 && shift < 32 &&
                        bits >= 1 && bits <= 32 - shift) {
                        s.word = static_cast<u32>(word);
                        s.shift = static_cast<u32>(shift);
                        s.mask = bits == 32 ? ~0U : (1U << bits) - 1;
                    }
                }
                if (s.minimum != 1 || s.word != 0) {
                    LOG_INFO(Service,
                             "nx2:vi2 present interval: at least {} vblanks, word {} >> {} & {:#x}",
                             s.minimum, s.word, s.shift, s.mask);
                }
                source = s;
                cached_gen.store(gen, std::memory_order_release);
            }
        }
        return source;
    }

    // EDEN_NX2_PRESENT_RATE=1 (off by default): pace by the refresh rate in the low half of the
    // swap interval word too (nx2_present_rate.h). Needs EDEN_NX2_PRESENT_INTERVAL_WORD with the
    // interval in the high half (12:16:4); off with EDEN_NX2_VBLANK_GRID (a 60 Hz grid, the vsync
    // events' too) and EDEN_NX2_MODE_PACE (its holds and thresholds are 60 Hz vblanks).
    static bool PresentRateOn() {
        static Common::Nx2Switch::Cache<bool> cache;
        return cache.Get([] {
            const char* text = std::getenv("EDEN_NX2_PRESENT_RATE");
            if (text == nullptr || text[0] == '0') {
                return false;
            }
            const IntervalSource& source = PresentIntervalSource();
            if (source.word == 0 || source.shift < 16) {
                LOG_WARNING(Service, "EDEN_NX2_PRESENT_RATE needs EDEN_NX2_PRESENT_INTERVAL_WORD "
                                     "with the interval in the high half (12:16:4): off");
                return false;
            }
            if (VblankGridMode() != 0) {
                LOG_WARNING(Service, "EDEN_NX2_PRESENT_RATE with EDEN_NX2_VBLANK_GRID (a 60 Hz "
                                     "grid): off");
                return false;
            }
            if (VideoCommon::Nx2ModePace::Enabled()) {
                LOG_WARNING(Service, "EDEN_NX2_PRESENT_RATE with EDEN_NX2_MODE_PACE (its holds are "
                                     "60 Hz vblanks): off");
                return false;
            }
            LOG_INFO(Service, "nx2:vi2 present rate (EDEN_NX2_PRESENT_RATE): word {}'s low 16 "
                              "bits, a rate of 30-240 Hz other than 60 paces the interval's "
                              "vblanks at that rate",
                     source.word);
            return true;
        });
    }

    // The refresh rate EDEN_NX2_PRESENT_RATE paces at, 0: 60 Hz.
    static u32 PresentRate(const u32* w) {
        return PresentRateOn() ? Nx2PresentRate::Rate(w[PresentIntervalSource().word]) : 0;
    }

    // The swap interval the present asks for, 0 when nothing says which word holds it. Tears of the
    // Kingdom steps its world by this interval (word 12's high half): paced to every vblank
    // regardless, it ran at twice the speed whenever it asked for two.
    static u32 RequestedInterval(const u32* w) {
        const IntervalSource& source = PresentIntervalSource();
        if (source.word != 0) {
            return std::clamp((w[source.word] >> source.shift) & source.mask, 1U, 4U);
        }
        return 0;
    }

    // EDEN_NX2_PRESENT_CORNER=1 (off by default, on for Mario Kart World): see the crop in the present.
    static bool DrawsIntoPresentCorner() {
        static Common::Nx2Switch::Cache<bool> cache;
        return cache.Get([] {
            const char* value = Common::Nx2Switch::GetEnv("EDEN_NX2_PRESENT_CORNER");
            return value != nullptr && value[0] == '1';
        });
    }

    static u32 PresentInterval(const u32* w) {
        return (std::max)(PresentIntervalSource().minimum, RequestedInterval(w));
    }

    // EDEN_NX2_VBLANK_GRID=1: flip on a 60 Hz vblank grid like the console's double-buffered vsync:
    // a present waits for the first vblank at least `vblanks` after the previous flip, so every
    // frame lasts a whole number of vblanks (60, 30, 20 fps...); the grid is the vsync events'
    // (GetVsyncEvent) when they tick at this rate. =2: round each frame's time since the previous
    // one up to one or two vblanks (16.7 or 33.3 ms); a frame later than two vblanks is shown at
    // once, so nothing changes below 30 fps. Like PaceToVblank this holds the guest's present call
    // on this service thread; Eden's GPU threads go on with the work the game has already
    // submitted (the previous frame's fence was waited for, not this one's).
    static int VblankGridMode() {
        static const int mode = [] {
            const char* text = std::getenv("EDEN_NX2_VBLANK_GRID");
            return text != nullptr ? static_cast<int>(std::clamp(std::strtol(text, nullptr, 10), 0L, 2L)) : 0;
        }();
        return mode;
    }

    long long m_grid_period{};        // ns per vblank the grid was set up for, 0: not yet
    long long m_grid_origin{};        // =1: CoreTiming ns of vblank 0
    long long m_grid_last{-1};        // =1: vblank index of the last flip, -1: none yet
    long long m_grid_shown{-1};       // =2: CoreTiming ns the last frame was shown, -1: none yet
    long long m_vsync_origin_ns{-1};  // CoreTiming ns when the vsync timer started, -1: no timer
    long long m_vsync_period_ns{};

    void PaceToVblankGrid(long long period, u32 vblanks) {
        const long long now = system.CoreTiming().GetGlobalTimeNs().count();
        if (period != m_grid_period) {
            // First present, or the speed limit changed.
            m_grid_period = period;
            m_grid_origin = m_vsync_origin_ns >= 0 && m_vsync_period_ns == period ? m_vsync_origin_ns : now;
            m_grid_last = -1;
            m_grid_shown = -1;
        }
        long long target = now;
        if (VblankGridMode() == 2) {
            const long long elapsed = now - m_grid_shown;
            if (m_grid_shown >= 0 && elapsed <= (std::max)(vblanks, 2U) * period) {
                target = m_grid_shown + (std::max<long long>)(vblanks, (elapsed + period - 1) / period) * period;
            }
            m_grid_shown = target;
        } else {
            const long long since = now - m_grid_origin;
            long long index = since <= 0 ? 0 : (since + period - 1) / period; // first vblank not before now
            if (m_grid_last >= 0 && index < m_grid_last + vblanks) {
                index = m_grid_last + vblanks;
            }
            m_grid_last = index;
            target = m_grid_origin + index * period;
        }
        if (target > now) {
            VideoCommon::Nx2ModePace::SleepFor(std::chrono::nanoseconds{target - now},
                                               GuestSleeperOrNull());
        }
    }

    // EDEN_NX2_PRESENT_DIAG=1 (off by default): what the game tells the compositor about its frame
    // timing. Logs (a) all 24 words of a 229 request when a word other than the slot, image, word
    // 18 and fence words changed (the first 200 times; changed words marked '*'), with the time
    // since the previous present; (b) once a second, a histogram of the shown frame intervals, the
    // average fence and pacing waits, the presents per requested interval (PresentInterval), the
    // GPU pipeline's busy time (Nx2BusyClock: what EDEN_NX2_GPU_BUSY_CLOCK would time; "-" with
    // single core), the vsync ticks, how often each vi2 command ran and the full values of the
    // swap interval word (EDEN_NX2_PRESENT_INTERVAL_WORD's, else word 12: (k << 16) | 60 in
    // Bananza's 60/30/20 modes, maybe (1 << 16) | n for n Hz under VRR) with their counts, at most
    // 4 and "other"; (c) every 600 presents, the values each 229 word took so far; (d) each vi2
    // request the first time its data words are seen (the first 256); (e) after the first 200
    // presents, a value words 6-21 have not taken before (old -> new, at most 50 lines; a word
    // past 32 values is no longer watched).
    static bool PresentDiagEnabled() {
        static const bool enabled = [] {
            const char* text = std::getenv("EDEN_NX2_PRESENT_DIAG");
            return text != nullptr && text[0] != '0';
        }();
        return enabled;
    }

    struct PresentDiag {
        std::mutex mutex;
        std::array<u32, 26> words{}; // the previous 229 request
        bool have_words{};
        u32 change_lines{};
        std::array<std::array<u32, 6>, 26> values{}; // distinct values per 229 word
        std::array<u8, 26> value_counts{};            // 7: more than six
        std::chrono::steady_clock::time_point last_entered{}, last_paced{}, second{};
        std::array<u32, 5> shown{}; // shown frame intervals: <17, 17-25, 25-34, 34-50, >50 ms
        std::array<u32, 5> intervals{}; // presents per requested interval (PresentInterval, 1-4)
        u32 presents{};
        long long min_us{}, max_us{}, fence_us{}, pace_us{};
        u32 vsync_ticks{};
        u64 busy_ticks{}; // Nx2BusyClock::Ticks at the start of the second
        std::map<u32, u32> calls;
        std::set<std::vector<u32>> requests;
        // (b) the swap interval word's full values this second, at most 4 and the rest.
        std::array<std::pair<u32, u32>, 4> interval_words{}; // value, presents
        u32 interval_word_kinds{};
        u32 interval_word_other{};
        // (e) every value words 6-21 took so far (at most 32 each).
        std::array<std::vector<u32>, 22> seen{};
        u32 unwatched{}; // bit i: word i took more than 32 values
        u32 new_value_lines{};
    } m_diag;

    void DiagRequest(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u32 command = ctx.GetCommand();
        std::scoped_lock lk{m_diag.mutex};
        ++m_diag.calls[command];
        if (command == 229 || m_diag.requests.size() >= 256) {
            return;
        }
        // TIPC: data words follow the header, or its handle descriptor (word 1 bit 31).
        const u32 data = (w[1] & 0x80000000U) == 0
                             ? 2U
                             : 3U + ((w[2] & 1U) ? 2U : 0U) + ((w[2] >> 1) & 0xFU) + ((w[2] >> 5) & 0xFU);
        const u32 size = (std::min)(w[1] & 0x3FFU, 16U);
        std::vector<u32> key{command};
        key.insert(key.end(), w + data, w + data + size);
        if (!m_diag.requests.insert(std::move(key)).second) {
            return;
        }
        std::string text;
        for (u32 i = 0; i < size; ++i) {
            text += fmt::format(" [{}]={:#x}", data + i, w[data + i]);
        }
        LOG_INFO(Service, "nx2:vi2 diag request {} ({} data words, present #{}):{}{}", command,
                 w[1] & 0x3FFU, m_presents, text,
                 m_diag.requests.size() == 256 ? " (further new requests not logged)" : "");
    }

    static s64 SteadyNs(std::chrono::steady_clock::time_point time) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
    }

    // EDEN_NX2_SLOW_FRAME_MS: what happened since the previous present, when it came late.
    void LogSlowFrame(long long frame_us, long long fence_us, long long composite_us,
                      s64 frame_start) {
        namespace Slow = Common::Nx2SlowFrame;
        const std::string timeline =
            Common::Nx2FrameTimeline::On()
                ? Common::Nx2FrameTimeline::Take(frame_start, frame_start + frame_us * 1000)
                : std::string{};
        const auto [c, gpu_waits] = Slow::Take();
        const auto by_format = Slow::TakeCpuUnswizzleByFormat();
        const auto cpu = Common::Nx2CpuLoad::Take();
        const Slow::JitCounts jit = Slow::g_take_jit ? Slow::g_take_jit() : Slow::JitCounts{};
        if (static_cast<u64>(frame_us) <= Slow::ThresholdUs()) {
            return;
        }
        const auto get = [&](Slow::Counter counter) { return c[static_cast<size_t>(counter)]; };
        std::string wait_sources;
        for (size_t i = 0; i < gpu_waits.size(); ++i) {
            if (i != static_cast<size_t>(Slow::GpuWaitSource::Fence) && gpu_waits[i]) {
                wait_sources += fmt::format(" {} {:.2f}", Slow::gpu_wait_names[i],
                                            static_cast<double>(gpu_waits[i]) / 1e6);
            }
        }
        // The formats with the most MB unswizzled on the CPU.
        std::string formats;
        {
            std::array<size_t, 256> order{};
            for (size_t i = 0; i < order.size(); ++i) {
                order[i] = i;
            }
            std::partial_sort(order.begin(), order.begin() + 4, order.end(),
                              [&](size_t a, size_t b) { return by_format[a] > by_format[b]; });
            for (size_t i = 0; i < 4 && by_format[order[i]] != 0; ++i) {
                formats += fmt::format(
                    "{}{} {:.1f} MB", formats.empty() ? ": " : ", ",
                    order[i] < VideoCore::Surface::MaxPixelFormat
                        ? fmt::format("{}", static_cast<VideoCore::Surface::PixelFormat>(order[i]))
                        : fmt::format("format {}", order[i]),
                    static_cast<double>(by_format[order[i]]) / (1 << 20));
            }
        }
        const auto ms = [&](Slow::Counter counter) {
            return static_cast<double>(get(counter)) / 1e6;
        };
        if (get(Slow::Counter::GpfifoComputeTripleNs) || get(Slow::Counter::GpfifoComputeMacroNs) ||
            get(Slow::Counter::GpfifoOtherListNs) || get(Slow::Counter::GpfifoMaxwellNs) ||
            get(Slow::Counter::GpfifoInlineNs)) {
            LOG_INFO(Service,
                     "GPFIFO costs for frame #{} (ms): 0xe74 triple {:.3f}, other compute macro "
                     "{:.3f}, other list {:.3f}, Maxwell parameters {:.3f}, inline parameters {:.3f}",
                     m_presents, ms(Slow::Counter::GpfifoComputeTripleNs),
                     ms(Slow::Counter::GpfifoComputeMacroNs), ms(Slow::Counter::GpfifoOtherListNs),
                     ms(Slow::Counter::GpfifoMaxwellNs), ms(Slow::Counter::GpfifoInlineNs));
        }
        LOG_INFO(Service,
                 "nx2 slow frame: {:.1f} ms (present #{}) | present wait {:.1f} ms composite {:.1f} "
                 "ms | images +{} ({:.1f} ms) -{} upload {:.1f} MB ({:.1f} ms, {:.1f} MB unswizzled on "
                 "the CPU{}; staging {:.1f} ms, read {:.1f} ms, unswizzle {:.1f} ms, record {:.1f} "
                 "ms; {:.1f} MB as zeros: zero check {:.1f} ms, zero fill {:.1f} ms) | host GPU waits {} {:.1f} ms (max {:.1f}), worker waits {} {:.1f} ms (max "
                 "{:.1f}) | background fence {} {:.2f} ms (max {:.2f}) | pipelines {} lower "
                 "{:.1f} ms driver {:.1f} ms | back drains {} {:.1f} ms (max {:.1f}) | read "
                 "flushes {} {:.1f} ms (max {:.1f}) | file reads {} {:.1f} MB {:.1f} ms (throttle "
                 "{:.1f} ms) | jit {} blocks {:.1f} ms ({} compiled before on the same core, {} on "
                 "another), {} cache clears, {} ranges invalidated, {} fastmem faults recompiled"
                 " | GPU waits by source (ms){} | direct buffer read waits {:.2f} ms"
                 " | accelerated reads >=1 MiB {:.1f} MiB in {:.2f} ms"
                 " | {} draws {} dispatches {} render passes, uploads {} ahead, {} copies in order "
                 "({} ended a pass) | back idle {:.1f} ms, Reflex {:.1f} ms, FPS limit "
                 "{:.1f} ms | front idle {:.1f} ms, held {:.1f} ms"
                 " | CPU time of {:.0f} ms: Dozer {:.1f}, others {:.1f}; front on a core {:.1f}, "
                 "back {:.1f} (slept {:.1f} for the front); clock probe {:.2f} us, cache probe "
                 "{:.2f} us | write traps set {} {:.2f} ms, taken off {} {:.2f} ms"
                 " | made {} decode images {:.2f} ms, {} staging buffers {:.2f} ms"
                 " | others on the front's core {:.1f} ms, on the back's {:.1f} ms"
                 " | back waits for GPURender {} {:.1f} ms (max {:.1f})",
                 static_cast<double>(frame_us) / 1e3, m_presents,
                 static_cast<double>(fence_us) / 1e3, static_cast<double>(composite_us) / 1e3,
                 get(Slow::Counter::ImagesCreated), ms(Slow::Counter::ImageCreateNs),
                 get(Slow::Counter::ImagesDeleted),
                 static_cast<double>(get(Slow::Counter::UploadBytes)) / (1 << 20),
                 ms(Slow::Counter::UploadNs),
                 static_cast<double>(get(Slow::Counter::CpuUnswizzleBytes)) / (1 << 20), formats,
                 ms(Slow::Counter::UploadStagingNs), ms(Slow::Counter::UploadReadNs),
                 ms(Slow::Counter::UploadUnswizzleNs), ms(Slow::Counter::UploadRecordNs),
                 static_cast<double>(get(Slow::Counter::ZeroUploadBytes)) / (1 << 20),
                 ms(Slow::Counter::UploadZeroScanNs), ms(Slow::Counter::UploadFillNs),
                 get(Slow::Counter::GpuWaits), ms(Slow::Counter::GpuWaitNs),
                 ms(Slow::Counter::GpuWaitMaxNs), get(Slow::Counter::WorkerWaits),
                 ms(Slow::Counter::WorkerWaitNs), ms(Slow::Counter::WorkerWaitMaxNs),
                 get(Slow::Counter::FenceWaits),
                 static_cast<double>(gpu_waits[static_cast<size_t>(Slow::GpuWaitSource::Fence)]) / 1e6,
                 ms(Slow::Counter::FenceWaitMaxNs),
                 get(Slow::Counter::Pipelines), ms(Slow::Counter::LowerNs),
                 ms(Slow::Counter::DriverNs), get(Slow::Counter::Drains),
                 ms(Slow::Counter::DrainNs), ms(Slow::Counter::DrainMaxNs),
                 get(Slow::Counter::ReadFlushes), ms(Slow::Counter::ReadFlushNs),
                 ms(Slow::Counter::ReadFlushMaxNs), get(Slow::Counter::FsReads),
                 static_cast<double>(get(Slow::Counter::FsReadBytes)) / (1 << 20),
                 ms(Slow::Counter::FsReadNs), ms(Slow::Counter::FsThrottleNs), jit.blocks,
                 static_cast<double>(jit.ns) / 1e6, jit.again, jit.other_jit, jit.clears,
                 jit.ranges, get(Slow::Counter::FastmemRecompiles), wait_sources,
                 ms(Slow::Counter::ReadTickNs),
                 static_cast<double>(get(Slow::Counter::LargeReadBytes)) / (1 << 20),
                 ms(Slow::Counter::LargeReadNs), get(Slow::Counter::Draws),
                 get(Slow::Counter::Dispatches), get(Slow::Counter::RenderPasses),
                 get(Slow::Counter::UploadsAhead), get(Slow::Counter::CopiesInOrder),
                 get(Slow::Counter::CopyPassEnds), ms(Slow::Counter::BackIdleNs),
                 ms(Slow::Counter::ReflexNs), ms(Slow::Counter::LimiterNs),
                 ms(Slow::Counter::FrontIdleNs), ms(Slow::Counter::FrontHeldNs),
                 cpu.capacity_ms, cpu.process_ms, cpu.other_ms, cpu.front_ms, cpu.back_ms,
                 ms(Slow::Counter::BackSleepNs), cpu.clock_us, cpu.cache_us,
                 get(Slow::Counter::ProtectClose), ms(Slow::Counter::ProtectCloseNs),
                 get(Slow::Counter::ProtectOpen), ms(Slow::Counter::ProtectOpenNs),
                 get(Slow::Counter::DecodeImages), ms(Slow::Counter::DecodeImageNs),
                 get(Slow::Counter::StagingMade), ms(Slow::Counter::StagingMadeNs),
                 cpu.front_core_other_ms, cpu.back_core_other_ms, get(Slow::Counter::BackJoins),
                 ms(Slow::Counter::BackJoinNs), ms(Slow::Counter::BackJoinMaxNs));
        if (!timeline.empty()) {
            LOG_INFO(Service, "nx2 slow frame timeline (present #{}, ms after the previous one): {}",
                     m_presents, timeline);
        }
    }

    void DiagPresent(const u32* w, std::chrono::steady_clock::time_point entered,
                     std::chrono::steady_clock::time_point waited,
                     std::chrono::steady_clock::time_point composited,
                     std::chrono::steady_clock::time_point paced) {
        const auto to_us = [](auto d) -> long long {
            return std::chrono::duration_cast<std::chrono::microseconds>(d).count();
        };
        // Words that change every present: 4 the slot (only its low byte is written, the rest is
        // stale message data), 5 the image, 18 a counter (Donkey Kong Bananza cycles it through
        // 0x11-0x18, which used up the change lines in a few seconds), 22 and 24 the fence.
        const auto per_frame = [](u32 i) { return i == 4 || i == 5 || i == 18 || i == 22 || i == 24; };
        std::scoped_lock lk{m_diag.mutex};
        auto& d = m_diag;
        const bool first = d.last_entered == std::chrono::steady_clock::time_point{};
        const long long interval_us = first ? 0 : to_us(entered - d.last_entered);
        const long long shown_us = first ? 0 : to_us(paced - d.last_paced);
        d.last_entered = entered;
        d.last_paced = paced;
        u32 changed = 0; // bit i: word i differs from the previous request
        for (u32 i = 2; i < 26; ++i) {
            if (per_frame(i)) {
                continue;
            }
            if (d.have_words && w[i] != d.words[i]) {
                changed |= 1U << i;
            }
            if (d.value_counts[i] <= 6) {
                const auto seen = std::span{d.values[i]}.first((std::min<std::size_t>)(d.value_counts[i], 6));
                if (std::ranges::find(seen, w[i]) == seen.end()) {
                    if (d.value_counts[i] < 6) {
                        d.values[i][d.value_counts[i]] = w[i];
                    }
                    ++d.value_counts[i];
                }
            }
        }
        if ((changed != 0 || !d.have_words) && d.change_lines < 200) {
            ++d.change_lines;
            std::string text;
            for (u32 i = 2; i < 26; ++i) {
                text += fmt::format(" {}[{}]={:#x}", (changed >> i) & 1 ? "*" : "", i, w[i]);
            }
            LOG_INFO(Service, "nx2:vi2 diag present #{}, {:.1f} ms after the previous one (shown {:.1f} ms):{}{}",
                     m_presents, interval_us / 1000.0, shown_us / 1000.0, text,
                     d.change_lines == 200 ? " (further changes only in the word value lists)" : "");
        }
        for (u32 i = 6; i <= 21; ++i) {
            if (per_frame(i) || ((d.unwatched >> i) & 1) != 0) {
                continue;
            }
            auto& seen = d.seen[i];
            if (std::ranges::find(seen, w[i]) != seen.end()) {
                continue;
            }
            if (seen.size() >= 32) {
                d.unwatched |= 1U << i;
                seen = {};
                LOG_INFO(Service,
                         "nx2:vi2 diag present #{}: word {} took more than 32 values, no "
                         "longer watched for new ones",
                         m_presents, i);
                continue;
            }
            seen.push_back(w[i]);
            if (m_presents > 200 && d.have_words && d.new_value_lines < 50) {
                ++d.new_value_lines;
                LOG_INFO(Service, "nx2:vi2 diag present #{}: word {} new value {:#x} -> {:#x}{}",
                         m_presents, i, d.words[i], w[i],
                         d.new_value_lines == 50 ? " (further new values not logged)" : "");
            }
        }
        std::copy(w, w + 26, d.words.begin());
        d.have_words = true;
        if ((m_presents % 600) == 0) {
            std::string text;
            for (u32 i = 2; i < 26; ++i) {
                if (per_frame(i) || d.value_counts[i] == 0) {
                    continue;
                }
                text += fmt::format(" [{}]={{", i);
                for (u32 j = 0; j < (std::min<u32>)(d.value_counts[i], 6); ++j) {
                    text += fmt::format("{}{:#x}", j != 0 ? "," : "", d.values[i][j]);
                }
                text += d.value_counts[i] > 6 ? ",...}" : "}";
            }
            LOG_INFO(Service, "nx2:vi2 diag present #{} word values so far:{}", m_presents, text);
        }
        if (!first) {
            const std::size_t bucket = shown_us < 17'000   ? 0
                                       : shown_us < 25'000 ? 1
                                       : shown_us < 34'000 ? 2
                                       : shown_us < 50'000 ? 3
                                                           : 4;
            const bool none = d.shown[0] + d.shown[1] + d.shown[2] + d.shown[3] + d.shown[4] == 0;
            ++d.shown[bucket];
            d.min_us = none ? shown_us : (std::min)(d.min_us, shown_us);
            d.max_us = none ? shown_us : (std::max)(d.max_us, shown_us);
        }
        ++d.presents;
        ++d.intervals[PresentInterval(w)];
        const u32 interval_word =
            PresentIntervalSource().word != 0 ? PresentIntervalSource().word : 12;
        {
            const u32 value = w[interval_word];
            const auto kinds = std::span{d.interval_words}.first(d.interval_word_kinds);
            if (const auto it = std::ranges::find(kinds, value, &std::pair<u32, u32>::first);
                it != kinds.end()) {
                ++it->second;
            } else if (d.interval_word_kinds < d.interval_words.size()) {
                d.interval_words[d.interval_word_kinds++] = {value, 1};
            } else {
                ++d.interval_word_other;
            }
        }
        d.fence_us += to_us(waited - entered);
        d.pace_us += to_us(paced - composited);
        const bool busy_tracked = VideoCommon::Nx2BusyClock::Tracked();
        if (d.second == std::chrono::steady_clock::time_point{}) {
            d.second = paced;
            d.busy_ticks = busy_tracked ? VideoCommon::Nx2BusyClock::Ticks() : 0;
        } else if (paced - d.second >= std::chrono::seconds{1}) {
            const u32 ticks = m_vsync->ticks.load(std::memory_order_relaxed);
            std::string calls;
            for (const auto& [command, count] : d.calls) {
                calls += fmt::format(" {}x{}", command, count);
            }
            std::string busy = "-";
            if (busy_tracked) {
                const u64 busy_ticks = VideoCommon::Nx2BusyClock::Ticks();
                busy = fmt::format("{:.1f}", static_cast<double>(busy_ticks - d.busy_ticks) * 1000.0 /
                                                 Common::WallClock::GPUTickFreq);
                d.busy_ticks = busy_ticks;
            }
            std::string interval_words = fmt::format(", word {}", interval_word);
            for (u32 i = 0; i < d.interval_word_kinds; ++i) {
                interval_words +=
                    fmt::format(" {:#x}:{}", d.interval_words[i].first, d.interval_words[i].second);
            }
            if (d.interval_word_other != 0) {
                interval_words += fmt::format(" other:{}", d.interval_word_other);
            }
            LOG_INFO(Service,
                     "nx2:vi2 diag {:.2f} s: {} presents, shown <17 ms {}, 17-25 {}, 25-34 {}, 34-50 {}, "
                     ">50 {} (min {:.1f}, max {:.1f} ms), fence wait {:.2f} ms, pacing {:.2f} ms avg, "
                     "requested interval 1x{} 2x{} 3x{} 4x{}, gpu busy {} ms, vsync ticks {}, "
                     "vi2 calls{}{}{}",
                     to_us(paced - d.second) / 1e6, d.presents, d.shown[0], d.shown[1], d.shown[2],
                     d.shown[3], d.shown[4], d.min_us / 1000.0, d.max_us / 1000.0,
                     d.fence_us / 1000.0 / d.presents, d.pace_us / 1000.0 / d.presents,
                     d.intervals[1], d.intervals[2], d.intervals[3], d.intervals[4], busy,
                     ticks - d.vsync_ticks, calls,
                     GetReplies() != nullptr
                         ? fmt::format(", reply v{}", GetReplies()->version.load(std::memory_order_relaxed))
                         : std::string{},
                     interval_words);
            d.vsync_ticks = ticks;
            d.interval_word_kinds = 0;
            d.interval_word_other = 0;
            d.second = paced;
            d.shown = {};
            d.intervals = {};
            d.presents = 0;
            d.fence_us = 0;
            d.pace_us = 0;
            d.calls.clear();
        }
    }

    void WaitForFrame(u32 fence_id, u32 fence_value) {
        if (fence_id >= 192) {
            return;
        }
        auto& syncpoints = system.Host1x().GetSyncpointManager();
        const auto start = std::chrono::steady_clock::now();
        // Long enough to cover shader/pipeline compile stalls: a game that gets more than a few
        // command buffers ahead misses the equal-value gates its other channels acquire.
        const auto deadline = start + std::chrono::milliseconds{4000};
        if (!syncpoints.IsReadyGuest(fence_id, fence_value)) {
            // Woken by the GPU thread as it reaches the fence. Polling with 200 us sleeps slept
            // about 1 ms per check on Windows, added to every frame. An action left registered
            // after a timeout fires later on a state nobody waits on.
            struct Wake {
                std::mutex mutex;
                std::condition_variable cv;
                bool done{};
            };
            auto wake = std::make_shared<Wake>();
            syncpoints.RegisterGuestAction(fence_id, fence_value, [wake] {
                {
                    std::scoped_lock lk{wake->mutex};
                    wake->done = true;
                }
                wake->cv.notify_all();
            });
            std::unique_lock lk{wake->mutex};
            while (!wake->done && system.IsPoweredOn() &&
                   std::chrono::steady_clock::now() < deadline) {
                wake->cv.wait_for(lk, std::chrono::milliseconds{50});
            }
        }
        if (!syncpoints.IsReadyGuest(fence_id, fence_value) && m_wait_timeouts++ < 64) {
            LOG_WARNING(Service, "nx2:vi2 present #{} fence ({}, {}) not reached in 4 s (now {})",
                        m_presents, fence_id, fence_value, syncpoints.GetGuestSyncpointValue(fence_id));
        }
        if (m_presents <= 8 || (m_presents % 600) == 0) {
            LOG_INFO(Service, "nx2:vi2 present #{} fence ({}, {}) now {}, waited {} us",
                     m_presents, fence_id, fence_value, syncpoints.GetGuestSyncpointValue(fence_id),
                     std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now() - start)
                         .count());
        }
    }

    // Shows a presented native image: word 5 is the image id, ~word 22 / word 24 the GPU fence
    // (syncpoint, value) to wait for (layout from changes.patch), words 6 and 7 the crop corners
    // and word 8 its flags (bit 1: the crop is set, Nx2PresentCrop; bit 18: vertical flip). The image is a block-linear
    // surface in the console's native GOB layout at GPU address == CPU address.
    // Whether a composite was requested; on_composited then runs once the renderer has done it.
    bool Composite(u32 image_id, u32 fence_id, u32 fence_value, u32 crop_origin, u32 crop_end,
                   u32 flags, std::function<void()> on_composited) {
        u64 address{};
        Nx2ImageLayout layout{};
        Nx2NativeImageFormat image_format{};
        u32 image_word7{};
        {
            std::scoped_lock lk{m_objects->mutex};
            const auto image = m_objects->images.find(image_id);
            if (image == m_objects->images.end()) {
                return false;
            }
            const auto memory = m_objects->memories.find(image->second.memory);
            if (memory == m_objects->memories.end() || memory->second.address == 0) {
                return false;
            }
            address = memory->second.address;
            layout = Nx2CalculateImageLayout(image->second.preference.data());
            image_format = static_cast<Nx2NativeImageFormat>(image->second.preference[6]);
            image_word7 = image->second.preference[7];
        }
        const auto device = Nvidia::Devices::Nx2GpuMemoryRegistry::Get().DeviceAddressOf(address);
        if (!device) {
            LOG_WARNING(Service, "nx2:vi2 present: image {} at {:#x} has no device mapping",
                        image_id, address);
            return false;
        }
        u32 crop_width = layout.width;
        u32 crop_height = layout.height;
        // The game's own crop: Bananza handheld draws into a part of a larger present image.
        const auto present_crop = Nx2PresentCrop(crop_origin, crop_end, flags, layout.width,
                                                 layout.height);
        const bool has_present_crop = (flags & 2) != 0;
        // Mario Kart World draws into the top-left corner of its present images: 2560x1440 docked
        // (in 3840x2160 images), 1920x1080 handheld. It keeps its docked images after a switch to
        // handheld, and showing all of them put the frame in a corner with stale docked frames
        // around it.
        if (!has_present_crop && DrawsIntoPresentCorner()) {
            if (!Settings::IsDockedMode()) {
                crop_width = (std::min)(crop_width, 1920U);
                crop_height = (std::min)(crop_height, 1080U);
            } else if (layout.width == 3840 && layout.height == 2160) {
                crop_width = 2560;
                crop_height = 1440;
            }
        }
        static const u32 env_crop_w = [] {
            const char* v = std::getenv("EDEN_NX2_CROP_WIDTH");
            return v ? static_cast<u32>(std::strtoul(v, nullptr, 10)) : 0U;
        }();
        static const u32 env_crop_h = [] {
            const char* v = std::getenv("EDEN_NX2_CROP_HEIGHT");
            return v ? static_cast<u32>(std::strtoul(v, nullptr, 10)) : 0U;
        }();
        Common::Rectangle<int> crop{0, 0, static_cast<int>(crop_width),
                                    static_cast<int>(crop_height)};
        if (has_present_crop) {
            crop = present_crop;
        }
        if (env_crop_w != 0 && env_crop_h != 0) {
            crop = {0, 0, static_cast<int>(env_crop_w), static_cast<int>(env_crop_h)};
        }
        const u64 shown = (u64{layout.width} << 48) | (u64{layout.height} << 32) |
                          (static_cast<u64>(crop.GetWidth()) << 16) | crop.GetHeight();
        if (shown != m_shown_layout) {
            m_shown_layout = shown;
            LOG_INFO(Service, "nx2:vi2 composite image {} layout {}x{}, crop ({},{})-({},{}) "
                     "metadata {:08x} {:08x} {:08x}", image_id, layout.width, layout.height,
                     crop.left, crop.top, crop.right, crop.bottom, crop_origin, crop_end, flags);
        }
        std::vector<Tegra::FramebufferConfig> layers{Tegra::FramebufferConfig{
            .address = *device,
            .offset = 0,
            .width = layout.width,
            .height = layout.height,
            .stride = static_cast<u32>(
                layout.pitch / (image_format == Nx2NativeImageFormat::Rgba16Float ? 8 : 4)),
            .allocation_size = layout.size,
            .block_height_log2 = layout.block_height_log2 >= 3
                                     ? std::make_optional(layout.block_height_log2 - 3)
                                     : std::nullopt,
            .pixel_format = image_format == Nx2NativeImageFormat::Rgba16Float
                                ? android::PixelFormat::RgbaFp16
                            : image_format == Nx2NativeImageFormat::Rgb10A2
                                ? android::PixelFormat::Rgba1010102
                                : android::PixelFormat::Rgba8888,
            .transform_flags = Nx2PresentTransform(flags),
            .crop_rect = crop,
            .blending = Tegra::BlendMode::Opaque,
            .native_tiling = true,
            .color_space = Nx2NativeImageColorSpace(image_format, m_told_hdr.load()),
            .linear_unit_luminance = image_format == Nx2NativeImageFormat::Rgba16Float
                                         ? static_cast<u16>((image_word7 >> 8) & 0xFFFF)
                                         : u16{},
        }};
        std::vector<Nvidia::NvFence> fences;
        if (fence_id < 192) {
            fences.push_back({static_cast<s32>(fence_id), fence_value});
        }
        system.GPU().RequestComposite(std::move(layers), std::move(fences),
                                      std::move(on_composited));
        CaptureFrame();
        DumpRanges();
        system.SpeedLimiter().DoSpeedLimiting(system.CoreTiming().GetGlobalTimeUs());
        system.GetPerfStats().EndSystemFrame();
        system.GetPerfStats().BeginSystemFrame();
        return true;
    }

    // EDEN_NX2_FRAME_CAPTURE=<dir>: every 120th present, save what the renderer shows as
    // nx2-frame-<n>.tga in <dir> (lets hidden test runs check the output; idea from changes.patch).
    void CaptureFrame() {
        static const char* const directory = std::getenv("EDEN_NX2_FRAME_CAPTURE");
        if (directory == nullptr || (m_presents % 120) != 1 || m_capture_pending->exchange(true)) {
            return;
        }
        const auto layout = Layout::DefaultFrameLayout(1280, 720);
        auto pixels = std::make_shared<std::vector<u8>>(layout.width * layout.height * 4);
        const std::string path =
            fmt::format("{}/nx2-frame-{:05}.tga", directory, m_presents);
        auto pending = m_capture_pending; // the screenshot callback can outlive the session
        system.GPU().Renderer().RequestScreenshot(
            pixels->data(),
            [pixels, layout, path, pending](bool invert_y) {
                std::array<u8, 18> header{};
                header[2] = 2; // uncompressed true colour
                header[12] = static_cast<u8>(layout.width);
                header[13] = static_cast<u8>(layout.width >> 8);
                header[14] = static_cast<u8>(layout.height);
                header[15] = static_cast<u8>(layout.height >> 8);
                header[16] = 32;
                // Descriptor bit 5: rows top to bottom. invert_y means the data is bottom-up.
                header[17] = invert_y ? 0x08 : 0x28;
                if (std::FILE* file = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(header.data(), 1, header.size(), file);
                    std::fwrite(pixels->data(), 1, pixels->size(), file);
                    std::fclose(file);
                }
                pending->store(false);
            },
            layout);
    }

    // EDEN_NX2_DUMP=<present>:<hex address>:<hex size>[,<hex address>:<hex size>...]: at that
    // present, flush those GPU ranges back from the host GPU and save their bytes as
    // nx2-dump-<address>.bin in the EDEN_NX2_FRAME_CAPTURE directory (to inspect what a pass
    // rendered, e.g. a 3D volume, offline).
    void DumpRanges() {
        static const std::string spec = [] {
            const char* text = std::getenv("EDEN_NX2_DUMP");
            return text ? std::string{text} : std::string{};
        }();
        if (spec.empty() || m_presents != std::strtoull(spec.c_str(), nullptr, 10)) {
            return;
        }
        const char* const directory = std::getenv("EDEN_NX2_FRAME_CAPTURE");
        size_t position = spec.find(':');
        while (position != std::string::npos) {
            char* end{};
            const u64 address = std::strtoull(spec.c_str() + position + 1, &end, 16);
            const u64 size = *end == ':' ? std::strtoull(end + 1, &end, 16) : 0;
            position = spec.find(',', position + 1); // the next "address:size"
            const std::string path = fmt::format("{}/nx2-dump-{:x}.bin", directory ? directory : ".", address);
            // On the GPU thread: waiting for it here can deadlock with a GPU wait on this present.
            static_cast<void>(system.GPU().RunOnGpuThread([&system = system, address, size, path] {
                std::vector<u8> bytes(size);
                for (u64 current = address; current < address + size;) {
                    const u64 chunk = std::min((current | 0xfff) + 1, address + size) - current;
                    if (const auto device = Nvidia::Devices::Nx2GpuMemoryRegistry::Get().DeviceAddressOf(current)) {
                        system.GPU().Renderer().ReadRasterizer()->FlushRegion(*device, chunk);
                        system.Host1x().MemoryManager().ReadBlock(*device, bytes.data() + (current - address), chunk);
                    }
                    current += chunk;
                }
                if (std::FILE* file = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(bytes.data(), 1, bytes.size(), file);
                    std::fclose(file);
                }
                LOG_INFO(Service, "nx2: dumped {:#x} bytes at {:#x} to {}", size, address, path);
            }));
        }
    }

    // 212(u64 client token): u64 mask of the buffer slots the client may acquire. The auto stub's
    // zero mask left the client no buffer and it tore its display down.
    void GetClientAvailability(HLERequestContext& ctx) {
        constexpr u64 AvailableSlots = 0x7fff;
        TipcReplyWords(ctx, {static_cast<u32>(AvailableSlots), static_cast<u32>(AvailableSlots >> 32)});
    }

    // 228(u64 token, u32 slot): return a buffer without presenting it.
    void CancelClientBuffer(HLERequestContext& ctx) {
        constexpr u64 AvailableSlots = 0x7fff;
        TipcReplyWords(ctx, {static_cast<u32>(AvailableSlots),
                             static_cast<u32>(AvailableSlots >> 32), 0, 0, 0, 0});
    }

    void ReturnOne(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:vi2 TIPC {}, returning 1", ctx.GetCommand());
        TipcReplyWords(ctx, {1});
    }

    // The same reply as the auto stub (success, no data), without its log lines.
    void SucceedQuietly(HLERequestContext& ctx) {
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // The HDR output the guest is told about: the HDR settings combined with the state of the
    // monitor showing the game (on Windows: Windows HDR on, the EDID peak, the SDR content
    // brightness), and HDR only while the host swapchain really presents HDR. Bananza asks every
    // frame, so a change needs no notification. m_logged_hdr_output keeps the last answer.
    Common::HdrOutput HostHdrOutput() {
        auto& monitor = Common::DisplayHdrMonitor::Instance();
        monitor.Watch(system.GPU().Renderer().GetRenderWindow().GetWindowInfo().render_surface);
        const auto display = monitor.Current();
        const bool vulkan =
            Settings::values.renderer_backend.GetValue() == Settings::RendererBackend::Vulkan;
        auto output = Common::ResolveGuestHdrOutput(
            display, vulkan ? Settings::values.hdr_mode.GetValue() : Settings::HdrMode::Off,
            Settings::values.hdr_peak_luminance.GetValue(),
            Settings::values.hdr_reference_white.GetValue(), monitor.PresentingHdr());
        static Common::Nx2Switch::Cache<bool> force_sdr_cache;
        const bool force_sdr = force_sdr_cache.Get([] {
            const char* const value = Common::Nx2Switch::GetEnv("EDEN_NX2_FORCE_SDR_STATUS");
            return value != nullptr && value[0] == '1';
        });
        if (force_sdr) {
            output.enabled = false;
        }
        const u64 logged = (u64{output.enabled} << 32) | (u64{output.peak_luminance} << 16) |
                           output.reference_white;
        if (logged != m_logged_hdr_output) {
            m_logged_hdr_output = logged;
            LOG_INFO(Service,
                     "nx2:vi2 HDR status: {} peak {} nits, reference white {} nits (display: {}, "
                     "swapchain: {})",
                     output.enabled ? "HDR" : "SDR", output.peak_luminance, output.reference_white,
                     display ? fmt::format("hdr={} max {} nits, SDR white {} nits",
                                           display->hdr_enabled, display->max_luminance,
                                           display->sdr_white_level)
                             : std::string{"no host query"},
                     monitor.PresentingHdr() ? "HDR" : "SDR");
        }
        return output;
    }

    // nn::vi2::QueryDisplayRefreshRate(display name): u64 mode bit (1 = 60 Hz, 2 = 120 Hz).
    void QueryDisplayRefreshRate(HLERequestContext& ctx) {
        TipcReplyWords(ctx, {1, 0});
    }

    // nn::vi2::QueryDisplayHdrPaperWhite(display name): u16 reference white in nits.
    void QueryDisplayHdrPaperWhite(HLERequestContext& ctx) {
        TipcReplyWords(ctx, {HostHdrOutput().reference_white});
    }

    // nn::vi2::QueryDisplayHdrStatus(display name): u64 output format (1 = SDR, 2 = HDR), u16
    // peak luminance in nits. The sdk fails the query on any other format.
    void QueryDisplayHdrStatus(HLERequestContext& ctx) {
        const auto output = HostHdrOutput();
        m_told_hdr = output.enabled;
        TipcReplyWords(ctx, {output.enabled ? 2U : 1U, 0, output.peak_luminance});
    }

    // nn::vi2::GetBufferMaxResolution(display name): returns mode 4 docked / 2 handheld instead of
    // auto-stubbing to 0.
    void GetBufferMaxResolution(HLERequestContext& ctx) {
        const auto* packet = ctx.CommandBuffer();
        const u64 name = u64{packet[2]} | (u64{packet[3]} << 32);
        constexpr u64 DefaultDisplay = 0x00746c7561666564ULL; // "default"
        Result result = Kernel::ResultInvalidCombination;
        u64 mode{};
        if (packet[0] == 0x7a && packet[1] == 2) {
            result = Result{ErrorModule::VI, 7};
            if (name == DefaultDisplay) {
                static const char* forced = std::getenv("EDEN_VI2_MAX_RESOLUTION_MODE");
                mode = forced ? std::strtoull(forced, nullptr, 0) : Settings::IsDockedMode() ? 4 : 2;
                result = ResultSuccess;
            }
        }
        IPC::ResponseBuilder rb{ctx, 4};
        rb.Push(result.raw);
        rb.Push(mode);
        LOG_INFO(Service, "nx2:vi2 106 GetBufferMaxResolution name={:#x} docked={} result={:#x} mode={}",
                 name, Settings::IsDockedMode(), result.raw, mode);
    }

    // 107 with EDEN_NX2_DK_DYN applied: VRR supported (Nx2DkDynPace::VrrReply). Auto-stubbed (an
    // empty success: no VRR) otherwise.
    void ReportVrrSupported(HLERequestContext& ctx) {
        if (!m_vrr_reported) {
            m_vrr_reported = true;
            LOG_INFO(Service, "nx2:vi2 107: VRR supported, reply {} (EDEN_NX2_DK_DYN applied)",
                     Nx2Vi2Reply::FormatWords(std::vector<u32>(Nx2DkDynPace::VrrReply.begin(),
                                                               Nx2DkDynPace::VrrReply.end())));
        }
        TipcReplyWords(ctx, Nx2DkDynPace::VrrReply);
    }

    // EDEN_NX2_DK_DYN applied (Nx2DkDynPace::PaceOne): set as the session opens.
    bool m_pace_one{};

    // True while nvdec decodes VP9 (a frame within the last 100 ms): the vblank pacing sleeps
    // wholly in the guest kernel then.
    static bool Vp9Playing() {
        return Core::Nx2Vp9Playing();
    }

    // The patch applied to the application (Nx2DkDynPace::ReportVrr): EDEN_NX2_OSD's speed model.
    bool m_dk_dyn_applied{};
    bool m_pace_one_logged{};
    bool m_vrr_reported{};

    // EDEN_NX2_VI2_REPLY_FILE / EDEN_NX2_VI2_REPLY (off by default): replies from a table that may
    // change while the game runs (nx2_vi2_reply.h), shared by every vi2 session. Null when off.
    struct Replies {
        std::mutex mutex;
        Nx2Vi2Reply::Source source;
        std::atomic<u32> version{}; // for the PRESENT_DIAG line
        // Under mutex, filled as sessions open (RegisterReplies): commands answered from the table
        // and commands left to a handler of their own.
        bool session_opened{};
        std::set<u32> answered;
        std::set<u32> own_handler;
    };

    static void LogReplyUpdate(Replies& replies, const Nx2Vi2Reply::Source::Update& update) {
        using Kind = Nx2Vi2Reply::Source::Kind;
        const u32 version = replies.source.Version();
        if (update.kind == Kind::Loaded) {
            replies.version.store(version, std::memory_order_relaxed);
            LOG_INFO(Service, "nx2:vi2 reply table v{}: {}", version, update.message);
            const std::string unanswered =
                replies.session_opened
                    ? Nx2Vi2Reply::Unanswered(replies.source.GetTable(), replies.answered, replies.own_handler)
                    : std::string{};
            if (!unanswered.empty()) {
                LOG_WARNING(Service, "nx2:vi2 reply table v{}: {}", version, unanswered);
            }
        } else if (update.kind == Kind::Same) {
            LOG_INFO(Service, "nx2:vi2 reply file changed, same table (v{})", version);
        } else if (update.kind == Kind::Failed) {
            LOG_WARNING(Service, "nx2:vi2 reply table: {}; keeping v{}", update.message, version);
        }
    }

    static Replies* GetReplies() {
        static const std::unique_ptr<Replies> replies = []() -> std::unique_ptr<Replies> {
            const char* file = std::getenv("EDEN_NX2_VI2_REPLY_FILE");
            const char* text = std::getenv("EDEN_NX2_VI2_REPLY");
            if (file != nullptr && file[0] != '\0') {
                if (text != nullptr) {
                    LOG_WARNING(Service, "EDEN_NX2_VI2_REPLY ignored: EDEN_NX2_VI2_REPLY_FILE is set");
                }
                auto result = std::make_unique<Replies>();
                result->source = Nx2Vi2Reply::Source{std::filesystem::path{file}};
                LOG_INFO(Service, "EDEN_NX2_VI2_REPLY_FILE: nx2:vi2 replies from {} (checked at most once a second)",
                         file);
                LogReplyUpdate(*result, result->source.Poll(std::chrono::steady_clock::now()));
                return result;
            }
            if (text == nullptr || text[0] == '\0') {
                return nullptr;
            }
            auto parsed = Nx2Vi2Reply::ParseInline(text);
            if (!parsed.table) {
                LOG_WARNING(Service, "EDEN_NX2_VI2_REPLY=\"{}\": {}: off", text, parsed.error);
                return nullptr;
            }
            auto result = std::make_unique<Replies>();
            LogReplyUpdate(*result, result->source.Apply(std::move(*parsed.table)));
            return result;
        }();
        return replies.get();
    }

    // Commands below this without a handler answer from the table even when it lists them only
    // later (TIPC command numbers go up to 0xffef; vi2's seen so far up to 351).
    static constexpr u32 MaxTableCommand = 4096;

    // Answers from the table: Bananza's per-frame queries (104, 105: empty success before), its
    // setup queries (107, 261, 265, 267, 271, 351: auto-stubbed before) and any other command in
    // the table when the session opens that has no handler of its own.
    void RegisterReplies() {
        auto& replies = *GetReplies();
        std::set<u32> commands{104, 105, 107, 261, 265, 267, 271, 351};
        commands.insert(ReplyOwnCommands().begin(), ReplyOwnCommands().end());
        {
            std::scoped_lock lk{replies.mutex};
            for (const auto& entry : replies.source.GetTable()) {
                commands.insert(entry.first);
            }
        }
        std::vector<FunctionInfo> functions;
        std::set<u32> own;
        for (const u32 command : commands) {
            const auto it = handlers_tipc.find(command);
            if (it != handlers_tipc.end()) {
                if (ReplyOwnCommands().contains(command)) {
                    m_own_replaced.emplace(command, it->second);
                    handlers_tipc.erase(it);
                    functions.push_back({command, &INx2Vi2Session::ReplyOwnFromTable,
                                         "ReplyOwnFromTable (EDEN_NX2_VI2_REPLY_OWN)"});
                    continue;
                }
                if (command != 104 && command != 105) {
                    LOG_WARNING(Service, "nx2:vi2 reply table: {} has a handler of its own, not replaced", command);
                    own.insert(command);
                    continue;
                }
                handlers_tipc.erase(it);
            }
            functions.push_back({command, &INx2Vi2Session::ReplyFromTable, "ReplyFromTable (EDEN_NX2_VI2_REPLY)"});
        }
        // Every other command without a handler too, so a command the game has not sent before
        // answers from the table once a line for it is added while it runs: the auto stub's empty
        // success otherwise, as before. EDEN_NX2_VI2_DIAG marks its first call NEW.
        for (u32 command = 0; command < MaxTableCommand; ++command) {
            if (!commands.contains(command) && !handlers_tipc.contains(command)) {
                functions.push_back({command, &INx2Vi2Session::ReplyFromTable,
                                     "ReplyFromTable (EDEN_NX2_VI2_REPLY, no handler)"});
            }
        }
        RegisterHandlersTipc(functions.data(), functions.size());
        std::scoped_lock lk{replies.mutex};
        replies.session_opened = true;
        for (const auto& function : functions) {
            replies.answered.insert(function.expected_header);
        }
        replies.own_handler.insert(own.begin(), own.end());
    }

    // Success and the command's words; a command not in the table gets an empty success, the
    // reply it had before. Logs each command's first call and its first call after a change.
    void ReplyFromTable(HLERequestContext& ctx) {
        auto& replies = *GetReplies();
        const u32 command = ctx.GetCommand();
        std::optional<std::vector<u32>> words;
        {
            std::scoped_lock lk{replies.mutex};
            LogReplyUpdate(replies, replies.source.Poll(std::chrono::steady_clock::now()));
            if (const auto* reply = replies.source.Find(command)) {
                words = *reply;
            }
            if (replies.source.FirstCallSinceChange(command)) {
                LOG_INFO(Service, "nx2:vi2 reply v{}: {} -> {}", replies.source.Version(), command,
                         words ? Nx2Vi2Reply::FormatWords(*words) : "empty success (not in the table)");
            }
        }
        if (words) {
            TipcReplyWords(ctx, *words);
        } else {
            SucceedQuietly(ctx);
        }
    }

    // EDEN_NX2_VI2_REPLY_OWN=<commands> (off by default; needs EDEN_NX2_VI2_REPLY_FILE or
    // EDEN_NX2_VI2_REPLY): these commands keep their own handler but answer from the table when it
    // lists them, for the setup replies Bananza's display gets from guesses (1 and 3 return 1, 101
    // no data): "1,3,101". The handler still runs first (101 keeps its notification index), then
    // the table's words replace its reply; not listed, its reply as before. Never 11, 21, 31, 32
    // and 229: their replies carry handles, a buffer or a present.
    static const std::set<u32>& ReplyOwnCommands() {
        static const std::set<u32> commands = []() -> std::set<u32> {
            const char* text = std::getenv("EDEN_NX2_VI2_REPLY_OWN");
            if (text == nullptr || text[0] == '\0') {
                return {};
            }
            if (GetReplies() == nullptr) {
                LOG_WARNING(Service, "EDEN_NX2_VI2_REPLY_OWN needs EDEN_NX2_VI2_REPLY_FILE or "
                                     "EDEN_NX2_VI2_REPLY: off");
                return {};
            }
            auto parsed = Nx2Vi2Events::ParseCommandList(text);
            if (!parsed.error.empty()) {
                LOG_WARNING(Service, "EDEN_NX2_VI2_REPLY_OWN=\"{}\": {}: off", text, parsed.error);
                return {};
            }
            if (!parsed.refused.empty()) {
                LOG_WARNING(Service, "EDEN_NX2_VI2_REPLY_OWN: {} left out (their replies carry "
                                     "handles, a buffer or a present)",
                            fmt::join(parsed.refused, ", "));
            }
            if (!parsed.commands.empty()) {
                LOG_INFO(Service, "nx2:vi2 reply own (EDEN_NX2_VI2_REPLY_OWN): {} answer from the "
                                  "table when it lists them, after their own handler",
                         fmt::join(parsed.commands, ", "));
            }
            return std::move(parsed.commands);
        }();
        return commands;
    }

    // The handlers EDEN_NX2_VI2_REPLY_OWN wrapped, by command.
    std::map<u32, decltype(handlers_tipc)::mapped_type> m_own_replaced;

    void ReplyOwnFromTable(HLERequestContext& ctx) {
        auto& replies = *GetReplies();
        const u32 command = ctx.GetCommand();
        std::optional<std::vector<u32>> words;
        {
            std::scoped_lock lk{replies.mutex};
            LogReplyUpdate(replies, replies.source.Poll(std::chrono::steady_clock::now()));
            if (const auto* reply = replies.source.Find(command)) {
                words = *reply;
            }
            if (replies.source.FirstCallSinceChange(command)) {
                LOG_INFO(Service, "nx2:vi2 reply v{}: {} -> {} (EDEN_NX2_VI2_REPLY_OWN)",
                         replies.source.Version(), command,
                         words ? Nx2Vi2Reply::FormatWords(*words) + " instead of its own reply"
                               : std::string{"its own reply (not in the table)"});
            }
        }
        const auto own = m_own_replaced.find(command);
        if (own != m_own_replaced.end()) {
            handler_invoker(this, own->second.handler_callback, ctx);
        }
        if (words) {
            TipcReplyWords(ctx, *words);
        } else if (own == m_own_replaced.end()) {
            SucceedQuietly(ctx);
        }
    }

    // Must be < 8; nn::vi::detail::LayerHistory creates 7 timestamp recorders per layer.
    void GetTimestampRecorderCount(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:vi2 TIPC 5, returning 7");
        TipcReplyWords(ctx, {7});
    }

    // 53(B buffer, u32 recorder, u64 checkpoint bits, u64 max count): one u64 tick per checkpoint
    // bit, in bit order, then the u64 byte count written and a u8 "still pending". A present names
    // its recorder in word 18 (bits 0-3, recorder + 1). nn::vi::ListFrameHistory reports a frame as
    // shown only once its recorder has a tick, and Unreal's frame flip tracking waits for that:
    // Orbitals froze after the Unreal logo and aborted on its render fence timeout without it.
    // The recorder here is the client's index, so a present's word 18 less one. Every checkpoint
    // gets the present's tick, an approximation of the hardware's per-stage times.
    void GetRecordedTimestamps(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u32 recorder = w[5];
        const u64 checkpoints = (u64{w[6]} | (u64{w[7]} << 32)) & 0x1f;
        const u64 max_count = u64{w[8]} | (u64{w[9]} << 32);
        if (recorder >= m_recorded_ticks.size() || !m_recorded_ticks[recorder]) {
            TipcReplyWords(ctx, {0, 0, 1});
            return;
        }
        std::vector<u64> ticks((std::min<u64>)(std::popcount(checkpoints), max_count),
                               *m_recorded_ticks[recorder]);
        const size_t size = (std::min)(ticks.size() * sizeof(u64), ctx.GetWriteBufferSize(0)) &
                            ~size_t{7};
        if (size != 0) {
            ctx.WriteBufferB(ticks.data(), size, 0);
        }
        TipcReplyWords(ctx, {static_cast<u32>(size), 0, 0});
    }

    // 11: the notification event the SDK's render thread waits on while it tears a client down.
    // One event per session, signalled as bitmaps fill (201/202, 101/102); a fresh, never
    // signalled event per call left that thread blocked forever after 202.
    void GetNotificationEvent(HLERequestContext& ctx) {
        if (!m_notification_event) {
            const std::string name = fmt::format("nx2:vi2:Notify{}", m_events.size());
            m_notification_event = m_context.CreateEvent(std::string{name});
            m_events.push_back(m_notification_event);
            if (Vi2DiagEnabled()) {
                std::scoped_lock lk{m_vsync->mutex};
                auto& tracked = m_vsync->events.emplace_back();
                tracked.event = m_notification_event;
                tracked.on_vsync = false;
                tracked.name = fmt::format("{} (11)", name);
                tracked.calls_slot = Kernel::Nx2EventDiag::Track(&m_notification_event->GetReadableEvent());
            }
        }
        if (Vi2DiagEnabled()) {
            m_diag_event = m_notification_event;
        }
        if (AnyNotification()) {
            m_notification_event->Signal(system.Kernel());
            DiagSignalled(m_notification_event);
        }
        IPC::ResponseBuilder rb{ctx, 2, 1, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, m_notification_event->GetReadableEvent());
    }

    // 21(W: 32 u32 notification counts): hand them over and clear.
    void GetNotifications(HLERequestContext& ctx) {
        const auto size = std::min<std::size_t>(ctx.GetWriteBufferSize(), sizeof(m_notifications));
        if (Vi2DiagEnabled()) {
            DiagHandOver(size);
        }
        if (size != 0) {
            ctx.WriteBuffer(m_notifications.data(), size);
        }
        if (size >= sizeof(m_notifications)) {
            m_notifications.fill(0);
            if (m_notification_event) {
                if (Vi2DiagEnabled()) {
                    DiagClearHandedOver();
                } else {
                    m_notification_event->Clear(system.Kernel());
                }
            }
        }
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // 101(u64 display "default", u32 flags): remember which notification index this display owns.
    void OpenDisplay(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        m_display_notification = w[4];
        m_display_opened = true;
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
        if (NotifyOpenMode() == 1) {
            NotifyOpen("after 101");
        }
    }

    // EDEN_NX2_VI2_NOTIFY_OPEN (off by default): set the display's notification (101's index, 1
    // in Bananza) once, as a display that has news would: =1 right after 101, =2 at the first
    // present. Only 102 and 202 set notifications otherwise; the SDK may read this one as its
    // display going away (a teardown, a black screen).
    static int NotifyOpenMode() {
        static const int mode = [] {
            const char* text = std::getenv("EDEN_NX2_VI2_NOTIFY_OPEN");
            if (text == nullptr || text[0] == '\0' || std::string_view{text} == "0") {
                return 0;
            }
            if (std::string_view{text} != "1" && std::string_view{text} != "2") {
                LOG_WARNING(Service, "EDEN_NX2_VI2_NOTIFY_OPEN=\"{}\": not 1 (after 101) or 2 (at the "
                                     "first present): off",
                            text);
                return 0;
            }
            LOG_INFO(Service, "nx2:vi2 notify open (EDEN_NX2_VI2_NOTIFY_OPEN={}): the display's "
                              "notification is set once, {}",
                     text, text[0] == '1' ? "right after 101" : "at the first present");
            return text[0] - '0';
        }();
        return mode;
    }

    bool m_notified_open{};
    bool m_display_opened{}; // 101 came on this session

    void NotifyOpen(std::string_view when) {
        if (m_notified_open) {
            return;
        }
        m_notified_open = true;
        if (!m_display_opened || m_display_notification >= m_notifications.size() * 32) {
            LOG_WARNING(Service, "nx2:vi2 notify open {}: {}, nothing set (EDEN_NX2_VI2_NOTIFY_OPEN)", when,
                        m_display_opened ? fmt::format("display notification {} out of range", m_display_notification)
                                         : std::string{"no 101 on this session"});
            return;
        }
        LOG_INFO(Service, "nx2:vi2 notify open: display notification {} set {} (EDEN_NX2_VI2_NOTIFY_OPEN)",
                 m_display_notification, when);
        Notify(m_display_notification, "EDEN_NX2_VI2_NOTIFY_OPEN");
    }

    // 102(u64 display): the display retired, wake whoever waits for that notification.
    void CloseDisplay(HLERequestContext& ctx) {
        Notify(m_display_notification, "102 CloseDisplay");
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // 201(u64 token, u32 retire notification, u32 available notification).
    void RegisterClientState(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 token = u64{w[2]} | (u64{w[3]} << 32);
        if (token != 0 && w[4] < m_notifications.size() * 32 && w[5] < m_notifications.size() * 32 &&
            w[4] != w[5]) {
            m_clients[token] = w[4];
        }
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // 202(u64 token): the client retired; the SDK's render thread blocks on this notification.
    void UnregisterClientState(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 token = u64{w[2]} | (u64{w[3]} << 32);
        const auto client = m_clients.find(token);
        if (client != m_clients.end()) {
            LOG_INFO(Service, "nx2:vi2 client {:#x} retired, notification {}", token, client->second);
            Notify(client->second, "202 UnregisterClientState");
            m_clients.erase(client);
        }
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    bool AnyNotification() const {
        return std::ranges::any_of(m_notifications, [](u32 bits) { return bits != 0; });
    }

    // `why`: for EDEN_NX2_VI2_DIAG's line.
    void Notify(u32 index, std::string_view why) {
        if (index >= m_notifications.size() * 32) {
            return;
        }
        m_notifications[index / 32] |= 1U << (index % 32);
        if (m_notification_event) {
            m_notification_event->Signal(system.Kernel());
            DiagSignalled(m_notification_event);
        }
        if (Vi2DiagEnabled() && m_diag_notify_lines < 32) {
            ++m_diag_notify_lines;
            LOG_INFO(Service, "nx2:vi2 diag: notify {} ({}, present #{}): bitmap word {} = {:#x}, {}", index,
                     why, m_presents, index / 32, m_notifications[index / 32],
                     m_notification_event ? "event signalled" : "no notification event yet (11)");
        }
    }

    // EDEN_NX2_VI2_DIAG: `event` was signalled outside a vblank.
    void DiagSignalled(Kernel::KEvent* event) {
        if (!Vi2DiagEnabled()) {
            return;
        }
        std::scoped_lock lk{m_vsync->mutex};
        for (auto& tracked : m_vsync->events) {
            if (tracked.event == event) {
                tracked.was_signalled = true;
                ++tracked.signalled;
            }
        }
    }

    // EDEN_NX2_VI2_DIAG: 21 clears the notification event. Still signalled: handed over; already
    // clear: the guest cleared it first. The vblanks leave it alone meanwhile; the kernel calls
    // run without the vsync mutex (this is a guest thread, see StartVrrVsync).
    void DiagClearHandedOver() {
        Kernel::KEvent* const event = m_notification_event;
        {
            std::scoped_lock lk{m_vsync->mutex};
            for (auto& tracked : m_vsync->events) {
                if (tracked.event == event) {
                    tracked.handing_over = true;
                }
            }
        }
        bool still_signalled{};
        {
            Kernel::KScopedSchedulerLock lk{system.Kernel()};
            still_signalled = event->GetReadableEvent().IsSignaled(system.Kernel());
        }
        event->Clear(system.Kernel());
        std::scoped_lock lk{m_vsync->mutex};
        for (auto& tracked : m_vsync->events) {
            if (tracked.event == event) {
                tracked.handing_over = false;
                if (tracked.was_signalled) {
                    ++(still_signalled ? tracked.handed_over : tracked.cleared);
                }
                tracked.was_signalled = false;
            }
        }
    }

    // EDEN_NX2_VI2_DIAG: a 21 call, its bits when there are any.
    void DiagHandOver(std::size_t size) {
        {
            std::scoped_lock lk{m_vsync->mutex};
            ++m_vsync->diag_get_notifications;
        }
        if (!AnyNotification() || m_diag_handover_lines >= 32) {
            return;
        }
        ++m_diag_handover_lines;
        std::string bits;
        for (u32 index = 0; index < m_notifications.size() * 32; ++index) {
            if ((m_notifications[index / 32] >> (index % 32)) & 1) {
                bits += fmt::format("{}{}", bits.empty() ? "" : ",", index);
            }
        }
        LOG_INFO(Service, "nx2:vi2 diag: 21 hands over notification bits {} ({} of {} bytes, present #{})",
                 bits, size, sizeof(m_notifications), m_presents);
    }

    std::map<u64, u32> m_clients; // token -> retire notification index
    std::array<u32, 32> m_notifications{};
    u32 m_display_notification{};
    Kernel::KEvent* m_notification_event{};

    // EDEN_NX2_VI2_KIND_EVENTS=<modes> (off by default): what signals 31's events of kinds 1-3
    // (Bananza asks for kinds 1-3 just before its first present, each followed by a 26x setup
    // call with the same kind; kind 0 at boot). "1": once each, at the first present after the 31
    // call (the setup calls are done by then); "0": never; "1:once,2:never,3:vsync": per kind.
    // Off: all of them on every vblank, as kind 0 and 32's event stay.
    static const Nx2Vi2Events::KindModes& KindEventModes() {
        static const Nx2Vi2Events::KindModes modes = [] {
            const char* text = std::getenv("EDEN_NX2_VI2_KIND_EVENTS");
            if (text == nullptr || text[0] == '\0') {
                return Nx2Vi2Events::KindModes{};
            }
            const auto parsed = Nx2Vi2Events::ParseKindEvents(text);
            if (!parsed.modes) {
                LOG_WARNING(Service, "EDEN_NX2_VI2_KIND_EVENTS=\"{}\": {}: off", text, parsed.error);
                return Nx2Vi2Events::KindModes{};
            }
            LOG_INFO(Service, "nx2:vi2 kind events (EDEN_NX2_VI2_KIND_EVENTS): 31's kinds {} (once: "
                              "at the first present after the 31 call)",
                     Nx2Vi2Events::DescribeKinds(*parsed.modes));
            return *parsed.modes;
        }();
        return modes;
    }

    // EDEN_NX2_VI2_KIND_EVENTS: a "once" event waits for the next present (VsyncState::Event).
    bool m_once_waiting{};

    // A thread waiting on a "once" event before the first present would wait for ever: a vblank
    // signals it if no present came this long after the 31 call.
    static constexpr s64 OnceFallbackNs = 1'000'000'000;

    void SignalOnceEvents() {
        m_once_waiting = false;
        std::vector<std::pair<Kernel::KEvent*, u32>> due;
        {
            std::scoped_lock lk{m_vsync->mutex};
            for (auto& tracked : m_vsync->events) {
                if (tracked.once_pending) {
                    tracked.once_pending = false;
                    --m_vsync->once_pending;
                    due.emplace_back(tracked.event, tracked.kind);
                }
            }
        }
        // Signalled without the vsync mutex: this is a guest thread (see StartVrrVsync).
        for (const auto& [event, kind] : due) {
            event->Signal(system.Kernel());
            DiagSignalled(event);
            LOG_INFO(Service, "nx2:vi2 present #{}: signalled 31's kind {} event once "
                              "(EDEN_NX2_VI2_KIND_EVENTS)",
                     m_presents, kind);
        }
    }

    // EDEN_NX2_VRR_VSYNC=1 (off by default; "<max Hz>:<min Hz>", 1 = 120:40): the vsync events
    // follow the presents like a VRR panel's scans instead of a fixed clock. A present starts a
    // scan (the vblank the game starts its next frame on) at once, but no sooner than 1/max s
    // after the previous scan; without a present the panel scans again 1/min s after the
    // previous one. CoreTiming's clock, the speed limit not applied. EDEN_NX2_VSYNC_HZ is
    // ignored; off with EDEN_NX2_VBLANK_GRID (a 60 Hz grid laid on the vsync events).
    static const std::optional<Nx2Vi2Events::VrrVsyncRates>& VrrVsyncRates() {
        static const std::optional<Nx2Vi2Events::VrrVsyncRates> rates =
            []() -> std::optional<Nx2Vi2Events::VrrVsyncRates> {
            const char* text = std::getenv("EDEN_NX2_VRR_VSYNC");
            if (text == nullptr || text[0] == '\0' || std::string_view{text} == "0") {
                return std::nullopt;
            }
            const auto parsed = Nx2Vi2Events::ParseVrrVsync(text);
            if (!parsed.rates) {
                LOG_WARNING(Service, "EDEN_NX2_VRR_VSYNC=\"{}\": {}: off", text, parsed.error);
                return std::nullopt;
            }
            if (VblankGridMode() != 0) {
                LOG_WARNING(Service, "EDEN_NX2_VRR_VSYNC with EDEN_NX2_VBLANK_GRID (a 60 Hz grid): off");
                return std::nullopt;
            }
            if (std::getenv("EDEN_NX2_VSYNC_HZ") != nullptr) {
                LOG_WARNING(Service, "EDEN_NX2_VSYNC_HZ ignored: EDEN_NX2_VRR_VSYNC is on");
            }
            LOG_INFO(Service, "nx2:vi2 VRR vsync (EDEN_NX2_VRR_VSYNC): the vsync events follow the "
                              "presents, at most {} Hz, at least {} Hz",
                     parsed.rates->max_hz, parsed.rates->min_hz);
            return parsed.rates;
        }();
        return rates;
    }

    // The present scans that waited for the top rate (EDEN_NX2_VRR_VSYNC).
    std::shared_ptr<Core::Timing::EventType> m_vrr_present_timer;

    void StartVrrVsync(const Nx2Vi2Events::VrrVsyncRates& rates) {
        const auto clock = Nx2Vi2Events::VrrVsyncClock::FromRates(rates);
        {
            std::scoped_lock lk{m_vsync->mutex};
            m_vsync->vrr = clock;
        }
        // The bottom rate: no present for 1/min s. Fires at most that long after the previous
        // scan, whatever started it. CoreTiming adds the returned delay to the event's time, or
        // to the end of a pause: measured from now, the next firing is never past the deadline
        // (an early one finds nothing due and waits for the rest).
        m_vsync_timer = Core::Timing::CreateEvent(
            "nx2:vi2 vrr vsync",
            [vsync_state = m_vsync, &system = system](
                s64, std::chrono::nanoseconds) -> std::optional<std::chrono::nanoseconds> {
                std::scoped_lock lk{vsync_state->mutex};
                auto& vrr = vsync_state->vrr;
                const s64 now = system.CoreTiming().GetGlobalTimeNs().count();
                if (vrr.DeadlineDue(now)) {
                    VblankLocked(*vsync_state, system);
                    vrr.Scanned(now);
                    ++vsync_state->vrr_bottom;
                }
                return std::chrono::nanoseconds{vrr.NextDeadlineFrom(now)};
            });
        // A present's scan, at once or at the top rate. On this (host) thread like every other
        // vblank: the vi2 service thread is a guest thread, which must not signal (scheduler
        // locks, a suspend point) while it holds the vsync mutex the timers wait on.
        m_vrr_present_timer = Core::Timing::CreateEvent(
            "nx2:vi2 vrr present",
            [vsync_state = m_vsync, &system = system](
                s64, std::chrono::nanoseconds) -> std::optional<std::chrono::nanoseconds> {
                std::scoped_lock lk{vsync_state->mutex};
                if (!vsync_state->vrr_pending) {
                    return std::nullopt;
                }
                vsync_state->vrr_pending = false;
                VblankLocked(*vsync_state, system);
                vsync_state->vrr.Scanned(system.CoreTiming().GetGlobalTimeNs().count());
                ++(vsync_state->vrr_pending_held ? vsync_state->vrr_delayed : vsync_state->vrr_presented);
                return std::nullopt;
            });
        m_vsync_origin_ns = -1; // no fixed vblank grid
        system.CoreTiming().ScheduleLoopingEvent(std::chrono::nanoseconds{clock.max_ns},
                                                 std::chrono::nanoseconds{clock.max_ns}, m_vsync_timer);
    }

    // EDEN_NX2_VRR_VSYNC: the shown present starts a scan, now or at the top rate (on the
    // timing thread either way).
    void PresentVrrVsync() {
        const s64 now = system.CoreTiming().GetGlobalTimeNs().count();
        s64 due{};
        {
            std::scoped_lock lk{m_vsync->mutex};
            if (m_vsync->vrr_pending) {
                return; // the scan already waiting shows this present too
            }
            due = m_vsync->vrr.PresentDue(now);
            m_vsync->vrr_pending = true;
            m_vsync->vrr_pending_held = due > now;
        }
        system.CoreTiming().ScheduleEvent(std::chrono::nanoseconds{(std::max)(due, now)},
                                          m_vrr_present_timer, true);
    }

    // 31(u32 kind) and 32(u32 display): events signalled on every vblank. Title 1's main thread
    // waits on the 32 event until it has fired twice before it submits any GPU work, and hung
    // there while it never fired.
    void GetVsyncEvent(HLERequestContext& ctx) {
        LOG_INFO(Service, "nx2:vi2 {} vsync event, [2]={:#x}", ctx.GetCommand(), ctx.CommandBuffer()[2]);
        if (ctx.GetCommand() == 31) {
            const u32 slot = ctx.CommandBuffer()[2];
            if (slot < m_native_events.size() && m_native_events[slot]) {
                IPC::ResponseBuilder rb{ctx, 2, 1, 0};
                rb.Push(ResultSuccess);
                rb.PushCopyObjects(ctx, m_native_events[slot]->GetReadableEvent());
                return;
            }
        }
        const std::string name = fmt::format("nx2:vi2:Vsync{}", m_events.size());
        auto* event = m_context.CreateEvent(std::string{name});
        m_events.push_back(event);
        const u32 kind = ctx.CommandBuffer()[2];
        if (ctx.GetCommand() == 31 && kind < m_native_events.size()) {
            m_native_events[kind] = event;
        }
        const auto mode = ctx.GetCommand() == 31 ? KindEventModes().Of(kind) : Nx2Vi2Events::KindMode::Vsync;
        if (mode != Nx2Vi2Events::KindMode::Vsync) {
            LOG_INFO(Service, "nx2:vi2 31 kind {}: {} (EDEN_NX2_VI2_KIND_EVENTS)", kind,
                     Nx2Vi2Events::ModeName(mode));
        }
        {
            std::scoped_lock lk{m_vsync->mutex};
            auto& tracked = m_vsync->events.emplace_back();
            tracked.event = event;
            tracked.on_vsync = mode == Nx2Vi2Events::KindMode::Vsync;
            if (mode == Nx2Vi2Events::KindMode::Once) {
                tracked.kind = kind;
                tracked.once_pending = true;
                tracked.once_deadline = system.CoreTiming().GetGlobalTimeNs().count() + OnceFallbackNs;
                ++m_vsync->once_pending;
                m_once_waiting = true;
            }
            if (Vi2DiagEnabled()) {
                tracked.name = fmt::format("{} ({} [2]={:#x})", name, ctx.GetCommand(), ctx.CommandBuffer()[2]);
                tracked.calls_slot = Kernel::Nx2EventDiag::Track(&event->GetReadableEvent());
                m_diag_event = event;
            }
        }
        if (!m_vsync_timer && VrrVsyncRates()) {
            StartVrrVsync(*VrrVsyncRates());
        }
        if (!m_vsync_timer) {
            m_vsync_timer = Core::Timing::CreateEvent(
                "nx2:vi2 vsync",
                [vsync_state = m_vsync, &system = system, fixed_hz = VblankHz(),
                 follow = VblankGridMode() == 0](
                    s64, std::chrono::nanoseconds) -> std::optional<std::chrono::nanoseconds> {
                    std::scoped_lock lk{vsync_state->mutex};
                    VblankLocked(*vsync_state, system);
                    const u32 hz = follow ? VblankHz() : fixed_hz;
                    return std::chrono::nanoseconds{1'000'000'000LL / (hz != 0 ? hz : 60)};
                });
            // The game starts frames on this event, so a frame that misses a 60 Hz tick idles until
            // the next one: it ticks at the vblank rate (EDEN_NX2_VSYNC_HZ, the FPS Limit), which
            // the timer reads again on every tick (not with EDEN_NX2_VBLANK_GRID: its grid keeps
            // the origin of the rate at the start).
            const u32 vblank_hz = VblankHz();
            if (vblank_hz != 0) {
                LOG_INFO(Service, "nx2:vi2 vblank rate {} Hz", vblank_hz);
            }
            const std::chrono::nanoseconds VblankInterval{1'000'000'000LL /
                                                          (vblank_hz != 0 ? vblank_hz : 60)};
            // The timer fires at origin + k * interval (EDEN_NX2_VBLANK_GRID flips on the same grid).
            m_vsync_origin_ns = system.CoreTiming().GetGlobalTimeNs().count();
            m_vsync_period_ns = VblankInterval.count();
            system.CoreTiming().ScheduleLoopingEvent(VblankInterval, VblankInterval, m_vsync_timer);
        }
        IPC::ResponseBuilder rb{ctx, 2, 1, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, event->GetReadableEvent());
    }

    // 32(copy handle, u32 slot): the client hands back its handle for an acquired slot and gets
    // the slot's event again; the handle descriptor and handle come before the slot. A slot not
    // acquired yet gets a fresh vsync event, as 32 always did.
    void DuplicateNativeEvent(HLERequestContext& ctx) {
        const u32* words = ctx.CommandBuffer();
        u32 data = 2;
        if (words[1] >> 31) {
            const u32 descriptor = words[2];
            data = 3 + ((descriptor >> 1) & 0xf) + ((descriptor >> 5) & 0xf) +
                   (descriptor & 1 ? 2 : 0);
        }
        const u32 slot = words[data];
        if (slot < m_native_events.size() && m_native_events[slot]) {
            LOG_INFO(Service, "nx2:vi2 32 native event {}", slot);
            IPC::ResponseBuilder rb{ctx, 2, 1, 0};
            rb.Push(ResultSuccess);
            rb.PushCopyObjects(ctx, m_native_events[slot]->GetReadableEvent());
            return;
        }
        GetVsyncEvent(ctx);
    }

    // 262..272 even(u64 display name, u32 slot): detach the slot from its source.
    void UnbindNativeEvent(HLERequestContext& ctx) {
        const u32 slot = ctx.CommandBuffer()[4];
        LOG_INFO(Service, "nx2:vi2 {} native event {} unbound", ctx.GetCommand(), slot);
        Kernel::KEvent* const event = slot < m_native_events.size() ? m_native_events[slot] : nullptr;
        if (event) {
            std::scoped_lock lk{m_vsync->mutex};
            for (auto& tracked : m_vsync->events) {
                if (tracked.event == event) {
                    tracked.on_vsync = false;
                }
            }
        }
        TipcReplyWords(ctx, {});
    }

    // 261(u64 display name, u32 slot): slot's event (31's) fires on every vblank.
    void BindVsync(HLERequestContext& ctx) {
        BindNativeEvent(ctx, true);
    }

    // 265/267/271(u64 display name, u32 slot): slot's event signals on display changes, not on
    // vblanks. Fire once so the game reads the current state.
    void BindChange(HLERequestContext& ctx) {
        BindNativeEvent(ctx, false);
    }

    void BindNativeEvent(HLERequestContext& ctx, bool vsync) {
        const u32 slot = ctx.CommandBuffer()[4];
        LOG_INFO(Service, "nx2:vi2 {} native event {} -> {}", ctx.GetCommand(), slot,
                 vsync ? "vsync" : "change notification");
        Kernel::KEvent* const event = slot < m_native_events.size() ? m_native_events[slot] : nullptr;
        if (event) {
            {
                std::scoped_lock lk{m_vsync->mutex};
                for (auto& tracked : m_vsync->events) {
                    if (tracked.event == event) {
                        tracked.on_vsync = vsync;
                    }
                }
            }
            if (!vsync) {
                event->Signal(system.Kernel());
            }
        }
        TipcReplyWords(ctx, {});
    }

    KernelHelpers::ServiceContext m_context;
    std::shared_ptr<Nx2NativeObjects> m_objects;
    std::vector<Kernel::KEvent*> m_events;
    std::array<Kernel::KEvent*, 8> m_native_events{}; // 31's events by slot, also in m_events
    // Shared with the vsync timer callback, which can outlive the session by one call.
    struct VsyncState {
        struct Event {
            Kernel::KEvent* event{};
            bool on_vsync{true}; // signalled on every vblank
            // EDEN_NX2_VI2_DIAG, since the last summary but the waiter names
            std::string name;
            u32 handle{};
            bool was_signalled{}; // after the previous vblank
            bool handing_over{};  // 21 is clearing it
            int calls_slot{-1};   // Kernel::Nx2EventDiag: the guest's polls, waits and resets
            // EDEN_NX2_VI2_KIND_EVENTS "once": 31's kind, waiting for the next present (or the
            // first vblank after once_deadline, CoreTiming ns)
            u32 kind{};
            bool once_pending{};
            s64 once_deadline{};
            u32 signalled{};
            u32 cleared{};       // by the guest: signalled at one vblank, not at the next
            u32 handed_over{};   // 21 (GetNotifications) cleared it
            u32 waited{};        // vblanks with a thread waiting on it
            std::map<u64, std::string> waiters; // thread id -> name, every one seen
        };
        std::mutex mutex;
        std::vector<Event> events;
        std::atomic<u32> ticks{}; // vblanks signalled (EDEN_NX2_PRESENT_DIAG)
        u32 once_pending{};       // events with once_pending set
        // EDEN_NX2_VI2_DIAG summary
        s64 diag_since{-1}; // CoreTiming ns
        u32 diag_ticks{};
        u64 diag_presents{};
        u32 diag_get_notifications{};
        // EDEN_NX2_VRR_VSYNC
        Nx2Vi2Events::VrrVsyncClock vrr{};
        bool vrr_pending{};      // a present's scan waits for the timing thread
        bool vrr_pending_held{}; // and for the top rate
        u32 vrr_presented{}, vrr_delayed{}, vrr_bottom{}; // scans since the last 600 presents
    };
    std::shared_ptr<VsyncState> m_vsync = std::make_shared<VsyncState>();

    // A vblank: signal the events on it. Under state.mutex.
    static void VblankLocked(VsyncState& state, Core::System& system) {
        state.ticks.fetch_add(1, std::memory_order_relaxed);
        if (Vi2DiagEnabled()) {
            DiagBeforeVblank(state, system.Kernel());
        }
        for (auto& tracked : state.events) {
            if (tracked.on_vsync) {
                tracked.event->Signal(system.Kernel());
            }
        }
        if (state.once_pending != 0) {
            OnceFallbackLocked(state, system);
        }
        if (Vi2DiagEnabled()) {
            DiagAfterVblank(state, system);
        }
    }

    // At a vblank, under state.mutex: the "once" events no present signalled in time.
    static void OnceFallbackLocked(VsyncState& state, Core::System& system) {
        const s64 now = system.CoreTiming().GetGlobalTimeNs().count();
        for (auto& tracked : state.events) {
            if (!tracked.once_pending || now < tracked.once_deadline) {
                continue;
            }
            tracked.once_pending = false;
            --state.once_pending;
            tracked.event->Signal(system.Kernel());
            if (Vi2DiagEnabled()) {
                tracked.was_signalled = true;
                ++tracked.signalled;
            }
            LOG_INFO(Service, "nx2:vi2 31's kind {} event signalled once at a vblank: no present "
                              "within {} ms of the 31 call (EDEN_NX2_VI2_KIND_EVENTS)",
                     tracked.kind, OnceFallbackNs / 1'000'000);
        }
    }

    static std::string_view DiagThreadName(Kernel::KThread* thread, std::string& storage) {
        if (thread->IsDummyThread() || thread->GetOwnerProcess() == nullptr) {
            return "host thread";
        }
        storage = Core::GetThreadName(thread).value_or("?");
        return storage;
    }

    // Each event's state since the previous vblank: cleared by the guest, waited on (by whom).
    static void DiagBeforeVblank(VsyncState& state, Kernel::KernelCore& kernel) {
        for (auto& tracked : state.events) {
            auto& readable = tracked.event->GetReadableEvent();
            const auto waiters = readable.GetWaitingThreadsForDebugging(kernel);
            bool signalled{};
            {
                Kernel::KScopedSchedulerLock lk{kernel};
                signalled = readable.IsSignaled(kernel);
            }
            if (!tracked.handing_over) {
                if (tracked.was_signalled && !signalled) {
                    ++tracked.cleared;
                }
                tracked.was_signalled = signalled;
            }
            if (!waiters.empty()) {
                ++tracked.waited;
            }
            for (auto* thread : waiters) {
                if (!tracked.waiters.contains(thread->GetThreadId())) {
                    std::string storage;
                    tracked.waiters.emplace(thread->GetThreadId(), std::string{DiagThreadName(thread, storage)});
                }
            }
        }
    }

    static void DiagAfterVblank(VsyncState& state, Core::System& system) {
        for (auto& tracked : state.events) {
            if (tracked.on_vsync) {
                tracked.was_signalled = true;
                ++tracked.signalled;
            }
        }
        ++state.diag_ticks;
        const s64 now = system.CoreTiming().GetGlobalTimeNs().count();
        const u64 presents = Core::g_nx2_present_count.load(std::memory_order_relaxed);
        if (state.diag_since < 0) {
            state.diag_since = now;
            state.diag_presents = presents;
            return;
        }
        if (now - state.diag_since < 10'000'000'000LL) {
            return;
        }
        std::string text;
        for (auto& tracked : state.events) {
            std::string waiters;
            for (const auto& [id, thread_name] : tracked.waiters) {
                waiters += fmt::format("{}{} {:#x}", waiters.empty() ? "" : ", ", thread_name, id);
            }
            text += fmt::format("; {} handle {:#x} {}: signalled {}, cleared by the guest {}{}, "
                                "waited on at {} vblanks{}, guest calls: {}",
                                tracked.name, tracked.handle, tracked.on_vsync ? "on vblanks" : "not on vblanks",
                                tracked.signalled, tracked.cleared,
                                tracked.handed_over != 0 ? fmt::format(", handed over by 21 {}", tracked.handed_over) : "",
                                tracked.waited, waiters.empty() ? "" : fmt::format(" (ever: {})", waiters),
                                Kernel::Nx2EventDiag::Take(tracked.calls_slot));
            tracked.signalled = 0;
            tracked.cleared = 0;
            tracked.handed_over = 0;
            tracked.waited = 0;
        }
        LOG_INFO(Service, "nx2:vi2 diag events, last {:.1f} s ({} vblanks, {} presents, 21 called {} times){}",
                 (now - state.diag_since) / 1e9, state.diag_ticks, presents - state.diag_presents,
                 state.diag_get_notifications, text);
        state.diag_since = now;
        state.diag_ticks = 0;
        state.diag_presents = presents;
        state.diag_get_notifications = 0;
    }
    std::shared_ptr<Core::Timing::EventType> m_vsync_timer;
    u64 m_presents{};
    std::array<std::optional<u64>, 15> m_recorded_ticks{}; ///< 53's recorders, by present word 18
    u64 m_shown_layout{}; // image and crop size last logged
    u64 m_logged_hdr_output{~u64{}}; // HDR status last logged
    std::atomic<bool> m_told_hdr{};  // the last HDR status answer was HDR
    std::shared_ptr<std::atomic<bool>> m_capture_pending = std::make_shared<std::atomic<bool>>(false);
};

// True the first time a Switch 2 video command is seen, so each one is logged once in full and new
// or unexpected commands stand out.
inline bool Nx2FirstVideoCommand(std::string_view service, u32 command) {
    static std::mutex mutex;
    static std::set<std::pair<std::string, u32>> seen;
    std::scoped_lock lk{mutex};
    return seen.emplace(std::string{service}, command).second;
}

// The Switch 2 video decoder (nn::codec::video::detail::ipc). gsv 902/906/1002 hand out a session
// whose TIPC 1 (CreateVideoDecoderService: handle at word 3, result at word 4) creates a decoder
// service, another session of this class. Layouts read from the SDK's nn::codec VP9 decoder:
// - 200(copy handle: work buffer transfer memory, u64 size, u32, u32, u32): initialize.
// - 101(A: codec name, "video/vp9\0"; u32 width, u32 height, u32 rate, u32): configure.
// - 3(): the submission-ready event (copy handle at word 3, result at word 4).
// - 6 / 207 / 8: start / stop / flush; 115: finalize.
// - 311(u32 image id): register an output image (gsv 911 creates it); reply its NativeSyncHandle,
//   signalled once a frame has been decoded into the image. The client acquires output images in
//   registration/release order from a ring of its own (no IPC), so frames fill them in that order.
// - 314(u32 image id, u32, NativeSyncHandle): give an output image back; the image may be
//   rewritten once that handle (the client's reads) has passed. Reply the image's next handle.
// - 212(u32 image id): unregister it.
// - 109(A: one compressed frame, u64 pts in us, u8 end of stream): submit input; reply a u64.
// - 400(A: frame, A: information block, then as 109): submit input with information.
// - 201 / 202 / 210: initialize variants and an unknown call, answered with success.
// - 213(): the next finished frame (16 words): u32 image id, u32 width, u32 height, u32 width,
//   u32 height, u32 colour space, TimeSpan pts (ns), u8 end of stream.
// A NativeSyncHandle is {u32 SyncCounterId (~syncpoint), u32 mode, u64 value}; clients wait on it
// with nx2:syncpt 103/201. Each decoder service owns a syncpoint that counts its finished frames.
// FFmpeg decodes on a thread of the session's own (a 1440p VP9 frame takes milliseconds, and the
// service thread also serves presents and syncpoint waits) into the layout gsv 961 describes.
// Input is capped (Nx2VideoInputQueue): a client that submits a movie in one burst otherwise
// keeps that thread behind the audio clock, and the opening stutters.
class INx2VideoSession final : public ServiceFramework<INx2VideoSession> {
public:
    explicit INx2VideoSession(Core::System& system_, std::shared_ptr<Nx2NativeObjects> objects_,
                              const char* name)
        : ServiceFramework{system_, name}, m_context{system_, name},
          m_objects{std::move(objects_)} {
        RegisterHandlersTipc({
            {1, &INx2VideoSession::CreateDecoderService, "CreateVideoDecoderService"},
            {3, &INx2VideoSession::GetEvent, "GetEvent"},
            {6, &INx2VideoSession::Start, "Start"},
            {8, &INx2VideoSession::Flush, "Flush"},
            {101, &INx2VideoSession::Configure, "Configure"},
            {109, &INx2VideoSession::SubmitInput, "SubmitInputBuffer"},
            {115, &INx2VideoSession::Finalize, "Finalize"},
            {200, &INx2VideoSession::Succeed, "Initialize"},
            {201, &INx2VideoSession::Succeed, "InitializeWithFlag"},
            {202, &INx2VideoSession::Succeed, "InitializeWithFlagAndValue"},
            {207, &INx2VideoSession::Flush, "Stop"},
            {210, &INx2VideoSession::Succeed, "Unknown210"},
            {212, &INx2VideoSession::UnregisterBuffer, "UnregisterBuffer"},
            {213, &INx2VideoSession::GetOutputInfo, "GetOutputInfo"},
            {311, &INx2VideoSession::RegisterBuffer, "RegisterBuffer"},
            {314, &INx2VideoSession::ReleaseBuffer, "ReleaseBuffer"},
            {400, &INx2VideoSession::SubmitInput, "SubmitInputBufferWithInfo"},
        });
    }

    ~INx2VideoSession() override {
        SetRunning(false);
        if (m_worker.joinable()) {
            {
                std::scoped_lock lk{m_mutex};
                m_quit = true;
            }
            m_cv.notify_all();
            m_worker.join();
            if (m_decode_worker.joinable()) {
                m_decode_worker.join();
            }
        }
        // The ready timer runs on the HostTiming thread: clear its event under its lock first.
        {
            std::scoped_lock lk{m_ready->mutex};
            m_ready->event = nullptr;
        }
        if (m_ready_timer) {
            system.CoreTiming().UnscheduleEvent(m_ready_timer);
        }
        if (m_event != nullptr) {
            m_context.CloseEvent(m_event);
        }
        if (m_late_fences) {
            CompleteHandedFences();
        }
        if (m_syncpoint != NoSyncpoint) {
            Common::Nx2VdecRecorder::Watch(m_syncpoint, false);
            NvdrvSyncpoints().FreeSyncpoint(m_syncpoint);
        }
        Common::Nx2VdecRecorder::Record("vdec#{} closed", m_id);
    }

private:
    struct Decoded {
        std::optional<Tegra::Host1x::Nx2Picture> picture; // none: an empty end-of-stream frame
        u64 pts;
        bool end;
    };
    struct Output {
        u32 image;
        u32 width;
        u32 height;
        u64 pts;
        bool end;
        std::chrono::steady_clock::time_point done{std::chrono::steady_clock::now()};
    };
    // Times of the frames since the last log line, in us (m_mutex).
    struct FrameTimes {
        struct Time {
            u64 sum{};
            u64 max{};
            u32 count{};
            void Add(std::chrono::steady_clock::duration time) {
                const auto us = static_cast<u64>(
                    std::chrono::duration_cast<std::chrono::microseconds>(time).count());
                sum += us;
                max = (std::max)(max, us);
                ++count;
            }
            u64 Average() const {
                return count != 0 ? sum / count : 0;
            }
        };
        Time decode; ///< One input
        Time write;  ///< Conversion and copy to the output image
        Time taken;  ///< From there to the client's 213
        u32 late{};  ///< Of those, over 50 ms
    };
    struct FrameTarget {
        Nx2DecoderImageLayout layout;
        bool block_linear;

        bool operator==(const FrameTarget&) const = default;
    };
    struct Fence {
        u32 syncpoint;
        u32 value;
    };

    static constexpr u32 NoSyncpoint = ~0U;
    static constexpr size_t MaxDecodedAhead = 2; // decoded frames held while no image is free
    static constexpr size_t MaxDecodedOwnThread = 16; // the same with EDEN_NX2_VDEC_AHEAD
    static constexpr u32 HostSyncpoints = 192;   // Tegra::Host1x::SyncpointManager

    // Every call goes to the recorder (common/nx2_vdec_recorder.h) with the queue state; the first
    // of each command, and with EDEN_NX2_VDEC_TRACE=1 every one, to the log too.
    void Log(HLERequestContext& ctx, std::string_view what) {
        const auto* w = ctx.CommandBuffer();
        static const bool trace = std::getenv("EDEN_NX2_VDEC_TRACE") != nullptr;
        std::string state;
        if (Common::Nx2VdecRecorder::Enabled() || trace) {
            std::scoped_lock lk{m_mutex};
            state = fmt::format("submitted {} out {} queued {} decoded {} free {} ready {} ended {} "
                                "handed {}+{}",
                                m_submitted, m_frames_out, m_inputs.Size(), m_decoded.size(),
                                m_free.size(), m_outputs.size(), m_stream_ended, m_sync_base,
                                m_handed);
        }
        Common::Nx2VdecRecorder::Record("t{} vdec#{} {} {}: [2]={:#x} [3]={:#x} [4]={:#x} [5]={:#x} | {}",
                                        ctx.GetThread().GetThreadId(), m_id, ctx.GetCommand(),
                                        what, w[2], w[3], w[4], w[5], state);
        if (Nx2FirstVideoCommand(GetServiceName(), ctx.GetCommand())) {
            LOG_INFO(Service, "{} TIPC {} {} (first use): words {:08x}", GetServiceName(),
                     ctx.GetCommand(), what, fmt::join(std::span<const u32>{w, 12}, " "));
        } else if (trace) {
            LOG_INFO(Service, "{} TIPC {} {}: [2]={:#x} [3]={:#x} [4]={:#x} [5]={:#x} | {}",
                     GetServiceName(), ctx.GetCommand(), what, w[2], w[3], w[4], w[5], state);
        } else {
            LOG_DEBUG(Service, "{} TIPC {} {}: [2]={:#x} [3]={:#x} [4]={:#x} [5]={:#x}",
                      GetServiceName(), ctx.GetCommand(), what, w[2], w[3], w[4], w[5]);
        }
    }

    Nvidia::NvCore::SyncpointManager& NvdrvSyncpoints() {
        return system.ServiceManager()
            .GetService<Nvidia::NVDRV>("nvdrv", true)
            ->GetModule()
            ->GetContainer()
            .GetSyncpointManager();
    }

    void CreateDecoderService(HLERequestContext& ctx) {
        Log(ctx, "create decoder service");
        ReturnRawSession(system, ctx,
                         std::make_shared<INx2VideoSession>(system, m_objects, "nx2:vdecsvc"));
    }

    void Succeed(HLERequestContext& ctx) {
        Log(ctx, "");
        TipcReplyWords(ctx, {});
    }

    void Configure(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        std::string codec;
        std::span<const u8> name_buf;
        if (!ctx.BufferDescriptorA().empty()) {
            name_buf = ctx.ReadBufferA(0);
            codec.assign(reinterpret_cast<const char*>(name_buf.data()),
                         strnlen(reinterpret_cast<const char*>(name_buf.data()), name_buf.size()));
        }
        if (name_buf.empty() && !ctx.BufferDescriptorX().empty()) {
            name_buf = ctx.ReadBufferX(0);
            codec.assign(reinterpret_cast<const char*>(name_buf.data()),
                         strnlen(reinterpret_cast<const char*>(name_buf.data()), name_buf.size()));
        }
        if (!name_buf.empty()) {
            if (codec.empty()) {
                const std::string_view sv{reinterpret_cast<const char*>(name_buf.data()), name_buf.size()};
                for (const auto& candidate : {"video/avc", "video/vp9", "video/vp8", "video/hevc"}) {
                    if (sv.find(candidate) != std::string_view::npos) {
                        codec = candidate;
                        break;
                    }
                }
            }
            if (codec.empty()) {
                LOG_INFO(Service, "{} configure: no codec name in {:02x}", GetServiceName(),
                         fmt::join(name_buf, " "));
            }
        }
        Log(ctx, "configure");
        LOG_INFO(Service, "{} configure codec \"{}\" {}x{} rate {}", GetServiceName(), codec, w[5],
                 w[6], w[7]);
        {
            std::scoped_lock lk{m_mutex};
            m_codec = std::move(codec);
            m_width = w[5];
            m_height = w[6];
        }
        if (!m_worker.joinable()) {
            m_ahead = DecodesAhead() && m_codec.find("video/av") == 0 &&
                      m_codec.find("avc") == std::string::npos;
            m_worker = std::thread{[this] { DecodeLoop(); }};
            if (m_ahead) {
                LOG_INFO(Service, "{} decodes ahead on its own thread", GetServiceName());
                m_decode_worker = std::thread{[this] { DecodeAheadLoop(); }};
            }
        }
        TipcReplyWords(ctx, {});
    }

    void GetEvent(HLERequestContext& ctx) {
        Log(ctx, "event");
        if (m_event == nullptr) {
            m_event = m_context.CreateEvent(fmt::format("{}:Ready", GetServiceName()));
            // The client attaches it auto-clearing, so one signal is consumed by the first wait:
            // while the input queue has room, re-signal every 4 ms; a spurious wake only makes it
            // check again.
            {
                std::scoped_lock lk{m_ready->mutex};
                m_ready->event = m_event;
            }
            m_ready_timer = Core::Timing::CreateEvent(
                "nx2:vdec ready",
                [ready = m_ready, &kernel = system.Kernel()](
                    s64, std::chrono::nanoseconds) -> std::optional<std::chrono::nanoseconds> {
                    std::scoped_lock lk{ready->mutex};
                    if (ready->event != nullptr && ready->running &&
                        ready->room.load(std::memory_order_relaxed)) {
                        ready->event->Signal(kernel);
                    }
                    return std::nullopt;
                });
            constexpr std::chrono::nanoseconds ReadyInterval{std::chrono::milliseconds{4}};
            system.CoreTiming().ScheduleLoopingEvent(ReadyInterval, ReadyInterval, m_ready_timer);
        }
        bool signalled = false;
        {
            std::scoped_lock lk{m_ready->mutex};
            if (m_ready->running && m_ready->room.load(std::memory_order_relaxed)) {
                m_event->Signal(system.Kernel());
                signalled = true;
            }
        }
        Common::Nx2VdecRecorder::Record("vdec#{} -> ready event{}", m_id,
                                        signalled ? ", signalled" : "");
        IPC::ResponseBuilder rb{ctx, 2, 1, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, m_event->GetReadableEvent());
    }

    // Queues an output image for the next decoded frame; returns the NativeSyncHandle words that
    // signal once that frame is in it.
    std::array<u32, 4> HandOut(u32 image, std::optional<Fence> release_fence) {
        if (m_syncpoint == NoSyncpoint) {
            m_syncpoint = NvdrvSyncpoints().AllocateSyncpoint(false);
            m_sync_base = system.Host1x().GetSyncpointManager().GetGuestSyncpointValue(m_syncpoint);
            LOG_INFO(Service, "{} counts decoded frames on syncpoint {} from {}",
                     GetServiceName(), m_syncpoint, m_sync_base);
            Common::Nx2VdecRecorder::Watch(m_syncpoint, true);
        }
        u32 value;
        bool drained = false;
        {
            std::scoped_lock lk{m_mutex};
            const bool stopped = release_fence && !IsRunning();
            const bool repeated = stopped && std::ranges::find(m_free, image) != m_free.end();
            if (!repeated) {
                m_free.push_back(image);
            }
            if (release_fence) {
                m_release_fences[image] = *release_fence;
            }
            // After the end of a stream nothing fills an image again, so a release completes at
            // once: its fence is the syncpoint's current value. Mario Kart World releases its
            // images after a movie ends and waits for the returned fences; a fence for a frame
            // that never comes hung the game on a black screen after its title movie.
            static const bool release_now = [] {
                const char* env_value = std::getenv("EDEN_NX2_VDEC_EOS_RELEASE_NOW");
                return env_value != nullptr && env_value[0] != '0';
            }();
            // Mario Kart World also acquires a frame for each completed fence, so its images
            // released after the end come back as end-of-stream frames (after Lichii): an empty
            // ring there aborted the game (2162-0001) on an endless loading screen.
            const bool drain_eos = DrainsEndOfStream();
            if ((drain_eos || release_now) && release_fence && m_stream_ended &&
                m_inputs.Empty() && m_decoded.empty()) {
                const u32 reached =
                    drain_eos ? DrainFreeAsEndOfStream()
                              : static_cast<u32>(system.Host1x().GetSyncpointManager()
                                                     .GetGuestSyncpointValue(m_syncpoint));
                m_sync_base = reached;
                m_handed = 0;
                value = reached;
                drained = true;
            } else {
                value = m_sync_base + ++m_handed;
                // Kirby Air Riders keeps releasing images after Stop, and its GPU work waits on
                // their fences before it calls Finalize: no frame will fill them, so complete
                // them now as Stop does for the images already out (else the GPU deadlocks).
                // It gives the same images back again as soon as their fences complete, until it
                // calls Finalize seconds later: DecodeLoop completes those a little later.
                if (repeated) {
                    m_late_fences = true;
                } else if (stopped) {
                    CompleteHandedFences();
                }
            }
        }
        Common::Nx2VdecRecorder::Record("vdec#{} -> image {} done at syncpoint {} = {}{}", m_id,
                                        image, m_syncpoint, value,
                                        drained ? " (after the end of stream)" : "");
        m_cv.notify_all();
        return {~m_syncpoint, 0, value, 0};
    }

    void RegisterBuffer(HLERequestContext& ctx) {
        Log(ctx, "register output");
        const auto handle = HandOut(ctx.CommandBuffer()[2], std::nullopt);
        TipcReplyWords(ctx, {handle[0], handle[1], handle[2], handle[3]});
    }

    void ReleaseBuffer(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        Log(ctx, "release output");
        const auto handle = HandOut(w[2], Fence{~w[4], w[6]});
        TipcReplyWords(ctx, {handle[0], handle[1], handle[2], handle[3]});
    }

    void UnregisterBuffer(HLERequestContext& ctx) {
        Log(ctx, "unregister output");
        const u32 image = ctx.CommandBuffer()[2];
        {
            std::scoped_lock lk{m_mutex};
            std::erase(m_free, image);
            m_release_fences.erase(image);
            m_completed_free.erase(image);
        }
        TipcReplyWords(ctx, {});
    }

    void SubmitInput(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        // Words 2-4 are the A descriptor of the compressed frame (400: 5-7 that of its information
        // block, as Lichii and Orchid read it); the data words follow.
        const size_t words = 2 + 3 * ctx.BufferDescriptorA().size();
        const u64 pts = u64{w[words]} | (u64{w[words + 1]} << 32);
        const bool end = (w[words + 2] & 0xFF) != 0;
        Log(ctx, "submit");
        Nx2VideoInputQueue::Input input{{}, pts, end};
        if (!ctx.BufferDescriptorA().empty()) {
            const auto data = ctx.ReadBufferA(0);
            input.data.assign(data.begin(), data.end());
        }
        {
            std::scoped_lock lk{m_mutex};
            // Busy (nn::codec 3603, module HwOpus): the client retries after the ready event.
            // Accepting the burst let the opening pictures lag the audio.
            if (!m_inputs.Submit(std::move(input))) {
                m_ready->room.store(false, std::memory_order_relaxed);
                Common::Nx2VdecRecorder::Record("vdec#{} -> busy", m_id);
                constexpr Result ResultDecoderBusy{ErrorModule::HwOpus, 3603};
                IPC::ResponseBuilder rb{ctx, 2};
                rb.PushRaw<u32>(ResultDecoderBusy.raw);
                return;
            }
            m_stream_ended = false;
            m_end_queued |= end;
            m_ready->room.store(!m_end_queued && m_inputs.HasRoom(), std::memory_order_relaxed);
        }
        m_cv.notify_all();
        const u64 id = ++m_submitted;
        TipcReplyWords(ctx, {static_cast<u32>(id), static_cast<u32>(id >> 32)});
    }

    // Flush (8) and Stop (207): drop queued input and frames not yet in an image. Images already
    // handed out keep their place, so the sync values stay in step with the client's ring.
    void Flush(HLERequestContext& ctx) {
        Log(ctx, ctx.GetCommand() == 8 ? "flush" : "stop");
        if (ctx.GetCommand() == 207) {
            SetRunning(false);
        }
        {
            std::scoped_lock lk{m_mutex};
            m_end_queued = false;
            m_inputs.Clear();
            m_flush = true;
            m_flush_decoder = m_ahead;
            m_stream_ended = false;
            m_ready->room.store(true, std::memory_order_relaxed);
            // Only Stop: Bananza flushes (8) after its movies end and treats every completed
            // fence as a frame to acquire.
            if (ctx.GetCommand() == 207) {
                CompleteHandedFences();
            }
        }
        if (ctx.GetCommand() == 8) {
            // Room again: wake a waiting client now rather than at the next 4 ms tick.
            std::scoped_lock lk{m_ready->mutex};
            if (m_ready->event != nullptr && m_ready->running) {
                m_ready->event->Signal(system.Kernel());
            }
        }
        m_cv.notify_all();
        TipcReplyWords(ctx, {});
    }

    void Finalize(HLERequestContext& ctx) {
        Log(ctx, "finalize");
        SetRunning(false);
        {
            std::scoped_lock lk{m_mutex};
            CompleteHandedFences();
        }
        TipcReplyWords(ctx, {});
    }

    // Advances the decoder's syncpoint to the last value handed out (m_mutex held). The free
    // images keep their place, and the image being written finishes, but their fences are
    // passed, so writing them must not advance the syncpoint again.
    void CompleteHandedFences() {
        if (m_syncpoint == NoSyncpoint) {
            return;
        }
        m_completed_free.insert(m_free.begin(), m_free.end());
        m_writing_completed |= m_writing;
        auto& syncpoints = system.Host1x().GetSyncpointManager();
        const u32 target = m_sync_base + m_handed;
        u32 current = static_cast<u32>(syncpoints.GetGuestSyncpointValue(m_syncpoint));
        Common::Nx2VdecRecorder::Record("vdec#{} handed-out images completed: syncpoint {} {} -> {}",
                                        m_id, m_syncpoint, current, target);
        while (static_cast<s32>(target - current) > 0) {
            syncpoints.IncrementGuest(m_syncpoint);
            ++current;
        }
    }

    void GetOutputInfo(HLERequestContext& ctx) {
        Log(ctx, "output info");
        std::optional<Output> output;
        {
            std::scoped_lock lk{m_mutex};
            if (!m_outputs.empty()) {
                output = m_outputs.front();
                m_outputs.pop_front();
                const auto waited = std::chrono::steady_clock::now() - output->done;
                m_times.taken.Add(waited);
                m_times.late += waited > std::chrono::milliseconds{50} ? 1 : 0;
            }
        }
        if (!output) {
            LOG_DEBUG(Service, "{} output info: none ready (0x1c286f)", GetServiceName());
            Common::Nx2VdecRecorder::Record("vdec#{} -> none ready (0x1c286f)", m_id);
            // Nothing finished: the code the client's own Acquire uses for an empty ring.
            IPC::ResponseBuilder rb{ctx, 2};
            rb.PushRaw<u32>(0x1c286f);
            return;
        }
        Common::Nx2VdecRecorder::Record("vdec#{} -> image {} {}x{} pts {} us{}", m_id, output->image,
                                        output->width, output->height, output->pts,
                                        output->end ? ", end of stream" : "");
        const u64 pts_ns = output->pts * 1000;
        TipcReplyWords(ctx, {output->image, output->width, output->height, output->width,
                             output->height, 0, static_cast<u32>(pts_ns),
                             static_cast<u32>(pts_ns >> 32), output->end ? 1U : 0U, 0, 0, 0, 0,
                             0, 0, 0});
    }

    // The decode thread: turns queued input into decoded frames and decoded frames into output
    // images, in order.
    void DecodeLoop() {
        Common::SetCurrentThreadName("nx2:vdec");
        std::vector<Tegra::Host1x::Nx2Picture> pictures;
        std::vector<u8> bytes;
        std::unique_lock lk{m_mutex};
        while (true) {
            auto decoder = m_decoder;
            // Mario Kart World has two images and shows a frame a vblank late when it is not in
            // the image about 1 ms after its release: convert the next one before that.
            if (!m_quit && !m_flush && !m_converted && m_target && m_free.empty() && decoder &&
                !m_decoded.empty() && m_decoded.front().picture) {
                const auto& picture = *m_decoded.front().picture;
                lk.unlock();
                ConvertFrame(*decoder, picture, *m_target, bytes);
                lk.lock();
                m_converted = true;
            }
            m_cv.wait(lk, [&] {
                return m_quit || m_flush || m_late_fences ||
                       (!m_decoded.empty() && !m_free.empty()) ||
                       (!m_ahead && !m_inputs.Empty() && m_decoded.size() < MaxDecodedAhead);
            });
            decoder = m_decoder;
            if (m_quit) {
                return;
            }
            if (m_flush) {
                m_flush = false;
                Common::Nx2VdecRecorder::Record("vdec#{} flushed, {} decoded frames dropped", m_id,
                                                m_decoded.size());
                m_decoded.clear();
                m_converted = false;
                if (m_ahead) {
                    m_cv.notify_all(); // the decoding thread waits for this
                } else if (decoder) {
                    lk.unlock();
                    decoder->Reset();
                    lk.lock();
                }
                continue;
            }
            if (m_late_fences) {
                m_cv.wait_for(lk, std::chrono::milliseconds{4},
                              [&] { return m_quit || !m_late_fences; });
                if (std::exchange(m_late_fences, false)) {
                    CompleteHandedFences();
                }
                continue;
            }
            if (!m_decoded.empty() && !m_free.empty()) {
                Decoded frame = std::move(m_decoded.front());
                m_decoded.pop_front();
                if (m_ahead) {
                    m_cv.notify_all(); // room for another
                }
                const u32 image = m_free.front();
                m_free.pop_front();
                bool fence_passed = m_completed_free.erase(image) != 0;
                m_writing = true;
                m_writing_completed = false;
                std::optional<Fence> fence;
                if (const auto it = m_release_fences.find(image); it != m_release_fences.end()) {
                    fence = it->second;
                    m_release_fences.erase(it);
                }
                lk.unlock();
                if (fence) {
                    WaitForRelease(*fence);
                }
                const auto write_start = std::chrono::steady_clock::now();
                const auto [width, height] = WriteImage(decoder.get(), image, frame, bytes);
                const auto write_time = std::chrono::steady_clock::now() - write_start;
                m_converted = false;
                lk.lock();
                m_times.write.Add(write_time);
                // Even an image written during a flush counts: the client waits for its value.
                m_outputs.push_back({image, width, height, frame.pts, frame.end});
                if (frame.end) {
                    m_stream_ended = true;
                    m_end_queued = false;
                    m_ready->room.store(false, std::memory_order_relaxed);
                }
                m_writing = false;
                fence_passed |= m_writing_completed;
                if (!fence_passed) {
                    system.Host1x().GetSyncpointManager().IncrementGuest(m_syncpoint);
                }
                m_last_output = m_outputs.back();
                if (frame.end && m_inputs.Empty() && m_decoded.empty() && DrainsEndOfStream()) {
                    DrainFreeAsEndOfStream();
                }
                ++m_frames_out;
                Common::Nx2VdecRecorder::Record(
                    "vdec#{} frame {} pts {} us{} in image {}, syncpoint {} = {}", m_id,
                    m_frames_out, frame.pts, frame.end ? " (end of stream)" : "", image, m_syncpoint,
                    system.Host1x().GetSyncpointManager().GetGuestSyncpointValue(m_syncpoint));
                if (m_frames_out == 1 || (m_frames_out % 600) == 0 || frame.end) {
                    const auto& [decode, write, taken, late] = m_times;
                    LOG_INFO(Service,
                             "{} frame {} ({}x{}, pts {} us{}) in image {}; average (max) us: "
                             "decode {} ({}), write {} ({}), taken by the game after {} ({}), {} "
                             "of {} after over 50 ms; {} inputs queued, {} frames decoded ahead",
                             GetServiceName(), m_frames_out, width, height, frame.pts,
                             frame.end ? ", end of stream" : "", image, decode.Average(),
                             decode.max, write.Average(), write.max, taken.Average(), taken.max,
                             late, taken.count, m_inputs.Size(), m_decoded.size());
                    m_times = {};
                }
                continue;
            }
            DecodeInput(lk, pictures);
        }
    }

    // EDEN_NX2_VDEC_AHEAD: the decoding half of DecodeLoop, which then only fills the images.
    void DecodeAheadLoop() {
        Common::SetCurrentThreadName("nx2:vdec-ahead");
        std::vector<Tegra::Host1x::Nx2Picture> pictures;
        std::unique_lock lk{m_mutex};
        while (true) {
            // After a flush not before DecodeLoop dropped the old frames, or it drops new ones.
            m_cv.wait(lk, [&] {
                return m_quit || m_flush_decoder ||
                       (!m_flush && !m_inputs.Empty() && m_decoded.size() < MaxDecodedOwnThread);
            });
            if (m_quit) {
                return;
            }
            if (m_flush_decoder) {
                m_flush_decoder = false;
                if (const auto decoder = m_decoder) {
                    lk.unlock();
                    decoder->Reset();
                    lk.lock();
                }
                continue;
            }
            DecodeInput(lk, pictures);
            m_cv.notify_all();
        }
    }

    // Decodes the first queued input into m_decoded (lk holds m_mutex, released meanwhile).
    void DecodeInput(std::unique_lock<std::mutex>& lk,
                     std::vector<Tegra::Host1x::Nx2Picture>& pictures) {
        Nx2VideoInputQueue::Input input = m_inputs.Pop();
        if (!m_stream_ended && !m_end_queued) {
            m_ready->room.store(m_inputs.HasRoom(), std::memory_order_relaxed);
        }
        std::string codec = m_codec;
        if (codec.empty() && Tegra::Host1x::IsH264Stream(input.data)) {
            codec = "video/avc";
            m_codec = codec;
            LOG_INFO(Service, "{} empty codec, detected H.264 stream: using \"{}\"",
                     GetServiceName(), codec);
        }
        auto decoder = m_decoder;
        const bool last_queued = m_inputs.Empty();
        lk.unlock();
        if (!decoder || decoder->Name() != codec) {
            decoder = std::make_shared<Tegra::Host1x::Nx2VideoDecoder>(codec, m_ahead);
        }
        pictures.clear();
        const auto decode_start = std::chrono::steady_clock::now();
        decoder->Decode(input.data, input.pts, pictures);
        if (input.end) {
            decoder->Drain(pictures);
        } else if (m_ahead && last_queued) {
            decoder->TakeHeld(pictures); // the client may wait for these before it sends more
        }
        const auto decode_time = std::chrono::steady_clock::now() - decode_start;
        if (!pictures.empty()) {
            system.GPU().RecordNx2VideoFrame();
        }
        lk.lock();
        m_decoder = decoder;
        const bool flushed = m_ahead ? m_flush_decoder : m_flush;
        m_times.decode.Add(decode_time);
        Common::Nx2VdecRecorder::Record("vdec#{} input pts {} us ({} bytes{}): {} pictures{}",
                                        m_id, input.pts, input.data.size(),
                                        input.end ? ", end of stream" : "", pictures.size(),
                                        flushed ? ", dropped by a flush" : "");
        if (flushed) {
            return;
        }
        for (auto& picture : pictures) {
            const u64 pts = picture.pts;
            m_decoded.push_back({std::move(picture), pts, false});
        }
        if (input.end) {
            // The client stops at the frame marked end of stream; give it one even when the
            // last input held no picture. Only a picture from this input may carry the mark:
            // marking an earlier one still waiting for an image hands out one frame fewer
            // than the client counts, and its next 213 finds the ring empty (0x1c286f), which
            // title 4 panics on as a video ends. Kirby Air Riders never shows the marked frame,
            // and when it comes ahead of its time the movie never finishes, so it always gets an
            // empty one after the last picture.
            const bool kirby_air_riders =
                system.GetApplicationProcessProgramID() == 0x040077201BE50000ULL;
            if (pictures.empty() || (m_ahead && input.data.empty()) || kirby_air_riders) {
                m_decoded.push_back({std::nullopt, input.pts, true});
            } else {
                m_decoded.back().end = true;
            }
        }
    }

    // EDEN_NX2_VDEC_AHEAD=1 (on for Ocarina of Time only): AV1 movies are decoded on a thread of
    // their own, more frames ahead and several at once. Its menu movie has a frame of 500 KB and
    // more twice a second that takes 70 to 150 ms.
    static bool DecodesAhead() {
        static Common::Nx2Switch::Cache<bool> cache;
        return cache.Get([] {
            const char* value = Common::Nx2Switch::GetEnv("EDEN_NX2_VDEC_AHEAD");
            return value != nullptr && value[0] != '0';
        });
    }

    // EDEN_NX2_VDEC_EOS_DRAIN=1 (off by default, on for Mario Kart World): the end-of-stream drain.
    static bool DrainsEndOfStream() {
        static Common::Nx2Switch::Cache<bool> cache;
        return cache.Get([] {
            const char* value = Common::Nx2Switch::GetEnv("EDEN_NX2_VDEC_EOS_DRAIN");
            return value != nullptr && value[0] != '0';
        });
    }

    // Hands every free image out as an end-of-stream frame (m_mutex held); returns the syncpoint.
    u32 DrainFreeAsEndOfStream() {
        auto& syncpoints = system.Host1x().GetSyncpointManager();
        if (!m_free.empty()) {
            LOG_INFO(Service, "{} end of stream: {} released images handed out as final frames",
                     GetServiceName(), m_free.size());
        }
        while (!m_free.empty()) {
            const u32 image = m_free.front();
            m_free.pop_front();
            m_release_fences.erase(image);
            m_outputs.push_back(
                {image, m_last_output.width, m_last_output.height, m_last_output.pts, true});
            if (m_completed_free.erase(image) == 0) {
                syncpoints.IncrementGuest(m_syncpoint);
            }
            Common::Nx2VdecRecorder::Record(
                "vdec#{} image {} handed back as an end-of-stream frame, syncpoint {} = {}", m_id,
                image, m_syncpoint, syncpoints.GetGuestSyncpointValue(m_syncpoint));
        }
        return static_cast<u32>(syncpoints.GetGuestSyncpointValue(m_syncpoint));
    }

    // Waits (bounded) until the client's reads of an image it gave back have passed.
    void WaitForRelease(const Fence& fence) {
        if (fence.syncpoint >= HostSyncpoints) {
            return;
        }
        auto& syncpoints = system.Host1x().GetSyncpointManager();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds{100};
        while (!syncpoints.IsReadyGuest(fence.syncpoint, fence.value) &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        if (!syncpoints.IsReadyGuest(fence.syncpoint, fence.value)) {
            Common::Nx2VdecRecorder::Record(
                "vdec#{} release fence syncpoint {} = {} not reached in 100 ms (now {})", m_id,
                fence.syncpoint, fence.value, syncpoints.GetGuestSyncpointValue(fence.syncpoint));
        }
    }

    // Converts a decoded frame for an output image, into bytes (block-linear: then into m_tiled).
    void ConvertFrame(Tegra::Host1x::Nx2VideoDecoder& decoder,
                      const Tegra::Host1x::Nx2Picture& picture, const FrameTarget& target,
                      std::vector<u8>& bytes) {
        const auto& layout = target.layout;
        // A frame larger than the image is scaled down to it.
        const u32 width = std::min(picture.width, layout.width);
        const u32 height = std::min(picture.height, layout.height);
        bytes.resize(layout.size);
        if (!target.block_linear) {
            decoder.Render(picture, layout.format, width, height, layout.pitch,
                           layout.chroma_offset, bytes);
            return;
        }
        // Read on the GPU: RGBA (the blit's format 0xd5) in the native block-linear layout,
        // 16-GOB blocks.
        decoder.Render(picture, Tegra::Host1x::Nx2PictureFormat::Rgba8, width, height,
                       layout.pitch, 0, bytes);
        m_tiled.resize(layout.size);
        Tegra::Texture::SwizzleTexture(m_tiled, bytes, 4, static_cast<u32>(layout.pitch / 4),
                                       layout.height, 1, 4, 0, 1, true);
    }

    // Writes a decoded frame into an output image; returns the size the frame reports.
    std::pair<u32, u32> WriteImage(Tegra::Host1x::Nx2VideoDecoder* decoder, u32 image_id,
                                   const Decoded& frame, std::vector<u8>& bytes) {
        const auto image_mutex = m_objects->DecoderMutex(image_id);
        std::unique_lock<std::mutex> image_lock;
        if (image_mutex) {
            image_lock = std::unique_lock{*image_mutex};
        }
        u64 address{};
        Nx2DecoderImageLayout layout{};
        bool block_linear{};
        {
            std::scoped_lock lk{m_objects->mutex};
            const auto image = m_objects->images.find(image_id);
            if (image == m_objects->images.end() || image->second.decoder_mutex != image_mutex) {
                return {m_width, m_height};
            }
            layout = Nx2CalculateDecoderImageLayout(image->second.preference.data());
            block_linear = image->second.gpu_read &&
                           layout.format != Tegra::Host1x::Nx2PictureFormat::Nv12;
            const auto memory = m_objects->memories.find(image->second.memory);
            if (memory != m_objects->memories.end() && memory->second.address != 0) {
                address = memory->second.address + image->second.offset;
            }
        }
        if (!frame.picture || decoder == nullptr || address == 0 ||
            system.ApplicationProcess() == nullptr) {
            return {std::min(m_width, layout.width), std::min(m_height, layout.height)};
        }
        const u32 width = std::min(frame.picture->width, layout.width);
        const u32 height = std::min(frame.picture->height, layout.height);
        const FrameTarget target{layout, block_linear};
        if (!m_converted || m_target != target) {
            ConvertFrame(*decoder, *frame.picture, target, bytes);
        }
        m_target = target;
        auto& memory = system.ApplicationMemory();
        if (block_linear) {
            memory.WriteBlock(address, m_tiled.data(), m_tiled.size());
            if (const auto device =
                    Nvidia::Devices::Nx2GpuMemoryRegistry::Get().DeviceAddressOf(address)) {
                system.GPU().InvalidateRegion(*device, m_tiled.size());
            }
            return {width, height};
        }
        DumpFrame(bytes, layout, width, height);
        memory.WriteBlock(address, bytes.data(), layout.pitch * height);
        if (layout.format == Tegra::Host1x::Nx2PictureFormat::Nv12) {
            memory.WriteBlock(address + layout.chroma_offset, bytes.data() + layout.chroma_offset,
                              layout.pitch * ((height + 1) / 2));
        }
        // The game samples the image on the GPU: drop the texture cache's copy of the old frame.
        if (const auto device = Nvidia::Devices::Nx2GpuMemoryRegistry::Get().DeviceAddressOf(address)) {
            system.GPU().InvalidateRegion(*device, layout.size);
        }
        // A 428/426 that came in while this frame was written didn't see it: relayout it here.
        bool relayout = false;
        if (layout.format != Tegra::Host1x::Nx2PictureFormat::Nv12) {
            std::scoped_lock lk{m_objects->mutex};
            if (const auto image = m_objects->images.find(image_id);
                image != m_objects->images.end()) {
                relayout = image->second.gpu_read;
                image->second.pitch_frame = !relayout;
            }
        }
        if (relayout) {
            Nx2RelayoutDecoderImage(system, address, layout);
        }
        return {width, height};
    }

    // EDEN_NX2_VDEC_DUMP=<dir>: save the luma of every 120th decoded frame, a quarter of its size,
    // as nx2-vdec-<frame>.pgm, plus the full-size luma (-y.pgm) and the NV12 chroma (-uv.pgm, U
    // left of V) (to check what the decoder wrote, apart from how the game shows it).
    void DumpFrame(const std::vector<u8>& bytes, const Nx2DecoderImageLayout& layout, u32 width,
                   u32 height) {
        static const char* const directory = std::getenv("EDEN_NX2_VDEC_DUMP");
        if (directory == nullptr || (m_frames_out % 120) != 0) {
            return;
        }
        const bool nv12 = layout.format == Tegra::Host1x::Nx2PictureFormat::Nv12;
        const u32 bpp = nv12 ? 1 : 4;
        const u32 w = width / 4;
        const u32 h = height / 4;
        const std::string path = fmt::format("{}/nx2-vdec-{:05}.pgm", directory, m_frames_out + 1);
        if (std::FILE* file = std::fopen(path.c_str(), "wb")) {
            std::fprintf(file, "P5 %u %u 255\n", w, h);
            for (u32 y = 0; y < h; ++y) {
                for (u32 x = 0; x < w; ++x) {
                    std::fputc(bytes[y * 4 * layout.pitch + x * 4 * bpp], file);
                }
            }
            std::fclose(file);
        }
        if (!nv12) {
            return;
        }
        // Full-size luma, and the chroma plane with U on the left half and V on the right, so
        // blocks too small or too colourful for the quarter-size luma above still show.
        const std::string base = fmt::format("{}/nx2-vdec-{:05}", directory, m_frames_out + 1);
        if (std::FILE* file = std::fopen((base + "-y.pgm").c_str(), "wb")) {
            std::fprintf(file, "P5 %u %u 255\n", width, height);
            for (u32 y = 0; y < height; ++y) {
                std::fwrite(bytes.data() + y * layout.pitch, 1, width, file);
            }
            std::fclose(file);
        }
        if (std::FILE* file = std::fopen((base + "-uv.pgm").c_str(), "wb")) {
            const u32 cw = width / 2;
            const u32 ch = height / 2;
            std::fprintf(file, "P5 %u %u 255\n", cw * 2, ch);
            for (u32 y = 0; y < ch; ++y) {
                const u8* row = bytes.data() + layout.chroma_offset + y * layout.pitch;
                for (u32 x = 0; x < cw; ++x) {
                    std::fputc(row[x * 2], file);
                }
                for (u32 x = 0; x < cw; ++x) {
                    std::fputc(row[x * 2 + 1], file);
                }
            }
            std::fclose(file);
        }
    }

    struct ReadyState {
        std::mutex mutex;
        Kernel::KEvent* event{};
        std::atomic<bool> room{true}; ///< The input queue takes more frames
        bool running{true};           ///< Between Start and Stop/Finalize
    };

    static u32 NextSessionId() {
        static std::atomic<u32> next{};
        return ++next;
    }

    // While stopped the ready event stays clear (after Lichii's Nx2VideoReadyState).
    void SetRunning(bool value) {
        std::scoped_lock lk{m_ready->mutex};
        m_ready->running = value;
        if (m_ready->event != nullptr && !value) {
            m_ready->event->Clear(system.Kernel());
        }
    }

    bool IsRunning() const {
        std::scoped_lock lk{m_ready->mutex};
        return m_ready->running;
    }

    void Start(HLERequestContext& ctx) {
        Log(ctx, "start");
        {
            std::scoped_lock lk{m_mutex};
            if (std::exchange(m_late_fences, false)) {
                CompleteHandedFences();
            }
            std::scoped_lock ready_lk{m_ready->mutex};
            m_ready->running = true;
            if (m_ready->event != nullptr && m_ready->room.load(std::memory_order_relaxed)) {
                m_ready->event->Signal(system.Kernel());
            }
        }
        TipcReplyWords(ctx, {});
    }

    KernelHelpers::ServiceContext m_context;
    std::shared_ptr<Nx2NativeObjects> m_objects;
    Kernel::KEvent* m_event{};
    std::shared_ptr<ReadyState> m_ready = std::make_shared<ReadyState>();
    std::shared_ptr<Core::Timing::EventType> m_ready_timer;
    u64 m_submitted{};
    std::vector<u8> m_tiled; ///< Decode thread: block-linear copy of a frame (ConvertFrame)
    std::optional<FrameTarget> m_target; ///< Decode thread: of the last frame written
    bool m_converted{}; ///< Decode thread: the first of m_decoded is converted for m_target
    const u32 m_id = NextSessionId(); ///< Tells sessions apart in the recorder
    u32 m_syncpoint{NoSyncpoint}; ///< Counts finished frames (allocated at the first register)
    u32 m_sync_base{};            ///< Its value before the first frame

    // Shared with the decode thread.
    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::shared_ptr<Tegra::Host1x::Nx2VideoDecoder> m_decoder;
    bool m_ahead{};         ///< Set before the threads start: m_decode_worker decodes
    bool m_flush_decoder{}; ///< m_flush, for m_decode_worker
    std::string m_codec;
    u32 m_width{};
    u32 m_height{};
    u32 m_handed{}; ///< Output images handed out (registered or released) so far
    u64 m_frames_out{};
    Nx2VideoInputQueue m_inputs;
    std::deque<Decoded> m_decoded;     ///< Waiting for a free output image
    std::deque<u32> m_free;            ///< Output images, in the order the client acquires them
    std::map<u32, Fence> m_release_fences;
    std::set<u32> m_completed_free;    ///< Free images whose fences CompleteHandedFences passed
    bool m_writing{};                  ///< DecodeLoop is writing an image it took from m_free
    bool m_writing_completed{};        ///< CompleteHandedFences passed that image's fence
    bool m_late_fences{};              ///< Repeated post-Stop release waiting for DecodeLoop
    std::deque<Output> m_outputs;      ///< Finished, for 213
    FrameTimes m_times;
    Output m_last_output{};            ///< Size and pts for synthetic end-of-stream frames
    bool m_stream_ended{};             ///< End-of-stream frame handed out, nothing submitted since
    bool m_end_queued{};               ///< End of stream submitted, not yet handed out
    bool m_flush{};
    bool m_quit{};
    std::thread m_worker;
    std::thread m_decode_worker;
};

// Placeholder for the Switch 2 graphics-system server that nn::gsv::BootWithRemoteMemory talks
// to over TIPC. Nothing behind it is emulated: commands succeed and are logged, so boot can show
// what comes next. Commands 202 and 1402 hand out the syncpt and nvsrv sessions the SDK uses.
class INx2GraphicsSystemSession final : public ServiceFramework<INx2GraphicsSystemSession> {
public:
    explicit INx2GraphicsSystemSession(Core::System& system_)
        : ServiceFramework{system_, "nx2:gsv"}, m_context{system_, "nx2:gsv"} {
        RegisterHandlersTipc({
            {4, &INx2GraphicsSystemSession::Stub, "Boot (Switch 2, guessed)"},
            {5, &INx2GraphicsSystemSession::Stub, "Unknown5"},
            {101, &INx2GraphicsSystemSession::Stub, "Unknown101"},
            {202, &INx2GraphicsSystemSession::OpenSyncptSession, "OpenSyncptSession (guessed)"},
            {204, &INx2GraphicsSystemSession::AttachSyncptMemory, "AttachSyncptMemory (guessed)"},
            {305, &INx2GraphicsSystemSession::OpenViSession, "OpenViSession (guessed)"},
            {497, &INx2GraphicsSystemSession::OpenGpuSession, "OpenGpuSession (guessed)"},
            {111, &INx2GraphicsSystemSession::CreateNativeMemory, "CreateNativeMemory"},
            {112, &INx2GraphicsSystemSession::DestroyNativeMemory, "DestroyNativeMemory"},
            {114, &INx2GraphicsSystemSession::BindNativeMemory, "BindNativeMemory"},
            {115, &INx2GraphicsSystemSession::QueryGrantedFeatures, "QueryGrantedFeatures"},
            {314, &INx2GraphicsSystemSession::ConfigureWindowImagePool, "DestroyNativeWindowAliasImagePool"},
            {315, &INx2GraphicsSystemSession::ConfigureWindowImagePool, "CreateNativeWindowAliasImagePool"},
            {423, &INx2GraphicsSystemSession::BindNativeGpuMemory, "BindNativeGpuMemory"},
            {429, &INx2GraphicsSystemSession::CreateNativeImage, "CreateNativeImage"},
            {430, &INx2GraphicsSystemSession::DestroyNativeImage, "DestroyNativeImage"},
            {426, &INx2GraphicsSystemSession::QueryNativeImage, "MapNativeImage"},
            {427, &INx2GraphicsSystemSession::UnmapNativeImage, "UnmapNativeImage"},
            {428, &INx2GraphicsSystemSession::QueryNativeImage, "QueryNativeImage"},
            {435, &INx2GraphicsSystemSession::CalculateNativeImageSize, "CalculateNativeImageSize"},
            {1402, &INx2GraphicsSystemSession::OpenNvsrvSession, "OpenNvsrvSession (guessed)"},
            {1510, &INx2GraphicsSystemSession::CalculateRequirements, "CalculateRequirements"},
            {991, &INx2GraphicsSystemSession::CalculateDecoderImagePoolBuffer,
             "CalculateDecoderImagePoolBuffer"},
            {901, &INx2GraphicsSystemSession::Stub, "VideoInitialize (guessed)"},
            {902, &INx2GraphicsSystemSession::OpenVideoSession, "OpenVideoDecoderSession (guessed)"},
            {903, &INx2GraphicsSystemSession::Stub, "VideoFinalize (guessed)"},
            {906, &INx2GraphicsSystemSession::OpenVideoSession, "OpenVideoDecoderSessionWithVersion"},
            {1001, &INx2GraphicsSystemSession::Stub, "VideoInitialize2 (guessed)"},
            {1002, &INx2GraphicsSystemSession::OpenVideoSession, "OpenVideoDecoderSession2 (guessed)"},
            {1003, &INx2GraphicsSystemSession::Stub, "VideoFinalize2 (guessed)"},
            {601, &INx2GraphicsSystemSession::Stub, "CameraInitialize (guessed)"},
            {602, &INx2GraphicsSystemSession::OpenCameraSession, "OpenCameraContext (guessed)"},
            {1201, &INx2GraphicsSystemSession::Stub, "ChatInitialize (guessed)"},
            {1202, &INx2GraphicsSystemSession::OpenChatSession, "OpenChatSession (guessed)"},
            // Same request as 429: nn::chat::gsv::CreateImagePool (GameChat camera images).
            {1211, &INx2GraphicsSystemSession::CreateNativeImage, "CreateChatImagePool (guessed)"},
            {1291, &INx2GraphicsSystemSession::CalculateChatImagePoolSize,
             "CalculateChatImagePoolSize (guessed)"},
            {911, &INx2GraphicsSystemSession::CreateDecoderImage, "CreateDecoderImage"},
            {912, &INx2GraphicsSystemSession::DestroyNativeImage, "DestroyDecoderImage"},
            {961, &INx2GraphicsSystemSession::GetCpuImageDescriptor, "GetCpuUserImageDescriptor"},
        });
    }

    ~INx2GraphicsSystemSession() override {
        if (m_syncpt_memory != nullptr) {
            system.Host1x().GetSyncpointManager().ClearGuestMirror(this);
        }
        if (m_syncpt_poll) {
            system.CoreTiming().UnscheduleEvent(m_syncpt_poll);
        }
        for (auto* event : m_syncpt_events) {
            if (event != nullptr) {
                m_context.CloseEvent(event);
            }
        }
    }

private:
    // Index of the first raw data word of a TIPC request: header (2 words), then an optional
    // special header with pid and copy/move handle words.
    static size_t TipcDataOffset(const u32* cmd_buf) {
        if ((cmd_buf[1] & 0x80000000) == 0) {
            return 2;
        }
        const u32 desc = cmd_buf[2];
        return 3 + ((desc & 1) ? 2 : 0) + ((desc >> 1) & 0xF) + ((desc >> 5) & 0xF);
    }

    void Stub(HLERequestContext& ctx) {
        const auto* cmd_buf = ctx.CommandBuffer();
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC {} [2]={:#x} [3]={:#x} [4]={:#x} [5]={:#x}",
                    ctx.GetCommand(), cmd_buf[2], cmd_buf[3], cmd_buf[4], cmd_buf[5]);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    // nn::codec::video::detail::ipc::Initialize sends 901, 902, 1001, 1002. 902 and 1002 return
    // a session handle at word 3 and the result at word 4; left to the auto stub, the handle was 0
    // and InitializeVp9Decoder failed with 2001-0114 (title 1 aborts when a movie starts).
    // Newer SDKs (nn::codec::video::detail::InitializeServerContext) send 906(u8, u64 decoder
    // library version) instead of 902; title 4 sends version 0x3'00030000 and aborted with
    // InvalidHandle at its first movie while 906 was auto-stubbed.
    void OpenVideoSession(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const bool second = ctx.GetCommand() == 1002;
        LOG_INFO(Service, "nx2:gsv TIPC {} [2]={:#x} [3]={:#x} [4]={:#x}, returning a video decoder session",
                 ctx.GetCommand(), w[2], w[3], w[4]);
        ReturnRawSession(system, ctx,
                         std::make_shared<INx2VideoSession>(system, m_objects,
                                                            second ? "nx2:vdec2" : "nx2:vdec"));
    }

    // nn::camera::sdk::CreateCameraContext sends 601() then 602(u64 1), which returns the camera
    // context session (handle at word 3, result at word 4). Auto-stubbed, 602 had no handle, the
    // SDK sent 603 (destroy) and title 1 (1.8.0) aborted with 2034-0000. Its commands fall
    // through to the nx2 auto stub.
    void OpenCameraSession(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 602, returning a nx2:camera session");
        ReturnRawSession(system, ctx,
                         std::make_shared<INx2StubInterface>(
                             system, INx2StubInterface::InternName("nx2:camera")));
    }

    // nn::chat::gsv::Initialize sends 1201 then 1202, the same pair as 901/902 and 1001/1002.
    // Left to the auto stub it aborted with 2162-0001 (GameChat), so 1202 gets a session too.
    void OpenChatSession(HLERequestContext& ctx) {
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 1202, returning a nx2:chat session");
        ReturnRawSession(system, ctx, std::make_shared<INx2ChatGsvSession>(system));
    }

    void OpenSyncptSession(HLERequestContext& ctx) {
        // Used by nn::syncpt::sdk::InitializeEx; handle at word 3, result at word 4.
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 202, returning a nx2:syncpt session");
        ReturnRawSession(system, ctx, std::make_shared<INx2SyncptSession>(system));
    }

    // nn::syncpt::sdk::InitializeEx sends two transfer memories (0x1000 bytes RW, then 0x2000
    // bytes the client maps read-only) and expects the server to have written a header into the
    // second one: u32 version (must be 1) at +0, u32 base id at +4, u32 count at +8 (the client
    // requires ((count + 0x40) >> 6) - 1 < 0x40), then offsets of: the u64 syncpoint values (RO,
    // +0xc), the RW "armed" summary word (+0x10), the RO summary word (+0x14), the RW armed bits
    // (+0x18) and the RO acknowledge bits (+0x1c).
    // To wait, the client makes its RW bit differ from the RO bit, signals the first returned
    // event (it attaches that handle as writable), and waits on the second until the server makes
    // the bits equal again; it then rereads the value and rearms if the threshold isn't reached.
    // Reply: the two handles (words 3 and 4), then the result.
    static constexpr u32 SyncptValuesOffset = 0x40;   // RO, u64 per syncpoint
    static constexpr u32 SyncptRoSummaryOffset = 0x1040;
    static constexpr u32 SyncptRoBitsOffset = 0x1100; // RO, up to 0x40 u64 words
    static constexpr u32 SyncptRwSummaryOffset = 0x0;
    static constexpr u32 SyncptRwBitsOffset = 0x100;  // RW, up to 0x40 u64 words
    static constexpr u32 HostSyncpoints = 192;        // Tegra::Host1x::SyncpointManager

    void AttachSyncptMemory(HLERequestContext& ctx) {
        // RequestParser doesn't skip TIPC handle words, so read the raw data words.
        const auto* cmd_buf = ctx.CommandBuffer();
        const size_t data = TipcDataOffset(cmd_buf);
        const u32 version_requested = cmd_buf[data];
        const u32 max_syncpoints = std::min<u32>(cmd_buf[data + 1], (0x1000 - 0x40) / 8);
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 204, version={} max_syncpoints={:#x}",
                    version_requested, max_syncpoints);

        auto rw = ctx.GetObjectFromHandle<Kernel::KTransferMemory>(ctx.GetCopyHandle(0));
        auto ro = ctx.GetObjectFromHandle<Kernel::KTransferMemory>(ctx.GetCopyHandle(1));
        if (rw.IsNotNull() && ro.IsNotNull() && ro->GetSize() >= 0x2000) {
            m_syncpt_memory = &ro->GetOwner()->GetMemory();
            m_syncpt_rw = GetInteger(rw->GetSourceAddress());
            m_syncpt_ro = GetInteger(ro->GetSourceAddress());
            m_syncpt_count = max_syncpoints;
            auto& memory = *m_syncpt_memory;
            memory.Write32(m_syncpt_ro + 0x00, 1); // version
            memory.Write32(m_syncpt_ro + 0x04, 0); // base id (guess)
            memory.Write32(m_syncpt_ro + 0x08, max_syncpoints);
            memory.Write32(m_syncpt_ro + 0x0c, SyncptValuesOffset);
            memory.Write32(m_syncpt_ro + 0x10, SyncptRwSummaryOffset);
            memory.Write32(m_syncpt_ro + 0x14, SyncptRoSummaryOffset);
            memory.Write32(m_syncpt_ro + 0x18, SyncptRwBitsOffset);
            memory.Write32(m_syncpt_ro + 0x1c, SyncptRoBitsOffset);
            UpdateSyncptValues();
            // Mirror each guest increment as it happens, before the waits it meets are answered:
            // the client's TryWaitNativeSync reads this page, and a client woken by an answered
            // wait (nx2:syncpt 201) before the next poll read the old value. Yoshi and the
            // Mysterious Book's movie player then aborted on purpose (2162-0001) a few minutes in.
            // The page is the client's own transfer memory, which the GPU doesn't cache, so the
            // write doesn't reach the rasterizer while the syncpoint lock is held.
            system.Host1x().GetSyncpointManager().SetGuestMirror(
                this, [memory = m_syncpt_memory, values = m_syncpt_ro + SyncptValuesOffset,
                 count = std::min(m_syncpt_count, HostSyncpoints)](u32 id, u32 value) {
                    if (id < count) {
                        memory->Write64(values + u64{id} * 8, value);
                    }
                });
            if (!m_syncpt_poll) {
                m_syncpt_poll = Core::Timing::CreateEvent(
                    "nx2:gsv:SyncptPoll",
                    [this](s64, std::chrono::nanoseconds) -> std::optional<std::chrono::nanoseconds> {
                        PollSyncpts();
                        return std::nullopt;
                    });
                system.CoreTiming().ScheduleLoopingEvent(SyncptPollInterval, SyncptPollInterval,
                                                         m_syncpt_poll);
            }
        } else {
            LOG_ERROR(Service, "nx2:gsv TIPC 204: missing syncpt transfer memory");
        }

        if (m_syncpt_events[0] == nullptr) {
            m_syncpt_events[0] = m_context.CreateEvent("nx2:gsv:SyncptRequest");
            m_syncpt_events[1] = m_context.CreateEvent("nx2:gsv:SyncptNotify");
        }
        IPC::ResponseBuilder rb{ctx, 2, 2, 0};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, *m_syncpt_events[0]); // signalled by the client
        rb.PushCopyObjects(ctx, m_syncpt_events[1]->GetReadableEvent());
    }

    // Mirrors Eden's guest syncpoint values into the shared RO page. Returns true if any changed.
    bool UpdateSyncptValues() {
        auto& manager = system.Host1x().GetSyncpointManager();
        bool changed = false;
        manager.WithGuestValuesStable([&] {
            for (u32 id = 0; id < std::min(m_syncpt_count, HostSyncpoints); ++id) {
                const u64 value = manager.GetGuestSyncpointValue(id);
                const u64 address = m_syncpt_ro + SyncptValuesOffset + id * 8;
                if (m_syncpt_memory->Read64(address) != value) {
                    m_syncpt_memory->Write64(address, value);
                    changed = true;
                }
            }
        });
        return changed;
    }

    // Answers every armed wait: the value page is current, so the client rechecks its threshold
    // and rearms if it still has to wait. Acknowledging without a value change costs the client a
    // wakeup per poll, which keeps waits whose syncpoint we never see from hanging.
    void PollSyncpts() {
        if (m_syncpt_memory == nullptr) {
            return;
        }
        UpdateSyncptValues();
        auto& manager = system.Host1x().GetSyncpointManager();
        bool acked = false;
        const u32 words = (m_syncpt_count + 63) / 64;
        for (u32 w = 0; w < words; ++w) {
            const u64 rw_bits = m_syncpt_memory->Read64(m_syncpt_rw + SyncptRwBitsOffset + w * 8);
            const u64 ro_address = m_syncpt_ro + SyncptRoBitsOffset + w * 8;
            if (m_syncpt_memory->Read64(ro_address) != rw_bits) {
                m_syncpt_memory->Write64(ro_address, rw_bits);
                acked = true;
            }
            // A wait armed on a syncpoint that moved is woken too: re-arming the same bit leaves
            // the bit set unchanged, and a client that only re-arms would sleep until its own
            // timeout (Yoshi and the Mysterious Book stuck while a level loads). The page cannot
            // say, the mirror has already updated it.
            if (w < HostSyncpoints / 64 && (rw_bits & manager.TakeMovedGuest(w)) != 0) {
                acked = true;
            }
        }
        m_syncpt_memory->Write64(m_syncpt_ro + SyncptRoSummaryOffset,
                                 m_syncpt_memory->Read64(m_syncpt_rw + SyncptRwSummaryOffset));
        if (acked) {
            m_syncpt_events[1]->Signal(system.Kernel());
        }
    }

    // nn::gsv::shim::CalculateRequirements(u64* size, u64* alignment, preference, u32): the 0x40-byte
    // InterModuleUserImagePreference (words 2..17) and a u32 (word 18). A block-linear preference
    // (MakeInterModuleBlockUserImagePreference) holds kind 2 at word 3, (width - 1) | (height - 1)
    // << 16 at word 4, two u32s at words 6-7 and the pixel format at word 8. Reply: result, u64
    // size, u64 alignment; the client raises the alignment to at least 4 KiB and rounds the size.
    void CalculateRequirements(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const auto layout = Nx2CalculateImageLayout(w + 2);
        LOG_DEBUG(Service, "nx2:gsv 1510 kind={} {}x{} block={} pitch={:#x} format={} -> size={:#x} align={:#x}",
                  w[3], layout.width, layout.height, layout.block_height_log2, layout.pitch, w[8],
                  layout.size, layout.alignment);
        TipcReplyWords(ctx, {static_cast<u32>(layout.size), static_cast<u32>(layout.size >> 32),
                             static_cast<u32>(layout.alignment),
                             static_cast<u32>(layout.alignment >> 32)});
    }

    // nn::codec::CalculateDecoderImagePoolBuffer(size*, alignment*, VideoDecoderImagePreference,
    // u32 count) sends 991(preference[16], u32 count) and reads result, u64 size, u64 alignment;
    // the client raises the alignment to at least 4 KiB and rounds the size up to it. The
    // preference (MakeDecodeImagePreference) holds an output layout code at word 1 (1/4 for
    // format 3, which the movie player uses, read here as NV12) and (width - 1) | (height - 1) << 16
    // at word 2. Left to the auto stub, the reply words keep the request's, so the size became
    // 0x167027f'00000001 and title 1's movie player aborted (main+0x19e5b58) when its first movie
    // started. Sizes are block-linear NV12 (luma, then half-height chroma, 128-row blocks) or 4
    // bytes per pixel for the other codes; nothing is decoded into them yet.
    void CalculateDecoderImagePoolBuffer(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const auto layout = Nx2CalculateDecoderImageLayout(w + 2);
        const u32 count = std::max<u32>(w[18], 1);
        const u64 size = layout.size * count;
        const u64 alignment = 64 * 128;
        LOG_INFO(Service, "nx2:gsv 991 decoder image pool code={} {}x{} count={} -> size={:#x}",
                 layout.code, layout.width, layout.height, count, size);
        TipcReplyWords(ctx, {static_cast<u32>(size), static_cast<u32>(size >> 32),
                             static_cast<u32>(alignment), static_cast<u32>(alignment >> 32)});
    }

    // 435(preference[16], u32 count): result, u64 size of a GPU native image.
    void CalculateNativeImageSize(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 size = Nx2CalculateImageLayout(w + 2).size * std::max<u32>(w[18], 1);
        LOG_DEBUG(Service, "nx2:gsv 435 count={} -> size={:#x}", w[18], size);
        TipcReplyWords(ctx, {static_cast<u32>(size), static_cast<u32>(size >> 32)});
    }

    static u64 Pair(const u32* w, size_t i) {
        return u64{w[i]} | (u64{w[i + 1]} << 32);
    }

    // 111(u8 mode at word 2, u64 size): result, u32 native memory id.
    void CreateNativeMemory(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u64 size = Pair(w, 3);
        std::scoped_lock lk{m_objects->mutex};
        const u32 id = m_objects->next_memory++;
        m_objects->memories[id] = {size, 0};
        LOG_INFO(Service, "nx2:gsv 111 CreateNativeMemory mode={} size={:#x} -> id {}", w[2] & 0xFF,
                 size, id);
        TipcReplyWords(ctx, {id});
    }

    void DestroyNativeMemory(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        std::vector<std::optional<std::pair<u64, u64>>> unmaps;
        {
            std::scoped_lock lk{m_objects->mutex};
            for (auto& [image_id, image] : m_objects->images) {
                if (image.memory == id && image.mapped_here) {
                    unmaps.push_back(TakeDecoderMapping(image));
                }
            }
            m_objects->memories.erase(id);
        }
        for (const auto& range : unmaps) {
            DropDecoderMapping(range);
        }
        LOG_DEBUG(Service, "nx2:gsv 112 DestroyNativeMemory id {}", id);
        TipcReplyWords(ctx, {});
    }

    // 115(u64 requested feature flags): the subset that is granted. A zeroed reply denies every
    // feature (the Duskbloods network test asks for 0x2 and tears its GPU context down without
    // it), so EDEN_NX2_GRANT_FEATURES=1 grants all it asks for. Other titles keep the zeroed reply,
    // the nvdrv-compatible path, until their features are implemented.
    void QueryGrantedFeatures(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        LOG_INFO(Service, "nx2:gsv TIPC 115 features {:#x}", u64{w[2]} | (u64{w[3]} << 32));
        if (const char* value = Common::Nx2Switch::GetEnv("EDEN_NX2_GRANT_FEATURES");
            value != nullptr && value[0] == '1') {
            TipcReplyWords(ctx, {w[2], w[3]});
        } else {
            TipcReplyWords(ctx, {0, 0});
        }
    }

    // 114(u32 id, u64 address, u64 size, u64 flags, u64 offset): back native memory with process
    // memory.
    void BindNativeMemory(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        BindMemory(w[2], Pair(w, 3), Pair(w, 5), "114");
        TipcReplyWords(ctx, {});
    }

    // 423(u32 id, u64 address, u64 size, u32 parent GpuMemoryHandle, u64 offset, ...): back
    // native memory with part of GPU-accessible memory.
    void BindNativeGpuMemory(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        LOG_DEBUG(Service, "nx2:gsv 423 parent={} offset={:#x}", w[7], Pair(w, 8));
        BindMemory(w[2], Pair(w, 3), Pair(w, 5), "423");
        TipcReplyWords(ctx, {});
    }

    void BindMemory(u32 id, u64 address, u64 size, const char* command) {
        std::scoped_lock lk{m_objects->mutex};
        auto& memory = m_objects->memories[id];
        memory.address = address;
        if (memory.size == 0) {
            memory.size = size;
        }
        LOG_INFO(Service, "nx2:gsv {} bind native memory {} at {:#x}+{:#x}", command, id, address,
                 size);
    }

    // 429(preference[16], u32 count, u32 memory id): result, u32 native image id.
    void CreateNativeImage(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        std::scoped_lock lk{m_objects->mutex};
        const u32 id = m_objects->next_image;
        auto& image = m_objects->images[id];
        image.count = std::max<u32>(w[18], 1);
        // nn::gs::sdk::CalculateNativeImageHandle(pool, i) is pool + i, so keep those free.
        m_objects->next_image += image.count;
        image.memory = w[19];
        std::copy_n(w + 2, image.preference.size(), image.preference.begin());
        image.size = Nx2CalculateImageLayout(w + 2).size;
        LOG_INFO(Service,
                 "nx2:gsv {} CreateNativeImage memory={} count={} size={:#x} format={} "
                 "word7={:#x} -> id {}",
                 ctx.GetCommand(), w[19], w[18], image.size, image.preference[6],
                 image.preference[7], id);
        TipcReplyWords(ctx, {id});
    }

    // nn::chat::gsv::CalculateRequiredBufferMemory: 1291(preference[16], u32 count), the request
    // of 1510, replies result, u64 size, u64 alignment. Auto-stubbed, the size became 0x1000 and
    // the camera pool (1211) got memory for none of its images.
    void CalculateChatImagePoolSize(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const auto layout = Nx2CalculateImageLayout(w + 2);
        const u64 size = layout.size * std::max<u32>(w[18], 1);
        LOG_DEBUG(Service, "nx2:gsv 1291 {}x{} count={} -> size={:#x}", layout.width,
                  layout.height, w[18], size);
        TipcReplyWords(ctx, {static_cast<u32>(size), static_cast<u32>(size >> 32),
                             static_cast<u32>(layout.alignment),
                             static_cast<u32>(layout.alignment >> 32)});
    }

    // 428(u32 native image handle) nn::gpu::sdk::QueryNativeImage and 426(u32 handle, u32, u32
    // address space, u8 permission) nn::gpu::sdk::MapNativeImage, used by NVN for images another
    // server created (GameChat's camera pool from 1211). Reply words 3-4 the GPU address of the
    // image (426 only; GPU == CPU address, see Nx2NativeObjects::Memory), 5-6 the u64 offset of
    // the image in its memory, 7-38 a GpuOunceUserImageDescriptor and 39 the flags. The SDK
    // requires descriptor byte 0x00 == 1, byte 0x20 == 1 and a non-zero size at 0x2c (offset at
    // 0x28); NVN reads (width - 1) | (height - 1) << 16 at 0x08 and the layout kind at 0x24 (1
    // takes RGBA formats 0x25/0x37/0x38, 2 the 0x99-0x9c formats). Block height and pitch use
    // the 429 preference words (0x10, 0x14), a guess.
    void QueryNativeImage(HLERequestContext& ctx) {
        const u32 handle = ctx.CommandBuffer()[2];
        if (QueryDecoderImage(ctx, handle)) {
            return;
        }
        std::array<u32, 16> preference{};
        u64 image_offset = 0;
        u64 memory_address = 0;
        {
            std::scoped_lock lk{m_objects->mutex};
            auto it = m_objects->images.upper_bound(handle);
            if (it != m_objects->images.begin()) {
                --it;
                if (handle - it->first < it->second.count) {
                    preference = it->second.preference;
                    image_offset = (handle - it->first) * it->second.size;
                    if (const auto memory = m_objects->memories.find(it->second.memory);
                        memory != m_objects->memories.end()) {
                        memory_address = memory->second.address;
                    }
                }
            }
        }
        const auto layout = Nx2CalculateImageLayout(preference.data());
        const u64 gpu_address = ctx.GetCommand() == 426 ? memory_address + image_offset : 0;
        std::array<u32, 37> words{};
        words[0] = static_cast<u32>(gpu_address);
        words[1] = static_cast<u32>(gpu_address >> 32);
        words[2] = static_cast<u32>(image_offset);
        words[3] = static_cast<u32>(image_offset >> 32);
        u32* const desc = words.data() + 4;
        desc[0] = 1;
        desc[1] = preference[1];
        desc[2] = preference[2];
        desc[4] = layout.block_height_log2;
        desc[5] = static_cast<u32>(layout.pitch / 64);
        desc[8] = 1;
        desc[9] = 1;
        desc[11] = static_cast<u32>(layout.size);
        LOG_WARNING(Service, "(STUBBED) nx2:gsv {} handle={} {}x{} size={:#x} gpu={:#x}",
                    ctx.GetCommand(), handle, layout.width, layout.height, layout.size,
                    gpu_address);
        IPC::ResponseBuilder rb{ctx, static_cast<u32>(2 + words.size())};
        rb.PushRaw<u32>(ResultSuccess.raw);
        for (const u32 w : words) {
            rb.Push<u32>(w);
        }
    }

    // 428/426 for a decoder output image (a movie player blits each one, block-linear RGBA,
    // format 0xd5, block height 16 GOBs, into a texture of its own). The reply: words 3-4 the GPU
    // address, 5-6 the last byte's address, then the descriptor {1, 0, dimensions, .., 0x01000001,
    // 1, offset, size} (offset 0 once mapped). 426 maps the image at its own address for the GPU:
    // decoder pool memory is process memory (114) that no GPU mapping covers, and the blit read
    // zeros (Yoshi and the Mysterious Book's intro movie was black).
    bool QueryDecoderImage(HLERequestContext& ctx, u32 handle) {
        const auto image_mutex = m_objects->DecoderMutex(handle);
        if (!image_mutex) {
            return false;
        }
        std::scoped_lock image_lock{*image_mutex};
        const bool map = ctx.GetCommand() == 426;
        u64 address{};
        u64 size{};
        u64 offset{};
        u32 dimensions{};
        bool register_mapping = false;
        u64 relayout_address{};
        Nx2DecoderImageLayout relayout_layout{};
        {
            std::scoped_lock lk{m_objects->mutex};
            const auto image = m_objects->images.find(handle);
            if (image == m_objects->images.end() || image->second.decoder_mutex != image_mutex) {
                return false;
            }
            const auto memory = m_objects->memories.find(image->second.memory);
            if (memory == m_objects->memories.end() || memory->second.address == 0) {
                return false;
            }
            image->second.gpu_read = true;
            if (std::exchange(image->second.pitch_frame, false)) {
                relayout_address = memory->second.address + image->second.offset;
                relayout_layout = Nx2CalculateDecoderImageLayout(image->second.preference.data());
            }
            offset = image->second.offset;
            size = image->second.size;
            dimensions = image->second.preference[2];
            if (map) {
                address = memory->second.address + offset;
                register_mapping = image->second.gpu_maps++ == 0 &&
                                   !Nvidia::Devices::Nx2GpuMemoryRegistry::Get().DeviceAddressOf(address);
                image->second.mapped_here |= register_mapping;
            }
        }
        if (register_mapping) {
            Nvidia::Devices::Nx2GpuMemoryRegistry::Get().Register(address, size);
        }
        // Frames decoded before the first 428/426 were written pitch-linear.
        if (relayout_address != 0) {
            Nx2RelayoutDecoderImage(system, relayout_address, relayout_layout);
        }
        LOG_INFO(Service, "nx2:gsv {} decoder image {} at {:#x}+{:#x}{}", ctx.GetCommand(), handle,
                 address, size, register_mapping ? ", mapped for the GPU" : "");
        std::array<u32, 37> words{};
        if (map) {
            const u64 last = address + size - 1;
            words[0] = static_cast<u32>(address);
            words[1] = static_cast<u32>(address >> 32);
            words[2] = static_cast<u32>(last);
            words[3] = static_cast<u32>(last >> 32);
        }
        u32* const desc = words.data() + 4;
        desc[0] = 1;
        desc[2] = dimensions;
        desc[8] = 0x01000001;
        desc[9] = 1;
        desc[10] = map ? 0 : static_cast<u32>(offset);
        desc[11] = static_cast<u32>(size);
        IPC::ResponseBuilder rb{ctx, static_cast<u32>(2 + words.size())};
        rb.PushRaw<u32>(ResultSuccess.raw);
        for (const u32 w : words) {
            rb.Push<u32>(w);
        }
        return true;
    }

    // 427(u32 handle, u32 address space, u64 address, u64 last address): undoes a 426. The last
    // unmap of a decoder image drops the GPU mapping 426 made.
    void UnmapNativeImage(HLERequestContext& ctx) {
        const u32 handle = ctx.CommandBuffer()[2];
        const auto image_mutex = m_objects->DecoderMutex(handle);
        std::unique_lock<std::mutex> image_lock;
        if (image_mutex) {
            image_lock = std::unique_lock{*image_mutex};
        }
        std::optional<std::pair<u64, u64>> unmap;
        {
            std::scoped_lock lk{m_objects->mutex};
            if (const auto image = m_objects->images.find(handle);
                image != m_objects->images.end() && image->second.gpu_maps != 0 &&
                --image->second.gpu_maps == 0) {
                unmap = TakeDecoderMapping(image->second);
            }
        }
        DropDecoderMapping(unmap);
        TipcReplyWords(ctx, {});
    }

    // The range 426 mapped for an image, if it did; called with m_objects->mutex held.
    std::optional<std::pair<u64, u64>> TakeDecoderMapping(Nx2NativeObjects::Image& image) {
        image.gpu_maps = 0;
        if (!std::exchange(image.mapped_here, false)) {
            return std::nullopt;
        }
        const auto memory = m_objects->memories.find(image.memory);
        if (memory == m_objects->memories.end() || memory->second.address == 0) {
            return std::nullopt;
        }
        return std::pair{memory->second.address + image.offset, image.size};
    }

    static void DropDecoderMapping(const std::optional<std::pair<u64, u64>>& range) {
        if (range) {
            auto& registry = Nvidia::Devices::Nx2GpuMemoryRegistry::Get();
            registry.Unmap(range->first, range->second);
            registry.ReleaseBacking(range->first, range->second);
        }
    }

    // 911(preference[16], u32 count, u32 memory id) (nn::codec::InitializeDecoderImagePool):
    // result, the id of the first of `count` decoder output images; the client names image i of
    // the pool id + i. They share the pool's memory, one image size apart.
    void CreateDecoderImage(HLERequestContext& ctx) {
        const auto* w = ctx.CommandBuffer();
        const u32 count = std::max<u32>(w[18], 1);
        const auto layout = Nx2CalculateDecoderImageLayout(w + 2);
        std::scoped_lock lk{m_objects->mutex};
        const u32 first = m_objects->next_image;
        m_objects->next_image += count;
        for (u32 i = 0; i < count; ++i) {
            auto& image = m_objects->images[first + i];
            image.memory = w[19];
            std::copy_n(w + 2, image.preference.size(), image.preference.begin());
            image.size = layout.size;
            image.offset = layout.size * i;
            image.decoder = true;
            image.decoder_mutex = std::make_shared<std::mutex>();
        }
        LOG_INFO(Service, "nx2:gsv 911 decoder images {}..{} code={} {}x{} in memory {}", first,
                 first + count - 1, layout.code, layout.width, layout.height, w[19]);
        TipcReplyWords(ctx, {first});
    }

    // 961(u32 image id): result, the 128-byte nn::gsv::CpuUserImageDescriptor that
    // nn::gs::sdk::ReadUserImage* (behind nn::codec::ReadDecoderOutputImage*) copy an image out
    // with: u8 kind at +0; for the pitch-linear kinds (8 RGBA, 9 BGRA, 10 NV12) the plane's
    // offset into the pool memory (u32 +0x8) and row pitch (u64 +0x10), NV12's chroma plane at
    // +0x18/+0x20. 11-13 are the block-linear kinds, not used here.
    void GetCpuImageDescriptor(HLERequestContext& ctx) {
        using Tegra::Host1x::Nx2PictureFormat;
        const u32 id = ctx.CommandBuffer()[2];
        std::array<u32, 32> words{};
        {
            std::scoped_lock lk{m_objects->mutex};
            const auto image = m_objects->images.find(id);
            if (image != m_objects->images.end() && image->second.decoder) {
                const auto layout = Nx2CalculateDecoderImageLayout(image->second.preference.data());
                const u64 offset = image->second.offset;
                words[0] = layout.format == Nx2PictureFormat::Nv12    ? 0xa
                           : layout.format == Nx2PictureFormat::Bgra8 ? 0x9
                                                                      : 0x8;
                words[2] = static_cast<u32>(offset);
                words[4] = static_cast<u32>(layout.pitch);
                if (layout.format == Nx2PictureFormat::Nv12) {
                    words[6] = static_cast<u32>(offset + layout.chroma_offset);
                    words[8] = static_cast<u32>(layout.pitch);
                }
            }
        }
        if (Nx2FirstVideoCommand("nx2:gsv", 961) || words[0] == 0) {
            LOG_INFO(Service, "nx2:gsv 961 image {} -> kind {:#x} offset {:#x} pitch {:#x}", id,
                     words[0], words[2], words[4]);
        }
        TipcReplyWords(ctx, words);
    }

    void DestroyNativeImage(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        const auto image_mutex = m_objects->DecoderMutex(id);
        std::unique_lock<std::mutex> image_lock;
        if (image_mutex) {
            image_lock = std::unique_lock{*image_mutex};
        }
        std::optional<std::pair<u64, u64>> unmap;
        {
            std::scoped_lock lk{m_objects->mutex};
            if (const auto image = m_objects->images.find(id); image != m_objects->images.end()) {
                unmap = TakeDecoderMapping(image->second);
                m_objects->images.erase(image);
            }
        }
        DropDecoderMapping(unmap);
        TipcReplyWords(ctx, {});
    }

    // 315(u32 image, u32 count) / 314(u32 image): add/remove a window alias image pool.
    void ConfigureWindowImagePool(HLERequestContext& ctx) {
        const u32 id = ctx.CommandBuffer()[2];
        const bool create = ctx.GetCommand() == 315;
        std::scoped_lock lk{m_objects->mutex};
        if (auto it = m_objects->images.find(id); it != m_objects->images.end()) {
            it->second.window_pool = create;
        }
        LOG_INFO(Service, "nx2:gsv {} window image pool image {}", ctx.GetCommand(), id);
        TipcReplyWords(ctx, {});
    }

    void OpenViSession(HLERequestContext& ctx) {
        // Used by nn::vi2::sdk::Initialize; takes one u64, returns a session (handle at word 3,
        // result at word 4).
        const auto* cmd_buf = ctx.CommandBuffer();
        const size_t data = TipcDataOffset(cmd_buf);
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 305 arg={:#x}, returning a nx2:vi2 session",
                    u64{cmd_buf[data]} | (u64{cmd_buf[data + 1]} << 32));
        auto vi2 = std::make_shared<INx2Vi2Session>(system, m_objects);
        // Serve this session on a thread of its own (EDEN_NX2_PRESENT_THREAD=0: on AM's).
        // PresentClientBuffer waits for the vblank, and every other session of the graphics
        // service (nvsrv, syncpt, gpu, video) shares AM's one server thread: a request made
        // meanwhile waited for the present to return, a few ms of each Mario Kart World frame.
        if (Common::Nx2SwitchMode("EDEN_NX2_PRESENT_THREAD", 1) == 0) {
            ReturnRawSession(system, ctx, std::move(vi2));
            return;
        }
        LOG_INFO(Service, "nx2:vi2 session on its own thread (EDEN_NX2_PRESENT_THREAD)");
        auto server = std::make_unique<ServerManager>(system);
        ReturnRawSession(system, ctx, std::move(vi2), *server);
        // The kernel owns the server from RunServer on and stops it with the other services.
        system.Kernel()
            .RunOnHostCoreThread("nx2:vi2",
                                 [raw = server.release()] {
                                     Common::SetCurrentThreadPriority(
                                         Common::ThreadPriority::VeryHigh);
                                     ServerManager::RunServer(std::unique_ptr<ServerManager>{raw});
                                 })
            .detach();
    }

    void OpenGpuSession(HLERequestContext& ctx) {
        // Used by nn::gpu::sdk::BootWithRemoteMemory; takes one u64, returns a session (handle at
        // word 3, result at word 4) that the GPU SDK keeps.
        const auto* cmd_buf = ctx.CommandBuffer();
        const size_t data = TipcDataOffset(cmd_buf);
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 497 arg={:#x}, returning a nx2:gpu session",
                    u64{cmd_buf[data]} | (u64{cmd_buf[data + 1]} << 32));
        ReturnRawSession(system, ctx, std::make_shared<INx2GpuSession>(system));
    }

    void OpenNvsrvSession(HLERequestContext& ctx) {
        // The SDK reads the handle at word 3 and the result at word 4.
        // nvsrv speaks the nvdrv INvDrvServices protocol (Open/Ioctl/Close/...,
        // 13 = SetGraphicsFirmwareMemoryMarginEnabled), so serve it with Eden's nvdrv on the shared
        // module. The nx2: name keeps unknown commands auto-stubbed and logged.
        LOG_WARNING(Service, "(STUBBED) nx2:gsv TIPC 1402, returning an nvdrv-backed nx2:nvsrv session");
        auto module = system.ServiceManager().GetService<Nvidia::NVDRV>("nvdrv", true)->GetModule();
        auto nvsrv = std::make_shared<Nvidia::NVDRV>(system, module, "nx2:nvsrv");
        nvsrv->InitializeForProcess(ctx.GetThread().GetOwnerProcess());
        ReturnRawSession(system, ctx, std::move(nvsrv));
    }

    static constexpr std::chrono::nanoseconds SyncptPollInterval{std::chrono::microseconds{500}};

    std::shared_ptr<Nx2NativeObjects> m_objects{std::make_shared<Nx2NativeObjects>()};
    KernelHelpers::ServiceContext m_context;
    std::array<Kernel::KEvent*, 2> m_syncpt_events{};
    Core::Memory::Memory* m_syncpt_memory{};
    u64 m_syncpt_rw{};
    u64 m_syncpt_ro{};
    u32 m_syncpt_count{};
    std::shared_ptr<Core::Timing::EventType> m_syncpt_poll;
};

} // namespace Service
