// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <string>
#include <thread>

#include <fmt/format.h>

#ifdef _MSC_VER
#include <intrin.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <cstdio>

#include "common/logging.h"
#include "common/nx2_cpu_load.h"
#include "common/nx2_slow_frame.h"
#include "common/settings.h"
#include "common/thread.h"
#include "core/core.h"
#include "video_core/engines/engine_interface.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2.h"
#include "video_core/nx2_back_cpu.h"
#include "video_core/nx2_busy_clock.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2_thread_sampler.h"
#include "video_core/nx2_stages.h"
#include "video_core/nx2_sync_diag.h"

namespace VideoCommon {

namespace {

void Pause() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

[[maybe_unused]] std::atomic<u32> g_back_thread_id{};
std::atomic<bool> g_back_busy{};

} // Anonymous namespace

void GpuSplit::CheckOwner(const char* where) {
#ifdef _WIN32
    if (Nx2Stages::Active()) [[unlikely]] {
        // Back stages: the stage recording (RecordOwner) owns the scheduler.
        Nx2Stages::Detail::CheckRecordOwner(where);
        return;
    }
    if (!g_back_busy.load(std::memory_order_acquire)) {
        return;
    }
    const DWORD thread = GetCurrentThreadId();
    if (thread == g_back_thread_id.load(std::memory_order_relaxed)) {
        return;
    }
    static std::atomic<u32> reports{};
    if (reports.fetch_add(1) >= 12) {
        return;
    }
    std::fprintf(stderr, "GPU split owner check: %s on thread %lu while the back runs\n", where,
                 thread);
    void* frames[40];
    const USHORT count = RtlCaptureStackBackTrace(1, 40, frames, nullptr);
    for (USHORT i = 0; i < count; ++i) {
        HMODULE module{};
        char name[MAX_PATH] = "?";
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                   GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               static_cast<LPCSTR>(frames[i]), &module)) {
            GetModuleFileNameA(module, name, sizeof(name));
        }
        const char* base_name = std::strrchr(name, '\\');
        std::fprintf(stderr, "  frame %s+%#llx\n", base_name ? base_name + 1 : name,
                     static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(frames[i]) -
                                                     reinterpret_cast<uintptr_t>(module)));
    }
    std::fflush(stderr);
#else
    (void)where;
#endif
}

GpuSplit GpuSplit::instance;

namespace {

char SplitMode() {
    static const char mode = [] {
        const char* value = std::getenv("EDEN_NX2_SPLIT");
        return value != nullptr ? value[0] : '2';
    }();
    return mode;
}

bool SplitWanted() {
    const char mode = SplitMode();
    return (mode == '1' || mode == '2') && Tegra::g_nx2_ampere.load(std::memory_order_relaxed);
}

// The front reads command lists straight from guest memory; a read that flushes the caches
// first (safe DMA, accurate GPU) would touch back-owned state.
bool SplitAllowed() {
    const bool safe_reads = Settings::IsDMALevelDefault() ? Settings::IsGPULevelHigh()
                                                          : Settings::IsDMALevelSafe();
    return !safe_reads && !Settings::IsGPULevelHigh() &&
           Settings::values.renderer_backend.GetValue() == Settings::RendererBackend::Vulkan;
}

} // Anonymous namespace

bool GpuSplit::CanStart() const {
    return SplitWanted() && SplitAllowed();
}

void GpuSplit::MaybeStart(Core::System& system_) {
    if (!SplitWanted()) {
        return;
    }
    // The settings can change mid-game: hand the engines back to the front (and start again
    // when they allow it).
    const bool allowed = SplitAllowed();
    if (Active() && !allowed) {
        Drain();
        Stop();
        LOG_INFO(HW_GPU, "GPU thread split: stopped, the accuracy settings need the caches on the front");
        return;
    }
    if (Active() || !allowed) {
        return;
    }
    system = &system_;
    check_owner = std::getenv("EDEN_NX2_SPLIT_CHECK") != nullptr;
    // EDEN_NX2_WRITE_BATCH=0: every macro write is a ring entry of its own.
    const char* write_batch_env = std::getenv("EDEN_NX2_WRITE_BATCH");
    batch_writes = write_batch_env == nullptr || write_batch_env[0] != '0';
    // EDEN_NX2_BATCH_DIRECT=0: a Batch entry's writes go to the engine one virtual call each
    // (Execute); otherwise through its CallMethodBatch, the same loop with its own calls.
    const char* batch_direct_env = std::getenv("EDEN_NX2_BATCH_DIRECT");
    batch_direct = batch_direct_env == nullptr || batch_direct_env[0] != '0';
    pending_count = 0;
    ring = std::make_unique<u64[]>(RingWords);
    // EDEN_NX2_BACK_STAGES: the stages below the back start first (nothing runs behind the
    // front yet); the back thread then runs as stage A (BackLoop).
    Nx2Stages::Start(system_);
    back_thread = std::jthread([this](std::stop_token stop_token) { BackLoop(stop_token); });
    active.store(true, std::memory_order_relaxed);
#ifdef ARCHITECTURE_x86_64
    // Front macros run compiled (macro_turing_jit.h) only.
    const char* jit = std::getenv("EDEN_NX2_MME_JIT");
    front_macros = SplitMode() == '2' && (jit == nullptr || jit[0] != '0');
#endif
    LOG_INFO(HW_GPU, "GPU thread split: engine methods run on a second thread{}",
             front_macros ? ", macros on the first" : "");
}

void GpuSplit::Stop() {
    if (!back_thread.joinable()) {
        return;
    }
    back_thread.request_stop();
    wake.fetch_add(1, std::memory_order_seq_cst);
    wake.notify_one();
    back_thread.join();
    // EDEN_NX2_BACK_STAGES: the stages below A stop after it (they may read ring 1, =3).
    Nx2Stages::Stop();
    // EDEN_NX2_BACK_CPU: the core the back had is the process's again.
    Nx2BackCpu::StopBack();
    active.store(false, std::memory_order_relaxed);
    // The split is static and outlives the emulation session. The next session's back thread
    // starts reading at 0: with the old positions kept it skipped through the new, empty ring a
    // wrap at a time and never reached the old write position (the next game's first GPU work
    // never ran, it waited on its syncpoint forever), and the engines it held were freed.
    ring.reset();
    ++session;
    write_position = 0;
    published_local = 0;
    consumed_cache = 0;
    publish_every = PublishEvery;
    front_engine = nullptr;
    pending_count = 0;
    unbatched_position = 0;
    unbatched_published = 0;
    semaphore_writes.clear();
    semaphore_writes_limit = 1024;
    unknown_write_position = 0;
    compute_launch_position = 0;
    sync_diag_position = 0;
    back_engine = nullptr;
    front_macros = false;
    published.store(0, std::memory_order_relaxed);
    consumed.store(0, std::memory_order_relaxed);
    back_idle_at.store(~u64{0}, std::memory_order_relaxed);
    back_waiting.store(false, std::memory_order_relaxed);
}

u64* GpuSplit::ReserveSlow(size_t words) {
    size_t index = write_position & RingMask;
    if (index + words > RingWords) {
        // Entries never wrap: skip to the start of the ring.
        const size_t rest = RingWords - index;
        WaitForSpace(rest);
        ring[index] = static_cast<u64>(Kind::Wrap);
        write_position += rest;
        index = 0;
    }
    WaitForSpace(words);
    return &ring[index];
}

void GpuSplit::WaitForSpace(size_t words) {
    if (write_position + words - consumed_cache <= RingWords) {
        return;
    }
    // Reserve runs with no macro write held (ReserveEntry, WritePending, MacroWrite unbatched).
    PublishRing();
    Nx2BackCpu::NoteFront();
    Nx2Profile::Scope scope{Nx2Profile::Zone::SplitDrain};
    for (u32 spins = 0;; ++spins) {
        consumed_cache = consumed.load(std::memory_order_acquire);
        if (write_position + words - consumed_cache <= RingWords) {
            return;
        }
        if (spins < 4096) {
            Pause();
        } else {
            std::this_thread::yield();
        }
    }
}

void GpuSplit::Publish() {
    FlushPending();
    unbatched_published = unbatched_position;
    PublishRing();
}

void GpuSplit::PublishRing() {
    if (published_local == write_position) {
        return;
    }
    published_local = write_position;
    publish_every = std::min<size_t>(publish_every * 2, PublishEvery);
    published.store(write_position, std::memory_order_seq_cst);
    if (back_waiting.load(std::memory_order_seq_cst)) {
        wake.fetch_add(1, std::memory_order_seq_cst);
        wake.notify_one();
    }
}

bool GpuSplit::Drain() {
    FlushPending();
    consumed_cache = consumed.load(std::memory_order_acquire);
    if (consumed_cache == write_position) {
        return false;
    }
    Publish();
    Nx2BackCpu::NoteFront();
    Nx2Profile::Scope scope{Nx2Profile::Zone::SplitDrain};
    namespace Slow = Common::Nx2SlowFrame;
    const s64 slow_ns = Slow::Enabled() ? Slow::NowNs() : 0;
    for (u32 spins = 0;; ++spins) {
        consumed_cache = consumed.load(std::memory_order_acquire);
        if (consumed_cache == write_position) {
            publish_every = 8;
            Slow::AddWait(Slow::Counter::Drains, Slow::Counter::DrainNs, Slow::Counter::DrainMaxNs,
                          slow_ns);
            return true;
        }
        if (spins < 16384) {
            Pause();
        } else {
            std::this_thread::yield();
        }
    }
}

void GpuSplit::NoteSemaphoreWrite(u64 device_address, u32 payload, bool known) {
    if (semaphore_writes.size() >= semaphore_writes_limit) {
        // The words of releases the back ran hold their values in memory.
        const u64 done = consumed.load(std::memory_order_acquire);
        std::erase_if(semaphore_writes,
                      [done](const auto& entry) { return entry.second.position <= done; });
        semaphore_writes_limit = (std::max)(size_t{1024}, semaphore_writes.size() * 2);
    }
    // After the macro writes held (EDEN_NX2_WRITE_BATCH): the release may be among them.
    const u64 position = WritePosition();
    semaphore_writes.insert_or_assign(device_address & ~u64{3},
                                      SemaphoreWrite{position, payload, known, false});
    if (Nx2SyncDiag::On() && position != sync_diag_position) {
        // Once per release (a 16-byte one notes two words): when the back gets past it.
        sync_diag_position = position;
        const u64 words = position - consumed.load(std::memory_order_acquire);
        DeferTo<DeferTarget::ReleaseTiming>(
            [sent = Nx2SyncDiag::NowNs(), words] { Nx2SyncDiag::NoteReleaseRan(sent, words); });
        sync_diag_position = WritePosition();
    }
}

void GpuSplit::NoteSemaphoreMax(u64 device_address, u32 payload) {
    const u64 done = consumed.load(std::memory_order_acquire);
    if (semaphore_writes.size() >= semaphore_writes_limit) {
        std::erase_if(semaphore_writes,
                      [done](const auto& entry) { return entry.second.position <= done; });
        semaphore_writes_limit = (std::max)(size_t{1024}, semaphore_writes.size() * 2);
    }
    const u64 aligned = device_address & ~u64{3};
    u32 bound = payload;
    if (const auto it = semaphore_writes.find(aligned);
        it != semaphore_writes.end() && it->second.position > done &&
        (it->second.known || it->second.at_least)) {
        bound = (std::max)(it->second.payload, payload);
    }
    const u64 position = WritePosition();
    semaphore_writes.insert_or_assign(aligned, SemaphoreWrite{position, bound, false, true});
    if (Nx2SyncDiag::On() && position != sync_diag_position) {
        sync_diag_position = position;
        const u64 words = position - done;
        DeferTo<DeferTarget::ReleaseTiming>(
            [sent = Nx2SyncDiag::NowNs(), words] { Nx2SyncDiag::NoteReleaseRan(sent, words); });
        sync_diag_position = WritePosition();
    }
}

void GpuSplit::NoteSemaphoreAdd(u64 device_address, u32 delta, bool (*read_memory)(void*, u32&),
                                void* context) {
    const u64 done = consumed.load(std::memory_order_acquire);
    if (semaphore_writes.size() >= semaphore_writes_limit) {
        std::erase_if(semaphore_writes,
                      [done](const auto& entry) { return entry.second.position <= done; });
        semaphore_writes_limit = (std::max)(size_t{1024}, semaphore_writes.size() * 2);
    }
    const u64 aligned = device_address & ~u64{3};
    u32 bound = 0;
    bool at_least = false;
    if (const auto it = semaphore_writes.find(aligned);
        it != semaphore_writes.end() && it->second.position > done) {
        if ((it->second.known || it->second.at_least) &&
            delta <= ~u32{0} - it->second.payload) {
            bound = it->second.payload + delta;
            at_least = true;
        }
    } else if (unknown_write_position <= done && read_memory != nullptr) {
        u32 current = 0;
        if (read_memory(context, current) && delta <= ~u32{0} - current) {
            bound = current + delta;
            at_least = true;
        }
    }
    const u64 position = WritePosition();
    semaphore_writes.insert_or_assign(aligned, SemaphoreWrite{position, bound, false, at_least});
    if (Nx2SyncDiag::On() && position != sync_diag_position) {
        sync_diag_position = position;
        const u64 words = position - done;
        DeferTo<DeferTarget::ReleaseTiming>(
            [sent = Nx2SyncDiag::NowNs(), words] { Nx2SyncDiag::NoteReleaseRan(sent, words); });
        sync_diag_position = WritePosition();
    }
}

u64 GpuSplit::DiagSemaphoreWritePosition(u64 device_address) const {
    const auto it = semaphore_writes.find(device_address & ~u64{3});
    if (it == semaphore_writes.end() ||
        it->second.position <= consumed.load(std::memory_order_acquire)) {
        return 0;
    }
    return it->second.position;
}

std::optional<GpuSplit::QueuedSemaphoreWrite> GpuSplit::QueuedSemaphoreWriteAt(
    u64 device_address) const {
    const auto it = semaphore_writes.find(device_address & ~u64{3});
    if (it == semaphore_writes.end() ||
        it->second.position <= consumed.load(std::memory_order_acquire)) {
        return std::nullopt;
    }
    return QueuedSemaphoreWrite{it->second.payload, it->second.known, it->second.at_least,
                                compute_launch_position > it->second.position};
}

void GpuSplit::SwitchEngine(Tegra::Engines::EngineInterface* engine) {
    front_engine = engine;
    // The held writes are the previous engine's: they go before the switch.
    u64* const entry = ReserveEntry(2);
    entry[0] = static_cast<u64>(Kind::Engine);
    entry[1] = reinterpret_cast<u64>(engine);
    Commit(2);
}

void GpuSplit::MultiMethod(Tegra::Engines::EngineInterface* engine, u32 method, const u32* words,
                           u32 amount, u32 methods_pending, const GPUVAddr* segment) {
    SelectEngine(engine);
    // Long runs (constant buffer and inline uploads) go in pieces, as when a method's data
    // continues in the next GPFIFO entry.
    while (amount > 0) {
        const u32 piece = std::min(amount, MaxMultiWords);
        const size_t head = segment != nullptr ? 3 : 2;
        const size_t size = head + (piece + 1) / 2;
        u64* const entry = ReserveEntry(size);
        entry[0] = static_cast<u64>(Kind::Multi) | (segment != nullptr ? HasSegment : 0) |
                   (u64{method & 0xffff} << 8) | (u64{piece} << 32);
        entry[1] = methods_pending;
        if (segment != nullptr) {
            entry[2] = *segment;
        }
        entry[size - 1] = 0;
        std::memcpy(entry + head, words, size_t{piece} * sizeof(u32));
        Commit(size);
        words += piece;
        amount -= piece;
        methods_pending -= piece;
    }
}

void GpuSplit::WritePending() {
    // Cleared first: Reserve may publish (WaitForSpace), and Publish sends what is held.
    const u32 count = pending_count;
    pending_count = 0;
    u64* const entry = Reserve(1 + size_t{count});
    entry[0] = static_cast<u64>(Kind::Batch) | (u64{count} << 32);
    std::memcpy(entry + 1, pending.data(), size_t{count} * sizeof(u64));
    // Counted as they were held (Count): no publish here.
    write_position += 1 + size_t{count};
}

void GpuSplit::DeferFunction(std::function<void()>&& func) {
    auto* const heap = new std::function<void()>(std::move(func));
    Defer([heap] {
        (*heap)();
        delete heap;
    });
}

size_t GpuSplit::Execute(const u64* entry, u64 published_left) {
    return ExecuteIn<false>(entry, published_left);
}

template <bool OnStage>
size_t GpuSplit::ExecuteIn(const u64* entry, u64 published_left) {
    Tegra::Engines::EngineInterface*& engine_slot = OnStage ? stage_engine : back_engine;
    const u64 head = entry[0];
    switch (static_cast<Kind>(head & 0xf)) {
    case Kind::Wrap:
        return 0;
    case Kind::Engine:
        engine_slot = reinterpret_cast<Tegra::Engines::EngineInterface*>(entry[1]);
        return 2;
    case Kind::Method: {
        const u32 method = static_cast<u32>((head >> 8) & 0xffff);
        const u32 argument = static_cast<u32>(head >> 32);
        auto* const engine = engine_slot;
        const bool direct = (head & Direct) != 0;
        if (!direct && !engine->execution_mask[method]) {
            engine->method_sink.emplace_back(method, argument);
            return (head & HasSegment) != 0 ? 2 : 1;
        }
        Nx2Profile::Scope method_scope{Nx2Profile::Zone::Method};
        engine->ConsumeSink(*system);
        auto* const maxwell = engine->stage_maxwell;
        using Tegra::Engines::EngineInterface;
        if ((head & HasSegment) != 0) {
            engine->current_dma_segment = entry[1];
        } else if (method - engine->method_run_begin < engine->method_run_count &&
                   published_left > 1 && (direct || (maxwell && maxwell->CanBatchDmaWords()))) {
            const size_t to_end = RingWords - static_cast<size_t>(entry - ring.get());
            const size_t limit = static_cast<size_t>(std::min<u64>(
                std::min<u64>(published_left, to_end), EngineInterface::MaxMethodRun));
            u32 methods[EngineInterface::MaxMethodRun];
            u32 arguments[EngineInterface::MaxMethodRun];
            methods[0] = method;
            arguments[0] = argument;
            // CB data ignores IsLast. Keep individual pending counts for write history.
            // A non-direct first word already passed the DMA eligibility check above.
            const bool allow_dma = !direct || (maxwell && maxwell->CanBatchDmaWords());
            size_t count = 1;
            for (; count < limit; ++count) {
                const u64 next = entry[count];
                const u32 next_method = static_cast<u32>((next >> 8) & 0xffff);
                if (static_cast<Kind>(next & 0xf) != Kind::Method ||
                    (next & HasSegment) != 0 || (!allow_dma && !(next & Direct)) ||
                    next_method - engine->method_run_begin >= engine->method_run_count) {
                    break;
                }
                methods[count] = next_method;
                arguments[count] = static_cast<u32>(next >> 32);
            }
            if (count > 1) {
                engine->CallMethodRun(*system, methods, arguments, static_cast<u32>(count));
                return count;
            }
        }
        const bool last = direct || (head & IsLast) != 0;
        if (maxwell && !direct) {
            maxwell->CallExecutable(*system, method, argument, last);
        } else if (maxwell) {
            maxwell->CallMethod(*system, method, argument, last);
        } else {
            engine->CallMethod(*system, method, argument, last);
        }
        return (head & HasSegment) != 0 ? 2 : 1;
    }
    case Kind::Multi: {
        const u32 method = static_cast<u32>((head >> 8) & 0xffff);
        const u32 amount = static_cast<u32>(head >> 32);
        const size_t data = (head & HasSegment) != 0 ? 3 : 2;
        auto* const engine = engine_slot;
        Nx2Profile::Scope method_scope{Nx2Profile::Zone::Method};
        engine->ConsumeSink(*system);
        if ((head & HasSegment) != 0) {
            engine->current_dma_segment = entry[2];
        }
        engine->CallMultiMethod(*system, method, reinterpret_cast<const u32*>(entry + data),
                                amount, static_cast<u32>(entry[1]));
        return data + (amount + 1) / 2;
    }
    case Kind::Batch: {
        // EDEN_NX2_WRITE_BATCH: for each write what a Method entry with IsLast and Direct does,
        // in order. The method sink grows only from non-Direct Method entries (CallMethod never
        // adds to it), so after the first ConsumeSink the ones before the later writes found it
        // empty. Runs of the engine's run methods go to CallMethodRun as from consecutive
        // entries (at most MaxMethodRun; CallMethodRun takes any such run word by word if it
        // must).
        const u32 count = static_cast<u32>(head >> 32);
        const u64* const writes = entry + 1;
        auto* const engine = engine_slot;
        Nx2Profile::Scope method_scope{Nx2Profile::Zone::Method};
        engine->ConsumeSink(*system);
        if (batch_direct) {
            engine->CallMethodBatch(*system, writes, count);
            return 1 + size_t{count};
        }
        using Tegra::Engines::EngineInterface;
        for (u32 i = 0; i < count;) {
            const u32 method = static_cast<u32>(writes[i] & 0xffff);
            const u32 argument = static_cast<u32>(writes[i] >> 32);
            if (method - engine->method_run_begin < engine->method_run_count) {
                u32 methods[EngineInterface::MaxMethodRun];
                u32 arguments[EngineInterface::MaxMethodRun];
                u32 run = 0;
                for (; run < EngineInterface::MaxMethodRun && i + run < count; ++run) {
                    const u32 next = static_cast<u32>(writes[i + run] & 0xffff);
                    if (next - engine->method_run_begin >= engine->method_run_count) {
                        break;
                    }
                    methods[run] = next;
                    arguments[run] = static_cast<u32>(writes[i + run] >> 32);
                }
                if (run > 1) {
                    engine->CallMethodRun(*system, methods, arguments, run);
                    i += run;
                    continue;
                }
            }
            engine->CallMethod(*system, method, argument, true);
            ++i;
        }
        return 1 + size_t{count};
    }
    case Kind::Call: {
        const size_t payload = static_cast<size_t>((head >> 8) & 0xffffff);
        using Zone = Nx2Profile::Zone;
        const auto zone = [](DeferTarget target) {
            switch (target) {
            case DeferTarget::Owner:
                return Zone::OwnerCall;
            case DeferTarget::OnA:
                return Zone::EngineCall;
            case DeferTarget::Join:
                return Zone::OrderedCall;
            case DeferTarget::ReleaseTiming:
                return Zone::ReleaseCall;
            }
            return Zone::OwnerCall;
        };
        Nx2Profile::Scope callback{zone(CallTarget(head))};
        reinterpret_cast<void (*)(const u64*)>(entry[1])(entry + 2);
        return 2 + payload;
    }
    }
    return 1;
}

void GpuSplit::BackLoop(std::stop_token stop_token) {
    const bool direct_ab = Nx2Stages::Active() && Nx2Stages::Get().direct_ab;
    if (Nx2Stages::Active() && !direct_ab) {
        RunStagedBack(stop_token);
        return;
    }
    if (direct_ab) {
        // All ring-1 targets now execute in stream order on the cache owner.
        Nx2Stages::Detail::t_stage = static_cast<u8>(Nx2Stages::Stage::B);
    }
    Common::SetCurrentThreadName("GPUBack");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Critical);
    Common::SetCurrentThreadToPerformanceCores();
    // EDEN_NX2_BACK_CPU: a physical core of its own (nx2_back_cpu.h).
    Nx2BackCpu::StartBack();
    system->RegisterHostThread();
#ifdef _WIN32
    g_back_thread_id.store(GetCurrentThreadId(), std::memory_order_relaxed);
#endif
    const auto mark_busy = [direct_ab, enabled = check_owner](bool busy) {
        if (!enabled) {
            return;
        }
        if (direct_ab) {
            Nx2Stages::Detail::SetUnifiedBusy(busy);
        } else {
            g_back_busy.store(busy, busy ? std::memory_order_relaxed : std::memory_order_release);
        }
    };
    const Nx2ThreadSampler::ThreadSampler sampler{"back"};
    Common::Nx2CpuLoad::Register(Common::Nx2CpuLoad::Thread::Back);
    u64 read_position = 0;
    const bool busy_clock = Nx2BusyClock::Tracked();
    while (!stop_token.stop_requested()) {
        Nx2Profile::Report("GPU back thread");
        Common::Nx2CpuLoad::ProbeIfDue();
        u64 available = published.load(std::memory_order_acquire);
        if (available == read_position) {
            Nx2Profile::Scope scope{Nx2Profile::Zone::SplitWait};
            Common::Nx2SlowFrame::Timer idle{Common::Nx2SlowFrame::Counter::BackIdleNs};
            // The front publishes what it holds after a few more words from now on (Commit).
            back_idle_at.store(read_position, std::memory_order_relaxed);
            // The front usually sends more within microseconds: spin briefly before sleeping.
            for (u32 spins = 0; spins < 8192 && available == read_position; ++spins) {
                Pause();
                available = published.load(std::memory_order_acquire);
            }
            if (available == read_position) {
                // Publish bumps `wake` when it sees back_waiting: read it before the last look
                // at `published`, so a publish in between ends the wait at once.
                back_waiting.store(true, std::memory_order_seq_cst);
                const u32 seen = wake.load(std::memory_order_seq_cst);
                available = published.load(std::memory_order_seq_cst);
                if (available == read_position && !stop_token.stop_requested()) {
                    Common::Nx2SlowFrame::Timer sleep{Common::Nx2SlowFrame::Counter::BackSleepNs};
                    wake.wait(seen, std::memory_order_seq_cst);
                }
                back_waiting.store(false, std::memory_order_relaxed);
                continue;
            }
        }
        Nx2Profile::Scope dispatch{Nx2Profile::Zone::Dispatch};
        u64 last_store = read_position;
        mark_busy(true);
        Nx2BackCpu::NoteBack();
        while (read_position != available) {
            const size_t index = read_position & RingMask;
            const size_t size = Execute(&ring[index], available - read_position);
            read_position += size != 0 ? size : RingWords - index;
            // Hand ring space back now and then while working through a long batch.
            if (read_position - last_store >= 4096 && read_position != available) {
                consumed.store(read_position, std::memory_order_release);
                last_store = read_position;
                Nx2BackCpu::NoteBack();
            }
        }
        mark_busy(false);
        consumed.store(read_position, std::memory_order_release);
        if (busy_clock) {
            // EDEN_NX2_GPU_BUSY_CLOCK: caught up while the front waits for a command?
            Nx2BusyClock::BackStored();
        }
    }
}

void GpuSplit::StageConsumed(u64 position, bool caught_up) {
    consumed.store(position, std::memory_order_release);
    Nx2BackCpu::NoteBack();
    if (caught_up && Nx2BusyClock::Tracked()) {
        // EDEN_NX2_GPU_BUSY_CLOCK: caught up while the front waits for a command?
        Nx2BusyClock::BackStored();
    }
}

void GpuSplit::StageExecute(u64 position, u64 words) {
    const u64 end = position + words;
    u64 last_store = position;
    while (position != end) {
        const size_t index = position & RingMask;
        const size_t size = ExecuteIn<true>(&ring[index], end - position);
        position += size != 0 ? size : RingWords - index;
        if (position - last_store >= 4096 && position != end) {
            StageConsumed(position, false);
            last_store = position;
        }
    }
    Nx2Profile::Add(stage_compute ? Nx2Profile::Counter::StageComputeWords
                                  : Nx2Profile::Counter::PassThrough,
                    words);
}

namespace {

/// KeplerCompute's launch method: of the engines whose methods do not run on A, only its
/// execution mask holds it (MaxwellDMA 0xC0, KeplerMemory 0x6C-0x6D, Fermi2D 0x880 on).
constexpr size_t KeplerComputeLaunch = KEPLER_COMPUTE_REG_INDEX(launch);

/// Whether the entry (Method, Multi or Batch) runs an executable method of `engine`.
bool EntryExecutes(const Tegra::Engines::EngineInterface& engine, u64 head, const u64* entry,
                   bool batch) {
    if (!batch) {
        return engine.execution_mask[(head >> 8) & 0xffff];
    }
    const u32 count = static_cast<u32>(head >> 32);
    for (u32 i = 0; i < count; ++i) {
        if (engine.execution_mask[entry[1 + i] & 0xffff]) {
            return true;
        }
    }
    return false;
}

void CountJoinCandidate(const Tegra::Engines::EngineInterface& engine) {
    if (Nx2Profile::Enabled()) {
        Nx2Profile::Add(Nx2Profile::Counter::JoinCandidates, 1);
        if (engine.execution_mask[KeplerComputeLaunch]) {
            Nx2Profile::Add(Nx2Profile::Counter::JoinCandidatesCompute, 1);
        }
    }
}

bool StageJoinDiagEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_STAGE_JOIN_DIAG");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

void RecordEngineJoin(const char* name, u64 ns) {
    struct Entry {
        const char* name{};
        u64 count{};
        u64 total_ns{};
    };
    using Clock = std::chrono::steady_clock;
    thread_local std::array<Entry, 16> entries{};
    thread_local size_t used = 0;
    thread_local Clock::time_point window_start = Clock::now();
    for (size_t i = 0; i < used; ++i) {
        if (entries[i].name == name) {
            ++entries[i].count;
            entries[i].total_ns += ns;
            break;
        }
        if (i + 1 == used && used < entries.size()) {
            entries[used++] = {name, 1, ns};
            break;
        }
    }
    if (used == 0) {
        entries[used++] = {name, 1, ns};
    }
    const auto now = Clock::now();
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(now - window_start);
    if (elapsed >= std::chrono::seconds{2}) {
        const double secs = static_cast<double>(elapsed.count()) / 1e9;
        std::string line;
        for (size_t i = 0; i < used; ++i) {
            const auto& e = entries[i];
            line += fmt::format("{}{} {} ({:.2f} ms/s)", i == 0 ? "" : " | ", e.name, e.count,
                                static_cast<double>(e.total_ns) / (secs * 1e6));
        }
        LOG_INFO(HW_GPU, "nx2 engine join diag ({:.2f} s): {}", secs, line);
        used = 0;
        window_start = now;
    }
}

} // Anonymous namespace

bool GpuSplit::StagedJoinStarts(const u64* entry, Nx2Stages::JoinReason& reason) {
    const u64 head = entry[0];
    const Kind kind = static_cast<Kind>(head & 0xf);
    if (kind == Kind::Call) {
        if (CallTarget(head) != DeferTarget::Join) {
            return false;
        }
        reason = Nx2Stages::JoinReason::Tagged;
        return true;
    }
    if (kind != Kind::Method && kind != Kind::Multi && kind != Kind::Batch) {
        return false;
    }
    const auto& engine = *back_engine;
    if (engine.stage_maxwell || !EntryExecutes(engine, head, entry, kind == Kind::Batch)) {
        // Maxwell3D's methods run on A (they send what they do); state writes of the other
        // engines too (method sink, registers).
        return false;
    }
    CountJoinCandidate(engine);
    reason = Nx2Stages::JoinReason::Engine;
    return true;
}

bool GpuSplit::StageComputeStarts(const u64* entry) const {
    const u64 head = entry[0];
    switch (static_cast<Kind>(head & 0xf)) {
    case Kind::Engine:
        return reinterpret_cast<const Tegra::Engines::EngineInterface*>(entry[1])
            ->stage_is_compute;
    case Kind::Method:
    case Kind::Multi:
    case Kind::Batch:
        return back_engine != nullptr && back_engine->stage_is_compute;
    default:
        return false;
    }
}

bool GpuSplit::StagedJoinContinues(const u64* entry) const {
    const u64 head = entry[0];
    switch (static_cast<Kind>(head & 0xf)) {
    case Kind::Wrap:
        return true;
    case Kind::Engine:
        return !reinterpret_cast<const Tegra::Engines::EngineInterface*>(entry[1])
                    ->stage_maxwell;
    case Kind::Call:
        return CallTarget(head) == DeferTarget::Join ||
               (CallTarget(head) == DeferTarget::ReleaseTiming && Nx2Stages::Get().fused);
    case Kind::Method:
    case Kind::Multi:
    case Kind::Batch: {
        const auto& engine = *back_engine;
        if (engine.stage_maxwell) {
            return false;
        }
        if (EntryExecutes(engine, head, entry, static_cast<Kind>(head & 0xf) == Kind::Batch)) {
            if (compute_to_c && engine.stage_is_compute) {
                return false; // It needs no join.
            }
            CountJoinCandidate(engine);
        }
        return true;
    }
    }
    return false;
}

size_t GpuSplit::ExecuteStagedA(const u64* entry, u64 published_left) {
    const u64 head = entry[0];
    if (static_cast<Kind>(head & 0xf) != Kind::Call) {
        return Execute(entry, published_left);
    }
    const size_t payload = static_cast<size_t>((head >> 8) & 0xffffff);
    const auto thunk = reinterpret_cast<void (*)(const u64*)>(entry[1]);
    const DeferTarget target = CallTarget(head);
    if (target == DeferTarget::OnA || Nx2Stages::InJoin()) {
        // Register and draw manager work (or anything while the stages are parked).
        thunk(entry + 2);
    } else if (target == DeferTarget::Join) {
        Nx2Stages::JoinFromA(Nx2Stages::JoinReason::Tagged, [&] { thunk(entry + 2); });
    } else {
        // Owner: the stage owning the caches runs it, in the stream's order (D2).
        Nx2Stages::Forward(Nx2Stages::Ring::ToB, thunk, entry + 2, static_cast<u32>(payload));
    }
    return 2 + payload;
}

void GpuSplit::RunStagedBack(std::stop_token stop_token) {
    Common::SetCurrentThreadName("GPUBack");
    const bool fused = Nx2Stages::Get().fused;
    const bool unified = Nx2Stages::Get().Unified();
    const bool service_c = fused && !unified;
    Common::SetCurrentThreadPriority(fused ? Common::ThreadPriority::Critical
                                           : Common::ThreadPriority::VeryHigh);
    Common::SetCurrentThreadToPerformanceCores();
    if (fused) {
        Nx2BackCpu::StartBack();
    }
    system->RegisterHostThread();
    Nx2Stages::Detail::t_stage = static_cast<u8>(Nx2Stages::Stage::A);
    const bool pass_through = Nx2Stages::Get().mode == 3;
    {
        const char* value = std::getenv("EDEN_NX2_STAGE_COMPUTE");
        const bool wanted = value == nullptr || value[0] != '0';
        // Unified AB executes compute at the original command position with local
        // ownership. Only a separate BC thread needs forwarded compute ranges.
        stage_compute = wanted && !fused && Nx2Stages::Get().mode == 1 && !Nx2Stages::Get().cut_c;
        compute_to_c = Nx2Stages::ComputeToC();
        if (unified) {
            LOG_INFO(HW_GPU, "GPU back stages: compute on the unified cache owner");
        } else if (compute_to_c) {
            LOG_INFO(HW_GPU, "GPU back stages: compute engine on AB, its dispatches sent to C "
                             "(EDEN_NX2_COMPUTE_TO_C=1)");
        } else if (wanted) {
            LOG_INFO(HW_GPU, "GPU back stages: compute engine {} (EDEN_NX2_STAGE_COMPUTE=0: off)",
                     stage_compute ? "on BC, in order, without a join"
                                   : "in joins (needs EDEN_NX2_BACK_STAGES=1 and cut a alone)");
        }
    }
    const Nx2ThreadSampler::ThreadSampler sampler{"back"};
    Common::Nx2CpuLoad::Register(Common::Nx2CpuLoad::Thread::Back);
    u64 read_position = 0;
    while (!stop_token.stop_requested()) {
        if (service_c) {
            Nx2Stages::Detail::ServiceFusedPark();
        }
        Nx2Profile::Report(Nx2Profile::stage_report_names[0]);
        Common::Nx2CpuLoad::ProbeIfDue();
        u64 available = published.load(std::memory_order_acquire);
        if (available == read_position) {
            Nx2Profile::Scope scope{Nx2Profile::Zone::SplitWait};
            Common::Nx2SlowFrame::Timer idle{Common::Nx2SlowFrame::Counter::BackIdleNs};
            // The front publishes what it holds after a few more words from now on (Commit).
            back_idle_at.store(read_position, std::memory_order_relaxed);
            // The front usually sends more within microseconds: spin briefly before sleeping.
            for (u32 spins = 0; spins < 8192 && available == read_position; ++spins) {
                Pause();
                available = published.load(std::memory_order_acquire);
            }
            if (available == read_position) {
                // Publish bumps `wake` when it sees back_waiting: read it before the last look
                // at `published`, so a publish in between ends the wait at once.
                back_waiting.store(true, std::memory_order_seq_cst);
                const u32 seen = wake.load(std::memory_order_seq_cst);
                available = published.load(std::memory_order_seq_cst);
                // Sample wake before checking for C's request to avoid a lost wakeup.
                if (available == read_position && !stop_token.stop_requested() &&
                    !(service_c && Nx2Stages::Detail::ServiceFusedPark())) {
                    Common::Nx2SlowFrame::Timer sleep{Common::Nx2SlowFrame::Counter::BackSleepNs};
                    wake.wait(seen, std::memory_order_seq_cst);
                }
                back_waiting.store(false, std::memory_order_relaxed);
                continue;
            }
        }
        if (pass_through) {
            // =3 (D7): B runs the range with Execute; the stage costs alone (ring 2, wake, mark).
            Nx2Stages::Detail::PostExecA(read_position, available - read_position);
            read_position = available;
            Nx2Stages::Detail::PostBatchEnd(read_position);
            continue;
        }
        if (unified) {
            Nx2Stages::Detail::SetUnifiedBusy(true);
        }
        u64 last_mark = read_position;
        while (read_position != available) {
            const size_t index = read_position & RingMask;
            if (stage_compute && StageComputeStarts(&ring[index])) {
                // EDEN_NX2_STAGE_COMPUTE: BC runs the compute engine's entries in the stream's
                // order (it owns the caches; A never touches the engine), without a join. Ring
                // space goes back only when the last stage marks past them.
                if (stage_engine_sent != back_engine) {
                    Nx2Stages::Post(Nx2Stages::Ring::ToB, [engine = back_engine] {
                        GpuSplit::Get().StageSetEngine(engine);
                    });
                }
                const u64 start = read_position;
                do {
                    const size_t at = read_position & RingMask;
                    const u64* const entry = &ring[at];
                    const u64 head = entry[0];
                    size_t size = 0;
                    switch (static_cast<Kind>(head & 0xf)) {
                    case Kind::Wrap:
                        size = RingWords - at;
                        break;
                    case Kind::Engine:
                        back_engine = reinterpret_cast<Tegra::Engines::EngineInterface*>(entry[1]);
                        size = 2;
                        break;
                    case Kind::Method:
                        size = (head & HasSegment) != 0 ? 2 : 1;
                        break;
                    case Kind::Multi:
                        size = ((head & HasSegment) != 0 ? 3 : 2) +
                               (static_cast<u32>(head >> 32) + 1) / 2;
                        break;
                    case Kind::Batch:
                        size = 1 + static_cast<size_t>(head >> 32);
                        break;
                    default:
                        break;
                    }
                    read_position += size;
                } while (read_position != available &&
                         (static_cast<Kind>(ring[read_position & RingMask] & 0xf) == Kind::Wrap ||
                          StageComputeStarts(&ring[read_position & RingMask])));
                stage_engine_sent = back_engine;
                Nx2Stages::Detail::PostExecA(start, read_position - start);
                continue;
            }
            Nx2Stages::JoinReason reason{};
            if (StagedJoinStarts(&ring[index], reason)) [[unlikely]] {
                static const bool stage_fermi2d = [] {
                    const char* value = std::getenv("EDEN_NX2_STAGE_FERMI2D");
                    return value != nullptr && value[0] != '\0' && value[0] != '0';
                }();
                const bool ran_on_b =
                    compute_to_c && reason == Nx2Stages::JoinReason::Engine &&
                    (back_engine->stage_is_compute ||
                     (stage_fermi2d && back_engine->stage_is_fermi2d)) &&
                    Nx2Stages::TryRunB([&] {
                        read_position += Execute(&ring[index], available - read_position);
                    });
                if (!ran_on_b) {
                    const bool diag =
                        StageJoinDiagEnabled() && reason == Nx2Stages::JoinReason::Engine;
                    const char* engine_name = diag ? back_engine->stage_engine_name : nullptr;
                    const auto start = diag ? std::chrono::steady_clock::now()
                                            : std::chrono::steady_clock::time_point{};
                    std::chrono::steady_clock::time_point joined_at{};
                    // With the stages parked: this entry and what follows of the engines whose
                    // methods do not run on A, and of Call entries tagged Join (S9/2).
                    Nx2Stages::JoinFromA(reason, [&] {
                        if (diag) {
                            joined_at = std::chrono::steady_clock::now();
                        }
                        do {
                            const size_t at = read_position & RingMask;
                            const size_t size =
                                ExecuteStagedA(&ring[at], available - read_position);
                            read_position += size != 0 ? size : RingWords - at;
                        } while (read_position != available &&
                                 StagedJoinContinues(&ring[read_position & RingMask]));
                    });
                    if (diag) {
                        const u64 ns = static_cast<u64>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(joined_at - start)
                                .count());
                        RecordEngineJoin(engine_name, ns);
                    }
                }
            } else {
                const size_t size = ExecuteStagedA(&ring[index], available - read_position);
                read_position += size != 0 ? size : RingWords - index;
            }
            // How far A ran, now and then while working through a long batch: the last stage
            // hands ring space back with it (D1: A never stores `consumed`).
            if (read_position - last_mark >= 4096 && read_position != available) {
                Nx2Stages::PostMark(Nx2Stages::Ring::ToB, read_position);
                last_mark = read_position;
            }
        }
        Nx2Stages::Detail::PostBatchEnd(read_position);
        if (unified) {
            Nx2Stages::Detail::SetUnifiedBusy(false);
        }
    }
}

} // namespace VideoCommon
