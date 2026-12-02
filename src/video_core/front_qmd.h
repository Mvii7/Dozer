// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <unordered_map>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/settings.h"
#include "video_core/gpu_split.h"
#include "video_core/memory_manager.h"
#include "video_core/native_qmd.h"
#include "video_core/nx2.h"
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

    static FrontQmd& Get() {
        static FrontQmd instance;
        return instance;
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
            if (const auto it = inline_qmds.find(address); it != inline_qmds.end()) {
                if (it->second.position > done) {
                    qmd = it->second.descriptor;
                } else {
                    inline_qmds.erase(it);
                    if (!ReadGuestQmd(memory_manager, address, qmd)) {
                        return false;
                    }
                }
            } else if (!ReadGuestQmd(memory_manager, address, qmd)) {
                return false;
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

    struct Stats {
        u64 signals{};
        u64 runs{};
        u64 adds{};
        u64 maxes{};
        u64 queries{};
        u64 fallbacks{};
        u64 unreadable{};
        u64 errors{};
        std::chrono::steady_clock::time_point next{};
    };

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

    void SyncSession(const VideoCommon::GpuSplit& split) {
        const u64 current = split.Session();
        if (session == current) {
            return;
        }
        session = current;
        states.clear();
        inline_qmds.clear();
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
                 "Front QMD in 10 s: {} signals, {} runs ({} add, {} max, {} query), {} fallbacks "
                 "({} unreadable, {} error)",
                 stats.signals, stats.runs, stats.adds, stats.maxes, stats.queries,
                 stats.fallbacks, stats.unreadable, stats.errors);
        stats = Stats{};
        stats.next = now + std::chrono::seconds{10};
    }

    u64 session{~u64{0}};
    std::unordered_map<GPUVAddr, State> states;
    std::unordered_map<GPUVAddr, InlineEntry> inline_qmds;
    Stats stats{};
};

} // namespace Tegra
