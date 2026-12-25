// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <type_traits>
#include <unordered_map>

#include "common/logging.h"

namespace Tegra {

// Native QMD 3.0 dependency scheduling; nonempty grids require a dispatch backend.
class NativeQmdScheduler {
public:
    using Word = std::uint32_t;
    using Address = std::uint64_t;
    using Descriptor = std::array<Word, 64>;
    enum class RootResult { Invalid, Deferred, Empty, Dispatch, Finished };
    struct RejectShaderDispatch { bool operator()(const Descriptor&) const { return false; } };
    // Optional diagnostics: called with the QMD, slot and raw words of a release it skips.
    std::function<void(Address, std::size_t, std::span<const Word, 4>)> skipped_release;
    // QMD V03_00 release flags: 7:0 address high, 19 membar, 22:20 reduction op, 23 enable,
    // 26 reduction enable, 31:30 structure size (0 four words with timestamp, 1 one word).
    static bool IsDecodableRelease(Word flags) {
        const Word size = flags >> 30;
        if (flags & (0x3bU << 24)) return false;
        if (flags & (1U << 26)) return size == 1 && !(flags & (7U << 20));
        return size <= 1;
    }
    static void ClearSharedStates() {
        states.clear();
    }
    // Optional diagnostics: called with "load"/"count"/"defer"/"run" events.
    std::function<void(std::string_view, Address, std::int32_t)> trace;
    // The QMD being dispatched, and whether its words were read at that point (not at scheduling).
    Address running{};
    bool running_reread{};
    template <typename Read, typename Release>
    std::string_view Signal(Address address, Word argument, Read read, Release release) {
        return Signal(address, argument, read, release, RejectShaderDispatch{});
    }
    template <typename Read, typename Release, typename Dispatch>
    std::string_view Signal(Address address, Word argument, Read read, Release release, Dispatch dispatch,
                            RootResult* root = nullptr, bool indirect_root = false) {
        struct Pending { Address address; Word action; Word count; };
        std::string_view error;
        std::array<Pending, 256> pending{};
        std::size_t count = 1;
        pending[0] = {address, argument & 15, ((argument >> 14) & 0x3ff) + 1};
        // DK Bananza also writes a second layout (moceure/eden-nx2-android fc4464409f, which
        // replaced 653260b41b's re-reads): the six words that sit at 38-43 come first (words 2-7)
        // and words 2-37 follow six words later, so the version word is at 24 instead of 18. It
        // was rejected ("unsupported QMD version or queue") and the CPU waited on its releases
        // forever (a freeze at the first banana). Moving the words back lines up its releases
        // and dependent QMD; its grid and program fields are not understood yet, so word 12 (the
        // grid) is cleared and it completes without a dispatch.
        const auto read_valid = [&](Address qmd_address, Descriptor& qmd) {
            if (!read(qmd_address, qmd)) return false;
            if ((qmd[18] & 0xff) == 0x30 || (qmd[24] & 0xff) != 0x30 || (qmd[10] & 0x100)) return true;
            const Descriptor shifted = qmd;
            for (std::size_t i = 2; i < 38; ++i) qmd[i] = shifted[i + 6];
            for (std::size_t i = 0; i < 6; ++i) qmd[38 + i] = shifted[2 + i];
            qmd[12] = 0;
            if (static bool logged{}; !logged) {
                logged = true;
                LOG_WARNING(HW_GPU, "QMD {:#x} uses the shifted layout (version word at 24); "
                                    "completing it without a dispatch",
                            qmd_address);
            }
            return true;
        };
        for (std::size_t i = 0; i < count; ++i) {
            const auto request = pending[i];
            if (states.size() >= 4096 && !states.contains(request.address)) {
                // Finished QMDs with nothing deferred are only history, drop them instead of stalling.
                std::erase_if(states, [](const auto& entry) {
                    return entry.second.completed && entry.second.deferred == 0;
                });
                if (states.size() >= 4096) return "QMD cache limit";
            }
            auto& state = states[request.address];
            bool just_read = false;
            if (request.action == 3 || request.action == 2) {
                if (request.action == 3 || !state.loaded) {
                    if (!read_valid(request.address, state.descriptor)) return "unmapped QMD";
                    just_read = true;
                    const auto& qmd = state.descriptor;
                    if ((qmd[18] & 0xff) != 0x30 || (qmd[4] & 0x100)) return "unsupported QMD version or queue";
                    if constexpr (std::is_same_v<Dispatch, RejectShaderDispatch>) {
                        if (qmd[12] && (qmd[13] & 0xffff) && (qmd[14] & 0xffff))
                            return "native shader dispatch required";
                    }
                    state.dependencies = std::int32_t((qmd[4] >> 14) & 0xffff) + state.deferred;
                    if (trace) trace("base", request.address, std::int32_t((qmd[4] >> 14) & 0xffff));
                    if (trace) trace("load", request.address, state.dependencies);
                    state.deferred = 0;
                    state.loaded = true;
                    state.completed = false;
                }
                state.scheduled = true;
            } else if (request.action == 7 || request.action == 12) {
                const auto delta = request.action == 7 ? -std::int32_t(request.count) : std::int32_t(request.count);
                if (!state.loaded || state.completed) {
                    state.deferred += delta;
                    if (trace) trace("defer", request.address, state.deferred);
                    continue;
                }
                state.dependencies += delta;
                if (trace) trace("count", request.address, state.dependencies);
            } else if (request.action == 0 || request.action == 1) {
                continue;
            } else {
                return "unsupported PCAS action";
            }
            if (!state.loaded || !state.scheduled || state.completed || state.dependencies > 0) {
                if (root && i == 0) {
                    *root = RootResult::Deferred;
                }
                continue;
            }
            if (state.dependencies < 0) return "QMD dependency underflow";
            // The SDK patches release payloads while a scheduled QMD is
            // waiting for its remaining dependencies. Fetch them at execution.
            if (!just_read) {
                if (!read_valid(request.address, state.descriptor)) return "unmapped QMD";
                const auto& reloaded = state.descriptor;
                if ((reloaded[18] & 0xff) != 0x30 || (reloaded[4] & 0x100))
                    return "unsupported QMD version or queue";
            }
            const auto qmd = state.descriptor;
            running = request.address;
            running_reread = !just_read;
            // A program Eden can't run is skipped, but the QMD still completes: its releases
            // are what other queues and the CPU wait on (the console never fails a launch).
            // A GPU-resident root tests for zero work at indirect dispatch.
            const bool empty = !(indirect_root && i == 0) &&
                               !(qmd[12] && (qmd[13] & 0xffff) && (qmd[14] & 0xffff));
            if (root && i == 0) {
                *root = empty ? RootResult::Empty : RootResult::Dispatch;
            }
            const bool dispatched = empty || dispatch(qmd);
            if (root && i == 0 && !empty) {
                *root = RootResult::Finished;
            }
            if (!dispatched) error = "native shader dispatch required";
            if (trace) trace("run", request.address, dispatched ? 1 : 0);
            state.completed = true;
            for (std::size_t slot = 0; slot < ReleaseSlots.size(); ++slot) {
                const Word base = ReleaseSlots[slot];
                const Word flags = qmd[base + 1];
                if (!(flags & (1U << 23))) continue;
                // Skip only this slot: the others are what other queues and the CPU wait on.
                bool decodable = IsDecodableRelease(flags);
                if constexpr (!std::is_invocable_r_v<bool, Release, Address, Word, Word>) {
                    decodable = decodable && !(flags & (1U << 26));
                }
                if (!decodable) {
                    if (skipped_release) skipped_release(request.address, slot, std::span<const Word, 4>{&qmd[base], 4});
                    if (error.empty()) error = "unsupported QMD release format";
                    continue;
                }
                const Address destination = (Address{flags & 0xff} << 32) | qmd[base];
                bool released{};
                if constexpr (std::is_invocable_r_v<bool, Release, Address, Word, Word>) {
                    released = release(destination, qmd[base + 2], flags);
                } else {
                    released = release(destination, qmd[base + 2]);
                }
                if (!released) return "unmapped QMD release";
            }
            if (qmd[16] & 1) {
                const Word action = (qmd[16] >> 1) & 7;
                if (action != 4 && action != 3 && action != 1) return "unsupported dependent QMD action";
                if (count == pending.size()) return "QMD chain limit";
                pending[count++] = {Address{qmd[15]} << 8, action == 4 ? 7U : action == 3 ? 3U : 2U, 1};
            }
            if (qmd[16] & (1U << 5)) return "second dependent QMD unsupported";
        }
        return error;
    }
private:
    // Release slots (address low, flags | address high, payload). NVN2 patches a third one at
    // word 52 for queue syncs (e.g. a compute queue releasing a semaphore another queue waits on).
    static constexpr std::array<Word, 3> ReleaseSlots{24, 28, 52};

    struct State {
        Descriptor descriptor{};
        std::int32_t dependencies{};
        std::int32_t deferred{};
        bool loaded{};
        bool scheduled{};
        bool completed{};
    };
    // One table for every channel: a QMD's dependency counter is state of the QMD itself, and
    // title 1 schedules a QMD on one channel while another decrements it (a decrement that
    // arrived first was kept by the other channel's scheduler and the QMD never launched).
    static inline std::unordered_map<Address, State> states;
};
} // namespace Tegra
