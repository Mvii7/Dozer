// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>

#include "common/common_types.h"

// EDEN_NX2_MKW_DYN=1 (off by default): Mario Kart World's dynamic frame rate patch, after the
// Lichii fork's (zortos293/Lichii#1332, with SerkiGohan's vblank wait fix). It rewrites the game's
// main module as it loads; unset or any other value leaves the module untouched. Applied, it
// sets Core::g_nx2_mkw_dyn_applied, which nx2_gsv.h reads: presents are paced to every vblank.
//
// The game picks a 1- or 2-vblank frame mode in its main loop and keeps a time account (frame
// cost - interval * 16.67 ms), advancing 1 or 2 steps a frame. It stays in real time while the
// cost it reads is the real frame time, so three words change:
//   mode:       ldr w8, [x19, #0x210]  ->  mov w8, #0 (the game chooses the mode itself)
//   frame time: ldr xN, [x19, #0x128]  ->  ldr xN, [x19, #0xe8] (the whole frame, not the CPU's)
//   vblank wait: b.lo -> b: the vsync function waits until 0.99 * interval / 60 s after the
//     frame start, which made every 2-step frame read as 33 ms and kept the game at 30 fps.
// EDEN_NX2_MKW_DYN_MIN_FPS=<20|15|30> (unset: 20; 30: off): below 30 fps the game, which picks at
// most 2 vblanks, runs in slow motion. For 20 and 15 the mode load branches to code the loader
// puts in an extra page after the module (mapped without execute, k_process.cpp), which times the frames with the guest's counter and, after a frame
// over 2 vblanks, sets 3 (or 4) in [+0x210] and [+0x214]: the game keeps a non-zero interval as it
// is (as exploitizm/mkw-pit-stop found). The time the chosen intervals did not cover is carried
// over, at most one vblank, so frame times between whole vblanks mix the intervals. Its state is
// in a second extra page, writable.
// Sites are found by their instruction sequences, not by address; nothing is changed unless each
// matches exactly once.
namespace Loader::Nx2MkwDynamicFps {

constexpr u64 ProgramId = 0x0400C3F00006E000ULL;

/// EDEN_NX2_MKW_DYN's value: only "1..." turns the patch on.
constexpr bool Enabled(const char* value) {
    return value != nullptr && value[0] == '1';
}

constexpr u32 ModeLoad = 0xB9421268;         // ldr w8, [x19, #0x210]
constexpr u32 ModeSet = 0x52800008;          // mov w8, #0
constexpr u32 FrameCpuTime = 0xF9409660;     // ldr xN, [x19, #0x128], Rt in bits 0-4
constexpr u32 FrameWholeTime = 0xF9407660;   // ldr xN, [x19, #0xe8]
constexpr u32 Mov60 = 0x52A84E08;            // mov w8, #60.0f
constexpr u32 WaitLoadInterval = 0xB9408A68; // ldr w8, [x19, #0x88]
constexpr u32 WaitCompare = 0x7100091F;      // cmp w8, #2

constexpr size_t CaveWords = 62;
constexpr u32 ExtraBytes = 0x2000; // the loader's extra pages: the code's, then the state's
constexpr size_t StateBytes = 32;
constexpr size_t CaveAdrp = 4;      // adrp x9, state
constexpr size_t CaveAdd = 5;       // add x9, x9, #state
constexpr size_t CaveMaxSteps = 24; // mov w8, #steps
constexpr size_t CaveMaxWant = 37;  // mov x12, #steps
constexpr size_t CaveReturn = 61;   // b mode + 1

// x19: the game's frame object. State: +0 last count, +8 time carried over (counter ticks * 60,
// so a vblank is CNTFRQ), +0x10 the game's [+0x210], +0x14 whether it is replaced. Returns w8.
constexpr std::array<u32, CaveWords> Cave{
    0xA9BD2BE9U, 0xA90133EBU, 0xD53B4209U, 0xF90013E9U, 0x90000009U, 0x91000129U,
    0xD53BE02AU, 0xF940012BU, 0xF900012AU, 0x52800008U, 0xB400040BU, 0xCB0B014AU,
    0xD280078BU, 0x9B0B7D4AU, 0xD53BE00BU, 0x8B0B016CU, 0x8B4B118CU, 0xEB0C015FU,
    0x54000068U, 0xF900053FU, 0x14000016U, 0xB942166CU, 0x7100059FU, 0x1A9F258CU,
    0x52800068U, 0x6B08019FU, 0x1A88918CU, 0x9B0B7D8CU, 0xF9400528U, 0x8B0A0108U,
    0xEB0C0108U, 0x9A9F8108U, 0xEB0B011FU, 0x9A8B9108U, 0xF9000528U, 0x8B08014AU,
    0x9ACB0948U, 0xD280006CU, 0xEB0C011FU, 0x9A8C9108U, 0xF1000D1FU, 0x1A9F2108U,
    0x34000148U, 0xB940152AU, 0x350000AAU, 0xB942126AU, 0xB900112AU, 0x5280002AU,
    0xB900152AU, 0xB9021268U, 0xB9021668U, 0x14000006U, 0xB940152AU, 0x3400008AU,
    0xB940112AU, 0xB902126AU, 0xB900153FU, 0xF94013E9U, 0xD51B4209U, 0xA94133EBU,
    0xA8C32BE9U, 0x14000000U};

/// EDEN_NX2_MKW_DYN_MIN_FPS's value as the most vblanks a frame: 3 for "20" or unset, 4 for "15",
/// 0 (the game's own 2) for "30" and anything else.
constexpr u32 MaxSteps(const char* value) {
    const std::string_view fps = value != nullptr ? value : "";
    return fps.empty() || fps == "20" ? 3 : fps == "15" ? 4 : 0;
}

/// Whether the value is one MaxSteps knows; another is worth a warning.
constexpr bool KnownMinFps(const char* value) {
    return MaxSteps(value) != 0 || std::string_view{value} == "30";
}

struct Result {
    bool applied{};
    u32 max_steps{};        // 3 or 4: EDEN_NX2_MKW_DYN_MIN_FPS went in
    bool min_fps_missed{};  // asked for, but there is no room for it
    size_t mode{};
    size_t frame_time{};
    size_t vblank_wait{};
    size_t mode_matches{};
    size_t frame_time_matches{};
    size_t vblank_wait_matches{};
};

/// The vsync function's b.lo (word index), found by the words around it; `matches` counts them.
inline size_t FindVblankWait(const u8* code, size_t count, size_t& matches) {
    const auto word = [code](size_t index) {
        u32 value;
        std::memcpy(&value, code + index * sizeof(u32), sizeof(value));
        return value;
    };
    size_t site = 0;
    matches = 0;
    for (size_t i = 0; i + 4 < count; ++i) {
        if (word(i) == WaitLoadInterval && word(i + 1) == WaitCompare &&
            (word(i + 2) & 0xFF00001F) == 0x54000003 && word(i + 4) == Mov60) { // b.lo
            site = i + 2;
            ++matches;
        }
    }
    return site;
}

/// b.lo's imm19 (bits 5-23, in words) is the unconditional branch's imm26.
constexpr u32 Unconditional(u32 b_lo) {
    const s32 offset = static_cast<s32>(b_lo << 8) >> 13;
    return 0x14000000U | (static_cast<u32>(offset) & 0x03FFFFFFU);
}

/// `b` from one word index to another.
constexpr u32 Branch(size_t from, size_t to) {
    return 0x14000000U |
           (static_cast<u32>(static_cast<s64>(to) - static_cast<s64>(from)) & 0x03FFFFFFU);
}

struct WaitResult {
    bool applied{};
    size_t site{};
    size_t matches{};
};

/// Only the vblank wait, for another game that shares the vsync function (Bananza's, behind
/// EDEN_NX2_DK_DYN_NOWAIT). Nothing is changed unless it matches exactly once.
inline WaitResult SkipVblankWait(std::span<u8> text, u32 text_size) {
    WaitResult result{};
    if (text.size() < text_size) {
        return result;
    }
    u8* const code = text.data();
    result.site = FindVblankWait(code, text_size / sizeof(u32), result.matches);
    if (result.matches != 1) {
        return result;
    }
    u32 value;
    std::memcpy(&value, code + result.site * sizeof(u32), sizeof(value));
    value = Unconditional(value);
    std::memcpy(code + result.site * sizeof(u32), &value, sizeof(value));
    result.applied = true;
    return result;
}

/// `text` starts at the text segment; `text_size` is its size in the NSO header. For `max_steps`
/// (MaxSteps; 0: none), `cave` and `state` are offsets from the text segment of zeroed memory that
/// nothing else uses (0: none): CaveWords of it executable, then StateBytes of it writable.
inline Result Apply(std::span<u8> text, u32 text_size, u64 cave = 0, u64 state = 0,
                    u32 max_steps = 0) {
    Result result{};
    if (text.size() < text_size) {
        return result;
    }
    u8* const code = text.data();
    const size_t count = text_size / sizeof(u32);
    const auto word = [code](size_t index) {
        u32 value;
        std::memcpy(&value, code + index * sizeof(u32), sizeof(value));
        return value;
    };
    const auto put = [code](size_t index, u32 value) {
        std::memcpy(code + index * sizeof(u32), &value, sizeof(value));
    };
    for (size_t i = 2; i + 8 < count; ++i) {
        if (word(i) != ModeLoad || word(i - 2) != 0x6B01013F || // cmp w9, w1
            (word(i - 1) & 0xFF00001F) != 0x54000001 ||         // b.ne
            (word(i + 1) & 0xFF00001F) != 0x35000008) {         // cbnz w8
            continue;
        }
        for (size_t j = i + 2; j < i + 8; ++j) {
            if (word(j) == Mov60) {
                result.mode = i;
                ++result.mode_matches;
                break;
            }
        }
    }
    if (result.mode_matches == 1) {
        const size_t end = (std::min)(result.mode + 32, count);
        for (size_t i = result.mode + 1; i < end; ++i) {
            if ((word(i) & 0xFFFFFFE0) == FrameCpuTime) {
                result.frame_time = i;
                ++result.frame_time_matches;
            }
        }
    }
    result.vblank_wait = FindVblankWait(code, count, result.vblank_wait_matches);
    if (result.mode_matches != 1 || result.frame_time_matches != 1 ||
        result.vblank_wait_matches != 1) {
        return result;
    }
    put(result.mode, ModeSet);
    if (max_steps != 0) {
        // 128 MiB: the reach of the two branches.
        const bool fits = cave >= text_size && cave % 4 == 0 && state % 16 == 0 &&
                          state >= cave + CaveWords * 4 && state + StateBytes <= text.size() &&
                          state < (u64{1} << 27);
        if (fits) {
            const size_t at = static_cast<size_t>(cave / 4);
            for (size_t i = 0; i < CaveWords; ++i) {
                put(at + i, Cave[i]);
            }
            const u32 pages = static_cast<u32>((state >> 12) - ((cave + CaveAdrp * 4) >> 12));
            put(at + CaveAdrp, Cave[CaveAdrp] | ((pages & 3) << 29) | ((pages >> 2) << 5));
            put(at + CaveAdd, Cave[CaveAdd] | (static_cast<u32>(state & 0xFFF) << 10));
            put(at + CaveMaxSteps, 0x52800008U | (max_steps << 5));
            put(at + CaveMaxWant, 0xD280000CU | (max_steps << 5));
            put(at + CaveReturn, Branch(at + CaveReturn, result.mode + 1));
            put(result.mode, Branch(result.mode, at));
            result.max_steps = max_steps;
        } else {
            result.min_fps_missed = true;
        }
    }
    put(result.frame_time, FrameWholeTime | (word(result.frame_time) & 0x1F));
    put(result.vblank_wait, Unconditional(word(result.vblank_wait)));
    result.applied = true;
    return result;
}

/// The loader's entry: nullopt (the module untouched) unless EDEN_NX2_MKW_DYN is on and this is
/// Mario Kart World's main module.
inline std::optional<Result> ApplyIfEnabled(const char* switch_value, u64 program_id,
                                            std::string_view module_name, std::span<u8> text,
                                            u32 text_size, u64 cave = 0, u64 state = 0,
                                            u32 max_steps = 0) {
    if (!Enabled(switch_value) || module_name != "main" || program_id != ProgramId) {
        return std::nullopt;
    }
    return Apply(text, text_size, cave, state, max_steps);
}

} // namespace Loader::Nx2MkwDynamicFps
