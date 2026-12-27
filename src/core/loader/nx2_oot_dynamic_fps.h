// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <span>

#include "common/common_types.h"

// EDEN_NX2_OOT_DYN=1 (the Tuning tab and the launchers set it): Ocarina of Time keeps its speed
// below 60 fps. Dark's dynamic FPS routine (Eglantine), taken from Lichii's built-in patch
// (zortos293/Lichii).
//
// The game advances a fixed step a frame (s8 = s1 / s0: 60 over its target rate), so it slows down
// when frames take longer. That division becomes a call to a routine in the zeros after the text
// segment: it times the frames with the guest's counter (at most 100 ms each, smoothed by 1/8) and
// raises the step to the real time once that is over 1.03 of the game's. It never lowers it.
//
// The counter has to run at real time: with the patch in, CoreTiming ignores the CPU Clocks and
// Synchronize Core Speed settings (Core::g_nx2_oot_dyn_applied).
//
// The addresses are of one build of the game; nothing is written unless all of it is as expected.
namespace Loader::Nx2OotDynamicFps {

constexpr u64 ProgramId = 0x0400486024DEC000ULL;

constexpr std::array<u8, 20> BuildId{0xE0, 0xF3, 0xCC, 0xFA, 0xF5, 0x00, 0x65, 0xAE, 0x4E, 0xA0,
                                     0x1E, 0xB5, 0xAE, 0xB1, 0x3B, 0x1A, 0x45, 0xDA, 0x33, 0x48};

constexpr size_t Site = 0x6E6CC4;
constexpr size_t Cave = 0x3C46200;
/// The last counter value and the smoothed ticks, near the end of .bss. That the game does not use
/// it is not checked here (.bss is all zeros at load): Lichii's notes list main+0x4E9A4C8 to
/// 0x4EA0000 as never referenced in this build.
constexpr size_t State = 0x4E9FE00;
constexpr size_t StateSize = 0x10;

constexpr u32 Original = 0x1E201828; // fdiv s8, s1, s0
constexpr u32 Call = 0x94D57D4F;     // bl Cave

constexpr std::array<u32, 30> Routine{
    0x1E201828, // fdiv s8, s1, s0
    0xB00092CA, // adrp x10, State
    0x9138014A, // add x10, x10, #0xe00
    0xD53BE02B, // mrs x11, CNTPCT_EL0
    0xF940014C, // ldr x12, [x10]
    0xF900014B, // str x11, [x10]
    0xB40002CC, // cbz x12, ret
    0xCB0C016B, // sub x11, x11, x12
    0xD53BE00D, // mrs x13, CNTFRQ_EL0
    0xD280014E, // mov x14, #10
    0x9ACE09AE, // udiv x14, x13, x14
    0xEB0E017F, // cmp x11, x14
    0x9A8B81CB, // csel x11, x14, x11, hi
    0xF940054C, // ldr x12, [x10, #8]
    0xB500004C, // cbnz x12, +8
    0xAA0B03EC, // mov x12, x11
    0xCB0C016E, // sub x14, x11, x12
    0x8B8E0D8C, // add x12, x12, x14, asr #3
    0xF900054C, // str x12, [x10, #8]
    0x9E230182, // ucvtf s2, x12
    0x9E2301A3, // ucvtf s3, x13
    0x1E231842, // fdiv s2, s2, s3
    0x1E210842, // fmul s2, s2, s1
    0x1C0000C3, // ldr s3, =1.03
    0x1E230903, // fmul s3, s8, s3
    0x1E232040, // fcmp s2, s3
    0x5400004D, // b.le ret
    0x1E204048, // fmov s8, s2
    0xD65F03C0, // ret
    0x3F83D70A, // 1.03f
};

enum class Result {
    Applied,
    OtherBuild,
    Changed, ///< The division, the cave or the state is not as expected (another mod's)
};

/// `image` is the whole module with its .bss, `text_end` the end of the text segment's own bytes.
inline Result Apply(std::span<u8> image, size_t text_end, std::span<const u8> build_id) {
    if (build_id.size() < BuildId.size() ||
        !std::equal(BuildId.begin(), BuildId.end(), build_id.begin())) {
        return Result::OtherBuild;
    }
    const auto zeros = [image](size_t offset, size_t size) {
        return std::ranges::all_of(image.subspan(offset, size), [](u8 byte) { return byte == 0; });
    };
    constexpr size_t CaveSize = Routine.size() * sizeof(u32);
    static_assert((Cave & 0xFFF) + CaveSize <= 0x1000);
    // The rest of the text's last page: mapped executable, and not the game's.
    if (image.size() < State + StateSize || text_end <= (Cave & ~size_t{0xFFF}) ||
        text_end > Cave || !zeros(Cave, CaveSize) || !zeros(State, StateSize)) {
        return Result::Changed;
    }
    u32 word;
    std::memcpy(&word, image.data() + Site, sizeof(word));
    if (word != Original) {
        return Result::Changed;
    }
    std::memcpy(image.data() + Cave, Routine.data(), CaveSize);
    std::memcpy(image.data() + Site, &Call, sizeof(Call));
    return Result::Applied;
}

} // namespace Loader::Nx2OotDynamicFps
