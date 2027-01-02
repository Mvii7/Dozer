// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <string_view>

#include "common/common_types.h"

// The EDEN_NX2_* switches single Switch 2 games need, in one place: when another game breaks, this
// shows what helped which game. System::Load names the running game (Apply) before the kernel, the
// services and the GPU read their switches, for every game started in a session.
//
// The user's environment or nx2_switches.txt wins over a row, and a row wins over the Tuning tab
// (yuzu/nx2perf_session.cpp) and Dozer's launchers (dist/dozer). The log's "Game switches" lines
// name what is used.
//
// ANOTHER GAME FLICKERS, DRAWS WRONG OBJECTS OR STRETCHED TRIANGLES? Try Yoshi's rows on it, from
// nx2_switches.txt, and add a row for each one it needs:
//   EDEN_NX2_COMPUTE_ARGS=1            garbage compute sizes: stray lines, wrong effects. A general
//                                      problem, but off elsewhere: in Mario Kart World the front
//                                      thread waits about 6 more times a frame with it
//   EDEN_NX2_READ_TRAPS=0              objects flash
//   EDEN_NX2_ASYNC_READBACK=0          wrong or stretched objects
//   EDEN_NX2_ASYNC_SKIP=0 and
//   EDEN_NX2_ASYNC_TRANSLATION=0       objects missing or wrong while shaders build (more hitches)
// Or Ocarina of Time's EDEN_NX2_COUNTER_READS=1 and EDEN_NX2_COUNTER_CARRY=1 when objects flash or
// vanish for a frame: off elsewhere, as the GPU thread waits for each count still pending.
// Yoshi also needs EDEN_NX2_MULTI_WATCH, STORE_AFTER, SHARED_PAGE_TRACK and COPYBACK_GUARD. They
// are on for every game (common/nx2_sync_fixes.h).
//
// To add one, add a row. The code that reads the switch must use Common::Nx2Switch::GetEnv, which
// falls back to the running game's row, and must not keep the value in a plain static, or the next
// game of the session runs with it: use Common::Nx2Switch::Cache.
//
// Not here: the patches of Donkey Kong Bananza and Mario Kart World (core/loader/nx2_dk_*.h,
// nx2_mkw_*.h, with their settings in core/nx2_perf_settings.h), and the overrides of Switch 1
// games (core/game_settings.h).
namespace Core::Nx2GameDefaults {

struct Game {
    u64 program_id;
    std::string_view name;
};

inline constexpr Game BreathOfTheWild{0x04007EF00011E001ULL, "Breath of the Wild"};
inline constexpr Game DonkeyKongBananza{0x040074A01BF12000ULL, "Donkey Kong Bananza"};
inline constexpr Game Duskbloods{0x0400D1D02399A000ULL, "The Duskbloods network test"};
inline constexpr Game FastFusion{0x040041E0212AE000ULL, "Fast Fusion"};
inline constexpr Game FireEmblemFortunesWeave{0x04007EF01F8AE000ULL,
                                              "Fire Emblem: Fortune's Weave"};
inline constexpr Game KirbyAirRiders{0x040077201BE50000ULL, "Kirby Air Riders"};
inline constexpr Game MarioKartWorld{0x0400C3F00006E000ULL, "Mario Kart World"};
inline constexpr Game MarioTennisFever{0x0400D4201C6EA000ULL, "Mario Tennis Fever"};
inline constexpr Game MarioWonder{0x040015100B514000ULL, "Super Mario Bros. Wonder"};
inline constexpr Game OcarinaOfTime{0x0400486024DEC000ULL, "Ocarina of Time"};
inline constexpr Game Orbitals{0x040004F027560000ULL, "Orbitals"};
inline constexpr Game OrbitalsDeluxe{0x040032B023CA4000ULL, "Orbitals Deluxe Edition"};
inline constexpr Game Pokopia{0x0400A3A01EE4C000ULL, "Pokemon Pokopia"};
inline constexpr Game TearsOfTheKingdom{0x0400F2C0115B6001ULL, "Tears of the Kingdom"};
inline constexpr Game Yoshi{0x0400245021D2C000ULL, "Yoshi and the Mysterious Book"};

struct Row {
    Game game;
    const char* name;
    const char* value;
    std::string_view reason; ///< What goes wrong without it
};

inline constexpr auto Table = std::to_array<Row>({
    {BreathOfTheWild, "EDEN_NX2_GOB_HINT", "1",
     "its Switch 1 textures are in the Switch 1 block order"},
    {BreathOfTheWild, "EDEN_NX2_RELEASE_PACE", "1", "runs at twice the speed"},
    {BreathOfTheWild, "EDEN_NX2_PRESENT_INTERVAL_WORD", "12:16:4",
     "may run a bit fast: presents ignore the swap interval it asks for"},

    {DonkeyKongBananza, "EDEN_NX2_RECORD_ORDER", "1",
     "can hang the GPU loading a level: draws from records as they were before it cleared them"},

    {Duskbloods, "EDEN_NX2_REMOTE_MEMORY", "1",
     "its heap asks for more than the 12 GB layout leaves, and it asks for remote memory"},
    {Duskbloods, "EDEN_NX2_SPARSE_REMAP", "1", "tears its GPU context down without the remap flag"},
    {Duskbloods, "EDEN_NX2_GRANT_FEATURES", "1",
     "tears its GPU context down when its features are denied"},
    {Duskbloods, "EDEN_NX2_GPU_ONLY_BACKED", "1",
     "writes constant buffers in GPU-only regions from the CPU: unbacked, nothing is drawn"},
    {Duskbloods, "EDEN_NX2_RANGE_RUNS", "1",
     "runs at about half the frame rate without it"},
    {Duskbloods, "EDEN_NX2_REPORT_WAIT", "3",
     "flashes black now and then: semaphore releases land before the work they follow"},
    {Duskbloods, "EDEN_NX2_TABLE_TRACKING", "1",
     "binds storage buffers through tables of tables and reads texture handles (its grading "
     "table and lighting inputs) from memory: other games' tracking binds them wrong"},
    {Duskbloods, "EDEN_NX2_SSBO_CBUF0_SIZE", "1",
     "a storage buffer's next word outside constant buffer 0, 0x3f810000, was taken as a 1 GiB "
     "size: a new buffer every few draws"},
    {Duskbloods, "EDEN_NX2_ASYNC_WAIT_UNSKIPPABLE", "1",
     "a texture drawn once while its pipeline compiles stays unmade: the start menu misses letters "
     "on a fresh shader cache"},
    {Duskbloods, "EDEN_NX2_SSBO_NATIVE_BARE", "1",
     "the word after a native pointer is another parameter: taken as a size it cut bindings short "
     "and reads past it came back zero"},
    {Duskbloods, "EDEN_NX2_JOIN_WRITEBACK", "1",
     "reuses render target memory for its UI and detail maps, which then showed garbage"},
    {Duskbloods, "EDEN_NX2_GC_DOWNLOAD_OVERLAPS", "1",
     "the same, for render targets the texture cache dropped"},
    {Duskbloods, "EDEN_NX2_MIP_NONE_LODS", "1",
     "its bloom reads level 1 through a sampler without mipmaps: held to level 0 it read a level "
     "nothing wrote"},
    {Duskbloods, "EDEN_NX2_TENSOR_SHADOWED", "0",
     "its upscaler network's register-heavy layers: the upscale stand-in replaces them"},
    {Duskbloods, "EDEN_NX2_DLSS_REPLACEMENT", "temporal",
     "renders a varying part of its frame for DLSS: a plain scale of it shimmers"},

    {FastFusion, "EDEN_NX2_ASYNC_WAIT_UNSKIPPABLE", "1",
     "one-time LUT and lighting draws skipped on a fresh shader cache leave the image dark"},
    {FastFusion, "EDEN_NX2_FORCE_SDR_STATUS", "1",
     "reports SDR to the game while keeping the host HDR swapchain active; Fast Fusion renders "
     "extremely dark when told the display is HDR"},
    {FastFusion, "EDEN_NX2_TENSOR_SHADOWED", "0",
     "its race upscaler network's tensor passes are replaced by FSR 3.1 or NVIDIA DLSS"},
    {FastFusion, "EDEN_NX2_DLSS_REPLACEMENT", "temporal",
     "renders its race frame for DLSS: FSR 3.1 or NVIDIA DLSS replaces the upscaler"},

    {FireEmblemFortunesWeave, "EDEN_NX2_TENSOR_STANDIN", "1",
     "its DLSS network is replaced by the temporal upscaler: skipping its layers avoids long "
     "pipeline builds"},
    {FireEmblemFortunesWeave, "EDEN_NX2_DLSS_REPLACEMENT", "temporal",
     "every 3D frame goes through its DLSS network; replace it with NVIDIA DLSS, FSR 3.1 or the "
     "temporal stand-in"},
    {FireEmblemFortunesWeave, "EDEN_NX2_JOIN_WRITEBACK", "1",
     "reuses GPU-written texture memory after menus, which otherwise leaves sky stripes and bloom"},
    {FireEmblemFortunesWeave, "EDEN_NX2_GC_DOWNLOAD_OVERLAPS", "1",
     "the same, for GPU-written images the texture cache dropped"},
    {FireEmblemFortunesWeave, "EDEN_NX2_ROOT_TABLES", "1",
     "keeps its material push constants in root table 0 (bank 17); without it, blit constants "
     "replace them and flood 3D scenes red"},
    {FireEmblemFortunesWeave, "EDEN_NX2_BACK_STAGES", "0",
     "EDEN_NX2_ROOT_TABLES does not reach the back-stage replicas"},
    {FireEmblemFortunesWeave, "EDEN_NX2_RELEASE_PACE", "1",
     "runs at twice the speed when it asks for two vblanks a frame"},
    {FireEmblemFortunesWeave, "EDEN_NX2_PRESENT_INTERVAL_WORD", "12:16:4",
     "presents ignore the swap interval it asks for (30 fps mode runs at 60 fps)"},

    {KirbyAirRiders, "EDEN_NX2_GC_DOWNLOAD_OVERLAPS", "1",
     "drops GPU-written overlapping targets (mode cards) without writing them back, so they "
     "come up black"},
    {KirbyAirRiders, "EDEN_NX2_TABLE_TRACKING", "1",
     "binds storage buffers through tables (including nested tables) and reads lighting/probe "
     "data and texture handles from memory (same pattern as Switch Sports Resort #269)"},
    {KirbyAirRiders, "EDEN_NX2_RELEASE_PACE", "1",
     "paces presents by release fences so game speed stays normal"},

    {MarioKartWorld, "EDEN_NX2_PRESENT_CORNER", "1",
     "draws into the top-left corner of its present images"},
    {MarioKartWorld, "EDEN_NX2_VDEC_EOS_DRAIN", "1",
     "aborts on a loading screen after a movie"},

    {MarioTennisFever, "EDEN_NX2_COUNTER_CARRY", "1",
     "occlusion counts reset across host submits and hide characters"},
    {MarioTennisFever, "EDEN_NX2_COUNTER_READS", "1",
     "conditional rendering reads stale occlusion reports and skips drawing characters"},

    {MarioWonder, "EDEN_NX2_CNTFRQ", "19200000",
     "converts ticks at 19.2 MHz (older SDK): 1.63x too fast otherwise"},

    {OcarinaOfTime, "EDEN_NX2_COUNTER_CARRY", "1", "objects flash white"},
    {OcarinaOfTime, "EDEN_NX2_COUNTER_READS", "1", "objects flash white"},
    {OcarinaOfTime, "EDEN_NX2_TABLE_TRACKING", "1",
     "reads its lights' shadow map handles from memory: other games' tracking looks for them in "
     "unrelated constant buffer words"},
    {OcarinaOfTime, "EDEN_NX2_VDEC_AHEAD", "1", "its movies stutter and fall behind their sound"},

    {Orbitals, "EDEN_NX2_REPORT_WAIT", "3",
     "see-through scenes, a freeze on load and split-screen flicker"},
    {OrbitalsDeluxe, "EDEN_NX2_REPORT_WAIT", "3",
     "see-through scenes, a freeze on load and split-screen flicker"},

    {Pokopia, "EDEN_NX2_BUFFER_DOWNLOADS", "1", "the sky is black or flickers"},

    {TearsOfTheKingdom, "EDEN_NX2_GOB_HINT", "1",
     "its Switch 1 textures are in the Switch 1 block order"},
    {TearsOfTheKingdom, "EDEN_NX2_RELEASE_PACE", "1", "stays at 30 fps"},
    {TearsOfTheKingdom, "EDEN_NX2_PRESENT_INTERVAL_WORD", "12:16:4",
     "runs at twice the speed when it asks for two vblanks a frame"},
    {TearsOfTheKingdom, "EDEN_NX2_TENSOR_SKIP_UNBUILT", "2",
     "the first movie stands still for up to 40 s"},

    {Yoshi, "EDEN_NX2_ORDERED_READS", "1",
     "reads stale GPU values, corrupts its heap and draws with garbage state"},
    {Yoshi, "EDEN_NX2_SYNC_MOVIE_SUBMITS", "1", "the first movie pass reads invalid textures"},
    {Yoshi, "EDEN_NX2_TENSOR_STANDIN", "1",
     "its upscaler network smears, and one of its pipelines never finished building"},
    {Yoshi, "EDEN_NX2_COMPUTE_ARGS", "1",
     "dispatches run with garbage sizes: stray lines in the book"},
    {Yoshi, "EDEN_NX2_READ_TRAPS", "0", "objects flash, then draws break"},
    {Yoshi, "EDEN_NX2_ASYNC_READBACK", "0", "draws break"},
    {Yoshi, "EDEN_NX2_ASYNC_WAIT_UNSKIPPABLE", "1",
     "a skipped draw leaves what later ones read unmade"},
});

/// Whether two ids are the same game: the platform byte and the program index don't count.
[[nodiscard]] constexpr bool SameGame(u64 lhs, u64 rhs) {
    constexpr u64 Mask = 0x00FFFFFFFFFFF000ULL;
    return (lhs & Mask) == (rhs & Mask);
}

/// The value of `name` in `program_id`'s rows, or nullptr.
[[nodiscard]] constexpr const char* Find(u64 program_id, std::string_view name) {
    for (const Row& row : Table) {
        if (SameGame(row.game.program_id, program_id) && name == row.name) {
            return row.value;
        }
    }
    return nullptr;
}

/// From now on switches are read with the rows of the Switch 2 game `program_id` (0: none).
void Apply(u64 program_id);

} // namespace Core::Nx2GameDefaults
