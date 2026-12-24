// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <string_view>

#include "common/common_types.h"

// The EDEN_NX2_* switches single Switch 2 games need, in one place: when another game breaks, this
// shows what helped which game. System::Load sets a game's switches in the environment before the
// kernel, the services and the GPU read them, and takes them back when the game stops.
//
// Anything set already wins: a launcher, nx2_switches.txt or the Tuning tab. The log names both the
// switches set and those left alone ("Game switches").
//
// To add one, add a row. The code that reads the switch must not keep its value in a plain static,
// or the next game of the session runs with it: use Common::Nx2Switch::Cache.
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
inline constexpr Game Duskbloods{0x0400D1D02399A000ULL, "The Duskbloods network test"};
inline constexpr Game MarioKartWorld{0x0400C3F00006E000ULL, "Mario Kart World"};
inline constexpr Game MarioWonder{0x040015100B514000ULL, "Super Mario Bros. Wonder"};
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

    {Duskbloods, "EDEN_NX2_REMOTE_MEMORY", "1",
     "its heap asks for more than the 12 GB layout leaves, and it asks for remote memory"},
    {Duskbloods, "EDEN_NX2_SPARSE_REMAP", "1", "tears its GPU context down without the remap flag"},
    {Duskbloods, "EDEN_NX2_GRANT_FEATURES", "1",
     "tears its GPU context down when its features are denied"},
    {Duskbloods, "EDEN_NX2_GPU_ONLY_BACKED", "1",
     "writes constant buffers in GPU-only regions from the CPU: unbacked, nothing is drawn"},

    {MarioKartWorld, "EDEN_NX2_PRESENT_CORNER", "1",
     "draws into the top-left corner of its present images"},
    {MarioKartWorld, "EDEN_NX2_VDEC_EOS_DRAIN", "1",
     "aborts on a loading screen after a movie"},

    {MarioWonder, "EDEN_NX2_CNTFRQ", "19200000",
     "converts ticks at 19.2 MHz (older SDK): 1.63x too fast otherwise"},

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
});

/// Whether two ids are the same game: the platform byte and the program index don't count.
[[nodiscard]] constexpr bool SameGame(u64 lhs, u64 rhs) {
    constexpr u64 Mask = 0x00FFFFFFFFFFF000ULL;
    return (lhs & Mask) == (rhs & Mask);
}

/// Sets the switches of the Switch 2 game `program_id`, after taking back those of the last game.
void Apply(u64 program_id);

/// Takes back the switches Apply set.
void Clear();

} // namespace Core::Nx2GameDefaults
