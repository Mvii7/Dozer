// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdlib>
#include <set>
#include <string>
#include <string_view>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "core/nx2_game_defaults.h"

namespace {

using namespace Core::Nx2GameDefaults;

std::string Value(const char* name) {
    const char* const value = std::getenv(name);
    return value == nullptr ? "" : value;
}

void Set(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

} // Anonymous namespace

TEST_CASE("Nx2GameDefaults: every row names a switch once a game", "[core]") {
    std::set<std::pair<u64, std::string_view>> seen;
    for (const Row& row : Table) {
        INFO(row.game.name << " " << row.name);
        REQUIRE(std::string_view{row.name}.starts_with("EDEN_NX2_"));
        REQUIRE(!std::string_view{row.value}.empty());
        REQUIRE(!row.reason.empty());
        REQUIRE(row.game.program_id >> 56 == 0x04);
        REQUIRE(seen.emplace(row.game.program_id, row.name).second);
    }
}

TEST_CASE("Nx2GameDefaults: a game's switches go when it stops", "[core]") {
    Set("EDEN_NX2_GOB_HINT", "");
    Set("EDEN_NX2_RELEASE_PACE", "");
    Set("EDEN_NX2_BUFFER_DOWNLOADS", "");

    Apply(TearsOfTheKingdom.program_id);
    REQUIRE(Value("EDEN_NX2_GOB_HINT") == "1");
    REQUIRE(Value("EDEN_NX2_RELEASE_PACE") == "1");
    REQUIRE(Value("EDEN_NX2_BUFFER_DOWNLOADS").empty());

    Apply(Pokopia.program_id);
    REQUIRE(Value("EDEN_NX2_GOB_HINT").empty());
    REQUIRE(Value("EDEN_NX2_BUFFER_DOWNLOADS") == "1");

    Clear();
    REQUIRE(Value("EDEN_NX2_BUFFER_DOWNLOADS").empty());

    Apply(0x0400000000010000ULL);
    REQUIRE(Value("EDEN_NX2_GOB_HINT").empty());
}

TEST_CASE("Nx2GameDefaults: what the user set stays", "[core]") {
    Set("EDEN_NX2_GOB_HINT", "0");
    Apply(TearsOfTheKingdom.program_id);
    REQUIRE(Value("EDEN_NX2_GOB_HINT") == "0");
    Clear();
    REQUIRE(Value("EDEN_NX2_GOB_HINT") == "0");
    Set("EDEN_NX2_GOB_HINT", "");
}
