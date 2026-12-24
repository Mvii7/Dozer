// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdlib>
#include <set>
#include <string>
#include <string_view>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "common/nx2_switch.h"
#include "core/nx2_game_defaults.h"

namespace {

using namespace Core::Nx2GameDefaults;

constexpr u64 OtherGame = 0x0400000000010000ULL;

std::string Value(const char* name) {
    const char* const value = Common::Nx2Switch::GetEnv(name);
    return value == nullptr ? "" : value;
}

void Set(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void Unset(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

bool OrderedReads() {
    static Common::Nx2Switch::Cache<bool> cache;
    return cache.Get([] { return Value("EDEN_NX2_ORDERED_READS") == "1"; });
}

} // Anonymous namespace

TEST_CASE("Nx2GameDefaults: every row names a switch once a game", "[core]") {
    std::set<std::pair<u64, std::string_view>> seen;
    for (const Row& row : Table) {
        INFO(row.game.name << " " << row.name);
        REQUIRE(std::string_view{row.name}.starts_with("EDEN_NX2_"));
        REQUIRE(!std::string_view{row.value}.empty());
        REQUIRE(!row.reason.empty());
        REQUIRE((row.game.program_id >> 56) == 0x04);
        REQUIRE(seen.emplace(row.game.program_id, row.name).second);
    }
}

TEST_CASE("Nx2GameDefaults: a game after another one gets its own switches", "[core]") {
    Set("EDEN_NX2_ORDERED_READS", "");
    Set("EDEN_NX2_GOB_HINT", "");

    Apply(OtherGame);
    REQUIRE(!OrderedReads());

    Apply(Yoshi.program_id);
    REQUIRE(OrderedReads());
    REQUIRE(Value("EDEN_NX2_GOB_HINT").empty());

    Apply(TearsOfTheKingdom.program_id);
    REQUIRE(!OrderedReads());
    REQUIRE(Value("EDEN_NX2_GOB_HINT") == "1");

    Apply(0);
    REQUIRE(Value("EDEN_NX2_GOB_HINT").empty());
}

TEST_CASE("Nx2GameDefaults: what the user set wins", "[core]") {
    Set("EDEN_NX2_ORDERED_READS", "0");
    Apply(Yoshi.program_id);
    REQUIRE(Value("EDEN_NX2_ORDERED_READS") == "0");
    Set("EDEN_NX2_ORDERED_READS", "");
    REQUIRE(Value("EDEN_NX2_ORDERED_READS") == "1");
    Apply(0);
}

TEST_CASE("Nx2GameDefaults: a game's switches win over Dozer's launchers", "[core]") {
    Set("EDEN_NX2_LAUNCHER", "1");
    Set("EDEN_NX2_ORDERED_READS", "0");
    Apply(Yoshi.program_id);
    REQUIRE(Value("EDEN_NX2_ORDERED_READS") == "1");

    // Set by the user before the launcher ran.
    Set("DOZER_USER_EDEN_NX2_ORDERED_READS", "2");
    REQUIRE(Value("EDEN_NX2_ORDERED_READS") == "2");

    // No row: the launcher's.
    Apply(OtherGame);
    REQUIRE(Value("EDEN_NX2_ORDERED_READS") == "0");

    Apply(0);
    Unset("DOZER_USER_EDEN_NX2_ORDERED_READS");
    Unset("EDEN_NX2_ORDERED_READS");
    Unset("EDEN_NX2_LAUNCHER");
}
