// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <cstdlib>
#include <string>

#include <fmt/format.h>

#include "common/logging.h"
#include "common/nx2_switch.h"
#include "core/nx2_game_defaults.h"

namespace Core::Nx2GameDefaults {

namespace {

std::atomic<u64> g_running_game{};

const char* FindForRunningGame(const char* name) noexcept {
    return Find(g_running_game.load(std::memory_order_acquire), name);
}

} // Anonymous namespace

void Apply(u64 program_id) {
    g_running_game.store(program_id, std::memory_order_release);
    Common::Nx2Switch::g_game_default.store(&FindForRunningGame, std::memory_order_release);
    Common::Nx2Switch::BumpGeneration();

    std::string applied;
    std::string kept;
    std::string_view game;
    for (const Row& row : Table) {
        if (!SameGame(row.game.program_id, program_id)) {
            continue;
        }
        game = row.game.name;
        const char* const user = std::getenv(row.name);
        if (user != nullptr && user[0] != '\0') {
            kept += fmt::format(" {}={}", row.name, user);
        } else {
            applied += fmt::format(" {}={}", row.name, row.value);
        }
    }
    if (!applied.empty()) {
        LOG_INFO(Core, "Game switches for {} ({:016X}):{}", game, program_id, applied);
    }
    if (!kept.empty()) {
        LOG_INFO(Core, "Game switches set by the user for {}, theirs are used:{}", game, kept);
    }
}

} // namespace Core::Nx2GameDefaults
