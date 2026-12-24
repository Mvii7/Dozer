// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdlib>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "common/nx2_switch.h"
#include "core/nx2_game_defaults.h"

namespace Core::Nx2GameDefaults {

namespace {

std::vector<const char*> g_applied; ///< Names Apply set

void SetVariable(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void UnsetVariable(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

} // Anonymous namespace

void Apply(u64 program_id) {
    Clear();
    std::string applied;
    std::string kept;
    std::string_view game;
    for (const Row& row : Table) {
        if (!SameGame(row.game.program_id, program_id)) {
            continue;
        }
        game = row.game.name;
        const char* const current = Common::Nx2Switch::GetEnv(row.name);
        if (current != nullptr && current[0] != '\0') {
            kept += fmt::format(" {}={}", row.name, current);
            continue;
        }
        SetVariable(row.name, row.value);
        g_applied.push_back(row.name);
        applied += fmt::format(" {}={}", row.name, row.value);
    }
    if (game.empty()) {
        return;
    }
    Common::Nx2Switch::BumpGeneration();
    LOG_INFO(Core, "Game switches for {} ({:016X}):{}", game, program_id,
             applied.empty() ? " none" : applied);
    if (!kept.empty()) {
        LOG_INFO(Core, "Game switches set by the user, left as they are:{}", kept);
    }
}

void Clear() {
    if (g_applied.empty()) {
        return;
    }
    for (const char* const name : g_applied) {
        UnsetVariable(name);
    }
    g_applied.clear();
    Common::Nx2Switch::BumpGeneration();
}

} // namespace Core::Nx2GameDefaults
