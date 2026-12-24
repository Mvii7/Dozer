// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cctype>
#include <cstdlib>
#include <string>

#include "common/common_types.h"
#include "common/logging.h"

namespace Common {

namespace Nx2Switch {

/// On a cache line of its own: every switch check reads it, many times a draw, and a counter
/// another thread writes must not share the line.
struct alignas(64) GenerationLine {
    std::atomic<u32> value{1};
};
inline GenerationLine g_generation;

[[nodiscard]] inline u32 Generation() noexcept {
    return g_generation.value.load(std::memory_order_acquire);
}

inline void BumpGeneration() noexcept {
    g_generation.value.fetch_add(1, std::memory_order_release);
}

/// The running game's own value for a switch, or nullptr (core/nx2_game_defaults.h).
using GameDefaultFn = const char* (*)(const char* name) noexcept;
inline std::atomic<GameDefaultFn> g_game_default{nullptr};

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
/// The user's own value for a switch, or nullptr. Dozer's launchers (dist/dozer) set
/// EDEN_NX2_LAUNCHER and keep the variables that were there before them as DOZER_USER_<name>.
[[nodiscard]] inline const char* UserValue(const char* name) {
    const char* const value = std::getenv("EDEN_NX2_LAUNCHER") != nullptr
                                  ? std::getenv((std::string{"DOZER_USER_"} + name).c_str())
                                  : std::getenv(name);
    return value != nullptr && value[0] != '\0' ? value : nullptr;
}

/// The variable. For a switch the running game has a value of its own for: the user's, else the
/// game's.
[[nodiscard]] inline const char* GetEnv(const char* name) noexcept {
    const GameDefaultFn game_default = g_game_default.load(std::memory_order_acquire);
    const char* const game = game_default != nullptr ? game_default(name) : nullptr;
    if (game == nullptr) {
        return std::getenv(name);
    }
    const char* const user = UserValue(name);
    return user != nullptr ? user : game;
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

[[nodiscard]] inline bool DefaultOn(const char* name) noexcept {
    const char* value = GetEnv(name);
    return value == nullptr || value[0] != '0';
}

[[nodiscard]] inline int Mode012(const char* name) noexcept {
    const char* value = GetEnv(name);
    return value == nullptr ? 1 : value[0] == '0' ? 0 : value[0] == '2' ? 2 : 1;
}

template <typename T>
struct Cache {
    std::atomic<u32> gen{0};
    std::atomic<T> value{};

    template <typename Init>
    [[nodiscard]] T Get(Init&& init) noexcept(noexcept(init())) {
        const u32 current = Generation();
        if (gen.load(std::memory_order_acquire) != current) {
            const T computed = init();
            value.store(computed, std::memory_order_relaxed);
            gen.store(current, std::memory_order_release);
            return computed;
        }
        return value.load(std::memory_order_relaxed);
    }
};

[[nodiscard]] inline bool DefaultOnCached(Cache<bool>& cache, const char* name) noexcept {
    return cache.Get([name] { return DefaultOn(name); });
}

[[nodiscard]] inline s8 Mode012Cached(Cache<s8>& cache, const char* name) noexcept {
    return cache.Get([name] { return static_cast<s8>(Mode012(name)); });
}

} // namespace Nx2Switch

/// Reads an EDEN_NX2_* mode switch: 0/off/false/no, 1/on/true/yes, or 2. Unset gives
/// default_mode, and so does anything else, with a warning.
inline int Nx2SwitchMode(const char* name, int default_mode) {
    const char* value = Nx2Switch::GetEnv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_mode;
    }
    std::string text{value};
    for (char& c : text) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (text == "0" || text == "off" || text == "false" || text == "no") {
        return 0;
    }
    if (text == "1" || text == "on" || text == "true" || text == "yes") {
        return 1;
    }
    if (text == "2") {
        return 2;
    }
    LOG_WARNING(Common, "{}={} is not 0, 1 or 2 (or off/on): using the default", name, value);
    return default_mode;
}

} // namespace Common
