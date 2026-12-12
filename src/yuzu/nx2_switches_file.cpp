// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "yuzu/nx2_switches_file.h"

#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

// The NX2 switches are read from the environment (EDEN_NX2_*), which a GUI launch has no way to
// set. nx2_switches.txt holds "NAME=VALUE" lines, one per line, '#' comments. A variable already
// in the real environment always wins, so a launcher script can still override one run; between
// files the later one wins, so the copy next to the executable (shipped with the build) can be
// overridden by %APPDATA%\eden\nx2_switches.txt without editing the one that gets replaced.
//
// Loaded before static initialization: several switches are read into globals initialized before
// main (EDEN_NX2_ALIAS_LAZY, SSBO_MEMO, SYNC_SKIP and others), which a load from main never
// reached. This file's initializers run first (init_seg(lib) on MSVC, init_priority elsewhere)
// and use nothing else's.

namespace {

std::vector<std::string>& SetNames() {
    static std::vector<std::string> names;
    return names;
}

void ParseSwitchFile(const std::filesystem::path& path,
                     std::vector<std::pair<std::string, std::string>>& entries) {
    std::ifstream file{path};
    if (!file) {
        return;
    }
    std::string line;
    while (std::getline(file, line)) {
        line.erase(0, line.find_first_not_of(" \t\r\""));
        line.erase(line.find_last_not_of(" \t\r\"") + 1);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const auto eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        std::string name = line.substr(0, eq);
        std::string value = line.substr(eq + 1);
        name.erase(name.find_last_not_of(" \t") + 1);
        value.erase(0, value.find_first_not_of(" \t"));
        if (!name.empty()) {
            entries.emplace_back(std::move(name), std::move(value));
        }
    }
}

std::filesystem::path ExecutableDirectory() {
    std::error_code ec;
#ifdef _WIN32
    std::wstring buffer(32768, L'\0');
    const DWORD length =
        GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size()) {
        return {};
    }
    buffer.resize(length);
    return std::filesystem::path{buffer}.parent_path();
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string buffer(size, '\0');
    if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
        return {};
    }
    const auto path = std::filesystem::canonical(buffer.c_str(), ec);
    return ec ? std::filesystem::path{} : path.parent_path();
#else
    const auto path = std::filesystem::read_symlink("/proc/self/exe", ec);
    return ec ? std::filesystem::path{} : path.parent_path();
#endif
}

void LoadNx2Switches() {
    std::vector<std::pair<std::string, std::string>> entries;
    if (const std::filesystem::path directory = ExecutableDirectory(); !directory.empty()) {
        ParseSwitchFile(directory / "nx2_switches.txt", entries);
    }
    if (const char* appdata = std::getenv("APPDATA")) {
        ParseSwitchFile(std::filesystem::path{appdata} / "eden" / "nx2_switches.txt", entries);
    } else if (const char* home = std::getenv("HOME")) {
        ParseSwitchFile(std::filesystem::path{home} / ".config" / "eden" / "nx2_switches.txt",
                        entries);
    }
    // The real environment is checked once: between files the later entry wins.
    std::vector<std::string> outside;
    for (const auto& [name, value] : entries) {
        if (std::getenv(name.c_str()) != nullptr) {
            outside.push_back(name);
        }
    }
    for (const auto& [name, value] : entries) {
        if (std::find(outside.begin(), outside.end(), name) != outside.end()) {
            continue;
        }
#ifdef _WIN32
        _putenv_s(name.c_str(), value.c_str());
#else
        setenv(name.c_str(), value.c_str(), 1);
#endif
        SetNames().push_back(name);
    }
}

struct EarlySwitches {
    EarlySwitches() {
        LoadNx2Switches();
    }
};

} // namespace

const std::vector<std::string>& Nx2SwitchesFromFile() {
    return SetNames();
}

#ifdef _MSC_VER
#pragma warning(disable : 4073) // initializers put in library initialization area
#pragma init_seg(lib)
EarlySwitches g_nx2_early_switches;
#else
// ELF sorts the priority across objects. Mach-O does not: initializers run in link order, which
// works because yuzu's objects are linked ahead of the core and video_core archives.
__attribute__((init_priority(101))) EarlySwitches g_nx2_early_switches;
#endif
