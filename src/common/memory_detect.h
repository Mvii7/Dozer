// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "common/common_types.h"

namespace Common {

struct MemoryInfo {
    u64 TotalPhysicalMemory{};
    u64 TotalSwapMemory{};
};

/**
 * Gets the memory info of the host system
 * @return Reference to a MemoryInfo struct with the physical and swap memory sizes in bytes
 */
[[nodiscard]] const MemoryInfo& GetMemInfo();

/// Memory the emulator process and the host hold right now, in bytes. A field the host does not
/// report is zero.
struct ProcessMemoryUsage {
    u64 working_set{};  ///< RAM the process has resident
    u64 private_bytes{}; ///< Memory only this process holds (heap, driver, not shared sections)
    u64 available_physical{};
    u64 system_commit{};
    u64 system_commit_limit{};
};

[[nodiscard]] ProcessMemoryUsage GetProcessMemoryUsage();

/// Starts a thread that logs the process's memory once every few seconds, and every second while
/// it grows by 128 MiB or more. A host that runs out of RAM stops the emulator without an error,
/// so this shows what grew and when. Starting it again does nothing. Debug: only with
/// EDEN_NX2_MEMORY_WATCH=1.
void StartMemoryWatch();

} // namespace Common
