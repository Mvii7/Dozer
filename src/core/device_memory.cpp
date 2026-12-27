// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#ifdef _WIN32
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <new>

#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/thread.h"
#endif

#include "core/device_memory.h"
#include "hle/kernel/board/nintendo/nx/k_system_control.h"

namespace Core {

#ifdef HAS_NCE
constexpr size_t VirtualReserveSize = 1ULL << 38;
#else
constexpr size_t VirtualReserveSize = 1ULL << 39;
#endif

DeviceMemory::DeviceMemory()
    : buffer{Kernel::Board::Nintendo::Nx::KSystemControl::Init::GetIntendedMemorySize(),
             VirtualReserveSize} {
#ifdef _WIN32
    StartZeroTrim();
#endif
}

DeviceMemory::~DeviceMemory() = default;

bool DeviceMemory::Discard(size_t keep) {
#ifdef _WIN32
    zero_trim_thread = {}; // stops and joins it: it reads the backing
#endif
    if (!buffer.Discard(keep)) {
        return false;
    }
#ifdef _WIN32
    StartZeroTrim();
#endif
    return true;
}

#ifdef _WIN32
void DeviceMemory::StartZeroTrim() {
    zero_trim_thread = std::jthread{[this](std::stop_token stop) { TrimZeroPages(stop); }};
}

// Windows can't punch holes in the guest memory section, so pages holding only zeros stay
// resident until they leave the working set. A pass runs every 5 s while they keep turning up,
// backing off to once a minute.
void DeviceMemory::TrimZeroPages(std::stop_token stop) {
    using namespace std::chrono_literals;
    Common::SetCurrentThreadName("ZeroTrim");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
    constexpr size_t Busy = size_t{64} << 20;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::chrono::seconds interval = 5s;
    while (true) {
        {
            std::unique_lock lock{mutex};
            wake.wait_for(lock, stop, interval, [] { return false; });
        }
        if (stop.stop_requested()) {
            return;
        }
        // A pass reads every resident page and evicts some the game touches again: only worth it
        // while RAM is short.
        if (!Common::IsHostLowOnMemory()) {
            interval = 30s;
            continue;
        }
        const auto start = std::chrono::steady_clock::now();
        std::pair<size_t, size_t> result;
        try {
            result = buffer.TrimZeroPages(stop);
        } catch (const std::bad_alloc&) {
            // A pass needs 32 MiB or more of scratch. Skip instead of terminating if commit is low.
            interval = std::chrono::seconds{60};
            LOG_WARNING(HW_Memory,
                        "Skipped trimming all-zero guest pages: out of commit memory");
            continue;
        }
        const auto [resident, trimmed] = result;
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - start)
                            .count();
        if (trimmed < Busy) {
            interval = (std::min)(interval * 2, std::chrono::seconds{60});
            continue;
        }
        interval = 5s;
        LOG_INFO(HW_Memory,
                 "Trimmed {} MiB of all-zero guest pages out of {} MiB resident in {} ms; the "
                 "kernel zero-filled {} MiB so far",
                 trimmed >> 20, resident >> 20, ms, Common::HostMemory::ZeroFilledBytes() >> 20);
    }
}
#endif

} // namespace Core
