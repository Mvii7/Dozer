// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <condition_variable>
#include <mutex>
#include <stop_token>

#include "common/common_types.h"

namespace VideoCommon::GPUThread {

// The queue producer can be waiting for space. Completing an earlier blocking command
// must never need the producer lock. Commands retire in FIFO order.
class CommandCompletion {
public:
    void Signal(u64 fence) {
        {
            std::scoped_lock lock{mutex};
            completed = fence;
        }
        cv.notify_all();
    }

    bool Wait(u64 fence, std::stop_token stop) {
        std::unique_lock lock{mutex};
        return cv.wait(lock, stop, [this, fence] { return completed >= fence; });
    }

private:
    std::mutex mutex;
    std::condition_variable_any cv;
    u64 completed{};
};

} // namespace VideoCommon::GPUThread
