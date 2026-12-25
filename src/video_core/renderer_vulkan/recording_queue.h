// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

namespace Vulkan {

// One producer, one recorder. The front stays queued throughout execution, so a
// drain also covers the chunk currently being recorded.
template <typename Chunk>
class RecordingQueue {
public:
    bool Dispatch(std::unique_ptr<Chunk>& chunk, bool urgent, std::size_t lazy_depth) {
        bool wake;
        {
            std::scoped_lock lock{mutex};
            pending.push(std::move(chunk));
            wake = sleeping && (urgent || pending.size() >= lazy_depth);
            if (!reserve.empty()) {
                chunk = std::move(reserve.back());
                reserve.pop_back();
            }
        }
        if (wake) {
            ready.notify_one();
        }
        if (!chunk) {
            chunk = std::make_unique<Chunk>();
        }
        return wake;
    }

    // Calling Next retires the previous chunk. Only the recorder calls this.
    Chunk* Next(const std::stop_token& stop, std::size_t& depth) {
        std::unique_lock lock{mutex};
        if (recording) {
            reserve.push_back(std::move(pending.front()));
            pending.pop();
            recording = false;
            if (pending.empty() && drains != 0) {
                idle.notify_all();
            }
        }
        if (pending.empty()) {
            sleeping = true;
            ready.wait(lock, stop, [this] { return !pending.empty(); });
            sleeping = false;
        }
        if (stop.stop_requested()) {
            return nullptr;
        }
        recording = true;
        depth = pending.size();
        return pending.front().get();
    }

    void Drain() {
        std::unique_lock lock{mutex};
        if (pending.empty()) {
            return;
        }
        if (sleeping) {
            ready.notify_one();
        }
        ++drains;
        idle.wait(lock, [this] { return pending.empty(); });
        --drains;
    }

private:
    std::mutex mutex;
    std::condition_variable_any ready;
    std::condition_variable idle;
    std::queue<std::unique_ptr<Chunk>> pending;
    std::vector<std::unique_ptr<Chunk>> reserve;
    std::size_t drains{};
    bool sleeping{};
    bool recording{};
};

} // namespace Vulkan
