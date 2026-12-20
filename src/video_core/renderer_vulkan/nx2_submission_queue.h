// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace Vulkan {

// One recorder publishes completed command buffers and presentation events in order.
// Keep the executing slot occupied until its callback has returned.
class SubmissionQueue {
public:
    explicit SubmissionQueue(void (*setup)() = nullptr)
        : worker{[this, setup] {
              if (setup) {
                  setup();
              }
              Run();
          }} {}

    ~SubmissionQueue() {
        {
            std::scoped_lock lock{mutex};
            closing = true;
        }
        ready.notify_one();
        worker.join();
    }

    struct FullWaits {
        std::uint64_t count{};
        std::uint64_t ns{};
    };

    std::size_t Push(std::function<void()> task, FullWaits* waits = nullptr) {
        std::unique_lock lock{mutex};
        if (count == tasks.size()) {
            using Clock = std::chrono::steady_clock;
            const auto start = waits ? Clock::now() : Clock::time_point{};
            progress.wait(lock, [this] { return count < tasks.size(); });
            if (waits) {
                ++waits->count;
                waits->ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now() - start).count();
            }
        }
        tasks[(head + count) % tasks.size()] = std::move(task);
        const auto depth = ++count;
        lock.unlock();
        if (depth == 1) {
            ready.notify_one();
        }
        return depth;
    }

    void Drain() {
        std::unique_lock lock{mutex};
        progress.wait(lock, [this] { return count == 0; });
    }

private:
    void Run() {
        std::unique_lock lock{mutex};
        for (;;) {
            ready.wait(lock, [this] { return count != 0 || closing; });
            if (count == 0) {
                return;
            }
            lock.unlock();
            tasks[head]();
            tasks[head] = {};
            lock.lock();
            head = (head + 1) % tasks.size();
            if (count-- == tasks.size() || count == 0) {
                progress.notify_all();
            }
        }
    }

    std::array<std::function<void()>, 32> tasks;
    std::mutex mutex;
    std::condition_variable ready;
    std::condition_variable progress;
    std::size_t head{};
    std::size_t count{};
    bool closing{};
    std::thread worker;
};

} // namespace Vulkan
