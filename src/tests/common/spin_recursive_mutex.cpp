// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "common/spin_recursive_mutex.h"

TEST_CASE("SpinRecursiveMutex[RecursiveAndTryLock]", "[common]") {
    Common::SpinRecursiveMutex mtx;

    REQUIRE_FALSE(mtx.HeldByCurrentThread());
    mtx.lock();
    REQUIRE(mtx.HeldByCurrentThread());
    REQUIRE(mtx.try_lock());
    mtx.lock();
    REQUIRE(mtx.HeldByCurrentThread());

    bool other_acquired = true;
    std::thread other([&] {
        other_acquired = mtx.try_lock();
        if (other_acquired) {
            mtx.unlock();
        }
    });
    other.join();
    REQUIRE_FALSE(other_acquired);

    mtx.unlock();
    REQUIRE(mtx.HeldByCurrentThread());
    mtx.unlock();
    REQUIRE(mtx.HeldByCurrentThread());
    mtx.unlock();
    REQUIRE_FALSE(mtx.HeldByCurrentThread());

    std::thread after([&] {
        other_acquired = mtx.try_lock();
        if (other_acquired) {
            mtx.unlock();
        }
    });
    after.join();
    REQUIRE(other_acquired);
}

TEST_CASE("SpinRecursiveMutex[ContendedSleepWake]", "[common]") {
    Common::SpinRecursiveMutex mtx;
    std::atomic<int> active_holders{0};
    std::atomic<bool> overlap_detected{false};
    std::uint64_t counter = 0;

    constexpr int NumThreads = 4;
    constexpr int Iterations = 200;

    std::vector<std::thread> threads;
    threads.reserve(NumThreads);
    for (int t = 0; t < NumThreads; ++t) {
        threads.emplace_back([&, t] {
            for (int i = 0; i < Iterations; ++i) {
                std::scoped_lock lk{mtx};
                if (active_holders.fetch_add(1, std::memory_order_relaxed) != 0) {
                    overlap_detected.store(true, std::memory_order_relaxed);
                }
                ++counter;
                // Hold past the spin budget periodically so waiters exercise wait/notify_one.
                if ((i + t) % 25 == 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds{50});
                }
                active_holders.fetch_sub(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }

    REQUIRE_FALSE(overlap_detected.load());
    REQUIRE(counter == static_cast<std::uint64_t>(NumThreads * Iterations));
    REQUIRE_FALSE(mtx.HeldByCurrentThread());
}
