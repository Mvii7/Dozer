// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdint>
#include <thread>

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace Common {

/// A recursive mutex that spins briefly before sleeping. The GPU caches' locks are taken tens of
/// thousands of times a second by the GPU thread, the fencing thread and CPU write traps, and
/// held for microseconds: std::recursive_mutex put a waiting thread to sleep at once, and its
/// wake-up took longer than the critical section (title 1's GPU thread spent ~8% asleep there).
class alignas(64) SpinRecursiveMutex {
public:
    void lock() {
        const std::thread::id self = std::this_thread::get_id();
        if (owner.load(std::memory_order_relaxed) == self) {
            ++depth;
            return;
        }
        std::uint32_t expected = 0;
        if (!state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
            LockContended();
        }
        owner.store(self, std::memory_order_relaxed);
        depth = 1;
    }

    bool try_lock() {
        const std::thread::id self = std::this_thread::get_id();
        if (owner.load(std::memory_order_relaxed) == self) {
            ++depth;
            return true;
        }
        std::uint32_t expected = 0;
        if (!state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
            return false;
        }
        owner.store(self, std::memory_order_relaxed);
        depth = 1;
        return true;
    }

    /// Whether the calling thread holds the lock (diagnostics).
    [[nodiscard]] bool HeldByCurrentThread() const {
        return owner.load(std::memory_order_relaxed) == std::this_thread::get_id();
    }

    void unlock() {
        if (--depth != 0) {
            return;
        }
        owner.store(std::thread::id{}, std::memory_order_relaxed);
        if (state.fetch_sub(1u, std::memory_order_release) != 1u) {
            WakeWaiter();
        }
    }

private:
    // About 10 microseconds of spinning before sleeping.
    static constexpr int SpinCount = 1024;

    static void Pause() {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield");
#endif
    }

#if defined(_MSC_VER)
    __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    void WakeWaiter() {
        state.notify_one();
    }

#if defined(_MSC_VER)
    __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    void LockContended() {
        for (int spin = 0; spin < SpinCount; ++spin) {
            std::uint32_t cur = state.load(std::memory_order_relaxed);
            if ((cur & 1u) == 0 && (cur == 0 || spin >= SpinCount / 2) &&
                state.compare_exchange_weak(cur, cur | 1u, std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
                return;
            }
            Pause();
        }
        std::uint32_t cur = state.fetch_add(2u, std::memory_order_relaxed) + 2u;
        for (;;) {
            if ((cur & 1u) == 0) {
                if (state.compare_exchange_weak(cur, (cur - 2u) | 1u, std::memory_order_acquire,
                                                std::memory_order_relaxed)) {
                    return;
                }
                continue;
            }
            state.wait(cur, std::memory_order_relaxed);
            cur = state.load(std::memory_order_relaxed);
        }
    }

    std::atomic<std::uint32_t> state{0}; ///< Bit 0: locked; bits 1..31: sleeping waiters
    std::atomic<std::thread::id> owner{};
    std::uint32_t depth{}; ///< Recursion depth, touched only by the owner
};

} // namespace Common
