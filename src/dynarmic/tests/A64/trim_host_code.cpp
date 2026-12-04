// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// trim_host_code: each program gives the same result with the option on, with it off, and
// single-stepped, on random inputs, with its memory accesses hitting fastmem or faulting.

#include <algorithm>
#include <array>
#include <cstring>
#include <random>

#include <catch2/catch_test_macros.hpp>

#ifdef _WIN32
#    include <windows.h>
#else
#    include <sys/mman.h>
#endif

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;

namespace {

// Guest [0, ArenaHalf) is backed by host memory; [ArenaHalf, 2 * ArenaHalf) faults and goes to
// the callbacks (A64TestEnv's memory).
constexpr u64 ArenaHalf = 1 << 20;

struct Arena {
    u8* base = nullptr;
    Arena() {
#ifdef _WIN32
        base = static_cast<u8*>(VirtualAlloc(nullptr, 2 * ArenaHalf, MEM_RESERVE, PAGE_NOACCESS));
        VirtualAlloc(base, ArenaHalf, MEM_COMMIT, PAGE_READWRITE);
#else
        base = static_cast<u8*>(mmap(nullptr, 2 * ArenaHalf, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        mprotect(base + ArenaHalf, ArenaHalf, PROT_NONE);
#endif
    }
    ~Arena() {
#ifdef _WIN32
        VirtualFree(base, 0, MEM_RELEASE);
#else
        munmap(base, 2 * ArenaHalf);
#endif
    }
};

class HaltOnSvcEnv final : public A64TestEnv {
public:
    A64::Jit* jit = nullptr;
    bool svc = false;
    void CallSVC(std::uint32_t) override {
        svc = true;
        jit->HaltExecution();
    }
};

// Assembled with llvm-mc; each program ends in SVC #0.
constexpr std::array<u32, 37> Code{
    // 0x00: flags across a store with an offset
    0x71000508,  // subs w8, w8, #1
    0xb9000808,  // str w8, [x0, #8]
    0x54000040,  // b.eq +8
    0xd2800021,  // mov x1, #1
    0xd4000001,  // svc #0
    // 0x14: flags across a load (unsigned higher)
    0x7100143f,  // cmp w1, #5
    0xf9400002,  // ldr x2, [x0]
    0x54000048,  // b.hi +8
    0xd28000e3,  // mov x3, #7
    0xd4000001,  // svc #0
    // 0x28: flags across a byte store, signed condition
    0xeb05009f,  // cmp x4, x5
    0x39000006,  // strb w6, [x0]
    0x5400004b,  // b.lt +8
    0xd2800123,  // mov x3, #9
    0xd4000001,  // svc #0
    // 0x3c: CCMP, then B.cond on its NZCV
    0x7100283f,  // cmp w1, #10
    0x7a439042,  // ccmp w2, w3, #2, ls
    0x54000043,  // b.lo +8
    0xd2800163,  // mov x3, #11
    0xd4000001,  // svc #0
    // 0x50: elements of vector registers, one read after the register is written
    0x1e260020,  // fmov w0, s1
    0x4e183c25,  // mov x5, v1.d[1]
    0x1e270061,  // fmov s1, w3
    0x1e260022,  // fmov w2, s1
    0x0e1c3c46,  // mov w6, v2.s[3]
    0xd4000001,  // svc #0
    // 0x68: 32-bit results used as 64-bit values
    0x12009c62,  // and w2, w3, #0xff00ff
    0x4a050084,  // eor w4, w4, w5
    0x2a0700c6,  // orr w6, w6, w7
    0x1b097d08,  // mul w8, w8, w9
    0x3940000a,  // ldrb w10, [x0]
    0x53001d4b,  // uxtb w11, w10
    0x7940040c,  // ldrh w12, [x0, #2]
    0x53003d8d,  // uxth w13, w12
    0x8b04004e,  // add x14, x2, x4
    0x8b0800cf,  // add x15, x6, x8
    0xd4000001,  // svc #0
};
constexpr std::array<u64, 6> Starts{0x00, 0x14, 0x28, 0x3c, 0x50, 0x68};

struct State {
    std::array<u64, 31> regs;
    std::array<Vector, 32> vecs;
    u32 nzcv;
    std::vector<u8> memory;
    std::vector<std::pair<u64, u8>> callback_memory;

    bool operator==(const State&) const = default;
};

enum class Mode { Off, On, Step };

State Run(Mode mode, u64 start, const std::array<u64, 31>& regs, const std::array<Vector, 32>& vecs, u32 nzcv,
          const std::vector<u8>& memory) {
    Arena arena;
    std::memcpy(arena.base, memory.data(), memory.size());

    HaltOnSvcEnv env;
    env.code_mem.assign(Code.begin(), Code.end());
    A64::UserConfig config{};
    config.callbacks = &env;
    config.fastmem_pointer = reinterpret_cast<std::uintptr_t>(arena.base);
    config.fastmem_address_space_bits = 64;
    config.silently_mirror_fastmem = false;
    config.enable_cycle_counting = false;
    config.reuse_host_flags = true;
    config.elide_redundant_zext = true;
    config.fold_address_offsets = true;
    config.omit_block_frame = true;
    config.trim_host_code = mode == Mode::On;
    A64::Jit jit{config};
    env.jit = &jit;
    jit.SetRegisters(regs);
    jit.SetVectors(vecs);
    jit.SetPstate(nzcv);
    jit.SetSP(0x8000);
    jit.SetPC(start);
    if (mode == Mode::Step) {
        while (!env.svc) {
            jit.Step();
        }
    } else {
        jit.Run();
    }

    State state{jit.GetRegisters(), jit.GetVectors(), jit.GetPstate() & 0xF0000000, std::vector<u8>(arena.base, arena.base + memory.size()), {}};
    for (const auto& [address, value] : env.modified_memory) {
        state.callback_memory.emplace_back(address, value);
    }
    std::sort(state.callback_memory.begin(), state.callback_memory.end());
    return state;
}

void Compare(bool faults) {
    std::mt19937_64 rng{faults ? 0x7220u : 0x7219u};
    std::vector<u8> memory(0x10000);
    for (int i = 0; i < 60; ++i) {
        for (auto& byte : memory) {
            byte = static_cast<u8>(rng());
        }
        std::array<u64, 31> regs;
        for (auto& reg : regs) {
            // Small values make the compares go either way.
            reg = rng() % 4 == 0 ? rng() % 16 : rng();
        }
        // x0 is the address: in backed memory, or in the half that faults.
        regs[0] = (faults ? ArenaHalf + 0x1000 : 0x1000) + (rng() % 0x100) * 8;
        std::array<Vector, 32> vecs;
        for (auto& vec : vecs) {
            vec = {rng(), rng()};
        }
        const u32 nzcv = static_cast<u32>(rng()) & 0xF0000000;
        for (const u64 start : Starts) {
            const State step = Run(Mode::Step, start, regs, vecs, nzcv, memory);
            const State off = Run(Mode::Off, start, regs, vecs, nzcv, memory);
            const State on = Run(Mode::On, start, regs, vecs, nzcv, memory);
            INFO("run " << i << ", program at " << start);
            REQUIRE(off == step);
            REQUIRE(on == step);
        }
    }
}

}  // namespace

TEST_CASE("A64: trim_host_code gives the same results", "[a64][trim_host_code]") {
    Compare(false);
}

// The memory accesses fault, so the fallbacks run. Hidden: run it on its own
// (dynarmic_tests "[trim_host_code_faults]"). Catch2 handles each test case's crash signals
// first, so a fault reaches dynarmic's handler only if no JIT was created before this test.
TEST_CASE("A64: trim_host_code gives the same results on faulting accesses", "[.][trim_host_code_faults]") {
    Compare(true);
}
