// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Runs the same AArch64 programs (kernels.c) on dynarmic, configured as ArmDynarmic64 does, and on
// ScarletNX, driven as Eglantine's ArmScarletNx64 drives it. See .github/workflows/jit-bench.yml.
// Usage: jit_bench guest.bin guest.sym

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include <sys/mman.h>

extern "C" {
#include <scarletnx/snx_recompiler.h>
}
#ifndef BENCH_NO_DYNARMIC
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"
#endif

using std::uint32_t;
using std::uint64_t;
using std::uint8_t;

#define KERNELS(X)                                                                                 \
    X(k_int) X(k_branch) X(k_list) X(k_call) X(k_vcall) X(k_sfloat) X(k_matneon) X(k_matscalar)    \
    X(k_copy) X(k_voxel) X(k_lse) X(k_excl) X(k_many)
#define DECLARE(name) uint64_t name(uint64_t, void*);
extern "C" {
KERNELS(DECLARE)
}

namespace {

constexpr uint64_t Base = 0x400000;
constexpr uint64_t Scratch = 0x2000000;
constexpr uint64_t StackTop = 0x3000000;
constexpr uint64_t Stop = 0x3800000;

using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point from) {
    return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}

uint8_t* arena;
std::vector<uint8_t> text;

struct Engine {
    virtual ~Engine() = default;
    virtual uint64_t Run(uint64_t entry, uint64_t count) = 0;
};

class ScarletNx final : public Engine {
public:
    /// `shared`: one dispatch table for all modules, which Eglantine's adapter uses with NVN HLE only.
    explicit ScarletNx(bool shared) {
        if (shared) {
            slots.resize(text.size() / 4);
        }
        recompiler = snx_recompiler_new(SNX_RECOMPILER_FLAG_NATIVE);
        snx_recompiler_set_unit_cache(recompiler, 0);
        snx_recompiler_set_jobs(recompiler, 2);
        snx_recompiler_set_hook_direct_calls(recompiler, 1);
        snx_recompiler_set_local_links(recompiler, 1);
        snx_recompiler_set_a64_target(recompiler, SNX_RECOMPILER_A64_MAX);
        snx_recompiler_set_inprocess_delta_loader(recompiler, 1);
        snx_recompiler_set_prune_rtlib(recompiler, 1);
        snx_runtime_defaults(&rt);
        rt.svc = [](CPU*, uint32_t) {};
        rt.undef = [](CPU*, uint64_t pc, uint32_t word) {
            std::printf("undefined %08x at %lx\n", word, pc);
            std::exit(1);
        };
        rt.brk = rt.undef;
        rt.miss = &Miss;
    }
    ~ScarletNx() override {
        for (auto* module : modules) {
            snx_recompiled_free(module);
        }
        snx_recompiler_free(recompiler);
    }
    uint64_t Run(uint64_t entry, uint64_t count) override {
        cpu = {};
        cpu.mem = arena;
        cpu.rt = &rt;
        cpu.thread = this;
        cpu.x[0] = count;
        cpu.x[1] = Scratch;
        cpu.x[30] = Stop;
        cpu.x[31] = StackTop;
        cpu.pc = entry;
        while (cpu.pc != Stop) {
            const Entry found = Find(cpu.pc);
            Bind(found.module, &cpu);
            found.function(&cpu, cpu.pc);
        }
        return cpu.x[0];
    }

private:
    struct Entry {
        snx_recompiled* module;
        GuestFn function;
    };
    Entry Find(uint64_t pc) {
        Entry& hit = cache[pc / 4 % cache_size];
        if (tags[pc / 4 % cache_size] == pc) {
            return hit;
        }
        Entry found{};
        for (auto* module : modules) {
            if (const auto function = snx_recompiled_function(module, pc)) {
                found = {module, function};
                break;
            }
        }
        if (!found.function) {
            const snx_code_range range{Base, text.data(), text.size()};
            auto* const module = snx_recompile_from(recompiler, &range, 1, &pc, 1, 2048, nullptr, nullptr);
            if (!module) {
                std::printf("compile failed at %lx: %s\n", pc, snx_recompiler_error(recompiler));
                std::exit(1);
            }
            modules.push_back(module);
            size_t entries{};
            const uint64_t* const pcs = snx_recompiled_entries(module, &entries);
            for (size_t i = 0; i < entries && !slots.empty(); ++i) {
                if (auto& slot = slots[(pcs[i] - Base) / 4]; !slot) {
                    slot = snx_recompiled_function(module, pcs[i]);
                }
            }
            found = {module, snx_recompiled_function(module, pc)};
        }
        tags[pc / 4 % cache_size] = pc;
        return hit = found;
    }
    void Bind(snx_recompiled* module, CPU* target) {
        if (slots.empty()) {
            snx_recompiled_bind(module, target);
            return;
        }
        target->disp = slots.data();
        target->code_lo = Base;
        target->code_hi = Base + text.size();
    }
    static void Miss(CPU* cpu, uint64_t pc) {
        if (pc == Stop) {
            cpu->pc = pc;
            return;
        }
        auto& self = *static_cast<ScarletNx*>(cpu->thread);
        const Entry found = self.Find(pc);
        self.Bind(found.module, cpu);
        [[clang::musttail]] return found.function(cpu, pc);
    }

    static constexpr size_t cache_size = 256; // the adapter's per-core dispatch cache
    std::array<Entry, cache_size> cache{};
    std::array<uint64_t, cache_size> tags{};
    std::vector<GuestFn> slots;
    snx_recompiler* recompiler;
    std::vector<snx_recompiled*> modules;
    RtAPI rt{};
    CPU cpu{};
};

#ifndef BENCH_NO_DYNARMIC
class Dynarmic64 final : public Engine, Dynarmic::A64::UserCallbacks {
public:
    /// `unsafe`: Dozer's default CPU accuracy (Auto). Otherwise Accurate, as exact as ScarletNX.
    /// `check_flags`, `xmm_scalars`: EDEN_NX2_JIT_CHECK_FLAGS=1, EDEN_NX2_JIT_XMM_SCALARS=1.
    explicit Dynarmic64(bool unsafe, bool check_flags = false, bool xmm_scalars = false) {
        using Dynarmic::OptimizationFlag;
        constexpr size_t PageEntries = size_t{1} << (39 - 12);
        page_table = static_cast<void**>(mmap(nullptr, PageEntries * 8, PROT_READ | PROT_WRITE,
                                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
        Dynarmic::A64::UserConfig config{};
        config.callbacks = this;
        config.global_monitor = &monitor;
        config.tpidr_el0 = &tpidr;
        config.tpidrro_el0 = &tpidr;
        config.page_table = page_table;
        config.page_table_address_space_bits = 39;
        config.page_table_pointer_mask = ~uint64_t{0};
        config.silently_mirror_page_table = false;
        config.absolute_offset_page_table = true;
        config.detect_misaligned_access_via_page_table = 16 | 32 | 64 | 128;
        config.only_detect_misalignment_via_page_table_on_page_boundary = true;
        config.fastmem_pointer = reinterpret_cast<uintptr_t>(arena);
        config.fastmem_address_space_bits = 39;
        config.silently_mirror_fastmem = false;
        config.fastmem_exclusive_access = true;
        config.define_unpredictable_behaviour = true;
        config.wall_clock_cntpct = true;
        config.enable_cycle_counting = false;
        if (unsafe) {
            config.unsafe_optimizations = true;
            config.optimizations |= OptimizationFlag::Unsafe_UnfuseFMA;
            config.optimizations |= OptimizationFlag::Unsafe_IgnoreGlobalMonitor;
            config.fastmem_address_space_bits = 64;
        }
        config.fastmem_read_faults_transient = true;
        config.spill_to_free_gpr = true;
        config.scratch_copy_to_free_reg = true;
        config.elide_redundant_zext = true;
        config.fold_address_offsets = true;
        config.omit_block_frame = true;
        config.fast_dispatch_table_bits = 16;
        config.fast_dispatch_set_associative = true;
        config.rsb_size = 32;
        config.compact_block_exits = true;
        config.far_code = true;
        config.reuse_host_flags = true;
        config.halt_check_on_back_edges = true;
        config.host_call_return = true;
        config.scalar_vector_forwarding = true;
        config.check_bit_host_flags = check_flags;
        config.scalars_in_xmm = xmm_scalars;
        config.shared_code_cache = Dynarmic::A64::MakeSharedCodeCache();
        config.code_cache_size = 1024 * 1024 * 1024;
        jit.emplace(config);
    }
    ~Dynarmic64() override {
        jit.reset();
        munmap(page_table, (size_t{1} << (39 - 12)) * 8);
    }
    uint64_t Run(uint64_t entry, uint64_t count) override {
        jit->SetRegisters({count, Scratch});
        jit->SetRegister(30, Stop);
        jit->SetSP(StackTop);
        jit->SetPC(entry);
        stopped = false;
        while (!stopped) {
            jit->Run();
        }
        return jit->GetRegister(0);
    }
    uint64_t callbacks = 0; ///< Accesses that missed fastmem: should stay 0

private:
    std::optional<uint32_t> MemoryReadCode(uint64_t address) override {
        uint32_t word = 0xD4000001; // svc #0
        if (address - Base < text.size()) {
            std::memcpy(&word, text.data() + (address - Base), 4);
        }
        return word;
    }
    uint64_t MemoryRead(uint64_t address, size_t size) override {
        ++callbacks;
        uint64_t value = 0;
        std::memcpy(&value, arena + address, size);
        return value;
    }
    Dynarmic::A64::Vector MemoryRead128(uint64_t address) override {
        return {MemoryRead(address, 8), MemoryRead(address + 8, 8)};
    }
    void MemoryWrite(uint64_t address, uint64_t value, size_t size) override {
        ++callbacks;
        std::memcpy(arena + address, &value, size);
    }
    void MemoryWrite128(uint64_t address, Dynarmic::A64::Vector value) override {
        MemoryWrite(address, value[0], 8);
        MemoryWrite(address + 8, value[1], 8);
    }
    bool MemoryWriteExclusive32(uint64_t address, uint32_t value, uint32_t expected) override {
        ++callbacks;
        return __atomic_compare_exchange_n(reinterpret_cast<uint32_t*>(arena + address), &expected,
                                           value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    }
    bool MemoryWriteExclusive64(uint64_t address, uint64_t value, uint64_t expected) override {
        ++callbacks;
        return __atomic_compare_exchange_n(reinterpret_cast<uint64_t*>(arena + address), &expected,
                                           value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    }
    void CallSVC(uint32_t) override {
        stopped = true;
        jit->HaltExecution();
    }
    void ExceptionRaised(uint64_t pc, Dynarmic::A64::Exception exception) override {
        std::printf("exception %d at %lx\n", static_cast<int>(exception), pc);
        std::exit(1);
    }
    void AddTicks(uint64_t) override {}
    uint64_t GetTicksRemaining() override { return 1'000'000; }
    uint64_t GetCNTPCT() override { return 0; }

    Dynarmic::ExclusiveMonitor monitor{1};
    void** page_table;
    uint64_t tpidr = 0;
    bool stopped = false;
    std::optional<Dynarmic::A64::Jit> jit;
};
#endif

struct Native final : Engine {
    uint64_t Run(uint64_t, uint64_t count) override { return function(count, arena + Scratch); }
    uint64_t (*function)(uint64_t, void*) = nullptr;
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        return 2;
    }
    std::ifstream bin(argv[1], std::ios::binary);
    text.assign(std::istreambuf_iterator<char>(bin), {});
    std::map<std::string, uint64_t> symbols;
    std::ifstream sym(argv[2]);
    for (std::string name, address; sym >> name >> address;) {
        symbols[name] = std::stoull(address, nullptr, 16);
    }
    arena = static_cast<uint8_t*>(mmap(nullptr, size_t{1} << 39, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    if (arena == MAP_FAILED || text.empty()) {
        std::perror("setup");
        return 1;
    }
    std::memcpy(arena + Base, text.data(), text.size());

    using Make = std::function<std::unique_ptr<Engine>()>;
    const std::vector<std::pair<const char*, Make>> engines{
#ifndef BENCH_NO_DYNARMIC
        {"dynarmic (Dozer default)", [] { return std::make_unique<Dynarmic64>(true); }},
        {"the same again (noise)", [] { return std::make_unique<Dynarmic64>(true); }},
        {"check flags", [] { return std::make_unique<Dynarmic64>(true, true, false); }},
        {"xmm scalars", [] { return std::make_unique<Dynarmic64>(true, false, true); }},
        {"both", [] { return std::make_unique<Dynarmic64>(true, true, true); }},
        {"dynarmic (Accurate)", [] { return std::make_unique<Dynarmic64>(false); }},
#endif
        {"scarletnx (as Eglantine)", [] { return std::make_unique<ScarletNx>(false); }},
        {"scarletnx (shared table)", [] { return std::make_unique<ScarletNx>(true); }},
    };
    const std::vector<std::pair<const char*, uint64_t (*)(uint64_t, void*)>> kernels{
#define ROW(name) {#name, &name},
        KERNELS(ROW)
    };

    std::printf("| kernel (ns per pass) | native |");
    for (const auto& [name, _] : engines) {
        std::printf(" %s |", name);
    }
    std::printf(" shared-table scarletnx speed vs each |\n|---|---|");
    for (size_t i = 0; i <= engines.size(); ++i) {
        std::printf("---|");
    }
    std::printf("\n");
    for (const auto& [name, function] : kernels) {
        const uint64_t entry = symbols.at(name);
        Native native;
        native.function = function;
        uint64_t count = 64;
        for (;; count *= 2) {
            const auto start = Clock::now();
            native.Run(0, count);
            if (Ms(start) > 10) {
                break;
            }
        }
        std::vector<std::unique_ptr<Engine>> live;
        for (const auto& [_, make] : engines) {
            live.push_back(make());
            live.back()->Run(entry, 512); // compile
        }
        // Interleaved, best of 9: noise on the machine then hits every engine alike.
        std::vector<double> best(engines.size() + 1, 1e30);
        std::vector<uint64_t> result(engines.size() + 1);
        for (int round = 0; round < 9; ++round) {
            for (size_t i = 0; i <= engines.size(); ++i) {
                Engine& engine = i == 0 ? native : *live[i - 1];
                const auto start = Clock::now();
                result[i] = engine.Run(entry, count);
                best[i] = std::min(best[i], Ms(start) * 1e6 / static_cast<double>(count));
            }
        }
        std::printf("| %s |", name);
        for (size_t i = 0; i < best.size(); ++i) {
            // k_vcall and floats may differ from native: pointers differ, and Auto unfuses FMAs.
            std::printf(" %.2f%s |", best[i], result[i] == result.back() ? "" : "*");
        }
        for (size_t i = 1; i + 2 < best.size(); ++i) {
            std::printf("%s %.2fx", i > 1 ? " /" : "", best[i] / best.back());
        }
        std::printf(" |\n");
        std::fflush(stdout);
    }

    std::printf("\n* the result differs from scarletnx's.\n\nCold start, one pass over 256 new functions:\n");
    for (const auto& [name, make] : engines) {
        double best = 1e30;
        for (int round = 0; round < 5; ++round) {
            const auto engine = make();
            const auto start = Clock::now();
            engine->Run(symbols.at("k_many"), 256);
            best = std::min(best, Ms(start));
        }
        std::printf("- %s: %.2f ms\n", name, best);
    }
}
