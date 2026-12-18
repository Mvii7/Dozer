// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// Instruction semantics adapted from Mesa mme_tu104_sim.c and mme_tu104.c:
// Copyright © 2022 Collabora Ltd. SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "video_core/macro_turing.h"

// Tagged macro evaluation adapted from zortos293/Lichii 47594908efab
// (Nx2ListIndirect, jpkto and Zortos). Tags never enter the real macro engine.
namespace Tegra::ResidentGrid {

/// What a tagged dry run wrote, in order: emits (method, value) and data RAM stores (word,
/// value), `tagged` where the value is a list word moved there unchanged.
struct TaggedWrite {
    u32 address;
    u32 value;
    bool tagged;
};

struct TaggedRun {
    enum class Outcome {
        Done,    ///< Ran to its end: emits and data_ram are what Execute does
        Escaped, ///< A tagged value reached something other than a move, a store or an emit
        Failed,  ///< The call fails (as Execute fails it): run it the old way
    };
    Outcome status{Outcome::Failed};
    std::string_view why;
    std::vector<TaggedWrite> emits;
    std::vector<TaggedWrite> data_ram;
    size_t consumed{};

    void Clear() noexcept {
        status = Outcome::Failed;
        why = {};
        emits.clear();
        data_ram.clear();
        consumed = 0;
    }
};

/// A dry run of a macro call, as TuringMacroInterpreter::Execute runs it, that follows the list
/// words through it: `params` (the load FIFO) with `params_tagged`, the data RAM words as
/// `read_data_ram(word)` returns them (value, tagged; word < 0xc00), the registers as
/// `read_register(address)` (value, tagged; as the engine's read callback). The call's own
/// stores and emits are kept in `run` and read back from there, as Execute's go to the data RAM
/// and, through the engine, to its registers. Nothing outside `run` changes.
///
/// A tagged value stays tagged through a move: an ALU operation whose other operand is the
/// identity of the operation and not tagged itself (x + 0, x - 0, x | 0, x ^ 0, x & ~0,
/// x << 0 and the shifts by 0, a merge of no bits), a register, the data RAM, an emit. Any other
/// use (a branch, a predicate, a loop count, an address, a method, any other computation) ends
/// the run as Escaped. Every tagged value is then a list word unchanged: the call takes the same
/// path whatever the words are, and writes them, and only them, where it wrote the tagged values.
template <typename ReadDataRam, typename ReadRegister>
void RunTagged(std::span<const u32> code, u32 start, std::span<const u32> params,
               std::span<const u8> params_tagged, ReadDataRam&& read_data_ram,
               ReadRegister&& read_register, std::vector<TuringMacroInterpreter::Decoded>& decoded,
               TaggedRun& run) {
    using Word = u32;
    using Decoded = TuringMacroInterpreter::Decoded;
    run.Clear();
    std::array<Word, 24> regs{};
    std::array<bool, 24> regs_tagged{};
    Word initialized{}, carry{}, method{}, increment{};
    Word pc = start, loop_count{}, loop_start{}, loop_end{};
    size_t consumed{};
    bool end_next{}, stopped{};
    std::string_view error;
    const auto fail = [&](std::string_view message) {
        if (error.empty())
            error = message;
    };
    bool escaped{};
    const auto escape = [&](std::string_view why) {
        if (!escaped) {
            escaped = true;
            run.why = why;
        }
    };
    const auto data_ram = [&](Word address) -> std::pair<Word, bool> {
        for (auto it = run.data_ram.rbegin(); it != run.data_ram.rend(); ++it) {
            if (it->address == address) {
                return {it->value, it->tagged};
            }
        }
        return read_data_ram(address);
    };
    const auto register_value = [&](Word address) -> std::pair<Word, bool> {
        // The engine's registers hold what the call emitted to them (FrontApply).
        for (auto it = run.emits.rbegin(); it != run.emits.rend(); ++it) {
            if (it->address == address) {
                return {it->value, it->tagged};
            }
        }
        return read_register(address);
    };
    if (decoded.size() < code.size() / 3)
        decoded.resize(code.size() / 3);
    constexpr size_t data_ram_size = std::tuple_size_v<TuringMacroInterpreter::DataRam>;
    for (Word steps = 0; steps < 4096 && !escaped; ++steps) {
        if (static_cast<size_t>(pc) * 3 + 2 >= code.size()) {
            fail("instruction outside uploaded RAM");
            break;
        }
        const std::array<Word, 3> bits{code[pc * 3 + 2], code[pc * 3 + 1], code[pc * 3]};
        Decoded& d = decoded[pc];
        if (d.raw != bits)
            d = TuringMacroInterpreter::Decode(bits);
        std::array<Word, 2> load{}, alu{};
        std::array<bool, 2> load_tagged{}, alu_tagged{};
        for (Word i = 0; i < 2; ++i) {
            if (d.load[i]) {
                if (consumed >= params.size()) {
                    fail("parameter FIFO underflow");
                    break;
                }
                load_tagged[i] = consumed < params_tagged.size() && params_tagged[consumed] != 0;
                load[i] = params[consumed++];
            }
        }
        bool operand_tagged{};
        const auto get = [&](Word reg, Word lane) -> Word {
            operand_tagged = false;
            if (reg < 24) {
                if (!(initialized & (1U << reg)))
                    fail("uninitialized register read");
                operand_tagged = regs_tagged[reg];
                return regs[reg];
            }
            switch (reg) {
            case 24:
                return 0;
            case 25:
                return Word(std::int32_t(std::int16_t(d.imm[lane])));
            case 26:
                return Word(std::int32_t(std::int16_t(d.imm[1 - lane])));
            case 27:
                return (d.imm[0] << 16) | d.imm[1];
            case 28:
                operand_tagged = load_tagged[0];
                return load[0];
            case 29:
                operand_tagged = load_tagged[1];
                return load[1];
            default:
                fail("invalid source register");
                return 0;
            }
        };
        Word mask = 15;
        if (d.pred_mode) {
            const Word predicate = get(d.pred_reg, 0);
            if (operand_tagged) {
                escape("a predicate");
                break;
            }
            mask = predicate ? d.mask_true : d.mask_false;
        }
        std::array<Word, 2> xs{}, ys{};
        std::array<bool, 2> xs_tagged{}, ys_tagged{};
        for (Word lane = 0; lane < 2; ++lane) {
            if (mask & (1U << lane)) {
                xs[lane] = get(d.src_a[lane], lane);
                xs_tagged[lane] = operand_tagged;
                ys[lane] = get(d.src_b[lane], lane);
                ys_tagged[lane] = operand_tagged;
            }
        }
        Word next_pc = pc + 1;
        bool branch_cancels_end{};
        for (Word lane = 0; lane < 2 && error.empty() && !escaped; ++lane) {
            if (!(mask & (1U << lane)))
                continue;
            const Word x = xs[lane], y = ys[lane];
            const bool tx = xs_tagged[lane], ty = ys_tagged[lane];
            const Word imm = d.imm[lane];
            Word value{};
            bool tagged{};
            // A tagged operand moved unchanged through the operation: x with y its identity, or
            // y with x its identity (`commutes`).
            const auto move = [&](Word identity, bool commutes, std::string_view what) {
                if (tx && !ty && y == identity) {
                    tagged = true;
                    return x;
                }
                if (commutes && ty && !tx && x == identity) {
                    tagged = true;
                    return y;
                }
                escape(what);
                return Word{};
            };
            const auto condition = [&](Word comparison) {
                switch (comparison) {
                case 17:
                case 25:
                    return std::int32_t(x) < std::int32_t(y);
                case 18:
                case 26:
                    return x < y;
                case 19:
                case 27:
                    return std::int32_t(x) <= std::int32_t(y);
                case 20:
                case 28:
                    return x <= y;
                default:
                    return x == y;
                }
            };
            const bool any_tagged = tx || ty;
            switch (d.op[lane]) {
            case 0:
                if (any_tagged) {
                    value = move(0, true, "an addition");
                    carry = 0; // x + 0 never carries
                } else {
                    value = x + y;
                    carry = value < x;
                }
                break;
            case 1:
                if (!any_tagged) {
                    value = x + y + carry;
                } else if (carry == 0) {
                    value = move(0, true, "an addition");
                } else {
                    escape("an addition");
                }
                break;
            case 2:
                if (any_tagged) {
                    value = move(0, false, "a subtraction");
                    carry = 0; // x - 0 never borrows
                } else {
                    value = x - y;
                    carry = value > x;
                }
                break;
            case 3:
                if (!any_tagged) {
                    value = x - y - carry;
                } else if (carry == 0) {
                    value = move(0, false, "a subtraction");
                } else {
                    escape("a subtraction");
                }
                break;
            case 4:
            case 6: {
                if (any_tagged) {
                    escape("a multiplication");
                    break;
                }
                const std::uint64_t a =
                    d.op[lane] == 4 ? std::uint64_t(std::int64_t(std::int32_t(x))) : x;
                const std::uint64_t b =
                    d.op[lane] == 4 ? std::uint64_t(std::int64_t(std::int32_t(y))) : y;
                const auto product = a * b;
                value = Word(product);
                carry = Word(product >> 32);
                break;
            }
            case 5:
                value = carry;
                break;
            case 7:
                if (tx) {
                    escape("an extended operation");
                    break;
                }
                if (x != 0x1000)
                    fail("unsupported extended operation");
                break;
            case 8:
                if (tx) {
                    escape("a leading zero count");
                    break;
                }
                value = Word(std::countl_zero(x));
                break;
            case 9:
            case 10:
            case 11:
                if (any_tagged) {
                    // Shifts take y's low 5 bits: a tagged x moves by a shift of 0.
                    if (!ty && (y & 31) == 0) {
                        value = x;
                        tagged = true;
                    } else {
                        escape("a shift");
                    }
                } else {
                    value = d.op[lane] == 9    ? x << (y & 31)
                            : d.op[lane] == 10 ? x >> (y & 31)
                                               : Word(std::int32_t(x) >> (y & 31));
                }
                break;
            case 12:
                value = any_tagged ? move(~0U, true, "an and") : x & y;
                break;
            case 13:
                if (any_tagged) {
                    escape("a nand");
                    break;
                }
                value = ~(x & y);
                break;
            case 14:
                value = any_tagged ? move(0, true, "an or") : x | y;
                break;
            case 15:
                value = any_tagged ? move(0, true, "an exclusive or") : x ^ y;
                break;
            case 16: {
                const Word dest = (imm >> 10) & 63, count = (imm >> 5) & 31;
                const Word source = imm & 31;
                if (dest >= 32) {
                    fail("invalid merge destination");
                    break;
                }
                const Word bits_mask = (1U << count) - 1;
                if (any_tagged) {
                    // Merging no bits leaves x unchanged; a tagged y never moves whole.
                    if (tx && !ty && count == 0) {
                        value = x;
                        tagged = true;
                    } else {
                        escape("a merge");
                    }
                    break;
                }
                value = (x & ~(bits_mask << dest)) | (((y >> source) & bits_mask) << dest);
                break;
            }
            case 17:
            case 18:
            case 19:
            case 20:
            case 21:
                if (any_tagged) {
                    escape("a comparison");
                    break;
                }
                value = condition(d.op[lane]) ? ~0U : 0;
                break;
            case 22: {
                if (any_tagged) {
                    escape("a register address");
                    break;
                }
                const auto [read, read_tagged] = register_value((x + y) & 0xffff);
                value = read;
                tagged = read_tagged;
                break;
            }
            case 23:
                if (tx) {
                    escape("a loop count");
                    break;
                }
                if (loop_count || imm < 2) {
                    fail("invalid loop");
                    break;
                }
                if (x == 0) {
                    next_pc = pc + imm;
                    break;
                }
                loop_count = x - 1;
                loop_start = pc;
                loop_end = pc + imm - 1;
                break;
            case 24:
                next_pc = pc + (imm & 0x7fff);
                break;
            case 25:
            case 26:
            case 27:
            case 28:
            case 29:
                if (any_tagged) {
                    escape("a branch");
                    break;
                }
                if (condition(d.op[lane]) == bool(imm & 0x8000)) {
                    const auto offset = std::int32_t(imm << 19) >> 19;
                    if (offset == -4096)
                        stopped = true;
                    else {
                        next_pc = Word(std::int32_t(pc) + offset);
                        branch_cancels_end = (imm & 0x4000) != 0;
                    }
                }
                break;
            case 30: {
                if (tx) {
                    escape("a data RAM address");
                    break;
                }
                if (x >= data_ram_size) {
                    fail("data RAM read out of bounds");
                    break;
                }
                const auto [read, read_tagged] = data_ram(x);
                value = read;
                tagged = read_tagged;
                break;
            }
            case 31:
                if (tx) {
                    escape("a data RAM address");
                    break;
                }
                if (x >= data_ram_size) {
                    fail("data RAM write out of bounds");
                    break;
                }
                run.data_ram.push_back({x, y, ty});
                break;
            }
            if (escaped)
                break;
            alu[lane] = value;
            alu_tagged[lane] = tagged;
            if (d.dst[lane] < 24) {
                regs[d.dst[lane]] = value;
                regs_tagged[d.dst[lane]] = tagged;
                initialized |= 1U << d.dst[lane];
            } else if (d.dst[lane] != 24)
                fail("invalid destination register");
        }
        if (escaped)
            break;
        bool output_tagged{};
        const auto output = [&](Word selector) -> Word {
            output_tagged = false;
            switch (selector) {
            case 1:
                output_tagged = alu_tagged[0];
                return alu[0];
            case 2:
                output_tagged = alu_tagged[1];
                return alu[1];
            case 3:
                output_tagged = load_tagged[0];
                return load[0];
            case 4:
                output_tagged = load_tagged[1];
                return load[1];
            case 5:
                return d.imm[0];
            case 6:
                return d.imm[1];
            case 8:
                return d.imm[0] >> 12;
            case 9:
                return d.imm[1] >> 12;
            case 10:
                return (d.imm[0] << 16) | d.imm[1];
            default:
                fail("invalid output selector");
                return 0;
            }
        };
        for (Word lane = 0; lane < 2 && error.empty() && !escaped; ++lane) {
            if (!(mask & (4U << lane)))
                continue;
            if (d.out_method[lane]) {
                const Word address = output(d.out_method[lane]);
                if (output_tagged) {
                    escape("a method");
                    break;
                }
                method = address & 0xfff;
                increment = (address >> 12) & 15;
            }
            if (d.out_emit[lane]) {
                const Word value = output(d.out_emit[lane]);
                if (error.empty()) {
                    // The engines' emit refuses macro methods.
                    if (method >= 0xe00)
                        fail("unsupported emitted method");
                    else
                        run.emits.push_back({method, value, output_tagged});
                }
                method += increment;
            }
        }
        if (escaped || !error.empty())
            break;
        if (end_next || stopped) {
            run.status = TaggedRun::Outcome::Done;
            run.consumed = consumed;
            return;
        }
        end_next = d.end && !branch_cancels_end;
        if (loop_count && pc == loop_end) {
            --loop_count;
            next_pc = loop_start + 1;
        }
        pc = next_pc;
    }
    run.consumed = consumed;
    if (escaped) {
        run.status = TaggedRun::Outcome::Escaped;
        return;
    }
    run.status = TaggedRun::Outcome::Failed;
    run.why = error.empty() ? std::string_view{"instruction limit exceeded"} : error;
}

using Dimensions = std::array<u32, 3>;

/// Only a pure store of the three parameters can introduce a grid dependency.
struct Origin {
    u64 ticket{};
    Dimensions addresses{};
    Dimensions values{};

    bool Learn(u64 id, const TaggedRun& run, std::span<const u32> params) {
        ticket = 0;
        if (!id || params.size() != 3 || run.status != TaggedRun::Outcome::Done ||
            run.consumed != 3 || !run.emits.empty() || run.data_ram.size() != 3) {
            return false;
        }
        for (u32 i = 0; i < 3; ++i) {
            const auto& store = run.data_ram[i];
            if (!store.tagged || store.value != i || store.address >= 0xc00 ||
                std::find(addresses.begin(), addresses.begin() + i, store.address) !=
                    addresses.begin() + i) {
                return false;
            }
            addresses[i] = store.address;
            values[i] = params[i];
        }
        ticket = id;
        return true;
    }

    // Replace the symbolic axes with the actual snapshot before normal macro reads.
    void Materialize(const Dimensions& words, u64 snapshot, bool launched) {
        values = words;
        ticket = launched ? 0 : snapshot;
    }

    std::pair<u32, bool> Read(u32 address, u32 value) const {
        for (u32 i = 0; i < 3; ++i) {
            if (ticket && addresses[i] == address && values[i] == value) {
                return {i, true};
            }
        }
        return {value, false};
    }

    /// The final grid writes before a single inline QMD commit must be X, Y, Z
    /// from this snapshot. Any other tagged use requires the ordinary path.
    bool CanDispatch(const TaggedRun& run) const {
        if (!ticket || run.status != TaggedRun::Outcome::Done) {
            return false;
        }
        u32 mask = 0;
        bool committed = false;
        for (const auto& out : run.emits) {
            const u32 axis = out.address - 0xd4;
            if (axis < 3) {
                if (committed || !out.tagged || out.value != axis) {
                    return false;
                }
                mask |= 1U << axis;
            } else if (out.tagged) {
                return false;
            } else if (out.address == 0x107) {
                if (committed || mask != 7) {
                    return false;
                }
                committed = true;
            }
        }
        return committed;
    }
};

struct Result {
    Dimensions words{};
    u64 ticket{};
};

// The first real reader (the back, or an unsupported front macro) resolves
// the ordered snapshot. No placeholder ever enters guest memory.
class Handoff {
public:
    bool verify{};
    std::function<Result()> resolve;
    // Keep the snapshot pinned even if the front resolves its own copy first.
    std::function<u64()> resident_ticket;

    u64 Ticket() {
        if (verify || !resident_ticket) {
            return Get().ticket;
        }
        return resident_ticket();
    }


    const Result& Get() {
        std::call_once(once, [this] {
            result = resolve();
            resolve = {};
        });
        return result;
    }

private:
    std::once_flag once;
    Result result{};
};

// The next producer replaces RAM, but the last upload and launch registers
// can still refer to different generations. Keep at most one of each.
struct DeferredRegisters {
    std::shared_ptr<Handoff> dimensions;
    std::shared_ptr<Handoff> upload;
    u32 axis{};
    u32 ram_mask{7};
    u32 dimension_mask{7};

    void RetireStores(const Origin& origin, const TaggedRun& run) {
        for (const auto& store : run.data_ram) {
            for (u32 i = 0; i < 3; ++i) {
                if (store.address == origin.addresses[i]) {
                    ram_mask &= ~(1U << i);
                }
            }
        }
    }

    void WriteDimension(u32 address) {
        if (address >= 0xd4 && address <= 0xd6) {
            dimension_mask &= ~(1U << (address - 0xd4));
            if (!dimension_mask) {
                dimensions.reset();
            }
        }
    }

    bool Pending(u32 address) const {
        return (address == 0x6d && upload) ||
               (address >= 0xd4 && address <= 0xd6 && dimensions &&
                (dimension_mask & (1U << (address - 0xd4))));
    }

    void Restore(std::span<u32> registers) const {
        if (dimensions) {
            const auto& words = dimensions->Get().words;
            for (u32 i = 0; i < 3; ++i) {
                if (dimension_mask & (1U << i)) {
                    registers[0xd4 + i] = words[i];
                }
            }
        }
        if (upload) {
            registers[0x6d] = upload->Get().words[axis];
        }
    }
};

// FrontRunMacro gives the JIT the entire FIFO and discards unused arguments
// on return. Only accept a short read for a completed, side-effect-free call.
inline bool CanLeaveArguments(const TaggedRun& run, size_t supplied, bool after_launch,
                              bool read_pending) {
    return after_launch && !read_pending && run.status == TaggedRun::Outcome::Done &&
           run.consumed > 0 && run.consumed < supplied && run.emits.empty() && run.data_ram.empty();
}

// After launch, ordinary macros can overwrite individual deferred words. A commit
// implicitly consumes the inline dimensions even if no register read was emitted.
inline bool CanRunAfterLaunch(const TaggedRun& run, bool read_pending, u32 pending_dimensions) {
    if (read_pending || run.status != TaggedRun::Outcome::Done) {
        return false;
    }
    for (const auto& store : run.data_ram) {
        if (store.tagged) {
            return false;
        }
    }
    for (const auto& out : run.emits) {
        if (out.tagged || out.address >= 0xe00 || (out.address >= 0x45 && out.address <= 0x48)) {
            return false;
        }
        if (out.address >= 0xd4 && out.address <= 0xd6) {
            pending_dimensions &= ~(1U << (out.address - 0xd4));
        }
        if (out.address == 0x107 && pending_dimensions) {
            return false;
        }
    }
    return true;
}

inline bool CanReplace(const Origin& previous, const Origin& next, bool observed) {
    return !observed && previous.addresses == next.addresses;
}

// An intervening macro may run normally only if it neither observes nor
// overwrites the deferred words. Keep launch and code changes on the slow path.
inline bool Independent(const Origin& origin, const TaggedRun& run, bool read_pending) {
    if (read_pending || run.status != TaggedRun::Outcome::Done) {
        return false;
    }
    for (const auto& store : run.data_ram) {
        if (store.tagged || std::ranges::find(origin.addresses, store.address) != origin.addresses.end()) {
            return false;
        }
    }
    for (const auto& out : run.emits) {
        if (out.tagged || out.address >= 0xe00 || out.address == 0x107 ||
            (out.address >= 0xd4 && out.address <= 0xd6) ||
            (out.address >= 0x45 && out.address <= 0x48) ||
            (out.address >= 0xae && out.address <= 0xb0)) {
            return false;
        }
    }
    return true;
}

inline bool ContiguousUpload(std::span<const TaggedWrite> writes) {
    if (writes.size() < 3) {
        return false;
    }
    for (u32 i = 0; i < 3; ++i) {
        if (!writes[i].tagged || writes[i].address != 0x6d || writes[i].value != i) {
            return false;
        }
    }
    return true;
}

inline bool IsUpload(const TaggedRun& run) {
    if (run.status != TaggedRun::Outcome::Done || !run.data_ram.empty()) {
        return false;
    }
    u32 next = 0;
    for (const auto& out : run.emits) {
        if (out.address < 0x60 || out.address > 0x6d) {
            return false;
        }
        if (out.tagged && (out.address != 0x6d || out.value != next++)) {
            return false;
        }
    }
    return next == 3;
}

inline bool IsLaunch(const Origin& origin, const TaggedRun& run) {
    if (!origin.CanDispatch(run) || !run.data_ram.empty() ||
        run.emits.back().address != 0x107) {
        return false;
    }
    for (const auto& out : run.emits) {
        if (out.address != 0xa7 && (out.address < 0xc6 || out.address > 0x107)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] constexpr bool Matches(const Dimensions& snapshot, const Dimensions& grid,
                                     const Dimensions& limits) {
    for (size_t i = 0; i < grid.size(); ++i) {
        if (!grid[i] || grid[i] > limits[i] || snapshot[i] != grid[i]) {
            return false;
        }
    }
    return true;
}

} // namespace Tegra::ResidentGrid
