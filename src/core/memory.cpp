// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2015 Citra Emulator Project
// SPDX-FileCopyrightText: 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/atomic_ops.h"
#include "common/common_types.h"
#include "common/heap_tracker.h"
#include "common/logging.h"
#include "common/nx2_page_trail.h"
#include "common/nx2_reactive.h"
#include "common/nx2_switch.h"
#include "common/nx2_test_fixes.h"
#include "common/page_table.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/swap.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/gpu_dirty_memory_manager.h"
#include "core/hardware_properties.h"
#include "core/hle/kernel/k_page_table.h"
#include "core/hle/kernel/k_process.h"
#include "core/memory.h"
#include "core/memory/read_traps.h"
#include "core/nx2_host_core.h"
#include "video_core/gpu.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/host1x/host1x.h"
#include "video_core/nx2.h"
#include "video_core/rasterizer_download_area.h"

namespace Core::Memory {

u32& UnmappedReadFlag() {
    thread_local u32 flag{};
    return flag;
}

static inline bool AddressSpaceContains(const Common::PageTable& table, const Common::ProcessAddress addr, const std::size_t size) {
    const Common::ProcessAddress max_addr = 1ULL << table.GetAddressSpaceBits();
    return addr + size >= addr && addr + size <= max_addr;
}

// Implementation class used to keep the specifics of the memory subsystem hidden
// from outside classes. This also allows modification to the internals of the memory
// subsystem without needing to rebuild all files that make use of the memory interface.
struct Memory::Impl {
    explicit Impl(Core::System& system_) : system{system_} {}

    void SetCurrentPageTable(Kernel::KProcess& process) {
        current_page_table = &process.GetPageTable().GetImpl();

        if (process.IsApplication() && Settings::IsFastmemEnabled()) {
            current_page_table->fastmem_arena = system.DeviceMemory().buffer.VirtualBasePointer();
        } else {
            current_page_table->fastmem_arena = nullptr;
        }

#ifdef __ANDROID__
        heap_tracker.emplace(system.DeviceMemory().buffer);
        host_buffer = std::addressof(*heap_tracker);
#else
        host_buffer = std::addressof(system.DeviceMemory().buffer);
#endif

        std::scoped_lock lk{read_trap_mutex};
        read_traps.Clear();
        ClearSoftwareReadTraps();
        trap_check_open.clear();
    }

    void MapMemoryRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                         Common::PhysicalAddress target, Common::MemoryPermission perms,
                         bool separate_heap) {
        ASSERT_MSG((size & YUZU_PAGEMASK) == 0, "non-page aligned size: {:016X}", size);
        ASSERT_MSG((base & YUZU_PAGEMASK) == 0, "non-page aligned base: {:016X}", GetInteger(base));
        ASSERT_MSG(target >= DramMemoryMap::Base, "Out of bounds target: {:016X}",
                   GetInteger(target));
        std::unique_lock trap_lock{read_trap_mutex, std::defer_lock};
        if (current_page_table->fastmem_arena) {
            trap_lock.lock();
            read_traps.Drop(GetInteger(base) >> YUZU_PAGEBITS,
                            (GetInteger(base) + size) >> YUZU_PAGEBITS);
            TrapCheckDrop(GetInteger(base) >> YUZU_PAGEBITS,
                          (GetInteger(base) + size) >> YUZU_PAGEBITS);
        }
        DisarmSoftwareReadTraps(GetInteger(base), size);
        MapPages(page_table, base / YUZU_PAGESIZE, size / YUZU_PAGESIZE, target,
                 Common::PageType::Memory);

        if (current_page_table->fastmem_arena) {
            host_buffer->Map(GetInteger(base), GetInteger(target) - DramMemoryMap::Base, size, perms, separate_heap);
        }
    }

    void UnmapRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                     bool separate_heap) {
        ASSERT_MSG((size & YUZU_PAGEMASK) == 0, "non-page aligned size: {:016X}", size);
        ASSERT_MSG((base & YUZU_PAGEMASK) == 0, "non-page aligned base: {:016X}", GetInteger(base));
        std::unique_lock trap_lock{read_trap_mutex, std::defer_lock};
        if (current_page_table->fastmem_arena) {
            trap_lock.lock();
            read_traps.Drop(GetInteger(base) >> YUZU_PAGEBITS,
                            (GetInteger(base) + size) >> YUZU_PAGEBITS);
            TrapCheckDrop(GetInteger(base) >> YUZU_PAGEBITS,
                          (GetInteger(base) + size) >> YUZU_PAGEBITS);
        }
        DisarmSoftwareReadTraps(GetInteger(base), size);
        MapPages(page_table, base / YUZU_PAGESIZE, size / YUZU_PAGESIZE, 0,
                 Common::PageType::Unmapped);

        if (current_page_table->fastmem_arena) {
            host_buffer->Unmap(GetInteger(base), size, separate_heap);
        }
    }

    void ProtectRegion(Common::PageTable& page_table, VAddr vaddr, u64 size,
                       Common::MemoryPermission perms) {
        ASSERT_MSG((size & YUZU_PAGEMASK) == 0, "non-page aligned size: {:016X}", size);
        ASSERT_MSG((vaddr & YUZU_PAGEMASK) == 0, "non-page aligned base: {:016X}", vaddr);

        if (!current_page_table->fastmem_arena) {
            return;
        }

        u64 protect_bytes = 0, protect_begin = 0;

        current_page_table->entries.CommitRegion(vaddr >> YUZU_PAGEBITS, (vaddr + size) >> YUZU_PAGEBITS);
        for (u64 addr = vaddr; addr < vaddr + size; addr += YUZU_PAGESIZE) {
            const Common::PageType page_type = current_page_table->entries.GetUnchecked(addr >> YUZU_PAGEBITS).Type();
            switch (page_type) {
            case Common::PageType::RasterizerCachedMemory:
                if (protect_bytes > 0) {
                    host_buffer->Protect(protect_begin, protect_bytes, perms);
                    protect_bytes = 0;
                }
                break;
            default:
                if (protect_bytes == 0)
                    protect_begin = addr;
                protect_bytes += YUZU_PAGESIZE;
            }
        }

        if (protect_bytes > 0) {
            host_buffer->Protect(protect_begin, protect_bytes, perms);
        }
    }

    [[nodiscard]] u8* GetPointerFromRasterizerCachedMemory(u64 vaddr) const {
        if (u64 paddr = current_page_table->entries[vaddr >> YUZU_PAGEBITS].Pointer(true); paddr)
            return reinterpret_cast<u8*>(paddr) + vaddr;
        return {};
    }

    [[nodiscard]] u8* GetPointerFromDebugMemory(u64 vaddr) const {
        if (u64 paddr = current_page_table->entries[vaddr >> YUZU_PAGEBITS].Pointer(true); paddr)
            return reinterpret_cast<u8*>(paddr) + vaddr;
        return {};
    }

    u8 Read8(const Common::ProcessAddress addr) {
        return Read<u8>(addr);
    }

    u16 Read16(const Common::ProcessAddress addr) {
        if ((addr & 1) == 0) {
            return Read<u16_le>(addr);
        } else {
            const u32 a{Read<u8>(addr)};
            const u32 b{Read<u8>(addr + sizeof(u8))};
            return static_cast<u16>((b << 8) | a);
        }
    }

    u32 Read32(const Common::ProcessAddress addr) {
        if ((addr & 3) == 0) {
            return Read<u32_le>(addr);
        } else {
            const u32 a{Read16(addr)};
            const u32 b{Read16(addr + sizeof(u16))};
            return (b << 16) | a;
        }
    }

    bool Read32Acquire(const Common::ProcessAddress addr, u32& value) {
        value = 0;
        if (!current_page_table || (addr & 3) != 0) {
            return false;
        }
        auto* pointer = GetPointerImpl(GetInteger(addr), [] {}, [&] {
            if (CachedReadMustFlush(GetInteger(addr), sizeof(u32))) {
                HandleRasterizerDownload(GetInteger(addr), sizeof(u32));
            }
        });
        if (!pointer) {
            return false;
        }
        u32 actual{};
        static_cast<void>(Common::AtomicCompareAndSwap(reinterpret_cast<u32*>(pointer), u32{0},
                                                       u32{0}, actual));
        value = actual;
        return true;
    }

    u64 Read64(const Common::ProcessAddress addr) {
        if ((addr & 7) == 0) {
            return Read<u64_le>(addr);
        } else {
            const u32 a{Read32(addr)};
            const u32 b{Read32(addr + sizeof(u32))};
            return (static_cast<u64>(b) << 32) | a;
        }
    }

    void Write8(const Common::ProcessAddress addr, const u8 data) {
        Write<u8>(addr, data);
    }

    void Write16(const Common::ProcessAddress addr, const u16 data) {
        if ((addr & 1) == 0) {
            Write<u16_le>(addr, data);
        } else {
            Write<u8>(addr, static_cast<u8>(data));
            Write<u8>(addr + sizeof(u8), static_cast<u8>(data >> 8));
        }
    }

    void Write32(const Common::ProcessAddress addr, const u32 data) {
        if ((addr & 3) == 0) {
            Write<u32_le>(addr, data);
        } else {
            Write16(addr, static_cast<u16>(data));
            Write16(addr + sizeof(u16), static_cast<u16>(data >> 16));
        }
    }

    void Write64(const Common::ProcessAddress addr, const u64 data) {
        if ((addr & 7) == 0) {
            Write<u64_le>(addr, data);
        } else {
            Write32(addr, static_cast<u32>(data));
            Write32(addr + sizeof(u32), static_cast<u32>(data >> 32));
        }
    }

    bool WriteExclusive8(const Common::ProcessAddress addr, const u8 data, const u8 expected) {
        return WriteExclusive<u8>(addr, data, expected);
    }

    bool WriteExclusive16(const Common::ProcessAddress addr, const u16 data, const u16 expected) {
        return WriteExclusive<u16_le>(addr, data, expected);
    }

    bool WriteExclusive32(const Common::ProcessAddress addr, const u32 data, const u32 expected) {
        return WriteExclusive<u32_le>(addr, data, expected);
    }

    bool WriteExclusive64(const Common::ProcessAddress addr, const u64 data, const u64 expected) {
        return WriteExclusive<u64_le>(addr, data, expected);
    }

    std::string ReadCString(Common::ProcessAddress vaddr, std::size_t max_length) {
        std::string string;
        string.reserve(max_length);
        for (std::size_t i = 0; i < max_length; ++i) {
            const char c = Read<s8>(vaddr);
            if (c == '\0') {
                break;
            }
            string.push_back(c);
            ++vaddr;
        }
        string.shrink_to_fit();
        return string;
    }

    template<typename F1, typename F2, typename F3>
    inline bool WalkBlock(const Common::ProcessAddress addr, const std::size_t size, F1&& on_unmapped, F2&& on_memory, F3&& on_rasterizer) {
        std::size_t offset = 0;
        if (!AddressSpaceContains(*current_page_table, addr, size)) {
            on_unmapped(offset, size, addr);
            return false;
        }
        std::size_t remaining_size = size;
        std::size_t page_index = addr >> YUZU_PAGEBITS;
        std::size_t page_offset = addr & YUZU_PAGEMASK;
        bool user_accessible = true;

        current_page_table->entries.CommitRegion(page_index, page_index + (size >> YUZU_PAGEBITS) + 1);
        while (remaining_size != 0) {
            const std::size_t copy_amount = (std::min)(std::size_t(YUZU_PAGESIZE) - page_offset, remaining_size);
            const auto current_vaddr = u64((page_index << YUZU_PAGEBITS) + page_offset);
            const auto [pointer, type, _] = current_page_table->entries.GetUnchecked(page_index).PointerTypeBlock();
            switch (type) {
            case Common::PageType::Unmapped: {
                user_accessible = false;
                on_unmapped(offset, copy_amount, current_vaddr);
                break;
            }
            case Common::PageType::Memory: {
                u8* mem_ptr = reinterpret_cast<u8*>(pointer + page_offset + (page_index << YUZU_PAGEBITS));
                on_memory(offset, copy_amount, mem_ptr);
                break;
            }
            case Common::PageType::DebugMemory: {
                u8* const mem_ptr = GetPointerFromDebugMemory(current_vaddr);
                on_memory(offset, copy_amount, mem_ptr);
                break;
            }
            case Common::PageType::RasterizerCachedMemory: {
                u8* const host_ptr = GetPointerFromRasterizerCachedMemory(current_vaddr);
                on_rasterizer(current_vaddr, offset, copy_amount, host_ptr);
                break;
            }
            default:
                UNREACHABLE();
            }
            page_index++;
            page_offset = 0;
            offset += copy_amount;
            remaining_size -= copy_amount;
        }
        return user_accessible;
    }

    bool ReadBlockImpl(const Common::ProcessAddress addr, void* buffer, const std::size_t size, bool unsafe) {
        return WalkBlock(addr, size,
        [addr, size, &buffer](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(addr), size);
            std::memset(reinterpret_cast<u8*>(buffer) + offset, 0, copy_amount);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, const u8* const ptr) {
            std::memcpy(reinterpret_cast<u8*>(buffer) + offset, ptr, copy_amount);
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, const u8* const ptr) {
            if (!unsafe && CachedReadMustFlush(GetInteger(current_vaddr), copy_amount)) {
                HandleRasterizerDownload(GetInteger(current_vaddr), copy_amount);
            }
            std::memcpy(reinterpret_cast<u8*>(buffer) + offset, ptr, copy_amount);
        });
    }

    [[nodiscard]] u8* GetSpan(const VAddr addr, const std::size_t size) const noexcept {
        if (!AddressSpaceContains(*current_page_table, addr, size)) {
            return nullptr;
        }
        const u64 first_page = addr >> YUZU_PAGEBITS;
        const u64 last_page = (addr + (size != 0 ? size - 1 : 0)) >> YUZU_PAGEBITS;
        const auto offset = current_page_table->entries[first_page].Pointer(true);
        for (u64 page = first_page + 1; page <= last_page; ++page) {
            if (current_page_table->entries[page].Pointer(true) != offset) {
                return nullptr;
            }
        }
        return GetPointerSilent(addr);
    }

    bool WriteBlockImpl(const Common::ProcessAddress addr, const void* buffer, const std::size_t size, bool unsafe) {
        const bool after = !unsafe && BlockWriteAfter();
        return WalkBlock(addr, size,
        [addr, size](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(addr), size);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            std::memcpy(ptr, reinterpret_cast<u8 const*>(buffer) + offset, copy_amount);
            Common::Nx2PageTrail::Note(Common::Nx2PageTrail::Kind::GuestBlockUnwatched, ptr,
                                       copy_amount);
            if (after) {
                HandleCachedDuringWrite(GetInteger(addr) + offset, copy_amount);
            }
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            if (!unsafe) {
                HandleRasterizerWrite(GetInteger(current_vaddr), copy_amount);
            }
            std::memcpy(ptr, reinterpret_cast<u8 const*>(buffer) + offset, copy_amount);
            Common::Nx2PageTrail::Note(Common::Nx2PageTrail::Kind::GuestBlock, ptr, copy_amount);
            if (after) {
                HandleRasterizerWrite(GetInteger(current_vaddr), copy_amount);
            }
        });
    }

    bool ZeroBlock(const Common::ProcessAddress addr, const std::size_t size) {
        const bool after = BlockWriteAfter();
        return WalkBlock(addr, size,
        [addr, size](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(addr), size);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            std::memset(ptr, 0, copy_amount);
            Common::Nx2PageTrail::Note(Common::Nx2PageTrail::Kind::GuestBlockUnwatched, ptr,
                                       copy_amount);
            if (after) {
                HandleCachedDuringWrite(GetInteger(addr) + offset, copy_amount);
            }
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            HandleRasterizerWrite(GetInteger(current_vaddr), copy_amount);
            std::memset(ptr, 0, copy_amount);
            Common::Nx2PageTrail::Note(Common::Nx2PageTrail::Kind::GuestBlock, ptr, copy_amount);
            if (after) {
                HandleRasterizerWrite(GetInteger(current_vaddr), copy_amount);
            }
        });
    }

    bool CopyBlock(Common::ProcessAddress dest_addr, Common::ProcessAddress src_addr, const std::size_t size) {
        return WalkBlock(dest_addr, size,
        [&](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(src_addr), size);
            ZeroBlock(dest_addr + offset, copy_amount);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, const u8* const ptr) {
            WriteBlockImpl(dest_addr + offset, ptr, copy_amount, false);
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            if (CachedReadMustFlush(GetInteger(current_vaddr), copy_amount)) {
                HandleRasterizerDownload(GetInteger(current_vaddr), copy_amount);
            }
            WriteBlockImpl(dest_addr + offset, ptr, copy_amount, false);
        });
    }

    template <typename Callback>
    Result PerformCacheOperation(Common::ProcessAddress dest_addr, std::size_t size, Callback&& cb) {
        bool had_unmapped = false;
        WalkBlock(dest_addr, size,
            [&](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
                LOG_ERROR(HW_Memory, "Unmapped @ {:#018X}", GetInteger(current_vaddr));
                had_unmapped = true;
            },
            [](const std::size_t offset, const std::size_t copy_amount, u8* const host_ptr) {},
            [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const host_ptr) { cb(current_vaddr, offset, copy_amount); }
        );
        return had_unmapped ? Kernel::ResultInvalidCurrentMemory : ResultSuccess;
    }

    Result InvalidateDataCache(Common::ProcessAddress dest_addr, std::size_t size) {
        auto on_rasterizer = [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t block_size) {
            // dc ivac: Invalidate to point of coherency
            // GPU flush -> CPU invalidate
            HandleRasterizerDownload(GetInteger(current_vaddr), block_size);
        };
        return PerformCacheOperation(dest_addr, size, on_rasterizer);
    }

    Result StoreDataCache(Common::ProcessAddress dest_addr, std::size_t size) {
        auto on_rasterizer = [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t block_size) {
            // dc cvac: Store to point of coherency
            // CPU flush -> GPU invalidate
            HandleRasterizerWrite(GetInteger(current_vaddr), block_size);
        };
        return PerformCacheOperation(dest_addr, size, on_rasterizer);
    }

    Result FlushDataCache(Common::ProcessAddress dest_addr, std::size_t size) {
        auto on_rasterizer = [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t block_size) {
            // dc civac: Store to point of coherency, and invalidate from cache
            // CPU flush -> GPU invalidate
            HandleRasterizerWrite(GetInteger(current_vaddr), block_size);
        };
        return PerformCacheOperation(dest_addr, size, on_rasterizer);
    }

    void MarkRegionDebug(u64 vaddr, u64 size, bool debug) {
        if (vaddr == 0 || !AddressSpaceContains(*current_page_table, vaddr, size)) {
            return;
        }

        if (current_page_table->fastmem_arena) {
            const auto perm{debug ? Common::MemoryPermission{}
                                  : Common::MemoryPermission::ReadWrite};
            host_buffer->Protect(vaddr, size, perm);
        }

        // Iterate over a contiguous CPU address space, marking/unmarking the region.
        // The region is at a granularity of CPU pages.

        const u64 num_pages = ((vaddr + size - 1) >> YUZU_PAGEBITS) - (vaddr >> YUZU_PAGEBITS) + 1;

        current_page_table->entries.CommitRegion(vaddr >> YUZU_PAGEBITS, (vaddr >> YUZU_PAGEBITS) + num_pages);
        for (u64 i = 0; i < num_pages; ++i, vaddr += YUZU_PAGESIZE) {
            auto& entry = current_page_table->entries.GetUnchecked(vaddr >> YUZU_PAGEBITS);
            const auto [pointer, type, block] = entry.PointerTypeBlock(true);
            if (debug) {
                // Switch page type to debug if now debug
                switch (type) {
                case Common::PageType::Unmapped:
                    ASSERT(false && "Attempted to mark unmapped pages as debug");
                    break;
                case Common::PageType::RasterizerCachedMemory:
                case Common::PageType::DebugMemory:
                    // Page is already marked.
                    break;
                case Common::PageType::Memory:
                    entry.MarkDebug(pointer, block);
                    break;
                default:
                    UNREACHABLE();
                }
            } else {
                // Switch page type to non-debug if now non-debug
                switch (type) {
                case Common::PageType::Unmapped:
                    ASSERT(false && "Attempted to mark unmapped pages as non-debug");
                    break;
                case Common::PageType::RasterizerCachedMemory:
                case Common::PageType::Memory:
                    // Don't mess with already non-debug or rasterizer memory.
                    break;
                case Common::PageType::DebugMemory: {
                    entry.Store(false, Common::PageType::Memory, block, pointer);
                    break;
                }
                default:
                    UNREACHABLE();
                }
            }
        }
    }

    void RasterizerMarkRegionCached(u64 vaddr, u64 size, bool cached) {
        if (vaddr == 0 || !AddressSpaceContains(*current_page_table, vaddr, size)) {
            return;
        }

        // Page types change under the read trap lock, so arming and disarming never act on a page
        // whose cached state changed after they looked at it.
        std::unique_lock trap_lock{read_trap_mutex, std::defer_lock};
        if (current_page_table->fastmem_arena) {
            trap_lock.lock();
            Common::MemoryPermission perm{};
            if (!Settings::values.use_reactive_flushing.GetValue() || !cached) {
                perm |= Common::MemoryPermission::Read;
            }
            if (!cached) {
                perm |= Common::MemoryPermission::Write;
            }
            host_buffer->Protect(vaddr, size, perm);
            const u64 page_begin = vaddr >> YUZU_PAGEBITS;
            const u64 page_end = ((vaddr + size - 1) >> YUZU_PAGEBITS) + 1;
            if (!cached) {
                // Nothing is left to flush on pages the GPU no longer caches.
                read_traps.Drop(page_begin, page_end);
                TrapCheckDrop(page_begin, page_end);
            } else if (perm != Common::MemoryPermission{}) {
                // Armed pages that were just cached again lose read permission again.
                read_traps.ForEach(page_begin, page_end, [&](u64 page) {
                    host_buffer->Protect(page << YUZU_PAGEBITS, YUZU_PAGESIZE,
                                         Common::MemoryPermission{});
                });
                for (auto it = trap_check_open.lower_bound(page_begin);
                     it != trap_check_open.end() && *it < page_end; ++it) {
                    host_buffer->Protect(*it << YUZU_PAGEBITS, YUZU_PAGESIZE,
                                         Common::MemoryPermission{});
                }
            }
        }
        // TRAP_REARM_FULL: a guest write to part of a page uncaches it while other GPU data there
        // has not landed; cached again, its next read must still flush.
        if (!cached && !Common::Nx2TestFixes::TrapRearmFull()) {
            DisarmSoftwareReadTraps(vaddr, size);
        }

        // Iterate over a contiguous CPU address space, which corresponds to the specified GPU
        // address space, marking the region as un/cached. The region is marked un/cached at a
        // granularity of CPU pages, hence why we iterate on a CPU page basis (note: GPU page size
        // is different). This assumes the specified GPU address region is contiguous as well.

        const u64 num_pages = ((vaddr + size - 1) >> YUZU_PAGEBITS) - (vaddr >> YUZU_PAGEBITS) + 1;
        current_page_table->entries.CommitRegion(vaddr >> YUZU_PAGEBITS, (vaddr >> YUZU_PAGEBITS) + num_pages);
        for (u64 i = 0; i < num_pages; ++i, vaddr += YUZU_PAGESIZE) {
            auto& entry = current_page_table->entries.GetUnchecked(vaddr >> YUZU_PAGEBITS);
            const Common::PageType page_type = entry.Type();
            if (cached) {
                // Switch page type to cached if now cached
                switch (page_type) {
                case Common::PageType::Unmapped:
                    // It is not necessary for a process to have this region mapped into its address
                    // space, for example, a system module need not have a VRAM mapping.
                    break;
                case Common::PageType::DebugMemory:
                case Common::PageType::Memory:
                    entry.MarkRasterizerCached();
                    break;
                case Common::PageType::RasterizerCachedMemory:
                    // There can be more than one GPU region mapped per CPU region, so it's common
                    // that this area is already marked as cached.
                    break;
                default:
                    UNREACHABLE();
                }
            } else {
                // Switch page type to uncached if now uncached
                switch (page_type) {
                case Common::PageType::Unmapped: // NOLINT(bugprone-branch-clone)
                    // It is not necessary for a process to have this region mapped into its address
                    // space, for example, a system module need not have a VRAM mapping.
                    break;
                case Common::PageType::DebugMemory:
                case Common::PageType::Memory:
                    // There can be more than one GPU region mapped per CPU region, so it's common
                    // that this area is already unmarked as cached.
                    break;
                case Common::PageType::RasterizerCachedMemory: {
                    if (auto [ptr, _, block] = entry.PointerTypeBlock(true); ptr == 0) {
                        // It's possible that this function has been called while updating the
                        // pagetable after unmapping a VMA. In that case the underlying VMA will no
                        // longer exist, and we should just leave the pagetable entry blank.
                        entry.Store(false, Common::PageType::Unmapped, block, 0);
                    } else {
                        entry.Store(false, Common::PageType::Memory, block, ptr);
                    }
                    break;
                }
                default:
                    UNREACHABLE();
                }
            }
        }
        if (cached) {
            // Before the caller uploads the pages: pairs with the fence in HandleCachedDuringWrite.
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
    }

    /// Read traps (from the ZendNevs fork) replace reactive flushing's blanket read protection of
    /// every cached page: only buffer pages the GPU writes are protected, each one only until its
    /// first read, which flushes it (EDEN_NX2_READ_TRAPS=0 turns them off). Under NCE every fault
    /// is taken as a write, so they are not used there.
    bool ReadTrapsEnabled() const {
        return !Common::Nx2Reactive::ReadTrapsDisabled() && current_page_table->fastmem_arena &&
               !Settings::values.use_reactive_flushing.GetValue() &&
               Settings::values.cpu_backend.GetValue() != Settings::CpuBackend::Nce;
    }

    /// EDEN_NX2_TRAP_CHECK (diagnostic, slow): pages a read disarms stay unreadable, and each
    /// later read of one before a GPU write arms it again (which read traps let through without
    /// a flush) asks the GPU whether it holds newer data there: "Read trap check" lines name the
    /// reads that would have found older data. =1: every such read is flushed as a trapped one;
    /// =2: none is (they read what memory holds, as without the check); =3: only those that
    /// would have found older data are.
    static u32 TrapCheckMode() {
        static const u32 mode = [] {
            const char* value = std::getenv("EDEN_NX2_TRAP_CHECK");
            return value != nullptr && value[0] >= '1' && value[0] <= '3'
                       ? static_cast<u32>(value[0] - '0')
                       : 0u;
        }();
        return mode;
    }

    static bool TrapCheck() {
        return TrapCheckMode() != 0;
    }

    /// The pages in [page_begin, page_end) are no longer the check's (read_trap_mutex held).
    void TrapCheckDrop(u64 page_begin, u64 page_end) {
        if (trap_check_open.empty()) [[likely]] {
            return;
        }
        trap_check_open.erase(trap_check_open.lower_bound(page_begin),
                              trap_check_open.lower_bound(page_end));
    }

    /// Whether a read of [vaddr, vaddr + size) touches a page the check keeps unreadable.
    bool TrapCheckOpen(u64 vaddr, size_t size) {
        std::scoped_lock lk{read_trap_mutex};
        const u64 page_end = ((vaddr + size - 1) >> YUZU_PAGEBITS) + 1;
        const auto it = trap_check_open.lower_bound(vaddr >> YUZU_PAGEBITS);
        return it != trap_check_open.end() && *it < page_end;
    }

    /// Whether a read of [vaddr, vaddr + size) touches an armed page. Most slow reads touch none,
    /// which the lock-free filter tells without the lock.
    bool ReadTrapArmed(u64 vaddr, size_t size) {
        const u64 page_begin = vaddr >> YUZU_PAGEBITS;
        const u64 page_end = ((vaddr + size - 1) >> YUZU_PAGEBITS) + 1;
        if (!read_traps.MayAny(page_begin, page_end)) {
            return false;
        }
        std::scoped_lock lk{read_trap_mutex};
        return read_traps.Any(page_begin, page_end);
    }

    /// A read read traps would have let through: logged when the GPU holds newer data there.
    /// Returns what Nx2NewerDataHeld found.
    u32 TrapCheckRead(u64 vaddr, DAddr address, size_t size) {
        return NoteTrapCheck(vaddr, address, size, system.GPU().Nx2NewerDataHeld(address, size));
    }

    u32 NoteTrapCheck(u64 vaddr, DAddr address, size_t size, u32 held) {
        const u64 reads = trap_check_reads.fetch_add(1, std::memory_order_relaxed) + 1;
        if (held != 0) {
            const char* kind;
            if ((held & 1) != 0) {
                kind = "the buffer cache holds newer bytes of it";
                trap_check_stale_bytes.fetch_add(1, std::memory_order_relaxed);
            } else if ((held & 4) != 0) {
                kind = "the buffer cache holds newer bytes elsewhere on its page";
                trap_check_stale_page.fetch_add(1, std::memory_order_relaxed);
            } else {
                kind = "its page holds an image or a query the GPU wrote";
                trap_check_stale_other.fetch_add(1, std::memory_order_relaxed);
            }
            const u64 stale = trap_check_stale.fetch_add(1, std::memory_order_relaxed) + 1;
            if (stale <= 64 || (stale & (stale - 1)) == 0) {
                LOG_WARNING(HW_Memory,
                            "Read trap check: read of {:#x}+{:#x} (device {:#x}) may find older "
                            "data: {} ({} of {} such reads so far)",
                            vaddr, size, address, kind, stale, reads);
            }
        } else if ((reads & (reads - 1)) == 0 && reads >= 1024) {
            LOG_INFO(HW_Memory,
                     "Read trap check (EDEN_NX2_TRAP_CHECK={}): {} reads read traps let through, "
                     "{} of them may find older data: {} where the buffer cache holds newer "
                     "bytes of them, {} elsewhere on their page, {} with an image or a query on "
                     "their page",
                     TrapCheckMode(), reads, trap_check_stale.load(std::memory_order_relaxed),
                     trap_check_stale_bytes.load(std::memory_order_relaxed),
                     trap_check_stale_page.load(std::memory_order_relaxed),
                     trap_check_stale_other.load(std::memory_order_relaxed));
        }
        return held;
    }

    /// Lock-free software read traps when reactive flushing is enabled: filters slow-path cached
    /// reads to GPU-written pages without modifying host page protections.
    bool SoftwareReadTrapsEnabled() const {
        return Common::Nx2Reactive::SoftwareReadTrapsEnabled(
            Settings::values.use_reactive_flushing.GetValue(),
            Settings::values.cpu_backend.GetValue() == Settings::CpuBackend::Nce);
    }

    void ArmSoftwareReadTraps(u64 vaddr, u64 size) {
        if (size == 0) {
            return;
        }
        vaddr &= 0xffffffffffffULL;
        const u64 first_page = vaddr >> YUZU_PAGEBITS;
        const u64 page_end = ((vaddr + size - 1) >> YUZU_PAGEBITS) + 1;
        bool any_new = false;
        u64 page = first_page;
        while (page < page_end) {
            const u64 l1 = page >> SwTrapL2Shift;
            if (l1 >= SwTrapL1Count) {
                read_traps.NewGeneration();
                return;
            }
            SwTrapBlock* block = sw_trap_l1[l1].load(std::memory_order_acquire);
            if (block == nullptr) {
                std::scoped_lock lk{sw_trap_alloc_mutex};
                block = sw_trap_l1[l1].load(std::memory_order_relaxed);
                if (block == nullptr) {
                    auto owned = std::make_unique<SwTrapBlock>();
                    block = owned.get();
                    sw_trap_blocks.push_back(std::move(owned));
                    sw_trap_l1[l1].store(block, std::memory_order_release);
                }
            }
            const u64 word_idx = (page >> 6) & 511;
            const u64 bit = page & 63;
            const u64 take = (std::min)(page_end - page, u64{64} - bit);
            const u64 mask = take == 64 ? ~u64{0} : ((u64{1} << take) - 1) << bit;
            // seq_cst orders against DisarmSoftwareReadTraps before OnCPURead: if the bit was
            // cleared concurrently before a flush, this load sees 0 and re-arms it.
            if ((block->words[word_idx].load(std::memory_order_seq_cst) & mask) != mask) {
                const u64 prev = block->words[word_idx].fetch_or(mask, std::memory_order_seq_cst);
                if ((prev & mask) != mask) {
                    any_new = true;
                }
            }
            page += take;
        }
        if (any_new) {
            if (!sw_trap_any.load(std::memory_order_relaxed)) {
                sw_trap_any.store(true, std::memory_order_release);
            }
            read_traps.NewGeneration();
        }
    }

    [[nodiscard]] bool SoftwareReadTrapArmed(u64 vaddr, size_t size) const {
        if (size == 0 || !sw_trap_any.load(std::memory_order_acquire)) {
            return false;
        }
        vaddr &= 0xffffffffffffULL;
        const u64 first_page = vaddr >> YUZU_PAGEBITS;
        const u64 last_page = (vaddr + size - 1) >> YUZU_PAGEBITS;
        for (u64 page = first_page; page <= last_page; ++page) {
            const u64 l1 = page >> SwTrapL2Shift;
            if (l1 >= SwTrapL1Count) {
                return true;
            }
            const SwTrapBlock* block = sw_trap_l1[l1].load(std::memory_order_acquire);
            if (block != nullptr &&
                (block->words[(page >> 6) & 511].load(std::memory_order_acquire) &
                 (u64{1} << (page & 63))) != 0) {
                return true;
            }
        }
        return false;
    }

    /// Whether a read that disarmed a page of [vaddr, vaddr + size) is still flushing it. Asked
    /// after SoftwareReadTrapArmed said no: having seen the bit cleared, it sees the flush too.
    [[nodiscard]] bool SoftwareReadTrapFlushing(u64 vaddr, size_t size) const {
        if (sw_trap_flushing.load(std::memory_order_acquire) == 0) [[likely]] {
            return false;
        }
        vaddr &= 0xffffffffffffULL;
        const u64 page_begin = vaddr >> YUZU_PAGEBITS;
        const u64 page_end = ((vaddr + size - 1) >> YUZU_PAGEBITS) + 1;
        return std::ranges::any_of(sw_trap_flushes, [&](const SwTrapFlush& flush) {
            return flush.page_begin.load(std::memory_order_acquire) < page_end &&
                   page_begin < flush.page_end.load(std::memory_order_acquire);
        });
    }

    void BeginSoftwareTrapFlush(size_t core, u64 vaddr, size_t size) {
        vaddr &= 0xffffffffffffULL;
        sw_trap_flushes[core].page_begin.store(vaddr >> YUZU_PAGEBITS, std::memory_order_release);
        sw_trap_flushes[core].page_end.store(((vaddr + size - 1) >> YUZU_PAGEBITS) + 1,
                                             std::memory_order_release);
        sw_trap_flushing.fetch_add(1, std::memory_order_seq_cst);
    }

    void EndSoftwareTrapFlush(size_t core) {
        sw_trap_flushes[core].page_end.store(0, std::memory_order_release);
        sw_trap_flushing.fetch_sub(1, std::memory_order_release);
    }

    /// Whether a read of rasterizer cached memory has to ask the GPU for its data. Without
    /// software read traps every one does. The order matters: a disarmed trap has published its
    /// flush.
    [[nodiscard]] bool CachedReadMustFlush(u64 vaddr, size_t size) {
        if (!SoftwareReadTrapsEnabled() || SoftwareReadTrapArmed(vaddr, size) ||
            SoftwareReadTrapFlushing(vaddr, size)) {
            return true;
        }
        const bool stale = TrapCheck() && SoftwareTrapCheck(vaddr, size);
        return stale || (Common::Nx2TestFixes::TrapOrdered() && system.GPU().OrderedReads());
    }

    /// EDEN_NX2_TRAP_CHECK for software read traps: a read no trap caught, looked at without
    /// locks unless a cache may hold newer data. Returns whether to flush it after all.
    bool SoftwareTrapCheck(u64 vaddr, size_t size) {
        const u8* const p = GetPointerImpl(
            vaddr, []() {}, []() {});
        if (p == nullptr || size == 0) {
            return false;
        }
        static thread_local Common::ScratchBuffer<u32> scratch;
        bool flush = false;
        auto& gpu = system.GPU();
        system.Host1x().MemoryManager().ApplyOpOnPointer(p, scratch, [&](DAddr address) {
            const u32 held =
                gpu.Nx2MayHoldNewerData(address, size) ? gpu.Nx2NewerDataHeld(address, size) : 0;
            // Written since the traps were looked at: they caught it.
            if (held != 0 &&
                (SoftwareReadTrapArmed(vaddr, size) || SoftwareReadTrapFlushing(vaddr, size))) {
                flush = true;
                return;
            }
            NoteTrapCheck(vaddr, address, size, held);
            flush |= held != 0 && TrapCheckMode() != 2;
        });
        return flush;
    }

    void DisarmSoftwareReadTraps(u64 vaddr, size_t size) {
        if (size == 0 || !sw_trap_any.load(std::memory_order_acquire)) {
            return;
        }
        vaddr &= 0xffffffffffffULL;
        const u64 first_page = vaddr >> YUZU_PAGEBITS;
        const u64 page_end = ((vaddr + size - 1) >> YUZU_PAGEBITS) + 1;
        constexpr u64 bucket_page_shift = Common::Nx2Reactive::SwTrapBucketShift - YUZU_PAGEBITS;
        u64 bumped_before_mask = 0;
        u64 cleared_mask = 0;
        u64 page = first_page;
        while (page < page_end) {
            const u64 l1 = page >> SwTrapL2Shift;
            if (l1 >= SwTrapL1Count) {
                break;
            }
            SwTrapBlock* block = sw_trap_l1[l1].load(std::memory_order_acquire);
            const u64 word_idx = (page >> 6) & 511;
            const u64 bit = page & 63;
            const u64 take = (std::min)(page_end - page, u64{64} - bit);
            if (block != nullptr) {
                const u64 mask = take == 64 ? ~u64{0} : ((u64{1} << take) - 1) << bit;
                if ((block->words[word_idx].load(std::memory_order_relaxed) & mask) != 0) {
                    if (bumped_before_mask == 0) {
                        Common::Nx2Reactive::g_sw_trap_disarm_any.fetch_add(
                            1, std::memory_order_seq_cst);
                    }
                    const size_t bucket = static_cast<size_t>(
                        (page >> bucket_page_shift) & (Common::Nx2Reactive::SwTrapBucketCount - 1));
                    const u64 bucket_bit = u64{1} << bucket;
                    if ((bumped_before_mask & bucket_bit) == 0) {
                        bumped_before_mask |= bucket_bit;
                        Common::Nx2Reactive::g_sw_trap_disarm_buckets[bucket].fetch_add(
                            1, std::memory_order_seq_cst);
                    }
                    const u64 prev =
                        block->words[word_idx].fetch_and(~mask, std::memory_order_seq_cst);
                    if ((prev & mask) != 0) {
                        cleared_mask |= bucket_bit;
                    }
                }
            }
            page += take;
        }
        if (cleared_mask != 0) {
            while (cleared_mask != 0) {
                const size_t bucket = static_cast<size_t>(std::countr_zero(cleared_mask));
                cleared_mask &= cleared_mask - 1;
                Common::Nx2Reactive::g_sw_trap_disarm_buckets[bucket].fetch_add(
                    1, std::memory_order_seq_cst);
            }
            Common::Nx2Reactive::g_sw_trap_disarm_any.fetch_add(1, std::memory_order_seq_cst);
        }
    }

    void ClearSoftwareReadTraps() {
        std::scoped_lock lk{sw_trap_alloc_mutex};
        Common::Nx2Reactive::g_sw_trap_clear_gen.fetch_add(1, std::memory_order_seq_cst);
        for (auto& block : sw_trap_blocks) {
            for (auto& word : block->words) {
                word.store(0, std::memory_order_relaxed);
            }
        }
        sw_trap_any.store(false, std::memory_order_release);
        Common::Nx2Reactive::g_sw_trap_clear_gen.fetch_add(1, std::memory_order_seq_cst);
    }

    void RasterizerArmReadTraps(u64 vaddr, u64 size) {
        if (vaddr == 0 || size == 0 || !AddressSpaceContains(*current_page_table, vaddr, size)) {
            return;
        }
        if (SoftwareReadTrapsEnabled()) {
            ArmSoftwareReadTraps(vaddr, size);
            return;
        }
        if (!ReadTrapsEnabled()) {
            return;
        }
        const u64 page_end = ((vaddr + size - 1) >> YUZU_PAGEBITS) + 1;
        std::scoped_lock lk{read_trap_mutex};
        // A new generation makes reads that hit a cached read area flush again, and keeps a read
        // that is already flushing from disarming what is armed after it started.
        u64 generation = 0;
        u64 run_begin = 0;
        u64 run_pages = 0;
        const auto protect_run = [&] {
            if (run_pages > 0) {
                host_buffer->Protect(run_begin << YUZU_PAGEBITS, run_pages << YUZU_PAGEBITS,
                                     Common::MemoryPermission{});
                run_pages = 0;
            }
        };
        for (u64 page = vaddr >> YUZU_PAGEBITS; page != page_end; ++page) {
            if (std::as_const(current_page_table->entries)[page].Type() !=
                Common::PageType::RasterizerCachedMemory) {
                protect_run();
                continue;
            }
            if (generation == 0) {
                generation = read_traps.NewGeneration();
            }
            read_traps.Arm(page, generation);
            if (!trap_check_open.empty()) [[unlikely]] {
                trap_check_open.erase(page);
            }
            if (run_pages == 0) {
                run_begin = page;
            }
            ++run_pages;
        }
        protect_run();
    }

    /// A slow-path read of a cached page has been flushed: traps armed up to flushed_generation
    /// have done their job. Later ones belong to GPU writes the flush may have missed.
    void DisarmReadTraps(u64 vaddr, size_t size, u64 flushed_generation) {
        if (read_traps.Empty()) {
            return;
        }
        std::scoped_lock lk{read_trap_mutex};
        const u64 page_end = ((vaddr + size - 1) >> YUZU_PAGEBITS) + 1;
        // Still cached pages (this read came through the rasterizer path) keep writes trapped,
        // one Protect for each run of them.
        u64 run_begin = 0;
        u64 run_pages = 0;
        const auto protect_run = [&] {
            if (run_pages > 0) {
                host_buffer->Protect(run_begin << YUZU_PAGEBITS, run_pages << YUZU_PAGEBITS,
                                     Common::MemoryPermission::Read);
                run_pages = 0;
            }
        };
        const bool check = TrapCheck();
        read_traps.Disarm(vaddr >> YUZU_PAGEBITS, page_end, flushed_generation, [&](u64 page) {
            if (std::as_const(current_page_table->entries)[page].Type() !=
                Common::PageType::RasterizerCachedMemory) {
                return;
            }
            if (check) [[unlikely]] {
                // Readable from here on without the check: kept unreadable to see its reads.
                trap_check_open.insert(page);
                return;
            }
            if (run_pages == 0 || page != run_begin + run_pages) {
                protect_run();
                run_begin = page;
            }
            ++run_pages;
        });
        protect_run();
    }

    /// The buffer cache copied the GPU writes in this range back to guest memory, and the GPU
    /// has not written it since (BufferCache::PopAsyncBuffers holds its lock across both).
    void RasterizerDisarmReadTraps(u64 vaddr, u64 size) {
        if (vaddr == 0 || size == 0 || !AddressSpaceContains(*current_page_table, vaddr, size)) {
            return;
        }
        if (SoftwareReadTrapsEnabled()) {
            DisarmSoftwareReadTraps(vaddr, size);
            return;
        }
        if (!ReadTrapsEnabled()) {
            return;
        }
        DisarmReadTraps(vaddr, size, ~0ULL);
    }

    /**
     * Maps a region of pages as a specific type.
     *
     * @param page_table The page table to use to perform the mapping.
     * @param base       The base address to begin mapping at.
     * @param size       The total size of the range in bytes.
     * @param target     The target address to begin mapping from.
     * @param type       The page type to map the memory as.
     */
    void MapPages(Common::PageTable& page_table, Common::ProcessAddress base_address, u64 size,
                  Common::PhysicalAddress target, Common::PageType type) {
        auto base = GetInteger(base_address);

        LOG_DEBUG(HW_Memory, "Mapping {:016X} onto {:016X}-{:016X}", GetInteger(target),
                  base * YUZU_PAGESIZE, (base + size) * YUZU_PAGESIZE);

        const auto end = base + size;
        ASSERT_MSG(end <= page_table.entries.size(), "out of range mapping at {:016X}", base + page_table.entries.size());

        if (!target) {
            ASSERT_MSG(type != Common::PageType::Memory,
                       "Mapping memory page without a pointer @ {:016x}", base * YUZU_PAGESIZE);

            page_table.entries.ZeroRegion(base, end);
        } else {
            u64 mapping_id = block_count.load(std::memory_order_relaxed);
            constexpr u64 exhausted_count =
                u64{Common::PageTable::PageEntryData::INVALID_BLOCK_ID} + 1;
            while (mapping_id < exhausted_count &&
                   !block_count.compare_exchange_weak(mapping_id, mapping_id + 1,
                                                      std::memory_order_relaxed)) {
            }
            const u16 current_block =
                Common::PageTable::PageEntryData::BlockIdForMapping(mapping_id);

            page_table.entries.CommitRegion(base, end);
            while (base != end) {
                auto host_ptr = reinterpret_cast<u64>(system.DeviceMemory().GetPointer<u8>(target)) - (base << YUZU_PAGEBITS);;
                auto& entry = page_table.entries.GetUnchecked(base);

                entry.Store(false, type, current_block, host_ptr);
                ASSERT_MSG(page_table.entries[base].Pointer(),
                           "memory mapping base yield a nullptr within the table");

                base += 1;
                target += YUZU_PAGESIZE;
            }
        }
    }

    template<typename F, typename G>
    [[nodiscard]] u8* GetPointerImpl(u64 vaddr, F&& on_unmapped, G&& on_rasterizer) const {
        // AARCH64 masks the upper 16 bit of all memory accesses
        vaddr &= 0xffffffffffffULL;
        if (AddressSpaceContains(*current_page_table, vaddr, 1)) [[likely]] {
            // Avoid adding any extra logic to this fast-path block
            const auto raw = current_page_table->entries[vaddr >> YUZU_PAGEBITS].Raw();
            if (auto pointer = Common::PageTable::PageEntryData::ExtractPointer(raw); pointer) [[likely]] {
                return reinterpret_cast<u8*>(pointer + vaddr);
            } else {
                switch (static_cast<Common::PageType>(raw.type)) {
                case Common::PageType::Memory:
                    ASSERT_MSG(false, "Mapped memory page without a pointer @ {:#016x}", vaddr);
                    return nullptr;
                case Common::PageType::DebugMemory:
                    return GetPointerFromDebugMemory(vaddr);
                case Common::PageType::RasterizerCachedMemory: {
                    u8* const host_ptr{GetPointerFromRasterizerCachedMemory(vaddr)};
                    on_rasterizer();
                    return host_ptr;
                }
                case Common::PageType::Unmapped: [[unlikely]] {
                    on_unmapped();
                    return nullptr;
                }
                default:
                    UNREACHABLE();
                }
                return nullptr;
            }
        } else {
            on_unmapped();
            return nullptr;
        }
    }

    [[nodiscard]] u8* GetPointer(const Common::ProcessAddress vaddr) const {
        return GetPointerImpl(
            GetInteger(vaddr),
            [vaddr]() {
                LOG_ERROR(HW_Memory, "Unmapped GetPointer @ {:#016x}", GetInteger(vaddr));
            },
            []() {});
    }

    [[nodiscard]] u8* GetPointerSilent(const Common::ProcessAddress vaddr) const {
        return GetPointerImpl(
            GetInteger(vaddr), []() {}, []() {});
    }

    /// @brief Reads a particular data type out of memory at the given virtual address.
    /// @param vaddr The virtual address to read the data type from.
    /// @tparam T The data type to read out of memory.
    /// @returns The instance of T read from the specified virtual address.
    template <typename T>
    inline T Read(Common::ProcessAddress vaddr) noexcept requires(std::is_trivially_copyable_v<T>) {
        const u64 addr = GetInteger(vaddr);
        if (auto const ptr = GetPointerImpl(addr, [addr]() {
            // A guest spinning on a bad pointer reads unmapped memory tens of thousands of times
            // a second: keep the first ones and then a sample.
            static std::atomic<u64> unmapped_reads{};
            if (const u64 count = unmapped_reads.fetch_add(1); count < 1000 || count % 100000 == 0) {
                LOG_ERROR(HW_Memory, "Unmapped Read{} @ {:#016x} (#{})", sizeof(T) * 8, addr, count);
            }
            ++UnmappedReadFlag();
        }, [&]() {
            if (CachedReadMustFlush(addr, sizeof(T))) {
                HandleRasterizerDownload(addr, sizeof(T));
            }
        }); ptr) [[likely]] {
            // It may be tempting to rewrite this particular section to use "reinterpret_cast";
            // afterall, it's trivially copyable so surely it can be copied ov- Alignment.
            // Remember, alignment. memcpy() will deal with all the alignment extremely fast.
            T result{};
            std::memcpy(&result, ptr, sizeof(T));
            return result;
        }
        return T{};
    }

    /// @brief Writes a particular data type to memory at the given virtual address.
    /// @param vaddr The virtual address to write the data type to.
    /// @tparam T The data type to write to memory.
    template <typename T>
    inline void Write(Common::ProcessAddress vaddr, const T data) noexcept requires(std::is_trivially_copyable_v<T>) {
        const u64 addr = GetInteger(vaddr);
        bool cached = false;
        if (auto const ptr = GetPointerImpl(addr, [addr, data]() {
            LOG_ERROR(HW_Memory, "Unmapped Write{} @ {:#016x} = {:#016x}", sizeof(T) * 8, addr, u64(data));
        }, [&]() {
            cached = true;
            HandleRasterizerWrite(addr, sizeof(T));
        }); ptr) [[likely]] {
            std::memcpy(ptr, &data, sizeof(T));
            Common::Nx2PageTrail::Note(Common::Nx2PageTrail::Kind::GuestStore, ptr, sizeof(T));
            if (Common::Nx2TestFixes::StoreAfter()) {
                HandleCachedDuringWrite(addr, sizeof(T), cached);
            }
        }
    }

    template <typename T>
    bool WriteExclusive(Common::ProcessAddress vaddr, const T data, const T expected) {
        bool cached = false;
        u8* const ptr = GetPointerImpl(
            GetInteger(vaddr),
            [vaddr, data]() {
                LOG_ERROR(HW_Memory, "Unmapped WriteExclusive{} @ {:#016x} = {:#016x}",
                          sizeof(T) * 8, GetInteger(vaddr), static_cast<u64>(data));
            },
            [&]() {
                cached = true;
                HandleRasterizerWrite(GetInteger(vaddr), sizeof(T));
            });
        if (ptr) {
            const bool stored =
                Common::AtomicCompareAndSwap(reinterpret_cast<T*>(ptr), data, expected);
            if (stored && Common::Nx2TestFixes::StoreAfter()) {
                HandleCachedDuringWrite(GetInteger(vaddr), sizeof(T), cached);
            }
            return stored;
        }
        return true;
    }

    bool WriteExclusive128(Common::ProcessAddress vaddr, const u128 data, const u128 expected) {
        bool cached = false;
        u8* const ptr = GetPointerImpl(
            GetInteger(vaddr),
            [vaddr, data]() {
                LOG_ERROR(HW_Memory, "Unmapped WriteExclusive128 @ {:#016x} = {:#016x}{:016X}",
                          GetInteger(vaddr), static_cast<u64>(data[1]), static_cast<u64>(data[0]));
            },
            [&]() {
                cached = true;
                HandleRasterizerWrite(GetInteger(vaddr), sizeof(u128));
            });
        if (ptr) {
            const bool stored =
                Common::AtomicCompareAndSwap(reinterpret_cast<u64*>(ptr), data, expected);
            if (stored && Common::Nx2TestFixes::StoreAfter()) {
                HandleCachedDuringWrite(GetInteger(vaddr), sizeof(u128), cached);
            }
            return stored;
        }
        return true;
    }

    void HandleRasterizerDownload(VAddr v_address, size_t size) {
        const auto* p = GetPointerImpl(
            v_address, []() {}, []() {});
        constexpr size_t sys_core = Core::Hardware::NUM_CPU_CORES - 1;
        // Any other calls threads go to syscore (their id is past the cores: up to 255).
        const size_t core = Core::HostCoreSlot(system.GetCurrentHostThreadID());
        if (Common::Nx2Reactive::StatsEnabled()) [[unlikely]] {
            Common::Nx2Reactive::CountSlowRead(core);
        }
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        // Guard on sys_core (its read area and scratch buffer are shared);
        if (core == sys_core) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == sys_core) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };
        const u64 generation = read_traps.Generation();
        auto& current_area = rasterizer_read_areas[core];
        // An area holds until a trap is armed and, with ordered reads, until GPU work is queued
        // (the area was flushed behind the work queued before it).
        const u64 work_epoch = system.GPU().ReadAreaEpoch();
        if (read_area_generations[core] != generation || read_area_work_epochs[core] != work_epoch) {
            current_area = {};
            read_area_generations[core] = generation;
            read_area_work_epochs[core] = work_epoch;
        }
        // EDEN_NX2_READ_LATCH_AGE: the cached area is forgotten at each aging step, so this
        // core's reads reach GetFlushArea again (the epoch stays 0 without the switch).
        if (const u32 epoch = Common::Nx2Reactive::ReadAreaEpoch();
            epoch != rasterizer_read_epochs[core]) [[unlikely]] {
            rasterizer_read_epochs[core] = epoch;
            current_area = {};
        }
        // A trapped read always reaches GetFlushArea: an area cached from another read (an
        // image's, say) does not say this page's buffer data was flushed, and skipping it would
        // disarm the page while the buffer cache still counts it as armed, so later GPU writes
        // there would never trap again.
        const bool sw_trapped =
            SoftwareReadTrapsEnabled() && SoftwareReadTrapArmed(v_address, size);
        // Another core disarmed the page and its flush has not ended: this read flushes too.
        const bool sw_flushing =
            !sw_trapped && SoftwareReadTrapsEnabled() && SoftwareReadTrapFlushing(v_address, size);
        const bool trapped = sw_trapped || sw_flushing ||
                             (!read_traps.Empty() && ReadTrapArmed(v_address, size));
        const bool publish_flush = sw_trapped && Common::Nx2TestFixes::TrapFlushWait();
        if (sw_trapped) {
            // Disarmed before the flush, so a GPU write during it arms the page again. Published
            // first: until the flush ends the page's memory is still old for the other cores.
            if (publish_flush) {
                BeginSoftwareTrapFlush(core, v_address, size);
            }
            DisarmSoftwareReadTraps(v_address, size);
        }
        SCOPE_EXIT {
            if (publish_flush) {
                EndSoftwareTrapFlush(core);
            }
        };
        const u32 check = TrapCheckMode();
        const bool check_open = check != 0 && TrapCheckOpen(v_address, size);
        if (check_open && !trapped) [[unlikely]] {
            u32 held = 0;
            gpu_device_memory->ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
                held |= TrapCheckRead(v_address, address, size);
            });
            if (check == 2 || (check == 3 && held == 0)) {
                return;
            }
        }
        gpu_device_memory->ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
            const DAddr end_address = address + size;
            if (trapped || check_open) {
                current_area = {};
            }
            if (current_area.start_address <= address && end_address <= current_area.end_address)
                [[likely]] {
                return;
            }
            if (publish_flush || sw_flushing) {
                // The trap goes for the whole page: flush all of it, or an image or query
                // elsewhere on the page would be read stale.
                const DAddr page_begin = Common::AlignDown(address, YUZU_PAGESIZE);
                current_area = system.GPU().OnCPURead(
                    page_begin, Common::AlignUp(end_address, YUZU_PAGESIZE) - page_begin);
                return;
            }
            current_area = system.GPU().OnCPURead(address, size);
        });
        // Only once every device alias is flushed (or inside an area flushed after this
        // generation's traps were armed): a disarmed page is read through fastmem without trapping.
        DisarmReadTraps(v_address, size, generation);
    }

    void HandleRasterizerWrite(VAddr v_address, size_t size) {
        const auto* p = GetPointerImpl(
            v_address, []() {}, []() {});
        constexpr size_t sys_core = Core::Hardware::NUM_CPU_CORES - 1;
        const size_t core = (std::min)(system.GetCurrentHostThreadID(),
                                     sys_core); // any other calls threads go to syscore.
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        // Guard on sys_core;
        if (core == sys_core) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == sys_core) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };
        gpu_device_memory->ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
            auto& current_area = rasterizer_write_areas[core];
            PAddr subaddress = address >> YUZU_PAGEBITS;
            // Performance note:
            // It may not be a good idea to assume accesses are within the same subaddress (i.e same page)
            // It is often the case the games like to access wildly different addresses. Hence why I propose
            // we should let the compiler just do it's thing...
            if (current_area.last_address != subaddress) {
                // Short circuit the need to check for address/size
                auto const do_collection = (address != 0 && size != 0)
                    && system.GPU().OnCPUWrite(address, size);
                if (do_collection) {
                    current_area.last_address = subaddress;
                } else {
                    return;
                }
            }
            gpu_dirty_managers[core].Collect(address, size);
            // A download landing here off the GPU thread may have looked at the collected
            // writes before this one: its bytes would land over the ones stored after this.
            VideoCore::DownloadLanding::Await(address, size);
        });
    }

    /// A block write to a page the GPU did not cache when it started: the GPU thread may have
    /// started caching it (uploading it) meanwhile, where a guest store would have trapped.
    /// The fence pairs with the one in RasterizerMarkRegionCached: without both, this thread can
    /// read the page as not cached while its bytes are still in its store buffer, and the GPU
    /// thread can mark it cached and upload the old bytes, so neither sees the other's store.
    /// STORE_AFTER: single stores too. A page holding GPU data stays cached and only the 64-byte
    /// blocks collected are copied in (BufferCache::CachedWriteMemory): the last store to a block,
    /// collected before its bytes landed, was lost for good.
    void HandleCachedDuringWrite(VAddr v_address, size_t size, bool report_unwatched = true) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (std::as_const(current_page_table->entries)[v_address >> YUZU_PAGEBITS].Type() ==
                Common::PageType::RasterizerCachedMemory) {
            HandleRasterizerWrite(v_address, size);
        } else if (report_unwatched && Common::Nx2TestFixes::BlockWriteAll()) {
            ReportUnwatchedWrite(v_address, size);
        }
    }

    /// BLOCK_WRITE_ALL: a write to a page the GPU has written and does not watch. What the buffer
    /// cache still holds as GPU-written there would land over it later.
    void ReportUnwatchedWrite(VAddr v_address, size_t size) {
        if (!Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
            return;
        }
        const u8* const p = GetPointerImpl(v_address, [] {}, [] {});
        if (p == nullptr) {
            return;
        }
        constexpr size_t sys_core = Core::Hardware::NUM_CPU_CORES - 1;
        const size_t core = (std::min)(system.GetCurrentHostThreadID(), sys_core);
        if (!gpu_device_memory) {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        std::unique_lock sys_lock{sys_core_guard, std::defer_lock};
        if (core == sys_core) {
            sys_lock.lock();
        }
        DAddr missed = 0;
        u32 mappings = 0;
        gpu_device_memory->ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
            ++mappings;
            if (!Tegra::Nx2IsGpuWritten(address) || !system.GPU().OnCPUWrite(address, size)) {
                return;
            }
            gpu_dirty_managers[core].Collect(address, size);
            VideoCore::DownloadLanding::Await(address, size);
            missed = address;
        });
        if (missed == 0) {
            return;
        }
        // The buffer cache counts the page as watched and GPU-written.
        static std::atomic<u64> count{};
        if (const u64 number = ++count; number <= 16 || std::has_single_bit(number)) {
            const bool watched = std::as_const(current_page_table->entries)[v_address >> YUZU_PAGEBITS]
                                     .Type() == Common::PageType::RasterizerCachedMemory;
            LOG_WARNING(HW_Memory,
                        "Guest write {:#x}+{:#x} (device {:#x}) missed the GPU's watch: watched {} "
                        "times, {} device mappings, page {} now ({} so far); page: {}",
                        v_address, size, missed, gpu_device_memory->WatchCount(missed), mappings,
                        watched ? "watched" : "not watched", number,
                        Common::Nx2PageTrail::Describe(p));
        }
    }

    /// A block write goes through the backing memory, which never traps: between the notify
    /// before it and the bytes landing, the GPU thread may upload the range and track it again,
    /// keeping the old bytes as current. Telling it again once they are in place has it upload
    /// them again. Any size has that window, a 16-byte write too.
    /// EDEN_NX2_BLOCK_WRITE_AFTER=0: only before the write, as before.
    static bool BlockWriteAfter() {
        static const bool enabled = [] {
            const char* value = std::getenv("EDEN_NX2_BLOCK_WRITE_AFTER");
            return value == nullptr || value[0] != '0';
        }();
        return enabled;
    }

    struct GPUDirtyState {
        PAddr last_address;
    };

    void InvalidateGPUMemory(u8* p, size_t size) {
        constexpr size_t sys_core = Core::Hardware::NUM_CPU_CORES - 1;
        const size_t core = (std::min)(system.GetCurrentHostThreadID(),
                                     sys_core); // any other calls threads go to syscore.
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        // Guard on sys_core;
        if (core == sys_core) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == sys_core) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };
        auto& gpu = system.GPU();
        gpu_device_memory->ApplyOpOnPointer(
            p, scratch_buffers[core], [&](DAddr address) { gpu.InvalidateRegion(address, size, true); });
    }

    Core::System& system;
    Tegra::MaxwellDeviceMemoryManager* gpu_device_memory{};
    Common::PageTable* current_page_table = nullptr;

    std::array<VideoCore::RasterizerDownloadArea, Core::Hardware::NUM_CPU_CORES> rasterizer_read_areas{};
    std::array<u32, Core::Hardware::NUM_CPU_CORES> rasterizer_read_epochs{};
    std::array<u64, Core::Hardware::NUM_CPU_CORES> read_area_work_epochs{};
    std::array<u64, Core::Hardware::NUM_CPU_CORES> read_area_generations{};
    ReadTraps read_traps;
    std::mutex read_trap_mutex;
    struct SwTrapBlock {
        std::array<std::atomic<u64>, 512> words{};
    };
    static constexpr u64 SwTrapL2Shift = 15;
    static constexpr u64 SwTrapL1Count = 8192;
    std::array<std::atomic<SwTrapBlock*>, SwTrapL1Count> sw_trap_l1{};
    std::vector<std::unique_ptr<SwTrapBlock>> sw_trap_blocks;
    std::atomic<bool> sw_trap_any{};
    std::mutex sw_trap_alloc_mutex;
    /// The pages each core's read disarmed and is flushing (empty with page_end 0).
    struct alignas(64) SwTrapFlush {
        std::atomic<u64> page_begin{};
        std::atomic<u64> page_end{};
    };
    std::array<SwTrapFlush, Core::Hardware::NUM_CPU_CORES> sw_trap_flushes{};
    std::atomic<u32> sw_trap_flushing{};
    /// EDEN_NX2_TRAP_CHECK: pages a read would have disarmed and left readable, and no GPU write
    /// armed again since. They stay unreadable, so their reads come here to be checked.
    std::set<u64> trap_check_open;
    std::atomic<u64> trap_check_reads{};
    std::atomic<u64> trap_check_stale{};
    std::atomic<u64> trap_check_stale_bytes{};
    std::atomic<u64> trap_check_stale_page{};
    std::atomic<u64> trap_check_stale_other{};
    std::array<GPUDirtyState, Core::Hardware::NUM_CPU_CORES> rasterizer_write_areas{};
    std::array<Common::ScratchBuffer<u32>, Core::Hardware::NUM_CPU_CORES> scratch_buffers{};
    std::span<Core::GPUDirtyMemoryManager> gpu_dirty_managers;
    std::mutex sys_core_guard;
#ifdef __ANDROID__
    std::optional<Common::HeapTracker> heap_tracker;
    Common::HeapTracker* host_buffer{};
#else
    Common::HostMemory* host_buffer{};
#endif
    std::atomic<u64> block_count = 0;
};

Memory::Memory(Core::System& system_) : system{system_} {
    Reset();
}

Memory::~Memory() = default;

void Memory::Reset() {
    impl = std::make_unique<Impl>(system);
}

void Memory::SetCurrentPageTable(Kernel::KProcess& process) {
    impl->SetCurrentPageTable(process);
}

void Memory::MapMemoryRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                             Common::PhysicalAddress target, Common::MemoryPermission perms,
                             bool separate_heap) {
    impl->MapMemoryRegion(page_table, base, size, target, perms, separate_heap);
}

void Memory::UnmapRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                         bool separate_heap) {
    impl->UnmapRegion(page_table, base, size, separate_heap);
}

void Memory::ProtectRegion(Common::PageTable& page_table, Common::ProcessAddress vaddr, u64 size,
                           Common::MemoryPermission perms) {
    impl->ProtectRegion(page_table, GetInteger(vaddr), size, perms);
}

bool Memory::IsValidVirtualAddress(const Common::ProcessAddress vaddr) const {
    const auto& page_table = *impl->current_page_table;
    const size_t page = vaddr >> YUZU_PAGEBITS;
    if (page >= page_table.entries.size()) {
        return false;
    }
    const auto [pointer, type, _] = page_table.entries[page].PointerTypeBlock();
    return pointer != 0 || type == Common::PageType::RasterizerCachedMemory ||
           type == Common::PageType::DebugMemory;
}

bool Memory::IsValidVirtualAddressRange(Common::ProcessAddress base, u64 size) const {
    Common::ProcessAddress end = base + size;
    Common::ProcessAddress page = Common::AlignDown(GetInteger(base), YUZU_PAGESIZE);

    for (; page < end; page += YUZU_PAGESIZE) {
        if (!IsValidVirtualAddress(page)) {
            return false;
        }
    }

    return true;
}

u8* Memory::GetPointer(Common::ProcessAddress vaddr) {
    return impl->GetPointer(vaddr);
}

u8* Memory::GetPointerSilent(Common::ProcessAddress vaddr) {
    return impl->GetPointerSilent(vaddr);
}

const u8* Memory::GetPointer(Common::ProcessAddress vaddr) const {
    return impl->GetPointer(vaddr);
}

u8 Memory::Read8(const Common::ProcessAddress addr) {
    return impl->Read8(addr);
}

u16 Memory::Read16(const Common::ProcessAddress addr) {
    return impl->Read16(addr);
}

u32 Memory::Read32(const Common::ProcessAddress addr) {
    return impl->Read32(addr);
}

bool Memory::Read32Acquire(const Common::ProcessAddress addr, u32& value) {
    return impl->Read32Acquire(addr, value);
}

u64 Memory::Read64(const Common::ProcessAddress addr) {
    return impl->Read64(addr);
}

void Memory::Write8(Common::ProcessAddress addr, u8 data) {
    impl->Write8(addr, data);
}

void Memory::Write16(Common::ProcessAddress addr, u16 data) {
    impl->Write16(addr, data);
}

void Memory::Write32(Common::ProcessAddress addr, u32 data) {
    impl->Write32(addr, data);
}

void Memory::Write64(Common::ProcessAddress addr, u64 data) {
    impl->Write64(addr, data);
}

bool Memory::WriteExclusive8(Common::ProcessAddress addr, u8 data, u8 expected) {
    return impl->WriteExclusive8(addr, data, expected);
}

bool Memory::WriteExclusive16(Common::ProcessAddress addr, u16 data, u16 expected) {
    return impl->WriteExclusive16(addr, data, expected);
}

bool Memory::WriteExclusive32(Common::ProcessAddress addr, u32 data, u32 expected) {
    return impl->WriteExclusive32(addr, data, expected);
}

bool Memory::WriteExclusive64(Common::ProcessAddress addr, u64 data, u64 expected) {
    return impl->WriteExclusive64(addr, data, expected);
}

bool Memory::WriteExclusive128(Common::ProcessAddress addr, u128 data, u128 expected) {
    return impl->WriteExclusive128(addr, data, expected);
}

std::string Memory::ReadCString(Common::ProcessAddress vaddr, std::size_t max_length) {
    return impl->ReadCString(vaddr, max_length);
}

bool Memory::ReadBlock(const Common::ProcessAddress src_addr, void* dest_buffer,
                       const std::size_t size) {
    return impl->ReadBlockImpl(src_addr, dest_buffer, size, false);
}

bool Memory::ReadBlockUnsafe(const Common::ProcessAddress src_addr, void* dest_buffer,
                             const std::size_t size) {
    return impl->ReadBlockImpl(src_addr, dest_buffer, size, true);
}

const u8* Memory::GetSpan(const VAddr src_addr, const std::size_t size) const {
    return impl->GetSpan(src_addr, size);
}

u8* Memory::GetSpan(const VAddr src_addr, const std::size_t size) {
    return impl->GetSpan(src_addr, size);
}

bool Memory::WriteBlock(const Common::ProcessAddress dest_addr, const void* src_buffer,
                        const std::size_t size) {
    return impl->WriteBlockImpl(dest_addr, src_buffer, size, false);
}

bool Memory::WriteBlockUnsafe(const Common::ProcessAddress dest_addr, const void* src_buffer,
                              const std::size_t size) {
    return impl->WriteBlockImpl(dest_addr, src_buffer, size, true);
}

bool Memory::CopyBlock(Common::ProcessAddress dest_addr, Common::ProcessAddress src_addr,
                       const std::size_t size) {
    return impl->CopyBlock(dest_addr, src_addr, size);
}

bool Memory::ZeroBlock(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->ZeroBlock(dest_addr, size);
}

void Memory::SetGPUDirtyManagers(std::span<Core::GPUDirtyMemoryManager> managers) {
    impl->gpu_dirty_managers = managers;
}

Result Memory::InvalidateDataCache(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->InvalidateDataCache(dest_addr, size);
}

Result Memory::StoreDataCache(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->StoreDataCache(dest_addr, size);
}

Result Memory::FlushDataCache(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->FlushDataCache(dest_addr, size);
}

void Memory::RasterizerMarkRegionCached(Common::ProcessAddress vaddr, u64 size, bool cached) {
    impl->RasterizerMarkRegionCached(GetInteger(vaddr), size, cached);
}

void Memory::RasterizerArmReadTraps(Common::ProcessAddress vaddr, u64 size) {
    impl->RasterizerArmReadTraps(GetInteger(vaddr), size);
}

void Memory::RasterizerDisarmReadTraps(Common::ProcessAddress vaddr, u64 size) {
    impl->RasterizerDisarmReadTraps(GetInteger(vaddr), size);
}

void Memory::MarkRegionDebug(Common::ProcessAddress vaddr, u64 size, bool debug) {
    impl->MarkRegionDebug(GetInteger(vaddr), size, debug);
}

bool Memory::InvalidateNCE(Common::ProcessAddress vaddr, size_t size) {
    [[maybe_unused]] bool mapped = true;
    [[maybe_unused]] bool rasterizer = false;

    u8* const ptr = impl->GetPointerImpl(
        GetInteger(vaddr),
        [&] {
            LOG_ERROR(HW_Memory, "Unmapped InvalidateNCE for {} bytes @ {:#x}", size,
                      GetInteger(vaddr));
            mapped = false;
        },
        [&] { rasterizer = true; });
    if (rasterizer) {
        impl->InvalidateGPUMemory(ptr, size);
    }

#ifdef __ANDROID__
    if (!rasterizer && mapped) {
        impl->host_buffer->DeferredMapSeparateHeap(GetInteger(vaddr));
    }
#endif

    return mapped && ptr != nullptr;
}

bool Memory::InvalidateSeparateHeap(void* fault_address) {
#ifdef __ANDROID__
    return impl->host_buffer->DeferredMapSeparateHeap(static_cast<u8*>(fault_address));
#else
    return false;
#endif
}

} // namespace Core::Memory
