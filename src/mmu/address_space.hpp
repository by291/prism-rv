#pragma once

// =============================================================================
// mmu/address_space.hpp — Physical Memory Map, DRAM Backing, and Code-Page Set
// =============================================================================
//
// Models the guest physical address space (`AddressSpace`) shared by the Sv39
// MMU, ELF/firmware loaders, VirtIO DMA, and JIT self-modifying-code tracking:
//   - Contiguous host-allocated DRAM region `[dram_base, dram_base + dram_size)`
//     zero-initialized at construction and exposed via overflow-safe
//     `dram_host_ptr(paddr, len)` for SoftTLB fast-path host translation.
//   - Disjoint MMIO regions registered via `register_mmio(base, size, dev)` and
//     dispatched cleanly by `read_phys` / `write_phys` without caching in SoftTLB.
//   - Flat per-4 KiB-page bitmap (`mark_code_page`, `is_code_page`,
//     `clear_all_code_pages`) providing O(1) detection of DRAM pages currently
//     backed by translated blocks (`TB`s) so guest stores/DMA invalidate stale
//     JIT code rather than silently executing old translations.
//
// ARCHITECTURAL INVARIANTS:
// 1. Every physical address check (`dram_host_ptr`, MMIO bounds) uses
//    overflow-safe `offset <= size - len` arithmetic so high 64-bit physical
//    addresses near `UINT64_MAX` can never wrap past bounds.
// 2. Only `1`, `2`, `4`, and `8`-byte widths are valid for `read_phys` and
//    `write_phys`; little-endian byte order is preserved via `std::memcpy`.
// 3. Code-page tracking operates at 4 KiB (`kPageSize`) physical granularity so
//    any write inside a marked page triggers `is_code_page(paddr) == true`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/status.hpp"
#include "devices/device.hpp"

namespace prism {

// Registered memory-mapped I/O window forwarding physical accesses to `dev`.
struct MmioRegion {
    uint64_t base = 0;
    uint64_t size = 0;
    Device* dev = nullptr;
};

// Guest physical bus owning main DRAM, MMIO device windows, and the compiled
// code-page bitmap.
class AddressSpace {
  public:
    static Result<AddressSpace> Create(uint64_t dram_base, size_t dram_size);

    explicit AddressSpace(uint64_t dram_base, size_t dram_size);

    // Attaches a non-null MMIO `Device` covering `[base, base + size)`.
    Status RegisterMmio(uint64_t base, uint64_t size, Device* dev);

    // Returns a host pointer into guest DRAM if `[paddr, paddr + len)` lies
    // completely within DRAM, or `nullptr` otherwise (never returns a pointer
    // for MMIO or unmapped physical addresses).
    uint8_t* DramHostPtr(uint64_t paddr, size_t len) const;

    // Returns `true` if `[paddr, paddr + len)` is backed completely by DRAM or by
    // a single registered MMIO window.
    bool IsPhysMapped(uint64_t paddr, size_t len) const;

    // Reads `size` (`1`, `2`, `4`, or `8`) little-endian bytes from physical
    // address `paddr` into `out` (zero-extended). Returns `false` if unmapped or
    // `size` is unsupported.
    bool ReadPhys(uint64_t paddr, uint8_t size, uint64_t& out);

    // Writes the low `size` (`1`, `2`, `4`, or `8`) little-endian bytes of `val`
    // to physical address `paddr`. Returns `false` if unmapped or `size` is
    // unsupported.
    bool WritePhys(uint64_t paddr, uint8_t size, uint64_t val);

    // Marks the 4 KiB physical DRAM page containing `paddr` as containing
    // translated guest code so writes never bypass invalidation via SoftTLB.
    void MarkCodePage(uint64_t paddr);

    // Clears the compiled code-page marker for the single 4 KiB physical DRAM
    // page containing `paddr` after all TBs on that page have been invalidated.
    // Reused data/stack pages then regain native SoftTLB write fast paths.
    void UnmarkCodePage(uint64_t paddr) noexcept;

    // Returns `true` if the 4 KiB physical DRAM page containing `paddr` is marked
    // as a compiled code page.
    bool IsCodePage(uint64_t paddr) const;

    // Clears all compiled code-page markers (typically after flushing the entire
    // JIT translation-block cache).
    void ClearAllCodePages();

    uint64_t DramBase() const noexcept { return dram_base_; }
    size_t DramSize() const noexcept { return dram_.size(); }

  private:
    const MmioRegion* FindMmioRegion(uint64_t paddr, size_t len) const noexcept;
    bool CodePageSlot(uint64_t paddr, size_t& word_idx, uint64_t& bit_mask) const noexcept;

    uint64_t dram_base_ = 0;
    // `mutable` allows `dram_host_ptr(...) const` to hand out writable guest RAM
    // pointers for SoftTLB fast paths and DMA without mutating bus topology.
    mutable std::vector<uint8_t> dram_;

    std::vector<MmioRegion> mmio_regions_;

    // Flat 1-bit-per-4-KiB-page bitmap over `[base_page_, base_page_ + num_pages_)`.
    uint64_t base_page_ = 0;
    size_t num_pages_ = 0;
    std::vector<uint64_t> code_page_words_;
};

}  // namespace prism
