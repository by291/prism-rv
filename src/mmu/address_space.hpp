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
//   - Per-4-KiB-page atomic hart bitmask (`MarkCodePage`, `UnmarkCodePage`,
//     `CodePageHartMask`, `IsCodePage`, `ClearAllCodePages`) providing O(1)
//     lock-free detection of DRAM pages currently backed by translated blocks
//     (`TB`s) across up to 32 harts so guest stores/DMA invalidate stale JIT
//     code on every affected hart without silently executing old translations.
//
// ARCHITECTURAL INVARIANTS:
// 1. Every physical address check (`DramHostPtr`, MMIO bounds) uses
//    overflow-safe `offset <= size - len` arithmetic so high 64-bit physical
//    addresses near `UINT64_MAX` can never wrap past bounds.
// 2. Only `1`, `2`, `4`, and `8`-byte widths are valid for `ReadPhys` and
//    `WritePhys`; little-endian byte order is preserved via `std::memcpy`.
// 3. Code-page tracking operates at 4 KiB (`kPageSize`) physical granularity:
//    bit `h` of `code_page_harts_[page_idx]` is 1 iff Hart `h` currently holds
//    at least one compiled TB touching that physical DRAM page. All updates
//    use lock-free `std::atomic<uint32_t>` operations (`acq_rel`/`acquire`).
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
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
  // Rejects zero-size/wrapping ranges as well as regions overlapping DRAM or
  // any previously registered MMIO window (`ErrorCode::INVALID_ARGUMENT`).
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

  // Side-effect-free physical read for debuggers: behaves identically to
  // `ReadPhys` on DRAM, and dispatches `Device::Peek` on MMIO regions so
  // inspecting UART/PLIC addresses never mutates device state.
  bool PeekPhys(uint64_t paddr, uint8_t size, uint64_t& out);

  // Writes the low `size` (`1`, `2`, `4`, or `8`) little-endian bytes of `val`
  // to physical address `paddr`. Returns `false` if unmapped or `size` is
  // unsupported.
  bool WritePhys(uint64_t paddr, uint8_t size, uint64_t val);

  // Dedicated bit in `code_page_harts_` reserved for `SharedTbStore` residency
  // (bits `0..7` track per-hart local vaddr/JumpCache residency). Keeping bit 31
  // set while any live shared TB spans a page ensures `IsCodePage()` never drops
  // to `false` when individual harts unmark their own bit during `DrainPendingSmc`.
  static constexpr uint32_t kSharedCodePageBit = 31U;

  // Marks the 4 KiB physical DRAM page containing `paddr` as holding compiled
  // guest code for `hart_id` (or `kSharedCodePageBit`). Returns `true` iff the
  // page's bitmask transitioned from `0 -> nonzero` (indicating remote harts may
  // hold cached `SoftTlbEntry::write_tag` entries that must be shot down under SMP).
  bool MarkCodePage(uint64_t paddr, uint32_t hart_id = 0U);

  // Clears `hart_id`'s code-page marker for the single 4 KiB physical DRAM page
  // containing `paddr` after all of that hart's TBs on the page are invalidated.
  void UnmarkCodePage(uint64_t paddr, uint32_t hart_id = 0U) noexcept;

  // Returns the atomic bitmask of harts that currently hold compiled TBs on the
  // 4 KiB physical DRAM page containing `paddr` (0 if unmapped or unmarked).
  uint32_t CodePageHartMask(uint64_t paddr) const noexcept;

  // Returns `true` if any hart currently marks the 4 KiB physical DRAM page
  // containing `paddr` as a compiled code page.
  bool IsCodePage(uint64_t paddr) const;

  // Clears `hart_id`'s code-page bit across all DRAM pages (typically after
  // flushing that hart's entire JIT translation-block cache).
  void ClearAllCodePages(uint32_t hart_id = 0U);

  // Zero-fills all guest DRAM bytes and clears every hart's code-page tracking
  // bit across DRAM (used during warm reboot before reloading boot images).
  void ClearDram();

  uint64_t DramBase() const noexcept { return dram_base_; }
  size_t DramSize() const noexcept { return dram_.size(); }

 private:
  bool ReadPhysCore(uint64_t paddr, uint8_t size, uint64_t& out, bool peek);
  const MmioRegion* FindMmioRegion(uint64_t paddr, size_t len) const noexcept;
  bool CodePageIndex(uint64_t paddr, size_t& page_idx) const noexcept;

  uint64_t dram_base_ = 0;
  // `mutable` allows `DramHostPtr(...) const` to hand out writable guest RAM
  // pointers for SoftTLB fast paths and DMA without mutating bus topology.
  mutable std::vector<uint8_t> dram_;

  std::vector<MmioRegion> mmio_regions_;

  // Per-4-KiB-page atomic hart bitmask over `[base_page_, base_page_ + num_pages_)`.
  uint64_t base_page_ = 0;
  size_t num_pages_ = 0;
  std::unique_ptr<std::atomic<uint32_t>[]> code_page_harts_;
};

}  // namespace prism
