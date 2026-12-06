#pragma once

// =============================================================================
// mmu/soft_tlb.hpp — Direct-Mapped Software TLB for ARM64 JIT & Sv39 MMU
// =============================================================================
//
// Defines the fixed 1024-entry direct-mapped `SoftTlb` and its 32-byte
// `SoftTlbEntry` slot layout shared between the C++ Sv39 `Mmu` slow path and
// emitted ARM64 JIT fast paths:
//   - Each `SoftTlbEntry` is `alignas(32)` and exactly 32 bytes so ARM64 JIT
//     code indexes `tlb_ptr + (((vaddr >> 12) & 0x3FF) << 5)` using a single
//     `ubfx` + `add x_entry, x_tlb, x_idx, lsl #5` sequence.
//   - Separate `read_tag`, `write_tag`, and `exec_tag` fields capture page
//     permissions, hardware `A`/`D` readiness, and code-page write protection
//     without extra flag branches on the JIT hot path.
//
// HOST ADDEND & INVALID TAG INVARIANTS:
// 1. Invalid tag sentinel = `kInvalidTlbTag` (`~uint64_t{0}`). Every valid page
//    tag is 4 KiB-aligned (`vaddr & ~kPageMask`, so bits [11:0] are 0 and bit 0
//    is always 0). Because `kInvalidTlbTag` has bit 0 set, `(vaddr & ~0xFFF)
//    == kInvalidTlbTag` is unconditionally false for every possible `vaddr`.
// 2. `host_addend = reinterpret_cast<uintptr_t>(page_host_ptr) - page_vaddr`
//    computed in unsigned `uintptr_t` (modulo 2^64) arithmetic. On a TLB hit,
//    `static_cast<uintptr_t>(vaddr) + host_addend` yields `page_host_ptr +
//    (vaddr & 0xFFF)` directly—even for high-half canonical RISC-V kernel VAs
//    (`0xFFFF'FFFF'8000'0000+`)—allowing single-instruction ARM64 indexed
//    `ldr`/`str` `[x_vaddr, x_addend]`.
// 3. All valid permission tags in one `SoftTlbEntry` share `host_addend` and
//    therefore MUST belong to the exact same `page_vaddr -> page_host_ptr`
//    mapping; installing a colliding page evicts all prior tags in that slot.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "core/types.hpp"

namespace prism {

// Sentinel tag with low bit set; cannot match any 4 KiB-aligned virtual page tag.
inline constexpr uint64_t kInvalidTlbTag = ~uint64_t{0};

// Direct-mapped SoftTLB entry read inline by ARM64 JIT load/store/fetch fast paths.
struct alignas(32) SoftTlbEntry {
  uint64_t read_tag = kInvalidTlbTag;
  uint64_t write_tag = kInvalidTlbTag;
  uint64_t exec_tag = kInvalidTlbTag;
  uintptr_t host_addend = 0;
};

static_assert(std::is_standard_layout_v<SoftTlbEntry>,
              "SoftTlbEntry must remain standard-layout for ARM64 JIT offsetof");
static_assert(std::is_trivially_copyable_v<SoftTlbEntry>,
              "SoftTlbEntry must remain trivially copyable");
static_assert(sizeof(SoftTlbEntry) == 32,
              "SoftTlbEntry must be 32 bytes for ARM64 lsl #5 indexing");
static_assert(alignof(SoftTlbEntry) == 32, "SoftTlbEntry must be 32-byte aligned");
static_assert(offsetof(SoftTlbEntry, read_tag) == 0);
static_assert(offsetof(SoftTlbEntry, write_tag) == 8);
static_assert(offsetof(SoftTlbEntry, exec_tag) == 16);
static_assert(offsetof(SoftTlbEntry, host_addend) == 24);

// Fixed 1024-entry direct-mapped software TLB caching 4 KiB guest RAM pages.
class SoftTlb {
 public:
  static constexpr size_t kSize = 1024;
  static constexpr size_t kIndexMask = kSize - 1U;

  SoftTlb() noexcept;

  // Invalidates every entry in the SoftTLB (e.g., on `satp` switch or `sfence.vma x0`).
  void FlushAll() noexcept;

  // Invalidates any cached entry matching the 4 KiB virtual page containing `vaddr`.
  void FlushVaddr(uint64_t vaddr) noexcept;

  // Clears `write_tag` for the 4 KiB virtual page containing `vaddr` while
  // preserving `read_tag` and `exec_tag` (used when marking a code page).
  void InvalidateWriteTag(uint64_t vaddr) noexcept;

  // Unconditionally stores `kInvalidTlbTag` into the `write_tag` slot indexed
  // by `vaddr` using `std::atomic_ref<uint64_t>` (`release`), preserving
  // `read_tag`, `exec_tag`, and `host_addend`.
  void ClearWriteTagAtomic(uint64_t vaddr) noexcept;

  // Clears `write_tag` across all 1024 entries atomically via `std::atomic_ref`
  // (safe to call from another hart during wait-free SMP SMC shootdown without
  // touching `read_tag`, `exec_tag`, `host_addend`, or `dirty_`).
  void InvalidateAllWriteTags() noexcept;

  // Atomically loads `write_tag` for the slot indexed by `vaddr` (`relaxed`).
  uint64_t LoadWriteTagAtomic(uint64_t vaddr) noexcept;

  // Installs `read_tag`, `write_tag`, or `exec_tag` for the 4 KiB virtual page
  // containing `vaddr`, backed by byte 0 of the host RAM page `page_host_ptr`.
  void InstallRead(uint64_t vaddr, uint8_t* page_host_ptr) noexcept;
  void InstallWrite(uint64_t vaddr, uint8_t* page_host_ptr) noexcept;
  void InstallExec(uint64_t vaddr, uint8_t* page_host_ptr) noexcept;

  SoftTlbEntry* Data() noexcept { return entries_.data(); }
  const SoftTlbEntry* Data() const noexcept { return entries_.data(); }

  SoftTlbEntry& EntryFor(uint64_t vaddr) noexcept { return entries_[IndexFor(vaddr)]; }
  const SoftTlbEntry& EntryFor(uint64_t vaddr) const noexcept { return entries_[IndexFor(vaddr)]; }

  static constexpr size_t IndexFor(uint64_t vaddr) noexcept {
    return static_cast<size_t>((vaddr >> kPageShift) & kIndexMask);
  }

 private:
  void InstallTag(uint64_t vaddr, uint8_t* page_host_ptr,
                  uint64_t SoftTlbEntry::* tag_field) noexcept;

  alignas(32) std::array<SoftTlbEntry, kSize> entries_{};
  bool dirty_ = true;
};

}  // namespace prism
