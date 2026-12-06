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

// Privilege / `sstatus.SUM` partition index for the 4-bank `SoftTlb`.
// Separating `USER`, `SUPERVISOR`, `SUPERVISOR_SUM`, and `MACHINE` (Bare)
// lets Linux `ecall` -> `sstatus.SUM` (`copy_to_user`) -> `sret` and OpenSBI
// `ecall` -> `mret` transitions switch `cpu.tlb_ptr` (`x21`) in O(1) without
// flushing any cached page translations.
enum class TlbBank : uint8_t {
  USER = 0,            // Sv39 effective data privilege == U.
  SUPERVISOR = 1,      // Sv39 effective data privilege == S with `SUM == 0`.
  SUPERVISOR_SUM = 2,  // Sv39 effective data privilege == S with `SUM == 1`.
  MACHINE = 3,         // Bare physical mapping (`M`-mode or `satp.MODE == Bare`).
};

// Fixed 4-bank x 1024-entry direct-mapped software TLB caching 4 KiB guest RAM pages.
class SoftTlb {
 public:
  static constexpr size_t kSize = 1024;
  static constexpr size_t kIndexMask = kSize - 1U;
  static constexpr size_t kNumBanks = 4;
  static constexpr size_t kSv39BankCount = 3;

  SoftTlb() noexcept;

  // Selects the active bank exposed by `Data()` and single-bank helpers.
  void SetActiveBank(TlbBank bank) noexcept { active_bank_ = bank; }
  TlbBank ActiveBank() const noexcept { return active_bank_; }

  // Invalidates every entry in a single bank (no-op if that bank is already clean).
  void FlushBank(TlbBank bank) noexcept;

  // Invalidates all three Sv39 banks (`USER`, `SUPERVISOR`, `SUPERVISOR_SUM`)
  // while keeping the bare `MACHINE` bank warm across `satp`/`sfence.vma`.
  void FlushSv39() noexcept;

  // Invalidates every entry across all 4 banks.
  void FlushAll() noexcept;

  // Invalidates any cached entry matching the 4 KiB virtual page containing
  // `vaddr` across the Sv39 banks (and the `MACHINE` bank if currently active).
  void FlushVaddr(uint64_t vaddr) noexcept;

  // Clears `write_tag` for the 4 KiB virtual page containing `vaddr` across all
  // 4 banks while preserving `read_tag` and `exec_tag`.
  void InvalidateWriteTag(uint64_t vaddr) noexcept;

  // Unconditionally stores `kInvalidTlbTag` into the `write_tag` slot indexed
  // by `vaddr` across all 4 banks using `std::atomic_ref<uint64_t>` (`release`),
  // preserving `read_tag`, `exec_tag`, and `host_addend`.
  void ClearWriteTagAtomic(uint64_t vaddr) noexcept;

  // Clears `write_tag` across all 4 banks x 1024 entries atomically via
  // `std::atomic_ref` (safe to call from another hart during wait-free SMP
  // Dekker SMC shootdown without touching owner-private tags or `dirty_`).
  void InvalidateAllWriteTags() noexcept;

  // Atomically loads `write_tag` from the active bank for the slot indexed by `vaddr`.
  uint64_t LoadWriteTagAtomic(uint64_t vaddr) noexcept;

  // Installs `read_tag`, `write_tag`, or `exec_tag` into the active bank for
  // the 4 KiB virtual page containing `vaddr`.
  void InstallRead(uint64_t vaddr, uint8_t* page_host_ptr) noexcept;
  void InstallWrite(uint64_t vaddr, uint8_t* page_host_ptr) noexcept;
  void InstallExec(uint64_t vaddr, uint8_t* page_host_ptr) noexcept;

  SoftTlbEntry* Data() noexcept { return banks_[BankIndex(active_bank_)].data(); }
  const SoftTlbEntry* Data() const noexcept { return banks_[BankIndex(active_bank_)].data(); }

  SoftTlbEntry* Data(TlbBank bank) noexcept { return banks_[BankIndex(bank)].data(); }
  const SoftTlbEntry* Data(TlbBank bank) const noexcept { return banks_[BankIndex(bank)].data(); }

  SoftTlbEntry& EntryFor(uint64_t vaddr) noexcept {
    return banks_[BankIndex(active_bank_)][IndexFor(vaddr)];
  }
  const SoftTlbEntry& EntryFor(uint64_t vaddr) const noexcept {
    return banks_[BankIndex(active_bank_)][IndexFor(vaddr)];
  }

  SoftTlbEntry& EntryFor(TlbBank bank, uint64_t vaddr) noexcept {
    return banks_[BankIndex(bank)][IndexFor(vaddr)];
  }
  const SoftTlbEntry& EntryFor(TlbBank bank, uint64_t vaddr) const noexcept {
    return banks_[BankIndex(bank)][IndexFor(vaddr)];
  }

  static constexpr size_t IndexFor(uint64_t vaddr) noexcept {
    return static_cast<size_t>((vaddr >> kPageShift) & kIndexMask);
  }

  static constexpr size_t BankIndex(TlbBank bank) noexcept { return static_cast<size_t>(bank); }

 private:
  void InstallTag(uint64_t vaddr, uint8_t* page_host_ptr,
                  uint64_t SoftTlbEntry::* tag_field) noexcept;

  alignas(32) std::array<std::array<SoftTlbEntry, kSize>, kNumBanks> banks_{};
  std::array<bool, kNumBanks> dirty_{true, true, true, true};
  TlbBank active_bank_ = TlbBank::MACHINE;
};

}  // namespace prism
