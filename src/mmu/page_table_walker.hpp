#pragma once

// =============================================================================
// mmu/page_table_walker.hpp — RISC-V Sv39/Sv48/Sv57 Page-Table Walker
// =============================================================================
//
// Encapsulates RISC-V Sv39 (3-level), Sv48 (4-level), and Sv57 (5-level)
// virtual-to-physical page-table walking, leaf PTE decoding (`Svpbmt`,
// `Svnapot`, reserved-bit and superpage alignment validation), permission
// enforcement, atomic hardware `A`/`D` update commit (`CommitAdUpdate`), and
// `Zicbom` cache-block translation/permission validation (`CheckCboM`):
//
// PAGED VIRTUAL ADDRESS & PTE BIT LAYOUT (RISC-V Privileged Spec §4.4–§4.6):
//   - Virtual Address (`va_bits` = 39 for Sv39, 48 for Sv48, 57 for Sv57):
//       [63:va_bits] Sign-extension of bit `va_bits - 1` (else Page Fault)
//       9-bit VPN slices per level (`VPN[root_level..0]`, root = 2/3/4)
//       [11:0]       Page offset (12 bits)
//   - Page Table Entry (64-bit, identical across Sv39/Sv48/Sv57):
//       [63]    N (`Svnapot` 64 KiB contiguous leaf flag; level-0 only)
//       [62:61] PBMT (`Svpbmt` page-based memory type; requires `menvcfg.PBMTE`)
//       [60:54] Reserved (MUST be 0; non-zero triggers Page Fault)
//       [53:10] 44-bit PPN
//       [9:8]   RSW (ignored by hardware)
//       [7]     D (Dirty)    [6] A (Accessed)  [5] G (Global)   [4] U (User)
//       [3]     X (Execute)  [2] W (Write)     [1] R (Read)     [0] V (Valid)
//
// LIFETIME & CONCURRENCY INVARIANTS:
// 1. `PageTableWalker` holds non-owning references to `AddressSpace` and the
//    parent `Mmu`'s `on_code_page_write_` callback. Both referenced objects
//    MUST outlive the `PageTableWalker` instance.
// 2. `Walk`, `Translate`, and `CheckCboM` never mutate `CpuState` or `SoftTlb`,
//    keeping address translation strictly decoupled from trap-delivery state
//    and SoftTLB bank caching.
// 3. `ReadPteAtomic` and `CommitAdUpdate` use C++20 `std::atomic_ref<uint64_t>`
//    over 8-byte-aligned DRAM PTEs so concurrent hardware `A`/`D` updates and
//    OS PTE modifications across SMP harts stay data-race-free.
// =============================================================================

#include <cstdint>
#include <functional>
#include <optional>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "mmu/address_space.hpp"

namespace prism {

// Memory operation class governing paged permission checks and fault codes.
enum class AccessType : uint8_t {
  FETCH,
  LOAD,
  STORE,
};

// Output of a single-page virtual-to-physical translation (`Translate`).
struct TranslateResult {
  bool ok = false;
  uint64_t paddr = 0;
  TrapCause fault{};
  bool is_napot = false;
};

// Fine-grained permission and side-effect policy parameterizing `Walk`.
enum class WalkAccessPolicy : uint8_t {
  FETCH,              // Requires `X`; rejects `U` in S-mode regardless of `SUM`; updates `A`.
  LOAD,               // Requires `R || (MXR && X)`; updates `A`.
  STORE,              // Requires `W`; updates `A|D`.
  CBO_READ_OR_WRITE,  // Requires `R || (MXR && X) || W`; never mutates `A`/`D`.
  CBO_WRITE,          // Requires `W`; never mutates `A`/`D`.
  DEBUG,              // Pure address translation; skips permissions, PMP, and `A`/`D` updates.
};

// Result of a pure multi-level page-table walk before final physical PMP check
// and hardware `A`/`D` writeback.
struct PageWalkResult {
  TranslateResult translate{};
  uint64_t pte_addr = 0;
  uint64_t original_pte = 0;
  uint64_t required_ad = 0;
  bool needs_ad_write = false;
};

// RISC-V Sv39/Sv48/Sv57 page-table walker shared by `Mmu` and `GuestMemoryInspector`.
class PageTableWalker {
 public:
  // Constructs a walker bound to `bus` and a long-lived `on_code_page_write`
  // callback reference (owned by `Mmu` and declared before its `walker_` member).
  PageTableWalker(AddressSpace& bus, const std::function<void(uint64_t paddr)>& on_code_page_write,
                  bool smp_mode = false) noexcept;

  // Reject binding a temporary callback to the stored `const&` member.
  PageTableWalker(AddressSpace&, std::function<void(uint64_t paddr)>&&, bool = false) = delete;

  // Performs a pure multi-level Sv39/Sv48/Sv57 walk for `vaddr` under `policy`
  // without checking final physical PMP permissions or committing `A`/`D` bits.
  // Any fault carries `fault_tval` and either `page_fault_code` or
  // `access_fault_code`.
  PageWalkResult Walk(const CpuState& cpu, const CsrBank& csrs, Addr vaddr, WalkAccessPolicy policy,
                      Addr fault_tval, ExceptionCode page_fault_code,
                      ExceptionCode access_fault_code) const;

  // Atomically commits pending hardware `A`/`D` PTE updates for `walk`.
  //
  // Preserves a strict 3-way outcome for callers (including cross-page
  // `Mmu::Store` two-page pre-validation):
  //   - Returns `true` (`retry_walk = false`): update committed (or not needed).
  //   - Returns `false` (`retry_walk = true`): another hart concurrently
  //     mutated non-`A`/`D` PTE bits (`V`/PPN/perms); caller must re-walk.
  //   - Returns `false` (`retry_walk = false`): S-mode PMP write check or
  //     backing physical bus write failed; caller must raise Access Fault.
  bool CommitAdUpdate(const CsrBank& csrs, const PageWalkResult& walk, bool& retry_walk) const;

  // Full architectural translation loop (`Walk` -> final `[paddr, paddr + access_len)`
  // PMP check -> `CommitAdUpdate` with concurrent-PTE retry). Never mutates
  // `CpuState` or `SoftTlb`.
  TranslateResult Translate(const CpuState& cpu, const CsrBank& csrs, Addr vaddr, AccessType access,
                            uint64_t access_len = 1U) const;

  // Validates translation, PTE/PMP permissions, and physical mapping for
  // `Zicbom` (`cbo.clean`, `cbo.flush`, `cbo.inval`) on the 64-byte cache block
  // containing `vaddr`. Returns `std::nullopt` on success, or a
  // `STORE_AMO_{PAGE,ACCESS}_FAULT` with `tval = vaddr` on failure without
  // mutating `CpuState`, `SoftTlb`, or guest PTE `A`/`D` bits.
  std::optional<TrapCause> CheckCboM(const CpuState& cpu, const CsrBank& csrs, Addr vaddr,
                                     bool require_write) const;

 private:
  AddressSpace& bus_;
  const std::function<void(uint64_t paddr)>& on_code_page_write_;
  bool smp_mode_ = false;
};

}  // namespace prism
