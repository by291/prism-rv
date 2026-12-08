#pragma once

// =============================================================================
// mmu/mmu.hpp — RISC-V Sv39/Sv48/Sv57 Virtual Memory MMU & Cross-Page Engine
// =============================================================================
//
// Implements RISC-V Sv39 (3-level), Sv48 (4-level), and Sv57 (5-level) address
// translation (`Translate`), SoftTLB-accelerated `Load`/`Store`/`Fetch`,
// precise cross-page unaligned access splitting, MMIO passthrough, and
// self-modifying code (SMC) page tracking:
//
// PAGED VIRTUAL ADDRESS & PTE BIT LAYOUT (RISC-V Privileged Spec §4.4–§4.6):
//   - Virtual Address (`va_bits` = 39 for Sv39, 48 for Sv48, 57 for Sv57):
//       [63:va_bits] Sign-extension of bit `va_bits - 1` (else PageFault)
//       9-bit VPN slices per level (`VPN[root_level..0]`, root = 2/3/4)
//       [11:0]       Page offset (12 bits)
//   - Page Table Entry (64-bit, identical across Sv39/Sv48/Sv57):
//       [63:54] Reserved (MUST be 0; non-zero triggers PageFault)
//       [53:10] 44-bit PPN
//       [9:8]   RSW (ignored by hardware)
//       [7]     D (Dirty)    [6] A (Accessed)  [5] G (Global)   [4] U (User)
//       [3]     X (Execute)  [2] W (Write)     [1] R (Read)     [0] V (Valid)
//
// ARCHITECTURAL INVARIANTS:
// 1. Hardware `A`/`D` updates follow QEMU's default Sv39 hardware A/D behavior:
//    once all checks (`V`, `R/W/X`, `U`/`SUM`/`MXR`, superpage alignment,
//    reserved bits) pass, `A` (and `D` on `Store`) are written back to guest
//    DRAM PTEs if not already set.
// 2. Effective privilege honors `mstatus.MPRV == 1` (`MPP`) for `Load`/`Store`,
//    while `Fetch` ALWAYS uses `cpu.priv` (`MPRV` never applies to fetches).
// 3. Cross-page accesses (`(vaddr & 0xFFF) + size > 0x1000`) split cleanly
//    across both virtual pages; both translations and physical bounds are
//    verified before committing `Store` bytes so a second-page fault never
//    leaves partial writes and reports `tval == second_page_vaddr`.
// 4. Guest RAM pages marked via `bus.IsCodePage(paddr)` NEVER receive a
//    SoftTLB `write_tag`; stores into them invoke `on_code_page_write(page)`.
// =============================================================================

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "core/watchpoint.hpp"
#include "mmu/address_space.hpp"
#include "mmu/soft_tlb.hpp"

namespace prism {

// Memory operation class governing Sv39 permission checks and fault codes.
enum class AccessType : uint8_t {
  FETCH,
  LOAD,
  STORE,
};

// Output of a single-page virtual-to-physical translation (`Mmu::translate`).
struct TranslateResult {
  bool ok = false;
  uint64_t paddr = 0;
  TrapCause fault{};
};

// Output of a side-effect-free instruction fetch (`Mmu::FetchNoTrap`).
struct FetchResult {
  bool ok = false;
  uint64_t value = 0;
  TrapCause fault{};
};

// Translated physical slice(s) written by `Mmu::Store` (1 slice for single-page
// stores, 2 slices for cross-page unaligned stores). Allows callers such as
// `HelperStoreSlow` to invalidate overlapping LR/SC reservations without
// repeating Sv39 page-table translation.
struct StorePhysInfo {
  uint64_t paddr1 = 0;
  uint8_t len1 = 0;
  uint64_t paddr2 = 0;
  uint8_t len2 = 0;
};

// RISC-V Sv39 MMU coordinating `AddressSpace`, `SoftTlb`, and SMC callbacks.
class Mmu {
 public:
  Mmu(AddressSpace& bus, SoftTlb& tlb, std::function<void(uint64_t paddr)> on_code_page_write = {},
      bool smp_mode = false);

  // Translates `vaddr` under current architectural state (`cpu.priv`, `satp`,
  // `mstatus.MPRV`/`MPP`, `sstatus.SUM`/`MXR`, `menvcfg.PBMTE`, and active PMP
  // rules), performing hardware `A`/`D` PTE updates only after both page-table
  // and final `[paddr, paddr + access_len)` PMP checks succeed. Does not
  // populate `SoftTlb` or set `cpu.trap_pending`.
  TranslateResult Translate(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                            AccessType type, size_t access_len = 1U);

  // Performs a `size`-byte (`1`, `2`, `4`, or `8`) guest load, store, or
  // instruction fetch, splitting across 4 KiB page boundaries when unaligned.
  // On failure, sets `cpu.trap_pending = true` and `cpu.pending_trap` and
  // returns `false`.
  bool Load(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t& out);
  bool Store(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t val,
             StorePhysInfo* phys_out = nullptr);
  bool Fetch(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t& out);

  // Zeroes the 64-byte cache block containing `vaddr` (`Zicboz` `cbo.zero`).
  // Enforces store permission (updating PTE `A`/`D`), rejects non-DRAM MMIO
  // with `STORE_AMO_ACCESS_FAULT`, maintains SoftTLB/SMC coherence, and reports
  // the 64-byte-aligned physical base via `paddr_out` for LR/SC invalidation.
  bool CboZero(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint64_t* paddr_out = nullptr);

  // Validates translation and cache-management permission for `Zicbom`
  // (`cbo.clean`, `cbo.flush`, `cbo.inval`) on the 64-byte block containing
  // `vaddr`. Always reports `STORE_AMO_PAGE_FAULT` or `STORE_AMO_ACCESS_FAULT`
  // with `tval = vaddr` per RISC-V CMO Spec §2.3 without mutating memory.
  bool CheckCboM(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, bool require_write) const;

  // Physical read/write helpers for callers that already performed and validated
  // `Mmu::Translate` (e.g. `HelperLr`/`HelperSc`/`HelperAmo` non-DRAM fallbacks),
  // avoiding redundant Sv39 page-table walks. Neither method mutates
  // `cpu.trap_pending`; `StoreTranslatedPhys` maintains SoftTLB/SMC coherence.
  bool ReadTranslatedPhys(uint64_t paddr, uint8_t size, uint64_t& out);
  bool StoreTranslatedPhys(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint64_t paddr,
                           uint8_t size, uint64_t val);

  // Side-effect-free instruction fetch for frontend translation.
  // Returns `FetchResult{ok, value, fault}` without mutating `CpuState`
  // (`cpu.trap_pending`, `cpu.pending_trap`, and `cpu.tlb_ptr` remain untouched),
  // while still leveraging SoftTLB exec-tag acceleration and Sv39 A-bit updates.
  FetchResult FetchNoTrap(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size);

  // Side-effect-free Sv39 debugger translation: bypasses `R/W/X/U/SUM/MXR`
  // permission traps, never mutates PTE `A`/`D` bits, never populates `SoftTlb`,
  // and never sets `cpu.trap_pending`.
  std::optional<uint64_t> TranslateDebug(const CpuState& cpu, const CsrBank& csrs,
                                         uint64_t vaddr) const noexcept;

  // Side-effect-free debugger memory read spanning arbitrary 4 KiB Sv39 pages.
  // Returns `false` if any byte in `[vaddr, vaddr + len)` fails translation or
  // maps to an unmapped physical region.
  bool DebugRead(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len,
                 uint8_t* dst) const;

  // Side-effect-free debugger memory write spanning arbitrary 4 KiB Sv39 pages.
  // Validates every page translation and physical mapping atomically before
  // committing any byte, and invokes `on_code_page_write_` for touched DRAM
  // code pages so JIT caches stay coherent.
  bool DebugWrite(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len,
                  const uint8_t* src);

  // Binds an optional read-only host GDB watchpoint list (mutated strictly at
  // global safepoints). Pages covered by active watchpoints skip `SoftTlb`
  // `read_tag`/`write_tag` installation while all other pages stay on the fast
  // path.
  void SetWatchpoints(const std::vector<Watchpoint>* watchpoints) noexcept {
    gdb_watchpoints_ = watchpoints;
  }

  // Selects the active `SoftTlb` bank for `(cpu.priv, satp, mstatus.MPRV/MPP,
  // sstatus.SUM/MXR)`, flushes that bank only if its cached `(satp, MXR)`
  // drifted, and updates `cpu.tlb_ptr` (when non-null) without flushing other banks.
  void SyncActiveTlb(CpuState& cpu, const CsrBank& csrs) noexcept;

  // Invalidates all three Sv39/Sv48/Sv57 `SoftTlb` banks (`USER`, `SUPERVISOR`,
  // `SUPERVISOR_SUM`) and resets their cached contexts while keeping the bare
  // `MACHINE` bank warm.
  void FlushSv39Tlb() noexcept;

  // Invalidates all four `SoftTlb` banks (including `MACHINE`) and resets every
  // cached bank context. Used when PMP configuration (`pmpcfg*`/`pmpaddr*`)
  // mutates, since locked PMP rules also constrain M-mode accesses.
  void FlushAllTlb() noexcept;

  // Invalidates `SoftTlb` slot(s) for `vaddr` on `sfence.vma rs1 != 0`.
  // When any 64 KiB `Svnapot` page has been cached since the last full TLB
  // flush, flushes all 16 constituent 4 KiB slots of the containing 64 KiB
  // block; otherwise flushes only the single 4 KiB slot for `vaddr`.
  void FlushTlbVaddr(uint64_t vaddr) noexcept;

 private:
  struct BankContext {
    uint64_t satp = 0;
    bool mxr = false;
    bool valid = false;

    bool operator==(const BankContext&) const = default;
  };

  struct WalkResult {
    TranslateResult translate;
    uint64_t pte_addr = 0;
    uint64_t original_pte = 0;
    uint64_t required_ad = 0;
    bool needs_ad_write = false;
    bool is_napot = false;
  };

  // Shared 3/4/5-level Sv39/Sv48/Sv57 page-table walker backing both
  // architectural `WalkPaged` (`debug_mode == false`) and side-effect-free
  // `TranslateDebug` (`debug_mode == true`).
  WalkResult WalkPagedCore(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                           AccessType type, bool debug_mode) const;
  WalkResult WalkPaged(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                       AccessType type) const;
  TranslateResult TranslateInternal(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                                    AccessType type, size_t access_len, bool* is_napot_out);
  bool CommitAdUpdate(const CsrBank& csrs, const WalkResult& walk, bool& retry_walk);

  // Selects the `TlbBank` matching `(cpu.priv, satp, mstatus.MPRV/MPP,
  // sstatus.SUM/MXR)` and flushes that bank if its cached `(satp, MXR)` drifted.
  TlbBank PrepareTlbBank(const CpuState& cpu, const CsrBank& csrs) noexcept;

  // Returns `true` when `SoftTlb` applies to this access (false only when
  // M-mode `MPRV == 1` with `MPP < M` and Sv39 enabled executes an instruction
  // fetch, which remains Bare while `SoftTlb` holds `MPP`'s Sv39 data bank).
  bool CanUseTlb(const CpuState& cpu, const CsrBank& csrs, AccessType type) const noexcept;

  // Returns `true` when `SoftTlb` applies to this access, selecting the active
  // bank and flushing only if its `(satp, MXR)` context changed.
  bool SyncTlbContext(CpuState& cpu, const CsrBank& csrs, AccessType type) noexcept;

  bool ReadMem(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, AccessType type,
               uint64_t& out);
  bool ReadMemCore(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size,
                   AccessType type, uint64_t& out, TrapCause& fault_out, CpuState* mutable_cpu);
  bool ReadSinglePageSliceCore(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len,
                               AccessType type, uint8_t* dst, TrapCause& fault_out,
                               CpuState* mutable_cpu);

  // Reads `len` physical bytes from DRAM or MMIO (`peek == true` dispatches
  // side-effect-free `AddressSpace::PeekPhys` for debugger reads).
  bool ReadPhysBytes(uint64_t paddr, size_t len, uint8_t* dst, bool peek = false) const;
  bool WritePhysBytes(uint64_t paddr, size_t len, const uint8_t* src);
  void HandleStoreTlbAndSmc(uint64_t vaddr, uint64_t paddr, bool use_tlb, bool can_install_tlb,
                            bool is_napot);

  // Returns `true` when `SoftTlb` must skip installing `read_tag` (`!is_write`)
  // or `write_tag` (`is_write`) on `vaddr`'s 4 KiB page due to an active guest
  // `Sdtrig` data trigger or host GDB watchpoint.
  bool IsPageWatchedForData(const CsrBank& csrs, uint64_t vaddr, PrivMode eff_priv,
                            bool is_write) const noexcept;

  AddressSpace& bus_;
  SoftTlb& tlb_;
  std::function<void(uint64_t paddr)> on_code_page_write_;
  const std::vector<Watchpoint>* gdb_watchpoints_ = nullptr;
  bool smp_mode_ = false;
  bool has_napot_tlb_entry_ = false;
  std::array<BankContext, SoftTlb::kNumBanks> bank_ctx_{};
};

}  // namespace prism
