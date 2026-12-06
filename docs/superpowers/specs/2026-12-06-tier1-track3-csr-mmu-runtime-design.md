# Tier 1 Track 3: CSR Single Source of Truth & MMU / Runtime Deduplication — Design Spec

**Date:** 2026-12-06  
**Scope:** Tier 1 Track 3 from the architecture debt review roadmap (executed directly on `main`).  
**Constraints:** C++20, zero C++ exceptions in `src/`, zero warnings under `-Wall -Wextra -Wpedantic`, `.clang-format` clean, logical blank lines and detailed comments.

---

## Goals

Eliminate structural duplication and drift across the CSR registry, Sv39 MMU, physical address space, and runtime helper layers:

1. **Descriptor-Driven `CsrBank` Single Source of Truth (`src/core/csr.{hpp,cpp}`, `src/core/runtime_helpers.{hpp,cpp}`, `src/core/machine.cpp`):**
   - Extend `CsrDescriptor` with:
     - `std::string_view name` (zero-allocation canonical RISC-V CSR name, including `pmpaddr0..15`).
     - `std::function<bool(const CsrBank&, const CpuState&)> can_access` (optional dynamic access gate replacing the hardcoded `CsrBank::IsDynamicAccessAllowed` address switch).
     - `uint8_t write_effects` (static `csr_effect::*` bitmask) plus dynamic `uint8_t` effect bits returned from `write` callbacks (or `void` default via a small helper) so `mstatus`/`sstatus` and `fflags`/`frm`/`fcsr` compute exact delta-based invalidation effects in one place.
   - Introduce `namespace csr_effect`:
     - `kNone = 0`
     - `kFlushSv39Tlb = 1 << 0` (`satp`)
     - `kSyncTlb = 1 << 1` (`satp`, `mstatus`/`sstatus` translation bits `SUM`/`MXR`/`MPRV`/`MPP`)
     - `kFlushVaddr = 1 << 2` (`satp`, `menvcfg`, `stimecmp`, `mstatus`/`sstatus` `FS` changes, `fflags`/`frm`/`fcsr` when `FS` or `frm_invalid` changes)
     - `kExitSlice = 1 << 3` (any context/IRQ/slice-ending write: `satp`, `mstatus`/`sstatus` translation/FS/IRQ-enable/trap-ctrl, `menvcfg`, `stimecmp`, `mie`/`sie`/`mip`/`sip`/`mideleg`, FP CSRs on `FS`/`frm_invalid` change)
     - `kMxrChanged = 1 << 4` (`mstatus`/`sstatus` `MXR` changed — fallback `tlb->FlushSv39()` when `mmu == nullptr`)
     - `kContextChangedMask = kFlushSv39Tlb | kSyncTlb | kFlushVaddr`
   - Expose `CsrWriteResult WriteWithEffects(...)` / `DebugWriteWithEffects(...)` (keeping `Write(..., bool& context_changed)` / `DebugWrite(..., bool& context_changed)` as thin wrappers setting `context_changed = (res.effects & csr_effect::kContextChangedMask) != 0`), plus `std::span<const CsrDescriptor> Descriptors() const noexcept`.
   - Provide a shared `ApplyCsrWriteEffects(...)` helper consumed by both `HelperCsr` (`runtime_helpers.cpp`) and `GdbAdapter::WriteReg` (`machine.cpp`).
   - Delete `IsContextChangingCsr`, `IsDynamicAccessAllowed`, `IsIrqControlCsr`, and the 61-entry hardcoded `kCandidateCsrs` table in `Machine::InitGdbCsrList()` (generating `gdb_csr_list_` dynamically from `hart0.csrs.Descriptors()` filtered by `DebugRead`).

2. **Unify `Mmu` Page-Table Walk and Physical Byte Helpers (`src/mmu/mmu.{hpp,cpp}`):**
   - Merge `WalkSv39` and `TranslateDebug` into a single `WalkSv39Core(..., bool debug_mode)` so Sv39 canonical VA checks, PTE reserved-bit checks, leaf detection, and superpage alignment have a single implementation.
   - Extend `ReadPhysBytes(uint64_t paddr, size_t len, uint8_t* dst, bool peek = false) const` and reuse `ReadPhysBytes(..., /*peek=*/true)` in `DebugRead` and `WritePhysBytes` in `DebugWrite`.

3. **Eliminate Redundant VA→PA Translations in `runtime_helpers.cpp` (`src/mmu/mmu.{hpp,cpp}`, `src/core/runtime_helpers.cpp`):**
   - Add `struct StorePhysInfo { uint64_t paddr1 = 0; uint8_t len1 = 0; uint64_t paddr2 = 0; uint8_t len2 = 0; };` and optional `StorePhysInfo* phys_out = nullptr` parameter on `Mmu::Store` so `HelperStoreSlow` invalidates LR/SC reservations directly from the physical slice(s) already translated by `Mmu::Store` (eliminating `InvalidateReservationForStore` and its extra `Mmu::Translate` call(s)).
   - Add `Mmu::ReadTranslatedPhys(uint64_t paddr, uint8_t size, uint64_t& out)` and `Mmu::StoreTranslatedPhys(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint64_t paddr, uint8_t size, uint64_t val)` so `HelperLr`, `HelperSc`, and `HelperAmo` reuse their already-validated `TranslateResult` on the MMIO/non-DRAM fallback path instead of re-translating `vaddr` 2–3 times.

4. **`AddressSpace` Overlap Validation, Sorted Binary Search & `ReadPhysCore` (`src/mmu/address_space.{hpp,cpp}`):**
   - Reject MMIO registrations that overlap DRAM or any existing MMIO region (`ErrorCode::INVALID_ARGUMENT`).
   - Keep `mmio_regions_` sorted by `base` and use `std::upper_bound` binary search in `FindMmioRegion`.
   - Deduplicate `ReadPhys` / `PeekPhys` via `ReadPhysCore(..., bool peek)`.

5. **Unify Scattered Core Utilities (`src/core/types.hpp`, `src/core/isa_config.hpp`, devices/MMU/CSR/trap/translator):**
   - Centralize `IsValidAccessSize(uint8_t)` and `WidthMask(uint8_t)` in `src/core/types.hpp` (removing duplicates in `mmu.cpp`, `address_space.cpp`, `clint.cpp`, `uart16550.cpp`, `virtio_blk.cpp`).
   - Add `IsaConfig::IalignMask() const noexcept` in `src/core/isa_config.hpp` (removing duplicates in `csr.cpp`, `trap.cpp`, and `translator.cpp`).

---

## Verification Criteria

- Every task follows strict RED → GREEN TDD with dedicated unit tests.
- `clang-format --dry-run --Werror` clean across all modified files.
- Zero warnings under `-Wall -Wextra -Wpedantic`, zero exceptions in `src/`.
- Full `build/` Release CTest + `build-asan/` ASan+UBSan CTest + 430 system tests (`riscv-tests`, GDB, Linux SMP1/SMP3) + `test_xv6_smp.py` (`--smp 3` full `usertests`) 100% green.
- Fresh `pro` whole-branch code review (`APPROVED`).
