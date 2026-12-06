# Tier 1 Track 3: CSR Single Source of Truth & MMU / Runtime Deduplication — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task directly on `main`. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate CSR registry duplication across `CsrBank`, `RuntimeHelpers`, and `Machine`/`GdbAdapter`; unify Sv39 walk & physical byte paths in `Mmu`; remove redundant VA→PA translations in `runtime_helpers.cpp`; harden `AddressSpace` with overlap rejection and sorted binary search; and unify `IsValidAccessSize`/`WidthMask`/`IalignMask`.

**Spec:** `docs/superpowers/specs/2026-12-06-tier1-track3-csr-mmu-runtime-design.md`

**Global Constraints:**
- Work directly on `main` (do NOT create or switch branches).
- Zero C++ exceptions in `src/`; zero compiler warnings (`-Wall -Wextra -Wpedantic`).
- Strict `.clang-format` cleanliness, logical blank lines, and detailed explanatory comments.

---

### Task 1: Unify `IsValidAccessSize`, `WidthMask`, and `IsaConfig::IalignMask`

**Files:**
- Modify: `src/core/types.hpp`, `src/core/isa_config.hpp`
- Modify: `src/core/csr.cpp`, `src/core/trap.cpp`, `src/frontend/translator.cpp`
- Modify: `src/mmu/mmu.cpp`, `src/mmu/address_space.cpp`
- Modify: `src/devices/clint.cpp`, `src/devices/uart16550.cpp`, `src/devices/virtio_blk.cpp`
- Test: `tests/unit/test_core.cpp`

**Interfaces:**
- Produces `constexpr bool IsValidAccessSize(uint8_t size) noexcept` and `constexpr uint64_t WidthMask(uint8_t size) noexcept` in `src/core/types.hpp`, and `uint64_t IsaConfig::IalignMask() const noexcept` in `src/core/isa_config.hpp`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_core.cpp`**

Add `CoreUtilsTest.AccessSizeWidthMaskAndIalignMask` verifying `IsValidAccessSize` (`1,2,4,8` true; `0,3,5,6,7,16` false), `WidthMask` (`1..8` exact masks including `8 -> ~0ULL`), and `IsaConfig::IalignMask()` (`~1ULL` with `C`, `~3ULL` without `C`).

- [ ] **Step 2: Run test to verify compilation failure**

Run: `cmake --build build --target prism_unit_tests -j8`
Expected: FAIL (`IsValidAccessSize`, `WidthMask`, `IalignMask` undefined).

- [ ] **Step 3: Implement shared helpers and replace all duplicated definitions across `src/`**

- Add `IsValidAccessSize` and `WidthMask` in `src/core/types.hpp` (using `1..8` safely in `WidthMask`).
- Add `IalignMask()` in `src/core/isa_config.hpp`.
- Remove local copies in `csr.cpp`, `trap.cpp`, `translator.cpp`, `mmu.cpp`, `address_space.cpp`, `clint.cpp`, `uart16550.cpp`, `virtio_blk.cpp` and switch callers to the shared helpers.

- [ ] **Step 4: Build, test, format, and commit**

Run: `cmake --build build --target prism_unit_tests -j8 && ./build/prism_unit_tests --gtest_filter="CoreUtils*:IsaConfig*:CsrTrap*:DevicesTest.*:MmuTlbTest.*:Translator*"`
Expected: PASS. Commit with `refactor(core,mmu,devices): unify IsValidAccessSize, WidthMask, and IsaConfig::IalignMask`.

---

### Task 2: Descriptor-Driven `CsrBank` Single Source of Truth (`name`, `can_access`, `csr_effect`, `Descriptors`)

**Files:**
- Modify: `src/core/csr.hpp`, `src/core/csr.cpp`
- Modify: `src/core/runtime_helpers.hpp`, `src/core/runtime_helpers.cpp`
- Modify: `src/core/machine.cpp`
- Modify: `src/debug/gdb_target.hpp` (keep `GdbCsrEntry` compatible; `std::string_view` or `const char*` from `desc.name.data()`, null-terminated)
- Test: `tests/unit/test_csr_trap.cpp`, `tests/unit/test_gdb_stub.cpp`

**Interfaces:**
- Produces `namespace csr_effect`, `struct CsrWriteResult { bool ok = false; uint8_t effects = 0; }`, extended `CsrDescriptor` (`name`, `can_access`, `write_effects`, `write` returning `uint8_t` or optional `write_with_effects`), `CsrBank::WriteWithEffects`, `CsrBank::DebugWriteWithEffects`, `CsrBank::Descriptors()`, and shared `ApplyCsrWriteEffects`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_csr_trap.cpp`**

Add `CsrTrapTest.DescriptorMetadataDynamicGatesWriteEffectsAndIteration`:
1. Verify `Descriptors()` enumerates all registered CSRs with non-empty null-terminated `name`, unique `addr`, and includes `fflags`/`frm`/`fcsr`/`satp`/`mstatus`/`pmpaddr0`..`pmpaddr15`.
2. Verify `WriteWithEffects` returns exact `csr_effect::*` bitmasks:
   - `satp`: `kFlushSv39Tlb | kSyncTlb | kFlushVaddr | kExitSlice`.
   - `sstatus` clearing `SIE` (1→0): `kNone`.
   - `sstatus` enabling `SIE` (0→1): `kExitSlice` (no TLB/vaddr flush!).
   - `sstatus` toggling `SUM`: `kSyncTlb | kExitSlice` (no `kFlushSv39Tlb`, no `kFlushVaddr`!).
   - `sstatus` changing `FS`: `kFlushVaddr | kExitSlice`.
   - `frm` changing from `0` to `5` (`frm_invalid` flips): `kFlushVaddr | kExitSlice`; writing `5` again (no flip, already dirty): `kNone`.
   - `mie`: `kExitSlice`; `mscratch`: `kNone`.
3. Verify custom CSR registered with a custom `can_access` predicate and custom `write_effects` enforces both dynamically without touching `CsrBank` internals.

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build build --target prism_unit_tests -j8`
Expected: Compilation failure (`csr_effect`, `WriteWithEffects`, `Descriptors` undefined).

- [ ] **Step 3: Implement descriptor-driven `CsrBank`, shared `ApplyCsrWriteEffects`, and remove all 5 duplicated switches + 61-entry GDB CSR table**

- `src/core/csr.{hpp,cpp}`:
  - Add `csr_effect` flags, `CsrWriteResult`, `CsrDescriptor::{name, can_access, write_effects, dynamic_write_effects}` (keeping `write` callback clean — or `write` returning `void` + optional `write_effects_fn` / `write` returning `uint8_t`? Let `CsrDescriptor::write` keep `std::function<void(CsrBank&, CpuState&, uint64_t)>` OR `write_with_effects`? Wait: making `CsrDescriptor::write` return `void` AND adding an optional `std::function<uint8_t(CsrBank&, CpuState&, uint64_t)> write_with_effects` — OR cleanly updating `write` to return `void` while `mstatus`/`sstatus`/`fflags`/`frm`/`fcsr` use `write_with_effects` — preserves 100% of existing simple `RegisterCsr` lambdas cleanly! Even cleaner: `CsrDescriptor` has `write` (`void(...)`) and `write_with_effects` (`uint8_t(...)`), where `WriteWithEffects` calls `write_with_effects` if set else calls `write` and returns `desc.write_effects`!).
  - Populate every registered CSR with its canonical `name`, `can_access` predicate (for FP CSRs, `satp`, `stimecmp`, `cycle`/`time`/`instret`), and static or dynamic `write_effects`.
  - Delete `IsContextChangingCsr` and `CsrBank::IsDynamicAccessAllowed`.
- `src/core/runtime_helpers.{hpp,cpp}`:
  - Add shared `ApplyCsrWriteEffects(uint8_t effects, CpuState& cpu, const CsrBank& csrs, Mmu* mmu, SoftTlb* tlb, const std::function<void()>& on_flush_vaddr_cache)` (used by both `HelperCsr` and `GdbAdapter::WriteReg`).
  - Delete `IsIrqControlCsr` and the 52-line CSR address cascade in `HelperCsr`.
- `src/core/machine.cpp`:
  - Replace the 61-entry `kCandidateCsrs` array in `Machine::InitGdbCsrList()` with iteration over `hart0.csrs.Descriptors()`.
  - Replace the duplicated `context_changed`/`satp`/`fs_state`/`frm_invalid` flush block in `GdbAdapter::WriteReg` with `DebugWriteWithEffects` + `ApplyCsrWriteEffects`.

- [ ] **Step 4: Build, test, format, and commit**

Run: `cmake --build build --target prism_unit_tests -j8 && ./build/prism_unit_tests --gtest_filter="CsrTrap*:Translator*:Gdb*:MachineElf*"`
Expected: PASS. Commit with `refactor(core): make CsrDescriptor the single source of truth for names, gates, and write effects`.

---

### Task 3: Unify `Mmu::WalkSv39` / `TranslateDebug` and Physical Byte Read/Write Paths

**Files:**
- Modify: `src/mmu/mmu.hpp`, `src/mmu/mmu.cpp`
- Test: `tests/unit/test_mmu_tlb.cpp`

**Interfaces:**
- Internal unification: `WalkSv39Core(..., bool debug_mode)` and `ReadPhysBytes(..., bool peek = false) const` / `WritePhysBytes(...)`; preserves all existing public `Mmu` methods.

- [ ] **Step 1: Add edge-case parity test in `tests/unit/test_mmu_tlb.cpp`**

Add `MmuTlbTest.TranslateDebugMatchesWalkSv39GeometryAndBypassesPermissionsAndAd`: verify `TranslateDebug` matches `Translate` across 4 KiB, 2 MiB megapage, and 1 GiB gigapage mappings, rejects misaligned superpages and non-zero reserved bits `[63:54]`, ignores `mstatus.MPRV`, bypasses `U`/`R`/`W`/`X` permissions, and never mutates `A`/`D` bits.

- [ ] **Step 2: Run baseline test and refactor `Mmu::WalkSv39Core` + `ReadPhysBytes`/`WritePhysBytes`**

- Unify `WalkSv39` and `TranslateDebug` into `WalkSv39Core`.
- Make `ReadPhysBytes(..., bool peek = false) const` shared between `ReadSinglePageSliceCore` and `DebugRead`.
- Reuse `WritePhysBytes` inside `DebugWrite` Phase 2.

- [ ] **Step 3: Build, test, format, and commit**

Run: `cmake --build build --target prism_unit_tests -j8 && ./build/prism_unit_tests --gtest_filter="MmuTlbTest.*"`
Expected: PASS. Commit with `refactor(mmu): unify Sv39 page-table walk and physical byte helpers`.

---

### Task 4: Eliminate Redundant VA→PA Translations in `HelperStoreSlow`, `HelperLr`, `HelperSc`, and `HelperAmo`

**Files:**
- Modify: `src/mmu/mmu.hpp`, `src/mmu/mmu.cpp`
- Modify: `src/core/runtime_helpers.cpp`
- Test: `tests/unit/test_mmu_tlb.cpp`, `tests/unit/test_translator_tb.cpp`

**Interfaces:**
- Produces `struct StorePhysInfo { uint64_t paddr1 = 0; uint8_t len1 = 0; uint64_t paddr2 = 0; uint8_t len2 = 0; };`, optional `StorePhysInfo* phys_out = nullptr` on `Mmu::Store`, plus `Mmu::ReadTranslatedPhys` and `Mmu::StoreTranslatedPhys`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_mmu_tlb.cpp`**

Add `MmuTlbTest.StoreReportsTranslatedPhysicalSlicesAndTranslatedPhysHelpersHandleMmioAndSmc`:
1. Call `mmu.Store(cpu, csrs, va, 8, val, &phys_info)` on both single-page and cross-page Sv39 stores; assert exact `paddr1`/`len1`/`paddr2`/`len2` (including SoftTLB fast-path hits!).
2. Verify `ReadTranslatedPhys` and `StoreTranslatedPhys` on DRAM and MMIO, including SMC callback firing on code-page writes.

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build build --target prism_unit_tests -j8`
Expected: Compilation failure (`StorePhysInfo`, `ReadTranslatedPhys`, `StoreTranslatedPhys` undefined).

- [ ] **Step 3: Implement `Mmu::Store` `StorePhysInfo`, `ReadTranslatedPhys`, `StoreTranslatedPhys` and update `runtime_helpers.cpp`**

- `src/mmu/mmu.{hpp,cpp}`:
  - Note on SoftTLB write fast path in `Mmu::Store`: when `phys_out != nullptr`, compute physical address cleanly? Wait: `SoftTlbEntry` stores `host_addend` (which yields `host_ptr = vaddr + host_addend` inside `bus_.DramHostPtr` -> `paddr = bus_.DramBase() + (host_ptr - bus_.DramHostPtr(bus_.DramBase(), 0))` in O(1) without any page-table walk!!). Verify `bus_.DramHostPtr(bus_.DramBase(), 0)` works cleanly!
  - Implement `ReadTranslatedPhys(uint64_t paddr, uint8_t size, uint64_t& out)` and `StoreTranslatedPhys(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint64_t paddr, uint8_t size, uint64_t val)` (writing physical bytes and calling `HandleStoreTlbAndSmc`).
- `src/core/runtime_helpers.cpp`:
  - Remove `InvalidateReservationForStore`; in `HelperStoreSlow`, pass `StorePhysInfo* phys_out = cpu->reservation_valid ? &phys_info : nullptr` to `mmu->Store` and invalidate overlapping reservation(s) directly!
  - In `HelperLr`, `HelperSc`, and `HelperAmo` non-DRAM fallback paths, use `ReadTranslatedPhys` / `StoreTranslatedPhys` with the already-validated `tr.paddr` (zero extra `Translate` calls, raising exact `LOAD_ACCESS_FAULT` / `STORE_AMO_ACCESS_FAULT` if physical access fails).

- [ ] **Step 4: Build, test, format, and commit**

Run: `cmake --build build --target prism_unit_tests prism_diff_tests -j8 && ./build/prism_unit_tests --gtest_filter="MmuTlbTest.*:Translator*:Smp*" && ./build/prism_diff_tests`
Expected: PASS. Commit with `perf(mmu,runtime): eliminate redundant VA-to-PA translations in store and atomic helpers`.

---

### Task 5: `AddressSpace` Overlap Validation, Sorted Binary Search & `ReadPhysCore`

**Files:**
- Modify: `src/mmu/address_space.hpp`, `src/mmu/address_space.cpp`
- Test: `tests/unit/test_mmu_tlb.cpp`

**Interfaces:**
- Hardens `AddressSpace::RegisterMmio` to reject DRAM/MMIO overlaps (`ErrorCode::INVALID_ARGUMENT`) and maintains sorted `mmio_regions_` with O(log M) binary search in `FindMmioRegion`.

- [ ] **Step 1: Write failing unit test in `tests/unit/test_mmu_tlb.cpp`**

Add `MmuTlbTest.AddressSpaceRejectsOverlappingMmioAndDispatchesSortedBinarySearch`:
1. Verify registering MMIO overlapping DRAM (`kDramBase`, inside DRAM, or straddling DRAM start/end) returns `ErrorCode::INVALID_ARGUMENT`.
2. Register 3 non-adjacent MMIO windows in reverse address order, verify adjacent touching windows (`[base, base+size)` and `[base+size, ...)`) succeed, verify overlapping existing MMIO fails (`INVALID_ARGUMENT`), and verify `ReadPhys`/`PeekPhys`/`WritePhys` dispatch cleanly via binary search including boundary bytes and out-of-range gaps.

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build build --target prism_unit_tests -j8 && ./build/prism_unit_tests --gtest_filter="MmuTlbTest.AddressSpaceRejectsOverlappingMmio*"`
Expected: FAIL (currently `RegisterMmio` accepts overlapping regions).

- [ ] **Step 3: Implement overlap checks, sorted insertion, `std::upper_bound` lookup, and `ReadPhysCore` in `src/mmu/address_space.{hpp,cpp}`**

- Add overflow-safe `RangesOverlap` check against DRAM (when `dram_.size() > 0`) and existing `mmio_regions_`.
- Insert into `mmio_regions_` at sorted position via `std::lower_bound`.
- Replace linear loop in `FindMmioRegion` with `std::upper_bound` on `region.base`.
- Merge `ReadPhys` and `PeekPhys` into `ReadPhysCore(uint64_t paddr, uint8_t size, uint64_t& out, bool peek)`.

- [ ] **Step 4: Run full Track 3 verification suite, commit, and dispatch fresh `pro` whole-branch reviewer**

Run:
1. `clang-format --dry-run --Werror` on all modified files.
2. `cmake --build build -j8 && ctest --test-dir build --output-on-failure -j8`
3. `cmake --build --preset asan-ubsan -j8 && ctest --preset asan-ubsan --output-on-failure -j8`
4. `RISCV_TESTS_DIR=/tmp/prism-rv-workloads/riscv-tests XV6_DIR=/tmp/prism-rv-workloads/xv6-riscv .venv/bin/pytest tests/system/test_riscv_tests.py tests/system/test_gdb_stub.py tests/system/test_linux_boot.py -n auto -q`
5. `XV6_DIR=/tmp/prism-rv-workloads/xv6-riscv .venv/bin/pytest tests/system/test_xv6_smp.py -v`
6. Dispatch fresh `pro` whole-branch code reviewer on `<base>..HEAD`.
