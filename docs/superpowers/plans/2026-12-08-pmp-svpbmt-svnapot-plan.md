# Hardware PMP, Svpbmt, and Svnapot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enforce spec-compliant 16-region RV64 Physical Memory Protection (`PMP`) and add `Svpbmt` (`menvcfg.PBMTE` + leaf `PTE[62:61]`) and `Svnapot` (64 KiB contiguous level-0 leaf `PTE[63]`) with zero JIT hot-path overhead on 4 KiB-aligned PMP regions.

**Architecture:** `CsrBank` owns precomputed 16-entry `PmpRule` bounds (`[start, end]` inclusive) plus `menvcfg.PBMTE` and `csr_effect::kFlushAllTlb`. `Mmu` enforces PMP across PTE reads/writes, final data/fetch/atomic/CMO ranges, and `SoftTlb` page-uniformity gating (isolating `TlbBank::MACHINE` strictly to M-mode), while unifying `Svpbmt`/`Svnapot` PTE decoding across `WalkPagedCore` and `CheckCboM`. `ExecutionEngine` routes sub-page PMP-split executable 4 KiB pages through single-instruction `RunIrInterpBlock` fallback without caching or chaining.

**Tech Stack:** C++20, CMake/Ninja, GoogleTest (`prism_unit_tests`, `prism_diff_tests`), pytest (`riscv-tests`, Linux 6.12 LTS, xv6 SMP, GDB stub).

**Spec:** `docs/superpowers/specs/2026-12-08-pmp-svpbmt-svnapot-design.md`

## Global Constraints
- C++20 `-Wall -Wextra -Wpedantic`, zero warnings; formatted with `clang-format`.
- Code style: logical blank lines separating phases/groups and thorough comments explaining spec invariants.
- Zero changes to 32-byte `SoftTlbEntry` layout or ARM64/`x86_64` JIT inline SoftTLB fast paths.
- PMP 0-active-rule policy (Approach A): 0 entries with `A != OFF` -> allow; `>= 1` entries with `A != OFF` -> strict default-deny for S/U-mode.
- Grouped commits by subsystem; never include `phaseXXX` wording in commit messages; do not push to remote.

## Review Focus
1. **S/U-mode bare (`satp.MODE == Bare`) hitting stale M-mode `TlbBank::MACHINE` entries:** Pinned in Task 2 (`MmuTlbTest.PmpEnforcementAndSubPageSoftTlbGating`).
2. **M-mode access straddling an unlocked PMP entry (`L=0`) onto a lower-priority locked entry (`L=1`):** Pinned in Task 1 (`CsrTrapTest.PmpWarlRuleDecodingPriorityAndWriteEffects`).
3. **PMP failure occurring after valid Sv39/48/57 walk must NOT mutate PTE `A`/`D` bits:** Pinned in Task 2 (`MmuTlbTest.PmpEnforcementAndSubPageSoftTlbGating`).
4. **Mid-page `csrw pmpcfg0` revoking execute permission on the very next instruction (and sub-page executable PMP split bypassing `SAME_PAGE` chaining):** Pinned in Task 3 (`IrVsJitDiffTest.Rv64PmpSubPageExecutionSvpbmtAndSvnapot`).
5. **`sfence.vma rs1 != 0` invalidating all 16 constituent 4 KiB `SoftTlb` slots of a 64 KiB `Svnapot` mapping:** Pinned in Task 2 (`MmuTlbTest.SvpbmtAndSvnapotTranslationValidationAndSfence`).

---

### Task 1: IsaConfig, `menvcfg.PBMTE`, `csr_effect::kFlushAllTlb`, and `CsrBank` PMP Rule Engine

**Files:**
- Modify: `src/core/isa_config.hpp`, `src/core/isa_config.cpp`
- Modify: `src/machine/machine.hpp`, `src/main.cpp`
- Modify: `src/core/csr.hpp`, `src/core/csr.cpp`
- Test: `tests/unit/test_core.cpp`, `tests/unit/test_fdt_boot.cpp`, `tests/unit/test_machine_elf.cpp`, `tests/unit/test_csr_trap.cpp`

**Interfaces:**
- Produces:
  - `IsaExt::SVNAPOT`, `IsaExt::SVPBMT` (with `IsaExt::V` shifted to 19)
  - `csr::kMenvcfgPbmte = uint64_t{1} << 62`
  - `csr::kPmpR = 0x1U`, `csr::kPmpW = 0x2U`, `csr::kPmpX = 0x4U`, `csr::kPmpL = 0x80U`
  - `csr_effect::kFlushAllTlb = 1U << 5` (added to `kContextChangedMask`)
  - `CsrBank::HasActivePmp() const noexcept -> bool`
  - `CsrBank::CheckPmpRange(uint64_t paddr, uint64_t len, PrivMode priv, uint8_t req_perm, bool any_perm = false) const noexcept -> bool`
  - `CsrBank::CheckPmpPageUniform(uint64_t page_paddr, PrivMode priv, uint8_t req_perm) const noexcept -> bool`

- [ ] **Step 1: Add `SVNAPOT` and `SVPBMT` to `IsaConfig` and default CLI/Machine ISA**
  - Update `IsaExt`, `ImplementedMask()`, `kIsaExtTable`, `MachineConfig::isa_str`, and `main.cpp` default `--isa` to `rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt`.
- [ ] **Step 2: Add `kMenvcfgPbmte`, PMP constants, `kFlushAllTlb`, and `PmpState` in `CsrBank`**
  - Implement `PmpRule`, `RebuildPmpRules()`, `WritePmpcfgRespectingLock` with `R=0 && W=1` WARL clearing `W`, `.write_with_effects` on `pmpcfg0`/`pmpcfg2`/`pmpaddr0..15` returning `kFlushAllTlb | kSyncTlb | kFlushVaddr | kExitSlice` only on actual mutation, and `menvcfg.PBMTE` returning `kFlushSv39Tlb | kFlushVaddr | kExitSlice` when toggled.
  - Implement `HasActivePmp()`, `CheckPmpRange(...)` (including M-mode residual scan across unlocked partial overlaps), and `CheckPmpPageUniform(...)`.
- [ ] **Step 3: Add unit tests in `test_core.cpp`, `test_fdt_boot.cpp`, `test_machine_elf.cpp`, and `test_csr_trap.cpp`**
  - Update default ISA string expectations and add `CsrTrapTest.PmpWarlRuleDecodingPriorityAndWriteEffects` + `CsrTrapTest.MenvcfgPbmteGatingAndEffects`.
- [ ] **Step 4: Build & verify Task 1 tests pass**
  - Run `ctest --preset default --output-on-failure -R "IsaConfigTest|FdtBootTest|MachineElfTest|CsrTrapTest"`.
- [ ] **Step 5: Commit Task 1**
  - `feat(csr): add Svpbmt/Svnapot ISA config, menvcfg.PBMTE, and precomputed PMP rule engine`

---

### Task 2: MMU PMP Enforcement, `SoftTlb` Bank Isolation, `Svpbmt`, and `Svnapot`

**Files:**
- Modify: `src/mmu/mmu.hpp`, `src/mmu/mmu.cpp`
- Test: `tests/unit/test_mmu_tlb.cpp`

**Interfaces:**
- Consumes: `CsrBank::{HasActivePmp, CheckPmpRange, CheckPmpPageUniform}`, `csr::{kPmpR, kPmpW, kPmpX, kMenvcfgPbmte}`, `IsaExt::{SVPBMT, SVNAPOT}`
- Produces:
  - `Mmu::Translate(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, AccessType type, size_t access_len = 1)`
  - `Mmu::FlushAllTlb() noexcept`
  - `Mmu::FlushTlbVaddr(uint64_t vaddr) noexcept`

- [ ] **Step 1: Isolate `TlbBank::MACHINE`, add `FlushAllTlb()` and `FlushTlbVaddr()`**
  - Restrict `TlbBank::MACHINE` strictly to `data_priv == PrivMode::MACHINE` in `PrepareTlbBank`; update `CanUseTlb` for M-mode `MPRV=1` fetch when `HasActivePmp()`; track `has_napot_tlb_entry_` for 16-slot 64 KiB `FlushTlbVaddr`.
- [ ] **Step 2: Unify `Svpbmt` + `Svnapot` leaf PTE validation and add PMP checks across `Mmu`**
  - Add shared `DecodeLeafPte` helper used by both `WalkPagedCore` and `CheckCboM` (`PBMT` `[62:61]`, `N` `[63]` + `level == 0 && PPN[3:0] == 0b1000`, reserved `[60:54]`, non-leaf `[63:54] == 0`).
  - Enforce S-mode PMP `R` before PTE reads and S-mode PMP `W` before `CommitAdUpdate`.
  - Enforce final `[paddr, paddr + access_len)` PMP checks BEFORE `CommitAdUpdate` in `Translate` and cross-page `Store`, in `CboZero` (64B `W`), and in `CheckCboM` (64B `R|W` or `W`).
  - Gate `SoftTlb` installation on `CheckPmpPageUniform(paddr, eff_priv, perm)` while preserving `on_code_page_write_` SMC hooks and keeping `TranslateDebug`/`DebugRead`/`DebugWrite` PMP-bypassing.
- [ ] **Step 3: Add comprehensive `MmuTlbTest` cases in `tests/unit/test_mmu_tlb.cpp`**
  - Add `MmuTlbTest.PmpEnforcementAndSubPageSoftTlbGating` and `MmuTlbTest.SvpbmtAndSvnapotTranslationValidationAndSfence`.
- [ ] **Step 4: Build & verify Task 2 tests pass**
  - Run `ctest --preset default --output-on-failure -R "MmuTlbTest|CsrTrapTest"`.
- [ ] **Step 5: Commit Task 2**
  - `feat(mmu): enforce hardware PMP with sub-page SoftTLB gating, Svpbmt, and Svnapot`

---

### Task 3: Runtime Helpers, `ExecutionEngine` Sub-Page PMP Fetch Fallback, and Diff Tests

**Files:**
- Modify: `src/core/runtime_helpers.cpp`
- Modify: `src/machine/execution_engine.cpp`
- Test: `tests/diff/test_ir_vs_jit.cpp`

**Interfaces:**
- Consumes: `csr_effect::kFlushAllTlb`, `Mmu::{FlushAllTlb, FlushTlbVaddr, Translate(..., access_len)}`, `CsrBank::CheckPmpPageUniform`

- [ ] **Step 1: Wire `kFlushAllTlb`, `FlushTlbVaddr`, and exact-size atomic PMP checks in `runtime_helpers.cpp`**
  - Handle `csr_effect::kFlushAllTlb` in `ApplyCsrWriteEffects`.
  - Call `env->mmu->FlushTlbVaddr(vaddr)` in `HelperSfenceVma` (`rs1 != 0`).
  - Pass `size` to `env->mmu->Translate` in `HelperLr`, `HelperSc`, and `HelperAmo` (plus `R|W` PMP check in `HelperAmo`).
- [ ] **Step 2: Add sub-page PMP `FETCH` fallback in `JitExecutionEngine` and `SharedJitExecutionEngine`**
  - Pass `access_len = 2` to `hart.mmu.Translate(..., AccessType::FETCH, 2)` (and `pc + 2` for `0x...FFE` straddles).
  - When `!hart.csrs.CheckPmpPageUniform(page_paddr, hart.cpu.priv, csr::kPmpX)` (for `tr.paddr` or `straddle_paddr2`), run single-instruction `RunIrInterpBlock(hart, opts_, breakpoints, 1U)` and return `nullptr` so sub-page-split code pages are never cached or `SAME_PAGE`-chained.
- [ ] **Step 3: Add IR vs JIT diff test in `tests/diff/test_ir_vs_jit.cpp`**
  - Add `IrVsJitDiffTest.Rv64PmpSubPageExecutionSvpbmtAndSvnapot` covering M-mode locked PMP, S/U-mode load/store/AMO/`cbo.zero` PMP faults, sub-page `NA4` data & execute boundaries, mid-page `csrw pmpcfg0` revoking next-instruction execution, and `Svpbmt`/`Svnapot` paged execution parity.
- [ ] **Step 4: Build & verify Task 3 tests pass**
  - Run `ctest --preset default --output-on-failure -R "IrVsJitDiffTest|ChainingTest|SmpModeTest"`.
- [ ] **Step 5: Commit Task 3**
  - `feat(runtime): wire PMP flush/atomic/sub-page fetch enforcement and Svnapot sfence`

---

### Task 4: Full Regression Verification, Benchmark Check, and Docs Update

**Files:**
- Modify: `docs/QEMU_GAPS.md`

- [ ] **Step 1: Verify formatting (`clang-format --dry-run --Werror`) across all `src/` and `tests/`**
- [ ] **Step 2: Run full Release, Debug, and ASan+UBSan CTest suites (including socket tests)**
- [ ] **Step 3: Run `riscv-tests` (427/427), Linux 6.12 LTS boot tests (verify `svpbmt` + `svnapot` in `/proc/cpuinfo` and OpenSBI PMP enforcement), `test_gdb_stub.py`, and `test_xv6_smp.py`**
- [ ] **Step 4: Run `./scripts/bench-qemu.sh --runs 3` on an idle system to verify zero hot-path regression**
- [ ] **Step 5: Update `docs/QEMU_GAPS.md` and commit**
  - `docs(gaps): record hardware PMP, Svpbmt, and Svnapot completion`
