# Linux & JIT Hot-Path Performance Optimization Plan

**Design Spec:** `docs/superpowers/specs/2026-12-06-linux-perf-opt-design.md`

## Code Style & Global Gates
- rocksql 2-space style (`clang-format --dry-run --Werror` clean), `PascalCase` functions/methods, `kCamelCase` constants, `snake_case_` members, `// ===...===` file banners, clear logical blank lines, and detailed comments explaining architectural invariants.
- Zero C++ exceptions (`throw`/`try`/`catch`) in `src/`, zero `std::vector<bool>` in new/modified code, zero compiler warnings (`-Wall -Wextra -Wpedantic`).
- Every task follows TDD (unit tests added/updated alongside code, `ctest` passing before each commit).

---

## Task 1 — 4-Bank `SoftTlb` (`U`/`S`/`S+SUM`/`M`) & Zero-Flush Privilege/SUM Switching
- **Files:** `src/mmu/soft_tlb.{hpp,cpp}`, `src/mmu/mmu.{hpp,cpp}`, `src/core/runtime_helpers.{hpp,cpp}`, `src/core/machine.{hpp,cpp}`, `tests/unit/test_mmu_tlb.cpp`, `tests/unit/test_csr_trap.cpp`
- **Steps:**
  1. Extend `SoftTlb` with 4 banks (`TlbBank::USER`, `SUPERVISOR`, `SUPERVISOR_SUM`, `MACHINE`), `SetActiveBank`, `ActiveBank`, `Data(TlbBank)`, `FlushBank`, `FlushSv39`, `FlushAll`, `FlushVaddr` (across Sv39 banks `0..2`), `ClearWriteTagAtomic` (across all 4 banks), and `InvalidateAllWriteTags` (atomic `release` across all 4 banks for wait-free SMP Dekker SMC shootdown).
  2. Update `Mmu` to select the active `TlbBank` from `(data_priv, satp, sum)`, maintain per-bank `{satp, mxr, valid}` contexts, expose `SyncActiveTlb(CpuState&, const CsrBank&)`, and flush only a bank whose `{satp, mxr}` drifted (never flushing `MACHINE` bare bank on `satp`/`sfence.vma`).
  3. Update `Machine` (`TakeTrap` / `RaiseImmediateTrap` / `DeliverPendingIrq` / GDB `WriteReg`) and `RuntimeHelpers` (`HelperCsr`, `HelperMret`, `HelperSret`, `HelperSfenceVma`) so `U↔S`, `S↔M`, and `sstatus.SUM` transitions switch `cpu.tlb_ptr` without calling `SoftTlb::FlushAll()` (`SUM` toggle also skips `FlushVaddrJit` because `SUM` never affects instruction fetches).
  4. Add unit tests in `test_mmu_tlb.cpp` and `test_csr_trap.cpp` verifying 4-bank isolation, zero-flush `U↔S` / `SUM` transitions, Sv39-only flush on `satp`/`sfence.vma`, and cross-bank atomic write-tag shootdown.

## Task 2 — 3-Bank `TbCache` (`U`/`S`/`M`) & Flat Open-Addressed Maps
- **Files:** `src/jit/jit_backend.hpp`, `src/jit/tb_cache.{hpp,cpp}`, `src/core/runtime_helpers.{hpp,cpp}`, `src/core/machine.{hpp,cpp}`, `tests/unit/test_chaining.cpp`
- **Steps:**
  1. Add `uint64_t key_phys_pc`, `PrivMode key_priv`, `uint32_t key_flags` (or embedded `TbKey`) inside `CompiledTb` to remove `tb_keys_` `std::unordered_map`.
  2. Partition `TbCache` `vaddr_slots_` and `JumpCache` into 3 privilege banks (`USER`, `SUPERVISOR`, `MACHINE`) with `SetActivePriv(PrivMode)` and `JumpCacheData()` / `JumpCacheData(PrivMode)` so `ecall`/`sret`/`mret` switch `cpu.jump_cache_ptr` with zero `FlushVaddrCache()` and zero cross-page unchaining.
  3. Replace `TbCache::phys_map_` (`std::unordered_map<TbKey, CompiledTb*>`) and `Machine::JitState::patch_slot_owners` (`std::unordered_map<void*, ...>`) with compact open-addressed flat hash tables (tombstone-aware linear probing, zero per-entry heap node allocations).
  4. Wire `Machine` (`SyncPrivCaches`) and `RuntimeHelpers` (`HelperMret`, `HelperSret`, `HelperCsr`) so `U↔S` / `S↔M` switches active `TbCache` priv bank + `cpu.jump_cache_ptr` without calling `FlushVaddrCache()`, while `satp`/`sfence.vma`/`FS`/`frm_invalid`/`MXR` still flush all vaddr banks cleanly.
  5. Add unit tests in `test_chaining.cpp` covering 3-bank `JumpCache`/vaddr isolation, flat `phys_map_` insert/lookup/erase/rehash, and zero-flush privilege switches.

## Task 3 — Zero-Allocation Compiler Pipeline (`IrOptimizer`, `RegAlloc`, `Arm64Backend`)
- **Files:** `src/ir/ir_optimizer.{hpp,cpp}`, `src/frontend/translator.{hpp,cpp}`, `src/jit/reg_alloc.{hpp,cpp}`, `src/jit/arm64/arm64_backend.{hpp,cpp}`, `src/core/machine.cpp`, `tests/unit/test_ir.cpp`, `tests/unit/test_jit_runtime.cpp`
- **Steps:**
  1. Introduce `IrOptScratch` (zero `std::vector<bool>`, all `uint8_t`/typed vectors reused across calls) owned by `Translator` per hart; fold copy-forwarding inline inside `CoalesceGprsAndInsertBarriers` so `OptimizeIr` runs `Fold → Coalesce → Fold → DCE` (eliminating the redundant second `CoalesceGprsAndInsertBarriers` pass and all per-TB vector allocations).
  2. Add `RegAllocScratch` and scratch-reusing `AllocateRegisters(..., RegAllocScratch&, RegAllocResult&)` overload.
  3. Store persistent `asmjit::CodeHolder` (soft-reset via `asmjit::ResetPolicy::kSoft`), `Arm64FoldingPlan`, `RegAllocScratch`, `RegAllocResult`, and `std::vector<uint8_t> emit_buf_` inside `Arm64Backend`; add `bool verify_ir = true` to `Arm64BackendConfig` (set `false` in `Machine::Create` for JIT mode).
  4. Verify bit-exact parity via `prism_diff_tests` (`test_ir_vs_jit`) and add `IrOptScratch` / `Arm64Backend` reuse unit tests.

## Task 4 — Deferred Direct Chaining for Same-Page & Cross-Page Edges
- **Files:** `src/core/machine.{hpp,cpp}`, `tests/unit/test_chaining.cpp`
- **Steps:**
  1. Generalize `JitState::cross_page_hot` into a direct-mapped `edge_hot` filter (e.g., 4096 entries) gating same-page chaining at `hits >= 2` and cross-page chaining at `hits >= 4` so cold one-shot Linux boot edges skip `PatchDirectJump` W^X toggles and `sys_icache_invalidate`.
  2. Verify existing chaining tests and Linux boot `direct_chain_hits` reduction.

## Task 5 — Full Regression Gate, Benchmarks vs. QEMU, Roadmap Update, & Final `pro` Review
- Run static gates (`clang-format --dry-run --Werror`, zero exceptions in `src/`, zero `std::vector<bool>` in diff, 0 compiler warnings).
- Run `ctest`, `427/427 riscv-tests`, `test_gdb_stub.py`, `test_xv6_smp.py`, `test_linux_boot.py` (`--smp 1` & `--smp 3`).
- Benchmark before vs. after against `qemu-system-riscv64` across: Linux cold boot (`--smp 1`, `--smp 3`), `sha256sum 64 MiB`, `200× fork+exec`, `10× e2fsck` (`--smp 1`, `--smp 3`), and `xv6-riscv usertests -q`.
- Update `docs/ROADMAP.md` with verified numbers, dispatch independent `pro` Whole-Branch Reviewer, fix any Critical/Important findings, and commit cleanly on `main`.
