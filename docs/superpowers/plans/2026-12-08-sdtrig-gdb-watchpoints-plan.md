# Architectural `Sdtrig` Debug Triggers & GDB Hardware Watchpoints Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement per-hart RISC-V `Sdtrig` (`mcontrol6`) hardware triggers and full-system single-/multi-hart GDB hardware watchpoints (`Z2`/`Z3`/`Z4`) sharing one zero-overhead page-granular `SoftTlb` gating and pre-access slow-path interception layer across JIT and IR.

**Architecture:** Host GDB watchpoints live in `MachineGdbAdapter` (read-only across running harts, mutated strictly inside `SmpCoordinator::RunAtSafepoint`), while per-hart guest `Sdtrig` triggers (4 `mcontrol6` slots) live in `CsrBank`. `Mmu` skips `SoftTlb` `read_tag`/`write_tag` installation on pages covered by active watchpoints or `Sdtrig` data triggers; `HelperLoadSlow`/`HelperStoreSlow`/`HelperLr`/`HelperSc`/`HelperAmo`/`HelperCboZero` check watchpoints and `Sdtrig` triggers before committing memory accesses and reuse `cpu->trap_pending` for zero-codegen-churn mid-TB aborts; `Sdtrig` execute triggers use a page-scoped single-step fallback in `ExecutionEngine`.

**Tech Stack:** C++20, GoogleTest/CTest, pytest + `riscv64-elf-gdb`, existing ARM64/`x86_64` JIT & IR engines.

**Spec:** [2026-12-08-sdtrig-gdb-watchpoints-design.md](file:///Users/by291/devel/cpp/prism-rv/docs/superpowers/specs/2026-12-08-sdtrig-gdb-watchpoints-design.md)

## Global Constraints
- Zero changes to `CpuState` layout or ARM64/`x86_64` JIT code generation.
- Zero hot-path overhead on unwatched 4 KiB pages; no locks or atomics on JIT memory fast paths.
- Host GDB watchpoints are isolated from guest `Sdtrig` 4-slot CSRs and mutated strictly at global safepoints.
- All modified C++ files must pass `clang-format --dry-run --Werror`, follow project logical blank-line & detailed comment style, and pass Release, Debug, and ASan+UBSan (`ASAN_OPTIONS=detect_container_overflow=0`).
- Grouped commits by subsystem; never use `phaseXXX` wording in commit messages; do not push to remote.

## Review Focus
1. `Sdtrig` `action = 0` trap-handler re-entrancy (`mstatus.MIE == 0` in M-mode or `sstatus.SIE == 0` with `medeleg[3] == 1` in S-mode) suppresses recursive traps without flushing TLB/JIT caches on `MIE`/`SIE` toggles.
2. Pending timer/IPI/UART IRQs during GNU GDB's non-steppable `rwatch`/`awatch` `z3`/`z4` + `vCont;s` step-over are suppressed for that single step so `xv6 --smp 3` never diverts the step into `kernelvec`.
3. Co-located GDB breakpoint (`Z0`/`Z1`) + watchpoint (`Z2`/`Z3`/`Z4`) on the same load/store instruction reports the watchpoint immediately on `c` instead of looping forever on the breakpoint.
4. SMP stale `gdb_watch_hit` across `CheckSafepoint()` is dropped via `gdb_stop_epoch_`, and `reported_watch_pc_` is keyed on the stopped `pc` so `$pc` edits never leak watchpoint/IRQ suppression.
5. `lr`/`sc` reservations survive GDB watchpoint stops on `sc.w`/`sc.d` so GDB's remove-step-reinsert sequence does not spuriously fail store-conditional.

---

### Task 1: Shared Watchpoint Types & Architectural `Sdtrig` CSRs

**Files:**
- Create: `src/core/watchpoint.hpp`
- Modify: `src/core/csr.hpp`
- Modify: `src/core/csr.cpp`
- Test: `tests/unit/test_csr_trap.cpp`

**Interfaces:**
- Produces in `src/core/watchpoint.hpp`:
  - `enum class WatchpointType : uint8_t { WRITE = 2, READ = 3, ACCESS = 4 };`
  - `struct Watchpoint { Addr addr = 0; uint64_t len = 1; WatchpointType type = WatchpointType::WRITE; bool operator==(const Watchpoint&) const = default; };`
  - `struct WatchpointHit { WatchpointType type = WatchpointType::WRITE; Addr addr = 0; };`
  - `bool WatchpointsCoverPage(std::span<const Watchpoint> wps, Addr page_vaddr, bool is_write) noexcept;`
  - `bool MatchWatchpoint(std::span<const Watchpoint> wps, Addr vaddr, uint64_t access_len, bool is_read, bool is_write, WatchpointHit& out) noexcept;`
- Produces in `src/core/csr.hpp`:
  - `csr::kTinfo = 0x7A4U`, `csr::kNumTriggers = 4U`, `csr::kTinfoValue = (1ULL << 24) | (1ULL << 6)`, and `mcontrol6` bit masks (`kMcontrol6TypeShift`, `kMcontrol6Type`, `kMcontrol6Hit0`, `kMcontrol6MatchShift`, `kMcontrol6MatchMask`, `kMcontrol6MatchExact`, `kMcontrol6MatchNapot`, `kMcontrol6M`, `kMcontrol6S`, `kMcontrol6U`, `kMcontrol6Execute`, `kMcontrol6Store`, `kMcontrol6Load`).
  - `bool CsrBank::HasExecTriggerOnPage(Addr vaddr, PrivMode priv) const noexcept;`
  - `bool CsrBank::HasDataTriggerOnPage(Addr page_vaddr, PrivMode eff_priv, bool is_write) const noexcept;`
  - `bool CsrBank::MatchExecTrigger(Addr pc, PrivMode priv, Addr& matched_tval) noexcept;`
  - `bool CsrBank::MatchDataTrigger(Addr vaddr, uint64_t len, PrivMode cur_priv, PrivMode eff_priv, bool is_read, bool is_write, Addr& matched_tval) noexcept;`

- [ ] **Step 1:** Create `src/core/watchpoint.hpp` with overflow-safe range overlap helpers `WatchpointsCoverPage` and `MatchWatchpoint`.
- [ ] **Step 2:** Implement 4-slot `Sdtrig` (`tselect`, `tdata1` `mcontrol6`, `tdata2`, `tdata3`, `tinfo`) in `src/core/csr.{hpp,cpp}` with WARL legalization, NAPOT bound precomputation, cached `trigger_{exec,load,store}_priv_mask_`, `MIE`/`SIE` re-entrancy gating, `hit0` latching, `kFlushAllTlb | kFlushVaddr | kExitSlice` write effects, and `Reset()` restoration.
- [ ] **Step 3:** Add unit tests in `tests/unit/test_csr_trap.cpp` covering `tselect` discovery, `tinfo`, `mcontrol6` WARL, exact & NAPOT overlap, `MIE`/`SIE` gating, `hit0` latch/clear, and `WatchpointsCoverPage`/`MatchWatchpoint` boundary cases.
- [ ] **Step 4:** Build and run `ctest --test-dir build --output-on-failure -R 'CsrTrapTest'`.
- [ ] **Step 5:** Format and commit `feat(core): add Watchpoint helpers and Sdtrig mcontrol6 CSRs`.

---

### Task 2: Page-Gated `SoftTlb`, Slow-Path Interception & Execution Engines

**Files:**
- Modify: `src/mmu/mmu.hpp`
- Modify: `src/mmu/mmu.cpp`
- Modify: `src/core/runtime_helpers.hpp`
- Modify: `src/core/runtime_helpers.cpp`
- Modify: `src/machine/execution_engine.hpp`
- Modify: `src/machine/execution_engine.cpp`
- Test: `tests/unit/test_machine_elf.cpp`, `tests/unit/test_smp.cpp`

**Interfaces:**
- Consumes: `src/core/watchpoint.hpp` and `CsrBank::{HasExecTriggerOnPage, HasDataTriggerOnPage, MatchExecTrigger, MatchDataTrigger}`.
- Produces:
  - `void Mmu::SetWatchpoints(const std::vector<Watchpoint>* watchpoints) noexcept;`
  - `RuntimeEnv::{gdb_watchpoints, suppress_gdb_watchpoints_once, gdb_watch_hit, gdb_watch_info}`
  - `SliceOutcome::hit_watchpoint`

- [ ] **Step 1:** Add `Mmu::SetWatchpoints` and gate `SoftTlb::InstallRead` (in `ReadSinglePageSliceCore`) and `SoftTlb::InstallWrite` (in `Store` and `CboZero`) on `csrs.HasDataTriggerOnPage` and `WatchpointsCoverPage`.
- [ ] **Step 2:** Extend `RuntimeEnv` with watchpoint state and add `CheckDataWatchOrTrigger` at the start of `HelperLoadSlow`, `HelperStoreSlow`, `HelperLr`, `HelperSc`, `HelperAmo`, and `HelperCboZero` (after `CanExecuteCboZero` illegal-instruction check). Preserve `cpu->reservation_valid` on GDB watchpoint hit; raise `ExceptionCode::BREAKPOINT` (`cause = 3`, `tval = matched_addr`) on `Sdtrig` hit.
- [ ] **Step 3:** Update `IrInterpExecutionEngine`, `JitExecutionEngine`, and `SharedJitExecutionEngine`:
  - Add `SliceOutcome::hit_watchpoint` and skip `DeliverTrapToHart` whenever `hart.env.gdb_watch_hit` is true.
  - Add `Sdtrig` execute-trigger page-scoped single-step fallback (`HasExecTriggerOnPage` + `MatchExecTrigger`) and chaining guards across all 3 engines.
- [ ] **Step 4:** Add dual-backend (`JIT` + `IR_INTERP`) `Sdtrig` execution tests in `tests/unit/test_machine_elf.cpp` (execute exact/NAPOT, load/store/cross-page/`LR`/`SC`/`AMO`/`cbo.zero`, `MIE`/`SIE` re-entrancy, `MPRV`, `medeleg` S-mode delegation) and `--smp 2` per-hart trigger isolation test in `tests/unit/test_smp.cpp`.
- [ ] **Step 5:** Build and run `ctest --test-dir build --output-on-failure -R 'MachineElfTest|SmpTest|MmuTlbTest'`.
- [ ] **Step 6:** Format and commit `feat(mmu): add page-gated watchpoints and Sdtrig interception across JIT and IR`.

---

### Task 3: GDB Watchpoints (`Z2`/`Z3`/`Z4`) Across Single- & Multi-Hart Sessions

**Files:**
- Modify: `src/debug/gdb_target.hpp`
- Modify: `src/debug/gdb_stub.hpp`
- Modify: `src/debug/gdb_stub.cpp`
- Modify: `src/machine/gdb_adapter.hpp`
- Modify: `src/machine/gdb_adapter.cpp`
- Modify: `src/machine/machine.hpp`
- Modify: `src/machine/machine.cpp`
- Test: `tests/unit/test_gdb_stub.cpp`

**Interfaces:**
- Consumes: `src/core/watchpoint.hpp`, `Mmu::SetWatchpoints`, `RuntimeEnv::gdb_watch_*`, `SliceOutcome::hit_watchpoint`.
- Produces:
  - `GdbStopReason::{WATCH_WRITE, WATCH_READ, WATCH_ACCESS}`
  - `GdbTarget::{AddWatchpoint, RemoveWatchpoint}`
  - `GdbStub::ServeUntilResume(..., Addr watch_addr = 0)` and `T05{watch,rwatch,awatch}:<hex>;thread:<tid>;` stop replies
  - `MachineGdbAdapter::Watchpoints()` and `on_flush_all_tlb_`

- [ ] **Step 1:** Extend `GdbTarget` and `GdbStub` for `Z2`/`Z3`/`Z4`, `z2`/`z3`/`z4`, `stop_watch_addr_`, and `T05{watch,rwatch,awatch}:<hex>;thread:<tid>;` stop replies + `?` replay.
- [ ] **Step 2:** Extend `MachineGdbAdapter` with deduplicated `watchpoints_` storage, `AddWatchpoint`/`RemoveWatchpoint`, `ClearAllBreakpoints` clearing watchpoints too, and `on_flush_all_tlb_` callback.
- [ ] **Step 3:** Wire `Machine::Create`, `PerformWarmReboot`, `RunHartLoop` (with `slice_stop_epoch` stale-hit guard), `EnterGdbStop` (with disconnect + epoch re-checks), and `ServeGdbSession` (`reported_watch_pc_`, watchpoint step-over IRQ suppression, co-located BP+watchpoint immediate reporting, and raw RSP step/continue suppression).
- [ ] **Step 4:** Add unit tests in `tests/unit/test_gdb_stub.cpp`: RSP `Z2`/`Z3`/`Z4` protocol test, dual-backend single-hart watchpoints (`Z2`/`Z3`/`Z4`, `AMO`, `cbo.zero`, co-located BP+watchpoint, raw RSP step/continue, `$pc` edit), and dual-backend `--smp 2` watchpoints (secondary hart write, `lr`/`sc` reservation preservation, abrupt disconnect cleanup).
- [ ] **Step 5:** Build and run `ctest --test-dir build --output-on-failure -R 'Gdb|SmpTest'` (and `--gtest_repeat=10` on the new SMP watchpoint test).
- [ ] **Step 6:** Format and commit `feat(gdb): support hardware watchpoints Z2/Z3/Z4 across single- and multi-hart`.

---

### Task 4: Real `riscv64-elf-gdb` Watchpoint System Test, Full Verification & `QEMU_GAPS.md`

**Files:**
- Modify: `tests/system/test_gdb_stub.py`
- Modify: `docs/QEMU_GAPS.md`

- [ ] **Step 1:** Add real `riscv64-elf-gdb` `watch` / `rwatch` checks in `tests/system/test_gdb_stub.py` (exercising `Hardware watchpoint` with `Old value`/`New value` and `Hardware read watchpoint` on `xv6-riscv --smp 3`, followed by `delete` + `detach` clean boot to `$ `).
- [ ] **Step 2:** Run `XV6_DIR=/tmp/prism-rv-workloads/xv6-riscv .venv/bin/pytest tests/system/test_gdb_stub.py -v`.
- [ ] **Step 3:** Update `docs/QEMU_GAPS.md` to mark **Debug Triggers (`Sdtrig`)** as `[x]` and note GDB `Z2`/`Z3`/`Z4` hardware watchpoint support.
- [ ] **Step 4:** Run full verification matrix:
  - `clang-format --dry-run --Werror` on all touched C++ files
  - Release, Debug, and ASan+UBSan (`ASAN_OPTIONS=detect_container_overflow=0`) full CTest
  - `test_riscv_tests.py`, `test_linux_boot.py`, `test_gdb_stub.py`, `test_xv6_smp.py`
- [ ] **Step 5:** Commit `test(gdb): add riscv64-elf-gdb watchpoint system test and update QEMU_GAPS`.
