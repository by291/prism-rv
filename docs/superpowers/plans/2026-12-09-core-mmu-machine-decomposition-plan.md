# Core (`CsrBank`), MMU & Machine Decomposition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decompose `CsrBank`, `Mmu`, and `Machine` into cohesive single-responsibility units (`PmpUnit`, `TriggerUnit`, `PageTableWalker`, `GuestMemoryInspector`, `HartContext::ResetToBoot`, `GdbSessionController`), separate pure architectural `csr_change::*` from Layer 2 cache invalidation, give GDB watchpoints a dedicated `CpuState::debug_exit_pending` flag, group `MachineConfig`, and harden `Machine` teardown order.

**Architecture:** Four cleanly decoupled refactors respecting the 6-layer include DAG: (1) Layer 0 `CsrBank` delegates PMP and `Sdtrig` to `PmpUnit`/`TriggerUnit` and reports `csr_change::*` mapped in Layer 2 `ApplyCsrChanges`; (2) Layer 1 `Mmu` delegates page-table walking and debug inspection to `PageTableWalker`/`GuestMemoryInspector`, while `CpuState::debug_exit_pending` separates host debugger stops from architectural `trap_pending`; (3) Layer 4 `HartContext::ResetToBoot()` unifies cold boot and warm reboot (fixing stale `Mmu` bank/NAPOT state) alongside structured `MachineConfig`; (4) Layer 4 `GdbSessionController` isolates ~430 lines of GDB orchestration behind narrow `GdbHostHooks` with RAII fd-unwatch and safe reverse-order `Machine` destruction.

**Tech Stack:** C++20, CMake / Ninja, GoogleTest, AsmJit (ARM64 + x86_64 stubs), `scripts/check_include_dag.py`, `clang-format`.

**Spec:** `docs/superpowers/specs/2026-12-09-core-mmu-machine-decomposition-design.md`

## Global Constraints
- Follow `.clang-format` across all modified/created C++ files (`clang-format --dry-run --Werror`).
- Use logical blank lines separating logical blocks and detailed comments explaining invariants, locking/lifetime rules, and architectural specs; zero `phase*`/`track*` jargon in commits or new comments.
- All targets must compile cleanly with `-DPRISM_WARNINGS_AS_ERRORS=ON` (`-Wall -Wextra -Wpedantic -Werror`) across `default`, `debug`, `asan-ubsan`, and `tsan`.
- `src/jit/x86_64/*.cpp` (including touched `x86_64_stubs.cpp`) must pass `clang++ -fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1` in both Debug and `-O2 -DNDEBUG` Release.
- `scripts/check_include_dag.py --verbose` must pass with 0 violations (no `spdlog/*`, `uv.h`, `asmjit/*` leaked into `.hpp` headers; `core` stays Layer 0 `{}`; `mmu` stays Layer 1 `{"core"}`).
- Preserve `CpuState` standard-layout, trivially-copyable POD, and `sizeof(CpuState) <= 4096` invariants.
- Commit in 4 small, logically grouped Conventional Commits.

## Review Focus
- **`IrInterpreter` inner fallback on watchpoints**: Both outer (`if (!ok || cpu.HasPendingExit())`) AND inner (`if (!cpu.HasPendingExit()) { cpu.trap_pending = true; }`) guards in `GUEST_LOAD`, `GUEST_STORE`, `CBO_ZERO`, and `CALL_HELPER` must check `HasPendingExit()` so `IR_INTERP` watchpoint hits never re-set `trap_pending = true` (pinned by Task 2 `test_gdb_stub.cpp` in both JIT & IR_INTERP modes).
- **`ExecutionEngine` clear-on-exit invariant for `debug_exit_pending`**: `RunIrInterpBlock` and `JitExecutionEngine::RunSlice` must always clear `cpu.debug_exit_pending = false` before returning and report watchpoint stops via `SliceOutcome::hit_watchpoint` / `bool ExecutionEngine::StepOne(...)` so no caller ever receives an armed JIT/IR abort flag (pinned by Task 2 `test_gdb_stub.cpp`).
- **Cross-page `Mmu::Store` two-page pre-validation before A/D commit**: `PageTableWalker::CommitAdUpdate(..., bool& retry_walk)` must preserve the 3-way committed / concurrent-retry / fault contract, and `Mmu::Store` must still validate both pages and both PTE PMPs before committing either A/D update (pinned by Task 2 `test_mmu_tlb.cpp` existing cross-page & PMP tests).
- **Non-consuming `GdbSessionController::IsWakeRequested()` in WFI CV predicate**: `SmpCoordinator::HandleWfiIdle`'s CV predicate must call non-consuming `IsWakeRequested()`, while `PollPrimarySocket` calls `ConsumeWakeRequested()` — never consume the flag inside the CV predicate (pinned by Task 4 `test_gdb_stub.cpp` SMP Ctrl-C / WFI tests under TSan).
- **`Machine` teardown order on abnormal exit**: `io_loop_` declared before `console_`, `user_net_`, `board_`, and `gdb_`; `~Machine()` calls `board_->ShutdownAsyncIo()`, clears `board_->Rtc().SetAlarmScheduler({}, {})`, detaches `gdb_`/`console_`/`user_net_`, and stops `io_loop_` (pinned by Task 4 ASan + TSan `test_gdb_stub` / `test_machine_elf` / `test_smp` suites).

---

### Task 1: Extract `PmpUnit` & `TriggerUnit` and Pure Architectural `csr_change::*`

**Files:**
- Create: `src/core/pmp_unit.hpp`
- Create: `src/core/pmp_unit.cpp`
- Create: `src/core/trigger_unit.hpp`
- Create: `src/core/trigger_unit.cpp`
- Modify: `CMakeLists.txt` (add `src/core/pmp_unit.cpp`, `src/core/trigger_unit.cpp` to `prism_core`)
- Modify: `src/core/csr.hpp`
- Modify: `src/core/csr.cpp`
- Modify: `src/core/runtime_helpers.hpp` (`ApplyCsrWriteEffects` -> `ApplyCsrChanges`)
- Modify: `src/runtime/runtime_helpers.cpp` (implement `ApplyCsrChanges` mapping; simplify `HelperSfenceVma`)
- Modify: `src/machine/gdb_adapter.cpp` (`DebugWriteWithChanges`, `ApplyCsrChanges`)
- Modify: `tests/unit/test_csr_trap.cpp`
- Modify: `tests/unit/test_mmu_tlb.cpp`
- Modify: `tests/unit/test_machine_components.cpp`
- Modify: `tests/diff/test_ir_vs_jit.cpp`

**Interfaces:**
- Produces:
  - `class PmpUnit` (`Reset`, `ReadCfg`, `WriteCfg`, `ReadAddr`, `WriteAddr`, `HasActive`, `CheckRange`, `CheckPageUniform`) in `src/core/pmp_unit.{hpp,cpp}`.
  - `class TriggerUnit` (`Reset`, `ReadTselect`, `WriteTselect`, `ReadTdata`, `WriteTdata`, `ReadTinfo`, `HasExecOnPage`, `HasDataOnPage`, `MatchExec`, `MatchData`) in `src/core/trigger_unit.{hpp,cpp}`.
  - `namespace prism::csr_change` (`kNone`, `kAddressTranslation`, `kTranslationMode`, `kMxr`, `kPmp`, `kTriggers`, `kExecMode`, `kInterruptOrTrapCtrl`, `kContextChangedMask`).
  - `CsrWriteResult::changes`, `CsrDescriptor::{write_changes, write_with_changes}`, `CsrBank::{WriteWithChanges, DebugWriteWithChanges}`, `ApplyCsrChanges(...)`.

- [ ] **Step 1: Create `src/core/pmp_unit.{hpp,cpp}` and `src/core/trigger_unit.{hpp,cpp}`**
  - Move `PmpRule`, 16-region state (`pmpcfg0_`, `pmpcfg2_`, `pmpaddr_`, `rules_`, `fast_rwx_*`, `active_count_`, `has_locked_`), `RebuildRules`, `CheckRange`/`CheckRangeSlow`/`CheckRangeFrom`, `CheckPageUniform`, `ReadCfg`/`WriteCfg`/`ReadAddr`/`WriteAddr` into `PmpUnit` (zero dependency on `CsrBank`/`CpuState`). Note `pmp_unit.hpp` may include `core/types.hpp` (and define PMP constants or include `core/csr_defs.hpp`? Better: define PMP bit constants in `pmp_unit.hpp` or keep them in `csr::` namespace inside `pmp_unit.hpp` / `trigger_unit.hpp` so `csr.hpp` includes `pmp_unit.hpp` & `trigger_unit.hpp` without circular includes!).
  - Move `DebugTrigger`, `tselect_`, `triggers_`, `*_priv_mask_`, `LegalizeMcontrol6`, `DecodeMcontrol6Range`, `IsNativeTriggerSuppressed(cur_priv, mstatus, medeleg)`, `RebuildCache`, `HasExecOnPage`/`HasDataOnPage`/`HasOnPageSlow`, `MatchExec`/`MatchData`, `ReadTselect`/`WriteTselect`/`ReadTdata`/`WriteTdata`/`ReadTinfo` into `TriggerUnit`. (`trigger_unit.hpp` includes `core/isa_config.hpp`, `core/types.hpp`; `trigger_unit.cpp` includes `core/watchpoint.hpp`.)
  - Register `src/core/pmp_unit.cpp` and `src/core/trigger_unit.cpp` in `prism_core` in `CMakeLists.txt`.

- [ ] **Step 2: Refactor `src/core/csr.{hpp,cpp}` to compose `PmpUnit` + `TriggerUnit` and emit pure `csr_change::*`**
  - Replace `namespace csr_effect` with `namespace csr_change` (`kAddressTranslation`, `kTranslationMode`, `kMxr`, `kPmp`, `kTriggers`, `kExecMode`, `kInterruptOrTrapCtrl`, `kContextChangedMask`).
  - Rename `CsrWriteResult::effects` -> `changes`, `CsrDescriptor::{write_effects, write_with_effects}` -> `{write_changes, write_with_changes}`, `CsrBank::{WriteWithEffects, DebugWriteWithEffects}` -> `{WriteWithChanges, DebugWriteWithChanges}`.
  - Embed `PmpUnit pmp_;` and `TriggerUnit triggers_;` in `CsrBank`; forward public PMP/Trigger methods inline; forward the 9 thin private CSR handlers (`ReadPmp*`, `WritePmp*`, `ReadT*`, `WriteT*`) to `pmp_` / `triggers_` returning `csr_change::kPmp` / `csr_change::kTriggers` on mutation.
  - Ensure `CsrBank::Reset()` calls `pmp_.Reset()` and `triggers_.Reset()` and `sizeof(CsrBank) < 2048U` still holds!

- [ ] **Step 3: Implement Layer 2 mapping in `ApplyCsrChanges` and update all callers**
  - In `src/core/runtime_helpers.hpp` & `src/runtime/runtime_helpers.cpp`: rename `ApplyCsrWriteEffects` -> `ApplyCsrChanges`; implement exact mapping from Spec §5.1.3 (`kPmp | kTriggers` -> `FlushAllTlb`, else `kAddressTranslation` -> `FlushSv39Tlb`; `kAddressTranslation | kTranslationMode | kMxr | kPmp` -> `SyncActiveTlb` + `mmu == nullptr && kMxr` fallback; `kAddressTranslation | kPmp | kTriggers | kExecMode` -> `on_flush_vaddr_cache()`; `changes != kNone` -> `cpu.exec_budget = 0`).
  - In `HelperSfenceVma`: invoke `on_flush_vaddr_cache()` + `cpu->exec_budget = 0` directly.
  - Update `src/machine/gdb_adapter.cpp` (`DebugWriteWithChanges`, `ApplyCsrChanges`).

- [ ] **Step 4: Update existing callers & add unit tests**
  - Update `WriteWithEffects` / `DebugWriteWithEffects` / `csr_effect::*` references in `tests/unit/test_csr_trap.cpp`, `tests/unit/test_mmu_tlb.cpp`, `tests/unit/test_machine_components.cpp`, and `tests/diff/test_ir_vs_jit.cpp`.
  - Add direct unit tests in `tests/unit/test_csr_trap.cpp` for `PmpUnit`, `TriggerUnit`, and `ApplyCsrChanges` mapping (verifying `kTranslationMode` syncs TLB without flushing vaddr cache, `kExecMode` flushes vaddr cache without flushing TLB, `kAddressTranslation` flushes Sv39 + vaddr + syncs, `kPmp`/`kTriggers` flush all 4 banks + vaddr, and `kInterruptOrTrapCtrl` exits slice only).

- [ ] **Step 5: Format, verify, and commit**
  - `clang-format --dry-run --Werror` on all modified/created files.
  - `python3 scripts/check_include_dag.py --verbose` (0 violations; `core` stays Layer 0 `{}`).
  - `cmake --preset default -DPRISM_WARNINGS_AS_ERRORS=ON && cmake --build --preset default --parallel && ctest --preset default --output-on-failure --timeout 120 -j 8`.
  - Commit: `refactor(core): extract PmpUnit, TriggerUnit, and architectural csr_change mask`

---

### Task 2: Extract `PageTableWalker` & `GuestMemoryInspector` and Add `CpuState::debug_exit_pending`

**Files:**
- Create: `src/mmu/page_table_walker.hpp`
- Create: `src/mmu/page_table_walker.cpp`
- Create: `src/mmu/guest_memory_inspector.hpp`
- Create: `src/mmu/guest_memory_inspector.cpp`
- Modify: `CMakeLists.txt` (add `src/mmu/page_table_walker.cpp`, `src/mmu/guest_memory_inspector.cpp` to `prism_mmu`)
- Modify: `src/mmu/mmu.hpp`
- Modify: `src/mmu/mmu.cpp`
- Modify: `src/core/cpu_state.hpp` (add `bool debug_exit_pending = false;` + `HasPendingExit()`)
- Modify: `src/core/runtime_helpers.hpp` (delete `bool gdb_watch_hit = false;`)
- Modify: `src/runtime/runtime_helpers.cpp` (set `cpu->debug_exit_pending = true;` without touching `trap_pending`/`pending_trap`)
- Modify: `src/jit/jit_abi_offsets.hpp` (`kDebugExitPendingOffset` + `static_assert`)
- Modify: `src/jit/arm64/arm64_stubs.cpp` (check `trap_pending | debug_exit_pending` in `EmitHelperBlrAndTrapCheck`)
- Modify: `src/jit/x86_64/x86_64_stubs.cpp` (check `trap_pending` and `debug_exit_pending` in `EmitHelperCallAndTrapCheck`)
- Modify: `src/ir/ir_interpreter.cpp` (update BOTH outer and inner guards to `cpu.HasPendingExit()`)
- Modify: `src/machine/execution_engine.hpp` (`virtual bool StepOne(...)`)
- Modify: `src/machine/execution_engine.cpp` (clear `debug_exit_pending` on exit, return `hit_watchpoint` from `StepOne` & `SliceOutcome`)
- Modify: `src/machine/machine.hpp` & `src/machine/machine.cpp` (propagate `hit_watchpoint` from `StepOneInstruction` / `SliceOutcome`, remove all `gdb_watch_hit` references)
- Modify: `tests/unit/test_mmu_tlb.cpp` & `tests/unit/test_gdb_stub.cpp`

**Interfaces:**
- Produces:
  - `enum class WalkAccessPolicy : uint8_t { FETCH, LOAD, STORE, CBO_READ_OR_WRITE, CBO_WRITE, DEBUG }`, `struct PageWalkResult`, `class PageTableWalker` (`Walk`, `CommitAdUpdate(..., bool& retry_walk)`, `Translate(const CpuState&, ...)`, `CheckCboM(const CpuState&, ...)`) in `src/mmu/page_table_walker.{hpp,cpp}`.
  - `class GuestMemoryInspector` (`TranslateDebug`, `DebugRead`, `DebugWrite`) in `src/mmu/guest_memory_inspector.{hpp,cpp}`.
  - `CpuState::debug_exit_pending` (`bool`, 1-byte) + `CpuState::HasPendingExit()`, `jit_abi::kDebugExitPendingOffset`, `bool ExecutionEngine::StepOne(...)`.

- [ ] **Step 1: Create `src/mmu/page_table_walker.{hpp,cpp}` and `src/mmu/guest_memory_inspector.{hpp,cpp}`**
  - Move `DecodeLeafPte`, `ResolvePagedMode`, `IsCanonicalPagedVaddr`, `ReadPteAtomic`, `Walk` (parameterized by `WalkAccessPolicy`), `CommitAdUpdate(..., bool& retry_walk)`, `Translate(const CpuState&, ...)`, and `CheckCboM(const CpuState&, ...)` (collapsing the 102-line duplicated walk to ~25 lines!) into `PageTableWalker`.
  - Move `TranslateDebug`, `DebugRead` (via `bus_.PeekPhys`), and `DebugWrite` (firing `on_code_page_write_` on DRAM code pages) into `GuestMemoryInspector`.
  - Register both `.cpp` files in `prism_mmu` in `CMakeLists.txt`.
  - Update `Mmu` (`mmu.{hpp,cpp}`) to declare `on_code_page_write_` BEFORE value members `PageTableWalker walker_` and `GuestMemoryInspector inspector_`, delegate `Translate`, `FetchNoTrap`, `CheckCboM`, `TranslateDebug`, `DebugRead`, `DebugWrite`, and use `walker_.Walk` + `walker_.CommitAdUpdate` in cross-page `Mmu::Store` preserving two-page pre-validation.

- [ ] **Step 2: Add `CpuState::debug_exit_pending` and wire JIT stubs, IR interpreter, runtime helpers, and `ExecutionEngine`**
  - `src/core/cpu_state.hpp`: add `bool debug_exit_pending = false;` after `trap_pending` + `constexpr bool HasPendingExit() const noexcept`.
  - `src/core/runtime_helpers.hpp`: delete `bool gdb_watch_hit = false;`.
  - `src/runtime/runtime_helpers.cpp`: in `CheckDataWatchOrTrigger`, set `cpu->debug_exit_pending = true; env->gdb_watch_info = hit; cpu->pc = pc; cpu->instret += insns;` — do NOT touch `cpu->trap_pending` or `cpu->pending_trap`.
  - `src/jit/jit_abi_offsets.hpp`: add `kDebugExitPendingOffset` + `static_assert(kDebugExitPendingOffset <= 4095)`.
  - `src/jit/arm64/arm64_stubs.cpp`: in `EmitHelperBlrAndTrapCheck`, `ldrb w16, [x19, #kTrapPendingOffset]`, `ldrb w17, [x19, #kDebugExitPendingOffset]`, `orr w16, w16, w17`, `cbnz w16, ctx.exit_trap_label`.
  - `src/jit/x86_64/x86_64_stubs.cpp`: in `EmitHelperCallAndTrapCheck`, `cmp byte [r12 + kTrapPendingOffset], 0; jne exit_trap_label; cmp byte [r12 + kDebugExitPendingOffset], 0; jne exit_trap_label`.
  - `src/ir/ir_interpreter.cpp`: update BOTH outer and inner abort guards in `GUEST_LOAD`, `GUEST_STORE`, `CBO_ZERO`, and `CALL_HELPER` to check `cpu.HasPendingExit()`.
  - `src/machine/execution_engine.{hpp,cpp}` & `src/machine/machine.{hpp,cpp}`: `SharedIrRuntimeHooks` returns `!cpu.HasPendingExit()`; `RunIrInterpBlock` and `JitExecutionEngine::RunSlice` check `if (hart.cpu.debug_exit_pending)` -> clear `hart.cpu.debug_exit_pending = false` and return `hit_watchpoint = true` (leaving `trap_pending` untouched); change `ExecutionEngine::StepOne` to return `bool` (`hit_watchpoint`); update `Machine::StepOneInstruction` / `ServeGdbSession` / `RunHartLoop` / `PerformWarmReboot` to use `hit_watchpoint` / `debug_exit_pending` instead of `gdb_watch_hit` (and clear `cpu.debug_exit_pending = false` on warm reboot).

- [ ] **Step 3: Add targeted unit tests in `tests/unit/test_mmu_tlb.cpp` and `tests/unit/test_gdb_stub.cpp`**
  - `test_mmu_tlb.cpp`: test `PageTableWalker::CheckCboM` directly (read-or-write `R`-only page passes when `!require_write` and faults when `require_write`, `W`-only page passes, unmapped physical address faults) and `GuestMemoryInspector` (`TranslateDebug`/`DebugRead`/`DebugWrite` leave A/D bits, `trap_pending`, and SoftTLB untouched, while firing `on_code_page_write` on DRAM write).
  - `test_gdb_stub.cpp`: add direct test proving `HelperLoadSlow`/`HelperStoreSlow` (and `RunIrBlock`) watchpoint hit sets `cpu.debug_exit_pending == true` while leaving `cpu.trap_pending == false`, `cpu.pending_trap` untouched, and `cpu.reservation_valid == true`.

- [ ] **Step 4: Format, cross-arch verify, build, test, and commit**
  - `clang-format --dry-run --Werror` on all modified/created files.
  - `python3 scripts/check_include_dag.py --verbose` (0 violations).
  - x86_64 syntax check (`clang++ -fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1 -Isrc -isystem build/vcpkg_installed/arm64-osx/include src/jit/x86_64/*.cpp`) in both Debug & `-O2 -DNDEBUG` Release.
  - `cmake --preset default -DPRISM_WARNINGS_AS_ERRORS=ON && cmake --build --preset default --parallel && ctest --preset default --output-on-failure --timeout 120 -j 8`.
  - Commit: `refactor(mmu): extract PageTableWalker, GuestMemoryInspector, and debug_exit_pending`

---

### Task 3: Add `HartContext::ResetToBoot()` & Group `MachineConfig`

**Files:**
- Create: `src/machine/hart_context.cpp`
- Modify: `CMakeLists.txt` (add `src/machine/hart_context.cpp` to `prism_machine`)
- Modify: `src/machine/hart_context.hpp` (`struct HartBootParams`, `void ResetToBoot(const HartBootParams& boot, bool is_warm_reboot);`)
- Modify: `src/machine/execution_engine.cpp` (remove `HartContext::~HartContext() = default;` moved to `hart_context.cpp`)
- Modify: `src/machine/machine.hpp` (grouped `MachineConfig` with `BootConfig boot`, `PlatformConfig platform`, `DebugConfig debug`, `RuntimeConfig runtime`)
- Modify: `src/machine/machine.cpp` (call `hart->ResetToBoot(...)` in `Create` and `PerformWarmReboot`, update `cfg_.*` accesses)
- Modify: `src/main.cpp`
- Modify: `tests/unit/test_machine_elf.cpp`
- Modify: `tests/unit/test_gdb_stub.cpp`
- Modify: `tests/unit/test_smp.cpp`
- Modify: `tests/unit/test_fdt_boot.cpp`

**Interfaces:**
- Produces:
  - `struct HartBootParams { Addr entry_pc = 0; Addr dtb_addr = 0; Addr fw_dynamic_info_addr = 0; };`
  - `void HartContext::ResetToBoot(const HartBootParams& boot, bool is_warm_reboot);`
  - Grouped `MachineConfig::{boot, platform, debug, runtime}` matching Spec §5.3.2 verbatim.

- [ ] **Step 1: Add `src/machine/hart_context.cpp` and `HartContext::ResetToBoot()`**
  - Move `HartContext::~HartContext() = default;` from `src/machine/execution_engine.cpp:40` into `src/machine/hart_context.cpp` and register `src/machine/hart_context.cpp` in `prism_machine` (`CMakeLists.txt`).
  - Implement `HartContext::ResetToBoot(const HartBootParams& boot, bool is_warm_reboot)`:
    - When `is_warm_reboot`: drain `pending_smc_pages`/`has_pending_smc` under `smc_mu`, call `mmu.FlushAllTlb()` (fixing stale `bank_ctx_` / `has_napot_tlb_entry_`!), call `csrs.Reset()`, preserve `tlb_hits`/`indirect_cache_hits`/`jump_cache_ptr`, reset `cpu = CpuState{}`, restore preserved fields, reset `env.{wfi_requested, suppress_gdb_watchpoints_once, gdb_watch_info}`, `last_instret = 0`, `tick_remainder = 0`.
    - Always: set `cpu.pc = boot.entry_pc`, `cpu.priv = PrivMode::MACHINE`, `cpu.mhartid = hart_id`, `cpu.gpr[10] = hart_id`, `cpu.gpr[11] = boot.dtb_addr`, `cpu.gpr[12] = boot.fw_dynamic_info_addr`, `cpu.tlb_ptr = tlb.Data()`, `cpu.machine_ptr = &env`, `mmu.SyncActiveTlb(cpu, csrs)`, and `if (engine) engine->SyncPriv(*this, PrivMode::MACHINE)`.
  - Call `hart->ResetToBoot(...)` in both `Machine::Create` and `Machine::PerformWarmReboot`.

- [ ] **Step 2: Group `MachineConfig` and migrate all 46 sites**
  - Restructure `MachineConfig` in `src/machine/machine.hpp` into `BootConfig boot`, `PlatformConfig platform`, `DebugConfig debug`, `RuntimeConfig runtime` (keeping `ExecMode`, `ConsoleMode`, `NetMode` at `MachineConfig` scope).
  - Migrate `src/machine/machine.cpp`, `src/main.cpp`, `tests/unit/test_machine_elf.cpp`, `tests/unit/test_gdb_stub.cpp`, `tests/unit/test_smp.cpp`, and `tests/unit/test_fdt_boot.cpp`.

- [ ] **Step 3: Add warm-reboot `Mmu` state regression test in `tests/unit/test_machine_elf.cpp`**
  - Verify `HartContext::ResetToBoot(..., /*is_warm_reboot=*/true)` after enabling Sv39 + installing a NAPOT TLB entry cleanly resets `Mmu` TLB bank context & NAPOT tracking and restores M-mode boot registers (`pc`, `a0`, `a1`, `a2`, `priv`).

- [ ] **Step 4: Format, verify, and commit**
  - `clang-format --dry-run --Werror` on all modified/created files.
  - `python3 scripts/check_include_dag.py --verbose` (0 violations).
  - `cmake --preset default -DPRISM_WARNINGS_AS_ERRORS=ON && cmake --build --preset default --parallel && ctest --preset default --output-on-failure --timeout 120 -j 8`.
  - Commit: `refactor(machine): unify HartContext::ResetToBoot and group MachineConfig`

---

### Task 4: Extract `GdbSessionController` & Harden `Machine` Teardown Order

**Files:**
- Create: `src/machine/gdb_session_controller.hpp`
- Create: `src/machine/gdb_session_controller.cpp`
- Modify: `CMakeLists.txt` (add `src/machine/gdb_session_controller.cpp` to `prism_machine`)
- Modify: `src/machine/machine.hpp`
- Modify: `src/machine/machine.cpp`

**Interfaces:**
- Consumes: `MachineGdbAdapter`, `GdbStub`, `HartContext`, `SmpCoordinator`, `IoEventLoop`, `StepOneInstruction` returning `bool& hit_watchpoint` from Tasks 2–3.
- Produces:
  - `struct GdbHostHooks` (`step_one`, `sync_irq_and_deliver`, `sigint_received`, `flush_all_jit`)
  - `class GdbSessionController` (`Create`, RAII `~GdbSessionController()` calling `SyncWatch(false)`, `BoundPort`, `WaitOnStart`, `ResetForRun`, `ResetForWarmReboot`, `SyncWatch`, `ActiveBreakpoints`, `BreakpointStopReason`, `HasPollFd`, `IsWakeRequested`, `ConsumeWakeRequested`, `ConsumeWfiInterrupted`, `MarkWfiInterrupted`, `StopEpoch`, `ShouldNotifyExit`, `NotifyExit`, `EnterInitialPause`, `PollPrimarySocket`, `EnterStop`, `ServeSession`, `ClearBreakpointsAtSafepoint`).

- [ ] **Step 1: Create `src/machine/gdb_session_controller.{hpp,cpp}`**
  - Forward-declare `namespace spdlog { class logger; }` in `gdb_session_controller.hpp` (NEVER include `<spdlog/...>` in `.hpp`!).
  - Move all GDB session state (`adapter_`, `stub_`, `gdb_wake_requested_`, `gdb_wfi_interrupted_`, `gdb_stop_epoch_`, `gdb_exit_notified_`, `gdb_watch_id_`, `watched_gdb_fd_`) and orchestration (`SyncWatch`, `ShouldNotifyExit`, `ServeSession`, `EnterStop`, `ClearBreakpointsAtSafepoint`, `PollPrimarySocket`, `EnterInitialPause`) out of `Machine`.
  - Ensure `~GdbSessionController()` calls `SyncWatch(false)` before `stub_` closes fds, and `IsWakeRequested()` is strictly non-consuming (`load(std::memory_order_acquire)`) for `SmpCoordinator::HandleWfiIdle`'s CV predicate.
  - Register `src/machine/gdb_session_controller.cpp` in `prism_machine` (`CMakeLists.txt`).

- [ ] **Step 2: Simplify `Machine` and harden member declaration / teardown order**
  - Reorder `Machine` members in `src/machine/machine.hpp` to: `io_loop_` -> `console_` -> `user_net_` -> `board_` -> `shared_tb_store_` -> `harts_` -> `smp_` -> `gdb_` (with detailed reverse-destruction comment).
  - In `~Machine()`:
    1. If `board_`: `board_->ShutdownAsyncIo()` and `board_->Rtc().SetAlarmScheduler({}, {})`.
    2. If `gdb_`: `gdb_->SyncWatch(false)`.
    3. If `console_`: `console_->DetachFromEventLoop()`.
    4. If `user_net_`: `user_net_->DetachFromEventLoop()`.
    5. If `io_loop_`: `io_loop_->Stop()`.
  - Update `Machine::Create`, `PerformWarmReboot`, `RunHartLoop`, `Run`, `GdbBoundPort` to delegate cleanly to `gdb_`.

- [ ] **Step 3: Format, verify, and commit**
  - `clang-format --dry-run --Werror src/machine/gdb_session_controller.hpp src/machine/gdb_session_controller.cpp src/machine/machine.hpp src/machine/machine.cpp`.
  - `python3 scripts/check_include_dag.py --verbose` (0 violations).
  - `cmake --preset default -DPRISM_WARNINGS_AS_ERRORS=ON && cmake --build --preset default --parallel && ctest --preset default --output-on-failure --timeout 120 -j 8`.
  - Commit: `refactor(machine): extract GdbSessionController and harden Machine teardown order`

---

### Task 5: Whole-Branch Final Review & Full Verification Matrix

- [ ] **Step 1: Dispatch Whole-Branch Final Reviewer (`pro`)** auditing all Track 6A commits against spec and plan.
- [ ] **Step 2: Run full verification matrix**:
  - `python3 scripts/check_include_dag.py --verbose`
  - `python3 scripts/gen_decoder.py --input src/frontend/rv64_isa.def --validate-only` & `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v`
  - Repo-wide `clang-format --dry-run --Werror` across `src/` and `tests/`
  - x86_64 `-fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1` on `src/jit/x86_64/*.cpp` (Debug & `-O2 -DNDEBUG` Release)
  - All 4 CMake presets (`default`, `debug`, `asan-ubsan`, `tsan`) with `-DPRISM_WARNINGS_AS_ERRORS=ON` and `ctest --output-on-failure --timeout 120 -j 8`
  - Clean `git status --short`.
