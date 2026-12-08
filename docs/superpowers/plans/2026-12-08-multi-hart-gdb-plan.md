# Multi-Hart GDB Remote Debugging (All-Stop SMP) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline execution) or superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable QEMU-compatible all-stop multi-hart GDB Remote Serial Protocol (RSP) debugging (`--smp N --gdb ...`) across both `--exec jit` (`SharedTbStore`) and `--exec ir-interp`, with full per-hart thread awareness (`qfThreadInfo`, `qC`, `Hg`/`Hc`, `T<tid>`, `qThreadExtraInfo`, multi-clause `vCont`), deadlock-free safepoint all-stop coordination, and end-to-end `riscv64-elf-gdb` verification on `xv6-riscv --smp 3`.

**Architecture:** `GdbTarget` becomes stateless with respect to thread selection (taking explicit `uint32_t hart_id`), while `GdbStub` owns `stop_hart_`, `general_hart_`, and `continue_hart_` using 1-based `{:02x}` thread IDs. `Machine` unifies GDB all-stop with `SmpCoordinator::RunAtSafepoint` (never nesting `safepoint_mu_` and `wake_mu_`), serves initial `--gdb` entry pause before spawning secondary hart threads, routes abrupt running-time disconnects through a safepoint, tracks `gdb_stop_epoch_` to retry interrupts preempted by `CodeCache` flushes, and bumps `SmpCoordinator::wfi_wake_epoch_` on resume so stepped/PC-modified WFI harts wake in 0 ms.

**Tech Stack:** C++20, POSIX TCP sockets / `poll()`, `std::thread` / `std::mutex` / `std::condition_variable` / `std::atomic`, GoogleTest, `pytest` + `riscv64-elf-gdb`.

**Spec:** `docs/superpowers/specs/2026-12-08-multi-hart-gdb-design.md`

## Global Constraints

- C++20 (`-Wall -Wextra -Wpedantic`), formatted strictly with `.clang-format`, with logical blank lines and detailed comments explaining concurrency invariants and lock ordering.
- Never nest `SmpCoordinator::safepoint_mu_` with `wake_mu_` or `SharedTbStore::mu_`; never hold `safepoint_mu_` across blocking TCP `poll()` in `GdbStub::ServeUntilResume()`; never mutate `all_breakpoints_` or flush `SharedTbStore` outside a safepoint while secondary harts are running.
- Preserve 100% backward compatibility with all existing `--smp 1` GDB unit tests (`QC01`, `m01`, `S02`, `T05swbreak:;thread:01;`).
- Grouped commits by subsystem with meaningful commit messages (no `phaseXXX` wording); do not push to remote.

## Review Focus

1. **Abrupt running-time disconnect under SMP:** Closing the GDB client socket while harts `1..N-1` are running must NOT clear `all_breakpoints_` or flush `SharedTbStore` outside a safepoint, and must detach `IoEventLoop` before `::close(client_fd_)` (pinned by `PollRunningDeferredDisconnect` + SMP disconnect unit test in Task 1 & Task 3).
2. **`Ctrl-C` / late-attach racing `SharedTbStore` flush:** When `RunAtSafepoint()` returns `false` on Hart 0 because a sibling hart won for a `CodeCache` flush, `gdb_stop_epoch_` stays unchanged so Hart 0 retries and never drops the interrupt or leaves `gdb_watch_id_` disarmed (pinned by `EnterGdbStop` epoch retry in Task 3).
3. **Stepping / PC-modifying a `WFI`-parked secondary hart:** Waking `WFI` harts via `wfi_wake_epoch_` + `NotifyWakeAll()` outside `safepoint_mu_` must immediately resume the stepped/PC-modified hart without data races on `RuntimeEnv::wfi_requested` or false `CLINT::AdvanceTo` warps (pinned by `SmpCoordinator` + live SMP WFI Ctrl-C/step test in Task 2 & Task 3).
4. **Cross-hart step then continue without removing breakpoint:** Stopping at `BP_A` on Hart 1, stepping Hart 0 (`vCont;s:1;c`), then sending `c` must step Hart 1 over `BP_A` (tracked via `reported_bp_harts_`) without swallowing first-time breakpoint hits on untouched sibling harts (pinned by multi-hart `GdbMachineTest` in Task 3).
5. **Pipelined `$c#63\x03` and single `W<exit_code>` delivery:** Buffered events in `RspParser` (`HasPendingEvents()`) must immediately re-arm `gdb_wake_requested_` after `CONTINUE`, and termination triggered by ANY hart must emit `W<exit_code>` exactly once (pinned by `GdbMachineTest` in Task 3).

---

### Task 1: Stateless Multi-Hart `GdbTarget`, `RspParser::HasPendingEvents`, and Multi-Hart RSP in `GdbStub`

**Files:**
- Modify: `src/debug/gdb_target.hpp`
- Modify: `src/debug/gdb_rsp.hpp`
- Modify: `src/debug/gdb_stub.hpp`
- Modify: `src/debug/gdb_stub.cpp`
- Modify: `src/machine/gdb_adapter.hpp`
- Modify: `src/machine/gdb_adapter.cpp`
- Modify: `src/machine/machine.cpp` (minimal callsite alignment for `GdbResumeRequest` & `MachineGdbAdapter` constructor)
- Test: `tests/unit/test_gdb_stub.cpp`

**Interfaces (Task 1):**
- Produces (`src/debug/gdb_target.hpp`):
  - `struct GdbResumeRequest { GdbAction action = GdbAction::NONE; uint32_t target_hart = 0U; };`
  - `GdbTarget::{HartCount, ThreadExtraInfo, ReadReg(hart_id, ...), WriteReg(hart_id, ...), ReadMemory(hart_id, ...), WriteMemory(hart_id, ...)}`.
- Produces (`src/debug/gdb_rsp.hpp`):
  - `bool RspParser::HasPendingEvents() const noexcept { return !events_.empty(); }`
- Produces (`src/debug/gdb_stub.hpp`):
  - `bool HasPendingEvents() const noexcept;`
  - `bool PollRunningDeferredDisconnect(bool& out_disconnected);`
  - `GdbResumeRequest ServeUntilResume(GdbStopReason stop_reason, uint32_t stop_hart, int exit_code, const std::function<bool()>& should_abort);`
  - `std::string HandlePacketForTest(std::string_view payload, GdbStopReason current_stop, GdbResumeRequest& out_req, uint32_t stop_hart = 0U);` (plus compatibility overload taking `GdbAction&`).
- Produces (`src/machine/gdb_adapter.hpp`):
  - `MachineGdbAdapter(std::vector<std::unique_ptr<HartContext>>& harts, const IsaConfig& isa, std::function<void()> on_flush_all_jit);`

- [ ] **Step 1: Update `GdbTarget`, `RspParser`, `GdbStub`, and `MachineGdbAdapter` for multi-hart RSP**
  - Implement 1-based `{:02x}` thread IDs, `qfThreadInfo`/`qsThreadInfo`, `qC`, `T<tid>`, `qThreadExtraInfo,<tid>`, `Hg<tid>`, `Hc<tid>`, multi-clause `vCont`, thread-tagged `FormatStopReply` (`S02` when `HartCount() == 1`, `T02thread:{:02x};` when `> 1`), and `PollRunningDeferredDisconnect`.
  - Update `MachineGdbAdapter` to address any `hart_id` in `harts_` and format `ThreadExtraInfo` (`"Hart N (M/S/U[, WFI])"`).
  - Keep `Machine::Create` / `RunHartLoop` compiling cleanly against the new signatures.

- [ ] **Step 2: Add `GdbStubTest.MultiHartThreadQueriesSelectionVContAndStopReplies` in `tests/unit/test_gdb_stub.cpp`**
  - Update `MockGdbTarget` to support configurable `hart_count` (`1..N`) with independent per-hart GPR/FPR/PC/CSR/priv/memory state.
  - Test `qfThreadInfo` (`m01,02,03`), `qsThreadInfo` (`l`), `qC`, `T01`..`T04`, `qThreadExtraInfo,2`, `Hg2` + `g`/`p`/`P`/`m`/`M`, `Hc3` + `s`, `vCont;s:2;c` -> `STEP` on Hart 1, `vCont;c`, `T05swbreak:;thread:02;`, `T02thread:03;`, and invalid tid rejection (`E01`).

- [ ] **Step 3: Build, run `GdbRspTest|GdbStubTest|GdbMachine`, and commit**
  - Commit: `feat(gdb): add multi-hart RSP thread protocol and stateless GdbTarget`.

---

### Task 2: Unlocked `SmpCoordinator::RunAtSafepoint` Action Execution & `wfi_wake_epoch_`

**Files:**
- Modify: `src/machine/smp_coordinator.hpp`
- Modify: `src/machine/smp_coordinator.cpp`
- Test: `tests/unit/test_machine_components.cpp`

**Interfaces:**
- Produces (`src/machine/smp_coordinator.hpp`):
  - `bool RunAtSafepoint(const std::function<void()>& action, bool wake_wfi_after = false);`

- [ ] **Step 1: Update `SmpCoordinator` (`src/machine/smp_coordinator.{hpp,cpp}`)**
  - Add `std::atomic<uint64_t> wfi_wake_epoch_{0ULL};` (reset in `ResetRunState()` and `PrepareForReboot()`).
  - In `HandleWfiIdle`: snapshot `wfi_wake_epoch_` before `WfiSafepointGuard` and return `true` from `has_enabled_wake()` when `SafepointRequested()` or `wfi_wake_epoch_` changed (without clearing `hart.env.wfi_requested` unless `ext_woke || irq_pending`).
  - In `RunAtSafepoint`: unlock `safepoint_mu_` around `action()` (while keeping `safepoint_requested_ == true`), re-lock to clear `safepoint_requested_` and notify `safepoint_cv_`, unlock `safepoint_mu_`, and when `wake_wfi_after == true` bump `wfi_wake_epoch_` and call `NotifyWakeAll()`.

- [ ] **Step 2: Add `MachineComponentsTest.SafepointUnlocksActionAndWakesSteppedWfiHart` in `tests/unit/test_machine_components.cpp`**
  - Park Hart 1 in `HandleWfiIdle`, run `RunAtSafepoint([&]() { harts[1]->env.wfi_requested = false; }, /*wake_wfi_after=*/true)` from Hart 0, verify `HandleWfiIdle` returns promptly without waiting out the WFI timeout and without deadlocking.

- [ ] **Step 3: Build, run `MachineComponentsTest|SmpTest`, and commit**
  - Commit: `feat(smp): unlock safepoint action and add WFI wake epoch for GDB resume`.

---

### Task 3: Multi-Hart All-Stop GDB Execution, Stepping, & Disconnect Handling in `Machine`

**Files:**
- Modify: `src/machine/machine.hpp`
- Modify: `src/machine/machine.cpp`
- Modify: `src/machine/execution_engine.cpp` (`JitExecutionEngine` `safepoint_requested` parity)
- Test: `tests/unit/test_gdb_stub.cpp`

**Interfaces:**
- Consumes: Task 1 (`GdbStub::{ServeUntilResume, PollRunningDeferredDisconnect, HasPendingEvents}`, `MachineGdbAdapter`), Task 2 (`SmpCoordinator::RunAtSafepoint(..., wake_wfi_after)`).
- Produces: `--smp N --gdb <addr>` (`--gdb-wait` / `--gdb-nowait`) across both `JIT` (`SharedTbStore`) and `IR_INTERP`.

- [ ] **Step 1: Wire multi-hart all-stop GDB into `Machine` (`src/machine/machine.{hpp,cpp}`)**
  - Remove `cfg.num_harts > 1U && !cfg.gdb_listen.empty()` rejection in `Machine::Create`.
  - Wire `on_flush_all_jit_` to flush `shared_tb_store_->FlushAll()` directly + `smp_->FlushAllHartJit(*h)` for every hart (never re-entering `RunAtSafepoint`).
  - Implement `Machine::ServeGdbSession(uint32_t initial_stop_hart, GdbStopReason initial_reason)` with `gdb_stop_epoch_`, `gdb_exit_notified_`, `reported_bp_harts_`, `STEP` on `req.target_hart`, `CONTINUE` step-over on `cur_hart` + `initial_stop_hart`, and `HasPendingEvents()` re-arming for pipelined `$c#63\x03`.
  - Implement `Machine::EnterGdbStop(uint32_t hart_id, GdbStopReason reason)` with `gdb_stop_epoch_` retry loop so a concurrent `CodeCache` flush never drops `Ctrl-C` or late-attach.
  - Serve initial `--gdb` entry pause (`initial_gdb_wait`) in `Machine::Run()` **before** spawning worker threads `H1..H(N-1)`.
  - Pass `active_bps` to every hart in `RunHartLoop`; handle `gdb_event` on Hart 0 via `SyncGdbWatch(false)` -> `PollRunningDeferredDisconnect(disconnected)` -> `EnterGdbStop` / safepoint `ClearAllBreakpoints` / `SyncGdbWatch(true)`.
  - Emit `NotifyExit` exactly once after worker join on non-reboot exit when `!gdb_exit_notified_`.

- [ ] **Step 2: Add live multi-hart `GdbMachineSmpTest` tests in `tests/unit/test_gdb_stub.cpp`**
  - Parameterized over both `JIT` and `IR_INTERP` (`--smp 2` / `--smp 3`):
    - Entry pause freezes all harts at entry PC; inspect/write independent registers on Hart 0 and Hart 1 (`Hg1`/`Hg2`); single-step Hart 1 (`vCont;s:2;c`) and verify Hart 1 advances while Hart 0 remains frozen.
    - Secondary hart (`Hart 1`) hits software breakpoint -> reports `T05swbreak:;thread:02;`; switch to `Hg1`, step Hart 0 (`vCont;s:1;c`), then `c` without removing breakpoint -> verify Hart 1 steps over its breakpoint cleanly and reaches completion!
    - `Ctrl-C` interrupts a running `--smp 2` guest (Hart 0 in WFI, Hart 1 spinning) -> reports `T02thread:...;`, `detach` lets all harts finish cleanly; plus abrupt client socket close while running cleanly clears breakpoints via safepoint without crashing.

- [ ] **Step 3: Build, run all `Gdb*` tests (Release + ASan+UBSan), and commit**
  - Commit: `feat(machine): enable multi-hart all-stop GDB debugging across JIT and IR`.

---

### Task 4: Real `riscv64-elf-gdb` SMP3 System Test, Full Verification, and `docs/QEMU_GAPS.md`

**Files:**
- Modify: `tests/system/test_gdb_stub.py`
- Modify: `docs/QEMU_GAPS.md`

- [ ] **Step 1: Add `test_gdb_stub_xv6_smp3_threads_breakpoints_stepi_and_detach` in `tests/system/test_gdb_stub.py`**
  - Boot `xv6-riscv` with `--smp 3 --gdb 127.0.0.1:<port> --exec jit`, attach real `riscv64-elf-gdb`, verify `info threads` shows 3 threads with `Hart 0`/`Hart 1`/`Hart 2`, `thread 2` -> `$mhartid == 1`, `thread 3` -> `$mhartid == 2`, `b scheduler` hits, `stepi` advances only the stopped thread while sibling PCs stay unchanged, `bt` succeeds, `delete` + `detach` lets all 3 harts boot `xv6` to `$ ` cleanly.

- [ ] **Step 2: Run full multi-build verification**
  - `clang-format --dry-run --Werror` across all modified files.
  - Release (`build`), Debug (`build-debug`), ASan+UBSan (`build-asan`): all CTest suites (non-socket + socket).
  - `test_riscv_tests.py` (427/427), `test_linux_boot.py` (8/8), `test_gdb_stub.py` (2/2), `test_xv6_smp.py` (1/1).

- [ ] **Step 3: Update `docs/QEMU_GAPS.md` and commit**
  - Mark **Multi-hart GDB debugging** as `[x]` in `docs/QEMU_GAPS.md`.
  - Commit: `test(gdb): add xv6 SMP3 riscv64-elf-gdb system test and update QEMU_GAPS`.
