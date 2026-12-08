# Multi-Hart GDB Remote Debugging (All-Stop SMP) Design

**Date:** 2026-12-08  
**Target:** `prism-rv` RV64GC+ Multi-Hart JIT Full-System Emulator (`main` branch)  
**Scope:** QEMU-compatible all-stop multi-hart GDB Remote Serial Protocol (RSP) support (`--smp N --gdb ...`) across both `--exec jit` (with `SharedTbStore`) and `--exec ir-interp`, covering 1-based per-hart thread awareness (`qfThreadInfo`/`qsThreadInfo`, `qC`, `Hg`/`Hc`, `T<tid>`, `qThreadExtraInfo`, `vCont`, thread-tagged stop replies), global all-stop pause coordination, cross-hart register/CSR/MMU inspection, and deterministic single-hart stepping & breakpoint step-over. (Hardware watchpoints / `Sdtrig` and GDB `QNonStop` mode are explicitly out of scope for this batch.)

---

## 1. Intent & Why

Today `Machine::Create` (`src/machine/machine.cpp`) rejects `--smp > 1` combined with `--gdb`:
- `GdbTarget` (`src/debug/gdb_target.hpp`) and `MachineGdbAdapter` (`src/machine/gdb_adapter.{hpp,cpp}`) only address Hart 0.
- `GdbStub` (`src/debug/gdb_stub.cpp`) hardcodes a single thread (`01`) in `qC`, `qfThreadInfo`, `Hg`/`Hc`, `FormatStopReply`, and ignores thread IDs in `vCont`.
- `Machine::RunHartLoop` only passes `active_bps` to Hart 0 and has no multi-hart all-stop barrier to freeze sibling harts when any hart hits a breakpoint, receives `Ctrl-C`, or pauses at entry.

Enabling multi-hart GDB unlocks full SMP kernel debugging (`xv6-riscv --smp 3`, OpenSBI + Linux 6.12 `--smp 2..4`) using standard `riscv64-elf-gdb` / `gdb-multiarch` commands (`info threads`, `thread N`, `bt`, `info registers`, `b <sym>`, `stepi`, `c`, `Ctrl-C`, `detach`, `kill`).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Stateless multi-hart `GdbTarget` interface (`src/debug/gdb_target.hpp`):**
  - Expose `HartCount()`, `ThreadExtraInfo(uint32_t hart_id)`, and pass `uint32_t hart_id` explicitly into `ReadReg`, `WriteReg`, `ReadMemory`, and `WriteMemory` so all RSP thread-selection state lives solely inside `GdbStub`.
  - Introduce `GdbResumeRequest { GdbAction action; uint32_t target_hart; }` returned by `ServeUntilResume` so `Machine` knows which hart to single-step (`s` / `vCont;s:<tid>`).
- **QEMU-compatible All-Stop Multi-Hart RSP in `GdbStub` (`src/debug/gdb_stub.{hpp,cpp}`):**
  - 1-based two-digit lowercase hex thread IDs (`tid = hart_id + 1`, formatted `{:02x}`: `01`, `02`, ..., matching QEMU `riscv64` and preserving 100% compatibility with existing `--smp 1` unit tests).
  - Support `qfThreadInfo` (`m01,02,...`), `qsThreadInfo` (`l`), `qC` (`QC{:02x}`), `T<tid>` (thread-alive query returning `OK`/`E01`), `qThreadExtraInfo,<tid>` (hex-encoded `"Hart N (M/S/U[, WFI])"`), `Hg<tid>` (general ops thread selector), `Hc<tid>` (continue/step thread selector), `vCont?` (`vCont;c;C;s;S`), and multi-clause `vCont;<act>[:<tid>];...`.
  - Thread-tagged stop replies: `T05swbreak:;thread:{:02x};`, `T05hwbreak:;thread:{:02x};`, `T05thread:{:02x};`, and on `INTERRUPT`: `"S02"` when `HartCount() == 1` (backward compatibility) or `T02thread:{:02x};` when `HartCount() > 1`.
- **Multi-hart `MachineGdbAdapter` (`src/machine/gdb_adapter.{hpp,cpp}`):**
  - Hold `std::vector<std::unique_ptr<HartContext>>& harts_` and service `ReadReg`/`WriteReg`/`ReadMemory`/`WriteMemory`/`ThreadExtraInfo` for any valid `hart_id` (`0..harts_.size()-1`).
  - `AddBreakpoint`/`RemoveBreakpoint`/`ClearAllBreakpoints` flush both `SharedTbStore` (when `--smp > 1`) and every hart's JIT/vaddr cache via `on_flush_all_jit_` while all harts are parked.
- **Deadlock-free All-Stop Coordination via `SmpCoordinator::RunAtSafepoint` (`src/machine/smp_coordinator.{hpp,cpp}`, `src/machine/machine.{hpp,cpp}`):**
  - Unify GDB all-stop with `SmpCoordinator`'s existing safepoint barrier so a concurrent `SharedTbStore` `CodeCache` flush and a GDB breakpoint/Ctrl-C stop serialize cleanly with **zero AB-BA deadlock risk**.
  - Release `safepoint_mu_` around `action()` inside `RunAtSafepoint` (keeping `safepoint_requested_ == true`) so WFI harts transitioning into `LeaveWfiSafepoint()` never stall on the mutex while GDB blocks in `ServeUntilResume()`.
  - Add an atomic `wfi_wake_epoch_` on `SmpCoordinator` (checked alongside `SafepointRequested()` inside `HandleWfiIdle`'s `has_enabled_wake()` predicate, and bumped before `NotifyWakeAll()` when `wake_wfi_after == true`) so GDB-stepped or PC-modified secondary harts wake out of `WFI` in 0 ms with zero data races on `RuntimeEnv::wfi_requested` and zero false `CLINT::AdvanceTo` warps.
  - Eliminate any unsafe breakpoint clearing or `IoEventLoop` fd close outside a safepoint: add `GdbStub::PollRunningDeferredDisconnect(bool& out_disconnected)` + `HasPendingEvents()`, only invoke it on `IoEventLoop` wakeups (detaching `SyncGdbWatch(false)` first), and route abrupt client disconnects through `RunAtSafepoint` to safely clear breakpoints, flush `SharedTbStore`, and re-arm `listen_fd_`.
  - Track `gdb_stop_epoch_` on `Machine` so `EnterGdbStop(..., INTERRUPT)` retries `RunAtSafepoint` if a concurrent `CodeCache` flush won the safepoint first (never losing Ctrl-C or late-attach), and only suppresses the stop if a real GDB session already ran.
  - Serve initial `--gdb` entry pause (`initial_gdb_wait`) **before** spawning worker threads `H1..H(N-1)` so all harts start deterministically frozen at the entry PC (`0x80000000`).
  - Pass `active_bps` to **every** hart in `RunHartLoop` (`all_breakpoints_` is only mutated while all harts are parked at the safepoint, so concurrent read-only lookups from running harts are 100% lock-free and race-free).
  - Track `reported_bp_harts_` inside `ServeGdbSession`: on `CONTINUE`, step-over instruction #0 on `cur_hart` (if at a breakpoint) AND on `initial_stop_hart` (if it reported a breakpoint stop and has not yet stepped off it), while leaving untouched sibling harts alone so their legitimate first-time hits still fire. Single-step (`STEP`) executes 1 instruction on `resume.target_hart` while sibling harts remain parked inside the same safepoint session, then immediately re-enters `ServeUntilResume(TRAP, resume.target_hart, ...)`.
  - Send `NotifyExit(exit_code)` exactly once on termination (even when a secondary hart triggers poweroff / `tohost` / `--max-insns`) while preserving TCP sessions and breakpoints across warm reboots.

### Non-Goals
- GDB Non-Stop mode (`QNonStop:1`, asynchronous `%Stop:` notifications).
- Hardware watchpoints / data triggers (`Z2`/`Z3`/`Z4`, `Sdtrig` `tselect`/`tdata1..3`).
- Multi-process extensions (`qSupported:multiprocess+`, `pPID.TID` syntax).

### Anti-Goals
- Never introduce a second independent pause mutex/barrier that can AB-BA deadlock with `SmpCoordinator::safepoint_mu_` or `wake_mu_`.
- Never allow `on_flush_all_jit_` inside a GDB stop to call `smp_->RequestSharedFlush()` (which would re-enter `RunAtSafepoint`).
- Never hold `safepoint_mu_` across blocking TCP `poll()` in `GdbStub::ServeUntilResume()`.
- Never mutate `all_breakpoints_` while any hart is executing `RunSlice()`.

---

## 3. Approaches Considered

### Approach 1: QEMU-Compatible All-Stop Multi-Hart Mode Unified with `SmpCoordinator` Safepoint (**Selected**)
- Uses `SmpCoordinator::RunAtSafepoint` as the single global pause mechanism for both `SharedTbStore` flushes and GDB all-stop stops.
- Implements standard QEMU `riscv64` all-stop RSP thread semantics (`1..N` thread IDs, `qfThreadInfo`, `qC`, `Hg`/`Hc`, `T<tid>`, `qThreadExtraInfo`, `vCont`, thread-tagged stop replies).
- **Pros:** 100% matches `qemu-system-riscv64` user experience in `riscv64-elf-gdb`, mathematically deadlock-free against `CodeCache` flushes and `WFI`, zero hot-path locking overhead when running, and minimal code footprint.

### Approach 2: Separate GDB Pause Barrier
- Adds a dedicated `gdb_pause_mu_` + `gdb_pause_cv_` alongside `SmpCoordinator::safepoint_mu_`.
- **Rejected:** Creates a classic AB-BA deadlock hazard whenever Hart A triggers `RequestSharedFlush()` (`safepoint_mu_`) at the exact same instant Hart B hits a breakpoint (`gdb_pause_mu_`).

### Approach 3: GDB Non-Stop Mode (`QNonStop`)
- Lets individual harts stop/step independently while sibling harts keep running.
- **Rejected:** Significantly more complex RSP state machine (`vStopped`, `%Stop:` async notifications), unsupported even by QEMU `qemu-system-riscv64`, and rarely desired for OS kernel debugging.

---

## 4. Detailed Architecture & Contracts

### 4.1 `GdbTarget` & `GdbResumeRequest` (`src/debug/gdb_target.hpp`)
```cpp
// Execution command returned by `GdbStub::ServeUntilResume` to `Machine`.
struct GdbResumeRequest {
  GdbAction action = GdbAction::NONE;
  uint32_t target_hart = 0U;  // Target hart for `STEP` (and `CONTINUE` focus).
};

class GdbTarget {
 public:
  virtual ~GdbTarget() = default;

  virtual const IsaConfig& Isa() const noexcept = 0;
  virtual std::span<const GdbCsrEntry> CsrList() const noexcept = 0;

  // Number of guest harts (`1..kMaxHarts`).
  virtual uint32_t HartCount() const noexcept { return 1U; }

  // Human-readable per-hart status for `qThreadExtraInfo` (e.g. `"Hart 1 (S, WFI)"`).
  virtual std::string ThreadExtraInfo(uint32_t hart_id) const;

  virtual bool ReadReg(uint32_t hart_id, uint32_t regnum, std::vector<uint8_t>& out) const = 0;
  virtual bool WriteReg(uint32_t hart_id, uint32_t regnum, std::span<const uint8_t> data) = 0;
  virtual bool ReadMemory(uint32_t hart_id, Addr vaddr, size_t len,
                          std::vector<uint8_t>& out) const = 0;
  virtual bool WriteMemory(uint32_t hart_id, Addr vaddr, std::span<const uint8_t> data) = 0;

  virtual bool AddBreakpoint(Addr vaddr, bool is_hw) = 0;
  virtual bool RemoveBreakpoint(Addr vaddr, bool is_hw) = 0;
  virtual void ClearAllBreakpoints() = 0;
};
```

### 4.2 Multi-Hart RSP Protocol (`src/debug/gdb_stub.{hpp,cpp}`)
- **Thread ID parsing/formatting:**
  - `FormatTid(uint32_t hart_id)` -> `fmt::format("{:02x}", hart_id + 1U)`.
  - `ParseThreadId(std::string_view text, uint32_t hart_count, bool allow_special, std::optional<uint32_t>& out_hart)`:
    - If `allow_special && (text == "0" || text == "-1")`: `out_hart = std::nullopt; return true;`.
    - Otherwise parse big-endian hex `tid` via `gdb::ParseHexU64`; valid iff `tid >= 1 && tid <= hart_count`, setting `out_hart = static_cast<uint32_t>(tid - 1ULL)`.
- **Per-session thread selection state on `GdbStub`:**
  - `uint32_t stop_hart_ = 0U;` (updated on entry to `ServeUntilResume` and `HandlePacketForTest`, clamped `< HartCount()`).
  - `uint32_t general_hart_ = 0U;` (updated on entry to `ServeUntilResume` to `stop_hart_`, and mutated by `Hg<tid>`).
  - `std::optional<uint32_t> continue_hart_;` (reset to `std::nullopt` on entry to `ServeUntilResume`, mutated by `Hc<tid>`).
- **Updated packet handlers:**
  - `ServeUntilResume(GdbStopReason stop_reason, uint32_t stop_hart, int exit_code, const std::function<bool()>& should_abort)` -> returns `GdbResumeRequest`.
  - `HandlePacketForTest(std::string_view payload, GdbStopReason current_stop, GdbResumeRequest& out_req, uint32_t stop_hart = 0U)` (plus legacy overload taking `GdbAction&` for zero churn in single-hart unit tests!).
  - `FormatStopReply(GdbStopReason reason, uint32_t stop_hart, int exit_code)`:
    - `SW_BREAK` -> `T05swbreak:;thread:{:02x};`
    - `HW_BREAK` -> `T05hwbreak:;thread:{:02x};`
    - `TRAP` / `NONE` -> `T05thread:{:02x};`
    - `INTERRUPT` -> `"S02"` if `target_.HartCount() <= 1U`, else `T02thread:{:02x};`
    - `EXITED` -> `W{:02x}`
  - `qC` -> `fmt::format("QC{:02x}", general_hart_ + 1U)`.
  - `qfThreadInfo` -> `"m01,02,...,{:02x}"` covering all `0..HartCount()-1`; `qsThreadInfo` -> `"l"`.
  - `T<tid>` -> `ParseThreadId(..., /*allow_special=*/false, ...) ? "OK" : "E01"`.
  - `qThreadExtraInfo,<tid>` -> `ParseThreadId(..., /*allow_special=*/false, ...)` -> `BytesToHex(target_.ThreadExtraInfo(*hart))` (or `"E01"` on invalid tid).
  - `Hg<tid>` -> `ParseThreadId(..., /*allow_special=*/true, h)`: `general_hart_ = h.value_or(stop_hart_)`, return `"OK"` (or `"E01"`).
  - `Hc<tid>` -> `ParseThreadId(..., /*allow_special=*/true, h)`: `continue_hart_ = h`, return `"OK"` (or `"E01"`).
  - `g`/`G`/`p`/`P`/`m`/`M`/`X` -> pass `general_hart_` to `target_`.
  - `c[addr]` / `s[addr]` -> `target_hart = continue_hart_.value_or(stop_hart_)`, optionally write PC on `target_hart`, return `GdbResumeRequest{STEP/CONTINUE, target_hart}`.
  - `vCont;<clauses>`:
    - Split on `;`; validate every clause (`c`/`C`/`s`/`S`/`t` and optional `:<tid>`). Reject malformed/out-of-range thread IDs with `"E01"`.
    - First `s`/`S` clause wins as `GdbResumeRequest{GdbAction::STEP, tid.value_or(stop_hart_)}` (matching QEMU all-stop semantics where GNU GDB's `vCont;s:2;c` steps Thread 2 by 1 instruction while siblings stay paused and immediately returns `T05thread:02;`).
    - Otherwise first `c`/`C` clause returns `GdbResumeRequest{GdbAction::CONTINUE, tid.value_or(stop_hart_)}`.
    - Otherwise `t` returns `"OK"`.
  - `CloseClient` / `D` / `k`: resets `general_hart_ = 0U`, `continue_hart_ = std::nullopt`, clears breakpoints (when `clear_breakpoints == true`).
  - Running-time disconnect & pipelined-event safety:
    - Add `bool RspParser::HasPendingEvents() const noexcept` (`!events_.empty()`) and `bool GdbStub::HasPendingEvents() const noexcept`.
    - Keep `bool GdbStub::PollRunning()` unchanged for standalone callers/tests (`clear_breakpoints = true`), and add `bool GdbStub::PollRunningDeferredDisconnect(bool& out_disconnected)`: sets `out_disconnected = true` and closes `client_fd_` with `clear_breakpoints = false` on EOF/error so `Machine` never mutates `all_breakpoints_` or flushes `SharedTbStore` outside a safepoint.

### 4.3 Multi-Hart `MachineGdbAdapter` (`src/machine/gdb_adapter.{hpp,cpp}`)
- Constructor:
  ```cpp
  MachineGdbAdapter(std::vector<std::unique_ptr<HartContext>>& harts, const IsaConfig& isa,
                    std::function<void()> on_flush_all_jit);
  ```
- `HartCount()` returns `static_cast<uint32_t>(harts_.size())`.
- `ThreadExtraInfo(uint32_t hart_id)` returns e.g. `fmt::format("Hart {} ({}{})", hart_id, PrivModeName(h.cpu.priv), h.env.wfi_requested ? ", WFI" : "")`.
- `ReadReg` / `WriteReg` / `ReadMemory` / `WriteMemory`: validate `hart_id < harts_.size()`, operate directly on `*harts_[hart_id]`.
  - `Mmu::DebugWrite` (`src/mmu/mmu.cpp:820-822`) already invokes `on_code_page_write_(paddr & ~kPageMask)` -> `smp_->BroadcastCodePageWrite(page, hart_id)` on every modified code page, automatically invalidating `SharedTbStore`, self `LocalVaddrCache`, and sibling SMC queues.
- `on_flush_all_jit_` callback (wired in `Machine::Create`):
  ```cpp
  [raw = machine.get()]() {
    // Runs strictly while all harts are parked inside GDB's all-stop safepoint
    // (or before worker threads are spawned), so flushing `shared_tb_store_`
    // directly avoids re-entering `RunAtSafepoint()`.
    if (raw->shared_tb_store_ != nullptr) {
      raw->shared_tb_store_->FlushAll();
    }
    for (auto& h : raw->harts_) {
      raw->smp_->FlushAllHartJit(*h);
    }
  }
  ```

### 4.4 `SmpCoordinator::RunAtSafepoint` & WFI Wake Epoch (`src/machine/smp_coordinator.{hpp,cpp}`)
- Signature:
  ```cpp
  bool RunAtSafepoint(const std::function<void()>& action, bool wake_wfi_after = false);
  ```
- Implementation refinements:
  1. Add `std::atomic<uint64_t> wfi_wake_epoch_{0ULL};` to `SmpCoordinator` (reset in `ResetRunState()` / `PrepareForReboot()`).
  2. In `HandleWfiIdle`: snapshot `const uint64_t wake_epoch = wfi_wake_epoch_.load(std::memory_order_acquire);` before `WfiSafepointGuard`. Inside `has_enabled_wake()`, also return `true` when `SafepointRequested()` OR `wfi_wake_epoch_.load(std::memory_order_acquire) != wake_epoch`. (Do **not** clear `hart.env.wfi_requested` unless `ext_woke || irq_pending`, so untouched WFI harts cleanly re-enter `HandleWfiIdle` while GDB-stepped or PC-modified harts resume immediately without racing `wfi_requested` or causing false `CLINT::AdvanceTo` warps.)
  3. In `RunAtSafepoint`: when becoming safepoint leader, wait under `safepoint_mu_` until `parked_harts_ >= total_active_harts_`, then **unlock `safepoint_mu_`** before calling `action()` (keeping `safepoint_requested_ == true` so no parked hart can leave `CheckSafepoint`, `LeaveWfiSafepoint`, or follower `RunAtSafepoint`).
  4. Re-lock `safepoint_mu_` after `action()` returns, set `safepoint_requested_ = false`, decrement `parked_harts_`, call `safepoint_cv_.notify_all()`, and unlock `safepoint_mu_`.
  5. If `wake_wfi_after` is `true`, increment `wfi_wake_epoch_.fetch_add(1U, std::memory_order_acq_rel)` and call `NotifyWakeAll()` strictly outside `safepoint_mu_` (preserving 100% disjointness between `safepoint_mu_` and `wake_mu_`).

### 4.5 `Machine` Multi-Hart GDB Lifecycle (`src/machine/machine.{hpp,cpp}`)
1. **Remove single-hart restriction** in `Machine::Create`: allow `cfg.num_harts >= 1 && !cfg.gdb_listen.empty()`.
2. **Unified `Machine::ServeGdbSession(uint32_t initial_stop_hart, GdbStopReason initial_reason)`** (always runs with ALL harts stationary — either before spawning workers for `initial_gdb_wait`, or inside `smp_->RunAtSafepoint(..., /*wake_wfi_after=*/true)`):
   - Increments `gdb_stop_epoch_.fetch_add(1U, std::memory_order_acq_rel)`, calls `SyncGdbWatch(false)`, and clears `gdb_wake_requested_` / `gdb_wfi_interrupted_` before entering the interactive loop.
   - Initializes `uint32_t cur_hart = initial_stop_hart`, `GdbStopReason reason = initial_reason`, and `std::array<bool, kMaxHarts> reported_bp_harts_{}` with `reported_bp_harts_[initial_stop_hart] = (initial_reason == GdbStopReason::SW_BREAK || initial_reason == GdbStopReason::HW_BREAK)`.
   - Loops:
     - `const GdbResumeRequest req = gdb_stub_->ServeUntilResume(reason, cur_hart, exit_code, [this]() { return console_->SigintReceived(); });`
     - `GdbAction::KILL`: `smp_->RequestStop(0); return;`
     - `GdbAction::DETACH`: `SyncGdbWatch(true); return;`
     - `GdbAction::STEP`:
       - Select `HartContext& target = *harts_[req.target_hart];`
       - `reported_bp_harts_[req.target_hart] = false;`
       - `board_->SyncHartIrqLines(target.hart_id, target.csrs);`
       - If `DeliverPendingIrq(target)`: set `cur_hart = req.target_hart; reason = GdbStopReason::TRAP; continue;`
       - `target.env.wfi_requested = false;`
       - If `StepOneInstruction(target, exit_code)`:
         - If `should_notify_gdb_exit()`: `gdb_stub_->NotifyExit(exit_code); gdb_exit_notified_.store(true, ...);`
         - `return;`
       - Set `cur_hart = req.target_hart; reason = GdbStopReason::TRAP; continue;`
     - `GdbAction::CONTINUE`:
       - Helper `step_over_if_bp(uint32_t hid)`: if `active_bps->contains(harts_[hid]->cpu.pc)`, clears `wfi_requested` and runs `StepOneInstruction(*harts_[hid], exit_code)` (notifying exit and returning if guest stops).
       - Call `step_over_if_bp(cur_hart)`. If `initial_stop_hart != cur_hart && reported_bp_harts_[initial_stop_hart]`, also call `step_over_if_bp(initial_stop_hart)` (ensuring a hart that stopped on a breakpoint before the user stepped a sibling hart still steps over its own breakpoint, while untouched sibling harts retain their first-time hits).
       - If `gdb_stub_->HasPendingEvents()` (e.g., pipelined `$c#63\x03` already buffered in `parser_`), set `gdb_wake_requested_.store(true, std::memory_order_release)`; otherwise call `SyncGdbWatch(true)`. Return.
3. **Entry pause (`initial_gdb_wait`) in `Machine::Run()`:**
   - Before spawning worker threads `H1..H(N-1)`:
     - Reset `gdb_exit_notified_ = false` and `gdb_stop_epoch_ = 0`.
     - If `initial_gdb_wait && gdb_stub_ != nullptr`:
       - Call `ServeGdbSession(/*initial_stop_hart=*/0U, GdbStopReason::TRAP);`
       - If `smp_->StopRequested()` (e.g. client sent `k` / `SIGINT`), skip spawning workers and break cleanly!
     - Else if `gdb_stub_ != nullptr`:
       - Call `SyncGdbWatch(true);`
   - Now spawn worker threads `H1..H(N-1)` and run `RunHartLoop` on all harts (`0..N-1`).
4. **Running-time stops & disconnects in `Machine::RunHartLoop`:**
   - Every hart (`0..N-1`) gets `active_bps = (gdb_adapter_ != nullptr) ? &gdb_adapter_->AllBreakpoints() : nullptr`.
   - **Ctrl-C / late-attach / abrupt disconnect (Hart 0 / `is_primary`, driven strictly by `IoEventLoop` `gdb_event` or buffered `HasPendingEvents()`):**
     - When `gdb_event` fires (`gdb_wfi_interrupted_ || gdb_wake_requested_.exchange(false)`):
       1. Call `SyncGdbWatch(false)` FIRST so `IoEventLoop` is guaranteed not to poll `client_fd_` if it closes.
       2. Call `bool disconnected = false; const bool stop = gdb_stub_->PollRunningDeferredDisconnect(disconnected);`.
       3. If `stop`: call `EnterGdbStop(hart.hart_id, GdbStopReason::INTERRUPT)` (retries `RunAtSafepoint` while `!smp_->StopRequested()` and `gdb_stop_epoch_ == start_epoch`, guaranteeing a concurrent `CodeCache` flush can never drop `Ctrl-C` or late-attach!).
       4. Else if `disconnected`: loop `while (!smp_->StopRequested() && !smp_->RunAtSafepoint([&]() { gdb_adapter_->ClearAllBreakpoints(); SyncGdbWatch(true); }, /*wake_wfi_after=*/false)) {}` so breakpoints and `SharedTbStore` are flushed strictly at a safepoint and `listen_fd_` is re-armed!
       5. Else (stray non-interrupt byte such as `+`): call `SyncGdbWatch(true)` without taking any safepoint.
   - **Breakpoint hit (ANY hart `0..N-1`):**
     - Before `RunSlice` (if `active_bps->contains(hart.cpu.pc)`) OR when `slice_res.Value().hit_breakpoint` is `true`:
     - Call `EnterGdbStop(hart.hart_id, gdb_adapter_->BreakpointStopReason(hart.cpu.pc))`:
       - Calls `smp_->RunAtSafepoint([&]() { if (gdb_adapter_->AllBreakpoints().contains(hart.cpu.pc)) { ServeGdbSession(hart.hart_id, gdb_adapter_->BreakpointStopReason(hart.cpu.pc)); } }, /*wake_wfi_after=*/true)`.
       - If `RunAtSafepoint` returned `false` (either a `CodeCache` flush or another hart's GDB stop won first), the hart loops around to the top of `RunHartLoop` and naturally re-evaluates `active_bps->contains(hart.cpu.pc)`!
   - **Clean single exit notification:**
     - After worker threads join in `Machine::Run()`, if `!should_reboot && gdb_stub_ != nullptr && !gdb_exit_notified_.load(std::memory_order_acquire)`:
       - Call `gdb_stub_->NotifyExit(smp_->FinalExitCode());`
5. **Single-hart `JitExecutionEngine::RunSlice` parity:**
   - Also check `callbacks_.safepoint_requested` in `JitExecutionEngine` (consistent with `SharedJitExecutionEngine`), though in `--smp 1` there are no sibling harts.

---

## 5. Verification Plan

1. **Unit Tests (`tests/unit/test_gdb_stub.cpp`):**
   - Multi-hart `GdbStubTest.MultiHartThreadQueriesSelectionVContAndStopReplies`:
     - 3-hart `MockGdbTarget` testing `qfThreadInfo` (`m01,02,03`), `qsThreadInfo` (`l`), `qC` (`QC01` -> `QC02` after `Hg2`), `T01`/`T02`/`T03`/`T04` (`E01`), `qThreadExtraInfo,2`, `Hg2` + `g`/`p`/`P`/`m`/`M` targeting Hart 1 independently of Hart 0, `Hc3` + `s`, `vCont;s:2;c` -> `STEP` on Hart 1, `vCont;c` -> `CONTINUE`, `T05swbreak:;thread:02;`, `T02thread:03;`, and invalid thread rejection (`E01`).
   - Multi-hart live `GdbMachineTest` (`--smp 2` / `--smp 3`, parameterized over both `JIT` and `IR_INTERP`):
     - Entry pause freezes ALL harts at entry PC; inspect/modify registers on Hart 0 and Hart 1 independently via `Hg1`/`Hg2`; single-step Hart 1 (`vCont;s:2;c`) and verify Hart 1's PC advances while Hart 0's PC stays unchanged!
     - Breakpoint hit on secondary hart (Hart 1 executes a distinct code path hitting `Z0`): verify stop reply reports `T05swbreak:;thread:02;`, both harts are frozen, `continue` steps Hart 1 over the breakpoint cleanly even after switching `Hg1` to inspect Hart 0!
     - `Ctrl-C` interrupts a running `--smp 2` guest (including one hart in `WFI` and one spinning), reports `T02thread:...;`, and `detach` lets all harts run to completion cleanly.
2. **Real `riscv64-elf-gdb` End-to-End SMP System Test (`tests/system/test_gdb_stub.py`):**
   - Add `test_gdb_stub_xv6_smp3_threads_breakpoints_stepi_and_detach`: boots `xv6-riscv` with `--smp 3 --gdb 127.0.0.1:<port>`, attaches real `riscv64-elf-gdb`, verifies:
     - `info threads` lists all 3 threads (`1`, `2`, `3`) with `Hart 0/1/2` extra info,
     - `thread 2` + `info registers mhartid` prints `1` and `thread 3` prints `2`,
     - `b scheduler` hits on an SMP hart, `stepi` advances the stopped thread's PC without advancing sibling threads, `bt` succeeds, `delete` + `detach` lets `xv6` boot all 3 harts to `$ ` cleanly!
3. **Full Regression & Sanitizer Verification:**
   - `clang-format --dry-run --Werror`, Release / Debug / ASan+UBSan all CTest suites (including all socket & GDB tests), `riscv-tests` (427/427), Linux 6.12 (8/8), `test_gdb_stub.py` (2/2), `test_xv6_smp.py` (1/1).

---

## 6. Left to Builder
- Exact internal helper names inside `src/debug/gdb_stub.cpp` and `src/machine/machine.cpp`.
- Grouping commits cleanly by subsystem (`gdb_target` + `gdb_rsp` + `gdb_stub` -> `gdb_adapter` + `smp_coordinator` -> `machine` multi-hart GDB wiring & unit tests -> `test_gdb_stub.py` SMP test + `docs/QEMU_GAPS.md`).
