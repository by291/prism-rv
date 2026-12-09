# Debugging: Multi-Hart GDB Remote Stub, Target XML, Watchpoints & Disassembly

This document describes `prism-rv`'s all-stop multi-hart GDB Remote Serial Protocol (RSP) server, static-CSR-driven Target XML generation, software/hardware breakpoints, pre-access hardware watchpoints, interaction with architectural `Sdtrig` triggers, and Capstone-based diagnostics.

---

## 1. GDB Subsystem Architecture & Layering

`prism_debug` (Layer 1, depending only on `prism_core`, with `capstone::capstone` and `spdlog::spdlog` linked `PRIVATE`) separates wire framing, XML generation, TCP transport, and multi-hart session orchestration:

| Component | Files | Responsibility |
|---|---|---|
| **RSP Wire Codec** | `src/debug/gdb_rsp.{hpp,cpp}` | Socket-free `ComputeChecksum`, `EncodePacket`, `EscapeBinary`/`UnescapeBinary`, hex/LE codecs, and 7-state `RspParser` (`kMaxPacketBytes = 65536`) |
| **Target XML Builder** | `src/debug/gdb_target_xml.{hpp,cpp}` | `BuildDefaultGdbCsrList(isa)` & `BuildGdbTargetXmlMap(isa, csrs)` for `qXfer:features:read` |
| **TCP Server & Dispatcher** | `src/debug/gdb_stub.{hpp,cpp}` | Single-client IPv4 TCP stub (`--gdb <port>` / `<host>:<port>`, ephemeral port `0`, `CreateForTest`), RSP protocol dispatch, `QStartNoAckMode`, thread-safe `std::atomic<int> client_fd_` |
| **Target Adapter** | `src/debug/gdb_target.hpp`, `src/machine/gdb_adapter.{hpp,cpp}` | Stateless-per-thread `GdbTarget` interface & `MachineGdbAdapter` owning breakpoints, watchpoints, and CSR metadata |
| **Session Controller** | `src/machine/gdb_session_controller.{hpp,cpp}` | Multi-hart all-stop safepoint coordination, `IoEventLoop` one-shot socket wakeups, watchpoint step-over state machine, warm-reboot & teardown safety |

### Wire Framing & `RspParser` (`src/debug/gdb_rsp.{hpp,cpp}`)

- `RspParser` is a 7-state incremental byte-stream FSM (`IDLE`, `IN_BODY`, `CSUM_HI`, `CSUM_LO`, `DISCARD_OVERSIZED`, `DISCARD_CSUM_HI`, `DISCARD_CSUM_LO`) yielding FIFO `RspEvent`s (`PACKET`, `BAD_CHECKSUM`, `INTERRUPT` on `0x03`, `ACK` on `+`, `NACK` on `-`).
- Handles fragmented TCP reads, mid-frame `$` restarts, runaway oversized frames (draining until `#xx` or a fresh `$` so embedded `+`/`-`/`0x03` bytes never fire spurious events), and pipelined `Ctrl-C` arriving in the same `recv()` as `$c#63` (`HasPendingEvents()`).
- `EscapeBinary` / `UnescapeBinary` escape `#`, `$`, `}`, and `*` via `}` + `(byte ^ 0x20)` for `qXfer` and `X` binary memory packets (run-length encoding is not used).
- `qSupported` advertises `PacketSize=4096;QStartNoAckMode+;qXfer:features:read+;swbreak+;hwbreak+;vContSupported+`.

### Thread-Safe Socket Lifecycle & `libuv` Wakeups

- **`std::atomic<int> client_fd_{-1}`:** `TryAcceptClient()` finishes configuring the socket (`FD_CLOEXEC`, `O_NONBLOCK`, `TCP_NODELAY`, `SO_NOSIGPIPE`/`MSG_NOSIGNAL`) before `client_fd_.store(fd, release)`. `CloseClient()` and `~GdbStub()` execute `client_fd_.exchange(-1, acq_rel)` strictly *before* `::close(fd)`, and `PollFd()` loads once into a local (`fd >= 0 ? fd : listen_fd_`), eliminating torn check-then-use races with WFI harts.
- **Zero-poll `IoEventLoop` integration (`GdbSessionController::SyncWatch`):** Registers `stub_->PollFd()` on the background `libuv` thread as a one-shot `PollEvents::kRead` watch, eliminating polling syscalls from the JIT hot path. Readiness sets `gdb_wake_requested_` (`release`) and calls `smp_.NotifyWakeAll()`. A synchronous `SyncWatch(false)` (`RemoveFd` barrier) always executes before `PollRunningDeferredDisconnect`, before entering `ServeSession`, and in `~GdbSessionController()` before sockets close.
- `IsWakeRequested()` is a non-consuming `acquire` load for `HandleWfiIdle()`'s CV predicate; only Hart 0's `PollPrimarySocket()` consumes it via `ConsumeWakeRequested()`. On `CONTINUE` with `stub_->HasPendingEvents()` (pipelined `$c#63\x03`), `gdb_wake_requested_` is armed immediately.

---

## 2. Canonical RISC-V Register Numbering, Target XML & Memory Access

### Register Layout (Matches QEMU `target/riscv` & GNU GDB `riscv:rv64`)

| Register Number(s) | Register(s) | Width / Encoding | Notes |
|---|---|---|---|
| `0..31` | GPRs `x0..x31` | 64-bit LE | Writes to `x0` validate size 8 and are ignored |
| `32` (`kGdbRegPc`) | `pc` | 64-bit LE | Writing `pc` clears `hart->env.wfi_requested` |
| `33..64` (`kGdbRegFprBase`) | FPRs `f0..f31` | 64-bit (`D`) or 32-bit (`F`-only) | Omitted if `!IsaExt::F`; `F`-only writes NaN-box `[63:32] = 0xFFFF'FFFF`; writes mark `FS = Dirty` |
| `65` (`kGdbRegPriv`) | Virtual `priv` | 64-bit LE (`0=U, 1=S, 3=M`) | Validates ISA S/U availability; syncs `Mmu` & `ExecutionEngine` |
| `65 + csr_addr` (`66..4160`) | 12-bit CSRs | 64-bit LE | Uses `CsrBank::DebugRead` / `DebugWriteWithChanges` + `ApplyCsrChanges` |

- `g`/`G` transfer core registers `0..32` (`33 × 8 = 264` bytes). `G` snapshots all 33 original registers up front and rolls back atomically on mid-loop failure.
- **Static-CSR-driven Target XML (`src/debug/gdb_target_xml.{hpp,cpp}`):** `MachineGdbAdapter::InitCsrList()` enumerates `hart0->csrs.ImplementedCsrs()` (ISA-filtered static built-ins plus any `RegisterCsr()` overlay) with zero live `DebugRead` side effects (never touching `ReadMtime()` or `EffectiveMip()`). `BuildGdbTargetXmlMap` serves `target.xml`, `riscv-64bit-cpu.xml`, optional `riscv-64bit-fpu.xml`, `riscv-64bit-virtual.xml`, and `riscv-64bit-csr.xml` via `qXfer:features:read` (`m`/`l` pagination capped at `4091` escaped wire bytes without splitting 2-byte escapes).

### Side-Effect-Free Memory Inspection (`m`, `M`, `X`)

- Delegates to `GuestMemoryInspector` (`src/mmu/guest_memory_inspector.{hpp,cpp}`):
  - `m` reads are capped at `2046` bytes (`2046 * 2 + 4 = 4096 == PacketSize`); translation/mapping failures return `"E14"`.
  - `TranslateDebug` walks using `cpu.priv` directly (ignoring `mstatus.MPRV`), bypasses PTE/PMP permissions, never mutates A/D bits or `SoftTLB`, and never sets `trap_pending`.
  - `DebugRead` reads DRAM via `DramCopyFromRelaxed` and MMIO via side-effect-free `AddressSpace::PeekPhys` (inspecting UART RBR or PLIC claim never mutates device state).
  - `DebugWrite` validates every 4 KiB page before writing a single byte, then commits and invokes `on_code_page_write_` on touched DRAM code pages for cross-hart SMC coherence.

---

## 3. All-Stop Multi-Hart Protocol & Safepoint Coordination

### Thread Model & Packets

- **Thread IDs:** 1-based two-digit lowercase hex `tid = hart_id + 1` (`01..08`). Wildcards `0` and `-1` are accepted in `Hg`, `Hc`, and `vCont` clauses and default to `stop_hart_`.
- **Supported multi-hart packets:** `qfThreadInfo` (`m01,02,...`), `qsThreadInfo` (`l`), `qC` (`QC<tid>`), `qAttached` (`1`), `T<tid>`, `qThreadExtraInfo,<tid>` (hex `"Hart <N> (<M|S|U>[, WFI])"`), `Hg<tid>` (`general_hart_`), `Hc<tid>` (`continue_hart_`), `vCont?` (`vCont;c;C;s;S`), and multi-clause `vCont` (first `s`/`S` clause steps that hart while siblings stay parked; otherwise first `c`/`C` resumes all harts).
- **Stop replies:**
  - `TRAP`/`NONE` → `T05thread:<tid>;`
  - `SW_BREAK` / `HW_BREAK` → `T05swbreak:;thread:<tid>;` / `T05hwbreak:;thread:<tid>;`
  - `WATCH_{WRITE,READ,ACCESS}` → `T05{watch,rwatch,awatch}:<hex>;thread:<tid>;`
  - `INTERRUPT` → `S02` on `--smp 1`, `T02thread:<tid>;` on `--smp > 1`
  - `EXITED` → `W<xx>` (suppressed across warm reboots so GDB stays attached)

### Safepoint Entry, `--gdb-nowait`, & Abrupt Disconnect

- **`SmpCoordinator::RunAtSafepoint(action, wake_wfi_after)`:** GDB pauses share the single global safepoint barrier with `SharedTbStore` resets (zero AB-BA deadlock). The leader unlocks `safepoint_mu_` while blocking inside `ServeUntilResume()` (keeping `safepoint_requested_ = true` so sibling harts remain parked while WFI transitions never stall). On resume (`wake_wfi_after = true`), `wfi_wake_epoch_` bumps and `NotifyWakeAll()` wakes WFI harts outside `safepoint_mu_`.
- **`gdb_stop_epoch_`:** Incremented on every `ServeSession()` entry. `EnterStop(..., INTERRUPT)` retries `RunAtSafepoint` if a concurrent `CodeCache` flush won first (never dropping `Ctrl-C`); stale pre-safepoint watchpoint hits observed after an epoch advance are cleanly discarded so the pre-access PC re-executes.
- **`--gdb` vs `--gdb-nowait`:** Default `--gdb` runs `EnterInitialPause()` strictly before spawning workers `H1..H(N-1)`. `--gdb-nowait` arms `SyncWatch(true)` on `listen_fd_` and spawns workers immediately; late attach wakes Hart 0 into `EnterStop(0, INTERRUPT)`.
- **Abrupt disconnect:** While stopped, `CloseClient(true)` clears breakpoints/watchpoints inside the active safepoint. While running, `PollPrimarySocket()` detaches `SyncWatch(false)`, calls `PollRunningDeferredDisconnect(disconnected)`, and runs `ClearBreakpointsAtSafepoint()` inside `RunAtSafepoint` before re-arming `listen_fd_`.

---

## 4. Breakpoints (`Z0`/`Z1`) & Host Hardware Watchpoints (`Z2`–`Z4`)

### Instruction Breakpoints (`Z0` / `Z1`)

- Maintained purely as virtual PC sets (`sw_breakpoints_`, `hw_breakpoints_`, union `all_breakpoints_`) in `MachineGdbAdapter` — never patching guest DRAM with `ebreak` (immune to Sv39 aliasing, read-only text, and real guest `ebreak` exceptions).
- Membership mutations flush all JIT caches (`SharedTbStore`, `TbCache`, `LocalVaddrCache`, `JumpCache`) inside the safepoint.
- `Translator::TranslateBlock` truncates any TB right before a breakpoint PC (`insns > 0 && breakpoints->contains(pc)`). `ResolveTbFrontend` disables `pcrel` TBs while breakpoints exist, and `JitExecutionEngine::RunSlice` checks `breakpoints->contains(...)` at hop entry, `DIRECT_UNCHAINED`, and `INDIRECT_MISS` before `UpdateJumpCache()`. Because a TB starting at a breakpoint PC is never compiled or placed in `JumpCache`, indirect jumps (`jalr`) targeting a breakpoint always stop cleanly.

### Host Hardware Watchpoints (`Z2` Write / `Z3` Read / `Z4` Access)

1. **Zero-overhead page-gated `SoftTlb` interception:** `Mmu::IsPageWatchedForData` skips `SoftTlb::InstallRead`/`InstallWrite` strictly on 4 KiB pages covered by any active watchpoint (or `Sdtrig` data trigger). Unwatched pages stay 100% on the native JIT fast path; watchpoint mutations flush all 4 SoftTLB banks across every hart.
2. **Dedicated exit channel (`CpuState::debug_exit_pending`):** A 1-byte flag on `CpuState` (`HasPendingExit() = trap_pending || debug_exit_pending`) separates host debugger stops from architectural `trap_pending`. Matched watchpoint metadata (`WatchpointHit{type, addr}`) lives in `RuntimeEnv::gdb_watch_info`, keeping `CpuState` compact. Checked on cold slow-path helper return stubs and `IrInterpreter` guards; `ExecutionEngine` clears `debug_exit_pending` and returns `hit_watchpoint = true` without invoking `DeliverTrapToHart`.
3. **Pre-access stop semantics:** `CheckDataWatchOrTrigger` executes *before* memory commit in all 6 slow-path memory helpers (`HelperLoadSlow`, `HelperStoreSlow`, `HelperLr`, `HelperSc`, `HelperAmo`, `HelperCboZero`), emitting `T05{watch,rwatch,awatch}:<hex>;thread:<tid>;` before the access commits (matching GNU GDB RISC-V's `have_nonsteppable_watchpoint == 1`).
4. **`lr`/`sc` reservation preservation:** Watchpoint hits deliberately leave `cpu->reservation_{valid,paddr,value,size}` untouched (unlike architectural traps), so `sc.w`/`sc.d` succeeds across GDB's stop and remove-step-reinsert cycle.
5. **Step-over, IRQ suppression, multi-hart resume & co-located BP+WP handoff (`GdbSessionController::ServeSession`):**
   - Tracks `reported_watch_pc[kMaxHarts]` keyed to the stopped PC (editing `$pc` invalidates suppression) and `reported_bp_harts[kMaxHarts]`.
   - Stepping (`STEP`) at a reported watchpoint skips `sync_irq_and_deliver` (preventing timer/IPI traps from hijacking GNU GDB's `z3`/`z4` + `vCont;s` step-over) and sets `suppress_gdb_watchpoints_once = true` for `step_one`.
   - Continuing (`CONTINUE`) steps over `cur_hart` and then **all** sibling harts with parked `reported_bp_harts` or `reported_watch_pc` so no hart is stranded.
   - Stepping over a co-located breakpoint runs `step_one` *without* suppressing watchpoints; if that instruction hits a watchpoint, `ServeSession` immediately reports `T05{watch,rwatch,awatch}:...` while preserving remaining sibling state, avoiding an infinite breakpoint loop.

### Host Watchpoints vs. Guest Architectural `Sdtrig` Priority

Host GDB breakpoints/watchpoints (global, unbounded, invisible to guest CSRs) and guest `Sdtrig` `mcontrol6` triggers (per-hart CSRs `tselect`/`tdata1`–`tdata3`/`tinfo`) are strictly isolated and share only `IsPageWatchedForData` and `CheckDataWatchOrTrigger`. Priority follows Privileged Spec Table 3.7:
- **Execute:** Host GDB breakpoint (`Z0`/`Z1`) > Guest `Sdtrig` `execute=1` (per-hart page-scoped 1-insn IR fallback via `HasExecTriggerOnPage`) > IALIGN / Fetch fault.
- **Data:** Illegal instruction > Host GDB watchpoint (`debug_exit_pending`, preserves reservation) > Guest `Sdtrig` `load`/`store` (`ExceptionCode::BREAKPOINT`, latches `hit0`, clears reservation) > Address Misaligned > Access / Page Fault.

---

## 5. Capstone Disassembler & CLI Diagnostics

- **`Disassembler` (`src/debug/disassembler.{hpp,cpp}`):** Lock-free `thread_local` RAII Capstone handle supporting `DisassembleRv64` (`RISCV64 | RISCV_C`), `DisassembleArm64`, `DisassembleX86_64`, and host-agnostic `DisassembleHost(HostArch, ...)`.
- **CLI flags (`src/main.cpp`, logged to `stderr` via `spdlog`):**
  - `--dump-ir`: Logs translated flat IR blocks (`[ir]`).
  - `--dump-asm`: Disassembles and logs newly compiled host machine code (`ARM64`/`x86_64`, `[asm]`).
  - `--trace <channels>`: Strictly validated comma-separated list of `tb`, `trap`, `irq`, `all` (rejecting unknown or empty tokens with `ErrorCode::INVALID_ARGUMENT`).
  - `--stats` / `--inline-stats`: Prints execution counters (`guest_insns`, `wall_sec`, `mips`, `tbs_compiled`, `tlb_hits`, `tlb_misses`, `direct_chain_hits`, `indirect_cache_hits`, `code_cache_flushes`, `page_invalidations`).
