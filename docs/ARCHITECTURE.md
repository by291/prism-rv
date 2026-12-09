# `prism-rv` System Architecture, Lifecycle & Build Infrastructure

This document describes the module layering, machine lifecycle, host I/O integration, firmware boot ABI, warm reboot flow, and build/CI architecture of `prism-rv`.

---

## 1. Strict 6-Layer Module DAG & Header Hygiene

`prism-rv` enforces a strict, acyclic 6-layer architecture across `src/` so lower layers remain independently testable, fast to compile, and free of circular dependencies or leaking third-party headers.

```mermaid
flowchart TD
    L5["Layer 5: CLI (src/main.cpp)"]
    L4["Layer 4: machine (Machine, VirtBoard, HartContext, ExecutionEngine, SmpCoordinator, HostConsole, GdbSessionController)"]
    L3["Layer 3: net (UserNetBackend, net_config)"]
    L2D["Layer 2: devices"]
    L2F["Layer 2: frontend"]
    L2J["Layer 2: jit"]
    L2L["Layer 2: loader"]
    L2R["Layer 2: runtime"]
    L1DBG["Layer 1: debug"]
    L1FS["Layer 1: fs"]
    L1IO["Layer 1: io"]
    L1IR["Layer 1: ir"]
    L1MMU["Layer 1: mmu"]
    L0["Layer 0: core (CpuState, CsrBank, PmpUnit, TriggerUnit, IsaConfig, MmioDevice, virt_map, Status)"]

    L5 --> L4
    L5 --> L3
    L5 --> L1FS
    L4 --> L3
    L4 --> L2D
    L4 --> L2F
    L4 --> L2J
    L4 --> L2L
    L4 --> L1DBG
    L4 --> L1FS
    L4 --> L1IO
    L4 --> L1IR
    L4 --> L1MMU
    L3 --> L2D
    L3 --> L1IO
    L2D --> L1FS
    L2D --> L1MMU
    L2F --> L1IR
    L2F --> L1MMU
    L2J --> L1IR
    L2J --> L1MMU
    L2L --> L1MMU
    L2R --> L1MMU
    L1DBG --> L0
    L1FS --> L0
    L1IO --> L0
    L1IR --> L0
    L1MMU --> L0
```

### Automated Enforcement (`scripts/check_include_dag.py`)

CI runs `python3 scripts/check_include_dag.py --verbose` on every commit. The script strips comments and raw string literals, resolves both `"<dir>/..."` and relative `"../<dir>/..."` includes, and enforces three invariants:

1. **Explicit Module Allowlist (`ALLOWED_EDGES`):** Every top-level directory under `src/` must be registered; unregistered directories fail the gate.
   - **Layer 0:** `core -> {}` (pure architectural state and cross-layer contracts: `cpu_state.hpp`, `csr.{hpp,cpp}`, `pmp_unit`, `trigger_unit`, `isa_config`, `mmio_device.hpp`, `virt_map.hpp`, `runtime_helpers.hpp`, `types.hpp`, `host_entropy`).
   - **Layer 1:** `debug -> {core}`, `fs -> {core}`, `io -> {core}`, `ir -> {core}`, `mmu -> {core}`.
   - **Layer 2:** `devices -> {core, fs, mmu}`, `frontend -> {core, ir, mmu}`, `jit -> {core, ir, mmu}`, `loader -> {core, mmu}`, `runtime -> {core, mmu}`.
   - **Layer 3:** `net -> {core, devices, io}`.
   - **Layer 4:** `machine -> {core, debug, devices, frontend, fs, io, ir, jit, loader, mmu, net}` (`machine` consumes `core/runtime_helpers.hpp` and links `PRIVATE prism_runtime` without including `src/runtime/`).
   - **Layer 5:** `. (src/main.cpp) -> {core, fs, machine, net}`.
2. **Kahn's Topological Sort Acyclicity Gate:** Verifies both the declared policy and the live include graph are strictly acyclic.
3. **Third-Party Header Hygiene:**
   - **Forbidden in all `src/**/*.hpp` headers:** `uv.h`, `libslirp.h`, `slirp/libslirp.h`, `glib.h`, `libfdt.h`, and any `spdlog/*` header. C/logging libraries stay strictly inside `.cpp` translation units behind pImpl or forward declarations (`namespace spdlog { class logger; }`).
   - **`asmjit` containment:** Forbidden outside `src/jit/`; inside `src/jit/`, permitted only in `.cpp` files and four internal emitter/trampoline headers (`jit/jit_abi_offsets.hpp`, `jit/trampoline_common.hpp`, `jit/arm64/arm64_emitter.hpp`, `jit/x86_64/x86_64_emitter.hpp`).

### CMake Visibility Discipline

- `prism_core` exports `PUBLIC fmt::fmt` and `Threads::Threads` only (`spdlog::spdlog` is linked `PRIVATE` solely on `prism_debug` and `prism_machine`).
- `asmjit::asmjit` is linked `PRIVATE` on `prism_jit` (and explicitly only on `prism_jit_tests`).
- Placing `mmio_device.hpp`, `virt_map.hpp`, `runtime_helpers.hpp`, and `MemWidth`/`Sext32` in Layer 0 `core` decouples `prism_loader` from `prism_devices` and `prism_runtime` from `prism_ir`.
- Pure architectural `csr_change::*` flags live in `core/csr.hpp` and are translated into micro-architectural SoftTLB/TB actions in Layer 2 `ApplyCsrChanges()` (`src/runtime/runtime_helpers.cpp`).

---

## 2. `Machine` Orchestration, Configuration & Teardown

### Component Decomposition (`src/machine/`)

`Machine` (`src/machine/machine.{hpp,cpp}`) is a thin top-level orchestrator (`kDramBase = 0x8000'0000`, `kMaxHarts = 8`, `kSmpCodeCacheBytes = 64 MiB`) that forward-declares all internal subsystems in `machine.hpp` so `src/main.cpp` incurs zero transitive header dependencies on peripherals or JIT backends. It composes:

- **`VirtBoard`** (`virt_board.{hpp,cpp}`): Owns `AddressSpace`, the five fixed QEMU `virt` peripherals (`Clint`, `Plic`, `SifiveTest`, `GoldfishRtc`, `Uart16550`), `std::unique_ptr<AsyncIoPool>`, and 8 `std::unique_ptr<VirtioMmioDevice>` slots (out-of-line `~VirtBoard()` keeps VirtIO headers out of `virt_board.hpp`).
- **`HartContext`** (`hart_context.{hpp,cpp}`): One individually heap-allocated, cache-line-aligned (`alignas(64) CpuState cpu`) execution context per hart owning private `SoftTlb`, `CsrBank`, `ExecStats`, `RuntimeEnv`, `Translator`, `Mmu`, `ExecutionEngine`, and cross-hart `pending_smc_pages` queue.
- **`ExecutionEngine`** (`execution_engine.{hpp,cpp}`): Pluggable per-hart `JitExecutionEngine<StorePolicy>` or `IrInterpExecutionEngine`.
- **`SmpCoordinator`** (`smp_coordinator.{hpp,cpp}`): Cross-hart SMC broadcast, unified WFI idle wakeup, safepoint barriers, and shutdown/reboot coordination.
- **`HostConsole`** (`host_console.{hpp,cpp}`): Interactive POSIX raw TTY session, `Ctrl-A` escape state machine, and `libuv` signal/stdin integration.
- **`GdbSessionController`** (`gdb_session_controller.{hpp,cpp}`) + **`MachineGdbAdapter`** (`gdb_adapter.{hpp,cpp}`): Multi-hart all-stop GDB RSP session and watchpoint lifecycle.
- **`IoEventLoop`** (`src/io/io_event_loop.{hpp,cpp}`) and optional **`UserNetBackend`** (`src/net/user_net_backend.{hpp,cpp}`) and **`SharedTbStore`** (`src/jit/shared_tb_store.{hpp,cpp}`).

### Grouped `MachineConfig`

`MachineConfig` (`src/machine/machine.hpp`) groups configuration into four semantic sub-structs:

| Sub-Struct | Key Fields & Defaults |
|---|---|
| `boot` (`BootConfig`) | `bios_path`, `kernel_path`, `initrd_path`, `cmdline` (default `"console=ttyS0 earlycon=sbi"` in firmware mode), `dtb_dump_path`, `disk_path` |
| `platform` (`PlatformConfig`) | `isa_str` (`rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt`), `ram_mb = 128`, `num_harts = 1` (`1..8`), `exec_mode = JIT`, `console_mode = AUTO`, `net_mode = NONE`, `hostfwd_rules`, `shares` (max 4), `enable_virtio_rng = true`, `no_reboot = false` |
| `debug` (`DebugConfig`) | `gdb_listen`, `gdb_wait = true`, `dump_ir`, `dump_asm`, `print_stats`, `enable_inline_stats`, `trace_channels` (strictly validated comma-separated `tb,trap,irq,all`) |
| `runtime` (`RuntimeConfig`) | `enable_htif`, `max_insns = 0`, `enable_stdin = true`, `insns_per_tick = 1`, `shared_code_cache_bytes = 0` (`0` → `64 MiB`), `uart_tx_callback` |

### `HartContext::ResetToBoot()` & Warm Reboot

`HartContext::ResetToBoot(const HartBootParams& boot, bool is_warm_reboot)` unifies cold boot (`Machine::Create`) and warm reboot (`Machine::PerformWarmReboot`):

- On `is_warm_reboot == true`: drains `pending_smc_pages` under `smc_mu`, calls `mmu.FlushAllTlb()` (clearing all 4 SoftTLB banks, cached per-bank `(satp, MXR)` contexts, and `Svnapot` tracking), resets `csrs`, resets `cpu = CpuState{}` while preserving `tlb_hits`, `indirect_cache_hits`, and engine-owned `jump_cache_ptr`, and clears `env` runtime flags and slice counters.
- Applies the standard RISC-V M-mode boot ABI: `pc = boot.entry_pc`, `priv = MACHINE`, `mhartid = hart_id`, `a0 = hart_id`, `a1 = boot.dtb_addr`, `a2 = boot.fw_dynamic_info_addr`, `tlb_ptr = tlb.Data()`, `machine_ptr = &env`, synchronizes `Mmu` to `TlbBank::MACHINE`, and calls `engine->SyncPriv(*this, MACHINE)`.

**Warm Reboot Flow (`SifiveTest` `0x7777`):**
1. Guest writes `0x7777` (`kFinisherReset`) to `SifiveTest` (e.g., Linux `reboot -f` via OpenSBI SRST). If `--no-reboot` is set, `Machine` treats reset as clean exit `0`; otherwise `SmpCoordinator::RequestReboot()` halts all harts.
2. In `Machine::Run()`'s outer reboot loop, all secondary hart threads join and `detach_io_and_stop()` detaches GDB watch, `UserNetBackend`, RTC alarm hooks, and `HostConsole`, stops `IoEventLoop`, and drains `VirtBoard::DrainAsyncIo()`.
3. With all worker threads and I/O stopped, `PerformWarmReboot()` resets peripherals in leaf-first order (`VirtBoard::ResetDevices()`: VirtIO slots → RTC → UART → SiFive Test → PLIC → CLINT), resets `UserNetBackend` (recreating `libslirp` while preserving bound `hostfwd` listeners), clears DRAM and reloads boot images + fresh DTB (`VirtBoard::ReloadBootImages()`), flushes `SharedTbStore` and per-hart JIT caches, invokes `ResetToBoot(..., /*is_warm_reboot=*/true)` on every hart, preserves active GDB connections/breakpoints (`gdb_->ResetForWarmReboot()`), and calls `smp_->PrepareForReboot()` (preserving cumulative `total_guest_insns_` for `--max-insns` and `--stats`).
4. `attach_io_and_start()` re-attaches I/O backends, re-seeds `VirtioConsole` terminal dimensions, restarts `IoEventLoop`, and resumes execution.

### Teardown & Destruction Ordering

Both `~Machine()` and `Machine`'s member declaration order are explicitly engineered so teardown is race-free even if `Machine::Create()` fails mid-way or `Run()` was never invoked:

- **`~Machine()` body:**
  1. `board_->ShutdownAsyncIo()` (resets VirtIO devices and joins `AsyncIoPool` workers before `smp_`/`harts_`/`shared_tb_store_` are destroyed so workers cannot invoke callbacks on destroyed objects) and `board_->Rtc().SetAlarmScheduler({}, {})` (prevents live timers from touching `board_`).
  2. Detach all `IoEventLoop` watchers: `gdb_->SyncWatch(false)` → `console_->DetachFromEventLoop()` → `user_net_->DetachFromEventLoop()`.
  3. `io_loop_->Stop()` (joins the background `libuv` thread).
- **Reverse member destruction order (`machine.hpp`):**
  `gdb_` → `smp_` → `harts_` → `shared_tb_store_` → `board_` → `user_net_` → `console_` → **`io_loop_` (destroyed last)**.
- Inside `VirtBoard`, `virtio_slots_` is declared *after* `io_pool_` so all VirtIO backends detach and drain before `AsyncIoPool` joins workers, and strictly before `plic_` and `bus_` destroy.

---

## 3. Host I/O (`libuv`), Interactive TTY, Devicetree (`libfdt`) & Boot ABI

### `IoEventLoop` (`src/io/io_event_loop.{hpp,cpp}`)

A cross-platform `libuv`-backed (`kqueue` on macOS, `epoll` on Linux) background event loop behind pImpl (keeping `<uv.h>` strictly private to `.cpp`). Shared by `HostConsole`, `GdbSessionController`, `UserNetBackend` (`libslirp`), and `GoldfishRtc`.

- **Single-thread loop ownership:** All handle mutations (`AddFd`, `UpdateFd`, `RemoveFd`, `AddTimer`, `RemoveTimer`, `AddSignal`, `RemoveSignal`) marshal onto the I/O thread via `RunOnLoopSync()` when running, or execute inline when stopped or called re-entrantly from the loop thread.
- **Lock hierarchy:** `lifecycle_mu_` → `task_mu_` → `SyncOp::mu`. Neither `lifecycle_mu_` nor `task_mu_` is ever held across user callbacks or `io_thread_.join()`.
- **Non-blocking `Post(TaskCallback)`:** Takes only `task_mu_` and calls lock-free `uv_async_send()`, avoiding ABBA deadlocks when invoked while holding a device mutex such as `VirtioMmioDevice::mu_`.
- **Synchronous removal barrier:** `RemoveFd`/`RemoveTimer`/`RemoveSignal` wait until `uv_close` has detached the OS descriptor and any active callback has returned, allowing callers to immediately `::close(fd)` or destroy objects.
- **Oneshot & WFI wake continuity:** Oneshot fd watches call `uv_poll_stop` before running the callback while keeping `HasActiveFdWatches()` non-zero until the callback returns, closing any race with WFI idle detection.
- **Deterministic testing:** `PollOnce(timeout_ms)` drives a single loop tick synchronously when `!IsRunning()`.

### `HostConsole` & `--console` Routing (`src/machine/host_console.{hpp,cpp}`)

- **RAII `Session`:** Snapshots and restores `fcntl(stdin_fd, F_GETFL, 0)` on any fd so `uv_poll_init`'s `O_NONBLOCK` never leaks to the parent shell. On interactive TTYs (`isatty(fd)`), clears `ICANON | ECHO | ISIG` and `IXON` (preserving `OPOST`), passing `Ctrl+C`/`Ctrl+Z`/`Ctrl+\` straight to guest foreground jobs (matching QEMU `-nographic`).
- **`Ctrl-A` escape state machine (TTY only):** `Ctrl-A x` exits cleanly (`RequestStop(0)`), `Ctrl-A a` forwards literal `0x01`, `Ctrl-A h`/`?` prints help to stderr, and `Ctrl-A <other>` forwards both bytes. Piped/non-TTY input passes verbatim.
- **Zero process-global signal state:** Uses `IoEventLoop::AddSignal(SIGINT, ...)` (external `kill -INT` handling) and `IoEventLoop::AddSignal(SIGWINCH, ...)` (`TIOCGWINSZ` → `VirtioConsoleBackend::SetSize` + config-change IRQ). Regular files or non-pollable fds (`/dev/null`) fall back to posted 64-byte chunk-drain tasks guarded by a shared `attach_active_` token.
- **Console routing (`--console`):**
  - `auto` (default): Mounts `VirtioConsole` (Slot 2, IRQ 3); routes stdin to `UART16550` until `VirtioConsole`'s RX queue becomes ready, then switches stdin to `hvc0`.
  - `uart`: Omits `VirtioConsole`; 100% of stdin/stdout uses `UART16550`.
  - `virtio`: Mounts `VirtioConsole` and routes all stdin unconditionally to `hvc0` (buffering up to 4 KiB until ready) while keeping `UART16550` TX visible.

### `FdtBuilder` (`libfdt`) & `BootLoader` (`src/loader/`)

- **`FdtBuilder` (`src/loader/fdt_builder.{hpp,cpp}`):** Wraps `libfdt`'s O(N) Sequential Write API (`fdt_create` → `fdt_begin_node`/`fdt_property`/`fdt_end_node` → `fdt_finish` → `fdt_check_full`), starting at `4 KiB` and doubling up to `16 MiB` via `fdt_resize`. Tracks node nesting depth and root uniqueness explicitly, uses a non-null sentinel for 0-length properties (UBSan-clean), and finalizes idempotently on a buffer copy in `Finish() const`.
- **Generated QEMU `virt` DTB v17 (`BuildVirtFdt`):** Emits `/` (`riscv-virtio,qemu`), `/poweroff` (`0x5555`), `/reboot` (`0x7777`), `/memory@80000000`, `/cpus` (`10 MHz`, `cpu@0..N-1` with `riscv,sv57`, canonical `riscv,isa` & `riscv,isa-extensions`, 64 B `cboz`/`cbom` block sizes, `riscv,cpu-intc`, `cpu-map`), `/aliases`, `/chosen` (`stdout-path`, `bootargs`, `linux,initrd-start`/`end`, 32 B `rng-seed`), and `/soc` (`clint`, `plic`, `uart0`, `sifive_test`, `goldfish-rtc`, and active `virtio_mmio` slots).
- **Two Boot Modes (`src/loader/boot_loader.{hpp,cpp}`):**
  1. **Bare-metal ELF64 (no `--bios`):** `LoadElf64` (`elfio`) loads `PT_LOAD` segments + `.bss` zero-fill into DRAM and extracts `entry_pc` + optional `.symtab` `tohost`. Harts enter M-mode with `a0 = hart_id`, `a1 = 0`, `a2 = 0`; CLINT uses retired-instruction ticks.
  2. **OpenSBI + Linux firmware mode (`--bios` provided):** Auto-detects ELF64 (`\x7fELF`) vs flat binary for both `--bios` (default `0x8000_0000`, `<= 2 MiB`) and `--kernel` (default `0x8020_0000`, verified non-overlapping). Performs two-pass DTB placement near top of DRAM (`2 MiB`-aligned when `ram >= 4 MiB` for Linux early fixmap), places optional `--initrd` immediately below the DTB (`4 KiB`-aligned), writes the 48-byte OpenSBI v2 `FwDynamicInfo` (`magic = "OSBI"`, `version = 2`, `next_addr = kernel_entry`, `next_mode = S`, `boot_hart = ~0ULL`) immediately above the DTB, hands off `a0 = hart_id`, `a1 = dtb_addr`, `a2 = fw_dynamic_info_addr`, and activates CLINT 10 MHz wall-clock timing.

---

## 4. Build System, Dependencies, Testing & CI

### Pinned Dependencies (`vcpkg.json`)

All 12 dependencies are pinned via `vcpkg.json`'s `builtin-baseline`:
- **Runtime & Platform:** `asmjit` (JIT emitter), `berkeley-softfloat-riscv` (local overlay port at `cmake/vcpkg-ports/berkeley-softfloat-riscv/` compiled with RISC-V `specialize.h`), `capstone` (`arm64`, `riscv`, `x86`), `cli11`, `dtc` (`libfdt`), `elfio`, `fmt`, `libslirp`, `libuv`, `spdlog`, `unordered-dense`.
- **Testing:** `gtest`.

### Layered CMake Targets & Test Matrix (`CMakeLists.txt`)

`CMakeLists.txt` builds 13 static libraries (`C++20`, `-Wall -Wextra -Wpedantic`, optional `-Werror` via `-DPRISM_WARNINGS_AS_ERRORS=ON`; `-fno-strict-aliasing` scoped strictly to libraries/tests using `std::atomic_ref` over byte-backed DRAM/JIT buffers) and 7 layered test executables linking only their minimal library slice:

| Test Executable | Test Files | Architectural Layer Scope |
|---|---|---|
| `prism_core_tests` | `test_core`, `test_csr_trap`, `test_fp_helpers` | Layer 0–2: CPU, CSR, PMP, Sdtrig, traps, RV64FD SoftFloat, disassembler |
| `prism_frontend_ir_tests` | `test_ir`, `test_decoder`, `test_translators`, `test_translator_tb` | Layer 1–2: Flat SSA IR, generated decoder, instruction translators |
| `prism_mmu_tests` | `test_mmu_tlb` | Layer 1–2: Sv39/48/57 walker, Svnapot, Svpbmt, SoftTLB, debug inspector |
| `prism_jit_tests` | `test_reg_alloc`, `test_jit_runtime`, `test_chaining`, `test_shared_tb_store` | Layer 2: Linear-scan RegAlloc, ARM64/`x86_64` backends, TB chaining, SMP store |
| `prism_devices_fs_net_tests` | `test_devices`, `test_virtio_fs`, `test_net` | Layer 2–3: Platform/VirtIO devices, `AsyncIoPool`, `VirtioAsyncDispatcher`, `FuseServer`, `libslirp` |
| `prism_machine_gdb_tests` | `test_fdt_boot`, `test_gdb_stub`, `test_machine_components`, `test_machine_elf`, `test_smp` | Layer 4: Boot/FDT, GDB RSP & watchpoints, `Machine`, `VirtBoard`, SMP |
| `prism_diff_tests` | `tests/diff/test_ir_vs_jit.cpp` | Differential IR interpreter vs native JIT parity |

### Presets & CI (`.github/workflows/ci.yml`)

- **4 CMake presets (`CMakePresets.json`):** `default` (`RelWithDebInfo`), `debug` (`Debug`), `asan-ubsan` (ASan + UBSan with `-D__SANITIZER_DISABLE_CONTAINER_OVERFLOW__`), `tsan` (ThreadSanitizer).
- **4 GitHub Actions jobs** (sharing `.github/actions/setup-vcpkg` with baseline-pinned binary cache):
  1. `format`: `clang-format --dry-run --Werror`, `scripts/check_include_dag.py --verbose`, `scripts/gen_decoder.py --validate-only`, and `tests/scripts` unit tests.
  2. `macos-arm64`: Apple Clang across all 4 presets (`default`, `debug`, `asan-ubsan`, `tsan`).
  3. `linux-arm64`: GCC `default` + `debug`, Clang `asan-ubsan`.
  4. `linux-x86_64`: GCC `default` + `debug`, Clang `asan-ubsan` + Clang `tsan`.
