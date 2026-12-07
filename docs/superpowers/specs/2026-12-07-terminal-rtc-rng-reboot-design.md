# Design — Interactive Terminal UX, Goldfish RTC, VirtIO-RNG & Warm Reboot

**Date:** 2026-12-07  
**Status:** Ready for User Approval (Builder Check Completed)  
**Roadmap Reference:** [docs/ROADMAP.md](../../ROADMAP.md) — Phase 8

---

## 1. Intent & Motivation

With the device, VirtIO-MMIO v2 transport, and POSIX `IoEventLoop` foundation in place, this milestone turns the booted Linux guest into a comfortable, local-terminal-like interactive environment with accurate wall-clock time, hardware entropy, and real warm reboot:

1. **Interactive Terminal & Window Resize:** Eliminates `/bin/sh: can't access tty; job control turned off` via standard BusyBox `/sbin/init` + `/etc/inittab`, disables host `ISIG` so `Ctrl+C`/`Ctrl+Z`/`Ctrl+\` control guest foreground jobs (with `Ctrl-A x` for emulator exit), and adds `VirtioConsole` (`/dev/hvc0`) + `SIGWINCH` pipe notifications so full-screen TUIs (`vi`, `top`, `less`) track host terminal dimensions live.
2. **Accurate Wall-Clock Time (Goldfish RTC):** Implements the standard QEMU `virt` Goldfish RTC (`0x0010_1000`, PLIC IRQ `11`, `google,goldfish-rtc`), automatically consumed by upstream Alpine `linux-lts`'s built-in `CONFIG_RTC_DRV_GOLDFISH=y` + `CONFIG_RTC_HCTOSYS=y` so guest UTC time is accurate immediately at boot.
3. **Hardware Entropy (VirtIO-RNG):** Implements `VirtioRngBackend` (Slot `1`, `0x1000_2000`, PLIC IRQ `2`, DeviceID `4`) backed by host OS CSPRNG, proving multi-slot VirtIO-MMIO probing (`virtio-rng.ko`, `/dev/hwrng`) end-to-end.
4. **True Warm Reboot:** Connects `SifiveTest` reset (`0x7777`) to full machine reset (`VirtBoard::ResetDevices()` + DRAM reload + per-hart CPU/CSR/TLB/JIT reset) with a QEMU-compatible `--no-reboot` CLI flag.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Implement `GoldfishRtc` (`src/devices/goldfish_rtc.{hpp,cpp}`) with atomic 64-bit host UTC nanosecond latch, guest offset writes, alarm interrupts driven via `IoEventLoop` timers, `Peek()`, and `Reset()`, plus unconditional DTB node `rtc@101000` in `BuildVirtFdt`.
- Extract a tiny shared host OS CSPRNG helper (`FillHostEntropy(std::span<uint8_t>)` in `src/core/host_entropy.{hpp,cpp}`) reused by both `FdtBuilder` (`rng-seed`) and `VirtioRngBackend`.
- Implement `VirtioRngBackend` (`src/devices/virtio_rng.{hpp,cpp}`) in QEMU `virt` Slot `1` (`0x1000_2000`, IRQ `2`).
- Implement single-port `VirtioConsoleBackend` (`src/devices/virtio_console.{hpp,cpp}`) in QEMU `virt` Slot `2` (`0x1000_3000`, IRQ `3`, `VIRTIO_CONSOLE_F_SIZE`), wired to host `SIGWINCH` via an async-signal-safe self-pipe in `HostConsole` + `IoEventLoop`.
- Disable host `ISIG` in interactive raw TTY mode (`HostConsole::Session`) while keeping external `kill -INT` handling and adding `Ctrl-A h` help alongside `Ctrl-A x` exit and `Ctrl-A Ctrl-A` literal passthrough.
- Add `--console <auto|uart|virtio>` CLI flag (default `auto`):
  - `auto` (default): mounts Slot 2 `VirtioConsole` and routes host `stdin` to `UART16550` until `VirtioConsole` reaches `IsDriverOkAndQueueReady(0)`, then switches `stdin` to `VirtioConsole` (leaving OpenSBI, early Linux boot, `xv6-riscv`, and bare-metal runs on `UART16550`).
  - `uart`: omits Slot 2 `VirtioConsole` completely; 100% of `stdin`/`stdout` stays on `UART16550`.
  - `virtio`: mounts Slot 2 `VirtioConsole` and routes all host `stdin` unconditionally to `VirtioConsole` (buffering in `rx_buffer_` until Queue 0 is ready, never falling back to `UART16550`), while keeping `UART16550` TX output visible and leaving `--cmdline` explicitly controlled by the user.
- Add `CsrBank::Reset()`, `VirtBoard::ReloadBootImages()`, `SifiveTest` distinct `on_reset` callback, `SmpCoordinator::RequestReboot()`, `--no-reboot` CLI flag, and warm-reboot loop in `Machine::Run()`.
- Upgrade `scripts/fetch-linux.sh` to bundle `virtio-rng.ko` and `virtio_console.ko` and launch BusyBox `/sbin/init` + `/etc/inittab` (`respawn:/bin/sh -l` on `hvc0` or `ttyS0` fallback), plus update `scripts/run-linux.sh` with `--no-reboot` and `--console` passthrough.

### Non-Goals
- Multi-port VirtIO-console (`VIRTIO_CONSOLE_F_MULTIPORT`) — single-port mode satisfies interactive TTY + `SIGWINCH` without 4-queue control-port overhead.
- Networking (`VirtIO-net` / `lwIP`) or host directory sharing (`VirtIO-fs`) — Phases 9 and 10.
- Changing non-TTY piped behavior of `HostConsole` (piped/automated tests still forward all bytes verbatim without escape decoding).

### Anti-Goals (Failure Conditions)
- Breaking `xv6-riscv` or bare-metal ELF stdin routing (when `VirtioConsole` is never activated by the guest, 100% of stdin must continue going to `UART16550`).
- Losing early OpenSBI or Linux kernel boot logs (all early boot messages continue printing on `UART16550`).
- Introducing async-signal-unsafe calls in `SIGWINCH` or `SIGINT` handlers (signal handlers may only touch `volatile sig_atomic_t` or write 1 byte to a non-blocking pipe fd).
- Calling `IoEventLoop::AddTimer` / `RemoveTimer` while holding `GoldfishRtc::mu_` in a way that can invert locks with `IoEventLoop` callbacks.
- Leaving stale JIT code, SoftTLB entries, CSR state, or dirty DRAM across a warm reboot.

---

## 3. Architectural Constraints

- C++20, zero C++ exceptions in `src/`, `-Wall -Wextra -Wpedantic` clean, `.clang-format` clean, zero new external libraries.
- Portable across macOS ARM64 and Linux (ARM64 + `x86_64`): `::pipe()` + `::fcntl(O_NONBLOCK | FD_CLOEXEC)`, `::ioctl(fd, TIOCGWINSZ, &ws)`, `SIGWINCH` via `::sigaction()`, `arc4random_buf` on Apple/BSD and `getrandom` + `/dev/urandom` fallback on Linux.
- Preserve `CMakeLists.txt` library DAG: `prism_loader` must NOT link `prism_devices` (Goldfish RTC address/size/IRQ constants live in header-only `src/devices/virt_map.hpp`).
- Lock hierarchy: `Device::mu_` → leaf locks (`Plic::mu_`, `HartContext::smc_mu`, `SmpCoordinator::wake_mu_`). Never hold `Device::mu_` across `IoEventLoop::RemoveTimer()` (since `RemoveTimer` synchronously waits for any in-flight alarm callback that acquires `GoldfishRtc::mu_`!).

---

## 4. Approaches Considered & Decisions Made

### Decision 1: Console & Terminal Resize (`SIGWINCH`)
- **Option 1A (Selected): Keep `UART16550` (`/dev/ttyS0`) for boot/xv6 + Add `VirtioConsole` (Slot 2, `/dev/hvc0`) for interactive shell & live `SIGWINCH` resize**
  - `UART16550` handles OpenSBI, `earlycon=sbi`, kernel boot messages, and `xv6-riscv`.
  - Once Linux loads `virtio_console.ko` and brings Queue 0 ready (`DRIVER_OK`), `HostConsole` routes `stdin` to `VirtioConsole` and pushes `TIOCGWINSZ` updates on `SIGWINCH` via `VIRTIO_CONSOLE_F_SIZE` config-change IRQs.
  - `--console uart` omits `VirtioConsole` completely for custom kernels that probe `virtio_console` without running a shell on `/dev/hvc0`.
- **Option 1B (Rejected): `UART16550`-only without `VirtioConsole`**
  - Leaves guest TUIs (`vi`, `top`, `less`) stuck at 80×24 on terminal resize.

### Decision 2: Guest Controlling TTY Initialization
- **Option 2A (Selected): Standard BusyBox `/sbin/init` + `/etc/inittab` (`${CONSOLE_DEV}::respawn:/bin/sh -l`)**
  - Matches real Alpine Linux: grants full controlling TTY & job control, reaps zombies, respawns the shell cleanly if the user types `exit`/`Ctrl+D` (no `Attempted to kill init!` panic), and supports graceful `poweroff` / `reboot`.
- **Option 2B (Rejected): Single-script `exec setsid cttyhack /bin/sh`**
  - Typing `exit` or `Ctrl+D` kills PID 1 and panics the kernel.

---

## 5. Detailed Architecture

### Pillar 1: Shared Host Entropy & VirtIO-RNG

#### 5.1 Shared Host Entropy Helper (`src/core/host_entropy.{hpp,cpp}`)
Added to `prism_core`:
```cpp
namespace prism {
// Fills `dst` with cryptographically strong host OS entropy (`arc4random_buf`
// on macOS/BSD, `getrandom(2)` with `/dev/urandom` and xorshift64* fallback on Linux).
void FillHostEntropy(std::span<uint8_t> dst) noexcept;
}
```
- Refactor `src/loader/fdt_builder.cpp`'s private `FillRngSeed` to call `FillHostEntropy(rng_seed)` directly (eliminating duplicated OS RNG code).

#### 5.2 `VirtioRngBackend` (`src/devices/virtio_rng.{hpp,cpp}`)
Added to `prism_devices`, mounted in QEMU `virt` **Slot `1`** (`0x1000_2000`, PLIC IRQ `2`):
- `kDeviceIdRng = 4U`, `kQueueNumMax = 64U`.
- `DeviceFeatures()` returns `0ULL` (transport automatically ORs `VIRTIO_F_VERSION_1` and `VIRTIO_F_INDIRECT_DESC`).
- `QueueConfigs()` returns 1 queue (`max_size = 64U`).
- `ReadConfig()` returns `0ULL` (no device config space).
- `OnQueueNotify(0, transport)`:
  - Loops `while (transport.PopAvail(0, chain))`:
    - Iterates `chain.descs`; for each descriptor with `kDescFlagWrite` and `len > 0`, fills guest DRAM directly via `transport.DramHostPtr(d.addr, d.len)` + `FillHostEntropy(...)` + `transport.NotifyCodePages(d.addr, d.len)`, accumulating `bytes_written`.
    - Calls `transport.PushUsed(0, chain.head_idx, bytes_written)`.
  - Calls `transport.RaiseUsedIrq()` once if any chain was processed.

---

### Pillar 2: Goldfish RTC (`src/devices/goldfish_rtc.{hpp,cpp}`)

Added to `prism_devices` and `src/devices/virt_map.hpp`:
```cpp
// Goldfish Real-Time Clock (`0x0010_1000`, 4 KiB, PLIC IRQ 11, QEMU `virt`).
inline constexpr uint64_t kGoldfishRtcBase = 0x0010'1000ULL;
inline constexpr uint64_t kGoldfishRtcSize = 0x1000ULL;
inline constexpr uint32_t kGoldfishRtcIrq = 11U;
```

#### 5.3 Register Map (32-bit aligned, matching QEMU `hw/rtc/goldfish_rtc.c` & Linux `rtc-goldfish.c`)
- `0x00` `kRegTimeLow` (R/W):
  - `Read`: computes `now_ns = CurrentGuestTimeNsLocked()`, caches `time_high_latch_ = static_cast<uint32_t>(now_ns >> 32)`, returns low 32 bits. (`Peek` computes `now_ns` and returns low 32 bits WITHOUT modifying `time_high_latch_`!)
  - `Write`: replaces low 32 bits of current guest UTC time (adjusting `time_offset_ns_`); reschedules alarm if armed.
- `0x04` `kRegTimeHigh` (R/W):
  - `Read`/`Peek`: returns `time_high_latch_`.
  - `Write`: replaces high 32 bits of current guest UTC time (adjusting `time_offset_ns_`); reschedules alarm if armed.
- `0x08` `kRegAlarmLow` (R/W):
  - `Read`/`Peek`: returns low 32 bits of `alarm_next_ns_`.
  - `Write`: updates low 32 bits of `alarm_next_ns_`, sets `alarm_running_ = true`, and arms the alarm (if `alarm_next_ns_ <= now_ns`, fires immediately setting `irq_pending_ = true` and `alarm_running_ = false`; otherwise schedules a one-shot timer via alarm scheduler hook).
- `0x0C` `kRegAlarmHigh` (R/W):
  - `Read`/`Peek`: returns high 32 bits of `alarm_next_ns_`.
  - `Write`: updates high 32 bits of `alarm_next_ns_` (does not arm until `ALARM_LOW` is written, matching Linux `goldfish_rtc_set_alarm`).
- `0x10` `kRegIrqEnabled` (R/W): bit 0 enables alarm IRQ; updates PLIC IRQ `irq_` (`irq_pending_ && irq_enabled_`).
- `0x14` `kRegClearAlarm` (W): cancels armed alarm (`alarm_running_ = false`) and cancels pending host timer.
- `0x18` `kRegAlarmStatus` (R): returns `alarm_running_ ? 1ULL : 0ULL`.
- `0x1C` `kRegClearInterrupt` (W): clears `irq_pending_ = false`, lowers PLIC IRQ `irq_`.

#### 5.4 Lock-Safe Alarm Timer Integration (Avoiding `GoldfishRtc::mu_` ↔ `IoEventLoop` Inversion)
- `GoldfishRtc` does NOT depend directly on `IoEventLoop` (preserving `prism_devices` decoupled from `prism_machine`!).
- Instead, `GoldfishRtc` accepts two lightweight optional callbacks wired by `Machine`:
  - `SetAlarmScheduler(ScheduleFn schedule_cb, CancelFn cancel_cb)` where `schedule_cb(uint64_t delay_ms, std::function<void()> on_fire) -> uint64_t timer_id` and `cancel_cb(uint64_t timer_id)`.
- **Strict lock-inversion rule:** Whenever `GoldfishRtc::Write` or `Reset()` needs to cancel an old timer or schedule a new timer, it captures `old_timer_id` / `delay_ms` under `mu_`, **unlocks `mu_`**, and invokes `cancel_cb(old_timer_id)` / `schedule_cb(...)` **OUTSIDE `mu_`**!
- Inside `OnAlarmTimerFired(uint64_t generation)`: locks `mu_`, verifies `generation == alarm_generation_ && alarm_running_` (ignoring stale callbacks cleanly!), sets `alarm_running_ = false`, `irq_pending_ = true`, updates `plic_.SetIrq(irq_, irq_enabled_)`.
- **Clock injection for deterministic unit tests:** Constructor accepts optional `NowNsFn` defaulting to `std::chrono::system_clock::now()` in nanoseconds since Unix epoch.

#### 5.5 DTB Integration (`src/loader/fdt_builder.cpp`)
- Always emit `/soc/rtc@101000` (right after `test@100000`) with:
  - `compatible = "google,goldfish-rtc"`
  - `reg = {kGoldfishRtcBase, kGoldfishRtcSize}`
  - `interrupt-parent = kPlicPhandle`
  - `interrupts = kGoldfishRtcIrq` (`11`)

---

### Pillar 3: Interactive Terminal, `VirtioConsole` & `SIGWINCH`

#### 5.6 `VirtioConsoleBackend` (`src/devices/virtio_console.{hpp,cpp}`)
Added to `prism_devices`, mounted in QEMU `virt` **Slot `2`** (`0x1000_3000`, PLIC IRQ `3`, when `--console` is `auto` or `virtio`):
- `kDeviceIdConsole = 3U`, `kFeatureSize = uint64_t{1} << 0` (`VIRTIO_CONSOLE_F_SIZE`), `kQueueNumMax = 64U`.
- 2 queues:
  - Queue `0` (`receiveq`, RX): host → guest bytes.
  - Queue `1` (`transmitq`, TX): guest → host bytes.
- Config space (`0x100..0x103`, VirtIO 1.2 §5.3.4):
  - `+0..+1`: `uint16_t cols_` (default `80`)
  - `+2..+3`: `uint16_t rows_` (default `24`)
  - Supports 1/2/4-byte little-endian reads via `ReadConfig(offset, size)`.
- **RX buffering & delivery:**
  - `PushRxByte(uint8_t byte, VirtioTransportAccess& transport)` (invoked via `VirtioMmioDevice::WithLockedAccess`): appends to `rx_buffer_` (bounded at e.g. `4096` bytes to prevent unbounded growth if guest stops draining), then calls `DrainRx(transport)`.
  - `DrainRx(transport)`: while `!rx_buffer_.empty()` and `transport.PopAvail(0, chain)`: writes buffered bytes into writable descriptors via `DmaWrite`, calls `PushUsed(0, chain.head_idx, written)`, raises `RaiseUsedIrq()` once.
  - `OnQueueNotify(0, transport)`: calls `DrainRx(transport)` immediately (so any bytes buffered before refill drain without delay).
- **TX delivery:**
  - `OnQueueNotify(1, transport)`: pops every available chain from Queue `1`, reads readable descriptors via `DmaRead` and passes each byte to `tx_callback_` (default `&HostConsole::WriteStdoutByte`), calls `PushUsed(1, chain.head_idx, 0)` and `RaiseUsedIrq()`.
- **Window resize:**
  - `SetSize(uint16_t cols, uint16_t rows, VirtioTransportAccess* transport)`: updates `cols_`/`rows_` when changed (`cols > 0 && rows > 0`), and if `transport != nullptr` calls `transport->NotifyConfigChange()` (incrementing `ConfigGeneration`, asserting `kIrqConfigChange` + PLIC IRQ 3).
- **Guest readiness query:**
  - `VirtioMmioDevice::IsDriverOkAndQueueReady(uint32_t queue_idx)` (thread-safe helper on `VirtioMmioDevice`): returns `true` iff `(status_ & kStatusDriverOk) != 0 && QueueReadyLocked(queue_idx)`. Used by `Machine`'s stdin router to switch from `UART16550` to `VirtioConsole` cleanly once Linux activates `/dev/hvc0`.

#### 5.7 `HostConsole` Raw TTY (`ISIG` Off), `Ctrl-A` Escapes & `SIGWINCH` Pipe (`src/machine/host_console.{hpp,cpp}`)
- **Raw TTY (`HostConsole::Session::Impl`):**
  - Clear `ISIG` alongside `ICANON | ECHO`:
    `raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO | ISIG);`
  - Now `Ctrl+C` (`0x03`), `Ctrl+Z` (`0x1A`), and `Ctrl+\` (`0x1C`) pass straight to the guest foreground process group; external `kill -INT` still hits `HandleSigint` cleanly.
  - Keep `Ctrl-A x`/`X` for clean exit and `Ctrl-A Ctrl-A` (`0x01 0x01`) for literal `0x01`; add `Ctrl-A h`/`?` printing a concise one-line escape help message to stderr.
- **Window size query & `SIGWINCH` self-pipe:**
  - `HostConsole::QueryTerminalSize(uint16_t& cols, uint16_t& rows) const noexcept`: calls `::ioctl(stdin_fd_, TIOCGWINSZ, &ws)` when `stdin_fd_ >= 0 && ::isatty(stdin_fd_) == 1`; returns `true` iff valid non-zero dimensions obtained.
  - During `HostConsole::Session::Impl` (when `tty_active == true`):
    - Allocates a non-blocking `FD_CLOEXEC` self-pipe `winch_pipe_[2]`, publishes `winch_pipe_[1]` to a process-global `volatile sig_atomic_t g_winch_write_fd`, and installs `HandleSigwinch` via `::sigaction(SIGWINCH, ...)` (which ONLY does `::write(g_winch_write_fd, &token, 1)` — 100% async-signal-safe!).
    - Restores previous `SIGWINCH` handler, resets `g_winch_write_fd = -1`, and closes `winch_pipe_` on `Session` destruction (strictly AFTER `DetachFromEventLoop()` + `io_loop_->Stop()`).
  - `AttachToEventLoop` gains an optional `std::function<void(uint16_t cols, uint16_t rows)> on_resize` callback:
    - If `winch_pipe_[0] >= 0` and `on_resize` is provided, watches `winch_pipe_[0]` on `IoEventLoop`; on wake, drains pipe, calls `QueryTerminalSize`, and invokes `on_resize(cols, rows)`.
    - Note: `winch_pipe_` watch is NOT counted as a standalone stdin wake source when stdin has hit EOF (or better: if `tty_active == false` in piped tests, `winch_pipe_` is never created at all, so piped/headless EOF behavior is 100% unchanged!).

#### 5.8 Guest `scripts/fetch-linux.sh` & `scripts/run-linux.sh`
- `scripts/fetch-linux.sh`:
  - Extracts `virtio-rng.ko` and `virtio_console.ko` alongside existing VirtIO modules from `linux-lts` APK.
  - Creates `/sbin/init`, `/sbin/poweroff`, `/sbin/reboot` symlinks to `/bin/busybox`.
  - `/init` mounts `proc`/`sysfs`/`devtmpfs`, loads `virtio_ring`, `virtio`, `virtio_mmio`, `virtio_blk`, `virtio-rng`, `virtio_console`, runs `mdev -s`, selects `hvc0` if `/dev/hvc0` exists else `ttyS0`, writes `/etc/inittab` (`::sysinit:/bin/true`, `${CONSOLE_DEV}::respawn:/bin/sh -l`, `::shutdown:/bin/umount -a -r`) and `/etc/profile` (`PATH`, `PS1='# '`, `TERM=xterm-256color`), and runs `exec /sbin/init`.
- `scripts/run-linux.sh`:
  - Add `--no-reboot` and `--console <auto|uart|virtio>` options forwarded to `prism-rv`.

---

### Pillar 4: True Warm Reboot (`SifiveTest` `0x7777` + `--no-reboot`)

#### 5.9 Reset & Reload Contracts
- **`SifiveTest` (`src/devices/sifive_test.{hpp,cpp}`):**
  - Constructor: `explicit SifiveTest(PoweroffCallback on_poweroff = {}, ResetCallback on_reset = {});`
  - Writing `0x7777` (`kFinisherReset`) invokes `on_reset_()` if set, else falls back to `on_poweroff_(0)` (preserving standalone unit test behavior).
- **`CsrBank::Reset()` (`src/core/csr.{hpp,cpp}`):**
  - Resets all architectural CSR fields (`mstatus_` back to reset `UXL`/`SXL`, `medeleg_`, `mideleg_`, `mie_`, `mtvec_`, `mcounteren_`, `menvcfg_`, `mscratch_`, `mepc_`, `mcause_`, `mtval_`, `mip_`, `hw_irq_pending_`, `mcycle_offset_`, `stvec_`, `scounteren_`, `sscratch_`, `sepc_`, `scause_`, `stval_`, `stimecmp_ = UINT64_MAX`, `satp_`, `pmpcfg*`, `pmpaddr_`) while preserving `isa_`, `misa_`, descriptor tables, and `mtime_source_`.
- **`AddressSpace::ClearDram()` (`src/mmu/address_space.{hpp,cpp}`):**
  - Zero-fills `dram_` and clears all code-page hart bitmasks across all pages.
- **`VirtBoard::ReloadBootImages()` (`src/machine/virt_board.{hpp,cpp}`):**
  - Saves the immutable boot parameters from `VirtBoardConfig` (`bios_path`, `kernel_path`, `initrd_path`, `cmdline`, `dtb_dump_path`, `num_harts`, `isa`).
  - `ReloadBootImages()` calls `bus_.ClearDram()`, re-runs `LoadElf64` or `LoadFirmwareBootImages` (with current `ActiveVirtioSlots()`), updates `boot_info_`, and re-anchors CLINT wall-clock mode if firmware mode is active.
- **`SmpCoordinator` (`src/machine/smp_coordinator.{hpp,cpp}`):**
  - Adds `RequestReboot()` (atomically sets `reboot_requested_ = true` and calls `RequestStop(0)`), `RebootRequested() const noexcept`, and `PrepareForReboot()`.
  - `ResetRunState()` clears all per-run state including `total_guest_insns_` and `reboot_requested_`.
  - `PrepareForReboot()` clears `stop_requested_`, `reboot_requested_`, `final_exit_code_`, `has_worker_error_`, `worker_error_`, `sleeping_harts_`, and `hart_next_timer_` while **preserving `total_guest_insns_`** so `--max-insns` bounds total retired instructions across warm reboots identically on `--smp 1` and `--smp N`.
- **`MachineConfig` & `Machine::Run()` (`src/machine/machine.{hpp,cpp}`, `src/main.cpp`):**
  - `MachineConfig` adds `bool no_reboot = false;` (`--no-reboot`) and `enum class ConsoleMode { AUTO, UART, VIRTIO } console_mode = ConsoleMode::AUTO;` (`--console`).
  - `VirtBoardConfig` adds `bool enable_virtio_rng = false;` and `bool enable_virtio_console = false;` (both enabled by `Machine::Create` except `enable_virtio_console = false` under `ConsoleMode::UART`, keeping standalone blank `VirtBoard::Create` unit tests unaffected).
  - `board_cfg.on_reset` calls `smp_->RequestReboot()` when `!cfg.no_reboot`, else `smp_->RequestStop(0)`.
  - **`--stats` & `--max-insns` across warm reboot:** Both accumulate across the full `Machine::Run()` session. On reboot, `HartContext` preserves `hart.stats` as well as `cpu.tlb_hits` and `cpu.indirect_cache_hits` (copied back after zeroing `CpuState`), while resetting `cpu.instret = 0`, `last_instret = 0`, and `tick_remainder = 0`.
  - **`--gdb` across warm reboot:** `RunHartLoop()` suppresses `gdb_stub_->NotifyExit(exit_code)` when `smp_->RebootRequested() && !cfg_.no_reboot` so the GDB TCP session and breakpoints survive across reboots. Only the initial boot honors `cfg_.gdb_wait` (`initial_gdb_wait = (boot_idx == 0 && cfg_.gdb_wait)`); subsequent warm-reboot passes resume continuously from `0x8000_0000` (so any boot/kernel breakpoints fire cleanly and a detached GDB never hangs reboot).
  - `Machine::Run()` wraps hart execution in a clean outer reboot loop (`size_t boot_idx = 0`):
    1. When all harts exit a run pass, if `primary_st.IsOk() && !smp_->HasWorkerError() && smp_->RebootRequested() && !cfg_.no_reboot`:
       - Pause `IoEventLoop` (`SyncGdbWatch(false)` → `console_->DetachFromEventLoop()` → `io_loop_->Stop()`) so zero async RX/resize/alarm callbacks can race with reset or DRAM zeroing.
       - Call `board_->ResetDevices()` and `board_->ReloadBootImages()`.
       - Reset every `HartContext` (flush JIT cache + TLB + pending SMC queue, `csrs.Reset()`, reset `CpuState` to boot ABI `pc = boot.entry_pc`, `priv = MACHINE`, `mhartid = h`, `a0 = h`, `a1 = dtb`, `a2 = fw_info`, restoring `tlb_ptr`/`jump_cache_ptr`/`machine_ptr`/`tlb_hits`/`indirect_cache_hits`, `engine->SyncPriv(*hart, MACHINE)`, reset `last_instret`/`tick_remainder`/`wfi_requested`).
       - Call `smp_->PrepareForReboot()`, re-seed `VirtioConsole` host TTY size, re-attach `HostConsole`, restart `io_loop_->Start()`, increment `++boot_idx`, and continue the outer loop!

---

## 6. Verification & Regression Strategy

### Unit Tests (`prism_unit_tests`)
1. **`GoldfishRtc` (`tests/unit/test_devices.cpp`):**
   - Atomic 64-bit `TIME_LOW` / `TIME_HIGH` latch (advancing mock clock between `TIME_LOW` and `TIME_HIGH` reads returns the latched high word), `Peek()` does not mutate latch, `TIME_LOW`/`TIME_HIGH` writes adjust guest time offset, alarm immediate fire & scheduled timer fire + `IRQ_ENABLED`/`CLEAR_ALARM`/`CLEAR_INTERRUPT`/`ALARM_STATUS`, and `Reset()`.
2. **`VirtioRngBackend` (`tests/unit/test_devices.cpp`):**
   - DeviceID `4`, multi-descriptor writable chain fill with non-zero host entropy, SMC code-page notification on writable buffer, `PushUsed` byte count parity, `Reset()`.
3. **`VirtioConsoleBackend` (`tests/unit/test_devices.cpp`):**
   - DeviceID `3`, `VIRTIO_CONSOLE_F_SIZE` feature bit, config space `cols`/`rows` reads, TX queue callback delivery, RX buffering before & after Queue 0 refill + SMC hook, `SetSize` incrementing `ConfigGeneration` & asserting `kIrqConfigChange`, `IsDriverOkAndQueueReady()`, and `Reset()`.
4. **`HostConsole` (`tests/unit/test_machine_components.cpp`):**
   - `Ctrl+C` (`0x03`) / `Ctrl+Z` (`0x1A`) passthrough in `ProcessInputBytes(tty_active=true)`, `Ctrl-A h` help does not forward or exit, `Ctrl-A x` still exits.
5. **`FdtBootTest` (`tests/unit/test_fdt_boot.cpp`):**
   - Verifies `rtc@101000` (`google,goldfish-rtc`, IRQ `11`) and multi-slot VirtIO nodes (`0`, `1`, `2`) validate cleanly under `dtc`.
6. **Warm Reboot & `--no-reboot` (`tests/unit/test_machine_elf.cpp`):**
   - Boots a bare-metal ELF that writes a marker into a DRAM counter? (Wait: DRAM is cleared on reload, so use `uart_tx_callback` counting boot banners!): on boot #1 guest outputs `'1'` and writes `0x7777` (`kFinisherReset`); host callback sees `'1'` on first boot and on boot #2 guest sees UART RX `'2'` (or runs with `--max-insns` / guest reads UART/marker) and exits with `0x5555` (`kFinisherPass`)! Verifies guest truly rebooted from `0x8000_0000` with clean CSRs/GPRs/DRAM, AND verifies `--no-reboot` exits immediately on first `0x7777` with exit code `0`!

### System & Cross-Platform Regression Gate
- Rebuild `tmp/linux/initramfs.cpio.gz` via `./scripts/fetch-linux.sh --force` (or refresh initramfs using cached APKs cleanly!).
- Extend `tests/system/test_linux_boot.py` (or add focused test cases):
  - Zero `can't access tty; job control turned off` in boot output.
  - `date -u +%s` inside guest matches host UTC timestamp within `±30 s` (verifies Goldfish RTC built-in driver + `CONFIG_RTC_HCTOSYS`).
  - `dd if=/dev/hwrng bs=16 count=1` succeeds (verifies `VirtioRngBackend` + `virtio-rng.ko`).
  - `/dev/hvc0` active and `stty size` matches `VirtioConsole` dimensions (and `Ctrl+C` (`\x03`) interrupts a running `sleep 30` inside guest without killing `prism-rv`!).
  - `reboot -f` triggers a real second OpenSBI → Linux boot to `# ` (and `--no-reboot` exits immediately).
- Full Release + Debug + ASan/UBSan CTest + 430 fast system tests + `xv6-riscv --smp 3` regression + `clang-format` check.

---

## 7. Left to the Builder

- Exact stderr wording of the `Ctrl-A h` escape help line.
- Exact helper method names on `HartContext` for resetting CPU/CSR/TLB state during warm reboot.
