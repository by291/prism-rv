# Interactive Terminal, Goldfish RTC, VirtIO-RNG & Warm Reboot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a full interactive Linux terminal experience (controlling TTY + job control, raw `ISIG` passthrough, `VirtioConsole` + `SIGWINCH` resize), accurate host UTC time via Goldfish RTC, hardware entropy via `VirtioRng`, and true warm reboot (`SifiveTest` `0x7777` + `--no-reboot`).

**Architecture:** Extract `FillHostEntropy` into `prism_core` for FDT and `VirtioRngBackend` (Slot 1). Add `GoldfishRtc` (`0x0010_1000`, IRQ 11) with lock-safe alarm scheduler callbacks decoupled from `IoEventLoop` and unconditional `/soc/rtc@101000` DTB emission. Add single-port `VirtioConsoleBackend` (Slot 2, `VIRTIO_CONSOLE_F_SIZE`), wire `HostConsole` `ISIG` disable + async-signal-safe `SIGWINCH` self-pipe + `--console <auto|uart|virtio>` routing. Add `CsrBank::Reset`, `AddressSpace::ClearDram`, `VirtBoard::ReloadBootImages`, `SmpCoordinator::RequestReboot`/`PrepareForReboot`, and `Machine::PerformWarmReboot()` preserving `--stats`/`--max-insns` and `--gdb` sessions across reboots.

**Tech Stack:** C++20, CMake, GTest, POSIX `termios`/`ioctl(TIOCGWINSZ)`/`sigaction(SIGWINCH)`/`pipe()`, Alpine BusyBox `/sbin/init` + `/etc/inittab`, pytest system tests.

**Spec:** `docs/superpowers/specs/2026-12-07-terminal-rtc-rng-reboot-design.md`

## Global Constraints

- C++20, zero C++ exceptions in `src/`, `-Wall -Wextra -Wpedantic` clean, `.clang-format` clean, logical blank lines and detailed comments.
- Zero new external dependencies; portable across macOS ARM64 and Linux (ARM64 + `x86_64`).
- Preserve `CMakeLists.txt` library DAG (`prism_loader` must NOT link `prism_devices`; `prism_devices` must NOT link `prism_machine`).
- Strict lock hierarchy: `Device::mu_` → leaf locks (`Plic::mu_`, `HartContext::smc_mu`, `SmpCoordinator::wake_mu_`). Never hold `GoldfishRtc::mu_` while calling `IoEventLoop::AddTimer` / `RemoveTimer`.
- Signal handlers (`SIGWINCH`, `SIGINT`) must remain 100% async-signal-safe.
- Incremental grouped commits with descriptive technical messages (no milestone/phase numbering).

## Review Focus

- **Lock-order safety on `GoldfishRtc` alarm reschedule/cancel:** `Write()` and `Reset()` must release `GoldfishRtc::mu_` before invoking `cancel_cb` / `schedule_cb` (which synchronously wait on `IoEventLoop` callback completion), and stale alarm callbacks must be rejected via monotonic `alarm_generation_`.
- **Console routing without breaking `xv6-riscv` or custom kernels:** `--console auto` must route `stdin` to `UART16550` until `VirtioConsole` reports `IsDriverOkAndQueueReady(0)`, `--console uart` omits Slot 2 completely, and `--console virtio` buffers `stdin` in `VirtioConsole`'s `rx_buffer_` while leaving UART TX intact.
- **No lost keystrokes on `VirtioConsole` RX refill:** Bytes arriving before Queue 0 has descriptors must queue in bounded `rx_buffer_` and drain immediately on the guest's next `QueueNotify(0)`.
- **Warm reboot consistency across `--max-insns`, `--stats`, and `--gdb`:** `PrepareForReboot()` preserves `total_guest_insns_`; `HartContext` preserves accumulated `stats` + `cpu.tlb_hits`/`indirect_cache_hits`; `RunHartLoop()` suppresses `NotifyExit` on reboot and skips `gdb_wait` after boot 0.
- **Piped/non-TTY determinism:** `HostConsole` must NOT create `winch_pipe_` or install `SIGWINCH` or decode `Ctrl-A` escapes when stdin is not an interactive TTY.

---

### Task 1: Shared Host Entropy Helper & `VirtioRngBackend` (Slot 1)

**Files:**
- Create: `src/core/host_entropy.hpp`, `src/core/host_entropy.cpp`
- Modify: `src/loader/fdt_builder.cpp` (reuse `FillHostEntropy`)
- Modify: `src/devices/virt_map.hpp` (add `kVirtioRngSlot = 1U`, `kVirtioConsoleSlot = 2U`)
- Create: `src/devices/virtio_rng.hpp`, `src/devices/virtio_rng.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/unit/test_devices.cpp`

**Interfaces:**
- Produces: `void FillHostEntropy(std::span<uint8_t> dst) noexcept`, `VirtioRngBackend final : public VirtioDeviceBackend` (`kDeviceIdRng = 4U`, `kQueueNumMax = 64U`).

- [ ] **Step 1: Create `src/core/host_entropy.{hpp,cpp}`, wire into `prism_core`, and refactor `fdt_builder.cpp`**
- [ ] **Step 2: Create `src/devices/virtio_rng.{hpp,cpp}`, wire into `prism_devices`, add slot constants in `virt_map.hpp`**
- [ ] **Step 3: Add `DevicesTest.VirtioRngFillsWritableChainsAndNotifiesCodePages` in `tests/unit/test_devices.cpp`**
- [ ] **Step 4: Format, build, run `DevicesTest.*` & `FdtBootTest.*`, and commit**
  - `git commit -m "feat(devices): add shared host CSPRNG helper and VirtIO-RNG backend"`

---

### Task 2: `GoldfishRtc` Peripheral (`0x0010_1000`, IRQ 11) & DTB `rtc@101000`

**Files:**
- Modify: `src/devices/virt_map.hpp` (`kGoldfishRtcBase`, `kGoldfishRtcSize`, `kGoldfishRtcIrq`)
- Create: `src/devices/goldfish_rtc.hpp`, `src/devices/goldfish_rtc.cpp`
- Modify: `src/loader/fdt_builder.cpp` (emit `/soc/rtc@101000`)
- Modify: `src/machine/virt_board.hpp`, `src/machine/virt_board.cpp` (own + register + reset `GoldfishRtc`)
- Modify: `CMakeLists.txt`
- Test: `tests/unit/test_devices.cpp`, `tests/unit/test_fdt_boot.cpp`

**Interfaces:**
- Produces: `GoldfishRtc final : public Device` (`Read`, `Peek`, `Write`, `Reset`, `SetAlarmScheduler`, `CurrentTimeNs`).

- [ ] **Step 1: Add Goldfish RTC map constants and implement `src/devices/goldfish_rtc.{hpp,cpp}`**
- [ ] **Step 2: Emit `/soc/rtc@101000` (`google,goldfish-rtc`, IRQ 11) in `BuildVirtFdt` and register `GoldfishRtc` on `VirtBoard`**
- [ ] **Step 3: Add `DevicesTest.GoldfishRtcAtomicLatchOffsetAlarmAndReset` and update `FdtBootTest` for `rtc@101000`**
- [ ] **Step 4: Format, build, run `DevicesTest.*` & `FdtBootTest.*`, and commit**
  - `git commit -m "feat(devices): add Goldfish RTC peripheral and Devicetree node"`

---

### Task 3: `VirtioConsoleBackend` (Slot 2), `HostConsole` `ISIG`/`SIGWINCH`, & Console Routing

**Files:**
- Modify: `src/devices/virtio_mmio.hpp`, `src/devices/virtio_mmio.cpp` (`IsDriverOkAndQueueReady`)
- Create: `src/devices/virtio_console.hpp`, `src/devices/virtio_console.cpp`
- Modify: `src/machine/host_console.hpp`, `src/machine/host_console.cpp` (`ISIG` off, `Ctrl-A h`, `QueryTerminalSize`, `SIGWINCH` self-pipe)
- Modify: `src/machine/virt_board.hpp`, `src/machine/virt_board.cpp` (mount `VirtioRngBackend` Slot 1 & `VirtioConsoleBackend` Slot 2)
- Modify: `src/machine/machine.hpp`, `src/machine/machine.cpp` (`ConsoleMode`, stdin routing, `SIGWINCH` resize wiring, `GoldfishRtc` alarm scheduler wiring)
- Modify: `src/main.cpp` (`--console <auto|uart|virtio>`)
- Modify: `CMakeLists.txt`
- Test: `tests/unit/test_devices.cpp`, `tests/unit/test_machine_components.cpp`

**Interfaces:**
- Produces: `VirtioMmioDevice::IsDriverOkAndQueueReady(uint32_t)`, `VirtioConsoleBackend`, `HostConsole::QueryTerminalSize`, `MachineConfig::ConsoleMode`.

- [ ] **Step 1: Add `IsDriverOkAndQueueReady` and implement `src/devices/virtio_console.{hpp,cpp}`**
- [ ] **Step 2: Upgrade `HostConsole` with `ISIG` off, `Ctrl-A h`, `QueryTerminalSize`, and `SIGWINCH` pipe**
- [ ] **Step 3: Wire `VirtioRng`, `VirtioConsole`, `GoldfishRtc` alarm scheduler, and `--console` into `VirtBoard`, `Machine`, and `main.cpp`**
- [ ] **Step 4: Add unit tests for `VirtioConsoleBackend` (TX/RX buffering/resize/config IRQ/reset) and `HostConsole` (`Ctrl+C`/`Ctrl+Z` passthrough, `Ctrl-A h`)**
- [ ] **Step 5: Format, build, run full CTest, and commit**
  - `git commit -m "feat(console): add VirtIO-console, SIGWINCH resize sync, and raw ISIG passthrough"`

---

### Task 4: True Warm Reboot (`SifiveTest` `0x7777`, `CsrBank::Reset`, `VirtBoard::ReloadBootImages`, `--no-reboot`)

**Files:**
- Modify: `src/core/csr.hpp`, `src/core/csr.cpp` (`CsrBank::Reset()`)
- Modify: `src/mmu/address_space.hpp`, `src/mmu/address_space.cpp` (`AddressSpace::ClearDram()`)
- Modify: `src/devices/sifive_test.hpp`, `src/devices/sifive_test.cpp` (distinct `ResetCallback`)
- Modify: `src/machine/virt_board.hpp`, `src/machine/virt_board.cpp` (`ReloadBootImages()`, `on_reset`)
- Modify: `src/machine/smp_coordinator.hpp`, `src/machine/smp_coordinator.cpp` (`RequestReboot()`, `RebootRequested()`, `PrepareForReboot()`)
- Modify: `src/machine/machine.hpp`, `src/machine/machine.cpp` (`no_reboot`, `PerformWarmReboot()`, outer reboot loop, GDB session preservation)
- Modify: `src/main.cpp` (`--no-reboot`)
- Test: `tests/unit/test_devices.cpp`, `tests/unit/test_machine_elf.cpp`

- [ ] **Step 1: Implement `CsrBank::Reset()`, `AddressSpace::ClearDram()`, and `SifiveTest` `ResetCallback`**
- [ ] **Step 2: Implement `VirtBoard::ReloadBootImages()`, `SmpCoordinator::RequestReboot()`/`PrepareForReboot()`, and `Machine::PerformWarmReboot()` + `--no-reboot`**
- [ ] **Step 3: Add unit tests for `SifiveTest` reset callback, `CsrBank::Reset()`, bare-metal warm reboot (multi-boot + `--no-reboot` + `--max-insns` bounding reboot loops)**
- [ ] **Step 4: Format, build, run full CTest, and commit**
  - `git commit -m "feat(machine): implement true warm reboot on SiFive Test reset with --no-reboot"`

---

### Task 5: Linux Initramfs Upgrade (`fetch-linux.sh` / `run-linux.sh`), System Tests & Full Verification

**Files:**
- Modify: `scripts/fetch-linux.sh` (extract `virtio-rng.ko` + `virtio_console.ko`, BusyBox `/sbin/init` + `/etc/inittab`, optional `--rebuild-initramfs` using cached APKs)
- Modify: `scripts/run-linux.sh` (`--no-reboot`, `--console <auto|uart|virtio>`)
- Modify: `tests/system/test_linux_boot.py` (verify zero `can't access tty`, Goldfish RTC UTC time, `/dev/hwrng`, `/dev/hvc0` + `Ctrl+C` + `TIOCSWINSZ` resize, warm `reboot -f` + `--no-reboot`)
- Modify: `docs/ROADMAP.md` (mark completed with verified results)

- [ ] **Step 1: Update `scripts/fetch-linux.sh` and `scripts/run-linux.sh` and regenerate `tmp/linux/initramfs.cpio.gz`**
- [ ] **Step 2: Extend `tests/system/test_linux_boot.py` to test terminal job control, `Ctrl+C`, `SIGWINCH` resize, RTC time, `/dev/hwrng`, and warm reboot**
- [ ] **Step 3: Commit scripts & system tests**
  - `git commit -m "feat(linux): enable BusyBox init/inittab, virtio-console/rng modules, and interactive system tests"`
- [ ] **Step 4: Run full verification gate (`clang-format`, Release + Debug + ASan/UBSan CTest, 430+ fast system tests, `xv6-riscv --smp 3`)**
- [ ] **Step 5: Update `docs/ROADMAP.md` and commit**
  - `git commit -m "docs(roadmap): record completed interactive terminal, Goldfish RTC, VirtIO-RNG, and warm reboot"`
