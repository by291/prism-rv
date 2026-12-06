# Device, VirtIO-MMIO & Async I/O Architecture Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `prism-rv`'s peripheral and host I/O architecture in-place—extracting a multi-queue VirtIO-MMIO v2 transport, unifying the 8-slot QEMU `virt` board/DTB registry with `Device::Reset()`, and moving host I/O and WFI wakeups onto a portable POSIX `poll()` event loop—while migrating every existing device and passing 100% of existing regressions.

**Architecture:** `VirtioMmioDevice` encapsulates the VirtIO 1.2 §4.2 MMIO register state machine, multi-queue split virtqueues (including `VIRTQ_DESC_F_INDIRECT`), DMA/SMC notification, and locking, delegating device logic to `VirtioDeviceBackend` (`VirtioBlkBackend`). `VirtBoard` manages QEMU `virt`'s 8 VirtIO-MMIO slots and exports `VirtioMmioSlotDesc` directly to `BuildVirtFdt` without coupling `prism_loader` to `prism_devices`. `IoEventLoop` runs a dedicated POSIX `poll()` + self-pipe thread (with synchronous `PollOnce()` for tests), driving `HostConsole` and one-shot `GdbStub` wakeups while unifying single-hart and multi-hart WFI on `SmpCoordinator::wake_cv_`.

**Tech Stack:** C++20, CMake, GTest, POSIX `poll()`/`pipe()`/`fcntl()`, `clang-format`, pytest system tests.

**Spec:** `docs/superpowers/specs/2026-12-07-phase7-device-io-architecture-design.md`

## Global Constraints

- C++20, zero C++ exceptions in `src/` (`Result<T>` / `Status` only), `-Wall -Wextra -Wpedantic` clean, `.clang-format` clean (Google style, 100 cols, logical blank lines and detailed comments).
- Zero new external dependencies; portable across macOS ARM64 and Linux (ARM64 + `x86_64`) — use `::pipe()` + `::fcntl(O_NONBLOCK | FD_CLOEXEC)` (no Linux-only `pipe2()`/`eventfd()`).
- Keep `prism_loader` decoupled from `prism_devices` (header-only `devices/virt_map.hpp` only).
- Full in-place migration: zero parallel legacy `VirtioBlk`, `HostConsole::PollWithExtraFd`, or `bool has_virtio_blk` paths left behind.
- Strict lock hierarchy: `Device::mu_` → leaf locks (`Plic::mu_`, `HartContext::smc_mu`, `SmpCoordinator::wake_mu_`); `IoEventLoop::mu_` is never held across user callbacks.
- Grouped incremental commits after each independently green task; commit messages must describe concrete technical changes without milestone/phase numbering.

## Review Focus

- **Unaligned or malformed indirect descriptor tables** (`len == 0`, `len % 16 != 0`, `len / 16 > 1024`, nested `VIRTQ_DESC_F_INDIRECT`, cyclic `next`, or `kDescFlagNext` combined with `kDescFlagIndirect` in main table): must return `false` from `PopAvail` cleanly without OOB memory access or infinite loop.
- **Unattached Slot 0 (`DeviceID == 0`) vs. active DTB emission:** Slot 0 at `0x1000_1000` must remain MMIO-mapped returning `DeviceID == 0` when no disk is attached, while `ActiveVirtioSlots()` omits it so `BuildVirtFdt` emits zero `virtio_mmio` nodes.
- **Cross-thread synchronous `IoEventLoop::RemoveFd` barrier & re-entrant self-removal:** Removing a watch from inside its own callback must not deadlock; removing from another thread while the callback is running must block until the callback finishes so callers can safely close fds or destroy state immediately after.
- **Startup closed `stdin` (`EBADF`) and runtime pipe `EOF` (`POLLHUP`):** `HostConsole::AttachToEventLoop` must detect already-closed `stdin_fd` via `fcntl(F_GETFD)` upfront, and runtime EOF on the I/O thread must detach its watch and invoke `NotifyWakeAll()` so a parked WFI hart halts cleanly instead of hanging.
- **Single-hart (`--smp 1`) async PLIC IRQ WFI wakeup & GDB `ServeUntilResume` watch isolation:** Single-hart WFI must wake immediately (< 50 ms) on a background `Plic::SetIrq`, and `Machine` must remove the one-shot `gdb_fd` watch before calling `GdbStub::ServeUntilResume` so `IoEventLoop` never polls a socket owned by `GdbStub`.

---

### Task 1: `Device::Reset()` Contract & Platform Peripheral Resets

**Files:**
- Modify: `src/devices/device.hpp`
- Modify: `src/devices/clint.hpp`, `src/devices/clint.cpp`
- Modify: `src/devices/plic.hpp`, `src/devices/plic.cpp`
- Modify: `src/devices/uart16550.hpp`, `src/devices/uart16550.cpp`
- Modify: `src/devices/sifive_test.hpp`, `src/devices/sifive_test.cpp`
- Test: `tests/unit/test_devices.cpp`

**Interfaces:**
- Produces: `virtual void Device::Reset() {}` overridden by `Clint`, `Plic`, `Uart16550`, `SifiveTest`.

- [ ] **Step 1: Add `virtual void Reset() {}` to `Device` and override on all four platform peripherals**
  - `Clint::Reset()`: under `mu_`, clear `msip_[h] = 0`, restore `mtimecmp_[h] = UINT64_MAX`, zero `mtime_ = 0`, and reset `wall_clock_epoch_ = steady_clock::now()` if `wall_clock_enabled_`.
  - `Plic::Reset()`: under `mu_`, zero `priorities_`, `level_words_`, `pending_words_`, `claimed_words_`, `enable_words_`, `thresholds_`, and `context_pending_`.
  - `Uart16550::Reset()`: under `mu_`, clear `rx_fifo_`, zero `ier_`/`lcr_`/`mcr_`/`msr_`/`scr_`/`dll_`/`dlm_`, clear `fifo_enabled_`/`thre_ip_`, call `UpdateIrqLocked()` (deasserts PLIC IRQ). Preserve `tx_callback_`.
  - `SifiveTest::Reset()`: override no-op (preserving `on_poweroff_`).

- [ ] **Step 2: Write unit tests for peripheral `Reset()` in `tests/unit/test_devices.cpp`**
  - `DevicesTest.PlatformPeripheralsResetClearsGuestStateAndIrqs`: mutate `Clint` (`msip`, `mtimecmp`, `mtime`, wall-clock mode), `Plic` (priority/enable/pending/claimed/threshold), `Uart16550` (RX FIFO, `IER`/`LCR`/`MCR`/`SCR`, latched `THRE` IRQ), and `SifiveTest`; invoke `Reset()` via `Device&`; assert all guest-visible registers/FIFOs/IRQs return to power-on state while `Uart16550` `tx_callback_` and `Clint` wall-clock mode stay intact.

- [ ] **Step 3: Build & run unit tests**
  - Run: `cmake --build --preset default --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter='DevicesTest.*'`
  - Expected: All `DevicesTest.*` pass with 0 compiler warnings.

- [ ] **Step 4: Commit**
  - `git commit -m "feat(devices): add Device::Reset contract and implement peripheral resets"`

---

### Task 2: Unified `VirtioMmioDevice` Transport + Multi-Queue `Virtqueue` & In-Place `VirtioBlkBackend` Migration

**Files:**
- Create: `src/devices/virtio_mmio.hpp`
- Create: `src/devices/virtio_mmio.cpp`
- Modify: `src/devices/virtio_blk.hpp`
- Modify: `src/devices/virtio_blk.cpp`
- Modify: `src/machine/virt_board.hpp`
- Modify: `src/machine/virt_board.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/unit/test_devices.cpp`

**Interfaces:**
- Consumes: `Device::Reset()`, `AddressSpace`, `Plic`.
- Produces:
  - `VirtqueueConfig { uint32_t max_size = 256U; }`
  - `VirtqDesc { uint64_t addr; uint32_t len; uint16_t flags; uint16_t next; }`
  - `VirtqChain { uint16_t head_idx; std::vector<VirtqDesc> descs; }`
  - `VirtioTransportAccess` (`QueueReady`, `QueueSize`, `PopAvail`, `PushUsed`, `RaiseUsedIrq`, `NotifyConfigChange`, `DmaRead`, `DmaWrite`, `DramHostPtr`, `NotifyCodePages`, `DriverFeatures`)
  - `VirtioDeviceBackend` (`DeviceId`, `DeviceFeatures`, `QueueConfigs`, `ReadConfig`, `WriteConfig`, `OnQueueNotify`, `OnReset`)
  - `VirtioMmioDevice final : public Device` (`Read`, `Peek`, `Write`, `Reset`, `WithLockedAccess`, `DeviceId`, `Irq`, `Backend`)
  - `VirtioBlkBackend final : public VirtioDeviceBackend` (`AttachImage`, `AttachMemoryImage`, `HasImage`, `CapacitySectors`)

- [ ] **Step 1: Implement `src/devices/virtio_mmio.{hpp,cpp}` and add to `CMakeLists.txt`**
  - Implement VirtIO-MMIO v2 registers (`0x000..0x0FC`), 1/2/4/8-byte config space read/write (`0x100..0xFFF`), multi-queue array sized from `backend_->QueueConfigs()`, acquire/release `std::atomic_ref<uint16_t>` ring indices with unaligned fallback, `VIRTQ_DESC_F_INDIRECT` expansion (rejecting `kDescFlagNext` on indirect desc, `len == 0`, `len % 16 != 0`, `count > 1024`, nested indirect, cycles), automatic `VIRTIO_F_VERSION_1` (bit 32) + `VIRTIO_F_INDIRECT_DESC` (bit 28), `ConfigGeneration` + `kIrqConfigChange`, `Peek()`, `Reset()`, and `WithLockedAccess()`.

- [ ] **Step 2: Migrate `src/devices/virtio_blk.{hpp,cpp}` in-place to `VirtioBlkBackend`**
  - Delete all monolithic VirtIO-MMIO register and virtqueue code.
  - Implement `VirtioBlkBackend` (`kDeviceIdBlk = 2`, `kQueueNumMax = 128`, `VIRTIO_BLK_F_FLUSH`, `ReadConfig` 64-bit sector capacity, `OnQueueNotify` draining `PopAvail` → `ExecuteBlkIo` → `PushUsed` → `RaiseUsedIrq`).
  - Wire `VirtBoard` to instantiate `VirtioMmioDevice` + `VirtioBlkBackend` in Slot 0 so the full tree builds cleanly at this commit.

- [ ] **Step 3: Migrate existing `VirtioBlk` tests and add `VirtioMmioDevice` transport tests in `tests/unit/test_devices.cpp`**
  - Migrate every existing `VirtioBlk*` test to construct `VirtioMmioDevice` + `VirtioBlkBackend` (preserving 100% of assertions).
  - Add `DevicesTest.VirtioMmioMultiQueueIndirectDescriptorsAsyncPushAndReset`: tests 2-queue fake backend (`QueueSel` 0 & 1), valid `VIRTQ_DESC_F_INDIRECT` chain, malformed/nested/cyclic indirect table rejection, async `WithLockedAccess` RX push + SMC code-page callback, `NotifyConfigChange` (`ConfigGeneration` + `kIrqConfigChange`), `Peek()`, and `Reset()`.

- [ ] **Step 4: Build & run full CTest suite**
  - Run: `cmake --build --preset default && ctest --preset default --output-on-failure`
  - Expected: 100% tests pass, 0 warnings.

- [ ] **Step 5: Commit**
  - `git commit -m "refactor(devices): extract VirtioMmioDevice transport and migrate VirtioBlk"`

---

### Task 3: 8-Slot VirtIO-MMIO Board Registry & Single-Source DTB Generation

**Files:**
- Modify: `src/devices/virt_map.hpp`
- Modify: `src/loader/fdt_builder.hpp`, `src/loader/fdt_builder.cpp`
- Modify: `src/loader/boot_loader.hpp`, `src/loader/boot_loader.cpp`
- Modify: `src/machine/virt_board.hpp`, `src/machine/virt_board.cpp`
- Test: `tests/unit/test_fdt_boot.cpp`
- Test: `tests/unit/test_machine_components.cpp`

**Interfaces:**
- Consumes: `VirtioMmioDevice`, `VirtioBlkBackend`, `Device::Reset()`.
- Produces:
  - `virt_map::kVirtioSlotCount = 8`, `VirtioSlotBase(slot)`, `VirtioSlotIrq(slot)`, `virt_map::VirtioMmioSlotDesc`
  - `VirtFdtConfig::virtio_mmio_slots`, `BootLoadRequest::virtio_mmio_slots`
  - `VirtBoard::AttachVirtioDevice(slot, backend)`, `VirtBoard::VirtioSlot(slot)`, `VirtBoard::VirtioBlk()`, `VirtBoard::ActiveVirtioSlots()`, `VirtBoard::ResetDevices()`.

- [ ] **Step 1: Add 8-slot VirtIO-MMIO map and `VirtioMmioSlotDesc` to `src/devices/virt_map.hpp`**
  - Define `kVirtioSlotCount = 8U`, `kVirtioMmioBase = 0x1000'1000ULL`, `kVirtioMmioStride = 0x1000ULL`, `kVirtioIrqBase = 1U`, `kVirtioBlkSlot = 0U`, `VirtioSlotBase(slot)`, `VirtioSlotIrq(slot)`, and `struct VirtioMmioSlotDesc`. Keep `kVirtioBlkBase`/`Size`/`Irq` derived from Slot 0 helpers.

- [ ] **Step 2: Replace `bool has_virtio_blk` with `virtio_mmio_slots` in `fdt_builder.{hpp,cpp}` and `boot_loader.{hpp,cpp}`**
  - Validate each slot descriptor (`size > 0`, `irq > 0`, no duplicate base/irq) and emit `virtio_mmio@<base>` nodes in order.

- [ ] **Step 3: Upgrade `VirtBoard` to 8-slot `virtio_slots_` array, `ActiveVirtioSlots()`, and `ResetDevices()`**
  - Register Slot 0 (`VirtioBlkBackend`) via `AttachVirtioDevice`; export `ActiveVirtioSlots()` (slots with `DeviceId() != 0`) directly to `BootLoadRequest::virtio_mmio_slots`; implement `ResetDevices()` resetting all VirtIO slots + UART + SiFiveTest → PLIC → CLINT.

- [ ] **Step 4: Update `tests/unit/test_fdt_boot.cpp` and `tests/unit/test_machine_components.cpp`**
  - Migrate `has_virtio_blk` references to `virtio_mmio_slots`.
  - Add tests for 0, 1, and 3 VirtIO-MMIO slots validated with `dtc`, invalid slot descriptor rejection, and `VirtBoard::ActiveVirtioSlots()` + `VirtBoard::ResetDevices()`.

- [ ] **Step 5: Build & run full CTest suite**
  - Run: `cmake --build --preset default && ctest --preset default --output-on-failure`
  - Expected: 100% tests pass.

- [ ] **Step 6: Commit**
  - `git commit -m "refactor(virt): unify 8-slot VirtIO-MMIO board registry and FDT generation"`

---

### Task 4: Portable POSIX `IoEventLoop` (Self-Pipe, Oneshot Watches, Timers & `PollOnce`)

**Files:**
- Create: `src/machine/io_event_loop.hpp`
- Create: `src/machine/io_event_loop.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/unit/test_machine_components.cpp`

**Interfaces:**
- Produces: `IoEventLoop` (`Create`, `Start`, `Stop`, `IsRunning`, `AddFd`, `UpdateFd`, `RemoveFd`, `AddTimer`, `RemoveTimer`, `HasActiveFdWatches`, `PollOnce`), `WatchId`, `TimerId`, `PollEvents`.

- [ ] **Step 1: Implement `src/machine/io_event_loop.{hpp,cpp}` and add to `CMakeLists.txt`**
  - Portable `::pipe()` + `::fcntl(O_NONBLOCK | FD_CLOEXEC)` self-pipe wakeup.
  - Lock-free-callback dispatch (snapshot ready entries under `mu_`, mark `active_callback_watch_id_` / `active_callback_timer_id_`, auto-disarm `oneshot` watches, release `mu_` before invoking callbacks, notify `callback_done_cv_` on completion).
  - Re-entrant-safe `RemoveFd`/`RemoveTimer` with cross-thread synchronous barrier when removing an active callback from a non-I/O thread.
  - `PollOnce(timeout_ms)` for deterministic unit tests when `!IsRunning()`.

- [ ] **Step 2: Add comprehensive `IoEventLoop` unit tests in `tests/unit/test_machine_components.cpp`**
  - `MachineComponentsTest.IoEventLoopPollOnceOneshotAndTimers`: tests `PollOnce` fd readiness, `oneshot` auto-disarm + `UpdateFd` re-arm, one-shot & repeating timers, and `HasActiveFdWatches()`.
  - `MachineComponentsTest.IoEventLoopThreadSafeReentrantAndCrossThreadRemove`: tests background `Start()`/`Stop()`, re-entrant `RemoveFd` inside callback (zero deadlock), and cross-thread synchronous `RemoveFd` barrier while a callback is mid-flight (verifying callback finishes strictly before `RemoveFd` returns).

- [ ] **Step 3: Build & run unit tests**
  - Run: `cmake --build --preset default --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter='MachineComponentsTest.*'`
  - Expected: All `MachineComponentsTest.*` pass.

- [ ] **Step 4: Commit**
  - `git commit -m "feat(machine): add portable POSIX poll IoEventLoop with timers and safe watch removal"`

---

### Task 5: Migrate `HostConsole`, Unify Single/Multi-Hart WFI & `GdbStub` Wakeup + Full Verification

**Files:**
- Modify: `src/machine/host_console.hpp`, `src/machine/host_console.cpp`
- Modify: `src/machine/smp_coordinator.hpp`, `src/machine/smp_coordinator.cpp`
- Modify: `src/machine/machine.hpp`, `src/machine/machine.cpp`
- Test: `tests/unit/test_machine_components.cpp`
- Test: `tests/unit/test_machine_elf.cpp`

**Interfaces:**
- Consumes: `IoEventLoop`, `VirtBoard`.
- Produces:
  - `HostConsole::AttachToEventLoop(IoEventLoop&, on_rx_byte, on_exit_requested, on_eof_notify)` & `DetachFromEventLoop()` (old `PollStdin`/`PollWithExtraFd`/`ConsolePollResult` deleted).
  - Unified `SmpCoordinator::HandleWfiIdle(HartContext&, bool has_external_wake_sources, const std::function<bool()>& extra_wake_ready)`.

- [ ] **Step 1: Migrate `HostConsole` (`src/machine/host_console.{hpp,cpp}`)**
  - Delete `ConsolePollResult`, `PollStdin`, `PollWithExtraFd`.
  - Add `AttachToEventLoop` (validates `::fcntl(stdin_fd_, F_GETFD) != -1`, marks `stdin_eof_` immediately if already closed, handles `Ctrl-A x` via `on_exit_requested`, handles `EOF`/`POLLERR`/`POLLNVAL` via re-entrant `RemoveFd` + `on_eof_notify`) and `DetachFromEventLoop`.

- [ ] **Step 2: Unify `SmpCoordinator::HandleWfiIdle` (`src/machine/smp_coordinator.{hpp,cpp}`)**
  - Delete `HandleWfiSingleHart` and `HandleWfiMultiHart`; implement single unified `HandleWfiIdle` using `wake_cv_` across both `--smp 1` and `--smp N`.
  - Call `NotifyWakeAll()` unconditionally inside `RequestStop()`.

- [ ] **Step 3: Wire `IoEventLoop`, unconditional `on_irq_wake`, and `GdbStub` one-shot watch in `Machine` (`src/machine/machine.{hpp,cpp}`)**
  - Remove `next_stdin_poll_insns_` and CPU-loop stdin polling.
  - Wire `board_cfg.on_irq_wake` unconditionally (for `--smp 1` and `--smp N`).
  - In `Machine::Run()`: attach `HostConsole` → start `IoEventLoop` → run harts (with `SyncGdbWatch` one-shot wakeup around `GdbStub::ServeUntilResume`) → stop/join harts → clear GDB watch → detach `HostConsole` → stop `IoEventLoop` before session/board teardown.

- [ ] **Step 4: Migrate tests and add single-hart async WFI wakeup test**
  - Update `tests/unit/test_machine_components.cpp`: migrate `HostConsolePollWithExtraFdAndEofHandling` to `HostConsole` + `IoEventLoop::PollOnce`.
  - Update `tests/unit/test_machine_elf.cpp`: migrate `ClosedStdinHaltsCleanlyOnWfi` subtest 2 to `stdin_guard.CloseWriteEnd()` (closing pipe write end for standard `POLLHUP`/EOF).
  - Add `MachineElfTest.SingleHartWfiWakesImmediatelyOnAsyncUartIrq`: boots a single-hart WFI loop (no timer armed, `enable_stdin = false`), pushes a UART RX byte from a background thread after 15 ms, verifies guest wakes immediately (< 200 ms), handles the PLIC IRQ, and exits via `SifiveTest` with `exit_code == 0`.

- [ ] **Step 5: Commit migration**
  - `git commit -m "refactor(machine): migrate HostConsole to IoEventLoop and unify WFI wakeup"`

- [ ] **Step 6: Full Verification Gate & Roadmap Update**
  - Format check (`clang-format --dry-run --Werror`) on all modified/created files.
  - Build & pass `ctest` on `default` (Release), `debug` (Debug), and `asan` (ASan/UBSan).
  - Run system tests: `pytest tests/system/test_riscv_tests.py tests/system/test_gdb_stub.py tests/system/test_linux_boot.py tests/system/test_xv6_smp.py`.
  - Update `docs/ROADMAP.md` to record completed verification results and commit.
