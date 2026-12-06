# Phase 7 Design — Device, VirtIO-MMIO & Async I/O Architecture Upgrade

**Date:** 2026-12-07  
**Status:** Ready for User Approval (Builder Check Completed)  
**Roadmap Reference:** [docs/ROADMAP.md](../../ROADMAP.md) — Phase 7

---

## 1. Intent & Motivation

`prism-rv` currently implements five hard-coded, synchronous MMIO peripherals (`Clint`, `Plic`, `SifiveTest`, `Uart16550`, and a monolithic `VirtioBlk`) coupled to a Hart-0 polling loop (`HostConsole::PollWithExtraFd`). That baseline is solid for `xv6-riscv` and minimal Linux boot, but has three structural bottlenecks that block Phases 8–10 (interactive terminal UX + `VirtioConsole`, Goldfish RTC, `VirtioRng`, `lwIP`-backed `VirtioNet`, and `VirtioFs`):

1. **Monolithic VirtIO-MMIO transport:** `VirtioBlk` embeds the entire VirtIO-MMIO v2 register state machine, single-queue (`queue_sel == 0`, `max_size == 16`) split-virtqueue traversal, ring atomics, and DMA/SMC code-page notification. Upcoming devices require multi-queue support (`RX`/`TX` or `hiprio`/`request`), larger queue depths (up to `256`), `VIRTQ_DESC_F_INDIRECT`, config-change IRQs, and asynchronous device-initiated RX completions.
2. **Hart-0-coupled host I/O polling & split WFI paths:** `stdin` and `gdb_fd` are polled synchronously via `HostConsole::PollWithExtraFd`, `Machine::RunHartLoop` runs periodic `stdin` polls on the CPU hot path, and single-hart (`--smp 1`) mode does not even wire `on_irq_wake` to `SmpCoordinator`. Async host peripherals (`VirtioNet` sockets, `lwIP` timers, `SIGWINCH`) cannot wake a sleeping single-hart guest immediately without unifying host I/O and WFI wakeup.
3. **Hard-coded board & DTB wiring:** Adding a peripheral currently requires threading per-device boolean flags (`has_virtio_blk`) across 6 layers (`MachineConfig` → `VirtBoardConfig` → `VirtBoard` → `BootLoadRequest` → `VirtFdtConfig` → `BuildVirtFdt`), inviting drift between MMIO apertures and Devicetree nodes.

**Core principle:** This phase performs a **full in-place architectural migration** — no parallel legacy implementations. `VirtioBlk`, `HostConsole`, `SmpCoordinator`, `VirtBoard`, and `BuildVirtFdt` are migrated onto the upgraded infrastructure and old paths are deleted, verified against the entire existing unit, differential, and system test suite before any Phase 8–10 peripherals are added.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Extract a reusable, thread-safe VirtIO-MMIO v2 transport (`VirtioMmioDevice`) + multi-queue split `Virtqueue` supporting `VIRTQ_DESC_F_INDIRECT`, config-change IRQs, and async RX completions, and migrate `VirtioBlk` onto it in-place (`VirtioBlkBackend`).
- Introduce a portable POSIX `poll()` + self-pipe `IoEventLoop` running on a dedicated background host I/O thread (plus synchronous `PollOnce()` for deterministic unit tests), migrate `HostConsole` onto it in-place, remove `stdin` polling from the CPU hot loop, and unify single-hart and multi-hart WFI wakeup via `SmpCoordinator`.
- Add a uniform `Device::Reset()` contract across all MMIO peripherals.
- Upgrade `VirtBoard` and `BuildVirtFdt` to use QEMU `virt`'s 8-slot VirtIO-MMIO bus (`0x1000_1000..0x1000_8000`, PLIC IRQs `1..8`) and a board-exported device descriptor list as the single source of truth for MMIO registration and DTB generation.
- Preserve **100% behavioral parity** across macOS ARM64, Linux ARM64, and Linux `x86_64` (Release, Debug, ASan/UBSan).

### Non-Goals
- Adding new guest-visible peripherals (Goldfish RTC, `VirtioRng`, `VirtioConsole`, `VirtioNet`, `VirtioFs`) — those belong to Phases 8–10.
- Changing terminal `ISIG` behavior or guest `/init` (`cttyhack` / `inittab`) — deferred to Phase 8 so Phase 7 stays a pure, zero-behavior-regression architectural migration.
- Implementing guest warm reboot in `Machine::Run()` — `Device::Reset()` is added now, while warm reboot orchestration is wired in Phase 8.
- Supporting Windows hosts or adding third-party dependencies.

### Anti-Goals (Failure Conditions)
- Keeping a legacy `VirtioBlk` or legacy `HostConsole::PollWithExtraFd` alongside the new abstractions.
- Breaking `CMakeLists.txt`'s static-library DAG (specifically, `prism_loader` must NOT start linking `prism_devices`).
- Breaking `xv6-riscv` compatibility (Slot 0 must remain at `0x1000_1000` / PLIC IRQ `1` with `VirtioBlk` behavior intact).
- Introducing data races, lock-order inversions, dangling callbacks at shutdown, or ASan/UBSan/TSan issues.
- Regressing JIT throughput on `xv6` or Linux benchmarks.

---

## 3. Architectural Constraints

- **Language & Build:** C++20, zero C++ exceptions in `src/` (use `Result<T>` / `Status`), `-Wall -Wextra -Wpedantic` clean, `clang-format` clean, zero new external libraries.
- **Portability:** macOS (Apple Silicon ARM64) and Linux (ARM64 + `x86_64`). Use POSIX `::pipe()` + `::fcntl(O_NONBLOCK | FD_CLOEXEC)` rather than Linux-only `pipe2()` or `eventfd()`.
- **Library DAG (`CMakeLists.txt`):**
  - `prism_core` → `prism_mmu` → `prism_devices`
  - `prism_core` + `prism_mmu` → `prism_loader` (may include header-only `devices/virt_map.hpp`, must NOT link `prism_devices`)
  - `prism_machine` links `prism_devices`, `prism_loader`, `prism_debug`, etc.
- **Guest ABI Compatibility:**
  - `xv6-riscv` hardcodes `VIRTIO0 = 0x1000_1000`, `VIRTIO0_IRQ = 1`.
  - Unattached VirtIO-MMIO slot 0 at `0x1000_1000` must remain MMIO-mapped and report `DeviceID == 0` (VirtIO 1.2 §4.2.2), while omitted from the Linux DTB when unattached.
  - VirtIO ring indices use `std::atomic_ref<uint16_t>` over guest DRAM (`-fno-strict-aliasing` already enabled on `prism_devices`).

---

## 4. Approaches Considered & Decisions Made

### Decision 1: Host I/O Execution Model
- **Option 1A (Selected): Dedicated background `IoEventLoop` thread (POSIX `poll()` + self-pipe) + unified `wake_cv_` WFI**
  - One lightweight I/O thread multiplexes `wake_pipe`, `stdin` (`HostConsole`), one-shot GDB socket wakeups, and future `VirtioNet`/`lwIP (NO_SYS=1)` sockets & timers.
  - `Plic::SetIrq` / `Clint` IPIs wake `SmpCoordinator::NotifyWakeAll()` identically for `--smp 1` and `--smp N`.
  - **Why selected:** Eliminates `stdin` syscalls from the JIT loop, makes single-hart WFI wake instantaneously on async IRQs, and gives Phase 9's `lwIP (NO_SYS=1)` a natural single-threaded home with zero extra locks.
- **Option 1B (Rejected): Cooperative polling on Hart 0**
  - Would starve async I/O when Hart 0 sleeps or computes under SMP, add jitter to future `lwIP` TCP ACKs, and perpetuate separate single-hart/multi-hart WFI loops.

### Decision 2: VirtIO-MMIO Transport Design
- **Option 2A (Selected): Composition (`VirtioMmioDevice` transport + `VirtioDeviceBackend` interface)**
  - `VirtioMmioDevice final : public Device` owns all VirtIO-MMIO v2 registers, multi-queue state, DMA/SMC helpers, IRQ latching, and `mu_`; concrete devices implement `VirtioDeviceBackend`.
  - **Why selected:** Centralizes concurrency/locking in one place, eliminates boilerplate in concrete devices, and allows testing every transport feature (multi-queue, indirect descriptors, async RX push, config-change IRQ, reset) against a minimal fake backend.
- **Option 2B (Rejected): Protected inheritance (`class VirtioBlk : public VirtioMmioDevice`)**
  - Increases risk of lock-order mistakes in subclasses and couples transport tests to derived device types.

### Decision 3: Board & DTB Single Source of Truth (One Sensible Way)
- `virt_map.hpp` defines the 8-slot QEMU `virt` VirtIO-MMIO map (`0x1000_1000..0x1000_8000`, stride `0x1000`, PLIC IRQs `1..8`) and a header-only `VirtioMmioSlotDesc { uint32_t slot; uint64_t base; uint64_t size; uint32_t irq; }`.
- `VirtBoard` registers active devices into slots and exports `std::vector<VirtioMmioSlotDesc>` directly to `BootLoadRequest` → `VirtFdtConfig` → `BuildVirtFdt`, keeping `prism_loader` completely decoupled from `prism_devices`.

---

## 5. Detailed Architecture

### Pillar 1: Unified `VirtioMmioDevice`, Multi-Queue `Virtqueue` & `VirtioBlkBackend`

#### 5.1 New Files & Migrated Files
- **New:** `src/devices/virtio_mmio.hpp`, `src/devices/virtio_mmio.cpp` (added to `prism_devices` in `CMakeLists.txt`).
- **Migrated in-place:** `src/devices/virtio_blk.hpp`, `src/devices/virtio_blk.cpp` — monolithic `VirtioBlk` is replaced by `VirtioBlkBackend final : public VirtioDeviceBackend` (plus a factory helper if desired, e.g., creating a `VirtioMmioDevice` wrapping `VirtioBlkBackend`). No legacy `VirtioBlk` transport implementation remains.

#### 5.2 Core Types (`src/devices/virtio_mmio.hpp`)

```cpp
struct VirtqueueConfig {
  uint32_t max_size = 256U;  // Maximum ring size advertised via QueueNumMax (must be > 0).
};

struct VirtqDesc {
  uint64_t addr = 0;
  uint32_t len = 0;
  uint16_t flags = 0;
  uint16_t next = 0;
};

struct VirtqChain {
  uint16_t head_idx = 0;
  std::vector<VirtqDesc> descs;  // Flattened leaf descriptors (indirect tables already expanded).
};
```

**`VirtioTransportAccess`** — Non-owning, lock-scoped facade passed into `VirtioDeviceBackend::OnQueueNotify` and `VirtioMmioDevice::WithLockedAccess` (valid ONLY while `VirtioMmioDevice::mu_` is held):
- `bool QueueReady(uint32_t queue_idx) const noexcept;`
- `uint32_t QueueSize(uint32_t queue_idx) const noexcept;`
- `bool PopAvail(uint32_t queue_idx, VirtqChain& out_chain);`
  - Atomically loads `avail->idx` with `memory_order_acquire`. If `last_avail_idx == avail_idx`, returns `false`.
  - Reads `avail->ring[last_avail_idx % queue_num]`, advances `last_avail_idx`, and expands the descriptor chain into `out_chain` (resolving `VIRTQ_DESC_F_INDIRECT` if set).
  - Returns `false` on malformed ring/DMA bounds or descriptor cycle; `out_chain.descs` is cleared on failure.
- `bool PushUsed(uint32_t queue_idx, uint16_t head_idx, uint32_t bytes_written);`
  - Writes `{id = head_idx, len = bytes_written}` into `used->ring[used_idx % queue_num]`, publishes `used->idx + 1` with `memory_order_release`, and notifies SMC code pages for the updated `used->idx` bytes.
- `void RaiseUsedIrq();` — sets `kIrqUsedRing` (`bit 0`) in `interrupt_status_` and asserts PLIC IRQ.
- `void NotifyConfigChange();` — increments `config_generation_`, sets `kIrqConfigChange` (`bit 1`) in `interrupt_status_`, and asserts PLIC IRQ.
- `bool DmaRead(uint64_t paddr, void* dst, size_t len) const;`
- `bool DmaWrite(uint64_t paddr, const void* src, size_t len);` — copies into guest DRAM and invokes `NotifyCodePages(paddr, len)` across every touched 4 KiB page.
- `uint8_t* DramHostPtr(uint64_t paddr, size_t len) const;` + `void NotifyCodePages(uint64_t paddr, size_t len) const;` — zero-copy fast path for `VirtioBlkBackend` direct disk-to-DRAM reads/writes.
- `uint64_t DriverFeatures() const noexcept;`

**`VirtioDeviceBackend`** — Pure virtual interface implemented by each VirtIO device:
- `virtual ~VirtioDeviceBackend() = default;`
- `virtual uint32_t DeviceId() const noexcept = 0;` (`0` = unpopulated slot per VirtIO 1.2 §4.2.2)
- `virtual uint64_t DeviceFeatures() const noexcept = 0;` (backend-specific bits; transport automatically ORs `VIRTIO_F_VERSION_1` (bit 32) and `VIRTIO_F_INDIRECT_DESC` (bit 28) unless explicitly masked)
- `virtual std::span<const VirtqueueConfig> QueueConfigs() const noexcept = 0;`
- `virtual uint64_t ReadConfig(uint64_t offset, uint8_t size) const = 0;`
- `virtual void WriteConfig(uint64_t offset, uint8_t size, uint64_t value) { (void)offset; (void)size; (void)value; }`
- `virtual void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) = 0;`
- `virtual void OnReset() {}`

**`VirtioMmioDevice final : public Device`**:
- Constructor: `VirtioMmioDevice(AddressSpace& bus, Plic& plic, uint32_t irq, std::unique_ptr<VirtioDeviceBackend> backend, std::function<void(uint64_t paddr)> on_code_page_write = {});`
- Implements `Read`, `Peek` (side-effect-free register/config read), `Write`, and `Reset()`.
- Async host entry point: `template <typename Fn> void WithLockedAccess(Fn&& fn);` — acquires `mu_`, builds `VirtioTransportAccess`, invokes `fn(access)` (for Phase 8/9/10 `IoEventLoop` RX push and config-change events).
- **Register semantics (VirtIO 1.2 §4.2.2):**
  - `0x000..0x0FC`: 32-bit aligned reads/writes (`MagicValue`, `Version=2`, `DeviceID`, `VendorID=0x554D4551`, `DeviceFeatures`/`Sel`, `DriverFeatures`/`Sel`, `QueueSel`, `QueueNumMax`, `QueueNum`, `QueueReady`, `QueueNotify`, `InterruptStatus`, `InterruptACK`, `Status`, `QueueDesc/Driver/Device Low/High`, `ConfigGeneration`).
  - `0x100..0xFFF`: 1/2/4/8-byte reads AND writes delegated to `backend_->ReadConfig(offset - 0x100, size)` / `backend_->WriteConfig(offset - 0x100, size, value)`.
  - Writing `0` to `Status` (or calling `Device::Reset()`) resets `status_`, feature selectors/driver features, `queue_sel_`, all `queues_[i]` (`num`, `ready`, `desc`, `driver`, `device`, `last_avail_idx`), `interrupt_status_`, `config_generation_`, calls `backend_->OnReset()`, and deasserts `plic_.SetIrq(irq_, false)`.
  - `VIRTQ_DESC_F_INDIRECT` (`flag = 4`) handling:
    - Allowed on a main-table descriptor when `(desc.flags & kDescFlagNext) == 0`, `desc.len > 0`, `(desc.len % 16) == 0`, and `entry_count <= kMaxIndirectDescriptors` (`1024`).
    - Walks the indirect table starting at index `0`, rejecting nested `kDescFlagIndirect` flags, out-of-range `next` indices, and cycles exceeding `entry_count`.
    - Flattens every visited indirect descriptor into `VirtqChain::descs`.

#### 5.3 In-Place `VirtioBlkBackend` Migration (`src/devices/virtio_blk.{hpp,cpp}`)
- Implements `VirtioDeviceBackend`:
  - `DeviceId()`: returns `kDeviceIdBlk` (`2`) if `HasImage()`, else `0`.
  - `DeviceFeatures()`: returns `VIRTIO_BLK_F_FLUSH` (`1ULL << 9`).
  - `QueueConfigs()`: single queue `{ .max_size = 16U }` (or `128U` — note `xv6-riscv` checks `max < NUM (8)` and writes `QueueNum = 8`, Linux uses `min(max_size, ...)`, so `128U` or `16U` both work; keeping `128U` improves Linux multi-request batching while staying 100% `xv6`-compatible; unit tests verifying `QueueNumMax` will be updated to match `VirtioBlkBackend::kQueueNumMax`).
  - `ReadConfig(offset, size)`: serves 64-bit `CapacitySectors()` across `offset 0..7` (identical slicing to existing code).
  - `OnQueueNotify(0, transport)`: loops `while (transport.PopAvail(0, chain))`, validates header (`>= 16B`, readable) + data descriptors + trailing writable status byte (`>= 1B`), executes `IN`/`OUT`/`FLUSH` via `transport.DramHostPtr` + `transport.NotifyCodePages` (or `DmaRead`/`DmaWrite`), calls `transport.PushUsed(0, chain.head_idx, bytes_written)`, and calls `transport.RaiseUsedIrq()` once if at least one chain was processed.
  - `AttachImage(path)` / `AttachMemoryImage(data)` / `HasImage()` / `CapacitySectors()`: kept on `VirtioBlkBackend` (synchronized safely; attach occurs at board setup or via `VirtioMmioDevice::WithLockedAccess` if ever mutated at runtime).

---

### Pillar 2: `IoEventLoop`, `HostConsole` Migration, Unified WFI & `GdbStub` Wakeup

#### 5.4 `IoEventLoop` (`src/machine/io_event_loop.{hpp,cpp}`)
Added to `prism_machine` in `CMakeLists.txt`. Encapsulates all `<poll.h>`, `<fcntl.h>`, `<unistd.h>` multiplexing inside `io_event_loop.cpp` (clean header hygiene).

**Public Interface:**
```cpp
using WatchId = uint64_t;
using TimerId = uint64_t;
inline constexpr WatchId kInvalidWatchId = 0ULL;
inline constexpr TimerId kInvalidTimerId = 0ULL;

enum class PollEvents : uint8_t {
  kNone = 0,
  kRead = 1U << 0,
  kWrite = 1U << 1,
  kError = 1U << 2,
  kHangUp = 1U << 3,
};
// Bitwise `|` / `&` operators provided.

using FdCallback = std::function<void(int fd, PollEvents revents)>;
using TimerCallback = std::function<void()>;

class IoEventLoop {
 public:
  static Result<std::unique_ptr<IoEventLoop>> Create();
  ~IoEventLoop();  // Calls Stop() and closes wake_pipe_.

  IoEventLoop(const IoEventLoop&) = delete;
  IoEventLoop& operator=(const IoEventLoop&) = delete;

  // Starts/stops the background POSIX `poll()` thread.
  Status Start();
  void Stop();
  bool IsRunning() const noexcept;

  // Thread-safe fd watch management (may be called from any thread or re-entrantly inside a callback).
  WatchId AddFd(int fd, PollEvents interest, FdCallback cb, bool oneshot = false);
  bool UpdateFd(WatchId id, PollEvents interest);  // Updates mask and re-arms a disarmed oneshot watch.
  void RemoveFd(WatchId id);                       // Synchronous barrier if called from non-I/O thread while id's callback is active.

  // Thread-safe timer management (used in Phase 9 for lwIP timeouts and testable now).
  TimerId AddTimer(std::chrono::milliseconds interval, bool repeating, TimerCallback cb);
  void RemoveTimer(TimerId id);

  // Returns true if at least one armed fd watch is currently registered.
  bool HasActiveFdWatches() const noexcept;

  // Deterministic single-step poll+dispatch for unit tests (only valid when !IsRunning()).
  size_t PollOnce(int timeout_ms);
};
```

**Key Concurrency & Safety Invariants:**
1. **Self-pipe (`wake_pipe_[2]`):** Created via `::pipe()` with `::fcntl(fd, F_SETFL, O_NONBLOCK)` and `::fcntl(fd, F_SETFD, FD_CLOEXEC)`. Writing a single byte wakes `::poll()` immediately whenever `AddFd`/`UpdateFd`/`RemoveFd`/`AddTimer`/`RemoveTimer`/`Stop` is called from another thread; `::poll()` drains all buffered bytes from `wake_pipe_[0]` on wake.
2. **Never invoke callbacks while holding `mu_`:** Under `mu_`, the loop snapshots ready `(id, fd, revents, cb)` entries, sets `active_callback_watch_id_ = id` (or `active_callback_timer_id_ = id`), and auto-disarms `oneshot` watches BEFORE releasing `mu_`. After invoking `cb`, it re-acquires `mu_`, clears `active_callback_*_id_`, and notifies `callback_done_cv_`.
3. **Synchronous, deadlock-free `RemoveFd` / `RemoveTimer`:**
   - Removes the entry from the table under `mu_` and wakes `poll()`.
   - If called from a thread OTHER than `io_thread_id_` while `active_callback_watch_id_ == id`, waits on `callback_done_cv_` until the in-flight callback finishes. This guarantees callers can immediately `::close(fd)` or destroy captured state right after `RemoveFd(id)` returns.
   - If called re-entrantly from `io_thread_id_` (inside its own callback), returns immediately without waiting.
4. **Poll timeout calculation:** Computes `timeout_ms` from the earliest armed timer deadline (or `-1` infinite wait when no timers exist, woken instantaneously by `wake_pipe_`).

#### 5.5 In-Place `HostConsole` Migration (`src/machine/host_console.{hpp,cpp}`)
- **Removed:** `ConsolePollResult`, `PollStdin(...)`, `PollWithExtraFd(...)` — completely deleted!
- **Retained:** `HostConsole::Session` (RAII raw TTY + `SIGINT` capture, preserving Phase 6 behavior verbatim; `ISIG` stays unchanged until Phase 8), `SigintReceived()`, `ResetRunState()`, `TriggerInterruptForTest()`, `TtyActive()`, `CanPollStdin()`, `ProcessInputBytes(...)`, and `WriteStdoutByte(...)`.
- **Added (event-loop integration):**
  - `void AttachToEventLoop(IoEventLoop& loop, std::function<void(uint8_t)> on_rx_byte, std::function<void()> on_exit_requested, std::function<void()> on_eof_notify = {});`
    - First checks `CanPollStdin() && stdin_fd_ >= 0 && ::fcntl(stdin_fd_, F_GETFD) != -1`. If `stdin_fd_` is already closed at startup (`EBADF`), immediately marks `stdin_eof_ = true` without registering an invalid watch (preserving startup closed-stdin WFI halt behavior).
    - Otherwise registers `stdin_fd_` (`PollEvents::kRead`) on `loop`.
    - When readable on the I/O thread, calls `ReadReadyStdin(...)`:
      - Feeds bytes through `ProcessInputBytes(...)` → `on_rx_byte` (`Uart16550::PushRxByte`).
      - On `Ctrl-A x`: invokes `on_exit_requested()` (`smp_->RequestStop(0)`).
      - On `EOF` (`read() == 0`) / `POLLERR` / `POLLNVAL`: sets `stdin_eof_ = true`, calls `loop.RemoveFd(watch_id_)` re-entrantly (so `HasActiveFdWatches()` drops immediately), and invokes `on_eof_notify()` (`smp_->NotifyWakeAll()`) so any hart already parked in WFI re-checks `has_external_wake_sources()` and halts cleanly without waiting for timeout.
  - `void DetachFromEventLoop();` — calls `loop_->RemoveFd(watch_id_)` safely before session teardown.
- **Note on `SIGINT` wakeup:** `HandleSigint` sets `g_os_sigint_received = 1`. To ensure a sleeping WFI hart wakes promptly on host `SIGINT` (even without waiting for a timer), `HostConsole` can also write 1 byte to a non-blocking async-signal-safe wakeup fd (or `SmpCoordinator`'s bounded `<= 10 ms` WFI wait checks `ShouldStop()` every slice — wait: checking `ShouldStop()` on a 10 ms cap already responds in `<= 10 ms`, which is imperceptible to humans and matches Phase 6's `10 ms`/`20 ms` WFI poll timeout without introducing signal-handler fd globals! Let's keep `HandleSigint` strictly minimal `g_os_sigint_received = 1` and keep WFI's max wait capped at `10 ms` when external wake sources exist).

#### 5.6 Unified Single/Multi-Hart `SmpCoordinator::HandleWfiIdle` & `GdbStub` One-Shot Watch
- **`SmpCoordinator` changes (`src/machine/smp_coordinator.{hpp,cpp}`):**
  - Remove `HandleWfiSingleHart` and `HandleWfiMultiHart`; replace with **one unified `HandleWfiIdle(HartContext& hart, bool has_external_wake_sources, const std::function<bool()>& extra_wake_check)`** (or store `has_external_wake_sources` callback and `gdb_wake_flag` atomic cleanly on `SmpCoordinator` / passed from `Machine`).
  - Remove `SmpCoordinator`'s direct dependency on `GdbStub*` and `HostConsole::PollStdin`/`PollWithExtraFd` (only needs `ShouldStop()` check via `HostConsole::SigintReceived()`).
  - **Wire `board_cfg.on_irq_wake` unconditionally in `Machine::Create`** (for BOTH `--smp 1` and `--smp N`!) to call `smp_->NotifyWakeAll()`, and make `SmpCoordinator::RequestStop` call `NotifyWakeAll()` unconditionally (not gated on `harts_.size() > 1U`).
  - **Unified `HandleWfiIdle` algorithm:**
    1. `board_.SyncHartIrqLines(hart.hart_id, hart.csrs)`. If `ShouldStop()` → return `{keep_running = false}`.
    2. If `(EffectiveMip() & Mie()) != 0` or `extra_wake_ready()` → clear `wfi_requested`, return `{keep_running = true}`.
    3. Compute `next_timer` via `ComputeNextTimerDeadline`. If already expired → sync IRQ lines, clear `wfi_requested`, return `{keep_running = true}`.
    4. Lock `wake_mu_`, publish `hart_next_timer_[hart.hart_id] = next_timer`, increment `sleeping_harts_`.
    5. Predicate `has_enabled_wake`: `ShouldStop() || extra_wake_ready() || MSIP || MTIP || MEIP || SEIP || (next_timer != max && mtime >= next_timer)`.
    6. If `!has_enabled_wake()`:
       - **All harts sleeping (`sleeping_harts_ == harts_.size()`):**
         - Compute `min_timer` across all harts.
         - `ext_sources = has_external_wake_sources()`.
         - If `min_timer == max && !ext_sources`:
           - Decrement `sleeping_harts_`, clear `hart_next_timer_`, unlock, log warning, `RequestStop(0)`, return `{keep_running = false}` (preserves exact headless no-timer WFI halt behavior).
         - Else if `clint.WallClockEnabled()`:
           - Wait `wait_us = (min_timer != max) ? ComputeWallWfiWaitUs(min_timer - cur, hz) : 10'000 us` via `wake_cv_.wait_for(lock, wait_us, has_enabled_wake)`.
         - Else (`!clint.WallClockEnabled()` — `xv6` / bare-metal):
           - If `min_timer != max`:
             - If `ext_sources`: wait up to `2 ms` via `wake_cv_.wait_for(lock, 2ms, has_enabled_wake)`. If still `!has_enabled_wake()` and `sleeping_harts_ == harts_.size()`, call `clint.AdvanceTo(min_timer)` and `wake_cv_.notify_all()`.
             - Else (`!ext_sources`, e.g., headless tests): immediately `clint.AdvanceTo(min_timer)` and `wake_cv_.notify_all()`.
           - Else (`min_timer == max && ext_sources`):
             - Wait up to `10 ms` via `wake_cv_.wait_for(lock, 10ms, has_enabled_wake)`.
       - **Sibling harts still active (`sleeping_harts_ < harts_.size()`):**
         - Wait up to `2 ms` via `wake_cv_.wait_for(lock, 2ms, has_enabled_wake)`.
    7. Decrement `sleeping_harts_`, reset `hart_next_timer_[hart.hart_id] = max`, unlock.
    8. `board_.SyncHartIrqLines(hart.hart_id, hart.csrs)`; if `(EffectiveMip() & Mie()) != 0` or `extra_wake_ready()` clear `wfi_requested`. Return `{keep_running = !ShouldStop()}`.
- **`GdbStub` integration in `Machine::RunHartLoop`:**
  - `Machine` owns an `std::atomic<bool> gdb_wake_requested_{false}` and `WatchId gdb_watch_id_ = kInvalidWatchId` + `int watched_gdb_fd_ = -1`.
  - Helper `SyncGdbWatch(bool running)`:
    - When `running == false` (entering `ServeUntilResume` or shutting down): if `gdb_watch_id_ != kInvalidWatchId`, call `io_loop_->RemoveFd(gdb_watch_id_)` (synchronous barrier guarantees `IoEventLoop` is not polling `gdb_fd` during `ServeUntilResume`), reset `gdb_watch_id_ = kInvalidWatchId`, `watched_gdb_fd_ = -1`.
    - When `running == true`: fetch `fd = gdb_stub_->PollFd()`. If `fd != watched_gdb_fd_`, remove old watch and add a **one-shot** `PollEvents::kRead` watch on `fd` whose callback sets `gdb_wake_requested_.store(true, release)` and calls `smp_->NotifyWakeAll()`. If `fd == watched_gdb_fd_` and previously fired, re-arm via `io_loop_->UpdateFd(gdb_watch_id_, PollEvents::kRead)`.
  - In `RunHartLoop`: when `gdb_wake_requested_.exchange(false, acq_rel)` is true (or `guest_insns >= next_gdb_poll_insns_`), Hart 0 calls `gdb_stub_->PollRunning()`. If it returns `true`, Hart 0 calls `SyncGdbWatch(false)` and enters `ServeUntilResume`; otherwise re-arms via `SyncGdbWatch(true)`.
  - **Result:** `Machine::RunHartLoop` has ZERO `stdin` polling code (`next_stdin_poll_insns_` deleted), `GdbStub` remains 100% single-threaded on Hart 0, and `--gdb` WFI `Ctrl-C`/late-attach wakes instantaneously!

---

### Pillar 3: `Device::Reset()`, 8-Slot VirtIO-MMIO Registry & Single-Source DTB

#### 5.7 `Device::Reset()` Contract (`src/devices/device.hpp`)
Add a virtual method to `Device`:
```cpp
// Restores the device to its power-on reset state (deasserting any latched IRQs)
// while preserving static wiring (PLIC reference, host backends/disk attachment,
// callbacks, and wall-clock mode configuration).
virtual void Reset() {}
```
Implement `Reset()` on every device:
- `Clint::Reset()`: zeroes `msip_`, sets `mtimecmp_` to `UINT64_MAX`, zeroes `mtime_` and refreshes `wall_clock_epoch_` if wall-clock mode is enabled.
- `Plic::Reset()`: zeroes priorities, level/pending/claimed/enable bitmaps, thresholds, and `context_pending_`.
- `Uart16550::Reset()`: clears `rx_fifo_`, zeroes `ier_`/`lcr_`/`mcr_`/`msr_`/`scr_`/`dll_`/`dlm_`, clears `fifo_enabled_`/`thre_ip_`, calls `plic_.SetIrq(irq_, false)`.
- `SifiveTest::Reset()`: no-op (stateless).
- `VirtioMmioDevice::Reset()`: locks `mu_`, resets all MMIO registers, all queues, `interrupt_status_`, `config_generation_`, invokes `backend_->OnReset()`, and calls `plic_.SetIrq(irq_, false)`.

Add `VirtBoard::ResetDevices()`: resets all peripherals in deterministic order (devices first → `plic_.Reset()` → `clint_.Reset()` so devices don't re-assert stale IRQs after PLIC reset).

#### 5.8 QEMU `virt` 8-Slot VirtIO-MMIO Map & Single-Source DTB (`virt_map.hpp`, `virt_board.{hpp,cpp}`, `boot_loader.{hpp,cpp}`, `fdt_builder.{hpp,cpp}`)

In `src/devices/virt_map.hpp`:
```cpp
// Standard QEMU `virt` 8-slot VirtIO-MMIO bus (`0x1000_1000..0x1000_8000`, PLIC IRQs 1..8).
// Slot 0 (`0x1000_1000`, IRQ 1) is permanently reserved for `VirtioBlk` (`xv6-riscv` compatibility).
inline constexpr uint32_t kVirtioSlotCount = 8U;
inline constexpr uint64_t kVirtioMmioBase = 0x1000'1000ULL;
inline constexpr uint64_t kVirtioMmioStride = 0x1000ULL;
inline constexpr uint32_t kVirtioIrqBase = 1U;
inline constexpr uint32_t kVirtioBlkSlot = 0U;

constexpr uint64_t VirtioSlotBase(uint32_t slot) noexcept {
  return kVirtioMmioBase + static_cast<uint64_t>(slot) * kVirtioMmioStride;
}
constexpr uint32_t VirtioSlotIrq(uint32_t slot) noexcept {
  return kVirtioIrqBase + slot;
}

// Header-only DTB/bus descriptor shared cleanly between `VirtBoard` and `prism_loader`
// without introducing a link dependency from `prism_loader` onto `prism_devices`.
struct VirtioMmioSlotDesc {
  uint32_t slot = 0U;
  uint64_t base = 0ULL;
  uint64_t size = kVirtioMmioStride;
  uint32_t irq = 0U;
};
```
(Retain `kVirtioBlkBase = VirtioSlotBase(kVirtioBlkSlot)`, `kVirtioBlkSize = kVirtioMmioStride`, `kVirtioBlkIrq = VirtioSlotIrq(kVirtioBlkSlot)` as aliases so existing constants remain clean and consistent.)

**`VirtBoard` changes (`src/machine/virt_board.{hpp,cpp}`):**
- Owns `std::array<std::unique_ptr<VirtioMmioDevice>, virt_map::kVirtioSlotCount> virtio_slots_;` plus non-owning `VirtioBlkBackend* virtio_blk_ = nullptr;` pointing to the backend installed in Slot `0`.
- Helper `Status AttachVirtioDevice(uint32_t slot, std::unique_ptr<VirtioDeviceBackend> backend)` creates the `VirtioMmioDevice` at `VirtioSlotBase(slot)` / `VirtioSlotIrq(slot)`, registers its MMIO aperture on `bus_`, and records it in `virtio_slots_[slot]`.
- At `VirtBoard::Create`:
  - Installs `VirtioBlkBackend` in Slot `0` (attaching `cfg.disk_path` when non-empty).
  - Builds `std::vector<virt_map::VirtioMmioSlotDesc> active_virtio_slots` by iterating `slot = 0..kVirtioSlotCount - 1` and including every populated slot whose `DeviceId() != 0`!
  - Passes `boot_req.virtio_mmio_slots = active_virtio_slots` into `LoadFirmwareBootImages(...)`.
- **`BootLoadRequest` & `VirtFdtConfig` & `BuildVirtFdt`:**
  - Replace `bool has_virtio_blk` with `std::vector<virt_map::VirtioMmioSlotDesc> virtio_mmio_slots;`!
  - `BuildVirtFdt` loops over `cfg.virtio_mmio_slots` and emits one `virtio_mmio@<base>` node per entry (`compatible = "virtio,mmio"`, `reg = {base, size}`, `interrupt-parent = kPlicPhandle`, `interrupts = irq`), validating that slots are non-overlapping and have valid non-zero `size`/`irq`.
  - When no disk is attached, `virtio_mmio_slots` is empty → emits 0 `virtio_mmio` nodes (exact parity with today). When a disk is attached, `virtio_mmio_slots` has Slot 0 → emits `virtio_mmio@10001000` with IRQ 1 (byte-for-byte identical DTB!).

---

## 6. Concurrency, Lock Hierarchy & Shutdown Order

### Strict Lock Hierarchy (Never Reversed)
1. `Device::mu_` (`VirtioMmioDevice::mu_`, `Uart16550::mu_`, `Clint::mu_`)
2. Leaf locks (never call back into devices or `IoEventLoop`):
   - `Plic::mu_` (note: `Plic::SetIrq` invokes `on_irq_wake_` **after** releasing `Plic::mu_`)
   - `HartContext::smc_mu` (via `SmpCoordinator::BroadcastCodePageWrite`)
   - `SmpCoordinator::wake_mu_` (via `NotifyWakeAll`)
3. `IoEventLoop::mu_` is **never held across any callback invocation** and is never acquired by `Plic` or `Clint`. A device callback running on a CPU thread (e.g., future `VirtioNet` TX notifying `IoEventLoop`) must either release `Device::mu_` before calling `IoEventLoop::UpdateFd/AddFd`, OR only write to `wake_pipe_` (wait-free).

### Deterministic `Machine::Run()` Startup & Teardown Order
1. `Machine::Run()` begins `console_session = console_->BeginSession()`.
2. `console_->AttachToEventLoop(*io_loop_, uart_rx_sink, stop_cb)`.
3. `io_loop_->Start()` launches the host I/O thread.
4. Worker hart threads (`1..N-1`) launch; Hart `0` runs `RunHartLoop` (managing its `GdbStub` one-shot watch around `ServeUntilResume`).
5. On exit:
   - `smp_->RequestStop(...)` wakes all harts.
   - Join all worker hart threads (`1..N-1`).
   - Remove any active GDB watch (`SyncGdbWatch(false)`).
   - `console_->DetachFromEventLoop()`.
   - `io_loop_->Stop()` joins the host I/O thread **before** `console_session` restores host termios and **before** `VirtBoard` / `harts_` can be destroyed.

**Destruction order in `Machine` (reverse of member declaration):**
`gdb_stub_` → `gdb_adapter_` → `io_loop_` → `smp_` → `harts_` → `board_` → `console_`.

---

## 7. Verification & Regression Strategy

### Unit Tests (`prism_unit_tests`)
1. **Migrate existing tests in-place** (no parallel legacy test copies):
   - `tests/unit/test_devices.cpp`: migrate all `VirtioBlk` tests to `VirtioMmioDevice` + `VirtioBlkBackend`.
   - `tests/unit/test_machine_components.cpp`: migrate `HostConsolePollWithExtraFdAndEofHandling` to test `HostConsole` attached to `IoEventLoop` using `PollOnce()`.
   - `tests/unit/test_fdt_boot.cpp`: migrate `has_virtio_blk` test cases to `virtio_mmio_slots`.
   - `tests/unit/test_machine_elf.cpp` *(design call settled after builder check)*: keep `ClosedStdinHaltsCleanlyOnWfi` subtest 1 (closing `STDIN_FILENO` before `Machine::Run()`) untouched; migrate subtest 2 from calling `::close(STDIN_FILENO)` on Hart 0 while `IoEventLoop` is concurrently blocked in `::poll(STDIN_FILENO, -1)` (POSIX-undefined cross-thread `close` during `poll`) to closing the pipe's **write end** (`CloseWriteEnd()`), which cleanly delivers `POLLHUP`/EOF to `IoEventLoop` and wakes WFI to halt.
2. **New Phase 7 unit tests:**
   - **VirtIO-MMIO Transport:** multi-queue (`QueueSel` 0 & 1 independently configured), `VIRTQ_DESC_F_INDIRECT` chain expansion + rejection of malformed/nested/cyclic indirect tables, async RX completion via `WithLockedAccess` (`PopAvail` → `DmaWrite` + SMC code-page hook → `PushUsed` → `RaiseUsedIrq`), `NotifyConfigChange` incrementing `ConfigGeneration` & asserting `kIrqConfigChange`, `Device::Reset()` resetting queues/status/IRQs.
   - **`IoEventLoop`:** `AddFd`/`UpdateFd`/`RemoveFd` (including oneshot auto-disarm + re-arm), `PollOnce` deterministic dispatch, repeating & one-shot timers, re-entrant `RemoveFd` from inside a callback, cross-thread synchronous `RemoveFd` barrier (verifying no callback runs after `RemoveFd` returns), `Start()`/`Stop()` clean shutdown under ASan.
   - **Unified WFI Wakeup:** single-hart (`--smp 1`) WFI woken instantaneously (< 50 ms) by an async background `Plic::SetIrq` / `Uart16550::PushRxByte` event via `on_irq_wake` without waiting for any timer.
   - **Device Reset & Multi-Slot DTB:** `Clint`/`Plic`/`Uart16550`/`VirtioMmioDevice` `Reset()` parity, `VirtBoard::ResetDevices()`, and `dtc`-validated FDT with 0, 1, and multiple (e.g., 3) VirtIO-MMIO slots.

### Full System & Cross-Platform Regression Gate
- `cmake --build --preset default` + `ctest --preset default` (Release)
- `cmake --build --preset debug` + `ctest --preset debug` (Debug invariants)
- `cmake --build --preset asan` + `ctest --preset asan` (ASan/UBSan — critical for new `IoEventLoop` thread teardown & VirtIO DMA!)
- `pytest tests/system/test_riscv_tests.py tests/system/test_gdb_stub.py tests/system/test_linux_boot.py tests/system/test_xv6_smp.py`
- `clang-format` check with zero diffs.

---

## 8. Left to the Builder

- Exact internal data structures inside `IoEventLoop` (e.g., `std::vector` vs `std::unordered_map` for small watch/timer tables).
- Helper methods on `VirtqChain` (e.g., whether to add convenience `ReadBytes`/`WriteBytes` cursor helpers now or keep raw `descs` + `DmaRead`/`DmaWrite` minimal until Phase 9/10).
- Whether `VirtBoard::VirtioSlot(uint32_t slot)` exposes `VirtioMmioDevice*` directly and whether `VirtBoard::VirtioBlk()` exposes `VirtioBlkBackend*`.
