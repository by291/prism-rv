# QEMU `virt` Platform Devices, VirtIO-MMIO v2, Async I/O & Networking

This document details the `prism-rv` virtual hardware memory map, platform MMIO peripherals, generic VirtIO-MMIO v2 transport, shared asynchronous I/O worker pool, per-device backends, and rootless user-mode networking.

---

## 1. QEMU `virt` Physical Memory Map & PLIC IRQ Table

All physical base addresses, aperture sizes, clock frequencies, and PLIC IRQ assignments are defined once in Layer 0 (`src/core/virt_map.hpp`, `namespace prism::virt_map`). Both `VirtBoard` (MMIO registration) and `BuildVirtFdt` (Devicetree generation via `VirtioMmioSlotDesc`) consume `virt_map` directly without coupling `prism_loader` to `prism_devices`.

### Platform Constants

| Constant | Value | Purpose |
|---|---|---|
| `kMaxHarts` | `8` | Maximum SMP harts (`<= AddressSpace::kMaxHartBits` = `31`) |
| `kDramBase` | `0x8000'0000` | Guest DRAM physical base (`ram_mb * 1 MiB`, default `128 MiB`, 4 KiB-aligned) |
| `kTimebaseHz` | `10,000,000` | 10 MHz CLINT `mtime` frequency (matches DTB `timebase-frequency`) |
| `kUartClockHz` | `3,686,400` | NS16550A clock advertised in DTB |
| `kPlicNumSources` | `95` | Implemented PLIC interrupt sources (`1..95`; IRQ `0` hardwired `0`) |

### Physical MMIO Map

| Peripheral | Base Address | Size | PLIC IRQ | Notes |
|---|---|---|---|---|
| `SifiveTest` | `0x0010_0000` | `4 KiB` | — | Poweroff / warm-reboot syscon |
| `GoldfishRtc` | `0x0010_1000` | `4 KiB` | `11` | `google,goldfish-rtc` UTC clock + alarm |
| `Clint` | `0x0200_0000` | `64 KiB` | Local `MSIP`/`MTIP` | Per-hart IPIs & 64-bit timer |
| `Plic` | `0x0C00_0000` | `6 MiB` | `MEIP`/`SEIP` | 95 sources, `2 * num_harts` contexts |
| `Uart16550` | `0x1000_0000` | `256 B` | `10` | NS16550A serial console |
| VirtIO-MMIO Slots `0..7` | `0x1000_1000..0x1000_8FFF` | `4 KiB` stride | `1..8` (`1 + slot`) | Modern v2 split-virtqueue bus |
| Main DRAM | `0x8000_0000` | Configurable | — | 4 KiB host-page-aligned buffer |

### 8-Slot VirtIO-MMIO Registry (`VirtBoard`)

| Slot | Base Address | PLIC IRQ | DeviceID | Backend & Mounting Policy |
|---|---|---|---|---|
| `0` | `0x1000_1000` | `1` | `2` (`0` if empty) | `VirtioBlkBackend` (always mapped for `xv6` `VIRTIO0`; emitted to DTB only when attached) |
| `1` | `0x1000_2000` | `2` | `4` | `VirtioRngBackend` (enabled by default) |
| `2` | `0x1000_3000` | `3` | `3` | `VirtioConsoleBackend` (`/dev/hvc0`; mounted unless `--console uart`) |
| `3` | `0x1000_4000` | `4` | `1` | `VirtioNetBackend` (mounted when `--net user` or `--hostfwd`) |
| `4..7` | `0x1000_5000..0x1000_8000` | `5..8` | `26` | Up to 4 `VirtioFsBackend` mounts (`--share <dir>[:<tag>][:ro|:rw]`) |

`VirtBoard::ResetDevices()` resets leaf devices first (`virtio_slots_[0..7]` → `rtc_` → `uart_` → `sifive_test_`) so they deassert their PLIC lines before `plic_.Reset()` and `clint_.Reset()`.

---

## 2. Platform MMIO Peripherals

### `Clint` (`src/devices/clint.{hpp,cpp}`)

- **Registers:** `msip[h]` at `+0x0000 + 4*h` (bit 0 only), `mtimecmp[h]` at `+0x4000 + 8*h` (resets to `UINT64_MAX`), and `mtime` at `+0xBFF8`. Supports 1/2/4/8-byte aligned/unaligned little-endian register slicing.
- **Dual timing modes:**
  - *Instruction-driven* (bare-metal / `xv6`): `AdvanceTicks` / `AdvanceTo` advance `mtime_`.
  - *Wall-clock* (OpenSBI / Linux, `10 MHz`): `Mtime()` returns `mtime_.load(acquire) + WallClockTicks()` using overflow-safe 64-bit arithmetic without `__int128`.
- **Lock-free hot getters & atomic reset:** `Mtime`, `Mtimecmp`, `MtipPending`, and `MsipPending` are lock-free `acquire` loads. `wall_clock_epoch_ns_` is immutable once configured; `Clint::Reset()` and guest `mtime` writes rebase wall-clock time via a single atomic `mtime_.store(target - WallClockTicks(), release)` — eliminating two-field torn reads and TSan races. `on_ipi_wake_(h)` is invoked strictly outside `Clint::mu_`.

### `Plic` (`src/devices/plic.{hpp,cpp}`)

- **Registers (`32-bit` aligned):** Priority (`+0x000000`), pending bitmap (`+0x001000`), per-context enable (`+0x002000 + ctx*0x80`), priority threshold (`+0x200000 + ctx*0x1000`), and claim/complete (`+0x200004 + ctx*0x1000`). Context `2*h` drives `MEIP` and `2*h + 1` drives `SEIP`.
- **Level-triggered gateway:** `SetIrq(irq, true)` sets `level_words_` and latches `pending_words_` iff unclaimed; `Claim` picks highest priority (`> threshold`, lowest ID tie-break), clears pending, and sets claimed; `Complete` (ignored if disabled for `ctx` per PLIC Spec §8) clears claimed and re-latches pending if `level_words_` remains asserted. `Peek()` returns the highest pending IRQ without mutating state.
- **Concurrency:** `Plic::mu_` is a leaf lock; `MeipPending`/`SeipPending` read lock-free atomic flags; `on_irq_wake_` fires strictly outside `Plic::mu_` on `false → true` transitions.

### `Uart16550` (`src/devices/uart16550.{hpp,cpp}`)

- Full NS16550A register set (`RBR`/`THR`/`DLL`, `IER`/`DLM`, `IIR`/`FCR`, `LCR`, `MCR`, `LSR`, `MSR`, `SCR`) supporting Linux `serial8250` loopback autoconfig (`MCR.LOOP` → `MSR`) and `xv6` `THRE` semantics (`THR` write and `IER.TX_ENABLE` `0 → 1` latch `thre_ip_`; `IIR` read clears `thre_ip_` only when `THRE` is the reported cause; `Peek()` is side-effect-free).
- **Host OOM cap:** `rx_fifo_` is hard-capped at `kMaxRxFifoBytes = 4096` in both `PushRxByte()` and `MCR.LOOP` loopback paths. `tx_callback_` runs outside `Uart16550::mu_`; lock order is `Uart16550::mu_ → Plic::mu_`.

### `GoldfishRtc` (`src/devices/goldfish_rtc.{hpp,cpp}`)

- 32-bit registers: `TIME_LOW` (`0x00`, latches upper 32 bits into `time_high_latch_` on `Read`, side-effect-free on `Peek()`), `TIME_HIGH` (`0x04`), `ALARM_LOW` (`0x08`, arms alarm), `ALARM_HIGH` (`0x0C`, sets high bits without arming), `IRQ_ENABLED` (`0x10`), `CLEAR_ALARM` (`0x14`), `ALARM_STATUS` (`0x18`), `CLEAR_INTERRUPT` (`0x1C`).
- **Overflow-safe & race-free alarms:** Clamps timer delays to `kMaxTimerDelayMs = 24h` (preventing `UINT64_MAX` `steady_clock` overflow and auto-rearming until target UTC time is reached). All `IoEventLoop` schedule/cancel callbacks run strictly outside `GoldfishRtc::mu_` (lock order `GoldfishRtc::mu_ → Plic::mu_`), guarded by `alarm_generation_` and a `pending_timer_ops_` / `timer_op_cv_` drain barrier waited on by `SetAlarmScheduler({}, {})` and `~GoldfishRtc()`.

### `SifiveTest` (`src/devices/sifive_test.{hpp,cpp}`)

- Reads return `0`. Offset `0` writes dispatch `0x5555` (`kFinisherPass` → `on_poweroff(0)`), `0x7777` (`kFinisherReset` → `on_reset()`), and `(code << 16) | 0x3333` (`kFinisherFail` → `on_poweroff(code ? code : 1)`).

---

## 3. Generic `VirtioMmioDevice` v2 Transport & `VirtqChain`

`VirtioMmioDevice` (`src/devices/virtio_mmio.{hpp,cpp}`) implements VirtIO 1.2 §4.2 modern MMIO transport shared by all five VirtIO backends:

- **Identity & features:** `MagicValue = 0x74726976`, `Version = 2`, `VendorID = 0x554D4551`; automatically advertises `VIRTIO_F_VERSION_1` (bit 32) and `VIRTIO_F_INDIRECT_DESC` (bit 28) on top of `backend_->DeviceFeatures()`. Enforces VirtIO 1.2 §2.6 power-of-two `QueueNum` (`<= 32768` and `<= max_size`).
- **Split virtqueues & indirect descriptors:** Loads `avail->idx` with `acquire` and publishes `used->idx` with `release` (`std::atomic_ref<uint16_t>` with unaligned fallback). Validates all ring/descriptor address additions with `CheckedAddU64` against 64-bit wraparound. Expands `VIRTQ_DESC_F_INDIRECT` tables (up to `kMaxIndirectDescriptors = 1024`, rejecting non-multiple-of-16 lengths, nested indirect flags, out-of-range indices, and cycles) into a flat `VirtqChain`.
- **Bounded `VirtqChain` scatter/gather helpers:**
  - `Partition(max_readable, max_writable, out)`: enforces VirtIO 1.2 §2.7.5 readable-before-writable order, rejects readable totals `> max_readable`, and saturates `out.total_writable` at `max_writable`.
  - `SumBytes`, `TotalWritableBytes`, `GatherReadable` (two-pass bounded copy), `StreamReadable` (4 KiB stack-chunk streaming, zero heap allocation), `ScatterWritable`, `ScatterWritableSpans`, and static `ScatterToDescs`.
- **DMA SMC coherence:** `DmaWriteLocked`, `PushUsedLocked`, and explicit `NotifyCodePages` (on zero-copy `DramHostPtr` paths) inspect every touched 4 KiB page and invoke `on_code_page_write_(page)` whenever `bus_.IsCodePage(page)` is true.
- **Lock hierarchy:** `VirtioMmioDevice::mu_` serializes MMIO access, `Reset()`, and `WithLockedAccess()`. Strictly ordered before leaf locks (`Plic::mu_`, `HartContext::smc_mu`, `AsyncIoPool::mu_`, `VirtioAsyncDispatcher::mu_`, `VirtioBlkBackend::flush_mu_`, `UserNetBackend::tx_mu_ → IoEventLoop::task_mu_`). Blocking host syscalls never run under `VirtioMmioDevice::mu_`.
- **Two-phase `ResetAndDrain` gate (VirtIO 1.2 §4.2.2.1):**
  1. Under `mu_`: waits on `reset_cv_` if another reset is active, sets `resetting_ = true`, runs `ResetLocked()` (clears registers/queues, calls non-blocking `backend_->OnReset()`, lowers IRQ).
  2. **Releases `mu_`** and calls `backend_->DrainAsync()`, then re-acquires `mu_`, sets `resetting_ = false`, and broadcasts `reset_cv_`.
  - While `resetting_ == true`, guest `Read(kRegStatus)` returns `1` (so drivers polling `Status == 0` wait cleanly) and non-reset writes are ignored, while `WithLockedAccess()` stays open so in-flight async workers observe the incremented `reset_gen_` and exit without deadlock.

---

## 4. `AsyncIoPool` & Shared `VirtioAsyncDispatcher`

### `AsyncIoPool` (`src/devices/async_io_pool.{hpp,cpp}`)

Shared bounded worker pool (`clamp(hardware_concurrency, 2, 4)` workers, `kDefaultMaxQueueDepth = 2048`, strict FIFO `std::deque` order) backing `VirtioBlkBackend` and `VirtioFsBackend`:

- **Two-step reservation backpressure:** Callers invoke non-blocking `TryReserve()` *before* `PopAvail`. If full or stopping, `TryReserve()` sets `had_backpressure_ = true` and returns `false` without consuming guest descriptors. Otherwise `SubmitReserved(task)` cannot fail, and `CancelReservation()` releases unused reservations.
- **Cross-device capacity watchers:** `RegisterCapacityWatcher(cb)` / `UnregisterCapacityWatcher(id)` invoke registered backends strictly on worker threads (never inline on the caller) whenever capacity frees after backpressure, preventing starvation when a sibling device saturates the pool. `UnregisterCapacityWatcher` blocks until all active watcher invocations finish.
- **Deadlock-free `Shutdown()`:** Workers exit only when `stopping_ && queue_.empty() && !capacity_notify_pending_ && reserved_ == 0U`, preventing a concurrent pre-`Shutdown()` reservation from submitting into a dead pool.
- **WFI wake tracking:** `HasInFlight()` monitors `active_tasks_`; when `active_tasks_` drops `1 → 0`, `on_idle_wake_()` fires outside `mu_` so headless WFI harts re-evaluate idle conditions.

### `VirtioAsyncDispatcher` (`src/devices/virtio_async_dispatcher.{hpp,cpp}`)

Non-template asynchronous queue dispatcher (`kMaxQueues = 4`) shared by `VirtioBlkBackend` (1 queue) and `VirtioFsBackend` (2 queues):

- **Lock order:** Strict `VirtioMmioDevice::mu_ → VirtioAsyncDispatcher::mu_` (never nested with backend leaf locks such as `VirtioBlkBackend::flush_mu_`).
- **`DrainQueue` & `CompleteOnTransport`:** Loops `TryReserve` → `PopAvail` → `prepare_fn`, completing inline errors immediately or submitting async jobs wrapped in RAII `InFlightGuard` (moving `worker_task` into a local declared *after* `InFlightGuard` so task captures destroy strictly before `in_flight_` drops to zero). Pre-reset queued jobs abort early when `reset_gen_ != gen`; `CompleteOnTransport` re-checks `reset_gen_` under `VirtioMmioDevice::mu_` before writeback, raises IRQ only when `PushUsed` succeeds, and re-drains queues armed with `pending_redrain_`.
- **Destruction invariant:** Owning backends declare `VirtioAsyncDispatcher dispatcher_` as their **last** data member and explicitly call `dispatcher_.Detach(on_drained)` at the top of their destructor before closing backing fds or tearing down sub-objects.

---

## 5. VirtIO Block, RNG, Console & Networking Backends

### `VirtioBlkBackend` (`src/devices/virtio_blk.{hpp,cpp}`)

- Slot `0` (IRQ `1`, DeviceID `2`, `VIRTIO_BLK_F_FLUSH`, 1 queue `max_size = 128`). Uses stateless POSIX `pread`/`pwrite`/`fsync` on `O_RDWR | O_CLOEXEC` fds (or `std::shared_mutex`-guarded `mem_image_` for tests).
- Enforces `kMaxRequestBytes = 4 MiB` via `VirtqChain::SumBytes` on both sync (zero-copy `DramHostPtr` + `NotifyCodePages`) and async paths (`thread_local` read scratch capped at `4 MiB`, `WriteSlice` direct writes).
- **`VIRTIO_BLK_T_FLUSH` write-sequence barrier:** Under leaf lock `flush_mu_` (`VirtioMmioDevice::mu_ → flush_mu_`), each `kReqOut` allocates `write_seq = ++next_write_seq_` in `active_write_seqs_`, while `kReqFlush` captures `barrier_seq = next_write_seq_`. `kReqOut` removes its sequence via RAII `WriteSeqGuard` and notifies `flush_cv_` immediately after `WriteDisk()`. `kReqFlush` waits until `dispatcher_.ResetGen() != job.gen` or no `seq <= barrier_seq` remains (deadlock-free via FIFO `AsyncIoPool`), then executes `fsync`. `OnReset()` calls `dispatcher_.BeginReset()` then locks `flush_mu_` around `flush_cv_.notify_all()` so waiting flush workers never miss a reset wakeup.

### `VirtioRngBackend` (`src/devices/virtio_rng.{hpp,cpp}`)

- Slot `1` (IRQ `2`, DeviceID `4`, 1 queue `max_size = 64`). Synchronously fills writable descriptors via `DramHostPtr` + `FillHostEntropy` (`arc4random_buf` on macOS/BSD, `getrandom`/`/dev/urandom` on Linux) + `NotifyCodePages`.

### `VirtioConsoleBackend` (`src/devices/virtio_console.{hpp,cpp}`)

- Slot `2` (IRQ `3`, DeviceID `3`, `/dev/hvc0`, `VIRTIO_CONSOLE_F_SIZE`, RX queue `0` + TX queue `1`, `max_size = 64`, 4-byte `cols`/`rows` config defaulting to `80x24`).
- `ProcessTx` streams readable descriptors via `chain.StreamReadable` capped at `kMaxTxBytesPerChain = 64 KiB` (zero heap allocation).
- `DrainRx` bounds `rx_buffer_` at `kMaxRxBufferBytes = 4096`, stages bytes on the stack, scatters via `chain.ScatterWritable`, and pops strictly `written` bytes to preserve rollback on partial/failed DMA.
- `SetSize(cols, rows, &access)` updates config and calls `NotifyConfigChange()` on host `SIGWINCH`.

### `VirtioNetBackend` & Rootless `libslirp` `UserNetBackend` (`src/devices/virtio_net.{hpp,cpp}`, `src/net/`)

- **`VirtioNetBackend`:** Slot `3` (IRQ `4`, DeviceID `1`, `VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS`, fixed 12-byte `virtio_net_hdr_v1`, RX queue `0` + TX queue `1`, `max_size = 256`, Ethernet frame bounds `14..1522` B). Uses `ScatterWritableSpans` on RX with bounded `rx_pending_` (`128` frames, tail-drop) and `GatherReadable` on TX. `OnReset()` clears only `rx_pending_` (never resets `UserNetBackend` while `IoEventLoop` is running).
- **`UserNetBackend` (`libslirp` + `IoEventLoop`):**
  - Confines `<libslirp.h>` / `<glib.h>` to `user_net_backend.cpp` behind pImpl; zero global state (multiple independent instances supported); ignores `SIGPIPE` once via `std::call_once`.
  - Virtual IPv4 NAT subnet `10.0.2.0/24`: Guest `10.0.2.15` (built-in DHCPv4), Gateway `10.0.2.2` (host loopback alias), DNS `10.0.2.3:53` (forwards to host resolver).
  - **100% event-driven on `IoEventLoop`:** All `libslirp` calls run strictly on the single I/O loop thread. `SyncSlirpPollState()` reconciles `slirp_pollfds_fill_socket()` onto `IoEventLoop` watches and arms a one-shot timer only when `timeout_ms != UINT32_MAX`. `OnUnregisterPollSocket` removes the `libuv` watch synchronously before `libslirp` closes the fd.
  - **Non-blocking TX & safe detach:** `SendFrame()` queues under `tx_mu_` (cap `256` frames) and posts a token-guarded drain task (`VirtioMmioDevice::mu_ → tx_mu_ → IoEventLoop::task_mu_`). `DetachFromEventLoop()` invalidates the token and runs a synchronous `RunOnLoopSync` barrier before `slirp_cleanup()`.
  - **`--hostfwd` & warm reboot:** Supports repeatable `--hostfwd tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>` (including ephemeral `host_port = 0`, queried via `BoundHostFwdPorts()`). `UserNetBackend::Reset()` (called during warm reboot while `IoEventLoop` is stopped) recreates `Slirp*` and re-binds every rule on its exact pinned host port.
