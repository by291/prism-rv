# Async VirtIO-blk and VirtIO-fs I/O Worker Pool Design

**Date:** 2026-12-08  
**Target:** `prism-rv` RV64GC+ Multi-Hart JIT Full-System Emulator (`main` branch)  
**Scope:** Shared bounded multi-worker `AsyncIoPool` backing `VirtioBlkBackend` and `VirtioFsBackend`, thread-safe concurrent `FuseServer`, POSIX `pread`/`pwrite`/`fsync` block I/O with `VIRTIO_BLK_T_FLUSH` write barriers, and deadlock-free two-phase `VirtioMmioDevice` reset/drain. (Multi-drive, read-only/COW overlays, and VM snapshots are explicitly out of scope for this batch.)

---

## 1. Intent & Why

Today both `VirtioBlkBackend` (`src/devices/virtio_blk.cpp`) and `VirtioFsBackend` (`src/devices/virtio_fs.cpp`) execute host disk and filesystem syscalls synchronously inside `VirtioDeviceBackend::OnQueueNotify` on the notifying vCPU hart thread while holding `VirtioMmioDevice::mu_`:

1. **vCPU Stalling:** Any blocking host disk read, `fsync`, or FUSE syscall stalls the notifying vCPU hart completely—and blocks sibling harts touching that device's MMIO registers (e.g., `InterruptAck` or `QueueNotify`).
2. **Serialized I/O:** `VirtioBlkBackend` uses a single stateful `std::fstream` (requiring a single seek cursor and flushing on every write), and `FuseServer` has no internal synchronization, preventing concurrent `pread`/`pwrite`/`fsync` requests submitted by Linux `blk-mq` or `virtiofs.ko` under `--smp > 1`.
3. **QEMU Parity:** Moving host I/O off the vCPU thread onto a bounded worker pool closes the main remaining I/O concurrency gap vs. QEMU's `virtio-blk` thread pool and `virtiofsd`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Shared bounded `AsyncIoPool` (`src/devices/async_io_pool.{hpp,cpp}`):**
  - Fixed worker thread pool owned by `VirtBoard` (default `std::clamp(hardware_concurrency, 2, 4)` workers, configurable for tests) with a bounded FIFO queue (`kDefaultMaxQueueDepth = 2048`), two-step reservation (`TryReserve()` + `SubmitReserved()`), and atomic in-flight tracking (`HasInFlight()` + idle-drain wake callback).
  - Clean, idempotent `Shutdown()` that drains pending tasks and joins all worker threads without leaking in-flight counters.
- **Concurrent async `VirtioBlkBackend` (`src/devices/virtio_blk.{hpp,cpp}`):**
  - Replace `std::fstream` with POSIX `int fd_` using stateless `::pread`, `::pwrite`, and `::fsync` (looping on `EINTR` / short reads & writes); protect in-memory test images (`mem_image_`) with `std::shared_mutex`.
  - Remove redundant per-write `FlushDisk()`; execute `::fsync(fd_)` on `VIRTIO_BLK_T_FLUSH` (`kReqFlush`) **after** a worker-side write-sequence barrier guarantees all earlier submitted `kReqOut` writes have completed `::pwrite`.
  - Run `kReqIn` reads into a `thread_local` scratch buffer outside `VirtioMmioDevice::mu_`, then scatter-write into guest DRAM via `DmaWrite` + `PushUsed` + `RaiseUsedIrq` inside `WithLockedAccess` only if `reset_gen_` still matches.
  - When `TryReserve()` returns `false` (bounded queue saturated), stop popping `avail` chains (never run blocking I/O or flush barriers inline under `mu_`) and automatically re-drain `avail` inside `WithLockedAccess` as workers complete.
- **Concurrent async `VirtioFsBackend` + thread-safe `FuseServer` (`src/devices/virtio_fs.{hpp,cpp}`, `src/fs/fuse_server.{hpp,cpp}`):**
  - Make `FuseServer` internally thread-safe using `mutable std::mutex state_mu_` for inode/handle tables plus RAII `std::shared_ptr<OwnedFd>` file/dir handles so `HandleRead`, `HandleWrite`, and `HandleFsync` release `state_mu_` before invoking blocking `::pread`/`::pwrite`/`::fsync`—enabling true concurrent file I/O even on a single `--share` mount without fd-close races against `FUSE_RELEASE`. (Preserves existing `FuseServer` behavior of not gating `READ`/`WRITE`/`FSYNC` on `initialized_`.)
  - Offload popped `VirtioFsBackend` chains (`kQueueHiprio` and `kQueueRequest`) to `AsyncIoPool` via `TryReserve()` / `SubmitReserved()` (with re-drain-on-completion backpressure), using a `thread_local` response buffer and completing via `WithLockedAccess` guarded by `reset_gen_`.
- **Deadlock-free, VirtIO 1.2 §4.2.2.1-compliant two-phase `VirtioMmioDevice` reset & `Machine` teardown (`src/devices/virtio_mmio.{hpp,cpp}`, `src/machine/virt_board.{hpp,cpp}`, `src/machine/machine.{hpp,cpp}`):**
  - Guard two-phase reset (`Reset()`, `Write(kRegStatus, 0)`, `~VirtioMmioDevice()`) with a `resetting_` + `reset_cv_` gate: under `mu_`, wait if another reset is already running, set `resetting_ = true`, run `ResetLocked()` (bumping `reset_gen_` via `OnReset()`), **unlock `mu_`**, call `backend_->DrainAsync()`, then re-acquire `mu_` to clear `resetting_ = false` and notify `reset_cv_`. While `resetting_ == true`, `Read(kRegStatus)` returns non-zero (`1`) and non-reset guest MMIO writes are ignored (so SMP drivers wait cleanly for `Status == 0` per VirtIO 1.2 §4.2.2.1 without racing `DrainAsync()`), while `WithLockedAccess` remains unblocked so stale workers abort immediately.
  - Wire `VirtBoard::HasInFlightAsyncIo()` into `Machine`'s `has_external_wake_sources` (plus idle-drain wake callback) so headless guests entering `WFI` while waiting for an async disk/fs IRQ never halt prematurely.
  - Wire `VirtBoard::DrainAsyncIo()` into `Machine::Run()`'s exit cleanup (`detach_io_and_stop`) so in-flight writes finish cleanly before `Run()` returns, and call `VirtBoard::ShutdownAsyncIo()` at the top of `~Machine()` before `smp_`, `harts_`, and `shared_tb_store_` are destroyed (eliminating any UAF on `on_dma_code_page_write` / `on_irq_wake` callbacks).
- **Backward-compatible synchronous default for standalone unit tests:**
  - When no `AsyncIoPool*` / `VirtioMmioDevice*` is attached (`AttachAsyncIo` not called), both `VirtioBlkBackend` and `VirtioFsBackend` execute synchronously inline inside `OnQueueNotify`, preserving determinism for existing unit tests. `VirtBoard::Create` automatically attaches the shared `AsyncIoPool` to `VirtioBlkBackend` and all `VirtioFsBackend` slots.

### Non-Goals
- Multi-drive (`--drive` repeatable), read-only block images, qcow2/COW overlays, or expanding `virt_map::kVirtioSlotCount` beyond 8.
- VM snapshot / save-restore.
- `virtio-fs` DAX windows (`FUSE_SETUPMAPPING`) or `num_request_queues > 1`.
- OS-specific `io_uring` or POSIX `aio_*` backends.

### Anti-Goals
- Never hold `VirtioMmioDevice::mu_` across any blocking host syscall (`pread`, `pwrite`, `fsync`, `openat`, etc.) or across `DrainAsync()` (which would deadlock with workers acquiring `WithLockedAccess`).
- Never drop or corrupt a VirtIO descriptor chain when the bounded queue is full (leave unpopped chains in `avail` via `TryReserve()` backpressure and re-drain on worker completion—never run blocking I/O inline under `mu_`).
- Never regress single-hart Linux boot / `e2fsck` / `xv6` reliability or leak worker threads under ASan+UBSan.

---

## 3. Approaches Considered

### Approach 1: Shared Bounded `AsyncIoPool` (Multi-Worker) + Concurrent `FuseServer` (**Selected**)
- One shared `AsyncIoPool` (2–4 workers) on `VirtBoard` serves `VirtioBlkBackend` and all `VirtioFsBackend` instances.
- `VirtioBlkBackend` uses POSIX `pread`/`pwrite`/`fsync` with a lightweight FIFO write-sequence barrier for `VIRTIO_BLK_T_FLUSH`.
- `FuseServer` protects metadata with `state_mu_` and wraps open fds in `std::shared_ptr<OwnedFd>`, releasing `state_mu_` around `pread`/`pwrite`/`fsync`.
- **Pros:** True intra-device parallelism for both `virtio-blk` and `virtio-fs` under SMP, bounded thread count regardless of number of `--share` mounts, zero deadlock risk on reset/shutdown, and clean fallback to sync mode for unit tests.

### Approach 2: Per-Device Serial Worker Thread
- Each `VirtioBlkBackend` and each `VirtioFsBackend` owns one dedicated thread processing requests strictly FIFO.
- **Rejected:** Serializes all requests within a single disk or `--share` mount (limiting SMP throughput), spawns up to 5 permanent threads even when idle, and still requires the exact same two-phase reset/drain machinery on `VirtioMmioDevice`.

### Approach 3: Native Platform Async I/O (`io_uring` / macOS `aio_*`)
- **Rejected:** macOS `aio_*` has tiny concurrency limits and cannot execute FUSE metadata syscalls (`openat`/`stat`/`readdir`), forcing dual platform implementations with little gain over POSIX `pread`/`pwrite` workers.

---

## 4. Detailed Architecture & Contracts

### 4.1 `AsyncIoPool` (`src/devices/async_io_pool.{hpp,cpp}`, in `prism_devices`)
```cpp
class AsyncIoPool {
 public:
  static constexpr size_t kDefaultMaxQueueDepth = 2048U;

  // Resolves default worker count: `std::clamp<size_t>(hardware_concurrency(), 2, 4)`.
  static size_t DefaultWorkerCount() noexcept;

  explicit AsyncIoPool(size_t num_workers = DefaultWorkerCount(),
                       size_t max_queue_depth = kDefaultMaxQueueDepth,
                       std::function<void()> on_idle_wake = {});
  ~AsyncIoPool();

  AsyncIoPool(const AsyncIoPool&) = delete;
  AsyncIoPool& operator=(const AsyncIoPool&) = delete;

  // Non-blocking capacity reservation called BEFORE popping a guest `avail`
  // descriptor chain. Returns `false` if shutting down or queued + reserved
  // slots are at `max_queue_depth_`. Increments `active_tasks_`.
  bool TryReserve() noexcept;

  // Releases a reservation obtained from `TryReserve()` if the caller decides
  // not to submit a task (e.g., `PopAvail` returned false or chain was invalid).
  void CancelReservation() noexcept;

  // Enqueues `task` into a slot previously acquired via `TryReserve()` (cannot
  // fail and never blocks). Workers execute tasks strictly in FIFO pop order.
  void SubmitReserved(std::function<void()> task);

  // Convenience wrapper (`TryReserve` + `SubmitReserved`) for standalone callers.
  bool TrySubmit(std::function<void()> task);

  // Returns `true` iff any reserved, queued, or currently executing task exists
  // (used by `Machine`'s WFI idle check so headless guests waiting on async I/O
  // never halt prematurely).
  bool HasInFlight() const noexcept;

  // Marks pool stopping, drains all already-queued tasks, and joins workers.
  // Safe to call multiple times.
  void Shutdown();

  size_t WorkerCount() const noexcept;
};
```
- `active_tasks_` counts all reserved + queued + executing tasks; whenever `active_tasks_` transitions `1 -> 0` (either on task completion or `CancelReservation()`), if `on_idle_wake_` is set, it invokes `on_idle_wake_()` outside `mu_` so a hart parked in `WFI` wakes and re-checks halt conditions even if the last task was cancelled by reset without raising an IRQ.
- Workers pull tasks strictly in FIFO order (`std::deque<std::function<void()>>`). This FIFO pop invariant is relied upon by `VirtioBlkBackend`'s `FLUSH` barrier: by the time any worker pops a `FLUSH(barrier_seq)` job, every `kReqOut` submitted prior to that `FLUSH` has already been popped by another worker (or already completed), preventing pool-starvation deadlocks.

### 4.2 Two-Phase Reset & Drain Gate (`src/devices/virtio_mmio.{hpp,cpp}`)
- Add `virtual void DrainAsync() {}` to `VirtioDeviceBackend` alongside existing `virtual void OnReset() {}`:
  - `OnReset()` runs **under `VirtioMmioDevice::mu_`** inside `ResetLocked()` and must be non-blocking (bumps `reset_gen_`, sets `needs_server_reset_`, wakes waiting barriers).
  - `DrainAsync()` runs **after releasing `VirtioMmioDevice::mu_`** and blocks until all in-flight worker tasks for this backend have completed and exited (and for `VirtioFsBackend`, executes deferred `FuseServer::Reset()` once `in_flight_ == 0`).
- **Transport-level reset gate (`resetting_` + `reset_cv_` on `VirtioMmioDevice`):**
  - Helper `ResetAndDrain(std::unique_lock<std::mutex>& lock)` used uniformly by `VirtioMmioDevice::Reset()`, `Write(kRegStatus, 0)`, and `~VirtioMmioDevice()`:
    1. While `resetting_` is `true`, wait on `reset_cv_` (serializes concurrent resets cleanly).
    2. Set `resetting_ = true` and call `ResetLocked()` (clears queues/registers/PLIC IRQ and invokes `backend_->OnReset()`).
    3. `lock.unlock();`
    4. `if (backend_ != nullptr) { backend_->DrainAsync(); }`
    5. `lock.lock(); resetting_ = false; reset_cv_.notify_all();`
  - While `resetting_ == true`:
    - `ReadLocked(kRegStatus)` returns `1U` (non-zero) so SMP drivers polling `Status == 0` per VirtIO 1.2 §4.2.2.1 wait until `DrainAsync()` has fully finished before re-initializing the device.
    - Guest MMIO writes other than `kRegStatus == 0` are ignored cleanly so no new queues or `QueueNotify` submissions can race with `DrainAsync()`.
    - `WithLockedAccess` does **not** wait on `resetting_`: stale workers acquire `mu_`, observe `gen != reset_gen_`, abort without mutating state, decrement `in_flight_`, and immediately unblock `DrainAsync()`.
- Lock hierarchy remains strictly acyclic:
  - `VirtioMmioDevice::mu_` -> leaf locks (`Plic::mu_`, `on_code_page_write_`, `AsyncIoPool::mu_`, `VirtioBlkBackend::async_mu_` / `VirtioFsBackend::async_mu_`).
  - Never acquire `VirtioMmioDevice::mu_` while holding `async_mu_`, `FuseServer::state_mu_`, or `AsyncIoPool::mu_`.

### 4.3 Async `VirtioBlkBackend` (`src/devices/virtio_blk.{hpp,cpp}`)
- **Storage layer:**
  - Replace `std::fstream file_stream_` with `int fd_ = -1` (opened via `::open(path.c_str(), O_RDWR | O_CLOEXEC)` and sized via `::fstat`/`::lseek`). `~VirtioBlkBackend()` drains async work (if any) and closes `fd_`.
  - `AttachImage` / `AttachMemoryImage` close any prior `fd_` cleanly. `HasImage()` returns `!mem_image_.empty() || fd_ >= 0`.
  - `ReadDisk` / `WriteDisk` use `::pread` / `::pwrite` loops (retrying `EINTR`, failing on `0` / `< 0` short I/O) for `fd_ >= 0`, and `std::shared_lock` / `std::unique_lock` over `mem_mu_` for `mem_image_`.
  - `FlushDisk` calls `::fsync(fd_)` (retrying `EINTR`) when `fd_ >= 0`; no-op for `mem_image_`. Per-write `FlushDisk()` is removed (durability is enforced explicitly on `kReqFlush`).
- **Async attachment & backpressure:**
  - `void AttachAsyncIo(AsyncIoPool* pool, VirtioMmioDevice* transport) noexcept;`
  - When `pool == nullptr || transport == nullptr`: `OnQueueNotify` executes synchronously via the existing `ProcessChain` path (identical behavior for standalone unit tests).
  - When attached: `OnQueueNotify(0, transport)` loops:
    1. Call `if (!pool_->TryReserve()) { pending_redrain_ = true; break; }` **before** calling `transport.PopAvail(0, chain)` (so unpopped chains stay intact in the guest `avail` ring if the bounded pool is full—zero blocking I/O or flush barriers ever run under `mu_`).
    2. Call `if (!transport.PopAvail(0, chain)) { pool_->CancelReservation(); pending_redrain_ = false; break; }`.
    3. Validate descriptor layout (>= 2 descs, writable status desc, readable 16B `BlkReqHeader`, valid data descriptor directions & disk/DRAM bounds via `DramHostPtr`). Malformed/unsupported requests cancel their reservation (`pool_->CancelReservation()`) and complete immediately with `kStatusIoErr`/`kStatusUnsupp`.
    4. Capture `gen = reset_gen_.load(std::memory_order_acquire)`, `head_idx`, `req`, data slice descriptors (`{guest_paddr, host_ptr, len}`), `status_addr`, and `total_read_bytes`.
    5. Under `async_mu_`: for `kReqOut`, assign `write_seq = ++next_write_seq_` and insert into `active_write_seqs_`; for `kReqFlush`, snapshot `barrier_seq = next_write_seq_`; increment `in_flight_`.
    6. Call `pool_->SubmitReserved(...)` (cannot fail).
  - **Worker execution:**
    - `kReqIn`: resizes `thread_local std::vector<uint8_t> read_buf` to `total_read_bytes`, runs `ReadDisk` into `read_buf` (no locks held on `fd_`).
    - `kReqOut`: runs `WriteDisk` from each validated `host_ptr` slice (`::pwrite`), then removes `write_seq` from `active_write_seqs_` under `async_mu_` and calls `drain_cv_.notify_all()`.
    - `kReqFlush`: waits under `async_mu_` on `drain_cv_` until either `reset_gen_.load() != gen` or no entry in `active_write_seqs_` is `<= barrier_seq`, then unlocks `async_mu_` and runs `FlushDisk()` (skipping `fsync` if reset occurred).
    - **Completion (under `transport_->WithLockedAccess`):**
      - Re-checks `reset_gen_.load(std::memory_order_acquire) == gen`. If stale (device was reset), skips all guest DRAM writes, `PushUsed`, `RaiseUsedIrq`, and re-drain.
      - If fresh: for `kReqIn` with `kStatusOk`, scatter-writes `read_buf` into guest DRAM via `access.DmaWrite(...)` (automatically triggering SMC `NotifyCodePages`); writes 1-byte `req_status` via `access.DmaWrite(status_addr, ...)`; calls `access.PushUsed(0, head_idx, bytes_written)` and `access.RaiseUsedIrq()`.
      - If `pending_redrain_` is true, calls `OnQueueNotify(0, access)` to submit waiting `avail` chains now that a pool slot is freeing.
    - Finally decrements `in_flight_` under `async_mu_` and calls `drain_cv_.notify_all()` when `in_flight_ == 0`.
  - **Reset / Drain:**
    - `OnReset()`: atomically increments `reset_gen_`, clears `pending_redrain_ = false`, and calls `drain_cv_.notify_all()` (waking any waiting `kReqFlush` worker immediately).
    - `DrainAsync()`: waits under `async_mu_` on `drain_cv_` until `in_flight_ == 0` (also resets `active_write_seqs_` once `in_flight_ == 0`).

### 4.4 Thread-Safe `FuseServer` & Async `VirtioFsBackend` (`src/fs/fuse_server.{hpp,cpp}`, `src/devices/virtio_fs.{hpp,cpp}`)

#### `FuseServer` Concurrency (`src/fs/fuse_server.{hpp,cpp}`)
- Add tiny internal RAII wrapper:
  ```cpp
  struct OwnedFd {
    int fd = -1;
    explicit OwnedFd(int f) noexcept : fd(f) {}
    ~OwnedFd() {
      if (fd >= 0) {
        ::close(fd);
      }
    }
    OwnedFd(const OwnedFd&) = delete;
    OwnedFd& operator=(const OwnedFd&) = delete;
  };
  ```
- Store `std::shared_ptr<OwnedFd>` in `FileHandle` (for regular file fds) and `DirHandle` (for duplicated dir fds used by `FUSE_FSYNCDIR`).
- Add `mutable std::mutex state_mu_;` protecting `inodes_`, `host_ino_to_nodeid_`, `file_handles_`, `dir_handles_`, `initialized_`, `next_nodeid_`, `next_fh_` (as well as `Reset()` and inspection getters `IsInitialized()`, `LiveInodeCount()`, `OpenFileHandleCount()`, `OpenDirHandleCount()`).
- In `HandleRequest`:
  - **Lock-free data-I/O fast path** for `FUSE_READ`, `FUSE_WRITE`, `FUSE_FSYNC`, `FUSE_FSYNCDIR`:
    - Acquire `state_mu_` briefly only to look up `std::shared_ptr<OwnedFd>` by `in.fh`, then **unlock `state_mu_`** before executing `::pread`, `::pwrite`, or `::fsync`! (Consistent with all existing `FuseServer` handlers, these opcodes do not reject requests when `initialized_ == false`.)
    - Because `std::shared_ptr<OwnedFd>` holds a reference, a concurrent `FUSE_RELEASE` or `FUSE_RELEASEDIR` can erase the handle from the map without closing the underlying fd until all in-flight I/O completes.
  - All metadata opcodes (`INIT`, `LOOKUP`, `FORGET`, `BATCH_FORGET`, `GETATTR`, `SETATTR`, `OPEN`, `CREATE`, `MKDIR`, `UNLINK`, `RENAME`, `OPENDIR`, `READDIR`, `RELEASE`, etc.) hold `state_mu_` for the duration of the metadata operation—keeping `inodes_` and `host_ino_to_nodeid_` 100% race-free.

#### Async `VirtioFsBackend` (`src/devices/virtio_fs.{hpp,cpp}`)
- `void AttachAsyncIo(AsyncIoPool* pool, VirtioMmioDevice* transport) noexcept;`
- When `pool == nullptr || transport == nullptr`: preserves existing synchronous `OnQueueNotify` behavior.
- When attached:
  - `OnQueueNotify(queue_idx, transport)` loops for `queue_idx` (`kQueueHiprio` or `kQueueRequest`) under `mu_`:
    1. `if (!pool_->TryReserve()) { pending_redrain_[queue_idx] = true; break; }` before popping `avail`.
    2. `if (!transport.PopAvail(queue_idx, chain)) { pool_->CancelReservation(); pending_redrain_[queue_idx] = false; break; }`.
    3. Partition descriptors into readable/writable parts, validate `total_in` bounds (`<= kMaxRequestBytes`, `>= sizeof(FuseInHeader)`), and gather `in_buf` via `transport.DmaRead` under `mu_` (malformed chains cancel their reservation and complete immediately with `bytes_written = 0`).
    4. Capture `out_descs`, `total_out`, `head_idx`, `queue_idx`, and `gen = reset_gen_.load(std::memory_order_acquire)`, increment `in_flight_`, and call `pool_->SubmitReserved(...)`.
  - **Worker execution:**
    - Runs `server_->HandleRequest(job.in_buf, tls_out_buf, job.total_out)` using a `thread_local std::vector<uint8_t> tls_out_buf` (zero locks held on `VirtioMmioDevice::mu_`).
    - Under `transport_->WithLockedAccess`: if `reset_gen_.load(std::memory_order_acquire) == job.gen`, scatter-writes `tls_out_buf` into `job.out_descs` via `access.DmaWrite(...)`, calls `access.PushUsed(job.queue_idx, job.head_idx, bytes_written)`, calls `access.RaiseUsedIrq()`, and if `pending_redrain_[job.queue_idx]` is true, calls `OnQueueNotify(job.queue_idx, access)`.
    - Decrements `in_flight_` under `async_mu_` and notifies `drain_cv_` when `in_flight_ == 0`.
  - **Reset / Drain:**
    - `OnReset()` (under `mu_`): bumps `reset_gen_`, clears `pending_redrain_`, and sets `needs_server_reset_.store(true, std::memory_order_release)`.
    - `DrainAsync()` (unlocked, serialized by `VirtioMmioDevice`'s `resetting_` gate): waits until `in_flight_ == 0`, then `if (needs_server_reset_.exchange(false, std::memory_order_acq_rel) && server_ != nullptr) server_->Reset();`.

### 4.5 `VirtBoard` & `Machine` Lifecycle Integration (`src/machine/virt_board.{hpp,cpp}`, `src/machine/machine.{hpp,cpp}`)
- Declare `std::unique_ptr<AsyncIoPool> io_pool_;` **before** `virtio_slots_` in `VirtBoard` (and after `bus_`/`plic_`) so destruction order is strictly:
  1. `virtio_slots_` destroyed (`~VirtioMmioDevice` cancels + drains every async backend while `io_pool_`, `plic_`, and `bus_` are alive),
  2. `io_pool_` destroyed (`Shutdown()` joins worker threads),
  3. `plic_` and `bus_` destroyed last.
- Public lifecycle helpers on `VirtBoard`:
  - `bool HasInFlightAsyncIo() const noexcept`: returns `io_pool_ != nullptr && io_pool_->HasInFlight()`.
  - `void DrainAsyncIo()`: non-destructively waits until all in-flight VirtIO async requests have completed (by calling `backend->DrainAsync()` on each attached VirtIO slot—without resetting devices or discarding writes!).
  - `void ShutdownAsyncIo()`: calls `ResetDevices()` (cancelling & draining all slots) followed by `io_pool_->Shutdown()`.
- In `VirtBoard::Create`: instantiate `io_pool_ = std::make_unique<AsyncIoPool>(AsyncIoPool::DefaultWorkerCount(), AsyncIoPool::kDefaultMaxQueueDepth, cfg.on_irq_wake)` and call `AttachAsyncIo(io_pool_.get(), VirtioSlot(slot))` on `VirtioBlkBackend` (Slot 0) and every mounted `VirtioFsBackend` (Slots 4..7).
- In `Machine` (`src/machine/machine.cpp`):
  - **WFI idle wake source:** include `board_->HasInFlightAsyncIo()` in `has_external_wake_sources` so headless guests executing `WFI` while waiting for an async disk/fs completion IRQ do not prematurely halt (while still halting cleanly once `HasInFlightAsyncIo() == false`).
  - **`Machine::Run()` exit (`detach_io_and_stop`):** call `board_->DrainAsyncIo()` so any in-flight disk/fs requests finish cleanly before `Run()` returns (keeping guest memory and disk files consistent and inspectable).
  - **`Machine::~Machine()`:** call `board_->ShutdownAsyncIo()` at the very top of `~Machine()` **before** `smp_`, `harts_`, and `shared_tb_store_` are destroyed, eliminating any possibility of async workers invoking `on_dma_code_page_write` / `on_irq_wake` on destroyed `Machine` members.
- `VirtBoard::ResetDevices()` already calls `dev->Reset()` on every slot, which now automatically gates MMIO, bumps `reset_gen_`, and drains all in-flight async I/O before `ReloadBootImages()` clears guest DRAM!

---

## 5. Verification Plan

1. **Unit & Concurrency Tests (`tests/unit/`):**
   - `AsyncIoPoolTest`: FIFO ordering, multi-worker parallel execution, bounded queue backpressure (`TrySubmit` returning `false` at capacity), idempotent `Shutdown()`.
   - `test_devices.cpp`:
     - Async `VirtioBlkBackend` concurrent reads/writes across multiple in-flight chains, `VIRTIO_BLK_T_FLUSH` barrier waiting for prior slow/concurrent writes before completion, SMC code-page notification on async read DMA, reset-under-load (`Status = 0` mid-flight drops stale completions cleanly with zero deadlock and zero use-after-reset DMA writes), and file persistence across reopen.
   - `test_virtio_fs.cpp`:
     - `FuseServer` multi-threaded stress test: concurrent `FUSE_READ`/`FUSE_WRITE`/`FUSE_FSYNC` interleaved with `FUSE_RELEASE` and metadata ops (`LOOKUP`/`CREATE`/`UNLINK`) under ASan+UBSan.
     - Async `VirtioFsBackend` concurrent multi-request completion (`kQueueRequest` + `kQueueHiprio`), reset-under-load (`Status = 0` mid-flight cleanly drains and resets `FuseServer` with zero deadlock).
2. **Full Regression & System Suites (Release, Debug, ASan+UBSan):**
   - `clang-format --dry-run --Werror` across all `src/` & `tests/`.
   - Full CTest (all unit + diff + socket tests) in Release, Debug, and ASan+UBSan (catching any data races, fd leaks, or destruction-order bugs!).
   - `riscv-tests` (427/427 PASS).
   - Linux 6.12 LTS boot tests (all 8 tests: `boot`, `smp`, `e2fsck/ext4`, `virtio_fs` share RW/RO, `virtio_net`, warm reboot).
   - `xv6` SMP (`test_xv6_smp.py`, 3-hart `usertests -q` + full `usertests` heavily exercising `virtio-blk` under SMP!).
   - `./scripts/bench-qemu.sh --runs 3` check (especially `10x e2fsck + mount + umount` and `boot3`!).

---

## 6. Left to Builder
- Exact private struct/helper names inside `virtio_blk.cpp`, `virtio_fs.cpp`, and `fuse_server.cpp`.
- Grouping commits cleanly by subsystem (`async_io_pool` + `virtio_mmio` -> `virtio_blk` -> `fuse_server` + `virtio_fs` -> `virt_board` wiring & tests -> docs).
