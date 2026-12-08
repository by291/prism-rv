# Async VirtIO-blk and VirtIO-fs I/O Worker Pool Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline execution) or superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Offload `VirtioBlkBackend` and `VirtioFsBackend` host disk/filesystem I/O from vCPU threads onto a shared bounded multi-worker `AsyncIoPool`, with POSIX `pread`/`pwrite`/`fsync`, `VIRTIO_BLK_T_FLUSH` write-sequence barriers, thread-safe concurrent `FuseServer`, and deadlock-free two-phase `VirtioMmioDevice` reset/drain.

**Architecture:** `VirtBoard` owns one shared `AsyncIoPool` (`2..4` workers, `max_queue_depth = 2048`) attached to `VirtioBlkBackend` and all `VirtioFsBackend` slots. `VirtioMmioDevice` serializes resets with a `resetting_` + `reset_cv_` gate (per VirtIO 1.2 §4.2.2.1), bumping `reset_gen_` under `mu_` and running `backend_->DrainAsync()` outside `mu_`. Both backends use two-step `TryReserve()` / `SubmitReserved()` backpressure with capacity watchers so blocking syscalls never execute under `mu_`, while defaulting to synchronous inline execution when unattached in standalone unit tests.

**Tech Stack:** C++20, POSIX (`open`, `pread`, `pwrite`, `fsync`, `fstat`, `close`), `std::thread` / `std::mutex` / `std::shared_mutex` / `std::condition_variable` / `std::atomic`, GoogleTest, CMake (`prism_devices`, `prism_fs`, `prism_machine`).

**Spec:** `docs/superpowers/specs/2026-12-08-async-virtio-io-design.md`

## Global Constraints

- C++20 (`-Wall -Wextra -Wpedantic`), formatted strictly with `.clang-format`, with logical blank lines and detailed comments explaining concurrency invariants and lock hierarchy.
- Strict acyclic lock hierarchy: `VirtioMmioDevice::mu_` -> leaf locks (`Plic::mu_`, `on_code_page_write_`, `AsyncIoPool::mu_`, `VirtioBlkBackend::async_mu_`, `VirtioFsBackend::async_mu_`). Never hold `VirtioMmioDevice::mu_` across any blocking host syscall or `DrainAsync()`, and never acquire `VirtioMmioDevice::mu_` while holding any leaf lock or `FuseServer::state_mu_`.
- Zero regressions across Release, Debug, ASan+UBSan, `riscv-tests` (427/427), Linux 6.12 (8/8), `test_gdb_stub.py`, `test_xv6_smp.py`, and `./scripts/bench-qemu.sh`.
- Grouped commits by subsystem with meaningful commit messages (no `phaseXXX` wording); do not push to remote.

## Review Focus

1. **Cross-device queue saturation:** Device A fills a small shared `AsyncIoPool` (`max_queue_depth = 1..2`), Device B gets `TryReserve() == false` with `B.in_flight_ == 0`, then Device A drains — Device B must still re-drain its `avail` ring without hanging (pinned by `AsyncIoPool` capacity watcher + backpressure unit test in Task 1 & Task 2).
2. **Stale worker completion after guest `Status = 0` reset:** An in-flight async read or FUSE request finishing after reset must NOT write into guest DRAM, push to `used`, or raise an IRQ, and concurrent guest reads of `Status` during `DrainAsync()` must observe non-zero (`1`) until drain completes (pinned by reset-under-load tests in Task 1, Task 2, and Task 3).
3. **`VIRTIO_BLK_T_FLUSH` ordering & cancellation:** A `kReqFlush` submitted right after slow concurrent `kReqOut` writes must not complete until all earlier `write_seq <= barrier_seq` writes finish `WriteDisk`, and must abort immediately without deadlock if the device resets while waiting (pinned by flush-barrier & reset tests in Task 2).
4. **`FuseServer` concurrent `FUSE_RELEASE` vs `FUSE_READ`/`FUSE_WRITE`:** Releasing a handle while another thread is actively reading/writing the same `fh` must not close the underlying host fd prematurely or trigger ASan/UBSan errors, and `FUSE_READ`/`WRITE`/`FSYNC` must remain callable without prior `FUSE_INIT` (pinned by multi-threaded `FuseServer` stress test in Task 3).
5. **Headless `WFI` + `Machine` teardown ordering:** A headless guest entering `WFI` while waiting for an async VirtIO completion IRQ must NOT prematurely halt, `Machine::Run()` must drain in-flight writes before returning, and `~Machine()` must shut down `AsyncIoPool` before `smp_`/`harts_`/`shared_tb_store_` are destroyed (pinned by `VirtBoard`/`Machine` tests in Task 4).

---

### Task 1: Shared `AsyncIoPool` & Two-Phase `VirtioMmioDevice` Reset Gate

**Files:**
- Create: `src/devices/async_io_pool.hpp`
- Create: `src/devices/async_io_pool.cpp`
- Modify: `CMakeLists.txt:111-124` (add `src/devices/async_io_pool.cpp` to `prism_devices`)
- Modify: `src/devices/virtio_mmio.hpp:130-279`
- Modify: `src/devices/virtio_mmio.cpp:125-185,414-600`
- Test: `tests/unit/test_devices.cpp`

**Interfaces:**
- Produces (`prism::AsyncIoPool` in `src/devices/async_io_pool.hpp`):
  - `static constexpr size_t kDefaultMaxQueueDepth = 2048U;`
  - `static size_t DefaultWorkerCount() noexcept;`
  - `explicit AsyncIoPool(size_t num_workers = DefaultWorkerCount(), size_t max_queue_depth = kDefaultMaxQueueDepth, std::function<void()> on_idle_wake = {});`
  - `~AsyncIoPool();`
  - `bool TryReserve() noexcept;`
  - `void CancelReservation() noexcept;`
  - `void SubmitReserved(std::function<void()> task);`
  - `bool TrySubmit(std::function<void()> task);`
  - `uint64_t RegisterCapacityWatcher(std::function<void()> on_capacity);`
  - `void UnregisterCapacityWatcher(uint64_t watcher_id);`
  - `bool HasInFlight() const noexcept;`
  - `void Shutdown();`
  - `size_t WorkerCount() const noexcept;`
- Produces (`prism::VirtioDeviceBackend` / `prism::VirtioMmioDevice` in `src/devices/virtio_mmio.hpp`):
  - `virtual void DrainAsync() {}` on `VirtioDeviceBackend`.
  - `~VirtioMmioDevice() override;` calling `ResetAndDrain` and `backend_.reset()` while `mu_` is alive.
  - `void ResetAndDrain(std::unique_lock<std::mutex>& lock);` on `VirtioMmioDevice` gating `Status` reads (`1U` while `resetting_ == true`) and ignoring non-reset MMIO writes during drain.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_devices.cpp`**
  - `AsyncIoPoolTest.FifoParallelBackpressureCapacityWatcherAndIdleWake`:
    - Verify `DefaultWorkerCount()` is in `[2, 4]`.
    - Verify multi-worker parallel execution (2 workers meet at a barrier simultaneously).
    - Verify bounded capacity (`max_queue_depth = 1`, `num_workers = 1`): first `TryReserve` succeeds, second returns `false`, capacity watcher fires once a slot opens, `CancelReservation` releases capacity and fires `on_idle_wake` on `1 -> 0`, `HasInFlight()` matches exact lifecycle, and `Shutdown()` is idempotent.
  - `VirtioMmioTest.TwoPhaseResetGateBlocksGuestReinitUntilDrainCompletes`:
    - Mock `VirtioDeviceBackend` whose `DrainAsync()` blocks on a promise while holding a worker calling `WithLockedAccess`.
    - Verify `WithLockedAccess` succeeds immediately during `DrainAsync()` (no deadlock), concurrent `Read(kRegStatus, 4)` returns `1U` while draining, concurrent `Write(kRegQueueSel, 4, ...)` is ignored during drain, and once `DrainAsync()` finishes `Read(kRegStatus, 4)` returns `0U`.

- [ ] **Step 2: Implement `AsyncIoPool` (`src/devices/async_io_pool.{hpp,cpp}`) and register in `CMakeLists.txt`**
  - FIFO `std::deque<std::function<void()>> queue_`, `size_t reserved_`, `std::atomic<size_t> active_tasks_`, `bool had_backpressure_`, `bool stopping_`, `std::mutex mu_`, `std::condition_variable cv_`.
  - Track active capacity watcher invocations (`active_watcher_calls_` + `watcher_cv_`) so `UnregisterCapacityWatcher` waits until any running watcher finishes before returning.
  - Invoke `on_idle_wake_` outside `mu_` whenever `active_tasks_` transitions `1 -> 0`.

- [ ] **Step 3: Implement two-phase `ResetAndDrain` gate on `VirtioMmioDevice` (`src/devices/virtio_mmio.{hpp,cpp}`)**
  - Add `virtual void DrainAsync() {}` to `VirtioDeviceBackend`.
  - Add `bool resetting_ = false;` and `std::condition_variable reset_cv_;` to `VirtioMmioDevice`.
  - Add `~VirtioMmioDevice() override` that acquires `std::unique_lock<std::mutex> lock(mu_)`, runs `ResetAndDrain(lock)`, unlocks `lock`, and calls `backend_.reset()` so backend teardown completes strictly while `mu_` is still alive.
  - Update `Reset()`, `Write(kRegStatus, 0)` to use `ResetAndDrain(lock)`, `ReadLocked(kRegStatus)` to return `1U` when `resetting_`, and `Write` to ignore non-reset writes while `resetting_`.

- [ ] **Step 4: Build and run `AsyncIoPoolTest` & `VirtioMmioTest`, then commit**
  - Run `cmake --build build --target prism_unit_tests -j` and `ctest --test-dir build -R 'AsyncIoPoolTest|VirtioMmioTest' --output-on-failure`.
  - Commit: `feat(devices): add bounded AsyncIoPool and two-phase VirtioMmioDevice reset gate`.

---

### Task 2: Async POSIX `VirtioBlkBackend` with `VIRTIO_BLK_T_FLUSH` Write Barrier

**Files:**
- Modify: `src/devices/virtio_blk.hpp`
- Modify: `src/devices/virtio_blk.cpp`
- Test: `tests/unit/test_devices.cpp`

**Interfaces:**
- Consumes: `AsyncIoPool::{TryReserve, CancelReservation, SubmitReserved, RegisterCapacityWatcher, UnregisterCapacityWatcher}`, `VirtioMmioDevice::WithLockedAccess`, `VirtioDeviceBackend::{OnReset, DrainAsync}`.
- Produces (`prism::VirtioBlkBackend` in `src/devices/virtio_blk.hpp`):
  - `~VirtioBlkBackend() override;`
  - `void AttachAsyncIo(AsyncIoPool* pool, VirtioMmioDevice* transport) noexcept;`
  - `void OnReset() override;`
  - `void DrainAsync() override;`
  - Existing public API (`AttachImage`, `AttachMemoryImage`, `HasImage`, `CapacitySectors`, `DeviceId`, `DeviceFeatures`, `QueueConfigs`, `ReadConfig`, `OnQueueNotify`) preserved identically.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_devices.cpp`**
  - `VirtioBlkAsyncTest.ConcurrentReadWriteFlushBarrierSmcAndPersistence`:
    - File-backed image + `AsyncIoPool(4)` attached via `AttachAsyncIo`.
    - Submit 16 concurrent `kReqOut` writes to distinct sectors followed immediately by `kReqFlush`, wait for all 17 used entries + IRQ, reopen the backing file on host and verify all 16 sectors match exact bytes.
    - Submit concurrent `kReqIn` reads into a code-marked guest page and verify SMC callback fires for the target page.
  - `VirtioBlkAsyncTest.BackpressureRedrainWithTinyQueueDepth`:
    - `AsyncIoPool(1, /*max_queue_depth=*/1)` + 8 queued read/write chains in a single `QueueNotify`; verify all 8 complete cleanly with `kStatusOk` and zero dropped chains.
  - `VirtioBlkAsyncTest.ResetUnderLoadDropsStaleCompletionsWithoutDeadlock`:
    - Submit a burst of reads/writes + `kReqFlush`, immediately write `Status = 0` mid-flight, verify `Reset` completes without deadlock, stale workers do not corrupt guest memory after reset, and fresh post-reset I/O succeeds cleanly.

- [ ] **Step 2: Implement POSIX `fd_` storage + async dispatch in `src/devices/virtio_blk.{hpp,cpp}`**
  - Replace `std::fstream file_stream_` with `int fd_ = -1` using `::open(..., O_RDWR | O_CLOEXEC)`, `::fstat`, looping `::pread`/`::pwrite` (retrying `EINTR`, rejecting short/0 I/O), and `::fsync(fd_)` on `kReqFlush`. Protect `mem_image_` with `mutable std::shared_mutex mem_mu_`.
  - Remove per-write `FlushDisk()` (durability enforced explicitly on `kReqFlush`).
  - Keep synchronous inline `OnQueueNotify` when `pool_ == nullptr || transport_ == nullptr`.
  - When attached: `TryReserve()` before `PopAvail()`, validate chain & bounds under `mu_`, track `next_write_seq_` / `active_write_seqs_` + `in_flight_` under `async_mu_`, execute `kReqIn` into `thread_local std::vector<uint8_t>`, wait on `drain_cv_` for `active_write_seqs_` `<= barrier_seq` on `kReqFlush` (aborting immediately on `reset_gen_` change), complete under `WithLockedAccess` checking `reset_gen_`, and register a capacity watcher on `AsyncIoPool` to re-drain `pending_redrain_` even under cross-device saturation.
  - Implement `OnReset()`, `DrainAsync()`, and `~VirtioBlkBackend()` (unregistering watcher, draining async work, closing `fd_`).

- [ ] **Step 3: Build, run all device unit tests, and commit**
  - Run `cmake --build build --target prism_unit_tests -j` and `ctest --test-dir build -R 'VirtioBlk|AsyncIoPool|VirtioMmio' --output-on-failure`.
  - Commit: `feat(virtio-blk): add POSIX pread/pwrite async worker I/O and flush barrier`.

---

### Task 3: Thread-Safe `FuseServer` & Async `VirtioFsBackend`

**Files:**
- Modify: `src/fs/fuse_server.hpp`
- Modify: `src/fs/fuse_server.cpp`
- Modify: `src/devices/virtio_fs.hpp`
- Modify: `src/devices/virtio_fs.cpp`
- Test: `tests/unit/test_virtio_fs.cpp`

**Interfaces:**
- Consumes: `AsyncIoPool::{TryReserve, CancelReservation, SubmitReserved, RegisterCapacityWatcher, UnregisterCapacityWatcher}`, `VirtioMmioDevice::WithLockedAccess`, `VirtioDeviceBackend::{OnReset, DrainAsync}`.
- Produces (`prism::FuseServer` in `src/fs/fuse_server.hpp`):
  - Thread-safe `HandleRequest`, `Reset`, `IsInitialized`, `LiveInodeCount`, `OpenFileHandleCount`, `OpenDirHandleCount`.
  - Lock-free concurrent `::pread`/`::pwrite`/`::fsync` via `std::shared_ptr<OwnedFd>` in `HandleRead`, `HandleWrite`, `HandleFsync` (without gating on `initialized_`).
- Produces (`prism::VirtioFsBackend` in `src/devices/virtio_fs.hpp`):
  - `~VirtioFsBackend() override;`
  - `void AttachAsyncIo(AsyncIoPool* pool, VirtioMmioDevice* transport) noexcept;`
  - `void OnReset() override;`
  - `void DrainAsync() override;`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_virtio_fs.cpp`**
  - `FuseServerTest.ConcurrentReadWriteFsyncReleaseAndMetadataStress`:
    - Spawn 4 host threads concurrently running `FUSE_CREATE` / `FUSE_OPEN` / `FUSE_WRITE` / `FUSE_READ` / `FUSE_FSYNC` / `FUSE_RELEASE` (including racing `FUSE_READ` against `FUSE_RELEASE` on the same `fh`) and verify zero corruption, zero fd leaks (`OpenFileHandleCount() == 0` at end), and valid data on host disk.
  - `VirtioFsTest.AsyncConcurrentRequestsBackpressureAndResetUnderLoad`:
    - Attach `AsyncIoPool(4)` (and a separate tiny `AsyncIoPool(1, 1)` backpressure subcase) to `VirtioFsBackend`.
    - Submit concurrent `FUSE_LOOKUP`/`OPEN`/`WRITE`/`READ` on `kQueueRequest` and `FUSE_FORGET` on `kQueueHiprio`; verify all responses, SMC code-page notification on async `FUSE_READ`, and mid-flight `Status = 0` reset cleanly draining and resetting `FuseServer` without deadlock or stale writes.

- [ ] **Step 2: Make `FuseServer` internally thread-safe (`src/fs/fuse_server.{hpp,cpp}`)**
  - Introduce internal `struct OwnedFd` (`int fd`, closes in `~OwnedFd()`).
  - Replace raw `int fd` in `FileHandle` and `int dir_fd` in `DirHandle` with `std::shared_ptr<OwnedFd>`.
  - Add `mutable std::mutex state_mu_;` and private `ResetLocked()`.
  - Lock `state_mu_` inside `Reset()`, `IsInitialized()`, `LiveInodeCount()`, `OpenFileHandleCount()`, `OpenDirHandleCount()`, and all metadata opcodes in `HandleRequest`.
  - In `HandleRead`, `HandleWrite`, and `HandleFsync`: lock `state_mu_` solely to fetch `std::shared_ptr<OwnedFd>` by `in.fh`, unlock `state_mu_`, then run `::pread`/`::pwrite`/`::fsync` concurrently outside `state_mu_` (`kOpSyncfs` runs `::fsync(root_fd_)` lock-free).

- [ ] **Step 3: Implement async worker dispatch on `VirtioFsBackend` (`src/devices/virtio_fs.{hpp,cpp}`)**
  - Keep synchronous inline `OnQueueNotify` when `pool_ == nullptr || transport_ == nullptr`.
  - When attached: `TryReserve()` before `PopAvail()`, validate & gather `in_buf` under `mu_`, capture `out_descs`/`total_out`/`queue_idx`/`head_idx`/`gen`, increment `in_flight_`, and submit to `pool_`.
  - Workers call `server_->HandleRequest(job.in_buf, tls_out_buf, job.total_out)` using a `thread_local std::vector<uint8_t> tls_out_buf`, then scatter-write `tls_out_buf` + `PushUsed` + `RaiseUsedIrq` inside `WithLockedAccess` guarded by `reset_gen_`, re-draining `pending_redrain_[queue_idx]` if set.
  - `OnReset()` bumps `reset_gen_`, clears `pending_redrain_`, and sets `needs_server_reset_ = true`; `DrainAsync()` waits for `in_flight_ == 0` and executes deferred `server_->Reset()`.
  - Register/unregister `AsyncIoPool` capacity watcher and drain cleanly in `~VirtioFsBackend()`.

- [ ] **Step 4: Build, run all `VirtioFs` & `FuseServer` tests, and commit**
  - Run `cmake --build build --target prism_unit_tests -j` and `ctest --test-dir build -R 'FuseServer|VirtioFs' --output-on-failure`.
  - Commit: `feat(virtio-fs): make FuseServer thread-safe and offload VirtioFsBackend to AsyncIoPool`.

---

### Task 4: `VirtBoard` & `Machine` Lifecycle Wiring (WFI Wake, Drain, Shutdown)

**Files:**
- Modify: `src/machine/virt_board.hpp`
- Modify: `src/machine/virt_board.cpp`
- Modify: `src/machine/machine.cpp`
- Test: `tests/unit/test_machine_components.cpp`

**Interfaces:**
- Consumes: `AsyncIoPool`, `VirtioBlkBackend::AttachAsyncIo`, `VirtioFsBackend::AttachAsyncIo`, `VirtioDeviceBackend::DrainAsync`.
- Produces (`prism::VirtBoard` in `src/machine/virt_board.hpp`):
  - `bool HasInFlightAsyncIo() const noexcept;`
  - `void DrainAsyncIo();`
  - `void ShutdownAsyncIo();`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_machine_components.cpp`**
  - `VirtBoardAsyncIoTest.SharedPoolAttachedAndDrainsCleanlyOnResetAndShutdown`:
    - Construct `VirtBoard` with a temp disk image and a temp `--share` directory, verify `HasInFlightAsyncIo()` starts `false`, issue async block + fs requests via MMIO, verify `DrainAsyncIo()` waits cleanly without discarding writes, `ResetDevices()` drains & resets cleanly, and `ShutdownAsyncIo()` is idempotent.
  - `VirtBoardAsyncIoTest.CrossDeviceBackpressureDoesNotStallSiblingDevice`:
    - Verify `VirtioBlkBackend` and `VirtioFsBackend` sharing a tiny `AsyncIoPool(1, 1)` complete all interleaved requests without stalling.

- [ ] **Step 2: Wire `io_pool_` into `VirtBoard` (`src/machine/virt_board.{hpp,cpp}`)**
  - Declare `std::unique_ptr<AsyncIoPool> io_pool_;` **before** `virtio_slots_` (after `plic_`/`bus_`) so natural destruction order destroys `virtio_slots_` -> `io_pool_` -> `plic_` -> `bus_`.
  - In `VirtBoard::Create`: instantiate `io_pool_` with `cfg.on_irq_wake` as `on_idle_wake`, and call `AttachAsyncIo(io_pool_.get(), VirtioSlot(slot))` for `VirtioBlkBackend` (Slot 0) and every mounted `VirtioFsBackend` (Slots 4..7).
  - Implement `HasInFlightAsyncIo()`, `DrainAsyncIo()` (calls `slot->Backend()->DrainAsync()` on each populated slot non-destructively), and `ShutdownAsyncIo()` (`ResetDevices()` + `io_pool_->Shutdown()`).

- [ ] **Step 3: Wire `VirtBoard` async I/O lifecycle into `Machine` (`src/machine/machine.cpp`)**
  - In `Machine::~Machine()`: call `if (board_ != nullptr) { board_->ShutdownAsyncIo(); }` before any member destruction (so workers stop strictly before `smp_`, `harts_`, and `shared_tb_store_` are destroyed).
  - In `Machine::RunHartLoop`: include `board_->HasInFlightAsyncIo()` in `has_external_wake_sources`.
  - In `Machine::Run()`'s `detach_io_and_stop`: call `board_->DrainAsyncIo()` after stopping harts and `io_loop_` so in-flight writes complete cleanly before `Run()` returns or `PerformWarmReboot()` begins.

- [ ] **Step 4: Build, run unit tests, and commit**
  - Run `cmake --build build --target prism_unit_tests prism-rv -j` and `ctest --test-dir build -R 'VirtBoard|Machine' --output-on-failure`.
  - Commit: `feat(machine): wire shared AsyncIoPool into VirtBoard and Machine lifecycle`.

---

### Task 5: Full Multi-Build Verification, Benchmarks, and `docs/QEMU_GAPS.md`

**Files:**
- Modify: `docs/QEMU_GAPS.md`

- [ ] **Step 1: Format check (`clang-format --dry-run --Werror`)**
  - Run `clang-format --dry-run --Werror` across all modified/added `.hpp`/`.cpp` files.

- [ ] **Step 2: Full Release, Debug, and ASan+UBSan test suites**
  - Release (`build`): all CTest tests (non-socket + socket tests).
  - Debug (`build-debug`): all CTest tests.
  - ASan+UBSan (`build-asan`): all CTest tests (validating zero data races, zero UAF, zero fd leaks).

- [ ] **Step 3: Full integration test suites & performance check**
  - `RISCV_TESTS_DIR=/tmp/prism-rv-workloads/riscv-tests/isa pytest tests/integration/test_riscv_tests.py` (427/427).
  - `pytest tests/integration/test_linux_boot.py` (8/8: boot, smp, e2fsck/ext4, virtio_fs RW/RO, virtio_net, warm reboot).
  - `XV6_DIR=/tmp/prism-rv-workloads/xv6-riscv pytest tests/integration/test_gdb_stub.py tests/integration/test_xv6_smp.py` (2/2).
  - `./scripts/bench-qemu.sh --runs 3` to verify zero boot regression and measure `e2fsck`/disk workload speedup.

- [ ] **Step 4: Update `docs/QEMU_GAPS.md` and commit**
  - Record async `VirtioBlkBackend` + `VirtioFsBackend` worker pool completion in `docs/QEMU_GAPS.md`.
  - Commit: `docs(gaps): record async VirtIO-blk and VirtIO-fs I/O worker pool completion`.
