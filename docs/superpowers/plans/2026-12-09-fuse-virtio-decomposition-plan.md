# `FuseServer` & VirtIO Decomposition and Deduplication Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decompose `FuseServer` into `FuseCodec`, `SandboxInodeTable` (`unordered-dense` O(1) `(parent_id, name)` index), and `FuseHandleTable` (independent lock + lock-free `OPENDIR` snapshotting), add bounded scatter/gather helpers to `VirtqChain`, and extract shared `VirtioAsyncDispatcher` for `VirtioBlkBackend` and `VirtioFsBackend`.

**Architecture:** Three independent refactors respecting the 6-layer DAG (`fs -> core`; `devices -> core, fs, mmu`): (1) `src/fs/` links `PUBLIC unordered_dense::unordered_dense` and splits wire framing, O(1) sandboxed inode indexing, and two-lock handle lifecycle (`inode_mu_ -> handle_table_.mu_`); (2) `VirtqChain` adds overflow-safe `Partition`/`SumBytes`/`TotalWritableBytes`/`GatherReadable`/`StreamReadable`/`ScatterWritable`/`ScatterWritableSpans`/`ScatterToDescs` replacing duplicated descriptor loops; (3) non-template `VirtioAsyncDispatcher` consolidates `AsyncIoPool` reservation, capacity-watcher redrain, `reset_gen_` guarding, and `in_flight_` drain barriers for both `VirtioBlkBackend` and `VirtioFsBackend`.

**Tech Stack:** C++20, CMake / Ninja, `ankerl::unordered_dense`, POSIX `*at()` / `O_NOFOLLOW` / `O_CLOEXEC`, GoogleTest, `scripts/check_include_dag.py`, `clang-format`.

**Spec:** `docs/superpowers/specs/2026-12-09-fuse-virtio-decomposition-design.md`

## Global Constraints
- Follow `.clang-format` across all created/modified C++ files (`clang-format --dry-run --Werror`).
- Use logical blank lines separating logical blocks and detailed comments explaining invariants, lock ordering, and POSIX confinement rules; zero `phase*`/`track*` jargon in commits or new comments.
- All targets must compile cleanly with `-DPRISM_WARNINGS_AS_ERRORS=ON` (`-Wall -Wextra -Wpedantic -Werror`) across `default`, `debug`, `asan-ubsan`, and `tsan`.
- `scripts/check_include_dag.py --verbose` must report 0 violations (`fs -> core`, `devices -> core, fs, mmu`; `<ankerl/unordered_dense.h>` allowed in `.hpp`, `<dirent.h>` confined to `.cpp`).
- Preserve 100% of `FuseServer` public API and all sandbox confinement / OOM / `RENAME_NOREPLACE` / `fh`-`nodeid` invariants.
- Commit in 3 small, logically grouped Conventional Commits.

## Review Focus
- **Concurrent lock-free `HandleOpendir` stream offset & `Reset()`/`FUSE_DESTROY` races**: `HandleOpendir` MUST open `scan_fd` via `::openat(inode->dir_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC)` (independent kernel open file description, NOT `F_DUPFD_CLOEXEC`), capture `expected_gen = handle_table_.ResetGen()` under `inode_mu_`, scan using owned `keep_fd` for `DT_UNKNOWN` `fstatat`, and commit via `CommitDirHandle(..., expected_gen)` rejecting stale post-reset scans with `-ESTALE` (pinned by Task 1 concurrent `OPENDIR` + `READ`/`LOOKUP`/`Reset` TSan stress test).
- **RAII handle-slot reservation (`HandleSlotReservation`) & mandatory `(fh, nodeid)` validation**: `HandleOpen`, `HandleCreate`, and `HandleOpendir` must reserve a handle slot BEFORE mutating host files/truncating/incrementing `nlookup`, and all `FuseHandleTable` lookup/release methods must verify `(fh, nodeid)` ownership and close fds outside `mu_` (pinned by Task 1 `test_virtio_fs.cpp` unit tests).
- **`HandleSetattr(FATTR_FH)` & `HandleReaddir(plus=true)` invariants**: `HandleSetattr` with `FATTR_FH` must stat its already-pinned `OwnedFd` (or `inode->dir_fd`) directly instead of re-querying `handle_table_`; `HandleReaddir(plus=true)` must check `DirentplusRecordSize(name.size())` BEFORE calling `LookupOrInsertChild` and pass explicit `item.host_ino` to `AppendDirentplus` (pinned by Task 1 `test_virtio_fs.cpp`).
- **`VirtioBlkBackend` flush barrier deadlock prevention on `OnReset()`**: `VirtioBlkBackend::OnReset()` MUST acquire `std::lock_guard lock(flush_mu_)` around `flush_cv_.notify_all()` (never nested with `dispatcher_.mu_`) so a `VIRTIO_BLK_T_FLUSH` worker cannot miss the wakeup when a queued write hits `VirtioAsyncDispatcher`'s early reset abort; both backends must declare `dispatcher_` LAST and explicitly call `dispatcher_.Detach(on_drained)` at the top of their destructors (pinned by Task 3 `test_devices.cpp` & `test_virtio_fs.cpp` under TSan).
- **Exact DMA error & rollback semantics on `VirtqChain`**: `VirtioConsole::DrainRx` must pop ONLY `written` bytes from `rx_buffer_` on partial/failed DMA; `VirtioFs` must saturate writable lengths at `kMaxResponseBytes`; `VirtioNet` must reject undersized RX chains with `bytes_written = 0`; `VirtioAsyncDispatcher::CompleteOnTransport` must preserve `if (access.PushUsed(...)) access.RaiseUsedIrq();` (pinned by Task 2 & Task 3 `test_devices.cpp` tests).

---

### Task 1: Decompose `FuseServer` into `FuseCodec`, `SandboxInodeTable`, and `FuseHandleTable`

**Files:**
- Create: `src/fs/fuse_codec.hpp`
- Create: `src/fs/fuse_codec.cpp`
- Create: `src/fs/sandbox_inode_table.hpp`
- Create: `src/fs/sandbox_inode_table.cpp`
- Create: `src/fs/fuse_handle_table.hpp`
- Create: `src/fs/fuse_handle_table.cpp`
- Modify: `CMakeLists.txt` (link `PUBLIC unordered_dense::unordered_dense` on `prism_fs`; register the 3 new `.cpp` files)
- Modify: `src/fs/fuse_server.hpp`
- Modify: `src/fs/fuse_server.cpp`
- Modify: `tests/unit/test_virtio_fs.cpp`

**Interfaces:**
- Produces:
  - `namespace prism::fuse_codec`: `ReadPod`, `ExtractCString`, `ParseInHeader`, `WriteErrorReply`, `WritePayloadReply`, `WriteStructReply`, `DirentRecordSize`, `DirentplusRecordSize`, `AppendDirent`, `AppendDirentplus(..., uint64_t dirent_ino, ...)`, `HostDirentTypeToLinux`.
  - `class SandboxInodeTable`: `ankerl::unordered_dense::map`-backed `inodes_`, `host_ino_to_nodeid_`, and heterogeneous-lookup O(1) `child_to_nodeid_`; `Reset`, `IsValidSingleComponent`, `CheckNewInodeCapacity`, `IsReusableCachedInode`, `Find`, `FindDir`, `ResolveNonDirAnchor`, `LookupOrInsertChild` (detaching stale host-replaced links), `DetachChildLink` (O(1)), `MoveChildLink` (O(1), POSIX no-op on same-inode hardlink), `EraseDirHostMapping`, `DecrementLookup`, `LiveInodeCount`, `ChildIndexSize`.
  - `struct OwnedFd`, `struct DirSnapEntry`, `class HandleSlotReservation`, `class FuseHandleTable` (own `mu_`, `reset_gen_`, `reserved_handles_`, `TryReserveSlot`, `CommitFileHandle`, `CommitDirHandle`, `ResetGen`, `GetFileFd(fh, nodeid)`, `GetDirFd(fh, nodeid)`, `FindOpenFdForNode(nodeid)`, `HasFileHandle(fh, nodeid)`, `GetDirSnapshot(fh, nodeid)`, `ReleaseFile(fh, nodeid)`, `ReleaseDir(fh, nodeid)`, `Reset`, counts & `TotalDirSnapshotBytes`).
  - `FuseServer` public API preserved 100%.

- [ ] **Step 1: Create `src/fs/fuse_codec.{hpp,cpp}`, `src/fs/sandbox_inode_table.{hpp,cpp}`, and `src/fs/fuse_handle_table.{hpp,cpp}`**
  - Link `PUBLIC unordered_dense::unordered_dense` on `prism_fs` and add the 3 new `.cpp` files in `CMakeLists.txt`.
  - Implement `FuseCodec` with `<dirent.h>` strictly inside `fuse_codec.cpp`.
  - Implement `SandboxInodeTable` enforcing pointer-stability across `unordered_dense` mutations (copy scalar fields before `emplace`/`erase`), external host replacement cleanup in `LookupOrInsertChild`, O(1) `DetachChildLink`, and O(1) same-inode-safe `MoveChildLink`.
  - Implement `FuseHandleTable` with its own `mu_`, RAII `HandleSlotReservation`, `reset_gen_`, mandatory `(fh, nodeid)` validation on all lookup/release APIs, `std::shared_ptr<OwnedFd>` returns, `std::shared_ptr<const std::vector<DirSnapEntry>>` snapshots, and deferred `::close(fd)` outside `mu_`.

- [ ] **Step 2: Refactor `src/fs/fuse_server.{hpp,cpp}` to compose all three components**
  - Replace `state_mu_` with `inode_mu_` (protecting `inodes_`) + `handle_table_` (self-synchronized by `handle_table_.mu_`; strict order `inode_mu_ -> handle_table_.mu_`) + `std::atomic<bool> initialized_{false}`.
  - Route handle-only opcodes (`READ`, `WRITE`, `FSYNC`, `FSYNCDIR`, `SYNCFS`, `INTERRUPT`, `FLUSH`, `RELEASE`, `RELEASEDIR`, `READDIR(plus=false)`) without ever taking `inode_mu_`.
  - Implement lock-free `HandleOpendir`: `TryReserveSlot(slot, true)` -> brief `inode_mu_` (`FindDir`, `expected_gen = handle_table_.ResetGen()`, `scan_fd = ::openat(dir_fd, ".", O_RDONLY|O_DIRECTORY|O_CLOEXEC)`, `keep_fd = ::fcntl(dir_fd, F_DUPFD_CLOEXEC, 0)`) -> lock-free `fdopendir`/`readdir`/`fstatat(keep_fd, ...)`/`closedir` -> `CommitDirHandle(slot, expected_gen, ...)`.
  - Update `HandleReaddir(plus=true)` to fetch `GetDirSnapshot` outside `inode_mu_`, then under `inode_mu_` check `DirentplusRecordSize` BEFORE `LookupOrInsertChild` and append via `AppendDirentplus(..., item.host_ino, ...)`.
  - Update `HandleOpen` / `HandleCreate` to reserve `HandleSlotReservation` BEFORE host `openat` / `LookupOrInsertChild`.
  - Update `HandleSetattr` with `FATTR_FH` to stat its already-pinned `OwnedFd` (or `inode->dir_fd`) directly.
  - Keep `Reset()` / `FUSE_DESTROY` acquiring `inode_mu_` then calling `inodes_.Reset()` and `handle_table_.Reset()`.

- [ ] **Step 3: Add unit & concurrency tests in `tests/unit/test_virtio_fs.cpp`**
  - Direct unit test for `SandboxInodeTable` O(1) `child_to_nodeid_` index across `LookupOrInsertChild`, hardlink `DetachChildLink`, `MoveChildLink` (overwrite + same-inode hardlink no-op), host external replacement, `DecrementLookup` eviction, and `Reset()`.
  - Direct unit test for `FuseHandleTable` RAII slot reservation/rollback, `(fh, nodeid)` mismatch rejection, `reset_gen_` stale-commit rejection (`-ESTALE`), and `OwnedFd` survival across concurrent `ReleaseFile`.
  - Multi-threaded stress test running concurrent `OPENDIR` on the same directory alongside `READ`/`WRITE`/`LOOKUP`/`RELEASE` (and a `Reset()` / `FUSE_DESTROY` race) verifying exact snapshot integrity, zero deadlocks, and zero TSan races.

- [ ] **Step 4: Format, verify, and commit**
  - `clang-format --dry-run --Werror` on all created/modified files.
  - `python3 scripts/check_include_dag.py --verbose` (0 violations; `fs -> core`).
  - `cmake --preset default -DPRISM_WARNINGS_AS_ERRORS=ON && cmake --build --preset default --parallel && ctest --preset default --output-on-failure --timeout 120 -j 8`.
  - Commit: `refactor(fs): split FuseServer into codec, O(1) inode table, and lock-split handle table`

---

### Task 2: Add Bounded `VirtqChain` Scatter/Gather Helpers & Deduplicate Device Loops

**Files:**
- Modify: `src/devices/virtio_mmio.hpp`
- Modify: `src/devices/virtio_mmio.cpp`
- Modify: `src/devices/virtio_fs.hpp` & `src/devices/virtio_fs.cpp`
- Modify: `src/devices/virtio_net.cpp`
- Modify: `src/devices/virtio_console.cpp`
- Modify: `src/devices/virtio_blk.cpp`
- Modify: `tests/unit/test_devices.cpp`

**Interfaces:**
- Produces on `VirtqChain`:
  - `struct VirtqDescriptorPartition { size_t write_start; size_t total_readable; size_t total_writable; };`
  - `bool Partition(size_t max_readable_bytes, size_t max_writable_bytes, VirtqDescriptorPartition& out) const noexcept;`
  - `bool SumBytes(size_t start_idx, size_t end_idx, bool expect_writable, size_t max_bytes, size_t& out_total) const noexcept;`
  - `size_t TotalWritableBytes(size_t start_idx = 0U) const noexcept;`
  - `bool GatherReadable(const VirtioTransportAccess& transport, std::vector<uint8_t>& dst, size_t max_bytes, size_t start_idx = 0U, size_t end_idx = SIZE_MAX) const;`
  - `template <typename SinkFn> size_t StreamReadable(const VirtioTransportAccess& transport, size_t max_bytes, SinkFn&& sink, bool& dma_ok) const;`
  - `bool ScatterWritable(VirtioTransportAccess& transport, std::span<const uint8_t> src, size_t& out_written, size_t start_idx = 0U, size_t end_idx = SIZE_MAX) const;`
  - `bool ScatterWritableSpans(VirtioTransportAccess& transport, std::span<const std::span<const uint8_t>> spans, size_t& out_written, size_t start_idx = 0U, size_t end_idx = SIZE_MAX) const;`
  - `static bool ScatterToDescs(VirtioTransportAccess& transport, std::span<const VirtqDesc> descs, std::span<const uint8_t> src, size_t& out_written);`

- [ ] **Step 1: Implement `VirtqChain` bounded scatter/gather helpers in `src/devices/virtio_mmio.{hpp,cpp}`**
  - Enforce `uint64_t` address-offset overflow guards (`desc.addr > UINT64_MAX - offset`), overflow-safe byte-sum caps, readable-before-writable ordering in `Partition`, and writable saturation in `Partition` / `TotalWritableBytes`.

- [ ] **Step 2: Adopt `VirtqChain` helpers across `virtio_fs`, `virtio_net`, `virtio_console`, and `virtio_blk`**
  - `src/devices/virtio_fs.{hpp,cpp}`: replace `PartitionDescriptors` with `chain.Partition(...)`, replace sync & async gather loops with `chain.GatherReadable(...)`, replace sync scatter with `chain.ScatterWritable(...)`, change `AsyncFsJob::out_descs` to `std::vector<VirtqDesc>` and use `VirtqChain::ScatterToDescs(...)` in `ExecuteAsyncJob`.
  - `src/devices/virtio_net.cpp`: delete `WriteSpanToChain`; use `chain.TotalWritableBytes()` + `chain.ScatterWritableSpans(...)` in `DeliverOneRxFrame` and `chain.GatherReadable(...)` in `ProcessTx`.
  - `src/devices/virtio_console.cpp`: use `chain.StreamReadable(...)` in `ProcessTx`; in `DrainRx`, stage up to `min(rx_buffer_.size(), chain.TotalWritableBytes())` into a fixed stack buffer (`<= kMaxRxBufferBytes`), call `chain.ScatterWritable(...)`, and pop ONLY `written` bytes from `rx_buffer_` (preserving exact rollback-on-DMA-failure invariant!).
  - `src/devices/virtio_blk.cpp`: use `chain.SumBytes(1, size - 1, is_read, kMaxRequestBytes, total_bytes)` in `ExecuteBlkIoSync` and reuse `VirtqChain::ScatterToDescs` (or shared slice scatter) for async read writeback while keeping sync `ExecuteBlkIoSync` and `VirtioRngBackend` zero-copy in-place.

- [ ] **Step 3: Add unit tests in `tests/unit/test_devices.cpp`**
  - Test `VirtqChain::Partition` (ordering violation, readable overflow rejection, writable saturation at cap), `SumBytes` (direction mismatch & overflow), `GatherReadable` (multi-desc gather, cap rejection, DMA failure), `StreamReadable` (4 KiB chunking, cap truncation, `UINT64_MAX` overflow guard), and `ScatterWritable` / `ScatterWritableSpans` / `ScatterToDescs` (multi-span scatter, partial DMA failure `out_written`, `UINT64_MAX` overflow guard).

- [ ] **Step 4: Format, verify, and commit**
  - `clang-format --dry-run --Werror` on all modified files.
  - `python3 scripts/check_include_dag.py --verbose` (0 violations).
  - `cmake --build --preset default --parallel && ctest --preset default --output-on-failure --timeout 120 -j 8`.
  - Commit: `refactor(devices): add bounded VirtqChain scatter/gather helpers and deduplicate loops`

---

### Task 3: Extract Shared `VirtioAsyncDispatcher` for `VirtioBlkBackend` & `VirtioFsBackend`

**Files:**
- Create: `src/devices/virtio_async_dispatcher.hpp`
- Create: `src/devices/virtio_async_dispatcher.cpp`
- Modify: `CMakeLists.txt` (add `src/devices/virtio_async_dispatcher.cpp` to `prism_devices`)
- Modify: `src/devices/virtio_blk.hpp` & `src/devices/virtio_blk.cpp`
- Modify: `src/devices/virtio_fs.hpp` & `src/devices/virtio_fs.cpp`
- Modify: `tests/unit/test_devices.cpp`

**Interfaces:**
- Consumes: `AsyncIoPool`, `VirtioMmioDevice`, `VirtioTransportAccess`, `VirtqChain`.
- Produces: `class VirtioAsyncDispatcher` (`kMaxQueues = 4U`, `IsAttached`, `ResetGen`, `Attach(..., on_drained)`, `Detach(on_drained)`, `BeginReset`, `Drain(on_drained)`, `DrainQueue`, `CompleteOnTransport`).

- [ ] **Step 1: Create `src/devices/virtio_async_dispatcher.{hpp,cpp}` and register in `CMakeLists.txt`**
  - Implement non-template `VirtioAsyncDispatcher(size_t num_queues)` owning `pool_`, `transport_`, `capacity_watcher_id_`, `redrain_queue_fn_`, `reset_gen_`, `pending_redrain_[kMaxQueues]`, `mu_`, `drain_cv_`, `in_flight_`.
  - Enforce lock order `VirtioMmioDevice::mu_ -> VirtioAsyncDispatcher::mu_` (never reversed).
  - In `Detach(on_drained)`: unregister capacity watcher, clear all `pending_redrain_`, call `Drain(on_drained)`, clear `pool_`/`transport_`/`redrain_queue_fn_`.
  - In `CompleteOnTransport`: re-check `reset_gen_ != expected_gen`, run `writeback_fn(access)`, preserve `if (access.PushUsed(queue_idx, head_idx, bytes_written)) { access.RaiseUsedIrq(); }`, and re-drain `queue_idx` if `pending_redrain_[queue_idx]` is set.

- [ ] **Step 2: Refactor `VirtioBlkBackend` and `VirtioFsBackend` to compose `VirtioAsyncDispatcher`**
  - Declare `VirtioAsyncDispatcher dispatcher_;` as the **last** member in both classes.
  - Explicitly call `dispatcher_.Detach(on_drained)` at the top of `~VirtioBlkBackend()` (before `CloseFileLocked()`) and `~VirtioFsBackend()` (before `server_` destroys).
  - In `VirtioBlkBackend`:
    - Keep leaf `flush_mu_`/`flush_cv_`/`next_write_seq_`/`active_write_seqs_` (never nested with `dispatcher_.mu_`).
    - In `OnReset()`: call `dispatcher_.BeginReset()`, then **acquire `std::lock_guard<std::mutex> lock(flush_mu_)` around `flush_cv_.notify_all()`** (eliminating lost-wakeup deadlocks on `VIRTIO_BLK_T_FLUSH`!).
    - Pass `[this] { std::lock_guard lock(flush_mu_); active_write_seqs_.clear(); }` as `on_drained` to `Drain` / `Attach` / `Detach`.
  - In `VirtioFsBackend`:
    - Keep `needs_server_reset_`; `OnReset()` calls `dispatcher_.BeginReset()` and sets `needs_server_reset_ = true` (or calls `server_->Reset()` immediately if `!dispatcher_.IsAttached()`).
    - Pass `[this] { if (needs_server_reset_.exchange(false, std::memory_order_acq_rel)) server_->Reset(); }` as `on_drained` to `Drain` / `Attach` / `Detach`.

- [ ] **Step 3: Add unit test in `tests/unit/test_devices.cpp`**
  - Direct test covering `VirtioAsyncDispatcher` backpressure capacity-watcher redrain, stale `reset_gen_` completion drop, and `VirtioBlkBackend` flush-barrier `OnReset()` wakeup under queued writes (verifying zero deadlock).

- [ ] **Step 4: Format, verify, and commit**
  - `clang-format --dry-run --Werror` on all created/modified files.
  - `python3 scripts/check_include_dag.py --verbose` (0 violations).
  - `cmake --preset default -DPRISM_WARNINGS_AS_ERRORS=ON && cmake --build --preset default --parallel && ctest --preset default --output-on-failure --timeout 120 -j 8`.
  - Commit: `refactor(devices): extract VirtioAsyncDispatcher shared by VirtioBlk and VirtioFs`

---

### Task 4: Whole-Branch Final Review & 4-Preset Verification Matrix

- [ ] **Step 1: Dispatch Whole-Branch Final Reviewer (`pro`)** auditing all Track 6B commits against spec and plan.
- [ ] **Step 2: Run full verification matrix**:
  - `python3 scripts/check_include_dag.py --verbose`
  - `python3 scripts/gen_decoder.py --input src/frontend/rv64_isa.def --validate-only` & `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v`
  - Repo-wide `clang-format --dry-run --Werror` across `src/` and `tests/`
  - All 4 CMake presets (`default`, `debug`, `asan-ubsan`, `tsan`) with `-DPRISM_WARNINGS_AS_ERRORS=ON` and `ctest --output-on-failure --timeout 120 -j 8`
  - Clean `git status --short`.
