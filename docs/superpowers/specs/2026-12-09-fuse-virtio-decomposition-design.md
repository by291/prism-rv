# `FuseServer` & VirtIO Decomposition and Deduplication Design

**Date:** 2026-12-09
**Scope:** Track 6B — Decompose `FuseServer` (`src/fs/`) into `FuseCodec`, `SandboxInodeTable` (with `unordered-dense` O(1) `(parent_id, name)` index), and `FuseHandleTable` (with an independent mutex and lock-free `OPENDIR` snapshotting); deduplicate VirtIO async orchestration into shared `VirtioAsyncDispatcher` and bounded scatter/gather descriptor helpers on `VirtqChain` (`src/devices/`).

---

## 1. Intent & Why

Two remaining subsystems still combine unrelated responsibilities and duplicate complex state machines:

1. **`FuseServer` (`src/fs/fuse_server.hpp` 260L / `src/fs/fuse_server.cpp` 2,077L)**:
   - Mixes FUSE v7.31 wire parsing/reply serialization, sandboxed inode/anchor lifecycle, open file/dir handle management, and all 25 opcode handlers in one 2,077-line file.
   - **O(N) inode scans**: `DetachChildLink` (`fuse_server.cpp:464–485`) and `MoveChildLink` (`487–511`) scan the entire `inodes_` map linearly on every unlink and twice on every rename because no `(parent_id, name) -> nodeid` secondary index exists.
   - **Coarse global lock (`state_mu_`)**: `HandleOpendir` (`1831–1930`) holds `state_mu_` across `fdopendir`, the entire `::readdir` + `::fstatat` loop, and `::closedir`, stalling concurrent `READ`/`WRITE`/`FSYNC` handle lookups, `FLUSH`/`RELEASE`/`READDIR`, and inode metadata requests across every `AsyncIoPool` worker. `HandleRelease`/`HandleReleasedir` also invoke `::close(fd)` under `state_mu_`.
2. **VirtIO devices (`src/devices/`)**:
   - **Duplicated async state machine (~310L duplicated)**: `VirtioBlkBackend` (`virtio_blk.cpp:46–81, 339–627`) and `VirtioFsBackend` (`virtio_fs.cpp:92–130, 176–356`) duplicate the exact same `AsyncIoPool` reservation/cancellation loop, `capacity_watcher_id_` registration & re-drain logic, `reset_gen_` stale-completion guard, `in_flight_` + `drain_cv_` shutdown barrier, and `WithLockedAccess` completion/redrain wrapper.
   - **Duplicated descriptor-chain scatter/gather loops**: 10 hand-written descriptor-chain loops across `virtio_blk.cpp`, `virtio_fs.cpp`, `virtio_console.cpp`, `virtio_net.cpp`, and `virtio_rng.cpp` independently re-implement VirtIO 1.2 §2.7.5 readable-before-writable partitioning, overflow-safe length capping, and DMA scatter/gather cursor arithmetic.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. Extract `FuseCodec` (`src/fs/fuse_codec.{hpp,cpp}`) encapsulating FUSE v7.31 request header/POD/C-string decoding, dirent/direntplus packing, `HostDirentTypeToLinux`, and reply builders.
2. Extract `SandboxInodeTable` (`src/fs/sandbox_inode_table.{hpp,cpp}`) backed by `ankerl::unordered_dense::map` (linking `unordered_dense::unordered_dense` into `prism_fs`) with an O(1) heterogeneous-lookup `(parent_id, name) -> nodeid` index (`child_to_nodeid_`), eliminating all O(N) scans in `DetachChildLink` and `MoveChildLink` while preserving every Track 1 sandbox confinement, host `(dev, ino)` recycling, same-path rename, and pre-syscall capacity invariant.
3. Extract `FuseHandleTable` (`src/fs/fuse_handle_table.{hpp,cpp}`) with its own dedicated `mu_` (strict global lock order: `inode_mu_` -> `handle_table_.mu_`, never reversed), returning `std::shared_ptr<OwnedFd>` safely across concurrent `RELEASE`, closing fds outside locks, storing `DirHandle` snapshots as `std::shared_ptr<const std::vector<DirSnapEntry>>` so `READDIR` runs lock-free, and executing `OPENDIR`'s `fdopendir`/`readdir`/`fstatat`/`closedir` snapshot scan **completely outside both locks**.
4. Add bounded, overflow-safe scatter/gather helpers on `VirtqChain` (`src/devices/virtio_mmio.{hpp,cpp}`): `Partition`, `TotalReadableBytes`, `TotalWritableBytes`, `GatherReadable`, `StreamReadable`, `ScatterWritable` (single-span and multi-span), and static `ScatterToDescs`, retiring hand-written loops across `virtio_fs.cpp`, `virtio_net.cpp`, `virtio_console.cpp`, and `virtio_blk.cpp` while preserving every OOM cap and `VirtioConsole` RX DMA-failure rollback invariant.
5. Extract non-template `VirtioAsyncDispatcher` (`src/devices/virtio_async_dispatcher.{hpp,cpp}`) shared by `VirtioBlkBackend` and `VirtioFsBackend`, deduplicating pool attachment/detachment, capacity-watcher redraining, `TryReserve`/`PopAvail`/`CancelReservation`/`SubmitReserved`, `reset_gen_` guarding, `in_flight_` drain barriers, and `WithLockedAccess` completion writeback.

### Non-Goals
- **Changing `FuseServer` public API** (`Create`, `HandleRequest`, `Reset`, `Config`, `Limits`, `IsInitialized`, `LiveInodeCount`, `OpenFileHandleCount`, `OpenDirHandleCount`, `FuseServerLimits`): all callers (`VirtioFsBackend`, `VirtBoard`, `test_virtio_fs.cpp`, `test_machine_components.cpp`) remain source-compatible.
- **Adding intermediate copy buffers to zero-copy in-place VirtIO paths**: `VirtioBlkBackend::ExecuteBlkIoSync` and `VirtioRngBackend::OnQueueNotify` keep direct `DramHostPtr` + `NotifyCodePages` zero-copy access (using `VirtqChain`'s overflow-safe length sum helper where applicable).
- **Changing `AsyncIoPool` API** (`src/devices/async_io_pool.{hpp,cpp}`): stays untouched.
- **Adding new FUSE opcodes or VirtIO device features**: pure structural refactor + O(1) index & lock-contention improvements.

### Anti-Goals
- Do **not** invert lock order between `FuseServer::inode_mu_` and `FuseHandleTable::mu_` (zero deadlock possibility under TSan).
- Do **not** hold raw `InodeEntry*` pointers across `ankerl::unordered_dense::map` insertions/erasures (always re-lookup by `nodeid` or copy scalar fields like `dir_fd` before mutating `inodes_`).
- Do **not** return raw `int fd` from `FuseHandleTable` across unlock boundaries (always return `std::shared_ptr<OwnedFd>` so concurrent `RELEASE`/`Reset` can never close an fd still in use).
- Do **not** violate `scripts/check_include_dag.py` (`fs -> core`, `devices -> core, fs, mmu`; no forbidden third-party headers in `.hpp`).

---

## 3. Constraints

1. **Include-DAG & Header Hygiene (`scripts/check_include_dag.py`)**:
   - New `src/fs/*` files stay in Layer 1 (`fs -> core`); `<ankerl/unordered_dense.h>` is explicitly permitted in `.hpp`.
   - New `src/devices/*` files stay in Layer 2 (`devices -> core, fs, mmu`).
   - `<dirent.h>` and `<unistd.h>` / POSIX syscall headers stay confined to `.cpp` files where practical.
2. **CMake Wiring (`CMakeLists.txt`)**:
   - `prism_fs` links `PUBLIC unordered_dense::unordered_dense` (if `sandbox_inode_table.hpp` / `fuse_handle_table.hpp` include `<ankerl/unordered_dense.h>` and are included by `fuse_server.hpp`, matching `prism_jit`).
   - New `.cpp` files registered explicitly in `prism_fs` and `prism_devices`.
3. **Security & Confinement Invariants (`FuseServer`)**:
   - All Track 1 fixes must remain 100% intact: self-rename anchor preservation (`mv a a` / hardlink `ln a b; mv a b`), `HandleWrite` `pwrite == 0` loop guard, `max_open_handles` / `max_open_dir_inodes` / `max_live_inodes` / `max_total_dir_snapshot_bytes` enforcement, `RENAME_NOREPLACE` atomic syscall (`renameatx_np` / `renameat2`), and root `.`/`..` confinement (`fstatat` never called on `.`/`..`).
4. **Compiler Warnings & Sanitizers**:
   - Zero warnings under `-DPRISM_WARNINGS_AS_ERRORS=ON` across `default`, `debug`, `asan-ubsan`, and `tsan`, with `ctest --output-on-failure --timeout 120 -j 8` 100% green.

---

## 4. Approaches Considered

### 4.1 `FuseServer` Lock Architecture

| Approach | Description | Trade-offs |
|---|---|---|
| **Two-lock hierarchy (`inode_mu_` -> `handle_table_.mu_`) + lock-free `OPENDIR` snapshot & `READDIR` (Selected)** | `FuseHandleTable` owns `mu_`; `FuseServer` owns `inode_mu_`. Data-path ops (`READ`/`WRITE`/`FSYNC`/`FSYNCDIR`), `FLUSH`/`RELEASE`/`RELEASEDIR`, and plain `READDIR` touch only `handle_table_.mu_`. `OPENDIR` duplicates `dir_fd` under `inode_mu_`, runs `fdopendir`/`readdir`/`fstatat`/`closedir` completely lock-free, then commits under `handle_table_.mu_`. | Eliminates `OPENDIR` blocking all handle/metadata ops and eliminates `::close(fd)` under locks; simple, provably deadlock-free 2-lock order; 100% TSan-clean. |
| **Single `std::shared_mutex` on `FuseServer` (Rejected)** | Replace `state_mu_` with reader/writer lock. | Still blocks all `OPENDIR`s against any metadata mutation (`LOOKUP`/`CREATE`/`UNLINK`) and still couples handle table lifetime to inode mutations. |

### 4.2 `VirtioAsyncDispatcher` Shape

| Approach | Description | Trade-offs |
|---|---|---|
| **Non-template `VirtioAsyncDispatcher` with fixed `kMaxQueues = 4` array (Selected)** | Compiled once in `src/devices/virtio_async_dispatcher.{hpp,cpp}`; accepts `size_t num_queues` (`1` for `VirtioBlk`, `2` for `VirtioFs`) and small callback hooks for queue preparation, writeback, and post-drain cleanup. | Zero template boilerplate in headers, single compiled unit, easy to read and reuse for any future async VirtIO device (e.g., VirtIO-GPU/SCSI). |
| **CRTP / templated base class (Rejected)** | `VirtioBlkBackend : public VirtioAsyncDeviceBase<VirtioBlkBackend, 1>`. | Mixes inheritance with `VirtioDeviceBackend` virtual hierarchy and forces all async state-machine implementation into headers. |

---

## 5. Detailed Design

### 5.1 `FuseCodec` (`src/fs/fuse_codec.hpp` & `src/fs/fuse_codec.cpp`)

Stateless FUSE v7.31 wire helpers in `namespace prism::fuse_codec`:
- `template <typename T> bool ReadPod(std::span<const uint8_t> buf, size_t offset, T& out) noexcept;`
- `bool ExtractCString(std::span<const uint8_t> buf, size_t& offset, std::string_view& out) noexcept;`
- `bool ParseInHeader(std::span<const uint8_t> in_bytes, fuse::FuseInHeader& out_hdr, std::span<const uint8_t>& out_body) noexcept;`
- `void WriteErrorReply(std::vector<uint8_t>& out_buf, uint64_t unique, int32_t linux_err);`
- `void WritePayloadReply(std::vector<uint8_t>& out_buf, uint64_t unique, std::span<const uint8_t> payload);`
- `template <typename T> void WriteStructReply(std::vector<uint8_t>& out_buf, uint64_t unique, const T& body);`
- `constexpr size_t DirentRecordSize(size_t name_len) noexcept;` / `constexpr size_t DirentplusRecordSize(size_t name_len) noexcept;` (used by `HandleReaddir(plus=true)` to check payload fit **before** calling `LookupOrInsertChild`, preventing leaked `nlookup` on buffer overflow).
- `bool AppendDirent(std::vector<uint8_t>& payload, size_t max_payload, uint64_t ino, uint64_t next_off, uint32_t d_type, std::string_view name);`
- `bool AppendDirentplus(std::vector<uint8_t>& payload, size_t max_payload, const fuse::FuseEntryOut& entry, uint64_t dirent_ino, uint64_t next_off, uint32_t d_type, std::string_view name);` (explicit `dirent_ino` preserves `.`/`..` confinement and cap-saturation fallback where `entry == {}` while `dp.dirent.ino == item.host_ino`).
- `uint32_t HostDirentTypeToLinux(unsigned char d_type) noexcept;` (implemented in `.cpp`, keeping `<dirent.h>` out of `.hpp`).

### 5.2 `SandboxInodeTable` (`src/fs/sandbox_inode_table.hpp` & `src/fs/sandbox_inode_table.cpp`)

Encapsulates all inode storage, `(dev, ino)` deduplication, O(1) `(parent_id, name)` lookup, sandboxed anchor resolution, and capacity guards (caller holds `FuseServer::inode_mu_`):
- **Types**:
  - `HostInoKey { dev_t dev; ino_t ino; }` + `HostInoKeyHash` (with `using is_avalanching = void;` for `unordered_dense`).
  - `ParentLink { uint64_t parent_id; std::string name; }`.
  - `ParentChildKey { uint64_t parent_id; std::string name; }` + `ParentChildKeyView { uint64_t parent_id; std::string_view name; }` with transparent `ParentChildKeyHash` / `ParentChildKeyEqual` (`using is_transparent = void;`) so `child_to_nodeid_.find(ParentChildKeyView{parent_id, name})` performs **zero heap allocations**.
  - `InodeEntry { uint64_t nodeid; HostInoKey host_key; bool is_dir; int dir_fd; std::vector<ParentLink> links; uint64_t nlookup; }`.
- **Backing maps (all `ankerl::unordered_dense::map`)**:
  - `inodes_` (`uint64_t -> InodeEntry`)
  - `host_ino_to_nodeid_` (`HostInoKey -> uint64_t`)
  - `child_to_nodeid_` (`ParentChildKey -> uint64_t`) — **O(1) secondary index for non-directory links!**
- **Pointer-stability invariant**: Because `ankerl::unordered_dense::map` invalidates element pointers on `emplace`/`erase`, internal mutations (`LookupOrInsertChild`, `DetachChildLink`, `MoveChildLink`, `DecrementLookup`) ALWAYS copy needed scalars (`parent_dir_fd`, `nodeid`) before mutating `inodes_` and re-lookup by `nodeid` afterwards.
- **Public API**:
  - `SandboxInodeTable(int root_fd, HostInoKey root_key, FuseServerLimits limits)` (`root_fd_` owned by `FuseServer` or `SandboxInodeTable`, preserved across `Reset()`).
  - `~SandboxInodeTable()` (closes all non-root `dir_fd`s; `root_fd_` closed cleanly on destruction).
  - `void Reset();` (closes all non-root `dir_fd`s, clears all 3 maps, re-inserts `kRootNodeId`).
  - `static bool IsValidSingleComponent(std::string_view name) noexcept;`
  - `int32_t CheckNewInodeCapacity(bool is_dir) const noexcept;`
  - `bool IsReusableCachedInode(const struct stat& st) const noexcept;`
  - `InodeEntry* Find(uint64_t nodeid) noexcept;` / `const InodeEntry* Find(uint64_t nodeid) const noexcept;`
  - `InodeEntry* FindDir(uint64_t nodeid, int32_t& out_err) noexcept;`
  - `bool ResolveNonDirAnchor(const InodeEntry& inode, int& out_parent_fd, std::string& out_name) const;`
  - `int32_t LookupOrInsertChild(uint64_t parent_id, std::string_view name, fuse::FuseEntryOut& out_entry);` (if `child_to_nodeid_` already maps `(parent_id, name) -> old_nodeid` and either the new entry is a directory or `old_nodeid != nodeid`, detaches the stale `(parent_id, name)` link from `old_nodeid` first so external host replacements never leave orphaned links; inserts `(parent_id, name) -> nodeid` for non-dir entries).
  - `void DetachChildLink(uint64_t parent_id, std::string_view name);` (**O(1)** via `child_to_nodeid_`, removing the link from `entry.links` and erasing `host_ino_to_nodeid_` if `links` becomes empty!)
  - `void MoveChildLink(uint64_t old_parent_id, std::string_view old_name, uint64_t new_parent_id, std::string_view new_name);` (**O(1)**: if `(old_parent_id, old_name)` and `(new_parent_id, new_name)` map to the same `nodeid` — same path or two hardlinks to the same inode — returns immediately as a POSIX no-op preserving both links; otherwise runs O(1) `DetachChildLink(new_parent_id, new_name)` + O(1) erase `(old_parent_id, old_name)` + update `entry.links` + insert `(new_parent_id, new_name) -> nodeid`!)
  - `void EraseDirHostMapping(HostInoKey key) noexcept;` (for `rmdir` / directory overwrite)
  - `void DecrementLookup(uint64_t nodeid, uint64_t nlookup);` (when evicting `nodeid`, also cleans up every remaining `ParentLink` in `child_to_nodeid_` pointing to `nodeid`, closes non-root `dir_fd`, decrements `open_dir_inodes_`, and erases `host_ino_to_nodeid_` if pointing to `nodeid`).
  - `size_t LiveInodeCount() const noexcept;` / `size_t ChildIndexSize() const noexcept;` (for unit-test verification!).

### 5.3 `FuseHandleTable` (`src/fs/fuse_handle_table.hpp` & `src/fs/fuse_handle_table.cpp`)

Thread-safe open file & directory handle registry with its **own internal `mutable std::mutex mu_;`**:
- **Types**:
  - `OwnedFd` (RAII `int fd` closed in `~OwnedFd()`, held via `std::shared_ptr<OwnedFd>`).
  - `DirSnapEntry { std::string name; uint64_t host_ino; uint32_t d_type; }`.
  - `FileHandle { std::shared_ptr<OwnedFd> fd; uint64_t nodeid; }`.
  - `DirHandle { std::shared_ptr<OwnedFd> dir_fd; uint64_t nodeid; std::shared_ptr<const std::vector<DirSnapEntry>> entries; size_t snapshot_bytes; }`.
- **Backing maps & reservation / generation state**: `ankerl::unordered_dense::map<uint64_t, FileHandle> file_handles_`, `ankerl::unordered_dense::map<uint64_t, DirHandle> dir_handles_`, `next_fh_ = 1ULL`, `reserved_handles_ = 0U` (counted against `limits_.max_open_handles`), `total_dir_snapshot_bytes_ = 0U`, `reset_gen_ = 0ULL` (bumped under `mu_` on `Reset()`).
- **RAII handle-slot reservation (`HandleSlotReservation`)**:
  - Eliminates TOCTOU `-EMFILE` failures in `HandleOpen`, `HandleCreate`, and `HandleOpendir` after host `openat(..., O_CREAT | O_TRUNC)` or `LookupOrInsertChild`!
  - `TryReserveSlot(bool require_dir_snapshot_headroom)` atomically checks `file_handles_.size() + dir_handles_.size() + reserved_handles_ < limits_.max_open_handles` (and if `require_dir_snapshot_headroom`, also checks `total_dir_snapshot_bytes_ < limits_.max_total_dir_snapshot_bytes`), increments `reserved_handles_`, and returns an RAII `HandleSlotReservation` that automatically decrements `reserved_handles_` on scope exit if not committed.
- **Strict lock ordering**: `FuseServer::inode_mu_` -> `FuseHandleTable::mu_` (NEVER reversed). `FuseHandleTable` never calls back into `SandboxInodeTable` or `FuseServer`.
- **Deferred fd closing**: `ReleaseFile`, `ReleaseDir`, and `Reset` move `std::shared_ptr<OwnedFd>` handles into local variables destroyed **after** releasing `mu_` so `::close(fd)` never runs while holding `mu_`.
- **Mandatory `nodeid` ownership enforcement**: Every handle lookup/release method requires `(uint64_t fh, uint64_t nodeid)` and rejects mismatches with `-EBADF` without mutating or closing the handle (preserving Track 1's `FhNodeidMismatchRejectedAcrossAllHandleOpcodesAndDirGetattrFhWorks` security invariant).
- **Public API (all internally synchronized by `mu_`)**:
  - `explicit FuseHandleTable(FuseServerLimits limits) noexcept;`
  - `uint64_t ResetGen() const noexcept;` (captured under `inode_mu_` before lock-free `OPENDIR` scan)
  - `int32_t TryReserveSlot(HandleSlotReservation& out_slot, bool require_dir_snapshot_headroom = false);` (returns `0`, `-EMFILE`, or `-ENOMEM`)
  - `uint64_t CommitFileHandle(HandleSlotReservation& slot, std::shared_ptr<OwnedFd> fd, uint64_t nodeid);` (cannot fail once slot is reserved!)
  - `int32_t CommitDirHandle(HandleSlotReservation& slot, uint64_t expected_reset_gen, std::shared_ptr<OwnedFd> keep_fd, uint64_t nodeid, std::vector<DirSnapEntry> entries, size_t snapshot_bytes, uint64_t& out_fh);` (under `mu_`: rejects stale post-`Reset()`/`FUSE_DESTROY` scan with `-ESTALE` if `reset_gen_ != expected_reset_gen`, enforces `total_dir_snapshot_bytes_ + snapshot_bytes <= limits_.max_total_dir_snapshot_bytes` returning `-ENOMEM` on overflow, else commits and consumes `slot`!)
  - `std::shared_ptr<OwnedFd> GetFileFd(uint64_t fh, uint64_t nodeid) const;` (for `READ`, `WRITE`, `FSYNC`, `GETATTR`, `SETATTR`)
  - `std::shared_ptr<OwnedFd> GetDirFd(uint64_t fh, uint64_t nodeid) const;` (for `FSYNCDIR`, `GETATTR`, `SETATTR`)
  - `std::shared_ptr<OwnedFd> FindOpenFdForNode(uint64_t nodeid) const;` (returns `std::shared_ptr<OwnedFd>` — safe across concurrent `RELEASE`!)
  - `bool HasFileHandle(uint64_t fh, uint64_t nodeid) const;` (for `FLUSH`)
  - `std::shared_ptr<const std::vector<DirSnapEntry>> GetDirSnapshot(uint64_t fh, uint64_t nodeid) const;` (returns immutable shared snapshot so both `READDIR` and `READDIRPLUS` iterate completely lock-free of `handle_table_.mu_`!)
  - `bool ReleaseFile(uint64_t fh, uint64_t nodeid);` (validates `nodeid`, moves `OwnedFd` out before unlocking so `::close` runs unlocked)
  - `bool ReleaseDir(uint64_t fh, uint64_t nodeid);` (validates `nodeid`, decrements `total_dir_snapshot_bytes_`, moves `OwnedFd` + snapshot out before unlocking)
  - `void Reset();` (bumps `reset_gen_`, moves all handles out into locals, clears maps & `total_dir_snapshot_bytes_`, resets `next_fh_ = 1`, unlocks, then closes fds)
  - `size_t OpenFileHandleCount() const noexcept;` / `size_t OpenDirHandleCount() const noexcept;`
  - `size_t TotalDirSnapshotBytes() const noexcept;` (for testing!)

#### Lock-Free `HandleOpendir` & `HandleReaddir` Flow in `FuseServer`
- **`HandleRequest` routing**:
  - **Handle-only / lock-free opcodes (NEVER take `inode_mu_`!)**: `READ`, `WRITE`, `FSYNC`, `FSYNCDIR`, `SYNCFS`, `INTERRUPT`, `FLUSH`, `RELEASE`, `RELEASEDIR`, `READDIR` (`plus == false`), and `OPENDIR`:
    1. `OPENDIR` reserves a handle slot via `handle_table_.TryReserveSlot(slot, /*require_dir_snapshot_headroom=*/true)` (outside `inode_mu_`).
    2. Acquires `inode_mu_` ONLY to verify `FindDir(hdr.nodeid)`, capture `expected_gen = handle_table_.ResetGen()` (`inode_mu_` -> `handle_table_.mu_`), open an **independent open file description** `scan_fd = ::openat(inode->dir_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC)` (preventing concurrent `OPENDIR`s on the same directory from racing on a shared kernel directory stream offset!), and duplicate `keep_fd = ::fcntl(inode->dir_fd, F_DUPFD_CLOEXEC, 0)`, then immediately releases `inode_mu_`.
    3. **COMPLETELY LOCK-FREE**: runs `::fdopendir(scan_fd)`, the entire `::readdir` + `::fstatat(keep_fd, de->d_name, ...)` loop (using our owned `keep_fd`, NEVER `inode->dir_fd`, and bounding the single snapshot at `limits_.max_total_dir_snapshot_bytes`), and `::closedir(dir)`.
    4. Commits under `handle_table_.mu_` via `handle_table_.CommitDirHandle(slot, expected_gen, ...)`, rejecting stale post-reset scans with `-ESTALE` and total-snapshot-budget overflows with `-ENOMEM`!
  - **`READDIRPLUS` (`plus == true`)**:
    1. Calls `handle_table_.GetDirSnapshot(in.fh, hdr.nodeid)` (acquires & releases `handle_table_.mu_` ONLY).
    2. Acquires `inode_mu_`: for each entry, checks `fuse_codec::DirentplusRecordSize(item.name.size()) <= max_payload - payload.size()` **before** calling `inodes_.LookupOrInsertChild` (zero leaked `nlookup`), and appends via `fuse_codec::AppendDirentplus(..., item.host_ino, ...)`.
  - **Metadata opcodes (`INIT`, `DESTROY`, `LOOKUP`, `FORGET`, `BATCH_FORGET`, `GETATTR`, `SETATTR`, `READLINK`, `SYMLINK`, `MKNOD`, `MKDIR`, `UNLINK`, `RMDIR`, `RENAME`, `RENAME2`, `LINK`, `OPEN`, `CREATE`, `STATFS`, `ACCESS`)**: acquire `inode_mu_` (and where needed call `handle_table_.*` under `inode_mu_`, strictly obeying `inode_mu_` -> `handle_table_.mu_`).
    - `HandleOpen` and `HandleCreate` reserve a `HandleSlotReservation` via `handle_table_.TryReserveSlot(slot)` **before** calling `::openat` or `LookupOrInsertChild` (zero orphan files, zero leaked `nlookup`, zero spurious `O_TRUNC`!).
    - `HandleSetattr`: when `FATTR_FH` is set, pins `std::shared_ptr<OwnedFd>` once up front and passes that already-pinned fd (or `inode->dir_fd` for directories) to the trailing `::fstat` instead of re-querying `handle_table_` (eliminating any race with concurrent lock-free `RELEASE`/`RELEASEDIR`!).
  - `initialized_` becomes `std::atomic<bool> initialized_{false}` so `IsInitialized()` is lock-free and race-free under TSan.
  - `StatInode` keeps its `std::shared_ptr<OwnedFd>` alive across `::fstat`.

### 5.4 Bounded `VirtqChain` Scatter/Gather Helpers (`src/devices/virtio_mmio.{hpp,cpp}`)

Add to `src/devices/virtio_mmio.hpp` (implementing non-template methods in `src/devices/virtio_mmio.cpp`):
```cpp
// Result of partitioning a VirtIO descriptor chain into readable prefix
// `descs[0..write_start-1]` and writable suffix `descs[write_start..size-1]`.
struct VirtqDescriptorPartition {
  size_t write_start = 0U;
  size_t total_readable = 0U;
  size_t total_writable = 0U;
};
```
Methods on `VirtqChain`:
1. **`bool Partition(size_t max_readable_bytes, size_t max_writable_bytes, VirtqDescriptorPartition& out) const noexcept;`**
   - Enforces VirtIO 1.2 §2.7.5 readable-before-writable ordering (returns `false` if a readable descriptor follows a writable one).
   - Overflow-safe check on readable total: returns `false` if readable sum exceeds `max_readable_bytes`.
   - Overflow-safe **saturation** of `out.total_writable` at `max_writable_bytes` (preserving `VirtioFs`'s exact huge-descriptor OOM guard).
2. **`bool SumBytes(size_t start_idx, size_t end_idx, bool expect_writable, size_t max_bytes, size_t& out_total) const noexcept;`**
   - Overflow-safe byte sum over a descriptor slice `descs[start_idx..end_idx)` verifying every descriptor has `((flags & kDescFlagWrite) != 0) == expect_writable` and total `<= max_bytes` (reused by `VirtioBlk` sync & async request validation).
3. **`size_t TotalWritableBytes(size_t start_idx = 0U) const noexcept;`**
   - Overflow-safe saturating sum of writable descriptor lengths from `start_idx` (reused by `VirtioNet` RX capacity check and `VirtioConsole` RX drain).
4. **`bool GatherReadable(const VirtioTransportAccess& transport, std::vector<uint8_t>& dst, size_t max_bytes, size_t start_idx = 0U, size_t end_idx = SIZE_MAX) const;`**
   - Validates total readable bytes `<= max_bytes` (overflow-safe), resizes `dst`, reads all non-empty readable descriptors in `[start_idx, min(end_idx, descs.size()))` via `transport.DmaRead`. Returns `false` (clearing `dst`) if cap exceeded or any `DmaRead` fails.
5. **`template <typename SinkFn> size_t StreamReadable(const VirtioTransportAccess& transport, size_t max_bytes, SinkFn&& sink, bool& dma_ok) const;`** (header template in `virtio_mmio.hpp`)
   - Streams readable descriptors in 4 KiB stack chunks up to `max_bytes` (zero heap allocation, guards `desc.addr > UINT64_MAX - offset`), invoking `sink(std::span<const uint8_t>)` per chunk and stopping cleanly at `max_bytes` or DMA error (`dma_ok = false`).
6. **`bool ScatterWritable(VirtioTransportAccess& transport, std::span<const uint8_t> src, size_t& out_written, size_t start_idx = 0U, size_t end_idx = SIZE_MAX) const;`**
   - Scatters `src` across non-empty writable descriptors in `[start_idx, min(end_idx, descs.size()))` with `desc.addr > UINT64_MAX - offset` guard; sets `out_written` to bytes actually committed before stopping or failing DMA.
7. **`bool ScatterWritableSpans(VirtioTransportAccess& transport, std::span<const std::span<const uint8_t>> spans, size_t& out_written, size_t start_idx = 0U, size_t end_idx = SIZE_MAX) const;`**
   - Multi-span cursor scatter (e.g., `{net_hdr, frame_payload}` for `VirtioNet`, avoiding an extra temporary buffer copy) across consecutive writable descriptors with `desc.addr + desc_off` overflow protection!
8. **`static bool ScatterToDescs(VirtioTransportAccess& transport, std::span<const VirtqDesc> descs, std::span<const uint8_t> src, size_t& out_written);`**
   - Shared helper used by `ScatterWritable` AND by `VirtioFsBackend::ExecuteAsyncJob` / `VirtioBlkBackend::ExecuteAsyncJob` over pre-captured `std::vector<VirtqDesc>` slices!

#### Device Adoption
- **`src/devices/virtio_fs.cpp`**: `PartitionDescriptors` -> `chain.Partition(...)`; sync & async gather -> `chain.GatherReadable(...)`; sync scatter -> `chain.ScatterWritable(...)`; async scatter -> `VirtqChain::ScatterToDescs(...)` (changing `AsyncFsJob::out_descs` to `std::vector<VirtqDesc>` with `flags = kDescFlagWrite`!).
- **`src/devices/virtio_net.cpp`**: deletes `WriteSpanToChain` (32 lines); `DeliverOneRxFrame` uses `chain.TotalWritableBytes()` + `chain.ScatterWritableSpans(transport, spans, written)`; `ProcessTx` uses `chain.GatherReadable(transport, tx_scratch_, max_bytes)`.
- **`src/devices/virtio_console.cpp`**: `ProcessTx` uses `chain.StreamReadable(transport, kMaxTxBytesPerChain, ..., dma_ok)`; `DrainRx` copies `min(rx_buffer_.size(), chain.TotalWritableBytes())` into a stack buffer (`<= kMaxRxBufferBytes = 4096`), calls `chain.ScatterWritable(transport, chunk, written)`, and pops **only `written` bytes** from `rx_buffer_` (exact rollback-on-DMA-failure invariant preserved in half the code!).
- **`src/devices/virtio_blk.cpp`**: uses `chain.SumBytes(1, size - 1, is_read, kMaxRequestBytes, total_bytes)` in `ExecuteBlkIoSync` and `VirtqChain::ScatterToDescs` (or shared helper) for async read writeback.

### 5.5 Shared `VirtioAsyncDispatcher` (`src/devices/virtio_async_dispatcher.{hpp,cpp}`)

Non-template helper class owned by value in `VirtioBlkBackend` (`VirtioAsyncDispatcher(1U)`) and `VirtioFsBackend` (`VirtioAsyncDispatcher(2U)`):
- **Owned state**:
  - `static constexpr size_t kMaxQueues = 4U;`
  - `size_t num_queues_;`
  - `AsyncIoPool* pool_ = nullptr;`
  - `VirtioMmioDevice* transport_ = nullptr;`
  - `uint64_t capacity_watcher_id_ = 0ULL;`
  - `std::function<void(uint32_t, VirtioTransportAccess&)> redrain_queue_fn_;`
  - `std::atomic<uint64_t> reset_gen_{0ULL};`
  - `std::array<std::atomic<bool>, kMaxQueues> pending_redrain_{};`
  - `std::mutex mu_;` (lock ordering: `VirtioMmioDevice::mu_` -> `VirtioAsyncDispatcher::mu_`, never reversed)
  - `std::condition_variable drain_cv_;`
  - `size_t in_flight_ = 0U;`
- **Public API**:
  - `explicit VirtioAsyncDispatcher(size_t num_queues);`
  - `~VirtioAsyncDispatcher();` (calls `Detach()`)
  - `bool IsAttached() const noexcept;`
  - `uint64_t ResetGen() const noexcept;`
  - `void Attach(AsyncIoPool* pool, VirtioMmioDevice* transport, std::function<void(uint32_t, VirtioTransportAccess&)> redrain_queue_fn, const std::function<void()>& on_drained = {});`
  - `void Detach(const std::function<void()>& on_drained = {});` (unregisters capacity watcher, clears `pending_redrain_[0..num_queues_-1]`, and calls `Drain(on_drained)`!)
  - `uint64_t BeginReset() noexcept;` (increments `reset_gen_`, clears `pending_redrain_[0..num_queues_-1]`, notifies `drain_cv_` under `mu_`; non-blocking, safe under `VirtioMmioDevice::mu_`)
  - `void Drain(const std::function<void()>& on_drained = {});` (blocks until `in_flight_ == 0`, then invokes `on_drained` if provided)
  - `enum class PrepareOutcome : uint8_t { SUBMIT, COMPLETED_INLINE };`
  - `struct PreparedWork { PrepareOutcome outcome = PrepareOutcome::COMPLETED_INLINE; uint32_t inline_bytes_written = 0U; std::function<void()> worker_task; };`
  - `void DrainQueue(uint32_t queue_idx, VirtioTransportAccess& transport, const std::function<PreparedWork(const VirtqChain&, VirtioTransportAccess&, uint64_t gen)>& prepare_fn);`
    - Loops: `pool_->TryReserve()` (else marks `pending_redrain_[queue_idx]` and breaks) -> `transport.PopAvail(queue_idx, chain)` (else `CancelReservation()`, clears `pending_redrain_[queue_idx]`, breaks) -> calls `prepare_fn(chain, transport, gen)`:
      - If `COMPLETED_INLINE`: `CancelReservation()`, `transport.PushUsed(queue_idx, chain.head_idx, work.inline_bytes_written)`, sets `completed_inline = true`.
      - If `SUBMIT`: increments `in_flight_` under `mu_`, wraps `work.worker_task` in RAII `InFlightGuard` + early `reset_gen_ != gen` abort, and calls `pool_->SubmitReserved(...)`!
    - After loop: if `completed_inline`, calls `transport.RaiseUsedIrq()`.
  - `void CompleteOnTransport(uint64_t expected_gen, uint32_t queue_idx, uint16_t head_idx, const std::function<uint32_t(VirtioTransportAccess&)>& writeback_fn);`
    - Enters `transport_->WithLockedAccess(...)`: if `reset_gen_ != expected_gen`, returns immediately; else invokes `bytes_written = writeback_fn(access)`, and calls `if (access.PushUsed(queue_idx, head_idx, bytes_written)) { access.RaiseUsedIrq(); }` (preserving the exact `PushUsed` guard), then if `pending_redrain_[queue_idx].load(acquire)` is true, calls `redrain_queue_fn_(queue_idx, access)`.
- **`VirtioBlkBackend` & `VirtioFsBackend` integration & teardown order**:
  - **Member declaration & destructor invariant**: Both backends MUST declare `VirtioAsyncDispatcher dispatcher_;` as their **last** data member AND explicitly call `dispatcher_.Detach(on_drained)` at the top of `~VirtioBlkBackend()` (strictly before `CloseFileLocked()`!) and `~VirtioFsBackend()` (strictly before `server_` destroys!).
  - **`VirtioBlkBackend` flush barrier deadlock prevention**:
    - Keeps leaf `flush_mu_`/`flush_cv_`/`next_write_seq_`/`active_write_seqs_` (lock ordering: `VirtioMmioDevice::mu_` -> `flush_mu_`, never nested with `dispatcher_.mu_`).
    - `OnReset()` calls `dispatcher_.BeginReset()`, then **acquires `std::lock_guard<std::mutex> lock(flush_mu_)` around `flush_cv_.notify_all()`** (eliminating lost-wakeup deadlocks when a `VIRTIO_BLK_T_FLUSH` worker is entering `flush_cv_.wait` while a queued `kReqOut` takes `VirtioAsyncDispatcher`'s early reset abort!).
    - `DrainAsync()` calls `dispatcher_.Drain([this] { std::lock_guard lock(flush_mu_); active_write_seqs_.clear(); })` (and `AttachAsyncIo` / `~VirtioBlkBackend` pass the same `on_drained` callback to `dispatcher_.Attach` / `dispatcher_.Detach`).
  - **`VirtioFsBackend`**:
    - Keeps `needs_server_reset_`; `OnReset()` calls `dispatcher_.BeginReset()` and sets `needs_server_reset_ = true` (or `server_->Reset()` immediately if `!dispatcher_.IsAttached()`); `DrainAsync()` / `AttachAsyncIo` / `~VirtioFsBackend` pass `[this] { if (needs_server_reset_.exchange(false, std::memory_order_acq_rel)) server_->Reset(); }` as `on_drained` to `dispatcher_.Drain` / `Attach` / `Detach`.

---

## 6. Verification Plan & What Is Left to the Builder

### Left to the Builder
- Exact internal helper decomposition and comments inside `fuse_codec.{hpp,cpp}`, `sandbox_inode_table.{hpp,cpp}`, `fuse_handle_table.{hpp,cpp}`, and `virtio_async_dispatcher.{hpp,cpp}` (must maintain logical blank lines, detailed lock-ordering/confinement comments, zero `phase*`/`track*` jargon).
- Exact unit test names covering the new components and concurrency invariants (minimum required tests listed below).
- Logical commit grouping (expected 3–4 small Conventional Commits: (1) `FuseCodec` + `SandboxInodeTable` + `FuseHandleTable` + `FuseServer` refactor + `unordered_dense` on `prism_fs`, (2) `VirtqChain` bounded scatter/gather helpers + device loop deduplication across `virtio_fs`/`virtio_net`/`virtio_console`/`virtio_blk`, (3) `VirtioAsyncDispatcher` + `VirtioBlkBackend`/`VirtioFsBackend` async deduplication).

### Verification Gates
1. **New / Updated Unit Tests**:
   - `tests/unit/test_virtio_fs.cpp`:
     - Direct tests for `SandboxInodeTable` O(1) `(parent_id, name)` index consistency across `LookupOrInsertChild`, hardlink `DetachChildLink`, `MoveChildLink` (including overwrite and self-rename), `DecrementLookup` eviction, and `Reset()`.
     - Direct tests for `FuseHandleTable` independent lock, `OwnedFd` lifetime across concurrent `RELEASE`, `PreCheckOpendirBudget`/`InsertDirHandle` cap enforcement, and concurrent `OPENDIR` + `READ`/`WRITE`/`LOOKUP` stress test under TSan (verifying zero deadlocks and zero data races).
   - `tests/unit/test_devices.cpp`:
     - Direct tests for `VirtqChain` (`Partition` ordering/overflow/saturation, `GatherReadable` cap & DMA error, `StreamReadable` 4 KiB chunking + `UINT64_MAX` overflow guard + cap truncation, `ScatterWritable` / `ScatterWritableSpans` partial DMA error & `UINT64_MAX` overflow guard).
     - Direct verification of `VirtioAsyncDispatcher` capacity-watcher backpressure redrain and reset-generation stale-completion drop (alongside existing `VirtioBlk` & `VirtioFs` async/reset/flush-barrier tests under TSan).
2. **Static Gates**:
   - `python3 scripts/check_include_dag.py --verbose` → 0 violations (`fs -> core`, `devices -> core, fs, mmu`).
   - `python3 scripts/gen_decoder.py --input src/frontend/rv64_isa.def --validate-only` & `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v` → pass.
   - Repo-wide `clang-format --dry-run --Werror` across `src/` and `tests/` → 0 issues.
3. **4-Preset Full Build & CTest**:
   - `default`, `debug`, `asan-ubsan`, `tsan` with `-DPRISM_WARNINGS_AS_ERRORS=ON` and `ctest --output-on-failure --timeout 120 -j 8` → 100% pass.
