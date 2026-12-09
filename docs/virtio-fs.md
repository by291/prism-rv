# VirtIO-fs & Sandboxed FUSE v7.31 Server (`prism_fs`)

`prism-rv` provides native host-to-guest directory sharing compatible with upstream Linux `virtiofs` (`CONFIG_VIRTIO_FS=m`) via an embedded, zero-external-dependency C++20 FUSE v7.31 server (`src/fs/`) paired with `VirtioFsBackend` (`src/devices/virtio_fs.{hpp,cpp}`). No host `libfuse`, `macFUSE`, or external `virtiofsd` daemon is required.

---

## 1. CLI Configuration & VirtIO-fs Device Binding

- **CLI syntax:** Repeatable `--share <host_dir>[:<tag>][:ro|:rw]` (parsed and validated by `src/fs/share_config.{hpp,cpp}`).
  - Up to `kVirtioFsMaxShares = 4` concurrent shares mounted in VirtIO-MMIO Slots `4..7` (`0x1000_5000..0x1000_8000`, PLIC IRQs `5..8`).
  - Mount tags are unique UTF-8 strings (`1..36` bytes, no NUL, `/`, or whitespace; defaults to the basename of `host_dir`).
  - Access mode defaults to `:rw`; `:ro` enforces strict read-only `-EROFS` at the FUSE server boundary.
- **`VirtioFsBackend` (`src/devices/virtio_fs.{hpp,cpp}`):**
  - VirtIO 1.2 §5.11 filesystem device (`DeviceID = 26`, 40-byte config space: 36-byte zero-padded `tag` + LE `u32 num_request_queues = 1`).
  - Two split virtqueues: `kQueueHiprio = 0` (`max_size = 128`, `FORGET`/`BATCH_FORGET`/`INTERRUPT`) and `kQueueRequest = 1` (`max_size = 256`).
  - Enforces `kMaxRequestBytes = 256 KiB + 4 KiB` and `kMaxResponseBytes = 256 KiB + 4 KiB` via `VirtqChain::Partition` (saturating oversized writable descriptors rather than allocating unbounded host buffers).
  - Offloads FUSE request execution asynchronously through the shared `AsyncIoPool` + `VirtioAsyncDispatcher(2U)` (falling back to synchronous execution when unattached in unit tests).
  - On guest `Status = 0` reset, `OnReset()` sets `needs_server_reset_ = true` and defers `FuseServer::Reset()` to `DrainAsync()` once `in_flight_ == 0`, ensuring zero concurrent mutations during in-flight FUSE syscalls.

---

## 2. Internal Component Decomposition (`src/fs/`)

`prism_fs` (Layer 1, depending only on `prism_core` and `unordered-dense`) is decomposed into five focused units:

| Component | Files | Responsibility |
|---|---|---|
| **Protocol & ABI** | `fuse_protocol.hpp`, `fuse_abi_translate.hpp`, `fuse_limits.hpp` | FUSE v7.31 packed wire structs (`static_assert(sizeof(...))`), Linux RISC-V ↔ host `errno`/`O_*`/`stat` translation, shared `FuseServerLimits` |
| **`FuseCodec`** | `fuse_codec.{hpp,cpp}` | Stateless wire parsing (`ParseInHeader`, `ReadPod`, `ExtractCString`), reply packing (`WriteErrorReply`, `WritePayloadReply`, `WriteStructReply`), 8-byte aligned `AppendDirent` / `AppendDirentplus`, and `<dirent.h>` `DT_*` mapping |
| **`SandboxInodeTable`** | `sandbox_inode_table.{hpp,cpp}` | O(1) sandboxed inode and directory-entry table backed by three `ankerl::unordered_dense::map`s (`inodes_`, `host_ino_to_nodeid_`, transparent-lookup `child_to_nodeid_`) |
| **`FuseHandleTable`** | `fuse_handle_table.{hpp,cpp}` | Independently locked table of open file handles (`OwnedFd`), directory snapshot handles, RAII slot reservations (`HandleSlotReservation`), and `reset_gen_` epoch tracking |
| **`FuseServer`** | `fuse_server.{hpp,cpp}` | FUSE v7.31 opcode dispatcher (`INIT`, `LOOKUP`, `GETATTR`, `SETATTR`, `OPEN`, `CREATE`, `READ`, `WRITE`, `FSYNC`, `FLUSH`, `RELEASE`, `OPENDIR`, `READDIR`, `READDIRPLUS`, `RELEASEDIR`, `FSYNCDIR`, `SYNCFS`, `MKDIR`, `UNLINK`, `RMDIR`, `RENAME`/`RENAME2`, `SYMLINK`, `READLINK`, `LINK`, `MKNOD`, `ACCESS`, `STATFS`, `FORGET`/`BATCH_FORGET`, `DESTROY`) |

### `FUSE_INIT` Negotiated Parameters

`FuseServer` negotiates FUSE protocol `7.31` with `max_write = 128 KiB`, `max_readahead = 128 KiB`, `max_pages = 32`, `max_background = 16`, `congestion_threshold = 12`, `time_gran = 1`, and flags `FUSE_ATOMIC_O_TRUNC | FUSE_BIG_WRITES | FUSE_DO_READDIRPLUS | FUSE_READDIRPLUS_AUTO | FUSE_MAX_PAGES`. Unsupported opcodes (xattrs, POSIX locks, DAX `FUSE_SETUPMAPPING`) return `-ENOSYS`.

---

## 3. Concurrency Model & Strict Two-Lock Hierarchy

### Lock Ordering

```text
FuseServer::inode_mu_  ──▶  FuseHandleTable::mu_
```

- **Never reversed:** `FuseHandleTable` has zero dependency on `SandboxInodeTable` or `FuseServer`, making lock inversion structurally impossible.
- **Deferred fd teardown:** `FuseHandleTable` never runs `::close(fd)` or frees large snapshot vectors while holding `mu_`; dropped `std::shared_ptr<OwnedFd>` and snapshot buffers are moved into locals and destroyed after unlocking.
- **Lock-free data & handle fast paths (never touch `inode_mu_`):**
  - `FUSE_READ`, `FUSE_WRITE`, `FUSE_FSYNC`, `FUSE_FSYNCDIR`, `FUSE_SYNCFS` (`::fsync(RootFd())`), `FUSE_INTERRUPT`, `FUSE_FLUSH`, `FUSE_RELEASE`, `FUSE_RELEASEDIR`, and plain `FUSE_READDIR` (`plus == false`, iterating an immutable `std::shared_ptr<const std::vector<DirSnapEntry>>`) execute concurrently across worker threads without contending on metadata mutations.
  - `FUSE_READDIRPLUS` fetches the immutable snapshot under `handle_table_.mu_`, unlocks it, then acquires `inode_mu_` — checking `DirentplusRecordSize` fit *before* calling `LookupOrInsertChild` so truncated entries never leak `nlookup` refcounts.

### Lock-Free Concurrent `HandleOpendir`

Directory enumeration (`fdopendir` / `readdir` / `fstatat`) never holds `inode_mu_` across blocking host I/O:

1. **Pre-reserve handle slot:** `handle_table_.TryReserveSlot(slot, /*require_dir_snapshot_headroom=*/true)` outside `inode_mu_`.
2. **Brief metadata snapshot (`inode_mu_`):** Validate `FindDir(nodeid)`, capture `expected_gen = handle_table_.ResetGen()`, open an **independent kernel open file description** via `::openat(inode->dir_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC)` (avoiding shared kernel directory-stream offset corruption when two threads `OPENDIR` the same directory concurrently — `F_DUPFD_CLOEXEC` would share the file description and race!), and duplicate `keep_fd = ::fcntl(inode->dir_fd, F_DUPFD_CLOEXEC, 0)`, then unlock `inode_mu_`.
3. **Unlocked scan:** Run `fdopendir(scan_fd)` → `readdir` loop (using owned `keep_fd` for `DT_UNKNOWN` `fstatat`, never calling `fstatat` on `.` or `..`, confining root `.`/`..` `ino` to `kRootNodeId = 1`, and enforcing the snapshot byte cap) → `closedir`.
4. **Epoch-checked commit:** `handle_table_.CommitDirHandle(slot, expected_gen, ...)` rejects snapshots raced by a concurrent `Reset()` / `FUSE_DESTROY` with `-ESTALE` and rejects aggregate budget overflows with `-ENOMEM`.

### Handle Safety Invariants (`FuseHandleTable`)

- **Mandatory `(fh, nodeid)` ownership validation:** Every lookup and release (`GetFileFd`, `GetDirFd`, `HasFileHandle`, `GetDirSnapshot`, `ReleaseFile`, `ReleaseDir`, plus `FUSE_GETATTR_FH` and `FUSE_SETATTR` with `FATTR_FH`) verifies `handle.nodeid == nodeid`, returning `-EBADF` without mutating state on mismatch.
- **`FATTR_FH` pinning:** `HandleSetattr` pins `std::shared_ptr<OwnedFd>` once up front and stats `pinned_fh->fd` directly rather than re-querying `handle_table_` after unlocking.
- **RAII `HandleSlotReservation`:** `HandleOpen`, `HandleCreate`, and `HandleOpendir` reserve against `max_open_handles` *before* host `openat`/`O_CREAT`/`O_TRUNC` or `LookupOrInsertChild`, eliminating TOCTOU orphan files or premature truncation on `-EMFILE`. `FuseHandleTable::Reset()` bumps `reset_gen_` while preserving `reserved_handles_` for any in-flight reservations.

### O(1) `SandboxInodeTable` Invariants

- Three `ankerl::unordered_dense::map` indices keep `inodes_`, `host_ino_to_nodeid_`, and `child_to_nodeid_` strictly synchronized:
  - `LookupOrInsertChild` detaches stale links if the host externally replaced a path with a different `(st_dev, st_ino)`.
  - `DetachChildLink` and `MoveChildLink` run in O(1), treating self-rename and POSIX same-inode hardlink rename as explicit no-ops (preserving inode anchors).
  - Because `unordered_dense::map` invalidates element pointers on insertion/erasure, internal mutators copy scalar fields (`parent_dir_fd`, `nodeid`) before mutating `inodes_`.
  - Root inode `kRootNodeId = 1` persists across `Reset()` and is never evicted on `FORGET`.

---

## 4. Security Sandbox & POSIX Semantics

- **Zero path traversal (`dir_fd` + `O_NOFOLLOW`):**
  - Every cached directory holds an open `dir_fd` acquired via `openat(parent.dir_fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`.
  - Non-directories are anchored by `{parent_dir_fd, validated_single_component}` and accessed strictly with `O_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW`.
  - `IsValidSingleComponent()` rejects empty names, `.`, `..`, any `/`, embedded `\0`, or names `> 255` bytes.
  - Open-then-unlink POSIX semantics remain intact: unlinked open files fall back to pinned `OwnedFd` handles (`FindOpenFdForNode`).
- **Atomic `RENAME_NOREPLACE`:** Uses native atomic host syscalls (`renameatx_np(..., RENAME_EXCL)` on macOS with explicit same-path/same-inode `-EEXIST` parity check; `syscall(SYS_renameat2, ..., 1U)` on Linux) — never a racy `fstatat` + `renameat` fallback.
- **Special nodes & `chmod 0000`:** `HandleMknod` allows only `S_ISREG` (refusing char/block/FIFO devices with `-EPERM`). `chmod` on mode-`0000` files without an open handle uses `fchmodat(..., AT_SYMLINK_NOFOLLOW)` on macOS and `O_PATH | O_NOFOLLOW | O_CLOEXEC` + `::chmod("/proc/self/fd/<fd>", mode)` on Linux.
- **Read-only (`:ro`) enforcement:** Rejects all mutating opcodes (`SETATTR`, `SYMLINK`, `MKNOD`, `MKDIR`, `UNLINK`, `RMDIR`, `RENAME`/`RENAME2`, `LINK`, `CREATE`, `WRITE`), write/truncate/append `OPEN`, and `ACCESS(W_OK)` with `-EROFS`.

---

## 5. Linux RISC-V ↔ Host ABI Translation & Resource Limits

### ABI Translation (`src/fs/fuse_abi_translate.hpp`)

- **Canonical `errno` mapping:** Translates host `errno` values (including Darwin divergences such as `EAGAIN`, `ENAMETOOLONG`, `ENOSYS`, `ENOTEMPTY`, `ELOOP`, `EOPNOTSUPP`) into canonical negative Linux RISC-V `errno` codes.
- **Open flags (`O_*`):** Maps Linux `O_*` bits to host `openat` flags, always adding `O_NOFOLLOW | O_CLOEXEC`, stripping `O_APPEND` (on macOS `pwrite` on an `O_APPEND` fd ignores the explicit offset while guest FUSE already supplies the resolved offset), stripping `O_NONBLOCK`, and stripping `O_CREAT`/`O_EXCL` outside `FUSE_CREATE`.
- **Ownership squashing:** `HostStatToFuseAttr` reports `uid = 0, gid = 0` (guest root) while preserving host `st_mode` and nanosecond timestamps (`st_*timespec` on Darwin, `st_*tim` on Linux); `SETATTR` `FATTR_UID`/`FATTR_GID` succeeds as a no-op for unprivileged hosts.

### Guest OOM Resource Caps (`src/fs/fuse_limits.hpp`)

| Limit | Default | Error on Exceed | Notes |
|---|---|---|---|
| `max_open_handles` | `1,024` | `-EMFILE` | Pre-reserved via `HandleSlotReservation` |
| `max_open_dir_inodes` | `1,024` | `-EMFILE` | Caps cached non-root `dir_fd` count against `RLIMIT_NOFILE` |
| `max_live_inodes` | `65,536` | `-ENOMEM` | Pre-checked before creation syscalls (no orphan files) |
| `max_total_dir_snapshot_bytes` | `16 MiB` | `-ENOMEM` | Aggregate across all open `OPENDIR` snapshots |
| `FuseServer::kMaxReadBytes` | `256 KiB` | Clamped | Single `READ` / `READDIR` / `READDIRPLUS` payload cap |

`HandleWrite` also checks `off_t` overflow (`-EFBIG`) and breaks cleanly with `-EIO` if `::pwrite` returns `0` (preventing infinite loops on full/broken backing filesystems).

---

## 6. Persistent Alpine Rootfs Workflow

`scripts/linux.py fetch` and `scripts/linux.py run` support both fast ephemeral initramfs boot (default) and persistent ext4 rootfs boot:

- `scripts/linux.py fetch --rootfs` builds `tmp/linux/rootfs.ext4` from official `alpine-minirootfs` + kernel modules (`fuse.ko`, `virtiofs.ko`, `virtio_net.ko`, etc.). When host `mke2fs` is unavailable (e.g. stock macOS), it self-bootstraps `rootfs.ext4` inside `prism-rv` itself via `VirtIO-fs` + guest BusyBox `mkfs.ext4`.
- `scripts/linux.py run --rootfs` passes `root=/dev/vda` on the kernel command line; `/init` mounts `/dev/vda` and performs `switch_root` into persistent Alpine while keeping `--share` available for live host directory mounts (`mount -t virtiofs <tag> /mnt/host`).
