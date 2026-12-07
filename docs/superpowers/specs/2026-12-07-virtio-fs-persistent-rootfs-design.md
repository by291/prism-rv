# VirtIO-fs Host Shared Directory & Persistent Alpine Rootfs Design

**Date:** 2026-12-07
**Status:** Approved
**Scope:** Native host-guest directory sharing (`VirtIO-fs` + embedded sandboxed FUSE v7.31 server) and optional persistent Alpine Linux ext4 rootfs mode (`alpine-minirootfs` + initramfs `switch_root`).

---

## 1. Intent & Why

`prism-rv` already boots upstream `OpenSBI + Linux 6.12 LTS + BusyBox` with SMP (`--smp 1..8`), interactive controlling TTY (`VirtIO-console` + `SIGWINCH`), Goldfish RTC, VirtIO-RNG, warm reboot, and rootless `lwIP` user-mode networking (`VirtIO-net` + `--hostfwd`).

Two workflow gaps remain before `prism-rv` works as a practical headless RISC-V Linux VM for everyday development:

1. **Zero-copy-pain host ↔ guest file sharing:** Today, moving source trees or test binaries between the host and guest requires copying into an ext4 disk image offline or tunneling over TCP. Upstream Alpine `linux-lts` (`6.12.120-0-lts`) disables `CONFIG_9P_FS` (`# CONFIG_9P_FS is not set`) and ships `CONFIG_FUSE_FS=m` (`fuse.ko`) + `CONFIG_VIRTIO_FS=m` (`virtiofs.ko`), making **VirtIO-fs** the single native host-guest filesystem supported by the upstream kernel without custom kernel builds.
2. **Persistent Alpine Linux environment:** Today's default initramfs runs purely in RAM, so `apk add` packages, shell history, and `/etc` edits vanish on exit or reboot. Supporting an optional persistent ext4 rootfs built from official `alpine-minirootfs` lets users persist installed packages and workloads across reboots while keeping the fast ephemeral initramfs mode intact for CI and quick experiments.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **VirtIO-fs MMIO v2 Device (VirtIO 1.2 §5.11):** `VirtioFsBackend` (DeviceID `26`, hiprio queue `0` + request queue `1`, 40-byte config space) mounted in QEMU `virt` VirtIO-MMIO Slots `4..7` (`0x1000_5000..0x1000_8000`, PLIC IRQs `5..8`), supporting up to **4 concurrent shares** via repeatable `--share <host_dir>[:<tag>][:ro|:rw]`.
- **Cross-Platform Embedded Sandboxed FUSE v7.31 Server:** Pure C++20 + POSIX `openat`/`fstatat`/`readdir` implementation (zero `libfuse`, `macFUSE`, `vhost-user`, or root privileges) running identically on macOS ARM64 and Linux ARM64/`x86_64`, with strict path-traversal and symlink-escape confinement, read-only enforcement (`:ro`), and complete Linux ↔ host `errno` and `O_*` flag translation.
- **Clean Architecture Ready for Async Evolution:** Separate the pure FUSE v7.31 protocol & sandbox engine (`FuseServer`) from the VirtIO-MMIO transport adapter (`VirtioFsBackend`) so a future async worker-pool upgrade requires changing only the queue dispatch layer.
- **Persistent Alpine Rootfs Mode:** Optional `scripts/fetch-linux.sh --rootfs` building `tmp/linux/rootfs.ext4` from official `alpine-minirootfs` (with `apk-tools` and kernel modules), initramfs `root=/dev/vda` → `switch_root` support, and `scripts/run-linux.sh --rootfs` + `--share` integration.
- **Offline CI-Safe Verification:** Comprehensive unit tests for FUSE opcodes, inode `FORGET` lifecycle, scatter-gather DMA, `errno`/`O_*` translation, read-only rejection, and symlink/`..` escape rejection; plus 100% offline Linux 6.12 system tests (`--smp 1` & `--smp 3`) verifying bidirectional `virtiofs` operations, warm-reboot remount, and `switch_root` persistence across warm reboot.
- **Gap Tracker Maintenance:** Update `docs/QEMU_GAPS.md` to mark completed devices (`virtio-net`, `virtio-rng`, `virtio-console`, `goldfish-rtc`) and record the synchronous `VirtIO-fs`/`VirtIO-blk` execution gap vs. QEMU's async `vhost-user-fs`/`virtiofsd`.

### Non-Goals
- **DAX Window (`VIRTIO_FS_F_NOTIFICATION`, `FUSE_SETUPMAPPING`/`FUSE_REMOVEMAPPING`):** No host `mmap` into guest physical address space; standard virtqueue `READ`/`WRITE` DMA is sufficient and portable.
- **Multi-Queue Request Sharding (`num_request_queues > 1`):** Advertise `num_request_queues = 1` (2 virtqueues total: hiprio `0` + request `1`).
- **Host xattrs / POSIX ACLs / `flock`/`fcntl` advisory locks / device-node `mknod`:** Return `-ENOSYS` (for xattrs/locks, causing Linux FUSE to disable them for the mount) or `-EPERM` (for `mknod` of char/block devices).
- **External `vhost-user-fs` socket protocol or `virtiofsd` subprocess orchestration.**

### Anti-Goals
- **Host Filesystem Escape:** A malicious or buggy guest MUST NEVER read, stat, modify, unlink, or traverse any file outside the exported `host_dir` via `..`, embedded `/`, host symlinks, `RENAME`, `LINK`, or `OPEN`.
- **Silent Host-ABI Leakage:** Never pass raw macOS `errno` or macOS `O_*` bitmasks directly to/from guest Linux FUSE messages.
- **Regressing Ephemeral Mode or Bare-Metal Workloads:** When `--share` is omitted, Slots `4..7` remain unpopulated (zero DTB entries, zero overhead for `riscv-tests`, `xv6`, and existing Linux tests). `./scripts/run-linux.sh` without `--rootfs` preserves its fast ephemeral initramfs behavior.

---

## 3. Hard Constraints & Recon Facts

Verified directly against this repository and cached `tmp/linux/apks/linux-lts-6.12.120-r0.apk`:

1. **Kernel Modules:**
   - `CONFIG_EXT4_FS=y` (built-in).
   - `CONFIG_FUSE_FS=m` (`fuse.ko`, no extra module dependencies).
   - `CONFIG_VIRTIO_FS=m` (`virtiofs.ko`, depends only on `virtio.ko`, `virtio_ring.ko`, `fuse.ko`).
   - `CONFIG_VIRTIO_MMIO=m` and `CONFIG_VIRTIO_BLK=m` — therefore persistent `root=/dev/vda` MUST boot through `initramfs.cpio.gz` to `insmod` VirtIO modules before executing `switch_root`.
2. **VirtIO-MMIO Slot Map (`src/devices/virt_map.hpp`):**
   - Slots `0..3` are occupied (`0`: `VirtioBlk`, `1`: `VirtioRng`, `2`: `VirtioConsole`, `3`: `VirtioNet`).
   - Slots `4..7` (`0x1000_5000..0x1000_8000`, PLIC IRQs `5..8`) are free and automatically emitted to the FDT by `VirtBoard::ActiveVirtioSlots()` + `BuildVirtFdt` without modifying `prism_loader`.
3. **Host OS Differences (macOS ARM64 vs. Linux ARM64/`x86_64`):**
   - macOS lacks Linux's `O_PATH` and `fdatasync` semantics (`fcntl(F_FULLFSYNC)`/`fsync` exist; standard `fsync` suffices).
   - macOS `O_CREAT` (`0x0200`), `O_TRUNC` (`0x0400`), `O_EXCL` (`0x0800`), `O_APPEND` (`0x0008`), `O_DIRECTORY` (`0x100000`), `O_NOFOLLOW` (`0x0100`) differ completely from Linux RISC-V (`O_CREAT=0100`, `O_EXCL=0200`, `O_TRUNC=01000`, `O_APPEND=02000`, `O_DIRECTORY=0200000`, `O_NOFOLLOW=0400000`).
   - macOS `errno` values above `34` (`EAGAIN=35`, `ENAMETOOLONG=63`, `ENOTEMPTY=66`, `ELOOP=62`, `ENOSYS=78`, `EOPNOTSUPP=102`) differ completely from Linux (`EAGAIN=11`, `ENAMETOOLONG=36`, `ENOSYS=38`, `ENOTEMPTY=39`, `ELOOP=40`, `EOPNOTSUPP=95`).
   - On macOS, `pwrite(fd, ...)` on an fd opened with `O_APPEND` ignores the explicit `offset` and always appends at EOF; therefore host fds opened for FUSE `OPEN`/`CREATE` MUST NOT pass `O_APPEND` to host `openat` (the Linux guest FUSE client already resolves `O_APPEND` offsets before issuing `FUSE_WRITE`).
   - Unprivileged host processes on macOS/Linux cannot `chown` files to UID/GID `0`.

---

## 4. Approaches Considered

### Part A — VirtIO-fs Execution Model

| Approach | Description | Trade-offs |
|---|---|---|
| **A1 — Synchronous `OnQueueNotify` + Decoupled `FuseServer` (Selected)** | `VirtioFsBackend::OnQueueNotify` pops available FUSE chains under `VirtioMmioDevice::mu_`, dispatches to `FuseServer::HandleRequest`, writes reply buffers via `VirtioTransportAccess` (with SMC page notification), and pushes used entries synchronously — matching `VirtioBlkBackend`. | Simple, zero cross-thread races, 100% deterministic unit tests, clean warm-reboot `OnReset()`. Local host SSD calls briefly stall the notifying vCPU hart (µs scale). |
| **A2 — Async Worker Thread Pool + `WithLockedAccess` Completion** | `OnQueueNotify` copies request descriptors into a bounded MPSC queue processed by background worker threads, completing via `VirtioMmioDevice::WithLockedAccess` + PLIC IRQ (closer to QEMU's out-of-process multi-threaded `vhost-user-fs`/`virtiofsd`). | Does not stall notifying vCPU hart on slow host storage. Requires per-inode locking, in-flight request cancellation/drain barriers on `Reset()`/warm reboot, and higher complexity for minimal benefit on local dev shares. |

**Decision:** Selected **A1** for initial implementation, keeping `FuseServer` decoupled from `VirtioFsBackend` and explicitly tracking **A2 (async I/O worker pool / `vhost-user-fs` parity)** in `docs/QEMU_GAPS.md`.

### Part B — Persistent Alpine Rootfs Construction & Boot

| Approach | Description | Trade-offs |
|---|---|---|
| **B1 — Official `alpine-minirootfs` + Initramfs `switch_root` (Selected)** | `scripts/fetch-linux.sh --rootfs` downloads official ~3 MiB `alpine-minirootfs-<ver>-riscv64.tar.gz` (pre-packaged with `apk-tools`, `alpine-keys`, `ca-certificates`, `busybox`, `/etc/apk/repositories`), injects VirtIO/FUSE kernel modules and boot configs, and creates `tmp/linux/rootfs.ext4`. Initramfs `/init` detects `root=/dev/vda` and runs `exec switch_root /newroot /sbin/init`. | Rock-solid across Alpine point releases, zero manual transitive dependency tracking, preserves fast ephemeral initramfs mode by default. |
| **B2 — Assemble Rootfs Manually from Individual APKs** | Extend `fetch-linux.sh`'s `PACKAGES` array with 15–20 manually curated APKs (`apk-tools`, `libssl3`, `libcrypto3`, `alpine-keys`, `alpine-baselayout`, etc.). | Brittle whenever Alpine renames or splits transitive libraries; harder to maintain. |

**Decision:** Selected **B1**.

---

## 5. Detailed Design

### 5.1 Module Layout & Build Structure

New static library `prism_fs` (or placed under `src/devices/` — placing pure FUSE protocol + sandbox server in `src/devices/` or `src/fs/`):

- **Design call:** Create a focused `src/fs/` module compiled as `prism_fs` (parallel to `src/net/` -> `prism_net`), linked into `prism_devices` / `prism_machine`:
  - `src/fs/fuse_protocol.hpp` — Header-only FUSE v7.31 wire structs (`fuse_in_header`, `fuse_out_header`, `fuse_attr`, `fuse_entry_out`, `fuse_init_in`/`out`, `fuse_open_in`/`out`, `fuse_read_in`, `fuse_write_in`/`out`, `fuse_setattr_in`, `fuse_create_in`, `fuse_mkdir_in`, `fuse_mknod_in`, `fuse_rename_in`, `fuse_rename2_in`, `fuse_link_in`, `fuse_forget_in`, `fuse_batch_forget_in`, `fuse_forget_one`, `fuse_dirent`, `fuse_direntplus`, `fuse_kstatfs`, `fuse_statfs_out`, `fuse_access_in`, `fuse_flush_in`, `fuse_release_in`, `fuse_fsync_in`), opcode constants, and `static_assert` size checks against the Linux UAPI ABI.
  - `src/fs/fuse_abi_translate.hpp` — Inline pure functions translating host `errno` → Linux negative `errno`, Linux `O_*` flags → host `openat` flags (explicitly stripping `O_APPEND`/`O_NONBLOCK`/`O_DIRECT`), host `st_mode`/`d_type` → Linux `S_IFMT`/`DT_*`, and `struct stat` → `fuse_attr`.
  - `src/fs/share_config.hpp` / `src/fs/share_config.cpp` — `ShareConfig` (`host_path`, `tag`, `read_only`) and `ParseShareOption(spec)` + uniqueness/slot-limit validation.
  - `src/fs/fuse_server.hpp` / `src/fs/fuse_server.cpp` — Sandboxed host-directory FUSE v7.31 server (`FuseServer::Create(ShareConfig)` + `HandleRequest(in_bytes, out_buf, has_response)` + `Reset()`).
- VirtIO-MMIO device adapter in `src/devices/`:
  - `src/devices/virtio_fs.hpp` / `src/devices/virtio_fs.cpp` — `VirtioFsBackend final : public VirtioDeviceBackend` wrapping `std::unique_ptr<FuseServer>`.
  - `src/devices/virt_map.hpp` — Add `kVirtioFsSlotBase = 4U`, `kVirtioFsMaxShares = 4U`.

### 5.2 CLI & `ShareConfig` Parsing

- **Syntax:** Repeatable `--share <host_dir>[:<tag>][:ro|:rw]` (at most 4 shares; slots `4..7`).
  - Parsing rule (splitting from the right carefully so colons are unambiguous, or standard `host_dir`, optional `:tag`, optional `:ro`/`:rw`):
    - Split on `:` into 1, 2, or 3 parts (reject `> 3` parts or empty `host_dir`):
      - `path` → `tag = "host"`, `read_only = false`
      - `path:ro` or `path:rw` → `tag = "host"`, `read_only = (part2 == "ro")`
      - `path:tag` → `tag = part2`, `read_only = false`
      - `path:tag:ro` or `path:tag:rw` → `tag = part2`, `read_only = (part3 == "ro")`
    - Reject if `tag` is empty, `tag.size() > 36`, contains NUL / `/` / whitespace, or duplicates an earlier share's `tag`.
    - Validate `host_dir` exists and is a directory (`stat` + `S_ISDIR`).
    - Reject if more than `kVirtioFsMaxShares` (4) shares are configured.
- `MachineConfig::shares` (`std::vector<ShareConfig>`) → passed through `VirtBoardConfig::shares` → `VirtBoard::Create` attaches each share into `kVirtioFsSlotBase + i` (`4, 5, 6, 7`).

### 5.3 `VirtioFsBackend` Transport Contract (VirtIO 1.2 §5.11)

- `DeviceId()` → `26U` (`VIRTIO_ID_FS`).
- `DeviceFeatures()` → `0ULL` (transport automatically sets `VIRTIO_F_VERSION_1 | VIRTIO_F_INDIRECT_DESC`).
- `QueueConfigs()` → 2 queues:
  - Queue `0` (hiprio): `max_size = 128U`
  - Queue `1` (request 0): `max_size = 256U`
- `ReadConfig(offset, size)`:
  - Builds a 40-byte config image: bytes `[0..35]` = `tag` (zero-padded to 36 bytes), bytes `[36..39]` = little-endian `uint32_t{1}` (`num_request_queues`).
  - Serves arbitrary 1/2/4/8-byte aligned or unaligned little-endian reads inside `[0..39]`, returning `0` for out-of-range bytes.
- `OnQueueNotify(queue_idx, transport)`:
  - Loops `while (transport.PopAvail(queue_idx, chain))`:
    1. Partition `chain.descs` into device-readable descriptors (`(flags & kDescFlagWrite) == 0`, contiguous prefix) and device-writable descriptors (`(flags & kDescFlagWrite) != 0`, suffix). Reject malformed chains (e.g., readable after writable, or readable total `< sizeof(fuse_in_header)` or `> kMaxFuseMessageBytes` = `256 KiB` + 4 KiB) by pushing used `0` (or `-EIO` if writable space `>= 16`).
    2. Gather readable descriptors into reusable scratch buffer `in_buf_` via `transport.DmaRead`.
    3. Compute `max_out_bytes` = sum of writable descriptor lengths.
    4. Call `server_->HandleRequest(in_buf_, out_buf_, max_out_bytes)`.
    5. If `out_buf_` is non-empty (normal request), scatter-write `out_buf_` across writable descriptors via `transport.DmaWrite` (which automatically notifies JIT SMC code pages for every modified guest DRAM page!) and `transport.PushUsed(queue_idx, chain.head_idx, static_cast<uint32_t>(out_buf_.size()))`.
    6. If `out_buf_` is empty (`FUSE_FORGET` / `FUSE_BATCH_FORGET`), call `transport.PushUsed(queue_idx, chain.head_idx, 0U)`.
  - If at least one chain was completed, call `transport.RaiseUsedIrq()`.
- `OnReset()`:
  - Calls `server_->Reset()`, closing all guest-opened file/dir handles and resetting the inode table to only `FUSE_ROOT_ID = 1` (while preserving `root_fd_` so warm reboot can immediately remount the same host directory).

### 5.4 `FuseServer` Inode Table, Sandbox & Opcode Semantics

#### Inode Table & Confinement Model
- `FUSE_ROOT_ID = 1ULL` is permanently anchored to `root_fd_` (`open(host_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC)`), `nlookup = 1`, `is_dir = true`, never evicted on `FORGET`.
- Every child node has:
  ```cpp
  struct HostInoKey {
    dev_t dev;
    ino_t ino;
    bool operator==(const HostInoKey&) const = default;
  };

  struct ParentLink {
    uint64_t parent_id;
    std::string name;  // Validated single component (no '/', not '.', not '..')
  };

  struct InodeEntry {
    uint64_t nodeid = 0;
    HostInoKey host_key{};
    bool is_dir = false;
    int dir_fd = -1;                 // Valid (>= 0) iff is_dir == true.
    std::vector<ParentLink> links;   // Live (parent_id, name) anchors for non-dir nodes.
    uint64_t nlookup = 0;            // Kernel lookup reference count.
  };
  ```
- **Why this works identically on macOS and Linux with zero escape:**
  - Every directory node holds an open `dir_fd` obtained strictly via `openat(parent.dir_fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`.
    - If `name` is a symlink on the host, `O_NOFOLLOW` causes `openat` to fail with `ELOOP`/`ENOTDIR`, so it is treated as a `S_IFLNK` non-directory inode, NEVER traversed into the host filesystem.
    - When a directory is moved via `RENAME`, its `dir_fd` remains valid automatically on both macOS and Linux!
  - Every non-directory node (regular file, symlink, FIFO) is accessed via `parent.dir_fd` + single-component `name` with `AT_SYMLINK_NOFOLLOW` / `O_NOFOLLOW` — never constructing full host paths (`host_dir + "/" + ...`).
  - Every name parameter in `LOOKUP`, `CREATE`, `MKDIR`, `MKNOD`, `SYMLINK`, `UNLINK`, `RMDIR`, `RENAME`, `RENAME2`, `LINK` passes `IsValidSingleComponent(name)`:
    - Rejects empty, `"."`, `".."`, any `'/'`, any `'\0'`, or `len > 255` with `-EINVAL` (or `-EPERM` / `-ENOENT` where POSIX specifies).
  - For hard-linked regular files, `links` records each known `(parent_id, name)`; `UNLINK` removes only that `(parent_id, name)` entry; `RENAME` updates `{old_parent, old_name}` → `{new_parent, new_name}` (and removes `{new_parent, new_name}` from any overwritten target inode).
  - If an open regular file is unlinked while open (`links.empty()`), operations carrying a valid `fh` (`READ`, `WRITE`, `GETATTR` with `FUSE_GETATTR_FH`, `SETATTR` with `FATTR_FH`, `FSYNC`, `FLUSH`, `RELEASE`) operate directly on `fh_table_[fh].fd` via `pread`/`pwrite`/`fstat`/`fchmod`/`ftruncate`/`futimens`/`fsync` — preserving standard POSIX open-then-unlink semantics!
  - When `FORGET` or `BATCH_FORGET` decrements `nlookup` to `0` (for `nodeid != FUSE_ROOT_ID`):
    - Close `dir_fd` (if `>= 0`) and remove the entry from `inodes_` and `host_ino_to_nodeid_`.
    - Open file handles (`fh_table_`) own their own POSIX `fd` independently of `inodes_`, so `FORGET` before `RELEASE` cannot cause use-after-close.
  - **File-descriptor budget safety:** Keep a soft cap (e.g., `kMaxOpenHandles = 1024`) on open `fh` + `dir_handles`, returning `-EMFILE` cleanly if exceeded.
  - **Directory handle snapshots (`OPENDIR` / `READDIR` / `READDIRPLUS` / `RELEASEDIR`):**
    - `OPENDIR` duplicates the inode's `dir_fd` (`fcntl(dir_fd, F_DUPFD_CLOEXEC, 0)`), calls `fdopendir`, reads all entries into a `std::vector<DirSnapEntry>` (`{name, host_ino, linux_d_type}`), and closes the temporary `DIR*` (keeping a dup'd `dir_fd` only if `FSYNCDIR` is called).
    - Each `DirSnapEntry` has a deterministic 1-based offset cookie (`idx + 1`), completely immune to macOS APFS vs. Linux ext4 `telldir`/`seekdir` quirks and concurrent mutation glitches.
    - `READDIR` writes packed 8-byte-aligned `fuse_dirent` records starting at `in.offset`.
    - `READDIRPLUS` writes packed 8-byte-aligned `fuse_direntplus` records (`fuse_entry_out` + `fuse_dirent`): for `"."` and `".."`, fills `nodeid = 0` and does NOT increment `nlookup` (per Linux FUSE spec); for all other entries, performs an internal lookup and increments `nlookup` **only** if the entry fits in the output buffer (never leaking `nlookup` on a truncated last entry!).

#### Supported FUSE v7.31 Opcodes & Key Edge Cases

| Opcode | Behavior & Edge Cases |
|---|---|
| `FUSE_INIT (26)` | Negotiate `7.31`; set `max_write = 131072` (128 KiB), `max_readahead = 131072`, `max_pages = 32`, `max_background = 16`, `congestion_threshold = 12`, `time_gran = 1`; advertise intersection with `FUSE_BIG_WRITES \| FUSE_DO_READDIRPLUS \| FUSE_READDIRPLUS_AUTO \| FUSE_ATOMIC_O_TRUNC \| FUSE_MAX_PAGES`. Return 64-byte `fuse_init_out`. |
| `FUSE_DESTROY (38)` | Call `Reset()` (close all non-root fds/handles, keep `root_fd_`), return `0`. |
| `FUSE_LOOKUP (1)` | Validate name → `fstatat(parent.dir_fd, name, &st, AT_SYMLINK_NOFOLLOW)` → allocate/reuse `nodeid`, open `dir_fd` if `S_ISDIR`, increment `nlookup` → return `fuse_entry_out` (`entry_valid = 1s`, `attr_valid = 1s`). |
| `FUSE_FORGET (2)` / `FUSE_BATCH_FORGET (42)` | Saturating decrement `nlookup`; evict when `0` (`nodeid != 1`). **No reply written (`out_buf` empty).** |
| `FUSE_GETATTR (3)` | If `(getattr_flags & FUSE_GETATTR_FH)` and `fh` valid → `fstat(fd)`; else if `is_dir` → `fstat(dir_fd)`; else `fstatat` via live `ParentLink` (fallback to any open `fh` for that `nodeid` if unlinked!). Return `fuse_attr_out`. |
| `FUSE_SETATTR (4)` | Reject with `-EROFS` if `read_only`. Apply in order: `FATTR_SIZE` (`ftruncate`/open+`ftruncate`), `FATTR_MODE` (`fchmod`/`fchmodat`), `FATTR_ATIME`/`FATTR_MTIME` (`futimens`/`utimensat`, respecting `FATTR_ATIME_NOW`/`FATTR_MTIME_NOW` and `UTIME_OMIT`), `FATTR_UID`/`FATTR_GID` (no-op success when unprivileged host cannot `chown`). Re-stat and return `fuse_attr_out`. |
| `FUSE_READLINK (5)` | `readlinkat(parent.dir_fd, name, buf, 4096)` → return raw target bytes (no trailing NUL). |
| `FUSE_SYMLINK (6)` | Reject if `read_only`. Parse `name\0linkname\0`, validate `name` (NOT `linkname` — symlink target is opaque guest data resolved by guest VFS!), `symlinkat(linkname, parent.dir_fd, name)`, lookup & return `fuse_entry_out`. |
| `FUSE_MKDIR (9)` | Reject if `read_only`. Validate name, `mkdirat(parent.dir_fd, name, (mode & 07777) & ~umask)`, lookup & return `fuse_entry_out`. |
| `FUSE_MKNOD (8)` | Reject if `read_only`. If `S_ISREG(mode)`: `openat(..., O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, mode & ~umask)` + close + lookup; otherwise return `-EPERM`. |
| `FUSE_UNLINK (10)` | Reject if `read_only`. Validate name, `unlinkat(parent.dir_fd, name, 0)`, detach `{parent_id, name}` from inode table. |
| `FUSE_RMDIR (11)` | Reject if `read_only`. Validate name, `unlinkat(parent.dir_fd, name, AT_REMOVEDIR)`, detach from inode table. |
| `FUSE_RENAME (12)` / `FUSE_RENAME2 (45)` | Reject if `read_only`. For `RENAME2`, support `flags == 0` and `RENAME_NOREPLACE (1)` (check target non-existence via `fstatat` before `renameat` on macOS/Linux, returning `-EEXIST` if present); return `-EINVAL` for unsupported flags (`RENAME_EXCHANGE`/`RENAME_WHITEOUT`). Validate both names, `renameat`, update `ParentLink`s. |
| `FUSE_LINK (13)` | Reject if `read_only`. Validate `newname`, require source inode has live `ParentLink` and `!is_dir`, `linkat(src_parent.dir_fd, src_name, dst_parent.dir_fd, newname, 0)`, append `ParentLink`, increment `nlookup`, return `fuse_entry_out`. |
| `FUSE_OPEN (14)` | Translate Linux `O_*` flags → host flags (strip `O_APPEND`, `O_CREAT`, `O_EXCL`, `O_NONBLOCK`; always add `O_NOFOLLOW | O_CLOEXEC`). If `read_only` and access mode is `O_WRONLY`/`O_RDWR` or `O_TRUNC` → `-EROFS`. `openat`, store in `fh_table_`, return `fuse_open_out`. |
| `FUSE_CREATE (35)` | Reject if `read_only`. Validate name, translate flags + `O_CREAT | O_NOFOLLOW | O_CLOEXEC` (strip `O_APPEND`), `openat` with `(mode & 07777) & ~umask`, register inode (`nlookup++`) + `fh`, return `fuse_entry_out` (128 B) + `fuse_open_out` (16 B). |
| `FUSE_READ (15)` | Clamp `size` to `max_out_bytes - sizeof(fuse_out_header)`. `pread(fd, dst, size, offset)` in a short-read-safe loop until EOF or `size` bytes. |
| `FUSE_WRITE (16)` | Reject if `read_only`. `pwrite(fd, src, size, offset)` in a short-write-safe loop; return `fuse_write_out{written}`. |
| `FUSE_FLUSH (25)` | Verify `fh` exists, return `0`. |
| `FUSE_RELEASE (18)` | Close `fh`'s fd and erase from `fh_table_`, return `0`. |
| `FUSE_FSYNC (20)` / `FUSE_FSYNCDIR (30)` | `fsync(fd)`, return `0`. |
| `FUSE_OPENDIR (27)` / `READDIR (28)` / `READDIRPLUS (44)` / `RELEASEDIR (29)` | Snapshot-based deterministic offset cookies as described above. |
| `FUSE_STATFS (17)` | `fstatvfs(root_fd_, &st)` → populate `fuse_statfs_out` (`blocks`, `bfree`, `bavail`, `files`, `ffree`, `bsize`, `namelen = 255`, `frsize`). |
| `FUSE_ACCESS (34)` | If `read_only` and `(mask & W_OK)` → `-EROFS`; else verify inode exists and return `0`. |
| `FUSE_GETXATTR`/`SETXATTR`/`LISTXATTR`/`REMOVEXATTR`/`GETLK`/`SETLK`/`SETLKW`/`FALLOCATE`/`LSEEK`/unknown | Return `-ENOSYS` cleanly. |

#### UID/GID Mapping Policy
- All `fuse_attr` responses squash `uid = 0`, `gid = 0` (matching guest root) while preserving the real host `st_mode` permission bits and `S_IFMT` type. This avoids confusing host UIDs (e.g. macOS `501:20`) inside guest Alpine root shells and ensures `tar`/`cp -p`/`apk` work cleanly.

---

### 5.5 Linux Guest & Persistent Alpine Rootfs Design

#### 1. `scripts/fetch-linux.sh` Upgrades
- **Always extract `fuse.ko` and `virtiofs.ko`** alongside existing VirtIO modules into `initramfs.cpio.gz` (already present in cached `linux-lts` APK, so `--rebuild-initramfs` stays 100% offline!).
- **Upgrade `initramfs /init`:**
  - Load `fuse.ko` and `virtiofs.ko` (best-effort `2>/dev/null || true`).
  - Create `/mnt/host` mountpoint.
  - Parse `/proc/cmdline` for `root=<dev>` (e.g., `root=/dev/vda`):
    - If `root=` is **absent** (default ephemeral mode): proceed identically to today (bring up `lo` + `eth0` via `udhcpc`, detect `hvc0` vs `ttyS0`, `exec /sbin/init`).
    - If `root=<dev>` is **present** (persistent rootfs mode):
      1. Wait briefly (up to 2 s in 50 ms steps) for `<dev>` to appear after `mdev -s`.
      2. Mount `<dev>` read-write at `/newroot` (`mount -t ext4 -o rw "$ROOT_DEV" /newroot`).
      3. Detect active console (`hvc0` if `-c /dev/hvc0` else `ttyS0`), and if `/newroot/etc/inittab` contains the `# prism-rv-console` marker line, update the respawn TTY to `${CONSOLE_DEV}` so controlling TTY + job control works identically on both `--console auto` and `--console uart`.
      4. Ensure `/newroot/lib/modules` has the kernel modules if missing, move/umount `/proc`, `/sys`, `/dev`, and `exec switch_root /newroot /sbin/init`!
- **New `--rootfs` option (`--rootfs-mb <MB>`, default `256`):**
  - Resolves latest `alpine-minirootfs-<ver>-riscv64.tar.gz` from `${ALPINE_MIRROR}/${ALPINE_BRANCH}/releases/riscv64/latest-releases.yaml` (cached in `tmp/linux/apks/`).
  - Extracts into `${WORK_DIR}/rootfs_stage`, injects:
    - `/lib/modules/*.ko` (all VirtIO + net + FUSE/virtiofs modules)
    - `/etc/udhcpc.script` (executable)
    - `/etc/init.d/rcS` (mounts `/proc`, `/sys`, `/dev`, `/dev/pts`, `/tmp`, `/run`, brings up `lo` and `eth0` via `udhcpc`, loads `fuse`/`virtiofs` if not already loaded, sets hostname `prism-rv`)
    - `/etc/inittab` (`::sysinit:/etc/init.d/rcS`, `hvc0::respawn:-/bin/sh # prism-rv-console`, `::ctrlaltdel:/sbin/reboot`, `::shutdown:/bin/umount -a -r`)
    - `/etc/fstab`, `/etc/hostname`, `/etc/hosts`, `/etc/profile`, `/mnt/host`
  - Formats `tmp/linux/rootfs.ext4`:
    - Fast path: host `mke2fs -q -t ext4 -d "${ROOTFS_STAGE}" -F "${ROOTFS_TMP}"`.
    - Zero-host-dependency fallback (when host lacks `mke2fs`): launches `prism-rv` with `--drive "${ROOTFS_TMP}"` and `--share "${ROOTFS_STAGE}:stage:ro"`, runs guest `mke2fs -q -t ext4 -F /dev/vda && mount /dev/vda /mnt && mount -t virtiofs stage /stage && cp -a /stage/. /mnt/ && sync && umount /mnt && poweroff -f`.

#### 2. `scripts/run-linux.sh` Upgrades
- Add `--share <host_dir>[:<tag>][:ro|:rw]` (repeatable, forwarded to `prism-rv --share ...`; warns clearly if combined with `--qemu` since QEMU requires an external `virtiofsd` daemon).
- Add `--rootfs [PATH]` (defaults to `${LINUX_DIR}/rootfs.ext4`; attaches disk persistently without temp copy and appends `root=/dev/vda` to `--cmdline`; auto-fetches `--rootfs` if `--fetch` is also passed and `rootfs.ext4` is missing).

---

## 6. Verification Plan

1. **Unit Tests (`tests/unit/test_virtio_fs.cpp` + `tests/unit/test_machine_components.cpp`):**
   - `ShareOptionParser`: valid/invalid specs, `:ro`/`:rw`, default tag `"host"`, tag > 36 bytes rejection, duplicate tag rejection, > 4 shares rejection, missing/non-directory path rejection.
   - `FuseAbiTranslate`: Linux ↔ host `errno` and `O_*` flag round-trip checks (including `O_APPEND` stripping).
   - `FuseServer` direct tests (using temp dir):
     - `INIT` negotiation (7.31), `STATFS`, `LOOKUP` + `GETATTR`, `CREATE` + `WRITE` + `READ` + `FSYNC` + `FLUSH` + `RELEASE`, `SETATTR` (truncate, chmod, utimens, unprivileged uid/gid no-op).
     - `MKDIR` + `OPENDIR` + `READDIR` + `READDIRPLUS` (paginated across small buffers; verify `nlookup` is NOT leaked on truncated entries or `.`/`..`).
     - `SYMLINK` + `READLINK`, `LINK`, `RENAME` / `RENAME2` (`RENAME_NOREPLACE`), `UNLINK`, `RMDIR`.
     - Open-then-unlink POSIX semantics (`READ`/`WRITE`/`GETATTR(FH)`/`SETATTR(FH)` succeed after `UNLINK`).
     - `FORGET` & `BATCH_FORGET` refcount eviction (root inode `1` never evicted; no reply generated).
     - **Security tests:** reject `..`, `.`, `a/b`, `/etc/passwd` in `LOOKUP`/`CREATE`/`MKDIR`/`UNLINK`/`RENAME`/`SYMLINK`; create a host symlink inside the share pointing to an outside secret file and verify `LOOKUP` returns `S_IFLNK` (never follows into host), `OPEN` returns `-ELOOP`, and `LOOKUP` through the symlink as a directory fails with `-ENOTDIR`/`-ELOOP`.
     - **Read-only (`:ro`) tests:** reads/`STATFS`/`READDIR`/`READLINK` succeed; every mutating opcode and `OPEN(O_RDWR)`/`ACCESS(W_OK)` returns `-EROFS`.
   - `VirtioFsBackend` transport tests:
     - Config space read (40 bytes, 1/2/4-byte accesses), scatter-gather multi-descriptor `READ`/`WRITE`, SMC code-page notification on `FUSE_READ` DMA write, `FORGET` zero-writable-descriptor completion, `OnReset()` handle/inode cleanup and re-`INIT`.
   - `VirtBoard`: mounting 1–4 shares into Slots `4..7` and verifying `ActiveVirtioSlots()` emits them.
2. **Offline System Tests (`tests/system/test_linux_boot.py`):**
   - `test_linux_virtio_fs_bidirectional_ro_and_warm_reboot` (`--smp 1` & `--smp 3`):
     - Boots Linux with `--share <rw_dir>:host` and `--share <ro_dir>:rodata:ro`.
     - Mounts both via `mount -t virtiofs`, verifies host-seeded file read, guest-to-host file creation & modification, 192 KiB multi-page bidirectional SHA-256 transfer, `mkdir`/`ls`/`mv`/`ln -s`/`readlink`/`rm`, read-only write rejection (`Read-only file system`), and on `--smp 1` warm-reboots via `reboot -f` and verifies clean remount + persisted files.
   - `test_linux_persistent_ext4_switch_root_across_warm_reboot` (`--smp 1`):
     - Builds a tiny temporary ext4 rootfs completely offline (zero internet access), boots with `--cmdline "console=ttyS0 earlycon=sbi root=/dev/vda"`, verifies `/` is `ext4` on `/dev/vda`, writes `/etc/prism_persist.txt`, executes `reboot -f`, and confirms `/etc/prism_persist.txt` persists after warm reboot!
3. **Full Regression Gate:** `clang-format --dry-run --Werror`, Release / Debug / ASan+UBSan CTest (zero leaks/UAF/UB), all fast system tests (`riscv-tests` + Linux + GDB), and `xv6-riscv --smp 3`.

---

## 7. Gaps & Future Evolution (Recorded in `docs/QEMU_GAPS.md`)

- **Async `VirtIO-fs` / `VirtIO-blk` I/O Worker Pool:** QEMU executes `virtio-fs` asynchronously in an out-of-process multi-threaded `virtiofsd` daemon via `vhost-user-fs` (and runs `virtio-blk` via async AIO/threadpool), whereas `prism-rv` runs both `VirtioBlkBackend` and `VirtioFsBackend` synchronously inside `OnQueueNotify` on the notifying vCPU hart. Because `FuseServer` is cleanly separated from `VirtioFsBackend`, migrating to a bounded worker thread pool + `WithLockedAccess` async completions can be done later without rewriting any FUSE protocol or sandbox code.
- **DAX Window (`FUSE_SETUPMAPPING`) & Multi-Queue Request Sharding (`num_request_queues > 1`):** Not yet implemented.

---

## 8. Items Left to the Builder

- Exact internal helper names and STL container choices (`std::unordered_map` vs `std::map`) inside `FuseServer`.
- Exact FUSE `entry_valid` / `attr_valid` TTL defaults (1 second is a good default).
- Exact Python helper implementation for assembling the offline test ext4 rootfs in `test_linux_boot.py`.
