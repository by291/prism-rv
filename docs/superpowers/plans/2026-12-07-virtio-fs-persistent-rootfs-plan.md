# VirtIO-fs Host Shared Directory & Persistent Alpine Rootfs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver rootless cross-platform host-guest directory sharing (`VirtIO-fs` Slot `4..7` + embedded sandboxed FUSE v7.31 server) and optional persistent Alpine ext4 rootfs mode (`alpine-minirootfs` + initramfs `switch_root`).

**Architecture:** Place pure FUSE v7.31 wire protocol, Linux ↔ host ABI translation, `--share` parsing, and `openat`-confined `FuseServer` in a standalone `prism_fs` library (`src/fs/`). Wrap `FuseServer` behind a thin synchronous `VirtioFsBackend` (`src/devices/virtio_fs.{hpp,cpp}`) mounted on VirtIO-MMIO Slots `4..7` (`0x1000_5000..0x1000_8000`, IRQs `5..8`), and extend `scripts/fetch-linux.sh` / `scripts/run-linux.sh` for `fuse.ko` + `virtiofs.ko` and `alpine-minirootfs` `switch_root`.

**Tech Stack:** C++20, POSIX `openat`/`fstatat`/`unlinkat`/`renameat`/`mkdirat`/`symlinkat`/`linkat`/`readlinkat`/`fstatvfs`/`pread`/`pwrite`, GoogleTest, Bash, Python `pytest`, Alpine Linux 6.12 LTS (`fuse.ko`, `virtiofs.ko`, `alpine-minirootfs`).

**Spec:** [2026-12-07-virtio-fs-persistent-rootfs-design.md](file:///Users/by291/devel/cpp/prism-rv/docs/superpowers/specs/2026-12-07-virtio-fs-persistent-rootfs-design.md)

## Global Constraints

- Follow `.clang-format` (0 diff under `clang-format --dry-run --Werror`), logical blank lines, and detailed comments.
- Zero compiler warnings across Release (`default`), Debug (`debug`), and ASan+UBSan (`asan-ubsan`).
- Avoid `std::vector<int>` in `tests/unit/*.cpp` (ASan COMDAT collision with uninstrumented vcpkg `libgtest.a`).
- Zero external libraries (`libfuse`/`macFUSE` forbidden); macOS ARM64 & Linux ARM64/`x86_64` compatible.
- Grouped commits per logical component; never include `phaseXXX` wording in commit messages.
- Keep all automated tests (`ctest` & `pytest`) 100% offline and CI-safe.

## Review Focus

1. **Symlink & `..` Host Escape:** Guest attempts `LOOKUP`/`OPEN`/`CREATE`/`MKDIR`/`RENAME`/`UNLINK` with `..`, `.`, embedded `/`, or traverses a host symlink inside the share pointing outside `host_dir`. Expected: invalid names return `-EINVAL`; host symlinks are exposed as `S_IFLNK` (`O_NOFOLLOW`) and `OPEN` returns `-ELOOP` without ever reading the outside file. (Pinned in Task 1.)
2. **macOS `O_APPEND` + `pwrite` & `errno` ABI Mismatch:** Guest opens a file with Linux `O_APPEND` (`02000`) or triggers `ENOTEMPTY`/`ELOOP`/`ENAMETOOLONG`/`ENOSYS`. Expected: host `openat` strips `O_APPEND` so `pwrite` honors guest offsets on macOS, and every host `errno` maps to the exact Linux RISC-V negative errno. (Pinned in Task 1.)
3. **`READDIRPLUS` Truncation & `.`/`..` `nlookup` Accounting:** Small reply buffer truncates mid-directory during `READDIRPLUS`. Expected: `.` and `..` emit `nodeid = 0` with no `nlookup` increment, and any entry that does not fit in the output buffer does NOT leak an extra `nlookup`. (Pinned in Task 1.)
4. **Open-then-Unlink POSIX Semantics & `FORGET` Zero-Response Completion:** Guest unlinks an open file and continues `READ`/`WRITE`/`GETATTR(FH)`/`SETATTR(FH)`, or sends `FUSE_FORGET`/`FUSE_BATCH_FORGET` with zero writable virtqueue descriptors. Expected: open `fh` fds stay valid until `RELEASE`; `FORGET` completes with `PushUsed(..., 0)` and raises IRQ without touching writable buffers. (Pinned in Tasks 1 & 2.)
5. **Warm Reboot Cleanliness & Persistent Rootfs `switch_root`:** Guest reboots (`reboot -f`) while `virtiofs` is mounted or while running on persistent `root=/dev/vda`. Expected: `VirtioFsBackend::OnReset()` closes all handles and resets inodes while keeping `root_fd_` valid for post-reboot remount; `switch_root` selects the active controlling TTY (`hvc0` or `ttyS0`) and preserves files across reboot. (Pinned in Tasks 2 & 4.)

---

### Task 1: `prism_fs` Core — FUSE v7.31 Protocol, ABI Translation, Share Config, and Sandboxed `FuseServer`

**Files:**
- Create: `src/fs/fuse_protocol.hpp`
- Create: `src/fs/fuse_abi_translate.hpp`
- Create: `src/fs/share_config.hpp`
- Create: `src/fs/share_config.cpp`
- Create: `src/fs/fuse_server.hpp`
- Create: `src/fs/fuse_server.cpp`
- Modify: `CMakeLists.txt` (add `prism_fs` static library and `tests/unit/test_virtio_fs.cpp`)
- Test: `tests/unit/test_virtio_fs.cpp`

**Interfaces:**
- Produces:
  - `struct ShareConfig { std::string host_path; std::string tag; bool read_only = false; };`
  - `Result<ShareConfig> ParseShareOption(std::string_view spec);`
  - `Status ValidateShareConfigs(const std::vector<ShareConfig>& shares);`
  - `class FuseServer`:
    - `static Result<std::unique_ptr<FuseServer>> Create(ShareConfig cfg);`
    - `void HandleRequest(std::span<const uint8_t> in_bytes, std::vector<uint8_t>& out_buf, size_t max_out_bytes);`
    - `void Reset();`
    - `const ShareConfig& Config() const noexcept;`

- [ ] **Step 1:** Implement `src/fs/fuse_protocol.hpp` (FUSE v7.31 structs, opcodes, flags, `static_assert` ABI layout checks) and `src/fs/fuse_abi_translate.hpp` (`HostErrnoToLinux`, `LinuxOpenFlagsToHost`, `HostStatToFuseAttr`, `HostModeToLinuxDType`).
- [ ] **Step 2:** Implement `src/fs/share_config.{hpp,cpp}` (`ParseShareOption`, `ValidateShareConfigs` enforcing max 4 shares, unique non-empty tags <= 36 bytes, valid existing host directory).
- [ ] **Step 3:** Implement `src/fs/fuse_server.{hpp,cpp}` (`openat`-anchored `dir_fd` + `{parent_id, name}` inode table, open `fh` table, snapshot `dir_handles`, full FUSE v7.31 opcode set, `:ro` `-EROFS` enforcement, `Reset()`).
- [ ] **Step 4:** Wire `prism_fs` into `CMakeLists.txt` and write `tests/unit/test_virtio_fs.cpp` covering `ShareOptionParser`, `FuseAbiTranslate`, full `FuseServer` opcode lifecycle, `READDIRPLUS` pagination & `nlookup` accounting, open-then-unlink, `:ro` enforcement, and symlink/`..` escape rejection.
- [ ] **Step 5:** Build and run `ctest --preset default -R VirtioFsTest --output-on-failure` and verify PASS.
- [ ] **Step 6:** Commit (`feat(fs): add FUSE v7.31 protocol, ABI translation, share config, and sandboxed server`).

---

### Task 2: `VirtioFsBackend` & VirtIO-MMIO Slots `4..7`

**Files:**
- Modify: `src/devices/virt_map.hpp` (add `kVirtioFsSlotBase = 4U`, `kVirtioFsMaxShares = 4U`)
- Create: `src/devices/virtio_fs.hpp`
- Create: `src/devices/virtio_fs.cpp`
- Modify: `CMakeLists.txt` (add `src/devices/virtio_fs.cpp` to `prism_devices`, link `prism_fs`)
- Modify: `tests/unit/test_virtio_fs.cpp` (add `VirtioFsBackend` transport, config space, scatter-gather DMA, SMC code-page notification, `FORGET` zero-writable-desc completion, and `OnReset()` tests)

**Interfaces:**
- Consumes: `FuseServer`, `ShareConfig`, `VirtioDeviceBackend`, `VirtioTransportAccess`.
- Produces:
  - `virt_map::kVirtioFsSlotBase = 4U`, `virt_map::kVirtioFsMaxShares = 4U`
  - `class VirtioFsBackend final : public VirtioDeviceBackend` (`DeviceId() == 26U`, hiprio queue `0` max `128`, request queue `1` max `256`, 40-byte config space).

- [ ] **Step 1:** Update `src/devices/virt_map.hpp` and implement `src/devices/virtio_fs.{hpp,cpp}`.
- [ ] **Step 2:** Wire `src/devices/virtio_fs.cpp` and `prism_fs` link into `CMakeLists.txt`.
- [ ] **Step 3:** Add `VirtioFsTest.VirtioFsTransportConfigScatterGatherSmcForgetAndReset` to `tests/unit/test_virtio_fs.cpp`.
- [ ] **Step 4:** Build and run `ctest --preset default -R VirtioFsTest --output-on-failure` and verify PASS.
- [ ] **Step 5:** Commit (`feat(devices): add VirtioFsBackend and VirtIO-MMIO slots 4-7`).

---

### Task 3: Wire `--share` into `VirtBoard`, `Machine`, and `main.cpp`

**Files:**
- Modify: `src/machine/virt_board.hpp`, `src/machine/virt_board.cpp`
- Modify: `src/machine/machine.hpp`, `src/machine/machine.cpp`
- Modify: `src/main.cpp`
- Modify: `CMakeLists.txt` (`prism_machine` links `prism_fs` PUBLIC)
- Modify: `tests/unit/test_machine_components.cpp` (add `VirtBoardMountsVirtioFsInSlots4To7`)

**Interfaces:**
- Consumes: `ShareConfig`, `ParseShareOption`, `ValidateShareConfigs`, `FuseServer::Create`, `VirtioFsBackend`.
- Produces: `MachineConfig::shares`, `VirtBoardConfig::shares`, repeatable CLI `--share <host_dir>[:<tag>][:ro|:rw]`.

- [ ] **Step 1:** Add `shares` to `VirtBoardConfig`, mount up to 4 `VirtioFsBackend` devices into Slots `4..7` in `VirtBoard::Create`, and add `shares` to `MachineConfig` + pass-through in `Machine::Create`.
- [ ] **Step 2:** Add repeatable `--share` CLI option + validation in `src/main.cpp`.
- [ ] **Step 3:** Add `MachineComponentsTest.VirtBoardMountsVirtioFsInSlots4To7` to `tests/unit/test_machine_components.cpp`.
- [ ] **Step 4:** Build and run `ctest --preset default -R "VirtioFsTest|MachineComponentsTest" --output-on-failure` and verify PASS.
- [ ] **Step 5:** Commit (`feat(machine): wire VirtIO-fs shares into VirtBoard, Machine, and --share CLI`).

---

### Task 4: Linux `virtiofs` Modules, Persistent Alpine Rootfs Mode, and Offline System Tests

**Files:**
- Modify: `scripts/fetch-linux.sh` (bundle `fuse.ko` + `virtiofs.ko`, add `root=` `switch_root` support in initramfs `/init`, add `--rootfs` / `--rootfs-mb` builder using official `alpine-minirootfs` with `prism-rv` + `virtiofs` zero-host-dep fallback)
- Modify: `scripts/run-linux.sh` (add `--share` and `--rootfs [PATH]`)
- Modify: `tests/system/test_linux_boot.py` (add `test_linux_virtio_fs_bidirectional_ro_and_warm_reboot[smp1/smp3]` and `test_linux_persistent_ext4_switch_root_across_warm_reboot`)

- [ ] **Step 1:** Update `scripts/fetch-linux.sh` and rebuild `tmp/linux/initramfs.cpio.gz` offline (`./scripts/fetch-linux.sh --rebuild-initramfs`).
- [ ] **Step 2:** Update `scripts/run-linux.sh` with `--share` and `--rootfs` options.
- [ ] **Step 3:** Add the two 100%-offline end-to-end tests in `tests/system/test_linux_boot.py` and run `pytest tests/system/test_linux_boot.py -v`.
- [ ] **Step 4:** Commit (`feat(linux): add virtiofs modules, persistent Alpine rootfs mode, and offline system tests`).

---

### Task 5: Full Verification Gate & Update `docs/QEMU_GAPS.md` + `docs/ROADMAP.md`

**Files:**
- Modify: `docs/QEMU_GAPS.md`
- Modify: `docs/ROADMAP.md`

- [ ] **Step 1:** Run `clang-format --dry-run --Werror` across all `src/` and `tests/` C++ files.
- [ ] **Step 2:** Build and run full CTest across Release (`default`), Debug (`debug`), and ASan+UBSan (`asan-ubsan`).
- [ ] **Step 3:** Run full fast system suite (`test_riscv_tests.py`, `test_linux_boot.py`, `test_gdb_stub.py`) and `xv6-riscv --smp 3` (`test_xv6_smp.py`).
- [ ] **Step 4:** Update `docs/QEMU_GAPS.md` (mark completed devices and record async `VirtIO-fs`/`VirtIO-blk` worker pool gap) and `docs/ROADMAP.md` (mark Phase 10 completed with verified metrics), then commit (`docs(roadmap): record VirtIO-fs, persistent rootfs, and async VirtIO I/O gap`).
