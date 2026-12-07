# `prism-rv` Engineering Roadmap

> **Completed Baseline (Phases 1–6 ✅):** `prism-rv` already ships an `RV64GC + Zicsr + Zifencei + Zicntr + Sstc` multi-hart SMP emulator (`--smp 1..8`) with ARM64 and SysV `x86_64` JIT backends (macOS & Linux CI), Sv39 MMU + 4-bank SoftTLB + page-granular SMC invalidation, GDB remote stub, and upstream `OpenSBI + Linux 6.12 LTS + BusyBox + ext4` boot (full Phase 1–6 records are preserved in git history).

This roadmap covers the next evolution of `prism-rv`: upgrading the device and host I/O architecture in-place (zero parallel legacy paths) and turning the booted Linux guest into a practical, connected, headless RISC-V virtual machine.

```mermaid
flowchart LR
    P7["Phase 7 ✅<br/>Device, VirtIO-MMIO &<br/>Async I/O Architecture"]
    P8["Phase 8 ✅<br/>Interactive TTY, Goldfish RTC<br/>& VirtIO-RNG"]
    P9["Phase 9 ✅<br/>User-Mode Networking &<br/>Port Forwarding (VirtIO-net)"]
    P10["Phase 10 ✅<br/>Host Shared Directory<br/>(VirtIO-fs) & Persistent Rootfs"]

    P7 --> P8
    P8 --> P9
    P9 --> P10
```

---

## Phase 7 — Device, VirtIO-MMIO & Async I/O Architecture Upgrade *(Completed ✅)*

**Why first:** Upgraded the device subsystem from five hard-coded synchronous peripherals into an extensible multi-device, async-I/O-capable platform — migrating **all existing devices in-place** (no parallel legacy paths) and proving 100% regression parity before adding new peripherals.

- **Delivered:**
  1. **Unified `VirtioMmioDevice` Transport + Multi-Queue `Virtqueue` (`src/devices/virtio_mmio.{hpp,cpp}`)**
     - Extracted the VirtIO-MMIO v2 (VirtIO 1.2 §4.2) register state machine, multi-queue support (`QueueSel` `0..N-1`, configurable `QueueNumMax`), split-virtqueue descriptor chain traversal (including `VIRTQ_DESC_F_INDIRECT` expansion and malformed/nested/cyclic rejection), acquire/release ring atomics with unaligned fallback, DMA helpers with automatic 4 KiB SMC code-page notification, `ConfigGeneration` + config-change IRQ, and thread-safe async `WithLockedAccess` RX push.
     - **In-place migration:** Replaced monolithic `VirtioBlk` with `VirtioBlkBackend final : public VirtioDeviceBackend` (`kQueueNumMax = 128`), deleting all duplicated transport/virtqueue logic.
  2. **Unified Host Async I/O Event Loop & Single/Multi-Hart WFI Wakeup (`src/machine/io_event_loop.{hpp,cpp}`)**
     - Implemented a portable POSIX `poll()` + self-pipe `IoEventLoop` running on a dedicated background host I/O thread (with `PollOnce()` for deterministic unit tests, one-shot/repeating timers, re-entrant-safe removal, and cross-thread synchronous `RemoveFd` barriers).
     - **In-place migration:** Migrated `HostConsole` onto `IoEventLoop` (removing `PollStdin`/`PollWithExtraFd` and Hart 0's periodic stdin polling), wired `on_irq_wake` unconditionally for both `--smp 1` and `--smp N`, unified single-hart and multi-hart WFI into one `SmpCoordinator::HandleWfiIdle`, and integrated one-shot `GdbStub` wakeups safely around `ServeUntilResume`.
  3. **Uniform `Device::Reset()`, 8-Slot VirtIO-MMIO Board Registry & Single-Source DTB Generation**
     - Added `Device::Reset()` across `Clint`, `Plic`, `Uart16550`, `SifiveTest`, and `VirtioMmioDevice` plus `VirtBoard::ResetDevices()`.
     - Defined QEMU `virt`'s 8-slot VirtIO-MMIO bus (`0x1000_1000..0x1000_8000`, PLIC IRQs `1..8`, Slot 0 = `VirtioBlkBackend`) and header-only `virt_map::VirtioMmioSlotDesc` driving both `AddressSpace::RegisterMmio` and `BuildVirtFdt` without coupling `prism_loader` to `prism_devices`.
- **Verified Results (Apple Silicon ARM64):**
  - Zero parallel legacy paths remaining (`clang-format` clean across entire repo, zero compiler warnings).
  - CTest (`prism_unit_tests` + `prism_diff_tests`): **232 / 232 pass** across **Release** (`1.07 s`), **Debug** (plus 20× GDB WFI `Ctrl-C` stress pass), and **ASan/UBSan** (`5.06 s`, zero leaks/UAF/UB).
  - Fast system test suite (`riscv-tests` 427 + `riscv64-elf-gdb` stub + Linux 6.12 `--smp 1`/`--smp 3` ext4): **430 / 430 pass** in **3.83 s**.
  - Unmodified `xv6-riscv --smp 3` (`test_xv6_smp.py`: boot + 2× `usertests -q` + full `usertests` + `Ctrl-A x` shutdown): **pass** in **65.69 s**.

---

## Phase 8 — Interactive Terminal UX, Goldfish RTC, VirtIO-RNG & Warm Reboot *(Completed ✅)*

**Why here:** Delivered a full interactive Linux terminal experience (controlling TTY + job control, raw signal passthrough, live terminal resize), accurate host UTC time, hardware CSPRNG entropy, and true warm reboot on top of Phase 7's `VirtioMmioDevice` transport and `IoEventLoop`.

- **Delivered:**
  1. **Interactive Controlling TTY, Raw Signal Passthrough & `VirtioConsole` Resize (`src/devices/virtio_console.{hpp,cpp}`, `src/machine/host_console.{hpp,cpp}`, `scripts/fetch-linux.sh`)**
     - Upgraded Linux initramfs `/init` to install BusyBox `/sbin/init`, `/sbin/reboot`, `/sbin/poweroff`, and `/etc/inittab` (`respawn:-/bin/sh` on `/dev/hvc0` with `/dev/ttyS0` fallback), eliminating `/bin/sh: can't access tty; job control turned off` and enabling full shell job control.
     - Cleared host `ISIG` in interactive raw TTY mode (matching QEMU `-nographic`) so `Ctrl+C`, `Ctrl+Z`, and `Ctrl+\` pass directly to guest foreground jobs, while preserving `Ctrl-A x` (exit), `Ctrl-A a` (literal `0x01`), and `Ctrl-A h`/`?` (help).
     - Implemented single-port `VirtioConsoleBackend` (Slot 2, `0x1000_3000`, IRQ 3, DeviceID `3`, `VIRTIO_CONSOLE_F_SIZE`), async-signal-safe `SIGWINCH` self-pipe + `TIOCGWINSZ` resize propagation via VirtIO config-change IRQ, and `--console <auto|uart|virtio>` input routing.
  2. **Goldfish RTC (`src/devices/goldfish_rtc.{hpp,cpp}`, `src/loader/fdt_builder.cpp`)**
     - Implemented QEMU `virt`-compatible Goldfish RTC at `0x0010_1000` (4 KiB, PLIC IRQ 11, `/soc/rtc@101000` `google,goldfish-rtc`) with atomic 64-bit host UTC nanosecond latch (`TIME_LOW`/`TIME_HIGH`), side-effect-free `Peek()`, guest time offset writes, and lock-safe `IoEventLoop` alarm callbacks, activating Alpine's built-in `CONFIG_RTC_DRV_GOLDFISH=y` + `CONFIG_RTC_HCTOSYS=y`.
  3. **Shared Host CSPRNG & `VirtioRngBackend` (`src/core/host_entropy.{hpp,cpp}`, `src/devices/virtio_rng.{hpp,cpp}`)**
     - Extracted portable host CSPRNG (`arc4random_buf` / `getrandom` / `/dev/urandom`) shared by FDT `/chosen/rng-seed` and single-queue `VirtioRngBackend` (Slot 1, `0x1000_2000`, IRQ 2, DeviceID `4`, `virtio-rng.ko` -> `/dev/hwrng`).
  4. **True Warm Reboot (`SifiveTest` `0x7777` + `--no-reboot`)**
     - Added `CsrBank::Reset()`, `AddressSpace::ClearDram()`, `SifiveTest` distinct `ResetCallback`, `VirtBoard::ReloadBootImages()`, `SmpCoordinator::RequestReboot()` / `PrepareForReboot()`, and `Machine::PerformWarmReboot()`, reloading DRAM/DTB/peripherals/harts cleanly on guest `reboot -f` while preserving `--stats`/`--max-insns` accounting and `--gdb` sessions (or exiting cleanly with `--no-reboot`).
- **Verified Results (Apple Silicon ARM64):**
  - `clang-format --dry-run --Werror` clean across entire repo; zero compiler warnings.
  - CTest (`prism_unit_tests` + `prism_diff_tests`): **238 / 238 pass** across **Release** (`1.13 s`), **Debug** (`4.85 s`), and **ASan/UBSan** (`4.19 s`, zero leaks/UAF/UB).
  - Fast system test suite (`riscv-tests` 427 + `riscv64-elf-gdb` stub + Linux 6.12 `--smp 1`/`--smp 3` ext4/RTC/RNG/`hvc0` + interactive `Ctrl+C`/`SIGWINCH` resize/warm reboot/`--no-reboot`/`--console uart`): **431 / 431 pass** (`4.29 s` + `0.35 s`).
  - Unmodified `xv6-riscv --smp 3` (`test_xv6_smp.py`: boot + 2× `usertests -q` + full `usertests` + `Ctrl-A x` shutdown): **pass** in **61.67 s**.

---

## Phase 9 — User-Mode Networking & Port Forwarding (`VirtIO-net`) *(Completed ✅)*

**Why here:** Turned `prism-rv` into a connected headless Linux VM capable of outbound IPv4 TCP/UDP/DNS/ICMP and exposing guest TCP services to the host with zero `sudo`/root privileges on macOS and Linux.

- **Delivered:**
  1. **`IoEventLoop::Post`, `NetBackend` Interface & `VirtioNetBackend` (`src/machine/io_event_loop.{hpp,cpp}`, `src/devices/net_backend.hpp`, `src/devices/virtio_net.{hpp,cpp}`)**
     - Split `IoEventLoop` into `prism_io` static library and added thread-safe `IoEventLoop::Post(TaskCallback)` with self-pipe wakeup so CPU hart threads can safely dispatch guest TX frames to the single I/O loop thread without touching lwIP concurrently.
     - Implemented `VirtioNetBackend` (Slot 3, `0x1000_4000`, PLIC IRQ 4, DeviceID `1`, RX queue `0` + TX queue `1`, `VIRTIO_NET_F_MAC`, `VIRTIO_NET_F_STATUS`, 12-byte `virtio_net_hdr_v1`, bounded `rx_pending_` tail-drop queue, SMC code-page notification, and NIC-only `OnReset()`).
  2. **Vendored `lwIP` 2.2.1 `NO_SYS=1` Overlay Port & Rootless C++20 `UserNetBackend` (`cmake/vcpkg-ports/lwip/`, `src/net/`)**
     - Added local vcpkg overlay port for upstream `lwIP` `STABLE-2_2_1_RELEASE` (`NO_SYS=1`, `MEM_LIBC_MALLOC=1`, `MEMP_MEM_MALLOC=1`, zero `glib`) with a minimal 14-line `LWIP_TCP_TRANSPARENT_PROXY` patch enabling non-local IPv4 TCP acceptance and wildcard `0.0.0.0:0` listening while preserving exact 4-tuples.
     - Implemented `prism_net`: QEMU-compatible `--net user[,hostfwd=...]` and repeatable `--hostfwd tcp:[hostaddr]:<hostport>-[guestaddr]:<guestport>` parser (`net_config`), Ethernet/ARP/IPv4/UDP/ICMP helpers (`net_packets`), stateless DHCPv4 server (`10.0.2.15/24`, gateway `10.0.2.2`, DNS `10.0.2.3`), UDP NAT/DNS forwarder (`udp_nat`), and `UserNetBackend` (ARP, ICMP Echo, bidirectional non-blocking TCP NAT proxy with backpressure + half-close + `SO_NOSIGPIPE`/`MSG_NOSIGNAL`, eager `hostfwd` listeners preserved across warm reboot).
  3. **Machine Integration, CLI & Linux Guest Bring-Up (`src/machine/virt_board.{hpp,cpp}`, `src/machine/machine.{hpp,cpp}`, `src/main.cpp`, `scripts/fetch-linux.sh`, `scripts/run-linux.sh`)**
     - Wired `VirtioNetBackend` into Slot 3, `--net <none|user[,hostfwd=...]>` / `--hostfwd <spec>` CLI options (default `--net none` for `prism-rv`, default `--net user` for `scripts/run-linux.sh` with `--no-net` and `--hostfwd`), and warm-reboot `user_net_->Reset()` teardown.
     - Bundled Alpine `af_packet.ko`, `failover.ko`, `net_failover.ko`, and `virtio_net.ko`, `/tmp`, and `/etc/udhcpc.script` in `initramfs.cpio.gz` so Linux guests automatically bring up `eth0` via DHCP at boot.
- **Verified Results (Apple Silicon ARM64):**
  - `clang-format --dry-run --Werror` clean across entire repo; zero compiler warnings.
  - CTest (`prism_unit_tests` + `prism_diff_tests`): **245 / 245 pass** across **Release** (`1.62 s`), **Debug** (`5.85 s`), and **ASan/UBSan** (`5.24 s`, zero leaks/UAF/UB).
  - Fast system test suite (**433 / 433 pass**): `riscv-tests` (**427 / 427**, `1.93 s`), `riscv64-elf-gdb` stub (**1 / 1**, `0.34 s`), and Linux 6.12 tests (**5 / 5**, `9.24 s`) including fully offline `--smp 1` & `--smp 3` VirtIO-net DHCP (`10.0.2.15/24`, `/etc/resolv.conf` `10.0.2.3`), `ping 10.0.2.2`, 68 KiB outbound HTTP `wget` SHA-256 verification, inbound `hostfwd` TCP forwarding, and warm-reboot network recovery.
  - Unmodified `xv6-riscv --smp 3` (`test_xv6_smp.py`: boot + 2× `usertests -q` + full `usertests` + `Ctrl-A x` shutdown): **pass** in **64.10 s**.

---

## Phase 10 — Host Shared Directory (`VirtIO-fs`) & Persistent Rootfs *(Completed ✅)*

**Why here:** Completed the practical headless Linux VM workflow by adding native host-guest directory sharing compatible with upstream Alpine `linux-lts` (`CONFIG_VIRTIO_FS=m`; `CONFIG_9P_FS` is disabled) and an optional persistent Alpine ext4 rootfs mode.

- **Delivered:**
  1. **Embedded Cross-Platform Sandboxed FUSE v7.31 Server (`prism_fs`: `src/fs/{fuse_protocol.hpp,fuse_abi_translate.hpp,share_config.{hpp,cpp},fuse_server.{hpp,cpp}}`)**
     - Pure C++20 + POSIX `openat`/`fstatat`/`readdir`/`unlinkat`/`renameat`/`mkdirat`/`symlinkat`/`linkat` FUSE v7.31 server with zero external dependencies (no `libfuse` or `macFUSE`).
     - Strict root-fd & `dir_fd` + `O_NOFOLLOW` confinement preventing `..`, `/`, and host-symlink escapes, deterministic `OPENDIR`/`READDIR`/`READDIRPLUS` snapshot pagination, open-then-unlink POSIX semantics, read-only (`:ro`) `-EROFS` enforcement, and full Linux RISC-V ↔ host `errno`/`O_*` ABI translation (including macOS `O_APPEND` stripping).
     - Repeatable `--share <host_dir>[:<tag>][:ro|:rw]` parser and validator (up to 4 concurrent shares, unique tags `<= 36` bytes).
  2. **`VirtioFsBackend` & VirtIO-MMIO Slots `4..7` (`src/devices/virtio_fs.{hpp,cpp}`, `src/devices/virt_map.hpp`, `src/machine/virt_board.{hpp,cpp}`, `src/machine/machine.{hpp,cpp}`, `src/main.cpp`)**
     - Implemented VirtIO 1.2 §5.11 filesystem backend (`DeviceID = 26`, 40-byte config space, hiprio queue `0` + request queue `1`, scatter-gather DMA with automatic SMC code-page notification, zero-writable-descriptor `FORGET` completion, and warm-reboot `OnReset()` cleanup).
     - Decoupled `FuseServer` from `VirtioFsBackend` and documented the async worker-pool (`vhost-user-fs` / `virtiofsd`) evolution gap in `docs/QEMU_GAPS.md`.
  3. **Linux `virtiofs` Bring-Up & Persistent Alpine Rootfs Mode (`scripts/fetch-linux.sh`, `scripts/run-linux.sh`)**
     - Bundled Alpine `fuse.ko` and `virtiofs.ko` into `initramfs.cpio.gz` and added `root=<dev>` → `switch_root` support in `/init` while preserving fast ephemeral initramfs boot by default.
     - Added `scripts/fetch-linux.sh --rootfs` (official `alpine-minirootfs` + `apk-tools` + kernel modules -> `tmp/linux/rootfs.ext4`, with zero-host-dependency `prism-rv` + `VirtIO-fs` self-bootstrap fallback when host `mke2fs` is absent) and `scripts/run-linux.sh --rootfs` / `--share`.
- **Verified Results (Apple Silicon ARM64):**
  - `clang-format --dry-run --Werror` clean across entire repo; zero compiler warnings.
  - CTest (`prism_unit_tests` + `prism_diff_tests`): **251 / 251 pass** across **Release** (`1.66 s`), **Debug** (`5.73 s`), and **ASan/UBSan** (`5.07 s`, zero leaks/UAF/UB).
  - Fast system test suite (**436 / 436 pass**): `riscv-tests` + `riscv64-elf-gdb` stub (**428 / 428**, `1.77 s`) and Linux 6.12 tests (**8 / 8**, `15.18 s`) including fully offline `--smp 1` & `--smp 3` multi-share `VirtIO-fs` (`rw` + `:ro`, 192 KiB SHA-256, host-symlink confinement, warm-reboot remount) and offline `switch_root` persistent ext4 rootfs survival across warm reboot.
  - Unmodified `xv6-riscv --smp 3` (`test_xv6_smp.py`: boot + 2× `usertests -q` + full `usertests` + `Ctrl-A x` shutdown): **pass** in **61.99 s**.
