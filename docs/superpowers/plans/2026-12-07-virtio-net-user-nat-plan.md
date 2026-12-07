# VirtIO-net, lwIP User-Mode NAT & Port Forwarding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver rootless, cross-platform IPv4 user-mode networking and TCP port forwarding (`hostfwd`) for `prism-rv` via VirtIO-net (Slot 3) and `lwIP` 2.2.1 (`NO_SYS=1`) driven on `IoEventLoop`.

**Architecture:** Extract `io_event_loop.cpp` into `prism_io` and add `IoEventLoop::Post()` so CPU hart threads hand VirtIO-net TX frames off to the single `IoEventLoop` thread without blocking or concurrent `lwIP` access. Package `lwIP` 2.2.1 as a pure-C local vcpkg overlay port (`cmake/vcpkg-ports/lwip/`) with a ~20-line transparent TCP proxy patch, pair it with C++20 L2/ARP, DHCP, ICMP, UDP NAT (DNS forwarding), and POSIX non-blocking TCP socket bridging in `prism_net`, and wire `VirtioNetBackend` (Slot 3) into `VirtBoard`, `Machine`, CLI, and Alpine Linux initramfs.

**Tech Stack:** C++20, CMake, vcpkg overlay port (`lwIP` 2.2.1 `NO_SYS=1`), POSIX non-blocking sockets / `poll()`, GTest, BusyBox `udhcpc` / `wget` / `nc` / `ping`, pytest system tests.

**Spec:** `docs/superpowers/specs/2026-12-07-virtio-net-user-nat-design.md`

## Global Constraints

- C++20, zero C++ exceptions in `src/`, `-Wall -Wextra -Wpedantic` clean, `.clang-format` clean, logical blank lines and detailed comments.
- Zero `glib` dependency; portable across macOS ARM64 and Linux (ARM64 + `x86_64`).
- Preserve CMake DAG: `prism_loader` must NOT link `prism_devices`/`prism_net`; `prism_devices` must NOT link `prism_io`/`prism_net`/`prism_machine`; `prism_net` links `prism_core`, `prism_io`, `prism_devices`, `lwip::lwip`.
- Strict concurrency invariant: 100% of `lwIP` calls, timers, and host socket operations execute exclusively on the single `IoEventLoop` thread.
- Strict NIC vs. NAT reset split: `VirtioNetBackend::OnReset()` (which runs under `VirtioMmioDevice::mu_` on guest `Status = 0` writes) clears ONLY NIC-side `rx_pending_`; `UserNetBackend::Reset()` is invoked exclusively by `Machine::PerformWarmReboot()` while `IoEventLoop` is stopped.
- All automated unit and system tests must pass 100% offline (zero external internet access).
- Incremental grouped commits with descriptive technical messages (no milestone/phase numbering).

## Review Focus

- **Guest `Status = 0` reset while `IoEventLoop` is active:** Linux `virtio_net.ko` resets the NIC during probe and link-down; `VirtioNetBackend::OnReset()` must never touch `lwIP` or block waiting on `IoEventLoop` (zero ABBA deadlock), and `PushRxFrame()` must drop frames cleanly while `!transport.QueueReady(kQueueRx)`.
- **`SIGPIPE` & `ECONNREFUSED` resilience on host sockets:** Broken host peers must never kill `prism-rv` (`SO_NOSIGPIPE` on macOS / `MSG_NOSIGNAL` on Linux), and immediate or async `connect()` failures must `tcp_abort(pcb)` cleanly without leaking fds or watches.
- **`lwIP` `tcp_err` ownership pitfall:** Inside `OnTcpErr`, `lwIP` has ALREADY freed `pcb`; the handler must null out `pcb` without calling `tcp_close`/`tcp_abort`, remove the `IoEventLoop` watch, and close `host_fd`.
- **Bidirectional TCP backpressure under ≥ 64 KiB bursts:** Guest → host calls `tcp_recved()` strictly for bytes written to `host_fd`; host → guest pauses `PollEvents::kRead` when `tcp_sndbuf(pcb) == 0` and resumes in `OnTcpSent`.
- **Warm reboot `hostfwd` preservation:** Active guest TCP/UDP NAT flows must be torn down on `UserNetBackend::Reset()`, while bound `hostfwd` listening sockets (including ephemeral port `0` bindings) remain open and re-attach cleanly on the next boot pass.

---

### Task 1: `prism_io` Split, `IoEventLoop::Post()`, `NetBackend` Interface & `VirtioNetBackend` (Slot 3)

**Files:**
- Modify: `CMakeLists.txt` (extract `prism_io` from `prism_machine`, add `src/devices/virtio_net.cpp` to `prism_devices`)
- Modify: `src/machine/io_event_loop.hpp`, `src/machine/io_event_loop.cpp` (`Post(TaskCallback)`)
- Modify: `src/devices/virt_map.hpp` (`kVirtioNetSlot = 3U`)
- Create: `src/devices/net_backend.hpp`
- Create: `src/devices/virtio_net.hpp`, `src/devices/virtio_net.cpp`
- Test: `tests/unit/test_machine_components.cpp`, `tests/unit/test_devices.cpp`

**Interfaces:**
- Produces: `IoEventLoop::Post(TaskCallback)`, `NetBackend` abstract L2 interface, `VirtioNetBackend final : public VirtioDeviceBackend` (`kDeviceIdNet = 1U`, `kQueueRx = 0U`, `kQueueTx = 1U`, `PushRxFrame(std::span<const uint8_t>, VirtioTransportAccess&)`).

- [ ] **Step 1: Split `prism_io` in `CMakeLists.txt` and implement `IoEventLoop::Post()`**
- [ ] **Step 2: Add `kVirtioNetSlot = 3U`, `src/devices/net_backend.hpp`, and `src/devices/virtio_net.{hpp,cpp}`**
- [ ] **Step 3: Add `IoEventLoopTest.PostRunsTasksOnLoopThreadAndWakesPoll` and `DevicesTest.VirtioNetConfigTxRxBufferingSmcAndReset`**
- [ ] **Step 4: Format, build, run CTest, and commit**
  - `git commit -m "feat(net): add IoEventLoop::Post, NetBackend interface, and VirtioNetBackend"`

---

### Task 2: Local `lwIP` 2.2.1 (`NO_SYS=1`) vcpkg Overlay Port with Transparent TCP Proxy Patch

**Files:**
- Create: `cmake/vcpkg-ports/lwip/vcpkg.json`
- Create: `cmake/vcpkg-ports/lwip/portfile.cmake`
- Create: `cmake/vcpkg-ports/lwip/CMakeLists.txt`
- Create: `cmake/vcpkg-ports/lwip/lwipopts.h`
- Create: `cmake/vcpkg-ports/lwip/arch/cc.h`
- Create: `cmake/vcpkg-ports/lwip/sys_arch.c`
- Create: `cmake/vcpkg-ports/lwip/lwip-config.cmake.in`
- Create: `cmake/vcpkg-ports/lwip/transparent-proxy.patch`
- Modify: `vcpkg.json`, `CMakeLists.txt` (`find_package(lwip CONFIG REQUIRED)`)

**Interfaces:**
- Produces: CMake target `lwip::lwip` compiled with `NO_SYS=1`, `LWIP_IPV4=1`, `LWIP_TCP=1`, `MEM_LIBC_MALLOC=1`, `MEMP_MEM_MALLOC=1`, `LWIP_TCP_TRANSPARENT_PROXY=1`, and `tcp_listen_any(struct tcp_pcb*)`.

- [ ] **Step 1: Pin `lwip-tcpip/lwip` `STABLE-2_2_1_RELEASE` commit/SHA512 and author `transparent-proxy.patch` (~20 lines in `ip4.c` + `tcp_in.c` + `tcp.c`/`tcp.h`)**
- [ ] **Step 2: Author overlay port files (`vcpkg.json`, `portfile.cmake`, `CMakeLists.txt`, `lwipopts.h`, `arch/cc.h`, `sys_arch.c`, `lwip-config.cmake.in`)**
- [ ] **Step 3: Register `lwip` in root `vcpkg.json` and `CMakeLists.txt`, verify clean configure & build on `default`, `debug`, and `asan-ubsan`**
- [ ] **Step 4: Commit overlay port & build integration**
  - `git commit -m "build(vcpkg): add lwIP 2.2.1 NO_SYS overlay port with transparent TCP proxy patch"`

---

### Task 3: Net Config Parser, Packet Helpers, DHCP Server & UDP NAT Proxy (`src/net/`)

**Files:**
- Create: `src/net/net_config.hpp`, `src/net/net_config.cpp`
- Create: `src/net/net_packets.hpp`
- Create: `src/net/dhcp_server.hpp`, `src/net/dhcp_server.cpp`
- Create: `src/net/udp_nat.hpp`, `src/net/udp_nat.cpp`
- Modify: `CMakeLists.txt` (add `prism_net` library + `tests/unit/test_net.cpp`)
- Create: `tests/unit/test_net.cpp`

**Interfaces:**
- Produces: `HostFwdRule`, `UserNetConfig`, `ParseHostFwdRule`, `ParseNetOption`, `ResolveHostDnsServer`, `DhcpServer`, `UdpNatProxy`, L2/IPv4/UDP/ICMP wire & checksum helpers.

- [ ] **Step 1: Implement `net_config.{hpp,cpp}` and `net_packets.hpp`**
- [ ] **Step 2: Implement `dhcp_server.{hpp,cpp}` and `udp_nat.{hpp,cpp}`**
- [ ] **Step 3: Add `prism_net` target and unit tests in `tests/unit/test_net.cpp` (option parsing, DHCP handshake, UDP NAT + DNS override forwarding)**
- [ ] **Step 4: Format, build, run `NetTest.*`, and commit**
  - `git commit -m "feat(net): add net option parser, packet helpers, DHCP server, and UDP NAT proxy"`

---

### Task 4: `UserNetBackend` (`lwIP` TCP Outbound NAT + Inbound `hostfwd` + ARP/ICMP)

**Files:**
- Create: `src/net/user_net_backend.hpp`, `src/net/user_net_backend.cpp`
- Modify: `CMakeLists.txt` (add `user_net_backend.cpp` to `prism_net`)
- Modify: `tests/unit/test_net.cpp`

**Interfaces:**
- Consumes: `IoEventLoop`, `NetBackend`, `DhcpServer`, `UdpNatProxy`, `lwip::lwip`.
- Produces: `UserNetBackend final : public NetBackend` (`Create`, `AttachToEventLoop`, `DetachFromEventLoop`, `SendFrame`, `Reset`, `BoundHostFwdPorts`).

- [ ] **Step 1: Implement `UserNetBackend` (ARP responder for `10.0.2.2`/`10.0.2.3`, ICMP Echo, `lwIP` L3 `netif` + wildcard `tcp_listen_any`, bidirectional `TcpProxyConn` with backpressure/half-close/`SIGPIPE` protection, `hostfwd` listeners + `tcp_connect`, warm-reboot `Reset()` preserving bound listeners)**
- [ ] **Step 2: Add unit tests in `tests/unit/test_net.cpp` covering ARP, ICMP, outbound TCP NAT (including ≥ 64 KiB backpressure + `ECONNREFUSED` `RST`), inbound TCP `hostfwd`, half-close, and `Reset()` listener preservation**
- [ ] **Step 3: Format, build, run `NetTest.*` (including under ASan/UBSan), and commit**
  - `git commit -m "feat(net): implement lwIP-backed UserNetBackend with TCP NAT and hostfwd"`

---

### Task 5: Wire `VirtioNet` & `UserNetBackend` into `VirtBoard`, `Machine`, Warm Reboot & CLI

**Files:**
- Modify: `CMakeLists.txt` (link `prism_net` into `prism_machine`)
- Modify: `src/machine/virt_board.hpp`, `src/machine/virt_board.cpp` (`net_backend`, Slot 3 mounting, `VirtioNetDev()` / `VirtioNet()`)
- Modify: `src/machine/machine.hpp`, `src/machine/machine.cpp` (`NetMode`, `hostfwd_rules`, `user_net_`, `AttachToEventLoop`/`DetachFromEventLoop`, warm reboot `user_net_->Reset()`)
- Modify: `src/main.cpp` (`--net`, `--hostfwd`)
- Modify: `tests/unit/test_fdt_boot.cpp` or `tests/unit/test_machine_components.cpp`

**Interfaces:**
- Produces: CLI `--net <none|user[,hostfwd=...]>` and repeatable `--hostfwd <spec>`; full `Machine` + `VirtBoard` + warm-reboot networking integration.

- [ ] **Step 1: Wire `VirtioNetBackend` into `VirtBoard` (Slot 3) and `UserNetBackend` into `Machine` + `PerformWarmReboot()`**
- [ ] **Step 2: Add `--net` and repeatable `--hostfwd` flags in `src/main.cpp`**
- [ ] **Step 3: Add unit test verifying `VirtBoard` Slot 3 DTB node (`virtio_mmio@10004000`) and `Machine` `--net user` lifecycle**
- [ ] **Step 4: Format, build, run full CTest, and commit**
  - `git commit -m "feat(machine): wire VirtIO-net, UserNetBackend, warm reboot reset, and --net/--hostfwd CLI"`

---

### Task 6: Linux Initramfs Upgrade (`virtio_net.ko` + `udhcpc`), Offline System Tests & Full Verification Gate

**Files:**
- Modify: `scripts/fetch-linux.sh` (extract `failover`, `net_failover`, `virtio_net`; install `/etc/udhcpc.script`; configure `lo` + `eth0` in `/init`)
- Modify: `scripts/run-linux.sh` (default `--net user`, `--no-net`, repeatable `--hostfwd`)
- Modify: `tests/system/test_linux_boot.py` (offline `--net user` + `--hostfwd` end-to-end tests under `--smp 1` & `--smp 3` + warm reboot recovery)
- Modify: `docs/ROADMAP.md` (mark completed with verified results)

- [ ] **Step 1: Update `scripts/fetch-linux.sh` and `scripts/run-linux.sh` and rebuild `tmp/linux/initramfs.cpio.gz` offline**
- [ ] **Step 2: Add offline Linux networking + `hostfwd` + warm-reboot system tests in `tests/system/test_linux_boot.py` and verify pass**
- [ ] **Step 3: Commit scripts & system tests**
  - `git commit -m "feat(linux): enable virtio-net DHCP initramfs, run-linux networking flags, and offline system tests"`
- [ ] **Step 4: Run full verification gate (`clang-format`, Release + Debug + ASan/UBSan CTest, 430+ fast system tests, `xv6-riscv --smp 3`)**
- [ ] **Step 5: Update `docs/ROADMAP.md` and commit**
  - `git commit -m "docs(roadmap): record completed VirtIO-net user-mode NAT and port forwarding"`
