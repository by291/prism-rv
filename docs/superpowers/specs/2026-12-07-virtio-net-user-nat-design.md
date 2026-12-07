# VirtIO-net, lwIP User-Mode NAT & Port Forwarding Design Specification

**Date:** 2026-12-07
**Status:** Ready for Approval (Builder-Checked)
**Target Repo:** `/Users/by291/devel/cpp/prism-rv`

---

## 1. Intent & Why Now

With the VirtIO-MMIO v2 transport, 8-slot board registry, portable POSIX `IoEventLoop`, interactive controlling TTY (`VirtioConsole` + `SIGWINCH` + `ISIG`), Goldfish RTC, VirtIO-RNG, and warm reboot in place, `prism-rv` boots upstream Alpine Linux 6.12 cleanly into a local-terminal-like shell.

The missing link to make the booted Linux guest a practical headless RISC-V virtual machine is **rootless, cross-platform networking**:
- Let the guest automatically obtain an IPv4 address via DHCP (`udhcpc`) and reach the host/internet (`apk update`, `apk add`, `wget`, DNS, outbound TCP/UDP) with **zero `sudo`/root privileges** on both macOS and Linux.
- Let the host reach services running inside the guest (HTTP, SSH, custom TCP services) via **QEMU-style port forwarding (`hostfwd`)**.
- Keep CI 100% **offline, deterministic, fast, and ASan/UBSan clean**, with zero `glib` dependency bloat.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **VirtIO-net Device (`src/devices/virtio_net.{hpp,cpp}`)**:
   - Single-pair VirtIO-MMIO v2 network device (DeviceID `1`, Slot 3 at `0x1000_4000`, PLIC IRQ `4`, RX queue `0` + TX queue `1`, `kQueueNumMax = 256`).
   - Standard VirtIO 1.2 feature set: `VIRTIO_F_VERSION_1`, `VIRTIO_NET_F_MAC`, `VIRTIO_NET_F_STATUS` (`VIRTIO_NET_S_LINK_UP = 1`), fixed 12-byte `virtio_net_hdr_v1`.
   - Pluggable L2 `NetBackend` abstraction so `VirtioNetBackend` has zero direct dependency on `lwIP` or host sockets, enabling deterministic in-memory loopback unit testing.
2. **Cross-Platform `lwIP` (`NO_SYS=1`) User-Mode NAT & `hostfwd` (`src/net/`)**:
   - Package upstream `lwIP 2.2.1` (`STABLE-2_2_1_RELEASE`) as a minimal local vcpkg overlay port (`cmake/vcpkg-ports/lwip/`) following the exact pattern of `cmake/vcpkg-ports/berkeley-softfloat-riscv`, with a small (~20-line) auditable transparent-proxy patch (`ip4_input` + `tcp_input` wildcard port-0 listener).
   - Provide a full virtual `10.0.2.0/24` subnet matching QEMU `-netdev user` conventions:
     - Guest IP: `10.0.2.15/24` (assigned by built-in DHCP server)
     - Virtual gateway & host-loopback alias: `10.0.2.2` (MAC `52:55:0a:00:02:02`; guest traffic to `10.0.2.2` connects to host `127.0.0.1`)
     - Virtual DNS forwarder: `10.0.2.3:53` (forwards UDP DNS queries to host upstream resolver from `/etc/resolv.conf`, with fallback `1.1.1.1` / `8.8.8.8` and test override)
   - Full bidirectional TCP NAT (outbound guest → external/host via lwIP transparent accept + inbound `hostfwd` host → guest via lwIP active `tcp_connect`) with strict bidirectional backpressure and half-close support.
   - UDP NAT (DNS + arbitrary guest UDP flows with idle timeout reaping) and ICMP Echo reply for gateway/DNS (`10.0.2.2`, `10.0.2.3`) plus best-effort unprivileged `SOCK_DGRAM` ICMP for external hosts.
   - Entire `UserNetBackend` (lwIP core, timers, POSIX non-blocking sockets, DHCP/ARP/ICMP/UDP) executes **exclusively on the single `IoEventLoop` thread** via a new `IoEventLoop::Post()` cross-thread task queue.
3. **CLI, Warm Reboot & Linux Guest Bring-Up**:
   - CLI: `--net <none|user>` (plus QEMU-style `--net user,hostfwd=...` shorthand) and repeatable `--hostfwd tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>`.
   - Warm reboot (`0x7777`) resets active guest connections cleanly while keeping `hostfwd` listening sockets bound and ready for the freshly rebooted guest.
   - `scripts/fetch-linux.sh` extracts `failover.ko`, `net_failover.ko`, and `virtio_net.ko`, installs `/etc/udhcpc.script`, and brings up `eth0` automatically when present; `scripts/run-linux.sh` enables `--net user` by default (with `--no-net` and repeatable `--hostfwd`).
4. **Offline CI-Safe Verification**:
   - Unit tests for `VirtioNetBackend` (config space, MAC/status, TX/RX scatter-gather + 12-byte header, RX buffering/refill, SMC code-page notification, reset), `IoEventLoop::Post()`, `UserNetBackend` (ARP, DHCP, ICMP, UDP NAT + DNS override, TCP outbound NAT, TCP `hostfwd` inbound, backpressure, reset), and CLI parsing.
   - Offline Alpine Linux 6.12 system tests (`--smp 1` & `--smp 3`) verifying `eth0` DHCP (`10.0.2.15`), `ping 10.0.2.2`, outbound `wget` to a host loopback HTTP server via `10.0.2.2` (including ≥ 64 KiB payload transfer), inbound `hostfwd` TCP into guest `nc -l`, and warm reboot network recovery.

### Non-Goals
- **No IPv6 NAT** in this milestone (IPv4 only; IPv6 frames dropped silently).
- **No `tap` / `vmnet` / bridged L2 host interfaces** (requires root/entitlements and OS-specific setup).
- **No VirtIO-net offloads** (`VIRTIO_NET_F_CSUM`, `GSO`/`TSO`, `MRG_RXBUF`, multi-queue `VIRTIO_NET_F_MQ`, control virtqueue `CTRL_VQ`): standard 1514-byte Ethernet frames + software checksums are fast and bug-free.
- **No UDP `hostfwd`** initially (TCP `hostfwd` covers HTTP, SSH, and all primary workflows; parser cleanly rejects unsupported protocols with a clear error message, leaving room to add `udp:` later).

### Anti-Goals
- **No `glib` dependency** (do not bloat vcpkg/CI with `glib` + `gettext` + `pcre2` + `meson`).
- **No blocking network syscalls on CPU hart threads** (guest MMIO `QueueNotify(TX)` must never block on `connect()`/`send()`/`recv()`).
- **No concurrent calls into `lwIP`** (zero data races under TSan/ASan; all lwIP API calls run strictly on `IoEventLoop`'s single thread).
- **No internet dependency in unit or system tests** (all automated tests must pass in a completely offline sandbox/CI).
- **No impact on non-networking workloads** (`riscv-tests`, `xv6-riscv`, bare-metal ELFs keep `--net none` default with zero extra sockets or timers).

---

## 3. Architectural Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. `lwIP` 2.2.1 (`NO_SYS=1`) via local vcpkg overlay port + C++20 L2/DHCP/UDP/socket glue** | Package pure-C `lwIP` 2.2.1 in `cmake/vcpkg-ports/lwip/` with a ~20-line transparent-proxy patch; run lwIP at L3 raw IPv4 strictly on `IoEventLoop`; implement L2/ARP, DHCP, ICMP, UDP NAT, and POSIX TCP socket bridging in C++20. | Mature RFC TCP state machine (congestion control, reassembly, retransmits, window scaling) handles heavy HTTPS/`apk add` cleanly; zero `glib`; uniform vcpkg/CI caching matching `berkeley-softfloat-riscv`; small ~20-line pinned patch to maintain. | **Selected** |
| **B. `libslirp` (QEMU's user-mode NAT library)** | Integrate `libslirp` via vcpkg or system package managers (`brew`/`apt`). | Minimal glue code and 100% QEMU `-netdev user` parity, **but** pulls heavy `glib-2.0` + `meson` + `gettext` + `pcre2` into vcpkg (slow CI + known macOS framework link quirks) or breaks pure-vcpkg dependency management via host packages. | Rejected |
| **C. Pure custom C++20 TCP/IP + NAT stack** | Implement full L2/L3/L4 + TCP state machine from scratch in C++20. | Zero new dependencies, **but** writing a bug-free TCP stack (out-of-order reassembly, SACK/fast-retransmit, half-close edge cases, window probe/backpressure) carries high correctness risk under real TLS/`apk` traffic. | Rejected |

---

## 4. Detailed Architecture & Component Design

### 4.1 CMake Library DAG & Dependency Boundaries

Preserving the existing clean layering in `CMakeLists.txt`:

```
prism_core
  ├── prism_mmu
  │     └── prism_devices  (virtio_net.{hpp,cpp}, net_backend.hpp — zero lwIP/socket deps)
  ├── prism_machine        (io_event_loop.{hpp,cpp}, virt_board, machine)
  │     └── links PRIVATE prism_net
  └── prism_net (NEW)      (user_net_backend.{hpp,cpp}, lwip_bridge, dhcp, udp_nat, net_config)
        └── links PUBLIC prism_core, prism_devices; PRIVATE lwip::lwip, prism_warnings
```

Wait — note a subtle DAG requirement!
`UserNetBackend` needs to register fd watches, timers, and `Post()` tasks on `IoEventLoop`!
- `IoEventLoop` currently lives in `prism_machine`.
- If `prism_net` links `prism_machine` AND `prism_machine` links `prism_net`, that would create a circular CMake dependency!
- **Clean resolution (our call):** Move `src/machine/io_event_loop.{hpp,cpp}` (or keep its header path `machine/io_event_loop.hpp` and compile it) into `prism_core` — OR introduce a tiny header-only `prism_io` / compile `io_event_loop.cpp` in `prism_core` (Wait: `io_event_loop.cpp` ONLY depends on `core/status.hpp` and POSIX `<poll.h>`, `<fcntl.h>`, `<unistd.h>` — zero machine dependencies!).
- Even cleaner: `add_library(prism_io STATIC src/machine/io_event_loop.cpp)` (linking `PUBLIC prism_core`, `PRIVATE prism_warnings`), and BOTH `prism_net` and `prism_machine` link `prism_io`! Zero file moves needed, zero circular dependencies, `prism_devices` stays 100% pure (depends only on `prism_core` + `prism_mmu`), and `prism_loader` stays 100% decoupled from both `prism_devices` and `prism_net`!

### 4.2 `IoEventLoop::Post()` Cross-Thread Task Queue (`src/machine/io_event_loop.{hpp,cpp}`)

To let CPU hart threads enqueue VirtIO-net TX frames (and teardown/reset requests) onto the single `IoEventLoop` thread without ever touching `lwIP` from outside the I/O thread:

```cpp
using TaskCallback = std::function<void()>;

// Enqueues `task` to run on the `IoEventLoop` thread (or on the next `PollOnce()`
// call when not running) and wakes `::poll()` immediately via the self-pipe.
void Post(TaskCallback task);
```

- **Implementation invariants:**
  1. `Post()` appends to `std::vector<TaskCallback> pending_tasks_` under `mu_` and calls `SignalWake()`.
  2. Inside `RunIteration()`, before or right after `DrainWakePipe()`, swap `pending_tasks_` into a local vector under `mu_`, **release `mu_`**, and execute every task (preserving re-entrancy so a posted task may call `AddFd`/`UpdateFd`/`RemoveFd`/`AddTimer`/`Post`).
  3. Notice `HasActiveFdWatches()` is unaffected by `pending_tasks_`; however, `IoEventLoop::Stop()` drains/clears any unexecuted posted tasks cleanly after joining `io_thread_` (or runs them before thread exit? Better: once `stop_requested_` is set, the thread exits promptly and `Stop()` clears `pending_tasks_` under `mu_` so callbacks referencing torn-down objects never linger across Stop/Start!).
  4. Wait — what about `WFI` wake sources (`HasActiveFdWatches()`) when `--net user` is enabled?
     - If `--hostfwd` is configured, its listening socket IS an active fd watch on `IoEventLoop` (so an idle guest waiting for incoming `hostfwd` connections stays alive in `WFI` instead of halting — exact right behavior!).
     - If `--net user` is active without `--hostfwd` and stdin is closed (`enable_stdin = false`) and all guest timers are disabled, no permanent host fd watch is held open by `UserNetBackend` (because `Post()` uses the internal wake pipe, not a user fd watch!), so an idle non-interactive guest with no timers still halts cleanly!

### 4.3 Local vcpkg Overlay Port: `cmake/vcpkg-ports/lwip/`

Modeled identically to `cmake/vcpkg-ports/berkeley-softfloat-riscv/`:
- **Source:** `lwip-tcpip/lwip` tag `STABLE-2_2_1_RELEASE` (pinned git commit SHA + verified SHA512 via `vcpkg_from_github`).
- **Build:** Pure C static library (`lwip::lwip`) compiled with `NO_SYS=1`, `LWIP_IPV4=1`, `LWIP_TCP=1`, `LWIP_UDP=0` (UDP handled directly in C++20 `UdpNatProxy`), `LWIP_ICMP=0` (ICMP handled directly in C++20), `LWIP_ARP=0` & `LWIP_ETHERNET=0` (L2/ARP handled directly in C++20), `LWIP_NETCONN=0`, `LWIP_SOCKET=0`, `LWIP_STATS=0`, `LWIP_DEBUG=0`, `MEM_LIBC_MALLOC=1` + `MEMP_MEM_MALLOC=1` (so ASan/UBSan catches every allocation bug with full stack traces and zero fixed static pool exhaustion under burst traffic!), `TCP_MSS=1460`, `TCP_WND=(64 * TCP_MSS)`, `TCP_SND_BUF=(64 * TCP_MSS)`, `TCP_SND_QUEUELEN=256`, `LWIP_WND_SCALE=1`, `TCP_RCV_SCALE=2`.
- **`sys_now()`:** Provided via a tiny `sys_arch.c` using `clock_gettime(CLOCK_MONOTONIC, ...)` (portable across macOS and Linux, zero globals/mutexes).
- **Transparent-Proxy Patch (`transparent-proxy.patch`, ~20 lines):**
  1. In `src/core/ipv4/ip4.c` (`ip4_input`): when no `netif` matches `iphdr->dest` and `!ip4_addr_isbroadcast(...)` and `!ip4_addr_ismulticast(...)` and `netif_is_up(inp)` and `IPH_PROTO(iphdr) == IP_PROTO_TCP`, accept `inp` as `netif` so `tcp_input()` receives foreign-destination TCP segments instead of dropping/forwarding them.
  2. In `src/core/tcp_in.c` (`tcp_input` + `tcp_listen_input`):
     - In the listening-PCB search loop, match a wildcard listening PCB whose `lpcb->local_port == 0` and `ip_addr_isany(&lpcb->local_ip)` when no exact-port listener matched.
     - In `tcp_listen_input()`, set `npcb->local_port = tcphdr->dest;` (instead of `pcb->local_port`, which is `0` for the wildcard listener — for exact-port listeners `tcphdr->dest == pcb->local_port` anyway!).
     - Note: stock `tcp_listen_input()` ALREADY copies `*ip_current_dest_addr()` into `npcb->local_ip`!
  - Let's also verify `tcp_bind(lpcb, IP_ADDR_ANY, 0)` behavior: in stock lwIP `tcp_bind`, passing `port == 0` allocates an ephemeral port! So either we set `lpcb->local_port = 0` via a 3-line helper `tcp_listen_any(struct tcp_pcb *pcb)` in the patch (or add `#define LWIP_TCP_TRANSPARENT_PROXY 1` in `lwipopts.h` guarding the ~15-line patch), keeping the patch crystal clear and self-contained!

### 4.4 `NetBackend` Interface & `VirtioNetBackend` (`src/devices/`)

#### `src/devices/net_backend.hpp` (header-only in `prism_devices`)
```cpp
namespace prism {

// Abstract Layer-2 Ethernet frame transport decoupled from VirtIO-MMIO.
class NetBackend {
 public:
  using RxFrameCallback = std::function<void(std::span<const uint8_t> frame)>;

  virtual ~NetBackend() = default;

  // Binds the callback invoked whenever an inbound L2 Ethernet frame is ready
  // for delivery into the guest NIC (`VirtioNetBackend::PushRxFrame`).
  virtual void SetRxCallback(RxFrameCallback cb) = 0;

  // Sends one raw L2 Ethernet frame (>= 14 bytes, no virtio_net_hdr, no FCS)
  // transmitted by the guest NIC. Must be non-blocking and safe to call from
  // any CPU hart thread.
  virtual void SendFrame(std::span<const uint8_t> frame) = 0;

  // Resets dynamic guest-side networking state (e.g. on warm reboot) while
  // preserving static host configuration such as `hostfwd` listeners.
  // Must only be called when the owning `IoEventLoop` is stopped (never from
  // inside `VirtioNetBackend::OnReset()` under `VirtioMmioDevice::mu_`).
  virtual void Reset() = 0;
};

}  // namespace prism
```

#### `src/devices/virtio_net.{hpp,cpp}` (in `prism_devices`)
- **Constants:**
  - `kDeviceIdNet = 1U` (`virt_map::kVirtioNetSlot = 3U`, `0x1000_4000`, PLIC IRQ 4)
  - `kQueueRx = 0U`, `kQueueTx = 1U`, `kNumQueues = 2U`, `kQueueNumMax = 256U`
  - `kFeatureMac = uint64_t{1} << 5` (`VIRTIO_NET_F_MAC`)
  - `kFeatureStatus = uint64_t{1} << 16` (`VIRTIO_NET_F_STATUS`)
  - `kStatusLinkUp = uint16_t{1}` (`VIRTIO_NET_S_LINK_UP`)
  - `kVirtioNetHdrSize = 12U` (`struct virtio_net_hdr_v1`, zeroed except `num_buffers = 1` on RX)
  - `kMinEthFrameSize = 14U`, `kMaxEthFrameSize = 1522U` (Ethernet + optional VLAN tag)
  - `kMaxRxQueuedFrames = 128U` (bounded RX buffer when guest `receiveq` temporarily has no descriptors)
- **Config space (`ReadConfig`):**
  - Offsets `0..5`: 6-byte MAC address (default `{0x52, 0x54, 0x00, 0x12, 0x34, 0x56}`).
  - Offsets `6..7`: 16-bit LE status (`kStatusLinkUp = 1`).
- **TX path (`OnQueueNotify(kQueueTx)`):**
  - Drains all available descriptor chains from Queue `1`.
  - Gathers readable bytes across the chain into a stack/scratch buffer (up to `kVirtioNetHdrSize + kMaxEthFrameSize`).
  - Validates total length `>= kVirtioNetHdrSize + kMinEthFrameSize`; strips the leading 12-byte `virtio_net_hdr_v1` and invokes `tx_callback_(frame)` (or `net_backend_->SendFrame(frame)` — note: `SendFrame` MUST NOT re-enter `VirtioMmioDevice::mu_`; `UserNetBackend::SendFrame` only locks its leaf `tx_mu_` and calls `io_loop_->Post(...)`!).
  - Pushes used ring entry (`len = 0`) and calls `transport.RaiseUsedIrq()`.
- **RX path (`PushRxFrame(frame, transport)` & `OnQueueNotify(kQueueRx)`):**
  - If the guest NIC is not yet active (`!transport.QueueReady(kQueueRx)` — e.g., before driver probe or after guest `Status = 0` reset), drops the frame silently (matching a powered-down NIC; prevents stale pre-probe frames from piling up).
  - Otherwise, if Queue `0` has an available writable descriptor chain whose total writable capacity `>= kVirtioNetHdrSize + frame.size()`:
    - Writes 12-byte `virtio_net_hdr_v1` (`flags=0, gso_type=0, hdr_len=0, gso_size=0, csum_start=0, csum_offset=0, num_buffers=1` LE) + `frame` bytes across the writable descriptors using `transport.DmaWrite(...)` (automatically notifying SMC code pages!).
    - Pushes used entry (`len = 12 + frame.size()`) and calls `transport.RaiseUsedIrq()`.
  - If Queue `0` is ready but temporarily out of posted RX descriptors, enqueues into bounded `rx_pending_` (tail-drop once `kMaxRxQueuedFrames` is reached, matching standard NIC ring semantics).
  - On `OnQueueNotify(kQueueRx)`, immediately drains `rx_pending_` into freshly posted RX descriptors!
- **NIC Reset vs. Warm Reboot Reset Contract (Thread-Safety Invariant):**
  - Guest MMIO writes of `Status = 0` (during Linux `virtio_net.ko` probe, `ip link set eth0 down`, or module unload) invoke `VirtioNetBackend::OnReset()` synchronously on a CPU hart thread **while holding `VirtioMmioDevice::mu_` and while `IoEventLoop` is running**.
  - Therefore, `VirtioNetBackend::OnReset()` resets **only** NIC-side state (`rx_pending_.clear()`) and MUST **NOT** call `net_backend_->Reset()` (avoiding concurrent lwIP mutation and any `VirtioMmioDevice::mu_` ↔ `IoEventLoop` ABBA deadlock, matching real Ethernet NIC + external NAT router semantics).
  - Full NAT reset (`UserNetBackend::Reset()`) is invoked exclusively by `Machine::PerformWarmReboot()` **after** `detach_io_and_stop()` has joined the `IoEventLoop` thread, guaranteeing 100% single-threaded lwIP teardown.

### 4.5 `UserNetBackend` (`src/net/`)

Split into clean, focused modules under `src/net/`:
1. **`src/net/net_config.hpp` / `net_config.cpp`**:
   - `HostFwdRule`: `{ protocol ("tcp"), bind_addr (default "127.0.0.1"), host_port (0 allowed for ephemeral in tests), guest_ip (default "10.0.2.15"), guest_port }`.
   - `UserNetConfig`:
     - `guest_mac` (default `52:54:00:12:34:56`), `gateway_mac` (`52:55:0a:00:02:02`)
     - `guest_ip` (`10.0.2.15`), `gateway_ip` (`10.0.2.2`), `dns_ip` (`10.0.2.3`), `netmask` (`255.255.255.0`)
     - `std::vector<HostFwdRule> hostfwd_rules`
     - Optional test overrides: `dns_upstream_ip` + `dns_upstream_port` (when empty, parsed from `/etc/resolv.conf` first IPv4 `nameserver`, falling back to `1.1.1.1:53`).
   - `ParseHostFwdRule(std::string_view spec)` supporting QEMU syntax `tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>` (e.g. `tcp::8080-:80`, `tcp:127.0.0.1:0-:9000`, `tcp:0.0.0.0:2222-10.0.2.15:22`).
   - `ParseNetOption(std::string_view spec, ...)` supporting `none`, `user`, and `user,hostfwd=...,hostfwd=...`.
2. **`src/net/net_packets.hpp`** (header-only L2/ARP/IPv4/UDP/ICMP/DHCP wire structs & checksum helpers):
   - Big-endian read/write helpers, RFC 1071 IPv4/ICMP/UDP checksum, Ethernet header builder (`14 B`).
   - Zero UB (`std::memcpy`-based parsing, never casts raw `uint8_t*` to misaligned structs).
3. **`src/net/dhcp_server.{hpp,cpp}`**:
   - Minimal RFC 2131 DHCPv4 responder handling `DHCPDISCOVER` → `DHCPOFFER` and `DHCPREQUEST` → `DHCPACK`.
   - Replies with `yiaddr = 10.0.2.15`, `siaddr = 10.0.2.2`, options: Message Type (`53`), Server ID (`54 = 10.0.2.2`), Lease Time (`51 = 86400`), Subnet Mask (`1 = 255.255.255.0`), Router (`3 = 10.0.2.2`), DNS (`6 = 10.0.2.3`), End (`255`).
   - Preserves client `xid` and `chaddr`, replies broadcast or unicast per `BOOTP` flags / `ciaddr` (matching BusyBox `udhcpc` expectations!).
4. **`src/net/udp_nat.{hpp,cpp}`**:
   - Tracks active UDP flows keyed by `(guest_port, dst_ip, dst_port)` (capped at e.g. `256` active flows, LRU/idle eviction after `60 s` via periodic timer).
   - Each flow opens a non-blocking host `AF_INET` `SOCK_DGRAM` socket registered on `IoEventLoop`.
   - Destination rewriting:
     - `dst_ip == dns_ip (10.0.2.3) && dst_port == 53` → sends to resolved host upstream DNS `(upstream_ip, upstream_port)`.
     - `dst_ip == gateway_ip (10.0.2.2)` → sends to `127.0.0.1:dst_port`.
     - Otherwise → sends to `dst_ip:dst_port`.
   - On host socket `POLLIN`: reads datagram (`recvfrom`), wraps in IPv4 + UDP (preserving original guest-expected `src_ip = orig_dst_ip`, `src_port = orig_dst_port`, `dst_ip = 10.0.2.15`, `dst_port = guest_port`) + Ethernet header, emits to guest RX!
5. **`src/net/user_net_backend.{hpp,cpp}`**:
   - Owns the single `lwIP` `netif`, wildcard listening TCP PCB (`0.0.0.0:0`), `DhcpServer`, `UdpNatProxy`, active `TcpProxyConn` table (both outbound NAT and inbound `hostfwd`), and `HostFwdListener` sockets.
   - **Lifecycle (`Start(IoEventLoop&)` / `Stop()`):**
     - `Start(io_loop)`:
       - Initializes lwIP once (process-safe or per-instance — **IMPORTANT NOTE**: lwIP's `lwip_init()` uses process-global state! We must guard `lwip_init()` with `std::call_once` and serialize/cleanly tear down our `netif`, `listen_pcb_`, and active `tcp_pcb`s in `Stop()` so sequential unit tests & multiple `Machine` instances in one test binary never leak PCBs or collide! Let's enforce a single active `UserNetBackend` at a time or clean `netif_remove()` + `tcp_abort()`/`tcp_close()` of every owned PCB in `Stop()`!).
       - Registers `netif` (`10.0.2.2/24`, `netif_set_up`, `netif_set_link_up`, `netif_set_default`, `netif->output = LwipOutputIp4`).
       - Creates wildcard listening PCB (`tcp_listen_any`) with `tcp_accept` → `OnGuestTcpAccept`.
       - Binds every configured `HostFwdRule` listening TCP socket (`SO_REUSEADDR`, `O_NONBLOCK`), records bound ephemeral ports (`BoundHostFwdPorts()` for tests!), and watches `POLLIN` on `IoEventLoop`.
       - Starts a 50 ms repeating timer on `IoEventLoop` calling `sys_check_timeouts()` + `udp_nat_.SweepIdle()` + retrying deferred RX/TX flushes.
     - `Stop()`:
       - Executed strictly after `IoEventLoop::Stop()` (or via synchronous teardown on `IoEventLoop`): removes all host socket watches & timers, closes all host sockets, aborts/closes all owned lwIP TCP PCBs and `listen_pcb_`, removes `netif_`, clears TX queue.
     - **Warm Reboot (`Reset()`):**
       - Runs cleanly while `IoEventLoop` is paused between boot passes (matching `Machine::PerformWarmReboot()`): aborts all active guest TCP connections, closes all UDP NAT sockets, drains pending TX queue, while **keeping `HostFwdRule` listening sockets bound** (or re-binding cleanly on `Start()` — Wait: even simpler! Because `Machine::Run()` calls `detach_io_and_stop()` before `PerformWarmReboot()` and `attach_io_and_start()` after, if `UserNetBackend` keeps its bound `hostfwd` listen fds open across `DetachFromEventLoop()` → `Reset()` → `AttachToEventLoop()`, then even ephemeral port-0 `hostfwd` bindings stay at the exact same port across warm reboots without `EADDRINUSE` races!).
   - **TCP Proxy Bridge (`TcpProxyConn`) — Shared by Outbound NAT & Inbound `hostfwd`:**
     - **Outbound (Guest → Host):**
       - `OnGuestTcpAccept(pcb)`: extracts `dst_ip = pcb->local_ip`, `dst_port = pcb->local_port`. Maps `10.0.2.2` → `127.0.0.1`. Opens non-blocking `SOCK_STREAM` socket (with `TCP_NODELAY`, and `SO_NOSIGPIPE` on macOS / `MSG_NOSIGNAL` on Linux so broken host peers never kill `prism-rv` with `SIGPIPE`!). Calls `::connect()`.
       - If `::connect()` fails immediately (not `EINPROGRESS`) → `tcp_abort(pcb)` (sends immediate `RST` to guest).
       - If `EINPROGRESS`: watches `PollEvents::kWrite` on `IoEventLoop`; on writable, checks `SO_ERROR` via `getsockopt`. If error → `tcp_abort(pcb)`; else marks `host_connected_ = true`, flushes any buffered `host_tx_buf_`, and arms `PollEvents::kRead`!
     - **Inbound (`hostfwd`, Host → Guest):**
       - On listener `POLLIN`: `::accept()` non-blocking client socket (`TCP_NODELAY`, `SO_NOSIGPIPE`).
       - Allocates lwIP `tcp_new()`, binds `10.0.2.2` ephemeral port, calls `tcp_connect(pcb, guest_ip, guest_port, OnHostFwdGuestConnected)`.
       - Keeps host socket paused (no `POLLIN`) until `OnHostFwdGuestConnected` fires (so host data isn't read before guest accepts; if guest refuses with `RST`, `OnTcpErr` fires and closes host socket cleanly!).
       - Once connected, transitions into the **exact same bidirectional bridge state** as outbound connections!
     - **Bidirectional Backpressure & Teardown:**
       - Guest → Host: `OnTcpRecv` appends to `host_tx_buf_`, tries non-blocking `::send()`, calls `tcp_recved(pcb, sent_bytes)` ONLY for bytes actually handed to the host kernel, and enables `PollEvents::kWrite` whenever `host_tx_buf_` is non-empty.
       - Host → Guest: on `POLLIN`, checks `avail = tcp_sndbuf(pcb)` and `tcp_sndqueuelen(pcb)`; if `avail == 0` or queue high-water reached, pauses `PollEvents::kRead`; otherwise reads `min(avail, 16384)` bytes, calls `tcp_write(..., TCP_WRITE_FLAG_COPY)` + `tcp_output(pcb)`. `OnTcpSent` re-enables `PollEvents::kRead` and immediately pumps!
       - Half-close: guest `FIN` (`p == nullptr`) → `::shutdown(host_fd, SHUT_WR)` after `host_tx_buf_` empties; host `EOF` (`recv == 0`) → `tcp_shutdown(pcb, 0, 1)`. Once both sides reach EOF, `tcp_close(pcb)` + close `host_fd`.
       - Error/RST: `OnTcpErr` clears `pcb = nullptr` (lwIP already freed it!), removes fd watch, closes `host_fd`, erases connection.
       - Cap max concurrent TCP connections (e.g. `256`) to bound fd usage cleanly.

### 4.6 Linux Guest Integration (`scripts/fetch-linux.sh` & `scripts/run-linux.sh`)

- **`scripts/fetch-linux.sh`:**
  - Extract 3 additional modules from cached `linux-lts` APK: `failover`, `net_failover`, `virtio_net`.
  - Add `/etc/udhcpc.script` (executable) handling `deconfig`, `bound`, `renew` (`ip addr flush`, `ip addr add $ip/$mask dev $interface`, `ip route add default via $router dev $interface`, rewrite `/etc/resolv.conf` with `nameserver $dns`).
  - In `/init`:
    - `insmod /lib/modules/failover.ko`, `net_failover.ko`, `virtio_net.ko` (guarded `2>/dev/null || true`).
    - Bring up `lo` (`ip link set lo up` + `127.0.0.1/8`).
    - If `[ -d /sys/class/net/eth0 ]`: `ip link set eth0 up` and run `udhcpc -i eth0 -n -q -t 3 -T 1 -s /etc/udhcpc.script` so `eth0` has IP/route/DNS ready before the interactive shell prompt appears!
- **`scripts/run-linux.sh`:**
  - Pass `--net user` by default for `prism-rv` (add `--no-net` to disable).
  - Add repeatable `--hostfwd <spec>` (forwarded to `prism-rv` as `--hostfwd <spec>`, and to QEMU `--qemu` mode as `,hostfwd=<spec>` on `-netdev user`).

---

## 5. Design Decisions & Builder Boundaries

### Decisions Settled Here
1. **Approach A (`lwIP` 2.2.1 overlay port + C++20 L2/DHCP/UDP/socket glue)** as selected by the user.
2. **CMake DAG decoupling:** Split `io_event_loop.cpp` into a tiny `prism_io` static library so `prism_net` and `prism_machine` both depend on `prism_io` without circular dependencies and `prism_devices` remains free of socket/lwIP dependencies.
3. **Default CLI mode:** `MachineConfig::net_mode = NetMode::NONE` by default (zero overhead for `riscv-tests`, `xv6-riscv`, bare-metal ELFs, and unit tests); `scripts/run-linux.sh` passes `--net user` by default.
4. **CLI syntax:** Support both `--net <none|user>` + repeatable `--hostfwd tcp:[bind]:<hport>-[gip]:<gport>` AND QEMU-style `--net user,hostfwd=...` shorthand.
5. **VirtIO-MMIO Slot:** `kVirtioNetSlot = 3U` (`0x1000_4000`, PLIC IRQ 4, DeviceID `1`).
6. **`10.0.2.2` Host Loopback Alias:** Guest TCP/UDP connections to gateway IP `10.0.2.2` route to host `127.0.0.1` (matching QEMU slirp), enabling offline outbound testing without internet access.
7. **lwIP Process-Global Safety:** Guard `lwip_init()` with `std::call_once` and guarantee full cleanup of `netif_`, `listen_pcb_`, and active `tcp_pcb`s on `UserNetBackend::Stop()`/`~UserNetBackend()`, plus a process-wide mutex/check documenting single-active-instance lwIP ownership (preventing parallel lwIP instances from colliding in unit tests).
8. **NIC Reset vs. Warm Reboot NAT Reset Split:** `VirtioNetBackend::OnReset()` (which may fire from guest `Status = 0` MMIO writes under `VirtioMmioDevice::mu_` while `IoEventLoop` is live) only clears NIC-side `rx_pending_`; `Machine::PerformWarmReboot()` invokes `UserNetBackend::Reset()` synchronously after `IoEventLoop::Stop()` to tear down stale TCP/UDP NAT flows while preserving bound `hostfwd` listen sockets.

### Left to the Builder
- Exact internal helper layout inside `src/net/` (e.g., whether `TcpProxyConn` lives in `user_net_backend.cpp` or a dedicated `src/net/tcp_proxy.{hpp,cpp}`).
- Exact `vcpkg` SHA512 hash for `lwip-tcpip/lwip` `STABLE-2_2_1_RELEASE` (computed/verified during port creation).
- Exact unit-test helper fixtures for mock L2 loopback and local loopback TCP/UDP echo servers.

---

## 6. Verification Plan

1. **Format & Multi-Configuration CTest:**
   - `clang-format --dry-run --Werror` across `src/` and `tests/`.
   - Release (`default`), Debug (`debug`), and ASan+UBSan (`asan-ubsan`) builds (zero warnings) & full CTest pass.
2. **New Unit Tests:**
   - `IoEventLoopTest.PostRunsTasksOnLoopThreadAndWakesPoll`: verifies cross-thread `Post()` wakeup & ordering.
   - `DevicesTest.VirtioNetConfigTxRxBufferingSmcAndReset`: verifies DeviceID `1`, MAC/status config space, 12-byte `virtio_net_hdr_v1` framing, scatter-gather TX/RX, RX queue buffering/refill, SMC code-page notification, and reset.
   - `NetTest.HostFwdAndNetOptionParser`: verifies QEMU-style `--net` and `--hostfwd` parsing & invalid input rejection.
   - `NetTest.UserNetArpDhcpIcmpUdpDnsTcpOutboundAndHostFwd`: deterministic offline unit tests driving `UserNetBackend` directly on `IoEventLoop` (ARP for `10.0.2.2`/`10.0.2.3`, DHCP Discover→Offer→Request→Ack, ICMP Echo reply, UDP NAT + DNS forward to local loopback UDP server, outbound TCP NAT to local loopback TCP server including ≥ 64 KiB backpressure, inbound TCP `hostfwd` on ephemeral port `0` → lwIP guest peer, half-close & `RST`, and `Reset()`).
3. **Offline End-to-End Linux System Tests (`tests/system/test_linux_boot.py`):**
   - Test `--net user --hostfwd tcp:127.0.0.1:<port>-:9000` under `--smp 1` and `--smp 3`:
     - Verify `eth0` gets `10.0.2.15/24` via `udhcpc` and `/etc/resolv.conf` contains `10.0.2.3`.
     - Verify `ping -c 1 10.0.2.2` succeeds.
     - Verify outbound TCP NAT: guest `wget -qO- http://10.0.2.2:<host_http_port>/payload` fetches a 64 KiB+ response from a host Python HTTP server byte-identically.
     - Verify inbound `hostfwd`: guest `nc -l -p 9000` receives data from host socket connected to `127.0.0.1:<host_fwd_port>` and sends reply back cleanly.
     - Verify warm reboot (`reboot -f`) preserves `hostfwd` listener and guest re-acquires `10.0.2.15` via DHCP.
4. **Full Regression Gate:**
   - All 427 `riscv-tests`, `test_gdb_stub.py`, `test_linux_boot.py`, and `test_xv6_smp.py` (`--smp 3`).
