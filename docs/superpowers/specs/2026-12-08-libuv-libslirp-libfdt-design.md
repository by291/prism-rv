# Host I/O (`libuv`), User-Mode Networking (`libslirp`), & Device Tree (`libfdt`) Migration Design

## 1. Intent & Why

Three hand-rolled host/protocol subsystems in `prism-rv` account for the largest remaining concurrency, security, and maintenance burden:
1. **`IoEventLoop` + `HostConsole` (`src/machine/io_event_loop.cpp` 542 LOC, `src/machine/host_console.cpp` 418 LOC):** hand-rolled POSIX `::poll()` + wake pipe + timer scan + process-global `sig_atomic_t` signal handlers (`SIGINT`/`SIGWINCH`), carrying real detach/shutdown races (`IoEventLoop::Stop()`, `HostConsole::DetachFromEventLoop()` vs. `DetachSelfOnEof()`) and an inverted directory layout (`src/net/` including `src/machine/io_event_loop.hpp`).
2. **User-mode networking (`src/net/` 2,290 LOC + custom `cmake/vcpkg-ports/lwip/transparent-proxy.patch`):** hand-rolled ARP/ICMP/DHCP/UDP NAT + bidirectional `lwIP` TCP proxy with process-global `lwIP` singleton, `DetachFromEventLoop()` TSan race, unconnected UDP spoofing, IPv4 fragment misparsing, and `ERR_MEM` TCP proxy leaks.
3. **Device tree serializer (`src/loader/fdt_builder.cpp` 448 LOC):** hand-rolled FDT v17 binary stream assembly that becomes brittle as peripherals grow.

Replacing these three layers with `libuv 1.53.0`, `libslirp 4.9.6`, and `libfdt 1.8.1` (already provisioned and verified in `vcpkg.json` and `CMakeLists.txt`) deletes **~2,500+ LOC** of error-prone infrastructure, eliminates all remaining host I/O and networking concurrency races, and restores a clean `src/io/` base layer.

## 2. Goals, Non-Goals, & Anti-Goals

### Goals
- **2A (`libuv`):** Move `io_event_loop.{hpp,cpp}` from `src/machine/` to `src/io/`, re-implement `IoEventLoop` on `libuv` behind pImpl (`<uv.h>` strictly `PRIVATE` inside `prism_io`), add signal watching (`AddSignal`/`RemoveSignal`) and cross-thread synchronous barriers (`RunOnLoopSync`), migrate `HostConsole` off process-global signal state onto `IoEventLoop::AddSignal`, and add missing `FD_CLOEXEC` to `src/debug/gdb_stub.cpp`.
- **2B (`libslirp`):** Re-implement `UserNetBackend` on `libslirp 4.9.6` (`SlirpConfig` v6) integrated onto `IoEventLoop` with zero 1 ms idle polling and a race-free synchronous `DetachFromEventLoop()` barrier; delete `dhcp_server.*`, `udp_nat.*`, `net_packets.hpp`, and `cmake/vcpkg-ports/lwip/`.
- **2C (`libfdt`):** Re-implement `FdtBuilder`'s internal binary serialization on `libfdt`'s Sequential Write API (`fdt_create` / `fdt_resize` / `fdt_finish` / `fdt_check_full`) while preserving `FdtBuilder`'s exact public C++ API; add `SYSTEM` to `CMakeLists.txt`'s `prism_libfdt` fallback include dir.

### Non-Goals
- **Keep `AsyncIoPool` unchanged:** `AsyncIoPool` is only 235 LOC, already race/deadlock-free, and relies on two-step bounded reservations (`TryReserve`/`SubmitReserved`), isolated strict-FIFO pools for `VIRTIO_BLK_T_FLUSH` barriers, worker-thread `capacity_watchers`, and zero `IoEventLoop` coupling across 13+ unit tests — none of which `uv_queue_work`'s global 4-thread pool supports.
- **Keep `GdbStub` on POSIX TCP:** `Machine` explicitly detaches GDB from `IoEventLoop` (`SyncGdbWatch(false)`) during synchronous `ServeUntilResume` at safepoints, and standalone tests run without `IoEventLoop`. Rewriting `GdbStub` onto `uv_tcp_t` would add cross-thread marshaling complexity for zero gain; transport/protocol splitting stays in a later cleanup.
- **Do not expand `hostfwd` to `udp:`:** Keep existing `tcp:`-only `ParseHostFwdRule` contract and CLI surface (`--net`, `--hostfwd`) unchanged.
- **Do not modify `tests/system/test_linux_boot.py`:** Linux guest DHCP, ICMP ping, 68 KiB outbound HTTP `wget`, inbound TCP `hostfwd`, and warm reboot must remain 100% compatible as-is.

### Anti-Goals
- Never expose `<uv.h>`, `<libslirp.h>`, `<glib.h>`, or `<libfdt.h>` in any public `src/` header (keep all third-party C headers strictly in `.cpp` files via pImpl or opaque byte buffers).
- Never make `IoEventLoop::Post()` blocking (must remain fire-and-forget to prevent ABBA deadlock between `VirtioMmioDevice::mu_` and `IoEventLoop`).
- Never leave `O_NONBLOCK` leaked onto the user's interactive `STDIN_FILENO` when `HostConsole::Session` exits.

## 3. Global Constraints

- **C++20 & Style:** Strictly `.clang-format` compliant (`clang-format --dry-run --Werror`), logical blank lines separating logical blocks, detailed comments explaining invariants, lifetime barriers, and macOS/Linux OS nuances.
- **Platforms & Warnings:** Zero warnings under `-Wall -Wextra -Wpedantic -Werror` on macOS ARM64 (`kqueue`) and Linux ARM64/x86_64 (`epoll`).
- **Verification:** Full `default`, `debug`, `asan-ubsan`, and `tsan` CTest suites 100% green (`--timeout 120`).
- **Commit Hygiene:** Small, logically grouped Conventional Commits (`refactor(io): ...`, `refactor(console): ...`, `refactor(net): ...`, `refactor(loader): ...`), zero `phase*`/`track*` filler.

## 4. Approaches Considered

### Delivery Scope (Unified vs. 3 Separate Design Cycles)
- **Unified Design & 5-Task Subagent-Driven Plan (Chosen):** Total work across 2A (2 tasks) + 2B (2 tasks) + 2C (1 task) is 5 tasks, smaller than our prior 6-task hardening batch. Co-designing 2A and 2B aligns their exact interface boundary (`PollEvents::kHangUp`/`kError` -> `UV_DISCONNECT`, `unregister_poll_socket` -> `RemoveFd` before `::close(fd)`, and `RunOnLoopSync` for `DetachFromEventLoop`) upfront while subagent-driven per-task execution & review preserves full isolation.
- **3 Separate Design/Plan/Review Cycles (Rejected):** Triples ceremony for only 5 tasks (2C is ~150 LOC) and risks 2A/2B boundary mismatch.

### `IoEventLoop` Backend & `HostConsole` Signals
- **`libuv` pImpl + `termios` `Session` (Chosen):** Replaces `::poll()`, self-pipe, timer scan, and global `sig_atomic_t` handlers with `uv_loop_t` / `uv_poll_t` / `uv_timer_t` / `uv_signal_t` / `uv_async_t` while keeping `termios` `Session` (avoiding `uv_tty_t` disabling `OPOST` and coupling to loop restarts across warm reboots).
- **`uv_tty_t` + `uv_tcp_t` + `uv_queue_work` everywhere (Rejected):** Breaks warm-reboot session lifetime, `OPOST` output formatting, standalone `GdbStub`/`AsyncIoPool` tests, and `VIRTIO_BLK_T_FLUSH` FIFO isolation.

### `libslirp` Integration Strategy
- **Event-driven `SyncSlirpPollState()` via `IoEventLoop` (`slirp_pollfds_fill_socket` + `slirp_pollfds_poll` + `unregister_poll_socket`) (Chosen):** Zero 1 ms polling when idle (`timeout_ms == UINT32_MAX` removes the timer), zero `<uv.h>` leakage into `prism_net`, and guaranteed `RemoveFd` before `::close(fd)`.
- **Fixed 1 ms periodic timer polling `slirp_pollfds_poll` (Rejected):** Wastes host CPU at 1,000 wakeups/sec and adds latency to network I/O.

### `libfdt` API Choice
- **Sequential Write API (`fdt_create` + 2× `fdt_resize` + `fdt_finish` + `fdt_check_full`) (Chosen):** O(N) streaming, maps 1:1 to `FdtBuilder::BeginNode`/`Prop*`/`EndNode`/`Finish() const` with zero `memmove` overhead.
- **Random-access `fdt_create_empty_tree` (Rejected):** O(N²) tail shifting on every property write and requires maintaining a node-offset stack.

---

## 5. Part 2A — `libuv` Event Loop (`src/io/`) & `HostConsole`

### 5.1 Directory Relocation & `IoEventLoop` API (`src/io/io_event_loop.{hpp,cpp}`)
- Move `src/machine/io_event_loop.{hpp,cpp}` -> `src/io/io_event_loop.{hpp,cpp}` and update all `#include "machine/io_event_loop.hpp"` across `src/` and `tests/` to `#include "io/io_event_loop.hpp"`.
- In `CMakeLists.txt`, update `prism_io` source to `src/io/io_event_loop.cpp` and link `prism_libuv` `PRIVATE` onto `prism_io`.
- Preserve all existing public types/methods on `IoEventLoop`:
  - `WatchId`, `TimerId`, `PollEvents` (`kNone`, `kRead`, `kWrite`, `kError`, `kHangUp`), `FdCallback`, `TimerCallback`, `TaskCallback`
  - `Create()`, `AddFd(int fd, PollEvents interest, FdCallback cb, bool oneshot = false)`, `UpdateFd(WatchId id, PollEvents interest)`, `RemoveFd(WatchId id)`
  - `AddTimer(std::chrono::milliseconds interval, bool repeating, TimerCallback cb)`, `RemoveTimer(TimerId id)`
  - `Post(TaskCallback task)`
  - `Start()`, `Stop()`, `IsRunning()`, `HasActiveFdWatches()`, `PollOnce(int timeout_ms)`
- Add signal & barrier APIs:
  - `using SignalId = uint64_t; inline constexpr SignalId kInvalidSignalId = 0;`
  - `using SignalCallback = std::function<void(int signum)>;`
  - `SignalId AddSignal(int signum, SignalCallback cb);`
  - `bool RemoveSignal(SignalId id);`
  - `void RunOnLoopSync(TaskCallback task);` — if `IsRunning()` and caller is NOT `io_thread_id_`, enqueues `task` onto the loop thread via `uv_async_send` and blocks on a CV until `task` finishes; if `!IsRunning()` or caller IS `io_thread_id_` (re-entrant), runs `task` inline immediately.

### 5.2 `libuv` Implementation Invariants (`src/io/io_event_loop.cpp`)
- **Strict single-thread `uv_loop_t` ownership:** Hide `uv_loop_t`, `uv_async_t wake_async_`, `uv_timer_t poll_timeout_timer_`, and heap-allocated watch wrappers (`PollWatch`, `TimerWatch`, `SignalWatch`) inside `struct IoEventLoop::Impl`.
- **Thread-safe `Start()` / `Stop()`:** Protect lifecycle state transitions (`running_`, `stopping_`, `io_thread_`) under `lifecycle_mu_` so concurrent or repeated `Stop()` calls serialize cleanly until `io_thread_.join()` completes (fixing the existing `IoEventLoop::Stop()` concurrency bug).
- **Synchronous handle mutations & re-entrancy:**
  - `AddFd`, `UpdateFd`, `RemoveFd`, `AddTimer`, `RemoveTimer`, `AddSignal`, `RemoveSignal` run through `RunOnLoopSync(...)` when `running_ && caller != io_thread_id_`, and inline when `!running_` or re-entrant.
  - Because `RemoveFd`/`RemoveTimer`/`RemoveSignal` execute on the single loop thread inside `wake_async_`, any in-flight callback has already returned; `uv_*_stop` + `uv_close(handle, DeleteOnClose)` detaches the fd synchronously inside `uv__io_close` before `RunOnLoopSync` returns, giving a strict synchronous teardown barrier without deadlocking re-entrant self-removal.
- **Non-blocking `Post(TaskCallback)`:** Push into `pending_tasks_` under `task_mu_` and call `uv_async_send(&wake_async_)`. Never blocks on the loop thread (preserves lock ordering with `VirtioMmioDevice::mu_`).
- **`PollEvents` <-> `uv_poll_event` mapping:**
  - `kRead` -> `UV_READABLE | UV_DISCONNECT`
  - `kWrite` -> `UV_WRITABLE`
  - `kError` or `kHangUp` (including `libslirp` watches with only `ERR|HUP` and neither `IN` nor `OUT`) -> `UV_DISCONNECT` (ensuring `uv_poll_start` is never called with a `0` event mask when `interest != kNone`).
  - Callback maps `UV_READABLE -> kRead`, `UV_WRITABLE -> kWrite`, `UV_DISCONNECT -> kHangUp`, and `status < 0 -> kError`.
- **`oneshot` + `HasActiveFdWatches()` invariant:**
  - Track `active_fd_watches_` (`std::atomic<size_t>`). For `oneshot == true`, call `uv_poll_stop` *before* invoking `cb`, and decrement `active_fd_watches_` *after* `cb` returns (only if `cb` did not re-arm via `UpdateFd` and did not remove the watch), preserving the zero-gap WFI wake guarantee tested in `test_machine_components.cpp:462`.
- **`PollOnce(int timeout_ms)` semantics:**
  1. Call `uv_update_time(&loop_)` before inspecting timers or arming `poll_timeout_timer_` (and also before `uv_timer_start` inside `AddTimer` when `!running_`), preventing stale `loop->time` premature timer expiry.
  2. Reset `iteration_dispatched_ = 0U`.
  3. If `!pending_tasks_.empty()` or `timeout_ms == 0`: drain `pending_tasks_` (counting each in `iteration_dispatched_`), then call `uv_run(&loop_, UV_RUN_NOWAIT)`.
  4. Else if `timeout_ms > 0`: if there are no active user handles (`watches_.empty() && timers_.empty() && signals_.empty()`), run `uv_run(&loop_, UV_RUN_NOWAIT)` and return `iteration_dispatched_`; otherwise arm `poll_timeout_timer_` for `static_cast<uint64_t>(timeout_ms)` ms (its callback does not increment `iteration_dispatched_`), run `uv_run(&loop_, UV_RUN_ONCE)`, and call `uv_timer_stop(&poll_timeout_timer_)`.
  5. Else (`timeout_ms < 0`): run `uv_run(&loop_, UV_RUN_ONCE)` (only when user handles or pending tasks exist).
- **Clean destructor `~IoEventLoop()`:** Call `Stop()`, `uv_close` all remaining user handles + `wake_async_` + `poll_timeout_timer_`, run `uv_run(&loop_, UV_RUN_DEFAULT)` until all `close_cb`s have run and freed wrappers, then assert/call `uv_loop_close(&loop_)`.

### 5.3 `HostConsole` Migration (`src/machine/host_console.{hpp,cpp}`) & `GdbStub` `FD_CLOEXEC`
- **Delete all process-global signal state:** Remove `g_os_sigint_received`, `g_winch_write_fd`, `HandleSigint`, `HandleSigwinch`, `winch_pipe[2]`, `ConfigureNonBlockingCloexec`, `DrainPipeNonBlocking`, and `winch_read_fd_` from `src/machine/host_console.cpp`.
- **Per-instance signal state:** Store `std::atomic<bool> sigint_received_{false};`, `SignalId sigint_signal_id_`, and `SignalId winch_signal_id_` on `HostConsole`.
- **Preserve `termios` `Session` & restore `O_NONBLOCK`:** Keep `HostConsole::Session::Impl` setting raw `termios` (`~(ICANON | ECHO | ISIG)`, `~IXON`, preserving `OPOST`) AND save/restore `fcntl(stdin_fd, F_GETFL, 0)` in ctor/dtor so `uv_poll_init`'s `O_NONBLOCK` never leaks back to the host shell.
- **Race-free attach/detach & non-pollable `stdin` fallback:**
  - Guard `attached_loop_`, `watch_id_`, `sigint_signal_id_`, `winch_signal_id_`, `detached_`, and `eof_notified_` under `attach_mu_` (releasing `attach_mu_` before invoking `loop->RemoveFd`/`RemoveSignal`/`RunOnLoopSync`, so `DetachFromEventLoop()` always performs a synchronous barrier even if `DetachSelfOnEof()` raced with it — fixing the existing UAF/barrier bug).
  - In `AttachToEventLoop(IoEventLoop& loop, ...)`:
    - Keep the `::fcntl(stdin_fd_, F_GETFD) < 0` closed-fd check (immediately mark `stdin_eof_` and call `on_eof_notify`).
    - When `TtyActive()`: register `sigint_signal_id_ = loop.AddSignal(SIGINT, ...)` (sets `sigint_received_ = true` and invokes `on_eof_notify` so WFI harts wake promptly on external `SIGINT`) and, if `on_resize`, `winch_signal_id_ = loop.AddSignal(SIGWINCH, ...)` querying `QueryTerminalSize`.
    - For `stdin_fd_`: check `::fstat(stdin_fd_, &st)`: if `S_ISREG(st.st_mode)` or `loop.AddFd(stdin_fd_, PollEvents::kRead, ...)` returns `kInvalidWatchId` (e.g., `/dev/null` on macOS `kqueue` / Linux `epoll`), schedule a `loop.Post(...)` chunk-drain helper that reads available bytes into `ProcessInputBytes` until EOF (`n == 0`) and invokes `DetachSelfOnEof` cleanly.
  - Keep `DetachSelfOnEof` removing `watch_id_` and `winch_signal_id_` (leaving `sigint_signal_id_` active until `DetachFromEventLoop()`).
- **`GdbStub` `FD_CLOEXEC` hygiene (`src/debug/gdb_stub.cpp:71-77`):** Upgrade `SetNonBlocking(int fd)` to set both `O_NONBLOCK` and `FD_CLOEXEC` (`F_SETFD`).

---

## 6. Part 2B — `libslirp 4.9.6` Replacing `src/net/` & Removing `lwIP`

### 6.1 Surface Cleanup & Build Wiring
- **Keep class name `UserNetBackend`** (`src/net/user_net_backend.{hpp,cpp}`) and its public interface (`Create`, `SetRxCallback`, `SendFrame`, `Reset`, `AttachToEventLoop`, `DetachFromEventLoop`, `BoundHostFwdPorts`) so `src/machine/machine.{hpp,cpp}` requires zero behavioral churn.
- **Delete:**
  - `src/net/dhcp_server.{hpp,cpp}`
  - `src/net/udp_nat.{hpp,cpp}`
  - `src/net/net_packets.hpp`
  - `cmake/vcpkg-ports/lwip/` (entire directory)
- **Update `src/net/net_config.{hpp,cpp}`:**
  - Keep `HostFwdRule`, `ParseHostFwdRule` (`tcp:` only, unchanged), `ParseNetOption`, and `UserNetConfig` (`guest_ip`, `gateway_ip`, `dns_ip`, `netmask`, `guest_mac`, `gateway_mac`, `hostfwd_rules`).
  - Remove dead `dns_upstream_ip`, `dns_upstream_port`, and `ResolveHostDnsServer()` (only used by deleted `UdpNatProxy`; `libslirp` natively resolves host DNS via `-lresolv` on macOS and `/etc/resolv.conf` on Linux).
- **Update `vcpkg.json` & `CMakeLists.txt`:**
  - Remove `"lwip"` from `vcpkg.json`.
  - Remove `find_package(lwip CONFIG REQUIRED)` and `lwip::lwip` from `CMakeLists.txt`; link `PkgConfig::SLIRP` `PRIVATE` on `prism_net`; update `prism_net` sources to `src/net/net_config.cpp` and `src/net/user_net_backend.cpp`.

### 6.2 `libslirp` 4.9.6 Integration & Concurrency (`src/net/user_net_backend.cpp`)
- **Configuration (`SlirpConfig`, `version = 6`):**
  - `in_enabled = true`, `in6_enabled = false`, `restricted = 0`, `disable_host_loopback = false`, `enable_emu = false`, `disable_dns = false`, `disable_dhcp = false`, `if_mtu = 0`, `if_mru = 0`.
  - Virtual IPv4 network mapped from `UserNetConfig` (`vnetwork = gateway_ip & netmask`, `vnetmask = netmask`, `vhost = gateway_ip`, `vdhcp_start = guest_ip`, `vnameserver = dns_ip`, converted via `htonl`).
- **Callbacks (`SlirpCb`, v6 — zero deprecated APIs):**
  - `send_packet`: invokes `rx_cb_` under a copied callback snapshot (from `rx_cb_mu_`), always returns `static_cast<slirp_ssize_t>(len)` so guest backpressure never triggers slirp I/O abort.
  - `guest_error`: no-op / safe handler (non-null).
  - `clock_get_ns`: monotonic `std::chrono::steady_clock` nanoseconds since steady epoch.
  - `timer_new_opaque`, `timer_mod`, `timer_free`: manage optional explicit `libslirp` timers (computing relative delay `std::max<int64_t>(0, expire_time_ms - now_ms)` against `clock_get_ns() / 1'000'000` and firing `slirp_handle_timer(slirp_, id, cb_opaque)` on the I/O thread). Leave deprecated `timer_new = nullptr`.
  - `init_completed`: captures `slirp_`.
  - `register_poll_socket`: captures newly bound socket fd when `capturing_hostfwd_fd_` is armed during `slirp_add_hostfwd()`.
  - `unregister_poll_socket`: immediately calls `io_loop_->RemoveFd(watch_id)` and erases `fd` from `active_watches_` **before** `libslirp` calls `::close(fd)`.
  - `notify`: posts a `SyncSlirpPollState()` kick on `io_loop_` if attached.
- **Event-driven poll loop (`SyncSlirpPollState()` — zero 1 ms polling):**
  - Runs strictly on the I/O thread (or inline when `!io_loop_->IsRunning()`).
  - Calls `uint32_t timeout_ms = UINT32_MAX; slirp_pollfds_fill_socket(slirp_, &timeout_ms, OnAddPoll, this);`.
  - Reconciles `active_watches_` (`fd -> {WatchId, PollEvents, poll_idx}`) against `poll_entries_` via `AddFd`/`UpdateFd`/`RemoveFd`.
  - Arms/updates one-shot `slirp_timeout_timer_id_` for `timeout_ms` ms, or removes the timer when `timeout_ms == UINT32_MAX` (true zero-wakeup idle!).
  - On fd readiness: records mapped `SLIRP_POLL_*` revents in `poll_entries_[idx].revents`, calls `slirp_pollfds_poll(slirp_, 0, OnGetRevents, this)`, then `SyncSlirpPollState()`.
  - On timeout firing: calls `slirp_pollfds_poll(slirp_, 0, OnGetRevents, this)` with zeroed revents, then `SyncSlirpPollState()`.
- **Ephemeral `host_port == 0` & warm reboot `Reset()`:**
  - In `Create()`, for each `HostFwdRule`, arm `capturing_hostfwd_fd_ = SLIRP_INVALID_SOCKET`, call `slirp_add_hostfwd(slirp_, /*is_udp=*/0, host_addr, rule.host_port, guest_addr, rule.guest_port)`, and if `rule.host_port == 0`, call `::getsockname(capturing_hostfwd_fd_, ...)` to record the OS-assigned port in `bound_hostfwd_ports_`.
  - In `Reset()` (called while `IoEventLoop` is stopped): clear `pending_tx_frames_` under `tx_mu_`, call `slirp_cleanup(slirp_)`, recreate `slirp_ = slirp_new(...)`, and re-register each rule with `bound_hostfwd_ports_[i]` so the host port stays pinned across guest warm reboots.
- **Race-free `SendFrame()` & `DetachFromEventLoop()`:**
  - `SendFrame()` holds `tx_mu_` across checking `accepting_tx_ && io_loop_ != nullptr`, pushing the frame (bounded by `kMaxPendingTxFrames = 256`), setting `tx_drain_scheduled_ = true`, and invoking non-blocking `io_loop_->Post(...)` (lock order: `tx_mu_` -> `IoEventLoop::Post`).
  - `DetachFromEventLoop()`: sets `accepting_tx_ = false` under `tx_mu_` (preventing any new `Post`), then runs `DetachAllHandlesOnIoThread()` via `loop->RunOnLoopSync(...)` (removing all watches & timers strictly before `slirp_cleanup()` can close fds and draining any in-flight `DrainPendingTxFrames()`), then clears `io_loop_ = nullptr; tx_drain_scheduled_ = false;` under `tx_mu_`.
  - Also supports multiple concurrent `UserNetBackend` instances per process (eliminating `lwIP`'s global singleton restriction).

### 6.3 Network Test Updates (`tests/unit/test_net.cpp`)
- Move minimal Ethernet/IPv4/UDP/TCP/ARP test frame builders directly into `tests/unit/test_net.cpp` (so `src/net/net_packets.hpp` is cleanly deleted).
- Keep `HostFwdAndNetOptionParser` (drop retired `ResolveHostDnsServer` assertions).
- Replace retired internal `DhcpServer` and `UdpNatProxy` tests with end-to-end `UserNetBackend` (`libslirp`) tests:
  1. End-to-end DHCP DISCOVER -> OFFER -> REQUEST -> ACK verifying `10.0.2.15`, gateway `10.0.2.2`, DNS `10.0.2.3`.
  2. End-to-end UDP NAT loopback datagram test (`10.0.2.15` -> `10.0.2.2:<loopback_port>` -> host `127.0.0.1` echo -> reply back to guest).
  3. Keep `UserNetArpIcmpTcpOutboundBackpressureHostFwdAndReset` adapted for `libslirp` wire details (`10.0.2.3` ARP MAC `52:55:0a:00:02:03`, `>=` min Ethernet frame size, and guest ARP reply after `Reset()` so `libslirp` delivers the queued `hostfwd` `SYN`).
  4. Add a concurrent `SendFrame()` + `DetachFromEventLoop()` TSan stress test proving zero data races.

---

## 7. Part 2C — `libfdt 1.8.1` Replacing Manual DTB Assembly (`src/loader/`)

### 7.1 `FdtBuilder` Refactoring (`src/loader/fdt_builder.{hpp,cpp}`)
- Keep `FdtBuilder`'s exact public API unchanged (`kFdtMagic`, `kFdtVersion`, `kFdtLastCompVersion`, `BeginNode`, `EndNode`, `PropEmpty`, `PropU32`, `PropU64`, `PropU32Array`, `PropU64Array`, `PropString`, `PropStringList`, `PropBytes`, `Finish() const`).
- Link `prism_libfdt` `PRIVATE` on `prism_loader` in `CMakeLists.txt`; fix `CMakeLists.txt:46` `prism_libfdt` fallback to `target_include_directories(prism_libfdt SYSTEM INTERFACE "${PRISM_FDT_INCLUDE_DIR}")` so C99 flexible array members in `fdt.h` never trigger `-Wpedantic -Werror`.
- Keep `<libfdt.h>` strictly inside `src/loader/fdt_builder.cpp`.
- Replace manual `struct_block_` / `strings_block_` / `string_offsets_` with a `std::vector<uint8_t> buf_` (initial capacity `4096U`) initialized in `FdtBuilder::FdtBuilder()` via `fdt_create` + `fdt_finish_reservemap`.
- Retain `depth_`, `saw_root_`, and `invalid_` structural validation (since `libfdt`'s SW API does not track node depth or underflow).
- Wrap every `libfdt` SW write call in a small `WithGrowth(...)` helper: on `-FDT_ERR_NOSPACE`, double buffer size (capped at `16 MiB`), call `fdt_resize(buf_.data(), new_buf.data(), static_cast<int>(new_buf.size()))`, swap, and retry.
- Encode `std::string_view` names/strings via NUL-terminated temporary strings (`std::string`), `PropU32Array`/`PropU64Array` via `cpu_to_fdt32`/`cpu_to_fdt64`, and `PropEmpty` via `fdt_property(..., nullptr, 0)` (avoiding `fdt_property_string` macro).
- In `Finish() const`: check `!invalid_ && saw_root_ && depth_ == 0`, copy `std::vector<uint8_t> out = buf_;`, run `fdt_finish` (with `fdt_resize` retry if `-FDT_ERR_NOSPACE`), `out.resize(fdt_totalsize(out.data()))`, validate `fdt_check_full(out.data(), out.size()) == 0`, and return `out`.
- Update stale `"Zero-Dependency"` comments in `fdt_builder.hpp`, `fdt_builder.cpp`, and `CMakeLists.txt`.

### 7.2 FDT Test Updates (`tests/unit/test_fdt_boot.cpp`)
- Update `test_fdt_boot.cpp:182` (`off_mem_rsvmap`) to expect `48U` (or `>= 40U` and 8-byte aligned), matching `libfdt`'s 16-byte aligned reserve map offset.
- Add a growth test in `test_fdt_boot.cpp` writing properties exceeding the initial `4096U` buffer (e.g., 12 KiB) to exercise `fdt_resize` 2× growth and verify `dtc -I dtb -O dts` validates the resulting DTB cleanly.

---

## 8. Left to the Builder

- Exact internal helper names inside `src/io/io_event_loop.cpp`, `src/net/user_net_backend.cpp`, and `src/loader/fdt_builder.cpp`.
- Exact placement of unit tests in `test_machine_components.cpp`, `test_net.cpp`, and `test_fdt_boot.cpp`.
- Whether to fix the minor preexisting `wake_count` test timing window in `tests/unit/test_machine_components.cpp:928` (`WaitUntil` instead of immediate check after `DrainAsyncIo()`) while touching `test_machine_components.cpp` in Task 1.
