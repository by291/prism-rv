#pragma once

// =============================================================================
// net/user_net_backend.hpp — Rootless `libslirp` User-Mode IPv4 NAT & HostFwd
// =============================================================================
//
// Implements `NetBackend` for `VirtioNetBackend` on top of `libslirp 4.9.6`
// (`SlirpConfig` v6) integrated onto `IoEventLoop` in purely event-driven mode:
//   - Virtual `10.0.2.0/24` subnet (configurable via `UserNetConfig`):
//       * Guest IP:   `10.0.2.15/24` (assigned via `libslirp`'s built-in DHCPv4)
//       * Gateway IP: `10.0.2.2`     (aliases host loopback `127.0.0.1`)
//       * DNS IP:     `10.0.2.3:53`  (forwards DNS to the host resolver)
//   - Event-driven `IoEventLoop` integration:
//       * Reconciles `slirp_pollfds_fill_socket()` / `slirp_pollfds_poll()`
//         onto `IoEventLoop::AddFd` / `UpdateFd` / `RemoveFd` and arms a
//         one-shot timer only when `timeout_ms != UINT32_MAX` (zero idle
//         polling wakeups).
//       * Unregisters closed sockets from `IoEventLoop` synchronously inside
//         `unregister_poll_socket` before `libslirp` calls `::close(fd)`.
//   - Inbound TCP `hostfwd`: eagerly binds configured host TCP listeners in
//     `Create()`, records OS-assigned ephemeral ports (`host_port == 0`), and
//     re-binds the exact same host ports across warm reboot `Reset()`.
//
// CONCURRENCY & LIFETIME INVARIANTS:
// 1. 100% of `libslirp` calls, socket readiness dispatches, and timers execute
//    exclusively on the single `IoEventLoop` thread (or synchronously when
//    `IoEventLoop` is stopped). Multiple concurrent `UserNetBackend` instances
//    coexist cleanly with zero process-global state.
// 2. `SendFrame()` from CPU hart threads is strictly non-blocking: it checks
//    `accepting_tx_` under `tx_mu_`, enforces `kMaxPendingTxFrames`, and posts
//    a token-guarded drain task via `IoEventLoop::Post()`. Lock order is always
//    `VirtioMmioDevice::mu_` -> `tx_mu_` -> `IoEventLoop::task_mu_`, never
//    reversed.
// 3. `DetachFromEventLoop()` flips `accepting_tx_ = false` and invalidates the
//    attachment-scoped `attach_active_` token under `tx_mu_`, then runs a
//    synchronous `RunOnLoopSync` teardown barrier that removes every fd watch
//    and timer on the I/O thread before returning (and strictly before
//    `slirp_cleanup()` or `~UserNetBackend()` can close sockets or free `this`).
// 4. `Reset()` tears down and recreates the `libslirp` instance while pinning
//    previously bound `hostfwd` ports. Caller guarantees `IoEventLoop` is
//    stopped during warm reboot.
//
// HEADER HYGIENE: keeps `<libslirp.h>`, `<glib.h>`, and all POSIX socket
// headers strictly private to `src/net/user_net_backend.cpp`.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "core/status.hpp"
#include "devices/net_backend.hpp"
#include "io/io_event_loop.hpp"
#include "net/net_config.hpp"

namespace prism {

// Rootless cross-platform `libslirp`-backed `NetBackend` with NAT and TCP `hostfwd`.
class UserNetBackend final : public NetBackend {
 public:
  static constexpr size_t kMaxPendingTxFrames = 256U;

  // Validates `cfg`, initializes a `libslirp` v6 stack, and eagerly binds all
  // configured TCP `hostfwd` listening sockets (returning an error immediately
  // on invalid subnet/rule configuration or bind conflicts).
  static Result<std::unique_ptr<UserNetBackend>> Create(const UserNetConfig& cfg);

  ~UserNetBackend() override;

  UserNetBackend(const UserNetBackend&) = delete;
  UserNetBackend& operator=(const UserNetBackend&) = delete;

  // Attaches `libslirp` sockets and timers onto `io_loop` and enables guest TX.
  void AttachToEventLoop(IoEventLoop& io_loop);

  // Synchronously detaches all `libslirp` watches and timers from the attached
  // `IoEventLoop` and invalidates any still-queued posted drain/notify tasks.
  void DetachFromEventLoop();

  // Returns the actual bound host TCP ports for each configured `hostfwd` rule
  // in configuration order (resolving OS-assigned ports when `host_port == 0`).
  std::vector<uint16_t> BoundHostFwdPorts() const;

  void SetRxCallback(RxFrameCallback cb) override;
  void SendFrame(std::span<const uint8_t> frame) override;
  void Reset() override;

 private:
  struct Impl;

  UserNetBackend(const UserNetConfig& cfg, std::unique_ptr<Impl> impl);

  void DrainPendingTxFrames();
  void EmitRxFrame(std::span<const uint8_t> frame);

  UserNetConfig cfg_;
  std::unique_ptr<Impl> impl_;

  std::mutex rx_cb_mu_;
  RxFrameCallback rx_cb_;

  // Guards guest TX queueing and cross-thread attach/detach handoff.
  // Lock order: `VirtioMmioDevice::mu_` -> `tx_mu_` -> `IoEventLoop::task_mu_`.
  std::mutex tx_mu_;
  std::vector<std::vector<uint8_t>> pending_tx_frames_;
  bool tx_drain_scheduled_ = false;
  bool accepting_tx_ = false;
  IoEventLoop* io_loop_ = nullptr;
  std::shared_ptr<std::atomic<bool>> attach_active_;
};

}  // namespace prism
