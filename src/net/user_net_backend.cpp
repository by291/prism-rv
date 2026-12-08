// =============================================================================
// net/user_net_backend.cpp — Rootless `libslirp` User-Mode IPv4 NAT & HostFwd
// =============================================================================

#include "net/user_net_backend.hpp"

#include <arpa/inet.h>
#include <libslirp.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace prism {
namespace {

constexpr size_t kMinEthHeaderLen = 14U;

// Checks that `mask` is a valid non-trivial contiguous IPv4 subnet mask
// (at least 4 addresses, i.e., neither `0.0.0.0` nor `255.255.255.255`).
bool IsValidContiguousNetmask(uint32_t mask) noexcept {
  if (mask == 0U || mask == 0xFFFF'FFFFU) {
    return false;
  }

  const uint32_t inv = ~mask;
  return (inv & (inv + 1U)) == 0U;
}

// Validates virtual subnet and `hostfwd` configuration before invoking
// `slirp_new()` so misconfigurations return clean errors instead of hitting
// `libslirp` internal assertions.
Status ValidateUserNetConfig(const UserNetConfig& cfg) {
  if (!IsValidContiguousNetmask(cfg.netmask)) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "UserNetBackend: invalid IPv4 netmask '{}'",
                          FormatIpv4(cfg.netmask));
  }

  const uint32_t network = cfg.gateway_ip & cfg.netmask;
  const uint32_t broadcast = network | ~cfg.netmask;

  auto validate_subnet_host = [&](uint32_t ip, const char* role) -> Status {
    if ((ip & cfg.netmask) != network || ip == network || ip == broadcast) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "UserNetBackend: {} IP '{}' is not a valid host in subnet '{}/{}'",
                            role, FormatIpv4(ip), FormatIpv4(network), FormatIpv4(cfg.netmask));
    }
    return Status::Ok();
  };

  if (const Status st = validate_subnet_host(cfg.gateway_ip, "gateway"); !st.IsOk()) {
    return st;
  }
  if (const Status st = validate_subnet_host(cfg.guest_ip, "guest"); !st.IsOk()) {
    return st;
  }
  if (const Status st = validate_subnet_host(cfg.dns_ip, "dns"); !st.IsOk()) {
    return st;
  }

  for (const HostFwdRule& rule : cfg.hostfwd_rules) {
    if (rule.protocol != "tcp") {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "UserNetBackend: unsupported hostfwd protocol '{}'", rule.protocol);
    }

    uint32_t bind_ip = 0U;
    uint32_t guest_ip = 0U;
    if (!ParseIpv4(rule.bind_addr, bind_ip) || !ParseIpv4(rule.guest_ip, guest_ip)) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "UserNetBackend: invalid IPv4 address in hostfwd ({}:{} -> {}:{})",
                            rule.bind_addr, rule.host_port, rule.guest_ip, rule.guest_port);
    }

    if (rule.guest_port == 0U) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "UserNetBackend: hostfwd guest port must be non-zero ({}:{} -> {}:{})",
                            rule.bind_addr, rule.host_port, rule.guest_ip, rule.guest_port);
    }
  }

  return Status::Ok();
}

// Maps `libslirp` poll interest flags (`SLIRP_POLL_*`) to portable `PollEvents`.
PollEvents SlirpEventsToPollEvents(int events) noexcept {
  PollEvents out = PollEvents::kNone;

  if ((events & (SLIRP_POLL_IN | SLIRP_POLL_PRI)) != 0) {
    out = out | PollEvents::kRead;
  }
  if ((events & SLIRP_POLL_OUT) != 0) {
    out = out | PollEvents::kWrite;
  }
  if ((events & SLIRP_POLL_ERR) != 0) {
    out = out | PollEvents::kError;
  }
  if ((events & SLIRP_POLL_HUP) != 0) {
    out = out | PollEvents::kHangUp;
  }
  if (out == PollEvents::kNone && events != 0) {
    out = PollEvents::kHangUp;
  }

  return out;
}

// Maps portable `PollEvents` readiness back to `libslirp` `SLIRP_POLL_*` revents.
int PollEventsToSlirpEvents(PollEvents revents) noexcept {
  int out = 0;

  if (HasEvent(revents, PollEvents::kRead)) {
    out |= SLIRP_POLL_IN;
  }
  if (HasEvent(revents, PollEvents::kWrite)) {
    out |= SLIRP_POLL_OUT;
  }
  if (HasEvent(revents, PollEvents::kError)) {
    out |= SLIRP_POLL_ERR;
  }
  if (HasEvent(revents, PollEvents::kHangUp)) {
    out |= SLIRP_POLL_HUP;
  }

  return out;
}

// Populates a `libslirp` v6 IPv4 configuration from `UserNetConfig`.
SlirpConfig MakeSlirpConfig(const UserNetConfig& cfg) noexcept {
  SlirpConfig slirp_cfg{};
  slirp_cfg.version = 6U;
  slirp_cfg.restricted = 0;
  slirp_cfg.in_enabled = true;
  slirp_cfg.vnetwork.s_addr = htonl(cfg.gateway_ip & cfg.netmask);
  slirp_cfg.vnetmask.s_addr = htonl(cfg.netmask);
  slirp_cfg.vhost.s_addr = htonl(cfg.gateway_ip);
  slirp_cfg.in6_enabled = false;
  slirp_cfg.vdhcp_start.s_addr = htonl(cfg.guest_ip);
  slirp_cfg.vnameserver.s_addr = htonl(cfg.dns_ip);
  slirp_cfg.if_mtu = 0U;
  slirp_cfg.if_mru = 0U;
  slirp_cfg.disable_host_loopback = false;
  slirp_cfg.enable_emu = false;
  slirp_cfg.disable_dns = false;
  slirp_cfg.disable_dhcp = false;
  return slirp_cfg;
}

}  // namespace

// Private implementation owning the `Slirp*` stack and all I/O-thread-exclusive
// polling and timer state. Every method touching `slirp`, `io_loop_on_thread`,
// `poll_entries`, `active_watches`, or `slirp_timers` runs strictly on the
// owning `IoEventLoop` thread (or inline while the loop is stopped).
struct UserNetBackend::Impl {
  struct PollEntry {
    slirp_os_socket fd = SLIRP_INVALID_SOCKET;
    int events = 0;
    int revents = 0;
  };

  struct ActiveWatch {
    WatchId watch_id = kInvalidWatchId;
    PollEvents interest = PollEvents::kNone;
    int poll_idx = -1;
  };

  struct SlirpTimer {
    Impl* owner = nullptr;
    SlirpTimerId id = SLIRP_TIMER_RA;
    void* cb_opaque = nullptr;
    TimerId io_timer_id = kInvalidTimerId;
    int64_t expire_time_ms = -1;
    bool active = false;
  };

  UserNetBackend* owner = nullptr;
  UserNetConfig cfg{};
  Slirp* slirp = nullptr;

  // Pinned bound host ports in `cfg.hostfwd_rules` order (immutable after `Create()`).
  std::vector<uint16_t> bound_hostfwd_ports;

  // Ephemeral socket capture state armed strictly around `slirp_add_hostfwd()`.
  bool capturing_hostfwd = false;
  slirp_os_socket captured_hostfwd_fd = SLIRP_INVALID_SOCKET;

  // I/O-thread-only attachment state (never accessed from guest TX threads).
  IoEventLoop* io_loop_on_thread = nullptr;
  std::shared_ptr<std::atomic<bool>> attach_active_on_thread;
  std::vector<PollEntry> poll_entries;
  std::unordered_map<int, ActiveWatch> active_watches;
  TimerId slirp_timeout_timer_id = kInvalidTimerId;
  std::unordered_map<SlirpTimer*, std::unique_ptr<SlirpTimer>> slirp_timers;
  bool in_sync_poll_state = false;
  bool resync_requested = false;
  bool notify_kick_scheduled = false;

  // ---------------------------------------------------------------------------
  // Static `SlirpCb` v6 callbacks (zero deprecated fields or APIs)
  // ---------------------------------------------------------------------------

  static SlirpCb MakeCallbacks() noexcept {
    // Zero-initialization leaves deprecated `timer_new`, `register_poll_fd`,
    // and `unregister_poll_fd` null without referencing deprecated declarations.
    SlirpCb cb{};
    cb.send_packet = &Impl::OnSendPacket;
    cb.guest_error = &Impl::OnGuestError;
    cb.clock_get_ns = &Impl::OnClockGetNs;
    cb.timer_free = &Impl::OnTimerFree;
    cb.timer_mod = &Impl::OnTimerMod;
    cb.notify = &Impl::OnNotify;
    cb.init_completed = &Impl::OnInitCompleted;
    cb.timer_new_opaque = &Impl::OnTimerNewOpaque;
    cb.register_poll_socket = &Impl::OnRegisterPollSocket;
    cb.unregister_poll_socket = &Impl::OnUnregisterPollSocket;
    return cb;
  }

  static slirp_ssize_t OnSendPacket(const void* buf, size_t len, void* opaque) {
    auto* impl = static_cast<Impl*>(opaque);
    if (impl != nullptr && impl->owner != nullptr && buf != nullptr && len > 0U) {
      impl->owner->EmitRxFrame(std::span<const uint8_t>(static_cast<const uint8_t*>(buf), len));
    }

    // Always report full consumption so guest RX ring backpressure drops
    // packets cleanly (letting TCP retransmit) instead of aborting slirp I/O.
    return static_cast<slirp_ssize_t>(len);
  }

  static void OnGuestError(const char* /*msg*/, void* /*opaque*/) noexcept {
    // Guest-originated malformed packets are non-fatal; ignore silently.
  }

  static int64_t OnClockGetNs(void* /*opaque*/) noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
  }

  static void OnInitCompleted(Slirp* slirp_instance, void* opaque) noexcept {
    auto* impl = static_cast<Impl*>(opaque);
    if (impl != nullptr) {
      impl->slirp = slirp_instance;
    }
  }

  static void* OnTimerNewOpaque(SlirpTimerId id, void* cb_opaque, void* opaque) {
    auto* impl = static_cast<Impl*>(opaque);
    if (impl == nullptr) {
      return nullptr;
    }

    auto timer = std::make_unique<SlirpTimer>();
    timer->owner = impl;
    timer->id = id;
    timer->cb_opaque = cb_opaque;

    SlirpTimer* raw = timer.get();
    impl->slirp_timers.emplace(raw, std::move(timer));
    return raw;
  }

  static void OnTimerMod(void* timer_ptr, int64_t expire_time_ms, void* opaque) {
    auto* impl = static_cast<Impl*>(opaque);
    auto* timer = static_cast<SlirpTimer*>(timer_ptr);
    if (impl == nullptr || timer == nullptr || !impl->slirp_timers.contains(timer)) {
      return;
    }

    if (timer->io_timer_id != kInvalidTimerId && impl->io_loop_on_thread != nullptr) {
      impl->io_loop_on_thread->RemoveTimer(timer->io_timer_id);
      timer->io_timer_id = kInvalidTimerId;
    }

    timer->expire_time_ms = expire_time_ms;
    timer->active = true;

    if (impl->io_loop_on_thread != nullptr) {
      impl->ArmSlirpTimer(*timer);
    }
  }

  static void OnTimerFree(void* timer_ptr, void* opaque) {
    auto* impl = static_cast<Impl*>(opaque);
    auto* timer = static_cast<SlirpTimer*>(timer_ptr);
    if (impl == nullptr || timer == nullptr) {
      return;
    }

    const auto it = impl->slirp_timers.find(timer);
    if (it == impl->slirp_timers.end()) {
      return;
    }

    if (it->second->io_timer_id != kInvalidTimerId && impl->io_loop_on_thread != nullptr) {
      impl->io_loop_on_thread->RemoveTimer(it->second->io_timer_id);
      it->second->io_timer_id = kInvalidTimerId;
    }

    impl->slirp_timers.erase(it);
  }

  static void OnRegisterPollSocket(slirp_os_socket fd, void* opaque) noexcept {
    if (fd != SLIRP_INVALID_SOCKET) {
#ifdef SO_NOSIGPIPE
      // `libslirp` invokes `send()` on its host sockets without `MSG_NOSIGNAL`;
      // disable per-socket `SIGPIPE` on macOS/BSD as soon as a socket registers.
      const int one = 1;
      (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    }

    auto* impl = static_cast<Impl*>(opaque);
    if (impl != nullptr && impl->capturing_hostfwd && fd != SLIRP_INVALID_SOCKET) {
      impl->captured_hostfwd_fd = fd;
    }
  }

  static void OnUnregisterPollSocket(slirp_os_socket fd, void* opaque) {
    auto* impl = static_cast<Impl*>(opaque);
    if (impl == nullptr || fd == SLIRP_INVALID_SOCKET) {
      return;
    }

    // Remove the OS poller watch synchronously BEFORE `libslirp` calls
    // `::close(fd)` so `kqueue`/`epoll` and `libuv` never observe a closed or
    // reused fd inside an existing `uv_poll_t` handle.
    if (impl->io_loop_on_thread != nullptr) {
      const auto it = impl->active_watches.find(fd);
      if (it != impl->active_watches.end()) {
        const WatchId wid = it->second.watch_id;
        impl->active_watches.erase(it);
        impl->io_loop_on_thread->RemoveFd(wid);
      }
    }

    // Invalidate any matching `poll_entries` slot so stale revents are never
    // handed back if `slirp_pollfds_poll()` is currently in flight.
    for (PollEntry& entry : impl->poll_entries) {
      if (entry.fd == fd) {
        entry.fd = SLIRP_INVALID_SOCKET;
        entry.revents = 0;
      }
    }
  }

  static void OnNotify(void* opaque) {
    auto* impl = static_cast<Impl*>(opaque);
    if (impl == nullptr || impl->io_loop_on_thread == nullptr ||
        impl->attach_active_on_thread == nullptr) {
      return;
    }

    if (impl->in_sync_poll_state) {
      impl->resync_requested = true;
      return;
    }

    if (impl->notify_kick_scheduled) {
      return;
    }

    impl->notify_kick_scheduled = true;
    std::shared_ptr<std::atomic<bool>> token = impl->attach_active_on_thread;
    impl->io_loop_on_thread->Post([impl, token = std::move(token)]() {
      // Guard against stale posted tasks running after `DetachFromEventLoop()`
      // returns (`DrainSyncOpsOnLoopThread` runs before `DrainPendingTasks`).
      if (!token->load(std::memory_order_acquire)) {
        return;
      }
      impl->notify_kick_scheduled = false;
      impl->SyncSlirpPollState();
    });
  }

  static int OnAddPollSocket(slirp_os_socket fd, int events, void* opaque) {
    auto* impl = static_cast<Impl*>(opaque);
    if (impl == nullptr) {
      return -1;
    }

    const int idx = static_cast<int>(impl->poll_entries.size());
    impl->poll_entries.push_back(PollEntry{
        .fd = fd,
        .events = events,
        .revents = 0,
    });
    return idx;
  }

  static int OnGetRevents(int idx, void* opaque) noexcept {
    auto* impl = static_cast<Impl*>(opaque);
    if (impl == nullptr || idx < 0 || static_cast<size_t>(idx) >= impl->poll_entries.size()) {
      return 0;
    }

    const PollEntry& entry = impl->poll_entries[static_cast<size_t>(idx)];
    if (entry.fd == SLIRP_INVALID_SOCKET) {
      return 0;
    }
    return entry.revents;
  }

  // ---------------------------------------------------------------------------
  // Lifecycle & `hostfwd` setup helpers
  // ---------------------------------------------------------------------------

  Status InitSlirpInstance(bool capture_initial_ports) {
    // `libslirp` retains the `const SlirpCb*` pointer for the lifetime of the
    // `Slirp*` instance rather than copying the struct, so keep the callback
    // table in static storage.
    static const SlirpCb kCallbacks = MakeCallbacks();
    const SlirpConfig slirp_cfg = MakeSlirpConfig(cfg);

    slirp = slirp_new(&slirp_cfg, &kCallbacks, this);
    if (slirp == nullptr) {
      return Status::Error(ErrorCode::INTERNAL_ERROR, "UserNetBackend: slirp_new() failed");
    }

    const Status fwd_st = RegisterHostFwdRules(capture_initial_ports);
    if (!fwd_st.IsOk()) {
      CleanupSlirp();
      return fwd_st;
    }

    return Status::Ok();
  }

  void CleanupSlirp() noexcept {
    if (slirp != nullptr) {
      slirp_cleanup(slirp);
      slirp = nullptr;
    }
    poll_entries.clear();
    active_watches.clear();
    slirp_timers.clear();
  }

  Status RegisterHostFwdRules(bool capture_initial_ports) {
    if (capture_initial_ports) {
      bound_hostfwd_ports.clear();
      bound_hostfwd_ports.reserve(cfg.hostfwd_rules.size());
    }

    for (size_t i = 0U; i < cfg.hostfwd_rules.size(); ++i) {
      const HostFwdRule& rule = cfg.hostfwd_rules[i];

      uint32_t bind_ip = 0U;
      uint32_t guest_ip = 0U;
      if (!ParseIpv4(rule.bind_addr, bind_ip) || !ParseIpv4(rule.guest_ip, guest_ip)) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "UserNetBackend: invalid IPv4 address in hostfwd ({}:{} -> {}:{})",
                              rule.bind_addr, rule.host_port, rule.guest_ip, rule.guest_port);
      }

      struct in_addr host_addr{};
      host_addr.s_addr = htonl(bind_ip);
      struct in_addr guest_addr{};
      guest_addr.s_addr = htonl(guest_ip);

      const uint16_t port_to_bind = capture_initial_ports ? rule.host_port : bound_hostfwd_ports[i];

      // Arm `capturing_hostfwd` so `OnRegisterPollSocket` records the listening
      // socket fd created by `slirp_add_hostfwd()` for ephemeral port discovery.
      capturing_hostfwd = true;
      captured_hostfwd_fd = SLIRP_INVALID_SOCKET;
      const int rc =
          slirp_add_hostfwd(slirp, /*is_udp=*/0, host_addr, static_cast<int>(port_to_bind),
                            guest_addr, static_cast<int>(rule.guest_port));
      const slirp_os_socket bound_fd = captured_hostfwd_fd;
      capturing_hostfwd = false;
      captured_hostfwd_fd = SLIRP_INVALID_SOCKET;

      if (rc != 0) {
        return Status::Errorf(ErrorCode::IO_ERROR,
                              "UserNetBackend: slirp_add_hostfwd({}:{} -> {}:{}) failed (errno={})",
                              rule.bind_addr, port_to_bind, rule.guest_ip, rule.guest_port, errno);
      }

      if (capture_initial_ports) {
        uint16_t actual_port = rule.host_port;
        if (actual_port == 0U) {
          if (bound_fd == SLIRP_INVALID_SOCKET) {
            return Status::Error(
                ErrorCode::INTERNAL_ERROR,
                "UserNetBackend: failed to capture ephemeral hostfwd listening socket");
          }

          struct sockaddr_in bound_addr{};
          socklen_t bound_len = sizeof(bound_addr);
          if (::getsockname(bound_fd, reinterpret_cast<struct sockaddr*>(&bound_addr),
                            &bound_len) != 0) {
            return Status::Errorf(ErrorCode::IO_ERROR,
                                  "UserNetBackend: getsockname() failed for hostfwd (errno={})",
                                  errno);
          }

          actual_port = ntohs(bound_addr.sin_port);
          if (actual_port == 0U) {
            return Status::Error(ErrorCode::INTERNAL_ERROR,
                                 "UserNetBackend: getsockname() returned ephemeral port 0");
          }
        }
        bound_hostfwd_ports.push_back(actual_port);
      }
    }

    return Status::Ok();
  }

  // ---------------------------------------------------------------------------
  // Event-driven `IoEventLoop` reconciliation (I/O-thread-only)
  // ---------------------------------------------------------------------------

  void ArmSlirpTimer(SlirpTimer& timer) {
    if (io_loop_on_thread == nullptr) {
      return;
    }

    const int64_t now_ms = OnClockGetNs(this) / 1'000'000LL;
    const int64_t delay_ms = std::max<int64_t>(0LL, timer.expire_time_ms - now_ms);
    timer.io_timer_id = io_loop_on_thread->AddTimer(
        std::chrono::milliseconds(delay_ms), /*repeating=*/false,
        [this, timer_ptr = &timer]() { OnExplicitSlirpTimerFired(timer_ptr); });
  }

  void OnExplicitSlirpTimerFired(SlirpTimer* timer) {
    if (slirp == nullptr || io_loop_on_thread == nullptr || !slirp_timers.contains(timer)) {
      return;
    }

    timer->io_timer_id = kInvalidTimerId;
    timer->active = false;
    slirp_handle_timer(slirp, timer->id, timer->cb_opaque);
    SyncSlirpPollState();
  }

  void AttachOnIoThread(IoEventLoop& io_loop, std::shared_ptr<std::atomic<bool>> token) {
    io_loop_on_thread = &io_loop;
    attach_active_on_thread = std::move(token);
    notify_kick_scheduled = false;

    for (auto& [raw_ptr, timer_ptr] : slirp_timers) {
      (void)raw_ptr;
      if (timer_ptr->active && timer_ptr->io_timer_id == kInvalidTimerId) {
        ArmSlirpTimer(*timer_ptr);
      }
    }

    SyncSlirpPollState();
  }

  void DetachAllHandlesOnIoThread() {
    if (io_loop_on_thread == nullptr) {
      return;
    }

    if (slirp_timeout_timer_id != kInvalidTimerId) {
      io_loop_on_thread->RemoveTimer(slirp_timeout_timer_id);
      slirp_timeout_timer_id = kInvalidTimerId;
    }

    for (auto& [raw_ptr, timer_ptr] : slirp_timers) {
      (void)raw_ptr;
      if (timer_ptr->io_timer_id != kInvalidTimerId) {
        io_loop_on_thread->RemoveTimer(timer_ptr->io_timer_id);
        timer_ptr->io_timer_id = kInvalidTimerId;
      }
    }

    for (auto& [fd, watch] : active_watches) {
      (void)fd;
      if (watch.watch_id != kInvalidWatchId) {
        io_loop_on_thread->RemoveFd(watch.watch_id);
      }
    }
    active_watches.clear();
    poll_entries.clear();

    notify_kick_scheduled = false;
    resync_requested = false;
    attach_active_on_thread.reset();
    io_loop_on_thread = nullptr;
  }

  void SyncSlirpPollState() {
    if (slirp == nullptr || io_loop_on_thread == nullptr) {
      return;
    }

    if (in_sync_poll_state) {
      resync_requested = true;
      return;
    }

    in_sync_poll_state = true;
    do {
      resync_requested = false;
      SyncSlirpPollStateOnce();
    } while (resync_requested && slirp != nullptr && io_loop_on_thread != nullptr);
    in_sync_poll_state = false;
  }

  void SyncSlirpPollStateOnce() {
    poll_entries.clear();
    uint32_t timeout_ms = std::numeric_limits<uint32_t>::max();
    slirp_pollfds_fill_socket(slirp, &timeout_ms, &Impl::OnAddPollSocket, this);

    // Mark existing watches unseen so we can sweep stale ones in one pass.
    for (auto& [fd, watch] : active_watches) {
      (void)fd;
      watch.poll_idx = -1;
    }

    for (size_t idx = 0U; idx < poll_entries.size(); ++idx) {
      const PollEntry& entry = poll_entries[idx];
      if (entry.fd == SLIRP_INVALID_SOCKET) {
        continue;
      }

      const PollEvents interest = SlirpEventsToPollEvents(entry.events);
      if (interest == PollEvents::kNone) {
        continue;
      }

      const int fd = entry.fd;
      const auto it = active_watches.find(fd);
      if (it != active_watches.end()) {
        it->second.poll_idx = static_cast<int>(idx);
        if (it->second.interest != interest) {
          (void)io_loop_on_thread->UpdateFd(it->second.watch_id, interest);
          it->second.interest = interest;
        }
      } else {
        const WatchId wid = io_loop_on_thread->AddFd(
            fd, interest,
            [this, fd](int /*ready_fd*/, PollEvents revents) { OnSlirpFdReady(fd, revents); });
        if (wid != kInvalidWatchId) {
          active_watches.emplace(fd, ActiveWatch{
                                         .watch_id = wid,
                                         .interest = interest,
                                         .poll_idx = static_cast<int>(idx),
                                     });
        }
      }
    }

    for (auto it = active_watches.begin(); it != active_watches.end();) {
      if (it->second.poll_idx < 0) {
        const WatchId wid = it->second.watch_id;
        it = active_watches.erase(it);
        io_loop_on_thread->RemoveFd(wid);
      } else {
        ++it;
      }
    }

    // Reconcile the `libslirp` internal timeout timer: arm a one-shot timer
    // strictly when `timeout_ms != UINT32_MAX` so idle networking incurs zero
    // periodic timer wakeups.
    if (slirp_timeout_timer_id != kInvalidTimerId) {
      io_loop_on_thread->RemoveTimer(slirp_timeout_timer_id);
      slirp_timeout_timer_id = kInvalidTimerId;
    }

    if (timeout_ms != std::numeric_limits<uint32_t>::max()) {
      slirp_timeout_timer_id =
          io_loop_on_thread->AddTimer(std::chrono::milliseconds(timeout_ms), /*repeating=*/false,
                                      [this]() { OnSlirpTimeout(); });
    }
  }

  void OnSlirpFdReady(int fd, PollEvents revents) {
    if (slirp == nullptr || io_loop_on_thread == nullptr) {
      return;
    }

    const auto it = active_watches.find(fd);
    if (it == active_watches.end()) {
      return;
    }

    const int poll_idx = it->second.poll_idx;
    if (poll_idx < 0 || static_cast<size_t>(poll_idx) >= poll_entries.size()) {
      SyncSlirpPollState();
      return;
    }

    const int slirp_revents = PollEventsToSlirpEvents(revents);
    if (slirp_revents == 0) {
      return;
    }

    for (PollEntry& entry : poll_entries) {
      entry.revents = 0;
    }
    poll_entries[static_cast<size_t>(poll_idx)].revents = slirp_revents;

    slirp_pollfds_poll(slirp, /*select_error=*/0, &Impl::OnGetRevents, this);
    SyncSlirpPollState();
  }

  void OnSlirpTimeout() {
    // `IoEventLoop` has already erased and closed this one-shot timer before
    // invoking its callback.
    slirp_timeout_timer_id = kInvalidTimerId;

    if (slirp == nullptr || io_loop_on_thread == nullptr) {
      return;
    }

    for (PollEntry& entry : poll_entries) {
      entry.revents = 0;
    }

    slirp_pollfds_poll(slirp, /*select_error=*/0, &Impl::OnGetRevents, this);
    SyncSlirpPollState();
  }
};

UserNetBackend::UserNetBackend(const UserNetConfig& cfg, std::unique_ptr<Impl> impl)
    : cfg_(cfg), impl_(std::move(impl)) {
  impl_->owner = this;
}

Result<std::unique_ptr<UserNetBackend>> UserNetBackend::Create(const UserNetConfig& cfg) {
  // `libslirp` performs plain POSIX `send()` calls on host sockets without
  // `MSG_NOSIGNAL`, so ignore `SIGPIPE` process-wide (standard for POSIX
  // networking stacks such as QEMU) to turn broken-pipe writes into `EPIPE`.
  static std::once_flag ignore_sigpipe_once;
  std::call_once(ignore_sigpipe_once, []() { (void)std::signal(SIGPIPE, SIG_IGN); });

  if (const Status valid_st = ValidateUserNetConfig(cfg); !valid_st.IsOk()) {
    return valid_st;
  }

  auto impl = std::make_unique<Impl>();
  impl->cfg = cfg;

  std::unique_ptr<UserNetBackend> backend(new UserNetBackend(cfg, std::move(impl)));
  if (const Status init_st = backend->impl_->InitSlirpInstance(/*capture_initial_ports=*/true);
      !init_st.IsOk()) {
    return init_st;
  }

  return backend;
}

UserNetBackend::~UserNetBackend() {
  // Silence inbound RX emission before detaching and tearing down `libslirp` so
  // teardown packets can never invoke a caller's dying callback.
  {
    std::lock_guard<std::mutex> lock(rx_cb_mu_);
    rx_cb_ = {};
  }

  // Strictly detach all `IoEventLoop` handles and join any in-flight loop-thread
  // task BEFORE `slirp_cleanup()` closes underlying OS sockets.
  DetachFromEventLoop();

  if (impl_ != nullptr) {
    impl_->CleanupSlirp();
  }
}

void UserNetBackend::AttachToEventLoop(IoEventLoop& io_loop) {
  DetachFromEventLoop();

  auto token = std::make_shared<std::atomic<bool>>(true);

  // Initialize I/O-thread-exclusive state and register watches/timers BEFORE
  // opening `accepting_tx_` so no concurrent `SendFrame()` can schedule a TX
  // drain before `io_loop_on_thread` is live.
  io_loop.RunOnLoopSync([this, &io_loop, token]() { impl_->AttachOnIoThread(io_loop, token); });

  {
    std::lock_guard<std::mutex> lock(tx_mu_);
    io_loop_ = &io_loop;
    attach_active_ = std::move(token);
    accepting_tx_ = true;
    tx_drain_scheduled_ = false;
  }
}

void UserNetBackend::DetachFromEventLoop() {
  IoEventLoop* loop = nullptr;

  {
    std::lock_guard<std::mutex> lock(tx_mu_);
    loop = io_loop_;
    accepting_tx_ = false;
    if (attach_active_ != nullptr) {
      // Invalidates any already-posted `DrainPendingTxFrames()` or `OnNotify()`
      // lambdas that have not yet run on the I/O thread, preventing UAF if
      // `IoEventLoop` runs `DrainSyncOpsOnLoopThread()` before
      // `DrainPendingTasksOnLoopThread()`.
      attach_active_->store(false, std::memory_order_release);
      attach_active_.reset();
    }
    io_loop_ = nullptr;
    pending_tx_frames_.clear();
    tx_drain_scheduled_ = false;
  }

  if (loop != nullptr) {
    // Synchronous barrier: waits for any in-flight callback/task on the single
    // I/O thread to finish and removes all fd watches and timers before return.
    loop->RunOnLoopSync([this]() { impl_->DetachAllHandlesOnIoThread(); });
  }
}

std::vector<uint16_t> UserNetBackend::BoundHostFwdPorts() const {
  return impl_ != nullptr ? impl_->bound_hostfwd_ports : std::vector<uint16_t>{};
}

void UserNetBackend::SetRxCallback(RxFrameCallback cb) {
  std::lock_guard<std::mutex> lock(rx_cb_mu_);
  rx_cb_ = std::move(cb);
}

void UserNetBackend::EmitRxFrame(std::span<const uint8_t> frame) {
  RxFrameCallback cb;
  {
    std::lock_guard<std::mutex> lock(rx_cb_mu_);
    cb = rx_cb_;
  }
  if (cb) {
    cb(frame);
  }
}

void UserNetBackend::SendFrame(std::span<const uint8_t> frame) {
  if (frame.size() < kMinEthHeaderLen ||
      frame.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return;
  }

  // Strictly non-blocking: hold `tx_mu_` across checking `accepting_tx_` and
  // calling `io_loop_->Post(...)` so `DetachFromEventLoop()` cannot race with
  // `io_loop_` becoming null. Lock order is always
  // `VirtioMmioDevice::mu_` -> `tx_mu_` -> `IoEventLoop::task_mu_`.
  std::lock_guard<std::mutex> lock(tx_mu_);
  if (!accepting_tx_ || io_loop_ == nullptr || attach_active_ == nullptr) {
    return;
  }

  if (pending_tx_frames_.size() >= kMaxPendingTxFrames) {
    return;
  }

  pending_tx_frames_.emplace_back(frame.begin(), frame.end());
  if (!tx_drain_scheduled_) {
    tx_drain_scheduled_ = true;
    std::shared_ptr<std::atomic<bool>> token = attach_active_;
    io_loop_->Post([this, token = std::move(token)]() {
      // Check the attachment token BEFORE dereferencing `this` so a queued task
      // executing after `DetachFromEventLoop()` + `~UserNetBackend()` never UAFs.
      if (!token->load(std::memory_order_acquire)) {
        return;
      }
      DrainPendingTxFrames();
    });
  }
}

void UserNetBackend::Reset() {
  // Caller guarantees `IoEventLoop` is stopped (warm reboot boundary).
  DetachFromEventLoop();

  {
    std::lock_guard<std::mutex> lock(tx_mu_);
    pending_tx_frames_.clear();
    tx_drain_scheduled_ = false;
  }

  // Destroy the old `libslirp` state (dropping all guest TCP/UDP/ARP/DHCP state)
  // and recreate a fresh stack re-binding every `hostfwd` rule on its pinned
  // host port from `bound_hostfwd_ports`.
  impl_->CleanupSlirp();
  (void)impl_->InitSlirpInstance(/*capture_initial_ports=*/false);
}

void UserNetBackend::DrainPendingTxFrames() {
  std::vector<std::vector<uint8_t>> batch;
  {
    std::lock_guard<std::mutex> lock(tx_mu_);
    if (!accepting_tx_) {
      tx_drain_scheduled_ = false;
      return;
    }
    batch.swap(pending_tx_frames_);
    tx_drain_scheduled_ = false;
  }

  if (batch.empty() || impl_->slirp == nullptr) {
    return;
  }

  for (const std::vector<uint8_t>& frame : batch) {
    slirp_input(impl_->slirp, frame.data(), static_cast<int>(frame.size()));
  }

  impl_->SyncSlirpPollState();
}

}  // namespace prism
