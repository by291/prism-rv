#pragma once

// =============================================================================
// net/user_net_backend.hpp — Rootless lwIP User-Mode IPv4 NAT & TCP HostFwd
// =============================================================================
//
// Implements `NetBackend` for `VirtioNetBackend` using `lwIP 2.2.1` (`NO_SYS=1`)
// paired with C++20 L2/ARP, DHCPv4, ICMP Echo, UDP NAT (virtual DNS), and
// POSIX non-blocking host TCP socket bridging:
//   - Virtual `10.0.2.0/24` subnet:
//       * Guest IP:   `10.0.2.15/24` (assigned via `DhcpServer`)
//       * Gateway IP: `10.0.2.2`     (routes guest TCP/UDP to host `127.0.0.1`)
//       * DNS IP:     `10.0.2.3:53`  (forwards UDP DNS to `/etc/resolv.conf`)
//   - Outbound TCP NAT: guest connects to arbitrary external `IP:port` (or
//     `10.0.2.2:port` -> `127.0.0.1:port`) via `lwIP`'s transparent-proxy
//     wildcard listener + non-blocking host `SOCK_STREAM` proxy.
//   - Inbound TCP `hostfwd`: eagerly binds configured host TCP listeners in
//     `Create()` (preserving bound ephemeral ports across warm reboots) and
//     actively opens lwIP TCP connections (`tcp_connect`) to the guest on accept.
//
// CONCURRENCY & LIFETIME INVARIANTS:
// 1. 100% of `lwIP` calls, timers, and host socket I/O execute exclusively on
//    the single `IoEventLoop` thread (or synchronously when `IoEventLoop` is
//    stopped). `SendFrame()` from CPU hart threads only pushes onto `tx_mu_`
//    and posts a drain task via `IoEventLoop::Post()`.
// 2. `Reset()` tears down all active guest TCP/UDP NAT flows and pending TX
//    frames while keeping eagerly bound `hostfwd` listening sockets open. It
//    MUST ONLY be called while `IoEventLoop` is stopped (during warm reboot).
// 3. Because `lwIP` owns process-global state (`netif_list`, `tcp_active_pcbs`),
//    at most one `UserNetBackend` instance may exist per process at a time.
//
// HEADER HYGIENE: keeps all `<lwip/*.h>` and POSIX socket headers strictly
// private to `user_net_backend.cpp`.
// =============================================================================

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "core/status.hpp"
#include "devices/net_backend.hpp"
#include "machine/io_event_loop.hpp"
#include "net/dhcp_server.hpp"
#include "net/net_config.hpp"
#include "net/udp_nat.hpp"

namespace prism {

// Rootless cross-platform `lwIP`-backed `NetBackend` with NAT and TCP `hostfwd`.
class UserNetBackend final : public NetBackend {
 public:
  static constexpr size_t kMaxTcpConns = 256U;
  static constexpr size_t kMaxPendingTxFrames = 256U;

  // Creates a `UserNetBackend`, initializes `lwIP`, and eagerly binds all
  // configured `hostfwd` listening sockets (returning an error immediately on
  // invalid config, port conflicts, or a second concurrent instance).
  static Result<std::unique_ptr<UserNetBackend>> Create(const UserNetConfig& cfg);

  ~UserNetBackend() override;

  UserNetBackend(const UserNetBackend&) = delete;
  UserNetBackend& operator=(const UserNetBackend&) = delete;

  // Attaches `hostfwd` listeners, UDP NAT, and the 50 ms `lwIP` timer to `io_loop`.
  void AttachToEventLoop(IoEventLoop& io_loop);

  // Detaches all watches and timers from `io_loop` (keeping bound `hostfwd`
  // listening sockets open for seamless re-attach after warm reboot).
  void DetachFromEventLoop();

  // Returns the actual bound host TCP ports for each configured `hostfwd` rule
  // in configuration order (useful when `host_port == 0` requests ephemeral ports).
  std::vector<uint16_t> BoundHostFwdPorts() const;

  void SetRxCallback(RxFrameCallback cb) override;
  void SendFrame(std::span<const uint8_t> frame) override;
  void Reset() override;

 private:
  struct LwipCallbacks;
  struct LwipState;
  struct HostFwdListener;
  struct TcpProxyConn;

  explicit UserNetBackend(const UserNetConfig& cfg);

  Status BindHostFwdListeners();
  void DrainPendingTxFrames();
  void ProcessGuestFrame(std::span<const uint8_t> frame);
  void HandleArpFrame(std::span<const uint8_t> arp_payload, const std::array<uint8_t, 6>& src_mac);
  void HandleIpv4Frame(std::span<const uint8_t> ip_bytes, const std::array<uint8_t, 6>& src_mac);
  void HandleIcmpEcho(std::span<const uint8_t> ip_bytes, size_t ihl, uint32_t src_ip,
                      uint32_t dst_ip, const std::array<uint8_t, 6>& src_mac);
  void EmitRxFrame(std::span<const uint8_t> frame);

  // TCP proxy helpers (called strictly on the `IoEventLoop` thread).
  void OnHostFwdAccept(size_t listener_idx);
  void OnHostTcpEvent(uint64_t conn_id, PollEvents revents);
  void UpdateHostWatch(TcpProxyConn& conn);
  bool PumpGuestToHost(TcpProxyConn& conn);
  bool PumpHostToGuest(TcpProxyConn& conn);
  void TryCloseIfBothEof(TcpProxyConn& conn, bool& aborted_pcb_out);
  void DestroyTcpConn(uint64_t conn_id, bool abort_pcb);
  void CloseAllTcpConns();
  TcpProxyConn* FindTcpConn(uint64_t conn_id) noexcept;

  UserNetConfig cfg_;
  std::array<uint8_t, 6> guest_mac_{};
  DhcpServer dhcp_;
  UdpNatProxy udp_nat_;
  std::unique_ptr<LwipState> lwip_;

  std::mutex rx_cb_mu_;
  RxFrameCallback rx_cb_;

  std::mutex tx_mu_;
  std::vector<std::vector<uint8_t>> pending_tx_frames_;
  bool tx_drain_scheduled_ = false;

  IoEventLoop* io_loop_ = nullptr;
  TimerId lwip_timer_id_ = kInvalidTimerId;
  uint64_t next_conn_id_ = 1ULL;
  uint16_t next_icmp_ip_id_ = 1U;

  std::vector<std::unique_ptr<HostFwdListener>> hostfwd_listeners_;
  std::vector<std::unique_ptr<TcpProxyConn>> tcp_conns_;
};

}  // namespace prism
