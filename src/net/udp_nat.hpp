#pragma once

// =============================================================================
// net/udp_nat.hpp — Non-Blocking Host UDP NAT & Virtual DNS Forwarder
// =============================================================================
//
// Translates guest IPv4 UDP datagrams (`10.0.2.15:guest_port -> dst_ip:dst_port`)
// onto non-blocking host POSIX `AF_INET` `SOCK_DGRAM` sockets watched by
// `IoEventLoop`:
//   - Virtual DNS (`10.0.2.3:53`) rewrites to the resolved host upstream DNS
//     server (from `/etc/resolv.conf`, or a test-configured loopback endpoint).
//   - Gateway alias (`10.0.2.2:<port>`) rewrites to host `127.0.0.1:<port>`.
//   - All other external IPv4 destinations forward directly to `dst_ip:dst_port`.
//   - Host replies are re-encapsulated with the original `(orig_dst_ip, orig_dst_port)`
//     source so the guest sees seamless NAT replies.
//
// THREADING INVARIANT:
//   All methods MUST be called exclusively on the owning `IoEventLoop` thread
//   (or while `IoEventLoop` is stopped).
// =============================================================================

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "machine/io_event_loop.hpp"
#include "net/net_config.hpp"

namespace prism {

// Non-blocking UDP NAT and virtual DNS forwarder driven by `IoEventLoop`.
class UdpNatProxy {
 public:
  using EmitFrameCallback = std::function<void(std::span<const uint8_t> eth_frame)>;

  static constexpr size_t kMaxFlows = 256U;
  static constexpr std::chrono::seconds kIdleTimeout{60};

  UdpNatProxy(const UserNetConfig& cfg, EmitFrameCallback emit_frame);
  ~UdpNatProxy();

  UdpNatProxy(const UdpNatProxy&) = delete;
  UdpNatProxy& operator=(const UdpNatProxy&) = delete;

  // Binds to `io_loop` for host `SOCK_DGRAM` readiness callbacks.
  void Attach(IoEventLoop& io_loop) noexcept { io_loop_ = &io_loop; }

  // Removes all socket watches, closes all host UDP sockets, and clears flows.
  void Clear();

  // Forwards one outbound guest UDP datagram from `guest_mac` / `guest_port`
  // addressed to `orig_dst_ip:orig_dst_port`.
  void HandleGuestDatagram(const std::array<uint8_t, 6>& guest_mac, uint16_t guest_port,
                           uint32_t orig_dst_ip, uint16_t orig_dst_port,
                           std::span<const uint8_t> payload);

  // Evicts flows idle longer than `kIdleTimeout`.
  void SweepIdle(std::chrono::steady_clock::time_point now);

  size_t ActiveFlowCount() const noexcept { return flows_.size(); }

 private:
  struct Flow {
    uint64_t id = 0ULL;
    std::array<uint8_t, 6> guest_mac{};
    uint16_t guest_port = 0U;
    uint32_t orig_dst_ip = 0U;
    uint16_t orig_dst_port = 0U;
    uint32_t host_dst_ip = 0U;
    uint16_t host_dst_port = 0U;
    int fd = -1;
    WatchId watch_id = kInvalidWatchId;
    std::chrono::steady_clock::time_point last_active{};
  };

  Flow* FindOrCreateFlow(const std::array<uint8_t, 6>& guest_mac, uint16_t guest_port,
                         uint32_t orig_dst_ip, uint16_t orig_dst_port,
                         std::chrono::steady_clock::time_point now);
  void OnHostReadable(uint64_t flow_id);
  void CloseFlow(Flow& flow) noexcept;

  UserNetConfig cfg_;
  uint32_t upstream_dns_ip_ = 0U;
  uint16_t upstream_dns_port_ = 53U;
  EmitFrameCallback emit_frame_;
  IoEventLoop* io_loop_ = nullptr;
  uint64_t next_flow_id_ = 1ULL;
  uint16_t next_ip_id_ = 1U;
  std::vector<std::unique_ptr<Flow>> flows_;
};

}  // namespace prism
