// =============================================================================
// net/udp_nat.cpp — Non-Blocking Host UDP NAT & Virtual DNS Forwarder
// =============================================================================

#include "net/udp_nat.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "net/net_packets.hpp"

namespace prism {
namespace {

constexpr size_t kMaxUdpPayloadLen = 1472U;

bool SetNonBlockingCloexec(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
    return false;
  }

  const int fd_flags = ::fcntl(fd, F_GETFD, 0);
  if (fd_flags < 0 || ::fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC) != 0) {
    return false;
  }

  return true;
}

}  // namespace

UdpNatProxy::UdpNatProxy(const UserNetConfig& cfg, EmitFrameCallback emit_frame)
    : cfg_(cfg),
      upstream_dns_ip_(cfg.dns_upstream_ip != 0U ? cfg.dns_upstream_ip : ResolveHostDnsServer()),
      upstream_dns_port_(cfg.dns_upstream_port != 0U ? cfg.dns_upstream_port : 53U),
      emit_frame_(std::move(emit_frame)) {}

UdpNatProxy::~UdpNatProxy() {
  Clear();
}

void UdpNatProxy::CloseFlow(Flow& flow) noexcept {
  if (io_loop_ != nullptr && flow.watch_id != kInvalidWatchId) {
    io_loop_->RemoveFd(flow.watch_id);
    flow.watch_id = kInvalidWatchId;
  }

  if (flow.fd >= 0) {
    ::close(flow.fd);
    flow.fd = -1;
  }
}

void UdpNatProxy::Clear() {
  for (auto& flow : flows_) {
    if (flow != nullptr) {
      CloseFlow(*flow);
    }
  }
  flows_.clear();
}

UdpNatProxy::Flow* UdpNatProxy::FindOrCreateFlow(const std::array<uint8_t, 6>& guest_mac,
                                                 uint16_t guest_port, uint32_t orig_dst_ip,
                                                 uint16_t orig_dst_port,
                                                 std::chrono::steady_clock::time_point now) {
  for (auto& flow : flows_) {
    if (flow->guest_port == guest_port && flow->orig_dst_ip == orig_dst_ip &&
        flow->orig_dst_port == orig_dst_port) {
      flow->guest_mac = guest_mac;
      flow->last_active = now;
      return flow.get();
    }
  }

  if (io_loop_ == nullptr) {
    return nullptr;
  }

  // Enforce bounded host socket count via oldest-activity eviction.
  if (flows_.size() >= kMaxFlows) {
    auto oldest =
        std::min_element(flows_.begin(), flows_.end(),
                         [](const std::unique_ptr<Flow>& a, const std::unique_ptr<Flow>& b) {
                           return a->last_active < b->last_active;
                         });
    if (oldest != flows_.end()) {
      CloseFlow(**oldest);
      flows_.erase(oldest);
    }
  }

  const int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
  if (fd < 0) {
    return nullptr;
  }

  if (!SetNonBlockingCloexec(fd)) {
    ::close(fd);
    return nullptr;
  }

  // Map virtual gateway (`10.0.2.2`) to host loopback and virtual DNS
  // (`10.0.2.3:53`) to the resolved upstream DNS resolver.
  uint32_t host_dst_ip = orig_dst_ip;
  uint16_t host_dst_port = orig_dst_port;
  if (orig_dst_ip == cfg_.dns_ip && orig_dst_port == 53U) {
    host_dst_ip = upstream_dns_ip_;
    host_dst_port = upstream_dns_port_;
  } else if (orig_dst_ip == cfg_.gateway_ip) {
    host_dst_ip = MakeIpv4(127, 0, 0, 1);
  }

  auto flow = std::make_unique<Flow>();
  flow->id = next_flow_id_++;
  flow->guest_mac = guest_mac;
  flow->guest_port = guest_port;
  flow->orig_dst_ip = orig_dst_ip;
  flow->orig_dst_port = orig_dst_port;
  flow->host_dst_ip = host_dst_ip;
  flow->host_dst_port = host_dst_port;
  flow->fd = fd;
  flow->last_active = now;

  const uint64_t flow_id = flow->id;
  flow->watch_id = io_loop_->AddFd(
      fd, PollEvents::kRead,
      [this, flow_id](int /*fd*/, PollEvents /*revents*/) { OnHostReadable(flow_id); });
  if (flow->watch_id == kInvalidWatchId) {
    ::close(fd);
    return nullptr;
  }

  Flow* raw = flow.get();
  flows_.push_back(std::move(flow));
  return raw;
}

void UdpNatProxy::HandleGuestDatagram(const std::array<uint8_t, 6>& guest_mac, uint16_t guest_port,
                                      uint32_t orig_dst_ip, uint16_t orig_dst_port,
                                      std::span<const uint8_t> payload) {
  if (payload.size() > kMaxUdpPayloadLen) {
    return;
  }

  const auto now = std::chrono::steady_clock::now();
  Flow* flow = FindOrCreateFlow(guest_mac, guest_port, orig_dst_ip, orig_dst_port, now);
  if (flow == nullptr) {
    return;
  }

  struct sockaddr_in dst{};
  dst.sin_family = AF_INET;
  dst.sin_addr.s_addr = htonl(flow->host_dst_ip);
  dst.sin_port = htons(flow->host_dst_port);

  (void)::sendto(flow->fd, payload.data(), payload.size(), 0,
                 reinterpret_cast<const struct sockaddr*>(&dst), sizeof(dst));
}

void UdpNatProxy::OnHostReadable(uint64_t flow_id) {
  Flow* flow = nullptr;
  for (auto& candidate : flows_) {
    if (candidate->id == flow_id) {
      flow = candidate.get();
      break;
    }
  }
  if (flow == nullptr || flow->fd < 0) {
    return;
  }

  std::array<uint8_t, kMaxUdpPayloadLen> buf{};
  for (;;) {
    const ssize_t n = ::recvfrom(flow->fd, buf.data(), buf.size(), 0, nullptr, nullptr);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }

    flow->last_active = std::chrono::steady_clock::now();
    if (emit_frame_) {
      const auto frame = net::BuildIpv4UdpFrame(
          flow->guest_mac, cfg_.gateway_mac, flow->orig_dst_ip, flow->orig_dst_port, cfg_.guest_ip,
          flow->guest_port, std::span<const uint8_t>(buf.data(), static_cast<size_t>(n)),
          next_ip_id_++);
      emit_frame_(frame);
    }
  }
}

void UdpNatProxy::SweepIdle(std::chrono::steady_clock::time_point now) {
  auto it = flows_.begin();
  while (it != flows_.end()) {
    if ((now - (*it)->last_active) >= kIdleTimeout) {
      CloseFlow(**it);
      it = flows_.erase(it);
    } else {
      ++it;
    }
  }
}

}  // namespace prism
