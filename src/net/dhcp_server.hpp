#pragma once

// =============================================================================
// net/dhcp_server.hpp — Minimal RFC 2131 DHCPv4 Server for Virtual Subnet
// =============================================================================
//
// Answers guest `DHCPDISCOVER` -> `DHCPOFFER` and `DHCPREQUEST` -> `DHCPACK`
// packets on UDP port 67 -> 68, handing out the deterministic QEMU-style
// `10.0.2.15/24` lease with gateway `10.0.2.2` and virtual DNS `10.0.2.3`.
// =============================================================================

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "net/net_config.hpp"

namespace prism {

// Stateless minimal DHCPv4 responder for the single guest VM on `10.0.2.0/24`.
class DhcpServer {
 public:
  static constexpr uint16_t kServerPort = 67U;
  static constexpr uint16_t kClientPort = 68U;
  static constexpr uint32_t kDefaultLeaseSec = 86400U;

  explicit DhcpServer(const UserNetConfig& cfg) noexcept;

  // Processes a raw BOOTP/DHCP UDP payload received from `client_mac`.
  // Returns a complete Ethernet + IPv4 + UDP reply frame for `DISCOVER` or
  // `REQUEST`, or `std::nullopt` for unrecognized/malformed packets.
  std::optional<std::vector<uint8_t>> HandlePacket(std::span<const uint8_t> dhcp_payload,
                                                   const std::array<uint8_t, 6>& client_mac) const;

 private:
  std::array<uint8_t, 6> gateway_mac_{};
  uint32_t guest_ip_ = 0U;
  uint32_t gateway_ip_ = 0U;
  uint32_t dns_ip_ = 0U;
  uint32_t netmask_ = 0U;
};

}  // namespace prism
