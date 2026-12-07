// =============================================================================
// net/dhcp_server.cpp — Minimal RFC 2131 DHCPv4 Server Implementation
// =============================================================================

#include "net/dhcp_server.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

#include "net/net_packets.hpp"

namespace prism {
namespace {

constexpr size_t kBootpFixedHeaderLen = 236U;
constexpr uint32_t kDhcpMagicCookie = 0x63825363U;
constexpr uint16_t kBootpFlagBroadcast = 0x8000U;

constexpr uint8_t kDhcpDiscover = 1U;
constexpr uint8_t kDhcpOffer = 2U;
constexpr uint8_t kDhcpRequest = 3U;
constexpr uint8_t kDhcpAck = 5U;

constexpr uint8_t kOptSubnetMask = 1U;
constexpr uint8_t kOptRouter = 3U;
constexpr uint8_t kOptDnsServer = 6U;
constexpr uint8_t kOptLeaseTime = 51U;
constexpr uint8_t kOptMessageType = 53U;
constexpr uint8_t kOptServerId = 54U;
constexpr uint8_t kOptEnd = 255U;

void AppendOptionU8(std::vector<uint8_t>& out, uint8_t code, uint8_t value) {
  out.push_back(code);
  out.push_back(1U);
  out.push_back(value);
}

void AppendOptionBe32(std::vector<uint8_t>& out, uint8_t code, uint32_t value) {
  out.push_back(code);
  out.push_back(4U);
  const size_t pos = out.size();
  out.resize(pos + 4U);
  net::WriteBe32(out.data() + pos, value);
}

}  // namespace

DhcpServer::DhcpServer(const UserNetConfig& cfg) noexcept
    : gateway_mac_(cfg.gateway_mac),
      guest_ip_(cfg.guest_ip),
      gateway_ip_(cfg.gateway_ip),
      dns_ip_(cfg.dns_ip),
      netmask_(cfg.netmask) {}

std::optional<std::vector<uint8_t>> DhcpServer::HandlePacket(
    std::span<const uint8_t> dhcp_payload, const std::array<uint8_t, 6>& client_mac) const {
  if (dhcp_payload.size() < kBootpFixedHeaderLen + 4U) {
    return std::nullopt;
  }

  // Must be BOOTREQUEST (`op == 1`) with Ethernet hardware type (`htype == 1`, `hlen == 6`).
  if (dhcp_payload[0] != 1U || dhcp_payload[1] != 1U || dhcp_payload[2] != 6U) {
    return std::nullopt;
  }

  if (net::ReadBe32(dhcp_payload.data() + kBootpFixedHeaderLen) != kDhcpMagicCookie) {
    return std::nullopt;
  }

  // Scan TLV DHCP options for option 53 (Message Type).
  uint8_t msg_type = 0U;
  size_t off = kBootpFixedHeaderLen + 4U;
  while (off < dhcp_payload.size()) {
    const uint8_t opt = dhcp_payload[off++];
    if (opt == 0U) {
      continue;  // Pad option.
    }
    if (opt == kOptEnd) {
      break;
    }
    if (off >= dhcp_payload.size()) {
      break;
    }

    const uint8_t len = dhcp_payload[off++];
    if (off + len > dhcp_payload.size()) {
      break;
    }
    if (opt == kOptMessageType && len == 1U) {
      msg_type = dhcp_payload[off];
    }
    off += len;
  }

  uint8_t reply_type = 0U;
  if (msg_type == kDhcpDiscover) {
    reply_type = kDhcpOffer;
  } else if (msg_type == kDhcpRequest) {
    reply_type = kDhcpAck;
  } else {
    return std::nullopt;
  }

  // Build standard BOOTP reply (236 B header + 4 B magic cookie + options, padded >= 300 B).
  std::vector<uint8_t> reply(kBootpFixedHeaderLen + 4U, 0U);
  reply[0] = 2U;  // BOOTREPLY.
  reply[1] = 1U;  // Ethernet.
  reply[2] = 6U;  // MAC length.
  reply[3] = 0U;  // Hops.

  // Copy `xid` (4..7), `flags` (10..11), and `chaddr` (28..43) verbatim.
  std::memcpy(reply.data() + 4U, dhcp_payload.data() + 4U, 4U);
  std::memcpy(reply.data() + 10U, dhcp_payload.data() + 10U, 2U);
  net::WriteBe32(reply.data() + 16U, guest_ip_);    // `yiaddr`
  net::WriteBe32(reply.data() + 20U, gateway_ip_);  // `siaddr`
  std::memcpy(reply.data() + 28U, dhcp_payload.data() + 28U, 16U);
  net::WriteBe32(reply.data() + kBootpFixedHeaderLen, kDhcpMagicCookie);

  AppendOptionU8(reply, kOptMessageType, reply_type);
  AppendOptionBe32(reply, kOptServerId, gateway_ip_);
  AppendOptionBe32(reply, kOptLeaseTime, kDefaultLeaseSec);
  AppendOptionBe32(reply, kOptSubnetMask, netmask_);
  AppendOptionBe32(reply, kOptRouter, gateway_ip_);
  AppendOptionBe32(reply, kOptDnsServer, dns_ip_);
  reply.push_back(kOptEnd);

  // Classic RFC 2131 / BusyBox `udhcpc` compatibility: pad BOOTP payload to >= 300 bytes.
  if (reply.size() < 300U) {
    reply.resize(300U, 0U);
  }

  const uint16_t flags = net::ReadBe16(dhcp_payload.data() + 10U);
  const uint32_t ciaddr = net::ReadBe32(dhcp_payload.data() + 12U);
  const bool broadcast = ((flags & kBootpFlagBroadcast) != 0U) || (ciaddr == 0U);

  const std::array<uint8_t, 6>& dst_mac = broadcast ? net::kBroadcastMac : client_mac;
  const uint32_t dst_ip = broadcast ? 0xFFFF'FFFFU : ciaddr;

  return net::BuildIpv4UdpFrame(dst_mac, gateway_mac_, gateway_ip_, kServerPort, dst_ip,
                                kClientPort, reply);
}

}  // namespace prism
