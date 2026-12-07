#pragma once

// =============================================================================
// net/net_packets.hpp — Portable Wire-Format Ethernet/ARP/IPv4/UDP/ICMP Helpers
// =============================================================================
//
// Provides strict-aliasing-safe, alignment-safe big-endian readers/writers,
// RFC 1071 checksum calculation, and compact Ethernet / ARP / IPv4+UDP frame
// builders shared by `DhcpServer`, `UdpNatProxy`, and `UserNetBackend`.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace prism::net {

inline constexpr size_t kEthHeaderLen = 14U;
inline constexpr size_t kArpPacketLen = 28U;
inline constexpr size_t kIpv4MinHeaderLen = 20U;
inline constexpr size_t kUdpHeaderLen = 8U;
inline constexpr size_t kIcmpHeaderLen = 8U;

inline constexpr uint16_t kEtherTypeIpv4 = 0x0800U;
inline constexpr uint16_t kEtherTypeArp = 0x0806U;

inline constexpr uint8_t kIpProtoIcmp = 1U;
inline constexpr uint8_t kIpProtoTcp = 6U;
inline constexpr uint8_t kIpProtoUdp = 17U;

inline constexpr std::array<uint8_t, 6> kBroadcastMac = {0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU};

inline uint16_t ReadBe16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | static_cast<uint16_t>(p[1]));
}

inline uint32_t ReadBe32(const uint8_t* p) noexcept {
  return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

inline void WriteBe16(uint8_t* p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>((v >> 8) & 0xFFU);
  p[1] = static_cast<uint8_t>(v & 0xFFU);
}

inline void WriteBe32(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>((v >> 24) & 0xFFU);
  p[1] = static_cast<uint8_t>((v >> 16) & 0xFFU);
  p[2] = static_cast<uint8_t>((v >> 8) & 0xFFU);
  p[3] = static_cast<uint8_t>(v & 0xFFU);
}

// Accumulates 16-bit big-endian words into a 32-bit RFC 1071 partial sum.
inline uint32_t SumInetWords(std::span<const uint8_t> data, uint32_t sum = 0U) noexcept {
  size_t i = 0U;
  while (i + 1U < data.size()) {
    sum += ReadBe16(data.data() + i);
    i += 2U;
  }
  if (i < data.size()) {
    sum += static_cast<uint32_t>(data[i]) << 8;
  }
  return sum;
}

inline uint16_t FoldInetChecksum(uint32_t sum) noexcept {
  while ((sum >> 16) != 0U) {
    sum = (sum & 0xFFFFU) + (sum >> 16);
  }
  return static_cast<uint16_t>(~sum & 0xFFFFU);
}

inline uint16_t ComputeInetChecksum(std::span<const uint8_t> data) noexcept {
  return FoldInetChecksum(SumInetWords(data));
}

// Computes the IPv4 UDP checksum including the 12-byte pseudo-header.
inline uint16_t ComputeUdpChecksum(uint32_t src_ip, uint32_t dst_ip,
                                   std::span<const uint8_t> udp_segment) noexcept {
  uint32_t sum = 0U;
  sum += (src_ip >> 16) & 0xFFFFU;
  sum += src_ip & 0xFFFFU;
  sum += (dst_ip >> 16) & 0xFFFFU;
  sum += dst_ip & 0xFFFFU;
  sum += static_cast<uint32_t>(kIpProtoUdp);
  sum += static_cast<uint32_t>(udp_segment.size());
  sum = SumInetWords(udp_segment, sum);

  const uint16_t csum = FoldInetChecksum(sum);
  return (csum == 0U) ? 0xFFFFU : csum;
}

// Wraps an L3 payload inside a 14-byte Ethernet II header.
inline std::vector<uint8_t> BuildEthernetFrame(const std::array<uint8_t, 6>& dst_mac,
                                               const std::array<uint8_t, 6>& src_mac,
                                               uint16_t ethertype,
                                               std::span<const uint8_t> payload) {
  std::vector<uint8_t> frame(kEthHeaderLen + payload.size());
  std::memcpy(frame.data(), dst_mac.data(), 6U);
  std::memcpy(frame.data() + 6U, src_mac.data(), 6U);
  WriteBe16(frame.data() + 12U, ethertype);
  if (!payload.empty()) {
    std::memcpy(frame.data() + kEthHeaderLen, payload.data(), payload.size());
  }
  return frame;
}

// Builds a complete Ethernet + IPv4 + UDP frame with valid IPv4 & UDP checksums.
inline std::vector<uint8_t> BuildIpv4UdpFrame(const std::array<uint8_t, 6>& dst_mac,
                                              const std::array<uint8_t, 6>& src_mac,
                                              uint32_t src_ip, uint16_t src_port, uint32_t dst_ip,
                                              uint16_t dst_port, std::span<const uint8_t> payload,
                                              uint16_t ip_id = 0U) {
  const size_t udp_len = kUdpHeaderLen + payload.size();
  const size_t ip_len = kIpv4MinHeaderLen + udp_len;
  std::vector<uint8_t> frame(kEthHeaderLen + ip_len, 0U);

  // 1. Ethernet II header.
  std::memcpy(frame.data(), dst_mac.data(), 6U);
  std::memcpy(frame.data() + 6U, src_mac.data(), 6U);
  WriteBe16(frame.data() + 12U, kEtherTypeIpv4);

  // 2. IPv4 header (IHL = 5, 20 bytes).
  uint8_t* const ip = frame.data() + kEthHeaderLen;
  ip[0] = 0x45U;
  ip[1] = 0x00U;
  WriteBe16(ip + 2U, static_cast<uint16_t>(ip_len));
  WriteBe16(ip + 4U, ip_id);
  WriteBe16(ip + 6U, 0x4000U);  // Don't Fragment.
  ip[8] = 64U;                  // TTL.
  ip[9] = kIpProtoUdp;
  WriteBe32(ip + 12U, src_ip);
  WriteBe32(ip + 16U, dst_ip);
  WriteBe16(ip + 10U, ComputeInetChecksum(std::span<const uint8_t>(ip, kIpv4MinHeaderLen)));

  // 3. UDP header + payload.
  uint8_t* const udp = ip + kIpv4MinHeaderLen;
  WriteBe16(udp + 0U, src_port);
  WriteBe16(udp + 2U, dst_port);
  WriteBe16(udp + 4U, static_cast<uint16_t>(udp_len));
  if (!payload.empty()) {
    std::memcpy(udp + kUdpHeaderLen, payload.data(), payload.size());
  }
  WriteBe16(udp + 6U, ComputeUdpChecksum(src_ip, dst_ip, std::span<const uint8_t>(udp, udp_len)));

  return frame;
}

// Builds a complete Ethernet + IPv4 ARP Reply (`opcode = 2`).
inline std::vector<uint8_t> BuildArpReplyFrame(const std::array<uint8_t, 6>& dst_mac,
                                               const std::array<uint8_t, 6>& sender_mac,
                                               uint32_t sender_ip,
                                               const std::array<uint8_t, 6>& target_mac,
                                               uint32_t target_ip) {
  std::array<uint8_t, kArpPacketLen> arp{};
  WriteBe16(arp.data() + 0U, 1U);              // HTYPE = Ethernet.
  WriteBe16(arp.data() + 2U, kEtherTypeIpv4);  // PTYPE = IPv4.
  arp[4] = 6U;                                 // HLEN.
  arp[5] = 4U;                                 // PLEN.
  WriteBe16(arp.data() + 6U, 2U);              // OPER = Reply.
  std::memcpy(arp.data() + 8U, sender_mac.data(), 6U);
  WriteBe32(arp.data() + 14U, sender_ip);
  std::memcpy(arp.data() + 18U, target_mac.data(), 6U);
  WriteBe32(arp.data() + 24U, target_ip);

  return BuildEthernetFrame(dst_mac, sender_mac, kEtherTypeArp, arp);
}

}  // namespace prism::net
