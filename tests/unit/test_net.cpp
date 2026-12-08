// =============================================================================
// tests/unit/test_net.cpp — Unit Tests for Net Config & `libslirp` UserNetBackend
// =============================================================================

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "io/io_event_loop.hpp"
#include "net/net_config.hpp"
#include "net/user_net_backend.hpp"

namespace {

using prism::FormatIpv4;
using prism::HostFwdRule;
using prism::IoEventLoop;
using prism::MakeIpv4;
using prism::ParseHostFwdRule;
using prism::ParseIpv4;
using prism::ParseNetOption;
using prism::UserNetBackend;
using prism::UserNetConfig;

// -----------------------------------------------------------------------------
// Minimal wire-format packet helpers for L2/ARP/IPv4/UDP/ICMP/TCP unit tests
// -----------------------------------------------------------------------------

constexpr size_t kEthHeaderLen = 14U;
constexpr size_t kArpPacketLen = 28U;
constexpr size_t kIpv4MinHeaderLen = 20U;
constexpr size_t kUdpHeaderLen = 8U;

constexpr uint16_t kEtherTypeIpv4 = 0x0800U;
constexpr uint16_t kEtherTypeArp = 0x0806U;

constexpr uint8_t kIpProtoIcmp = 1U;
constexpr uint8_t kIpProtoTcp = 6U;
constexpr uint8_t kIpProtoUdp = 17U;

constexpr uint16_t kDhcpServerPort = 67U;
constexpr uint16_t kDhcpClientPort = 68U;

constexpr uint8_t kTcpFlagFin = 0x01U;
constexpr uint8_t kTcpFlagSyn = 0x02U;
constexpr uint8_t kTcpFlagRst = 0x04U;
constexpr uint8_t kTcpFlagPsh = 0x08U;
constexpr uint8_t kTcpFlagAck = 0x10U;

constexpr std::array<uint8_t, 6> kBroadcastMac = {0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU};

uint16_t ReadBe16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | static_cast<uint16_t>(p[1]));
}

uint32_t ReadBe32(const uint8_t* p) noexcept {
  return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

void WriteBe16(uint8_t* p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>((v >> 8) & 0xFFU);
  p[1] = static_cast<uint8_t>(v & 0xFFU);
}

void WriteBe32(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>((v >> 24) & 0xFFU);
  p[1] = static_cast<uint8_t>((v >> 16) & 0xFFU);
  p[2] = static_cast<uint8_t>((v >> 8) & 0xFFU);
  p[3] = static_cast<uint8_t>(v & 0xFFU);
}

uint32_t SumInetWords(std::span<const uint8_t> data, uint32_t sum = 0U) noexcept {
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

uint16_t FoldInetChecksum(uint32_t sum) noexcept {
  while ((sum >> 16) != 0U) {
    sum = (sum & 0xFFFFU) + (sum >> 16);
  }
  return static_cast<uint16_t>(~sum & 0xFFFFU);
}

uint16_t ComputeInetChecksum(std::span<const uint8_t> data) noexcept {
  return FoldInetChecksum(SumInetWords(data));
}

uint16_t ComputeUdpChecksum(uint32_t src_ip, uint32_t dst_ip,
                            std::span<const uint8_t> udp_seg) noexcept {
  uint32_t sum = 0U;
  sum += (src_ip >> 16) & 0xFFFFU;
  sum += src_ip & 0xFFFFU;
  sum += (dst_ip >> 16) & 0xFFFFU;
  sum += dst_ip & 0xFFFFU;
  sum += static_cast<uint32_t>(kIpProtoUdp);
  sum += static_cast<uint32_t>(udp_seg.size());
  sum = SumInetWords(udp_seg, sum);
  const uint16_t csum = FoldInetChecksum(sum);
  return (csum == 0U) ? 0xFFFFU : csum;
}

uint16_t ComputeTcpChecksum(uint32_t src_ip, uint32_t dst_ip,
                            std::span<const uint8_t> tcp_seg) noexcept {
  uint32_t sum = 0U;
  sum += (src_ip >> 16) & 0xFFFFU;
  sum += src_ip & 0xFFFFU;
  sum += (dst_ip >> 16) & 0xFFFFU;
  sum += dst_ip & 0xFFFFU;
  sum += static_cast<uint32_t>(kIpProtoTcp);
  sum += static_cast<uint32_t>(tcp_seg.size());
  sum = SumInetWords(tcp_seg, sum);
  return FoldInetChecksum(sum);
}

std::vector<uint8_t> BuildEthernetFrame(const std::array<uint8_t, 6>& dst_mac,
                                        const std::array<uint8_t, 6>& src_mac, uint16_t ethertype,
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

std::vector<uint8_t> BuildArpRequestFrame(const std::array<uint8_t, 6>& sender_mac,
                                          uint32_t sender_ip, uint32_t target_ip) {
  std::array<uint8_t, kArpPacketLen> arp{};
  WriteBe16(arp.data() + 0U, 1U);              // HTYPE = Ethernet.
  WriteBe16(arp.data() + 2U, kEtherTypeIpv4);  // PTYPE = IPv4.
  arp[4] = 6U;
  arp[5] = 4U;
  WriteBe16(arp.data() + 6U, 1U);  // OPER = Request.
  std::memcpy(arp.data() + 8U, sender_mac.data(), 6U);
  WriteBe32(arp.data() + 14U, sender_ip);
  WriteBe32(arp.data() + 24U, target_ip);
  return BuildEthernetFrame(kBroadcastMac, sender_mac, kEtherTypeArp, arp);
}

std::vector<uint8_t> BuildArpReplyFrame(const std::array<uint8_t, 6>& dst_mac,
                                        const std::array<uint8_t, 6>& sender_mac,
                                        uint32_t sender_ip,
                                        const std::array<uint8_t, 6>& target_mac,
                                        uint32_t target_ip) {
  std::array<uint8_t, kArpPacketLen> arp{};
  WriteBe16(arp.data() + 0U, 1U);              // HTYPE = Ethernet.
  WriteBe16(arp.data() + 2U, kEtherTypeIpv4);  // PTYPE = IPv4.
  arp[4] = 6U;
  arp[5] = 4U;
  WriteBe16(arp.data() + 6U, 2U);  // OPER = Reply.
  std::memcpy(arp.data() + 8U, sender_mac.data(), 6U);
  WriteBe32(arp.data() + 14U, sender_ip);
  std::memcpy(arp.data() + 18U, target_mac.data(), 6U);
  WriteBe32(arp.data() + 24U, target_ip);
  return BuildEthernetFrame(dst_mac, sender_mac, kEtherTypeArp, arp);
}

std::vector<uint8_t> BuildIpv4UdpFrame(const std::array<uint8_t, 6>& dst_mac,
                                       const std::array<uint8_t, 6>& src_mac, uint32_t src_ip,
                                       uint16_t src_port, uint32_t dst_ip, uint16_t dst_port,
                                       std::span<const uint8_t> payload) {
  const size_t udp_len = kUdpHeaderLen + payload.size();
  const size_t ip_len = kIpv4MinHeaderLen + udp_len;
  std::vector<uint8_t> frame(kEthHeaderLen + ip_len, 0U);

  std::memcpy(frame.data(), dst_mac.data(), 6U);
  std::memcpy(frame.data() + 6U, src_mac.data(), 6U);
  WriteBe16(frame.data() + 12U, kEtherTypeIpv4);

  uint8_t* const ip = frame.data() + kEthHeaderLen;
  ip[0] = 0x45U;
  WriteBe16(ip + 2U, static_cast<uint16_t>(ip_len));
  WriteBe16(ip + 6U, 0x4000U);
  ip[8] = 64U;
  ip[9] = kIpProtoUdp;
  WriteBe32(ip + 12U, src_ip);
  WriteBe32(ip + 16U, dst_ip);
  WriteBe16(ip + 10U, ComputeInetChecksum(std::span<const uint8_t>(ip, kIpv4MinHeaderLen)));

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

std::vector<uint8_t> BuildGuestTcpFrame(const UserNetConfig& cfg, uint32_t dst_ip,
                                        uint16_t src_port, uint16_t dst_port, uint32_t seq,
                                        uint32_t ack, uint8_t flags,
                                        std::span<const uint8_t> payload = {}) {
  const size_t tcp_len = 20U + payload.size();
  const size_t ip_len = kIpv4MinHeaderLen + tcp_len;
  std::vector<uint8_t> frame(kEthHeaderLen + ip_len, 0U);

  std::memcpy(frame.data(), cfg.gateway_mac.data(), 6U);
  std::memcpy(frame.data() + 6U, cfg.guest_mac.data(), 6U);
  WriteBe16(frame.data() + 12U, kEtherTypeIpv4);

  uint8_t* const ip = frame.data() + kEthHeaderLen;
  ip[0] = 0x45U;
  WriteBe16(ip + 2U, static_cast<uint16_t>(ip_len));
  WriteBe16(ip + 6U, 0x4000U);
  ip[8] = 64U;
  ip[9] = kIpProtoTcp;
  WriteBe32(ip + 12U, cfg.guest_ip);
  WriteBe32(ip + 16U, dst_ip);
  WriteBe16(ip + 10U, ComputeInetChecksum(std::span<const uint8_t>(ip, kIpv4MinHeaderLen)));

  uint8_t* const tcp = ip + kIpv4MinHeaderLen;
  WriteBe16(tcp + 0U, src_port);
  WriteBe16(tcp + 2U, dst_port);
  WriteBe32(tcp + 4U, seq);
  WriteBe32(tcp + 8U, ack);
  tcp[12] = 0x50U;  // Data offset = 5 (20 bytes).
  tcp[13] = flags;
  WriteBe16(tcp + 14U, 65535U);
  if (!payload.empty()) {
    std::memcpy(tcp + 20U, payload.data(), payload.size());
  }
  WriteBe16(tcp + 16U,
            ComputeTcpChecksum(cfg.guest_ip, dst_ip, std::span<const uint8_t>(tcp, tcp_len)));
  return frame;
}

std::vector<uint8_t> MakeDhcpClientPayload(uint32_t xid, const std::array<uint8_t, 6>& mac,
                                           uint8_t msg_type, uint32_t requested_ip = 0U,
                                           uint32_t server_id = 0U) {
  std::vector<uint8_t> pkt(240U, 0U);
  pkt[0] = 1U;                                // BOOTREQUEST.
  pkt[1] = 1U;                                // Ethernet.
  pkt[2] = 6U;                                // HLEN.
  WriteBe32(pkt.data() + 4U, xid);
  WriteBe16(pkt.data() + 10U, 0x8000U);       // Broadcast flag.
  std::memcpy(pkt.data() + 28U, mac.data(), 6U);
  WriteBe32(pkt.data() + 236U, 0x63825363U);  // DHCP magic cookie.

  // Option 53: DHCP Message Type.
  pkt.push_back(53U);
  pkt.push_back(1U);
  pkt.push_back(msg_type);

  if (requested_ip != 0U) {
    // Option 50: Requested IP Address.
    pkt.push_back(50U);
    pkt.push_back(4U);
    const size_t off = pkt.size();
    pkt.resize(off + 4U);
    WriteBe32(pkt.data() + off, requested_ip);
  }

  if (server_id != 0U) {
    // Option 54: Server Identifier.
    pkt.push_back(54U);
    pkt.push_back(4U);
    const size_t off = pkt.size();
    pkt.resize(off + 4U);
    WriteBe32(pkt.data() + off, server_id);
  }

  // Option 55: Parameter Request List (subnet mask, router, DNS).
  pkt.push_back(55U);
  pkt.push_back(3U);
  pkt.push_back(1U);
  pkt.push_back(3U);
  pkt.push_back(6U);

  pkt.push_back(255U);  // End option.
  return pkt;
}

struct ParsedDhcpReply {
  uint32_t xid = 0U;
  uint32_t yiaddr = 0U;
  uint8_t msg_type = 0U;
  uint32_t subnet_mask = 0U;
  uint32_t router = 0U;
  uint32_t dns = 0U;
  uint32_t server_id = 0U;
};

bool TryParseDhcpReplyFrame(std::span<const uint8_t> frame, ParsedDhcpReply& out) {
  if (frame.size() < kEthHeaderLen + kIpv4MinHeaderLen + kUdpHeaderLen + 240U ||
      ReadBe16(frame.data() + 12U) != kEtherTypeIpv4) {
    return false;
  }

  const uint8_t* ip = frame.data() + kEthHeaderLen;
  const size_t ihl = static_cast<size_t>(ip[0] & 0x0FU) * 4U;
  const uint16_t tot_len = ReadBe16(ip + 2U);
  if (ip[9] != kIpProtoUdp || ihl < kIpv4MinHeaderLen || tot_len < ihl + kUdpHeaderLen + 240U ||
      kEthHeaderLen + tot_len > frame.size()) {
    return false;
  }

  const uint8_t* udp = ip + ihl;
  if (ReadBe16(udp + 0U) != kDhcpServerPort || ReadBe16(udp + 2U) != kDhcpClientPort) {
    return false;
  }

  const uint16_t udp_len = ReadBe16(udp + 4U);
  if (udp_len < kUdpHeaderLen + 240U || ihl + udp_len > tot_len) {
    return false;
  }

  const uint8_t* bootp = udp + kUdpHeaderLen;
  const size_t bootp_len = udp_len - kUdpHeaderLen;
  if (bootp[0] != 2U || ReadBe32(bootp + 236U) != 0x63825363U) {
    return false;
  }

  out = ParsedDhcpReply{};
  out.xid = ReadBe32(bootp + 4U);
  out.yiaddr = ReadBe32(bootp + 16U);

  size_t pos = 240U;
  while (pos < bootp_len) {
    const uint8_t opt = bootp[pos++];
    if (opt == 0U) {
      continue;  // Pad option.
    }
    if (opt == 255U) {
      break;  // End option.
    }
    if (pos >= bootp_len) {
      break;
    }
    const uint8_t len = bootp[pos++];
    if (pos + len > bootp_len) {
      break;
    }
    if (opt == 53U && len == 1U) {
      out.msg_type = bootp[pos];
    } else if (opt == 1U && len == 4U) {
      out.subnet_mask = ReadBe32(bootp + pos);
    } else if (opt == 3U && len >= 4U) {
      out.router = ReadBe32(bootp + pos);
    } else if (opt == 6U && len >= 4U) {
      out.dns = ReadBe32(bootp + pos);
    } else if (opt == 54U && len == 4U) {
      out.server_id = ReadBe32(bootp + pos);
    }
    pos += len;
  }

  return true;
}

struct ParsedTcpPacket {
  uint32_t src_ip = 0U;
  uint32_t dst_ip = 0U;
  uint16_t src_port = 0U;
  uint16_t dst_port = 0U;
  uint32_t seq = 0U;
  uint32_t ack = 0U;
  uint8_t flags = 0U;
  std::vector<uint8_t> payload;
};

bool TryParseTcpFrame(std::span<const uint8_t> frame, ParsedTcpPacket& out) {
  if (frame.size() < kEthHeaderLen + 40U || ReadBe16(frame.data() + 12U) != kEtherTypeIpv4) {
    return false;
  }

  const uint8_t* ip = frame.data() + kEthHeaderLen;
  const size_t ihl = static_cast<size_t>(ip[0] & 0x0FU) * 4U;
  const uint16_t tot_len = ReadBe16(ip + 2U);
  if (ip[9] != kIpProtoTcp || ihl < 20U || tot_len < ihl + 20U ||
      kEthHeaderLen + tot_len > frame.size()) {
    return false;
  }

  const uint8_t* tcp = ip + ihl;
  const size_t tcp_hlen = static_cast<size_t>((tcp[12] >> 4) & 0x0FU) * 4U;
  if (tcp_hlen < 20U || ihl + tcp_hlen > tot_len) {
    return false;
  }

  out.src_ip = ReadBe32(ip + 12U);
  out.dst_ip = ReadBe32(ip + 16U);
  out.src_port = ReadBe16(tcp + 0U);
  out.dst_port = ReadBe16(tcp + 2U);
  out.seq = ReadBe32(tcp + 4U);
  out.ack = ReadBe32(tcp + 8U);
  out.flags = tcp[13];
  const size_t payload_len = tot_len - ihl - tcp_hlen;
  out.payload.assign(tcp + tcp_hlen, tcp + tcp_hlen + payload_len);
  return true;
}

bool IsArpRequestForIp(std::span<const uint8_t> frame, uint32_t target_ip,
                       std::array<uint8_t, 6>& sender_mac_out, uint32_t& sender_ip_out) {
  if (frame.size() < kEthHeaderLen + kArpPacketLen ||
      ReadBe16(frame.data() + 12U) != kEtherTypeArp) {
    return false;
  }

  const uint8_t* arp = frame.data() + kEthHeaderLen;
  if (ReadBe16(arp + 0U) != 1U || ReadBe16(arp + 2U) != kEtherTypeIpv4 || arp[4] != 6U ||
      arp[5] != 4U || ReadBe16(arp + 6U) != 1U) {
    return false;
  }

  if (ReadBe32(arp + 24U) != target_ip) {
    return false;
  }

  std::memcpy(sender_mac_out.data(), arp + 8U, 6U);
  sender_ip_out = ReadBe32(arp + 14U);
  return true;
}

std::array<uint8_t, 6> ExpectedSlirpVirtualMac(uint32_t ip) noexcept {
  return {0x52U,
          0x55U,
          static_cast<uint8_t>((ip >> 24) & 0xFFU),
          static_cast<uint8_t>((ip >> 16) & 0xFFU),
          static_cast<uint8_t>((ip >> 8) & 0xFFU),
          static_cast<uint8_t>(ip & 0xFFU)};
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

TEST(NetTest, HostFwdAndNetOptionParser) {
  uint32_t ip = 0U;
  ASSERT_TRUE(ParseIpv4("10.0.2.15", ip));
  EXPECT_EQ(ip, MakeIpv4(10, 0, 2, 15));
  EXPECT_EQ(FormatIpv4(ip), "10.0.2.15");
  EXPECT_FALSE(ParseIpv4("256.0.0.1", ip));
  EXPECT_FALSE(ParseIpv4("10.0.2", ip));

  // Valid QEMU-style `--hostfwd` specs (default bind/guest IP, explicit IPs, ephemeral host port).
  auto r1 = ParseHostFwdRule("tcp::8080-:80");
  ASSERT_TRUE(r1.IsOk()) << r1.GetStatus().Message();
  EXPECT_EQ(r1.Value().bind_addr, "127.0.0.1");
  EXPECT_EQ(r1.Value().host_port, 8080U);
  EXPECT_EQ(r1.Value().guest_ip, "10.0.2.15");
  EXPECT_EQ(r1.Value().guest_port, 80U);

  auto r2 = ParseHostFwdRule("tcp:0.0.0.0:0-10.0.2.20:2222");
  ASSERT_TRUE(r2.IsOk()) << r2.GetStatus().Message();
  EXPECT_EQ(r2.Value().bind_addr, "0.0.0.0");
  EXPECT_EQ(r2.Value().host_port, 0U);
  EXPECT_EQ(r2.Value().guest_ip, "10.0.2.20");
  EXPECT_EQ(r2.Value().guest_port, 2222U);

  // Invalid specs cleanly rejected.
  EXPECT_FALSE(ParseHostFwdRule("udp::8080-:80").IsOk());
  EXPECT_FALSE(ParseHostFwdRule("tcp::8080-:0").IsOk());
  EXPECT_FALSE(ParseHostFwdRule("tcp:badip:8080-:80").IsOk());
  EXPECT_FALSE(ParseHostFwdRule("tcp::8080").IsOk());

  // `--net` combined parser.
  bool enabled = true;
  std::vector<HostFwdRule> rules;
  ASSERT_TRUE(ParseNetOption("none", enabled, rules).IsOk());
  EXPECT_FALSE(enabled);
  EXPECT_TRUE(rules.empty());

  ASSERT_TRUE(
      ParseNetOption("user,hostfwd=tcp::8080-:80,hostfwd=tcp:127.0.0.1:2222-:22", enabled, rules)
          .IsOk());
  EXPECT_TRUE(enabled);
  ASSERT_EQ(rules.size(), 2U);
  EXPECT_EQ(rules[0].host_port, 8080U);
  EXPECT_EQ(rules[1].guest_port, 22U);
  EXPECT_FALSE(ParseNetOption("tap", enabled, rules).IsOk());

  // Upfront `UserNetConfig` validation in `UserNetBackend::Create()`.
  UserNetConfig bad_mask{};
  bad_mask.netmask = 0U;
  EXPECT_FALSE(UserNetBackend::Create(bad_mask).IsOk());

  UserNetConfig bad_subnet{};
  bad_subnet.guest_ip = MakeIpv4(192, 168, 1, 15);
  EXPECT_FALSE(UserNetBackend::Create(bad_subnet).IsOk());

  UserNetConfig bad_rule{};
  bad_rule.hostfwd_rules.push_back(HostFwdRule{
      .protocol = "udp",
      .bind_addr = "127.0.0.1",
      .host_port = 0U,
      .guest_ip = "10.0.2.15",
      .guest_port = 53U,
  });
  EXPECT_FALSE(UserNetBackend::Create(bad_rule).IsOk());
}

TEST(NetTest, UserNetDhcpAssignsGuestLease) {
  auto loop_res = IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk());
  IoEventLoop& loop = *loop_res.Value();

  UserNetConfig cfg{};
  std::deque<std::vector<uint8_t>> rx_queue;

  auto net_res = UserNetBackend::Create(cfg);
  ASSERT_TRUE(net_res.IsOk()) << net_res.GetStatus().Message();
  UserNetBackend& user_net = *net_res.Value();

  user_net.SetRxCallback(
      [&](std::span<const uint8_t> frame) { rx_queue.emplace_back(frame.begin(), frame.end()); });
  user_net.AttachToEventLoop(loop);

  auto pump_until_dhcp = [&](uint32_t expected_xid, ParsedDhcpReply& out) -> bool {
    for (int i = 0; i < 20; ++i) {
      (void)loop.PollOnce(20);
      while (!rx_queue.empty()) {
        ParsedDhcpReply candidate;
        if (TryParseDhcpReplyFrame(rx_queue.front(), candidate) && candidate.xid == expected_xid) {
          out = candidate;
          rx_queue.pop_front();
          return true;
        }
        rx_queue.pop_front();
      }
    }
    return false;
  };

  // 1. DHCPDISCOVER -> DHCPOFFER assigning `10.0.2.15/24`, router `10.0.2.2`, DNS `10.0.2.3`.
  const auto discover_payload =
      MakeDhcpClientPayload(0x11223344U, cfg.guest_mac, /*DHCPDISCOVER=*/1U);
  user_net.SendFrame(BuildIpv4UdpFrame(kBroadcastMac, cfg.guest_mac, 0U, kDhcpClientPort,
                                       0xFFFF'FFFFU, kDhcpServerPort, discover_payload));

  ParsedDhcpReply offer{};
  ASSERT_TRUE(pump_until_dhcp(0x11223344U, offer));
  EXPECT_EQ(offer.msg_type, 2U);  // DHCPOFFER.
  EXPECT_EQ(offer.yiaddr, cfg.guest_ip);
  EXPECT_EQ(offer.subnet_mask, cfg.netmask);
  EXPECT_EQ(offer.router, cfg.gateway_ip);
  EXPECT_EQ(offer.dns, cfg.dns_ip);

  // 2. DHCPREQUEST -> DHCPACK confirming the lease.
  const auto request_payload = MakeDhcpClientPayload(0x55667788U, cfg.guest_mac, /*DHCPREQUEST=*/3U,
                                                     offer.yiaddr, cfg.gateway_ip);
  user_net.SendFrame(BuildIpv4UdpFrame(kBroadcastMac, cfg.guest_mac, 0U, kDhcpClientPort,
                                       0xFFFF'FFFFU, kDhcpServerPort, request_payload));

  ParsedDhcpReply ack{};
  ASSERT_TRUE(pump_until_dhcp(0x55667788U, ack));
  EXPECT_EQ(ack.msg_type, 5U);  // DHCPACK.
  EXPECT_EQ(ack.yiaddr, cfg.guest_ip);
  EXPECT_EQ(ack.subnet_mask, cfg.netmask);
  EXPECT_EQ(ack.router, cfg.gateway_ip);
  EXPECT_EQ(ack.dns, cfg.dns_ip);
}

TEST(NetTest, UserNetUdpNatForwardsLoopbackDatagrams) {
  // Bind a local host UDP echo socket on `127.0.0.1:<ephemeral>`.
  const int echo_fd = ::socket(AF_INET, SOCK_DGRAM, 0);
  ASSERT_GE(echo_fd, 0);

  struct FdGuard {
    int fd = -1;
    ~FdGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
    }
  } echo_guard{echo_fd};

  struct sockaddr_in bind_addr{};
  bind_addr.sin_family = AF_INET;
  bind_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  bind_addr.sin_port = htons(0U);
  ASSERT_EQ(
      ::bind(echo_fd, reinterpret_cast<const struct sockaddr*>(&bind_addr), sizeof(bind_addr)), 0);

  struct timeval tv{};
  tv.tv_sec = 2;
  ASSERT_EQ(::setsockopt(echo_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)), 0);

  socklen_t addr_len = sizeof(bind_addr);
  ASSERT_EQ(::getsockname(echo_fd, reinterpret_cast<struct sockaddr*>(&bind_addr), &addr_len), 0);
  const uint16_t echo_port = ntohs(bind_addr.sin_port);

  auto loop_res = IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk());
  IoEventLoop& loop = *loop_res.Value();

  UserNetConfig cfg{};
  std::deque<std::vector<uint8_t>> rx_queue;

  auto net_res = UserNetBackend::Create(cfg);
  ASSERT_TRUE(net_res.IsOk()) << net_res.GetStatus().Message();
  UserNetBackend& user_net = *net_res.Value();

  user_net.SetRxCallback(
      [&](std::span<const uint8_t> frame) { rx_queue.emplace_back(frame.begin(), frame.end()); });
  user_net.AttachToEventLoop(loop);

  // Guest sends UDP datagram from `10.0.2.15:45001` to virtual gateway `10.0.2.2:<echo_port>`,
  // which `libslirp` aliases to host `127.0.0.1:<echo_port>`.
  const std::array<uint8_t, 9> query = {'h', 'e', 'l', 'l', 'o', '-', 'u', 'd', 'p'};
  user_net.SendFrame(BuildIpv4UdpFrame(cfg.gateway_mac, cfg.guest_mac, cfg.guest_ip, 45001U,
                                       cfg.gateway_ip, echo_port, query));
  (void)loop.PollOnce(20);

  // Host loopback UDP echo server receives the datagram and sends a reply.
  struct sockaddr_in peer{};
  socklen_t peer_len = sizeof(peer);
  std::array<uint8_t, 64> recv_buf{};
  const ssize_t n = ::recvfrom(echo_fd, recv_buf.data(), recv_buf.size(), 0,
                               reinterpret_cast<struct sockaddr*>(&peer), &peer_len);
  ASSERT_EQ(n, static_cast<ssize_t>(query.size()));
  EXPECT_EQ(std::memcmp(recv_buf.data(), query.data(), query.size()), 0);

  const std::array<uint8_t, 8> reply_data = {'e', 'c', 'h', 'o', '-', 'u', 'd', 'p'};
  ASSERT_EQ(::sendto(echo_fd, reply_data.data(), reply_data.size(), 0,
                     reinterpret_cast<const struct sockaddr*>(&peer), peer_len),
            static_cast<ssize_t>(reply_data.size()));

  // Poll `IoEventLoop` and verify the reply returns as `10.0.2.2:<echo_port>` -> `10.0.2.15:45001`.
  bool got_reply = false;
  for (int i = 0; i < 30 && !got_reply; ++i) {
    (void)loop.PollOnce(20);
    while (!rx_queue.empty()) {
      const auto frame = std::move(rx_queue.front());
      rx_queue.pop_front();

      // Answer any ARP Who-Has for `10.0.2.15` in case slirp had not cached it yet.
      std::array<uint8_t, 6> requester_mac{};
      uint32_t requester_ip = 0U;
      if (IsArpRequestForIp(frame, cfg.guest_ip, requester_mac, requester_ip)) {
        user_net.SendFrame(BuildArpReplyFrame(requester_mac, cfg.guest_mac, cfg.guest_ip,
                                              requester_mac, requester_ip));
        continue;
      }

      if (frame.size() < kEthHeaderLen + kIpv4MinHeaderLen + kUdpHeaderLen + reply_data.size() ||
          ReadBe16(frame.data() + 12U) != kEtherTypeIpv4) {
        continue;
      }

      const uint8_t* ip = frame.data() + kEthHeaderLen;
      const size_t ihl = static_cast<size_t>(ip[0] & 0x0FU) * 4U;
      if (ip[9] != kIpProtoUdp || ihl < kIpv4MinHeaderLen) {
        continue;
      }

      const uint8_t* udp = ip + ihl;
      if (ReadBe32(ip + 12U) == cfg.gateway_ip && ReadBe32(ip + 16U) == cfg.guest_ip &&
          ReadBe16(udp + 0U) == echo_port && ReadBe16(udp + 2U) == 45001U) {
        EXPECT_EQ(ComputeInetChecksum(std::span<const uint8_t>(ip, ihl)), 0U);
        ASSERT_GE(ReadBe16(udp + 4U), kUdpHeaderLen + reply_data.size());
        EXPECT_EQ(std::memcmp(udp + kUdpHeaderLen, reply_data.data(), reply_data.size()), 0);
        got_reply = true;
      }
    }
  }

  EXPECT_TRUE(got_reply);
}

TEST(NetTest, UserNetArpIcmpTcpOutboundBackpressureHostFwdAndReset) {
  auto loop_res = IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk());
  IoEventLoop& loop = *loop_res.Value();

  // Configure `UserNetBackend` with one ephemeral `hostfwd` listener (`port 0 -> guest :9000`).
  UserNetConfig cfg{};
  cfg.hostfwd_rules.push_back(HostFwdRule{
      .protocol = "tcp",
      .bind_addr = "127.0.0.1",
      .host_port = 0U,
      .guest_ip = "10.0.2.15",
      .guest_port = 9000U,
  });

  // Declare `rx_queue` before `net_res` so it outlives `UserNetBackend`.
  std::deque<std::vector<uint8_t>> rx_queue;
  auto net_res = UserNetBackend::Create(cfg);
  ASSERT_TRUE(net_res.IsOk()) << net_res.GetStatus().Message();
  UserNetBackend& user_net = *net_res.Value();

  const auto bound_ports = user_net.BoundHostFwdPorts();
  ASSERT_EQ(bound_ports.size(), 1U);
  const uint16_t hostfwd_port = bound_ports[0];
  ASSERT_NE(hostfwd_port, 0U);

  user_net.SetRxCallback(
      [&](std::span<const uint8_t> frame) { rx_queue.emplace_back(frame.begin(), frame.end()); });
  user_net.AttachToEventLoop(loop);

  auto pump = [&](int timeout_ms = 20) { (void)loop.PollOnce(timeout_ms); };

  // 1. ARP request for `10.0.2.2` (gateway) and `10.0.2.3` (DNS) -> replies with
  // `libslirp`'s per-virtual-IP MAC (`52:55:<ip>`).
  for (uint32_t target_ip : {cfg.gateway_ip, cfg.dns_ip}) {
    user_net.SendFrame(BuildArpRequestFrame(cfg.guest_mac, cfg.guest_ip, target_ip));
    pump(20);
    ASSERT_EQ(rx_queue.size(), 1U);
    const auto reply = std::move(rx_queue.front());
    rx_queue.pop_front();
    ASSERT_GE(reply.size(), kEthHeaderLen + kArpPacketLen);
    EXPECT_EQ(ReadBe16(reply.data() + 12U), kEtherTypeArp);
    EXPECT_EQ(ReadBe16(reply.data() + 20U), 2U);  // ARP Reply.
    const auto expected_mac = ExpectedSlirpVirtualMac(target_ip);
    EXPECT_EQ(std::memcmp(reply.data() + 22U, expected_mac.data(), 6U), 0);
    EXPECT_EQ(ReadBe32(reply.data() + 28U), target_ip);
  }

  // 2. ICMP Echo Request to `10.0.2.2` -> valid ICMP Echo Reply.
  {
    std::vector<uint8_t> ip_pkt(28U, 0U);
    ip_pkt[0] = 0x45U;
    WriteBe16(ip_pkt.data() + 2U, 28U);
    ip_pkt[8] = 64U;
    ip_pkt[9] = kIpProtoIcmp;
    WriteBe32(ip_pkt.data() + 12U, cfg.guest_ip);
    WriteBe32(ip_pkt.data() + 16U, cfg.gateway_ip);
    WriteBe16(ip_pkt.data() + 10U,
              ComputeInetChecksum(std::span<const uint8_t>(ip_pkt.data(), 20U)));
    ip_pkt[20] = 8U;  // Echo Request.
    WriteBe16(ip_pkt.data() + 24U, 0x1234U);
    WriteBe16(ip_pkt.data() + 26U, 1U);
    WriteBe16(ip_pkt.data() + 22U,
              ComputeInetChecksum(std::span<const uint8_t>(ip_pkt.data() + 20U, 8U)));

    user_net.SendFrame(BuildEthernetFrame(cfg.gateway_mac, cfg.guest_mac, kEtherTypeIpv4, ip_pkt));
    pump(20);
    ASSERT_EQ(rx_queue.size(), 1U);
    const auto reply = std::move(rx_queue.front());
    rx_queue.pop_front();
    ASSERT_GE(reply.size(), kEthHeaderLen + 28U);
    EXPECT_EQ(reply[kEthHeaderLen + 20U], 0U);  // Echo Reply.
    EXPECT_EQ(ComputeInetChecksum(std::span<const uint8_t>(reply.data() + kEthHeaderLen + 20U, 8U)),
              0U);
  }

  // 3. Outbound TCP NAT (`10.0.2.2:<srv_port>` -> host `127.0.0.1:<srv_port>`) with 68 KiB payload.
  {
    const int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_GE(srv_fd, 0);
    struct sockaddr_in srv_addr{};
    srv_addr.sin_family = AF_INET;
    srv_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    srv_addr.sin_port = htons(0U);
    ASSERT_EQ(::bind(srv_fd, reinterpret_cast<const struct sockaddr*>(&srv_addr), sizeof(srv_addr)),
              0);
    ASSERT_EQ(::listen(srv_fd, 4), 0);
    socklen_t srv_len = sizeof(srv_addr);
    ASSERT_EQ(::getsockname(srv_fd, reinterpret_cast<struct sockaddr*>(&srv_addr), &srv_len), 0);
    const uint16_t srv_port = ntohs(srv_addr.sin_port);

    constexpr size_t kBulkBytes = 68U * 1024U;
    std::vector<uint8_t> expected_req(kBulkBytes);
    std::vector<uint8_t> expected_resp(kBulkBytes);
    for (size_t i = 0U; i < kBulkBytes; ++i) {
      expected_req[i] = static_cast<uint8_t>((i * 7U + 3U) & 0xFFU);
      expected_resp[i] = static_cast<uint8_t>((i * 13U + 5U) & 0xFFU);
    }

    std::vector<uint8_t> server_got;
    std::thread server_thread([&]() {
      const int cfd = ::accept(srv_fd, nullptr, nullptr);
      if (cfd >= 0) {
        std::array<uint8_t, 4096> buf{};
        while (server_got.size() < kBulkBytes) {
          const ssize_t n = ::recv(cfd, buf.data(), buf.size(), 0);
          if (n <= 0) {
            break;
          }
          server_got.insert(server_got.end(), buf.data(), buf.data() + n);
        }
        size_t sent = 0U;
        while (sent < expected_resp.size()) {
          const ssize_t n =
              ::send(cfd, expected_resp.data() + sent, expected_resp.size() - sent, 0);
          if (n <= 0) {
            break;
          }
          sent += static_cast<size_t>(n);
        }
        ::close(cfd);
      }
      ::close(srv_fd);
    });

    const uint16_t guest_port = 51000U;
    uint32_t g_seq = 1000U;
    uint32_t r_seq = 0U;

    // Guest SYN -> slirp SYN-ACK -> Guest ACK.
    user_net.SendFrame(
        BuildGuestTcpFrame(cfg, cfg.gateway_ip, guest_port, srv_port, g_seq, 0U, kTcpFlagSyn));
    g_seq += 1U;

    bool got_synack = false;
    for (int i = 0; i < 40 && !got_synack; ++i) {
      pump(20);
      while (!rx_queue.empty()) {
        ParsedTcpPacket pkt;
        if (TryParseTcpFrame(rx_queue.front(), pkt) && pkt.src_port == srv_port &&
            (pkt.flags & (kTcpFlagSyn | kTcpFlagAck)) == (kTcpFlagSyn | kTcpFlagAck)) {
          r_seq = pkt.seq + 1U;
          got_synack = true;
        }
        rx_queue.pop_front();
      }
    }
    ASSERT_TRUE(got_synack);
    user_net.SendFrame(
        BuildGuestTcpFrame(cfg, cfg.gateway_ip, guest_port, srv_port, g_seq, r_seq, kTcpFlagAck));
    pump(20);

    // Stream 68 KiB guest -> host in 1024-byte segments, pumping `IoEventLoop`
    // so `libslirp` flushes to the host socket and advances its receive window.
    for (size_t off = 0U; off < expected_req.size(); off += 1024U) {
      const size_t n = std::min<size_t>(1024U, expected_req.size() - off);
      user_net.SendFrame(BuildGuestTcpFrame(
          cfg, cfg.gateway_ip, guest_port, srv_port, g_seq, r_seq, kTcpFlagAck | kTcpFlagPsh,
          std::span<const uint8_t>(expected_req.data() + off, n)));
      g_seq += static_cast<uint32_t>(n);
      pump(2);
      pump(2);
    }
    user_net.SendFrame(BuildGuestTcpFrame(cfg, cfg.gateway_ip, guest_port, srv_port, g_seq, r_seq,
                                          kTcpFlagFin | kTcpFlagAck));
    g_seq += 1U;

    // Drain 68 KiB host -> guest response and ACK every segment.
    std::vector<uint8_t> guest_got;
    bool got_fin = false;
    for (int i = 0; i < 300 && !got_fin; ++i) {
      pump(15);
      bool need_ack = false;
      while (!rx_queue.empty()) {
        ParsedTcpPacket pkt;
        if (TryParseTcpFrame(rx_queue.front(), pkt) && pkt.src_port == srv_port &&
            pkt.dst_port == guest_port) {
          if (!pkt.payload.empty() && pkt.seq == r_seq) {
            guest_got.insert(guest_got.end(), pkt.payload.begin(), pkt.payload.end());
            r_seq += static_cast<uint32_t>(pkt.payload.size());
            need_ack = true;
          }
          if ((pkt.flags & kTcpFlagFin) != 0U) {
            r_seq += 1U;
            got_fin = true;
            need_ack = true;
          }
        }
        rx_queue.pop_front();
      }
      if (need_ack) {
        user_net.SendFrame(BuildGuestTcpFrame(cfg, cfg.gateway_ip, guest_port, srv_port, g_seq,
                                              r_seq, kTcpFlagAck));
      }
    }
    pump(20);
    server_thread.join();

    EXPECT_TRUE(got_fin);
    EXPECT_EQ(server_got, expected_req);
    EXPECT_EQ(guest_got, expected_resp);
  }

  // 3b. Outbound TCP to a closed host port (`ECONNREFUSED`) triggers immediate `RST`.
  {
    const int closed_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_GE(closed_fd, 0);
    struct sockaddr_in caddr{};
    caddr.sin_family = AF_INET;
    caddr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    caddr.sin_port = htons(0U);
    ASSERT_EQ(::bind(closed_fd, reinterpret_cast<const struct sockaddr*>(&caddr), sizeof(caddr)),
              0);
    socklen_t clen = sizeof(caddr);
    ASSERT_EQ(::getsockname(closed_fd, reinterpret_cast<struct sockaddr*>(&caddr), &clen), 0);
    const uint16_t refused_port = ntohs(caddr.sin_port);
    ::close(closed_fd);

    const uint16_t guest_port = 51099U;
    uint32_t g_seq = 2000U;
    uint32_t r_seq = 0U;
    user_net.SendFrame(
        BuildGuestTcpFrame(cfg, cfg.gateway_ip, guest_port, refused_port, g_seq, 0U, kTcpFlagSyn));
    g_seq += 1U;

    bool got_synack = false;
    bool got_rst = false;
    for (int i = 0; i < 40 && !got_synack && !got_rst; ++i) {
      pump(20);
      while (!rx_queue.empty()) {
        ParsedTcpPacket pkt;
        if (TryParseTcpFrame(rx_queue.front(), pkt) && pkt.src_port == refused_port &&
            pkt.dst_port == guest_port) {
          if ((pkt.flags & (kTcpFlagSyn | kTcpFlagAck)) == (kTcpFlagSyn | kTcpFlagAck)) {
            r_seq = pkt.seq + 1U;
            got_synack = true;
          } else if ((pkt.flags & kTcpFlagRst) != 0U) {
            got_rst = true;
          }
        }
        rx_queue.pop_front();
      }
    }
    if (got_synack && !got_rst) {
      user_net.SendFrame(BuildGuestTcpFrame(cfg, cfg.gateway_ip, guest_port, refused_port, g_seq,
                                            r_seq, kTcpFlagAck));
      for (int i = 0; i < 40 && !got_rst; ++i) {
        pump(20);
        while (!rx_queue.empty()) {
          ParsedTcpPacket pkt;
          if (TryParseTcpFrame(rx_queue.front(), pkt) && pkt.src_port == refused_port &&
              pkt.dst_port == guest_port && (pkt.flags & kTcpFlagRst) != 0U) {
            got_rst = true;
          }
          rx_queue.pop_front();
        }
      }
    }
    EXPECT_TRUE(got_rst);
  }

  // 4. Inbound TCP `hostfwd` (`127.0.0.1:<hostfwd_port>` -> guest `10.0.2.15:9000`).
  {
    std::string host_received;
    std::thread client_thread([&]() {
      const int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
      if (cfd < 0) {
        return;
      }
      struct sockaddr_in dst{};
      dst.sin_family = AF_INET;
      dst.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      dst.sin_port = htons(hostfwd_port);
      if (::connect(cfd, reinterpret_cast<const struct sockaddr*>(&dst), sizeof(dst)) == 0) {
        struct timeval tv{};
        tv.tv_sec = 2;
        (void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        const char* msg = "hello-guest";
        (void)::send(cfd, msg, std::strlen(msg), 0);
        (void)::shutdown(cfd, SHUT_WR);
        std::array<char, 64> buf{};
        for (;;) {
          const ssize_t n = ::recv(cfd, buf.data(), buf.size(), 0);
          if (n <= 0) {
            break;
          }
          host_received.append(buf.data(), static_cast<size_t>(n));
        }
      }
      ::close(cfd);
    });

    uint16_t slirp_port = 0U;
    uint32_t r_seq = 0U;
    uint32_t g_seq = 5000U;
    bool got_syn = false;
    for (int i = 0; i < 60 && !got_syn; ++i) {
      pump(20);
      while (!rx_queue.empty()) {
        ParsedTcpPacket pkt;
        if (TryParseTcpFrame(rx_queue.front(), pkt) && pkt.dst_port == 9000U &&
            (pkt.flags & kTcpFlagSyn) != 0U) {
          slirp_port = pkt.src_port;
          r_seq = pkt.seq + 1U;
          got_syn = true;
        }
        rx_queue.pop_front();
      }
    }
    ASSERT_TRUE(got_syn);

    // Guest accepts with SYN-ACK.
    user_net.SendFrame(BuildGuestTcpFrame(cfg, cfg.gateway_ip, 9000U, slirp_port, g_seq, r_seq,
                                          kTcpFlagSyn | kTcpFlagAck));
    g_seq += 1U;

    std::string guest_received;
    bool got_host_fin = false;
    for (int i = 0; i < 60 && !got_host_fin; ++i) {
      pump(20);
      bool need_ack = false;
      while (!rx_queue.empty()) {
        ParsedTcpPacket pkt;
        if (TryParseTcpFrame(rx_queue.front(), pkt) && pkt.src_port == slirp_port &&
            pkt.dst_port == 9000U) {
          if (!pkt.payload.empty() && pkt.seq == r_seq) {
            guest_received.append(reinterpret_cast<const char*>(pkt.payload.data()),
                                  pkt.payload.size());
            r_seq += static_cast<uint32_t>(pkt.payload.size());
            need_ack = true;
          }
          if ((pkt.flags & kTcpFlagFin) != 0U) {
            r_seq += 1U;
            got_host_fin = true;
            need_ack = true;
          }
        }
        rx_queue.pop_front();
      }
      if (need_ack) {
        user_net.SendFrame(
            BuildGuestTcpFrame(cfg, cfg.gateway_ip, 9000U, slirp_port, g_seq, r_seq, kTcpFlagAck));
      }
    }

    EXPECT_EQ(guest_received, "hello-guest");
    EXPECT_TRUE(got_host_fin);

    // Guest sends reply `"hello-host"` + FIN.
    const std::string reply_str = "hello-host";
    user_net.SendFrame(BuildGuestTcpFrame(
        cfg, cfg.gateway_ip, 9000U, slirp_port, g_seq, r_seq,
        kTcpFlagAck | kTcpFlagPsh | kTcpFlagFin,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(reply_str.data()),
                                 reply_str.size())));
    for (int i = 0; i < 20; ++i) {
      pump(10);
    }
    client_thread.join();
    EXPECT_EQ(host_received, "hello-host");
  }

  // 5. Warm reboot `Detach -> Reset -> Attach` preserves bound ephemeral `hostfwd` port.
  user_net.DetachFromEventLoop();
  user_net.Reset();
  rx_queue.clear();
  ASSERT_EQ(user_net.BoundHostFwdPorts().size(), 1U);
  EXPECT_EQ(user_net.BoundHostFwdPorts()[0], hostfwd_port);

  user_net.AttachToEventLoop(loop);
  const int probe_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(probe_fd, 0);
  struct sockaddr_in dst{};
  dst.sin_family = AF_INET;
  dst.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  dst.sin_port = htons(hostfwd_port);
  ASSERT_EQ(::connect(probe_fd, reinterpret_cast<const struct sockaddr*>(&dst), sizeof(dst)), 0);

  // Answer the fresh `Slirp*` instance's ARP Who-Has `10.0.2.15` so it flushes
  // the queued inbound TCP `SYN` to the guest.
  bool saw_post_reset_syn = false;
  for (int i = 0; i < 40 && !saw_post_reset_syn; ++i) {
    pump(20);
    while (!rx_queue.empty()) {
      const auto frame = std::move(rx_queue.front());
      rx_queue.pop_front();

      std::array<uint8_t, 6> requester_mac{};
      uint32_t requester_ip = 0U;
      if (IsArpRequestForIp(frame, cfg.guest_ip, requester_mac, requester_ip)) {
        user_net.SendFrame(BuildArpReplyFrame(requester_mac, cfg.guest_mac, cfg.guest_ip,
                                              requester_mac, requester_ip));
        continue;
      }

      ParsedTcpPacket pkt;
      if (TryParseTcpFrame(frame, pkt) && pkt.dst_port == 9000U &&
          (pkt.flags & kTcpFlagSyn) != 0U) {
        saw_post_reset_syn = true;
      }
    }
  }
  ::close(probe_fd);
  EXPECT_TRUE(saw_post_reset_syn);
}

TEST(NetTest, ConcurrentSendFrameAndDetachAreRaceFree) {
  auto loop_res = IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk());
  IoEventLoop& loop = *loop_res.Value();
  ASSERT_TRUE(loop.Start().IsOk());

  UserNetConfig cfg{};
  const auto arp_frame = BuildArpRequestFrame(cfg.guest_mac, cfg.guest_ip, cfg.gateway_ip);

  // Repeat across multiple create -> attach -> detach -> destroy cycles so
  // any queued `Post()` task racing with `DetachFromEventLoop()` + destructor
  // is immediately exposed under ASan/TSan.
  for (int iter = 0; iter < 8; ++iter) {
    std::atomic<uint64_t> rx_count{0ULL};
    auto net_res = UserNetBackend::Create(cfg);
    ASSERT_TRUE(net_res.IsOk()) << net_res.GetStatus().Message();
    std::unique_ptr<UserNetBackend> user_net = std::move(net_res).Value();

    user_net->SetRxCallback([&](std::span<const uint8_t> /*frame*/) {
      rx_count.fetch_add(1ULL, std::memory_order_relaxed);
    });
    user_net->AttachToEventLoop(loop);

    std::atomic<bool> stop_sender{false};
    std::thread sender([&]() {
      while (!stop_sender.load(std::memory_order_acquire)) {
        user_net->SendFrame(arp_frame);
      }
    });

    for (int cycle = 0; cycle < 10; ++cycle) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      user_net->DetachFromEventLoop();
      user_net->AttachToEventLoop(loop);
    }

    // Detach while `sender` is still hammering `SendFrame()`, then stop `sender`
    // and destroy `user_net` immediately while `loop` is still running.
    user_net->DetachFromEventLoop();
    stop_sender.store(true, std::memory_order_release);
    sender.join();
    user_net.reset();
  }

  loop.Stop();
}

TEST(NetTest, MultipleConcurrentUserNetInstancesCoexist) {
  auto loop_res = IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk());
  IoEventLoop& loop = *loop_res.Value();

  UserNetConfig cfg_a{};
  UserNetConfig cfg_b{};
  cfg_b.guest_ip = MakeIpv4(10, 0, 3, 15);
  cfg_b.gateway_ip = MakeIpv4(10, 0, 3, 2);
  cfg_b.dns_ip = MakeIpv4(10, 0, 3, 3);
  cfg_b.guest_mac = {0x52U, 0x54U, 0x00U, 0xAAU, 0xBBU, 0xCCU};

  std::deque<std::vector<uint8_t>> rx_a;
  std::deque<std::vector<uint8_t>> rx_b;

  auto net_a_res = UserNetBackend::Create(cfg_a);
  ASSERT_TRUE(net_a_res.IsOk()) << net_a_res.GetStatus().Message();
  auto net_b_res = UserNetBackend::Create(cfg_b);
  ASSERT_TRUE(net_b_res.IsOk()) << net_b_res.GetStatus().Message();

  UserNetBackend& net_a = *net_a_res.Value();
  UserNetBackend& net_b = *net_b_res.Value();

  net_a.SetRxCallback(
      [&](std::span<const uint8_t> frame) { rx_a.emplace_back(frame.begin(), frame.end()); });
  net_b.SetRxCallback(
      [&](std::span<const uint8_t> frame) { rx_b.emplace_back(frame.begin(), frame.end()); });

  net_a.AttachToEventLoop(loop);
  net_b.AttachToEventLoop(loop);

  net_a.SendFrame(BuildArpRequestFrame(cfg_a.guest_mac, cfg_a.guest_ip, cfg_a.gateway_ip));
  net_b.SendFrame(BuildArpRequestFrame(cfg_b.guest_mac, cfg_b.guest_ip, cfg_b.gateway_ip));
  (void)loop.PollOnce(20);

  ASSERT_EQ(rx_a.size(), 1U);
  ASSERT_EQ(rx_b.size(), 1U);

  EXPECT_EQ(ReadBe16(rx_a.front().data() + 12U), kEtherTypeArp);
  EXPECT_EQ(ReadBe32(rx_a.front().data() + 28U), cfg_a.gateway_ip);
  const auto mac_a = ExpectedSlirpVirtualMac(cfg_a.gateway_ip);
  EXPECT_EQ(std::memcmp(rx_a.front().data() + 22U, mac_a.data(), 6U), 0);

  EXPECT_EQ(ReadBe16(rx_b.front().data() + 12U), kEtherTypeArp);
  EXPECT_EQ(ReadBe32(rx_b.front().data() + 28U), cfg_b.gateway_ip);
  const auto mac_b = ExpectedSlirpVirtualMac(cfg_b.gateway_ip);
  EXPECT_EQ(std::memcmp(rx_b.front().data() + 22U, mac_b.data(), 6U), 0);
}

}  // namespace
