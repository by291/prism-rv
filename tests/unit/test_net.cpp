// =============================================================================
// tests/unit/test_net.cpp — Unit Tests for Net Config, DHCP, UDP NAT & UserNet
// =============================================================================

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "machine/io_event_loop.hpp"
#include "net/dhcp_server.hpp"
#include "net/net_config.hpp"
#include "net/net_packets.hpp"
#include "net/udp_nat.hpp"

namespace {

using prism::DhcpServer;
using prism::FormatIpv4;
using prism::HostFwdRule;
using prism::IoEventLoop;
using prism::MakeIpv4;
using prism::ParseHostFwdRule;
using prism::ParseIpv4;
using prism::ParseNetOption;
using prism::ResolveHostDnsServer;
using prism::UdpNatProxy;
using prism::UserNetConfig;

std::vector<uint8_t> MakeDhcpClientPayload(uint32_t xid, const std::array<uint8_t, 6>& mac,
                                           uint8_t msg_type) {
  std::vector<uint8_t> pkt(240U, 0U);
  pkt[0] = 1U;                                            // BOOTREQUEST
  pkt[1] = 1U;                                            // Ethernet
  pkt[2] = 6U;                                            // HLEN
  prism::net::WriteBe32(pkt.data() + 4U, xid);
  prism::net::WriteBe16(pkt.data() + 10U, 0x8000U);       // Broadcast flag
  std::memcpy(pkt.data() + 28U, mac.data(), 6U);
  prism::net::WriteBe32(pkt.data() + 236U, 0x63825363U);  // DHCP magic cookie
  pkt.push_back(53U);
  pkt.push_back(1U);
  pkt.push_back(msg_type);
  pkt.push_back(255U);
  return pkt;
}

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

  // `/etc/resolv.conf` parsing with comment/IPv6 skipping and fallback.
  const auto tmp_resolv = std::filesystem::temp_directory_path() / "prism_rv_test_resolv.conf";
  {
    std::ofstream out(tmp_resolv);
    out << "# comment\nnameserver ::1\nnameserver 192.168.50.1 # router\nnameserver 8.8.8.8\n";
  }
  EXPECT_EQ(ResolveHostDnsServer(tmp_resolv.c_str()), MakeIpv4(192, 168, 50, 1));
  std::filesystem::remove(tmp_resolv);
  EXPECT_EQ(ResolveHostDnsServer("/nonexistent/prism_resolv.conf"), MakeIpv4(1, 1, 1, 1));
}

TEST(NetTest, DhcpServerDiscoverOfferRequestAck) {
  UserNetConfig cfg{};
  DhcpServer dhcp(cfg);

  // 1. DHCPDISCOVER -> DHCPOFFER offering `10.0.2.15`.
  const auto discover = MakeDhcpClientPayload(0x11223344U, cfg.guest_mac, /*DHCPDISCOVER=*/1U);
  const auto offer_opt = dhcp.HandlePacket(discover, cfg.guest_mac);
  ASSERT_TRUE(offer_opt.has_value());
  const auto& offer = *offer_opt;

  ASSERT_GT(offer.size(), prism::net::kEthHeaderLen + prism::net::kIpv4MinHeaderLen +
                              prism::net::kUdpHeaderLen + 240U);
  EXPECT_EQ(prism::net::ReadBe16(offer.data() + 12U), prism::net::kEtherTypeIpv4);
  const uint8_t* ip = offer.data() + prism::net::kEthHeaderLen;
  EXPECT_EQ(prism::net::ComputeInetChecksum(std::span<const uint8_t>(ip, 20U)), 0U);
  EXPECT_EQ(prism::net::ReadBe32(ip + 12U), cfg.gateway_ip);
  EXPECT_EQ(prism::net::ReadBe32(ip + 16U), 0xFFFF'FFFFU);

  const uint8_t* udp = ip + 20U;
  EXPECT_EQ(prism::net::ReadBe16(udp + 0U), DhcpServer::kServerPort);
  EXPECT_EQ(prism::net::ReadBe16(udp + 2U), DhcpServer::kClientPort);

  const uint8_t* bootp = udp + 8U;
  EXPECT_EQ(bootp[0], 2U);  // BOOTREPLY
  EXPECT_EQ(prism::net::ReadBe32(bootp + 4U), 0x11223344U);
  EXPECT_EQ(prism::net::ReadBe32(bootp + 16U), cfg.guest_ip);
  EXPECT_EQ(bootp[240U], 53U);
  EXPECT_EQ(bootp[242U], 2U);  // DHCPOFFER

  // 2. DHCPREQUEST -> DHCPACK.
  const auto request = MakeDhcpClientPayload(0x55667788U, cfg.guest_mac, /*DHCPREQUEST=*/3U);
  const auto ack_opt = dhcp.HandlePacket(request, cfg.guest_mac);
  ASSERT_TRUE(ack_opt.has_value());
  const uint8_t* ack_bootp = ack_opt->data() + prism::net::kEthHeaderLen + 20U + 8U;
  EXPECT_EQ(prism::net::ReadBe32(ack_bootp + 4U), 0x55667788U);
  EXPECT_EQ(ack_bootp[242U], 5U);  // DHCPACK
}

TEST(NetTest, UdpNatForwardsDnsAndLoopbackDatagrams) {
  // Bind a local loopback UDP responder pretending to be an upstream DNS server.
  const int dns_fd = ::socket(AF_INET, SOCK_DGRAM, 0);
  ASSERT_GE(dns_fd, 0);
  struct FdGuard {
    int fd = -1;
    ~FdGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
    }
  } dns_guard{dns_fd};

  struct sockaddr_in bind_addr{};
  bind_addr.sin_family = AF_INET;
  bind_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  bind_addr.sin_port = htons(0U);
  ASSERT_EQ(::bind(dns_fd, reinterpret_cast<const struct sockaddr*>(&bind_addr), sizeof(bind_addr)),
            0);

  // Set a bounded receive timeout so sandboxed runs fail fast instead of hanging.
  struct timeval tv{};
  tv.tv_sec = 2;
  ASSERT_EQ(::setsockopt(dns_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)), 0);

  socklen_t addr_len = sizeof(bind_addr);
  ASSERT_EQ(::getsockname(dns_fd, reinterpret_cast<struct sockaddr*>(&bind_addr), &addr_len), 0);
  const uint16_t dns_port = ntohs(bind_addr.sin_port);

  auto loop_res = IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk());
  IoEventLoop& loop = *loop_res.Value();

  UserNetConfig cfg{};
  cfg.dns_upstream_ip = MakeIpv4(127, 0, 0, 1);
  cfg.dns_upstream_port = dns_port;

  std::vector<std::vector<uint8_t>> rx_frames;
  UdpNatProxy udp_nat(cfg, [&](std::span<const uint8_t> frame) {
    rx_frames.emplace_back(frame.begin(), frame.end());
  });
  udp_nat.Attach(loop);

  // Guest sends a DNS query to virtual `10.0.2.3:53` from ephemeral port `45000`.
  const std::array<uint8_t, 5> query = {'q', 'u', 'e', 'r', 'y'};
  udp_nat.HandleGuestDatagram(cfg.guest_mac, 45000U, cfg.dns_ip, 53U, query);
  EXPECT_EQ(udp_nat.ActiveFlowCount(), 1U);

  // Local mock DNS server receives the rewritten query and replies.
  struct sockaddr_in peer{};
  socklen_t peer_len = sizeof(peer);
  std::array<uint8_t, 32> recv_buf{};
  const ssize_t n = ::recvfrom(dns_fd, recv_buf.data(), recv_buf.size(), 0,
                               reinterpret_cast<struct sockaddr*>(&peer), &peer_len);
  ASSERT_EQ(n, static_cast<ssize_t>(query.size()));
  EXPECT_EQ(std::memcmp(recv_buf.data(), query.data(), query.size()), 0);

  const std::array<uint8_t, 5> answer = {'r', 'e', 'p', 'l', 'y'};
  ASSERT_EQ(::sendto(dns_fd, answer.data(), answer.size(), 0,
                     reinterpret_cast<const struct sockaddr*>(&peer), peer_len),
            static_cast<ssize_t>(answer.size()));

  // Poll `IoEventLoop` and verify the reply frame restores `src = 10.0.2.3:53` ->
  // `10.0.2.15:45000`.
  for (int i = 0; i < 10 && rx_frames.empty(); ++i) {
    (void)loop.PollOnce(50);
  }
  ASSERT_EQ(rx_frames.size(), 1U);
  const auto& frame = rx_frames[0];
  ASSERT_EQ(frame.size(), prism::net::kEthHeaderLen + 20U + 8U + answer.size());
  const uint8_t* ip = frame.data() + prism::net::kEthHeaderLen;
  EXPECT_EQ(prism::net::ComputeInetChecksum(std::span<const uint8_t>(ip, 20U)), 0U);
  EXPECT_EQ(prism::net::ReadBe32(ip + 12U), cfg.dns_ip);
  EXPECT_EQ(prism::net::ReadBe32(ip + 16U), cfg.guest_ip);
  const uint8_t* udp = ip + 20U;
  EXPECT_EQ(prism::net::ReadBe16(udp + 0U), 53U);
  EXPECT_EQ(prism::net::ReadBe16(udp + 2U), 45000U);
  EXPECT_EQ(std::memcmp(udp + 8U, answer.data(), answer.size()), 0);

  // Idle sweep after timeout removes the flow cleanly.
  udp_nat.SweepIdle(std::chrono::steady_clock::now() + UdpNatProxy::kIdleTimeout +
                    std::chrono::seconds(1));
  EXPECT_EQ(udp_nat.ActiveFlowCount(), 0U);
}

}  // namespace
