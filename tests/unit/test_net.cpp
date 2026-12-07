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
#include <deque>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "machine/io_event_loop.hpp"
#include "net/dhcp_server.hpp"
#include "net/net_config.hpp"
#include "net/net_packets.hpp"
#include "net/udp_nat.hpp"
#include "net/user_net_backend.hpp"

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

namespace {

constexpr uint8_t kTcpFlagFin = 0x01U;
constexpr uint8_t kTcpFlagSyn = 0x02U;
constexpr uint8_t kTcpFlagRst = 0x04U;
constexpr uint8_t kTcpFlagPsh = 0x08U;
constexpr uint8_t kTcpFlagAck = 0x10U;

uint16_t ComputeTcpChecksum(uint32_t src_ip, uint32_t dst_ip,
                            std::span<const uint8_t> tcp_seg) noexcept {
  uint32_t sum = 0U;
  sum += (src_ip >> 16) & 0xFFFFU;
  sum += src_ip & 0xFFFFU;
  sum += (dst_ip >> 16) & 0xFFFFU;
  sum += dst_ip & 0xFFFFU;
  sum += static_cast<uint32_t>(prism::net::kIpProtoTcp);
  sum += static_cast<uint32_t>(tcp_seg.size());
  sum = prism::net::SumInetWords(tcp_seg, sum);
  return prism::net::FoldInetChecksum(sum);
}

std::vector<uint8_t> BuildGuestTcpFrame(const UserNetConfig& cfg, uint32_t dst_ip,
                                        uint16_t src_port, uint16_t dst_port, uint32_t seq,
                                        uint32_t ack, uint8_t flags,
                                        std::span<const uint8_t> payload = {}) {
  const size_t tcp_len = 20U + payload.size();
  const size_t ip_len = 20U + tcp_len;
  std::vector<uint8_t> frame(prism::net::kEthHeaderLen + ip_len, 0U);

  std::memcpy(frame.data(), cfg.gateway_mac.data(), 6U);
  std::memcpy(frame.data() + 6U, cfg.guest_mac.data(), 6U);
  prism::net::WriteBe16(frame.data() + 12U, prism::net::kEtherTypeIpv4);

  uint8_t* const ip = frame.data() + prism::net::kEthHeaderLen;
  ip[0] = 0x45U;
  prism::net::WriteBe16(ip + 2U, static_cast<uint16_t>(ip_len));
  prism::net::WriteBe16(ip + 6U, 0x4000U);
  ip[8] = 64U;
  ip[9] = prism::net::kIpProtoTcp;
  prism::net::WriteBe32(ip + 12U, cfg.guest_ip);
  prism::net::WriteBe32(ip + 16U, dst_ip);
  prism::net::WriteBe16(ip + 10U,
                        prism::net::ComputeInetChecksum(std::span<const uint8_t>(ip, 20U)));

  uint8_t* const tcp = ip + 20U;
  prism::net::WriteBe16(tcp + 0U, src_port);
  prism::net::WriteBe16(tcp + 2U, dst_port);
  prism::net::WriteBe32(tcp + 4U, seq);
  prism::net::WriteBe32(tcp + 8U, ack);
  tcp[12] = 0x50U;  // Data offset = 5 (20 bytes)
  tcp[13] = flags;
  prism::net::WriteBe16(tcp + 14U, 65535U);
  if (!payload.empty()) {
    std::memcpy(tcp + 20U, payload.data(), payload.size());
  }
  prism::net::WriteBe16(
      tcp + 16U, ComputeTcpChecksum(cfg.guest_ip, dst_ip, std::span<const uint8_t>(tcp, tcp_len)));
  return frame;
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
  if (frame.size() < prism::net::kEthHeaderLen + 40U ||
      prism::net::ReadBe16(frame.data() + 12U) != prism::net::kEtherTypeIpv4) {
    return false;
  }

  const uint8_t* ip = frame.data() + prism::net::kEthHeaderLen;
  const size_t ihl = static_cast<size_t>(ip[0] & 0x0FU) * 4U;
  const uint16_t tot_len = prism::net::ReadBe16(ip + 2U);
  if (ip[9] != prism::net::kIpProtoTcp || ihl < 20U || tot_len < ihl + 20U ||
      prism::net::kEthHeaderLen + tot_len > frame.size()) {
    return false;
  }

  const uint8_t* tcp = ip + ihl;
  const size_t tcp_hlen = static_cast<size_t>((tcp[12] >> 4) & 0x0FU) * 4U;
  if (tcp_hlen < 20U || ihl + tcp_hlen > tot_len) {
    return false;
  }

  out.src_ip = prism::net::ReadBe32(ip + 12U);
  out.dst_ip = prism::net::ReadBe32(ip + 16U);
  out.src_port = prism::net::ReadBe16(tcp + 0U);
  out.dst_port = prism::net::ReadBe16(tcp + 2U);
  out.seq = prism::net::ReadBe32(tcp + 4U);
  out.ack = prism::net::ReadBe32(tcp + 8U);
  out.flags = tcp[13];
  const size_t payload_len = tot_len - ihl - tcp_hlen;
  out.payload.assign(tcp + tcp_hlen, tcp + tcp_hlen + payload_len);
  return true;
}

}  // namespace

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
  auto net_res = prism::UserNetBackend::Create(cfg);
  ASSERT_TRUE(net_res.IsOk()) << net_res.GetStatus().Message();
  prism::UserNetBackend& user_net = *net_res.Value();

  const auto bound_ports = user_net.BoundHostFwdPorts();
  ASSERT_EQ(bound_ports.size(), 1U);
  const uint16_t hostfwd_port = bound_ports[0];
  ASSERT_NE(hostfwd_port, 0U);

  user_net.SetRxCallback(
      [&](std::span<const uint8_t> frame) { rx_queue.emplace_back(frame.begin(), frame.end()); });
  user_net.AttachToEventLoop(loop);

  auto pump = [&](int timeout_ms = 20) { (void)loop.PollOnce(timeout_ms); };

  // 1. ARP request for both `10.0.2.2` (gateway) and `10.0.2.3` (DNS) -> replies with
  // `gateway_mac`.
  for (uint32_t target_ip : {cfg.gateway_ip, cfg.dns_ip}) {
    std::array<uint8_t, prism::net::kArpPacketLen> arp_req{};
    prism::net::WriteBe16(arp_req.data() + 0U, 1U);
    prism::net::WriteBe16(arp_req.data() + 2U, prism::net::kEtherTypeIpv4);
    arp_req[4] = 6U;
    arp_req[5] = 4U;
    prism::net::WriteBe16(arp_req.data() + 6U, 1U);  // Request
    std::memcpy(arp_req.data() + 8U, cfg.guest_mac.data(), 6U);
    prism::net::WriteBe32(arp_req.data() + 14U, cfg.guest_ip);
    prism::net::WriteBe32(arp_req.data() + 24U, target_ip);

    const auto frame = prism::net::BuildEthernetFrame(prism::net::kBroadcastMac, cfg.guest_mac,
                                                      prism::net::kEtherTypeArp, arp_req);
    user_net.SendFrame(frame);
    pump(20);
    ASSERT_EQ(rx_queue.size(), 1U);
    const auto reply = std::move(rx_queue.front());
    rx_queue.pop_front();
    ASSERT_EQ(reply.size(), prism::net::kEthHeaderLen + prism::net::kArpPacketLen);
    EXPECT_EQ(prism::net::ReadBe16(reply.data() + 12U), prism::net::kEtherTypeArp);
    EXPECT_EQ(prism::net::ReadBe16(reply.data() + 20U), 2U);  // Reply
    EXPECT_EQ(std::memcmp(reply.data() + 22U, cfg.gateway_mac.data(), 6U), 0);
    EXPECT_EQ(prism::net::ReadBe32(reply.data() + 28U), target_ip);
  }

  // 2. ICMP Echo Request to `10.0.2.2` -> valid ICMP Echo Reply.
  {
    std::vector<uint8_t> ip_pkt(28U, 0U);
    ip_pkt[0] = 0x45U;
    prism::net::WriteBe16(ip_pkt.data() + 2U, 28U);
    ip_pkt[8] = 64U;
    ip_pkt[9] = prism::net::kIpProtoIcmp;
    prism::net::WriteBe32(ip_pkt.data() + 12U, cfg.guest_ip);
    prism::net::WriteBe32(ip_pkt.data() + 16U, cfg.gateway_ip);
    prism::net::WriteBe16(ip_pkt.data() + 10U, prism::net::ComputeInetChecksum(
                                                   std::span<const uint8_t>(ip_pkt.data(), 20U)));
    ip_pkt[20] = 8U;  // Echo Request
    prism::net::WriteBe16(ip_pkt.data() + 24U, 0x1234U);
    prism::net::WriteBe16(ip_pkt.data() + 26U, 1U);
    prism::net::WriteBe16(
        ip_pkt.data() + 22U,
        prism::net::ComputeInetChecksum(std::span<const uint8_t>(ip_pkt.data() + 20U, 8U)));

    user_net.SendFrame(prism::net::BuildEthernetFrame(cfg.gateway_mac, cfg.guest_mac,
                                                      prism::net::kEtherTypeIpv4, ip_pkt));
    pump(20);
    ASSERT_EQ(rx_queue.size(), 1U);
    const auto reply = std::move(rx_queue.front());
    rx_queue.pop_front();
    ASSERT_EQ(reply.size(), prism::net::kEthHeaderLen + 28U);
    EXPECT_EQ(reply[prism::net::kEthHeaderLen + 20U], 0U);  // Echo Reply
    EXPECT_EQ(prism::net::ComputeInetChecksum(
                  std::span<const uint8_t>(reply.data() + prism::net::kEthHeaderLen + 20U, 8U)),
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

    // Guest SYN -> lwIP SYN-ACK -> Guest ACK.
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
    // so `PumpGuestToHost` drains to the host socket and calls `tcp_recved()`
    // to advance `lwIP`'s 64 KiB unscaled receive window.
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
    // Bind and immediately close an ephemeral port so connecting to it yields `ECONNREFUSED`.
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
    for (int i = 0; i < 40 && !got_synack; ++i) {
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

    uint16_t lwip_port = 0U;
    uint32_t r_seq = 0U;
    uint32_t g_seq = 5000U;
    bool got_syn = false;
    for (int i = 0; i < 60 && !got_syn; ++i) {
      pump(20);
      while (!rx_queue.empty()) {
        ParsedTcpPacket pkt;
        if (TryParseTcpFrame(rx_queue.front(), pkt) && pkt.dst_port == 9000U &&
            (pkt.flags & kTcpFlagSyn) != 0U) {
          lwip_port = pkt.src_port;
          r_seq = pkt.seq + 1U;
          got_syn = true;
        }
        rx_queue.pop_front();
      }
    }
    ASSERT_TRUE(got_syn);

    // Guest accepts with SYN-ACK.
    user_net.SendFrame(BuildGuestTcpFrame(cfg, cfg.gateway_ip, 9000U, lwip_port, g_seq, r_seq,
                                          kTcpFlagSyn | kTcpFlagAck));
    g_seq += 1U;

    std::string guest_received;
    bool got_host_fin = false;
    for (int i = 0; i < 60 && !got_host_fin; ++i) {
      pump(20);
      bool need_ack = false;
      while (!rx_queue.empty()) {
        ParsedTcpPacket pkt;
        if (TryParseTcpFrame(rx_queue.front(), pkt) && pkt.src_port == lwip_port &&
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
            BuildGuestTcpFrame(cfg, cfg.gateway_ip, 9000U, lwip_port, g_seq, r_seq, kTcpFlagAck));
      }
    }

    EXPECT_EQ(guest_received, "hello-guest");
    EXPECT_TRUE(got_host_fin);

    // Guest sends reply `"hello-host"` + FIN.
    const std::string reply_str = "hello-host";
    user_net.SendFrame(BuildGuestTcpFrame(
        cfg, cfg.gateway_ip, 9000U, lwip_port, g_seq, r_seq,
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

  bool saw_post_reset_syn = false;
  for (int i = 0; i < 40 && !saw_post_reset_syn; ++i) {
    pump(20);
    while (!rx_queue.empty()) {
      ParsedTcpPacket pkt;
      if (TryParseTcpFrame(rx_queue.front(), pkt) && pkt.dst_port == 9000U &&
          (pkt.flags & kTcpFlagSyn) != 0U) {
        saw_post_reset_syn = true;
      }
      rx_queue.pop_front();
    }
  }
  ::close(probe_fd);
  EXPECT_TRUE(saw_post_reset_syn);
}

}  // namespace
