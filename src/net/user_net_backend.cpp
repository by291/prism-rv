// =============================================================================
// net/user_net_backend.cpp — Rootless lwIP User-Mode IPv4 NAT & TCP HostFwd
// =============================================================================

#include "net/user_net_backend.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "lwip/init.h"
#include "lwip/ip4.h"
#include "lwip/ip4_addr.h"
#include "lwip/netif.h"
#include "lwip/pbuf.h"
#include "lwip/tcp.h"
#include "lwip/timeouts.h"
#include "net/net_packets.hpp"

namespace prism {
namespace {

std::once_flag g_lwip_init_once;
std::atomic<bool> g_lwip_instance_active{false};

constexpr std::chrono::milliseconds kLwipTimerInterval{50};
constexpr size_t kHostSendCompactThreshold = 4096U;
constexpr size_t kHostRecvChunkBytes = 16384U;

bool ConfigureNonBlockingTcpSocket(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
    return false;
  }

  const int fd_flags = ::fcntl(fd, F_GETFD, 0);
  if (fd_flags < 0 || ::fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC) != 0) {
    return false;
  }

  const int one = 1;
  (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
  (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  return true;
}

ssize_t SendNoSigpipe(int fd, const uint8_t* data, size_t len) noexcept {
#ifdef MSG_NOSIGNAL
  return ::send(fd, data, len, MSG_NOSIGNAL);
#else
  return ::send(fd, data, len, 0);
#endif
}

bool IsBroadcastOrMulticastIpv4(uint32_t ip, uint32_t gateway_ip, uint32_t netmask) noexcept {
  if (ip == 0xFFFF'FFFFU || (ip & 0xF000'0000U) == 0xE000'0000U) {
    return true;
  }
  const uint32_t subnet_bcast = (gateway_ip & netmask) | ~netmask;
  return ip == subnet_bcast;
}

ip4_addr_t HostOrderToLwipIp4(uint32_t host_ip) noexcept {
  ip4_addr_t addr{};
  ip4_addr_set_u32(&addr, htonl(host_ip));
  return addr;
}

uint32_t LwipIp4ToHostOrder(const ip_addr_t& addr) noexcept {
  return ntohl(ip4_addr_get_u32(ip_2_ip4(&addr)));
}

}  // namespace

struct UserNetBackend::LwipState {
  struct netif netif{};
  bool netif_added = false;
  struct tcp_pcb* listen_pcb = nullptr;
};

struct UserNetBackend::HostFwdListener {
  HostFwdRule rule;
  uint32_t guest_ip = 0U;
  uint16_t bound_port = 0U;
  int listen_fd = -1;
  WatchId watch_id = kInvalidWatchId;
};

struct UserNetBackend::TcpProxyConn {
  uint64_t id = 0ULL;
  UserNetBackend* owner = nullptr;
  struct tcp_pcb* pcb = nullptr;
  int host_fd = -1;
  WatchId watch_id = kInvalidWatchId;
  PollEvents watched_events = PollEvents::kNone;

  bool host_connected = false;
  bool guest_connected = false;
  bool guest_eof = false;
  bool host_eof = false;
  bool host_shutdown_wr = false;
  bool guest_shutdown_tx = false;

  std::vector<uint8_t> host_tx_buf;
  size_t host_tx_offset = 0U;
};

struct UserNetBackend::LwipCallbacks {
  static err_t Accept(void* arg, struct tcp_pcb* newpcb, err_t err);
  static err_t HostFwdConnected(void* arg, struct tcp_pcb* tpcb, err_t err);
  static err_t Recv(void* arg, struct tcp_pcb* tpcb, struct pbuf* p, err_t err);
  static err_t Sent(void* arg, struct tcp_pcb* tpcb, u16_t len);
  static void Err(void* arg, err_t err);
};

namespace {

err_t LwipNetifOutputIp4(struct netif* netif, struct pbuf* p, const ip4_addr_t* /*ipaddr*/) {
  if (netif == nullptr || netif->state == nullptr || p == nullptr || p->tot_len == 0U) {
    return ERR_ARG;
  }

  auto* emit_fn = static_cast<std::function<void(std::span<const uint8_t>)>*>(netif->state);
  std::vector<uint8_t> ip_payload(p->tot_len);
  pbuf_copy_partial(p, ip_payload.data(), p->tot_len, 0U);
  (*emit_fn)(ip_payload);
  return ERR_OK;
}

err_t LwipNetifInit(struct netif* netif) {
  netif->name[0] = 'p';
  netif->name[1] = 'r';
  netif->mtu = 1500U;
  netif->flags = NETIF_FLAG_UP | NETIF_FLAG_LINK_UP;
  netif->output = &LwipNetifOutputIp4;
  return ERR_OK;
}

}  // namespace

// Store the L3->L2 output emitter inside `LwipState` so `netif.state` points
// cleanly to a stable object with identical lifetime.
struct LwipEmitterHolder {
  std::function<void(std::span<const uint8_t>)> emit_ip4;
};

// Keep a single static holder paired with the single process-wide `lwIP` instance.
namespace {
LwipEmitterHolder g_lwip_emitter;
}  // namespace

UserNetBackend::UserNetBackend(const UserNetConfig& cfg)
    : cfg_(cfg),
      guest_mac_(cfg.guest_mac),
      dhcp_(cfg),
      udp_nat_(cfg, [this](std::span<const uint8_t> frame) { EmitRxFrame(frame); }),
      lwip_(std::make_unique<LwipState>()) {}

Result<std::unique_ptr<UserNetBackend>> UserNetBackend::Create(const UserNetConfig& cfg) {
  bool expected = false;
  if (!g_lwip_instance_active.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "UserNetBackend: only one active lwIP instance is supported per process");
  }

  std::unique_ptr<UserNetBackend> backend(new UserNetBackend(cfg));

  // Initialize `lwIP` once process-wide, then register our L3 `netif` and
  // wildcard transparent-proxy listener (`0.0.0.0:0`).
  std::call_once(g_lwip_init_once, []() { lwip_init(); });

  g_lwip_emitter.emit_ip4 = [raw = backend.get()](std::span<const uint8_t> ip_packet) {
    const auto eth_frame = net::BuildEthernetFrame(raw->guest_mac_, raw->cfg_.gateway_mac,
                                                   net::kEtherTypeIpv4, ip_packet);
    raw->EmitRxFrame(eth_frame);
  };

  ip4_addr_t gw_ip = HostOrderToLwipIp4(cfg.gateway_ip);
  ip4_addr_t mask = HostOrderToLwipIp4(cfg.netmask);
  if (netif_add(&backend->lwip_->netif, &gw_ip, &mask, &gw_ip, &g_lwip_emitter.emit_ip4,
                &LwipNetifInit, &ip4_input) == nullptr) {
    return Status::Error(ErrorCode::INTERNAL_ERROR, "UserNetBackend: failed to add lwIP netif");
  }
  backend->lwip_->netif_added = true;
  netif_set_default(&backend->lwip_->netif);
  netif_set_up(&backend->lwip_->netif);
  netif_set_link_up(&backend->lwip_->netif);

  struct tcp_pcb* raw_listen = tcp_new_ip_type(IPADDR_TYPE_V4);
  if (raw_listen == nullptr) {
    return Status::Error(ErrorCode::INTERNAL_ERROR,
                         "UserNetBackend: failed to allocate lwIP listener PCB");
  }

  // Calling `tcp_listen()` without `tcp_bind()` installs a `0.0.0.0:0` wildcard
  // listener matched by our `LWIP_TCP_TRANSPARENT_PROXY` patch.
  backend->lwip_->listen_pcb = tcp_listen(raw_listen);
  if (backend->lwip_->listen_pcb == nullptr) {
    tcp_abort(raw_listen);
    return Status::Error(ErrorCode::INTERNAL_ERROR,
                         "UserNetBackend: failed to put lwIP PCB into LISTEN state");
  }
  tcp_arg(backend->lwip_->listen_pcb, backend.get());
  tcp_accept(backend->lwip_->listen_pcb, &UserNetBackend::LwipCallbacks::Accept);

  if (const Status bind_st = backend->BindHostFwdListeners(); !bind_st.IsOk()) {
    return bind_st;
  }

  return backend;
}

UserNetBackend::~UserNetBackend() {
  // Silence inbound RX emission before aborting active TCP PCBs so lwIP RST
  // frames generated during teardown never invoke a caller's dying callback.
  {
    std::lock_guard<std::mutex> lock(rx_cb_mu_);
    rx_cb_ = {};
  }

  DetachFromEventLoop();
  CloseAllTcpConns();
  udp_nat_.Clear();

  for (auto& listener : hostfwd_listeners_) {
    if (listener != nullptr && listener->listen_fd >= 0) {
      ::close(listener->listen_fd);
      listener->listen_fd = -1;
    }
  }
  hostfwd_listeners_.clear();

  if (lwip_ != nullptr) {
    if (lwip_->listen_pcb != nullptr) {
      tcp_arg(lwip_->listen_pcb, nullptr);
      tcp_accept(lwip_->listen_pcb, nullptr);
      (void)tcp_close(lwip_->listen_pcb);
      lwip_->listen_pcb = nullptr;
    }

    if (lwip_->netif_added) {
      netif_set_down(&lwip_->netif);
      netif_remove(&lwip_->netif);
      lwip_->netif_added = false;
    }
  }

  g_lwip_emitter.emit_ip4 = {};
  g_lwip_instance_active.store(false, std::memory_order_release);
}

Status UserNetBackend::BindHostFwdListeners() {
  hostfwd_listeners_.reserve(cfg_.hostfwd_rules.size());

  for (const HostFwdRule& rule : cfg_.hostfwd_rules) {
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

    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "UserNetBackend: socket() failed for hostfwd (errno={})", errno);
    }

    const int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (!ConfigureNonBlockingTcpSocket(fd)) {
      const int saved = errno;
      ::close(fd);
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "UserNetBackend: failed to configure hostfwd socket (errno={})", saved);
    }

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(bind_ip);
    addr.sin_port = htons(rule.host_port);

    if (::bind(fd, reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr)) != 0) {
      const int saved = errno;
      ::close(fd);
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "UserNetBackend: failed to bind hostfwd {}:{} (errno={})",
                            rule.bind_addr, rule.host_port, saved);
    }

    if (::listen(fd, 16) != 0) {
      const int saved = errno;
      ::close(fd);
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "UserNetBackend: failed to listen on hostfwd {}:{} (errno={})",
                            rule.bind_addr, rule.host_port, saved);
    }

    socklen_t len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&addr), &len) != 0) {
      const int saved = errno;
      ::close(fd);
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "UserNetBackend: getsockname() failed for hostfwd (errno={})", saved);
    }

    auto listener = std::make_unique<HostFwdListener>();
    listener->rule = rule;
    listener->guest_ip = guest_ip;
    listener->bound_port = ntohs(addr.sin_port);
    listener->listen_fd = fd;
    hostfwd_listeners_.push_back(std::move(listener));
  }

  return Status::Ok();
}

std::vector<uint16_t> UserNetBackend::BoundHostFwdPorts() const {
  std::vector<uint16_t> ports;
  ports.reserve(hostfwd_listeners_.size());
  for (const auto& listener : hostfwd_listeners_) {
    ports.push_back(listener->bound_port);
  }
  return ports;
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

void UserNetBackend::AttachToEventLoop(IoEventLoop& io_loop) {
  io_loop_ = &io_loop;
  udp_nat_.Attach(io_loop);

  for (size_t idx = 0U; idx < hostfwd_listeners_.size(); ++idx) {
    HostFwdListener& listener = *hostfwd_listeners_[idx];
    if (listener.listen_fd >= 0 && listener.watch_id == kInvalidWatchId) {
      listener.watch_id = io_loop_->AddFd(
          listener.listen_fd, PollEvents::kRead,
          [this, idx](int /*fd*/, PollEvents /*revents*/) { OnHostFwdAccept(idx); });
    }
  }

  lwip_timer_id_ = io_loop_->AddTimer(kLwipTimerInterval, /*repeating=*/true, [this]() {
    sys_check_timeouts();
    udp_nat_.SweepIdle(std::chrono::steady_clock::now());
  });

  // Flush any TX frames that might have been queued right before attach.
  bool need_drain = false;
  {
    std::lock_guard<std::mutex> lock(tx_mu_);
    if (!pending_tx_frames_.empty() && !tx_drain_scheduled_) {
      tx_drain_scheduled_ = true;
      need_drain = true;
    }
  }
  if (need_drain) {
    io_loop_->Post([this]() { DrainPendingTxFrames(); });
  }
}

void UserNetBackend::DetachFromEventLoop() {
  if (io_loop_ == nullptr) {
    return;
  }

  if (lwip_timer_id_ != kInvalidTimerId) {
    io_loop_->RemoveTimer(lwip_timer_id_);
    lwip_timer_id_ = kInvalidTimerId;
  }

  for (auto& listener : hostfwd_listeners_) {
    if (listener != nullptr && listener->watch_id != kInvalidWatchId) {
      io_loop_->RemoveFd(listener->watch_id);
      listener->watch_id = kInvalidWatchId;
    }
  }

  for (auto& conn : tcp_conns_) {
    if (conn != nullptr && conn->watch_id != kInvalidWatchId) {
      io_loop_->RemoveFd(conn->watch_id);
      conn->watch_id = kInvalidWatchId;
      conn->watched_events = PollEvents::kNone;
    }
  }

  udp_nat_.Clear();
  io_loop_ = nullptr;
}

void UserNetBackend::SendFrame(std::span<const uint8_t> frame) {
  if (frame.size() < net::kEthHeaderLen) {
    return;
  }

  bool schedule_drain = false;
  {
    std::lock_guard<std::mutex> lock(tx_mu_);
    if (pending_tx_frames_.size() < kMaxPendingTxFrames) {
      pending_tx_frames_.emplace_back(frame.begin(), frame.end());
    }
    if (!tx_drain_scheduled_ && io_loop_ != nullptr) {
      tx_drain_scheduled_ = true;
      schedule_drain = true;
    }
  }

  if (schedule_drain) {
    io_loop_->Post([this]() { DrainPendingTxFrames(); });
  }
}

void UserNetBackend::Reset() {
  // Caller guarantees `IoEventLoop` is stopped (warm reboot boundary).
  CloseAllTcpConns();
  udp_nat_.Clear();

  {
    std::lock_guard<std::mutex> lock(tx_mu_);
    pending_tx_frames_.clear();
    tx_drain_scheduled_ = false;
  }

  guest_mac_ = cfg_.guest_mac;
}

void UserNetBackend::DrainPendingTxFrames() {
  std::vector<std::vector<uint8_t>> batch;
  {
    std::lock_guard<std::mutex> lock(tx_mu_);
    batch.swap(pending_tx_frames_);
    tx_drain_scheduled_ = false;
  }

  for (const std::vector<uint8_t>& frame : batch) {
    ProcessGuestFrame(frame);
  }
}

void UserNetBackend::ProcessGuestFrame(std::span<const uint8_t> frame) {
  if (frame.size() < net::kEthHeaderLen) {
    return;
  }

  std::array<uint8_t, 6> src_mac{};
  std::memcpy(src_mac.data(), frame.data() + 6U, 6U);
  if ((src_mac[0] & 1U) == 0U) {
    guest_mac_ = src_mac;
  }

  const uint16_t ethertype = net::ReadBe16(frame.data() + 12U);
  const auto payload = frame.subspan(net::kEthHeaderLen);

  if (ethertype == net::kEtherTypeArp) {
    HandleArpFrame(payload, src_mac);
  } else if (ethertype == net::kEtherTypeIpv4) {
    HandleIpv4Frame(payload, src_mac);
  }
}

void UserNetBackend::HandleArpFrame(std::span<const uint8_t> arp_payload,
                                    const std::array<uint8_t, 6>& src_mac) {
  if (arp_payload.size() < net::kArpPacketLen) {
    return;
  }

  const uint16_t htype = net::ReadBe16(arp_payload.data() + 0U);
  const uint16_t ptype = net::ReadBe16(arp_payload.data() + 2U);
  const uint8_t hlen = arp_payload[4];
  const uint8_t plen = arp_payload[5];
  const uint16_t oper = net::ReadBe16(arp_payload.data() + 6U);

  if (htype != 1U || ptype != net::kEtherTypeIpv4 || hlen != 6U || plen != 4U || oper != 1U) {
    return;
  }

  std::array<uint8_t, 6> sender_mac{};
  std::memcpy(sender_mac.data(), arp_payload.data() + 8U, 6U);
  const uint32_t sender_ip = net::ReadBe32(arp_payload.data() + 14U);
  const uint32_t target_ip = net::ReadBe32(arp_payload.data() + 24U);

  // Answer ARP requests for both the virtual gateway (`10.0.2.2`) and the
  // on-link virtual DNS server (`10.0.2.3`) with `gateway_mac`.
  if (target_ip == cfg_.gateway_ip || target_ip == cfg_.dns_ip) {
    const auto reply =
        net::BuildArpReplyFrame(src_mac, cfg_.gateway_mac, target_ip, sender_mac, sender_ip);
    EmitRxFrame(reply);
  }
}

void UserNetBackend::HandleIpv4Frame(std::span<const uint8_t> ip_bytes,
                                     const std::array<uint8_t, 6>& src_mac) {
  if (ip_bytes.size() < net::kIpv4MinHeaderLen) {
    return;
  }

  const uint8_t version = ip_bytes[0] >> 4;
  const size_t ihl = static_cast<size_t>(ip_bytes[0] & 0x0FU) * 4U;
  const uint16_t tot_len = net::ReadBe16(ip_bytes.data() + 2U);
  if (version != 4U || ihl < net::kIpv4MinHeaderLen || tot_len < ihl || tot_len > ip_bytes.size()) {
    return;
  }

  const auto packet = ip_bytes.subspan(0U, tot_len);
  const uint8_t proto = packet[9];
  const uint32_t src_ip = net::ReadBe32(packet.data() + 12U);
  const uint32_t dst_ip = net::ReadBe32(packet.data() + 16U);

  if (proto == net::kIpProtoIcmp) {
    HandleIcmpEcho(packet, ihl, src_ip, dst_ip, src_mac);
    return;
  }

  if (proto == net::kIpProtoUdp) {
    const auto l4 = packet.subspan(ihl);
    if (l4.size() < net::kUdpHeaderLen) {
      return;
    }

    const uint16_t src_port = net::ReadBe16(l4.data() + 0U);
    const uint16_t dst_port = net::ReadBe16(l4.data() + 2U);
    const uint16_t udp_len = net::ReadBe16(l4.data() + 4U);
    if (udp_len < net::kUdpHeaderLen || udp_len > l4.size()) {
      return;
    }

    const auto payload = l4.subspan(net::kUdpHeaderLen, udp_len - net::kUdpHeaderLen);
    if (dst_port == DhcpServer::kServerPort && src_port == DhcpServer::kClientPort) {
      if (const auto reply = dhcp_.HandlePacket(payload, src_mac); reply.has_value()) {
        EmitRxFrame(*reply);
      }
      return;
    }

    if (!IsBroadcastOrMulticastIpv4(dst_ip, cfg_.gateway_ip, cfg_.netmask)) {
      udp_nat_.HandleGuestDatagram(src_mac, src_port, dst_ip, dst_port, payload);
    }
    return;
  }

  if (proto == net::kIpProtoTcp) {
    struct pbuf* p = pbuf_alloc(PBUF_RAW, static_cast<u16_t>(packet.size()), PBUF_RAM);
    if (p == nullptr) {
      return;
    }
    if (pbuf_take(p, packet.data(), static_cast<u16_t>(packet.size())) != ERR_OK ||
        ip4_input(p, &lwip_->netif) != ERR_OK) {
      pbuf_free(p);
    }
  }
}

void UserNetBackend::HandleIcmpEcho(std::span<const uint8_t> ip_bytes, size_t ihl, uint32_t src_ip,
                                    uint32_t dst_ip, const std::array<uint8_t, 6>& src_mac) {
  if (dst_ip != cfg_.gateway_ip && dst_ip != cfg_.dns_ip) {
    return;
  }

  const auto icmp = ip_bytes.subspan(ihl);
  if (icmp.size() < net::kIcmpHeaderLen || icmp[0] != 8U || icmp[1] != 0U) {
    return;
  }

  const size_t reply_ip_len = net::kIpv4MinHeaderLen + icmp.size();
  std::vector<uint8_t> reply_ip(reply_ip_len, 0U);
  reply_ip[0] = 0x45U;
  net::WriteBe16(reply_ip.data() + 2U, static_cast<uint16_t>(reply_ip_len));
  net::WriteBe16(reply_ip.data() + 4U, next_icmp_ip_id_++);
  net::WriteBe16(reply_ip.data() + 6U, 0x4000U);
  reply_ip[8] = 64U;
  reply_ip[9] = net::kIpProtoIcmp;
  net::WriteBe32(reply_ip.data() + 12U, dst_ip);
  net::WriteBe32(reply_ip.data() + 16U, src_ip);
  net::WriteBe16(reply_ip.data() + 10U,
                 net::ComputeInetChecksum(std::span<const uint8_t>(reply_ip.data(), 20U)));

  uint8_t* const reply_icmp = reply_ip.data() + net::kIpv4MinHeaderLen;
  std::memcpy(reply_icmp, icmp.data(), icmp.size());
  reply_icmp[0] = 0U;  // Echo Reply.
  reply_icmp[1] = 0U;
  reply_icmp[2] = 0U;
  reply_icmp[3] = 0U;
  net::WriteBe16(reply_icmp + 2U,
                 net::ComputeInetChecksum(std::span<const uint8_t>(reply_icmp, icmp.size())));

  const auto eth =
      net::BuildEthernetFrame(src_mac, cfg_.gateway_mac, net::kEtherTypeIpv4, reply_ip);
  EmitRxFrame(eth);
}

UserNetBackend::TcpProxyConn* UserNetBackend::FindTcpConn(uint64_t conn_id) noexcept {
  for (auto& conn : tcp_conns_) {
    if (conn != nullptr && conn->id == conn_id) {
      return conn.get();
    }
  }
  return nullptr;
}

void UserNetBackend::UpdateHostWatch(TcpProxyConn& conn) {
  if (io_loop_ == nullptr || conn.host_fd < 0) {
    return;
  }

  PollEvents desired = PollEvents::kNone;
  if (!conn.host_connected) {
    desired = PollEvents::kWrite;
  } else {
    if (conn.guest_connected && !conn.host_eof && conn.pcb != nullptr &&
        tcp_sndbuf(conn.pcb) > 0U && tcp_sndqueuelen(conn.pcb) < (TCP_SND_QUEUELEN / 2U)) {
      desired = desired | PollEvents::kRead;
    }
    if (conn.host_tx_offset < conn.host_tx_buf.size()) {
      desired = desired | PollEvents::kWrite;
    }
  }

  if (conn.watch_id == kInvalidWatchId) {
    if (desired != PollEvents::kNone) {
      const uint64_t cid = conn.id;
      conn.watch_id = io_loop_->AddFd(
          conn.host_fd, desired,
          [this, cid](int /*fd*/, PollEvents revents) { OnHostTcpEvent(cid, revents); });
      conn.watched_events = desired;
    }
    return;
  }

  if (desired != conn.watched_events) {
    (void)io_loop_->UpdateFd(conn.watch_id, desired);
    conn.watched_events = desired;
  }
}

void UserNetBackend::DestroyTcpConn(uint64_t conn_id, bool abort_pcb) {
  auto it = std::find_if(tcp_conns_.begin(), tcp_conns_.end(),
                         [conn_id](const std::unique_ptr<TcpProxyConn>& c) {
                           return c != nullptr && c->id == conn_id;
                         });
  if (it == tcp_conns_.end()) {
    return;
  }

  std::unique_ptr<TcpProxyConn> conn = std::move(*it);
  tcp_conns_.erase(it);

  if (io_loop_ != nullptr && conn->watch_id != kInvalidWatchId) {
    io_loop_->RemoveFd(conn->watch_id);
    conn->watch_id = kInvalidWatchId;
  }

  if (conn->host_fd >= 0) {
    ::close(conn->host_fd);
    conn->host_fd = -1;
  }

  if (conn->pcb != nullptr) {
    struct tcp_pcb* const pcb = conn->pcb;
    conn->pcb = nullptr;
    tcp_arg(pcb, nullptr);
    tcp_recv(pcb, nullptr);
    tcp_sent(pcb, nullptr);
    tcp_err(pcb, nullptr);
    if (abort_pcb) {
      tcp_abort(pcb);
    } else if (tcp_close(pcb) != ERR_OK) {
      tcp_abort(pcb);
    }
  }
}

void UserNetBackend::CloseAllTcpConns() {
  while (!tcp_conns_.empty()) {
    const uint64_t cid = tcp_conns_.back()->id;
    DestroyTcpConn(cid, /*abort_pcb=*/true);
  }
}

bool UserNetBackend::PumpGuestToHost(TcpProxyConn& conn) {
  if (!conn.host_connected || conn.host_fd < 0) {
    return true;
  }

  while (conn.host_tx_offset < conn.host_tx_buf.size()) {
    const size_t avail = conn.host_tx_buf.size() - conn.host_tx_offset;
    const ssize_t n =
        SendNoSigpipe(conn.host_fd, conn.host_tx_buf.data() + conn.host_tx_offset, avail);
    if (n > 0) {
      size_t sent = static_cast<size_t>(n);
      conn.host_tx_offset += sent;

      // Credit `lwIP`'s receive window strictly for bytes handed to the host kernel.
      if (conn.pcb != nullptr) {
        while (sent > 0U) {
          const u16_t chunk = static_cast<u16_t>(std::min<size_t>(sent, 65535U));
          tcp_recved(conn.pcb, chunk);
          sent -= chunk;
        }
      }

      if (conn.host_tx_offset == conn.host_tx_buf.size()) {
        conn.host_tx_buf.clear();
        conn.host_tx_offset = 0U;
      } else if (conn.host_tx_offset >= kHostSendCompactThreshold) {
        conn.host_tx_buf.erase(
            conn.host_tx_buf.begin(),
            conn.host_tx_buf.begin() + static_cast<ptrdiff_t>(conn.host_tx_offset));
        conn.host_tx_offset = 0U;
      }
      continue;
    }

    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      break;
    }

    return false;
  }

  if (conn.guest_eof && conn.host_tx_offset == conn.host_tx_buf.size() && !conn.host_shutdown_wr) {
    (void)::shutdown(conn.host_fd, SHUT_WR);
    conn.host_shutdown_wr = true;
  }

  return true;
}

bool UserNetBackend::PumpHostToGuest(TcpProxyConn& conn) {
  if (!conn.host_connected || !conn.guest_connected || conn.host_eof || conn.host_fd < 0 ||
      conn.pcb == nullptr) {
    return true;
  }

  std::array<uint8_t, kHostRecvChunkBytes> buf{};
  bool wrote_any = false;

  while (conn.pcb != nullptr && !conn.host_eof) {
    const size_t sndbuf = tcp_sndbuf(conn.pcb);
    if (sndbuf == 0U || tcp_sndqueuelen(conn.pcb) >= (TCP_SND_QUEUELEN / 2U)) {
      break;
    }

    const size_t to_read = std::min<size_t>(sndbuf, buf.size());
    const ssize_t n = ::recv(conn.host_fd, buf.data(), to_read, 0);
    if (n > 0) {
      const err_t wr_err =
          tcp_write(conn.pcb, buf.data(), static_cast<u16_t>(n), TCP_WRITE_FLAG_COPY);
      if (wr_err != ERR_OK) {
        return false;
      }
      wrote_any = true;
      continue;
    }

    if (n == 0) {
      conn.host_eof = true;
      if (!conn.guest_shutdown_tx) {
        if (tcp_shutdown(conn.pcb, /*shut_rx=*/0, /*shut_tx=*/1) == ERR_OK) {
          conn.guest_shutdown_tx = true;
        }
      }
      break;
    }

    if (errno == EINTR) {
      continue;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      break;
    }

    return false;
  }

  if (wrote_any && conn.pcb != nullptr) {
    (void)tcp_output(conn.pcb);
  }
  return true;
}

void UserNetBackend::TryCloseIfBothEof(TcpProxyConn& conn, bool& aborted_pcb_out) {
  aborted_pcb_out = false;
  if (!conn.host_shutdown_wr || !conn.guest_shutdown_tx) {
    return;
  }

  const uint64_t cid = conn.id;
  struct tcp_pcb* const pcb = conn.pcb;
  if (pcb != nullptr) {
    conn.pcb = nullptr;
    tcp_arg(pcb, nullptr);
    tcp_recv(pcb, nullptr);
    tcp_sent(pcb, nullptr);
    tcp_err(pcb, nullptr);
    if (tcp_close(pcb) != ERR_OK) {
      tcp_abort(pcb);
      aborted_pcb_out = true;
    }
  }
  DestroyTcpConn(cid, /*abort_pcb=*/false);
}

void UserNetBackend::OnHostFwdAccept(size_t listener_idx) {
  if (listener_idx >= hostfwd_listeners_.size() || io_loop_ == nullptr) {
    return;
  }

  const HostFwdListener& listener = *hostfwd_listeners_[listener_idx];
  if (listener.listen_fd < 0) {
    return;
  }

  for (;;) {
    const int client_fd = ::accept(listener.listen_fd, nullptr, nullptr);
    if (client_fd < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }

    if (tcp_conns_.size() >= kMaxTcpConns || !ConfigureNonBlockingTcpSocket(client_fd)) {
      ::close(client_fd);
      continue;
    }

    struct tcp_pcb* pcb = tcp_new_ip_type(IPADDR_TYPE_V4);
    if (pcb == nullptr) {
      ::close(client_fd);
      continue;
    }

    ip_addr_t local_ip{};
    ip_addr_copy_from_ip4(local_ip, HostOrderToLwipIp4(cfg_.gateway_ip));
    if (tcp_bind(pcb, &local_ip, 0U) != ERR_OK) {
      tcp_abort(pcb);
      ::close(client_fd);
      continue;
    }

    auto conn = std::make_unique<TcpProxyConn>();
    conn->id = next_conn_id_++;
    conn->owner = this;
    conn->pcb = pcb;
    conn->host_fd = client_fd;
    conn->host_connected = true;
    conn->guest_connected = false;

    TcpProxyConn* raw = conn.get();
    tcp_arg(pcb, raw);
    tcp_err(pcb, &UserNetBackend::LwipCallbacks::Err);

    ip_addr_t remote_ip{};
    ip_addr_copy_from_ip4(remote_ip, HostOrderToLwipIp4(listener.guest_ip));
    if (tcp_connect(pcb, &remote_ip, listener.rule.guest_port,
                    &UserNetBackend::LwipCallbacks::HostFwdConnected) != ERR_OK) {
      tcp_arg(pcb, nullptr);
      tcp_err(pcb, nullptr);
      tcp_abort(pcb);
      ::close(client_fd);
      continue;
    }

    tcp_conns_.push_back(std::move(conn));
  }
}

void UserNetBackend::OnHostTcpEvent(uint64_t conn_id, PollEvents revents) {
  TcpProxyConn* conn = FindTcpConn(conn_id);
  if (conn == nullptr) {
    return;
  }

  // 1. Complete async non-blocking outbound `::connect()`.
  if (!conn->host_connected) {
    int sock_err = 0;
    socklen_t err_len = sizeof(sock_err);
    if (::getsockopt(conn->host_fd, SOL_SOCKET, SO_ERROR, &sock_err, &err_len) != 0 ||
        sock_err != 0) {
      DestroyTcpConn(conn_id, /*abort_pcb=*/true);
      return;
    }

    conn->host_connected = true;
    if (!PumpGuestToHost(*conn)) {
      DestroyTcpConn(conn_id, /*abort_pcb=*/true);
      return;
    }
    if (!PumpHostToGuest(*conn)) {
      DestroyTcpConn(conn_id, /*abort_pcb=*/true);
      return;
    }

    bool aborted_unused = false;
    TryCloseIfBothEof(*conn, aborted_unused);
    if (TcpProxyConn* still = FindTcpConn(conn_id); still != nullptr) {
      UpdateHostWatch(*still);
    }
    return;
  }

  // 2. Handle error events cleanly (note `POLLHUP` may arrive alongside readable EOF data).
  if (HasEvent(revents, PollEvents::kError)) {
    DestroyTcpConn(conn_id, /*abort_pcb=*/true);
    return;
  }

  if (HasEvent(revents, PollEvents::kWrite)) {
    if (!PumpGuestToHost(*conn)) {
      DestroyTcpConn(conn_id, /*abort_pcb=*/true);
      return;
    }
  }

  if (HasEvent(revents, PollEvents::kRead) || HasEvent(revents, PollEvents::kHangUp)) {
    if (!PumpHostToGuest(*conn)) {
      DestroyTcpConn(conn_id, /*abort_pcb=*/true);
      return;
    }
  }

  bool aborted_unused = false;
  TryCloseIfBothEof(*conn, aborted_unused);
  if (TcpProxyConn* still = FindTcpConn(conn_id); still != nullptr) {
    UpdateHostWatch(*still);
  }
}

err_t UserNetBackend::LwipCallbacks::Accept(void* arg, struct tcp_pcb* pcb, err_t err) {
  auto* self = static_cast<UserNetBackend*>(arg);
  if (self == nullptr || pcb == nullptr || err != ERR_OK) {
    return ERR_VAL;
  }

  tcp_backlog_accepted(pcb);

  if (self->tcp_conns_.size() >= kMaxTcpConns || self->io_loop_ == nullptr) {
    tcp_abort(pcb);
    return ERR_ABRT;
  }

  const uint32_t orig_dst_ip = LwipIp4ToHostOrder(pcb->local_ip);
  const uint16_t orig_dst_port = pcb->local_port;
  const uint32_t host_dst_ip =
      (orig_dst_ip == self->cfg_.gateway_ip) ? MakeIpv4(127, 0, 0, 1) : orig_dst_ip;

  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0 || !ConfigureNonBlockingTcpSocket(fd)) {
    if (fd >= 0) {
      ::close(fd);
    }
    tcp_abort(pcb);
    return ERR_ABRT;
  }

  struct sockaddr_in dst{};
  dst.sin_family = AF_INET;
  dst.sin_addr.s_addr = htonl(host_dst_ip);
  dst.sin_port = htons(orig_dst_port);

  bool connected_immediately = false;
  const int rc = ::connect(fd, reinterpret_cast<const struct sockaddr*>(&dst), sizeof(dst));
  if (rc == 0) {
    connected_immediately = true;
  } else if (errno != EINPROGRESS) {
    ::close(fd);
    tcp_abort(pcb);
    return ERR_ABRT;
  }

  auto conn = std::make_unique<TcpProxyConn>();
  conn->id = self->next_conn_id_++;
  conn->owner = self;
  conn->pcb = pcb;
  conn->host_fd = fd;
  conn->host_connected = connected_immediately;
  conn->guest_connected = true;

  TcpProxyConn* raw = conn.get();
  tcp_arg(pcb, raw);
  tcp_recv(pcb, &UserNetBackend::LwipCallbacks::Recv);
  tcp_sent(pcb, &UserNetBackend::LwipCallbacks::Sent);
  tcp_err(pcb, &UserNetBackend::LwipCallbacks::Err);

  self->tcp_conns_.push_back(std::move(conn));
  self->UpdateHostWatch(*raw);
  return ERR_OK;
}

err_t UserNetBackend::LwipCallbacks::HostFwdConnected(void* arg, struct tcp_pcb* tpcb, err_t err) {
  auto* conn = static_cast<TcpProxyConn*>(arg);
  if (conn == nullptr || conn->owner == nullptr) {
    return ERR_OK;
  }

  UserNetBackend* self = conn->owner;
  const uint64_t cid = conn->id;
  if (err != ERR_OK || conn->pcb != tpcb) {
    self->DestroyTcpConn(cid, /*abort_pcb=*/true);
    return ERR_ABRT;
  }

  conn->guest_connected = true;
  tcp_recv(conn->pcb, &UserNetBackend::LwipCallbacks::Recv);
  tcp_sent(conn->pcb, &UserNetBackend::LwipCallbacks::Sent);

  if (!self->PumpHostToGuest(*conn)) {
    self->DestroyTcpConn(cid, /*abort_pcb=*/true);
    return ERR_ABRT;
  }

  bool aborted_pcb = false;
  self->TryCloseIfBothEof(*conn, aborted_pcb);
  if (aborted_pcb) {
    return ERR_ABRT;
  }

  if (TcpProxyConn* still = self->FindTcpConn(cid); still != nullptr) {
    self->UpdateHostWatch(*still);
  }
  return ERR_OK;
}

err_t UserNetBackend::LwipCallbacks::Recv(void* arg, struct tcp_pcb* /*tpcb*/, struct pbuf* p,
                                          err_t err) {
  auto* conn = static_cast<TcpProxyConn*>(arg);
  if (conn == nullptr || conn->owner == nullptr) {
    if (p != nullptr) {
      pbuf_free(p);
    }
    return ERR_OK;
  }

  UserNetBackend* self = conn->owner;
  const uint64_t cid = conn->id;

  if (err != ERR_OK) {
    if (p != nullptr) {
      pbuf_free(p);
    }
    self->DestroyTcpConn(cid, /*abort_pcb=*/true);
    return ERR_ABRT;
  }

  if (p == nullptr) {
    // Guest sent `FIN` (EOF on guest -> host stream).
    conn->guest_eof = true;
  } else {
    const size_t prev_size = conn->host_tx_buf.size();
    conn->host_tx_buf.resize(prev_size + p->tot_len);
    pbuf_copy_partial(p, conn->host_tx_buf.data() + prev_size, p->tot_len, 0U);
    pbuf_free(p);
  }

  if (!self->PumpGuestToHost(*conn)) {
    self->DestroyTcpConn(cid, /*abort_pcb=*/true);
    return ERR_ABRT;
  }

  bool aborted_pcb = false;
  self->TryCloseIfBothEof(*conn, aborted_pcb);
  if (aborted_pcb) {
    return ERR_ABRT;
  }

  if (TcpProxyConn* still = self->FindTcpConn(cid); still != nullptr) {
    self->UpdateHostWatch(*still);
  }
  return ERR_OK;
}

err_t UserNetBackend::LwipCallbacks::Sent(void* arg, struct tcp_pcb* /*tpcb*/, u16_t /*len*/) {
  auto* conn = static_cast<TcpProxyConn*>(arg);
  if (conn == nullptr || conn->owner == nullptr) {
    return ERR_OK;
  }

  UserNetBackend* self = conn->owner;
  const uint64_t cid = conn->id;
  if (!self->PumpHostToGuest(*conn)) {
    self->DestroyTcpConn(cid, /*abort_pcb=*/true);
    return ERR_ABRT;
  }

  bool aborted_pcb = false;
  self->TryCloseIfBothEof(*conn, aborted_pcb);
  if (aborted_pcb) {
    return ERR_ABRT;
  }

  if (TcpProxyConn* still = self->FindTcpConn(cid); still != nullptr) {
    self->UpdateHostWatch(*still);
  }
  return ERR_OK;
}

void UserNetBackend::LwipCallbacks::Err(void* arg, err_t /*err*/) {
  auto* conn = static_cast<TcpProxyConn*>(arg);
  if (conn == nullptr || conn->owner == nullptr) {
    return;
  }

  // `lwIP` has ALREADY freed `conn->pcb` before invoking `tcp_err`; clear the
  // pointer first so `DestroyTcpConn` never touches freed memory.
  UserNetBackend* self = conn->owner;
  const uint64_t cid = conn->id;
  conn->pcb = nullptr;
  self->DestroyTcpConn(cid, /*abort_pcb=*/false);
}

}  // namespace prism
