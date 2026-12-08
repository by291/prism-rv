// =============================================================================
// debug/gdb_stub.cpp — TCP GDB Remote Serial Protocol (RSP) Server
// =============================================================================

#include "debug/gdb_stub.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <spdlog/logger.h>

namespace prism {
namespace {

// Caps `m` reads so the hex-encoded payload plus `$...#xx` (4 framing bytes)
// strictly fits within the advertised `PacketSize=4096` (`2046 * 2 + 4 = 4096`).
constexpr size_t kMaxMemoryReadBytes = 2046U;
constexpr int kPollSliceMs = 20;

// Parses `<port>`, `:<port>`, or `<ipv4>:<port>` into host string + TCP port.
bool ParseListenSpec(std::string_view spec, std::string& out_host, uint16_t& out_port) {
  if (spec.empty()) {
    return false;
  }

  std::string_view host_part = "127.0.0.1";
  std::string_view port_part = spec;

  const size_t colon = spec.rfind(':');
  if (colon != std::string_view::npos) {
    host_part = spec.substr(0, colon);
    if (host_part.empty()) {
      host_part = "127.0.0.1";
    }
    port_part = spec.substr(colon + 1U);
  }

  if (port_part.empty()) {
    return false;
  }

  uint32_t port_num = 0;
  const auto [ptr, ec] =
      std::from_chars(port_part.data(), port_part.data() + port_part.size(), port_num);
  if (ec != std::errc{} || ptr != port_part.data() + port_part.size() || port_num > 65535U) {
    return false;
  }

  out_host = (host_part == "localhost") ? "127.0.0.1" : std::string(host_part);
  out_port = static_cast<uint16_t>(port_num);
  return true;
}

// Configures a GDB TCP socket (both listening and accepted client fds) with
// `FD_CLOEXEC` (so child processes never inherit debugger sockets) and
// `O_NONBLOCK` (for zero-stall polling on the hart/event loop).
bool SetNonBlocking(int fd) noexcept {
  const int fd_flags = ::fcntl(fd, F_GETFD, 0);
  if (fd_flags >= 0) {
    (void)::fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC);
  }

  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0) {
    return false;
  }

  return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

void ConfigureClientSocket(int fd) noexcept {
  const int one = 1;
  (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
  (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  (void)SetNonBlocking(fd);
}

// Splits `s` on the first occurrence of `delim` into `(left, right)`.
bool SplitOnce(std::string_view s, char delim, std::string_view& left,
               std::string_view& right) noexcept {
  const size_t pos = s.find(delim);
  if (pos == std::string_view::npos) {
    return false;
  }
  left = s.substr(0, pos);
  right = s.substr(pos + 1U);
  return true;
}

// Formats a 0-based guest hart index as a 1-based two-digit lowercase hex RSP
// thread ID (`01`, `02`, ...), matching QEMU `virt` and single-hart tests.
std::string FormatThreadId(uint32_t hart_id) {
  return fmt::format("{:02x}", hart_id + 1U);
}

// Parses a GDB RSP thread ID (`1..hart_count` in hex, plus optional `"0"` /
// `"-1"` wildcard selectors when `allow_special == true`). Returns `false` if
// the thread ID is malformed or out of range; wildcards yield `std::nullopt`.
bool ParseThreadId(std::string_view text, uint32_t hart_count, bool allow_special,
                   std::optional<uint32_t>& out_hart) noexcept {
  if (text.empty()) {
    return false;
  }
  if (allow_special && (text == "0" || text == "-1")) {
    out_hart = std::nullopt;
    return true;
  }

  uint64_t tid = 0ULL;
  if (!gdb::ParseHexU64(text, tid) || tid == 0ULL || tid > static_cast<uint64_t>(hart_count)) {
    return false;
  }

  out_hart = static_cast<uint32_t>(tid - 1ULL);
  return true;
}

bool IsHexDigit(char c) noexcept {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

}  // namespace

Result<std::unique_ptr<GdbStub>> GdbStub::Create(const std::string& listen_spec, GdbTarget& target,
                                                 std::shared_ptr<spdlog::logger> logger) {
  std::string host;
  uint16_t port = 0;
  if (!ParseListenSpec(listen_spec, host, port)) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "GdbStub: invalid listen address '{}' (expected <port> or <host>:<port>)",
                          listen_spec);
  }

  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return Status::Errorf(ErrorCode::IO_ERROR, "GdbStub: socket() failed: {}",
                          std::strerror(errno));
  }

  const int reuse = 1;
  (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    ::close(fd);
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "GdbStub: unsupported IPv4 bind address '{}'", host);
  }

  if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "GdbStub: bind({}:{}) failed: {}", host, port,
                          std::strerror(err));
  }

  if (::listen(fd, 1) != 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "GdbStub: listen() failed: {}", std::strerror(err));
  }

  if (!SetNonBlocking(fd)) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "GdbStub: fcntl(O_NONBLOCK) failed: {}",
                          std::strerror(err));
  }

  // Query the actual assigned port (required when the caller bound to port `0`).
  struct sockaddr_in bound{};
  socklen_t bound_len = sizeof(bound);
  uint16_t actual_port = port;
  if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound), &bound_len) == 0) {
    actual_port = ntohs(bound.sin_port);
  }

  if (logger) {
    logger->info("GDB stub listening on {}:{}", host, actual_port);
  }

  return std::unique_ptr<GdbStub>(new GdbStub(fd, actual_port, target, std::move(logger)));
}

std::unique_ptr<GdbStub> GdbStub::CreateForTest(GdbTarget& target) {
  return std::unique_ptr<GdbStub>(new GdbStub(-1, 0U, target, nullptr));
}

GdbStub::GdbStub(int listen_fd, uint16_t bound_port, GdbTarget& target,
                 std::shared_ptr<spdlog::logger> logger)
    : target_(target), logger_(std::move(logger)), listen_fd_(listen_fd), bound_port_(bound_port) {
  BuildXmlDocuments();
}

GdbStub::~GdbStub() {
  // Publish `-1` with acq_rel ordering BEFORE `::close(fd)` so concurrent
  // `PollFd()`/`HasClient()` readers stop observing the fd prior to OS reuse.
  const int fd = client_fd_.exchange(-1, std::memory_order_acq_rel);
  if (fd >= 0) {
    ::close(fd);
  }

  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
}

void GdbStub::BuildXmlDocuments() {
  const IsaConfig& isa = target_.Isa();
  const bool has_f = isa.Has(IsaExt::F);
  const bool has_d = isa.Has(IsaExt::D);

  // 1. Top-level `target.xml` tying together architecture and feature annexes.
  std::string target_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE target SYSTEM \"gdb-target.dtd\">\n"
      "<target version=\"1.0\">\n"
      "  <architecture>riscv:rv64</architecture>\n"
      "  <xi:include href=\"riscv-64bit-cpu.xml\"/>\n";
  if (has_f) {
    target_xml += "  <xi:include href=\"riscv-64bit-fpu.xml\"/>\n";
  }
  target_xml +=
      "  <xi:include href=\"riscv-64bit-virtual.xml\"/>\n"
      "  <xi:include href=\"riscv-64bit-csr.xml\"/>\n"
      "</target>\n";
  xml_docs_["target.xml"] = std::move(target_xml);

  // 2. Core integer GPRs (`0..31`) + `pc` (`32`).
  static constexpr std::array<std::pair<const char*, const char*>, 33> kCpuRegs{{
      {"zero", "int"},    {"ra", "code_ptr"}, {"sp", "data_ptr"}, {"gp", "data_ptr"},
      {"tp", "data_ptr"}, {"t0", "int"},      {"t1", "int"},      {"t2", "int"},
      {"fp", "data_ptr"}, {"s1", "int"},      {"a0", "int"},      {"a1", "int"},
      {"a2", "int"},      {"a3", "int"},      {"a4", "int"},      {"a5", "int"},
      {"a6", "int"},      {"a7", "int"},      {"s2", "int"},      {"s3", "int"},
      {"s4", "int"},      {"s5", "int"},      {"s6", "int"},      {"s7", "int"},
      {"s8", "int"},      {"s9", "int"},      {"s10", "int"},     {"s11", "int"},
      {"t3", "int"},      {"t4", "int"},      {"t5", "int"},      {"t6", "int"},
      {"pc", "code_ptr"},
  }};

  std::string cpu_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.gnu.gdb.riscv.cpu\">\n";
  for (uint32_t i = 0; i < kCpuRegs.size(); ++i) {
    cpu_xml += fmt::format("  <reg name=\"{}\" bitsize=\"64\" type=\"{}\" regnum=\"{}\"/>\n",
                           kCpuRegs[i].first, kCpuRegs[i].second, i);
  }
  cpu_xml += "</feature>\n";
  xml_docs_["riscv-64bit-cpu.xml"] = std::move(cpu_xml);

  // 3. Floating-point registers (`33..64`) when `IsaExt::F` is enabled.
  if (has_f) {
    static constexpr std::array<const char*, 32> kFprNames{
        "ft0", "ft1", "ft2", "ft3", "ft4",  "ft5",  "ft6", "ft7", "fs0",  "fs1",  "fa0",
        "fa1", "fa2", "fa3", "fa4", "fa5",  "fa6",  "fa7", "fs2", "fs3",  "fs4",  "fs5",
        "fs6", "fs7", "fs8", "fs9", "fs10", "fs11", "ft8", "ft9", "ft10", "ft11",
    };

    std::string fpu_xml =
        "<?xml version=\"1.0\"?>\n"
        "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
        "<feature name=\"org.gnu.gdb.riscv.fpu\">\n";
    if (has_d) {
      fpu_xml +=
          "  <union id=\"riscv_double\">\n"
          "    <field name=\"float\" type=\"ieee_single\"/>\n"
          "    <field name=\"double\" type=\"ieee_double\"/>\n"
          "  </union>\n";
    }
    for (uint32_t i = 0; i < kFprNames.size(); ++i) {
      if (has_d) {
        fpu_xml +=
            fmt::format("  <reg name=\"{}\" bitsize=\"64\" type=\"riscv_double\" regnum=\"{}\"/>\n",
                        kFprNames[i], kGdbRegFprBase + i);
      } else {
        fpu_xml +=
            fmt::format("  <reg name=\"{}\" bitsize=\"32\" type=\"ieee_single\" regnum=\"{}\"/>\n",
                        kFprNames[i], kGdbRegFprBase + i);
      }
    }
    fpu_xml += "</feature>\n";
    xml_docs_["riscv-64bit-fpu.xml"] = std::move(fpu_xml);
  }

  // 4. Virtual privilege register (`priv` at regnum `65`).
  xml_docs_["riscv-64bit-virtual.xml"] = fmt::format(
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.gnu.gdb.riscv.virtual\">\n"
      "  <reg name=\"priv\" bitsize=\"64\" regnum=\"{}\"/>\n"
      "</feature>\n",
      kGdbRegPriv);

  // 5. Architectural CSRs at canonical `65 + csr_addr`.
  std::string csr_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.gnu.gdb.riscv.csr\">\n";
  for (const GdbCsrEntry& entry : target_.CsrList()) {
    csr_xml += fmt::format("  <reg name=\"{}\" bitsize=\"64\" regnum=\"{}\"/>\n", entry.name,
                           kGdbRegCsrBase + static_cast<uint32_t>(entry.addr));
  }
  csr_xml += "</feature>\n";
  xml_docs_["riscv-64bit-csr.xml"] = std::move(csr_xml);
}

uint32_t GdbStub::ClampHart(uint32_t hart_id) const noexcept {
  const uint32_t count = std::max<uint32_t>(1U, target_.HartCount());
  return (hart_id < count) ? hart_id : 0U;
}

bool GdbStub::TryAcceptClient() {
  if (listen_fd_ < 0 || client_fd_.load(std::memory_order_acquire) >= 0) {
    return false;
  }

  const int fd = ::accept(listen_fd_, nullptr, nullptr);
  if (fd < 0) {
    return false;
  }

  ConfigureClientSocket(fd);
  // Release-store ensures `ConfigureClientSocket(fd)` completes before any
  // concurrent `PollFd()`/`HasClient()` observer sees `fd >= 0`.
  client_fd_.store(fd, std::memory_order_release);
  no_ack_mode_ = false;
  fresh_connect_ = true;
  stop_hart_ = 0U;
  general_hart_ = 0U;
  continue_hart_.reset();
  stop_watch_addr_ = 0ULL;
  parser_.Reset();
  last_sent_frame_.clear();

  if (logger_) {
    logger_->info("GDB client connected");
  }
  return true;
}

void GdbStub::CloseClient(bool clear_breakpoints) {
  // Publish `-1` with acq_rel ordering BEFORE `::close(fd)` so concurrent
  // `PollFd()`/`HasClient()` callers never observe a closed or reused fd.
  const int fd = client_fd_.exchange(-1, std::memory_order_acq_rel);
  if (fd >= 0) {
    ::close(fd);
  }

  no_ack_mode_ = false;
  fresh_connect_ = false;
  stop_hart_ = 0U;
  general_hart_ = 0U;
  continue_hart_.reset();
  stop_watch_addr_ = 0ULL;
  parser_.Reset();
  last_sent_frame_.clear();

  if (clear_breakpoints) {
    target_.ClearAllBreakpoints();
  }
}

bool GdbStub::ReadClientNonBlocking(bool clear_breakpoints, bool* out_disconnected) {
  const int fd = client_fd_.load(std::memory_order_acquire);
  if (fd < 0) {
    return false;
  }

  uint8_t buf[1024];
  bool read_any = false;
  for (;;) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n > 0) {
      parser_.Feed({buf, static_cast<size_t>(n)});
      read_any = true;
      continue;
    }
    if (n == 0) {
      // If this read batch already queued complete RSP events (for example a
      // final `$k#6b` or `$c#63` sent right before the client closed its socket),
      // let the caller drain those events first; the subsequent read will see
      // EOF again and close the client cleanly.
      if (read_any && parser_.HasPendingEvents()) {
        return true;
      }

      // Peer performed orderly shutdown.
      CloseClient(clear_breakpoints);
      if (out_disconnected != nullptr) {
        *out_disconnected = true;
      }
      return false;
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      return true;
    }

    if (read_any && parser_.HasPendingEvents()) {
      return true;
    }

    // Fatal socket error: tear down client cleanly without terminating guest.
    CloseClient(clear_breakpoints);
    if (out_disconnected != nullptr) {
      *out_disconnected = true;
    }
    return false;
  }
}

bool GdbStub::SendAll(std::string_view data, const std::function<bool()>& should_abort,
                      bool clear_breakpoints_on_error, bool* out_disconnected) {
  const int fd = client_fd_.load(std::memory_order_acquire);
  if (fd < 0) {
    return false;
  }

  int send_flags = 0;
#if defined(MSG_NOSIGNAL)
  send_flags |= MSG_NOSIGNAL;
#endif

  size_t sent = 0;
  while (sent < data.size()) {
    if (should_abort && should_abort()) {
      return false;
    }
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, send_flags);
    if (n > 0) {
      sent += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      struct pollfd pfd{};
      pfd.fd = fd;
      pfd.events = POLLOUT;
      (void)::poll(&pfd, 1, kPollSliceMs);
      continue;
    }
    CloseClient(clear_breakpoints_on_error);
    if (out_disconnected != nullptr) {
      *out_disconnected = true;
    }
    return false;
  }

  return true;
}

bool GdbStub::SendPacket(std::string_view payload, const std::function<bool()>& should_abort) {
  last_sent_frame_ = gdb::EncodePacket(payload);
  return SendAll(last_sent_frame_, should_abort);
}

std::string GdbStub::FormatStopReply(GdbStopReason reason, uint32_t stop_hart, int exit_code,
                                     Addr watch_addr) const {
  const std::string tid = FormatThreadId(ClampHart(stop_hart));
  switch (reason) {
    case GdbStopReason::SW_BREAK:
      return fmt::format("T05swbreak:;thread:{};", tid);
    case GdbStopReason::HW_BREAK:
      return fmt::format("T05hwbreak:;thread:{};", tid);
    case GdbStopReason::WATCH_WRITE:
      return fmt::format("T05watch:{:x};thread:{};", watch_addr, tid);
    case GdbStopReason::WATCH_READ:
      return fmt::format("T05rwatch:{:x};thread:{};", watch_addr, tid);
    case GdbStopReason::WATCH_ACCESS:
      return fmt::format("T05awatch:{:x};thread:{};", watch_addr, tid);
    case GdbStopReason::INTERRUPT:
      // Preserve exact `"S02"` reply on single-hart targets; include `thread:<tid>;`
      // on multi-hart targets so GDB immediately focuses the interrupted hart.
      if (target_.HartCount() <= 1U) {
        return "S02";
      }
      return fmt::format("T02thread:{};", tid);
    case GdbStopReason::EXITED:
      return fmt::format("W{:02x}", static_cast<unsigned>(exit_code) & 0xFFU);
    case GdbStopReason::TRAP:
    case GdbStopReason::NONE:
      return fmt::format("T05thread:{};", tid);
  }
  return fmt::format("T05thread:{};", tid);
}

bool GdbStub::DrainRunningEvents(bool clear_breakpoints, bool* out_disconnected) {
  while (const auto ev = parser_.PopEvent()) {
    if (ev->kind == gdb::RspEventKind::INTERRUPT) {
      return true;
    }
    if (ev->kind == gdb::RspEventKind::NACK && !last_sent_frame_.empty()) {
      (void)SendAll(last_sent_frame_, {}, clear_breakpoints, out_disconnected);
    }
  }
  return false;
}

bool GdbStub::PollRunningImpl(bool clear_breakpoints, bool* out_disconnected) {
  if (out_disconnected != nullptr) {
    *out_disconnected = false;
  }

  if (client_fd_.load(std::memory_order_acquire) < 0) {
    // Accept a late-connecting client (`--gdb-nowait` or after detach) and halt
    // the guest immediately so the debugger gets control.
    return TryAcceptClient();
  }

  // Drain events already buffered in `parser_` (e.g., pipelined `$c#63\x03`
  // read in a single `recv()`) before consulting kernel socket readiness.
  if (DrainRunningEvents(clear_breakpoints, out_disconnected)) {
    return true;
  }

  const int fd = client_fd_.load(std::memory_order_acquire);
  if (fd < 0) {
    return false;
  }

  struct pollfd pfd{};
  pfd.fd = fd;
  pfd.events = POLLIN;
  if (::poll(&pfd, 1, 0) <= 0) {
    return false;
  }

  if (!ReadClientNonBlocking(clear_breakpoints, out_disconnected)) {
    return false;
  }

  return DrainRunningEvents(clear_breakpoints, out_disconnected);
}

bool GdbStub::PollRunning() {
  return PollRunningImpl(/*clear_breakpoints=*/true, nullptr);
}

bool GdbStub::PollRunningDeferredDisconnect(bool& out_disconnected) {
  return PollRunningImpl(/*clear_breakpoints=*/false, &out_disconnected);
}

void GdbStub::NotifyExit(int exit_code) {
  if (client_fd_.load(std::memory_order_acquire) >= 0) {
    (void)SendPacket(FormatStopReply(GdbStopReason::EXITED, stop_hart_, exit_code));
  }
}

GdbResumeRequest GdbStub::ServeUntilResume(GdbStopReason stop_reason, uint32_t stop_hart,
                                           int exit_code, const std::function<bool()>& should_abort,
                                           Addr watch_addr) {
  stop_hart_ = ClampHart(stop_hart);
  general_hart_ = stop_hart_;
  continue_hart_.reset();
  stop_watch_addr_ = watch_addr;

  // Block waiting for a client if none is connected yet (e.g., default entry pause).
  while (client_fd_.load(std::memory_order_acquire) < 0) {
    if (should_abort && should_abort()) {
      return {GdbAction::KILL, stop_hart_};
    }
    if (listen_fd_ < 0) {
      return {GdbAction::DETACH, stop_hart_};
    }

    struct pollfd pfd{};
    pfd.fd = listen_fd_;
    pfd.events = POLLIN;
    if (::poll(&pfd, 1, kPollSliceMs) > 0) {
      if (TryAcceptClient()) {
        // Preserve the caller's `stop_hart_` and `stop_watch_addr_` across initial accept.
        stop_hart_ = ClampHart(stop_hart);
        general_hart_ = stop_hart_;
        stop_watch_addr_ = watch_addr;
      }
    }
  }

  // Send a stop-reply packet only when transitioning from running/stepping to
  // stopped; freshly attached clients query `?` after handshake instead.
  if (fresh_connect_) {
    fresh_connect_ = false;
  } else if (stop_reason != GdbStopReason::NONE) {
    if (!SendPacket(FormatStopReply(stop_reason, stop_hart_, exit_code, stop_watch_addr_),
                    should_abort)) {
      return {(should_abort && should_abort()) ? GdbAction::KILL : GdbAction::DETACH, stop_hart_};
    }
  }

  for (;;) {
    if (should_abort && should_abort()) {
      return {GdbAction::KILL, stop_hart_};
    }

    // Drain any buffered events before blocking in `poll()`.
    while (const auto ev = parser_.PopEvent()) {
      switch (ev->kind) {
        case gdb::RspEventKind::ACK:
          break;

        case gdb::RspEventKind::NACK:
          if (!last_sent_frame_.empty() && !SendAll(last_sent_frame_, should_abort)) {
            return {(should_abort && should_abort()) ? GdbAction::KILL : GdbAction::DETACH,
                    stop_hart_};
          }
          break;

        case gdb::RspEventKind::BAD_CHECKSUM:
          if (!no_ack_mode_ && !SendAll("-", should_abort)) {
            return {(should_abort && should_abort()) ? GdbAction::KILL : GdbAction::DETACH,
                    stop_hart_};
          }
          break;

        case gdb::RspEventKind::INTERRUPT:
          // Already stopped: report interrupt stop reply so client stays synchronized.
          if (!SendPacket(FormatStopReply(GdbStopReason::INTERRUPT, stop_hart_, exit_code),
                          should_abort)) {
            return {(should_abort && should_abort()) ? GdbAction::KILL : GdbAction::DETACH,
                    stop_hart_};
          }
          break;

        case gdb::RspEventKind::PACKET: {
          if (!no_ack_mode_ && !SendAll("+", should_abort)) {
            return {(should_abort && should_abort()) ? GdbAction::KILL : GdbAction::DETACH,
                    stop_hart_};
          }

          GdbResumeRequest req{};
          bool send_reply = true;
          const std::string reply =
              DispatchPacket(ev->payload, stop_reason, exit_code, req, send_reply);

          if (send_reply && !SendPacket(reply, should_abort)) {
            return {(should_abort && should_abort()) ? GdbAction::KILL : GdbAction::DETACH,
                    stop_hart_};
          }

          if (req.action == GdbAction::DETACH) {
            CloseClient(/*clear_breakpoints=*/true);
            return req;
          }
          if (req.action == GdbAction::KILL) {
            CloseClient(/*clear_breakpoints=*/true);
            return req;
          }
          if (req.action != GdbAction::NONE) {
            return req;
          }
          break;
        }
      }
    }

    const int fd = client_fd_.load(std::memory_order_acquire);
    if (fd < 0) {
      return {GdbAction::DETACH, stop_hart_};
    }

    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    const int ready = ::poll(&pfd, 1, kPollSliceMs);
    if (ready < 0) {
      if (errno == EINTR) {
        continue;
      }
      CloseClient(/*clear_breakpoints=*/true);
      return {GdbAction::DETACH, stop_hart_};
    }
    if (ready > 0) {
      if (!ReadClientNonBlocking(/*clear_breakpoints=*/true)) {
        return {GdbAction::DETACH, stop_hart_};
      }
    }
  }
}

std::string GdbStub::HandlePacketForTest(std::string_view payload, GdbStopReason current_stop,
                                         GdbResumeRequest& out_req, uint32_t stop_hart,
                                         Addr watch_addr) {
  stop_hart_ = ClampHart(stop_hart);
  stop_watch_addr_ = watch_addr;
  out_req = GdbResumeRequest{};
  bool send_reply = true;
  const std::string reply = DispatchPacket(payload, current_stop, 0, out_req, send_reply);
  return send_reply ? reply : "";
}

std::string GdbStub::HandlePacketForTest(std::string_view payload, GdbStopReason current_stop,
                                         GdbAction& out_action) {
  GdbResumeRequest req{};
  const std::string reply = HandlePacketForTest(payload, current_stop, req, stop_hart_);
  out_action = req.action;
  return reply;
}

std::string GdbStub::DispatchPacket(std::string_view payload, GdbStopReason stop_reason,
                                    int exit_code, GdbResumeRequest& out_req, bool& send_reply) {
  out_req = GdbResumeRequest{};
  send_reply = true;

  if (payload.empty()) {
    return "";
  }

  if (payload == "?") {
    return FormatStopReply(stop_reason, stop_hart_, exit_code, stop_watch_addr_);
  }
  if (payload == "QStartNoAckMode") {
    no_ack_mode_ = true;
    return "OK";
  }
  if (payload == "g") {
    return HandleReadAllRegs();
  }
  if (payload[0] == 'G') {
    return HandleWriteAllRegs(payload.substr(1U));
  }
  if (payload[0] == 'p') {
    return HandleReadOneReg(payload.substr(1U));
  }
  if (payload[0] == 'P') {
    return HandleWriteOneReg(payload.substr(1U));
  }
  if (payload[0] == 'm') {
    return HandleReadMemory(payload.substr(1U));
  }
  if (payload[0] == 'M') {
    return HandleWriteMemoryHex(payload.substr(1U));
  }
  if (payload[0] == 'X') {
    return HandleWriteMemoryBinary(payload.substr(1U));
  }
  if (payload[0] == 'Z') {
    return HandleBreakpoint(payload, /*insert=*/true);
  }
  if (payload[0] == 'z') {
    return HandleBreakpoint(payload, /*insert=*/false);
  }
  if (payload[0] == 'H') {
    return HandleThreadSelect(payload);
  }
  if (payload[0] == 'T') {
    return HandleThreadAlive(payload.substr(1U));
  }
  if (payload[0] == 'c' || payload[0] == 's') {
    const uint32_t target_hart = continue_hart_.value_or(stop_hart_);
    if (payload.size() > 1U) {
      uint64_t new_pc = 0;
      if (!gdb::ParseHexU64(payload.substr(1U), new_pc)) {
        return "E01";
      }
      uint8_t pc_bytes[8];
      for (size_t i = 0; i < 8U; ++i) {
        pc_bytes[i] = static_cast<uint8_t>((new_pc >> (i * 8U)) & 0xFFULL);
      }
      (void)target_.WriteReg(target_hart, kGdbRegPc, pc_bytes);
    }
    out_req = {(payload[0] == 's') ? GdbAction::STEP : GdbAction::CONTINUE, target_hart};
    send_reply = false;
    return "";
  }
  if (payload.starts_with("vCont")) {
    return HandleVCont(payload, out_req, send_reply);
  }
  if (payload[0] == 'q') {
    return HandleQuery(payload);
  }
  if (payload == "D" || payload.starts_with("D;")) {
    target_.ClearAllBreakpoints();
    out_req = {GdbAction::DETACH, stop_hart_};
    return "OK";
  }
  if (payload == "k" || payload.starts_with("vKill")) {
    target_.ClearAllBreakpoints();
    out_req = {GdbAction::KILL, stop_hart_};
    send_reply = false;
    return "";
  }

  // Per RSP spec, unrecognized commands must receive an empty `$#00` reply.
  return "";
}

std::string GdbStub::HandleThreadSelect(std::string_view payload) {
  if (payload.size() < 3U || (payload[1] != 'g' && payload[1] != 'c')) {
    return "E01";
  }

  std::optional<uint32_t> parsed_hart;
  if (!ParseThreadId(payload.substr(2U), target_.HartCount(), /*allow_special=*/true,
                     parsed_hart)) {
    return "E01";
  }

  if (payload[1] == 'g') {
    general_hart_ = parsed_hart.value_or(stop_hart_);
  } else {
    continue_hart_ = parsed_hart;
  }
  return "OK";
}

std::string GdbStub::HandleThreadAlive(std::string_view tid_hex) const {
  std::optional<uint32_t> parsed_hart;
  if (!ParseThreadId(tid_hex, target_.HartCount(), /*allow_special=*/false, parsed_hart)) {
    return "E01";
  }
  return "OK";
}

std::string GdbStub::HandleThreadExtraInfo(std::string_view tid_hex) const {
  std::optional<uint32_t> parsed_hart;
  if (!ParseThreadId(tid_hex, target_.HartCount(), /*allow_special=*/false, parsed_hart) ||
      !parsed_hart.has_value()) {
    return "E01";
  }

  const std::string info = target_.ThreadExtraInfo(*parsed_hart);
  return gdb::BytesToHex(
      std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(info.data()), info.size()));
}

std::string GdbStub::HandleQuery(std::string_view payload) {
  if (payload.starts_with("qSupported")) {
    return "PacketSize=4096;QStartNoAckMode+;qXfer:features:read+;swbreak+;hwbreak+;"
           "vContSupported+";
  }
  if (payload.starts_with("qXfer:features:read:")) {
    return HandleXferFeatures(payload.substr(std::string_view("qXfer:features:read:").size()));
  }
  if (payload == "qAttached" || payload.starts_with("qAttached:")) {
    return "1";
  }
  if (payload == "qC") {
    return fmt::format("QC{}", FormatThreadId(general_hart_));
  }
  if (payload == "qfThreadInfo") {
    const uint32_t count = std::max<uint32_t>(1U, target_.HartCount());
    std::string reply = "m";
    for (uint32_t h = 0U; h < count; ++h) {
      if (h > 0U) {
        reply.push_back(',');
      }
      reply.append(FormatThreadId(h));
    }
    return reply;
  }
  if (payload == "qsThreadInfo") {
    return "l";
  }
  if (payload.starts_with("qThreadExtraInfo,")) {
    return HandleThreadExtraInfo(payload.substr(std::string_view("qThreadExtraInfo,").size()));
  }
  return "";
}

std::string GdbStub::HandleXferFeatures(std::string_view args) {
  std::string_view annex;
  std::string_view range;
  if (!SplitOnce(args, ':', annex, range)) {
    return "E00";
  }

  const auto doc_it = xml_docs_.find(std::string(annex));
  if (doc_it == xml_docs_.end()) {
    return "E00";
  }

  std::string_view off_hex;
  std::string_view len_hex;
  if (!SplitOnce(range, ',', off_hex, len_hex)) {
    return "E00";
  }

  uint64_t offset = 0;
  uint64_t length = 0;
  if (!gdb::ParseHexU64(off_hex, offset) || !gdb::ParseHexU64(len_hex, length)) {
    return "E00";
  }

  const std::string& doc = doc_it->second;
  if (offset >= doc.size()) {
    return "l";
  }

  // Cap escaped binary data to both the caller's requested `length` and our
  // advertised `PacketSize=4096` (`4096 - 4` framing bytes - `1` prefix byte = 4091),
  // walking raw bytes so binary escaping (`#`, `$`, `}`, `*` -> 2 bytes) never
  // inflates the reply past the wire limit or splits an escape sequence.
  constexpr uint64_t kMaxXferDataBytes = 4096ULL - 4ULL - 1ULL;
  const size_t max_escaped_data =
      static_cast<size_t>(std::min<uint64_t>(length, kMaxXferDataBytes));

  std::string reply;
  reply.reserve(max_escaped_data + 1U);
  reply.push_back('m');

  size_t raw_pos = static_cast<size_t>(offset);
  while (raw_pos < doc.size()) {
    const char ch = doc[raw_pos];
    const bool needs_escape = (ch == '#' || ch == '$' || ch == '}' || ch == '*');
    const size_t wire_cost = needs_escape ? 2U : 1U;
    if ((reply.size() - 1U) + wire_cost > max_escaped_data) {
      break;
    }

    if (needs_escape) {
      reply.push_back('}');
      reply.push_back(static_cast<char>(static_cast<uint8_t>(ch) ^ 0x20U));
    } else {
      reply.push_back(ch);
    }
    ++raw_pos;
  }

  reply[0] = (raw_pos >= doc.size()) ? 'l' : 'm';
  return reply;
}

std::string GdbStub::HandleReadAllRegs() {
  std::string out;
  out.reserve(kGdbRegCountCore * 16U);

  std::vector<uint8_t> reg_bytes;
  for (uint32_t i = 0; i < kGdbRegCountCore; ++i) {
    reg_bytes.clear();
    if (!target_.ReadReg(general_hart_, i, reg_bytes)) {
      return "E00";
    }
    out.append(gdb::BytesToHex(reg_bytes));
  }
  return out;
}

std::string GdbStub::HandleWriteAllRegs(std::string_view hex) {
  std::vector<uint8_t> bytes;
  if (!gdb::HexToBytes(hex, bytes) || bytes.size() != kGdbRegCountCore * 8U) {
    return "E01";
  }

  // Snapshot original register values first so a mid-loop write failure can
  // roll back earlier mutations instead of leaving core registers half-updated.
  std::array<std::vector<uint8_t>, kGdbRegCountCore> saved_regs;
  for (uint32_t i = 0; i < kGdbRegCountCore; ++i) {
    if (!target_.ReadReg(general_hart_, i, saved_regs[i])) {
      return "E01";
    }
  }

  for (uint32_t i = 0; i < kGdbRegCountCore; ++i) {
    const std::span<const uint8_t> slice(bytes.data() + static_cast<size_t>(i) * 8U, 8U);
    if (!target_.WriteReg(general_hart_, i, slice)) {
      for (uint32_t j = 0; j < i; ++j) {
        (void)target_.WriteReg(general_hart_, j, saved_regs[j]);
      }
      return "E01";
    }
  }
  return "OK";
}

std::string GdbStub::HandleReadOneReg(std::string_view hex_reg) {
  uint64_t regnum = 0;
  if (!gdb::ParseHexU64(hex_reg, regnum) || regnum > 0xFFFF'FFFFULL) {
    return "E00";
  }

  std::vector<uint8_t> bytes;
  if (!target_.ReadReg(general_hart_, static_cast<uint32_t>(regnum), bytes)) {
    return "E00";
  }
  return gdb::BytesToHex(bytes);
}

std::string GdbStub::HandleWriteOneReg(std::string_view args) {
  std::string_view reg_hex;
  std::string_view val_hex;
  if (!SplitOnce(args, '=', reg_hex, val_hex)) {
    return "E01";
  }

  uint64_t regnum = 0;
  std::vector<uint8_t> bytes;
  if (!gdb::ParseHexU64(reg_hex, regnum) || regnum > 0xFFFF'FFFFULL ||
      !gdb::HexToBytes(val_hex, bytes)) {
    return "E01";
  }

  return target_.WriteReg(general_hart_, static_cast<uint32_t>(regnum), bytes) ? "OK" : "E01";
}

std::string GdbStub::HandleReadMemory(std::string_view args) {
  std::string_view addr_hex;
  std::string_view len_hex;
  if (!SplitOnce(args, ',', addr_hex, len_hex)) {
    return "E01";
  }

  uint64_t addr = 0;
  uint64_t len = 0;
  if (!gdb::ParseHexU64(addr_hex, addr) || !gdb::ParseHexU64(len_hex, len)) {
    return "E01";
  }
  if (len > kMaxMemoryReadBytes) {
    return "E01";
  }

  std::vector<uint8_t> bytes;
  if (!target_.ReadMemory(general_hart_, addr, static_cast<size_t>(len), bytes)) {
    return "E14";
  }
  return gdb::BytesToHex(bytes);
}

std::string GdbStub::HandleWriteMemoryHex(std::string_view args) {
  std::string_view header;
  std::string_view hex_data;
  if (!SplitOnce(args, ':', header, hex_data)) {
    return "E01";
  }

  std::string_view addr_hex;
  std::string_view len_hex;
  if (!SplitOnce(header, ',', addr_hex, len_hex)) {
    return "E01";
  }

  uint64_t addr = 0;
  uint64_t len = 0;
  std::vector<uint8_t> bytes;
  if (!gdb::ParseHexU64(addr_hex, addr) || !gdb::ParseHexU64(len_hex, len) ||
      !gdb::HexToBytes(hex_data, bytes) || bytes.size() != len) {
    return "E01";
  }

  return target_.WriteMemory(general_hart_, addr, bytes) ? "OK" : "E14";
}

std::string GdbStub::HandleWriteMemoryBinary(std::string_view args) {
  std::string_view header;
  std::string_view raw_escaped;
  if (!SplitOnce(args, ':', header, raw_escaped)) {
    return "E01";
  }

  std::string_view addr_hex;
  std::string_view len_hex;
  if (!SplitOnce(header, ',', addr_hex, len_hex)) {
    return "E01";
  }

  uint64_t addr = 0;
  uint64_t len = 0;
  if (!gdb::ParseHexU64(addr_hex, addr) || !gdb::ParseHexU64(len_hex, len)) {
    return "E01";
  }

  // GDB sends `X<addr>,0:` to probe binary-write support.
  if (len == 0U) {
    return "OK";
  }

  std::string unescaped;
  if (!gdb::UnescapeBinary(raw_escaped, unescaped) || unescaped.size() != len) {
    return "E01";
  }

  const std::span<const uint8_t> data(reinterpret_cast<const uint8_t*>(unescaped.data()),
                                      unescaped.size());
  return target_.WriteMemory(general_hart_, addr, data) ? "OK" : "E14";
}

std::string GdbStub::HandleBreakpoint(std::string_view payload, bool insert) {
  if (payload.size() < 4U || payload[2] != ',') {
    return "E01";
  }

  const char type = payload[1];
  if (type < '0' || type > '4') {
    return "";
  }

  std::string_view addr_hex;
  std::string_view kind_and_rest;
  if (!SplitOnce(payload.substr(3U), ',', addr_hex, kind_and_rest)) {
    return "E01";
  }

  uint64_t addr = 0;
  if (!gdb::ParseHexU64(addr_hex, addr)) {
    return "E01";
  }

  if (type == '0' || type == '1') {
    const bool is_hw = (type == '1');
    const bool ok =
        insert ? target_.AddBreakpoint(addr, is_hw) : target_.RemoveBreakpoint(addr, is_hw);
    return ok ? "OK" : "E01";
  }

  // Watchpoints (`Z2` write, `Z3` read, `Z4` access): `kind` encodes the
  // watched byte length in hex (strip any optional `;...` condition suffix).
  std::string_view kind_hex = kind_and_rest;
  std::string_view extra;
  if (SplitOnce(kind_and_rest, ';', kind_hex, extra)) {
    // Target-side conditional expressions are not evaluated; accept length prefix.
  }

  uint64_t len = 0;
  if (!gdb::ParseHexU64(kind_hex, len) || len == 0ULL) {
    return "E01";
  }

  const WatchpointType wp_type = (type == '2')   ? WatchpointType::WRITE
                                 : (type == '3') ? WatchpointType::READ
                                                 : WatchpointType::ACCESS;
  const bool ok = insert ? target_.AddWatchpoint(addr, len, wp_type)
                         : target_.RemoveWatchpoint(addr, len, wp_type);
  return ok ? "OK" : "E01";
}

std::string GdbStub::HandleVCont(std::string_view payload, GdbResumeRequest& out_req,
                                 bool& send_reply) {
  if (payload == "vCont?") {
    return "vCont;c;C;s;S";
  }

  if (!payload.starts_with("vCont;")) {
    return "";
  }

  // Parse and validate every semicolon-delimited action clause (`<act>[:<tid>]`).
  // Matching QEMU's all-stop `gdbstub`, the first `s`/`S` clause (for example,
  // GNU GDB's default `vCont;s:2;c` on `stepi`) single-steps that target hart
  // while siblings stay paused; otherwise the first `c`/`C` resumes all harts.
  std::string_view rest = payload.substr(6U);
  if (rest.empty()) {
    return "E01";
  }

  std::optional<uint32_t> first_step_hart;
  std::optional<uint32_t> first_cont_hart;
  bool saw_stop = false;

  while (!rest.empty()) {
    std::string_view clause;
    std::string_view next;
    if (SplitOnce(rest, ';', clause, next)) {
      rest = next;
    } else {
      clause = rest;
      rest = {};
    }

    if (clause.empty()) {
      return "E01";
    }

    std::string_view act = clause;
    std::optional<uint32_t> clause_hart;
    std::string_view tid_part;
    if (SplitOnce(clause, ':', act, tid_part)) {
      if (!ParseThreadId(tid_part, target_.HartCount(), /*allow_special=*/true, clause_hart)) {
        return "E01";
      }
    }

    if (act.empty()) {
      return "E01";
    }

    const char cmd = act[0];
    const bool valid_no_sig = (cmd == 'c' || cmd == 's' || cmd == 't') && act.size() == 1U;
    const bool valid_with_sig =
        (cmd == 'C' || cmd == 'S') && act.size() == 3U && IsHexDigit(act[1]) && IsHexDigit(act[2]);
    if (!valid_no_sig && !valid_with_sig) {
      return "E01";
    }

    const uint32_t resolved_hart = clause_hart.value_or(stop_hart_);
    if ((cmd == 's' || cmd == 'S') && !first_step_hart.has_value()) {
      first_step_hart = resolved_hart;
    } else if ((cmd == 'c' || cmd == 'C') && !first_cont_hart.has_value()) {
      first_cont_hart = resolved_hart;
    } else if (cmd == 't') {
      saw_stop = true;
    }
  }

  if (first_step_hart.has_value()) {
    out_req = {GdbAction::STEP, *first_step_hart};
    send_reply = false;
    return "";
  }
  if (first_cont_hart.has_value()) {
    out_req = {GdbAction::CONTINUE, *first_cont_hart};
    send_reply = false;
    return "";
  }
  if (saw_stop) {
    return "OK";
  }

  return "";
}

}  // namespace prism
