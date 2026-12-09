#pragma once

// =============================================================================
// debug/gdb_stub.hpp — TCP GDB Remote Serial Protocol (RSP) Server
// =============================================================================
//
// Implements a QEMU-compatible TCP GDB RSP server for `prism-rv`:
//   - Binds to `<port>` (defaults to `127.0.0.1:<port>`) or `<host>:<port>`,
//     supporting ephemeral port `0` for automated loopback tests.
//   - Serves dynamic XML target descriptions (`target.xml`,
//     `riscv-64bit-cpu.xml`, `riscv-64bit-fpu.xml`, `riscv-64bit-virtual.xml`,
//     `riscv-64bit-csr.xml`) generated from `GdbTarget::Isa()` and `CsrList()`.
//   - Exposes non-blocking `PollRunning()` and `PollFd()` for zero-busy-wait
//     `Ctrl-C` (`0x03`) / late-attach detection during both JIT execution and
//     `WFI` idle waits, plus blocking `ServeUntilResume()` while stopped.
//   - Guards against broken-pipe crashes (`SO_NOSIGPIPE` / `MSG_NOSIGNAL`) and
//     supports clean detach (`D`), kill (`k`), and client reconnection.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

#include "core/status.hpp"
#include "debug/gdb_rsp.hpp"
#include "debug/gdb_target.hpp"

// Forward-declared so `prism_debug` keeps `spdlog::spdlog` strictly PRIVATE
// without exposing spdlog headers to downstream targets. `Create(...)`, the
// constructor, and `~GdbStub()` are all defined out-of-line in `gdb_stub.cpp`.
namespace spdlog {
class logger;
}  // namespace spdlog

namespace prism {

// Single-connection TCP GDB Remote Serial Protocol server.
class GdbStub {
 public:
  // Creates and binds a listening TCP server from `listen_spec` (`<port>`,
  // `:<port>`, or `<host>:<port>`). Returns an error `Status` on invalid syntax
  // or socket bind/listen failure.
  static Result<std::unique_ptr<GdbStub>> Create(const std::string& listen_spec, GdbTarget& target,
                                                 std::shared_ptr<spdlog::logger> logger = nullptr);

  // Creates a socket-less instance solely for deterministic protocol unit tests.
  static std::unique_ptr<GdbStub> CreateForTest(GdbTarget& target);

  ~GdbStub();

  GdbStub(const GdbStub&) = delete;
  GdbStub& operator=(const GdbStub&) = delete;

  // Returns the bound TCP port (useful when `listen_spec` requested port `0`).
  uint16_t BoundPort() const noexcept { return bound_port_; }

  // Returns `true` when a GDB client TCP connection is currently active.
  bool HasClient() const noexcept { return client_fd_.load(std::memory_order_acquire) >= 0; }

  // Returns the socket fd watched by `IoEventLoop` during `WFI` idle waits
  // (`client_fd_` when connected, otherwise `listen_fd_`, or `-1` if unbound).
  int PollFd() const noexcept {
    // Load once into a local so concurrent `CloseClient()`/`TryAcceptClient()`
    // transitions cannot cause a torn check-then-use across two atomic reads.
    const int fd = client_fd_.load(std::memory_order_acquire);
    return (fd >= 0) ? fd : listen_fd_;
  }

  // Returns `true` when already-parsed RSP events remain buffered in `parser_`
  // (e.g., pipelined `$c#63\x03` received in a single `recv()`).
  bool HasPendingEvents() const noexcept { return parser_.HasPendingEvents(); }

  // Non-blocking poll invoked while the guest is running:
  //   - If no client is connected, accepts a pending connection and returns
  //     `true` so the guest pauses immediately for the newly attached client.
  //   - If a client is connected, drains incoming bytes; returns `true` iff an
  //     asynchronous `Ctrl-C` (`0x03`) interrupt was received.
  // Clears target breakpoints immediately on disconnect (suitable for
  // single-threaded / standalone callers).
  bool PollRunning();

  // Running-time poll variant for SMP callers: closes `client_fd_` on abrupt
  // disconnect WITHOUT calling `target_.ClearAllBreakpoints()` (sets
  // `out_disconnected = true` instead) so the caller can clear breakpoints and
  // flush `SharedTbStore` strictly inside a global safepoint.
  bool PollRunningDeferredDisconnect(bool& out_disconnected);

  // Blocks until the client issues a resume/step/detach/kill command (or
  // `should_abort()` becomes `true`, e.g., host `SIGINT`). `stop_hart` is the
  // 0-based guest hart index that caused `stop_reason`, and `watch_addr` is
  // the matched virtual address for `WATCH_{WRITE,READ,ACCESS}` stop replies.
  GdbResumeRequest ServeUntilResume(GdbStopReason stop_reason, uint32_t stop_hart, int exit_code,
                                    const std::function<bool()>& should_abort,
                                    Addr watch_addr = 0ULL);

  // Sends an exit reply (`W<exit_code>`) if a client is currently connected.
  void NotifyExit(int exit_code);

  // Directly dispatches one RSP packet payload without sockets (for unit tests).
  std::string HandlePacketForTest(std::string_view payload, GdbStopReason current_stop,
                                  GdbResumeRequest& out_req, uint32_t stop_hart = 0U,
                                  Addr watch_addr = 0ULL);
  std::string HandlePacketForTest(std::string_view payload, GdbStopReason current_stop,
                                  GdbAction& out_action);

 private:
  GdbStub(int listen_fd, uint16_t bound_port, GdbTarget& target,
          std::shared_ptr<spdlog::logger> logger);

  void BuildXmlDocuments();
  uint32_t ClampHart(uint32_t hart_id) const noexcept;
  bool TryAcceptClient();
  void CloseClient(bool clear_breakpoints);
  bool ReadClientNonBlocking(bool clear_breakpoints, bool* out_disconnected = nullptr);
  bool DrainRunningEvents(bool clear_breakpoints, bool* out_disconnected = nullptr);
  bool PollRunningImpl(bool clear_breakpoints, bool* out_disconnected);
  bool SendAll(std::string_view data, const std::function<bool()>& should_abort = {},
               bool clear_breakpoints_on_error = true, bool* out_disconnected = nullptr);
  bool SendPacket(std::string_view payload, const std::function<bool()>& should_abort = {});
  std::string FormatStopReply(GdbStopReason reason, uint32_t stop_hart, int exit_code,
                              Addr watch_addr = 0ULL) const;
  std::string DispatchPacket(std::string_view payload, GdbStopReason stop_reason, int exit_code,
                             GdbResumeRequest& out_req, bool& send_reply);

  std::string HandleQuery(std::string_view payload);
  std::string HandleXferFeatures(std::string_view args);
  std::string HandleThreadSelect(std::string_view payload);
  std::string HandleThreadAlive(std::string_view tid_hex) const;
  std::string HandleThreadExtraInfo(std::string_view tid_hex) const;
  std::string HandleReadAllRegs();
  std::string HandleWriteAllRegs(std::string_view hex);
  std::string HandleReadOneReg(std::string_view hex_reg);
  std::string HandleWriteOneReg(std::string_view args);
  std::string HandleReadMemory(std::string_view args);
  std::string HandleWriteMemoryHex(std::string_view args);
  std::string HandleWriteMemoryBinary(std::string_view args);
  std::string HandleBreakpoint(std::string_view payload, bool insert);
  std::string HandleVCont(std::string_view payload, GdbResumeRequest& out_req, bool& send_reply);

  GdbTarget& target_;
  std::shared_ptr<spdlog::logger> logger_;

  int listen_fd_ = -1;
  // Atomic so secondary harts polling `PollFd()`/`HasClient()` in `HandleWfiIdle()`
  // never data-race with Hart 0 accepting or closing client connections.
  std::atomic<int> client_fd_{-1};
  uint16_t bound_port_ = 0;

  bool no_ack_mode_ = false;
  bool fresh_connect_ = false;

  // All-stop multi-hart thread selectors (0-based guest hart indices) and
  // matched watchpoint address for the current stop (`?` status queries).
  uint32_t stop_hart_ = 0U;
  uint32_t general_hart_ = 0U;
  std::optional<uint32_t> continue_hart_;
  Addr stop_watch_addr_ = 0ULL;

  gdb::RspParser parser_;
  std::string last_sent_frame_;
  std::unordered_map<std::string, std::string> xml_docs_;
};

}  // namespace prism
