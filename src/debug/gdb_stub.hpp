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

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

#include <spdlog/logger.h>

#include "core/status.hpp"
#include "debug/gdb_rsp.hpp"
#include "debug/gdb_target.hpp"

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
  bool HasClient() const noexcept { return client_fd_ >= 0; }

  // Returns the socket fd to include in `poll()` during `WFI` idle waits
  // (`client_fd_` when connected, otherwise `listen_fd_`, or `-1` if unbound).
  int PollFd() const noexcept { return (client_fd_ >= 0) ? client_fd_ : listen_fd_; }

  // Non-blocking poll invoked while the guest is running:
  //   - If no client is connected, accepts a pending connection and returns
  //     `true` so the guest pauses immediately for the newly attached client.
  //   - If a client is connected, drains incoming bytes; returns `true` iff an
  //     asynchronous `Ctrl-C` (`0x03`) interrupt was received.
  bool PollRunning();

  // Blocks until the client issues a resume/step/detach/kill command (or
  // `should_abort()` becomes `true`, e.g., host `SIGINT`).
  GdbAction ServeUntilResume(GdbStopReason stop_reason, int exit_code,
                             const std::function<bool()>& should_abort);

  // Sends an exit reply (`W<exit_code>`) if a client is currently connected.
  void NotifyExit(int exit_code);

  // Directly dispatches one RSP packet payload without sockets (for unit tests).
  std::string HandlePacketForTest(std::string_view payload, GdbStopReason current_stop,
                                  GdbAction& out_action);

 private:
  GdbStub(int listen_fd, uint16_t bound_port, GdbTarget& target,
          std::shared_ptr<spdlog::logger> logger);

  void BuildXmlDocuments();
  bool TryAcceptClient();
  void CloseClient(bool clear_breakpoints);
  bool ReadClientNonBlocking();
  bool DrainRunningEvents();
  bool SendAll(std::string_view data, const std::function<bool()>& should_abort = {});
  bool SendPacket(std::string_view payload, const std::function<bool()>& should_abort = {});
  std::string FormatStopReply(GdbStopReason reason, int exit_code) const;
  std::string DispatchPacket(std::string_view payload, GdbStopReason stop_reason, int exit_code,
                             GdbAction& out_action, bool& send_reply);

  std::string HandleQuery(std::string_view payload);
  std::string HandleXferFeatures(std::string_view args);
  std::string HandleReadAllRegs();
  std::string HandleWriteAllRegs(std::string_view hex);
  std::string HandleReadOneReg(std::string_view hex_reg);
  std::string HandleWriteOneReg(std::string_view args);
  std::string HandleReadMemory(std::string_view args);
  std::string HandleWriteMemoryHex(std::string_view args);
  std::string HandleWriteMemoryBinary(std::string_view args);
  std::string HandleBreakpoint(std::string_view payload, bool insert);
  std::string HandleVCont(std::string_view payload, GdbAction& out_action, bool& send_reply);

  GdbTarget& target_;
  std::shared_ptr<spdlog::logger> logger_;

  int listen_fd_ = -1;
  int client_fd_ = -1;
  uint16_t bound_port_ = 0;

  bool no_ack_mode_ = false;
  bool fresh_connect_ = false;

  gdb::RspParser parser_;
  std::string last_sent_frame_;
  std::unordered_map<std::string, std::string> xml_docs_;
};

}  // namespace prism
