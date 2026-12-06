#pragma once

// =============================================================================
// machine/host_console.hpp — Host Terminal, Stdin Polling, & SIGINT Session
// =============================================================================
//
// Isolates all host-OS interactive console concerns from `Machine` and
// `SmpCoordinator`:
//   - RAII terminal `Session` disabling canonical line buffering & host echo
//     when stdin is an interactive TTY (leaving piped/headless runs untouched)
//     and installing/restoring the `SIGINT` handler cleanly.
//   - QEMU-style `Ctrl-A` escape state machine (`Ctrl-A x`/`X` exits cleanly,
//     `Ctrl-A Ctrl-A` forwards literal `0x01`, `Ctrl-A <c>` forwards both).
//   - Multiplexed `poll()` (`PollWithExtraFd`) combining `stdin` and an
//     optional extra descriptor (such as the GDB stub socket) in one wait.
//   - `EINTR`-safe byte-at-a-time stdout writer for the default UART TX sink.
//
// HEADER HYGIENE: keeps all POSIX `<termios.h>`, `<poll.h>`, `<signal.h>`, and
// `<unistd.h>` includes strictly inside `host_console.cpp`.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

namespace prism {

// Result of a multiplexed console poll over `stdin` and an optional extra fd.
struct ConsolePollResult {
  bool exit_requested = false;  // Interactive `Ctrl-A x` received on TTY stdin.
  bool extra_fd_ready = false;  // Optional `extra_fd` signaled `POLLIN`/`POLLHUP`/`POLLERR`.
  bool rx_received = false;     // At least one byte was delivered to the RX callback.
};

// Encapsulates host console input/output, raw TTY lifecycle, and `SIGINT` state.
class HostConsole {
 public:
  // RAII scope activating raw TTY mode and `SIGINT` capture for the duration of
  // a `Machine::Run()` invocation, restoring previous OS state on destruction.
  // Lifetime requirement: a `Session` must not outlive its owning `HostConsole`.
  class Session {
   public:
    ~Session();

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    Session(Session&&) noexcept;
    Session& operator=(Session&&) noexcept;

    bool TtyActive() const noexcept;

   private:
    friend class HostConsole;
    struct Impl;

    explicit Session(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
  };

  // Constructs a console bound to `stdin_fd` (default POSIX `STDIN_FILENO = 0`).
  explicit HostConsole(bool enable_stdin = true, int stdin_fd = 0) noexcept;
  ~HostConsole() = default;

  HostConsole(const HostConsole&) = delete;
  HostConsole& operator=(const HostConsole&) = delete;

  // Starts a run session: clears prior EOF, `Ctrl-A`, and `SIGINT` state, and
  // enters raw terminal mode if `enable_stdin` is true and `stdin_fd_` is a TTY.
  Session BeginSession();

  // Returns `true` if `SIGINT` (or a test-injected interrupt) has been observed.
  bool SigintReceived() const noexcept;

  // Resets the console's run-scoped interrupt/EOF/escape state.
  void ResetRunState() noexcept;

  // Test hook allowing deterministic interrupt simulation without OS signals.
  void TriggerInterruptForTest() noexcept;

  // Returns `true` while stdin polling is enabled and EOF/error has not occurred.
  bool CanPollStdin() const noexcept {
    return enable_stdin_ && !stdin_eof_.load(std::memory_order_acquire);
  }

  // Returns `true` while an active `Session` holds `stdin_fd_` in raw TTY mode.
  bool TtyActive() const noexcept { return tty_active_.load(std::memory_order_acquire); }

  // Feeds raw bytes through the `Ctrl-A` escape decoder and forwards payload
  // bytes to `on_rx_byte`. Returns `true` iff `Ctrl-A x`/`X` exit was requested.
  bool ProcessInputBytes(std::span<const uint8_t> bytes, bool tty_active,
                         const std::function<void(uint8_t)>& on_rx_byte);

  // Polls `stdin_fd_` up to `timeout_ms` milliseconds and feeds available bytes
  // to `on_rx_byte`. Returns `true` iff `Ctrl-A x` exit was requested.
  bool PollStdin(int timeout_ms, const std::function<void(uint8_t)>& on_rx_byte);

  // Multiplexes `stdin_fd_` (when `CanPollStdin()`) and `extra_fd` (when >= 0)
  // in a single OS poll call.
  ConsolePollResult PollWithExtraFd(int extra_fd, int timeout_ms,
                                    const std::function<void(uint8_t)>& on_rx_byte);

  // Writes a single byte to host stdout, retrying automatically on `EINTR`.
  static void WriteStdoutByte(uint8_t byte) noexcept;

 private:
  bool ReadReadyStdin(const std::function<void(uint8_t)>& on_rx_byte, bool& rx_received);

  bool enable_stdin_ = true;
  int stdin_fd_ = 0;

  std::atomic<bool> stdin_eof_{false};
  std::atomic<bool> tty_active_{false};
  std::atomic<bool> test_sigint_{false};
  bool ctrl_a_pending_ = false;
};

}  // namespace prism
