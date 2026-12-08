#pragma once

// =============================================================================
// machine/host_console.hpp — Host Terminal, Event-Loop Stdin, & Signal Session
// =============================================================================
//
// Isolates all host-OS interactive console concerns from `Machine` and
// `SmpCoordinator`:
//   - RAII terminal `Session` disabling canonical line buffering & host echo
//     when stdin is an interactive TTY (leaving piped/headless runs untouched)
//     and saving/restoring original stdin `fcntl(F_GETFL)` status flags so
//     `libuv`'s `O_NONBLOCK` never leaks back to the host shell or parent.
//   - Per-instance POSIX signal integration (`SIGINT` and `SIGWINCH`) via
//     `IoEventLoop::AddSignal` with zero process-global signal state.
//   - QEMU-style `Ctrl-A` escape state machine (`Ctrl-A x`/`X` exits cleanly,
//     `Ctrl-A Ctrl-A` forwards literal `0x01`, `Ctrl-A <c>` forwards both).
//   - Event-driven stdin attachment (`AttachToEventLoop` / `DetachFromEventLoop`)
//     registered on `IoEventLoop` (with a posted chunk-drain fallback for
//     non-pollable regular files and `/dev/null`) so CPU hart loops incur zero
//     stdin polling overhead and EOF/HUP transitions detach cleanly and wake
//     parked WFI harts.
//   - `EINTR`-safe byte-at-a-time stdout writer for the default UART TX sink.
//
// HEADER HYGIENE: keeps all POSIX `<termios.h>`, `<fcntl.h>`, `<signal.h>`,
// `<sys/ioctl.h>`, `<sys/stat.h>`, and `<unistd.h>` includes strictly inside
// `host_console.cpp`.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>

#include "io/io_event_loop.hpp"

namespace prism {

// Encapsulates host console input/output, raw TTY lifecycle, and `SIGINT` state.
class HostConsole {
 public:
  // RAII scope activating raw TTY mode (when interactive) and preserving
  // original stdin status flags (`F_GETFL`) for the duration of a
  // `Machine::Run()` invocation, restoring previous OS state on destruction.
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
  ~HostConsole();

  HostConsole(const HostConsole&) = delete;
  HostConsole& operator=(const HostConsole&) = delete;

  // Starts a run session: clears prior EOF, `Ctrl-A`, and `SIGINT` state,
  // records original stdin status flags, and enters raw terminal mode if
  // `enable_stdin` is true and `stdin_fd_` is a TTY.
  Session BeginSession();

  // Attaches `stdin_fd_` (and, when an interactive TTY session is active,
  // `SIGINT` and `SIGWINCH` watches via `IoEventLoop::AddSignal`) to `loop`.
  // Regular files and non-pollable fds (such as `/dev/null`) are drained via
  // posted chunks until EOF. If `stdin_fd_` is already closed at attach time,
  // marks EOF immediately without adding a watch.
  void AttachToEventLoop(IoEventLoop& loop, std::function<void(uint8_t)> on_rx_byte,
                         std::function<void()> on_exit_requested,
                         std::function<void()> on_eof_notify = {},
                         std::function<void(uint16_t cols, uint16_t rows)> on_resize = {});

  // Synchronously detaches active stdin and signal watches from `IoEventLoop`
  // and runs a loop-thread barrier so no callback or posted drain task can
  // touch `this` after return.
  void DetachFromEventLoop();

  // Queries current host terminal dimensions (`cols` x `rows`) via `TIOCGWINSZ`.
  // Returns `false` when `stdin_fd_` is not an interactive TTY or query fails.
  bool QueryTerminalSize(uint16_t& cols, uint16_t& rows) const noexcept;

  // Returns `true` if `SIGINT` (or a test-injected interrupt) has been observed.
  bool SigintReceived() const noexcept;

  // Resets the console's run-scoped interrupt/EOF/escape state.
  void ResetRunState() noexcept;

  // Test hook allowing deterministic interrupt simulation without OS signals.
  void TriggerInterruptForTest() noexcept;

  // Returns `true` while stdin input is enabled and EOF/error has not occurred.
  bool CanPollStdin() const noexcept {
    return enable_stdin_ && !stdin_eof_.load(std::memory_order_acquire);
  }

  // Returns `true` while an active `Session` holds `stdin_fd_` in raw TTY mode.
  bool TtyActive() const noexcept { return tty_active_.load(std::memory_order_acquire); }

  // Feeds raw bytes through the `Ctrl-A` escape decoder and forwards payload
  // bytes to `on_rx_byte`. Returns `true` iff `Ctrl-A x`/`X` exit was requested.
  bool ProcessInputBytes(std::span<const uint8_t> bytes, bool tty_active,
                         const std::function<void(uint8_t)>& on_rx_byte);

  // Writes a single byte to host stdout, retrying automatically on `EINTR`.
  static void WriteStdoutByte(uint8_t byte) noexcept;

 private:
  struct NonPollableDrainState;

  void HandleStdinEvent(PollEvents revents, const std::function<void(uint8_t)>& on_rx_byte,
                        const std::function<void()>& on_exit_requested,
                        const std::function<void()>& on_eof_notify);
  void DetachSelfOnEof(const std::function<void()>& on_eof_notify);
  void ScheduleNonPollableDrain(std::shared_ptr<NonPollableDrainState> state);
  void DrainNonPollableStep(std::shared_ptr<NonPollableDrainState> state);

  bool enable_stdin_ = true;
  int stdin_fd_ = 0;

  // Guards event-loop attachment state (`attached_loop_`, watch/signal IDs,
  // `attach_active_`, `detached_`, and `eof_notified_`). Never held while
  // calling into `IoEventLoop` or user callbacks, preventing lock-order
  // inversions and allowing re-entrant `DetachFromEventLoop()` from callbacks.
  std::mutex attach_mu_;
  IoEventLoop* attached_loop_ = nullptr;
  WatchId watch_id_ = kInvalidWatchId;
  SignalId sigint_signal_id_ = kInvalidSignalId;
  SignalId winch_signal_id_ = kInvalidSignalId;
  std::shared_ptr<std::atomic<bool>> attach_active_;
  bool detached_ = true;
  bool eof_notified_ = false;

  std::atomic<bool> stdin_eof_{false};
  std::atomic<bool> tty_active_{false};
  std::atomic<bool> sigint_received_{false};
  bool ctrl_a_pending_ = false;
};

}  // namespace prism
