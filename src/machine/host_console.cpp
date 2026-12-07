// =============================================================================
// machine/host_console.cpp — POSIX Raw Terminal, Event-Loop Stdin, & SIGWINCH
// =============================================================================

#include "machine/host_console.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>

namespace prism {
namespace {

// Process-global async-signal-safe state populated exclusively while a
// `HostConsole::Session` has installed signal handlers.
volatile std::sig_atomic_t g_os_sigint_received = 0;
volatile std::sig_atomic_t g_winch_write_fd = -1;

void HandleSigint(int /*signum*/) noexcept {
  g_os_sigint_received = 1;
}

void HandleSigwinch(int /*signum*/) noexcept {
  const int saved_errno = errno;
  const int fd = static_cast<int>(g_winch_write_fd);
  if (fd >= 0) {
    const uint8_t token = 1U;
    const ssize_t written = ::write(fd, &token, 1U);
    (void)written;
  }
  errno = saved_errno;
}

bool ConfigureNonBlockingCloexec(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
    return false;
  }

  const int fd_flags = ::fcntl(fd, F_GETFD, 0);
  if (fd_flags < 0 || ::fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC) != 0) {
    return false;
  }

  return true;
}

void WriteStderrBestEffort(std::string_view text) noexcept {
  const char* ptr = text.data();
  size_t remaining = text.size();
  while (remaining > 0U) {
    const ssize_t n = ::write(STDERR_FILENO, ptr, remaining);
    if (n > 0) {
      ptr += static_cast<size_t>(n);
      remaining -= static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return;
  }
}

void DrainPipeNonBlocking(int fd) noexcept {
  if (fd < 0) {
    return;
  }

  uint8_t scratch[64];
  for (;;) {
    const ssize_t n = ::read(fd, scratch, sizeof(scratch));
    if (n > 0) {
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return;
  }
}

}  // namespace

struct HostConsole::Session::Impl {
  HostConsole* owner = nullptr;
  int fd = STDIN_FILENO;
  struct termios orig_termios{};
  struct sigaction prev_sigint{};
  struct sigaction prev_sigwinch{};
  int winch_pipe[2] = {-1, -1};
  bool tty_active = false;
  bool sigint_installed = false;
  bool sigwinch_installed = false;

  Impl(HostConsole& console, int stdin_fd, bool enable_stdin) : owner(&console), fd(stdin_fd) {
    owner->ResetRunState();

    // Only alter terminal attributes and install signal handlers when stdin is
    // a live interactive TTY so piped/headless runs remain untouched.
    if (!enable_stdin || fd < 0 || ::isatty(fd) != 1) {
      return;
    }

    if (::tcgetattr(fd, &orig_termios) != 0) {
      return;
    }

    // Disable canonical buffering, echo, XON/XOFF, and host signal generation
    // (`ISIG`) so `Ctrl+C`, `Ctrl+Z`, and `Ctrl+\` pass directly to guest jobs
    // (matching QEMU `-nographic`), while `Ctrl-A x` exits cleanly.
    struct termios raw = orig_termios;
    raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO | ISIG);
    raw.c_iflag &= ~static_cast<tcflag_t>(IXON);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    if (::tcsetattr(fd, TCSANOW, &raw) != 0) {
      return;
    }

    tty_active = true;
    owner->tty_active_.store(true, std::memory_order_release);

    // Keep `SIGINT` handler installed so external `kill -INT` still exits cleanly.
    struct sigaction sa{};
    sa.sa_handler = &HandleSigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    if (::sigaction(SIGINT, &sa, &prev_sigint) == 0) {
      sigint_installed = true;
    }

    // Install async-signal-safe `SIGWINCH` self-pipe for live terminal resizes.
    if (::pipe(winch_pipe) == 0) {
      if (ConfigureNonBlockingCloexec(winch_pipe[0]) &&
          ConfigureNonBlockingCloexec(winch_pipe[1])) {
        g_winch_write_fd = static_cast<std::sig_atomic_t>(winch_pipe[1]);
        struct sigaction wsa{};
        wsa.sa_handler = &HandleSigwinch;
        sigemptyset(&wsa.sa_mask);
        wsa.sa_flags = SA_RESTART;
        if (::sigaction(SIGWINCH, &wsa, &prev_sigwinch) == 0) {
          sigwinch_installed = true;
          owner->winch_read_fd_.store(winch_pipe[0], std::memory_order_release);
        } else {
          g_winch_write_fd = -1;
          ::close(winch_pipe[0]);
          ::close(winch_pipe[1]);
          winch_pipe[0] = -1;
          winch_pipe[1] = -1;
        }
      } else {
        ::close(winch_pipe[0]);
        ::close(winch_pipe[1]);
        winch_pipe[0] = -1;
        winch_pipe[1] = -1;
      }
    }
  }

  ~Impl() {
    if (sigwinch_installed) {
      ::sigaction(SIGWINCH, &prev_sigwinch, nullptr);
    }
    g_winch_write_fd = -1;
    if (owner != nullptr) {
      owner->winch_read_fd_.store(-1, std::memory_order_release);
    }
    if (winch_pipe[0] >= 0) {
      ::close(winch_pipe[0]);
    }
    if (winch_pipe[1] >= 0) {
      ::close(winch_pipe[1]);
    }

    if (sigint_installed) {
      ::sigaction(SIGINT, &prev_sigint, nullptr);
    }
    if (tty_active) {
      ::tcsetattr(fd, TCSANOW, &orig_termios);
      if (owner != nullptr) {
        owner->tty_active_.store(false, std::memory_order_release);
      }
    }
  }
};

HostConsole::Session::Session(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

HostConsole::Session::~Session() = default;
HostConsole::Session::Session(Session&&) noexcept = default;
HostConsole::Session& HostConsole::Session::operator=(Session&&) noexcept = default;

bool HostConsole::Session::TtyActive() const noexcept {
  return impl_ != nullptr && impl_->tty_active;
}

HostConsole::HostConsole(bool enable_stdin, int stdin_fd) noexcept
    : enable_stdin_(enable_stdin), stdin_fd_(stdin_fd) {}

HostConsole::~HostConsole() {
  DetachFromEventLoop();
}

HostConsole::Session HostConsole::BeginSession() {
  return Session(std::make_unique<Session::Impl>(*this, stdin_fd_, enable_stdin_));
}

bool HostConsole::QueryTerminalSize(uint16_t& cols, uint16_t& rows) const noexcept {
  if (stdin_fd_ < 0 || ::isatty(stdin_fd_) != 1) {
    return false;
  }

  struct winsize ws{};
  if (::ioctl(stdin_fd_, TIOCGWINSZ, &ws) != 0 || ws.ws_col == 0U || ws.ws_row == 0U) {
    return false;
  }

  cols = ws.ws_col;
  rows = ws.ws_row;
  return true;
}

void HostConsole::AttachToEventLoop(IoEventLoop& loop, std::function<void(uint8_t)> on_rx_byte,
                                    std::function<void()> on_exit_requested,
                                    std::function<void()> on_eof_notify,
                                    std::function<void(uint16_t cols, uint16_t rows)> on_resize) {
  DetachFromEventLoop();

  if (!CanPollStdin() || stdin_fd_ < 0) {
    return;
  }

  // Detect already-closed stdin upfront (e.g. headless runs launched with fd 0
  // closed) so we never register an invalid fd on `IoEventLoop`.
  if (::fcntl(stdin_fd_, F_GETFD) < 0) {
    stdin_eof_.store(true, std::memory_order_release);
    if (on_eof_notify) {
      on_eof_notify();
    }
    return;
  }

  attached_loop_ = &loop;
  const WatchId id = loop.AddFd(
      stdin_fd_, PollEvents::kRead,
      [this, rx_cb = std::move(on_rx_byte), exit_cb = std::move(on_exit_requested),
       eof_cb = std::move(on_eof_notify)](int /*fd*/, PollEvents revents) {
        HandleStdinEvent(revents, rx_cb, exit_cb, eof_cb);
      },
      /*oneshot=*/false);
  watch_id_.store(id, std::memory_order_release);

  const int winch_fd = winch_read_fd_.load(std::memory_order_acquire);
  if (winch_fd >= 0 && on_resize) {
    const WatchId wid = loop.AddFd(
        winch_fd, PollEvents::kRead,
        [this, resize_cb = std::move(on_resize)](int fd, PollEvents /*revents*/) {
          DrainPipeNonBlocking(fd);
          uint16_t cols = 0U;
          uint16_t rows = 0U;
          if (QueryTerminalSize(cols, rows)) {
            resize_cb(cols, rows);
          }
        },
        /*oneshot=*/false);
    winch_watch_id_.store(wid, std::memory_order_release);
  }
}

void HostConsole::DetachFromEventLoop() {
  IoEventLoop* loop = attached_loop_;
  const WatchId id = watch_id_.exchange(kInvalidWatchId, std::memory_order_acq_rel);
  const WatchId wid = winch_watch_id_.exchange(kInvalidWatchId, std::memory_order_acq_rel);
  attached_loop_ = nullptr;

  if (loop != nullptr) {
    if (id != kInvalidWatchId) {
      loop->RemoveFd(id);
    }
    if (wid != kInvalidWatchId) {
      loop->RemoveFd(wid);
    }
  }
}

bool HostConsole::SigintReceived() const noexcept {
  return g_os_sigint_received != 0 || test_sigint_.load(std::memory_order_acquire);
}

void HostConsole::ResetRunState() noexcept {
  g_os_sigint_received = 0;
  test_sigint_.store(false, std::memory_order_release);
  stdin_eof_.store(false, std::memory_order_release);
  ctrl_a_pending_ = false;
}

void HostConsole::TriggerInterruptForTest() noexcept {
  test_sigint_.store(true, std::memory_order_release);
}

bool HostConsole::ProcessInputBytes(std::span<const uint8_t> bytes, bool tty_active,
                                    const std::function<void(uint8_t)>& on_rx_byte) {
  for (const uint8_t b : bytes) {
    if (tty_active) {
      if (ctrl_a_pending_) {
        ctrl_a_pending_ = false;
        if (b == 'x' || b == 'X') {
          return true;  // QEMU-style `Ctrl-A x` exits cleanly.
        }
        if (b == 'h' || b == 'H' || b == '?') {
          WriteStderrBestEffort(
              "\r\n[prism-rv] Ctrl-A x: exit | Ctrl-A Ctrl-A: send Ctrl-A | Ctrl-A h: help\r\n");
          continue;
        }
        if (b == 0x01U) {
          if (on_rx_byte) {
            on_rx_byte(0x01U);
          }
          continue;
        }
        if (on_rx_byte) {
          on_rx_byte(0x01U);
          on_rx_byte(b);
        }
        continue;
      }

      if (b == 0x01U) {
        ctrl_a_pending_ = true;
        continue;
      }
    }

    if (on_rx_byte) {
      on_rx_byte(b);
    }
  }

  return false;
}

void HostConsole::DetachSelfOnEof(const std::function<void()>& on_eof_notify) {
  stdin_eof_.store(true, std::memory_order_release);

  IoEventLoop* loop = attached_loop_;
  const WatchId id = watch_id_.exchange(kInvalidWatchId, std::memory_order_acq_rel);
  const WatchId wid = winch_watch_id_.exchange(kInvalidWatchId, std::memory_order_acq_rel);
  if (loop != nullptr) {
    if (id != kInvalidWatchId) {
      loop->RemoveFd(id);
    }
    if (wid != kInvalidWatchId) {
      loop->RemoveFd(wid);
    }
  }

  if (on_eof_notify) {
    on_eof_notify();
  }
}

void HostConsole::HandleStdinEvent(PollEvents revents,
                                   const std::function<void(uint8_t)>& on_rx_byte,
                                   const std::function<void()>& on_exit_requested,
                                   const std::function<void()>& on_eof_notify) {
  if (HasEvent(revents, PollEvents::kError) && !HasEvent(revents, PollEvents::kRead)) {
    DetachSelfOnEof(on_eof_notify);
    return;
  }

  if (!HasEvent(revents, PollEvents::kRead) && !HasEvent(revents, PollEvents::kHangUp)) {
    return;
  }

  uint8_t buf[64];
  const ssize_t n = ::read(stdin_fd_, buf, sizeof(buf));
  if (n == 0) {
    DetachSelfOnEof(on_eof_notify);
    return;
  }

  if (n < 0) {
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
      return;
    }
    DetachSelfOnEof(on_eof_notify);
    return;
  }

  if (ProcessInputBytes(std::span<const uint8_t>(buf, static_cast<size_t>(n)), TtyActive(),
                        on_rx_byte)) {
    if (on_exit_requested) {
      on_exit_requested();
    }
  }
}

void HostConsole::WriteStdoutByte(uint8_t byte) noexcept {
  for (;;) {
    const ssize_t n = ::write(STDOUT_FILENO, &byte, 1);
    if (n >= 0 || errno != EINTR) {
      return;
    }
  }
}

}  // namespace prism
