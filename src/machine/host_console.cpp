// =============================================================================
// machine/host_console.cpp — POSIX Raw Terminal, Stdin Multiplexing, & SIGINT
// =============================================================================

#include "machine/host_console.hpp"

#include <poll.h>
#include <signal.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace prism {
namespace {

// Process-global async-signal-safe flag populated exclusively by `HandleSigint`
// while a `HostConsole::Session` has installed the `SIGINT` handler.
volatile std::sig_atomic_t g_os_sigint_received = 0;

void HandleSigint(int /*signum*/) noexcept {
  g_os_sigint_received = 1;
}

}  // namespace

struct HostConsole::Session::Impl {
  HostConsole* owner = nullptr;
  int fd = STDIN_FILENO;
  struct termios orig_termios{};
  struct sigaction prev_sigint{};
  bool tty_active = false;
  bool sigaction_installed = false;

  Impl(HostConsole& console, int stdin_fd, bool enable_stdin) : owner(&console), fd(stdin_fd) {
    owner->ResetRunState();

    // Only alter terminal attributes and intercept `SIGINT` when stdin is a
    // live interactive TTY so piped/headless runs never fail ioctls.
    if (!enable_stdin || fd < 0 || ::isatty(fd) != 1) {
      return;
    }

    if (::tcgetattr(fd, &orig_termios) != 0) {
      return;
    }

    struct termios raw = orig_termios;
    raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);
    raw.c_iflag &= ~static_cast<tcflag_t>(IXON);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    if (::tcsetattr(fd, TCSANOW, &raw) != 0) {
      return;
    }

    tty_active = true;
    owner->tty_active_.store(true, std::memory_order_release);

    struct sigaction sa{};
    sa.sa_handler = &HandleSigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    if (::sigaction(SIGINT, &sa, &prev_sigint) == 0) {
      sigaction_installed = true;
    }
  }

  ~Impl() {
    if (sigaction_installed) {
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

HostConsole::Session HostConsole::BeginSession() {
  return Session(std::make_unique<Session::Impl>(*this, stdin_fd_, enable_stdin_));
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

bool HostConsole::ReadReadyStdin(const std::function<void(uint8_t)>& on_rx_byte,
                                 bool& rx_received) {
  uint8_t buf[64];
  const ssize_t n = ::read(stdin_fd_, buf, sizeof(buf));
  if (n == 0) {
    stdin_eof_.store(true, std::memory_order_release);
    return false;
  }

  if (n < 0) {
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
      return false;
    }
    stdin_eof_.store(true, std::memory_order_release);
    return false;
  }

  rx_received = true;
  return ProcessInputBytes(std::span<const uint8_t>(buf, static_cast<size_t>(n)), TtyActive(),
                           on_rx_byte);
}

bool HostConsole::PollStdin(int timeout_ms, const std::function<void(uint8_t)>& on_rx_byte) {
  const ConsolePollResult res = PollWithExtraFd(/*extra_fd=*/-1, timeout_ms, on_rx_byte);
  return res.exit_requested;
}

ConsolePollResult HostConsole::PollWithExtraFd(int extra_fd, int timeout_ms,
                                               const std::function<void(uint8_t)>& on_rx_byte) {
  ConsolePollResult res{};

  const bool poll_stdin = CanPollStdin() && stdin_fd_ >= 0;
  const bool poll_extra = (extra_fd >= 0);
  if (!poll_stdin && !poll_extra) {
    return res;
  }

  struct pollfd pfds[2]{};
  nfds_t nfds = 0;
  int stdin_idx = -1;
  int extra_idx = -1;

  if (poll_stdin) {
    stdin_idx = static_cast<int>(nfds);
    pfds[nfds].fd = stdin_fd_;
    pfds[nfds].events = POLLIN;
    ++nfds;
  }

  if (poll_extra) {
    extra_idx = static_cast<int>(nfds);
    pfds[nfds].fd = extra_fd;
    pfds[nfds].events = POLLIN;
    ++nfds;
  }

  const int ready = ::poll(pfds, nfds, timeout_ms);
  if (ready <= 0) {
    return res;
  }

  if (extra_idx >= 0 && (pfds[extra_idx].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) != 0) {
    res.extra_fd_ready = true;
  }

  if (stdin_idx >= 0) {
    const short revents = pfds[stdin_idx].revents;
    if ((revents & (POLLERR | POLLNVAL)) != 0 && (revents & POLLIN) == 0) {
      stdin_eof_.store(true, std::memory_order_release);
    } else if ((revents & (POLLIN | POLLHUP)) != 0) {
      res.exit_requested = ReadReadyStdin(on_rx_byte, res.rx_received);
    }
  }

  return res;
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
