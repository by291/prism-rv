// =============================================================================
// machine/host_console.cpp — POSIX Raw Terminal, Event-Loop Stdin, & SIGINT
// =============================================================================

#include "machine/host_console.hpp"

#include <fcntl.h>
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

HostConsole::~HostConsole() {
  DetachFromEventLoop();
}

HostConsole::Session HostConsole::BeginSession() {
  return Session(std::make_unique<Session::Impl>(*this, stdin_fd_, enable_stdin_));
}

void HostConsole::AttachToEventLoop(IoEventLoop& loop, std::function<void(uint8_t)> on_rx_byte,
                                    std::function<void()> on_exit_requested,
                                    std::function<void()> on_eof_notify) {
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
}

void HostConsole::DetachFromEventLoop() {
  IoEventLoop* loop = attached_loop_;
  const WatchId id = watch_id_.exchange(kInvalidWatchId, std::memory_order_acq_rel);
  attached_loop_ = nullptr;

  if (loop != nullptr && id != kInvalidWatchId) {
    loop->RemoveFd(id);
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
  if (loop != nullptr && id != kInvalidWatchId) {
    loop->RemoveFd(id);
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
