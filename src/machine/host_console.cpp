// =============================================================================
// machine/host_console.cpp — POSIX Raw Terminal & Event-Loop Stdin / Signals
// =============================================================================

#include "machine/host_console.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>

namespace prism {
namespace {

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

}  // namespace

struct HostConsole::NonPollableDrainState {
  IoEventLoop* loop = nullptr;
  std::shared_ptr<std::atomic<bool>> active;
  std::function<void(uint8_t)> on_rx_byte;
  std::function<void()> on_exit_requested;
  std::function<void()> on_eof_notify;
};

struct HostConsole::Session::Impl {
  HostConsole* owner = nullptr;
  int fd = STDIN_FILENO;
  int orig_fl = -1;
  bool restore_fl = false;
  struct termios orig_termios{};
  bool tty_active = false;

  Impl(HostConsole& console, int stdin_fd, bool enable_stdin) : owner(&console), fd(stdin_fd) {
    owner->ResetRunState();

    if (!enable_stdin || fd < 0) {
      return;
    }

    // Snapshot original file status flags (`O_NONBLOCK`, etc.) for ANY valid
    // stdin fd (TTY or pipe) because `uv_poll_init` enables `O_NONBLOCK` on
    // watched descriptors. Restoring `orig_fl` in `~Impl()` ensures non-blocking
    // mode never leaks back to the host shell or parent process.
    const int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl >= 0) {
      orig_fl = fl;
      restore_fl = true;
    }

    // Only alter terminal attributes when stdin is a live interactive TTY so
    // piped/headless runs remain untouched.
    if (::isatty(fd) != 1 || ::tcgetattr(fd, &orig_termios) != 0) {
      return;
    }

    // Disable canonical buffering, echo, XON/XOFF, and host signal generation
    // (`ISIG`) so `Ctrl+C`, `Ctrl+Z`, and `Ctrl+\` pass directly to guest jobs
    // (matching QEMU `-nographic`), while `OPOST` stays intact for output
    // formatting and `Ctrl-A x` exits cleanly.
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
  }

  ~Impl() {
    if (tty_active) {
      (void)::tcsetattr(fd, TCSANOW, &orig_termios);
      if (owner != nullptr) {
        owner->tty_active_.store(false, std::memory_order_release);
      }
    }

    if (restore_fl) {
      (void)::fcntl(fd, F_SETFL, orig_fl);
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

  // Regular files are rejected by `epoll` on Linux and do not behave as
  // readiness streams uniformly across OS pollers, so drain them via posted
  // chunks rather than `AddFd`. Other non-pollable descriptors (e.g.,
  // `/dev/null`) fall back to the same drain path when `AddFd` returns
  // `kInvalidWatchId`.
  struct stat st{};
  const bool is_regular_file = (::fstat(stdin_fd_, &st) == 0 && S_ISREG(st.st_mode));

  auto attach_active = std::make_shared<std::atomic<bool>>(true);
  const bool tty_active = TtyActive();

  // Execute handle installation and state publication atomically on the loop
  // thread so no `libuv` poll/signal callback can fire before `watch_id_`,
  // `sigint_signal_id_`, `winch_signal_id_`, and `attached_loop_` are stored.
  loop.RunOnLoopSync([&]() {
    SignalId sigint_id = kInvalidSignalId;
    SignalId winch_id = kInvalidSignalId;
    WatchId fd_watch_id = kInvalidWatchId;

    if (tty_active) {
      sigint_id = loop.AddSignal(
          SIGINT, [this, active = attach_active, eof_cb = on_eof_notify](int /*signum*/) {
            if (!active->load(std::memory_order_acquire)) {
              return;
            }
            sigint_received_.store(true, std::memory_order_release);
            // Wake parked WFI harts promptly when external `SIGINT` arrives.
            if (eof_cb) {
              eof_cb();
            }
          });

      if (on_resize) {
        winch_id = loop.AddSignal(SIGWINCH, [this, active = attach_active,
                                             resize_cb = std::move(on_resize)](int /*signum*/) {
          if (!active->load(std::memory_order_acquire)) {
            return;
          }
          uint16_t cols = 0U;
          uint16_t rows = 0U;
          if (QueryTerminalSize(cols, rows)) {
            resize_cb(cols, rows);
          }
        });
      }
    }

    if (!is_regular_file) {
      fd_watch_id = loop.AddFd(
          stdin_fd_, PollEvents::kRead,
          [this, active = attach_active, rx_cb = on_rx_byte, exit_cb = on_exit_requested,
           eof_cb = on_eof_notify](int /*fd*/, PollEvents revents) {
            if (!active->load(std::memory_order_acquire)) {
              return;
            }
            HandleStdinEvent(revents, rx_cb, exit_cb, eof_cb);
          },
          /*oneshot=*/false);
    }

    {
      std::lock_guard<std::mutex> lock(attach_mu_);
      attached_loop_ = &loop;
      watch_id_ = fd_watch_id;
      sigint_signal_id_ = sigint_id;
      winch_signal_id_ = winch_id;
      attach_active_ = attach_active;
      detached_ = false;
      eof_notified_ = false;
    }

    if (is_regular_file || fd_watch_id == kInvalidWatchId) {
      auto state = std::make_shared<NonPollableDrainState>();
      state->loop = &loop;
      state->active = std::move(attach_active);
      state->on_rx_byte = std::move(on_rx_byte);
      state->on_exit_requested = std::move(on_exit_requested);
      state->on_eof_notify = std::move(on_eof_notify);
      ScheduleNonPollableDrain(std::move(state));
    }
  });
}

void HostConsole::DetachFromEventLoop() {
  IoEventLoop* loop = nullptr;
  WatchId fd_watch = kInvalidWatchId;
  SignalId sigint_sig = kInvalidSignalId;
  SignalId winch_sig = kInvalidSignalId;

  {
    std::lock_guard<std::mutex> lock(attach_mu_);
    loop = std::exchange(attached_loop_, nullptr);
    fd_watch = std::exchange(watch_id_, kInvalidWatchId);
    sigint_sig = std::exchange(sigint_signal_id_, kInvalidSignalId);
    winch_sig = std::exchange(winch_signal_id_, kInvalidSignalId);
    if (attach_active_ != nullptr) {
      attach_active_->store(false, std::memory_order_release);
      attach_active_.reset();
    }
    detached_ = true;
  }

  if (loop != nullptr) {
    if (fd_watch != kInvalidWatchId) {
      loop->RemoveFd(fd_watch);
    }
    if (sigint_sig != kInvalidSignalId) {
      (void)loop->RemoveSignal(sigint_sig);
    }
    if (winch_sig != kInvalidSignalId) {
      (void)loop->RemoveSignal(winch_sig);
    }

    // Always execute a final synchronous barrier on the loop thread even when
    // `DetachSelfOnEof()` already removed `watch_id_` and `winch_signal_id_`.
    // Because `IoEventLoop` runs callbacks and posted tasks on a single thread,
    // returning from `RunOnLoopSync` guarantees any in-flight `DetachSelfOnEof()`,
    // poll/signal callback, or posted drain step has completed before `this`
    // can be destroyed. Any still-queued posted drain task sees `active == false`
    // through its shared token without dereferencing `this`.
    loop->RunOnLoopSync([]() {});
  }
}

bool HostConsole::SigintReceived() const noexcept {
  return sigint_received_.load(std::memory_order_acquire);
}

void HostConsole::ResetRunState() noexcept {
  sigint_received_.store(false, std::memory_order_release);
  stdin_eof_.store(false, std::memory_order_release);
  ctrl_a_pending_ = false;
}

void HostConsole::TriggerInterruptForTest() noexcept {
  sigint_received_.store(true, std::memory_order_release);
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
  IoEventLoop* loop = nullptr;
  WatchId fd_watch = kInvalidWatchId;
  SignalId winch_sig = kInvalidSignalId;

  {
    std::lock_guard<std::mutex> lock(attach_mu_);
    if (detached_ || eof_notified_) {
      return;
    }

    eof_notified_ = true;
    stdin_eof_.store(true, std::memory_order_release);

    // Steal only the stdin watch and `SIGWINCH` watch while leaving
    // `sigint_signal_id_` and `attached_loop_` intact until
    // `DetachFromEventLoop()` so external `SIGINT` remains active and
    // `DetachFromEventLoop()` always performs its synchronous teardown barrier.
    loop = attached_loop_;
    fd_watch = std::exchange(watch_id_, kInvalidWatchId);
    winch_sig = std::exchange(winch_signal_id_, kInvalidSignalId);
  }

  if (loop != nullptr) {
    if (fd_watch != kInvalidWatchId) {
      loop->RemoveFd(fd_watch);
    }
    if (winch_sig != kInvalidSignalId) {
      (void)loop->RemoveSignal(winch_sig);
    }
  }

  if (on_eof_notify) {
    on_eof_notify();
  }
}

void HostConsole::ScheduleNonPollableDrain(std::shared_ptr<NonPollableDrainState> state) {
  IoEventLoop* loop = state->loop;
  loop->Post([this, state = std::move(state)]() mutable {
    // Guard against stale queued tasks after `DetachFromEventLoop()` /
    // `~HostConsole()` strictly BEFORE touching `this`.
    if (!state->active->load(std::memory_order_acquire)) {
      return;
    }

    DrainNonPollableStep(std::move(state));
  });
}

void HostConsole::DrainNonPollableStep(std::shared_ptr<NonPollableDrainState> state) {
  {
    std::lock_guard<std::mutex> lock(attach_mu_);
    if (detached_) {
      return;
    }
  }

  uint8_t buf[64];
  const ssize_t n = ::read(stdin_fd_, buf, sizeof(buf));
  if (n == 0) {
    DetachSelfOnEof(state->on_eof_notify);
    return;
  }

  if (n < 0) {
    if (errno == EINTR) {
      if (state->active->load(std::memory_order_acquire)) {
        ScheduleNonPollableDrain(std::move(state));
      }
      return;
    }
    DetachSelfOnEof(state->on_eof_notify);
    return;
  }

  if (ProcessInputBytes(std::span<const uint8_t>(buf, static_cast<size_t>(n)), TtyActive(),
                        state->on_rx_byte)) {
    if (state->on_exit_requested) {
      state->on_exit_requested();
    }
    DetachSelfOnEof(state->on_eof_notify);
    return;
  }

  // Yield back to `IoEventLoop` between 64-byte chunks so timers, signals, and
  // `DetachFromEventLoop()` stay responsive even for large redirected inputs.
  if (state->active->load(std::memory_order_acquire)) {
    ScheduleNonPollableDrain(std::move(state));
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
