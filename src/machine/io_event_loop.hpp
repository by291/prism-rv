#pragma once

// =============================================================================
// machine/io_event_loop.hpp — Portable POSIX `poll()` Host Async I/O Event Loop
// =============================================================================
//
// Provides a unified, zero-dependency host event loop shared by interactive
// console I/O (`HostConsole`), GDB socket wakeups, and upcoming async VirtIO
// backends (`VirtioConsole`, `lwIP`-backed `VirtioNet`):
//   - Portable across macOS and Linux via POSIX `::poll()` + self-pipe
//     (`::pipe()` + `::fcntl(O_NONBLOCK | FD_CLOEXEC)`).
//   - Runs on a dedicated background host I/O thread (`Start()` / `Stop()`) so
//     CPU hart threads incur zero polling syscalls on their JIT hot path, and
//     exposes deterministic synchronous `PollOnce(timeout_ms)` for unit tests.
//   - Supports level-triggered and one-shot (`oneshot = true`) fd watches plus
//     one-shot and repeating millisecond timers.
//
// CONCURRENCY & LIFETIME GUARANTEES:
// 1. `IoEventLoop::mu_` is NEVER held while invoking user `FdCallback` or
//    `TimerCallback`, allowing callbacks to re-entrantly call `AddFd`,
//    `UpdateFd`, `RemoveFd`, `AddTimer`, or `RemoveTimer` without deadlock.
// 2. `RemoveFd(id)` / `RemoveTimer(id)` called from a non-I/O thread while the
//    background thread is running acts as a synchronous barrier: when it
//    returns, the removed callback is guaranteed not executing and the removed
//    fd is guaranteed no longer referenced by `::poll()`, making immediate
//    `::close(fd)` or object destruction completely race-free.
//
// HEADER HYGIENE: keeps all POSIX `<poll.h>`, `<fcntl.h>`, and `<unistd.h>`
// includes strictly inside `io_event_loop.cpp`.
// =============================================================================

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "core/status.hpp"

namespace prism {

using WatchId = uint64_t;
using TimerId = uint64_t;

inline constexpr WatchId kInvalidWatchId = 0ULL;
inline constexpr TimerId kInvalidTimerId = 0ULL;

// Portable bitmask of readiness events translated to/from POSIX `pollfd` flags.
enum class PollEvents : uint8_t {
  kNone = 0U,
  kRead = 1U << 0,
  kWrite = 1U << 1,
  kError = 1U << 2,
  kHangUp = 1U << 3,
};

constexpr PollEvents operator|(PollEvents a, PollEvents b) noexcept {
  return static_cast<PollEvents>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

constexpr PollEvents operator&(PollEvents a, PollEvents b) noexcept {
  return static_cast<PollEvents>(static_cast<uint8_t>(a) & static_cast<uint8_t>(b));
}

constexpr bool HasEvent(PollEvents mask, PollEvents flag) noexcept {
  return (mask & flag) != PollEvents::kNone;
}

using FdCallback = std::function<void(int fd, PollEvents revents)>;
using TimerCallback = std::function<void()>;
using TaskCallback = std::function<void()>;

// Portable POSIX `poll()` + self-pipe host I/O multiplexer and timer runner.
class IoEventLoop {
 public:
  // Creates an event loop and allocates its non-blocking self-pipe.
  static Result<std::unique_ptr<IoEventLoop>> Create();

  ~IoEventLoop();

  IoEventLoop(const IoEventLoop&) = delete;
  IoEventLoop& operator=(const IoEventLoop&) = delete;

  // Starts the dedicated background I/O thread. Fails if already running.
  Status Start();

  // Signals the background thread to exit and joins it cleanly (idempotent).
  void Stop();

  bool IsRunning() const noexcept;

  // Registers `fd` for `interest` events. When `oneshot == true`, the watch is
  // automatically disarmed right before its callback runs and can be re-armed
  // later via `UpdateFd()`. Returns `kInvalidWatchId` if `fd < 0` or `!cb`.
  WatchId AddFd(int fd, PollEvents interest, FdCallback cb, bool oneshot = false);

  // Updates `interest` on an existing watch and re-arms it if it was disarmed.
  bool UpdateFd(WatchId id, PollEvents interest);

  // Removes watch `id`. If called from outside the I/O thread while running,
  // blocks until `::poll()` has dropped `fd` and any in-flight callback for
  // `id` has completed. Safe to call re-entrantly from inside a callback.
  void RemoveFd(WatchId id);

  // Registers a one-shot or repeating timer firing after `interval`.
  TimerId AddTimer(std::chrono::milliseconds interval, bool repeating, TimerCallback cb);

  // Removes timer `id` with the same synchronous barrier semantics as `RemoveFd`.
  void RemoveTimer(TimerId id);

  // Enqueues `task` to run on the `IoEventLoop` thread (or on the next
  // `PollOnce()` call when stopped) and wakes `::poll()` immediately.
  // Safe to call from any thread or re-entrantly from inside a callback.
  void Post(TaskCallback task);

  // Returns `true` if at least one armed fd watch is currently registered.
  bool HasActiveFdWatches() const noexcept;

  // Executes a single synchronous `::poll()` + dispatch pass (valid only when
  // `!IsRunning()`). Returns the number of fd and timer callbacks dispatched.
  size_t PollOnce(int timeout_ms);

 private:
  struct FdWatch {
    WatchId id = kInvalidWatchId;
    int fd = -1;
    PollEvents interest = PollEvents::kNone;
    bool oneshot = false;
    bool armed = true;
    FdCallback cb;
  };

  struct TimerEntry {
    TimerId id = kInvalidTimerId;
    std::chrono::milliseconds interval{0};
    std::chrono::steady_clock::time_point next_deadline{};
    bool repeating = false;
    TimerCallback cb;
  };

  IoEventLoop(int wake_read_fd, int wake_write_fd) noexcept;

  void ThreadMain();
  size_t RunIteration(int max_timeout_ms);
  int ComputeEffectiveTimeoutMsLocked(int max_timeout_ms) const noexcept;
  void SignalWake() noexcept;
  void DrainWakePipe() noexcept;

  int wake_read_fd_ = -1;
  int wake_write_fd_ = -1;

  mutable std::mutex mu_;
  std::condition_variable sync_cv_;
  std::thread io_thread_;
  std::thread::id io_thread_id_{};

  bool running_ = false;
  bool stop_requested_ = false;
  bool thread_exited_ = false;
  uint64_t poll_epoch_ = 0ULL;

  WatchId next_watch_id_ = 1ULL;
  TimerId next_timer_id_ = 1ULL;
  WatchId active_callback_watch_id_ = kInvalidWatchId;
  TimerId active_callback_timer_id_ = kInvalidTimerId;

  std::vector<FdWatch> watches_;
  std::vector<TimerEntry> timers_;
  std::vector<TaskCallback> pending_tasks_;
};

}  // namespace prism
