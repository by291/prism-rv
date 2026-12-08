#pragma once

// =============================================================================
// io/io_event_loop.hpp — Cross-Platform `libuv`-Backed Host Async I/O Event Loop
// =============================================================================
//
// Provides a unified host event loop shared by interactive console I/O
// (`HostConsole`), GDB socket wakeups, user-mode networking (`UserNetBackend`),
// and device timers (`GoldfishRtc`):
//   - Backed internally by `libuv` (`kqueue` on macOS, `epoll` on Linux) behind
//     a pImpl boundary so `<uv.h>` is never exposed to callers.
//   - Runs on a dedicated background host I/O thread (`Start()` / `Stop()`) so
//     CPU hart threads incur zero polling syscalls on their JIT hot path, and
//     exposes deterministic synchronous `PollOnce(timeout_ms)` for unit tests.
//   - Supports level-triggered and one-shot (`oneshot = true`) fd watches,
//     one-shot and repeating millisecond timers, POSIX signal watches
//     (`AddSignal` / `RemoveSignal`), fire-and-forget cross-thread `Post()`,
//     and synchronous loop-thread barriers (`RunOnLoopSync()`).
//
// CONCURRENCY & LIFETIME GUARANTEES:
// 1. Strict single-threaded `uv_loop_t` ownership: every handle mutation
//    (`AddFd`, `UpdateFd`, `RemoveFd`, `AddTimer`, `RemoveTimer`, `AddSignal`,
//    `RemoveSignal`) executes exclusively on the I/O thread via `RunOnLoopSync`
//    when the loop is running, or inline when stopped or called re-entrantly
//    from inside a loop callback.
// 2. Synchronous teardown barrier: `RemoveFd`, `RemoveTimer`, `RemoveSignal`,
//    and `RunOnLoopSync` called from outside the I/O thread while running block
//    until the loop thread has detached the handle and any in-flight callback
//    has returned, making immediate `::close(fd)` or object destruction safe.
// 3. Non-blocking `Post(TaskCallback)`: never blocks on the loop thread,
//    preserving lock ordering when called under device mutexes (such as
//    `VirtioMmioDevice::mu_`).
// 4. Thread-safe `Start()` / `Stop()`: concurrent `Stop()` callers serialize
//    cleanly until the background thread has joined, and concurrent
//    `RunOnLoopSync()` callers are never stranded or deadlocked across `Stop()`.
//
// HEADER HYGIENE: keeps `<uv.h>` and all `libuv` handle structures strictly
// private inside `src/io/io_event_loop.cpp`.
// =============================================================================

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

#include "core/status.hpp"

namespace prism {

using WatchId = uint64_t;
using TimerId = uint64_t;
using SignalId = uint64_t;

inline constexpr WatchId kInvalidWatchId = 0ULL;
inline constexpr TimerId kInvalidTimerId = 0ULL;
inline constexpr SignalId kInvalidSignalId = 0ULL;

// Portable bitmask of readiness events mapped to/from `libuv` poll flags.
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
using SignalCallback = std::function<void(int signum)>;
using TaskCallback = std::function<void()>;

// Cross-platform `libuv`-backed host I/O multiplexer, timer, and signal runner.
class IoEventLoop {
 public:
  // Creates an event loop and initializes its internal `libuv` loop and wakeup handles.
  static Result<std::unique_ptr<IoEventLoop>> Create();

  ~IoEventLoop();

  IoEventLoop(const IoEventLoop&) = delete;
  IoEventLoop& operator=(const IoEventLoop&) = delete;

  // Starts the dedicated background I/O thread. Fails if already running or stopping.
  Status Start();

  // Signals the background thread to exit and joins it cleanly (idempotent and
  // safe to invoke concurrently from multiple threads).
  void Stop();

  bool IsRunning() const noexcept;

  // Registers `fd` for `interest` events. When `oneshot == true`, the watch is
  // automatically disarmed right before its callback runs and can be re-armed
  // later via `UpdateFd()`. Returns `kInvalidWatchId` if `fd < 0`, `!cb`, or
  // the underlying OS poller rejects `fd` (e.g., `/dev/null` or regular files).
  WatchId AddFd(int fd, PollEvents interest, FdCallback cb, bool oneshot = false);

  // Updates `interest` on an existing watch and re-arms it if `interest != kNone`.
  bool UpdateFd(WatchId id, PollEvents interest);

  // Removes watch `id`. If called from outside the I/O thread while running,
  // blocks until the loop thread has stopped and detached `fd` and any
  // in-flight callback has completed. Safe to call re-entrantly from callbacks.
  void RemoveFd(WatchId id);

  // Registers a one-shot or repeating timer firing after `interval`.
  TimerId AddTimer(std::chrono::milliseconds interval, bool repeating, TimerCallback cb);

  // Removes timer `id` with the same synchronous barrier semantics as `RemoveFd`.
  void RemoveTimer(TimerId id);

  // Registers a signal watch for POSIX signal `signum`. Returns
  // `kInvalidSignalId` if `signum <= 0`, `!cb`, or initialization fails.
  SignalId AddSignal(int signum, SignalCallback cb);

  // Removes signal watch `id` with synchronous barrier semantics. Returns
  // `true` if `id` was found and removed, or `false` otherwise.
  bool RemoveSignal(SignalId id);

  // Enqueues `task` to run on the `IoEventLoop` thread (or on the next
  // `PollOnce()` call when stopped) and wakes the loop immediately. Strictly
  // non-blocking; safe to call from any thread or re-entrantly from callbacks.
  void Post(TaskCallback task);

  // Executes `task` synchronously on the I/O thread:
  //   - If `!IsRunning()` or the caller is already the I/O thread (re-entrant),
  //     runs `task` inline immediately.
  //   - Otherwise marshals `task` onto the I/O thread and blocks until `task`
  //     finishes, synchronizing safely with concurrent `Stop()` calls.
  void RunOnLoopSync(TaskCallback task);

  // Returns `true` if at least one armed fd watch is currently registered
  // (including while an active `oneshot` watch's callback is executing).
  bool HasActiveFdWatches() const noexcept;

  // Executes a single synchronous poll + dispatch pass (valid only when
  // `!IsRunning()`). Returns the number of posted tasks, fd callbacks, timer
  // callbacks, and signal callbacks dispatched.
  size_t PollOnce(int timeout_ms);

 private:
  struct Impl;

  explicit IoEventLoop(std::unique_ptr<Impl> impl) noexcept;

  std::unique_ptr<Impl> impl_;
};

}  // namespace prism
