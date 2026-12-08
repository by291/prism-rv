// =============================================================================
// io/io_event_loop.cpp — Cross-Platform `libuv`-Backed Host Async I/O Event Loop
// =============================================================================

#include "io/io_event_loop.hpp"

#include <uv.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace prism {
namespace {

// Maps portable `PollEvents` interest bitmask into `libuv` `uv_poll_event` flags.
// Note: `kRead` also enables `UV_DISCONNECT` so pipe/socket EOF and peer hangup
// wake watchers promptly on both macOS (`kqueue`) and Linux (`epoll`), and
// `kError`/`kHangUp`-only watches (such as `libslirp`'s `ERR|HUP` slots) map to
// `UV_DISCONNECT` so `uv_poll_start` is never called with a zero event mask when
// `interest != PollEvents::kNone`.
int ToUvPollEvents(PollEvents interest) noexcept {
  int mask = 0;

  if (HasEvent(interest, PollEvents::kRead)) {
    mask |= UV_READABLE | UV_DISCONNECT;
  }
  if (HasEvent(interest, PollEvents::kWrite)) {
    mask |= UV_WRITABLE;
  }
  if (HasEvent(interest, PollEvents::kError) || HasEvent(interest, PollEvents::kHangUp)) {
    mask |= UV_DISCONNECT;
  }

  return mask;
}

// Maps `libuv` poll callback `(status, events)` back to portable `PollEvents`.
PollEvents FromUvPollEvents(int status, int events) noexcept {
  PollEvents out = PollEvents::kNone;

  if (status < 0) {
    out = out | PollEvents::kError;
  }
  if ((events & UV_READABLE) != 0) {
    out = out | PollEvents::kRead;
  }
  if ((events & UV_WRITABLE) != 0) {
    out = out | PollEvents::kWrite;
  }
  if ((events & UV_DISCONNECT) != 0) {
    out = out | PollEvents::kHangUp;
  }

  return out;
}

}  // namespace

struct IoEventLoop::Impl {
  // Synchronous cross-thread loop-thread execution request allocated on the
  // calling thread's stack inside `RunOnLoopSync()`.
  struct SyncOp {
    TaskCallback fn;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
  };

  // Heap-allocated wrapper owning a `uv_poll_t` handle. Freed asynchronously
  // inside `OnPollClose` once `libuv` finishes closing the handle.
  struct PollWatch {
    uv_poll_t handle{};
    Impl* owner = nullptr;
    WatchId id = kInvalidWatchId;
    int fd = -1;
    PollEvents interest = PollEvents::kNone;
    bool oneshot = false;
    bool armed = false;
    // Tracks whether this watch is currently included in `active_fd_watches_`.
    // Using an explicit per-watch flag guarantees exact counts across every
    // interleaving of `AddFd`, `UpdateFd`, `RemoveFd`, and `oneshot` callbacks.
    bool counted_active = false;
    // True strictly while a `oneshot` watch's user callback is executing on the
    // loop thread, keeping `HasActiveFdWatches()` true with zero gap until the
    // callback either re-arms via `UpdateFd`, removes via `RemoveFd`, or returns.
    bool in_oneshot_callback = false;
    FdCallback cb;
  };

  // Heap-allocated wrapper owning a `uv_timer_t` handle. Freed in `OnTimerClose`.
  struct TimerWatch {
    uv_timer_t handle{};
    Impl* owner = nullptr;
    TimerId id = kInvalidTimerId;
    bool repeating = false;
    TimerCallback cb;
  };

  // Heap-allocated wrapper owning a `uv_signal_t` handle. Freed in `OnSignalClose`.
  struct SignalWatch {
    uv_signal_t handle{};
    Impl* owner = nullptr;
    SignalId id = kInvalidSignalId;
    int signum = 0;
    SignalCallback cb;
  };

  // ---------------------------------------------------------------------------
  // Loop-thread-only `libuv` state (never mutated directly from other threads)
  // ---------------------------------------------------------------------------
  uv_loop_t loop_{};
  uv_async_t wake_async_{};
  uv_timer_t poll_timeout_timer_{};

  WatchId next_watch_id_ = 1ULL;
  TimerId next_timer_id_ = 1ULL;
  SignalId next_signal_id_ = 1ULL;

  std::unordered_map<WatchId, PollWatch*> watches_;
  std::unordered_map<TimerId, TimerWatch*> timers_;
  std::unordered_map<SignalId, SignalWatch*> signals_;

  std::atomic<size_t> active_fd_watches_{0U};
  size_t iteration_dispatched_ = 0U;
  bool poll_timeout_fired_ = false;

  // ---------------------------------------------------------------------------
  // Cross-thread synchronization state
  //
  // STRICT LOCK ORDERING:
  //   `lifecycle_mu_` -> `task_mu_` -> `SyncOp::mu`
  //
  // INVARIANTS:
  // 1. Neither `lifecycle_mu_` nor `task_mu_` is EVER held while executing user
  //    callbacks or joining `io_thread_`.
  // 2. `Post()` ONLY acquires `task_mu_` (never `lifecycle_mu_`) and never
  //    blocks on the loop thread, preserving lock order with device mutexes
  //    such as `VirtioMmioDevice::mu_`.
  // 3. Cross-thread `RunOnLoopSync()` enqueues into `sync_ops_` while holding
  //    `lifecycle_mu_` (before `Stop()` can set `stopping_ = true` and
  //    `stop_requested_ = true`), guaranteeing `ThreadMain()` drains every
  //    enqueued `SyncOp` before exiting so no waiter can ever be stranded.
  // ---------------------------------------------------------------------------
  std::mutex lifecycle_mu_;
  std::condition_variable lifecycle_cv_;
  std::thread io_thread_;
  std::thread::id io_thread_id_{};
  bool running_ = false;
  bool stopping_ = false;
  bool self_stop_requested_ = false;
  bool thread_exited_ = false;
  uint64_t stop_generation_ = 0ULL;
  std::atomic<bool> running_atomic_{false};

  std::mutex task_mu_;
  bool stop_requested_ = false;
  std::vector<TaskCallback> pending_tasks_;
  std::vector<SyncOp*> sync_ops_;

  // ---------------------------------------------------------------------------
  // Static `libuv` callbacks
  // ---------------------------------------------------------------------------

  static void OnPollClose(uv_handle_t* handle) noexcept {
    delete static_cast<PollWatch*>(handle->data);
  }

  static void OnTimerClose(uv_handle_t* handle) noexcept {
    delete static_cast<TimerWatch*>(handle->data);
  }

  static void OnSignalClose(uv_handle_t* handle) noexcept {
    delete static_cast<SignalWatch*>(handle->data);
  }

  static void OnPollTimeout(uv_timer_t* handle) noexcept {
    auto* self = static_cast<Impl*>(handle->data);
    if (self != nullptr) {
      // Do NOT increment `iteration_dispatched_`: internal poll timeouts are
      // not user events.
      self->poll_timeout_fired_ = true;
    }
  }

  static void OnWakeAsync(uv_async_t* handle) {
    auto* self = static_cast<Impl*>(handle->data);
    if (self == nullptr) {
      return;
    }

    self->DrainQueuesOnLoopThread();

    bool should_stop = false;
    {
      std::lock_guard<std::mutex> tlock(self->task_mu_);
      should_stop = self->stop_requested_;
    }

    if (should_stop) {
      uv_stop(&self->loop_);
    }
  }

  static void OnPoll(uv_poll_t* handle, int status, int events) {
    auto* watch = static_cast<PollWatch*>(handle->data);
    if (watch == nullptr || watch->owner == nullptr) {
      return;
    }

    Impl* self = watch->owner;
    const WatchId id = watch->id;
    const int fd = watch->fd;

    const auto it = self->watches_.find(id);
    if (it == self->watches_.end() || it->second != watch || !watch->armed) {
      return;
    }

    const PollEvents revents = FromUvPollEvents(status, events);
    if (revents == PollEvents::kNone) {
      return;
    }

    // Copy the callback before invoking it so re-entrant `RemoveFd(id)` can
    // clear `watch->cb` and schedule `uv_close` safely.
    FdCallback cb = watch->cb;

    if (watch->oneshot) {
      // Stop the kernel watcher before invoking `cb`, but keep `counted_active`
      // set until `cb` returns so `HasActiveFdWatches()` has zero false gap
      // between oneshot auto-disarm and the callback setting its wake flag.
      (void)uv_poll_stop(&watch->handle);
      watch->armed = false;
      watch->in_oneshot_callback = true;
    }

    cb(fd, revents);
    ++self->iteration_dispatched_;

    // Post-callback `oneshot` reconciliation handles all 3 re-entrant outcomes:
    //   1. `cb` removed the watch via `RemoveFd(id)`: `RemoveFd` already
    //      decremented `active_fd_watches_` and closed the handle.
    //   2. `cb` re-armed the watch via `UpdateFd(id, non_none)`: `watch->armed`
    //      is true and `watch->counted_active` stayed true (zero gap).
    //   3. `cb` returned without re-arming (or updated to `kNone`): decrement
    //      `active_fd_watches_` now.
    const auto post_it = self->watches_.find(id);
    if (post_it != self->watches_.end() && post_it->second->in_oneshot_callback) {
      PollWatch* live_watch = post_it->second;
      live_watch->in_oneshot_callback = false;
      if (!live_watch->armed) {
        self->SetWatchCountedActive(live_watch, false);
      }
    }
  }

  static void OnTimer(uv_timer_t* handle) {
    auto* timer = static_cast<TimerWatch*>(handle->data);
    if (timer == nullptr || timer->owner == nullptr) {
      return;
    }

    Impl* self = timer->owner;
    const TimerId id = timer->id;

    const auto it = self->timers_.find(id);
    if (it == self->timers_.end() || it->second != timer) {
      return;
    }

    TimerCallback cb;
    if (timer->repeating) {
      cb = timer->cb;
    } else {
      // One-shot timers erase and close before invoking `cb` so re-entrant
      // `RemoveTimer(id)` is a safe no-op and no stale handle lingers.
      cb = std::move(timer->cb);
      timer->cb = nullptr;
      self->timers_.erase(it);
      (void)uv_timer_stop(&timer->handle);
      uv_close(reinterpret_cast<uv_handle_t*>(&timer->handle), &Impl::OnTimerClose);
    }

    cb();
    ++self->iteration_dispatched_;
  }

  static void OnSignal(uv_signal_t* handle, int signum) {
    auto* sig = static_cast<SignalWatch*>(handle->data);
    if (sig == nullptr || sig->owner == nullptr) {
      return;
    }

    Impl* self = sig->owner;
    const SignalId id = sig->id;

    const auto it = self->signals_.find(id);
    if (it == self->signals_.end() || it->second != sig) {
      return;
    }

    SignalCallback cb = sig->cb;
    cb(signum);
    ++self->iteration_dispatched_;
  }

  // ---------------------------------------------------------------------------
  // Internal loop-thread helpers
  // ---------------------------------------------------------------------------

  void SetWatchCountedActive(PollWatch* watch, bool active) noexcept {
    if (watch->counted_active == active) {
      return;
    }

    watch->counted_active = active;
    if (active) {
      active_fd_watches_.fetch_add(1U, std::memory_order_release);
    } else {
      active_fd_watches_.fetch_sub(1U, std::memory_order_release);
    }
  }

  bool HasActiveUserHandles() const noexcept {
    return active_fd_watches_.load(std::memory_order_acquire) > 0U || !timers_.empty() ||
           !signals_.empty();
  }

  // Drains all queued `SyncOp` barriers, notifying each caller while holding
  // `op->mu` so the caller cannot destroy its stack-allocated `SyncOp` before
  // `notify_one()` finishes.
  void DrainSyncOpsOnLoopThread() {
    for (;;) {
      std::vector<SyncOp*> ops;
      {
        std::lock_guard<std::mutex> tlock(task_mu_);
        if (sync_ops_.empty()) {
          return;
        }
        ops.swap(sync_ops_);
      }

      for (SyncOp* op : ops) {
        if (op->fn) {
          op->fn();
        }
        {
          std::lock_guard<std::mutex> op_lock(op->mu);
          op->done = true;
          op->cv.notify_one();
        }
      }
    }
  }

  // Drains one snapshot of `pending_tasks_` and returns the count executed.
  // Stops early if `stop_requested_` becomes true so `Stop()` returns promptly.
  size_t DrainPendingTasksOnLoopThread() {
    std::vector<TaskCallback> tasks;
    {
      std::lock_guard<std::mutex> tlock(task_mu_);
      if (stop_requested_ || pending_tasks_.empty()) {
        return 0U;
      }
      tasks.swap(pending_tasks_);
    }

    size_t ran = 0U;
    for (TaskCallback& task : tasks) {
      {
        std::lock_guard<std::mutex> tlock(task_mu_);
        if (stop_requested_) {
          break;
        }
      }

      task();
      ++ran;
      ++iteration_dispatched_;
    }

    return ran;
  }

  void DrainQueuesOnLoopThread() {
    DrainSyncOpsOnLoopThread();
    (void)DrainPendingTasksOnLoopThread();
    DrainSyncOpsOnLoopThread();
  }

  void ThreadMain() {
    for (;;) {
      DrainQueuesOnLoopThread();

      bool should_stop = false;
      {
        std::lock_guard<std::mutex> tlock(task_mu_);
        should_stop = stop_requested_;
      }
      if (should_stop) {
        break;
      }

      (void)uv_run(&loop_, UV_RUN_DEFAULT);

      {
        std::lock_guard<std::mutex> tlock(task_mu_);
        should_stop = stop_requested_;
      }
      if (should_stop) {
        break;
      }
    }

    // Final barrier drain: `Stop()` sets `stopping_ = true` under `lifecycle_mu_`
    // before setting `stop_requested_ = true`, so no new cross-thread `SyncOp`
    // can be pushed after we observed `stop_requested_`. Draining here guarantees
    // every previously enqueued `RunOnLoopSync()` completes cleanly before exit.
    DrainSyncOpsOnLoopThread();

    // Unref `wake_async_` before returning so subsequent synchronous `PollOnce()`
    // calls after `Stop()` do not block when no user handles exist.
    uv_unref(reinterpret_cast<uv_handle_t*>(&wake_async_));

    // Mark the thread exited under `lifecycle_mu_` strictly AFTER our final
    // access to `loop_` so any `RunOnLoopSync()` waiting after a re-entrant
    // `Stop()` establishes a clean happens-before edge before running inline.
    {
      std::lock_guard<std::mutex> lock(lifecycle_mu_);
      thread_exited_ = true;
      lifecycle_cv_.notify_all();
    }
  }

  void RunOnLoopSyncImpl(TaskCallback task) {
    if (!task) {
      return;
    }

    SyncOp op;
    op.fn = std::move(task);

    {
      std::unique_lock<std::mutex> lock(lifecycle_mu_);

      // Case 1: Re-entrant call from the I/O thread itself (checked BEFORE
      // `stopping_` / `self_stop_requested_` so callbacks running during
      // `Stop()` never deadlock).
      if (running_ && !thread_exited_ && std::this_thread::get_id() == io_thread_id_) {
        lock.unlock();
        op.fn();
        return;
      }

      // Case 2: Another thread is stopping the loop, OR a re-entrant `Stop()`
      // was requested on the I/O thread and `ThreadMain()` has not yet exited.
      // Wait until `Stop()` completes or `ThreadMain()` sets `thread_exited_`
      // so we neither race with the exiting loop thread nor strand a waiter.
      while (stopping_ || (self_stop_requested_ && !thread_exited_)) {
        lifecycle_cv_.wait(
            lock, [this]() { return !stopping_ && (!self_stop_requested_ || thread_exited_); });
      }

      // Case 3: Loop is stopped (or `ThreadMain()` has already exited after a
      // re-entrant `Stop()`); execute inline on the caller thread.
      if (!running_ || thread_exited_) {
        lock.unlock();
        op.fn();
        return;
      }

      // Case 4: Loop is actively running on another thread. Enqueue `op` while
      // still holding `lifecycle_mu_` so `Stop()` cannot overtake us.
      {
        std::lock_guard<std::mutex> tlock(task_mu_);
        sync_ops_.push_back(&op);
      }

      (void)uv_async_send(&wake_async_);
    }

    std::unique_lock<std::mutex> op_lock(op.mu);
    op.cv.wait(op_lock, [&op]() { return op.done; });
  }

  // ---------------------------------------------------------------------------
  // Handle mutation implementations (always executed on loop thread / stopped)
  // ---------------------------------------------------------------------------

  WatchId AddFdOnLoop(int fd, PollEvents interest, FdCallback cb, bool oneshot) {
    auto* watch = new PollWatch();
    watch->owner = this;
    watch->id = next_watch_id_++;
    watch->fd = fd;
    watch->interest = interest;
    watch->oneshot = oneshot;
    watch->cb = std::move(cb);

    if (uv_poll_init(&loop_, &watch->handle, fd) != 0) {
      // `uv_poll_init` failed (e.g., `/dev/null` or regular file); the handle
      // is uninitialized, so delete the wrapper directly without `uv_close`.
      delete watch;
      return kInvalidWatchId;
    }
    watch->handle.data = watch;

    const int uv_mask = ToUvPollEvents(interest);
    if (uv_mask != 0) {
      if (uv_poll_start(&watch->handle, uv_mask, &Impl::OnPoll) != 0) {
        watch->cb = nullptr;
        uv_close(reinterpret_cast<uv_handle_t*>(&watch->handle), &Impl::OnPollClose);
        return kInvalidWatchId;
      }
      watch->armed = true;
      SetWatchCountedActive(watch, true);
    }

    watches_.emplace(watch->id, watch);
    return watch->id;
  }

  bool UpdateFdOnLoop(WatchId id, PollEvents interest) {
    const auto it = watches_.find(id);
    if (it == watches_.end()) {
      return false;
    }

    PollWatch* watch = it->second;
    watch->interest = interest;

    const int uv_mask = ToUvPollEvents(interest);
    if (uv_mask == 0) {
      (void)uv_poll_stop(&watch->handle);
      watch->armed = false;
      if (!watch->in_oneshot_callback) {
        SetWatchCountedActive(watch, false);
      }
      return true;
    }

    if (uv_poll_start(&watch->handle, uv_mask, &Impl::OnPoll) != 0) {
      return false;
    }

    watch->armed = true;
    SetWatchCountedActive(watch, true);
    return true;
  }

  void RemoveFdOnLoop(WatchId id) {
    const auto it = watches_.find(id);
    if (it == watches_.end()) {
      return;
    }

    PollWatch* watch = it->second;
    watches_.erase(it);

    (void)uv_poll_stop(&watch->handle);
    watch->armed = false;
    watch->in_oneshot_callback = false;
    SetWatchCountedActive(watch, false);
    watch->cb = nullptr;

    // `uv_close` synchronously detaches `fd` from the loop's watcher table via
    // `uv__io_close`, making immediate `::close(fd)` safe after `RemoveFd` returns.
    uv_close(reinterpret_cast<uv_handle_t*>(&watch->handle), &Impl::OnPollClose);
  }

  TimerId AddTimerOnLoop(std::chrono::milliseconds interval, bool repeating, TimerCallback cb) {
    const auto clamped = std::max(std::chrono::milliseconds(0), interval);
    const uint64_t timeout_ms = static_cast<uint64_t>(clamped.count());
    // `libuv` treats `repeat == 0` as a one-shot timer, so clamp repeating
    // zero-delay timers to 1 ms to preserve repeating semantics without spinning.
    const uint64_t repeat_ms = repeating ? std::max<uint64_t>(1ULL, timeout_ms) : 0ULL;

    // Refresh `loop_.time` before arming so timers added while `!running_`
    // measure from current monotonic time instead of a stale timestamp.
    uv_update_time(&loop_);

    auto* timer = new TimerWatch();
    timer->owner = this;
    timer->id = next_timer_id_++;
    timer->repeating = repeating;
    timer->cb = std::move(cb);

    if (uv_timer_init(&loop_, &timer->handle) != 0) {
      delete timer;
      return kInvalidTimerId;
    }
    timer->handle.data = timer;

    if (uv_timer_start(&timer->handle, &Impl::OnTimer, timeout_ms, repeat_ms) != 0) {
      timer->cb = nullptr;
      uv_close(reinterpret_cast<uv_handle_t*>(&timer->handle), &Impl::OnTimerClose);
      return kInvalidTimerId;
    }

    timers_.emplace(timer->id, timer);
    return timer->id;
  }

  void RemoveTimerOnLoop(TimerId id) {
    const auto it = timers_.find(id);
    if (it == timers_.end()) {
      return;
    }

    TimerWatch* timer = it->second;
    timers_.erase(it);

    (void)uv_timer_stop(&timer->handle);
    timer->cb = nullptr;
    uv_close(reinterpret_cast<uv_handle_t*>(&timer->handle), &Impl::OnTimerClose);
  }

  SignalId AddSignalOnLoop(int signum, SignalCallback cb) {
    auto* sig = new SignalWatch();
    sig->owner = this;
    sig->id = next_signal_id_++;
    sig->signum = signum;
    sig->cb = std::move(cb);

    if (uv_signal_init(&loop_, &sig->handle) != 0) {
      delete sig;
      return kInvalidSignalId;
    }
    sig->handle.data = sig;

    if (uv_signal_start(&sig->handle, &Impl::OnSignal, signum) != 0) {
      sig->cb = nullptr;
      uv_close(reinterpret_cast<uv_handle_t*>(&sig->handle), &Impl::OnSignalClose);
      return kInvalidSignalId;
    }

    signals_.emplace(sig->id, sig);
    return sig->id;
  }

  bool RemoveSignalOnLoop(SignalId id) {
    const auto it = signals_.find(id);
    if (it == signals_.end()) {
      return false;
    }

    SignalWatch* sig = it->second;
    signals_.erase(it);

    (void)uv_signal_stop(&sig->handle);
    sig->cb = nullptr;
    uv_close(reinterpret_cast<uv_handle_t*>(&sig->handle), &Impl::OnSignalClose);
    return true;
  }

  void DestroyAllHandlesAndCloseLoop() {
    for (auto& [id, watch] : watches_) {
      (void)id;
      (void)uv_poll_stop(&watch->handle);
      watch->armed = false;
      watch->in_oneshot_callback = false;
      SetWatchCountedActive(watch, false);
      watch->cb = nullptr;
      uv_close(reinterpret_cast<uv_handle_t*>(&watch->handle), &Impl::OnPollClose);
    }
    watches_.clear();

    for (auto& [id, timer] : timers_) {
      (void)id;
      (void)uv_timer_stop(&timer->handle);
      timer->cb = nullptr;
      uv_close(reinterpret_cast<uv_handle_t*>(&timer->handle), &Impl::OnTimerClose);
    }
    timers_.clear();

    for (auto& [id, sig] : signals_) {
      (void)id;
      (void)uv_signal_stop(&sig->handle);
      sig->cb = nullptr;
      uv_close(reinterpret_cast<uv_handle_t*>(&sig->handle), &Impl::OnSignalClose);
    }
    signals_.clear();

    (void)uv_timer_stop(&poll_timeout_timer_);
    uv_close(reinterpret_cast<uv_handle_t*>(&poll_timeout_timer_), nullptr);
    uv_close(reinterpret_cast<uv_handle_t*>(&wake_async_), nullptr);

    // Drain every close callback so all heap-allocated handle wrappers are freed
    // cleanly before `uv_loop_close()`. Loop until `uv_run()` returns 0 so a
    // residual `loop_.stop_flag` from a re-entrant `Stop()` cannot leave close
    // callbacks undrained.
    while (uv_run(&loop_, UV_RUN_DEFAULT) != 0) {
    }

    const int rc = uv_loop_close(&loop_);
    assert(rc == 0);
    (void)rc;
  }
};

Result<std::unique_ptr<IoEventLoop>> IoEventLoop::Create() {
  auto impl = std::make_unique<Impl>();

  const int loop_rc = uv_loop_init(&impl->loop_);
  if (loop_rc != 0) {
    return Status::Errorf(ErrorCode::IO_ERROR, "IoEventLoop: uv_loop_init() failed ({})",
                          uv_strerror(loop_rc));
  }

  const int async_rc = uv_async_init(&impl->loop_, &impl->wake_async_, &Impl::OnWakeAsync);
  if (async_rc != 0) {
    (void)uv_loop_close(&impl->loop_);
    return Status::Errorf(ErrorCode::IO_ERROR, "IoEventLoop: uv_async_init() failed ({})",
                          uv_strerror(async_rc));
  }
  impl->wake_async_.data = impl.get();
  // Keep `wake_async_` unref'd while stopped so `PollOnce()` never blocks on it
  // when no user handles exist. `Start()` refs it for background execution.
  uv_unref(reinterpret_cast<uv_handle_t*>(&impl->wake_async_));

  const int timer_rc = uv_timer_init(&impl->loop_, &impl->poll_timeout_timer_);
  if (timer_rc != 0) {
    uv_close(reinterpret_cast<uv_handle_t*>(&impl->wake_async_), nullptr);
    (void)uv_run(&impl->loop_, UV_RUN_DEFAULT);
    (void)uv_loop_close(&impl->loop_);
    return Status::Errorf(ErrorCode::IO_ERROR, "IoEventLoop: uv_timer_init() failed ({})",
                          uv_strerror(timer_rc));
  }
  impl->poll_timeout_timer_.data = impl.get();

  return std::unique_ptr<IoEventLoop>(new IoEventLoop(std::move(impl)));
}

IoEventLoop::IoEventLoop(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

IoEventLoop::~IoEventLoop() {
  if (impl_ == nullptr) {
    return;
  }

  Stop();
  impl_->DestroyAllHandlesAndCloseLoop();
}

Status IoEventLoop::Start() {
  std::lock_guard<std::mutex> lock(impl_->lifecycle_mu_);
  if (impl_->running_ || impl_->stopping_) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "IoEventLoop: already running");
  }

  {
    std::lock_guard<std::mutex> tlock(impl_->task_mu_);
    impl_->stop_requested_ = false;
  }

  // Ref `wake_async_` BEFORE spawning `io_thread_` (happens-before `ThreadMain()`
  // starts) so `uv_run(UV_RUN_DEFAULT)` stays alive waiting for cross-thread
  // wakeups even when zero user handles are registered.
  uv_ref(reinterpret_cast<uv_handle_t*>(&impl_->wake_async_));

  impl_->running_ = true;
  impl_->self_stop_requested_ = false;
  impl_->thread_exited_ = false;
  impl_->running_atomic_.store(true, std::memory_order_release);
  impl_->io_thread_ = std::thread([impl = impl_.get()]() { impl->ThreadMain(); });
  impl_->io_thread_id_ = impl_->io_thread_.get_id();

  return Status::Ok();
}

void IoEventLoop::Stop() {
  std::thread thread_to_join;

  {
    std::unique_lock<std::mutex> lock(impl_->lifecycle_mu_);

    // Defensive guard: if invoked re-entrantly from the I/O thread itself,
    // record `self_stop_requested_` and stop the loop without attempting to
    // self-join. Concurrent `RunOnLoopSync()` callers wait for `thread_exited_`.
    if (impl_->running_ && !impl_->thread_exited_ &&
        std::this_thread::get_id() == impl_->io_thread_id_) {
      impl_->self_stop_requested_ = true;
      {
        std::lock_guard<std::mutex> tlock(impl_->task_mu_);
        impl_->stop_requested_ = true;
      }
      uv_stop(&impl_->loop_);
      return;
    }

    // Serialize concurrent `Stop()` callers on `stop_generation_` so a rapid
    // `Start()` right after the first `Stop()` completes cannot trap a waiting
    // second `Stop()` caller.
    if (impl_->stopping_) {
      const uint64_t seen_gen = impl_->stop_generation_;
      impl_->lifecycle_cv_.wait(lock,
                                [this, seen_gen]() { return impl_->stop_generation_ != seen_gen; });
      return;
    }

    if (!impl_->running_) {
      return;
    }

    impl_->stopping_ = true;

    {
      std::lock_guard<std::mutex> tlock(impl_->task_mu_);
      impl_->stop_requested_ = true;
    }

    (void)uv_async_send(&impl_->wake_async_);
    thread_to_join = std::move(impl_->io_thread_);
  }

  if (thread_to_join.joinable()) {
    thread_to_join.join();
  }

  // Destroy any dropped `pending_tasks_` strictly outside `task_mu_` and
  // `lifecycle_mu_` so captured destructors cannot deadlock with loop locks.
  std::vector<TaskCallback> dropped_tasks;
  {
    std::lock_guard<std::mutex> lock(impl_->lifecycle_mu_);
    impl_->running_ = false;
    impl_->stopping_ = false;
    impl_->self_stop_requested_ = false;
    impl_->thread_exited_ = false;
    impl_->running_atomic_.store(false, std::memory_order_release);
    impl_->io_thread_id_ = std::thread::id{};
    ++impl_->stop_generation_;

    {
      std::lock_guard<std::mutex> tlock(impl_->task_mu_);
      impl_->stop_requested_ = false;
      dropped_tasks.swap(impl_->pending_tasks_);
    }

    impl_->lifecycle_cv_.notify_all();
  }
}

bool IoEventLoop::IsRunning() const noexcept {
  return impl_->running_atomic_.load(std::memory_order_acquire);
}

WatchId IoEventLoop::AddFd(int fd, PollEvents interest, FdCallback cb, bool oneshot) {
  if (fd < 0 || !cb) {
    return kInvalidWatchId;
  }

  WatchId assigned_id = kInvalidWatchId;
  impl_->RunOnLoopSyncImpl(
      [&]() { assigned_id = impl_->AddFdOnLoop(fd, interest, std::move(cb), oneshot); });
  return assigned_id;
}

bool IoEventLoop::UpdateFd(WatchId id, PollEvents interest) {
  if (id == kInvalidWatchId) {
    return false;
  }

  bool updated = false;
  impl_->RunOnLoopSyncImpl([&]() { updated = impl_->UpdateFdOnLoop(id, interest); });
  return updated;
}

void IoEventLoop::RemoveFd(WatchId id) {
  if (id == kInvalidWatchId) {
    return;
  }

  impl_->RunOnLoopSyncImpl([&]() { impl_->RemoveFdOnLoop(id); });
}

TimerId IoEventLoop::AddTimer(std::chrono::milliseconds interval, bool repeating,
                              TimerCallback cb) {
  if (!cb) {
    return kInvalidTimerId;
  }

  TimerId assigned_id = kInvalidTimerId;
  impl_->RunOnLoopSyncImpl(
      [&]() { assigned_id = impl_->AddTimerOnLoop(interval, repeating, std::move(cb)); });
  return assigned_id;
}

void IoEventLoop::RemoveTimer(TimerId id) {
  if (id == kInvalidTimerId) {
    return;
  }

  impl_->RunOnLoopSyncImpl([&]() { impl_->RemoveTimerOnLoop(id); });
}

SignalId IoEventLoop::AddSignal(int signum, SignalCallback cb) {
  if (signum <= 0 || !cb) {
    return kInvalidSignalId;
  }

  SignalId assigned_id = kInvalidSignalId;
  impl_->RunOnLoopSyncImpl([&]() { assigned_id = impl_->AddSignalOnLoop(signum, std::move(cb)); });
  return assigned_id;
}

bool IoEventLoop::RemoveSignal(SignalId id) {
  if (id == kInvalidSignalId) {
    return false;
  }

  bool removed = false;
  impl_->RunOnLoopSyncImpl([&]() { removed = impl_->RemoveSignalOnLoop(id); });
  return removed;
}

void IoEventLoop::Post(TaskCallback task) {
  if (!task) {
    return;
  }

  {
    std::lock_guard<std::mutex> tlock(impl_->task_mu_);
    impl_->pending_tasks_.push_back(std::move(task));
  }

  // Strictly non-blocking: `uv_async_send` is thread-safe and lock-free.
  (void)uv_async_send(&impl_->wake_async_);
}

void IoEventLoop::RunOnLoopSync(TaskCallback task) {
  impl_->RunOnLoopSyncImpl(std::move(task));
}

bool IoEventLoop::HasActiveFdWatches() const noexcept {
  return impl_->active_fd_watches_.load(std::memory_order_acquire) > 0U;
}

size_t IoEventLoop::PollOnce(int timeout_ms) {
  if (IsRunning()) {
    return 0U;
  }

  uv_update_time(&impl_->loop_);
  impl_->iteration_dispatched_ = 0U;

  // 1. Drain posted tasks first so queued work runs without sleeping for `timeout_ms`.
  const size_t tasks_ran = impl_->DrainPendingTasksOnLoopThread();
  if (tasks_ran > 0U || timeout_ms == 0) {
    (void)uv_run(&impl_->loop_, UV_RUN_NOWAIT);
    return impl_->iteration_dispatched_;
  }

  // 2. If no active user handles exist, flush any pending close callbacks and
  //    return immediately without sleeping.
  if (!impl_->HasActiveUserHandles()) {
    (void)uv_run(&impl_->loop_, UV_RUN_NOWAIT);
    return impl_->iteration_dispatched_;
  }

  // 3. Bounded blocking poll using `poll_timeout_timer_`. Looping handles the
  //    case where a prior `RemoveFd`/`RemoveTimer` left closing handles on the
  //    loop (which causes the first `UV_RUN_ONCE` pass to poll with timeout 0
  //    to execute close callbacks before blocking on the actual deadline).
  if (timeout_ms > 0) {
    impl_->poll_timeout_fired_ = false;
    (void)uv_timer_start(&impl_->poll_timeout_timer_, &Impl::OnPollTimeout,
                         static_cast<uint64_t>(timeout_ms), 0ULL);

    while (impl_->iteration_dispatched_ == 0U && !impl_->poll_timeout_fired_ &&
           impl_->HasActiveUserHandles()) {
      const int still_alive = uv_run(&impl_->loop_, UV_RUN_ONCE);
      if (still_alive == 0) {
        break;
      }
    }

    (void)uv_timer_stop(&impl_->poll_timeout_timer_);

    // Drain any tasks posted by callbacks during this poll pass directly so
    // tasks queued from the last active/oneshot watch still run even when
    // `uv_loop_alive()` has dropped to 0 (and without an extra kernel poll).
    (void)impl_->DrainPendingTasksOnLoopThread();
    return impl_->iteration_dispatched_;
  }

  // 4. Unbounded blocking poll (`timeout_ms < 0`) until at least one user event fires.
  while (impl_->iteration_dispatched_ == 0U && impl_->HasActiveUserHandles()) {
    const int still_alive = uv_run(&impl_->loop_, UV_RUN_ONCE);
    if (still_alive == 0) {
      break;
    }
  }

  (void)impl_->DrainPendingTasksOnLoopThread();
  return impl_->iteration_dispatched_;
}

}  // namespace prism
