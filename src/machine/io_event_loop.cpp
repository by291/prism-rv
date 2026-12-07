// =============================================================================
// machine/io_event_loop.cpp — Portable POSIX `poll()` Host Async I/O Event Loop
// =============================================================================

#include "machine/io_event_loop.hpp"

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace prism {
namespace {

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

short ToPosixEvents(PollEvents interest) noexcept {
  short mask = 0;
  if (HasEvent(interest, PollEvents::kRead)) {
    mask |= POLLIN;
  }
  if (HasEvent(interest, PollEvents::kWrite)) {
    mask |= POLLOUT;
  }
  return mask;
}

PollEvents FromPosixRevents(short revents) noexcept {
  PollEvents out = PollEvents::kNone;
  if ((revents & POLLIN) != 0) {
    out = out | PollEvents::kRead;
  }
  if ((revents & POLLOUT) != 0) {
    out = out | PollEvents::kWrite;
  }
  if ((revents & (POLLERR | POLLNVAL)) != 0) {
    out = out | PollEvents::kError;
  }
  if ((revents & POLLHUP) != 0) {
    out = out | PollEvents::kHangUp;
  }
  return out;
}

}  // namespace

Result<std::unique_ptr<IoEventLoop>> IoEventLoop::Create() {
  int pipe_fds[2] = {-1, -1};
  if (::pipe(pipe_fds) != 0) {
    return Status::Errorf(ErrorCode::IO_ERROR, "IoEventLoop: pipe() failed (errno={})", errno);
  }

  if (!ConfigureNonBlockingCloexec(pipe_fds[0]) || !ConfigureNonBlockingCloexec(pipe_fds[1])) {
    const int saved_errno = errno;
    ::close(pipe_fds[0]);
    ::close(pipe_fds[1]);
    return Status::Errorf(ErrorCode::IO_ERROR,
                          "IoEventLoop: failed to configure self-pipe (errno={})", saved_errno);
  }

  return std::unique_ptr<IoEventLoop>(new IoEventLoop(pipe_fds[0], pipe_fds[1]));
}

IoEventLoop::IoEventLoop(int wake_read_fd, int wake_write_fd) noexcept
    : wake_read_fd_(wake_read_fd), wake_write_fd_(wake_write_fd) {}

IoEventLoop::~IoEventLoop() {
  Stop();

  if (wake_read_fd_ >= 0) {
    ::close(wake_read_fd_);
    wake_read_fd_ = -1;
  }
  if (wake_write_fd_ >= 0) {
    ::close(wake_write_fd_);
    wake_write_fd_ = -1;
  }
}

Status IoEventLoop::Start() {
  std::lock_guard<std::mutex> lock(mu_);
  if (running_) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "IoEventLoop: already running");
  }

  stop_requested_ = false;
  thread_exited_ = false;
  running_ = true;
  io_thread_ = std::thread([this]() { ThreadMain(); });
  io_thread_id_ = io_thread_.get_id();
  return Status::Ok();
}

void IoEventLoop::Stop() {
  std::thread thread_to_join;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!running_) {
      return;
    }

    stop_requested_ = true;
    SignalWake();
    thread_to_join = std::move(io_thread_);
  }

  if (thread_to_join.joinable()) {
    thread_to_join.join();
  }

  {
    std::lock_guard<std::mutex> lock(mu_);
    running_ = false;
    stop_requested_ = false;
    io_thread_id_ = std::thread::id{};
    pending_tasks_.clear();
    sync_cv_.notify_all();
  }
}

bool IoEventLoop::IsRunning() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return running_;
}

WatchId IoEventLoop::AddFd(int fd, PollEvents interest, FdCallback cb, bool oneshot) {
  if (fd < 0 || !cb) {
    return kInvalidWatchId;
  }

  WatchId assigned_id = kInvalidWatchId;
  {
    std::lock_guard<std::mutex> lock(mu_);
    assigned_id = next_watch_id_++;

    FdWatch watch{};
    watch.id = assigned_id;
    watch.fd = fd;
    watch.interest = interest;
    watch.oneshot = oneshot;
    watch.armed = true;
    watch.cb = std::move(cb);
    watches_.push_back(std::move(watch));

    SignalWake();
  }

  return assigned_id;
}

bool IoEventLoop::UpdateFd(WatchId id, PollEvents interest) {
  if (id == kInvalidWatchId) {
    return false;
  }

  std::lock_guard<std::mutex> lock(mu_);
  for (FdWatch& watch : watches_) {
    if (watch.id == id) {
      watch.interest = interest;
      watch.armed = true;
      SignalWake();
      return true;
    }
  }

  return false;
}

void IoEventLoop::RemoveFd(WatchId id) {
  if (id == kInvalidWatchId) {
    return;
  }

  std::unique_lock<std::mutex> lock(mu_);
  const auto it =
      std::find_if(watches_.begin(), watches_.end(), [id](const FdWatch& w) { return w.id == id; });
  if (it != watches_.end()) {
    watches_.erase(it);
  }

  if (!running_ || std::this_thread::get_id() == io_thread_id_) {
    return;
  }

  // Wake any active `::poll()` pass and wait until the I/O thread has both
  // exited the old `::poll()` snapshot (dropping kernel references to `fd`)
  // and finished any in-flight callback belonging to `id`.
  const uint64_t target_epoch = poll_epoch_ + 1ULL;
  SignalWake();
  sync_cv_.wait(lock, [&]() {
    return thread_exited_ || (active_callback_watch_id_ != id && poll_epoch_ >= target_epoch);
  });
}

TimerId IoEventLoop::AddTimer(std::chrono::milliseconds interval, bool repeating,
                              TimerCallback cb) {
  if (!cb) {
    return kInvalidTimerId;
  }

  const auto clamped_interval = std::max(std::chrono::milliseconds(0), interval);
  TimerId assigned_id = kInvalidTimerId;
  {
    std::lock_guard<std::mutex> lock(mu_);
    assigned_id = next_timer_id_++;

    TimerEntry timer{};
    timer.id = assigned_id;
    timer.interval = clamped_interval;
    timer.next_deadline = std::chrono::steady_clock::now() + clamped_interval;
    timer.repeating = repeating;
    timer.cb = std::move(cb);
    timers_.push_back(std::move(timer));

    SignalWake();
  }

  return assigned_id;
}

void IoEventLoop::RemoveTimer(TimerId id) {
  if (id == kInvalidTimerId) {
    return;
  }

  std::unique_lock<std::mutex> lock(mu_);
  const auto it = std::find_if(timers_.begin(), timers_.end(),
                               [id](const TimerEntry& t) { return t.id == id; });
  if (it != timers_.end()) {
    timers_.erase(it);
  }

  if (!running_ || std::this_thread::get_id() == io_thread_id_) {
    return;
  }

  SignalWake();
  sync_cv_.wait(lock, [&]() { return thread_exited_ || active_callback_timer_id_ != id; });
}

void IoEventLoop::Post(TaskCallback task) {
  if (!task) {
    return;
  }

  std::lock_guard<std::mutex> lock(mu_);
  pending_tasks_.push_back(std::move(task));
  SignalWake();
}

bool IoEventLoop::HasActiveFdWatches() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  for (const FdWatch& watch : watches_) {
    // Treat an in-flight oneshot callback as still active until it finishes so
    // callers checking wake sources never observe a transient false gap between
    // oneshot auto-disarm and the callback setting its wake flag.
    if (watch.armed || watch.id == active_callback_watch_id_) {
      return true;
    }
  }
  return false;
}

size_t IoEventLoop::PollOnce(int timeout_ms) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (running_) {
      return 0U;
    }
  }
  return RunIteration(timeout_ms);
}

void IoEventLoop::ThreadMain() {
  for (;;) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_requested_) {
        break;
      }
    }

    (void)RunIteration(/*max_timeout_ms=*/-1);
  }

  // Signal completion before returning so any concurrent `RemoveFd`/`RemoveTimer`
  // barrier wakes cleanly while `Stop()` joins the thread.
  std::lock_guard<std::mutex> lock(mu_);
  thread_exited_ = true;
  sync_cv_.notify_all();
}

int IoEventLoop::ComputeEffectiveTimeoutMsLocked(int max_timeout_ms) const noexcept {
  if (timers_.empty()) {
    return max_timeout_ms;
  }

  const auto now = std::chrono::steady_clock::now();
  auto earliest = timers_.front().next_deadline;
  for (size_t i = 1U; i < timers_.size(); ++i) {
    if (timers_[i].next_deadline < earliest) {
      earliest = timers_[i].next_deadline;
    }
  }

  int timer_ms = 0;
  if (earliest > now) {
    const auto diff_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(earliest - now).count();
    // Round up fractional milliseconds by 1 ms so `::poll()` does not wake
    // slightly early and spin before the deadline actually arrives.
    const auto clamped =
        std::min<int64_t>(diff_ms + 1, static_cast<int64_t>(std::numeric_limits<int>::max()));
    timer_ms = static_cast<int>(clamped);
  }

  if (max_timeout_ms < 0) {
    return timer_ms;
  }
  return std::min(max_timeout_ms, timer_ms);
}

size_t IoEventLoop::RunIteration(int max_timeout_ms) {
  struct PollSnapshot {
    WatchId id = kInvalidWatchId;
    int fd = -1;
  };

  std::vector<struct pollfd> pfds;
  std::vector<PollSnapshot> snapshot;
  int timeout_ms = max_timeout_ms;

  {
    std::lock_guard<std::mutex> lock(mu_);
    if (stop_requested_) {
      return 0U;
    }

    pfds.reserve(watches_.size() + 1U);
    snapshot.reserve(watches_.size());

    // Index 0 is always the internal self-pipe used for cross-thread wakeups.
    struct pollfd wake_pfd{};
    wake_pfd.fd = wake_read_fd_;
    wake_pfd.events = POLLIN;
    pfds.push_back(wake_pfd);

    for (const FdWatch& watch : watches_) {
      if (!watch.armed) {
        continue;
      }
      struct pollfd pfd{};
      pfd.fd = watch.fd;
      pfd.events = ToPosixEvents(watch.interest);
      pfds.push_back(pfd);
      snapshot.push_back(PollSnapshot{.id = watch.id, .fd = watch.fd});
    }

    timeout_ms = pending_tasks_.empty() ? ComputeEffectiveTimeoutMsLocked(max_timeout_ms) : 0;
  }

  const int ready = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), timeout_ms);
  if (ready > 0 && (pfds[0].revents & POLLIN) != 0) {
    DrainWakePipe();
  }

  // Advance `poll_epoch_` immediately after `::poll()` returns so any thread
  // blocked in `RemoveFd` knows the kernel is no longer polling the old fd set.
  std::vector<TaskCallback> tasks;
  {
    std::lock_guard<std::mutex> lock(mu_);
    ++poll_epoch_;
    sync_cv_.notify_all();
    if (stop_requested_) {
      return 0U;
    }
    tasks.swap(pending_tasks_);
  }

  size_t dispatched = 0U;

  // 0. Dispatch posted cross-thread tasks without holding `mu_` across callbacks.
  for (TaskCallback& task : tasks) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_requested_) {
        return dispatched;
      }
    }
    task();
    ++dispatched;
  }

  // 1. Dispatch ready fd watches without holding `mu_` across callbacks.
  if (ready > 0) {
    for (size_t i = 0U; i < snapshot.size(); ++i) {
      const short revents = pfds[i + 1U].revents;
      if (revents == 0) {
        continue;
      }

      const PollEvents mapped = FromPosixRevents(revents);
      if (mapped == PollEvents::kNone) {
        continue;
      }

      FdCallback cb;
      const WatchId id = snapshot[i].id;
      const int fd = snapshot[i].fd;

      {
        std::lock_guard<std::mutex> lock(mu_);
        if (stop_requested_) {
          return dispatched;
        }

        const auto it = std::find_if(watches_.begin(), watches_.end(),
                                     [id](const FdWatch& w) { return w.id == id; });
        if (it == watches_.end() || !it->armed) {
          continue;
        }

        if (it->oneshot) {
          it->armed = false;
        }
        cb = it->cb;
        active_callback_watch_id_ = id;
      }

      cb(fd, mapped);
      ++dispatched;

      {
        std::lock_guard<std::mutex> lock(mu_);
        active_callback_watch_id_ = kInvalidWatchId;
        sync_cv_.notify_all();
      }
    }
  }

  // 2. Dispatch all due timers without holding `mu_` across callbacks.
  const auto now = std::chrono::steady_clock::now();
  std::vector<TimerId> candidate_ids;
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (const TimerEntry& t : timers_) {
      if (t.next_deadline <= now) {
        candidate_ids.push_back(t.id);
      }
    }
  }

  for (const TimerId id : candidate_ids) {
    TimerCallback cb;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_requested_) {
        return dispatched;
      }

      const auto it = std::find_if(timers_.begin(), timers_.end(),
                                   [id](const TimerEntry& t) { return t.id == id; });
      if (it == timers_.end() || it->next_deadline > now) {
        continue;
      }

      cb = it->cb;
      if (it->repeating) {
        it->next_deadline = now + it->interval;
      } else {
        timers_.erase(it);
      }
      active_callback_timer_id_ = id;
    }

    cb();
    ++dispatched;

    {
      std::lock_guard<std::mutex> lock(mu_);
      active_callback_timer_id_ = kInvalidTimerId;
      sync_cv_.notify_all();
    }
  }

  return dispatched;
}

void IoEventLoop::SignalWake() noexcept {
  if (wake_write_fd_ < 0) {
    return;
  }

  const uint8_t token = 1U;
  for (;;) {
    const ssize_t n = ::write(wake_write_fd_, &token, 1U);
    if (n >= 0 || errno != EINTR) {
      return;
    }
  }
}

void IoEventLoop::DrainWakePipe() noexcept {
  if (wake_read_fd_ < 0) {
    return;
  }

  uint8_t scratch[64];
  for (;;) {
    const ssize_t n = ::read(wake_read_fd_, scratch, sizeof(scratch));
    if (n > 0) {
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return;
  }
}

}  // namespace prism
