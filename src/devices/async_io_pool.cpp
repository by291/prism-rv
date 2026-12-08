// =============================================================================
// devices/async_io_pool.cpp — Shared Bounded Multi-Worker Async I/O Pool
// =============================================================================

#include "devices/async_io_pool.hpp"

#include <algorithm>
#include <cassert>
#include <utility>

namespace prism {

size_t AsyncIoPool::DefaultWorkerCount() noexcept {
  const size_t hw = static_cast<size_t>(std::thread::hardware_concurrency());
  return std::clamp<size_t>(hw, 2U, 4U);
}

AsyncIoPool::AsyncIoPool(size_t num_workers, size_t max_queue_depth,
                         std::function<void()> on_idle_wake)
    : worker_count_(std::max<size_t>(1U, num_workers)),
      max_queue_depth_(std::max<size_t>(1U, max_queue_depth)),
      on_idle_wake_(std::move(on_idle_wake)) {
  workers_.reserve(worker_count_);
  for (size_t i = 0U; i < worker_count_; ++i) {
    workers_.emplace_back([this]() { WorkerLoop(); });
  }
}

AsyncIoPool::~AsyncIoPool() {
  Shutdown();
}

bool AsyncIoPool::TryReserve() noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  if (stopping_) {
    return false;
  }

  if (reserved_ + queue_.size() >= max_queue_depth_) {
    had_backpressure_ = true;
    return false;
  }

  ++reserved_;
  active_tasks_.fetch_add(1U, std::memory_order_acq_rel);
  return true;
}

void AsyncIoPool::CancelReservation() noexcept {
  bool wake_one = false;
  bool wake_all = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    assert(reserved_ > 0U);
    --reserved_;

    // Wake every worker if `Shutdown()` is waiting for the final reserved slot
    // to finish draining so workers can observe `stopping_ && reserved_ == 0U`.
    // Otherwise, if another thread observed backpressure while we held this
    // temporary reservation, delegate watcher notification to a worker thread so
    // this caller never re-enters `VirtioMmioDevice::mu_` inline.
    if (stopping_ && reserved_ == 0U) {
      wake_all = true;
    } else if (had_backpressure_ && !stopping_ && (reserved_ + queue_.size() < max_queue_depth_)) {
      had_backpressure_ = false;
      capacity_notify_pending_ = true;
      wake_one = true;
    }
  }

  if (wake_all) {
    cv_.notify_all();
  } else if (wake_one) {
    cv_.notify_one();
  }

  ReleaseActiveTask();
}

void AsyncIoPool::SubmitReserved(std::function<void()> task) {
  bool wake_all = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    assert(reserved_ > 0U);
    --reserved_;
    queue_.push_back(std::move(task));
    // Wake all workers on the final post-`Shutdown()` submission so one pops
    // the task while remaining workers exit on `stopping_ && reserved_ == 0U`.
    wake_all = stopping_ && (reserved_ == 0U);
  }

  if (wake_all) {
    cv_.notify_all();
  } else {
    cv_.notify_one();
  }
}

bool AsyncIoPool::TrySubmit(std::function<void()> task) {
  if (!TryReserve()) {
    return false;
  }

  SubmitReserved(std::move(task));
  return true;
}

uint64_t AsyncIoPool::RegisterCapacityWatcher(std::function<void()> on_capacity) {
  if (!on_capacity) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);
  const uint64_t id = next_watcher_id_++;
  capacity_watchers_.emplace(id, std::move(on_capacity));
  return id;
}

void AsyncIoPool::UnregisterCapacityWatcher(uint64_t watcher_id) {
  if (watcher_id == 0ULL) {
    return;
  }

  std::unique_lock<std::mutex> lock(mu_);
  capacity_watchers_.erase(watcher_id);

  // Wait for any in-flight capacity watcher callbacks running on worker threads
  // so the caller can safely destroy its backend immediately upon return.
  watcher_cv_.wait(lock, [this]() { return active_watcher_calls_ == 0U; });
}

void AsyncIoPool::Shutdown() {
  std::vector<std::thread> to_join;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!stopping_) {
      stopping_ = true;
      capacity_notify_pending_ = false;
      had_backpressure_ = false;
    }
    to_join.swap(workers_);
  }

  cv_.notify_all();
  for (std::thread& worker : to_join) {
    if (worker.joinable()) {
      worker.join();
    }
  }
}

void AsyncIoPool::ReleaseActiveTask() noexcept {
  // Fire the idle wake callback strictly outside `mu_` when the final reserved,
  // queued, or executing task drains to zero so a parked headless WFI hart
  // wakes and re-checks its pending IRQ / halt condition.
  if (active_tasks_.fetch_sub(1U, std::memory_order_acq_rel) == 1U && on_idle_wake_) {
    on_idle_wake_();
  }
}

void AsyncIoPool::NotifyCapacityWatchers() {
  std::vector<std::function<void()>> snapshot;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (stopping_ || capacity_watchers_.empty()) {
      return;
    }

    snapshot.reserve(capacity_watchers_.size());
    for (const auto& [id, cb] : capacity_watchers_) {
      (void)id;
      snapshot.push_back(cb);
    }
    ++active_watcher_calls_;
  }

  for (const auto& cb : snapshot) {
    cb();
  }

  {
    std::lock_guard<std::mutex> lock(mu_);
    assert(active_watcher_calls_ > 0U);
    --active_watcher_calls_;
    if (active_watcher_calls_ == 0U) {
      watcher_cv_.notify_all();
    }
  }
}

void AsyncIoPool::WorkerLoop() {
  while (true) {
    std::function<void()> task;
    bool run_watchers = false;

    {
      std::unique_lock<std::mutex> lock(mu_);
      // Keep workers alive while `reserved_ > 0U` even when `stopping_` is set
      // so concurrent `SubmitReserved()` callers never enqueue into a dead pool.
      cv_.wait(lock, [this]() {
        return !queue_.empty() || capacity_notify_pending_ || (stopping_ && reserved_ == 0U);
      });

      if (!queue_.empty()) {
        // Strict FIFO pop order ensures any barrier task (`VIRTIO_BLK_T_FLUSH`)
        // is only popped after all earlier submissions have been popped or run.
        task = std::move(queue_.front());
        queue_.pop_front();

        if (had_backpressure_ && !stopping_ && (reserved_ + queue_.size() < max_queue_depth_)) {
          had_backpressure_ = false;
          run_watchers = true;
        }
      } else if (capacity_notify_pending_) {
        capacity_notify_pending_ = false;
        run_watchers = !stopping_;
      } else if (stopping_ && reserved_ == 0U) {
        return;
      }
    }

    // Notify waiting devices immediately after freeing a queue slot so sibling
    // workers can pick up backpressured chains while this worker runs `task`.
    if (run_watchers) {
      NotifyCapacityWatchers();
    }

    if (task) {
      task();
      ReleaseActiveTask();
    }
  }
}

}  // namespace prism
