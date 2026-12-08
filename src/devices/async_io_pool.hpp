#pragma once

// =============================================================================
// devices/async_io_pool.hpp — Shared Bounded Multi-Worker Async I/O Pool
// =============================================================================
//
// Owns a fixed pool of host worker threads shared across asynchronous VirtIO
// peripherals (`VirtioBlkBackend` and `VirtioFsBackend`) so blocking host
// filesystem and disk syscalls (`pread`, `pwrite`, `fsync`, `openat`, etc.)
// execute off vCPU hart threads without stalling guest execution or sibling
// MMIO accesses.
//
// CONCURRENCY & BACKPRESSURE DESIGN:
//   1. Two-step reservation (`TryReserve` + `SubmitReserved` / `CancelReservation`)
//      lets VirtIO backends check bounded queue capacity BEFORE popping a guest
//      descriptor chain from `avail`, so saturated queues never drop chains and
//      never fall back to running blocking I/O under `VirtioMmioDevice::mu_`.
//   2. Tasks are popped strictly in FIFO order (`std::deque`), allowing
//      `VirtioBlkBackend` write barriers (`VIRTIO_BLK_T_FLUSH`) to wait for all
//      earlier `kReqOut` submissions without worker-pool starvation deadlocks.
//   3. Capacity watchers (`RegisterCapacityWatcher`) are invoked strictly on
//      worker threads (never inside `TryReserve` / `CancelReservation`) whenever
//      slots free up after backpressure, ensuring even cross-device saturation
//      cannot stall a sibling VirtIO device whose own `in_flight_ == 0`.
//   4. `HasInFlight()` tracks every reserved, queued, and executing task; when
//      the count transitions `1 -> 0`, `on_idle_wake_` fires outside `mu_` so a
//      headless hart parked in `WFI` re-evaluates its halt/IRQ condition.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace prism {

// Shared bounded FIFO worker thread pool for host-side asynchronous VirtIO I/O.
class AsyncIoPool {
 public:
  // Default upper bound on simultaneously reserved + queued tasks across all
  // attached VirtIO-blk and VirtIO-fs devices (exceeds the combined virtqueue
  // capacity of 1 block slot + 4 fs slots = 1664).
  static constexpr size_t kDefaultMaxQueueDepth = 2048U;

  // Resolves the default worker thread count: `clamp(hardware_concurrency, 2, 4)`.
  static size_t DefaultWorkerCount() noexcept;

  explicit AsyncIoPool(size_t num_workers = DefaultWorkerCount(),
                       size_t max_queue_depth = kDefaultMaxQueueDepth,
                       std::function<void()> on_idle_wake = {});
  ~AsyncIoPool();

  AsyncIoPool(const AsyncIoPool&) = delete;
  AsyncIoPool& operator=(const AsyncIoPool&) = delete;

  // Non-blocking capacity reservation called BEFORE popping a guest `avail`
  // descriptor chain. Returns `false` if shutting down or `reserved + queued`
  // has reached `max_queue_depth_`. Increments `active_tasks_` on success.
  bool TryReserve() noexcept;

  // Releases a slot acquired via `TryReserve()` when the caller does not submit
  // a task (for example, `PopAvail` returned `false` or the chain was invalid).
  void CancelReservation() noexcept;

  // Enqueues `task` into a slot previously acquired via `TryReserve()`. Never
  // blocks and cannot fail. Workers execute queued tasks in strict FIFO pop order.
  void SubmitReserved(std::function<void()> task);

  // Convenience wrapper (`TryReserve` + `SubmitReserved`) for standalone callers.
  bool TrySubmit(std::function<void()> task);

  // Registers a callback invoked from worker threads whenever queue capacity
  // frees up after a `TryReserve()` backpressure event. Returns a non-zero ID.
  uint64_t RegisterCapacityWatcher(std::function<void()> on_capacity);

  // Removes a previously registered capacity watcher and blocks until any
  // currently executing watcher callbacks have returned (guaranteeing safe
  // backend destruction without use-after-free).
  void UnregisterCapacityWatcher(uint64_t watcher_id);

  // Returns `true` iff any reserved, queued, or currently executing task exists.
  bool HasInFlight() const noexcept { return active_tasks_.load(std::memory_order_acquire) > 0U; }

  // Marks the pool as stopping, drains all already-queued tasks, and joins
  // every worker thread. Safe to call multiple times.
  void Shutdown();

  size_t WorkerCount() const noexcept { return worker_count_; }
  size_t MaxQueueDepth() const noexcept { return max_queue_depth_; }

 private:
  void WorkerLoop();
  void NotifyCapacityWatchers();
  void ReleaseActiveTask() noexcept;

  size_t worker_count_ = 0U;
  size_t max_queue_depth_ = kDefaultMaxQueueDepth;
  std::function<void()> on_idle_wake_;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable watcher_cv_;

  std::deque<std::function<void()>> queue_;
  size_t reserved_ = 0U;
  bool had_backpressure_ = false;
  bool capacity_notify_pending_ = false;
  bool stopping_ = false;

  uint64_t next_watcher_id_ = 1ULL;
  std::unordered_map<uint64_t, std::function<void()>> capacity_watchers_;
  size_t active_watcher_calls_ = 0U;

  std::atomic<size_t> active_tasks_{0U};
  std::vector<std::thread> workers_;
};

}  // namespace prism
