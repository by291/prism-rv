// =============================================================================
// devices/virtio_async_dispatcher.cpp — Shared Async VirtIO Queue Dispatcher
// =============================================================================

#include "devices/virtio_async_dispatcher.hpp"

#include <algorithm>
#include <cassert>
#include <utility>

#include "devices/async_io_pool.hpp"
#include "devices/virtio_mmio.hpp"

namespace prism {

VirtioAsyncDispatcher::VirtioAsyncDispatcher(size_t num_queues)
    : num_queues_(std::min(num_queues, kMaxQueues)) {
  assert(num_queues <= kMaxQueues);

  for (auto& flag : pending_redrain_) {
    flag.store(false, std::memory_order_relaxed);
  }
}

VirtioAsyncDispatcher::~VirtioAsyncDispatcher() {
  Detach();
}

void VirtioAsyncDispatcher::Attach(
    AsyncIoPool* pool, VirtioMmioDevice* transport,
    std::function<void(uint32_t, VirtioTransportAccess&)> redrain_queue_fn,
    const std::function<void()>& on_drained) {
  Detach(on_drained);

  if (pool == nullptr || transport == nullptr) {
    return;
  }

  pool_ = pool;
  transport_ = transport;
  redrain_queue_fn_ = std::move(redrain_queue_fn);

  // Register a capacity watcher so if a sibling device saturates the shared
  // `AsyncIoPool` while this backend has `in_flight_ == 0`, freeing any slot
  // wakes every queue with `pending_redrain_` armed.
  capacity_watcher_id_ = pool_->RegisterCapacityWatcher([this]() {
    bool any_pending = false;
    for (size_t q = 0U; q < num_queues_; ++q) {
      if (pending_redrain_[q].load(std::memory_order_acquire)) {
        any_pending = true;
        break;
      }
    }
    if (!any_pending) {
      return;
    }

    transport_->WithLockedAccess([this](VirtioTransportAccess& access) {
      if (!redrain_queue_fn_) {
        return;
      }
      for (size_t q = 0U; q < num_queues_; ++q) {
        if (pending_redrain_[q].load(std::memory_order_acquire)) {
          redrain_queue_fn_(static_cast<uint32_t>(q), access);
        }
      }
    });
  });
}

void VirtioAsyncDispatcher::Detach(const std::function<void()>& on_drained) {
  if (pool_ != nullptr && capacity_watcher_id_ != 0ULL) {
    pool_->UnregisterCapacityWatcher(capacity_watcher_id_);
    capacity_watcher_id_ = 0ULL;
  }

  for (size_t q = 0U; q < num_queues_; ++q) {
    pending_redrain_[q].store(false, std::memory_order_release);
  }

  Drain(on_drained);

  pool_ = nullptr;
  transport_ = nullptr;
  redrain_queue_fn_ = {};
}

uint64_t VirtioAsyncDispatcher::BeginReset() noexcept {
  const uint64_t new_gen = reset_gen_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  for (size_t q = 0U; q < num_queues_; ++q) {
    pending_redrain_[q].store(false, std::memory_order_release);
  }

  // Wake any `mu_`-synchronized waiters without blocking under `VirtioMmioDevice::mu_`.
  std::lock_guard<std::mutex> lock(mu_);
  drain_cv_.notify_all();
  return new_gen;
}

void VirtioAsyncDispatcher::Drain(const std::function<void()>& on_drained) {
  {
    std::unique_lock<std::mutex> lock(mu_);
    drain_cv_.wait(lock, [this]() { return in_flight_ == 0U; });
  }

  if (on_drained) {
    on_drained();
  }
}

void VirtioAsyncDispatcher::DrainQueue(
    uint32_t queue_idx, VirtioTransportAccess& transport,
    const std::function<PreparedWork(const VirtqChain&, VirtioTransportAccess&, uint64_t gen)>&
        prepare_fn) {
  if (!IsAttached() || queue_idx >= num_queues_) {
    return;
  }

  VirtqChain chain{};
  chain.descs.reserve(8U);

  bool completed_inline = false;

  while (true) {
    // Reserve bounded queue capacity BEFORE popping from the guest `avail`
    // ring so backpressure leaves unpopped chains intact for automatic re-drain
    // instead of dropping chains or running blocking I/O under `VirtioMmioDevice::mu_`.
    if (!pool_->TryReserve()) {
      pending_redrain_[queue_idx].store(true, std::memory_order_release);
      break;
    }

    if (!transport.PopAvail(queue_idx, chain)) {
      pool_->CancelReservation();
      pending_redrain_[queue_idx].store(false, std::memory_order_release);
      break;
    }

    const uint64_t gen = reset_gen_.load(std::memory_order_acquire);
    PreparedWork work = prepare_fn(chain, transport, gen);

    if (work.outcome == PrepareOutcome::COMPLETED_INLINE) {
      pool_->CancelReservation();
      if (transport.PushUsed(queue_idx, chain.head_idx, work.inline_bytes_written)) {
        completed_inline = true;
      }
      continue;
    }

    {
      // Strict lock order: `VirtioMmioDevice::mu_` -> `VirtioAsyncDispatcher::mu_`.
      std::lock_guard<std::mutex> lock(mu_);
      ++in_flight_;
    }

    pool_->SubmitReserved([this, gen, task = std::move(work.worker_task)]() mutable {
      struct InFlightGuard {
        VirtioAsyncDispatcher& self;
        ~InFlightGuard() {
          std::lock_guard<std::mutex> lock(self.mu_);
          if (self.in_flight_ > 0U) {
            --self.in_flight_;
          }
          if (self.in_flight_ == 0U) {
            self.drain_cv_.notify_all();
          }
        }
      } guard{*this};

      // Move `task` into a local declared after `guard` so any captures inside
      // `worker_task` are destroyed strictly before `in_flight_` drops to zero
      // and `Drain()` is allowed to return.
      auto local_task = std::move(task);

      // Abort early if the device was already reset while this job sat queued.
      if (reset_gen_.load(std::memory_order_acquire) != gen) {
        return;
      }

      if (local_task) {
        local_task();
      }
    });
  }

  if (completed_inline) {
    transport.RaiseUsedIrq();
  }
}

void VirtioAsyncDispatcher::CompleteOnTransport(
    uint64_t expected_gen, uint32_t queue_idx, uint16_t head_idx,
    const std::function<uint32_t(VirtioTransportAccess&)>& writeback_fn) {
  if (transport_ == nullptr) {
    return;
  }

  transport_->WithLockedAccess([&](VirtioTransportAccess& access) {
    // Re-check reset generation under `VirtioMmioDevice::mu_` so a concurrent
    // guest reset never observes stale DMA writes, used entries, or IRQs.
    if (reset_gen_.load(std::memory_order_acquire) != expected_gen) {
      return;
    }

    const uint32_t bytes_written = writeback_fn ? writeback_fn(access) : 0U;

    if (access.PushUsed(queue_idx, head_idx, bytes_written)) {
      access.RaiseUsedIrq();
    }

    if (queue_idx < num_queues_ && pending_redrain_[queue_idx].load(std::memory_order_acquire) &&
        redrain_queue_fn_) {
      redrain_queue_fn_(queue_idx, access);
    }
  });
}

}  // namespace prism
