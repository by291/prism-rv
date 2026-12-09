#pragma once

// =============================================================================
// devices/virtio_async_dispatcher.hpp — Shared Async VirtIO Queue Dispatcher
// =============================================================================
//
// Non-template orchestration helper composed by asynchronous VirtIO device
// backends (`VirtioBlkBackend`, `VirtioFsBackend`) to share a single verified
// implementation of:
//   - Two-step `AsyncIoPool::TryReserve()` backpressure before popping guest
//     available descriptor chains (`PopAvail`), preventing dropped chains or
//     blocking syscalls while holding `VirtioMmioDevice::mu_`.
//   - Capacity-watcher registration on `AsyncIoPool` so cross-device saturation
//     automatically re-drains queues that observed backpressure.
//   - Monotonic `reset_gen_` generation guarding across both worker start and
//     `VirtioMmioDevice::WithLockedAccess()` completion writebacks so stale
//     pre-reset work never mutates post-reset guest memory, used rings, or IRQs.
//   - In-flight worker tracking and blocking `Drain()` / `Detach()` barriers.
//
// LOCK ORDERING & TEARDOWN INVARIANTS:
//   1. Strict global lock order: `VirtioMmioDevice::mu_` ->
//      `VirtioAsyncDispatcher::mu_` (never reversed). Backends with their own
//      leaf locks (e.g. `VirtioBlkBackend::flush_mu_`) must never nest them
//      with `VirtioAsyncDispatcher::mu_`.
//   2. Owning backends MUST declare `VirtioAsyncDispatcher` as their LAST data
//      member AND explicitly call `Detach(on_drained)` at the top of their
//      destructor before closing backing files or destroying sub-objects.
// =============================================================================

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>

namespace prism {

class AsyncIoPool;
class VirtioMmioDevice;
class VirtioTransportAccess;
struct VirtqChain;

// Reusable asynchronous VirtIO queue dispatcher over a shared `AsyncIoPool`.
class VirtioAsyncDispatcher {
 public:
  // Upper bound on per-device virtqueues tracked for backpressure re-draining.
  static constexpr size_t kMaxQueues = 4U;

  // Outcome returned by a backend's `prepare_fn` inside `DrainQueue`.
  enum class PrepareOutcome : uint8_t {
    SUBMIT,
    COMPLETED_INLINE,
  };

  // Work descriptor produced under `VirtioMmioDevice::mu_` for one popped chain.
  struct PreparedWork {
    PrepareOutcome outcome = PrepareOutcome::COMPLETED_INLINE;
    uint32_t inline_bytes_written = 0U;
    std::function<void()> worker_task{};
  };

  explicit VirtioAsyncDispatcher(size_t num_queues);
  ~VirtioAsyncDispatcher();

  VirtioAsyncDispatcher(const VirtioAsyncDispatcher&) = delete;
  VirtioAsyncDispatcher& operator=(const VirtioAsyncDispatcher&) = delete;
  VirtioAsyncDispatcher(VirtioAsyncDispatcher&&) = delete;
  VirtioAsyncDispatcher& operator=(VirtioAsyncDispatcher&&) = delete;

  // Returns `true` when both an `AsyncIoPool` and `VirtioMmioDevice` are attached.
  bool IsAttached() const noexcept { return pool_ != nullptr && transport_ != nullptr; }

  // Returns the current reset generation counter with acquire semantics.
  uint64_t ResetGen() const noexcept { return reset_gen_.load(std::memory_order_acquire); }

  // Attaches (or detaches when either pointer is null) an `AsyncIoPool` and
  // owning `VirtioMmioDevice`. Always detaches and drains any prior wiring
  // first, invoking `on_drained` once `in_flight_ == 0`.
  void Attach(AsyncIoPool* pool, VirtioMmioDevice* transport,
              std::function<void(uint32_t, VirtioTransportAccess&)> redrain_queue_fn,
              const std::function<void()>& on_drained = {});

  // Unregisters the pool capacity watcher, clears pending re-drain flags,
  // blocks until all in-flight worker tasks exit (`Drain(on_drained)`), and
  // resets the pool/transport bindings.
  void Detach(const std::function<void()>& on_drained = {});

  // Non-blocking reset hook safe to invoke under `VirtioMmioDevice::mu_`.
  // Increments `reset_gen_`, clears all `pending_redrain_` flags, notifies
  // `drain_cv_` under `mu_`, and returns the new generation number.
  uint64_t BeginReset() noexcept;

  // Blocks until `in_flight_ == 0`, then invokes `on_drained` (if non-empty)
  // after releasing `mu_`. Must NOT be called while holding `VirtioMmioDevice::mu_`.
  void Drain(const std::function<void()>& on_drained = {});

  // Drains available chains from `queue_idx` under `VirtioMmioDevice::mu_`,
  // reserving pool capacity prior to each `PopAvail`, invoking `prepare_fn`,
  // completing inline errors immediately, or submitting worker tasks guarded by
  // `in_flight_` tracking and an early `reset_gen_` check.
  void DrainQueue(uint32_t queue_idx, VirtioTransportAccess& transport,
                  const std::function<PreparedWork(const VirtqChain&, VirtioTransportAccess&,
                                                   uint64_t gen)>& prepare_fn);

  // Acquires `VirtioMmioDevice::mu_` via `WithLockedAccess`, drops stale
  // completions when `reset_gen_ != expected_gen`, runs `writeback_fn` to write
  // guest DMA results, pushes `{head_idx, bytes_written}` to the used ring
  // (raising an IRQ only if `PushUsed` succeeds), and re-drains `queue_idx` if
  // backpressure left `pending_redrain_[queue_idx]` set.
  void CompleteOnTransport(uint64_t expected_gen, uint32_t queue_idx, uint16_t head_idx,
                           const std::function<uint32_t(VirtioTransportAccess&)>& writeback_fn);

 private:
  size_t num_queues_ = 0U;
  AsyncIoPool* pool_ = nullptr;
  VirtioMmioDevice* transport_ = nullptr;
  uint64_t capacity_watcher_id_ = 0ULL;
  std::function<void(uint32_t, VirtioTransportAccess&)> redrain_queue_fn_;

  std::atomic<uint64_t> reset_gen_{0ULL};
  std::array<std::atomic<bool>, kMaxQueues> pending_redrain_{};

  // Lock ordering: `VirtioMmioDevice::mu_` -> `VirtioAsyncDispatcher::mu_`.
  std::mutex mu_;
  std::condition_variable drain_cv_;
  size_t in_flight_ = 0U;
};

}  // namespace prism
