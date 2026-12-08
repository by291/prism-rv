#pragma once

// =============================================================================
// devices/virtio_fs.hpp — VirtIO-MMIO v2 Filesystem Device Backend (VirtIO 1.2)
// =============================================================================
//
// Implements the VirtIO 1.2 §5.11 filesystem peripheral (`DeviceID = 26`,
// mounted in QEMU `virt` Slots `4..7` at `0x1000_5000..0x1000_8000`, PLIC IRQs
// `5..8`) compatible with upstream Alpine Linux `virtiofs.ko` + `fuse.ko`:
//   - 40-byte device configuration space (`0x100..0x127`):
//       * `[0x00..0x23]`: 36-byte UTF-8 mount tag (zero-padded when < 36 bytes)
//       * `[0x24..0x27]`: little-endian `num_request_queues = 1`
//   - Two split virtqueues (no notification queue since `VIRTIO_FS_F_NOTIFICATION`
//     is not advertised):
//       * Queue `0` (`hiprio`):  `max_size = 128` (`FORGET`, `BATCH_FORGET`, `INTERRUPT`)
//       * Queue `1` (`request`): `max_size = 256` (normal FUSE v7.31 requests)
//   - Delegates all FUSE protocol decoding and sandboxed host filesystem access
//     to an owned, internally thread-safe `FuseServer` instance.
//   - Supports optional asynchronous offloading onto a shared `AsyncIoPool` via
//     `AttachAsyncIo()` with two-step `TryReserve()` backpressure, capacity
//     watcher re-drain, and generation-guarded two-phase reset (`OnReset` +
//     `DrainAsync` deferring `FuseServer::Reset()` until `in_flight_ == 0`).
//     When unattached (`AttachAsyncIo` not called), `OnQueueNotify` executes
//     synchronously inline for deterministic standalone unit tests.
// =============================================================================

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "devices/virtio_mmio.hpp"
#include "fs/fuse_protocol.hpp"
#include "fs/fuse_server.hpp"

namespace prism {

class AsyncIoPool;

// VirtIO 1.2 §5.11 filesystem device backend wrapping one sandboxed `FuseServer`.
class VirtioFsBackend final : public VirtioDeviceBackend {
 public:
  static constexpr uint32_t kDeviceIdFs = 26U;
  static constexpr uint32_t kQueueHiprio = 0U;
  static constexpr uint32_t kQueueRequest = 1U;
  static constexpr uint32_t kHiprioQueueMax = 128U;
  static constexpr uint32_t kRequestQueueMax = 256U;

  // VirtIO 1.2 §5.11.4 `struct virtio_fs_config`: `tag[36]` + `num_request_queues`.
  static constexpr size_t kConfigSize = fuse::kMaxTagLength + sizeof(uint32_t);
  static constexpr uint32_t kNumRequestQueues = 1U;

  // Defensive upper bound on a single gathered FUSE request buffer (header +
  // 128 KiB max write payload + generous headroom).
  static constexpr size_t kMaxRequestBytes = 256U * 1024U + 4096U;

  // Defensive upper bound on a single FUSE response buffer (`FuseOutHeader` +
  // `FuseServer::kMaxReadBytes` + headroom), clamping guest writable descriptor
  // totals so huge/wrapping descriptors cannot trigger host OOM.
  static constexpr size_t kMaxResponseBytes = 256U * 1024U + 4096U;

  explicit VirtioFsBackend(std::unique_ptr<FuseServer> server);
  ~VirtioFsBackend() override;

  VirtioFsBackend(const VirtioFsBackend&) = delete;
  VirtioFsBackend& operator=(const VirtioFsBackend&) = delete;

  // Attaches (or detaches when null) a shared `AsyncIoPool` and owning
  // `VirtioMmioDevice` transport to execute FUSE requests off vCPU threads.
  void AttachAsyncIo(AsyncIoPool* pool, VirtioMmioDevice* transport);

  const ShareConfig& Config() const noexcept { return server_->Config(); }
  FuseServer& Server() noexcept { return *server_; }
  const FuseServer& Server() const noexcept { return *server_; }

  uint32_t DeviceId() const noexcept override;
  uint64_t DeviceFeatures() const noexcept override;
  std::span<const VirtqueueConfig> QueueConfigs() const noexcept override;
  uint64_t ReadConfig(uint64_t offset, uint8_t size) const override;
  void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override;
  void OnReset() override;
  void DrainAsync() override;

 private:
  // Guest writable response segment captured prior to offloading a FUSE request.
  struct OutDesc {
    uint64_t addr = 0ULL;
    uint32_t len = 0U;
  };

  // Self-contained FUSE work item executed on an `AsyncIoPool` worker thread.
  struct AsyncFsJob {
    uint64_t gen = 0ULL;
    uint32_t queue_idx = kQueueRequest;
    uint16_t head_idx = 0U;
    size_t total_out = 0U;
    std::vector<uint8_t> in_buf;
    std::vector<OutDesc> out_descs;
  };

  void DetachAsyncIo();
  void OnQueueNotifySync(uint32_t queue_idx, VirtioTransportAccess& transport);
  void OnQueueNotifyAsync(uint32_t queue_idx, VirtioTransportAccess& transport);
  void ExecuteAsyncJob(AsyncFsJob job);
  uint32_t ProcessChainSync(const VirtqChain& chain, VirtioTransportAccess& transport);

  std::unique_ptr<FuseServer> server_;
  std::array<uint8_t, kConfigSize> config_bytes_{};

  // Reusable per-device scratch buffers used exclusively in synchronous mode.
  std::vector<uint8_t> in_buf_;
  std::vector<uint8_t> out_buf_;

  // Optional async worker pool & transport wiring (null = synchronous mode).
  AsyncIoPool* pool_ = nullptr;
  VirtioMmioDevice* transport_ = nullptr;
  uint64_t capacity_watcher_id_ = 0ULL;

  // Generation counter incremented in `OnReset()` so stale worker completions
  // drop their results cleanly without mutating post-reset guest state.
  std::atomic<uint64_t> reset_gen_{0ULL};
  std::atomic<bool> needs_server_reset_{false};
  std::array<std::atomic<bool>, 2> pending_redrain_{};

  // Leaf synchronization for in-flight tracking during `DrainAsync()`.
  // Lock ordering: `VirtioMmioDevice::mu_` -> `async_mu_` (never reversed).
  std::mutex async_mu_;
  std::condition_variable drain_cv_;
  size_t in_flight_ = 0U;
};

}  // namespace prism
