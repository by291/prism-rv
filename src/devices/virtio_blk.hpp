#pragma once

// =============================================================================
// devices/virtio_blk.hpp — VirtIO-MMIO v2 Block Device Backend (VirtIO 1.2)
// =============================================================================
//
// Implements the VirtIO 1.2 §5.2 block peripheral as a `VirtioDeviceBackend`
// plugged into `VirtioMmioDevice`:
//   - Device ID `2` (`kDeviceIdBlk`) when an image is attached, or `0` when
//     unpopulated (VirtIO 1.2 §4.2.2).
//   - Advertises `VIRTIO_BLK_F_FLUSH` (bit 9) for ext4 write barriers.
//   - Single request virtqueue (`queue 0`, `max_size = 128`, supporting both
//     `xv6-riscv`'s `QueueNum = 8` and upstream Linux batched requests).
//   - 8-byte device config space (`0x100..0x107`: 64-bit sector capacity).
//   - Supports both POSIX file-backed (`AttachImage` using stateless `pread`,
//     `pwrite`, and `fsync`) and in-memory (`AttachMemoryImage` guarded by
//     `std::shared_mutex`) raw 512-byte-sectored disk images.
//   - Supports optional asynchronous offloading onto a shared `AsyncIoPool`
//     via `AttachAsyncIo()` with FIFO write-sequence barriers for
//     `VIRTIO_BLK_T_FLUSH`, two-step `TryReserve()` backpressure, and
//     generation-guarded two-phase reset draining (`OnReset` + `DrainAsync`).
//     When unattached (`AttachAsyncIo` not called), `OnQueueNotify` executes
//     synchronously inline for deterministic standalone unit tests.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <vector>

#include "devices/virtio_mmio.hpp"

namespace prism {

class AsyncIoPool;

// VirtIO 1.2 block device backend executed inside a `VirtioMmioDevice` slot.
class VirtioBlkBackend final : public VirtioDeviceBackend {
 public:
  static constexpr uint32_t kDeviceIdBlk = 2U;
  static constexpr uint32_t kQueueNumMax = 128U;
  static constexpr uint64_t kSectorSize = 512ULL;
  static constexpr uint64_t kFeatureFlush = uint64_t{1} << 9;  // `VIRTIO_BLK_F_FLUSH`.

  // Hard per-request payload cap (4 MiB) across all data descriptors in a chain,
  // preventing multi-descriptor chains aliasing guest DRAM from triggering
  // unbounded `tls_read_buf` heap allocations or host I/O stalls.
  static constexpr size_t kMaxRequestBytes = 4U * 1024U * 1024U;

  // `virtio_blk_req::type` operations & status codes (VirtIO 1.2 §5.2.6).
  static constexpr uint32_t kReqIn = 0U;
  static constexpr uint32_t kReqOut = 1U;
  static constexpr uint32_t kReqFlush = 4U;

  static constexpr uint8_t kStatusOk = 0U;
  static constexpr uint8_t kStatusIoErr = 1U;
  static constexpr uint8_t kStatusUnsupp = 2U;

  VirtioBlkBackend() = default;
  ~VirtioBlkBackend() override;

  VirtioBlkBackend(const VirtioBlkBackend&) = delete;
  VirtioBlkBackend& operator=(const VirtioBlkBackend&) = delete;

  // Attaches a raw disk image file in read/write mode (`fs.img` / `disk.ext4`).
  bool AttachImage(const std::string& path);

  // Attaches an in-memory raw disk image buffer (used primarily by unit tests).
  void AttachMemoryImage(std::vector<uint8_t> data);

  // Attaches (or detaches when null) a shared `AsyncIoPool` and owning
  // `VirtioMmioDevice` transport to offload block I/O off vCPU threads.
  void AttachAsyncIo(AsyncIoPool* pool, VirtioMmioDevice* transport);

  // Returns `true` when a file-backed or in-memory disk image is attached.
  bool HasImage() const noexcept { return fd_ >= 0 || !mem_image_.empty(); }

  uint64_t CapacitySectors() const noexcept { return disk_size_bytes_ / kSectorSize; }

  uint32_t DeviceId() const noexcept override;
  uint64_t DeviceFeatures() const noexcept override;
  std::span<const VirtqueueConfig> QueueConfigs() const noexcept override;
  uint64_t ReadConfig(uint64_t offset, uint8_t size) const override;
  void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override;
  void OnReset() override;
  void DrainAsync() override;

 private:
  // Block request header in descriptor 0 (16 bytes, VirtIO 1.2 §5.2.6).
  struct BlkReqHeader {
    uint32_t type = 0U;
    uint32_t reserved = 0U;
    uint64_t sector = 0ULL;
  };

  // Pre-validated guest DMA segment for an asynchronous block write (`kReqOut`).
  struct WriteSlice {
    uint64_t disk_offset = 0ULL;
    const uint8_t* host_ptr = nullptr;
    uint32_t len = 0U;
  };

  // Self-contained work item executed on an `AsyncIoPool` worker thread.
  struct AsyncBlkJob {
    uint64_t gen = 0ULL;
    uint16_t head_idx = 0U;
    uint32_t type = 0U;
    uint64_t status_addr = 0ULL;
    uint64_t read_disk_offset = 0ULL;
    size_t total_read_bytes = 0U;
    uint64_t write_seq = 0ULL;
    uint64_t barrier_seq = 0ULL;
    std::vector<VirtqDesc> read_descs;
    std::vector<WriteSlice> write_slices;
  };

  void CloseFileLocked() noexcept;
  void DetachAsyncIo();
  void OnQueueNotifySync(VirtioTransportAccess& transport);
  void OnQueueNotifyAsync(VirtioTransportAccess& transport);
  void ExecuteAsyncJob(AsyncBlkJob job);

  uint32_t ProcessChainSync(const VirtqChain& chain, VirtioTransportAccess& transport);
  uint8_t ExecuteBlkIoSync(const BlkReqHeader& req, const VirtqChain& chain,
                           VirtioTransportAccess& transport, uint32_t& bytes_written);

  bool ReadDisk(uint64_t offset, uint8_t* dst, size_t len) const;
  bool WriteDisk(uint64_t offset, const uint8_t* src, size_t len);
  void FlushDisk() const;

  // Backing storage (either POSIX `fd_ >= 0` or `mem_image_` is active).
  mutable std::shared_mutex mem_mu_;
  std::vector<uint8_t> mem_image_;
  int fd_ = -1;
  uint64_t disk_size_bytes_ = 0ULL;

  // Optional async worker pool & transport wiring (null = synchronous mode).
  AsyncIoPool* pool_ = nullptr;
  VirtioMmioDevice* transport_ = nullptr;
  uint64_t capacity_watcher_id_ = 0ULL;

  // Generation counter incremented in `OnReset()` so stale worker completions
  // drop their results cleanly without mutating post-reset guest state.
  std::atomic<uint64_t> reset_gen_{0ULL};
  std::atomic<bool> pending_redrain_{false};

  // Leaf synchronization for in-flight tracking and `VIRTIO_BLK_T_FLUSH` barriers.
  // Lock ordering: `VirtioMmioDevice::mu_` -> `async_mu_` (never reversed).
  std::mutex async_mu_;
  std::condition_variable drain_cv_;
  size_t in_flight_ = 0U;
  uint64_t next_write_seq_ = 0ULL;
  std::vector<uint64_t> active_write_seqs_;
};

}  // namespace prism
