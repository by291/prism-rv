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
//   - Supports both file-backed (`AttachImage`) and in-memory
//     (`AttachMemoryImage`) raw 512-byte-sectored disk images.
//
// All MMIO register state, split-virtqueue ring traversal, indirect descriptor
// expansion, SMC code-page notification, and thread locking live in
// `VirtioMmioDevice`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "devices/virtio_mmio.hpp"

namespace prism {

// VirtIO 1.2 block device backend executed inside a `VirtioMmioDevice` slot.
class VirtioBlkBackend final : public VirtioDeviceBackend {
 public:
  static constexpr uint32_t kDeviceIdBlk = 2U;
  static constexpr uint32_t kQueueNumMax = 128U;
  static constexpr uint64_t kSectorSize = 512ULL;
  static constexpr uint64_t kFeatureFlush = uint64_t{1} << 9;  // `VIRTIO_BLK_F_FLUSH`.

  // `virtio_blk_req::type` operations & status codes (VirtIO 1.2 §5.2.6).
  static constexpr uint32_t kReqIn = 0U;
  static constexpr uint32_t kReqOut = 1U;
  static constexpr uint32_t kReqFlush = 4U;

  static constexpr uint8_t kStatusOk = 0U;
  static constexpr uint8_t kStatusIoErr = 1U;
  static constexpr uint8_t kStatusUnsupp = 2U;

  VirtioBlkBackend() = default;

  // Attaches a raw disk image file in read/write mode (`fs.img` / `disk.ext4`).
  bool AttachImage(const std::string& path);

  // Attaches an in-memory raw disk image buffer (used primarily by unit tests).
  void AttachMemoryImage(std::vector<uint8_t> data);

  // Returns `true` when a file-backed or in-memory disk image is attached.
  bool HasImage() const noexcept { return !mem_image_.empty() || file_stream_.is_open(); }

  uint64_t CapacitySectors() const noexcept { return disk_size_bytes_ / kSectorSize; }

  uint32_t DeviceId() const noexcept override;
  uint64_t DeviceFeatures() const noexcept override;
  std::span<const VirtqueueConfig> QueueConfigs() const noexcept override;
  uint64_t ReadConfig(uint64_t offset, uint8_t size) const override;
  void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override;

 private:
  // Block request header in descriptor 0 (16 bytes, VirtIO 1.2 §5.2.6).
  struct BlkReqHeader {
    uint32_t type = 0U;
    uint32_t reserved = 0U;
    uint64_t sector = 0ULL;
  };

  uint32_t ProcessChain(const VirtqChain& chain, VirtioTransportAccess& transport);
  uint8_t ExecuteBlkIo(const BlkReqHeader& req, const std::vector<VirtqDesc>& chain,
                       VirtioTransportAccess& transport, uint32_t& bytes_written);

  bool ReadDisk(uint64_t offset, uint8_t* dst, size_t len);
  bool WriteDisk(uint64_t offset, const uint8_t* src, size_t len);
  void FlushDisk();

  // Backing storage (either `mem_image_` or `file_stream_` is active).
  std::vector<uint8_t> mem_image_;
  std::fstream file_stream_;
  uint64_t disk_size_bytes_ = 0ULL;
};

}  // namespace prism
