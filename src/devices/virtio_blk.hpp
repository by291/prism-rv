#pragma once

// =============================================================================
// devices/virtio_blk.hpp — VirtIO-MMIO v2 Block Device (VirtIO 1.2 & `xv6`)
// =============================================================================
//
// Models a QEMU `virt` VirtIO-MMIO v2 (modern, non-legacy) block peripheral
// mapped at `0x1000_1000` (size `0x1000`, PLIC IRQ 1), matching VirtIO 1.2 §4.2
// and `xv6-riscv`'s `kernel/virtio.h` / `kernel/virtio_disk.c`:
//   - `0x000` `MagicValue` (`0x74726976`), `0x004` `Version` (`2`),
//     `0x008` `DeviceID` (`2` = blk), `0x00C` `VendorID` (`0x554D4551` = QEMU)
//   - `0x010`/`0x014` `DeviceFeatures`/`Sel` (word 1 bit 0 = `VIRTIO_F_VERSION_1`)
//   - `0x020`/`0x024` `DriverFeatures`/`Sel`
//   - `0x030`/`0x034`/`0x038`/`0x044` `QueueSel`/`NumMax`/`Num`/`Ready` (queue 0)
//   - `0x050` `QueueNotify` (processes all pending `avail` ring chains synchronously)
//   - `0x060`/`0x064` `InterruptStatus`/`InterruptACK` (bit 0 = used buffer)
//   - `0x070` `Status` (writing `0` performs full device reset)
//   - `0x080..0x0A4` 64-bit `QueueDesc`, `QueueDriver` (Avail), `QueueDevice` (Used)
//   - `0x0FC` `ConfigGeneration`, `0x100..0x107` `virtio_blk_config::capacity`
//
// ARCHITECTURAL INVARIANTS:
// 1. DMA writes into guest DRAM (sector reads `VIRTIO_BLK_T_IN`, status byte
//    writes, and used-ring updates) scan every touched 4 KiB page via
//    `bus_.is_code_page(page)` and invoke `on_code_page_write_(page)` so JIT
//    translation blocks remain coherent when `exec()` loads code from disk.
// 2. Supports both file-backed (`attach_image`) and in-memory
//    (`attach_memory_image`) raw 512-byte-sectored disk images.
// =============================================================================

#include <array>
#include <cstdint>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "devices/device.hpp"
#include "devices/plic.hpp"
#include "devices/virt_map.hpp"
#include "mmu/address_space.hpp"

namespace prism {

// VirtIO-MMIO v2 (modern) block device with synchronous split-virtqueue DMA.
class VirtioBlk final : public Device {
 public:
  static constexpr uint64_t kBaseAddr = virt_map::kVirtioBlkBase;
  static constexpr uint64_t kSize = virt_map::kVirtioBlkSize;
  static constexpr uint32_t kDefaultIrq = virt_map::kVirtioBlkIrq;

  // VirtIO-MMIO v2 register offsets (VirtIO 1.2 §4.2.2).
  static constexpr uint64_t kRegMagicValue = 0x000ULL;
  static constexpr uint64_t kRegVersion = 0x004ULL;
  static constexpr uint64_t kRegDeviceId = 0x008ULL;
  static constexpr uint64_t kRegVendorId = 0x00CULL;
  static constexpr uint64_t kRegDeviceFeatures = 0x010ULL;
  static constexpr uint64_t kRegDeviceFeaturesSel = 0x014ULL;
  static constexpr uint64_t kRegDriverFeatures = 0x020ULL;
  static constexpr uint64_t kRegDriverFeaturesSel = 0x024ULL;
  static constexpr uint64_t kRegQueueSel = 0x030ULL;
  static constexpr uint64_t kRegQueueNumMax = 0x034ULL;
  static constexpr uint64_t kRegQueueNum = 0x038ULL;
  static constexpr uint64_t kRegQueueReady = 0x044ULL;
  static constexpr uint64_t kRegQueueNotify = 0x050ULL;
  static constexpr uint64_t kRegInterruptStatus = 0x060ULL;
  static constexpr uint64_t kRegInterruptAck = 0x064ULL;
  static constexpr uint64_t kRegStatus = 0x070ULL;
  static constexpr uint64_t kRegQueueDescLow = 0x080ULL;
  static constexpr uint64_t kRegQueueDescHigh = 0x084ULL;
  static constexpr uint64_t kRegQueueDriverLow = 0x090ULL;
  static constexpr uint64_t kRegQueueDriverHigh = 0x094ULL;
  static constexpr uint64_t kRegQueueDeviceLow = 0x0A0ULL;
  static constexpr uint64_t kRegQueueDeviceHigh = 0x0A4ULL;
  static constexpr uint64_t kRegConfigGeneration = 0x0FCULL;
  static constexpr uint64_t kRegConfigBase = 0x100ULL;

  // VirtIO-MMIO identity & queue limits (`xv6` uses queue size 8).
  static constexpr uint32_t kMagicValue = 0x74726976U;  // "virt"
  static constexpr uint32_t kVersion = 2U;
  static constexpr uint32_t kDeviceIdBlk = 2U;
  static constexpr uint32_t kVendorIdQemu = 0x554D4551U;  // "QEMU"
  static constexpr uint32_t kQueueNumMax = 16U;
  static constexpr uint64_t kSectorSize = 512ULL;

  // Split virtqueue descriptor flags (VirtIO 1.2 §2.7.5).
  static constexpr uint16_t kDescFlagNext = 1U;
  static constexpr uint16_t kDescFlagWrite = 2U;

  // `virtio_blk_req::type` operations & status codes (VirtIO 1.2 §5.2.6).
  static constexpr uint32_t kReqIn = 0U;
  static constexpr uint32_t kReqOut = 1U;
  static constexpr uint32_t kReqFlush = 4U;

  static constexpr uint8_t kStatusOk = 0U;
  static constexpr uint8_t kStatusIoErr = 1U;
  static constexpr uint8_t kStatusUnsupp = 2U;

  static constexpr uint32_t kIrqUsedRing = 1U << 0;

  VirtioBlk(AddressSpace& bus, Plic& plic, uint32_t irq = kDefaultIrq,
            std::function<void(uint64_t paddr)> on_code_page_write = {});

  // Attaches a raw disk image file in read/write mode (`fs.img`).
  bool AttachImage(const std::string& path);

  // Attaches an in-memory raw disk image buffer (used primarily by unit tests).
  void AttachMemoryImage(std::vector<uint8_t> data);

  // Returns `true` when a file-backed or in-memory disk image is attached.
  bool HasImage() const noexcept;

  uint64_t CapacitySectors() const noexcept { return disk_size_bytes_ / kSectorSize; }

  uint64_t Read(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;

 private:
  // Split virtqueue descriptor entry (16 bytes, VirtIO 1.2 §2.7.5).
  struct VirtqDesc {
    uint64_t addr = 0;
    uint32_t len = 0;
    uint16_t flags = 0;
    uint16_t next = 0;
  };

  // Block request header in descriptor 0 (16 bytes, VirtIO 1.2 §5.2.6).
  struct BlkReqHeader {
    uint32_t type = 0;
    uint32_t reserved = 0;
    uint64_t sector = 0;
  };

  void ResetDevice() noexcept;
  void ProcessQueue();
  bool CollectChain(uint16_t head_idx, std::vector<VirtqDesc>& chain) const;
  uint8_t ExecuteBlkIo(const BlkReqHeader& req, const std::vector<VirtqDesc>& chain,
                       uint32_t& bytes_written);
  uint32_t ProcessChain(uint16_t head_idx);

  bool ReadDesc(uint16_t idx, VirtqDesc& out) const;
  bool DmaRead(uint64_t paddr, void* dst, size_t len) const;
  bool DmaWrite(uint64_t paddr, const void* src, size_t len);
  void NotifyCodePages(uint64_t paddr, size_t len) const;

  bool ReadDisk(uint64_t offset, uint8_t* dst, size_t len);
  bool WriteDisk(uint64_t offset, const uint8_t* src, size_t len);
  void FlushDisk();
  bool HasImageLocked() const noexcept { return !mem_image_.empty() || file_stream_.is_open(); }

  AddressSpace& bus_;
  Plic& plic_;
  uint32_t irq_ = kDefaultIrq;
  std::function<void(uint64_t paddr)> on_code_page_write_;
  mutable std::mutex mu_;

  // Backing storage (either `mem_image_` or `file_stream_` is active).
  std::vector<uint8_t> mem_image_;
  std::fstream file_stream_;
  uint64_t disk_size_bytes_ = 0ULL;

  // VirtIO-MMIO v2 control & queue 0 state.
  uint32_t status_ = 0U;
  uint32_t device_features_sel_ = 0U;
  uint32_t driver_features_sel_ = 0U;
  std::array<uint32_t, 2> driver_features_{};
  uint32_t queue_sel_ = 0U;
  uint32_t queue_num_ = 0U;
  bool queue_ready_ = false;
  uint64_t queue_desc_ = 0ULL;
  uint64_t queue_driver_ = 0ULL;
  uint64_t queue_device_ = 0ULL;
  uint16_t last_avail_idx_ = 0U;
  uint32_t interrupt_status_ = 0U;
};

}  // namespace prism
