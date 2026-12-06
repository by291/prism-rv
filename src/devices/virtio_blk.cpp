// =============================================================================
// devices/virtio_blk.cpp — VirtIO-MMIO v2 Block Device Implementation
// =============================================================================

#include "devices/virtio_blk.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "core/types.hpp"

namespace prism {
namespace {

constexpr uint32_t kVirtioBlkFeatureFlush = 1U << 9;         // `VIRTIO_BLK_F_FLUSH` (bit 9).
constexpr uint32_t kVirtioFeatureVersion1LoWord1 = 1U << 0;  // `VIRTIO_F_VERSION_1` (bit 32).

constexpr bool IsValidAccessSize(uint8_t size) noexcept {
  return size == 1 || size == 2 || size == 4 || size == 8;
}

constexpr uint64_t WidthMask(uint8_t bytes) noexcept {
  return (bytes >= 8) ? ~uint64_t{0}
                      : ((uint64_t{1} << (static_cast<uint64_t>(bytes) * 8ULL)) - 1ULL);
}

void SetLowU32(uint64_t& reg, uint32_t lo) noexcept {
  reg = (reg & 0xFFFF'FFFF'0000'0000ULL) | static_cast<uint64_t>(lo);
}

void SetHighU32(uint64_t& reg, uint32_t hi) noexcept {
  reg = (reg & 0x0000'0000'FFFF'FFFFULL) | (static_cast<uint64_t>(hi) << 32);
}

// Atomically loads a 16-bit virtqueue ring index (`avail->idx`) with acquire
// semantics so subsequent descriptor/payload reads observe guest writes that
// happened-before the index publication (VirtIO 1.2 §2.7). Falls back to
// `memcpy` + acquire fence if a malformed guest passes an unaligned ring base.
bool AtomicLoadRingU16Acquire(const AddressSpace& bus, uint64_t paddr, uint16_t& out) noexcept {
  uint8_t* ptr = bus.DramHostPtr(paddr, sizeof(uint16_t));
  if (ptr == nullptr) {
    return false;
  }

  if ((reinterpret_cast<uintptr_t>(ptr) % alignof(uint16_t)) == 0U) {
    out = std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t*>(ptr))
              .load(std::memory_order_acquire);
    return true;
  }

  std::memcpy(&out, ptr, sizeof(out));
  std::atomic_thread_fence(std::memory_order_acquire);
  return true;
}

// Atomically publishes a 16-bit virtqueue ring index (`used->idx`) with release
// semantics so remote harts observing the new index are guaranteed to see the
// preceding DMA payload and `used.ring` entry writes.
bool AtomicStoreRingU16Release(AddressSpace& bus, uint64_t paddr, uint16_t val) noexcept {
  uint8_t* ptr = bus.DramHostPtr(paddr, sizeof(uint16_t));
  if (ptr == nullptr) {
    return false;
  }

  if ((reinterpret_cast<uintptr_t>(ptr) % alignof(uint16_t)) == 0U) {
    std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t*>(ptr))
        .store(val, std::memory_order_release);
    return true;
  }

  std::atomic_thread_fence(std::memory_order_release);
  std::memcpy(ptr, &val, sizeof(val));
  return true;
}

}  // namespace

VirtioBlk::VirtioBlk(AddressSpace& bus, Plic& plic, uint32_t irq,
                     std::function<void(uint64_t paddr)> on_code_page_write)
    : bus_(bus), plic_(plic), irq_(irq), on_code_page_write_(std::move(on_code_page_write)) {}

bool VirtioBlk::AttachImage(const std::string& path) {
  std::lock_guard<std::mutex> lock(mu_);
  std::fstream stream(path, std::ios::in | std::ios::out | std::ios::binary);
  if (!stream.is_open()) {
    return false;
  }

  stream.seekg(0, std::ios::end);
  const std::streampos end_pos = stream.tellg();
  if (end_pos < 0) {
    return false;
  }

  mem_image_.clear();
  file_stream_ = std::move(stream);
  disk_size_bytes_ = static_cast<uint64_t>(end_pos);
  return true;
}

void VirtioBlk::AttachMemoryImage(std::vector<uint8_t> data) {
  std::lock_guard<std::mutex> lock(mu_);
  if (file_stream_.is_open()) {
    file_stream_.close();
  }
  disk_size_bytes_ = static_cast<uint64_t>(data.size());
  mem_image_ = std::move(data);
}

bool VirtioBlk::HasImage() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return HasImageLocked();
}

void VirtioBlk::ResetDevice() noexcept {
  status_ = 0U;
  device_features_sel_ = 0U;
  driver_features_sel_ = 0U;
  driver_features_ = {};
  queue_sel_ = 0U;
  queue_num_ = 0U;
  queue_ready_ = false;
  queue_desc_ = 0ULL;
  queue_driver_ = 0ULL;
  queue_device_ = 0ULL;
  last_avail_idx_ = 0U;
  interrupt_status_ = 0U;
  plic_.SetIrq(irq_, false);
}

void VirtioBlk::NotifyCodePages(uint64_t paddr, size_t len) const {
  if (len == 0U || !on_code_page_write_) {
    return;
  }

  uint64_t page = paddr & ~kPageMask;
  const uint64_t last_page = (paddr + static_cast<uint64_t>(len) - 1ULL) & ~kPageMask;
  while (true) {
    if (bus_.IsCodePage(page)) {
      on_code_page_write_(page);
    }
    if (page == last_page) {
      break;
    }
    page += kPageSize;
  }
}

bool VirtioBlk::DmaRead(uint64_t paddr, void* dst, size_t len) const {
  if (len == 0U) {
    return true;
  }

  const uint8_t* src = bus_.DramHostPtr(paddr, len);
  if (src == nullptr) {
    return false;
  }

  std::memcpy(dst, src, len);
  return true;
}

bool VirtioBlk::DmaWrite(uint64_t paddr, const void* src, size_t len) {
  if (len == 0U) {
    return true;
  }

  uint8_t* dst = bus_.DramHostPtr(paddr, len);
  if (dst == nullptr) {
    return false;
  }

  std::memcpy(dst, src, len);
  NotifyCodePages(paddr, len);
  return true;
}

bool VirtioBlk::ReadDisk(uint64_t offset, uint8_t* dst, size_t len) {
  if (offset > disk_size_bytes_ || len > disk_size_bytes_ - offset) {
    return false;
  }
  if (len == 0U) {
    return true;
  }

  if (!mem_image_.empty()) {
    std::memcpy(dst, mem_image_.data() + offset, len);
    return true;
  }

  if (file_stream_.is_open()) {
    file_stream_.clear();
    file_stream_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    file_stream_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(len));
    return file_stream_.good();
  }

  return false;
}

bool VirtioBlk::WriteDisk(uint64_t offset, const uint8_t* src, size_t len) {
  if (offset > disk_size_bytes_ || len > disk_size_bytes_ - offset) {
    return false;
  }
  if (len == 0U) {
    return true;
  }

  if (!mem_image_.empty()) {
    std::memcpy(mem_image_.data() + offset, src, len);
    return true;
  }

  if (file_stream_.is_open()) {
    file_stream_.clear();
    file_stream_.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
    file_stream_.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(len));
    return file_stream_.good();
  }

  return false;
}

void VirtioBlk::FlushDisk() {
  if (file_stream_.is_open()) {
    file_stream_.flush();
  }
}

bool VirtioBlk::ReadDesc(uint16_t idx, VirtqDesc& out) const {
  if (idx >= queue_num_) {
    return false;
  }
  // Each `virtq_desc` is 16 bytes packed in guest little-endian DRAM.
  std::array<uint8_t, 16> raw{};
  if (!DmaRead(queue_desc_ + static_cast<uint64_t>(idx) * 16ULL, raw.data(), raw.size())) {
    return false;
  }
  std::memcpy(&out.addr, raw.data() + 0U, sizeof(out.addr));
  std::memcpy(&out.len, raw.data() + 8U, sizeof(out.len));
  std::memcpy(&out.flags, raw.data() + 12U, sizeof(out.flags));
  std::memcpy(&out.next, raw.data() + 14U, sizeof(out.next));
  return true;
}

bool VirtioBlk::CollectChain(uint16_t head_idx, std::vector<VirtqDesc>& chain) const {
  chain.clear();
  uint16_t cur = head_idx;
  for (uint32_t step = 0U; step < queue_num_; ++step) {
    VirtqDesc desc{};
    if (!ReadDesc(cur, desc)) {
      return false;
    }
    chain.push_back(desc);
    if ((desc.flags & kDescFlagNext) == 0U) {
      return chain.size() >= 2U;
    }
    cur = desc.next;
    // Detect descriptor cycles exceeding `queue_num_`.
    if (step + 1U == queue_num_) {
      return false;
    }
  }

  return false;
}

uint8_t VirtioBlk::ExecuteBlkIo(const BlkReqHeader& req, const std::vector<VirtqDesc>& chain,
                                uint32_t& bytes_written) {
  if (req.type == kReqFlush) {
    FlushDisk();
    return kStatusOk;
  }

  if (req.type != kReqIn && req.type != kReqOut) {
    return kStatusUnsupp;
  }

  const bool is_read = (req.type == kReqIn);
  const uint64_t max_sectors = disk_size_bytes_ / kSectorSize;
  if (req.sector > max_sectors) {
    return kStatusIoErr;
  }

  uint64_t disk_offset = req.sector * kSectorSize;
  for (size_t i = 1U; i + 1U < chain.size(); ++i) {
    const VirtqDesc& data_desc = chain[i];
    const bool desc_writable = (data_desc.flags & kDescFlagWrite) != 0U;
    if (desc_writable != is_read) {
      return kStatusIoErr;
    }
    if (disk_offset > disk_size_bytes_ || data_desc.len > disk_size_bytes_ - disk_offset) {
      return kStatusIoErr;
    }

    uint8_t* dram_ptr = bus_.DramHostPtr(data_desc.addr, data_desc.len);
    if (dram_ptr == nullptr) {
      return kStatusIoErr;
    }

    if (is_read) {
      if (!ReadDisk(disk_offset, dram_ptr, data_desc.len)) {
        return kStatusIoErr;
      }
      NotifyCodePages(data_desc.addr, data_desc.len);
      bytes_written += data_desc.len;
    } else {
      if (!WriteDisk(disk_offset, dram_ptr, data_desc.len)) {
        return kStatusIoErr;
      }
    }

    disk_offset += data_desc.len;
  }

  if (!is_read) {
    FlushDisk();
  }
  return kStatusOk;
}

uint32_t VirtioBlk::ProcessChain(uint16_t head_idx) {
  std::vector<VirtqDesc> chain;
  chain.reserve(4U);
  if (!CollectChain(head_idx, chain)) {
    return 0U;
  }

  const VirtqDesc& status_desc = chain.back();
  if ((status_desc.flags & kDescFlagWrite) == 0U || status_desc.len < 1U) {
    return 0U;
  }

  uint8_t req_status = kStatusIoErr;
  uint32_t bytes_written = 0U;

  // Descriptor 0 must be device-readable and carry the 16-byte `virtio_blk_req`.
  const VirtqDesc& hdr_desc = chain.front();
  BlkReqHeader req{};
  if ((hdr_desc.flags & kDescFlagWrite) == 0U && hdr_desc.len >= 16U &&
      DmaRead(hdr_desc.addr, &req, sizeof(req))) {
    req_status = ExecuteBlkIo(req, chain, bytes_written);
  }

  if (DmaWrite(status_desc.addr, &req_status, 1U)) {
    bytes_written += 1U;
  }
  return bytes_written;
}

void VirtioBlk::ProcessQueue() {
  if (!queue_ready_ || queue_num_ == 0U) {
    return;
  }

  // `avail->idx` lives at offset +2 in the Driver Area (`QueueDriver`).
  // Strict lock hierarchy: `VirtioBlk::mu_` -> leaf locks (`Plic::mu_`,
  // `Hart::smc_mu`), never reversed.
  uint16_t avail_idx = 0U;
  if (!AtomicLoadRingU16Acquire(bus_, queue_driver_ + 2ULL, avail_idx)) {
    return;
  }

  bool processed_any = false;
  while (last_avail_idx_ != avail_idx) {
    const uint16_t avail_slot =
        static_cast<uint16_t>(last_avail_idx_ % static_cast<uint16_t>(queue_num_));
    uint16_t head_idx = 0U;
    if (!DmaRead(queue_driver_ + 4ULL + static_cast<uint64_t>(avail_slot) * 2ULL, &head_idx,
                 sizeof(head_idx))) {
      break;
    }
    ++last_avail_idx_;

    const uint32_t bytes_written = ProcessChain(head_idx);

    uint16_t used_idx = 0U;
    if (!DmaRead(queue_device_ + 2ULL, &used_idx, sizeof(used_idx))) {
      break;
    }

    const uint16_t used_slot = static_cast<uint16_t>(used_idx % static_cast<uint16_t>(queue_num_));
    const uint64_t elem_paddr = queue_device_ + 4ULL + static_cast<uint64_t>(used_slot) * 8ULL;
    const uint32_t elem_id = static_cast<uint32_t>(head_idx);
    if (!DmaWrite(elem_paddr + 0ULL, &elem_id, sizeof(elem_id)) ||
        !DmaWrite(elem_paddr + 4ULL, &bytes_written, sizeof(bytes_written))) {
      break;
    }

    // Atomically publish `used->idx` with release semantics so DMA payload and
    // `used.ring` writes (plus any SMC page invalidations) become visible to
    // remote harts strictly before `used->idx` advances.
    const uint16_t next_used_idx = static_cast<uint16_t>(used_idx + 1U);
    if (!AtomicStoreRingU16Release(bus_, queue_device_ + 2ULL, next_used_idx)) {
      break;
    }
    NotifyCodePages(queue_device_ + 2ULL, sizeof(next_used_idx));
    processed_any = true;
  }

  if (processed_any) {
    interrupt_status_ |= kIrqUsedRing;
    plic_.SetIrq(irq_, true);
  }
}

uint64_t VirtioBlk::Read(uint64_t offset, uint8_t size) {
  if (!IsValidAccessSize(size) || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  // Device-specific config space (`0x100..0x107`: 64-bit `capacity` in sectors).
  if (offset >= kRegConfigBase) {
    const uint64_t cfg_off = offset - kRegConfigBase;
    if (cfg_off >= 8ULL) {
      return 0ULL;
    }
    const uint8_t avail = static_cast<uint8_t>(std::min<uint64_t>(size, 8ULL - cfg_off));
    const uint64_t cap = CapacitySectors();
    return (cap >> (cfg_off * 8ULL)) & WidthMask(avail);
  }

  if (size != 4U || (offset & 3ULL) != 0ULL) {
    return 0ULL;
  }

  switch (offset) {
    case kRegMagicValue:
      return static_cast<uint64_t>(kMagicValue);
    case kRegVersion:
      return static_cast<uint64_t>(kVersion);
    case kRegDeviceId:
      // Per VirtIO 1.2 §4.2.2, an unpopulated MMIO slot reports `DeviceID == 0`.
      return HasImageLocked() ? static_cast<uint64_t>(kDeviceIdBlk) : 0ULL;
    case kRegVendorId:
      return static_cast<uint64_t>(kVendorIdQemu);
    case kRegDeviceFeatures:
      if (device_features_sel_ == 0U) {
        return static_cast<uint64_t>(kVirtioBlkFeatureFlush);
      }
      if (device_features_sel_ == 1U) {
        return static_cast<uint64_t>(kVirtioFeatureVersion1LoWord1);
      }
      return 0ULL;
    case kRegQueueNumMax:
      return (queue_sel_ == 0U) ? static_cast<uint64_t>(kQueueNumMax) : 0ULL;
    case kRegQueueReady:
      return (queue_sel_ == 0U && queue_ready_) ? 1ULL : 0ULL;
    case kRegInterruptStatus:
      return static_cast<uint64_t>(interrupt_status_);
    case kRegStatus:
      return static_cast<uint64_t>(status_);
    case kRegConfigGeneration:
      return 0ULL;
    default:
      return 0ULL;
  }
}

void VirtioBlk::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kRegConfigBase) {
    return;
  }

  std::lock_guard<std::mutex> lock(mu_);

  const uint32_t val32 = static_cast<uint32_t>(value);

  switch (offset) {
    case kRegDeviceFeaturesSel:
      device_features_sel_ = val32;
      return;

    case kRegDriverFeatures:
      if (driver_features_sel_ < driver_features_.size()) {
        driver_features_[driver_features_sel_] = val32;
      }
      return;

    case kRegDriverFeaturesSel:
      driver_features_sel_ = val32;
      return;

    case kRegQueueSel:
      queue_sel_ = val32;
      return;

    case kRegQueueNum:
      if (queue_sel_ == 0U && val32 > 0U && val32 <= kQueueNumMax) {
        queue_num_ = val32;
      }
      return;

    case kRegQueueReady:
      if (queue_sel_ == 0U) {
        queue_ready_ = (val32 & 1U) != 0U;
      }
      return;

    case kRegQueueNotify:
      if (val32 == 0U) {
        ProcessQueue();
      }
      return;

    case kRegInterruptAck:
      interrupt_status_ &= ~val32;
      plic_.SetIrq(irq_, interrupt_status_ != 0U);
      return;

    case kRegStatus:
      if (val32 == 0U) {
        ResetDevice();
        return;
      }
      status_ = val32 & 0xFFU;
      return;

    case kRegQueueDescLow:
      if (queue_sel_ == 0U) {
        SetLowU32(queue_desc_, val32);
      }
      return;

    case kRegQueueDescHigh:
      if (queue_sel_ == 0U) {
        SetHighU32(queue_desc_, val32);
      }
      return;

    case kRegQueueDriverLow:
      if (queue_sel_ == 0U) {
        SetLowU32(queue_driver_, val32);
      }
      return;

    case kRegQueueDriverHigh:
      if (queue_sel_ == 0U) {
        SetHighU32(queue_driver_, val32);
      }
      return;

    case kRegQueueDeviceLow:
      if (queue_sel_ == 0U) {
        SetLowU32(queue_device_, val32);
      }
      return;

    case kRegQueueDeviceHigh:
      if (queue_sel_ == 0U) {
        SetHighU32(queue_device_, val32);
      }
      return;

    default:
      return;
  }
}

}  // namespace prism
