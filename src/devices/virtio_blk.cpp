// =============================================================================
// devices/virtio_blk.cpp — VirtIO-MMIO v2 Block Device Backend Implementation
// =============================================================================

#include "devices/virtio_blk.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include "core/types.hpp"

namespace prism {
namespace {

constexpr std::array<VirtqueueConfig, 1> kBlkQueueConfigs = {{
    VirtqueueConfig{.max_size = VirtioBlkBackend::kQueueNumMax},
}};

}  // namespace

bool VirtioBlkBackend::AttachImage(const std::string& path) {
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

void VirtioBlkBackend::AttachMemoryImage(std::vector<uint8_t> data) {
  if (file_stream_.is_open()) {
    file_stream_.close();
  }

  disk_size_bytes_ = static_cast<uint64_t>(data.size());
  mem_image_ = std::move(data);
}

uint32_t VirtioBlkBackend::DeviceId() const noexcept {
  // Per VirtIO 1.2 §4.2.2, an unpopulated MMIO slot reports `DeviceID == 0`.
  return HasImage() ? kDeviceIdBlk : 0U;
}

uint64_t VirtioBlkBackend::DeviceFeatures() const noexcept {
  return kFeatureFlush;
}

std::span<const VirtqueueConfig> VirtioBlkBackend::QueueConfigs() const noexcept {
  return kBlkQueueConfigs;
}

uint64_t VirtioBlkBackend::ReadConfig(uint64_t offset, uint8_t size) const {
  if (offset >= 8ULL) {
    return 0ULL;
  }

  const uint8_t avail = static_cast<uint8_t>(std::min<uint64_t>(size, 8ULL - offset));
  const uint64_t cap = CapacitySectors();
  return (cap >> (offset * 8ULL)) & WidthMask(avail);
}

bool VirtioBlkBackend::ReadDisk(uint64_t offset, uint8_t* dst, size_t len) {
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

bool VirtioBlkBackend::WriteDisk(uint64_t offset, const uint8_t* src, size_t len) {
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

void VirtioBlkBackend::FlushDisk() {
  if (file_stream_.is_open()) {
    file_stream_.flush();
  }
}

uint8_t VirtioBlkBackend::ExecuteBlkIo(const BlkReqHeader& req, const std::vector<VirtqDesc>& chain,
                                       VirtioTransportAccess& transport, uint32_t& bytes_written) {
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
    const bool desc_writable = (data_desc.flags & VirtioMmioDevice::kDescFlagWrite) != 0U;
    if (desc_writable != is_read) {
      return kStatusIoErr;
    }

    if (disk_offset > disk_size_bytes_ || data_desc.len > disk_size_bytes_ - disk_offset) {
      return kStatusIoErr;
    }

    uint8_t* dram_ptr = transport.DramHostPtr(data_desc.addr, data_desc.len);
    if (dram_ptr == nullptr) {
      return kStatusIoErr;
    }

    if (is_read) {
      if (!ReadDisk(disk_offset, dram_ptr, data_desc.len)) {
        return kStatusIoErr;
      }
      transport.NotifyCodePages(data_desc.addr, data_desc.len);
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

uint32_t VirtioBlkBackend::ProcessChain(const VirtqChain& chain, VirtioTransportAccess& transport) {
  if (chain.descs.size() < 2U) {
    return 0U;
  }

  // Final descriptor must be device-writable and carry the 1-byte status result.
  const VirtqDesc& status_desc = chain.descs.back();
  if ((status_desc.flags & VirtioMmioDevice::kDescFlagWrite) == 0U || status_desc.len < 1U) {
    return 0U;
  }

  uint8_t req_status = kStatusIoErr;
  uint32_t bytes_written = 0U;

  // Descriptor 0 must be device-readable and carry the 16-byte `virtio_blk_req`.
  const VirtqDesc& hdr_desc = chain.descs.front();
  BlkReqHeader req{};
  if ((hdr_desc.flags & VirtioMmioDevice::kDescFlagWrite) == 0U && hdr_desc.len >= 16U &&
      transport.DmaRead(hdr_desc.addr, &req, sizeof(req))) {
    req_status = ExecuteBlkIo(req, chain.descs, transport, bytes_written);
  }

  if (transport.DmaWrite(status_desc.addr, &req_status, 1U)) {
    bytes_written += 1U;
  }
  return bytes_written;
}

void VirtioBlkBackend::OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) {
  if (queue_idx != 0U) {
    return;
  }

  VirtqChain chain;
  chain.descs.reserve(4U);

  bool processed_any = false;
  while (transport.PopAvail(0U, chain)) {
    const uint32_t bytes_written = ProcessChain(chain, transport);
    if (!transport.PushUsed(0U, chain.head_idx, bytes_written)) {
      break;
    }
    processed_any = true;
  }

  if (processed_any) {
    transport.RaiseUsedIrq();
  }
}

}  // namespace prism
