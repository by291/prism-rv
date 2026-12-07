// =============================================================================
// devices/virtio_fs.cpp — VirtIO-MMIO v2 Filesystem Device Backend (VirtIO 1.2)
// =============================================================================

#include "devices/virtio_fs.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>

#include "fs/fuse_abi_translate.hpp"

namespace prism {

namespace {

constexpr std::array<VirtqueueConfig, 2> kFsQueues = {
    VirtqueueConfig{.max_size = VirtioFsBackend::kHiprioQueueMax},
    VirtqueueConfig{.max_size = VirtioFsBackend::kRequestQueueMax},
};

}  // namespace

VirtioFsBackend::VirtioFsBackend(std::unique_ptr<FuseServer> server) : server_(std::move(server)) {
  assert(server_ != nullptr);

  // Populate VirtIO 1.2 §5.11.4 `struct virtio_fs_config`:
  //   [0..35]  UTF-8 mount tag (zero-padded when shorter than 36 bytes)
  //   [36..39] little-endian `num_request_queues = 1`
  config_bytes_.fill(0U);
  const std::string& tag = server_->Config().tag;
  const size_t copy_len = std::min(tag.size(), fuse::kMaxTagLength);
  std::memcpy(config_bytes_.data(), tag.data(), copy_len);

  const uint32_t num_queues = kNumRequestQueues;
  std::memcpy(config_bytes_.data() + fuse::kMaxTagLength, &num_queues, sizeof(num_queues));
}

uint32_t VirtioFsBackend::DeviceId() const noexcept {
  return (server_ != nullptr) ? kDeviceIdFs : 0U;
}

uint64_t VirtioFsBackend::DeviceFeatures() const noexcept {
  // Transport automatically ORs in `VIRTIO_F_VERSION_1 | VIRTIO_F_INDIRECT_DESC`.
  // `VIRTIO_FS_F_NOTIFICATION` is intentionally omitted (no notification queue).
  return 0ULL;
}

std::span<const VirtqueueConfig> VirtioFsBackend::QueueConfigs() const noexcept {
  return kFsQueues;
}

uint64_t VirtioFsBackend::ReadConfig(uint64_t offset, uint8_t size) const {
  if (size == 0U || size > 8U) {
    return 0ULL;
  }

  uint64_t result = 0ULL;
  for (uint8_t i = 0U; i < size; ++i) {
    const uint64_t pos = offset + i;
    if (pos < config_bytes_.size()) {
      result |= static_cast<uint64_t>(config_bytes_[static_cast<size_t>(pos)]) << (i * 8U);
    }
  }

  return result;
}

void VirtioFsBackend::OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) {
  if (server_ == nullptr || (queue_idx != kQueueHiprio && queue_idx != kQueueRequest)) {
    return;
  }

  bool completed_any = false;
  VirtqChain chain{};
  while (transport.PopAvail(queue_idx, chain)) {
    const uint32_t bytes_written = ProcessChain(chain, transport);
    (void)transport.PushUsed(queue_idx, chain.head_idx, bytes_written);
    completed_any = true;
  }

  if (completed_any) {
    transport.RaiseUsedIrq();
  }
}

void VirtioFsBackend::OnReset() {
  if (server_ != nullptr) {
    server_->Reset();
  }
}

uint32_t VirtioFsBackend::ProcessChain(const VirtqChain& chain, VirtioTransportAccess& transport) {
  // Partition the scatter-gather descriptor chain into device-readable prefix
  // (FUSE request) and device-writable suffix (FUSE response).
  size_t write_start = 0U;
  size_t total_in = 0U;
  size_t total_out = 0U;
  bool seen_writable = false;

  for (size_t i = 0U; i < chain.descs.size(); ++i) {
    const VirtqDesc& desc = chain.descs[i];
    const bool is_write = (desc.flags & VirtioMmioDevice::kDescFlagWrite) != 0U;

    if (!is_write) {
      if (seen_writable) {
        // VirtIO 1.2 §2.7.5 forbids device-readable descriptors after writable ones.
        return 0U;
      }
      if (total_in > kMaxRequestBytes || desc.len > kMaxRequestBytes - total_in) {
        return 0U;
      }
      total_in += desc.len;
      write_start = i + 1U;
    } else {
      seen_writable = true;
      total_out += desc.len;
    }
  }

  if (total_in < sizeof(fuse::FuseInHeader)) {
    return 0U;
  }

  // Gather all device-readable descriptors into `in_buf_`.
  in_buf_.resize(total_in);
  size_t in_off = 0U;
  for (size_t i = 0U; i < write_start; ++i) {
    const VirtqDesc& desc = chain.descs[i];
    if (desc.len == 0U) {
      continue;
    }
    if (!transport.DmaRead(desc.addr, in_buf_.data() + in_off, desc.len)) {
      return 0U;
    }
    in_off += desc.len;
  }

  // Execute the FUSE request synchronously against the sandboxed `FuseServer`.
  server_->HandleRequest(in_buf_, out_buf_, total_out);

  // No-reply opcodes (`FORGET` / `BATCH_FORGET`) leave `out_buf_` empty and
  // legitimately have zero device-writable descriptors.
  if (out_buf_.empty()) {
    return 0U;
  }

  // Scatter-write `out_buf_` into device-writable descriptors. `DmaWrite`
  // automatically notifies JIT SMC code pages for every modified guest page.
  size_t out_off = 0U;
  for (size_t i = write_start; i < chain.descs.size() && out_off < out_buf_.size(); ++i) {
    const VirtqDesc& desc = chain.descs[i];
    if (desc.len == 0U) {
      continue;
    }
    const size_t chunk = std::min<size_t>(desc.len, out_buf_.size() - out_off);
    if (!transport.DmaWrite(desc.addr, out_buf_.data() + out_off, chunk)) {
      return static_cast<uint32_t>(out_off);
    }
    out_off += chunk;
  }

  return static_cast<uint32_t>(out_off);
}

}  // namespace prism
