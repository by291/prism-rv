// =============================================================================
// devices/virtio_net.cpp — VirtIO-MMIO v2 Ethernet NIC Backend Implementation
// =============================================================================

#include "devices/virtio_net.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "core/types.hpp"

namespace prism {
namespace {

constexpr std::array<VirtqueueConfig, 2> kNetQueueConfigs = {{
    VirtqueueConfig{.max_size = VirtioNetBackend::kQueueNumMax},
    VirtqueueConfig{.max_size = VirtioNetBackend::kQueueNumMax},
}};

}  // namespace

VirtioNetBackend::VirtioNetBackend(NetBackend* net_backend, std::array<uint8_t, 6> mac)
    : net_backend_(net_backend), mac_(mac) {
  tx_scratch_.reserve(kVirtioNetHdrSize + kMaxEthFrameSize);
}

uint32_t VirtioNetBackend::DeviceId() const noexcept {
  return kDeviceIdNet;
}

uint64_t VirtioNetBackend::DeviceFeatures() const noexcept {
  return kFeatureMac | kFeatureStatus;
}

std::span<const VirtqueueConfig> VirtioNetBackend::QueueConfigs() const noexcept {
  return kNetQueueConfigs;
}

uint64_t VirtioNetBackend::ReadConfig(uint64_t offset, uint8_t size) const {
  // VirtIO 1.2 §5.1.4 `virtio_net_config`:
  //   - bytes 0..5: `mac[6]`
  //   - bytes 6..7: `status` (little-endian `VIRTIO_NET_S_LINK_UP = 1`)
  if (offset >= 8ULL) {
    return 0ULL;
  }

  std::array<uint8_t, 8> cfg{};
  for (size_t i = 0U; i < 6U; ++i) {
    cfg[i] = mac_[i];
  }
  cfg[6] = static_cast<uint8_t>(kStatusLinkUp & 0xFFU);
  cfg[7] = static_cast<uint8_t>((kStatusLinkUp >> 8) & 0xFFU);

  const uint8_t avail = static_cast<uint8_t>(std::min<uint64_t>(size, 8ULL - offset));
  uint64_t value = 0ULL;
  for (uint8_t i = 0U; i < avail; ++i) {
    value |= static_cast<uint64_t>(cfg[static_cast<size_t>(offset) + i]) << (i * 8U);
  }
  return value & WidthMask(avail);
}

bool VirtioNetBackend::DeliverOneRxFrame(std::span<const uint8_t> frame,
                                         VirtioTransportAccess& transport) {
  VirtqChain chain;
  chain.descs.reserve(4U);
  if (!transport.PopAvail(kQueueRx, chain)) {
    return false;
  }

  const size_t total_len = kVirtioNetHdrSize + frame.size();
  if (chain.TotalWritableBytes() < total_len) {
    // Return undersized buffer unused so the guest does not leak descriptors.
    (void)transport.PushUsed(kQueueRx, chain.head_idx, 0U);
    return true;
  }

  // Construct 12-byte `virtio_net_hdr_v1`: zeroed offloads + `num_buffers = 1` (LE).
  std::array<uint8_t, kVirtioNetHdrSize> hdr{};
  hdr[10] = 1U;
  hdr[11] = 0U;

  const std::array<std::span<const uint8_t>, 2> spans = {hdr, frame};
  size_t written = 0U;
  const bool ok = chain.ScatterWritableSpans(transport, spans, written);

  const uint32_t used_len = ok ? static_cast<uint32_t>(written) : 0U;
  (void)transport.PushUsed(kQueueRx, chain.head_idx, used_len);
  return true;
}

void VirtioNetBackend::PushRxFrame(std::span<const uint8_t> frame,
                                   VirtioTransportAccess& transport) {
  if (frame.size() < kMinEthFrameSize || frame.size() > kMaxEthFrameSize) {
    return;
  }

  // Drop inbound frames cleanly while the guest driver has not initialized or
  // has reset the NIC (`Status = 0` / link down).
  if (!transport.QueueReady(kQueueRx)) {
    return;
  }

  if (!rx_pending_.empty()) {
    DrainRx(transport);
  }

  if (rx_pending_.empty() && DeliverOneRxFrame(frame, transport)) {
    transport.RaiseUsedIrq();
    return;
  }

  // Queue 0 temporarily has no available RX buffers; enqueue with tail-drop cap.
  if (rx_pending_.size() < kMaxRxQueuedFrames) {
    rx_pending_.emplace_back(frame.begin(), frame.end());
  }
}

void VirtioNetBackend::DrainRx(VirtioTransportAccess& transport) {
  if (rx_pending_.empty() || !transport.QueueReady(kQueueRx)) {
    return;
  }

  bool pushed_any = false;
  while (!rx_pending_.empty()) {
    const std::vector<uint8_t>& front = rx_pending_.front();
    if (!DeliverOneRxFrame(front, transport)) {
      break;
    }

    rx_pending_.pop_front();
    pushed_any = true;
  }

  if (pushed_any) {
    transport.RaiseUsedIrq();
  }
}

void VirtioNetBackend::ProcessTx(VirtioTransportAccess& transport) {
  VirtqChain chain;
  chain.descs.reserve(4U);
  bool processed_any = false;

  constexpr size_t kMaxTxBytes = kVirtioNetHdrSize + kMaxEthFrameSize;

  while (transport.PopAvail(kQueueTx, chain)) {
    const bool dma_ok = chain.GatherReadable(transport, tx_scratch_, kMaxTxBytes);
    if (dma_ok && net_backend_ != nullptr &&
        tx_scratch_.size() >= kVirtioNetHdrSize + kMinEthFrameSize) {
      const auto eth_frame = std::span<const uint8_t>(tx_scratch_).subspan(kVirtioNetHdrSize);
      net_backend_->SendFrame(eth_frame);
    }

    if (!transport.PushUsed(kQueueTx, chain.head_idx, 0U)) {
      break;
    }
    processed_any = true;
  }

  if (processed_any) {
    transport.RaiseUsedIrq();
  }
}

void VirtioNetBackend::OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) {
  if (queue_idx == kQueueRx) {
    DrainRx(transport);
  } else if (queue_idx == kQueueTx) {
    ProcessTx(transport);
  }
}

void VirtioNetBackend::OnReset() {
  // Only reset NIC-side queued RX frames here: `OnReset()` can run synchronously
  // on a CPU hart thread under `VirtioMmioDevice::mu_` when the guest writes
  // `Status = 0` while `IoEventLoop` is running. Warm-reboot NAT reset is
  // orchestrated exclusively by `Machine::PerformWarmReboot()` after stopping
  // `IoEventLoop`.
  rx_pending_.clear();
}

}  // namespace prism
