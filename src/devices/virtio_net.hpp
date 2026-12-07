#pragma once

// =============================================================================
// devices/virtio_net.hpp — VirtIO-MMIO v2 Ethernet NIC Backend (VirtIO 1.2)
// =============================================================================
//
// Implements a VirtIO 1.2 §5.1 network device (`DeviceID = 1`, QEMU `virt`
// Slot 3 at `0x1000_4000`, PLIC IRQ 4) compatible with upstream Linux's
// `virtio_net.ko`:
//   - Advertises `VIRTIO_NET_F_MAC` (bit 5) and `VIRTIO_NET_F_STATUS` (bit 16)
//     alongside `VirtioMmioDevice`'s automatic `VIRTIO_F_VERSION_1`.
//   - Deliberately omits `VIRTIO_NET_F_MRG_RXBUF`, checksum/TSO offloads, and
//     multi-queue so every frame uses the standard 12-byte `virtio_net_hdr_v1`
//     prefix and clean software checksums.
//   - Two split virtqueues (`kQueueNumMax = 256`):
//       * Queue `0` (`receiveq`, RX): host -> guest frames, with a bounded
//         tail-drop queue (`rx_pending_`) when `receiveq` is momentarily out
//         of posted descriptors while the NIC is active.
//       * Queue `1` (`transmitq`, TX): guest -> host frames stripped of the
//         12-byte `virtio_net_hdr_v1` and forwarded to `NetBackend::SendFrame`.
//
// CONCURRENCY & RESET INVARIANT:
//   Guest MMIO writes of `Status = 0` (during Linux `virtio_net.ko` probe,
//   `ip link set eth0 down`, or module unload) invoke `OnReset()` on a CPU
//   hart thread while holding `VirtioMmioDevice::mu_` and while `IoEventLoop`
//   is running. `OnReset()` therefore clears ONLY NIC-side `rx_pending_` and
//   never calls `net_backend_->Reset()`.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>
#include <vector>

#include "devices/net_backend.hpp"
#include "devices/virtio_mmio.hpp"

namespace prism {

// VirtIO 1.2 §5.1 single-queue-pair Ethernet NIC backend.
class VirtioNetBackend final : public VirtioDeviceBackend {
 public:
  static constexpr uint32_t kDeviceIdNet = 1U;
  static constexpr uint32_t kQueueNumMax = 256U;
  static constexpr uint32_t kQueueRx = 0U;
  static constexpr uint32_t kQueueTx = 1U;

  // VirtIO 1.2 §5.1.3 feature flags and §5.1.4 link status bit.
  static constexpr uint64_t kFeatureMac = uint64_t{1} << 5;
  static constexpr uint64_t kFeatureStatus = uint64_t{1} << 16;
  static constexpr uint16_t kStatusLinkUp = 1U;

  // VirtIO 1.2 §5.1.6 `struct virtio_net_hdr_v1` (always 12 bytes with `VERSION_1`).
  static constexpr size_t kVirtioNetHdrSize = 12U;
  static constexpr size_t kMinEthFrameSize = 14U;
  static constexpr size_t kMaxEthFrameSize = 1522U;
  static constexpr size_t kMaxRxQueuedFrames = 128U;

  static constexpr std::array<uint8_t, 6> kDefaultMac = {0x52U, 0x54U, 0x00U, 0x12U, 0x34U, 0x56U};

  explicit VirtioNetBackend(NetBackend* net_backend = nullptr,
                            std::array<uint8_t, 6> mac = kDefaultMac);

  // Delivers one inbound raw L2 Ethernet frame (no `virtio_net_hdr`, no FCS)
  // to the guest `receiveq`. Drops frames silently while the NIC is down/reset
  // (`!transport.QueueReady(kQueueRx)`). Must run under `WithLockedAccess`.
  void PushRxFrame(std::span<const uint8_t> frame, VirtioTransportAccess& transport);

  const std::array<uint8_t, 6>& Mac() const noexcept { return mac_; }

  uint32_t DeviceId() const noexcept override;
  uint64_t DeviceFeatures() const noexcept override;
  std::span<const VirtqueueConfig> QueueConfigs() const noexcept override;
  uint64_t ReadConfig(uint64_t offset, uint8_t size) const override;
  void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override;
  void OnReset() override;

 private:
  bool DeliverOneRxFrame(std::span<const uint8_t> frame, VirtioTransportAccess& transport);
  void DrainRx(VirtioTransportAccess& transport);
  void ProcessTx(VirtioTransportAccess& transport);

  NetBackend* net_backend_ = nullptr;
  std::array<uint8_t, 6> mac_ = kDefaultMac;
  std::deque<std::vector<uint8_t>> rx_pending_;
  std::vector<uint8_t> tx_scratch_;
};

}  // namespace prism
