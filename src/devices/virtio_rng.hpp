#pragma once

// =============================================================================
// devices/virtio_rng.hpp — VirtIO-MMIO v2 Entropy Device Backend (VirtIO 1.2)
// =============================================================================
//
// Implements the VirtIO 1.2 §5.4 hardware entropy device (`DeviceID = 4`) as a
// `VirtioDeviceBackend` mounted in QEMU `virt` Slot 1 (`0x1000_2000`, IRQ 2):
//   - Single request virtqueue (`queue 0`, `max_size = 64`).
//   - Zero device-specific features or config space registers.
//   - On `QueueNotify(0)`, pops every available descriptor chain, fills every
//     device-writable descriptor with host OS CSPRNG bytes via `FillHostEntropy`
//     (notifying SMC code pages on each DMA write), publishes `used->idx`, and
//     asserts the PLIC interrupt.
// =============================================================================

#include <cstdint>
#include <span>

#include "devices/virtio_mmio.hpp"

namespace prism {

// VirtIO 1.2 entropy device backend executed inside a `VirtioMmioDevice` slot.
class VirtioRngBackend final : public VirtioDeviceBackend {
 public:
  static constexpr uint32_t kDeviceIdRng = 4U;
  static constexpr uint32_t kQueueNumMax = 64U;

  VirtioRngBackend() = default;

  uint32_t DeviceId() const noexcept override;
  uint64_t DeviceFeatures() const noexcept override;
  std::span<const VirtqueueConfig> QueueConfigs() const noexcept override;
  uint64_t ReadConfig(uint64_t offset, uint8_t size) const override;
  void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override;
};

}  // namespace prism
