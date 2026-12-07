// =============================================================================
// devices/virtio_rng.cpp — VirtIO-MMIO v2 Entropy Device Backend Implementation
// =============================================================================

#include "devices/virtio_rng.hpp"

#include <array>
#include <cstdint>
#include <span>

#include "core/host_entropy.hpp"

namespace prism {
namespace {

constexpr std::array<VirtqueueConfig, 1> kRngQueueConfigs = {{
    VirtqueueConfig{.max_size = VirtioRngBackend::kQueueNumMax},
}};

}  // namespace

uint32_t VirtioRngBackend::DeviceId() const noexcept {
  return kDeviceIdRng;
}

uint64_t VirtioRngBackend::DeviceFeatures() const noexcept {
  return 0ULL;
}

std::span<const VirtqueueConfig> VirtioRngBackend::QueueConfigs() const noexcept {
  return kRngQueueConfigs;
}

uint64_t VirtioRngBackend::ReadConfig(uint64_t /*offset*/, uint8_t /*size*/) const {
  return 0ULL;
}

void VirtioRngBackend::OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) {
  if (queue_idx != 0U) {
    return;
  }

  VirtqChain chain;
  chain.descs.reserve(4U);

  bool processed_any = false;
  while (transport.PopAvail(0U, chain)) {
    uint32_t bytes_written = 0U;

    // Fill every device-writable descriptor in the chain directly in guest DRAM
    // and notify SMC code-page tracking so executable pages remain coherent.
    for (const VirtqDesc& desc : chain.descs) {
      if ((desc.flags & VirtioMmioDevice::kDescFlagWrite) == 0U || desc.len == 0U) {
        continue;
      }

      uint8_t* dst = transport.DramHostPtr(desc.addr, desc.len);
      if (dst == nullptr) {
        break;
      }

      FillHostEntropy(std::span<uint8_t>(dst, desc.len));
      transport.NotifyCodePages(desc.addr, desc.len);
      bytes_written += desc.len;
    }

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
