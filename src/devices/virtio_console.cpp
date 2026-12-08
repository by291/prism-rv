// =============================================================================
// devices/virtio_console.cpp — Single-Port VirtIO-MMIO v2 Console Implementation
// =============================================================================

#include "devices/virtio_console.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "core/types.hpp"

namespace prism {
namespace {

constexpr std::array<VirtqueueConfig, 2> kConsoleQueueConfigs = {{
    VirtqueueConfig{.max_size = VirtioConsoleBackend::kQueueNumMax},
    VirtqueueConfig{.max_size = VirtioConsoleBackend::kQueueNumMax},
}};

}  // namespace

VirtioConsoleBackend::VirtioConsoleBackend(std::function<void(uint8_t)> tx_callback,
                                           uint16_t initial_cols, uint16_t initial_rows)
    : tx_callback_(std::move(tx_callback)),
      cols_(initial_cols > 0U ? initial_cols : 80U),
      rows_(initial_rows > 0U ? initial_rows : 24U) {}

uint32_t VirtioConsoleBackend::DeviceId() const noexcept {
  return kDeviceIdConsole;
}

uint64_t VirtioConsoleBackend::DeviceFeatures() const noexcept {
  return kFeatureSize;
}

std::span<const VirtqueueConfig> VirtioConsoleBackend::QueueConfigs() const noexcept {
  return kConsoleQueueConfigs;
}

uint64_t VirtioConsoleBackend::ReadConfig(uint64_t offset, uint8_t size) const {
  // VirtIO 1.2 §5.3.4 `virtio_console_config`: `cols` (`+0..+1`), `rows` (`+2..+3`).
  if (offset >= 4ULL) {
    return 0ULL;
  }

  const uint32_t packed = static_cast<uint32_t>(cols_) | (static_cast<uint32_t>(rows_) << 16);
  const uint8_t avail = static_cast<uint8_t>(std::min<uint64_t>(size, 4ULL - offset));
  return (static_cast<uint64_t>(packed) >> (offset * 8ULL)) & WidthMask(avail);
}

void VirtioConsoleBackend::PushRxByte(uint8_t byte, VirtioTransportAccess& transport) {
  if (rx_buffer_.size() < kMaxRxBufferBytes) {
    rx_buffer_.push_back(byte);
  }
  DrainRx(transport);
}

void VirtioConsoleBackend::SetSize(uint16_t cols, uint16_t rows, VirtioTransportAccess* transport) {
  if (cols == 0U || rows == 0U) {
    return;
  }
  if (cols == cols_ && rows == rows_) {
    return;
  }

  cols_ = cols;
  rows_ = rows;

  if (transport != nullptr) {
    transport->NotifyConfigChange();
  }
}

void VirtioConsoleBackend::DrainRx(VirtioTransportAccess& transport) {
  if (rx_buffer_.empty() || !transport.QueueReady(kQueueRx)) {
    return;
  }

  VirtqChain chain;
  chain.descs.reserve(4U);
  std::vector<uint8_t> chunk;
  bool pushed_any = false;

  while (!rx_buffer_.empty() && transport.PopAvail(kQueueRx, chain)) {
    uint32_t total_written = 0U;

    for (const VirtqDesc& desc : chain.descs) {
      if (rx_buffer_.empty()) {
        break;
      }
      if ((desc.flags & VirtioMmioDevice::kDescFlagWrite) == 0U || desc.len == 0U) {
        continue;
      }

      const size_t n = std::min<size_t>(static_cast<size_t>(desc.len), rx_buffer_.size());
      chunk.resize(n);
      for (size_t i = 0U; i < n; ++i) {
        chunk[i] = rx_buffer_.front();
        rx_buffer_.pop_front();
      }

      if (!transport.DmaWrite(desc.addr, chunk.data(), n)) {
        // Restore unsent bytes to the front of the RX queue on invalid DMA address.
        for (size_t i = n; i > 0U; --i) {
          rx_buffer_.push_front(chunk[i - 1U]);
        }
        break;
      }

      total_written += static_cast<uint32_t>(n);
    }

    if (!transport.PushUsed(kQueueRx, chain.head_idx, total_written)) {
      break;
    }
    pushed_any = true;
  }

  if (pushed_any) {
    transport.RaiseUsedIrq();
  }
}

void VirtioConsoleBackend::ProcessTx(VirtioTransportAccess& transport) {
  VirtqChain chain;
  chain.descs.reserve(4U);

  // Stream TX bytes through a fixed 4 KiB stack buffer instead of resizing a
  // heap `std::vector` to `desc.len`, ensuring a malicious `len = 0xFFFF'FFFFU`
  // descriptor can never trigger host OOM and excess chain bytes are dropped.
  std::array<uint8_t, 4096U> buf{};
  bool processed_any = false;

  while (transport.PopAvail(kQueueTx, chain)) {
    size_t chain_bytes = 0U;

    for (const VirtqDesc& desc : chain.descs) {
      if ((desc.flags & VirtioMmioDevice::kDescFlagWrite) != 0U || desc.len == 0U) {
        continue;
      }
      if (chain_bytes >= kMaxTxBytesPerChain) {
        break;
      }

      uint32_t offset = 0U;
      bool dma_ok = true;
      while (offset < desc.len && chain_bytes < kMaxTxBytesPerChain) {
        const size_t remaining_desc = static_cast<size_t>(desc.len - offset);
        const size_t remaining_cap = kMaxTxBytesPerChain - chain_bytes;
        const size_t chunk_len = std::min<size_t>({buf.size(), remaining_desc, remaining_cap});

        if (desc.addr > std::numeric_limits<uint64_t>::max() - offset ||
            !transport.DmaRead(desc.addr + offset, buf.data(), chunk_len)) {
          dma_ok = false;
          break;
        }

        if (tx_callback_) {
          for (size_t i = 0U; i < chunk_len; ++i) {
            tx_callback_(buf[i]);
          }
        }

        offset += static_cast<uint32_t>(chunk_len);
        chain_bytes += chunk_len;
      }

      if (!dma_ok) {
        break;
      }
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

void VirtioConsoleBackend::OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) {
  if (queue_idx == kQueueRx) {
    DrainRx(transport);
  } else if (queue_idx == kQueueTx) {
    ProcessTx(transport);
  }
}

void VirtioConsoleBackend::OnReset() {
  rx_buffer_.clear();
}

}  // namespace prism
