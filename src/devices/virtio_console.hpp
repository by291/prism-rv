#pragma once

// =============================================================================
// devices/virtio_console.hpp — Single-Port VirtIO-MMIO v2 Console Backend
// =============================================================================
//
// Implements a single-port VirtIO 1.2 §5.3 console peripheral (`DeviceID = 3`,
// QEMU `virt` Slot 2 at `0x1000_3000`, PLIC IRQ 3) compatible with upstream
// Linux's `virtio_console.ko` (`/dev/hvc0`):
//   - Advertises `VIRTIO_CONSOLE_F_SIZE` (bit 0) so config space `0x100..0x103`
//     exposes live terminal dimensions (`uint16_t cols`, `uint16_t rows`) and
//     host `SIGWINCH` resizes propagate immediately via `NotifyConfigChange()`.
//   - Two split virtqueues:
//       * Queue `0` (`receiveq`, RX): host -> guest bytes, backed by a bounded
//         FIFO (`rx_buffer_`) so keystrokes arriving before/between guest RX
//         refills are never dropped and drain automatically on `QueueNotify(0)`.
//       * Queue `1` (`transmitq`, TX): guest -> host bytes delivered to
//         `tx_callback_` (defaulting to host stdout).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <span>

#include "devices/virtio_mmio.hpp"

namespace prism {

// VirtIO 1.2 single-port console backend with live `VIRTIO_CONSOLE_F_SIZE` sync.
class VirtioConsoleBackend final : public VirtioDeviceBackend {
 public:
  static constexpr uint32_t kDeviceIdConsole = 3U;
  static constexpr uint32_t kQueueNumMax = 64U;
  static constexpr uint32_t kQueueRx = 0U;
  static constexpr uint32_t kQueueTx = 1U;
  static constexpr uint64_t kFeatureSize = uint64_t{1} << 0;  // `VIRTIO_CONSOLE_F_SIZE`.
  static constexpr size_t kMaxRxBufferBytes = 4096U;

  // Hard per-chain cap on guest -> host TX bytes to prevent a single oversized
  // or looping descriptor chain from forcing unbounded host allocations or
  // stalling the vCPU thread inside `ProcessTx`.
  static constexpr size_t kMaxTxBytesPerChain = 64U * 1024U;

  explicit VirtioConsoleBackend(std::function<void(uint8_t)> tx_callback = {},
                                uint16_t initial_cols = 80U, uint16_t initial_rows = 24U);

  // Enqueues one incoming host byte and drains any ready guest RX buffers.
  // Must be called under `VirtioMmioDevice::WithLockedAccess`.
  void PushRxByte(uint8_t byte, VirtioTransportAccess& transport);

  // Updates advertised terminal dimensions (`cols` x `rows`). When `transport`
  // is non-null and dimensions actually changed, emits a VirtIO config-change IRQ.
  void SetSize(uint16_t cols, uint16_t rows, VirtioTransportAccess* transport = nullptr);

  uint16_t Cols() const noexcept { return cols_; }
  uint16_t Rows() const noexcept { return rows_; }

  uint32_t DeviceId() const noexcept override;
  uint64_t DeviceFeatures() const noexcept override;
  std::span<const VirtqueueConfig> QueueConfigs() const noexcept override;
  uint64_t ReadConfig(uint64_t offset, uint8_t size) const override;
  void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override;
  void OnReset() override;

 private:
  void DrainRx(VirtioTransportAccess& transport);
  void ProcessTx(VirtioTransportAccess& transport);

  std::function<void(uint8_t)> tx_callback_;
  std::deque<uint8_t> rx_buffer_;
  uint16_t cols_ = 80U;
  uint16_t rows_ = 24U;
};

}  // namespace prism
