#pragma once

// =============================================================================
// devices/uart16550.hpp — NS16550A Serial UART with RX FIFO & THRE Interrupts
// =============================================================================
//
// Models the QEMU `virt` NS16550A UART mapped at `0x1000_0000` (size `0x100`,
// PLIC IRQ 10) for interactive consoles and `xv6-riscv` (`kernel/uart.c`):
//   - `+0` (`RBR` read / `THR` write / `DLL` when `LCR.DLAB == 1`)
//   - `+1` (`IER` / `DLM` when `LCR.DLAB == 1`): `bit 0 = RX_ENABLE`,
//     `bit 1 = TX_ENABLE`
//   - `+2` (`IIR` read / `FCR` write): `0x01` no IRQ, `0x04` RX available,
//     `0x02` THR empty, ORed with `0xC0` when FIFO is enabled
//   - `+3` (`LCR`, bit 7 = `DLAB`), `+4` (`MCR`), `+5` (`LSR`), `+6` (`MSR`),
//     `+7` (`SCR`)
//
// ARCHITECTURAL INVARIANTS (`xv6-riscv` Compatibility):
// 1. `LSR` always advertises `THRE | TEMT` (`0x60`) because transmitted bytes
//    deliver synchronously to `tx_callback_`, while `LSR.DR` (`0x01`) tracks
//    `!rx_fifo_.empty()`.
// 2. `thre_ip_` models NS16550A TX-empty interrupt latching: writing `THR`
//    invokes `tx_callback_(byte)` and sets `thre_ip_ = true`; enabling
//    `IER.TX_ENABLE` on a `0 -> 1` transition also sets `thre_ip_ = true`;
//    reading `IIR` clears `thre_ip_ = false` ONLY when `THRE` is the reported
//    cause (lower priority than pending RX).
// 3. `update_irq()` drives `plic_.set_irq(irq_, rx_irq || tx_irq)`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>

#include "devices/device.hpp"
#include "devices/plic.hpp"
#include "devices/virt_map.hpp"

namespace prism {

// QEMU `virt` NS16550A-compatible serial controller attached to a `Plic` IRQ.
class Uart16550 final : public Device {
 public:
  static constexpr uint64_t kBaseAddr = virt_map::kUartBase;
  static constexpr uint64_t kSize = virt_map::kUartSize;
  static constexpr uint32_t kDefaultIrq = virt_map::kUartIrq;

  // Bounded RX FIFO capacity preventing an unread guest (via `PushRxByte` or
  // `MCR_LOOP` loopback writes) from growing `rx_fifo_` without limit.
  static constexpr size_t kMaxRxFifoBytes = 4096U;

  // Standard 16550A register offsets (`+0..+7`).
  static constexpr uint64_t kRegRbrThrDll = 0ULL;
  static constexpr uint64_t kRegIerDlm = 1ULL;
  static constexpr uint64_t kRegIirFcr = 2ULL;
  static constexpr uint64_t kRegLcr = 3ULL;
  static constexpr uint64_t kRegMcr = 4ULL;
  static constexpr uint64_t kRegLsr = 5ULL;
  static constexpr uint64_t kRegMsr = 6ULL;
  static constexpr uint64_t kRegScr = 7ULL;

  // Key register field masks.
  static constexpr uint8_t kIerRxEnable = 1U << 0;
  static constexpr uint8_t kIerTxEnable = 1U << 1;
  static constexpr uint8_t kFcrFifoEnable = 1U << 0;
  static constexpr uint8_t kFcrClearRx = 1U << 1;
  static constexpr uint8_t kLcrDlab = 1U << 7;
  static constexpr uint8_t kMcrDtr = 1U << 0;
  static constexpr uint8_t kMcrRts = 1U << 1;
  static constexpr uint8_t kMcrOut1 = 1U << 2;
  static constexpr uint8_t kMcrOut2 = 1U << 3;
  static constexpr uint8_t kMcrLoop = 1U << 4;
  static constexpr uint8_t kLsrDataReady = 1U << 0;
  static constexpr uint8_t kLsrThre = 1U << 5;
  static constexpr uint8_t kLsrTemt = 1U << 6;
  static constexpr uint8_t kMsrCts = 1U << 4;
  static constexpr uint8_t kMsrDsr = 1U << 5;
  static constexpr uint8_t kMsrRi = 1U << 6;
  static constexpr uint8_t kMsrDcd = 1U << 7;

  explicit Uart16550(Plic& plic, uint32_t irq = kDefaultIrq);

  // Registers the host output callback invoked synchronously on every `THR` write.
  void SetTxCallback(std::function<void(uint8_t)> cb);

  // Enqueues an incoming host/keyboard byte and raises the PLIC IRQ if RX is enabled.
  void PushRxByte(uint8_t byte);

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  uint64_t ReadImpl(uint64_t offset, uint8_t size, bool side_effects);
  bool DlabEnabled() const noexcept { return (lcr_ & kLcrDlab) != 0U; }
  bool RxIrqPending() const noexcept { return (ier_ & kIerRxEnable) != 0U && !rx_fifo_.empty(); }
  bool TxIrqPending() const noexcept { return (ier_ & kIerTxEnable) != 0U && thre_ip_; }
  void UpdateIrqLocked();

  Plic& plic_;
  uint32_t irq_ = kDefaultIrq;
  mutable std::mutex mu_;
  std::function<void(uint8_t)> tx_callback_;

  std::deque<uint8_t> rx_fifo_;
  uint8_t ier_ = 0U;
  uint8_t lcr_ = 0U;
  uint8_t mcr_ = 0U;
  uint8_t msr_ = 0U;
  uint8_t scr_ = 0U;
  uint8_t dll_ = 0U;
  uint8_t dlm_ = 0U;
  bool fifo_enabled_ = false;
  bool thre_ip_ = false;
};

}  // namespace prism
