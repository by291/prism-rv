// =============================================================================
// devices/uart16550.cpp — NS16550A Serial UART Implementation
// =============================================================================

#include "devices/uart16550.hpp"

#include <cstdint>
#include <utility>

#include "core/types.hpp"

namespace prism {

Uart16550::Uart16550(Plic& plic, uint32_t irq) : plic_(plic), irq_(irq) {}

void Uart16550::SetTxCallback(std::function<void(uint8_t)> cb) {
  std::lock_guard<std::mutex> lock(mu_);
  tx_callback_ = std::move(cb);
}

void Uart16550::PushRxByte(uint8_t byte) {
  std::lock_guard<std::mutex> lock(mu_);
  // Drop excess incoming bytes once `kMaxRxFifoBytes` is reached so an unread
  // guest cannot grow `rx_fifo_` without bound.
  if (rx_fifo_.size() < kMaxRxFifoBytes) {
    rx_fifo_.push_back(byte);
  }
  UpdateIrqLocked();
}

void Uart16550::UpdateIrqLocked() {
  // Strict lock hierarchy: `Uart16550::mu_` -> `Plic::mu_` (never reversed).
  plic_.SetIrq(irq_, RxIrqPending() || TxIrqPending());
}

uint64_t Uart16550::Read(uint64_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/true);
}

uint64_t Uart16550::Peek(uint64_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/false);
}

uint64_t Uart16550::ReadImpl(uint64_t offset, uint8_t size, bool side_effects) {
  if (!IsValidAccessSize(size) || offset >= 8ULL) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  switch (offset) {
    case kRegRbrThrDll: {
      if (DlabEnabled()) {
        return static_cast<uint64_t>(dll_);
      }
      if (rx_fifo_.empty()) {
        return 0ULL;
      }

      const uint8_t byte = rx_fifo_.front();
      if (side_effects) {
        rx_fifo_.pop_front();
        UpdateIrqLocked();
      }
      return static_cast<uint64_t>(byte);
    }

    case kRegIerDlm:
      return static_cast<uint64_t>(DlabEnabled() ? dlm_ : ier_);

    case kRegIirFcr: {
      const uint8_t fifo_bits = fifo_enabled_ ? 0xC0U : 0x00U;
      // NS16550A priority: RX Data Available (0x04) takes precedence over THRE (0x02).
      if (RxIrqPending()) {
        return static_cast<uint64_t>(fifo_bits | 0x04U);
      }
      if (TxIrqPending()) {
        // Reading `IIR` clears `thre_ip_` only for real guest reads when THRE is reported.
        if (side_effects) {
          thre_ip_ = false;
          UpdateIrqLocked();
        }
        return static_cast<uint64_t>(fifo_bits | 0x02U);
      }
      return static_cast<uint64_t>(fifo_bits | 0x01U);
    }

    case kRegLcr:
      return static_cast<uint64_t>(lcr_);

    case kRegMcr:
      return static_cast<uint64_t>(mcr_);

    case kRegLsr: {
      const uint8_t dr = rx_fifo_.empty() ? 0x00U : kLsrDataReady;
      return static_cast<uint64_t>(kLsrThre | kLsrTemt | dr);
    }

    case kRegMsr: {
      if ((mcr_ & kMcrLoop) != 0U) {
        // In NS16550A loopback mode (probed by Linux `serial8250` autoconfig),
        // MCR control outputs feed directly back into the upper nibble of MSR.
        uint8_t loop_msr = 0U;
        if ((mcr_ & kMcrRts) != 0U) {
          loop_msr |= kMsrCts;
        }
        if ((mcr_ & kMcrDtr) != 0U) {
          loop_msr |= kMsrDsr;
        }
        if ((mcr_ & kMcrOut1) != 0U) {
          loop_msr |= kMsrRi;
        }
        if ((mcr_ & kMcrOut2) != 0U) {
          loop_msr |= kMsrDcd;
        }
        return static_cast<uint64_t>(loop_msr);
      }
      return static_cast<uint64_t>(msr_);
    }

    case kRegScr:
      return static_cast<uint64_t>(scr_);

    default:
      return 0ULL;
  }
}

void Uart16550::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (!IsValidAccessSize(size) || offset >= 8ULL) {
    return;
  }

  const uint8_t val = static_cast<uint8_t>(value & 0xFFULL);
  std::function<void(uint8_t)> tx_cb;

  {
    std::lock_guard<std::mutex> lock(mu_);

    switch (offset) {
      case kRegRbrThrDll:
        if (DlabEnabled()) {
          dll_ = val;
          return;
        }
        if ((mcr_ & kMcrLoop) != 0U) {
          // Local loopback routes transmitted bytes directly back to RX FIFO,
          // dropping excess bytes once `kMaxRxFifoBytes` is reached to bound host memory.
          if (rx_fifo_.size() < kMaxRxFifoBytes) {
            rx_fifo_.push_back(val);
          }
        } else {
          tx_cb = tx_callback_;
        }
        // Transmission completes synchronously, so `THR` immediately becomes empty
        // and latches a `THRE` edge for `IER.TX_ENABLE` consumers such as `xv6`.
        thre_ip_ = true;
        UpdateIrqLocked();
        break;

      case kRegIerDlm: {
        if (DlabEnabled()) {
          dlm_ = val;
          return;
        }
        const uint8_t old_ier = ier_;
        ier_ = val & 0x0FU;
        if ((ier_ & kIerTxEnable) == 0U) {
          thre_ip_ = false;
        } else if ((old_ier & kIerTxEnable) == 0U) {
          thre_ip_ = true;
        }
        UpdateIrqLocked();
        return;
      }

      case kRegIirFcr:
        fifo_enabled_ = (val & kFcrFifoEnable) != 0U;
        if ((val & kFcrClearRx) != 0U) {
          rx_fifo_.clear();
          UpdateIrqLocked();
        }
        return;

      case kRegLcr:
        lcr_ = val;
        return;

      case kRegMcr:
        mcr_ = val;
        return;

      case kRegLsr:
      case kRegMsr:
        // `LSR` and `MSR` are read-only status registers.
        return;

      case kRegScr:
        scr_ = val;
        return;

      default:
        return;
    }
  }

  // Invoke host stdout/TX callback outside `mu_` to avoid blocking other harts.
  if (tx_cb) {
    tx_cb(val);
  }
}

void Uart16550::Reset() {
  std::lock_guard<std::mutex> lock(mu_);

  rx_fifo_.clear();
  ier_ = 0U;
  lcr_ = 0U;
  mcr_ = 0U;
  msr_ = 0U;
  scr_ = 0U;
  dll_ = 0U;
  dlm_ = 0U;
  fifo_enabled_ = false;
  thre_ip_ = false;

  // Ensure any previously asserted UART interrupt line is lowered on the PLIC.
  UpdateIrqLocked();
}

}  // namespace prism
