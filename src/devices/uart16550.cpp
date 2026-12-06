// =============================================================================
// devices/uart16550.cpp — NS16550A Serial UART Implementation
// =============================================================================

#include "devices/uart16550.hpp"

#include <cstdint>
#include <utility>

namespace prism {
namespace {

constexpr bool IsValidAccessSize(uint8_t size) noexcept {
    return size == 1 || size == 2 || size == 4 || size == 8;
}

}  // namespace

Uart16550::Uart16550(Plic& plic, uint32_t irq) : plic_(plic), irq_(irq) {}

void Uart16550::SetTxCallback(std::function<void(uint8_t)> cb) {
    tx_callback_ = std::move(cb);
}

void Uart16550::PushRxByte(uint8_t byte) {
    rx_fifo_.push_back(byte);
    UpdateIrq();
}

void Uart16550::UpdateIrq() noexcept {
    plic_.SetIrq(irq_, RxIrqPending() || TxIrqPending());
}

uint64_t Uart16550::Read(uint64_t offset, uint8_t size) {
    if (!IsValidAccessSize(size) || offset >= 8ULL) {
        return 0ULL;
    }

    switch (offset) {
        case kRegRbrThrDll: {
            if (DlabEnabled()) {
                return static_cast<uint64_t>(dll_);
            }
            if (rx_fifo_.empty()) {
                return 0ULL;
            }
            const uint8_t byte = rx_fifo_.front();
            rx_fifo_.pop_front();
            UpdateIrq();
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
                // Reading `IIR` clears `thre_ip_` only when THRE is the reported interrupt.
                thre_ip_ = false;
                UpdateIrq();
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

        case kRegMsr:
            return static_cast<uint64_t>(msr_);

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

    switch (offset) {
        case kRegRbrThrDll:
            if (DlabEnabled()) {
                dll_ = val;
                return;
            }
            if (tx_callback_) {
                tx_callback_(val);
            }
            // Transmission completes synchronously, so `THR` immediately becomes empty
            // and latches a `THRE` edge for `IER.TX_ENABLE` consumers such as `xv6`.
            thre_ip_ = true;
            UpdateIrq();
            return;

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
            UpdateIrq();
            return;
        }

        case kRegIirFcr:
            fifo_enabled_ = (val & kFcrFifoEnable) != 0U;
            if ((val & kFcrClearRx) != 0U) {
                rx_fifo_.clear();
                UpdateIrq();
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

}  // namespace prism
