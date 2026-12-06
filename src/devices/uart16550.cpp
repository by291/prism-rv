// =============================================================================
// devices/uart16550.cpp — NS16550A Serial UART Implementation
// =============================================================================

#include "devices/uart16550.hpp"

#include <cstdint>
#include <utility>

namespace prism {
namespace {

constexpr bool is_valid_access_size(uint8_t size) noexcept {
    return size == 1 || size == 2 || size == 4 || size == 8;
}

}  // namespace

Uart16550::Uart16550(Plic& plic, uint32_t irq) : plic_(plic), irq_(irq) {}

void Uart16550::set_tx_callback(std::function<void(uint8_t)> cb) {
    tx_callback_ = std::move(cb);
}

void Uart16550::push_rx_byte(uint8_t byte) {
    rx_fifo_.push_back(byte);
    update_irq();
}

void Uart16550::update_irq() noexcept {
    plic_.set_irq(irq_, rx_irq_pending() || tx_irq_pending());
}

uint64_t Uart16550::read(uint64_t offset, uint8_t size) {
    if (!is_valid_access_size(size) || offset >= 8ULL) {
        return 0ULL;
    }

    switch (offset) {
        case kRegRbrThrDll: {
            if (dlab_enabled()) {
                return static_cast<uint64_t>(dll_);
            }
            if (rx_fifo_.empty()) {
                return 0ULL;
            }
            const uint8_t byte = rx_fifo_.front();
            rx_fifo_.pop_front();
            update_irq();
            return static_cast<uint64_t>(byte);
        }

        case kRegIerDlm:
            return static_cast<uint64_t>(dlab_enabled() ? dlm_ : ier_);

        case kRegIirFcr: {
            const uint8_t fifo_bits = fifo_enabled_ ? 0xC0U : 0x00U;
            // NS16550A priority: RX Data Available (0x04) takes precedence over THRE (0x02).
            if (rx_irq_pending()) {
                return static_cast<uint64_t>(fifo_bits | 0x04U);
            }
            if (tx_irq_pending()) {
                // Reading `IIR` clears `thre_ip_` only when THRE is the reported interrupt.
                thre_ip_ = false;
                update_irq();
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

void Uart16550::write(uint64_t offset, uint8_t size, uint64_t value) {
    if (!is_valid_access_size(size) || offset >= 8ULL) {
        return;
    }

    const uint8_t val = static_cast<uint8_t>(value & 0xFFULL);

    switch (offset) {
        case kRegRbrThrDll:
            if (dlab_enabled()) {
                dll_ = val;
                return;
            }
            if (tx_callback_) {
                tx_callback_(val);
            }
            // Transmission completes synchronously, so `THR` immediately becomes empty
            // and latches a `THRE` edge for `IER.TX_ENABLE` consumers such as `xv6`.
            thre_ip_ = true;
            update_irq();
            return;

        case kRegIerDlm: {
            if (dlab_enabled()) {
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
            update_irq();
            return;
        }

        case kRegIirFcr:
            fifo_enabled_ = (val & kFcrFifoEnable) != 0U;
            if ((val & kFcrClearRx) != 0U) {
                rx_fifo_.clear();
                update_irq();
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
