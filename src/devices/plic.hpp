// =============================================================================
// devices/plic.hpp — RISC-V Platform-Level Interrupt Controller (PLIC)
// =============================================================================
//
// Models the QEMU `virt` PLIC mapped at `0x0C00_0000` (size `0x0400_0000`,
// 64 MiB) supporting interrupt sources `1..1023` across two hart-0 target
// contexts (`0 = M-mode`, `1 = S-mode`, matching `xv6-riscv` `kernel/plic.c`):
//   - `0x000000 + irq * 4`: Source priority (`irq = 0` hardwired 0).
//   - `0x001000 + (irq / 32) * 4`: Read-only interrupt pending bitmap.
//   - `0x002000 + ctx * 0x80 + (irq / 32) * 4`: Per-context enable bitmap
//     (`0x2000` = M-mode, `0x2080` = S-mode `PLIC_SENABLE(0)`).
//   - `0x200000 + ctx * 0x1000`: Context priority threshold (`0x201000` =
//     S-mode `PLIC_SPRIORITY(0)`).
//   - `0x200004 + ctx * 0x1000`: Context claim (read) / complete (write)
//     (`0x201004` = S-mode `PLIC_SCLAIM(0)`).
//
// ARCHITECTURAL INVARIANTS:
// 1. Level-triggered gateway semantics: `CLAIM` atomically returns the highest-
//    priority pending+enabled+unclaimed IRQ with `priority > threshold`
//    (lowest IRQ ID breaks ties), clears its pending bit, and marks it
//    in-flight. `COMPLETE` clears the in-flight bit and immediately re-latches
//    pending if the device line is still asserted (`level == true`).
// 2. All PLIC registers are 32-bit aligned; non-4-byte or unaligned accesses
//    return `0` / no-op to prevent accidental multi-register claim side effects.
// =============================================================================

#pragma once

#include <array>
#include <cstdint>

#include "devices/device.hpp"

namespace prism {

// QEMU `virt` Platform-Level Interrupt Controller driving `MEIP` and `SEIP`.
class Plic final : public Device {
public:
    static constexpr uint64_t kBaseAddr = 0x0C00'0000ULL;
    static constexpr uint64_t kSize = 0x0400'0000ULL;

    static constexpr uint32_t kMaxIrqs = 1024U;
    static constexpr uint32_t kNumWords = kMaxIrqs / 32U;
    static constexpr uint32_t kNumContexts = 2U;

    static constexpr uint32_t kContextMMode = 0U;
    static constexpr uint32_t kContextSMode = 1U;

    static constexpr uint64_t kPriorityBase = 0x000000ULL;
    static constexpr uint64_t kPendingBase = 0x001000ULL;
    static constexpr uint64_t kEnableBase = 0x002000ULL;
    static constexpr uint64_t kEnableStride = 0x80ULL;
    static constexpr uint64_t kContextBase = 0x200000ULL;
    static constexpr uint64_t kContextStride = 0x1000ULL;

    Plic() = default;

    // Updates the external level-triggered interrupt line for `irq` (`1..1023`).
    void set_irq(uint32_t irq, bool level) noexcept;

    bool meip_pending() const noexcept { return context_pending_[kContextMMode]; }
    bool seip_pending() const noexcept { return context_pending_[kContextSMode]; }

    uint64_t read(uint64_t offset, uint8_t size) override;
    void write(uint64_t offset, uint8_t size, uint64_t value) override;

private:
    uint32_t highest_pending_irq(uint32_t ctx) const noexcept;
    uint32_t claim_irq(uint32_t ctx) noexcept;
    void complete_irq(uint32_t ctx, uint32_t irq) noexcept;
    void update_context_outputs() noexcept;

    std::array<uint32_t, kMaxIrqs> priorities_{};
    std::array<uint32_t, kNumWords> level_words_{};
    std::array<uint32_t, kNumWords> pending_words_{};
    std::array<uint32_t, kNumWords> claimed_words_{};
    std::array<std::array<uint32_t, kNumWords>, kNumContexts> enable_words_{};
    std::array<uint32_t, kNumContexts> thresholds_{};
    std::array<bool, kNumContexts> context_pending_{};
};

}  // namespace prism
