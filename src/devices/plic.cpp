// =============================================================================
// devices/plic.cpp — RISC-V Platform-Level Interrupt Controller Implementation
// =============================================================================

#include "devices/plic.hpp"

#include <bit>
#include <cstdint>

namespace prism {
namespace {

bool test_irq_bit(const std::array<uint32_t, Plic::kNumWords>& words, uint32_t irq) noexcept {
    return (words[irq / 32U] & (uint32_t{1} << (irq % 32U))) != 0U;
}

void set_irq_bit(std::array<uint32_t, Plic::kNumWords>& words, uint32_t irq,
                 bool asserted) noexcept {
    const uint32_t word_idx = irq / 32U;
    const uint32_t bit_mask = uint32_t{1} << (irq % 32U);
    if (asserted) {
        words[word_idx] |= bit_mask;
    } else {
        words[word_idx] &= ~bit_mask;
    }
}

}  // namespace

void Plic::set_irq(uint32_t irq, bool level) noexcept {
    if (irq == 0U || irq >= kMaxIrqs) {
        return;
    }

    set_irq_bit(level_words_, irq, level);
    if (level) {
        // Only latch pending when the gateway is not already waiting for `COMPLETE`.
        if (!test_irq_bit(claimed_words_, irq)) {
            set_irq_bit(pending_words_, irq, true);
        }
    } else {
        set_irq_bit(pending_words_, irq, false);
    }

    update_context_outputs();
}

uint32_t Plic::highest_pending_irq(uint32_t ctx) const noexcept {
    uint32_t best_irq = 0U;
    uint32_t best_prio = thresholds_[ctx];

    for (uint32_t w = 0U; w < kNumWords; ++w) {
        uint32_t active = pending_words_[w] & enable_words_[ctx][w] & ~claimed_words_[w];
        while (active != 0U) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(active));
            const uint32_t irq = w * 32U + bit;
            const uint32_t prio = priorities_[irq];
            // Strict `>` starts above `thresholds_[ctx]` and breaks ties by lowest IRQ ID.
            if (prio > best_prio) {
                best_prio = prio;
                best_irq = irq;
            }
            active &= (active - 1U);
        }
    }

    return best_irq;
}

uint32_t Plic::claim_irq(uint32_t ctx) noexcept {
    const uint32_t best_irq = highest_pending_irq(ctx);
    if (best_irq != 0U) {
        set_irq_bit(pending_words_, best_irq, false);
        set_irq_bit(claimed_words_, best_irq, true);
        update_context_outputs();
    }

    return best_irq;
}

void Plic::complete_irq(uint32_t ctx, uint32_t irq) noexcept {
    if (irq == 0U || irq >= kMaxIrqs) {
        return;
    }

    // RISC-V PLIC Spec §8: ignore completion if `irq` is not enabled for `ctx`.
    if (!test_irq_bit(enable_words_[ctx], irq)) {
        return;
    }

    set_irq_bit(claimed_words_, irq, false);
    if (test_irq_bit(level_words_, irq)) {
        // Level-triggered source remains asserted: re-latch pending immediately.
        set_irq_bit(pending_words_, irq, true);
    }

    update_context_outputs();
}

void Plic::update_context_outputs() noexcept {
    for (uint32_t ctx = 0U; ctx < kNumContexts; ++ctx) {
        context_pending_[ctx] = highest_pending_irq(ctx) != 0U;
    }
}

uint64_t Plic::read(uint64_t offset, uint8_t size) {
    if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
        return 0ULL;
    }

    // Priority array: `0x000000..0x000FFC` (1024 x 4-byte entries).
    if (offset < kPriorityBase + static_cast<uint64_t>(kMaxIrqs) * 4ULL) {
        const uint32_t irq = static_cast<uint32_t>((offset - kPriorityBase) / 4ULL);
        return (irq == 0U) ? 0ULL : static_cast<uint64_t>(priorities_[irq]);
    }

    // Pending bits: `0x001000..0x00107C` (32 x 4-byte words).
    if (offset >= kPendingBase && offset < kPendingBase + static_cast<uint64_t>(kNumWords) * 4ULL) {
        const uint32_t word_idx = static_cast<uint32_t>((offset - kPendingBase) / 4ULL);
        return static_cast<uint64_t>(pending_words_[word_idx]);
    }

    // Per-context enable bits: `0x002000 + ctx * 0x80`.
    const uint64_t enable_end = kEnableBase + static_cast<uint64_t>(kNumContexts) * kEnableStride;
    if (offset >= kEnableBase && offset < enable_end) {
        const uint64_t rel = offset - kEnableBase;
        const uint32_t ctx = static_cast<uint32_t>(rel / kEnableStride);
        const uint32_t word_idx = static_cast<uint32_t>((rel % kEnableStride) / 4ULL);
        return static_cast<uint64_t>(enable_words_[ctx][word_idx]);
    }

    // Per-context threshold (`+0x000`) and claim (`+0x004`): `0x200000 + ctx * 0x1000`.
    const uint64_t context_end =
        kContextBase + static_cast<uint64_t>(kNumContexts) * kContextStride;
    if (offset >= kContextBase && offset < context_end) {
        const uint64_t rel = offset - kContextBase;
        const uint32_t ctx = static_cast<uint32_t>(rel / kContextStride);
        const uint64_t ctx_off = rel % kContextStride;
        if (ctx_off == 0x0ULL) {
            return static_cast<uint64_t>(thresholds_[ctx]);
        }
        if (ctx_off == 0x4ULL) {
            return static_cast<uint64_t>(claim_irq(ctx));
        }
    }

    return 0ULL;
}

void Plic::write(uint64_t offset, uint8_t size, uint64_t value) {
    if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
        return;
    }

    const uint32_t val32 = static_cast<uint32_t>(value);

    // Priority array: IRQ 0 is hardwired to 0.
    if (offset < kPriorityBase + static_cast<uint64_t>(kMaxIrqs) * 4ULL) {
        const uint32_t irq = static_cast<uint32_t>((offset - kPriorityBase) / 4ULL);
        if (irq != 0U) {
            priorities_[irq] = val32;
            update_context_outputs();
        }
        return;
    }

    // Pending array (`0x001000..0x00107C`) is read-only.
    if (offset >= kPendingBase && offset < kPendingBase + static_cast<uint64_t>(kNumWords) * 4ULL) {
        return;
    }

    // Per-context enable bits: `0x002000 + ctx * 0x80`.
    const uint64_t enable_end = kEnableBase + static_cast<uint64_t>(kNumContexts) * kEnableStride;
    if (offset >= kEnableBase && offset < enable_end) {
        const uint64_t rel = offset - kEnableBase;
        const uint32_t ctx = static_cast<uint32_t>(rel / kEnableStride);
        const uint32_t word_idx = static_cast<uint32_t>((rel % kEnableStride) / 4ULL);
        enable_words_[ctx][word_idx] = (word_idx == 0U) ? (val32 & ~uint32_t{1}) : val32;
        update_context_outputs();
        return;
    }

    // Per-context threshold (`+0x000`) and complete (`+0x004`): `0x200000 + ctx * 0x1000`.
    const uint64_t context_end =
        kContextBase + static_cast<uint64_t>(kNumContexts) * kContextStride;
    if (offset >= kContextBase && offset < context_end) {
        const uint64_t rel = offset - kContextBase;
        const uint32_t ctx = static_cast<uint32_t>(rel / kContextStride);
        const uint64_t ctx_off = rel % kContextStride;
        if (ctx_off == 0x0ULL) {
            thresholds_[ctx] = val32;
            update_context_outputs();
            return;
        }
        if (ctx_off == 0x4ULL) {
            complete_irq(ctx, val32);
        }
    }
}

}  // namespace prism
