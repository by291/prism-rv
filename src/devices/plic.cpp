// =============================================================================
// devices/plic.cpp — Multi-Hart RISC-V PLIC Implementation
// =============================================================================

#include "devices/plic.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <utility>

namespace prism {
namespace {

bool TestIrqBit(const std::array<uint32_t, Plic::kNumWords>& words, uint32_t irq) noexcept {
  return (words[irq / 32U] & (uint32_t{1} << (irq % 32U))) != 0U;
}

void SetIrqBit(std::array<uint32_t, Plic::kNumWords>& words, uint32_t irq, bool asserted) noexcept {
  const uint32_t word_idx = irq / 32U;
  const uint32_t bit_mask = uint32_t{1} << (irq % 32U);
  if (asserted) {
    words[word_idx] |= bit_mask;
  } else {
    words[word_idx] &= ~bit_mask;
  }
}

}  // namespace

Plic::Plic(uint32_t num_harts, std::function<void()> on_irq_wake, uint32_t num_sources)
    : num_harts_(std::clamp<uint32_t>(num_harts, 1U, kMaxHarts)),
      num_contexts_(num_harts_ * 2U),
      num_sources_(std::clamp<uint32_t>(num_sources, 1U, kMaxIrqs - 1U)),
      active_words_((num_sources_ + 32U) / 32U),
      on_irq_wake_(std::move(on_irq_wake)) {
  // Mask off bits above `num_sources_` in the final 32-bit enable word so
  // unimplemented IRQ IDs stay hardwired to 0.
  const uint32_t valid_bits = (num_sources_ % 32U) + 1U;
  last_word_mask_ = (valid_bits == 32U) ? ~uint32_t{0} : ((uint32_t{1} << valid_bits) - 1U);

  for (uint32_t ctx = 0U; ctx < kMaxContexts; ++ctx) {
    context_pending_[ctx].store(false, std::memory_order_relaxed);
  }
}

void Plic::SetIrqWakeCallback(std::function<void()> cb) {
  std::lock_guard<std::mutex> lock(mu_);
  on_irq_wake_ = std::move(cb);
}

void Plic::SetIrq(uint32_t irq, bool level) {
  if (irq == 0U || irq > num_sources_) {
    return;
  }

  std::function<void()> wake_cb;
  bool should_wake = false;

  {
    std::lock_guard<std::mutex> lock(mu_);

    SetIrqBit(level_words_, irq, level);
    if (level) {
      // Only latch pending when the gateway is not already waiting for `COMPLETE`.
      if (!TestIrqBit(claimed_words_, irq)) {
        SetIrqBit(pending_words_, irq, true);
      }
    } else {
      SetIrqBit(pending_words_, irq, false);
    }

    if (UpdateContextOutputsLocked() && on_irq_wake_) {
      wake_cb = on_irq_wake_;
      should_wake = true;
    }
  }

  if (should_wake) {
    wake_cb();
  }
}

uint32_t Plic::HighestPendingIrqLocked(uint32_t ctx) const noexcept {
  uint32_t best_irq = 0U;
  uint32_t best_prio = thresholds_[ctx];

  for (uint32_t w = 0U; w < active_words_; ++w) {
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

uint32_t Plic::ClaimIrqLocked(uint32_t ctx) noexcept {
  const uint32_t best_irq = HighestPendingIrqLocked(ctx);
  if (best_irq != 0U) {
    SetIrqBit(pending_words_, best_irq, false);
    SetIrqBit(claimed_words_, best_irq, true);
    (void)UpdateContextOutputsLocked();
  }

  return best_irq;
}

bool Plic::CompleteIrqLocked(uint32_t ctx, uint32_t irq) noexcept {
  if (irq == 0U || irq > num_sources_) {
    return false;
  }

  // RISC-V PLIC Spec §8: ignore completion if `irq` is not enabled for `ctx`.
  if (!TestIrqBit(enable_words_[ctx], irq)) {
    return false;
  }

  SetIrqBit(claimed_words_, irq, false);
  if (TestIrqBit(level_words_, irq)) {
    // Level-triggered source remains asserted: re-latch pending immediately.
    SetIrqBit(pending_words_, irq, true);
  }

  return UpdateContextOutputsLocked();
}

bool Plic::UpdateContextOutputsLocked() noexcept {
  bool any_rose = false;
  for (uint32_t ctx = 0U; ctx < num_contexts_; ++ctx) {
    const bool prev = context_pending_[ctx].load(std::memory_order_relaxed);
    const bool next = HighestPendingIrqLocked(ctx) != 0U;
    context_pending_[ctx].store(next, std::memory_order_release);
    if (!prev && next) {
      any_rose = true;
    }
  }
  return any_rose;
}

uint64_t Plic::Read(uint64_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/true);
}

uint64_t Plic::Peek(uint64_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/false);
}

uint64_t Plic::ReadImpl(uint64_t offset, uint8_t size, bool side_effects) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  // Priority array: `0x000000` + `irq * 4` (`1..num_sources_`; IRQ 0 is hardwired 0).
  if (offset < kPriorityBase + static_cast<uint64_t>(num_sources_ + 1U) * 4ULL) {
    const uint32_t irq = static_cast<uint32_t>((offset - kPriorityBase) / 4ULL);
    return (irq == 0U) ? 0ULL : static_cast<uint64_t>(priorities_[irq]);
  }

  // Pending bits: `0x001000` + `word * 4` (`active_words_` x 4-byte words).
  if (offset >= kPendingBase &&
      offset < kPendingBase + static_cast<uint64_t>(active_words_) * 4ULL) {
    const uint32_t word_idx = static_cast<uint32_t>((offset - kPendingBase) / 4ULL);
    return static_cast<uint64_t>(pending_words_[word_idx]);
  }

  // Per-context enable bits: `0x002000 + ctx * 0x80`.
  const uint64_t enable_end = kEnableBase + static_cast<uint64_t>(num_contexts_) * kEnableStride;
  if (offset >= kEnableBase && offset < enable_end) {
    const uint64_t rel = offset - kEnableBase;
    const uint32_t ctx = static_cast<uint32_t>(rel / kEnableStride);
    const uint32_t word_idx = static_cast<uint32_t>((rel % kEnableStride) / 4ULL);
    if (word_idx < active_words_) {
      return static_cast<uint64_t>(enable_words_[ctx][word_idx]);
    }
    return 0ULL;
  }

  // Per-context threshold (`+0x000`) and claim (`+0x004`): `0x200000 + ctx * 0x1000`.
  const uint64_t context_end = kContextBase + static_cast<uint64_t>(num_contexts_) * kContextStride;
  if (offset >= kContextBase && offset < context_end) {
    const uint64_t rel = offset - kContextBase;
    const uint32_t ctx = static_cast<uint32_t>(rel / kContextStride);
    const uint64_t ctx_off = rel % kContextStride;
    if (ctx_off == 0x0ULL) {
      return static_cast<uint64_t>(thresholds_[ctx]);
    }
    if (ctx_off == 0x4ULL) {
      // Debugger peeks observe the highest pending IRQ without clearing pending or claiming it.
      const uint32_t irq = side_effects ? ClaimIrqLocked(ctx) : HighestPendingIrqLocked(ctx);
      return static_cast<uint64_t>(irq);
    }
  }

  return 0ULL;
}

void Plic::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return;
  }

  const uint32_t val32 = static_cast<uint32_t>(value);
  std::function<void()> wake_cb;
  bool should_wake = false;

  {
    std::lock_guard<std::mutex> lock(mu_);

    // Priority array: IRQ 0 is hardwired to 0; out-of-range sources are ignored.
    if (offset < kPriorityBase + static_cast<uint64_t>(num_sources_ + 1U) * 4ULL) {
      const uint32_t irq = static_cast<uint32_t>((offset - kPriorityBase) / 4ULL);
      if (irq != 0U) {
        priorities_[irq] = val32;
        if (UpdateContextOutputsLocked() && on_irq_wake_) {
          wake_cb = on_irq_wake_;
          should_wake = true;
        }
      }
    } else if (offset >= kPendingBase &&
               offset < kPendingBase + static_cast<uint64_t>(active_words_) * 4ULL) {
      // Pending array (`0x001000` + `active_words_ * 4`) is read-only.
    } else {
      // Per-context enable bits: `0x002000 + ctx * 0x80`.
      const uint64_t enable_end =
          kEnableBase + static_cast<uint64_t>(num_contexts_) * kEnableStride;
      if (offset >= kEnableBase && offset < enable_end) {
        const uint64_t rel = offset - kEnableBase;
        const uint32_t ctx = static_cast<uint32_t>(rel / kEnableStride);
        const uint32_t word_idx = static_cast<uint32_t>((rel % kEnableStride) / 4ULL);
        if (word_idx < active_words_) {
          uint32_t masked = (word_idx == 0U) ? (val32 & ~uint32_t{1}) : val32;
          if (word_idx == active_words_ - 1U) {
            masked &= last_word_mask_;
          }
          enable_words_[ctx][word_idx] = masked;
          if (UpdateContextOutputsLocked() && on_irq_wake_) {
            wake_cb = on_irq_wake_;
            should_wake = true;
          }
        }
      } else {
        // Per-context threshold (`+0x000`) and complete (`+0x004`): `0x200000 + ctx * 0x1000`.
        const uint64_t context_end =
            kContextBase + static_cast<uint64_t>(num_contexts_) * kContextStride;
        if (offset >= kContextBase && offset < context_end) {
          const uint64_t rel = offset - kContextBase;
          const uint32_t ctx = static_cast<uint32_t>(rel / kContextStride);
          const uint64_t ctx_off = rel % kContextStride;
          if (ctx_off == 0x0ULL) {
            thresholds_[ctx] = val32;
            if (UpdateContextOutputsLocked() && on_irq_wake_) {
              wake_cb = on_irq_wake_;
              should_wake = true;
            }
          } else if (ctx_off == 0x4ULL) {
            if (CompleteIrqLocked(ctx, val32) && on_irq_wake_) {
              wake_cb = on_irq_wake_;
              should_wake = true;
            }
          }
        }
      }
    }
  }

  if (should_wake) {
    wake_cb();
  }
}

void Plic::Reset() {
  std::lock_guard<std::mutex> lock(mu_);

  priorities_.fill(0U);
  level_words_.fill(0U);
  pending_words_.fill(0U);
  claimed_words_.fill(0U);
  for (auto& ctx_enable : enable_words_) {
    ctx_enable.fill(0U);
  }
  thresholds_.fill(0U);

  for (uint32_t ctx = 0U; ctx < kMaxContexts; ++ctx) {
    context_pending_[ctx].store(false, std::memory_order_release);
  }
}

}  // namespace prism
