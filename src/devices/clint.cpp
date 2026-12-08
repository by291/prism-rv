// =============================================================================
// devices/clint.cpp — Multi-Hart Core Local Interruptor (CLINT) Implementation
// =============================================================================

#include "devices/clint.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

#include "core/types.hpp"

namespace prism {
namespace {

// Reads up to `size` little-endian bytes from an arbitrary-width backing register
// spanning `[0, reg_bytes)`.
uint64_t ReadRegSlice(uint64_t reg, uint64_t reg_offset, uint8_t size,
                      uint64_t reg_bytes) noexcept {
  if (reg_offset >= reg_bytes) {
    return 0ULL;
  }

  const uint8_t avail = static_cast<uint8_t>(std::min<uint64_t>(size, reg_bytes - reg_offset));
  const uint64_t shift = reg_offset * 8ULL;
  return (reg >> shift) & WidthMask(avail);
}

// Updates up to `size` little-endian bytes inside a backing register spanning
// `[0, reg_bytes)` without disturbing neighboring byte lanes.
void WriteRegSlice(uint64_t& reg, uint64_t reg_offset, uint8_t size, uint64_t value,
                   uint64_t reg_bytes) noexcept {
  if (reg_offset >= reg_bytes) {
    return;
  }

  const uint8_t avail = static_cast<uint8_t>(std::min<uint64_t>(size, reg_bytes - reg_offset));
  const uint64_t shift = reg_offset * 8ULL;
  const uint64_t mask = WidthMask(avail) << shift;
  reg = (reg & ~mask) | ((value << shift) & mask);
}

}  // namespace

Clint::Clint(uint32_t num_harts, std::function<void(uint32_t hart_id)> on_ipi_wake)
    : num_harts_(std::clamp<uint32_t>(num_harts, 1U, kMaxHarts)),
      on_ipi_wake_(std::move(on_ipi_wake)) {
  for (uint32_t h = 0U; h < kMaxHarts; ++h) {
    msip_[h].store(0U, std::memory_order_relaxed);
    mtimecmp_[h].store(std::numeric_limits<uint64_t>::max(), std::memory_order_relaxed);
  }
}

void Clint::SetIpiWakeCallback(std::function<void(uint32_t hart_id)> cb) {
  std::lock_guard<std::mutex> lock(mu_);
  on_ipi_wake_ = std::move(cb);
}

void Clint::EnableWallClock(uint64_t freq_hz) noexcept {
  std::lock_guard<std::mutex> lock(mu_);

  const uint64_t hz = (freq_hz > 0ULL) ? freq_hz : 10'000'000ULL;
  const int64_t epoch_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();

  wall_clock_hz_.store(hz, std::memory_order_release);
  wall_clock_epoch_ns_.store(epoch_ns, std::memory_order_release);
  mtime_.store(0ULL, std::memory_order_release);
  // Publish `wall_clock_enabled_` last so acquire readers observing `true`
  // see initialized `wall_clock_hz_`, `wall_clock_epoch_ns_`, and `mtime_`.
  wall_clock_enabled_.store(true, std::memory_order_release);
}

uint64_t Clint::WallClockTicks() const noexcept {
  constexpr uint64_t kNsPerSec = 1'000'000'000ULL;
  const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count();
  const int64_t epoch_ns = wall_clock_epoch_ns_.load(std::memory_order_acquire);
  const uint64_t ns = (now_ns > epoch_ns)
                          ? (static_cast<uint64_t>(now_ns) - static_cast<uint64_t>(epoch_ns))
                          : 0ULL;
  const uint64_t hz = wall_clock_hz_.load(std::memory_order_acquire);

  // Compute `(ns * hz) / 1e9` in portable standard C++20 64-bit arithmetic
  // without `__int128`: both `rem_ns` and `hz_mod` are `< 1e9`, so
  // `rem_ns * hz_mod < 1e18 < UINT64_MAX` for every possible `hz`.
  const uint64_t secs = ns / kNsPerSec;
  const uint64_t rem_ns = ns % kNsPerSec;
  const uint64_t hz_div = hz / kNsPerSec;
  const uint64_t hz_mod = hz % kNsPerSec;
  return secs * hz + rem_ns * hz_div + (rem_ns * hz_mod) / kNsPerSec;
}

uint64_t Clint::Mtime() const noexcept {
  if (!wall_clock_enabled_.load(std::memory_order_acquire)) {
    return mtime_.load(std::memory_order_acquire);
  }

  const uint64_t base = mtime_.load(std::memory_order_acquire);
  return base + WallClockTicks();
}

void Clint::AdvanceTicks(uint64_t ticks) noexcept {
  if (wall_clock_enabled_.load(std::memory_order_acquire) || ticks == 0ULL) {
    return;
  }
  mtime_.fetch_add(ticks, std::memory_order_acq_rel);
}

void Clint::AdvanceTo(uint64_t target_mtime) noexcept {
  if (wall_clock_enabled_.load(std::memory_order_acquire)) {
    return;
  }
  uint64_t cur = mtime_.load(std::memory_order_acquire);
  while (cur < target_mtime) {
    if (mtime_.compare_exchange_weak(cur, target_mtime, std::memory_order_acq_rel,
                                     std::memory_order_acquire)) {
      return;
    }
  }
}

uint64_t Clint::Read(uint64_t offset, uint8_t size) {
  if (!IsValidAccessSize(size) || offset >= kSize) {
    return 0ULL;
  }

  const uint64_t msip_end = kMsipOffset + static_cast<uint64_t>(num_harts_) * 4ULL;
  if (offset >= kMsipOffset && offset < msip_end) {
    const uint64_t rel = offset - kMsipOffset;
    const uint32_t hart = static_cast<uint32_t>(rel / 4ULL);
    const uint64_t val = static_cast<uint64_t>(msip_[hart].load(std::memory_order_acquire));
    return ReadRegSlice(val, rel % 4ULL, size, 4ULL);
  }

  const uint64_t mtimecmp_end = kMtimecmpOffset + static_cast<uint64_t>(num_harts_) * 8ULL;
  if (offset >= kMtimecmpOffset && offset < mtimecmp_end) {
    const uint64_t rel = offset - kMtimecmpOffset;
    const uint32_t hart = static_cast<uint32_t>(rel / 8ULL);
    const uint64_t val = mtimecmp_[hart].load(std::memory_order_acquire);
    return ReadRegSlice(val, rel % 8ULL, size, 8ULL);
  }

  if (offset >= kMtimeOffset && offset < kMtimeOffset + 8ULL) {
    const uint64_t val = Mtime();
    return ReadRegSlice(val, offset - kMtimeOffset, size, 8ULL);
  }

  return 0ULL;
}

void Clint::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (!IsValidAccessSize(size) || offset >= kSize) {
    return;
  }

  std::function<void(uint32_t)> wake_cb;
  uint32_t wake_hart = 0U;
  bool should_wake = false;

  {
    std::lock_guard<std::mutex> lock(mu_);

    const uint64_t msip_end = kMsipOffset + static_cast<uint64_t>(num_harts_) * 4ULL;
    if (offset >= kMsipOffset && offset < msip_end) {
      const uint64_t rel = offset - kMsipOffset;
      const uint32_t hart = static_cast<uint32_t>(rel / 4ULL);
      uint64_t reg = static_cast<uint64_t>(msip_[hart].load(std::memory_order_relaxed));
      WriteRegSlice(reg, rel % 4ULL, size, value, 4ULL);

      // Only bit 0 of `msip[h]` is implemented; upper 31 bits are RAZ/WI.
      const uint32_t next_msip = static_cast<uint32_t>(reg & 1ULL);
      msip_[hart].store(next_msip, std::memory_order_release);
      if (next_msip != 0U && on_ipi_wake_) {
        wake_cb = on_ipi_wake_;
        wake_hart = hart;
        should_wake = true;
      }
    } else {
      const uint64_t mtimecmp_end = kMtimecmpOffset + static_cast<uint64_t>(num_harts_) * 8ULL;
      if (offset >= kMtimecmpOffset && offset < mtimecmp_end) {
        const uint64_t rel = offset - kMtimecmpOffset;
        const uint32_t hart = static_cast<uint32_t>(rel / 8ULL);
        uint64_t reg = mtimecmp_[hart].load(std::memory_order_relaxed);
        WriteRegSlice(reg, rel % 8ULL, size, value, 8ULL);
        mtimecmp_[hart].store(reg, std::memory_order_release);
      } else if (offset >= kMtimeOffset && offset < kMtimeOffset + 8ULL) {
        if (wall_clock_enabled_.load(std::memory_order_acquire)) {
          // Adjust the modular offset (`mtime_`) relative to the current wall
          // ticks so subsequent `Mtime()` reads continue monotonically from `reg`.
          const uint64_t wall_ticks = WallClockTicks();
          uint64_t reg = mtime_.load(std::memory_order_acquire) + wall_ticks;
          WriteRegSlice(reg, offset - kMtimeOffset, size, value, 8ULL);
          mtime_.store(reg - wall_ticks, std::memory_order_release);
        } else {
          uint64_t reg = mtime_.load(std::memory_order_relaxed);
          WriteRegSlice(reg, offset - kMtimeOffset, size, value, 8ULL);
          mtime_.store(reg, std::memory_order_release);
        }
      }
    }
  }

  // Invoke wake callback strictly outside `mu_` to avoid lock-order inversion.
  if (should_wake) {
    wake_cb(wake_hart);
  }
}

void Clint::Reset() {
  std::lock_guard<std::mutex> lock(mu_);

  for (uint32_t h = 0U; h < kMaxHarts; ++h) {
    msip_[h].store(0U, std::memory_order_release);
    mtimecmp_[h].store(std::numeric_limits<uint64_t>::max(), std::memory_order_release);
  }

  if (wall_clock_enabled_.load(std::memory_order_acquire)) {
    // Rebase guest `mtime` via a single atomic `mtime_` store (`0ULL - WallClockTicks()`)
    // without mutating `wall_clock_epoch_ns_`. Concurrent lock-free `Mtime()` readers
    // stay completely race-free and observe monotonic non-negative post-reset ticks.
    mtime_.store(0ULL - WallClockTicks(), std::memory_order_release);
  } else {
    mtime_.store(0ULL, std::memory_order_release);
  }
}

}  // namespace prism
