#pragma once

// =============================================================================
// devices/clint.hpp — Multi-Hart Core Local Interruptor (CLINT)
// =============================================================================
//
// Models the QEMU `virt` / SiFive-compatible CLINT peripheral mapped at
// `0x0200_0000` (size `0x10000`, 64 KiB) for up to `kMaxHarts = 8` harts:
//   - `+0x0000 + 4 * h` (`msip[h]`, 32-bit): bit 0 drives Machine Software
//     Interrupt Pending (`MSIP`) for hart `h`; upper bits are hardwired 0.
//   - `+0x4000 + 8 * h` (`mtimecmp[h]`, 64-bit): Machine Timer Compare register
//     for hart `h`. Defaults to `UINT64_MAX` on reset so `MTIP` never fires
//     spuriously at boot.
//   - `+0xBFF8` (`mtime`, 64-bit): shared free-running real-time counter exposed
//     to every hart's `CsrBank` (`time` under `Zicntr`, `stimecmp` under `Sstc`).
//
// ARCHITECTURAL & CONCURRENCY INVARIANTS:
// 1. Both 8-byte (`ld`/`sd`) and split 4-byte (`lw`/`sw` lo/hi) accesses are
//    supported cleanly on `mtimecmp[h]` and `mtime` via little-endian slicing.
// 2. MMIO `Read`/`Write` serialize multi-byte updates under `mu_`, while hot
//    polling getters (`Mtime`, `Mtimecmp`, `MtipPending`, `MsipPending`) use
//    lock-free atomic loads.
// 3. Writing `1` to `msip[h]` invokes `on_ipi_wake_(h)` OUTSIDE `mu_` so target
//    harts sleeping in `WFI` wake immediately without lock inversion.
// 4. Wall-clock mode keeps `wall_clock_epoch_ns_` immutable once configured and
//    rebases guest `mtime` on `Reset()` via a single atomic `mtime_` store
//    (`0ULL - WallClockTicks()`), preventing data races and torn reads.
// =============================================================================

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>

#include "devices/device.hpp"
#include "devices/virt_map.hpp"

namespace prism {

// QEMU `virt` multi-hart Core Local Interruptor driving `MSIP` and `MTIP`.
class Clint final : public Device {
 public:
  static constexpr uint64_t kBaseAddr = virt_map::kClintBase;
  static constexpr uint64_t kSize = virt_map::kClintSize;
  static constexpr uint32_t kMaxHarts = virt_map::kMaxHarts;

  static constexpr uint64_t kMsipOffset = 0x0000ULL;
  static constexpr uint64_t kMtimecmpOffset = 0x4000ULL;
  static constexpr uint64_t kMtimeOffset = 0xBFF8ULL;

  explicit Clint(uint32_t num_harts = 1U, std::function<void(uint32_t hart_id)> on_ipi_wake = {});

  // Installs or replaces the callback invoked when `msip[h]` is asserted (`1`).
  void SetIpiWakeCallback(std::function<void(uint32_t hart_id)> cb);

  // Switches `mtime` from instruction-driven ticks to a host monotonic wall
  // clock running at `freq_hz` (matching DTB `timebase-frequency = 10 MHz` so
  // Linux `HZ`, `udelay`, and RCU grace periods see accurate wall time).
  // Must be called during machine setup before worker threads start.
  void EnableWallClock(uint64_t freq_hz = virt_map::kTimebaseHz) noexcept;
  bool WallClockEnabled() const noexcept {
    return wall_clock_enabled_.load(std::memory_order_acquire);
  }
  uint64_t WallClockHz() const noexcept { return wall_clock_hz_.load(std::memory_order_acquire); }

  // Atomically advances the shared `mtime` counter by `ticks` (no-op in wall-clock mode).
  void AdvanceTicks(uint64_t ticks) noexcept;

  // Atomically advances `mtime` to at least `target_mtime` (no-op in wall-clock mode).
  void AdvanceTo(uint64_t target_mtime) noexcept;

  uint32_t NumHarts() const noexcept { return num_harts_; }

  uint64_t Mtime() const noexcept;

  uint64_t Mtimecmp(uint32_t hart_id = 0U) const noexcept {
    if (hart_id >= num_harts_) {
      return std::numeric_limits<uint64_t>::max();
    }
    return mtimecmp_[hart_id].load(std::memory_order_acquire);
  }

  bool MtipPending(uint32_t hart_id = 0U) const noexcept { return Mtime() >= Mtimecmp(hart_id); }

  bool MsipPending(uint32_t hart_id = 0U) const noexcept {
    if (hart_id >= num_harts_) {
      return false;
    }
    return (msip_[hart_id].load(std::memory_order_acquire) & 1U) != 0U;
  }

  uint64_t Read(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  uint32_t num_harts_ = 1U;
  mutable std::mutex mu_;
  std::function<void(uint32_t hart_id)> on_ipi_wake_;
  std::array<std::atomic<uint32_t>, kMaxHarts> msip_{};
  std::array<std::atomic<uint64_t>, kMaxHarts> mtimecmp_{};
  std::atomic<uint64_t> mtime_{0ULL};

  // Wall-clock configuration is published atomically and `wall_clock_epoch_ns_`
  // remains immutable once enabled; `Reset()` rebases via `mtime_` alone.
  std::atomic<bool> wall_clock_enabled_{false};
  std::atomic<uint64_t> wall_clock_hz_{0ULL};
  std::atomic<int64_t> wall_clock_epoch_ns_{0LL};

  uint64_t WallClockTicks() const noexcept;
};

}  // namespace prism
