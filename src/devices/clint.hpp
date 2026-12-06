#pragma once

// =============================================================================
// devices/clint.hpp — Core Local Interruptor (CLINT) for Timer & Software IRQs
// =============================================================================
//
// Models the QEMU `virt` / SiFive-compatible CLINT peripheral mapped at
// `0x0200_0000` (size `0x10000`, 64 KiB) for hart 0:
//   - `+0x0000` (`msip[0]`, 32-bit): bit 0 drives Machine Software Interrupt
//     Pending (`MSIP`); upper bits are hardwired 0.
//   - `+0x4000` (`mtimecmp[0]`, 64-bit): Machine Timer Compare register. Defaults
//     to `UINT64_MAX` on reset so `MTIP` never fires spuriously at boot.
//   - `+0xBFF8` (`mtime`, 64-bit): free-running real-time counter shared with
//     `CsrBank` (`time` CSR under `Zicntr` and `stimecmp` under `Sstc`).
//
// ARCHITECTURAL INVARIANTS:
// 1. Both 8-byte (`ld`/`sd`) and split 4-byte (`lw`/`sw` lo/hi) accesses are
//    supported cleanly on `mtimecmp[0]` (`+0x4000`/`+0x4004`) and `mtime`
//    (`+0xBFF8`/`+0xBFFC`) using little-endian sub-register windowing.
// 2. `mtip_pending()` follows RISC-V Privileged Spec §3.2.1: `mtime >= mtimecmp`
//    (unsigned 64-bit comparison).
// =============================================================================

#include <cstdint>
#include <limits>

#include "devices/device.hpp"

namespace prism {

// QEMU `virt` Core Local Interruptor driving `MSIP` and `MTIP` for hart 0.
class Clint final : public Device {
  public:
    static constexpr uint64_t kBaseAddr = 0x0200'0000ULL;
    static constexpr uint64_t kSize = 0x10000ULL;

    static constexpr uint64_t kMsipOffset = 0x0000ULL;
    static constexpr uint64_t kMtimecmpOffset = 0x4000ULL;
    static constexpr uint64_t kMtimeOffset = 0xBFF8ULL;

    Clint() = default;

    // Advances the shared `mtime` counter by `ticks` cycles.
    void AdvanceTicks(uint64_t ticks) noexcept;

    uint64_t Mtime() const noexcept { return mtime_; }
    uint64_t Mtimecmp() const noexcept { return mtimecmp_; }
    bool MtipPending() const noexcept { return mtime_ >= mtimecmp_; }
    bool MsipPending() const noexcept { return (msip_ & 1U) != 0U; }

    uint64_t Read(uint64_t offset, uint8_t size) override;
    void Write(uint64_t offset, uint8_t size, uint64_t value) override;

  private:
    uint32_t msip_ = 0U;
    uint64_t mtimecmp_ = std::numeric_limits<uint64_t>::max();
    uint64_t mtime_ = 0ULL;
};

}  // namespace prism
