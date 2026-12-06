#pragma once

// =============================================================================
// devices/sifive_test.hpp — QEMU `virt` SiFive Test Finisher / Poweroff MMIO
// =============================================================================
//
// Implements the QEMU `virt` platform `sifive_test` MMIO finisher mapped at
// `0x0010_0000` (4 KiB):
//   - Reading any offset returns `0`.
//   - Writing to offset `0` triggers clean emulator shutdown or reset:
//       * `0x5555` (`kFinisherPass`)              -> exit code `0`
//       * `0x7777` (`kFinisherReset`)             -> exit code `0`
//       * `(code << 16) | 0x3333` (`kFinisherFail`) -> exit code `code` (or `1` if 0)
//
// Providing `sifive_test` allows identical freestanding RISC-V kernels and
// benchmarks (and future Linux `poweroff`) to exit cleanly under both
// `prism-rv` and `qemu-system-riscv64 -machine virt` with zero special flags.
// =============================================================================

#include <cstdint>
#include <functional>

#include "devices/device.hpp"

namespace prism {

// QEMU `virt`-compatible SiFive Test Finisher (`0x0010_0000`, 4 KiB).
class SifiveTest final : public Device {
  public:
    static constexpr uint64_t kBaseAddr = 0x0010'0000ULL;  // QEMU `virt` test finisher base.
    static constexpr uint64_t kSize = 0x1000ULL;           // 4 KiB MMIO aperture.

    static constexpr uint32_t kFinisherFail = 0x3333U;     // Low 16 bits: fail with `value >> 16`.
    static constexpr uint32_t kFinisherPass = 0x5555U;     // Poweroff / pass with exit code 0.
    static constexpr uint32_t kFinisherReset = 0x7777U;    // Reset / shutdown with exit code 0.

    using PoweroffCallback = std::function<void(int exit_code)>;

    explicit SifiveTest(PoweroffCallback on_poweroff = {});

    uint64_t Read(uint64_t offset, uint8_t size) override;
    void Write(uint64_t offset, uint8_t size, uint64_t value) override;

  private:
    PoweroffCallback on_poweroff_;  // Notifies `Machine` to halt with the decoded exit code.
};

}  // namespace prism
