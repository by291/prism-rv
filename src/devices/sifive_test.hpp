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
#include "devices/virt_map.hpp"

namespace prism {

// QEMU `virt`-compatible SiFive Test Finisher (`0x0010_0000`, 4 KiB).
class SifiveTest final : public Device {
 public:
  static constexpr uint64_t kBaseAddr = virt_map::kSifiveTestBase;
  static constexpr uint64_t kSize = virt_map::kSifiveTestSize;

  static constexpr uint32_t kFinisherFail = virt_map::kSifiveFinisherFail;
  static constexpr uint32_t kFinisherPass = virt_map::kSifiveFinisherPass;
  static constexpr uint32_t kFinisherReset = virt_map::kSifiveFinisherReset;

  using PoweroffCallback = std::function<void(int exit_code)>;

  explicit SifiveTest(PoweroffCallback on_poweroff = {});

  uint64_t Read(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  PoweroffCallback on_poweroff_;  // Notifies `Machine` to halt with the decoded exit code.
};

}  // namespace prism
