// =============================================================================
// devices/sifive_test.cpp — QEMU `virt` SiFive Test Finisher Implementation
// =============================================================================

#include "devices/sifive_test.hpp"

#include <utility>

namespace prism {

SifiveTest::SifiveTest(PoweroffCallback on_poweroff, ResetCallback on_reset)
    : on_poweroff_(std::move(on_poweroff)), on_reset_(std::move(on_reset)) {}

uint64_t SifiveTest::Read(uint64_t /*offset*/, uint8_t /*size*/) {
  return 0ULL;
}

void SifiveTest::Write(uint64_t offset, uint8_t /*size*/, uint64_t value) {
  if (offset != 0ULL) {
    return;
  }

  const uint32_t cmd = static_cast<uint32_t>(value & 0xFFFFULL);
  const uint32_t code = static_cast<uint32_t>((value >> 16) & 0xFFFFULL);

  if (cmd == kFinisherPass) {
    if (on_poweroff_) {
      on_poweroff_(0);
    }
    return;
  }

  if (cmd == kFinisherReset) {
    if (on_reset_) {
      on_reset_();
    } else if (on_poweroff_) {
      on_poweroff_(0);
    }
    return;
  }

  if (cmd == kFinisherFail) {
    if (on_poweroff_) {
      on_poweroff_(code != 0U ? static_cast<int>(code) : 1);
    }
  }
}

void SifiveTest::Reset() {
  // SiFive Test Finisher is stateless; poweroff and reset callback wiring is preserved.
}

}  // namespace prism
