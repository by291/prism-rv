// =============================================================================
// devices/sifive_test.cpp — QEMU `virt` SiFive Test Finisher Implementation
// =============================================================================

#include "devices/sifive_test.hpp"

#include <utility>

namespace prism {

SifiveTest::SifiveTest(PoweroffCallback on_poweroff) : on_poweroff_(std::move(on_poweroff)) {}

uint64_t SifiveTest::Read(uint64_t /*offset*/, uint8_t /*size*/) {
  return 0ULL;
}

void SifiveTest::Write(uint64_t offset, uint8_t /*size*/, uint64_t value) {
  if (offset != 0ULL) {
    return;
  }

  const uint32_t cmd = static_cast<uint32_t>(value & 0xFFFFULL);
  const uint32_t code = static_cast<uint32_t>((value >> 16) & 0xFFFFULL);

  if (cmd == kFinisherPass || cmd == kFinisherReset) {
    if (on_poweroff_) {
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
  // SiFive Test Finisher is stateless; poweroff callback wiring is preserved.
}

}  // namespace prism
