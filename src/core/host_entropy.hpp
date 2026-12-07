#pragma once

// =============================================================================
// core/host_entropy.hpp — Portable Host OS Cryptographic Entropy Source
// =============================================================================
//
// Provides a zero-dependency, exception-free helper filling guest buffers with
// host OS CSPRNG bytes for both Devicetree `/chosen/rng-seed` generation
// (`FdtBuilder`) and the VirtIO-MMIO entropy peripheral (`VirtioRngBackend`).
// =============================================================================

#include <cstdint>
#include <span>

namespace prism {

// Fills `dst` with cryptographically strong host OS entropy:
//   - macOS / BSD: `arc4random_buf(3)`
//   - Linux: `getrandom(2)` with `/dev/urandom` fallback
//   - Last-resort fallback (e.g. minimal chroot without entropy devices):
//     steady-clock-seeded xorshift64*.
void FillHostEntropy(std::span<uint8_t> dst) noexcept;

}  // namespace prism
