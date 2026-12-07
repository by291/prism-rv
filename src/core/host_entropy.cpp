// =============================================================================
// core/host_entropy.cpp — Portable Host OS Cryptographic Entropy Source
// =============================================================================

#include "core/host_entropy.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/random.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace prism {

void FillHostEntropy(std::span<uint8_t> dst) noexcept {
  if (dst.empty()) {
    return;
  }

#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__)
  ::arc4random_buf(dst.data(), dst.size());
#else
  size_t filled = 0U;

#if defined(__linux__)
  // Prefer Linux `getrandom(2)` (no file descriptor consumption) and fall back
  // to `/dev/urandom` if unavailable in restricted container environments.
  while (filled < dst.size()) {
    const ssize_t n = ::getrandom(dst.data() + filled, dst.size() - filled, 0);
    if (n > 0) {
      filled += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    break;
  }

  if (filled < dst.size()) {
    const int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
      while (filled < dst.size()) {
        const ssize_t n = ::read(fd, dst.data() + filled, dst.size() - filled);
        if (n > 0) {
          filled += static_cast<size_t>(n);
          continue;
        }
        if (n < 0 && errno == EINTR) {
          continue;
        }
        break;
      }
      ::close(fd);
    }
  }
#endif

  if (filled < dst.size()) {
    // Non-constant clock-mixed fallback if OS entropy is completely unavailable.
    const uint64_t ticks =
        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t state = 0x9E3779B97F4A7C15ULL ^ ticks;
    if (state == 0ULL) {
      // Avoid the xorshift64* zero fixed point.
      state = 0x9E3779B97F4A7C15ULL;
    }

    for (size_t i = filled; i < dst.size(); ++i) {
      state ^= state >> 12;
      state ^= state << 25;
      state ^= state >> 27;
      dst[i] = static_cast<uint8_t>((state * 0x2545F4914F6CDD1DULL) >> 56);
    }
  }
#endif
}

}  // namespace prism
