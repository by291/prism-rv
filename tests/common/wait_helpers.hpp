#pragma once

// =============================================================================
// tests/common/wait_helpers.hpp — Bounded Polling & Portable Sleep Test Helpers
// =============================================================================
//
// Centralizes asynchronous test synchronization helpers so unit tests avoid:
//   - Raw POSIX `::usleep()` calls with short hard-coded ceilings;
//   - Unbounded `while (!flag)` loops that can hang CI runners forever;
//   - Tight 100-500 ms iteration caps that flake under TSan/ASan slowdown.
//
// Callers waiting on observable atomic/MMIO/socket state should use `WaitUntil`
// with its generous 5-second default deadline. Callers that intentionally wait
// an elapsed wall-clock window (e.g., letting a guest spin before sending async
// Ctrl-C over TCP without reading unsynchronized guest fields) should use
// `SleepMs`.
// =============================================================================

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>

namespace prism::test {

// Default upper bound for bounded condition polling across Debug/ASan/TSan runs.
inline constexpr std::chrono::milliseconds kDefaultWaitTimeout{5000};

// Default probe cadence between predicate checks inside `WaitUntil`.
inline constexpr std::chrono::milliseconds kDefaultPollInterval{1};

// Atomically loads a VirtIO ring index from guest DRAM with acquire semantics,
// pairing with `VirtioMmioDevice`'s release `atomic_ref` store on `used->idx`
// so TSan observes the happens-before edge cleanly. Returns `0` for `nullptr`
// and falls back to `memcpy` + acquire fence if the address is misaligned.
[[nodiscard]] inline uint16_t AtomicLoadU16Acquire(uint8_t* dram_ptr) noexcept {
  if (dram_ptr == nullptr) {
    return 0U;
  }

  const auto addr = reinterpret_cast<std::uintptr_t>(dram_ptr);
  if ((addr % std::atomic_ref<uint16_t>::required_alignment) == 0U) {
    return std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t*>(dram_ptr))
        .load(std::memory_order_acquire);
  }

  uint16_t val = 0U;
  std::memcpy(&val, dram_ptr, sizeof(val));
  std::atomic_thread_fence(std::memory_order_acquire);
  return val;
}

// Repeatedly invokes `pred()` until it returns `true` or `timeout` elapses on
// `std::chrono::steady_clock`. Evaluates `pred()` at least once before sleeping
// and once more after the deadline loop exits to avoid missing an edge update.
template <typename Pred>
[[nodiscard]] bool WaitUntil(Pred&& pred, std::chrono::milliseconds timeout = kDefaultWaitTimeout,
                             std::chrono::milliseconds poll_interval = kDefaultPollInterval) {
  if (pred()) {
    return true;
  }

  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(poll_interval);
    if (pred()) {
      return true;
    }
  }

  return static_cast<bool>(pred());
}

// Portable wrapper around `std::this_thread::sleep_for` for tests that
// deliberately wait a brief elapsed window (e.g., letting a guest loop run or
// settle into `WFI` before injecting an asynchronous interrupt).
inline void SleepMs(int64_t ms) {
  std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

}  // namespace prism::test
