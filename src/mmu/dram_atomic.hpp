#pragma once

// =============================================================================
// mmu/dram_atomic.hpp — Relaxed-Atomic Scalar & Block Helpers for Guest DRAM
// =============================================================================
//
// Guest DRAM (`AddressSpace::dram_`) can be accessed concurrently across harts
// and async VirtIO DMA threads, including locations touched via `std::atomic_ref`
// in `ReadPteAtomic`, `CommitAdUpdate`, `HelperLr`/`HelperSc`/`HelperAmo`,
// `VirtioMmioDevice`, and HTIF `tohost` polling. Under the C++20 memory model,
// mixing non-atomic `std::memcpy` with `std::atomic_ref` on the same bytes is
// a data race.
//
// These helpers route all C++ guest DRAM scalar and slice accesses through
// `std::atomic_ref<T>` with `std::memory_order_relaxed`:
//   - Naturally aligned 1/2/4/8-byte accesses use a single `std::atomic_ref<T>`
//     load/store after checking `std::atomic_ref<T>::required_alignment`.
//   - Unaligned 2/4/8-byte accesses fall back to little-endian byte-wise
//     `std::atomic_ref<uint8_t>` operations so alignment preconditions are
//     never violated under UBSan or hardware atomics.
//
// RESTRICTED INCLUSION: Include ONLY from `prism_mmu` translation units built
// with `-fno-strict-aliasing`.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace prism {

static_assert(std::atomic_ref<uint8_t>::required_alignment == 1U,
              "Byte-wise std::atomic_ref fallback requires 1-byte alignment");

// Selects the largest valid bus transaction width (`8`, `4`, `2`, `1`) that
// fits within `rem` bytes.
constexpr uint8_t MaxDramBusChunk(size_t rem) noexcept {
  return (rem >= 8U) ? 8U : ((rem >= 4U) ? 4U : ((rem >= 2U) ? 2U : 1U));
}

// Performs a relaxed-atomic little-endian load of `size` (`1`, `2`, `4`, or `8`)
// bytes from guest DRAM pointer `ptr`, zero-extended to `uint64_t`.
[[nodiscard]] inline uint64_t DramLoadRelaxed(const uint8_t* ptr, uint8_t size) noexcept {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  // `std::atomic_ref<const T>` is ill-formed in C++20; `const_cast` is safe
  // because guest DRAM backing storage is always mutable heap memory.
  uint8_t* const mut_ptr = const_cast<uint8_t*>(ptr);

  switch (size) {
    case 1U:
      return std::atomic_ref<uint8_t>(*mut_ptr).load(std::memory_order_relaxed);
    case 2U:
      if ((addr % std::atomic_ref<uint16_t>::required_alignment) == 0U) {
        return std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t*>(mut_ptr))
            .load(std::memory_order_relaxed);
      }
      break;
    case 4U:
      if ((addr % std::atomic_ref<uint32_t>::required_alignment) == 0U) {
        return std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(mut_ptr))
            .load(std::memory_order_relaxed);
      }
      break;
    case 8U:
      if ((addr % std::atomic_ref<uint64_t>::required_alignment) == 0U) {
        return std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(mut_ptr))
            .load(std::memory_order_relaxed);
      }
      break;
    default:
      return 0ULL;
  }

  uint64_t val = 0ULL;
  for (uint8_t i = 0U; i < size; ++i) {
    const uint64_t byte = std::atomic_ref<uint8_t>(mut_ptr[i]).load(std::memory_order_relaxed);
    val |= byte << (static_cast<unsigned>(i) * 8U);
  }
  return val;
}

// Performs a relaxed-atomic little-endian store of the low `size` (`1`, `2`,
// `4`, or `8`) bytes of `val` into guest DRAM pointer `ptr`.
inline void DramStoreRelaxed(uint8_t* ptr, uint8_t size, uint64_t val) noexcept {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);

  switch (size) {
    case 1U:
      std::atomic_ref<uint8_t>(*ptr).store(static_cast<uint8_t>(val), std::memory_order_relaxed);
      return;
    case 2U:
      if ((addr % std::atomic_ref<uint16_t>::required_alignment) == 0U) {
        std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t*>(ptr))
            .store(static_cast<uint16_t>(val), std::memory_order_relaxed);
        return;
      }
      break;
    case 4U:
      if ((addr % std::atomic_ref<uint32_t>::required_alignment) == 0U) {
        std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(ptr))
            .store(static_cast<uint32_t>(val), std::memory_order_relaxed);
        return;
      }
      break;
    case 8U:
      if ((addr % std::atomic_ref<uint64_t>::required_alignment) == 0U) {
        std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(ptr))
            .store(val, std::memory_order_relaxed);
        return;
      }
      break;
    default:
      return;
  }

  for (uint8_t i = 0U; i < size; ++i) {
    const uint8_t byte = static_cast<uint8_t>(val >> (static_cast<unsigned>(i) * 8U));
    std::atomic_ref<uint8_t>(ptr[i]).store(byte, std::memory_order_relaxed);
  }
}

// Copies `len` bytes from guest DRAM `src_dram` into private caller buffer `dst`
// using relaxed-atomic DRAM reads (handling 3/5/6/7-byte cross-page slices and
// multi-byte debug reads cleanly).
inline void DramCopyFromRelaxed(const uint8_t* src_dram, size_t len, uint8_t* dst) noexcept {
  if (len == 1U || len == 2U || len == 4U || len == 8U) {
    const uint64_t val = DramLoadRelaxed(src_dram, static_cast<uint8_t>(len));
    std::memcpy(dst, &val, len);
    return;
  }

  size_t done = 0U;
  while (done < len) {
    const uint8_t chunk = MaxDramBusChunk(len - done);
    const uint64_t val = DramLoadRelaxed(src_dram + done, chunk);
    std::memcpy(dst + done, &val, chunk);
    done += chunk;
  }
}

// Copies `len` bytes from private caller buffer `src` into guest DRAM
// `dst_dram` using relaxed-atomic DRAM stores.
inline void DramCopyToRelaxed(uint8_t* dst_dram, size_t len, const uint8_t* src) noexcept {
  if (len == 1U || len == 2U || len == 4U || len == 8U) {
    uint64_t val = 0ULL;
    std::memcpy(&val, src, len);
    DramStoreRelaxed(dst_dram, static_cast<uint8_t>(len), val);
    return;
  }

  size_t done = 0U;
  while (done < len) {
    const uint8_t chunk = MaxDramBusChunk(len - done);
    uint64_t val = 0ULL;
    std::memcpy(&val, src + done, chunk);
    DramStoreRelaxed(dst_dram + done, chunk, val);
    done += chunk;
  }
}

}  // namespace prism
