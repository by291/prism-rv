// =============================================================================
// devices/clint.cpp — Core Local Interruptor (CLINT) Implementation
// =============================================================================

#include "devices/clint.hpp"

#include <algorithm>
#include <cstdint>

namespace prism {
namespace {

constexpr bool is_valid_access_size(uint8_t size) noexcept {
    return size == 1 || size == 2 || size == 4 || size == 8;
}

constexpr uint64_t width_mask(uint8_t bytes) noexcept {
    return (bytes >= 8) ? ~uint64_t{0}
                        : ((uint64_t{1} << (static_cast<uint64_t>(bytes) * 8ULL)) - 1ULL);
}

// Reads up to `size` little-endian bytes from an arbitrary-width backing register
// spanning `[0, reg_bytes)`.
uint64_t read_reg_slice(uint64_t reg, uint64_t reg_offset, uint8_t size,
                        uint64_t reg_bytes) noexcept {
    if (reg_offset >= reg_bytes) {
        return 0ULL;
    }

    const uint8_t avail = static_cast<uint8_t>(std::min<uint64_t>(size, reg_bytes - reg_offset));
    const uint64_t shift = reg_offset * 8ULL;
    return (reg >> shift) & width_mask(avail);
}

// Updates up to `size` little-endian bytes inside a backing register spanning
// `[0, reg_bytes)` without disturbing neighboring byte lanes.
void write_reg_slice(uint64_t& reg, uint64_t reg_offset, uint8_t size, uint64_t value,
                     uint64_t reg_bytes) noexcept {
    if (reg_offset >= reg_bytes) {
        return;
    }

    const uint8_t avail = static_cast<uint8_t>(std::min<uint64_t>(size, reg_bytes - reg_offset));
    const uint64_t shift = reg_offset * 8ULL;
    const uint64_t mask = width_mask(avail) << shift;
    reg = (reg & ~mask) | ((value << shift) & mask);
}

}  // namespace

void Clint::advance_ticks(uint64_t ticks) noexcept {
    mtime_ += ticks;
}

uint64_t Clint::read(uint64_t offset, uint8_t size) {
    if (!is_valid_access_size(size) || offset >= kSize) {
        return 0ULL;
    }

    if (offset >= kMsipOffset && offset < kMsipOffset + 4ULL) {
        return read_reg_slice(static_cast<uint64_t>(msip_), offset - kMsipOffset, size, 4ULL);
    }

    if (offset >= kMtimecmpOffset && offset < kMtimecmpOffset + 8ULL) {
        return read_reg_slice(mtimecmp_, offset - kMtimecmpOffset, size, 8ULL);
    }

    if (offset >= kMtimeOffset && offset < kMtimeOffset + 8ULL) {
        return read_reg_slice(mtime_, offset - kMtimeOffset, size, 8ULL);
    }

    return 0ULL;
}

void Clint::write(uint64_t offset, uint8_t size, uint64_t value) {
    if (!is_valid_access_size(size) || offset >= kSize) {
        return;
    }

    if (offset >= kMsipOffset && offset < kMsipOffset + 4ULL) {
        uint64_t reg = static_cast<uint64_t>(msip_);
        write_reg_slice(reg, offset - kMsipOffset, size, value, 4ULL);
        // Only bit 0 of `msip[0]` is implemented; upper 31 bits are RAZ/WI.
        msip_ = static_cast<uint32_t>(reg & 1ULL);
        return;
    }

    if (offset >= kMtimecmpOffset && offset < kMtimecmpOffset + 8ULL) {
        write_reg_slice(mtimecmp_, offset - kMtimecmpOffset, size, value, 8ULL);
        return;
    }

    if (offset >= kMtimeOffset && offset < kMtimeOffset + 8ULL) {
        write_reg_slice(mtime_, offset - kMtimeOffset, size, value, 8ULL);
    }
}

}  // namespace prism
