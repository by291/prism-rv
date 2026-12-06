// =============================================================================
// mmu/address_space.cpp — Physical Memory Map, DRAM Backing, and Code-Page Set
// =============================================================================

#include "mmu/address_space.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "core/types.hpp"

namespace prism {
namespace {

constexpr bool is_valid_bus_width(uint8_t size) noexcept {
    return size == 1 || size == 2 || size == 4 || size == 8;
}

constexpr uint64_t width_mask(uint8_t size) noexcept {
    return (size == 8) ? ~uint64_t{0}
                       : ((uint64_t{1} << (static_cast<uint64_t>(size) * 8ULL)) - 1ULL);
}

}  // namespace

AddressSpace::AddressSpace(uint64_t dram_base, size_t dram_size)
    : dram_base_(dram_base), dram_(dram_size, 0) {
    if (dram_size > 0) {
        const uint64_t span_minus_one = static_cast<uint64_t>(dram_size) - 1ULL;
        if (dram_base > std::numeric_limits<uint64_t>::max() - span_minus_one) {
            throw std::invalid_argument("AddressSpace DRAM range wraps past 64-bit physical space");
        }

        base_page_ = dram_base_ >> kPageShift;
        const uint64_t last_page = (dram_base_ + span_minus_one) >> kPageShift;
        num_pages_ = static_cast<size_t>(last_page - base_page_ + 1ULL);
        code_page_words_.assign((num_pages_ + 63U) / 64U, 0ULL);
    }
}

void AddressSpace::register_mmio(uint64_t base, uint64_t size, Device* dev) {
    if (dev == nullptr || size == 0) {
        throw std::invalid_argument("MMIO device must be non-null with non-zero size");
    }
    if (base > std::numeric_limits<uint64_t>::max() - (size - 1ULL)) {
        throw std::invalid_argument("MMIO region wraps past 64-bit physical space");
    }

    mmio_regions_.push_back(MmioRegion{base, size, dev});
}

uint8_t* AddressSpace::dram_host_ptr(uint64_t paddr, size_t len) const {
    if (dram_.empty() || paddr < dram_base_) {
        return nullptr;
    }

    const uint64_t offset = paddr - dram_base_;
    if (len == 0) {
        return (offset < dram_.size()) ? (dram_.data() + offset) : nullptr;
    }

    if (len > dram_.size() || offset > dram_.size() - len) {
        return nullptr;
    }

    return dram_.data() + offset;
}

const MmioRegion* AddressSpace::find_mmio_region(uint64_t paddr, size_t len) const noexcept {
    if (len == 0) {
        return nullptr;
    }

    for (const MmioRegion& region : mmio_regions_) {
        if (paddr >= region.base) {
            const uint64_t offset = paddr - region.base;
            if (offset < region.size && len <= region.size - offset) {
                return &region;
            }
        }
    }

    return nullptr;
}

bool AddressSpace::is_phys_mapped(uint64_t paddr, size_t len) const {
    if (len == 0) {
        return false;
    }

    return dram_host_ptr(paddr, len) != nullptr || find_mmio_region(paddr, len) != nullptr;
}

bool AddressSpace::read_phys(uint64_t paddr, uint8_t size, uint64_t& out) {
    if (!is_valid_bus_width(size)) {
        return false;
    }

    if (const uint8_t* dram_ptr = dram_host_ptr(paddr, size)) {
        uint64_t value = 0;
        // Little-endian host (ARM64) matches RISC-V little-endian memory layout;
        // `std::memcpy` handles unaligned physical reads without UB.
        std::memcpy(&value, dram_ptr, size);
        out = value;
        return true;
    }

    if (const MmioRegion* region = find_mmio_region(paddr, size)) {
        const uint64_t offset = paddr - region->base;
        out = region->dev->read(offset, size) & width_mask(size);
        return true;
    }

    return false;
}

bool AddressSpace::write_phys(uint64_t paddr, uint8_t size, uint64_t val) {
    if (!is_valid_bus_width(size)) {
        return false;
    }

    if (uint8_t* dram_ptr = dram_host_ptr(paddr, size)) {
        std::memcpy(dram_ptr, &val, size);
        return true;
    }

    if (const MmioRegion* region = find_mmio_region(paddr, size)) {
        const uint64_t offset = paddr - region->base;
        region->dev->write(offset, size, val & width_mask(size));
        return true;
    }

    return false;
}

bool AddressSpace::code_page_slot(uint64_t paddr, size_t& word_idx,
                                  uint64_t& bit_mask) const noexcept {
    if (num_pages_ == 0) {
        return false;
    }

    const uint64_t page = paddr >> kPageShift;
    if (page < base_page_) {
        return false;
    }

    const uint64_t rel_page = page - base_page_;
    if (rel_page >= num_pages_) {
        return false;
    }

    const size_t idx = static_cast<size_t>(rel_page);
    word_idx = idx / 64U;
    bit_mask = uint64_t{1} << (idx % 64U);
    return true;
}

void AddressSpace::mark_code_page(uint64_t paddr) {
    size_t word_idx = 0;
    uint64_t bit_mask = 0;
    if (code_page_slot(paddr, word_idx, bit_mask)) {
        code_page_words_[word_idx] |= bit_mask;
    }
}

bool AddressSpace::is_code_page(uint64_t paddr) const {
    size_t word_idx = 0;
    uint64_t bit_mask = 0;
    if (!code_page_slot(paddr, word_idx, bit_mask)) {
        return false;
    }

    return (code_page_words_[word_idx] & bit_mask) != 0ULL;
}

void AddressSpace::clear_all_code_pages() {
    std::fill(code_page_words_.begin(), code_page_words_.end(), 0ULL);
}

}  // namespace prism
