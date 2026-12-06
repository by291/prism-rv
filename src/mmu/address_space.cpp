// =============================================================================
// mmu/address_space.cpp — Physical Memory Map, DRAM Backing, and Code-Page Set
// =============================================================================

#include "mmu/address_space.hpp"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "core/types.hpp"

namespace prism {
namespace {

constexpr bool IsValidBusWidth(uint8_t size) noexcept {
  return size == 1 || size == 2 || size == 4 || size == 8;
}

constexpr uint64_t WidthMask(uint8_t size) noexcept {
  return (size == 8) ? ~uint64_t{0}
                     : ((uint64_t{1} << (static_cast<uint64_t>(size) * 8ULL)) - 1ULL);
}

constexpr bool IsValidDramRange(uint64_t dram_base, size_t dram_size) noexcept {
  if (dram_size == 0) {
    return true;
  }
  const uint64_t span_minus_one = static_cast<uint64_t>(dram_size) - 1ULL;
  return dram_base <= std::numeric_limits<uint64_t>::max() - span_minus_one;
}

}  // namespace

Result<AddressSpace> AddressSpace::Create(uint64_t dram_base, size_t dram_size) {
  if (!IsValidDramRange(dram_base, dram_size)) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "AddressSpace DRAM range wraps past 64-bit physical space");
  }
  return AddressSpace(dram_base, dram_size);
}

AddressSpace::AddressSpace(uint64_t dram_base, size_t dram_size) : dram_base_(dram_base) {
  if (!IsValidDramRange(dram_base, dram_size)) {
    assert(false && "AddressSpace DRAM range wraps past 64-bit physical space");
    std::abort();
  }
  if (dram_size > 0) {
    dram_.assign(dram_size, 0);
    const uint64_t span_minus_one = static_cast<uint64_t>(dram_size) - 1ULL;
    base_page_ = dram_base_ >> kPageShift;
    const uint64_t last_page = (dram_base_ + span_minus_one) >> kPageShift;
    num_pages_ = static_cast<size_t>(last_page - base_page_ + 1ULL);
    code_page_harts_ = std::make_unique<std::atomic<uint32_t>[]>(num_pages_);
    for (size_t i = 0; i < num_pages_; ++i) {
      code_page_harts_[i].store(0U, std::memory_order_relaxed);
    }
  }
}

Status AddressSpace::RegisterMmio(uint64_t base, uint64_t size, Device* dev) {
  if (dev == nullptr || size == 0) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "MMIO device must be non-null with non-zero size");
  }
  if (base > std::numeric_limits<uint64_t>::max() - (size - 1ULL)) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "MMIO region wraps past 64-bit physical space");
  }

  mmio_regions_.push_back(MmioRegion{base, size, dev});
  return Status::Ok();
}

uint8_t* AddressSpace::DramHostPtr(uint64_t paddr, size_t len) const {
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

const MmioRegion* AddressSpace::FindMmioRegion(uint64_t paddr, size_t len) const noexcept {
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

bool AddressSpace::IsPhysMapped(uint64_t paddr, size_t len) const {
  if (len == 0) {
    return false;
  }

  return DramHostPtr(paddr, len) != nullptr || FindMmioRegion(paddr, len) != nullptr;
}

bool AddressSpace::ReadPhys(uint64_t paddr, uint8_t size, uint64_t& out) {
  if (!IsValidBusWidth(size)) {
    return false;
  }

  if (const uint8_t* dram_ptr = DramHostPtr(paddr, size)) {
    uint64_t value = 0;
    // Little-endian host (ARM64) matches RISC-V little-endian memory layout;
    // `std::memcpy` handles unaligned physical reads without UB.
    std::memcpy(&value, dram_ptr, size);
    out = value;
    return true;
  }

  if (const MmioRegion* region = FindMmioRegion(paddr, size)) {
    const uint64_t offset = paddr - region->base;
    out = region->dev->Read(offset, size) & WidthMask(size);
    return true;
  }

  return false;
}

bool AddressSpace::PeekPhys(uint64_t paddr, uint8_t size, uint64_t& out) {
  if (!IsValidBusWidth(size)) {
    return false;
  }

  if (const uint8_t* dram_ptr = DramHostPtr(paddr, size)) {
    uint64_t value = 0;
    std::memcpy(&value, dram_ptr, size);
    out = value;
    return true;
  }

  if (const MmioRegion* region = FindMmioRegion(paddr, size)) {
    const uint64_t offset = paddr - region->base;
    out = region->dev->Peek(offset, size) & WidthMask(size);
    return true;
  }

  return false;
}

bool AddressSpace::WritePhys(uint64_t paddr, uint8_t size, uint64_t val) {
  if (!IsValidBusWidth(size)) {
    return false;
  }

  if (uint8_t* dram_ptr = DramHostPtr(paddr, size)) {
    std::memcpy(dram_ptr, &val, size);
    return true;
  }

  if (const MmioRegion* region = FindMmioRegion(paddr, size)) {
    const uint64_t offset = paddr - region->base;
    region->dev->Write(offset, size, val & WidthMask(size));
    return true;
  }

  return false;
}

bool AddressSpace::CodePageIndex(uint64_t paddr, size_t& page_idx) const noexcept {
  if (num_pages_ == 0 || !code_page_harts_) {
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

  page_idx = static_cast<size_t>(rel_page);
  return true;
}

bool AddressSpace::MarkCodePage(uint64_t paddr, uint32_t hart_id) {
  size_t page_idx = 0;
  if (hart_id >= 32U || !CodePageIndex(paddr, page_idx)) {
    return false;
  }

  const uint32_t bit = uint32_t{1} << hart_id;
  const uint32_t prev = code_page_harts_[page_idx].fetch_or(bit, std::memory_order_acq_rel);
  return prev == 0U;
}

void AddressSpace::UnmarkCodePage(uint64_t paddr, uint32_t hart_id) noexcept {
  size_t page_idx = 0;
  if (hart_id >= 32U || !CodePageIndex(paddr, page_idx)) {
    return;
  }

  const uint32_t bit = uint32_t{1} << hart_id;
  code_page_harts_[page_idx].fetch_and(~bit, std::memory_order_acq_rel);
}

uint32_t AddressSpace::CodePageHartMask(uint64_t paddr) const noexcept {
  size_t page_idx = 0;
  if (!CodePageIndex(paddr, page_idx)) {
    return 0U;
  }

  return code_page_harts_[page_idx].load(std::memory_order_acquire);
}

bool AddressSpace::IsCodePage(uint64_t paddr) const {
  return CodePageHartMask(paddr) != 0U;
}

void AddressSpace::ClearAllCodePages(uint32_t hart_id) {
  if (hart_id >= 32U || !code_page_harts_) {
    return;
  }

  const uint32_t bit = uint32_t{1} << hart_id;
  for (size_t i = 0; i < num_pages_; ++i) {
    // Avoid dirtying clean cache lines on unmarked DRAM pages.
    if ((code_page_harts_[i].load(std::memory_order_relaxed) & bit) != 0U) {
      code_page_harts_[i].fetch_and(~bit, std::memory_order_acq_rel);
    }
  }
}

}  // namespace prism
