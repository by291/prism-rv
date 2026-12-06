// =============================================================================
// mmu/address_space.cpp — Physical Memory Map, DRAM Backing, and Code-Page Set
// =============================================================================

#include "mmu/address_space.hpp"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>

#include "core/types.hpp"

namespace prism {
namespace {

constexpr bool IsValidDramRange(uint64_t dram_base, size_t dram_size) noexcept {
  if (dram_size == 0) {
    return true;
  }
  const uint64_t span_minus_one = static_cast<uint64_t>(dram_size) - 1ULL;
  return dram_base <= std::numeric_limits<uint64_t>::max() - span_minus_one;
}

// Overflow-safe half-open interval overlap check for `[a_start, a_start + a_len)`
// and `[b_start, b_start + b_len)` (touching boundaries do NOT overlap).
constexpr bool RangesOverlap(uint64_t a_start, uint64_t a_len, uint64_t b_start,
                             uint64_t b_len) noexcept {
  if (a_len == 0ULL || b_len == 0ULL) {
    return false;
  }
  return (a_start < b_start) ? ((b_start - a_start) < a_len) : ((a_start - b_start) < b_len);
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

  // Reject any MMIO window overlapping guest DRAM so physical dispatch stays
  // unambiguous and SoftTLB fast paths never alias MMIO registers.
  if (!dram_.empty() && RangesOverlap(base, size, dram_base_, dram_.size())) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "MMIO region overlaps guest DRAM");
  }

  // Maintain `mmio_regions_` sorted by ascending `base` and pairwise disjoint
  // so `FindMmioRegion` can resolve hits via O(log M) binary search.
  const auto insert_pos =
      std::lower_bound(mmio_regions_.begin(), mmio_regions_.end(), base,
                       [](const MmioRegion& region, uint64_t key) { return region.base < key; });

  if (insert_pos != mmio_regions_.begin()) {
    const MmioRegion& prev = *std::prev(insert_pos);
    if (RangesOverlap(prev.base, prev.size, base, size)) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "MMIO region overlaps existing MMIO window");
    }
  }

  if (insert_pos != mmio_regions_.end()) {
    if (RangesOverlap(base, size, insert_pos->base, insert_pos->size)) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "MMIO region overlaps existing MMIO window");
    }
  }

  mmio_regions_.insert(insert_pos, MmioRegion{base, size, dev});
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
  if (len == 0 || mmio_regions_.empty()) {
    return nullptr;
  }

  // Because `mmio_regions_` is strictly sorted and pairwise disjoint by `base`,
  // the only region that can contain `paddr` is the predecessor of the first
  // region with `base > paddr`.
  const auto it =
      std::upper_bound(mmio_regions_.begin(), mmio_regions_.end(), paddr,
                       [](uint64_t addr, const MmioRegion& region) { return addr < region.base; });
  if (it == mmio_regions_.begin()) {
    return nullptr;
  }

  const MmioRegion& candidate = *std::prev(it);
  const uint64_t offset = paddr - candidate.base;
  if (offset < candidate.size && len <= candidate.size - offset) {
    return &candidate;
  }

  return nullptr;
}

bool AddressSpace::IsPhysMapped(uint64_t paddr, size_t len) const {
  if (len == 0) {
    return false;
  }

  return DramHostPtr(paddr, len) != nullptr || FindMmioRegion(paddr, len) != nullptr;
}

bool AddressSpace::ReadPhysCore(uint64_t paddr, uint8_t size, uint64_t& out, bool peek) {
  if (!IsValidAccessSize(size)) {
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
    const uint64_t raw = peek ? region->dev->Peek(offset, size) : region->dev->Read(offset, size);
    out = raw & WidthMask(size);
    return true;
  }

  return false;
}

bool AddressSpace::ReadPhys(uint64_t paddr, uint8_t size, uint64_t& out) {
  return ReadPhysCore(paddr, size, out, /*peek=*/false);
}

bool AddressSpace::PeekPhys(uint64_t paddr, uint8_t size, uint64_t& out) {
  return ReadPhysCore(paddr, size, out, /*peek=*/true);
}

bool AddressSpace::WritePhys(uint64_t paddr, uint8_t size, uint64_t val) {
  if (!IsValidAccessSize(size)) {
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
