// =============================================================================
// mmu/guest_memory_inspector.cpp — Side-Effect-Free Debugger Memory Inspector
// =============================================================================

#include "mmu/guest_memory_inspector.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "mmu/dram_atomic.hpp"

namespace prism {

GuestMemoryInspector::GuestMemoryInspector(
    AddressSpace& bus, const PageTableWalker& walker,
    const std::function<void(uint64_t paddr)>& on_code_page_write) noexcept
    : bus_(bus), walker_(walker), on_code_page_write_(on_code_page_write) {}

std::optional<Addr> GuestMemoryInspector::TranslateDebug(const CpuState& cpu, const CsrBank& csrs,
                                                         Addr vaddr) const noexcept {
  const PageWalkResult walk =
      walker_.Walk(cpu, csrs, vaddr, WalkAccessPolicy::DEBUG, vaddr, ExceptionCode::LOAD_PAGE_FAULT,
                   ExceptionCode::LOAD_ACCESS_FAULT);
  if (!walk.translate.ok) {
    return std::nullopt;
  }

  return walk.translate.paddr;
}

bool GuestMemoryInspector::PeekPhysBytes(uint64_t paddr, size_t len, uint8_t* dst) const {
  if (const uint8_t* dram_ptr = bus_.DramHostPtr(paddr, len)) {
    DramCopyFromRelaxed(dram_ptr, len, dst);
    return true;
  }

  if (!bus_.IsPhysMapped(paddr, len)) {
    return false;
  }

  size_t done = 0U;
  while (done < len) {
    const uint8_t chunk = MaxDramBusChunk(len - done);
    uint64_t val = 0ULL;
    if (!bus_.PeekPhys(paddr + done, chunk, val)) {
      return false;
    }
    std::memcpy(dst + done, &val, chunk);
    done += chunk;
  }

  return true;
}

bool GuestMemoryInspector::WritePhysBytes(uint64_t paddr, size_t len, const uint8_t* src) const {
  if (uint8_t* dram_ptr = bus_.DramHostPtr(paddr, len)) {
    DramCopyToRelaxed(dram_ptr, len, src);
    return true;
  }

  if (!bus_.IsPhysMapped(paddr, len)) {
    return false;
  }

  size_t done = 0U;
  while (done < len) {
    const uint8_t chunk = MaxDramBusChunk(len - done);
    uint64_t val = 0ULL;
    std::memcpy(&val, src + done, chunk);
    if (!bus_.WritePhys(paddr + done, chunk, val)) {
      return false;
    }
    done += chunk;
  }

  return true;
}

bool GuestMemoryInspector::DebugRead(const CpuState& cpu, const CsrBank& csrs, Addr vaddr,
                                     size_t len, uint8_t* dst) const {
  if (len == 0U) {
    return true;
  }
  if (dst == nullptr || vaddr > std::numeric_limits<uint64_t>::max() - (len - 1U)) {
    return false;
  }

  size_t done = 0U;
  while (done < len) {
    const uint64_t cur_va = vaddr + done;
    const size_t page_rem = static_cast<size_t>(kPageSize - (cur_va & kPageMask));
    const size_t chunk = std::min(len - done, page_rem);

    const std::optional<Addr> paddr = TranslateDebug(cpu, csrs, cur_va);
    if (!paddr.has_value()) {
      return false;
    }

    if (!PeekPhysBytes(*paddr, chunk, dst + done)) {
      return false;
    }

    done += chunk;
  }

  return true;
}

bool GuestMemoryInspector::DebugWrite(const CpuState& cpu, const CsrBank& csrs, Addr vaddr,
                                      size_t len, const uint8_t* src) const {
  if (len == 0U) {
    return true;
  }
  if (src == nullptr || vaddr > std::numeric_limits<uint64_t>::max() - (len - 1U)) {
    return false;
  }

  struct DebugWriteSlice {
    uint64_t paddr = 0;
    size_t src_offset = 0;
    size_t chunk_len = 0;
    bool is_dram = false;
  };

  // Pass 1: Validate every 4 KiB page translation and physical mapping up front
  // so a fault on a later page never leaves partial bytes committed.
  std::vector<DebugWriteSlice> slices;
  size_t done = 0U;
  while (done < len) {
    const uint64_t cur_va = vaddr + done;
    const size_t page_rem = static_cast<size_t>(kPageSize - (cur_va & kPageMask));
    const size_t chunk = std::min(len - done, page_rem);

    const std::optional<Addr> paddr = TranslateDebug(cpu, csrs, cur_va);
    if (!paddr.has_value()) {
      return false;
    }

    const bool is_dram = (bus_.DramHostPtr(*paddr, chunk) != nullptr);
    if (!is_dram && !bus_.IsPhysMapped(*paddr, chunk)) {
      return false;
    }

    slices.push_back(DebugWriteSlice{*paddr, done, chunk, is_dram});
    done += chunk;
  }

  // Pass 2: Commit validated slices and invalidate any touched JIT code pages.
  for (const DebugWriteSlice& slice : slices) {
    if (!WritePhysBytes(slice.paddr, slice.chunk_len, src + slice.src_offset)) {
      return false;
    }

    if (slice.is_dram && bus_.IsCodePage(slice.paddr) && on_code_page_write_) {
      on_code_page_write_(slice.paddr & ~kPageMask);
    }
  }

  return true;
}

}  // namespace prism
