// =============================================================================
// mmu/soft_tlb.cpp — Direct-Mapped Software TLB Implementation
// =============================================================================

#include "mmu/soft_tlb.hpp"

#include <atomic>

namespace prism {

SoftTlb::SoftTlb() noexcept {
  FlushAll();
}

void SoftTlb::FlushAll() noexcept {
  if (!dirty_) {
    return;
  }

  for (SoftTlbEntry& entry : entries_) {
    entry.read_tag = kInvalidTlbTag;
    std::atomic_ref<uint64_t>(entry.write_tag).store(kInvalidTlbTag, std::memory_order_release);
    entry.exec_tag = kInvalidTlbTag;
    entry.host_addend = 0;
  }

  dirty_ = false;
}

void SoftTlb::FlushVaddr(uint64_t vaddr) noexcept {
  const uint64_t page_vaddr = vaddr & ~kPageMask;
  SoftTlbEntry& entry = entries_[IndexFor(vaddr)];
  std::atomic_ref<uint64_t> write_tag_atom(entry.write_tag);

  if (entry.read_tag == page_vaddr ||
      write_tag_atom.load(std::memory_order_relaxed) == page_vaddr ||
      entry.exec_tag == page_vaddr) {
    entry.read_tag = kInvalidTlbTag;
    write_tag_atom.store(kInvalidTlbTag, std::memory_order_release);
    entry.exec_tag = kInvalidTlbTag;
    entry.host_addend = 0;
  }
}

void SoftTlb::InvalidateWriteTag(uint64_t vaddr) noexcept {
  const uint64_t page_vaddr = vaddr & ~kPageMask;
  SoftTlbEntry& entry = entries_[IndexFor(vaddr)];
  std::atomic_ref<uint64_t> write_tag_atom(entry.write_tag);

  if (write_tag_atom.load(std::memory_order_relaxed) == page_vaddr) {
    write_tag_atom.store(kInvalidTlbTag, std::memory_order_release);
  }
}

void SoftTlb::ClearWriteTagAtomic(uint64_t vaddr) noexcept {
  SoftTlbEntry& entry = entries_[IndexFor(vaddr)];
  std::atomic_ref<uint64_t>(entry.write_tag).store(kInvalidTlbTag, std::memory_order_release);
}

void SoftTlb::InvalidateAllWriteTags() noexcept {
  // Touch ONLY `write_tag` atomically so a remote hart can shoot down stale
  // write permissions without racing on owner-private `read_tag`, `exec_tag`,
  // `host_addend`, or `dirty_`.
  for (SoftTlbEntry& entry : entries_) {
    std::atomic_ref<uint64_t>(entry.write_tag).store(kInvalidTlbTag, std::memory_order_release);
  }
}

uint64_t SoftTlb::LoadWriteTagAtomic(uint64_t vaddr) noexcept {
  return std::atomic_ref<uint64_t>(entries_[IndexFor(vaddr)].write_tag)
      .load(std::memory_order_relaxed);
}

void SoftTlb::InstallRead(uint64_t vaddr, uint8_t* page_host_ptr) noexcept {
  InstallTag(vaddr, page_host_ptr, &SoftTlbEntry::read_tag);
}

void SoftTlb::InstallWrite(uint64_t vaddr, uint8_t* page_host_ptr) noexcept {
  InstallTag(vaddr, page_host_ptr, &SoftTlbEntry::write_tag);
}

void SoftTlb::InstallExec(uint64_t vaddr, uint8_t* page_host_ptr) noexcept {
  InstallTag(vaddr, page_host_ptr, &SoftTlbEntry::exec_tag);
}

void SoftTlb::InstallTag(uint64_t vaddr, uint8_t* page_host_ptr,
                         uint64_t SoftTlbEntry::* tag_field) noexcept {
  if (page_host_ptr == nullptr) {
    return;
  }

  const uint64_t page_vaddr = vaddr & ~kPageMask;
  // Unsigned `uintptr_t` subtraction wraps modulo 2^64 so `vaddr + addend`
  // recovers `page_host_ptr + (vaddr & 0xFFF)` even for negative/high-half VAs.
  const uintptr_t addend =
      reinterpret_cast<uintptr_t>(page_host_ptr) - static_cast<uintptr_t>(page_vaddr);

  SoftTlbEntry& entry = entries_[IndexFor(vaddr)];
  std::atomic_ref<uint64_t> write_tag_atom(entry.write_tag);
  const uint64_t cur_write_tag = write_tag_atom.load(std::memory_order_relaxed);

  const bool same_mapping =
      (entry.host_addend == addend) &&
      (entry.read_tag == page_vaddr || cur_write_tag == page_vaddr || entry.exec_tag == page_vaddr);
  if (!same_mapping) {
    entry.read_tag = kInvalidTlbTag;
    write_tag_atom.store(kInvalidTlbTag, std::memory_order_release);
    entry.exec_tag = kInvalidTlbTag;
    entry.host_addend = addend;
  }

  if (tag_field == &SoftTlbEntry::write_tag) {
    write_tag_atom.store(page_vaddr, std::memory_order_release);
  } else {
    entry.*tag_field = page_vaddr;
  }

  dirty_ = true;
}

}  // namespace prism
