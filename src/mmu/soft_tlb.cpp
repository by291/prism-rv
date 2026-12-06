// =============================================================================
// mmu/soft_tlb.cpp — Direct-Mapped Software TLB Implementation
// =============================================================================

#include "mmu/soft_tlb.hpp"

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
        entry.write_tag = kInvalidTlbTag;
        entry.exec_tag = kInvalidTlbTag;
        entry.host_addend = 0;
    }
    dirty_ = false;
}

void SoftTlb::FlushVaddr(uint64_t vaddr) noexcept {
    const uint64_t page_vaddr = vaddr & ~kPageMask;
    SoftTlbEntry& entry = entries_[IndexFor(vaddr)];
    if (entry.read_tag == page_vaddr || entry.write_tag == page_vaddr ||
        entry.exec_tag == page_vaddr) {
        entry.read_tag = kInvalidTlbTag;
        entry.write_tag = kInvalidTlbTag;
        entry.exec_tag = kInvalidTlbTag;
        entry.host_addend = 0;
    }
}

void SoftTlb::InvalidateWriteTag(uint64_t vaddr) noexcept {
    const uint64_t page_vaddr = vaddr & ~kPageMask;
    SoftTlbEntry& entry = entries_[IndexFor(vaddr)];
    if (entry.write_tag == page_vaddr) {
        entry.write_tag = kInvalidTlbTag;
    }
}

void SoftTlb::InvalidateAllWriteTags() noexcept {
    for (SoftTlbEntry& entry : entries_) {
        entry.write_tag = kInvalidTlbTag;
    }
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
    const bool same_mapping = (entry.host_addend == addend) &&
                              (entry.read_tag == page_vaddr || entry.write_tag == page_vaddr ||
                               entry.exec_tag == page_vaddr);
    if (!same_mapping) {
        entry.read_tag = kInvalidTlbTag;
        entry.write_tag = kInvalidTlbTag;
        entry.exec_tag = kInvalidTlbTag;
        entry.host_addend = addend;
    }

    entry.*tag_field = page_vaddr;
    dirty_ = true;
}

}  // namespace prism
