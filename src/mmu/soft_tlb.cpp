// =============================================================================
// mmu/soft_tlb.cpp — 4-Bank Direct-Mapped Software TLB Implementation
// =============================================================================

#include "mmu/soft_tlb.hpp"

#include <atomic>

namespace prism {

SoftTlb::SoftTlb() noexcept {
  FlushAll();
}

void SoftTlb::FlushBank(TlbBank bank) noexcept {
  const size_t bank_idx = BankIndex(bank);
  if (!dirty_[bank_idx]) {
    return;
  }

  for (SoftTlbEntry& entry : banks_[bank_idx]) {
    entry.read_tag = kInvalidTlbTag;
    std::atomic_ref<uint64_t>(entry.write_tag).store(kInvalidTlbTag, std::memory_order_release);
    entry.exec_tag = kInvalidTlbTag;
    entry.host_addend = 0;
  }

  dirty_[bank_idx] = false;
}

void SoftTlb::FlushSv39() noexcept {
  FlushBank(TlbBank::USER);
  FlushBank(TlbBank::SUPERVISOR);
  FlushBank(TlbBank::SUPERVISOR_SUM);
}

void SoftTlb::FlushAll() noexcept {
  for (size_t b = 0U; b < kNumBanks; ++b) {
    FlushBank(static_cast<TlbBank>(b));
  }
}

void SoftTlb::FlushVaddr(uint64_t vaddr) noexcept {
  const uint64_t page_vaddr = vaddr & ~kPageMask;
  const size_t slot_idx = IndexFor(vaddr);

  auto flush_bank_slot = [&](size_t bank_idx) noexcept {
    if (!dirty_[bank_idx]) {
      return;
    }

    SoftTlbEntry& entry = banks_[bank_idx][slot_idx];
    std::atomic_ref<uint64_t> write_tag_atom(entry.write_tag);

    if (entry.read_tag == page_vaddr ||
        write_tag_atom.load(std::memory_order_relaxed) == page_vaddr ||
        entry.exec_tag == page_vaddr) {
      entry.read_tag = kInvalidTlbTag;
      write_tag_atom.store(kInvalidTlbTag, std::memory_order_release);
      entry.exec_tag = kInvalidTlbTag;
      entry.host_addend = 0;
    }
  };

  // Flush `vaddr` across all Sv39 banks (`USER`, `SUPERVISOR`, `SUPERVISOR_SUM`).
  for (size_t b = 0U; b < kSv39BankCount; ++b) {
    flush_bank_slot(b);
  }

  // Also flush the `MACHINE` bank if the caller explicitly targets it while active.
  if (active_bank_ == TlbBank::MACHINE) {
    flush_bank_slot(BankIndex(TlbBank::MACHINE));
  }
}

void SoftTlb::InvalidateWriteTag(uint64_t vaddr) noexcept {
  const uint64_t page_vaddr = vaddr & ~kPageMask;
  const size_t slot_idx = IndexFor(vaddr);

  for (size_t b = 0U; b < kNumBanks; ++b) {
    if (!dirty_[b]) {
      continue;
    }

    SoftTlbEntry& entry = banks_[b][slot_idx];
    std::atomic_ref<uint64_t> write_tag_atom(entry.write_tag);
    if (write_tag_atom.load(std::memory_order_relaxed) == page_vaddr) {
      write_tag_atom.store(kInvalidTlbTag, std::memory_order_release);
    }
  }
}

void SoftTlb::ClearWriteTagAtomic(uint64_t vaddr) noexcept {
  const size_t slot_idx = IndexFor(vaddr);

  // Clear `write_tag` across all 4 banks so an inactive bank (e.g., `USER` or
  // `SUPERVISOR_SUM`) can never retain a stale writable entry for a code page.
  for (size_t b = 0U; b < kNumBanks; ++b) {
    std::atomic_ref<uint64_t>(banks_[b][slot_idx].write_tag)
        .store(kInvalidTlbTag, std::memory_order_release);
  }
}

void SoftTlb::InvalidateAllWriteTags() noexcept {
  // Touch ONLY `write_tag` atomically across all 4 banks so a remote hart can
  // shoot down stale write permissions without racing on owner-private
  // `read_tag`, `exec_tag`, `host_addend`, or `dirty_`.
  for (auto& bank : banks_) {
    for (SoftTlbEntry& entry : bank) {
      std::atomic_ref<uint64_t>(entry.write_tag).store(kInvalidTlbTag, std::memory_order_release);
    }
  }
}

uint64_t SoftTlb::LoadWriteTagAtomic(uint64_t vaddr) noexcept {
  return std::atomic_ref<uint64_t>(banks_[BankIndex(active_bank_)][IndexFor(vaddr)].write_tag)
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

  const size_t bank_idx = BankIndex(active_bank_);
  const uint64_t page_vaddr = vaddr & ~kPageMask;
  // Unsigned `uintptr_t` subtraction wraps modulo 2^64 so `vaddr + addend`
  // recovers `page_host_ptr + (vaddr & 0xFFF)` even for negative/high-half VAs.
  const uintptr_t addend =
      reinterpret_cast<uintptr_t>(page_host_ptr) - static_cast<uintptr_t>(page_vaddr);

  SoftTlbEntry& entry = banks_[bank_idx][IndexFor(vaddr)];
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

  dirty_[bank_idx] = true;
}

}  // namespace prism
