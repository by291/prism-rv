// =============================================================================
// mmu/mmu.cpp — RISC-V Sv39/Sv48/Sv57 MMU, SoftTLB, & Cross-Page Access Engine
// =============================================================================

#include "mmu/mmu.hpp"

#include <atomic>
#include <cstring>
#include <utility>

#include "mmu/dram_atomic.hpp"

namespace prism {
namespace {

constexpr uint64_t kSvnapot64KOffsetMask = 0xFFFFULL;
constexpr size_t kSvnapot64KPages = 16U;

constexpr uint8_t PmpPermFor(AccessType type) noexcept {
  switch (type) {
    case AccessType::FETCH:
      return csr::kPmpX;
    case AccessType::LOAD:
      return csr::kPmpR;
    case AccessType::STORE:
      return csr::kPmpW;
  }
  return csr::kPmpR;
}

// Zeroes a 64-byte DRAM cache block via 8-byte relaxed-atomic stores so `cbo.zero`
// never mixes non-atomic `memset` with concurrent `std::atomic_ref` accesses.
void ZeroDramCacheBlockRelaxed(uint8_t* dram_ptr) noexcept {
  static_assert((csr::kCacheBlockSize % 8U) == 0U,
                "Cache block size must be a multiple of 8 bytes");
  for (size_t off = 0U; off < csr::kCacheBlockSize; off += 8U) {
    DramStoreRelaxed(dram_ptr + off, 8U, 0ULL);
  }
}

constexpr TrapCause AccessFaultFor(AccessType type, uint64_t vaddr) noexcept {
  switch (type) {
    case AccessType::FETCH:
      return TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, vaddr);
    case AccessType::LOAD:
      return TrapCause::Exception(ExceptionCode::LOAD_ACCESS_FAULT, vaddr);
    case AccessType::STORE:
      return TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr);
  }
  return TrapCause::Exception(ExceptionCode::LOAD_ACCESS_FAULT, vaddr);
}

void SetTrap(CpuState& cpu, const TrapCause& fault) noexcept {
  cpu.trap_pending = true;
  cpu.pending_trap = fault;
}

PrivMode ResolveEffectivePriv(const CpuState& cpu, const CsrBank& csrs, AccessType type) noexcept {
  // `mstatus.MPRV` affects explicit loads/stores from M-mode only; instruction
  // fetches ALWAYS execute under `cpu.priv`.
  if (type == AccessType::FETCH) {
    return cpu.priv;
  }

  return EffectiveDataPriv(cpu, csrs);
}

}  // namespace

Mmu::Mmu(AddressSpace& bus, SoftTlb& tlb, std::function<void(uint64_t paddr)> on_code_page_write,
         bool smp_mode)
    : bus_(bus),
      tlb_(tlb),
      on_code_page_write_(std::move(on_code_page_write)),
      smp_mode_(smp_mode),
      walker_(bus_, on_code_page_write_, smp_mode_),
      inspector_(bus_, walker_, on_code_page_write_) {}

TranslateResult Mmu::Translate(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                               AccessType type, size_t access_len) const {
  return walker_.Translate(cpu, csrs, vaddr, type, access_len);
}

TlbBank Mmu::PrepareTlbBank(const CpuState& cpu, const CsrBank& csrs) noexcept {
  const uint64_t satp = csrs.Satp();
  const uint64_t mode = satp >> csr::kSatpModeShift;
  const PrivMode data_priv = ResolveEffectivePriv(cpu, csrs, AccessType::LOAD);
  const uint64_t sstatus = csrs.Sstatus();

  // Keep `TlbBank::MACHINE` strictly isolated for M-mode so S/U-mode accesses
  // under `satp.MODE == Bare` never hit cached M-mode entries and bypass PMP.
  TlbBank bank = TlbBank::MACHINE;
  if (data_priv == PrivMode::USER) {
    bank = TlbBank::USER;
  } else if (data_priv == PrivMode::SUPERVISOR) {
    bank = ((sstatus & csr::kSstatusSum) != 0ULL && mode != csr::kSatpModeBare)
               ? TlbBank::SUPERVISOR_SUM
               : TlbBank::SUPERVISOR;
  }

  if (bank != TlbBank::MACHINE) {
    const BankContext current{satp, (sstatus & csr::kSstatusMxr) != 0ULL, true};
    BankContext& cached = bank_ctx_[SoftTlb::BankIndex(bank)];
    if (!cached.valid) {
      cached = current;
    } else if (cached != current) {
      tlb_.FlushBank(bank);
      cached = current;
    }
  }

  return bank;
}

void Mmu::SyncActiveTlb(CpuState& cpu, const CsrBank& csrs) noexcept {
  const TlbBank bank = PrepareTlbBank(cpu, csrs);
  tlb_.SetActiveBank(bank);

  if (cpu.tlb_ptr != nullptr) {
    cpu.tlb_ptr = tlb_.Data();
  }
}

void Mmu::FlushSv39Tlb() noexcept {
  tlb_.FlushSv39();
  for (size_t b = 0U; b < SoftTlb::kSv39BankCount; ++b) {
    bank_ctx_[b].valid = false;
  }
  has_napot_tlb_entry_ = false;
}

void Mmu::FlushAllTlb() noexcept {
  tlb_.FlushAll();
  for (size_t b = 0U; b < SoftTlb::kNumBanks; ++b) {
    bank_ctx_[b].valid = false;
  }
  has_napot_tlb_entry_ = false;
}

void Mmu::FlushTlbVaddr(uint64_t vaddr) noexcept {
  if (!has_napot_tlb_entry_) {
    tlb_.FlushVaddr(vaddr);
    return;
  }

  // Any `sfence.vma rs1 != 0` targeting a 64 KiB `Svnapot` block must
  // invalidate all 16 constituent 4 KiB SoftTLB slots.
  const uint64_t napot_base = vaddr & ~kSvnapot64KOffsetMask;
  for (size_t k = 0U; k < kSvnapot64KPages; ++k) {
    tlb_.FlushVaddr(napot_base + (static_cast<uint64_t>(k) * kPageSize));
  }
}

bool Mmu::CanUseTlb(const CpuState& cpu, const CsrBank& csrs, AccessType type) const noexcept {
  const uint64_t satp = csrs.Satp();
  const PrivMode data_priv = ResolveEffectivePriv(cpu, csrs, AccessType::LOAD);

  // Under `MPRV == 1` in M-mode with `MPP < M`, instruction fetches still
  // execute in M-mode Bare with M-mode PMP permissions while `SoftTlb` holds
  // `MPP`'s bank (`USER` or `SUPERVISOR`); bypass `SoftTlb` on fetch whenever
  // paged translation OR active PMP could differentiate M-mode from `MPP`.
  if (type == AccessType::FETCH && cpu.priv == PrivMode::MACHINE &&
      data_priv != PrivMode::MACHINE &&
      ((satp >> csr::kSatpModeShift) != csr::kSatpModeBare || csrs.HasActivePmp())) {
    return false;
  }

  return true;
}

bool Mmu::SyncTlbContext(CpuState& cpu, const CsrBank& csrs, AccessType type) noexcept {
  if (!CanUseTlb(cpu, csrs, type)) {
    return false;
  }

  SyncActiveTlb(cpu, csrs);
  return true;
}

bool Mmu::ReadPhysBytes(uint64_t paddr, size_t len, uint8_t* dst) const {
  if (const uint8_t* dram_ptr = bus_.DramHostPtr(paddr, len)) {
    DramCopyFromRelaxed(dram_ptr, len, dst);
    return true;
  }

  if (!bus_.IsPhysMapped(paddr, len)) {
    return false;
  }

  size_t done = 0;
  while (done < len) {
    const uint8_t chunk = MaxDramBusChunk(len - done);
    uint64_t val = 0;
    if (!bus_.ReadPhys(paddr + done, chunk, val)) {
      return false;
    }
    std::memcpy(dst + done, &val, chunk);
    done += chunk;
  }

  return true;
}

bool Mmu::WritePhysBytes(uint64_t paddr, size_t len, const uint8_t* src) {
  if (uint8_t* dram_ptr = bus_.DramHostPtr(paddr, len)) {
    DramCopyToRelaxed(dram_ptr, len, src);
    return true;
  }

  if (!bus_.IsPhysMapped(paddr, len)) {
    return false;
  }

  size_t done = 0;
  while (done < len) {
    const uint8_t chunk = MaxDramBusChunk(len - done);
    uint64_t val = 0;
    std::memcpy(&val, src + done, chunk);
    if (!bus_.WritePhys(paddr + done, chunk, val)) {
      return false;
    }
    done += chunk;
  }

  return true;
}

bool Mmu::IsPageWatchedForData(const CsrBank& csrs, uint64_t vaddr, PrivMode eff_priv,
                               bool is_write) const noexcept {
  const Addr page_vaddr = vaddr & ~kPageMask;
  if (csrs.HasDataTriggerOnPage(page_vaddr, eff_priv, is_write)) {
    return true;
  }

  if (gdb_watchpoints_ != nullptr && !gdb_watchpoints_->empty() &&
      WatchpointsCoverPage(*gdb_watchpoints_, page_vaddr, is_write)) {
    return true;
  }

  return false;
}

bool Mmu::ReadSinglePageSliceCore(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                                  size_t len, AccessType type, uint8_t* dst, TrapCause& fault_out,
                                  CpuState* mutable_cpu) {
  const bool use_tlb = CanUseTlb(cpu, csrs, type);
  const TlbBank prev_bank = tlb_.ActiveBank();
  const uint64_t page_vaddr = vaddr & ~kPageMask;

  // When called via `FetchNoTrap` (`mutable_cpu == nullptr`), restore the prior
  // active TLB bank on exit so `tlb_.ActiveBank()` never drifts out of sync
  // with a caller's un-updated `cpu.tlb_ptr`.
  struct BankRestoreGuard {
    SoftTlb& tlb;
    TlbBank prev;
    bool active;
    ~BankRestoreGuard() noexcept {
      if (active) {
        tlb.SetActiveBank(prev);
      }
    }
  } bank_guard{tlb_, prev_bank, use_tlb && mutable_cpu == nullptr};

  if (use_tlb) {
    if (mutable_cpu != nullptr) {
      SyncActiveTlb(*mutable_cpu, csrs);
    } else {
      tlb_.SetActiveBank(PrepareTlbBank(cpu, csrs));
    }

    const SoftTlbEntry& slot = tlb_.EntryFor(vaddr);
    const uint64_t tag = (type == AccessType::FETCH) ? slot.exec_tag : slot.read_tag;
    if (tag == page_vaddr) {
      const uintptr_t host_addr = static_cast<uintptr_t>(vaddr) + slot.host_addend;
      DramCopyFromRelaxed(reinterpret_cast<const uint8_t*>(host_addr), len, dst);
      return true;
    }
  }

  const TranslateResult res = walker_.Translate(cpu, csrs, vaddr, type, len);
  if (!res.ok) {
    fault_out = res.fault;
    return false;
  }

  if (!ReadPhysBytes(res.paddr, len, dst)) {
    fault_out = AccessFaultFor(type, vaddr);
    return false;
  }

  // Install into the 4 KiB SoftTLB only when PMP permissions are uniform
  // across the entire 4 KiB physical page AND (for loads) no active `Sdtrig`
  // data trigger or host GDB read/access watchpoint covers this virtual page.
  const PrivMode eff_priv = ResolveEffectivePriv(cpu, csrs, type);
  const bool data_watched =
      (type == AccessType::LOAD) && IsPageWatchedForData(csrs, vaddr, eff_priv, /*is_write=*/false);
  if (use_tlb && !data_watched && csrs.CheckPmpPageUniform(res.paddr, eff_priv, PmpPermFor(type))) {
    if (uint8_t* page_host = bus_.DramHostPtr(res.paddr & ~kPageMask, kPageSize)) {
      if (type == AccessType::FETCH) {
        tlb_.InstallExec(vaddr, page_host);
      } else {
        tlb_.InstallRead(vaddr, page_host);
      }
      if (res.is_napot) {
        has_napot_tlb_entry_ = true;
      }
    }
  }

  return true;
}

bool Mmu::ReadMemCore(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size,
                      AccessType type, uint64_t& out, TrapCause& fault_out, CpuState* mutable_cpu) {
  if (!IsValidAccessSize(size)) {
    fault_out = AccessFaultFor(type, vaddr);
    return false;
  }

  uint8_t buf[8] = {};
  const uint64_t page_offset = vaddr & kPageMask;

  if (page_offset + size <= kPageSize) {
    if (!ReadSinglePageSliceCore(cpu, csrs, vaddr, size, type, buf, fault_out, mutable_cpu)) {
      return false;
    }
  } else {
    const size_t first_len = static_cast<size_t>(kPageSize - page_offset);
    const size_t second_len = size - first_len;
    const uint64_t vaddr2 = vaddr + first_len;

    if (!ReadSinglePageSliceCore(cpu, csrs, vaddr, first_len, type, buf, fault_out, mutable_cpu)) {
      return false;
    }
    if (!ReadSinglePageSliceCore(cpu, csrs, vaddr2, second_len, type, buf + first_len, fault_out,
                                 mutable_cpu)) {
      return false;
    }
  }

  uint64_t value = 0;
  std::memcpy(&value, buf, size);
  out = value;
  return true;
}

bool Mmu::ReadMem(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, AccessType type,
                  uint64_t& out) {
  TrapCause fault{};
  if (!ReadMemCore(cpu, csrs, vaddr, size, type, out, fault, &cpu)) {
    SetTrap(cpu, fault);
    return false;
  }
  return true;
}

void Mmu::HandleStoreTlbAndSmc(uint64_t vaddr, uint64_t paddr, bool use_tlb, bool can_install_tlb,
                               bool is_napot) {
  if (bus_.IsCodePage(paddr)) {
    // Code pages MUST NEVER have a `write_tag` installed in SoftTLB so every
    // write continues hitting this invalidation hook.
    if (use_tlb) {
      tlb_.ClearWriteTagAtomic(vaddr);
    }
    if (on_code_page_write_) {
      on_code_page_write_(paddr & ~kPageMask);
    }
    return;
  }

  if (use_tlb && can_install_tlb) {
    if (uint8_t* page_host = bus_.DramHostPtr(paddr & ~kPageMask, kPageSize)) {
      tlb_.InstallWrite(vaddr, page_host);
      if (is_napot) {
        has_napot_tlb_entry_ = true;
      }
      if (smp_mode_) {
        // Dekker wait-free coherence partner to `SmpCoordinator::ShootdownRemoteWriteTags`:
        // publish `write_tag` BEFORE re-reading `code_page_harts_` across a
        // `seq_cst` fence so either the compiling hart's shootdown observes and
        // clears our `write_tag`, OR we observe the newly marked code page here,
        // clear `write_tag`, and trigger SMC invalidation immediately.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (bus_.IsCodePage(paddr)) {
          tlb_.ClearWriteTagAtomic(vaddr);
          if (on_code_page_write_) {
            on_code_page_write_(paddr & ~kPageMask);
          }
        }
      }
    }
  }
}

bool Mmu::Load(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t& out) {
  return ReadMem(cpu, csrs, vaddr, size, AccessType::LOAD, out);
}

bool Mmu::Fetch(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t& out) {
  return ReadMem(cpu, csrs, vaddr, size, AccessType::FETCH, out);
}

FetchResult Mmu::FetchNoTrap(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                             uint8_t size) {
  FetchResult res{};
  res.ok = ReadMemCore(cpu, csrs, vaddr, size, AccessType::FETCH, res.value, res.fault,
                       /*mutable_cpu=*/nullptr);
  return res;
}

std::optional<uint64_t> Mmu::TranslateDebug(const CpuState& cpu, const CsrBank& csrs,
                                            uint64_t vaddr) const noexcept {
  return inspector_.TranslateDebug(cpu, csrs, vaddr);
}

bool Mmu::DebugRead(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len,
                    uint8_t* dst) const {
  return inspector_.DebugRead(cpu, csrs, vaddr, len, dst);
}

bool Mmu::DebugWrite(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len,
                     const uint8_t* src) const {
  return inspector_.DebugWrite(cpu, csrs, vaddr, len, src);
}

bool Mmu::ReadTranslatedPhys(uint64_t paddr, uint8_t size, uint64_t& out) {
  if (!IsValidAccessSize(size)) {
    return false;
  }

  uint8_t buf[8] = {};
  if (!ReadPhysBytes(paddr, size, buf)) {
    return false;
  }

  uint64_t value = 0;
  std::memcpy(&value, buf, size);
  out = value;
  return true;
}

bool Mmu::StoreTranslatedPhys(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint64_t paddr,
                              uint8_t size, uint64_t val, bool is_napot) {
  if (!IsValidAccessSize(size)) {
    return false;
  }

  uint8_t buf[8] = {};
  std::memcpy(buf, &val, size);
  if (!WritePhysBytes(paddr, size, buf)) {
    return false;
  }

  const bool use_tlb = SyncTlbContext(cpu, csrs, AccessType::STORE);
  const PrivMode eff_priv = ResolveEffectivePriv(cpu, csrs, AccessType::STORE);
  const bool can_install_tlb = !IsPageWatchedForData(csrs, vaddr, eff_priv, /*is_write=*/true) &&
                               csrs.CheckPmpPageUniform(paddr, eff_priv, csr::kPmpW);
  HandleStoreTlbAndSmc(vaddr, paddr, use_tlb, can_install_tlb, is_napot);
  return true;
}

bool Mmu::Store(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t val,
                StorePhysInfo* phys_out) {
  if (!IsValidAccessSize(size)) {
    SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
    return false;
  }

  const bool use_tlb = SyncTlbContext(cpu, csrs, AccessType::STORE);
  const PrivMode eff_priv = ResolveEffectivePriv(cpu, csrs, AccessType::STORE);
  const uint64_t page_offset = vaddr & kPageMask;

  if (page_offset + size <= kPageSize) {
    const uint64_t page_vaddr = vaddr & ~kPageMask;
    if (use_tlb) {
      const SoftTlbEntry& slot = tlb_.EntryFor(vaddr);
      if (tlb_.LoadWriteTagAtomic(vaddr) == page_vaddr) {
        const uintptr_t host_addr = static_cast<uintptr_t>(vaddr) + slot.host_addend;
        DramStoreRelaxed(reinterpret_cast<uint8_t*>(host_addr), size, val);

        if (phys_out != nullptr) {
          // Every writable SoftTLB entry points into contiguous guest DRAM, so
          // subtracting `DramHostPtr(DramBase(), 0)` recovers the exact physical
          // address in O(1) without repeating Sv39 translation.
          const uintptr_t dram_base_host =
              reinterpret_cast<uintptr_t>(bus_.DramHostPtr(bus_.DramBase(), 0));
          phys_out->paddr1 = bus_.DramBase() + static_cast<uint64_t>(host_addr - dram_base_host);
          phys_out->len1 = size;
          phys_out->paddr2 = 0ULL;
          phys_out->len2 = 0U;
        }
        return true;
      }
    }

    const TranslateResult res = walker_.Translate(cpu, csrs, vaddr, AccessType::STORE, size);
    if (!res.ok) {
      SetTrap(cpu, res.fault);
      return false;
    }

    uint8_t buf[8] = {};
    std::memcpy(buf, &val, size);
    if (!WritePhysBytes(res.paddr, size, buf)) {
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
      return false;
    }

    const bool can_install_tlb = !IsPageWatchedForData(csrs, vaddr, eff_priv, /*is_write=*/true) &&
                                 csrs.CheckPmpPageUniform(res.paddr, eff_priv, csr::kPmpW);
    HandleStoreTlbAndSmc(vaddr, res.paddr, use_tlb, can_install_tlb, res.is_napot);
    if (phys_out != nullptr) {
      phys_out->paddr1 = res.paddr;
      phys_out->len1 = size;
      phys_out->paddr2 = 0ULL;
      phys_out->len2 = 0U;
    }
    return true;
  }

  // Cross-page store: resolve both pages and verify PMP + physical mappings
  // BEFORE committing any A/D updates, payload bytes, or code-page
  // invalidations so a fault on the second page leaves guest state cleanly
  // unmodified with `tval == vaddr2`.
  const size_t first_len = static_cast<size_t>(kPageSize - page_offset);
  const size_t second_len = size - first_len;
  const uint64_t vaddr2 = vaddr + first_len;

  PageWalkResult walk1{};
  PageWalkResult walk2{};
  while (true) {
    walk1 =
        walker_.Walk(cpu, csrs, vaddr, WalkAccessPolicy::STORE, vaddr,
                     ExceptionCode::STORE_AMO_PAGE_FAULT, ExceptionCode::STORE_AMO_ACCESS_FAULT);
    if (!walk1.translate.ok) {
      SetTrap(cpu, walk1.translate.fault);
      return false;
    }
    if (!csrs.CheckPmpRange(walk1.translate.paddr, first_len, eff_priv, csr::kPmpW) ||
        !bus_.IsPhysMapped(walk1.translate.paddr, first_len)) {
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
      return false;
    }

    walk2 =
        walker_.Walk(cpu, csrs, vaddr2, WalkAccessPolicy::STORE, vaddr2,
                     ExceptionCode::STORE_AMO_PAGE_FAULT, ExceptionCode::STORE_AMO_ACCESS_FAULT);
    if (!walk2.translate.ok) {
      SetTrap(cpu, walk2.translate.fault);
      return false;
    }
    if (!csrs.CheckPmpRange(walk2.translate.paddr, second_len, eff_priv, csr::kPmpW) ||
        !bus_.IsPhysMapped(walk2.translate.paddr, second_len)) {
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr2));
      return false;
    }

    // Precheck S-mode PMP write permission and physical reachability for BOTH
    // PTEs BEFORE committing either A/D update so a fault on page 2's PTE
    // never leaves page 1's PTE A/D bits prematurely mutated.
    if (walk1.needs_ad_write &&
        (!csrs.CheckPmpRange(walk1.pte_addr, 8ULL, PrivMode::SUPERVISOR, csr::kPmpW) ||
         !bus_.IsPhysMapped(walk1.pte_addr, 8U))) {
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
      return false;
    }
    if (walk2.needs_ad_write &&
        (!csrs.CheckPmpRange(walk2.pte_addr, 8ULL, PrivMode::SUPERVISOR, csr::kPmpW) ||
         !bus_.IsPhysMapped(walk2.pte_addr, 8U))) {
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr2));
      return false;
    }

    const bool same_pte =
        walk1.needs_ad_write && walk2.needs_ad_write && (walk1.pte_addr == walk2.pte_addr);
    bool retry_walk = false;
    if (!walker_.CommitAdUpdate(csrs, walk1, retry_walk)) {
      if (retry_walk) {
        continue;
      }
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
      return false;
    }
    if (!same_pte && !walker_.CommitAdUpdate(csrs, walk2, retry_walk)) {
      if (retry_walk) {
        continue;
      }
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr2));
      return false;
    }
    break;
  }

  uint8_t buf[8] = {};
  std::memcpy(buf, &val, size);
  if (!WritePhysBytes(walk1.translate.paddr, first_len, buf)) {
    SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
    return false;
  }
  if (!WritePhysBytes(walk2.translate.paddr, second_len, buf + first_len)) {
    SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr2));
    return false;
  }

  const bool can_install_1 = !IsPageWatchedForData(csrs, vaddr, eff_priv, /*is_write=*/true) &&
                             csrs.CheckPmpPageUniform(walk1.translate.paddr, eff_priv, csr::kPmpW);
  const bool can_install_2 = !IsPageWatchedForData(csrs, vaddr2, eff_priv, /*is_write=*/true) &&
                             csrs.CheckPmpPageUniform(walk2.translate.paddr, eff_priv, csr::kPmpW);
  HandleStoreTlbAndSmc(vaddr, walk1.translate.paddr, use_tlb, can_install_1,
                       walk1.translate.is_napot);
  HandleStoreTlbAndSmc(vaddr2, walk2.translate.paddr, use_tlb, can_install_2,
                       walk2.translate.is_napot);
  if (phys_out != nullptr) {
    phys_out->paddr1 = walk1.translate.paddr;
    phys_out->len1 = static_cast<uint8_t>(first_len);
    phys_out->paddr2 = walk2.translate.paddr;
    phys_out->len2 = static_cast<uint8_t>(second_len);
  }
  return true;
}

bool Mmu::CboZero(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint64_t* paddr_out) {
  const uint64_t vaddr_base = vaddr & ~csr::kCacheBlockMask;
  const bool use_tlb = SyncTlbContext(cpu, csrs, AccessType::STORE);
  const PrivMode eff_priv = ResolveEffectivePriv(cpu, csrs, AccessType::STORE);

  // Fast path: SoftTLB `write_tag` hit guarantees valid writable non-code DRAM
  // with uniform page-wide PMP write permission.
  if (use_tlb) {
    const SoftTlbEntry& entry = tlb_.EntryFor(vaddr_base);
    if (tlb_.LoadWriteTagAtomic(vaddr_base) == (vaddr_base & ~kPageMask)) {
      const uintptr_t host_addr = static_cast<uintptr_t>(vaddr_base) + entry.host_addend;
      ZeroDramCacheBlockRelaxed(reinterpret_cast<uint8_t*>(host_addr));

      if (paddr_out != nullptr) {
        const uintptr_t dram_base_host =
            reinterpret_cast<uintptr_t>(bus_.DramHostPtr(bus_.DramBase(), 0));
        *paddr_out = bus_.DramBase() + static_cast<uint64_t>(host_addr - dram_base_host);
      }
      return true;
    }
  }

  // Slow path: full paged translation + 64-byte PMP write check (`AccessType::STORE`
  // enforces `W` and updates `A`/`D`), preserving the exact `rs1` operand as `tval`.
  const TranslateResult res =
      walker_.Translate(cpu, csrs, vaddr_base, AccessType::STORE, csr::kCacheBlockSize);
  if (!res.ok) {
    TrapCause fault = res.fault;
    fault.tval = vaddr;
    SetTrap(cpu, fault);
    return false;
  }

  // Per RISC-V CMO Spec §2.3, memory regions that do not support cache-block
  // zeroing (non-DRAM MMIO or unmapped gaps) raise `STORE_AMO_ACCESS_FAULT`.
  uint8_t* dram_ptr = bus_.DramHostPtr(res.paddr, csr::kCacheBlockSize);
  if (dram_ptr == nullptr) {
    SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
    return false;
  }

  ZeroDramCacheBlockRelaxed(dram_ptr);
  const bool can_install_tlb =
      !IsPageWatchedForData(csrs, vaddr_base, eff_priv, /*is_write=*/true) &&
      csrs.CheckPmpPageUniform(res.paddr, eff_priv, csr::kPmpW);
  HandleStoreTlbAndSmc(vaddr_base, res.paddr, use_tlb, can_install_tlb, res.is_napot);

  if (paddr_out != nullptr) {
    *paddr_out = res.paddr;
  }
  return true;
}

bool Mmu::CheckCboM(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, bool require_write) const {
  const std::optional<TrapCause> fault = walker_.CheckCboM(cpu, csrs, vaddr, require_write);
  if (fault.has_value()) {
    SetTrap(cpu, *fault);
    return false;
  }
  return true;
}

}  // namespace prism
