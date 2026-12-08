// =============================================================================
// mmu/mmu.cpp — RISC-V Sv39 Virtual Memory MMU & Cross-Page Access Engine
// =============================================================================

#include "mmu/mmu.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "mmu/dram_atomic.hpp"

namespace prism {
namespace {

// Sv39 PTE field masks and bit positions (RISC-V Privileged Spec §4.4.1).
constexpr uint64_t kPteV = uint64_t{1} << 0;
constexpr uint64_t kPteR = uint64_t{1} << 1;
constexpr uint64_t kPteW = uint64_t{1} << 2;
constexpr uint64_t kPteX = uint64_t{1} << 3;
constexpr uint64_t kPteU = uint64_t{1} << 4;
constexpr uint64_t kPteA = uint64_t{1} << 6;
constexpr uint64_t kPteD = uint64_t{1} << 7;

constexpr uint64_t kPtePpnShift = 10;
constexpr uint64_t kPtePpnMask = (uint64_t{1} << 44) - 1ULL;
constexpr uint64_t kPteNonLeafReservedMask = ~((uint64_t{1} << 54) - 1ULL);
constexpr uint64_t kPteLeafReservedMask = uint64_t{0x7F} << 54;  // Bits `[60:54]`.
constexpr uint64_t kPtePbmtShift = 61;
constexpr uint64_t kPtePbmtMask = uint64_t{3} << kPtePbmtShift;  // Bits `[62:61]`.
constexpr uint64_t kPteNapotBit = uint64_t{1} << 63;             // Bit `63` (`N`).
constexpr uint64_t kSvnapot64KMask = 0xFULL;
constexpr uint64_t kSvnapot64KTag = 0x8ULL;  // `PPN[3:0] == 0b1000` -> 64 KiB NAPOT.
constexpr uint64_t kSvnapot64KOffsetMask = 0xFFFFULL;
constexpr size_t kSvnapot64KPages = 16U;
constexpr uint64_t kSatpPpnMask = kPtePpnMask;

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

// Decoded result of a leaf Sv39/Sv48/Sv57 PTE after validating `Svpbmt`,
// `Svnapot`, reserved bits `[60:54]`, and superpage PPN alignment.
struct LeafPteDecode {
  bool ok = false;
  uint64_t paddr = 0;
  bool is_napot = false;
};

// Shared leaf-PTE upper-bit and physical-address decoder used by both
// `Mmu::WalkPagedCore` and `Mmu::CheckCboM` so `Svpbmt` / `Svnapot` validation
// never drifts between memory ops and cache-management ops.
LeafPteDecode DecodeLeafPte(const CsrBank& csrs, uint64_t pte, uint64_t ppn, int level,
                            uint64_t vaddr) noexcept {
  // Bits `[60:54]` are always reserved on leaf PTEs.
  if ((pte & kPteLeafReservedMask) != 0ULL) {
    return {};
  }

  // `Svpbmt` (`PTE[62:61]`): `0 = PMA`, `1 = NC`, `2 = IO`, `3 = Reserved`.
  // Non-zero PBMT is legal only when `IsaExt::SVPBMT` is enabled,
  // `menvcfg.PBMTE == 1`, and `PBMT != 3`.
  const uint64_t pbmt = (pte & kPtePbmtMask) >> kPtePbmtShift;
  if (pbmt != 0ULL) {
    if (!csrs.Isa().Has(IsaExt::SVPBMT) || (csrs.Menvcfg() & csr::kMenvcfgPbmte) == 0ULL ||
        pbmt == 3ULL) {
      return {};
    }
  }

  // `Svnapot` (`PTE[63]`): only level-0 leaf PTEs with `PPN[3:0] == 0b1000`
  // (64 KiB contiguous NAPOT block) are defined; all other `N == 1` encodings
  // are reserved and raise a Page Fault.
  if ((pte & kPteNapotBit) != 0ULL) {
    if (!csrs.Isa().Has(IsaExt::SVNAPOT) || level != 0 ||
        (ppn & kSvnapot64KMask) != kSvnapot64KTag) {
      return {};
    }

    const uint64_t paddr =
        ((ppn & ~kSvnapot64KMask) << kPageShift) | (vaddr & kSvnapot64KOffsetMask);
    return LeafPteDecode{.ok = true, .paddr = paddr, .is_napot = true};
  }

  // Standard 4 KiB / superpage misaligned check (`ppn[level-1:0]` must be 0).
  const uint64_t low_ppn_bits = static_cast<uint64_t>(level) * 9ULL;
  const uint64_t ppn_align_mask = (uint64_t{1} << low_ppn_bits) - 1ULL;
  if ((ppn & ppn_align_mask) != 0ULL) {
    return {};
  }

  const uint64_t page_offset_mask = (uint64_t{1} << (kPageShift + low_ppn_bits)) - 1ULL;
  const uint64_t paddr = ((ppn << kPageShift) & ~page_offset_mask) | (vaddr & page_offset_mask);
  return LeafPteDecode{.ok = true, .paddr = paddr, .is_napot = false};
}

// Page-table geometry for supported paged `satp.MODE` encodings (`Sv39`/`Sv48`/`Sv57`).
struct PagedModeGeometry {
  int root_level = 0;    // 2 for Sv39 (3 levels), 3 for Sv48 (4 levels), 4 for Sv57 (5 levels).
  uint32_t va_bits = 0;  // 39, 48, or 57 canonical virtual address bits.
};

constexpr std::optional<PagedModeGeometry> ResolvePagedMode(uint64_t satp_mode) noexcept {
  switch (satp_mode) {
    case csr::kSatpModeSv39:
      return PagedModeGeometry{.root_level = 2, .va_bits = 39U};
    case csr::kSatpModeSv48:
      return PagedModeGeometry{.root_level = 3, .va_bits = 48U};
    case csr::kSatpModeSv57:
      return PagedModeGeometry{.root_level = 4, .va_bits = 57U};
    default:
      return std::nullopt;
  }
}

// Canonical VA check for Sv39/Sv48/Sv57: bits `[63:va_bits]` must all equal
// bit `va_bits - 1` (equivalently, bits `[63:va_bits - 1]` are all 0s or all 1s).
constexpr bool IsCanonicalPagedVaddr(uint64_t vaddr, uint32_t va_bits) noexcept {
  const uint64_t sign_mask = ~((uint64_t{1} << (va_bits - 1U)) - 1ULL);
  const uint64_t sign_bits = vaddr & sign_mask;
  return sign_bits == 0ULL || sign_bits == sign_mask;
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

constexpr TrapCause PageFaultFor(AccessType type, uint64_t vaddr) noexcept {
  switch (type) {
    case AccessType::FETCH:
      return TrapCause::Exception(ExceptionCode::INSTRUCTION_PAGE_FAULT, vaddr);
    case AccessType::LOAD:
      return TrapCause::Exception(ExceptionCode::LOAD_PAGE_FAULT, vaddr);
    case AccessType::STORE:
      return TrapCause::Exception(ExceptionCode::STORE_AMO_PAGE_FAULT, vaddr);
  }
  return TrapCause::Exception(ExceptionCode::LOAD_PAGE_FAULT, vaddr);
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

// Atomically reads an 8-byte Sv39/Sv48/Sv57 PTE from DRAM so concurrent
// `CommitAdUpdate` CAS writes on other harts never cause a C++20 data race.
bool ReadPteAtomic(AddressSpace& bus, uint64_t pte_addr, uint64_t& out_pte) {
  if (uint8_t* ptr = bus.DramHostPtr(pte_addr, 8)) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7ULL) == 0ULL) {
      out_pte = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(ptr))
                    .load(std::memory_order_acquire);
      return true;
    }
  }
  return bus.ReadPhys(pte_addr, 8, out_pte);
}

}  // namespace

Mmu::Mmu(AddressSpace& bus, SoftTlb& tlb, std::function<void(uint64_t paddr)> on_code_page_write,
         bool smp_mode)
    : bus_(bus),
      tlb_(tlb),
      on_code_page_write_(std::move(on_code_page_write)),
      smp_mode_(smp_mode) {}

Mmu::WalkResult Mmu::WalkPagedCore(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                                   AccessType type, bool debug_mode) const {
  // Debugger translations (`debug_mode == true`) inspect `cpu.priv` directly
  // without applying `mstatus.MPRV` data-privilege overrides.
  const PrivMode eff_priv = debug_mode ? cpu.priv : ResolveEffectivePriv(cpu, csrs, type);
  const uint64_t satp = csrs.Satp();
  const uint64_t mode = satp >> csr::kSatpModeShift;

  if (eff_priv == PrivMode::MACHINE || mode == csr::kSatpModeBare) {
    return WalkResult{TranslateResult{true, vaddr, {}, false}, 0, 0, 0, false};
  }

  const std::optional<PagedModeGeometry> geom = ResolvePagedMode(mode);
  if (!geom.has_value() || !IsCanonicalPagedVaddr(vaddr, geom->va_bits)) {
    return WalkResult{TranslateResult{false, 0, PageFaultFor(type, vaddr), false}, 0, 0, 0, false};
  }

  const uint64_t sstatus = csrs.Sstatus();
  const bool sum = (sstatus & csr::kSstatusSum) != 0ULL;
  const bool mxr = (sstatus & csr::kSstatusMxr) != 0ULL;

  uint64_t table_paddr = (satp & kSatpPpnMask) << kPageShift;

  for (int level = geom->root_level; level >= 0; --level) {
    const uint64_t vpn = (vaddr >> (kPageShift + (static_cast<uint64_t>(level) * 9ULL))) & 0x1FFULL;
    const uint64_t pte_addr = table_paddr + (vpn * 8ULL);

    // Per RISC-V Privileged Spec §3.7.1, implicit page-table reads are checked
    // against PMP using S-mode privilege; failure raises an Access Fault.
    if (!debug_mode && !csrs.CheckPmpRange(pte_addr, 8ULL, PrivMode::SUPERVISOR, csr::kPmpR)) {
      return WalkResult{TranslateResult{false, 0, AccessFaultFor(type, vaddr), false}, 0, 0, 0,
                        false};
    }

    uint64_t pte = 0;
    if (!ReadPteAtomic(bus_, pte_addr, pte)) {
      return WalkResult{TranslateResult{false, 0, AccessFaultFor(type, vaddr), false}, 0, 0, 0,
                        false};
    }

    // Invalid PTE (`V == 0`) or reserved `R == 0 && W == 1` immediately fault.
    if ((pte & kPteV) == 0ULL || ((pte & kPteR) == 0ULL && (pte & kPteW) != 0ULL)) {
      return WalkResult{TranslateResult{false, 0, PageFaultFor(type, vaddr), false}, 0, 0, 0,
                        false};
    }

    const uint64_t ppn = (pte >> kPtePpnShift) & kPtePpnMask;
    const bool is_leaf = (pte & (kPteR | kPteX)) != 0ULL;
    if (!is_leaf) {
      // Non-leaf PTEs must have all upper bits `[63:54]` (`N`, `PBMT`, reserved)
      // equal to 0 and cannot appear at level 0.
      if (level == 0 || (pte & kPteNonLeafReservedMask) != 0ULL) {
        return WalkResult{TranslateResult{false, 0, PageFaultFor(type, vaddr), false}, 0, 0, 0,
                          false};
      }
      table_paddr = ppn << kPageShift;
      continue;
    }

    // Validate leaf upper bits (`Svpbmt`, `Svnapot`, reserved `[60:54]`) and
    // resolve the translated physical address.
    const LeafPteDecode decoded = DecodeLeafPte(csrs, pte, ppn, level, vaddr);
    if (!decoded.ok) {
      return WalkResult{TranslateResult{false, 0, PageFaultFor(type, vaddr), false}, 0, 0, 0,
                        false};
    }

    // Architectural walks enforce `PTE.U` / `sstatus.SUM` / `sstatus.MXR` and
    // `R`/`W`/`X` permissions; debugger walks bypass permission traps.
    if (!debug_mode) {
      const bool user_page = (pte & kPteU) != 0ULL;
      if (eff_priv == PrivMode::USER && !user_page) {
        return WalkResult{TranslateResult{false, 0, PageFaultFor(type, vaddr), false}, 0, 0, 0,
                          false};
      }
      if (eff_priv == PrivMode::SUPERVISOR && user_page && (type == AccessType::FETCH || !sum)) {
        return WalkResult{TranslateResult{false, 0, PageFaultFor(type, vaddr), false}, 0, 0, 0,
                          false};
      }

      bool perm_ok = false;
      switch (type) {
        case AccessType::FETCH:
          perm_ok = (pte & kPteX) != 0ULL;
          break;
        case AccessType::LOAD:
          perm_ok = (pte & kPteR) != 0ULL || (mxr && (pte & kPteX) != 0ULL);
          break;
        case AccessType::STORE:
          perm_ok = (pte & kPteW) != 0ULL;
          break;
      }
      if (!perm_ok) {
        return WalkResult{TranslateResult{false, 0, PageFaultFor(type, vaddr), false}, 0, 0, 0,
                          false};
      }
    }

    // Hardware A/D update plan (disabled in `debug_mode` so debuggers never
    // mutate guest page tables).
    if (debug_mode) {
      return WalkResult{TranslateResult{true, decoded.paddr, {}, decoded.is_napot}, pte_addr, pte,
                        0ULL, false};
    }

    const uint64_t required_ad = kPteA | ((type == AccessType::STORE) ? kPteD : 0ULL);
    const bool needs_ad_write = (pte & required_ad) != required_ad;
    return WalkResult{TranslateResult{true, decoded.paddr, {}, decoded.is_napot}, pte_addr, pte,
                      required_ad, needs_ad_write};
  }

  return WalkResult{TranslateResult{false, 0, PageFaultFor(type, vaddr), false}, 0, 0, 0, false};
}

Mmu::WalkResult Mmu::WalkPaged(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                               AccessType type) const {
  return WalkPagedCore(cpu, csrs, vaddr, type, /*debug_mode=*/false);
}

bool Mmu::CommitAdUpdate(const CsrBank& csrs, const WalkResult& walk, bool& retry_walk) {
  retry_walk = false;
  if (!walk.needs_ad_write) {
    return true;
  }

  // Implicit hardware A/D PTE writes are checked against PMP at S-mode privilege.
  if (!csrs.CheckPmpRange(walk.pte_addr, 8ULL, PrivMode::SUPERVISOR, csr::kPmpW)) {
    return false;
  }

  bool did_write = false;
  bool used_atomic_cas = false;
  if (uint8_t* ptr = bus_.DramHostPtr(walk.pte_addr, 8)) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7ULL) == 0ULL) {
      used_atomic_cas = true;
      // Atomic CAS preserves concurrent A/D updates from other harts while
      // forcing a full page-table re-walk if the OS concurrently mutated V/PPN
      // or permission bits on the same PTE.
      std::atomic_ref<uint64_t> pte_atom(*reinterpret_cast<uint64_t*>(ptr));
      constexpr uint64_t kAdMask = kPteA | kPteD;
      uint64_t expected = walk.original_pte;

      while (true) {
        if ((expected & ~kAdMask) != (walk.original_pte & ~kAdMask)) {
          retry_walk = true;
          return false;
        }
        if ((expected & walk.required_ad) == walk.required_ad) {
          break;
        }
        const uint64_t desired = expected | walk.required_ad;
        if (pte_atom.compare_exchange_weak(expected, desired, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
          did_write = true;
          break;
        }
      }
    }
  }

  if (!used_atomic_cas) {
    if (!bus_.WritePhys(walk.pte_addr, 8, walk.original_pte | walk.required_ad)) {
      return false;
    }
    did_write = true;
  }

  if (did_write) {
    if (smp_mode_) {
      // Dekker SMP ordering partner to `SmpCoordinator::MarkHartCodePage`:
      // publish the hardware A/D PTE write BEFORE inspecting `code_page_harts_`
      // across a `seq_cst` fence so a peer hart compiling code on the PTE page
      // either observes the updated PTE or has its code-page marker observed
      // here and receives an SMC invalidation.
      std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    if (bus_.IsCodePage(walk.pte_addr) && on_code_page_write_) {
      on_code_page_write_(walk.pte_addr & ~kPageMask);
    }
  }
  return true;
}

TranslateResult Mmu::Translate(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                               AccessType type, size_t access_len) {
  const PrivMode eff_priv = ResolveEffectivePriv(cpu, csrs, type);
  const uint8_t req_perm = PmpPermFor(type);

  while (true) {
    const WalkResult walk = WalkPaged(cpu, csrs, vaddr, type);
    if (!walk.translate.ok) {
      return walk.translate;
    }

    // Check final physical PMP permissions BEFORE committing hardware A/D
    // updates so a PMP-denied access never mutates guest page tables.
    if (!csrs.CheckPmpRange(walk.translate.paddr, access_len, eff_priv, req_perm)) {
      return TranslateResult{false, 0, AccessFaultFor(type, vaddr), false};
    }

    bool retry_walk = false;
    if (CommitAdUpdate(csrs, walk, retry_walk)) {
      return walk.translate;
    }
    if (!retry_walk) {
      return TranslateResult{false, 0, AccessFaultFor(type, vaddr), false};
    }
  }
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

bool Mmu::ReadPhysBytes(uint64_t paddr, size_t len, uint8_t* dst, bool peek) const {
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
    const bool ok =
        peek ? bus_.PeekPhys(paddr + done, chunk, val) : bus_.ReadPhys(paddr + done, chunk, val);
    if (!ok) {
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

  const TranslateResult res = Translate(cpu, csrs, vaddr, type, len);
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
  const WalkResult walk = WalkPagedCore(cpu, csrs, vaddr, AccessType::LOAD, /*debug_mode=*/true);
  if (!walk.translate.ok) {
    return std::nullopt;
  }

  return walk.translate.paddr;
}

bool Mmu::DebugRead(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len,
                    uint8_t* dst) const {
  if (len == 0U) {
    return true;
  }
  if (dst == nullptr || vaddr > std::numeric_limits<uint64_t>::max() - (len - 1U)) {
    return false;
  }

  size_t done = 0;
  while (done < len) {
    const uint64_t cur_va = vaddr + done;
    const size_t page_rem = static_cast<size_t>(kPageSize - (cur_va & kPageMask));
    const size_t chunk = std::min(len - done, page_rem);

    const auto paddr = TranslateDebug(cpu, csrs, cur_va);
    if (!paddr.has_value()) {
      return false;
    }

    if (!ReadPhysBytes(*paddr, chunk, dst + done, /*peek=*/true)) {
      return false;
    }

    done += chunk;
  }

  return true;
}

bool Mmu::DebugWrite(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len,
                     const uint8_t* src) {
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

  // Phase 1: Validate every 4 KiB page translation and physical mapping up front
  // so a fault on a later page never leaves partial bytes committed.
  std::vector<DebugWriteSlice> slices;
  size_t done = 0;
  while (done < len) {
    const uint64_t cur_va = vaddr + done;
    const size_t page_rem = static_cast<size_t>(kPageSize - (cur_va & kPageMask));
    const size_t chunk = std::min(len - done, page_rem);

    const auto paddr = TranslateDebug(cpu, csrs, cur_va);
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

  // Phase 2: Commit validated slices via `WritePhysBytes` and invalidate any
  // touched JIT code pages.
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

bool Mmu::ReadTranslatedPhys(uint64_t paddr, uint8_t size, uint64_t& out) {
  if (!IsValidAccessSize(size)) {
    return false;
  }

  uint8_t buf[8] = {};
  if (!ReadPhysBytes(paddr, size, buf, /*peek=*/false)) {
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

    const TranslateResult res = Translate(cpu, csrs, vaddr, AccessType::STORE, size);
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

  WalkResult walk1{};
  WalkResult walk2{};
  while (true) {
    walk1 = WalkPaged(cpu, csrs, vaddr, AccessType::STORE);
    if (!walk1.translate.ok) {
      SetTrap(cpu, walk1.translate.fault);
      return false;
    }
    if (!csrs.CheckPmpRange(walk1.translate.paddr, first_len, eff_priv, csr::kPmpW) ||
        !bus_.IsPhysMapped(walk1.translate.paddr, first_len)) {
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
      return false;
    }

    walk2 = WalkPaged(cpu, csrs, vaddr2, AccessType::STORE);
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
    if (!CommitAdUpdate(csrs, walk1, retry_walk)) {
      if (retry_walk) {
        continue;
      }
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
      return false;
    }
    if (!same_pte && !CommitAdUpdate(csrs, walk2, retry_walk)) {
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
      Translate(cpu, csrs, vaddr_base, AccessType::STORE, csr::kCacheBlockSize);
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
  const uint64_t vaddr_base = vaddr & ~csr::kCacheBlockMask;
  const PrivMode eff_priv = ResolveEffectivePriv(cpu, csrs, AccessType::STORE);
  const uint64_t satp = csrs.Satp();
  const uint64_t mode = satp >> csr::kSatpModeShift;
  const uint8_t pmp_perm =
      require_write ? csr::kPmpW : static_cast<uint8_t>(csr::kPmpR | csr::kPmpW);
  const bool any_perm = !require_write;

  // Bare / M-mode: verify PMP permission and physical reachability of the
  // 64-byte cache block.
  if (eff_priv == PrivMode::MACHINE || mode == csr::kSatpModeBare) {
    if (!csrs.CheckPmpRange(vaddr_base, csr::kCacheBlockSize, eff_priv, pmp_perm, any_perm) ||
        !bus_.IsPhysMapped(vaddr_base, csr::kCacheBlockSize)) {
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
      return false;
    }
    return true;
  }

  // Paged walk: per RISC-V CMO Spec §2.3, ALL `cbo.*` faults report
  // `STORE_AMO_PAGE_FAULT` / `STORE_AMO_ACCESS_FAULT` with `tval = vaddr`,
  // and `cbo.clean`/`flush` (or `CBIE=01` `cbo.inval`) succeed when EITHER
  // read (`R` or `MXR && X`) OR write (`W`) permission is granted.
  const std::optional<PagedModeGeometry> geom = ResolvePagedMode(mode);
  if (!geom.has_value() || !IsCanonicalPagedVaddr(vaddr_base, geom->va_bits)) {
    SetTrap(cpu, PageFaultFor(AccessType::STORE, vaddr));
    return false;
  }

  const uint64_t sstatus = csrs.Sstatus();
  const bool sum = (sstatus & csr::kSstatusSum) != 0ULL;
  const bool mxr = (sstatus & csr::kSstatusMxr) != 0ULL;
  uint64_t table_paddr = (satp & kSatpPpnMask) << kPageShift;

  for (int level = geom->root_level; level >= 0; --level) {
    const uint64_t vpn =
        (vaddr_base >> (kPageShift + (static_cast<uint64_t>(level) * 9ULL))) & 0x1FFULL;
    const uint64_t pte_addr = table_paddr + (vpn * 8ULL);

    if (!csrs.CheckPmpRange(pte_addr, 8ULL, PrivMode::SUPERVISOR, csr::kPmpR)) {
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
      return false;
    }

    uint64_t pte = 0;
    if (!ReadPteAtomic(bus_, pte_addr, pte)) {
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
      return false;
    }

    if ((pte & kPteV) == 0ULL || ((pte & kPteR) == 0ULL && (pte & kPteW) != 0ULL)) {
      SetTrap(cpu, PageFaultFor(AccessType::STORE, vaddr));
      return false;
    }

    const uint64_t ppn = (pte >> kPtePpnShift) & kPtePpnMask;
    const bool is_leaf = (pte & (kPteR | kPteX)) != 0ULL;
    if (!is_leaf) {
      if (level == 0 || (pte & kPteNonLeafReservedMask) != 0ULL) {
        SetTrap(cpu, PageFaultFor(AccessType::STORE, vaddr));
        return false;
      }
      table_paddr = ppn << kPageShift;
      continue;
    }

    const LeafPteDecode decoded = DecodeLeafPte(csrs, pte, ppn, level, vaddr_base);
    if (!decoded.ok) {
      SetTrap(cpu, PageFaultFor(AccessType::STORE, vaddr));
      return false;
    }

    const bool user_page = (pte & kPteU) != 0ULL;
    if (eff_priv == PrivMode::USER && !user_page) {
      SetTrap(cpu, PageFaultFor(AccessType::STORE, vaddr));
      return false;
    }
    if (eff_priv == PrivMode::SUPERVISOR && user_page && !sum) {
      SetTrap(cpu, PageFaultFor(AccessType::STORE, vaddr));
      return false;
    }

    const bool can_write = (pte & kPteW) != 0ULL;
    const bool can_read = (pte & kPteR) != 0ULL || (mxr && (pte & kPteX) != 0ULL);
    if (require_write ? !can_write : !(can_read || can_write)) {
      SetTrap(cpu, PageFaultFor(AccessType::STORE, vaddr));
      return false;
    }

    if (!csrs.CheckPmpRange(decoded.paddr, csr::kCacheBlockSize, eff_priv, pmp_perm, any_perm) ||
        !bus_.IsPhysMapped(decoded.paddr, csr::kCacheBlockSize)) {
      SetTrap(cpu, AccessFaultFor(AccessType::STORE, vaddr));
      return false;
    }

    return true;
  }

  SetTrap(cpu, PageFaultFor(AccessType::STORE, vaddr));
  return false;
}

}  // namespace prism
