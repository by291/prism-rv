// =============================================================================
// mmu/page_table_walker.cpp — RISC-V Sv39/Sv48/Sv57 Page-Table Walker
// =============================================================================

#include "mmu/page_table_walker.hpp"

#include <atomic>
#include <cstdint>
#include <optional>

namespace prism {
namespace {

// Sv39/Sv48/Sv57 PTE field masks and bit positions (RISC-V Privileged Spec §4.4–§4.6).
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
constexpr uint64_t kSatpPpnMask = kPtePpnMask;

// Decoded result of a leaf Sv39/Sv48/Sv57 PTE after validating `Svpbmt`,
// `Svnapot`, reserved bits `[60:54]`, and superpage PPN alignment.
struct LeafPteDecode {
  bool ok = false;
  uint64_t paddr = 0;
  bool is_napot = false;
};

// Shared leaf-PTE upper-bit and physical-address decoder ensuring `Svpbmt` and
// `Svnapot` validation is uniform across memory ops, `Zicbom`, and debug walks.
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

  // Standard 4 KiB / superpage alignment check (`ppn[level-1:0]` must be 0).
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

// Atomically reads an 8-byte Sv39/Sv48/Sv57 PTE from DRAM so concurrent
// `CommitAdUpdate` CAS writes on other harts never cause a C++20 data race.
bool ReadPteAtomic(AddressSpace& bus, uint64_t pte_addr, uint64_t& out_pte) {
  if (uint8_t* ptr = bus.DramHostPtr(pte_addr, 8U)) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7ULL) == 0ULL) {
      out_pte = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(ptr))
                    .load(std::memory_order_acquire);
      return true;
    }
  }
  return bus.ReadPhys(pte_addr, 8U, out_pte);
}

constexpr uint8_t PmpPermFor(AccessType access) noexcept {
  switch (access) {
    case AccessType::FETCH:
      return csr::kPmpX;
    case AccessType::LOAD:
      return csr::kPmpR;
    case AccessType::STORE:
      return csr::kPmpW;
  }
  return csr::kPmpR;
}

constexpr WalkAccessPolicy WalkPolicyFor(AccessType access) noexcept {
  switch (access) {
    case AccessType::FETCH:
      return WalkAccessPolicy::FETCH;
    case AccessType::LOAD:
      return WalkAccessPolicy::LOAD;
    case AccessType::STORE:
      return WalkAccessPolicy::STORE;
  }
  return WalkAccessPolicy::LOAD;
}

constexpr ExceptionCode PageFaultCodeFor(AccessType access) noexcept {
  switch (access) {
    case AccessType::FETCH:
      return ExceptionCode::INSTRUCTION_PAGE_FAULT;
    case AccessType::LOAD:
      return ExceptionCode::LOAD_PAGE_FAULT;
    case AccessType::STORE:
      return ExceptionCode::STORE_AMO_PAGE_FAULT;
  }
  return ExceptionCode::LOAD_PAGE_FAULT;
}

constexpr ExceptionCode AccessFaultCodeFor(AccessType access) noexcept {
  switch (access) {
    case AccessType::FETCH:
      return ExceptionCode::INSTRUCTION_ACCESS_FAULT;
    case AccessType::LOAD:
      return ExceptionCode::LOAD_ACCESS_FAULT;
    case AccessType::STORE:
      return ExceptionCode::STORE_AMO_ACCESS_FAULT;
  }
  return ExceptionCode::LOAD_ACCESS_FAULT;
}

PrivMode EffectivePrivForPolicy(const CpuState& cpu, const CsrBank& csrs,
                                WalkAccessPolicy policy) noexcept {
  // Debugger translations inspect `cpu.priv` directly without `mstatus.MPRV`,
  // and instruction fetches NEVER honor `mstatus.MPRV`.
  if (policy == WalkAccessPolicy::DEBUG || policy == WalkAccessPolicy::FETCH) {
    return cpu.priv;
  }
  return EffectiveDataPriv(cpu, csrs);
}

}  // namespace

PageTableWalker::PageTableWalker(AddressSpace& bus,
                                 const std::function<void(uint64_t paddr)>& on_code_page_write,
                                 bool smp_mode) noexcept
    : bus_(bus), on_code_page_write_(on_code_page_write), smp_mode_(smp_mode) {}

PageWalkResult PageTableWalker::Walk(const CpuState& cpu, const CsrBank& csrs, Addr vaddr,
                                     WalkAccessPolicy policy, Addr fault_tval,
                                     ExceptionCode page_fault_code,
                                     ExceptionCode access_fault_code) const {
  const PrivMode eff_priv = EffectivePrivForPolicy(cpu, csrs, policy);
  const uint64_t satp = csrs.Satp();
  const uint64_t mode = satp >> csr::kSatpModeShift;

  if (eff_priv == PrivMode::MACHINE || mode == csr::kSatpModeBare) {
    return PageWalkResult{TranslateResult{true, vaddr, {}, false}, 0, 0, 0, false};
  }

  const auto make_page_fault = [&]() noexcept {
    return PageWalkResult{
        TranslateResult{false, 0, TrapCause::Exception(page_fault_code, fault_tval), false}, 0, 0,
        0, false};
  };
  const auto make_access_fault = [&]() noexcept {
    return PageWalkResult{
        TranslateResult{false, 0, TrapCause::Exception(access_fault_code, fault_tval), false}, 0, 0,
        0, false};
  };

  const std::optional<PagedModeGeometry> geom = ResolvePagedMode(mode);
  if (!geom.has_value() || !IsCanonicalPagedVaddr(vaddr, geom->va_bits)) {
    return make_page_fault();
  }

  const bool debug_mode = (policy == WalkAccessPolicy::DEBUG);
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
      return make_access_fault();
    }

    uint64_t pte = 0;
    if (!ReadPteAtomic(bus_, pte_addr, pte)) {
      return make_access_fault();
    }

    // Invalid PTE (`V == 0`) or reserved `R == 0 && W == 1` immediately fault.
    if ((pte & kPteV) == 0ULL || ((pte & kPteR) == 0ULL && (pte & kPteW) != 0ULL)) {
      return make_page_fault();
    }

    const uint64_t ppn = (pte >> kPtePpnShift) & kPtePpnMask;
    const bool is_leaf = (pte & (kPteR | kPteX)) != 0ULL;
    if (!is_leaf) {
      // Non-leaf PTEs must have all upper bits `[63:54]` (`N`, `PBMT`, reserved)
      // equal to 0 and cannot appear at level 0.
      if (level == 0 || (pte & kPteNonLeafReservedMask) != 0ULL) {
        return make_page_fault();
      }
      table_paddr = ppn << kPageShift;
      continue;
    }

    // Validate leaf upper bits (`Svpbmt`, `Svnapot`, reserved `[60:54]`) and
    // resolve the translated physical address.
    const LeafPteDecode decoded = DecodeLeafPte(csrs, pte, ppn, level, vaddr);
    if (!decoded.ok) {
      return make_page_fault();
    }

    // Architectural walks enforce `PTE.U` / `sstatus.SUM` / `sstatus.MXR` and
    // `R`/`W`/`X` permissions; debugger walks bypass permission traps.
    if (!debug_mode) {
      const bool user_page = (pte & kPteU) != 0ULL;
      if (eff_priv == PrivMode::USER && !user_page) {
        return make_page_fault();
      }
      if (eff_priv == PrivMode::SUPERVISOR && user_page &&
          (policy == WalkAccessPolicy::FETCH || !sum)) {
        return make_page_fault();
      }

      const bool can_read = (pte & kPteR) != 0ULL || (mxr && (pte & kPteX) != 0ULL);
      const bool can_write = (pte & kPteW) != 0ULL;
      bool perm_ok = false;
      switch (policy) {
        case WalkAccessPolicy::FETCH:
          perm_ok = (pte & kPteX) != 0ULL;
          break;
        case WalkAccessPolicy::LOAD:
          perm_ok = can_read;
          break;
        case WalkAccessPolicy::STORE:
        case WalkAccessPolicy::CBO_WRITE:
          perm_ok = can_write;
          break;
        case WalkAccessPolicy::CBO_READ_OR_WRITE:
          perm_ok = can_read || can_write;
          break;
        case WalkAccessPolicy::DEBUG:
          perm_ok = true;
          break;
      }
      if (!perm_ok) {
        return make_page_fault();
      }
    }

    // Hardware `A`/`D` updates are skipped for `DEBUG` and `Zicbom` cache-block
    // operations so neither debuggers nor `cbo.{clean,flush,inval}` mutate PTEs.
    if (debug_mode || policy == WalkAccessPolicy::CBO_READ_OR_WRITE ||
        policy == WalkAccessPolicy::CBO_WRITE) {
      return PageWalkResult{TranslateResult{true, decoded.paddr, {}, decoded.is_napot}, pte_addr,
                            pte, 0ULL, false};
    }

    const uint64_t required_ad = kPteA | ((policy == WalkAccessPolicy::STORE) ? kPteD : 0ULL);
    const bool needs_ad_write = (pte & required_ad) != required_ad;
    return PageWalkResult{TranslateResult{true, decoded.paddr, {}, decoded.is_napot}, pte_addr, pte,
                          required_ad, needs_ad_write};
  }

  return make_page_fault();
}

bool PageTableWalker::CommitAdUpdate(const CsrBank& csrs, const PageWalkResult& walk,
                                     bool& retry_walk) const {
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
  if (uint8_t* ptr = bus_.DramHostPtr(walk.pte_addr, 8U)) {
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
    if (!bus_.WritePhys(walk.pte_addr, 8U, walk.original_pte | walk.required_ad)) {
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

TranslateResult PageTableWalker::Translate(const CpuState& cpu, const CsrBank& csrs, Addr vaddr,
                                           AccessType access, uint64_t access_len) const {
  const WalkAccessPolicy policy = WalkPolicyFor(access);
  const PrivMode eff_priv = EffectivePrivForPolicy(cpu, csrs, policy);
  const uint8_t req_perm = PmpPermFor(access);
  const ExceptionCode page_fault = PageFaultCodeFor(access);
  const ExceptionCode access_fault = AccessFaultCodeFor(access);

  while (true) {
    const PageWalkResult walk = Walk(cpu, csrs, vaddr, policy, vaddr, page_fault, access_fault);
    if (!walk.translate.ok) {
      return walk.translate;
    }

    // Check final physical PMP permissions BEFORE committing hardware A/D
    // updates so a PMP-denied access never mutates guest page tables.
    if (!csrs.CheckPmpRange(walk.translate.paddr, access_len, eff_priv, req_perm)) {
      return TranslateResult{false, 0, TrapCause::Exception(access_fault, vaddr), false};
    }

    bool retry_walk = false;
    if (CommitAdUpdate(csrs, walk, retry_walk)) {
      return walk.translate;
    }
    if (!retry_walk) {
      return TranslateResult{false, 0, TrapCause::Exception(access_fault, vaddr), false};
    }
  }
}

std::optional<TrapCause> PageTableWalker::CheckCboM(const CpuState& cpu, const CsrBank& csrs,
                                                    Addr vaddr, bool require_write) const {
  const Addr vaddr_base = vaddr & ~csr::kCacheBlockMask;
  const PrivMode eff_priv = EffectiveDataPriv(cpu, csrs);
  const WalkAccessPolicy policy =
      require_write ? WalkAccessPolicy::CBO_WRITE : WalkAccessPolicy::CBO_READ_OR_WRITE;

  // Per RISC-V CMO Spec §2.3, all `cbo.*` faults report
  // `STORE_AMO_PAGE_FAULT` / `STORE_AMO_ACCESS_FAULT` with `tval = vaddr`,
  // and `cbo.clean`/`flush` (or `CBIE=01` `cbo.inval`) succeed when either
  // read (`R` or `MXR && X`) or write (`W`) permission is granted.
  const PageWalkResult walk =
      Walk(cpu, csrs, vaddr_base, policy, vaddr, ExceptionCode::STORE_AMO_PAGE_FAULT,
           ExceptionCode::STORE_AMO_ACCESS_FAULT);
  if (!walk.translate.ok) {
    return walk.translate.fault;
  }

  const uint8_t pmp_perm =
      require_write ? csr::kPmpW : static_cast<uint8_t>(csr::kPmpR | csr::kPmpW);
  const bool any_perm = !require_write;
  if (!csrs.CheckPmpRange(walk.translate.paddr, csr::kCacheBlockSize, eff_priv, pmp_perm,
                          any_perm) ||
      !bus_.IsPhysMapped(walk.translate.paddr, csr::kCacheBlockSize)) {
    return TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr);
  }

  return std::nullopt;
}

}  // namespace prism
