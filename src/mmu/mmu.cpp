// =============================================================================
// mmu/mmu.cpp — RISC-V Sv39 Virtual Memory MMU & Cross-Page Access Engine
// =============================================================================

#include "mmu/mmu.hpp"

#include <cstring>
#include <utility>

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
constexpr uint64_t kPteReservedMask = ~((uint64_t{1} << 54) - 1ULL);
constexpr uint64_t kSatpPpnMask = kPtePpnMask;

// Sv39 canonical VA requires bits [63:39] to equal bit 38 (all 0s or all 1s
// across bits [63:38]).
constexpr uint64_t kSv39SignBitsMask = ~((uint64_t{1} << 38) - 1ULL);

constexpr bool is_valid_access_size(uint8_t size) noexcept {
    return size == 1 || size == 2 || size == 4 || size == 8;
}

// Selects the largest valid bus transaction width (`8`, `4`, `2`, `1`) that
// fits within `rem` bytes so 64-bit MMIO reads/writes remain atomic.
constexpr uint8_t max_bus_chunk(size_t rem) noexcept {
    return (rem >= 8U) ? 8U : ((rem >= 4U) ? 4U : ((rem >= 2U) ? 2U : 1U));
}

constexpr TrapCause page_fault_for(AccessType type, uint64_t vaddr) noexcept {
    switch (type) {
        case AccessType::Fetch:
            return TrapCause::exception(ExceptionCode::InstructionPageFault, vaddr);
        case AccessType::Load:
            return TrapCause::exception(ExceptionCode::LoadPageFault, vaddr);
        case AccessType::Store:
            return TrapCause::exception(ExceptionCode::StoreAmoPageFault, vaddr);
    }
    return TrapCause::exception(ExceptionCode::LoadPageFault, vaddr);
}

constexpr TrapCause access_fault_for(AccessType type, uint64_t vaddr) noexcept {
    switch (type) {
        case AccessType::Fetch:
            return TrapCause::exception(ExceptionCode::InstructionAccessFault, vaddr);
        case AccessType::Load:
            return TrapCause::exception(ExceptionCode::LoadAccessFault, vaddr);
        case AccessType::Store:
            return TrapCause::exception(ExceptionCode::StoreAmoAccessFault, vaddr);
    }
    return TrapCause::exception(ExceptionCode::LoadAccessFault, vaddr);
}

void set_trap(CpuState& cpu, const TrapCause& fault) noexcept {
    cpu.trap_pending = true;
    cpu.pending_trap = fault;
}

PrivMode resolve_effective_priv(const CpuState& cpu, const CsrBank& csrs,
                                AccessType type) noexcept {
    // `mstatus.MPRV` affects explicit loads/stores from M-mode only; instruction
    // fetches ALWAYS execute under `cpu.priv`.
    if (type == AccessType::Fetch || cpu.priv != PrivMode::Machine) {
        return cpu.priv;
    }

    const uint64_t mstatus = csrs.mstatus();
    if ((mstatus & csr::kMstatusMprv) == 0ULL) {
        return PrivMode::Machine;
    }

    const uint64_t mpp = (mstatus & csr::kMstatusMppMask) >> csr::kMstatusMppShift;
    if (mpp == static_cast<uint64_t>(PrivMode::Machine)) {
        return PrivMode::Machine;
    }
    if (mpp == static_cast<uint64_t>(PrivMode::Supervisor) && csrs.isa().has_supervisor()) {
        return PrivMode::Supervisor;
    }
    return csrs.isa().has_user() ? PrivMode::User : PrivMode::Machine;
}

constexpr bool is_canonical_sv39_vaddr(uint64_t vaddr) noexcept {
    const uint64_t sign_bits = vaddr & kSv39SignBitsMask;
    return sign_bits == 0ULL || sign_bits == kSv39SignBitsMask;
}

}  // namespace

Mmu::Mmu(AddressSpace& bus, SoftTlb& tlb, std::function<void(uint64_t paddr)> on_code_page_write)
    : bus_(bus), tlb_(tlb), on_code_page_write_(std::move(on_code_page_write)) {}

Mmu::WalkResult Mmu::walk_sv39(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                               AccessType type) const {
    const PrivMode eff_priv = resolve_effective_priv(cpu, csrs, type);
    const uint64_t satp = csrs.satp();
    const uint64_t mode = satp >> csr::kSatpModeShift;

    if (eff_priv == PrivMode::Machine || mode == csr::kSatpModeBare) {
        return WalkResult{TranslateResult{true, vaddr, {}}, 0, 0, false};
    }

    if (mode != csr::kSatpModeSv39 || !is_canonical_sv39_vaddr(vaddr)) {
        return WalkResult{TranslateResult{false, 0, page_fault_for(type, vaddr)}, 0, 0, false};
    }

    const uint64_t sstatus = csrs.sstatus();
    const bool sum = (sstatus & csr::kSstatusSum) != 0ULL;
    const bool mxr = (sstatus & csr::kSstatusMxr) != 0ULL;

    uint64_t table_paddr = (satp & kSatpPpnMask) << kPageShift;

    for (int level = 2; level >= 0; --level) {
        const uint64_t vpn =
            (vaddr >> (kPageShift + (static_cast<uint64_t>(level) * 9ULL))) & 0x1FFULL;
        const uint64_t pte_addr = table_paddr + (vpn * 8ULL);

        uint64_t pte = 0;
        if (!bus_.read_phys(pte_addr, 8, pte)) {
            return WalkResult{TranslateResult{false, 0, access_fault_for(type, vaddr)}, 0, 0,
                              false};
        }

        // Invalid PTE (`V == 0`), reserved `R=0 && W=1`, or non-zero reserved bits
        // `[63:54]` immediately raise a page fault.
        if ((pte & kPteV) == 0ULL || ((pte & kPteR) == 0ULL && (pte & kPteW) != 0ULL) ||
            (pte & kPteReservedMask) != 0ULL) {
            return WalkResult{TranslateResult{false, 0, page_fault_for(type, vaddr)}, 0, 0, false};
        }

        const uint64_t ppn = (pte >> kPtePpnShift) & kPtePpnMask;
        const bool is_leaf = (pte & (kPteR | kPteX)) != 0ULL;
        if (!is_leaf) {
            if (level == 0) {
                return WalkResult{TranslateResult{false, 0, page_fault_for(type, vaddr)}, 0, 0,
                                  false};
            }
            table_paddr = ppn << kPageShift;
            continue;
        }

        // Privilege check against `PTE.U` and `sstatus.SUM`:
        // - U-mode requires `U == 1`.
        // - S-mode can never fetch from a `U == 1` page, and can only load/store
        //   a `U == 1` page when `sstatus.SUM == 1`.
        const bool user_page = (pte & kPteU) != 0ULL;
        if (eff_priv == PrivMode::User && !user_page) {
            return WalkResult{TranslateResult{false, 0, page_fault_for(type, vaddr)}, 0, 0, false};
        }
        if (eff_priv == PrivMode::Supervisor && user_page && (type == AccessType::Fetch || !sum)) {
            return WalkResult{TranslateResult{false, 0, page_fault_for(type, vaddr)}, 0, 0, false};
        }

        // Operation permission check (`R`, `W`, `X`, and `sstatus.MXR` for X->R).
        bool perm_ok = false;
        switch (type) {
            case AccessType::Fetch:
                perm_ok = (pte & kPteX) != 0ULL;
                break;
            case AccessType::Load:
                perm_ok = (pte & kPteR) != 0ULL || (mxr && (pte & kPteX) != 0ULL);
                break;
            case AccessType::Store:
                perm_ok = (pte & kPteW) != 0ULL;
                break;
        }
        if (!perm_ok) {
            return WalkResult{TranslateResult{false, 0, page_fault_for(type, vaddr)}, 0, 0, false};
        }

        // Misaligned superpage check: `ppn[0]` must be 0 at level 1 (2 MiB), and
        // `ppn[1:0]` must be 0 at level 2 (1 GiB).
        const uint64_t low_ppn_bits = static_cast<uint64_t>(level) * 9ULL;
        const uint64_t ppn_align_mask = (uint64_t{1} << low_ppn_bits) - 1ULL;
        if ((ppn & ppn_align_mask) != 0ULL) {
            return WalkResult{TranslateResult{false, 0, page_fault_for(type, vaddr)}, 0, 0, false};
        }

        const uint64_t page_offset_mask = (uint64_t{1} << (kPageShift + low_ppn_bits)) - 1ULL;
        const uint64_t paddr =
            ((ppn << kPageShift) & ~page_offset_mask) | (vaddr & page_offset_mask);

        // Hardware A/D update plan (applied only after all permission/alignment checks pass).
        const uint64_t required_ad = kPteA | ((type == AccessType::Store) ? kPteD : 0ULL);
        const bool needs_ad_write = (pte & required_ad) != required_ad;
        return WalkResult{TranslateResult{true, paddr, {}}, pte_addr, pte | required_ad,
                          needs_ad_write};
    }

    return WalkResult{TranslateResult{false, 0, page_fault_for(type, vaddr)}, 0, 0, false};
}

bool Mmu::commit_ad_update(const WalkResult& walk) {
    if (!walk.needs_ad_write) {
        return true;
    }
    if (!bus_.write_phys(walk.pte_addr, 8, walk.updated_pte)) {
        return false;
    }
    if (bus_.is_code_page(walk.pte_addr) && on_code_page_write_) {
        on_code_page_write_(walk.pte_addr & ~kPageMask);
    }
    return true;
}

TranslateResult Mmu::translate(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                               AccessType type) {
    const WalkResult walk = walk_sv39(cpu, csrs, vaddr, type);
    if (!walk.translate.ok) {
        return walk.translate;
    }

    if (!commit_ad_update(walk)) {
        return TranslateResult{false, 0, access_fault_for(type, vaddr)};
    }

    return walk.translate;
}

bool Mmu::sync_tlb_context(const CpuState& cpu, const CsrBank& csrs, AccessType type) noexcept {
    const uint64_t satp = csrs.satp();
    const PrivMode data_priv = resolve_effective_priv(cpu, csrs, AccessType::Load);

    // Under `MPRV == 1` in M-mode with `MPP < M` and Sv39 enabled, instruction
    // fetches still run in M-mode Bare while `SoftTlb` caches `MPP`'s Sv39 data
    // mappings; bypass `SoftTlb` on fetch rather than colliding on `host_addend`.
    if (type == AccessType::Fetch && cpu.priv == PrivMode::Machine &&
        data_priv != PrivMode::Machine && (satp >> csr::kSatpModeShift) == csr::kSatpModeSv39) {
        return false;
    }

    const uint64_t sstatus = csrs.sstatus();
    const TlbContext current{
        satp, data_priv, (sstatus & csr::kSstatusSum) != 0ULL, (sstatus & csr::kSstatusMxr) != 0ULL,
        true,
    };

    if (!cached_context_.valid) {
        cached_context_ = current;
    } else if (current != cached_context_) {
        tlb_.flush_all();
        cached_context_ = current;
    }

    return true;
}

bool Mmu::read_phys_bytes(uint64_t paddr, size_t len, uint8_t* dst) {
    if (const uint8_t* dram_ptr = bus_.dram_host_ptr(paddr, len)) {
        std::memcpy(dst, dram_ptr, len);
        return true;
    }

    if (!bus_.is_phys_mapped(paddr, len)) {
        return false;
    }

    size_t done = 0;
    while (done < len) {
        const uint8_t chunk = max_bus_chunk(len - done);
        uint64_t val = 0;
        if (!bus_.read_phys(paddr + done, chunk, val)) {
            return false;
        }
        std::memcpy(dst + done, &val, chunk);
        done += chunk;
    }

    return true;
}

bool Mmu::write_phys_bytes(uint64_t paddr, size_t len, const uint8_t* src) {
    if (uint8_t* dram_ptr = bus_.dram_host_ptr(paddr, len)) {
        std::memcpy(dram_ptr, src, len);
        return true;
    }

    if (!bus_.is_phys_mapped(paddr, len)) {
        return false;
    }

    size_t done = 0;
    while (done < len) {
        const uint8_t chunk = max_bus_chunk(len - done);
        uint64_t val = 0;
        std::memcpy(&val, src + done, chunk);
        if (!bus_.write_phys(paddr + done, chunk, val)) {
            return false;
        }
        done += chunk;
    }

    return true;
}

bool Mmu::read_single_page_slice(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len,
                                 AccessType type, uint8_t* dst) {
    const bool use_tlb = sync_tlb_context(cpu, csrs, type);
    const uint64_t page_vaddr = vaddr & ~kPageMask;

    if (use_tlb) {
        const SoftTlbEntry& slot = tlb_.entry_for(vaddr);
        const uint64_t tag = (type == AccessType::Fetch) ? slot.exec_tag : slot.read_tag;
        if (tag == page_vaddr) {
            const uintptr_t host_addr = static_cast<uintptr_t>(vaddr) + slot.host_addend;
            std::memcpy(dst, reinterpret_cast<const void*>(host_addr), len);
            return true;
        }
    }

    const TranslateResult res = translate(cpu, csrs, vaddr, type);
    if (!res.ok) {
        set_trap(cpu, res.fault);
        return false;
    }

    if (!read_phys_bytes(res.paddr, len, dst)) {
        set_trap(cpu, access_fault_for(type, vaddr));
        return false;
    }

    if (use_tlb) {
        if (uint8_t* page_host = bus_.dram_host_ptr(res.paddr & ~kPageMask, kPageSize)) {
            if (type == AccessType::Fetch) {
                tlb_.install_exec(vaddr, page_host);
            } else {
                tlb_.install_read(vaddr, page_host);
            }
        }
    }

    return true;
}

bool Mmu::read_mem(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size,
                   AccessType type, uint64_t& out) {
    if (!is_valid_access_size(size)) {
        set_trap(cpu, access_fault_for(type, vaddr));
        return false;
    }

    uint8_t buf[8] = {};
    const uint64_t page_offset = vaddr & kPageMask;
    if (page_offset + size <= kPageSize) {
        if (!read_single_page_slice(cpu, csrs, vaddr, size, type, buf)) {
            return false;
        }
    } else {
        const size_t first_len = static_cast<size_t>(kPageSize - page_offset);
        const size_t second_len = size - first_len;
        const uint64_t vaddr2 = vaddr + first_len;

        if (!read_single_page_slice(cpu, csrs, vaddr, first_len, type, buf)) {
            return false;
        }
        if (!read_single_page_slice(cpu, csrs, vaddr2, second_len, type, buf + first_len)) {
            return false;
        }
    }

    uint64_t value = 0;
    std::memcpy(&value, buf, size);
    out = value;
    return true;
}

void Mmu::handle_store_tlb_and_smc(uint64_t vaddr, uint64_t paddr, bool use_tlb) {
    if (bus_.is_code_page(paddr)) {
        // Code pages MUST NEVER have a `write_tag` installed in SoftTLB so every
        // write continues hitting this invalidation hook.
        if (use_tlb) {
            tlb_.invalidate_write_tag(vaddr);
        }
        if (on_code_page_write_) {
            on_code_page_write_(paddr & ~kPageMask);
        }
        return;
    }

    if (use_tlb) {
        if (uint8_t* page_host = bus_.dram_host_ptr(paddr & ~kPageMask, kPageSize)) {
            tlb_.install_write(vaddr, page_host);
        }
    }
}

bool Mmu::load(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t& out) {
    return read_mem(cpu, csrs, vaddr, size, AccessType::Load, out);
}

bool Mmu::fetch(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t& out) {
    return read_mem(cpu, csrs, vaddr, size, AccessType::Fetch, out);
}

bool Mmu::store(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t val) {
    if (!is_valid_access_size(size)) {
        set_trap(cpu, access_fault_for(AccessType::Store, vaddr));
        return false;
    }

    const bool use_tlb = sync_tlb_context(cpu, csrs, AccessType::Store);
    const uint64_t page_offset = vaddr & kPageMask;

    if (page_offset + size <= kPageSize) {
        const uint64_t page_vaddr = vaddr & ~kPageMask;
        if (use_tlb) {
            const SoftTlbEntry& slot = tlb_.entry_for(vaddr);
            if (slot.write_tag == page_vaddr) {
                const uintptr_t host_addr = static_cast<uintptr_t>(vaddr) + slot.host_addend;
                std::memcpy(reinterpret_cast<void*>(host_addr), &val, size);
                return true;
            }
        }

        const TranslateResult res = translate(cpu, csrs, vaddr, AccessType::Store);
        if (!res.ok) {
            set_trap(cpu, res.fault);
            return false;
        }

        uint8_t buf[8] = {};
        std::memcpy(buf, &val, size);
        if (!write_phys_bytes(res.paddr, size, buf)) {
            set_trap(cpu, access_fault_for(AccessType::Store, vaddr));
            return false;
        }

        handle_store_tlb_and_smc(vaddr, res.paddr, use_tlb);
        return true;
    }

    // Cross-page store: resolve both pages and check physical mappings BEFORE
    // committing any payload bytes or code-page invalidations so a fault on the
    // second page leaves guest state cleanly unmodified with `tval == vaddr2`.
    const size_t first_len = static_cast<size_t>(kPageSize - page_offset);
    const size_t second_len = size - first_len;
    const uint64_t vaddr2 = vaddr + first_len;

    const WalkResult walk1 = walk_sv39(cpu, csrs, vaddr, AccessType::Store);
    if (!walk1.translate.ok) {
        set_trap(cpu, walk1.translate.fault);
        return false;
    }
    if (!bus_.is_phys_mapped(walk1.translate.paddr, first_len)) {
        set_trap(cpu, access_fault_for(AccessType::Store, vaddr));
        return false;
    }

    const WalkResult walk2 = walk_sv39(cpu, csrs, vaddr2, AccessType::Store);
    if (!walk2.translate.ok) {
        set_trap(cpu, walk2.translate.fault);
        return false;
    }
    if (!bus_.is_phys_mapped(walk2.translate.paddr, second_len)) {
        set_trap(cpu, access_fault_for(AccessType::Store, vaddr2));
        return false;
    }

    if (!commit_ad_update(walk1)) {
        set_trap(cpu, access_fault_for(AccessType::Store, vaddr));
        return false;
    }
    if (!commit_ad_update(walk2)) {
        set_trap(cpu, access_fault_for(AccessType::Store, vaddr2));
        return false;
    }

    uint8_t buf[8] = {};
    std::memcpy(buf, &val, size);
    if (!write_phys_bytes(walk1.translate.paddr, first_len, buf)) {
        set_trap(cpu, access_fault_for(AccessType::Store, vaddr));
        return false;
    }
    if (!write_phys_bytes(walk2.translate.paddr, second_len, buf + first_len)) {
        set_trap(cpu, access_fault_for(AccessType::Store, vaddr2));
        return false;
    }

    handle_store_tlb_and_smc(vaddr, walk1.translate.paddr, use_tlb);
    handle_store_tlb_and_smc(vaddr2, walk2.translate.paddr, use_tlb);
    return true;
}

}  // namespace prism
