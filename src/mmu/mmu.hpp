// =============================================================================
// mmu/mmu.hpp — RISC-V Sv39 Virtual Memory MMU & Cross-Page Access Engine
// =============================================================================
//
// Implements RISC-V Sv39 3-level address translation (`translate`), SoftTLB-
// accelerated `load`/`store`/`fetch`, precise cross-page unaligned access
// splitting, MMIO passthrough, and self-modifying code (SMC) page tracking:
//
// Sv39 VIRTUAL ADDRESS & PTE BIT LAYOUT (RISC-V Privileged Spec §4.4):
//   - Virtual Address (39-bit canonical):
//       [63:39] Sign-extension of bit 38 (MUST all match bit 38, else PageFault)
//       [38:30] VPN[2] (9 bits, Level 2 root / 1 GiB gigapage index)
//       [29:21] VPN[1] (9 bits, Level 1 / 2 MiB megapage index)
//       [20:12] VPN[0] (9 bits, Level 0 / 4 KiB page index)
//       [11:0]  Page offset (12 bits)
//   - Page Table Entry (64-bit):
//       [63:54] Reserved (MUST be 0; non-zero triggers PageFault)
//       [53:10] 44-bit PPN (`PPN[2]`=[53:28], `PPN[1]`=[27:19], `PPN[0]`=[18:10])
//       [9:8]   RSW (ignored by hardware)
//       [7]     D (Dirty)    [6] A (Accessed)  [5] G (Global)   [4] U (User)
//       [3]     X (Execute)  [2] W (Write)     [1] R (Read)     [0] V (Valid)
//
// ARCHITECTURAL INVARIANTS:
// 1. Hardware `A`/`D` updates follow QEMU's default Sv39 hardware A/D behavior:
//    once all checks (`V`, `R/W/X`, `U`/`SUM`/`MXR`, superpage alignment,
//    reserved bits) pass, `A` (and `D` on `Store`) are written back to guest
//    DRAM PTEs if not already set.
// 2. Effective privilege honors `mstatus.MPRV == 1` (`MPP`) for `Load`/`Store`,
//    while `Fetch` ALWAYS uses `cpu.priv` (`MPRV` never applies to fetches).
// 3. Cross-page accesses (`(vaddr & 0xFFF) + size > 0x1000`) split cleanly
//    across both virtual pages; both translations and physical bounds are
//    verified before committing `Store` bytes so a second-page fault never
//    leaves partial writes and reports `tval == second_page_vaddr`.
// 4. Guest RAM pages marked via `bus.is_code_page(paddr)` NEVER receive a
//    SoftTLB `write_tag`; stores into them invoke `on_code_page_write(page)`.
// =============================================================================

#pragma once

#include <cstdint>
#include <functional>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "mmu/address_space.hpp"
#include "mmu/soft_tlb.hpp"

namespace prism {

// Memory operation class governing Sv39 permission checks and fault codes.
enum class AccessType : uint8_t {
    Fetch,
    Load,
    Store,
};

// Output of a single-page virtual-to-physical translation (`Mmu::translate`).
struct TranslateResult {
    bool ok = false;
    uint64_t paddr = 0;
    TrapCause fault{};
};

// RISC-V Sv39 MMU coordinating `AddressSpace`, `SoftTlb`, and SMC callbacks.
class Mmu {
public:
    Mmu(AddressSpace& bus, SoftTlb& tlb,
        std::function<void(uint64_t paddr)> on_code_page_write = {});

    // Translates `vaddr` under current architectural state (`cpu.priv`, `satp`,
    // `mstatus.MPRV`/`MPP`, `sstatus.SUM`/`MXR`), performing hardware `A`/`D`
    // PTE updates when required. Does not populate `SoftTlb` or set `cpu.trap_pending`.
    TranslateResult translate(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                              AccessType type);

    // Performs a `size`-byte (`1`, `2`, `4`, or `8`) guest load, store, or
    // instruction fetch, splitting across 4 KiB page boundaries when unaligned.
    // On failure, sets `cpu.trap_pending = true` and `cpu.pending_trap` and
    // returns `false`.
    bool load(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t& out);
    bool store(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t val);
    bool fetch(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t& out);

private:
    struct TlbContext {
        uint64_t satp = 0;
        PrivMode data_priv = PrivMode::Machine;
        bool sum = false;
        bool mxr = false;
        bool valid = false;

        bool operator==(const TlbContext&) const = default;
    };

    struct WalkResult {
        TranslateResult translate;
        uint64_t pte_addr = 0;
        uint64_t updated_pte = 0;
        bool needs_ad_write = false;
    };

    WalkResult walk_sv39(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr,
                         AccessType type) const;
    bool commit_ad_update(const WalkResult& walk);

    // Returns `true` when `SoftTlb` applies to this access, flushing `tlb_` if
    // `(satp, effective_data_priv, SUM, MXR)` changed since the prior access.
    bool sync_tlb_context(const CpuState& cpu, const CsrBank& csrs, AccessType type) noexcept;

    bool read_mem(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, AccessType type,
                  uint64_t& out);
    bool read_single_page_slice(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len,
                                AccessType type, uint8_t* dst);

    bool read_phys_bytes(uint64_t paddr, size_t len, uint8_t* dst);
    bool write_phys_bytes(uint64_t paddr, size_t len, const uint8_t* src);
    void handle_store_tlb_and_smc(uint64_t vaddr, uint64_t paddr, bool use_tlb);

    AddressSpace& bus_;
    SoftTlb& tlb_;
    std::function<void(uint64_t paddr)> on_code_page_write_;
    TlbContext cached_context_{};
};

}  // namespace prism
