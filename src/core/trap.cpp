// =============================================================================
// core/trap.cpp — RISC-V Trap Delivery, Return & Interrupt Arbitration
// =============================================================================

#include "core/trap.hpp"

#include <array>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/types.hpp"

namespace prism {
namespace {

uint64_t IalignMask(const IsaConfig& isa) noexcept {
    return isa.Has(IsaExt::C) ? ~uint64_t{1} : ~uint64_t{3};
}

void SetBit(uint64_t& word, uint64_t mask, bool enabled) noexcept {
    if (enabled) {
        word |= mask;
    } else {
        word &= ~mask;
    }
}

uint64_t ComputeTrapPc(uint64_t tvec, const TrapCause& trap) noexcept {
    const uint64_t base = tvec & ~uint64_t{3};
    const uint64_t mode = tvec & uint64_t{3};

    // RISC-V Privileged Spec §3.1.7: Vectored mode (1) adds `4 * cause` only for
    // asynchronous interrupts; synchronous exceptions always jump to `BASE`.
    if (trap.is_interrupt && mode == 1ULL) {
        return base + (4ULL * trap.code);
    }

    return base;
}

std::optional<TrapCause> PickHighestPriorityIrq(uint64_t irq_mask) noexcept {
    // Priority order mandated by RISC-V Privileged Spec §3.1.9:
    // MEI (11) > MSI (3) > MTI (7) > SEI (9) > SSI (1) > STI (5).
    static constexpr std::array<InterruptCode, 6> kPriorityOrder = {
        InterruptCode::MACHINE_EXTERNAL,    InterruptCode::MACHINE_SOFTWARE,
        InterruptCode::MACHINE_TIMER,       InterruptCode::SUPERVISOR_EXTERNAL,
        InterruptCode::SUPERVISOR_SOFTWARE, InterruptCode::SUPERVISOR_TIMER,
    };

    for (const InterruptCode irq : kPriorityOrder) {
        const uint64_t bit = uint64_t{1} << static_cast<uint64_t>(irq);
        if ((irq_mask & bit) != 0) {
            return TrapCause::Interrupt(irq);
        }
    }

    return std::nullopt;
}

}  // namespace

void TakeTrap(CpuState& cpu, CsrBank& csrs, const TrapCause& trap) {
    // Architectural state cleanup on trap boundary (RISC-V Spec §8.2).
    cpu.reservation_valid = false;
    cpu.reservation_paddr = 0;
    cpu.trap_pending = false;

    const uint64_t pc_mask = IalignMask(csrs.Isa());

    // Traps from M-mode never delegate down to S-mode; M-mode `ecall` (11) is
    // also non-delegatable (`medeleg` bit 11 is hardwired 0).
    const uint64_t deleg_reg = trap.is_interrupt ? csrs.mideleg_ : csrs.medeleg_;
    const bool delegated = csrs.Isa().HasSupervisor() && cpu.priv != PrivMode::MACHINE &&
                           trap.code < 64 && ((deleg_reg >> trap.code) & uint64_t{1}) != 0;

    if (delegated) {
        csrs.sepc_ = cpu.pc & pc_mask;
        csrs.scause_ = trap.EncodedCause();
        csrs.stval_ = trap.is_interrupt ? 0ULL : trap.tval;

        // Update `sstatus` view inside `mstatus`: `SPP = prev_priv`, `SPIE = SIE`, `SIE = 0`.
        uint64_t mstatus = csrs.mstatus_;
        SetBit(mstatus, csr::kMstatusSpp, cpu.priv == PrivMode::SUPERVISOR);
        SetBit(mstatus, csr::kMstatusSpie, (mstatus & csr::kMstatusSie) != 0);
        mstatus &= ~csr::kMstatusSie;
        csrs.mstatus_ = mstatus;

        cpu.priv = PrivMode::SUPERVISOR;
        cpu.pc = ComputeTrapPc(csrs.stvec_, trap);
        return;
    }

    csrs.mepc_ = cpu.pc & pc_mask;
    csrs.mcause_ = trap.EncodedCause();
    csrs.mtval_ = trap.is_interrupt ? 0ULL : trap.tval;

    // Update `mstatus`: `MPP = prev_priv`, `MPIE = MIE`, `MIE = 0`.
    uint64_t mstatus = csrs.mstatus_;
    mstatus = (mstatus & ~csr::kMstatusMppMask) |
              (static_cast<uint64_t>(cpu.priv) << csr::kMstatusMppShift);
    SetBit(mstatus, csr::kMstatusMpie, (mstatus & csr::kMstatusMie) != 0);
    mstatus &= ~csr::kMstatusMie;
    csrs.mstatus_ = mstatus;

    cpu.priv = PrivMode::MACHINE;
    cpu.pc = ComputeTrapPc(csrs.mtvec_, trap);
}

bool ExecMret(CpuState& cpu, CsrBank& csrs) {
    if (cpu.priv != PrivMode::MACHINE) {
        return false;
    }

    uint64_t mstatus = csrs.mstatus_;
    const uint64_t mpp_raw = (mstatus & csr::kMstatusMppMask) >> csr::kMstatusMppShift;

    PrivMode next_priv = PrivMode::USER;
    if (mpp_raw == static_cast<uint64_t>(PrivMode::MACHINE)) {
        next_priv = PrivMode::MACHINE;
    } else if (mpp_raw == static_cast<uint64_t>(PrivMode::SUPERVISOR) &&
               csrs.Isa().HasSupervisor()) {
        next_priv = PrivMode::SUPERVISOR;
    } else if (mpp_raw == static_cast<uint64_t>(PrivMode::USER) && csrs.Isa().HasUser()) {
        next_priv = PrivMode::USER;
    } else {
        next_priv = csrs.Isa().HasUser() ? PrivMode::USER : PrivMode::MACHINE;
    }

    // Restore `MIE = MPIE`, set `MPIE = 1`, and reset `MPP` to lowest supported mode.
    SetBit(mstatus, csr::kMstatusMie, (mstatus & csr::kMstatusMpie) != 0);
    mstatus |= csr::kMstatusMpie;

    const uint64_t reset_mpp = csrs.Isa().HasUser() ? static_cast<uint64_t>(PrivMode::USER)
                                                    : static_cast<uint64_t>(PrivMode::MACHINE);
    mstatus = (mstatus & ~csr::kMstatusMppMask) | (reset_mpp << csr::kMstatusMppShift);

    // RISC-V Privileged Spec §3.1.6.1: returning to a privilege mode < M clears `MPRV`.
    if (next_priv != PrivMode::MACHINE) {
        mstatus &= ~csr::kMstatusMprv;
    }
    csrs.mstatus_ = mstatus;

    cpu.pc = csrs.mepc_ & IalignMask(csrs.Isa());
    cpu.priv = next_priv;
    cpu.reservation_valid = false;
    cpu.reservation_paddr = 0;
    return true;
}

bool ExecSret(CpuState& cpu, CsrBank& csrs) {
    if (!csrs.Isa().HasSupervisor() ||
        (cpu.priv != PrivMode::MACHINE && cpu.priv != PrivMode::SUPERVISOR)) {
        return false;
    }

    // `mstatus.TSR == 1` traps `SRET` only when executing in S-mode.
    if (cpu.priv == PrivMode::SUPERVISOR && (csrs.mstatus_ & csr::kMstatusTsr) != 0) {
        return false;
    }

    uint64_t mstatus = csrs.mstatus_;
    const PrivMode next_priv =
        ((mstatus & csr::kMstatusSpp) != 0) ? PrivMode::SUPERVISOR : PrivMode::USER;

    // Restore `SIE = SPIE`, set `SPIE = 1`, set `SPP = 0` (U-mode), and clear `MPRV`.
    SetBit(mstatus, csr::kMstatusSie, (mstatus & csr::kMstatusSpie) != 0);
    mstatus |= csr::kMstatusSpie;
    mstatus &= ~csr::kMstatusSpp;
    mstatus &= ~csr::kMstatusMprv;
    csrs.mstatus_ = mstatus;

    cpu.pc = csrs.sepc_ & IalignMask(csrs.Isa());
    cpu.priv = next_priv;
    cpu.reservation_valid = false;
    cpu.reservation_paddr = 0;
    return true;
}

std::optional<TrapCause> CheckPendingInterrupt(const CpuState& cpu, const CsrBank& csrs) {
    const uint64_t pending = csrs.EffectiveMip() & csrs.Mie();
    if (pending == 0) {
        return std::nullopt;
    }

    const uint64_t mstatus = csrs.Mstatus();
    const uint64_t mideleg = csrs.Mideleg();

    // M-mode (non-delegated) interrupts are globally enabled in U/S-mode, and in
    // M-mode when `mstatus.MIE == 1`. They strictly outrank delegated S-mode IRQs.
    const bool m_enabled = (cpu.priv != PrivMode::MACHINE) || ((mstatus & csr::kMstatusMie) != 0);
    if (m_enabled) {
        if (const auto m_irq = PickHighestPriorityIrq(pending & ~mideleg)) {
            return m_irq;
        }
    }

    // S-mode (delegated) interrupts are globally enabled in U-mode, enabled in
    // S-mode when `sstatus.SIE == 1`, and never taken while executing in M-mode.
    if (csrs.Isa().HasSupervisor() && cpu.priv != PrivMode::MACHINE) {
        const bool s_enabled = (cpu.priv == PrivMode::USER) || ((mstatus & csr::kMstatusSie) != 0);
        if (s_enabled) {
            if (const auto s_irq = PickHighestPriorityIrq(pending & mideleg)) {
                return s_irq;
            }
        }
    }

    return std::nullopt;
}

}  // namespace prism
