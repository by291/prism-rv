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

uint64_t ialign_mask(const IsaConfig& isa) noexcept {
    return isa.has(IsaExt::C) ? ~uint64_t{1} : ~uint64_t{3};
}

void set_bit(uint64_t& word, uint64_t mask, bool enabled) noexcept {
    if (enabled) {
        word |= mask;
    } else {
        word &= ~mask;
    }
}

uint64_t compute_trap_pc(uint64_t tvec, const TrapCause& trap) noexcept {
    const uint64_t base = tvec & ~uint64_t{3};
    const uint64_t mode = tvec & uint64_t{3};

    // RISC-V Privileged Spec §3.1.7: Vectored mode (1) adds `4 * cause` only for
    // asynchronous interrupts; synchronous exceptions always jump to `BASE`.
    if (trap.is_interrupt && mode == 1ULL) {
        return base + (4ULL * trap.code);
    }

    return base;
}

std::optional<TrapCause> pick_highest_priority_irq(uint64_t irq_mask) noexcept {
    // Priority order mandated by RISC-V Privileged Spec §3.1.9:
    // MEI (11) > MSI (3) > MTI (7) > SEI (9) > SSI (1) > STI (5).
    static constexpr std::array<InterruptCode, 6> kPriorityOrder = {
        InterruptCode::MachineExternal,    InterruptCode::MachineSoftware,
        InterruptCode::MachineTimer,       InterruptCode::SupervisorExternal,
        InterruptCode::SupervisorSoftware, InterruptCode::SupervisorTimer,
    };

    for (const InterruptCode irq : kPriorityOrder) {
        const uint64_t bit = uint64_t{1} << static_cast<uint64_t>(irq);
        if ((irq_mask & bit) != 0) {
            return TrapCause::interrupt(irq);
        }
    }

    return std::nullopt;
}

}  // namespace

void take_trap(CpuState& cpu, CsrBank& csrs, const TrapCause& trap) {
    // Architectural state cleanup on trap boundary (RISC-V Spec §8.2).
    cpu.reservation_valid = false;
    cpu.reservation_paddr = 0;
    cpu.trap_pending = false;

    const uint64_t pc_mask = ialign_mask(csrs.isa());

    // Traps from M-mode never delegate down to S-mode; M-mode `ecall` (11) is
    // also non-delegatable (`medeleg` bit 11 is hardwired 0).
    const uint64_t deleg_reg = trap.is_interrupt ? csrs.mideleg_ : csrs.medeleg_;
    const bool delegated = csrs.isa().has_supervisor() && cpu.priv != PrivMode::Machine &&
                           trap.code < 64 && ((deleg_reg >> trap.code) & uint64_t{1}) != 0;

    if (delegated) {
        csrs.sepc_ = cpu.pc & pc_mask;
        csrs.scause_ = trap.encoded_cause();
        csrs.stval_ = trap.is_interrupt ? 0ULL : trap.tval;

        // Update `sstatus` view inside `mstatus`: `SPP = prev_priv`, `SPIE = SIE`, `SIE = 0`.
        uint64_t mstatus = csrs.mstatus_;
        set_bit(mstatus, csr::kMstatusSpp, cpu.priv == PrivMode::Supervisor);
        set_bit(mstatus, csr::kMstatusSpie, (mstatus & csr::kMstatusSie) != 0);
        mstatus &= ~csr::kMstatusSie;
        csrs.mstatus_ = mstatus;

        cpu.priv = PrivMode::Supervisor;
        cpu.pc = compute_trap_pc(csrs.stvec_, trap);
        return;
    }

    csrs.mepc_ = cpu.pc & pc_mask;
    csrs.mcause_ = trap.encoded_cause();
    csrs.mtval_ = trap.is_interrupt ? 0ULL : trap.tval;

    // Update `mstatus`: `MPP = prev_priv`, `MPIE = MIE`, `MIE = 0`.
    uint64_t mstatus = csrs.mstatus_;
    mstatus = (mstatus & ~csr::kMstatusMppMask) |
              (static_cast<uint64_t>(cpu.priv) << csr::kMstatusMppShift);
    set_bit(mstatus, csr::kMstatusMpie, (mstatus & csr::kMstatusMie) != 0);
    mstatus &= ~csr::kMstatusMie;
    csrs.mstatus_ = mstatus;

    cpu.priv = PrivMode::Machine;
    cpu.pc = compute_trap_pc(csrs.mtvec_, trap);
}

bool exec_mret(CpuState& cpu, CsrBank& csrs) {
    if (cpu.priv != PrivMode::Machine) {
        return false;
    }

    uint64_t mstatus = csrs.mstatus_;
    const uint64_t mpp_raw = (mstatus & csr::kMstatusMppMask) >> csr::kMstatusMppShift;

    PrivMode next_priv = PrivMode::User;
    if (mpp_raw == static_cast<uint64_t>(PrivMode::Machine)) {
        next_priv = PrivMode::Machine;
    } else if (mpp_raw == static_cast<uint64_t>(PrivMode::Supervisor) &&
               csrs.isa().has_supervisor()) {
        next_priv = PrivMode::Supervisor;
    } else if (mpp_raw == static_cast<uint64_t>(PrivMode::User) && csrs.isa().has_user()) {
        next_priv = PrivMode::User;
    } else {
        next_priv = csrs.isa().has_user() ? PrivMode::User : PrivMode::Machine;
    }

    // Restore `MIE = MPIE`, set `MPIE = 1`, and reset `MPP` to lowest supported mode.
    set_bit(mstatus, csr::kMstatusMie, (mstatus & csr::kMstatusMpie) != 0);
    mstatus |= csr::kMstatusMpie;

    const uint64_t reset_mpp = csrs.isa().has_user() ? static_cast<uint64_t>(PrivMode::User)
                                                     : static_cast<uint64_t>(PrivMode::Machine);
    mstatus = (mstatus & ~csr::kMstatusMppMask) | (reset_mpp << csr::kMstatusMppShift);

    // RISC-V Privileged Spec §3.1.6.1: returning to a privilege mode < M clears `MPRV`.
    if (next_priv != PrivMode::Machine) {
        mstatus &= ~csr::kMstatusMprv;
    }
    csrs.mstatus_ = mstatus;

    cpu.pc = csrs.mepc_ & ialign_mask(csrs.isa());
    cpu.priv = next_priv;
    cpu.reservation_valid = false;
    cpu.reservation_paddr = 0;
    return true;
}

bool exec_sret(CpuState& cpu, CsrBank& csrs) {
    if (!csrs.isa().has_supervisor() ||
        (cpu.priv != PrivMode::Machine && cpu.priv != PrivMode::Supervisor)) {
        return false;
    }

    // `mstatus.TSR == 1` traps `SRET` only when executing in S-mode.
    if (cpu.priv == PrivMode::Supervisor && (csrs.mstatus_ & csr::kMstatusTsr) != 0) {
        return false;
    }

    uint64_t mstatus = csrs.mstatus_;
    const PrivMode next_priv =
        ((mstatus & csr::kMstatusSpp) != 0) ? PrivMode::Supervisor : PrivMode::User;

    // Restore `SIE = SPIE`, set `SPIE = 1`, set `SPP = 0` (U-mode), and clear `MPRV`.
    set_bit(mstatus, csr::kMstatusSie, (mstatus & csr::kMstatusSpie) != 0);
    mstatus |= csr::kMstatusSpie;
    mstatus &= ~csr::kMstatusSpp;
    mstatus &= ~csr::kMstatusMprv;
    csrs.mstatus_ = mstatus;

    cpu.pc = csrs.sepc_ & ialign_mask(csrs.isa());
    cpu.priv = next_priv;
    cpu.reservation_valid = false;
    cpu.reservation_paddr = 0;
    return true;
}

std::optional<TrapCause> check_pending_interrupt(const CpuState& cpu, const CsrBank& csrs) {
    const uint64_t pending = csrs.effective_mip() & csrs.mie();
    if (pending == 0) {
        return std::nullopt;
    }

    const uint64_t mstatus = csrs.mstatus();
    const uint64_t mideleg = csrs.mideleg();

    // M-mode (non-delegated) interrupts are globally enabled in U/S-mode, and in
    // M-mode when `mstatus.MIE == 1`. They strictly outrank delegated S-mode IRQs.
    const bool m_enabled = (cpu.priv != PrivMode::Machine) || ((mstatus & csr::kMstatusMie) != 0);
    if (m_enabled) {
        if (const auto m_irq = pick_highest_priority_irq(pending & ~mideleg)) {
            return m_irq;
        }
    }

    // S-mode (delegated) interrupts are globally enabled in U-mode, enabled in
    // S-mode when `sstatus.SIE == 1`, and never taken while executing in M-mode.
    if (csrs.isa().has_supervisor() && cpu.priv != PrivMode::Machine) {
        const bool s_enabled = (cpu.priv == PrivMode::User) || ((mstatus & csr::kMstatusSie) != 0);
        if (s_enabled) {
            if (const auto s_irq = pick_highest_priority_irq(pending & mideleg)) {
                return s_irq;
            }
        }
    }

    return std::nullopt;
}

}  // namespace prism
