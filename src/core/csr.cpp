// =============================================================================
// core/csr.cpp — Extensible RISC-V CSR Registry Implementation
// =============================================================================

#include "core/csr.hpp"

#include <stdexcept>
#include <utility>

namespace prism {
namespace {

// `sstatus` exposes the S-mode subset of `mstatus` (`SIE`, `SPIE`, `SPP`,
// `SUM`, `MXR`, and read-only `UXL`).
constexpr uint64_t kSstatusWriteMask =
    csr::kMstatusSie | csr::kMstatusSpie | csr::kMstatusSpp | csr::kMstatusSum | csr::kMstatusMxr;
constexpr uint64_t kSstatusReadMask = kSstatusWriteMask | csr::kMstatusUxlMask;

// Delegatable exceptions in `medeleg`: synchronous exceptions 0..9, 12, 13, 15.
// Bit 11 (`EnvironmentCallFromM`) and reserved bits 10, 14 are hardwired 0.
constexpr uint64_t kMedelegWritableMask = 0x000000000000B3FFULL;

// Delegatable & supervisor-visible interrupts: `SSIP` (1), `STIP` (5), `SEIP` (9).
constexpr uint64_t kSupervisorIrqMask = csr::kIrqSsip | csr::kIrqStip | csr::kIrqSeip;

// All Phase 1 interrupts supported in `mie` / `mip`: S+M software/timer/external.
constexpr uint64_t kMachineIrqMask =
    kSupervisorIrqMask | csr::kIrqMsip | csr::kIrqMtip | csr::kIrqMeip;

// `pmpcfg*` stores 8 bytes of `(L, reserved[6:5]=0, A[4:3], X, W, R)`.
constexpr uint64_t kPmpcfgWritableMask = 0x9F9F9F9F9F9F9F9FULL;

// RV64 `pmpaddr*` stores 54 address bits `[55:2]` (bits `[63:54]` are WPRI 0).
constexpr uint64_t kPmpaddrMask = (uint64_t{1} << 54) - 1ULL;

bool is_context_changing_csr(uint16_t addr) noexcept {
    switch (addr) {
        case csr::kSatp:
        case csr::kMstatus:
        case csr::kSstatus:
        case csr::kMenvcfg:
        case csr::kStimecmp:
            return true;
        default:
            return false;
    }
}

uint64_t ialign_mask(const IsaConfig& isa) noexcept {
    return isa.has(IsaExt::C) ? ~uint64_t{1} : ~uint64_t{3};
}

uint64_t legalize_tvec(uint64_t val) noexcept {
    // RISC-V Spec §3.1.7: `BASE` is 4-byte aligned; `MODE` supports Direct (0)
    // and Vectored (1). Reserved modes >= 2 are clamped to Direct (0).
    const uint64_t mode = val & uint64_t{3};
    if (mode >= 2ULL) {
        return val & ~uint64_t{3};
    }

    return val;
}

uint64_t write_mstatus_value(uint64_t current, uint64_t written, const IsaConfig& isa) noexcept {
    uint64_t writable_mask = csr::kMstatusMie | csr::kMstatusMpie | csr::kMstatusMprv;
    if (isa.has_supervisor()) {
        writable_mask |= csr::kMstatusSie | csr::kMstatusSpie | csr::kMstatusSpp |
                         csr::kMstatusSum | csr::kMstatusMxr | csr::kMstatusTvm | csr::kMstatusTw |
                         csr::kMstatusTsr;
    }

    // Legalize `MPP` (bits [12:11]): encoding 2 is reserved and must not stick.
    const uint64_t old_mpp = (current & csr::kMstatusMppMask) >> csr::kMstatusMppShift;
    const uint64_t req_mpp = (written & csr::kMstatusMppMask) >> csr::kMstatusMppShift;
    uint64_t new_mpp = old_mpp;
    if (req_mpp == static_cast<uint64_t>(PrivMode::Machine) ||
        (req_mpp == static_cast<uint64_t>(PrivMode::Supervisor) && isa.has_supervisor()) ||
        (req_mpp == static_cast<uint64_t>(PrivMode::User) && isa.has_user())) {
        new_mpp = req_mpp;
    }

    // `UXL` and `SXL` are fixed to `2` (RV64) for implemented privilege modes.
    uint64_t fixed_xlen = 0;
    if (isa.has_user()) {
        fixed_xlen |= uint64_t{2} << csr::kMstatusUxlShift;
    }
    if (isa.has_supervisor()) {
        fixed_xlen |= uint64_t{2} << csr::kMstatusSxlShift;
    }

    return (written & writable_mask) | (new_mpp << csr::kMstatusMppShift) | fixed_xlen;
}

}  // namespace

CsrBank::CsrBank(const IsaConfig& isa) : isa_(isa), misa_(isa.misa_value()) {
    index_by_addr_.fill(-1);

    // Initialize RV64 `UXL = 2` and `SXL = 2` in `mstatus` for supported modes.
    if (isa_.has_user()) {
        mstatus_ |= uint64_t{2} << csr::kMstatusUxlShift;
    }
    if (isa_.has_supervisor()) {
        mstatus_ |= uint64_t{2} << csr::kMstatusSxlShift;
    }

    register_unprivileged_csrs();
    if (isa_.has_supervisor()) {
        register_supervisor_csrs();
    }
    register_machine_csrs();
}

void CsrBank::register_csr(CsrDescriptor desc) {
    if (desc.addr >= kCsrSpaceSize) {
        throw std::invalid_argument("CSR address must be a 12-bit value (< 4096)");
    }

    const int16_t existing = index_by_addr_[desc.addr];
    if (existing >= 0) {
        descriptors_[static_cast<std::size_t>(existing)] = std::move(desc);
        return;
    }

    const auto idx = static_cast<int16_t>(descriptors_.size());
    index_by_addr_[desc.addr] = idx;
    descriptors_.push_back(std::move(desc));
}

const CsrDescriptor* CsrBank::find_descriptor(uint16_t addr) const noexcept {
    if (addr >= kCsrSpaceSize) {
        return nullptr;
    }

    const int16_t idx = index_by_addr_[addr];
    if (idx < 0) {
        return nullptr;
    }

    return &descriptors_[static_cast<std::size_t>(idx)];
}

bool CsrBank::is_dynamic_access_allowed(uint16_t addr, const CpuState& cpu) const noexcept {
    // `satp` access in S-mode traps with illegal instruction when `mstatus.TVM == 1`.
    if (addr == csr::kSatp) {
        if (cpu.priv == PrivMode::Supervisor && (mstatus_ & csr::kMstatusTvm) != 0) {
            return false;
        }

        return true;
    }

    // `stimecmp` access in S-mode requires both `menvcfg.STCE == 1` and `mcounteren.TM == 1`.
    if (addr == csr::kStimecmp) {
        if (cpu.priv == PrivMode::Supervisor) {
            const bool stce_enabled = (menvcfg_ & csr::kMenvcfgStce) != 0;
            const bool tm_enabled = (mcounteren_ & csr::kCounterenTm) != 0;
            return stce_enabled && tm_enabled;
        }

        return true;
    }

    // Unprivileged `cycle` (`0xC00`), `time` (`0xC01`), and `instret` (`0xC02`)
    // are gated by `mcounteren` in S-mode and by both `mcounteren` & `scounteren`
    // in U-mode (RISC-V Privileged Spec §3.1.11 / §4.1.6).
    if (addr == csr::kCycle || addr == csr::kTime || addr == csr::kInstret) {
        const uint64_t bit = uint64_t{1} << (addr - csr::kCycle);
        if (cpu.priv == PrivMode::Supervisor) {
            return (mcounteren_ & bit) != 0;
        }
        if (cpu.priv == PrivMode::User) {
            return (mcounteren_ & bit) != 0 && (scounteren_ & bit) != 0;
        }
    }

    return true;
}

bool CsrBank::can_access(const CsrDescriptor& desc, const CpuState& cpu) const noexcept {
    if (static_cast<uint8_t>(cpu.priv) < static_cast<uint8_t>(desc.min_priv)) {
        return false;
    }

    if (desc.required_ext.has_value() && !isa_.has(*desc.required_ext)) {
        return false;
    }

    return is_dynamic_access_allowed(desc.addr, cpu);
}

CsrResult CsrBank::read(uint16_t addr, const CpuState& cpu) const {
    const CsrDescriptor* desc = find_descriptor(addr);
    if (desc == nullptr || !desc->read || !can_access(*desc, cpu)) {
        return CsrResult{false, 0};
    }

    return CsrResult{true, desc->read(*this, cpu)};
}

bool CsrBank::write(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed) {
    context_changed = false;

    const CsrDescriptor* desc = find_descriptor(addr);
    if (desc == nullptr || desc->read_only || !desc->write || !can_access(*desc, cpu)) {
        return false;
    }

    desc->write(*this, cpu, val);
    context_changed = is_context_changing_csr(addr);
    return true;
}

void CsrBank::set_mtime_source(std::function<uint64_t()> fn) {
    mtime_source_ = std::move(fn);
}

void CsrBank::set_irq_bits(uint64_t mask, bool asserted) {
    if (asserted) {
        hw_irq_pending_ |= mask;
    } else {
        hw_irq_pending_ &= ~mask;
    }
}

uint64_t CsrBank::read_mtime() const {
    return mtime_source_ ? mtime_source_() : 0ULL;
}

bool CsrBank::sstc_timer_active() const noexcept {
    return isa_.has(IsaExt::Sstc) && (menvcfg_ & csr::kMenvcfgStce) != 0;
}

uint64_t CsrBank::effective_mip() const {
    const bool sstc_active = sstc_timer_active();

    // When `Sstc` is active (`menvcfg.STCE == 1`), `STIP` (bit 5) is driven
    // purely by `mtime >= stimecmp` rather than software `mip.STIP`.
    const uint64_t sw_mip = sstc_active ? (mip_ & ~csr::kIrqStip) : mip_;
    uint64_t mip = sw_mip | hw_irq_pending_;

    if (sstc_active && read_mtime() >= stimecmp_) {
        mip |= csr::kIrqStip;
    }

    return mip;
}

uint64_t CsrBank::sstatus() const noexcept {
    return mstatus_ & kSstatusReadMask;
}

void CsrBank::register_unprivileged_csrs() {
    register_csr(CsrDescriptor{
        csr::kCycle,
        PrivMode::User,
        true,
        IsaExt::Zicntr,
        [](const CsrBank& bank, const CpuState& cpu) { return cpu.instret + bank.mcycle_offset_; },
        {},
    });

    register_csr(CsrDescriptor{
        csr::kTime,
        PrivMode::User,
        true,
        IsaExt::Zicntr,
        [](const CsrBank& bank, const CpuState&) { return bank.read_mtime(); },
        {},
    });

    register_csr(CsrDescriptor{
        csr::kInstret,
        PrivMode::User,
        true,
        IsaExt::Zicntr,
        [](const CsrBank&, const CpuState& cpu) { return cpu.instret; },
        {},
    });
}

void CsrBank::register_supervisor_csrs() {
    // Supervisor Trap Setup.
    register_csr(CsrDescriptor{
        csr::kSstatus,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.sstatus(); },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            bank.mstatus_ = (bank.mstatus_ & ~kSstatusWriteMask) | (val & kSstatusWriteMask);
        },
    });

    register_csr(CsrDescriptor{
        csr::kSie,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) {
            return bank.mie_ & bank.mideleg_ & kSupervisorIrqMask;
        },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            const uint64_t writable = bank.mideleg_ & kSupervisorIrqMask;
            bank.mie_ = (bank.mie_ & ~writable) | (val & writable);
        },
    });

    register_csr(CsrDescriptor{
        csr::kStvec,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.stvec_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.stvec_ = legalize_tvec(val); },
    });

    register_csr(CsrDescriptor{
        csr::kScounteren,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.scounteren_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            const uint64_t mask = bank.isa_.has(IsaExt::Zicntr) ? 0x7ULL : 0ULL;
            bank.scounteren_ = val & mask;
        },
    });

    // Supervisor Configuration (`senvcfg`, WARL 0 in Phase 1).
    register_csr(CsrDescriptor{
        csr::kSenvcfg,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        [](CsrBank&, CpuState&, uint64_t) {},
    });

    // Supervisor Trap Handling.
    register_csr(CsrDescriptor{
        csr::kSscratch,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.sscratch_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.sscratch_ = val; },
    });

    register_csr(CsrDescriptor{
        csr::kSepc,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.sepc_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.sepc_ = val & ialign_mask(bank.isa_); },
    });

    register_csr(CsrDescriptor{
        csr::kScause,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.scause_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.scause_ = val; },
    });

    register_csr(CsrDescriptor{
        csr::kStval,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.stval_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.stval_ = val; },
    });

    register_csr(CsrDescriptor{
        csr::kSip,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) {
            return bank.effective_mip() & bank.mideleg_ & kSupervisorIrqMask;
        },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            // Per RISC-V Privileged Spec §4.1.4, only `SSIP` is writable via `sip`.
            const uint64_t writable = bank.mideleg_ & csr::kIrqSsip;
            bank.mip_ = (bank.mip_ & ~writable) | (val & writable);
        },
    });

    // Supervisor Timer Compare (`Sstc` extension).
    register_csr(CsrDescriptor{
        csr::kStimecmp,
        PrivMode::Supervisor,
        false,
        IsaExt::Sstc,
        [](const CsrBank& bank, const CpuState&) { return bank.stimecmp_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.stimecmp_ = val; },
    });

    // Supervisor Address Translation and Protection (`Sv39` / `Bare` WARL).
    register_csr(CsrDescriptor{
        csr::kSatp,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.satp_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            const uint64_t mode = val >> csr::kSatpModeShift;
            // RISC-V Privileged Spec §4.1.11: unsupported `satp.MODE` writes are ignored cleanly.
            if (mode == csr::kSatpModeBare || mode == csr::kSatpModeSv39) {
                bank.satp_ = val;
            }
        },
    });
}

void CsrBank::register_machine_csrs() {
    // Machine Information Registers (architecturally read-only).
    register_csr(CsrDescriptor{
        csr::kMvendorid,
        PrivMode::Machine,
        true,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        {},
    });

    register_csr(CsrDescriptor{
        csr::kMarchid,
        PrivMode::Machine,
        true,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        {},
    });

    register_csr(CsrDescriptor{
        csr::kMimpid,
        PrivMode::Machine,
        true,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        {},
    });

    register_csr(CsrDescriptor{
        csr::kMhartid,
        PrivMode::Machine,
        true,
        std::nullopt,
        [](const CsrBank&, const CpuState& cpu) { return cpu.mhartid; },
        {},
    });

    register_csr(CsrDescriptor{
        csr::kMconfigptr,
        PrivMode::Machine,
        true,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        {},
    });

    // Machine Trap Setup.
    register_csr(CsrDescriptor{
        csr::kMstatus,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mstatus_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            bank.mstatus_ = write_mstatus_value(bank.mstatus_, val, bank.isa_);
        },
    });

    // `misa` sits in the RW address space (`0x301`); per WARL spec, fixed
    // implementations silently ignore writes without raising an exception.
    register_csr(CsrDescriptor{
        csr::kMisa,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.misa_; },
        [](CsrBank&, CpuState&, uint64_t) {},
    });

    register_csr(CsrDescriptor{
        csr::kMedeleg,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.medeleg_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            bank.medeleg_ = bank.isa_.has_supervisor() ? (val & kMedelegWritableMask) : 0ULL;
        },
    });

    register_csr(CsrDescriptor{
        csr::kMideleg,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mideleg_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            bank.mideleg_ = bank.isa_.has_supervisor() ? (val & kSupervisorIrqMask) : 0ULL;
        },
    });

    register_csr(CsrDescriptor{
        csr::kMie,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mie_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            const uint64_t mask = bank.isa_.has_supervisor()
                                      ? kMachineIrqMask
                                      : (csr::kIrqMsip | csr::kIrqMtip | csr::kIrqMeip);
            bank.mie_ = val & mask;
        },
    });

    register_csr(CsrDescriptor{
        csr::kMtvec,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mtvec_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.mtvec_ = legalize_tvec(val); },
    });

    register_csr(CsrDescriptor{
        csr::kMcounteren,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mcounteren_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            const uint64_t mask = bank.isa_.has(IsaExt::Zicntr) ? 0x7ULL : 0ULL;
            bank.mcounteren_ = val & mask;
        },
    });

    register_csr(CsrDescriptor{
        csr::kMenvcfg,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.menvcfg_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            const uint64_t writable = bank.isa_.has(IsaExt::Sstc) ? csr::kMenvcfgStce : 0ULL;
            bank.menvcfg_ = val & writable;
            if ((bank.menvcfg_ & csr::kMenvcfgStce) != 0) {
                // Clear any legacy software-written `STIP` once `Sstc` owns `STIP`.
                bank.mip_ &= ~csr::kIrqStip;
            }
        },
    });

    register_csr(CsrDescriptor{
        csr::kMcountinhibit,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        [](CsrBank&, CpuState&, uint64_t) {},
    });

    // Machine Trap Handling.
    register_csr(CsrDescriptor{
        csr::kMscratch,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mscratch_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.mscratch_ = val; },
    });

    register_csr(CsrDescriptor{
        csr::kMepc,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mepc_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.mepc_ = val & ialign_mask(bank.isa_); },
    });

    register_csr(CsrDescriptor{
        csr::kMcause,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mcause_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.mcause_ = val; },
    });

    register_csr(CsrDescriptor{
        csr::kMtval,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mtval_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.mtval_ = val; },
    });

    register_csr(CsrDescriptor{
        csr::kMip,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.effective_mip(); },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            if (!bank.isa_.has_supervisor()) {
                return;
            }
            uint64_t writable = csr::kIrqSsip | csr::kIrqSeip;
            if (!bank.sstc_timer_active()) {
                writable |= csr::kIrqStip;
            }
            bank.mip_ = (bank.mip_ & ~writable) | (val & writable);
        },
    });

    // Machine Counters (`mcycle`, `minstret`).
    register_csr(CsrDescriptor{
        csr::kMcycle,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState& cpu) { return cpu.instret + bank.mcycle_offset_; },
        [](CsrBank& bank, CpuState& cpu, uint64_t val) { bank.mcycle_offset_ = val - cpu.instret; },
    });

    register_csr(CsrDescriptor{
        csr::kMinstret,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank&, const CpuState& cpu) { return cpu.instret; },
        [](CsrBank&, CpuState& cpu, uint64_t val) { cpu.instret = val; },
    });

    // Minimal Physical Memory Protection (PMP): even-numbered `pmpcfg0`/`pmpcfg2`
    // plus `pmpaddr0..15` stored without enforcing sub-page SoftTLB checks.
    register_csr(CsrDescriptor{
        csr::kPmpcfg0,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.pmpcfg0_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.pmpcfg0_ = val & kPmpcfgWritableMask; },
    });

    register_csr(CsrDescriptor{
        csr::kPmpcfg2,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.pmpcfg2_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.pmpcfg2_ = val & kPmpcfgWritableMask; },
    });

    for (std::size_t idx = 0; idx < kNumPmpRegions; ++idx) {
        register_csr(CsrDescriptor{
            static_cast<uint16_t>(csr::kPmpaddr0 + idx),
            PrivMode::Machine,
            false,
            std::nullopt,
            [idx](const CsrBank& bank, const CpuState&) { return bank.pmpaddr_[idx]; },
            [idx](CsrBank& bank, CpuState&, uint64_t val) {
                bank.pmpaddr_[idx] = val & kPmpaddrMask;
            },
        });
    }

    // Debug / Trace Triggers: spec-legal zero hardware triggers (`tdata1.type == 0`).
    for (const uint16_t addr : {csr::kTselect, csr::kTdata1, csr::kTdata2, csr::kTdata3}) {
        register_csr(CsrDescriptor{
            addr,
            PrivMode::Machine,
            false,
            std::nullopt,
            [](const CsrBank&, const CpuState&) { return 0ULL; },
            [](CsrBank&, CpuState&, uint64_t) {},
        });
    }
}

}  // namespace prism
