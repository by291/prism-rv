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

bool IsContextChangingCsr(uint16_t addr) noexcept {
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

uint64_t IalignMask(const IsaConfig& isa) noexcept {
    return isa.Has(IsaExt::C) ? ~uint64_t{1} : ~uint64_t{3};
}

uint64_t LegalizeTvec(uint64_t val) noexcept {
    // RISC-V Spec §3.1.7: `BASE` is 4-byte aligned; `MODE` supports Direct (0)
    // and Vectored (1). Reserved modes >= 2 are clamped to Direct (0).
    const uint64_t mode = val & uint64_t{3};
    if (mode >= 2ULL) {
        return val & ~uint64_t{3};
    }

    return val;
}

uint64_t WriteMstatusValue(uint64_t current, uint64_t written, const IsaConfig& isa) noexcept {
    uint64_t writable_mask = csr::kMstatusMie | csr::kMstatusMpie | csr::kMstatusMprv;
    if (isa.HasSupervisor()) {
        writable_mask |= csr::kMstatusSie | csr::kMstatusSpie | csr::kMstatusSpp |
                         csr::kMstatusSum | csr::kMstatusMxr | csr::kMstatusTvm | csr::kMstatusTw |
                         csr::kMstatusTsr;
    }

    // Legalize `MPP` (bits [12:11]): encoding 2 is reserved and must not stick.
    const uint64_t old_mpp = (current & csr::kMstatusMppMask) >> csr::kMstatusMppShift;
    const uint64_t req_mpp = (written & csr::kMstatusMppMask) >> csr::kMstatusMppShift;
    uint64_t new_mpp = old_mpp;
    if (req_mpp == static_cast<uint64_t>(PrivMode::Machine) ||
        (req_mpp == static_cast<uint64_t>(PrivMode::Supervisor) && isa.HasSupervisor()) ||
        (req_mpp == static_cast<uint64_t>(PrivMode::User) && isa.HasUser())) {
        new_mpp = req_mpp;
    }

    // `UXL` and `SXL` are fixed to `2` (RV64) for implemented privilege modes.
    uint64_t fixed_xlen = 0;
    if (isa.HasUser()) {
        fixed_xlen |= uint64_t{2} << csr::kMstatusUxlShift;
    }
    if (isa.HasSupervisor()) {
        fixed_xlen |= uint64_t{2} << csr::kMstatusSxlShift;
    }

    return (written & writable_mask) | (new_mpp << csr::kMstatusMppShift) | fixed_xlen;
}

}  // namespace

CsrBank::CsrBank(const IsaConfig& isa) : isa_(isa), misa_(isa.MisaValue()) {
    index_by_addr_.fill(-1);

    // Initialize RV64 `UXL = 2` and `SXL = 2` in `mstatus` for supported modes.
    if (isa_.HasUser()) {
        mstatus_ |= uint64_t{2} << csr::kMstatusUxlShift;
    }
    if (isa_.HasSupervisor()) {
        mstatus_ |= uint64_t{2} << csr::kMstatusSxlShift;
    }

    RegisterUnprivilegedCsrs();
    if (isa_.HasSupervisor()) {
        RegisterSupervisorCsrs();
    }
    RegisterMachineCsrs();
}

void CsrBank::RegisterCsr(CsrDescriptor desc) {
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

const CsrDescriptor* CsrBank::FindDescriptor(uint16_t addr) const noexcept {
    if (addr >= kCsrSpaceSize) {
        return nullptr;
    }

    const int16_t idx = index_by_addr_[addr];
    if (idx < 0) {
        return nullptr;
    }

    return &descriptors_[static_cast<std::size_t>(idx)];
}

bool CsrBank::IsDynamicAccessAllowed(uint16_t addr, const CpuState& cpu) const noexcept {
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

bool CsrBank::CanAccess(const CsrDescriptor& desc, const CpuState& cpu) const noexcept {
    if (static_cast<uint8_t>(cpu.priv) < static_cast<uint8_t>(desc.min_priv)) {
        return false;
    }

    if (desc.required_ext.has_value() && !isa_.Has(*desc.required_ext)) {
        return false;
    }

    return IsDynamicAccessAllowed(desc.addr, cpu);
}

CsrResult CsrBank::Read(uint16_t addr, const CpuState& cpu) const {
    const CsrDescriptor* desc = FindDescriptor(addr);
    if (desc == nullptr || !desc->read || !CanAccess(*desc, cpu)) {
        return CsrResult{false, 0};
    }

    return CsrResult{true, desc->read(*this, cpu)};
}

bool CsrBank::Write(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed) {
    context_changed = false;

    const CsrDescriptor* desc = FindDescriptor(addr);
    if (desc == nullptr || desc->read_only || !desc->write || !CanAccess(*desc, cpu)) {
        return false;
    }

    desc->write(*this, cpu, val);
    context_changed = IsContextChangingCsr(addr);
    return true;
}

void CsrBank::SetMtimeSource(std::function<uint64_t()> fn) {
    mtime_source_ = std::move(fn);
}

void CsrBank::SetIrqBits(uint64_t mask, bool asserted) {
    if (asserted) {
        hw_irq_pending_ |= mask;
    } else {
        hw_irq_pending_ &= ~mask;
    }
}

uint64_t CsrBank::ReadMtime() const {
    return mtime_source_ ? mtime_source_() : 0ULL;
}

bool CsrBank::SstcTimerActive() const noexcept {
    return isa_.Has(IsaExt::Sstc) && (menvcfg_ & csr::kMenvcfgStce) != 0;
}

uint64_t CsrBank::EffectiveMip() const {
    const bool sstc_active = SstcTimerActive();

    // When `Sstc` is active (`menvcfg.STCE == 1`), `STIP` (bit 5) is driven
    // purely by `mtime >= stimecmp` rather than software `mip.STIP`.
    const uint64_t sw_mip = sstc_active ? (mip_ & ~csr::kIrqStip) : mip_;
    uint64_t mip = sw_mip | hw_irq_pending_;

    if (sstc_active && ReadMtime() >= stimecmp_) {
        mip |= csr::kIrqStip;
    }

    return mip;
}

uint64_t CsrBank::Sstatus() const noexcept {
    return mstatus_ & kSstatusReadMask;
}

void CsrBank::RegisterUnprivilegedCsrs() {
    RegisterCsr(CsrDescriptor{
        csr::kCycle,
        PrivMode::User,
        true,
        IsaExt::Zicntr,
        [](const CsrBank& bank, const CpuState& cpu) { return cpu.instret + bank.mcycle_offset_; },
        {},
    });

    RegisterCsr(CsrDescriptor{
        csr::kTime,
        PrivMode::User,
        true,
        IsaExt::Zicntr,
        [](const CsrBank& bank, const CpuState&) { return bank.ReadMtime(); },
        {},
    });

    RegisterCsr(CsrDescriptor{
        csr::kInstret,
        PrivMode::User,
        true,
        IsaExt::Zicntr,
        [](const CsrBank&, const CpuState& cpu) { return cpu.instret; },
        {},
    });
}

void CsrBank::RegisterSupervisorCsrs() {
    // Supervisor Trap Setup.
    RegisterCsr(CsrDescriptor{
        csr::kSstatus,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.Sstatus(); },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            bank.mstatus_ = (bank.mstatus_ & ~kSstatusWriteMask) | (val & kSstatusWriteMask);
        },
    });

    RegisterCsr(CsrDescriptor{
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

    RegisterCsr(CsrDescriptor{
        csr::kStvec,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.stvec_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.stvec_ = LegalizeTvec(val); },
    });

    RegisterCsr(CsrDescriptor{
        csr::kScounteren,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.scounteren_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            const uint64_t mask = bank.isa_.Has(IsaExt::Zicntr) ? 0x7ULL : 0ULL;
            bank.scounteren_ = val & mask;
        },
    });

    // Supervisor Configuration (`senvcfg`, WARL 0 in Phase 1).
    RegisterCsr(CsrDescriptor{
        csr::kSenvcfg,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        [](CsrBank&, CpuState&, uint64_t) {},
    });

    // Supervisor Trap Handling.
    RegisterCsr(CsrDescriptor{
        csr::kSscratch,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.sscratch_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.sscratch_ = val; },
    });

    RegisterCsr(CsrDescriptor{
        csr::kSepc,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.sepc_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.sepc_ = val & IalignMask(bank.isa_); },
    });

    RegisterCsr(CsrDescriptor{
        csr::kScause,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.scause_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.scause_ = val; },
    });

    RegisterCsr(CsrDescriptor{
        csr::kStval,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.stval_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.stval_ = val; },
    });

    RegisterCsr(CsrDescriptor{
        csr::kSip,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) {
            return bank.EffectiveMip() & bank.mideleg_ & kSupervisorIrqMask;
        },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            // Per RISC-V Privileged Spec §4.1.4, only `SSIP` is writable via `sip`.
            const uint64_t writable = bank.mideleg_ & csr::kIrqSsip;
            bank.mip_ = (bank.mip_ & ~writable) | (val & writable);
        },
    });

    // Supervisor Timer Compare (`Sstc` extension).
    RegisterCsr(CsrDescriptor{
        csr::kStimecmp,
        PrivMode::Supervisor,
        false,
        IsaExt::Sstc,
        [](const CsrBank& bank, const CpuState&) { return bank.stimecmp_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.stimecmp_ = val; },
    });

    // Supervisor Address Translation and Protection (`Sv39` / `Bare` WARL).
    RegisterCsr(CsrDescriptor{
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

void CsrBank::RegisterMachineCsrs() {
    // Machine Information Registers (architecturally read-only).
    RegisterCsr(CsrDescriptor{
        csr::kMvendorid,
        PrivMode::Machine,
        true,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        {},
    });

    RegisterCsr(CsrDescriptor{
        csr::kMarchid,
        PrivMode::Machine,
        true,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        {},
    });

    RegisterCsr(CsrDescriptor{
        csr::kMimpid,
        PrivMode::Machine,
        true,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        {},
    });

    RegisterCsr(CsrDescriptor{
        csr::kMhartid,
        PrivMode::Machine,
        true,
        std::nullopt,
        [](const CsrBank&, const CpuState& cpu) { return cpu.mhartid; },
        {},
    });

    RegisterCsr(CsrDescriptor{
        csr::kMconfigptr,
        PrivMode::Machine,
        true,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        {},
    });

    // Machine Trap Setup.
    RegisterCsr(CsrDescriptor{
        csr::kMstatus,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mstatus_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            bank.mstatus_ = WriteMstatusValue(bank.mstatus_, val, bank.isa_);
        },
    });

    // `misa` sits in the RW address space (`0x301`); per WARL spec, fixed
    // implementations silently ignore writes without raising an exception.
    RegisterCsr(CsrDescriptor{
        csr::kMisa,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.misa_; },
        [](CsrBank&, CpuState&, uint64_t) {},
    });

    RegisterCsr(CsrDescriptor{
        csr::kMedeleg,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.medeleg_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            bank.medeleg_ = bank.isa_.HasSupervisor() ? (val & kMedelegWritableMask) : 0ULL;
        },
    });

    RegisterCsr(CsrDescriptor{
        csr::kMideleg,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mideleg_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            bank.mideleg_ = bank.isa_.HasSupervisor() ? (val & kSupervisorIrqMask) : 0ULL;
        },
    });

    RegisterCsr(CsrDescriptor{
        csr::kMie,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mie_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            const uint64_t mask = bank.isa_.HasSupervisor()
                                      ? kMachineIrqMask
                                      : (csr::kIrqMsip | csr::kIrqMtip | csr::kIrqMeip);
            bank.mie_ = val & mask;
        },
    });

    RegisterCsr(CsrDescriptor{
        csr::kMtvec,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mtvec_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.mtvec_ = LegalizeTvec(val); },
    });

    RegisterCsr(CsrDescriptor{
        csr::kMcounteren,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mcounteren_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            const uint64_t mask = bank.isa_.Has(IsaExt::Zicntr) ? 0x7ULL : 0ULL;
            bank.mcounteren_ = val & mask;
        },
    });

    RegisterCsr(CsrDescriptor{
        csr::kMenvcfg,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.menvcfg_; },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            const uint64_t writable = bank.isa_.Has(IsaExt::Sstc) ? csr::kMenvcfgStce : 0ULL;
            bank.menvcfg_ = val & writable;
            if ((bank.menvcfg_ & csr::kMenvcfgStce) != 0) {
                // Clear any legacy software-written `STIP` once `Sstc` owns `STIP`.
                bank.mip_ &= ~csr::kIrqStip;
            }
        },
    });

    RegisterCsr(CsrDescriptor{
        csr::kMcountinhibit,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        [](CsrBank&, CpuState&, uint64_t) {},
    });

    // Machine Trap Handling.
    RegisterCsr(CsrDescriptor{
        csr::kMscratch,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mscratch_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.mscratch_ = val; },
    });

    RegisterCsr(CsrDescriptor{
        csr::kMepc,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mepc_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.mepc_ = val & IalignMask(bank.isa_); },
    });

    RegisterCsr(CsrDescriptor{
        csr::kMcause,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mcause_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.mcause_ = val; },
    });

    RegisterCsr(CsrDescriptor{
        csr::kMtval,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.mtval_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.mtval_ = val; },
    });

    RegisterCsr(CsrDescriptor{
        csr::kMip,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.EffectiveMip(); },
        [](CsrBank& bank, CpuState&, uint64_t val) {
            if (!bank.isa_.HasSupervisor()) {
                return;
            }
            uint64_t writable = csr::kIrqSsip | csr::kIrqSeip;
            if (!bank.SstcTimerActive()) {
                writable |= csr::kIrqStip;
            }
            bank.mip_ = (bank.mip_ & ~writable) | (val & writable);
        },
    });

    // Machine Counters (`mcycle`, `minstret`).
    RegisterCsr(CsrDescriptor{
        csr::kMcycle,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState& cpu) { return cpu.instret + bank.mcycle_offset_; },
        [](CsrBank& bank, CpuState& cpu, uint64_t val) { bank.mcycle_offset_ = val - cpu.instret; },
    });

    RegisterCsr(CsrDescriptor{
        csr::kMinstret,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank&, const CpuState& cpu) { return cpu.instret; },
        [](CsrBank&, CpuState& cpu, uint64_t val) { cpu.instret = val; },
    });

    // Minimal Physical Memory Protection (PMP): even-numbered `pmpcfg0`/`pmpcfg2`
    // plus `pmpaddr0..15` stored without enforcing sub-page SoftTLB checks.
    RegisterCsr(CsrDescriptor{
        csr::kPmpcfg0,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.pmpcfg0_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.pmpcfg0_ = val & kPmpcfgWritableMask; },
    });

    RegisterCsr(CsrDescriptor{
        csr::kPmpcfg2,
        PrivMode::Machine,
        false,
        std::nullopt,
        [](const CsrBank& bank, const CpuState&) { return bank.pmpcfg2_; },
        [](CsrBank& bank, CpuState&, uint64_t val) { bank.pmpcfg2_ = val & kPmpcfgWritableMask; },
    });

    for (std::size_t idx = 0; idx < kNumPmpRegions; ++idx) {
        RegisterCsr(CsrDescriptor{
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
        RegisterCsr(CsrDescriptor{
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
