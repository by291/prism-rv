// =============================================================================
// core/csr.cpp — Extensible RISC-V CSR Registry Implementation
// =============================================================================

#include "core/csr.hpp"

#include <cassert>
#include <utility>

namespace prism {
namespace {

// Base `sstatus` view over `mstatus` (`SIE`, `SPIE`, `SPP`, `SUM`, `MXR`,
// and read-only `UXL`). When `IsaExt::F` is enabled, `sstatus` additionally
// exposes writable `FS` ([14:13]) and read-only derived `SD` (bit 63).
constexpr uint64_t kSstatusBaseWriteMask =
    csr::kMstatusSie | csr::kMstatusSpie | csr::kMstatusSpp | csr::kMstatusSum | csr::kMstatusMxr;
constexpr uint64_t kSstatusBaseReadMask = kSstatusBaseWriteMask | csr::kMstatusUxlMask;

// Computes the read-only summary dirty bit (`mstatus.SD` / `sstatus.SD`, bit 63),
// which reflects `mstatus.FS == Dirty` whenever floating-point is implemented.
constexpr uint64_t ComputeMstatusSd(uint64_t mstatus, const IsaConfig& isa) noexcept {
  if (isa.Has(IsaExt::F) && (mstatus & csr::kMstatusFsMask) == csr::kMstatusFsDirty) {
    return csr::kMstatusSd;
  }

  return 0ULL;
}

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
constexpr uint8_t kPmpcfgLockBit = 0x80U;
constexpr uint8_t kPmpcfgAddrModeMask = 0x18U;
constexpr uint8_t kPmpcfgAddrModeTor = 0x08U;

// RV64 `pmpaddr*` stores 54 address bits `[55:2]` (bits `[63:54]` are WPRI 0).
constexpr uint64_t kPmpaddrMask = (uint64_t{1} << 54) - 1ULL;

// Writes an RV64 `pmpcfg*` register while preserving any byte whose `L` (Lock)
// bit is already set (RISC-V Privileged Spec §3.7.1).
void WritePmpcfgRespectingLock(uint64_t& cfg_reg, uint64_t val) noexcept {
  const uint64_t sanitized = val & kPmpcfgWritableMask;
  uint64_t next = cfg_reg;

  for (unsigned byte_idx = 0U; byte_idx < 8U; ++byte_idx) {
    const unsigned shift = byte_idx * 8U;
    const uint8_t cur_byte = static_cast<uint8_t>((cfg_reg >> shift) & 0xFFULL);
    if ((cur_byte & kPmpcfgLockBit) != 0U) {
      continue;
    }

    const uint64_t lane_mask = 0xFFULL << shift;
    next = (next & ~lane_mask) | (sanitized & lane_mask);
  }

  cfg_reg = next;
}

uint8_t ReadPmpcfgByte(uint64_t pmpcfg0, uint64_t pmpcfg2, std::size_t idx) noexcept {
  const uint64_t reg = (idx < 8U) ? pmpcfg0 : pmpcfg2;
  const unsigned shift = static_cast<unsigned>((idx % 8U) * 8U);
  return static_cast<uint8_t>((reg >> shift) & 0xFFULL);
}

// RISC-V Privileged Spec §3.7.1: writes to `pmpaddr[i]` are ignored if entry
// `i` is locked (`L=1`) OR if entry `i+1` is locked with `A == TOR` (because
// `pmpaddr[i]` serves as the lower bound of TOR region `i+1`).
bool IsPmpAddrLocked(uint64_t pmpcfg0, uint64_t pmpcfg2, std::size_t idx,
                     std::size_t num_regions) noexcept {
  const uint8_t self_cfg = ReadPmpcfgByte(pmpcfg0, pmpcfg2, idx);
  if ((self_cfg & kPmpcfgLockBit) != 0U) {
    return true;
  }

  if (idx + 1U < num_regions) {
    const uint8_t next_cfg = ReadPmpcfgByte(pmpcfg0, pmpcfg2, idx + 1U);
    if ((next_cfg & kPmpcfgLockBit) != 0U &&
        (next_cfg & kPmpcfgAddrModeMask) == kPmpcfgAddrModeTor) {
      return true;
    }
  }

  return false;
}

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
    writable_mask |= csr::kMstatusSie | csr::kMstatusSpie | csr::kMstatusSpp | csr::kMstatusSum |
                     csr::kMstatusMxr | csr::kMstatusTvm | csr::kMstatusTw | csr::kMstatusTsr;
  }
  if (isa.Has(IsaExt::F)) {
    writable_mask |= csr::kMstatusFsMask;
  }

  // Legalize `MPP` (bits [12:11]): encoding 2 is reserved and must not stick.
  const uint64_t old_mpp = (current & csr::kMstatusMppMask) >> csr::kMstatusMppShift;
  const uint64_t req_mpp = (written & csr::kMstatusMppMask) >> csr::kMstatusMppShift;
  uint64_t new_mpp = old_mpp;
  if (req_mpp == static_cast<uint64_t>(PrivMode::MACHINE) ||
      (req_mpp == static_cast<uint64_t>(PrivMode::SUPERVISOR) && isa.HasSupervisor()) ||
      (req_mpp == static_cast<uint64_t>(PrivMode::USER) && isa.HasUser())) {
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

  const uint64_t next = (written & writable_mask) | (new_mpp << csr::kMstatusMppShift) | fixed_xlen;
  return next | ComputeMstatusSd(next, isa);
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

Status CsrBank::RegisterCsr(CsrDescriptor desc) {
  if (desc.addr >= kCsrSpaceSize) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "CSR address must be a 12-bit value (< 4096)");
  }

  RegisterCsrUnchecked(std::move(desc));
  return Status::Ok();
}

void CsrBank::RegisterCsrUnchecked(CsrDescriptor desc) {
  assert(desc.addr < kCsrSpaceSize);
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
  // Floating-point CSRs (`fflags`, `frm`, `fcsr`) trap with illegal instruction
  // on both reads and writes whenever `mstatus.FS == Off` (RISC-V Priv Spec §3.1.6.6).
  if (addr == csr::kFflags || addr == csr::kFrm || addr == csr::kFcsr) {
    return (mstatus_ & csr::kMstatusFsMask) != csr::kMstatusFsOff;
  }

  // `satp` access in S-mode traps with illegal instruction when `mstatus.TVM == 1`.
  if (addr == csr::kSatp) {
    if (cpu.priv == PrivMode::SUPERVISOR && (mstatus_ & csr::kMstatusTvm) != 0) {
      return false;
    }

    return true;
  }

  // `stimecmp` access in S-mode requires both `menvcfg.STCE == 1` and `mcounteren.TM == 1`.
  if (addr == csr::kStimecmp) {
    if (cpu.priv == PrivMode::SUPERVISOR) {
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
    if (cpu.priv == PrivMode::SUPERVISOR) {
      return (mcounteren_ & bit) != 0;
    }
    if (cpu.priv == PrivMode::USER) {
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

CsrResult CsrBank::DebugRead(uint16_t addr, const CpuState& cpu) const {
  const CsrDescriptor* desc = FindDescriptor(addr);
  if (desc == nullptr || !desc->read) {
    return CsrResult{false, 0};
  }

  if (desc->required_ext.has_value() && !isa_.Has(*desc->required_ext)) {
    return CsrResult{false, 0};
  }

  return CsrResult{true, desc->read(*this, cpu)};
}

bool CsrBank::DebugWrite(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed) {
  context_changed = false;

  const CsrDescriptor* desc = FindDescriptor(addr);
  if (desc == nullptr || desc->read_only || !desc->write) {
    return false;
  }

  if (desc->required_ext.has_value() && !isa_.Has(*desc->required_ext)) {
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
  return isa_.Has(IsaExt::SSTC) && (menvcfg_ & csr::kMenvcfgStce) != 0;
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
  const uint64_t read_mask =
      kSstatusBaseReadMask | (isa_.Has(IsaExt::F) ? (csr::kSstatusFsMask | csr::kSstatusSd) : 0ULL);
  return mstatus_ & read_mask;
}

bool CsrBank::MarkFsDirty() noexcept {
  if (!isa_.Has(IsaExt::F) || (mstatus_ & csr::kMstatusFsMask) == csr::kMstatusFsDirty) {
    return false;
  }

  mstatus_ = (mstatus_ & ~csr::kMstatusFsMask) | csr::kMstatusFsDirty | csr::kMstatusSd;
  return true;
}

uint8_t CsrBank::FsState() const noexcept {
  if (!isa_.Has(IsaExt::F)) {
    return 0U;
  }

  const uint64_t fs = mstatus_ & csr::kMstatusFsMask;
  if (fs == csr::kMstatusFsOff) {
    return 0U;
  }
  if (fs == csr::kMstatusFsDirty) {
    return 2U;
  }
  return 1U;
}

void CsrBank::RegisterUnprivilegedCsrs() {
  // Unprivileged floating-point CSRs backed by `CpuState::fcsr` (`frm[7:5] | fflags[4:0]`).
  // Any actual write marks `mstatus.FS = Dirty` (pure reads leave `FS` unchanged).
  RegisterCsrUnchecked(CsrDescriptor{
      csr::kFflags,
      PrivMode::USER,
      false,
      IsaExt::F,
      [](const CsrBank&, const CpuState& cpu) {
        return static_cast<uint64_t>(cpu.fcsr) & csr::kFflagsMask;
      },
      [](CsrBank& bank, CpuState& cpu, uint64_t val) {
        cpu.fcsr = (cpu.fcsr & ~static_cast<uint32_t>(csr::kFflagsMask)) |
                   static_cast<uint32_t>(val & csr::kFflagsMask);
        (void)bank.MarkFsDirty();
      },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kFrm,
      PrivMode::USER,
      false,
      IsaExt::F,
      [](const CsrBank&, const CpuState& cpu) {
        return (static_cast<uint64_t>(cpu.fcsr) >> csr::kFrmShift) & csr::kFrmMask;
      },
      [](CsrBank& bank, CpuState& cpu, uint64_t val) {
        const uint32_t cleared =
            cpu.fcsr & ~(static_cast<uint32_t>(csr::kFrmMask) << csr::kFrmShift);
        cpu.fcsr = cleared | static_cast<uint32_t>((val & csr::kFrmMask) << csr::kFrmShift);
        (void)bank.MarkFsDirty();
      },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kFcsr,
      PrivMode::USER,
      false,
      IsaExt::F,
      [](const CsrBank&, const CpuState& cpu) {
        return static_cast<uint64_t>(cpu.fcsr) & csr::kFcsrMask;
      },
      [](CsrBank& bank, CpuState& cpu, uint64_t val) {
        cpu.fcsr = static_cast<uint32_t>(val & csr::kFcsrMask);
        (void)bank.MarkFsDirty();
      },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kCycle,
      PrivMode::USER,
      true,
      IsaExt::ZICNTR,
      [](const CsrBank& bank, const CpuState& cpu) { return cpu.instret + bank.mcycle_offset_; },
      {},
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kTime,
      PrivMode::USER,
      true,
      IsaExt::ZICNTR,
      [](const CsrBank& bank, const CpuState&) { return bank.ReadMtime(); },
      {},
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kInstret,
      PrivMode::USER,
      true,
      IsaExt::ZICNTR,
      [](const CsrBank&, const CpuState& cpu) { return cpu.instret; },
      {},
  });
}

void CsrBank::RegisterSupervisorCsrs() {
  // Supervisor Trap Setup.
  RegisterCsrUnchecked(CsrDescriptor{
      csr::kSstatus,
      PrivMode::SUPERVISOR,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.Sstatus(); },
      [](CsrBank& bank, CpuState&, uint64_t val) {
        const uint64_t write_mask =
            kSstatusBaseWriteMask | (bank.isa_.Has(IsaExt::F) ? csr::kSstatusFsMask : 0ULL);
        const uint64_t updated =
            (bank.mstatus_ & ~(write_mask | csr::kMstatusSd)) | (val & write_mask);
        bank.mstatus_ = updated | ComputeMstatusSd(updated, bank.isa_);
      },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kSie,
      PrivMode::SUPERVISOR,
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

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kStvec,
      PrivMode::SUPERVISOR,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.stvec_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { bank.stvec_ = LegalizeTvec(val); },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kScounteren,
      PrivMode::SUPERVISOR,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.scounteren_; },
      [](CsrBank& bank, CpuState&, uint64_t val) {
        const uint64_t mask = bank.isa_.Has(IsaExt::ZICNTR) ? 0x7ULL : 0ULL;
        bank.scounteren_ = val & mask;
      },
  });

  // Supervisor Configuration (`senvcfg`, WARL 0 in Phase 1).
  RegisterCsrUnchecked(CsrDescriptor{
      csr::kSenvcfg,
      PrivMode::SUPERVISOR,
      false,
      std::nullopt,
      [](const CsrBank&, const CpuState&) { return 0ULL; },
      [](CsrBank&, CpuState&, uint64_t) {},
  });

  // Supervisor Trap Handling.
  RegisterCsrUnchecked(CsrDescriptor{
      csr::kSscratch,
      PrivMode::SUPERVISOR,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.sscratch_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { bank.sscratch_ = val; },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kSepc,
      PrivMode::SUPERVISOR,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.sepc_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { bank.sepc_ = val & IalignMask(bank.isa_); },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kScause,
      PrivMode::SUPERVISOR,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.scause_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { bank.scause_ = val; },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kStval,
      PrivMode::SUPERVISOR,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.stval_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { bank.stval_ = val; },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kSip,
      PrivMode::SUPERVISOR,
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
  RegisterCsrUnchecked(CsrDescriptor{
      csr::kStimecmp,
      PrivMode::SUPERVISOR,
      false,
      IsaExt::SSTC,
      [](const CsrBank& bank, const CpuState&) { return bank.stimecmp_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { bank.stimecmp_ = val; },
  });

  // Supervisor Address Translation and Protection (`Sv39` / `Bare` WARL).
  RegisterCsrUnchecked(CsrDescriptor{
      csr::kSatp,
      PrivMode::SUPERVISOR,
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
  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMvendorid,
      PrivMode::MACHINE,
      true,
      std::nullopt,
      [](const CsrBank&, const CpuState&) { return 0ULL; },
      {},
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMarchid,
      PrivMode::MACHINE,
      true,
      std::nullopt,
      [](const CsrBank&, const CpuState&) { return 0ULL; },
      {},
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMimpid,
      PrivMode::MACHINE,
      true,
      std::nullopt,
      [](const CsrBank&, const CpuState&) { return 0ULL; },
      {},
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMhartid,
      PrivMode::MACHINE,
      true,
      std::nullopt,
      [](const CsrBank&, const CpuState& cpu) { return cpu.mhartid; },
      {},
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMconfigptr,
      PrivMode::MACHINE,
      true,
      std::nullopt,
      [](const CsrBank&, const CpuState&) { return 0ULL; },
      {},
  });

  // Machine Trap Setup.
  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMstatus,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.mstatus_; },
      [](CsrBank& bank, CpuState&, uint64_t val) {
        bank.mstatus_ = WriteMstatusValue(bank.mstatus_, val, bank.isa_);
      },
  });

  // `misa` sits in the RW address space (`0x301`); per WARL spec, fixed
  // implementations silently ignore writes without raising an exception.
  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMisa,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.misa_; },
      [](CsrBank&, CpuState&, uint64_t) {},
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMedeleg,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.medeleg_; },
      [](CsrBank& bank, CpuState&, uint64_t val) {
        bank.medeleg_ = bank.isa_.HasSupervisor() ? (val & kMedelegWritableMask) : 0ULL;
      },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMideleg,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.mideleg_; },
      [](CsrBank& bank, CpuState&, uint64_t val) {
        bank.mideleg_ = bank.isa_.HasSupervisor() ? (val & kSupervisorIrqMask) : 0ULL;
      },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMie,
      PrivMode::MACHINE,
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

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMtvec,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.mtvec_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { bank.mtvec_ = LegalizeTvec(val); },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMcounteren,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.mcounteren_; },
      [](CsrBank& bank, CpuState&, uint64_t val) {
        const uint64_t mask = bank.isa_.Has(IsaExt::ZICNTR) ? 0x7ULL : 0ULL;
        bank.mcounteren_ = val & mask;
      },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMenvcfg,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.menvcfg_; },
      [](CsrBank& bank, CpuState&, uint64_t val) {
        const uint64_t writable = bank.isa_.Has(IsaExt::SSTC) ? csr::kMenvcfgStce : 0ULL;
        bank.menvcfg_ = val & writable;
        if ((bank.menvcfg_ & csr::kMenvcfgStce) != 0) {
          // Clear any legacy software-written `STIP` once `Sstc` owns `STIP`.
          bank.mip_ &= ~csr::kIrqStip;
        }
      },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMcountinhibit,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank&, const CpuState&) { return 0ULL; },
      [](CsrBank&, CpuState&, uint64_t) {},
  });

  // Machine Trap Handling.
  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMscratch,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.mscratch_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { bank.mscratch_ = val; },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMepc,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.mepc_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { bank.mepc_ = val & IalignMask(bank.isa_); },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMcause,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.mcause_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { bank.mcause_ = val; },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMtval,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.mtval_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { bank.mtval_ = val; },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMip,
      PrivMode::MACHINE,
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
  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMcycle,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState& cpu) { return cpu.instret + bank.mcycle_offset_; },
      [](CsrBank& bank, CpuState& cpu, uint64_t val) { bank.mcycle_offset_ = val - cpu.instret; },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kMinstret,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank&, const CpuState& cpu) { return cpu.instret; },
      [](CsrBank& bank, CpuState& cpu, uint64_t val) {
        // Keep `mcycle` (`cpu.instret + mcycle_offset_`) continuous across `minstret` writes.
        bank.mcycle_offset_ += cpu.instret - val;
        cpu.instret = val;
      },
  });

  // Minimal Physical Memory Protection (PMP): even-numbered `pmpcfg0`/`pmpcfg2`
  // plus `pmpaddr0..15` with spec-compliant `L`-bit write locking (without
  // enforcing sub-page SoftTLB checks).
  RegisterCsrUnchecked(CsrDescriptor{
      csr::kPmpcfg0,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.pmpcfg0_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { WritePmpcfgRespectingLock(bank.pmpcfg0_, val); },
  });

  RegisterCsrUnchecked(CsrDescriptor{
      csr::kPmpcfg2,
      PrivMode::MACHINE,
      false,
      std::nullopt,
      [](const CsrBank& bank, const CpuState&) { return bank.pmpcfg2_; },
      [](CsrBank& bank, CpuState&, uint64_t val) { WritePmpcfgRespectingLock(bank.pmpcfg2_, val); },
  });

  for (std::size_t idx = 0; idx < kNumPmpRegions; ++idx) {
    RegisterCsrUnchecked(CsrDescriptor{
        static_cast<uint16_t>(csr::kPmpaddr0 + idx),
        PrivMode::MACHINE,
        false,
        std::nullopt,
        [idx](const CsrBank& bank, const CpuState&) { return bank.pmpaddr_[idx]; },
        [idx](CsrBank& bank, CpuState&, uint64_t val) {
          if (IsPmpAddrLocked(bank.pmpcfg0_, bank.pmpcfg2_, idx, kNumPmpRegions)) {
            return;
          }
          bank.pmpaddr_[idx] = val & kPmpaddrMask;
        },
    });
  }

  // Debug / Trace Triggers: spec-legal zero hardware triggers (`tdata1.type == 0`).
  for (const uint16_t addr : {csr::kTselect, csr::kTdata1, csr::kTdata2, csr::kTdata3}) {
    RegisterCsrUnchecked(CsrDescriptor{
        addr,
        PrivMode::MACHINE,
        false,
        std::nullopt,
        [](const CsrBank&, const CpuState&) { return 0ULL; },
        [](CsrBank&, CpuState&, uint64_t) {},
    });
  }
}

}  // namespace prism
