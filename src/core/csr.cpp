// =============================================================================
// core/csr.cpp — Static RISC-V CSR Table & Architectural CSR Bank Implementation
// =============================================================================

#include "core/csr.hpp"

#include <array>
#include <cassert>
#include <type_traits>
#include <utility>

namespace prism {
namespace {

// Base `sstatus` view over `mstatus` (`SIE`, `SPIE`, `SPP`, `SUM`, `MXR`,
// and read-only `UXL`). When `IsaExt::F` is enabled, `sstatus` additionally
// exposes writable `FS` ([14:13]) and read-only derived `SD` (bit 63).
constexpr uint64_t kSstatusBaseWriteMask =
    csr::kMstatusSie | csr::kMstatusSpie | csr::kMstatusSpp | csr::kMstatusSum | csr::kMstatusMxr;
constexpr uint64_t kSstatusBaseReadMask = kSstatusBaseWriteMask | csr::kMstatusUxlMask;

// Subset of `mstatus` translation bits handled purely by bank switching
// (`SUM`, `MPRV`, `MPP`), distinct from `MXR` which also alters load-on-exec
// permission checks.
constexpr uint64_t kMstatusTranslationModeMask =
    csr::kMstatusSum | csr::kMstatusMprv | csr::kMstatusMppMask;

// Computes the read-only summary dirty bit (`mstatus.SD` / `sstatus.SD`, bit 63),
// which reflects `mstatus.FS == Dirty` whenever floating-point is implemented.
uint64_t ComputeMstatusSd(uint64_t mstatus, const IsaConfig& isa) noexcept {
  if (isa.Has(IsaExt::F) && (mstatus & csr::kMstatusFsMask) == csr::kMstatusFsDirty) {
    return csr::kMstatusSd;
  }

  return 0ULL;
}

// Computes exact architectural `csr_change::*` domain bits for a `mstatus` /
// `sstatus` transition:
//   - `SUM`/`MPRV`/`MPP`: `kTranslationMode`
//   - `MXR`: `kMxr`
//   - `FS`: `kExecMode`
//   - `MIE`/`SIE` 0->1 or `TVM`/`TW`/`TSR`: `kInterruptOrTrapCtrl`
//   - Clearing `MIE`/`SIE` 1->0 alone: `kNone` (Linux hot path)
constexpr uint8_t ComputeMstatusWriteChanges(uint64_t old_mstatus, uint64_t new_mstatus) noexcept {
  const uint64_t changed = old_mstatus ^ new_mstatus;
  uint8_t changes = csr_change::kNone;

  if ((changed & kMstatusTranslationModeMask) != 0ULL) {
    changes |= csr_change::kTranslationMode;
  }

  if ((changed & csr::kMstatusMxr) != 0ULL) {
    changes |= csr_change::kMxr;
  }

  if ((changed & csr::kMstatusFsMask) != 0ULL) {
    changes |= csr_change::kExecMode;
  }

  const bool irq_enabled =
      (((~old_mstatus) & new_mstatus & (csr::kMstatusMie | csr::kMstatusSie)) != 0ULL);
  const bool trap_ctrl_changed =
      ((changed & (csr::kMstatusTvm | csr::kMstatusTw | csr::kMstatusTsr)) != 0ULL);
  if (irq_enabled || trap_ctrl_changed) {
    changes |= csr_change::kInterruptOrTrapCtrl;
  }

  return changes;
}

// Computes architectural `csr_change::*` bits for FP CSR writes
// (`fflags`/`frm`/`fcsr`): only transitioning `mstatus.FS` (`Clean -> Dirty`)
// or flipping `frm_invalid` (`frm >= 5`) mutates the execution-mode domain.
constexpr uint8_t ComputeFpCsrWriteChanges(uint8_t old_fs, uint8_t new_fs, uint32_t old_fcsr,
                                           uint32_t new_fcsr) noexcept {
  if (old_fs != new_fs || csr::IsFrmInvalid(old_fcsr) != csr::IsFrmInvalid(new_fcsr)) {
    return csr_change::kExecMode;
  }

  return csr_change::kNone;
}

// Delegatable exceptions in `medeleg`: synchronous exceptions 0..9, 12, 13, 15.
// Bit 11 (`EnvironmentCallFromM`) and reserved bits 10, 14 are hardwired 0.
constexpr uint64_t kMedelegWritableMask = 0x000000000000B3FFULL;

// Delegatable & supervisor-visible interrupts: `SSIP` (1), `STIP` (5), `SEIP` (9).
constexpr uint64_t kSupervisorIrqMask = csr::kIrqSsip | csr::kIrqStip | csr::kIrqSeip;

// All standard RV64 interrupts supported in `mie` / `mip`: S+M software/timer/external.
constexpr uint64_t kMachineIrqMask =
    kSupervisorIrqMask | csr::kIrqMsip | csr::kIrqMtip | csr::kIrqMeip;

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

// Shared process-wide `.rodata` table of all 62 built-in RV64 CSRs using plain
// function pointers so every `CsrBank` instance requires zero heap allocations
// and zero per-hart handler storage.
struct CsrStaticTable {
  struct StaticCsrEntry {
    using ReadFn = uint64_t (*)(const CsrBank&, const CpuState&, uint16_t addr);
    using WriteFn = uint8_t (*)(CsrBank&, CpuState&, uint16_t addr, uint64_t val);
    using CanAccessFn = bool (*)(const CsrBank&, const CpuState&, uint16_t addr);

    CsrMeta meta;
    uint8_t write_changes;   // Static `csr_change::*` OR'd with `write(...)` return.
    CanAccessFn can_access;  // Nullable dynamic runtime access gate.
    ReadFn read;             // Non-null for every built-in CSR.
    WriteFn write;           // Null iff `meta.read_only == true`.
  };

  static constexpr std::size_t kBuiltinCount = 62U;

  // ---------------------------------------------------------------------------
  // Shared Generic Handlers
  // ---------------------------------------------------------------------------

  static uint64_t ReadZero(const CsrBank&, const CpuState&, uint16_t) noexcept { return 0ULL; }

  static uint8_t WriteIgnore(CsrBank&, CpuState&, uint16_t, uint64_t) noexcept {
    return csr_change::kNone;
  }

  // ---------------------------------------------------------------------------
  // Dynamic Architectural Access Gates
  // ---------------------------------------------------------------------------

  // FP CSRs trap whenever `mstatus.FS == Off` (RISC-V Priv Spec §3.1.6.6).
  static bool CanAccessFpCsr(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return (bank.Mstatus() & csr::kMstatusFsMask) != csr::kMstatusFsOff;
  }

  // Unprivileged `Zicntr` counters (`cycle`, `time`, `instret`): gated by
  // `mcounteren` in S-mode and both `mcounteren` & `scounteren` in U-mode
  // (RISC-V Privileged Spec §3.1.11 / §4.1.6).
  static bool CanAccessCounterCsr(const CsrBank& bank, const CpuState& cpu,
                                  uint16_t addr) noexcept {
    assert(addr >= csr::kCycle && addr <= csr::kInstret);
    const uint64_t counter_bit = uint64_t{1} << (addr - csr::kCycle);

    if (cpu.priv == PrivMode::SUPERVISOR) {
      return (bank.mcounteren_ & counter_bit) != 0ULL;
    }
    if (cpu.priv == PrivMode::USER) {
      return (bank.mcounteren_ & counter_bit) != 0ULL && (bank.scounteren_ & counter_bit) != 0ULL;
    }
    return true;
  }

  // `stimecmp` (`Sstc`): S-mode access requires `menvcfg.STCE == 1` and
  // `mcounteren.TM == 1`.
  static bool CanAccessStimecmp(const CsrBank& bank, const CpuState& cpu, uint16_t) noexcept {
    if (cpu.priv == PrivMode::SUPERVISOR) {
      return (bank.menvcfg_ & csr::kMenvcfgStce) != 0ULL &&
             (bank.mcounteren_ & csr::kCounterenTm) != 0ULL;
    }
    return true;
  }

  // `satp`: S-mode access traps when `mstatus.TVM == 1`.
  static bool CanAccessSatp(const CsrBank& bank, const CpuState& cpu, uint16_t) noexcept {
    return !(cpu.priv == PrivMode::SUPERVISOR && (bank.mstatus_ & csr::kMstatusTvm) != 0ULL);
  }

  // ---------------------------------------------------------------------------
  // Unprivileged CSR Handlers (`fflags`, `frm`, `fcsr`, `cycle`, `time`, `instret`)
  // ---------------------------------------------------------------------------

  static uint64_t ReadFflags(const CsrBank&, const CpuState& cpu, uint16_t) noexcept {
    return static_cast<uint64_t>(cpu.fcsr) & csr::kFflagsMask;
  }

  static uint8_t WriteFflags(CsrBank& bank, CpuState& cpu, uint16_t, uint64_t val) noexcept {
    const uint8_t old_fs = bank.FsState();
    const uint32_t old_fcsr = cpu.fcsr;

    cpu.fcsr = (cpu.fcsr & ~static_cast<uint32_t>(csr::kFflagsMask)) |
               static_cast<uint32_t>(val & csr::kFflagsMask);
    (void)bank.MarkFsDirty();

    return ComputeFpCsrWriteChanges(old_fs, bank.FsState(), old_fcsr, cpu.fcsr);
  }

  static uint64_t ReadFrm(const CsrBank&, const CpuState& cpu, uint16_t) noexcept {
    return (static_cast<uint64_t>(cpu.fcsr) >> csr::kFrmShift) & csr::kFrmMask;
  }

  static uint8_t WriteFrm(CsrBank& bank, CpuState& cpu, uint16_t, uint64_t val) noexcept {
    const uint8_t old_fs = bank.FsState();
    const uint32_t old_fcsr = cpu.fcsr;

    const uint32_t cleared = cpu.fcsr & ~(static_cast<uint32_t>(csr::kFrmMask) << csr::kFrmShift);
    cpu.fcsr = cleared | static_cast<uint32_t>((val & csr::kFrmMask) << csr::kFrmShift);
    (void)bank.MarkFsDirty();

    return ComputeFpCsrWriteChanges(old_fs, bank.FsState(), old_fcsr, cpu.fcsr);
  }

  static uint64_t ReadFcsr(const CsrBank&, const CpuState& cpu, uint16_t) noexcept {
    return static_cast<uint64_t>(cpu.fcsr) & csr::kFcsrMask;
  }

  static uint8_t WriteFcsr(CsrBank& bank, CpuState& cpu, uint16_t, uint64_t val) noexcept {
    const uint8_t old_fs = bank.FsState();
    const uint32_t old_fcsr = cpu.fcsr;

    cpu.fcsr = static_cast<uint32_t>(val & csr::kFcsrMask);
    (void)bank.MarkFsDirty();

    return ComputeFpCsrWriteChanges(old_fs, bank.FsState(), old_fcsr, cpu.fcsr);
  }

  static uint64_t ReadCycle(const CsrBank& bank, const CpuState& cpu, uint16_t) noexcept {
    return cpu.instret + bank.mcycle_offset_;
  }

  static uint64_t ReadTime(const CsrBank& bank, const CpuState&, uint16_t) {
    return bank.ReadMtime();
  }

  static uint64_t ReadInstret(const CsrBank&, const CpuState& cpu, uint16_t) noexcept {
    return cpu.instret;
  }

  // ---------------------------------------------------------------------------
  // Supervisor CSR Handlers
  // ---------------------------------------------------------------------------

  static uint64_t ReadSstatus(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.Sstatus();
  }

  static uint8_t WriteSstatus(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t old_mstatus = bank.mstatus_;
    const uint64_t write_mask =
        kSstatusBaseWriteMask | (bank.isa_.Has(IsaExt::F) ? csr::kSstatusFsMask : 0ULL);
    const uint64_t updated = (bank.mstatus_ & ~(write_mask | csr::kMstatusSd)) | (val & write_mask);
    bank.mstatus_ = updated | ComputeMstatusSd(updated, bank.isa_);

    return ComputeMstatusWriteChanges(old_mstatus, bank.mstatus_);
  }

  static uint64_t ReadSie(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mie_ & bank.mideleg_ & kSupervisorIrqMask;
  }

  static uint8_t WriteSie(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t writable = bank.mideleg_ & kSupervisorIrqMask;
    bank.mie_ = (bank.mie_ & ~writable) | (val & writable);
    return csr_change::kNone;
  }

  static uint64_t ReadStvec(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.stvec_;
  }

  static uint8_t WriteStvec(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.stvec_ = LegalizeTvec(val);
    return csr_change::kNone;
  }

  static uint64_t ReadScounteren(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.scounteren_;
  }

  static uint8_t WriteScounteren(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t mask = bank.isa_.Has(IsaExt::ZICNTR) ? 0x7ULL : 0ULL;
    bank.scounteren_ = val & mask;
    return csr_change::kNone;
  }

  static uint64_t ReadSenvcfg(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.senvcfg_;
  }

  static uint8_t WriteSenvcfg(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t old = bank.senvcfg_;

    uint64_t writable = 0ULL;
    if (bank.isa_.Has(IsaExt::ZICBOZ)) {
      writable |= csr::kEnvcfgCbze;
    }
    if (bank.isa_.Has(IsaExt::ZICBOM)) {
      writable |= csr::kEnvcfgCbcfe | csr::kEnvcfgCbieMask;
    }

    uint64_t next = val & writable;
    if (((next & csr::kEnvcfgCbieMask) >> csr::kEnvcfgCbieShift) == 2ULL) {
      next &= ~csr::kEnvcfgCbieMask;
    }
    bank.senvcfg_ = next;

    // Only changing `CBZE` alters execution-mode gating for `cbo.zero`
    // (`HelperCboM` queries `CBCFE`/`CBIE` dynamically).
    return ((old ^ next) & csr::kEnvcfgCbze) != 0ULL ? csr_change::kExecMode : csr_change::kNone;
  }

  static uint64_t ReadSscratch(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.sscratch_;
  }

  static uint8_t WriteSscratch(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.sscratch_ = val;
    return csr_change::kNone;
  }

  static uint64_t ReadSepc(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.sepc_;
  }

  static uint8_t WriteSepc(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.sepc_ = val & bank.isa_.IalignMask();
    return csr_change::kNone;
  }

  static uint64_t ReadScause(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.scause_;
  }

  static uint8_t WriteScause(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.scause_ = val;
    return csr_change::kNone;
  }

  static uint64_t ReadStval(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.stval_;
  }

  static uint8_t WriteStval(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.stval_ = val;
    return csr_change::kNone;
  }

  static uint64_t ReadSip(const CsrBank& bank, const CpuState&, uint16_t) {
    return bank.EffectiveMip() & bank.mideleg_ & kSupervisorIrqMask;
  }

  static uint8_t WriteSip(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    // Per RISC-V Privileged Spec §4.1.4, only `SSIP` is writable via `sip`.
    const uint64_t writable = bank.mideleg_ & csr::kIrqSsip;
    bank.mip_ = (bank.mip_ & ~writable) | (val & writable);
    return csr_change::kNone;
  }

  static uint64_t ReadStimecmp(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.stimecmp_;
  }

  static uint8_t WriteStimecmp(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.stimecmp_ = val;
    return csr_change::kNone;
  }

  static uint64_t ReadSatp(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.satp_;
  }

  static uint8_t WriteSatp(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t mode = val >> csr::kSatpModeShift;
    // RISC-V Privileged Spec §4.1.11: unsupported `satp.MODE` writes are ignored cleanly.
    if (mode == csr::kSatpModeBare || mode == csr::kSatpModeSv39 || mode == csr::kSatpModeSv48 ||
        mode == csr::kSatpModeSv57) {
      bank.satp_ = val;
    }
    return csr_change::kNone;
  }

  // ---------------------------------------------------------------------------
  // Machine CSR Handlers
  // ---------------------------------------------------------------------------

  static uint64_t ReadMhartid(const CsrBank&, const CpuState& cpu, uint16_t) noexcept {
    return cpu.mhartid;
  }

  static uint64_t ReadMstatus(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mstatus_;
  }

  static uint8_t WriteMstatus(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t old_mstatus = bank.mstatus_;
    bank.mstatus_ = WriteMstatusValue(bank.mstatus_, val, bank.isa_);
    return ComputeMstatusWriteChanges(old_mstatus, bank.mstatus_);
  }

  static uint64_t ReadMisa(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.misa_;
  }

  static uint64_t ReadMedeleg(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.medeleg_;
  }

  static uint8_t WriteMedeleg(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.medeleg_ = bank.isa_.HasSupervisor() ? (val & kMedelegWritableMask) : 0ULL;
    return csr_change::kNone;
  }

  static uint64_t ReadMideleg(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mideleg_;
  }

  static uint8_t WriteMideleg(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.mideleg_ = bank.isa_.HasSupervisor() ? (val & kSupervisorIrqMask) : 0ULL;
    return csr_change::kNone;
  }

  static uint64_t ReadMie(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mie_;
  }

  static uint8_t WriteMie(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t mask = bank.isa_.HasSupervisor()
                              ? kMachineIrqMask
                              : (csr::kIrqMsip | csr::kIrqMtip | csr::kIrqMeip);
    bank.mie_ = val & mask;
    return csr_change::kNone;
  }

  static uint64_t ReadMtvec(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mtvec_;
  }

  static uint8_t WriteMtvec(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.mtvec_ = LegalizeTvec(val);
    return csr_change::kNone;
  }

  static uint64_t ReadMcounteren(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mcounteren_;
  }

  static uint8_t WriteMcounteren(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t mask = bank.isa_.Has(IsaExt::ZICNTR) ? 0x7ULL : 0ULL;
    bank.mcounteren_ = val & mask;
    return csr_change::kNone;
  }

  static uint64_t ReadMenvcfg(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.menvcfg_;
  }

  static uint8_t WriteMenvcfg(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t old = bank.menvcfg_;

    uint64_t writable = 0ULL;
    if (bank.isa_.Has(IsaExt::SSTC)) {
      writable |= csr::kMenvcfgStce;
    }
    if (bank.isa_.Has(IsaExt::SVPBMT)) {
      writable |= csr::kMenvcfgPbmte;
    }
    if (bank.isa_.Has(IsaExt::ZICBOZ)) {
      writable |= csr::kEnvcfgCbze;
    }
    if (bank.isa_.Has(IsaExt::ZICBOM)) {
      writable |= csr::kEnvcfgCbcfe | csr::kEnvcfgCbieMask;
    }

    uint64_t next = val & writable;
    // Per RISC-V CMO Spec §2.4, `CBIE == 0b10` is reserved (WARL -> `0b00`).
    if (((next & csr::kEnvcfgCbieMask) >> csr::kEnvcfgCbieShift) == 2ULL) {
      next &= ~csr::kEnvcfgCbieMask;
    }
    bank.menvcfg_ = next;
    if ((bank.menvcfg_ & csr::kMenvcfgStce) != 0ULL) {
      // Clear any legacy software-written `STIP` once `Sstc` owns `STIP`.
      bank.mip_ &= ~csr::kIrqStip;
    }

    // Architectural mutation domains for `menvcfg`:
    //   - `PBMTE` alters legal leaf PTE encodings (`kAddressTranslation`).
    //   - `CBZE` alters `cbo.zero` execution mode (`kExecMode`).
    //   - `STCE` alters timer IRQ ownership (`kInterruptOrTrapCtrl`).
    const uint64_t diff = old ^ next;
    uint8_t changes = csr_change::kNone;
    if ((diff & csr::kMenvcfgPbmte) != 0ULL) {
      changes |= csr_change::kAddressTranslation;
    }
    if ((diff & csr::kEnvcfgCbze) != 0ULL) {
      changes |= csr_change::kExecMode;
    }
    if ((diff & csr::kMenvcfgStce) != 0ULL) {
      changes |= csr_change::kInterruptOrTrapCtrl;
    }
    return changes;
  }

  static uint64_t ReadMscratch(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mscratch_;
  }

  static uint8_t WriteMscratch(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.mscratch_ = val;
    return csr_change::kNone;
  }

  static uint64_t ReadMepc(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mepc_;
  }

  static uint8_t WriteMepc(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.mepc_ = val & bank.isa_.IalignMask();
    return csr_change::kNone;
  }

  static uint64_t ReadMcause(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mcause_;
  }

  static uint8_t WriteMcause(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.mcause_ = val;
    return csr_change::kNone;
  }

  static uint64_t ReadMtval(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mtval_;
  }

  static uint8_t WriteMtval(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.mtval_ = val;
    return csr_change::kNone;
  }

  static uint64_t ReadMip(const CsrBank& bank, const CpuState&, uint16_t) {
    return bank.EffectiveMip();
  }

  static uint8_t WriteMip(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    if (!bank.isa_.HasSupervisor()) {
      return csr_change::kNone;
    }

    uint64_t writable = csr::kIrqSsip | csr::kIrqSeip;
    if (!bank.SstcTimerActive()) {
      writable |= csr::kIrqStip;
    }
    bank.mip_ = (bank.mip_ & ~writable) | (val & writable);
    return csr_change::kNone;
  }

  static uint8_t WriteMcycle(CsrBank& bank, CpuState& cpu, uint16_t, uint64_t val) noexcept {
    bank.mcycle_offset_ = val - cpu.instret;
    return csr_change::kNone;
  }

  static uint8_t WriteMinstret(CsrBank& bank, CpuState& cpu, uint16_t, uint64_t val) noexcept {
    // Keep `mcycle` (`cpu.instret + mcycle_offset_`) continuous across `minstret` writes.
    bank.mcycle_offset_ += cpu.instret - val;
    cpu.instret = val;
    return csr_change::kNone;
  }

  // ---------------------------------------------------------------------------
  // PMP & `Sdtrig` Thin Trampolines into `CsrBank`
  // ---------------------------------------------------------------------------

  static uint64_t ReadPmpCfg(const CsrBank& bank, const CpuState&, uint16_t addr) noexcept {
    return bank.ReadPmpCfg(addr);
  }

  static uint8_t WritePmpCfg(CsrBank& bank, CpuState&, uint16_t addr, uint64_t val) noexcept {
    return bank.WritePmpCfg(addr, val);
  }

  static uint64_t ReadPmpAddr(const CsrBank& bank, const CpuState&, uint16_t addr) noexcept {
    return bank.ReadPmpAddr(addr);
  }

  static uint8_t WritePmpAddr(CsrBank& bank, CpuState&, uint16_t addr, uint64_t val) noexcept {
    return bank.WritePmpAddr(addr, val);
  }

  static uint64_t ReadTselect(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.ReadTselect();
  }

  static uint8_t WriteTselect(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.WriteTselect(val);
    return csr_change::kNone;
  }

  static uint64_t ReadTdata(const CsrBank& bank, const CpuState&, uint16_t addr) noexcept {
    return bank.ReadTdata(addr);
  }

  static uint8_t WriteTdata(CsrBank& bank, CpuState&, uint16_t addr, uint64_t val) noexcept {
    return bank.WriteTdata(addr, val);
  }

  static uint64_t ReadTinfo(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.ReadTinfo();
  }

  // ---------------------------------------------------------------------------
  // Built-in RV64 CSR Master Table (62 entries: 6 U + 12 S + 44 M)
  // ---------------------------------------------------------------------------

  static constexpr std::array<StaticCsrEntry, kBuiltinCount> kBuiltinCsrTable = {{
      // --- Unprivileged Floating-Point CSRs (3) ---
      {CsrMeta{csr::kFflags, "fflags", PrivMode::USER, false, IsaExt::F}, csr_change::kNone,
       &CanAccessFpCsr, &ReadFflags, &WriteFflags},
      {CsrMeta{csr::kFrm, "frm", PrivMode::USER, false, IsaExt::F}, csr_change::kNone,
       &CanAccessFpCsr, &ReadFrm, &WriteFrm},
      {CsrMeta{csr::kFcsr, "fcsr", PrivMode::USER, false, IsaExt::F}, csr_change::kNone,
       &CanAccessFpCsr, &ReadFcsr, &WriteFcsr},

      // --- Unprivileged `Zicntr` Read-Only Counters (3) ---
      {CsrMeta{csr::kCycle, "cycle", PrivMode::USER, true, IsaExt::ZICNTR}, csr_change::kNone,
       &CanAccessCounterCsr, &ReadCycle, nullptr},
      {CsrMeta{csr::kTime, "time", PrivMode::USER, true, IsaExt::ZICNTR}, csr_change::kNone,
       &CanAccessCounterCsr, &ReadTime, nullptr},
      {CsrMeta{csr::kInstret, "instret", PrivMode::USER, true, IsaExt::ZICNTR}, csr_change::kNone,
       &CanAccessCounterCsr, &ReadInstret, nullptr},

      // --- Supervisor Trap Setup & Configuration CSRs (5) ---
      {CsrMeta{csr::kSstatus, "sstatus", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_change::kNone, nullptr, &ReadSstatus, &WriteSstatus},
      {CsrMeta{csr::kSie, "sie", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_change::kInterruptOrTrapCtrl, nullptr, &ReadSie, &WriteSie},
      {CsrMeta{csr::kStvec, "stvec", PrivMode::SUPERVISOR, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadStvec, &WriteStvec},
      {CsrMeta{csr::kScounteren, "scounteren", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_change::kNone, nullptr, &ReadScounteren, &WriteScounteren},
      {CsrMeta{csr::kSenvcfg, "senvcfg", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_change::kNone, nullptr, &ReadSenvcfg, &WriteSenvcfg},

      // --- Supervisor Trap Handling, Timer & Translation CSRs (7) ---
      {CsrMeta{csr::kSscratch, "sscratch", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_change::kNone, nullptr, &ReadSscratch, &WriteSscratch},
      {CsrMeta{csr::kSepc, "sepc", PrivMode::SUPERVISOR, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadSepc, &WriteSepc},
      {CsrMeta{csr::kScause, "scause", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_change::kNone, nullptr, &ReadScause, &WriteScause},
      {CsrMeta{csr::kStval, "stval", PrivMode::SUPERVISOR, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadStval, &WriteStval},
      {CsrMeta{csr::kSip, "sip", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_change::kInterruptOrTrapCtrl, nullptr, &ReadSip, &WriteSip},
      {CsrMeta{csr::kStimecmp, "stimecmp", PrivMode::SUPERVISOR, false, IsaExt::SSTC},
       csr_change::kInterruptOrTrapCtrl, &CanAccessStimecmp, &ReadStimecmp, &WriteStimecmp},
      {CsrMeta{csr::kSatp, "satp", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_change::kAddressTranslation, &CanAccessSatp, &ReadSatp, &WriteSatp},

      // --- Machine Read-Only Information CSRs (5) ---
      {CsrMeta{csr::kMvendorid, "mvendorid", PrivMode::MACHINE, true, std::nullopt},
       csr_change::kNone, nullptr, &ReadZero, nullptr},
      {CsrMeta{csr::kMarchid, "marchid", PrivMode::MACHINE, true, std::nullopt}, csr_change::kNone,
       nullptr, &ReadZero, nullptr},
      {CsrMeta{csr::kMimpid, "mimpid", PrivMode::MACHINE, true, std::nullopt}, csr_change::kNone,
       nullptr, &ReadZero, nullptr},
      {CsrMeta{csr::kMhartid, "mhartid", PrivMode::MACHINE, true, std::nullopt}, csr_change::kNone,
       nullptr, &ReadMhartid, nullptr},
      {CsrMeta{csr::kMconfigptr, "mconfigptr", PrivMode::MACHINE, true, std::nullopt},
       csr_change::kNone, nullptr, &ReadZero, nullptr},

      // --- Machine Trap Setup & Configuration CSRs (9) ---
      {CsrMeta{csr::kMstatus, "mstatus", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadMstatus, &WriteMstatus},
      {CsrMeta{csr::kMisa, "misa", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadMisa, &WriteIgnore},
      {CsrMeta{csr::kMedeleg, "medeleg", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadMedeleg, &WriteMedeleg},
      {CsrMeta{csr::kMideleg, "mideleg", PrivMode::MACHINE, false, std::nullopt},
       csr_change::kInterruptOrTrapCtrl, nullptr, &ReadMideleg, &WriteMideleg},
      {CsrMeta{csr::kMie, "mie", PrivMode::MACHINE, false, std::nullopt},
       csr_change::kInterruptOrTrapCtrl, nullptr, &ReadMie, &WriteMie},
      {CsrMeta{csr::kMtvec, "mtvec", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadMtvec, &WriteMtvec},
      {CsrMeta{csr::kMcounteren, "mcounteren", PrivMode::MACHINE, false, std::nullopt},
       csr_change::kNone, nullptr, &ReadMcounteren, &WriteMcounteren},
      {CsrMeta{csr::kMenvcfg, "menvcfg", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadMenvcfg, &WriteMenvcfg},
      {CsrMeta{csr::kMcountinhibit, "mcountinhibit", PrivMode::MACHINE, false, std::nullopt},
       csr_change::kNone, nullptr, &ReadZero, &WriteIgnore},

      // --- Machine Trap Handling CSRs (5) ---
      {CsrMeta{csr::kMscratch, "mscratch", PrivMode::MACHINE, false, std::nullopt},
       csr_change::kNone, nullptr, &ReadMscratch, &WriteMscratch},
      {CsrMeta{csr::kMepc, "mepc", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadMepc, &WriteMepc},
      {CsrMeta{csr::kMcause, "mcause", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadMcause, &WriteMcause},
      {CsrMeta{csr::kMtval, "mtval", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadMtval, &WriteMtval},
      {CsrMeta{csr::kMip, "mip", PrivMode::MACHINE, false, std::nullopt},
       csr_change::kInterruptOrTrapCtrl, nullptr, &ReadMip, &WriteMip},

      // --- Machine Performance Counters (2) ---
      {CsrMeta{csr::kMcycle, "mcycle", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadCycle, &WriteMcycle},
      {CsrMeta{csr::kMinstret, "minstret", PrivMode::MACHINE, false, std::nullopt},
       csr_change::kNone, nullptr, &ReadInstret, &WriteMinstret},

      // --- Physical Memory Protection (PMP) CSRs (18: `pmpcfg0/2` + `pmpaddr0..15`) ---
      {CsrMeta{csr::kPmpcfg0, "pmpcfg0", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadPmpCfg, &WritePmpCfg},
      {CsrMeta{csr::kPmpcfg2, "pmpcfg2", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadPmpCfg, &WritePmpCfg},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 0U), "pmpaddr0", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 1U), "pmpaddr1", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 2U), "pmpaddr2", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 3U), "pmpaddr3", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 4U), "pmpaddr4", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 5U), "pmpaddr5", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 6U), "pmpaddr6", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 7U), "pmpaddr7", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 8U), "pmpaddr8", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 9U), "pmpaddr9", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 10U), "pmpaddr10", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 11U), "pmpaddr11", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 12U), "pmpaddr12", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 13U), "pmpaddr13", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 14U), "pmpaddr14", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 15U), "pmpaddr15", PrivMode::MACHINE, false,
               std::nullopt},
       csr_change::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},

      // --- Architectural `Sdtrig` Debug / Trace Trigger CSRs (5) ---
      {CsrMeta{csr::kTselect, "tselect", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadTselect, &WriteTselect},
      {CsrMeta{csr::kTdata1, "tdata1", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadTdata, &WriteTdata},
      {CsrMeta{csr::kTdata2, "tdata2", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadTdata, &WriteTdata},
      {CsrMeta{csr::kTdata3, "tdata3", PrivMode::MACHINE, false, std::nullopt}, csr_change::kNone,
       nullptr, &ReadTdata, &WriteTdata},
      {CsrMeta{csr::kTinfo, "tinfo", PrivMode::MACHINE, true, std::nullopt}, csr_change::kNone,
       nullptr, &ReadTinfo, nullptr},
  }};
};

namespace {

struct BuiltinCsrIndexResult {
  std::array<int8_t, CsrBank::kCsrSpaceSize> index{};
  bool valid = true;
};

// Extracts the public `CsrMeta` projection directly from `kBuiltinCsrTable` at
// compile time so metadata and dispatch handlers can never drift.
consteval std::array<CsrMeta, CsrStaticTable::kBuiltinCount> BuildBuiltinCsrMetas() {
  std::array<CsrMeta, CsrStaticTable::kBuiltinCount> metas{};
  for (std::size_t i = 0U; i < CsrStaticTable::kBuiltinCount; ++i) {
    metas[i] = CsrStaticTable::kBuiltinCsrTable[i].meta;
  }
  return metas;
}

// Builds the O(1) 4 KiB `.rodata` CSR lookup index (`-1` for unmapped slots)
// and validates every structural invariant of `kBuiltinCsrTable` at compile time.
consteval BuiltinCsrIndexResult BuildBuiltinCsrIndex() {
  BuiltinCsrIndexResult res{};
  res.index.fill(-1);

  if (CsrStaticTable::kBuiltinCsrTable.size() > 127U) {
    res.valid = false;
    return res;
  }

  for (std::size_t i = 0U; i < CsrStaticTable::kBuiltinCsrTable.size(); ++i) {
    const CsrStaticTable::StaticCsrEntry& entry = CsrStaticTable::kBuiltinCsrTable[i];
    const CsrMeta& meta = entry.meta;

    if (meta.addr >= CsrBank::kCsrSpaceSize) {
      res.valid = false;
      return res;
    }
    if (res.index[meta.addr] >= 0) {
      res.valid = false;
      return res;
    }
    if (meta.name == nullptr || meta.name[0] == '\0') {
      res.valid = false;
      return res;
    }
    if (entry.read == nullptr) {
      res.valid = false;
      return res;
    }
    if (meta.read_only ? (entry.write != nullptr) : (entry.write == nullptr)) {
      res.valid = false;
      return res;
    }

    res.index[meta.addr] = static_cast<int8_t>(i);
  }

  return res;
}

constexpr std::array<CsrMeta, CsrStaticTable::kBuiltinCount> kBuiltinCsrMetas =
    BuildBuiltinCsrMetas();
constexpr BuiltinCsrIndexResult kBuiltinCsrIndexResult = BuildBuiltinCsrIndex();
constexpr std::array<int8_t, CsrBank::kCsrSpaceSize> kBuiltinCsrIndex =
    kBuiltinCsrIndexResult.index;

static_assert(std::is_trivially_copyable_v<CsrMeta>, "CsrMeta must remain trivially copyable");
static_assert(CsrStaticTable::kBuiltinCsrTable.size() == 62U,
              "Built-in RV64 CSR table must contain all 62 architectural CSRs");
static_assert(CsrStaticTable::kBuiltinCsrTable.size() <= 127U,
              "Built-in CSR table indices must fit in int8_t");
static_assert(kBuiltinCsrIndexResult.valid,
              "Built-in CSR table failed compile-time integrity validation");

}  // namespace

CsrBank::CsrBank(const IsaConfig& isa) : isa_(isa), misa_(isa.MisaValue()) {
  Reset();
}

void CsrBank::Reset() noexcept {
  // Restore RV64 `UXL = 2` and `SXL = 2` in `mstatus` for implemented modes
  // while clearing all dynamic privilege, interrupt, trap, PMP, and trigger state.
  mstatus_ = 0ULL;
  if (isa_.HasUser()) {
    mstatus_ |= uint64_t{2} << csr::kMstatusUxlShift;
  } else {
    // On M-only configurations (`!HasUser()`), `MPP = 0` is illegal; initialize
    // `MPP` to the lowest (and only) implemented privilege mode (`MACHINE`).
    mstatus_ |= static_cast<uint64_t>(PrivMode::MACHINE) << csr::kMstatusMppShift;
  }
  if (isa_.HasSupervisor()) {
    mstatus_ |= uint64_t{2} << csr::kMstatusSxlShift;
  }

  medeleg_ = 0ULL;
  mideleg_ = 0ULL;
  mie_ = 0ULL;
  mtvec_ = 0ULL;
  mcounteren_ = 0ULL;
  menvcfg_ = 0ULL;
  mscratch_ = 0ULL;
  mepc_ = 0ULL;
  mcause_ = 0ULL;
  mtval_ = 0ULL;
  mip_ = 0ULL;
  hw_irq_pending_ = 0ULL;
  mcycle_offset_ = 0ULL;

  stvec_ = 0ULL;
  scounteren_ = 0ULL;
  senvcfg_ = 0ULL;
  sscratch_ = 0ULL;
  sepc_ = 0ULL;
  scause_ = 0ULL;
  stval_ = 0ULL;
  stimecmp_ = 0ULL;
  satp_ = 0ULL;

  pmp_.Reset();
  triggers_.Reset();
}

std::span<const CsrMeta> CsrBank::BuiltinCsrs() noexcept {
  return kBuiltinCsrMetas;
}

Status CsrBank::RegisterCsr(CsrDescriptor desc) {
  if (desc.addr >= kCsrSpaceSize) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "CSR address must be a 12-bit value (< 4096)");
  }

  // Normalize null CSR names so `ImplementedCsrs()` callers can safely assume
  // every entry carries a valid non-null C-string.
  if (desc.name == nullptr) {
    desc.name = "";
  }

  for (CsrDescriptor& existing : custom_descriptors_) {
    if (existing.addr == desc.addr) {
      existing = std::move(desc);
      return Status::Ok();
    }
  }

  custom_descriptors_.push_back(std::move(desc));
  return Status::Ok();
}

const CsrDescriptor* CsrBank::FindCustomDescriptor(uint16_t addr) const noexcept {
  if (custom_descriptors_.empty()) {
    return nullptr;
  }

  for (const CsrDescriptor& desc : custom_descriptors_) {
    if (desc.addr == addr) {
      return &desc;
    }
  }

  return nullptr;
}

bool CsrBank::IsImplemented(uint16_t addr) const noexcept {
  if (addr >= kCsrSpaceSize) {
    return false;
  }

  if (const CsrDescriptor* custom = FindCustomDescriptor(addr); custom != nullptr) {
    return !custom->required_ext.has_value() || isa_.Has(*custom->required_ext);
  }

  const int8_t idx = kBuiltinCsrIndex[addr];
  if (idx < 0) {
    return false;
  }

  return IsImplementedForIsa(CsrStaticTable::kBuiltinCsrTable[static_cast<std::size_t>(idx)].meta,
                             isa_);
}

std::vector<CsrMeta> CsrBank::ImplementedCsrs() const {
  std::vector<CsrMeta> result;
  result.reserve(kBuiltinCsrMetas.size() + custom_descriptors_.size());

  // Emit all ISA-enabled built-in CSRs in declaration order, substituting any
  // custom overlay registered at the same address in place to prevent duplicates.
  for (const CsrMeta& meta : kBuiltinCsrMetas) {
    if (const CsrDescriptor* custom = FindCustomDescriptor(meta.addr); custom != nullptr) {
      if (!custom->required_ext.has_value() || isa_.Has(*custom->required_ext)) {
        result.push_back(CsrMeta{
            .addr = custom->addr,
            .name = custom->name,
            .min_priv = custom->min_priv,
            .read_only = custom->read_only,
            .required_ext = custom->required_ext,
        });
      }
      continue;
    }

    if (IsImplementedForIsa(meta, isa_)) {
      result.push_back(meta);
    }
  }

  // Append any custom CSRs registered at non-builtin addresses.
  if (!custom_descriptors_.empty()) {
    for (const CsrDescriptor& desc : custom_descriptors_) {
      if (kBuiltinCsrIndex[desc.addr] >= 0) {
        continue;
      }
      if (!desc.required_ext.has_value() || isa_.Has(*desc.required_ext)) {
        result.push_back(CsrMeta{
            .addr = desc.addr,
            .name = desc.name,
            .min_priv = desc.min_priv,
            .read_only = desc.read_only,
            .required_ext = desc.required_ext,
        });
      }
    }
  }

  return result;
}

bool CsrBank::CanAccess(const CsrDescriptor& desc, const CpuState& cpu) const noexcept {
  if (static_cast<uint8_t>(cpu.priv) < static_cast<uint8_t>(desc.min_priv)) {
    return false;
  }

  if (desc.required_ext.has_value() && !isa_.Has(*desc.required_ext)) {
    return false;
  }

  if (desc.can_access && !desc.can_access(*this, cpu)) {
    return false;
  }

  return true;
}

uint8_t CsrBank::InvokeWrite(const CsrDescriptor& desc, CpuState& cpu, uint64_t val) {
  if (desc.write_with_changes) {
    return static_cast<uint8_t>(desc.write_changes | desc.write_with_changes(*this, cpu, val));
  }

  desc.write(*this, cpu, val);
  return desc.write_changes;
}

CsrResult CsrBank::Read(uint16_t addr, const CpuState& cpu) const {
  if (addr >= kCsrSpaceSize) {
    return CsrResult{false, 0};
  }

  if (const CsrDescriptor* custom = FindCustomDescriptor(addr); custom != nullptr) {
    if (!custom->read || !CanAccess(*custom, cpu)) {
      return CsrResult{false, 0};
    }
    return CsrResult{true, custom->read(*this, cpu)};
  }

  const int8_t idx = kBuiltinCsrIndex[addr];
  if (idx < 0) {
    return CsrResult{false, 0};
  }

  const CsrStaticTable::StaticCsrEntry& entry =
      CsrStaticTable::kBuiltinCsrTable[static_cast<std::size_t>(idx)];
  if (!IsImplementedForIsa(entry.meta, isa_)) {
    return CsrResult{false, 0};
  }
  if (static_cast<uint8_t>(cpu.priv) < static_cast<uint8_t>(entry.meta.min_priv)) {
    return CsrResult{false, 0};
  }
  if (entry.can_access != nullptr && !entry.can_access(*this, cpu, addr)) {
    return CsrResult{false, 0};
  }

  return CsrResult{true, entry.read(*this, cpu, addr)};
}

CsrWriteResult CsrBank::WriteWithChanges(uint16_t addr, CpuState& cpu, uint64_t val) {
  if (addr >= kCsrSpaceSize) {
    return CsrWriteResult{false, csr_change::kNone};
  }

  if (const CsrDescriptor* custom = FindCustomDescriptor(addr); custom != nullptr) {
    const bool has_writer = custom->write || custom->write_with_changes;
    if (custom->read_only || !has_writer || !CanAccess(*custom, cpu)) {
      return CsrWriteResult{false, csr_change::kNone};
    }
    return CsrWriteResult{true, InvokeWrite(*custom, cpu, val)};
  }

  const int8_t idx = kBuiltinCsrIndex[addr];
  if (idx < 0) {
    return CsrWriteResult{false, csr_change::kNone};
  }

  const CsrStaticTable::StaticCsrEntry& entry =
      CsrStaticTable::kBuiltinCsrTable[static_cast<std::size_t>(idx)];
  if (entry.meta.read_only || !IsImplementedForIsa(entry.meta, isa_)) {
    return CsrWriteResult{false, csr_change::kNone};
  }
  if (static_cast<uint8_t>(cpu.priv) < static_cast<uint8_t>(entry.meta.min_priv)) {
    return CsrWriteResult{false, csr_change::kNone};
  }
  if (entry.can_access != nullptr && !entry.can_access(*this, cpu, addr)) {
    return CsrWriteResult{false, csr_change::kNone};
  }

  const uint8_t dynamic_changes = entry.write(*this, cpu, addr, val);
  return CsrWriteResult{true, static_cast<uint8_t>(entry.write_changes | dynamic_changes)};
}

bool CsrBank::Write(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed) {
  const CsrWriteResult res = WriteWithChanges(addr, cpu, val);
  context_changed = (res.changes & csr_change::kContextChangedMask) != 0U;
  return res.ok;
}

CsrResult CsrBank::DebugRead(uint16_t addr, const CpuState& cpu) const {
  if (addr >= kCsrSpaceSize) {
    return CsrResult{false, 0};
  }

  if (const CsrDescriptor* custom = FindCustomDescriptor(addr); custom != nullptr) {
    if (!custom->read) {
      return CsrResult{false, 0};
    }
    if (custom->required_ext.has_value() && !isa_.Has(*custom->required_ext)) {
      return CsrResult{false, 0};
    }
    return CsrResult{true, custom->read(*this, cpu)};
  }

  const int8_t idx = kBuiltinCsrIndex[addr];
  if (idx < 0) {
    return CsrResult{false, 0};
  }

  const CsrStaticTable::StaticCsrEntry& entry =
      CsrStaticTable::kBuiltinCsrTable[static_cast<std::size_t>(idx)];
  if (!IsImplementedForIsa(entry.meta, isa_)) {
    return CsrResult{false, 0};
  }

  return CsrResult{true, entry.read(*this, cpu, addr)};
}

CsrWriteResult CsrBank::DebugWriteWithChanges(uint16_t addr, CpuState& cpu, uint64_t val) {
  if (addr >= kCsrSpaceSize) {
    return CsrWriteResult{false, csr_change::kNone};
  }

  if (const CsrDescriptor* custom = FindCustomDescriptor(addr); custom != nullptr) {
    const bool has_writer = custom->write || custom->write_with_changes;
    if (custom->read_only || !has_writer) {
      return CsrWriteResult{false, csr_change::kNone};
    }
    if (custom->required_ext.has_value() && !isa_.Has(*custom->required_ext)) {
      return CsrWriteResult{false, csr_change::kNone};
    }
    return CsrWriteResult{true, InvokeWrite(*custom, cpu, val)};
  }

  const int8_t idx = kBuiltinCsrIndex[addr];
  if (idx < 0) {
    return CsrWriteResult{false, csr_change::kNone};
  }

  const CsrStaticTable::StaticCsrEntry& entry =
      CsrStaticTable::kBuiltinCsrTable[static_cast<std::size_t>(idx)];
  if (entry.meta.read_only || !IsImplementedForIsa(entry.meta, isa_)) {
    return CsrWriteResult{false, csr_change::kNone};
  }

  const uint8_t dynamic_changes = entry.write(*this, cpu, addr, val);
  return CsrWriteResult{true, static_cast<uint8_t>(entry.write_changes | dynamic_changes)};
}

bool CsrBank::DebugWrite(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed) {
  const CsrWriteResult res = DebugWriteWithChanges(addr, cpu, val);
  context_changed = (res.changes & csr_change::kContextChangedMask) != 0U;
  return res.ok;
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

bool CsrBank::CanExecuteCboZero(PrivMode priv) const noexcept {
  if (!isa_.Has(IsaExt::ZICBOZ)) {
    return false;
  }

  if (priv == PrivMode::MACHINE) {
    return true;
  }
  if (priv == PrivMode::SUPERVISOR) {
    return (menvcfg_ & csr::kEnvcfgCbze) != 0ULL;
  }

  return ((menvcfg_ & senvcfg_) & csr::kEnvcfgCbze) != 0ULL;
}

bool CsrBank::CanExecuteCboCleanFlush(PrivMode priv) const noexcept {
  if (!isa_.Has(IsaExt::ZICBOM)) {
    return false;
  }

  if (priv == PrivMode::MACHINE) {
    return true;
  }
  if (priv == PrivMode::SUPERVISOR) {
    return (menvcfg_ & csr::kEnvcfgCbcfe) != 0ULL;
  }

  return ((menvcfg_ & senvcfg_) & csr::kEnvcfgCbcfe) != 0ULL;
}

uint8_t CsrBank::EffectiveCboInvalMode(PrivMode priv) const noexcept {
  if (!isa_.Has(IsaExt::ZICBOM)) {
    return 0U;
  }

  if (priv == PrivMode::MACHINE) {
    return static_cast<uint8_t>(csr::kEnvcfgCbieInval);
  }

  const uint8_t m_cbie =
      static_cast<uint8_t>((menvcfg_ & csr::kEnvcfgCbieMask) >> csr::kEnvcfgCbieShift);
  if (priv == PrivMode::SUPERVISOR) {
    return m_cbie;
  }

  // U-mode requires BOTH `menvcfg.CBIE != 0` and `senvcfg.CBIE != 0`; if either
  // degrades `cbo.inval` to flush (`0b01`), the effective U-mode action is flush.
  const uint8_t s_cbie =
      static_cast<uint8_t>((senvcfg_ & csr::kEnvcfgCbieMask) >> csr::kEnvcfgCbieShift);
  if (m_cbie == 0U || s_cbie == 0U) {
    return 0U;
  }

  return (m_cbie == csr::kEnvcfgCbieFlush || s_cbie == csr::kEnvcfgCbieFlush)
             ? static_cast<uint8_t>(csr::kEnvcfgCbieFlush)
             : static_cast<uint8_t>(csr::kEnvcfgCbieInval);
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

uint64_t CsrBank::ReadPmpCfg(uint16_t addr) const noexcept {
  return pmp_.ReadCfg(addr);
}

uint8_t CsrBank::WritePmpCfg(uint16_t addr, uint64_t val) noexcept {
  return pmp_.WriteCfg(addr, val) ? csr_change::kPmp : csr_change::kNone;
}

uint64_t CsrBank::ReadPmpAddr(uint16_t addr) const noexcept {
  return pmp_.ReadAddr(addr);
}

uint8_t CsrBank::WritePmpAddr(uint16_t addr, uint64_t val) noexcept {
  return pmp_.WriteAddr(addr, val) ? csr_change::kPmp : csr_change::kNone;
}

uint64_t CsrBank::ReadTselect() const noexcept {
  return triggers_.ReadTselect();
}

void CsrBank::WriteTselect(uint64_t val) noexcept {
  triggers_.WriteTselect(val);
}

uint64_t CsrBank::ReadTdata(uint16_t addr) const noexcept {
  return triggers_.ReadTdata(addr);
}

uint8_t CsrBank::WriteTdata(uint16_t addr, uint64_t val) noexcept {
  return triggers_.WriteTdata(addr, val, isa_) ? csr_change::kTriggers : csr_change::kNone;
}

uint64_t CsrBank::ReadTinfo() const noexcept {
  return TriggerUnit::ReadTinfo();
}

}  // namespace prism
