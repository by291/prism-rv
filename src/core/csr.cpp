// =============================================================================
// core/csr.cpp — Static RISC-V CSR Table & Architectural CSR Bank Implementation
// =============================================================================

#include "core/csr.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <type_traits>
#include <utility>

#include "core/watchpoint.hpp"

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
uint64_t ComputeMstatusSd(uint64_t mstatus, const IsaConfig& isa) noexcept {
  if (isa.Has(IsaExt::F) && (mstatus & csr::kMstatusFsMask) == csr::kMstatusFsDirty) {
    return csr::kMstatusSd;
  }

  return 0ULL;
}

// Computes exact post-write `csr_effect::*` flags for a `mstatus` / `sstatus`
// transition so callers flush only what actually changed:
//   - `SUM`/`MXR`/`MPRV`/`MPP`: sync 4-bank SoftTLB + exit slice (no vaddr flush).
//   - `FS`: flush vaddr TB & JumpCache (specialized by `TbSpecFlags::fs_state`).
//   - `MIE`/`SIE` 0->1 or `TVM`/`TW`/`TSR`: exit slice only for dispatcher re-check.
//   - Clearing `MIE`/`SIE` 1->0 alone: zero side effects (Linux hot path).
constexpr uint8_t ComputeMstatusWriteEffects(uint64_t old_mstatus, uint64_t new_mstatus) noexcept {
  const uint64_t changed = old_mstatus ^ new_mstatus;
  uint8_t effects = csr_effect::kNone;

  if ((changed & csr::kMstatusTranslationMask) != 0ULL) {
    effects |= csr_effect::kSyncTlb | csr_effect::kExitSlice;
    if ((changed & csr::kMstatusMxr) != 0ULL) {
      effects |= csr_effect::kMxrChanged;
    }
  }

  if ((changed & csr::kMstatusFsMask) != 0ULL) {
    effects |= csr_effect::kFlushVaddr | csr_effect::kExitSlice;
  }

  const bool irq_enabled =
      (((~old_mstatus) & new_mstatus & (csr::kMstatusMie | csr::kMstatusSie)) != 0ULL);
  const bool trap_ctrl_changed =
      ((changed & (csr::kMstatusTvm | csr::kMstatusTw | csr::kMstatusTsr)) != 0ULL);
  if (irq_enabled || trap_ctrl_changed) {
    effects |= csr_effect::kExitSlice;
  }

  return effects;
}

// Computes post-write `csr_effect::*` flags for FP CSR writes (`fflags`/`frm`/`fcsr`):
// only transitioning `mstatus.FS` (`Clean -> Dirty`) or flipping `frm_invalid`
// (`frm >= 5`) invalidates vaddr/JumpCache TB specialization bindings.
constexpr uint8_t ComputeFpCsrWriteEffects(uint8_t old_fs, uint8_t new_fs, uint32_t old_fcsr,
                                           uint32_t new_fcsr) noexcept {
  if (old_fs != new_fs || csr::IsFrmInvalid(old_fcsr) != csr::IsFrmInvalid(new_fcsr)) {
    return csr_effect::kFlushVaddr | csr_effect::kExitSlice;
  }

  return csr_effect::kNone;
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
constexpr uint8_t kPmpcfgLockBit = csr::kPmpL;
constexpr uint8_t kPmpcfgAddrModeMask = csr::kPmpAddrModeMask;
constexpr uint8_t kPmpcfgAddrModeTor = csr::kPmpModeTor;

// RV64 `pmpaddr*` stores 54 address bits `[55:2]` (bits `[63:54]` are WPRI 0).
constexpr uint64_t kPmpaddrMask = (uint64_t{1} << 54) - 1ULL;
constexpr int kPmpaddrWidthBits = 54;

// Post-write effects when a PMP configuration or address register mutates:
// flush all 4 SoftTLB banks (including `MACHINE` for locked entries), resync
// active TLB state, flush vaddr/JumpCache entries, and exit the current slice.
constexpr uint8_t kPmpWriteEffects = csr_effect::kFlushAllTlb | csr_effect::kSyncTlb |
                                     csr_effect::kFlushVaddr | csr_effect::kExitSlice;

// Legalizes a written RV64 `mcontrol6` (`tdata1`) value per RISC-V Debug Spec
// v1.0 §5.7.11:
//   - Supported `type` is `6` (`mcontrol6`); writes with `type != 6` (such as
//     `0` or `15` to disable) legalize to a disabled `mcontrol6` (`6ULL << 60`).
//   - `dmode = 0`, `select = 0`, `timing = 0`, `size = 0`, `action = 0`,
//     `chain = 0`, `vs = 0`, `vu = 0`, `hit1 = 0`, `uncertain = 0`.
//   - `match` supports `0` (exact) and `1` (NAPOT); other values legalize to `0`.
//   - `s` and `u` privilege bits are gated by `isa.HasSupervisor()` / `HasUser()`.
uint64_t LegalizeMcontrol6(uint64_t raw, const IsaConfig& isa) noexcept {
  if ((raw & csr::kMcontrol6TypeMask) != csr::kMcontrol6Type) {
    return csr::kMcontrol6Type;
  }

  uint64_t out = csr::kMcontrol6Type;
  out |= (raw & csr::kMcontrol6Hit0);

  const uint64_t match_field = raw & csr::kMcontrol6MatchMask;
  if (match_field == csr::kMcontrol6MatchNapot) {
    out |= csr::kMcontrol6MatchNapot;
  }

  out |= (raw & csr::kMcontrol6M);
  if (isa.HasSupervisor()) {
    out |= (raw & csr::kMcontrol6S);
  }
  if (isa.HasUser()) {
    out |= (raw & csr::kMcontrol6U);
  }

  out |= (raw & (csr::kMcontrol6Execute | csr::kMcontrol6Store | csr::kMcontrol6Load));
  return out;
}

// Decodes an inclusive 64-bit address range `[out_base, out_end]` from a
// legalized `mcontrol6` value and `tdata2`.
void DecodeMcontrol6Range(uint64_t tdata1, uint64_t tdata2, Addr& out_base,
                          Addr& out_end) noexcept {
  if ((tdata1 & csr::kMcontrol6MatchMask) == csr::kMcontrol6MatchNapot) {
    // Trailing ones in `tdata2` encode the power-of-two NAPOT size:
    //   `mask = tdata2 ^ (tdata2 + 1)`.
    // For `tdata2 == ~0ULL`, `tdata2 + 1` wraps to `0` and `mask == ~0ULL`,
    // matching the entire 64-bit address space `[0, ~0ULL]` cleanly.
    const uint64_t mask = tdata2 ^ (tdata2 + 1ULL);
    out_base = tdata2 & ~mask;
    out_end = out_base | mask;
    return;
  }

  out_base = tdata2;
  out_end = tdata2;
}

// Post-write effects when an armed or disarmed `Sdtrig` trigger changes state:
// flush all 4 SoftTLB banks (evicting newly watched data pages), flush hart-local
// vaddr/JumpCache entries (preventing stale TBs from spanning execute triggers),
// and zero `exec_budget` so the next instruction observes the change immediately.
constexpr uint8_t kTriggerWriteEffects =
    csr_effect::kFlushAllTlb | csr_effect::kFlushVaddr | csr_effect::kExitSlice;

// Writes an RV64 `pmpcfg*` register while preserving any byte whose `L` (Lock)
// bit is already set and legalizing reserved `R=0 && W=1` encodings to
// `R=0 && W=0` (RISC-V Privileged Spec §3.7.1, base PMP without Smepmp).
void WritePmpcfgRespectingLock(uint64_t& cfg_reg, uint64_t val) noexcept {
  const uint64_t sanitized = val & kPmpcfgWritableMask;
  uint64_t next = cfg_reg;

  for (unsigned byte_idx = 0U; byte_idx < 8U; ++byte_idx) {
    const unsigned shift = byte_idx * 8U;
    const uint8_t cur_byte = static_cast<uint8_t>((cfg_reg >> shift) & 0xFFULL);
    if ((cur_byte & kPmpcfgLockBit) != 0U) {
      continue;
    }

    uint8_t next_byte = static_cast<uint8_t>((sanitized >> shift) & 0xFFULL);
    if ((next_byte & (csr::kPmpR | csr::kPmpW)) == csr::kPmpW) {
      next_byte &= static_cast<uint8_t>(~csr::kPmpW);
    }

    const uint64_t lane_mask = 0xFFULL << shift;
    next = (next & ~lane_mask) | (static_cast<uint64_t>(next_byte) << shift);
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
    uint8_t write_effects;   // Static `csr_effect::*` OR'd with `write(...)` return.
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
    return csr_effect::kNone;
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

    return ComputeFpCsrWriteEffects(old_fs, bank.FsState(), old_fcsr, cpu.fcsr);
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

    return ComputeFpCsrWriteEffects(old_fs, bank.FsState(), old_fcsr, cpu.fcsr);
  }

  static uint64_t ReadFcsr(const CsrBank&, const CpuState& cpu, uint16_t) noexcept {
    return static_cast<uint64_t>(cpu.fcsr) & csr::kFcsrMask;
  }

  static uint8_t WriteFcsr(CsrBank& bank, CpuState& cpu, uint16_t, uint64_t val) noexcept {
    const uint8_t old_fs = bank.FsState();
    const uint32_t old_fcsr = cpu.fcsr;

    cpu.fcsr = static_cast<uint32_t>(val & csr::kFcsrMask);
    (void)bank.MarkFsDirty();

    return ComputeFpCsrWriteEffects(old_fs, bank.FsState(), old_fcsr, cpu.fcsr);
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

    return ComputeMstatusWriteEffects(old_mstatus, bank.mstatus_);
  }

  static uint64_t ReadSie(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mie_ & bank.mideleg_ & kSupervisorIrqMask;
  }

  static uint8_t WriteSie(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t writable = bank.mideleg_ & kSupervisorIrqMask;
    bank.mie_ = (bank.mie_ & ~writable) | (val & writable);
    return csr_effect::kNone;
  }

  static uint64_t ReadStvec(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.stvec_;
  }

  static uint8_t WriteStvec(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.stvec_ = LegalizeTvec(val);
    return csr_effect::kNone;
  }

  static uint64_t ReadScounteren(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.scounteren_;
  }

  static uint8_t WriteScounteren(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t mask = bank.isa_.Has(IsaExt::ZICNTR) ? 0x7ULL : 0ULL;
    bank.scounteren_ = val & mask;
    return csr_effect::kNone;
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

    // Only changing `CBZE` alters `TbSpecFlags::cboz_enabled` (`HelperCboM`
    // queries `CBCFE`/`CBIE` live), avoiding flushes on no-op context switches.
    return ((old ^ next) & csr::kEnvcfgCbze) != 0ULL
               ? static_cast<uint8_t>(csr_effect::kFlushVaddr | csr_effect::kExitSlice)
               : csr_effect::kNone;
  }

  static uint64_t ReadSscratch(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.sscratch_;
  }

  static uint8_t WriteSscratch(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.sscratch_ = val;
    return csr_effect::kNone;
  }

  static uint64_t ReadSepc(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.sepc_;
  }

  static uint8_t WriteSepc(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.sepc_ = val & bank.isa_.IalignMask();
    return csr_effect::kNone;
  }

  static uint64_t ReadScause(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.scause_;
  }

  static uint8_t WriteScause(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.scause_ = val;
    return csr_effect::kNone;
  }

  static uint64_t ReadStval(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.stval_;
  }

  static uint8_t WriteStval(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.stval_ = val;
    return csr_effect::kNone;
  }

  static uint64_t ReadSip(const CsrBank& bank, const CpuState&, uint16_t) {
    return bank.EffectiveMip() & bank.mideleg_ & kSupervisorIrqMask;
  }

  static uint8_t WriteSip(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    // Per RISC-V Privileged Spec §4.1.4, only `SSIP` is writable via `sip`.
    const uint64_t writable = bank.mideleg_ & csr::kIrqSsip;
    bank.mip_ = (bank.mip_ & ~writable) | (val & writable);
    return csr_effect::kNone;
  }

  static uint64_t ReadStimecmp(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.stimecmp_;
  }

  static uint8_t WriteStimecmp(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.stimecmp_ = val;
    return csr_effect::kNone;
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
    return csr_effect::kNone;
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
    return ComputeMstatusWriteEffects(old_mstatus, bank.mstatus_);
  }

  static uint64_t ReadMisa(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.misa_;
  }

  static uint64_t ReadMedeleg(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.medeleg_;
  }

  static uint8_t WriteMedeleg(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.medeleg_ = bank.isa_.HasSupervisor() ? (val & kMedelegWritableMask) : 0ULL;
    return csr_effect::kNone;
  }

  static uint64_t ReadMideleg(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mideleg_;
  }

  static uint8_t WriteMideleg(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.mideleg_ = bank.isa_.HasSupervisor() ? (val & kSupervisorIrqMask) : 0ULL;
    return csr_effect::kNone;
  }

  static uint64_t ReadMie(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mie_;
  }

  static uint8_t WriteMie(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t mask = bank.isa_.HasSupervisor()
                              ? kMachineIrqMask
                              : (csr::kIrqMsip | csr::kIrqMtip | csr::kIrqMeip);
    bank.mie_ = val & mask;
    return csr_effect::kNone;
  }

  static uint64_t ReadMtvec(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mtvec_;
  }

  static uint8_t WriteMtvec(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.mtvec_ = LegalizeTvec(val);
    return csr_effect::kNone;
  }

  static uint64_t ReadMcounteren(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mcounteren_;
  }

  static uint8_t WriteMcounteren(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    const uint64_t mask = bank.isa_.Has(IsaExt::ZICNTR) ? 0x7ULL : 0ULL;
    bank.mcounteren_ = val & mask;
    return csr_effect::kNone;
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

    // Fine-grained invalidation effects:
    //   - `PBMTE` alters legal leaf PTE encodings -> flush Sv39/48/57 TLB + vaddr.
    //   - `CBZE` alters TB specialization (`TbSpecFlags`) -> flush vaddr + exit slice.
    //   - `STCE` alters timer IRQ ownership (`STIP`) -> exit slice for IRQ re-check.
    const uint64_t diff = old ^ next;
    uint8_t effects = csr_effect::kNone;
    if ((diff & csr::kMenvcfgPbmte) != 0ULL) {
      effects |= static_cast<uint8_t>(csr_effect::kFlushSv39Tlb | csr_effect::kFlushVaddr |
                                      csr_effect::kExitSlice);
    }
    if ((diff & csr::kEnvcfgCbze) != 0ULL) {
      effects |= static_cast<uint8_t>(csr_effect::kFlushVaddr | csr_effect::kExitSlice);
    }
    if ((diff & csr::kMenvcfgStce) != 0ULL) {
      effects |= csr_effect::kExitSlice;
    }
    return effects;
  }

  static uint64_t ReadMscratch(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mscratch_;
  }

  static uint8_t WriteMscratch(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.mscratch_ = val;
    return csr_effect::kNone;
  }

  static uint64_t ReadMepc(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mepc_;
  }

  static uint8_t WriteMepc(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.mepc_ = val & bank.isa_.IalignMask();
    return csr_effect::kNone;
  }

  static uint64_t ReadMcause(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mcause_;
  }

  static uint8_t WriteMcause(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.mcause_ = val;
    return csr_effect::kNone;
  }

  static uint64_t ReadMtval(const CsrBank& bank, const CpuState&, uint16_t) noexcept {
    return bank.mtval_;
  }

  static uint8_t WriteMtval(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    bank.mtval_ = val;
    return csr_effect::kNone;
  }

  static uint64_t ReadMip(const CsrBank& bank, const CpuState&, uint16_t) {
    return bank.EffectiveMip();
  }

  static uint8_t WriteMip(CsrBank& bank, CpuState&, uint16_t, uint64_t val) noexcept {
    if (!bank.isa_.HasSupervisor()) {
      return csr_effect::kNone;
    }

    uint64_t writable = csr::kIrqSsip | csr::kIrqSeip;
    if (!bank.SstcTimerActive()) {
      writable |= csr::kIrqStip;
    }
    bank.mip_ = (bank.mip_ & ~writable) | (val & writable);
    return csr_effect::kNone;
  }

  static uint8_t WriteMcycle(CsrBank& bank, CpuState& cpu, uint16_t, uint64_t val) noexcept {
    bank.mcycle_offset_ = val - cpu.instret;
    return csr_effect::kNone;
  }

  static uint8_t WriteMinstret(CsrBank& bank, CpuState& cpu, uint16_t, uint64_t val) noexcept {
    // Keep `mcycle` (`cpu.instret + mcycle_offset_`) continuous across `minstret` writes.
    bank.mcycle_offset_ += cpu.instret - val;
    cpu.instret = val;
    return csr_effect::kNone;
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
    return csr_effect::kNone;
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
      {CsrMeta{csr::kFflags, "fflags", PrivMode::USER, false, IsaExt::F}, csr_effect::kNone,
       &CanAccessFpCsr, &ReadFflags, &WriteFflags},
      {CsrMeta{csr::kFrm, "frm", PrivMode::USER, false, IsaExt::F}, csr_effect::kNone,
       &CanAccessFpCsr, &ReadFrm, &WriteFrm},
      {CsrMeta{csr::kFcsr, "fcsr", PrivMode::USER, false, IsaExt::F}, csr_effect::kNone,
       &CanAccessFpCsr, &ReadFcsr, &WriteFcsr},

      // --- Unprivileged `Zicntr` Read-Only Counters (3) ---
      {CsrMeta{csr::kCycle, "cycle", PrivMode::USER, true, IsaExt::ZICNTR}, csr_effect::kNone,
       &CanAccessCounterCsr, &ReadCycle, nullptr},
      {CsrMeta{csr::kTime, "time", PrivMode::USER, true, IsaExt::ZICNTR}, csr_effect::kNone,
       &CanAccessCounterCsr, &ReadTime, nullptr},
      {CsrMeta{csr::kInstret, "instret", PrivMode::USER, true, IsaExt::ZICNTR}, csr_effect::kNone,
       &CanAccessCounterCsr, &ReadInstret, nullptr},

      // --- Supervisor Trap Setup & Configuration CSRs (5) ---
      {CsrMeta{csr::kSstatus, "sstatus", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_effect::kNone, nullptr, &ReadSstatus, &WriteSstatus},
      {CsrMeta{csr::kSie, "sie", PrivMode::SUPERVISOR, false, std::nullopt}, csr_effect::kExitSlice,
       nullptr, &ReadSie, &WriteSie},
      {CsrMeta{csr::kStvec, "stvec", PrivMode::SUPERVISOR, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadStvec, &WriteStvec},
      {CsrMeta{csr::kScounteren, "scounteren", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_effect::kNone, nullptr, &ReadScounteren, &WriteScounteren},
      {CsrMeta{csr::kSenvcfg, "senvcfg", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_effect::kNone, nullptr, &ReadSenvcfg, &WriteSenvcfg},

      // --- Supervisor Trap Handling, Timer & Translation CSRs (7) ---
      {CsrMeta{csr::kSscratch, "sscratch", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_effect::kNone, nullptr, &ReadSscratch, &WriteSscratch},
      {CsrMeta{csr::kSepc, "sepc", PrivMode::SUPERVISOR, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadSepc, &WriteSepc},
      {CsrMeta{csr::kScause, "scause", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_effect::kNone, nullptr, &ReadScause, &WriteScause},
      {CsrMeta{csr::kStval, "stval", PrivMode::SUPERVISOR, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadStval, &WriteStval},
      {CsrMeta{csr::kSip, "sip", PrivMode::SUPERVISOR, false, std::nullopt}, csr_effect::kExitSlice,
       nullptr, &ReadSip, &WriteSip},
      {CsrMeta{csr::kStimecmp, "stimecmp", PrivMode::SUPERVISOR, false, IsaExt::SSTC},
       csr_effect::kExitSlice, &CanAccessStimecmp, &ReadStimecmp, &WriteStimecmp},
      {CsrMeta{csr::kSatp, "satp", PrivMode::SUPERVISOR, false, std::nullopt},
       csr_effect::kFlushSv39Tlb | csr_effect::kSyncTlb | csr_effect::kFlushVaddr |
           csr_effect::kExitSlice,
       &CanAccessSatp, &ReadSatp, &WriteSatp},

      // --- Machine Read-Only Information CSRs (5) ---
      {CsrMeta{csr::kMvendorid, "mvendorid", PrivMode::MACHINE, true, std::nullopt},
       csr_effect::kNone, nullptr, &ReadZero, nullptr},
      {CsrMeta{csr::kMarchid, "marchid", PrivMode::MACHINE, true, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadZero, nullptr},
      {CsrMeta{csr::kMimpid, "mimpid", PrivMode::MACHINE, true, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadZero, nullptr},
      {CsrMeta{csr::kMhartid, "mhartid", PrivMode::MACHINE, true, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadMhartid, nullptr},
      {CsrMeta{csr::kMconfigptr, "mconfigptr", PrivMode::MACHINE, true, std::nullopt},
       csr_effect::kNone, nullptr, &ReadZero, nullptr},

      // --- Machine Trap Setup & Configuration CSRs (9) ---
      {CsrMeta{csr::kMstatus, "mstatus", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadMstatus, &WriteMstatus},
      {CsrMeta{csr::kMisa, "misa", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadMisa, &WriteIgnore},
      {CsrMeta{csr::kMedeleg, "medeleg", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadMedeleg, &WriteMedeleg},
      {CsrMeta{csr::kMideleg, "mideleg", PrivMode::MACHINE, false, std::nullopt},
       csr_effect::kExitSlice, nullptr, &ReadMideleg, &WriteMideleg},
      {CsrMeta{csr::kMie, "mie", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kExitSlice,
       nullptr, &ReadMie, &WriteMie},
      {CsrMeta{csr::kMtvec, "mtvec", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadMtvec, &WriteMtvec},
      {CsrMeta{csr::kMcounteren, "mcounteren", PrivMode::MACHINE, false, std::nullopt},
       csr_effect::kNone, nullptr, &ReadMcounteren, &WriteMcounteren},
      {CsrMeta{csr::kMenvcfg, "menvcfg", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadMenvcfg, &WriteMenvcfg},
      {CsrMeta{csr::kMcountinhibit, "mcountinhibit", PrivMode::MACHINE, false, std::nullopt},
       csr_effect::kNone, nullptr, &ReadZero, &WriteIgnore},

      // --- Machine Trap Handling CSRs (5) ---
      {CsrMeta{csr::kMscratch, "mscratch", PrivMode::MACHINE, false, std::nullopt},
       csr_effect::kNone, nullptr, &ReadMscratch, &WriteMscratch},
      {CsrMeta{csr::kMepc, "mepc", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadMepc, &WriteMepc},
      {CsrMeta{csr::kMcause, "mcause", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadMcause, &WriteMcause},
      {CsrMeta{csr::kMtval, "mtval", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadMtval, &WriteMtval},
      {CsrMeta{csr::kMip, "mip", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kExitSlice,
       nullptr, &ReadMip, &WriteMip},

      // --- Machine Performance Counters (2) ---
      {CsrMeta{csr::kMcycle, "mcycle", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadCycle, &WriteMcycle},
      {CsrMeta{csr::kMinstret, "minstret", PrivMode::MACHINE, false, std::nullopt},
       csr_effect::kNone, nullptr, &ReadInstret, &WriteMinstret},

      // --- Physical Memory Protection (PMP) CSRs (18: `pmpcfg0/2` + `pmpaddr0..15`) ---
      {CsrMeta{csr::kPmpcfg0, "pmpcfg0", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadPmpCfg, &WritePmpCfg},
      {CsrMeta{csr::kPmpcfg2, "pmpcfg2", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadPmpCfg, &WritePmpCfg},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 0U), "pmpaddr0", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 1U), "pmpaddr1", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 2U), "pmpaddr2", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 3U), "pmpaddr3", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 4U), "pmpaddr4", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 5U), "pmpaddr5", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 6U), "pmpaddr6", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 7U), "pmpaddr7", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 8U), "pmpaddr8", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 9U), "pmpaddr9", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 10U), "pmpaddr10", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 11U), "pmpaddr11", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 12U), "pmpaddr12", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 13U), "pmpaddr13", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 14U), "pmpaddr14", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},
      {CsrMeta{static_cast<uint16_t>(csr::kPmpaddr0 + 15U), "pmpaddr15", PrivMode::MACHINE, false,
               std::nullopt},
       csr_effect::kNone, nullptr, &ReadPmpAddr, &WritePmpAddr},

      // --- Architectural `Sdtrig` Debug / Trace Trigger CSRs (5) ---
      {CsrMeta{csr::kTselect, "tselect", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadTselect, &WriteTselect},
      {CsrMeta{csr::kTdata1, "tdata1", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadTdata, &WriteTdata},
      {CsrMeta{csr::kTdata2, "tdata2", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadTdata, &WriteTdata},
      {CsrMeta{csr::kTdata3, "tdata3", PrivMode::MACHINE, false, std::nullopt}, csr_effect::kNone,
       nullptr, &ReadTdata, &WriteTdata},
      {CsrMeta{csr::kTinfo, "tinfo", PrivMode::MACHINE, true, std::nullopt}, csr_effect::kNone,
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
  // while clearing all dynamic privilege, interrupt, trap, and PMP state.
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

  pmpcfg0_ = 0ULL;
  pmpcfg2_ = 0ULL;
  pmpaddr_.fill(0ULL);
  RebuildPmpRules();

  tselect_ = 0ULL;
  triggers_.fill(DebugTrigger{});
  RebuildTriggerCache();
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
  if (desc.write_with_effects) {
    return static_cast<uint8_t>(desc.write_effects | desc.write_with_effects(*this, cpu, val));
  }

  desc.write(*this, cpu, val);
  return desc.write_effects;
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

CsrWriteResult CsrBank::WriteWithEffects(uint16_t addr, CpuState& cpu, uint64_t val) {
  if (addr >= kCsrSpaceSize) {
    return CsrWriteResult{false, csr_effect::kNone};
  }

  if (const CsrDescriptor* custom = FindCustomDescriptor(addr); custom != nullptr) {
    const bool has_writer = custom->write || custom->write_with_effects;
    if (custom->read_only || !has_writer || !CanAccess(*custom, cpu)) {
      return CsrWriteResult{false, csr_effect::kNone};
    }
    return CsrWriteResult{true, InvokeWrite(*custom, cpu, val)};
  }

  const int8_t idx = kBuiltinCsrIndex[addr];
  if (idx < 0) {
    return CsrWriteResult{false, csr_effect::kNone};
  }

  const CsrStaticTable::StaticCsrEntry& entry =
      CsrStaticTable::kBuiltinCsrTable[static_cast<std::size_t>(idx)];
  if (entry.meta.read_only || !IsImplementedForIsa(entry.meta, isa_)) {
    return CsrWriteResult{false, csr_effect::kNone};
  }
  if (static_cast<uint8_t>(cpu.priv) < static_cast<uint8_t>(entry.meta.min_priv)) {
    return CsrWriteResult{false, csr_effect::kNone};
  }
  if (entry.can_access != nullptr && !entry.can_access(*this, cpu, addr)) {
    return CsrWriteResult{false, csr_effect::kNone};
  }

  const uint8_t dynamic_effects = entry.write(*this, cpu, addr, val);
  return CsrWriteResult{true, static_cast<uint8_t>(entry.write_effects | dynamic_effects)};
}

bool CsrBank::Write(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed) {
  const CsrWriteResult res = WriteWithEffects(addr, cpu, val);
  context_changed = (res.effects & csr_effect::kContextChangedMask) != 0U;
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

CsrWriteResult CsrBank::DebugWriteWithEffects(uint16_t addr, CpuState& cpu, uint64_t val) {
  if (addr >= kCsrSpaceSize) {
    return CsrWriteResult{false, csr_effect::kNone};
  }

  if (const CsrDescriptor* custom = FindCustomDescriptor(addr); custom != nullptr) {
    const bool has_writer = custom->write || custom->write_with_effects;
    if (custom->read_only || !has_writer) {
      return CsrWriteResult{false, csr_effect::kNone};
    }
    if (custom->required_ext.has_value() && !isa_.Has(*custom->required_ext)) {
      return CsrWriteResult{false, csr_effect::kNone};
    }
    return CsrWriteResult{true, InvokeWrite(*custom, cpu, val)};
  }

  const int8_t idx = kBuiltinCsrIndex[addr];
  if (idx < 0) {
    return CsrWriteResult{false, csr_effect::kNone};
  }

  const CsrStaticTable::StaticCsrEntry& entry =
      CsrStaticTable::kBuiltinCsrTable[static_cast<std::size_t>(idx)];
  if (entry.meta.read_only || !IsImplementedForIsa(entry.meta, isa_)) {
    return CsrWriteResult{false, csr_effect::kNone};
  }

  const uint8_t dynamic_effects = entry.write(*this, cpu, addr, val);
  return CsrWriteResult{true, static_cast<uint8_t>(entry.write_effects | dynamic_effects)};
}

bool CsrBank::DebugWrite(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed) {
  const CsrWriteResult res = DebugWriteWithEffects(addr, cpu, val);
  context_changed = (res.effects & csr_effect::kContextChangedMask) != 0U;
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

void CsrBank::RebuildTriggerCache() noexcept {
  uint8_t exec_mask = 0U;
  uint8_t load_mask = 0U;
  uint8_t store_mask = 0U;

  for (DebugTrigger& trig : triggers_) {
    DecodeMcontrol6Range(trig.tdata1, trig.tdata2, trig.range_base, trig.range_end);

    uint8_t priv_mask = 0U;
    if ((trig.tdata1 & csr::kMcontrol6M) != 0ULL) {
      priv_mask |= static_cast<uint8_t>(1U << static_cast<uint8_t>(PrivMode::MACHINE));
    }
    if ((trig.tdata1 & csr::kMcontrol6S) != 0ULL) {
      priv_mask |= static_cast<uint8_t>(1U << static_cast<uint8_t>(PrivMode::SUPERVISOR));
    }
    if ((trig.tdata1 & csr::kMcontrol6U) != 0ULL) {
      priv_mask |= static_cast<uint8_t>(1U << static_cast<uint8_t>(PrivMode::USER));
    }

    trig.priv_mask = priv_mask;
    trig.exec = (trig.tdata1 & csr::kMcontrol6Execute) != 0ULL;
    trig.load = (trig.tdata1 & csr::kMcontrol6Load) != 0ULL;
    trig.store = (trig.tdata1 & csr::kMcontrol6Store) != 0ULL;

    if (trig.exec) {
      exec_mask |= priv_mask;
    }
    if (trig.load) {
      load_mask |= priv_mask;
    }
    if (trig.store) {
      store_mask |= priv_mask;
    }
  }

  trigger_exec_priv_mask_ = exec_mask;
  trigger_load_priv_mask_ = load_mask;
  trigger_store_priv_mask_ = store_mask;
}

bool CsrBank::IsNativeTriggerSuppressed(PrivMode cur_priv) const noexcept {
  // RISC-V Debug Spec §5.2.3 (`Sdtrig` native `action=0` triggers without
  // `tcontrol`): suppress firing while interrupts are disabled in the trap
  // handler's privilege mode so a trap handler accessing a triggered address
  // cannot recursively re-enter itself infinitely.
  if (cur_priv == PrivMode::MACHINE && (mstatus_ & csr::kMstatusMie) == 0ULL) {
    return true;
  }

  constexpr uint64_t kBreakpointDelegBit = uint64_t{1} << 3;
  if (cur_priv == PrivMode::SUPERVISOR && (medeleg_ & kBreakpointDelegBit) != 0ULL &&
      (mstatus_ & csr::kMstatusSie) == 0ULL) {
    return true;
  }

  return false;
}

bool CsrBank::HasTriggerOnPageSlow(Addr vaddr, PrivMode priv, bool is_exec,
                                   bool is_write) const noexcept {
  const uint8_t priv_bit = static_cast<uint8_t>(1U << static_cast<uint8_t>(priv));
  const Addr page_base = vaddr & ~kPageMask;
  const Addr page_end = page_base | kPageMask;

  for (const DebugTrigger& trig : triggers_) {
    if ((trig.priv_mask & priv_bit) == 0U) {
      continue;
    }

    const bool kind_match = is_exec ? trig.exec : (is_write ? trig.store : trig.load);
    if (!kind_match) {
      continue;
    }

    if (trig.range_base <= page_end && trig.range_end >= page_base) {
      return true;
    }
  }

  return false;
}

bool CsrBank::MatchExecTrigger(Addr pc, PrivMode priv, Addr& matched_tval) noexcept {
  const uint8_t priv_bit = static_cast<uint8_t>(1U << static_cast<uint8_t>(priv));
  if ((trigger_exec_priv_mask_ & priv_bit) == 0U) {
    return false;
  }

  if (IsNativeTriggerSuppressed(priv)) {
    return false;
  }

  bool matched = false;
  for (DebugTrigger& trig : triggers_) {
    if (!trig.exec || (trig.priv_mask & priv_bit) == 0U) {
      continue;
    }

    if (pc >= trig.range_base && pc <= trig.range_end) {
      trig.tdata1 |= csr::kMcontrol6Hit0;
      if (!matched) {
        matched_tval = pc;
        matched = true;
      }
    }
  }

  return matched;
}

bool CsrBank::MatchDataTrigger(Addr vaddr, uint64_t len, PrivMode cur_priv, PrivMode eff_priv,
                               bool is_read, bool is_write, Addr& matched_tval) noexcept {
  if (len == 0ULL || (!is_read && !is_write)) {
    return false;
  }

  const uint8_t eff_bit = static_cast<uint8_t>(1U << static_cast<uint8_t>(eff_priv));
  const bool maybe_read = is_read && ((trigger_load_priv_mask_ & eff_bit) != 0U);
  const bool maybe_write = is_write && ((trigger_store_priv_mask_ & eff_bit) != 0U);
  if (!maybe_read && !maybe_write) {
    return false;
  }

  if (IsNativeTriggerSuppressed(cur_priv)) {
    return false;
  }

  const Addr access_end = detail::InclusiveRangeEnd(vaddr, len);
  bool matched = false;

  for (DebugTrigger& trig : triggers_) {
    if ((trig.priv_mask & eff_bit) == 0U) {
      continue;
    }

    const bool kind_match = (is_read && trig.load) || (is_write && trig.store);
    if (!kind_match) {
      continue;
    }

    if (vaddr <= trig.range_end && access_end >= trig.range_base) {
      trig.tdata1 |= csr::kMcontrol6Hit0;
      if (!matched) {
        matched_tval = std::max(vaddr, trig.range_base);
        matched = true;
      }
    }
  }

  return matched;
}

void CsrBank::RebuildPmpRules() noexcept {
  uint8_t active = 0U;
  bool has_locked = false;

  for (std::size_t idx = 0U; idx < kNumPmpRegions; ++idx) {
    const uint8_t cfg = ReadPmpcfgByte(pmpcfg0_, pmpcfg2_, idx);
    const uint8_t mode = cfg & csr::kPmpAddrModeMask;

    PmpRule rule{};
    rule.cfg = cfg;

    if (mode != csr::kPmpModeOff) {
      ++active;
      if ((cfg & csr::kPmpL) != 0U) {
        has_locked = true;
      }
    }

    switch (mode) {
      case csr::kPmpModeOff:
        rule.enabled = false;
        break;

      case csr::kPmpModeTor: {
        // TOR matches `[pmpaddr[i-1] << 2, pmpaddr[i] << 2)` (with lower bound
        // `0` for entry 0). If `lo >= hi`, the rule matches zero addresses.
        const uint64_t lo = (idx == 0U) ? 0ULL : (pmpaddr_[idx - 1U] << 2);
        const uint64_t hi_excl = pmpaddr_[idx] << 2;
        if (lo < hi_excl) {
          rule.start = lo;
          rule.end = hi_excl - 1ULL;
          rule.enabled = true;
        }
        break;
      }

      case csr::kPmpModeNa4: {
        // NA4 matches the naturally aligned 4-byte region `[pmpaddr << 2, +3]`.
        const uint64_t base = pmpaddr_[idx] << 2;
        rule.start = base;
        rule.end = base + 3ULL;
        rule.enabled = true;
        break;
      }

      case csr::kPmpModeNapot: {
        // NAPOT encodes size `2^(tz + 3)` bytes where `tz` is the number of
        // trailing 1-bits in `pmpaddr[i]` (`0 <= tz <= 54`). All 54 bits set
        // (`tz == 54`) covers the entire physical address space `[0, ~0ULL]`.
        const uint64_t raw = pmpaddr_[idx] & kPmpaddrMask;
        const int tz = std::countr_one(raw);
        if (tz >= kPmpaddrWidthBits) {
          rule.start = 0ULL;
          rule.end = ~uint64_t{0};
        } else {
          const uint64_t size = uint64_t{1} << (tz + 3);
          const uint64_t low_mask = (uint64_t{1} << tz) - 1ULL;
          rule.start = (raw & ~low_mask) << 2;
          rule.end = rule.start + (size - 1ULL);
        }
        rule.enabled = true;
        break;
      }

      default:
        rule.enabled = false;
        break;
    }

    pmp_rules_[idx] = rule;
  }

  pmp_active_count_ = active;
  pmp_has_locked_ = has_locked;

  // Precompute the widest contiguous inclusive `[fast_start, fast_end]` span
  // covered by a single `R|W|X` rule and completely disjoint from all
  // higher-priority enabled rules (`0 .. k-1`). On OpenSBI + Linux, this
  // collapses the 8-region loop into a 2-comparison inline check for all DRAM
  // above firmware (`[0x8006'0000 .. ~0ULL]`).
  constexpr uint8_t kPmpRwx = csr::kPmpR | csr::kPmpW | csr::kPmpX;
  uint64_t best_start = 1ULL;
  uint64_t best_end = 0ULL;
  uint64_t best_span = 0ULL;  // Inclusive span minus 1 (`end - start`) when non-empty.
  bool have_best = false;

  for (std::size_t idx = 0U; idx < kNumPmpRegions; ++idx) {
    const PmpRule& rule = pmp_rules_[idx];
    if (!rule.enabled || (rule.cfg & kPmpRwx) != kPmpRwx) {
      continue;
    }

    uint64_t cur_start = rule.start;
    uint64_t cur_end = rule.end;
    bool valid = true;

    for (std::size_t hi = 0U; hi < idx; ++hi) {
      const PmpRule& prior = pmp_rules_[hi];
      if (!prior.enabled || prior.end < cur_start || prior.start > cur_end) {
        continue;
      }

      // Subtract `[prior.start, prior.end]` from `[cur_start, cur_end]` and
      // retain the wider surviving side (left or right).
      const bool has_left = (cur_start < prior.start);
      const bool has_right = (prior.end < cur_end);
      if (!has_left && !has_right) {
        valid = false;
        break;
      }

      const uint64_t left_end = has_left ? (prior.start - 1ULL) : 0ULL;
      const uint64_t right_start = has_right ? (prior.end + 1ULL) : 0ULL;
      const uint64_t left_span = has_left ? (left_end - cur_start) : 0ULL;
      const uint64_t right_span = has_right ? (cur_end - right_start) : 0ULL;

      if (has_right && (!has_left || right_span >= left_span)) {
        cur_start = right_start;
      } else {
        cur_end = left_end;
      }
    }

    if (valid) {
      const uint64_t span = cur_end - cur_start;
      if (!have_best || span > best_span) {
        best_start = cur_start;
        best_end = cur_end;
        best_span = span;
        have_best = true;
      }
    }
  }

  pmp_fast_rwx_start_ = best_start;
  pmp_fast_rwx_end_ = best_end;
}

bool CsrBank::CheckPmpRangeFrom(uint64_t req_start, uint64_t req_end, PrivMode priv,
                                uint8_t req_perm, bool any_perm,
                                std::size_t start_idx) const noexcept {
  for (std::size_t idx = start_idx; idx < kNumPmpRegions; ++idx) {
    const PmpRule& rule = pmp_rules_[idx];
    if (!rule.enabled || rule.end < req_start || rule.start > req_end) {
      continue;
    }

    // Full containment: lowest-numbered matching entry completely determines
    // access rights for the entire byte range (RISC-V Priv Spec §3.7.1).
    if (rule.start <= req_start && req_end <= rule.end) {
      if (priv == PrivMode::MACHINE && (rule.cfg & csr::kPmpL) == 0U) {
        return true;
      }
      return any_perm ? ((rule.cfg & req_perm) != 0U) : ((rule.cfg & req_perm) == req_perm);
    }

    // Partial overlap across a PMP region boundary:
    // - S/U-mode accesses (and M-mode accesses touching a locked `L=1` rule)
    //   strictly fail per RISC-V Priv Spec §3.7.1.
    // - M-mode accesses partially overlapping an unlocked (`L=0`) rule succeed
    //   for the covered bytes, while any uncovered prefix/suffix must still be
    //   checked against lower-priority entries (`idx + 1 .. 15`) in case a
    //   subsequent locked entry restricts them.
    if (priv != PrivMode::MACHINE || (rule.cfg & csr::kPmpL) != 0U) {
      return false;
    }

    if (req_start < rule.start &&
        !CheckPmpRangeFrom(req_start, rule.start - 1ULL, priv, req_perm, any_perm, idx + 1U)) {
      return false;
    }
    if (rule.end < req_end &&
        !CheckPmpRangeFrom(rule.end + 1ULL, req_end, priv, req_perm, any_perm, idx + 1U)) {
      return false;
    }
    return true;
  }

  // No matching entry: M-mode defaults to allow; S/U-mode defaults to deny
  // whenever at least one PMP rule is active.
  return priv == PrivMode::MACHINE;
}

bool CsrBank::CheckPmpRangeSlow(uint64_t req_start, uint64_t req_end, PrivMode priv,
                                uint8_t req_perm, bool any_perm) const noexcept {
  return CheckPmpRangeFrom(req_start, req_end, priv, req_perm, any_perm, /*start_idx=*/0U);
}

uint64_t CsrBank::ReadPmpCfg(uint16_t addr) const noexcept {
  assert(addr == csr::kPmpcfg0 || addr == csr::kPmpcfg2);
  return (addr == csr::kPmpcfg0) ? pmpcfg0_ : pmpcfg2_;
}

uint8_t CsrBank::WritePmpCfg(uint16_t addr, uint64_t val) noexcept {
  assert(addr == csr::kPmpcfg0 || addr == csr::kPmpcfg2);
  uint64_t& cfg_reg = (addr == csr::kPmpcfg0) ? pmpcfg0_ : pmpcfg2_;
  const uint64_t old = cfg_reg;

  WritePmpcfgRespectingLock(cfg_reg, val);
  if (cfg_reg == old) {
    return csr_effect::kNone;
  }

  RebuildPmpRules();
  return kPmpWriteEffects;
}

uint64_t CsrBank::ReadPmpAddr(uint16_t addr) const noexcept {
  const std::size_t idx = static_cast<std::size_t>(addr - csr::kPmpaddr0);
  assert(idx < kNumPmpRegions);
  return pmpaddr_[idx];
}

uint8_t CsrBank::WritePmpAddr(uint16_t addr, uint64_t val) noexcept {
  const std::size_t idx = static_cast<std::size_t>(addr - csr::kPmpaddr0);
  assert(idx < kNumPmpRegions);

  if (IsPmpAddrLocked(pmpcfg0_, pmpcfg2_, idx, kNumPmpRegions)) {
    return csr_effect::kNone;
  }

  const uint64_t next = val & kPmpaddrMask;
  if (pmpaddr_[idx] == next) {
    return csr_effect::kNone;
  }

  pmpaddr_[idx] = next;
  RebuildPmpRules();
  return kPmpWriteEffects;
}

uint64_t CsrBank::ReadTselect() const noexcept {
  return tselect_;
}

void CsrBank::WriteTselect(uint64_t val) noexcept {
  // WARL: accept valid trigger indices `0..kNumTriggers-1` and ignore
  // out-of-range writes so standard probe loops (`0, 1, 2, ...`) discover the
  // exact trigger count when readback differs.
  if (val < csr::kNumTriggers) {
    tselect_ = val;
  }
}

uint64_t CsrBank::ReadTdata(uint16_t addr) const noexcept {
  switch (addr) {
    case csr::kTdata1:
      return triggers_[tselect_].tdata1;
    case csr::kTdata2:
      return triggers_[tselect_].tdata2;
    case csr::kTdata3:
    default:
      return 0ULL;
  }
}

uint8_t CsrBank::WriteTdata(uint16_t addr, uint64_t val) noexcept {
  switch (addr) {
    case csr::kTdata1: {
      const uint64_t next = LegalizeMcontrol6(val, isa_);
      DebugTrigger& trig = triggers_[tselect_];
      if (trig.tdata1 == next) {
        return csr_effect::kNone;
      }
      trig.tdata1 = next;
      RebuildTriggerCache();
      return kTriggerWriteEffects;
    }

    case csr::kTdata2: {
      DebugTrigger& trig = triggers_[tselect_];
      if (trig.tdata2 == val) {
        return csr_effect::kNone;
      }
      trig.tdata2 = val;
      RebuildTriggerCache();
      return kTriggerWriteEffects;
    }

    case csr::kTdata3:
    default:
      return csr_effect::kNone;
  }
}

uint64_t CsrBank::ReadTinfo() const noexcept {
  return csr::kTinfoValue;
}

}  // namespace prism
