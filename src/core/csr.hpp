#pragma once

// =============================================================================
// core/csr.hpp — Static RISC-V CSR Table & Architectural CSR Bank
// =============================================================================
//
// Defines the table-driven Control and Status Register (`CsrBank`) layer
// shared by instruction translators, runtime helpers, the Sv39/48/57 MMU, GDB
// target XML generation, and trap transitions.
//
// ARCHITECTURAL INVARIANTS:
// 1. All 62 built-in RV64 CSRs live in a shared process-wide `.rodata`
//    `constexpr` dispatch table indexed by an O(1) `consteval`-validated
//    lookup table, incurring zero per-hart heap allocations in production.
// 2. Every CSR declares explicit minimum privilege (`min_priv`), read-only
//    status (`addr[11:10] == 0b11`), and optional `IsaExt` gating (`F`,
//    `Zicntr`, `Sstc`, etc.). Dynamic runtime traps (`mcounteren`/`scounteren`
//    on `cycle`/`time`/`instret`, `mstatus.TVM` on `satp`, `mstatus.FS == Off`
//    on FP CSRs, and `menvcfg.STCE`/`mcounteren.TM` on `stimecmp`) are
//    enforced before invoking handlers on architectural paths.
// 3. `sstatus`, `sie`, and `sip` are live masked views over `mstatus`, `mie`,
//    and `EffectiveMip()`/`mideleg` rather than duplicated shadow copies.
// 4. `EffectiveMip()` dynamically ORs `STIP` (bit 5) when `IsaExt::SSTC` is
//    enabled, `menvcfg.STCE == 1`, and `mtime >= stimecmp`.
// 5. Optional custom CSRs registered via `RegisterCsr(CsrDescriptor)` live in
//    an empty-by-default `custom_descriptors_` overlay that takes precedence
//    over built-in entries at the same 12-bit address.
// 6. PMP (`PmpUnit`) and `Sdtrig` (`TriggerUnit`) state are composed as value
//    sub-objects, and write APIs return pure architectural `csr_change::*`
//    domain bits translated into SoftTLB/TB invalidation by Layer 2
//    `ApplyCsrChanges`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/isa_config.hpp"
#include "core/pmp_unit.hpp"
#include "core/status.hpp"
#include "core/trigger_unit.hpp"
#include "core/types.hpp"

namespace prism {

class CsrBank;

// Architectural RISC-V CSR addresses and field bitmasks.
// Note: PMP (`kPmp*`) and `Sdtrig` (`kTselect`, `kTdata*`, `kTinfo`,
// `kMcontrol6*`) constants are defined in `core/pmp_unit.hpp` and
// `core/trigger_unit.hpp` inside `namespace prism::csr`.
namespace csr {

// Unprivileged floating-point CSRs (gated by `IsaExt::F` and `mstatus.FS != Off`).
inline constexpr uint16_t kFflags = 0x001;
inline constexpr uint16_t kFrm = 0x002;
inline constexpr uint16_t kFcsr = 0x003;

inline constexpr uint64_t kFflagsMask = 0x1FULL;  // Bits [4:0]: NV, DZ, OF, UF, NX
inline constexpr uint64_t kFrmShift = 5;          // Bits [7:5]: dynamic rounding mode
inline constexpr uint64_t kFrmMask = 0x7ULL;
inline constexpr uint64_t kFcsrMask = 0xFFULL;    // Bits [7:0]: `(frm << 5) | fflags`

// Returns `true` iff `fcsr.frm` holds a reserved dynamic rounding mode (`5..7`).
constexpr bool IsFrmInvalid(uint32_t fcsr) noexcept {
  return ((fcsr >> kFrmShift) & kFrmMask) >= 5ULL;
}

// Unprivileged (`Zicntr`) read-only counters (`addr[11:10] == 0b11`).
inline constexpr uint16_t kCycle = 0xC00;
inline constexpr uint16_t kTime = 0xC01;
inline constexpr uint16_t kInstret = 0xC02;

// Supervisor-mode CSRs (`PrivMode::SUPERVISOR`).
inline constexpr uint16_t kSstatus = 0x100;
inline constexpr uint16_t kSie = 0x104;
inline constexpr uint16_t kStvec = 0x105;
inline constexpr uint16_t kScounteren = 0x106;
inline constexpr uint16_t kSenvcfg = 0x10A;
inline constexpr uint16_t kSscratch = 0x140;
inline constexpr uint16_t kSepc = 0x141;
inline constexpr uint16_t kScause = 0x142;
inline constexpr uint16_t kStval = 0x143;
inline constexpr uint16_t kSip = 0x144;
inline constexpr uint16_t kStimecmp = 0x14D;
inline constexpr uint16_t kSatp = 0x180;

// Machine-mode trap setup, configuration, and trap handling CSRs.
inline constexpr uint16_t kMstatus = 0x300;
inline constexpr uint16_t kMisa = 0x301;
inline constexpr uint16_t kMedeleg = 0x302;
inline constexpr uint16_t kMideleg = 0x303;
inline constexpr uint16_t kMie = 0x304;
inline constexpr uint16_t kMtvec = 0x305;
inline constexpr uint16_t kMcounteren = 0x306;
inline constexpr uint16_t kMenvcfg = 0x30A;
inline constexpr uint16_t kMcountinhibit = 0x320;
inline constexpr uint16_t kMscratch = 0x340;
inline constexpr uint16_t kMepc = 0x341;
inline constexpr uint16_t kMcause = 0x342;
inline constexpr uint16_t kMtval = 0x343;
inline constexpr uint16_t kMip = 0x344;

// Machine-mode performance counters.
inline constexpr uint16_t kMcycle = 0xB00;
inline constexpr uint16_t kMinstret = 0xB02;

// Machine-mode read-only information CSRs (`addr[11:10] == 0b11`).
inline constexpr uint16_t kMvendorid = 0xF11;
inline constexpr uint16_t kMarchid = 0xF12;
inline constexpr uint16_t kMimpid = 0xF13;
inline constexpr uint16_t kMhartid = 0xF14;
inline constexpr uint16_t kMconfigptr = 0xF15;

// `mstatus` / `sstatus` architectural bit masks (RISC-V Privileged Spec §3.1.6).
inline constexpr uint64_t kMstatusSie = uint64_t{1} << 1;
inline constexpr uint64_t kMstatusMie = uint64_t{1} << 3;
inline constexpr uint64_t kMstatusSpie = uint64_t{1} << 5;
inline constexpr uint64_t kMstatusMpie = uint64_t{1} << 7;
inline constexpr uint64_t kMstatusSpp = uint64_t{1} << 8;
inline constexpr uint64_t kMstatusMppShift = 11;
inline constexpr uint64_t kMstatusMppMask = uint64_t{3} << kMstatusMppShift;
inline constexpr uint64_t kMstatusFsShift = 13;
inline constexpr uint64_t kMstatusFsMask = uint64_t{3} << kMstatusFsShift;
inline constexpr uint64_t kMstatusFsOff = uint64_t{0} << kMstatusFsShift;
inline constexpr uint64_t kMstatusFsInitial = uint64_t{1} << kMstatusFsShift;
inline constexpr uint64_t kMstatusFsClean = uint64_t{2} << kMstatusFsShift;
inline constexpr uint64_t kMstatusFsDirty = uint64_t{3} << kMstatusFsShift;
inline constexpr uint64_t kMstatusMprv = uint64_t{1} << 17;
inline constexpr uint64_t kMstatusSum = uint64_t{1} << 18;
inline constexpr uint64_t kMstatusMxr = uint64_t{1} << 19;
inline constexpr uint64_t kMstatusTvm = uint64_t{1} << 20;
inline constexpr uint64_t kMstatusTw = uint64_t{1} << 21;
inline constexpr uint64_t kMstatusTsr = uint64_t{1} << 22;
inline constexpr uint64_t kMstatusUxlShift = 32;
inline constexpr uint64_t kMstatusUxlMask = uint64_t{3} << kMstatusUxlShift;
inline constexpr uint64_t kMstatusSxlShift = 34;
inline constexpr uint64_t kMstatusSxlMask = uint64_t{3} << kMstatusSxlShift;
inline constexpr uint64_t kMstatusSd = uint64_t{1} << 63;

inline constexpr uint64_t kSstatusSie = kMstatusSie;
inline constexpr uint64_t kSstatusSpie = kMstatusSpie;
inline constexpr uint64_t kSstatusSpp = kMstatusSpp;
inline constexpr uint64_t kSstatusFsMask = kMstatusFsMask;
inline constexpr uint64_t kSstatusSum = kMstatusSum;
inline constexpr uint64_t kSstatusMxr = kMstatusMxr;
inline constexpr uint64_t kSstatusSd = kMstatusSd;

// Subset of `mstatus`/`sstatus` bits affecting address translation or memory
// access permissions (`SUM`, `MXR`, `MPRV`, `MPP`); toggling only `MIE`/`SIE`
// leaves virtual-to-physical mappings intact.
inline constexpr uint64_t kMstatusTranslationMask =
    kMstatusSum | kMstatusMxr | kMstatusMprv | kMstatusMppMask;

// Interrupt pending/enable bit masks (`mip`, `mie`, `sip`, `sie`, `mideleg`).
inline constexpr uint64_t kIrqSsip = uint64_t{1} << 1;
inline constexpr uint64_t kIrqMsip = uint64_t{1} << 3;
inline constexpr uint64_t kIrqStip = uint64_t{1} << 5;
inline constexpr uint64_t kIrqMtip = uint64_t{1} << 7;
inline constexpr uint64_t kIrqSeip = uint64_t{1} << 9;
inline constexpr uint64_t kIrqMeip = uint64_t{1} << 11;

// `menvcfg` / `senvcfg` (`Sstc`, `Svpbmt`, & `Zicboz`/`Zicbom`),
// `mcounteren`/`scounteren`, and `satp` constants.
inline constexpr uint64_t kEnvcfgCbieShift = 4;
inline constexpr uint64_t kEnvcfgCbieMask = uint64_t{3} << kEnvcfgCbieShift;
inline constexpr uint64_t kEnvcfgCbieOff = 0;
inline constexpr uint64_t kEnvcfgCbieFlush = 1;
inline constexpr uint64_t kEnvcfgCbieInval = 3;
inline constexpr uint64_t kEnvcfgCbcfe = uint64_t{1} << 6;
inline constexpr uint64_t kEnvcfgCbze = uint64_t{1} << 7;
inline constexpr uint64_t kMenvcfgPbmte = uint64_t{1} << 62;
inline constexpr uint64_t kMenvcfgStce = uint64_t{1} << 63;

// Architectural cache-block geometry advertised for `Zicboz` and `Zicbom` (64 B).
inline constexpr uint64_t kCacheBlockSize = 64ULL;
inline constexpr uint64_t kCacheBlockMask = kCacheBlockSize - 1ULL;

inline constexpr uint64_t kCounterenCy = uint64_t{1} << 0;
inline constexpr uint64_t kCounterenTm = uint64_t{1} << 1;
inline constexpr uint64_t kCounterenIr = uint64_t{1} << 2;
inline constexpr uint64_t kSatpModeShift = 60;
inline constexpr uint64_t kSatpModeBare = 0;
inline constexpr uint64_t kSatpModeSv39 = 8;
inline constexpr uint64_t kSatpModeSv48 = 9;
inline constexpr uint64_t kSatpModeSv57 = 10;

}  // namespace csr

// Pure architectural mutation domains returned by `CsrBank` write APIs.
// Layer 0 (`core`) reports only which architectural domains mutated; Layer 2
// `ApplyCsrChanges` (`src/runtime/runtime_helpers.cpp`) translates these bits
// into SoftTLB, vaddr-TB/JumpCache, and execution-slice actions.
namespace csr_change {

inline constexpr uint8_t kNone = 0U;
inline constexpr uint8_t kAddressTranslation = 1U << 0;  // `satp` or `menvcfg.PBMTE` changed.
inline constexpr uint8_t kTranslationMode = 1U << 1;     // `mstatus.{SUM,MPRV,MPP}` changed.
inline constexpr uint8_t kMxr = 1U << 2;                 // `mstatus.MXR` changed.
inline constexpr uint8_t kPmp = 1U << 3;                 // `pmpcfg*` or `pmpaddr*` mutated.
inline constexpr uint8_t kTriggers = 1U << 4;            // `tdata1` or `tdata2` mutated.
// `mstatus.FS`, `frm_invalid`, or `{m,s}envcfg.CBZE` changed.
inline constexpr uint8_t kExecMode = 1U << 5;
// `mie`/`mip`/`sie`/`sip`/`mideleg`/`stimecmp`/`menvcfg.STCE`, or
// `mstatus.{MIE↑,SIE↑,TVM,TW,TSR}` changed.
inline constexpr uint8_t kInterruptOrTrapCtrl = 1U << 6;

// Summary mask indicating that translation or TB-specialization context changed
// (used by `Write(..., bool& context_changed)` convenience API).
inline constexpr uint8_t kContextChangedMask =
    kAddressTranslation | kTranslationMode | kMxr | kPmp | kTriggers | kExecMode;

}  // namespace csr_change

// Result of an architectural CSR read attempt.
struct CsrResult {
  bool ok = false;     // `false` if CSR access is illegal at current priv/ISA state.
  uint64_t value = 0;  // CSR value read when `ok == true`.
};

// Result of an architectural or debugger CSR write attempt.
struct CsrWriteResult {
  bool ok = false;                      // `false` if CSR write is illegal or read-only.
  uint8_t changes = csr_change::kNone;  // Bitmask of mutated architectural `csr_change::*` domains.
};

// Lightweight, trivially copyable metadata for a single 12-bit RISC-V CSR.
// Shared across `CsrBank::BuiltinCsrs()`, `CsrBank::ImplementedCsrs()`, and
// GDB Target XML generation without copying `std::function` handlers.
struct CsrMeta {
  uint16_t addr = 0;                                  // 12-bit CSR address (`0x000..0xFFF`).
  const char* name = "";                              // Canonical non-null CSR name.
  PrivMode min_priv = PrivMode::MACHINE;              // Minimum architectural privilege level.
  bool read_only = false;                             // True for `addr[11:10] == 0b11` CSRs.
  std::optional<IsaExt> required_ext = std::nullopt;  // Optional gating ISA extension.
};

// Declarative registration entry for a custom or overridden 12-bit RISC-V CSR
// registered dynamically via `CsrBank::RegisterCsr`.
struct CsrDescriptor {
  uint16_t addr = 0;                                  // 12-bit CSR address (`0x000..0xFFF`).
  PrivMode min_priv = PrivMode::MACHINE;              // Minimum privilege required to access.
  bool read_only = false;                             // True for `addr[11:10] == 0b11` CSRs.
  std::optional<IsaExt> required_ext = std::nullopt;  // Optional gating ISA extension.
  std::function<uint64_t(const CsrBank&, const CpuState&)> read{};  // Read callback.
  std::function<void(CsrBank&, CpuState&, uint64_t)> write{};       // Simple write callback.
  const char* name = "";  // Canonical null-terminated CSR name.
  std::function<bool(const CsrBank&, const CpuState&)> can_access{};  // Optional dynamic gate.
  uint8_t write_changes = csr_change::kNone;  // Static `csr_change::*` flags for `write`.
  // Optional write callback returning dynamic `csr_change::*` bits based on
  // which architectural fields actually mutated (e.g., `mstatus`, `sstatus`, FP CSRs).
  std::function<uint8_t(CsrBank&, CpuState&, uint64_t)> write_with_changes{};
};

// Architectural CSR storage and privilege-checked dispatch registry for one hart.
class CsrBank {
 public:
  // Total 12-bit CSR address space (`2^12 = 4096` entries).
  static constexpr std::size_t kCsrSpaceSize = 4096;

  explicit CsrBank(const IsaConfig& isa);

  // Resets all architectural CSR state to power-on values (including RV64
  // `UXL`/`SXL` in `mstatus`, zeroed trap/PMP/Trigger/Satp CSRs, and cleared
  // pending interrupts) while preserving `isa_`, `misa_`, registered
  // descriptors, and the bound CLINT `mtime` callback.
  void Reset() noexcept;

  // Registers (or replaces) a custom CSR descriptor for a 12-bit CSR address.
  // Custom descriptors take precedence over built-in CSRs at the same address.
  Status RegisterCsr(CsrDescriptor desc);

  // Returns the process-wide static table of all 62 built-in RV64 CSR
  // descriptors in `.rodata` (declaration order: unprivileged -> supervisor ->
  // machine).
  static std::span<const CsrMeta> BuiltinCsrs() noexcept;

  // Pure static ISA availability predicate shared by `CsrBank` and GDB Target
  // XML: enforces supervisor-mode presence for S-mode CSRs and `required_ext`
  // gating. Kept non-`constexpr` because `IsaConfig::Has()` is out-of-line in
  // `isa_config.cpp`.
  static inline bool IsImplementedForIsa(const CsrMeta& meta, const IsaConfig& isa) noexcept {
    if (meta.min_priv == PrivMode::SUPERVISOR && !isa.HasSupervisor()) {
      return false;
    }
    if (meta.required_ext.has_value() && !isa.Has(*meta.required_ext)) {
      return false;
    }
    return true;
  }

  // Returns true if `addr` is implemented by this `CsrBank` (either as a
  // custom overlay CSR whose `required_ext` is enabled, or an ISA-enabled
  // built-in CSR).
  bool IsImplemented(uint16_t addr) const noexcept;

  // Returns all CSRs implemented on this hart (ISA-filtered built-ins plus any
  // custom-registered overrides/additions, with no duplicate addresses).
  std::vector<CsrMeta> ImplementedCsrs() const;

  // Attempts a privilege-, extension-, and dynamic-gate-checked CSR read.
  CsrResult Read(uint16_t addr, const CpuState& cpu) const;

  // Attempts a privilege-, extension-, and dynamic-gate-checked CSR write,
  // returning exact architectural `csr_change::*` domain flags.
  CsrWriteResult WriteWithChanges(uint16_t addr, CpuState& cpu, uint64_t val);

  // Convenience wrapper setting `context_changed` whenever `WriteWithChanges`
  // reports any bit in `csr_change::kContextChangedMask`.
  bool Write(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed);

  // Debugger CSR read bypassing privilege checks and dynamic gates (`FS == Off`,
  // `mcounteren`/`scounteren`, `TVM`), enforcing only ISA extension presence.
  CsrResult DebugRead(uint16_t addr, const CpuState& cpu) const;

  // Debugger CSR write bypassing privilege and dynamic gates while honoring
  // ISA extension presence and read-only descriptors, returning exact
  // architectural `csr_change::*` domain flags.
  CsrWriteResult DebugWriteWithChanges(uint16_t addr, CpuState& cpu, uint64_t val);

  // Convenience wrapper setting `context_changed` from `DebugWriteWithChanges`.
  bool DebugWrite(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed);

  // Binds the CLINT `mtime` callback used by `time` (`Zicntr`) and `stimecmp` (`Sstc`).
  void SetMtimeSource(std::function<uint64_t()> fn);

  // Asserts or clears hardware-driven interrupt pending bits (`MSIP`, `MTIP`,
  // `MEIP`, `SEIP`) without overwriting software-writable `mip` bits.
  void SetIrqBits(uint64_t mask, bool asserted);

  // Returns the architectural `mip` value, dynamically ORing `STIP` (bit 5) when
  // `Sstc` is enabled, `menvcfg.STCE == 1`, and `mtime >= stimecmp`.
  uint64_t EffectiveMip() const;

  // Returns ONLY the software-writable `mip` latch bits (excluding external
  // hardware interrupt lines in `hw_irq_pending_` and `Sstc`-driven `STIP`).
  // Per RISC-V Privileged Spec §3.1.9, `CSRRS`/`CSRRC` on `mip`/`sip` must
  // compute their read-modify-write update against the software-writable bits
  // so external PLIC `SEIP` is never inadvertently latched into `mip_`.
  uint64_t SoftwareMip() const noexcept { return mip_; }

  // Direct fast getters for MMU, trap handling, and JIT control loops.
  uint64_t Satp() const noexcept { return satp_; }
  uint64_t Mstatus() const noexcept { return mstatus_; }
  uint64_t Sstatus() const noexcept;
  uint64_t Stvec() const noexcept { return stvec_; }
  uint64_t Mtvec() const noexcept { return mtvec_; }
  uint64_t Medeleg() const noexcept { return medeleg_; }
  uint64_t Mideleg() const noexcept { return mideleg_; }
  uint64_t Mie() const noexcept { return mie_; }
  uint64_t Stimecmp() const noexcept { return stimecmp_; }
  uint64_t Menvcfg() const noexcept { return menvcfg_; }
  uint64_t Senvcfg() const noexcept { return senvcfg_; }
  uint64_t Mepc() const noexcept { return mepc_; }
  uint64_t Sepc() const noexcept { return sepc_; }
  const IsaConfig& Isa() const noexcept { return isa_; }

  // RISC-V CMO (`Zicboz`/`Zicbom`) privilege gating per CMO Spec §2.4:
  //   - M-mode: always permitted when the extension is enabled.
  //   - S-mode: gated by `menvcfg.{CBZE,CBCFE,CBIE}`.
  //   - U-mode: gated by BOTH `menvcfg` AND `senvcfg`.
  bool CanExecuteCboZero(PrivMode priv) const noexcept;
  bool CanExecuteCboCleanFlush(PrivMode priv) const noexcept;
  // Returns `0` (illegal), `1` (degraded to flush), or `3` (true invalidate).
  uint8_t EffectiveCboInvalMode(PrivMode priv) const noexcept;

  // Transitions `mstatus.FS` to `Dirty` (`0b11`) and asserts `mstatus.SD` (bit 63)
  // when `IsaExt::F` is enabled and `FS` is not already `Dirty`. Returns `true` iff
  // `FS` actually changed so callers can flush vaddr TB caches without flushing TLB.
  bool MarkFsDirty() noexcept;

  // Compact 3-state encoding of `mstatus.FS` for `TbKey::flags` specialization:
  // `0 = Off` (all FP ops trap), `1 = Initial/Clean` (first FP mutation dirties FS),
  // `2 = Dirty` (steady state with zero per-insn FS overhead).
  uint8_t FsState() const noexcept;

  // Thin inline PMP delegations to the embedded `PmpUnit`.
  bool HasActivePmp() const noexcept { return pmp_.HasActive(); }

  bool CheckPmpRange(uint64_t paddr, uint64_t len, PrivMode priv, uint8_t req_perm,
                     bool any_perm = false) const noexcept {
    return pmp_.CheckRange(paddr, len, priv, req_perm, any_perm);
  }

  bool CheckPmpPageUniform(uint64_t page_paddr, PrivMode priv, uint8_t req_perm) const noexcept {
    return pmp_.CheckPageUniform(page_paddr, priv, req_perm);
  }

  // Thin inline `Sdtrig` delegations to the embedded `TriggerUnit`.
  [[nodiscard]] bool HasExecTriggerOnPage(Addr vaddr, PrivMode priv) const noexcept {
    return triggers_.HasExecOnPage(vaddr, priv);
  }

  [[nodiscard]] bool HasDataTriggerOnPage(Addr page_vaddr, PrivMode eff_priv,
                                          bool is_write) const noexcept {
    return triggers_.HasDataOnPage(page_vaddr, eff_priv, is_write);
  }

  [[nodiscard]] bool MatchExecTrigger(Addr pc, PrivMode priv, Addr& matched_tval) noexcept {
    return triggers_.MatchExec(pc, priv, mstatus_, medeleg_, matched_tval);
  }

  [[nodiscard]] bool MatchDataTrigger(Addr vaddr, uint64_t len, PrivMode cur_priv,
                                      PrivMode eff_priv, bool is_read, bool is_write,
                                      Addr& matched_tval) noexcept {
    return triggers_.MatchData(vaddr, len, cur_priv, eff_priv, is_read, is_write, mstatus_,
                               medeleg_, matched_tval);
  }

 private:
  friend struct CsrStaticTable;
  friend void TakeTrap(CpuState& cpu, CsrBank& csrs, const TrapCause& trap);
  friend bool ExecMret(CpuState& cpu, CsrBank& csrs);
  friend bool ExecSret(CpuState& cpu, CsrBank& csrs);

  const CsrDescriptor* FindCustomDescriptor(uint16_t addr) const noexcept;
  bool CanAccess(const CsrDescriptor& desc, const CpuState& cpu) const noexcept;
  uint8_t InvokeWrite(const CsrDescriptor& desc, CpuState& cpu, uint64_t val);
  uint64_t ReadMtime() const;
  bool SstcTimerActive() const noexcept;

  // Thin PMP CSR accessors delegating to `pmp_`.
  uint64_t ReadPmpCfg(uint16_t addr) const noexcept;
  uint8_t WritePmpCfg(uint16_t addr, uint64_t val) noexcept;
  uint64_t ReadPmpAddr(uint16_t addr) const noexcept;
  uint8_t WritePmpAddr(uint16_t addr, uint64_t val) noexcept;

  // Thin `Sdtrig` CSR accessors delegating to `triggers_`.
  uint64_t ReadTselect() const noexcept;
  void WriteTselect(uint64_t val) noexcept;
  uint64_t ReadTdata(uint16_t addr) const noexcept;
  uint8_t WriteTdata(uint16_t addr, uint64_t val) noexcept;
  uint64_t ReadTinfo() const noexcept;

  IsaConfig isa_;

  // Optional dynamic CSR overlay populated only by `RegisterCsr()`. Remains
  // empty in production so `CsrBank` construction performs zero heap allocations.
  std::vector<CsrDescriptor> custom_descriptors_;

  std::function<uint64_t()> mtime_source_;

  // Architectural CSR state (zero-initialized except reset `UXL`/`SXL` in `mstatus_`).
  uint64_t mstatus_ = 0;
  uint64_t misa_ = 0;
  uint64_t medeleg_ = 0;
  uint64_t mideleg_ = 0;
  uint64_t mie_ = 0;
  uint64_t mtvec_ = 0;
  uint64_t mcounteren_ = 0;
  uint64_t menvcfg_ = 0;
  uint64_t mscratch_ = 0;
  uint64_t mepc_ = 0;
  uint64_t mcause_ = 0;
  uint64_t mtval_ = 0;
  uint64_t mip_ = 0;             // Software-writable `mip` bits (`SSIP`, `SEIP`, legacy `STIP`).
  uint64_t hw_irq_pending_ = 0;  // Device-driven `MSIP`, `MTIP`, `MEIP`, `SEIP` lines.
  uint64_t mcycle_offset_ = 0;

  uint64_t stvec_ = 0;
  uint64_t scounteren_ = 0;
  uint64_t senvcfg_ = 0;
  uint64_t sscratch_ = 0;
  uint64_t sepc_ = 0;
  uint64_t scause_ = 0;
  uint64_t stval_ = 0;
  uint64_t stimecmp_ = 0;
  uint64_t satp_ = 0;

  // Embedded value sub-units for 16-region PMP and 4-slot `Sdtrig` triggers.
  PmpUnit pmp_{};
  TriggerUnit triggers_{};
};

// Decodes architectural `mstatus.MPP` against implemented privilege modes in
// `isa`: returns `MACHINE` (3), `SUPERVISOR` (1 iff `isa.HasSupervisor()`), or
// falls back to the lowest implemented privilege mode (`USER` if
// `isa.HasUser()`, else `MACHINE`) for `U` (0), reserved `2`, or unimplemented
// `S` (1).
[[nodiscard]] constexpr PrivMode DecodeMpp(uint64_t mstatus, const IsaConfig& isa) noexcept {
  const uint64_t mpp = (mstatus & csr::kMstatusMppMask) >> csr::kMstatusMppShift;
  if (mpp == static_cast<uint64_t>(PrivMode::MACHINE)) {
    return PrivMode::MACHINE;
  }
  if (mpp == static_cast<uint64_t>(PrivMode::SUPERVISOR) && isa.HasSupervisor()) {
    return PrivMode::SUPERVISOR;
  }
  return isa.HasUser() ? PrivMode::USER : PrivMode::MACHINE;
}

// Resolves the effective data-access privilege mode (`mstatus.MPRV`/`MPP` when
// executing in M-mode with `MPRV=1`, otherwise `cpu.priv`), shared identically
// by the MMU, runtime helpers, and `Sdtrig` data triggers.
[[nodiscard]] inline PrivMode EffectiveDataPriv(const CpuState& cpu, const CsrBank& csrs) noexcept {
  if (cpu.priv == PrivMode::MACHINE && (csrs.Mstatus() & csr::kMstatusMprv) != 0ULL) {
    return DecodeMpp(csrs.Mstatus(), csrs.Isa());
  }
  return cpu.priv;
}

}  // namespace prism
