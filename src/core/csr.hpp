#pragma once

// =============================================================================
// core/csr.hpp — Extensible RISC-V CSR Registry & Architectural CSR Bank
// =============================================================================
//
// Defines the descriptor-driven Control and Status Register (`CsrBank`) layer
// shared by instruction translators, runtime helpers, the Sv39 MMU, and trap
// transitions.
//
// ARCHITECTURAL INVARIANTS:
// 1. Every CSR is registered via `CsrDescriptor` with explicit minimum
//    privilege (`min_priv`), read-only status (`addr[11:10] == 0b11`), and
//    optional `IsaExt` gating (`Zicntr`, `Sstc`, etc.).
// 2. Dynamic architectural traps that depend on runtime control bits
//    (`mcounteren`/`scounteren` on `cycle`/`time`/`instret`, `mstatus.TVM` on
//    `satp`, and `menvcfg.STCE`/`mcounteren.TM` on `stimecmp`) are enforced
//    before invoking descriptor callbacks.
// 3. `sstatus`, `sie`, and `sip` are live masked views over `mstatus`, `mie`,
//    and `effective_mip()`/`mideleg` rather than duplicated shadow copies.
// 4. `effective_mip()` dynamically ORs `STIP` (bit 5) when `IsaExt::Sstc` is
//    enabled, `menvcfg.STCE == 1`, and `mtime >= stimecmp`.
// 5. Writes to `satp`, `mstatus`, `sstatus`, `menvcfg`, and `stimecmp` set
//    `context_changed = true` so the translator/JIT loop can end TBs and flush
//    cached TLB/translation state cleanly.
// =============================================================================

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/isa_config.hpp"
#include "core/status.hpp"
#include "core/types.hpp"

namespace prism {

class CsrBank;

// Well-known Phase 1 RISC-V CSR addresses and architectural field bitmasks.
namespace csr {

// Unprivileged floating-point CSRs (gated by `IsaExt::F` and `mstatus.FS != Off`).
inline constexpr uint16_t kFflags = 0x001;
inline constexpr uint16_t kFrm = 0x002;
inline constexpr uint16_t kFcsr = 0x003;

inline constexpr uint64_t kFflagsMask = 0x1FULL;  // Bits [4:0]: NV, DZ, OF, UF, NX
inline constexpr uint64_t kFrmShift = 5;          // Bits [7:5]: dynamic rounding mode
inline constexpr uint64_t kFrmMask = 0x7ULL;
inline constexpr uint64_t kFcsrMask = 0xFFULL;    // Bits [7:0]: `(frm << 5) | fflags`

// Unprivileged (`Zicntr`) read-only counters (`addr[11:10] == 0b11`).
inline constexpr uint16_t kCycle = 0xC00;
inline constexpr uint16_t kTime = 0xC01;
inline constexpr uint16_t kInstret = 0xC02;

// Supervisor-mode CSRs (`PrivMode::Supervisor`).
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

// Minimal Physical Memory Protection (PMP) CSRs (16 entries in RV64).
inline constexpr uint16_t kPmpcfg0 = 0x3A0;
inline constexpr uint16_t kPmpcfg2 = 0x3A2;
inline constexpr uint16_t kPmpaddr0 = 0x3B0;

// Debug / Trace Trigger stubs (zero hardware triggers).
inline constexpr uint16_t kTselect = 0x7A0;
inline constexpr uint16_t kTdata1 = 0x7A1;
inline constexpr uint16_t kTdata2 = 0x7A2;
inline constexpr uint16_t kTdata3 = 0x7A3;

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

// `menvcfg` (`Sstc` enable), `mcounteren`/`scounteren`, and `satp` constants.
inline constexpr uint64_t kMenvcfgStce = uint64_t{1} << 63;
inline constexpr uint64_t kCounterenCy = uint64_t{1} << 0;
inline constexpr uint64_t kCounterenTm = uint64_t{1} << 1;
inline constexpr uint64_t kCounterenIr = uint64_t{1} << 2;
inline constexpr uint64_t kSatpModeShift = 60;
inline constexpr uint64_t kSatpModeBare = 0;
inline constexpr uint64_t kSatpModeSv39 = 8;

}  // namespace csr

// Result of an architectural CSR read attempt.
struct CsrResult {
  bool ok = false;     // `false` if CSR access is illegal at current priv/ISA state.
  uint64_t value = 0;  // CSR value read when `ok == true`.
};

// Declarative registration entry for a single 12-bit RISC-V CSR.
struct CsrDescriptor {
  uint16_t addr = 0;                                  // 12-bit CSR address (`0x000..0xFFF`).
  PrivMode min_priv = PrivMode::MACHINE;              // Minimum privilege required to access.
  bool read_only = false;                             // True for `addr[11:10] == 0b11` CSRs.
  std::optional<IsaExt> required_ext = std::nullopt;  // Optional gating ISA extension.
  std::function<uint64_t(const CsrBank&, const CpuState&)> read;  // Read callback.
  std::function<void(CsrBank&, CpuState&, uint64_t)> write;  // Write callback (optional if RO).
};

// Architectural CSR storage and privilege-checked dispatch registry for one hart.
class CsrBank {
 public:
  // Total 12-bit CSR address space (`2^12 = 4096` entries).
  static constexpr std::size_t kCsrSpaceSize = 4096;

  explicit CsrBank(const IsaConfig& isa);

  // Registers (or replaces) a CSR descriptor for a 12-bit CSR address.
  Status RegisterCsr(CsrDescriptor desc);

  // Attempts a privilege- and extension-checked CSR read.
  CsrResult Read(uint16_t addr, const CpuState& cpu) const;

  // Attempts a privilege- and extension-checked CSR write. Sets `context_changed`
  // to `true` on writes to translation/privilege-context CSRs (`satp`, `mstatus`,
  // `sstatus`, `menvcfg`, `stimecmp`) and `false` otherwise.
  bool Write(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed);

  // Debugger CSR read bypassing privilege checks and dynamic gates (`FS == Off`,
  // `mcounteren`/`scounteren`, `TVM`), enforcing only ISA extension presence.
  CsrResult DebugRead(uint16_t addr, const CpuState& cpu) const;

  // Debugger CSR write bypassing privilege and dynamic gates while honoring
  // ISA extension presence and read-only CSR descriptors. Sets `context_changed`
  // identically to `Write` so callers can flush SoftTLB / vaddr JIT caches.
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
  uint64_t Mepc() const noexcept { return mepc_; }
  uint64_t Sepc() const noexcept { return sepc_; }
  const IsaConfig& Isa() const noexcept { return isa_; }

  // Transitions `mstatus.FS` to `Dirty` (`0b11`) and asserts `mstatus.SD` (bit 63)
  // when `IsaExt::F` is enabled and `FS` is not already `Dirty`. Returns `true` iff
  // `FS` actually changed so callers can flush vaddr TB caches without flushing TLB.
  bool MarkFsDirty() noexcept;

  // Compact 3-state encoding of `mstatus.FS` for `TbKey::flags` specialization:
  // `0 = Off` (all FP ops trap), `1 = Initial/Clean` (first FP mutation dirties FS),
  // `2 = Dirty` (steady state with zero per-insn FS overhead).
  uint8_t FsState() const noexcept;

 private:
  friend void TakeTrap(CpuState& cpu, CsrBank& csrs, const TrapCause& trap);
  friend bool ExecMret(CpuState& cpu, CsrBank& csrs);
  friend bool ExecSret(CpuState& cpu, CsrBank& csrs);

  const CsrDescriptor* FindDescriptor(uint16_t addr) const noexcept;
  bool CanAccess(const CsrDescriptor& desc, const CpuState& cpu) const noexcept;
  bool IsDynamicAccessAllowed(uint16_t addr, const CpuState& cpu) const noexcept;
  uint64_t ReadMtime() const;
  bool SstcTimerActive() const noexcept;

  void RegisterCsrUnchecked(CsrDescriptor desc);
  void RegisterUnprivilegedCsrs();
  void RegisterSupervisorCsrs();
  void RegisterMachineCsrs();

  IsaConfig isa_;

  // O(1) lookup table mapping 12-bit CSR addresses to indices in `descriptors_`,
  // initialized to `-1` for unregistered slots.
  std::array<int16_t, kCsrSpaceSize> index_by_addr_{};
  std::vector<CsrDescriptor> descriptors_;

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
  uint64_t sscratch_ = 0;
  uint64_t sepc_ = 0;
  uint64_t scause_ = 0;
  uint64_t stval_ = 0;
  uint64_t stimecmp_ = 0;
  uint64_t satp_ = 0;

  // Minimal non-enforcing PMP storage (`pmpcfg0`, `pmpcfg2`, `pmpaddr0..15`).
  static constexpr std::size_t kNumPmpRegions = 16;
  uint64_t pmpcfg0_ = 0;
  uint64_t pmpcfg2_ = 0;
  std::array<uint64_t, kNumPmpRegions> pmpaddr_{};
};

}  // namespace prism
