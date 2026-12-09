#pragma once

// =============================================================================
// core/trigger_unit.hpp — Architectural `Sdtrig` Debug Trigger Unit
// =============================================================================
//
// Self-contained implementation of the RISC-V Debug Spec v1.0 (`Sdtrig`)
// trigger module (`tselect`, `tdata1..3`, `tinfo`) supporting 4 `mcontrol6`
// (`type = 6`) triggers with exact (`match = 0`) and NAPOT (`match = 1`)
// execute/load/store matching:
//   - Maintains cached per-privilege active bitmasks (`exec_priv_mask_`,
//     `load_priv_mask_`, `store_priv_mask_`) for O(1) fast-path skips during
//     SoftTLB fill and TB translation.
//   - Enforces RISC-V Debug Spec §5.2.3 `action=0` trap-handler re-entrancy
//     suppression via `(cur_priv, mstatus, medeleg)` passed into `MatchExec`
//     and `MatchData`, keeping `TriggerUnit` completely decoupled from
//     `CsrBank` and `CpuState`.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/isa_config.hpp"
#include "core/types.hpp"

namespace prism {

namespace csr {

// Architectural `Sdtrig` Debug / Trace Trigger CSR addresses (`kNumTriggers = 4`,
// `mcontrol6` `type = 6`).
inline constexpr uint16_t kTselect = 0x7A0;
inline constexpr uint16_t kTdata1 = 0x7A1;
inline constexpr uint16_t kTdata2 = 0x7A2;
inline constexpr uint16_t kTdata3 = 0x7A3;
inline constexpr uint16_t kTinfo = 0x7A4;

// Architectural `Sdtrig` Debug Trigger constants (RISC-V Debug Spec v1.0 §5.7).
inline constexpr std::size_t kNumTriggers = 4;
inline constexpr uint64_t kMcontrol6TypeShift = 60;
inline constexpr uint64_t kMcontrol6TypeMask = uint64_t{0xF} << kMcontrol6TypeShift;
inline constexpr uint64_t kMcontrol6Type = uint64_t{6} << kMcontrol6TypeShift;
inline constexpr uint64_t kMcontrol6Hit0 = uint64_t{1} << 22;
inline constexpr uint64_t kMcontrol6MatchShift = 7;
inline constexpr uint64_t kMcontrol6MatchMask = uint64_t{0xF} << kMcontrol6MatchShift;
inline constexpr uint64_t kMcontrol6MatchExact = uint64_t{0} << kMcontrol6MatchShift;
inline constexpr uint64_t kMcontrol6MatchNapot = uint64_t{1} << kMcontrol6MatchShift;
inline constexpr uint64_t kMcontrol6M = uint64_t{1} << 6;
inline constexpr uint64_t kMcontrol6S = uint64_t{1} << 4;
inline constexpr uint64_t kMcontrol6U = uint64_t{1} << 3;
inline constexpr uint64_t kMcontrol6Execute = uint64_t{1} << 2;
inline constexpr uint64_t kMcontrol6Store = uint64_t{1} << 1;
inline constexpr uint64_t kMcontrol6Load = uint64_t{1} << 0;

// `tinfo`: `version[31:24] = 1` (Sdtrig v1.0) | bit 6 (`mcontrol6` supported).
inline constexpr uint64_t kTinfoValue = (uint64_t{1} << 24) | (uint64_t{1} << 6);

}  // namespace csr

// Per-hart architectural `Sdtrig` trigger bank and page/address matcher.
class TriggerUnit {
 public:
  TriggerUnit() noexcept = default;

  // Resets `tselect` and all `kNumTriggers` slots to disabled `mcontrol6`
  // state and clears the cached per-privilege bitmasks.
  void Reset() noexcept;

  // Reads/writes `tselect` (`0x7A0`). Out-of-range writes (`>= kNumTriggers`)
  // are ignored per WARL probe semantics.
  [[nodiscard]] uint64_t ReadTselect() const noexcept { return tselect_; }
  void WriteTselect(uint64_t val) noexcept;

  // Reads `tdata1` (`0x7A1`), `tdata2` (`0x7A2`), or `tdata3` (`0x7A3`).
  [[nodiscard]] uint64_t ReadTdata(uint16_t addr) const noexcept;

  // Writes `tdata1`/`tdata2`/`tdata3` on the currently selected slot,
  // legalizing `mcontrol6` fields against `isa` and rebuilding cached masks.
  // Returns `true` iff `tdata1` or `tdata2` actually changed.
  [[nodiscard]] bool WriteTdata(uint16_t addr, uint64_t val, const IsaConfig& isa) noexcept;

  // Returns the fixed `tinfo` (`0x7A4`) capability word.
  [[nodiscard]] static constexpr uint64_t ReadTinfo() noexcept { return csr::kTinfoValue; }

  // Returns `true` if any armed `Sdtrig` `execute=1` trigger enabled for `priv`
  // overlaps the 4 KiB virtual page containing `vaddr`. Conservatively ignores
  // `MIE`/`SIE` re-entrancy gating so toggling interrupt enables never flushes
  // `TbCache` or `JumpCache`.
  [[nodiscard]] bool HasExecOnPage(Addr vaddr, PrivMode priv) const noexcept {
    const uint8_t priv_bit = static_cast<uint8_t>(1U << static_cast<uint8_t>(priv));
    if ((exec_priv_mask_ & priv_bit) == 0U) {
      return false;
    }
    return HasOnPageSlow(vaddr, priv, /*is_exec=*/true, /*is_write=*/false);
  }

  // Returns `true` if any armed `Sdtrig` `load=1` (`!is_write`) or `store=1`
  // (`is_write`) trigger enabled for `eff_priv` overlaps the 4 KiB virtual page
  // containing `page_vaddr`. Conservatively ignores `MIE`/`SIE` gating so
  // `SoftTlb` skips tag installation strictly on triggered pages.
  [[nodiscard]] bool HasDataOnPage(Addr page_vaddr, PrivMode eff_priv,
                                   bool is_write) const noexcept {
    const uint8_t priv_bit = static_cast<uint8_t>(1U << static_cast<uint8_t>(eff_priv));
    const uint8_t mask = is_write ? store_priv_mask_ : load_priv_mask_;
    if ((mask & priv_bit) == 0U) {
      return false;
    }
    return HasOnPageSlow(page_vaddr, eff_priv, /*is_exec=*/false, is_write);
  }

  // Checks whether fetching/executing at `pc` in `priv` matches an active
  // `Sdtrig` `execute=1` trigger, enforcing RISC-V Debug Spec §5.2.3
  // `action=0` `MIE`/`SIE` trap-handler re-entrancy gating using `mstatus` and
  // `medeleg`. On match, latches `hit0` on all matching triggers, writes `pc`
  // to `out_tval`, and returns `true`.
  [[nodiscard]] bool MatchExec(Addr pc, PrivMode priv, uint64_t mstatus, uint64_t medeleg,
                               Addr& out_tval) noexcept;

  // Checks whether a data access `[vaddr, vaddr + len)` executing at `cur_priv`
  // with effective privilege `eff_priv` (honoring `mstatus.MPRV`/`MPP`) matches
  // an active `Sdtrig` `load=1` and/or `store=1` trigger, enforcing `action=0`
  // `MIE`/`SIE` re-entrancy gating using `mstatus` and `medeleg`. On match,
  // latches `hit0`, writes the first overlapped byte address
  // (`max(vaddr, trigger.range_base)`) to `out_tval`, and returns `true`.
  [[nodiscard]] bool MatchData(Addr vaddr, uint64_t len, PrivMode cur_priv, PrivMode eff_priv,
                               bool is_read, bool is_write, uint64_t mstatus, uint64_t medeleg,
                               Addr& out_tval) noexcept;

 private:
  // Precomputed `Sdtrig` `mcontrol6` trigger slot (`0..kNumTriggers-1`).
  struct DebugTrigger {
    uint64_t tdata1 = csr::kMcontrol6Type;  // Legalized `mcontrol6` register value.
    uint64_t tdata2 = 0;                    // Match address or NAPOT pattern.
    Addr range_base = 0;                    // Inclusive decoded match start address.
    Addr range_end = 0;                     // Inclusive decoded match end address.
    uint8_t priv_mask = 0;                  // Bitmask indexed by `static_cast<uint8_t>(PrivMode)`.
    bool exec = false;                      // `mcontrol6.execute`
    bool load = false;                      // `mcontrol6.load`
    bool store = false;                     // `mcontrol6.store`
  };

  void RebuildCache() noexcept;
  bool HasOnPageSlow(Addr vaddr, PrivMode priv, bool is_exec, bool is_write) const noexcept;

  uint64_t tselect_ = 0;
  std::array<DebugTrigger, csr::kNumTriggers> triggers_{};
  uint8_t exec_priv_mask_ = 0;
  uint8_t load_priv_mask_ = 0;
  uint8_t store_priv_mask_ = 0;
};

}  // namespace prism
