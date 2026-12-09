// =============================================================================
// core/trigger_unit.cpp — Architectural `Sdtrig` Debug Trigger Implementation
// =============================================================================

#include "core/trigger_unit.hpp"

#include <algorithm>

#include "core/watchpoint.hpp"

namespace prism {
namespace {

// Local copies of `mstatus.{SIE,MIE}` and `medeleg` breakpoint bit (3) keep
// `TriggerUnit` strictly independent of `CsrBank` / `csr.hpp`.
constexpr uint64_t kMstatusSieBit = uint64_t{1} << 1;
constexpr uint64_t kMstatusMieBit = uint64_t{1} << 3;
constexpr uint64_t kBreakpointDelegBit = uint64_t{1} << 3;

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

// RISC-V Debug Spec §5.2.3 (`Sdtrig` native `action=0` triggers without
// `tcontrol`): suppress firing while interrupts are disabled in the trap
// handler's privilege mode so a trap handler accessing a triggered address
// cannot recursively re-enter itself infinitely.
bool IsNativeTriggerSuppressed(PrivMode cur_priv, uint64_t mstatus, uint64_t medeleg) noexcept {
  if (cur_priv == PrivMode::MACHINE && (mstatus & kMstatusMieBit) == 0ULL) {
    return true;
  }

  if (cur_priv == PrivMode::SUPERVISOR && (medeleg & kBreakpointDelegBit) != 0ULL &&
      (mstatus & kMstatusSieBit) == 0ULL) {
    return true;
  }

  return false;
}

}  // namespace

void TriggerUnit::Reset() noexcept {
  tselect_ = 0ULL;
  triggers_.fill(DebugTrigger{});
  RebuildCache();
}

void TriggerUnit::WriteTselect(uint64_t val) noexcept {
  // WARL: accept valid trigger indices `0..kNumTriggers-1` and ignore
  // out-of-range writes so standard probe loops (`0, 1, 2, ...`) discover the
  // exact trigger count when readback differs.
  if (val < csr::kNumTriggers) {
    tselect_ = val;
  }
}

uint64_t TriggerUnit::ReadTdata(uint16_t addr) const noexcept {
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

bool TriggerUnit::WriteTdata(uint16_t addr, uint64_t val, const IsaConfig& isa) noexcept {
  switch (addr) {
    case csr::kTdata1: {
      const uint64_t next = LegalizeMcontrol6(val, isa);
      DebugTrigger& trig = triggers_[tselect_];
      if (trig.tdata1 == next) {
        return false;
      }
      trig.tdata1 = next;
      RebuildCache();
      return true;
    }

    case csr::kTdata2: {
      DebugTrigger& trig = triggers_[tselect_];
      if (trig.tdata2 == val) {
        return false;
      }
      trig.tdata2 = val;
      RebuildCache();
      return true;
    }

    case csr::kTdata3:
    default:
      return false;
  }
}

void TriggerUnit::RebuildCache() noexcept {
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

  exec_priv_mask_ = exec_mask;
  load_priv_mask_ = load_mask;
  store_priv_mask_ = store_mask;
}

bool TriggerUnit::HasOnPageSlow(Addr vaddr, PrivMode priv, bool is_exec,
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

bool TriggerUnit::MatchExec(Addr pc, PrivMode priv, uint64_t mstatus, uint64_t medeleg,
                            Addr& out_tval) noexcept {
  const uint8_t priv_bit = static_cast<uint8_t>(1U << static_cast<uint8_t>(priv));
  if ((exec_priv_mask_ & priv_bit) == 0U) {
    return false;
  }

  if (IsNativeTriggerSuppressed(priv, mstatus, medeleg)) {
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
        out_tval = pc;
        matched = true;
      }
    }
  }

  return matched;
}

bool TriggerUnit::MatchData(Addr vaddr, uint64_t len, PrivMode cur_priv, PrivMode eff_priv,
                            bool is_read, bool is_write, uint64_t mstatus, uint64_t medeleg,
                            Addr& out_tval) noexcept {
  if (len == 0ULL || (!is_read && !is_write)) {
    return false;
  }

  const uint8_t eff_bit = static_cast<uint8_t>(1U << static_cast<uint8_t>(eff_priv));
  const bool maybe_read = is_read && ((load_priv_mask_ & eff_bit) != 0U);
  const bool maybe_write = is_write && ((store_priv_mask_ & eff_bit) != 0U);
  if (!maybe_read && !maybe_write) {
    return false;
  }

  if (IsNativeTriggerSuppressed(cur_priv, mstatus, medeleg)) {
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
        out_tval = std::max(vaddr, trig.range_base);
        matched = true;
      }
    }
  }

  return matched;
}

}  // namespace prism
