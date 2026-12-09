// =============================================================================
// core/pmp_unit.cpp — 16-Region RV64 Physical Memory Protection Implementation
// =============================================================================

#include "core/pmp_unit.hpp"

#include <bit>
#include <cassert>

namespace prism {
namespace {

// `pmpcfg*` stores 8 bytes of `(L, reserved[6:5]=0, A[4:3], X, W, R)`.
constexpr uint64_t kPmpcfgWritableMask = 0x9F9F9F9F9F9F9F9FULL;

// RV64 `pmpaddr*` stores 54 address bits `[55:2]` (bits `[63:54]` are WPRI 0).
constexpr uint64_t kPmpaddrMask = (uint64_t{1} << 54) - 1ULL;
constexpr int kPmpaddrWidthBits = 54;

// Writes an RV64 `pmpcfg*` register while preserving any byte whose `L` (Lock)
// bit is already set and legalizing reserved `R=0 && W=1` encodings to
// `R=0 && W=0` (RISC-V Privileged Spec §3.7.1, base PMP without Smepmp).
void WritePmpcfgRespectingLock(uint64_t& cfg_reg, uint64_t val) noexcept {
  const uint64_t sanitized = val & kPmpcfgWritableMask;
  uint64_t next = cfg_reg;

  for (unsigned byte_idx = 0U; byte_idx < 8U; ++byte_idx) {
    const unsigned shift = byte_idx * 8U;
    const uint8_t cur_byte = static_cast<uint8_t>((cfg_reg >> shift) & 0xFFULL);
    if ((cur_byte & csr::kPmpL) != 0U) {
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
  if ((self_cfg & csr::kPmpL) != 0U) {
    return true;
  }

  if (idx + 1U < num_regions) {
    const uint8_t next_cfg = ReadPmpcfgByte(pmpcfg0, pmpcfg2, idx + 1U);
    if ((next_cfg & csr::kPmpL) != 0U && (next_cfg & csr::kPmpAddrModeMask) == csr::kPmpModeTor) {
      return true;
    }
  }

  return false;
}

}  // namespace

void PmpUnit::Reset() noexcept {
  pmpcfg0_ = 0ULL;
  pmpcfg2_ = 0ULL;
  pmpaddr_.fill(0ULL);
  RebuildRules();
}

uint64_t PmpUnit::ReadCfg(uint16_t addr) const noexcept {
  assert(addr == csr::kPmpcfg0 || addr == csr::kPmpcfg2);
  return (addr == csr::kPmpcfg0) ? pmpcfg0_ : pmpcfg2_;
}

bool PmpUnit::WriteCfg(uint16_t addr, uint64_t val) noexcept {
  assert(addr == csr::kPmpcfg0 || addr == csr::kPmpcfg2);
  uint64_t& cfg_reg = (addr == csr::kPmpcfg0) ? pmpcfg0_ : pmpcfg2_;
  const uint64_t old = cfg_reg;

  WritePmpcfgRespectingLock(cfg_reg, val);
  if (cfg_reg == old) {
    return false;
  }

  RebuildRules();
  return true;
}

uint64_t PmpUnit::ReadAddr(uint16_t addr) const noexcept {
  const std::size_t idx = static_cast<std::size_t>(addr - csr::kPmpaddr0);
  assert(idx < kNumRegions);
  return pmpaddr_[idx];
}

bool PmpUnit::WriteAddr(uint16_t addr, uint64_t val) noexcept {
  const std::size_t idx = static_cast<std::size_t>(addr - csr::kPmpaddr0);
  assert(idx < kNumRegions);

  if (IsPmpAddrLocked(pmpcfg0_, pmpcfg2_, idx, kNumRegions)) {
    return false;
  }

  const uint64_t next = val & kPmpaddrMask;
  if (pmpaddr_[idx] == next) {
    return false;
  }

  pmpaddr_[idx] = next;
  RebuildRules();
  return true;
}

void PmpUnit::RebuildRules() noexcept {
  uint8_t active = 0U;
  bool has_locked = false;

  for (std::size_t idx = 0U; idx < kNumRegions; ++idx) {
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

    rules_[idx] = rule;
  }

  active_count_ = active;
  has_locked_ = has_locked;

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

  for (std::size_t idx = 0U; idx < kNumRegions; ++idx) {
    const PmpRule& rule = rules_[idx];
    if (!rule.enabled || (rule.cfg & kPmpRwx) != kPmpRwx) {
      continue;
    }

    uint64_t cur_start = rule.start;
    uint64_t cur_end = rule.end;
    bool valid = true;

    for (std::size_t hi = 0U; hi < idx; ++hi) {
      const PmpRule& prior = rules_[hi];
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

  fast_rwx_start_ = best_start;
  fast_rwx_end_ = best_end;
}

bool PmpUnit::CheckRangeFrom(uint64_t req_start, uint64_t req_end, PrivMode priv, uint8_t req_perm,
                             bool any_perm, std::size_t start_idx) const noexcept {
  for (std::size_t idx = start_idx; idx < kNumRegions; ++idx) {
    const PmpRule& rule = rules_[idx];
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
        !CheckRangeFrom(req_start, rule.start - 1ULL, priv, req_perm, any_perm, idx + 1U)) {
      return false;
    }
    if (rule.end < req_end &&
        !CheckRangeFrom(rule.end + 1ULL, req_end, priv, req_perm, any_perm, idx + 1U)) {
      return false;
    }
    return true;
  }

  // No matching entry: M-mode defaults to allow; S/U-mode defaults to deny
  // whenever at least one PMP rule is active.
  return priv == PrivMode::MACHINE;
}

bool PmpUnit::CheckRangeSlow(uint64_t req_start, uint64_t req_end, PrivMode priv, uint8_t req_perm,
                             bool any_perm) const noexcept {
  return CheckRangeFrom(req_start, req_end, priv, req_perm, any_perm, /*start_idx=*/0U);
}

}  // namespace prism
