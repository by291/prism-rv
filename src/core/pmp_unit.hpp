#pragma once

// =============================================================================
// core/pmp_unit.hpp — 16-Region RV64 Physical Memory Protection (PMP) Unit
// =============================================================================
//
// Self-contained implementation of the RV64 16-entry Physical Memory Protection
// subsystem (`pmpcfg0`, `pmpcfg2`, `pmpaddr0..15`) per RISC-V Privileged Spec
// §3.7.1:
//   - Decodes OFF, TOR, NA4, and NAPOT entries into precomputed inclusive
//     physical byte spans `[start, end]` whenever a PMP CSR mutates.
//   - Enforces entry lock (`L = 1`) immutability for both `pmpcfg*` lanes and
//     `pmpaddr[i]` (including next-entry locked TOR lower bounds) and WARL
//     legalization of reserved `R=0 && W=1` encodings to `R=0 && W=0`.
//   - Precomputes the widest disjoint `R|W|X` fast span `[fast_rwx_start_,
//     fast_rwx_end_]` so `CheckRange` and `CheckPageUniform` execute in O(1)
//     inline on common OS DRAM regions (e.g., OpenSBI catch-all entries).
//   - Zero dependencies on `CsrBank` or `CpuState` (Layer 0 leaf component).
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/types.hpp"

namespace prism {

namespace csr {

// Physical Memory Protection (PMP) CSR addresses (16 entries in RV64).
inline constexpr uint16_t kPmpcfg0 = 0x3A0;
inline constexpr uint16_t kPmpcfg2 = 0x3A2;
inline constexpr uint16_t kPmpaddr0 = 0x3B0;

// RV64 Physical Memory Protection (`pmpcfg*`) per-entry bit masks (Priv Spec §3.7.1).
inline constexpr uint8_t kPmpR = 0x01U;
inline constexpr uint8_t kPmpW = 0x02U;
inline constexpr uint8_t kPmpX = 0x04U;
inline constexpr uint8_t kPmpAddrModeMask = 0x18U;
inline constexpr uint8_t kPmpModeOff = 0x00U;
inline constexpr uint8_t kPmpModeTor = 0x08U;
inline constexpr uint8_t kPmpModeNa4 = 0x10U;
inline constexpr uint8_t kPmpModeNapot = 0x18U;
inline constexpr uint8_t kPmpL = 0x80U;

}  // namespace csr

// Architectural 16-region RV64 PMP register file and range permission checker.
class PmpUnit {
 public:
  static constexpr std::size_t kNumRegions = 16;

  PmpUnit() noexcept = default;

  // Clears all PMP configuration and address registers (including locked
  // entries, matching architectural hardware reset) and rebuilds lookup state.
  void Reset() noexcept;

  // Reads `pmpcfg0` (`0x3A0`) or `pmpcfg2` (`0x3A2`).
  [[nodiscard]] uint64_t ReadCfg(uint16_t addr) const noexcept;

  // Writes `pmpcfg0` or `pmpcfg2` while preserving locked (`L=1`) lanes and
  // legalizing reserved `R=0, W=1` combinations. Returns `true` iff any
  // effective bit changed and the precomputed rule table was rebuilt.
  [[nodiscard]] bool WriteCfg(uint16_t addr, uint64_t val) noexcept;

  // Reads `pmpaddr0..15` (`0x3B0..0x3BF`).
  [[nodiscard]] uint64_t ReadAddr(uint16_t addr) const noexcept;

  // Writes `pmpaddr0..15`, ignoring writes if entry `i` is locked (`L=1`) or
  // if entry `i+1` is locked in TOR mode. Returns `true` iff the stored
  // 54-bit address changed and the precomputed rule table was rebuilt.
  [[nodiscard]] bool WriteAddr(uint16_t addr, uint64_t val) noexcept;

  // Returns `true` iff at least one of the 16 PMP entries has `A != OFF`.
  // Under QEMU's 0-rule passthrough convention, S/U-mode accesses bypass PMP
  // while `HasActive() == false` and strictly default-deny once `>= 1` rule is
  // configured.
  [[nodiscard]] bool HasActive() const noexcept { return active_count_ != 0U; }

  // Validates whether physical byte range `[paddr, paddr + len)` is permitted
  // under the active 16-entry PMP configuration for privilege `priv` and
  // requested permission mask `req_perm` (`csr::kPmp{R,W,X}`).
  // When `any_perm == true` (used by `cbo.clean`/`cbo.flush`/`CBIE=01 inval`),
  // matching any bit in `req_perm` suffices; otherwise all bits are required.
  //
  // Inline O(1) fast paths avoid cross-TU calls and rule-table scans for:
  //   1. Unconfigured PMP (`active_count_ == 0`, QEMU 0-rule passthrough),
  //   2. M-mode with zero locked entries (`!has_locked_`), and
  //   3. Ranges fully inside the precomputed disjoint `R|W|X` fast span
  //      `[fast_rwx_start_, fast_rwx_end_]` (covers 99.99%+ of Linux/xv6 DRAM).
  [[nodiscard]] bool CheckRange(uint64_t paddr, uint64_t len, PrivMode priv, uint8_t req_perm,
                                bool any_perm = false) const noexcept {
    if (len == 0ULL || active_count_ == 0U) {
      return true;
    }

    if (priv == PrivMode::MACHINE && !has_locked_) {
      return true;
    }

    const uint64_t req_end = paddr + (len - 1ULL);
    if (req_end < paddr) {
      return false;
    }

    if (paddr >= fast_rwx_start_ && req_end <= fast_rwx_end_ &&
        (!any_perm || (req_perm & (csr::kPmpR | csr::kPmpW | csr::kPmpX)) != 0U)) {
      return true;
    }

    return CheckRangeSlow(paddr, req_end, priv, req_perm, any_perm);
  }

  // Returns `true` iff the entire 4 KiB physical page containing `page_paddr`
  // has uniform permission `req_perm` under PMP (no sub-page boundary splits
  // the page), making it safe to install in `SoftTlb` or cache/chain TBs.
  [[nodiscard]] bool CheckPageUniform(uint64_t page_paddr, PrivMode priv,
                                      uint8_t req_perm) const noexcept {
    if (active_count_ == 0U) {
      return true;
    }

    if (priv == PrivMode::MACHINE && !has_locked_) {
      return true;
    }

    const uint64_t page_base = page_paddr & ~kPageMask;
    const uint64_t page_end = page_base + kPageMask;
    if (page_base >= fast_rwx_start_ && page_end <= fast_rwx_end_) {
      return true;
    }

    return CheckRangeSlow(page_base, page_end, priv, req_perm, /*any_perm=*/false);
  }

 private:
  // Precomputed inclusive physical range for one RV64 PMP entry (`0..15`),
  // rebuilt only on `pmpcfg*`/`pmpaddr*` mutations or `Reset()`.
  struct PmpRule {
    uint64_t start = 0;    // Inclusive physical start address.
    uint64_t end = 0;      // Inclusive physical end address (`start <= end` when enabled).
    uint8_t cfg = 0;       // Legalized `pmpcfg` byte (`L`, `A[4:3]`, `X`, `W`, `R`).
    bool enabled = false;  // True iff `A != OFF` and non-empty (`TOR` with `start < end_excl`).
  };

  void RebuildRules() noexcept;
  bool CheckRangeSlow(uint64_t req_start, uint64_t req_end, PrivMode priv, uint8_t req_perm,
                      bool any_perm) const noexcept;
  bool CheckRangeFrom(uint64_t req_start, uint64_t req_end, PrivMode priv, uint8_t req_perm,
                      bool any_perm, std::size_t start_idx) const noexcept;

  uint64_t pmpcfg0_ = 0;
  uint64_t pmpcfg2_ = 0;
  std::array<uint64_t, kNumRegions> pmpaddr_{};
  std::array<PmpRule, kNumRegions> rules_{};

  // Largest contiguous inclusive interval `[fast_rwx_start_, fast_rwx_end_]`
  // completely inside a single `R|W|X` rule and disjoint from all higher-priority
  // rules (`start > end` sentinel means empty). Enables 2-comparison O(1) inline
  // PMP fast paths for OS DRAM regions (e.g., OpenSBI catch-all entry above
  // firmware/MMIO regions).
  uint64_t fast_rwx_start_ = 1ULL;
  uint64_t fast_rwx_end_ = 0ULL;
  uint8_t active_count_ = 0;
  bool has_locked_ = false;
};

}  // namespace prism
