#pragma once

// =============================================================================
// core/tb_spec_flags.hpp — Shared Translation Block Specialization Contract
// =============================================================================
//
// Defines `TbSpecFlags`, the single source of truth for architectural state
// that compiled Translation Blocks specialize on (and that `TbKey::flags`
// indexes on):
//   - Bit 0     (`satp_active`):  Paged VM active (`satp.MODE != 0`).
//   - Bit 1     (`straddle`):     TB starts at `pc & 0xFFF == 0xFFE` (may span 2 pages).
//   - Bits 3:2  (`fs_state`):     `CsrBank::FsState()` (`0=Off`, `1=Initial/Clean`, `2=Dirty`).
//   - Bit 4     (`frm_invalid`):  `fcsr.frm >= 5` (reserved dynamic rounding mode).
//   - Bit 5     (`pcrel`):        VA-page-independent PC-relative TB (`cpu.pc_page_base`).
//   - Bit 6     (`cboz_enabled`): `cbo.zero` permitted at current `(priv, menvcfg, senvcfg)`.
//
// Sharing this typed struct across `ExecutionEngine`, `TbCache`, `Translator`, and
// `runtime_helpers.cpp` guarantees compile-time agreement between what the
// frontend specializes on and what the JIT cache keys and invalidates on.
// =============================================================================

#include <cstdint>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/types.hpp"

namespace prism {

// Byte offset within a 4 KiB page where a 32-bit instruction straddles into the next page.
inline constexpr uint64_t kStraddlePageOffset = kPageSize - 2ULL;

// Typed TB specialization state packed into `TbKey::flags`.
struct TbSpecFlags {
  bool satp_active = false;
  bool straddle = false;
  uint8_t fs_state = 0U;  // 0=Off, 1=Initial/Clean, 2=Dirty
  bool frm_invalid = false;
  bool pcrel = false;
  bool cboz_enabled = false;

  constexpr bool operator==(const TbSpecFlags&) const noexcept = default;

  // Returns true iff `fcsr.frm` holds a reserved dynamic rounding mode (`5..7`).
  static constexpr bool IsFrmInvalid(uint32_t fcsr) noexcept { return csr::IsFrmInvalid(fcsr); }

  // Returns true iff `pc` sits at byte offset `0xFFE` within its 4 KiB page.
  static constexpr bool IsStraddlePc(Addr pc) noexcept {
    return (pc & kPageMask) == kStraddlePageOffset;
  }

  // Captures the active TB specialization flags from live CPU/CSR state.
  // Never enables `pcrel` on `0x...FFE` straddle starts whose upper parcel
  // depends on the adjacent virtual page.
  static TbSpecFlags Capture(const CsrBank& csrs, const CpuState& cpu, Addr pc,
                             bool allow_pcrel = false) noexcept {
    const bool is_straddle = IsStraddlePc(pc);
    return TbSpecFlags{
        .satp_active = (csrs.Satp() >> csr::kSatpModeShift) != 0ULL,
        .straddle = is_straddle,
        .fs_state = csrs.FsState(),
        .frm_invalid = IsFrmInvalid(cpu.fcsr),
        .pcrel = allow_pcrel && !is_straddle,
        .cboz_enabled = csrs.CanExecuteCboZero(cpu.priv),
    };
  }

  // Packs flags into the canonical `uint32_t` bitfield stored in `TbKey::flags`.
  constexpr uint32_t ToRaw() const noexcept {
    const uint32_t b_satp = satp_active ? (1U << 0) : 0U;
    const uint32_t b_straddle = straddle ? (1U << 1) : 0U;
    const uint32_t b_fs = (static_cast<uint32_t>(fs_state) & 0x3U) << 2;
    const uint32_t b_frm = frm_invalid ? (1U << 4) : 0U;
    const uint32_t b_pcrel = pcrel ? (1U << 5) : 0U;
    const uint32_t b_cboz = cboz_enabled ? (1U << 6) : 0U;
    return b_satp | b_straddle | b_fs | b_frm | b_pcrel | b_cboz;
  }

  // Decodes a raw `TbKey::flags` bitfield back into typed `TbSpecFlags`.
  static constexpr TbSpecFlags FromRaw(uint32_t raw) noexcept {
    return TbSpecFlags{
        .satp_active = (raw & (1U << 0)) != 0U,
        .straddle = (raw & (1U << 1)) != 0U,
        .fs_state = static_cast<uint8_t>((raw >> 2) & 0x3U),
        .frm_invalid = (raw & (1U << 4)) != 0U,
        .pcrel = (raw & (1U << 5)) != 0U,
        .cboz_enabled = (raw & (1U << 6)) != 0U,
    };
  }
};

}  // namespace prism
