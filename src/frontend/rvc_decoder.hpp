// =============================================================================
// frontend/rvc_decoder.hpp — RV64C 16-Bit Compressed Instruction Expander
// =============================================================================
//
// Expands 16-bit RISC-V "C" extension halfwords (`(halfword & 0x3) != 0x3`)
// across Quadrants 0, 1, and 2 into canonical `DecodedInst` values (`len = 2`,
// `is_compressed = true`, `raw = halfword`) targeted at the base `I` / `Priv`
// execution translators (`InstGroup::Rvi` / `InstGroup::Priv`, `IsaExt::I`).
// =============================================================================

#pragma once

#include <cstdint>
#include <optional>

#include "frontend/decoded_inst.hpp"

namespace prism {

// Decodes a 16-bit RV64C halfword into its canonical expanded `DecodedInst`.
// Returns `std::nullopt` for reserved/illegal RVC encodings, unimplemented
// floating-point compressed instructions (`C.FLD`/`C.FSD`/`C.FLDSP`/`C.FSDSP`),
// or non-compressed 32-bit parcels (`(halfword & 0x3) == 0x3`).
// Legal RVC HINT encodings expand cleanly to canonical `x0`-targeted or
// zero-immediate operations per RISC-V Unprivileged Spec Table 16.6.
std::optional<DecodedInst> decode_rvc(uint16_t halfword) noexcept;

}  // namespace prism
