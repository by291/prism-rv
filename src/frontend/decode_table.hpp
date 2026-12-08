#pragma once

// =============================================================================
// frontend/decode_table.hpp — Declarative 32-Bit RISC-V Decode Table
// =============================================================================
//
// Exposes the build-time generated 32-bit RV64 instruction decode table
// (`prism::kAllDecodeEntries`) and the top-level instruction decoding APIs:
//   - `InstFormat` and `DecodeEntry`: operand layout and `(mask, match)` metadata
//     for every 32-bit uncompressed RISC-V instruction.
//   - `prism::kAllDecodeEntries`: unified `constexpr` array of all 209 RV64
//     entries generated from `src/frontend/rv64_isa.def` via
//     `scripts/gen_decoder.py` into `frontend/rv64_decode_table_gen.hpp`
//     (with build-time pairwise disjointness and format-vs-mask validation).
//   - `DecodeRv32` / `DecodeInstruction`: O(1) major-opcode bucketed 32-bit
//     decoder and unified 16/32-bit `IsaConfig`-gated decoder entrypoint.
// =============================================================================

#include <array>
#include <cstdint>

#include "core/isa_config.hpp"
#include "frontend/decoded_inst.hpp"

namespace prism {

// Operand and immediate extraction layout for a 32-bit instruction entry.
enum class InstFormat : uint8_t {
  R = 0,     // rd, rs1, rs2
  I,         // rd, rs1, sign-extended imm[11:0]
  I_SHAMT6,  // rd, rs1, unsigned shamt[5:0] (RV64I/RVB 64-bit shifts)
  I_SHAMT5,  // rd, rs1, unsigned shamt[4:0] (RV64I/RVB 32-bit `W` shifts)
  S,         // rs1, rs2, sign-extended imm[11:0]
  B,         // rs1, rs2, sign-extended byte offset imm[12:1|0]
  U,         // rd, sign-extended shifted imm[31:12] << 12
  J,         // rd, sign-extended byte offset imm[20:1|0]
  AMO,       // rd, rs1, rs2, aq, rl
  CSR,       // rd, rs1 (or 5-bit zimm), unsigned 12-bit CSR addr in imm
  FENCE,     // unsigned 12-bit `{fm, pred, succ}` in imm
  RS1_RS2,   // rs1, rs2 (`SFENCE.VMA`, where `rd == 0` is enforced by mask)
  R_RM,      // rd, rs1, rs2, 3-bit rounding mode `rm` (`word[14:12]`)
  R4,        // rd, rs1, rs2, rs3 (`word[31:27]`), 3-bit `rm` (`word[14:12]`)
  NONE,      // no register or immediate operands (ECALL, EBREAK, MRET, SRET, WFI, FENCE.I)
};

// Single declarative entry in the 32-bit RV64 decode table.
struct DecodeEntry {
  uint32_t mask;
  uint32_t match;
  RvOpcode op;
  InstGroup group;
  IsaExt ext;
  InstFormat format;
};

}  // namespace prism

// Pull in the build-time generated `prism::kAllDecodeEntries` array at global
// scope so standard includes inside the generated header stay out of `prism`.
#include "frontend/rv64_decode_table_gen.hpp"

namespace prism {

// Decodes a 32-bit uncompressed RISC-V instruction (`(word & 0x3) == 0x3`)
// without applying `IsaConfig` extension gating. Unrecognized words return
// `RvOpcode::ILLEGAL` with `len = 4` and `raw = word`.
DecodedInst DecodeRv32(uint32_t word) noexcept;

// Top-level RISC-V instruction decoder:
//   - If `(raw_bytes & 0x3) != 0x3`: checks `isa.Has(IsaExt::C)` and invokes
//     `DecodeRvc(raw_bytes & 0xFFFF)`, preserving `len = 2` and 16-bit `raw`.
//   - Otherwise invokes `DecodeRv32(raw_bytes)` with `len = 4`.
//   - Enforces `isa.Has(inst.ext)`, returning `RvOpcode::ILLEGAL` with `len` and
//     `raw` preserved if the required extension is disabled.
DecodedInst DecodeInstruction(uint32_t raw_bytes, const IsaConfig& isa) noexcept;

}  // namespace prism
