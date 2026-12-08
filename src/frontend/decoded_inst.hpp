#pragma once

// =============================================================================
// frontend/decoded_inst.hpp — Canonical Decoded RISC-V Instruction Metadata
// =============================================================================
//
// Defines the frontend's canonical decoded instruction representation shared
// between `DecodeRvc`, `DecodeTable`, and the per-extension IR translators:
//   - `InstGroup`: coarse translator dispatch group (`RVI`, `RVM`, `RVA`,
//     `RVB`, `RVF`, `RVD`, `ZICSR`, `PRIV`) decoupled from `IsaExt` gating.
//   - `RvOpcode`, `kRvOpcodeCount`, `RvOpcodeName`: generated at build time
//     from `src/frontend/rv64_isa.def` into `frontend/rv64_opcodes_gen.hpp`
//     (RV64IMAFD + Zicsr + Zifencei + Privileged + Bitmanip + Zicond + CMO).
//     Compressed RV64C instructions expand directly into their canonical base
//     opcodes with `DecodedInst::len == 2` and `is_compressed == true`.
//   - `DecodedInst`: decoded operands, byte length (`2` vs `4`), compression
//     flag, atomic ordering bits (`aq`/`rl`), raw bits for trap `mtval`/`stval`,
//     and required `IsaExt` for `IsaConfig` gating.
// =============================================================================

#include <cstdint>
#include <string_view>

#include "core/isa_config.hpp"
#include "core/types.hpp"
#include "frontend/rv64_opcodes_gen.hpp"

namespace prism {

// Coarse translator dispatch group corresponding to per-extension translators
// (`trans_{rvi,rvm,rva,rvb,rvf,rvd,zicsr,priv}`). Kept distinct from `IsaExt`
// so system instructions (`ECALL`, `EBREAK`, `MRET`, `SRET`, `WFI`,
// `SFENCE.VMA`, `FENCE.I`, `CBO.*`) route uniformly to `PRIV` while preserving
// per-instruction `IsaExt` gating (`I`, `ZIFENCEI`, `ZICBOM`, `ZICBOZ`).
enum class InstGroup : uint8_t {
  RVI = 0,
  RVM,
  RVA,
  RVB,
  RVF,
  RVD,
  ZICSR,
  PRIV,
};

// Canonical decoded RISC-V instruction produced by `DecodeRvc`, `DecodeRv32`,
// and `DecodeInstruction`.
//
// FIELD CONVENTIONS:
// - `imm`:
//   * U-type (`LUI`, `AUIPC`): sign-extended 64-bit shifted upper immediate (`imm[31:12] << 12`).
//   * J-type / B-type: sign-extended byte PC offset (LSB always 0).
//   * I-type / S-type: sign-extended 12-bit offset/immediate.
//   * Shifts (`SLLI`..`SRAIW`, `SLLI.UW`, `RORI`, `RORIW`, `B*I`): unsigned 6-bit (`0..63`) or
//     5-bit (`0..31`) shift/bit index.
//   * Zicsr: unsigned 12-bit CSR address (`0x000..0xFFF`, never sign-extended).
//   * `FENCE`: 12-bit `{fm, pred, succ}` field (`word[31:20]`).
// - `rs1`:
//   * Register source index (`x0..x31`), except for `CSRRWI`/`CSRRSI`/`CSRRCI`
//     where `rs1` holds the 5-bit unsigned zero-extended immediate (`zimm`, `0..31`).
// - `raw`:
//   * Exact fetched instruction bits (`halfword` in bits [15:0] when `len == 2`,
//     full 32-bit `word` when `len == 4`), preserved even when `op == ILLEGAL`.
struct DecodedInst {
  RvOpcode op = RvOpcode::ILLEGAL;
  InstGroup group = InstGroup::RVI;
  IsaExt ext = IsaExt::I;
  uint8_t len = 4;
  RegIdx rd = 0;
  RegIdx rs1 = 0;
  RegIdx rs2 = 0;
  RegIdx rs3 = 0;  // Third FP source register for R4-type FMA (`word[31:27]`).
  uint8_t rm = 0;  // 3-bit FP rounding mode (`word[14:12]`).
  bool aq = false;
  bool rl = false;
  bool is_compressed = false;
  int64_t imm = 0;
  uint32_t raw = 0;
};

// Extracts `width` (`1..63`) unsigned bits starting at bit index `lsb`.
constexpr uint64_t BitSlice(uint64_t value, unsigned lsb, unsigned width) noexcept {
  return (value >> lsb) & ((uint64_t{1} << width) - 1ULL);
}

// Sign-extends the low `width_bits` (`1..64`) of `value` to `int64_t` using
// portable unsigned two's-complement arithmetic without signed-shift UB.
constexpr int64_t SignExtend(uint64_t value, unsigned width_bits) noexcept {
  const uint64_t mask = (width_bits >= 64U) ? ~uint64_t{0} : ((uint64_t{1} << width_bits) - 1ULL);
  const uint64_t masked = value & mask;
  const uint64_t sign_bit = uint64_t{1} << (width_bits - 1U);
  return static_cast<int64_t>((masked ^ sign_bit) - sign_bit);
}

// Returns the lowercase mnemonic for `group`.
constexpr std::string_view InstGroupName(InstGroup group) noexcept {
  switch (group) {
    case InstGroup::RVI:
      return "rvi";
    case InstGroup::RVM:
      return "rvm";
    case InstGroup::RVA:
      return "rva";
    case InstGroup::RVB:
      return "rvb";
    case InstGroup::RVF:
      return "rvf";
    case InstGroup::RVD:
      return "rvd";
    case InstGroup::ZICSR:
      return "zicsr";
    case InstGroup::PRIV:
      return "priv";
  }

  return "unknown";
}

}  // namespace prism
