// =============================================================================
// frontend/decoded_inst.hpp — Canonical Decoded RISC-V Instruction Metadata
// =============================================================================
//
// Defines the frontend's canonical decoded instruction representation shared
// between `RvcDecoder`, `DecodeTable`, and the per-extension IR translators:
//   - `InstGroup`: coarse translator dispatch group (`Rvi`, `Rvm`, `Rva`,
//     `Zicsr`, `Priv`) decoupled from `IsaExt` gating.
//   - `RvOpcode`: canonical RV64IMAC + Zicsr + Zifencei + Privileged opcodes.
//   - `DecodedInst`: decoded operands, byte length (`2` vs `4`), compression
//     flag, atomic ordering bits (`aq`/`rl`), raw bits for trap `mtval`/`stval`,
//     and required `IsaExt` for `IsaConfig` gating.
// =============================================================================

#pragma once

#include <cstdint>
#include <string_view>

#include "core/isa_config.hpp"
#include "core/types.hpp"

namespace prism {

// Coarse translator dispatch group corresponding to `trans_{rvi,rvm,rva,zicsr,priv}`.
// Kept distinct from `IsaExt` so privileged instructions (`Ecall`, `Ebreak`,
// `Mret`, `Sret`, `Wfi`, `SfenceVma`, `FenceI`) route uniformly to `translate_priv`
// while preserving per-instruction `IsaExt` gating (`I` vs `Zifencei`).
enum class InstGroup : uint8_t {
    Rvi = 0,
    Rvm,
    Rva,
    Zicsr,
    Priv,
};

// Canonical decoded RV64IMAC + Zicsr + Zifencei + Privileged opcode set.
// Compressed RV64C instructions expand directly into their canonical base opcode
// here with `DecodedInst::len == 2` and `DecodedInst::is_compressed == true`.
enum class RvOpcode : uint16_t {
    Illegal = 0,

    // RV64I upper immediates & jumps.
    Lui,
    Auipc,
    Jal,
    Jalr,

    // RV64I conditional branches.
    Beq,
    Bne,
    Blt,
    Bge,
    Bltu,
    Bgeu,

    // RV64I loads & stores.
    Lb,
    Lh,
    Lw,
    Ld,
    Lbu,
    Lhu,
    Lwu,
    Sb,
    Sh,
    Sw,
    Sd,

    // RV64I 64-bit integer ALU (immediate & register).
    Addi,
    Slti,
    Sltiu,
    Xori,
    Ori,
    Andi,
    Slli,
    Srli,
    Srai,
    Add,
    Sub,
    Sll,
    Slt,
    Sltu,
    Xor,
    Srl,
    Sra,
    Or,
    And,

    // RV64I 32-bit `W` ALU (immediate & register).
    Addiw,
    Slliw,
    Srliw,
    Sraiw,
    Addw,
    Subw,
    Sllw,
    Srlw,
    Sraw,

    // Memory ordering.
    Fence,
    FenceI,

    // RV64M multiply/divide (64-bit & 32-bit `W`).
    Mul,
    Mulh,
    Mulhsu,
    Mulhu,
    Div,
    Divu,
    Rem,
    Remu,
    Mulw,
    Divw,
    Divuw,
    Remw,
    Remuw,

    // RV64A atomic memory operations (32-bit `.W` & 64-bit `.D`).
    LrW,
    ScW,
    AmoswapW,
    AmoaddW,
    AmoxorW,
    AmoandW,
    AmoorW,
    AmominW,
    AmomaxW,
    AmominuW,
    AmomaxuW,
    LrD,
    ScD,
    AmoswapD,
    AmoaddD,
    AmoxorD,
    AmoandD,
    AmoorD,
    AmominD,
    AmomaxD,
    AmominuD,
    AmomaxuD,

    // Zicsr CSR read/modify/write instructions.
    Csrrw,
    Csrrs,
    Csrrc,
    Csrrwi,
    Csrrsi,
    Csrrci,

    // Privileged / system instructions.
    Ecall,
    Ebreak,
    Mret,
    Sret,
    Wfi,
    SfenceVma,
};

// Canonical decoded RISC-V instruction produced by `decode_rvc`, `decode_rv32`,
// and `decode_instruction`.
//
// FIELD CONVENTIONS:
// - `imm`:
//   * U-type (`Lui`, `Auipc`): sign-extended 64-bit shifted upper immediate (`imm[31:12] << 12`).
//   * J-type / B-type: sign-extended byte PC offset (LSB always 0).
//   * I-type / S-type: sign-extended 12-bit offset/immediate.
//   * Shifts (`Slli`..`Sraiw`): unsigned 6-bit (`0..63`) or 5-bit (`0..31`) shift amount.
//   * Zicsr: unsigned 12-bit CSR address (`0x000..0xFFF`, never sign-extended).
//   * `Fence`: 12-bit `{fm, pred, succ}` field (`word[31:20]`).
// - `rs1`:
//   * Register source index (`x0..x31`), except for `Csrrwi`/`Csrrsi`/`Csrrci`
//     where `rs1` holds the 5-bit unsigned zero-extended immediate (`zimm`, `0..31`).
// - `raw`:
//   * Exact fetched instruction bits (`halfword` in bits [15:0] when `len == 2`,
//     full 32-bit `word` when `len == 4`), preserved even when `op == Illegal`.
struct DecodedInst {
    RvOpcode op = RvOpcode::Illegal;
    InstGroup group = InstGroup::Rvi;
    IsaExt ext = IsaExt::I;
    uint8_t len = 4;
    RegIdx rd = 0;
    RegIdx rs1 = 0;
    RegIdx rs2 = 0;
    bool aq = false;
    bool rl = false;
    bool is_compressed = false;
    int64_t imm = 0;
    uint32_t raw = 0;
};

// Extracts `width` (`1..63`) unsigned bits starting at bit index `lsb`.
constexpr uint64_t bit_slice(uint64_t value, unsigned lsb, unsigned width) noexcept {
    return (value >> lsb) & ((uint64_t{1} << width) - 1ULL);
}

// Sign-extends the low `width_bits` (`1..64`) of `value` to `int64_t` using
// portable unsigned two's-complement arithmetic without signed-shift UB.
constexpr int64_t sign_extend(uint64_t value, unsigned width_bits) noexcept {
    const uint64_t mask = (width_bits >= 64U) ? ~uint64_t{0} : ((uint64_t{1} << width_bits) - 1ULL);
    const uint64_t masked = value & mask;
    const uint64_t sign_bit = uint64_t{1} << (width_bits - 1U);
    return static_cast<int64_t>((masked ^ sign_bit) - sign_bit);
}

// Returns the lowercase mnemonic for `group`.
constexpr std::string_view inst_group_name(InstGroup group) noexcept {
    switch (group) {
        case InstGroup::Rvi:
            return "rvi";
        case InstGroup::Rvm:
            return "rvm";
        case InstGroup::Rva:
            return "rva";
        case InstGroup::Zicsr:
            return "zicsr";
        case InstGroup::Priv:
            return "priv";
    }

    return "unknown";
}

// Returns the lowercase RISC-V mnemonic for `op`.
constexpr std::string_view rv_opcode_name(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::Illegal:
            return "illegal";
        case RvOpcode::Lui:
            return "lui";
        case RvOpcode::Auipc:
            return "auipc";
        case RvOpcode::Jal:
            return "jal";
        case RvOpcode::Jalr:
            return "jalr";
        case RvOpcode::Beq:
            return "beq";
        case RvOpcode::Bne:
            return "bne";
        case RvOpcode::Blt:
            return "blt";
        case RvOpcode::Bge:
            return "bge";
        case RvOpcode::Bltu:
            return "bltu";
        case RvOpcode::Bgeu:
            return "bgeu";
        case RvOpcode::Lb:
            return "lb";
        case RvOpcode::Lh:
            return "lh";
        case RvOpcode::Lw:
            return "lw";
        case RvOpcode::Ld:
            return "ld";
        case RvOpcode::Lbu:
            return "lbu";
        case RvOpcode::Lhu:
            return "lhu";
        case RvOpcode::Lwu:
            return "lwu";
        case RvOpcode::Sb:
            return "sb";
        case RvOpcode::Sh:
            return "sh";
        case RvOpcode::Sw:
            return "sw";
        case RvOpcode::Sd:
            return "sd";
        case RvOpcode::Addi:
            return "addi";
        case RvOpcode::Slti:
            return "slti";
        case RvOpcode::Sltiu:
            return "sltiu";
        case RvOpcode::Xori:
            return "xori";
        case RvOpcode::Ori:
            return "ori";
        case RvOpcode::Andi:
            return "andi";
        case RvOpcode::Slli:
            return "slli";
        case RvOpcode::Srli:
            return "srli";
        case RvOpcode::Srai:
            return "srai";
        case RvOpcode::Add:
            return "add";
        case RvOpcode::Sub:
            return "sub";
        case RvOpcode::Sll:
            return "sll";
        case RvOpcode::Slt:
            return "slt";
        case RvOpcode::Sltu:
            return "sltu";
        case RvOpcode::Xor:
            return "xor";
        case RvOpcode::Srl:
            return "srl";
        case RvOpcode::Sra:
            return "sra";
        case RvOpcode::Or:
            return "or";
        case RvOpcode::And:
            return "and";
        case RvOpcode::Addiw:
            return "addiw";
        case RvOpcode::Slliw:
            return "slliw";
        case RvOpcode::Srliw:
            return "srliw";
        case RvOpcode::Sraiw:
            return "sraiw";
        case RvOpcode::Addw:
            return "addw";
        case RvOpcode::Subw:
            return "subw";
        case RvOpcode::Sllw:
            return "sllw";
        case RvOpcode::Srlw:
            return "srlw";
        case RvOpcode::Sraw:
            return "sraw";
        case RvOpcode::Fence:
            return "fence";
        case RvOpcode::FenceI:
            return "fence.i";
        case RvOpcode::Mul:
            return "mul";
        case RvOpcode::Mulh:
            return "mulh";
        case RvOpcode::Mulhsu:
            return "mulhsu";
        case RvOpcode::Mulhu:
            return "mulhu";
        case RvOpcode::Div:
            return "div";
        case RvOpcode::Divu:
            return "divu";
        case RvOpcode::Rem:
            return "rem";
        case RvOpcode::Remu:
            return "remu";
        case RvOpcode::Mulw:
            return "mulw";
        case RvOpcode::Divw:
            return "divw";
        case RvOpcode::Divuw:
            return "divuw";
        case RvOpcode::Remw:
            return "remw";
        case RvOpcode::Remuw:
            return "remuw";
        case RvOpcode::LrW:
            return "lr.w";
        case RvOpcode::ScW:
            return "sc.w";
        case RvOpcode::AmoswapW:
            return "amoswap.w";
        case RvOpcode::AmoaddW:
            return "amoadd.w";
        case RvOpcode::AmoxorW:
            return "amoxor.w";
        case RvOpcode::AmoandW:
            return "amoand.w";
        case RvOpcode::AmoorW:
            return "amoor.w";
        case RvOpcode::AmominW:
            return "amomin.w";
        case RvOpcode::AmomaxW:
            return "amomax.w";
        case RvOpcode::AmominuW:
            return "amominu.w";
        case RvOpcode::AmomaxuW:
            return "amomaxu.w";
        case RvOpcode::LrD:
            return "lr.d";
        case RvOpcode::ScD:
            return "sc.d";
        case RvOpcode::AmoswapD:
            return "amoswap.d";
        case RvOpcode::AmoaddD:
            return "amoadd.d";
        case RvOpcode::AmoxorD:
            return "amoxor.d";
        case RvOpcode::AmoandD:
            return "amoand.d";
        case RvOpcode::AmoorD:
            return "amoor.d";
        case RvOpcode::AmominD:
            return "amomin.d";
        case RvOpcode::AmomaxD:
            return "amomax.d";
        case RvOpcode::AmominuD:
            return "amominu.d";
        case RvOpcode::AmomaxuD:
            return "amomaxu.d";
        case RvOpcode::Csrrw:
            return "csrrw";
        case RvOpcode::Csrrs:
            return "csrrs";
        case RvOpcode::Csrrc:
            return "csrrc";
        case RvOpcode::Csrrwi:
            return "csrrwi";
        case RvOpcode::Csrrsi:
            return "csrrsi";
        case RvOpcode::Csrrci:
            return "csrrci";
        case RvOpcode::Ecall:
            return "ecall";
        case RvOpcode::Ebreak:
            return "ebreak";
        case RvOpcode::Mret:
            return "mret";
        case RvOpcode::Sret:
            return "sret";
        case RvOpcode::Wfi:
            return "wfi";
        case RvOpcode::SfenceVma:
            return "sfence.vma";
    }

    return "unknown";
}

}  // namespace prism
