#pragma once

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
    RVI = 0,
    RVM,
    RVA,
    ZICSR,
    PRIV,
};

// Canonical decoded RV64IMAC + Zicsr + Zifencei + Privileged opcode set.
// Compressed RV64C instructions expand directly into their canonical base opcode
// here with `DecodedInst::len == 2` and `DecodedInst::is_compressed == true`.
enum class RvOpcode : uint16_t {
    ILLEGAL = 0,

    LUI,  // RV64I upper immediates & jumps.
    AUIPC,
    JAL,
    JALR,

    BEQ,  // RV64I conditional branches.
    BNE,
    BLT,
    BGE,
    BLTU,
    BGEU,

    LB,  // RV64I loads & stores.
    LH,
    LW,
    LD,
    LBU,
    LHU,
    LWU,
    SB,
    SH,
    SW,
    SD,

    ADDI,  // RV64I 64-bit integer ALU (immediate & register).
    SLTI,
    SLTIU,
    XORI,
    ORI,
    ANDI,
    SLLI,
    SRLI,
    SRAI,
    ADD,
    SUB,
    SLL,
    SLT,
    SLTU,
    XOR,
    SRL,
    SRA,
    OR,
    AND,

    ADDIW,  // RV64I 32-bit `W` ALU (immediate & register).
    SLLIW,
    SRLIW,
    SRAIW,
    ADDW,
    SUBW,
    SLLW,
    SRLW,
    SRAW,

    FENCE,  // Memory ordering.
    FENCE_I,

    MUL,  // RV64M multiply/divide (64-bit & 32-bit `W`).
    MULH,
    MULHSU,
    MULHU,
    DIV,
    DIVU,
    REM,
    REMU,
    MULW,
    DIVW,
    DIVUW,
    REMW,
    REMUW,

    LR_W,  // RV64A atomic memory operations (32-bit `.W` & 64-bit `.D`).
    SC_W,
    AMOSWAP_W,
    AMOADD_W,
    AMOXOR_W,
    AMOAND_W,
    AMOOR_W,
    AMOMIN_W,
    AMOMAX_W,
    AMOMINU_W,
    AMOMAXU_W,
    LR_D,
    SC_D,
    AMOSWAP_D,
    AMOADD_D,
    AMOXOR_D,
    AMOAND_D,
    AMOOR_D,
    AMOMIN_D,
    AMOMAX_D,
    AMOMINU_D,
    AMOMAXU_D,

    CSRRW,  // Zicsr CSR read/modify/write instructions.
    CSRRS,
    CSRRC,
    CSRRWI,
    CSRRSI,
    CSRRCI,

    ECALL,  // Privileged / system instructions.
    EBREAK,
    MRET,
    SRET,
    WFI,
    SFENCE_VMA,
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
    RvOpcode op = RvOpcode::ILLEGAL;
    InstGroup group = InstGroup::RVI;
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
        case InstGroup::ZICSR:
            return "zicsr";
        case InstGroup::PRIV:
            return "priv";
    }

    return "unknown";
}

// Returns the lowercase RISC-V mnemonic for `op`.
constexpr std::string_view RvOpcodeName(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::ILLEGAL:
            return "illegal";
        case RvOpcode::LUI:
            return "lui";
        case RvOpcode::AUIPC:
            return "auipc";
        case RvOpcode::JAL:
            return "jal";
        case RvOpcode::JALR:
            return "jalr";
        case RvOpcode::BEQ:
            return "beq";
        case RvOpcode::BNE:
            return "bne";
        case RvOpcode::BLT:
            return "blt";
        case RvOpcode::BGE:
            return "bge";
        case RvOpcode::BLTU:
            return "bltu";
        case RvOpcode::BGEU:
            return "bgeu";
        case RvOpcode::LB:
            return "lb";
        case RvOpcode::LH:
            return "lh";
        case RvOpcode::LW:
            return "lw";
        case RvOpcode::LD:
            return "ld";
        case RvOpcode::LBU:
            return "lbu";
        case RvOpcode::LHU:
            return "lhu";
        case RvOpcode::LWU:
            return "lwu";
        case RvOpcode::SB:
            return "sb";
        case RvOpcode::SH:
            return "sh";
        case RvOpcode::SW:
            return "sw";
        case RvOpcode::SD:
            return "sd";
        case RvOpcode::ADDI:
            return "addi";
        case RvOpcode::SLTI:
            return "slti";
        case RvOpcode::SLTIU:
            return "sltiu";
        case RvOpcode::XORI:
            return "xori";
        case RvOpcode::ORI:
            return "ori";
        case RvOpcode::ANDI:
            return "andi";
        case RvOpcode::SLLI:
            return "slli";
        case RvOpcode::SRLI:
            return "srli";
        case RvOpcode::SRAI:
            return "srai";
        case RvOpcode::ADD:
            return "add";
        case RvOpcode::SUB:
            return "sub";
        case RvOpcode::SLL:
            return "sll";
        case RvOpcode::SLT:
            return "slt";
        case RvOpcode::SLTU:
            return "sltu";
        case RvOpcode::XOR:
            return "xor";
        case RvOpcode::SRL:
            return "srl";
        case RvOpcode::SRA:
            return "sra";
        case RvOpcode::OR:
            return "or";
        case RvOpcode::AND:
            return "and";
        case RvOpcode::ADDIW:
            return "addiw";
        case RvOpcode::SLLIW:
            return "slliw";
        case RvOpcode::SRLIW:
            return "srliw";
        case RvOpcode::SRAIW:
            return "sraiw";
        case RvOpcode::ADDW:
            return "addw";
        case RvOpcode::SUBW:
            return "subw";
        case RvOpcode::SLLW:
            return "sllw";
        case RvOpcode::SRLW:
            return "srlw";
        case RvOpcode::SRAW:
            return "sraw";
        case RvOpcode::FENCE:
            return "fence";
        case RvOpcode::FENCE_I:
            return "fence.i";
        case RvOpcode::MUL:
            return "mul";
        case RvOpcode::MULH:
            return "mulh";
        case RvOpcode::MULHSU:
            return "mulhsu";
        case RvOpcode::MULHU:
            return "mulhu";
        case RvOpcode::DIV:
            return "div";
        case RvOpcode::DIVU:
            return "divu";
        case RvOpcode::REM:
            return "rem";
        case RvOpcode::REMU:
            return "remu";
        case RvOpcode::MULW:
            return "mulw";
        case RvOpcode::DIVW:
            return "divw";
        case RvOpcode::DIVUW:
            return "divuw";
        case RvOpcode::REMW:
            return "remw";
        case RvOpcode::REMUW:
            return "remuw";
        case RvOpcode::LR_W:
            return "lr.w";
        case RvOpcode::SC_W:
            return "sc.w";
        case RvOpcode::AMOSWAP_W:
            return "amoswap.w";
        case RvOpcode::AMOADD_W:
            return "amoadd.w";
        case RvOpcode::AMOXOR_W:
            return "amoxor.w";
        case RvOpcode::AMOAND_W:
            return "amoand.w";
        case RvOpcode::AMOOR_W:
            return "amoor.w";
        case RvOpcode::AMOMIN_W:
            return "amomin.w";
        case RvOpcode::AMOMAX_W:
            return "amomax.w";
        case RvOpcode::AMOMINU_W:
            return "amominu.w";
        case RvOpcode::AMOMAXU_W:
            return "amomaxu.w";
        case RvOpcode::LR_D:
            return "lr.d";
        case RvOpcode::SC_D:
            return "sc.d";
        case RvOpcode::AMOSWAP_D:
            return "amoswap.d";
        case RvOpcode::AMOADD_D:
            return "amoadd.d";
        case RvOpcode::AMOXOR_D:
            return "amoxor.d";
        case RvOpcode::AMOAND_D:
            return "amoand.d";
        case RvOpcode::AMOOR_D:
            return "amoor.d";
        case RvOpcode::AMOMIN_D:
            return "amomin.d";
        case RvOpcode::AMOMAX_D:
            return "amomax.d";
        case RvOpcode::AMOMINU_D:
            return "amominu.d";
        case RvOpcode::AMOMAXU_D:
            return "amomaxu.d";
        case RvOpcode::CSRRW:
            return "csrrw";
        case RvOpcode::CSRRS:
            return "csrrs";
        case RvOpcode::CSRRC:
            return "csrrc";
        case RvOpcode::CSRRWI:
            return "csrrwi";
        case RvOpcode::CSRRSI:
            return "csrrsi";
        case RvOpcode::CSRRCI:
            return "csrrci";
        case RvOpcode::ECALL:
            return "ecall";
        case RvOpcode::EBREAK:
            return "ebreak";
        case RvOpcode::MRET:
            return "mret";
        case RvOpcode::SRET:
            return "sret";
        case RvOpcode::WFI:
            return "wfi";
        case RvOpcode::SFENCE_VMA:
            return "sfence.vma";
    }

    return "unknown";
}

}  // namespace prism
