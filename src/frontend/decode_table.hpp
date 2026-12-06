#pragma once

// =============================================================================
// frontend/decode_table.hpp — Declarative 32-Bit RISC-V Decode Tables
// =============================================================================
//
// Organizes RV64 32-bit instruction decoding as declarative `constexpr`
// `(mask, match)` lookup tables partitioned cleanly by extension:
//   - `kRviTable`   (RV64I base integer, loads/stores, branches, jumps, FENCE)
//   - `kRvmTable`   (RV64M multiply/divide, 64-bit & W-variants)
//   - `kRvaTable`   (RV64A LR/SC/AMO, `.W` & `.D`, enforcing `rs2 == 0` on LR)
//   - `kZicsrTable` (Zicsr CSRRW/S/C + immediate variants)
//   - `kPrivTable`  (Zifencei `FENCE.I` + `ECALL`/`EBREAK`/`MRET`/`SRET`/`WFI`/`SFENCE.VMA`)
//
// Adding Phase 2+ extensions (`F`/`D`, `Zbb`, `V`) only requires appending a new
// `constexpr` table without modifying existing extension tables or decoder loops.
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
    I_SHAMT6,  // rd, rs1, unsigned shamt[5:0] (RV64I shifts)
    I_SHAMT5,  // rd, rs1, unsigned shamt[4:0] (RV64I `W` shifts)
    S,         // rs1, rs2, sign-extended imm[11:0]
    B,         // rs1, rs2, sign-extended byte offset imm[12:1|0]
    U,         // rd, sign-extended shifted imm[31:12] << 12
    J,         // rd, sign-extended byte offset imm[20:1|0]
    AMO,       // rd, rs1, rs2, aq, rl
    CSR,       // rd, rs1 (or 5-bit zimm), unsigned 12-bit CSR addr in imm
    FENCE,     // unsigned 12-bit `{fm, pred, succ}` in imm
    RS1_RS2,   // rs1, rs2 (`SFENCE.VMA`, where `rd == 0` is enforced by mask)
    NONE,      // no register or immediate operands (ECALL, EBREAK, MRET, SRET, WFI, FENCE.I)
};

// Single declarative entry in a per-extension 32-bit decode table.
struct DecodeEntry {
    uint32_t mask;
    uint32_t match;
    RvOpcode op;
    InstGroup group;
    IsaExt ext;
    InstFormat format;
};

// -----------------------------------------------------------------------------
// RV64I Base Integer Instruction Table
// -----------------------------------------------------------------------------
inline constexpr std::array<DecodeEntry, 50> kRviTable = {{
    // Upper immediates & unconditional jumps
    {0x0000007FU, 0x00000037U, RvOpcode::LUI, InstGroup::RVI, IsaExt::I, InstFormat::U},
    {0x0000007FU, 0x00000017U, RvOpcode::AUIPC, InstGroup::RVI, IsaExt::I, InstFormat::U},
    {0x0000007FU, 0x0000006FU, RvOpcode::JAL, InstGroup::RVI, IsaExt::I, InstFormat::J},
    {0x0000707FU, 0x00000067U, RvOpcode::JALR, InstGroup::RVI, IsaExt::I, InstFormat::I},

    // Conditional branches (B-type)
    {0x0000707FU, 0x00000063U, RvOpcode::BEQ, InstGroup::RVI, IsaExt::I, InstFormat::B},
    {0x0000707FU, 0x00001063U, RvOpcode::BNE, InstGroup::RVI, IsaExt::I, InstFormat::B},
    {0x0000707FU, 0x00004063U, RvOpcode::BLT, InstGroup::RVI, IsaExt::I, InstFormat::B},
    {0x0000707FU, 0x00005063U, RvOpcode::BGE, InstGroup::RVI, IsaExt::I, InstFormat::B},
    {0x0000707FU, 0x00006063U, RvOpcode::BLTU, InstGroup::RVI, IsaExt::I, InstFormat::B},
    {0x0000707FU, 0x00007063U, RvOpcode::BGEU, InstGroup::RVI, IsaExt::I, InstFormat::B},

    // Loads (I-type)
    {0x0000707FU, 0x00000003U, RvOpcode::LB, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00001003U, RvOpcode::LH, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00002003U, RvOpcode::LW, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00003003U, RvOpcode::LD, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00004003U, RvOpcode::LBU, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00005003U, RvOpcode::LHU, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00006003U, RvOpcode::LWU, InstGroup::RVI, IsaExt::I, InstFormat::I},

    // Stores (S-type)
    {0x0000707FU, 0x00000023U, RvOpcode::SB, InstGroup::RVI, IsaExt::I, InstFormat::S},
    {0x0000707FU, 0x00001023U, RvOpcode::SH, InstGroup::RVI, IsaExt::I, InstFormat::S},
    {0x0000707FU, 0x00002023U, RvOpcode::SW, InstGroup::RVI, IsaExt::I, InstFormat::S},
    {0x0000707FU, 0x00003023U, RvOpcode::SD, InstGroup::RVI, IsaExt::I, InstFormat::S},

    // 64-bit integer ALU immediate (OP-IMM: 6-bit shamt in [25:20], funct6 in [31:26])
    {0x0000707FU, 0x00000013U, RvOpcode::ADDI, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00002013U, RvOpcode::SLTI, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00003013U, RvOpcode::SLTIU, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00004013U, RvOpcode::XORI, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00006013U, RvOpcode::ORI, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00007013U, RvOpcode::ANDI, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0xFC00707FU, 0x00001013U, RvOpcode::SLLI, InstGroup::RVI, IsaExt::I, InstFormat::I_SHAMT6},
    {0xFC00707FU, 0x00005013U, RvOpcode::SRLI, InstGroup::RVI, IsaExt::I, InstFormat::I_SHAMT6},
    {0xFC00707FU, 0x40005013U, RvOpcode::SRAI, InstGroup::RVI, IsaExt::I, InstFormat::I_SHAMT6},

    // 64-bit integer ALU register (OP)
    {0xFE00707FU, 0x00000033U, RvOpcode::ADD, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x40000033U, RvOpcode::SUB, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00001033U, RvOpcode::SLL, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00002033U, RvOpcode::SLT, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00003033U, RvOpcode::SLTU, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00004033U, RvOpcode::XOR, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00005033U, RvOpcode::SRL, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x40005033U, RvOpcode::SRA, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00006033U, RvOpcode::OR, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00007033U, RvOpcode::AND, InstGroup::RVI, IsaExt::I, InstFormat::R},

    // 32-bit `W` ALU immediate (OP-IMM-32: bit 25 must be 0 on shifts -> full funct7 mask)
    {0x0000707FU, 0x0000001BU, RvOpcode::ADDIW, InstGroup::RVI, IsaExt::I, InstFormat::I},
    {0xFE00707FU, 0x0000101BU, RvOpcode::SLLIW, InstGroup::RVI, IsaExt::I, InstFormat::I_SHAMT5},
    {0xFE00707FU, 0x0000501BU, RvOpcode::SRLIW, InstGroup::RVI, IsaExt::I, InstFormat::I_SHAMT5},
    {0xFE00707FU, 0x4000501BU, RvOpcode::SRAIW, InstGroup::RVI, IsaExt::I, InstFormat::I_SHAMT5},

    // 32-bit `W` ALU register (OP-32)
    {0xFE00707FU, 0x0000003BU, RvOpcode::ADDW, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x4000003BU, RvOpcode::SUBW, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x0000103BU, RvOpcode::SLLW, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x0000503BU, RvOpcode::SRLW, InstGroup::RVI, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x4000503BU, RvOpcode::SRAW, InstGroup::RVI, IsaExt::I, InstFormat::R},

    // Memory ordering (accepts standard FENCE, FENCE.TSO, PAUSE, and forward-compatible hints)
    {0x0000707FU, 0x0000000FU, RvOpcode::FENCE, InstGroup::RVI, IsaExt::I, InstFormat::FENCE},
}};

// -----------------------------------------------------------------------------
// RV64M Integer Multiplication and Division Extension Table
// -----------------------------------------------------------------------------
inline constexpr std::array<DecodeEntry, 13> kRvmTable = {{
    {0xFE00707FU, 0x02000033U, RvOpcode::MUL, InstGroup::RVM, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02001033U, RvOpcode::MULH, InstGroup::RVM, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02002033U, RvOpcode::MULHSU, InstGroup::RVM, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02003033U, RvOpcode::MULHU, InstGroup::RVM, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02004033U, RvOpcode::DIV, InstGroup::RVM, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02005033U, RvOpcode::DIVU, InstGroup::RVM, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02006033U, RvOpcode::REM, InstGroup::RVM, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02007033U, RvOpcode::REMU, InstGroup::RVM, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x0200003BU, RvOpcode::MULW, InstGroup::RVM, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x0200403BU, RvOpcode::DIVW, InstGroup::RVM, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x0200503BU, RvOpcode::DIVUW, InstGroup::RVM, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x0200603BU, RvOpcode::REMW, InstGroup::RVM, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x0200703BU, RvOpcode::REMUW, InstGroup::RVM, IsaExt::M, InstFormat::R},
}};

// -----------------------------------------------------------------------------
// RV64A Atomic Memory Operations Extension Table (`aq`/`rl` ignored in mask)
// -----------------------------------------------------------------------------
inline constexpr std::array<DecodeEntry, 22> kRvaTable = {{
    // LR.W / LR.D MUST enforce `rs2 == 0` (bits [24:20] in mask `0xF9F0707F`).
    {0xF9F0707FU, 0x1000202FU, RvOpcode::LR_W, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF9F0707FU, 0x1000302FU, RvOpcode::LR_D, InstGroup::RVA, IsaExt::A, InstFormat::AMO},

    // SC and AMO 32-bit `.W` operations.
    {0xF800707FU, 0x1800202FU, RvOpcode::SC_W, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0x0800202FU, RvOpcode::AMOSWAP_W, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0x0000202FU, RvOpcode::AMOADD_W, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0x2000202FU, RvOpcode::AMOXOR_W, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0x6000202FU, RvOpcode::AMOAND_W, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0x4000202FU, RvOpcode::AMOOR_W, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0x8000202FU, RvOpcode::AMOMIN_W, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0xA000202FU, RvOpcode::AMOMAX_W, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0xC000202FU, RvOpcode::AMOMINU_W, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0xE000202FU, RvOpcode::AMOMAXU_W, InstGroup::RVA, IsaExt::A, InstFormat::AMO},

    // SC and AMO 64-bit `.D` operations.
    {0xF800707FU, 0x1800302FU, RvOpcode::SC_D, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0x0800302FU, RvOpcode::AMOSWAP_D, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0x0000302FU, RvOpcode::AMOADD_D, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0x2000302FU, RvOpcode::AMOXOR_D, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0x6000302FU, RvOpcode::AMOAND_D, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0x4000302FU, RvOpcode::AMOOR_D, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0x8000302FU, RvOpcode::AMOMIN_D, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0xA000302FU, RvOpcode::AMOMAX_D, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0xC000302FU, RvOpcode::AMOMINU_D, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
    {0xF800707FU, 0xE000302FU, RvOpcode::AMOMAXU_D, InstGroup::RVA, IsaExt::A, InstFormat::AMO},
}};

// -----------------------------------------------------------------------------
// Zicsr Control and Status Register Instructions Table
// -----------------------------------------------------------------------------
inline constexpr std::array<DecodeEntry, 6> kZicsrTable = {{
    {0x0000707FU, 0x00001073U, RvOpcode::CSRRW, InstGroup::ZICSR, IsaExt::ZICSR, InstFormat::CSR},
    {0x0000707FU, 0x00002073U, RvOpcode::CSRRS, InstGroup::ZICSR, IsaExt::ZICSR, InstFormat::CSR},
    {0x0000707FU, 0x00003073U, RvOpcode::CSRRC, InstGroup::ZICSR, IsaExt::ZICSR, InstFormat::CSR},
    {0x0000707FU, 0x00005073U, RvOpcode::CSRRWI, InstGroup::ZICSR, IsaExt::ZICSR, InstFormat::CSR},
    {0x0000707FU, 0x00006073U, RvOpcode::CSRRSI, InstGroup::ZICSR, IsaExt::ZICSR, InstFormat::CSR},
    {0x0000707FU, 0x00007073U, RvOpcode::CSRRCI, InstGroup::ZICSR, IsaExt::ZICSR, InstFormat::CSR},
}};

// -----------------------------------------------------------------------------
// Zifencei and Privileged / System Instructions Table
// -----------------------------------------------------------------------------
inline constexpr std::array<DecodeEntry, 7> kPrivTable = {{
    {0x0000707FU, 0x0000100FU, RvOpcode::FENCE_I, InstGroup::PRIV, IsaExt::ZIFENCEI,
     InstFormat::NONE},
    {0xFFFFFFFFU, 0x00000073U, RvOpcode::ECALL, InstGroup::PRIV, IsaExt::I, InstFormat::NONE},
    {0xFFFFFFFFU, 0x00100073U, RvOpcode::EBREAK, InstGroup::PRIV, IsaExt::I, InstFormat::NONE},
    {0xFFFFFFFFU, 0x10200073U, RvOpcode::SRET, InstGroup::PRIV, IsaExt::I, InstFormat::NONE},
    {0xFFFFFFFFU, 0x30200073U, RvOpcode::MRET, InstGroup::PRIV, IsaExt::I, InstFormat::NONE},
    {0xFFFFFFFFU, 0x10500073U, RvOpcode::WFI, InstGroup::PRIV, IsaExt::I, InstFormat::NONE},
    {0xFE007FFFU, 0x12000073U, RvOpcode::SFENCE_VMA, InstGroup::PRIV, IsaExt::I,
     InstFormat::RS1_RS2},
}};

// Decodes a 32-bit uncompressed RISC-V instruction (`(word & 0x3) == 0x3`)
// without applying `IsaConfig` extension gating. Unrecognized words return
// `RvOpcode::Illegal` with `len = 4` and `raw = word`.
DecodedInst DecodeRv32(uint32_t word) noexcept;

// Top-level RISC-V instruction decoder:
//   - If `(raw_bytes & 0x3) != 0x3`: checks `isa.has(IsaExt::C)` and invokes
//     `decode_rvc(raw_bytes & 0xFFFF)`, preserving `len = 2` and 16-bit `raw`.
//   - Otherwise invokes `decode_rv32(raw_bytes)` with `len = 4`.
//   - Enforces `isa.has(inst.ext)`, returning `RvOpcode::Illegal` with `len` and
//     `raw` preserved if the required extension is disabled.
DecodedInst DecodeInstruction(uint32_t raw_bytes, const IsaConfig& isa) noexcept;

}  // namespace prism
