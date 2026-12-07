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
  R_RM,      // rd, rs1, rs2, 3-bit rounding mode `rm` (`word[14:12]`)
  R4,        // rd, rs1, rs2, rs3 (`word[31:27]`), 3-bit `rm` (`word[14:12]`)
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
inline constexpr std::array<DecodeEntry, 52> kRviTable = {{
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

    // Zicond conditional-zero integer ops (`OP` 0x33, `funct7 = 0x07`, `funct3 = 5/7`).
    {0xFE00707FU, 0x0E005033U, RvOpcode::CZERO_EQZ, InstGroup::RVI, IsaExt::ZICOND, InstFormat::R},
    {0xFE00707FU, 0x0E007033U, RvOpcode::CZERO_NEZ, InstGroup::RVI, IsaExt::ZICOND, InstFormat::R},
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
// RV64F Single-Precision Floating-Point Extension Table (30 instructions)
// -----------------------------------------------------------------------------
// Fixed `rs2` fields (`FSQRT.S`, `FCVT.*`, `FMV.*`, `FCLASS.S`) and fixed
// `funct3` selectors (`FSGNJ*`, `FMIN`/`FMAX`, `FEQ`/`FLT`/`FLE`) are masked
// directly here so reserved encodings decode cleanly as `RvOpcode::ILLEGAL`.
inline constexpr std::array<DecodeEntry, 30> kRvfTable = {{
    // Single-precision loads & stores (`LOAD-FP` 0x07, `STORE-FP` 0x27).
    {0x0000707FU, 0x00002007U, RvOpcode::FLW, InstGroup::RVF, IsaExt::F, InstFormat::I},
    {0x0000707FU, 0x00002027U, RvOpcode::FSW, InstGroup::RVF, IsaExt::F, InstFormat::S},

    // R4-type single-precision fused multiply-add (`fmt = 0b00` in bits [26:25]).
    {0x0600007FU, 0x00000043U, RvOpcode::FMADD_S, InstGroup::RVF, IsaExt::F, InstFormat::R4},
    {0x0600007FU, 0x00000047U, RvOpcode::FMSUB_S, InstGroup::RVF, IsaExt::F, InstFormat::R4},
    {0x0600007FU, 0x0000004BU, RvOpcode::FNMSUB_S, InstGroup::RVF, IsaExt::F, InstFormat::R4},
    {0x0600007FU, 0x0000004FU, RvOpcode::FNMADD_S, InstGroup::RVF, IsaExt::F, InstFormat::R4},

    // Arithmetic & square root (`OP-FP` 0x53; `rm` in bits [14:12]).
    {0xFE00007FU, 0x00000053U, RvOpcode::FADD_S, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},
    {0xFE00007FU, 0x08000053U, RvOpcode::FSUB_S, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},
    {0xFE00007FU, 0x10000053U, RvOpcode::FMUL_S, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},
    {0xFE00007FU, 0x18000053U, RvOpcode::FDIV_S, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},
    {0xFFF0007FU, 0x58000053U, RvOpcode::FSQRT_S, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},

    // Sign injection (`funct7 = 0x10`) & min/max (`funct7 = 0x14`).
    {0xFE00707FU, 0x20000053U, RvOpcode::FSGNJ_S, InstGroup::RVF, IsaExt::F, InstFormat::R},
    {0xFE00707FU, 0x20001053U, RvOpcode::FSGNJN_S, InstGroup::RVF, IsaExt::F, InstFormat::R},
    {0xFE00707FU, 0x20002053U, RvOpcode::FSGNJX_S, InstGroup::RVF, IsaExt::F, InstFormat::R},
    {0xFE00707FU, 0x28000053U, RvOpcode::FMIN_S, InstGroup::RVF, IsaExt::F, InstFormat::R},
    {0xFE00707FU, 0x28001053U, RvOpcode::FMAX_S, InstGroup::RVF, IsaExt::F, InstFormat::R},

    // Float -> integer conversions (`funct7 = 0x60`, fixed `rs2 = 0..3`).
    {0xFFF0007FU, 0xC0000053U, RvOpcode::FCVT_W_S, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},
    {0xFFF0007FU, 0xC0100053U, RvOpcode::FCVT_WU_S, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},
    {0xFFF0007FU, 0xC0200053U, RvOpcode::FCVT_L_S, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},
    {0xFFF0007FU, 0xC0300053U, RvOpcode::FCVT_LU_S, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},

    // Bit-move to integer (`FMV.X.W`) & classify (`FCLASS.S`, `funct7 = 0x70`, `rs2 = 0`).
    {0xFFF0707FU, 0xE0000053U, RvOpcode::FMV_X_W, InstGroup::RVF, IsaExt::F, InstFormat::R},
    {0xFFF0707FU, 0xE0001053U, RvOpcode::FCLASS_S, InstGroup::RVF, IsaExt::F, InstFormat::R},

    // Comparisons (`funct7 = 0x50`, `funct3 = 2/1/0`).
    {0xFE00707FU, 0xA0002053U, RvOpcode::FEQ_S, InstGroup::RVF, IsaExt::F, InstFormat::R},
    {0xFE00707FU, 0xA0001053U, RvOpcode::FLT_S, InstGroup::RVF, IsaExt::F, InstFormat::R},
    {0xFE00707FU, 0xA0000053U, RvOpcode::FLE_S, InstGroup::RVF, IsaExt::F, InstFormat::R},

    // Integer -> float conversions (`funct7 = 0x68`, fixed `rs2 = 0..3`).
    {0xFFF0007FU, 0xD0000053U, RvOpcode::FCVT_S_W, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},
    {0xFFF0007FU, 0xD0100053U, RvOpcode::FCVT_S_WU, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},
    {0xFFF0007FU, 0xD0200053U, RvOpcode::FCVT_S_L, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},
    {0xFFF0007FU, 0xD0300053U, RvOpcode::FCVT_S_LU, InstGroup::RVF, IsaExt::F, InstFormat::R_RM},

    // Bit-move from integer (`FMV.W.X`, `funct7 = 0x78`, `rs2 = 0`, `funct3 = 0`).
    {0xFFF0707FU, 0xF0000053U, RvOpcode::FMV_W_X, InstGroup::RVF, IsaExt::F, InstFormat::R},
}};

// -----------------------------------------------------------------------------
// RV64D Double-Precision Floating-Point Extension Table (32 instructions)
// -----------------------------------------------------------------------------
inline constexpr std::array<DecodeEntry, 32> kRvdTable = {{
    // Double-precision loads & stores (`LOAD-FP` 0x07, `STORE-FP` 0x27, `funct3 = 3`).
    {0x0000707FU, 0x00003007U, RvOpcode::FLD, InstGroup::RVD, IsaExt::D, InstFormat::I},
    {0x0000707FU, 0x00003027U, RvOpcode::FSD, InstGroup::RVD, IsaExt::D, InstFormat::S},

    // R4-type double-precision fused multiply-add (`fmt = 0b01` in bits [26:25]).
    {0x0600007FU, 0x02000043U, RvOpcode::FMADD_D, InstGroup::RVD, IsaExt::D, InstFormat::R4},
    {0x0600007FU, 0x02000047U, RvOpcode::FMSUB_D, InstGroup::RVD, IsaExt::D, InstFormat::R4},
    {0x0600007FU, 0x0200004BU, RvOpcode::FNMSUB_D, InstGroup::RVD, IsaExt::D, InstFormat::R4},
    {0x0600007FU, 0x0200004FU, RvOpcode::FNMADD_D, InstGroup::RVD, IsaExt::D, InstFormat::R4},

    // Arithmetic & square root (`OP-FP` 0x53; `fmt = 0b01`).
    {0xFE00007FU, 0x02000053U, RvOpcode::FADD_D, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},
    {0xFE00007FU, 0x0A000053U, RvOpcode::FSUB_D, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},
    {0xFE00007FU, 0x12000053U, RvOpcode::FMUL_D, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},
    {0xFE00007FU, 0x1A000053U, RvOpcode::FDIV_D, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},
    {0xFFF0007FU, 0x5A000053U, RvOpcode::FSQRT_D, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},

    // Sign injection (`funct7 = 0x11`) & min/max (`funct7 = 0x15`).
    {0xFE00707FU, 0x22000053U, RvOpcode::FSGNJ_D, InstGroup::RVD, IsaExt::D, InstFormat::R},
    {0xFE00707FU, 0x22001053U, RvOpcode::FSGNJN_D, InstGroup::RVD, IsaExt::D, InstFormat::R},
    {0xFE00707FU, 0x22002053U, RvOpcode::FSGNJX_D, InstGroup::RVD, IsaExt::D, InstFormat::R},
    {0xFE00707FU, 0x2A000053U, RvOpcode::FMIN_D, InstGroup::RVD, IsaExt::D, InstFormat::R},
    {0xFE00707FU, 0x2A001053U, RvOpcode::FMAX_D, InstGroup::RVD, IsaExt::D, InstFormat::R},

    // Single <-> Double conversions (`FCVT.S.D` `rs2=1`, `FCVT.D.S` `rs2=0`).
    {0xFFF0007FU, 0x40100053U, RvOpcode::FCVT_S_D, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},
    {0xFFF0007FU, 0x42000053U, RvOpcode::FCVT_D_S, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},

    // Double -> integer conversions (`funct7 = 0x61`, fixed `rs2 = 0..3`).
    {0xFFF0007FU, 0xC2000053U, RvOpcode::FCVT_W_D, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},
    {0xFFF0007FU, 0xC2100053U, RvOpcode::FCVT_WU_D, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},
    {0xFFF0007FU, 0xC2200053U, RvOpcode::FCVT_L_D, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},
    {0xFFF0007FU, 0xC2300053U, RvOpcode::FCVT_LU_D, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},

    // Bit-move to integer (`FMV.X.D`) & classify (`FCLASS.D`, `funct7 = 0x71`, `rs2 = 0`).
    {0xFFF0707FU, 0xE2000053U, RvOpcode::FMV_X_D, InstGroup::RVD, IsaExt::D, InstFormat::R},
    {0xFFF0707FU, 0xE2001053U, RvOpcode::FCLASS_D, InstGroup::RVD, IsaExt::D, InstFormat::R},

    // Comparisons (`funct7 = 0x51`, `funct3 = 2/1/0`).
    {0xFE00707FU, 0xA2002053U, RvOpcode::FEQ_D, InstGroup::RVD, IsaExt::D, InstFormat::R},
    {0xFE00707FU, 0xA2001053U, RvOpcode::FLT_D, InstGroup::RVD, IsaExt::D, InstFormat::R},
    {0xFE00707FU, 0xA2000053U, RvOpcode::FLE_D, InstGroup::RVD, IsaExt::D, InstFormat::R},

    // Integer -> double conversions (`funct7 = 0x69`, fixed `rs2 = 0..3`).
    {0xFFF0007FU, 0xD2000053U, RvOpcode::FCVT_D_W, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},
    {0xFFF0007FU, 0xD2100053U, RvOpcode::FCVT_D_WU, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},
    {0xFFF0007FU, 0xD2200053U, RvOpcode::FCVT_D_L, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},
    {0xFFF0007FU, 0xD2300053U, RvOpcode::FCVT_D_LU, InstGroup::RVD, IsaExt::D, InstFormat::R_RM},

    // Bit-move from integer (`FMV.D.X`, `funct7 = 0x79`, `rs2 = 0`, `funct3 = 0`).
    {0xFFF0707FU, 0xF2000053U, RvOpcode::FMV_D_X, InstGroup::RVD, IsaExt::D, InstFormat::R},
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
inline constexpr std::array<DecodeEntry, 11> kPrivTable = {{
    {0x0000707FU, 0x0000100FU, RvOpcode::FENCE_I, InstGroup::PRIV, IsaExt::ZIFENCEI,
     InstFormat::NONE},
    // Zicbom / Zicboz cache-block ops (`MISC-MEM` 0x0F, `funct3 = 0b010`, `rd = 0`).
    {0xFFF07FFFU, 0x0000200FU, RvOpcode::CBO_INVAL, InstGroup::PRIV, IsaExt::ZICBOM, InstFormat::I},
    {0xFFF07FFFU, 0x0010200FU, RvOpcode::CBO_CLEAN, InstGroup::PRIV, IsaExt::ZICBOM, InstFormat::I},
    {0xFFF07FFFU, 0x0020200FU, RvOpcode::CBO_FLUSH, InstGroup::PRIV, IsaExt::ZICBOM, InstFormat::I},
    {0xFFF07FFFU, 0x0040200FU, RvOpcode::CBO_ZERO, InstGroup::PRIV, IsaExt::ZICBOZ, InstFormat::I},
    {0xFFFFFFFFU, 0x00000073U, RvOpcode::ECALL, InstGroup::PRIV, IsaExt::I, InstFormat::NONE},
    {0xFFFFFFFFU, 0x00100073U, RvOpcode::EBREAK, InstGroup::PRIV, IsaExt::I, InstFormat::NONE},
    {0xFFFFFFFFU, 0x10200073U, RvOpcode::SRET, InstGroup::PRIV, IsaExt::I, InstFormat::NONE},
    {0xFFFFFFFFU, 0x30200073U, RvOpcode::MRET, InstGroup::PRIV, IsaExt::I, InstFormat::NONE},
    {0xFFFFFFFFU, 0x10500073U, RvOpcode::WFI, InstGroup::PRIV, IsaExt::I, InstFormat::NONE},
    {0xFE007FFFU, 0x12000073U, RvOpcode::SFENCE_VMA, InstGroup::PRIV, IsaExt::I,
     InstFormat::RS1_RS2},
}};

// -----------------------------------------------------------------------------
// RV64 Bitmanip Extension Table (`Zba` / `Zbb` / `Zbc` / `Zbs` — 43 opcodes)
// -----------------------------------------------------------------------------
// RV32-only encodings (`zext.h` under opcode `0x33` and `rev8` with `imm12 = 0x698`)
// are intentionally excluded so they trap as `IllegalInstruction` on RV64.
inline constexpr std::array<DecodeEntry, 43> kRvbTable = {{
    // Zba: address generation (8 instructions).
    {0xFE00707FU, 0x0800003BU, RvOpcode::ADD_UW, InstGroup::RVB, IsaExt::ZBA, InstFormat::R},
    {0xFE00707FU, 0x20002033U, RvOpcode::SH1ADD, InstGroup::RVB, IsaExt::ZBA, InstFormat::R},
    {0xFE00707FU, 0x2000203BU, RvOpcode::SH1ADD_UW, InstGroup::RVB, IsaExt::ZBA, InstFormat::R},
    {0xFE00707FU, 0x20004033U, RvOpcode::SH2ADD, InstGroup::RVB, IsaExt::ZBA, InstFormat::R},
    {0xFE00707FU, 0x2000403BU, RvOpcode::SH2ADD_UW, InstGroup::RVB, IsaExt::ZBA, InstFormat::R},
    {0xFE00707FU, 0x20006033U, RvOpcode::SH3ADD, InstGroup::RVB, IsaExt::ZBA, InstFormat::R},
    {0xFE00707FU, 0x2000603BU, RvOpcode::SH3ADD_UW, InstGroup::RVB, IsaExt::ZBA, InstFormat::R},
    {0xFC00707FU, 0x0800101BU, RvOpcode::SLLI_UW, InstGroup::RVB, IsaExt::ZBA,
     InstFormat::I_SHAMT6},

    // Zbb: logical with negate (3 instructions).
    {0xFE00707FU, 0x40007033U, RvOpcode::ANDN, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFE00707FU, 0x40006033U, RvOpcode::ORN, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFE00707FU, 0x40004033U, RvOpcode::XNOR, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},

    // Zbb: count leading/trailing zeros and popcount (6 instructions).
    {0xFFF0707FU, 0x60001013U, RvOpcode::CLZ, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFFF0707FU, 0x60101013U, RvOpcode::CTZ, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFFF0707FU, 0x60201013U, RvOpcode::CPOP, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFFF0707FU, 0x6000101BU, RvOpcode::CLZW, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFFF0707FU, 0x6010101BU, RvOpcode::CTZW, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFFF0707FU, 0x6020101BU, RvOpcode::CPOPW, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},

    // Zbb: signed/unsigned min and max (4 instructions).
    {0xFE00707FU, 0x0A004033U, RvOpcode::MIN, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFE00707FU, 0x0A005033U, RvOpcode::MINU, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFE00707FU, 0x0A006033U, RvOpcode::MAX, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFE00707FU, 0x0A007033U, RvOpcode::MAXU, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},

    // Zbb: sign- and zero-extension (3 instructions; RV64 `zext.h` uses OP-32 `0x3B`).
    {0xFFF0707FU, 0x60401013U, RvOpcode::SEXT_B, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFFF0707FU, 0x60501013U, RvOpcode::SEXT_H, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFFF0707FU, 0x0800403BU, RvOpcode::ZEXT_H, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},

    // Zbb: 64-bit and 32-bit bitwise rotations (6 instructions).
    {0xFE00707FU, 0x60001033U, RvOpcode::ROL, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFE00707FU, 0x60005033U, RvOpcode::ROR, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFC00707FU, 0x60005013U, RvOpcode::RORI, InstGroup::RVB, IsaExt::ZBB, InstFormat::I_SHAMT6},
    {0xFE00707FU, 0x6000103BU, RvOpcode::ROLW, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFE00707FU, 0x6000503BU, RvOpcode::RORW, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFE00707FU, 0x6000501BU, RvOpcode::RORIW, InstGroup::RVB, IsaExt::ZBB, InstFormat::I_SHAMT5},

    // Zbb: byte-level ops (2 instructions; RV64 `rev8` uses `imm12 = 0x6B8`).
    {0xFFF0707FU, 0x28705013U, RvOpcode::ORC_B, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},
    {0xFFF0707FU, 0x6B805013U, RvOpcode::REV8, InstGroup::RVB, IsaExt::ZBB, InstFormat::R},

    // Zbc: carry-less multiplication (3 instructions).
    {0xFE00707FU, 0x0A001033U, RvOpcode::CLMUL, InstGroup::RVB, IsaExt::ZBC, InstFormat::R},
    {0xFE00707FU, 0x0A002033U, RvOpcode::CLMULR, InstGroup::RVB, IsaExt::ZBC, InstFormat::R},
    {0xFE00707FU, 0x0A003033U, RvOpcode::CLMULH, InstGroup::RVB, IsaExt::ZBC, InstFormat::R},

    // Zbs: single-bit set/clear/invert/extract (8 instructions).
    {0xFE00707FU, 0x28001033U, RvOpcode::BSET, InstGroup::RVB, IsaExt::ZBS, InstFormat::R},
    {0xFC00707FU, 0x28001013U, RvOpcode::BSETI, InstGroup::RVB, IsaExt::ZBS, InstFormat::I_SHAMT6},
    {0xFE00707FU, 0x48001033U, RvOpcode::BCLR, InstGroup::RVB, IsaExt::ZBS, InstFormat::R},
    {0xFC00707FU, 0x48001013U, RvOpcode::BCLRI, InstGroup::RVB, IsaExt::ZBS, InstFormat::I_SHAMT6},
    {0xFE00707FU, 0x68001033U, RvOpcode::BINV, InstGroup::RVB, IsaExt::ZBS, InstFormat::R},
    {0xFC00707FU, 0x68001013U, RvOpcode::BINVI, InstGroup::RVB, IsaExt::ZBS, InstFormat::I_SHAMT6},
    {0xFE00707FU, 0x48005033U, RvOpcode::BEXT, InstGroup::RVB, IsaExt::ZBS, InstFormat::R},
    {0xFC00707FU, 0x48005013U, RvOpcode::BEXTI, InstGroup::RVB, IsaExt::ZBS, InstFormat::I_SHAMT6},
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
