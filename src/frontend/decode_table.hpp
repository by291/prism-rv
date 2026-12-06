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

#pragma once

#include <array>
#include <cstdint>

#include "core/isa_config.hpp"
#include "frontend/decoded_inst.hpp"

namespace prism {

// Operand and immediate extraction layout for a 32-bit instruction entry.
enum class InstFormat : uint8_t {
    R = 0,    // rd, rs1, rs2
    I,        // rd, rs1, sign-extended imm[11:0]
    IShamt6,  // rd, rs1, unsigned shamt[5:0] (RV64I shifts)
    IShamt5,  // rd, rs1, unsigned shamt[4:0] (RV64I `W` shifts)
    S,        // rs1, rs2, sign-extended imm[11:0]
    B,        // rs1, rs2, sign-extended byte offset imm[12:1|0]
    U,        // rd, sign-extended shifted imm[31:12] << 12
    J,        // rd, sign-extended byte offset imm[20:1|0]
    Amo,      // rd, rs1, rs2, aq, rl
    Csr,      // rd, rs1 (or 5-bit zimm), unsigned 12-bit CSR addr in imm
    Fence,    // unsigned 12-bit `{fm, pred, succ}` in imm
    Rs1Rs2,   // rs1, rs2 (`SFENCE.VMA`, where `rd == 0` is enforced by mask)
    None,     // no register or immediate operands (ECALL, EBREAK, MRET, SRET, WFI, FENCE.I)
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
    {0x0000007FU, 0x00000037U, RvOpcode::Lui, InstGroup::Rvi, IsaExt::I, InstFormat::U},
    {0x0000007FU, 0x00000017U, RvOpcode::Auipc, InstGroup::Rvi, IsaExt::I, InstFormat::U},
    {0x0000007FU, 0x0000006FU, RvOpcode::Jal, InstGroup::Rvi, IsaExt::I, InstFormat::J},
    {0x0000707FU, 0x00000067U, RvOpcode::Jalr, InstGroup::Rvi, IsaExt::I, InstFormat::I},

    // Conditional branches (B-type)
    {0x0000707FU, 0x00000063U, RvOpcode::Beq, InstGroup::Rvi, IsaExt::I, InstFormat::B},
    {0x0000707FU, 0x00001063U, RvOpcode::Bne, InstGroup::Rvi, IsaExt::I, InstFormat::B},
    {0x0000707FU, 0x00004063U, RvOpcode::Blt, InstGroup::Rvi, IsaExt::I, InstFormat::B},
    {0x0000707FU, 0x00005063U, RvOpcode::Bge, InstGroup::Rvi, IsaExt::I, InstFormat::B},
    {0x0000707FU, 0x00006063U, RvOpcode::Bltu, InstGroup::Rvi, IsaExt::I, InstFormat::B},
    {0x0000707FU, 0x00007063U, RvOpcode::Bgeu, InstGroup::Rvi, IsaExt::I, InstFormat::B},

    // Loads (I-type)
    {0x0000707FU, 0x00000003U, RvOpcode::Lb, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00001003U, RvOpcode::Lh, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00002003U, RvOpcode::Lw, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00003003U, RvOpcode::Ld, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00004003U, RvOpcode::Lbu, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00005003U, RvOpcode::Lhu, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00006003U, RvOpcode::Lwu, InstGroup::Rvi, IsaExt::I, InstFormat::I},

    // Stores (S-type)
    {0x0000707FU, 0x00000023U, RvOpcode::Sb, InstGroup::Rvi, IsaExt::I, InstFormat::S},
    {0x0000707FU, 0x00001023U, RvOpcode::Sh, InstGroup::Rvi, IsaExt::I, InstFormat::S},
    {0x0000707FU, 0x00002023U, RvOpcode::Sw, InstGroup::Rvi, IsaExt::I, InstFormat::S},
    {0x0000707FU, 0x00003023U, RvOpcode::Sd, InstGroup::Rvi, IsaExt::I, InstFormat::S},

    // 64-bit integer ALU immediate (OP-IMM: 6-bit shamt in [25:20], funct6 in [31:26])
    {0x0000707FU, 0x00000013U, RvOpcode::Addi, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00002013U, RvOpcode::Slti, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00003013U, RvOpcode::Sltiu, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00004013U, RvOpcode::Xori, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00006013U, RvOpcode::Ori, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0x0000707FU, 0x00007013U, RvOpcode::Andi, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0xFC00707FU, 0x00001013U, RvOpcode::Slli, InstGroup::Rvi, IsaExt::I, InstFormat::IShamt6},
    {0xFC00707FU, 0x00005013U, RvOpcode::Srli, InstGroup::Rvi, IsaExt::I, InstFormat::IShamt6},
    {0xFC00707FU, 0x40005013U, RvOpcode::Srai, InstGroup::Rvi, IsaExt::I, InstFormat::IShamt6},

    // 64-bit integer ALU register (OP)
    {0xFE00707FU, 0x00000033U, RvOpcode::Add, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x40000033U, RvOpcode::Sub, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00001033U, RvOpcode::Sll, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00002033U, RvOpcode::Slt, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00003033U, RvOpcode::Sltu, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00004033U, RvOpcode::Xor, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00005033U, RvOpcode::Srl, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x40005033U, RvOpcode::Sra, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00006033U, RvOpcode::Or, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x00007033U, RvOpcode::And, InstGroup::Rvi, IsaExt::I, InstFormat::R},

    // 32-bit `W` ALU immediate (OP-IMM-32: bit 25 must be 0 on shifts -> full funct7 mask)
    {0x0000707FU, 0x0000001BU, RvOpcode::Addiw, InstGroup::Rvi, IsaExt::I, InstFormat::I},
    {0xFE00707FU, 0x0000101BU, RvOpcode::Slliw, InstGroup::Rvi, IsaExt::I, InstFormat::IShamt5},
    {0xFE00707FU, 0x0000501BU, RvOpcode::Srliw, InstGroup::Rvi, IsaExt::I, InstFormat::IShamt5},
    {0xFE00707FU, 0x4000501BU, RvOpcode::Sraiw, InstGroup::Rvi, IsaExt::I, InstFormat::IShamt5},

    // 32-bit `W` ALU register (OP-32)
    {0xFE00707FU, 0x0000003BU, RvOpcode::Addw, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x4000003BU, RvOpcode::Subw, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x0000103BU, RvOpcode::Sllw, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x0000503BU, RvOpcode::Srlw, InstGroup::Rvi, IsaExt::I, InstFormat::R},
    {0xFE00707FU, 0x4000503BU, RvOpcode::Sraw, InstGroup::Rvi, IsaExt::I, InstFormat::R},

    // Memory ordering (accepts standard FENCE, FENCE.TSO, PAUSE, and forward-compatible hints)
    {0x0000707FU, 0x0000000FU, RvOpcode::Fence, InstGroup::Rvi, IsaExt::I, InstFormat::Fence},
}};

// -----------------------------------------------------------------------------
// RV64M Integer Multiplication and Division Extension Table
// -----------------------------------------------------------------------------
inline constexpr std::array<DecodeEntry, 13> kRvmTable = {{
    {0xFE00707FU, 0x02000033U, RvOpcode::Mul, InstGroup::Rvm, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02001033U, RvOpcode::Mulh, InstGroup::Rvm, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02002033U, RvOpcode::Mulhsu, InstGroup::Rvm, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02003033U, RvOpcode::Mulhu, InstGroup::Rvm, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02004033U, RvOpcode::Div, InstGroup::Rvm, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02005033U, RvOpcode::Divu, InstGroup::Rvm, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02006033U, RvOpcode::Rem, InstGroup::Rvm, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x02007033U, RvOpcode::Remu, InstGroup::Rvm, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x0200003BU, RvOpcode::Mulw, InstGroup::Rvm, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x0200403BU, RvOpcode::Divw, InstGroup::Rvm, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x0200503BU, RvOpcode::Divuw, InstGroup::Rvm, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x0200603BU, RvOpcode::Remw, InstGroup::Rvm, IsaExt::M, InstFormat::R},
    {0xFE00707FU, 0x0200703BU, RvOpcode::Remuw, InstGroup::Rvm, IsaExt::M, InstFormat::R},
}};

// -----------------------------------------------------------------------------
// RV64A Atomic Memory Operations Extension Table (`aq`/`rl` ignored in mask)
// -----------------------------------------------------------------------------
inline constexpr std::array<DecodeEntry, 22> kRvaTable = {{
    // LR.W / LR.D MUST enforce `rs2 == 0` (bits [24:20] in mask `0xF9F0707F`).
    {0xF9F0707FU, 0x1000202FU, RvOpcode::LrW, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF9F0707FU, 0x1000302FU, RvOpcode::LrD, InstGroup::Rva, IsaExt::A, InstFormat::Amo},

    // SC and AMO 32-bit `.W` operations.
    {0xF800707FU, 0x1800202FU, RvOpcode::ScW, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0x0800202FU, RvOpcode::AmoswapW, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0x0000202FU, RvOpcode::AmoaddW, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0x2000202FU, RvOpcode::AmoxorW, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0x6000202FU, RvOpcode::AmoandW, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0x4000202FU, RvOpcode::AmoorW, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0x8000202FU, RvOpcode::AmominW, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0xA000202FU, RvOpcode::AmomaxW, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0xC000202FU, RvOpcode::AmominuW, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0xE000202FU, RvOpcode::AmomaxuW, InstGroup::Rva, IsaExt::A, InstFormat::Amo},

    // SC and AMO 64-bit `.D` operations.
    {0xF800707FU, 0x1800302FU, RvOpcode::ScD, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0x0800302FU, RvOpcode::AmoswapD, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0x0000302FU, RvOpcode::AmoaddD, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0x2000302FU, RvOpcode::AmoxorD, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0x6000302FU, RvOpcode::AmoandD, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0x4000302FU, RvOpcode::AmoorD, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0x8000302FU, RvOpcode::AmominD, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0xA000302FU, RvOpcode::AmomaxD, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0xC000302FU, RvOpcode::AmominuD, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
    {0xF800707FU, 0xE000302FU, RvOpcode::AmomaxuD, InstGroup::Rva, IsaExt::A, InstFormat::Amo},
}};

// -----------------------------------------------------------------------------
// Zicsr Control and Status Register Instructions Table
// -----------------------------------------------------------------------------
inline constexpr std::array<DecodeEntry, 6> kZicsrTable = {{
    {0x0000707FU, 0x00001073U, RvOpcode::Csrrw, InstGroup::Zicsr, IsaExt::Zicsr, InstFormat::Csr},
    {0x0000707FU, 0x00002073U, RvOpcode::Csrrs, InstGroup::Zicsr, IsaExt::Zicsr, InstFormat::Csr},
    {0x0000707FU, 0x00003073U, RvOpcode::Csrrc, InstGroup::Zicsr, IsaExt::Zicsr, InstFormat::Csr},
    {0x0000707FU, 0x00005073U, RvOpcode::Csrrwi, InstGroup::Zicsr, IsaExt::Zicsr, InstFormat::Csr},
    {0x0000707FU, 0x00006073U, RvOpcode::Csrrsi, InstGroup::Zicsr, IsaExt::Zicsr, InstFormat::Csr},
    {0x0000707FU, 0x00007073U, RvOpcode::Csrrci, InstGroup::Zicsr, IsaExt::Zicsr, InstFormat::Csr},
}};

// -----------------------------------------------------------------------------
// Zifencei and Privileged / System Instructions Table
// -----------------------------------------------------------------------------
inline constexpr std::array<DecodeEntry, 7> kPrivTable = {{
    {0x0000707FU, 0x0000100FU, RvOpcode::FenceI, InstGroup::Priv, IsaExt::Zifencei,
     InstFormat::None},
    {0xFFFFFFFFU, 0x00000073U, RvOpcode::Ecall, InstGroup::Priv, IsaExt::I, InstFormat::None},
    {0xFFFFFFFFU, 0x00100073U, RvOpcode::Ebreak, InstGroup::Priv, IsaExt::I, InstFormat::None},
    {0xFFFFFFFFU, 0x10200073U, RvOpcode::Sret, InstGroup::Priv, IsaExt::I, InstFormat::None},
    {0xFFFFFFFFU, 0x30200073U, RvOpcode::Mret, InstGroup::Priv, IsaExt::I, InstFormat::None},
    {0xFFFFFFFFU, 0x10500073U, RvOpcode::Wfi, InstGroup::Priv, IsaExt::I, InstFormat::None},
    {0xFE007FFFU, 0x12000073U, RvOpcode::SfenceVma, InstGroup::Priv, IsaExt::I, InstFormat::Rs1Rs2},
}};

// Decodes a 32-bit uncompressed RISC-V instruction (`(word & 0x3) == 0x3`)
// without applying `IsaConfig` extension gating. Unrecognized words return
// `RvOpcode::Illegal` with `len = 4` and `raw = word`.
DecodedInst decode_rv32(uint32_t word) noexcept;

// Top-level RISC-V instruction decoder:
//   - If `(raw_bytes & 0x3) != 0x3`: checks `isa.has(IsaExt::C)` and invokes
//     `decode_rvc(raw_bytes & 0xFFFF)`, preserving `len = 2` and 16-bit `raw`.
//   - Otherwise invokes `decode_rv32(raw_bytes)` with `len = 4`.
//   - Enforces `isa.has(inst.ext)`, returning `RvOpcode::Illegal` with `len` and
//     `raw` preserved if the required extension is disabled.
DecodedInst decode_instruction(uint32_t raw_bytes, const IsaConfig& isa) noexcept;

}  // namespace prism
