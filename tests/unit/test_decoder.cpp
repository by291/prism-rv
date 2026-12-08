#include <gtest/gtest.h>

#include <array>
#include <cstdint>

#include "common/rv64_asm.hpp"
#include "core/isa_config.hpp"
#include "frontend/decode_table.hpp"
#include "frontend/decoded_inst.hpp"
#include "frontend/rvc_decoder.hpp"

namespace {

using namespace prism::test_asm;

using prism::DecodedInst;
using prism::DecodeEntry;
using prism::InstGroup;
using prism::IsaConfig;
using prism::IsaExt;
using prism::RegIdx;
using prism::RvOpcode;

IsaConfig DefaultRv64Isa() {
  return IsaConfig::Parse("rv64imac_zicsr_zifencei_zicntr_sstc").Value();
}

TEST(DecoderTest, Rv64iUpperJumpsBranchesLoadsStoresAluAndFence) {
  const IsaConfig isa = DefaultRv64Isa();

  // LUI x5, 0x80000 -> sign-extended 64-bit upper immediate.
  {
    const uint32_t w = EncodeU(0x80000U, 5, 0x37U);
    const DecodedInst inst = prism::DecodeInstruction(w, isa);
    EXPECT_EQ(inst.op, RvOpcode::LUI);
    EXPECT_EQ(inst.group, InstGroup::RVI);
    EXPECT_EQ(inst.ext, IsaExt::I);
    EXPECT_EQ(inst.len, 4U);
    EXPECT_FALSE(inst.is_compressed);
    EXPECT_EQ(inst.rd, 5U);
    EXPECT_EQ(inst.imm, static_cast<int64_t>(0xFFFFFFFF80000000ULL));
    EXPECT_EQ(inst.raw, w);
  }

  // AUIPC x10, 0x12345.
  {
    const uint32_t w = EncodeU(0x12345U, 10, 0x17U);
    const DecodedInst inst = prism::DecodeInstruction(w, isa);
    EXPECT_EQ(inst.op, RvOpcode::AUIPC);
    EXPECT_EQ(inst.group, InstGroup::RVI);
    EXPECT_EQ(inst.ext, IsaExt::I);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.imm, 0x12345000LL);
  }

  // JAL x1, -16 & JAL x0, +0x1234.
  {
    const DecodedInst jal_neg = prism::DecodeInstruction(EncodeJ(-16, 1, 0x6FU), isa);
    EXPECT_EQ(jal_neg.op, RvOpcode::JAL);
    EXPECT_EQ(jal_neg.rd, 1U);
    EXPECT_EQ(jal_neg.imm, -16);

    const DecodedInst jal_pos = prism::DecodeInstruction(EncodeJ(0x1234, 0, 0x6FU), isa);
    EXPECT_EQ(jal_pos.op, RvOpcode::JAL);
    EXPECT_EQ(jal_pos.rd, 0U);
    EXPECT_EQ(jal_pos.imm, 0x1234);
  }

  // JALR x1, -4(x10), plus invalid funct3 != 0 rejected.
  {
    const DecodedInst jalr = prism::DecodeInstruction(EncodeI(-4, 10, 0, 1, 0x67U), isa);
    EXPECT_EQ(jalr.op, RvOpcode::JALR);
    EXPECT_EQ(jalr.rd, 1U);
    EXPECT_EQ(jalr.rs1, 10U);
    EXPECT_EQ(jalr.imm, -4);

    const DecodedInst bad_jalr = prism::DecodeInstruction(EncodeI(0, 10, 1, 1, 0x67U), isa);
    EXPECT_EQ(bad_jalr.op, RvOpcode::ILLEGAL);
  }

  // All 6 B-type branches.
  struct BranchCase {
    uint32_t funct3;
    RvOpcode op;
    int32_t offset;
  };
  const std::array<BranchCase, 6> branches = {{
      {0U, RvOpcode::BEQ, -8},
      {1U, RvOpcode::BNE, 12},
      {4U, RvOpcode::BLT, -4096},
      {5U, RvOpcode::BGE, 4094},
      {6U, RvOpcode::BLTU, 256},
      {7U, RvOpcode::BGEU, -128},
  }};
  for (const auto& bc : branches) {
    const DecodedInst inst =
        prism::DecodeInstruction(EncodeB(bc.offset, 12, 11, bc.funct3, 0x63U), isa);
    EXPECT_EQ(inst.op, bc.op);
    EXPECT_EQ(inst.group, InstGroup::RVI);
    EXPECT_EQ(inst.rs1, 11U);
    EXPECT_EQ(inst.rs2, 12U);
    EXPECT_EQ(inst.imm, bc.offset);
  }
  EXPECT_EQ(prism::DecodeInstruction(EncodeB(4, 1, 2, 2U, 0x63U), isa).op, RvOpcode::ILLEGAL);

  // All 7 loads + funct3=7 illegal.
  struct LoadCase {
    uint32_t funct3;
    RvOpcode op;
  };
  const std::array<LoadCase, 7> loads = {{
      {0U, RvOpcode::LB},
      {1U, RvOpcode::LH},
      {2U, RvOpcode::LW},
      {3U, RvOpcode::LD},
      {4U, RvOpcode::LBU},
      {5U, RvOpcode::LHU},
      {6U, RvOpcode::LWU},
  }};
  for (const auto& lc : loads) {
    const DecodedInst inst = prism::DecodeInstruction(EncodeI(-24, 2, lc.funct3, 15, 0x03U), isa);
    EXPECT_EQ(inst.op, lc.op);
    EXPECT_EQ(inst.rd, 15U);
    EXPECT_EQ(inst.rs1, 2U);
    EXPECT_EQ(inst.imm, -24);
  }
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(0, 2, 7U, 15, 0x03U), isa).op, RvOpcode::ILLEGAL);

  // All 4 stores + funct3=4 illegal.
  struct StoreCase {
    uint32_t funct3;
    RvOpcode op;
  };
  const std::array<StoreCase, 4> stores = {{
      {0U, RvOpcode::SB},
      {1U, RvOpcode::SH},
      {2U, RvOpcode::SW},
      {3U, RvOpcode::SD},
  }};
  for (const auto& sc : stores) {
    const DecodedInst inst = prism::DecodeInstruction(EncodeS(-32, 14, 2, sc.funct3, 0x23U), isa);
    EXPECT_EQ(inst.op, sc.op);
    EXPECT_EQ(inst.rs1, 2U);
    EXPECT_EQ(inst.rs2, 14U);
    EXPECT_EQ(inst.imm, -32);
  }
  EXPECT_EQ(prism::DecodeInstruction(EncodeS(0, 14, 2, 4U, 0x23U), isa).op, RvOpcode::ILLEGAL);

  // OP-IMM including RV64 6-bit shifts.
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(-1, 5, 0U, 6, 0x13U), isa).op, RvOpcode::ADDI);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(-1, 5, 0U, 6, 0x13U), isa).imm, -1);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(42, 5, 2U, 6, 0x13U), isa).op, RvOpcode::SLTI);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(42, 5, 3U, 6, 0x13U), isa).op, RvOpcode::SLTIU);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(0x55, 5, 4U, 6, 0x13U), isa).op, RvOpcode::XORI);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(0x55, 5, 6U, 6, 0x13U), isa).op, RvOpcode::ORI);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(0x55, 5, 7U, 6, 0x13U), isa).op, RvOpcode::ANDI);

  const DecodedInst slli = prism::DecodeInstruction(EncodeI(63, 7, 1U, 8, 0x13U), isa);
  EXPECT_EQ(slli.op, RvOpcode::SLLI);
  EXPECT_EQ(slli.imm, 63);

  const DecodedInst srli = prism::DecodeInstruction(EncodeI(37, 7, 5U, 8, 0x13U), isa);
  EXPECT_EQ(srli.op, RvOpcode::SRLI);
  EXPECT_EQ(srli.imm, 37);

  const DecodedInst srai =
      prism::DecodeInstruction(EncodeI(static_cast<int32_t>(0x400U | 61U), 7, 5U, 8, 0x13U), isa);
  EXPECT_EQ(srai.op, RvOpcode::SRAI);
  EXPECT_EQ(srai.rd, 8U);
  EXPECT_EQ(srai.rs1, 7U);
  EXPECT_EQ(srai.imm, 61);

  // OP-IMM-32 (W-variants): shamt[5] == 1 MUST be illegal on SLLIW/SRLIW/SRAIW.
  const DecodedInst addiw = prism::DecodeInstruction(EncodeI(-7, 9, 0U, 10, 0x1BU), isa);
  EXPECT_EQ(addiw.op, RvOpcode::ADDIW);
  EXPECT_EQ(addiw.rd, 10U);
  EXPECT_EQ(addiw.rs1, 9U);
  EXPECT_EQ(addiw.imm, -7);

  const DecodedInst slliw = prism::DecodeInstruction(EncodeI(31, 9, 1U, 10, 0x1BU), isa);
  EXPECT_EQ(slliw.op, RvOpcode::SLLIW);
  EXPECT_EQ(slliw.imm, 31);

  const DecodedInst srliw = prism::DecodeInstruction(EncodeI(19, 9, 5U, 10, 0x1BU), isa);
  EXPECT_EQ(srliw.op, RvOpcode::SRLIW);
  EXPECT_EQ(srliw.imm, 19);

  const DecodedInst sraiw =
      prism::DecodeInstruction(EncodeI(static_cast<int32_t>(0x400U | 12U), 9, 5U, 10, 0x1BU), isa);
  EXPECT_EQ(sraiw.op, RvOpcode::SRAIW);
  EXPECT_EQ(sraiw.imm, 12);

  EXPECT_EQ(prism::DecodeInstruction(EncodeI(32, 9, 1U, 10, 0x1BU), isa).op, RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(32, 9, 5U, 10, 0x1BU), isa).op, RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(0x420, 9, 5U, 10, 0x1BU), isa).op, RvOpcode::ILLEGAL);

  // R-type 64-bit OP & 32-bit OP-32.
  struct RCase {
    uint32_t funct7;
    uint32_t funct3;
    uint32_t opcode;
    RvOpcode op;
  };
  const std::array<RCase, 15> r_ops = {{
      {0x00U, 0U, 0x33U, RvOpcode::ADD},
      {0x20U, 0U, 0x33U, RvOpcode::SUB},
      {0x00U, 1U, 0x33U, RvOpcode::SLL},
      {0x00U, 2U, 0x33U, RvOpcode::SLT},
      {0x00U, 3U, 0x33U, RvOpcode::SLTU},
      {0x00U, 4U, 0x33U, RvOpcode::XOR},
      {0x00U, 5U, 0x33U, RvOpcode::SRL},
      {0x20U, 5U, 0x33U, RvOpcode::SRA},
      {0x00U, 6U, 0x33U, RvOpcode::OR},
      {0x00U, 7U, 0x33U, RvOpcode::AND},
      {0x00U, 0U, 0x3BU, RvOpcode::ADDW},
      {0x20U, 0U, 0x3BU, RvOpcode::SUBW},
      {0x00U, 1U, 0x3BU, RvOpcode::SLLW},
      {0x00U, 5U, 0x3BU, RvOpcode::SRLW},
      {0x20U, 5U, 0x3BU, RvOpcode::SRAW},
  }};
  for (const auto& rc : r_ops) {
    const DecodedInst inst =
        prism::DecodeInstruction(EncodeR(rc.funct7, 4, 3, rc.funct3, 2, rc.opcode), isa);
    EXPECT_EQ(inst.op, rc.op);
    EXPECT_EQ(inst.group, InstGroup::RVI);
    EXPECT_EQ(inst.ext, IsaExt::I);
    EXPECT_EQ(inst.rd, 2U);
    EXPECT_EQ(inst.rs1, 3U);
    EXPECT_EQ(inst.rs2, 4U);
  }

  // FENCE, FENCE.TSO, and PAUSE hints.
  for (const uint32_t fence_word : {0x0FF0000FU, 0x8330000FU, 0x0100000FU}) {
    const DecodedInst inst = prism::DecodeInstruction(fence_word, isa);
    EXPECT_EQ(inst.op, RvOpcode::FENCE);
    EXPECT_EQ(inst.group, InstGroup::RVI);
    EXPECT_EQ(inst.ext, IsaExt::I);
    EXPECT_EQ(inst.len, 4U);
  }
}

TEST(DecoderTest, Rv64mInstructions) {
  const IsaConfig isa = DefaultRv64Isa();

  struct MCase {
    uint32_t funct3;
    uint32_t opcode;
    RvOpcode op;
  };
  const std::array<MCase, 13> m_ops = {{
      {0U, 0x33U, RvOpcode::MUL},
      {1U, 0x33U, RvOpcode::MULH},
      {2U, 0x33U, RvOpcode::MULHSU},
      {3U, 0x33U, RvOpcode::MULHU},
      {4U, 0x33U, RvOpcode::DIV},
      {5U, 0x33U, RvOpcode::DIVU},
      {6U, 0x33U, RvOpcode::REM},
      {7U, 0x33U, RvOpcode::REMU},
      {0U, 0x3BU, RvOpcode::MULW},
      {4U, 0x3BU, RvOpcode::DIVW},
      {5U, 0x3BU, RvOpcode::DIVUW},
      {6U, 0x3BU, RvOpcode::REMW},
      {7U, 0x3BU, RvOpcode::REMUW},
  }};

  for (const auto& mc : m_ops) {
    const DecodedInst inst =
        prism::DecodeInstruction(EncodeR(0x01U, 12, 11, mc.funct3, 10, mc.opcode), isa);
    EXPECT_EQ(inst.op, mc.op);
    EXPECT_EQ(inst.group, InstGroup::RVM);
    EXPECT_EQ(inst.ext, IsaExt::M);
    EXPECT_EQ(inst.len, 4U);
    EXPECT_FALSE(inst.is_compressed);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.rs1, 11U);
    EXPECT_EQ(inst.rs2, 12U);
  }

  // Unsupported OP-32 M funct3 values (1, 2, 3) must decode as Illegal.
  EXPECT_EQ(prism::DecodeInstruction(EncodeR(0x01U, 12, 11, 1U, 10, 0x3BU), isa).op,
            RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(EncodeR(0x01U, 12, 11, 2U, 10, 0x3BU), isa).op,
            RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(EncodeR(0x01U, 12, 11, 3U, 10, 0x3BU), isa).op,
            RvOpcode::ILLEGAL);
}

TEST(DecoderTest, Rv64aAtomicsAqRlAndLrRs2Constraint) {
  const IsaConfig isa = DefaultRv64Isa();

  // lr.d.aq x10, (x11)
  {
    const DecodedInst inst =
        prism::DecodeInstruction(EncodeAmo(0x02U, true, false, 0, 11, 3U, 10), isa);
    EXPECT_EQ(inst.op, RvOpcode::LR_D);
    EXPECT_EQ(inst.group, InstGroup::RVA);
    EXPECT_EQ(inst.ext, IsaExt::A);
    EXPECT_TRUE(inst.aq);
    EXPECT_FALSE(inst.rl);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.rs1, 11U);
    EXPECT_EQ(inst.rs2, 0U);
  }

  // lr.w / lr.d with rs2 != 0 MUST decode as Illegal per RV64A spec.
  EXPECT_EQ(prism::DecodeInstruction(EncodeAmo(0x02U, false, false, 1, 11, 2U, 10), isa).op,
            RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(EncodeAmo(0x02U, true, true, 5, 11, 3U, 10), isa).op,
            RvOpcode::ILLEGAL);

  // amoswap.w.rl x10, x12, (x11)
  {
    const DecodedInst inst =
        prism::DecodeInstruction(EncodeAmo(0x01U, false, true, 12, 11, 2U, 10), isa);
    EXPECT_EQ(inst.op, RvOpcode::AMOSWAP_W);
    EXPECT_EQ(inst.group, InstGroup::RVA);
    EXPECT_EQ(inst.ext, IsaExt::A);
    EXPECT_FALSE(inst.aq);
    EXPECT_TRUE(inst.rl);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.rs1, 11U);
    EXPECT_EQ(inst.rs2, 12U);
  }

  struct AmoCase {
    uint32_t funct5;
    RvOpcode op_w;
    RvOpcode op_d;
    RegIdx rs2;
  };
  const std::array<AmoCase, 11> amo_ops = {{
      {0x02U, RvOpcode::LR_W, RvOpcode::LR_D, 0},
      {0x03U, RvOpcode::SC_W, RvOpcode::SC_D, 7},
      {0x01U, RvOpcode::AMOSWAP_W, RvOpcode::AMOSWAP_D, 7},
      {0x00U, RvOpcode::AMOADD_W, RvOpcode::AMOADD_D, 7},
      {0x04U, RvOpcode::AMOXOR_W, RvOpcode::AMOXOR_D, 7},
      {0x0CU, RvOpcode::AMOAND_W, RvOpcode::AMOAND_D, 7},
      {0x08U, RvOpcode::AMOOR_W, RvOpcode::AMOOR_D, 7},
      {0x10U, RvOpcode::AMOMIN_W, RvOpcode::AMOMIN_D, 7},
      {0x14U, RvOpcode::AMOMAX_W, RvOpcode::AMOMAX_D, 7},
      {0x18U, RvOpcode::AMOMINU_W, RvOpcode::AMOMINU_D, 7},
      {0x1CU, RvOpcode::AMOMAXU_W, RvOpcode::AMOMAXU_D, 7},
  }};
  for (const auto& ac : amo_ops) {
    const DecodedInst w_inst =
        prism::DecodeInstruction(EncodeAmo(ac.funct5, true, true, ac.rs2, 6, 2U, 5), isa);
    EXPECT_EQ(w_inst.op, ac.op_w);
    EXPECT_TRUE(w_inst.aq);
    EXPECT_TRUE(w_inst.rl);

    const DecodedInst d_inst =
        prism::DecodeInstruction(EncodeAmo(ac.funct5, false, false, ac.rs2, 6, 3U, 5), isa);
    EXPECT_EQ(d_inst.op, ac.op_d);
    EXPECT_FALSE(d_inst.aq);
    EXPECT_FALSE(d_inst.rl);
  }
}

TEST(DecoderTest, ZicsrZifenceiAndPrivilegedInstructions) {
  const IsaConfig isa = DefaultRv64Isa();

  // CSRRW x10, satp (0x180), x11
  {
    const DecodedInst inst = prism::DecodeInstruction(EncodeI(0x180, 11, 1U, 10, 0x73U), isa);
    EXPECT_EQ(inst.op, RvOpcode::CSRRW);
    EXPECT_EQ(inst.group, InstGroup::ZICSR);
    EXPECT_EQ(inst.ext, IsaExt::ZICSR);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.rs1, 11U);
    EXPECT_EQ(inst.imm, 0x180);
  }

  // CSRRS x10, cycle (0xC00), x0 — CSR address must be unsigned 12-bit (not sign-extended!).
  {
    const DecodedInst inst = prism::DecodeInstruction(EncodeI(0xC00, 0, 2U, 10, 0x73U), isa);
    EXPECT_EQ(inst.op, RvOpcode::CSRRS);
    EXPECT_EQ(inst.imm, 0xC00);
  }

  // CSRRSI x5, mstatus (0x300), zimm=17
  {
    const DecodedInst inst = prism::DecodeInstruction(EncodeI(0x300, 17, 6U, 5, 0x73U), isa);
    EXPECT_EQ(inst.op, RvOpcode::CSRRSI);
    EXPECT_EQ(inst.group, InstGroup::ZICSR);
    EXPECT_EQ(inst.ext, IsaExt::ZICSR);
    EXPECT_EQ(inst.rd, 5U);
    EXPECT_EQ(inst.rs1, 17U);
    EXPECT_EQ(inst.imm, 0x300);
  }

  EXPECT_EQ(prism::DecodeInstruction(EncodeI(0x300, 3, 3U, 5, 0x73U), isa).op, RvOpcode::CSRRC);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(0x300, 3, 5U, 5, 0x73U), isa).op, RvOpcode::CSRRWI);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(0x300, 3, 7U, 5, 0x73U), isa).op, RvOpcode::CSRRCI);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(0x300, 3, 4U, 5, 0x73U), isa).op, RvOpcode::ILLEGAL);

  // FENCE.I (0x0000100F)
  {
    const DecodedInst inst = prism::DecodeInstruction(0x0000100FU, isa);
    EXPECT_EQ(inst.op, RvOpcode::FENCE_I);
    EXPECT_EQ(inst.group, InstGroup::PRIV);
    EXPECT_EQ(inst.ext, IsaExt::ZIFENCEI);
    EXPECT_EQ(inst.len, 4U);
  }

  // Privileged: ECALL, EBREAK, MRET, SRET, WFI, SFENCE.VMA
  struct PrivCase {
    uint32_t word;
    RvOpcode op;
  };
  const std::array<PrivCase, 5> priv_ops = {{
      {0x00000073U, RvOpcode::ECALL},
      {0x00100073U, RvOpcode::EBREAK},
      {0x10200073U, RvOpcode::SRET},
      {0x30200073U, RvOpcode::MRET},
      {0x10500073U, RvOpcode::WFI},
  }};
  for (const auto& pc : priv_ops) {
    const DecodedInst inst = prism::DecodeInstruction(pc.word, isa);
    EXPECT_EQ(inst.op, pc.op);
    EXPECT_EQ(inst.group, InstGroup::PRIV);
    EXPECT_EQ(inst.ext, IsaExt::I);
    EXPECT_EQ(inst.len, 4U);
  }

  // SFENCE.VMA vaddr=x10, asid=x11 -> funct7=0b0001001, rd=0
  {
    const uint32_t w = EncodeR(0x09U, 11, 10, 0U, 0, 0x73U);
    const DecodedInst inst = prism::DecodeInstruction(w, isa);
    EXPECT_EQ(inst.op, RvOpcode::SFENCE_VMA);
    EXPECT_EQ(inst.group, InstGroup::PRIV);
    EXPECT_EQ(inst.ext, IsaExt::I);
    EXPECT_EQ(inst.rs1, 10U);
    EXPECT_EQ(inst.rs2, 11U);
    EXPECT_EQ(inst.rd, 0U);
  }

  // Non-zero rd/rs1 on ECALL/MRET, non-zero rd on SFENCE.VMA, and URET must be Illegal.
  EXPECT_EQ(prism::DecodeInstruction(0x00000073U | (1U << 7), isa).op, RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(0x30200073U | (1U << 15), isa).op, RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(EncodeR(0x09U, 11, 10, 0U, 1, 0x73U), isa).op,
            RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(0x00200073U, isa).op, RvOpcode::ILLEGAL);
}

TEST(DecoderTest, RvcAllQuadrantsAndCanonicalExpansion) {
  const IsaConfig isa = DefaultRv64Isa();

  // Quadrant 0:
  // c.addi4spn x8, sp, 1020 -> nzuimm=1020 (0x3FC): bits [5:4|9:6|2|3] = 11|1111|1|1 -> 0x1FE0
  {
    const uint16_t hw = 0x1FE0U;
    const DecodedInst inst = prism::DecodeInstruction(0xDEAD0000U | hw, isa);
    EXPECT_EQ(inst.op, RvOpcode::ADDI);
    EXPECT_EQ(inst.group, InstGroup::RVI);
    EXPECT_EQ(inst.ext, IsaExt::I);
    EXPECT_EQ(inst.len, 2U);
    EXPECT_TRUE(inst.is_compressed);
    EXPECT_EQ(inst.raw, hw);
    EXPECT_EQ(inst.rd, 8U);
    EXPECT_EQ(inst.rs1, 2U);
    EXPECT_EQ(inst.imm, 1020);
  }
  // c.lw x9, 12(x8) -> funct3=010, offset[5:3]=001, rs1'=0, offset[2|6]=10, rd'=1 -> 0x4444
  {
    const uint16_t hw = 0x4444U;
    const DecodedInst inst = prism::DecodeInstruction(hw, isa);
    EXPECT_EQ(inst.op, RvOpcode::LW);
    EXPECT_EQ(inst.rd, 9U);
    EXPECT_EQ(inst.rs1, 8U);
    EXPECT_EQ(inst.imm, 12);
    EXPECT_EQ(inst.len, 2U);
    EXPECT_TRUE(inst.is_compressed);
  }
  // c.ld x10, 248(x15) -> funct3=011, offset[5:3]=111, rs1'=7, offset[7:6]=11, rd'=2 -> 0x7FE8
  {
    const uint16_t hw = 0x7FE8U;
    const DecodedInst inst = prism::DecodeInstruction(hw, isa);
    EXPECT_EQ(inst.op, RvOpcode::LD);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.rs1, 15U);
    EXPECT_EQ(inst.imm, 248);
  }
  // c.sw x9, 68(x8) -> funct3=110, offset[5:3]=000, rs1'=0, offset[2|6]=11, rs2'=1 -> 0xC064
  {
    const uint16_t hw = 0xC064U;
    const DecodedInst inst = prism::DecodeInstruction(hw, isa);
    EXPECT_EQ(inst.op, RvOpcode::SW);
    EXPECT_EQ(inst.rs1, 8U);
    EXPECT_EQ(inst.rs2, 9U);
    EXPECT_EQ(inst.imm, 68);
  }
  // c.sd x11, 72(x10) -> funct3=111, offset[5:3]=001, rs1'=2, offset[7:6]=01, rs2'=3 -> 0xE52C
  {
    const uint16_t hw = 0xE52CU;
    const DecodedInst inst = prism::DecodeInstruction(hw, isa);
    EXPECT_EQ(inst.op, RvOpcode::SD);
    EXPECT_EQ(inst.rs1, 10U);
    EXPECT_EQ(inst.rs2, 11U);
    EXPECT_EQ(inst.imm, 72);
  }

  // Quadrant 1:
  // c.nop (0x0001)
  {
    const DecodedInst inst = prism::DecodeInstruction(0x0001U, isa);
    EXPECT_EQ(inst.op, RvOpcode::ADDI);
    EXPECT_EQ(inst.rd, 0U);
    EXPECT_EQ(inst.rs1, 0U);
    EXPECT_EQ(inst.imm, 0);
    EXPECT_EQ(inst.len, 2U);
    EXPECT_TRUE(inst.is_compressed);
  }
  // c.addi x10, -1 -> funct3=000, imm[5]=1, rd=10, imm[4:0]=11111 -> 0x157D
  {
    const DecodedInst inst = prism::DecodeInstruction(0x157DU, isa);
    EXPECT_EQ(inst.op, RvOpcode::ADDI);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.rs1, 10U);
    EXPECT_EQ(inst.imm, -1);
    EXPECT_EQ(inst.len, 2U);
  }
  // c.addiw x10, -32 -> funct3=001, imm[5]=1, rd=10, imm[4:0]=00000 -> 0x3501
  {
    const DecodedInst inst = prism::DecodeInstruction(0x3501U, isa);
    EXPECT_EQ(inst.op, RvOpcode::ADDIW);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.rs1, 10U);
    EXPECT_EQ(inst.imm, -32);
  }
  // c.li x5, 15 -> funct3=010, imm[5]=0, rd=5, imm[4:0]=01111 -> 0x42BD
  {
    const DecodedInst inst = prism::DecodeInstruction(0x42BDU, isa);
    EXPECT_EQ(inst.op, RvOpcode::ADDI);
    EXPECT_EQ(inst.rd, 5U);
    EXPECT_EQ(inst.rs1, 0U);
    EXPECT_EQ(inst.imm, 15);
  }
  // c.addi16sp sp, -16 -> funct3=011, imm[9]=1, rd=2, imm[4|6|8:7|5]=11111 -> 0x717D
  {
    const DecodedInst inst = prism::DecodeInstruction(0x717DU, isa);
    EXPECT_EQ(inst.op, RvOpcode::ADDI);
    EXPECT_EQ(inst.rd, 2U);
    EXPECT_EQ(inst.rs1, 2U);
    EXPECT_EQ(inst.imm, -16);
    EXPECT_EQ(inst.len, 2U);
  }
  // c.addi16sp sp, +496 -> funct3=011, imm[9]=0, rd=2, imm[4|6|8:7|5]=11111 -> 0x617D
  {
    const DecodedInst inst = prism::DecodeInstruction(0x617DU, isa);
    EXPECT_EQ(inst.op, RvOpcode::ADDI);
    EXPECT_EQ(inst.rd, 2U);
    EXPECT_EQ(inst.rs1, 2U);
    EXPECT_EQ(inst.imm, 496);
  }
  // c.lui x5, 0xFFFFF (-0x1000) -> funct3=011, imm[17]=1, rd=5, imm[16:12]=11111 -> 0x72FD
  {
    const DecodedInst inst = prism::DecodeInstruction(0x72FDU, isa);
    EXPECT_EQ(inst.op, RvOpcode::LUI);
    EXPECT_EQ(inst.rd, 5U);
    EXPECT_EQ(inst.imm, -0x1000LL);
  }
  // c.srli x8, 35 -> funct3=100, shamt[5]=1, [11:10]=00, rd'=0(x8), shamt[4:0]=3 -> 0x900D
  {
    const DecodedInst inst = prism::DecodeInstruction(0x900DU, isa);
    EXPECT_EQ(inst.op, RvOpcode::SRLI);
    EXPECT_EQ(inst.rd, 8U);
    EXPECT_EQ(inst.rs1, 8U);
    EXPECT_EQ(inst.imm, 35);
  }
  // c.srai x9, 63 -> funct3=100, shamt[5]=1, [11:10]=01, rd'=1(x9), shamt[4:0]=31 -> 0x94FD
  {
    const DecodedInst inst = prism::DecodeInstruction(0x94FDU, isa);
    EXPECT_EQ(inst.op, RvOpcode::SRAI);
    EXPECT_EQ(inst.rd, 9U);
    EXPECT_EQ(inst.rs1, 9U);
    EXPECT_EQ(inst.imm, 63);
  }
  // c.andi x10, -2 -> funct3=100, imm[5]=1, [11:10]=10, rd'=2(x10), imm[4:0]=30 -> 0x9979
  {
    const DecodedInst inst = prism::DecodeInstruction(0x9979U, isa);
    EXPECT_EQ(inst.op, RvOpcode::ANDI);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.rs1, 10U);
    EXPECT_EQ(inst.imm, -2);
  }
  // CA arithmetic: c.sub, c.xor, c.or, c.and, c.subw, c.addw (rd'=x8, rs2'=x9)
  EXPECT_EQ(prism::DecodeInstruction(0x8C05U, isa).op, RvOpcode::SUB);
  EXPECT_EQ(prism::DecodeInstruction(0x8C25U, isa).op, RvOpcode::XOR);
  EXPECT_EQ(prism::DecodeInstruction(0x8C45U, isa).op, RvOpcode::OR);
  EXPECT_EQ(prism::DecodeInstruction(0x8C65U, isa).op, RvOpcode::AND);
  EXPECT_EQ(prism::DecodeInstruction(0x9C05U, isa).op, RvOpcode::SUBW);
  EXPECT_EQ(prism::DecodeInstruction(0x9C25U, isa).op, RvOpcode::ADDW);

  // c.j -2 -> 0xBFFD
  {
    const DecodedInst inst = prism::DecodeInstruction(0xBFFDU, isa);
    EXPECT_EQ(inst.op, RvOpcode::JAL);
    EXPECT_EQ(inst.rd, 0U);
    EXPECT_EQ(inst.imm, -2);
    EXPECT_EQ(inst.len, 2U);
  }
  // c.beqz x8, -2 -> 0xDC7D
  {
    const DecodedInst inst = prism::DecodeInstruction(0xDC7DU, isa);
    EXPECT_EQ(inst.op, RvOpcode::BEQ);
    EXPECT_EQ(inst.rs1, 8U);
    EXPECT_EQ(inst.rs2, 0U);
    EXPECT_EQ(inst.imm, -2);
    EXPECT_EQ(inst.len, 2U);
  }
  // c.bnez x9, +16 -> funct3=111, offset[8|4:3]=000, rs1'=1(x9), offset[7:6|2:1|5]=00001? Wait:
  // +16 = 0b000010000 -> offset[4]=1 -> hw[11]=1 (0x0800): 0xE881
  {
    const DecodedInst inst = prism::DecodeInstruction(0xE881U, isa);
    EXPECT_EQ(inst.op, RvOpcode::BNE);
    EXPECT_EQ(inst.rs1, 9U);
    EXPECT_EQ(inst.rs2, 0U);
    EXPECT_EQ(inst.imm, 16);
    EXPECT_EQ(inst.len, 2U);
  }

  // Quadrant 2:
  // c.slli x10, 40 -> funct3=000, shamt[5]=1, rd=10, shamt[4:0]=8 -> 0x1522
  {
    const DecodedInst inst = prism::DecodeInstruction(0x1522U, isa);
    EXPECT_EQ(inst.op, RvOpcode::SLLI);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.rs1, 10U);
    EXPECT_EQ(inst.imm, 40);
  }
  // c.lwsp x1, 252(sp) -> funct3=010, off[5]=1, rd=1, off[4:2|7:6]=11111 -> 0x50FE
  {
    const DecodedInst inst = prism::DecodeInstruction(0x50FEU, isa);
    EXPECT_EQ(inst.op, RvOpcode::LW);
    EXPECT_EQ(inst.rd, 1U);
    EXPECT_EQ(inst.rs1, 2U);
    EXPECT_EQ(inst.imm, 252);
  }
  // c.ldsp x1, 504(sp) -> funct3=011, off[5]=1, rd=1, off[4:3|8:6]=11111 -> 0x70FE
  {
    const DecodedInst inst = prism::DecodeInstruction(0x70FEU, isa);
    EXPECT_EQ(inst.op, RvOpcode::LD);
    EXPECT_EQ(inst.rd, 1U);
    EXPECT_EQ(inst.rs1, 2U);
    EXPECT_EQ(inst.imm, 504);
    EXPECT_EQ(inst.len, 2U);
  }
  // c.jr x1 (0x8082) -> jalr x0, 0(x1)
  {
    const DecodedInst inst = prism::DecodeInstruction(0x8082U, isa);
    EXPECT_EQ(inst.op, RvOpcode::JALR);
    EXPECT_EQ(inst.rd, 0U);
    EXPECT_EQ(inst.rs1, 1U);
    EXPECT_EQ(inst.imm, 0);
    EXPECT_EQ(inst.len, 2U);
  }
  // c.mv x10, x11 -> funct3=100, bit12=0, rd=10, rs2=11, op=10 -> 0x852E
  {
    const DecodedInst inst = prism::DecodeInstruction(0x852EU, isa);
    EXPECT_EQ(inst.op, RvOpcode::ADD);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.rs1, 0U);
    EXPECT_EQ(inst.rs2, 11U);
    EXPECT_EQ(inst.len, 2U);
  }
  // c.ebreak (0x9002) -> Ebreak in Priv group with IsaExt::I and len == 2
  {
    const DecodedInst inst = prism::DecodeInstruction(0x9002U, isa);
    EXPECT_EQ(inst.op, RvOpcode::EBREAK);
    EXPECT_EQ(inst.group, InstGroup::PRIV);
    EXPECT_EQ(inst.ext, IsaExt::I);
    EXPECT_EQ(inst.len, 2U);
    EXPECT_TRUE(inst.is_compressed);
    EXPECT_EQ(inst.raw, 0x9002U);
  }
  // c.jalr x5 -> funct3=100, bit12=1, rd=5, rs2=0, op=10 -> 0x9282
  {
    const DecodedInst inst = prism::DecodeInstruction(0x9282U, isa);
    EXPECT_EQ(inst.op, RvOpcode::JALR);
    EXPECT_EQ(inst.rd, 1U);
    EXPECT_EQ(inst.rs1, 5U);
    EXPECT_EQ(inst.imm, 0);
    EXPECT_EQ(inst.len, 2U);
  }
  // c.add x10, x11 -> funct3=100, bit12=1, rd=10, rs2=11, op=10 -> 0x952E
  {
    const DecodedInst inst = prism::DecodeInstruction(0x952EU, isa);
    EXPECT_EQ(inst.op, RvOpcode::ADD);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.rs1, 10U);
    EXPECT_EQ(inst.rs2, 11U);
    EXPECT_EQ(inst.len, 2U);
  }
  // c.swsp x1, 252(sp) -> funct3=110, off[5:2|7:6]=111111, rs2=1, op=10 -> 0xDF86
  {
    const DecodedInst inst = prism::DecodeInstruction(0xDF86U, isa);
    EXPECT_EQ(inst.op, RvOpcode::SW);
    EXPECT_EQ(inst.rs1, 2U);
    EXPECT_EQ(inst.rs2, 1U);
    EXPECT_EQ(inst.imm, 252);
  }
  // c.sdsp x1, 504(sp) -> funct3=111, off[5:3|8:6]=111111, rs2=1, op=10 -> 0xFF86
  {
    const DecodedInst inst = prism::DecodeInstruction(0xFF86U, isa);
    EXPECT_EQ(inst.op, RvOpcode::SD);
    EXPECT_EQ(inst.rs1, 2U);
    EXPECT_EQ(inst.rs2, 1U);
    EXPECT_EQ(inst.imm, 504);
    EXPECT_EQ(inst.len, 2U);
  }
}

TEST(DecoderTest, RvcIllegalReservedAndHintEncodings) {
  const IsaConfig isa = DefaultRv64Isa();

  // Reserved / illegal RVC encodings MUST return std::nullopt / Illegal.
  const std::array<uint16_t, 13> reserved = {{
      0x0000U,  // All-zeros (c.addi4spn nzuimm == 0)
      0x001CU,  // c.addi4spn nzuimm == 0 with non-zero rd'
      0x6101U,  // c.addi16sp nzimm == 0
      0x6001U,  // c.lui nzimm == 0 (rd=0)
      0x6281U,  // c.lui nzimm == 0 (rd=5)
      0x2001U,  // c.addiw rd == 0
      0x2005U,  // c.addiw rd == 0, imm != 0
      0x4002U,  // c.lwsp rd == 0
      0x6002U,  // c.ldsp rd == 0
      0x8002U,  // c.jr rs1 == 0
      0x8000U,  // Q0 funct3=100 reserved
      0x9C41U,  // Q1 CA bit12=1, funct2=10 reserved
      0x9C61U,  // Q1 CA bit12=1, funct2=11 reserved
  }};
  for (const uint16_t hw : reserved) {
    EXPECT_FALSE(prism::DecodeRvc(hw).has_value()) << "hw=0x" << std::hex << hw;
    const DecodedInst inst = prism::DecodeInstruction(0xCAFE0000U | hw, isa);
    EXPECT_EQ(inst.op, RvOpcode::ILLEGAL) << "hw=0x" << std::hex << hw;
    EXPECT_EQ(inst.len, 2U);
    EXPECT_EQ(inst.raw, hw);
  }

  // Q0 C.FLD/C.FSD and Q2 C.FLDSP/C.FSDSP are gated by `IsaExt::D` (illegal in RV64IMAC),
  // and 32-bit quadrant (0b11) is always rejected by `DecodeRvc`.
  for (const uint16_t hw : {0x2000U, 0xA000U, 0x2002U, 0xA002U}) {
    EXPECT_EQ(prism::DecodeInstruction(hw, isa).op, RvOpcode::ILLEGAL);
  }
  EXPECT_FALSE(prism::DecodeRvc(0x0013U).has_value());

  // Legal RV64C HINT encodings (per RISC-V Spec Table 16.6 & riscv-tests rv64uc-p-rvc).
  EXPECT_EQ(prism::DecodeInstruction(0x0005U, isa).op, RvOpcode::ADDI);  // c.nop 1
  EXPECT_EQ(prism::DecodeInstruction(0x0081U, isa).op, RvOpcode::ADDI);  // c.addi x1, 0
  EXPECT_EQ(prism::DecodeInstruction(0x507DU, isa).op, RvOpcode::ADDI);  // c.li x0, -1
  EXPECT_EQ(prism::DecodeInstruction(0x6005U, isa).op, RvOpcode::LUI);   // c.lui x0, 1
  EXPECT_EQ(prism::DecodeInstruction(0x0016U, isa).op, RvOpcode::SLLI);  // c.slli x0, 5
  EXPECT_EQ(prism::DecodeInstruction(0x0082U, isa).op, RvOpcode::SLLI);  // c.slli x1, 0
  EXPECT_EQ(prism::DecodeInstruction(0x8001U, isa).op, RvOpcode::SRLI);  // c.srli x8, 0
  EXPECT_EQ(prism::DecodeInstruction(0x8401U, isa).op, RvOpcode::SRAI);  // c.srai x8, 0
  EXPECT_EQ(prism::DecodeInstruction(0x802AU, isa).op, RvOpcode::ADD);   // c.mv x0, x10
  EXPECT_EQ(prism::DecodeInstruction(0x902AU, isa).op, RvOpcode::ADD);   // c.add x0, x10
}

TEST(DecoderTest, IsaExtensionGatingAndDisjointTables) {
  // Disabling M turns `mul` into Illegal while preserving `raw` and `len == 4`.
  {
    IsaConfig no_m = DefaultRv64Isa();
    no_m.Disable(IsaExt::M);
    const uint32_t mul_word = EncodeR(0x01U, 12, 11, 0U, 10, 0x33U);
    const DecodedInst inst = prism::DecodeInstruction(mul_word, no_m);
    EXPECT_EQ(inst.op, RvOpcode::ILLEGAL);
    EXPECT_EQ(inst.len, 4U);
    EXPECT_EQ(inst.raw, mul_word);
  }

  // Disabling A turns `lr.d` into Illegal.
  {
    IsaConfig no_a = DefaultRv64Isa();
    no_a.Disable(IsaExt::A);
    const uint32_t lr_word = EncodeAmo(0x02U, true, false, 0, 11, 3U, 10);
    const DecodedInst inst = prism::DecodeInstruction(lr_word, no_a);
    EXPECT_EQ(inst.op, RvOpcode::ILLEGAL);
    EXPECT_EQ(inst.raw, lr_word);
  }

  // Disabling Zicsr / Zifencei gates CSR ops / FENCE.I.
  {
    IsaConfig no_csr = DefaultRv64Isa();
    no_csr.Disable(IsaExt::ZICSR);
    const uint32_t csrrw_word = EncodeI(0x300, 11, 1U, 10, 0x73U);
    EXPECT_EQ(prism::DecodeInstruction(csrrw_word, no_csr).op, RvOpcode::ILLEGAL);

    IsaConfig no_fencei = DefaultRv64Isa();
    no_fencei.Disable(IsaExt::ZIFENCEI);
    EXPECT_EQ(prism::DecodeInstruction(0x0000100FU, no_fencei).op, RvOpcode::ILLEGAL);
  }

  // Disabling C turns compressed instructions into Illegal with len == 2 and masked 16-bit raw.
  {
    IsaConfig no_c = DefaultRv64Isa();
    no_c.Disable(IsaExt::C);
    const DecodedInst inst = prism::DecodeInstruction(0xBEEF157DU, no_c);  // c.addi x10, -1
    EXPECT_EQ(inst.op, RvOpcode::ILLEGAL);
    EXPECT_EQ(inst.len, 2U);
    EXPECT_EQ(inst.raw, 0x157DU);
  }

  // Disabling base `I` rejects both 32-bit and compressed `I` instructions, and `decode_rv32`
  // rejects 16-bit parcels directly.
  {
    IsaConfig only_c;
    only_c.Enable(IsaExt::C);
    EXPECT_EQ(prism::DecodeInstruction(EncodeI(1, 0, 0U, 1, 0x13U), only_c).op, RvOpcode::ILLEGAL);
    const DecodedInst c_nop = prism::DecodeInstruction(0x0001U, only_c);
    EXPECT_EQ(c_nop.op, RvOpcode::ILLEGAL);
    EXPECT_EQ(c_nop.len, 2U);
    EXPECT_EQ(c_nop.raw, 0x0001U);

    const DecodedInst non32 = prism::DecodeRv32(0x0001U);
    EXPECT_EQ(non32.op, RvOpcode::ILLEGAL);
    EXPECT_EQ(non32.len, 4U);
  }

  EXPECT_EQ(prism::RvOpcodeName(RvOpcode::ILLEGAL), "illegal");
  EXPECT_EQ(prism::RvOpcodeName(RvOpcode::SFENCE_VMA), "sfence.vma");
  EXPECT_EQ(prism::RvOpcodeName(static_cast<RvOpcode>(9999)), "unknown");
  EXPECT_EQ(prism::InstGroupName(InstGroup::PRIV), "priv");

  // Verify every entry in `kAllDecodeEntries` is well-formed and pairwise disjoint.
  EXPECT_EQ(prism::kAllDecodeEntries.size(), 209U);
  for (size_t i = 0; i < prism::kAllDecodeEntries.size(); ++i) {
    const DecodeEntry& lhs = prism::kAllDecodeEntries[i];
    EXPECT_NE(lhs.mask, 0U);
    EXPECT_EQ(lhs.match & lhs.mask, lhs.match);
    EXPECT_EQ(lhs.match & 0x3U, 0x3U);
    for (size_t j = i + 1; j < prism::kAllDecodeEntries.size(); ++j) {
      const DecodeEntry& rhs = prism::kAllDecodeEntries[j];
      const uint32_t common_mask = lhs.mask & rhs.mask;
      EXPECT_NE((lhs.match ^ rhs.match) & common_mask, 0U)
          << "Decode table overlap at indices " << i << " and " << j;
    }
  }
}

TEST(DecoderTest, DecodeRvfAll30InstructionsAndReservedRejections) {
  const IsaConfig gc_isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const IsaConfig no_f_isa = DefaultRv64Isa();

  // FLW / FSW.
  const DecodedInst flw = prism::DecodeInstruction(EncodeI(-16, 10, 2U, 3, 0x07U), gc_isa);
  EXPECT_EQ(flw.op, RvOpcode::FLW);
  EXPECT_EQ(flw.group, InstGroup::RVF);
  EXPECT_EQ(flw.ext, IsaExt::F);
  EXPECT_EQ(flw.rd, 3U);
  EXPECT_EQ(flw.rs1, 10U);
  EXPECT_EQ(flw.imm, -16);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(-16, 10, 2U, 3, 0x07U), no_f_isa).op,
            RvOpcode::ILLEGAL);

  const DecodedInst fsw = prism::DecodeInstruction(EncodeS(24, 4, 10, 2U, 0x27U), gc_isa);
  EXPECT_EQ(fsw.op, RvOpcode::FSW);
  EXPECT_EQ(fsw.group, InstGroup::RVF);
  EXPECT_EQ(fsw.rs1, 10U);
  EXPECT_EQ(fsw.rs2, 4U);
  EXPECT_EQ(fsw.imm, 24);

  // 4 R4-type single-precision FMAs (`fmt == 0`).
  const std::array<std::pair<uint32_t, RvOpcode>, 4> fma_s = {{
      {0x43U, RvOpcode::FMADD_S},
      {0x47U, RvOpcode::FMSUB_S},
      {0x4BU, RvOpcode::FNMSUB_S},
      {0x4FU, RvOpcode::FNMADD_S},
  }};
  for (const auto& [opc, expected_op] : fma_s) {
    const DecodedInst inst = prism::DecodeInstruction(EncodeR4(7, 0U, 6, 5, 4U, 3, opc), gc_isa);
    EXPECT_EQ(inst.op, expected_op);
    EXPECT_EQ(inst.group, InstGroup::RVF);
    EXPECT_EQ(inst.rd, 3U);
    EXPECT_EQ(inst.rs1, 5U);
    EXPECT_EQ(inst.rs2, 6U);
    EXPECT_EQ(inst.rs3, 7U);
    EXPECT_EQ(inst.rm, 4U);
  }

  // All remaining 24 OP-FP single-precision opcodes.
  struct FpOpCase {
    uint32_t funct7;
    uint32_t rs2;
    uint32_t funct3;
    RvOpcode op;
  };
  const std::array<FpOpCase, 24> rvf_ops = {{
      {0x00U, 2, 7U, RvOpcode::FADD_S},    {0x04U, 2, 7U, RvOpcode::FSUB_S},
      {0x08U, 2, 7U, RvOpcode::FMUL_S},    {0x0CU, 2, 7U, RvOpcode::FDIV_S},
      {0x2CU, 0, 7U, RvOpcode::FSQRT_S},   {0x10U, 2, 0U, RvOpcode::FSGNJ_S},
      {0x10U, 2, 1U, RvOpcode::FSGNJN_S},  {0x10U, 2, 2U, RvOpcode::FSGNJX_S},
      {0x14U, 2, 0U, RvOpcode::FMIN_S},    {0x14U, 2, 1U, RvOpcode::FMAX_S},
      {0x60U, 0, 7U, RvOpcode::FCVT_W_S},  {0x60U, 1, 7U, RvOpcode::FCVT_WU_S},
      {0x60U, 2, 7U, RvOpcode::FCVT_L_S},  {0x60U, 3, 7U, RvOpcode::FCVT_LU_S},
      {0x70U, 0, 0U, RvOpcode::FMV_X_W},   {0x70U, 0, 1U, RvOpcode::FCLASS_S},
      {0x50U, 2, 2U, RvOpcode::FEQ_S},     {0x50U, 2, 1U, RvOpcode::FLT_S},
      {0x50U, 2, 0U, RvOpcode::FLE_S},     {0x68U, 0, 7U, RvOpcode::FCVT_S_W},
      {0x68U, 1, 7U, RvOpcode::FCVT_S_WU}, {0x68U, 2, 7U, RvOpcode::FCVT_S_L},
      {0x68U, 3, 7U, RvOpcode::FCVT_S_LU}, {0x78U, 0, 0U, RvOpcode::FMV_W_X},
  }};
  for (const auto& c : rvf_ops) {
    const uint32_t word = EncodeR(c.funct7, c.rs2, 5, c.funct3, 3, 0x53U);
    const DecodedInst inst = prism::DecodeInstruction(word, gc_isa);
    EXPECT_EQ(inst.op, c.op);
    EXPECT_EQ(inst.group, InstGroup::RVF);
    EXPECT_EQ(inst.ext, IsaExt::F);
    EXPECT_EQ(inst.rd, 3U);
    EXPECT_EQ(inst.rs1, 5U);
    EXPECT_EQ(prism::DecodeInstruction(word, no_f_isa).op, RvOpcode::ILLEGAL);
  }

  // Reserved `rs2` and `funct3` rejections.
  EXPECT_EQ(prism::DecodeInstruction(EncodeR(0x2CU, 1, 5, 0U, 3, 0x53U), gc_isa).op,
            RvOpcode::ILLEGAL);  // FSQRT.S with rs2 != 0
  EXPECT_EQ(prism::DecodeInstruction(EncodeR(0x70U, 1, 5, 0U, 3, 0x53U), gc_isa).op,
            RvOpcode::ILLEGAL);  // FMV.X.W with rs2 != 0
  EXPECT_EQ(prism::DecodeInstruction(EncodeR(0x70U, 0, 5, 2U, 3, 0x53U), gc_isa).op,
            RvOpcode::ILLEGAL);  // FMV/FCLASS reserved funct3=2
  EXPECT_EQ(prism::DecodeInstruction(EncodeR(0x14U, 2, 5, 2U, 3, 0x53U), gc_isa).op,
            RvOpcode::ILLEGAL);  // FMIN/FMAX reserved funct3=2
  EXPECT_EQ(prism::DecodeInstruction(EncodeR(0x10U, 2, 5, 3U, 3, 0x53U), gc_isa).op,
            RvOpcode::ILLEGAL);  // FSGNJ reserved funct3=3
  EXPECT_EQ(prism::DecodeInstruction(EncodeR(0x50U, 2, 5, 3U, 3, 0x53U), gc_isa).op,
            RvOpcode::ILLEGAL);  // FEQ/FLT/FLE reserved funct3=3
}

TEST(DecoderTest, DecodeRvdAll32InstructionsAndRvcFpGating) {
  const IsaConfig gc_isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const IsaConfig only_f_isa = IsaConfig::Parse("rv64imafc_zicsr").Value();

  // FLD / FSD.
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(32, 10, 3U, 8, 0x07U), gc_isa).op, RvOpcode::FLD);
  EXPECT_EQ(prism::DecodeInstruction(EncodeS(40, 8, 10, 3U, 0x27U), gc_isa).op, RvOpcode::FSD);
  EXPECT_EQ(prism::DecodeInstruction(EncodeI(32, 10, 3U, 8, 0x07U), only_f_isa).op,
            RvOpcode::ILLEGAL);

  // 4 R4-type double-precision FMAs (`fmt == 1`).
  const std::array<std::pair<uint32_t, RvOpcode>, 4> fma_d = {{
      {0x43U, RvOpcode::FMADD_D},
      {0x47U, RvOpcode::FMSUB_D},
      {0x4BU, RvOpcode::FNMSUB_D},
      {0x4FU, RvOpcode::FNMADD_D},
  }};
  for (const auto& [opc, expected_op] : fma_d) {
    const uint32_t word = EncodeR4(9, 1U, 6, 5, 2U, 3, opc);
    const DecodedInst inst = prism::DecodeInstruction(word, gc_isa);
    EXPECT_EQ(inst.op, expected_op);
    EXPECT_EQ(inst.group, InstGroup::RVD);
    EXPECT_EQ(inst.ext, IsaExt::D);
    EXPECT_EQ(inst.rs3, 9U);
    EXPECT_EQ(inst.rm, 2U);
    EXPECT_EQ(prism::DecodeInstruction(word, only_f_isa).op, RvOpcode::ILLEGAL);
  }

  // All remaining 26 OP-FP double-precision opcodes (including `FCVT.S.D` / `FCVT.D.S`).
  struct FpOpCase {
    uint32_t funct7;
    uint32_t rs2;
    uint32_t funct3;
    RvOpcode op;
  };
  const std::array<FpOpCase, 26> rvd_ops = {{
      {0x01U, 2, 7U, RvOpcode::FADD_D},    {0x05U, 2, 7U, RvOpcode::FSUB_D},
      {0x09U, 2, 7U, RvOpcode::FMUL_D},    {0x0DU, 2, 7U, RvOpcode::FDIV_D},
      {0x2DU, 0, 7U, RvOpcode::FSQRT_D},   {0x11U, 2, 0U, RvOpcode::FSGNJ_D},
      {0x11U, 2, 1U, RvOpcode::FSGNJN_D},  {0x11U, 2, 2U, RvOpcode::FSGNJX_D},
      {0x15U, 2, 0U, RvOpcode::FMIN_D},    {0x15U, 2, 1U, RvOpcode::FMAX_D},
      {0x20U, 1, 7U, RvOpcode::FCVT_S_D},  {0x21U, 0, 7U, RvOpcode::FCVT_D_S},
      {0x61U, 0, 7U, RvOpcode::FCVT_W_D},  {0x61U, 1, 7U, RvOpcode::FCVT_WU_D},
      {0x61U, 2, 7U, RvOpcode::FCVT_L_D},  {0x61U, 3, 7U, RvOpcode::FCVT_LU_D},
      {0x71U, 0, 0U, RvOpcode::FMV_X_D},   {0x71U, 0, 1U, RvOpcode::FCLASS_D},
      {0x51U, 2, 2U, RvOpcode::FEQ_D},     {0x51U, 2, 1U, RvOpcode::FLT_D},
      {0x51U, 2, 0U, RvOpcode::FLE_D},     {0x69U, 0, 7U, RvOpcode::FCVT_D_W},
      {0x69U, 1, 7U, RvOpcode::FCVT_D_WU}, {0x69U, 2, 7U, RvOpcode::FCVT_D_L},
      {0x69U, 3, 7U, RvOpcode::FCVT_D_LU}, {0x79U, 0, 0U, RvOpcode::FMV_D_X},
  }};
  for (const auto& c : rvd_ops) {
    const uint32_t word = EncodeR(c.funct7, c.rs2, 5, c.funct3, 3, 0x53U);
    const DecodedInst inst = prism::DecodeInstruction(word, gc_isa);
    EXPECT_EQ(inst.op, c.op);
    EXPECT_EQ(inst.group, InstGroup::RVD);
    EXPECT_EQ(inst.ext, IsaExt::D);
    EXPECT_EQ(prism::DecodeInstruction(word, only_f_isa).op, RvOpcode::ILLEGAL);
  }

  // RV64C FP compressed ops: `C.FLD`, `C.FSD`, `C.FLDSP` (including `rd == 0` / `f0`!),
  // `C.FSDSP`. c.fld f9, 248(x10): funct3=001, uimm[5:3]=111, rs1'=2(x10), uimm[7:6]=11,
  // rd'=1(f9), op=00 -> 0x3D64
  const DecodedInst cfld = prism::DecodeInstruction(0x3D64U, gc_isa);
  EXPECT_EQ(cfld.op, RvOpcode::FLD);
  EXPECT_EQ(cfld.group, InstGroup::RVD);
  EXPECT_EQ(cfld.ext, IsaExt::D);
  EXPECT_EQ(cfld.len, 2U);
  EXPECT_TRUE(cfld.is_compressed);
  EXPECT_EQ(cfld.rd, 9U);
  EXPECT_EQ(cfld.rs1, 10U);
  EXPECT_EQ(cfld.imm, 248);

  // c.fsd f9, 248(x10): funct3=101 -> 0xBD64
  const DecodedInst cfsd = prism::DecodeInstruction(0xBD64U, gc_isa);
  EXPECT_EQ(cfsd.op, RvOpcode::FSD);
  EXPECT_EQ(cfsd.rs1, 10U);
  EXPECT_EQ(cfsd.rs2, 9U);
  EXPECT_EQ(cfsd.imm, 248);

  // c.fldsp f0, 504(sp): funct3=001, bit12=1, rd=0 (LEGAL for FP!), uimm[4:3|8:6]=11111, op=10 ->
  // 0x307E
  const DecodedInst cfldsp = prism::DecodeInstruction(0x307EU, gc_isa);
  EXPECT_EQ(cfldsp.op, RvOpcode::FLD);
  EXPECT_EQ(cfldsp.rd, 0U);
  EXPECT_EQ(cfldsp.rs1, 2U);
  EXPECT_EQ(cfldsp.imm, 504);

  // c.fsdsp f31, 504(sp): funct3=101, uimm[5:3|8:6]=111111, rs2=31, op=10 -> 0xBFFE
  const DecodedInst cfsdsp = prism::DecodeInstruction(0xBFFEU, gc_isa);
  EXPECT_EQ(cfsdsp.op, RvOpcode::FSD);
  EXPECT_EQ(cfsdsp.rs1, 2U);
  EXPECT_EQ(cfsdsp.rs2, 31U);
  EXPECT_EQ(cfsdsp.imm, 504);

  // All 4 compressed FP ops MUST decode as `ILLEGAL` under `rv64imafc` (`C+F` without `D`).
  for (const uint16_t hw : {0x3D64U, 0xBD64U, 0x307EU, 0xBFFEU}) {
    EXPECT_EQ(prism::DecodeInstruction(hw, only_f_isa).op, RvOpcode::ILLEGAL);
  }
}

TEST(DecoderTest, MajorOpcodeBucketsMatchEveryTableEntryAndPriority) {
  // 1. Every entry in `kAllDecodeEntries` must fix bits [6:0] with
  //    `(match & 0x3) == 0x3` and resolve identically via `DecodeRv32`.
  EXPECT_EQ(prism::kAllDecodeEntries.size(), 209U);
  for (const DecodeEntry& entry : prism::kAllDecodeEntries) {
    EXPECT_EQ(entry.mask & 0x7FU, 0x7FU);
    EXPECT_EQ(entry.match & 0x3U, 0x3U);

    // Canonical word with all unmasked operand bits zeroed (`entry.match`)
    // and a second word with unmasked bits set to alternating 1s must both
    // resolve to `entry.op` (checking priority / non-overlap).
    const DecodedInst lo = prism::DecodeRv32(entry.match);
    EXPECT_EQ(lo.op, entry.op);
    EXPECT_EQ(lo.group, entry.group);
    EXPECT_EQ(lo.ext, entry.ext);

    const uint32_t hi_word = entry.match | (~entry.mask & 0xAAAA'AAAAU);
    const DecodedInst hi = prism::DecodeRv32(hi_word);
    EXPECT_EQ(hi.op, entry.op);
  }

  // 2. Illegal words across all 32 5-bit major opcodes (`(word >> 2) & 0x1F`)
  //    must match a reference linear scan over `kAllDecodeEntries` (including
  //    all completely unallocated major opcodes and reserved funct3/funct7
  //    combos).
  auto reference_decode = [&](uint32_t word) -> RvOpcode {
    if ((word & 0x3U) != 0x3U) {
      return RvOpcode::ILLEGAL;
    }
    for (const DecodeEntry& entry : prism::kAllDecodeEntries) {
      if ((word & entry.mask) == entry.match) {
        return entry.op;
      }
    }
    return RvOpcode::ILLEGAL;
  };

  for (uint32_t major = 0; major < 32U; ++major) {
    const uint32_t opcode7 = (major << 2) | 0x3U;
    // Probe all 8 funct3 values combined with 4 diverse upper-bit patterns.
    for (uint32_t funct3 = 0; funct3 < 8U; ++funct3) {
      for (const uint32_t upper : {0x0000'0000U, 0xFE00'0000U, 0xFFFF'8000U, 0x5555'0000U}) {
        const uint32_t word = upper | (funct3 << 12) | opcode7;
        EXPECT_EQ(prism::DecodeRv32(word).op, reference_decode(word))
            << "Mismatch for word=0x" << std::hex << word;
      }
    }
  }

  // Non-32-bit low bits (`(word & 0x3) != 0x3`) always decode as ILLEGAL.
  for (uint32_t low = 0; low < 3U; ++low) {
    EXPECT_EQ(prism::DecodeRv32(0x0000'0010U | low).op, RvOpcode::ILLEGAL);
  }
}

TEST(DecoderTest, DecodeRvbAll43InstructionsGatingAndRv32Rejections) {
  const IsaConfig full_b = IsaConfig::Parse("rv64gc_zba_zbb_zbc_zbs_zicntr_sstc").Value();
  const IsaConfig base_gc = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const IsaConfig only_zba = IsaConfig::Parse("rv64i_zba").Value();
  const IsaConfig only_zbb = IsaConfig::Parse("rv64i_zbb").Value();
  const IsaConfig only_zbc = IsaConfig::Parse("rv64i_zbc").Value();
  const IsaConfig only_zbs = IsaConfig::Parse("rv64i_zbs").Value();

  auto only_ext_isa = [&](IsaExt ext) -> const IsaConfig& {
    switch (ext) {
      case IsaExt::ZBA:
        return only_zba;
      case IsaExt::ZBB:
        return only_zbb;
      case IsaExt::ZBC:
        return only_zbc;
      case IsaExt::ZBS:
        return only_zbs;
      default:
        return base_gc;
    }
  };

  // Every `InstGroup::RVB` entry in `kAllDecodeEntries` must decode cleanly
  // with its own sub-extension, carry `InstGroup::RVB`, and trap as `ILLEGAL`
  // when its extension is disabled.
  size_t rvb_count = 0;
  for (const DecodeEntry& entry : prism::kAllDecodeEntries) {
    if (entry.group != InstGroup::RVB) {
      continue;
    }
    ++rvb_count;

    // Populate realistic `rd = 3`, `rs1 = 5`, plus `rs2 = 7` or shamt where unmasked.
    uint32_t word = entry.match | (3U << 7) | (5U << 15);
    if ((entry.mask & (0x1FU << 20)) == 0U) {
      word |= (7U << 20);
    }
    if ((entry.mask & (1U << 25)) == 0U) {
      word |= (1U << 25);  // Exercise 6-bit shamt bit 5 (`shamt = 39`) on `I_SHAMT6` ops.
    }

    const DecodedInst full = prism::DecodeInstruction(word, full_b);
    EXPECT_EQ(full.op, entry.op) << prism::RvOpcodeName(entry.op);
    EXPECT_EQ(full.group, InstGroup::RVB);
    EXPECT_EQ(full.ext, entry.ext);
    EXPECT_EQ(full.rd, 3U);
    EXPECT_EQ(full.rs1, 5U);
    if (entry.format == prism::InstFormat::I_SHAMT6) {
      EXPECT_EQ(full.imm, 39);
    } else if (entry.format == prism::InstFormat::I_SHAMT5) {
      EXPECT_EQ(full.imm, 7);
    }

    EXPECT_EQ(prism::DecodeInstruction(word, only_ext_isa(entry.ext)).op, entry.op);
    EXPECT_EQ(prism::DecodeInstruction(word, base_gc).op, RvOpcode::ILLEGAL);
  }
  EXPECT_EQ(rvb_count, 43U);

  // RV32-only encodings MUST remain illegal on RV64 even when `Zbb` is enabled:
  //   - RV32 `zext.h` uses OP (`0x33`) instead of OP-32 (`0x3B`).
  //   - RV32 `rev8` uses `imm12 = 0x698` instead of RV64 `0x6B8`.
  //   - `roriw` with bit 25 set (`shamt >= 32`) is reserved on RV64.
  EXPECT_EQ(prism::DecodeInstruction(0x08004033U | (3U << 7) | (5U << 15), full_b).op,
            RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(0x69805013U | (3U << 7) | (5U << 15), full_b).op,
            RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(0x6200501BU | (3U << 7) | (5U << 15), full_b).op,
            RvOpcode::ILLEGAL);
  // Unary Zbb encodings with non-zero reserved `rs2` bits must also reject.
  EXPECT_EQ(prism::DecodeInstruction(0x60301013U | (3U << 7) | (5U << 15), full_b).op,
            RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(0x0810403BU | (3U << 7) | (5U << 15), full_b).op,
            RvOpcode::ILLEGAL);
}

TEST(DecoderTest, ZicondAndCmoExtensionsDecodeAndGateCleanly) {
  const IsaConfig base_gc = IsaConfig::Parse("rv64gc").Value();
  const IsaConfig zicond_isa = IsaConfig::Parse("rv64gc_zicond").Value();
  const IsaConfig zicboz_isa = IsaConfig::Parse("rv64gc_zicboz").Value();
  const IsaConfig zicbom_isa = IsaConfig::Parse("rv64gc_zicbom").Value();

  // `czero.eqz x3, x5, x6` and `czero.nez x3, x5, x6`.
  const uint32_t czero_eqz = 0x0E005033U | (3U << 7) | (5U << 15) | (6U << 20);
  const uint32_t czero_nez = 0x0E007033U | (3U << 7) | (5U << 15) | (6U << 20);

  const DecodedInst d_eqz = prism::DecodeInstruction(czero_eqz, zicond_isa);
  EXPECT_EQ(d_eqz.op, RvOpcode::CZERO_EQZ);
  EXPECT_EQ(d_eqz.group, InstGroup::RVI);
  EXPECT_EQ(d_eqz.ext, IsaExt::ZICOND);
  EXPECT_EQ(d_eqz.rd, 3U);
  EXPECT_EQ(d_eqz.rs1, 5U);
  EXPECT_EQ(d_eqz.rs2, 6U);
  EXPECT_EQ(prism::DecodeInstruction(czero_eqz, base_gc).op, RvOpcode::ILLEGAL);

  const DecodedInst d_nez = prism::DecodeInstruction(czero_nez, zicond_isa);
  EXPECT_EQ(d_nez.op, RvOpcode::CZERO_NEZ);
  EXPECT_EQ(d_nez.rd, 3U);
  EXPECT_EQ(d_nez.rs1, 5U);
  EXPECT_EQ(d_nez.rs2, 6U);
  EXPECT_EQ(prism::DecodeInstruction(czero_nez, base_gc).op, RvOpcode::ILLEGAL);

  // `cbo.inval/clean/flush/zero 0(x9)`.
  const uint32_t cbo_inval = 0x0000200FU | (9U << 15);
  const uint32_t cbo_clean = 0x0010200FU | (9U << 15);
  const uint32_t cbo_flush = 0x0020200FU | (9U << 15);
  const uint32_t cbo_zero = 0x0040200FU | (9U << 15);

  EXPECT_EQ(prism::DecodeInstruction(cbo_inval, zicbom_isa).op, RvOpcode::CBO_INVAL);
  EXPECT_EQ(prism::DecodeInstruction(cbo_inval, zicbom_isa).rs1, 9U);
  EXPECT_EQ(prism::DecodeInstruction(cbo_clean, zicbom_isa).op, RvOpcode::CBO_CLEAN);
  EXPECT_EQ(prism::DecodeInstruction(cbo_flush, zicbom_isa).op, RvOpcode::CBO_FLUSH);
  EXPECT_EQ(prism::DecodeInstruction(cbo_inval, zicboz_isa).op, RvOpcode::ILLEGAL);

  const DecodedInst d_zero = prism::DecodeInstruction(cbo_zero, zicboz_isa);
  EXPECT_EQ(d_zero.op, RvOpcode::CBO_ZERO);
  EXPECT_EQ(d_zero.group, InstGroup::PRIV);
  EXPECT_EQ(d_zero.ext, IsaExt::ZICBOZ);
  EXPECT_EQ(d_zero.rs1, 9U);
  EXPECT_EQ(prism::DecodeInstruction(cbo_zero, zicbom_isa).op, RvOpcode::ILLEGAL);

  // Non-zero `rd` or reserved `imm12 = 0x003` must trap as illegal instruction.
  EXPECT_EQ(prism::DecodeInstruction(cbo_zero | (1U << 7), zicboz_isa).op, RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(cbo_inval | (2U << 7), zicbom_isa).op, RvOpcode::ILLEGAL);
  EXPECT_EQ(prism::DecodeInstruction(0x0030200FU | (9U << 15), zicboz_isa).op, RvOpcode::ILLEGAL);
}

TEST(DecoderTest, GeneratedTestAsmEncodersRoundTripAcrossAllFormats) {
  const IsaConfig full_isa =
      IsaConfig::Parse("rv64gc_zba_zbb_zbc_zbs_zicond_zicbom_zicboz_zicntr_sstc").Value();

  // `R` (binary): `add x3, x5, x6`.
  {
    const DecodedInst inst = prism::DecodeInstruction(Add(3, 5, 6), full_isa);
    EXPECT_EQ(inst.op, RvOpcode::ADD);
    EXPECT_EQ(inst.rd, 3U);
    EXPECT_EQ(inst.rs1, 5U);
    EXPECT_EQ(inst.rs2, 6U);
  }

  // `R` (unary, fixed `rs2`): `clz x4, x7` and `fmv.x.w x8, f9`.
  {
    const DecodedInst clz = prism::DecodeInstruction(Clz(4, 7), full_isa);
    EXPECT_EQ(clz.op, RvOpcode::CLZ);
    EXPECT_EQ(clz.rd, 4U);
    EXPECT_EQ(clz.rs1, 7U);

    const DecodedInst fmv = prism::DecodeInstruction(FmvXW(8, 9), full_isa);
    EXPECT_EQ(fmv.op, RvOpcode::FMV_X_W);
    EXPECT_EQ(fmv.rd, 8U);
    EXPECT_EQ(fmv.rs1, 9U);
  }

  // `I` (standard with negative immediate): `addi x10, x11, -123`.
  {
    const DecodedInst inst = prism::DecodeInstruction(Addi(10, 11, -123), full_isa);
    EXPECT_EQ(inst.op, RvOpcode::ADDI);
    EXPECT_EQ(inst.rd, 10U);
    EXPECT_EQ(inst.rs1, 11U);
    EXPECT_EQ(inst.imm, -123);
  }

  // `I` (fixed `rd` and `imm12`): `cbo.zero 0(x12)`.
  {
    const DecodedInst inst = prism::DecodeInstruction(CboZero(12), full_isa);
    EXPECT_EQ(inst.op, RvOpcode::CBO_ZERO);
    EXPECT_EQ(inst.rd, 0U);
    EXPECT_EQ(inst.rs1, 12U);
  }

  // `I_SHAMT6`: `slli x13, x14, 45`.
  {
    const DecodedInst inst = prism::DecodeInstruction(Slli(13, 14, 45U), full_isa);
    EXPECT_EQ(inst.op, RvOpcode::SLLI);
    EXPECT_EQ(inst.rd, 13U);
    EXPECT_EQ(inst.rs1, 14U);
    EXPECT_EQ(inst.imm, 45);
  }

  // `I_SHAMT5`: `slliw x15, x16, 27`.
  {
    const DecodedInst inst = prism::DecodeInstruction(Slliw(15, 16, 27U), full_isa);
    EXPECT_EQ(inst.op, RvOpcode::SLLIW);
    EXPECT_EQ(inst.rd, 15U);
    EXPECT_EQ(inst.rs1, 16U);
    EXPECT_EQ(inst.imm, 27);
  }

  // `S` (with negative immediate): `sd x17, -48(x18)`.
  {
    const DecodedInst inst = prism::DecodeInstruction(Sd(17, 18, -48), full_isa);
    EXPECT_EQ(inst.op, RvOpcode::SD);
    EXPECT_EQ(inst.rs2, 17U);
    EXPECT_EQ(inst.rs1, 18U);
    EXPECT_EQ(inst.imm, -48);
  }

  // `B` (with negative offset): `beq x19, x20, -256`.
  {
    const DecodedInst inst = prism::DecodeInstruction(Beq(19, 20, -256), full_isa);
    EXPECT_EQ(inst.op, RvOpcode::BEQ);
    EXPECT_EQ(inst.rs1, 19U);
    EXPECT_EQ(inst.rs2, 20U);
    EXPECT_EQ(inst.imm, -256);
  }

  // `U`: `lui x21, 0x80001` and `auipc x22, 0x12345` (unshifted 20-bit immediates).
  {
    const DecodedInst lui = prism::DecodeInstruction(Lui(21, 0x80001U), full_isa);
    EXPECT_EQ(lui.op, RvOpcode::LUI);
    EXPECT_EQ(lui.rd, 21U);
    EXPECT_EQ(lui.imm, static_cast<int64_t>(0xFFFF'FFFF'8000'1000ULL));

    const DecodedInst auipc = prism::DecodeInstruction(Auipc(22, 0x12345U), full_isa);
    EXPECT_EQ(auipc.op, RvOpcode::AUIPC);
    EXPECT_EQ(auipc.rd, 22U);
    EXPECT_EQ(auipc.imm, 0x1234'5000LL);
  }

  // `J` (with negative offset): `jal x1, -2048`.
  {
    const DecodedInst inst = prism::DecodeInstruction(Jal(1, -2048), full_isa);
    EXPECT_EQ(inst.op, RvOpcode::JAL);
    EXPECT_EQ(inst.rd, 1U);
    EXPECT_EQ(inst.imm, -2048);
  }

  // `AMO`: `lr.d.aq x23, (x24)` and `amoadd.d.aqrl x25, x27, (x26)`.
  {
    const DecodedInst lr = prism::DecodeInstruction(LrD(23, 24, true, false), full_isa);
    EXPECT_EQ(lr.op, RvOpcode::LR_D);
    EXPECT_EQ(lr.rd, 23U);
    EXPECT_EQ(lr.rs1, 24U);
    EXPECT_EQ(lr.rs2, 0U);
    EXPECT_TRUE(lr.aq);
    EXPECT_FALSE(lr.rl);

    const DecodedInst amo = prism::DecodeInstruction(AmoaddD(25, 26, 27, true, true), full_isa);
    EXPECT_EQ(amo.op, RvOpcode::AMOADD_D);
    EXPECT_EQ(amo.rd, 25U);
    EXPECT_EQ(amo.rs1, 26U);
    EXPECT_EQ(amo.rs2, 27U);
    EXPECT_TRUE(amo.aq);
    EXPECT_TRUE(amo.rl);
  }

  // `CSR`: `csrrw x28, 0x305, x29` and `csrrwi x30, 0x340, 17`.
  {
    const DecodedInst csrrw = prism::DecodeInstruction(Csrrw(28, 0x305U, 29), full_isa);
    EXPECT_EQ(csrrw.op, RvOpcode::CSRRW);
    EXPECT_EQ(csrrw.rd, 28U);
    EXPECT_EQ(csrrw.imm, 0x305);
    EXPECT_EQ(csrrw.rs1, 29U);

    const DecodedInst csrrwi = prism::DecodeInstruction(Csrrwi(30, 0x340U, 17), full_isa);
    EXPECT_EQ(csrrwi.op, RvOpcode::CSRRWI);
    EXPECT_EQ(csrrwi.rd, 30U);
    EXPECT_EQ(csrrwi.imm, 0x340);
    EXPECT_EQ(csrrwi.rs1, 17U);
  }

  // `FENCE`: `fence` with explicit `pred`, `succ`, `fm` plus `FenceRwRw()`.
  {
    const DecodedInst fence = prism::DecodeInstruction(Fence(0x3U, 0x5U, 0x8U), full_isa);
    EXPECT_EQ(fence.op, RvOpcode::FENCE);
    EXPECT_EQ(fence.imm, 0x835);

    const DecodedInst rwrw = prism::DecodeInstruction(FenceRwRw(), full_isa);
    EXPECT_EQ(rwrw.op, RvOpcode::FENCE);
    EXPECT_EQ(rwrw.imm, 0x033);
  }

  // `RS1_RS2`: `sfence.vma x5, x6`.
  {
    const DecodedInst inst = prism::DecodeInstruction(SfenceVma(5, 6), full_isa);
    EXPECT_EQ(inst.op, RvOpcode::SFENCE_VMA);
    EXPECT_EQ(inst.rd, 0U);
    EXPECT_EQ(inst.rs1, 5U);
    EXPECT_EQ(inst.rs2, 6U);
  }

  // `R_RM` (binary & unary): `fadd.s f3, f4, f5, rdn` and `fsqrt.s f6, f7, rup`.
  {
    const DecodedInst fadd = prism::DecodeInstruction(FaddS(3, 4, 5, 2U), full_isa);
    EXPECT_EQ(fadd.op, RvOpcode::FADD_S);
    EXPECT_EQ(fadd.rd, 3U);
    EXPECT_EQ(fadd.rs1, 4U);
    EXPECT_EQ(fadd.rs2, 5U);
    EXPECT_EQ(fadd.rm, 2U);

    const DecodedInst fsqrt = prism::DecodeInstruction(FsqrtS(6, 7, 3U), full_isa);
    EXPECT_EQ(fsqrt.op, RvOpcode::FSQRT_S);
    EXPECT_EQ(fsqrt.rd, 6U);
    EXPECT_EQ(fsqrt.rs1, 7U);
    EXPECT_EQ(fsqrt.rm, 3U);
  }

  // `R4`: `fmadd.s f8, f9, f10, f11, rmm`.
  {
    const DecodedInst inst = prism::DecodeInstruction(FmaddS(8, 9, 10, 11, 4U), full_isa);
    EXPECT_EQ(inst.op, RvOpcode::FMADD_S);
    EXPECT_EQ(inst.rd, 8U);
    EXPECT_EQ(inst.rs1, 9U);
    EXPECT_EQ(inst.rs2, 10U);
    EXPECT_EQ(inst.rs3, 11U);
    EXPECT_EQ(inst.rm, 4U);
  }

  // `NONE`: `ecall` and `Nop()`.
  {
    const DecodedInst ecall = prism::DecodeInstruction(Ecall(), full_isa);
    EXPECT_EQ(ecall.op, RvOpcode::ECALL);
    EXPECT_EQ(ecall.rd, 0U);
    EXPECT_EQ(ecall.rs1, 0U);
    EXPECT_EQ(ecall.rs2, 0U);

    const DecodedInst nop = prism::DecodeInstruction(Nop(), full_isa);
    EXPECT_EQ(nop.op, RvOpcode::ADDI);
    EXPECT_EQ(nop.rd, 0U);
    EXPECT_EQ(nop.rs1, 0U);
    EXPECT_EQ(nop.imm, 0);
  }

  // Out-of-range `RvOpcode` boundary check (`kRvOpcodeCount` -> `"unknown"`).
  EXPECT_EQ(prism::RvOpcodeName(static_cast<RvOpcode>(prism::kRvOpcodeCount)), "unknown");
}

}  // namespace
