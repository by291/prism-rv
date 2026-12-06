#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include "core/isa_config.hpp"
#include "frontend/decode_table.hpp"
#include "frontend/decoded_inst.hpp"
#include "frontend/rvc_decoder.hpp"

namespace {

using prism::DecodedInst;
using prism::DecodeEntry;
using prism::InstGroup;
using prism::IsaConfig;
using prism::IsaExt;
using prism::RegIdx;
using prism::RvOpcode;

constexpr uint32_t encode_r(uint32_t funct7, RegIdx rs2, RegIdx rs1, uint32_t funct3, RegIdx rd,
                            uint32_t opcode) {
    return ((funct7 & 0x7FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
           (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) |
           (opcode & 0x7FU);
}

constexpr uint32_t encode_i(int32_t imm12, RegIdx rs1, uint32_t funct3, RegIdx rd,
                            uint32_t opcode) {
    return ((static_cast<uint32_t>(imm12) & 0xFFFU) << 20) | (uint32_t{rs1 & 0x1FU} << 15) |
           ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t encode_s(int32_t imm12, RegIdx rs2, RegIdx rs1, uint32_t funct3,
                            uint32_t opcode) {
    const uint32_t u = static_cast<uint32_t>(imm12);
    return (((u >> 5) & 0x7FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
           (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | ((u & 0x1FU) << 7) |
           (opcode & 0x7FU);
}

constexpr uint32_t encode_b(int32_t imm13, RegIdx rs2, RegIdx rs1, uint32_t funct3,
                            uint32_t opcode) {
    const uint32_t u = static_cast<uint32_t>(imm13);
    return (((u >> 12) & 1U) << 31) | (((u >> 5) & 0x3FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
           (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | (((u >> 1) & 0xFU) << 8) |
           (((u >> 11) & 1U) << 7) | (opcode & 0x7FU);
}

constexpr uint32_t encode_u(uint32_t imm20, RegIdx rd, uint32_t opcode) {
    return ((imm20 & 0xFFFFFU) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t encode_j(int32_t imm21, RegIdx rd, uint32_t opcode) {
    const uint32_t u = static_cast<uint32_t>(imm21);
    return (((u >> 20) & 1U) << 31) | (((u >> 1) & 0x3FFU) << 21) | (((u >> 11) & 1U) << 20) |
           (((u >> 12) & 0xFFU) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t encode_amo(uint32_t funct5, bool aq, bool rl, RegIdx rs2, RegIdx rs1,
                              uint32_t funct3, RegIdx rd) {
    return ((funct5 & 0x1FU) << 27) | (uint32_t{aq ? 1U : 0U} << 26) |
           (uint32_t{rl ? 1U : 0U} << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
           (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) |
           0x2FU;
}

IsaConfig default_rv64_isa() {
    return IsaConfig::parse("rv64imac_zicsr_zifencei_zicntr_sstc");
}

TEST(DecoderTest, Rv64iUpperJumpsBranchesLoadsStoresAluAndFence) {
    const IsaConfig isa = default_rv64_isa();

    // LUI x5, 0x80000 -> sign-extended 64-bit upper immediate.
    {
        const uint32_t w = encode_u(0x80000U, 5, 0x37U);
        const DecodedInst inst = prism::decode_instruction(w, isa);
        EXPECT_EQ(inst.op, RvOpcode::Lui);
        EXPECT_EQ(inst.group, InstGroup::Rvi);
        EXPECT_EQ(inst.ext, IsaExt::I);
        EXPECT_EQ(inst.len, 4U);
        EXPECT_FALSE(inst.is_compressed);
        EXPECT_EQ(inst.rd, 5U);
        EXPECT_EQ(inst.imm, static_cast<int64_t>(0xFFFFFFFF80000000ULL));
        EXPECT_EQ(inst.raw, w);
    }

    // AUIPC x10, 0x12345.
    {
        const uint32_t w = encode_u(0x12345U, 10, 0x17U);
        const DecodedInst inst = prism::decode_instruction(w, isa);
        EXPECT_EQ(inst.op, RvOpcode::Auipc);
        EXPECT_EQ(inst.group, InstGroup::Rvi);
        EXPECT_EQ(inst.ext, IsaExt::I);
        EXPECT_EQ(inst.rd, 10U);
        EXPECT_EQ(inst.imm, 0x12345000LL);
    }

    // JAL x1, -16 & JAL x0, +0x1234.
    {
        const DecodedInst jal_neg = prism::decode_instruction(encode_j(-16, 1, 0x6FU), isa);
        EXPECT_EQ(jal_neg.op, RvOpcode::Jal);
        EXPECT_EQ(jal_neg.rd, 1U);
        EXPECT_EQ(jal_neg.imm, -16);

        const DecodedInst jal_pos = prism::decode_instruction(encode_j(0x1234, 0, 0x6FU), isa);
        EXPECT_EQ(jal_pos.op, RvOpcode::Jal);
        EXPECT_EQ(jal_pos.rd, 0U);
        EXPECT_EQ(jal_pos.imm, 0x1234);
    }

    // JALR x1, -4(x10), plus invalid funct3 != 0 rejected.
    {
        const DecodedInst jalr = prism::decode_instruction(encode_i(-4, 10, 0, 1, 0x67U), isa);
        EXPECT_EQ(jalr.op, RvOpcode::Jalr);
        EXPECT_EQ(jalr.rd, 1U);
        EXPECT_EQ(jalr.rs1, 10U);
        EXPECT_EQ(jalr.imm, -4);

        const DecodedInst bad_jalr = prism::decode_instruction(encode_i(0, 10, 1, 1, 0x67U), isa);
        EXPECT_EQ(bad_jalr.op, RvOpcode::Illegal);
    }

    // All 6 B-type branches.
    struct BranchCase {
        uint32_t funct3;
        RvOpcode op;
        int32_t offset;
    };
    const std::array<BranchCase, 6> branches = {{
        {0U, RvOpcode::Beq, -8},
        {1U, RvOpcode::Bne, 12},
        {4U, RvOpcode::Blt, -4096},
        {5U, RvOpcode::Bge, 4094},
        {6U, RvOpcode::Bltu, 256},
        {7U, RvOpcode::Bgeu, -128},
    }};
    for (const auto& bc : branches) {
        const DecodedInst inst =
            prism::decode_instruction(encode_b(bc.offset, 12, 11, bc.funct3, 0x63U), isa);
        EXPECT_EQ(inst.op, bc.op);
        EXPECT_EQ(inst.group, InstGroup::Rvi);
        EXPECT_EQ(inst.rs1, 11U);
        EXPECT_EQ(inst.rs2, 12U);
        EXPECT_EQ(inst.imm, bc.offset);
    }
    EXPECT_EQ(prism::decode_instruction(encode_b(4, 1, 2, 2U, 0x63U), isa).op, RvOpcode::Illegal);

    // All 7 loads + funct3=7 illegal.
    struct LoadCase {
        uint32_t funct3;
        RvOpcode op;
    };
    const std::array<LoadCase, 7> loads = {{
        {0U, RvOpcode::Lb},
        {1U, RvOpcode::Lh},
        {2U, RvOpcode::Lw},
        {3U, RvOpcode::Ld},
        {4U, RvOpcode::Lbu},
        {5U, RvOpcode::Lhu},
        {6U, RvOpcode::Lwu},
    }};
    for (const auto& lc : loads) {
        const DecodedInst inst =
            prism::decode_instruction(encode_i(-24, 2, lc.funct3, 15, 0x03U), isa);
        EXPECT_EQ(inst.op, lc.op);
        EXPECT_EQ(inst.rd, 15U);
        EXPECT_EQ(inst.rs1, 2U);
        EXPECT_EQ(inst.imm, -24);
    }
    EXPECT_EQ(prism::decode_instruction(encode_i(0, 2, 7U, 15, 0x03U), isa).op, RvOpcode::Illegal);

    // All 4 stores + funct3=4 illegal.
    struct StoreCase {
        uint32_t funct3;
        RvOpcode op;
    };
    const std::array<StoreCase, 4> stores = {{
        {0U, RvOpcode::Sb},
        {1U, RvOpcode::Sh},
        {2U, RvOpcode::Sw},
        {3U, RvOpcode::Sd},
    }};
    for (const auto& sc : stores) {
        const DecodedInst inst =
            prism::decode_instruction(encode_s(-32, 14, 2, sc.funct3, 0x23U), isa);
        EXPECT_EQ(inst.op, sc.op);
        EXPECT_EQ(inst.rs1, 2U);
        EXPECT_EQ(inst.rs2, 14U);
        EXPECT_EQ(inst.imm, -32);
    }
    EXPECT_EQ(prism::decode_instruction(encode_s(0, 14, 2, 4U, 0x23U), isa).op, RvOpcode::Illegal);

    // OP-IMM including RV64 6-bit shifts.
    EXPECT_EQ(prism::decode_instruction(encode_i(-1, 5, 0U, 6, 0x13U), isa).op, RvOpcode::Addi);
    EXPECT_EQ(prism::decode_instruction(encode_i(-1, 5, 0U, 6, 0x13U), isa).imm, -1);
    EXPECT_EQ(prism::decode_instruction(encode_i(42, 5, 2U, 6, 0x13U), isa).op, RvOpcode::Slti);
    EXPECT_EQ(prism::decode_instruction(encode_i(42, 5, 3U, 6, 0x13U), isa).op, RvOpcode::Sltiu);
    EXPECT_EQ(prism::decode_instruction(encode_i(0x55, 5, 4U, 6, 0x13U), isa).op, RvOpcode::Xori);
    EXPECT_EQ(prism::decode_instruction(encode_i(0x55, 5, 6U, 6, 0x13U), isa).op, RvOpcode::Ori);
    EXPECT_EQ(prism::decode_instruction(encode_i(0x55, 5, 7U, 6, 0x13U), isa).op, RvOpcode::Andi);

    const DecodedInst slli = prism::decode_instruction(encode_i(63, 7, 1U, 8, 0x13U), isa);
    EXPECT_EQ(slli.op, RvOpcode::Slli);
    EXPECT_EQ(slli.imm, 63);

    const DecodedInst srli = prism::decode_instruction(encode_i(37, 7, 5U, 8, 0x13U), isa);
    EXPECT_EQ(srli.op, RvOpcode::Srli);
    EXPECT_EQ(srli.imm, 37);

    const DecodedInst srai = prism::decode_instruction(
        encode_i(static_cast<int32_t>(0x400U | 61U), 7, 5U, 8, 0x13U), isa);
    EXPECT_EQ(srai.op, RvOpcode::Srai);
    EXPECT_EQ(srai.rd, 8U);
    EXPECT_EQ(srai.rs1, 7U);
    EXPECT_EQ(srai.imm, 61);

    // OP-IMM-32 (W-variants): shamt[5] == 1 MUST be illegal on SLLIW/SRLIW/SRAIW.
    const DecodedInst addiw = prism::decode_instruction(encode_i(-7, 9, 0U, 10, 0x1BU), isa);
    EXPECT_EQ(addiw.op, RvOpcode::Addiw);
    EXPECT_EQ(addiw.rd, 10U);
    EXPECT_EQ(addiw.rs1, 9U);
    EXPECT_EQ(addiw.imm, -7);

    const DecodedInst slliw = prism::decode_instruction(encode_i(31, 9, 1U, 10, 0x1BU), isa);
    EXPECT_EQ(slliw.op, RvOpcode::Slliw);
    EXPECT_EQ(slliw.imm, 31);

    const DecodedInst srliw = prism::decode_instruction(encode_i(19, 9, 5U, 10, 0x1BU), isa);
    EXPECT_EQ(srliw.op, RvOpcode::Srliw);
    EXPECT_EQ(srliw.imm, 19);

    const DecodedInst sraiw = prism::decode_instruction(
        encode_i(static_cast<int32_t>(0x400U | 12U), 9, 5U, 10, 0x1BU), isa);
    EXPECT_EQ(sraiw.op, RvOpcode::Sraiw);
    EXPECT_EQ(sraiw.imm, 12);

    EXPECT_EQ(prism::decode_instruction(encode_i(32, 9, 1U, 10, 0x1BU), isa).op, RvOpcode::Illegal);
    EXPECT_EQ(prism::decode_instruction(encode_i(32, 9, 5U, 10, 0x1BU), isa).op, RvOpcode::Illegal);
    EXPECT_EQ(prism::decode_instruction(encode_i(0x420, 9, 5U, 10, 0x1BU), isa).op,
              RvOpcode::Illegal);

    // R-type 64-bit OP & 32-bit OP-32.
    struct RCase {
        uint32_t funct7;
        uint32_t funct3;
        uint32_t opcode;
        RvOpcode op;
    };
    const std::array<RCase, 15> r_ops = {{
        {0x00U, 0U, 0x33U, RvOpcode::Add},
        {0x20U, 0U, 0x33U, RvOpcode::Sub},
        {0x00U, 1U, 0x33U, RvOpcode::Sll},
        {0x00U, 2U, 0x33U, RvOpcode::Slt},
        {0x00U, 3U, 0x33U, RvOpcode::Sltu},
        {0x00U, 4U, 0x33U, RvOpcode::Xor},
        {0x00U, 5U, 0x33U, RvOpcode::Srl},
        {0x20U, 5U, 0x33U, RvOpcode::Sra},
        {0x00U, 6U, 0x33U, RvOpcode::Or},
        {0x00U, 7U, 0x33U, RvOpcode::And},
        {0x00U, 0U, 0x3BU, RvOpcode::Addw},
        {0x20U, 0U, 0x3BU, RvOpcode::Subw},
        {0x00U, 1U, 0x3BU, RvOpcode::Sllw},
        {0x00U, 5U, 0x3BU, RvOpcode::Srlw},
        {0x20U, 5U, 0x3BU, RvOpcode::Sraw},
    }};
    for (const auto& rc : r_ops) {
        const DecodedInst inst =
            prism::decode_instruction(encode_r(rc.funct7, 4, 3, rc.funct3, 2, rc.opcode), isa);
        EXPECT_EQ(inst.op, rc.op);
        EXPECT_EQ(inst.group, InstGroup::Rvi);
        EXPECT_EQ(inst.ext, IsaExt::I);
        EXPECT_EQ(inst.rd, 2U);
        EXPECT_EQ(inst.rs1, 3U);
        EXPECT_EQ(inst.rs2, 4U);
    }

    // FENCE, FENCE.TSO, and PAUSE hints.
    for (const uint32_t fence_word : {0x0FF0000FU, 0x8330000FU, 0x0100000FU}) {
        const DecodedInst inst = prism::decode_instruction(fence_word, isa);
        EXPECT_EQ(inst.op, RvOpcode::Fence);
        EXPECT_EQ(inst.group, InstGroup::Rvi);
        EXPECT_EQ(inst.ext, IsaExt::I);
        EXPECT_EQ(inst.len, 4U);
    }
}

TEST(DecoderTest, Rv64mInstructions) {
    const IsaConfig isa = default_rv64_isa();

    struct MCase {
        uint32_t funct3;
        uint32_t opcode;
        RvOpcode op;
    };
    const std::array<MCase, 13> m_ops = {{
        {0U, 0x33U, RvOpcode::Mul},
        {1U, 0x33U, RvOpcode::Mulh},
        {2U, 0x33U, RvOpcode::Mulhsu},
        {3U, 0x33U, RvOpcode::Mulhu},
        {4U, 0x33U, RvOpcode::Div},
        {5U, 0x33U, RvOpcode::Divu},
        {6U, 0x33U, RvOpcode::Rem},
        {7U, 0x33U, RvOpcode::Remu},
        {0U, 0x3BU, RvOpcode::Mulw},
        {4U, 0x3BU, RvOpcode::Divw},
        {5U, 0x3BU, RvOpcode::Divuw},
        {6U, 0x3BU, RvOpcode::Remw},
        {7U, 0x3BU, RvOpcode::Remuw},
    }};

    for (const auto& mc : m_ops) {
        const DecodedInst inst =
            prism::decode_instruction(encode_r(0x01U, 12, 11, mc.funct3, 10, mc.opcode), isa);
        EXPECT_EQ(inst.op, mc.op);
        EXPECT_EQ(inst.group, InstGroup::Rvm);
        EXPECT_EQ(inst.ext, IsaExt::M);
        EXPECT_EQ(inst.len, 4U);
        EXPECT_FALSE(inst.is_compressed);
        EXPECT_EQ(inst.rd, 10U);
        EXPECT_EQ(inst.rs1, 11U);
        EXPECT_EQ(inst.rs2, 12U);
    }

    // Unsupported OP-32 M funct3 values (1, 2, 3) must decode as Illegal.
    EXPECT_EQ(prism::decode_instruction(encode_r(0x01U, 12, 11, 1U, 10, 0x3BU), isa).op,
              RvOpcode::Illegal);
    EXPECT_EQ(prism::decode_instruction(encode_r(0x01U, 12, 11, 2U, 10, 0x3BU), isa).op,
              RvOpcode::Illegal);
    EXPECT_EQ(prism::decode_instruction(encode_r(0x01U, 12, 11, 3U, 10, 0x3BU), isa).op,
              RvOpcode::Illegal);
}

TEST(DecoderTest, Rv64aAtomicsAqRlAndLrRs2Constraint) {
    const IsaConfig isa = default_rv64_isa();

    // lr.d.aq x10, (x11)
    {
        const DecodedInst inst =
            prism::decode_instruction(encode_amo(0x02U, true, false, 0, 11, 3U, 10), isa);
        EXPECT_EQ(inst.op, RvOpcode::LrD);
        EXPECT_EQ(inst.group, InstGroup::Rva);
        EXPECT_EQ(inst.ext, IsaExt::A);
        EXPECT_TRUE(inst.aq);
        EXPECT_FALSE(inst.rl);
        EXPECT_EQ(inst.rd, 10U);
        EXPECT_EQ(inst.rs1, 11U);
        EXPECT_EQ(inst.rs2, 0U);
    }

    // lr.w / lr.d with rs2 != 0 MUST decode as Illegal per RV64A spec.
    EXPECT_EQ(prism::decode_instruction(encode_amo(0x02U, false, false, 1, 11, 2U, 10), isa).op,
              RvOpcode::Illegal);
    EXPECT_EQ(prism::decode_instruction(encode_amo(0x02U, true, true, 5, 11, 3U, 10), isa).op,
              RvOpcode::Illegal);

    // amoswap.w.rl x10, x12, (x11)
    {
        const DecodedInst inst =
            prism::decode_instruction(encode_amo(0x01U, false, true, 12, 11, 2U, 10), isa);
        EXPECT_EQ(inst.op, RvOpcode::AmoswapW);
        EXPECT_EQ(inst.group, InstGroup::Rva);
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
        {0x02U, RvOpcode::LrW, RvOpcode::LrD, 0},
        {0x03U, RvOpcode::ScW, RvOpcode::ScD, 7},
        {0x01U, RvOpcode::AmoswapW, RvOpcode::AmoswapD, 7},
        {0x00U, RvOpcode::AmoaddW, RvOpcode::AmoaddD, 7},
        {0x04U, RvOpcode::AmoxorW, RvOpcode::AmoxorD, 7},
        {0x0CU, RvOpcode::AmoandW, RvOpcode::AmoandD, 7},
        {0x08U, RvOpcode::AmoorW, RvOpcode::AmoorD, 7},
        {0x10U, RvOpcode::AmominW, RvOpcode::AmominD, 7},
        {0x14U, RvOpcode::AmomaxW, RvOpcode::AmomaxD, 7},
        {0x18U, RvOpcode::AmominuW, RvOpcode::AmominuD, 7},
        {0x1CU, RvOpcode::AmomaxuW, RvOpcode::AmomaxuD, 7},
    }};
    for (const auto& ac : amo_ops) {
        const DecodedInst w_inst =
            prism::decode_instruction(encode_amo(ac.funct5, true, true, ac.rs2, 6, 2U, 5), isa);
        EXPECT_EQ(w_inst.op, ac.op_w);
        EXPECT_TRUE(w_inst.aq);
        EXPECT_TRUE(w_inst.rl);

        const DecodedInst d_inst =
            prism::decode_instruction(encode_amo(ac.funct5, false, false, ac.rs2, 6, 3U, 5), isa);
        EXPECT_EQ(d_inst.op, ac.op_d);
        EXPECT_FALSE(d_inst.aq);
        EXPECT_FALSE(d_inst.rl);
    }
}

TEST(DecoderTest, ZicsrZifenceiAndPrivilegedInstructions) {
    const IsaConfig isa = default_rv64_isa();

    // CSRRW x10, satp (0x180), x11
    {
        const DecodedInst inst = prism::decode_instruction(encode_i(0x180, 11, 1U, 10, 0x73U), isa);
        EXPECT_EQ(inst.op, RvOpcode::Csrrw);
        EXPECT_EQ(inst.group, InstGroup::Zicsr);
        EXPECT_EQ(inst.ext, IsaExt::Zicsr);
        EXPECT_EQ(inst.rd, 10U);
        EXPECT_EQ(inst.rs1, 11U);
        EXPECT_EQ(inst.imm, 0x180);
    }

    // CSRRS x10, cycle (0xC00), x0 — CSR address must be unsigned 12-bit (not sign-extended!).
    {
        const DecodedInst inst = prism::decode_instruction(encode_i(0xC00, 0, 2U, 10, 0x73U), isa);
        EXPECT_EQ(inst.op, RvOpcode::Csrrs);
        EXPECT_EQ(inst.imm, 0xC00);
    }

    // CSRRSI x5, mstatus (0x300), zimm=17
    {
        const DecodedInst inst = prism::decode_instruction(encode_i(0x300, 17, 6U, 5, 0x73U), isa);
        EXPECT_EQ(inst.op, RvOpcode::Csrrsi);
        EXPECT_EQ(inst.group, InstGroup::Zicsr);
        EXPECT_EQ(inst.ext, IsaExt::Zicsr);
        EXPECT_EQ(inst.rd, 5U);
        EXPECT_EQ(inst.rs1, 17U);
        EXPECT_EQ(inst.imm, 0x300);
    }

    EXPECT_EQ(prism::decode_instruction(encode_i(0x300, 3, 3U, 5, 0x73U), isa).op, RvOpcode::Csrrc);
    EXPECT_EQ(prism::decode_instruction(encode_i(0x300, 3, 5U, 5, 0x73U), isa).op,
              RvOpcode::Csrrwi);
    EXPECT_EQ(prism::decode_instruction(encode_i(0x300, 3, 7U, 5, 0x73U), isa).op,
              RvOpcode::Csrrci);
    EXPECT_EQ(prism::decode_instruction(encode_i(0x300, 3, 4U, 5, 0x73U), isa).op,
              RvOpcode::Illegal);

    // FENCE.I (0x0000100F)
    {
        const DecodedInst inst = prism::decode_instruction(0x0000100FU, isa);
        EXPECT_EQ(inst.op, RvOpcode::FenceI);
        EXPECT_EQ(inst.group, InstGroup::Priv);
        EXPECT_EQ(inst.ext, IsaExt::Zifencei);
        EXPECT_EQ(inst.len, 4U);
    }

    // Privileged: ECALL, EBREAK, MRET, SRET, WFI, SFENCE.VMA
    struct PrivCase {
        uint32_t word;
        RvOpcode op;
    };
    const std::array<PrivCase, 5> priv_ops = {{
        {0x00000073U, RvOpcode::Ecall},
        {0x00100073U, RvOpcode::Ebreak},
        {0x10200073U, RvOpcode::Sret},
        {0x30200073U, RvOpcode::Mret},
        {0x10500073U, RvOpcode::Wfi},
    }};
    for (const auto& pc : priv_ops) {
        const DecodedInst inst = prism::decode_instruction(pc.word, isa);
        EXPECT_EQ(inst.op, pc.op);
        EXPECT_EQ(inst.group, InstGroup::Priv);
        EXPECT_EQ(inst.ext, IsaExt::I);
        EXPECT_EQ(inst.len, 4U);
    }

    // SFENCE.VMA vaddr=x10, asid=x11 -> funct7=0b0001001, rd=0
    {
        const uint32_t w = encode_r(0x09U, 11, 10, 0U, 0, 0x73U);
        const DecodedInst inst = prism::decode_instruction(w, isa);
        EXPECT_EQ(inst.op, RvOpcode::SfenceVma);
        EXPECT_EQ(inst.group, InstGroup::Priv);
        EXPECT_EQ(inst.ext, IsaExt::I);
        EXPECT_EQ(inst.rs1, 10U);
        EXPECT_EQ(inst.rs2, 11U);
        EXPECT_EQ(inst.rd, 0U);
    }

    // Non-zero rd/rs1 on ECALL/MRET, non-zero rd on SFENCE.VMA, and URET must be Illegal.
    EXPECT_EQ(prism::decode_instruction(0x00000073U | (1U << 7), isa).op, RvOpcode::Illegal);
    EXPECT_EQ(prism::decode_instruction(0x30200073U | (1U << 15), isa).op, RvOpcode::Illegal);
    EXPECT_EQ(prism::decode_instruction(encode_r(0x09U, 11, 10, 0U, 1, 0x73U), isa).op,
              RvOpcode::Illegal);
    EXPECT_EQ(prism::decode_instruction(0x00200073U, isa).op, RvOpcode::Illegal);
}

TEST(DecoderTest, RvcAllQuadrantsAndCanonicalExpansion) {
    const IsaConfig isa = default_rv64_isa();

    // Quadrant 0:
    // c.addi4spn x8, sp, 1020 -> nzuimm=1020 (0x3FC): bits [5:4|9:6|2|3] = 11|1111|1|1 -> 0x1FE0
    {
        const uint16_t hw = 0x1FE0U;
        const DecodedInst inst = prism::decode_instruction(0xDEAD0000U | hw, isa);
        EXPECT_EQ(inst.op, RvOpcode::Addi);
        EXPECT_EQ(inst.group, InstGroup::Rvi);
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
        const DecodedInst inst = prism::decode_instruction(hw, isa);
        EXPECT_EQ(inst.op, RvOpcode::Lw);
        EXPECT_EQ(inst.rd, 9U);
        EXPECT_EQ(inst.rs1, 8U);
        EXPECT_EQ(inst.imm, 12);
        EXPECT_EQ(inst.len, 2U);
        EXPECT_TRUE(inst.is_compressed);
    }
    // c.ld x10, 248(x15) -> funct3=011, offset[5:3]=111, rs1'=7, offset[7:6]=11, rd'=2 -> 0x7FE8
    {
        const uint16_t hw = 0x7FE8U;
        const DecodedInst inst = prism::decode_instruction(hw, isa);
        EXPECT_EQ(inst.op, RvOpcode::Ld);
        EXPECT_EQ(inst.rd, 10U);
        EXPECT_EQ(inst.rs1, 15U);
        EXPECT_EQ(inst.imm, 248);
    }
    // c.sw x9, 68(x8) -> funct3=110, offset[5:3]=000, rs1'=0, offset[2|6]=11, rs2'=1 -> 0xC064
    {
        const uint16_t hw = 0xC064U;
        const DecodedInst inst = prism::decode_instruction(hw, isa);
        EXPECT_EQ(inst.op, RvOpcode::Sw);
        EXPECT_EQ(inst.rs1, 8U);
        EXPECT_EQ(inst.rs2, 9U);
        EXPECT_EQ(inst.imm, 68);
    }
    // c.sd x11, 72(x10) -> funct3=111, offset[5:3]=001, rs1'=2, offset[7:6]=01, rs2'=3 -> 0xE52C
    {
        const uint16_t hw = 0xE52CU;
        const DecodedInst inst = prism::decode_instruction(hw, isa);
        EXPECT_EQ(inst.op, RvOpcode::Sd);
        EXPECT_EQ(inst.rs1, 10U);
        EXPECT_EQ(inst.rs2, 11U);
        EXPECT_EQ(inst.imm, 72);
    }

    // Quadrant 1:
    // c.nop (0x0001)
    {
        const DecodedInst inst = prism::decode_instruction(0x0001U, isa);
        EXPECT_EQ(inst.op, RvOpcode::Addi);
        EXPECT_EQ(inst.rd, 0U);
        EXPECT_EQ(inst.rs1, 0U);
        EXPECT_EQ(inst.imm, 0);
        EXPECT_EQ(inst.len, 2U);
        EXPECT_TRUE(inst.is_compressed);
    }
    // c.addi x10, -1 -> funct3=000, imm[5]=1, rd=10, imm[4:0]=11111 -> 0x157D
    {
        const DecodedInst inst = prism::decode_instruction(0x157DU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Addi);
        EXPECT_EQ(inst.rd, 10U);
        EXPECT_EQ(inst.rs1, 10U);
        EXPECT_EQ(inst.imm, -1);
        EXPECT_EQ(inst.len, 2U);
    }
    // c.addiw x10, -32 -> funct3=001, imm[5]=1, rd=10, imm[4:0]=00000 -> 0x3501
    {
        const DecodedInst inst = prism::decode_instruction(0x3501U, isa);
        EXPECT_EQ(inst.op, RvOpcode::Addiw);
        EXPECT_EQ(inst.rd, 10U);
        EXPECT_EQ(inst.rs1, 10U);
        EXPECT_EQ(inst.imm, -32);
    }
    // c.li x5, 15 -> funct3=010, imm[5]=0, rd=5, imm[4:0]=01111 -> 0x42BD
    {
        const DecodedInst inst = prism::decode_instruction(0x42BDU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Addi);
        EXPECT_EQ(inst.rd, 5U);
        EXPECT_EQ(inst.rs1, 0U);
        EXPECT_EQ(inst.imm, 15);
    }
    // c.addi16sp sp, -16 -> funct3=011, imm[9]=1, rd=2, imm[4|6|8:7|5]=11111 -> 0x717D
    {
        const DecodedInst inst = prism::decode_instruction(0x717DU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Addi);
        EXPECT_EQ(inst.rd, 2U);
        EXPECT_EQ(inst.rs1, 2U);
        EXPECT_EQ(inst.imm, -16);
        EXPECT_EQ(inst.len, 2U);
    }
    // c.addi16sp sp, +496 -> funct3=011, imm[9]=0, rd=2, imm[4|6|8:7|5]=11111 -> 0x617D
    {
        const DecodedInst inst = prism::decode_instruction(0x617DU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Addi);
        EXPECT_EQ(inst.rd, 2U);
        EXPECT_EQ(inst.rs1, 2U);
        EXPECT_EQ(inst.imm, 496);
    }
    // c.lui x5, 0xFFFFF (-0x1000) -> funct3=011, imm[17]=1, rd=5, imm[16:12]=11111 -> 0x72FD
    {
        const DecodedInst inst = prism::decode_instruction(0x72FDU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Lui);
        EXPECT_EQ(inst.rd, 5U);
        EXPECT_EQ(inst.imm, -0x1000LL);
    }
    // c.srli x8, 35 -> funct3=100, shamt[5]=1, [11:10]=00, rd'=0(x8), shamt[4:0]=3 -> 0x900D
    {
        const DecodedInst inst = prism::decode_instruction(0x900DU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Srli);
        EXPECT_EQ(inst.rd, 8U);
        EXPECT_EQ(inst.rs1, 8U);
        EXPECT_EQ(inst.imm, 35);
    }
    // c.srai x9, 63 -> funct3=100, shamt[5]=1, [11:10]=01, rd'=1(x9), shamt[4:0]=31 -> 0x94FD
    {
        const DecodedInst inst = prism::decode_instruction(0x94FDU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Srai);
        EXPECT_EQ(inst.rd, 9U);
        EXPECT_EQ(inst.rs1, 9U);
        EXPECT_EQ(inst.imm, 63);
    }
    // c.andi x10, -2 -> funct3=100, imm[5]=1, [11:10]=10, rd'=2(x10), imm[4:0]=30 -> 0x9979
    {
        const DecodedInst inst = prism::decode_instruction(0x9979U, isa);
        EXPECT_EQ(inst.op, RvOpcode::Andi);
        EXPECT_EQ(inst.rd, 10U);
        EXPECT_EQ(inst.rs1, 10U);
        EXPECT_EQ(inst.imm, -2);
    }
    // CA arithmetic: c.sub, c.xor, c.or, c.and, c.subw, c.addw (rd'=x8, rs2'=x9)
    EXPECT_EQ(prism::decode_instruction(0x8C05U, isa).op, RvOpcode::Sub);
    EXPECT_EQ(prism::decode_instruction(0x8C25U, isa).op, RvOpcode::Xor);
    EXPECT_EQ(prism::decode_instruction(0x8C45U, isa).op, RvOpcode::Or);
    EXPECT_EQ(prism::decode_instruction(0x8C65U, isa).op, RvOpcode::And);
    EXPECT_EQ(prism::decode_instruction(0x9C05U, isa).op, RvOpcode::Subw);
    EXPECT_EQ(prism::decode_instruction(0x9C25U, isa).op, RvOpcode::Addw);

    // c.j -2 -> 0xBFFD
    {
        const DecodedInst inst = prism::decode_instruction(0xBFFDU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Jal);
        EXPECT_EQ(inst.rd, 0U);
        EXPECT_EQ(inst.imm, -2);
        EXPECT_EQ(inst.len, 2U);
    }
    // c.beqz x8, -2 -> 0xDC7D
    {
        const DecodedInst inst = prism::decode_instruction(0xDC7DU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Beq);
        EXPECT_EQ(inst.rs1, 8U);
        EXPECT_EQ(inst.rs2, 0U);
        EXPECT_EQ(inst.imm, -2);
        EXPECT_EQ(inst.len, 2U);
    }
    // c.bnez x9, +16 -> funct3=111, offset[8|4:3]=000, rs1'=1(x9), offset[7:6|2:1|5]=00001? Wait:
    // +16 = 0b000010000 -> offset[4]=1 -> hw[11]=1 (0x0800): 0xE881
    {
        const DecodedInst inst = prism::decode_instruction(0xE881U, isa);
        EXPECT_EQ(inst.op, RvOpcode::Bne);
        EXPECT_EQ(inst.rs1, 9U);
        EXPECT_EQ(inst.rs2, 0U);
        EXPECT_EQ(inst.imm, 16);
        EXPECT_EQ(inst.len, 2U);
    }

    // Quadrant 2:
    // c.slli x10, 40 -> funct3=000, shamt[5]=1, rd=10, shamt[4:0]=8 -> 0x1522
    {
        const DecodedInst inst = prism::decode_instruction(0x1522U, isa);
        EXPECT_EQ(inst.op, RvOpcode::Slli);
        EXPECT_EQ(inst.rd, 10U);
        EXPECT_EQ(inst.rs1, 10U);
        EXPECT_EQ(inst.imm, 40);
    }
    // c.lwsp x1, 252(sp) -> funct3=010, off[5]=1, rd=1, off[4:2|7:6]=11111 -> 0x50FE
    {
        const DecodedInst inst = prism::decode_instruction(0x50FEU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Lw);
        EXPECT_EQ(inst.rd, 1U);
        EXPECT_EQ(inst.rs1, 2U);
        EXPECT_EQ(inst.imm, 252);
    }
    // c.ldsp x1, 504(sp) -> funct3=011, off[5]=1, rd=1, off[4:3|8:6]=11111 -> 0x70FE
    {
        const DecodedInst inst = prism::decode_instruction(0x70FEU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Ld);
        EXPECT_EQ(inst.rd, 1U);
        EXPECT_EQ(inst.rs1, 2U);
        EXPECT_EQ(inst.imm, 504);
        EXPECT_EQ(inst.len, 2U);
    }
    // c.jr x1 (0x8082) -> jalr x0, 0(x1)
    {
        const DecodedInst inst = prism::decode_instruction(0x8082U, isa);
        EXPECT_EQ(inst.op, RvOpcode::Jalr);
        EXPECT_EQ(inst.rd, 0U);
        EXPECT_EQ(inst.rs1, 1U);
        EXPECT_EQ(inst.imm, 0);
        EXPECT_EQ(inst.len, 2U);
    }
    // c.mv x10, x11 -> funct3=100, bit12=0, rd=10, rs2=11, op=10 -> 0x852E
    {
        const DecodedInst inst = prism::decode_instruction(0x852EU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Add);
        EXPECT_EQ(inst.rd, 10U);
        EXPECT_EQ(inst.rs1, 0U);
        EXPECT_EQ(inst.rs2, 11U);
        EXPECT_EQ(inst.len, 2U);
    }
    // c.ebreak (0x9002) -> Ebreak in Priv group with IsaExt::I and len == 2
    {
        const DecodedInst inst = prism::decode_instruction(0x9002U, isa);
        EXPECT_EQ(inst.op, RvOpcode::Ebreak);
        EXPECT_EQ(inst.group, InstGroup::Priv);
        EXPECT_EQ(inst.ext, IsaExt::I);
        EXPECT_EQ(inst.len, 2U);
        EXPECT_TRUE(inst.is_compressed);
        EXPECT_EQ(inst.raw, 0x9002U);
    }
    // c.jalr x5 -> funct3=100, bit12=1, rd=5, rs2=0, op=10 -> 0x9282
    {
        const DecodedInst inst = prism::decode_instruction(0x9282U, isa);
        EXPECT_EQ(inst.op, RvOpcode::Jalr);
        EXPECT_EQ(inst.rd, 1U);
        EXPECT_EQ(inst.rs1, 5U);
        EXPECT_EQ(inst.imm, 0);
        EXPECT_EQ(inst.len, 2U);
    }
    // c.add x10, x11 -> funct3=100, bit12=1, rd=10, rs2=11, op=10 -> 0x952E
    {
        const DecodedInst inst = prism::decode_instruction(0x952EU, isa);
        EXPECT_EQ(inst.op, RvOpcode::Add);
        EXPECT_EQ(inst.rd, 10U);
        EXPECT_EQ(inst.rs1, 10U);
        EXPECT_EQ(inst.rs2, 11U);
        EXPECT_EQ(inst.len, 2U);
    }
    // c.swsp x1, 252(sp) -> funct3=110, off[5:2|7:6]=111111, rs2=1, op=10 -> 0xDF86
    {
        const DecodedInst inst = prism::decode_instruction(0xDF86U, isa);
        EXPECT_EQ(inst.op, RvOpcode::Sw);
        EXPECT_EQ(inst.rs1, 2U);
        EXPECT_EQ(inst.rs2, 1U);
        EXPECT_EQ(inst.imm, 252);
    }
    // c.sdsp x1, 504(sp) -> funct3=111, off[5:3|8:6]=111111, rs2=1, op=10 -> 0xFF86
    {
        const DecodedInst inst = prism::decode_instruction(0xFF86U, isa);
        EXPECT_EQ(inst.op, RvOpcode::Sd);
        EXPECT_EQ(inst.rs1, 2U);
        EXPECT_EQ(inst.rs2, 1U);
        EXPECT_EQ(inst.imm, 504);
        EXPECT_EQ(inst.len, 2U);
    }
}

TEST(DecoderTest, RvcIllegalReservedAndHintEncodings) {
    const IsaConfig isa = default_rv64_isa();

    // Reserved / illegal RVC encodings MUST return std::nullopt / Illegal.
    const std::array<uint16_t, 14> reserved = {{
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
        0x2000U,  // Q0 funct3=001 C.FLD (D-extension not in Phase 1)
    }};
    for (const uint16_t hw : reserved) {
        EXPECT_FALSE(prism::decode_rvc(hw).has_value()) << "hw=0x" << std::hex << hw;
        const DecodedInst inst = prism::decode_instruction(0xCAFE0000U | hw, isa);
        EXPECT_EQ(inst.op, RvOpcode::Illegal) << "hw=0x" << std::hex << hw;
        EXPECT_EQ(inst.len, 2U);
        EXPECT_EQ(inst.raw, hw);
    }

    // Also reject Q0 C.FSD, Q2 C.FLDSP, Q2 C.FSDSP, and 32-bit quadrant (0b11).
    EXPECT_FALSE(prism::decode_rvc(0xA000U).has_value());
    EXPECT_FALSE(prism::decode_rvc(0x2002U).has_value());
    EXPECT_FALSE(prism::decode_rvc(0xA002U).has_value());
    EXPECT_FALSE(prism::decode_rvc(0x0013U).has_value());

    // Legal RV64C HINT encodings (per RISC-V Spec Table 16.6 & riscv-tests rv64uc-p-rvc).
    EXPECT_EQ(prism::decode_instruction(0x0005U, isa).op, RvOpcode::Addi);  // c.nop 1
    EXPECT_EQ(prism::decode_instruction(0x0081U, isa).op, RvOpcode::Addi);  // c.addi x1, 0
    EXPECT_EQ(prism::decode_instruction(0x507DU, isa).op, RvOpcode::Addi);  // c.li x0, -1
    EXPECT_EQ(prism::decode_instruction(0x6005U, isa).op, RvOpcode::Lui);   // c.lui x0, 1
    EXPECT_EQ(prism::decode_instruction(0x0016U, isa).op, RvOpcode::Slli);  // c.slli x0, 5
    EXPECT_EQ(prism::decode_instruction(0x0082U, isa).op, RvOpcode::Slli);  // c.slli x1, 0
    EXPECT_EQ(prism::decode_instruction(0x8001U, isa).op, RvOpcode::Srli);  // c.srli x8, 0
    EXPECT_EQ(prism::decode_instruction(0x8401U, isa).op, RvOpcode::Srai);  // c.srai x8, 0
    EXPECT_EQ(prism::decode_instruction(0x802AU, isa).op, RvOpcode::Add);   // c.mv x0, x10
    EXPECT_EQ(prism::decode_instruction(0x902AU, isa).op, RvOpcode::Add);   // c.add x0, x10
}

TEST(DecoderTest, IsaExtensionGatingAndDisjointTables) {
    // Disabling M turns `mul` into Illegal while preserving `raw` and `len == 4`.
    {
        IsaConfig no_m = default_rv64_isa();
        no_m.disable(IsaExt::M);
        const uint32_t mul_word = encode_r(0x01U, 12, 11, 0U, 10, 0x33U);
        const DecodedInst inst = prism::decode_instruction(mul_word, no_m);
        EXPECT_EQ(inst.op, RvOpcode::Illegal);
        EXPECT_EQ(inst.len, 4U);
        EXPECT_EQ(inst.raw, mul_word);
    }

    // Disabling A turns `lr.d` into Illegal.
    {
        IsaConfig no_a = default_rv64_isa();
        no_a.disable(IsaExt::A);
        const uint32_t lr_word = encode_amo(0x02U, true, false, 0, 11, 3U, 10);
        const DecodedInst inst = prism::decode_instruction(lr_word, no_a);
        EXPECT_EQ(inst.op, RvOpcode::Illegal);
        EXPECT_EQ(inst.raw, lr_word);
    }

    // Disabling Zicsr / Zifencei gates CSR ops / FENCE.I.
    {
        IsaConfig no_csr = default_rv64_isa();
        no_csr.disable(IsaExt::Zicsr);
        const uint32_t csrrw_word = encode_i(0x300, 11, 1U, 10, 0x73U);
        EXPECT_EQ(prism::decode_instruction(csrrw_word, no_csr).op, RvOpcode::Illegal);

        IsaConfig no_fencei = default_rv64_isa();
        no_fencei.disable(IsaExt::Zifencei);
        EXPECT_EQ(prism::decode_instruction(0x0000100FU, no_fencei).op, RvOpcode::Illegal);
    }

    // Disabling C turns compressed instructions into Illegal with len == 2 and masked 16-bit raw.
    {
        IsaConfig no_c = default_rv64_isa();
        no_c.disable(IsaExt::C);
        const DecodedInst inst = prism::decode_instruction(0xBEEF157DU, no_c);  // c.addi x10, -1
        EXPECT_EQ(inst.op, RvOpcode::Illegal);
        EXPECT_EQ(inst.len, 2U);
        EXPECT_EQ(inst.raw, 0x157DU);
    }

    // Disabling base `I` rejects both 32-bit and compressed `I` instructions, and `decode_rv32`
    // rejects 16-bit parcels directly.
    {
        IsaConfig only_c;
        only_c.enable(IsaExt::C);
        EXPECT_EQ(prism::decode_instruction(encode_i(1, 0, 0U, 1, 0x13U), only_c).op,
                  RvOpcode::Illegal);
        const DecodedInst c_nop = prism::decode_instruction(0x0001U, only_c);
        EXPECT_EQ(c_nop.op, RvOpcode::Illegal);
        EXPECT_EQ(c_nop.len, 2U);
        EXPECT_EQ(c_nop.raw, 0x0001U);

        const DecodedInst non32 = prism::decode_rv32(0x0001U);
        EXPECT_EQ(non32.op, RvOpcode::Illegal);
        EXPECT_EQ(non32.len, 4U);
    }

    EXPECT_EQ(prism::rv_opcode_name(RvOpcode::Illegal), "illegal");
    EXPECT_EQ(prism::rv_opcode_name(RvOpcode::SfenceVma), "sfence.vma");
    EXPECT_EQ(prism::inst_group_name(InstGroup::Priv), "priv");

    // Verify every entry across all 5 declarative tables is well-formed and pairwise disjoint.
    std::vector<DecodeEntry> all_entries;
    const auto append_table = [&all_entries](const auto& table) {
        all_entries.insert(all_entries.end(), table.begin(), table.end());
    };
    append_table(prism::kRviTable);
    append_table(prism::kRvmTable);
    append_table(prism::kRvaTable);
    append_table(prism::kZicsrTable);
    append_table(prism::kPrivTable);

    EXPECT_FALSE(all_entries.empty());
    for (size_t i = 0; i < all_entries.size(); ++i) {
        EXPECT_NE(all_entries[i].mask, 0U);
        EXPECT_EQ(all_entries[i].match & all_entries[i].mask, all_entries[i].match);
        EXPECT_EQ(all_entries[i].match & 0x3U, 0x3U);
        for (size_t j = i + 1; j < all_entries.size(); ++j) {
            const uint32_t common_mask = all_entries[i].mask & all_entries[j].mask;
            EXPECT_NE((all_entries[i].match ^ all_entries[j].match) & common_mask, 0U)
                << "Decode table overlap at indices " << i << " and " << j;
        }
    }
}

}  // namespace
