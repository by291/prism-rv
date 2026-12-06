// =============================================================================
// frontend/rvc_decoder.cpp — RV64C 16-Bit Compressed Instruction Expander
// =============================================================================

#include "frontend/rvc_decoder.hpp"

#include "core/isa_config.hpp"
#include "core/types.hpp"

namespace prism {
namespace {

constexpr RegIdx kRegZero = 0;
constexpr RegIdx kRegRa = 1;
constexpr RegIdx kRegSp = 2;

// Expands 3-bit compressed register field (`rd'`, `rs1'`, `rs2'`) to `x8..x15`.
constexpr RegIdx PrimeReg(uint64_t field3) noexcept {
    return static_cast<RegIdx>(8U + (field3 & 0x7ULL));
}

constexpr RegIdx RdFull(uint16_t hw) noexcept {
    return static_cast<RegIdx>(BitSlice(hw, 7U, 5U));
}

constexpr RegIdx Rs2Full(uint16_t hw) noexcept {
    return static_cast<RegIdx>(BitSlice(hw, 2U, 5U));
}

constexpr RegIdx Rs1Prime(uint16_t hw) noexcept {
    return PrimeReg(BitSlice(hw, 7U, 3U));
}

constexpr RegIdx Rd2Prime(uint16_t hw) noexcept {
    return PrimeReg(BitSlice(hw, 2U, 3U));
}

// CI 6-bit signed immediate: `imm[5] = hw[12]`, `imm[4:0] = hw[6:2]`.
constexpr int64_t CiSimm6(uint16_t hw) noexcept {
    const uint64_t raw = (BitSlice(hw, 12U, 1U) << 5) | BitSlice(hw, 2U, 5U);
    return SignExtend(raw, 6U);
}

// CI/CB 6-bit unsigned shift amount: `shamt[5] = hw[12]`, `shamt[4:0] = hw[6:2]`.
constexpr int64_t CShamt6(uint16_t hw) noexcept {
    return static_cast<int64_t>((BitSlice(hw, 12U, 1U) << 5) | BitSlice(hw, 2U, 5U));
}

// CL/CS 32-bit word load/store offset (`C.LW`, `C.SW`):
// `uimm[5:3] = hw[12:10]`, `uimm[2] = hw[6]`, `uimm[6] = hw[5]`.
constexpr int64_t ClCsWordUimm(uint16_t hw) noexcept {
    const uint64_t uimm =
        (BitSlice(hw, 6U, 1U) << 2) | (BitSlice(hw, 10U, 3U) << 3) | (BitSlice(hw, 5U, 1U) << 6);
    return static_cast<int64_t>(uimm);
}

// CL/CS 64-bit doubleword load/store offset (`C.LD`, `C.SD`):
// `uimm[5:3] = hw[12:10]`, `uimm[7:6] = hw[6:5]`.
constexpr int64_t ClCsDwordUimm(uint16_t hw) noexcept {
    const uint64_t uimm = (BitSlice(hw, 10U, 3U) << 3) | (BitSlice(hw, 5U, 2U) << 6);
    return static_cast<int64_t>(uimm);
}

// CB conditional branch offset (`C.BEQZ`, `C.BNEZ`):
// `off[8] = hw[12]`, `off[4:3] = hw[11:10]`, `off[7:6] = hw[6:5]`,
// `off[2:1] = hw[4:3]`, `off[5] = hw[2]`, `off[0] = 0`.
constexpr int64_t CbBranchOffset(uint16_t hw) noexcept {
    const uint64_t raw = (BitSlice(hw, 3U, 2U) << 1) | (BitSlice(hw, 10U, 2U) << 3) |
                         (BitSlice(hw, 2U, 1U) << 5) | (BitSlice(hw, 5U, 2U) << 6) |
                         (BitSlice(hw, 12U, 1U) << 8);
    return SignExtend(raw, 9U);
}

// CJ unconditional jump offset (`C.J`):
// `off[11] = hw[12]`, `off[4] = hw[11]`, `off[9:8] = hw[10:9]`, `off[10] = hw[8]`,
// `off[6] = hw[7]`, `off[7] = hw[6]`, `off[3:1] = hw[5:3]`, `off[5] = hw[2]`, `off[0] = 0`.
constexpr int64_t CjJumpOffset(uint16_t hw) noexcept {
    const uint64_t raw = (BitSlice(hw, 3U, 3U) << 1) | (BitSlice(hw, 11U, 1U) << 4) |
                         (BitSlice(hw, 2U, 1U) << 5) | (BitSlice(hw, 7U, 1U) << 6) |
                         (BitSlice(hw, 6U, 1U) << 7) | (BitSlice(hw, 9U, 2U) << 8) |
                         (BitSlice(hw, 8U, 1U) << 10) | (BitSlice(hw, 12U, 1U) << 11);
    return SignExtend(raw, 12U);
}

constexpr DecodedInst MakeRvc(RvOpcode op, RegIdx rd, RegIdx rs1, RegIdx rs2, int64_t imm,
                              uint16_t raw, InstGroup group = InstGroup::RVI,
                              IsaExt ext = IsaExt::I) noexcept {
    DecodedInst inst{};
    inst.op = op;
    inst.group = group;
    inst.ext = ext;
    inst.len = 2;
    inst.rd = rd;
    inst.rs1 = rs1;
    inst.rs2 = rs2;
    inst.is_compressed = true;
    inst.imm = imm;
    inst.raw = raw;
    return inst;
}

std::optional<DecodedInst> DecodeQ0(uint16_t hw, uint16_t funct3) noexcept {
    switch (funct3) {
        case 0b000U: {
            // C.ADDI4SPN: `nzuimm[5:4|9:6|2|3] = hw[12:5]`. `nzuimm == 0` is reserved (incl.
            // 0x0000).
            const uint64_t nzuimm = (BitSlice(hw, 6U, 1U) << 2) | (BitSlice(hw, 5U, 1U) << 3) |
                                    (BitSlice(hw, 11U, 2U) << 4) | (BitSlice(hw, 7U, 4U) << 6);
            if (nzuimm == 0ULL) {
                return std::nullopt;
            }
            return MakeRvc(RvOpcode::ADDI, Rd2Prime(hw), kRegSp, 0, static_cast<int64_t>(nzuimm),
                           hw);
        }
        case 0b001U:  // C.FLD rd', offset(rs1') (RV64DC; gated by `IsaExt::D`)
            return MakeRvc(RvOpcode::FLD, Rd2Prime(hw), Rs1Prime(hw), 0, ClCsDwordUimm(hw), hw,
                           InstGroup::RVD, IsaExt::D);
        case 0b010U:  // C.LW rd', offset(rs1')
            return MakeRvc(RvOpcode::LW, Rd2Prime(hw), Rs1Prime(hw), 0, ClCsWordUimm(hw), hw);
        case 0b011U:  // C.LD rd', offset(rs1') (RV64C)
            return MakeRvc(RvOpcode::LD, Rd2Prime(hw), Rs1Prime(hw), 0, ClCsDwordUimm(hw), hw);
        case 0b101U:  // C.FSD rs2', offset(rs1') (RV64DC; gated by `IsaExt::D`)
            return MakeRvc(RvOpcode::FSD, 0, Rs1Prime(hw), Rd2Prime(hw), ClCsDwordUimm(hw), hw,
                           InstGroup::RVD, IsaExt::D);
        case 0b110U:  // C.SW rs2', offset(rs1')
            return MakeRvc(RvOpcode::SW, 0, Rs1Prime(hw), Rd2Prime(hw), ClCsWordUimm(hw), hw);
        case 0b111U:  // C.SD rs2', offset(rs1') (RV64C)
            return MakeRvc(RvOpcode::SD, 0, Rs1Prime(hw), Rd2Prime(hw), ClCsDwordUimm(hw), hw);
        default:
            // funct3=100 is reserved in RV64C Q0.
            return std::nullopt;
    }
}

std::optional<DecodedInst> DecodeQ1Alu(uint16_t hw) noexcept {
    const uint16_t funct2 = static_cast<uint16_t>(BitSlice(hw, 10U, 2U));
    const RegIdx rd = Rs1Prime(hw);

    switch (funct2) {
        case 0b00U:  // C.SRLI (RV64C allows full 6-bit shamt; shamt==0 is legal HINT)
            return MakeRvc(RvOpcode::SRLI, rd, rd, 0, CShamt6(hw), hw);
        case 0b01U:  // C.SRAI (RV64C allows full 6-bit shamt; shamt==0 is legal HINT)
            return MakeRvc(RvOpcode::SRAI, rd, rd, 0, CShamt6(hw), hw);
        case 0b10U:  // C.ANDI
            return MakeRvc(RvOpcode::ANDI, rd, rd, 0, CiSimm6(hw), hw);
        case 0b11U: {
            const bool bit12 = BitSlice(hw, 12U, 1U) != 0ULL;
            const uint16_t subop = static_cast<uint16_t>(BitSlice(hw, 5U, 2U));
            const RegIdx rs2 = Rd2Prime(hw);

            if (!bit12) {
                static constexpr RvOpcode kCaOps[4] = {
                    RvOpcode::SUB,
                    RvOpcode::XOR,
                    RvOpcode::OR,
                    RvOpcode::AND,
                };
                return MakeRvc(kCaOps[subop], rd, rd, rs2, 0, hw);
            }

            if (subop == 0b00U) {
                return MakeRvc(RvOpcode::SUBW, rd, rd, rs2, 0, hw);
            }
            if (subop == 0b01U) {
                return MakeRvc(RvOpcode::ADDW, rd, rd, rs2, 0, hw);
            }
            // bit12=1 with subop=10 or 11 is reserved in RV64C.
            return std::nullopt;
        }
        default:
            return std::nullopt;
    }
}

std::optional<DecodedInst> DecodeQ1(uint16_t hw, uint16_t funct3) noexcept {
    const RegIdx rd = RdFull(hw);

    switch (funct3) {
        case 0b000U:  // C.NOP (rd==0) / C.ADDI (rd!=0); zero-imm and rd==0 nonzero-imm are legal
                      // HINTs
            return MakeRvc(RvOpcode::ADDI, rd, rd, 0, CiSimm6(hw), hw);
        case 0b001U:  // C.ADDIW (RV64C): rd == x0 is reserved
            if (rd == kRegZero) {
                return std::nullopt;
            }
            return MakeRvc(RvOpcode::ADDIW, rd, rd, 0, CiSimm6(hw), hw);
        case 0b010U:  // C.LI (rd == x0 is a legal HINT)
            return MakeRvc(RvOpcode::ADDI, rd, kRegZero, 0, CiSimm6(hw), hw);
        case 0b011U: {
            if (rd == kRegSp) {
                // C.ADDI16SP: `nzimm[9] = hw[12]`, `nzimm[4|6|8:7|5] = hw[6:2]`. `nzimm == 0` is
                // reserved.
                const uint64_t raw = (BitSlice(hw, 6U, 1U) << 4) | (BitSlice(hw, 2U, 1U) << 5) |
                                     (BitSlice(hw, 5U, 1U) << 6) | (BitSlice(hw, 3U, 2U) << 7) |
                                     (BitSlice(hw, 12U, 1U) << 9);
                if (raw == 0ULL) {
                    return std::nullopt;
                }
                return MakeRvc(RvOpcode::ADDI, kRegSp, kRegSp, 0, SignExtend(raw, 10U), hw);
            }

            // C.LUI: `nzimm[17] = hw[12]`, `nzimm[16:12] = hw[6:2]`, `nzimm[11:0] = 0`.
            // `nzimm == 0` is reserved; `rd == x0` with `nzimm != 0` is a legal HINT (Spec §16.4).
            const uint64_t raw = (BitSlice(hw, 12U, 1U) << 17) | (BitSlice(hw, 2U, 5U) << 12);
            if (raw == 0ULL) {
                return std::nullopt;
            }
            return MakeRvc(RvOpcode::LUI, rd, 0, 0, SignExtend(raw, 18U), hw);
        }
        case 0b100U:
            return DecodeQ1Alu(hw);
        case 0b101U:  // C.J -> jal x0, offset
            return MakeRvc(RvOpcode::JAL, kRegZero, 0, 0, CjJumpOffset(hw), hw);
        case 0b110U:  // C.BEQZ -> beq rs1', x0, offset
            return MakeRvc(RvOpcode::BEQ, 0, Rs1Prime(hw), kRegZero, CbBranchOffset(hw), hw);
        case 0b111U:  // C.BNEZ -> bne rs1', x0, offset
            return MakeRvc(RvOpcode::BNE, 0, Rs1Prime(hw), kRegZero, CbBranchOffset(hw), hw);
        default:
            return std::nullopt;
    }
}

std::optional<DecodedInst> DecodeQ2(uint16_t hw, uint16_t funct3) noexcept {
    const RegIdx rd = RdFull(hw);
    const RegIdx rs2 = Rs2Full(hw);

    switch (funct3) {
        case 0b000U:  // C.SLLI (RV64C allows full 6-bit shamt; rd==0 or shamt==0 are legal HINTs)
            return MakeRvc(RvOpcode::SLLI, rd, rd, 0, CShamt6(hw), hw);
        case 0b001U: {
            // C.FLDSP (RV64DC): `uimm[5] = hw[12]`, `uimm[4:3] = hw[6:5]`, `uimm[8:6] = hw[4:2]`.
            // Unlike `C.LDSP`, `rd == 0` (`f0`) is a valid FP destination register.
            const uint64_t uimm = (BitSlice(hw, 5U, 2U) << 3) | (BitSlice(hw, 12U, 1U) << 5) |
                                  (BitSlice(hw, 2U, 3U) << 6);
            return MakeRvc(RvOpcode::FLD, rd, kRegSp, 0, static_cast<int64_t>(uimm), hw,
                           InstGroup::RVD, IsaExt::D);
        }
        case 0b010U: {
            // C.LWSP: `uimm[5] = hw[12]`, `uimm[4:2] = hw[6:4]`, `uimm[7:6] = hw[3:2]`.
            // Encodings with `rd == x0` are reserved.
            if (rd == kRegZero) {
                return std::nullopt;
            }
            const uint64_t uimm = (BitSlice(hw, 4U, 3U) << 2) | (BitSlice(hw, 12U, 1U) << 5) |
                                  (BitSlice(hw, 2U, 2U) << 6);
            return MakeRvc(RvOpcode::LW, rd, kRegSp, 0, static_cast<int64_t>(uimm), hw);
        }
        case 0b011U: {
            // C.LDSP (RV64C): `uimm[5] = hw[12]`, `uimm[4:3] = hw[6:5]`, `uimm[8:6] = hw[4:2]`.
            // Encodings with `rd == x0` are reserved.
            if (rd == kRegZero) {
                return std::nullopt;
            }
            const uint64_t uimm = (BitSlice(hw, 5U, 2U) << 3) | (BitSlice(hw, 12U, 1U) << 5) |
                                  (BitSlice(hw, 2U, 3U) << 6);
            return MakeRvc(RvOpcode::LD, rd, kRegSp, 0, static_cast<int64_t>(uimm), hw);
        }
        case 0b100U: {
            const bool bit12 = BitSlice(hw, 12U, 1U) != 0ULL;
            if (!bit12) {
                if (rs2 == kRegZero) {
                    // C.JR rs1: `rs1 == x0` is reserved.
                    if (rd == kRegZero) {
                        return std::nullopt;
                    }
                    return MakeRvc(RvOpcode::JALR, kRegZero, rd, 0, 0, hw);
                }
                // C.MV rd, rs2 (rd == x0 is a legal HINT).
                return MakeRvc(RvOpcode::ADD, rd, kRegZero, rs2, 0, hw);
            }

            if (rs2 == kRegZero) {
                if (rd == kRegZero) {
                    // C.EBREAK -> canonical Ebreak dispatched to Priv translator with IsaExt::I.
                    return MakeRvc(RvOpcode::EBREAK, 0, 0, 0, 0, hw, InstGroup::PRIV);
                }
                // C.JALR rs1 -> jalr x1, 0(rs1).
                return MakeRvc(RvOpcode::JALR, kRegRa, rd, 0, 0, hw);
            }

            // C.ADD rd, rs2 (rd == x0 is a legal HINT).
            return MakeRvc(RvOpcode::ADD, rd, rd, rs2, 0, hw);
        }
        case 0b101U: {
            // C.FSDSP (RV64DC): `uimm[5:3] = hw[12:10]`, `uimm[8:6] = hw[9:7]`.
            const uint64_t uimm = (BitSlice(hw, 10U, 3U) << 3) | (BitSlice(hw, 7U, 3U) << 6);
            return MakeRvc(RvOpcode::FSD, 0, kRegSp, rs2, static_cast<int64_t>(uimm), hw,
                           InstGroup::RVD, IsaExt::D);
        }
        case 0b110U: {
            // C.SWSP: `uimm[5:2] = hw[12:9]`, `uimm[7:6] = hw[8:7]`.
            const uint64_t uimm = (BitSlice(hw, 9U, 4U) << 2) | (BitSlice(hw, 7U, 2U) << 6);
            return MakeRvc(RvOpcode::SW, 0, kRegSp, rs2, static_cast<int64_t>(uimm), hw);
        }
        case 0b111U: {
            // C.SDSP (RV64C): `uimm[5:3] = hw[12:10]`, `uimm[8:6] = hw[9:7]`.
            const uint64_t uimm = (BitSlice(hw, 10U, 3U) << 3) | (BitSlice(hw, 7U, 3U) << 6);
            return MakeRvc(RvOpcode::SD, 0, kRegSp, rs2, static_cast<int64_t>(uimm), hw);
        }
        default:
            return std::nullopt;
    }
}

}  // namespace

std::optional<DecodedInst> DecodeRvc(uint16_t halfword) noexcept {
    const uint16_t quadrant = halfword & 0x3U;
    const uint16_t funct3 = static_cast<uint16_t>(BitSlice(halfword, 13U, 3U));

    switch (quadrant) {
        case 0b00U:
            return DecodeQ0(halfword, funct3);
        case 0b01U:
            return DecodeQ1(halfword, funct3);
        case 0b10U:
            return DecodeQ2(halfword, funct3);
        default:
            return std::nullopt;
    }
}

}  // namespace prism
