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
constexpr RegIdx prime_reg(uint64_t field3) noexcept {
    return static_cast<RegIdx>(8U + (field3 & 0x7ULL));
}

constexpr RegIdx rd_full(uint16_t hw) noexcept {
    return static_cast<RegIdx>(bit_slice(hw, 7U, 5U));
}

constexpr RegIdx rs2_full(uint16_t hw) noexcept {
    return static_cast<RegIdx>(bit_slice(hw, 2U, 5U));
}

constexpr RegIdx rs1_prime(uint16_t hw) noexcept {
    return prime_reg(bit_slice(hw, 7U, 3U));
}

constexpr RegIdx rd2_prime(uint16_t hw) noexcept {
    return prime_reg(bit_slice(hw, 2U, 3U));
}

// CI 6-bit signed immediate: `imm[5] = hw[12]`, `imm[4:0] = hw[6:2]`.
constexpr int64_t ci_simm6(uint16_t hw) noexcept {
    const uint64_t raw = (bit_slice(hw, 12U, 1U) << 5) | bit_slice(hw, 2U, 5U);
    return sign_extend(raw, 6U);
}

// CI/CB 6-bit unsigned shift amount: `shamt[5] = hw[12]`, `shamt[4:0] = hw[6:2]`.
constexpr int64_t c_shamt6(uint16_t hw) noexcept {
    return static_cast<int64_t>((bit_slice(hw, 12U, 1U) << 5) | bit_slice(hw, 2U, 5U));
}

// CL/CS 32-bit word load/store offset (`C.LW`, `C.SW`):
// `uimm[5:3] = hw[12:10]`, `uimm[2] = hw[6]`, `uimm[6] = hw[5]`.
constexpr int64_t cl_cs_word_uimm(uint16_t hw) noexcept {
    const uint64_t uimm =
        (bit_slice(hw, 6U, 1U) << 2) | (bit_slice(hw, 10U, 3U) << 3) | (bit_slice(hw, 5U, 1U) << 6);
    return static_cast<int64_t>(uimm);
}

// CL/CS 64-bit doubleword load/store offset (`C.LD`, `C.SD`):
// `uimm[5:3] = hw[12:10]`, `uimm[7:6] = hw[6:5]`.
constexpr int64_t cl_cs_dword_uimm(uint16_t hw) noexcept {
    const uint64_t uimm = (bit_slice(hw, 10U, 3U) << 3) | (bit_slice(hw, 5U, 2U) << 6);
    return static_cast<int64_t>(uimm);
}

// CB conditional branch offset (`C.BEQZ`, `C.BNEZ`):
// `off[8] = hw[12]`, `off[4:3] = hw[11:10]`, `off[7:6] = hw[6:5]`,
// `off[2:1] = hw[4:3]`, `off[5] = hw[2]`, `off[0] = 0`.
constexpr int64_t cb_branch_offset(uint16_t hw) noexcept {
    const uint64_t raw = (bit_slice(hw, 3U, 2U) << 1) | (bit_slice(hw, 10U, 2U) << 3) |
                         (bit_slice(hw, 2U, 1U) << 5) | (bit_slice(hw, 5U, 2U) << 6) |
                         (bit_slice(hw, 12U, 1U) << 8);
    return sign_extend(raw, 9U);
}

// CJ unconditional jump offset (`C.J`):
// `off[11] = hw[12]`, `off[4] = hw[11]`, `off[9:8] = hw[10:9]`, `off[10] = hw[8]`,
// `off[6] = hw[7]`, `off[7] = hw[6]`, `off[3:1] = hw[5:3]`, `off[5] = hw[2]`, `off[0] = 0`.
constexpr int64_t cj_jump_offset(uint16_t hw) noexcept {
    const uint64_t raw = (bit_slice(hw, 3U, 3U) << 1) | (bit_slice(hw, 11U, 1U) << 4) |
                         (bit_slice(hw, 2U, 1U) << 5) | (bit_slice(hw, 7U, 1U) << 6) |
                         (bit_slice(hw, 6U, 1U) << 7) | (bit_slice(hw, 9U, 2U) << 8) |
                         (bit_slice(hw, 8U, 1U) << 10) | (bit_slice(hw, 12U, 1U) << 11);
    return sign_extend(raw, 12U);
}

constexpr DecodedInst make_rvc(RvOpcode op, RegIdx rd, RegIdx rs1, RegIdx rs2, int64_t imm,
                               uint16_t raw, InstGroup group = InstGroup::Rvi) noexcept {
    DecodedInst inst{};
    inst.op = op;
    inst.group = group;
    inst.ext = IsaExt::I;
    inst.len = 2;
    inst.rd = rd;
    inst.rs1 = rs1;
    inst.rs2 = rs2;
    inst.is_compressed = true;
    inst.imm = imm;
    inst.raw = raw;
    return inst;
}

std::optional<DecodedInst> decode_q0(uint16_t hw, uint16_t funct3) noexcept {
    switch (funct3) {
        case 0b000U: {
            // C.ADDI4SPN: `nzuimm[5:4|9:6|2|3] = hw[12:5]`. `nzuimm == 0` is reserved (incl.
            // 0x0000).
            const uint64_t nzuimm = (bit_slice(hw, 6U, 1U) << 2) | (bit_slice(hw, 5U, 1U) << 3) |
                                    (bit_slice(hw, 11U, 2U) << 4) | (bit_slice(hw, 7U, 4U) << 6);
            if (nzuimm == 0ULL) {
                return std::nullopt;
            }
            return make_rvc(RvOpcode::Addi, rd2_prime(hw), kRegSp, 0, static_cast<int64_t>(nzuimm),
                            hw);
        }
        case 0b010U:  // C.LW rd', offset(rs1')
            return make_rvc(RvOpcode::Lw, rd2_prime(hw), rs1_prime(hw), 0, cl_cs_word_uimm(hw), hw);
        case 0b011U:  // C.LD rd', offset(rs1') (RV64C)
            return make_rvc(RvOpcode::Ld, rd2_prime(hw), rs1_prime(hw), 0, cl_cs_dword_uimm(hw),
                            hw);
        case 0b110U:  // C.SW rs2', offset(rs1')
            return make_rvc(RvOpcode::Sw, 0, rs1_prime(hw), rd2_prime(hw), cl_cs_word_uimm(hw), hw);
        case 0b111U:  // C.SD rs2', offset(rs1') (RV64C)
            return make_rvc(RvOpcode::Sd, 0, rs1_prime(hw), rd2_prime(hw), cl_cs_dword_uimm(hw),
                            hw);
        default:
            // funct3=001 (C.FLD), 100 (Reserved), 101 (C.FSD) are illegal in RV64IMAC.
            return std::nullopt;
    }
}

std::optional<DecodedInst> decode_q1_alu(uint16_t hw) noexcept {
    const uint16_t funct2 = static_cast<uint16_t>(bit_slice(hw, 10U, 2U));
    const RegIdx rd = rs1_prime(hw);

    switch (funct2) {
        case 0b00U:  // C.SRLI (RV64C allows full 6-bit shamt; shamt==0 is legal HINT)
            return make_rvc(RvOpcode::Srli, rd, rd, 0, c_shamt6(hw), hw);
        case 0b01U:  // C.SRAI (RV64C allows full 6-bit shamt; shamt==0 is legal HINT)
            return make_rvc(RvOpcode::Srai, rd, rd, 0, c_shamt6(hw), hw);
        case 0b10U:  // C.ANDI
            return make_rvc(RvOpcode::Andi, rd, rd, 0, ci_simm6(hw), hw);
        case 0b11U: {
            const bool bit12 = bit_slice(hw, 12U, 1U) != 0ULL;
            const uint16_t subop = static_cast<uint16_t>(bit_slice(hw, 5U, 2U));
            const RegIdx rs2 = rd2_prime(hw);

            if (!bit12) {
                static constexpr RvOpcode kCaOps[4] = {
                    RvOpcode::Sub,
                    RvOpcode::Xor,
                    RvOpcode::Or,
                    RvOpcode::And,
                };
                return make_rvc(kCaOps[subop], rd, rd, rs2, 0, hw);
            }

            if (subop == 0b00U) {
                return make_rvc(RvOpcode::Subw, rd, rd, rs2, 0, hw);
            }
            if (subop == 0b01U) {
                return make_rvc(RvOpcode::Addw, rd, rd, rs2, 0, hw);
            }
            // bit12=1 with subop=10 or 11 is reserved in RV64C.
            return std::nullopt;
        }
        default:
            return std::nullopt;
    }
}

std::optional<DecodedInst> decode_q1(uint16_t hw, uint16_t funct3) noexcept {
    const RegIdx rd = rd_full(hw);

    switch (funct3) {
        case 0b000U:  // C.NOP (rd==0) / C.ADDI (rd!=0); zero-imm and rd==0 nonzero-imm are legal
                      // HINTs
            return make_rvc(RvOpcode::Addi, rd, rd, 0, ci_simm6(hw), hw);
        case 0b001U:  // C.ADDIW (RV64C): rd == x0 is reserved
            if (rd == kRegZero) {
                return std::nullopt;
            }
            return make_rvc(RvOpcode::Addiw, rd, rd, 0, ci_simm6(hw), hw);
        case 0b010U:  // C.LI (rd == x0 is a legal HINT)
            return make_rvc(RvOpcode::Addi, rd, kRegZero, 0, ci_simm6(hw), hw);
        case 0b011U: {
            if (rd == kRegSp) {
                // C.ADDI16SP: `nzimm[9] = hw[12]`, `nzimm[4|6|8:7|5] = hw[6:2]`. `nzimm == 0` is
                // reserved.
                const uint64_t raw = (bit_slice(hw, 6U, 1U) << 4) | (bit_slice(hw, 2U, 1U) << 5) |
                                     (bit_slice(hw, 5U, 1U) << 6) | (bit_slice(hw, 3U, 2U) << 7) |
                                     (bit_slice(hw, 12U, 1U) << 9);
                if (raw == 0ULL) {
                    return std::nullopt;
                }
                return make_rvc(RvOpcode::Addi, kRegSp, kRegSp, 0, sign_extend(raw, 10U), hw);
            }

            // C.LUI: `nzimm[17] = hw[12]`, `nzimm[16:12] = hw[6:2]`, `nzimm[11:0] = 0`.
            // `nzimm == 0` is reserved; `rd == x0` with `nzimm != 0` is a legal HINT (Spec §16.4).
            const uint64_t raw = (bit_slice(hw, 12U, 1U) << 17) | (bit_slice(hw, 2U, 5U) << 12);
            if (raw == 0ULL) {
                return std::nullopt;
            }
            return make_rvc(RvOpcode::Lui, rd, 0, 0, sign_extend(raw, 18U), hw);
        }
        case 0b100U:
            return decode_q1_alu(hw);
        case 0b101U:  // C.J -> jal x0, offset
            return make_rvc(RvOpcode::Jal, kRegZero, 0, 0, cj_jump_offset(hw), hw);
        case 0b110U:  // C.BEQZ -> beq rs1', x0, offset
            return make_rvc(RvOpcode::Beq, 0, rs1_prime(hw), kRegZero, cb_branch_offset(hw), hw);
        case 0b111U:  // C.BNEZ -> bne rs1', x0, offset
            return make_rvc(RvOpcode::Bne, 0, rs1_prime(hw), kRegZero, cb_branch_offset(hw), hw);
        default:
            return std::nullopt;
    }
}

std::optional<DecodedInst> decode_q2(uint16_t hw, uint16_t funct3) noexcept {
    const RegIdx rd = rd_full(hw);
    const RegIdx rs2 = rs2_full(hw);

    switch (funct3) {
        case 0b000U:  // C.SLLI (RV64C allows full 6-bit shamt; rd==0 or shamt==0 are legal HINTs)
            return make_rvc(RvOpcode::Slli, rd, rd, 0, c_shamt6(hw), hw);
        case 0b010U: {
            // C.LWSP: `uimm[5] = hw[12]`, `uimm[4:2] = hw[6:4]`, `uimm[7:6] = hw[3:2]`.
            // Encodings with `rd == x0` are reserved.
            if (rd == kRegZero) {
                return std::nullopt;
            }
            const uint64_t uimm = (bit_slice(hw, 4U, 3U) << 2) | (bit_slice(hw, 12U, 1U) << 5) |
                                  (bit_slice(hw, 2U, 2U) << 6);
            return make_rvc(RvOpcode::Lw, rd, kRegSp, 0, static_cast<int64_t>(uimm), hw);
        }
        case 0b011U: {
            // C.LDSP (RV64C): `uimm[5] = hw[12]`, `uimm[4:3] = hw[6:5]`, `uimm[8:6] = hw[4:2]`.
            // Encodings with `rd == x0` are reserved.
            if (rd == kRegZero) {
                return std::nullopt;
            }
            const uint64_t uimm = (bit_slice(hw, 5U, 2U) << 3) | (bit_slice(hw, 12U, 1U) << 5) |
                                  (bit_slice(hw, 2U, 3U) << 6);
            return make_rvc(RvOpcode::Ld, rd, kRegSp, 0, static_cast<int64_t>(uimm), hw);
        }
        case 0b100U: {
            const bool bit12 = bit_slice(hw, 12U, 1U) != 0ULL;
            if (!bit12) {
                if (rs2 == kRegZero) {
                    // C.JR rs1: `rs1 == x0` is reserved.
                    if (rd == kRegZero) {
                        return std::nullopt;
                    }
                    return make_rvc(RvOpcode::Jalr, kRegZero, rd, 0, 0, hw);
                }
                // C.MV rd, rs2 (rd == x0 is a legal HINT).
                return make_rvc(RvOpcode::Add, rd, kRegZero, rs2, 0, hw);
            }

            if (rs2 == kRegZero) {
                if (rd == kRegZero) {
                    // C.EBREAK -> canonical Ebreak dispatched to Priv translator with IsaExt::I.
                    return make_rvc(RvOpcode::Ebreak, 0, 0, 0, 0, hw, InstGroup::Priv);
                }
                // C.JALR rs1 -> jalr x1, 0(rs1).
                return make_rvc(RvOpcode::Jalr, kRegRa, rd, 0, 0, hw);
            }

            // C.ADD rd, rs2 (rd == x0 is a legal HINT).
            return make_rvc(RvOpcode::Add, rd, rd, rs2, 0, hw);
        }
        case 0b110U: {
            // C.SWSP: `uimm[5:2] = hw[12:9]`, `uimm[7:6] = hw[8:7]`.
            const uint64_t uimm = (bit_slice(hw, 9U, 4U) << 2) | (bit_slice(hw, 7U, 2U) << 6);
            return make_rvc(RvOpcode::Sw, 0, kRegSp, rs2, static_cast<int64_t>(uimm), hw);
        }
        case 0b111U: {
            // C.SDSP (RV64C): `uimm[5:3] = hw[12:10]`, `uimm[8:6] = hw[9:7]`.
            const uint64_t uimm = (bit_slice(hw, 10U, 3U) << 3) | (bit_slice(hw, 7U, 3U) << 6);
            return make_rvc(RvOpcode::Sd, 0, kRegSp, rs2, static_cast<int64_t>(uimm), hw);
        }
        default:
            // funct3=001 (C.FLDSP) and 101 (C.FSDSP) are illegal in RV64IMAC.
            return std::nullopt;
    }
}

}  // namespace

std::optional<DecodedInst> decode_rvc(uint16_t halfword) noexcept {
    const uint16_t quadrant = halfword & 0x3U;
    const uint16_t funct3 = static_cast<uint16_t>(bit_slice(halfword, 13U, 3U));

    switch (quadrant) {
        case 0b00U:
            return decode_q0(halfword, funct3);
        case 0b01U:
            return decode_q1(halfword, funct3);
        case 0b10U:
            return decode_q2(halfword, funct3);
        default:
            return std::nullopt;
    }
}

}  // namespace prism
