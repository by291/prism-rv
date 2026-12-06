// =============================================================================
// frontend/decode_table.cpp — Declarative Table-Driven RISC-V Decoder
// =============================================================================

#include "frontend/decode_table.hpp"

#include <array>
#include <span>

#include "frontend/rvc_decoder.hpp"

namespace prism {
namespace {

constexpr std::array<std::span<const DecodeEntry>, 5> kExtensionTables = {{
    kRviTable,
    kRvmTable,
    kRvaTable,
    kZicsrTable,
    kPrivTable,
}};

constexpr RegIdx extract_rd(uint32_t word) noexcept {
    return static_cast<RegIdx>((word >> 7) & 0x1FU);
}

constexpr RegIdx extract_rs1(uint32_t word) noexcept {
    return static_cast<RegIdx>((word >> 15) & 0x1FU);
}

constexpr RegIdx extract_rs2(uint32_t word) noexcept {
    return static_cast<RegIdx>((word >> 20) & 0x1FU);
}

constexpr int64_t extract_s_imm(uint32_t word) noexcept {
    const uint64_t raw = (bit_slice(word, 25U, 7U) << 5) | bit_slice(word, 7U, 5U);
    return sign_extend(raw, 12U);
}

constexpr int64_t extract_b_imm(uint32_t word) noexcept {
    const uint64_t raw = (bit_slice(word, 8U, 4U) << 1) | (bit_slice(word, 25U, 6U) << 5) |
                         (bit_slice(word, 7U, 1U) << 11) | (bit_slice(word, 31U, 1U) << 12);
    return sign_extend(raw, 13U);
}

constexpr int64_t extract_j_imm(uint32_t word) noexcept {
    const uint64_t raw = (bit_slice(word, 21U, 10U) << 1) | (bit_slice(word, 20U, 1U) << 11) |
                         (bit_slice(word, 12U, 8U) << 12) | (bit_slice(word, 31U, 1U) << 20);
    return sign_extend(raw, 21U);
}

constexpr DecodedInst make_illegal(uint8_t len, uint32_t raw) noexcept {
    DecodedInst inst{};
    inst.op = RvOpcode::Illegal;
    inst.len = len;
    inst.raw = raw;
    return inst;
}

DecodedInst decode_entry(uint32_t word, const DecodeEntry& entry) noexcept {
    DecodedInst inst{};
    inst.op = entry.op;
    inst.group = entry.group;
    inst.ext = entry.ext;
    inst.len = 4;
    inst.is_compressed = false;
    inst.raw = word;

    switch (entry.format) {
        case InstFormat::R:
            inst.rd = extract_rd(word);
            inst.rs1 = extract_rs1(word);
            inst.rs2 = extract_rs2(word);
            break;
        case InstFormat::I:
            inst.rd = extract_rd(word);
            inst.rs1 = extract_rs1(word);
            inst.imm = sign_extend(word >> 20, 12U);
            break;
        case InstFormat::IShamt6:
            inst.rd = extract_rd(word);
            inst.rs1 = extract_rs1(word);
            inst.imm = static_cast<int64_t>((word >> 20) & 0x3FU);
            break;
        case InstFormat::IShamt5:
            inst.rd = extract_rd(word);
            inst.rs1 = extract_rs1(word);
            inst.imm = static_cast<int64_t>((word >> 20) & 0x1FU);
            break;
        case InstFormat::S:
            inst.rs1 = extract_rs1(word);
            inst.rs2 = extract_rs2(word);
            inst.imm = extract_s_imm(word);
            break;
        case InstFormat::B:
            inst.rs1 = extract_rs1(word);
            inst.rs2 = extract_rs2(word);
            inst.imm = extract_b_imm(word);
            break;
        case InstFormat::U:
            inst.rd = extract_rd(word);
            inst.imm = sign_extend(word & 0xFFFFF000U, 32U);
            break;
        case InstFormat::J:
            inst.rd = extract_rd(word);
            inst.imm = extract_j_imm(word);
            break;
        case InstFormat::Amo:
            inst.rd = extract_rd(word);
            inst.rs1 = extract_rs1(word);
            inst.rs2 = extract_rs2(word);
            inst.aq = ((word >> 26) & 0x1U) != 0U;
            inst.rl = ((word >> 25) & 0x1U) != 0U;
            break;
        case InstFormat::Csr:
            inst.rd = extract_rd(word);
            inst.rs1 = extract_rs1(word);  // Holds rs1 index or 5-bit unsigned zimm.
            inst.imm = static_cast<int64_t>((word >> 20) & 0xFFFU);
            break;
        case InstFormat::Fence:
            inst.imm = static_cast<int64_t>((word >> 20) & 0xFFFU);
            break;
        case InstFormat::Rs1Rs2:
            inst.rs1 = extract_rs1(word);
            inst.rs2 = extract_rs2(word);
            break;
        case InstFormat::None:
            break;
    }

    return inst;
}

}  // namespace

DecodedInst decode_rv32(uint32_t word) noexcept {
    if ((word & 0x3U) != 0x3U) {
        return make_illegal(4, word);
    }

    for (const auto table : kExtensionTables) {
        for (const DecodeEntry& entry : table) {
            if ((word & entry.mask) == entry.match) {
                return decode_entry(word, entry);
            }
        }
    }

    return make_illegal(4, word);
}

DecodedInst decode_instruction(uint32_t raw_bytes, const IsaConfig& isa) noexcept {
    if ((raw_bytes & 0x3U) != 0x3U) {
        const uint16_t halfword = static_cast<uint16_t>(raw_bytes & 0xFFFFU);
        if (!isa.has(IsaExt::C)) {
            return make_illegal(2, halfword);
        }

        const std::optional<DecodedInst> rvc_inst = decode_rvc(halfword);
        if (!rvc_inst.has_value() || !isa.has(rvc_inst->ext)) {
            return make_illegal(2, halfword);
        }

        return *rvc_inst;
    }

    const DecodedInst inst = decode_rv32(raw_bytes);
    if (inst.op == RvOpcode::Illegal || !isa.has(inst.ext)) {
        return make_illegal(4, raw_bytes);
    }

    return inst;
}

}  // namespace prism
