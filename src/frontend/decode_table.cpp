// =============================================================================
// frontend/decode_table.cpp — Declarative Table-Driven RISC-V Decoder
// =============================================================================

#include "frontend/decode_table.hpp"

#include <array>
#include <span>

#include "frontend/rvc_decoder.hpp"

namespace prism {
namespace {

constexpr std::array<std::span<const DecodeEntry>, 8> kExtensionTables = {{
    kRviTable,
    kRvmTable,
    kRvaTable,
    kRvbTable,
    kRvfTable,
    kRvdTable,
    kZicsrTable,
    kPrivTable,
}};

constexpr size_t kNumMajorOpcodes = 32;
constexpr size_t kTotalDecodeEntries = kRviTable.size() + kRvmTable.size() + kRvaTable.size() +
                                       kRvbTable.size() + kRvfTable.size() + kRvdTable.size() +
                                       kZicsrTable.size() + kPrivTable.size();

// Compile-time 32-bucket major-opcode index over all declarative decode tables.
// Every 32-bit RISC-V instruction fixes bits `[6:0]` (`(mask & 0x7F) == 0x7F`
// with low two bits `0b11`), so bits `[6:2]` partition all 160 entries into
// 32 contiguous slices while preserving exact declaration order within each
// bucket. Copying `DecodeEntry` by value keeps each bucket L1-contiguous.
struct MajorOpBuckets {
  std::array<DecodeEntry, kTotalDecodeEntries> entries{};
  std::array<uint16_t, kNumMajorOpcodes> offsets{};
  std::array<uint16_t, kNumMajorOpcodes> counts{};
  bool valid = true;
};

constexpr MajorOpBuckets BuildMajorOpBuckets() noexcept {
  MajorOpBuckets buckets{};

  // Pass 1: Validate every entry fixes bits [6:0] with `0b11` and count per bucket.
  for (const auto table : kExtensionTables) {
    for (const DecodeEntry& entry : table) {
      if ((entry.mask & 0x7FU) != 0x7FU || (entry.match & 0x3U) != 0x3U) {
        buckets.valid = false;
        return buckets;
      }
      const size_t major = (entry.match >> 2) & 0x1FU;
      ++buckets.counts[major];
    }
  }

  // Compute prefix-sum bucket offsets in the flat contiguous array.
  std::array<uint16_t, kNumMajorOpcodes> cursor{};
  uint16_t next_offset = 0;
  for (size_t major = 0; major < kNumMajorOpcodes; ++major) {
    buckets.offsets[major] = next_offset;
    cursor[major] = next_offset;
    next_offset = static_cast<uint16_t>(next_offset + buckets.counts[major]);
  }

  // Pass 2: Populate each bucket in exact `kExtensionTables` declaration order.
  for (const auto table : kExtensionTables) {
    for (const DecodeEntry& entry : table) {
      const size_t major = (entry.match >> 2) & 0x1FU;
      buckets.entries[cursor[major]++] = entry;
    }
  }

  return buckets;
}

constexpr MajorOpBuckets kMajorOpBuckets = BuildMajorOpBuckets();
static_assert(kMajorOpBuckets.valid,
              "Every DecodeEntry must fix opcode bits [6:0] with low two bits == 0b11");

constexpr RegIdx ExtractRd(uint32_t word) noexcept {
  return static_cast<RegIdx>((word >> 7) & 0x1FU);
}

constexpr RegIdx ExtractRs1(uint32_t word) noexcept {
  return static_cast<RegIdx>((word >> 15) & 0x1FU);
}

constexpr RegIdx ExtractRs2(uint32_t word) noexcept {
  return static_cast<RegIdx>((word >> 20) & 0x1FU);
}

constexpr RegIdx ExtractRs3(uint32_t word) noexcept {
  return static_cast<RegIdx>((word >> 27) & 0x1FU);
}

constexpr uint8_t ExtractRm(uint32_t word) noexcept {
  return static_cast<uint8_t>((word >> 12) & 0x7U);
}

constexpr int64_t ExtractSImm(uint32_t word) noexcept {
  const uint64_t raw = (BitSlice(word, 25U, 7U) << 5) | BitSlice(word, 7U, 5U);
  return SignExtend(raw, 12U);
}

constexpr int64_t ExtractBImm(uint32_t word) noexcept {
  const uint64_t raw = (BitSlice(word, 8U, 4U) << 1) | (BitSlice(word, 25U, 6U) << 5) |
                       (BitSlice(word, 7U, 1U) << 11) | (BitSlice(word, 31U, 1U) << 12);
  return SignExtend(raw, 13U);
}

constexpr int64_t ExtractJImm(uint32_t word) noexcept {
  const uint64_t raw = (BitSlice(word, 21U, 10U) << 1) | (BitSlice(word, 20U, 1U) << 11) |
                       (BitSlice(word, 12U, 8U) << 12) | (BitSlice(word, 31U, 1U) << 20);
  return SignExtend(raw, 21U);
}

constexpr DecodedInst MakeIllegal(uint8_t len, uint32_t raw) noexcept {
  DecodedInst inst{};
  inst.op = RvOpcode::ILLEGAL;
  inst.len = len;
  inst.raw = raw;
  return inst;
}

DecodedInst DecodeMatchedEntry(uint32_t word, const DecodeEntry& entry) noexcept {
  DecodedInst inst{};
  inst.op = entry.op;
  inst.group = entry.group;
  inst.ext = entry.ext;
  inst.len = 4;
  inst.is_compressed = false;
  inst.raw = word;

  switch (entry.format) {
    case InstFormat::R:
      inst.rd = ExtractRd(word);
      inst.rs1 = ExtractRs1(word);
      inst.rs2 = ExtractRs2(word);
      break;
    case InstFormat::I:
      inst.rd = ExtractRd(word);
      inst.rs1 = ExtractRs1(word);
      inst.imm = SignExtend(word >> 20, 12U);
      break;
    case InstFormat::I_SHAMT6:
      inst.rd = ExtractRd(word);
      inst.rs1 = ExtractRs1(word);
      inst.imm = static_cast<int64_t>((word >> 20) & 0x3FU);
      break;
    case InstFormat::I_SHAMT5:
      inst.rd = ExtractRd(word);
      inst.rs1 = ExtractRs1(word);
      inst.imm = static_cast<int64_t>((word >> 20) & 0x1FU);
      break;
    case InstFormat::S:
      inst.rs1 = ExtractRs1(word);
      inst.rs2 = ExtractRs2(word);
      inst.imm = ExtractSImm(word);
      break;
    case InstFormat::B:
      inst.rs1 = ExtractRs1(word);
      inst.rs2 = ExtractRs2(word);
      inst.imm = ExtractBImm(word);
      break;
    case InstFormat::U:
      inst.rd = ExtractRd(word);
      inst.imm = SignExtend(word & 0xFFFFF000U, 32U);
      break;
    case InstFormat::J:
      inst.rd = ExtractRd(word);
      inst.imm = ExtractJImm(word);
      break;
    case InstFormat::AMO:
      inst.rd = ExtractRd(word);
      inst.rs1 = ExtractRs1(word);
      inst.rs2 = ExtractRs2(word);
      inst.aq = ((word >> 26) & 0x1U) != 0U;
      inst.rl = ((word >> 25) & 0x1U) != 0U;
      break;
    case InstFormat::CSR:
      inst.rd = ExtractRd(word);
      inst.rs1 = ExtractRs1(word);  // Holds rs1 index or 5-bit unsigned zimm.
      inst.imm = static_cast<int64_t>((word >> 20) & 0xFFFU);
      break;
    case InstFormat::FENCE:
      inst.imm = static_cast<int64_t>((word >> 20) & 0xFFFU);
      break;
    case InstFormat::RS1_RS2:
      inst.rs1 = ExtractRs1(word);
      inst.rs2 = ExtractRs2(word);
      break;
    case InstFormat::R_RM:
      inst.rd = ExtractRd(word);
      inst.rs1 = ExtractRs1(word);
      inst.rs2 = ExtractRs2(word);
      inst.rm = ExtractRm(word);
      break;
    case InstFormat::R4:
      inst.rd = ExtractRd(word);
      inst.rs1 = ExtractRs1(word);
      inst.rs2 = ExtractRs2(word);
      inst.rs3 = ExtractRs3(word);
      inst.rm = ExtractRm(word);
      break;
    case InstFormat::NONE:
      break;
  }

  return inst;
}

}  // namespace

DecodedInst DecodeRv32(uint32_t word) noexcept {
  if ((word & 0x3U) != 0x3U) {
    return MakeIllegal(4, word);
  }

  // O(1) dispatch to the 5-bit major-opcode bucket (`word[6:2]`), then scan
  // only the small contiguous slice matching that major opcode.
  const size_t major = (word >> 2) & 0x1FU;
  const size_t begin = kMajorOpBuckets.offsets[major];
  const size_t end = begin + kMajorOpBuckets.counts[major];

  for (size_t i = begin; i < end; ++i) {
    const DecodeEntry& entry = kMajorOpBuckets.entries[i];
    if ((word & entry.mask) == entry.match) {
      return DecodeMatchedEntry(word, entry);
    }
  }

  return MakeIllegal(4, word);
}

DecodedInst DecodeInstruction(uint32_t raw_bytes, const IsaConfig& isa) noexcept {
  if ((raw_bytes & 0x3U) != 0x3U) {
    const uint16_t halfword = static_cast<uint16_t>(raw_bytes & 0xFFFFU);
    if (!isa.Has(IsaExt::C)) {
      return MakeIllegal(2, halfword);
    }

    const std::optional<DecodedInst> rvc_inst = DecodeRvc(halfword);
    if (!rvc_inst.has_value() || !isa.Has(rvc_inst->ext)) {
      return MakeIllegal(2, halfword);
    }

    return *rvc_inst;
  }

  const DecodedInst inst = DecodeRv32(raw_bytes);
  if (inst.op == RvOpcode::ILLEGAL || !isa.Has(inst.ext)) {
    return MakeIllegal(4, raw_bytes);
  }

  return inst;
}

}  // namespace prism
