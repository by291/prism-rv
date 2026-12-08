#pragma once

// =============================================================================
// ir/ir_op.hpp — Platform-Independent Flat IR Opcode Definitions & Semantics
// =============================================================================
//
// Defines the table-driven TCG-inspired intermediate representation (`IrOp`),
// branch comparison codes (`CondCode`), guest memory access widths (`MemWidth`),
// and virtual temporary identifier (`IrTemp`) shared across the RISC-V frontend,
// verifier, printer, optimizer, reference IR interpreter, linear-scan register
// allocator, and JIT backends.
//
// ARCHITECTURAL INVARIANTS:
// 1. All IR temporaries are 64-bit untyped bit containers (`uint64_t`); 32-bit
//    RISC-V `W` instructions (`ADD_W`..`SHR_SW`) compute on low 32 bits and
//    explicitly sign-extend bit 31 into bits [63:32].
// 2. Pure ALU semantics (`EvalIrAlu`, `EvalIrCond`) implement exact RISC-V
//    RV64I/M/Zbb/Zbc/Zicond behavior (including `DIV`/`REM` by zero,
//    `INT_MIN / -1`, 6-bit / 5-bit shift masks, and 128-bit high products) in
//    one shared constexpr home used by both `IrOptimizer` (constant folding)
//    and `IrInterpreter`.
// 3. Opcode enumerators, mnemonics, source arities, destination rules, and
//    semantic/barrier/side-effect flags are generated in lockstep from
//    `src/ir/ir_ops.def` into `enum class IrOp` and `kIrOpTable` so downstream
//    passes never maintain divergent per-opcode switches or parallel lists.
// =============================================================================

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

#include "core/types.hpp"

namespace prism {

// Virtual temporary register identifier inside a single `IrBlock`.
using IrTemp = uint16_t;

// Sentinel denoting an unused `IrTemp` operand or destination slot.
inline constexpr IrTemp kInvalidTemp = 0xFFFF;

// Comparison predicates used by `IrOp::SET_COND` and `IrOp::BRANCH_COND`.
enum class CondCode : uint8_t {
  EQ = 0,    // Signed/unsigned equality (`lhs == rhs`).
  NE = 1,    // Signed/unsigned inequality (`lhs != rhs`).
  LT = 2,    // Signed less-than (`int64(lhs) < int64(rhs)`).
  LT_U = 3,  // Unsigned less-than (`lhs < rhs`).
  GE = 4,    // Signed greater-or-equal (`int64(lhs) >= int64(rhs)`).
  GE_U = 5,  // Unsigned greater-or-equal (`lhs >= rhs`).
};

// Platform-independent flat 3-address IR opcode set, generated in lockstep
// with `kIrOpTable` from `src/ir/ir_ops.def` (`CONST_I64 = 0` .. `COUNT = 72`).
enum class IrOp : uint8_t {
#define PRISM_IR_OP(ENUM_NAME, NAME, NUM_SRCS, DST_KIND, FLAGS) ENUM_NAME,
#include "ir/ir_ops.def"
#undef PRISM_IR_OP

  // Sentinel equal to the number of valid `IrOp` enumerators (must remain last).
  COUNT,
};

// Destination temporary requirement for an `IrOp`.
enum class IrOpDstKind : uint8_t {
  NONE = 0,      // Must have `dst == kInvalidTemp`.
  REQUIRED = 1,  // Must define a valid destination temporary (`dst < temp_count`).
  OPTIONAL = 2,  // May define `dst` or leave `dst == kInvalidTemp` (`CALL_HELPER`).
};

// Semantic property bitflags stored in `kIrOpTable` (single source of truth).
namespace ir_op_flag {
inline constexpr uint16_t kNone = 0U;
inline constexpr uint16_t kBinaryAlu = 1U << 0;  // Pure 2-operand integer ALU op.
inline constexpr uint16_t kUnaryAlu = 1U << 1;   // Pure 1-operand value op (`MOV`, ext, bitmanip).
inline constexpr uint16_t kSext32 = 1U << 2;     // Output is guaranteed sign-extended from bit 31.
inline constexpr uint16_t kCanTrap = 1U << 3;    // May raise synchronous trap or invoke C++ helper.
inline constexpr uint16_t kTerminator = 1U << 4;  // Exits the Translation Block.
inline constexpr uint16_t kGprBarrier = 1U << 5;  // Requires dirty GPRs/FPRs flushed beforehand.
inline constexpr uint16_t kSideEffect = 1U << 6;  // Must survive dead-code elimination.
inline constexpr uint16_t kShift = 1U << 7;       // Shift/rotate op (`src2` is shift/rotate count).
inline constexpr uint16_t kZext32 = 1U << 8;      // Output is guaranteed zero-extended in [63:32].
inline constexpr uint16_t kMemSlow = 1U << 9;     // SoftTLB guest memory op with cold slow path.
}  // namespace ir_op_flag

// Side-effect classification stored in `IrInst::subop` for `IrOp::CALL_HELPER`.
enum class CallHelperEffect : uint8_t {
  // Default conservative mode: helper may read/write any `CpuState::{gpr,fpr}` slot.
  CLOBBER_ALL = 0,
  // Pure FP/state helper (e.g., SoftFloat `fp_arith`/`fp_fma`/`fp_cmp`/`fp_cvt`):
  // never modifies `CpuState::gpr`, so `IrOptimizer` can keep read-only GPR cache warm.
  PRESERVES_GPR = 1,
};

// Centralized static descriptor for a single `IrOp` enumerator.
struct IrOpDesc {
  std::string_view name;
  uint8_t num_srcs;      // Fixed source temp count in `{src1, src2}` (`0` for `CALL_HELPER`).
  IrOpDstKind dst_kind;  // Whether `dst` is forbidden, required, or optional.
  uint16_t flags;        // Bitmask of `ir_op_flag::k*`.
};

// Single source of truth for all `IrOp` metadata, indexed directly by `IrOp`.
inline constexpr std::array<IrOpDesc, static_cast<size_t>(IrOp::COUNT)> kIrOpTable = {{
#define PRISM_IR_OP(ENUM_NAME, NAME, NUM_SRCS, DST_KIND, FLAGS) \
  IrOpDesc{NAME, NUM_SRCS, DST_KIND, FLAGS},
#include "ir/ir_ops.def"
#undef PRISM_IR_OP
}};

namespace ir_detail {

// Compile-time validation of `kIrOpTable` structural and semantic invariants.
consteval bool ValidateIrOpTable() noexcept {
  if (static_cast<uint8_t>(IrOp::CONST_I64) != 0U) {
    return false;
  }
  if (kIrOpTable.size() != static_cast<size_t>(IrOp::COUNT)) {
    return false;
  }
  if (static_cast<size_t>(IrOp::COUNT) != 72U) {
    return false;
  }

  constexpr uint16_t kMemSlowRequired =
      ir_op_flag::kCanTrap | ir_op_flag::kGprBarrier | ir_op_flag::kSideEffect;

  for (const IrOpDesc& desc : kIrOpTable) {
    if (desc.name.empty() || desc.num_srcs > 2U) {
      return false;
    }

    const bool is_binary = (desc.flags & ir_op_flag::kBinaryAlu) != 0U;
    const bool is_unary = (desc.flags & ir_op_flag::kUnaryAlu) != 0U;
    if (is_binary && is_unary) {
      return false;
    }
    if (is_binary && (desc.num_srcs != 2U || desc.dst_kind != IrOpDstKind::REQUIRED)) {
      return false;
    }
    if (is_unary && (desc.num_srcs != 1U || desc.dst_kind != IrOpDstKind::REQUIRED)) {
      return false;
    }
    if ((desc.flags & ir_op_flag::kShift) != 0U && !is_binary) {
      return false;
    }
    if ((desc.flags & ir_op_flag::kMemSlow) != 0U &&
        (desc.flags & kMemSlowRequired) != kMemSlowRequired) {
      return false;
    }
  }

  return true;
}

}  // namespace ir_detail

static_assert(ir_detail::ValidateIrOpTable(), "kIrOpTable structural/semantic invariants failed");

// True for valid `IrOp` enumerators (`0 <= op < IrOp::COUNT`).
constexpr bool IsValidIrOp(IrOp op) noexcept {
  return static_cast<size_t>(op) < static_cast<size_t>(IrOp::COUNT);
}

// Fallback descriptor returned by `GetIrOpDesc` for out-of-range opcodes.
inline constexpr IrOpDesc kUnknownIrOpDesc{"unknown", 0, IrOpDstKind::NONE, ir_op_flag::kNone};

// Returns the static descriptor for `op` (or `kUnknownIrOpDesc` if out of range).
constexpr const IrOpDesc& GetIrOpDesc(IrOp op) noexcept {
  return IsValidIrOp(op) ? kIrOpTable[static_cast<size_t>(op)] : kUnknownIrOpDesc;
}

// Returns the canonical lowercase mnemonic for `op`.
constexpr std::string_view IrOpName(IrOp op) noexcept {
  return GetIrOpDesc(op).name;
}

// Returns the lowercase mnemonic for `cc`.
constexpr std::string_view CondCodeName(CondCode cc) noexcept {
  switch (cc) {
    case CondCode::EQ:
      return "eq";
    case CondCode::NE:
      return "ne";
    case CondCode::LT:
      return "lt";
    case CondCode::LT_U:
      return "ltu";
    case CondCode::GE:
      return "ge";
    case CondCode::GE_U:
      return "geu";
  }

  return "?";
}

// True for 2-operand pure integer ALU ops.
constexpr bool IrOpIsBinaryAlu(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kBinaryAlu) != 0U;
}

// True for 1-operand pure value ops (`MOV`, extensions, `CLZ*`, `CTZ*`, `CPOP*`, `REV8`, `ORC_B`).
constexpr bool IrOpIsUnaryAlu(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kUnaryAlu) != 0U;
}

// True for ops whose 64-bit output is guaranteed sign-extended from bit 31.
constexpr bool IrOpIsSext32(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kSext32) != 0U;
}

// True for ops whose 64-bit output is guaranteed zero-extended in bits `[63:32]`.
constexpr bool IrOpIsZext32(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kZext32) != 0U;
}

// True for shift and rotate ops whose `src2` is a shift/rotate count.
constexpr bool IrOpIsShift(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kShift) != 0U;
}

// True for SoftTLB-backed guest memory ops that branch to a cold slow-path stub.
constexpr bool IrOpIsMemSlow(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kMemSlow) != 0U;
}

// True for ops that MUST define a non-`kInvalidTemp` destination temporary.
// (`CALL_HELPER` optionally defines `dst` when `dst != kInvalidTemp`.)
constexpr bool IrOpRequiresDst(IrOp op) noexcept {
  return GetIrOpDesc(op).dst_kind == IrOpDstKind::REQUIRED;
}

// True for ops that can raise a synchronous trap or invoke C++ runtime code.
constexpr bool IrOpCanTrap(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kCanTrap) != 0U;
}

// True for ops that terminate a path out of the Translation Block.
constexpr bool IrOpIsTerminator(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kTerminator) != 0U;
}

// True for ops that require dirty cached guest GPRs/FPRs to be flushed beforehand.
constexpr bool IrOpIsGprBarrier(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kGprBarrier) != 0U;
}

// True for ops that have observable side effects and must survive DCE even if
// their `dst` is unused (`GUEST_LOAD` can fault or trigger MMIO read effects).
constexpr bool IrOpHasSideEffects(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kSideEffect) != 0U;
}

// Exact unsigned 64x64 -> high 64-bit product in standard C++20 without
// non-standard `__int128` extensions (clean under `-Wpedantic`).
constexpr uint64_t Mulhu64(uint64_t a, uint64_t b) noexcept {
  const uint64_t a_lo = static_cast<uint32_t>(a);
  const uint64_t a_hi = a >> 32;
  const uint64_t b_lo = static_cast<uint32_t>(b);
  const uint64_t b_hi = b >> 32;

  const uint64_t p00 = a_lo * b_lo;
  const uint64_t p01 = a_lo * b_hi;
  const uint64_t p10 = a_hi * b_lo;
  const uint64_t p11 = a_hi * b_hi;

  const uint64_t mid = (p00 >> 32) + static_cast<uint32_t>(p01) + static_cast<uint32_t>(p10);
  return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

// Portable 64-bit byte reversal (RV64 `Zbb` `rev8`).
constexpr uint64_t ByteSwap64(uint64_t x) noexcept {
  return ((x & 0x00000000000000FFULL) << 56) | ((x & 0x000000000000FF00ULL) << 40) |
         ((x & 0x0000000000FF0000ULL) << 24) | ((x & 0x00000000FF000000ULL) << 8) |
         ((x & 0x000000FF00000000ULL) >> 8) | ((x & 0x0000FF0000000000ULL) >> 24) |
         ((x & 0x00FF000000000000ULL) >> 40) | ((x & 0xFF00000000000000ULL) >> 56);
}

// Per-byte bitwise OR-combine (RV64 `Zbb` `orc.b`): each non-zero byte becomes
// `0xFF` and each zero byte stays `0x00`.
constexpr uint64_t OrcB64(uint64_t x) noexcept {
  uint64_t out = 0;
  for (unsigned shift = 0; shift < 64U; shift += 8U) {
    if (((x >> shift) & 0xFFULL) != 0ULL) {
      out |= (0xFFULL << shift);
    }
  }
  return out;
}

// Low 64 bits of 64x64 carry-less product (RV64 `Zbc` `clmul`).
constexpr uint64_t Clmul64(uint64_t a, uint64_t b) noexcept {
  uint64_t out = 0;
  for (unsigned i = 0; i < 64U; ++i) {
    if (((b >> i) & 1ULL) != 0ULL) {
      out ^= (a << i);
    }
  }
  return out;
}

// High 64 bits of 64x64 carry-less product (RV64 `Zbc` `clmulh`).
constexpr uint64_t Clmulh64(uint64_t a, uint64_t b) noexcept {
  uint64_t out = 0;
  for (unsigned i = 1; i < 64U; ++i) {
    if (((b >> i) & 1ULL) != 0ULL) {
      out ^= (a >> (64U - i));
    }
  }
  return out;
}

// Bits `[126:63]` of 64x64 carry-less product (RV64 `Zbc` `clmulr`).
constexpr uint64_t Clmulr64(uint64_t a, uint64_t b) noexcept {
  uint64_t out = 0;
  for (unsigned i = 0; i < 64U; ++i) {
    if (((b >> i) & 1ULL) != 0ULL) {
      out ^= (a >> (63U - i));
    }
  }
  return out;
}

// Evaluates a `CondCode` predicate over two 64-bit operands.
constexpr bool EvalIrCond(CondCode cc, uint64_t lhs, uint64_t rhs) noexcept {
  switch (cc) {
    case CondCode::EQ:
      return lhs == rhs;
    case CondCode::NE:
      return lhs != rhs;
    case CondCode::LT:
      return static_cast<int64_t>(lhs) < static_cast<int64_t>(rhs);
    case CondCode::LT_U:
      return lhs < rhs;
    case CondCode::GE:
      return static_cast<int64_t>(lhs) >= static_cast<int64_t>(rhs);
    case CondCode::GE_U:
      return lhs >= rhs;
  }

  return false;
}

// Evaluates any pure integer ALU / extension / bitmanip / Zicond op (`MOV`,
// `ADD`..`SHR_SW`, `SEXT8`..`ZEXT32`, `ANDN`..`CZERO_NEZ`) using exact RISC-V
// RV64I/M/Zbb/Zbc/Zicond semantics.
constexpr uint64_t EvalIrAlu(IrOp op, uint64_t lhs, uint64_t rhs) noexcept {
  switch (op) {
    case IrOp::MOV:
      return lhs;
    case IrOp::ADD:
      return lhs + rhs;
    case IrOp::SUB:
      return lhs - rhs;
    case IrOp::MUL:
      return lhs * rhs;
    case IrOp::MUL_H: {
      // Signed correction over `mulhu64`: subtract `b` if `a < 0` and `a` if
      // `b < 0` because `u_a * u_b` adds `2^64 * ([a<0]*u_b + [b<0]*u_a)`.
      uint64_t hi = Mulhu64(lhs, rhs);
      if (static_cast<int64_t>(lhs) < 0) {
        hi -= rhs;
      }
      if (static_cast<int64_t>(rhs) < 0) {
        hi -= lhs;
      }
      return hi;
    }
    case IrOp::MUL_HU:
      return Mulhu64(lhs, rhs);
    case IrOp::MUL_HSU: {
      uint64_t hi = Mulhu64(lhs, rhs);
      if (static_cast<int64_t>(lhs) < 0) {
        hi -= rhs;
      }
      return hi;
    }
    case IrOp::DIV: {
      const int64_t a = static_cast<int64_t>(lhs);
      const int64_t b = static_cast<int64_t>(rhs);
      if (b == 0) {
        return ~uint64_t{0};
      }
      if (a == std::numeric_limits<int64_t>::min() && b == -1) {
        return static_cast<uint64_t>(a);
      }
      return static_cast<uint64_t>(a / b);
    }
    case IrOp::DIV_U:
      return rhs == 0 ? ~uint64_t{0} : (lhs / rhs);
    case IrOp::REM: {
      const int64_t a = static_cast<int64_t>(lhs);
      const int64_t b = static_cast<int64_t>(rhs);
      if (b == 0) {
        return lhs;
      }
      if (a == std::numeric_limits<int64_t>::min() && b == -1) {
        return 0;
      }
      return static_cast<uint64_t>(a % b);
    }
    case IrOp::REM_U:
      return rhs == 0 ? lhs : (lhs % rhs);
    case IrOp::AND:
      return lhs & rhs;
    case IrOp::OR:
      return lhs | rhs;
    case IrOp::XOR:
      return lhs ^ rhs;
    case IrOp::SHL:
      return lhs << (rhs & 63ULL);
    case IrOp::SHR_U:
      return lhs >> (rhs & 63ULL);
    case IrOp::SHR_S:
      return static_cast<uint64_t>(static_cast<int64_t>(lhs) >> (rhs & 63ULL));
    case IrOp::ADD_W:
      return Sext32(static_cast<uint32_t>(lhs) + static_cast<uint32_t>(rhs));
    case IrOp::SUB_W:
      return Sext32(static_cast<uint32_t>(lhs) - static_cast<uint32_t>(rhs));
    case IrOp::MUL_W:
      return Sext32(static_cast<uint32_t>(lhs) * static_cast<uint32_t>(rhs));
    case IrOp::DIV_W: {
      const int32_t a = static_cast<int32_t>(static_cast<uint32_t>(lhs));
      const int32_t b = static_cast<int32_t>(static_cast<uint32_t>(rhs));
      if (b == 0) {
        return ~uint64_t{0};
      }
      if (a == std::numeric_limits<int32_t>::min() && b == -1) {
        return Sext32(static_cast<uint32_t>(a));
      }
      return static_cast<uint64_t>(static_cast<int64_t>(a / b));
    }
    case IrOp::DIV_UW: {
      const uint32_t a = static_cast<uint32_t>(lhs);
      const uint32_t b = static_cast<uint32_t>(rhs);
      return b == 0 ? ~uint64_t{0} : Sext32(a / b);
    }
    case IrOp::REM_W: {
      const int32_t a = static_cast<int32_t>(static_cast<uint32_t>(lhs));
      const int32_t b = static_cast<int32_t>(static_cast<uint32_t>(rhs));
      if (b == 0) {
        return static_cast<uint64_t>(static_cast<int64_t>(a));
      }
      if (a == std::numeric_limits<int32_t>::min() && b == -1) {
        return 0;
      }
      return static_cast<uint64_t>(static_cast<int64_t>(a % b));
    }
    case IrOp::REM_UW: {
      const uint32_t a = static_cast<uint32_t>(lhs);
      const uint32_t b = static_cast<uint32_t>(rhs);
      return b == 0 ? Sext32(a) : Sext32(a % b);
    }
    case IrOp::SHL_W:
      return Sext32(static_cast<uint32_t>(lhs) << (rhs & 31ULL));
    case IrOp::SHR_UW:
      return Sext32(static_cast<uint32_t>(lhs) >> (rhs & 31ULL));
    case IrOp::SHR_SW: {
      const int32_t a = static_cast<int32_t>(static_cast<uint32_t>(lhs));
      return static_cast<uint64_t>(static_cast<int64_t>(a >> (rhs & 31ULL)));
    }
    case IrOp::SEXT8:
      return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(lhs)));
    case IrOp::SEXT16:
      return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(lhs)));
    case IrOp::ZEXT16:
      return static_cast<uint64_t>(static_cast<uint16_t>(lhs));
    case IrOp::SEXT32:
      return Sext32(static_cast<uint32_t>(lhs));
    case IrOp::ZEXT32:
      return static_cast<uint64_t>(static_cast<uint32_t>(lhs));
    case IrOp::ANDN:
      return lhs & ~rhs;
    case IrOp::ORN:
      return lhs | ~rhs;
    case IrOp::XNOR:
      return ~(lhs ^ rhs);
    case IrOp::MIN:
      return (static_cast<int64_t>(lhs) < static_cast<int64_t>(rhs)) ? lhs : rhs;
    case IrOp::MIN_U:
      return (lhs < rhs) ? lhs : rhs;
    case IrOp::MAX:
      return (static_cast<int64_t>(lhs) > static_cast<int64_t>(rhs)) ? lhs : rhs;
    case IrOp::MAX_U:
      return (lhs > rhs) ? lhs : rhs;
    case IrOp::ROL:
      return std::rotl(lhs, static_cast<int>(rhs & 63ULL));
    case IrOp::ROR:
      return std::rotr(lhs, static_cast<int>(rhs & 63ULL));
    case IrOp::ROL_W:
      return Sext32(std::rotl(static_cast<uint32_t>(lhs), static_cast<int>(rhs & 31ULL)));
    case IrOp::ROR_W:
      return Sext32(std::rotr(static_cast<uint32_t>(lhs), static_cast<int>(rhs & 31ULL)));
    case IrOp::CLZ:
      return static_cast<uint64_t>(std::countl_zero(lhs));
    case IrOp::CLZ_W:
      return static_cast<uint64_t>(std::countl_zero(static_cast<uint32_t>(lhs)));
    case IrOp::CTZ:
      return static_cast<uint64_t>(std::countr_zero(lhs));
    case IrOp::CTZ_W:
      return static_cast<uint64_t>(std::countr_zero(static_cast<uint32_t>(lhs)));
    case IrOp::CPOP:
      return static_cast<uint64_t>(std::popcount(lhs));
    case IrOp::CPOP_W:
      return static_cast<uint64_t>(std::popcount(static_cast<uint32_t>(lhs)));
    case IrOp::REV8:
      return ByteSwap64(lhs);
    case IrOp::ORC_B:
      return OrcB64(lhs);
    case IrOp::CLMUL:
      return Clmul64(lhs, rhs);
    case IrOp::CLMUL_H:
      return Clmulh64(lhs, rhs);
    case IrOp::CLMUL_R:
      return Clmulr64(lhs, rhs);
    case IrOp::CZERO_EQZ:
      return (rhs == 0ULL) ? 0ULL : lhs;
    case IrOp::CZERO_NEZ:
      return (rhs != 0ULL) ? 0ULL : lhs;
    default:
      return 0;
  }
}

}  // namespace prism
