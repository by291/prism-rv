#pragma once

// =============================================================================
// ir/ir_op.hpp — Platform-Independent Flat IR Opcode Definitions & Semantics
// =============================================================================
//
// Defines the table-driven TCG-inspired intermediate representation (`IrOp`),
// branch comparison codes (`CondCode`), guest memory access widths (`MemWidth`),
// and virtual temporary identifier (`IrTemp`) shared across the RISC-V frontend,
// verifier, printer, optimizer, reference IR interpreter, linear-scan register
// allocator, and ARM64 JIT backend.
//
// ARCHITECTURAL INVARIANTS:
// 1. All IR temporaries are 64-bit untyped bit containers (`uint64_t`); 32-bit
//    RISC-V `W` instructions (`ADD_W`..`SHR_SW`) compute on low 32 bits and
//    explicitly sign-extend bit 31 into bits [63:32].
// 2. Pure ALU semantics (`EvalIrAlu`, `EvalIrCond`) implement exact RISC-V
//    RV64I/M behavior (including `DIV`/`REM` by zero, `INT_MIN / -1`, 6-bit /
//    5-bit shift masks, and 128-bit high products) in one shared constexpr home
//    used by both `IrOptimizer` (constant folding) and `IrInterpreter`.
// 3. Opcode names, source arities, destination rules, and barrier/side-effect
//    flags live exclusively in `kIrOpTable` so downstream passes never maintain
//    divergent per-opcode switches or fragile enum-order range predicates.
// =============================================================================

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

namespace prism {

// Virtual temporary register identifier inside a single `IrBlock`.
using IrTemp = uint16_t;

// Sentinel denoting an unused `IrTemp` operand or destination slot.
inline constexpr IrTemp kInvalidTemp = 0xFFFF;

// Comparison predicates used by `IrOp::SetCond` and `IrOp::BranchCond`.
enum class CondCode : uint8_t {
  EQ = 0,    // Signed/unsigned equality (`lhs == rhs`).
  NE = 1,    // Signed/unsigned inequality (`lhs != rhs`).
  LT = 2,    // Signed less-than (`int64(lhs) < int64(rhs)`).
  LT_U = 3,  // Unsigned less-than (`lhs < rhs`).
  GE = 4,    // Signed greater-or-equal (`int64(lhs) >= int64(rhs)`).
  GE_U = 5,  // Unsigned greater-or-equal (`lhs >= rhs`).
};

// Guest memory access width and sign-extension rule for `GuestLoad`/`GuestStore`.
enum class MemWidth : uint8_t {
  I8 = 0,   // 1-byte load sign-extended to 64 bits (or 1-byte store).
  U8 = 1,   // 1-byte load zero-extended to 64 bits (or 1-byte store).
  I16 = 2,  // 2-byte load sign-extended to 64 bits (or 2-byte store).
  U16 = 3,  // 2-byte load zero-extended to 64 bits (or 2-byte store).
  I32 = 4,  // 4-byte load sign-extended to 64 bits (or 4-byte store).
  U32 = 5,  // 4-byte load zero-extended to 64 bits (or 4-byte store).
  U64 = 6,  // 8-byte load/store.
};

// Platform-independent flat 3-address IR opcode set (Spec §5.3).
enum class IrOp : uint8_t {
  // Constants, moves, and architectural guest GPR/FPR transfers.
  CONST_I64 = 0,      // `dst = imm`
  MOV,                // `dst = src1`
  READ_GPR,           // `dst = cpu.gpr[subop]` (`x0` reads 0)
  WRITE_GPR,          // `cpu.gpr[subop] = src1` (`x0` writes dropped)
  READ_FPR,           // `dst = cpu.fpr[subop]` (`f0` is normal R/W)
  WRITE_FPR,          // `cpu.fpr[subop] = src1` (`f0` is normal R/W)
  READ_PC_PAGE_BASE,  // `dst = cpu.pc_page_base` (active 4 KiB VA page base for pcrel TBs)

  // 64-bit integer ALU.
  ADD,      // `dst = src1 + src2`
  SUB,      // `dst = src1 - src2`
  MUL,      // `dst = src1 * src2` (low 64 bits)
  MUL_H,    // `dst = high64(int64(src1) * int64(src2))`
  MUL_HU,   // `dst = high64(uint64(src1) * uint64(src2))`
  MUL_HSU,  // `dst = high64(int64(src1) * uint64(src2))`
  DIV,      // Signed 64-bit division (`x/0 -> -1`, `MIN/-1 -> MIN`)
  DIV_U,    // Unsigned 64-bit division (`x/0 -> UINT64_MAX`)
  REM,      // Signed 64-bit remainder (`x%0 -> x`, `MIN/-1 -> 0`)
  REM_U,    // Unsigned 64-bit remainder (`x%0 -> x`)
  AND,      // `dst = src1 & src2`
  OR,       // `dst = src1 | src2`
  XOR,      // `dst = src1 ^ src2`
  SHL,      // `dst = src1 << (src2 & 63)`
  SHR_U,    // `dst = src1 >> (src2 & 63)` (logical)
  SHR_S,    // `dst = int64(src1) >> (src2 & 63)` (arithmetic)

  // 32-bit `W`-variant integer ALU (always sign-extended from bit 31 to 64 bits).
  ADD_W,   // `dst = sext32(uint32(src1) + uint32(src2))`
  SUB_W,   // `dst = sext32(uint32(src1) - uint32(src2))`
  MUL_W,   // `dst = sext32(uint32(src1) * uint32(src2))`
  DIV_W,   // Signed 32-bit div, sext32 (`x/0 -> -1`, `INT32_MIN/-1 -> INT32_MIN`)
  DIV_UW,  // Unsigned 32-bit div, sext32 (`x/0 -> -1`)
  REM_W,   // Signed 32-bit rem, sext32 (`x%0 -> sext32(x)`, `INT32_MIN/-1 -> 0`)
  REM_UW,  // Unsigned 32-bit rem, sext32 (`x%0 -> sext32(x)`)
  SHL_W,   // `dst = sext32(uint32(src1) << (src2 & 31))`
  SHR_UW,  // `dst = sext32(uint32(src1) >> (src2 & 31))`
  SHR_SW,  // `dst = sext32(int32(src1) >> (src2 & 31))`

  // Explicit width conversions (sign- and zero-extension).
  SEXT8,   // `dst = sext8(uint8(src1))`
  SEXT16,  // `dst = sext16(uint16(src1))`
  ZEXT16,  // `dst = uint64(uint16(src1))`
  SEXT32,  // `dst = sext32(uint32(src1))`
  ZEXT32,  // `dst = uint64(uint32(src1))`

  // RV64 Bitmanip (`Zbb` / `Zbc`) pure integer ALU ops.
  ANDN,     // `dst = src1 & ~src2`
  ORN,      // `dst = src1 | ~src2`
  XNOR,     // `dst = ~(src1 ^ src2)`
  MIN,      // `dst = min(int64(src1), int64(src2))`
  MIN_U,    // `dst = min(uint64(src1), uint64(src2))`
  MAX,      // `dst = max(int64(src1), int64(src2))`
  MAX_U,    // `dst = max(uint64(src1), uint64(src2))`
  ROL,      // `dst = rotl64(src1, src2 & 63)`
  ROR,      // `dst = rotr64(src1, src2 & 63)`
  ROL_W,    // `dst = sext32(rotl32(uint32(src1), src2 & 31))`
  ROR_W,    // `dst = sext32(rotr32(uint32(src1), src2 & 31))`
  CLZ,      // `dst = countl_zero(uint64(src1))` (`0 -> 64`)
  CLZ_W,    // `dst = countl_zero(uint32(src1))` (`0 -> 32`)
  CTZ,      // `dst = countr_zero(uint64(src1))` (`0 -> 64`)
  CTZ_W,    // `dst = countr_zero(uint32(src1))` (`0 -> 32`)
  CPOP,     // `dst = popcount(uint64(src1))` (`0..64`)
  CPOP_W,   // `dst = popcount(uint32(src1))` (`0..32`)
  REV8,     // `dst = byteswap64(src1)`
  ORC_B,    // Per-byte `dst[i] = (src1[i] != 0) ? 0xFF : 0x00`
  CLMUL,    // Low 64 bits of 128-bit carry-less product `clmul128(src1, src2)`
  CLMUL_H,  // High 64 bits of 128-bit carry-less product `clmul128(src1, src2) >> 64`
  CLMUL_R,  // Bits `[126:63]` of 128-bit carry-less product (`clmul128(src1, src2) >> 63`)

  // RV64 Zicond conditional-zero pure ALU ops.
  CZERO_EQZ,  // `dst = (src2 == 0) ? 0 : src1`
  CZERO_NEZ,  // `dst = (src2 != 0) ? 0 : src1`

  // Comparisons.
  SET_COND,  // `dst = eval_cond(CondCode(subop), src1, src2) ? 1 : 0`

  // SoftTLB-backed guest memory accesses (precise trap boundary).
  GUEST_LOAD,   // `dst = load(MemWidth(subop), vaddr=src1)`
  GUEST_STORE,  // `store(MemWidth(subop), vaddr=src1, val=src2)`
  CBO_ZERO,     // `cbo.zero [src1 & ~63]` (`Zicboz` 64-byte cache-block clear)

  // Control flow and TB exits.
  BRANCH_COND,    // If `eval_cond(CondCode(subop), src1, src2)` jump to IR idx `imm`
  EXIT_DIRECT,    // Exit TB to `imm` (absolute PC, or signed delta from `pc_page_base` when pcrel)
                  // via slot `subop` (`0` or `1`)
  EXIT_INDIRECT,  // Exit TB to dynamic `next_pc = src1` (probing `JumpCache` in JIT)
  EXIT_TRAP,      // Exit TB immediately after a synchronous trap helper (no patch slot)

  // C-ABI runtime helper call: `uint64_t fn(CpuState*, a0, a1, a2, a3)`.
  CALL_HELPER,  // Invokes `imm` (`fn*`) with `helper_args[0..helper_argc-1]`; optional `dst`

  // Full inner-shareable memory barrier (`FENCE` -> ARM64 `dmb ish` / C++ `seq_cst` fence).
  FENCE,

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
inline constexpr uint16_t kUnaryAlu = 1U
                                      << 1;    // Pure 1-operand value op (`MOV`/`SEXT32`/`ZEXT32`).
inline constexpr uint16_t kSext32 = 1U << 2;   // Output is guaranteed sign-extended from bit 31.
inline constexpr uint16_t kCanTrap = 1U << 3;  // May raise synchronous trap or invoke C++ helper.
inline constexpr uint16_t kTerminator = 1U << 4;  // Exits the Translation Block.
inline constexpr uint16_t kGprBarrier = 1U << 5;  // Requires dirty GPRs/FPRs flushed beforehand.
inline constexpr uint16_t kSideEffect = 1U << 6;  // Must survive dead-code elimination.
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
    // Constants, moves, and architectural guest GPR/FPR transfers.
    {"const.i64", 0, IrOpDstKind::REQUIRED, ir_op_flag::kNone},
    {"mov", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu},
    {"read_gpr", 0, IrOpDstKind::REQUIRED, ir_op_flag::kNone},
    {"write_gpr", 1, IrOpDstKind::NONE, ir_op_flag::kSideEffect},
    {"read_fpr", 0, IrOpDstKind::REQUIRED, ir_op_flag::kNone},
    {"write_fpr", 1, IrOpDstKind::NONE, ir_op_flag::kSideEffect},
    {"read_pc_page_base", 0, IrOpDstKind::REQUIRED, ir_op_flag::kNone},

    // 64-bit integer ALU.
    {"add", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"sub", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"mul", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"mulh", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"mulhu", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"mulhsu", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"div", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"divu", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"rem", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"remu", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"and", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"or", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"xor", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"shl", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"shru", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"shrs", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},

    // 32-bit `W`-variant integer ALU (output always sign-extended from bit 31).
    {"addw", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu | ir_op_flag::kSext32},
    {"subw", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu | ir_op_flag::kSext32},
    {"mulw", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu | ir_op_flag::kSext32},
    {"divw", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu | ir_op_flag::kSext32},
    {"divuw", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu | ir_op_flag::kSext32},
    {"remw", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu | ir_op_flag::kSext32},
    {"remuw", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu | ir_op_flag::kSext32},
    {"shlw", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu | ir_op_flag::kSext32},
    {"shruw", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu | ir_op_flag::kSext32},
    {"shrsw", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu | ir_op_flag::kSext32},

    // Explicit width conversions (sign- and zero-extension).
    {"sext8", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu | ir_op_flag::kSext32},
    {"sext16", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu | ir_op_flag::kSext32},
    {"zext16", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu | ir_op_flag::kSext32},
    {"sext32", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu | ir_op_flag::kSext32},
    {"zext32", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu},

    // RV64 Bitmanip (`Zbb` / `Zbc`) pure integer ALU ops.
    {"andn", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"orn", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"xnor", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"min", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"minu", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"max", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"maxu", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"rol", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"ror", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"rolw", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu | ir_op_flag::kSext32},
    {"rorw", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu | ir_op_flag::kSext32},
    {"clz", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu | ir_op_flag::kSext32},
    {"clzw", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu | ir_op_flag::kSext32},
    {"ctz", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu | ir_op_flag::kSext32},
    {"ctzw", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu | ir_op_flag::kSext32},
    {"cpop", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu | ir_op_flag::kSext32},
    {"cpopw", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu | ir_op_flag::kSext32},
    {"rev8", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu},
    {"orc_b", 1, IrOpDstKind::REQUIRED, ir_op_flag::kUnaryAlu},
    {"clmul", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"clmulh", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"clmulr", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},

    // RV64 Zicond conditional-zero pure ALU ops.
    {"czero.eqz", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},
    {"czero.nez", 2, IrOpDstKind::REQUIRED, ir_op_flag::kBinaryAlu},

    // Comparisons.
    {"set_cond", 2, IrOpDstKind::REQUIRED, ir_op_flag::kNone},

    // SoftTLB-backed guest memory accesses (precise trap boundary).
    {"guest_load", 1, IrOpDstKind::REQUIRED,
     ir_op_flag::kCanTrap | ir_op_flag::kGprBarrier | ir_op_flag::kSideEffect},
    {"guest_store", 2, IrOpDstKind::NONE,
     ir_op_flag::kCanTrap | ir_op_flag::kGprBarrier | ir_op_flag::kSideEffect},
    {"cbo.zero", 1, IrOpDstKind::NONE,
     ir_op_flag::kCanTrap | ir_op_flag::kGprBarrier | ir_op_flag::kSideEffect},

    // Control flow and TB exits.
    {"br_cond", 2, IrOpDstKind::NONE, ir_op_flag::kGprBarrier | ir_op_flag::kSideEffect},
    {"exit_direct", 0, IrOpDstKind::NONE,
     ir_op_flag::kTerminator | ir_op_flag::kGprBarrier | ir_op_flag::kSideEffect},
    {"exit_indirect", 1, IrOpDstKind::NONE,
     ir_op_flag::kTerminator | ir_op_flag::kGprBarrier | ir_op_flag::kSideEffect},
    {"exit_trap", 0, IrOpDstKind::NONE,
     ir_op_flag::kTerminator | ir_op_flag::kGprBarrier | ir_op_flag::kSideEffect},

    // C-ABI runtime helper call (`helper_args[0..helper_argc-1]` visited separately).
    {"call_helper", 0, IrOpDstKind::OPTIONAL,
     ir_op_flag::kCanTrap | ir_op_flag::kGprBarrier | ir_op_flag::kSideEffect},

    // Full inner-shareable memory barrier.
    {"fence", 0, IrOpDstKind::NONE, ir_op_flag::kSideEffect},
}};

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

// Returns the lowercase width suffix for `width`.
constexpr std::string_view MemWidthName(MemWidth width) noexcept {
  switch (width) {
    case MemWidth::I8:
      return "i8";
    case MemWidth::U8:
      return "u8";
    case MemWidth::I16:
      return "i16";
    case MemWidth::U16:
      return "u16";
    case MemWidth::I32:
      return "i32";
    case MemWidth::U32:
      return "u32";
    case MemWidth::U64:
      return "u64";
  }

  return "?";
}

// Byte width (`1`, `2`, `4`, or `8`) corresponding to `width`.
constexpr uint8_t MemWidthBytes(MemWidth width) noexcept {
  switch (width) {
    case MemWidth::I8:
    case MemWidth::U8:
      return 1;
    case MemWidth::I16:
    case MemWidth::U16:
      return 2;
    case MemWidth::I32:
    case MemWidth::U32:
      return 4;
    case MemWidth::U64:
      return 8;
  }

  return 0;
}

// True for 2-operand pure integer ALU ops.
constexpr bool IrOpIsBinaryAlu(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kBinaryAlu) != 0U;
}

// True for 1-operand pure value ops (`MOV`, `SEXT32`, `ZEXT32`).
constexpr bool IrOpIsUnaryAlu(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kUnaryAlu) != 0U;
}

// True for ops whose 64-bit output is guaranteed sign-extended from bit 31.
constexpr bool IrOpIsSext32(IrOp op) noexcept {
  return (GetIrOpDesc(op).flags & ir_op_flag::kSext32) != 0U;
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

// Sign-extends the low 32 bits of `v` into a 64-bit unsigned representation.
constexpr uint64_t Sext32(uint32_t v) noexcept {
  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)));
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

// Normalizes a raw guest memory load value according to `width`.
constexpr uint64_t NormalizeLoadValue(MemWidth width, uint64_t raw) noexcept {
  switch (width) {
    case MemWidth::I8:
      return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(raw)));
    case MemWidth::U8:
      return static_cast<uint8_t>(raw);
    case MemWidth::I16:
      return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(raw)));
    case MemWidth::U16:
      return static_cast<uint16_t>(raw);
    case MemWidth::I32:
      return Sext32(static_cast<uint32_t>(raw));
    case MemWidth::U32:
      return static_cast<uint32_t>(raw);
    case MemWidth::U64:
      return raw;
  }

  return raw;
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

// Evaluates any pure integer ALU / extension op (`Mov`, `Add`..`ShrSW`,
// `Sext32`, `Zext32`) using exact RISC-V RV64I/M semantics.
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
