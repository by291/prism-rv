#pragma once

// =============================================================================
// ir/ir_op.hpp — Platform-Independent Flat IR Opcode Definitions & Semantics
// =============================================================================
//
// Defines the ~39-op TCG-inspired intermediate representation (`IrOp`), branch
// comparison codes (`CondCode`), guest memory access widths (`MemWidth`), and
// virtual temporary identifier (`IrTemp`) shared across the RISC-V frontend,
// verifier, printer, optimizer, reference IR interpreter, linear-scan register
// allocator, and ARM64 JIT backend.
//
// ARCHITECTURAL INVARIANTS:
// 1. All IR temporaries are 64-bit untyped bit containers (`uint64_t`); 32-bit
//    RISC-V `W` instructions (`AddW`..`ShrSW`) compute on low 32 bits and
//    explicitly sign-extend bit 31 into bits [63:32].
// 2. Pure ALU semantics (`eval_ir_alu`, `eval_ir_cond`) implement exact RISC-V
//    RV64I/M behavior (including `Div`/`Rem` by zero, `INT_MIN / -1`, 6-bit /
//    5-bit shift masks, and 128-bit high products) in one shared constexpr home
//    used by both `IrOptimizer` (constant folding) and `IrInterpreter`.
// 3. Potentially trapping ops (`GuestLoad`, `GuestStore`, `CallHelper`) and
//    control-flow/exit barriers (`BranchCond`, `ExitDirect`, `ExitIndirect`)
//    act as strict flush boundaries for intra-TB guest GPR caching.
// =============================================================================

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
    CONST_I64 = 0,  // `dst = imm`
    MOV,            // `dst = src1`
    READ_GPR,       // `dst = cpu.gpr[subop]` (`x0` reads 0)
    WRITE_GPR,      // `cpu.gpr[subop] = src1` (`x0` writes dropped)
    READ_FPR,       // `dst = cpu.fpr[subop]` (`f0` is normal R/W)
    WRITE_FPR,      // `cpu.fpr[subop] = src1` (`f0` is normal R/W)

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

    // Explicit 32->64 width conversions.
    SEXT32,  // `dst = sext32(uint32(src1))`
    ZEXT32,  // `dst = uint64(uint32(src1))`

    // Comparisons.
    SET_COND,  // `dst = eval_cond(CondCode(subop), src1, src2) ? 1 : 0`

    // SoftTLB-backed guest memory accesses (precise trap boundary).
    GUEST_LOAD,   // `dst = load(MemWidth(subop), vaddr=src1)`
    GUEST_STORE,  // `store(MemWidth(subop), vaddr=src1, val=src2)`

    // Control flow and TB exits.
    BRANCH_COND,    // If `eval_cond(CondCode(subop), src1, src2)` jump to IR idx `imm`
    EXIT_DIRECT,    // Exit TB to constant `next_pc = imm` via patch slot `subop` (`0` or `1`)
    EXIT_INDIRECT,  // Exit TB to dynamic `next_pc = src1` (probing `JumpCache` in JIT)

    // C-ABI runtime helper call: `uint64_t fn(CpuState*, a0, a1, a2, a3)`.
    CALL_HELPER,  // Invokes `imm` (`fn*`) with `helper_args[0..helper_argc-1]`; optional `dst`
};

// Returns the canonical lowercase mnemonic for `op`.
constexpr std::string_view IrOpName(IrOp op) noexcept {
    switch (op) {
        case IrOp::CONST_I64:
            return "const.i64";
        case IrOp::MOV:
            return "mov";
        case IrOp::READ_GPR:
            return "read_gpr";
        case IrOp::WRITE_GPR:
            return "write_gpr";
        case IrOp::READ_FPR:
            return "read_fpr";
        case IrOp::WRITE_FPR:
            return "write_fpr";
        case IrOp::ADD:
            return "add";
        case IrOp::SUB:
            return "sub";
        case IrOp::MUL:
            return "mul";
        case IrOp::MUL_H:
            return "mulh";
        case IrOp::MUL_HU:
            return "mulhu";
        case IrOp::MUL_HSU:
            return "mulhsu";
        case IrOp::DIV:
            return "div";
        case IrOp::DIV_U:
            return "divu";
        case IrOp::REM:
            return "rem";
        case IrOp::REM_U:
            return "remu";
        case IrOp::AND:
            return "and";
        case IrOp::OR:
            return "or";
        case IrOp::XOR:
            return "xor";
        case IrOp::SHL:
            return "shl";
        case IrOp::SHR_U:
            return "shru";
        case IrOp::SHR_S:
            return "shrs";
        case IrOp::ADD_W:
            return "addw";
        case IrOp::SUB_W:
            return "subw";
        case IrOp::MUL_W:
            return "mulw";
        case IrOp::DIV_W:
            return "divw";
        case IrOp::DIV_UW:
            return "divuw";
        case IrOp::REM_W:
            return "remw";
        case IrOp::REM_UW:
            return "remuw";
        case IrOp::SHL_W:
            return "shlw";
        case IrOp::SHR_UW:
            return "shruw";
        case IrOp::SHR_SW:
            return "shrsw";
        case IrOp::SEXT32:
            return "sext32";
        case IrOp::ZEXT32:
            return "zext32";
        case IrOp::SET_COND:
            return "set_cond";
        case IrOp::GUEST_LOAD:
            return "guest_load";
        case IrOp::GUEST_STORE:
            return "guest_store";
        case IrOp::BRANCH_COND:
            return "br_cond";
        case IrOp::EXIT_DIRECT:
            return "exit_direct";
        case IrOp::EXIT_INDIRECT:
            return "exit_indirect";
        case IrOp::CALL_HELPER:
            return "call_helper";
    }

    return "unknown";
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

// True for valid `IrOp` enumerators.
constexpr bool IsValidIrOp(IrOp op) noexcept {
    return static_cast<uint8_t>(op) <= static_cast<uint8_t>(IrOp::CALL_HELPER);
}

// True for 2-operand pure integer ALU ops (`Add`..`ShrSW`).
constexpr bool IrOpIsBinaryAlu(IrOp op) noexcept {
    return op >= IrOp::ADD && op <= IrOp::SHR_SW;
}

// True for 1-operand pure value ops (`Mov`, `Sext32`, `Zext32`).
constexpr bool IrOpIsUnaryAlu(IrOp op) noexcept {
    return op == IrOp::MOV || op == IrOp::SEXT32 || op == IrOp::ZEXT32;
}

// True for ops that MUST define a non-`kInvalidTemp` destination temporary.
// (`CallHelper` optionally defines `dst` when `dst != kInvalidTemp`.)
constexpr bool IrOpRequiresDst(IrOp op) noexcept {
    return op == IrOp::CONST_I64 || op == IrOp::MOV || op == IrOp::READ_GPR ||
           op == IrOp::READ_FPR || IrOpIsBinaryAlu(op) || op == IrOp::SEXT32 ||
           op == IrOp::ZEXT32 || op == IrOp::SET_COND || op == IrOp::GUEST_LOAD;
}

// True for ops that can raise a synchronous trap or invoke C++ runtime code.
constexpr bool IrOpCanTrap(IrOp op) noexcept {
    return op == IrOp::GUEST_LOAD || op == IrOp::GUEST_STORE || op == IrOp::CALL_HELPER;
}

// True for ops that terminate a path out of the Translation Block.
constexpr bool IrOpIsTerminator(IrOp op) noexcept {
    return op == IrOp::EXIT_DIRECT || op == IrOp::EXIT_INDIRECT;
}

// True for ops that require dirty cached guest GPRs to be flushed beforehand.
constexpr bool IrOpIsGprBarrier(IrOp op) noexcept {
    return IrOpCanTrap(op) || op == IrOp::BRANCH_COND || IrOpIsTerminator(op);
}

// True for ops that have observable side effects and must survive DCE even if
// their `dst` is unused (`GuestLoad` can fault or trigger MMIO read effects).
constexpr bool IrOpHasSideEffects(IrOp op) noexcept {
    return op == IrOp::WRITE_GPR || op == IrOp::WRITE_FPR || IrOpIsGprBarrier(op);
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
        case IrOp::SEXT32:
            return Sext32(static_cast<uint32_t>(lhs));
        case IrOp::ZEXT32:
            return static_cast<uint64_t>(static_cast<uint32_t>(lhs));
        default:
            return 0;
    }
}

}  // namespace prism
