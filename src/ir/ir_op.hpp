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

#pragma once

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
    Eq = 0,   // Signed/unsigned equality (`lhs == rhs`).
    Ne = 1,   // Signed/unsigned inequality (`lhs != rhs`).
    Lt = 2,   // Signed less-than (`int64(lhs) < int64(rhs)`).
    LtU = 3,  // Unsigned less-than (`lhs < rhs`).
    Ge = 4,   // Signed greater-or-equal (`int64(lhs) >= int64(rhs)`).
    GeU = 5,  // Unsigned greater-or-equal (`lhs >= rhs`).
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
    // Constants, moves, and architectural guest GPR transfers.
    ConstI64 = 0,  // `dst = imm`
    Mov,           // `dst = src1`
    ReadGpr,       // `dst = cpu.gpr[subop]` (`x0` reads 0)
    WriteGpr,      // `cpu.gpr[subop] = src1` (`x0` writes dropped)

    // 64-bit integer ALU.
    Add,     // `dst = src1 + src2`
    Sub,     // `dst = src1 - src2`
    Mul,     // `dst = src1 * src2` (low 64 bits)
    MulH,    // `dst = high64(int64(src1) * int64(src2))`
    MulHU,   // `dst = high64(uint64(src1) * uint64(src2))`
    MulHSU,  // `dst = high64(int64(src1) * uint64(src2))`
    Div,     // Signed 64-bit division (`x/0 -> -1`, `MIN/-1 -> MIN`)
    DivU,    // Unsigned 64-bit division (`x/0 -> UINT64_MAX`)
    Rem,     // Signed 64-bit remainder (`x%0 -> x`, `MIN/-1 -> 0`)
    RemU,    // Unsigned 64-bit remainder (`x%0 -> x`)
    And,     // `dst = src1 & src2`
    Or,      // `dst = src1 | src2`
    Xor,     // `dst = src1 ^ src2`
    Shl,     // `dst = src1 << (src2 & 63)`
    ShrU,    // `dst = src1 >> (src2 & 63)` (logical)
    ShrS,    // `dst = int64(src1) >> (src2 & 63)` (arithmetic)

    // 32-bit `W`-variant integer ALU (always sign-extended from bit 31 to 64 bits).
    AddW,   // `dst = sext32(uint32(src1) + uint32(src2))`
    SubW,   // `dst = sext32(uint32(src1) - uint32(src2))`
    MulW,   // `dst = sext32(uint32(src1) * uint32(src2))`
    DivW,   // Signed 32-bit div, sext32 (`x/0 -> -1`, `INT32_MIN/-1 -> INT32_MIN`)
    DivUW,  // Unsigned 32-bit div, sext32 (`x/0 -> -1`)
    RemW,   // Signed 32-bit rem, sext32 (`x%0 -> sext32(x)`, `INT32_MIN/-1 -> 0`)
    RemUW,  // Unsigned 32-bit rem, sext32 (`x%0 -> sext32(x)`)
    ShlW,   // `dst = sext32(uint32(src1) << (src2 & 31))`
    ShrUW,  // `dst = sext32(uint32(src1) >> (src2 & 31))`
    ShrSW,  // `dst = sext32(int32(src1) >> (src2 & 31))`

    // Explicit 32->64 width conversions.
    Sext32,  // `dst = sext32(uint32(src1))`
    Zext32,  // `dst = uint64(uint32(src1))`

    // Comparisons.
    SetCond,  // `dst = eval_cond(CondCode(subop), src1, src2) ? 1 : 0`

    // SoftTLB-backed guest memory accesses (precise trap boundary).
    GuestLoad,   // `dst = load(MemWidth(subop), vaddr=src1)`
    GuestStore,  // `store(MemWidth(subop), vaddr=src1, val=src2)`

    // Control flow and TB exits.
    BranchCond,    // If `eval_cond(CondCode(subop), src1, src2)` jump to IR idx `imm`
    ExitDirect,    // Exit TB to constant `next_pc = imm` via patch slot `subop` (`0` or `1`)
    ExitIndirect,  // Exit TB to dynamic `next_pc = src1` (probing `JumpCache` in JIT)

    // C-ABI runtime helper call: `uint64_t fn(CpuState*, a0, a1, a2, a3)`.
    CallHelper,  // Invokes `imm` (`fn*`) with `helper_args[0..helper_argc-1]`; optional `dst`
};

// Returns the canonical lowercase mnemonic for `op`.
constexpr std::string_view ir_op_name(IrOp op) noexcept {
    switch (op) {
        case IrOp::ConstI64:
            return "const.i64";
        case IrOp::Mov:
            return "mov";
        case IrOp::ReadGpr:
            return "read_gpr";
        case IrOp::WriteGpr:
            return "write_gpr";
        case IrOp::Add:
            return "add";
        case IrOp::Sub:
            return "sub";
        case IrOp::Mul:
            return "mul";
        case IrOp::MulH:
            return "mulh";
        case IrOp::MulHU:
            return "mulhu";
        case IrOp::MulHSU:
            return "mulhsu";
        case IrOp::Div:
            return "div";
        case IrOp::DivU:
            return "divu";
        case IrOp::Rem:
            return "rem";
        case IrOp::RemU:
            return "remu";
        case IrOp::And:
            return "and";
        case IrOp::Or:
            return "or";
        case IrOp::Xor:
            return "xor";
        case IrOp::Shl:
            return "shl";
        case IrOp::ShrU:
            return "shru";
        case IrOp::ShrS:
            return "shrs";
        case IrOp::AddW:
            return "addw";
        case IrOp::SubW:
            return "subw";
        case IrOp::MulW:
            return "mulw";
        case IrOp::DivW:
            return "divw";
        case IrOp::DivUW:
            return "divuw";
        case IrOp::RemW:
            return "remw";
        case IrOp::RemUW:
            return "remuw";
        case IrOp::ShlW:
            return "shlw";
        case IrOp::ShrUW:
            return "shruw";
        case IrOp::ShrSW:
            return "shrsw";
        case IrOp::Sext32:
            return "sext32";
        case IrOp::Zext32:
            return "zext32";
        case IrOp::SetCond:
            return "set_cond";
        case IrOp::GuestLoad:
            return "guest_load";
        case IrOp::GuestStore:
            return "guest_store";
        case IrOp::BranchCond:
            return "br_cond";
        case IrOp::ExitDirect:
            return "exit_direct";
        case IrOp::ExitIndirect:
            return "exit_indirect";
        case IrOp::CallHelper:
            return "call_helper";
    }

    return "unknown";
}

// Returns the lowercase mnemonic for `cc`.
constexpr std::string_view cond_code_name(CondCode cc) noexcept {
    switch (cc) {
        case CondCode::Eq:
            return "eq";
        case CondCode::Ne:
            return "ne";
        case CondCode::Lt:
            return "lt";
        case CondCode::LtU:
            return "ltu";
        case CondCode::Ge:
            return "ge";
        case CondCode::GeU:
            return "geu";
    }

    return "?";
}

// Returns the lowercase width suffix for `width`.
constexpr std::string_view mem_width_name(MemWidth width) noexcept {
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
constexpr uint8_t mem_width_bytes(MemWidth width) noexcept {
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
constexpr bool is_valid_ir_op(IrOp op) noexcept {
    return static_cast<uint8_t>(op) <= static_cast<uint8_t>(IrOp::CallHelper);
}

// True for 2-operand pure integer ALU ops (`Add`..`ShrSW`).
constexpr bool ir_op_is_binary_alu(IrOp op) noexcept {
    return op >= IrOp::Add && op <= IrOp::ShrSW;
}

// True for 1-operand pure value ops (`Mov`, `Sext32`, `Zext32`).
constexpr bool ir_op_is_unary_alu(IrOp op) noexcept {
    return op == IrOp::Mov || op == IrOp::Sext32 || op == IrOp::Zext32;
}

// True for ops that MUST define a non-`kInvalidTemp` destination temporary.
// (`CallHelper` optionally defines `dst` when `dst != kInvalidTemp`.)
constexpr bool ir_op_requires_dst(IrOp op) noexcept {
    return op == IrOp::ConstI64 || op == IrOp::Mov || op == IrOp::ReadGpr ||
           ir_op_is_binary_alu(op) || op == IrOp::Sext32 || op == IrOp::Zext32 ||
           op == IrOp::SetCond || op == IrOp::GuestLoad;
}

// True for ops that can raise a synchronous trap or invoke C++ runtime code.
constexpr bool ir_op_can_trap(IrOp op) noexcept {
    return op == IrOp::GuestLoad || op == IrOp::GuestStore || op == IrOp::CallHelper;
}

// True for ops that terminate a path out of the Translation Block.
constexpr bool ir_op_is_terminator(IrOp op) noexcept {
    return op == IrOp::ExitDirect || op == IrOp::ExitIndirect;
}

// True for ops that require dirty cached guest GPRs to be flushed beforehand.
constexpr bool ir_op_is_gpr_barrier(IrOp op) noexcept {
    return ir_op_can_trap(op) || op == IrOp::BranchCond || ir_op_is_terminator(op);
}

// True for ops that have observable side effects and must survive DCE even if
// their `dst` is unused (`GuestLoad` can fault or trigger MMIO read effects).
constexpr bool ir_op_has_side_effects(IrOp op) noexcept {
    return op == IrOp::WriteGpr || ir_op_is_gpr_barrier(op);
}

// Sign-extends the low 32 bits of `v` into a 64-bit unsigned representation.
constexpr uint64_t sext32(uint32_t v) noexcept {
    return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)));
}

// Exact unsigned 64x64 -> high 64-bit product in standard C++20 without
// non-standard `__int128` extensions (clean under `-Wpedantic`).
constexpr uint64_t mulhu64(uint64_t a, uint64_t b) noexcept {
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
constexpr uint64_t normalize_load_value(MemWidth width, uint64_t raw) noexcept {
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
            return sext32(static_cast<uint32_t>(raw));
        case MemWidth::U32:
            return static_cast<uint32_t>(raw);
        case MemWidth::U64:
            return raw;
    }

    return raw;
}

// Evaluates a `CondCode` predicate over two 64-bit operands.
constexpr bool eval_ir_cond(CondCode cc, uint64_t lhs, uint64_t rhs) noexcept {
    switch (cc) {
        case CondCode::Eq:
            return lhs == rhs;
        case CondCode::Ne:
            return lhs != rhs;
        case CondCode::Lt:
            return static_cast<int64_t>(lhs) < static_cast<int64_t>(rhs);
        case CondCode::LtU:
            return lhs < rhs;
        case CondCode::Ge:
            return static_cast<int64_t>(lhs) >= static_cast<int64_t>(rhs);
        case CondCode::GeU:
            return lhs >= rhs;
    }

    return false;
}

// Evaluates any pure integer ALU / extension op (`Mov`, `Add`..`ShrSW`,
// `Sext32`, `Zext32`) using exact RISC-V RV64I/M semantics.
constexpr uint64_t eval_ir_alu(IrOp op, uint64_t lhs, uint64_t rhs) noexcept {
    switch (op) {
        case IrOp::Mov:
            return lhs;
        case IrOp::Add:
            return lhs + rhs;
        case IrOp::Sub:
            return lhs - rhs;
        case IrOp::Mul:
            return lhs * rhs;
        case IrOp::MulH: {
            // Signed correction over `mulhu64`: subtract `b` if `a < 0` and `a` if
            // `b < 0` because `u_a * u_b` adds `2^64 * ([a<0]*u_b + [b<0]*u_a)`.
            uint64_t hi = mulhu64(lhs, rhs);
            if (static_cast<int64_t>(lhs) < 0) {
                hi -= rhs;
            }
            if (static_cast<int64_t>(rhs) < 0) {
                hi -= lhs;
            }
            return hi;
        }
        case IrOp::MulHU:
            return mulhu64(lhs, rhs);
        case IrOp::MulHSU: {
            uint64_t hi = mulhu64(lhs, rhs);
            if (static_cast<int64_t>(lhs) < 0) {
                hi -= rhs;
            }
            return hi;
        }
        case IrOp::Div: {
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
        case IrOp::DivU:
            return rhs == 0 ? ~uint64_t{0} : (lhs / rhs);
        case IrOp::Rem: {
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
        case IrOp::RemU:
            return rhs == 0 ? lhs : (lhs % rhs);
        case IrOp::And:
            return lhs & rhs;
        case IrOp::Or:
            return lhs | rhs;
        case IrOp::Xor:
            return lhs ^ rhs;
        case IrOp::Shl:
            return lhs << (rhs & 63ULL);
        case IrOp::ShrU:
            return lhs >> (rhs & 63ULL);
        case IrOp::ShrS:
            return static_cast<uint64_t>(static_cast<int64_t>(lhs) >> (rhs & 63ULL));
        case IrOp::AddW:
            return sext32(static_cast<uint32_t>(lhs) + static_cast<uint32_t>(rhs));
        case IrOp::SubW:
            return sext32(static_cast<uint32_t>(lhs) - static_cast<uint32_t>(rhs));
        case IrOp::MulW:
            return sext32(static_cast<uint32_t>(lhs) * static_cast<uint32_t>(rhs));
        case IrOp::DivW: {
            const int32_t a = static_cast<int32_t>(static_cast<uint32_t>(lhs));
            const int32_t b = static_cast<int32_t>(static_cast<uint32_t>(rhs));
            if (b == 0) {
                return ~uint64_t{0};
            }
            if (a == std::numeric_limits<int32_t>::min() && b == -1) {
                return sext32(static_cast<uint32_t>(a));
            }
            return static_cast<uint64_t>(static_cast<int64_t>(a / b));
        }
        case IrOp::DivUW: {
            const uint32_t a = static_cast<uint32_t>(lhs);
            const uint32_t b = static_cast<uint32_t>(rhs);
            return b == 0 ? ~uint64_t{0} : sext32(a / b);
        }
        case IrOp::RemW: {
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
        case IrOp::RemUW: {
            const uint32_t a = static_cast<uint32_t>(lhs);
            const uint32_t b = static_cast<uint32_t>(rhs);
            return b == 0 ? sext32(a) : sext32(a % b);
        }
        case IrOp::ShlW:
            return sext32(static_cast<uint32_t>(lhs) << (rhs & 31ULL));
        case IrOp::ShrUW:
            return sext32(static_cast<uint32_t>(lhs) >> (rhs & 31ULL));
        case IrOp::ShrSW: {
            const int32_t a = static_cast<int32_t>(static_cast<uint32_t>(lhs));
            return static_cast<uint64_t>(static_cast<int64_t>(a >> (rhs & 31ULL)));
        }
        case IrOp::Sext32:
            return sext32(static_cast<uint32_t>(lhs));
        case IrOp::Zext32:
            return static_cast<uint64_t>(static_cast<uint32_t>(lhs));
        default:
            return 0;
    }
}

}  // namespace prism