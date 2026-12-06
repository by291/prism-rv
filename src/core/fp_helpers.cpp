// =============================================================================
// core/fp_helpers.cpp — Berkeley SoftFloat-3 RV64F/D C-ABI Runtime Helpers
// =============================================================================
//
// Implements all 5 RV64F/D floating-point C-ABI runtime helpers shared
// identically between the reference `IrInterpreter` and compiled ARM64 JIT
// code (`CallHelper`):
//   - `HelperFpArith`: `FADD`, `FSUB`, `FMUL`, `FDIV`, `FSQRT`, `FMIN`, `FMAX`
//   - `HelperFpFma`:   `FMADD`, `FMSUB`, `FNMSUB`, `FNMADD`
//   - `HelperFpCmp`:   `FEQ`, `FLT`, `FLE`, `FCLASS`
//   - `HelperFpCvt`:   all 18 RV64F/D integer <-> float and single <-> double
//                      conversions (with RV64 `Sext32` on `.W` and `.WU`)
//   - `HelperFpMarkDirty`: transitions `mstatus.FS` (`Initial`/`Clean` -> `Dirty`)
//                          after inline native FPR-writing ops succeed
//
// ARCHITECTURAL & ISOLATION INVARIANTS:
// 1. `<berkeley-softfloat-riscv/softfloat.h>` is strictly confined to this
//    translation unit and never leaks into public `prism-rv` headers.
// 2. SoftFloat-3 is compiled with `source/RISCV/specialize.h` (canonical quiet
//    NaNs `0x7FC00000` / `0x7FF8000000000000`, RISC-V saturation constants) and
//    thread-local control/exception state (`THREAD_LOCAL=__thread`).
// 3. Every SoftFloat invocation resets `softfloat_exceptionFlags = 0` and forces
//    `softfloat_detectTininess = softfloat_tininess_afterRounding` per RISC-V
//    Unprivileged Spec §11.2.
// 4. All single-precision (`.S`) reads check 64-bit NaN-boxing (`upper32 ==
//    0xFFFFFFFF`), substituting canonical qNaN `0x7FC00000` if unboxed, and all
//    `.S` FPR outputs are NaN-boxed (`0xFFFFFFFF00000000 | bits32`).
// =============================================================================

#include "core/runtime_helpers.hpp"

#include <cstdint>

extern "C" {
#include <berkeley-softfloat-riscv/softfloat.h>
}

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "ir/ir_op.hpp"

namespace prism {
namespace {

// Verify SoftFloat-3 exception flag bit positions match RISC-V `fcsr.fflags[4:0]` 1-to-1.
static_assert(softfloat_flag_inexact == 0x01U, "NX flag bit mismatch");
static_assert(softfloat_flag_underflow == 0x02U, "UF flag bit mismatch");
static_assert(softfloat_flag_overflow == 0x04U, "OF flag bit mismatch");
static_assert(softfloat_flag_infinite == 0x08U, "DZ flag bit mismatch");
static_assert(softfloat_flag_invalid == 0x10U, "NV flag bit mismatch");

constexpr uint64_t kNanBoxPrefix = 0xFFFF'FFFF'0000'0000ULL;
constexpr uint32_t kCanonNanF32Bits = 0x7FC0'0000U;
constexpr uint64_t kCanonNanF64Bits = 0x7FF8'0000'0000'0000ULL;
constexpr uint32_t kSignBitF32 = 0x8000'0000U;
constexpr uint64_t kSignBitF64 = 0x8000'0000'0000'0000ULL;

constexpr uint64_t BoxF32(uint32_t bits) noexcept {
    return kNanBoxPrefix | static_cast<uint64_t>(bits);
}

// Per RISC-V Unprivileged Spec §12.2, any 64-bit FPR operand whose upper 32 bits
// are not all 1s is treated as the canonical 32-bit quiet NaN (`0x7FC00000`).
constexpr uint32_t UnboxF32Bits(uint64_t raw) noexcept {
    return ((raw >> 32) == 0xFFFF'FFFFULL) ? static_cast<uint32_t>(raw) : kCanonNanF32Bits;
}

constexpr float32_t MakeF32(uint32_t bits) noexcept {
    return float32_t{bits};
}

constexpr float64_t MakeF64(uint64_t bits) noexcept {
    return float64_t{bits};
}

constexpr bool IsNanF32(uint32_t bits) noexcept {
    return ((bits & 0x7F80'0000U) == 0x7F80'0000U) && ((bits & 0x007F'FFFFU) != 0U);
}

constexpr bool IsSnanF32(uint32_t bits) noexcept {
    return IsNanF32(bits) && ((bits & 0x0040'0000U) == 0U);
}

constexpr bool IsNanF64(uint64_t bits) noexcept {
    return ((bits & 0x7FF0'0000'0000'0000ULL) == 0x7FF0'0000'0000'0000ULL) &&
           ((bits & 0x000F'FFFF'FFFF'FFFFULL) != 0ULL);
}

constexpr bool IsSnanF64(uint64_t bits) noexcept {
    return IsNanF64(bits) && ((bits & 0x0008'0000'0000'0000ULL) == 0ULL);
}

// Maps RISC-V 3-bit rounding mode (`rm` or dynamic `fcsr.frm` when `rm == 7`)
// to the corresponding SoftFloat-3 rounding mode enum value.
uint_fast8_t ResolveSoftFloatRm(uint8_t inst_rm, uint32_t fcsr) noexcept {
    const uint8_t eff_rm =
        (inst_rm == 7U) ? static_cast<uint8_t>((fcsr >> csr::kFrmShift) & csr::kFrmMask) : inst_rm;
    switch (eff_rm) {
        case 0U:
            return softfloat_round_near_even;
        case 1U:
            return softfloat_round_minMag;
        case 2U:
            return softfloat_round_min;
        case 3U:
            return softfloat_round_max;
        case 4U:
            return softfloat_round_near_maxMag;
        default:
            // Reserved `rm` / `frm >= 5` is caught at translate time (`TbKey::flags`);
            // fall back safely to `RNE` if invoked directly from synthetic unit tests.
            return softfloat_round_near_even;
    }
}

void PrepareSoftFloat(uint8_t inst_rm, const CpuState* cpu) noexcept {
    const uint32_t fcsr = (cpu != nullptr) ? cpu->fcsr : 0U;
    softfloat_detectTininess = softfloat_tininess_afterRounding;
    softfloat_roundingMode = ResolveSoftFloatRm(inst_rm, fcsr);
    softfloat_exceptionFlags = 0U;
}

void MarkFsDirtyAndFlushVaddr(CpuState* cpu) {
    if (cpu == nullptr || cpu->machine_ptr == nullptr) {
        return;
    }

    auto* env = static_cast<RuntimeEnv*>(cpu->machine_ptr);
    if (env->csrs != nullptr && env->csrs->MarkFsDirty()) {
        // Transitioned `Initial`/`Clean` -> `Dirty`: flush vaddr/JumpCache bindings
        // (without touching `SoftTlb`) and exit the JIT slice so subsequent TBs
        // resolve under `fs_state == 2 (Dirty)` with zero FS-dirtying overhead.
        if (env->on_flush_vaddr_cache) {
            env->on_flush_vaddr_cache();
        }
        cpu->exec_budget = 0;
    }
}

// Stickily ORs raised SoftFloat exception flags into `cpu->fcsr[4:0]` and marks
// `mstatus.FS = Dirty` whenever floating-point architectural state was mutated
// (`fpr[rd]` written or non-zero `fflags` raised).
void CommitFpEffects(CpuState* cpu, bool writes_fpr) {
    if (cpu == nullptr) {
        return;
    }

    const uint32_t raised = static_cast<uint32_t>(softfloat_exceptionFlags) & 0x1FU;
    if (raised != 0U) {
        cpu->fcsr |= raised;
    }

    if (writes_fpr || raised != 0U) {
        MarkFsDirtyAndFlushVaddr(cpu);
    }
}

// IEEE 754-2008 / RISC-V `FMIN.S` & `FMAX.S`:
//   - Any sNaN raises `NV`.
//   - Two NaNs -> canonical qNaN; one NaN -> the non-NaN operand unchanged.
//   - `-0.0` is strictly less than `+0.0`.
uint32_t EvalFminMaxF32(uint32_t a, uint32_t b, bool is_max) noexcept {
    const bool a_nan = IsNanF32(a);
    const bool b_nan = IsNanF32(b);
    if (IsSnanF32(a) || IsSnanF32(b)) {
        softfloat_raiseFlags(softfloat_flag_invalid);
    }

    if (a_nan && b_nan) {
        return kCanonNanF32Bits;
    }
    if (a_nan) {
        return b;
    }
    if (b_nan) {
        return a;
    }

    const float32_t fa = MakeF32(a);
    const float32_t fb = MakeF32(b);
    const bool a_lt_b = f32_lt_quiet(fa, fb);
    const bool a_eq_b = f32_eq(fa, fb);
    const bool a_neg = (a & kSignBitF32) != 0U;

    if (is_max) {
        if (a_eq_b) {
            return a_neg ? b : a;
        }
        return a_lt_b ? b : a;
    }

    if (a_eq_b) {
        return a_neg ? a : b;
    }
    return a_lt_b ? a : b;
}

uint64_t EvalFminMaxF64(uint64_t a, uint64_t b, bool is_max) noexcept {
    const bool a_nan = IsNanF64(a);
    const bool b_nan = IsNanF64(b);
    if (IsSnanF64(a) || IsSnanF64(b)) {
        softfloat_raiseFlags(softfloat_flag_invalid);
    }

    if (a_nan && b_nan) {
        return kCanonNanF64Bits;
    }
    if (a_nan) {
        return b;
    }
    if (b_nan) {
        return a;
    }

    const float64_t fa = MakeF64(a);
    const float64_t fb = MakeF64(b);
    const bool a_lt_b = f64_lt_quiet(fa, fb);
    const bool a_eq_b = f64_eq(fa, fb);
    const bool a_neg = (a & kSignBitF64) != 0ULL;

    if (is_max) {
        if (a_eq_b) {
            return a_neg ? b : a;
        }
        return a_lt_b ? b : a;
    }

    if (a_eq_b) {
        return a_neg ? a : b;
    }
    return a_lt_b ? a : b;
}

// RISC-V 10-bit `FCLASS.S` classification mask (Unprivileged Spec §11.8).
uint64_t ClassifyF32(uint32_t bits) noexcept {
    const bool neg = (bits & kSignBitF32) != 0U;
    const uint32_t exp = (bits >> 23) & 0xFFU;
    const uint32_t frac = bits & 0x007F'FFFFU;

    if (exp == 0xFFU) {
        if (frac == 0U) {
            return neg ? (uint64_t{1} << 0) : (uint64_t{1} << 7);  // -Inf / +Inf
        }
        return ((frac & 0x0040'0000U) != 0U) ? (uint64_t{1} << 9) : (uint64_t{1} << 8);
    }

    if (exp == 0U) {
        if (frac == 0U) {
            return neg ? (uint64_t{1} << 3) : (uint64_t{1} << 4);  // -0.0 / +0.0
        }
        return neg ? (uint64_t{1} << 2) : (uint64_t{1} << 5);      // -subnormal / +subnormal
    }

    return neg ? (uint64_t{1} << 1) : (uint64_t{1} << 6);  // -normal / +normal
}

// RISC-V 10-bit `FCLASS.D` classification mask (Unprivileged Spec §12.7).
uint64_t ClassifyF64(uint64_t bits) noexcept {
    const bool neg = (bits & kSignBitF64) != 0ULL;
    const uint64_t exp = (bits >> 52) & 0x7FFULL;
    const uint64_t frac = bits & 0x000F'FFFF'FFFF'FFFFULL;

    if (exp == 0x7FFULL) {
        if (frac == 0ULL) {
            return neg ? (uint64_t{1} << 0) : (uint64_t{1} << 7);  // -Inf / +Inf
        }
        return ((frac & 0x0008'0000'0000'0000ULL) != 0ULL) ? (uint64_t{1} << 9)
                                                           : (uint64_t{1} << 8);
    }

    if (exp == 0ULL) {
        if (frac == 0ULL) {
            return neg ? (uint64_t{1} << 3) : (uint64_t{1} << 4);  // -0.0 / +0.0
        }
        return neg ? (uint64_t{1} << 2) : (uint64_t{1} << 5);      // -subnormal / +subnormal
    }

    return neg ? (uint64_t{1} << 1) : (uint64_t{1} << 6);  // -normal / +normal
}

}  // namespace

extern "C" {

uint64_t HelperFpArith(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    (void)a3;
    const auto op = static_cast<FpArithOp>(UnpackFpOp(a0));
    const bool is_double = UnpackFpIsDouble(a0);
    const uint8_t rm = UnpackFpRm(a0);

    PrepareSoftFloat(rm, cpu);

    uint64_t result = 0;
    if (!is_double) {
        const uint32_t ua = UnboxF32Bits(a1);
        const uint32_t ub = UnboxF32Bits(a2);
        const float32_t fa = MakeF32(ua);
        const float32_t fb = MakeF32(ub);
        uint32_t res32 = kCanonNanF32Bits;

        switch (op) {
            case FpArithOp::ADD:
                res32 = f32_add(fa, fb).v;
                break;
            case FpArithOp::SUB:
                res32 = f32_sub(fa, fb).v;
                break;
            case FpArithOp::MUL:
                res32 = f32_mul(fa, fb).v;
                break;
            case FpArithOp::DIV:
                res32 = f32_div(fa, fb).v;
                break;
            case FpArithOp::SQRT:
                res32 = f32_sqrt(fa).v;
                break;
            case FpArithOp::MIN:
                res32 = EvalFminMaxF32(ua, ub, /*is_max=*/false);
                break;
            case FpArithOp::MAX:
                res32 = EvalFminMaxF32(ua, ub, /*is_max=*/true);
                break;
        }
        result = BoxF32(res32);
    } else {
        const float64_t fa = MakeF64(a1);
        const float64_t fb = MakeF64(a2);
        result = kCanonNanF64Bits;

        switch (op) {
            case FpArithOp::ADD:
                result = f64_add(fa, fb).v;
                break;
            case FpArithOp::SUB:
                result = f64_sub(fa, fb).v;
                break;
            case FpArithOp::MUL:
                result = f64_mul(fa, fb).v;
                break;
            case FpArithOp::DIV:
                result = f64_div(fa, fb).v;
                break;
            case FpArithOp::SQRT:
                result = f64_sqrt(fa).v;
                break;
            case FpArithOp::MIN:
                result = EvalFminMaxF64(a1, a2, /*is_max=*/false);
                break;
            case FpArithOp::MAX:
                result = EvalFminMaxF64(a1, a2, /*is_max=*/true);
                break;
        }
    }

    CommitFpEffects(cpu, /*writes_fpr=*/true);
    return result;
}

uint64_t HelperFpFma(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    const auto op = static_cast<FpFmaOp>(UnpackFpOp(a0));
    const bool is_double = UnpackFpIsDouble(a0);
    const uint8_t rm = UnpackFpRm(a0);

    PrepareSoftFloat(rm, cpu);

    // Negate product (`a`) for `FNMSUB`/`FNMADD` and addend (`c`) for `FMSUB`/`FNMADD`
    // via IEEE sign-bit XOR before `f{32,64}_mulAdd` (matches RISC-V Spike semantics).
    const bool neg_prod = (op == FpFmaOp::NMSUB || op == FpFmaOp::NMADD);
    const bool neg_add = (op == FpFmaOp::MSUB || op == FpFmaOp::NMADD);

    uint64_t result = 0;
    if (!is_double) {
        uint32_t ua = UnboxF32Bits(a1);
        const uint32_t ub = UnboxF32Bits(a2);
        uint32_t uc = UnboxF32Bits(a3);

        if (neg_prod) {
            ua ^= kSignBitF32;
        }
        if (neg_add) {
            uc ^= kSignBitF32;
        }

        result = BoxF32(f32_mulAdd(MakeF32(ua), MakeF32(ub), MakeF32(uc)).v);
    } else {
        uint64_t ua = a1;
        const uint64_t ub = a2;
        uint64_t uc = a3;

        if (neg_prod) {
            ua ^= kSignBitF64;
        }
        if (neg_add) {
            uc ^= kSignBitF64;
        }

        result = f64_mulAdd(MakeF64(ua), MakeF64(ub), MakeF64(uc)).v;
    }

    CommitFpEffects(cpu, /*writes_fpr=*/true);
    return result;
}

uint64_t HelperFpCmp(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    (void)a3;
    const auto op = static_cast<FpCmpOp>(UnpackFpOp(a0));
    const bool is_double = UnpackFpIsDouble(a0);

    // `FCLASS.{S,D}` never raises flags and never modifies `mstatus.FS`.
    if (op == FpCmpOp::CLASS) {
        return is_double ? ClassifyF64(a1) : ClassifyF32(UnboxF32Bits(a1));
    }

    PrepareSoftFloat(/*inst_rm=*/0U, cpu);

    bool matched = false;
    if (!is_double) {
        const float32_t fa = MakeF32(UnboxF32Bits(a1));
        const float32_t fb = MakeF32(UnboxF32Bits(a2));

        switch (op) {
            case FpCmpOp::EQ:
                matched = f32_eq(fa, fb);
                break;
            case FpCmpOp::LT:
                matched = f32_lt(fa, fb);
                break;
            case FpCmpOp::LE:
                matched = f32_le(fa, fb);
                break;
            case FpCmpOp::CLASS:
                break;
        }
    } else {
        const float64_t fa = MakeF64(a1);
        const float64_t fb = MakeF64(a2);

        switch (op) {
            case FpCmpOp::EQ:
                matched = f64_eq(fa, fb);
                break;
            case FpCmpOp::LT:
                matched = f64_lt(fa, fb);
                break;
            case FpCmpOp::LE:
                matched = f64_le(fa, fb);
                break;
            case FpCmpOp::CLASS:
                break;
        }
    }

    CommitFpEffects(cpu, /*writes_fpr=*/false);
    return matched ? 1ULL : 0ULL;
}

uint64_t HelperFpCvt(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    (void)a2;
    (void)a3;
    const auto op = static_cast<FpCvtOp>(UnpackFpOp(a0));
    const uint8_t rm = UnpackFpRm(a0);

    PrepareSoftFloat(rm, cpu);
    const uint_fast8_t sf_rm = softfloat_roundingMode;

    uint64_t result = 0;
    bool writes_fpr = false;

    switch (op) {
        // Float -> Integer (`exact = true` so inexact rounding sets `NX`; both `.W`
        // and `.WU` sign-extend bit 31 to 64 bits per RV64 spec §11.7).
        case FpCvtOp::W_S:
            result =
                Sext32(static_cast<uint32_t>(f32_to_i32(MakeF32(UnboxF32Bits(a1)), sf_rm, true)));
            break;
        case FpCvtOp::WU_S:
            result =
                Sext32(static_cast<uint32_t>(f32_to_ui32(MakeF32(UnboxF32Bits(a1)), sf_rm, true)));
            break;
        case FpCvtOp::L_S:
            result = static_cast<uint64_t>(f32_to_i64(MakeF32(UnboxF32Bits(a1)), sf_rm, true));
            break;
        case FpCvtOp::LU_S:
            result = static_cast<uint64_t>(f32_to_ui64(MakeF32(UnboxF32Bits(a1)), sf_rm, true));
            break;
        case FpCvtOp::W_D:
            result = Sext32(static_cast<uint32_t>(f64_to_i32(MakeF64(a1), sf_rm, true)));
            break;
        case FpCvtOp::WU_D:
            result = Sext32(static_cast<uint32_t>(f64_to_ui32(MakeF64(a1), sf_rm, true)));
            break;
        case FpCvtOp::L_D:
            result = static_cast<uint64_t>(f64_to_i64(MakeF64(a1), sf_rm, true));
            break;
        case FpCvtOp::LU_D:
            result = static_cast<uint64_t>(f64_to_ui64(MakeF64(a1), sf_rm, true));
            break;

        // Integer -> Float (32-bit `.W`/`.WU` read only low 32 bits of `gpr[rs1]`).
        case FpCvtOp::S_W:
            result = BoxF32(i32_to_f32(static_cast<int32_t>(static_cast<uint32_t>(a1))).v);
            writes_fpr = true;
            break;
        case FpCvtOp::S_WU:
            result = BoxF32(ui32_to_f32(static_cast<uint32_t>(a1)).v);
            writes_fpr = true;
            break;
        case FpCvtOp::S_L:
            result = BoxF32(i64_to_f32(static_cast<int64_t>(a1)).v);
            writes_fpr = true;
            break;
        case FpCvtOp::S_LU:
            result = BoxF32(ui64_to_f32(a1).v);
            writes_fpr = true;
            break;
        case FpCvtOp::D_W:
            result = i32_to_f64(static_cast<int32_t>(static_cast<uint32_t>(a1))).v;
            writes_fpr = true;
            break;
        case FpCvtOp::D_WU:
            result = ui32_to_f64(static_cast<uint32_t>(a1)).v;
            writes_fpr = true;
            break;
        case FpCvtOp::D_L:
            result = i64_to_f64(static_cast<int64_t>(a1)).v;
            writes_fpr = true;
            break;
        case FpCvtOp::D_LU:
            result = ui64_to_f64(a1).v;
            writes_fpr = true;
            break;

        // Single <-> Double conversions.
        case FpCvtOp::S_D:
            result = BoxF32(f64_to_f32(MakeF64(a1)).v);
            writes_fpr = true;
            break;
        case FpCvtOp::D_S:
            result = f32_to_f64(MakeF32(UnboxF32Bits(a1))).v;
            writes_fpr = true;
            break;
    }

    CommitFpEffects(cpu, writes_fpr);
    return result;
}

uint64_t HelperFpMarkDirty(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    MarkFsDirtyAndFlushVaddr(cpu);
    return 0ULL;
}

}  // extern "C"

}  // namespace prism
