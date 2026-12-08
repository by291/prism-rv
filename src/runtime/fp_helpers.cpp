// =============================================================================
// runtime/fp_helpers.cpp — Berkeley SoftFloat-3 RV64F/D C-ABI Runtime Helpers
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
// 5. All single/double precision logic is unified via `FpTraits<float>` and
//    `FpTraits<double>` while preserving `[[gnu::noinline]]` cold SoftFloat
//    tail-calls so hot hardfloat paths remain zero-frame leaf functions on ARM64.
// =============================================================================

#include "core/runtime_helpers.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

extern "C" {
#include <berkeley-softfloat-riscv/softfloat.h>
}

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/types.hpp"

namespace prism {
namespace {

// Verify SoftFloat-3 exception flag bit positions match RISC-V `fcsr.fflags[4:0]` 1-to-1.
static_assert(softfloat_flag_inexact == 0x01U, "NX flag bit mismatch");
static_assert(softfloat_flag_underflow == 0x02U, "UF flag bit mismatch");
static_assert(softfloat_flag_overflow == 0x04U, "OF flag bit mismatch");
static_assert(softfloat_flag_infinite == 0x08U, "DZ flag bit mismatch");
static_assert(softfloat_flag_invalid == 0x10U, "NV flag bit mismatch");

constexpr uint64_t kNanBoxPrefix = 0xFFFF'FFFF'0000'0000ULL;

// Precision traits unifying IEEE-754 bit layout, NaN-boxing, host hardware FPU
// intrinsics, and Berkeley SoftFloat-3 bindings across `float` and `double`.
template <typename FloatT>
struct FpTraits;

template <>
struct FpTraits<float> {
  using Bits = uint32_t;
  using SfType = float32_t;

  static constexpr Bits kSignBit = 0x8000'0000U;
  static constexpr Bits kExpMask = 0x7F80'0000U;
  static constexpr Bits kFracMask = 0x007F'FFFFU;
  static constexpr Bits kQuietBit = 0x0040'0000U;
  static constexpr Bits kAbsMask = 0x7FFF'FFFFU;
  static constexpr Bits kCanonNan = 0x7FC0'0000U;
  static constexpr unsigned kExpShift = 23U;
  static constexpr Bits kExpAllOnes = 0xFFU;

  static constexpr uint64_t Box(Bits bits) noexcept {
    return kNanBoxPrefix | static_cast<uint64_t>(bits);
  }

  // Per RISC-V Unprivileged Spec §12.2, any 64-bit FPR operand whose upper 32
  // bits are not all 1s is treated as the canonical 32-bit qNaN (`0x7FC00000`).
  static constexpr Bits Unbox(uint64_t raw) noexcept {
    return ((raw >> 32) == 0xFFFF'FFFFULL) ? static_cast<uint32_t>(raw) : kCanonNan;
  }

  static constexpr SfType MakeSf(Bits bits) noexcept { return float32_t{bits}; }

  static inline float HostSqrt(float v) noexcept {
#if defined(__aarch64__)
    float res;
    __asm__("fsqrt %s0, %s1" : "=w"(res) : "w"(v));
    return res;
#else
    return std::sqrt(v);
#endif
  }

  static inline float HostFma(float a, float b, float c) noexcept {
#if defined(__aarch64__)
    float res;
    __asm__("fmadd %s0, %s1, %s2, %s3" : "=w"(res) : "w"(a), "w"(b), "w"(c));
    return res;
#else
    return std::fma(a, b, c);
#endif
  }

  static Bits SfAdd(SfType a, SfType b) noexcept { return f32_add(a, b).v; }
  static Bits SfSub(SfType a, SfType b) noexcept { return f32_sub(a, b).v; }
  static Bits SfMul(SfType a, SfType b) noexcept { return f32_mul(a, b).v; }
  static Bits SfDiv(SfType a, SfType b) noexcept { return f32_div(a, b).v; }
  static Bits SfSqrt(SfType a) noexcept { return f32_sqrt(a).v; }
  static Bits SfMulAdd(SfType a, SfType b, SfType c) noexcept { return f32_mulAdd(a, b, c).v; }
  static bool SfEq(SfType a, SfType b) noexcept { return f32_eq(a, b); }
  static bool SfLt(SfType a, SfType b) noexcept { return f32_lt(a, b); }
  static bool SfLtQuiet(SfType a, SfType b) noexcept { return f32_lt_quiet(a, b); }
  static bool SfLe(SfType a, SfType b) noexcept { return f32_le(a, b); }
};

template <>
struct FpTraits<double> {
  using Bits = uint64_t;
  using SfType = float64_t;

  static constexpr Bits kSignBit = 0x8000'0000'0000'0000ULL;
  static constexpr Bits kExpMask = 0x7FF0'0000'0000'0000ULL;
  static constexpr Bits kFracMask = 0x000F'FFFF'FFFF'FFFFULL;
  static constexpr Bits kQuietBit = 0x0008'0000'0000'0000ULL;
  static constexpr Bits kAbsMask = 0x7FFF'FFFF'FFFF'FFFFULL;
  static constexpr Bits kCanonNan = 0x7FF8'0000'0000'0000ULL;
  static constexpr unsigned kExpShift = 52U;
  static constexpr Bits kExpAllOnes = 0x7FFULL;

  static constexpr uint64_t Box(Bits bits) noexcept { return bits; }
  static constexpr Bits Unbox(uint64_t raw) noexcept { return raw; }
  static constexpr SfType MakeSf(Bits bits) noexcept { return float64_t{bits}; }

  static inline double HostSqrt(double v) noexcept {
#if defined(__aarch64__)
    double res;
    __asm__("fsqrt %d0, %d1" : "=w"(res) : "w"(v));
    return res;
#else
    return std::sqrt(v);
#endif
  }

  static inline double HostFma(double a, double b, double c) noexcept {
#if defined(__aarch64__)
    double res;
    __asm__("fmadd %d0, %d1, %d2, %d3" : "=w"(res) : "w"(a), "w"(b), "w"(c));
    return res;
#else
    return std::fma(a, b, c);
#endif
  }

  static Bits SfAdd(SfType a, SfType b) noexcept { return f64_add(a, b).v; }
  static Bits SfSub(SfType a, SfType b) noexcept { return f64_sub(a, b).v; }
  static Bits SfMul(SfType a, SfType b) noexcept { return f64_mul(a, b).v; }
  static Bits SfDiv(SfType a, SfType b) noexcept { return f64_div(a, b).v; }
  static Bits SfSqrt(SfType a) noexcept { return f64_sqrt(a).v; }
  static Bits SfMulAdd(SfType a, SfType b, SfType c) noexcept { return f64_mulAdd(a, b, c).v; }
  static bool SfEq(SfType a, SfType b) noexcept { return f64_eq(a, b); }
  static bool SfLt(SfType a, SfType b) noexcept { return f64_lt(a, b); }
  static bool SfLtQuiet(SfType a, SfType b) noexcept { return f64_lt_quiet(a, b); }
  static bool SfLe(SfType a, SfType b) noexcept { return f64_le(a, b); }
};

template <typename T>
constexpr bool IsNan(typename FpTraits<T>::Bits bits) noexcept {
  return ((bits & FpTraits<T>::kExpMask) == FpTraits<T>::kExpMask) &&
         ((bits & FpTraits<T>::kFracMask) != 0U);
}

template <typename T>
constexpr bool IsSnan(typename FpTraits<T>::Bits bits) noexcept {
  return IsNan<T>(bits) && ((bits & FpTraits<T>::kQuietBit) == 0U);
}

template <typename T>
constexpr bool IsFinite(typename FpTraits<T>::Bits bits) noexcept {
  return (bits & FpTraits<T>::kExpMask) != FpTraits<T>::kExpMask;
}

template <typename T>
constexpr bool IsNormal(typename FpTraits<T>::Bits bits) noexcept {
  const auto exp = bits & FpTraits<T>::kExpMask;
  return exp != 0U && exp != FpTraits<T>::kExpMask;
}

template <typename T>
constexpr bool IsNotNan(typename FpTraits<T>::Bits bits) noexcept {
  return (bits & FpTraits<T>::kAbsMask) <= FpTraits<T>::kExpMask;
}

// QEMU-style hardfloat precondition:
//   1. Effective rounding mode is `RNE` (0), matching the host ARM64 default FPCR.
//   2. `fflags.NX` (bit 0) is already sticky-set in `cpu->fcsr`, so we never need
//      to touch host `FPSR` to track inexactness.
// Combined with per-op normal/finite input & result guards (which exclude `NV`,
// `DZ`, `OF`, `UF`, and RISC-V after-rounding tininess), host hardware FPU ops
// are 100% IEEE 754-2008 bit-identical to Berkeley SoftFloat-3.
constexpr bool CanUseHardFloat(uint8_t inst_rm, const CpuState* cpu) noexcept {
  if (cpu == nullptr || (cpu->fcsr & 0x01U) == 0U) {
    return false;
  }
  const uint8_t eff_rm = (inst_rm == 7U)
                             ? static_cast<uint8_t>((cpu->fcsr >> csr::kFrmShift) & csr::kFrmMask)
                             : inst_rm;
  return eff_rm == 0U;
}

// Fast-path `FADD`/`FSUB`/`FMUL`/`FDIV`/`FSQRT` on host hardware FPU (`RNE` + `NX == 1`).
// Returns `true` and writes the exact IEEE result bits to `out` iff no exception
// flag other than already-set `NX` could possibly be raised.
template <typename T>
bool TryHardFloatArith(FpArithOp op, typename FpTraits<T>::Bits ua, typename FpTraits<T>::Bits ub,
                       typename FpTraits<T>::Bits& out) noexcept {
  using Traits = FpTraits<T>;
  using Bits = typename Traits::Bits;

  switch (op) {
    case FpArithOp::ADD:
    case FpArithOp::SUB: {
      if (!IsFinite<T>(ua) || !IsFinite<T>(ub)) {
        return false;
      }
      const T fa = std::bit_cast<T>(ua);
      const T fb = std::bit_cast<T>(ub);
      const Bits res = std::bit_cast<Bits>((op == FpArithOp::ADD) ? (fa + fb) : (fa - fb));
      if (!IsFinite<T>(res)) {
        return false;  // Overflowed to Inf -> SoftFloat sets `OF`.
      }
      out = res;
      return true;
    }

    case FpArithOp::MUL:
    case FpArithOp::DIV: {
      if (!IsNormal<T>(ua) || !IsNormal<T>(ub)) {
        return false;
      }
      const T fa = std::bit_cast<T>(ua);
      const T fb = std::bit_cast<T>(ub);
      const Bits res = std::bit_cast<Bits>((op == FpArithOp::MUL) ? (fa * fb) : (fa / fb));
      if (!IsNormal<T>(res)) {
        return false;  // Overflow or subnormal/zero -> SoftFloat checks `OF`/`UF`.
      }
      out = res;
      return true;
    }

    case FpArithOp::SQRT: {
      // Positive normal input guarantees a strictly normal result (never `NV`/`OF`/`UF`).
      if ((ua & Traits::kSignBit) != 0U || !IsNormal<T>(ua)) {
        return false;
      }
      out = std::bit_cast<Bits>(Traits::HostSqrt(std::bit_cast<T>(ua)));
      return true;
    }

    case FpArithOp::MIN:
    case FpArithOp::MAX:
      return false;
  }
  return false;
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

[[gnu::noinline]] void MarkFsDirtySlow(CpuState* cpu, RuntimeEnv* env) {
  if (env->csrs->MarkFsDirty()) {
    // Transitioned `Initial`/`Clean` -> `Dirty`: flush vaddr/JumpCache bindings
    // (without touching `SoftTlb`) and exit the JIT slice so subsequent TBs
    // resolve under `fs_state == 2 (Dirty)` with zero FS-dirtying overhead.
    if (env->on_flush_vaddr_cache) {
      env->on_flush_vaddr_cache();
    }
    cpu->exec_budget = 0;
  }
}

inline void MarkFsDirtyAndFlushVaddr(CpuState* cpu) {
  if (cpu == nullptr || cpu->machine_ptr == nullptr) {
    return;
  }

  auto* env = static_cast<RuntimeEnv*>(cpu->machine_ptr);
  if (env->csrs != nullptr &&
      (env->csrs->Mstatus() & csr::kMstatusFsMask) != csr::kMstatusFsDirty) {
    MarkFsDirtySlow(cpu, env);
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

// IEEE 754-2008 / RISC-V `FMIN` & `FMAX` (slow SoftFloat path handling NaNs/sNaNs):
//   - Any sNaN raises `NV`.
//   - Two NaNs -> canonical qNaN; one NaN -> the non-NaN operand unchanged.
//   - `-0.0` is strictly less than `+0.0`.
template <typename T>
typename FpTraits<T>::Bits EvalFminMax(typename FpTraits<T>::Bits a, typename FpTraits<T>::Bits b,
                                       bool is_max) noexcept {
  using Traits = FpTraits<T>;
  const bool a_nan = IsNan<T>(a);
  const bool b_nan = IsNan<T>(b);
  if (IsSnan<T>(a) || IsSnan<T>(b)) {
    softfloat_raiseFlags(softfloat_flag_invalid);
  }

  if (a_nan && b_nan) {
    return Traits::kCanonNan;
  }
  if (a_nan) {
    return b;
  }
  if (b_nan) {
    return a;
  }

  const auto fa = Traits::MakeSf(a);
  const auto fb = Traits::MakeSf(b);
  const bool a_lt_b = Traits::SfLtQuiet(fa, fb);
  const bool a_eq_b = Traits::SfEq(fa, fb);
  const bool a_neg = (a & Traits::kSignBit) != 0U;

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

// RISC-V 10-bit `FCLASS.{S,D}` classification mask (Unprivileged Spec §§11.8, 12.7).
template <typename T>
uint64_t Classify(typename FpTraits<T>::Bits bits) noexcept {
  using Traits = FpTraits<T>;
  const bool neg = (bits & Traits::kSignBit) != 0U;
  const auto exp = (bits >> Traits::kExpShift) & Traits::kExpAllOnes;
  const auto frac = bits & Traits::kFracMask;

  if (exp == Traits::kExpAllOnes) {
    if (frac == 0U) {
      return neg ? (uint64_t{1} << 0) : (uint64_t{1} << 7);  // -Inf / +Inf
    }
    return ((frac & Traits::kQuietBit) != 0U) ? (uint64_t{1} << 9) : (uint64_t{1} << 8);
  }

  if (exp == 0U) {
    if (frac == 0U) {
      return neg ? (uint64_t{1} << 3) : (uint64_t{1} << 4);  // -0.0 / +0.0
    }
    return neg ? (uint64_t{1} << 2) : (uint64_t{1} << 5);    // -subnormal / +subnormal
  }

  return neg ? (uint64_t{1} << 1) : (uint64_t{1} << 6);  // -normal / +normal
}

template <typename T>
[[gnu::noinline]] uint64_t EvalFpArithSlow(CpuState* cpu, FpArithOp op, uint8_t rm, uint64_t a1,
                                           uint64_t a2) {
  using Traits = FpTraits<T>;
  using Bits = typename Traits::Bits;

  PrepareSoftFloat(rm, cpu);
  const Bits ua = Traits::Unbox(a1);
  const Bits ub = Traits::Unbox(a2);
  const auto fa = Traits::MakeSf(ua);
  const auto fb = Traits::MakeSf(ub);
  Bits res = Traits::kCanonNan;

  switch (op) {
    case FpArithOp::ADD:
      res = Traits::SfAdd(fa, fb);
      break;
    case FpArithOp::SUB:
      res = Traits::SfSub(fa, fb);
      break;
    case FpArithOp::MUL:
      res = Traits::SfMul(fa, fb);
      break;
    case FpArithOp::DIV:
      res = Traits::SfDiv(fa, fb);
      break;
    case FpArithOp::SQRT:
      res = Traits::SfSqrt(fa);
      break;
    case FpArithOp::MIN:
      res = EvalFminMax<T>(ua, ub, /*is_max=*/false);
      break;
    case FpArithOp::MAX:
      res = EvalFminMax<T>(ua, ub, /*is_max=*/true);
      break;
  }

  CommitFpEffects(cpu, /*writes_fpr=*/true);
  return Traits::Box(res);
}

template <typename T>
[[gnu::noinline]] uint64_t EvalFpFmaSlow(CpuState* cpu, uint8_t rm, typename FpTraits<T>::Bits ua,
                                         typename FpTraits<T>::Bits ub,
                                         typename FpTraits<T>::Bits uc) {
  using Traits = FpTraits<T>;
  PrepareSoftFloat(rm, cpu);
  const uint64_t result =
      Traits::Box(Traits::SfMulAdd(Traits::MakeSf(ua), Traits::MakeSf(ub), Traits::MakeSf(uc)));
  CommitFpEffects(cpu, /*writes_fpr=*/true);
  return result;
}

template <typename T>
[[gnu::noinline]] uint64_t EvalFpCmpSlow(CpuState* cpu, FpCmpOp op, uint64_t a1, uint64_t a2) {
  using Traits = FpTraits<T>;
  PrepareSoftFloat(/*inst_rm=*/0U, cpu);
  bool matched = false;

  const auto fa = Traits::MakeSf(Traits::Unbox(a1));
  const auto fb = Traits::MakeSf(Traits::Unbox(a2));
  switch (op) {
    case FpCmpOp::EQ:
      matched = Traits::SfEq(fa, fb);
      break;
    case FpCmpOp::LT:
      matched = Traits::SfLt(fa, fb);
      break;
    case FpCmpOp::LE:
      matched = Traits::SfLe(fa, fb);
      break;
    case FpCmpOp::CLASS:
      break;
  }

  CommitFpEffects(cpu, /*writes_fpr=*/false);
  return matched ? 1ULL : 0ULL;
}

template <typename T>
inline uint64_t EvalFpArithFast(CpuState* cpu, FpArithOp op, uint8_t rm, uint64_t a1, uint64_t a2) {
  using Traits = FpTraits<T>;
  using Bits = typename Traits::Bits;

  const Bits ua = Traits::Unbox(a1);
  const Bits ub = Traits::Unbox(a2);

  // Fast path for non-NaN `FMIN`/`FMAX` (never raises flags regardless of `rm`/`NX`).
  if ((op == FpArithOp::MIN || op == FpArithOp::MAX) && IsNotNan<T>(ua) && IsNotNan<T>(ub)) {
    const T fa = std::bit_cast<T>(ua);
    const T fb = std::bit_cast<T>(ub);
    Bits res = 0U;
    if (fa == fb) {
      const bool a_neg = (ua & Traits::kSignBit) != 0U;
      res = (op == FpArithOp::MAX) ? (a_neg ? ub : ua) : (a_neg ? ua : ub);
    } else {
      res = (op == FpArithOp::MAX) ? ((fa < fb) ? ub : ua) : ((fa < fb) ? ua : ub);
    }
    MarkFsDirtyAndFlushVaddr(cpu);
    return Traits::Box(res);
  }

  // QEMU-style hardfloat fast path for normal finite `RNE` ops when `NX` is sticky-set.
  Bits fast_res = 0U;
  if (CanUseHardFloat(rm, cpu) && TryHardFloatArith<T>(op, ua, ub, fast_res)) {
    MarkFsDirtyAndFlushVaddr(cpu);
    return Traits::Box(fast_res);
  }

  return EvalFpArithSlow<T>(cpu, op, rm, a1, a2);
}

template <typename T>
inline uint64_t EvalFpFmaFast(CpuState* cpu, FpFmaOp op, uint8_t rm, uint64_t a1, uint64_t a2,
                              uint64_t a3) {
  using Traits = FpTraits<T>;
  using Bits = typename Traits::Bits;

  // Negate product (`a`) for `FNMSUB`/`FNMADD` and addend (`c`) for `FMSUB`/`FNMADD`
  // via IEEE sign-bit XOR before `fmadd` / `f{32,64}_mulAdd` (matches RISC-V Spike).
  const bool neg_prod = (op == FpFmaOp::NMSUB || op == FpFmaOp::NMADD);
  const bool neg_add = (op == FpFmaOp::MSUB || op == FpFmaOp::NMADD);

  Bits ua = Traits::Unbox(a1);
  const Bits ub = Traits::Unbox(a2);
  Bits uc = Traits::Unbox(a3);

  if (neg_prod) {
    ua ^= Traits::kSignBit;
  }
  if (neg_add) {
    uc ^= Traits::kSignBit;
  }

  if (CanUseHardFloat(rm, cpu) && IsNormal<T>(ua) && IsNormal<T>(ub) && IsFinite<T>(uc)) {
    const Bits res = std::bit_cast<Bits>(
        Traits::HostFma(std::bit_cast<T>(ua), std::bit_cast<T>(ub), std::bit_cast<T>(uc)));
    if (IsNormal<T>(res)) {
      MarkFsDirtyAndFlushVaddr(cpu);
      return Traits::Box(res);
    }
  }

  return EvalFpFmaSlow<T>(cpu, rm, ua, ub, uc);
}

template <typename T>
inline uint64_t EvalFpCmpFast(CpuState* cpu, FpCmpOp op, uint64_t a1, uint64_t a2) {
  using Traits = FpTraits<T>;
  using Bits = typename Traits::Bits;

  // `FCLASS.{S,D}` never raises flags and never modifies `mstatus.FS`.
  if (op == FpCmpOp::CLASS) {
    return Classify<T>(Traits::Unbox(a1));
  }

  // Non-NaN comparisons (`FEQ`/`FLT`/`FLE`) never raise any exception flags and
  // never dirty `mstatus.FS`, regardless of `rm` or `NX`.
  const Bits ua = Traits::Unbox(a1);
  const Bits ub = Traits::Unbox(a2);
  if (IsNotNan<T>(ua) && IsNotNan<T>(ub)) {
    const T fa = std::bit_cast<T>(ua);
    const T fb = std::bit_cast<T>(ub);
    if (op == FpCmpOp::EQ) {
      return (fa == fb) ? 1ULL : 0ULL;
    }
    if (op == FpCmpOp::LT) {
      return (fa < fb) ? 1ULL : 0ULL;
    }
    return (fa <= fb) ? 1ULL : 0ULL;
  }

  return EvalFpCmpSlow<T>(cpu, op, a1, a2);
}

}  // namespace

extern "C" {

uint64_t HelperFpArith(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  (void)a3;
  const auto op = static_cast<FpArithOp>(UnpackFpOp(a0));
  const bool is_double = UnpackFpIsDouble(a0);
  const uint8_t rm = UnpackFpRm(a0);

  return is_double ? EvalFpArithFast<double>(cpu, op, rm, a1, a2)
                   : EvalFpArithFast<float>(cpu, op, rm, a1, a2);
}

uint64_t HelperFpFma(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  const auto op = static_cast<FpFmaOp>(UnpackFpOp(a0));
  const bool is_double = UnpackFpIsDouble(a0);
  const uint8_t rm = UnpackFpRm(a0);

  return is_double ? EvalFpFmaFast<double>(cpu, op, rm, a1, a2, a3)
                   : EvalFpFmaFast<float>(cpu, op, rm, a1, a2, a3);
}

uint64_t HelperFpCmp(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  (void)a3;
  const auto op = static_cast<FpCmpOp>(UnpackFpOp(a0));
  const bool is_double = UnpackFpIsDouble(a0);

  return is_double ? EvalFpCmpFast<double>(cpu, op, a1, a2) : EvalFpCmpFast<float>(cpu, op, a1, a2);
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
      result = Sext32(static_cast<uint32_t>(
          f32_to_i32(FpTraits<float>::MakeSf(FpTraits<float>::Unbox(a1)), sf_rm, true)));
      break;
    case FpCvtOp::WU_S:
      result = Sext32(static_cast<uint32_t>(
          f32_to_ui32(FpTraits<float>::MakeSf(FpTraits<float>::Unbox(a1)), sf_rm, true)));
      break;
    case FpCvtOp::L_S:
      result = static_cast<uint64_t>(
          f32_to_i64(FpTraits<float>::MakeSf(FpTraits<float>::Unbox(a1)), sf_rm, true));
      break;
    case FpCvtOp::LU_S:
      result = static_cast<uint64_t>(
          f32_to_ui64(FpTraits<float>::MakeSf(FpTraits<float>::Unbox(a1)), sf_rm, true));
      break;
    case FpCvtOp::W_D:
      result = Sext32(static_cast<uint32_t>(f64_to_i32(FpTraits<double>::MakeSf(a1), sf_rm, true)));
      break;
    case FpCvtOp::WU_D:
      result =
          Sext32(static_cast<uint32_t>(f64_to_ui32(FpTraits<double>::MakeSf(a1), sf_rm, true)));
      break;
    case FpCvtOp::L_D:
      result = static_cast<uint64_t>(f64_to_i64(FpTraits<double>::MakeSf(a1), sf_rm, true));
      break;
    case FpCvtOp::LU_D:
      result = static_cast<uint64_t>(f64_to_ui64(FpTraits<double>::MakeSf(a1), sf_rm, true));
      break;

    // Integer -> Float (32-bit `.W`/`.WU` read only low 32 bits of `gpr[rs1]`).
    case FpCvtOp::S_W:
      result = FpTraits<float>::Box(i32_to_f32(static_cast<int32_t>(static_cast<uint32_t>(a1))).v);
      writes_fpr = true;
      break;
    case FpCvtOp::S_WU:
      result = FpTraits<float>::Box(ui32_to_f32(static_cast<uint32_t>(a1)).v);
      writes_fpr = true;
      break;
    case FpCvtOp::S_L:
      result = FpTraits<float>::Box(i64_to_f32(static_cast<int64_t>(a1)).v);
      writes_fpr = true;
      break;
    case FpCvtOp::S_LU:
      result = FpTraits<float>::Box(ui64_to_f32(a1).v);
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
      result = FpTraits<float>::Box(f64_to_f32(FpTraits<double>::MakeSf(a1)).v);
      writes_fpr = true;
      break;
    case FpCvtOp::D_S:
      result = f32_to_f64(FpTraits<float>::MakeSf(FpTraits<float>::Unbox(a1))).v;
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
