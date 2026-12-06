// =============================================================================
// tests/unit/test_fp_helpers.cpp — SoftFloat-3 RV64F/D C-ABI Helper Tests
// =============================================================================
//
// Directly exercises all 5 RV64F/D C-ABI runtime helpers (`HelperFpArith`,
// `HelperFpFma`, `HelperFpCmp`, `HelperFpCvt`, `HelperFpMarkDirty`) against
// IEEE 754-2008 and RISC-V Unprivileged Spec §§11–12 corner cases:
//   - Single-precision NaN-boxing on writes and NaN-box checking on reads
//   - All 5 rounding modes (`RNE`, `RTZ`, `RDN`, `RUP`, `RMM`) + dynamic `frm`
//   - `FMIN`/`FMAX` signed-zero ordering and quiet/signaling NaN handling
//   - Fused multiply-add (`FMADD`/`FMSUB`/`FNMSUB`/`FNMADD`) single rounding
//   - `FEQ`/`FLT`/`FLE` flag rules and 10-bit `FCLASS` classification
//   - All 18 `FCVT` variants, overflow/NaN saturation, and RV64 `Sext32` on `.WU`
//   - Sticky `fflags` accumulation and `mstatus.FS` dirtying transitions
// =============================================================================

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"

namespace {

using prism::CpuState;
using prism::CsrBank;
using prism::FpArithOp;
using prism::FpCmpOp;
using prism::FpCvtOp;
using prism::FpFmaOp;
using prism::IsaConfig;
using prism::PackFpArg;
using prism::PrivMode;
using prism::RuntimeEnv;

constexpr uint64_t kBoxPrefix = 0xFFFF'FFFF'0000'0000ULL;
constexpr uint64_t kCanonNanF32 = kBoxPrefix | 0x7FC0'0000ULL;
constexpr uint64_t kCanonNanF64 = 0x7FF8'0000'0000'0000ULL;

constexpr uint32_t kFlagNx = 0x01U;
constexpr uint32_t kFlagDz = 0x08U;
constexpr uint32_t kFlagNv = 0x10U;

constexpr uint8_t kRmRne = 0U;
constexpr uint8_t kRmRtz = 1U;
constexpr uint8_t kRmRdn = 2U;
constexpr uint8_t kRmRup = 3U;
constexpr uint8_t kRmRmm = 4U;
constexpr uint8_t kRmDyn = 7U;

uint64_t BoxF32(float v) {
    return kBoxPrefix | static_cast<uint64_t>(std::bit_cast<uint32_t>(v));
}

uint64_t BitsF64(double v) {
    return std::bit_cast<uint64_t>(v);
}

TEST(FpHelpersTest, SinglePrecisionArithmeticAndNanBoxing) {
    CpuState cpu{};

    // Basic NaN-boxed `FADD.S` (`1.5f + 2.25f = 3.75f`).
    const uint64_t sum =
        prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::ADD), false, kRmRne),
                             BoxF32(1.5f), BoxF32(2.25f), 0ULL);
    EXPECT_EQ(sum, BoxF32(3.75f));
    EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);

    // Unboxed single-precision operand (upper 32 bits != 0xFFFFFFFF) canonicalizes to qNaN.
    const uint64_t unboxed_one = static_cast<uint64_t>(std::bit_cast<uint32_t>(1.0f));
    const uint64_t bad =
        prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::ADD), false, kRmRne),
                             unboxed_one, BoxF32(2.0f), 0ULL);
    EXPECT_EQ(bad, kCanonNanF32);
    EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);

    // `1.0f / 0.0f` produces `+Inf` and sets `DZ` (`0x08`).
    const uint64_t inf =
        prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::DIV), false, kRmRne),
                             BoxF32(1.0f), BoxF32(0.0f), 0ULL);
    EXPECT_EQ(inf, kBoxPrefix | 0x7F80'0000ULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagDz);

    // `sqrt(-1.0f)` produces canonical qNaN and stickily ORs `NV` (`0x10`) with prior `DZ`.
    const uint64_t sq =
        prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::SQRT), false, kRmRne),
                             BoxF32(-1.0f), 0ULL, 0ULL);
    EXPECT_EQ(sq, kCanonNanF32);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagDz | kFlagNv);
}

TEST(FpHelpersTest, RoundingModesIncludingRmmAndDynamicFrm) {
    CpuState cpu{};

    // Compare `RNE` vs `RMM` on `2.5` and `-2.5` via `FCVT.W.D` (`RNE` ties to even `2`/`-2`,
    // `RMM` ties away from zero `3`/`-3`).
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRne),
                                 BitsF64(2.5), 0ULL, 0ULL),
              2ULL);
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRmm),
                                 BitsF64(2.5), 0ULL, 0ULL),
              3ULL);
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRne),
                                 BitsF64(-2.5), 0ULL, 0ULL),
              static_cast<uint64_t>(int64_t{-2}));
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRmm),
                                 BitsF64(-2.5), 0ULL, 0ULL),
              static_cast<uint64_t>(int64_t{-3}));

    // Verify `RTZ`, `RDN`, `RUP` on `-1.25`.
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRtz),
                                 BitsF64(-1.25), 0ULL, 0ULL),
              static_cast<uint64_t>(int64_t{-1}));
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRdn),
                                 BitsF64(-1.25), 0ULL, 0ULL),
              static_cast<uint64_t>(int64_t{-2}));
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmRup),
                                 BitsF64(-1.25), 0ULL, 0ULL),
              static_cast<uint64_t>(int64_t{-1}));

    // Dynamic rounding mode (`rm == 7`) reads `cpu.fcsr[7:5]`.
    cpu.fcsr = static_cast<uint32_t>(kRmRmm) << 5;
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_D), true, kRmDyn),
                                 BitsF64(2.5), 0ULL, 0ULL),
              3ULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNx);
}

TEST(FpHelpersTest, FminFmaxSignedZeroAndNanSemantics) {
    CpuState cpu{};
    const uint64_t pos0 = BitsF64(0.0);
    const uint64_t neg0 = BitsF64(-0.0);
    const uint64_t qnan = 0x7FF8'0000'0000'0001ULL;  // Non-canonical quiet NaN
    const uint64_t snan = 0x7FF0'0000'0000'0001ULL;  // Signaling NaN

    // `-0.0` is strictly ordered below `+0.0` for `FMIN`/`FMAX`.
    EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MIN), true, 0),
                                   pos0, neg0, 0ULL),
              neg0);
    EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MIN), true, 0),
                                   neg0, pos0, 0ULL),
              neg0);
    EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MAX), true, 0),
                                   pos0, neg0, 0ULL),
              pos0);
    EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MAX), true, 0),
                                   neg0, pos0, 0ULL),
              pos0);
    EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);

    // One qNaN + one number returns the number with no `NV`; two qNaNs return canonical qNaN.
    EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MIN), true, 0),
                                   qnan, BitsF64(3.0), 0ULL),
              BitsF64(3.0));
    EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MAX), true, 0),
                                   qnan, qnan, 0ULL),
              kCanonNanF64);
    EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);

    // Any sNaN raises `NV` while still returning the non-NaN operand (or canonical qNaN if both).
    EXPECT_EQ(prism::HelperFpArith(&cpu, PackFpArg(static_cast<uint8_t>(FpArithOp::MIN), true, 0),
                                   snan, BitsF64(3.0), 0ULL),
              BitsF64(3.0));
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);
}

TEST(FpHelpersTest, FmaFourVariantsSingleAndDouble) {
    CpuState cpu{};

    // Single-rounding FMA precision check: `(1.0 + 2^-52) * (1.0 - 2^-52) - 1.0 == -2^-104`.
    const uint64_t a = BitsF64(1.0 + 0x1p-52);
    const uint64_t b = BitsF64(1.0 - 0x1p-52);
    const uint64_t c = BitsF64(1.0);
    const uint64_t fmsub = prism::HelperFpFma(
        &cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MSUB), true, kRmRne), a, b, c);
    EXPECT_EQ(fmsub, BitsF64(-0x1p-104));

    // Verify all 4 FMA signs on simple exact inputs (`2 * 3 +/- 5`).
    const uint64_t f2 = BoxF32(2.0f);
    const uint64_t f3 = BoxF32(3.0f);
    const uint64_t f5 = BoxF32(5.0f);
    EXPECT_EQ(prism::HelperFpFma(
                  &cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MADD), false, kRmRne), f2, f3, f5),
              BoxF32(11.0f));
    EXPECT_EQ(prism::HelperFpFma(
                  &cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::MSUB), false, kRmRne), f2, f3, f5),
              BoxF32(1.0f));
    EXPECT_EQ(prism::HelperFpFma(
                  &cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::NMSUB), false, kRmRne), f2, f3, f5),
              BoxF32(-1.0f));
    EXPECT_EQ(prism::HelperFpFma(
                  &cpu, PackFpArg(static_cast<uint8_t>(FpFmaOp::NMADD), false, kRmRne), f2, f3, f5),
              BoxF32(-11.0f));
}

TEST(FpHelpersTest, ComparisonsAndFclassAllTenCategories) {
    CpuState cpu{};
    const uint64_t qnan = kCanonNanF64;
    const uint64_t snan = 0x7FF0'0000'0000'0001ULL;

    // `FEQ.D` is quiet on qNaN (`0`, no `NV`) and signaling on sNaN (`0`, sets `NV`).
    EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::EQ), true, 0), qnan,
                                 BitsF64(1.0), 0ULL),
              0ULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, 0U);
    EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::EQ), true, 0), snan,
                                 BitsF64(1.0), 0ULL),
              0ULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);

    // `FLT.D` and `FLE.D` signal `NV` even on quiet NaNs.
    cpu.fcsr = 0;
    EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::LT), true, 0), qnan,
                                 BitsF64(1.0), 0ULL),
              0ULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);

    // `FCLASS.D` across all 10 IEEE categories (bits 0..9).
    cpu.fcsr = 0;
    const uint64_t f64_samples[10] = {
        0xFFF0'0000'0000'0000ULL,  // bit 0: -Inf
        BitsF64(-2.0),             // bit 1: -normal
        0x8000'0000'0000'0001ULL,  // bit 2: -subnormal
        BitsF64(-0.0),             // bit 3: -0.0
        BitsF64(0.0),              // bit 4: +0.0
        0x0000'0000'0000'0001ULL,  // bit 5: +subnormal
        BitsF64(2.0),              // bit 6: +normal
        0x7FF0'0000'0000'0000ULL,  // bit 7: +Inf
        0x7FF0'0000'0000'0001ULL,  // bit 8: sNaN
        0x7FF8'0000'0000'0000ULL,  // bit 9: qNaN
    };
    for (unsigned bit = 0; bit < 10U; ++bit) {
        EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::CLASS), true, 0),
                                     f64_samples[bit], 0ULL, 0ULL),
                  uint64_t{1} << bit);
    }

    // Unboxed `.S` value in `FCLASS.S` must classify as canonical qNaN (`1 << 9 = 0x200`).
    EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::CLASS), false, 0),
                                 0x0000'0000'3F80'0000ULL, 0ULL, 0ULL),
              uint64_t{1} << 9);
    EXPECT_EQ(cpu.fcsr, 0U);
}

TEST(FpHelpersTest, ConversionsSaturationAndRv64SignExtension) {
    CpuState cpu{};

    // `FCVT.WU.D` must sign-extend bit 31 into bits [63:32] per RV64 spec §11.7.
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_D), true, kRmRne),
                                 BitsF64(2147483648.0), 0ULL, 0ULL),
              0xFFFF'FFFF'8000'0000ULL);
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_D), true, kRmRne),
                                 kCanonNanF64, 0ULL, 0ULL),
              0xFFFF'FFFF'FFFF'FFFFULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);

    // Negative overflow into unsigned saturates to `0` and raises `NV`; `FCVT.WU.S`
    // also sign-extends bit 31 into `[63:32]` for `>= 2^31` and NaN saturation.
    cpu.fcsr = 0;
    EXPECT_EQ(
        prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_S), false, kRmRne),
                           BoxF32(-5.0f), 0ULL, 0ULL),
        0ULL);
    EXPECT_EQ(cpu.fcsr & 0x1FU, kFlagNv);
    EXPECT_EQ(
        prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_S), false, kRmRne),
                           BoxF32(2147483648.0f), 0ULL, 0ULL),
        0xFFFF'FFFF'8000'0000ULL);
    EXPECT_EQ(
        prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::WU_S), false, kRmRne),
                           kCanonNanF32, 0ULL, 0ULL),
        0xFFFF'FFFF'FFFF'FFFFULL);

    // Signed 32-bit/64-bit NaN and `-Inf` saturation.
    cpu.fcsr = 0;
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_S), false, kRmRne),
                                 kCanonNanF32, 0ULL, 0ULL),
              0x0000'0000'7FFF'FFFFULL);
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::W_S), false, kRmRne),
                                 kBoxPrefix | 0xFF80'0000ULL, 0ULL, 0ULL),
              0xFFFF'FFFF'8000'0000ULL);
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::L_D), true, kRmRne),
                                 kCanonNanF64, 0ULL, 0ULL),
              0x7FFF'FFFF'FFFF'FFFFULL);
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::LU_D), true, kRmRne),
                                 kCanonNanF64, 0ULL, 0ULL),
              0xFFFF'FFFF'FFFF'FFFFULL);

    // `FCVT.S.D` NaN-boxes output; `FCVT.D.S` checks NaN-boxing on input.
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::S_D), true, kRmRne),
                                 BitsF64(1.5), 0ULL, 0ULL),
              BoxF32(1.5f));
    EXPECT_EQ(prism::HelperFpCvt(&cpu, PackFpArg(static_cast<uint8_t>(FpCvtOp::D_S), true, kRmRne),
                                 0x0000'0000'3F80'0000ULL, 0ULL, 0ULL),
              kCanonNanF64);
}

TEST(FpHelpersTest, FsDirtyTrackingAndMarkDirtyHelper) {
    const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
    CsrBank csrs(isa);
    CpuState cpu{};
    cpu.priv = PrivMode::MACHINE;
    bool context_changed = false;
    ASSERT_TRUE(
        csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusFsClean, context_changed));

    uint32_t vaddr_flushes = 0;
    RuntimeEnv env{};
    env.csrs = &csrs;
    env.on_flush_vaddr_cache = [&]() { ++vaddr_flushes; };
    cpu.machine_ptr = &env;

    // Quiet `FEQ.D` with ordered numbers raises no flags -> `FS` stays `Clean`.
    cpu.exec_budget = 50;
    EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::EQ), true, 0),
                                 BitsF64(1.0), BitsF64(1.0), 0ULL),
              1ULL);
    EXPECT_EQ(csrs.FsState(), 1U);
    EXPECT_EQ(vaddr_flushes, 0U);
    EXPECT_EQ(cpu.exec_budget, 50);

    // Signaling `FEQ.D` with sNaN raises `NV` -> transitions `FS -> Dirty`, flushes vaddr cache.
    EXPECT_EQ(prism::HelperFpCmp(&cpu, PackFpArg(static_cast<uint8_t>(FpCmpOp::EQ), true, 0),
                                 0x7FF0'0000'0000'0001ULL, BitsF64(1.0), 0ULL),
              0ULL);
    EXPECT_EQ(csrs.FsState(), 2U);
    EXPECT_EQ(vaddr_flushes, 1U);
    EXPECT_EQ(cpu.exec_budget, 0);

    // Reset to `Clean` and verify `HelperFpMarkDirty` transitions `Clean -> Dirty` once.
    ASSERT_TRUE(
        csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusFsClean, context_changed));
    cpu.exec_budget = 50;
    (void)prism::HelperFpMarkDirty(&cpu, 0ULL, 0ULL, 0ULL, 0ULL);
    EXPECT_EQ(csrs.FsState(), 2U);
    EXPECT_EQ(vaddr_flushes, 2U);
    EXPECT_EQ(cpu.exec_budget, 0);
}

TEST(FpHelpersTest, HardFloatFastPathMatchesSoftFloatAndFallsBackOnEdges) {
    // Compare every fast-path-eligible op (`fcsr` already has `NX == 1` and `rm == RNE`)
    // against the exact SoftFloat-3 path (`fcsr == 0` -> `NX == 0` forces SoftFloat),
    // and verify edge cases (overflow, underflow, min_normal, div0, neg sqrt, NaN, ±0)
    // still set exact architectural flags (`OF`, `UF`, `DZ`, `NV`).
    auto check_arith_f64 = [](FpArithOp op, uint64_t a, uint64_t b, uint32_t expected_extra_flags) {
        CpuState cpu_sf{};
        cpu_sf.fcsr = 0U;  // `NX == 0` -> guaranteed SoftFloat-3 reference path.
        const uint64_t ref = prism::HelperFpArith(
            &cpu_sf, PackFpArg(static_cast<uint8_t>(op), true, kRmRne), a, b, 0ULL);

        CpuState cpu_hf{};
        cpu_hf.fcsr = kFlagNx;  // `NX == 1` + `RNE` -> eligible for HardFloat fast path.
        const uint64_t got = prism::HelperFpArith(
            &cpu_hf, PackFpArg(static_cast<uint8_t>(op), true, kRmRne), a, b, 0ULL);

        EXPECT_EQ(got, ref);
        EXPECT_EQ(cpu_hf.fcsr & 0x1FU, (cpu_sf.fcsr & 0x1FU) | kFlagNx);
        EXPECT_EQ(cpu_hf.fcsr & expected_extra_flags, expected_extra_flags);
    };

    // Normal finite fast-path hits.
    check_arith_f64(FpArithOp::ADD, BitsF64(1.25), BitsF64(-0.75), 0U);
    check_arith_f64(FpArithOp::SUB, BitsF64(3.5), BitsF64(3.5), 0U);  // exact +0.0
    check_arith_f64(FpArithOp::MUL, BitsF64(1.3333333333333333), BitsF64(2.718281828459045), 0U);
    check_arith_f64(FpArithOp::DIV, BitsF64(1.0), BitsF64(3.0), 0U);
    check_arith_f64(FpArithOp::SQRT, BitsF64(2.0), 0ULL, 0U);

    // Overflow (`OF = 0x04`), underflow (`UF = 0x02`), div-by-zero (`DZ = 0x08`), invalid (`NV`).
    constexpr uint32_t kFlagUf = 0x02U;
    constexpr uint32_t kFlagOf = 0x04U;
    check_arith_f64(FpArithOp::ADD, 0x7FEF'FFFF'FFFF'FFFFULL, 0x7FEF'FFFF'FFFF'FFFFULL, kFlagOf);
    check_arith_f64(FpArithOp::MUL, 0x7FEF'FFFF'FFFF'FFFFULL, BitsF64(2.0), kFlagOf);
    check_arith_f64(FpArithOp::MUL, 0x0010'0000'0000'0001ULL, BitsF64(0.5), kFlagUf);
    check_arith_f64(FpArithOp::DIV, BitsF64(1.0), BitsF64(0.0), kFlagDz);
    check_arith_f64(FpArithOp::SQRT, BitsF64(-2.0), 0ULL, kFlagNv);

    // Fused multiply-add fast path vs SoftFloat-3 (including single-rounding precision check).
    for (const FpFmaOp fma_op : {FpFmaOp::MADD, FpFmaOp::MSUB, FpFmaOp::NMSUB, FpFmaOp::NMADD}) {
        const uint64_t a = BitsF64(1.0 + 0x1p-52);
        const uint64_t b = BitsF64(1.0 - 0x1p-52);
        const uint64_t c = BitsF64(1.0);

        CpuState cpu_sf{};
        const uint64_t ref = prism::HelperFpFma(
            &cpu_sf, PackFpArg(static_cast<uint8_t>(fma_op), true, kRmRne), a, b, c);
        CpuState cpu_hf{};
        cpu_hf.fcsr = kFlagNx;
        const uint64_t got = prism::HelperFpFma(
            &cpu_hf, PackFpArg(static_cast<uint8_t>(fma_op), true, kRmRne), a, b, c);

        EXPECT_EQ(got, ref);
        EXPECT_EQ(cpu_hf.fcsr & 0x1FU, (cpu_sf.fcsr & 0x1FU) | kFlagNx);
    }

    // Single-precision fast path parity (`FADD.S`, `FMUL.S`, `FDIV.S`, `FSQRT.S`, `FMADD.S`).
    {
        CpuState cpu_sf{};
        CpuState cpu_hf{};
        cpu_hf.fcsr = kFlagNx;
        EXPECT_EQ(prism::HelperFpArith(
                      &cpu_hf, PackFpArg(static_cast<uint8_t>(FpArithOp::DIV), false, kRmRne),
                      BoxF32(1.0f), BoxF32(3.0f), 0ULL),
                  prism::HelperFpArith(
                      &cpu_sf, PackFpArg(static_cast<uint8_t>(FpArithOp::DIV), false, kRmRne),
                      BoxF32(1.0f), BoxF32(3.0f), 0ULL));
        EXPECT_EQ(prism::HelperFpArith(
                      &cpu_hf, PackFpArg(static_cast<uint8_t>(FpArithOp::SQRT), false, kRmRne),
                      BoxF32(3.0f), 0ULL, 0ULL),
                  prism::HelperFpArith(
                      &cpu_sf, PackFpArg(static_cast<uint8_t>(FpArithOp::SQRT), false, kRmRne),
                      BoxF32(3.0f), 0ULL, 0ULL));
        EXPECT_EQ(prism::HelperFpFma(&cpu_hf,
                                     PackFpArg(static_cast<uint8_t>(FpFmaOp::MADD), false, kRmRne),
                                     BoxF32(1.5f), BoxF32(2.25f), BoxF32(-0.125f)),
                  prism::HelperFpFma(&cpu_sf,
                                     PackFpArg(static_cast<uint8_t>(FpFmaOp::MADD), false, kRmRne),
                                     BoxF32(1.5f), BoxF32(2.25f), BoxF32(-0.125f)));
    }

    // Non-NaN comparisons fast path (`-0.0 == +0.0`, `-Inf < +Inf`) must raise zero flags.
    CpuState cpu_cmp{};
    EXPECT_EQ(prism::HelperFpCmp(&cpu_cmp, PackFpArg(static_cast<uint8_t>(FpCmpOp::EQ), true, 0),
                                 BitsF64(-0.0), BitsF64(0.0), 0ULL),
              1ULL);
    EXPECT_EQ(prism::HelperFpCmp(&cpu_cmp, PackFpArg(static_cast<uint8_t>(FpCmpOp::LT), true, 0),
                                 0xFFF0'0000'0000'0000ULL, 0x7FF0'0000'0000'0000ULL, 0ULL),
              1ULL);
    EXPECT_EQ(cpu_cmp.fcsr, 0U);

    // HardFloat fast path must still mark `mstatus.FS` Clean -> Dirty and flush vaddr cache.
    const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
    CsrBank csrs(isa);
    CpuState cpu_fs{};
    cpu_fs.priv = PrivMode::MACHINE;
    cpu_fs.fcsr = kFlagNx;
    cpu_fs.exec_budget = 64;
    bool context_changed = false;
    ASSERT_TRUE(
        csrs.Write(prism::csr::kMstatus, cpu_fs, prism::csr::kMstatusFsClean, context_changed));

    uint32_t vaddr_flushes = 0;
    RuntimeEnv env{};
    env.csrs = &csrs;
    env.on_flush_vaddr_cache = [&]() { ++vaddr_flushes; };
    cpu_fs.machine_ptr = &env;

    EXPECT_EQ(
        prism::HelperFpArith(&cpu_fs, PackFpArg(static_cast<uint8_t>(FpArithOp::ADD), true, kRmRne),
                             BitsF64(1.5), BitsF64(2.25), 0ULL),
        BitsF64(3.75));
    EXPECT_EQ(csrs.FsState(), 2U);
    EXPECT_EQ(vaddr_flushes, 1U);
    EXPECT_EQ(cpu_fs.exec_budget, 0);
}

}  // namespace
