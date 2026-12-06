cmake_minimum_required(VERSION 3.24)
project(berkeley-softfloat-riscv C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Collect the exact RV64F + RV64D subset of Berkeley SoftFloat-3 sources plus
# RISC-V architectural specialization (`source/RISCV/`).
set(SOFTFLOAT_PRIMITIVE_SOURCES
    source/s_eq128.c
    source/s_le128.c
    source/s_lt128.c
    source/s_shortShiftLeft128.c
    source/s_shortShiftRight128.c
    source/s_shortShiftRightJam64.c
    source/s_shortShiftRightJam64Extra.c
    source/s_shortShiftRightJam128.c
    source/s_shortShiftRightJam128Extra.c
    source/s_shiftRightJam32.c
    source/s_shiftRightJam64.c
    source/s_shiftRightJam64Extra.c
    source/s_shiftRightJam128.c
    source/s_shiftRightJam128Extra.c
    source/s_shiftRightJam256M.c
    source/s_countLeadingZeros8.c
    source/s_countLeadingZeros16.c
    source/s_countLeadingZeros32.c
    source/s_countLeadingZeros64.c
    source/s_add128.c
    source/s_add256M.c
    source/s_sub128.c
    source/s_sub256M.c
    source/s_mul64ByShifted32To128.c
    source/s_mul64To128.c
    source/s_mul128By32.c
    source/s_mul128To256M.c
    source/s_approxRecip_1Ks.c
    source/s_approxRecip32_1.c
    source/s_approxRecipSqrt_1Ks.c
    source/s_approxRecipSqrt32_1.c
)

set(SOFTFLOAT_RISCV_SOURCES
    source/RISCV/softfloat_raiseFlags.c
    source/RISCV/s_f32UIToCommonNaN.c
    source/RISCV/s_commonNaNToF32UI.c
    source/RISCV/s_propagateNaNF32UI.c
    source/RISCV/s_f64UIToCommonNaN.c
    source/RISCV/s_commonNaNToF64UI.c
    source/RISCV/s_propagateNaNF64UI.c
)

set(SOFTFLOAT_CORE_SOURCES
    source/softfloat_state.c
    source/s_roundToUI32.c
    source/s_roundToUI64.c
    source/s_roundToI32.c
    source/s_roundToI64.c
    source/s_normSubnormalF32Sig.c
    source/s_roundPackToF32.c
    source/s_normRoundPackToF32.c
    source/s_addMagsF32.c
    source/s_subMagsF32.c
    source/s_mulAddF32.c
    source/s_normSubnormalF64Sig.c
    source/s_roundPackToF64.c
    source/s_normRoundPackToF64.c
    source/s_addMagsF64.c
    source/s_subMagsF64.c
    source/s_mulAddF64.c
    source/ui32_to_f32.c
    source/ui32_to_f64.c
    source/ui64_to_f32.c
    source/ui64_to_f64.c
    source/i32_to_f32.c
    source/i32_to_f64.c
    source/i64_to_f32.c
    source/i64_to_f64.c
    source/f32_to_ui32.c
    source/f32_to_ui64.c
    source/f32_to_i32.c
    source/f32_to_i64.c
    source/f32_to_ui32_r_minMag.c
    source/f32_to_ui64_r_minMag.c
    source/f32_to_i32_r_minMag.c
    source/f32_to_i64_r_minMag.c
    source/f32_to_f64.c
    source/f32_roundToInt.c
    source/f32_add.c
    source/f32_sub.c
    source/f32_mul.c
    source/f32_mulAdd.c
    source/f32_div.c
    source/f32_rem.c
    source/f32_sqrt.c
    source/f32_eq.c
    source/f32_le.c
    source/f32_lt.c
    source/f32_eq_signaling.c
    source/f32_le_quiet.c
    source/f32_lt_quiet.c
    source/f32_isSignalingNaN.c
    source/f64_to_ui32.c
    source/f64_to_ui64.c
    source/f64_to_i32.c
    source/f64_to_i64.c
    source/f64_to_ui32_r_minMag.c
    source/f64_to_ui64_r_minMag.c
    source/f64_to_i32_r_minMag.c
    source/f64_to_i64_r_minMag.c
    source/f64_to_f32.c
    source/f64_roundToInt.c
    source/f64_add.c
    source/f64_sub.c
    source/f64_mul.c
    source/f64_mulAdd.c
    source/f64_div.c
    source/f64_rem.c
    source/f64_sqrt.c
    source/f64_eq.c
    source/f64_le.c
    source/f64_lt.c
    source/f64_eq_signaling.c
    source/f64_le_quiet.c
    source/f64_lt_quiet.c
    source/f64_isSignalingNaN.c
)

add_library(softfloat STATIC
    ${SOFTFLOAT_PRIMITIVE_SOURCES}
    ${SOFTFLOAT_RISCV_SOURCES}
    ${SOFTFLOAT_CORE_SOURCES}
)

# `platform.h` sits in the build root; `source/RISCV` provides RISC-V
# `specialize.h` (canonical NaNs, after-rounding tininess, saturation values).
target_include_directories(softfloat
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/source/RISCV"
        "${CMAKE_CURRENT_SOURCE_DIR}/source/include"
    PUBLIC
        $<INSTALL_INTERFACE:include>
)

target_compile_definitions(softfloat
    PRIVATE
        LITTLEENDIAN=1
        SOFTFLOAT_FAST_INT64=1
        SOFTFLOAT_FAST_DIV64TO32=1
        SOFTFLOAT_ROUND_ODD=1
        "INLINE=static inline"
    PUBLIC
        "THREAD_LOCAL=__thread"
)

if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(softfloat PRIVATE -O2 -Wno-unused-parameter)
endif()

include(CMakePackageConfigHelpers)

install(TARGETS softfloat
    EXPORT berkeley-softfloat-riscv-targets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(FILES
    source/include/softfloat.h
    source/include/softfloat_types.h
    DESTINATION include/berkeley-softfloat-riscv
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/berkeley-softfloat-riscv-config.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/berkeley-softfloat-riscv-config.cmake"
    INSTALL_DESTINATION lib/cmake/berkeley-softfloat-riscv
)

install(EXPORT berkeley-softfloat-riscv-targets
    FILE berkeley-softfloat-riscv-targets.cmake
    NAMESPACE berkeley-softfloat-riscv::
    DESTINATION lib/cmake/berkeley-softfloat-riscv
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/berkeley-softfloat-riscv-config.cmake"
    DESTINATION lib/cmake/berkeley-softfloat-riscv
)
