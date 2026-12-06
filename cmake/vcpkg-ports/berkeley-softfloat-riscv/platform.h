#ifndef PLATFORM_H
#define PLATFORM_H

/*
 * Platform configuration for Berkeley SoftFloat-3 compiled as a static C99
 * library on 64-bit little-endian hosts (Apple Silicon ARM64 / x86_64) with
 * RISC-V architectural specialization (`source/RISCV/specialize.h`).
 */
#define LITTLEENDIAN 1

#ifdef __GNUC_STDC_INLINE__
#define INLINE extern inline
#else
#define INLINE static inline
#endif

#define SOFTFLOAT_FAST_INT64 1
#define SOFTFLOAT_FAST_DIV64TO32 1
#define SOFTFLOAT_ROUND_ODD 1

#if defined(__GNUC__) || defined(__clang__)
#define THREAD_LOCAL __thread
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L) && !defined(__STDC_NO_THREADS__)
#define THREAD_LOCAL _Thread_local
#else
#define THREAD_LOCAL
#endif

#endif /* PLATFORM_H */
