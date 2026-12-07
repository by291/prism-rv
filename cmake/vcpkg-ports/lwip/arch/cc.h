#ifndef PRISM_LWIP_ARCH_CC_H
#define PRISM_LWIP_ARCH_CC_H

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#define BYTE_ORDER BIG_ENDIAN
#else
#define BYTE_ORDER LITTLE_ENDIAN
#endif

#define LWIP_NO_STDDEF_H 0
#define LWIP_NO_STDINT_H 0
#define LWIP_NO_INTTYPES_H 0
#define LWIP_NO_LIMITS_H 0
#define LWIP_NO_CTYPE_H 0

#define PACK_STRUCT_FIELD(x) x
#define PACK_STRUCT_STRUCT __attribute__((packed))
#define PACK_STRUCT_BEGIN
#define PACK_STRUCT_END

#define LWIP_PLATFORM_DIAG(x) \
  do {                        \
    printf x;                 \
  } while (0)

#define LWIP_PLATFORM_ASSERT(x)                                                    \
  do {                                                                             \
    fprintf(stderr, "lwIP assertion failed: %s (%s:%d)\n", x, __FILE__, __LINE__); \
    abort();                                                                       \
  } while (0)

#ifdef __cplusplus
extern "C" {
#endif
uint32_t prism_lwip_rand(void);
#ifdef __cplusplus
}
#endif

#define LWIP_RAND() prism_lwip_rand()

#endif /* PRISM_LWIP_ARCH_CC_H */
