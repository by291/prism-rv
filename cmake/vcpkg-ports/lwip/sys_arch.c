#ifndef __APPLE__
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <stdlib.h>
#include <time.h>

#if defined(__linux__)
#include <sys/random.h>
#endif

#include "lwip/sys.h"

u32_t sys_now(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    return 0;
  }
  const uint64_t ms = ((uint64_t)ts.tv_sec * 1000ULL) + ((uint64_t)ts.tv_nsec / 1000000ULL);
  return (u32_t)ms;
}

uint32_t prism_lwip_rand(void) {
#if defined(__APPLE__)
  return arc4random();
#elif defined(__linux__)
  uint32_t val = 0;
  if (getrandom(&val, sizeof(val), 0) == (ssize_t)sizeof(val)) {
    return val;
  }
  return sys_now() ^ (uint32_t)rand();
#else
  return sys_now() ^ (uint32_t)rand();
#endif
}
