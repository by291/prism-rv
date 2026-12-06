/*
 * Freestanding RV64IMAC compute microbenchmark for prism-rv vs QEMU TCG.
 *
 * Exercises 4 representative integer kernels and prints a deterministic
 * 64-bit checksum plus retired instruction count (`rdinstret`) to UART0,
 * then powers off cleanly via QEMU `virt` `sifive_test` (`0x100000`).
 */

#include <stdint.h>

#define UART0_THR ((volatile uint8_t*)0x10000000ULL)
#define UART0_LSR ((volatile uint8_t*)0x10000005ULL)
#define UART_LSR_THRE 0x20U

static void uart_putc(char c) {
    while ((*UART0_LSR & UART_LSR_THRE) == 0U) {
    }
    *UART0_THR = (uint8_t)c;
}

static void uart_puts(const char* s) {
    while (*s != '\0') {
        uart_putc(*s++);
    }
}

static void uart_put_hex64(uint64_t v) {
    static const char kHex[] = "0123456789abcdef";
    uart_puts("0x");
    for (int shift = 60; shift >= 0; shift -= 4) {
        uart_putc(kHex[(v >> shift) & 0xFULL]);
    }
}

static void uart_put_dec64(uint64_t v) {
    char buf[24];
    int n = 0;
    if (v == 0ULL) {
        uart_putc('0');
        return;
    }
    while (v > 0ULL) {
        buf[n++] = (char)('0' + (v % 10ULL));
        v /= 10ULL;
    }
    while (n > 0) {
        uart_putc(buf[--n]);
    }
}

static inline uint64_t read_instret(void) {
    uint64_t v = 0;
    __asm__ volatile("csrr %0, instret" : "=r"(v));
    return v;
}

/* Prevent GCC from constant-folding across kernel boundaries. */
static volatile uint64_t g_sink = 0;

/* ---------------------------------------------------------------------------
 * Kernel 1: Sieve of Eratosthenes (tight branches, byte memory, immediate adds)
 * --------------------------------------------------------------------------- */
#define SIEVE_N 65536U
static uint8_t g_sieve[SIEVE_N];

static uint64_t bench_sieve(uint32_t rounds) {
    uint64_t acc = 0;
    for (uint32_t r = 0; r < rounds; ++r) {
        for (uint32_t i = 0; i < SIEVE_N; ++i) {
            g_sieve[i] = 1U;
        }
        g_sieve[0] = 0U;
        g_sieve[1] = 0U;

        for (uint32_t p = 2; p * p < SIEVE_N; ++p) {
            if (g_sieve[p] != 0U) {
                for (uint32_t m = p * p; m < SIEVE_N; m += p) {
                    g_sieve[m] = 0U;
                }
            }
        }

        uint64_t sum = 0;
        for (uint32_t i = 2; i < SIEVE_N; ++i) {
            if (g_sieve[i] != 0U) {
                sum += i;
            }
        }
        acc ^= (sum + r);
    }
    return acc;
}

/* ---------------------------------------------------------------------------
 * Kernel 2: Integer Matrix Multiply 64x64 (RV64M multiply-accumulate + strides)
 * --------------------------------------------------------------------------- */
#define MAT_N 64U
static uint64_t g_mat_a[MAT_N * MAT_N];
static uint64_t g_mat_b[MAT_N * MAT_N];
static uint64_t g_mat_c[MAT_N * MAT_N];

static uint64_t bench_matmul(uint32_t rounds) {
    for (uint32_t i = 0; i < MAT_N * MAT_N; ++i) {
        g_mat_a[i] = (uint64_t)(i * 131U + 17U);
        g_mat_b[i] = (uint64_t)((i ^ 0x5AU) * 257U + 3U);
    }

    uint64_t acc = 0;
    for (uint32_t r = 0; r < rounds; ++r) {
        for (uint32_t i = 0; i < MAT_N; ++i) {
            const uint32_t row_off = i * MAT_N;
            for (uint32_t j = 0; j < MAT_N; ++j) {
                uint64_t sum = r;
                for (uint32_t k = 0; k < MAT_N; ++k) {
                    sum += g_mat_a[row_off + k] * g_mat_b[k * MAT_N + j];
                }
                g_mat_c[row_off + j] = sum;
            }
        }
        for (uint32_t i = 0; i < MAT_N * MAT_N; ++i) {
            acc = (acc * 1315423911ULL) ^ g_mat_c[i];
        }
    }
    return acc;
}

/* ---------------------------------------------------------------------------
 * Kernel 3: CRC32 / Bit-Twiddling Hash (shifts, XORs, logical bitmask imms)
 * --------------------------------------------------------------------------- */
static uint64_t bench_crc_hash(uint32_t iters) {
    uint32_t crc = 0xFFFFFFFFU;
    uint64_t state = 0x0123456789ABCDEFULL;

    for (uint32_t i = 0; i < iters; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;

        uint32_t byte = (uint32_t)(state & 0xFFULL);
        crc ^= byte;
        for (uint32_t b = 0; b < 8U; ++b) {
            const uint32_t mask = (uint32_t)(-(int32_t)(crc & 1U));
            crc = (crc >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ((uint64_t)crc << 32) ^ (state & 0xFFFFFFFFULL);
}

/* ---------------------------------------------------------------------------
 * Kernel 4: Pointer Chasing + Indirect Function Dispatch (JALR / JumpCache)
 * --------------------------------------------------------------------------- */
typedef uint64_t (*OpFn)(uint64_t, uint64_t);

__attribute__((noinline)) static uint64_t op_mix0(uint64_t a, uint64_t b) {
    return (a + b) ^ (a >> 5);
}

__attribute__((noinline)) static uint64_t op_mix1(uint64_t a, uint64_t b) {
    return (a ^ (b << 3)) + 0x9E3779B9ULL;
}

__attribute__((noinline)) static uint64_t op_mix2(uint64_t a, uint64_t b) {
    return (a - b) ^ ((b & 0xFFFULL) << 7);
}

__attribute__((noinline)) static uint64_t op_mix3(uint64_t a, uint64_t b) {
    return ((a << 1) | (a >> 63)) ^ (b + 17ULL);
}

struct Node {
    struct Node* next;
    uint64_t val;
    uint32_t fn_idx;
};

#define LIST_N 4096U
static struct Node g_nodes[LIST_N];
static OpFn const g_ops[4] = {op_mix0, op_mix1, op_mix2, op_mix3};

static uint64_t bench_indirect_chase(uint32_t steps) {
    /* Build a single full-period permutation cycle via coprime stride 1531. */
    uint32_t cur = 0;
    for (uint32_t i = 0; i < LIST_N; ++i) {
        const uint32_t nxt = (cur + 1531U) & (LIST_N - 1U);
        g_nodes[cur].next = &g_nodes[nxt];
        g_nodes[cur].val = (uint64_t)(cur * 2654435761U + 1U);
        g_nodes[cur].fn_idx = i & 3U;
        cur = nxt;
    }

    const struct Node* node = &g_nodes[0];
    uint64_t acc = 0xCAFEBABE12345678ULL;
    for (uint32_t s = 0; s < steps; ++s) {
        OpFn fn = g_ops[node->fn_idx];
        acc = fn(acc, node->val);
        node = node->next;
    }
    return acc;
}

int main(void) {
    const uint64_t start_instret = read_instret();

    uint64_t checksum = 0x13579BDF2468ACE0ULL;
    checksum ^= bench_sieve(2400U);
    checksum = (checksum * 0x100000001B3ULL) ^ bench_matmul(320U);
    checksum = (checksum * 0x100000001B3ULL) ^ bench_crc_hash(12000000U);
    checksum = (checksum * 0x100000001B3ULL) ^ bench_indirect_chase(24000000U);
    g_sink = checksum;

    const uint64_t elapsed_instret = read_instret() - start_instret;

    uart_puts("CHECKSUM=");
    uart_put_hex64(g_sink);
    uart_puts("\nINSTRET=");
    uart_put_dec64(elapsed_instret);
    uart_puts("\n");
    return 0;
}
