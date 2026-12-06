# `prism-rv` System Tests & QEMU Benchmarks

Automated Python `pytest` suites verifying `prism-rv` end-to-end against official `riscv-tests` (in both `--exec=jit` and `--exec=ir-interp` modes), headless upstream MIT `xv6-riscv` (`CPUS=1`, boot + shell + `usertests`), and side-by-side performance benchmarking against `qemu-system-riscv64`.

## 1. Build `prism-rv` and Python Virtual Environment Setup

From the repository root (configure with `RelWithDebInfo` via CMake presets for JIT performance):

```bash
cmake --preset default
cmake --build build
python3 -m venv .venv
.venv/bin/pip install -r tests/system/requirements.txt
```

## 2. Building Guest Workloads (Outside the Repo)

Keep third-party guest clones in `/tmp/prism-rv-workloads/` (never inside this repository).

### Official `riscv-tests` (`isa/`)

```bash
mkdir -p /tmp/prism-rv-workloads
git clone --depth 1 https://github.com/riscv-software-src/riscv-tests.git /tmp/prism-rv-workloads/riscv-tests
git -C /tmp/prism-rv-workloads/riscv-tests submodule update --init --recursive --depth 1
```

Build the RV64 ISA suites (`rv64ui`, `rv64uc`, `rv64um`, `rv64ua`, `rv64uf`, `rv64ud`, `rv64si`, `rv64mi`). On toolchains with newlib (`riscv64-unknown-elf-gcc`):

```bash
cd /tmp/prism-rv-workloads/riscv-tests
autoconf
./configure --prefix=/tmp/prism-rv-workloads/riscv-tests-install --with-xlen=64
make -C isa -j"$(sysctl -n hw.ncpu)" XLEN=64 rv64ui rv64uc rv64um rv64ua rv64uf rv64ud rv64si rv64mi
```

On macOS Homebrew bare-metal `riscv64-elf-gcc` (which omits newlib headers needed by `env/v/*.c` for `rv64ui-v-*`), provide minimal freestanding stub headers:

```bash
mkdir -p /tmp/prism-rv-workloads/stub-inc
printf '#pragma once\n#include <stddef.h>\nvoid* memcpy(void*, const void*, size_t);\nvoid* memset(void*, int, size_t);\nsize_t strlen(const char*);\nint strcmp(const char*, const char*);\nint memcmp(const void*, const void*, size_t);\nchar* strcpy(char*, const char*);\nlong atol(const char*);\n' > /tmp/prism-rv-workloads/stub-inc/string.h
touch /tmp/prism-rv-workloads/stub-inc/ctype.h /tmp/prism-rv-workloads/stub-inc/stdio.h
make -C /tmp/prism-rv-workloads/riscv-tests/isa -j"$(sysctl -n hw.ncpu)" \
  XLEN=64 RISCV_PREFIX=riscv64-elf- \
  RISCV_GCC_OPTS="-static -mcmodel=medany -fvisibility=hidden -nostdlib -nostartfiles -ffreestanding -isystem /tmp/prism-rv-workloads/stub-inc" \
  rv64ui rv64uc rv64um rv64ua rv64uf rv64ud rv64si rv64mi
```

### Upstream MIT `xv6-riscv` (`CPUS=1`)

```bash
git clone --depth 1 https://github.com/mit-pdos/xv6-riscv.git /tmp/prism-rv-workloads/xv6-riscv
make -C /tmp/prism-rv-workloads/xv6-riscv -j"$(sysctl -n hw.ncpu)" TOOLPREFIX=riscv64-elf- CPUS=1 fs.img kernel/kernel
```

## 3. Running the Suites

If `RISCV_TESTS_DIR` or `XV6_DIR` is unset, the corresponding tests skip cleanly with setup instructions:

```bash
.venv/bin/pytest tests/system -v
```

Run the full official `riscv-tests` suite in parallel across CPU cores (tests both `jit` and `ir-interp`):

```bash
RISCV_TESTS_DIR=/tmp/prism-rv-workloads/riscv-tests/isa .venv/bin/pytest tests/system/test_riscv_tests.py -n auto -v
```

Run headless `xv6-riscv` boot, shell checks, and full `usertests`:

```bash
XV6_DIR=/tmp/prism-rv-workloads/xv6-riscv .venv/bin/pytest tests/system/test_xv6.py -v
```

(`test_xv6.py` copies `fs.img` to a temporary file per run so `$XV6_DIR/fs.img` stays untouched.)

## 4. Benchmarking vs. `qemu-system-riscv64`

Run the freestanding compute microbenchmark (sieve + matmul + CRC32 + indirect dispatch; requires `riscv64-elf-gcc`):

```bash
.venv/bin/python tests/system/benchmark_qemu.py --workload compute
```

Run full-system `xv6-riscv` benchmarks:

```bash
XV6_DIR=/tmp/prism-rv-workloads/xv6-riscv .venv/bin/python tests/system/benchmark_qemu.py
```

Options:
- `--workload {compute,usertests,usertests-q,boot}` (default: `usertests`)
- `--inline-stats` to opt into emitting inline JIT SoftTLB / `JumpCache` hit counters (off by default for un-instrumented timing)
- `--elf <path>` to benchmark a standalone HTIF ELF under `prism-rv --stats`
- `--timeout <seconds>` (default: `900`)
