# Tier 1 — Track 1: Bug Fixes & Engineering Guardrails Design

**Date:** 2026-12-06
**Status:** Approved
**Scope:** Tier 1 Debt Cleanup — Track 1 of 5 (Correctness fixes + build/sanitizer/test guardrails)

## Intent & Why

Before undertaking larger structural refactors across `prism-rv` (Tier 1 Tracks 2–5), we must fix the concrete correctness bugs, Release-mode UB hazards, and SMP concurrency issues uncovered during the full-repository audit, and put sanitizer + granular CTest guardrails in place so every subsequent refactor runs behind a reliable safety net.

## Goals

1. **Side-effect-free debugger MMIO reads (`Device::Peek` / `AddressSpace::PeekPhys`)**: Prevent `Mmu::DebugRead` (GDB memory inspection) from popping `Uart16550` RX FIFO bytes, clearing `thre_ip_`, or claiming `Plic` IRQs.
2. **Guard unimplemented ISA extensions at `Machine::Create`**: Preserve `IsaConfig::Parse` and `FdtBuilder` forward-compatibility (existing unit tests parse `V`/`Zbb`), while exposing `IsaConfig::ImplementedMask()` / `UnimplementedMask()` and rejecting unimplemented extensions in `Machine::Create`.
3. **Fix CSR spec bugs (`minstret` + PMP `L` lock)**:
   - Writing `minstret` adjusts `mcycle_offset_` by `old_instret - new_instret` so `mcycle`/`cycle` remain continuous.
   - Writing `pmpcfg0`/`pmpcfg2` preserves locked (`L=1`, bit 7) bytes; writing `pmpaddr[r]` is ignored when region `r` is locked OR region `r+1` is locked with `A == TOR` (`(cfg & 0x98) == 0x88`, RISC-V Priv Spec §3.7.1).
4. **Prevent Release-mode `temp_overflow` UB & `arm64_backend.cpp` `FENCE` switch drift**:
   - Add `IrBuilder::TempCount()` and truncate TBs in `Translator::TranslateBlock` before approaching `kInvalidTemp` (`kTempFlushThreshold = 60000`).
   - Guard `IrInterpreter::Execute` on `block.temp_overflow` instead of relying on `#ifndef NDEBUG` asserts.
   - Add explicit `case IrOp::FENCE:` to `AnalyzeArm64Folding` in `src/jit/arm64/arm64_backend.cpp`.
5. **Fix `VirtioBlk` SMP ring atomics, `FillRngSeed`, and `GdbStub` RSP edge cases**:
   - Use `std::atomic_ref<uint16_t>` with `acquire` on `avail->idx` and `release` on `used->idx` in `VirtioBlk::ProcessQueue` (with aligned check + unaligned fallback) and document the strict lock hierarchy (`VirtioBlk::mu_` -> `Plic::mu_` / `Hart::smc_mu`).
   - Upgrade `FillRngSeed` in `src/loader/fdt_builder.cpp` on non-Apple/BSD platforms to read from `getrandom()` (Linux) / `/dev/urandom` (exception-free) before falling back to PRNG.
   - Fix `GdbStub::HandleXferFeatures` so binary escaping never exceeds `min(length, 4091)` payload bytes (`PacketSize=4096`), and make `GdbStub::HandleWriteAllRegs` roll back prior registers on mid-loop failure.
   - Fix `RspParser::Feed` to emit `BAD_CHECKSUM` and discard remainder until frame end / `$` cleanly when a packet exceeds `kMaxPacketBytes`.
6. **Build, aliasing, and test guardrails**:
   - Add `-fno-strict-aliasing` to `prism_runtime` and `prism_devices` (where `std::atomic_ref` accesses byte-backed guest DRAM buffers).
   - Add `asan-ubsan` and `tsan` configure/build/test presets to `CMakePresets.json`.
   - Switch `prism_unit_tests` and `prism_diff_tests` in `CMakeLists.txt` to `gtest_discover_tests` for per-test CTest visibility and parallel execution.

## Non-Goals & Anti-Goals

- **Non-Goal**: Structural refactors belonging to Tracks 2–5 (`IrOp` table, `CsrDescriptor` overhaul, `Machine` decomposition, `TbCache`/`Arm64Backend` split).
- **Anti-Goal**: Breaking existing `IsaConfig::Parse("rv64gcv_zbb")` or `FdtBuilder` unit tests; introducing C++ exceptions in `src/`; introducing any performance regression on `xv6` or Linux hot paths.

## Approaches Considered

- **Approach A (Chosen): Targeted fixes + minimal API additions (`Device::Peek`, `IsaConfig::ImplementedMask`)** — Fixes every confirmed bug cleanly without destabilizing interfaces that Tracks 2–5 will reshape, preserving 100% compatibility with existing unit/system suites.
- **Approach B (Rejected): Reject `V`/`Zbb` inside `IsaConfig::Parse` and bundle `CsrDescriptor`/`Machine` refactors here** — Breaks existing parser/FDT unit tests and bloats Track 1 into a risky multi-subsystem rewrite before sanitizer guardrails exist.

## Constraints

- Zero C++ exceptions in `src/` (only `main.cpp` CLI11 may use them).
- Zero compiler warnings under `-Wall -Wextra -Wpedantic` (C++20).
- `clang-format` clean.
- Full verification gate before completion: `prism_unit_tests`, `prism_diff_tests`, `riscv-tests` (427/427), `xv6 --smp 3` (`test_xv6_smp.py`), and Linux boot (`test_linux_boot.py`), plus sanitizer smoke run.
