#pragma once

// =============================================================================
// tests/common/rv64_asm.hpp — Unified RV64GC/B/Zicond/CMO Test Assembler
// =============================================================================
//
// Single shared instruction-encoding header for unit and differential tests.
//
// Exports everything in `namespace prism::test_asm`:
//   1. All 209 generated typed 32-bit RV64 encoders (via `tests/rv64_asm_gen.hpp`,
//      generated at build time from `src/frontend/rv64_isa.def`).
//   2. 8 low-level raw bit-field format encoders (`EncodeR`, `EncodeR4`, `EncodeI`,
//      `EncodeS`, `EncodeB`, `EncodeU`, `EncodeJ`, `EncodeAmo`) for negative,
//      reserved, and arbitrary funct3/funct7 decoder sweeps.
//   3. 13 canonical 16-bit RVC encoders (`EncodeCNop` .. `EncodeCJalr`).
//   4. Convenience aliases (`Nop()`, `FenceRwRw()`).
//
// Generated typed encoder parameter conventions (matching RISC-V assembly):
//   - `R` (binary):    `Op(rd, rs1, rs2)`               — e.g. `Add(3, 1, 2)`
//   - `R` (unary):     `Op(rd, rs1)`                    — e.g. `Clz(3, 1)`, `FmvXW(3, 1)`
//   - `I` (standard):  `Op(rd, rs1, imm12)`             — e.g. `Addi(1, 0, -4)`, `Ld(3, 2, 16)`
//   - `I` (CBO):       `Op(rs1)`                        — e.g. `CboZero(10)` (`rd` & `imm12` fixed)
//   - `I_SHAMT6`:      `Op(rd, rs1, shamt)`             — 6-bit shift (`Slli`, `Rori`, `Bseti`)
//   - `I_SHAMT5`:      `Op(rd, rs1, shamt)`             — 5-bit shift (`Slliw`, `Roriw`, ...)
//   - `S`:             `Op(rs2, rs1, imm12)`            — matches `sd rs2, imm(rs1)`
//   - `B`:             `Op(rs1, rs2, offset)`           — matches `beq rs1, rs2, offset`
//   - `U`:             `Op(rd, imm20)`                  — unshifted 20-bit upper immediate
//   - `J`:             `Op(rd, offset)`                 — signed 21-bit PC-relative offset
//   - `AMO` (`lr.*`):  `Op(rd, rs1, aq=false, rl=false)`
//   - `AMO` (others):  `Op(rd, rs1, rs2, aq=false, rl=false)`
//   - `CSR`:           `Op(rd, csr, rs1_or_zimm)`       — matches `csrrw rd, csr, rs1/zimm`
//   - `FENCE`:         `Fence(pred=0xF, succ=0xF, fm=0)`
//   - `RS1_RS2`:       `SfenceVma(rs1=0, rs2=0)`
//   - `R_RM` (binary): `Op(rd, rs1, rs2, rm=7)`         — default `rm = 7` (DYN)
//   - `R_RM` (unary):  `Op(rd, rs1, rm=7)`              — e.g. `FsqrtS(3, 5, 0)`
//   - `R4`:            `Op(rd, rs1, rs2, rs3, rm=7)`    — e.g. `FmaddS(3, 5, 6, 7, 4)`
//   - `NONE`:          `Op()`                           — e.g. `Ecall()`, `Ebreak()`, `FenceI()`
//
// Signed-immediate UBSan invariant:
//   All signed `int32_t` immediates and branch/jump offsets are cast to
//   `uint32_t` prior to masking and shifting so negative values never trigger
//   signed-shift undefined behavior under UBSan.
// =============================================================================

#include <cstdint>

#include "core/types.hpp"

namespace prism::test_asm::detail {

// Static bit-packing primitives consumed by the generated typed encoders in
// `tests/rv64_asm_gen.hpp`. Every signed immediate/offset is cast to `uint32_t`
// prior to masking and shifting to stay UBSan-clean on negative values.

constexpr uint32_t PackR(uint32_t match, RegIdx rd, RegIdx rs1, RegIdx rs2) noexcept {
  return match | ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

constexpr uint32_t PackRUnary(uint32_t match, RegIdx rd, RegIdx rs1) noexcept {
  return match | ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) |
         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

constexpr uint32_t PackI(uint32_t match, RegIdx rd, RegIdx rs1, int32_t imm12) noexcept {
  return match | ((static_cast<uint32_t>(imm12) & 0xFFFU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

constexpr uint32_t PackRs1Only(uint32_t match, RegIdx rs1) noexcept {
  return match | ((static_cast<uint32_t>(rs1) & 0x1FU) << 15);
}

constexpr uint32_t PackIShamt6(uint32_t match, RegIdx rd, RegIdx rs1, uint32_t shamt) noexcept {
  return match | ((shamt & 0x3FU) << 20) | ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) |
         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

constexpr uint32_t PackIShamt5(uint32_t match, RegIdx rd, RegIdx rs1, uint32_t shamt) noexcept {
  return match | ((shamt & 0x1FU) << 20) | ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) |
         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

constexpr uint32_t PackS(uint32_t match, RegIdx rs2, RegIdx rs1, int32_t imm12) noexcept {
  const uint32_t uimm = static_cast<uint32_t>(imm12);
  return match | (((uimm >> 5) & 0x7FU) << 25) | ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((uimm & 0x1FU) << 7);
}

constexpr uint32_t PackB(uint32_t match, RegIdx rs1, RegIdx rs2, int32_t offset) noexcept {
  const uint32_t uimm = static_cast<uint32_t>(offset);
  return match | (((uimm >> 12) & 0x1U) << 31) | (((uimm >> 5) & 0x3FU) << 25) |
         ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | (((uimm >> 1) & 0xFU) << 8) |
         (((uimm >> 11) & 0x1U) << 7);
}

constexpr uint32_t PackU(uint32_t match, RegIdx rd, uint32_t imm20) noexcept {
  return match | ((imm20 & 0xFFFFFU) << 12) | ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

constexpr uint32_t PackJ(uint32_t match, RegIdx rd, int32_t offset) noexcept {
  const uint32_t uimm = static_cast<uint32_t>(offset);
  return match | (((uimm >> 20) & 0x1U) << 31) | (((uimm >> 1) & 0x3FFU) << 21) |
         (((uimm >> 11) & 0x1U) << 20) | (((uimm >> 12) & 0xFFU) << 12) |
         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

constexpr uint32_t PackLr(uint32_t match, RegIdx rd, RegIdx rs1, bool aq, bool rl) noexcept {
  return match | ((aq ? 1U : 0U) << 26) | ((rl ? 1U : 0U) << 25) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

constexpr uint32_t PackAmo(uint32_t match, RegIdx rd, RegIdx rs1, RegIdx rs2, bool aq,
                           bool rl) noexcept {
  return match | ((aq ? 1U : 0U) << 26) | ((rl ? 1U : 0U) << 25) |
         ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

constexpr uint32_t PackCsr(uint32_t match, RegIdx rd, uint16_t csr, RegIdx rs1_or_zimm) noexcept {
  return match | ((static_cast<uint32_t>(csr) & 0xFFFU) << 20) |
         ((static_cast<uint32_t>(rs1_or_zimm) & 0x1FU) << 15) |
         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

constexpr uint32_t PackFence(uint32_t match, uint32_t pred, uint32_t succ, uint32_t fm) noexcept {
  return match | ((fm & 0xFU) << 28) | ((pred & 0xFU) << 24) | ((succ & 0xFU) << 20);
}

constexpr uint32_t PackRs1Rs2(uint32_t match, RegIdx rs1, RegIdx rs2) noexcept {
  return match | ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15);
}

constexpr uint32_t PackRRm(uint32_t match, RegIdx rd, RegIdx rs1, RegIdx rs2,
                           uint32_t rm) noexcept {
  return match | ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((rm & 0x7U) << 12) |
         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

constexpr uint32_t PackRRmUnary(uint32_t match, RegIdx rd, RegIdx rs1, uint32_t rm) noexcept {
  return match | ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((rm & 0x7U) << 12) |
         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

constexpr uint32_t PackR4(uint32_t match, RegIdx rd, RegIdx rs1, RegIdx rs2, RegIdx rs3,
                          uint32_t rm) noexcept {
  return match | ((static_cast<uint32_t>(rs3) & 0x1FU) << 27) |
         ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((rm & 0x7U) << 12) |
         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);
}

}  // namespace prism::test_asm::detail

#include "tests/rv64_asm_gen.hpp"

namespace prism::test_asm {

// -----------------------------------------------------------------------------
// Low-Level Raw 32-Bit Format Encoders
// -----------------------------------------------------------------------------
// Retained alongside the typed encoders above for tests that construct illegal,
// reserved, or table-swept encodings with arbitrary `funct3`/`funct7`/`opcode`.

constexpr uint32_t EncodeR(uint32_t funct7, RegIdx rs2, RegIdx rs1, uint32_t funct3, RegIdx rd,
                           uint32_t opcode) noexcept {
  return ((funct7 & 0x7FU) << 25) | ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((funct3 & 0x7U) << 12) |
         ((static_cast<uint32_t>(rd) & 0x1FU) << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeR4(RegIdx rs3, uint32_t fmt, RegIdx rs2, RegIdx rs1, uint32_t rm,
                            RegIdx rd, uint32_t opcode) noexcept {
  return ((static_cast<uint32_t>(rs3) & 0x1FU) << 27) | ((fmt & 0x3U) << 25) |
         ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((rm & 0x7U) << 12) |
         ((static_cast<uint32_t>(rd) & 0x1FU) << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeI(int32_t imm12, RegIdx rs1, uint32_t funct3, RegIdx rd,
                           uint32_t opcode) noexcept {
  return ((static_cast<uint32_t>(imm12) & 0xFFFU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((funct3 & 0x7U) << 12) |
         ((static_cast<uint32_t>(rd) & 0x1FU) << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeS(int32_t imm12, RegIdx rs2, RegIdx rs1, uint32_t funct3,
                           uint32_t opcode) noexcept {
  const uint32_t u = static_cast<uint32_t>(imm12);
  return (((u >> 5) & 0x7FU) << 25) | ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((funct3 & 0x7U) << 12) |
         ((u & 0x1FU) << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeB(int32_t imm13, RegIdx rs2, RegIdx rs1, uint32_t funct3,
                           uint32_t opcode) noexcept {
  const uint32_t u = static_cast<uint32_t>(imm13);
  return (((u >> 12) & 0x1U) << 31) | (((u >> 5) & 0x3FU) << 25) |
         ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((funct3 & 0x7U) << 12) |
         (((u >> 1) & 0xFU) << 8) | (((u >> 11) & 0x1U) << 7) | (opcode & 0x7FU);
}

// `imm20` is an unshifted 20-bit upper immediate placed into bits [31:12].
constexpr uint32_t EncodeU(uint32_t imm20, RegIdx rd, uint32_t opcode) noexcept {
  return ((imm20 & 0xFFFFFU) << 12) | ((static_cast<uint32_t>(rd) & 0x1FU) << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeJ(int32_t imm21, RegIdx rd, uint32_t opcode) noexcept {
  const uint32_t u = static_cast<uint32_t>(imm21);
  return (((u >> 20) & 0x1U) << 31) | (((u >> 1) & 0x3FFU) << 21) | (((u >> 11) & 0x1U) << 20) |
         (((u >> 12) & 0xFFU) << 12) | ((static_cast<uint32_t>(rd) & 0x1FU) << 7) |
         (opcode & 0x7FU);
}

constexpr uint32_t EncodeAmo(uint32_t funct5, bool aq, bool rl, RegIdx rs2, RegIdx rs1,
                             uint32_t funct3, RegIdx rd) noexcept {
  return ((funct5 & 0x1FU) << 27) | ((aq ? 1U : 0U) << 26) | ((rl ? 1U : 0U) << 25) |
         ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |
         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((funct3 & 0x7U) << 12) |
         ((static_cast<uint32_t>(rd) & 0x1FU) << 7) | 0x2FU;
}

// -----------------------------------------------------------------------------
// Canonical 16-Bit RVC Encoders
// -----------------------------------------------------------------------------

constexpr uint16_t EncodeCNop() noexcept {
  return 0x0001U;
}

constexpr uint16_t EncodeCLi(RegIdx rd, int32_t imm6) noexcept {
  const uint32_t u = static_cast<uint32_t>(imm6);
  return static_cast<uint16_t>((0b010U << 13) | (((u >> 5) & 0x1U) << 12) |
                               ((static_cast<uint32_t>(rd) & 0x1FU) << 7) | ((u & 0x1FU) << 2) |
                               0b01U);
}

constexpr uint16_t EncodeCAddi(RegIdx rd, int32_t imm6) noexcept {
  const uint32_t u = static_cast<uint32_t>(imm6);
  return static_cast<uint16_t>((0b000U << 13) | (((u >> 5) & 0x1U) << 12) |
                               ((static_cast<uint32_t>(rd) & 0x1FU) << 7) | ((u & 0x1FU) << 2) |
                               0b01U);
}

constexpr uint16_t EncodeCAddi16sp(int32_t nzimm) noexcept {
  const uint32_t u = static_cast<uint32_t>(nzimm);
  return static_cast<uint16_t>((0b011U << 13) | (((u >> 9) & 0x1U) << 12) | (2U << 7) |
                               (((u >> 4) & 0x1U) << 6) | (((u >> 6) & 0x1U) << 5) |
                               (((u >> 7) & 0x3U) << 3) | (((u >> 5) & 0x1U) << 2) | 0b01U);
}

constexpr uint16_t EncodeCMv(RegIdx rd, RegIdx rs2) noexcept {
  return static_cast<uint16_t>((0b100U << 13) | (0U << 12) |
                               ((static_cast<uint32_t>(rd) & 0x1FU) << 7) |
                               ((static_cast<uint32_t>(rs2) & 0x1FU) << 2) | 0b10U);
}

constexpr uint16_t EncodeCAdd(RegIdx rd, RegIdx rs2) noexcept {
  return static_cast<uint16_t>((0b100U << 13) | (1U << 12) |
                               ((static_cast<uint32_t>(rd) & 0x1FU) << 7) |
                               ((static_cast<uint32_t>(rs2) & 0x1FU) << 2) | 0b10U);
}

// `rd` and `rs2` must be compressed registers (`x8`..`x15`).
constexpr uint16_t EncodeCSub(RegIdx rd, RegIdx rs2) noexcept {
  const uint32_t rdp = (static_cast<uint32_t>(rd) - 8U) & 0x7U;
  const uint32_t rs2p = (static_cast<uint32_t>(rs2) - 8U) & 0x7U;
  return static_cast<uint16_t>((0b100U << 13) | (0U << 12) | (0b11U << 10) | (rdp << 7) |
                               (0b00U << 5) | (rs2p << 2) | 0b01U);
}

constexpr uint16_t EncodeCLdsp(RegIdx rd, uint32_t uimm) noexcept {
  return static_cast<uint16_t>((0b011U << 13) | (((uimm >> 5) & 0x1U) << 12) |
                               ((static_cast<uint32_t>(rd) & 0x1FU) << 7) |
                               (((uimm >> 3) & 0x3U) << 5) | (((uimm >> 6) & 0x7U) << 2) | 0b10U);
}

constexpr uint16_t EncodeCSdsp(RegIdx rs2, uint32_t uimm) noexcept {
  return static_cast<uint16_t>((0b111U << 13) | (((uimm >> 3) & 0x7U) << 10) |
                               (((uimm >> 6) & 0x7U) << 7) |
                               ((static_cast<uint32_t>(rs2) & 0x1FU) << 2) | 0b10U);
}

// `rs1` must be a compressed register (`x8`..`x15`).
constexpr uint16_t EncodeCBnez(RegIdx rs1, int32_t offset) noexcept {
  const uint32_t u = static_cast<uint32_t>(offset);
  const uint32_t rs1p = (static_cast<uint32_t>(rs1) - 8U) & 0x7U;
  return static_cast<uint16_t>((0b111U << 13) | (((u >> 8) & 0x1U) << 12) |
                               (((u >> 3) & 0x3U) << 10) | (rs1p << 7) | (((u >> 6) & 0x3U) << 5) |
                               (((u >> 1) & 0x3U) << 3) | (((u >> 5) & 0x1U) << 2) | 0b01U);
}

constexpr uint16_t EncodeCJ(int32_t offset) noexcept {
  const uint32_t u = static_cast<uint32_t>(offset);
  return static_cast<uint16_t>(
      (0b101U << 13) | (((u >> 11) & 0x1U) << 12) | (((u >> 4) & 0x1U) << 11) |
      (((u >> 8) & 0x3U) << 9) | (((u >> 10) & 0x1U) << 8) | (((u >> 6) & 0x1U) << 7) |
      (((u >> 7) & 0x1U) << 6) | (((u >> 1) & 0x7U) << 3) | (((u >> 5) & 0x1U) << 2) | 0b01U);
}

constexpr uint16_t EncodeCJr(RegIdx rs1) noexcept {
  return static_cast<uint16_t>((0b100U << 13) | (0U << 12) |
                               ((static_cast<uint32_t>(rs1) & 0x1FU) << 7) | 0b10U);
}

constexpr uint16_t EncodeCJalr(RegIdx rs1) noexcept {
  return static_cast<uint16_t>((0b100U << 13) | (1U << 12) |
                               ((static_cast<uint32_t>(rs1) & 0x1FU) << 7) | 0b10U);
}

// -----------------------------------------------------------------------------
// Convenience Aliases
// -----------------------------------------------------------------------------

constexpr uint32_t Nop() noexcept {
  return Addi(0, 0, 0);
}

constexpr uint32_t FenceRwRw() noexcept {
  return Fence(0x3U, 0x3U, 0U);
}

}  // namespace prism::test_asm
