// =============================================================================
// tests/unit/test_translators.cpp — Per-Extension Translator Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "frontend/decode_table.hpp"
#include "frontend/decoded_inst.hpp"
#include "frontend/trans_context.hpp"
#include "ir/ir_block.hpp"
#include "ir/ir_builder.hpp"
#include "ir/ir_interpreter.hpp"
#include "ir/ir_op.hpp"
#include "ir/ir_optimizer.hpp"
#include "ir/ir_verifier.hpp"

namespace {

using prism::Addr;
using prism::AmoOp;
using prism::CpuState;
using prism::CsrOp;
using prism::DecodedInst;
using prism::ExceptionCode;
using prism::IrBlock;
using prism::IrBuilder;
using prism::IrInst;
using prism::IrOp;
using prism::IrRuntimeHooks;
using prism::IsaConfig;
using prism::IsaExt;
using prism::MemWidth;
using prism::RegIdx;
using prism::RuntimeHelperTable;
using prism::RvOpcode;
using prism::TransContext;
using prism::TransStatus;

// -----------------------------------------------------------------------------
// Compact RISC-V Instruction Encoders for End-to-End Decode -> Translate Tests
// -----------------------------------------------------------------------------

constexpr uint32_t EncodeR(uint32_t funct7, RegIdx rs2, RegIdx rs1, uint32_t funct3, RegIdx rd,
                           uint32_t opcode) {
  return ((funct7 & 0x7FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) | (uint32_t{rs1 & 0x1FU} << 15) |
         ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeI(int32_t imm12, RegIdx rs1, uint32_t funct3, RegIdx rd, uint32_t opcode) {
  return ((static_cast<uint32_t>(imm12) & 0xFFFU) << 20) | (uint32_t{rs1 & 0x1FU} << 15) |
         ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeS(int32_t imm12, RegIdx rs2, RegIdx rs1, uint32_t funct3,
                           uint32_t opcode) {
  const uint32_t u = static_cast<uint32_t>(imm12);
  return (((u >> 5) & 0x7FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
         (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | ((u & 0x1FU) << 7) |
         (opcode & 0x7FU);
}

constexpr uint32_t EncodeB(int32_t imm13, RegIdx rs2, RegIdx rs1, uint32_t funct3,
                           uint32_t opcode) {
  const uint32_t u = static_cast<uint32_t>(imm13);
  return (((u >> 12) & 1U) << 31) | (((u >> 5) & 0x3FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
         (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | (((u >> 1) & 0xFU) << 8) |
         (((u >> 11) & 1U) << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeU(uint32_t imm20, RegIdx rd, uint32_t opcode) {
  return ((imm20 & 0xFFFFFU) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeJ(int32_t imm21, RegIdx rd, uint32_t opcode) {
  const uint32_t u = static_cast<uint32_t>(imm21);
  return (((u >> 20) & 1U) << 31) | (((u >> 1) & 0x3FFU) << 21) | (((u >> 11) & 1U) << 20) |
         (((u >> 12) & 0xFFU) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeAmo(uint32_t funct5, bool aq, bool rl, RegIdx rs2, RegIdx rs1,
                             uint32_t funct3, RegIdx rd) {
  return ((funct5 & 0x1FU) << 27) | (uint32_t{aq ? 1U : 0U} << 26) |
         (uint32_t{rl ? 1U : 0U} << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
         (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) |
         0x2FU;
}

// -----------------------------------------------------------------------------
// Recording C-ABI Stubs for Helper-Based Instruction Tests
// -----------------------------------------------------------------------------

struct HelperCallLog {
  int load_slow_calls = 0;
  int store_slow_calls = 0;
  int csr_calls = 0;
  int amo_calls = 0;
  int lr_calls = 0;
  int sc_calls = 0;
  int trap_calls = 0;
  int mret_calls = 0;
  int sret_calls = 0;
  int sfence_calls = 0;
  int fence_i_calls = 0;
  int wfi_calls = 0;

  uint64_t last_a0 = 0;
  uint64_t last_a1 = 0;
  uint64_t last_a2 = 0;
  uint64_t last_a3 = 0;

  uint64_t return_val = 0;
  bool force_trap = false;
  uint64_t trap_cause = 0;
  uint64_t trap_tval = 0;
};

HelperCallLog* g_helper_log = nullptr;

extern "C" uint64_t StubLoadSlow(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (g_helper_log != nullptr) {
    ++g_helper_log->load_slow_calls;
    g_helper_log->last_a0 = a0;
    g_helper_log->last_a1 = a1;
    g_helper_log->last_a2 = a2;
    g_helper_log->last_a3 = a3;
    return g_helper_log->return_val;
  }
  return 0;
}

extern "C" uint64_t StubStoreSlow(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (g_helper_log != nullptr) {
    ++g_helper_log->store_slow_calls;
    g_helper_log->last_a0 = a0;
    g_helper_log->last_a1 = a1;
    g_helper_log->last_a2 = a2;
    g_helper_log->last_a3 = a3;
  }
  return 0;
}

extern "C" uint64_t StubCsr(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (g_helper_log != nullptr) {
    ++g_helper_log->csr_calls;
    g_helper_log->last_a0 = a0;
    g_helper_log->last_a1 = a1;
    g_helper_log->last_a2 = a2;
    g_helper_log->last_a3 = a3;
    if (g_helper_log->force_trap && cpu != nullptr) {
      cpu->trap_pending = true;
      cpu->pending_trap = prism::TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, a3);
      cpu->pc = a2;
      cpu->instret += prism::UnpackCsrInsns(a0);
      return 0;
    }
    return g_helper_log->return_val;
  }
  return 0;
}

extern "C" uint64_t StubAmo(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (g_helper_log != nullptr) {
    ++g_helper_log->amo_calls;
    g_helper_log->last_a0 = a0;
    g_helper_log->last_a1 = a1;
    g_helper_log->last_a2 = a2;
    g_helper_log->last_a3 = a3;
    if (g_helper_log->force_trap && cpu != nullptr) {
      cpu->trap_pending = true;
      cpu->pending_trap = prism::TrapCause::Exception(ExceptionCode::STORE_AMO_PAGE_FAULT, a1);
      cpu->pc = a3;
      cpu->instret += prism::UnpackAmoInsns(a0);
      return 0;
    }
    return g_helper_log->return_val;
  }
  return 0;
}

extern "C" uint64_t StubLr(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (g_helper_log != nullptr) {
    ++g_helper_log->lr_calls;
    g_helper_log->last_a0 = a0;
    g_helper_log->last_a1 = a1;
    g_helper_log->last_a2 = a2;
    g_helper_log->last_a3 = a3;
    return g_helper_log->return_val;
  }
  return 0;
}

extern "C" uint64_t StubSc(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (g_helper_log != nullptr) {
    ++g_helper_log->sc_calls;
    g_helper_log->last_a0 = a0;
    g_helper_log->last_a1 = a1;
    g_helper_log->last_a2 = a2;
    g_helper_log->last_a3 = a3;
    return g_helper_log->return_val;
  }
  return 0;
}

extern "C" uint64_t StubTrap(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (g_helper_log != nullptr) {
    ++g_helper_log->trap_calls;
    g_helper_log->last_a0 = a0;
    g_helper_log->last_a1 = a1;
    g_helper_log->last_a2 = a2;
    g_helper_log->last_a3 = a3;
  }
  if (cpu != nullptr) {
    cpu->trap_pending = true;
    const uint64_t cause =
        (a0 == prism::kTrapCauseEcall) ? (8ULL + static_cast<uint64_t>(cpu->priv)) : a0;
    cpu->pending_trap = prism::TrapCause{false, cause, a1};
    cpu->pc = a2;
    cpu->instret += a3;
  }
  return 0;
}

extern "C" uint64_t StubMret(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (g_helper_log != nullptr) {
    ++g_helper_log->mret_calls;
    g_helper_log->last_a0 = a0;
    g_helper_log->last_a1 = a1;
    g_helper_log->last_a2 = a2;
    g_helper_log->last_a3 = a3;
    if (g_helper_log->force_trap && cpu != nullptr) {
      cpu->trap_pending = true;
      cpu->pending_trap = prism::TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, a2);
      cpu->pc = a0;
      cpu->instret += a1;
      return 0;
    }
    return g_helper_log->return_val;
  }
  return 0;
}

extern "C" uint64_t StubSret(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (g_helper_log != nullptr) {
    ++g_helper_log->sret_calls;
    g_helper_log->last_a0 = a0;
    g_helper_log->last_a1 = a1;
    g_helper_log->last_a2 = a2;
    g_helper_log->last_a3 = a3;
    if (g_helper_log->force_trap && cpu != nullptr) {
      cpu->trap_pending = true;
      cpu->pending_trap = prism::TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, a2);
      cpu->pc = a0;
      cpu->instret += a1;
      return 0;
    }
    return g_helper_log->return_val;
  }
  return 0;
}

extern "C" uint64_t StubSfenceVma(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (g_helper_log != nullptr) {
    ++g_helper_log->sfence_calls;
    g_helper_log->last_a0 = a0;
    g_helper_log->last_a1 = a1;
    g_helper_log->last_a2 = a2;
    g_helper_log->last_a3 = a3;
  }
  return 0;
}

extern "C" uint64_t StubFenceI(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (g_helper_log != nullptr) {
    ++g_helper_log->fence_i_calls;
    g_helper_log->last_a0 = a0;
    g_helper_log->last_a1 = a1;
    g_helper_log->last_a2 = a2;
    g_helper_log->last_a3 = a3;
  }
  return 0;
}

extern "C" uint64_t StubWfi(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (g_helper_log != nullptr) {
    ++g_helper_log->wfi_calls;
    g_helper_log->last_a0 = a0;
    g_helper_log->last_a1 = a1;
    g_helper_log->last_a2 = a2;
    g_helper_log->last_a3 = a3;
  }
  return 0;
}

RuntimeHelperTable MakeTestHelpers() {
  RuntimeHelperTable table{};
  table.load_slow = &StubLoadSlow;
  table.store_slow = &StubStoreSlow;
  table.csr = &StubCsr;
  table.amo = &StubAmo;
  table.lr = &StubLr;
  table.sc = &StubSc;
  table.trap = &StubTrap;
  table.mret = &StubMret;
  table.sret = &StubSret;
  table.sfence_vma = &StubSfenceVma;
  table.fence_i = &StubFenceI;
  table.wfi = &StubWfi;
  return table;
}

IsaConfig DefaultIsa() {
  return IsaConfig::Parse("rv64imac_zicsr_zifencei_zicntr_sstc").Value();
}

// Translates a single instruction into a verified `IrBlock` (appending a
// direct exit if the translator returned `TransStatus::Continue`), optionally
// runs `optimize_ir`, and executes it in `IrInterpreter`.
TransStatus TranslateAndRunSingle(uint32_t raw_bytes, Addr pc, uint16_t insns_so_far, CpuState& cpu,
                                  const RuntimeHelperTable& helpers, const IrRuntimeHooks& hooks,
                                  IrBlock* out_block = nullptr, const IsaConfig& isa = DefaultIsa(),
                                  bool run_optimizer = true) {
  const DecodedInst inst = prism::DecodeInstruction(raw_bytes, isa);
  IrBuilder builder(pc);
  builder.SetCurrentGuestPc(pc, insns_so_far);
  TransContext ctx{builder, helpers, pc, insns_so_far};

  const TransStatus status = prism::TranslateInstruction(ctx, inst);
  if (status == TransStatus::CONTINUE) {
    builder.EmitExitDirect(0, pc + inst.len, static_cast<uint16_t>(insns_so_far + 1));
  }

  IrBlock block = builder.TakeBlock();
  std::string err;
  EXPECT_TRUE(prism::VerifyIr(block, &err)) << err;
  if (run_optimizer) {
    prism::OptimizeIr(block);
    EXPECT_TRUE(prism::VerifyIr(block, &err)) << err;
  }
  if (out_block != nullptr) {
    *out_block = block;
  }

  prism::RunIrBlock(block, cpu, hooks);
  return status;
}

TEST(TranslatorExtTest, RuntimeHelperPackingRoundTrips) {
  // Mem arg packing (`width`, `insns_so_far`).
  {
    const uint64_t packed = prism::PackMemArg(MemWidth::I32, 42);
    EXPECT_EQ(prism::UnpackMemWidth(packed), MemWidth::I32);
    EXPECT_EQ(prism::UnpackMemInsns(packed), 42U);
  }

  // CSR arg packing (`op`, `addr`, `rd`, `rs1`, `insns_so_far`).
  {
    const uint64_t packed = prism::PackCsrArg(CsrOp::CLEAR, 0xC02U, 31, 17, 63);
    EXPECT_EQ(prism::UnpackCsrOp(packed), CsrOp::CLEAR);
    EXPECT_EQ(prism::UnpackCsrAddr(packed), 0xC02U);
    EXPECT_EQ(prism::UnpackCsrRd(packed), 31U);
    EXPECT_EQ(prism::UnpackCsrRs1(packed), 17U);
    EXPECT_EQ(prism::UnpackCsrInsns(packed), 63U);
  }

  // AMO arg packing (`op`, `width`, `aq`, `rl`, `insns_so_far`).
  {
    const uint64_t packed = prism::PackAmoArg(AmoOp::MAX_U, MemWidth::U64, true, false, 19);
    EXPECT_EQ(prism::UnpackAmoOp(packed), AmoOp::MAX_U);
    EXPECT_EQ(prism::UnpackAmoWidth(packed), MemWidth::U64);
    EXPECT_TRUE(prism::UnpackAmoAq(packed));
    EXPECT_FALSE(prism::UnpackAmoRl(packed));
    EXPECT_EQ(prism::UnpackAmoInsns(packed), 19U);
  }

  // SFENCE.VMA arg packing (`rs1`, `rs2`, `insns_so_far`, `raw`).
  {
    const uint32_t raw = 0x12B50073U;
    const uint64_t packed = prism::PackSfenceArg(10, 11, 5, raw);
    EXPECT_EQ(prism::UnpackSfenceRs1(packed), 10U);
    EXPECT_EQ(prism::UnpackSfenceRs2(packed), 11U);
    EXPECT_EQ(prism::UnpackSfenceInsns(packed), 5U);
    EXPECT_EQ(prism::UnpackSfenceRaw(packed), raw);
  }
}

TEST(TranslatorExtTest, Rv64iUpperJumpsAndBranches) {
  const RuntimeHelperTable helpers = MakeTestHelpers();
  const IrRuntimeHooks hooks{};

  // LUI x5, 0x80000 -> sign-extended 64-bit value.
  {
    CpuState cpu{};
    const TransStatus status =
        TranslateAndRunSingle(EncodeU(0x80000U, 5, 0x37U), 0x80000000ULL, 0, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::CONTINUE);
    EXPECT_EQ(cpu.gpr[5], 0xFFFFFFFF80000000ULL);
    EXPECT_EQ(cpu.pc, 0x80000004ULL);
    EXPECT_EQ(cpu.instret, 1ULL);
  }

  // AUIPC x6, 0x12345 at pc=0x80000100 and negative-imm wrap at kernel virtual PC.
  {
    CpuState cpu{};
    const TransStatus status =
        TranslateAndRunSingle(EncodeU(0x12345U, 6, 0x17U), 0x80000100ULL, 0, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::CONTINUE);
    EXPECT_EQ(cpu.gpr[6], 0x80000100ULL + 0x12345000ULL);

    CpuState hi_cpu{};
    TranslateAndRunSingle(EncodeU(0xFFFFFU, 6, 0x17U), 0xFFFFFFFF80000000ULL, 0, hi_cpu, helpers,
                          hooks);
    EXPECT_EQ(hi_cpu.gpr[6], 0xFFFFFFFF7FFFF000ULL);
  }

  // x0 target writes on LUI / AUIPC must be dropped cleanly.
  {
    CpuState cpu{};
    cpu.gpr[0] = 0x9999ULL;
    TranslateAndRunSingle(EncodeU(0x12345U, 0, 0x37U), 0x80000000ULL, 0, cpu, helpers, hooks);
    EXPECT_EQ(cpu.gpr[0], 0x9999ULL);
  }

  // JAL x1, +0x200 writes pc+4 to x1 and exits directly to pc+0x200.
  {
    CpuState cpu{};
    IrBlock block{};
    const TransStatus status = TranslateAndRunSingle(EncodeJ(0x200, 1, 0x6FU), 0x80001000ULL, 2,
                                                     cpu, helpers, hooks, &block);
    EXPECT_EQ(status, TransStatus::END_BLOCK);
    EXPECT_EQ(cpu.gpr[1], 0x80001004ULL);
    EXPECT_EQ(cpu.pc, 0x80001200ULL);
    EXPECT_EQ(cpu.instret, 3ULL);
    ASSERT_FALSE(block.insts.empty());
    EXPECT_EQ(block.insts.back().op, IrOp::EXIT_DIRECT);
    EXPECT_EQ(block.insts.back().subop, 0U);
  }

  // Compressed C.J -2 (0xBFFD) writes nothing to x0 and advances pc by -2.
  {
    CpuState cpu{};
    const TransStatus status =
        TranslateAndRunSingle(0xBFFDU, 0x80001008ULL, 0, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::END_BLOCK);
    EXPECT_EQ(cpu.pc, 0x80001006ULL);
    EXPECT_EQ(cpu.instret, 1ULL);
  }

  // JALR clears bit 0 of target AND handles rd == rs1!
  {
    CpuState cpu{};
    cpu.gpr[1] = 0x80002000ULL;
    const TransStatus status =
        TranslateAndRunSingle(EncodeI(5, 1, 0U, 1, 0x67U), 0x80001010ULL, 0, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::END_BLOCK);
    // Target = (0x80002000 + 5) & ~1 = 0x80002004; link = 0x80001014.
    EXPECT_EQ(cpu.pc, 0x80002004ULL);
    EXPECT_EQ(cpu.next_pc, 0x80002004ULL);
    EXPECT_EQ(cpu.gpr[1], 0x80001014ULL);
    EXPECT_EQ(cpu.instret, 1ULL);
  }

  // Compressed C.JALR x5 (0x9282, len=2) sets x1 = pc + 2 and clears LSB.
  {
    CpuState cpu{};
    cpu.gpr[5] = 0x80003003ULL;
    const TransStatus status =
        TranslateAndRunSingle(0x9282U, 0x80001020ULL, 1, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::END_BLOCK);
    EXPECT_EQ(cpu.pc, 0x80003002ULL);
    EXPECT_EQ(cpu.gpr[1], 0x80001022ULL);
    EXPECT_EQ(cpu.instret, 2ULL);
  }

  // Conditional branches: BEQ / BNE / BLT / BGE / BLTU / BGEU emit BranchCond + 2 ExitDirect
  // slots.
  struct BranchExpect {
    uint32_t funct3;
    uint64_t lhs;
    uint64_t rhs;
    bool expect_taken;
  };
  const std::array<BranchExpect, 10> cases = {{
      {0U, 42ULL, 42ULL, true},                      // BEQ taken
      {0U, 42ULL, 43ULL, false},                     // BEQ fallthrough
      {1U, 42ULL, 43ULL, true},                      // BNE taken
      {4U, static_cast<uint64_t>(-5), 3ULL, true},   // BLT (-5 < 3)
      {4U, 3ULL, static_cast<uint64_t>(-5), false},  // BLT (3 < -5 false)
      {5U, 3ULL, static_cast<uint64_t>(-5), true},   // BGE (3 >= -5)
      {6U, 3ULL, static_cast<uint64_t>(-5), true},   // BLTU (3 < 0xFF...FB)
      {6U, static_cast<uint64_t>(-5), 3ULL, false},  // BLTU (0xFF...FB < 3 false)
      {7U, static_cast<uint64_t>(-5), 3ULL, true},   // BGEU
      {7U, 3ULL, static_cast<uint64_t>(-5), false},  // BGEU
  }};
  for (const auto& bc : cases) {
    CpuState cpu{};
    cpu.gpr[10] = bc.lhs;
    cpu.gpr[11] = bc.rhs;
    IrBlock block{};
    const uint32_t word = EncodeB(0x40, 11, 10, bc.funct3, 0x63U);
    const TransStatus status =
        TranslateAndRunSingle(word, 0x80004000ULL, 0, cpu, helpers, hooks, &block, DefaultIsa(),
                              /*run_optimizer=*/false);
    EXPECT_EQ(status, TransStatus::END_BLOCK);

    bool has_branch = false;
    bool has_slot0 = false;
    bool has_slot1 = false;
    for (const IrInst& inst : block.insts) {
      if (inst.op == IrOp::BRANCH_COND) {
        has_branch = true;
      } else if (inst.op == IrOp::EXIT_DIRECT && inst.subop == 0U && inst.imm == 0x80004004ULL) {
        has_slot0 = true;
      } else if (inst.op == IrOp::EXIT_DIRECT && inst.subop == 1U && inst.imm == 0x80004040ULL) {
        has_slot1 = true;
      }
    }
    EXPECT_TRUE(has_branch);
    EXPECT_TRUE(has_slot0);
    EXPECT_TRUE(has_slot1);
    EXPECT_EQ(cpu.pc, bc.expect_taken ? 0x80004040ULL : 0x80004004ULL);
    EXPECT_EQ(cpu.instret, 1ULL);

    // Also verify optimized BranchCond block executes identically.
    CpuState opt_cpu{};
    opt_cpu.gpr[10] = bc.lhs;
    opt_cpu.gpr[11] = bc.rhs;
    TranslateAndRunSingle(word, 0x80004000ULL, 0, opt_cpu, helpers, hooks, nullptr, DefaultIsa(),
                          /*run_optimizer=*/true);
    EXPECT_EQ(opt_cpu.pc, bc.expect_taken ? 0x80004040ULL : 0x80004004ULL);
    EXPECT_EQ(opt_cpu.instret, 1ULL);
  }
}

TEST(TranslatorExtTest, Rv64iLoadsStoresAluWOpsAndFence) {
  const RuntimeHelperTable helpers = MakeTestHelpers();
  uint64_t mem_slot = 0;
  Addr last_load_addr = 0;
  Addr last_store_addr = 0;
  MemWidth last_store_width = MemWidth::U8;
  int load_count = 0;

  IrRuntimeHooks hooks{};
  hooks.guest_load = [&](CpuState&, Addr vaddr, MemWidth, Addr, uint16_t, uint64_t& out) -> bool {
    last_load_addr = vaddr;
    ++load_count;
    out = mem_slot;
    return true;
  };
  hooks.guest_store = [&](CpuState&, Addr vaddr, uint64_t val, MemWidth w, Addr, uint16_t) -> bool {
    last_store_addr = vaddr;
    last_store_width = w;
    mem_slot = val;
    return true;
  };

  // SB / SH / SW / SD stores.
  {
    struct StoreExpect {
      uint32_t funct3;
      MemWidth expected_width;
    };
    const std::array<StoreExpect, 4> store_cases = {{
        {0U, MemWidth::U8},
        {1U, MemWidth::U16},
        {2U, MemWidth::U32},
        {3U, MemWidth::U64},
    }};
    for (const auto& sc : store_cases) {
      CpuState cpu{};
      cpu.gpr[10] = 0x80010008ULL;
      cpu.gpr[11] = 0x8123456789ABCDEFULL;
      TranslateAndRunSingle(EncodeS(-8, 11, 10, sc.funct3, 0x23U), 0x80000000ULL, 0, cpu, helpers,
                            hooks);
      EXPECT_EQ(last_store_addr, 0x80010000ULL);
      EXPECT_EQ(last_store_width, sc.expected_width);
      EXPECT_EQ(mem_slot, 0x8123456789ABCDEFULL);
    }

    struct LoadExpect {
      uint32_t funct3;
      uint64_t expected;
    };
    const std::array<LoadExpect, 7> load_cases = {{
        {0U, 0xFFFFFFFFFFFFFFEFULL},  // LB
        {1U, 0xFFFFFFFFFFFFCDEFULL},  // LH
        {2U, 0xFFFFFFFF89ABCDEFULL},  // LW
        {3U, 0x8123456789ABCDEFULL},  // LD
        {4U, 0x00000000000000EFULL},  // LBU
        {5U, 0x000000000000CDEFULL},  // LHU
        {6U, 0x0000000089ABCDEFULL},  // LWU
    }};
    for (const auto& lc : load_cases) {
      CpuState load_cpu{};
      load_cpu.gpr[10] = 0x80010008ULL;
      TranslateAndRunSingle(EncodeI(-8, 10, lc.funct3, 12, 0x03U), 0x80000004ULL, 0, load_cpu,
                            helpers, hooks);
      EXPECT_EQ(last_load_addr, 0x80010000ULL);
      EXPECT_EQ(load_cpu.gpr[12], lc.expected);
    }

    // LD x0, 0(x10) MUST still execute GuestLoad (for faults/MMIO), without writing x0.
    const int before = load_count;
    CpuState x0_cpu{};
    x0_cpu.gpr[10] = 0x80010000ULL;
    TranslateAndRunSingle(EncodeI(0, 10, 3U, 0, 0x03U), 0x80000008ULL, 0, x0_cpu, helpers, hooks);
    EXPECT_EQ(load_count, before + 1);
    EXPECT_EQ(x0_cpu.gpr[0], 0ULL);
  }

  // W-ops: SLLW / SRLW / SRAW (5-bit shift mask & sign-extension 32->64), ADDW / SUBW / ADDIW.
  {
    CpuState cpu{};
    cpu.gpr[5] = 0xDEADBEEF80000002ULL;
    cpu.gpr[6] = 33ULL;            // Masked to 1!
    TranslateAndRunSingle(EncodeR(0x00U, 6, 5, 1U, 7, 0x3BU), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // sllw x7, x5, x6
    EXPECT_EQ(cpu.gpr[7], 0x0000000000000004ULL);

    cpu.gpr[5] = 0xFFFFFFFF80000002ULL;
    cpu.gpr[6] = 33ULL;            // Masked to 1!
    TranslateAndRunSingle(EncodeR(0x00U, 6, 5, 5U, 7, 0x3BU), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // srlw x7, x5, x6
    EXPECT_EQ(cpu.gpr[7], 0x0000000040000001ULL);

    TranslateAndRunSingle(EncodeR(0x20U, 6, 5, 5U, 7, 0x3BU), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // sraw x7, x5, x6
    EXPECT_EQ(cpu.gpr[7], 0xFFFFFFFFC0000001ULL);

    cpu.gpr[5] = 0x000000007FFFFFFFULL;
    TranslateAndRunSingle(EncodeI(1, 5, 0U, 7, 0x1BU), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // addiw x7, x5, 1
    EXPECT_EQ(cpu.gpr[7], 0xFFFFFFFF80000000ULL);
  }

  // SLTI / SLTIU / 64-bit ALU & shift ops / FENCE (NOP).
  {
    CpuState cpu{};
    cpu.gpr[5] = 5ULL;
    TranslateAndRunSingle(EncodeI(-1, 5, 3U, 7, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // sltiu x7, x5, -1 (5 < 0xFFF...F => 1)
    EXPECT_EQ(cpu.gpr[7], 1ULL);

    cpu.gpr[5] = static_cast<uint64_t>(-5);
    TranslateAndRunSingle(EncodeI(-1, 5, 2U, 7, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // slti x7, x5, -1 (-5 < -1 => 1)
    EXPECT_EQ(cpu.gpr[7], 1ULL);

    cpu.gpr[5] = 0xFF00ULL;
    TranslateAndRunSingle(EncodeI(0x0FF, 5, 4U, 7, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // xori
    EXPECT_EQ(cpu.gpr[7], 0xFFFFULL);
    TranslateAndRunSingle(EncodeI(0x00F, 7, 6U, 8, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // ori
    EXPECT_EQ(cpu.gpr[8], 0xFFFFULL);
    TranslateAndRunSingle(EncodeI(0x0F0, 8, 7U, 9, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // andi
    EXPECT_EQ(cpu.gpr[9], 0x00F0ULL);

    // 64-bit shifts (SLLI/SRLI/SRAI) and W immediate shifts (SLLIW/SRLIW/SRAIW).
    cpu.gpr[5] = 1ULL;
    TranslateAndRunSingle(EncodeI(63, 5, 1U, 7, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // slli x7, x5, 63
    EXPECT_EQ(cpu.gpr[7], 0x8000000000000000ULL);
    TranslateAndRunSingle(EncodeI(static_cast<int32_t>(0x400U | 60U), 7, 5U, 8, 0x13U),
                          0x80000000ULL, 0, cpu, helpers, hooks);  // srai x8, x7, 60
    EXPECT_EQ(cpu.gpr[8], 0xFFFFFFFFFFFFFFF8ULL);
    TranslateAndRunSingle(EncodeI(60, 7, 5U, 9, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // srli x9, x7, 60
    EXPECT_EQ(cpu.gpr[9], 8ULL);

    cpu.gpr[5] = 0x0000000040000000ULL;
    TranslateAndRunSingle(EncodeI(1, 5, 1U, 7, 0x1BU), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // slliw
    EXPECT_EQ(cpu.gpr[7], 0xFFFFFFFF80000000ULL);
    TranslateAndRunSingle(EncodeI(static_cast<int32_t>(0x400U | 1U), 7, 5U, 8, 0x1BU),
                          0x80000000ULL, 0, cpu, helpers, hooks);  // sraiw
    EXPECT_EQ(cpu.gpr[8], 0xFFFFFFFFC0000000ULL);
    TranslateAndRunSingle(EncodeI(1, 7, 5U, 9, 0x1BU), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // srliw
    EXPECT_EQ(cpu.gpr[9], 0x0000000040000000ULL);

    // 64-bit register ALU (ADD, SUB, SLL, SLT, SLTU, XOR, SRL, SRA, OR, AND) + ADDW/SUBW.
    cpu.gpr[5] = 10ULL;
    cpu.gpr[6] = 20ULL;
    TranslateAndRunSingle(EncodeR(0x00U, 6, 5, 0U, 7, 0x33U), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // add
    EXPECT_EQ(cpu.gpr[7], 30ULL);
    TranslateAndRunSingle(EncodeR(0x20U, 6, 5, 0U, 7, 0x33U), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // sub (10 - 20 = -10)
    EXPECT_EQ(cpu.gpr[7], static_cast<uint64_t>(-10));
    TranslateAndRunSingle(EncodeR(0x00U, 6, 7, 2U, 8, 0x33U), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // slt (-10 < 20)
    EXPECT_EQ(cpu.gpr[8], 1ULL);
    TranslateAndRunSingle(EncodeR(0x00U, 6, 7, 3U, 9, 0x33U), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // sltu (-10 < 20 == false)
    EXPECT_EQ(cpu.gpr[9], 0ULL);

    cpu.gpr[5] = 0x000000007FFFFFFFULL;
    cpu.gpr[6] = 1ULL;
    TranslateAndRunSingle(EncodeR(0x00U, 6, 5, 0U, 7, 0x3BU), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // addw
    EXPECT_EQ(cpu.gpr[7], 0xFFFFFFFF80000000ULL);
    TranslateAndRunSingle(EncodeR(0x20U, 6, 7, 0U, 8, 0x3BU), 0x80000000ULL, 0, cpu, helpers,
                          hooks);  // subw
    EXPECT_EQ(cpu.gpr[8], 0x000000007FFFFFFFULL);

    const TransStatus fence_status =
        TranslateAndRunSingle(0x0FF0000FU, 0x80000004ULL, 0, cpu, helpers, hooks);
    EXPECT_EQ(fence_status, TransStatus::CONTINUE);
    EXPECT_EQ(cpu.pc, 0x80000008ULL);
  }

  // Multi-instruction sequential TB combining compressed RVC + RV64I + branch.
  {
    const IsaConfig isa = DefaultIsa();
    IrBuilder tb(0x80000000ULL);
    TransContext ctx{tb, helpers, 0x80000000ULL, 0};
    // 0x80000000 (len=2): c.li x10, 15 (0x453D: rd=10, imm=15)
    EXPECT_EQ(prism::TranslateInstruction(ctx, prism::DecodeInstruction(0x453DU, isa)),
              TransStatus::CONTINUE);
    ctx.pc += 2;
    ctx.insns_so_far += 1;
    // 0x80000002 (len=4): addiw x11, x10, -5
    EXPECT_EQ(prism::TranslateInstruction(
                  ctx, prism::DecodeInstruction(EncodeI(-5, 10, 0U, 11, 0x1BU), isa)),
              TransStatus::CONTINUE);
    ctx.pc += 4;
    ctx.insns_so_far += 1;
    // 0x80000006 (len=4): beq x11, x10, +16 (not taken since 10 != 15)
    EXPECT_EQ(prism::TranslateInstruction(
                  ctx, prism::DecodeInstruction(EncodeB(16, 10, 11, 0U, 0x63U), isa)),
              TransStatus::END_BLOCK);

    IrBlock block = tb.TakeBlock();
    std::string err;
    ASSERT_TRUE(prism::VerifyIr(block, &err)) << err;
    prism::OptimizeIr(block);
    ASSERT_TRUE(prism::VerifyIr(block, &err)) << err;

    CpuState cpu{};
    prism::RunIrBlock(block, cpu, hooks);
    EXPECT_EQ(cpu.gpr[10], 15ULL);
    EXPECT_EQ(cpu.gpr[11], 10ULL);
    EXPECT_EQ(cpu.pc, 0x8000000AULL);
    EXPECT_EQ(cpu.instret, 3ULL);
  }
}

TEST(TranslatorExtTest, Rv64mEdgeCasesReviewFocus4) {
  const RuntimeHelperTable helpers = MakeTestHelpers();
  const IrRuntimeHooks hooks{};

  auto run_m = [&](uint32_t funct3, uint32_t opcode, uint64_t rs1_val, uint64_t rs2_val) {
    CpuState cpu{};
    cpu.gpr[10] = rs1_val;
    cpu.gpr[11] = rs2_val;
    const uint32_t word = EncodeR(0x01U, 11, 10, funct3, 12, opcode);
    const TransStatus status = TranslateAndRunSingle(word, 0x80000000ULL, 0, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::CONTINUE);
    return cpu.gpr[12];
  };

  constexpr uint64_t kI64Min = static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
  constexpr uint64_t kAllOnes = ~uint64_t{0};

  // DIV / DIVU / REM / REMU edge cases: INT64_MIN / -1 and division by 0.
  EXPECT_EQ(run_m(4U, 0x33U, kI64Min, kAllOnes), kI64Min);
  EXPECT_EQ(run_m(6U, 0x33U, kI64Min, kAllOnes), 0ULL);
  EXPECT_EQ(run_m(4U, 0x33U, 12345ULL, 0ULL), kAllOnes);
  EXPECT_EQ(run_m(5U, 0x33U, 12345ULL, 0ULL), kAllOnes);
  EXPECT_EQ(run_m(6U, 0x33U, 12345ULL, 0ULL), 12345ULL);
  EXPECT_EQ(run_m(7U, 0x33U, 12345ULL, 0ULL), 12345ULL);
  EXPECT_EQ(run_m(4U, 0x33U, static_cast<uint64_t>(-100), 7ULL), static_cast<uint64_t>(-14));
  EXPECT_EQ(run_m(6U, 0x33U, static_cast<uint64_t>(-100), 7ULL), static_cast<uint64_t>(-2));

  // DIVW / DIVUW / REMW / REMUW / MULW edge cases: INT32_MIN / -1, x / 0, sign-extension.
  EXPECT_EQ(run_m(4U, 0x3BU, 0x1234567880000000ULL, 0xCAFEBABEFFFFFFFFULL), 0xFFFFFFFF80000000ULL);
  EXPECT_EQ(run_m(6U, 0x3BU, 0x1234567880000000ULL, 0xCAFEBABEFFFFFFFFULL), 0ULL);
  EXPECT_EQ(run_m(4U, 0x3BU, 99ULL, 0ULL), kAllOnes);
  EXPECT_EQ(run_m(5U, 0x3BU, 99ULL, 0ULL), kAllOnes);
  EXPECT_EQ(run_m(6U, 0x3BU, 0x0000000080000007ULL, 0ULL), 0xFFFFFFFF80000007ULL);
  EXPECT_EQ(run_m(7U, 0x3BU, 0x0000000080000007ULL, 0ULL), 0xFFFFFFFF80000007ULL);
  EXPECT_EQ(run_m(0U, 0x3BU, 0x0000000040000000ULL, 2ULL), 0xFFFFFFFF80000000ULL);

  // MUL / MULH / MULHSU / MULHU high-64-bit signed, mixed, and unsigned products.
  EXPECT_EQ(run_m(0U, 0x33U, 0x100000000ULL, 0x100000000ULL), 0ULL);
  EXPECT_EQ(run_m(1U, 0x33U, kI64Min, kI64Min), 0x4000000000000000ULL);
  EXPECT_EQ(run_m(1U, 0x33U, kAllOnes, 2ULL), kAllOnes);
  EXPECT_EQ(run_m(2U, 0x33U, kI64Min, kI64Min), 0xC000000000000000ULL);
  EXPECT_EQ(run_m(2U, 0x33U, kAllOnes, kAllOnes), kAllOnes);
  EXPECT_EQ(run_m(3U, 0x33U, kAllOnes, kAllOnes), ~uint64_t{1});
}

TEST(TranslatorExtTest, Rv64aAtomicsEmitHelpersAndPreserveAqRl) {
  HelperCallLog log{};
  g_helper_log = &log;
  const RuntimeHelperTable helpers = MakeTestHelpers();
  const IrRuntimeHooks hooks{};

  // LR.D.aq x10, (x11)
  {
    log = HelperCallLog{};
    log.return_val = 0x1122334455667788ULL;
    CpuState cpu{};
    cpu.gpr[11] = 0x80005000ULL;
    const TransStatus status = TranslateAndRunSingle(EncodeAmo(0x02U, true, false, 0, 11, 3U, 10),
                                                     0x80000100ULL, 3, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::CONTINUE);
    EXPECT_EQ(log.lr_calls, 1);
    EXPECT_EQ(prism::UnpackAmoOp(log.last_a0), AmoOp::LR);
    EXPECT_EQ(prism::UnpackAmoWidth(log.last_a0), MemWidth::U64);
    EXPECT_TRUE(prism::UnpackAmoAq(log.last_a0));
    EXPECT_FALSE(prism::UnpackAmoRl(log.last_a0));
    EXPECT_EQ(prism::UnpackAmoInsns(log.last_a0), 3U);
    EXPECT_EQ(log.last_a1, 0x80005000ULL);
    EXPECT_EQ(log.last_a2, 0x80000100ULL);
    EXPECT_EQ(cpu.gpr[10], 0x1122334455667788ULL);
  }

  // SC.D x10, x12, (x11)
  {
    log = HelperCallLog{};
    log.return_val = 0ULL;
    CpuState cpu{};
    cpu.gpr[11] = 0x80005000ULL;
    cpu.gpr[12] = 0xAABBCCDDEEFF0011ULL;
    cpu.gpr[10] = 99ULL;
    const TransStatus status = TranslateAndRunSingle(EncodeAmo(0x03U, false, false, 12, 11, 3U, 10),
                                                     0x80000104ULL, 4, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::CONTINUE);
    EXPECT_EQ(log.sc_calls, 1);
    EXPECT_EQ(prism::UnpackAmoOp(log.last_a0), AmoOp::SC);
    EXPECT_EQ(prism::UnpackAmoWidth(log.last_a0), MemWidth::U64);
    EXPECT_EQ(log.last_a1, 0x80005000ULL);
    EXPECT_EQ(log.last_a2, 0xAABBCCDDEEFF0011ULL);
    EXPECT_EQ(log.last_a3, 0x80000104ULL);
    EXPECT_EQ(cpu.gpr[10], 0ULL);
  }

  // AMOSWAP.W.rl x10, x12, (x11)
  {
    log = HelperCallLog{};
    log.return_val = 0xFFFFFFFF80000001ULL;
    CpuState cpu{};
    cpu.gpr[11] = 0x80005004ULL;
    cpu.gpr[12] = 0x5555ULL;
    const TransStatus status = TranslateAndRunSingle(EncodeAmo(0x01U, false, true, 12, 11, 2U, 10),
                                                     0x80000108ULL, 2, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::CONTINUE);
    EXPECT_EQ(log.amo_calls, 1);
    EXPECT_EQ(prism::UnpackAmoOp(log.last_a0), AmoOp::SWAP);
    EXPECT_EQ(prism::UnpackAmoWidth(log.last_a0), MemWidth::I32);
    EXPECT_FALSE(prism::UnpackAmoAq(log.last_a0));
    EXPECT_TRUE(prism::UnpackAmoRl(log.last_a0));
    EXPECT_EQ(prism::UnpackAmoInsns(log.last_a0), 2U);
    EXPECT_EQ(log.last_a1, 0x80005004ULL);
    EXPECT_EQ(log.last_a2, 0x5555ULL);
    EXPECT_EQ(log.last_a3, 0x80000108ULL);
    EXPECT_EQ(cpu.gpr[10], 0xFFFFFFFF80000001ULL);
  }

  // Exhaustively verify all 22 RV64A opcodes emit the exact AmoOp + MemWidth + aq/rl.
  {
    struct AmoExpect {
      uint32_t funct5;
      uint32_t funct3;
      AmoOp op;
      MemWidth width;
      RegIdx rs2;
    };
    const std::array<AmoExpect, 22> all_rva = {{
        {0x02U, 2U, AmoOp::LR, MemWidth::I32, 0},     {0x02U, 3U, AmoOp::LR, MemWidth::U64, 0},
        {0x03U, 2U, AmoOp::SC, MemWidth::I32, 12},    {0x03U, 3U, AmoOp::SC, MemWidth::U64, 12},
        {0x01U, 2U, AmoOp::SWAP, MemWidth::I32, 12},  {0x01U, 3U, AmoOp::SWAP, MemWidth::U64, 12},
        {0x00U, 2U, AmoOp::ADD, MemWidth::I32, 12},   {0x00U, 3U, AmoOp::ADD, MemWidth::U64, 12},
        {0x04U, 2U, AmoOp::XOR, MemWidth::I32, 12},   {0x04U, 3U, AmoOp::XOR, MemWidth::U64, 12},
        {0x0CU, 2U, AmoOp::AND, MemWidth::I32, 12},   {0x0CU, 3U, AmoOp::AND, MemWidth::U64, 12},
        {0x08U, 2U, AmoOp::OR, MemWidth::I32, 12},    {0x08U, 3U, AmoOp::OR, MemWidth::U64, 12},
        {0x10U, 2U, AmoOp::MIN, MemWidth::I32, 12},   {0x10U, 3U, AmoOp::MIN, MemWidth::U64, 12},
        {0x14U, 2U, AmoOp::MAX, MemWidth::I32, 12},   {0x14U, 3U, AmoOp::MAX, MemWidth::U64, 12},
        {0x18U, 2U, AmoOp::MIN_U, MemWidth::I32, 12}, {0x18U, 3U, AmoOp::MIN_U, MemWidth::U64, 12},
        {0x1CU, 2U, AmoOp::MAX_U, MemWidth::I32, 12}, {0x1CU, 3U, AmoOp::MAX_U, MemWidth::U64, 12},
    }};
    for (const auto& ac : all_rva) {
      log = HelperCallLog{};
      log.return_val = 0x77ULL;
      CpuState cpu{};
      cpu.gpr[11] = 0x80005000ULL;
      cpu.gpr[12] = 0x33ULL;
      // Use rd == x0 on half of them to verify CallHelper still executes when rd == 0.
      const RegIdx rd = (ac.funct3 == 2U) ? 0 : 10;
      const uint32_t word = EncodeAmo(ac.funct5, true, true, ac.rs2, 11, ac.funct3, rd);
      EXPECT_EQ(TranslateAndRunSingle(word, 0x80000100ULL, 1, cpu, helpers, hooks),
                TransStatus::CONTINUE);
      EXPECT_EQ(prism::UnpackAmoOp(log.last_a0), ac.op);
      EXPECT_EQ(prism::UnpackAmoWidth(log.last_a0), ac.width);
      EXPECT_TRUE(prism::UnpackAmoAq(log.last_a0));
      EXPECT_TRUE(prism::UnpackAmoRl(log.last_a0));
      EXPECT_EQ(cpu.gpr[rd], (rd == 0) ? 0ULL : 0x77ULL);
    }
  }

  // AMO with rd == x0 still invokes helper, and trapping AMO aborts before writing rd.
  {
    log = HelperCallLog{};
    log.force_trap = true;
    CpuState cpu{};
    cpu.gpr[10] = 0x1234ULL;
    cpu.gpr[11] = 0xBAD00000ULL;
    cpu.gpr[12] = 7ULL;
    TranslateAndRunSingle(EncodeAmo(0x00U, false, false, 12, 11, 3U, 10), 0x80000200ULL, 5, cpu,
                          helpers, hooks);
    EXPECT_TRUE(cpu.trap_pending);
    EXPECT_EQ(cpu.gpr[10], 0x1234ULL);
    EXPECT_EQ(cpu.pc, 0x80000200ULL);
    EXPECT_EQ(cpu.instret, 5ULL);
  }

  g_helper_log = nullptr;
}

TEST(TranslatorExtTest, ZicsrInstructionsAndSideEffectPacking) {
  HelperCallLog log{};
  g_helper_log = &log;
  const RuntimeHelperTable helpers = MakeTestHelpers();
  const IrRuntimeHooks hooks{};

  // CSRRW x0, mscratch (0x340), x5 -> rd == 0 packed for read-suppression, ends TB via
  // ExitIndirect.
  {
    log = HelperCallLog{};
    log.return_val = 0xDEADBEEFULL;
    CpuState cpu{};
    cpu.gpr[5] = 0x4242ULL;
    IrBlock block{};
    const uint32_t word = EncodeI(0x340, 5, 1U, 0, 0x73U);
    const TransStatus status =
        TranslateAndRunSingle(word, 0x80000000ULL, 1, cpu, helpers, hooks, &block);
    EXPECT_EQ(status, TransStatus::END_BLOCK);
    ASSERT_FALSE(block.insts.empty());
    EXPECT_EQ(block.insts.back().op, IrOp::EXIT_INDIRECT);
    EXPECT_EQ(log.csr_calls, 1);
    EXPECT_EQ(prism::UnpackCsrOp(log.last_a0), CsrOp::WRITE);
    EXPECT_EQ(prism::UnpackCsrAddr(log.last_a0), 0x340U);
    EXPECT_EQ(prism::UnpackCsrRd(log.last_a0), 0U);
    EXPECT_EQ(prism::UnpackCsrRs1(log.last_a0), 5U);
    EXPECT_EQ(prism::UnpackCsrInsns(log.last_a0), 1U);
    EXPECT_EQ(log.last_a1, 0x4242ULL);
    EXPECT_EQ(log.last_a2, 0x80000000ULL);
    EXPECT_EQ(log.last_a3, word);
    EXPECT_EQ(cpu.gpr[0], 0ULL);
    EXPECT_EQ(cpu.pc, 0x80000004ULL);
    EXPECT_EQ(cpu.next_pc, 0x80000004ULL);
    EXPECT_EQ(cpu.instret, 2ULL);
  }

  // CSRRS x10, cycle (0xC00), x0 -> rs1 == 0 packed for write-suppression, continues TB.
  {
    log = HelperCallLog{};
    log.return_val = 0x123456ULL;
    CpuState cpu{};
    const uint32_t word = EncodeI(0xC00, 0, 2U, 10, 0x73U);
    const TransStatus status = TranslateAndRunSingle(word, 0x80000010ULL, 0, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::CONTINUE);
    EXPECT_EQ(log.csr_calls, 1);
    EXPECT_EQ(prism::UnpackCsrOp(log.last_a0), CsrOp::SET);
    EXPECT_EQ(prism::UnpackCsrAddr(log.last_a0), 0xC00U);
    EXPECT_EQ(prism::UnpackCsrRd(log.last_a0), 10U);
    EXPECT_EQ(prism::UnpackCsrRs1(log.last_a0), 0U);
    EXPECT_EQ(log.last_a1, 0ULL);
    EXPECT_EQ(cpu.gpr[10], 0x123456ULL);
  }

  // CSRRSI x10, mstatus (0x300), zimm=17 -> passes immediate 17 (NOT gpr[17]), ends via
  // ExitIndirect.
  {
    log = HelperCallLog{};
    log.return_val = 0xAAULL;
    CpuState cpu{};
    cpu.gpr[17] = 0x999999ULL;
    IrBlock block{};
    const uint32_t word = EncodeI(0x300, 17, 6U, 10, 0x73U);
    const TransStatus status =
        TranslateAndRunSingle(word, 0x80000020ULL, 0, cpu, helpers, hooks, &block);
    EXPECT_EQ(status, TransStatus::END_BLOCK);
    ASSERT_FALSE(block.insts.empty());
    EXPECT_EQ(block.insts.back().op, IrOp::EXIT_INDIRECT);
    EXPECT_EQ(prism::UnpackCsrOp(log.last_a0), CsrOp::SET);
    EXPECT_EQ(prism::UnpackCsrRs1(log.last_a0), 17U);
    EXPECT_EQ(log.last_a1, 17ULL);
    EXPECT_EQ(cpu.gpr[10], 0xAAULL);
    EXPECT_EQ(cpu.pc, 0x80000024ULL);
  }

  // CSRRCI x10, mstatus (0x300), zimm=0 -> pure read (zimm == 0), continues TB.
  {
    log = HelperCallLog{};
    log.return_val = 0xBBULL;
    CpuState cpu{};
    const uint32_t word = EncodeI(0x300, 0, 7U, 10, 0x73U);
    const TransStatus status = TranslateAndRunSingle(word, 0x80000030ULL, 0, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::CONTINUE);
    EXPECT_EQ(prism::UnpackCsrOp(log.last_a0), CsrOp::CLEAR);
    EXPECT_EQ(prism::UnpackCsrRs1(log.last_a0), 0U);
    EXPECT_EQ(log.last_a1, 0ULL);
    EXPECT_EQ(cpu.gpr[10], 0xBBULL);
  }

  // CSRRWI x5, mscratch (0x340), zimm=0 -> CsrOp::Write still performs write and ends via
  // ExitIndirect.
  {
    log = HelperCallLog{};
    log.return_val = 0xCCULL;
    CpuState cpu{};
    IrBlock block{};
    const uint32_t word = EncodeI(0x340, 0, 5U, 5, 0x73U);
    const TransStatus status =
        TranslateAndRunSingle(word, 0x80000040ULL, 0, cpu, helpers, hooks, &block);
    EXPECT_EQ(status, TransStatus::END_BLOCK);
    ASSERT_FALSE(block.insts.empty());
    EXPECT_EQ(block.insts.back().op, IrOp::EXIT_INDIRECT);
    EXPECT_EQ(prism::UnpackCsrOp(log.last_a0), CsrOp::WRITE);
    EXPECT_EQ(prism::UnpackCsrRs1(log.last_a0), 0U);
    EXPECT_EQ(log.last_a1, 0ULL);
    EXPECT_EQ(cpu.gpr[5], 0xCCULL);
    EXPECT_EQ(cpu.pc, 0x80000044ULL);
  }

  g_helper_log = nullptr;
}

TEST(TranslatorExtTest, PrivilegedAndIllegalInstructions) {
  HelperCallLog log{};
  g_helper_log = &log;
  const RuntimeHelperTable helpers = MakeTestHelpers();
  const IrRuntimeHooks hooks{};

  // ECALL passes kTrapCauseEcall sentinel and tval=0, ends TB cleanly.
  {
    log = HelperCallLog{};
    CpuState cpu{};
    cpu.priv = prism::PrivMode::SUPERVISOR;
    const TransStatus status =
        TranslateAndRunSingle(0x00000073U, 0x80001000ULL, 2, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::END_BLOCK);
    EXPECT_EQ(log.trap_calls, 1);
    EXPECT_EQ(log.last_a0, prism::kTrapCauseEcall);
    EXPECT_EQ(log.last_a1, 0ULL);
    EXPECT_EQ(log.last_a2, 0x80001000ULL);
    EXPECT_EQ(log.last_a3, 2ULL);
    EXPECT_TRUE(cpu.trap_pending);
    EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::ENVIRONMENT_CALL_FROM_S));
    EXPECT_EQ(cpu.instret, 2ULL);
  }

  // Compressed C.EBREAK (0x9002) passes Breakpoint and ends TB.
  {
    log = HelperCallLog{};
    CpuState cpu{};
    const TransStatus status =
        TranslateAndRunSingle(0x9002U, 0x80001010ULL, 1, cpu, helpers, hooks);
    EXPECT_EQ(status, TransStatus::END_BLOCK);
    EXPECT_EQ(log.trap_calls, 1);
    EXPECT_EQ(log.last_a0, static_cast<uint64_t>(ExceptionCode::BREAKPOINT));
    EXPECT_EQ(log.last_a1, 0x80001010ULL);
    EXPECT_TRUE(cpu.trap_pending);
    EXPECT_EQ(cpu.instret, 1ULL);
  }

  // MRET / SRET emit CallHelper + ExitIndirect to returned address.
  {
    log = HelperCallLog{};
    log.return_val = 0x80002000ULL;
    CpuState cpu{};
    const TransStatus mret_status =
        TranslateAndRunSingle(0x30200073U, 0x80001020ULL, 3, cpu, helpers, hooks);
    EXPECT_EQ(mret_status, TransStatus::END_BLOCK);
    EXPECT_EQ(log.mret_calls, 1);
    EXPECT_EQ(cpu.pc, 0x80002000ULL);
    EXPECT_EQ(cpu.next_pc, 0x80002000ULL);
    EXPECT_EQ(cpu.instret, 4ULL);

    log = HelperCallLog{};
    log.return_val = 0x80003000ULL;
    CpuState cpu2{};
    const TransStatus sret_status =
        TranslateAndRunSingle(0x10200073U, 0x80001024ULL, 1, cpu2, helpers, hooks);
    EXPECT_EQ(sret_status, TransStatus::END_BLOCK);
    EXPECT_EQ(log.sret_calls, 1);
    EXPECT_EQ(cpu2.pc, 0x80003000ULL);
    EXPECT_EQ(cpu2.instret, 2ULL);

    // Trapping MRET aborts before ExitIndirect, preserving faulting pc & prior instret.
    log = HelperCallLog{};
    log.force_trap = true;
    log.return_val = 0xBAD00000ULL;
    CpuState cpu_trap{};
    cpu_trap.pc = 0x1111ULL;
    TranslateAndRunSingle(0x30200073U, 0x80001028ULL, 4, cpu_trap, helpers, hooks);
    EXPECT_TRUE(cpu_trap.trap_pending);
    EXPECT_EQ(cpu_trap.pc, 0x80001028ULL);
    EXPECT_EQ(cpu_trap.instret, 4ULL);
    EXPECT_EQ(cpu_trap.pending_trap.tval, 0x30200073U);
  }

  // SFENCE.VMA, FENCE.I, WFI all emit CallHelper + unchainable ExitIndirect + EndBlock.
  {
    log = HelperCallLog{};
    CpuState cpu{};
    cpu.gpr[10] = 0x123000ULL;
    cpu.gpr[11] = 7ULL;
    IrBlock sfence_block{};
    const uint32_t sfence_word = EncodeR(0x09U, 11, 10, 0U, 0, 0x73U);
    EXPECT_EQ(
        TranslateAndRunSingle(sfence_word, 0x80001030ULL, 0, cpu, helpers, hooks, &sfence_block),
        TransStatus::END_BLOCK);
    ASSERT_FALSE(sfence_block.insts.empty());
    EXPECT_EQ(sfence_block.insts.back().op, IrOp::EXIT_INDIRECT);
    EXPECT_EQ(log.sfence_calls, 1);
    EXPECT_EQ(log.last_a0, 0x123000ULL);
    EXPECT_EQ(prism::UnpackSfenceRs1(log.last_a1), 10U);
    EXPECT_EQ(prism::UnpackSfenceRs2(log.last_a1), 11U);
    EXPECT_EQ(prism::UnpackSfenceRaw(log.last_a1), sfence_word);
    EXPECT_EQ(log.last_a2, 7ULL);
    EXPECT_EQ(log.last_a3, 0x80001030ULL);
    EXPECT_EQ(cpu.pc, 0x80001034ULL);
    EXPECT_EQ(cpu.next_pc, 0x80001034ULL);
    EXPECT_EQ(cpu.instret, 1ULL);

    log = HelperCallLog{};
    CpuState cpu_fi{};
    IrBlock fi_block{};
    EXPECT_EQ(
        TranslateAndRunSingle(0x0000100FU, 0x80001040ULL, 2, cpu_fi, helpers, hooks, &fi_block),
        TransStatus::END_BLOCK);
    ASSERT_FALSE(fi_block.insts.empty());
    EXPECT_EQ(fi_block.insts.back().op, IrOp::EXIT_INDIRECT);
    EXPECT_EQ(log.fence_i_calls, 1);
    EXPECT_EQ(cpu_fi.pc, 0x80001044ULL);
    EXPECT_EQ(cpu_fi.next_pc, 0x80001044ULL);
    EXPECT_EQ(cpu_fi.instret, 3ULL);

    log = HelperCallLog{};
    CpuState cpu_wfi{};
    IrBlock wfi_block{};
    EXPECT_EQ(
        TranslateAndRunSingle(0x10500073U, 0x80001050ULL, 1, cpu_wfi, helpers, hooks, &wfi_block),
        TransStatus::END_BLOCK);
    ASSERT_FALSE(wfi_block.insts.empty());
    EXPECT_EQ(wfi_block.insts.back().op, IrOp::EXIT_INDIRECT);
    EXPECT_EQ(log.wfi_calls, 1);
    EXPECT_EQ(cpu_wfi.pc, 0x80001054ULL);
    EXPECT_EQ(cpu_wfi.next_pc, 0x80001054ULL);
    EXPECT_EQ(cpu_wfi.instret, 2ULL);
  }

  // Illegal / disabled-extension instruction routes to helpers.trap with IllegalInstruction +
  // raw.
  {
    log = HelperCallLog{};
    CpuState cpu{};
    IsaConfig only_i = IsaConfig::Parse("rv64i").Value();
    const uint32_t mul_word = EncodeR(0x01U, 11, 10, 0U, 12, 0x33U);
    const TransStatus status =
        TranslateAndRunSingle(mul_word, 0x80001060ULL, 4, cpu, helpers, hooks, nullptr, only_i);
    EXPECT_EQ(status, TransStatus::END_BLOCK);
    EXPECT_EQ(log.trap_calls, 1);
    EXPECT_EQ(log.last_a0, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION));
    EXPECT_EQ(log.last_a1, mul_word);
    EXPECT_EQ(log.last_a2, 0x80001060ULL);
    EXPECT_EQ(log.last_a3, 4ULL);
    EXPECT_TRUE(cpu.trap_pending);
    EXPECT_EQ(cpu.pending_trap.tval, mul_word);
    EXPECT_EQ(cpu.instret, 4ULL);

    // 16-bit illegal instruction preserves exact 16-bit raw encoding in tval.
    log = HelperCallLog{};
    CpuState cpu16{};
    TranslateAndRunSingle(0xCAFE0000U, 0x80001064ULL, 1, cpu16, helpers, hooks);
    EXPECT_TRUE(cpu16.trap_pending);
    EXPECT_EQ(cpu16.pending_trap.tval, 0x0000U);
    EXPECT_EQ(cpu16.instret, 1ULL);
  }

  g_helper_log = nullptr;
}

TEST(TranslatorExtTest, Rv64fdNativeLoadStoreFmvFsgnjUnboxAndFsLifecycle) {
  const IsaConfig gc_isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();

  auto translate_run = [&](uint32_t word, CpuState& cpu, uint8_t fs_state, bool frm_invalid,
                           const IrRuntimeHooks& hooks, IrBlock* out_block = nullptr) {
    const DecodedInst inst = prism::DecodeInstruction(word, gc_isa);
    IrBuilder b(0x8000'1000ULL);
    TransContext ctx{b, helpers, 0x8000'1000ULL, 0, fs_state, frm_invalid};
    const TransStatus st = prism::TranslateInstruction(ctx, inst);
    if (st == TransStatus::CONTINUE) {
      b.EmitExitDirect(0, 0x8000'1000ULL + inst.len, 1);
    }
    IrBlock blk = b.TakeBlock();
    std::string err;
    EXPECT_TRUE(prism::VerifyIr(blk, &err)) << err;
    prism::RunIrBlock(blk, cpu, hooks);
    if (out_block != nullptr) {
      *out_block = std::move(blk);
    }
    return st;
  };

  // 1. `FS == Off` traps `IllegalInstruction` on ALL FP ops (including `FLW`, `FSW`, `FMV.X.W`).
  {
    CpuState cpu{};
    const uint32_t flw_word = EncodeI(0, 10, 2U, 0, 0x07U);
    EXPECT_EQ(translate_run(flw_word, cpu, /*fs_state=*/0U, false, IrRuntimeHooks{}),
              TransStatus::END_BLOCK);
    EXPECT_TRUE(cpu.trap_pending);
    EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION));
    EXPECT_EQ(cpu.pending_trap.tval, flw_word);
  }

  // 2. Static reserved `rm = 5` and dynamic `rm = 7` with `frm_invalid == true` trap.
  {
    CpuState cpu{};
    const uint32_t fadd_rm5 = EncodeR(0x00U, 2, 1, 5U, 0, 0x53U);
    EXPECT_EQ(translate_run(fadd_rm5, cpu, /*fs_state=*/2U, false, IrRuntimeHooks{}),
              TransStatus::END_BLOCK);
    EXPECT_TRUE(cpu.trap_pending);
    EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION));

    CpuState cpu2{};
    const uint32_t fadd_dyn = EncodeR(0x00U, 2, 1, 7U, 0, 0x53U);
    EXPECT_EQ(
        translate_run(fadd_dyn, cpu2, /*fs_state=*/2U, /*frm_invalid=*/true, IrRuntimeHooks{}),
        TransStatus::END_BLOCK);
    EXPECT_TRUE(cpu2.trap_pending);
    EXPECT_EQ(cpu2.pending_trap.code, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION));
  }

  // 3. Under `fs_state == 2 (Dirty)`: `FLW` NaN-boxes, `FSW`/`FMV.X.W` pass raw low 32 bits
  //    without NaN-box check, `FSGNJ*.S` unboxes unboxed inputs to `0x7FC00000`, all with zero
  //    `CALL_HELPER` ops!
  {
    uint32_t stored_word = 0;
    IrRuntimeHooks mem_hooks{};
    mem_hooks.guest_load = [](CpuState&, Addr, MemWidth, Addr, uint16_t, uint64_t& out) -> bool {
      out = 0x3F80'0000ULL;
      return true;
    };
    mem_hooks.guest_store = [&](CpuState&, Addr, uint64_t val, MemWidth, Addr, uint16_t) -> bool {
      stored_word = static_cast<uint32_t>(val);
      return true;
    };

    CpuState cpu{};
    IrBlock flw_blk{};
    // `flw f0, 0(x10)` -> writes NaN-boxed `0xFFFFFFFF3F800000` into `f0`.
    EXPECT_EQ(translate_run(EncodeI(0, 10, 2U, 0, 0x07U), cpu, 2U, false, mem_hooks, &flw_blk),
              TransStatus::CONTINUE);
    EXPECT_EQ(cpu.fpr[0], 0xFFFF'FFFF'3F80'0000ULL);
    for (const auto& inst : flw_blk.insts) {
      EXPECT_NE(inst.op, IrOp::CALL_HELPER);
    }

    // Unboxed `f1 = 0x12345678_80001234`: `FSW` stores raw `0x80001234`, `FMV.X.W` sign-extends
    // raw `0xFFFFFFFF_80001234`, while `FSGNJ.S f2, f1, f1` unboxes `f1` -> canonical qNaN
    // `0xFFFFFFFF_7FC00000`!
    cpu.fpr[1] = 0x1234'5678'8000'1234ULL;
    EXPECT_EQ(translate_run(EncodeS(0, 1, 10, 2U, 0x27U), cpu, 2U, false, mem_hooks),
              TransStatus::CONTINUE);
    EXPECT_EQ(stored_word, 0x8000'1234U);

    EXPECT_EQ(translate_run(EncodeR(0x70U, 0, 1, 0U, 11, 0x53U), cpu, 2U, false, mem_hooks),
              TransStatus::CONTINUE);
    EXPECT_EQ(cpu.gpr[11], 0xFFFF'FFFF'8000'1234ULL);

    IrBlock fsgnj_blk{};
    EXPECT_EQ(
        translate_run(EncodeR(0x10U, 1, 1, 0U, 2, 0x53U), cpu, 2U, false, mem_hooks, &fsgnj_blk),
        TransStatus::CONTINUE);
    EXPECT_EQ(cpu.fpr[2], 0xFFFF'FFFF'7FC0'0000ULL);
    for (const auto& inst : fsgnj_blk.insts) {
      EXPECT_NE(inst.op, IrOp::CALL_HELPER);
    }
  }

  // 4. Under `fs_state == 1 (Clean)`: a faulting `FLW` must NOT mark `mstatus.FS` Dirty,
  //    whereas a succeeding `FLW` marks `mstatus.FS = Dirty` and ends the TB cleanly.
  {
    prism::CsrBank csrs(gc_isa);
    CpuState cpu{};
    cpu.priv = prism::PrivMode::MACHINE;
    bool ctx_changed = false;
    ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusFsClean, ctx_changed));
    prism::RuntimeEnv env{};
    env.csrs = &csrs;
    cpu.machine_ptr = &env;

    // Faulting `FLW` and `FLD` (no guest_load hook -> raises `LOAD_ACCESS_FAULT`):
    // `FS` must stay `Clean` for both single- and double-precision faulting loads.
    EXPECT_EQ(translate_run(EncodeI(0, 10, 2U, 0, 0x07U), cpu, 1U, false, IrRuntimeHooks{}),
              TransStatus::END_BLOCK);
    EXPECT_TRUE(cpu.trap_pending);
    EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_ACCESS_FAULT));
    EXPECT_EQ(csrs.FsState(), 1U);

    cpu.trap_pending = false;
    cpu.pending_trap = {};
    EXPECT_EQ(translate_run(EncodeI(0, 10, 3U, 0, 0x07U), cpu, 1U, false, IrRuntimeHooks{}),
              TransStatus::END_BLOCK);
    EXPECT_TRUE(cpu.trap_pending);
    EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_ACCESS_FAULT));
    EXPECT_EQ(csrs.FsState(), 1U);

    // Succeeding `FLW`: transitions `FS -> Dirty` (`FsState() == 2`).
    cpu.trap_pending = false;
    cpu.pending_trap = {};
    IrRuntimeHooks ok_load{};
    ok_load.guest_load = [](CpuState&, Addr, MemWidth, Addr, uint16_t, uint64_t& out) -> bool {
      out = 0x4040'0000ULL;
      return true;
    };
    EXPECT_EQ(translate_run(EncodeI(0, 10, 2U, 0, 0x07U), cpu, 1U, false, ok_load),
              TransStatus::END_BLOCK);
    EXPECT_FALSE(cpu.trap_pending);
    EXPECT_EQ(cpu.fpr[0], 0xFFFF'FFFF'4040'0000ULL);
    EXPECT_EQ(csrs.FsState(), 2U);
  }
}

TEST(TranslatorExtTest, FpCommonElidesZeroImmAddrAndRdZeroWritesAndTagsPreservesGpr) {
  const IsaConfig gc_isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();

  auto translate_raw = [&](uint32_t word, uint8_t fs_state = 2U) {
    const DecodedInst inst = prism::DecodeInstruction(word, gc_isa);
    IrBuilder b(0x8000'1000ULL);
    TransContext ctx{b, helpers, 0x8000'1000ULL, 0, fs_state, false};
    const TransStatus st = prism::TranslateInstruction(ctx, inst);
    if (st == TransStatus::CONTINUE) {
      b.EmitExitDirect(0, 0x8000'1000ULL + inst.len, 1);
    }
    IrBlock blk = b.TakeBlock();
    std::string err;
    EXPECT_TRUE(prism::VerifyIr(blk, &err)) << err;
    return blk;
  };

  auto count_op = [](const IrBlock& blk, IrOp op) {
    size_t n = 0;
    for (const auto& inst : blk.insts) {
      if (inst.op == op) {
        ++n;
      }
    }
    return n;
  };

  // 1. `imm == 0` FP loads & stores elide `ADD(base, 0)`.
  EXPECT_EQ(count_op(translate_raw(EncodeI(0, 10, 2U, 1, 0x07U)), IrOp::ADD),
            0U);  // flw f1, 0(x10)
  EXPECT_EQ(count_op(translate_raw(EncodeI(0, 10, 3U, 1, 0x07U)), IrOp::ADD),
            0U);  // fld f1, 0(x10)
  EXPECT_EQ(count_op(translate_raw(EncodeS(0, 1, 10, 2U, 0x27U)), IrOp::ADD),
            0U);  // fsw f1, 0(x10)
  EXPECT_EQ(count_op(translate_raw(EncodeS(0, 1, 10, 3U, 0x27U)), IrOp::ADD),
            0U);  // fsd f1, 0(x10)

  // Non-zero `imm` still emits `ADD`.
  EXPECT_EQ(count_op(translate_raw(EncodeI(8, 10, 2U, 1, 0x07U)), IrOp::ADD), 1U);
  EXPECT_EQ(count_op(translate_raw(EncodeI(8, 10, 3U, 1, 0x07U)), IrOp::ADD), 1U);

  // 2. `rd == 0` on `FMV.X.W` / `FMV.X.D` emits zero `WRITE_GPR` and zero `READ_FPR`.
  const IrBlock fmvxw_x0 = translate_raw(EncodeR(0x70U, 0, 1, 0U, 0, 0x53U));
  EXPECT_EQ(count_op(fmvxw_x0, IrOp::WRITE_GPR), 0U);
  EXPECT_EQ(count_op(fmvxw_x0, IrOp::READ_FPR), 0U);

  const IrBlock fmvxd_x0 = translate_raw(EncodeR(0x71U, 0, 1, 0U, 0, 0x53U));
  EXPECT_EQ(count_op(fmvxd_x0, IrOp::WRITE_GPR), 0U);
  EXPECT_EQ(count_op(fmvxd_x0, IrOp::READ_FPR), 0U);

  // 3. `rd == 0` on `FEQ.S` and `FCVT.W.S` still calls the helper (for `fflags`)
  //    tagged `PRESERVES_GPR`, but elides `WRITE_GPR(x0, ...)`.
  const IrBlock feqs_x0 = translate_raw(EncodeR(0x50U, 2, 1, 2U, 0, 0x53U));
  EXPECT_EQ(count_op(feqs_x0, IrOp::CALL_HELPER), 1U);
  EXPECT_EQ(count_op(feqs_x0, IrOp::WRITE_GPR), 0U);

  const IrBlock fcvtws_x0 = translate_raw(EncodeR(0x60U, 0, 1, 0U, 0, 0x53U));
  EXPECT_EQ(count_op(fcvtws_x0, IrOp::CALL_HELPER), 1U);
  EXPECT_EQ(count_op(fcvtws_x0, IrOp::WRITE_GPR), 0U);

  // 4. All SoftFloat helper calls and `fp_mark_dirty` carry `CallHelperEffect::PRESERVES_GPR`.
  for (const IrBlock& blk : {
           feqs_x0,
           fcvtws_x0,
           translate_raw(EncodeR(0x00U, 2, 1, 0U, 3, 0x53U)),       // fadd.s
           translate_raw(EncodeR(0x01U, 2, 1, 0U, 3, 0x53U)),       // fadd.d
           translate_raw(EncodeI(0, 10, 2U, 1, 0x07U), /*fs=*/1U),  // flw (fp_mark_dirty)
       }) {
    size_t helper_count = 0;
    for (const auto& inst : blk.insts) {
      if (inst.op == IrOp::CALL_HELPER) {
        ++helper_count;
        EXPECT_EQ(static_cast<prism::CallHelperEffect>(inst.subop),
                  prism::CallHelperEffect::PRESERVES_GPR);
      }
    }
    EXPECT_EQ(helper_count, 1U);
  }
}

TEST(TranslatorExtTest, Rv64BitmanipAll43InstructionsAndRdZeroElision) {
  const IsaConfig b_isa = IsaConfig::Parse("rv64gc_zba_zbb_zbc_zbs_zicntr_sstc").Value();
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();

  auto exec_one = [&](uint32_t word, uint64_t v1, uint64_t v2) -> uint64_t {
    const DecodedInst decoded = prism::DecodeInstruction(word, b_isa);
    EXPECT_NE(decoded.op, prism::RvOpcode::ILLEGAL);
    EXPECT_EQ(decoded.group, prism::InstGroup::RVB);

    prism::IrBuilder ir(0x8000'0000ULL);
    prism::TransContext ctx{ir, helpers, 0x8000'0000ULL, 0U};
    EXPECT_EQ(prism::TranslateInstruction(ctx, decoded), prism::TransStatus::CONTINUE);
    ir.EmitExitDirect(0, 0x8000'0004ULL, 1);

    IrBlock blk = ir.TakeBlock();
    std::string err;
    EXPECT_TRUE(prism::VerifyIr(blk, &err)) << err;
    prism::OptimizeIr(blk);
    EXPECT_TRUE(prism::VerifyIr(blk, &err)) << err;

    prism::CpuState cpu{};
    cpu.gpr[1] = v1;
    cpu.gpr[2] = v2;
    prism::RunIrBlock(blk, cpu, prism::IrRuntimeHooks{});
    return cpu.gpr[3];
  };

  const auto enc_r = [](uint32_t match, uint32_t rd, uint32_t rs1, uint32_t rs2) -> uint32_t {
    return match | (rd << 7) | (rs1 << 15) | (rs2 << 20);
  };
  const auto enc_u = [](uint32_t match, uint32_t rd, uint32_t rs1) -> uint32_t {
    return match | (rd << 7) | (rs1 << 15);
  };
  const auto enc_sh = [](uint32_t match, uint32_t rd, uint32_t rs1, uint32_t shamt) -> uint32_t {
    return match | (rd << 7) | (rs1 << 15) | (shamt << 20);
  };

  // Zba (8 instructions).
  EXPECT_EQ(exec_one(enc_r(0x0800003BU, 3, 1, 2), 0xFFFF'FFFF'0000'0010ULL, 5ULL), 0x15ULL);
  EXPECT_EQ(exec_one(enc_r(0x20002033U, 3, 1, 2), 7ULL, 10ULL), 24ULL);
  EXPECT_EQ(exec_one(enc_r(0x2000203BU, 3, 1, 2), 0xFFFF'FFFF'0000'0007ULL, 10ULL), 24ULL);
  EXPECT_EQ(exec_one(enc_r(0x20004033U, 3, 1, 2), 7ULL, 10ULL), 38ULL);
  EXPECT_EQ(exec_one(enc_r(0x2000403BU, 3, 1, 2), 0xFFFF'FFFF'0000'0007ULL, 10ULL), 38ULL);
  EXPECT_EQ(exec_one(enc_r(0x20006033U, 3, 1, 2), 7ULL, 10ULL), 66ULL);
  EXPECT_EQ(exec_one(enc_r(0x2000603BU, 3, 1, 2), 0xFFFF'FFFF'0000'0007ULL, 10ULL), 66ULL);
  EXPECT_EQ(exec_one(enc_sh(0x0800101BU, 3, 1, 35U), 0xFFFF'FFFF'0000'0003ULL, 0ULL), 3ULL << 35);

  // Zbb (24 instructions).
  EXPECT_EQ(exec_one(enc_r(0x40007033U, 3, 1, 2), 0xFF00ULL, 0x0FF0ULL), 0xF000ULL);
  EXPECT_EQ(exec_one(enc_r(0x40006033U, 3, 1, 2), 0x00FFULL, ~0xFF00ULL), 0xFFFFULL);
  EXPECT_EQ(exec_one(enc_r(0x40004033U, 3, 1, 2), 0xF0F0ULL, 0x0FF0ULL), ~0xFF00ULL);
  EXPECT_EQ(exec_one(enc_u(0x60001013U, 3, 1), 0x0000'0010'0000'0000ULL, 0ULL), 27ULL);
  EXPECT_EQ(exec_one(enc_u(0x60101013U, 3, 1), 0x0000'0010'0000'0000ULL, 0ULL), 36ULL);
  EXPECT_EQ(exec_one(enc_u(0x60201013U, 3, 1), 0xF00F'0000'0000'0003ULL, 0ULL), 10ULL);
  EXPECT_EQ(exec_one(enc_u(0x6000101BU, 3, 1), 0xFFFF'FFFF'0010'0000ULL, 0ULL), 11ULL);
  EXPECT_EQ(exec_one(enc_u(0x6010101BU, 3, 1), 0xFFFF'FFFF'0010'0000ULL, 0ULL), 20ULL);
  EXPECT_EQ(exec_one(enc_u(0x6020101BU, 3, 1), 0xFFFF'FFFF'0000'000FULL, 0ULL), 4ULL);
  EXPECT_EQ(exec_one(enc_r(0x0A004033U, 3, 1, 2), static_cast<uint64_t>(-10), 2ULL),
            static_cast<uint64_t>(-10));
  EXPECT_EQ(exec_one(enc_r(0x0A005033U, 3, 1, 2), static_cast<uint64_t>(-10), 2ULL), 2ULL);
  EXPECT_EQ(exec_one(enc_r(0x0A006033U, 3, 1, 2), static_cast<uint64_t>(-10), 2ULL), 2ULL);
  EXPECT_EQ(exec_one(enc_r(0x0A007033U, 3, 1, 2), static_cast<uint64_t>(-10), 2ULL),
            static_cast<uint64_t>(-10));
  EXPECT_EQ(exec_one(enc_u(0x60401013U, 3, 1), 0x0000'0081ULL, 0ULL), 0xFFFF'FFFF'FFFF'FF81ULL);
  EXPECT_EQ(exec_one(enc_u(0x60501013U, 3, 1), 0x0000'8001ULL, 0ULL), 0xFFFF'FFFF'FFFF'8001ULL);
  EXPECT_EQ(exec_one(enc_u(0x0800403BU, 3, 1), 0xFFFF'FFFF'FFFF'8001ULL, 0ULL), 0x8001ULL);
  EXPECT_EQ(exec_one(enc_r(0x60001033U, 3, 1, 2), 0x8000'0000'0000'0001ULL, 1ULL), 3ULL);
  EXPECT_EQ(exec_one(enc_r(0x60005033U, 3, 1, 2), 0x8000'0000'0000'0001ULL, 1ULL),
            0xC000'0000'0000'0000ULL);
  EXPECT_EQ(exec_one(enc_sh(0x60005013U, 3, 1, 4U), 0x0000'0000'0000'000FULL, 0ULL),
            0xF000'0000'0000'0000ULL);
  EXPECT_EQ(exec_one(enc_r(0x6000103BU, 3, 1, 2), 0x0000'0000'4000'0001ULL, 1ULL),
            0xFFFF'FFFF'8000'0002ULL);
  EXPECT_EQ(exec_one(enc_r(0x6000503BU, 3, 1, 2), 0x0000'0000'0000'0001ULL, 1ULL),
            0xFFFF'FFFF'8000'0000ULL);
  EXPECT_EQ(exec_one(enc_sh(0x6000501BU, 3, 1, 1U), 0x0000'0000'0000'0001ULL, 0ULL),
            0xFFFF'FFFF'8000'0000ULL);
  EXPECT_EQ(exec_one(enc_u(0x28705013U, 3, 1), 0x0001'0000'8000'00FFULL, 0ULL),
            0x00FF'0000'FF00'00FFULL);
  EXPECT_EQ(exec_one(enc_u(0x6B805013U, 3, 1), 0x0102'0304'0506'0708ULL, 0ULL),
            0x0807'0605'0403'0201ULL);

  // Zbc (3 instructions).
  const uint64_t clm = exec_one(enc_r(0x0A001033U, 3, 1, 2), 0x8000'0000'0000'0005ULL, 0x3ULL);
  const uint64_t clmh = exec_one(enc_r(0x0A003033U, 3, 1, 2), 0x8000'0000'0000'0005ULL, 0x3ULL);
  const uint64_t clmr = exec_one(enc_r(0x0A002033U, 3, 1, 2), 0x8000'0000'0000'0005ULL, 0x3ULL);
  EXPECT_EQ(clm, 0x8000'0000'0000'000FULL);
  EXPECT_EQ(clmh, 1ULL);
  EXPECT_EQ(clmr, (clmh << 1) | (clm >> 63));

  // Zbs (8 instructions).
  EXPECT_EQ(exec_one(enc_r(0x28001033U, 3, 1, 2), 0x10ULL, 64ULL + 3ULL), 0x18ULL);
  EXPECT_EQ(exec_one(enc_sh(0x28001013U, 3, 1, 40U), 0x10ULL, 0ULL), (1ULL << 40) | 0x10ULL);
  EXPECT_EQ(exec_one(enc_r(0x48001033U, 3, 1, 2), 0x18ULL, 3ULL), 0x10ULL);
  EXPECT_EQ(exec_one(enc_sh(0x48001013U, 3, 1, 40U), (1ULL << 40) | 0x10ULL, 0ULL), 0x10ULL);
  EXPECT_EQ(exec_one(enc_r(0x68001033U, 3, 1, 2), 0x18ULL, 3ULL), 0x10ULL);
  EXPECT_EQ(exec_one(enc_sh(0x68001013U, 3, 1, 40U), 0x10ULL, 0ULL), (1ULL << 40) | 0x10ULL);
  EXPECT_EQ(exec_one(enc_r(0x48005033U, 3, 1, 2), 0x18ULL, 3ULL), 1ULL);
  EXPECT_EQ(exec_one(enc_sh(0x48005013U, 3, 1, 40U), (1ULL << 40), 0ULL), 1ULL);

  // `rd == x0` must elide all IR ops cleanly (0 instructions emitted before exit).
  {
    const DecodedInst rd0 = prism::DecodeInstruction(enc_u(0x60001013U, 0, 1), b_isa);
    prism::IrBuilder ir(0x8000'0000ULL);
    prism::TransContext ctx{ir, helpers, 0x8000'0000ULL, 0U};
    EXPECT_EQ(prism::TranslateInstruction(ctx, rd0), prism::TransStatus::CONTINUE);
    EXPECT_TRUE(ir.Block().insts.empty());
  }
}

TEST(TranslatorExtTest, ZicondAndCmoTranslateAndSpecializeCboz) {
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicond_zicboz_zicbom").Value();
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();

  // 1. `czero.eqz` and `czero.nez` execute exact conditional-zero semantics.
  auto run_zicond = [&](uint32_t word, uint64_t rs1, uint64_t rs2) -> uint64_t {
    const DecodedInst inst = prism::DecodeInstruction(word, isa);
    EXPECT_NE(inst.op, RvOpcode::ILLEGAL);
    prism::IrBuilder ir(0x8000'0000ULL);
    prism::TransContext ctx{ir, helpers, 0x8000'0000ULL, 0U};
    EXPECT_EQ(prism::TranslateInstruction(ctx, inst), prism::TransStatus::CONTINUE);
    ir.EmitExitDirect(0, 0x8000'0004ULL, 1);

    CpuState cpu{};
    cpu.gpr[1] = rs1;
    cpu.gpr[2] = rs2;
    prism::RunIrBlock(ir.Block(), cpu, prism::IrRuntimeHooks{});
    return cpu.gpr[3];
  };

  const uint32_t czero_eqz = 0x0E005033U | (3U << 7) | (1U << 15) | (2U << 20);
  const uint32_t czero_nez = 0x0E007033U | (3U << 7) | (1U << 15) | (2U << 20);
  EXPECT_EQ(run_zicond(czero_eqz, 0x1234'5678ULL, 0ULL), 0ULL);
  EXPECT_EQ(run_zicond(czero_eqz, 0x1234'5678ULL, 99ULL), 0x1234'5678ULL);
  EXPECT_EQ(run_zicond(czero_nez, 0x1234'5678ULL, 0ULL), 0x1234'5678ULL);
  EXPECT_EQ(run_zicond(czero_nez, 0x1234'5678ULL, 99ULL), 0ULL);

  // 2. `cbo.zero`: `cboz_enabled == false` emits `EXIT_TRAP` (IllegalInstruction),
  //    whereas `cboz_enabled == true` emits `IrOp::CBO_ZERO` and continues TB.
  const DecodedInst cbo_zero = prism::DecodeInstruction(0x0040200FU | (5U << 15), isa);
  ASSERT_EQ(cbo_zero.op, RvOpcode::CBO_ZERO);
  {
    prism::IrBuilder ir(0x8000'0000ULL);
    prism::TransContext ctx{ir,
                            helpers,
                            0x8000'0000ULL,
                            0U,
                            0U,
                            false,
                            false,
                            /*cboz_enabled=*/false};
    EXPECT_EQ(prism::TranslateInstruction(ctx, cbo_zero), prism::TransStatus::END_BLOCK);
    ASSERT_FALSE(ir.Block().insts.empty());
    EXPECT_EQ(ir.Block().insts.back().op, prism::IrOp::EXIT_TRAP);
  }
  {
    prism::IrBuilder ir(0x8000'0000ULL);
    prism::TransContext ctx{ir,
                            helpers,
                            0x8000'0000ULL,
                            0U,
                            0U,
                            false,
                            false,
                            /*cboz_enabled=*/true};
    EXPECT_EQ(prism::TranslateInstruction(ctx, cbo_zero), prism::TransStatus::CONTINUE);
    bool found_cbo_zero = false;
    for (const prism::IrInst& ii : ir.Block().insts) {
      if (ii.op == prism::IrOp::CBO_ZERO) {
        found_cbo_zero = true;
      }
    }
    EXPECT_TRUE(found_cbo_zero);
  }

  // 3. `cbo.inval` / `cbo.clean` / `cbo.flush` emit `CALL_HELPER(cbo_m, PRESERVES_GPR)`.
  for (const uint32_t word :
       {0x0000200FU | (5U << 15), 0x0010200FU | (5U << 15), 0x0020200FU | (5U << 15)}) {
    const DecodedInst cbo_m = prism::DecodeInstruction(word, isa);
    prism::IrBuilder ir(0x8000'0000ULL);
    prism::TransContext ctx{ir, helpers, 0x8000'0000ULL, 0U};
    EXPECT_EQ(prism::TranslateInstruction(ctx, cbo_m), prism::TransStatus::CONTINUE);
    ASSERT_FALSE(ir.Block().insts.empty());
    EXPECT_EQ(ir.Block().insts.back().op, prism::IrOp::CALL_HELPER);
    EXPECT_EQ(ir.Block().insts.back().subop,
              static_cast<uint8_t>(prism::CallHelperEffect::PRESERVES_GPR));
  }
}

}  // namespace
