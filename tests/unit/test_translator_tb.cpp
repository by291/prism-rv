// =============================================================================
// tests/unit/test_translator_tb.cpp — End-to-End TB Translator & Runtime Helper Tests
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/mmio_device.hpp"
#include "core/runtime_helpers.hpp"
#include "core/stats.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "frontend/translator.hpp"
#include "ir/ir_block.hpp"
#include "ir/ir_interpreter.hpp"
#include "ir/ir_op.hpp"
#include "mmu/address_space.hpp"
#include "mmu/mmu.hpp"
#include "mmu/soft_tlb.hpp"

namespace {

using prism::AddressSpace;
using prism::CpuState;
using prism::CsrBank;
using prism::Device;
using prism::ExceptionCode;
using prism::ExecStats;
using prism::IrBlock;
using prism::IrOp;
using prism::IrRuntimeHooks;
using prism::IsaConfig;
using prism::MemWidth;
using prism::Mmu;
using prism::PrivMode;
using prism::RegIdx;
using prism::RuntimeEnv;
using prism::RuntimeHelperTable;
using prism::SoftTlb;
using prism::Translator;

constexpr uint64_t kDramBase = 0x8000'0000ULL;
constexpr size_t kDramSize = 256ULL * 1024ULL;

// Sv39 PTE flag constants used to construct guest page tables in unit tests.
constexpr uint64_t kPteV = 1ULL << 0;
constexpr uint64_t kPteR = 1ULL << 1;
constexpr uint64_t kPteW = 1ULL << 2;
constexpr uint64_t kPteX = 1ULL << 3;
constexpr uint64_t kPteU = 1ULL << 4;
constexpr uint64_t kPteA = 1ULL << 6;
constexpr uint64_t kPteD = 1ULL << 7;

constexpr uint64_t MakePte(uint64_t paddr, uint64_t flags) noexcept {
  return ((paddr >> 12) << 10) | flags;
}

constexpr uint64_t MakeSv39Satp(uint64_t root_pt_paddr, uint16_t asid = 0) noexcept {
  return (prism::csr::kSatpModeSv39 << prism::csr::kSatpModeShift) |
         (static_cast<uint64_t>(asid) << 44) | (root_pt_paddr >> 12);
}

IsaConfig MakePhase1Isa() {
  return IsaConfig::Parse("rv64imac_zicsr_zifencei_zicntr_sstc").Value();
}

// -----------------------------------------------------------------------------
// Compact RV64IMAC / Zicsr / Privileged Instruction Encoders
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

constexpr uint16_t EncodeCLi(RegIdx rd, int imm6) {
  const uint32_t u = static_cast<uint32_t>(imm6);
  return static_cast<uint16_t>((0b010U << 13) | (((u >> 5) & 1U) << 12) |
                               ((uint32_t{rd} & 0x1FU) << 7) | ((u & 0x1FU) << 2) | 0b01U);
}

constexpr uint16_t EncodeCAddi(RegIdx rd, int imm6) {
  const uint32_t u = static_cast<uint32_t>(imm6);
  return static_cast<uint16_t>((0b000U << 13) | (((u >> 5) & 1U) << 12) |
                               ((uint32_t{rd} & 0x1FU) << 7) | ((u & 0x1FU) << 2) | 0b01U);
}

constexpr uint16_t EncodeCAdd(RegIdx rd, RegIdx rs2) {
  return static_cast<uint16_t>((0b100U << 13) | (1U << 12) | ((uint32_t{rd} & 0x1FU) << 7) |
                               ((uint32_t{rs2} & 0x1FU) << 2) | 0b10U);
}

constexpr uint16_t EncodeCBnez(RegIdx rs1, int offset) {
  const uint16_t u = static_cast<uint16_t>(offset);
  const uint16_t rs1p = static_cast<uint16_t>((rs1 - 8U) & 0x7U);
  return static_cast<uint16_t>((0b111U << 13) | (((u >> 8) & 1U) << 12) |
                               (((u >> 3) & 0x3U) << 10) | (rs1p << 7) | (((u >> 6) & 0x3U) << 5) |
                               (((u >> 1) & 0x3U) << 3) | (((u >> 5) & 1U) << 2) | 0b01U);
}

constexpr uint16_t EncodeCJ(int offset) {
  const uint16_t u = static_cast<uint16_t>(offset);
  return static_cast<uint16_t>((0b101U << 13) | (((u >> 11) & 1U) << 12) | (((u >> 4) & 1U) << 11) |
                               (((u >> 8) & 0x3U) << 9) | (((u >> 10) & 1U) << 8) |
                               (((u >> 6) & 1U) << 7) | (((u >> 7) & 1U) << 6) |
                               (((u >> 1) & 0x7U) << 3) | (((u >> 5) & 1U) << 2) | 0b01U);
}

constexpr uint32_t EncodeCsrrw(RegIdx rd, uint16_t csr, RegIdx rs1) {
  return EncodeI(static_cast<int32_t>(csr), rs1, 1U, rd, 0x73U);
}

constexpr uint32_t EncodeCsrrs(RegIdx rd, uint16_t csr, RegIdx rs1) {
  return EncodeI(static_cast<int32_t>(csr), rs1, 2U, rd, 0x73U);
}

constexpr uint32_t EncodeCsrrwi(RegIdx rd, uint16_t csr, uint8_t zimm) {
  return EncodeI(static_cast<int32_t>(csr), zimm, 5U, rd, 0x73U);
}

constexpr uint32_t EncodeSfenceVma(RegIdx rs1, RegIdx rs2) {
  return EncodeR(0x09U, rs2, rs1, 0U, 0, 0x73U);
}

class CodeStreamWriter {
 public:
  CodeStreamWriter(AddressSpace& bus, uint64_t start_paddr) : bus_(bus), cursor_(start_paddr) {}

  void Emit16(uint16_t hw) {
    ASSERT_TRUE(bus_.WritePhys(cursor_, 2, hw));
    cursor_ += 2;
  }

  void Emit32(uint32_t word) {
    ASSERT_TRUE(bus_.WritePhys(cursor_, 4, word));
    cursor_ += 4;
  }

  uint64_t Cursor() const noexcept { return cursor_; }

 private:
  AddressSpace& bus_;
  uint64_t cursor_;
};

void MapSv394k(AddressSpace& bus, uint64_t l2_pt, uint64_t l1_pt, uint64_t l0_pt, uint64_t vaddr,
               uint64_t paddr, uint64_t leaf_flags) {
  const uint64_t vpn2 = (vaddr >> 30) & 0x1FFULL;
  const uint64_t vpn1 = (vaddr >> 21) & 0x1FFULL;
  const uint64_t vpn0 = (vaddr >> 12) & 0x1FFULL;

  ASSERT_TRUE(bus.WritePhys(l2_pt + vpn2 * 8, 8, MakePte(l1_pt, kPteV)));
  ASSERT_TRUE(bus.WritePhys(l1_pt + vpn1 * 8, 8, MakePte(l0_pt, kPteV)));
  ASSERT_TRUE(bus.WritePhys(l0_pt + vpn0 * 8, 8, MakePte(paddr, leaf_flags)));
}

// Builds `IrRuntimeHooks` backed by the real C-ABI slow-path runtime helpers.
IrRuntimeHooks MakeRealIrHooks() {
  IrRuntimeHooks hooks{};
  hooks.guest_load = [](CpuState& cpu, uint64_t vaddr, MemWidth width, uint64_t pc, uint16_t insns,
                        uint64_t& out) -> bool {
    out = prism::HelperLoadSlow(&cpu, vaddr, prism::PackMemArg(width, insns), pc, 0);
    return !cpu.trap_pending;
  };
  hooks.guest_store = [](CpuState& cpu, uint64_t vaddr, uint64_t val, MemWidth width, uint64_t pc,
                         uint16_t insns) -> bool {
    (void)prism::HelperStoreSlow(&cpu, vaddr, val, prism::PackMemArg(width, insns), pc);
    return !cpu.trap_pending;
  };
  hooks.cbo_zero = [](CpuState& cpu, uint64_t vaddr, uint16_t insns, uint64_t pc) -> bool {
    (void)prism::HelperCboZero(&cpu, vaddr, insns, pc, 0);
    return !cpu.trap_pending;
  };
  return hooks;
}

class MockMmioDevice final : public Device {
 public:
  uint64_t Read(uint64_t offset, uint8_t size) override {
    last_read_offset = offset;
    last_read_size = size;
    return reg_value;
  }

  void Write(uint64_t offset, uint8_t size, uint64_t value) override {
    last_write_offset = offset;
    last_write_size = size;
    reg_value = value;
  }

  uint64_t reg_value = 0x1122334455667788ULL;
  uint64_t last_read_offset = 0;
  uint8_t last_read_size = 0;
  uint64_t last_write_offset = 0;
  uint8_t last_write_size = 0;
};

struct TestHarness {
  IsaConfig isa = MakePhase1Isa();
  AddressSpace bus{kDramBase, kDramSize};
  SoftTlb tlb{};
  Mmu mmu{bus, tlb};
  CsrBank csrs{isa};
  ExecStats stats{};
  RuntimeEnv env{};
  CpuState cpu{};
  RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  IrRuntimeHooks ir_hooks = MakeRealIrHooks();
  Translator translator{isa, helpers};

  int vaddr_cache_flushes = 0;
  int smc_drains = 0;

  TestHarness() {
    env.csrs = &csrs;
    env.mmu = &mmu;
    env.tlb = &tlb;
    env.stats = &stats;
    env.on_flush_vaddr_cache = [this]() { ++vaddr_cache_flushes; };
    env.on_drain_smc = [this]() { ++smc_drains; };
    cpu.machine_ptr = &env;
    cpu.tlb_ptr = tlb.Data();
    cpu.priv = PrivMode::MACHINE;
  }

  void StepOneTb() {
    IrBlock block = translator.TranslateBlock(cpu, csrs, mmu, cpu.pc);
    prism::RunIrBlock(block, cpu, ir_hooks);
    if (cpu.trap_pending) {
      prism::TakeTrap(cpu, csrs, cpu.pending_trap);
    }
  }
};

TEST(TranslatorTbTest, MultiBlockRviPlusRvcLoopSumsOneToHundred) {
  TestHarness h;

  // Program at 0x8000_0000: sum i = 1..100 into x10 using mixed RVC + RV64I.
  //   0x8000_0000 (2): c.li  x10, 0         (sum = 0)
  //   0x8000_0002 (2): c.li  x11, 1         (i = 1)
  //   0x8000_0004 (4): addi  x12, x0, 100   (limit = 100)
  //   0x8000_0008 (2): c.add x10, x11       <-- loop head (TB2)
  //   0x8000_000a (2): c.addi x11, 1
  //   0x8000_000c (4): bge   x12, x11, -4   (branch back to 0x8000_0008)
  //   0x8000_0010 (4): ecall                (TB3: halt sentinel)
  CodeStreamWriter code(h.bus, kDramBase);
  code.Emit16(EncodeCLi(10, 0));
  code.Emit16(EncodeCLi(11, 1));
  code.Emit32(EncodeI(100, 0, 0U, 12, 0x13U));
  code.Emit16(EncodeCAdd(10, 11));
  code.Emit16(EncodeCAddi(11, 1));
  code.Emit32(EncodeB(-4, 11, 12, 5U, 0x63U));
  code.Emit32(0x00000073U);  // ecall

  // Trap handler at 0x8000_0100: c.j 0 (or stop when trapped).
  bool ctx_changed = false;
  ASSERT_TRUE(h.csrs.Write(prism::csr::kMtvec, h.cpu, kDramBase + 0x100ULL, ctx_changed));

  h.cpu.pc = kDramBase;
  uint32_t tbs_run = 0;
  while (tbs_run < 500) {
    IrBlock block = h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc);
    prism::RunIrBlock(block, h.cpu, h.ir_hooks);
    ++tbs_run;
    if (h.cpu.trap_pending) {
      EXPECT_EQ(h.cpu.pending_trap.code,
                static_cast<uint64_t>(ExceptionCode::ENVIRONMENT_CALL_FROM_M));
      EXPECT_EQ(h.cpu.pc, kDramBase + 0x10ULL);
      prism::TakeTrap(h.cpu, h.csrs, h.cpu.pending_trap);
      break;
    }
  }

  // TB1 (setup 3 insns + iter 1's 3 insns) + 99 * TB2 + TB3 (ecall faults before retiring)
  // = 101 TBs and 303 retired instructions.
  EXPECT_EQ(tbs_run, 101U);
  EXPECT_EQ(h.cpu.gpr[10], 5050ULL);
  EXPECT_EQ(h.cpu.gpr[11], 101ULL);
  EXPECT_EQ(h.cpu.instret, 303ULL);
  EXPECT_EQ(h.csrs.Mepc(), kDramBase + 0x10ULL);
  EXPECT_EQ(h.cpu.pc, kDramBase + 0x100ULL);

  // Also exercise JAL, C.BNEZ, and C.J inside a smaller multi-block loop (sum 5..1 = 15).
  TestHarness h2;
  CodeStreamWriter code2(h2.bus, kDramBase);
  code2.Emit32(EncodeJ(8, 1, 0x6FU));         // +0:  jal x1, +8 -> +8 (link x1 = +4)
  code2.Emit32(0x00000073U);                  // +4:  ecall (halt target when loop finishes)
  code2.Emit16(EncodeCLi(10, 0));             // +8:  sum = 0
  code2.Emit16(EncodeCLi(11, 5));             // +10: n = 5
  code2.Emit16(EncodeCAdd(10, 11));           // +12: sum += n
  code2.Emit16(EncodeCAddi(11, -1));          // +14: n -= 1
  code2.Emit16(EncodeCBnez(11, -4));          // +16: if n != 0 goto +12
  code2.Emit16(EncodeCJ(2));                  // +18: skip to +20
  code2.Emit16(0x0001U);                      // +20: c.nop
  code2.Emit32(EncodeI(0, 1, 0U, 0, 0x67U));  // +22: jalr x0, 0(x1) -> returns to +4 (ecall)

  h2.cpu.pc = kDramBase;
  for (int i = 0; i < 20; ++i) {
    IrBlock block = h2.translator.TranslateBlock(h2.cpu, h2.csrs, h2.mmu, h2.cpu.pc);
    prism::RunIrBlock(block, h2.cpu, h2.ir_hooks);
    if (h2.cpu.trap_pending) {
      break;
    }
  }
  EXPECT_TRUE(h2.cpu.trap_pending);
  EXPECT_EQ(h2.cpu.gpr[10], 15ULL);
  EXPECT_EQ(h2.cpu.gpr[11], 0ULL);
  EXPECT_EQ(h2.cpu.gpr[1], kDramBase + 4ULL);
  // jal(1) + [c.li+c.li+c.add+c.addi+c.bnez](5) + 4*[c.add+c.addi+c.bnez](12) + c.j(1) +
  // [c.nop+jalr](2) = 21 insns before ecall faults.
  EXPECT_EQ(h2.cpu.instret, 21ULL);
}

TEST(TranslatorTbTest, CrossPageInstructionFetchBoundaryReviewFocus1) {
  TestHarness h;

  const uint64_t l2_pt = kDramBase + 0x10000ULL;
  const uint64_t l1_pt = kDramBase + 0x11000ULL;
  const uint64_t l0_pt = kDramBase + 0x12000ULL;
  const uint64_t page1_pa = kDramBase + 0x20000ULL;
  const uint64_t page2_pa = kDramBase + 0x21000ULL;

  const uint64_t page1_va = 0x8000'0000ULL;
  const uint64_t page2_va = 0x8000'1000ULL;

  // Initially map ONLY page 1 (`V | R | X`), leaving page 2 (`0x8000_1000`) UNMAPPED.
  MapSv394k(h.bus, l2_pt, l1_pt, l0_pt, page1_va, page1_pa, kPteV | kPteR | kPteX);
  bool ctx_changed = false;
  ASSERT_TRUE(h.csrs.Write(prism::csr::kSatp, h.cpu, MakeSv39Satp(l2_pt), ctx_changed));
  ASSERT_TRUE(h.csrs.Write(prism::csr::kStvec, h.cpu, 0x8000'0200ULL, ctx_changed));
  h.cpu.priv = PrivMode::SUPERVISOR;

  // Place 16-bit `c.nop` at `0x8000_0ffc` and 32-bit `addi x10, x10, 7` at `0x8000_0ffe`
  // (straddling the 4 KiB boundary into `0x8000_1000`).
  const uint32_t addi_x10_7 = EncodeI(7, 10, 0U, 10, 0x13U);
  ASSERT_TRUE(h.bus.WritePhys(page1_pa + 0xFFCULL, 2, 0x0001U));
  ASSERT_TRUE(h.bus.WritePhys(page1_pa + 0xFFEULL, 2, static_cast<uint16_t>(addi_x10_7 & 0xFFFFU)));
  ASSERT_TRUE(
      h.bus.WritePhys(page2_pa + 0x000ULL, 2, static_cast<uint16_t>((addi_x10_7 >> 16) & 0xFFFFU)));
  // Trailing `addi x10, x10, 100` at `0x8000_1002` to verify straddling TB stops at
  // `0x8000_1002`.
  ASSERT_TRUE(h.bus.WritePhys(page2_pa + 0x002ULL, 4, EncodeI(100, 10, 0U, 10, 0x13U)));

  // 1. Translating `0x8000_0ffc` MUST stop right before `0x8000_0ffe` (never touch page 2!).
  {
    IrBlock tb1 = h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, 0x8000'0FFCULL);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(tb1.start_pc, 0x8000'0FFCULL);
    EXPECT_EQ(tb1.guest_insn_count, 1U);
    ASSERT_FALSE(tb1.insts.empty());
    EXPECT_EQ(tb1.insts.back().op, IrOp::EXIT_DIRECT);
    EXPECT_EQ(tb1.insts.back().imm, 0x8000'0FFEULL);

    prism::RunIrBlock(tb1, h.cpu, h.ir_hooks);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pc, 0x8000'0FFEULL);
    EXPECT_EQ(h.cpu.instret, 1ULL);
  }

  // 2. With page 2 unmapped, translating & running `0x8000_0ffe` raises InstructionPageFault
  //    with `stval == 0x8000_1000` and `sepc == 0x8000_0ffe`.
  {
    IrBlock fault_tb = h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, 0x8000'0FFEULL);
    // Translation itself must not leave `cpu.trap_pending == true`; trap triggers on execution.
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(fault_tb.guest_insn_count, 0U);

    prism::RunIrBlock(fault_tb, h.cpu, h.ir_hooks);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pending_trap.code,
              static_cast<uint64_t>(ExceptionCode::INSTRUCTION_PAGE_FAULT));
    EXPECT_EQ(h.cpu.pending_trap.tval, 0x8000'1000ULL);
    EXPECT_EQ(h.cpu.pc, 0x8000'0FFEULL);
    EXPECT_EQ(h.cpu.instret, 1ULL);

    // Deliver via M-mode (medeleg == 0) and inspect `mcause` / `mtval` / `mepc`.
    prism::TakeTrap(h.cpu, h.csrs, h.cpu.pending_trap);
    EXPECT_EQ(h.csrs.Mepc(), 0x8000'0FFEULL);
    EXPECT_EQ(h.csrs.Read(prism::csr::kMtval, h.cpu).value, 0x8000'1000ULL);
    EXPECT_EQ(h.csrs.Read(prism::csr::kMcause, h.cpu).value,
              static_cast<uint64_t>(ExceptionCode::INSTRUCTION_PAGE_FAULT));
  }

  // 3. Map page 2 (`V | R | X`) and translate `0x8000_0ffe`: succeeds across both pages,
  //    stops immediately after the straddling instruction at `0x8000_1002`.
  {
    MapSv394k(h.bus, l2_pt, l1_pt, l0_pt, page2_va, page2_pa, kPteV | kPteR | kPteX);
    h.cpu.priv = PrivMode::SUPERVISOR;
    h.cpu.pc = 0x8000'0FFEULL;
    h.cpu.gpr[10] = 35ULL;
    h.tlb.FlushAll();

    IrBlock cross_tb = h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, 0x8000'0FFEULL);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(cross_tb.guest_insn_count, 1U);
    ASSERT_FALSE(cross_tb.insts.empty());
    EXPECT_EQ(cross_tb.insts.back().op, IrOp::EXIT_DIRECT);
    EXPECT_EQ(cross_tb.insts.back().imm, 0x8000'1002ULL);

    prism::RunIrBlock(cross_tb, h.cpu, h.ir_hooks);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 42ULL);
    EXPECT_EQ(h.cpu.pc, 0x8000'1002ULL);
    EXPECT_EQ(h.cpu.instret, 2ULL);
  }

  // 4. 16-bit instruction ending right on the page boundary (`0x8000_0ffe`) also terminates the
  // TB.
  {
    ASSERT_TRUE(h.bus.WritePhys(page1_pa + 0xFFEULL, 2, 0x0001U));  // c.nop
    IrBlock edge_tb = h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, 0x8000'0FFEULL);
    EXPECT_EQ(edge_tb.guest_insn_count, 1U);
    ASSERT_FALSE(edge_tb.insts.empty());
    EXPECT_EQ(edge_tb.insts.back().op, IrOp::EXIT_DIRECT);
    EXPECT_EQ(edge_tb.insts.back().imm, 0x8000'1000ULL);
  }
}

TEST(TranslatorTbTest, Rv64aLrScSuccessFailureAndAmoExecution) {
  TestHarness h;
  const uint64_t target_va = kDramBase + 0x4000ULL;
  const uint64_t other_va = kDramBase + 0x4008ULL;
  ASSERT_TRUE(h.bus.WritePhys(target_va, 8, 100ULL));
  ASSERT_TRUE(h.bus.WritePhys(other_va, 8, 200ULL));

  // 1. Uncontested LR.D + SC.D succeeds (`rd = 0`) and updates memory; reservation clears after
  // SC.
  {
    CodeStreamWriter code(h.bus, kDramBase);
    // lr.d x10, (x11); sc.d x12, x13, (x11); sc.d x14, x15, (x11)
    code.Emit32(EncodeAmo(0x02U, true, false, 0, 11, 3U, 10));
    code.Emit32(EncodeAmo(0x03U, false, true, 13, 11, 3U, 12));
    code.Emit32(EncodeAmo(0x03U, false, false, 15, 11, 3U, 14));

    h.cpu.pc = kDramBase;
    h.cpu.gpr[11] = target_va;
    h.cpu.gpr[13] = 555ULL;
    h.cpu.gpr[15] = 999ULL;
    h.StepOneTb();

    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 100ULL);
    EXPECT_EQ(h.cpu.gpr[12], 0ULL);  // First SC succeeded.
    EXPECT_EQ(h.cpu.gpr[14], 1ULL);  // Second SC failed because first SC consumed reservation.
    EXPECT_FALSE(h.cpu.reservation_valid);

    uint64_t mem_val = 0;
    ASSERT_TRUE(h.bus.ReadPhys(target_va, 8, mem_val));
    EXPECT_EQ(mem_val, 555ULL);
  }

  // 2. Conflicting store between LR.D and SC.D invalidates reservation (`rd = 1`).
  {
    CodeStreamWriter code(h.bus, kDramBase + 0x100ULL);
    // lr.d x10, (x11); sd x14, 0(x11); sc.d x12, x13, (x11)
    code.Emit32(EncodeAmo(0x02U, false, false, 0, 11, 3U, 10));
    code.Emit32(EncodeS(0, 14, 11, 3U, 0x23U));
    code.Emit32(EncodeAmo(0x03U, false, false, 13, 11, 3U, 12));

    h.cpu.pc = kDramBase + 0x100ULL;
    h.cpu.gpr[11] = target_va;
    h.cpu.gpr[13] = 777ULL;
    h.cpu.gpr[14] = 666ULL;
    h.StepOneTb();

    EXPECT_EQ(h.cpu.gpr[10], 555ULL);
    EXPECT_EQ(h.cpu.gpr[12], 1ULL);  // SC failed due to conflicting store!
    uint64_t mem_val = 0;
    ASSERT_TRUE(h.bus.ReadPhys(target_va, 8, mem_val));
    EXPECT_EQ(mem_val, 666ULL);  // Conflicting store preserved, SC did not overwrite.
  }

  // 3. Synchronous trap + MRET between LR.D and SC.D invalidates reservation (`rd = 1`).
  {
    CodeStreamWriter code(h.bus, kDramBase + 0x200ULL);
    code.Emit32(EncodeAmo(0x02U, false, false, 0, 11, 3U, 10));   // +0x200: lr.d x10, (x11)
    code.Emit32(0x00000073U);                                     // +0x204: ecall
    code.Emit32(EncodeAmo(0x03U, false, false, 13, 11, 3U, 12));  // +0x208: sc.d x12, x13, (x11)

    // Trap handler at +0x300: mepc += 4, mret.
    CodeStreamWriter handler(h.bus, kDramBase + 0x300ULL);
    handler.Emit32(EncodeCsrrs(5, prism::csr::kMepc, 0));
    handler.Emit32(EncodeI(4, 5, 0U, 5, 0x13U));
    handler.Emit32(EncodeCsrrw(0, prism::csr::kMepc, 5));
    handler.Emit32(0x30200073U);  // mret

    bool ctx_changed = false;
    ASSERT_TRUE(h.csrs.Write(prism::csr::kMtvec, h.cpu, kDramBase + 0x300ULL, ctx_changed));

    h.cpu.pc = kDramBase + 0x200ULL;
    h.cpu.gpr[11] = target_va;
    h.cpu.gpr[13] = 888ULL;
    h.StepOneTb();  // Runs lr.d (sets reservation) then ecall -> take_trap clears
                    // reservation.
    EXPECT_EQ(h.cpu.pc, kDramBase + 0x300ULL);
    EXPECT_FALSE(h.cpu.reservation_valid);

    h.StepOneTb();  // csrrs + addi + csrrw
    h.StepOneTb();  // mret -> returns to +0x208
    EXPECT_EQ(h.cpu.pc, kDramBase + 0x208ULL);

    h.StepOneTb();  // sc.d -> must fail (`rd = 1`)
    EXPECT_EQ(h.cpu.gpr[12], 1ULL);
    uint64_t mem_val = 0;
    ASSERT_TRUE(h.bus.ReadPhys(target_va, 8, mem_val));
    EXPECT_EQ(mem_val, 666ULL);
  }

  // 4. SC.D targeting a different physical address fails (`rd = 1`) and clears reservation.
  {
    CodeStreamWriter code(h.bus, kDramBase + 0x400ULL);
    code.Emit32(EncodeAmo(0x02U, false, false, 0, 11, 3U, 10));   // lr.d x10, (x11)
    code.Emit32(EncodeAmo(0x03U, false, false, 13, 14, 3U, 12));  // sc.d x12, x13, (x14)

    h.cpu.pc = kDramBase + 0x400ULL;
    h.cpu.gpr[11] = target_va;
    h.cpu.gpr[14] = other_va;
    h.cpu.gpr[13] = 999ULL;
    h.StepOneTb();

    EXPECT_EQ(h.cpu.gpr[12], 1ULL);
    EXPECT_FALSE(h.cpu.reservation_valid);
    uint64_t other_val = 0;
    ASSERT_TRUE(h.bus.ReadPhys(other_va, 8, other_val));
    EXPECT_EQ(other_val, 200ULL);
  }

  // 5. AMO instructions (`amoadd.w`, `amoswap.d`, `amomaxu.d`) and alignment fault checks.
  {
    ASSERT_TRUE(h.bus.WritePhys(target_va, 8, 0x0000'0000'8000'0005ULL));
    CodeStreamWriter code(h.bus, kDramBase + 0x500ULL);
    // amoadd.w x10, x12, (x11) -> old = 0x80000005 (sign-extended!), new32 = 0x80000008
    code.Emit32(EncodeAmo(0x00U, false, false, 12, 11, 2U, 10));
    // amoswap.d x13, x14, (x11) -> old = 0x00000000_80000008, new = 0x10
    code.Emit32(EncodeAmo(0x01U, false, false, 14, 11, 3U, 13));
    // amomaxu.d x15, x16, (x11) -> old = 0x10, new = maxu(0x10, 0xFFFF...FFFF)
    code.Emit32(EncodeAmo(0x1CU, false, false, 16, 11, 3U, 15));

    h.cpu.pc = kDramBase + 0x500ULL;
    h.cpu.gpr[11] = target_va;
    h.cpu.gpr[12] = 3ULL;
    h.cpu.gpr[14] = 0x10ULL;
    h.cpu.gpr[16] = ~uint64_t{0};
    h.StepOneTb();

    EXPECT_EQ(h.cpu.gpr[10], 0xFFFF'FFFF'8000'0005ULL);
    EXPECT_EQ(h.cpu.gpr[13], 0x0000'0000'8000'0008ULL);
    EXPECT_EQ(h.cpu.gpr[15], 0x10ULL);
    uint64_t final_val = 0;
    ASSERT_TRUE(h.bus.ReadPhys(target_va, 8, final_val));
    EXPECT_EQ(final_val, ~uint64_t{0});

    // Unaligned LR.D -> LoadAddressMisaligned; unaligned AMO -> StoreAmoAddressMisaligned.
    CodeStreamWriter mis_code(h.bus, kDramBase + 0x600ULL);
    mis_code.Emit32(EncodeAmo(0x02U, false, false, 0, 11, 3U, 10));
    mis_code.Emit32(EncodeAmo(0x00U, false, false, 12, 11, 2U, 10));

    h.cpu.pc = kDramBase + 0x600ULL;
    h.cpu.gpr[11] = target_va + 4ULL;  // Misaligned for .D (8-byte).
    IrBlock lr_mis_tb = h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc);
    prism::RunIrBlock(lr_mis_tb, h.cpu, h.ir_hooks);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pending_trap.code,
              static_cast<uint64_t>(ExceptionCode::LOAD_ADDRESS_MISALIGNED));
    EXPECT_EQ(h.cpu.pending_trap.tval, target_va + 4ULL);

    h.cpu.trap_pending = false;
    h.cpu.pc = kDramBase + 0x604ULL;
    h.cpu.gpr[11] = target_va + 2ULL;  // Misaligned for .W (4-byte).
    IrBlock amo_mis_tb = h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc);
    prism::RunIrBlock(amo_mis_tb, h.cpu, h.ir_hooks);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pending_trap.code,
              static_cast<uint64_t>(ExceptionCode::STORE_AMO_ADDRESS_MISALIGNED));
    EXPECT_EQ(h.cpu.pending_trap.tval, target_va + 2ULL);
  }
}

TEST(TranslatorTbTest, ZicsrAndPrivilegedHelpersEndToEnd) {
  TestHarness h;

  const uint64_t l2_pt = kDramBase + 0x20000ULL;
  const uint64_t l1_pt = kDramBase + 0x21000ULL;
  const uint64_t l0_pt = kDramBase + 0x22000ULL;
  const uint64_t s_code_va = kDramBase;
  const uint64_t u_code_va = kDramBase + 0x1000ULL;
  // S-mode CANNOT fetch from U=1 pages in Sv39; map S-mode page with U=0 and U-mode page with
  // U=1.
  MapSv394k(h.bus, l2_pt, l1_pt, l0_pt, s_code_va, s_code_va,
            kPteV | kPteR | kPteW | kPteX | kPteA | kPteD);
  MapSv394k(h.bus, l2_pt, l1_pt, l0_pt, u_code_va, u_code_va,
            kPteV | kPteR | kPteW | kPteX | kPteU | kPteA | kPteD);

  // Build M-mode -> S-mode -> U-mode privilege transitions + CSR/SFENCE/FENCE.I/WFI sequence.
  CodeStreamWriter code(h.bus, s_code_va);
  // 0x8000_0000: csrrw x10, mscratch, x11 (writes 0x1234, returns old 0 -> ends TB)
  code.Emit32(EncodeCsrrw(10, prism::csr::kMscratch, 11));
  // 0x8000_0004: csrrw x0, satp, x12 (context change -> flushes SoftTLB/vaddr cache, budget=0)
  code.Emit32(EncodeCsrrw(0, prism::csr::kSatp, 12));
  // 0x8000_0008: csrrw x0, mepc, x13
  code.Emit32(EncodeCsrrw(0, prism::csr::kMepc, 13));
  // 0x8000_000c: csrrs x0, mstatus, x14 (set MPP = Supervisor, MPIE = 1)
  code.Emit32(EncodeCsrrs(0, prism::csr::kMstatus, 14));
  // 0x8000_0010: mret (drops to S-mode at 0x8000_0014)
  code.Emit32(0x30200073U);
  // 0x8000_0014 (in S-mode): sfence.vma x15, x0 (vaddr flush)
  code.Emit32(EncodeSfenceVma(15, 0));
  // 0x8000_0018 (in S-mode): fence.i
  code.Emit32(0x0000100FU);
  // 0x8000_001c (in S-mode): wfi
  code.Emit32(0x10500073U);
  // 0x8000_0020 (in S-mode): csrrw x0, sepc, x16
  code.Emit32(EncodeCsrrw(0, prism::csr::kSepc, 16));
  // 0x8000_0024 (in S-mode): sret (drops to U-mode at 0x8000_1000 since SPP == 0)
  code.Emit32(0x10200073U);

  // 0x8000_1000 (in U-mode): sfence.vma x0, x0 (illegal in U-mode!)
  const uint32_t sfence_all = EncodeSfenceVma(0, 0);
  ASSERT_TRUE(h.bus.WritePhys(u_code_va, 4, sfence_all));

  h.cpu.pc = kDramBase;
  h.cpu.gpr[11] = 0x1234ULL;
  h.cpu.gpr[12] = MakeSv39Satp(l2_pt);
  h.cpu.gpr[13] = s_code_va + 0x14ULL;
  h.cpu.gpr[14] = (1ULL << prism::csr::kMstatusMppShift) | prism::csr::kMstatusMpie;
  h.cpu.gpr[15] = s_code_va;
  h.cpu.gpr[16] = u_code_va;

  // Step 1: csrrw x10, mscratch, x11
  h.cpu.exec_budget = 100;
  h.StepOneTb();
  EXPECT_EQ(h.cpu.gpr[10], 0ULL);
  EXPECT_EQ(h.csrs.Read(prism::csr::kMscratch, h.cpu).value, 0x1234ULL);
  EXPECT_EQ(h.cpu.exec_budget, 100ULL);  // Non-context CSR write preserves budget.

  // Step 2: csrrw x0, satp, x12 -> context change flushes vaddr cache and zeros exec_budget.
  const int flushes_before_satp = h.vaddr_cache_flushes;
  h.cpu.exec_budget = 100;
  h.StepOneTb();
  EXPECT_EQ(h.vaddr_cache_flushes, flushes_before_satp + 1);
  EXPECT_EQ(h.cpu.exec_budget, 0ULL);

  // Step 3 & 4: write mepc and mstatus
  h.StepOneTb();
  h.cpu.exec_budget = 100;
  h.StepOneTb();
  EXPECT_EQ(h.cpu.exec_budget, 0ULL);  // mstatus is context-changing.

  // Step 5: mret -> S-mode at 0x8000_0014, flushes vaddr cache, zeros exec_budget.
  const int flushes_before_mret = h.vaddr_cache_flushes;
  h.cpu.exec_budget = 100;
  h.StepOneTb();
  EXPECT_EQ(h.cpu.priv, PrivMode::SUPERVISOR);
  EXPECT_EQ(h.cpu.pc, kDramBase + 0x14ULL);
  EXPECT_EQ(h.vaddr_cache_flushes, flushes_before_mret + 1);
  EXPECT_EQ(h.cpu.exec_budget, 0ULL);

  // Step 6: sfence.vma x15, x0 -> flushes vaddr from SoftTlb + vaddr cache, zeros exec_budget.
  uint8_t dummy_page[prism::kPageSize]{};
  h.tlb.InstallRead(kDramBase, dummy_page);
  EXPECT_EQ(h.tlb.EntryFor(kDramBase).read_tag, kDramBase);
  const int flushes_before_sfence = h.vaddr_cache_flushes;
  h.cpu.exec_budget = 100;
  h.StepOneTb();
  EXPECT_EQ(h.tlb.EntryFor(kDramBase).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(h.vaddr_cache_flushes, flushes_before_sfence + 1);
  EXPECT_EQ(h.cpu.exec_budget, 0ULL);

  // Step 7: fence.i -> invokes on_drain_smc, zeros exec_budget.
  h.cpu.exec_budget = 100;
  h.StepOneTb();
  EXPECT_EQ(h.smc_drains, 1);
  EXPECT_EQ(h.cpu.exec_budget, 0ULL);

  // Step 8: wfi -> sets wfi_requested, zeros exec_budget.
  h.cpu.exec_budget = 100;
  h.StepOneTb();
  EXPECT_TRUE(h.env.wfi_requested);
  EXPECT_EQ(h.cpu.exec_budget, 0ULL);

  // Step 9 & 10: csrrw sepc + sret -> drops to U-mode at 0x8000_1000.
  h.StepOneTb();
  h.cpu.exec_budget = 100;
  h.StepOneTb();
  EXPECT_EQ(h.cpu.priv, PrivMode::USER);
  EXPECT_EQ(h.cpu.pc, u_code_va);
  EXPECT_EQ(h.cpu.exec_budget, 0ULL);

  // Step 11: sfence.vma in U-mode -> IllegalInstruction with mtval == raw encoding.
  IrBlock illegal_sfence = h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc);
  prism::RunIrBlock(illegal_sfence, h.cpu, h.ir_hooks);
  EXPECT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION));
  EXPECT_EQ(h.cpu.pending_trap.tval, sfence_all);

  // Additional privilege-trap checks in S-mode (`TVM`, `TSR`, `TW`) & RO CSR write fault.
  h.cpu.trap_pending = false;
  h.cpu.priv = PrivMode::MACHINE;
  bool ctx_changed = false;
  const uint64_t trap_bits =
      prism::csr::kMstatusTvm | prism::csr::kMstatusTsr | prism::csr::kMstatusTw;
  ASSERT_TRUE(h.csrs.Write(prism::csr::kMstatus, h.cpu, h.csrs.Mstatus() | trap_bits, ctx_changed));
  h.cpu.priv = PrivMode::SUPERVISOR;

  // TVM traps SFENCE.VMA in S-mode.
  ASSERT_TRUE(h.bus.WritePhys(kDramBase + 0x100ULL, 4, sfence_all));
  h.cpu.pc = kDramBase + 0x100ULL;
  prism::RunIrBlock(h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu, h.ir_hooks);
  EXPECT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION));
  EXPECT_EQ(h.cpu.pending_trap.tval, sfence_all);

  // TSR traps SRET in S-mode.
  h.cpu.trap_pending = false;
  ASSERT_TRUE(h.bus.WritePhys(kDramBase + 0x104ULL, 4, 0x10200073U));
  h.cpu.pc = kDramBase + 0x104ULL;
  prism::RunIrBlock(h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu, h.ir_hooks);
  EXPECT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION));
  EXPECT_EQ(h.cpu.pending_trap.tval, 0x10200073U);

  // TW traps WFI in S-mode.
  h.cpu.trap_pending = false;
  h.env.wfi_requested = false;
  ASSERT_TRUE(h.bus.WritePhys(kDramBase + 0x108ULL, 4, 0x10500073U));
  h.cpu.pc = kDramBase + 0x108ULL;
  prism::RunIrBlock(h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu, h.ir_hooks);
  EXPECT_TRUE(h.cpu.trap_pending);
  EXPECT_FALSE(h.env.wfi_requested);
  EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION));
  EXPECT_EQ(h.cpu.pending_trap.tval, 0x10500073U);

  // Writing read-only CSR (`mhartid` from M-mode) traps with IllegalInstruction and `tval ==
  // raw`.
  h.cpu.trap_pending = false;
  h.cpu.priv = PrivMode::MACHINE;
  const uint32_t ro_csr_write = EncodeCsrrw(10, prism::csr::kMhartid, 11);
  ASSERT_TRUE(h.bus.WritePhys(kDramBase + 0x10CULL, 4, ro_csr_write));
  h.cpu.pc = kDramBase + 0x10CULL;
  prism::RunIrBlock(h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu, h.ir_hooks);
  EXPECT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION));
  EXPECT_EQ(h.cpu.pending_trap.tval, ro_csr_write);
}

TEST(TranslatorTbTest, SlowMemoryHelpersAndMmioPrecision) {
  TestHarness h;
  MockMmioDevice mmio;
  constexpr uint64_t kMmioBase = 0x1000'0000ULL;
  ASSERT_TRUE(h.bus.RegisterMmio(kMmioBase, 0x1000ULL, &mmio).IsOk());

  // Load from MMIO and store back via `GuestLoad`/`GuestStore` backed by slow helpers.
  CodeStreamWriter code(h.bus, kDramBase);
  code.Emit32(EncodeI(0, 10, 2U, 11, 0x03U));  // lw x11, 0(x10) (sign-extended!)
  code.Emit32(EncodeS(8, 12, 10, 3U, 0x23U));  // sd x12, 8(x10)
  code.Emit32(EncodeI(0, 15, 3U, 14, 0x03U));  // ld x14, 0(x15) (unmapped fault!)

  h.cpu.pc = kDramBase;
  h.cpu.gpr[10] = kMmioBase;
  h.cpu.gpr[12] = 0xDEAD'BEEF'CAFE'BABEULL;
  h.cpu.gpr[14] = 0x12345678ULL;
  h.cpu.gpr[15] = 0x4000'0000ULL;  // Unmapped physical address.

  IrBlock block = h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc);
  prism::RunIrBlock(block, h.cpu, h.ir_hooks);

  // First two instructions succeeded (observing MMIO + incrementing tlb_misses);
  // third instruction faulted with exact pc and instret == 2.
  EXPECT_EQ(h.cpu.gpr[11], 0x0000'0000'5566'7788ULL);
  EXPECT_EQ(mmio.reg_value, 0xDEAD'BEEF'CAFE'BABEULL);
  EXPECT_EQ(mmio.last_write_offset, 8ULL);
  EXPECT_EQ(mmio.last_write_size, 8U);
  EXPECT_EQ(h.stats.tlb_misses, 3ULL);
  EXPECT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_ACCESS_FAULT));
  EXPECT_EQ(h.cpu.pending_trap.tval, 0x4000'0000ULL);
  EXPECT_EQ(h.cpu.pc, kDramBase + 8ULL);
  EXPECT_EQ(h.cpu.instret, 2ULL);
  EXPECT_EQ(h.cpu.gpr[14], 0x12345678ULL);
}

TEST(TranslatorTbTest, InstretCsrReadsAccurateMidBlock) {
  TestHarness h;
  CodeStreamWriter code(h.bus, kDramBase);
  code.Emit16(EncodeCLi(10, 1));                           // +0 (insns=0)
  code.Emit16(EncodeCLi(11, 2));                           // +2 (insns=1)
  code.Emit32(EncodeCsrrs(12, prism::csr::kInstret, 0));   // +4 (insns=2) -> should read 12
  code.Emit32(EncodeCsrrwi(0, prism::csr::kMinstret, 7));  // +8 (insns=3) -> sets minstret=7

  h.cpu.pc = kDramBase;
  h.cpu.instret = 10ULL;
  h.StepOneTb();

  EXPECT_FALSE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[12], 12ULL);
  EXPECT_EQ(h.cpu.instret, 7ULL);
}

TEST(TranslatorTbTest, MaxTbInsnsLimitNonFirstFetchFaultAndReadOnlyAmoTrap) {
  // 1. max_tb_insns splits straight-line code accurately without dropping or duplicating insns.
  {
    TestHarness h;
    Translator small_tb(h.isa, h.helpers, /*max_tb_insns=*/2);
    CodeStreamWriter code(h.bus, kDramBase);
    code.Emit32(EncodeI(10, 0, 0U, 5, 0x13U));  // addi x5, x0, 10
    code.Emit32(EncodeI(20, 5, 0U, 6, 0x13U));  // addi x6, x5, 20
    code.Emit32(EncodeI(5, 6, 0U, 7, 0x13U));   // addi x7, x6, 5
    code.Emit32(EncodeI(7, 7, 0U, 8, 0x13U));   // addi x8, x7, 7

    h.cpu.pc = kDramBase;
    IrBlock tb1 = small_tb.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc);
    EXPECT_EQ(tb1.guest_insn_count, 2U);
    ASSERT_FALSE(tb1.insts.empty());
    EXPECT_EQ(tb1.insts.back().op, IrOp::EXIT_DIRECT);
    EXPECT_EQ(tb1.insts.back().imm, kDramBase + 8ULL);
    prism::RunIrBlock(tb1, h.cpu, h.ir_hooks);
    EXPECT_EQ(h.cpu.instret, 2ULL);

    IrBlock tb2 = small_tb.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc);
    EXPECT_EQ(tb2.guest_insn_count, 2U);
    prism::RunIrBlock(tb2, h.cpu, h.ir_hooks);
    EXPECT_EQ(h.cpu.gpr[8], 42ULL);
    EXPECT_EQ(h.cpu.instret, 4ULL);
  }

  // 2. Non-first instruction fetch fault ends TB cleanly without speculative trap.
  {
    TestHarness h;
    const uint64_t near_end = kDramBase + kDramSize - 2ULL;
    ASSERT_TRUE(h.bus.WritePhys(near_end, 2, 0x0001U));  // c.nop right before unmapped DRAM end

    IrBlock ok_tb = h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, near_end);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(ok_tb.guest_insn_count, 1U);
    ASSERT_FALSE(ok_tb.insts.empty());
    EXPECT_EQ(ok_tb.insts.back().op, IrOp::EXIT_DIRECT);
    EXPECT_EQ(ok_tb.insts.back().imm, near_end + 2ULL);

    h.cpu.pc = near_end;
    prism::RunIrBlock(ok_tb, h.cpu, h.ir_hooks);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pc, near_end + 2ULL);
    EXPECT_EQ(h.cpu.instret, 1ULL);

    // Next TB starting at unmapped `near_end + 2` raises InstructionAccessFault.
    IrBlock fault_tb = h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc);
    EXPECT_FALSE(h.cpu.trap_pending);
    prism::RunIrBlock(fault_tb, h.cpu, h.ir_hooks);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pending_trap.code,
              static_cast<uint64_t>(ExceptionCode::INSTRUCTION_ACCESS_FAULT));
    EXPECT_EQ(h.cpu.pending_trap.tval, near_end + 2ULL);
  }

  // 3. AMO on a read-only Sv39 page raises StoreAmoPageFault without corrupting memory or PTE.A,
  //    and MRET in S-mode raises IllegalInstruction; MIE write zeroes exec_budget.
  {
    TestHarness h;
    const uint64_t l2_pt = kDramBase + 0x10000ULL;
    const uint64_t l1_pt = kDramBase + 0x11000ULL;
    const uint64_t l0_pt = kDramBase + 0x12000ULL;
    const uint64_t code_va = kDramBase;
    const uint64_t ro_va = kDramBase + 0x3000ULL;

    MapSv394k(h.bus, l2_pt, l1_pt, l0_pt, code_va, code_va,
              kPteV | kPteR | kPteW | kPteX | kPteA | kPteD);
    MapSv394k(h.bus, l2_pt, l1_pt, l0_pt, ro_va, ro_va, kPteV | kPteR);  // Read-only, A=0

    bool ctx_changed = false;
    ASSERT_TRUE(h.csrs.Write(prism::csr::kSatp, h.cpu, MakeSv39Satp(l2_pt), ctx_changed));
    ASSERT_TRUE(h.bus.WritePhys(ro_va, 8, 0x55AAULL));

    CodeStreamWriter code(h.bus, code_va);
    code.Emit32(EncodeAmo(0x00U, false, false, 12, 11, 3U, 10));  // amoadd.d x10, x12, (x11)
    code.Emit32(0x30200073U);                                     // mret (illegal in S-mode)
    code.Emit32(EncodeCsrrs(0, prism::csr::kMie, 13));            // mie write (IRQ recheck)

    h.cpu.priv = PrivMode::SUPERVISOR;
    h.cpu.pc = code_va;
    h.cpu.gpr[10] = 0x9999ULL;
    h.cpu.gpr[11] = ro_va;
    h.cpu.gpr[12] = 1ULL;
    prism::RunIrBlock(h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu,
                      h.ir_hooks);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_PAGE_FAULT));
    EXPECT_EQ(h.cpu.pending_trap.tval, ro_va);
    EXPECT_EQ(h.cpu.gpr[10], 0x9999ULL);

    // PTE A/D bits on `ro_va` remain clear because Store permission failed.
    const uint64_t vpn0 = (ro_va >> 12) & 0x1FFULL;
    uint64_t pte = 0;
    ASSERT_TRUE(h.bus.ReadPhys(l0_pt + vpn0 * 8, 8, pte));
    EXPECT_EQ(pte & (kPteA | kPteD), 0ULL);

    // MRET in S-mode raises IllegalInstruction.
    h.cpu.trap_pending = false;
    h.cpu.pc = code_va + 4ULL;
    prism::RunIrBlock(h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu,
                      h.ir_hooks);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION));
    EXPECT_EQ(h.cpu.pending_trap.tval, 0x30200073U);

    // MIE write in M-mode zeroes exec_budget for dispatcher interrupt re-check.
    h.cpu.trap_pending = false;
    h.cpu.priv = PrivMode::MACHINE;
    h.cpu.pc = code_va + 8ULL;
    h.cpu.gpr[13] = prism::csr::kIrqMtip;
    h.cpu.exec_budget = 50ULL;
    prism::RunIrBlock(h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu,
                      h.ir_hooks);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.exec_budget, 0ULL);
    EXPECT_EQ(h.csrs.Mie() & prism::csr::kIrqMtip, prism::csr::kIrqMtip);
  }
}

TEST(TranslatorTbTest, SstatusSieToggleAndSamePrivSretPreserveTlbAndVaddrCache) {
  TestHarness h;
  constexpr uint64_t kDataPage = kDramBase + 0x3000ULL;
  uint8_t dummy_page[prism::kPageSize]{};

  // Program in S-mode:
  //   +0:  csrrci x0, sstatus, 2     (disable SIE: no TLB flush, no vaddr flush, keeps budget)
  //   +4:  csrrsi x0, sstatus, 2     (enable  SIE: no TLB flush, no vaddr flush, zeroes budget)
  //   +8:  csrrs  x0, sstatus, x10   (set SUM: switches SoftTlb bank, no TLB/vaddr flush, zeroes
  //   budget) +12: sret                      (SPP=S -> S->S return: preserves TLB & vaddr, zeroes
  //   budget)
  CodeStreamWriter code(h.bus, kDramBase);
  code.Emit32(EncodeI(static_cast<int32_t>(prism::csr::kSstatus), 2, 7U, 0, 0x73U));  // csrrci
  code.Emit32(EncodeI(static_cast<int32_t>(prism::csr::kSstatus), 2, 6U, 0, 0x73U));  // csrrsi
  code.Emit32(EncodeCsrrs(0, prism::csr::kSstatus, 10));                              // csrrs SUM
  code.Emit32(0x10200073U);                                                           // sret

  bool changed = false;
  h.cpu.priv = PrivMode::SUPERVISOR;
  h.cpu.pc = kDramBase;
  h.cpu.gpr[10] = prism::csr::kSstatusSum;
  ASSERT_TRUE(h.csrs.Write(prism::csr::kSstatus, h.cpu,
                           prism::csr::kSstatusSie | prism::csr::kSstatusSpp, changed));
  ASSERT_TRUE(h.csrs.Write(prism::csr::kSepc, h.cpu, kDramBase + 0x100ULL, changed));
  h.mmu.SyncActiveTlb(h.cpu, h.csrs);

  // 1. `csrci sstatus, 2` (SIE 1 -> 0): preserves SoftTLB, vaddr cache, and exec_budget.
  h.tlb.InstallRead(kDataPage, dummy_page);
  const int flushes0 = h.vaddr_cache_flushes;
  h.cpu.exec_budget = 100;
  h.StepOneTb();
  EXPECT_EQ(h.tlb.EntryFor(kDataPage).read_tag, kDataPage);
  EXPECT_EQ(h.vaddr_cache_flushes, flushes0);
  EXPECT_EQ(h.cpu.exec_budget, 100);

  // 2. `csrsi sstatus, 2` (SIE 0 -> 1): preserves SoftTLB & vaddr cache, zeroes exec_budget.
  h.cpu.exec_budget = 100;
  h.StepOneTb();
  EXPECT_EQ(h.tlb.EntryFor(kDataPage).read_tag, kDataPage);
  EXPECT_EQ(h.vaddr_cache_flushes, flushes0);
  EXPECT_EQ(h.cpu.exec_budget, 0);

  // 3. `csrs sstatus, SUM`: with 4-bank `SoftTlb`, toggling `SUM` never affects
  //    instruction fetches (no vaddr cache flush) and switches banks cleanly
  //    while zeroing `exec_budget` so `Arm64Trampoline::Enter` reloads `x21`.
  h.cpu.exec_budget = 100;
  h.StepOneTb();
  EXPECT_EQ(h.tlb.EntryFor(kDataPage).read_tag, kDataPage);
  EXPECT_EQ(h.vaddr_cache_flushes, flushes0);
  EXPECT_EQ(h.cpu.exec_budget, 0);

  // 4. Same-privilege `sret` (S -> S): preserves SoftTLB & vaddr cache, zeroes exec_budget.
  // Sync MMU's cached TLB context for `SUM == 1` before installing the probe entry.
  uint64_t ignored_fetch = 0;
  ASSERT_TRUE(h.mmu.Fetch(h.cpu, h.csrs, h.cpu.pc, 4, ignored_fetch));
  h.tlb.InstallRead(kDataPage, dummy_page);
  const int flushes_before_sret = h.vaddr_cache_flushes;
  h.cpu.exec_budget = 100;
  h.StepOneTb();
  EXPECT_EQ(h.cpu.priv, PrivMode::SUPERVISOR);
  EXPECT_EQ(h.cpu.pc, kDramBase + 0x100ULL);
  EXPECT_EQ(h.tlb.EntryFor(kDataPage).read_tag, kDataPage);
  EXPECT_EQ(h.vaddr_cache_flushes, flushes_before_sret);
  EXPECT_EQ(h.cpu.exec_budget, 0);
}

TEST(TranslatorTbTest, TruncatesBeforeBreakpointAndRespectsMaxInsnsOverride) {
  TestHarness h;

  // Straight-line block of four 32-bit `addi` instructions followed by `ebreak`.
  CodeStreamWriter code(h.bus, kDramBase);
  code.Emit32(EncodeI(1, 10, 0U, 10, 0x13U));  // +0:  addi x10, x10, 1
  code.Emit32(EncodeI(2, 10, 0U, 10, 0x13U));  // +4:  addi x10, x10, 2
  code.Emit32(EncodeI(4, 10, 0U, 10, 0x13U));  // +8:  addi x10, x10, 4
  code.Emit32(EncodeI(8, 10, 0U, 10, 0x13U));  // +12: addi x10, x10, 8
  code.Emit32(0x00100073U);                    // +16: ebreak

  // 1. Breakpoint at `+8` truncates a TB starting at `+0` to 2 instructions ending at `+8`.
  const std::unordered_set<prism::Addr> bp_mid{kDramBase + 8ULL};
  const IrBlock truncated =
      h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, kDramBase, &bp_mid, 0U);
  EXPECT_EQ(truncated.guest_insn_count, 2U);
  ASSERT_FALSE(truncated.insts.empty());
  EXPECT_EQ(truncated.insts.back().op, IrOp::EXIT_DIRECT);
  EXPECT_EQ(truncated.insts.back().imm, kDramBase + 8ULL);

  // 2. Breakpoint at `start_pc` itself still translates instruction #0 (used for step-over),
  //    and `max_insns_override = 1` caps the block to exactly 1 instruction.
  const std::unordered_set<prism::Addr> bp_start{kDramBase};
  const IrBlock step_over =
      h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, kDramBase, &bp_start, 1U);
  EXPECT_EQ(step_over.guest_insn_count, 1U);
  ASSERT_FALSE(step_over.insts.empty());
  EXPECT_EQ(step_over.insts.back().op, IrOp::EXIT_DIRECT);
  EXPECT_EQ(step_over.insts.back().imm, kDramBase + 4ULL);

  // 3. `max_insns_override = 1` without breakpoints also produces a single-instruction TB.
  const IrBlock single_step =
      h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, kDramBase, nullptr, 1U);
  EXPECT_EQ(single_step.guest_insn_count, 1U);
  ASSERT_FALSE(single_step.insts.empty());
  EXPECT_EQ(single_step.insts.back().op, IrOp::EXIT_DIRECT);
  EXPECT_EQ(single_step.insts.back().imm, kDramBase + 4ULL);
}

TEST(TranslatorTbTest, LrScCasDetectsExternalMemoryModificationAndAmoUsesHostAtomics) {
  // 1. LR.D followed by an external DRAM modification (simulating a remote hart)
  //    must cause SC.D to fail (`rd == 1`) and preserve the external write.
  {
    TestHarness h;
    h.env.bus = &h.bus;
    const uint64_t target_addr = kDramBase + 0x4000ULL;
    ASSERT_TRUE(h.bus.WritePhys(target_addr, 8, 100ULL));

    const uint64_t lr_arg =
        prism::PackAmoArg(prism::AmoOp::LR, MemWidth::U64, /*aq=*/true, /*rl=*/false, 0);
    const uint64_t sc_arg =
        prism::PackAmoArg(prism::AmoOp::SC, MemWidth::U64, /*aq=*/false, /*rl=*/true, 1);

    const uint64_t loaded = prism::HelperLr(&h.cpu, lr_arg, target_addr, kDramBase, 0ULL);
    ASSERT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(loaded, 100ULL);
    EXPECT_TRUE(h.cpu.reservation_valid);

    // Remote hart mutates the reserved word behind our back.
    ASSERT_TRUE(h.bus.WritePhys(target_addr, 8, 250ULL));

    // SC.D must detect the changed word via hardware CAS, return 1, and preserve 250.
    const uint64_t sc_status =
        prism::HelperSc(&h.cpu, sc_arg, target_addr, 999ULL, kDramBase + 4ULL);
    ASSERT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(sc_status, 1ULL);
    EXPECT_FALSE(h.cpu.reservation_valid);

    uint64_t final_val = 0;
    ASSERT_TRUE(h.bus.ReadPhys(target_addr, 8, final_val));
    EXPECT_EQ(final_val, 250ULL);
  }

  // 2. Concurrent 4-thread `HelperAmo(ADD)` on shared DRAM must produce exact sum.
  {
    AddressSpace bus(kDramBase, kDramSize);
    const uint64_t counter_addr = kDramBase + 0x4080ULL;
    ASSERT_TRUE(bus.WritePhys(counter_addr, 8, 0ULL));

    constexpr size_t kNumThreads = 4U;
    constexpr uint64_t kItersPerThread = 10000ULL;
    std::atomic<bool> start{false};
    std::atomic<bool> any_trap{false};
    std::vector<std::thread> threads;
    threads.reserve(kNumThreads);

    for (size_t t = 0; t < kNumThreads; ++t) {
      threads.emplace_back([&]() {
        SoftTlb tlb;
        Mmu mmu(bus, tlb, {}, /*smp_mode=*/true);
        CsrBank csrs(MakePhase1Isa());
        CpuState cpu{};
        cpu.priv = PrivMode::MACHINE;
        RuntimeEnv env{};
        env.csrs = &csrs;
        env.mmu = &mmu;
        env.tlb = &tlb;
        env.bus = &bus;
        cpu.machine_ptr = &env;

        const uint64_t add_arg =
            prism::PackAmoArg(prism::AmoOp::ADD, MemWidth::U64, /*aq=*/true, /*rl=*/true, 0);

        while (!start.load(std::memory_order_acquire)) {
        }

        for (uint64_t i = 0; i < kItersPerThread; ++i) {
          (void)prism::HelperAmo(&cpu, add_arg, counter_addr, 1ULL, kDramBase);
          if (cpu.trap_pending) {
            any_trap.store(true);
            return;
          }
        }
      });
    }

    start.store(true, std::memory_order_release);
    for (std::thread& th : threads) {
      th.join();
    }

    EXPECT_FALSE(any_trap.load());
    uint64_t final_sum = 0;
    ASSERT_TRUE(bus.ReadPhys(counter_addr, 8, final_sum));
    EXPECT_EQ(final_sum, kNumThreads * kItersPerThread);
  }
}

TEST(TranslatorTbTest, NonPageAlignedDramBoundaryFallbackForRvcAndRv32Fetch) {
  // Synthetic 64-byte DRAM: offset `62` (`0x3E`) is non-straddling (`<= 0xFFC`),
  // so `TranslateBlock` attempts a 4-byte `FetchNoTrap` first, fails past the
  // end of DRAM, and falls back to 2-byte parcel fetch.
  AddressSpace bus(kDramBase, 64U);
  SoftTlb tlb;
  Mmu mmu(bus, tlb, {});
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  Translator translator(MakePhase1Isa(), prism::MakeDefaultRuntimeHelpers(), /*max_tb_insns=*/8);

  const uint64_t tail_pc = kDramBase + 62ULL;

  // 1. Trailing 16-bit RVC instruction (`c.addi x10, 5` -> 0x0515) must translate
  //    cleanly without mutating `cpu` or raising a spurious 4-byte access fault.
  ASSERT_TRUE(bus.WritePhys(tail_pc, 2, 0x0515ULL));
  const prism::IrBlock rvc_block = translator.TranslateBlock(cpu, csrs, mmu, tail_pc);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(rvc_block.guest_insn_count, 1U);

  prism::RunIrBlock(rvc_block, cpu, prism::IrRuntimeHooks{});
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(cpu.gpr[10], 5ULL);
  EXPECT_EQ(cpu.pc, tail_pc + 2ULL);

  // 2. Trailing 32-bit instruction prefix (`lo16` bits [1:0] == 0b11) at `tail_pc`
  //    must fault on the upper parcel with exact `tval == tail_pc + 2`.
  ASSERT_TRUE(bus.WritePhys(tail_pc, 2, 0x0013ULL));
  const prism::IrBlock rv32_fault_block = translator.TranslateBlock(cpu, csrs, mmu, tail_pc);
  EXPECT_FALSE(cpu.trap_pending);

  cpu.pc = tail_pc;
  prism::RunIrBlock(rv32_fault_block, cpu, prism::IrRuntimeHooks{});
  ASSERT_TRUE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::INSTRUCTION_ACCESS_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, tail_pc + 2ULL);
}

}  // namespace
