// =============================================================================
// tests/diff/test_ir_vs_jit.cpp — IR Interpreter vs Host JIT Differential Tests
// =============================================================================
//
// Translates identical RISC-V RV64GC/Zicsr/Privileged programs (and high
// register-pressure synthetic `IrBlock`s) and executes them under BOTH the
// reference `IrInterpreter` (`RunIrBlock`) and the active host JIT backend
// (`Arm64Backend` or `X86_64Backend`) + shared `JitTrampoline`, asserting
// bit-identical:
//   - All 32 guest GPRs (`cpu.gpr[0..31]`), FPRs (`cpu.fpr[0..31]`), `fcsr`,
//     `cpu.pc`, `cpu.priv`, `cpu.instret`
//   - Trap state (`cpu.trap_pending`, `cpu.pending_trap`)
//   - Atomic reservation state (`reservation_valid`, `reservation_paddr`)
//   - Entire guest DRAM contents
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/mmio_device.hpp"
#include "core/runtime_helpers.hpp"
#include "core/stats.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "debug/disassembler.hpp"
#include "frontend/translator.hpp"
#include "ir/ir_block.hpp"
#include "ir/ir_builder.hpp"
#include "ir/ir_interpreter.hpp"
#include "ir/ir_op.hpp"
#include "ir/ir_optimizer.hpp"
#include "ir/ir_verifier.hpp"
#include "jit/code_cache.hpp"
#if defined(PRISM_HOST_ARM64)
#include "jit/arm64/arm64_backend.hpp"
#elif defined(PRISM_HOST_X86_64)
#include "jit/x86_64/x86_64_backend.hpp"
#endif
#include "jit/jit_backend.hpp"
#include "jit/jit_target.hpp"
#include "jit/jit_trampoline.hpp"
#include "jit/reg_alloc.hpp"
#include "jit/target_reg_info.hpp"
#include "jit/tb_cache.hpp"
#include "mmu/address_space.hpp"
#include "mmu/mmu.hpp"
#include "mmu/soft_tlb.hpp"

namespace {

using prism::Addr;
using prism::AddressSpace;
using prism::CodeCache;
using prism::CompiledTb;
using prism::CondCode;
using prism::CpuState;
using prism::CsrBank;
using prism::Device;
using prism::Disassembler;
using prism::ExceptionCode;
using prism::ExecStats;
using prism::IrBlock;
using prism::IrBuilder;
using prism::IrOp;
using prism::IrRuntimeHooks;
using prism::IrTemp;
using prism::IsaConfig;
using prism::JitBackend;
using prism::JitBackendOptions;
using prism::JitExitReason;
using prism::JitTrampoline;
using prism::MemWidth;
using prism::Mmu;
using prism::PrivMode;
using prism::RegAllocResult;
using prism::RegIdx;
using prism::RuntimeEnv;
using prism::RuntimeHelperTable;
using prism::SoftTlb;
using prism::TargetRegInfo;
using prism::Translator;

constexpr uint32_t kDefaultSpillFrameBytes = 512U;

TargetRegInfo HostTargetRegInfo() {
#if defined(PRISM_HOST_ARM64)
  return prism::MakeArm64TargetRegInfo();
#elif defined(PRISM_HOST_X86_64)
  return prism::MakeX86_64TargetRegInfo();
#else
#error "Unsupported host architecture for prism_diff_tests"
#endif
}

constexpr Addr kDramBase = 0x8000'0000ULL;
constexpr size_t kDramSize = 256ULL * 1024ULL;
constexpr Addr kMmioBase = 0x1000'0000ULL;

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

// Compact RVC encoders.
constexpr uint16_t EncodeCNop() {
  return 0x0001U;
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

constexpr uint16_t EncodeCAddi16sp(int nzimm) {
  const uint32_t u = static_cast<uint32_t>(nzimm);
  return static_cast<uint16_t>((0b011U << 13) | (((u >> 9) & 1U) << 12) | (2U << 7) |
                               (((u >> 4) & 1U) << 6) | (((u >> 6) & 1U) << 5) |
                               (((u >> 7) & 0x3U) << 3) | (((u >> 5) & 1U) << 2) | 0b01U);
}

constexpr uint16_t EncodeCMv(RegIdx rd, RegIdx rs2) {
  return static_cast<uint16_t>((0b100U << 13) | (0U << 12) | ((uint32_t{rd} & 0x1FU) << 7) |
                               ((uint32_t{rs2} & 0x1FU) << 2) | 0b10U);
}

constexpr uint16_t EncodeCAdd(RegIdx rd, RegIdx rs2) {
  return static_cast<uint16_t>((0b100U << 13) | (1U << 12) | ((uint32_t{rd} & 0x1FU) << 7) |
                               ((uint32_t{rs2} & 0x1FU) << 2) | 0b10U);
}

constexpr uint16_t EncodeCSub(RegIdx rd, RegIdx rs2) {
  const uint16_t rdp = static_cast<uint16_t>((rd - 8U) & 0x7U);
  const uint16_t rs2p = static_cast<uint16_t>((rs2 - 8U) & 0x7U);
  return static_cast<uint16_t>((0b100U << 13) | (0U << 12) | (0b11U << 10) | (rdp << 7) |
                               (0b00U << 5) | (rs2p << 2) | 0b01U);
}

constexpr uint16_t EncodeCLdsp(RegIdx rd, uint32_t uimm) {
  return static_cast<uint16_t>((0b011U << 13) | (((uimm >> 5) & 1U) << 12) |
                               ((uint32_t{rd} & 0x1FU) << 7) | (((uimm >> 3) & 0x3U) << 5) |
                               (((uimm >> 6) & 0x7U) << 2) | 0b10U);
}

constexpr uint16_t EncodeCSdsp(RegIdx rs2, uint32_t uimm) {
  return static_cast<uint16_t>((0b111U << 13) | (((uimm >> 3) & 0x7U) << 10) |
                               (((uimm >> 6) & 0x7U) << 7) | ((uint32_t{rs2} & 0x1FU) << 2) |
                               0b10U);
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

constexpr uint16_t EncodeCJr(RegIdx rs1) {
  return static_cast<uint16_t>((0b100U << 13) | (0U << 12) | ((uint32_t{rs1} & 0x1FU) << 7) |
                               0b10U);
}

constexpr uint16_t EncodeCJalr(RegIdx rs1) {
  return static_cast<uint16_t>((0b100U << 13) | (1U << 12) | ((uint32_t{rs1} & 0x1FU) << 7) |
                               0b10U);
}

void PushU16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
}

void PushU32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
}

void MapSv394k(AddressSpace& bus, uint64_t l2_pt, uint64_t l1_pt, uint64_t l0_pt, uint64_t vaddr,
               uint64_t paddr, uint64_t leaf_flags) {
  const uint64_t vpn2 = (vaddr >> 30) & 0x1FFULL;
  const uint64_t vpn1 = (vaddr >> 21) & 0x1FFULL;
  const uint64_t vpn0 = (vaddr >> 12) & 0x1FFULL;

  ASSERT_TRUE(bus.WritePhys(l2_pt + vpn2 * 8, 8, MakePte(l1_pt, kPteV)));
  ASSERT_TRUE(bus.WritePhys(l1_pt + vpn1 * 8, 8, MakePte(l0_pt, kPteV)));
  ASSERT_TRUE(bus.WritePhys(l0_pt + vpn0 * 8, 8, MakePte(paddr, leaf_flags)));
}

class MockMmioDevice final : public Device {
 public:
  uint64_t Read(uint64_t offset, uint8_t size) override {
    reads.push_back({offset, size});
    uint64_t val = 0;
    const size_t idx = static_cast<size_t>(offset % 64);
    std::memcpy(&val, regs.data() + idx, std::min<size_t>(size, 64 - idx));
    return val;
  }

  void Write(uint64_t offset, uint8_t size, uint64_t value) override {
    writes.push_back({offset, size, value});
    const size_t idx = static_cast<size_t>(offset % 64);
    std::memcpy(regs.data() + idx, &value, std::min<size_t>(size, 64 - idx));
  }

  struct ReadOp {
    uint64_t offset = 0;
    uint8_t size = 0;
    bool operator==(const ReadOp&) const = default;
  };
  struct WriteOp {
    uint64_t offset = 0;
    uint8_t size = 0;
    uint64_t value = 0;
    bool operator==(const WriteOp&) const = default;
  };

  std::array<uint8_t, 64> regs{};
  std::vector<ReadOp> reads;
  std::vector<WriteOp> writes;
};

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

// Isolated emulator instance supporting either IR-interpreter or host JIT execution.
struct ExecEnv {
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
  const JitTrampoline& trampoline = *prism::GetSharedHostTrampoline().Value();
  CodeCache code_cache = CodeCache::Create(4ULL * 1024ULL * 1024ULL).Value();
  std::unique_ptr<JitBackend> backend_ptr =
      prism::CreateHostJitBackend(trampoline, helpers).Value();
  JitBackend& backend = *backend_ptr;
  int vaddr_flushes = 0;

  explicit ExecEnv(IsaConfig cfg_isa = MakePhase1Isa()) : isa(cfg_isa) {
    env.csrs = &csrs;
    env.mmu = &mmu;
    env.tlb = &tlb;
    env.stats = &stats;
    env.on_flush_vaddr_cache = [this]() { ++vaddr_flushes; };
    cpu.machine_ptr = &env;
    cpu.tlb_ptr = tlb.Data();
    cpu.priv = PrivMode::MACHINE;
  }

  void WriteBytes(Addr paddr, const std::vector<uint8_t>& bytes) {
    uint8_t* dst = bus.DramHostPtr(paddr, bytes.size());
    ASSERT_NE(dst, nullptr);
    std::memcpy(dst, bytes.data(), bytes.size());
  }

  void StepIrTb(bool pcrel = false) {
    IrBlock block = translator.TranslateBlock(cpu, csrs, mmu, cpu.pc, nullptr, 0U, pcrel);
    prism::RunIrBlock(block, cpu, ir_hooks);
  }

  CompiledTb StepJitTb(uint64_t budget = 1000, bool pcrel = false) {
    cpu.exec_budget = budget;
    // Mirror `JitExecutionEngine::RunSlice` by synchronizing `cpu.tlb_ptr` to
    // the active `(priv, satp, sstatus.SUM)` bank before entering the trampoline
    // so `x21` starts aligned with `cpu.tlb_ptr` after direct test mutations.
    mmu.SyncActiveTlb(cpu, csrs);
    IrBlock block = translator.TranslateBlock(cpu, csrs, mmu, cpu.pc, nullptr, 0U, pcrel);
    auto tb_res = backend.Compile(block, code_cache);
    EXPECT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
    if (!tb_res.IsOk()) {
      return CompiledTb{};
    }
    CompiledTb tb = tb_res.Value();
    EXPECT_NE(tb.entry, nullptr);
    EXPECT_TRUE(trampoline.Enter(cpu, tb.entry).IsOk());
    return tb;
  }
};

void AssertStatesIdentical(const ExecEnv& ir_env, const ExecEnv& jit_env, const char* context) {
  for (size_t r = 0; r < prism::kNumGprs; ++r) {
    EXPECT_EQ(jit_env.cpu.gpr[r], ir_env.cpu.gpr[r]) << context << " gpr[" << r << "]";
  }
  for (size_t r = 0; r < prism::kNumFprs; ++r) {
    EXPECT_EQ(jit_env.cpu.fpr[r], ir_env.cpu.fpr[r]) << context << " fpr[" << r << "]";
  }
  EXPECT_EQ(jit_env.cpu.fcsr, ir_env.cpu.fcsr) << context << " fcsr";
  EXPECT_EQ(jit_env.csrs.Mstatus(), ir_env.csrs.Mstatus()) << context << " mstatus";
  EXPECT_EQ(jit_env.cpu.pc, ir_env.cpu.pc) << context << " pc";
  EXPECT_EQ(jit_env.cpu.priv, ir_env.cpu.priv) << context << " priv";
  EXPECT_EQ(jit_env.cpu.instret, ir_env.cpu.instret) << context << " instret";
  EXPECT_EQ(jit_env.cpu.trap_pending, ir_env.cpu.trap_pending) << context << " trap_pending";
  EXPECT_EQ(jit_env.cpu.pending_trap.is_interrupt, ir_env.cpu.pending_trap.is_interrupt)
      << context << " pending_trap.is_interrupt";
  EXPECT_EQ(jit_env.cpu.pending_trap.code, ir_env.cpu.pending_trap.code)
      << context << " pending_trap.code";
  EXPECT_EQ(jit_env.cpu.pending_trap.tval, ir_env.cpu.pending_trap.tval)
      << context << " pending_trap.tval";
  EXPECT_EQ(jit_env.cpu.reservation_valid, ir_env.cpu.reservation_valid)
      << context << " reservation_valid";
  EXPECT_EQ(jit_env.cpu.reservation_paddr, ir_env.cpu.reservation_paddr)
      << context << " reservation_paddr";

  const uint8_t* ir_dram = ir_env.bus.DramHostPtr(kDramBase, kDramSize);
  const uint8_t* jit_dram = jit_env.bus.DramHostPtr(kDramBase, kDramSize);
  ASSERT_NE(ir_dram, nullptr);
  ASSERT_NE(jit_dram, nullptr);
  EXPECT_EQ(std::memcmp(jit_dram, ir_dram, kDramSize), 0) << context << " DRAM mismatch";
}

// Translates and runs `rv64_program_bytes` step-by-step under BOTH `IrInterpreter`
// and `Arm64Backend` JIT until `trap_pending` or `max_tbs` is reached.
struct DiffResult {
  uint32_t tbs_run = 0;
  std::vector<CompiledTb> compiled_tbs;
};

DiffResult RunAndCompare(const std::vector<uint8_t>& rv64_program_bytes,
                         const CpuState& initial_cpu,
                         const std::function<void(ExecEnv&)>& ram_setup = {},
                         uint32_t max_tbs = 256, bool stop_on_trap = true,
                         IsaConfig cfg_isa = MakePhase1Isa()) {
  ExecEnv ir_env(cfg_isa);
  ExecEnv jit_env(cfg_isa);

  ir_env.cpu = initial_cpu;
  ir_env.cpu.machine_ptr = &ir_env.env;
  ir_env.cpu.tlb_ptr = ir_env.tlb.Data();

  jit_env.cpu = initial_cpu;
  jit_env.cpu.machine_ptr = &jit_env.env;
  jit_env.cpu.tlb_ptr = jit_env.tlb.Data();

  if (!rv64_program_bytes.empty()) {
    ir_env.WriteBytes(initial_cpu.pc, rv64_program_bytes);
    jit_env.WriteBytes(initial_cpu.pc, rv64_program_bytes);
  }
  if (ram_setup) {
    ram_setup(ir_env);
    ram_setup(jit_env);
  }

  DiffResult result{};
  for (uint32_t step = 0; step < max_tbs; ++step) {
    ir_env.StepIrTb();
    result.compiled_tbs.push_back(jit_env.StepJitTb(1000));
    ++result.tbs_run;

    AssertStatesIdentical(ir_env, jit_env, ("step " + std::to_string(step)).c_str());

    if (ir_env.cpu.trap_pending) {
      if (stop_on_trap) {
        break;
      }
      prism::TakeTrap(ir_env.cpu, ir_env.csrs, ir_env.cpu.pending_trap);
      prism::TakeTrap(jit_env.cpu, jit_env.csrs, jit_env.cpu.pending_trap);
    }
  }
  return result;
}

TEST(IrVsJitDiffTest, Rv64iAluShiftsWopsBranchesJumpsAndRvc) {
  // Exercise RV64I arithmetic, shifts (including >=64 & 5-bit W shifts),
  // 32-bit W sign-extension, all 6 branch predicates, JAL/JALR (rd==rs1 & odd target),
  // all 7 load/store widths, and a multi-TB RVI+RVC loop summing 1..20.
  std::vector<uint8_t> prog;
  // +0:   lui x5, 0x80000           (x5 = 0xFFFF_FFFF_8000_0000)
  PushU32(prog, EncodeU(0x80000U, 5, 0x37U));
  // +4:   auipc x6, 0               (x6 = kDramBase + 4)
  PushU32(prog, EncodeU(0x00000U, 6, 0x17U));
  // +8:   addiw x7, x5, 0x123       (x7 = 0xFFFF_FFFF_8000_0123)
  PushU32(prog, EncodeI(0x123, 5, 0U, 7, 0x1BU));
  // +12:  slli x8, x7, 65           (6-bit mask -> shift by 1)
  PushU32(prog, EncodeI(1, 7, 1U, 8, 0x13U));
  // +16:  addi x9, x0, 33           (shift amt = 33 -> W-ops mask to 1, 64-bit to 33)
  PushU32(prog, EncodeI(33, 0, 0U, 9, 0x13U));
  // +20:  sllw x10, x7, x9          (32-bit shift by (33 & 31 = 1), sign-extended!)
  PushU32(prog, EncodeR(0x00U, 9, 7, 1U, 10, 0x3BU));
  // +24:  srlw x11, x7, x9          (32-bit logical shift by 1 -> 0x40000091)
  PushU32(prog, EncodeR(0x00U, 9, 7, 5U, 11, 0x3BU));
  // +28:  sraw x12, x7, x9          (32-bit arithmetic shift by 1 -> 0xFFFFFFFF_C0000091)
  PushU32(prog, EncodeR(0x20U, 9, 7, 5U, 12, 0x3BU));
  // +32:  srl x13, x7, x9           (64-bit logical shift by 33)
  PushU32(prog, EncodeR(0x00U, 9, 7, 5U, 13, 0x33U));
  // +36:  sra x14, x7, x9           (64-bit arithmetic shift by 33)
  PushU32(prog, EncodeR(0x20U, 9, 7, 5U, 14, 0x33U));
  // +40:  slt x15, x7, x11          (signed: neg < pos -> 1)
  PushU32(prog, EncodeR(0x00U, 11, 7, 2U, 15, 0x33U));
  // +44:  sltu x16, x7, x11         (unsigned: 0xFFFF... > 0x4000... -> 0)
  PushU32(prog, EncodeR(0x00U, 11, 7, 3U, 16, 0x33U));
  // +48:  xor x17, x7, x11
  PushU32(prog, EncodeR(0x00U, 11, 7, 4U, 17, 0x33U));
  // +52:  or x18, x17, x12
  PushU32(prog, EncodeR(0x00U, 12, 17, 6U, 18, 0x33U));
  // +56:  and x19, x18, x7
  PushU32(prog, EncodeR(0x00U, 7, 18, 7U, 19, 0x33U));
  // +60:  addw x20, x7, x11
  PushU32(prog, EncodeR(0x00U, 11, 7, 0U, 20, 0x3BU));
  // +64:  subw x21, x11, x7
  PushU32(prog, EncodeR(0x20U, 7, 11, 0U, 21, 0x3BU));

  // Load & store all widths using `x22 = kDramBase + 0x2000` (note: `lui 0x80002`
  // sign-extends to `0xFFFF_FFFF_8000_2000` on RV64, so compute relative to `x6`).
  // +68:  addi x22, x6, 0x7FC       (kDramBase + 4 + 0x7FC = kDramBase + 0x800)
  PushU32(prog, EncodeI(0x7FC, 6, 0U, 22, 0x13U));
  // +72:  sd x7, 0(x22)
  PushU32(prog, EncodeS(0, 7, 22, 3U, 0x23U));
  // +76:  sw x12, 8(x22)
  PushU32(prog, EncodeS(8, 12, 22, 2U, 0x23U));
  // +80:  sh x7, 12(x22)
  PushU32(prog, EncodeS(12, 7, 22, 1U, 0x23U));
  // +84:  sb x7, 14(x22)
  PushU32(prog, EncodeS(14, 7, 22, 0U, 0x23U));
  // +88:  lb x23, 14(x22)
  PushU32(prog, EncodeI(14, 22, 0U, 23, 0x03U));
  // +92:  lbu x24, 14(x22)
  PushU32(prog, EncodeI(14, 22, 4U, 24, 0x03U));
  // +96:  lh x25, 12(x22)
  PushU32(prog, EncodeI(12, 22, 1U, 25, 0x03U));
  // +100: lhu x26, 12(x22)
  PushU32(prog, EncodeI(12, 22, 5U, 26, 0x03U));
  // +104: lw x27, 8(x22)
  PushU32(prog, EncodeI(8, 22, 2U, 27, 0x03U));
  // +108: lwu x28, 8(x22)
  PushU32(prog, EncodeI(8, 22, 6U, 28, 0x03U));
  // +112: ld x29, 0(x22)
  PushU32(prog, EncodeI(0, 22, 3U, 29, 0x03U));

  // Exercise all 6 RV64I conditional branches (`beq`, `bne`, `blt`, `bge`, `bltu`, `bgeu`).
  // +116: beq x7, x7, +8 (taken -> +124)
  PushU32(prog, EncodeB(8, 7, 7, 0U, 0x63U));
  // +120: addi x23, x0, 1 (skipped)
  PushU32(prog, EncodeI(1, 0, 0U, 23, 0x13U));
  // +124: bne x7, x7, +8 (not taken -> +128)
  PushU32(prog, EncodeB(8, 7, 7, 1U, 0x63U));
  // +128: blt x7, x11, +8 (taken: signed neg < pos -> +136)
  PushU32(prog, EncodeB(8, 11, 7, 4U, 0x63U));
  // +132: addi x24, x0, 1 (skipped)
  PushU32(prog, EncodeI(1, 0, 0U, 24, 0x13U));
  // +136: bge x11, x7, +8 (taken: pos >= neg -> +144)
  PushU32(prog, EncodeB(8, 7, 11, 5U, 0x63U));
  // +140: addi x25, x0, 1 (skipped)
  PushU32(prog, EncodeI(1, 0, 0U, 25, 0x13U));
  // +144: bltu x11, x7, +8 (taken: 0x4000... < 0xFFFF... -> +152)
  PushU32(prog, EncodeB(8, 7, 11, 6U, 0x63U));
  // +148: addi x26, x0, 1 (skipped)
  PushU32(prog, EncodeI(1, 0, 0U, 26, 0x13U));
  // +152: bgeu x7, x11, +8 (taken: 0xFFFF... >= 0x4000... -> +160)
  PushU32(prog, EncodeB(8, 11, 7, 7U, 0x63U));
  // +156: addi x27, x0, 1 (skipped)
  PushU32(prog, EncodeI(1, 0, 0U, 27, 0x13U));

  // RVC stack + compressed arithmetic + loop + JAL/JALR/C.JR/C.JALR (clearing bit 0 & rd == rs1).
  // +160: c.addi16sp -32 (x2 = sp)
  PushU16(prog, EncodeCAddi16sp(-32));
  // +162: c.sdsp x29, 8(sp)
  PushU16(prog, EncodeCSdsp(29, 8));
  // +164: c.ldsp x30, 8(sp)
  PushU16(prog, EncodeCLdsp(30, 8));
  // +166: c.mv x8, x30
  PushU16(prog, EncodeCMv(8, 30));
  // +168: c.sub x8, x9
  PushU16(prog, EncodeCSub(8, 9));
  // +170: c.nop
  PushU16(prog, EncodeCNop());
  // +172: c.li x10, 0      (sum)
  PushU16(prog, EncodeCLi(10, 0));
  // +174: c.li x11, 20     (n)
  PushU16(prog, EncodeCLi(11, 20));
  // +176: c.add x10, x11   <-- loop head
  PushU16(prog, EncodeCAdd(10, 11));
  // +178: c.addi x11, -1
  PushU16(prog, EncodeCAddi(11, -1));
  // +180: c.bnez x11, -4   (back to +176)
  PushU16(prog, EncodeCBnez(11, -4));
  // +182: c.j +4           (to +186)
  PushU16(prog, EncodeCJ(4));
  // +184: c.addi x10, 99   (skipped!)
  PushU16(prog, EncodeCAddi(10, 99));
  // +186: jal x1, +12      (jumps to +198, x1 = kDramBase + 190)
  PushU32(prog, EncodeJ(12, 1, 0x6FU));
  // +190: c.mv x5, x1      (save return pc)
  PushU16(prog, EncodeCMv(5, 1));
  // +192: c.addi x5, 2     (skip over c.jalr below -> +194? wait: +190+4=+194)
  // Actually let's jump to +194 (`ecall`) cleanly:
  // +190: jal x0, +4       -> +194 (ecall)
  prog.resize(prog.size() - 2);  // replace c.mv above
  PushU32(prog, EncodeJ(4, 0, 0x6FU));
  // +194: ecall            (halt target!)
  PushU32(prog, 0x00000073U);
  // +198: addi x31, x1, 1  (odd target address!)
  PushU32(prog, EncodeI(1, 1, 0U, 31, 0x13U));
  // +202: jalr x31, -1(x31) (rd == rs1! jumps to x1 = +190 -> +194 ecall)
  // Wait: let's also chain through c.jalr + c.jr!
  // +202: addi x4, x6, 206 (target = kDramBase + 210: `auipc x6, 0` was at +4, so x6 + 206 =
  // +210!)
  prog.resize(prog.size() - 4);
  PushU32(prog, EncodeI(1, 1, 0U, 31, 0x13U));  // +198: addi x31, x1, 1
  prog.resize(prog.size() - 4);
  // Let's keep offsets crystal clear with labels or explicit math:
  // +198: addi x4, x6, 210 (kDramBase + 4 + 210 = kDramBase + 214)
  PushU32(prog, EncodeI(210, 6, 0U, 4, 0x13U));
  // +202: c.jalr x4        (calls +214, x1 = +204)
  PushU16(prog, EncodeCJalr(4));
  // +204: addi x31, x1, 1  (odd target pointing back to +190 + 1 -> wait: x1 here is +204; let's
  // target +194) Compute x31 = x6 + 191 (kDramBase + 4 + 191 = kDramBase + 195, odd! -1 -> +194
  // ecall)
  PushU32(prog, EncodeI(191, 6, 0U, 31, 0x13U));
  // +208: jalr x31, -1(x31) (rd == rs1! jumps to +194 ecall)
  PushU32(prog, EncodeI(-1, 31, 0U, 31, 0x67U));
  // +212: c.nop            (alignment filler)
  PushU16(prog, EncodeCNop());
  // +214: c.addi x10, 5    (inside c.jalr callee!)
  PushU16(prog, EncodeCAddi(10, 5));
  // +216: c.jr x1          (returns to +204!)
  PushU16(prog, EncodeCJr(1));

  CpuState init{};
  init.pc = kDramBase;
  init.gpr[2] = kDramBase + 0x4000ULL;

  const DiffResult res = RunAndCompare(prog, init, {}, /*max_tbs=*/128);
  EXPECT_GT(res.tbs_run, 20U);
}

TEST(IrVsJitDiffTest, Rv64mEdgeCasesReviewFocus4) {
  struct DivRemInput {
    uint64_t a;
    uint64_t b;
  };
  const std::vector<DivRemInput> inputs = {
      {0ULL, 0ULL},
      {42ULL, 0ULL},
      {static_cast<uint64_t>(-42LL), 0ULL},
      {static_cast<uint64_t>(std::numeric_limits<int64_t>::min()), 0ULL},
      {static_cast<uint64_t>(std::numeric_limits<int64_t>::min()), ~uint64_t{0}},
      {static_cast<uint64_t>(std::numeric_limits<int64_t>::min()), 2ULL},
      {static_cast<uint64_t>(std::numeric_limits<int64_t>::min()), static_cast<uint64_t>(-3LL)},
      {0x12345678'80000000ULL, 0xABCDEF01'FFFFFFFFULL},  // INT32_MIN / -1 with dirty high bits
      {0x12345678'80000000ULL, 0xABCDEF01'00000000ULL},  // divw/remw by 0 with dirty high bits
      {0x12345678'FFFFFFFFULL, 0xABCDEF01'00000002ULL},
      {0x80000000'00000000ULL, 0xFFFFFFFF'FFFFFFFFULL},
      {0xFFFF0000'12345678ULL, 0x0000FFFF'87654321ULL},
      {0x7FFFFFFF'FFFFFFFFULL, 0x00000001'00000003ULL},
  };

  // Program executing all 13 RV64M instructions in one TB:
  // Inputs in x10 (a), x11 (b); outputs in x12..x24; then ecall.
  std::vector<uint8_t> prog;
  PushU32(prog, EncodeR(0x01U, 11, 10, 0U, 12, 0x33U));  // mul
  PushU32(prog, EncodeR(0x01U, 11, 10, 1U, 13, 0x33U));  // mulh
  PushU32(prog, EncodeR(0x01U, 11, 10, 2U, 14, 0x33U));  // mulhsu
  PushU32(prog, EncodeR(0x01U, 11, 10, 3U, 15, 0x33U));  // mulhu
  PushU32(prog, EncodeR(0x01U, 11, 10, 4U, 16, 0x33U));  // div
  PushU32(prog, EncodeR(0x01U, 11, 10, 5U, 17, 0x33U));  // divu
  PushU32(prog, EncodeR(0x01U, 11, 10, 6U, 18, 0x33U));  // rem
  PushU32(prog, EncodeR(0x01U, 11, 10, 7U, 19, 0x33U));  // remu
  PushU32(prog, EncodeR(0x01U, 11, 10, 0U, 20, 0x3BU));  // mulw
  PushU32(prog, EncodeR(0x01U, 11, 10, 4U, 21, 0x3BU));  // divw
  PushU32(prog, EncodeR(0x01U, 11, 10, 5U, 22, 0x3BU));  // divuw
  PushU32(prog, EncodeR(0x01U, 11, 10, 6U, 23, 0x3BU));  // remw
  PushU32(prog, EncodeR(0x01U, 11, 10, 7U, 24, 0x3BU));  // remuw
  PushU32(prog, 0x00000073U);                            // ecall

  for (const auto& tc : inputs) {
    CpuState init{};
    init.pc = kDramBase;
    init.gpr[10] = tc.a;
    init.gpr[11] = tc.b;
    RunAndCompare(prog, init, {}, /*max_tbs=*/4);
  }
}

TEST(IrVsJitDiffTest, InlineSoftTlbHitMissMmioAndCrossPageReviewFocus1) {
  // 1. Bare M-mode warm SoftTLB hit (0 misses on pass 2), cold miss (pass 1), and MMIO.
  {
    std::vector<uint8_t> prog;
    // x10 = DRAM data ptr, x11 = MMIO base ptr, x12 = test value
    PushU32(prog, EncodeS(0, 12, 10, 3U, 0x23U));  // sd x12, 0(x10)
    PushU32(prog, EncodeI(0, 10, 3U, 13, 0x03U));  // ld x13, 0(x10)
    PushU32(prog, EncodeI(2, 10, 1U, 14, 0x03U));  // lh x14, 2(x10)
    PushU32(prog, EncodeS(0, 12, 11, 2U, 0x23U));  // sw x12, 0(x11) (MMIO)
    PushU32(prog, EncodeI(0, 11, 6U, 15, 0x03U));  // lwu x15, 0(x11) (MMIO)
    PushU32(prog, EncodeJ(-20, 0, 0x6FU));         // j start -> kDramBase (re-run TB!)

    ExecEnv ir_env;
    ExecEnv jit_env;
    MockMmioDevice ir_mmio;
    MockMmioDevice jit_mmio;
    ASSERT_TRUE(ir_env.bus.RegisterMmio(kMmioBase, 0x1000ULL, &ir_mmio).IsOk());
    ASSERT_TRUE(jit_env.bus.RegisterMmio(kMmioBase, 0x1000ULL, &jit_mmio).IsOk());

    auto init_state = [](CpuState& c) {
      c.pc = kDramBase;
      c.gpr[10] = kDramBase + 0x4000ULL;
      c.gpr[11] = kMmioBase;
      c.gpr[12] = 0xCAFE'BABE'DEAD'BEEFULL;
    };
    init_state(ir_env.cpu);
    init_state(jit_env.cpu);
    ir_env.WriteBytes(kDramBase, prog);
    jit_env.WriteBytes(kDramBase, prog);

    // Pass 1 (cold SoftTLB): DRAM sd + ld miss once each (lh hits!), MMIO sw + lwu miss.
    ir_env.StepIrTb();
    jit_env.StepJitTb();
    AssertStatesIdentical(ir_env, jit_env, "pass1");
    EXPECT_EQ(jit_env.stats.tlb_misses, 4ULL);  // sd, ld, mmio sw, mmio lwu

    // Pass 2 (warm SoftTLB for DRAM): DRAM sd, ld, lh ALL hit fast path! Only 2 MMIO misses.
    jit_env.stats.tlb_misses = 0;
    ir_env.StepIrTb();
    jit_env.StepJitTb();
    AssertStatesIdentical(ir_env, jit_env, "pass2");
    EXPECT_EQ(jit_env.stats.tlb_misses, 2ULL);
    EXPECT_EQ(jit_mmio.writes, ir_mmio.writes);
    EXPECT_EQ(jit_mmio.reads, ir_mmio.reads);

    // Pure-DRAM TB (without MMIO) must incur ZERO tlb_misses once SoftTLB is warm!
    std::vector<uint8_t> dram_only;
    PushU32(dram_only, EncodeS(16, 12, 10, 3U, 0x23U));  // sd x12, 16(x10)
    PushU32(dram_only, EncodeI(16, 10, 3U, 16, 0x03U));  // ld x16, 16(x10)
    PushU32(dram_only, EncodeI(16, 10, 0U, 17, 0x03U));  // lb x17, 16(x10)
    PushU32(dram_only, EncodeS(24, 12, 10, 0U, 0x23U));  // sb x12, 24(x10)
    PushU32(dram_only, 0x00000073U);                     // ecall

    ir_env.WriteBytes(kDramBase + 0x100ULL, dram_only);
    jit_env.WriteBytes(kDramBase + 0x100ULL, dram_only);
    ir_env.cpu.pc = kDramBase + 0x100ULL;
    jit_env.cpu.pc = kDramBase + 0x100ULL;

    jit_env.stats.tlb_misses = 0;
    ir_env.StepIrTb();
    jit_env.StepJitTb();
    AssertStatesIdentical(ir_env, jit_env, "warm_dram_only");
    EXPECT_EQ(jit_env.stats.tlb_misses, 0ULL);
  }

  // 2. Sv39 high-half canonical VA + discontiguous cross-page access at 0x...ffc (Review Focus
  // #1).
  {
    const uint64_t l2_pt = kDramBase + 0x10000ULL;
    const uint64_t l1_pt = kDramBase + 0x11000ULL;
    const uint64_t l0_pt = kDramBase + 0x12000ULL;
    const uint64_t l1_hi_pt = kDramBase + 0x13000ULL;
    const uint64_t l0_hi_pt = kDramBase + 0x14000ULL;

    const uint64_t code_va = 0x10000ULL;
    const uint64_t page1_va = 0x01000ULL;
    const uint64_t page2_va = 0x02000ULL;
    const uint64_t hi_va = 0xFFFF'FFFF'8000'2000ULL;  // Canonical Sv39 high-half VA!

    const uint64_t code_pa = kDramBase;
    const uint64_t page1_pa = kDramBase + 0x20000ULL;
    const uint64_t page2_pa = kDramBase + 0x25000ULL;  // Discontiguous!
    const uint64_t hi_pa = kDramBase + 0x28000ULL;

    std::vector<uint8_t> prog;
    // Touch page1 and page2 inside bounds first so BOTH pages are warm in SoftTLB,
    // then test discontiguous cross-page accesses at `page1_va + 0xFFC` (`x14`) and
    // high-half canonical Sv39 VA at `x15`.
    PushU32(prog, EncodeS(0, 12, 10, 3U, 0x23U));  // sd x12, 0(x10)  (warm page1)
    PushU32(prog, EncodeS(0, 12, 11, 3U, 0x23U));  // sd x12, 0(x11)  (warm page2)
    PushU32(prog, EncodeS(0, 13, 14, 3U, 0x23U));  // sd x13, 0(x14)  (cross-page at 0x1ffc!)
    PushU32(prog, EncodeI(0, 14, 3U, 16, 0x03U));  // ld x16, 0(x14)  (cross-page 8B load!)
    PushU32(prog, EncodeI(2, 14, 6U, 17,
                          0x03U));  // lwu x17, 2(x14) (cross-page 4B load at 0x1ffe!)
    PushU32(prog, EncodeI(3, 14, 1U, 18,
                          0x03U));  // lh x18, 3(x14)  (cross-page 2B load at 0x1fff!)
    PushU32(prog, EncodeS(0x10, 13, 15, 3U, 0x23U));  // sd x13, 16(x15) (high-half VA store)
    PushU32(prog, EncodeI(0x10, 15, 3U, 19, 0x03U));  // ld x19, 16(x15) (high-half VA load)
    PushU32(prog, 0x00000073U);                       // ecall

    auto setup_sv39 = [&](ExecEnv& e) {
      MapSv394k(e.bus, l2_pt, l1_pt, l0_pt, code_va, code_pa,
                kPteV | kPteR | kPteW | kPteX | kPteA | kPteD);
      MapSv394k(e.bus, l2_pt, l1_pt, l0_pt, page1_va, page1_pa,
                kPteV | kPteR | kPteW | kPteA | kPteD);
      MapSv394k(e.bus, l2_pt, l1_pt, l0_pt, page2_va, page2_pa,
                kPteV | kPteR | kPteW | kPteA | kPteD);
      MapSv394k(e.bus, l2_pt, l1_hi_pt, l0_hi_pt, hi_va, hi_pa,
                kPteV | kPteR | kPteW | kPteU | kPteA | kPteD);
      // Enable sstatus.SUM so S-mode accesses to `kPteU` page succeed via SoftTLB.
      bool changed = false;
      ASSERT_TRUE(e.csrs.Write(prism::csr::kSstatus, e.cpu, prism::csr::kSstatusSum, changed));
      ASSERT_TRUE(e.csrs.Write(prism::csr::kSatp, e.cpu, MakeSv39Satp(l2_pt), changed));
      e.WriteBytes(code_pa, prog);
    };

    ExecEnv ir_env;
    ExecEnv jit_env;
    setup_sv39(ir_env);
    setup_sv39(jit_env);

    auto init_sv39_cpu = [&](ExecEnv& e) {
      e.cpu.priv = PrivMode::SUPERVISOR;
      e.cpu.pc = code_va;
      e.cpu.gpr[10] = page1_va;
      e.cpu.gpr[11] = page2_va;
      e.cpu.gpr[12] = 0x1122334455667788ULL;
      e.cpu.gpr[13] = 0x8877665544332211ULL;
      e.cpu.gpr[14] = page1_va + 0xFFCULL;
      e.cpu.gpr[15] = hi_va;
    };
    init_sv39_cpu(ir_env);
    init_sv39_cpu(jit_env);

    ir_env.StepIrTb();
    jit_env.StepJitTb();
    AssertStatesIdentical(ir_env, jit_env, "sv39_cross_page_and_high_half");
    EXPECT_EQ(jit_env.cpu.gpr[16], 0x8877665544332211ULL);
    EXPECT_EQ(jit_env.cpu.gpr[19], 0x8877665544332211ULL);

    // Re-running high-half VA load/store alone must hit warm SoftTLB with 0 misses!
    std::vector<uint8_t> hi_only;
    PushU32(hi_only, EncodeS(0x20, 12, 15, 3U, 0x23U));
    PushU32(hi_only, EncodeI(0x20, 15, 3U, 20, 0x03U));
    PushU32(hi_only, 0x00000073U);
    ir_env.WriteBytes(code_pa + 0x200ULL, hi_only);
    jit_env.WriteBytes(code_pa + 0x200ULL, hi_only);
    ir_env.cpu.trap_pending = false;
    jit_env.cpu.trap_pending = false;
    ir_env.cpu.pc = code_va + 0x200ULL;
    jit_env.cpu.pc = code_va + 0x200ULL;

    jit_env.stats.tlb_misses = 0;
    ir_env.StepIrTb();
    jit_env.StepJitTb();
    AssertStatesIdentical(ir_env, jit_env, "sv39_high_half_warm_tlb");
    EXPECT_EQ(jit_env.stats.tlb_misses, 0ULL);

    // Unmap page2_va and run cross-page load at 0x1FFC -> must fault on page2_va (0x2000)!
    ASSERT_TRUE(ir_env.bus.WritePhys(l0_pt + ((page2_va >> 12) & 0x1FFULL) * 8, 8, 0));
    ASSERT_TRUE(jit_env.bus.WritePhys(l0_pt + ((page2_va >> 12) & 0x1FFULL) * 8, 8, 0));
    ir_env.tlb.FlushAll();
    jit_env.tlb.FlushAll();

    std::vector<uint8_t> cross_fault;
    PushU32(cross_fault, EncodeI(0, 14, 3U, 21, 0x03U));  // ld x21, 0(x14)
    PushU32(cross_fault, 0x00000073U);
    ir_env.WriteBytes(code_pa + 0x300ULL, cross_fault);
    jit_env.WriteBytes(code_pa + 0x300ULL, cross_fault);
    ir_env.cpu.trap_pending = false;
    jit_env.cpu.trap_pending = false;
    ir_env.cpu.pc = code_va + 0x300ULL;
    jit_env.cpu.pc = code_va + 0x300ULL;

    ir_env.StepIrTb();
    jit_env.StepJitTb();
    AssertStatesIdentical(ir_env, jit_env, "sv39_cross_page_fault");
    EXPECT_TRUE(jit_env.cpu.trap_pending);
    EXPECT_EQ(jit_env.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));
    EXPECT_EQ(jit_env.cpu.pending_trap.tval, page2_va);
  }
}

TEST(IrVsJitDiffTest, MidTbTrapPrecisionReviewFocus3) {
  const uint64_t l2_pt = kDramBase + 0x10000ULL;
  const uint64_t l1_pt = kDramBase + 0x11000ULL;
  const uint64_t l0_pt = kDramBase + 0x12000ULL;
  const uint64_t code_va = 0x8000'0000ULL;
  const uint64_t data_va = 0x8000'1000ULL;
  const uint64_t unmapped_va = 0x8000'9000ULL;

  // Straight-line TB:
  //   +0:  addi x10, x0, 0x111
  //   +4:  sd x10, 0(x12)
  //   +8:  ld x11, 0(x13)       <-- mid-TB LoadPageFault!
  //   +12: addi x10, x0, 0x222  <-- MUST NOT execute
  //   +16: addi x14, x0, 0x333  <-- MUST NOT execute
  std::vector<uint8_t> prog;
  PushU32(prog, EncodeI(0x111, 0, 0U, 10, 0x13U));
  PushU32(prog, EncodeS(0, 10, 12, 3U, 0x23U));
  PushU32(prog, EncodeI(0, 13, 3U, 11, 0x03U));
  PushU32(prog, EncodeI(0x222, 0, 0U, 10, 0x13U));
  PushU32(prog, EncodeI(0x333, 0, 0U, 14, 0x13U));

  auto setup = [&](ExecEnv& e) {
    MapSv394k(e.bus, l2_pt, l1_pt, l0_pt, code_va, kDramBase,
              kPteV | kPteR | kPteW | kPteX | kPteA | kPteD);
    MapSv394k(e.bus, l2_pt, l1_pt, l0_pt, data_va, kDramBase + 0x2000ULL,
              kPteV | kPteR | kPteW | kPteA | kPteD);
    bool changed = false;
    ASSERT_TRUE(e.csrs.Write(prism::csr::kSatp, e.cpu, MakeSv39Satp(l2_pt), changed));
    ASSERT_TRUE(e.csrs.Write(prism::csr::kStvec, e.cpu, 0x8000'0400ULL, changed));
    ASSERT_TRUE(e.csrs.Write(prism::csr::kMedeleg, e.cpu, ~uint64_t{0}, changed));
    e.WriteBytes(kDramBase, prog);
  };

  ExecEnv ir_env;
  ExecEnv jit_env;
  setup(ir_env);
  setup(jit_env);

  auto init_cpu = [&](ExecEnv& e) {
    e.cpu.priv = PrivMode::SUPERVISOR;
    e.cpu.pc = code_va;
    e.cpu.gpr[10] = 0xAAAAULL;
    e.cpu.gpr[11] = 0xBBBBULL;
    e.cpu.gpr[12] = data_va;
    e.cpu.gpr[13] = unmapped_va;
    e.cpu.gpr[14] = 0xCCCCULL;
  };
  init_cpu(ir_env);
  init_cpu(jit_env);

  ir_env.StepIrTb();
  jit_env.StepJitTb();

  AssertStatesIdentical(ir_env, jit_env, "mid_tb_fault_raw");
  EXPECT_TRUE(jit_env.cpu.trap_pending);
  EXPECT_EQ(jit_env.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));
  EXPECT_EQ(jit_env.cpu.pending_trap.tval, unmapped_va);
  EXPECT_EQ(jit_env.cpu.pc, code_va + 8ULL);
  EXPECT_EQ(jit_env.cpu.instret, 2ULL);
  EXPECT_EQ(jit_env.cpu.gpr[10], 0x111ULL);
  EXPECT_EQ(jit_env.cpu.gpr[11], 0xBBBBULL);
  EXPECT_EQ(jit_env.cpu.gpr[14], 0xCCCCULL);
  EXPECT_EQ(jit_env.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::TRAP));

  // Deliver trap and verify sepc / stval match across both harnesses.
  prism::TakeTrap(ir_env.cpu, ir_env.csrs, ir_env.cpu.pending_trap);
  prism::TakeTrap(jit_env.cpu, jit_env.csrs, jit_env.cpu.pending_trap);
  EXPECT_EQ(jit_env.csrs.Sepc(), ir_env.csrs.Sepc());
  EXPECT_EQ(jit_env.csrs.Sepc(), code_va + 8ULL);
  EXPECT_EQ(jit_env.csrs.Read(prism::csr::kStval, jit_env.cpu).value, unmapped_va);
  EXPECT_EQ(jit_env.cpu.pc, 0x8000'0400ULL);
}

// Custom 4-arg C-ABI helper that clobbers caller-saved registers and returns a
// deterministic mix of all 4 arguments to stress-test `CallHelper` argument shuffling.
extern "C" uint64_t DiffTestFourArgHelper(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2,
                                          uint64_t a3) {
  if (cpu != nullptr) {
    cpu->gpr[29] = a0 ^ a3;
  }
  return (a0 * 3ULL) + (a1 * 5ULL) + (a2 * 7ULL) + (a3 * 11ULL);
}

TEST(IrVsJitDiffTest, HighRegisterPressureSpillingAndFourArgHelperCall) {
  // Build an IR block with 32 simultaneously live temporaries across a 4-arg
  // `CallHelper`, forcing callee-saved exhaustion -> stack spill slots AND
  // permuting `helper_args` so parallel-move shuffling is exercised.
  IrBuilder b(kDramBase);
  b.SetCurrentGuestPc(kDramBase, 0);

  constexpr int kLiveCount = 32;
  std::array<IrTemp, kLiveCount> live{};
  for (int i = 0; i < kLiveCount; ++i) {
    const IrTemp gpr = b.EmitReadGpr(static_cast<RegIdx>(1 + (i % 15)));
    const IrTemp k = b.EmitConst(0x100ULL + static_cast<uint64_t>(i) * 17ULL);
    live[i] = b.EmitAlu(IrOp::ADD, gpr, k);
  }

  // First 4-arg call using `live[0..3]`.
  const IrTemp call1 = b.EmitCallHelper(reinterpret_cast<void*>(&DiffTestFourArgHelper),
                                        {live[0], live[1], live[2], live[3]}, true);
  // Second 4-arg call with reversed/permuted args (`live[3], live[0], live[2], live[1]`).
  const IrTemp call2 = b.EmitCallHelper(reinterpret_cast<void*>(&DiffTestFourArgHelper),
                                        {live[3], live[0], live[2], live[1]}, true);

  // Combine ALL 32 live temps + both call outputs after the calls so every one
  // of the 32 temps has `crosses_call == true` and must survive in callee-saved
  // registers or stack spill slots!
  IrTemp acc = b.EmitAlu(IrOp::XOR, call1, call2);
  for (int i = 0; i < kLiveCount; ++i) {
    acc = b.EmitAlu(IrOp::ADD, acc, live[i]);
  }
  b.EmitWriteGpr(10, acc);
  b.EmitExitDirect(0, kDramBase + 4ULL, 1);

  IrBlock block = b.TakeBlock();
  prism::OptimizeIr(block);
  std::string err;
  ASSERT_TRUE(prism::VerifyIr(block, &err)) << err;

  const RegAllocResult ra = prism::AllocateRegisters(block, HostTargetRegInfo());
  EXPECT_GT(ra.spill_bytes_needed, 0U) << "Expected stack spill slots under 32-live pressure";
  EXPECT_LE(ra.spill_bytes_needed, kDefaultSpillFrameBytes);

  ExecEnv ir_env;
  ExecEnv jit_env;
  for (uint32_t r = 1; r <= 15; ++r) {
    const uint64_t val = 0x1000'0000'0000'0000ULL + (r * 0x12345ULL);
    ir_env.cpu.gpr[r] = val;
    jit_env.cpu.gpr[r] = val;
  }
  ir_env.cpu.pc = kDramBase;
  jit_env.cpu.pc = kDramBase;
  jit_env.cpu.exec_budget = 100;

  prism::RunIrBlock(block, ir_env.cpu, ir_env.ir_hooks);
  const auto tb_res = jit_env.backend.Compile(block, jit_env.code_cache);
  ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
  const CompiledTb& tb = tb_res.Value();
  ASSERT_NE(tb.entry, nullptr);
  ASSERT_TRUE(jit_env.trampoline.Enter(jit_env.cpu, tb.entry).IsOk());

  AssertStatesIdentical(ir_env, jit_env, "high_pressure_spill_4arg_helper");
  EXPECT_EQ(jit_env.cpu.exec_budget, 99ULL);
}

TEST(IrVsJitDiffTest, TbBudgetExhaustionPatchDirectJumpAndLrScStoreInvalidation) {
  // 1. Entry with exec_budget == 0 exits immediately without retiring any instruction.
  {
    ExecEnv jit_env;
    std::vector<uint8_t> prog;
    PushU32(prog, EncodeI(42, 0, 0U, 10, 0x13U));  // addi x10, x0, 42
    PushU32(prog, EncodeJ(0, 0, 0x6FU));           // j .
    jit_env.WriteBytes(kDramBase, prog);
    jit_env.cpu.pc = kDramBase;
    jit_env.cpu.instret = 7;

    IrBlock block =
        jit_env.translator.TranslateBlock(jit_env.cpu, jit_env.csrs, jit_env.mmu, jit_env.cpu.pc);
    const auto tb_res = jit_env.backend.Compile(block, jit_env.code_cache);
    ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
    const CompiledTb& tb = tb_res.Value();
    ASSERT_NE(tb.entry, nullptr);

    jit_env.cpu.exec_budget = 0;
    ASSERT_TRUE(jit_env.trampoline.Enter(jit_env.cpu, tb.entry).IsOk());
    EXPECT_EQ(jit_env.cpu.gpr[10], 0ULL);
    EXPECT_EQ(jit_env.cpu.instret, 7ULL);
    EXPECT_EQ(jit_env.cpu.pc, kDramBase);
    EXPECT_EQ(jit_env.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BUDGET_EXPIRED));
    EXPECT_EQ(jit_env.cpu.exec_budget, 0ULL);
  }

  // 2. Patch direct jump TB1 -> TB2 with budget = 1 (TB1 executes, TB2 exits on budget == 0).
  {
    ExecEnv jit_env;
    std::vector<uint8_t> prog1;
    PushU32(prog1, EncodeI(11, 0, 0U, 10, 0x13U));  // addi x10, x0, 11
    PushU32(prog1, EncodeJ(8, 0, 0x6FU));           // j +8 -> kDramBase + 12
    jit_env.WriteBytes(kDramBase, prog1);

    std::vector<uint8_t> prog2;
    PushU32(prog2, EncodeI(22, 0, 0U, 10, 0x13U));  // addi x10, x0, 22
    PushU32(prog2, EncodeJ(0, 0, 0x6FU));
    jit_env.WriteBytes(kDramBase + 12ULL, prog2);

    IrBlock b1 =
        jit_env.translator.TranslateBlock(jit_env.cpu, jit_env.csrs, jit_env.mmu, kDramBase);
    IrBlock b2 = jit_env.translator.TranslateBlock(jit_env.cpu, jit_env.csrs, jit_env.mmu,
                                                   kDramBase + 12ULL);
    const auto tb1_res = jit_env.backend.Compile(b1, jit_env.code_cache);
    const auto tb2_res = jit_env.backend.Compile(b2, jit_env.code_cache);
    ASSERT_TRUE(tb1_res.IsOk()) << tb1_res.GetStatus().Message();
    ASSERT_TRUE(tb2_res.IsOk()) << tb2_res.GetStatus().Message();
    const CompiledTb& tb1 = tb1_res.Value();
    const CompiledTb& tb2 = tb2_res.Value();
    ASSERT_NE(tb1.entry, nullptr);
    ASSERT_NE(tb2.entry, nullptr);
    ASSERT_NE(tb1.exit_patch_addrs[0], nullptr);
    EXPECT_EQ(tb1.exit_targets[0], kDramBase + 12ULL);

    ASSERT_TRUE(
        jit_env.backend.PatchDirectJump(jit_env.code_cache, tb1.exit_patch_addrs[0], tb2.entry)
            .IsOk());

    jit_env.cpu.pc = kDramBase;
    jit_env.cpu.exec_budget = 1;  // > 0 on TB1 entry; clamped to 0 after TB1's 2 insns!
    ASSERT_TRUE(jit_env.trampoline.Enter(jit_env.cpu, tb1.entry).IsOk());

    EXPECT_EQ(jit_env.cpu.gpr[10], 11ULL);  // TB1 executed, TB2 did NOT execute!
    EXPECT_EQ(jit_env.cpu.instret, 2ULL);
    EXPECT_EQ(jit_env.cpu.pc, kDramBase + 12ULL);
    EXPECT_EQ(jit_env.cpu.exec_budget, 0ULL);
    EXPECT_EQ(jit_env.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BUDGET_EXPIRED));
  }

  // 3. LR.D + normal SD (with warm SoftTLB!) + SC.D must clear reservation & fail SC.
  {
    std::vector<uint8_t> prog;
    PushU32(prog, EncodeS(0, 12, 11, 3U, 0x23U));  // sd x12, 0(x11) (warms write_tag!)
    PushU32(prog, EncodeAmo(0x02U, false, false, 0, 11, 3U, 10));  // lr.d x10, (x11)
    PushU32(prog, EncodeS(0, 13, 11, 3U, 0x23U));  // sd x13, 0(x11) (must clear res!)
    PushU32(prog, EncodeAmo(0x03U, false, false, 14, 11, 3U, 15));  // sc.d x15, x14, (x11) -> 1!
    PushU32(prog, 0x00000073U);                                     // ecall

    CpuState init{};
    init.pc = kDramBase;
    init.gpr[11] = kDramBase + 0x4000ULL;
    init.gpr[12] = 100ULL;
    init.gpr[13] = 200ULL;
    init.gpr[14] = 300ULL;

    // Run twice: once cold, once warm SoftTLB.
    RunAndCompare(prog, init, {}, /*max_tbs=*/2);
  }
}

TEST(IrVsJitDiffTest, CsrAndPrivilegedHelpersCompareWithIrInterpreter) {
  std::vector<uint8_t> prog;
  // +0:  csrrwi x5, mscratch, 9
  PushU32(prog, EncodeCsrrwi(5, prism::csr::kMscratch, 9));
  // +4:  csrrs x6, instret, x0
  PushU32(prog, EncodeCsrrs(6, prism::csr::kInstret, 0));
  // +8:  csrrwi x0, minstret, 42
  PushU32(prog, EncodeCsrrwi(0, prism::csr::kMinstret, 21));
  // +12: csrrs x7, instret, x0
  PushU32(prog, EncodeCsrrs(7, prism::csr::kInstret, 0));
  // +16: csrrw x0, mepc, x10
  PushU32(prog, EncodeCsrrw(0, prism::csr::kMepc, 10));
  // +20: csrrs x0, mstatus, x11 (MPP=S)
  PushU32(prog, EncodeCsrrs(0, prism::csr::kMstatus, 11));
  // +24: mret
  PushU32(prog, 0x30200073U);
  // +28: sfence.vma x0, x0
  PushU32(prog, EncodeSfenceVma(0, 0));
  // +32: wfi
  PushU32(prog, 0x10500073U);
  // +36: ecall
  PushU32(prog, 0x00000073U);

  CpuState init{};
  init.pc = kDramBase;
  init.gpr[10] = kDramBase + 28ULL;
  init.gpr[11] = (1ULL << prism::csr::kMstatusMppShift) | prism::csr::kMstatusMpie;

  ExecEnv ir_env;
  ExecEnv jit_env;
  ir_env.cpu = init;
  ir_env.cpu.machine_ptr = &ir_env.env;
  ir_env.cpu.tlb_ptr = ir_env.tlb.Data();
  jit_env.cpu = init;
  jit_env.cpu.machine_ptr = &jit_env.env;
  jit_env.cpu.tlb_ptr = jit_env.tlb.Data();
  ir_env.WriteBytes(kDramBase, prog);
  jit_env.WriteBytes(kDramBase, prog);

  for (int step = 0; step < 12; ++step) {
    ir_env.cpu.exec_budget = 100;
    ir_env.StepIrTb();
    jit_env.StepJitTb(100);
    AssertStatesIdentical(ir_env, jit_env, ("csr_priv_step_" + std::to_string(step)).c_str());
    // Ensure exec_budget == 0 propagation across CallHelper -> ExitIndirect matches!
    if (ir_env.cpu.exec_budget == 0ULL && !ir_env.cpu.trap_pending) {
      EXPECT_EQ(jit_env.cpu.exec_budget, 0ULL) << "step " << step;
    }
    if (ir_env.cpu.trap_pending) {
      break;
    }
  }
  EXPECT_TRUE(jit_env.cpu.trap_pending);
  EXPECT_EQ(jit_env.cpu.priv, PrivMode::SUPERVISOR);
  EXPECT_EQ(jit_env.cpu.gpr[7], 21ULL);
  EXPECT_EQ(jit_env.cpu.instret, 27ULL);
}

TEST(IrVsJitDiffTest, CapstoneDisassemblerProducesReadableArm64AndRv64) {
  std::vector<uint8_t> rv_prog;
  PushU32(rv_prog, EncodeI(42, 0, 0U, 10, 0x13U));  // addi a0, zero, 42
  PushU32(rv_prog, EncodeS(0, 10, 11, 3U, 0x23U));  // sd a0, 0(a1)
  PushU16(rv_prog, EncodeCAddi(10, 1));             // c.addi a0, 1
  PushU32(rv_prog, EncodeJ(0, 0, 0x6FU));           // j .

  const auto rv_asm_res = Disassembler::DisassembleRv64(rv_prog.data(), rv_prog.size(), kDramBase);
  ASSERT_TRUE(rv_asm_res.IsOk()) << rv_asm_res.GetStatus().Message();
  const std::string& rv_asm = rv_asm_res.Value();
  EXPECT_FALSE(rv_asm.empty());
  EXPECT_NE(rv_asm.find("addi"), std::string::npos) << rv_asm;
  EXPECT_NE(rv_asm.find("sd"), std::string::npos) << rv_asm;

  ExecEnv jit_env;
  jit_env.WriteBytes(kDramBase, rv_prog);
  IrBlock block =
      jit_env.translator.TranslateBlock(jit_env.cpu, jit_env.csrs, jit_env.mmu, kDramBase);
  const auto tb_res = jit_env.backend.Compile(block, jit_env.code_cache);
  ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
  const CompiledTb& tb = tb_res.Value();
  ASSERT_NE(tb.entry, nullptr);
  ASSERT_GT(tb.code_size, 0U);

  const auto host_asm_res =
      Disassembler::DisassembleHost(prism::CurrentHostArch(), static_cast<const uint8_t*>(tb.entry),
                                    tb.code_size, reinterpret_cast<uint64_t>(tb.entry));
  ASSERT_TRUE(host_asm_res.IsOk()) << host_asm_res.GetStatus().Message();
  const std::string& host_asm = host_asm_res.Value();
  EXPECT_FALSE(host_asm.empty());
#if defined(PRISM_HOST_ARM64)
  EXPECT_NE(host_asm.find("b.le"), std::string::npos) << host_asm;
  EXPECT_NE(host_asm.find("str"), std::string::npos) << host_asm;
#elif defined(PRISM_HOST_X86_64)
  EXPECT_NE(host_asm.find("jle"), std::string::npos) << host_asm;
  EXPECT_NE(host_asm.find("mov"), std::string::npos) << host_asm;
#endif
}

TEST(IrVsJitDiffTest, SpilledOperandsAcrossGuestMemoryDivRemSetCondAndIndirectExit) {
  // Force >25 live temps across a `CallHelper` so all 7 callee-saved regs fill
  // and later temps spill to `[sp, #offset]`, then use those SPILLED temps in
  // `GuestStore`, `GuestLoad` (cold & warm), `Div*`, `Rem*`, `MulHSU`,
  // all 6 `SetCond` codes, `Sext32`, `Zext32`, and `ExitIndirect`.
  IrBuilder b(kDramBase);
  b.SetCurrentGuestPc(kDramBase, 0);

  const IrTemp t_addr = b.EmitReadGpr(10);
  const IrTemp t_next_pc = b.EmitReadGpr(11);
  const IrTemp t_lhs = b.EmitReadGpr(12);
  const IrTemp t_rhs = b.EmitReadGpr(13);
  const IrTemp t_val = b.EmitReadGpr(14);

  // Create 20 additional live anchor temps so total live across calls >> 7 callee-saved regs.
  std::array<IrTemp, 20> anchors{};
  for (size_t i = 0; i < anchors.size(); ++i) {
    const IrTemp r = b.EmitReadGpr(static_cast<RegIdx>(1 + (i % 7)));
    const IrTemp k = b.EmitConst(0x200ULL + i * 31ULL);
    anchors[i] = b.EmitAlu(IrOp::ADD, r, k);
  }

  // Cross a `CallHelper` so `t_addr`, `t_next_pc`, `t_lhs`, `t_rhs`, `t_val`
  // are pushed to spill slots when the 7 callee-saved slots are occupied by anchors.
  const IrTemp h0 = b.EmitCallHelper(reinterpret_cast<void*>(&DiffTestFourArgHelper),
                                     {anchors[0], anchors[1], anchors[2], anchors[3]}, true);

  b.EmitGuestStore(MemWidth::U64, t_addr, t_val);
  const IrTemp loaded = b.EmitGuestLoad(MemWidth::U64, t_addr);

  const IrTemp d_mulhsu = b.EmitAlu(IrOp::MUL_HSU, t_lhs, t_rhs);
  const IrTemp d_div = b.EmitAlu(IrOp::DIV, t_lhs, t_rhs);
  const IrTemp d_divu = b.EmitAlu(IrOp::DIV_U, t_lhs, t_rhs);
  const IrTemp d_rem = b.EmitAlu(IrOp::REM, t_lhs, t_rhs);
  const IrTemp d_remu = b.EmitAlu(IrOp::REM_U, t_lhs, t_rhs);
  const IrTemp d_divw = b.EmitAlu(IrOp::DIV_W, t_lhs, t_rhs);
  const IrTemp d_divuw = b.EmitAlu(IrOp::DIV_UW, t_lhs, t_rhs);
  const IrTemp d_remw = b.EmitAlu(IrOp::REM_W, t_lhs, t_rhs);
  const IrTemp d_remuw = b.EmitAlu(IrOp::REM_UW, t_lhs, t_rhs);
  const IrTemp d_sext = b.EmitAlu(IrOp::SEXT32, t_lhs);
  const IrTemp d_zext = b.EmitAlu(IrOp::ZEXT32, t_lhs);

  const IrTemp c_eq = b.EmitSetCond(CondCode::EQ, t_lhs, t_rhs);
  const IrTemp c_ne = b.EmitSetCond(CondCode::NE, t_lhs, t_rhs);
  const IrTemp c_lt = b.EmitSetCond(CondCode::LT, t_lhs, t_rhs);
  const IrTemp c_ltu = b.EmitSetCond(CondCode::LT_U, t_lhs, t_rhs);
  const IrTemp c_ge = b.EmitSetCond(CondCode::GE, t_lhs, t_rhs);
  const IrTemp c_geu = b.EmitSetCond(CondCode::GE_U, t_lhs, t_rhs);

  // Use every anchor after all ops above so all 20 anchors + t_* stay live!
  IrTemp mix = h0;
  for (IrTemp a : anchors) {
    mix = b.EmitAlu(IrOp::XOR, mix, a);
  }
  const std::array<IrTemp, 18> outputs = {
      loaded,  d_mulhsu, d_div,  d_divu, d_rem, d_remu, d_divw, d_divuw, d_remw,
      d_remuw, d_sext,   d_zext, c_eq,   c_ne,  c_lt,   c_ltu,  c_ge,    c_geu,
  };
  for (size_t i = 0; i < outputs.size(); ++i) {
    const IrTemp s = b.EmitConst(i * 3ULL + 1ULL);
    const IrTemp shifted = b.EmitAlu(IrOp::XOR, outputs[i], s);
    mix = b.EmitAlu(IrOp::ADD, mix, shifted);
  }
  b.EmitWriteGpr(15, mix);
  b.EmitWriteGpr(16, loaded);
  b.EmitWriteGpr(17, d_div);
  b.EmitWriteGpr(18, d_rem);
  b.EmitWriteGpr(19, c_eq);
  b.EmitWriteGpr(20, c_lt);
  b.EmitWriteGpr(21, c_ltu);
  b.EmitWriteGpr(22, c_ge);
  b.EmitWriteGpr(23, c_geu);
  b.EmitExitIndirect(t_next_pc, 1);

  IrBlock block = b.TakeBlock();
  prism::OptimizeIr(block);
  std::string err;
  ASSERT_TRUE(prism::VerifyIr(block, &err)) << err;

  const RegAllocResult ra = prism::AllocateRegisters(block, HostTargetRegInfo());
  EXPECT_GT(ra.spill_bytes_needed, 0U);
  EXPECT_TRUE(ra.locations[t_addr].is_spilled || ra.locations[t_next_pc].is_spilled ||
              ra.locations[t_lhs].is_spilled);

  ExecEnv ir_env;
  ExecEnv jit_env;
  auto seed = [](ExecEnv& e) {
    for (uint32_t r = 1; r <= 7; ++r) {
      e.cpu.gpr[r] = 0x1000ULL * r + 7ULL;
    }
    e.cpu.gpr[10] = kDramBase + 0x5000ULL;
    e.cpu.gpr[11] = kDramBase + 0x100ULL;
    e.cpu.gpr[12] = 0x12345678'80000000ULL;
    e.cpu.gpr[13] = 0xFFFFFFFF'FFFFFFFFULL;
    e.cpu.gpr[14] = 0xDEAD'BEEF'1234'5678ULL;
    e.cpu.pc = kDramBase;
  };
  seed(ir_env);
  seed(jit_env);

  const auto tb_res = jit_env.backend.Compile(block, jit_env.code_cache);
  ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
  const CompiledTb& tb = tb_res.Value();
  ASSERT_NE(tb.entry, nullptr);

  // Pass 1: cold SoftTLB (spilled slow path).
  prism::RunIrBlock(block, ir_env.cpu, ir_env.ir_hooks);
  jit_env.cpu.exec_budget = 100;
  ASSERT_TRUE(jit_env.trampoline.Enter(jit_env.cpu, tb.entry).IsOk());
  AssertStatesIdentical(ir_env, jit_env, "spilled_mem_cold");

  // Pass 2: warm SoftTLB (spilled fast path, zero tlb_misses!).
  jit_env.stats.tlb_misses = 0;
  ir_env.cpu.pc = kDramBase;
  jit_env.cpu.pc = kDramBase;
  ir_env.cpu.gpr[14] = 0x0102'0304'0506'0708ULL;
  jit_env.cpu.gpr[14] = 0x0102'0304'0506'0708ULL;
  prism::RunIrBlock(block, ir_env.cpu, ir_env.ir_hooks);
  jit_env.cpu.exec_budget = 100;
  ASSERT_TRUE(jit_env.trampoline.Enter(jit_env.cpu, tb.entry).IsOk());
  AssertStatesIdentical(ir_env, jit_env, "spilled_mem_warm");
  EXPECT_EQ(jit_env.stats.tlb_misses, 0ULL);
}

TEST(IrVsJitDiffTest, MidTbFaultingStoreAndHelperCallPrecision) {
  const uint64_t l2_pt = kDramBase + 0x10000ULL;
  const uint64_t l1_pt = kDramBase + 0x11000ULL;
  const uint64_t l0_pt = kDramBase + 0x12000ULL;
  const uint64_t code_va = 0x8000'0000ULL;
  const uint64_t ro_va = 0x8000'1000ULL;

  // 1. Mid-TB GuestStore page fault on read-only page:
  //    +0: addi x10, x0, 0x55
  //    +4: sd x11, 0(x12)       <-- StoreAmoPageFault!
  //    +8: addi x10, x0, 0x99   <-- MUST NOT run
  std::vector<uint8_t> store_fault_prog;
  PushU32(store_fault_prog, EncodeI(0x55, 0, 0U, 10, 0x13U));
  PushU32(store_fault_prog, EncodeS(0, 11, 12, 3U, 0x23U));
  PushU32(store_fault_prog, EncodeI(0x99, 0, 0U, 10, 0x13U));

  // 2. Mid-TB CallHelper fault (`csrrw` to read-only `mhartid` mid-TB after prior addi):
  //    +0x100: addi x10, x0, 0x77
  //    +0x104: csrrw x13, mhartid, x11  <-- IllegalInstruction!
  //    +0x108: addi x10, x0, 0x88       <-- MUST NOT run
  std::vector<uint8_t> helper_fault_prog;
  PushU32(helper_fault_prog, EncodeI(0x77, 0, 0U, 10, 0x13U));
  PushU32(helper_fault_prog, EncodeCsrrw(13, prism::csr::kMhartid, 11));
  PushU32(helper_fault_prog, EncodeI(0x88, 0, 0U, 10, 0x13U));

  auto setup = [&](ExecEnv& e) {
    MapSv394k(e.bus, l2_pt, l1_pt, l0_pt, code_va, kDramBase,
              kPteV | kPteR | kPteW | kPteX | kPteA | kPteD);
    MapSv394k(e.bus, l2_pt, l1_pt, l0_pt, ro_va, kDramBase + 0x2000ULL,
              kPteV | kPteR | kPteA);  // Read-only!
    bool changed = false;
    ASSERT_TRUE(e.csrs.Write(prism::csr::kSatp, e.cpu, MakeSv39Satp(l2_pt), changed));
    e.WriteBytes(kDramBase, store_fault_prog);
    e.WriteBytes(kDramBase + 0x100ULL, helper_fault_prog);
  };

  ExecEnv ir_env;
  ExecEnv jit_env;
  setup(ir_env);
  setup(jit_env);

  auto init_store = [&](ExecEnv& e) {
    e.cpu.priv = PrivMode::SUPERVISOR;
    e.cpu.pc = code_va;
    e.cpu.gpr[10] = 1ULL;
    e.cpu.gpr[11] = 0xCAFEULL;
    e.cpu.gpr[12] = ro_va;
  };
  init_store(ir_env);
  init_store(jit_env);

  ir_env.StepIrTb();
  jit_env.StepJitTb();
  AssertStatesIdentical(ir_env, jit_env, "mid_tb_store_fault");
  EXPECT_TRUE(jit_env.cpu.trap_pending);
  EXPECT_EQ(jit_env.cpu.pending_trap.code,
            static_cast<uint64_t>(ExceptionCode::STORE_AMO_PAGE_FAULT));
  EXPECT_EQ(jit_env.cpu.gpr[10], 0x55ULL);
  EXPECT_EQ(jit_env.cpu.instret, 1ULL);

  auto init_helper = [&](ExecEnv& e) {
    e.cpu.trap_pending = false;
    e.cpu.pending_trap = {};
    e.cpu.priv = PrivMode::MACHINE;
    e.cpu.pc = code_va + 0x100ULL;
    e.cpu.gpr[10] = 2ULL;
    e.cpu.gpr[11] = 99ULL;
    e.cpu.gpr[13] = 0xDEADULL;
    e.cpu.instret = 0ULL;
  };
  init_helper(ir_env);
  init_helper(jit_env);

  ir_env.StepIrTb();
  jit_env.StepJitTb();
  AssertStatesIdentical(ir_env, jit_env, "mid_tb_helper_fault");
  EXPECT_TRUE(jit_env.cpu.trap_pending);
  EXPECT_EQ(jit_env.cpu.pending_trap.code,
            static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION));
  EXPECT_EQ(jit_env.cpu.gpr[10], 0x77ULL);
  EXPECT_EQ(jit_env.cpu.gpr[13], 0xDEADULL);
  EXPECT_EQ(jit_env.cpu.instret, 1ULL);
}

TEST(IrVsJitDiffTest, Arm64ImmediateFoldingLogicalBitmasksAndLiveNzcvReuse) {
  // 1. Differential execution of immediate-folded ADD/SUB/ADD_W/SUB_W (0, +1,
  //    +4095, +4096 shifted 1<<12, -1, -2048, out-of-range 0x123456), immediate
  //    shifts (0, 1, 31, 63), logical bitmasks (valid ARM64 masks 0xFF, 0xFFF,
  //    ~0xFFFULL, 0x5555555555555555ULL AND non-bitmask 0x123 fallback), and
  //    comparisons against constants.
  {
    IrBuilder b(kDramBase);
    b.SetCurrentGuestPc(kDramBase, 0);

    const IrTemp x10 = b.EmitReadGpr(10);
    const IrTemp x11 = b.EmitReadGpr(11);

    // ADD / SUB / ADD_W / SUB_W with 0, +1, +4095, +4096 (lsl #12), -1, -2048,
    // and out-of-range 0x123456 (must fall back cleanly without folding).
    const std::array<uint64_t, 7> add_imms = {
        0ULL,
        1ULL,
        4095ULL,
        4096ULL,
        static_cast<uint64_t>(-1LL),
        static_cast<uint64_t>(-2048LL),
        0x123456ULL,
    };
    IrTemp acc = x10;
    for (uint64_t imm : add_imms) {
      const IrTemp c1 = b.EmitConst(imm);
      acc = b.EmitAlu(IrOp::ADD, acc, c1);
      const IrTemp c2 = b.EmitConst(imm);
      acc = b.EmitAlu(IrOp::SUB, acc, c2);
      const IrTemp c3 = b.EmitConst(imm);
      acc = b.EmitAlu(IrOp::ADD, c3, acc);  // Commutative src1 fold.
      const IrTemp c4 = b.EmitConst(imm);
      acc = b.EmitAlu(IrOp::ADD_W, acc, c4);
      const IrTemp c5 = b.EmitConst(imm);
      acc = b.EmitAlu(IrOp::SUB_W, acc, c5);
    }

    // Immediate shifts: 0, 1, 31, 63 (64-bit and 32-bit W forms).
    IrTemp sh = x11;
    for (uint64_t shamt : {uint64_t{0}, uint64_t{1}, uint64_t{31}, uint64_t{63}}) {
      const IrTemp c_l = b.EmitConst(shamt);
      const IrTemp r1 = b.EmitAlu(IrOp::SHL, sh, c_l);
      const IrTemp c_ru = b.EmitConst(shamt);
      const IrTemp r2 = b.EmitAlu(IrOp::SHR_U, sh, c_ru);
      const IrTemp c_rs = b.EmitConst(shamt);
      const IrTemp r3 = b.EmitAlu(IrOp::SHR_S, sh, c_rs);
      const IrTemp c_lw = b.EmitConst(shamt);
      const IrTemp r4 = b.EmitAlu(IrOp::SHL_W, sh, c_lw);
      const IrTemp c_ruw = b.EmitConst(shamt);
      const IrTemp r5 = b.EmitAlu(IrOp::SHR_UW, sh, c_ruw);
      const IrTemp c_rsw = b.EmitConst(shamt);
      const IrTemp r6 = b.EmitAlu(IrOp::SHR_SW, sh, c_rsw);
      sh = b.EmitAlu(IrOp::XOR, r1, r2);
      sh = b.EmitAlu(IrOp::XOR, sh, r3);
      sh = b.EmitAlu(IrOp::XOR, sh, r4);
      sh = b.EmitAlu(IrOp::XOR, sh, r5);
      sh = b.EmitAlu(IrOp::XOR, sh, r6);
    }

    // Logical bitmask immediates (valid ARM64 masks + non-bitmask 0x123 fallback).
    const std::array<uint64_t, 5> bitmasks = {
        0xFFULL, 0xFFFULL, ~0xFFFULL, 0x5555'5555'5555'5555ULL, 0x123ULL,
    };
    IrTemp logic = acc;
    for (uint64_t mask : bitmasks) {
      const IrTemp m_and = b.EmitConst(mask);
      const IrTemp t_and = b.EmitAlu(IrOp::AND, logic, m_and);
      const IrTemp m_or = b.EmitConst(mask);
      const IrTemp t_or = b.EmitAlu(IrOp::OR, t_and, m_or);
      const IrTemp m_xor = b.EmitConst(mask);
      logic = b.EmitAlu(IrOp::XOR, t_or, m_xor);
    }

    // SET_COND with positive, negative (`cmn`), shifted `lsl #12` (+4096 / -4096),
    // and `src1`-constant swapped forms.
    const IrTemp c_pos = b.EmitConst(100);
    const IrTemp c_neg = b.EmitConst(static_cast<uint64_t>(-5LL));
    const IrTemp c_pos_shift = b.EmitConst(4096ULL);
    const IrTemp c_neg_shift = b.EmitConst(static_cast<uint64_t>(-4096LL));
    const IrTemp c_zero = b.EmitConst(0);
    const IrTemp s1 = b.EmitSetCond(CondCode::LT, x10, c_pos);
    const IrTemp s2 = b.EmitSetCond(CondCode::LT_U, x10, c_neg);
    const IrTemp s3 = b.EmitSetCond(CondCode::GE, x10, c_neg);
    const IrTemp s4 = b.EmitSetCond(CondCode::LT_U, c_zero, x11);  // snez!
    const IrTemp s5 = b.EmitSetCond(CondCode::LT, c_zero, x10);    // sgtz!
    const IrTemp s6 = b.EmitSetCond(CondCode::GE, x10, c_pos_shift);
    const IrTemp s7 = b.EmitSetCond(CondCode::LT, x10, c_neg_shift);

    b.EmitWriteGpr(12, acc);
    b.EmitWriteGpr(13, sh);
    b.EmitWriteGpr(14, logic);
    b.EmitWriteGpr(15, s1);
    b.EmitWriteGpr(16, s2);
    b.EmitWriteGpr(17, s3);
    b.EmitWriteGpr(18, s4);
    b.EmitWriteGpr(19, s5);
    b.EmitWriteGpr(20, s6);
    b.EmitWriteGpr(21, s7);
    b.EmitExitDirect(0, kDramBase + 4ULL, 1);

    IrBlock block = b.TakeBlock();
    std::string err;
    ASSERT_TRUE(prism::VerifyIr(block, &err)) << err;

    const std::array<std::pair<uint64_t, uint64_t>, 4> test_inputs = {{
        {0ULL, 0ULL},
        {static_cast<uint64_t>(-1LL), 0x8000'0000'0000'0001ULL},
        {static_cast<uint64_t>(-5LL), 0xFFFF'FFFF'8000'1234ULL},
        {42ULL, 0x1234'5678'9ABC'DEF0ULL},
    }};

    for (const auto& [v10, v11] : test_inputs) {
      ExecEnv ir_env;
      ExecEnv jit_env;
      ir_env.cpu.pc = kDramBase;
      jit_env.cpu.pc = kDramBase;
      ir_env.cpu.gpr[10] = v10;
      jit_env.cpu.gpr[10] = v10;
      ir_env.cpu.gpr[11] = v11;
      jit_env.cpu.gpr[11] = v11;

      prism::RunIrBlock(block, ir_env.cpu, ir_env.ir_hooks);
      const auto tb_res = jit_env.backend.Compile(block, jit_env.code_cache);
      ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
      jit_env.cpu.exec_budget = 100;
      ASSERT_TRUE(jit_env.trampoline.Enter(jit_env.cpu, tb_res.Value().entry).IsOk());
      AssertStatesIdentical(ir_env, jit_env, "arm64_imm_folding_block");
    }
  }

  // 2. Real RV64 `addi` + `andi` + `beq`/`bne` vs `x0` + `slti a0, a1, 10; bne a0, x0, target`
  //    Disassemble ARM64 output to verify immediate forms (`add x..., #`, `cbz`/`cbnz`,
  //    and `b.lt` without an extra `cmp` on `slti + bne`)!
  {
    // Program A: `addi a0, a1, 7; beq a0, x0, +8; addi a2, x0, 1; ecall`
    std::vector<uint8_t> prog_cbz;
    PushU32(prog_cbz, EncodeI(7, 11, 0U, 10, 0x13U));  // addi a0, a1, 7
    PushU32(prog_cbz, EncodeB(8, 0, 10, 0U, 0x63U));   // beq a0, x0, +8
    PushU32(prog_cbz, EncodeI(1, 0, 0U, 12, 0x13U));   // addi a2, x0, 1
    PushU32(prog_cbz, 0x00000073U);                    // ecall

    for (uint64_t a1_val : {static_cast<uint64_t>(-7LL), uint64_t{5}}) {
      CpuState init{};
      init.pc = kDramBase;
      init.gpr[11] = a1_val;
      RunAndCompare(prog_cbz, init, {}, /*max_tbs=*/4);
    }
    {
      ExecEnv dis_env;
      dis_env.WriteBytes(kDramBase, prog_cbz);
      const IrBlock blk =
          dis_env.translator.TranslateBlock(dis_env.cpu, dis_env.csrs, dis_env.mmu, kDramBase);
      const auto tb_res = dis_env.backend.Compile(blk, dis_env.code_cache);
      ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
      const CompiledTb& tb0 = tb_res.Value();
      const auto host_res = Disassembler::DisassembleHost(
          prism::CurrentHostArch(), static_cast<const uint8_t*>(tb0.entry), tb0.code_size,
          reinterpret_cast<uint64_t>(tb0.entry));
      ASSERT_TRUE(host_res.IsOk()) << host_res.GetStatus().Message();
      const std::string& host_asm = host_res.Value();
#if defined(PRISM_HOST_ARM64)
      EXPECT_NE(host_asm.find("add "), std::string::npos) << host_asm;
      EXPECT_NE(host_asm.find("#7"), std::string::npos) << host_asm;
      EXPECT_NE(host_asm.find("cbz "), std::string::npos) << host_asm;
#elif defined(PRISM_HOST_X86_64)
      EXPECT_NE(host_asm.find("add "), std::string::npos) << host_asm;
      EXPECT_NE(host_asm.find(", 7"), std::string::npos) << host_asm;
      EXPECT_NE(host_asm.find("test "), std::string::npos) << host_asm;
      EXPECT_NE(host_asm.find("je "), std::string::npos) << host_asm;
#endif
    }

    // Program B: `slti a0, a1, 10; bne a0, x0, +8; addi a2, x0, 1; ecall`
    // Must reuse live NZCV from `cmp a1, #10` and emit `b.lt` directly with only ONE `cmp`!
    std::vector<uint8_t> prog_slti_bne;
    PushU32(prog_slti_bne, EncodeI(10, 11, 2U, 10, 0x13U));  // slti a0, a1, 10
    PushU32(prog_slti_bne, EncodeB(8, 0, 10, 1U, 0x63U));    // bne a0, x0, +8
    PushU32(prog_slti_bne, EncodeI(1, 0, 0U, 12, 0x13U));    // addi a2, x0, 1
    PushU32(prog_slti_bne, 0x00000073U);                     // ecall

    for (uint64_t a1_val : {uint64_t{3}, uint64_t{10}, uint64_t{25}}) {
      CpuState init{};
      init.pc = kDramBase;
      init.gpr[11] = a1_val;
      RunAndCompare(prog_slti_bne, init, {}, /*max_tbs=*/4);
    }
    {
      ExecEnv dis_env;
      dis_env.WriteBytes(kDramBase, prog_slti_bne);
      const IrBlock blk =
          dis_env.translator.TranslateBlock(dis_env.cpu, dis_env.csrs, dis_env.mmu, kDramBase);
      const auto tb_res = dis_env.backend.Compile(blk, dis_env.code_cache);
      ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
      const CompiledTb& tb0 = tb_res.Value();
      const auto host_res = Disassembler::DisassembleHost(
          prism::CurrentHostArch(), static_cast<const uint8_t*>(tb0.entry), tb0.code_size,
          reinterpret_cast<uint64_t>(tb0.entry));
      ASSERT_TRUE(host_res.IsOk()) << host_res.GetStatus().Message();
      const std::string& host_asm = host_res.Value();
#if defined(PRISM_HOST_ARM64)
      EXPECT_NE(host_asm.find("cmp "), std::string::npos) << host_asm;
      EXPECT_NE(host_asm.find("#0xa"), std::string::npos) << host_asm;
      EXPECT_NE(host_asm.find("b.lt "), std::string::npos) << host_asm;

      // Count `cmp` instructions in the TB: exactly 2 should appear
      // (`cmp x20, #0` at TB entry + `cmp x..., #0xa` for `slti`), with
      // zero `cbz`/`cbnz` because `bne` reuses live NZCV directly via `b.lt`!
      size_t cmp_count = 0;
      size_t pos = 0;
      while ((pos = host_asm.find("cmp ", pos)) != std::string::npos) {
        ++cmp_count;
        pos += 4;
      }
      EXPECT_EQ(cmp_count, 2U) << "Expected entry cmp + single slti cmp in:\n" << host_asm;
      EXPECT_EQ(host_asm.find("cbz "), std::string::npos) << host_asm;
      EXPECT_EQ(host_asm.find("cbnz "), std::string::npos) << host_asm;
#elif defined(PRISM_HOST_X86_64)
      // Verify `slti a0, a1, 10; bne a0, x0, +8` folds `#0xa` into `cmp` and
      // reuses live EFLAGS directly via `jl` with ONLY ONE `test` (the TB entry
      // `test r13, r13` budget guard) and ONE `cmp` (`cmp r..., 0xa`)!
      EXPECT_NE(host_asm.find("cmp "), std::string::npos) << host_asm;
      EXPECT_NE(host_asm.find("0xa"), std::string::npos) << host_asm;
      EXPECT_NE(host_asm.find("jl "), std::string::npos) << host_asm;

      size_t test_count = 0;
      size_t pos = 0;
      while ((pos = host_asm.find("test ", pos)) != std::string::npos) {
        ++test_count;
        pos += 5;
      }
      EXPECT_EQ(test_count, 1U) << "Expected only entry budget test (LiveFlags reused) in:\n"
                                << host_asm;
#endif
    }

    // Program C: `slti a0, a1, 10; ld a3, 0(a4); bne a0, x0, +8; addi a2, x0, 1; ecall`
    // Intervening `ld` clobbers NZCV (SoftTLB tag check), so `LiveNzcv` MUST be
    // invalidated and `bne` MUST test `a0` directly (`cbnz`), producing bit-identical
    // results for both taken and not-taken cases!
    std::vector<uint8_t> prog_clobbered_nzcv;
    PushU32(prog_clobbered_nzcv, EncodeI(10, 11, 2U, 10, 0x13U));  // slti a0, a1, 10
    PushU32(prog_clobbered_nzcv, EncodeI(0, 14, 3U, 13, 0x03U));   // ld a3, 0(a4)
    PushU32(prog_clobbered_nzcv, EncodeB(8, 0, 10, 1U, 0x63U));    // bne a0, x0, +8
    PushU32(prog_clobbered_nzcv, EncodeI(1, 0, 0U, 12, 0x13U));    // addi a2, x0, 1
    PushU32(prog_clobbered_nzcv, 0x00000073U);                     // ecall

    for (uint64_t a1_val : {uint64_t{3}, uint64_t{10}, uint64_t{25}}) {
      CpuState init{};
      init.pc = kDramBase;
      init.gpr[11] = a1_val;
      init.gpr[14] = kDramBase + 0x4000ULL;
      RunAndCompare(prog_clobbered_nzcv, init, {}, /*max_tbs=*/4);
    }
  }
}

TEST(IrVsJitDiffTest, LazyInstretOvershootNullTlbFallbackAndInlineStatsConfig) {
  // 1. Review Focus #4: Chained 4-instruction TB with `exec_budget = 1`
  //    (overshooting `x20` to `-3`), followed by mid-TB `csrr minstret`,
  //    mid-TB `csrw minstret`, and a mid-TB faulting `GuestLoad` — verify
  //    bit-exact `cpu.instret` against `IrInterpreter` at every step!
  {
    // TB1 (+0): 4 instructions ending in direct jump to TB2 (+16)
    //   +0:  addi x5, x0, 1
    //   +4:  addi x6, x0, 2
    //   +8:  add  x7, x5, x6
    //   +12: j +4 (-> +16)
    // TB2 (+16): mid-TB `csrr` + `csrw minstret` + `csrr` + `addi` + `ld` fault
    //   +16: addi x8, x0, 3
    //   +20: csrrs x10, minstret, x0      (reads instret == 5!)
    //   +24: csrrwi x0, minstret, 17      (writes minstret = 17, exits TB!)
    // TB3 (+28):
    //   +28: addi x9, x0, 9
    //   +32: csrrs x11, minstret, x0      (reads instret == 18!)
    //   +36: ld x12, 0(x13)               (unmapped Sv39 fault -> instret == 19!)
    std::vector<uint8_t> prog;
    PushU32(prog, EncodeI(1, 0, 0U, 5, 0x13U));
    PushU32(prog, EncodeI(2, 0, 0U, 6, 0x13U));
    PushU32(prog, EncodeR(0x00U, 6, 5, 0U, 7, 0x33U));
    PushU32(prog, EncodeJ(4, 0, 0x6FU));
    PushU32(prog, EncodeI(3, 0, 0U, 8, 0x13U));
    PushU32(prog, EncodeCsrrs(10, prism::csr::kMinstret, 0));
    PushU32(prog, EncodeCsrrwi(0, prism::csr::kMinstret, 17));
    PushU32(prog, EncodeI(9, 0, 0U, 9, 0x13U));
    PushU32(prog, EncodeCsrrs(11, prism::csr::kMinstret, 0));
    PushU32(prog, EncodeI(0, 13, 3U, 12, 0x03U));

    ExecEnv ir_env;
    ExecEnv jit_env;
    ir_env.WriteBytes(kDramBase, prog);
    jit_env.WriteBytes(kDramBase, prog);
    ir_env.cpu.pc = kDramBase;
    jit_env.cpu.pc = kDramBase;
    ir_env.cpu.gpr[13] = 0x0000'0000'0000'1000ULL;  // Unmapped -> LoadAccessFault
    jit_env.cpu.gpr[13] = 0x0000'0000'0000'1000ULL;

    // Pre-compile TB1 and TB2 in JIT and chain TB1 -> TB2 directly.
    IrBlock b1 =
        jit_env.translator.TranslateBlock(jit_env.cpu, jit_env.csrs, jit_env.mmu, kDramBase);
    IrBlock b2 = jit_env.translator.TranslateBlock(jit_env.cpu, jit_env.csrs, jit_env.mmu,
                                                   kDramBase + 16ULL);
    const auto tb1_res = jit_env.backend.Compile(b1, jit_env.code_cache);
    const auto tb2_res = jit_env.backend.Compile(b2, jit_env.code_cache);
    ASSERT_TRUE(tb1_res.IsOk()) << tb1_res.GetStatus().Message();
    ASSERT_TRUE(tb2_res.IsOk()) << tb2_res.GetStatus().Message();
    ASSERT_TRUE(jit_env.backend
                    .PatchDirectJump(jit_env.code_cache, tb1_res.Value().exit_patch_addrs[0],
                                     tb2_res.Value().entry)
                    .IsOk());

    // Step 1: Run TB1 with `exec_budget = 1` -> overshoots `x20` to `-3`,
    // TB2 entry sees `x20 <= 0` and exits immediately; `instret` must be 4!
    ir_env.StepIrTb();
    jit_env.cpu.exec_budget = 1;
    ASSERT_TRUE(jit_env.trampoline.Enter(jit_env.cpu, tb1_res.Value().entry).IsOk());
    AssertStatesIdentical(ir_env, jit_env, "lazy_instret_overshoot_tb1");
    EXPECT_EQ(jit_env.cpu.instret, 4ULL);
    EXPECT_EQ(jit_env.cpu.exec_budget, 0);

    // Step 2: Run TB2 (`addi` + `csrr minstret` + `csrw minstret 17`).
    ir_env.StepIrTb();
    jit_env.cpu.exec_budget = 100;
    ASSERT_TRUE(jit_env.trampoline.Enter(jit_env.cpu, tb2_res.Value().entry).IsOk());
    AssertStatesIdentical(ir_env, jit_env, "lazy_instret_csrr_csrw_tb2");
    EXPECT_EQ(jit_env.cpu.gpr[10], 5ULL);
    EXPECT_EQ(jit_env.cpu.instret, 17ULL);

    // Step 3: Run TB3 (`addi` + `csrr minstret` + mid-TB faulting `ld`).
    ir_env.StepIrTb();
    jit_env.StepJitTb(100);
    AssertStatesIdentical(ir_env, jit_env, "lazy_instret_mid_tb_fault_tb3");
    EXPECT_TRUE(jit_env.cpu.trap_pending);
    EXPECT_EQ(jit_env.cpu.gpr[11], 18ULL);
    EXPECT_EQ(jit_env.cpu.instret, 19ULL);
  }

  // 2. Review Focus #5: Running a `GuestLoad` TB with `cpu.tlb_ptr == nullptr`
  //    must miss cleanly into the slow path via the pinned dummy TLB in `x21`
  //    without crashing.
  {
    std::vector<uint8_t> load_prog;
    PushU32(load_prog, EncodeI(0, 10, 3U, 11, 0x03U));  // ld x11, 0(x10)
    PushU32(load_prog, 0x00000073U);                    // ecall

    ExecEnv ir_env;
    ExecEnv jit_env;
    ir_env.WriteBytes(kDramBase, load_prog);
    jit_env.WriteBytes(kDramBase, load_prog);
    ASSERT_TRUE(ir_env.bus.WritePhys(kDramBase + 0x4000ULL, 8, 0x1122334455667788ULL));
    ASSERT_TRUE(jit_env.bus.WritePhys(kDramBase + 0x4000ULL, 8, 0x1122334455667788ULL));

    ir_env.cpu.pc = kDramBase;
    jit_env.cpu.pc = kDramBase;
    ir_env.cpu.gpr[10] = kDramBase + 0x4000ULL;
    jit_env.cpu.gpr[10] = kDramBase + 0x4000ULL;
    jit_env.cpu.tlb_ptr = nullptr;

    ir_env.StepIrTb();
    jit_env.StepJitTb(100);
    AssertStatesIdentical(ir_env, jit_env, "null_tlb_ptr_slow_path");
    EXPECT_EQ(jit_env.cpu.gpr[11], 0x1122334455667788ULL);
    EXPECT_EQ(jit_env.cpu.tlb_ptr, nullptr);
  }

  // 3. `Arm64BackendConfig::enable_inline_stats` gating:
  //    `false` (default) emits smaller machine code and leaves `tlb_hits == 0`
  //    and `indirect_cache_hits == 0`; `true` increments both counters!
  {
    std::vector<uint8_t> prog;
    PushU32(prog, EncodeI(0, 10, 3U, 11, 0x03U));  // ld x11, 0(x10)
    PushU32(prog, EncodeI(0, 12, 0U, 0, 0x67U));   // jr x12 (ExitIndirect)

    ExecEnv env_off;
    env_off.WriteBytes(kDramBase, prog);
    env_off.cpu.pc = kDramBase;
    env_off.cpu.gpr[10] = kDramBase + 0x4000ULL;
    env_off.cpu.gpr[12] = kDramBase;

    IrBlock blk =
        env_off.translator.TranslateBlock(env_off.cpu, env_off.csrs, env_off.mmu, kDramBase);

    auto backend_off = prism::CreateHostJitBackend(env_off.trampoline, env_off.helpers,
                                                   JitBackendOptions{.enable_inline_stats = false})
                           .Value();
    auto backend_on = prism::CreateHostJitBackend(env_off.trampoline, env_off.helpers,
                                                  JitBackendOptions{.enable_inline_stats = true})
                          .Value();

    const auto tb_off_res = backend_off->Compile(blk, env_off.code_cache);
    const auto tb_on_res = backend_on->Compile(blk, env_off.code_cache);
    ASSERT_TRUE(tb_off_res.IsOk()) << tb_off_res.GetStatus().Message();
    ASSERT_TRUE(tb_on_res.IsOk()) << tb_on_res.GetStatus().Message();
    const CompiledTb& tb_off = tb_off_res.Value();
    const CompiledTb& tb_on = tb_on_res.Value();

    EXPECT_LT(tb_off.code_size, tb_on.code_size);

    // Warm SoftTLB + JumpCache pointing back to `tb_off.entry`.
    std::array<prism::JumpCacheEntry, prism::kJumpCacheSize> jc{};
    const size_t jc_slot = (kDramBase >> 1) & (prism::kJumpCacheSize - 1U);
    jc[jc_slot] = prism::JumpCacheEntry{kDramBase, tb_off.entry};
    env_off.cpu.jump_cache_ptr = jc.data();

    env_off.cpu.exec_budget = 10;
    ASSERT_TRUE(env_off.trampoline.Enter(env_off.cpu, tb_off.entry).IsOk());
    EXPECT_EQ(env_off.cpu.tlb_hits, 0ULL);
    EXPECT_EQ(env_off.cpu.indirect_cache_hits, 0ULL);

    // Now point JumpCache to `tb_on.entry` and run with `enable_inline_stats = true`.
    jc[jc_slot] = prism::JumpCacheEntry{kDramBase, tb_on.entry};
    env_off.cpu.pc = kDramBase;
    env_off.cpu.exec_budget = 10;
    ASSERT_TRUE(env_off.trampoline.Enter(env_off.cpu, tb_on.entry).IsOk());
    EXPECT_GT(env_off.cpu.tlb_hits, 0ULL);
    EXPECT_GT(env_off.cpu.indirect_cache_hits, 0ULL);
  }
}

TEST(IrVsJitDiffTest, Rv64fLoadStoreMoveSignInjectAndUnboxParity) {
  const IsaConfig gc_isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  constexpr Addr kDataAddr = kDramBase + 0x4000ULL;
  constexpr Addr kCrossPageAddr = kDramBase + 0x4FFEULL;  // 2 bytes before page boundary!

  std::vector<uint8_t> prog;
  // Enable `mstatus.FS = Initial` (`0x2000`).
  PushU32(prog, EncodeU(2U, 5, 0x37U));                                                 // lui t0, 2
  PushU32(prog, EncodeI(static_cast<int32_t>(prism::csr::kMstatus), 5, 2U, 0, 0x73U));  // csrs
  // Aligned `flw f0, 0(a0)` (`f0` is read-write!), unaligned `flw f1, 1(a0)`,
  // page-crossing `flw f2, 0(a1)`, and `fsw` back to DRAM.
  PushU32(prog, EncodeI(0, 10, 2U, 0, 0x07U));   // flw f0, 0(a0)
  PushU32(prog, EncodeI(1, 10, 2U, 1, 0x07U));   // flw f1, 1(a0)
  PushU32(prog, EncodeI(0, 11, 2U, 2, 0x07U));   // flw f2, 0(a1)
  PushU32(prog, EncodeS(16, 0, 10, 2U, 0x27U));  // fsw f0, 16(a0)
  // `FMV.W.X` / `FMV.X.W` (raw low 32 bits, sign-extended) + `FSGNJ{,N,X}.S` on boxed & unboxed!
  PushU32(prog, EncodeR(0x78U, 0, 12, 0U, 3, 0x53U));  // fmv.w.x f3, a2
  PushU32(prog, EncodeR(0x70U, 0, 3, 0U, 13, 0x53U));  // fmv.x.w a3, f3
  PushU32(prog, EncodeR(0x70U, 0, 4, 0U, 14, 0x53U));  // fmv.x.w a4, f4 (unboxed)
  PushU32(prog, EncodeS(20, 4, 10, 2U, 0x27U));        // fsw f4, 20(a0) (raw)
  PushU32(prog, EncodeR(0x10U, 3, 0, 0U, 5, 0x53U));   // fsgnj.s  f5, f0, f3
  PushU32(prog, EncodeR(0x10U, 3, 0, 1U, 6, 0x53U));   // fsgnjn.s f6, f0, f3
  PushU32(prog, EncodeR(0x10U, 3, 0, 2U, 7, 0x53U));   // fsgnjx.s f7, f0, f3
  PushU32(prog, EncodeR(0x10U, 4, 4, 0U, 8, 0x53U));   // fsgnj.s  f8, f4, f4 (unbox->qNaN)
  PushU32(prog, EncodeR(0x10U, 4, 0, 1U, 9, 0x53U));   // fsgnjn.s f9, f0, f4
  PushU32(prog, 0x00000073U);                          // ecall

  CpuState init{};
  init.pc = kDramBase;
  init.gpr[10] = kDataAddr;
  init.gpr[11] = kCrossPageAddr;
  init.gpr[12] = 0x1111'2222'BF80'0000ULL;  // low 32 = -1.0f
  init.fpr[4] = 0x0000'0000'8000'5678ULL;   // intentionally unboxed!

  auto setup = [](ExecEnv& e) {
    ASSERT_TRUE(e.bus.WritePhys(kDataAddr, 4, 0x4049'0FDBULL));       // ~pi (f32)
    ASSERT_TRUE(e.bus.WritePhys(kDataAddr + 4, 4, 0x1122'3344ULL));
    ASSERT_TRUE(e.bus.WritePhys(kCrossPageAddr, 4, 0xC020'0000ULL));  // -2.5f across page!
  };

  (void)RunAndCompare(prog, init, setup, 64, true, gc_isa);
}

TEST(IrVsJitDiffTest, Rv64dAndRvcFpArithmeticFmaMinMaxCmpCvtParity) {
  const IsaConfig gc_isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  constexpr Addr kDataAddr = kDramBase + 0x4000ULL;

  auto encode_r4 = [](uint32_t rs3, uint32_t fmt, uint32_t rs2, uint32_t rs1, uint32_t rm,
                      uint32_t rd, uint32_t opcode) -> uint32_t {
    return ((rs3 & 0x1FU) << 27) | ((fmt & 0x3U) << 25) | ((rs2 & 0x1FU) << 20) |
           ((rs1 & 0x1FU) << 15) | ((rm & 0x7U) << 12) | ((rd & 0x1FU) << 7) | (opcode & 0x7FU);
  };

  std::vector<uint8_t> prog;
  // Enable `mstatus.FS = Initial`.
  PushU32(prog, EncodeU(2U, 5, 0x37U));
  PushU32(prog, EncodeI(static_cast<int32_t>(prism::csr::kMstatus), 5, 2U, 0, 0x73U));
  // RV64C FP compressed loads/stores: `c.fldsp f0, 0(sp)`, `c.fld f8, 8(x10)`, `c.fsd f8,
  // 16(x10)`, `c.fsdsp f0, 24(sp)`.
  PushU16(prog, 0x2002U);  // c.fldsp f0, 0(sp)  (rd == f0!)
  PushU16(prog, 0x2500U);  // c.fld   f8, 8(x10) (rs1'=2->x10, rd'=0->f8, imm=8)
  PushU16(prog, 0xA900U);  // c.fsd   f8, 16(x10)
  PushU16(prog, 0xAC02U);  // c.fsdsp f0, 24(sp)
  // Arithmetic, FMA, FMIN/FMAX, FSGNJ.D, FEQ/FLT/FLE, FCLASS, and FCVT across all 5 RMs.
  PushU32(prog, EncodeR(0x01U, 8, 0, 0U, 1, 0x53U));     // fadd.d   f1, f0, f8 (RNE)
  PushU32(prog, EncodeR(0x05U, 8, 0, 1U, 2, 0x53U));     // fsub.d   f2, f0, f8 (RTZ)
  PushU32(prog, EncodeR(0x09U, 8, 0, 2U, 3, 0x53U));     // fmul.d   f3, f0, f8 (RDN)
  PushU32(prog, EncodeR(0x0DU, 8, 0, 3U, 4, 0x53U));     // fdiv.d   f4, f0, f8 (RUP)
  PushU32(prog, EncodeR(0x2DU, 0, 1, 4U, 5, 0x53U));     // fsqrt.d  f5, f1     (RMM)
  PushU32(prog, encode_r4(8, 1U, 1, 0, 0U, 6, 0x43U));   // fmadd.d  f6, f0, f1, f8
  PushU32(prog, encode_r4(8, 1U, 1, 0, 0U, 7, 0x47U));   // fmsub.d  f7, f0, f1, f8
  PushU32(prog, encode_r4(8, 1U, 1, 0, 0U, 9, 0x4BU));   // fnmsub.d f9, f0, f1, f8
  PushU32(prog, encode_r4(8, 1U, 1, 0, 0U, 10, 0x4FU));  // fnmadd.d f10, f0, f1, f8
  PushU32(prog, EncodeR(0x15U, 12, 11, 0U, 13, 0x53U));  // fmin.d   f13, -0.0, +0.0
  PushU32(prog, EncodeR(0x15U, 12, 11, 1U, 14, 0x53U));  // fmax.d   f14, -0.0, +0.0
  PushU32(prog, EncodeR(0x11U, 11, 0, 2U, 15, 0x53U));   // fsgnjx.d f15, f0, -0.0
  PushU32(prog, EncodeR(0x51U, 8, 0, 2U, 11, 0x53U));    // feq.d    a1, f0, f8
  PushU32(prog, EncodeR(0x51U, 8, 0, 1U, 12, 0x53U));    // flt.d    a2, f0, f8
  PushU32(prog, EncodeR(0x51U, 8, 0, 0U, 13, 0x53U));    // fle.d    a3, f0, f8
  PushU32(prog, EncodeR(0x71U, 0, 11, 1U, 14, 0x53U));   // fclass.d a4, -0.0
  PushU32(prog, EncodeR(0x20U, 1, 5, 0U, 16, 0x53U));    // fcvt.s.d f16, f5
  PushU32(prog, EncodeR(0x21U, 0, 16, 0U, 17, 0x53U));   // fcvt.d.s f17, f16
  PushU32(prog, EncodeR(0x61U, 1, 18, 4U, 15, 0x53U));   // fcvt.wu.d a5, 2^31 (Sext32!)
  PushU32(prog, EncodeR(0x69U, 2, 15, 0U, 19, 0x53U));   // fcvt.d.l  f19, a5
  PushU32(prog, EncodeR(0x71U, 0, 19, 0U, 16, 0x53U));   // fmv.x.d   a6, f19
  PushU32(prog, EncodeR(0x79U, 0, 16, 0U, 20, 0x53U));   // fmv.d.x   f20, a6
  PushU32(prog, 0x00000073U);                            // ecall

  CpuState init{};
  init.pc = kDramBase;
  init.gpr[2] = kDataAddr;                  // sp
  init.gpr[10] = kDataAddr;                 // a0
  init.fpr[11] = 0x8000'0000'0000'0000ULL;  // -0.0
  init.fpr[12] = 0x0000'0000'0000'0000ULL;  // +0.0
  init.fpr[18] = 0x41E0'0000'0000'0000ULL;  // 2147483648.0 (tests RV64 Sext32 on FCVT.WU.D)

  auto setup = [](ExecEnv& e) {
    ASSERT_TRUE(e.bus.WritePhys(kDataAddr, 8, 0x4004'0000'0000'0000ULL));      // 2.5
    ASSERT_TRUE(e.bus.WritePhys(kDataAddr + 8, 8, 0x3FF8'0000'0000'0000ULL));  // 1.5
  };

  (void)RunAndCompare(prog, init, setup, 64, true, gc_isa);
}

TEST(IrVsJitDiffTest, Rv64fdFsLifecycleFaultingLoadAndDynamicFrmTrapParity) {
  const IsaConfig gc_isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();

  // 1. Faulting `FLW` from unmapped address under `FS == Clean` must leave `FS == Clean`
  //    identically in both IR interpreter and ARM64 JIT.
  {
    std::vector<uint8_t> prog;
    PushU32(prog, EncodeU(4U, 5, 0x37U));         // lui t0, 4 (`0x4000` = FS Clean)
    PushU32(prog, EncodeI(static_cast<int32_t>(prism::csr::kMstatus), 5, 1U, 0, 0x73U));
    PushU32(prog, EncodeI(0, 10, 2U, 0, 0x07U));  // flw f0, 0(a0) -> unmapped fault!

    CpuState init{};
    init.pc = kDramBase;
    init.gpr[10] = 0x5000'0000ULL;  // unmapped address

    (void)RunAndCompare(prog, init, {}, 16, true, gc_isa);
  }

  // 2. Dynamic `frm = 5` causes `IllegalInstruction` on `FADD.D` with `rm = 7 (DYN)`.
  {
    std::vector<uint8_t> prog;
    PushU32(prog, EncodeU(2U, 5, 0x37U));  // FS = Initial
    PushU32(prog, EncodeI(static_cast<int32_t>(prism::csr::kMstatus), 5, 2U, 0, 0x73U));
    PushU32(prog,
            EncodeI(static_cast<int32_t>(prism::csr::kFrm), 5, 5U, 0, 0x73U));  // csrrwi frm, 5
    PushU32(prog, EncodeR(0x01U, 1, 0, 7U, 2, 0x53U));  // fadd.d f2, f0, f1 (DYN -> trap!)

    CpuState init{};
    init.pc = kDramBase;

    (void)RunAndCompare(prog, init, {}, 16, true, gc_isa);
  }
}

TEST(IrVsJitDiffTest, Rv64BitmanipAll43InstructionsEdgeCasesAliasingAndSpills) {
  const IsaConfig b_isa = IsaConfig::Parse("rv64gc_zba_zbb_zbc_zbs_zicntr_sstc").Value();

  auto enc_r = [](uint32_t match, uint32_t rd, uint32_t rs1, uint32_t rs2) -> uint32_t {
    return match | (rd << 7) | (rs1 << 15) | (rs2 << 20);
  };
  auto enc_u = [](uint32_t match, uint32_t rd, uint32_t rs1) -> uint32_t {
    return match | (rd << 7) | (rs1 << 15);
  };
  auto enc_sh = [](uint32_t match, uint32_t rd, uint32_t rs1, uint32_t shamt) -> uint32_t {
    return match | (rd << 7) | (rs1 << 15) | (shamt << 20);
  };

  // Block 1: Exercise all 43 instructions across diverse edge inputs (`0`, `-1`,
  // `INT64_MIN`, `INT32_MIN`, mixed zero/non-zero bytes, high-bit shifts) and
  // verify bit-identical GPR state between `IrInterpreter` and host JIT.
  const std::array<std::pair<uint64_t, uint64_t>, 6> input_pairs = {{
      {0ULL, 0ULL},
      {0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL},
      {0x8000'0000'0000'0000ULL, 0x7FFF'FFFF'FFFF'FFFFULL},
      {0xFFFF'FFFF'8000'0000ULL, 0x0000'0000'7FFF'FFFFULL},
      {0x0080'0100'FF00'0001ULL, 0x0000'0000'0000'003FULL},
      {0xD3A7'91F5'4C2E'8B03ULL, 0x9E37'79B9'7F4A'7C15ULL},
  }};

  std::vector<uint8_t> prog;
  // Zba (8 instructions): x3..x10 (also exercises adjacent `SHL` + `ADD` fusion).
  PushU32(prog, enc_r(0x0800003BU, 3, 1, 2));     // add.uw
  PushU32(prog, enc_r(0x20002033U, 4, 1, 2));     // sh1add
  PushU32(prog, enc_r(0x2000203BU, 5, 1, 2));     // sh1add.uw
  PushU32(prog, enc_r(0x20004033U, 6, 1, 2));     // sh2add
  PushU32(prog, enc_r(0x2000403BU, 7, 1, 2));     // sh2add.uw
  PushU32(prog, enc_r(0x20006033U, 8, 1, 2));     // sh3add
  PushU32(prog, enc_r(0x2000603BU, 9, 1, 2));     // sh3add.uw
  PushU32(prog, enc_sh(0x0800101BU, 10, 1, 37));  // slli.uw #37

  // Zbb (24 instructions): fold into x11..x25 across multiple ops.
  PushU32(prog, enc_r(0x40007033U, 11, 1, 2));    // andn
  PushU32(prog, enc_r(0x40006033U, 12, 1, 2));    // orn
  PushU32(prog, enc_r(0x40004033U, 13, 1, 2));    // xnor
  PushU32(prog, enc_u(0x60001013U, 14, 1));       // clz
  PushU32(prog, enc_u(0x60101013U, 15, 1));       // ctz
  PushU32(prog, enc_u(0x60201013U, 16, 1));       // cpop
  PushU32(prog, enc_u(0x6000101BU, 17, 1));       // clzw
  PushU32(prog, enc_u(0x6010101BU, 18, 1));       // ctzw
  PushU32(prog, enc_u(0x6020101BU, 19, 1));       // cpopw
  PushU32(prog, enc_r(0x0A004033U, 20, 1, 2));    // min
  PushU32(prog, enc_r(0x0A005033U, 21, 1, 2));    // minu
  PushU32(prog, enc_r(0x0A006033U, 22, 1, 2));    // max
  PushU32(prog, enc_r(0x0A007033U, 23, 1, 2));    // maxu
  PushU32(prog, enc_u(0x60401013U, 24, 1));       // sext.b
  PushU32(prog, enc_u(0x60501013U, 25, 1));       // sext.h
  PushU32(prog, enc_u(0x0800403BU, 26, 1));       // zext.h
  PushU32(prog, enc_r(0x60001033U, 27, 1, 2));    // rol
  PushU32(prog, enc_r(0x60005033U, 28, 1, 2));    // ror
  PushU32(prog, enc_sh(0x60005013U, 29, 1, 19));  // rori #19
  PushU32(prog, enc_r(0x6000103BU, 30, 1, 2));    // rolw
  PushU32(prog, enc_r(0x6000503BU, 31, 1, 2));    // rorw
  // Mix remaining Zbb/Zbc/Zbs ops into live registers (forcing spills + aliasing).
  PushU32(prog, enc_sh(0x6000501BU, 3, 3, 13));    // roriw #13 (rd == rs1)
  PushU32(prog, enc_u(0x28705013U, 4, 1));         // orc.b
  PushU32(prog, enc_u(0x6B805013U, 5, 1));         // rev8
  PushU32(prog, enc_r(0x0A001033U, 6, 1, 2));      // clmul
  PushU32(prog, enc_r(0x0A002033U, 7, 1, 2));      // clmulr
  PushU32(prog, enc_r(0x0A003033U, 8, 1, 2));      // clmulh
  PushU32(prog, enc_r(0x28001033U, 9, 1, 2));      // bset
  PushU32(prog, enc_sh(0x28001013U, 10, 1, 41));   // bseti #41
  PushU32(prog, enc_r(0x48001033U, 11, 11, 2));    // bclr (rd == rs1)
  PushU32(prog, enc_sh(0x48001013U, 12, 12, 63));  // bclri #63
  PushU32(prog, enc_r(0x68001033U, 13, 1, 13));    // binv (rd == rs2)
  PushU32(prog, enc_sh(0x68001013U, 14, 14, 0));   // binvi #0
  PushU32(prog, enc_r(0x48005033U, 15, 1, 2));     // bext
  PushU32(prog, enc_sh(0x48005013U, 16, 1, 63));   // bexti #63
  // Also test `rs1 == rs2` aliasing on `min`/`max`/`clmul`/`rol`/`sh2add` and `rori #0`.
  PushU32(prog, enc_r(0x0A006033U, 17, 20, 20));  // max x17, x20, x20
  PushU32(prog, enc_r(0x0A001033U, 18, 21, 21));  // clmul x18, x21, x21
  PushU32(prog, enc_r(0x20004033U, 19, 22, 22));  // sh2add x19, x22, x22
  PushU32(prog, enc_sh(0x60005013U, 20, 20, 0));  // rori #0
  PushU32(prog, enc_sh(0x6000501BU, 21, 21, 0));  // roriw #0

  for (const auto& [v1, v2] : input_pairs) {
    CpuState init{};
    init.pc = kDramBase;
    init.gpr[1] = v1;
    init.gpr[2] = v2;
    (void)RunAndCompare(prog, init, {}, 128, true, b_isa);
  }
}

TEST(IrVsJitDiffTest, Rv64BitmanipScalarFallbackParity) {
#if defined(PRISM_HOST_ARM64)
  const IsaConfig b_isa = IsaConfig::Parse("rv64gc_zba_zbb_zbc_zbs_zicntr_sstc").Value();
  const RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();

  auto tramp_res = prism::GetSharedHostTrampoline();
  ASSERT_TRUE(tramp_res.IsOk());
  auto cache_res = CodeCache::Create(64U * 1024U);
  ASSERT_TRUE(cache_res.IsOk());

  // Force the inline scalar `CLMUL*` fallback on ARM64 to verify parity with `IrInterpreter`.
  prism::Arm64Backend scalar_backend(
      *tramp_res.Value(), helpers,
      prism::Arm64BackendConfig{
          .enable_inline_stats = false, .verify_ir = true, .force_scalar_clmul = true});

  auto enc_r = [](uint32_t match, uint32_t rd, uint32_t rs1, uint32_t rs2) -> uint32_t {
    return match | (rd << 7) | (rs1 << 15) | (rs2 << 20);
  };

  std::vector<uint8_t> prog;
  PushU32(prog, enc_r(0x0A001033U, 3, 1, 2));  // clmul  x3, x1, x2
  PushU32(prog, enc_r(0x0A003033U, 4, 1, 2));  // clmulh x4, x1, x2
  PushU32(prog, enc_r(0x0A002033U, 5, 1, 2));  // clmulr x5, x1, x2
  PushU32(prog, enc_r(0x0A001033U, 1, 1, 2));  // clmul  x1, x1, x2 (rd == rs1)
  PushU32(prog, enc_r(0x0A003033U, 2, 1, 2));  // clmulh x2, x1, x2 (rd == rs2)
  PushU32(prog, enc_r(0x0A002033U, 6, 2, 2));  // clmulr x6, x2, x2 (rs1 == rs2)

  ExecEnv env(b_isa);
  for (size_t i = 0; i < prog.size(); ++i) {
    ASSERT_TRUE(env.bus.WritePhys(kDramBase + i, 1, prog[i]));
  }

  const IrBlock block =
      env.translator.TranslateBlock(env.cpu, env.csrs, env.mmu, kDramBase, nullptr, 0U, false);
  auto compiled_res = scalar_backend.Compile(block, cache_res.Value());
  ASSERT_TRUE(compiled_res.IsOk()) << compiled_res.GetStatus().Message();
  const CompiledTb tb = compiled_res.Value();
  ASSERT_NE(tb.entry, nullptr);

  const std::array<std::pair<uint64_t, uint64_t>, 5> cases = {{
      {0ULL, 0ULL},
      {0ULL, 0xFFFF'FFFF'FFFF'FFFFULL},
      {0x8000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL},
      {0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL},
      {0xD3A7'91F5'4C2E'8B03ULL, 0x9E37'79B9'7F4A'7C15ULL},
  }};

  for (const auto& [v1, v2] : cases) {
    CpuState ir_cpu{};
    ir_cpu.pc = kDramBase;
    ir_cpu.gpr[1] = v1;
    ir_cpu.gpr[2] = v2;
    prism::RunIrBlock(block, ir_cpu, prism::IrRuntimeHooks{});

    CpuState jit_cpu{};
    jit_cpu.pc = kDramBase;
    jit_cpu.exec_budget = 64;
    jit_cpu.gpr[1] = v1;
    jit_cpu.gpr[2] = v2;
    ASSERT_TRUE(tramp_res.Value()->Enter(jit_cpu, tb.entry).IsOk());

    for (size_t r = 0; r < 32U; ++r) {
      EXPECT_EQ(jit_cpu.gpr[r], ir_cpu.gpr[r]) << "GPR x" << r;
    }
  }
#elif defined(PRISM_HOST_X86_64)
  const IsaConfig b_isa = IsaConfig::Parse("rv64gc_zba_zbb_zbc_zbs_zicntr_sstc").Value();
  const RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();

  auto tramp_res = prism::GetSharedHostTrampoline();
  ASSERT_TRUE(tramp_res.IsOk());
  auto cache_res = CodeCache::Create(64U * 1024U);
  ASSERT_TRUE(cache_res.IsOk());

  // Force pure baseline AMD64 fallbacks (`bsr`/`bsf`, SWAR popcount, `not+and`,
  // scalar `clmul*`) on x86_64 CI runners that support BMI1/LZCNT/POPCNT/PCLMULQDQ.
  prism::X86_64Backend baseline_backend(
      *tramp_res.Value(), helpers,
      prism::X86_64BackendConfig{
          .enable_inline_stats = false, .verify_ir = true, .force_baseline_bitmanip = true});

  auto enc_r = [](uint32_t match, uint32_t rd, uint32_t rs1, uint32_t rs2) -> uint32_t {
    return match | (rd << 7) | (rs1 << 15) | (rs2 << 20);
  };
  auto enc_u = [](uint32_t match, uint32_t rd, uint32_t rs1) -> uint32_t {
    return match | (rd << 7) | (rs1 << 15);
  };

  std::vector<uint8_t> prog;
  PushU32(prog, enc_r(0x40007033U, 3, 1, 2));   // andn
  PushU32(prog, enc_u(0x60001013U, 4, 1));      // clz
  PushU32(prog, enc_u(0x6000101BU, 5, 1));      // clzw
  PushU32(prog, enc_u(0x60101013U, 6, 1));      // ctz
  PushU32(prog, enc_u(0x6010101BU, 7, 1));      // ctzw
  PushU32(prog, enc_u(0x60201013U, 8, 1));      // cpop
  PushU32(prog, enc_u(0x6020101BU, 9, 1));      // cpopw
  PushU32(prog, enc_r(0x0A001033U, 10, 1, 2));  // clmul
  PushU32(prog, enc_r(0x0A003033U, 11, 1, 2));  // clmulh
  PushU32(prog, enc_r(0x0A002033U, 12, 1, 2));  // clmulr
  // Force high register pressure (spilled destinations on SWAR `cpop` & scalar `clmul`).
  PushU32(prog, enc_u(0x60201013U, 13, 3));  // cpop
  PushU32(prog, enc_r(0x0A001033U, 14, 10, 11));
  PushU32(prog, enc_r(0x0A002033U, 15, 11, 12));

  ExecEnv env(b_isa);
  for (size_t i = 0; i < prog.size(); ++i) {
    ASSERT_TRUE(env.bus.WritePhys(kDramBase + i, 1, prog[i]));
  }

  const IrBlock block =
      env.translator.TranslateBlock(env.cpu, env.csrs, env.mmu, kDramBase, nullptr, 0U, false);
  auto compiled_res = baseline_backend.Compile(block, cache_res.Value());
  ASSERT_TRUE(compiled_res.IsOk()) << compiled_res.GetStatus().Message();
  const CompiledTb tb = compiled_res.Value();
  ASSERT_NE(tb.entry, nullptr);

  const std::array<std::pair<uint64_t, uint64_t>, 5> cases = {{
      {0ULL, 0ULL},
      {0xFFFF'FFFF'0000'0000ULL, 0xFFFF'FFFF'FFFF'FFFFULL},
      {0x8000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL},
      {0xFFFF'FFFF'FFFF'FFFFULL, 0x0000'0000'0000'0001ULL},
      {0xD3A7'91F5'4C2E'8B03ULL, 0x9E37'79B9'7F4A'7C15ULL},
  }};

  for (const auto& [v1, v2] : cases) {
    CpuState ir_cpu{};
    ir_cpu.pc = kDramBase;
    ir_cpu.gpr[1] = v1;
    ir_cpu.gpr[2] = v2;
    prism::RunIrBlock(block, ir_cpu, prism::IrRuntimeHooks{});

    CpuState jit_cpu{};
    jit_cpu.pc = kDramBase;
    jit_cpu.exec_budget = 64;
    jit_cpu.gpr[1] = v1;
    jit_cpu.gpr[2] = v2;
    ASSERT_TRUE(tramp_res.Value()->Enter(jit_cpu, tb.entry).IsOk());

    for (size_t r = 0; r < 32U; ++r) {
      EXPECT_EQ(jit_cpu.gpr[r], ir_cpu.gpr[r]) << "GPR x" << r;
    }
  }
#endif
}

TEST(IrVsJitDiffTest, Rv64ZicondAndCmoInlineFastPathSlowPathSmcLrScAndTraps) {
  const IsaConfig isa =
      IsaConfig::Parse("rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc").Value();
  auto enc_r = [](uint32_t base, uint32_t rd, uint32_t rs1, uint32_t rs2) -> uint32_t {
    return base | (rd << 7) | (rs1 << 15) | (rs2 << 20);
  };
  auto enc_cbo = [](uint32_t base, uint32_t rs1) -> uint32_t { return base | (rs1 << 15); };
  constexpr uint32_t kCzeroEqz = 0x0E005033U;
  constexpr uint32_t kCzeroNez = 0x0E007033U;
  constexpr uint32_t kCboInval = 0x0000200FU;
  constexpr uint32_t kCboClean = 0x0010200FU;
  constexpr uint32_t kCboFlush = 0x0020200FU;
  constexpr uint32_t kCboZero = 0x0040200FU;

  // 1. `Zicond` (`czero.eqz` / `czero.nez`): edge inputs, aliasing (`rd == rs1`,
  //    `rd == rs2`, `rs1 == rs2`), and spilled operands under register pressure.
  {
    std::vector<uint8_t> prog;
    PushU32(prog, enc_r(kCzeroEqz, 3, 1, 2));  // Distinct regs
    PushU32(prog, enc_r(kCzeroNez, 4, 1, 2));  // Distinct regs
    PushU32(prog, enc_r(kCzeroEqz, 5, 5, 2));  // `rd == rs1`
    PushU32(prog, enc_r(kCzeroNez, 6, 1, 6));  // `rd == rs2`
    PushU32(prog, enc_r(kCzeroEqz, 7, 7, 7));  // `rd == rs1 == rs2`
    PushU32(prog, enc_r(kCzeroNez, 8, 8, 8));  // `rd == rs1 == rs2`
    // Live chain creating register pressure across 22 temps.
    for (uint32_t r = 10; r <= 28; ++r) {
      PushU32(prog, enc_r((r % 2U == 0U) ? kCzeroEqz : kCzeroNez, r, r - 9U, (r % 3U) + 1U));
    }

    const std::array<std::pair<uint64_t, uint64_t>, 5> cases = {{
        {0ULL, 0ULL},
        {0xDEAD'BEEF'CAFE'BABEULL, 0ULL},
        {0xDEAD'BEEF'CAFE'BABEULL, 1ULL},
        {0x8000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL},
        {0x1234'5678'9ABC'DEF0ULL, ~uint64_t{0}},
    }};

    for (const auto& [v1, v2] : cases) {
      ExecEnv ir(isa);
      ExecEnv jit(isa);
      ir.WriteBytes(kDramBase, prog);
      jit.WriteBytes(kDramBase, prog);
      ir.cpu.pc = jit.cpu.pc = kDramBase;
      for (size_t r = 1; r < 10U; ++r) {
        const uint64_t val = (r % 2U == 1U) ? v1 : v2;
        ir.cpu.gpr[r] = jit.cpu.gpr[r] = val;
      }
      ir.StepIrTb();
      jit.StepJitTb();
      AssertStatesIdentical(ir, jit, "Zicond edge/aliasing/pressure");
    }
  }

  // 2. `Zicboz` (`cbo.zero`): cold SoftTLB miss -> warm inline SoftTLB hit,
  //    unaligned `rs1`, surrounding guard bytes, and LR/SC reservation invalidation.
  {
    const uint64_t buf_pa = kDramBase + 0x10000ULL;
    // `cbo.zero (x10)` (cold miss, clears [buf_pa+0x40..0x80)),
    // `cbo.zero (x11)` (warm inline SoftTLB hit on same page, clears [buf_pa+0x80..0xC0)),
    // `lr.d x12, (x13)`, `cbo.zero (x13)` (must invalidate reservation), `sc.d x14, x15, (x13)`.
    std::vector<uint8_t> prog;
    PushU32(prog, enc_cbo(kCboZero, 10));
    PushU32(prog, enc_cbo(kCboZero, 11));
    PushU32(prog, 0x1000302FU | (12U << 7) | (13U << 15));                // lr.d x12, (x13)
    PushU32(prog, enc_cbo(kCboZero, 13));                                 // cbo.zero (x13)
    PushU32(prog, 0x1800302FU | (14U << 7) | (13U << 15) | (15U << 20));  // sc.d x14, x15, (x13)

    ExecEnv ir(isa);
    ExecEnv jit(isa);
    ir.WriteBytes(kDramBase, prog);
    jit.WriteBytes(kDramBase, prog);
    std::memset(ir.bus.DramHostPtr(buf_pa, 0x200U), 0xA5, 0x200U);
    std::memset(jit.bus.DramHostPtr(buf_pa, 0x200U), 0xA5, 0x200U);

    ir.cpu.pc = jit.cpu.pc = kDramBase;
    ir.cpu.gpr[10] = jit.cpu.gpr[10] = buf_pa + 0x5BULL;   // Unaligned inside [0x40, 0x80)
    ir.cpu.gpr[11] = jit.cpu.gpr[11] = buf_pa + 0x87ULL;   // Unaligned inside [0x80, 0xC0)
    ir.cpu.gpr[13] = jit.cpu.gpr[13] = buf_pa + 0x100ULL;  // LR/SC + cbo.zero block [0x100, 0x140)
    ir.cpu.gpr[15] = jit.cpu.gpr[15] = 0x1122'3344'5566'7788ULL;

    ir.StepIrTb();
    jit.StepJitTb();
    AssertStatesIdentical(ir, jit, "Zicboz fast+slow+LR/SC");
    EXPECT_EQ(jit.cpu.gpr[14], 1ULL);  // `sc.d` MUST fail after overlapping `cbo.zero`!

    const uint8_t* jit_mem = jit.bus.DramHostPtr(buf_pa, 0x200U);
    const uint8_t* ir_mem = ir.bus.DramHostPtr(buf_pa, 0x200U);
    ASSERT_EQ(std::memcmp(jit_mem, ir_mem, 0x200U), 0);
    EXPECT_EQ(jit_mem[0x3F], 0xA5U);
    EXPECT_EQ(jit_mem[0x40], 0x00U);
    EXPECT_EQ(jit_mem[0xBF], 0x00U);
    EXPECT_EQ(jit_mem[0xC0], 0xA5U);
    EXPECT_EQ(jit_mem[0x100], 0x00U);
    EXPECT_EQ(jit_mem[0x13F], 0x00U);
    EXPECT_EQ(jit_mem[0x140], 0xA5U);
  }

  // 3. `cbo.zero` mid-TB page fault in a `pcrel` U-mode TB with prior dirty GPR
  //    write + `menvcfg.CBZE == 0` illegal trap + `Zicbom` `CBIE=01` vs `CBIE=11`.
  {
    const uint64_t l2_pt = kDramBase + 0x18000ULL;
    const uint64_t l1_pt = kDramBase + 0x19000ULL;
    const uint64_t l0_pt = kDramBase + 0x1A000ULL;
    const uint64_t code_pa = kDramBase + 0x1C000ULL;
    const uint64_t ro_pa = kDramBase + 0x1D000ULL;
    const uint64_t va_code = 0x0000'0000'1000'0000ULL;
    const uint64_t va_ro = 0x0000'0000'1000'1000ULL;

    auto setup_paged = [&](ExecEnv& e, PrivMode priv, uint64_t menvcfg, uint64_t senvcfg,
                           const std::vector<uint8_t>& code) {
      e.WriteBytes(code_pa, code);
      constexpr uint64_t kV = 1ULL << 0;
      constexpr uint64_t kR = 1ULL << 1;
      constexpr uint64_t kX = 1ULL << 3;
      constexpr uint64_t kU = 1ULL << 4;
      constexpr uint64_t kA = 1ULL << 6;
      const uint64_t u_flag = (priv == PrivMode::USER) ? kU : 0ULL;
      auto map = [&](uint64_t va, uint64_t pa, uint64_t flags) {
        const uint64_t vpn2 = (va >> 30) & 0x1FFULL;
        const uint64_t vpn1 = (va >> 21) & 0x1FFULL;
        const uint64_t vpn0 = (va >> 12) & 0x1FFULL;
        ASSERT_TRUE(e.bus.WritePhys(l2_pt + vpn2 * 8, 8, ((l1_pt >> 12) << 10) | kV));
        ASSERT_TRUE(e.bus.WritePhys(l1_pt + vpn1 * 8, 8, ((l0_pt >> 12) << 10) | kV));
        ASSERT_TRUE(e.bus.WritePhys(l0_pt + vpn0 * 8, 8, ((pa >> 12) << 10) | flags));
      };
      map(va_code, code_pa, kV | kR | kX | u_flag | kA);
      map(va_ro, ro_pa, kV | kR | u_flag | kA);

      bool ctx = false;
      e.cpu.priv = PrivMode::MACHINE;
      ASSERT_TRUE(e.csrs.Write(prism::csr::kMenvcfg, e.cpu, menvcfg, ctx));
      ASSERT_TRUE(e.csrs.Write(prism::csr::kSenvcfg, e.cpu, senvcfg, ctx));
      ASSERT_TRUE(e.csrs.Write(
          prism::csr::kSatp, e.cpu,
          (prism::csr::kSatpModeSv39 << prism::csr::kSatpModeShift) | (l2_pt >> 12), ctx));
      e.cpu.priv = priv;
      e.cpu.pc = va_code;
      e.cpu.pc_page_base = va_code & ~prism::kPageMask;
      e.mmu.SyncActiveTlb(e.cpu, e.csrs);
    };

    // 3a. Prior dirty GPR (`addi x5, x0, 77`) + faulting `cbo.zero (x10)` on RO page in U-mode
    // `pcrel`.
    std::vector<uint8_t> fault_prog;
    PushU32(fault_prog, 0x04D00293U);            // addi x5, x0, 77
    PushU32(fault_prog, enc_cbo(kCboZero, 10));  // cbo.zero (x10) -> STORE_AMO_PAGE_FAULT
    PushU32(fault_prog, 0x00100313U);            // addi x6, x0, 1 (must NOT run)

    ExecEnv ir_f(isa);
    ExecEnv jit_f(isa);
    setup_paged(ir_f, PrivMode::USER, prism::csr::kEnvcfgCbze, prism::csr::kEnvcfgCbze, fault_prog);
    setup_paged(jit_f, PrivMode::USER, prism::csr::kEnvcfgCbze, prism::csr::kEnvcfgCbze,
                fault_prog);
    ir_f.cpu.gpr[10] = jit_f.cpu.gpr[10] = va_ro + 0x25ULL;
    ir_f.StepIrTb(/*pcrel=*/true);
    jit_f.StepJitTb(/*budget=*/1000, /*pcrel=*/true);
    AssertStatesIdentical(ir_f, jit_f, "cbo.zero mid-TB fault + pcrel");
    EXPECT_TRUE(jit_f.cpu.trap_pending);
    EXPECT_EQ(jit_f.cpu.pending_trap.code,
              static_cast<uint64_t>(prism::ExceptionCode::STORE_AMO_PAGE_FAULT));
    EXPECT_EQ(jit_f.cpu.pending_trap.tval, va_ro + 0x25ULL);
    EXPECT_EQ(jit_f.cpu.pc, va_code + 4ULL);
    EXPECT_EQ(jit_f.cpu.gpr[5], 77ULL);
    EXPECT_EQ(jit_f.cpu.gpr[6], 0ULL);

    // 3b. U-mode `senvcfg.CBZE == 0` -> `IllegalInstruction` with exact `raw` as `tval`.
    ExecEnv ir_ill(isa);
    ExecEnv jit_ill(isa);
    setup_paged(ir_ill, PrivMode::USER, prism::csr::kEnvcfgCbze, 0ULL, fault_prog);
    setup_paged(jit_ill, PrivMode::USER, prism::csr::kEnvcfgCbze, 0ULL, fault_prog);
    ir_ill.cpu.gpr[10] = jit_ill.cpu.gpr[10] = va_ro;
    ir_ill.StepIrTb();
    jit_ill.StepJitTb();
    AssertStatesIdentical(ir_ill, jit_ill, "cbo.zero senvcfg.CBZE==0 trap");
    EXPECT_TRUE(jit_ill.cpu.trap_pending);
    EXPECT_EQ(jit_ill.cpu.pending_trap.code,
              static_cast<uint64_t>(prism::ExceptionCode::ILLEGAL_INSTRUCTION));
    EXPECT_EQ(jit_ill.cpu.pending_trap.tval, enc_cbo(kCboZero, 10));

    // 3c. `Zicbom`: `cbo.clean`, `cbo.flush`, and `cbo.inval` with `CBIE=01` succeed on RO page,
    //     while `cbo.inval` with `CBIE=11` faults with `STORE_AMO_PAGE_FAULT` (`tval == rs1`).
    std::vector<uint8_t> cbom_prog;
    PushU32(cbom_prog, enc_cbo(kCboClean, 10));
    PushU32(cbom_prog, enc_cbo(kCboFlush, 10));
    PushU32(cbom_prog, enc_cbo(kCboInval, 10));
    PushU32(cbom_prog, 0x02A00293U);  // addi x5, x0, 42
    PushU32(cbom_prog, 0x0000006FU);  // jal x0, 0 (terminates TB cleanly)

    const uint64_t cbie_flush =
        prism::csr::kEnvcfgCbcfe | (prism::csr::kEnvcfgCbieFlush << prism::csr::kEnvcfgCbieShift);
    ExecEnv ir_m1(isa);
    ExecEnv jit_m1(isa);
    setup_paged(ir_m1, PrivMode::SUPERVISOR, cbie_flush, 0ULL, cbom_prog);
    setup_paged(jit_m1, PrivMode::SUPERVISOR, cbie_flush, 0ULL, cbom_prog);
    ir_m1.cpu.gpr[10] = jit_m1.cpu.gpr[10] = va_ro + 0x11ULL;
    ir_m1.StepIrTb();
    jit_m1.StepJitTb();
    AssertStatesIdentical(ir_m1, jit_m1, "Zicbom CBIE=01 RO page");
    EXPECT_FALSE(jit_m1.cpu.trap_pending);
    EXPECT_EQ(jit_m1.cpu.gpr[5], 42ULL);

    const uint64_t cbie_inval =
        prism::csr::kEnvcfgCbcfe | (prism::csr::kEnvcfgCbieInval << prism::csr::kEnvcfgCbieShift);
    ExecEnv ir_m3(isa);
    ExecEnv jit_m3(isa);
    setup_paged(ir_m3, PrivMode::SUPERVISOR, cbie_inval, 0ULL, cbom_prog);
    setup_paged(jit_m3, PrivMode::SUPERVISOR, cbie_inval, 0ULL, cbom_prog);
    ir_m3.cpu.gpr[10] = jit_m3.cpu.gpr[10] = va_ro + 0x11ULL;
    ir_m3.StepIrTb();
    jit_m3.StepJitTb();
    AssertStatesIdentical(ir_m3, jit_m3, "Zicbom CBIE=11 RO page fault");
    EXPECT_TRUE(jit_m3.cpu.trap_pending);
    EXPECT_EQ(jit_m3.cpu.pending_trap.code,
              static_cast<uint64_t>(prism::ExceptionCode::STORE_AMO_PAGE_FAULT));
    EXPECT_EQ(jit_m3.cpu.pending_trap.tval, va_ro + 0x11ULL);
    EXPECT_EQ(jit_m3.cpu.gpr[5], 0ULL);
  }
}

TEST(IrVsJitDiffTest, Rv64PmpSubPageExecutionSvpbmtAndSvnapot) {
  const IsaConfig isa =
      IsaConfig::Parse("rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt")
          .Value();

  // 1. Locked M-mode PMP + S-mode sub-page `NA4` data access + AMO boundary fault:
  //    - Entry 0: 4 KiB NAPOT `code_pa` (`0x8000'0000..0x8000'0FFF`), R|X
  //    - Entry 1: NA4 `data_pa + 0x100` (`0x8001'0100..0x8001'0103`), R|W (sub-page!)
  //    - Entry 2: 4 KiB NAPOT `locked_pa` (`0x8001'1000..0x8001'1FFF`), L=1, R only
  const uint64_t code_pa = kDramBase;
  const uint64_t data_pa = kDramBase + 0x10000ULL;
  const uint64_t locked_pa = kDramBase + 0x11000ULL;

  auto configure_pmp = [&](ExecEnv& e) {
    e.cpu.priv = PrivMode::MACHINE;
    ASSERT_TRUE(
        e.csrs.WriteWithEffects(prism::csr::kPmpaddr0, e.cpu, (code_pa >> 2) | 0x1FFULL).ok);
    ASSERT_TRUE(e.csrs
                    .WriteWithEffects(static_cast<uint16_t>(prism::csr::kPmpaddr0 + 1U), e.cpu,
                                      (data_pa + 0x100ULL) >> 2)
                    .ok);
    ASSERT_TRUE(e.csrs
                    .WriteWithEffects(static_cast<uint16_t>(prism::csr::kPmpaddr0 + 2U), e.cpu,
                                      (locked_pa >> 2) | 0x1FFULL)
                    .ok);
    const uint64_t cfg0 =
        (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpX)
         << 0) |
        (static_cast<uint64_t>(prism::csr::kPmpModeNa4 | prism::csr::kPmpR | prism::csr::kPmpW)
         << 8) |
        (static_cast<uint64_t>(prism::csr::kPmpL | prism::csr::kPmpModeNapot | prism::csr::kPmpR)
         << 16);
    ASSERT_TRUE(e.csrs.WriteWithEffects(prism::csr::kPmpcfg0, e.cpu, cfg0).ok);
    e.mmu.FlushAllTlb();
  };

  // 1a. S-mode `lw`/`sw` inside sub-page NA4 succeeds (slow path, no SoftTLB install),
  //     then `amoadd.w` at `+0x104` (outside NA4) traps with `STORE_AMO_ACCESS_FAULT`.
  {
    std::vector<uint8_t> prog;
    PushU32(prog, 0x00052283U);  // lw x5, 0(x10)         -> succeeds inside NA4
    PushU32(prog, 0x00652023U);  // sw x6, 0(x10)         -> succeeds inside NA4
    PushU32(prog, 0x0075A3AFU);  // amoadd.w x7, x7, (x11)-> faults at +0x104
    PushU32(prog, 0x00100413U);  // addi x8, x0, 1        -> must NOT run

    ExecEnv ir(isa);
    ExecEnv jit(isa);
    ir.WriteBytes(code_pa, prog);
    jit.WriteBytes(code_pa, prog);
    ASSERT_TRUE(ir.bus.WritePhys(data_pa + 0x100ULL, 4, 0x1234'5678ULL));
    ASSERT_TRUE(jit.bus.WritePhys(data_pa + 0x100ULL, 4, 0x1234'5678ULL));
    configure_pmp(ir);
    configure_pmp(jit);

    ir.cpu.priv = jit.cpu.priv = PrivMode::SUPERVISOR;
    ir.cpu.pc = jit.cpu.pc = code_pa;
    ir.cpu.gpr[10] = jit.cpu.gpr[10] = data_pa + 0x100ULL;
    ir.cpu.gpr[11] = jit.cpu.gpr[11] = data_pa + 0x104ULL;
    ir.cpu.gpr[6] = jit.cpu.gpr[6] = 0xCAFE'BABEULL;
    ir.cpu.gpr[7] = jit.cpu.gpr[7] = 1ULL;
    ir.mmu.SyncActiveTlb(ir.cpu, ir.csrs);
    jit.mmu.SyncActiveTlb(jit.cpu, jit.csrs);

    ir.StepIrTb();
    jit.StepJitTb();
    AssertStatesIdentical(ir, jit, "S-mode sub-page NA4 + AMO PMP fault");
    EXPECT_TRUE(jit.cpu.trap_pending);
    EXPECT_EQ(jit.cpu.pending_trap.code,
              static_cast<uint64_t>(prism::ExceptionCode::STORE_AMO_ACCESS_FAULT));
    EXPECT_EQ(jit.cpu.pending_trap.tval, data_pa + 0x104ULL);
    EXPECT_EQ(jit.cpu.gpr[5], 0x1234'5678ULL);
    EXPECT_EQ(jit.cpu.gpr[8], 0ULL);
    EXPECT_EQ(jit.tlb.EntryFor(prism::TlbBank::SUPERVISOR, data_pa).write_tag,
              prism::kInvalidTlbTag);
  }

  // 1b. Locked M-mode PMP entry (`locked_pa`, `L=1`, R-only): M-mode `ld` passes,
  //     then `cbo.zero` fails with `STORE_AMO_ACCESS_FAULT` (`tval == rs1`).
  {
    constexpr uint32_t kCboZeroX10 = 0x0040200FU | (10U << 15);
    std::vector<uint8_t> prog;
    PushU32(prog, 0x00053283U);  // ld x5, 0(x10)
    PushU32(prog, kCboZeroX10);  // cbo.zero (x10) -> locked M-mode PMP fault
    PushU32(prog, 0x00100313U);  // addi x6, x0, 1 (must NOT run)

    ExecEnv ir(isa);
    ExecEnv jit(isa);
    ir.WriteBytes(code_pa, prog);
    jit.WriteBytes(code_pa, prog);
    ASSERT_TRUE(ir.bus.WritePhys(locked_pa, 8, 0xFACE'B00C'1122'3344ULL));
    ASSERT_TRUE(jit.bus.WritePhys(locked_pa, 8, 0xFACE'B00C'1122'3344ULL));
    configure_pmp(ir);
    configure_pmp(jit);

    ir.cpu.priv = jit.cpu.priv = PrivMode::MACHINE;
    ir.cpu.pc = jit.cpu.pc = code_pa;
    ir.cpu.gpr[10] = jit.cpu.gpr[10] = locked_pa + 0x10ULL;
    ir.mmu.SyncActiveTlb(ir.cpu, ir.csrs);
    jit.mmu.SyncActiveTlb(jit.cpu, jit.csrs);

    ir.StepIrTb();
    jit.StepJitTb();
    AssertStatesIdentical(ir, jit, "M-mode locked PMP R-only + cbo.zero fault");
    EXPECT_TRUE(jit.cpu.trap_pending);
    EXPECT_EQ(jit.cpu.pending_trap.code,
              static_cast<uint64_t>(prism::ExceptionCode::STORE_AMO_ACCESS_FAULT));
    EXPECT_EQ(jit.cpu.pending_trap.tval, locked_pa + 0x10ULL);
    EXPECT_EQ(jit.cpu.gpr[6], 0ULL);
  }

  // 2. `Svpbmt` + `Svnapot` 64 KiB paged execution + `sfence.vma rs1` invalidation parity.
  {
    const uint64_t l2_pt = kDramBase + 0x18000ULL;
    const uint64_t l1_pt = kDramBase + 0x19000ULL;
    const uint64_t l0_pt = kDramBase + 0x1A000ULL;
    const uint64_t napot_pa =
        kDramBase + 0x20000ULL;  // 64 KiB aligned (`0x8002'0000..0x8002'FFFF`).
    const uint64_t va_code = 0x0000'0000'1000'0000ULL;
    const uint64_t va_napot = 0x0000'0000'1001'0000ULL;  // 64 KiB aligned VA.

    // Program: read from sub-page 0 and sub-page 5 of 64 KiB `Svnapot` + `PBMT=NC`,
    // write to sub-page 15, then `sfence.vma x10, x0` (invalidates all 16 4 KiB slots).
    std::vector<uint8_t> prog;
    PushU32(prog, 0x00053283U);  // ld x5, 0(x10)      -> sub-page 0
    PushU32(prog, 0x0005B303U);  // ld x6, 0(x11)      -> sub-page 5
    PushU32(prog, 0x00563023U);  // sd x5, 0(x12)      -> sub-page 15
    PushU32(prog, 0x12050073U);  // sfence.vma x10, x0 -> flushes entire 64 KiB NAPOT block
    PushU32(prog, 0x0000006FU);  // jal x0, 0

    auto setup_sv = [&](ExecEnv& e) {
      e.WriteBytes(code_pa, prog);
      ASSERT_TRUE(e.bus.WritePhys(napot_pa + 0x0000ULL, 8, 0x1111'AAAA'2222'BBBBULL));
      ASSERT_TRUE(e.bus.WritePhys(napot_pa + 0x5000ULL, 8, 0x3333'CCCC'4444'DDDDULL));

      constexpr uint64_t kV = 1ULL << 0;
      constexpr uint64_t kR = 1ULL << 1;
      constexpr uint64_t kW = 1ULL << 2;
      constexpr uint64_t kX = 1ULL << 3;
      constexpr uint64_t kA = 1ULL << 6;
      constexpr uint64_t kD = 1ULL << 7;
      constexpr uint64_t kPbmtNc = uint64_t{1} << 61;
      constexpr uint64_t kNapot = uint64_t{1} << 63;

      const uint64_t vpn2 = (va_code >> 30) & 0x1FFULL;
      const uint64_t vpn1 = (va_code >> 21) & 0x1FFULL;
      ASSERT_TRUE(e.bus.WritePhys(l2_pt + vpn2 * 8, 8, ((l1_pt >> 12) << 10) | kV));
      ASSERT_TRUE(e.bus.WritePhys(l1_pt + vpn1 * 8, 8, ((l0_pt >> 12) << 10) | kV));
      ASSERT_TRUE(e.bus.WritePhys(l0_pt + (((va_code >> 12) & 0x1FFULL) * 8), 8,
                                  ((code_pa >> 12) << 10) | kV | kR | kX | kA));

      const uint64_t napot_pte =
          (((napot_pa >> 12) | 0x8ULL) << 10) | kV | kR | kW | kA | kD | kPbmtNc | kNapot;
      for (uint64_t pg = 0; pg < 16ULL; ++pg) {
        const uint64_t vpn0 = ((va_napot + (pg * 0x1000ULL)) >> 12) & 0x1FFULL;
        ASSERT_TRUE(e.bus.WritePhys(l0_pt + (vpn0 * 8), 8, napot_pte));
      }

      e.cpu.priv = PrivMode::MACHINE;
      ASSERT_TRUE(
          e.csrs.WriteWithEffects(prism::csr::kMenvcfg, e.cpu, prism::csr::kMenvcfgPbmte).ok);
      bool ctx = false;
      ASSERT_TRUE(e.csrs.Write(
          prism::csr::kSatp, e.cpu,
          (prism::csr::kSatpModeSv39 << prism::csr::kSatpModeShift) | (l2_pt >> 12), ctx));
      e.cpu.priv = PrivMode::SUPERVISOR;
      e.cpu.pc = va_code;
      e.cpu.gpr[10] = va_napot;
      e.cpu.gpr[11] = va_napot + 0x5000ULL;
      e.cpu.gpr[12] = va_napot + 0xF000ULL;
      e.mmu.SyncActiveTlb(e.cpu, e.csrs);
    };

    ExecEnv ir(isa);
    ExecEnv jit(isa);
    setup_sv(ir);
    setup_sv(jit);

    ir.StepIrTb();
    jit.StepJitTb();
    AssertStatesIdentical(ir, jit, "Svpbmt + Svnapot 64 KiB + sfence.vma");
    EXPECT_FALSE(jit.cpu.trap_pending);
    EXPECT_EQ(jit.cpu.gpr[5], 0x1111'AAAA'2222'BBBBULL);
    EXPECT_EQ(jit.cpu.gpr[6], 0x3333'CCCC'4444'DDDDULL);

    uint64_t written = 0;
    ASSERT_TRUE(jit.bus.ReadPhys(napot_pa + 0xF000ULL, 8, written));
    EXPECT_EQ(written, 0x1111'AAAA'2222'BBBBULL);
    // `sfence.vma x10, x0` must have cleared sub-page 5 and sub-page 15 too!
    EXPECT_EQ(jit.tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_napot + 0x5000ULL).read_tag,
              prism::kInvalidTlbTag);
    EXPECT_EQ(jit.tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_napot + 0xF000ULL).write_tag,
              prism::kInvalidTlbTag);
  }
}

}  // namespace
