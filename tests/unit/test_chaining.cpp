// =============================================================================
// tests/unit/test_chaining.cpp — Unit Tests for TbCache, Chaining, JumpCache & SMC
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "core/stats.hpp"
#include "core/status.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "frontend/translator.hpp"
#include "ir/ir_block.hpp"
#include "ir/ir_builder.hpp"
#include "ir/ir_verifier.hpp"
#include "jit/code_cache.hpp"
#include "jit/jit_backend.hpp"
#include "jit/jit_target.hpp"
#include "jit/jit_trampoline.hpp"
#include "jit/local_vaddr_cache.hpp"
#include "jit/phys_tb_index.hpp"
#include "jit/reg_alloc.hpp"
#include "jit/target_reg_info.hpp"
#include "jit/tb_cache.hpp"
#include "mmu/address_space.hpp"
#include "mmu/mmu.hpp"
#include "mmu/soft_tlb.hpp"

namespace {

using prism::AccessType;
using prism::Addr;
using prism::AddressSpace;
using prism::CachedTb;
using prism::CodeCache;
using prism::CompiledTb;
using prism::CpuState;
using prism::CsrBank;
using prism::ExecStats;
using prism::IrBlock;
using prism::IsaConfig;
using prism::JitBackend;
using prism::JitBackendOptions;
using prism::JitExitReason;
using prism::JitTrampoline;
using prism::JumpCacheEntry;
using prism::Mmu;
using prism::PrivMode;
using prism::RegIdx;
using prism::RuntimeEnv;
using prism::RuntimeHelperTable;
using prism::SoftTlb;
using prism::TargetRegInfo;
using prism::TbCache;
using prism::TbKey;
using prism::Translator;

constexpr Addr kDramBase = 0x8000'0000ULL;
constexpr size_t kDramSize = 256ULL * 1024ULL;

#if defined(PRISM_HOST_ARM64) || defined(PRISM_HOST_X86_64)

TargetRegInfo HostTargetRegInfo() {
#if defined(PRISM_HOST_ARM64)
  return prism::MakeArm64TargetRegInfo();
#else
  return prism::MakeX86_64TargetRegInfo();
#endif
}

constexpr uint64_t kPteV = 1ULL << 0;
constexpr uint64_t kPteR = 1ULL << 1;
constexpr uint64_t kPteX = 1ULL << 3;
constexpr uint64_t kPteU = 1ULL << 4;
constexpr uint64_t kPteA = 1ULL << 6;

constexpr uint64_t MakePte(uint64_t paddr, uint64_t flags) noexcept {
  return ((paddr >> 12) << 10) | flags;
}

constexpr uint64_t MakeSv39Satp(uint64_t root_pt_paddr, uint16_t asid = 0) noexcept {
  return (prism::csr::kSatpModeSv39 << prism::csr::kSatpModeShift) |
         (static_cast<uint64_t>(asid) << 44) | (root_pt_paddr >> 12);
}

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

constexpr uint32_t EncodeU(int32_t imm20_shifted, RegIdx rd, uint32_t opcode) {
  return (static_cast<uint32_t>(imm20_shifted) & 0xFFFFF000U) | (uint32_t{rd & 0x1FU} << 7) |
         (opcode & 0x7FU);
}

constexpr uint32_t EncodeEbreak() {
  return 0x00100073U;
}

constexpr uint16_t EncodeCAddi(RegIdx rd, int imm6) {
  const uint32_t u = static_cast<uint32_t>(imm6);
  return static_cast<uint16_t>((0b000U << 13) | (((u >> 5) & 1U) << 12) |
                               ((uint32_t{rd} & 0x1FU) << 7) | ((u & 0x1FU) << 2) | 0b01U);
}

constexpr uint32_t EncodeSfenceVma(RegIdx rs1, RegIdx rs2) {
  return EncodeR(0x09U, rs2, rs1, 0U, 0, 0x73U);
}

constexpr uint32_t EncodeFenceI() {
  return EncodeI(0, 0, 1U, 0, 0x0FU);
}

constexpr uint32_t EncodeEcall() {
  return 0x00000073U;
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

// Self-contained JIT dispatcher harness built around `TbCache` for unit testing
// direct block chaining, inline `JumpCache`, Sv39 unchaining, and SMC flushes.
struct JitHarness {
  IsaConfig isa = IsaConfig::Parse("rv64imac_zicsr_zifencei_zicntr_sstc").Value();
  AddressSpace bus{kDramBase, kDramSize};
  SoftTlb tlb{};
  CsrBank csrs{isa};
  ExecStats stats{};
  RuntimeEnv env{};
  CpuState cpu{};
  RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  Translator translator{isa, helpers};
  const JitTrampoline& trampoline = *prism::GetSharedHostTrampoline().Value();
  CodeCache code_cache = CodeCache::Create(4ULL * 1024ULL * 1024ULL).Value();
  std::unique_ptr<JitBackend> backend_ptr =
      prism::CreateHostJitBackend(trampoline, helpers,
                                  JitBackendOptions{.enable_inline_stats = true})
          .Value();
  JitBackend& backend = *backend_ptr;
  TbCache tb_cache{code_cache, backend, &stats};
  Mmu mmu{bus, tlb, [this](uint64_t /*paddr*/) {
            tb_cache.FlushAll();
            bus.ClearAllCodePages();
            cpu.exec_budget = 0;
          }};
  uint64_t trampoline_entries = 0;
  bool enable_pcrel = false;

  JitHarness() {
    env.csrs = &csrs;
    env.mmu = &mmu;
    env.tlb = &tlb;
    env.stats = &stats;
    env.on_flush_vaddr_cache = [this]() { tb_cache.FlushVaddrCache(); };
    cpu.machine_ptr = &env;
    cpu.tlb_ptr = tlb.Data();
    cpu.jump_cache_ptr = tb_cache.JumpCacheData();
    cpu.priv = PrivMode::MACHINE;
  }

  void WriteBytes(Addr paddr, const std::vector<uint8_t>& bytes) {
    uint8_t* dst = bus.DramHostPtr(paddr, bytes.size());
    ASSERT_NE(dst, nullptr);
    std::memcpy(dst, bytes.data(), bytes.size());
  }

  // Resolves (or translates, compiles, and caches) a TB for `pc` under the
  // current architectural context, marking its physical page for SMC tracking.
  CachedTb* ResolveTb(Addr pc) {
    if (CachedTb* hit = tb_cache.LookupVaddr(pc)) {
      return hit;
    }

    const auto tr = mmu.Translate(cpu, csrs, pc, AccessType::FETCH);
    const uint64_t phys_pc = tr.ok ? tr.paddr : pc;
    uint64_t phys_page1 = prism::kInvalidPhysPage;
    if ((pc & prism::kPageMask) == prism::kStraddlePageOffset) {
      uint64_t lo16 = 0;
      if (bus.ReadPhys(phys_pc, 2, lo16) && (lo16 & 0x3ULL) == 0x3ULL) {
        const auto tr2 = mmu.Translate(cpu, csrs, pc + 2ULL, AccessType::FETCH, 2U);
        const uint64_t phys_pc2 = tr2.ok ? tr2.paddr : (pc + 2ULL);
        phys_page1 = phys_pc2 & ~prism::kPageMask;
      }
    }

    const bool allow_pcrel = enable_pcrel && (cpu.priv == PrivMode::USER) &&
                             ((csrs.Satp() >> prism::csr::kSatpModeShift) != 0ULL);
    const prism::TbSpecFlags spec = prism::TbSpecFlags::Capture(csrs, cpu, pc, allow_pcrel);
    const TbKey key{phys_pc, cpu.priv, spec.ToRaw(), phys_page1};
    if (CachedTb* phys_hit = tb_cache.LookupPhys(key)) {
      if (spec.pcrel || phys_hit->code.start_pc == pc) {
        tb_cache.BindVaddr(pc, *phys_hit);
        return phys_hit;
      }
    }

    IrBlock block = translator.TranslateBlock(cpu, csrs, mmu, pc, nullptr, 0U, spec);
    if (tr.ok) {
      bus.MarkCodePage(phys_pc);
      if (phys_page1 != prism::kInvalidPhysPage) {
        bus.MarkCodePage(phys_page1);
      }
      tlb.InvalidateAllWriteTags();
    }

    auto compiled_res = backend.Compile(block, code_cache);
    EXPECT_TRUE(compiled_res.IsOk()) << compiled_res.GetStatus().Message();
    if (!compiled_res.IsOk()) {
      return nullptr;
    }
    CompiledTb compiled = compiled_res.Value();
    if (compiled.entry == nullptr) {
      tb_cache.FlushAll();
      bus.ClearAllCodePages();
      if (tr.ok) {
        bus.MarkCodePage(phys_pc);
        if (phys_page1 != prism::kInvalidPhysPage) {
          bus.MarkCodePage(phys_page1);
        }
      }
      compiled_res = backend.Compile(block, code_cache);
      EXPECT_TRUE(compiled_res.IsOk()) << compiled_res.GetStatus().Message();
      if (!compiled_res.IsOk()) {
        return nullptr;
      }
      compiled = compiled_res.Value();
      EXPECT_NE(compiled.entry, nullptr);
    }
    ++stats.tbs_compiled;
    return tb_cache.Insert(key, pc, compiled);
  }

  // Runs a single JIT slice up to `budget` instructions, resolving & chaining
  // unchained exits until budget expires, a trap occurs, or `max_hops` exits.
  void RunSlice(uint64_t budget, uint32_t max_hops = 64) {
    cpu.exec_budget = budget;
    for (uint32_t hop = 0; hop < max_hops && !cpu.trap_pending; ++hop) {
      CachedTb* tb = ResolveTb(cpu.pc);
      ASSERT_NE(tb, nullptr);

      ++trampoline_entries;
      cpu.pc_page_base = cpu.pc & ~prism::kPageMask;
      ASSERT_TRUE(trampoline.Enter(cpu, tb->code.entry).IsOk());
      if (cpu.trap_pending) {
        break;
      }

      if (cpu.exit_reason == static_cast<uint64_t>(JitExitReason::DIRECT_UNCHAINED) &&
          cpu.exit_slot_addr != 0) {
        CachedTb* target_tb = ResolveTb(cpu.next_pc);
        ASSERT_NE(target_tb, nullptr);
        for (uint8_t slot = 0; slot < 2; ++slot) {
          if (tb->code.exit_patch_addrs[slot] == reinterpret_cast<void*>(cpu.exit_slot_addr)) {
            ASSERT_TRUE(tb_cache.Chain(*tb, slot, *target_tb).IsOk());
            break;
          }
        }
        if (cpu.exec_budget == 0) {
          break;
        }
        continue;
      }

      if (cpu.exit_reason == static_cast<uint64_t>(JitExitReason::INDIRECT_MISS) &&
          cpu.exec_budget > 0) {
        continue;
      }

      // BudgetExpired or Trap.
      break;
    }
    stats.indirect_cache_hits = cpu.indirect_cache_hits;
  }
};

TEST(ChainingTest, DirectBlockChainingLoopAndBudgetPreemptionReviewFocus5) {
  JitHarness h;

  // TB_A (0x8000_0000, 3 insns):
  //   +0: addi x10, x10, 1
  //   +4: addi x11, x11, -1
  //   +8: bne  x11, x0, +0xF8   -> TB_B (0x8000_0100)
  // TB_EXIT (0x8000_000C):
  //   +12: ecall
  std::vector<uint8_t> prog_a;
  PushU32(prog_a, EncodeI(1, 10, 0U, 10, 0x13U));
  PushU32(prog_a, EncodeI(-1, 11, 0U, 11, 0x13U));
  PushU32(prog_a, EncodeB(0xF8, 0, 11, 1U, 0x63U));
  PushU32(prog_a, EncodeEcall());
  h.WriteBytes(kDramBase, prog_a);

  // TB_B (0x8000_0100, 2 insns):
  //   +0: addi x12, x12, 2
  //   +4: jal  x0, -0x104       -> TB_A (0x8000_0000)
  std::vector<uint8_t> prog_b;
  PushU32(prog_b, EncodeI(2, 12, 0U, 12, 0x13U));
  PushU32(prog_b, EncodeJ(-0x104, 0, 0x6FU));
  h.WriteBytes(kDramBase + 0x100ULL, prog_b);

  h.cpu.pc = kDramBase;
  h.cpu.gpr[10] = 0;
  h.cpu.gpr[11] = 10'000;
  h.cpu.gpr[12] = 0;

  // Warm up and chain both directions (`TB_A -> TB_B` and `TB_B -> TB_A`) via
  // a small initial slice covering the first 2 iterations (10 instructions).
  h.RunSlice(/*budget=*/10);
  EXPECT_FALSE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BUDGET_EXPIRED));
  EXPECT_EQ(h.cpu.gpr[10], 2ULL);
  EXPECT_EQ(h.cpu.gpr[12], 4ULL);
  EXPECT_EQ(h.cpu.gpr[11], 9'998ULL);
  EXPECT_EQ(h.cpu.instret, 10ULL);
  EXPECT_EQ(h.tb_cache.ChainCount(), 2ULL);

  // Review Focus #5: Run ONE single `trampoline.enter` with budget = 2,000!
  // Because `TB_A <-> TB_B` is directly chained, all 400 loop iterations
  // (`400 * 5 = 2,000` instructions) execute natively inside JIT with ZERO
  // intermediate C++ returns, stopping cleanly when `exec_budget` hits 0.
  CachedTb* tb_a = h.tb_cache.LookupVaddr(h.cpu.pc);
  ASSERT_NE(tb_a, nullptr);
  EXPECT_EQ(tb_a->code.start_pc, kDramBase);

  h.cpu.exec_budget = 2'000ULL;
  const uint64_t entries_before = h.trampoline_entries;
  ASSERT_TRUE(h.trampoline.Enter(h.cpu, tb_a->code.entry).IsOk());
  ++h.trampoline_entries;

  EXPECT_EQ(h.trampoline_entries - entries_before, 1U);
  EXPECT_EQ(h.cpu.exec_budget, 0ULL);
  EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BUDGET_EXPIRED));
  EXPECT_EQ(h.cpu.pc, kDramBase);
  EXPECT_EQ(h.cpu.instret, 2'010ULL);
  EXPECT_EQ(h.cpu.gpr[10], 402ULL);
  EXPECT_EQ(h.cpu.gpr[12], 804ULL);
  EXPECT_EQ(h.cpu.gpr[11], 9'598ULL);

  // Finish the remaining 9,598 iterations (`47,990` guest instructions) in
  // 4,096-insn slices until `ecall` fires at `x11 == 0`.
  for (uint32_t slices = 0; slices < 32 && !h.cpu.trap_pending; ++slices) {
    h.RunSlice(/*budget=*/4096);
  }

  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code,
            static_cast<uint64_t>(prism::ExceptionCode::ENVIRONMENT_CALL_FROM_M));
  EXPECT_EQ(h.cpu.pc, kDramBase + 12ULL);
  EXPECT_EQ(h.cpu.gpr[10], 10'000ULL);
  // Iteration 10,000 hits `x11 == 0` in `TB_A` and falls through to `ecall`,
  // so `TB_B` executes 9,999 times (`9,999 * 2 = 19,998`).
  EXPECT_EQ(h.cpu.gpr[12], 19'998ULL);
  EXPECT_EQ(h.cpu.gpr[11], 0ULL);
  EXPECT_EQ(h.cpu.instret, 49'998ULL);
  EXPECT_GT(h.stats.direct_chain_hits, 0ULL);
  EXPECT_LT(h.trampoline_entries, 30ULL);
}

TEST(ChainingTest, InlineJumpCacheHitsAndSerializingBudgetCheck) {
  JitHarness h;

  // Loop calling a subroutine via `jal x1, callee` and returning via `jalr x0, x1, 0`:
  //   0x8000_0000: addi x11, x11, -1
  //   0x8000_0004: beq  x11, x0, +12   -> 0x8000_0010 (ecall)
  //   0x8000_0008: jal  x1, +0xF8      -> 0x8000_0100 (callee), x1 = 0x8000_000C
  //   0x8000_000C: jal  x0, -12        -> 0x8000_0000
  //   0x8000_0010: ecall
  //   0x8000_0100: addi x10, x10, 7
  //   0x8000_0104: jalr x0, x1, 0      -> ExitIndirect back to 0x8000_000C!
  std::vector<uint8_t> caller;
  PushU32(caller, EncodeI(-1, 11, 0U, 11, 0x13U));
  PushU32(caller, EncodeB(12, 0, 11, 0U, 0x63U));
  PushU32(caller, EncodeJ(0xF8, 1, 0x6FU));
  PushU32(caller, EncodeJ(-12, 0, 0x6FU));
  PushU32(caller, EncodeEcall());
  h.WriteBytes(kDramBase, caller);

  std::vector<uint8_t> callee;
  PushU32(callee, EncodeI(7, 10, 0U, 10, 0x13U));
  PushU32(callee, EncodeI(0, 1, 0U, 0, 0x67U));
  h.WriteBytes(kDramBase + 0x100ULL, callee);

  h.cpu.pc = kDramBase;
  h.cpu.gpr[10] = 0;
  h.cpu.gpr[11] = 501;  // 500 calls/returns, 501st branches to ecall.

  for (uint32_t slices = 0; slices < 32 && !h.cpu.trap_pending; ++slices) {
    h.RunSlice(/*budget=*/1000);
  }

  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pc, kDramBase + 16ULL);
  EXPECT_EQ(h.cpu.gpr[10], 3500ULL);
  EXPECT_EQ(h.cpu.gpr[11], 0ULL);
  // First return misses to compile/populate `0x8000_000C` into `JumpCache`;
  // subsequent returns hit inline ARM64 `JumpCache` (except budget boundaries).
  EXPECT_GE(h.cpu.indirect_cache_hits, 490ULL);
  EXPECT_EQ(h.stats.indirect_cache_hits, h.cpu.indirect_cache_hits);

  // 2. Budget expiration on `ExitIndirect` MUST NOT probe `JumpCache`!
  h.cpu.trap_pending = false;
  h.cpu.pc = kDramBase + 0x100ULL;
  h.cpu.gpr[1] = kDramBase + 0x0CULL;  // Already warm in `JumpCache`!
  const uint64_t hits_before = h.cpu.indirect_cache_hits;
  CachedTb* callee_tb = h.ResolveTb(h.cpu.pc);
  ASSERT_NE(callee_tb, nullptr);

  h.cpu.exec_budget = 2;  // `callee` executes 2 insns -> budget drops to 0 before exit!
  ASSERT_TRUE(h.trampoline.Enter(h.cpu, callee_tb->code.entry).IsOk());
  EXPECT_EQ(h.cpu.exec_budget, 0ULL);
  EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BUDGET_EXPIRED));
  EXPECT_EQ(h.cpu.pc, kDramBase + 0x0CULL);
  EXPECT_EQ(h.cpu.indirect_cache_hits, hits_before);

  // 3. Serializing `fence.i` sets `exec_budget = 0` inside helper and emits `ExitIndirect`:
  //    even if `next_pc` is warm in `JumpCache`, it MUST exit to C++ without jumping!
  std::vector<uint8_t> fence_prog;
  PushU32(fence_prog, EncodeFenceI());
  PushU32(fence_prog, EncodeI(123, 0, 0U, 15, 0x13U));
  PushU32(fence_prog, EncodeEcall());
  h.WriteBytes(kDramBase + 0x200ULL, fence_prog);

  // Warm `0x8000_0204` in `JumpCache` before running `fence.i` at `0x8000_0200`.
  CachedTb* after_fence_tb = h.ResolveTb(kDramBase + 0x204ULL);
  ASSERT_NE(after_fence_tb, nullptr);
  CachedTb* fence_tb = h.ResolveTb(kDramBase + 0x200ULL);
  ASSERT_NE(fence_tb, nullptr);

  h.cpu.pc = kDramBase + 0x200ULL;
  h.cpu.gpr[15] = 0;
  h.cpu.exec_budget = 100ULL;
  const uint64_t hits_before_fence = h.cpu.indirect_cache_hits;
  ASSERT_TRUE(h.trampoline.Enter(h.cpu, fence_tb->code.entry).IsOk());

  EXPECT_EQ(h.cpu.exec_budget, 0ULL);
  EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BUDGET_EXPIRED));
  EXPECT_EQ(h.cpu.pc, kDramBase + 0x204ULL);
  EXPECT_EQ(h.cpu.gpr[15], 0ULL);  // Did NOT bypass C++ dispatcher via JumpCache!
  EXPECT_EQ(h.cpu.indirect_cache_hits, hits_before_fence);

  // 4. Serializing `sfence.vma` also clears `JumpCache` and sets `exec_budget = 0`:
  //    even if `next_pc` was warm before `sfence.vma`, execution MUST return to C++.
  std::vector<uint8_t> sfence_prog;
  PushU32(sfence_prog, EncodeSfenceVma(0, 0));
  PushU32(sfence_prog, EncodeI(77, 0, 0U, 15, 0x13U));
  PushU32(sfence_prog, EncodeEcall());
  h.WriteBytes(kDramBase + 0x300ULL, sfence_prog);

  CachedTb* after_sfence_tb = h.ResolveTb(kDramBase + 0x304ULL);
  ASSERT_NE(after_sfence_tb, nullptr);
  CachedTb* sfence_tb = h.ResolveTb(kDramBase + 0x300ULL);
  ASSERT_NE(sfence_tb, nullptr);

  h.cpu.pc = kDramBase + 0x300ULL;
  h.cpu.gpr[15] = 0;
  h.cpu.exec_budget = 100ULL;
  ASSERT_TRUE(h.trampoline.Enter(h.cpu, sfence_tb->code.entry).IsOk());
  EXPECT_EQ(h.cpu.exec_budget, 0ULL);
  EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BUDGET_EXPIRED));
  EXPECT_EQ(h.cpu.pc, kDramBase + 0x304ULL);
  EXPECT_EQ(h.cpu.gpr[15], 0ULL);
  EXPECT_EQ(h.cpu.indirect_cache_hits, hits_before_fence);

  // 5. Null `jump_cache_ptr` falls back cleanly with `IndirectMiss`.
  //    Re-resolve `callee_tb` first because `fence.i` above flushed `TbCache`.
  callee_tb = h.ResolveTb(kDramBase + 0x100ULL);
  ASSERT_NE(callee_tb, nullptr);
  h.cpu.jump_cache_ptr = nullptr;
  h.cpu.pc = kDramBase + 0x100ULL;
  h.cpu.gpr[1] = kDramBase + 0x0CULL;
  h.cpu.exec_budget = 50ULL;
  ASSERT_TRUE(h.trampoline.Enter(h.cpu, callee_tb->code.entry).IsOk());
  EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::INDIRECT_MISS));
  EXPECT_EQ(h.cpu.exec_budget, 48ULL);
  EXPECT_EQ(h.cpu.pc, kDramBase + 0x0CULL);

  // 6. Entry with `exec_budget == 0` on a pure-ALU + `jalr` TB (`needs_indirect_exit`,
  //    `!needs_trap_exit`) must branch cleanly from `exit_budget` to `exit_epilogue`
  //    at `tb.start_pc` without falling through into indirect stubs.
  h.cpu.trap_pending = false;
  h.cpu.pc = kDramBase + 0x100ULL;
  h.cpu.gpr[1] = kDramBase + 0x0CULL;
  h.cpu.gpr[10] = 500ULL;
  const uint64_t instret_before_zero = h.cpu.instret;
  h.cpu.exec_budget = 0ULL;
  ASSERT_TRUE(h.trampoline.Enter(h.cpu, callee_tb->code.entry).IsOk());
  EXPECT_EQ(h.cpu.exec_budget, 0ULL);
  EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BUDGET_EXPIRED));
  EXPECT_EQ(h.cpu.pc, kDramBase + 0x100ULL);
  EXPECT_EQ(h.cpu.next_pc, kDramBase + 0x100ULL);
  EXPECT_EQ(h.cpu.gpr[10], 500ULL);
  EXPECT_EQ(h.cpu.instret, instret_before_zero);
}

TEST(ChainingTest, JumpCacheDistinguishesCompressedBit1AndCollisions) {
  JitHarness h;

  // Place two RVC/RVI return targets (`0x8000_0002` with bit 1 == 1 and
  // `0x8000_0020` with bit 1 == 0) plus a third colliding target `0x8000_1002`
  // (4 KiB away, colliding on bits [11:1] in the 2048-entry JumpCache!).
  std::vector<uint8_t> stub_02;
  PushU16(stub_02, EncodeCAddi(10, 3));
  PushU16(stub_02, EncodeCAddi(10, 0));
  h.WriteBytes(kDramBase + 2ULL, stub_02);
  h.WriteBytes(kDramBase + 6ULL, {0x73, 0x00, 0x00, 0x00});  // ecall at +6

  // +0x20: addi x10, x10, 5; ecall
  std::vector<uint8_t> stub_20;
  PushU32(stub_20, EncodeI(5, 10, 0U, 10, 0x13U));
  PushU32(stub_20, EncodeEcall());
  h.WriteBytes(kDramBase + 0x20ULL, stub_20);

  // +0x1002: c.addi x10, 11; ecall (collides in JumpCache with 0x8000_0002!)
  std::vector<uint8_t> stub_1002;
  PushU16(stub_1002, EncodeCAddi(10, 11));
  PushU32(stub_1002, EncodeEcall());
  h.WriteBytes(kDramBase + 0x1002ULL, stub_1002);

  // Dispatcher TB at +0x300: `jalr x0, x1, 0`
  std::vector<uint8_t> jump_tb_code;
  PushU32(jump_tb_code, EncodeI(0, 1, 0U, 0, 0x67U));
  h.WriteBytes(kDramBase + 0x300ULL, jump_tb_code);

  CachedTb* tb_02 = h.ResolveTb(kDramBase + 2ULL);
  CachedTb* tb_20 = h.ResolveTb(kDramBase + 0x20ULL);
  CachedTb* tb_jump = h.ResolveTb(kDramBase + 0x300ULL);
  ASSERT_NE(tb_02, nullptr);
  ASSERT_NE(tb_20, nullptr);
  ASSERT_NE(tb_jump, nullptr);

  // Both `0x8000_0002` and `0x8000_0020` hit `JumpCache` cleanly.
  h.cpu.pc = kDramBase + 0x300ULL;
  h.cpu.gpr[1] = kDramBase + 2ULL;
  h.cpu.gpr[10] = 0;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 3ULL);
  EXPECT_EQ(h.cpu.indirect_cache_hits, 1ULL);

  h.cpu.trap_pending = false;
  h.cpu.pc = kDramBase + 0x300ULL;
  h.cpu.gpr[1] = kDramBase + 0x20ULL;
  h.cpu.gpr[10] = 0;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 5ULL);
  EXPECT_EQ(h.cpu.indirect_cache_hits, 2ULL);

  // Now jump to colliding `0x8000_1002` (not yet in JumpCache, same slot as `0x8000_0002`!):
  // tag comparison MUST reject `0x8000_0002`, miss to C++, compile `0x8000_1002`, and execute it!
  h.cpu.trap_pending = false;
  h.cpu.pc = kDramBase + 0x300ULL;
  h.cpu.gpr[1] = kDramBase + 0x1002ULL;
  h.cpu.gpr[10] = 0;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 11ULL);
  EXPECT_EQ(h.cpu.indirect_cache_hits, 2ULL);  // Missed on collision!

  // Second jump to `0x8000_1002` now hits `JumpCache`!
  h.cpu.trap_pending = false;
  h.cpu.pc = kDramBase + 0x300ULL;
  h.cpu.gpr[1] = kDramBase + 0x1002ULL;
  h.cpu.gpr[10] = 0;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 11ULL);
  EXPECT_EQ(h.cpu.indirect_cache_hits, 3ULL);
}

TEST(ChainingTest, CrossPageDirectChainsUnchainedOnFlushVaddrCache) {
  JitHarness h;

  // Build two Sv39 page tables (`satp1` and `satp2`):
  //   - `VA_FROM = 0x10000` maps to SAME `PA_FROM` in both AS1 and AS2.
  //   - `VA_NEXT = 0x11000` (different 4 KiB page!) maps to:
  //       AS1 -> `PA_NEXT_1` (`addi x10, x0, 111; ecall`)
  //       AS2 -> `PA_NEXT_2` (`addi x10, x0, 222; ecall`)
  //   - `VA_SAME_PAGE = 0x10100` (same 4 KiB page!) maps to `PA_FROM + 0x100` (`addi x10, x0, 55;
  //   ecall`).
  const uint64_t l2_1 = kDramBase + 0x20000ULL;
  const uint64_t l1_1 = kDramBase + 0x21000ULL;
  const uint64_t l0_1 = kDramBase + 0x22000ULL;

  const uint64_t l2_2 = kDramBase + 0x23000ULL;
  const uint64_t l1_2 = kDramBase + 0x24000ULL;
  const uint64_t l0_2 = kDramBase + 0x25000ULL;

  const uint64_t pa_from = kDramBase + 0x10000ULL;
  const uint64_t pa_next_1 = kDramBase + 0x11000ULL;
  const uint64_t pa_next_2 = kDramBase + 0x12000ULL;

  const uint64_t va_from = 0x10000ULL;
  const uint64_t va_same = 0x10100ULL;
  const uint64_t va_next = 0x11000ULL;

  MapSv394k(h.bus, l2_1, l1_1, l0_1, va_from, pa_from, kPteV | kPteR | kPteX | kPteA);
  MapSv394k(h.bus, l2_1, l1_1, l0_1, va_next, pa_next_1, kPteV | kPteR | kPteX | kPteA);

  MapSv394k(h.bus, l2_2, l1_2, l0_2, va_from, pa_from, kPteV | kPteR | kPteX | kPteA);
  MapSv394k(h.bus, l2_2, l1_2, l0_2, va_next, pa_next_2, kPteV | kPteR | kPteX | kPteA);

  // `va_from`: `beq x11, x0, +0x100` (same-page to `va_same`), else `jal x0, +0xFFC` ->
  // `0x11000`!
  std::vector<uint8_t> code_from;
  PushU32(code_from, EncodeB(0x100, 0, 11, 0U, 0x63U));  // +0: beq x11, x0, +0x100 (0x10100)
  PushU32(code_from, EncodeJ(0xFFC, 0, 0x6FU));          // +4: j +0xFFC (0x11000)
  h.WriteBytes(pa_from, code_from);

  std::vector<uint8_t> code_same;
  PushU32(code_same, EncodeI(55, 0, 0U, 10, 0x13U));
  PushU32(code_same, EncodeEcall());
  h.WriteBytes(pa_from + 0x100ULL, code_same);

  std::vector<uint8_t> code_next_1;
  PushU32(code_next_1, EncodeI(111, 0, 0U, 10, 0x13U));
  PushU32(code_next_1, EncodeEcall());
  h.WriteBytes(pa_next_1, code_next_1);

  std::vector<uint8_t> code_next_2;
  PushU32(code_next_2, EncodeI(222, 0, 0U, 10, 0x13U));
  PushU32(code_next_2, EncodeEcall());
  h.WriteBytes(pa_next_2, code_next_2);

  bool changed = false;
  h.cpu.priv = PrivMode::SUPERVISOR;
  ASSERT_TRUE(h.csrs.Write(prism::csr::kSatp, h.cpu, MakeSv39Satp(l2_1), changed));

  // Execute AS1 with x11 = 1 -> resolves & cross-page-chains `0x10004 -> 0x11000` (`PA_NEXT_1`).
  h.cpu.pc = va_from;
  h.cpu.gpr[11] = 1;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 111ULL);

  // Verify same-page branch (`0x10000 -> 0x10100`) also gets chained.
  h.cpu.trap_pending = false;
  h.cpu.pc = va_from;
  h.cpu.gpr[11] = 0;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 55ULL);
  EXPECT_EQ(h.tb_cache.ChainCount(),
            3ULL);  // `0x10000->0x10004`, `0x10004->0x11000`, `0x10000->0x10100`.

  // Switch `satp` to AS2 and flush vaddr cache (as `helper_csr` / `helper_sfence_vma` does):
  // cross-page patch `0x10004 -> 0x11000` MUST be restored so AS2 resolves `PA_NEXT_2` (`222`)!
  ASSERT_TRUE(h.csrs.Write(prism::csr::kSatp, h.cpu, MakeSv39Satp(l2_2), changed));
  h.tlb.FlushAll();
  h.tb_cache.FlushVaddrCache();
  EXPECT_EQ(h.tb_cache.LookupVaddr(va_from), nullptr);
  EXPECT_EQ(h.tb_cache.LookupVaddr(va_same), nullptr);
  EXPECT_EQ(h.tb_cache.LookupVaddr(va_next), nullptr);

  h.cpu.trap_pending = false;
  h.cpu.pc = va_from;
  h.cpu.gpr[11] = 1;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 222ULL);

  // Same-page direct chain (`0x10000 -> 0x10100`) stayed patched across
  // `flush_vaddr_cache()` (no additional chain count needed on re-entry).
  const uint64_t chains_before_same = h.tb_cache.ChainCount();
  h.cpu.trap_pending = false;
  h.cpu.pc = va_from;
  h.cpu.gpr[11] = 0;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 55ULL);
  EXPECT_EQ(h.tb_cache.ChainCount(), chains_before_same);

  // Regression check (Important Finding 1): edge targeting a page-straddling
  // `0x...FFE` TB on the SAME virtual page `0x10000`:
  //   - `0x10FFA`: `addi x10, x0, 1` (ends TB before `0x10FFE`, `ExitDirect(0, 0x10FFE, 1)`)
  //   - `0x10FFE`: low 16 bits (`0x0513`) in shared `pa_from + 0xFFE`, upper 16 bits in
  //                `va_next` (`pa_next_1` = `addi x10, x0, 333` vs `pa_next_2` = `addi x10, x0,
  //                444`)
  //   - `0x11002`: `ecall`
  // Switching `satp` from AS1 -> AS2 and flushing `vaddr` cache MUST unchain
  // `0x10FFA -> 0x10FFE` even though both start PCs lie on `0x10000`!
  const uint32_t insn_333 = EncodeI(333, 0, 0U, 10, 0x13U);  // 0x14D00513
  const uint32_t insn_444 = EncodeI(444, 0, 0U, 10, 0x13U);  // 0x1BC00513
  ASSERT_EQ(insn_333 & 0xFFFFU, insn_444 & 0xFFFFU);

  std::vector<uint8_t> straddle_caller;
  PushU32(straddle_caller, EncodeI(1, 0, 0U, 10, 0x13U));
  PushU16(straddle_caller, static_cast<uint16_t>(insn_333 & 0xFFFFU));
  h.WriteBytes(pa_from + 0xFFAULL, straddle_caller);

  std::vector<uint8_t> upper_1;
  PushU16(upper_1, static_cast<uint16_t>(insn_333 >> 16));
  PushU32(upper_1, EncodeEcall());
  h.WriteBytes(pa_next_1, upper_1);

  std::vector<uint8_t> upper_2;
  PushU16(upper_2, static_cast<uint16_t>(insn_444 >> 16));
  PushU32(upper_2, EncodeEcall());
  h.WriteBytes(pa_next_2, upper_2);

  const uint64_t va_straddle_caller = 0x10FFAULL;
  ASSERT_TRUE(h.csrs.Write(prism::csr::kSatp, h.cpu, MakeSv39Satp(l2_1), changed));
  h.tlb.FlushAll();
  h.tb_cache.FlushVaddrCache();

  h.cpu.trap_pending = false;
  h.cpu.pc = va_straddle_caller;
  h.cpu.gpr[10] = 0;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 333ULL);

  // Switch to AS2 and flush: `0x10FFA -> 0x10FFE` MUST have been unchained
  // so `0x10FFE` re-translates against `pa_next_2` and produces `444` (not `333`)!
  const uint64_t chains_before_straddle_switch = h.tb_cache.ChainCount();
  ASSERT_TRUE(h.csrs.Write(prism::csr::kSatp, h.cpu, MakeSv39Satp(l2_2), changed));
  h.tlb.FlushAll();
  h.tb_cache.FlushVaddrCache();

  h.cpu.trap_pending = false;
  h.cpu.pc = va_straddle_caller;
  h.cpu.gpr[10] = 0;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 444ULL);
  EXPECT_GT(h.tb_cache.ChainCount(), chains_before_straddle_switch);
}

TEST(ChainingTest, SmcAndFenceIInvalidateChainedTbsReviewFocus2) {
  JitHarness h;

  // Head TB at `0x8000_0000` jumps directly to target TB at `0x8000_1000`:
  //   0x8000_0000: jal x0, +0x1000
  //   0x8000_1000: addi x10, x0, 11
  //   0x8000_1004: ecall
  std::vector<uint8_t> head;
  PushU32(head, EncodeJ(0x1000, 0, 0x6FU));
  h.WriteBytes(kDramBase, head);

  std::vector<uint8_t> target;
  PushU32(target, EncodeI(11, 0, 0U, 10, 0x13U));
  PushU32(target, EncodeEcall());
  h.WriteBytes(kDramBase + 0x1000ULL, target);

  // Execute twice so `0x8000_0000 -> 0x8000_1000` is compiled and direct-chained.
  h.cpu.pc = kDramBase;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 11ULL);
  EXPECT_TRUE(h.bus.IsCodePage(kDramBase + 0x1000ULL));

  h.cpu.trap_pending = false;
  h.cpu.pc = kDramBase;
  h.cpu.gpr[10] = 0;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 11ULL);
  EXPECT_GT(h.stats.direct_chain_hits, 0ULL);

  // Review Focus #2: Overwrite the instruction at `0x8000_1000` via `Mmu::store`
  // (`addi x10, x0, 99`), triggering `on_code_page_write` -> `tb_cache.flush_all()`.
  const uint32_t patched_rv_insn = EncodeI(99, 0, 0U, 10, 0x13U);
  ASSERT_TRUE(h.mmu.Store(h.cpu, h.csrs, kDramBase + 0x1000ULL, 4, patched_rv_insn));
  EXPECT_EQ(h.tb_cache.FlushCount(), 1ULL);
  EXPECT_EQ(h.stats.code_cache_flushes, 1ULL);
  EXPECT_EQ(h.tb_cache.TbCount(), 0U);

  // Re-execute from `0x8000_0000`: must NOT execute stale chained `addi x10, x0, 11`!
  h.cpu.trap_pending = false;
  h.cpu.pc = kDramBase;
  h.cpu.gpr[10] = 0;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 99ULL);

  // Also verify in-guest self-modifying store + `fence.i` inside a running JIT slice:
  //   0x8000_2000: sw x12, 0(x13)    (overwrites `0x8000_1000` with `addi x10, x0, 77`!)
  //   0x8000_2004: fence.i
  //   0x8000_2008: jal x0, -0x1008   (jumps to `0x8000_1000`)
  std::vector<uint8_t> smc_prog;
  PushU32(smc_prog, EncodeS(0, 12, 13, 2U, 0x23U));
  PushU32(smc_prog, EncodeFenceI());
  PushU32(smc_prog, EncodeJ(-0x1008, 0, 0x6FU));
  h.WriteBytes(kDramBase + 0x2000ULL, smc_prog);

  h.cpu.trap_pending = false;
  h.cpu.pc = kDramBase + 0x2000ULL;
  h.cpu.gpr[10] = 0;
  h.cpu.gpr[12] = EncodeI(77, 0, 0U, 10, 0x13U);
  h.cpu.gpr[13] = kDramBase + 0x1000ULL;
  h.RunSlice(50);
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 77ULL);
  EXPECT_GE(h.tb_cache.FlushCount(), 2ULL);

  // Also verify in-guest SMC store WITHOUT `fence.i` inside a chained TB:
  // `0x8000_3000`: `sw x12, 0(x13); jal x0, -0x2004` (jumps to `0x8000_1000`).
  // First pass runs with `x13` pointing to scratch RAM (`0x8000_4000`) so
  // `0x8000_3000 -> 0x8000_1000` becomes direct-chained; second pass points
  // `x13` to `0x8000_1000` with `x12 = addi x10, x0, 55`!
  std::vector<uint8_t> smc_no_fence;
  PushU32(smc_no_fence, EncodeS(0, 12, 13, 2U, 0x23U));
  PushU32(smc_no_fence, EncodeJ(-0x2004, 0, 0x6FU));
  h.WriteBytes(kDramBase + 0x3000ULL, smc_no_fence);

  // First pass: chains `0x8000_3000` -> `0x8000_1000`.
  h.cpu.trap_pending = false;
  h.cpu.pc = kDramBase + 0x3000ULL;
  h.cpu.gpr[10] = 0;
  h.cpu.gpr[12] = 0;
  h.cpu.gpr[13] = kDramBase + 0x4000ULL;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 77ULL);

  // Second pass: chained TB writes new instruction into marked code page `0x8000_1000`
  // via `GuestStore` slow path; `on_code_page_write` flushes `TbCache` and zeroes
  // `exec_budget`, so `0x8000_1000` re-translates and executes `55` (not `77`)!
  const uint64_t flushes_before_smc = h.tb_cache.FlushCount();
  h.cpu.trap_pending = false;
  h.cpu.pc = kDramBase + 0x3000ULL;
  h.cpu.gpr[10] = 0;
  h.cpu.gpr[12] = EncodeI(55, 0, 0U, 10, 0x13U);
  h.cpu.gpr[13] = kDramBase + 0x1000ULL;
  h.RunSlice(50);
  if (!h.cpu.trap_pending) {
    h.RunSlice(50);
  }
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 55ULL);
  EXPECT_EQ(h.tb_cache.FlushCount(), flushes_before_smc + 1ULL);
}

TEST(ChainingTest, ExitIndirectWithSpilledTargetProbesJumpCacheCleanly) {
  JitHarness h;

  // Target TB at `0x8000_1000`: `addi x10, x10, 42; ecall`.
  std::vector<uint8_t> target;
  PushU32(target, EncodeI(42, 10, 0U, 10, 0x13U));
  PushU32(target, EncodeEcall());
  h.WriteBytes(kDramBase + 0x1000ULL, target);
  CachedTb* target_tb = h.ResolveTb(kDramBase + 0x1000ULL);
  ASSERT_NE(target_tb, nullptr);

  // Build an IR block where `target_temp` is forced to spill across a `CallHelper`
  // alongside 30 other live temps, then passed to `ExitIndirect(target_temp, 1)`.
  prism::IrBuilder b(kDramBase);
  b.SetCurrentGuestPc(kDramBase, 0);
  b.SetGuestInsnCount(1);

  const prism::IrTemp spilled_target = b.EmitReadGpr(1);
  std::vector<prism::IrTemp> live;
  for (int i = 0; i < 30; ++i) {
    const prism::IrTemp r = b.EmitReadGpr(static_cast<RegIdx>(2 + (i % 10)));
    const prism::IrTemp k = b.EmitConst(0x10ULL + static_cast<uint64_t>(i));
    live.push_back(b.EmitAlu(prism::IrOp::ADD, r, k));
  }

  // Dummy pure C-ABI call forcing all caller-saved registers to spill.
  auto noop_helper =
      +[](CpuState*, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t { return 0ULL; };
  b.EmitCallHelper(reinterpret_cast<void*>(noop_helper), {}, false);

  prism::IrTemp acc = b.EmitConst(0ULL);
  for (prism::IrTemp t : live) {
    acc = b.EmitAlu(prism::IrOp::XOR, acc, t);
  }
  b.EmitWriteGpr(11, acc);
  b.EmitExitIndirect(spilled_target, 1);

  prism::IrBlock ir = b.TakeBlock();
  std::string err;
  ASSERT_TRUE(prism::VerifyIr(ir, &err)) << err;
  const prism::RegAllocResult ra = prism::AllocateRegisters(ir, HostTargetRegInfo());
  ASSERT_TRUE(ra.locations[spilled_target].is_spilled)
      << "Expected target temp to be spilled under 31-temp pressure";

  const auto jump_tb_res = h.backend.Compile(ir, h.code_cache);
  ASSERT_TRUE(jump_tb_res.IsOk()) << jump_tb_res.GetStatus().Message();
  const CompiledTb& jump_tb = jump_tb_res.Value();
  ASSERT_NE(jump_tb.entry, nullptr);

  h.cpu.pc = kDramBase;
  h.cpu.gpr[1] = kDramBase + 0x1000ULL;
  h.cpu.gpr[10] = 8;
  h.cpu.exec_budget = 100ULL;
  ASSERT_TRUE(h.trampoline.Enter(h.cpu, jump_tb.entry).IsOk());

  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 50ULL);
  EXPECT_EQ(h.cpu.indirect_cache_hits, 1ULL);
}

TEST(ChainingTest, TbCacheEdgeCasesNullEntriesSlotBoundsAndExhaustionFlush) {
  auto trampoline_res = prism::GetSharedHostTrampoline();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  const JitTrampoline& trampoline = *trampoline_res.Value();
  auto small_cache_res = CodeCache::Create(4096);
  ASSERT_TRUE(small_cache_res.IsOk()) << small_cache_res.GetStatus().Message();
  CodeCache small_cache = std::move(small_cache_res).Value();
  RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  auto backend_res = prism::CreateHostJitBackend(trampoline, helpers);
  ASSERT_TRUE(backend_res.IsOk()) << backend_res.GetStatus().Message();
  JitBackend& backend = *backend_res.Value();
  ExecStats stats{};
  TbCache tb_cache(small_cache, backend, &stats);

  // Static layout invariants for inline `JumpCache` probe (16-byte entries, 2048 slots).
  static_assert(sizeof(JumpCacheEntry) == 16);
  static_assert(alignof(JumpCacheEntry) == 16);
  static_assert(prism::kJumpCacheSize == 2048);

  const TbKey key{kDramBase, PrivMode::MACHINE, 0};
  CompiledTb empty_tb{};
  EXPECT_EQ(tb_cache.Insert(key, kDramBase, empty_tb), nullptr);
  EXPECT_EQ(tb_cache.LookupPhys(key), nullptr);
  EXPECT_EQ(tb_cache.LookupVaddr(kDramBase), nullptr);

  // Compile a valid TB and check `chain` guards.
  prism::IrBuilder ir_builder(kDramBase);
  ir_builder.SetCurrentGuestPc(kDramBase, 0);
  ir_builder.SetGuestInsnCount(1);
  ir_builder.EmitExitDirect(0, kDramBase + 4ULL, 1);
  const prism::IrBlock ir = ir_builder.TakeBlock();
  const auto tb_res = backend.Compile(ir, small_cache);
  ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
  const CompiledTb& tb = tb_res.Value();
  ASSERT_NE(tb.entry, nullptr);

  CachedTb* inserted = tb_cache.Insert(key, kDramBase, tb);
  ASSERT_NE(inserted, nullptr);
  EXPECT_EQ(tb_cache.LookupVaddr(kDramBase), inserted);
  EXPECT_EQ(tb_cache.LookupPhys(key), inserted);
  EXPECT_EQ(tb_cache.JumpCacheData()[(kDramBase >> 1) & (prism::kJumpCacheSize - 1)].vaddr,
            kDramBase);
  EXPECT_EQ(tb_cache.JumpCacheData()[(kDramBase >> 1) & (prism::kJumpCacheSize - 1)].tb_entry,
            tb.entry);

  const prism::Status bad_slot = tb_cache.Chain(*inserted, 2, *inserted);
  EXPECT_FALSE(bad_slot.IsOk());
  EXPECT_EQ(bad_slot.Code(), prism::ErrorCode::OUT_OF_RANGE);

  // Slot 1 has `exit_patch_addrs[1] == nullptr`; chaining slot 1 must be a safe no-op.
  ASSERT_TRUE(tb_cache.Chain(*inserted, 1, *inserted).IsOk());
  EXPECT_EQ(tb_cache.ChainCount(), 0ULL);

  // Chaining slot 0 twice to the same target must be idempotent.
  ASSERT_TRUE(tb_cache.Chain(*inserted, 0, *inserted).IsOk());
  ASSERT_TRUE(tb_cache.Chain(*inserted, 0, *inserted).IsOk());
  EXPECT_EQ(tb_cache.ChainCount(), 1ULL);

  // `flush_all` resets `CodeCache` and invalidates `JumpCache`, `vaddr_map`, `phys_map`.
  tb_cache.FlushAll();
  EXPECT_EQ(small_cache.UsedBytes(), 0U);
  EXPECT_EQ(tb_cache.LookupVaddr(kDramBase), nullptr);
  EXPECT_EQ(tb_cache.LookupPhys(key), nullptr);
  EXPECT_EQ(tb_cache.JumpCacheData()[(kDramBase >> 1) & (prism::kJumpCacheSize - 1)].vaddr,
            prism::kInvalidJumpVaddr);
  EXPECT_EQ(tb_cache.JumpCacheData()[(kDramBase >> 1) & (prism::kJumpCacheSize - 1)].tb_entry,
            nullptr);
  EXPECT_EQ(tb_cache.FlushCount(), 1ULL);
  EXPECT_EQ(stats.code_cache_flushes, 1ULL);

  // Exhaust `small_cache` (4 KiB), flush via `TbCache::flush_all()`, and verify
  // subsequent compilations succeed cleanly from offset 0.
  size_t compiled_count = 0;
  while (true) {
    const auto next_tb_res = backend.Compile(ir, small_cache);
    ASSERT_TRUE(next_tb_res.IsOk()) << next_tb_res.GetStatus().Message();
    const CompiledTb& next_tb = next_tb_res.Value();
    if (next_tb.entry == nullptr) {
      break;
    }
    const TbKey k{kDramBase + (compiled_count * 4ULL), PrivMode::MACHINE, 0};
    ASSERT_NE(tb_cache.Insert(k, kDramBase + (compiled_count * 4ULL), next_tb), nullptr);
    ++compiled_count;
  }
  EXPECT_GT(compiled_count, 0U);
  tb_cache.FlushAll();
  EXPECT_EQ(small_cache.UsedBytes(), 0U);
  EXPECT_EQ(tb_cache.TbCount(), 0U);
  const auto after_exhaust_res = backend.Compile(ir, small_cache);
  ASSERT_TRUE(after_exhaust_res.IsOk()) << after_exhaust_res.GetStatus().Message();
  EXPECT_NE(after_exhaust_res.Value().entry, nullptr);
}

TEST(ChainingTest, PageGranularInvalidationPreservesOtherPagesAndUnchainsIncoming) {
  JitHarness h;

  // Page P0 (`0x8000_0000`): TB_A jumps to TB_B on P1 (`0x8000_1000`).
  const uint64_t p0 = kDramBase;
  const uint64_t p1 = kDramBase + 0x1000ULL;
  const uint64_t p2 = kDramBase + 0x2000ULL;

  std::vector<uint8_t> tb_a_code;
  PushU32(tb_a_code, EncodeJ(0x1000, 0, 0x6FU));
  h.WriteBytes(p0, tb_a_code);

  std::vector<uint8_t> tb_b_code;
  PushU32(tb_b_code, EncodeI(11, 0, 0U, 10, 0x13U));
  PushU32(tb_b_code, EncodeEcall());
  h.WriteBytes(p1, tb_b_code);

  // Page P2 (`0x8000_2000`): TB_C jumps to TB_D on the same page P2 (`0x8000_2010`).
  std::vector<uint8_t> tb_c_code;
  PushU32(tb_c_code, EncodeJ(0x10, 0, 0x6FU));
  h.WriteBytes(p2, tb_c_code);

  std::vector<uint8_t> tb_d_code;
  PushU32(tb_d_code, EncodeI(42, 0, 0U, 11, 0x13U));
  PushU32(tb_d_code, EncodeEcall());
  h.WriteBytes(p2 + 0x10ULL, tb_d_code);

  // Compile and direct-chain both `TB_A -> TB_B` and `TB_C -> TB_D`.
  h.cpu.pc = p0;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 11ULL);

  h.cpu.trap_pending = false;
  h.cpu.pc = p2;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[11], 42ULL);

  const TbKey key_a{p0, PrivMode::MACHINE, 0};
  const TbKey key_b{p1, PrivMode::MACHINE, 0};
  const TbKey key_c{p2, PrivMode::MACHINE, 0};
  const TbKey key_d{p2 + 0x10ULL, PrivMode::MACHINE, 0};

  CachedTb* const tb_a_before = h.tb_cache.LookupPhys(key_a);
  CachedTb* const tb_c_before = h.tb_cache.LookupPhys(key_c);
  CachedTb* const tb_d_before = h.tb_cache.LookupPhys(key_d);
  ASSERT_NE(tb_a_before, nullptr);
  ASSERT_NE(h.tb_cache.LookupPhys(key_b), nullptr);
  ASSERT_NE(tb_c_before, nullptr);
  ASSERT_NE(tb_d_before, nullptr);

  // Capture the full patched jump encoding in `TB_C` (4 bytes on ARM64, 5 bytes
  // on x86_64) so we verify `TB_C -> TB_D` stays chained after P1 invalidation.
#if defined(PRISM_HOST_X86_64)
  constexpr size_t kDirectPatchBytes = 5U;
#else
  constexpr size_t kDirectPatchBytes = 4U;
#endif
  std::array<uint8_t, kDirectPatchBytes> tb_c_branch_before{};
  std::memcpy(tb_c_branch_before.data(), tb_c_before->code.exit_patch_addrs[0], kDirectPatchBytes);

  // Invalidate ONLY P1 (`TB_B`), leaving P0 and P2 intact.
  const size_t invalidated = h.tb_cache.InvalidatePhysPage(p1);
  EXPECT_EQ(invalidated, 1U);
  EXPECT_EQ(h.tb_cache.FlushCount(), 0ULL);
  EXPECT_EQ(h.tb_cache.PageInvalidationCount(), 1ULL);
  EXPECT_EQ(h.stats.page_invalidations, 1ULL);

  EXPECT_EQ(h.tb_cache.LookupPhys(key_b), nullptr);
  EXPECT_EQ(h.tb_cache.LookupPhys(key_a), tb_a_before);
  EXPECT_EQ(h.tb_cache.LookupPhys(key_c), tb_c_before);
  EXPECT_EQ(h.tb_cache.LookupPhys(key_d), tb_d_before);

  // `TB_C -> TB_D` branch encoding must remain unchanged (still chained!).
  std::array<uint8_t, kDirectPatchBytes> tb_c_branch_after{};
  std::memcpy(tb_c_branch_after.data(), tb_c_before->code.exit_patch_addrs[0], kDirectPatchBytes);
  EXPECT_EQ(tb_c_branch_after, tb_c_branch_before);

  // Overwrite `TB_B` on P1 (`addi x10, x0, 99`) and re-run from `TB_A`:
  // because `TB_A -> TB_B` was unchained, `TB_A` exits to dispatcher and runs `99`!
  ASSERT_TRUE(h.bus.WritePhys(p1, 4, EncodeI(99, 0, 0U, 10, 0x13U)));
  h.cpu.trap_pending = false;
  h.cpu.pc = p0;
  h.cpu.gpr[10] = 0;
  h.RunSlice(50);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 99ULL);
  EXPECT_EQ(h.tb_cache.FlushCount(), 0ULL);
}

TEST(ChainingTest, PageGranularInvalidationHandlesStraddleTbReviewFocus2) {
  JitHarness h;

  const uint64_t p0 = kDramBase;
  const uint64_t p1 = kDramBase + 0x1000ULL;
  const uint64_t straddle_pc = p0 + 0xFFEULL;

  // 32-bit `addi x10, x0, 77` straddling `p0 + 0xFFE` into `p1 + 0x000`.
  const uint32_t insn_77 = EncodeI(77, 0, 0U, 10, 0x13U);
  std::vector<uint8_t> lo_bytes;
  PushU16(lo_bytes, static_cast<uint16_t>(insn_77 & 0xFFFFU));
  h.WriteBytes(straddle_pc, lo_bytes);

  std::vector<uint8_t> hi_bytes;
  PushU16(hi_bytes, static_cast<uint16_t>(insn_77 >> 16));
  PushU32(hi_bytes, EncodeEcall());
  h.WriteBytes(p1, hi_bytes);

  const IrBlock ir = h.translator.TranslateBlock(h.cpu, h.csrs, h.mmu, straddle_pc);
  const auto compiled_res = h.backend.Compile(ir, h.code_cache);
  ASSERT_TRUE(compiled_res.IsOk());

  const TbKey straddle_key{straddle_pc, PrivMode::MACHINE, 0, p1};
  CachedTb* const stored = h.tb_cache.Insert(straddle_key, straddle_pc, compiled_res.Value());
  ASSERT_NE(stored, nullptr);
  EXPECT_EQ(h.tb_cache.LookupPhys(straddle_key), stored);
  EXPECT_EQ(h.tb_cache.LookupPhys(TbKey{straddle_pc, PrivMode::MACHINE, 0}), nullptr);

  // Invalidating the SECOND physical page (`p1`) MUST invalidate the straddling TB
  // and cleanly detach it from `p0` so a subsequent `InvalidatePhysPage(p0)` returns 0.
  EXPECT_EQ(h.tb_cache.InvalidatePhysPage(p1), 1U);
  EXPECT_TRUE(stored->invalidated);
  EXPECT_EQ(h.tb_cache.LookupPhys(straddle_key), nullptr);
  EXPECT_EQ(h.tb_cache.InvalidatePhysPage(p0), 0U);
}

TEST(ChainingTest, SelfModifyingTbInvalidatesOnlyOwnPageReviewFocus1) {
  JitHarness h;

  // Rewire `mmu` callback to page-granular invalidation (mirroring Phase 2 `Machine`).
  Mmu pg_mmu(h.bus, h.tlb, [&h](uint64_t paddr) {
    h.tb_cache.InvalidatePhysPage(paddr);
    h.bus.UnmarkCodePage(paddr);
    h.cpu.exec_budget = 0;
  });

  const uint64_t p0 = kDramBase;
  const uint64_t p2 = kDramBase + 0x2000ULL;

  // Populate an unrelated TB on P2 to prove it survives P0's self-modification.
  std::vector<uint8_t> p2_code;
  PushU32(p2_code, EncodeI(55, 0, 0U, 11, 0x13U));
  PushU32(p2_code, EncodeEcall());
  h.WriteBytes(p2, p2_code);

  const IrBlock p2_ir = h.translator.TranslateBlock(h.cpu, h.csrs, pg_mmu, p2);
  const auto p2_tb_res = h.backend.Compile(p2_ir, h.code_cache);
  ASSERT_TRUE(p2_tb_res.IsOk());
  const TbKey key_p2{p2, PrivMode::MACHINE, 0};
  CachedTb* const tb_p2 = h.tb_cache.Insert(key_p2, p2, p2_tb_res.Value());
  ASSERT_NE(tb_p2, nullptr);
  h.bus.MarkCodePage(p2);

  // Self-modifying TB on P0:
  //   p0+0x00: sw x12, 0(x13)   -> overwrites `p0+0x08` with `addi x10, x0, 88`
  //   p0+0x04: jal x0, +4       -> exits TB to `p0+0x08`
  //   p0+0x08: addi x10, x0, 11 -> overwritten before execution!
  //   p0+0x0C: ecall
  std::vector<uint8_t> p0_code;
  PushU32(p0_code, EncodeS(0, 12, 13, 2U, 0x23U));
  PushU32(p0_code, EncodeJ(4, 0, 0x6FU));
  PushU32(p0_code, EncodeI(11, 0, 0U, 10, 0x13U));
  PushU32(p0_code, EncodeEcall());
  h.WriteBytes(p0, p0_code);

  // Pre-compile `p0+0x08` (`addi x10, x0, 11`) so the stale translation exists in cache!
  const IrBlock stale_ir = h.translator.TranslateBlock(h.cpu, h.csrs, pg_mmu, p0 + 8ULL);
  const auto stale_tb_res = h.backend.Compile(stale_ir, h.code_cache);
  ASSERT_TRUE(stale_tb_res.IsOk());
  const TbKey key_stale{p0 + 8ULL, PrivMode::MACHINE, 0};
  ASSERT_NE(h.tb_cache.Insert(key_stale, p0 + 8ULL, stale_tb_res.Value()), nullptr);
  h.bus.MarkCodePage(p0);
  h.tlb.InvalidateAllWriteTags();

  // Point `env.mmu` to `pg_mmu` and execute from `p0`.
  h.env.mmu = &pg_mmu;
  h.cpu.pc = p0;
  h.cpu.gpr[10] = 0;
  h.cpu.gpr[12] = EncodeI(88, 0, 0U, 10, 0x13U);
  h.cpu.gpr[13] = p0 + 8ULL;

  const IrBlock smc_ir = h.translator.TranslateBlock(h.cpu, h.csrs, pg_mmu, p0);
  const auto smc_tb_res = h.backend.Compile(smc_ir, h.code_cache);
  ASSERT_TRUE(smc_tb_res.IsOk());
  const TbKey key_p0{p0, PrivMode::MACHINE, 0};
  CachedTb* const tb_p0 = h.tb_cache.Insert(key_p0, p0, smc_tb_res.Value());
  ASSERT_NE(tb_p0, nullptr);

  h.cpu.exec_budget = 50;
  ASSERT_TRUE(h.trampoline.Enter(h.cpu, tb_p0->code.entry).IsOk());

  // Self-modifying store invalidated P0, unmarked P0, zeroed `exec_budget`, and spared P2!
  EXPECT_TRUE(tb_p0->invalidated);
  EXPECT_EQ(h.tb_cache.LookupPhys(key_stale), nullptr);
  EXPECT_EQ(h.tb_cache.LookupPhys(key_p2), tb_p2);
  EXPECT_FALSE(tb_p2->invalidated);
  EXPECT_FALSE(h.bus.IsCodePage(p0));
  EXPECT_TRUE(h.bus.IsCodePage(p2));
  EXPECT_EQ(h.tb_cache.FlushCount(), 0ULL);
  EXPECT_EQ(h.tb_cache.PageInvalidationCount(), 1ULL);

  // Re-translating `p0 + 8` now observes the newly stored `addi x10, x0, 88`!
  const IrBlock fresh_ir = h.translator.TranslateBlock(h.cpu, h.csrs, pg_mmu, p0 + 8ULL);
  const auto fresh_tb_res = h.backend.Compile(fresh_ir, h.code_cache);
  ASSERT_TRUE(fresh_tb_res.IsOk());
  h.cpu.exec_budget = 50;
  ASSERT_TRUE(h.trampoline.Enter(h.cpu, fresh_tb_res.Value().entry).IsOk());
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 88ULL);
}

TEST(ChainingTest, ThreeBankPrivVaddrJumpCacheIsolationAndPatchOwnerLookup) {
  JitHarness h;

  constexpr uint64_t kSharedVaddr = 0x10000ULL;
  uint8_t dummy_u[16]{};
  uint8_t dummy_s[16]{};
  uint8_t dummy_m[16]{};
  uint32_t patch_slot_u = 0U;
  uint32_t patch_slot_s = 0U;

  CompiledTb tb_u{};
  tb_u.entry = dummy_u;
  tb_u.code_size = 16U;
  tb_u.start_pc = kSharedVaddr;
  tb_u.exit_patch_addrs[0] = &patch_slot_u;

  CompiledTb tb_s{};
  tb_s.entry = dummy_s;
  tb_s.code_size = 16U;
  tb_s.start_pc = kSharedVaddr;
  tb_s.exit_patch_addrs[1] = &patch_slot_s;

  CompiledTb tb_m{};
  tb_m.entry = dummy_m;
  tb_m.code_size = 16U;
  tb_m.start_pc = kSharedVaddr;

  // Insert the exact same virtual PC into all 3 privilege banks (`U`, `S`, `M`).
  h.tb_cache.SetActivePriv(PrivMode::USER);
  CachedTb* stored_u =
      h.tb_cache.Insert(TbKey{kDramBase + 0x1000ULL, PrivMode::USER, 1U}, kSharedVaddr, tb_u);
  ASSERT_NE(stored_u, nullptr);

  h.tb_cache.SetActivePriv(PrivMode::SUPERVISOR);
  CachedTb* stored_s =
      h.tb_cache.Insert(TbKey{kDramBase + 0x2000ULL, PrivMode::SUPERVISOR, 1U}, kSharedVaddr, tb_s);
  ASSERT_NE(stored_s, nullptr);

  h.tb_cache.SetActivePriv(PrivMode::MACHINE);
  CachedTb* stored_m =
      h.tb_cache.Insert(TbKey{kDramBase + 0x3000ULL, PrivMode::MACHINE, 0U}, kSharedVaddr, tb_m);
  ASSERT_NE(stored_m, nullptr);

  // Switching privilege banks preserves all 3 vaddr + JumpCache banks with zero flushes.
  EXPECT_EQ(h.tb_cache.VaddrFlushCount(), 0ULL);
  const size_t jc_idx = prism::TbCache::JumpCacheIndex(kSharedVaddr);

  h.tb_cache.SetActivePriv(PrivMode::USER);
  EXPECT_EQ(h.tb_cache.LookupVaddr(kSharedVaddr), stored_u);
  EXPECT_EQ(h.tb_cache.JumpCacheData()[jc_idx].tb_entry, dummy_u);

  h.tb_cache.SetActivePriv(PrivMode::SUPERVISOR);
  EXPECT_EQ(h.tb_cache.LookupVaddr(kSharedVaddr), stored_s);
  EXPECT_EQ(h.tb_cache.JumpCacheData()[jc_idx].tb_entry, dummy_s);

  h.tb_cache.SetActivePriv(PrivMode::MACHINE);
  EXPECT_EQ(h.tb_cache.LookupVaddr(kSharedVaddr), stored_m);
  EXPECT_EQ(h.tb_cache.JumpCacheData()[jc_idx].tb_entry, dummy_m);

  // Flat patch owner lookup resolves both registered slots and returns null for unknown addresses.
  EXPECT_EQ(h.tb_cache.LookupPatchOwner(&patch_slot_u), std::make_pair(stored_u, uint8_t{0}));
  EXPECT_EQ(h.tb_cache.LookupPatchOwner(&patch_slot_s), std::make_pair(stored_s, uint8_t{1}));
  EXPECT_EQ(h.tb_cache.LookupPatchOwner(dummy_m),
            std::make_pair(static_cast<CachedTb*>(nullptr), uint8_t{0}));

  // `FlushVaddrCache` invalidates all 3 privilege banks cleanly.
  h.tb_cache.FlushVaddrCache();
  for (PrivMode mode : {PrivMode::USER, PrivMode::SUPERVISOR, PrivMode::MACHINE}) {
    h.tb_cache.SetActivePriv(mode);
    EXPECT_EQ(h.tb_cache.LookupVaddr(kSharedVaddr), nullptr);
    EXPECT_EQ(h.tb_cache.JumpCacheData()[jc_idx].vaddr, prism::kInvalidJumpVaddr);
  }
}

TEST(ChainingTest, StraddleMultiVaAliasesInvalidateIndependentlyAcrossPageAndVaddrFlush) {
  JitHarness h;

  constexpr uint64_t kP0 = kDramBase + 0x10000ULL;
  constexpr uint64_t kP1 = kDramBase + 0x11000ULL;
  constexpr uint64_t kP2 = kDramBase + 0x12000ULL;
  constexpr uint64_t kVa1 = 0x10FFEULL;
  constexpr uint64_t kVa2 = 0x20FFEULL;
  const TbKey key1{kP0 + 0xFFEULL, PrivMode::USER, 3U, kP1};
  const TbKey key2{kP0 + 0xFFEULL, PrivMode::USER, 3U, kP2};

  uint8_t code1[16]{};
  uint8_t code2[16]{};

  CompiledTb tb1{};
  tb1.entry = code1;
  tb1.code_size = 16U;
  tb1.start_pc = kVa1;
  tb1.exit_patch_addrs[0] = code1 + 4;

  CompiledTb tb2{};
  tb2.entry = code2;
  tb2.code_size = 16U;
  tb2.start_pc = kVa2;
  tb2.exit_patch_addrs[0] = code2 + 4;

  // Insert two distinct `0x...FFE` straddling TBs sharing `phys_page0 = kP0`
  // with distinct second physical pages (`kP1` vs `kP2`). Unified `TbKey`
  // keeps both resident without overwriting each other.
  h.tb_cache.SetActivePriv(PrivMode::USER);
  CachedTb* stored1 = h.tb_cache.Insert(key1, kVa1, tb1);
  CachedTb* stored2 = h.tb_cache.Insert(key2, kVa2, tb2);
  ASSERT_NE(stored1, nullptr);
  ASSERT_NE(stored2, nullptr);
  EXPECT_EQ(h.tb_cache.LookupPhys(key1), stored1);
  EXPECT_EQ(h.tb_cache.LookupPhys(key2), stored2);
  EXPECT_EQ(h.tb_cache.LookupVaddr(kVa1), stored1);
  EXPECT_EQ(h.tb_cache.LookupVaddr(kVa2), stored2);
  EXPECT_EQ(h.tb_cache.TbCount(), 2U);
  EXPECT_EQ(h.tb_cache.PatchOwnerCount(), 2U);

  // Evicting `kP1` invalidates `stored1` ONLY, clears vaddr mappings without
  // bumping `VaddrFlushCount()`, and preserves `stored2` in `phys_table_`.
  const uint64_t vflush_before_inv = h.tb_cache.VaddrFlushCount();
  EXPECT_EQ(h.tb_cache.InvalidatePhysPage(kP1), 1U);
  EXPECT_EQ(h.tb_cache.VaddrFlushCount(), vflush_before_inv);
  EXPECT_TRUE(stored1->IsInvalidated());
  EXPECT_FALSE(stored2->IsInvalidated());
  EXPECT_EQ(h.tb_cache.LookupPhys(key1), nullptr);
  EXPECT_EQ(h.tb_cache.LookupPhys(key2), stored2);
  EXPECT_EQ(h.tb_cache.TbCount(), 1U);
  EXPECT_EQ(h.tb_cache.PatchOwnerCount(), 1U);
  EXPECT_EQ(h.tb_cache.LookupPatchOwner(code1 + 4).first, nullptr);
  EXPECT_EQ(h.tb_cache.LookupPatchOwner(code2 + 4).first, stored2);

  // Re-bind `kVa2` and run `FlushVaddrCache()`: vaddr lookup MUST miss, while
  // the valid physical straddle TB `stored2` remains cached under `key2`.
  h.tb_cache.BindVaddr(kVa2, *stored2);
  EXPECT_EQ(h.tb_cache.LookupVaddr(kVa2), stored2);

  h.tb_cache.FlushVaddrCache();
  EXPECT_EQ(h.tb_cache.VaddrFlushCount(), vflush_before_inv + 1U);
  EXPECT_EQ(h.tb_cache.LookupVaddr(kVa2), nullptr);
  EXPECT_FALSE(stored2->IsInvalidated());
  EXPECT_EQ(h.tb_cache.LookupPhys(key2), stored2);
  EXPECT_EQ(h.tb_cache.TbCount(), 1U);
  EXPECT_EQ(h.tb_cache.PatchOwnerCount(), 1U);
  EXPECT_EQ(h.tb_cache.LookupPatchOwner(code2 + 4).first, stored2);

  // Evicting `kP2` invalidates `stored2`, detaches it from `kP0`, and drops
  // both `TbCount()` and `PatchOwnerCount()` cleanly to `0`.
  EXPECT_EQ(h.tb_cache.InvalidatePhysPage(kP2), 1U);
  EXPECT_TRUE(stored2->IsInvalidated());
  EXPECT_EQ(h.tb_cache.LookupPhys(key2), nullptr);
  EXPECT_EQ(h.tb_cache.TbCount(), 0U);
  EXPECT_EQ(h.tb_cache.PatchOwnerCount(), 0U);
  EXPECT_EQ(h.tb_cache.LookupPatchOwner(code2 + 4).first, nullptr);
  EXPECT_EQ(h.tb_cache.InvalidatePhysPage(kP0), 0U);
}

TEST(ChainingTest, PcRelUserTbsReuseCodeAndSamePageChainsAcrossAslrVirtualAddresses) {
  JitHarness h;
  h.enable_pcrel = true;

  // Build two Sv39 page tables modeling two ASLR user processes sharing the
  // exact same 2 physical code pages (`PA_P0`, `PA_P1`):
  //   - AS1 (`satp1`): `VA1 = 0x10000 -> PA_P0`, `VA1 + 0x1000 = 0x11000 -> PA_P1`
  //   - AS2 (`satp2`): `VA2 = 0x20000 -> PA_P0`, `VA2 + 0x1000 = 0x21000 -> PA_P1`
  const uint64_t l2_1 = kDramBase + 0x20000ULL;
  const uint64_t l1_1 = kDramBase + 0x21000ULL;
  const uint64_t l0_1 = kDramBase + 0x22000ULL;
  const uint64_t l2_2 = kDramBase + 0x23000ULL;
  const uint64_t l1_2 = kDramBase + 0x24000ULL;
  const uint64_t l0_2 = kDramBase + 0x25000ULL;

  const uint64_t pa_p0 = kDramBase + 0x10000ULL;
  const uint64_t pa_p1 = kDramBase + 0x11000ULL;
  constexpr uint64_t kVa1 = 0x10000ULL;
  constexpr uint64_t kVa2 = 0x20000ULL;
  constexpr uint64_t kUserRx = kPteV | kPteR | kPteX | kPteU | kPteA;

  MapSv394k(h.bus, l2_1, l1_1, l0_1, kVa1, pa_p0, kUserRx);
  MapSv394k(h.bus, l2_1, l1_1, l0_1, kVa1 + 0x1000ULL, pa_p1, kUserRx);
  MapSv394k(h.bus, l2_2, l1_2, l0_2, kVa2, pa_p0, kUserRx);
  MapSv394k(h.bus, l2_2, l1_2, l0_2, kVa2 + 0x1000ULL, pa_p1, kUserRx);

  // Page 0 (`pa_p0`):
  //   +0x00: auipc x5, 0x3000        -> x5 = VA + 0x3000
  //   +0x04: jal   x6, +0x3C         -> x6 = VA + 0x08, same-page direct jump to +0x40
  //   +0x40: addi  x7, x7, 1
  //   +0x44: bne   x7, x8, -4        -> same-page chained loop at +0x40
  //   +0x48: jal   x9, +0xFB8        -> x9 = VA + 0x4C, cross-page jump to VA + 0x1000 (Page 1!)
  //   +0x80: ld    x12, 0(x13)       -> faulting load at VA + 0x80 (unmapped x13)
  //   +0x84: ecall
  //   +0xC0: ebreak                  -> breakpoint trap at VA + 0xC0 (`tval == VA + 0xC0`)
  std::vector<uint8_t> tb0;
  PushU32(tb0, EncodeU(0x3000, 5, 0x17U));  // auipc x5, 0x3000
  PushU32(tb0, EncodeJ(0x3C, 6, 0x6FU));    // jal x6, +0x3C (-> +0x40)
  h.WriteBytes(pa_p0 + 0x00ULL, tb0);

  std::vector<uint8_t> tb1;
  PushU32(tb1, EncodeI(1, 7, 0U, 7, 0x13U));   // addi x7, x7, 1
  PushU32(tb1, EncodeB(-4, 8, 7, 1U, 0x63U));  // bne x7, x8, -4 (-> +0x40)
  PushU32(tb1, EncodeJ(0xFB8, 9, 0x6FU));      // jal x9, +0xFB8 (-> +0x1000)
  h.WriteBytes(pa_p0 + 0x40ULL, tb1);

  std::vector<uint8_t> tb_fault;
  PushU32(tb_fault, EncodeI(0, 13, 3U, 12, 0x03U));  // ld x12, 0(x13)
  PushU32(tb_fault, EncodeEcall());
  h.WriteBytes(pa_p0 + 0x80ULL, tb_fault);

  std::vector<uint8_t> tb_ebreak;
  PushU32(tb_ebreak, EncodeEbreak());
  h.WriteBytes(pa_p0 + 0xC0ULL, tb_ebreak);

  // Page 1 (`pa_p1`):
  //   +0x00: auipc x10, 0x5000       -> x10 = (VA + 0x1000) + 0x5000 = VA + 0x6000
  //   +0x04: jalr  x11, x9, 0x34     -> x11 = VA + 0x1008, indirect jump back to VA + 0x80!
  std::vector<uint8_t> p1_code;
  PushU32(p1_code, EncodeU(0x5000, 10, 0x17U));       // auipc x10, 0x5000
  PushU32(p1_code, EncodeI(0x34, 9, 0U, 11, 0x67U));  // jalr x11, x9, 0x34 (-> VA + 0x80)
  h.WriteBytes(pa_p1 + 0x00ULL, p1_code);

  bool changed = false;
  h.cpu.priv = PrivMode::SUPERVISOR;
  ASSERT_TRUE(h.csrs.Write(prism::csr::kSatp, h.cpu, MakeSv39Satp(l2_1), changed));
  h.cpu.priv = PrivMode::USER;
  h.tb_cache.SetActivePriv(PrivMode::USER);
  h.cpu.jump_cache_ptr = h.tb_cache.JumpCacheData();
  h.mmu.SyncActiveTlb(h.cpu, h.csrs);

  // Run AS1 (`VA1 = 0x10000`) through AUIPC -> same-page JAL -> loop (5 iters)
  // -> cross-page JAL (JumpCache) -> Page 1 AUIPC -> JALR -> faulting LD at VA1 + 0x80.
  h.cpu.pc = kVa1;
  h.cpu.gpr[7] = 0;
  h.cpu.gpr[8] = 5;
  h.cpu.gpr[13] = 0xDEAD0000ULL;
  h.RunSlice(200);

  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(prism::ExceptionCode::LOAD_PAGE_FAULT));
  EXPECT_EQ(h.cpu.pc, kVa1 + 0x80ULL);
  EXPECT_EQ(h.cpu.gpr[5], kVa1 + 0x3000ULL);
  EXPECT_EQ(h.cpu.gpr[6], kVa1 + 0x08ULL);
  EXPECT_EQ(h.cpu.gpr[7], 5ULL);
  EXPECT_EQ(h.cpu.gpr[9], kVa1 + 0x4CULL);
  EXPECT_EQ(h.cpu.gpr[10], kVa1 + 0x6000ULL);
  EXPECT_EQ(h.cpu.gpr[11], kVa1 + 0x1008ULL);

  // Verify the cross-page exit at `+0x48` emitted NO direct patch slot (uses JumpCache).
  CachedTb* const tb_cross = h.tb_cache.LookupVaddr(kVa1 + 0x48ULL);
  ASSERT_NE(tb_cross, nullptr);
  EXPECT_TRUE(tb_cross->code.pcrel);
  EXPECT_EQ(tb_cross->code.exit_patch_addrs[0], nullptr);

  // Also compile and execute `EBREAK` at `VA1 + 0xC0`.
  h.cpu.trap_pending = false;
  h.cpu.pc = kVa1 + 0xC0ULL;
  h.RunSlice(20);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(prism::ExceptionCode::BREAKPOINT));
  EXPECT_EQ(h.cpu.pc, kVa1 + 0xC0ULL);
  EXPECT_EQ(h.cpu.pending_trap.tval, kVa1 + 0xC0ULL);

  const uint64_t tbs_after_as1 = h.stats.tbs_compiled;
  const uint64_t chains_after_as1 = h.tb_cache.ChainCount();
  EXPECT_GT(chains_after_as1, 0ULL);

  // Switch `satp` to AS2 (`VA2 = 0x20000`, different ASLR base for SAME physical pages)
  // and flush vaddr/TLB caches, exactly as Linux `switch_mm` does.
  h.cpu.priv = PrivMode::SUPERVISOR;
  ASSERT_TRUE(h.csrs.Write(prism::csr::kSatp, h.cpu, MakeSv39Satp(l2_2), changed));
  h.cpu.priv = PrivMode::USER;
  h.tlb.FlushAll();
  h.tb_cache.FlushVaddrCache();

  // Execute the EXACT SAME program at `VA2 = 0x20000`:
  //   - ZERO new TBs compiled (`tbs_compiled == tbs_after_as1`)!
  //   - ZERO new chains needed (`ChainCount() == chains_after_as1`, same-page chains survived)!
  //   - Every PC-relative result (`AUIPC`, `JAL`, `JALR`, cross-page `AUIPC`, faulting `LD` PC)
  //     must reflect `VA2`, NOT `VA1`!
  h.cpu.trap_pending = false;
  h.cpu.pc = kVa2;
  h.cpu.gpr[5] = 0;
  h.cpu.gpr[6] = 0;
  h.cpu.gpr[7] = 0;
  h.cpu.gpr[8] = 5;
  h.cpu.gpr[9] = 0;
  h.cpu.gpr[10] = 0;
  h.cpu.gpr[11] = 0;
  h.cpu.gpr[13] = 0xDEAD0000ULL;
  h.RunSlice(200);

  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(prism::ExceptionCode::LOAD_PAGE_FAULT));
  EXPECT_EQ(h.cpu.pc, kVa2 + 0x80ULL);
  EXPECT_EQ(h.cpu.gpr[5], kVa2 + 0x3000ULL);
  EXPECT_EQ(h.cpu.gpr[6], kVa2 + 0x08ULL);
  EXPECT_EQ(h.cpu.gpr[7], 5ULL);
  EXPECT_EQ(h.cpu.gpr[9], kVa2 + 0x4CULL);
  EXPECT_EQ(h.cpu.gpr[10], kVa2 + 0x6000ULL);
  EXPECT_EQ(h.cpu.gpr[11], kVa2 + 0x1008ULL);
  EXPECT_EQ(h.stats.tbs_compiled, tbs_after_as1);
  EXPECT_EQ(h.tb_cache.ChainCount(), chains_after_as1);

  // Run a second pass at `VA2` to verify the cross-page `JAL` at `+0x48` now hits
  // `JumpCache` inline (incrementing `indirect_cache_hits` and refreshing `pc_page_base`).
  const uint64_t jc_hits_before = h.cpu.indirect_cache_hits;
  h.cpu.trap_pending = false;
  h.cpu.pc = kVa2;
  h.cpu.gpr[7] = 0;
  h.cpu.gpr[10] = 0;
  h.RunSlice(200);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pc, kVa2 + 0x80ULL);
  EXPECT_EQ(h.cpu.gpr[10], kVa2 + 0x6000ULL);
  EXPECT_GE(h.cpu.indirect_cache_hits, jc_hits_before + 2ULL);  // cross-page JAL + JALR both hit!

  // Verify relocated `EBREAK` at `VA2 + 0xC0` reports exact `VA2 + 0xC0` in BOTH `pc` and `tval`
  // with ZERO recompilation.
  h.cpu.trap_pending = false;
  h.cpu.pc = kVa2 + 0xC0ULL;
  h.RunSlice(20);
  ASSERT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(prism::ExceptionCode::BREAKPOINT));
  EXPECT_EQ(h.cpu.pc, kVa2 + 0xC0ULL);
  EXPECT_EQ(h.cpu.pending_trap.tval, kVa2 + 0xC0ULL);
  EXPECT_EQ(h.stats.tbs_compiled, tbs_after_as1);

  // Verify `TbCache::Chain` defensively refuses to direct-chain mismatched
  // `pcrel` TBs or `pcrel` TBs on different physical pages, and verify
  // `UpdateJumpCache` refreshes a collided JumpCache slot.
  CachedTb* const tb_p0 = h.tb_cache.LookupVaddr(kVa2);
  CachedTb* const tb_p1 = h.tb_cache.LookupVaddr(kVa2 + 0x1000ULL);
  ASSERT_NE(tb_p0, nullptr);
  ASSERT_NE(tb_p1, nullptr);
  ASSERT_TRUE(tb_p0->code.pcrel && tb_p1->code.pcrel);
  ASSERT_NE(tb_p0->phys_page0, tb_p1->phys_page0);
  const uint64_t chains_before_refuse = h.tb_cache.ChainCount();
  EXPECT_TRUE(h.tb_cache.Chain(*tb_p0, 0, *tb_p1).IsOk());
  EXPECT_EQ(h.tb_cache.ChainCount(), chains_before_refuse);

  CachedTb non_pcrel_stub{};
  non_pcrel_stub.code = tb_p1->code;
  non_pcrel_stub.code.pcrel = false;
  non_pcrel_stub.phys_page0 = tb_p0->phys_page0;
  EXPECT_TRUE(h.tb_cache.Chain(*tb_p0, 0, non_pcrel_stub).IsOk());
  EXPECT_EQ(h.tb_cache.ChainCount(), chains_before_refuse);

  const size_t jc_idx = prism::TbCache::JumpCacheIndex(kVa2 + 0x1000ULL);
  h.tb_cache.JumpCacheData()[jc_idx] = JumpCacheEntry{prism::kInvalidJumpVaddr, nullptr};
  h.tb_cache.UpdateJumpCache(kVa2 + 0x1000ULL, *tb_p1);
  EXPECT_EQ(h.tb_cache.JumpCacheData()[jc_idx].vaddr, kVa2 + 0x1000ULL);
  EXPECT_EQ(h.tb_cache.JumpCacheData()[jc_idx].tb_entry, tb_p1->code.entry);
}

TEST(ChainingTest, PatchOwnerTombstonesLiveTbCountMultiVaAndClassifyChain) {
  JitHarness h;

  // 1. `ClassifyChain`: single source of truth across pcrel, non-pcrel, straddle, and invalidated.
  {
    uint8_t dummy_a[4]{};
    uint8_t dummy_b[4]{};

    CachedTb a{};
    a.code.entry = dummy_a;
    a.code.start_pc = 0x10000ULL;
    a.phys_page0 = kDramBase;

    CachedTb b{};
    b.code.entry = dummy_b;
    b.code.start_pc = 0x10040ULL;
    b.phys_page0 = kDramBase;

    EXPECT_EQ(prism::TbCache::ClassifyChain(a, b), prism::TbCache::ChainKind::SAME_PAGE);

    b.code.start_pc = 0x11000ULL;
    EXPECT_EQ(prism::TbCache::ClassifyChain(a, b), prism::TbCache::ChainKind::CROSS_PAGE);

    b.code.start_pc = 0x10FFEULL;
    EXPECT_EQ(prism::TbCache::ClassifyChain(a, b), prism::TbCache::ChainKind::CROSS_PAGE);

    a.code.pcrel = true;
    b.code.pcrel = false;
    EXPECT_EQ(prism::TbCache::ClassifyChain(a, b), prism::TbCache::ChainKind::DISALLOWED);

    b.code.pcrel = true;
    b.code.start_pc = 0x20040ULL;  // Different VA, same physical page -> SAME_PAGE for pcrel.
    EXPECT_EQ(prism::TbCache::ClassifyChain(a, b), prism::TbCache::ChainKind::SAME_PAGE);

    b.phys_page0 = kDramBase + 0x1000ULL;
    EXPECT_EQ(prism::TbCache::ClassifyChain(a, b), prism::TbCache::ChainKind::DISALLOWED);

    b.phys_page0 = kDramBase;
    b.invalidated = true;
    EXPECT_EQ(prism::TbCache::ClassifyChain(a, b), prism::TbCache::ChainKind::DISALLOWED);
  }

  // 2a. Distinct `phys_page1` COW straddles coexist without overwriting each
  //     other (including via the 4-arg legacy `Insert(..., phys_page1)` overload),
  //     survive `FlushVaddrCache()` in `phys_table_`, and reclaim cleanly on SMC.
  {
    constexpr uint64_t kP0 = kDramBase + 0x10000ULL;
    constexpr uint64_t kP1 = kDramBase + 0x11000ULL;
    constexpr uint64_t kP2 = kDramBase + 0x12000ULL;
    constexpr uint64_t kVa1 = 0x10FFEULL;
    constexpr uint64_t kVa2 = 0x20FFEULL;
    const TbKey base_key{kP0 + 0xFFEULL, PrivMode::USER, 3U};
    const TbKey key1{kP0 + 0xFFEULL, PrivMode::USER, 3U, kP1};
    const TbKey key2{kP0 + 0xFFEULL, PrivMode::USER, 3U, kP2};

    alignas(4) uint8_t code1[16]{};
    alignas(4) uint8_t code2[16]{};

    CompiledTb tb1{};
    tb1.entry = code1;
    tb1.code_size = 16U;
    tb1.start_pc = kVa1;
    tb1.exit_patch_addrs[0] = code1 + 4;

    CompiledTb tb2{};
    tb2.entry = code2;
    tb2.code_size = 16U;
    tb2.start_pc = kVa2;
    tb2.exit_patch_addrs[0] = code2 + 4;
    tb2.exit_patch_addrs[1] = code2 + 8;

    h.tb_cache.SetActivePriv(PrivMode::USER);
    CachedTb* s1 = h.tb_cache.Insert(base_key, kVa1, tb1, kP1);
    CachedTb* s2 = h.tb_cache.Insert(base_key, kVa2, tb2, kP2);
    ASSERT_NE(s1, nullptr);
    ASSERT_NE(s2, nullptr);
    EXPECT_EQ(h.tb_cache.LookupPhys(key1), s1);
    EXPECT_EQ(h.tb_cache.LookupPhys(key2), s2);
    EXPECT_EQ(h.tb_cache.TbCount(), 2U);
    EXPECT_EQ(h.tb_cache.PatchOwnerCount(), 3U);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(code1 + 4).first, s1);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(code2 + 8).first, s2);

    // Evict `kP2` FIRST: `TbCount()` drops to `1`, `s2`'s 2 patch owners are
    // reclaimed, and `s1` remains live under `key1`.
    EXPECT_EQ(h.tb_cache.InvalidatePhysPage(kP2), 1U);
    EXPECT_EQ(h.tb_cache.TbCount(), 1U);
    EXPECT_EQ(h.tb_cache.PatchOwnerCount(), 1U);
    EXPECT_EQ(h.tb_cache.LookupPhys(key2), nullptr);
    EXPECT_EQ(h.tb_cache.LookupPhys(key1), s1);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(code2 + 4).first, nullptr);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(code2 + 8).first, nullptr);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(code1 + 4).first, s1);

    // `FlushVaddrCache()` clears vaddr mappings while preserving valid physical
    // straddle `s1`; `InvalidatePhysPage(kP1)` evicts it cleanly to `0`.
    h.tb_cache.BindVaddr(kVa1, *s1);
    h.tb_cache.FlushVaddrCache();
    EXPECT_EQ(h.tb_cache.LookupVaddr(kVa1), nullptr);
    EXPECT_EQ(h.tb_cache.LookupPhys(key1), s1);
    EXPECT_EQ(h.tb_cache.TbCount(), 1U);
    EXPECT_EQ(h.tb_cache.PatchOwnerCount(), 1U);

    EXPECT_EQ(h.tb_cache.InvalidatePhysPage(kP1), 1U);
    EXPECT_EQ(h.tb_cache.LookupPhys(key1), nullptr);
    EXPECT_EQ(h.tb_cache.TbCount(), 0U);
    EXPECT_EQ(h.tb_cache.PatchOwnerCount(), 0U);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(code1 + 4).first, nullptr);
    EXPECT_EQ(h.tb_cache.InvalidatePhysPage(kP0), 0U);
  }

  // 2b. Same-`TbKey` non-`pcrel` VA-alias coexistence + `PhysEraseIfMatches`
  //     correctness: two distinct VAs mapped to the exact same non-straddling
  //     `TbKey{kP0, USER, 0U}` coexist in `tbs_`/`page_tbs_`/`patch_owner_table_`.
  {
    constexpr uint64_t kP0 = kDramBase + 0x14000ULL;
    constexpr uint64_t kVaA = 0x30000ULL;
    constexpr uint64_t kVaB = 0x40000ULL;
    const TbKey alias_key{kP0, PrivMode::USER, 0U};

    alignas(4) uint8_t code_a[16]{};
    alignas(4) uint8_t code_b[16]{};

    CompiledTb tb_a{};
    tb_a.entry = code_a;
    tb_a.code_size = 16U;
    tb_a.start_pc = kVaA;
    tb_a.exit_patch_addrs[0] = code_a + 4;

    CompiledTb tb_b{};
    tb_b.entry = code_b;
    tb_b.code_size = 16U;
    tb_b.start_pc = kVaB;
    tb_b.exit_patch_addrs[0] = code_b + 4;
    tb_b.exit_patch_addrs[1] = code_b + 8;

    h.tb_cache.SetActivePriv(PrivMode::USER);
    CachedTb* const s_a = h.tb_cache.Insert(alias_key, kVaA, tb_a);
    CachedTb* const s_b = h.tb_cache.Insert(alias_key, kVaB, tb_b);
    ASSERT_NE(s_a, nullptr);
    ASSERT_NE(s_b, nullptr);
    EXPECT_NE(s_a, s_b);
    EXPECT_EQ(h.tb_cache.LookupPhys(alias_key), s_b);
    EXPECT_EQ(h.tb_cache.LookupVaddr(kVaA), s_a);
    EXPECT_EQ(h.tb_cache.LookupVaddr(kVaB), s_b);
    EXPECT_EQ(h.tb_cache.TbCount(), 2U);
    EXPECT_EQ(h.tb_cache.PatchOwnerCount(), 3U);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(code_a + 4).first, s_a);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(code_b + 4).first, s_b);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(code_b + 8).first, s_b);

    // Invalidating `kP0` visits `s_a` first (`PhysEraseIfMatches` leaves `s_b`'s
    // slot intact), then visits `s_b` (`PhysEraseIfMatches` erases `alias_key`),
    // reclaiming both TBs and all 3 patch-owner entries cleanly.
    EXPECT_EQ(h.tb_cache.InvalidatePhysPage(kP0), 2U);
    EXPECT_TRUE(s_a->IsInvalidated());
    EXPECT_TRUE(s_b->IsInvalidated());
    EXPECT_EQ(h.tb_cache.LookupPhys(alias_key), nullptr);
    EXPECT_EQ(h.tb_cache.LookupVaddr(kVaA), nullptr);
    EXPECT_EQ(h.tb_cache.LookupVaddr(kVaB), nullptr);
    EXPECT_EQ(h.tb_cache.TbCount(), 0U);
    EXPECT_EQ(h.tb_cache.PatchOwnerCount(), 0U);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(code_a + 4).first, nullptr);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(code_b + 4).first, nullptr);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(code_b + 8).first, nullptr);
  }

  // 3. Repeated SMC insert + invalidate cycles reclaim `patch_owner_table_` tombstones
  //    cleanly (count returns to 0 on every cycle) and keep O(1) incoming/page detach exact.
  {
    const uint64_t target_pa = kDramBase + 0x20000ULL;
    const uint64_t src_pa_base = kDramBase + 0x21000ULL;

    // Emit one stable target TB and three source TBs on distinct pages all chaining into it.
    std::vector<uint8_t> nop_prog;
    PushU32(nop_prog, EncodeI(1, 10, 0U, 10, 0x13U));
    PushU32(nop_prog, EncodeEcall());
    h.WriteBytes(target_pa, nop_prog);
    CachedTb* const target_tb = h.ResolveTb(target_pa);
    ASSERT_NE(target_tb, nullptr);

    std::vector<CachedTb*> sources;
    for (uint64_t i = 0; i < 3ULL; ++i) {
      const uint64_t pa = src_pa_base + i * 0x1000ULL;
      std::vector<uint8_t> jmp_prog;
      PushU32(jmp_prog, EncodeJ(static_cast<int32_t>(target_pa - pa), 0, 0x6FU));
      h.WriteBytes(pa, jmp_prog);
      CachedTb* const src = h.ResolveTb(pa);
      ASSERT_NE(src, nullptr);
      ASSERT_TRUE(h.tb_cache.Chain(*src, 0U, *target_tb).IsOk());
      sources.push_back(src);
    }

    // Invalidate the middle source page (exercises swap-and-pop inside `incoming_patches_`),
    // then the target page (unchains the remaining two sources cleanly).
    EXPECT_EQ(h.tb_cache.InvalidatePhysPage(src_pa_base + 0x1000ULL), 1U);
    EXPECT_EQ(h.tb_cache.InvalidatePhysPage(target_pa), 1U);
    EXPECT_EQ(h.tb_cache.InvalidatePhysPage(src_pa_base), 1U);
    EXPECT_EQ(h.tb_cache.InvalidatePhysPage(src_pa_base + 0x2000ULL), 1U);
    EXPECT_EQ(h.tb_cache.TbCount(), 0U);
    EXPECT_EQ(h.tb_cache.PatchOwnerCount(), 0U);
  }

  // 4. Stress >9,000 SMC insert + invalidate cycles across distinct patch
  //    addresses to cross the `16384 / 2 = 8192` tombstone threshold and verify
  //    in-place `RehashPatchOwners` reclaims tombstones cleanly without drift.
  {
    constexpr size_t kSmcCycles = 9000U;
    constexpr uint64_t kSmcPage = kDramBase + 0x30000ULL;
    const TbKey smc_key{kSmcPage, PrivMode::MACHINE, 0U};

    // Synthetic distinct 4-byte-aligned addresses for each cycle so every
    // insert probes a fresh `patch_addr` and every invalidate leaves a tombstone.
    std::vector<uint32_t> fake_slots(kSmcCycles * 2U, 0U);

    h.tb_cache.SetActivePriv(PrivMode::MACHINE);
    for (size_t i = 0; i < kSmcCycles; ++i) {
      CompiledTb synth{};
      synth.entry = &fake_slots[i * 2U];
      synth.code_size = 8U;
      synth.start_pc = kSmcPage;
      synth.exit_patch_addrs[0] = &fake_slots[i * 2U + 1U];

      CachedTb* const stored = h.tb_cache.Insert(smc_key, kSmcPage, synth);
      ASSERT_NE(stored, nullptr);
      ASSERT_EQ(h.tb_cache.LookupPatchOwner(synth.exit_patch_addrs[0]).first, stored);
      ASSERT_EQ(h.tb_cache.InvalidatePhysPage(kSmcPage), 1U);
    }

    EXPECT_EQ(h.tb_cache.TbCount(), 0U);
    EXPECT_EQ(h.tb_cache.PatchOwnerCount(), 0U);
    EXPECT_EQ(h.tb_cache.LookupPatchOwner(&fake_slots.back()).first, nullptr);
  }
}

#endif  // defined(PRISM_HOST_ARM64) || defined(PRISM_HOST_X86_64)

TEST(ChainingTest, VariableLengthFiveByteUnalignedChainingAndUnchaining) {
  // Mock backend simulating an x86_64 backend emitting 5-byte `jmp rel32`
  // (`0xE9 <rel32>`) patch slots at arbitrary 1-byte-aligned offsets inside
  // `CodeCache`, proving `TbCache` has zero 4-byte ARM64 patching assumptions.
  class MockX86PatchBackend final : public prism::JitBackend {
   public:
    prism::HostArch Arch() const noexcept override { return prism::HostArch::X86_64; }

    prism::Result<CompiledTb> Compile(const IrBlock& block, CodeCache& cache) override {
      // 1-byte leading `0x90` (NOP) forces the 5-byte `jmp rel32` patch slot to
      // start at an UNALIGNED `entry + 1` address!
      const std::array<uint8_t, 8> stub_code{0x90, 0xE9, 0x11, 0x22, 0x33, 0x44, 0xC3, 0x90};
      uint8_t* const entry = cache.Emit(stub_code.data(), stub_code.size(), 16);
      CompiledTb tb{};
      tb.entry = entry;
      tb.code_size = stub_code.size();
      tb.start_pc = block.start_pc;
      tb.guest_insns = 1U;
      tb.exit_patch_addrs[0] = entry + 1;  // Deliberately unaligned (`% 4 == 1`).
      return tb;
    }

    prism::Status PatchDirectJump(CodeCache& cache, void* patch_addr, void* target_entry,
                                  prism::PatchBackup* out_backup = nullptr) override {
      if (out_backup != nullptr && out_backup->Empty()) {
        const prism::Status read_st = cache.ReadBytes(patch_addr, out_backup->bytes.data(), 5U);
        if (!read_st.IsOk()) {
          return read_st;
        }
        out_backup->size = 5U;
      }

      const int64_t rel =
          reinterpret_cast<intptr_t>(target_entry) - (reinterpret_cast<intptr_t>(patch_addr) + 5);
      const uint32_t rel32 = static_cast<uint32_t>(static_cast<int32_t>(rel));
      std::array<uint8_t, 5> jmp_bytes{};
      jmp_bytes[0] = 0xE9U;
      std::memcpy(jmp_bytes.data() + 1, &rel32, sizeof(rel32));
      return cache.PatchBytes(patch_addr, jmp_bytes.data(), jmp_bytes.size());
    }
  };

  auto cache_res = CodeCache::Create(64 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  CodeCache cache = std::move(cache_res).Value();
  MockX86PatchBackend x86_backend;
  TbCache tb_cache(cache, x86_backend);

  IrBlock b1{};
  b1.start_pc = kDramBase;
  IrBlock b2{};
  b2.start_pc = kDramBase + 0x1000ULL;  // Cross-page target -> unchained on `FlushVaddrCache`.
  IrBlock b3{};
  b3.start_pc = kDramBase + 0x2000ULL;

  const auto c1_res = x86_backend.Compile(b1, cache);
  const auto c2_res = x86_backend.Compile(b2, cache);
  const auto c3_res = x86_backend.Compile(b3, cache);
  ASSERT_TRUE(c1_res.IsOk() && c2_res.IsOk() && c3_res.IsOk());

  CachedTb* const tb1 =
      tb_cache.Insert(TbKey{kDramBase, PrivMode::MACHINE, 0U}, b1.start_pc, c1_res.Value());
  CachedTb* const tb2 = tb_cache.Insert(TbKey{kDramBase + 0x1000ULL, PrivMode::MACHINE, 0U},
                                        b2.start_pc, c2_res.Value());
  CachedTb* const tb3 = tb_cache.Insert(TbKey{kDramBase + 0x2000ULL, PrivMode::MACHINE, 0U},
                                        b3.start_pc, c3_res.Value());
  ASSERT_NE(tb1, nullptr);
  ASSERT_NE(tb2, nullptr);
  ASSERT_NE(tb3, nullptr);

  const std::array<uint8_t, 5> orig_bytes{0xE9, 0x11, 0x22, 0x33, 0x44};
  std::array<uint8_t, 5> cur_bytes{};

  // Chain `tb1 -> tb2`, then re-chain `tb1 -> tb3` (original 5-byte backup must
  // be preserved across re-chaining, not overwritten with the `tb2` jump!).
  ASSERT_TRUE(tb_cache.Chain(*tb1, 0U, *tb2).IsOk());
  ASSERT_TRUE(cache.ReadBytes(tb1->code.exit_patch_addrs[0], cur_bytes.data(), 5U).IsOk());
  EXPECT_NE(cur_bytes, orig_bytes);

  ASSERT_TRUE(tb_cache.Chain(*tb1, 0U, *tb3).IsOk());
  ASSERT_TRUE(cache.ReadBytes(tb1->code.exit_patch_addrs[0], cur_bytes.data(), 5U).IsOk());
  EXPECT_NE(cur_bytes, orig_bytes);

  // `FlushVaddrCache` unchains cross-page `tb1 -> tb3` via `UnpatchDirectJump`,
  // restoring the EXACT original 5 unaligned bytes!
  tb_cache.FlushVaddrCache();
  ASSERT_TRUE(cache.ReadBytes(tb1->code.exit_patch_addrs[0], cur_bytes.data(), 5U).IsOk());
  EXPECT_EQ(cur_bytes, orig_bytes);

  // Re-chain `tb1 -> tb2` and verify `InvalidatePhysPage(tb2)` also restores all 5 bytes.
  ASSERT_TRUE(tb_cache.Chain(*tb1, 0U, *tb2).IsOk());
  EXPECT_EQ(tb_cache.InvalidatePhysPage(kDramBase + 0x1000ULL), 1U);
  ASSERT_TRUE(cache.ReadBytes(tb1->code.exit_patch_addrs[0], cur_bytes.data(), 5U).IsOk());
  EXPECT_EQ(cur_bytes, orig_bytes);
}

TEST(ChainingTest, PatchU32AtomicAndCompileToBufferMaterialize) {
  auto cache_res = CodeCache::Create(64ULL * 1024ULL);
  ASSERT_TRUE(cache_res.IsOk());
  CodeCache cache = std::move(cache_res).Value();

  // 1. `PatchU32Atomic` rejects unaligned/out-of-range pointers and atomically
  //    updates aligned 32-bit words inside the active emitted span.
  const std::array<uint32_t, 4> init_words{0x11111111U, 0x22222222U, 0x33333333U, 0x44444444U};
  uint8_t* const base =
      cache.Emit(reinterpret_cast<const uint8_t*>(init_words.data()), sizeof(init_words), 16U);
  ASSERT_NE(base, nullptr);

  EXPECT_FALSE(cache.PatchU32Atomic(base + 1U, 0xDEADBEEFU).IsOk());
  EXPECT_FALSE(cache.PatchU32Atomic(base + sizeof(init_words), 0xDEADBEEFU).IsOk());
  ASSERT_TRUE(cache.PatchU32Atomic(base + 4U, 0xCAFEBABEU).IsOk());

  uint32_t read_back = 0U;
  ASSERT_TRUE(cache.ReadBytes(base + 4U, &read_back, sizeof(read_back)).IsOk());
  EXPECT_EQ(read_back, 0xCAFEBABEU);

  // 2. Host backend `CompileToBuffer` + `Materialize` produces executable TBs
  //    with aligned atomic direct-jump patch slots and clean round-trip unpatching.
  if (!prism::HostHasJitBackend()) {
    return;
  }

  auto tramp_res = prism::GetSharedHostTrampoline();
  ASSERT_TRUE(tramp_res.IsOk());
  const RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  auto backend_res = prism::CreateHostJitBackend(*tramp_res.Value(), helpers);
  ASSERT_TRUE(backend_res.IsOk());
  JitBackend& backend = *backend_res.Value();

  prism::IrBuilder builder(kDramBase);
  builder.SetCurrentGuestPc(kDramBase, 0U);
  builder.EmitExitDirect(0U, kDramBase + 4ULL, 1U);
  builder.SetGuestInsnCount(1U);
  const IrBlock b1 = builder.TakeBlock();

  auto prep_res = backend.CompileToBuffer(b1);
  ASSERT_TRUE(prep_res.IsOk()) << prep_res.GetStatus().Message();
  const prism::PreparedTb& prep = prep_res.Value();
  EXPECT_FALSE(prep.bytes.empty());
  EXPECT_TRUE(prep.exit_slot_used[0]);

  const CompiledTb tb1 = JitBackend::Materialize(prep, cache);
  ASSERT_NE(tb1.entry, nullptr);
  ASSERT_NE(tb1.exit_patch_addrs[0], nullptr);

  if (backend.Arch() == prism::HostArch::ARM64) {
    EXPECT_EQ(reinterpret_cast<uintptr_t>(tb1.exit_patch_addrs[0]) % 4U, 0U);
  } else if (backend.Arch() == prism::HostArch::X86_64) {
    // `patch_addr + 1` (`disp32` operand of `0xE9 rel32`) must be 4-byte aligned.
    EXPECT_EQ((reinterpret_cast<uintptr_t>(tb1.exit_patch_addrs[0]) + 1U) % 4U, 0U);
  }

  prism::PatchBackup backup{};
  ASSERT_TRUE(backend.PatchDirectJump(cache, tb1.exit_patch_addrs[0], tb1.entry, &backup).IsOk());
  EXPECT_FALSE(backup.Empty());
  ASSERT_TRUE(backend.UnpatchDirectJump(cache, tb1.exit_patch_addrs[0], backup).IsOk());
}

TEST(PhysTbIndexTest, InsertIdempotencyAndCowStraddleIsolation) {
  class MockPatchBackend final : public prism::JitBackend {
   public:
    prism::HostArch Arch() const noexcept override { return prism::HostArch::ARM64; }

    prism::Status PatchDirectJump(CodeCache& cache, void* patch_addr, void* target_entry,
                                  prism::PatchBackup* out_backup = nullptr) override {
      if (out_backup != nullptr && out_backup->Empty()) {
        const prism::Status read_st = cache.ReadBytes(patch_addr, out_backup->bytes.data(), 4U);
        if (!read_st.IsOk()) {
          return read_st;
        }
        out_backup->size = 4U;
      }

      const uint32_t tag =
          static_cast<uint32_t>(reinterpret_cast<uintptr_t>(target_entry) & 0xFFFF'FFFFULL) ^
          0xA5A5'5A5AU;
      return cache.PatchBytes(patch_addr, &tag, sizeof(tag));
    }
  };

  auto cache_res = CodeCache::Create(64ULL * 1024ULL);
  ASSERT_TRUE(cache_res.IsOk());
  CodeCache cache = std::move(cache_res).Value();
  MockPatchBackend backend;
  prism::PhysTbIndex index;

  constexpr uint64_t kP0 = kDramBase + 0x10000ULL;
  constexpr uint64_t kP1 = kDramBase + 0x11000ULL;
  constexpr uint64_t kP2 = kDramBase + 0x12000ULL;

  // Reject null entry cleanly.
  CompiledTb null_tb{};
  EXPECT_EQ(index.Insert(TbKey{kP0, PrivMode::MACHINE, 0U}, null_tb), nullptr);
  EXPECT_EQ(index.LiveTbCount(), 0U);
  EXPECT_EQ(index.PatchOwnerCount(), 0U);

  // Emit two distinct synthetic TBs in `CodeCache`.
  const std::array<uint32_t, 4> orig_words{0x1111'1111U, 0x2222'2222U, 0x3333'3333U, 0x4444'4444U};
  uint8_t* const code1 =
      cache.Emit(reinterpret_cast<const uint8_t*>(orig_words.data()), sizeof(orig_words), 16U);
  uint8_t* const code2 =
      cache.Emit(reinterpret_cast<const uint8_t*>(orig_words.data()), sizeof(orig_words), 16U);
  ASSERT_NE(code1, nullptr);
  ASSERT_NE(code2, nullptr);

  CompiledTb tb1{};
  tb1.entry = code1;
  tb1.code_size = sizeof(orig_words);
  tb1.start_pc = 0x10FFEULL;
  tb1.exit_patch_addrs[0] = code1 + 4U;

  CompiledTb tb2{};
  tb2.entry = code2;
  tb2.code_size = sizeof(orig_words);
  tb2.start_pc = 0x20FFEULL;
  tb2.exit_patch_addrs[0] = code2 + 4U;
  tb2.exit_patch_addrs[1] = code2 + 8U;

  // Two `0x...FFE` straddles share `phys_page0 = kP0` with distinct second physical
  // pages (`kP1` vs `kP2`), simulating COW or separate address spaces. Pass an
  // unaligned `kP1 + 0x345` to verify `NormalizeTbKey` canonicalization.
  const TbKey key1_unaligned{kP0 + 0xFFEULL, PrivMode::USER, 3U, kP1 + 0x345ULL};
  const TbKey key1_norm{kP0 + 0xFFEULL, PrivMode::USER, 3U, kP1};
  const TbKey key2{kP0 + 0xFFEULL, PrivMode::USER, 3U, kP2};

  CachedTb* const s1 = index.Insert(key1_unaligned, tb1);
  ASSERT_NE(s1, nullptr);
  EXPECT_EQ(s1->phys_page0, kP0);
  EXPECT_EQ(s1->phys_page1, kP1);
  EXPECT_EQ(index.LiveTbCount(), 1U);
  EXPECT_EQ(index.PatchOwnerCount(), 1U);
  EXPECT_EQ(index.TrackedPageCount(), 2U);

  // Re-inserting exact same `(key, entry)` must be idempotent.
  EXPECT_EQ(index.Insert(key1_norm, tb1), s1);
  EXPECT_EQ(index.LiveTbCount(), 1U);
  EXPECT_EQ(index.PatchOwnerCount(), 1U);
  EXPECT_EQ(index.TrackedPageCount(), 2U);

  // Insert second COW straddle with distinct `phys_page1 = kP2`; both coexist cleanly.
  CachedTb* const s2 = index.Insert(key2, tb2);
  ASSERT_NE(s2, nullptr);
  ASSERT_NE(s2, s1);
  EXPECT_EQ(s2->phys_page0, kP0);
  EXPECT_EQ(s2->phys_page1, kP2);
  EXPECT_EQ(index.LiveTbCount(), 2U);
  EXPECT_EQ(index.PatchOwnerCount(), 3U);
  EXPECT_EQ(index.TrackedPageCount(), 3U);
  EXPECT_EQ(index.LookupPhys(key1_norm), s1);
  EXPECT_EQ(index.LookupPhys(key2), s2);
  EXPECT_EQ(index.LookupPatchOwner(code1 + 4U).first, s1);
  EXPECT_EQ(index.LookupPatchOwner(code2 + 4U).first, s2);
  EXPECT_EQ(index.LookupPatchOwner(code2 + 8U).first, s2);
  EXPECT_EQ(index.LookupPatchOwner(code2 + 8U).second, 1U);

  // `NormalizeTbKey` collapses redundant `phys_page1 == phys_page0` to `kInvalidPhysPage`.
  const TbKey redundant_same_page{kP0 + 0x10ULL, PrivMode::MACHINE, 0U, kP0 + 0x20ULL};
  EXPECT_EQ(prism::NormalizeTbKey(redundant_same_page).phys_page1, prism::kInvalidPhysPage);

  // Evicting `kP2` invalidates ONLY `s2`, leaves `s1` intact on `(kP0, kP1)`, and
  // reports only `kP2` as emptied (since `kP0` still hosts `s1`).
  std::vector<uint64_t> emptied;
  EXPECT_EQ(index.InvalidatePhysPage(kP2 + 0x88ULL, backend, cache, &emptied), 1U);
  ASSERT_EQ(emptied.size(), 1U);
  EXPECT_EQ(emptied[0], kP2);
  EXPECT_TRUE(s2->IsInvalidated());
  EXPECT_FALSE(s1->IsInvalidated());
  EXPECT_EQ(index.LiveTbCount(), 1U);
  EXPECT_EQ(index.PatchOwnerCount(), 1U);
  EXPECT_EQ(index.TrackedPageCount(), 2U);
  EXPECT_EQ(index.LookupPhys(key2), nullptr);
  EXPECT_EQ(index.LookupPhys(key1_norm), s1);
  EXPECT_EQ(index.LookupPatchOwner(code2 + 4U).first, nullptr);
  EXPECT_EQ(index.LookupPatchOwner(code2 + 8U).first, nullptr);
  EXPECT_EQ(index.LookupPatchOwner(code1 + 4U).first, s1);

  // Evicting `kP1` invalidates `s1` and empties BOTH `kP1` (primary) and `kP0` (sibling).
  emptied.clear();
  EXPECT_EQ(index.InvalidatePhysPage(kP1 + 0x44ULL, backend, cache, &emptied), 1U);
  ASSERT_EQ(emptied.size(), 2U);
  EXPECT_EQ(emptied[0], kP1);
  EXPECT_EQ(emptied[1], kP0);
  EXPECT_TRUE(s1->IsInvalidated());
  EXPECT_EQ(index.LiveTbCount(), 0U);
  EXPECT_EQ(index.PatchOwnerCount(), 0U);
  EXPECT_EQ(index.TrackedPageCount(), 0U);
  EXPECT_EQ(index.LookupPhys(key1_norm), nullptr);
  EXPECT_EQ(index.LookupPatchOwner(code1 + 4U).first, nullptr);

  // Verify `LocalVaddrCache::ClearEntries()` wipes vaddr + JumpCache without
  // incrementing `VaddrFlushCount()`, whereas `FlushAll()` increments it.
  prism::LocalVaddrCache local_vaddr;
  local_vaddr.SetActivePriv(PrivMode::USER);
  CachedTb* const s3 = index.Insert(TbKey{kP0, PrivMode::USER, 0U}, tb1);
  ASSERT_NE(s3, nullptr);
  local_vaddr.BindVaddr(0x10000ULL, *s3);
  EXPECT_EQ(local_vaddr.LookupVaddr(0x10000ULL), s3);
  EXPECT_EQ(local_vaddr.JumpCacheData()[prism::JumpCacheIndex(0x10000ULL)].tb_entry,
            s3->code.entry);
  EXPECT_EQ(local_vaddr.VaddrFlushCount(), 0U);

  local_vaddr.ClearEntries();
  EXPECT_EQ(local_vaddr.LookupVaddr(0x10000ULL), nullptr);
  EXPECT_EQ(local_vaddr.JumpCacheData()[prism::JumpCacheIndex(0x10000ULL)].vaddr,
            prism::kInvalidJumpVaddr);
  EXPECT_EQ(local_vaddr.VaddrFlushCount(), 0U);

  local_vaddr.BindVaddr(0x10000ULL, *s3);
  local_vaddr.FlushAll();
  EXPECT_EQ(local_vaddr.LookupVaddr(0x10000ULL), nullptr);
  EXPECT_EQ(local_vaddr.VaddrFlushCount(), 1U);
}

TEST(PhysTbIndexTest, VaAliasCoexistenceAndPatchGraphChurn) {
  class MockPatchBackend final : public prism::JitBackend {
   public:
    prism::HostArch Arch() const noexcept override { return prism::HostArch::ARM64; }

    prism::Status PatchDirectJump(CodeCache& cache, void* patch_addr, void* target_entry,
                                  prism::PatchBackup* out_backup = nullptr) override {
      if (out_backup != nullptr && out_backup->Empty()) {
        const prism::Status read_st = cache.ReadBytes(patch_addr, out_backup->bytes.data(), 4U);
        if (!read_st.IsOk()) {
          return read_st;
        }
        out_backup->size = 4U;
      }

      const uint32_t encoded =
          static_cast<uint32_t>((reinterpret_cast<uintptr_t>(target_entry) >> 2) ^ 0x5A5A'A5A5U);
      return cache.PatchBytes(patch_addr, &encoded, sizeof(encoded));
    }
  };

  auto cache_res = CodeCache::Create(2ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(cache_res.IsOk());
  CodeCache cache = std::move(cache_res).Value();
  MockPatchBackend backend;
  prism::PhysTbIndex index;

  const auto emit_tb = [&](uint64_t start_pc, uint32_t magic, bool two_slots) {
    const std::array<uint32_t, 4> words{magic, magic ^ 0x1111'1111U, magic ^ 0x2222'2222U,
                                        magic ^ 0x3333'3333U};
    uint8_t* const entry =
        cache.Emit(reinterpret_cast<const uint8_t*>(words.data()), sizeof(words), 16U);
    CompiledTb tb{};
    tb.entry = entry;
    tb.code_size = sizeof(words);
    tb.start_pc = start_pc;
    tb.guest_insns = 1U;
    tb.exit_patch_addrs[0] = entry + 4U;
    if (two_slots) {
      tb.exit_patch_addrs[1] = entry + 8U;
    }
    return std::pair{tb, words};
  };

  // 1. Two non-`pcrel` TBs sharing an IDENTICAL `TbKey` coexist cleanly in `tbs_`,
  //    `page_tbs_`, and `patch_owner_table_`. Chaining and invalidating `kP0`
  //    reclaims both aliases without leaking patch owners or active edges.
  {
    constexpr uint64_t kP0 = kDramBase + 0x10000ULL;
    constexpr uint64_t kTargetPage = kDramBase + 0x20000ULL;
    const TbKey shared_key{kP0, PrivMode::USER, 0U};

    const auto [tb_a1, words_a1] = emit_tb(0x10000ULL, 0x1000'0001U, /*two_slots=*/false);
    const auto [tb_a2, words_a2] = emit_tb(0x20000ULL, 0x2000'0002U, /*two_slots=*/true);
    const auto [tb_tgt, words_tgt] = emit_tb(0x30000ULL, 0x3000'0003U, /*two_slots=*/false);
    ASSERT_NE(tb_a1.entry, nullptr);
    ASSERT_NE(tb_a2.entry, nullptr);
    ASSERT_NE(tb_tgt.entry, nullptr);

    CachedTb* const a1 = index.Insert(shared_key, tb_a1);
    CachedTb* const a2 = index.Insert(shared_key, tb_a2);
    CachedTb* const tgt = index.Insert(TbKey{kTargetPage, PrivMode::USER, 0U}, tb_tgt);
    ASSERT_NE(a1, nullptr);
    ASSERT_NE(a2, nullptr);
    ASSERT_NE(tgt, nullptr);
    EXPECT_NE(a1, a2);
    EXPECT_EQ(index.LiveTbCount(), 3U);
    EXPECT_EQ(index.PatchOwnerCount(), 4U);
    EXPECT_EQ(index.LookupPhys(shared_key), a2);
    EXPECT_EQ(index.LookupPatchOwner(tb_a1.exit_patch_addrs[0]).first, a1);
    EXPECT_EQ(index.LookupPatchOwner(tb_a2.exit_patch_addrs[0]).first, a2);
    EXPECT_EQ(index.LookupPatchOwner(tb_a2.exit_patch_addrs[1]).first, a2);

    // Cross-page edge is rejected when `allow_cross_page == false`, accepted when `true`.
    bool newly_chained = true;
    ASSERT_TRUE(
        index.Chain(*a1, 0U, *tgt, /*allow_cross_page=*/false, backend, cache, &newly_chained)
            .IsOk());
    EXPECT_FALSE(newly_chained);
    EXPECT_EQ(index.ActivePatchCount(), 0U);

    ASSERT_TRUE(
        index.Chain(*a1, 0U, *tgt, /*allow_cross_page=*/true, backend, cache, &newly_chained)
            .IsOk());
    EXPECT_TRUE(newly_chained);
    ASSERT_TRUE(
        index.Chain(*a2, 0U, *tgt, /*allow_cross_page=*/true, backend, cache, &newly_chained)
            .IsOk());
    EXPECT_TRUE(newly_chained);
    // Re-chaining an already-chained target is a no-op (`newly_chained == false`).
    ASSERT_TRUE(
        index.Chain(*a2, 0U, *tgt, /*allow_cross_page=*/true, backend, cache, &newly_chained)
            .IsOk());
    EXPECT_FALSE(newly_chained);
    EXPECT_EQ(index.ActivePatchCount(), 2U);
    EXPECT_EQ(index.IncomingTargetCount(), 1U);

    // Invalidate `kP0`: both VA aliases are evicted and their outgoing edges restored.
    EXPECT_EQ(index.InvalidatePhysPage(kP0, backend, cache), 2U);
    EXPECT_EQ(index.LiveTbCount(), 1U);
    EXPECT_EQ(index.PatchOwnerCount(), 1U);
    EXPECT_EQ(index.ActivePatchCount(), 0U);
    EXPECT_EQ(index.IncomingTargetCount(), 0U);
    EXPECT_EQ(index.LookupPhys(shared_key), nullptr);

    uint32_t restored_a1 = 0U;
    uint32_t restored_a2 = 0U;
    ASSERT_TRUE(
        cache.ReadBytes(tb_a1.exit_patch_addrs[0], &restored_a1, sizeof(restored_a1)).IsOk());
    ASSERT_TRUE(
        cache.ReadBytes(tb_a2.exit_patch_addrs[0], &restored_a2, sizeof(restored_a2)).IsOk());
    EXPECT_EQ(restored_a1, words_a1[1]);
    EXPECT_EQ(restored_a2, words_a2[1]);
    (void)words_tgt;

    // Clean up target page before churn test.
    EXPECT_EQ(index.InvalidatePhysPage(kTargetPage, backend, cache), 1U);
    EXPECT_EQ(index.LiveTbCount(), 0U);
    EXPECT_EQ(index.PatchOwnerCount(), 0U);
    EXPECT_EQ(index.TrackedPageCount(), 0U);
  }

  // 2. Evicting a newer alias on a distinct secondary page preserves the older alias's
  //    `LiveTbCount()` and `PatchOwnerCount()`.
  {
    constexpr uint64_t kP0 = kDramBase + 0x30000ULL;
    constexpr uint64_t kP1 = kDramBase + 0x31000ULL;
    constexpr uint64_t kP2 = kDramBase + 0x32000ULL;
    const auto [tb_old, words_old] = emit_tb(0x40FFEULL, 0x4000'0001U, /*two_slots=*/false);
    const auto [tb_new, words_new] = emit_tb(0x50FFEULL, 0x5000'0002U, /*two_slots=*/true);
    (void)words_old;
    (void)words_new;

    CachedTb* const older = index.Insert(TbKey{kP0 + 0xFFEULL, PrivMode::USER, 3U, kP1}, tb_old);
    CachedTb* const newer = index.Insert(TbKey{kP0 + 0xFFEULL, PrivMode::USER, 3U, kP2}, tb_new);
    ASSERT_NE(older, nullptr);
    ASSERT_NE(newer, nullptr);
    EXPECT_EQ(index.LiveTbCount(), 2U);
    EXPECT_EQ(index.PatchOwnerCount(), 3U);

    EXPECT_EQ(index.InvalidatePhysPage(kP2, backend, cache), 1U);
    EXPECT_EQ(index.LiveTbCount(), 1U);
    EXPECT_EQ(index.PatchOwnerCount(), 1U);
    EXPECT_EQ(index.LookupPatchOwner(tb_old.exit_patch_addrs[0]).first, older);
    EXPECT_EQ(index.LookupPatchOwner(tb_new.exit_patch_addrs[0]).first, nullptr);
    EXPECT_EQ(index.LookupPatchOwner(tb_new.exit_patch_addrs[1]).first, nullptr);

    EXPECT_EQ(index.InvalidatePhysPage(kP1, backend, cache), 1U);
    EXPECT_EQ(index.LiveTbCount(), 0U);
    EXPECT_EQ(index.PatchOwnerCount(), 0U);
  }

  // 3. Heavy 600-cycle insert / chain / re-target / cross-page-unchain / SMC-invalidate
  //    churn exercising `unordered_dense` growth, swap-and-pop detaches, backup
  //    preservation, and lazy `cross_page_addrs_` pruning cleanly under ASan/UBSan.
  {
    constexpr size_t kChurnCycles = 600U;
    constexpr uint64_t kBasePhys = kDramBase + 0x40000ULL;

    struct PatchExpectation {
      void* addr = nullptr;
      uint32_t orig_word = 0U;
    };
    std::vector<PatchExpectation> patch_checks;
    patch_checks.reserve(kChurnCycles * 6U);

    for (size_t cycle = 0; cycle < kChurnCycles; ++cycle) {
      const uint64_t page_a =
          kBasePhys + static_cast<uint64_t>((cycle * 4U) % 64U) * prism::kPageSize;
      const uint64_t page_b =
          kBasePhys + static_cast<uint64_t>((cycle * 4U + 1U) % 64U) * prism::kPageSize;
      const uint64_t page_c =
          kBasePhys + static_cast<uint64_t>((cycle * 4U + 2U) % 64U) * prism::kPageSize;
      const uint64_t page_d =
          kBasePhys + static_cast<uint64_t>((cycle * 4U + 3U) % 64U) * prism::kPageSize;

      const uint32_t magic = static_cast<uint32_t>(0x7000'0000U + cycle * 16U);
      const auto [c_a0, w_a0] = emit_tb(page_a + 0x00ULL, magic + 1U, /*two_slots=*/true);
      const auto [c_a1, w_a1] = emit_tb(page_a + 0x40ULL, magic + 2U, /*two_slots=*/true);
      const auto [c_b0, w_b0] = emit_tb(page_b + 0x00ULL, magic + 3U, /*two_slots=*/true);
      const auto [c_str, w_str] = emit_tb(page_c + 0xFFEULL, magic + 4U, /*two_slots=*/false);
      ASSERT_NE(c_a0.entry, nullptr);
      ASSERT_NE(c_a1.entry, nullptr);
      ASSERT_NE(c_b0.entry, nullptr);
      ASSERT_NE(c_str.entry, nullptr);

      patch_checks.push_back({c_a0.exit_patch_addrs[0], w_a0[1]});
      patch_checks.push_back({c_a0.exit_patch_addrs[1], w_a0[2]});
      patch_checks.push_back({c_a1.exit_patch_addrs[0], w_a1[1]});
      patch_checks.push_back({c_b0.exit_patch_addrs[0], w_b0[1]});
      patch_checks.push_back({c_str.exit_patch_addrs[0], w_str[1]});

      CachedTb* const a0 = index.Insert(TbKey{page_a + 0x00ULL, PrivMode::MACHINE, 0U}, c_a0);
      CachedTb* const a1 = index.Insert(TbKey{page_a + 0x40ULL, PrivMode::MACHINE, 0U}, c_a1);
      CachedTb* const b0 = index.Insert(TbKey{page_b + 0x00ULL, PrivMode::MACHINE, 0U}, c_b0);
      CachedTb* const str =
          index.Insert(TbKey{page_c + 0xFFEULL, PrivMode::MACHINE, 2U, page_d}, c_str);
      ASSERT_NE(a0, nullptr);
      ASSERT_NE(a1, nullptr);
      ASSERT_NE(b0, nullptr);
      ASSERT_NE(str, nullptr);

      // Same-page chain (`a0[0] -> a1`), cross-page chain (`a0[1] -> b0`),
      // self-loop (`b0[0] -> b0`), and straddle chain (`str[0] -> b0`).
      bool newly = false;
      ASSERT_TRUE(index.Chain(*a0, 0U, *a1, true, backend, cache, &newly).IsOk());
      EXPECT_TRUE(newly);
      ASSERT_TRUE(index.Chain(*a0, 1U, *b0, true, backend, cache, &newly).IsOk());
      EXPECT_TRUE(newly);
      ASSERT_TRUE(index.Chain(*b0, 0U, *b0, true, backend, cache, &newly).IsOk());
      EXPECT_TRUE(newly);
      ASSERT_TRUE(index.Chain(*str, 0U, *b0, true, backend, cache, &newly).IsOk());
      EXPECT_TRUE(newly);

      // Re-target `a0[1]` from cross-page (`b0`) to same-page (`a1`) and back to
      // cross-page (`str`), exercising incoming swap-and-pop + backup preservation.
      ASSERT_TRUE(index.Chain(*a0, 1U, *a1, true, backend, cache, &newly).IsOk());
      EXPECT_TRUE(newly);
      ASSERT_TRUE(index.Chain(*a0, 1U, *str, true, backend, cache, &newly).IsOk());
      EXPECT_TRUE(newly);
      ASSERT_TRUE(index.Chain(*a1, 0U, *b0, true, backend, cache, &newly).IsOk());
      EXPECT_TRUE(newly);

      // Every 5th cycle, unchain cross-page edges while preserving same-page edges.
      if ((cycle % 5U) == 0U) {
        index.UnchainCrossPage(backend, cache);
        uint32_t a0_slot0_word = 0U;
        uint32_t a0_slot1_word = 0U;
        ASSERT_TRUE(cache.ReadBytes(c_a0.exit_patch_addrs[0], &a0_slot0_word, sizeof(a0_slot0_word))
                        .IsOk());
        ASSERT_TRUE(cache.ReadBytes(c_a0.exit_patch_addrs[1], &a0_slot1_word, sizeof(a0_slot1_word))
                        .IsOk());
        EXPECT_NE(a0_slot0_word, w_a0[1]);  // Same-page edge `a0[0] -> a1` preserved!
        EXPECT_EQ(a0_slot1_word, w_a0[2]);  // Cross-page edge `a0[1] -> str` restored!
      }

      // Rotate invalidation order across cycles (target first, source first, sibling first).
      if ((cycle % 3U) == 0U) {
        index.InvalidatePhysPage(page_b, backend, cache);
        index.InvalidatePhysPage(page_d, backend, cache);
        index.InvalidatePhysPage(page_a, backend, cache);
      } else if ((cycle % 3U) == 1U) {
        index.InvalidatePhysPage(page_a, backend, cache);
        index.InvalidatePhysPage(page_c, backend, cache);
        index.InvalidatePhysPage(page_b, backend, cache);
      } else {
        index.InvalidatePhysPage(page_d, backend, cache);
        index.InvalidatePhysPage(page_a, backend, cache);
        index.InvalidatePhysPage(page_b, backend, cache);
      }
    }

    // Drain any remaining pages in the 64-page ring and verify zero residual state.
    for (uint64_t p = 0U; p < 64U; ++p) {
      index.InvalidatePhysPage(kBasePhys + p * prism::kPageSize, backend, cache);
    }

    EXPECT_EQ(index.LiveTbCount(), 0U);
    EXPECT_EQ(index.PatchOwnerCount(), 0U);
    EXPECT_EQ(index.ActivePatchCount(), 0U);
    EXPECT_EQ(index.IncomingTargetCount(), 0U);
    EXPECT_EQ(index.TrackedPageCount(), 0U);

    // Every single patched exit slot across all 600 cycles must be restored to its
    // exact original unpatched word.
    for (const PatchExpectation& check : patch_checks) {
      uint32_t cur_word = 0U;
      ASSERT_TRUE(cache.ReadBytes(check.addr, &cur_word, sizeof(cur_word)).IsOk());
      EXPECT_EQ(cur_word, check.orig_word);
    }
  }
}

}  // namespace
