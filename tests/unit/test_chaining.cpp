// =============================================================================
// tests/unit/test_chaining.cpp — Unit Tests for TbCache, Chaining, JumpCache & SMC
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <functional>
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
#include "jit/arm64/arm64_backend.hpp"
#include "jit/arm64/trampoline.hpp"
#include "jit/code_cache.hpp"
#include "jit/jit_backend.hpp"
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
using prism::Arm64Backend;
using prism::Arm64Trampoline;
using prism::CodeCache;
using prism::CompiledTb;
using prism::CpuState;
using prism::CsrBank;
using prism::ExecStats;
using prism::IrBlock;
using prism::IsaConfig;
using prism::JitExitReason;
using prism::JumpCacheEntry;
using prism::Mmu;
using prism::PrivMode;
using prism::RegIdx;
using prism::RuntimeEnv;
using prism::RuntimeHelperTable;
using prism::SoftTlb;
using prism::TbCache;
using prism::TbKey;
using prism::Translator;

constexpr Addr kDramBase = 0x8000'0000ULL;
constexpr size_t kDramSize = 256ULL * 1024ULL;

constexpr uint64_t kPteV = 1ULL << 0;
constexpr uint64_t kPteR = 1ULL << 1;
constexpr uint64_t kPteX = 1ULL << 3;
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
    return ((funct7 & 0x7FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
           (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) |
           (opcode & 0x7FU);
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
    Arm64Trampoline trampoline = Arm64Trampoline::Create().Value();
    CodeCache code_cache = CodeCache::Create(4ULL * 1024ULL * 1024ULL).Value();
    Arm64Backend backend{trampoline, helpers};
    TbCache tb_cache{code_cache, backend, &stats};
    Mmu mmu{bus, tlb, [this](uint64_t /*paddr*/) {
                tb_cache.FlushAll();
                bus.ClearAllCodePages();
                cpu.exec_budget = 0;
            }};
    uint64_t trampoline_entries = 0;

    JitHarness() {
        env.csrs = &csrs;
        env.mmu = &mmu;
        env.tlb = &tlb;
        env.stats = &stats;
        env.on_flush_vaddr_cache = [this]() { tb_cache.FlushVaddrCache(); };
        env.on_flush_all_tbs = [this]() {
            tb_cache.FlushAll();
            bus.ClearAllCodePages();
        };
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
    CompiledTb* ResolveTb(Addr pc) {
        if (CompiledTb* hit = tb_cache.LookupVaddr(pc)) {
            return hit;
        }

        const auto tr = mmu.Translate(cpu, csrs, pc, AccessType::FETCH);
        const uint64_t phys_pc = tr.ok ? tr.paddr : pc;
        const TbKey key{phys_pc, cpu.priv, static_cast<uint32_t>(csrs.Satp() >> 60)};
        if (CompiledTb* phys_hit = tb_cache.LookupPhys(key)) {
            if (phys_hit->start_pc == pc) {
                tb_cache.BindVaddr(pc, *phys_hit);
                return phys_hit;
            }
        }

        IrBlock block = translator.TranslateBlock(cpu, csrs, mmu, pc);
        if (tr.ok) {
            bus.MarkCodePage(phys_pc);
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
            CompiledTb* tb = ResolveTb(cpu.pc);
            ASSERT_NE(tb, nullptr);

            ++trampoline_entries;
            ASSERT_TRUE(trampoline.Enter(cpu, tb->entry).IsOk());
            if (cpu.trap_pending) {
                break;
            }

            if (cpu.exit_reason == static_cast<uint64_t>(JitExitReason::DIRECT_UNCHAINED) &&
                cpu.exit_slot_addr != 0) {
                CompiledTb* target_tb = ResolveTb(cpu.next_pc);
                ASSERT_NE(target_tb, nullptr);
                for (uint8_t slot = 0; slot < 2; ++slot) {
                    if (tb->exit_patch_addrs[slot] == reinterpret_cast<void*>(cpu.exit_slot_addr)) {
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
    CompiledTb* tb_a = h.tb_cache.LookupVaddr(h.cpu.pc);
    ASSERT_NE(tb_a, nullptr);
    EXPECT_EQ(tb_a->start_pc, kDramBase);

    h.cpu.exec_budget = 2'000ULL;
    const uint64_t entries_before = h.trampoline_entries;
    ASSERT_TRUE(h.trampoline.Enter(h.cpu, tb_a->entry).IsOk());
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
    CompiledTb* callee_tb = h.ResolveTb(h.cpu.pc);
    ASSERT_NE(callee_tb, nullptr);

    h.cpu.exec_budget = 2;  // `callee` executes 2 insns -> budget drops to 0 before exit!
    ASSERT_TRUE(h.trampoline.Enter(h.cpu, callee_tb->entry).IsOk());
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
    CompiledTb* after_fence_tb = h.ResolveTb(kDramBase + 0x204ULL);
    ASSERT_NE(after_fence_tb, nullptr);
    CompiledTb* fence_tb = h.ResolveTb(kDramBase + 0x200ULL);
    ASSERT_NE(fence_tb, nullptr);

    h.cpu.pc = kDramBase + 0x200ULL;
    h.cpu.gpr[15] = 0;
    h.cpu.exec_budget = 100ULL;
    const uint64_t hits_before_fence = h.cpu.indirect_cache_hits;
    ASSERT_TRUE(h.trampoline.Enter(h.cpu, fence_tb->entry).IsOk());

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

    CompiledTb* after_sfence_tb = h.ResolveTb(kDramBase + 0x304ULL);
    ASSERT_NE(after_sfence_tb, nullptr);
    CompiledTb* sfence_tb = h.ResolveTb(kDramBase + 0x300ULL);
    ASSERT_NE(sfence_tb, nullptr);

    h.cpu.pc = kDramBase + 0x300ULL;
    h.cpu.gpr[15] = 0;
    h.cpu.exec_budget = 100ULL;
    ASSERT_TRUE(h.trampoline.Enter(h.cpu, sfence_tb->entry).IsOk());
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
    ASSERT_TRUE(h.trampoline.Enter(h.cpu, callee_tb->entry).IsOk());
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
    ASSERT_TRUE(h.trampoline.Enter(h.cpu, callee_tb->entry).IsOk());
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

    CompiledTb* tb_02 = h.ResolveTb(kDramBase + 2ULL);
    CompiledTb* tb_20 = h.ResolveTb(kDramBase + 0x20ULL);
    CompiledTb* tb_jump = h.ResolveTb(kDramBase + 0x300ULL);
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
    CompiledTb* target_tb = h.ResolveTb(kDramBase + 0x1000ULL);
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
    const prism::RegAllocResult ra = prism::AllocateRegisters(ir, prism::MakeArm64TargetRegInfo());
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
    auto trampoline_res = Arm64Trampoline::Create();
    ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
    Arm64Trampoline trampoline = std::move(trampoline_res).Value();
    auto small_cache_res = CodeCache::Create(4096);
    ASSERT_TRUE(small_cache_res.IsOk()) << small_cache_res.GetStatus().Message();
    CodeCache small_cache = std::move(small_cache_res).Value();
    RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
    Arm64Backend backend(trampoline, helpers);
    ExecStats stats{};
    TbCache tb_cache(small_cache, backend, &stats);

    // Static layout invariants for ARM64 `JumpCache` probe (`ldp` + `lsl #4`).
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

    CompiledTb* inserted = tb_cache.Insert(key, kDramBase, tb);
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

}  // namespace
