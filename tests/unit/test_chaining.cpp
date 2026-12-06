// =============================================================================
// tests/unit/test_chaining.cpp — Unit Tests for TbCache, Chaining, JumpCache & SMC
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "core/stats.hpp"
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

constexpr uint64_t make_pte(uint64_t paddr, uint64_t flags) noexcept {
    return ((paddr >> 12) << 10) | flags;
}

constexpr uint64_t make_sv39_satp(uint64_t root_pt_paddr, uint16_t asid = 0) noexcept {
    return (prism::csr::kSatpModeSv39 << prism::csr::kSatpModeShift) |
           (static_cast<uint64_t>(asid) << 44) | (root_pt_paddr >> 12);
}

constexpr uint32_t encode_r(uint32_t funct7, RegIdx rs2, RegIdx rs1, uint32_t funct3, RegIdx rd,
                            uint32_t opcode) {
    return ((funct7 & 0x7FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
           (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) |
           (opcode & 0x7FU);
}

constexpr uint32_t encode_i(int32_t imm12, RegIdx rs1, uint32_t funct3, RegIdx rd,
                            uint32_t opcode) {
    return ((static_cast<uint32_t>(imm12) & 0xFFFU) << 20) | (uint32_t{rs1 & 0x1FU} << 15) |
           ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t encode_s(int32_t imm12, RegIdx rs2, RegIdx rs1, uint32_t funct3,
                            uint32_t opcode) {
    const uint32_t u = static_cast<uint32_t>(imm12);
    return (((u >> 5) & 0x7FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
           (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | ((u & 0x1FU) << 7) |
           (opcode & 0x7FU);
}

constexpr uint32_t encode_b(int32_t imm13, RegIdx rs2, RegIdx rs1, uint32_t funct3,
                            uint32_t opcode) {
    const uint32_t u = static_cast<uint32_t>(imm13);
    return (((u >> 12) & 1U) << 31) | (((u >> 5) & 0x3FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
           (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | (((u >> 1) & 0xFU) << 8) |
           (((u >> 11) & 1U) << 7) | (opcode & 0x7FU);
}

constexpr uint32_t encode_j(int32_t imm21, RegIdx rd, uint32_t opcode) {
    const uint32_t u = static_cast<uint32_t>(imm21);
    return (((u >> 20) & 1U) << 31) | (((u >> 1) & 0x3FFU) << 21) | (((u >> 11) & 1U) << 20) |
           (((u >> 12) & 0xFFU) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint16_t encode_c_addi(RegIdx rd, int imm6) {
    const uint32_t u = static_cast<uint32_t>(imm6);
    return static_cast<uint16_t>((0b000U << 13) | (((u >> 5) & 1U) << 12) |
                                 ((uint32_t{rd} & 0x1FU) << 7) | ((u & 0x1FU) << 2) | 0b01U);
}

constexpr uint32_t encode_sfence_vma(RegIdx rs1, RegIdx rs2) {
    return encode_r(0x09U, rs2, rs1, 0U, 0, 0x73U);
}

constexpr uint32_t encode_fence_i() {
    return encode_i(0, 0, 1U, 0, 0x0FU);
}

constexpr uint32_t encode_ecall() {
    return 0x00000073U;
}

void push_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
}

void push_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
}

void map_sv39_4k(AddressSpace& bus, uint64_t l2_pt, uint64_t l1_pt, uint64_t l0_pt, uint64_t vaddr,
                 uint64_t paddr, uint64_t leaf_flags) {
    const uint64_t vpn2 = (vaddr >> 30) & 0x1FFULL;
    const uint64_t vpn1 = (vaddr >> 21) & 0x1FFULL;
    const uint64_t vpn0 = (vaddr >> 12) & 0x1FFULL;

    ASSERT_TRUE(bus.write_phys(l2_pt + vpn2 * 8, 8, make_pte(l1_pt, kPteV)));
    ASSERT_TRUE(bus.write_phys(l1_pt + vpn1 * 8, 8, make_pte(l0_pt, kPteV)));
    ASSERT_TRUE(bus.write_phys(l0_pt + vpn0 * 8, 8, make_pte(paddr, leaf_flags)));
}

// Self-contained JIT dispatcher harness built around `TbCache` for unit testing
// direct block chaining, inline `JumpCache`, Sv39 unchaining, and SMC flushes.
struct JitHarness {
    IsaConfig isa = IsaConfig::parse("rv64imac_zicsr_zifencei_zicntr_sstc");
    AddressSpace bus{kDramBase, kDramSize};
    SoftTlb tlb{};
    CsrBank csrs{isa};
    ExecStats stats{};
    RuntimeEnv env{};
    CpuState cpu{};
    RuntimeHelperTable helpers = prism::make_default_runtime_helpers();
    Translator translator{isa, helpers};
    Arm64Trampoline trampoline{};
    CodeCache code_cache{4ULL * 1024ULL * 1024ULL};
    Arm64Backend backend{trampoline, helpers};
    TbCache tb_cache{code_cache, backend, &stats};
    Mmu mmu{bus, tlb, [this](uint64_t /*paddr*/) {
                tb_cache.flush_all();
                bus.clear_all_code_pages();
                cpu.exec_budget = 0;
            }};
    uint64_t trampoline_entries = 0;

    JitHarness() {
        env.csrs = &csrs;
        env.mmu = &mmu;
        env.tlb = &tlb;
        env.stats = &stats;
        env.on_flush_vaddr_cache = [this]() { tb_cache.flush_vaddr_cache(); };
        env.on_flush_all_tbs = [this]() {
            tb_cache.flush_all();
            bus.clear_all_code_pages();
        };
        cpu.machine_ptr = &env;
        cpu.tlb_ptr = tlb.data();
        cpu.jump_cache_ptr = tb_cache.jump_cache_data();
        cpu.priv = PrivMode::Machine;
    }

    void write_bytes(Addr paddr, const std::vector<uint8_t>& bytes) {
        uint8_t* dst = bus.dram_host_ptr(paddr, bytes.size());
        ASSERT_NE(dst, nullptr);
        std::memcpy(dst, bytes.data(), bytes.size());
    }

    // Resolves (or translates, compiles, and caches) a TB for `pc` under the
    // current architectural context, marking its physical page for SMC tracking.
    CompiledTb* resolve_tb(Addr pc) {
        if (CompiledTb* hit = tb_cache.lookup_vaddr(pc)) {
            return hit;
        }

        const auto tr = mmu.translate(cpu, csrs, pc, AccessType::Fetch);
        const uint64_t phys_pc = tr.ok ? tr.paddr : pc;
        const TbKey key{phys_pc, cpu.priv, static_cast<uint32_t>(csrs.satp() >> 60)};
        if (CompiledTb* phys_hit = tb_cache.lookup_phys(key)) {
            if (phys_hit->start_pc == pc) {
                tb_cache.bind_vaddr(pc, *phys_hit);
                return phys_hit;
            }
        }

        IrBlock block = translator.translate_block(cpu, csrs, mmu, pc);
        if (tr.ok) {
            bus.mark_code_page(phys_pc);
            tlb.invalidate_all_write_tags();
        }

        CompiledTb compiled = backend.compile(block, code_cache);
        if (compiled.entry == nullptr) {
            tb_cache.flush_all();
            bus.clear_all_code_pages();
            if (tr.ok) {
                bus.mark_code_page(phys_pc);
            }
            compiled = backend.compile(block, code_cache);
            EXPECT_NE(compiled.entry, nullptr);
        }
        ++stats.tbs_compiled;
        return tb_cache.insert(key, pc, compiled);
    }

    // Runs a single JIT slice up to `budget` instructions, resolving & chaining
    // unchained exits until budget expires, a trap occurs, or `max_hops` exits.
    void run_slice(uint64_t budget, uint32_t max_hops = 64) {
        cpu.exec_budget = budget;
        for (uint32_t hop = 0; hop < max_hops && !cpu.trap_pending; ++hop) {
            CompiledTb* tb = resolve_tb(cpu.pc);
            ASSERT_NE(tb, nullptr);

            ++trampoline_entries;
            trampoline.enter(cpu, tb->entry);
            if (cpu.trap_pending) {
                break;
            }

            if (cpu.exit_reason == static_cast<uint64_t>(JitExitReason::DirectUnchained) &&
                cpu.exit_slot_addr != 0) {
                CompiledTb* target_tb = resolve_tb(cpu.next_pc);
                ASSERT_NE(target_tb, nullptr);
                for (uint8_t slot = 0; slot < 2; ++slot) {
                    if (tb->exit_patch_addrs[slot] == reinterpret_cast<void*>(cpu.exit_slot_addr)) {
                        tb_cache.chain(*tb, slot, *target_tb);
                        break;
                    }
                }
                if (cpu.exec_budget == 0) {
                    break;
                }
                continue;
            }

            if (cpu.exit_reason == static_cast<uint64_t>(JitExitReason::IndirectMiss) &&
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
    push_u32(prog_a, encode_i(1, 10, 0U, 10, 0x13U));
    push_u32(prog_a, encode_i(-1, 11, 0U, 11, 0x13U));
    push_u32(prog_a, encode_b(0xF8, 0, 11, 1U, 0x63U));
    push_u32(prog_a, encode_ecall());
    h.write_bytes(kDramBase, prog_a);

    // TB_B (0x8000_0100, 2 insns):
    //   +0: addi x12, x12, 2
    //   +4: jal  x0, -0x104       -> TB_A (0x8000_0000)
    std::vector<uint8_t> prog_b;
    push_u32(prog_b, encode_i(2, 12, 0U, 12, 0x13U));
    push_u32(prog_b, encode_j(-0x104, 0, 0x6FU));
    h.write_bytes(kDramBase + 0x100ULL, prog_b);

    h.cpu.pc = kDramBase;
    h.cpu.gpr[10] = 0;
    h.cpu.gpr[11] = 10'000;
    h.cpu.gpr[12] = 0;

    // Warm up and chain both directions (`TB_A -> TB_B` and `TB_B -> TB_A`) via
    // a small initial slice covering the first 2 iterations (10 instructions).
    h.run_slice(/*budget=*/10);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BudgetExpired));
    EXPECT_EQ(h.cpu.gpr[10], 2ULL);
    EXPECT_EQ(h.cpu.gpr[12], 4ULL);
    EXPECT_EQ(h.cpu.gpr[11], 9'998ULL);
    EXPECT_EQ(h.cpu.instret, 10ULL);
    EXPECT_EQ(h.tb_cache.chain_count(), 2ULL);

    // Review Focus #5: Run ONE single `trampoline.enter` with budget = 2,000!
    // Because `TB_A <-> TB_B` is directly chained, all 400 loop iterations
    // (`400 * 5 = 2,000` instructions) execute natively inside JIT with ZERO
    // intermediate C++ returns, stopping cleanly when `exec_budget` hits 0.
    CompiledTb* tb_a = h.tb_cache.lookup_vaddr(h.cpu.pc);
    ASSERT_NE(tb_a, nullptr);
    EXPECT_EQ(tb_a->start_pc, kDramBase);

    h.cpu.exec_budget = 2'000ULL;
    const uint64_t entries_before = h.trampoline_entries;
    h.trampoline.enter(h.cpu, tb_a->entry);
    ++h.trampoline_entries;

    EXPECT_EQ(h.trampoline_entries - entries_before, 1U);
    EXPECT_EQ(h.cpu.exec_budget, 0ULL);
    EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BudgetExpired));
    EXPECT_EQ(h.cpu.pc, kDramBase);
    EXPECT_EQ(h.cpu.instret, 2'010ULL);
    EXPECT_EQ(h.cpu.gpr[10], 402ULL);
    EXPECT_EQ(h.cpu.gpr[12], 804ULL);
    EXPECT_EQ(h.cpu.gpr[11], 9'598ULL);

    // Finish the remaining 9,598 iterations (`47,990` guest instructions) in
    // 4,096-insn slices until `ecall` fires at `x11 == 0`.
    for (uint32_t slices = 0; slices < 32 && !h.cpu.trap_pending; ++slices) {
        h.run_slice(/*budget=*/4096);
    }

    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pending_trap.code,
              static_cast<uint64_t>(prism::ExceptionCode::EnvironmentCallFromM));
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
    push_u32(caller, encode_i(-1, 11, 0U, 11, 0x13U));
    push_u32(caller, encode_b(12, 0, 11, 0U, 0x63U));
    push_u32(caller, encode_j(0xF8, 1, 0x6FU));
    push_u32(caller, encode_j(-12, 0, 0x6FU));
    push_u32(caller, encode_ecall());
    h.write_bytes(kDramBase, caller);

    std::vector<uint8_t> callee;
    push_u32(callee, encode_i(7, 10, 0U, 10, 0x13U));
    push_u32(callee, encode_i(0, 1, 0U, 0, 0x67U));
    h.write_bytes(kDramBase + 0x100ULL, callee);

    h.cpu.pc = kDramBase;
    h.cpu.gpr[10] = 0;
    h.cpu.gpr[11] = 501;  // 500 calls/returns, 501st branches to ecall.

    for (uint32_t slices = 0; slices < 32 && !h.cpu.trap_pending; ++slices) {
        h.run_slice(/*budget=*/1000);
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
    CompiledTb* callee_tb = h.resolve_tb(h.cpu.pc);
    ASSERT_NE(callee_tb, nullptr);

    h.cpu.exec_budget = 2;  // `callee` executes 2 insns -> budget drops to 0 before exit!
    h.trampoline.enter(h.cpu, callee_tb->entry);
    EXPECT_EQ(h.cpu.exec_budget, 0ULL);
    EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BudgetExpired));
    EXPECT_EQ(h.cpu.pc, kDramBase + 0x0CULL);
    EXPECT_EQ(h.cpu.indirect_cache_hits, hits_before);

    // 3. Serializing `fence.i` sets `exec_budget = 0` inside helper and emits `ExitIndirect`:
    //    even if `next_pc` is warm in `JumpCache`, it MUST exit to C++ without jumping!
    std::vector<uint8_t> fence_prog;
    push_u32(fence_prog, encode_fence_i());
    push_u32(fence_prog, encode_i(123, 0, 0U, 15, 0x13U));
    push_u32(fence_prog, encode_ecall());
    h.write_bytes(kDramBase + 0x200ULL, fence_prog);

    // Warm `0x8000_0204` in `JumpCache` before running `fence.i` at `0x8000_0200`.
    CompiledTb* after_fence_tb = h.resolve_tb(kDramBase + 0x204ULL);
    ASSERT_NE(after_fence_tb, nullptr);
    CompiledTb* fence_tb = h.resolve_tb(kDramBase + 0x200ULL);
    ASSERT_NE(fence_tb, nullptr);

    h.cpu.pc = kDramBase + 0x200ULL;
    h.cpu.gpr[15] = 0;
    h.cpu.exec_budget = 100ULL;
    const uint64_t hits_before_fence = h.cpu.indirect_cache_hits;
    h.trampoline.enter(h.cpu, fence_tb->entry);

    EXPECT_EQ(h.cpu.exec_budget, 0ULL);
    EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BudgetExpired));
    EXPECT_EQ(h.cpu.pc, kDramBase + 0x204ULL);
    EXPECT_EQ(h.cpu.gpr[15], 0ULL);  // Did NOT bypass C++ dispatcher via JumpCache!
    EXPECT_EQ(h.cpu.indirect_cache_hits, hits_before_fence);

    // 4. Serializing `sfence.vma` also clears `JumpCache` and sets `exec_budget = 0`:
    //    even if `next_pc` was warm before `sfence.vma`, execution MUST return to C++.
    std::vector<uint8_t> sfence_prog;
    push_u32(sfence_prog, encode_sfence_vma(0, 0));
    push_u32(sfence_prog, encode_i(77, 0, 0U, 15, 0x13U));
    push_u32(sfence_prog, encode_ecall());
    h.write_bytes(kDramBase + 0x300ULL, sfence_prog);

    CompiledTb* after_sfence_tb = h.resolve_tb(kDramBase + 0x304ULL);
    ASSERT_NE(after_sfence_tb, nullptr);
    CompiledTb* sfence_tb = h.resolve_tb(kDramBase + 0x300ULL);
    ASSERT_NE(sfence_tb, nullptr);

    h.cpu.pc = kDramBase + 0x300ULL;
    h.cpu.gpr[15] = 0;
    h.cpu.exec_budget = 100ULL;
    h.trampoline.enter(h.cpu, sfence_tb->entry);
    EXPECT_EQ(h.cpu.exec_budget, 0ULL);
    EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BudgetExpired));
    EXPECT_EQ(h.cpu.pc, kDramBase + 0x304ULL);
    EXPECT_EQ(h.cpu.gpr[15], 0ULL);
    EXPECT_EQ(h.cpu.indirect_cache_hits, hits_before_fence);

    // 5. Null `jump_cache_ptr` falls back cleanly with `IndirectMiss`.
    //    Re-resolve `callee_tb` first because `fence.i` above flushed `TbCache`.
    callee_tb = h.resolve_tb(kDramBase + 0x100ULL);
    ASSERT_NE(callee_tb, nullptr);
    h.cpu.jump_cache_ptr = nullptr;
    h.cpu.pc = kDramBase + 0x100ULL;
    h.cpu.gpr[1] = kDramBase + 0x0CULL;
    h.cpu.exec_budget = 50ULL;
    h.trampoline.enter(h.cpu, callee_tb->entry);
    EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::IndirectMiss));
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
    h.trampoline.enter(h.cpu, callee_tb->entry);
    EXPECT_EQ(h.cpu.exec_budget, 0ULL);
    EXPECT_EQ(h.cpu.exit_reason, static_cast<uint64_t>(JitExitReason::BudgetExpired));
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
    push_u16(stub_02, encode_c_addi(10, 3));
    push_u16(stub_02, encode_c_addi(10, 0));
    h.write_bytes(kDramBase + 2ULL, stub_02);
    h.write_bytes(kDramBase + 6ULL, {0x73, 0x00, 0x00, 0x00});  // ecall at +6

    // +0x20: addi x10, x10, 5; ecall
    std::vector<uint8_t> stub_20;
    push_u32(stub_20, encode_i(5, 10, 0U, 10, 0x13U));
    push_u32(stub_20, encode_ecall());
    h.write_bytes(kDramBase + 0x20ULL, stub_20);

    // +0x1002: c.addi x10, 11; ecall (collides in JumpCache with 0x8000_0002!)
    std::vector<uint8_t> stub_1002;
    push_u16(stub_1002, encode_c_addi(10, 11));
    push_u32(stub_1002, encode_ecall());
    h.write_bytes(kDramBase + 0x1002ULL, stub_1002);

    // Dispatcher TB at +0x300: `jalr x0, x1, 0`
    std::vector<uint8_t> jump_tb_code;
    push_u32(jump_tb_code, encode_i(0, 1, 0U, 0, 0x67U));
    h.write_bytes(kDramBase + 0x300ULL, jump_tb_code);

    CompiledTb* tb_02 = h.resolve_tb(kDramBase + 2ULL);
    CompiledTb* tb_20 = h.resolve_tb(kDramBase + 0x20ULL);
    CompiledTb* tb_jump = h.resolve_tb(kDramBase + 0x300ULL);
    ASSERT_NE(tb_02, nullptr);
    ASSERT_NE(tb_20, nullptr);
    ASSERT_NE(tb_jump, nullptr);

    // Both `0x8000_0002` and `0x8000_0020` hit `JumpCache` cleanly.
    h.cpu.pc = kDramBase + 0x300ULL;
    h.cpu.gpr[1] = kDramBase + 2ULL;
    h.cpu.gpr[10] = 0;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 3ULL);
    EXPECT_EQ(h.cpu.indirect_cache_hits, 1ULL);

    h.cpu.trap_pending = false;
    h.cpu.pc = kDramBase + 0x300ULL;
    h.cpu.gpr[1] = kDramBase + 0x20ULL;
    h.cpu.gpr[10] = 0;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 5ULL);
    EXPECT_EQ(h.cpu.indirect_cache_hits, 2ULL);

    // Now jump to colliding `0x8000_1002` (not yet in JumpCache, same slot as `0x8000_0002`!):
    // tag comparison MUST reject `0x8000_0002`, miss to C++, compile `0x8000_1002`, and execute it!
    h.cpu.trap_pending = false;
    h.cpu.pc = kDramBase + 0x300ULL;
    h.cpu.gpr[1] = kDramBase + 0x1002ULL;
    h.cpu.gpr[10] = 0;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 11ULL);
    EXPECT_EQ(h.cpu.indirect_cache_hits, 2ULL);  // Missed on collision!

    // Second jump to `0x8000_1002` now hits `JumpCache`!
    h.cpu.trap_pending = false;
    h.cpu.pc = kDramBase + 0x300ULL;
    h.cpu.gpr[1] = kDramBase + 0x1002ULL;
    h.cpu.gpr[10] = 0;
    h.run_slice(50);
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

    map_sv39_4k(h.bus, l2_1, l1_1, l0_1, va_from, pa_from, kPteV | kPteR | kPteX | kPteA);
    map_sv39_4k(h.bus, l2_1, l1_1, l0_1, va_next, pa_next_1, kPteV | kPteR | kPteX | kPteA);

    map_sv39_4k(h.bus, l2_2, l1_2, l0_2, va_from, pa_from, kPteV | kPteR | kPteX | kPteA);
    map_sv39_4k(h.bus, l2_2, l1_2, l0_2, va_next, pa_next_2, kPteV | kPteR | kPteX | kPteA);

    // `va_from`: `beq x11, x0, +0x100` (same-page to `va_same`), else `jal x0, +0xFFC` ->
    // `0x11000`!
    std::vector<uint8_t> code_from;
    push_u32(code_from, encode_b(0x100, 0, 11, 0U, 0x63U));  // +0: beq x11, x0, +0x100 (0x10100)
    push_u32(code_from, encode_j(0xFFC, 0, 0x6FU));          // +4: j +0xFFC (0x11000)
    h.write_bytes(pa_from, code_from);

    std::vector<uint8_t> code_same;
    push_u32(code_same, encode_i(55, 0, 0U, 10, 0x13U));
    push_u32(code_same, encode_ecall());
    h.write_bytes(pa_from + 0x100ULL, code_same);

    std::vector<uint8_t> code_next_1;
    push_u32(code_next_1, encode_i(111, 0, 0U, 10, 0x13U));
    push_u32(code_next_1, encode_ecall());
    h.write_bytes(pa_next_1, code_next_1);

    std::vector<uint8_t> code_next_2;
    push_u32(code_next_2, encode_i(222, 0, 0U, 10, 0x13U));
    push_u32(code_next_2, encode_ecall());
    h.write_bytes(pa_next_2, code_next_2);

    bool changed = false;
    h.cpu.priv = PrivMode::Supervisor;
    ASSERT_TRUE(h.csrs.write(prism::csr::kSatp, h.cpu, make_sv39_satp(l2_1), changed));

    // Execute AS1 with x11 = 1 -> resolves & cross-page-chains `0x10004 -> 0x11000` (`PA_NEXT_1`).
    h.cpu.pc = va_from;
    h.cpu.gpr[11] = 1;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 111ULL);

    // Verify same-page branch (`0x10000 -> 0x10100`) also gets chained.
    h.cpu.trap_pending = false;
    h.cpu.pc = va_from;
    h.cpu.gpr[11] = 0;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 55ULL);
    EXPECT_EQ(h.tb_cache.chain_count(),
              3ULL);  // `0x10000->0x10004`, `0x10004->0x11000`, `0x10000->0x10100`.

    // Switch `satp` to AS2 and flush vaddr cache (as `helper_csr` / `helper_sfence_vma` does):
    // cross-page patch `0x10004 -> 0x11000` MUST be restored so AS2 resolves `PA_NEXT_2` (`222`)!
    ASSERT_TRUE(h.csrs.write(prism::csr::kSatp, h.cpu, make_sv39_satp(l2_2), changed));
    h.tlb.flush_all();
    h.tb_cache.flush_vaddr_cache();
    EXPECT_EQ(h.tb_cache.lookup_vaddr(va_from), nullptr);
    EXPECT_EQ(h.tb_cache.lookup_vaddr(va_same), nullptr);
    EXPECT_EQ(h.tb_cache.lookup_vaddr(va_next), nullptr);

    h.cpu.trap_pending = false;
    h.cpu.pc = va_from;
    h.cpu.gpr[11] = 1;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 222ULL);

    // Same-page direct chain (`0x10000 -> 0x10100`) stayed patched across
    // `flush_vaddr_cache()` (no additional chain count needed on re-entry).
    const uint64_t chains_before_same = h.tb_cache.chain_count();
    h.cpu.trap_pending = false;
    h.cpu.pc = va_from;
    h.cpu.gpr[11] = 0;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 55ULL);
    EXPECT_EQ(h.tb_cache.chain_count(), chains_before_same);

    // Regression check (Important Finding 1): edge targeting a page-straddling
    // `0x...FFE` TB on the SAME virtual page `0x10000`:
    //   - `0x10FFA`: `addi x10, x0, 1` (ends TB before `0x10FFE`, `ExitDirect(0, 0x10FFE, 1)`)
    //   - `0x10FFE`: low 16 bits (`0x0513`) in shared `pa_from + 0xFFE`, upper 16 bits in
    //                `va_next` (`pa_next_1` = `addi x10, x0, 333` vs `pa_next_2` = `addi x10, x0,
    //                444`)
    //   - `0x11002`: `ecall`
    // Switching `satp` from AS1 -> AS2 and flushing `vaddr` cache MUST unchain
    // `0x10FFA -> 0x10FFE` even though both start PCs lie on `0x10000`!
    const uint32_t insn_333 = encode_i(333, 0, 0U, 10, 0x13U);  // 0x14D00513
    const uint32_t insn_444 = encode_i(444, 0, 0U, 10, 0x13U);  // 0x1BC00513
    ASSERT_EQ(insn_333 & 0xFFFFU, insn_444 & 0xFFFFU);

    std::vector<uint8_t> straddle_caller;
    push_u32(straddle_caller, encode_i(1, 0, 0U, 10, 0x13U));
    push_u16(straddle_caller, static_cast<uint16_t>(insn_333 & 0xFFFFU));
    h.write_bytes(pa_from + 0xFFAULL, straddle_caller);

    std::vector<uint8_t> upper_1;
    push_u16(upper_1, static_cast<uint16_t>(insn_333 >> 16));
    push_u32(upper_1, encode_ecall());
    h.write_bytes(pa_next_1, upper_1);

    std::vector<uint8_t> upper_2;
    push_u16(upper_2, static_cast<uint16_t>(insn_444 >> 16));
    push_u32(upper_2, encode_ecall());
    h.write_bytes(pa_next_2, upper_2);

    const uint64_t va_straddle_caller = 0x10FFAULL;
    ASSERT_TRUE(h.csrs.write(prism::csr::kSatp, h.cpu, make_sv39_satp(l2_1), changed));
    h.tlb.flush_all();
    h.tb_cache.flush_vaddr_cache();

    h.cpu.trap_pending = false;
    h.cpu.pc = va_straddle_caller;
    h.cpu.gpr[10] = 0;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 333ULL);

    // Switch to AS2 and flush: `0x10FFA -> 0x10FFE` MUST have been unchained
    // so `0x10FFE` re-translates against `pa_next_2` and produces `444` (not `333`)!
    const uint64_t chains_before_straddle_switch = h.tb_cache.chain_count();
    ASSERT_TRUE(h.csrs.write(prism::csr::kSatp, h.cpu, make_sv39_satp(l2_2), changed));
    h.tlb.flush_all();
    h.tb_cache.flush_vaddr_cache();

    h.cpu.trap_pending = false;
    h.cpu.pc = va_straddle_caller;
    h.cpu.gpr[10] = 0;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 444ULL);
    EXPECT_GT(h.tb_cache.chain_count(), chains_before_straddle_switch);
}

TEST(ChainingTest, SmcAndFenceIInvalidateChainedTbsReviewFocus2) {
    JitHarness h;

    // Head TB at `0x8000_0000` jumps directly to target TB at `0x8000_1000`:
    //   0x8000_0000: jal x0, +0x1000
    //   0x8000_1000: addi x10, x0, 11
    //   0x8000_1004: ecall
    std::vector<uint8_t> head;
    push_u32(head, encode_j(0x1000, 0, 0x6FU));
    h.write_bytes(kDramBase, head);

    std::vector<uint8_t> target;
    push_u32(target, encode_i(11, 0, 0U, 10, 0x13U));
    push_u32(target, encode_ecall());
    h.write_bytes(kDramBase + 0x1000ULL, target);

    // Execute twice so `0x8000_0000 -> 0x8000_1000` is compiled and direct-chained.
    h.cpu.pc = kDramBase;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 11ULL);
    EXPECT_TRUE(h.bus.is_code_page(kDramBase + 0x1000ULL));

    h.cpu.trap_pending = false;
    h.cpu.pc = kDramBase;
    h.cpu.gpr[10] = 0;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 11ULL);
    EXPECT_GT(h.stats.direct_chain_hits, 0ULL);

    // Review Focus #2: Overwrite the instruction at `0x8000_1000` via `Mmu::store`
    // (`addi x10, x0, 99`), triggering `on_code_page_write` -> `tb_cache.flush_all()`.
    const uint32_t patched_rv_insn = encode_i(99, 0, 0U, 10, 0x13U);
    ASSERT_TRUE(h.mmu.store(h.cpu, h.csrs, kDramBase + 0x1000ULL, 4, patched_rv_insn));
    EXPECT_EQ(h.tb_cache.flush_count(), 1ULL);
    EXPECT_EQ(h.stats.code_cache_flushes, 1ULL);
    EXPECT_EQ(h.tb_cache.tb_count(), 0U);

    // Re-execute from `0x8000_0000`: must NOT execute stale chained `addi x10, x0, 11`!
    h.cpu.trap_pending = false;
    h.cpu.pc = kDramBase;
    h.cpu.gpr[10] = 0;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 99ULL);

    // Also verify in-guest self-modifying store + `fence.i` inside a running JIT slice:
    //   0x8000_2000: sw x12, 0(x13)    (overwrites `0x8000_1000` with `addi x10, x0, 77`!)
    //   0x8000_2004: fence.i
    //   0x8000_2008: jal x0, -0x1008   (jumps to `0x8000_1000`)
    std::vector<uint8_t> smc_prog;
    push_u32(smc_prog, encode_s(0, 12, 13, 2U, 0x23U));
    push_u32(smc_prog, encode_fence_i());
    push_u32(smc_prog, encode_j(-0x1008, 0, 0x6FU));
    h.write_bytes(kDramBase + 0x2000ULL, smc_prog);

    h.cpu.trap_pending = false;
    h.cpu.pc = kDramBase + 0x2000ULL;
    h.cpu.gpr[10] = 0;
    h.cpu.gpr[12] = encode_i(77, 0, 0U, 10, 0x13U);
    h.cpu.gpr[13] = kDramBase + 0x1000ULL;
    h.run_slice(50);
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 77ULL);
    EXPECT_GE(h.tb_cache.flush_count(), 2ULL);

    // Also verify in-guest SMC store WITHOUT `fence.i` inside a chained TB:
    // `0x8000_3000`: `sw x12, 0(x13); jal x0, -0x2004` (jumps to `0x8000_1000`).
    // First pass runs with `x13` pointing to scratch RAM (`0x8000_4000`) so
    // `0x8000_3000 -> 0x8000_1000` becomes direct-chained; second pass points
    // `x13` to `0x8000_1000` with `x12 = addi x10, x0, 55`!
    std::vector<uint8_t> smc_no_fence;
    push_u32(smc_no_fence, encode_s(0, 12, 13, 2U, 0x23U));
    push_u32(smc_no_fence, encode_j(-0x2004, 0, 0x6FU));
    h.write_bytes(kDramBase + 0x3000ULL, smc_no_fence);

    // First pass: chains `0x8000_3000` -> `0x8000_1000`.
    h.cpu.trap_pending = false;
    h.cpu.pc = kDramBase + 0x3000ULL;
    h.cpu.gpr[10] = 0;
    h.cpu.gpr[12] = 0;
    h.cpu.gpr[13] = kDramBase + 0x4000ULL;
    h.run_slice(50);
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 77ULL);

    // Second pass: chained TB writes new instruction into marked code page `0x8000_1000`
    // via `GuestStore` slow path; `on_code_page_write` flushes `TbCache` and zeroes
    // `exec_budget`, so `0x8000_1000` re-translates and executes `55` (not `77`)!
    const uint64_t flushes_before_smc = h.tb_cache.flush_count();
    h.cpu.trap_pending = false;
    h.cpu.pc = kDramBase + 0x3000ULL;
    h.cpu.gpr[10] = 0;
    h.cpu.gpr[12] = encode_i(55, 0, 0U, 10, 0x13U);
    h.cpu.gpr[13] = kDramBase + 0x1000ULL;
    h.run_slice(50);
    if (!h.cpu.trap_pending) {
        h.run_slice(50);
    }
    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 55ULL);
    EXPECT_EQ(h.tb_cache.flush_count(), flushes_before_smc + 1ULL);
}

TEST(ChainingTest, ExitIndirectWithSpilledTargetProbesJumpCacheCleanly) {
    JitHarness h;

    // Target TB at `0x8000_1000`: `addi x10, x10, 42; ecall`.
    std::vector<uint8_t> target;
    push_u32(target, encode_i(42, 10, 0U, 10, 0x13U));
    push_u32(target, encode_ecall());
    h.write_bytes(kDramBase + 0x1000ULL, target);
    CompiledTb* target_tb = h.resolve_tb(kDramBase + 0x1000ULL);
    ASSERT_NE(target_tb, nullptr);

    // Build an IR block where `target_temp` is forced to spill across a `CallHelper`
    // alongside 30 other live temps, then passed to `ExitIndirect(target_temp, 1)`.
    prism::IrBuilder b(kDramBase);
    b.set_current_guest_pc(kDramBase, 0);
    b.set_guest_insn_count(1);

    const prism::IrTemp spilled_target = b.emit_read_gpr(1);
    std::vector<prism::IrTemp> live;
    for (int i = 0; i < 30; ++i) {
        const prism::IrTemp r = b.emit_read_gpr(static_cast<RegIdx>(2 + (i % 10)));
        const prism::IrTemp k = b.emit_const(0x10ULL + static_cast<uint64_t>(i));
        live.push_back(b.emit_alu(prism::IrOp::Add, r, k));
    }

    // Dummy pure C-ABI call forcing all caller-saved registers to spill.
    auto noop_helper =
        +[](CpuState*, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t { return 0ULL; };
    b.emit_call_helper(reinterpret_cast<void*>(noop_helper), {}, false);

    prism::IrTemp acc = b.emit_const(0ULL);
    for (prism::IrTemp t : live) {
        acc = b.emit_alu(prism::IrOp::Xor, acc, t);
    }
    b.emit_write_gpr(11, acc);
    b.emit_exit_indirect(spilled_target, 1);

    prism::IrBlock ir = b.take_block();
    std::string err;
    ASSERT_TRUE(prism::verify_ir(ir, &err)) << err;
    const prism::RegAllocResult ra =
        prism::allocate_registers(ir, prism::make_arm64_target_reg_info());
    ASSERT_TRUE(ra.locations[spilled_target].is_spilled)
        << "Expected target temp to be spilled under 31-temp pressure";

    const CompiledTb jump_tb = h.backend.compile(ir, h.code_cache);
    ASSERT_NE(jump_tb.entry, nullptr);

    h.cpu.pc = kDramBase;
    h.cpu.gpr[1] = kDramBase + 0x1000ULL;
    h.cpu.gpr[10] = 8;
    h.cpu.exec_budget = 100ULL;
    h.trampoline.enter(h.cpu, jump_tb.entry);

    ASSERT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.gpr[10], 50ULL);
    EXPECT_EQ(h.cpu.indirect_cache_hits, 1ULL);
}

TEST(ChainingTest, TbCacheEdgeCasesNullEntriesSlotBoundsAndExhaustionFlush) {
    Arm64Trampoline trampoline;
    CodeCache small_cache(4096);
    RuntimeHelperTable helpers = prism::make_default_runtime_helpers();
    Arm64Backend backend(trampoline, helpers);
    ExecStats stats{};
    TbCache tb_cache(small_cache, backend, &stats);

    // Static layout invariants for ARM64 `JumpCache` probe (`ldp` + `lsl #4`).
    static_assert(sizeof(JumpCacheEntry) == 16);
    static_assert(alignof(JumpCacheEntry) == 16);
    static_assert(prism::kJumpCacheSize == 2048);

    const TbKey key{kDramBase, PrivMode::Machine, 0};
    CompiledTb empty_tb{};
    EXPECT_EQ(tb_cache.insert(key, kDramBase, empty_tb), nullptr);
    EXPECT_EQ(tb_cache.lookup_phys(key), nullptr);
    EXPECT_EQ(tb_cache.lookup_vaddr(kDramBase), nullptr);

    // Compile a valid TB and check `chain` guards.
    prism::IrBuilder ir_builder(kDramBase);
    ir_builder.set_current_guest_pc(kDramBase, 0);
    ir_builder.set_guest_insn_count(1);
    ir_builder.emit_exit_direct(0, kDramBase + 4ULL, 1);
    const prism::IrBlock ir = ir_builder.take_block();
    CompiledTb tb = backend.compile(ir, small_cache);
    ASSERT_NE(tb.entry, nullptr);

    CompiledTb* inserted = tb_cache.insert(key, kDramBase, tb);
    ASSERT_NE(inserted, nullptr);
    EXPECT_EQ(tb_cache.lookup_vaddr(kDramBase), inserted);
    EXPECT_EQ(tb_cache.lookup_phys(key), inserted);
    EXPECT_EQ(tb_cache.jump_cache_data()[(kDramBase >> 1) & (prism::kJumpCacheSize - 1)].vaddr,
              kDramBase);
    EXPECT_EQ(tb_cache.jump_cache_data()[(kDramBase >> 1) & (prism::kJumpCacheSize - 1)].tb_entry,
              tb.entry);

    EXPECT_THROW(tb_cache.chain(*inserted, 2, *inserted), std::out_of_range);

    // Slot 1 has `exit_patch_addrs[1] == nullptr`; chaining slot 1 must be a safe no-op.
    tb_cache.chain(*inserted, 1, *inserted);
    EXPECT_EQ(tb_cache.chain_count(), 0ULL);

    // Chaining slot 0 twice to the same target must be idempotent.
    tb_cache.chain(*inserted, 0, *inserted);
    tb_cache.chain(*inserted, 0, *inserted);
    EXPECT_EQ(tb_cache.chain_count(), 1ULL);

    // `flush_all` resets `CodeCache` and invalidates `JumpCache`, `vaddr_map`, `phys_map`.
    tb_cache.flush_all();
    EXPECT_EQ(small_cache.used_bytes(), 0U);
    EXPECT_EQ(tb_cache.lookup_vaddr(kDramBase), nullptr);
    EXPECT_EQ(tb_cache.lookup_phys(key), nullptr);
    EXPECT_EQ(tb_cache.jump_cache_data()[(kDramBase >> 1) & (prism::kJumpCacheSize - 1)].vaddr,
              prism::kInvalidJumpVaddr);
    EXPECT_EQ(tb_cache.jump_cache_data()[(kDramBase >> 1) & (prism::kJumpCacheSize - 1)].tb_entry,
              nullptr);
    EXPECT_EQ(tb_cache.flush_count(), 1ULL);
    EXPECT_EQ(stats.code_cache_flushes, 1ULL);

    // Exhaust `small_cache` (4 KiB), flush via `TbCache::flush_all()`, and verify
    // subsequent compilations succeed cleanly from offset 0.
    size_t compiled_count = 0;
    while (true) {
        const CompiledTb next_tb = backend.compile(ir, small_cache);
        if (next_tb.entry == nullptr) {
            break;
        }
        const TbKey k{kDramBase + (compiled_count * 4ULL), PrivMode::Machine, 0};
        ASSERT_NE(tb_cache.insert(k, kDramBase + (compiled_count * 4ULL), next_tb), nullptr);
        ++compiled_count;
    }
    EXPECT_GT(compiled_count, 0U);
    tb_cache.flush_all();
    EXPECT_EQ(small_cache.used_bytes(), 0U);
    EXPECT_EQ(tb_cache.tb_count(), 0U);
    const CompiledTb after_exhaust = backend.compile(ir, small_cache);
    EXPECT_NE(after_exhaust.entry, nullptr);
}

}  // namespace
