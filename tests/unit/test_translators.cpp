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

constexpr uint32_t encode_u(uint32_t imm20, RegIdx rd, uint32_t opcode) {
    return ((imm20 & 0xFFFFFU) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t encode_j(int32_t imm21, RegIdx rd, uint32_t opcode) {
    const uint32_t u = static_cast<uint32_t>(imm21);
    return (((u >> 20) & 1U) << 31) | (((u >> 1) & 0x3FFU) << 21) | (((u >> 11) & 1U) << 20) |
           (((u >> 12) & 0xFFU) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t encode_amo(uint32_t funct5, bool aq, bool rl, RegIdx rs2, RegIdx rs1,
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

extern "C" uint64_t stub_load_slow(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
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

extern "C" uint64_t stub_store_slow(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    if (g_helper_log != nullptr) {
        ++g_helper_log->store_slow_calls;
        g_helper_log->last_a0 = a0;
        g_helper_log->last_a1 = a1;
        g_helper_log->last_a2 = a2;
        g_helper_log->last_a3 = a3;
    }
    return 0;
}

extern "C" uint64_t stub_csr(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    if (g_helper_log != nullptr) {
        ++g_helper_log->csr_calls;
        g_helper_log->last_a0 = a0;
        g_helper_log->last_a1 = a1;
        g_helper_log->last_a2 = a2;
        g_helper_log->last_a3 = a3;
        if (g_helper_log->force_trap && cpu != nullptr) {
            cpu->trap_pending = true;
            cpu->pending_trap = prism::TrapCause::exception(ExceptionCode::IllegalInstruction, a3);
            cpu->pc = a2;
            cpu->instret += prism::unpack_csr_insns(a0);
            return 0;
        }
        return g_helper_log->return_val;
    }
    return 0;
}

extern "C" uint64_t stub_amo(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    if (g_helper_log != nullptr) {
        ++g_helper_log->amo_calls;
        g_helper_log->last_a0 = a0;
        g_helper_log->last_a1 = a1;
        g_helper_log->last_a2 = a2;
        g_helper_log->last_a3 = a3;
        if (g_helper_log->force_trap && cpu != nullptr) {
            cpu->trap_pending = true;
            cpu->pending_trap = prism::TrapCause::exception(ExceptionCode::StoreAmoPageFault, a1);
            cpu->pc = a3;
            cpu->instret += prism::unpack_amo_insns(a0);
            return 0;
        }
        return g_helper_log->return_val;
    }
    return 0;
}

extern "C" uint64_t stub_lr(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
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

extern "C" uint64_t stub_sc(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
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

extern "C" uint64_t stub_trap(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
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

extern "C" uint64_t stub_mret(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    if (g_helper_log != nullptr) {
        ++g_helper_log->mret_calls;
        g_helper_log->last_a0 = a0;
        g_helper_log->last_a1 = a1;
        g_helper_log->last_a2 = a2;
        g_helper_log->last_a3 = a3;
        if (g_helper_log->force_trap && cpu != nullptr) {
            cpu->trap_pending = true;
            cpu->pending_trap = prism::TrapCause::exception(ExceptionCode::IllegalInstruction, a2);
            cpu->pc = a0;
            cpu->instret += a1;
            return 0;
        }
        return g_helper_log->return_val;
    }
    return 0;
}

extern "C" uint64_t stub_sret(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    if (g_helper_log != nullptr) {
        ++g_helper_log->sret_calls;
        g_helper_log->last_a0 = a0;
        g_helper_log->last_a1 = a1;
        g_helper_log->last_a2 = a2;
        g_helper_log->last_a3 = a3;
        if (g_helper_log->force_trap && cpu != nullptr) {
            cpu->trap_pending = true;
            cpu->pending_trap = prism::TrapCause::exception(ExceptionCode::IllegalInstruction, a2);
            cpu->pc = a0;
            cpu->instret += a1;
            return 0;
        }
        return g_helper_log->return_val;
    }
    return 0;
}

extern "C" uint64_t stub_sfence_vma(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    if (g_helper_log != nullptr) {
        ++g_helper_log->sfence_calls;
        g_helper_log->last_a0 = a0;
        g_helper_log->last_a1 = a1;
        g_helper_log->last_a2 = a2;
        g_helper_log->last_a3 = a3;
    }
    return 0;
}

extern "C" uint64_t stub_fence_i(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    if (g_helper_log != nullptr) {
        ++g_helper_log->fence_i_calls;
        g_helper_log->last_a0 = a0;
        g_helper_log->last_a1 = a1;
        g_helper_log->last_a2 = a2;
        g_helper_log->last_a3 = a3;
    }
    return 0;
}

extern "C" uint64_t stub_wfi(CpuState*, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    if (g_helper_log != nullptr) {
        ++g_helper_log->wfi_calls;
        g_helper_log->last_a0 = a0;
        g_helper_log->last_a1 = a1;
        g_helper_log->last_a2 = a2;
        g_helper_log->last_a3 = a3;
    }
    return 0;
}

RuntimeHelperTable make_test_helpers() {
    RuntimeHelperTable table{};
    table.load_slow = &stub_load_slow;
    table.store_slow = &stub_store_slow;
    table.csr = &stub_csr;
    table.amo = &stub_amo;
    table.lr = &stub_lr;
    table.sc = &stub_sc;
    table.trap = &stub_trap;
    table.mret = &stub_mret;
    table.sret = &stub_sret;
    table.sfence_vma = &stub_sfence_vma;
    table.fence_i = &stub_fence_i;
    table.wfi = &stub_wfi;
    return table;
}

IsaConfig default_isa() {
    return IsaConfig::parse("rv64imac_zicsr_zifencei_zicntr_sstc");
}

// Translates a single instruction into a verified `IrBlock` (appending a
// direct exit if the translator returned `TransStatus::Continue`), optionally
// runs `optimize_ir`, and executes it in `IrInterpreter`.
TransStatus translate_and_run_single(uint32_t raw_bytes, Addr pc, uint16_t insns_so_far,
                                     CpuState& cpu, const RuntimeHelperTable& helpers,
                                     const IrRuntimeHooks& hooks, IrBlock* out_block = nullptr,
                                     const IsaConfig& isa = default_isa(),
                                     bool run_optimizer = true) {
    const DecodedInst inst = prism::decode_instruction(raw_bytes, isa);
    IrBuilder builder(pc);
    builder.set_current_guest_pc(pc, insns_so_far);
    TransContext ctx{builder, helpers, pc, insns_so_far};

    const TransStatus status = prism::translate_instruction(ctx, inst);
    if (status == TransStatus::Continue) {
        builder.emit_exit_direct(0, pc + inst.len, static_cast<uint16_t>(insns_so_far + 1));
    }

    IrBlock block = builder.take_block();
    std::string err;
    EXPECT_TRUE(prism::verify_ir(block, &err)) << err;
    if (run_optimizer) {
        prism::optimize_ir(block);
        EXPECT_TRUE(prism::verify_ir(block, &err)) << err;
    }
    if (out_block != nullptr) {
        *out_block = block;
    }

    prism::run_ir_block(block, cpu, hooks);
    return status;
}

TEST(TranslatorExtTest, RuntimeHelperPackingRoundTrips) {
    // Mem arg packing (`width`, `insns_so_far`).
    {
        const uint64_t packed = prism::pack_mem_arg(MemWidth::I32, 42);
        EXPECT_EQ(prism::unpack_mem_width(packed), MemWidth::I32);
        EXPECT_EQ(prism::unpack_mem_insns(packed), 42U);
    }

    // CSR arg packing (`op`, `addr`, `rd`, `rs1`, `insns_so_far`).
    {
        const uint64_t packed = prism::pack_csr_arg(CsrOp::Clear, 0xC02U, 31, 17, 63);
        EXPECT_EQ(prism::unpack_csr_op(packed), CsrOp::Clear);
        EXPECT_EQ(prism::unpack_csr_addr(packed), 0xC02U);
        EXPECT_EQ(prism::unpack_csr_rd(packed), 31U);
        EXPECT_EQ(prism::unpack_csr_rs1(packed), 17U);
        EXPECT_EQ(prism::unpack_csr_insns(packed), 63U);
    }

    // AMO arg packing (`op`, `width`, `aq`, `rl`, `insns_so_far`).
    {
        const uint64_t packed = prism::pack_amo_arg(AmoOp::MaxU, MemWidth::U64, true, false, 19);
        EXPECT_EQ(prism::unpack_amo_op(packed), AmoOp::MaxU);
        EXPECT_EQ(prism::unpack_amo_width(packed), MemWidth::U64);
        EXPECT_TRUE(prism::unpack_amo_aq(packed));
        EXPECT_FALSE(prism::unpack_amo_rl(packed));
        EXPECT_EQ(prism::unpack_amo_insns(packed), 19U);
    }

    // SFENCE.VMA arg packing (`rs1`, `rs2`, `insns_so_far`, `raw`).
    {
        const uint32_t raw = 0x12B50073U;
        const uint64_t packed = prism::pack_sfence_arg(10, 11, 5, raw);
        EXPECT_EQ(prism::unpack_sfence_rs1(packed), 10U);
        EXPECT_EQ(prism::unpack_sfence_rs2(packed), 11U);
        EXPECT_EQ(prism::unpack_sfence_insns(packed), 5U);
        EXPECT_EQ(prism::unpack_sfence_raw(packed), raw);
    }
}

TEST(TranslatorExtTest, Rv64iUpperJumpsAndBranches) {
    const RuntimeHelperTable helpers = make_test_helpers();
    const IrRuntimeHooks hooks{};

    // LUI x5, 0x80000 -> sign-extended 64-bit value.
    {
        CpuState cpu{};
        const TransStatus status = translate_and_run_single(encode_u(0x80000U, 5, 0x37U),
                                                            0x80000000ULL, 0, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::Continue);
        EXPECT_EQ(cpu.gpr[5], 0xFFFFFFFF80000000ULL);
        EXPECT_EQ(cpu.pc, 0x80000004ULL);
        EXPECT_EQ(cpu.instret, 1ULL);
    }

    // AUIPC x6, 0x12345 at pc=0x80000100 and negative-imm wrap at kernel virtual PC.
    {
        CpuState cpu{};
        const TransStatus status = translate_and_run_single(encode_u(0x12345U, 6, 0x17U),
                                                            0x80000100ULL, 0, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::Continue);
        EXPECT_EQ(cpu.gpr[6], 0x80000100ULL + 0x12345000ULL);

        CpuState hi_cpu{};
        translate_and_run_single(encode_u(0xFFFFFU, 6, 0x17U), 0xFFFFFFFF80000000ULL, 0, hi_cpu,
                                 helpers, hooks);
        EXPECT_EQ(hi_cpu.gpr[6], 0xFFFFFFFF7FFFF000ULL);
    }

    // x0 target writes on LUI / AUIPC must be dropped cleanly.
    {
        CpuState cpu{};
        cpu.gpr[0] = 0x9999ULL;
        translate_and_run_single(encode_u(0x12345U, 0, 0x37U), 0x80000000ULL, 0, cpu, helpers,
                                 hooks);
        EXPECT_EQ(cpu.gpr[0], 0x9999ULL);
    }

    // JAL x1, +0x200 writes pc+4 to x1 and exits directly to pc+0x200.
    {
        CpuState cpu{};
        IrBlock block{};
        const TransStatus status = translate_and_run_single(
            encode_j(0x200, 1, 0x6FU), 0x80001000ULL, 2, cpu, helpers, hooks, &block);
        EXPECT_EQ(status, TransStatus::EndBlock);
        EXPECT_EQ(cpu.gpr[1], 0x80001004ULL);
        EXPECT_EQ(cpu.pc, 0x80001200ULL);
        EXPECT_EQ(cpu.instret, 3ULL);
        ASSERT_FALSE(block.insts.empty());
        EXPECT_EQ(block.insts.back().op, IrOp::ExitDirect);
        EXPECT_EQ(block.insts.back().subop, 0U);
    }

    // Compressed C.J -2 (0xBFFD) writes nothing to x0 and advances pc by -2.
    {
        CpuState cpu{};
        const TransStatus status =
            translate_and_run_single(0xBFFDU, 0x80001008ULL, 0, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::EndBlock);
        EXPECT_EQ(cpu.pc, 0x80001006ULL);
        EXPECT_EQ(cpu.instret, 1ULL);
    }

    // JALR clears bit 0 of target AND handles rd == rs1!
    {
        CpuState cpu{};
        cpu.gpr[1] = 0x80002000ULL;
        const TransStatus status = translate_and_run_single(encode_i(5, 1, 0U, 1, 0x67U),
                                                            0x80001010ULL, 0, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::EndBlock);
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
            translate_and_run_single(0x9282U, 0x80001020ULL, 1, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::EndBlock);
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
        const uint32_t word = encode_b(0x40, 11, 10, bc.funct3, 0x63U);
        const TransStatus status = translate_and_run_single(word, 0x80004000ULL, 0, cpu, helpers,
                                                            hooks, &block, default_isa(),
                                                            /*run_optimizer=*/false);
        EXPECT_EQ(status, TransStatus::EndBlock);

        bool has_branch = false;
        bool has_slot0 = false;
        bool has_slot1 = false;
        for (const IrInst& inst : block.insts) {
            if (inst.op == IrOp::BranchCond) {
                has_branch = true;
            } else if (inst.op == IrOp::ExitDirect && inst.subop == 0U &&
                       inst.imm == 0x80004004ULL) {
                has_slot0 = true;
            } else if (inst.op == IrOp::ExitDirect && inst.subop == 1U &&
                       inst.imm == 0x80004040ULL) {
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
        translate_and_run_single(word, 0x80004000ULL, 0, opt_cpu, helpers, hooks, nullptr,
                                 default_isa(), /*run_optimizer=*/true);
        EXPECT_EQ(opt_cpu.pc, bc.expect_taken ? 0x80004040ULL : 0x80004004ULL);
        EXPECT_EQ(opt_cpu.instret, 1ULL);
    }
}

TEST(TranslatorExtTest, Rv64iLoadsStoresAluWOpsAndFence) {
    const RuntimeHelperTable helpers = make_test_helpers();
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
    hooks.guest_store = [&](CpuState&, Addr vaddr, uint64_t val, MemWidth w, Addr,
                            uint16_t) -> bool {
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
            translate_and_run_single(encode_s(-8, 11, 10, sc.funct3, 0x23U), 0x80000000ULL, 0, cpu,
                                     helpers, hooks);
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
            translate_and_run_single(encode_i(-8, 10, lc.funct3, 12, 0x03U), 0x80000004ULL, 0,
                                     load_cpu, helpers, hooks);
            EXPECT_EQ(last_load_addr, 0x80010000ULL);
            EXPECT_EQ(load_cpu.gpr[12], lc.expected);
        }

        // LD x0, 0(x10) MUST still execute GuestLoad (for faults/MMIO), without writing x0.
        const int before = load_count;
        CpuState x0_cpu{};
        x0_cpu.gpr[10] = 0x80010000ULL;
        translate_and_run_single(encode_i(0, 10, 3U, 0, 0x03U), 0x80000008ULL, 0, x0_cpu, helpers,
                                 hooks);
        EXPECT_EQ(load_count, before + 1);
        EXPECT_EQ(x0_cpu.gpr[0], 0ULL);
    }

    // W-ops: SLLW / SRLW / SRAW (5-bit shift mask & sign-extension 32->64), ADDW / SUBW / ADDIW.
    {
        CpuState cpu{};
        cpu.gpr[5] = 0xDEADBEEF80000002ULL;
        cpu.gpr[6] = 33ULL;  // Masked to 1!
        translate_and_run_single(encode_r(0x00U, 6, 5, 1U, 7, 0x3BU), 0x80000000ULL, 0, cpu,
                                 helpers,
                                 hooks);  // sllw x7, x5, x6
        EXPECT_EQ(cpu.gpr[7], 0x0000000000000004ULL);

        cpu.gpr[5] = 0xFFFFFFFF80000002ULL;
        cpu.gpr[6] = 33ULL;  // Masked to 1!
        translate_and_run_single(encode_r(0x00U, 6, 5, 5U, 7, 0x3BU), 0x80000000ULL, 0, cpu,
                                 helpers,
                                 hooks);  // srlw x7, x5, x6
        EXPECT_EQ(cpu.gpr[7], 0x0000000040000001ULL);

        translate_and_run_single(encode_r(0x20U, 6, 5, 5U, 7, 0x3BU), 0x80000000ULL, 0, cpu,
                                 helpers,
                                 hooks);  // sraw x7, x5, x6
        EXPECT_EQ(cpu.gpr[7], 0xFFFFFFFFC0000001ULL);

        cpu.gpr[5] = 0x000000007FFFFFFFULL;
        translate_and_run_single(encode_i(1, 5, 0U, 7, 0x1BU), 0x80000000ULL, 0, cpu, helpers,
                                 hooks);  // addiw x7, x5, 1
        EXPECT_EQ(cpu.gpr[7], 0xFFFFFFFF80000000ULL);
    }

    // SLTI / SLTIU / 64-bit ALU & shift ops / FENCE (NOP).
    {
        CpuState cpu{};
        cpu.gpr[5] = 5ULL;
        translate_and_run_single(encode_i(-1, 5, 3U, 7, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                                 hooks);  // sltiu x7, x5, -1 (5 < 0xFFF...F => 1)
        EXPECT_EQ(cpu.gpr[7], 1ULL);

        cpu.gpr[5] = static_cast<uint64_t>(-5);
        translate_and_run_single(encode_i(-1, 5, 2U, 7, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                                 hooks);  // slti x7, x5, -1 (-5 < -1 => 1)
        EXPECT_EQ(cpu.gpr[7], 1ULL);

        cpu.gpr[5] = 0xFF00ULL;
        translate_and_run_single(encode_i(0x0FF, 5, 4U, 7, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                                 hooks);  // xori
        EXPECT_EQ(cpu.gpr[7], 0xFFFFULL);
        translate_and_run_single(encode_i(0x00F, 7, 6U, 8, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                                 hooks);  // ori
        EXPECT_EQ(cpu.gpr[8], 0xFFFFULL);
        translate_and_run_single(encode_i(0x0F0, 8, 7U, 9, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                                 hooks);  // andi
        EXPECT_EQ(cpu.gpr[9], 0x00F0ULL);

        // 64-bit shifts (SLLI/SRLI/SRAI) and W immediate shifts (SLLIW/SRLIW/SRAIW).
        cpu.gpr[5] = 1ULL;
        translate_and_run_single(encode_i(63, 5, 1U, 7, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                                 hooks);  // slli x7, x5, 63
        EXPECT_EQ(cpu.gpr[7], 0x8000000000000000ULL);
        translate_and_run_single(encode_i(static_cast<int32_t>(0x400U | 60U), 7, 5U, 8, 0x13U),
                                 0x80000000ULL, 0, cpu, helpers, hooks);  // srai x8, x7, 60
        EXPECT_EQ(cpu.gpr[8], 0xFFFFFFFFFFFFFFF8ULL);
        translate_and_run_single(encode_i(60, 7, 5U, 9, 0x13U), 0x80000000ULL, 0, cpu, helpers,
                                 hooks);  // srli x9, x7, 60
        EXPECT_EQ(cpu.gpr[9], 8ULL);

        cpu.gpr[5] = 0x0000000040000000ULL;
        translate_and_run_single(encode_i(1, 5, 1U, 7, 0x1BU), 0x80000000ULL, 0, cpu, helpers,
                                 hooks);  // slliw
        EXPECT_EQ(cpu.gpr[7], 0xFFFFFFFF80000000ULL);
        translate_and_run_single(encode_i(static_cast<int32_t>(0x400U | 1U), 7, 5U, 8, 0x1BU),
                                 0x80000000ULL, 0, cpu, helpers, hooks);  // sraiw
        EXPECT_EQ(cpu.gpr[8], 0xFFFFFFFFC0000000ULL);
        translate_and_run_single(encode_i(1, 7, 5U, 9, 0x1BU), 0x80000000ULL, 0, cpu, helpers,
                                 hooks);  // srliw
        EXPECT_EQ(cpu.gpr[9], 0x0000000040000000ULL);

        // 64-bit register ALU (ADD, SUB, SLL, SLT, SLTU, XOR, SRL, SRA, OR, AND) + ADDW/SUBW.
        cpu.gpr[5] = 10ULL;
        cpu.gpr[6] = 20ULL;
        translate_and_run_single(encode_r(0x00U, 6, 5, 0U, 7, 0x33U), 0x80000000ULL, 0, cpu,
                                 helpers,
                                 hooks);  // add
        EXPECT_EQ(cpu.gpr[7], 30ULL);
        translate_and_run_single(encode_r(0x20U, 6, 5, 0U, 7, 0x33U), 0x80000000ULL, 0, cpu,
                                 helpers,
                                 hooks);  // sub (10 - 20 = -10)
        EXPECT_EQ(cpu.gpr[7], static_cast<uint64_t>(-10));
        translate_and_run_single(encode_r(0x00U, 6, 7, 2U, 8, 0x33U), 0x80000000ULL, 0, cpu,
                                 helpers,
                                 hooks);  // slt (-10 < 20)
        EXPECT_EQ(cpu.gpr[8], 1ULL);
        translate_and_run_single(encode_r(0x00U, 6, 7, 3U, 9, 0x33U), 0x80000000ULL, 0, cpu,
                                 helpers,
                                 hooks);  // sltu (-10 < 20 == false)
        EXPECT_EQ(cpu.gpr[9], 0ULL);

        cpu.gpr[5] = 0x000000007FFFFFFFULL;
        cpu.gpr[6] = 1ULL;
        translate_and_run_single(encode_r(0x00U, 6, 5, 0U, 7, 0x3BU), 0x80000000ULL, 0, cpu,
                                 helpers,
                                 hooks);  // addw
        EXPECT_EQ(cpu.gpr[7], 0xFFFFFFFF80000000ULL);
        translate_and_run_single(encode_r(0x20U, 6, 7, 0U, 8, 0x3BU), 0x80000000ULL, 0, cpu,
                                 helpers,
                                 hooks);  // subw
        EXPECT_EQ(cpu.gpr[8], 0x000000007FFFFFFFULL);

        const TransStatus fence_status =
            translate_and_run_single(0x0FF0000FU, 0x80000004ULL, 0, cpu, helpers, hooks);
        EXPECT_EQ(fence_status, TransStatus::Continue);
        EXPECT_EQ(cpu.pc, 0x80000008ULL);
    }

    // Multi-instruction sequential TB combining compressed RVC + RV64I + branch.
    {
        const IsaConfig isa = default_isa();
        IrBuilder tb(0x80000000ULL);
        TransContext ctx{tb, helpers, 0x80000000ULL, 0};
        // 0x80000000 (len=2): c.li x10, 15 (0x453D: rd=10, imm=15)
        EXPECT_EQ(prism::translate_instruction(ctx, prism::decode_instruction(0x453DU, isa)),
                  TransStatus::Continue);
        ctx.pc += 2;
        ctx.insns_so_far += 1;
        // 0x80000002 (len=4): addiw x11, x10, -5
        EXPECT_EQ(prism::translate_instruction(
                      ctx, prism::decode_instruction(encode_i(-5, 10, 0U, 11, 0x1BU), isa)),
                  TransStatus::Continue);
        ctx.pc += 4;
        ctx.insns_so_far += 1;
        // 0x80000006 (len=4): beq x11, x10, +16 (not taken since 10 != 15)
        EXPECT_EQ(prism::translate_instruction(
                      ctx, prism::decode_instruction(encode_b(16, 10, 11, 0U, 0x63U), isa)),
                  TransStatus::EndBlock);

        IrBlock block = tb.take_block();
        std::string err;
        ASSERT_TRUE(prism::verify_ir(block, &err)) << err;
        prism::optimize_ir(block);
        ASSERT_TRUE(prism::verify_ir(block, &err)) << err;

        CpuState cpu{};
        prism::run_ir_block(block, cpu, hooks);
        EXPECT_EQ(cpu.gpr[10], 15ULL);
        EXPECT_EQ(cpu.gpr[11], 10ULL);
        EXPECT_EQ(cpu.pc, 0x8000000AULL);
        EXPECT_EQ(cpu.instret, 3ULL);
    }
}

TEST(TranslatorExtTest, Rv64mEdgeCasesReviewFocus4) {
    const RuntimeHelperTable helpers = make_test_helpers();
    const IrRuntimeHooks hooks{};

    auto run_m = [&](uint32_t funct3, uint32_t opcode, uint64_t rs1_val, uint64_t rs2_val) {
        CpuState cpu{};
        cpu.gpr[10] = rs1_val;
        cpu.gpr[11] = rs2_val;
        const uint32_t word = encode_r(0x01U, 11, 10, funct3, 12, opcode);
        const TransStatus status =
            translate_and_run_single(word, 0x80000000ULL, 0, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::Continue);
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
    EXPECT_EQ(run_m(4U, 0x3BU, 0x1234567880000000ULL, 0xCAFEBABEFFFFFFFFULL),
              0xFFFFFFFF80000000ULL);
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
    const RuntimeHelperTable helpers = make_test_helpers();
    const IrRuntimeHooks hooks{};

    // LR.D.aq x10, (x11)
    {
        log = HelperCallLog{};
        log.return_val = 0x1122334455667788ULL;
        CpuState cpu{};
        cpu.gpr[11] = 0x80005000ULL;
        const TransStatus status = translate_and_run_single(
            encode_amo(0x02U, true, false, 0, 11, 3U, 10), 0x80000100ULL, 3, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::Continue);
        EXPECT_EQ(log.lr_calls, 1);
        EXPECT_EQ(prism::unpack_amo_op(log.last_a0), AmoOp::Lr);
        EXPECT_EQ(prism::unpack_amo_width(log.last_a0), MemWidth::U64);
        EXPECT_TRUE(prism::unpack_amo_aq(log.last_a0));
        EXPECT_FALSE(prism::unpack_amo_rl(log.last_a0));
        EXPECT_EQ(prism::unpack_amo_insns(log.last_a0), 3U);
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
        const TransStatus status = translate_and_run_single(
            encode_amo(0x03U, false, false, 12, 11, 3U, 10), 0x80000104ULL, 4, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::Continue);
        EXPECT_EQ(log.sc_calls, 1);
        EXPECT_EQ(prism::unpack_amo_op(log.last_a0), AmoOp::Sc);
        EXPECT_EQ(prism::unpack_amo_width(log.last_a0), MemWidth::U64);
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
        const TransStatus status = translate_and_run_single(
            encode_amo(0x01U, false, true, 12, 11, 2U, 10), 0x80000108ULL, 2, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::Continue);
        EXPECT_EQ(log.amo_calls, 1);
        EXPECT_EQ(prism::unpack_amo_op(log.last_a0), AmoOp::Swap);
        EXPECT_EQ(prism::unpack_amo_width(log.last_a0), MemWidth::I32);
        EXPECT_FALSE(prism::unpack_amo_aq(log.last_a0));
        EXPECT_TRUE(prism::unpack_amo_rl(log.last_a0));
        EXPECT_EQ(prism::unpack_amo_insns(log.last_a0), 2U);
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
            {0x02U, 2U, AmoOp::Lr, MemWidth::I32, 0},
            {0x02U, 3U, AmoOp::Lr, MemWidth::U64, 0},
            {0x03U, 2U, AmoOp::Sc, MemWidth::I32, 12},
            {0x03U, 3U, AmoOp::Sc, MemWidth::U64, 12},
            {0x01U, 2U, AmoOp::Swap, MemWidth::I32, 12},
            {0x01U, 3U, AmoOp::Swap, MemWidth::U64, 12},
            {0x00U, 2U, AmoOp::Add, MemWidth::I32, 12},
            {0x00U, 3U, AmoOp::Add, MemWidth::U64, 12},
            {0x04U, 2U, AmoOp::Xor, MemWidth::I32, 12},
            {0x04U, 3U, AmoOp::Xor, MemWidth::U64, 12},
            {0x0CU, 2U, AmoOp::And, MemWidth::I32, 12},
            {0x0CU, 3U, AmoOp::And, MemWidth::U64, 12},
            {0x08U, 2U, AmoOp::Or, MemWidth::I32, 12},
            {0x08U, 3U, AmoOp::Or, MemWidth::U64, 12},
            {0x10U, 2U, AmoOp::Min, MemWidth::I32, 12},
            {0x10U, 3U, AmoOp::Min, MemWidth::U64, 12},
            {0x14U, 2U, AmoOp::Max, MemWidth::I32, 12},
            {0x14U, 3U, AmoOp::Max, MemWidth::U64, 12},
            {0x18U, 2U, AmoOp::MinU, MemWidth::I32, 12},
            {0x18U, 3U, AmoOp::MinU, MemWidth::U64, 12},
            {0x1CU, 2U, AmoOp::MaxU, MemWidth::I32, 12},
            {0x1CU, 3U, AmoOp::MaxU, MemWidth::U64, 12},
        }};
        for (const auto& ac : all_rva) {
            log = HelperCallLog{};
            log.return_val = 0x77ULL;
            CpuState cpu{};
            cpu.gpr[11] = 0x80005000ULL;
            cpu.gpr[12] = 0x33ULL;
            // Use rd == x0 on half of them to verify CallHelper still executes when rd == 0.
            const RegIdx rd = (ac.funct3 == 2U) ? 0 : 10;
            const uint32_t word = encode_amo(ac.funct5, true, true, ac.rs2, 11, ac.funct3, rd);
            EXPECT_EQ(translate_and_run_single(word, 0x80000100ULL, 1, cpu, helpers, hooks),
                      TransStatus::Continue);
            EXPECT_EQ(prism::unpack_amo_op(log.last_a0), ac.op);
            EXPECT_EQ(prism::unpack_amo_width(log.last_a0), ac.width);
            EXPECT_TRUE(prism::unpack_amo_aq(log.last_a0));
            EXPECT_TRUE(prism::unpack_amo_rl(log.last_a0));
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
        translate_and_run_single(encode_amo(0x00U, false, false, 12, 11, 3U, 10), 0x80000200ULL, 5,
                                 cpu, helpers, hooks);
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
    const RuntimeHelperTable helpers = make_test_helpers();
    const IrRuntimeHooks hooks{};

    // CSRRW x0, mscratch (0x340), x5 -> rd == 0 packed for read-suppression, ends TB via
    // ExitIndirect.
    {
        log = HelperCallLog{};
        log.return_val = 0xDEADBEEFULL;
        CpuState cpu{};
        cpu.gpr[5] = 0x4242ULL;
        IrBlock block{};
        const uint32_t word = encode_i(0x340, 5, 1U, 0, 0x73U);
        const TransStatus status =
            translate_and_run_single(word, 0x80000000ULL, 1, cpu, helpers, hooks, &block);
        EXPECT_EQ(status, TransStatus::EndBlock);
        ASSERT_FALSE(block.insts.empty());
        EXPECT_EQ(block.insts.back().op, IrOp::ExitIndirect);
        EXPECT_EQ(log.csr_calls, 1);
        EXPECT_EQ(prism::unpack_csr_op(log.last_a0), CsrOp::Write);
        EXPECT_EQ(prism::unpack_csr_addr(log.last_a0), 0x340U);
        EXPECT_EQ(prism::unpack_csr_rd(log.last_a0), 0U);
        EXPECT_EQ(prism::unpack_csr_rs1(log.last_a0), 5U);
        EXPECT_EQ(prism::unpack_csr_insns(log.last_a0), 1U);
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
        const uint32_t word = encode_i(0xC00, 0, 2U, 10, 0x73U);
        const TransStatus status =
            translate_and_run_single(word, 0x80000010ULL, 0, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::Continue);
        EXPECT_EQ(log.csr_calls, 1);
        EXPECT_EQ(prism::unpack_csr_op(log.last_a0), CsrOp::Set);
        EXPECT_EQ(prism::unpack_csr_addr(log.last_a0), 0xC00U);
        EXPECT_EQ(prism::unpack_csr_rd(log.last_a0), 10U);
        EXPECT_EQ(prism::unpack_csr_rs1(log.last_a0), 0U);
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
        const uint32_t word = encode_i(0x300, 17, 6U, 10, 0x73U);
        const TransStatus status =
            translate_and_run_single(word, 0x80000020ULL, 0, cpu, helpers, hooks, &block);
        EXPECT_EQ(status, TransStatus::EndBlock);
        ASSERT_FALSE(block.insts.empty());
        EXPECT_EQ(block.insts.back().op, IrOp::ExitIndirect);
        EXPECT_EQ(prism::unpack_csr_op(log.last_a0), CsrOp::Set);
        EXPECT_EQ(prism::unpack_csr_rs1(log.last_a0), 17U);
        EXPECT_EQ(log.last_a1, 17ULL);
        EXPECT_EQ(cpu.gpr[10], 0xAAULL);
        EXPECT_EQ(cpu.pc, 0x80000024ULL);
    }

    // CSRRCI x10, mstatus (0x300), zimm=0 -> pure read (zimm == 0), continues TB.
    {
        log = HelperCallLog{};
        log.return_val = 0xBBULL;
        CpuState cpu{};
        const uint32_t word = encode_i(0x300, 0, 7U, 10, 0x73U);
        const TransStatus status =
            translate_and_run_single(word, 0x80000030ULL, 0, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::Continue);
        EXPECT_EQ(prism::unpack_csr_op(log.last_a0), CsrOp::Clear);
        EXPECT_EQ(prism::unpack_csr_rs1(log.last_a0), 0U);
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
        const uint32_t word = encode_i(0x340, 0, 5U, 5, 0x73U);
        const TransStatus status =
            translate_and_run_single(word, 0x80000040ULL, 0, cpu, helpers, hooks, &block);
        EXPECT_EQ(status, TransStatus::EndBlock);
        ASSERT_FALSE(block.insts.empty());
        EXPECT_EQ(block.insts.back().op, IrOp::ExitIndirect);
        EXPECT_EQ(prism::unpack_csr_op(log.last_a0), CsrOp::Write);
        EXPECT_EQ(prism::unpack_csr_rs1(log.last_a0), 0U);
        EXPECT_EQ(log.last_a1, 0ULL);
        EXPECT_EQ(cpu.gpr[5], 0xCCULL);
        EXPECT_EQ(cpu.pc, 0x80000044ULL);
    }

    g_helper_log = nullptr;
}

TEST(TranslatorExtTest, PrivilegedAndIllegalInstructions) {
    HelperCallLog log{};
    g_helper_log = &log;
    const RuntimeHelperTable helpers = make_test_helpers();
    const IrRuntimeHooks hooks{};

    // ECALL passes kTrapCauseEcall sentinel and tval=0, ends TB cleanly.
    {
        log = HelperCallLog{};
        CpuState cpu{};
        cpu.priv = prism::PrivMode::Supervisor;
        const TransStatus status =
            translate_and_run_single(0x00000073U, 0x80001000ULL, 2, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::EndBlock);
        EXPECT_EQ(log.trap_calls, 1);
        EXPECT_EQ(log.last_a0, prism::kTrapCauseEcall);
        EXPECT_EQ(log.last_a1, 0ULL);
        EXPECT_EQ(log.last_a2, 0x80001000ULL);
        EXPECT_EQ(log.last_a3, 2ULL);
        EXPECT_TRUE(cpu.trap_pending);
        EXPECT_EQ(cpu.pending_trap.code,
                  static_cast<uint64_t>(ExceptionCode::EnvironmentCallFromS));
        EXPECT_EQ(cpu.instret, 2ULL);
    }

    // Compressed C.EBREAK (0x9002) passes Breakpoint and ends TB.
    {
        log = HelperCallLog{};
        CpuState cpu{};
        const TransStatus status =
            translate_and_run_single(0x9002U, 0x80001010ULL, 1, cpu, helpers, hooks);
        EXPECT_EQ(status, TransStatus::EndBlock);
        EXPECT_EQ(log.trap_calls, 1);
        EXPECT_EQ(log.last_a0, static_cast<uint64_t>(ExceptionCode::Breakpoint));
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
            translate_and_run_single(0x30200073U, 0x80001020ULL, 3, cpu, helpers, hooks);
        EXPECT_EQ(mret_status, TransStatus::EndBlock);
        EXPECT_EQ(log.mret_calls, 1);
        EXPECT_EQ(cpu.pc, 0x80002000ULL);
        EXPECT_EQ(cpu.next_pc, 0x80002000ULL);
        EXPECT_EQ(cpu.instret, 4ULL);

        log = HelperCallLog{};
        log.return_val = 0x80003000ULL;
        CpuState cpu2{};
        const TransStatus sret_status =
            translate_and_run_single(0x10200073U, 0x80001024ULL, 1, cpu2, helpers, hooks);
        EXPECT_EQ(sret_status, TransStatus::EndBlock);
        EXPECT_EQ(log.sret_calls, 1);
        EXPECT_EQ(cpu2.pc, 0x80003000ULL);
        EXPECT_EQ(cpu2.instret, 2ULL);

        // Trapping MRET aborts before ExitIndirect, preserving faulting pc & prior instret.
        log = HelperCallLog{};
        log.force_trap = true;
        log.return_val = 0xBAD00000ULL;
        CpuState cpu_trap{};
        cpu_trap.pc = 0x1111ULL;
        translate_and_run_single(0x30200073U, 0x80001028ULL, 4, cpu_trap, helpers, hooks);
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
        const uint32_t sfence_word = encode_r(0x09U, 11, 10, 0U, 0, 0x73U);
        EXPECT_EQ(translate_and_run_single(sfence_word, 0x80001030ULL, 0, cpu, helpers, hooks,
                                           &sfence_block),
                  TransStatus::EndBlock);
        ASSERT_FALSE(sfence_block.insts.empty());
        EXPECT_EQ(sfence_block.insts.back().op, IrOp::ExitIndirect);
        EXPECT_EQ(log.sfence_calls, 1);
        EXPECT_EQ(log.last_a0, 0x123000ULL);
        EXPECT_EQ(prism::unpack_sfence_rs1(log.last_a1), 10U);
        EXPECT_EQ(prism::unpack_sfence_rs2(log.last_a1), 11U);
        EXPECT_EQ(prism::unpack_sfence_raw(log.last_a1), sfence_word);
        EXPECT_EQ(log.last_a2, 7ULL);
        EXPECT_EQ(log.last_a3, 0x80001030ULL);
        EXPECT_EQ(cpu.pc, 0x80001034ULL);
        EXPECT_EQ(cpu.next_pc, 0x80001034ULL);
        EXPECT_EQ(cpu.instret, 1ULL);

        log = HelperCallLog{};
        CpuState cpu_fi{};
        IrBlock fi_block{};
        EXPECT_EQ(translate_and_run_single(0x0000100FU, 0x80001040ULL, 2, cpu_fi, helpers, hooks,
                                           &fi_block),
                  TransStatus::EndBlock);
        ASSERT_FALSE(fi_block.insts.empty());
        EXPECT_EQ(fi_block.insts.back().op, IrOp::ExitIndirect);
        EXPECT_EQ(log.fence_i_calls, 1);
        EXPECT_EQ(cpu_fi.pc, 0x80001044ULL);
        EXPECT_EQ(cpu_fi.next_pc, 0x80001044ULL);
        EXPECT_EQ(cpu_fi.instret, 3ULL);

        log = HelperCallLog{};
        CpuState cpu_wfi{};
        IrBlock wfi_block{};
        EXPECT_EQ(translate_and_run_single(0x10500073U, 0x80001050ULL, 1, cpu_wfi, helpers, hooks,
                                           &wfi_block),
                  TransStatus::EndBlock);
        ASSERT_FALSE(wfi_block.insts.empty());
        EXPECT_EQ(wfi_block.insts.back().op, IrOp::ExitIndirect);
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
        IsaConfig only_i = IsaConfig::parse("rv64i");
        const uint32_t mul_word = encode_r(0x01U, 11, 10, 0U, 12, 0x33U);
        const TransStatus status = translate_and_run_single(mul_word, 0x80001060ULL, 4, cpu,
                                                            helpers, hooks, nullptr, only_i);
        EXPECT_EQ(status, TransStatus::EndBlock);
        EXPECT_EQ(log.trap_calls, 1);
        EXPECT_EQ(log.last_a0, static_cast<uint64_t>(ExceptionCode::IllegalInstruction));
        EXPECT_EQ(log.last_a1, mul_word);
        EXPECT_EQ(log.last_a2, 0x80001060ULL);
        EXPECT_EQ(log.last_a3, 4ULL);
        EXPECT_TRUE(cpu.trap_pending);
        EXPECT_EQ(cpu.pending_trap.tval, mul_word);
        EXPECT_EQ(cpu.instret, 4ULL);

        // 16-bit illegal instruction preserves exact 16-bit raw encoding in tval.
        log = HelperCallLog{};
        CpuState cpu16{};
        translate_and_run_single(0xCAFE0000U, 0x80001064ULL, 1, cpu16, helpers, hooks);
        EXPECT_TRUE(cpu16.trap_pending);
        EXPECT_EQ(cpu16.pending_trap.tval, 0x0000U);
        EXPECT_EQ(cpu16.instret, 1ULL);
    }

    g_helper_log = nullptr;
}

}  // namespace
