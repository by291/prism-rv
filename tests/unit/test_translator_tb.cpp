// =============================================================================
// tests/unit/test_translator_tb.cpp — End-to-End TB Translator & Runtime Helper Tests
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "core/stats.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "devices/device.hpp"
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

constexpr uint64_t make_pte(uint64_t paddr, uint64_t flags) noexcept {
    return ((paddr >> 12) << 10) | flags;
}

constexpr uint64_t make_sv39_satp(uint64_t root_pt_paddr, uint16_t asid = 0) noexcept {
    return (prism::csr::kSatpModeSv39 << prism::csr::kSatpModeShift) |
           (static_cast<uint64_t>(asid) << 44) | (root_pt_paddr >> 12);
}

IsaConfig make_phase1_isa() {
    return IsaConfig::parse("rv64imac_zicsr_zifencei_zicntr_sstc");
}

// -----------------------------------------------------------------------------
// Compact RV64IMAC / Zicsr / Privileged Instruction Encoders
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

constexpr uint16_t encode_c_li(RegIdx rd, int imm6) {
    const uint32_t u = static_cast<uint32_t>(imm6);
    return static_cast<uint16_t>((0b010U << 13) | (((u >> 5) & 1U) << 12) |
                                 ((uint32_t{rd} & 0x1FU) << 7) | ((u & 0x1FU) << 2) | 0b01U);
}

constexpr uint16_t encode_c_addi(RegIdx rd, int imm6) {
    const uint32_t u = static_cast<uint32_t>(imm6);
    return static_cast<uint16_t>((0b000U << 13) | (((u >> 5) & 1U) << 12) |
                                 ((uint32_t{rd} & 0x1FU) << 7) | ((u & 0x1FU) << 2) | 0b01U);
}

constexpr uint16_t encode_c_add(RegIdx rd, RegIdx rs2) {
    return static_cast<uint16_t>((0b100U << 13) | (1U << 12) | ((uint32_t{rd} & 0x1FU) << 7) |
                                 ((uint32_t{rs2} & 0x1FU) << 2) | 0b10U);
}

constexpr uint16_t encode_c_bnez(RegIdx rs1, int offset) {
    const uint16_t u = static_cast<uint16_t>(offset);
    const uint16_t rs1p = static_cast<uint16_t>((rs1 - 8U) & 0x7U);
    return static_cast<uint16_t>(
        (0b111U << 13) | (((u >> 8) & 1U) << 12) | (((u >> 3) & 0x3U) << 10) | (rs1p << 7) |
        (((u >> 6) & 0x3U) << 5) | (((u >> 1) & 0x3U) << 3) | (((u >> 5) & 1U) << 2) | 0b01U);
}

constexpr uint16_t encode_c_j(int offset) {
    const uint16_t u = static_cast<uint16_t>(offset);
    return static_cast<uint16_t>(
        (0b101U << 13) | (((u >> 11) & 1U) << 12) | (((u >> 4) & 1U) << 11) |
        (((u >> 8) & 0x3U) << 9) | (((u >> 10) & 1U) << 8) | (((u >> 6) & 1U) << 7) |
        (((u >> 7) & 1U) << 6) | (((u >> 1) & 0x7U) << 3) | (((u >> 5) & 1U) << 2) | 0b01U);
}

constexpr uint32_t encode_csrrw(RegIdx rd, uint16_t csr, RegIdx rs1) {
    return encode_i(static_cast<int32_t>(csr), rs1, 1U, rd, 0x73U);
}

constexpr uint32_t encode_csrrs(RegIdx rd, uint16_t csr, RegIdx rs1) {
    return encode_i(static_cast<int32_t>(csr), rs1, 2U, rd, 0x73U);
}

constexpr uint32_t encode_csrrwi(RegIdx rd, uint16_t csr, uint8_t zimm) {
    return encode_i(static_cast<int32_t>(csr), zimm, 5U, rd, 0x73U);
}

constexpr uint32_t encode_sfence_vma(RegIdx rs1, RegIdx rs2) {
    return encode_r(0x09U, rs2, rs1, 0U, 0, 0x73U);
}

class CodeStreamWriter {
public:
    CodeStreamWriter(AddressSpace& bus, uint64_t start_paddr) : bus_(bus), cursor_(start_paddr) {}

    void emit16(uint16_t hw) {
        ASSERT_TRUE(bus_.write_phys(cursor_, 2, hw));
        cursor_ += 2;
    }

    void emit32(uint32_t word) {
        ASSERT_TRUE(bus_.write_phys(cursor_, 4, word));
        cursor_ += 4;
    }

    uint64_t cursor() const noexcept { return cursor_; }

private:
    AddressSpace& bus_;
    uint64_t cursor_;
};

void map_sv39_4k(AddressSpace& bus, uint64_t l2_pt, uint64_t l1_pt, uint64_t l0_pt, uint64_t vaddr,
                 uint64_t paddr, uint64_t leaf_flags) {
    const uint64_t vpn2 = (vaddr >> 30) & 0x1FFULL;
    const uint64_t vpn1 = (vaddr >> 21) & 0x1FFULL;
    const uint64_t vpn0 = (vaddr >> 12) & 0x1FFULL;

    ASSERT_TRUE(bus.write_phys(l2_pt + vpn2 * 8, 8, make_pte(l1_pt, kPteV)));
    ASSERT_TRUE(bus.write_phys(l1_pt + vpn1 * 8, 8, make_pte(l0_pt, kPteV)));
    ASSERT_TRUE(bus.write_phys(l0_pt + vpn0 * 8, 8, make_pte(paddr, leaf_flags)));
}

// Builds `IrRuntimeHooks` backed by the real C-ABI slow-path runtime helpers.
IrRuntimeHooks make_real_ir_hooks() {
    IrRuntimeHooks hooks{};
    hooks.guest_load = [](CpuState& cpu, uint64_t vaddr, MemWidth width, uint64_t pc,
                          uint16_t insns, uint64_t& out) -> bool {
        out = prism::helper_load_slow(&cpu, vaddr, prism::pack_mem_arg(width, insns), pc, 0);
        return !cpu.trap_pending;
    };
    hooks.guest_store = [](CpuState& cpu, uint64_t vaddr, uint64_t val, MemWidth width, uint64_t pc,
                           uint16_t insns) -> bool {
        (void)prism::helper_store_slow(&cpu, vaddr, val, prism::pack_mem_arg(width, insns), pc);
        return !cpu.trap_pending;
    };
    return hooks;
}

class MockMmioDevice final : public Device {
public:
    uint64_t read(uint64_t offset, uint8_t size) override {
        last_read_offset = offset;
        last_read_size = size;
        return reg_value;
    }

    void write(uint64_t offset, uint8_t size, uint64_t value) override {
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
    IsaConfig isa = make_phase1_isa();
    AddressSpace bus{kDramBase, kDramSize};
    SoftTlb tlb{};
    Mmu mmu{bus, tlb};
    CsrBank csrs{isa};
    ExecStats stats{};
    RuntimeEnv env{};
    CpuState cpu{};
    RuntimeHelperTable helpers = prism::make_default_runtime_helpers();
    IrRuntimeHooks ir_hooks = make_real_ir_hooks();
    Translator translator{isa, helpers};

    int vaddr_cache_flushes = 0;
    int all_tb_flushes = 0;

    TestHarness() {
        env.csrs = &csrs;
        env.mmu = &mmu;
        env.tlb = &tlb;
        env.stats = &stats;
        env.on_flush_vaddr_cache = [this]() { ++vaddr_cache_flushes; };
        env.on_flush_all_tbs = [this]() { ++all_tb_flushes; };
        cpu.machine_ptr = &env;
        cpu.tlb_ptr = tlb.data();
        cpu.priv = PrivMode::Machine;
    }

    void step_one_tb() {
        IrBlock block = translator.translate_block(cpu, csrs, mmu, cpu.pc);
        prism::run_ir_block(block, cpu, ir_hooks);
        if (cpu.trap_pending) {
            prism::take_trap(cpu, csrs, cpu.pending_trap);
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
    code.emit16(encode_c_li(10, 0));
    code.emit16(encode_c_li(11, 1));
    code.emit32(encode_i(100, 0, 0U, 12, 0x13U));
    code.emit16(encode_c_add(10, 11));
    code.emit16(encode_c_addi(11, 1));
    code.emit32(encode_b(-4, 11, 12, 5U, 0x63U));
    code.emit32(0x00000073U);  // ecall

    // Trap handler at 0x8000_0100: c.j 0 (or stop when trapped).
    bool ctx_changed = false;
    ASSERT_TRUE(h.csrs.write(prism::csr::kMtvec, h.cpu, kDramBase + 0x100ULL, ctx_changed));

    h.cpu.pc = kDramBase;
    uint32_t tbs_run = 0;
    while (tbs_run < 500) {
        IrBlock block = h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc);
        prism::run_ir_block(block, h.cpu, h.ir_hooks);
        ++tbs_run;
        if (h.cpu.trap_pending) {
            EXPECT_EQ(h.cpu.pending_trap.code,
                      static_cast<uint64_t>(ExceptionCode::EnvironmentCallFromM));
            EXPECT_EQ(h.cpu.pc, kDramBase + 0x10ULL);
            prism::take_trap(h.cpu, h.csrs, h.cpu.pending_trap);
            break;
        }
    }

    // TB1 (setup 3 insns + iter 1's 3 insns) + 99 * TB2 + TB3 (ecall faults before retiring)
    // = 101 TBs and 303 retired instructions.
    EXPECT_EQ(tbs_run, 101U);
    EXPECT_EQ(h.cpu.gpr[10], 5050ULL);
    EXPECT_EQ(h.cpu.gpr[11], 101ULL);
    EXPECT_EQ(h.cpu.instret, 303ULL);
    EXPECT_EQ(h.csrs.mepc(), kDramBase + 0x10ULL);
    EXPECT_EQ(h.cpu.pc, kDramBase + 0x100ULL);

    // Also exercise JAL, C.BNEZ, and C.J inside a smaller multi-block loop (sum 5..1 = 15).
    TestHarness h2;
    CodeStreamWriter code2(h2.bus, kDramBase);
    code2.emit32(encode_j(8, 1, 0x6FU));         // +0:  jal x1, +8 -> +8 (link x1 = +4)
    code2.emit32(0x00000073U);                   // +4:  ecall (halt target when loop finishes)
    code2.emit16(encode_c_li(10, 0));            // +8:  sum = 0
    code2.emit16(encode_c_li(11, 5));            // +10: n = 5
    code2.emit16(encode_c_add(10, 11));          // +12: sum += n
    code2.emit16(encode_c_addi(11, -1));         // +14: n -= 1
    code2.emit16(encode_c_bnez(11, -4));         // +16: if n != 0 goto +12
    code2.emit16(encode_c_j(2));                 // +18: skip to +20
    code2.emit16(0x0001U);                       // +20: c.nop
    code2.emit32(encode_i(0, 1, 0U, 0, 0x67U));  // +22: jalr x0, 0(x1) -> returns to +4 (ecall)

    h2.cpu.pc = kDramBase;
    for (int i = 0; i < 20; ++i) {
        IrBlock block = h2.translator.translate_block(h2.cpu, h2.csrs, h2.mmu, h2.cpu.pc);
        prism::run_ir_block(block, h2.cpu, h2.ir_hooks);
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
    map_sv39_4k(h.bus, l2_pt, l1_pt, l0_pt, page1_va, page1_pa, kPteV | kPteR | kPteX);
    bool ctx_changed = false;
    ASSERT_TRUE(h.csrs.write(prism::csr::kSatp, h.cpu, make_sv39_satp(l2_pt), ctx_changed));
    ASSERT_TRUE(h.csrs.write(prism::csr::kStvec, h.cpu, 0x8000'0200ULL, ctx_changed));
    h.cpu.priv = PrivMode::Supervisor;

    // Place 16-bit `c.nop` at `0x8000_0ffc` and 32-bit `addi x10, x10, 7` at `0x8000_0ffe`
    // (straddling the 4 KiB boundary into `0x8000_1000`).
    const uint32_t addi_x10_7 = encode_i(7, 10, 0U, 10, 0x13U);
    ASSERT_TRUE(h.bus.write_phys(page1_pa + 0xFFCULL, 2, 0x0001U));
    ASSERT_TRUE(
        h.bus.write_phys(page1_pa + 0xFFEULL, 2, static_cast<uint16_t>(addi_x10_7 & 0xFFFFU)));
    ASSERT_TRUE(h.bus.write_phys(page2_pa + 0x000ULL, 2,
                                 static_cast<uint16_t>((addi_x10_7 >> 16) & 0xFFFFU)));
    // Trailing `addi x10, x10, 100` at `0x8000_1002` to verify straddling TB stops at
    // `0x8000_1002`.
    ASSERT_TRUE(h.bus.write_phys(page2_pa + 0x002ULL, 4, encode_i(100, 10, 0U, 10, 0x13U)));

    // 1. Translating `0x8000_0ffc` MUST stop right before `0x8000_0ffe` (never touch page 2!).
    {
        IrBlock tb1 = h.translator.translate_block(h.cpu, h.csrs, h.mmu, 0x8000'0FFCULL);
        EXPECT_FALSE(h.cpu.trap_pending);
        EXPECT_EQ(tb1.start_pc, 0x8000'0FFCULL);
        EXPECT_EQ(tb1.guest_insn_count, 1U);
        ASSERT_FALSE(tb1.insts.empty());
        EXPECT_EQ(tb1.insts.back().op, IrOp::ExitDirect);
        EXPECT_EQ(tb1.insts.back().imm, 0x8000'0FFEULL);

        prism::run_ir_block(tb1, h.cpu, h.ir_hooks);
        EXPECT_FALSE(h.cpu.trap_pending);
        EXPECT_EQ(h.cpu.pc, 0x8000'0FFEULL);
        EXPECT_EQ(h.cpu.instret, 1ULL);
    }

    // 2. With page 2 unmapped, translating & running `0x8000_0ffe` raises InstructionPageFault
    //    with `stval == 0x8000_1000` and `sepc == 0x8000_0ffe`.
    {
        IrBlock fault_tb = h.translator.translate_block(h.cpu, h.csrs, h.mmu, 0x8000'0FFEULL);
        // Translation itself must not leave `cpu.trap_pending == true`; trap triggers on execution.
        EXPECT_FALSE(h.cpu.trap_pending);
        EXPECT_EQ(fault_tb.guest_insn_count, 0U);

        prism::run_ir_block(fault_tb, h.cpu, h.ir_hooks);
        EXPECT_TRUE(h.cpu.trap_pending);
        EXPECT_EQ(h.cpu.pending_trap.code,
                  static_cast<uint64_t>(ExceptionCode::InstructionPageFault));
        EXPECT_EQ(h.cpu.pending_trap.tval, 0x8000'1000ULL);
        EXPECT_EQ(h.cpu.pc, 0x8000'0FFEULL);
        EXPECT_EQ(h.cpu.instret, 1ULL);

        // Deliver via M-mode (medeleg == 0) and inspect `mcause` / `mtval` / `mepc`.
        prism::take_trap(h.cpu, h.csrs, h.cpu.pending_trap);
        EXPECT_EQ(h.csrs.mepc(), 0x8000'0FFEULL);
        EXPECT_EQ(h.csrs.read(prism::csr::kMtval, h.cpu).value, 0x8000'1000ULL);
        EXPECT_EQ(h.csrs.read(prism::csr::kMcause, h.cpu).value,
                  static_cast<uint64_t>(ExceptionCode::InstructionPageFault));
    }

    // 3. Map page 2 (`V | R | X`) and translate `0x8000_0ffe`: succeeds across both pages,
    //    stops immediately after the straddling instruction at `0x8000_1002`.
    {
        map_sv39_4k(h.bus, l2_pt, l1_pt, l0_pt, page2_va, page2_pa, kPteV | kPteR | kPteX);
        h.cpu.priv = PrivMode::Supervisor;
        h.cpu.pc = 0x8000'0FFEULL;
        h.cpu.gpr[10] = 35ULL;
        h.tlb.flush_all();

        IrBlock cross_tb = h.translator.translate_block(h.cpu, h.csrs, h.mmu, 0x8000'0FFEULL);
        EXPECT_FALSE(h.cpu.trap_pending);
        EXPECT_EQ(cross_tb.guest_insn_count, 1U);
        ASSERT_FALSE(cross_tb.insts.empty());
        EXPECT_EQ(cross_tb.insts.back().op, IrOp::ExitDirect);
        EXPECT_EQ(cross_tb.insts.back().imm, 0x8000'1002ULL);

        prism::run_ir_block(cross_tb, h.cpu, h.ir_hooks);
        EXPECT_FALSE(h.cpu.trap_pending);
        EXPECT_EQ(h.cpu.gpr[10], 42ULL);
        EXPECT_EQ(h.cpu.pc, 0x8000'1002ULL);
        EXPECT_EQ(h.cpu.instret, 2ULL);
    }

    // 4. 16-bit instruction ending right on the page boundary (`0x8000_0ffe`) also terminates the
    // TB.
    {
        ASSERT_TRUE(h.bus.write_phys(page1_pa + 0xFFEULL, 2, 0x0001U));  // c.nop
        IrBlock edge_tb = h.translator.translate_block(h.cpu, h.csrs, h.mmu, 0x8000'0FFEULL);
        EXPECT_EQ(edge_tb.guest_insn_count, 1U);
        ASSERT_FALSE(edge_tb.insts.empty());
        EXPECT_EQ(edge_tb.insts.back().op, IrOp::ExitDirect);
        EXPECT_EQ(edge_tb.insts.back().imm, 0x8000'1000ULL);
    }
}

TEST(TranslatorTbTest, Rv64aLrScSuccessFailureAndAmoExecution) {
    TestHarness h;
    const uint64_t target_va = kDramBase + 0x4000ULL;
    const uint64_t other_va = kDramBase + 0x4008ULL;
    ASSERT_TRUE(h.bus.write_phys(target_va, 8, 100ULL));
    ASSERT_TRUE(h.bus.write_phys(other_va, 8, 200ULL));

    // 1. Uncontested LR.D + SC.D succeeds (`rd = 0`) and updates memory; reservation clears after
    // SC.
    {
        CodeStreamWriter code(h.bus, kDramBase);
        // lr.d x10, (x11); sc.d x12, x13, (x11); sc.d x14, x15, (x11)
        code.emit32(encode_amo(0x02U, true, false, 0, 11, 3U, 10));
        code.emit32(encode_amo(0x03U, false, true, 13, 11, 3U, 12));
        code.emit32(encode_amo(0x03U, false, false, 15, 11, 3U, 14));

        h.cpu.pc = kDramBase;
        h.cpu.gpr[11] = target_va;
        h.cpu.gpr[13] = 555ULL;
        h.cpu.gpr[15] = 999ULL;
        h.step_one_tb();

        EXPECT_FALSE(h.cpu.trap_pending);
        EXPECT_EQ(h.cpu.gpr[10], 100ULL);
        EXPECT_EQ(h.cpu.gpr[12], 0ULL);  // First SC succeeded.
        EXPECT_EQ(h.cpu.gpr[14], 1ULL);  // Second SC failed because first SC consumed reservation.
        EXPECT_FALSE(h.cpu.reservation_valid);

        uint64_t mem_val = 0;
        ASSERT_TRUE(h.bus.read_phys(target_va, 8, mem_val));
        EXPECT_EQ(mem_val, 555ULL);
    }

    // 2. Conflicting store between LR.D and SC.D invalidates reservation (`rd = 1`).
    {
        CodeStreamWriter code(h.bus, kDramBase + 0x100ULL);
        // lr.d x10, (x11); sd x14, 0(x11); sc.d x12, x13, (x11)
        code.emit32(encode_amo(0x02U, false, false, 0, 11, 3U, 10));
        code.emit32(encode_s(0, 14, 11, 3U, 0x23U));
        code.emit32(encode_amo(0x03U, false, false, 13, 11, 3U, 12));

        h.cpu.pc = kDramBase + 0x100ULL;
        h.cpu.gpr[11] = target_va;
        h.cpu.gpr[13] = 777ULL;
        h.cpu.gpr[14] = 666ULL;
        h.step_one_tb();

        EXPECT_EQ(h.cpu.gpr[10], 555ULL);
        EXPECT_EQ(h.cpu.gpr[12], 1ULL);  // SC failed due to conflicting store!
        uint64_t mem_val = 0;
        ASSERT_TRUE(h.bus.read_phys(target_va, 8, mem_val));
        EXPECT_EQ(mem_val, 666ULL);  // Conflicting store preserved, SC did not overwrite.
    }

    // 3. Synchronous trap + MRET between LR.D and SC.D invalidates reservation (`rd = 1`).
    {
        CodeStreamWriter code(h.bus, kDramBase + 0x200ULL);
        code.emit32(encode_amo(0x02U, false, false, 0, 11, 3U, 10));  // +0x200: lr.d x10, (x11)
        code.emit32(0x00000073U);                                     // +0x204: ecall
        code.emit32(
            encode_amo(0x03U, false, false, 13, 11, 3U, 12));  // +0x208: sc.d x12, x13, (x11)

        // Trap handler at +0x300: mepc += 4, mret.
        CodeStreamWriter handler(h.bus, kDramBase + 0x300ULL);
        handler.emit32(encode_csrrs(5, prism::csr::kMepc, 0));
        handler.emit32(encode_i(4, 5, 0U, 5, 0x13U));
        handler.emit32(encode_csrrw(0, prism::csr::kMepc, 5));
        handler.emit32(0x30200073U);  // mret

        bool ctx_changed = false;
        ASSERT_TRUE(h.csrs.write(prism::csr::kMtvec, h.cpu, kDramBase + 0x300ULL, ctx_changed));

        h.cpu.pc = kDramBase + 0x200ULL;
        h.cpu.gpr[11] = target_va;
        h.cpu.gpr[13] = 888ULL;
        h.step_one_tb();  // Runs lr.d (sets reservation) then ecall -> take_trap clears
                          // reservation.
        EXPECT_EQ(h.cpu.pc, kDramBase + 0x300ULL);
        EXPECT_FALSE(h.cpu.reservation_valid);

        h.step_one_tb();  // csrrs + addi + csrrw
        h.step_one_tb();  // mret -> returns to +0x208
        EXPECT_EQ(h.cpu.pc, kDramBase + 0x208ULL);

        h.step_one_tb();  // sc.d -> must fail (`rd = 1`)
        EXPECT_EQ(h.cpu.gpr[12], 1ULL);
        uint64_t mem_val = 0;
        ASSERT_TRUE(h.bus.read_phys(target_va, 8, mem_val));
        EXPECT_EQ(mem_val, 666ULL);
    }

    // 4. SC.D targeting a different physical address fails (`rd = 1`) and clears reservation.
    {
        CodeStreamWriter code(h.bus, kDramBase + 0x400ULL);
        code.emit32(encode_amo(0x02U, false, false, 0, 11, 3U, 10));   // lr.d x10, (x11)
        code.emit32(encode_amo(0x03U, false, false, 13, 14, 3U, 12));  // sc.d x12, x13, (x14)

        h.cpu.pc = kDramBase + 0x400ULL;
        h.cpu.gpr[11] = target_va;
        h.cpu.gpr[14] = other_va;
        h.cpu.gpr[13] = 999ULL;
        h.step_one_tb();

        EXPECT_EQ(h.cpu.gpr[12], 1ULL);
        EXPECT_FALSE(h.cpu.reservation_valid);
        uint64_t other_val = 0;
        ASSERT_TRUE(h.bus.read_phys(other_va, 8, other_val));
        EXPECT_EQ(other_val, 200ULL);
    }

    // 5. AMO instructions (`amoadd.w`, `amoswap.d`, `amomaxu.d`) and alignment fault checks.
    {
        ASSERT_TRUE(h.bus.write_phys(target_va, 8, 0x0000'0000'8000'0005ULL));
        CodeStreamWriter code(h.bus, kDramBase + 0x500ULL);
        // amoadd.w x10, x12, (x11) -> old = 0x80000005 (sign-extended!), new32 = 0x80000008
        code.emit32(encode_amo(0x00U, false, false, 12, 11, 2U, 10));
        // amoswap.d x13, x14, (x11) -> old = 0x00000000_80000008, new = 0x10
        code.emit32(encode_amo(0x01U, false, false, 14, 11, 3U, 13));
        // amomaxu.d x15, x16, (x11) -> old = 0x10, new = maxu(0x10, 0xFFFF...FFFF)
        code.emit32(encode_amo(0x1CU, false, false, 16, 11, 3U, 15));

        h.cpu.pc = kDramBase + 0x500ULL;
        h.cpu.gpr[11] = target_va;
        h.cpu.gpr[12] = 3ULL;
        h.cpu.gpr[14] = 0x10ULL;
        h.cpu.gpr[16] = ~uint64_t{0};
        h.step_one_tb();

        EXPECT_EQ(h.cpu.gpr[10], 0xFFFF'FFFF'8000'0005ULL);
        EXPECT_EQ(h.cpu.gpr[13], 0x0000'0000'8000'0008ULL);
        EXPECT_EQ(h.cpu.gpr[15], 0x10ULL);
        uint64_t final_val = 0;
        ASSERT_TRUE(h.bus.read_phys(target_va, 8, final_val));
        EXPECT_EQ(final_val, ~uint64_t{0});

        // Unaligned LR.D -> LoadAddressMisaligned; unaligned AMO -> StoreAmoAddressMisaligned.
        CodeStreamWriter mis_code(h.bus, kDramBase + 0x600ULL);
        mis_code.emit32(encode_amo(0x02U, false, false, 0, 11, 3U, 10));
        mis_code.emit32(encode_amo(0x00U, false, false, 12, 11, 2U, 10));

        h.cpu.pc = kDramBase + 0x600ULL;
        h.cpu.gpr[11] = target_va + 4ULL;  // Misaligned for .D (8-byte).
        IrBlock lr_mis_tb = h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc);
        prism::run_ir_block(lr_mis_tb, h.cpu, h.ir_hooks);
        EXPECT_TRUE(h.cpu.trap_pending);
        EXPECT_EQ(h.cpu.pending_trap.code,
                  static_cast<uint64_t>(ExceptionCode::LoadAddressMisaligned));
        EXPECT_EQ(h.cpu.pending_trap.tval, target_va + 4ULL);

        h.cpu.trap_pending = false;
        h.cpu.pc = kDramBase + 0x604ULL;
        h.cpu.gpr[11] = target_va + 2ULL;  // Misaligned for .W (4-byte).
        IrBlock amo_mis_tb = h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc);
        prism::run_ir_block(amo_mis_tb, h.cpu, h.ir_hooks);
        EXPECT_TRUE(h.cpu.trap_pending);
        EXPECT_EQ(h.cpu.pending_trap.code,
                  static_cast<uint64_t>(ExceptionCode::StoreAmoAddressMisaligned));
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
    map_sv39_4k(h.bus, l2_pt, l1_pt, l0_pt, s_code_va, s_code_va,
                kPteV | kPteR | kPteW | kPteX | kPteA | kPteD);
    map_sv39_4k(h.bus, l2_pt, l1_pt, l0_pt, u_code_va, u_code_va,
                kPteV | kPteR | kPteW | kPteX | kPteU | kPteA | kPteD);

    // Build M-mode -> S-mode -> U-mode privilege transitions + CSR/SFENCE/FENCE.I/WFI sequence.
    CodeStreamWriter code(h.bus, s_code_va);
    // 0x8000_0000: csrrw x10, mscratch, x11 (writes 0x1234, returns old 0 -> ends TB)
    code.emit32(encode_csrrw(10, prism::csr::kMscratch, 11));
    // 0x8000_0004: csrrw x0, satp, x12 (context change -> flushes SoftTLB/vaddr cache, budget=0)
    code.emit32(encode_csrrw(0, prism::csr::kSatp, 12));
    // 0x8000_0008: csrrw x0, mepc, x13
    code.emit32(encode_csrrw(0, prism::csr::kMepc, 13));
    // 0x8000_000c: csrrs x0, mstatus, x14 (set MPP = Supervisor, MPIE = 1)
    code.emit32(encode_csrrs(0, prism::csr::kMstatus, 14));
    // 0x8000_0010: mret (drops to S-mode at 0x8000_0014)
    code.emit32(0x30200073U);
    // 0x8000_0014 (in S-mode): sfence.vma x15, x0 (vaddr flush)
    code.emit32(encode_sfence_vma(15, 0));
    // 0x8000_0018 (in S-mode): fence.i
    code.emit32(0x0000100FU);
    // 0x8000_001c (in S-mode): wfi
    code.emit32(0x10500073U);
    // 0x8000_0020 (in S-mode): csrrw x0, sepc, x16
    code.emit32(encode_csrrw(0, prism::csr::kSepc, 16));
    // 0x8000_0024 (in S-mode): sret (drops to U-mode at 0x8000_1000 since SPP == 0)
    code.emit32(0x10200073U);

    // 0x8000_1000 (in U-mode): sfence.vma x0, x0 (illegal in U-mode!)
    const uint32_t sfence_all = encode_sfence_vma(0, 0);
    ASSERT_TRUE(h.bus.write_phys(u_code_va, 4, sfence_all));

    h.cpu.pc = kDramBase;
    h.cpu.gpr[11] = 0x1234ULL;
    h.cpu.gpr[12] = make_sv39_satp(l2_pt);
    h.cpu.gpr[13] = s_code_va + 0x14ULL;
    h.cpu.gpr[14] = (1ULL << prism::csr::kMstatusMppShift) | prism::csr::kMstatusMpie;
    h.cpu.gpr[15] = s_code_va;
    h.cpu.gpr[16] = u_code_va;

    // Step 1: csrrw x10, mscratch, x11
    h.cpu.exec_budget = 100;
    h.step_one_tb();
    EXPECT_EQ(h.cpu.gpr[10], 0ULL);
    EXPECT_EQ(h.csrs.read(prism::csr::kMscratch, h.cpu).value, 0x1234ULL);
    EXPECT_EQ(h.cpu.exec_budget, 100ULL);  // Non-context CSR write preserves budget.

    // Step 2: csrrw x0, satp, x12 -> context change flushes vaddr cache and zeros exec_budget.
    const int flushes_before_satp = h.vaddr_cache_flushes;
    h.cpu.exec_budget = 100;
    h.step_one_tb();
    EXPECT_EQ(h.vaddr_cache_flushes, flushes_before_satp + 1);
    EXPECT_EQ(h.cpu.exec_budget, 0ULL);

    // Step 3 & 4: write mepc and mstatus
    h.step_one_tb();
    h.cpu.exec_budget = 100;
    h.step_one_tb();
    EXPECT_EQ(h.cpu.exec_budget, 0ULL);  // mstatus is context-changing.

    // Step 5: mret -> S-mode at 0x8000_0014, flushes vaddr cache, zeros exec_budget.
    const int flushes_before_mret = h.vaddr_cache_flushes;
    h.cpu.exec_budget = 100;
    h.step_one_tb();
    EXPECT_EQ(h.cpu.priv, PrivMode::Supervisor);
    EXPECT_EQ(h.cpu.pc, kDramBase + 0x14ULL);
    EXPECT_EQ(h.vaddr_cache_flushes, flushes_before_mret + 1);
    EXPECT_EQ(h.cpu.exec_budget, 0ULL);

    // Step 6: sfence.vma x15, x0 -> flushes vaddr from SoftTlb + vaddr cache, zeros exec_budget.
    uint8_t dummy_page[prism::kPageSize]{};
    h.tlb.install_read(kDramBase, dummy_page);
    EXPECT_EQ(h.tlb.entry_for(kDramBase).read_tag, kDramBase);
    const int flushes_before_sfence = h.vaddr_cache_flushes;
    h.cpu.exec_budget = 100;
    h.step_one_tb();
    EXPECT_EQ(h.tlb.entry_for(kDramBase).read_tag, prism::kInvalidTlbTag);
    EXPECT_EQ(h.vaddr_cache_flushes, flushes_before_sfence + 1);
    EXPECT_EQ(h.cpu.exec_budget, 0ULL);

    // Step 7: fence.i -> invokes on_flush_all_tbs, zeros exec_budget.
    h.cpu.exec_budget = 100;
    h.step_one_tb();
    EXPECT_EQ(h.all_tb_flushes, 1);
    EXPECT_EQ(h.cpu.exec_budget, 0ULL);

    // Step 8: wfi -> sets wfi_requested, zeros exec_budget.
    h.cpu.exec_budget = 100;
    h.step_one_tb();
    EXPECT_TRUE(h.env.wfi_requested);
    EXPECT_EQ(h.cpu.exec_budget, 0ULL);

    // Step 9 & 10: csrrw sepc + sret -> drops to U-mode at 0x8000_1000.
    h.step_one_tb();
    h.cpu.exec_budget = 100;
    h.step_one_tb();
    EXPECT_EQ(h.cpu.priv, PrivMode::User);
    EXPECT_EQ(h.cpu.pc, u_code_va);
    EXPECT_EQ(h.cpu.exec_budget, 0ULL);

    // Step 11: sfence.vma in U-mode -> IllegalInstruction with mtval == raw encoding.
    IrBlock illegal_sfence = h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc);
    prism::run_ir_block(illegal_sfence, h.cpu, h.ir_hooks);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::IllegalInstruction));
    EXPECT_EQ(h.cpu.pending_trap.tval, sfence_all);

    // Additional privilege-trap checks in S-mode (`TVM`, `TSR`, `TW`) & RO CSR write fault.
    h.cpu.trap_pending = false;
    h.cpu.priv = PrivMode::Machine;
    bool ctx_changed = false;
    const uint64_t trap_bits =
        prism::csr::kMstatusTvm | prism::csr::kMstatusTsr | prism::csr::kMstatusTw;
    ASSERT_TRUE(
        h.csrs.write(prism::csr::kMstatus, h.cpu, h.csrs.mstatus() | trap_bits, ctx_changed));
    h.cpu.priv = PrivMode::Supervisor;

    // TVM traps SFENCE.VMA in S-mode.
    ASSERT_TRUE(h.bus.write_phys(kDramBase + 0x100ULL, 4, sfence_all));
    h.cpu.pc = kDramBase + 0x100ULL;
    prism::run_ir_block(h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu,
                        h.ir_hooks);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::IllegalInstruction));
    EXPECT_EQ(h.cpu.pending_trap.tval, sfence_all);

    // TSR traps SRET in S-mode.
    h.cpu.trap_pending = false;
    ASSERT_TRUE(h.bus.write_phys(kDramBase + 0x104ULL, 4, 0x10200073U));
    h.cpu.pc = kDramBase + 0x104ULL;
    prism::run_ir_block(h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu,
                        h.ir_hooks);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::IllegalInstruction));
    EXPECT_EQ(h.cpu.pending_trap.tval, 0x10200073U);

    // TW traps WFI in S-mode.
    h.cpu.trap_pending = false;
    h.env.wfi_requested = false;
    ASSERT_TRUE(h.bus.write_phys(kDramBase + 0x108ULL, 4, 0x10500073U));
    h.cpu.pc = kDramBase + 0x108ULL;
    prism::run_ir_block(h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu,
                        h.ir_hooks);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_FALSE(h.env.wfi_requested);
    EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::IllegalInstruction));
    EXPECT_EQ(h.cpu.pending_trap.tval, 0x10500073U);

    // Writing read-only CSR (`mhartid` from M-mode) traps with IllegalInstruction and `tval ==
    // raw`.
    h.cpu.trap_pending = false;
    h.cpu.priv = PrivMode::Machine;
    const uint32_t ro_csr_write = encode_csrrw(10, prism::csr::kMhartid, 11);
    ASSERT_TRUE(h.bus.write_phys(kDramBase + 0x10CULL, 4, ro_csr_write));
    h.cpu.pc = kDramBase + 0x10CULL;
    prism::run_ir_block(h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu,
                        h.ir_hooks);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::IllegalInstruction));
    EXPECT_EQ(h.cpu.pending_trap.tval, ro_csr_write);
}

TEST(TranslatorTbTest, SlowMemoryHelpersAndMmioPrecision) {
    TestHarness h;
    MockMmioDevice mmio;
    constexpr uint64_t kMmioBase = 0x1000'0000ULL;
    h.bus.register_mmio(kMmioBase, 0x1000ULL, &mmio);

    // Load from MMIO and store back via `GuestLoad`/`GuestStore` backed by slow helpers.
    CodeStreamWriter code(h.bus, kDramBase);
    code.emit32(encode_i(0, 10, 2U, 11, 0x03U));  // lw x11, 0(x10) (sign-extended!)
    code.emit32(encode_s(8, 12, 10, 3U, 0x23U));  // sd x12, 8(x10)
    code.emit32(encode_i(0, 15, 3U, 14, 0x03U));  // ld x14, 0(x15) (unmapped fault!)

    h.cpu.pc = kDramBase;
    h.cpu.gpr[10] = kMmioBase;
    h.cpu.gpr[12] = 0xDEAD'BEEF'CAFE'BABEULL;
    h.cpu.gpr[14] = 0x12345678ULL;
    h.cpu.gpr[15] = 0x4000'0000ULL;  // Unmapped physical address.

    IrBlock block = h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc);
    prism::run_ir_block(block, h.cpu, h.ir_hooks);

    // First two instructions succeeded (observing MMIO + incrementing tlb_misses);
    // third instruction faulted with exact pc and instret == 2.
    EXPECT_EQ(h.cpu.gpr[11], 0x0000'0000'5566'7788ULL);
    EXPECT_EQ(mmio.reg_value, 0xDEAD'BEEF'CAFE'BABEULL);
    EXPECT_EQ(mmio.last_write_offset, 8ULL);
    EXPECT_EQ(mmio.last_write_size, 8U);
    EXPECT_EQ(h.stats.tlb_misses, 3ULL);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LoadAccessFault));
    EXPECT_EQ(h.cpu.pending_trap.tval, 0x4000'0000ULL);
    EXPECT_EQ(h.cpu.pc, kDramBase + 8ULL);
    EXPECT_EQ(h.cpu.instret, 2ULL);
    EXPECT_EQ(h.cpu.gpr[14], 0x12345678ULL);
}

TEST(TranslatorTbTest, InstretCsrReadsAccurateMidBlock) {
    TestHarness h;
    CodeStreamWriter code(h.bus, kDramBase);
    code.emit16(encode_c_li(10, 1));                          // +0 (insns=0)
    code.emit16(encode_c_li(11, 2));                          // +2 (insns=1)
    code.emit32(encode_csrrs(12, prism::csr::kInstret, 0));   // +4 (insns=2) -> should read 12
    code.emit32(encode_csrrwi(0, prism::csr::kMinstret, 7));  // +8 (insns=3) -> sets minstret=7

    h.cpu.pc = kDramBase;
    h.cpu.instret = 10ULL;
    h.step_one_tb();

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
        code.emit32(encode_i(10, 0, 0U, 5, 0x13U));  // addi x5, x0, 10
        code.emit32(encode_i(20, 5, 0U, 6, 0x13U));  // addi x6, x5, 20
        code.emit32(encode_i(5, 6, 0U, 7, 0x13U));   // addi x7, x6, 5
        code.emit32(encode_i(7, 7, 0U, 8, 0x13U));   // addi x8, x7, 7

        h.cpu.pc = kDramBase;
        IrBlock tb1 = small_tb.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc);
        EXPECT_EQ(tb1.guest_insn_count, 2U);
        ASSERT_FALSE(tb1.insts.empty());
        EXPECT_EQ(tb1.insts.back().op, IrOp::ExitDirect);
        EXPECT_EQ(tb1.insts.back().imm, kDramBase + 8ULL);
        prism::run_ir_block(tb1, h.cpu, h.ir_hooks);
        EXPECT_EQ(h.cpu.instret, 2ULL);

        IrBlock tb2 = small_tb.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc);
        EXPECT_EQ(tb2.guest_insn_count, 2U);
        prism::run_ir_block(tb2, h.cpu, h.ir_hooks);
        EXPECT_EQ(h.cpu.gpr[8], 42ULL);
        EXPECT_EQ(h.cpu.instret, 4ULL);
    }

    // 2. Non-first instruction fetch fault ends TB cleanly without speculative trap.
    {
        TestHarness h;
        const uint64_t near_end = kDramBase + kDramSize - 2ULL;
        ASSERT_TRUE(
            h.bus.write_phys(near_end, 2, 0x0001U));  // c.nop right before unmapped DRAM end

        IrBlock ok_tb = h.translator.translate_block(h.cpu, h.csrs, h.mmu, near_end);
        EXPECT_FALSE(h.cpu.trap_pending);
        EXPECT_EQ(ok_tb.guest_insn_count, 1U);
        ASSERT_FALSE(ok_tb.insts.empty());
        EXPECT_EQ(ok_tb.insts.back().op, IrOp::ExitDirect);
        EXPECT_EQ(ok_tb.insts.back().imm, near_end + 2ULL);

        h.cpu.pc = near_end;
        prism::run_ir_block(ok_tb, h.cpu, h.ir_hooks);
        EXPECT_FALSE(h.cpu.trap_pending);
        EXPECT_EQ(h.cpu.pc, near_end + 2ULL);
        EXPECT_EQ(h.cpu.instret, 1ULL);

        // Next TB starting at unmapped `near_end + 2` raises InstructionAccessFault.
        IrBlock fault_tb = h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc);
        EXPECT_FALSE(h.cpu.trap_pending);
        prism::run_ir_block(fault_tb, h.cpu, h.ir_hooks);
        EXPECT_TRUE(h.cpu.trap_pending);
        EXPECT_EQ(h.cpu.pending_trap.code,
                  static_cast<uint64_t>(ExceptionCode::InstructionAccessFault));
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

        map_sv39_4k(h.bus, l2_pt, l1_pt, l0_pt, code_va, code_va,
                    kPteV | kPteR | kPteW | kPteX | kPteA | kPteD);
        map_sv39_4k(h.bus, l2_pt, l1_pt, l0_pt, ro_va, ro_va, kPteV | kPteR);  // Read-only, A=0

        bool ctx_changed = false;
        ASSERT_TRUE(h.csrs.write(prism::csr::kSatp, h.cpu, make_sv39_satp(l2_pt), ctx_changed));
        ASSERT_TRUE(h.bus.write_phys(ro_va, 8, 0x55AAULL));

        CodeStreamWriter code(h.bus, code_va);
        code.emit32(encode_amo(0x00U, false, false, 12, 11, 3U, 10));  // amoadd.d x10, x12, (x11)
        code.emit32(0x30200073U);                                      // mret (illegal in S-mode)
        code.emit32(encode_csrrs(0, prism::csr::kMie, 13));            // mie write (IRQ recheck)

        h.cpu.priv = PrivMode::Supervisor;
        h.cpu.pc = code_va;
        h.cpu.gpr[10] = 0x9999ULL;
        h.cpu.gpr[11] = ro_va;
        h.cpu.gpr[12] = 1ULL;
        prism::run_ir_block(h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu,
                            h.ir_hooks);
        EXPECT_TRUE(h.cpu.trap_pending);
        EXPECT_EQ(h.cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::StoreAmoPageFault));
        EXPECT_EQ(h.cpu.pending_trap.tval, ro_va);
        EXPECT_EQ(h.cpu.gpr[10], 0x9999ULL);

        // PTE A/D bits on `ro_va` remain clear because Store permission failed.
        const uint64_t vpn0 = (ro_va >> 12) & 0x1FFULL;
        uint64_t pte = 0;
        ASSERT_TRUE(h.bus.read_phys(l0_pt + vpn0 * 8, 8, pte));
        EXPECT_EQ(pte & (kPteA | kPteD), 0ULL);

        // MRET in S-mode raises IllegalInstruction.
        h.cpu.trap_pending = false;
        h.cpu.pc = code_va + 4ULL;
        prism::run_ir_block(h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu,
                            h.ir_hooks);
        EXPECT_TRUE(h.cpu.trap_pending);
        EXPECT_EQ(h.cpu.pending_trap.code,
                  static_cast<uint64_t>(ExceptionCode::IllegalInstruction));
        EXPECT_EQ(h.cpu.pending_trap.tval, 0x30200073U);

        // MIE write in M-mode zeroes exec_budget for dispatcher interrupt re-check.
        h.cpu.trap_pending = false;
        h.cpu.priv = PrivMode::Machine;
        h.cpu.pc = code_va + 8ULL;
        h.cpu.gpr[13] = prism::csr::kIrqMtip;
        h.cpu.exec_budget = 50ULL;
        prism::run_ir_block(h.translator.translate_block(h.cpu, h.csrs, h.mmu, h.cpu.pc), h.cpu,
                            h.ir_hooks);
        EXPECT_FALSE(h.cpu.trap_pending);
        EXPECT_EQ(h.cpu.exec_budget, 0ULL);
        EXPECT_EQ(h.csrs.mie() & prism::csr::kIrqMtip, prism::csr::kIrqMtip);
    }
}

}  // namespace
