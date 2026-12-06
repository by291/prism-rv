#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "core/cpu_state.hpp"
#include "core/isa_config.hpp"
#include "core/stats.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"

namespace {

TEST(IsaConfigTest, DefaultPhase1StringAndMisa) {
    auto cfg = prism::IsaConfig::Parse("rv64imac_zicsr_zifencei_zicntr_sstc");
    EXPECT_TRUE(cfg.Has(prism::IsaExt::I));
    EXPECT_TRUE(cfg.Has(prism::IsaExt::M));
    EXPECT_TRUE(cfg.Has(prism::IsaExt::A));
    EXPECT_TRUE(cfg.Has(prism::IsaExt::C));
    EXPECT_TRUE(cfg.Has(prism::IsaExt::ZICSR));
    EXPECT_TRUE(cfg.Has(prism::IsaExt::ZIFENCEI));
    EXPECT_TRUE(cfg.Has(prism::IsaExt::ZICNTR));
    EXPECT_TRUE(cfg.Has(prism::IsaExt::SSTC));
    EXPECT_FALSE(cfg.Has(prism::IsaExt::F));
    EXPECT_FALSE(cfg.Has(prism::IsaExt::D));
    EXPECT_FALSE(cfg.Has(prism::IsaExt::ZBB));
    EXPECT_FALSE(cfg.Has(prism::IsaExt::V));

    EXPECT_EQ(cfg.MisaValue() >> 62, 2ULL);  // MXL = 2 (RV64)
    EXPECT_NE(cfg.MisaValue() & (1ULL << ('I' - 'A')), 0ULL);
    EXPECT_NE(cfg.MisaValue() & (1ULL << ('M' - 'A')), 0ULL);
    EXPECT_NE(cfg.MisaValue() & (1ULL << ('A' - 'A')), 0ULL);
    EXPECT_NE(cfg.MisaValue() & (1ULL << ('C' - 'A')), 0ULL);
    EXPECT_NE(cfg.MisaValue() & (1ULL << ('S' - 'A')), 0ULL);
    EXPECT_NE(cfg.MisaValue() & (1ULL << ('U' - 'A')), 0ULL);
    EXPECT_EQ(cfg.MisaValue() & (1ULL << ('F' - 'A')), 0ULL);
}

TEST(IsaConfigTest, MinimalBaseGExtensionAndToggling) {
    auto base = prism::IsaConfig::Parse("rv64i");
    EXPECT_TRUE(base.Has(prism::IsaExt::I));
    EXPECT_FALSE(base.Has(prism::IsaExt::M));
    EXPECT_FALSE(base.Has(prism::IsaExt::C));
    EXPECT_FALSE(base.Has(prism::IsaExt::ZICSR));
    EXPECT_EQ(base.MisaValue() >> 62, 2ULL);

    auto g_cfg = prism::IsaConfig::Parse("RV64GC_Zbb_V");
    EXPECT_TRUE(g_cfg.Has(prism::IsaExt::I));
    EXPECT_TRUE(g_cfg.Has(prism::IsaExt::M));
    EXPECT_TRUE(g_cfg.Has(prism::IsaExt::A));
    EXPECT_TRUE(g_cfg.Has(prism::IsaExt::F));
    EXPECT_TRUE(g_cfg.Has(prism::IsaExt::D));
    EXPECT_TRUE(g_cfg.Has(prism::IsaExt::ZICSR));
    EXPECT_TRUE(g_cfg.Has(prism::IsaExt::ZIFENCEI));
    EXPECT_TRUE(g_cfg.Has(prism::IsaExt::C));
    EXPECT_TRUE(g_cfg.Has(prism::IsaExt::ZBB));
    EXPECT_TRUE(g_cfg.Has(prism::IsaExt::V));
    EXPECT_NE(g_cfg.MisaValue() & (1ULL << ('F' - 'A')), 0ULL);
    EXPECT_NE(g_cfg.MisaValue() & (1ULL << ('D' - 'A')), 0ULL);
    EXPECT_NE(g_cfg.MisaValue() & (1ULL << ('V' - 'A')), 0ULL);

    g_cfg.Set(prism::IsaExt::M, false);
    EXPECT_FALSE(g_cfg.Has(prism::IsaExt::M));
    EXPECT_EQ(g_cfg.MisaValue() & (1ULL << ('M' - 'A')), 0ULL);

    auto canonical_v = prism::IsaConfig::Parse("rv64gcv_zbb");
    EXPECT_TRUE(canonical_v.Has(prism::IsaExt::V));
    EXPECT_TRUE(canonical_v.Has(prism::IsaExt::ZBB));
}

TEST(IsaConfigTest, RejectsInvalidIsaStrings) {
    EXPECT_THROW(prism::IsaConfig::Parse(""), std::invalid_argument);
    EXPECT_THROW(prism::IsaConfig::Parse("rv32imac"), std::invalid_argument);
    EXPECT_THROW(prism::IsaConfig::Parse("rv64"), std::invalid_argument);
    EXPECT_THROW(prism::IsaConfig::Parse("rv64m"), std::invalid_argument);
    EXPECT_THROW(prism::IsaConfig::Parse("rv64imac_"), std::invalid_argument);
    EXPECT_THROW(prism::IsaConfig::Parse("rv64imac_zunknown"), std::invalid_argument);
}

TEST(CpuStateTest, StandardLayoutForJitOffsets) {
    static_assert(std::is_standard_layout_v<prism::CpuState>);
    static_assert(std::is_trivially_copyable_v<prism::CpuState>);
    static_assert(std::is_standard_layout_v<prism::TrapCause>);

    EXPECT_EQ(offsetof(prism::CpuState, gpr), 0U);
    EXPECT_EQ(offsetof(prism::CpuState, pc), 32U * sizeof(uint64_t));

    // Every 64-bit / pointer field must remain 8-byte aligned and within ARM64's 32 KiB
    // scaled immediate range so single-instruction [x19, #offset] loads/stores work.
    EXPECT_EQ(offsetof(prism::CpuState, exec_budget) % 8, 0U);
    EXPECT_EQ(offsetof(prism::CpuState, instret) % 8, 0U);
    EXPECT_EQ(offsetof(prism::CpuState, mhartid) % 8, 0U);
    EXPECT_EQ(offsetof(prism::CpuState, reservation_paddr) % 8, 0U);
    EXPECT_EQ(offsetof(prism::CpuState, pending_trap) % 8, 0U);
    EXPECT_EQ(offsetof(prism::CpuState, tlb_ptr) % 8, 0U);
    EXPECT_EQ(offsetof(prism::CpuState, jump_cache_ptr) % 8, 0U);
    EXPECT_EQ(offsetof(prism::CpuState, machine_ptr) % 8, 0U);
    EXPECT_EQ(offsetof(prism::CpuState, exit_reason) % 8, 0U);
    EXPECT_EQ(offsetof(prism::CpuState, exit_slot_addr) % 8, 0U);
    EXPECT_EQ(offsetof(prism::CpuState, next_pc) % 8, 0U);
    EXPECT_EQ(offsetof(prism::CpuState, tlb_hits) % 8, 0U);
    EXPECT_EQ(offsetof(prism::CpuState, indirect_cache_hits) % 8, 0U);
    EXPECT_LT(sizeof(prism::CpuState), 4096U);

    prism::CpuState cpu{};
    EXPECT_EQ(cpu.priv, prism::PrivMode::MACHINE);
    EXPECT_FALSE(cpu.trap_pending);
    EXPECT_FALSE(cpu.reservation_valid);
    EXPECT_EQ(cpu.tlb_ptr, nullptr);
    EXPECT_EQ(cpu.jump_cache_ptr, nullptr);
    EXPECT_EQ(cpu.machine_ptr, nullptr);
}

TEST(TrapCauseTest, RiscvSpecCodesAndEncoding) {
    EXPECT_EQ(static_cast<uint64_t>(prism::PrivMode::USER), 0U);
    EXPECT_EQ(static_cast<uint64_t>(prism::PrivMode::SUPERVISOR), 1U);
    EXPECT_EQ(static_cast<uint64_t>(prism::PrivMode::MACHINE), 3U);

    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::ILLEGAL_INSTRUCTION), 2U);
    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::ENVIRONMENT_CALL_FROM_U), 8U);
    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::ENVIRONMENT_CALL_FROM_S), 9U);
    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::ENVIRONMENT_CALL_FROM_M), 11U);
    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::INSTRUCTION_PAGE_FAULT), 12U);
    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::LOAD_PAGE_FAULT), 13U);
    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::STORE_AMO_PAGE_FAULT), 15U);

    EXPECT_EQ(static_cast<uint64_t>(prism::InterruptCode::SUPERVISOR_SOFTWARE), 1U);
    EXPECT_EQ(static_cast<uint64_t>(prism::InterruptCode::MACHINE_SOFTWARE), 3U);
    EXPECT_EQ(static_cast<uint64_t>(prism::InterruptCode::SUPERVISOR_TIMER), 5U);
    EXPECT_EQ(static_cast<uint64_t>(prism::InterruptCode::MACHINE_TIMER), 7U);
    EXPECT_EQ(static_cast<uint64_t>(prism::InterruptCode::SUPERVISOR_EXTERNAL), 9U);
    EXPECT_EQ(static_cast<uint64_t>(prism::InterruptCode::MACHINE_EXTERNAL), 11U);

    const auto exc =
        prism::TrapCause::Exception(prism::ExceptionCode::LOAD_PAGE_FAULT, 0xdeadbeefULL);
    EXPECT_FALSE(exc.is_interrupt);
    EXPECT_EQ(exc.code, 13ULL);
    EXPECT_EQ(exc.tval, 0xdeadbeefULL);
    EXPECT_EQ(exc.EncodedCause(), 13ULL);

    const auto irq = prism::TrapCause::Interrupt(prism::InterruptCode::SUPERVISOR_TIMER);
    EXPECT_TRUE(irq.is_interrupt);
    EXPECT_EQ(irq.code, 5ULL);
    EXPECT_EQ(irq.tval, 0ULL);
    EXPECT_EQ(irq.EncodedCause(), (1ULL << 63) | 5ULL);
}

TEST(ExecStatsTest, DefaultZeroedAndHitRate) {
    prism::ExecStats stats{};
    EXPECT_EQ(stats.guest_insns, 0ULL);
    EXPECT_EQ(stats.tbs_compiled, 0ULL);
    EXPECT_DOUBLE_EQ(stats.TlbHitRate(), 0.0);

    stats.tlb_hits = 95;
    stats.tlb_misses = 5;
    EXPECT_DOUBLE_EQ(stats.TlbHitRate(), 0.95);

    stats.Reset();
    EXPECT_EQ(stats.tlb_hits, 0ULL);
    EXPECT_EQ(stats.tlb_misses, 0ULL);
}

}  // namespace
