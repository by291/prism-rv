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
    auto cfg = prism::IsaConfig::parse("rv64imac_zicsr_zifencei_zicntr_sstc");
    EXPECT_TRUE(cfg.has(prism::IsaExt::I));
    EXPECT_TRUE(cfg.has(prism::IsaExt::M));
    EXPECT_TRUE(cfg.has(prism::IsaExt::A));
    EXPECT_TRUE(cfg.has(prism::IsaExt::C));
    EXPECT_TRUE(cfg.has(prism::IsaExt::Zicsr));
    EXPECT_TRUE(cfg.has(prism::IsaExt::Zifencei));
    EXPECT_TRUE(cfg.has(prism::IsaExt::Zicntr));
    EXPECT_TRUE(cfg.has(prism::IsaExt::Sstc));
    EXPECT_FALSE(cfg.has(prism::IsaExt::F));
    EXPECT_FALSE(cfg.has(prism::IsaExt::D));
    EXPECT_FALSE(cfg.has(prism::IsaExt::Zbb));
    EXPECT_FALSE(cfg.has(prism::IsaExt::V));

    EXPECT_EQ(cfg.misa_value() >> 62, 2ULL);  // MXL = 2 (RV64)
    EXPECT_NE(cfg.misa_value() & (1ULL << ('I' - 'A')), 0ULL);
    EXPECT_NE(cfg.misa_value() & (1ULL << ('M' - 'A')), 0ULL);
    EXPECT_NE(cfg.misa_value() & (1ULL << ('A' - 'A')), 0ULL);
    EXPECT_NE(cfg.misa_value() & (1ULL << ('C' - 'A')), 0ULL);
    EXPECT_NE(cfg.misa_value() & (1ULL << ('S' - 'A')), 0ULL);
    EXPECT_NE(cfg.misa_value() & (1ULL << ('U' - 'A')), 0ULL);
    EXPECT_EQ(cfg.misa_value() & (1ULL << ('F' - 'A')), 0ULL);
}

TEST(IsaConfigTest, MinimalBaseGExtensionAndToggling) {
    auto base = prism::IsaConfig::parse("rv64i");
    EXPECT_TRUE(base.has(prism::IsaExt::I));
    EXPECT_FALSE(base.has(prism::IsaExt::M));
    EXPECT_FALSE(base.has(prism::IsaExt::C));
    EXPECT_FALSE(base.has(prism::IsaExt::Zicsr));
    EXPECT_EQ(base.misa_value() >> 62, 2ULL);

    auto g_cfg = prism::IsaConfig::parse("RV64GC_Zbb_V");
    EXPECT_TRUE(g_cfg.has(prism::IsaExt::I));
    EXPECT_TRUE(g_cfg.has(prism::IsaExt::M));
    EXPECT_TRUE(g_cfg.has(prism::IsaExt::A));
    EXPECT_TRUE(g_cfg.has(prism::IsaExt::F));
    EXPECT_TRUE(g_cfg.has(prism::IsaExt::D));
    EXPECT_TRUE(g_cfg.has(prism::IsaExt::Zicsr));
    EXPECT_TRUE(g_cfg.has(prism::IsaExt::Zifencei));
    EXPECT_TRUE(g_cfg.has(prism::IsaExt::C));
    EXPECT_TRUE(g_cfg.has(prism::IsaExt::Zbb));
    EXPECT_TRUE(g_cfg.has(prism::IsaExt::V));
    EXPECT_NE(g_cfg.misa_value() & (1ULL << ('F' - 'A')), 0ULL);
    EXPECT_NE(g_cfg.misa_value() & (1ULL << ('D' - 'A')), 0ULL);
    EXPECT_NE(g_cfg.misa_value() & (1ULL << ('V' - 'A')), 0ULL);

    g_cfg.set(prism::IsaExt::M, false);
    EXPECT_FALSE(g_cfg.has(prism::IsaExt::M));
    EXPECT_EQ(g_cfg.misa_value() & (1ULL << ('M' - 'A')), 0ULL);

    auto canonical_v = prism::IsaConfig::parse("rv64gcv_zbb");
    EXPECT_TRUE(canonical_v.has(prism::IsaExt::V));
    EXPECT_TRUE(canonical_v.has(prism::IsaExt::Zbb));
}

TEST(IsaConfigTest, RejectsInvalidIsaStrings) {
    EXPECT_THROW(prism::IsaConfig::parse(""), std::invalid_argument);
    EXPECT_THROW(prism::IsaConfig::parse("rv32imac"), std::invalid_argument);
    EXPECT_THROW(prism::IsaConfig::parse("rv64"), std::invalid_argument);
    EXPECT_THROW(prism::IsaConfig::parse("rv64m"), std::invalid_argument);
    EXPECT_THROW(prism::IsaConfig::parse("rv64imac_"), std::invalid_argument);
    EXPECT_THROW(prism::IsaConfig::parse("rv64imac_zunknown"), std::invalid_argument);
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
    EXPECT_EQ(cpu.priv, prism::PrivMode::Machine);
    EXPECT_FALSE(cpu.trap_pending);
    EXPECT_FALSE(cpu.reservation_valid);
    EXPECT_EQ(cpu.tlb_ptr, nullptr);
    EXPECT_EQ(cpu.jump_cache_ptr, nullptr);
    EXPECT_EQ(cpu.machine_ptr, nullptr);
}

TEST(TrapCauseTest, RiscvSpecCodesAndEncoding) {
    EXPECT_EQ(static_cast<uint64_t>(prism::PrivMode::User), 0U);
    EXPECT_EQ(static_cast<uint64_t>(prism::PrivMode::Supervisor), 1U);
    EXPECT_EQ(static_cast<uint64_t>(prism::PrivMode::Machine), 3U);

    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::IllegalInstruction), 2U);
    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::EnvironmentCallFromU), 8U);
    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::EnvironmentCallFromS), 9U);
    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::EnvironmentCallFromM), 11U);
    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::InstructionPageFault), 12U);
    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::LoadPageFault), 13U);
    EXPECT_EQ(static_cast<uint64_t>(prism::ExceptionCode::StoreAmoPageFault), 15U);

    EXPECT_EQ(static_cast<uint64_t>(prism::InterruptCode::SupervisorSoftware), 1U);
    EXPECT_EQ(static_cast<uint64_t>(prism::InterruptCode::MachineSoftware), 3U);
    EXPECT_EQ(static_cast<uint64_t>(prism::InterruptCode::SupervisorTimer), 5U);
    EXPECT_EQ(static_cast<uint64_t>(prism::InterruptCode::MachineTimer), 7U);
    EXPECT_EQ(static_cast<uint64_t>(prism::InterruptCode::SupervisorExternal), 9U);
    EXPECT_EQ(static_cast<uint64_t>(prism::InterruptCode::MachineExternal), 11U);

    const auto exc =
        prism::TrapCause::exception(prism::ExceptionCode::LoadPageFault, 0xdeadbeefULL);
    EXPECT_FALSE(exc.is_interrupt);
    EXPECT_EQ(exc.code, 13ULL);
    EXPECT_EQ(exc.tval, 0xdeadbeefULL);
    EXPECT_EQ(exc.encoded_cause(), 13ULL);

    const auto irq = prism::TrapCause::interrupt(prism::InterruptCode::SupervisorTimer);
    EXPECT_TRUE(irq.is_interrupt);
    EXPECT_EQ(irq.code, 5ULL);
    EXPECT_EQ(irq.tval, 0ULL);
    EXPECT_EQ(irq.encoded_cause(), (1ULL << 63) | 5ULL);
}

TEST(ExecStatsTest, DefaultZeroedAndHitRate) {
    prism::ExecStats stats{};
    EXPECT_EQ(stats.guest_insns, 0ULL);
    EXPECT_EQ(stats.tbs_compiled, 0ULL);
    EXPECT_DOUBLE_EQ(stats.tlb_hit_rate(), 0.0);

    stats.tlb_hits = 95;
    stats.tlb_misses = 5;
    EXPECT_DOUBLE_EQ(stats.tlb_hit_rate(), 0.95);

    stats.reset();
    EXPECT_EQ(stats.tlb_hits, 0ULL);
    EXPECT_EQ(stats.tlb_misses, 0ULL);
}

}  // namespace
