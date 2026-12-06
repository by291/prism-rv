// =============================================================================
// tests/unit/test_csr_trap.cpp — Unit Tests for CSR Bank & Trap Transitions
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"

namespace {

using prism::CpuState;
using prism::CsrBank;
using prism::CsrDescriptor;
using prism::ExceptionCode;
using prism::InterruptCode;
using prism::IsaConfig;
using prism::IsaExt;
using prism::PrivMode;
using prism::TrapCause;

// Canonical Phase 1 ISA configuration matching `xv6-riscv` + `riscv-tests`.
IsaConfig make_phase1_isa() {
    return IsaConfig::parse("rv64imac_zicsr_zifencei_zicntr_sstc");
}

TEST(CsrTrapTest, MisaIsReadOnlyAndWritesAreSilentlyIgnored) {
    const IsaConfig isa = make_phase1_isa();
    CsrBank csrs(isa);
    CpuState cpu{};
    cpu.priv = PrivMode::Machine;

    const auto initial = csrs.read(prism::csr::kMisa, cpu);
    ASSERT_TRUE(initial.ok);
    EXPECT_EQ(initial.value, isa.misa_value());

    // Per RISC-V Privileged Spec §3.1.1, `misa` is WARL and read-only in Phase 1:
    // M-mode writes do not trap and leave `misa` unchanged.
    bool context_changed = true;
    EXPECT_TRUE(csrs.write(prism::csr::kMisa, cpu, 0ULL, context_changed));
    EXPECT_FALSE(context_changed);
    EXPECT_EQ(csrs.read(prism::csr::kMisa, cpu).value, isa.misa_value());

    // Lower privilege modes cannot access `misa`.
    cpu.priv = PrivMode::Supervisor;
    EXPECT_FALSE(csrs.read(prism::csr::kMisa, cpu).ok);
    EXPECT_FALSE(csrs.write(prism::csr::kMisa, cpu, 0ULL, context_changed));
}

TEST(CsrTrapTest, SstatusViewsAndMasksArchitecturalSubsetOfMstatus) {
    const IsaConfig isa = make_phase1_isa();
    CsrBank csrs(isa);
    CpuState cpu{};
    cpu.priv = PrivMode::Machine;

    // RV64 reset state fixes `UXL = 2` ([33:32]) and `SXL = 2` ([35:34]).
    const auto mstatus_init = csrs.read(prism::csr::kMstatus, cpu);
    ASSERT_TRUE(mstatus_init.ok);
    EXPECT_EQ((mstatus_init.value >> 32) & 0x3ULL, 2ULL);
    EXPECT_EQ((mstatus_init.value >> 34) & 0x3ULL, 2ULL);

    // Set M-mode-only fields (`MIE`, `MPIE`, `MPP = S`, `MPRV`, `TVM`, `TW`, `TSR`)
    // and verify `sstatus` hides them while exposing `UXL = 2`.
    bool context_changed = false;
    const uint64_t m_bits = prism::csr::kMstatusMie | prism::csr::kMstatusMpie |
                            (uint64_t{1} << prism::csr::kMstatusMppShift) |
                            prism::csr::kMstatusMprv | prism::csr::kMstatusTvm |
                            prism::csr::kMstatusTw | prism::csr::kMstatusTsr;
    ASSERT_TRUE(csrs.write(prism::csr::kMstatus, cpu, m_bits, context_changed));
    EXPECT_TRUE(context_changed);

    cpu.priv = PrivMode::Supervisor;
    const auto sstatus_before = csrs.read(prism::csr::kSstatus, cpu);
    ASSERT_TRUE(sstatus_before.ok);
    EXPECT_EQ(sstatus_before.value, uint64_t{2} << 32);

    // Writing all 1s to `sstatus` must update only `SIE`, `SPIE`, `SPP`, `SUM`, `MXR`,
    // preserving `UXL = 2` and all M-mode-only `mstatus` bits.
    context_changed = false;
    ASSERT_TRUE(csrs.write(prism::csr::kSstatus, cpu, ~uint64_t{0}, context_changed));
    EXPECT_TRUE(context_changed);

    const uint64_t expected_sstatus = prism::csr::kSstatusSie | prism::csr::kSstatusSpie |
                                      prism::csr::kSstatusSpp | prism::csr::kSstatusSum |
                                      prism::csr::kSstatusMxr | (uint64_t{2} << 32);
    EXPECT_EQ(csrs.read(prism::csr::kSstatus, cpu).value, expected_sstatus);

    cpu.priv = PrivMode::Machine;
    const uint64_t mstatus_after = csrs.read(prism::csr::kMstatus, cpu).value;
    EXPECT_EQ(mstatus_after & m_bits, m_bits);
    EXPECT_EQ((mstatus_after >> 34) & 0x3ULL, 2ULL);

    // Writing reserved `MPP = 2` must not leave `MPP == 2` in `mstatus` (WARL).
    ASSERT_TRUE(csrs.write(prism::csr::kMstatus, cpu, uint64_t{2} << prism::csr::kMstatusMppShift,
                           context_changed));
    EXPECT_NE((csrs.mstatus() >> prism::csr::kMstatusMppShift) & 0x3ULL, 2ULL);
}

TEST(CsrTrapTest, SstcTimerAndZicntrCounterenGating) {
    const IsaConfig isa = make_phase1_isa();
    CsrBank csrs(isa);
    CpuState cpu{};
    uint64_t mock_mtime = 500;
    csrs.set_mtime_source([&mock_mtime]() { return mock_mtime; });

    bool context_changed = false;

    // Before `menvcfg.STCE = 1`, `STIP` (bit 5) must NOT be asserted by `mtime >= stimecmp`.
    cpu.priv = PrivMode::Machine;
    ASSERT_TRUE(csrs.write(prism::csr::kStimecmp, cpu, 100ULL, context_changed));
    EXPECT_TRUE(context_changed);
    EXPECT_EQ(csrs.effective_mip() & prism::csr::kIrqStip, 0ULL);

    // S-mode cannot access `stimecmp` or `time` until `menvcfg.STCE = 1` and `mcounteren.TM = 1`.
    cpu.priv = PrivMode::Supervisor;
    EXPECT_FALSE(csrs.read(prism::csr::kStimecmp, cpu).ok);
    EXPECT_FALSE(csrs.read(prism::csr::kTime, cpu).ok);

    // Enable `menvcfg.STCE = 1` in M-mode; `mtime (500) >= stimecmp (100)` asserts `STIP`.
    cpu.priv = PrivMode::Machine;
    context_changed = false;
    ASSERT_TRUE(csrs.write(prism::csr::kMenvcfg, cpu, prism::csr::kMenvcfgStce, context_changed));
    EXPECT_TRUE(context_changed);
    EXPECT_NE(csrs.effective_mip() & prism::csr::kIrqStip, 0ULL);

    // Advancing `stimecmp` past `mtime` de-asserts `STIP`.
    ASSERT_TRUE(csrs.write(prism::csr::kStimecmp, cpu, 1000ULL, context_changed));
    EXPECT_EQ(csrs.effective_mip() & prism::csr::kIrqStip, 0ULL);
    mock_mtime = 1000;
    EXPECT_NE(csrs.effective_mip() & prism::csr::kIrqStip, 0ULL);

    // Reading `time` in M-mode succeeds regardless of `mcounteren.TM`.
    const auto m_time = csrs.read(prism::csr::kTime, cpu);
    ASSERT_TRUE(m_time.ok);
    EXPECT_EQ(m_time.value, 1000ULL);

    // Enable `mcounteren.TM = 1` (bit 1); now S-mode can read `time` and `stimecmp`.
    ASSERT_TRUE(
        csrs.write(prism::csr::kMcounteren, cpu, prism::csr::kCounterenTm, context_changed));
    cpu.priv = PrivMode::Supervisor;
    const auto s_time = csrs.read(prism::csr::kTime, cpu);
    ASSERT_TRUE(s_time.ok);
    EXPECT_EQ(s_time.value, 1000ULL);
    EXPECT_TRUE(csrs.read(prism::csr::kStimecmp, cpu).ok);

    // Writing read-only `time` CSR is illegal.
    EXPECT_FALSE(csrs.write(prism::csr::kTime, cpu, 0ULL, context_changed));

    // U-mode requires BOTH `mcounteren.TM` and `scounteren.TM`.
    cpu.priv = PrivMode::User;
    EXPECT_FALSE(csrs.read(prism::csr::kTime, cpu).ok);
    cpu.priv = PrivMode::Supervisor;
    ASSERT_TRUE(
        csrs.write(prism::csr::kScounteren, cpu, prism::csr::kCounterenTm, context_changed));
    cpu.priv = PrivMode::User;
    const auto u_time = csrs.read(prism::csr::kTime, cpu);
    ASSERT_TRUE(u_time.ok);
    EXPECT_EQ(u_time.value, 1000ULL);

    // Without `Sstc`, `stimecmp` is illegal even in M-mode.
    CsrBank no_sstc_csrs(IsaConfig::parse("rv64imac_zicsr_zicntr"));
    cpu.priv = PrivMode::Machine;
    EXPECT_FALSE(no_sstc_csrs.read(prism::csr::kStimecmp, cpu).ok);
}

TEST(CsrTrapTest, ZeroDebugTriggerAndMinimalPmpStubs) {
    CsrBank csrs(make_phase1_isa());
    CpuState cpu{};
    cpu.priv = PrivMode::Machine;
    bool context_changed = false;

    // `tselect` and `tdata1` report zero hardware triggers and absorb writes without trapping.
    EXPECT_TRUE(csrs.write(prism::csr::kTselect, cpu, 0ULL, context_changed));
    EXPECT_TRUE(csrs.write(prism::csr::kTdata1, cpu, ~uint64_t{0}, context_changed));
    const auto tselect = csrs.read(prism::csr::kTselect, cpu);
    const auto tdata1 = csrs.read(prism::csr::kTdata1, cpu);
    ASSERT_TRUE(tselect.ok);
    ASSERT_TRUE(tdata1.ok);
    EXPECT_EQ(tselect.value, 0ULL);
    EXPECT_EQ(tdata1.value, 0ULL);

    // `pmpcfg0` and `pmpaddr0` store and read back cleanly in M-mode (`xv6` startup pattern).
    ASSERT_TRUE(csrs.write(prism::csr::kPmpaddr0, cpu, 0x3fffffffffffffull, context_changed));
    ASSERT_TRUE(csrs.write(prism::csr::kPmpcfg0, cpu, 0x0fULL, context_changed));
    EXPECT_EQ(csrs.read(prism::csr::kPmpaddr0, cpu).value, 0x3fffffffffffffull);
    EXPECT_EQ(csrs.read(prism::csr::kPmpcfg0, cpu).value, 0x0fULL);
    EXPECT_FALSE(context_changed);

    // Odd `pmpcfg1` does not exist on RV64; S-mode cannot read PMP CSRs.
    EXPECT_FALSE(csrs.read(0x3A1, cpu).ok);
    cpu.priv = PrivMode::Supervisor;
    EXPECT_FALSE(csrs.read(prism::csr::kPmpcfg0, cpu).ok);
    EXPECT_FALSE(csrs.read(prism::csr::kPmpaddr0, cpu).ok);
}

TEST(CsrTrapTest, DelegatedEcallAndSretTransition) {
    CsrBank csrs(make_phase1_isa());
    CpuState cpu{};
    cpu.priv = PrivMode::Machine;
    bool context_changed = false;

    // Delegate S-mode `ecall` (bit 9) to S-mode and configure vectors.
    ASSERT_TRUE(csrs.write(prism::csr::kMedeleg, cpu, uint64_t{1} << 9, context_changed));
    ASSERT_TRUE(csrs.write(prism::csr::kStvec, cpu, 0x80001000ULL, context_changed));
    ASSERT_TRUE(csrs.write(prism::csr::kMtvec, cpu, 0x80002000ULL, context_changed));
    ASSERT_TRUE(csrs.write(prism::csr::kMstatus, cpu,
                           prism::csr::kMstatusSie | prism::csr::kMstatusMprv, context_changed));

    cpu.priv = PrivMode::Supervisor;
    cpu.pc = 0x80000124ULL;
    cpu.reservation_valid = true;
    cpu.reservation_paddr = 0x80004000ULL;

    prism::take_trap(cpu, csrs, TrapCause::exception(ExceptionCode::EnvironmentCallFromS));

    EXPECT_EQ(cpu.priv, PrivMode::Supervisor);
    EXPECT_EQ(cpu.pc, 0x80001000ULL);
    EXPECT_FALSE(cpu.reservation_valid);
    EXPECT_EQ(csrs.read(prism::csr::kSepc, cpu).value, 0x80000124ULL);
    EXPECT_EQ(csrs.read(prism::csr::kScause, cpu).value, 9ULL);
    EXPECT_EQ(csrs.read(prism::csr::kStval, cpu).value, 0ULL);

    const uint64_t sstatus_in_trap = csrs.read(prism::csr::kSstatus, cpu).value;
    EXPECT_NE(sstatus_in_trap & prism::csr::kSstatusSpp, 0ULL);
    EXPECT_NE(sstatus_in_trap & prism::csr::kSstatusSpie, 0ULL);
    EXPECT_EQ(sstatus_in_trap & prism::csr::kSstatusSie, 0ULL);

    // Simulate S-mode advancing `sepc` past the `ecall` and returning via `sret`.
    ASSERT_TRUE(csrs.write(prism::csr::kSepc, cpu, 0x80000128ULL, context_changed));
    cpu.reservation_valid = true;
    ASSERT_TRUE(prism::exec_sret(cpu, csrs));

    EXPECT_EQ(cpu.pc, 0x80000128ULL);
    EXPECT_EQ(cpu.priv, PrivMode::Supervisor);
    EXPECT_FALSE(cpu.reservation_valid);

    const uint64_t sstatus_after_sret = csrs.read(prism::csr::kSstatus, cpu).value;
    EXPECT_NE(sstatus_after_sret & prism::csr::kSstatusSie, 0ULL);
    EXPECT_NE(sstatus_after_sret & prism::csr::kSstatusSpie, 0ULL);
    EXPECT_EQ(sstatus_after_sret & prism::csr::kSstatusSpp, 0ULL);
    EXPECT_EQ(csrs.mstatus() & prism::csr::kMstatusMprv, 0ULL);
}

TEST(CsrTrapTest, SretAndMretIllegalConditionsAndTvmSatp) {
    CsrBank csrs(make_phase1_isa());
    CpuState cpu{};
    bool context_changed = false;

    // `sret` in U-mode is illegal.
    cpu.priv = PrivMode::User;
    cpu.pc = 0x1000ULL;
    EXPECT_FALSE(prism::exec_sret(cpu, csrs));
    EXPECT_EQ(cpu.priv, PrivMode::User);
    EXPECT_EQ(cpu.pc, 0x1000ULL);
    EXPECT_FALSE(prism::exec_mret(cpu, csrs));

    // `sret` in S-mode when `mstatus.TSR == 1` is illegal.
    cpu.priv = PrivMode::Machine;
    ASSERT_TRUE(csrs.write(prism::csr::kMstatus, cpu,
                           prism::csr::kMstatusTsr | prism::csr::kMstatusTvm, context_changed));
    ASSERT_TRUE(csrs.write(prism::csr::kSepc, cpu, 0x80000400ULL, context_changed));

    cpu.priv = PrivMode::Supervisor;
    cpu.pc = 0x80000800ULL;
    EXPECT_FALSE(prism::exec_sret(cpu, csrs));
    EXPECT_EQ(cpu.pc, 0x80000800ULL);

    // `mstatus.TVM == 1` also blocks S-mode access to `satp`, while M-mode still succeeds.
    EXPECT_FALSE(csrs.read(prism::csr::kSatp, cpu).ok);
    EXPECT_FALSE(csrs.write(prism::csr::kSatp, cpu, uint64_t{8} << 60, context_changed));
    EXPECT_FALSE(prism::exec_mret(cpu, csrs));

    cpu.priv = PrivMode::Machine;
    context_changed = false;
    // Unsupported `satp.MODE = 9` (Sv48) is ignored per WARL; `MODE = 8` (Sv39) sticks.
    ASSERT_TRUE(csrs.write(prism::csr::kSatp, cpu, uint64_t{9} << 60, context_changed));
    EXPECT_EQ(csrs.satp(), 0ULL);
    ASSERT_TRUE(
        csrs.write(prism::csr::kSatp, cpu, (uint64_t{8} << 60) | 0x80001ULL, context_changed));
    EXPECT_TRUE(context_changed);
    EXPECT_EQ(csrs.satp(), (uint64_t{8} << 60) | 0x80001ULL);

    // `TSR == 1` does NOT trap `sret` when executed in M-mode.
    EXPECT_TRUE(prism::exec_sret(cpu, csrs));
    EXPECT_EQ(cpu.pc, 0x80000400ULL);
    EXPECT_EQ(cpu.priv, PrivMode::User);
}

TEST(CsrTrapTest, NonDelegatedTrapMretAndPendingInterruptPriority) {
    CsrBank csrs(make_phase1_isa());
    CpuState cpu{};
    cpu.priv = PrivMode::Machine;
    bool context_changed = false;

    // `medeleg` bit 11 (`EnvironmentCallFromM`) must remain hardwired 0.
    ASSERT_TRUE(csrs.write(prism::csr::kMedeleg, cpu, ~uint64_t{0}, context_changed));
    EXPECT_EQ(csrs.medeleg() & (uint64_t{1} << 11), 0ULL);

    // Direct vs vectored `mtvec` and non-delegated trap from U-mode -> M-mode.
    ASSERT_TRUE(csrs.write(prism::csr::kMtvec, cpu, 0x80004001ULL, context_changed));  // Vectored.
    ASSERT_TRUE(csrs.write(prism::csr::kMideleg, cpu, prism::csr::kIrqStip, context_changed));
    ASSERT_TRUE(csrs.write(prism::csr::kMie, cpu,
                           prism::csr::kIrqMeip | prism::csr::kIrqMtip | prism::csr::kIrqStip,
                           context_changed));
    ASSERT_TRUE(csrs.write(prism::csr::kMstatus, cpu,
                           prism::csr::kMstatusMie | prism::csr::kMstatusMprv, context_changed));

    // Verify interrupt priority: `MEIP` (11) beats `MTIP` (7) and delegated `STIP` (5).
    csrs.set_irq_bits(prism::csr::kIrqMtip | prism::csr::kIrqMeip, true);
    const auto top_irq = prism::check_pending_interrupt(cpu, csrs);
    ASSERT_TRUE(top_irq.has_value());
    EXPECT_TRUE(top_irq->is_interrupt);
    EXPECT_EQ(top_irq->code, static_cast<uint64_t>(InterruptCode::MachineExternal));

    // Take vectored `MEIP` in M-mode: jumps to `base + 4 * 11`.
    cpu.pc = 0x80000500ULL;
    prism::take_trap(cpu, csrs, *top_irq);
    EXPECT_EQ(cpu.priv, PrivMode::Machine);
    EXPECT_EQ(cpu.pc, 0x80004000ULL + 4ULL * 11ULL);
    EXPECT_EQ(csrs.read(prism::csr::kMepc, cpu).value, 0x80000500ULL);
    EXPECT_EQ(csrs.read(prism::csr::kMcause, cpu).value, (uint64_t{1} << 63) | 11ULL);
    EXPECT_EQ(csrs.mstatus() & prism::csr::kMstatusMie, 0ULL);
    EXPECT_NE(csrs.mstatus() & prism::csr::kMstatusMprv, 0ULL);

    // `mret` back to M-mode preserves `MPRV`.
    ASSERT_TRUE(prism::exec_mret(cpu, csrs));
    EXPECT_EQ(cpu.priv, PrivMode::Machine);
    EXPECT_EQ(cpu.pc, 0x80000500ULL);
    EXPECT_NE(csrs.mstatus() & prism::csr::kMstatusMie, 0ULL);
    EXPECT_NE(csrs.mstatus() & prism::csr::kMstatusMprv, 0ULL);

    // Clear `MEIP`/`MTIP` and verify delegated `STIP` is ignored in M-mode, enabled in U-mode.
    csrs.set_irq_bits(prism::csr::kIrqMtip | prism::csr::kIrqMeip, false);
    ASSERT_TRUE(csrs.write(prism::csr::kMenvcfg, cpu, prism::csr::kMenvcfgStce, context_changed));
    uint64_t mtime = 200;
    csrs.set_mtime_source([&mtime]() { return mtime; });
    ASSERT_TRUE(csrs.write(prism::csr::kStimecmp, cpu, 100ULL, context_changed));

    EXPECT_FALSE(
        prism::check_pending_interrupt(cpu, csrs).has_value());  // Delegated to S, in M-mode.
    cpu.priv = PrivMode::User;
    const auto u_irq = prism::check_pending_interrupt(cpu, csrs);  // Enabled in U even if SIE==0.
    ASSERT_TRUE(u_irq.has_value());
    EXPECT_EQ(u_irq->code, static_cast<uint64_t>(InterruptCode::SupervisorTimer));

    // Verify `mret` returning to U-mode clears `MPRV`.
    cpu.priv = PrivMode::Machine;
    ASSERT_TRUE(csrs.write(prism::csr::kMstatus, cpu, prism::csr::kMstatusMprv, context_changed));
    ASSERT_TRUE(prism::exec_mret(cpu, csrs));
    EXPECT_EQ(cpu.priv, PrivMode::User);
    EXPECT_EQ(csrs.mstatus() & prism::csr::kMstatusMprv, 0ULL);

    // Verify extensible custom CSR registration.
    uint64_t custom_backing = 42;
    csrs.register_csr(CsrDescriptor{
        0x8F0,
        PrivMode::Supervisor,
        false,
        std::nullopt,
        [&custom_backing](const CsrBank&, const CpuState&) { return custom_backing; },
        [&custom_backing](CsrBank&, CpuState&, uint64_t val) { custom_backing = val; },
    });
    cpu.priv = PrivMode::Supervisor;
    EXPECT_EQ(csrs.read(0x8F0, cpu).value, 42ULL);
    ASSERT_TRUE(csrs.write(0x8F0, cpu, 99ULL, context_changed));
    EXPECT_EQ(csrs.read(0x8F0, cpu).value, 99ULL);
}

TEST(CsrTrapTest, SieSipDelegationMaskingCountersAndIalignEpc) {
    CsrBank csrs(make_phase1_isa());
    CpuState cpu{};
    bool context_changed = false;

    // Delegate only `SSIP` (bit 1) and `STIP` (bit 5); `SEIP` (bit 9) remains undelegated.
    cpu.priv = PrivMode::Machine;
    ASSERT_TRUE(csrs.write(prism::csr::kMideleg, cpu, prism::csr::kIrqSsip | prism::csr::kIrqStip,
                           context_changed));

    // Attempting to enable all bits via `sie` updates only delegated bits `SSIE | STIE`.
    cpu.priv = PrivMode::Supervisor;
    ASSERT_TRUE(csrs.write(prism::csr::kSie, cpu, ~uint64_t{0}, context_changed));
    EXPECT_EQ(csrs.read(prism::csr::kSie, cpu).value, prism::csr::kIrqSsip | prism::csr::kIrqStip);
    EXPECT_EQ(csrs.mie(), prism::csr::kIrqSsip | prism::csr::kIrqStip);

    // Via `sip`, only `SSIP` is writable in S-mode; `STIP` and `SEIP` writes are ignored.
    ASSERT_TRUE(csrs.write(prism::csr::kSip, cpu, prism::csr::kIrqSsip | prism::csr::kIrqStip,
                           context_changed));
    EXPECT_EQ(csrs.read(prism::csr::kSip, cpu).value, prism::csr::kIrqSsip);

    // Hardware `SEIP` via `set_irq_bits` survives M-mode clearing software `mip`.
    cpu.priv = PrivMode::Machine;
    csrs.set_irq_bits(prism::csr::kIrqSeip, true);
    ASSERT_TRUE(csrs.write(prism::csr::kMip, cpu, 0ULL, context_changed));
    EXPECT_EQ(csrs.effective_mip(), prism::csr::kIrqSeip);
    csrs.set_irq_bits(prism::csr::kIrqSeip, false);

    // `mcycle` / `minstret` / `cycle` / `instret` reflect `cpu.instret` and M-mode writes.
    cpu.instret = 120;
    EXPECT_EQ(csrs.read(prism::csr::kMinstret, cpu).value, 120ULL);
    EXPECT_EQ(csrs.read(prism::csr::kMcycle, cpu).value, 120ULL);
    ASSERT_TRUE(csrs.write(prism::csr::kMcycle, cpu, 500ULL, context_changed));
    cpu.instret = 130;
    EXPECT_EQ(csrs.read(prism::csr::kMcycle, cpu).value, 510ULL);
    EXPECT_EQ(csrs.read(prism::csr::kCycle, cpu).value, 510ULL);
    EXPECT_EQ(csrs.read(prism::csr::kInstret, cpu).value, 130ULL);

    // `mepc` / `sepc` alignment depends on `IsaExt::C`: 2-byte aligned with `C`, 4-byte without.
    ASSERT_TRUE(csrs.write(prism::csr::kMepc, cpu, 0x80000003ULL, context_changed));
    EXPECT_EQ(csrs.mepc(), 0x80000002ULL);

    CsrBank no_c_csrs(IsaConfig::parse("rv64ima_zicsr"));
    ASSERT_TRUE(no_c_csrs.write(prism::csr::kMepc, cpu, 0x80000003ULL, context_changed));
    EXPECT_EQ(no_c_csrs.mepc(), 0x80000000ULL);
}

}  // namespace
