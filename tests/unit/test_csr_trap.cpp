// =============================================================================
// tests/unit/test_csr_trap.cpp — Unit Tests for CSR Bank & Trap Transitions
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/pmp_unit.hpp"
#include "core/runtime_helpers.hpp"
#include "core/trap.hpp"
#include "core/trigger_unit.hpp"
#include "core/types.hpp"
#include "core/watchpoint.hpp"
#include "mmu/address_space.hpp"
#include "mmu/mmu.hpp"
#include "mmu/soft_tlb.hpp"

namespace {

using prism::CpuState;
using prism::CsrBank;
using prism::CsrDescriptor;
using prism::CsrMeta;
using prism::ExceptionCode;
using prism::InterruptCode;
using prism::IsaConfig;
using prism::IsaExt;
using prism::PrivMode;
using prism::TrapCause;

// Canonical Phase 1 ISA configuration matching `xv6-riscv` + `riscv-tests`.
IsaConfig MakePhase1Isa() {
  return IsaConfig::Parse("rv64imac_zicsr_zifencei_zicntr_sstc").Value();
}

TEST(CsrTrapTest, MisaIsReadOnlyAndWritesAreSilentlyIgnored) {
  const IsaConfig isa = MakePhase1Isa();
  CsrBank csrs(isa);
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  const auto initial = csrs.Read(prism::csr::kMisa, cpu);
  ASSERT_TRUE(initial.ok);
  EXPECT_EQ(initial.value, isa.MisaValue());

  // Per RISC-V Privileged Spec §3.1.1, `misa` is WARL and read-only in Phase 1:
  // M-mode writes do not trap and leave `misa` unchanged.
  bool context_changed = true;
  EXPECT_TRUE(csrs.Write(prism::csr::kMisa, cpu, 0ULL, context_changed));
  EXPECT_FALSE(context_changed);
  EXPECT_EQ(csrs.Read(prism::csr::kMisa, cpu).value, isa.MisaValue());

  // Lower privilege modes cannot access `misa`.
  cpu.priv = PrivMode::SUPERVISOR;
  EXPECT_FALSE(csrs.Read(prism::csr::kMisa, cpu).ok);
  EXPECT_FALSE(csrs.Write(prism::csr::kMisa, cpu, 0ULL, context_changed));
}

TEST(CsrTrapTest, SstatusViewsAndMasksArchitecturalSubsetOfMstatus) {
  const IsaConfig isa = MakePhase1Isa();
  CsrBank csrs(isa);
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  // RV64 reset state fixes `UXL = 2` ([33:32]) and `SXL = 2` ([35:34]).
  const auto mstatus_init = csrs.Read(prism::csr::kMstatus, cpu);
  ASSERT_TRUE(mstatus_init.ok);
  EXPECT_EQ((mstatus_init.value >> 32) & 0x3ULL, 2ULL);
  EXPECT_EQ((mstatus_init.value >> 34) & 0x3ULL, 2ULL);

  // Set M-mode-only fields (`MIE`, `MPIE`, `MPP = S`, `MPRV`, `TVM`, `TW`, `TSR`)
  // and verify `sstatus` hides them while exposing `UXL = 2`.
  bool context_changed = false;
  const uint64_t m_bits = prism::csr::kMstatusMie | prism::csr::kMstatusMpie |
                          (uint64_t{1} << prism::csr::kMstatusMppShift) | prism::csr::kMstatusMprv |
                          prism::csr::kMstatusTvm | prism::csr::kMstatusTw |
                          prism::csr::kMstatusTsr;
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, m_bits, context_changed));
  EXPECT_TRUE(context_changed);

  cpu.priv = PrivMode::SUPERVISOR;
  const auto sstatus_before = csrs.Read(prism::csr::kSstatus, cpu);
  ASSERT_TRUE(sstatus_before.ok);
  EXPECT_EQ(sstatus_before.value, uint64_t{2} << 32);

  // Writing all 1s to `sstatus` must update only `SIE`, `SPIE`, `SPP`, `SUM`, `MXR`,
  // preserving `UXL = 2` and all M-mode-only `mstatus` bits.
  context_changed = false;
  ASSERT_TRUE(csrs.Write(prism::csr::kSstatus, cpu, ~uint64_t{0}, context_changed));
  EXPECT_TRUE(context_changed);

  const uint64_t expected_sstatus = prism::csr::kSstatusSie | prism::csr::kSstatusSpie |
                                    prism::csr::kSstatusSpp | prism::csr::kSstatusSum |
                                    prism::csr::kSstatusMxr | (uint64_t{2} << 32);
  EXPECT_EQ(csrs.Read(prism::csr::kSstatus, cpu).value, expected_sstatus);

  cpu.priv = PrivMode::MACHINE;
  const uint64_t mstatus_after = csrs.Read(prism::csr::kMstatus, cpu).value;
  EXPECT_EQ(mstatus_after & m_bits, m_bits);
  EXPECT_EQ((mstatus_after >> 34) & 0x3ULL, 2ULL);

  // Writing reserved `MPP = 2` must not leave `MPP == 2` in `mstatus` (WARL).
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, uint64_t{2} << prism::csr::kMstatusMppShift,
                         context_changed));
  EXPECT_NE((csrs.Mstatus() >> prism::csr::kMstatusMppShift) & 0x3ULL, 2ULL);
}

TEST(CsrTrapTest, SstcTimerAndZicntrCounterenGating) {
  const IsaConfig isa = MakePhase1Isa();
  CsrBank csrs(isa);
  CpuState cpu{};
  uint64_t mock_mtime = 500;
  csrs.SetMtimeSource([&mock_mtime]() { return mock_mtime; });

  bool context_changed = false;

  // Before `menvcfg.STCE = 1`, `STIP` (bit 5) must NOT be asserted by `mtime >= stimecmp`.
  cpu.priv = PrivMode::MACHINE;
  ASSERT_TRUE(csrs.Write(prism::csr::kStimecmp, cpu, 100ULL, context_changed));
  EXPECT_FALSE(context_changed);
  const auto stimecmp_res = csrs.WriteWithChanges(prism::csr::kStimecmp, cpu, 100ULL);
  ASSERT_TRUE(stimecmp_res.ok);
  EXPECT_EQ(stimecmp_res.changes, prism::csr_change::kInterruptOrTrapCtrl);
  EXPECT_EQ(csrs.EffectiveMip() & prism::csr::kIrqStip, 0ULL);

  // S-mode cannot access `stimecmp` or `time` until `menvcfg.STCE = 1` and `mcounteren.TM = 1`.
  cpu.priv = PrivMode::SUPERVISOR;
  EXPECT_FALSE(csrs.Read(prism::csr::kStimecmp, cpu).ok);
  EXPECT_FALSE(csrs.Read(prism::csr::kTime, cpu).ok);

  // Enable `menvcfg.STCE = 1` in M-mode; `mtime (500) >= stimecmp (100)` asserts `STIP`.
  cpu.priv = PrivMode::MACHINE;
  context_changed = false;
  ASSERT_TRUE(csrs.Write(prism::csr::kMenvcfg, cpu, prism::csr::kMenvcfgStce, context_changed));
  EXPECT_FALSE(context_changed);
  EXPECT_NE(csrs.EffectiveMip() & prism::csr::kIrqStip, 0ULL);

  // Advancing `stimecmp` past `mtime` de-asserts `STIP`.
  ASSERT_TRUE(csrs.Write(prism::csr::kStimecmp, cpu, 1000ULL, context_changed));
  EXPECT_EQ(csrs.EffectiveMip() & prism::csr::kIrqStip, 0ULL);
  mock_mtime = 1000;
  EXPECT_NE(csrs.EffectiveMip() & prism::csr::kIrqStip, 0ULL);

  // Reading `time` in M-mode succeeds regardless of `mcounteren.TM`.
  const auto m_time = csrs.Read(prism::csr::kTime, cpu);
  ASSERT_TRUE(m_time.ok);
  EXPECT_EQ(m_time.value, 1000ULL);

  // Enable `mcounteren.TM = 1` (bit 1); now S-mode can read `time` and `stimecmp`.
  ASSERT_TRUE(csrs.Write(prism::csr::kMcounteren, cpu, prism::csr::kCounterenTm, context_changed));
  cpu.priv = PrivMode::SUPERVISOR;
  const auto s_time = csrs.Read(prism::csr::kTime, cpu);
  ASSERT_TRUE(s_time.ok);
  EXPECT_EQ(s_time.value, 1000ULL);
  EXPECT_TRUE(csrs.Read(prism::csr::kStimecmp, cpu).ok);

  // Writing read-only `time` CSR is illegal.
  EXPECT_FALSE(csrs.Write(prism::csr::kTime, cpu, 0ULL, context_changed));

  // U-mode requires BOTH `mcounteren.TM` and `scounteren.TM`.
  cpu.priv = PrivMode::USER;
  EXPECT_FALSE(csrs.Read(prism::csr::kTime, cpu).ok);
  cpu.priv = PrivMode::SUPERVISOR;
  ASSERT_TRUE(csrs.Write(prism::csr::kScounteren, cpu, prism::csr::kCounterenTm, context_changed));
  cpu.priv = PrivMode::USER;
  const auto u_time = csrs.Read(prism::csr::kTime, cpu);
  ASSERT_TRUE(u_time.ok);
  EXPECT_EQ(u_time.value, 1000ULL);

  // Without `Sstc`, `stimecmp` is illegal even in M-mode.
  CsrBank no_sstc_csrs(IsaConfig::Parse("rv64imac_zicsr_zicntr").Value());
  cpu.priv = PrivMode::MACHINE;
  EXPECT_FALSE(no_sstc_csrs.Read(prism::csr::kStimecmp, cpu).ok);
}

TEST(CsrTrapTest, ZeroDebugTriggerAndMinimalPmpStubs) {
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  bool context_changed = false;

  // `tselect` and `tdata1` legalize unsupported trigger type (`type = 15` from `~0`)
  // to disabled `mcontrol6` (`type = 6`, all enable bits cleared) without trapping.
  EXPECT_TRUE(csrs.Write(prism::csr::kTselect, cpu, 0ULL, context_changed));
  EXPECT_TRUE(csrs.Write(prism::csr::kTdata1, cpu, ~uint64_t{0}, context_changed));
  const auto tselect = csrs.Read(prism::csr::kTselect, cpu);
  const auto tdata1 = csrs.Read(prism::csr::kTdata1, cpu);
  ASSERT_TRUE(tselect.ok);
  ASSERT_TRUE(tdata1.ok);
  EXPECT_EQ(tselect.value, 0ULL);
  EXPECT_EQ(tdata1.value, prism::csr::kMcontrol6Type);

  // `pmpcfg0` and `pmpaddr0` store and read back cleanly in M-mode (`xv6` startup pattern),
  // reporting `context_changed == true` on mutation and `false` on a no-op repeat write.
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpaddr0, cpu, 0x3fffffffffffffull, context_changed));
  EXPECT_TRUE(context_changed);
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpcfg0, cpu, 0x0fULL, context_changed));
  EXPECT_TRUE(context_changed);
  EXPECT_EQ(csrs.Read(prism::csr::kPmpaddr0, cpu).value, 0x3fffffffffffffull);
  EXPECT_EQ(csrs.Read(prism::csr::kPmpcfg0, cpu).value, 0x0fULL);
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpcfg0, cpu, 0x0fULL, context_changed));
  EXPECT_FALSE(context_changed);

  // Odd `pmpcfg1` does not exist on RV64; S-mode cannot read PMP CSRs.
  EXPECT_FALSE(csrs.Read(0x3A1, cpu).ok);
  cpu.priv = PrivMode::SUPERVISOR;
  EXPECT_FALSE(csrs.Read(prism::csr::kPmpcfg0, cpu).ok);
  EXPECT_FALSE(csrs.Read(prism::csr::kPmpaddr0, cpu).ok);
}

TEST(CsrTrapTest, DelegatedEcallAndSretTransition) {
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  bool context_changed = false;

  // Delegate S-mode `ecall` (bit 9) to S-mode and configure vectors.
  ASSERT_TRUE(csrs.Write(prism::csr::kMedeleg, cpu, uint64_t{1} << 9, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kStvec, cpu, 0x80001000ULL, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kMtvec, cpu, 0x80002000ULL, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu,
                         prism::csr::kMstatusSie | prism::csr::kMstatusMprv, context_changed));

  cpu.priv = PrivMode::SUPERVISOR;
  cpu.pc = 0x80000124ULL;
  cpu.reservation_valid = true;
  cpu.reservation_paddr = 0x80004000ULL;

  prism::TakeTrap(cpu, csrs, TrapCause::Exception(ExceptionCode::ENVIRONMENT_CALL_FROM_S));

  EXPECT_EQ(cpu.priv, PrivMode::SUPERVISOR);
  EXPECT_EQ(cpu.pc, 0x80001000ULL);
  EXPECT_FALSE(cpu.reservation_valid);
  EXPECT_EQ(csrs.Read(prism::csr::kSepc, cpu).value, 0x80000124ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kScause, cpu).value, 9ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kStval, cpu).value, 0ULL);

  const uint64_t sstatus_in_trap = csrs.Read(prism::csr::kSstatus, cpu).value;
  EXPECT_NE(sstatus_in_trap & prism::csr::kSstatusSpp, 0ULL);
  EXPECT_NE(sstatus_in_trap & prism::csr::kSstatusSpie, 0ULL);
  EXPECT_EQ(sstatus_in_trap & prism::csr::kSstatusSie, 0ULL);

  // Simulate S-mode advancing `sepc` past the `ecall` and returning via `sret`.
  ASSERT_TRUE(csrs.Write(prism::csr::kSepc, cpu, 0x80000128ULL, context_changed));
  cpu.reservation_valid = true;
  ASSERT_TRUE(prism::ExecSret(cpu, csrs));

  EXPECT_EQ(cpu.pc, 0x80000128ULL);
  EXPECT_EQ(cpu.priv, PrivMode::SUPERVISOR);
  EXPECT_FALSE(cpu.reservation_valid);

  const uint64_t sstatus_after_sret = csrs.Read(prism::csr::kSstatus, cpu).value;
  EXPECT_NE(sstatus_after_sret & prism::csr::kSstatusSie, 0ULL);
  EXPECT_NE(sstatus_after_sret & prism::csr::kSstatusSpie, 0ULL);
  EXPECT_EQ(sstatus_after_sret & prism::csr::kSstatusSpp, 0ULL);
  EXPECT_EQ(csrs.Mstatus() & prism::csr::kMstatusMprv, 0ULL);
}

TEST(CsrTrapTest, SretAndMretIllegalConditionsAndTvmSatp) {
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  bool context_changed = false;

  // `sret` in U-mode is illegal.
  cpu.priv = PrivMode::USER;
  cpu.pc = 0x1000ULL;
  EXPECT_FALSE(prism::ExecSret(cpu, csrs));
  EXPECT_EQ(cpu.priv, PrivMode::USER);
  EXPECT_EQ(cpu.pc, 0x1000ULL);
  EXPECT_FALSE(prism::ExecMret(cpu, csrs));

  // `sret` in S-mode when `mstatus.TSR == 1` is illegal.
  cpu.priv = PrivMode::MACHINE;
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu,
                         prism::csr::kMstatusTsr | prism::csr::kMstatusTvm, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kSepc, cpu, 0x80000400ULL, context_changed));

  cpu.priv = PrivMode::SUPERVISOR;
  cpu.pc = 0x80000800ULL;
  EXPECT_FALSE(prism::ExecSret(cpu, csrs));
  EXPECT_EQ(cpu.pc, 0x80000800ULL);

  // `mstatus.TVM == 1` also blocks S-mode access to `satp`, while M-mode still succeeds.
  EXPECT_FALSE(csrs.Read(prism::csr::kSatp, cpu).ok);
  EXPECT_FALSE(csrs.Write(prism::csr::kSatp, cpu, uint64_t{8} << 60, context_changed));
  EXPECT_FALSE(prism::ExecMret(cpu, csrs));

  cpu.priv = PrivMode::MACHINE;
  context_changed = false;
  // Unsupported `satp.MODE` values (`1`, `11`, `15`) are ignored per WARL;
  // `Sv39` (8), `Sv48` (9), `Sv57` (10), and `Bare` (0) all stick.
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, uint64_t{11} << 60, context_changed));
  EXPECT_EQ(csrs.Satp(), 0ULL);
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, uint64_t{1} << 60, context_changed));
  EXPECT_EQ(csrs.Satp(), 0ULL);
  ASSERT_TRUE(
      csrs.Write(prism::csr::kSatp, cpu, (uint64_t{9} << 60) | 0x80002ULL, context_changed));
  EXPECT_TRUE(context_changed);
  EXPECT_EQ(csrs.Satp(), (uint64_t{9} << 60) | 0x80002ULL);
  ASSERT_TRUE(
      csrs.Write(prism::csr::kSatp, cpu, (uint64_t{10} << 60) | 0x80003ULL, context_changed));
  EXPECT_EQ(csrs.Satp(), (uint64_t{10} << 60) | 0x80003ULL);
  ASSERT_TRUE(
      csrs.Write(prism::csr::kSatp, cpu, (uint64_t{8} << 60) | 0x80001ULL, context_changed));
  EXPECT_TRUE(context_changed);
  EXPECT_EQ(csrs.Satp(), (uint64_t{8} << 60) | 0x80001ULL);

  // `TSR == 1` does NOT trap `sret` when executed in M-mode.
  EXPECT_TRUE(prism::ExecSret(cpu, csrs));
  EXPECT_EQ(cpu.pc, 0x80000400ULL);
  EXPECT_EQ(cpu.priv, PrivMode::USER);
}

TEST(CsrTrapTest, NonDelegatedTrapMretAndPendingInterruptPriority) {
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  bool context_changed = false;

  // `medeleg` bit 11 (`EnvironmentCallFromM`) must remain hardwired 0.
  ASSERT_TRUE(csrs.Write(prism::csr::kMedeleg, cpu, ~uint64_t{0}, context_changed));
  EXPECT_EQ(csrs.Medeleg() & (uint64_t{1} << 11), 0ULL);

  // Direct vs vectored `mtvec` and non-delegated trap from U-mode -> M-mode.
  ASSERT_TRUE(csrs.Write(prism::csr::kMtvec, cpu, 0x80004001ULL, context_changed));  // Vectored.
  ASSERT_TRUE(csrs.Write(prism::csr::kMideleg, cpu, prism::csr::kIrqStip, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kMie, cpu,
                         prism::csr::kIrqMeip | prism::csr::kIrqMtip | prism::csr::kIrqStip,
                         context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu,
                         prism::csr::kMstatusMie | prism::csr::kMstatusMprv, context_changed));

  // Verify interrupt priority: `MEIP` (11) beats `MTIP` (7) and delegated `STIP` (5).
  csrs.SetIrqBits(prism::csr::kIrqMtip | prism::csr::kIrqMeip, true);
  const auto top_irq = prism::CheckPendingInterrupt(cpu, csrs);
  ASSERT_TRUE(top_irq.has_value());
  EXPECT_TRUE(top_irq->is_interrupt);
  EXPECT_EQ(top_irq->code, static_cast<uint64_t>(InterruptCode::MACHINE_EXTERNAL));

  // Take vectored `MEIP` in M-mode: jumps to `base + 4 * 11`.
  cpu.pc = 0x80000500ULL;
  prism::TakeTrap(cpu, csrs, *top_irq);
  EXPECT_EQ(cpu.priv, PrivMode::MACHINE);
  EXPECT_EQ(cpu.pc, 0x80004000ULL + 4ULL * 11ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kMepc, cpu).value, 0x80000500ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kMcause, cpu).value, (uint64_t{1} << 63) | 11ULL);
  EXPECT_EQ(csrs.Mstatus() & prism::csr::kMstatusMie, 0ULL);
  EXPECT_NE(csrs.Mstatus() & prism::csr::kMstatusMprv, 0ULL);

  // `mret` back to M-mode preserves `MPRV`.
  ASSERT_TRUE(prism::ExecMret(cpu, csrs));
  EXPECT_EQ(cpu.priv, PrivMode::MACHINE);
  EXPECT_EQ(cpu.pc, 0x80000500ULL);
  EXPECT_NE(csrs.Mstatus() & prism::csr::kMstatusMie, 0ULL);
  EXPECT_NE(csrs.Mstatus() & prism::csr::kMstatusMprv, 0ULL);

  // Clear `MEIP`/`MTIP` and verify delegated `STIP` is ignored in M-mode, enabled in U-mode.
  csrs.SetIrqBits(prism::csr::kIrqMtip | prism::csr::kIrqMeip, false);
  ASSERT_TRUE(csrs.Write(prism::csr::kMenvcfg, cpu, prism::csr::kMenvcfgStce, context_changed));
  uint64_t mtime = 200;
  csrs.SetMtimeSource([&mtime]() { return mtime; });
  ASSERT_TRUE(csrs.Write(prism::csr::kStimecmp, cpu, 100ULL, context_changed));

  EXPECT_FALSE(prism::CheckPendingInterrupt(cpu, csrs).has_value());  // Delegated to S, in M-mode.
  cpu.priv = PrivMode::USER;
  const auto u_irq = prism::CheckPendingInterrupt(cpu, csrs);  // Enabled in U even if SIE==0.
  ASSERT_TRUE(u_irq.has_value());
  EXPECT_EQ(u_irq->code, static_cast<uint64_t>(InterruptCode::SUPERVISOR_TIMER));

  // Verify `mret` returning to U-mode clears `MPRV`.
  cpu.priv = PrivMode::MACHINE;
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusMprv, context_changed));
  ASSERT_TRUE(prism::ExecMret(cpu, csrs));
  EXPECT_EQ(cpu.priv, PrivMode::USER);
  EXPECT_EQ(csrs.Mstatus() & prism::csr::kMstatusMprv, 0ULL);

  // Verify extensible custom CSR registration and out-of-range guard.
  const prism::Status bad_csr = csrs.RegisterCsr(CsrDescriptor{
      .addr = 4096,
      .min_priv = PrivMode::SUPERVISOR,
      .read_only = false,
      .read = [](const CsrBank&, const CpuState&) { return 0ULL; },
  });
  EXPECT_FALSE(bad_csr.IsOk());
  EXPECT_EQ(bad_csr.Code(), prism::ErrorCode::INVALID_ARGUMENT);

  uint64_t custom_backing = 42;
  ASSERT_TRUE(
      csrs
          .RegisterCsr(CsrDescriptor{
              .addr = 0x8F0,
              .min_priv = PrivMode::SUPERVISOR,
              .read_only = false,
              .read = [&custom_backing](const CsrBank&, const CpuState&) { return custom_backing; },
              .write = [&custom_backing](CsrBank&, CpuState&,
                                         uint64_t val) { custom_backing = val; },
              .name = "custom_8f0",
          })
          .IsOk());
  cpu.priv = PrivMode::SUPERVISOR;
  EXPECT_EQ(csrs.Read(0x8F0, cpu).value, 42ULL);
  ASSERT_TRUE(csrs.Write(0x8F0, cpu, 99ULL, context_changed));
  EXPECT_EQ(csrs.Read(0x8F0, cpu).value, 99ULL);
}

TEST(CsrTrapTest, SieSipDelegationMaskingCountersAndIalignEpc) {
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  bool context_changed = false;

  // Delegate only `SSIP` (bit 1) and `STIP` (bit 5); `SEIP` (bit 9) remains undelegated.
  cpu.priv = PrivMode::MACHINE;
  ASSERT_TRUE(csrs.Write(prism::csr::kMideleg, cpu, prism::csr::kIrqSsip | prism::csr::kIrqStip,
                         context_changed));

  // Attempting to enable all bits via `sie` updates only delegated bits `SSIE | STIE`.
  cpu.priv = PrivMode::SUPERVISOR;
  ASSERT_TRUE(csrs.Write(prism::csr::kSie, cpu, ~uint64_t{0}, context_changed));
  EXPECT_EQ(csrs.Read(prism::csr::kSie, cpu).value, prism::csr::kIrqSsip | prism::csr::kIrqStip);
  EXPECT_EQ(csrs.Mie(), prism::csr::kIrqSsip | prism::csr::kIrqStip);

  // Via `sip`, only `SSIP` is writable in S-mode; `STIP` and `SEIP` writes are ignored.
  ASSERT_TRUE(csrs.Write(prism::csr::kSip, cpu, prism::csr::kIrqSsip | prism::csr::kIrqStip,
                         context_changed));
  EXPECT_EQ(csrs.Read(prism::csr::kSip, cpu).value, prism::csr::kIrqSsip);

  // Hardware `SEIP` via `set_irq_bits` survives M-mode clearing software `mip`.
  cpu.priv = PrivMode::MACHINE;
  csrs.SetIrqBits(prism::csr::kIrqSeip, true);
  ASSERT_TRUE(csrs.Write(prism::csr::kMip, cpu, 0ULL, context_changed));
  EXPECT_EQ(csrs.EffectiveMip(), prism::csr::kIrqSeip);
  csrs.SetIrqBits(prism::csr::kIrqSeip, false);

  // `mcycle` / `minstret` / `cycle` / `instret` reflect `cpu.instret` and M-mode writes.
  cpu.instret = 120;
  EXPECT_EQ(csrs.Read(prism::csr::kMinstret, cpu).value, 120ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kMcycle, cpu).value, 120ULL);
  ASSERT_TRUE(csrs.Write(prism::csr::kMcycle, cpu, 500ULL, context_changed));
  cpu.instret = 130;
  EXPECT_EQ(csrs.Read(prism::csr::kMcycle, cpu).value, 510ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kCycle, cpu).value, 510ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kInstret, cpu).value, 130ULL);

  // `mepc` / `sepc` alignment depends on `IsaExt::C`: 2-byte aligned with `C`, 4-byte without.
  ASSERT_TRUE(csrs.Write(prism::csr::kMepc, cpu, 0x80000003ULL, context_changed));
  EXPECT_EQ(csrs.Mepc(), 0x80000002ULL);

  CsrBank no_c_csrs(IsaConfig::Parse("rv64ima_zicsr").Value());
  ASSERT_TRUE(no_c_csrs.Write(prism::csr::kMepc, cpu, 0x80000003ULL, context_changed));
  EXPECT_EQ(no_c_csrs.Mepc(), 0x80000000ULL);
}

TEST(CsrTrapTest, FpCsrsAndMstatusFsDisabledWithoutF) {
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  bool context_changed = false;

  // Without `IsaExt::F`, `mstatus.FS` and `SD` remain hardwired 0 on M/S writes.
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu,
                         prism::csr::kMstatusFsDirty | prism::csr::kMstatusSd, context_changed));
  EXPECT_EQ(csrs.Mstatus() & prism::csr::kMstatusFsMask, 0ULL);
  EXPECT_EQ(csrs.Mstatus() & prism::csr::kMstatusSd, 0ULL);
  EXPECT_EQ(csrs.FsState(), 0U);
  EXPECT_FALSE(csrs.MarkFsDirty());

  cpu.priv = PrivMode::SUPERVISOR;
  ASSERT_TRUE(csrs.Write(prism::csr::kSstatus, cpu,
                         prism::csr::kSstatusFsMask | prism::csr::kSstatusSd, context_changed));
  EXPECT_EQ(csrs.Sstatus() & (prism::csr::kSstatusFsMask | prism::csr::kSstatusSd), 0ULL);

  // FP CSRs (`fflags`, `frm`, `fcsr`) must trap when `IsaExt::F` is disabled.
  cpu.priv = PrivMode::MACHINE;
  for (const uint16_t addr : {prism::csr::kFflags, prism::csr::kFrm, prism::csr::kFcsr}) {
    EXPECT_FALSE(csrs.Read(addr, cpu).ok);
    EXPECT_FALSE(csrs.Write(addr, cpu, 0ULL, context_changed));
  }
}

TEST(CsrTrapTest, FpCsrsAndMstatusFsLifecycleWithF) {
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  CsrBank csrs(isa);
  CpuState cpu{};
  bool context_changed = false;

  // Reset `mstatus.FS == Off` and `SD == 0`; FP CSRs trap in all privilege modes.
  EXPECT_EQ(csrs.Mstatus() & prism::csr::kMstatusFsMask, prism::csr::kMstatusFsOff);
  EXPECT_EQ(csrs.Mstatus() & prism::csr::kMstatusSd, 0ULL);
  EXPECT_EQ(csrs.FsState(), 0U);
  for (const PrivMode priv : {PrivMode::USER, PrivMode::SUPERVISOR, PrivMode::MACHINE}) {
    cpu.priv = priv;
    for (const uint16_t addr : {prism::csr::kFflags, prism::csr::kFrm, prism::csr::kFcsr}) {
      EXPECT_FALSE(csrs.Read(addr, cpu).ok);
      EXPECT_FALSE(csrs.Write(addr, cpu, 0ULL, context_changed));
    }
  }

  // Enable `mstatus.FS = Initial` via S-mode `sstatus`; `SD` stays 0 and FP CSR reads succeed
  // without dirtying `FS`.
  cpu.priv = PrivMode::SUPERVISOR;
  ASSERT_TRUE(csrs.Write(prism::csr::kSstatus, cpu,
                         prism::csr::kMstatusFsInitial | prism::csr::kSstatusSd, context_changed));
  EXPECT_TRUE(context_changed);
  EXPECT_EQ(csrs.Sstatus() & prism::csr::kSstatusFsMask, prism::csr::kMstatusFsInitial);
  EXPECT_EQ(csrs.Sstatus() & prism::csr::kSstatusSd, 0ULL);
  EXPECT_EQ(csrs.FsState(), 1U);

  cpu.priv = PrivMode::USER;
  EXPECT_TRUE(csrs.Read(prism::csr::kFcsr, cpu).ok);
  EXPECT_EQ(csrs.Read(prism::csr::kFcsr, cpu).value, 0ULL);
  EXPECT_EQ(csrs.FsState(), 1U);

  // Writing `fflags` updates low 5 bits and transitions `FS -> Dirty` with `SD = 1`.
  ASSERT_TRUE(csrs.Write(prism::csr::kFflags, cpu, 0xFFULL, context_changed));
  EXPECT_EQ(cpu.fcsr, 0x1FU);
  EXPECT_EQ(csrs.Read(prism::csr::kFflags, cpu).value, 0x1FULL);
  EXPECT_EQ(csrs.Mstatus() & prism::csr::kMstatusFsMask, prism::csr::kMstatusFsDirty);
  EXPECT_NE(csrs.Mstatus() & prism::csr::kMstatusSd, 0ULL);
  EXPECT_NE(csrs.Sstatus() & prism::csr::kSstatusSd, 0ULL);
  EXPECT_EQ(csrs.FsState(), 2U);

  // Reset `FS = Clean` in M-mode (`SD` clears to 0), then write `frm` and verify `Dirty` + `SD`.
  cpu.priv = PrivMode::MACHINE;
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusFsClean, context_changed));
  EXPECT_EQ(csrs.Mstatus() & prism::csr::kMstatusSd, 0ULL);
  EXPECT_EQ(csrs.FsState(), 1U);

  cpu.priv = PrivMode::USER;
  ASSERT_TRUE(csrs.Write(prism::csr::kFrm, cpu, 0x04ULL, context_changed));
  EXPECT_EQ(csrs.Read(prism::csr::kFrm, cpu).value, 0x04ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kFcsr, cpu).value, 0x9FULL);
  EXPECT_EQ(csrs.FsState(), 2U);
  EXPECT_NE(csrs.Mstatus() & prism::csr::kMstatusSd, 0ULL);

  // `fcsr` write masks to low 8 bits; `MarkFsDirty()` is idempotent when already `Dirty`.
  ASSERT_TRUE(csrs.Write(prism::csr::kFcsr, cpu, 0x1234ULL, context_changed));
  EXPECT_EQ(cpu.fcsr, 0x34U);
  EXPECT_EQ(csrs.Read(prism::csr::kFflags, cpu).value, 0x14ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kFrm, cpu).value, 0x01ULL);
  EXPECT_FALSE(csrs.MarkFsDirty());

  cpu.priv = PrivMode::MACHINE;
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusFsClean, context_changed));
  EXPECT_TRUE(csrs.MarkFsDirty());
  EXPECT_EQ(csrs.FsState(), 2U);
  EXPECT_NE(csrs.Mstatus() & prism::csr::kMstatusSd, 0ULL);
}

TEST(CsrTrapTest, HelperCsrFlushesVaddrOnFsAndFrmInvalidTransitionsWithoutFlushingTlb) {
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  CsrBank csrs(isa);
  prism::SoftTlb tlb;
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  uint32_t vaddr_flushes = 0;
  prism::RuntimeEnv env{};
  env.csrs = &csrs;
  env.tlb = &tlb;
  env.on_flush_vaddr_cache = [&]() { ++vaddr_flushes; };
  cpu.machine_ptr = &env;

  // Install a probe SoftTLB entry so we can verify `FS`/`frm` writes never flush `SoftTlb`.
  uint8_t dummy_page[4096]{};
  constexpr uint64_t kProbeVaddr = 0x8000'1000ULL;
  tlb.InstallRead(kProbeVaddr, dummy_page);
  ASSERT_EQ(tlb.EntryFor(kProbeVaddr).read_tag, kProbeVaddr);

  // 1. Writing `mstatus.FS` (`Off -> Clean`) flushes vaddr cache and zeroes budget, NOT SoftTlb.
  cpu.exec_budget = 100;
  (void)prism::HelperCsr(&cpu, prism::PackCsrArg(prism::CsrOp::WRITE, prism::csr::kMstatus, 1, 2),
                         prism::csr::kMstatusFsClean, 0x8000'0000ULL, 0U);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(vaddr_flushes, 1U);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(tlb.EntryFor(kProbeVaddr).read_tag, kProbeVaddr);

  // 2. Writing `frm = 1` from `FS == Clean` transitions `FS -> Dirty` -> flushes vaddr cache.
  cpu.exec_budget = 100;
  (void)prism::HelperCsr(&cpu, prism::PackCsrArg(prism::CsrOp::WRITE, prism::csr::kFrm, 1, 2), 1ULL,
                         0x8000'0004ULL, 0U);
  EXPECT_EQ(vaddr_flushes, 2U);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(tlb.EntryFor(kProbeVaddr).read_tag, kProbeVaddr);

  // 3. Writing valid `frm = 2` while already `FS == Dirty` keeps `frm_invalid == false` -> no
  // flush.
  cpu.exec_budget = 100;
  (void)prism::HelperCsr(&cpu, prism::PackCsrArg(prism::CsrOp::WRITE, prism::csr::kFrm, 1, 2), 2ULL,
                         0x8000'0008ULL, 0U);
  EXPECT_EQ(vaddr_flushes, 2U);
  EXPECT_EQ(cpu.exec_budget, 100);

  // 4. Writing reserved `frm = 5` flips `frm_invalid` `false -> true` -> flushes vaddr cache.
  cpu.exec_budget = 100;
  (void)prism::HelperCsr(&cpu, prism::PackCsrArg(prism::CsrOp::WRITE, prism::csr::kFrm, 1, 2), 5ULL,
                         0x8000'000CULL, 0U);
  EXPECT_EQ(vaddr_flushes, 3U);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(tlb.EntryFor(kProbeVaddr).read_tag, kProbeVaddr);

  // 5. Restoring `frm = 0` via `fcsr` flips `frm_invalid` `true -> false` -> flushes vaddr cache.
  cpu.exec_budget = 100;
  (void)prism::HelperCsr(&cpu, prism::PackCsrArg(prism::CsrOp::WRITE, prism::csr::kFcsr, 1, 2),
                         0ULL, 0x8000'0010ULL, 0U);
  EXPECT_EQ(vaddr_flushes, 4U);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(tlb.EntryFor(kProbeVaddr).read_tag, kProbeVaddr);
}

TEST(CsrTrapTest, DebugReadWriteBypassesPrivilegeAndFsGate) {
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  CsrBank csrs(isa);
  CpuState cpu{};
  bool context_changed = false;

  // Seed M/S CSRs from M-mode while leaving `mstatus.FS == Off`, then drop to U-mode.
  cpu.priv = PrivMode::MACHINE;
  ASSERT_TRUE(csrs.Write(prism::csr::kMscratch, cpu, 0xCAFE'BABEULL, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, (8ULL << 60) | 0x80001ULL, context_changed));
  cpu.fcsr = 0x25U;
  cpu.priv = PrivMode::USER;

  // Architectural reads must fail for M/S CSRs from U-mode and for `fcsr` when `FS == Off`.
  EXPECT_FALSE(csrs.Read(prism::csr::kMstatus, cpu).ok);
  EXPECT_FALSE(csrs.Read(prism::csr::kMscratch, cpu).ok);
  EXPECT_FALSE(csrs.Read(prism::csr::kSatp, cpu).ok);
  EXPECT_FALSE(csrs.Read(prism::csr::kFcsr, cpu).ok);

  // Debugger reads bypass privilege and `FS == Off` checks and return live values.
  EXPECT_TRUE(csrs.DebugRead(prism::csr::kMstatus, cpu).ok);
  const auto mscratch = csrs.DebugRead(prism::csr::kMscratch, cpu);
  EXPECT_TRUE(mscratch.ok);
  EXPECT_EQ(mscratch.value, 0xCAFE'BABEULL);

  const auto satp = csrs.DebugRead(prism::csr::kSatp, cpu);
  EXPECT_TRUE(satp.ok);
  EXPECT_EQ(satp.value, (8ULL << 60) | 0x80001ULL);

  const auto fcsr = csrs.DebugRead(prism::csr::kFcsr, cpu);
  EXPECT_TRUE(fcsr.ok);
  EXPECT_EQ(fcsr.value, 0x25ULL);

  // Debugger writes bypass privilege checks, track `context_changed`, and reject RO CSRs.
  context_changed = true;
  EXPECT_TRUE(csrs.DebugWrite(prism::csr::kSscratch, cpu, 0x1234'5678ULL, context_changed));
  EXPECT_FALSE(context_changed);
  EXPECT_EQ(csrs.DebugRead(prism::csr::kSscratch, cpu).value, 0x1234'5678ULL);

  context_changed = false;
  EXPECT_TRUE(csrs.DebugWrite(prism::csr::kSatp, cpu, (8ULL << 60) | 0x80002ULL, context_changed));
  EXPECT_TRUE(context_changed);
  EXPECT_EQ(csrs.Satp(), (8ULL << 60) | 0x80002ULL);

  EXPECT_FALSE(csrs.DebugWrite(prism::csr::kMhartid, cpu, 1ULL, context_changed));

  // ISA-disabled CSRs remain absent even for debugger access.
  CsrBank no_fp_csrs(MakePhase1Isa());
  EXPECT_FALSE(no_fp_csrs.DebugRead(prism::csr::kFcsr, cpu).ok);
  EXPECT_FALSE(no_fp_csrs.DebugWrite(prism::csr::kFcsr, cpu, 0ULL, context_changed));
}

TEST(CsrTrapTest, MipCsrrsCsrrcDoesNotLatchExternalSeip) {
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  CsrBank csrs(isa);
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  prism::RuntimeEnv env{};
  env.csrs = &csrs;
  cpu.machine_ptr = &env;

  // Assert the external PLIC `SEIP` line while software `mip_.SEIP` is 0.
  csrs.SetIrqBits(prism::csr::kIrqSeip, true);
  ASSERT_EQ(csrs.SoftwareMip(), 0ULL);
  ASSERT_EQ(csrs.EffectiveMip(), prism::csr::kIrqSeip);

  // `csrrs rd, mip, MIP_SSIP` (as executed by OpenSBI M-mode IPI delivery):
  // `rd` must observe the external `SEIP` bit, while the software latch must
  // record ONLY `SSIP` and MUST NOT latch `SEIP` (RISC-V Priv Spec §3.1.9).
  const uint64_t read_on_set = prism::HelperCsr(
      &cpu, prism::PackCsrArg(prism::CsrOp::SET, prism::csr::kMip, /*rd=*/1, /*rs1=*/2),
      prism::csr::kIrqSsip, 0x8000'0000ULL, 0U);
  EXPECT_EQ(read_on_set, prism::csr::kIrqSeip);
  EXPECT_EQ(csrs.SoftwareMip(), prism::csr::kIrqSsip);
  EXPECT_EQ(csrs.EffectiveMip(), prism::csr::kIrqSeip | prism::csr::kIrqSsip);

  // `csrrc rd, mip, MIP_SSIP` while external `SEIP` is still asserted:
  // `rd` observes `SEIP | SSIP`, software `SSIP` clears, and `SEIP` stays unlatched.
  const uint64_t read_on_clear = prism::HelperCsr(
      &cpu, prism::PackCsrArg(prism::CsrOp::CLEAR, prism::csr::kMip, /*rd=*/1, /*rs1=*/2),
      prism::csr::kIrqSsip, 0x8000'0004ULL, 0U);
  EXPECT_EQ(read_on_clear, prism::csr::kIrqSeip | prism::csr::kIrqSsip);
  EXPECT_EQ(csrs.SoftwareMip(), 0ULL);
  EXPECT_EQ(csrs.EffectiveMip(), prism::csr::kIrqSeip);

  // Once PLIC deasserts external `SEIP`, `EffectiveMip()` must drop cleanly to 0.
  csrs.SetIrqBits(prism::csr::kIrqSeip, false);
  EXPECT_EQ(csrs.EffectiveMip(), 0ULL);

  // Explicitly setting and clearing software `mip.SEIP` via `CSRRS`/`CSRRC`
  // must still work normally.
  (void)prism::HelperCsr(
      &cpu, prism::PackCsrArg(prism::CsrOp::SET, prism::csr::kMip, /*rd=*/0, /*rs1=*/2),
      prism::csr::kIrqSeip, 0x8000'0008ULL, 0U);
  EXPECT_EQ(csrs.SoftwareMip(), prism::csr::kIrqSeip);
  EXPECT_EQ(csrs.EffectiveMip(), prism::csr::kIrqSeip);

  (void)prism::HelperCsr(
      &cpu, prism::PackCsrArg(prism::CsrOp::CLEAR, prism::csr::kMip, /*rd=*/0, /*rs1=*/2),
      prism::csr::kIrqSeip, 0x8000'000CULL, 0U);
  EXPECT_EQ(csrs.SoftwareMip(), 0ULL);
  EXPECT_EQ(csrs.EffectiveMip(), 0ULL);
}

TEST(CsrTrapTest, WriteMinstretPreservesMcycle) {
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  CsrBank csrs(isa);
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  cpu.instret = 1000ULL;
  bool ctx_changed = false;

  ASSERT_EQ(csrs.Read(prism::csr::kMcycle, cpu).value, 1000ULL);
  ASSERT_EQ(csrs.Read(prism::csr::kMinstret, cpu).value, 1000ULL);

  // Overwriting `minstret` must adjust `mcycle_offset_` so `mcycle`/`cycle`
  // remain continuous rather than jumping by the `minstret` write delta.
  ASSERT_TRUE(csrs.Write(prism::csr::kMinstret, cpu, 50ULL, ctx_changed));
  EXPECT_EQ(csrs.Read(prism::csr::kMinstret, cpu).value, 50ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kMcycle, cpu).value, 1000ULL);

  // Subsequent instruction retirement advances both counters identically.
  cpu.instret += 25ULL;
  EXPECT_EQ(csrs.Read(prism::csr::kMinstret, cpu).value, 75ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kMcycle, cpu).value, 1025ULL);
}

TEST(CsrTrapTest, PmpLockPreventsCfgAndAddrOverwrite) {
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  CsrBank csrs(isa);
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  bool ctx_changed = false;

  // Seed `pmpaddr0..2` and lock entry 0 (`L=1, A=NAPOT, R|W|X=1` -> `0x9F`).
  constexpr uint16_t kPmpaddr1 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 1U);
  constexpr uint16_t kPmpaddr2 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 2U);
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpaddr0, cpu, 0x1234ULL, ctx_changed));
  ASSERT_TRUE(csrs.Write(kPmpaddr1, cpu, 0x5678ULL, ctx_changed));
  ASSERT_TRUE(csrs.Write(kPmpaddr2, cpu, 0x9ABCULL, ctx_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpcfg0, cpu, 0x0000'0000'0000'009FULL, ctx_changed));

  // Attempting to clear byte 0 (locked) while setting byte 1 (unlocked) to `0x0F`
  // must preserve byte 0 and accept byte 1.
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpcfg0, cpu, 0x0000'0000'0000'0F00ULL, ctx_changed));
  EXPECT_EQ(csrs.Read(prism::csr::kPmpcfg0, cpu).value & 0xFFFFULL, 0x0F9FULL);

  // Locked `pmpaddr0` ignores writes, while unlocked `pmpaddr1` still accepts writes.
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpaddr0, cpu, 0xAAAAULL, ctx_changed));
  EXPECT_EQ(csrs.Read(prism::csr::kPmpaddr0, cpu).value, 0x1234ULL);

  // RISC-V Priv Spec §3.7.1: locking entry 2 with `A == TOR` (`0x88`) also locks
  // `pmpaddr1` because `pmpaddr1` defines the lower bound of TOR region 2.
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpcfg0, cpu, 0x0000'0000'0088'0F9FULL, ctx_changed));
  ASSERT_TRUE(csrs.Write(kPmpaddr1, cpu, 0xBBBBULL, ctx_changed));
  EXPECT_EQ(csrs.Read(kPmpaddr1, cpu).value, 0x5678ULL);

  // Cross-register TOR boundary: locking entry 8 (`pmpcfg2` byte 0) with `A == TOR`
  // must also lock `pmpaddr7` (whose own config byte lives in `pmpcfg0` byte 7).
  constexpr uint16_t kPmpaddr7 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 7U);
  ASSERT_TRUE(csrs.Write(kPmpaddr7, cpu, 0x3333ULL, ctx_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpcfg2, cpu, 0x88ULL, ctx_changed));
  ASSERT_TRUE(csrs.Write(kPmpaddr7, cpu, 0x4444ULL, ctx_changed));
  EXPECT_EQ(csrs.Read(kPmpaddr7, cpu).value, 0x3333ULL);

  // Locking entry 15 (`pmpcfg2` byte 7) must lock `pmpaddr15` without out-of-bounds checks.
  const uint16_t kPmpaddr15 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 15U);
  ASSERT_TRUE(csrs.Write(kPmpaddr15, cpu, 0x7777ULL, ctx_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpcfg2, cpu, 0x8FULL << 56, ctx_changed));
  ASSERT_TRUE(csrs.Write(kPmpaddr15, cpu, 0x8888ULL, ctx_changed));
  EXPECT_EQ(csrs.Read(kPmpaddr15, cpu).value, 0x7777ULL);
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpcfg2, cpu, 0ULL, ctx_changed));
  EXPECT_EQ((csrs.Read(prism::csr::kPmpcfg2, cpu).value >> 56) & 0xFFULL, 0x8FULL);
}

TEST(CsrTrapTest, DescriptorMetadataDynamicGatesWriteEffectsAndIteration) {
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  CsrBank csrs(isa);
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  // 1. `ImplementedCsrs()` enumerates every implemented CSR with non-empty
  //    null-terminated names and unique 12-bit addresses.
  const auto metas = csrs.ImplementedCsrs();
  EXPECT_EQ(metas.size(), 62U);

  std::unordered_map<uint16_t, std::string> by_addr;
  for (const CsrMeta& meta : metas) {
    ASSERT_NE(meta.name, nullptr);
    EXPECT_NE(meta.name[0], '\0') << "Missing CSR name for addr 0x" << std::hex << meta.addr;
    EXPECT_TRUE(by_addr.emplace(meta.addr, meta.name).second)
        << "Duplicate CSR metadata for addr 0x" << std::hex << meta.addr;
  }

  EXPECT_EQ(by_addr[prism::csr::kFflags], "fflags");
  EXPECT_EQ(by_addr[prism::csr::kFrm], "frm");
  EXPECT_EQ(by_addr[prism::csr::kFcsr], "fcsr");
  EXPECT_EQ(by_addr[prism::csr::kSatp], "satp");
  EXPECT_EQ(by_addr[prism::csr::kMstatus], "mstatus");
  EXPECT_EQ(by_addr[prism::csr::kPmpaddr0], "pmpaddr0");
  EXPECT_EQ(by_addr[static_cast<uint16_t>(prism::csr::kPmpaddr0 + 15U)], "pmpaddr15");

  // 2. `WriteWithChanges` reports exact architectural mutation domains.
  {
    const auto satp_res = csrs.WriteWithChanges(prism::csr::kSatp, cpu, (8ULL << 60) | 0x80001ULL);
    ASSERT_TRUE(satp_res.ok);
    EXPECT_EQ(satp_res.changes, prism::csr_change::kAddressTranslation);

    // Enable `SIE` (0 -> 1): interrupt-control change only.
    const auto sie_on = csrs.WriteWithChanges(prism::csr::kSstatus, cpu, prism::csr::kSstatusSie);
    ASSERT_TRUE(sie_on.ok);
    EXPECT_EQ(sie_on.changes, prism::csr_change::kInterruptOrTrapCtrl);

    // Clear `SIE` (1 -> 0): zero architectural changes (Linux hot path).
    const auto sie_off = csrs.WriteWithChanges(prism::csr::kSstatus, cpu, 0ULL);
    ASSERT_TRUE(sie_off.ok);
    EXPECT_EQ(sie_off.changes, prism::csr_change::kNone);

    // Toggle `SUM` (0 -> 1): translation-mode change only.
    const auto sum_on = csrs.WriteWithChanges(prism::csr::kSstatus, cpu, prism::csr::kSstatusSum);
    ASSERT_TRUE(sum_on.ok);
    EXPECT_EQ(sum_on.changes, prism::csr_change::kTranslationMode);

    // Toggle `MXR` (0 -> 1): dedicated `kMxr` domain.
    const auto mxr_on = csrs.WriteWithChanges(prism::csr::kSstatus, cpu,
                                              prism::csr::kSstatusSum | prism::csr::kSstatusMxr);
    ASSERT_TRUE(mxr_on.ok);
    EXPECT_EQ(mxr_on.changes, prism::csr_change::kMxr);

    // Change `FS` (`Off` -> `Clean`): execution-mode change only.
    const auto fs_clean = csrs.WriteWithChanges(
        prism::csr::kSstatus, cpu,
        prism::csr::kSstatusSum | prism::csr::kSstatusMxr | prism::csr::kMstatusFsClean);
    ASSERT_TRUE(fs_clean.ok);
    EXPECT_EQ(fs_clean.changes, prism::csr_change::kExecMode);

    // Writing `frm = 5` transitions `FS` `Clean -> Dirty` and flips `frm_invalid`.
    const auto frm_bad = csrs.WriteWithChanges(prism::csr::kFrm, cpu, 5ULL);
    ASSERT_TRUE(frm_bad.ok);
    EXPECT_EQ(frm_bad.changes, prism::csr_change::kExecMode);

    // Writing `frm = 5` again when already `Dirty` and `frm_invalid == true`: zero changes.
    const auto frm_same = csrs.WriteWithChanges(prism::csr::kFrm, cpu, 5ULL);
    ASSERT_TRUE(frm_same.ok);
    EXPECT_EQ(frm_same.changes, prism::csr_change::kNone);

    // IRQ control CSR (`mie`) reports `kInterruptOrTrapCtrl`; plain scratch CSR (`mscratch`) has
    // none.
    const auto mie_res = csrs.WriteWithChanges(prism::csr::kMie, cpu, prism::csr::kIrqMtip);
    ASSERT_TRUE(mie_res.ok);
    EXPECT_EQ(mie_res.changes, prism::csr_change::kInterruptOrTrapCtrl);

    const auto scratch_res = csrs.WriteWithChanges(prism::csr::kMscratch, cpu, 0x1234ULL);
    ASSERT_TRUE(scratch_res.ok);
    EXPECT_EQ(scratch_res.changes, prism::csr_change::kNone);
  }

  // 3. Custom CSR descriptor with custom `can_access` gate and `write_changes`.
  {
    bool gate_open = false;
    uint64_t custom_val = 0;

    CsrDescriptor custom{};
    custom.addr = 0x8F1U;
    custom.name = "custom_gated";
    custom.min_priv = PrivMode::USER;
    custom.can_access = [&gate_open](const CsrBank&, const CpuState&) { return gate_open; };
    custom.write_changes = prism::csr_change::kExecMode;
    custom.read = [&custom_val](const CsrBank&, const CpuState&) { return custom_val; };
    custom.write = [&custom_val](CsrBank&, CpuState&, uint64_t v) { custom_val = v; };
    ASSERT_TRUE(csrs.RegisterCsr(std::move(custom)).IsOk());

    // Gate closed -> architectural Read/Write fail, while DebugRead still succeeds.
    EXPECT_FALSE(csrs.Read(0x8F1U, cpu).ok);
    EXPECT_FALSE(csrs.WriteWithChanges(0x8F1U, cpu, 77ULL).ok);
    EXPECT_TRUE(csrs.DebugRead(0x8F1U, cpu).ok);

    // Gate open -> architectural Write succeeds and propagates descriptor `write_changes`.
    gate_open = true;
    const auto wr = csrs.WriteWithChanges(0x8F1U, cpu, 77ULL);
    ASSERT_TRUE(wr.ok);
    EXPECT_EQ(wr.changes, prism::csr_change::kExecMode);
    EXPECT_EQ(csrs.Read(0x8F1U, cpu).value, 77ULL);
  }
}

TEST(CsrTrapTest, CsrBankResetRestoresArchitecturalPowerOnState) {
  const prism::IsaConfig isa = MakePhase1Isa();
  CsrBank csrs(isa);
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  bool context_changed = false;

  uint64_t fake_mtime = 12345ULL;
  csrs.SetMtimeSource([&fake_mtime]() { return fake_mtime; });

  const uint64_t initial_mstatus = csrs.Mstatus();
  const uint64_t initial_misa = csrs.Read(prism::csr::kMisa, cpu).value;

  // Mutate trap, delegation, interrupt, Sv39, Sstc, counter, and locked PMP CSRs.
  ASSERT_TRUE(
      csrs.Write(prism::csr::kMstatus, cpu,
                 prism::csr::kMstatusMie | prism::csr::kMstatusSie | prism::csr::kMstatusFsDirty,
                 context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kMedeleg, cpu, 0xFFFFULL, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kMideleg, cpu, prism::csr::kIrqStip, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kMie, cpu, prism::csr::kIrqMtip | prism::csr::kIrqStip,
                         context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kMtvec, cpu, 0x8000'1000ULL, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kStvec, cpu, 0x8000'2000ULL, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kMscratch, cpu, 0xDEAD'BEEFULL, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kSscratch, cpu, 0xCAFE'BABEULL, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kMenvcfg, cpu, prism::csr::kMenvcfgStce, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kStimecmp, cpu, 42ULL, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu,
                         (prism::csr::kSatpModeSv39 << prism::csr::kSatpModeShift) | 0x80000ULL,
                         context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpaddr0, cpu, 0x12345ULL, context_changed));
  ASSERT_TRUE(csrs.Write(prism::csr::kPmpcfg0, cpu, 0x8FULL, context_changed));  // Locked PMP0.
  csrs.SetIrqBits(prism::csr::kIrqMeip | prism::csr::kIrqMtip, true);

  csrs.Reset();

  // Power-on state restored (`UXL`/`SXL` intact, locked PMP cleared, `misa` & `mtime` preserved).
  EXPECT_EQ(csrs.Mstatus(), initial_mstatus);
  EXPECT_EQ(csrs.Read(prism::csr::kMisa, cpu).value, initial_misa);
  EXPECT_EQ(csrs.Read(prism::csr::kTime, cpu).value, fake_mtime);
  EXPECT_EQ(csrs.Medeleg(), 0ULL);
  EXPECT_EQ(csrs.Mideleg(), 0ULL);
  EXPECT_EQ(csrs.Mie(), 0ULL);
  EXPECT_EQ(csrs.EffectiveMip(), 0ULL);
  EXPECT_EQ(csrs.Mtvec(), 0ULL);
  EXPECT_EQ(csrs.Stvec(), 0ULL);
  EXPECT_EQ(csrs.Menvcfg(), 0ULL);
  EXPECT_EQ(csrs.Stimecmp(), 0ULL);
  EXPECT_EQ(csrs.Satp(), 0ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kMscratch, cpu).value, 0ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kSscratch, cpu).value, 0ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kPmpcfg0, cpu).value, 0ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kPmpaddr0, cpu).value, 0ULL);
}

TEST(CsrTrapTest, MenvcfgAndSenvcfgCmoWarlAndPrivilegeGating) {
  const IsaConfig cmo_isa = IsaConfig::Parse("rv64gc_zicboz_zicbom_zicntr_sstc").Value();
  CsrBank csrs(cmo_isa);
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  // M-mode is always allowed regardless of `menvcfg`/`senvcfg`.
  EXPECT_TRUE(csrs.CanExecuteCboZero(PrivMode::MACHINE));
  EXPECT_TRUE(csrs.CanExecuteCboCleanFlush(PrivMode::MACHINE));
  EXPECT_EQ(csrs.EffectiveCboInvalMode(PrivMode::MACHINE), 3U);

  // S-mode and U-mode start disallowed while `menvcfg == 0` / `senvcfg == 0`.
  EXPECT_FALSE(csrs.CanExecuteCboZero(PrivMode::SUPERVISOR));
  EXPECT_FALSE(csrs.CanExecuteCboZero(PrivMode::USER));
  EXPECT_FALSE(csrs.CanExecuteCboCleanFlush(PrivMode::SUPERVISOR));
  EXPECT_EQ(csrs.EffectiveCboInvalMode(PrivMode::SUPERVISOR), 0U);

  // Reserved `CBIE == 0b10` must be legalized to `0b00` per RISC-V CMO Spec §2.4.
  const auto m_res = csrs.WriteWithChanges(
      prism::csr::kMenvcfg, cpu,
      prism::csr::kEnvcfgCbze | prism::csr::kEnvcfgCbcfe | (uint64_t{2} << 4));
  ASSERT_TRUE(m_res.ok);
  EXPECT_EQ(m_res.changes, prism::csr_change::kExecMode);
  EXPECT_EQ(csrs.Menvcfg(), prism::csr::kEnvcfgCbze | prism::csr::kEnvcfgCbcfe);
  EXPECT_TRUE(csrs.CanExecuteCboZero(PrivMode::SUPERVISOR));
  EXPECT_TRUE(csrs.CanExecuteCboCleanFlush(PrivMode::SUPERVISOR));
  EXPECT_EQ(csrs.EffectiveCboInvalMode(PrivMode::SUPERVISOR), 0U);
  EXPECT_FALSE(csrs.CanExecuteCboZero(PrivMode::USER));  // Still gated by `senvcfg`.

  // Enable `CBIE = 3` (inval) in `menvcfg` (`CBZE`/`STCE` unchanged -> zero changes),
  // and `CBZE + CBCFE + CBIE = 1` (flush) in `senvcfg` (`CBZE` 0 -> 1 -> `kExecMode`).
  const auto m_cbie_only = csrs.WriteWithChanges(
      prism::csr::kMenvcfg, cpu,
      prism::csr::kEnvcfgCbze | prism::csr::kEnvcfgCbcfe | prism::csr::kEnvcfgCbieMask);
  ASSERT_TRUE(m_cbie_only.ok);
  EXPECT_EQ(m_cbie_only.changes, prism::csr_change::kNone);

  // Toggling `menvcfg.STCE` reports `kInterruptOrTrapCtrl`; repeating the same value is a no-op.
  const uint64_t menvcfg_full = prism::csr::kMenvcfgStce | prism::csr::kEnvcfgCbze |
                                prism::csr::kEnvcfgCbcfe | prism::csr::kEnvcfgCbieMask;
  const auto m_stce_on = csrs.WriteWithChanges(prism::csr::kMenvcfg, cpu, menvcfg_full);
  ASSERT_TRUE(m_stce_on.ok);
  EXPECT_EQ(m_stce_on.changes, prism::csr_change::kInterruptOrTrapCtrl);

  const auto m_noop = csrs.WriteWithChanges(prism::csr::kMenvcfg, cpu, menvcfg_full);
  ASSERT_TRUE(m_noop.ok);
  EXPECT_EQ(m_noop.changes, prism::csr_change::kNone);

  cpu.priv = PrivMode::SUPERVISOR;
  const uint64_t senvcfg_val = prism::csr::kEnvcfgCbze | prism::csr::kEnvcfgCbcfe |
                               (prism::csr::kEnvcfgCbieFlush << prism::csr::kEnvcfgCbieShift);
  const auto s_res = csrs.WriteWithChanges(prism::csr::kSenvcfg, cpu, senvcfg_val);
  ASSERT_TRUE(s_res.ok);
  EXPECT_EQ(s_res.changes, prism::csr_change::kExecMode);

  // Re-writing identical `senvcfg` (common on Linux `switch_to`) reports zero changes.
  const auto s_noop = csrs.WriteWithChanges(prism::csr::kSenvcfg, cpu, senvcfg_val);
  ASSERT_TRUE(s_noop.ok);
  EXPECT_EQ(s_noop.changes, prism::csr_change::kNone);
  EXPECT_TRUE(csrs.CanExecuteCboZero(PrivMode::USER));
  EXPECT_TRUE(csrs.CanExecuteCboCleanFlush(PrivMode::USER));
  EXPECT_EQ(csrs.EffectiveCboInvalMode(PrivMode::SUPERVISOR), 3U);
  EXPECT_EQ(csrs.EffectiveCboInvalMode(PrivMode::USER), 1U);  // Degraded by `senvcfg.CBIE == 1`.

  // `senvcfg.CBIE = 3` promotes U-mode to full invalidate; `CBIE = 2` legalizes to 0.
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kSenvcfg, cpu, prism::csr::kEnvcfgCbieMask).ok);
  EXPECT_EQ(csrs.EffectiveCboInvalMode(PrivMode::USER), 3U);
  ASSERT_TRUE(
      csrs.WriteWithChanges(prism::csr::kSenvcfg, cpu, uint64_t{2} << prism::csr::kEnvcfgCbieShift)
          .ok);
  EXPECT_EQ(csrs.Senvcfg(), 0ULL);
  EXPECT_EQ(csrs.EffectiveCboInvalMode(PrivMode::USER), 0U);

  // `Reset()` clears both `menvcfg` and `senvcfg`.
  csrs.Reset();
  EXPECT_EQ(csrs.Menvcfg(), 0ULL);
  EXPECT_EQ(csrs.Senvcfg(), 0ULL);

  // Without `Zicboz`/`Zicbom`, CMO bits in `menvcfg`/`senvcfg` remain hardwired 0.
  CsrBank no_cmo_csrs(MakePhase1Isa());
  cpu.priv = PrivMode::MACHINE;
  ASSERT_TRUE(no_cmo_csrs.WriteWithChanges(prism::csr::kMenvcfg, cpu, ~uint64_t{0}).ok);
  EXPECT_EQ(no_cmo_csrs.Menvcfg(), prism::csr::kMenvcfgStce);
  ASSERT_TRUE(no_cmo_csrs.WriteWithChanges(prism::csr::kSenvcfg, cpu, ~uint64_t{0}).ok);
  EXPECT_EQ(no_cmo_csrs.Senvcfg(), 0ULL);
  EXPECT_FALSE(no_cmo_csrs.CanExecuteCboZero(PrivMode::MACHINE));
  EXPECT_FALSE(no_cmo_csrs.CanExecuteCboCleanFlush(PrivMode::MACHINE));
  EXPECT_EQ(no_cmo_csrs.EffectiveCboInvalMode(PrivMode::MACHINE), 0U);
}

TEST(CsrTrapTest, MenvcfgPbmteGatingAndChanges) {
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  // Without `Svpbmt`, `menvcfg.PBMTE` (bit 62) is hardwired to 0 with no changes.
  CsrBank no_pbmt_csrs(MakePhase1Isa());
  const auto no_pbmt_res =
      no_pbmt_csrs.WriteWithChanges(prism::csr::kMenvcfg, cpu, prism::csr::kMenvcfgPbmte);
  ASSERT_TRUE(no_pbmt_res.ok);
  EXPECT_EQ(no_pbmt_csrs.Menvcfg(), 0ULL);
  EXPECT_EQ(no_pbmt_res.changes, prism::csr_change::kNone);

  // With `Svpbmt`, toggling `menvcfg.PBMTE` reports `kAddressTranslation`;
  // writing the identical value is a zero-change no-op.
  const IsaConfig pbmt_isa = IsaConfig::Parse("rv64gc_zicntr_sstc_svpbmt").Value();
  CsrBank csrs(pbmt_isa);

  const auto on_res = csrs.WriteWithChanges(prism::csr::kMenvcfg, cpu, prism::csr::kMenvcfgPbmte);
  ASSERT_TRUE(on_res.ok);
  EXPECT_EQ(csrs.Menvcfg(), prism::csr::kMenvcfgPbmte);
  EXPECT_EQ(on_res.changes, prism::csr_change::kAddressTranslation);

  const auto noop_res = csrs.WriteWithChanges(prism::csr::kMenvcfg, cpu, prism::csr::kMenvcfgPbmte);
  ASSERT_TRUE(noop_res.ok);
  EXPECT_EQ(noop_res.changes, prism::csr_change::kNone);

  const auto off_res = csrs.WriteWithChanges(prism::csr::kMenvcfg, cpu, 0ULL);
  ASSERT_TRUE(off_res.ok);
  EXPECT_EQ(csrs.Menvcfg(), 0ULL);
  EXPECT_EQ(off_res.changes, prism::csr_change::kAddressTranslation);
}

TEST(CsrTrapTest, PmpWarlRuleDecodingPriorityAndWriteChanges) {
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  constexpr uint16_t kPmpaddr1 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 1U);
  constexpr uint16_t kPmpaddr2 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 2U);
  constexpr uint16_t kPmpaddr3 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 3U);
  constexpr uint16_t kPmpaddr4 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 4U);

  // 1. QEMU 0-rule passthrough: with all 16 entries `OFF`, S/U/M accesses pass.
  EXPECT_FALSE(csrs.HasActivePmp());
  EXPECT_TRUE(csrs.CheckPmpRange(0x8000'0000ULL, 8ULL, PrivMode::USER, prism::csr::kPmpW));
  EXPECT_TRUE(csrs.CheckPmpPageUniform(0x8000'0000ULL, PrivMode::SUPERVISOR, prism::csr::kPmpX));

  // 2. WARL `R=0 && W=1` legalization: `W` is cleared to 0 while `X` and `A` survive.
  const uint8_t bad_rw_cfg =
      prism::csr::kPmpModeNa4 | prism::csr::kPmpW | prism::csr::kPmpX;  // `0x16` -> `0x14`
  const auto warl_res = csrs.WriteWithChanges(prism::csr::kPmpcfg0, cpu, bad_rw_cfg);
  ASSERT_TRUE(warl_res.ok);
  EXPECT_EQ(warl_res.changes, prism::csr_change::kPmp);
  EXPECT_EQ(csrs.Read(prism::csr::kPmpcfg0, cpu).value & 0xFFULL,
            static_cast<uint64_t>(prism::csr::kPmpModeNa4 | prism::csr::kPmpX));

  // Re-writing the same legalized value is a no-op with zero architectural changes.
  const auto warl_noop = csrs.WriteWithChanges(prism::csr::kPmpcfg0, cpu, bad_rw_cfg);
  ASSERT_TRUE(warl_noop.ok);
  EXPECT_EQ(warl_noop.changes, prism::csr_change::kNone);

  // 3. Empty TOR rule (`A=TOR` with `pmpaddr0 == 0`) still activates PMP default-deny for S/U.
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpaddr0, cpu, 0ULL).ok);
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpcfg0, cpu, prism::csr::kPmpModeTor).ok);
  EXPECT_TRUE(csrs.HasActivePmp());
  EXPECT_FALSE(csrs.CheckPmpRange(0x8000'0000ULL, 4ULL, PrivMode::SUPERVISOR, prism::csr::kPmpR));
  EXPECT_TRUE(csrs.CheckPmpRange(0x8000'0000ULL, 4ULL, PrivMode::MACHINE, prism::csr::kPmpR));

  // 4. Multi-mode decoding (`NA4`, `TOR`, `NAPOT` 8B & 4 KiB & all-1s) + priority:
  //   - Entry 0: NA4 `[0x8000'1000 .. 0x8000'1003]`, R only (unlocked).
  //   - Entry 1: TOR `[0x8000'1004 .. 0x8000'1FFF]`, R|W (unlocked; lower bound = pmpaddr0 << 2 =
  //   0x8000'1000,
  //              so Entry 0 wins on `[0x8000'1000..0x8000'1003]`, Entry 1 covers
  //              `[0x8000'1004..0x8000'1FFF]`).
  //   - Entry 2: NAPOT 8B `[0x8000'2000 .. 0x8000'2007]`, R|W|X (unlocked).
  //   - Entry 3: NAPOT 4 KiB `[0x8000'4000 .. 0x8000'4FFF]`, L=1, R only (enforced in M-mode!).
  //   - Entry 4: NAPOT all-1s `[0 .. ~0ULL]`, R|X (catch-all fallback for S/U).
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpaddr0, cpu, 0x8000'1000ULL >> 2).ok);
  ASSERT_TRUE(csrs.WriteWithChanges(kPmpaddr1, cpu, 0x8000'2000ULL >> 2).ok);
  ASSERT_TRUE(csrs.WriteWithChanges(kPmpaddr2, cpu, 0x8000'2000ULL >> 2).ok);  // tz=0 -> 8B
  ASSERT_TRUE(
      csrs.WriteWithChanges(kPmpaddr3, cpu, (0x8000'4000ULL >> 2) | 0x1FFULL)  // tz=9 -> 4KiB
          .ok);
  ASSERT_TRUE(csrs.WriteWithChanges(kPmpaddr4, cpu, ~uint64_t{0}).ok);         // tz=54 -> full

  const uint64_t cfg0_multi =
      (static_cast<uint64_t>(prism::csr::kPmpModeNa4 | prism::csr::kPmpR) << 0) |
      (static_cast<uint64_t>(prism::csr::kPmpModeTor | prism::csr::kPmpR | prism::csr::kPmpW)
       << 8) |
      (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpW |
                             prism::csr::kPmpX)
       << 16) |
      (static_cast<uint64_t>(prism::csr::kPmpL | prism::csr::kPmpModeNapot | prism::csr::kPmpR)
       << 24) |
      (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpX)
       << 32);
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpcfg0, cpu, cfg0_multi).ok);

  // Entry 0 (NA4 R-only) overrides Entry 1 (TOR R|W) on `[0x8000'1000..0x8000'1003]`.
  EXPECT_TRUE(csrs.CheckPmpRange(0x8000'1000ULL, 4ULL, PrivMode::SUPERVISOR, prism::csr::kPmpR));
  EXPECT_FALSE(csrs.CheckPmpRange(0x8000'1000ULL, 4ULL, PrivMode::SUPERVISOR, prism::csr::kPmpW));
  EXPECT_TRUE(csrs.CheckPmpRange(0x8000'1004ULL, 4ULL, PrivMode::SUPERVISOR, prism::csr::kPmpW));

  // Partial overlap across Entry 0 / Entry 1 boundary (`[0x8000'1002..0x8000'1005]`) fails for S/U
  // even though both regions grant `R`.
  EXPECT_FALSE(csrs.CheckPmpRange(0x8000'1002ULL, 4ULL, PrivMode::SUPERVISOR, prism::csr::kPmpR));

  // Page `0x8000'1000` is split by NA4 Entry 0 -> NOT uniform for S-mode `R` or `W`.
  EXPECT_FALSE(csrs.CheckPmpPageUniform(0x8000'1000ULL, PrivMode::SUPERVISOR, prism::csr::kPmpR));

  // Entry 2 (8B NAPOT `[0x8000'2000..0x8000'2007]`): exact 8B R|W|X, byte 8 falls through to Entry
  // 4 (R|X).
  EXPECT_TRUE(csrs.CheckPmpRange(0x8000'2000ULL, 8ULL, PrivMode::USER, prism::csr::kPmpW));
  EXPECT_FALSE(csrs.CheckPmpRange(0x8000'2008ULL, 4ULL, PrivMode::USER, prism::csr::kPmpW));
  EXPECT_TRUE(csrs.CheckPmpRange(0x8000'2008ULL, 4ULL, PrivMode::USER, prism::csr::kPmpR));
  EXPECT_TRUE(csrs.CheckPmpRange(0x8000'2008ULL, 4ULL, PrivMode::USER,
                                 prism::csr::kPmpR | prism::csr::kPmpW, /*any_perm=*/true));

  // Entry 3 (4 KiB NAPOT `L=1`, R-only): enforced on M-mode too AND uniform for R across the 4 KiB
  // page!
  EXPECT_TRUE(csrs.CheckPmpRange(0x8000'4000ULL, 8ULL, PrivMode::MACHINE, prism::csr::kPmpR));
  EXPECT_FALSE(csrs.CheckPmpRange(0x8000'4000ULL, 8ULL, PrivMode::MACHINE, prism::csr::kPmpW));
  EXPECT_FALSE(csrs.CheckPmpRange(0x8000'4000ULL, 8ULL, PrivMode::MACHINE, prism::csr::kPmpX));
  EXPECT_TRUE(csrs.CheckPmpPageUniform(0x8000'4000ULL, PrivMode::MACHINE, prism::csr::kPmpR));
  EXPECT_FALSE(csrs.CheckPmpPageUniform(0x8000'4000ULL, PrivMode::MACHINE, prism::csr::kPmpW));

  // Locked `pmpaddr3` ignores writes and reports zero architectural changes.
  const auto locked_wr = csrs.WriteWithChanges(kPmpaddr3, cpu, 0ULL);
  ASSERT_TRUE(locked_wr.ok);
  EXPECT_EQ(locked_wr.changes, prism::csr_change::kNone);

  // 5. M-mode straddling an unlocked entry (`L=0`) onto a lower-priority locked entry (`L=1`):
  // Reset, then place Entry 0 unlocked NA4 `[0x8000'8000..0x8000'8003]` and Entry 1 locked NA4
  // `[0x8000'8004..0x8000'8007]` with `RWX=0`. An 8-byte M-mode write `[0x8000'8000..0x8000'8007]`
  // MUST fail because bytes `4..7` hit locked Entry 1, whereas `[0x8000'8000..0x8000'8003]`
  // succeeds.
  csrs.Reset();
  EXPECT_FALSE(csrs.HasActivePmp());
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpaddr0, cpu, 0x8000'8000ULL >> 2).ok);
  ASSERT_TRUE(csrs.WriteWithChanges(kPmpaddr1, cpu, 0x8000'8004ULL >> 2).ok);
  const uint64_t straddle_cfg =
      (static_cast<uint64_t>(prism::csr::kPmpModeNa4) << 0) |
      (static_cast<uint64_t>(prism::csr::kPmpL | prism::csr::kPmpModeNa4) << 8);
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpcfg0, cpu, straddle_cfg).ok);

  EXPECT_TRUE(csrs.CheckPmpRange(0x8000'8000ULL, 4ULL, PrivMode::MACHINE, prism::csr::kPmpW));
  EXPECT_FALSE(csrs.CheckPmpRange(0x8000'8000ULL, 8ULL, PrivMode::MACHINE, prism::csr::kPmpW));
  EXPECT_FALSE(csrs.CheckPmpPageUniform(0x8000'8000ULL, PrivMode::MACHINE, prism::csr::kPmpR));

  // 6. OpenSBI-style layout (higher-priority denied firmware/MMIO regions above a
  //    catch-all `R|W|X` NAPOT rule): verify the precomputed disjoint `R|W|X`
  //    fast span permits DRAM above firmware while strictly rejecting firmware
  //    and accesses straddling the firmware/DRAM boundary.
  csrs.Reset();
  ASSERT_TRUE(
      csrs.WriteWithChanges(prism::csr::kPmpaddr0, cpu, (0x8000'0000ULL >> 2) | 0x7FFFULL).ok);
  ASSERT_TRUE(csrs.WriteWithChanges(kPmpaddr1, cpu, ~uint64_t{0}).ok);
  const uint64_t opensbi_cfg =
      (static_cast<uint64_t>(prism::csr::kPmpModeNapot) << 0) |  // 256 KiB firmware: S/U denied
      (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpW |
                             prism::csr::kPmpX)
       << 8);
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpcfg0, cpu, opensbi_cfg).ok);

  EXPECT_FALSE(csrs.CheckPmpRange(0x8000'0000ULL, 8ULL, PrivMode::SUPERVISOR, prism::csr::kPmpR));
  EXPECT_FALSE(csrs.CheckPmpRange(0x8003'FFFCULL, 8ULL, PrivMode::SUPERVISOR, prism::csr::kPmpR));
  EXPECT_TRUE(csrs.CheckPmpRange(0x8004'0000ULL, 8ULL, PrivMode::SUPERVISOR, prism::csr::kPmpW));
  EXPECT_TRUE(csrs.CheckPmpPageUniform(0x8004'0000ULL, PrivMode::SUPERVISOR, prism::csr::kPmpX));
  EXPECT_FALSE(csrs.CheckPmpPageUniform(0x8003'F000ULL, PrivMode::SUPERVISOR, prism::csr::kPmpR));
}

TEST(CsrTrapTest, SdtrigMcontrol6DiscoveryWarlNapotAndReentrancyGating) {
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  // 1. Standard probe loop discovers `kNumTriggers` (4) slots; `>= 4` is ignored.
  for (uint64_t i = 0; i < prism::csr::kNumTriggers; ++i) {
    const auto wr = csrs.WriteWithChanges(prism::csr::kTselect, cpu, i);
    ASSERT_TRUE(wr.ok);
    EXPECT_EQ(wr.changes, prism::csr_change::kNone);
    EXPECT_EQ(csrs.Read(prism::csr::kTselect, cpu).value, i);
    EXPECT_EQ(csrs.Read(prism::csr::kTdata1, cpu).value, prism::csr::kMcontrol6Type);
    EXPECT_EQ(csrs.Read(prism::csr::kTinfo, cpu).value, prism::csr::kTinfoValue);
  }
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kTselect, cpu, prism::csr::kNumTriggers).ok);
  EXPECT_EQ(csrs.Read(prism::csr::kTselect, cpu).value, prism::csr::kNumTriggers - 1ULL);

  // `tinfo` is read-only and S/U accesses to trigger CSRs trap as illegal.
  EXPECT_FALSE(csrs.WriteWithChanges(prism::csr::kTinfo, cpu, 0ULL).ok);
  cpu.priv = PrivMode::SUPERVISOR;
  EXPECT_FALSE(csrs.Read(prism::csr::kTselect, cpu).ok);
  EXPECT_FALSE(csrs.Read(prism::csr::kTdata1, cpu).ok);
  EXPECT_FALSE(csrs.Read(prism::csr::kTinfo, cpu).ok);
  cpu.priv = PrivMode::MACHINE;

  // 2. WARL legalization: `dmode`, `select`, `timing`, `action`, `chain`,
  //    unsupported `match=2`, and `tdata3` are legalized to zero.
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kTselect, cpu, 0ULL).ok);
  const uint64_t raw_mctrl = prism::csr::kMcontrol6Type | (1ULL << 59) | (1ULL << 21) |
                             (1ULL << 20) | (1ULL << 12) | (1ULL << 11) | (2ULL << 7) |
                             prism::csr::kMcontrol6M | prism::csr::kMcontrol6S |
                             prism::csr::kMcontrol6U | prism::csr::kMcontrol6Execute;
  const auto wr_t1 = csrs.WriteWithChanges(prism::csr::kTdata1, cpu, raw_mctrl);
  ASSERT_TRUE(wr_t1.ok);
  EXPECT_EQ(wr_t1.changes, prism::csr_change::kTriggers);
  EXPECT_EQ(csrs.Read(prism::csr::kTdata1, cpu).value,
            prism::csr::kMcontrol6Type | prism::csr::kMcontrol6M | prism::csr::kMcontrol6S |
                prism::csr::kMcontrol6U | prism::csr::kMcontrol6Execute);

  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kTdata3, cpu, ~uint64_t{0}).ok);
  EXPECT_EQ(csrs.Read(prism::csr::kTdata3, cpu).value, 0ULL);

  // 3. Exact execute trigger on `0x8000'1008` + `action=0` MIE/SIE re-entrancy gating.
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kTdata2, cpu, 0x8000'1008ULL).ok);
  EXPECT_TRUE(csrs.HasExecTriggerOnPage(0x8000'1000ULL, PrivMode::MACHINE));
  EXPECT_FALSE(csrs.HasExecTriggerOnPage(0x8000'2000ULL, PrivMode::MACHINE));

  // M-mode with `MIE == 0` suppresses `action=0` firing while page gate stays armed.
  prism::Addr tval = 0;
  EXPECT_FALSE(csrs.MatchExecTrigger(0x8000'1008ULL, PrivMode::MACHINE, tval));

  // Enabling `MIE == 1` fires immediately and latches `hit0`.
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kMstatus, cpu, prism::csr::kMstatusMie).ok);
  EXPECT_TRUE(csrs.MatchExecTrigger(0x8000'1008ULL, PrivMode::MACHINE, tval));
  EXPECT_EQ(tval, 0x8000'1008ULL);
  EXPECT_NE(csrs.Read(prism::csr::kTdata1, cpu).value & prism::csr::kMcontrol6Hit0, 0ULL);

  // S-mode with `medeleg[3] == 1` suppresses when `SIE == 0` and fires when `SIE == 1`.
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kMedeleg, cpu, uint64_t{1} << 3).ok);
  EXPECT_FALSE(csrs.MatchExecTrigger(0x8000'1008ULL, PrivMode::SUPERVISOR, tval));
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kMstatus, cpu,
                                    prism::csr::kMstatusMie | prism::csr::kMstatusSie)
                  .ok);
  EXPECT_TRUE(csrs.MatchExecTrigger(0x8000'1008ULL, PrivMode::SUPERVISOR, tval));

  // 4. NAPOT data store trigger (`0x8000'2003` -> 8-byte range `[0x8000'2000..0x8000'2007]`).
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kTselect, cpu, 1ULL).ok);
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kTdata2, cpu, 0x8000'2003ULL).ok);
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kTdata1, cpu,
                                    prism::csr::kMcontrol6Type | prism::csr::kMcontrol6MatchNapot |
                                        prism::csr::kMcontrol6M | prism::csr::kMcontrol6Store)
                  .ok);

  EXPECT_TRUE(csrs.HasDataTriggerOnPage(0x8000'2000ULL, PrivMode::MACHINE, /*is_write=*/true));
  EXPECT_FALSE(csrs.HasDataTriggerOnPage(0x8000'2000ULL, PrivMode::MACHINE, /*is_write=*/false));
  EXPECT_FALSE(csrs.MatchDataTrigger(0x8000'2000ULL, 8ULL, PrivMode::MACHINE, PrivMode::MACHINE,
                                     /*is_read=*/true, /*is_write=*/false, tval));
  EXPECT_TRUE(csrs.MatchDataTrigger(0x8000'1FFCULL, 8ULL, PrivMode::MACHINE, PrivMode::MACHINE,
                                    /*is_read=*/false, /*is_write=*/true, tval));
  EXPECT_EQ(tval, 0x8000'2000ULL);
  EXPECT_FALSE(csrs.MatchDataTrigger(0x8000'2008ULL, 4ULL, PrivMode::MACHINE, PrivMode::MACHINE,
                                     /*is_read=*/false, /*is_write=*/true, tval));

  // 5. `Reset()` restores `tselect = 0`, disabled `mcontrol6`, and clears active masks.
  csrs.Reset();
  EXPECT_EQ(csrs.Read(prism::csr::kTselect, cpu).value, 0ULL);
  EXPECT_EQ(csrs.Read(prism::csr::kTdata1, cpu).value, prism::csr::kMcontrol6Type);
  EXPECT_FALSE(csrs.HasExecTriggerOnPage(0x8000'1000ULL, PrivMode::MACHINE));
  EXPECT_FALSE(csrs.HasDataTriggerOnPage(0x8000'2000ULL, PrivMode::MACHINE, /*is_write=*/true));
}

TEST(CsrTrapTest, WatchpointRangeAndPageMatchingEdgeCases) {
  const std::vector<prism::Watchpoint> wps = {
      {.addr = 0x8000'1FFCULL, .len = 8ULL, .type = prism::WatchpointType::WRITE},
      {.addr = 0x8000'3010ULL, .len = 4ULL, .type = prism::WatchpointType::READ},
      {.addr = 0xFFFF'FFFF'FFFF'FFFCULL, .len = 8ULL, .type = prism::WatchpointType::ACCESS},
  };

  // Cross-page write watchpoint covers both `0x8000'1000` and `0x8000'2000` for writes only.
  EXPECT_TRUE(prism::WatchpointsCoverPage(wps, 0x8000'1000ULL, /*is_write=*/true));
  EXPECT_TRUE(prism::WatchpointsCoverPage(wps, 0x8000'2000ULL, /*is_write=*/true));
  EXPECT_FALSE(prism::WatchpointsCoverPage(wps, 0x8000'1000ULL, /*is_write=*/false));
  EXPECT_FALSE(prism::WatchpointsCoverPage(wps, 0x8000'2000ULL, /*is_write=*/false));

  // Read-only watchpoint covers `0x8000'3000` for reads only.
  EXPECT_TRUE(prism::WatchpointsCoverPage(wps, 0x8000'3000ULL, /*is_write=*/false));
  EXPECT_FALSE(prism::WatchpointsCoverPage(wps, 0x8000'3000ULL, /*is_write=*/true));

  // Top-of-64-bit-space saturating range does not wrap onto page 0.
  EXPECT_TRUE(prism::WatchpointsCoverPage(wps, 0xFFFF'FFFF'FFFF'F000ULL, /*is_write=*/true));
  EXPECT_TRUE(prism::WatchpointsCoverPage(wps, 0xFFFF'FFFF'FFFF'F000ULL, /*is_write=*/false));
  EXPECT_FALSE(prism::WatchpointsCoverPage(wps, 0x0ULL, /*is_write=*/true));

  prism::WatchpointHit hit{};
  EXPECT_TRUE(prism::MatchWatchpoint(wps, 0x8000'1FF8ULL, 8ULL, /*is_read=*/false,
                                     /*is_write=*/true, hit));
  EXPECT_EQ(hit.type, prism::WatchpointType::WRITE);
  EXPECT_EQ(hit.addr, 0x8000'1FFCULL);

  EXPECT_FALSE(prism::MatchWatchpoint(wps, 0x8000'3010ULL, 4ULL, /*is_read=*/false,
                                      /*is_write=*/true, hit));
  EXPECT_TRUE(prism::MatchWatchpoint(wps, 0x8000'3012ULL, 2ULL, /*is_read=*/true,
                                     /*is_write=*/false, hit));
  EXPECT_EQ(hit.type, prism::WatchpointType::READ);
  EXPECT_EQ(hit.addr, 0x8000'3012ULL);
}

TEST(CsrTrapTest, DecodeMppAndEffectiveDataPrivRespectIsaAndMprv) {
  auto encode_mpp = [](uint64_t mpp_val) { return mpp_val << prism::csr::kMstatusMppShift; };

  // 1. M-only ISA (`!HasUser() && !HasSupervisor()`): reset `MPP` is `MACHINE` (3),
  //    and both `DecodeMpp` and `EffectiveDataPriv` clamp all `MPP` encodings to `MACHINE`.
  {
    IsaConfig m_only = IsaConfig::Parse("rv64imac_zicsr").Value();
    m_only.SetSupervisor(false);
    m_only.SetUser(false);

    CsrBank csrs(m_only);
    EXPECT_EQ((csrs.Mstatus() & prism::csr::kMstatusMppMask) >> prism::csr::kMstatusMppShift,
              static_cast<uint64_t>(PrivMode::MACHINE));

    EXPECT_EQ(prism::DecodeMpp(0ULL, m_only), PrivMode::MACHINE);
    EXPECT_EQ(prism::DecodeMpp(encode_mpp(1ULL), m_only), PrivMode::MACHINE);
    EXPECT_EQ(prism::DecodeMpp(encode_mpp(2ULL), m_only), PrivMode::MACHINE);
    EXPECT_EQ(prism::DecodeMpp(encode_mpp(3ULL), m_only), PrivMode::MACHINE);

    CpuState cpu{};
    cpu.priv = PrivMode::MACHINE;
    bool context_changed = false;
    // Set `MPRV=1` (`MPP` stays `MACHINE` on write because `!HasUser()`).
    ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusMprv, context_changed));
    EXPECT_EQ(prism::EffectiveDataPriv(cpu, csrs), PrivMode::MACHINE);

    // Also verify `DecodeMpp` clamps raw `MPRV=1, MPP=0` to `MACHINE`.
    EXPECT_EQ(prism::DecodeMpp(prism::csr::kMstatusMprv, m_only), PrivMode::MACHINE);

    // Verify `Sdtrig` `MatchDataTrigger` honors M-only `EffectiveDataPriv` under `MPRV=1`.
    ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kTselect, cpu, 0ULL).ok);
    ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kTdata2, cpu, 0x8000'1000ULL).ok);
    ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kTdata1, cpu,
                                      prism::csr::kMcontrol6Type | prism::csr::kMcontrol6M |
                                          prism::csr::kMcontrol6Load)
                    .ok);
    ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kMstatus, cpu,
                                      prism::csr::kMstatusMie | prism::csr::kMstatusMprv)
                    .ok);
    prism::Addr tval = 0;
    EXPECT_TRUE(csrs.MatchDataTrigger(0x8000'1000ULL, 4ULL, cpu.priv,
                                      prism::EffectiveDataPriv(cpu, csrs), /*is_read=*/true,
                                      /*is_write=*/false, tval));
  }

  // 2. M+U ISA (`HasUser() && !HasSupervisor()`): `MPP=1` (S) is unimplemented and maps to `USER`,
  //    reserved `MPP=2` maps to `USER`, `MPP=0` -> `USER`, `MPP=3` -> `MACHINE`.
  {
    IsaConfig mu_isa = IsaConfig::Parse("rv64imac_zicsr").Value();
    mu_isa.SetSupervisor(false);
    mu_isa.SetUser(true);

    EXPECT_EQ(prism::DecodeMpp(encode_mpp(0ULL), mu_isa), PrivMode::USER);
    EXPECT_EQ(prism::DecodeMpp(encode_mpp(1ULL), mu_isa), PrivMode::USER);
    EXPECT_EQ(prism::DecodeMpp(encode_mpp(2ULL), mu_isa), PrivMode::USER);
    EXPECT_EQ(prism::DecodeMpp(encode_mpp(3ULL), mu_isa), PrivMode::MACHINE);

    CsrBank csrs(mu_isa);
    CpuState cpu{};
    cpu.priv = PrivMode::MACHINE;
    bool context_changed = false;

    ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusMprv | encode_mpp(0ULL),
                           context_changed));
    EXPECT_EQ(prism::EffectiveDataPriv(cpu, csrs), PrivMode::USER);

    ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusMprv | encode_mpp(3ULL),
                           context_changed));
    EXPECT_EQ(prism::EffectiveDataPriv(cpu, csrs), PrivMode::MACHINE);

    // `MPRV=0` returns `cpu.priv`.
    ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, encode_mpp(0ULL), context_changed));
    EXPECT_EQ(prism::EffectiveDataPriv(cpu, csrs), PrivMode::MACHINE);

    // `cpu.priv != MACHINE` returns `cpu.priv` even if `MPRV=1`.
    ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusMprv | encode_mpp(3ULL),
                           context_changed));
    cpu.priv = PrivMode::USER;
    EXPECT_EQ(prism::EffectiveDataPriv(cpu, csrs), PrivMode::USER);
  }

  // 3. M+S+U ISA (`HasUser() && HasSupervisor()`): `MPP={0,1,2,3}` map to
  //    `{USER, SUPERVISOR, USER, MACHINE}` when `MPRV=1`.
  {
    const IsaConfig msu_isa = MakePhase1Isa();
    EXPECT_EQ(prism::DecodeMpp(encode_mpp(0ULL), msu_isa), PrivMode::USER);
    EXPECT_EQ(prism::DecodeMpp(encode_mpp(1ULL), msu_isa), PrivMode::SUPERVISOR);
    EXPECT_EQ(prism::DecodeMpp(encode_mpp(2ULL), msu_isa), PrivMode::USER);
    EXPECT_EQ(prism::DecodeMpp(encode_mpp(3ULL), msu_isa), PrivMode::MACHINE);

    CsrBank csrs(msu_isa);
    CpuState cpu{};
    cpu.priv = PrivMode::MACHINE;
    bool context_changed = false;

    ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusMprv | encode_mpp(0ULL),
                           context_changed));
    EXPECT_EQ(prism::EffectiveDataPriv(cpu, csrs), PrivMode::USER);

    ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusMprv | encode_mpp(1ULL),
                           context_changed));
    EXPECT_EQ(prism::EffectiveDataPriv(cpu, csrs), PrivMode::SUPERVISOR);

    ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusMprv | encode_mpp(3ULL),
                           context_changed));
    EXPECT_EQ(prism::EffectiveDataPriv(cpu, csrs), PrivMode::MACHINE);

    // `MPRV=0` returns `cpu.priv`.
    ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, encode_mpp(1ULL), context_changed));
    EXPECT_EQ(prism::EffectiveDataPriv(cpu, csrs), PrivMode::MACHINE);

    // `cpu.priv == SUPERVISOR` ignores `MPRV=1` and returns `SUPERVISOR`.
    ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, prism::csr::kMstatusMprv | encode_mpp(3ULL),
                           context_changed));
    cpu.priv = PrivMode::SUPERVISOR;
    EXPECT_EQ(prism::EffectiveDataPriv(cpu, csrs), PrivMode::SUPERVISOR);
  }
}

TEST(CsrTrapTest, StaticTableStorageFootprintAndIsaFilteredMetadata) {
  // Confirm the per-hart 8 KiB CSR address lookup array has been replaced by
  // the shared `.rodata` static table.
  static_assert(sizeof(CsrBank) < 2048U,
                "CsrBank must not embed a per-hart 4096-entry lookup table");
  EXPECT_EQ(CsrBank::BuiltinCsrs().size(), 62U);

  auto collect_addrs = [](const std::vector<CsrMeta>& metas) {
    std::unordered_map<uint16_t, std::string> by_addr;
    for (const CsrMeta& meta : metas) {
      EXPECT_TRUE(by_addr.emplace(meta.addr, meta.name).second)
          << "Duplicate CSR addr 0x" << std::hex << meta.addr;
    }
    return by_addr;
  };

  // 1. Full `rv64gc_zicntr_sstc` with S-mode enables all 62 built-in CSRs.
  {
    const IsaConfig full_isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
    const CsrBank csrs(full_isa);
    const auto metas = csrs.ImplementedCsrs();
    EXPECT_EQ(metas.size(), 62U);

    const auto by_addr = collect_addrs(metas);
    EXPECT_TRUE(by_addr.contains(prism::csr::kFflags));
    EXPECT_TRUE(by_addr.contains(prism::csr::kCycle));
    EXPECT_TRUE(by_addr.contains(prism::csr::kStimecmp));
    EXPECT_TRUE(by_addr.contains(prism::csr::kSatp));
    EXPECT_TRUE(by_addr.contains(prism::csr::kMstatus));
    EXPECT_TRUE(by_addr.contains(prism::csr::kTinfo));
    EXPECT_TRUE(csrs.IsImplemented(prism::csr::kStimecmp));
    EXPECT_FALSE(csrs.IsImplemented(0xFFFU));
    EXPECT_FALSE(csrs.IsImplemented(4096U));
  }

  // 2. `rv64imac` (S-mode enabled, without F/Zicntr/Sstc) exposes 55 CSRs
  //    (`62 - 3(F) - 3(Zicntr) - 1(Sstc)`).
  {
    const IsaConfig imac_isa = IsaConfig::Parse("rv64imac").Value();
    const CsrBank csrs(imac_isa);
    const auto metas = csrs.ImplementedCsrs();
    EXPECT_EQ(metas.size(), 55U);

    const auto by_addr = collect_addrs(metas);
    EXPECT_FALSE(by_addr.contains(prism::csr::kFflags));
    EXPECT_FALSE(by_addr.contains(prism::csr::kFrm));
    EXPECT_FALSE(by_addr.contains(prism::csr::kFcsr));
    EXPECT_FALSE(by_addr.contains(prism::csr::kCycle));
    EXPECT_FALSE(by_addr.contains(prism::csr::kTime));
    EXPECT_FALSE(by_addr.contains(prism::csr::kInstret));
    EXPECT_FALSE(by_addr.contains(prism::csr::kStimecmp));
    EXPECT_TRUE(by_addr.contains(prism::csr::kSstatus));
    EXPECT_TRUE(by_addr.contains(prism::csr::kSatp));
    EXPECT_TRUE(by_addr.contains(prism::csr::kMstatus));
    EXPECT_FALSE(csrs.IsImplemented(prism::csr::kFcsr));
    EXPECT_FALSE(csrs.IsImplemented(prism::csr::kCycle));
    EXPECT_FALSE(csrs.IsImplemented(prism::csr::kStimecmp));
    EXPECT_TRUE(csrs.IsImplemented(prism::csr::kSatp));
  }

  // 3. `rv64i` with S-mode disabled exposes exactly 44 CSRs (`62 - 12(S) -
  //    3(F) - 3(Zicntr)`), and all 12 S-mode CSRs must fail across both
  //    architectural and debugger read/write paths.
  {
    IsaConfig no_s_isa = IsaConfig::Parse("rv64i").Value();
    no_s_isa.SetSupervisor(false);

    CsrBank csrs(no_s_isa);
    CpuState cpu{};
    cpu.priv = PrivMode::MACHINE;

    const auto metas = csrs.ImplementedCsrs();
    EXPECT_EQ(metas.size(), 44U);
    const auto by_addr = collect_addrs(metas);

    constexpr std::array<uint16_t, 12> kSupervisorCsrs = {
        prism::csr::kSstatus, prism::csr::kSie,      prism::csr::kStvec,    prism::csr::kScounteren,
        prism::csr::kSenvcfg, prism::csr::kSscratch, prism::csr::kSepc,     prism::csr::kScause,
        prism::csr::kStval,   prism::csr::kSip,      prism::csr::kStimecmp, prism::csr::kSatp,
    };

    for (const uint16_t addr : kSupervisorCsrs) {
      EXPECT_FALSE(by_addr.contains(addr)) << "S-mode CSR 0x" << std::hex << addr;
      EXPECT_FALSE(csrs.IsImplemented(addr)) << "S-mode CSR 0x" << std::hex << addr;
      EXPECT_FALSE(csrs.Read(addr, cpu).ok) << "S-mode CSR 0x" << std::hex << addr;
      EXPECT_FALSE(csrs.WriteWithChanges(addr, cpu, 0ULL).ok)
          << "S-mode CSR 0x" << std::hex << addr;
      EXPECT_FALSE(csrs.DebugRead(addr, cpu).ok) << "S-mode CSR 0x" << std::hex << addr;
      EXPECT_FALSE(csrs.DebugWriteWithChanges(addr, cpu, 0ULL).ok)
          << "S-mode CSR 0x" << std::hex << addr;
    }

    // M-mode CSRs remain accessible when S-mode is disabled.
    EXPECT_TRUE(csrs.IsImplemented(prism::csr::kMstatus));
    EXPECT_TRUE(csrs.Read(prism::csr::kMstatus, cpu).ok);
    EXPECT_TRUE(csrs.DebugRead(prism::csr::kMstatus, cpu).ok);
  }
}

TEST(CsrTrapTest, CustomCsrOverridesBuiltinAddressWithPrecedenceAndDeduplication) {
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  CsrBank csrs(isa);
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  // Baseline write to built-in `mscratch` (`0x340`).
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kMscratch, cpu, 0x1111ULL).ok);
  EXPECT_EQ(csrs.Read(prism::csr::kMscratch, cpu).value, 0x1111ULL);

  // Register a custom CSR overriding `mscratch` (`0x340`).
  uint64_t override_backing = 0xCAFE'BABEULL;
  CsrDescriptor override_desc{};
  override_desc.addr = prism::csr::kMscratch;
  override_desc.name = "custom_mscratch";
  override_desc.min_priv = PrivMode::MACHINE;
  override_desc.read_only = false;
  override_desc.write_changes = prism::csr_change::kInterruptOrTrapCtrl;
  override_desc.read = [&override_backing](const CsrBank&, const CpuState&) {
    return override_backing;
  };
  override_desc.write = [&override_backing](CsrBank&, CpuState&, uint64_t val) {
    override_backing = val ^ 0xFFULL;
  };
  ASSERT_TRUE(csrs.RegisterCsr(std::move(override_desc)).IsOk());

  // Custom overlay takes precedence on architectural and debugger read/write.
  EXPECT_TRUE(csrs.IsImplemented(prism::csr::kMscratch));
  const auto rd = csrs.Read(prism::csr::kMscratch, cpu);
  ASSERT_TRUE(rd.ok);
  EXPECT_EQ(rd.value, 0xCAFE'BABEULL);

  const auto dbg_rd = csrs.DebugRead(prism::csr::kMscratch, cpu);
  ASSERT_TRUE(dbg_rd.ok);
  EXPECT_EQ(dbg_rd.value, 0xCAFE'BABEULL);

  const auto wr = csrs.WriteWithChanges(prism::csr::kMscratch, cpu, 0x4200ULL);
  ASSERT_TRUE(wr.ok);
  EXPECT_EQ(wr.changes, prism::csr_change::kInterruptOrTrapCtrl);
  EXPECT_EQ(csrs.Read(prism::csr::kMscratch, cpu).value, 0x42FFULL);

  const auto dbg_wr = csrs.DebugWriteWithChanges(prism::csr::kMscratch, cpu, 0x5500ULL);
  ASSERT_TRUE(dbg_wr.ok);
  EXPECT_EQ(dbg_wr.changes, prism::csr_change::kInterruptOrTrapCtrl);
  EXPECT_EQ(csrs.DebugRead(prism::csr::kMscratch, cpu).value, 0x55FFULL);

  // `ImplementedCsrs()` must emit address `0x340` exactly once with the custom
  // name and preserve the total count (still 62).
  const auto metas = csrs.ImplementedCsrs();
  EXPECT_EQ(metas.size(), 62U);

  std::size_t mscratch_count = 0U;
  std::string mscratch_name;
  for (const CsrMeta& meta : metas) {
    if (meta.addr == prism::csr::kMscratch) {
      ++mscratch_count;
      mscratch_name = meta.name;
    }
  }
  EXPECT_EQ(mscratch_count, 1U);
  EXPECT_EQ(mscratch_name, "custom_mscratch");
}

TEST(CsrTrapTest, PmpUnitDirectModesLockEnforcementAndReset) {
  prism::PmpUnit pmp;
  constexpr uint16_t kAddr0 = prism::csr::kPmpaddr0;
  constexpr uint16_t kAddr1 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 1U);
  constexpr uint16_t kAddr2 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 2U);

  EXPECT_FALSE(pmp.HasActive());
  EXPECT_TRUE(pmp.CheckRange(0x8000'0000ULL, 8ULL, PrivMode::USER, prism::csr::kPmpW));
  EXPECT_TRUE(pmp.CheckPageUniform(0x8000'0000ULL, PrivMode::SUPERVISOR, prism::csr::kPmpR));

  // Configure:
  //   - Entry 0: NA4 `[0x8000'1000..0x8000'1003]` R-only (unlocked).
  //   - Entry 1: TOR `[0x8000'1004..0x8000'1FFF]` L=1, R|W (locks BOTH `pmpaddr1` and `pmpaddr0`!).
  //   - Entry 2: NAPOT 4 KiB `[0x8000'4000..0x8000'4FFF]` R|W|X (unlocked).
  EXPECT_TRUE(pmp.WriteAddr(kAddr0, 0x8000'1000ULL >> 2));
  EXPECT_FALSE(pmp.WriteAddr(kAddr0, 0x8000'1000ULL >> 2));  // Identical write returns false.
  EXPECT_TRUE(pmp.WriteAddr(kAddr1, 0x8000'2000ULL >> 2));
  EXPECT_TRUE(pmp.WriteAddr(kAddr2, (0x8000'4000ULL >> 2) | 0x1FFULL));

  const uint64_t cfg0 = (static_cast<uint64_t>(prism::csr::kPmpModeNa4 | prism::csr::kPmpR) << 0) |
                        (static_cast<uint64_t>(prism::csr::kPmpL | prism::csr::kPmpModeTor |
                                               prism::csr::kPmpR | prism::csr::kPmpW)
                         << 8) |
                        (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR |
                                               prism::csr::kPmpW | prism::csr::kPmpX)
                         << 16);
  EXPECT_TRUE(pmp.WriteCfg(prism::csr::kPmpcfg0, cfg0));
  EXPECT_FALSE(pmp.WriteCfg(prism::csr::kPmpcfg0, cfg0));
  EXPECT_TRUE(pmp.HasActive());

  // Verify self-lock on `pmpaddr1` AND next-region TOR-lock on `pmpaddr0`.
  EXPECT_FALSE(pmp.WriteAddr(kAddr1, 0ULL));
  EXPECT_FALSE(pmp.WriteAddr(kAddr0, 0ULL));
  EXPECT_EQ(pmp.ReadAddr(kAddr0), 0x8000'1000ULL >> 2);
  EXPECT_EQ(pmp.ReadAddr(kAddr1), 0x8000'2000ULL >> 2);

  // Attempting to clear locked lane 1 in `pmpcfg0` leaves lane 1 intact.
  EXPECT_TRUE(pmp.WriteCfg(prism::csr::kPmpcfg0, 0ULL));
  EXPECT_EQ((pmp.ReadCfg(prism::csr::kPmpcfg0) >> 8) & 0xFFULL,
            static_cast<uint64_t>(prism::csr::kPmpL | prism::csr::kPmpModeTor | prism::csr::kPmpR |
                                  prism::csr::kPmpW));

  // Re-enable Entry 2 (NAPOT 4 KiB R|W|X) and check uniform page vs TOR boundary.
  EXPECT_TRUE(pmp.WriteCfg(prism::csr::kPmpcfg0, cfg0));
  EXPECT_FALSE(pmp.CheckPageUniform(0x8000'1000ULL, PrivMode::SUPERVISOR, prism::csr::kPmpR));
  EXPECT_TRUE(pmp.CheckPageUniform(0x8000'4000ULL, PrivMode::SUPERVISOR, prism::csr::kPmpW));
  EXPECT_FALSE(pmp.CheckRange(0x8000'1004ULL, 4ULL, PrivMode::MACHINE, prism::csr::kPmpX));
  EXPECT_TRUE(pmp.CheckRange(0x8000'1004ULL, 4ULL, PrivMode::MACHINE, prism::csr::kPmpW));

  // Hardware reset clears all rules including locked entries.
  pmp.Reset();
  EXPECT_FALSE(pmp.HasActive());
  EXPECT_EQ(pmp.ReadCfg(prism::csr::kPmpcfg0), 0ULL);
  EXPECT_EQ(pmp.ReadAddr(kAddr1), 0ULL);
  EXPECT_TRUE(pmp.WriteAddr(kAddr0, 0x100ULL));
}

TEST(CsrTrapTest, TriggerUnitDirectLegalizationMatchingSuppressionAndReset) {
  prism::TriggerUnit triggers;
  IsaConfig m_only = IsaConfig::Parse("rv64imac_zicsr").Value();
  m_only.SetSupervisor(false);
  m_only.SetUser(false);
  const IsaConfig full_isa = MakePhase1Isa();

  EXPECT_EQ(prism::TriggerUnit::ReadTinfo(), prism::csr::kTinfoValue);

  // WARL `tselect` rejects out-of-range indices.
  triggers.WriteTselect(2ULL);
  EXPECT_EQ(triggers.ReadTselect(), 2ULL);
  triggers.WriteTselect(prism::csr::kNumTriggers);
  EXPECT_EQ(triggers.ReadTselect(), 2ULL);

  // M-only ISA strips `s` and `u` privilege bits from `mcontrol6`.
  const uint64_t exec_all_privs = prism::csr::kMcontrol6Type | prism::csr::kMcontrol6M |
                                  prism::csr::kMcontrol6S | prism::csr::kMcontrol6U |
                                  prism::csr::kMcontrol6Execute;
  EXPECT_TRUE(triggers.WriteTdata(prism::csr::kTdata1, exec_all_privs, m_only));
  EXPECT_EQ(triggers.ReadTdata(prism::csr::kTdata1),
            prism::csr::kMcontrol6Type | prism::csr::kMcontrol6M | prism::csr::kMcontrol6Execute);
  EXPECT_FALSE(triggers.WriteTdata(prism::csr::kTdata1, exec_all_privs, m_only));

  // Arm exact execute trigger at `0x8000'1004` and verify MIE/SIE suppression.
  EXPECT_TRUE(triggers.WriteTdata(prism::csr::kTdata1, exec_all_privs, full_isa));
  EXPECT_TRUE(triggers.WriteTdata(prism::csr::kTdata2, 0x8000'1004ULL, full_isa));
  EXPECT_FALSE(triggers.WriteTdata(prism::csr::kTdata3, ~uint64_t{0}, full_isa));
  EXPECT_TRUE(triggers.HasExecOnPage(0x8000'1000ULL, PrivMode::MACHINE));
  EXPECT_FALSE(triggers.HasExecOnPage(0x8000'2000ULL, PrivMode::MACHINE));

  prism::Addr tval = 0;
  // M-mode suppressed when `mstatus.MIE == 0`, active when `MIE == 1`.
  EXPECT_FALSE(triggers.MatchExec(0x8000'1004ULL, PrivMode::MACHINE, /*mstatus=*/0ULL,
                                  /*medeleg=*/0ULL, tval));
  EXPECT_TRUE(triggers.MatchExec(0x8000'1004ULL, PrivMode::MACHINE, prism::csr::kMstatusMie,
                                 /*medeleg=*/0ULL, tval));
  EXPECT_EQ(tval, 0x8000'1004ULL);
  EXPECT_NE(triggers.ReadTdata(prism::csr::kTdata1) & prism::csr::kMcontrol6Hit0, 0ULL);

  // S-mode suppressed when `medeleg[3] == 1 && SIE == 0`, active when `SIE == 1`.
  constexpr uint64_t kBreakDeleg = uint64_t{1} << 3;
  EXPECT_FALSE(triggers.MatchExec(0x8000'1004ULL, PrivMode::SUPERVISOR, /*mstatus=*/0ULL,
                                  kBreakDeleg, tval));
  EXPECT_TRUE(triggers.MatchExec(0x8000'1004ULL, PrivMode::SUPERVISOR, prism::csr::kMstatusSie,
                                 kBreakDeleg, tval));

  // Arm NAPOT load trigger `[0x8000'3000..0x8000'3007]` on slot 0 and verify `MatchData`.
  triggers.WriteTselect(0ULL);
  EXPECT_TRUE(triggers.WriteTdata(prism::csr::kTdata2, 0x8000'3003ULL, full_isa));
  EXPECT_TRUE(triggers.WriteTdata(prism::csr::kTdata1,
                                  prism::csr::kMcontrol6Type | prism::csr::kMcontrol6MatchNapot |
                                      prism::csr::kMcontrol6S | prism::csr::kMcontrol6Load,
                                  full_isa));
  EXPECT_TRUE(triggers.HasDataOnPage(0x8000'3000ULL, PrivMode::SUPERVISOR, /*is_write=*/false));
  EXPECT_FALSE(triggers.HasDataOnPage(0x8000'3000ULL, PrivMode::SUPERVISOR, /*is_write=*/true));
  EXPECT_TRUE(triggers.MatchData(0x8000'2FFCULL, 8ULL, PrivMode::SUPERVISOR, PrivMode::SUPERVISOR,
                                 /*is_read=*/true, /*is_write=*/false, prism::csr::kMstatusSie,
                                 kBreakDeleg, tval));
  EXPECT_EQ(tval, 0x8000'3000ULL);

  // `Reset()` clears all slots, `tselect`, and cached masks.
  triggers.Reset();
  EXPECT_EQ(triggers.ReadTselect(), 0ULL);
  EXPECT_EQ(triggers.ReadTdata(prism::csr::kTdata1), prism::csr::kMcontrol6Type);
  EXPECT_FALSE(triggers.HasExecOnPage(0x8000'1000ULL, PrivMode::MACHINE));
  EXPECT_FALSE(triggers.HasDataOnPage(0x8000'3000ULL, PrivMode::SUPERVISOR, /*is_write=*/false));
}

TEST(CsrTrapTest, ApplyCsrChangesMapsArchitecturalDomainsToRuntimeActions) {
  const IsaConfig isa = MakePhase1Isa();
  CsrBank csrs(isa);
  CpuState cpu{};
  prism::AddressSpace bus(0x8000'0000ULL, 0x10000ULL);
  prism::SoftTlb tlb;
  prism::Mmu mmu(bus, tlb);

  uint8_t* const dummy_page = bus.DramHostPtr(0x8000'0000ULL, prism::kPageSize);
  ASSERT_NE(dummy_page, nullptr);

  constexpr uint64_t kUserVa = 0x0000'1000ULL;
  constexpr uint64_t kSupVa = 0x0000'2000ULL;
  constexpr uint64_t kSupSumVa = 0x0000'3000ULL;
  constexpr uint64_t kMachPa = 0x8000'4000ULL;

  // Enable Sv39 in S-mode so `SyncActiveTlb` switches between `SUPERVISOR` and `SUPERVISOR_SUM`.
  cpu.priv = PrivMode::MACHINE;
  cpu.tlb_ptr = tlb.Data();
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kSatp, cpu,
                                    (8ULL << prism::csr::kSatpModeShift) | 0x80000ULL)
                  .ok);
  cpu.priv = PrivMode::SUPERVISOR;
  mmu.SyncActiveTlb(cpu, csrs);
  ASSERT_EQ(tlb.ActiveBank(), prism::TlbBank::SUPERVISOR);

  auto seed_all_banks = [&]() {
    const prism::TlbBank saved = tlb.ActiveBank();
    tlb.SetActiveBank(prism::TlbBank::USER);
    tlb.InstallRead(kUserVa, dummy_page);
    tlb.SetActiveBank(prism::TlbBank::SUPERVISOR);
    tlb.InstallRead(kSupVa, dummy_page);
    tlb.SetActiveBank(prism::TlbBank::SUPERVISOR_SUM);
    tlb.InstallRead(kSupSumVa, dummy_page);
    tlb.SetActiveBank(prism::TlbBank::MACHINE);
    tlb.InstallRead(kMachPa, dummy_page);
    tlb.SetActiveBank(saved);
  };

  auto bank_warm = [&](prism::TlbBank bank, uint64_t va) {
    return tlb.EntryFor(bank, va).read_tag == (va & ~prism::kPageMask);
  };

  int vaddr_flushes = 0;
  auto flush_vaddr = [&vaddr_flushes]() { ++vaddr_flushes; };

  // 1. `kNone`: complete no-op (preserves `exec_budget`, TLB, and vaddr cache).
  seed_all_banks();
  cpu.exec_budget = 64;
  prism::ApplyCsrChanges(prism::csr_change::kNone, cpu, csrs, &mmu, &tlb, flush_vaddr);
  EXPECT_EQ(cpu.exec_budget, 64);
  EXPECT_EQ(vaddr_flushes, 0);
  EXPECT_TRUE(bank_warm(prism::TlbBank::SUPERVISOR, kSupVa));
  EXPECT_TRUE(bank_warm(prism::TlbBank::MACHINE, kMachPa));

  // 2. `kInterruptOrTrapCtrl`: zeroes `exec_budget` only (no TLB or vaddr flush).
  cpu.exec_budget = 64;
  prism::ApplyCsrChanges(prism::csr_change::kInterruptOrTrapCtrl, cpu, csrs, &mmu, &tlb,
                         flush_vaddr);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(vaddr_flushes, 0);
  EXPECT_TRUE(bank_warm(prism::TlbBank::USER, kUserVa));
  EXPECT_TRUE(bank_warm(prism::TlbBank::SUPERVISOR, kSupVa));
  EXPECT_TRUE(bank_warm(prism::TlbBank::MACHINE, kMachPa));

  // 3. `kExecMode`: flushes vaddr cache + zeroes `exec_budget`, leaves all 4 TLB banks warm.
  cpu.exec_budget = 64;
  prism::ApplyCsrChanges(prism::csr_change::kExecMode, cpu, csrs, &mmu, &tlb, flush_vaddr);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(vaddr_flushes, 1);
  EXPECT_TRUE(bank_warm(prism::TlbBank::USER, kUserVa));
  EXPECT_TRUE(bank_warm(prism::TlbBank::SUPERVISOR, kSupVa));
  EXPECT_TRUE(bank_warm(prism::TlbBank::SUPERVISOR_SUM, kSupSumVa));
  EXPECT_TRUE(bank_warm(prism::TlbBank::MACHINE, kMachPa));

  // 4. `kTranslationMode`: syncs active SoftTLB bank (`SUPERVISOR` -> `SUPERVISOR_SUM`) + zeroes
  //    `exec_budget`, without flushing any TLB entries or vaddr cache.
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kSstatus, cpu, prism::csr::kSstatusSum).ok);
  cpu.exec_budget = 64;
  prism::ApplyCsrChanges(prism::csr_change::kTranslationMode, cpu, csrs, &mmu, &tlb, flush_vaddr);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(vaddr_flushes, 1);
  EXPECT_EQ(tlb.ActiveBank(), prism::TlbBank::SUPERVISOR_SUM);
  EXPECT_EQ(cpu.tlb_ptr, tlb.Data(prism::TlbBank::SUPERVISOR_SUM));
  EXPECT_TRUE(bank_warm(prism::TlbBank::USER, kUserVa));
  EXPECT_TRUE(bank_warm(prism::TlbBank::SUPERVISOR, kSupVa));
  EXPECT_TRUE(bank_warm(prism::TlbBank::SUPERVISOR_SUM, kSupSumVa));
  EXPECT_TRUE(bank_warm(prism::TlbBank::MACHINE, kMachPa));

  // 5. `kMxr`: with `Mmu`, syncs active TLB (flushing affected paged bank while preserving
  //    `MACHINE` bank and vaddr cache); without `Mmu`, falls back to `tlb->FlushSv39()`.
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kSstatus, cpu,
                                    prism::csr::kSstatusSum | prism::csr::kSstatusMxr)
                  .ok);
  cpu.exec_budget = 64;
  prism::ApplyCsrChanges(prism::csr_change::kMxr, cpu, csrs, &mmu, &tlb, flush_vaddr);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(vaddr_flushes, 1);
  EXPECT_FALSE(bank_warm(prism::TlbBank::SUPERVISOR_SUM, kSupSumVa));
  EXPECT_TRUE(bank_warm(prism::TlbBank::MACHINE, kMachPa));

  seed_all_banks();
  cpu.exec_budget = 64;
  prism::ApplyCsrChanges(prism::csr_change::kMxr, cpu, csrs, /*mmu=*/nullptr, &tlb, flush_vaddr);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(vaddr_flushes, 1);
  EXPECT_FALSE(bank_warm(prism::TlbBank::USER, kUserVa));
  EXPECT_FALSE(bank_warm(prism::TlbBank::SUPERVISOR, kSupVa));
  EXPECT_FALSE(bank_warm(prism::TlbBank::SUPERVISOR_SUM, kSupSumVa));
  EXPECT_TRUE(bank_warm(prism::TlbBank::MACHINE, kMachPa));

  // 6. `kAddressTranslation`: flushes all 3 paged banks (keeping `MACHINE` warm), syncs active
  //    TLB bank, flushes vaddr cache, and zeroes `exec_budget`.
  seed_all_banks();
  cpu.exec_budget = 64;
  prism::ApplyCsrChanges(prism::csr_change::kAddressTranslation, cpu, csrs, &mmu, &tlb,
                         flush_vaddr);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(vaddr_flushes, 2);
  EXPECT_FALSE(bank_warm(prism::TlbBank::USER, kUserVa));
  EXPECT_FALSE(bank_warm(prism::TlbBank::SUPERVISOR, kSupVa));
  EXPECT_FALSE(bank_warm(prism::TlbBank::SUPERVISOR_SUM, kSupSumVa));
  EXPECT_TRUE(bank_warm(prism::TlbBank::MACHINE, kMachPa));

  // 7. `kPmp`: flushes all 4 banks (including `MACHINE`), syncs active TLB, flushes vaddr cache,
  //    and zeroes `exec_budget`.
  seed_all_banks();
  cpu.exec_budget = 64;
  prism::ApplyCsrChanges(prism::csr_change::kPmp, cpu, csrs, &mmu, &tlb, flush_vaddr);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(vaddr_flushes, 3);
  EXPECT_FALSE(bank_warm(prism::TlbBank::USER, kUserVa));
  EXPECT_FALSE(bank_warm(prism::TlbBank::SUPERVISOR, kSupVa));
  EXPECT_FALSE(bank_warm(prism::TlbBank::SUPERVISOR_SUM, kSupSumVa));
  EXPECT_FALSE(bank_warm(prism::TlbBank::MACHINE, kMachPa));

  // 8. `kTriggers`: flushes all 4 banks (including `MACHINE`), flushes vaddr cache, and zeroes
  //    `exec_budget`.
  seed_all_banks();
  cpu.exec_budget = 64;
  prism::ApplyCsrChanges(prism::csr_change::kTriggers, cpu, csrs, &mmu, &tlb, flush_vaddr);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(vaddr_flushes, 4);
  EXPECT_FALSE(bank_warm(prism::TlbBank::USER, kUserVa));
  EXPECT_FALSE(bank_warm(prism::TlbBank::SUPERVISOR, kSupVa));
  EXPECT_FALSE(bank_warm(prism::TlbBank::SUPERVISOR_SUM, kSupSumVa));
  EXPECT_FALSE(bank_warm(prism::TlbBank::MACHINE, kMachPa));
}

}  // namespace
