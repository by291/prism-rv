#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "common/wait_helpers.hpp"
#include "core/cpu_state.hpp"
#include "core/isa_config.hpp"
#include "core/stats.hpp"
#include "core/status.hpp"
#include "core/tb_spec_flags.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "debug/disassembler.hpp"

namespace {

TEST(IsaConfigTest, DefaultPhase1StringAndMisa) {
  auto cfg_res = prism::IsaConfig::Parse("rv64imac_zicsr_zifencei_zicntr_sstc");
  ASSERT_TRUE(cfg_res.IsOk()) << cfg_res.GetStatus().Message();
  const prism::IsaConfig& cfg = cfg_res.Value();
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
  auto base_res = prism::IsaConfig::Parse("rv64i");
  ASSERT_TRUE(base_res.IsOk()) << base_res.GetStatus().Message();
  const prism::IsaConfig& base = base_res.Value();
  EXPECT_TRUE(base.Has(prism::IsaExt::I));
  EXPECT_FALSE(base.Has(prism::IsaExt::M));
  EXPECT_FALSE(base.Has(prism::IsaExt::C));
  EXPECT_FALSE(base.Has(prism::IsaExt::ZICSR));
  EXPECT_EQ(base.MisaValue() >> 62, 2ULL);

  auto g_cfg_res = prism::IsaConfig::Parse("RV64GC_Zbb_V");
  ASSERT_TRUE(g_cfg_res.IsOk()) << g_cfg_res.GetStatus().Message();
  prism::IsaConfig g_cfg = g_cfg_res.Value();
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

  auto canonical_v_res = prism::IsaConfig::Parse("rv64gcv_zbb");
  ASSERT_TRUE(canonical_v_res.IsOk()) << canonical_v_res.GetStatus().Message();
  const prism::IsaConfig& canonical_v = canonical_v_res.Value();
  EXPECT_TRUE(canonical_v.Has(prism::IsaExt::V));
  EXPECT_TRUE(canonical_v.Has(prism::IsaExt::ZBB));
}

TEST(IsaConfigTest, RejectsInvalidIsaStrings) {
  for (const char* bad :
       {"", "rv32imac", "rv64", "rv64m", "rv64imac_", "rv64imac_zunknown", "rv64id", "rv64imad"}) {
    const auto res = prism::IsaConfig::Parse(bad);
    EXPECT_FALSE(res.IsOk()) << "Expected failure for ISA string: " << bad;
    EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
  }

  // `rv64gc_zicntr_sstc` expands `G` to `IMAFD + Zicsr + Zifencei` alongside `C`, `Zicntr`,
  // `Sstc`.
  const auto gc_res = prism::IsaConfig::Parse("rv64gc_zicntr_sstc");
  ASSERT_TRUE(gc_res.IsOk()) << gc_res.GetStatus().Message();
  EXPECT_TRUE(gc_res.Value().Has(prism::IsaExt::F));
  EXPECT_TRUE(gc_res.Value().Has(prism::IsaExt::D));
  EXPECT_TRUE(gc_res.Value().Has(prism::IsaExt::C));
  EXPECT_TRUE(gc_res.Value().Has(prism::IsaExt::ZICNTR));
  EXPECT_TRUE(gc_res.Value().Has(prism::IsaExt::SSTC));
}

TEST(IsaConfigTest, ImplementedVsReservedExtensions) {
  // All extensions in the default profile (including Zba/Zbb/Zbc/Zbs, Zicond,
  // Zicboz, Zicbom, Svnapot, and Svpbmt) are implemented.
  const auto default_res = prism::IsaConfig::Parse(
      "rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt");
  ASSERT_TRUE(default_res.IsOk()) << default_res.GetStatus().Message();
  EXPECT_EQ(default_res.Value().UnimplementedMask(), 0ULL);
  EXPECT_TRUE(default_res.Value().FormatUnimplemented().empty());
  EXPECT_TRUE(default_res.Value().Has(prism::IsaExt::ZBA));
  EXPECT_TRUE(default_res.Value().Has(prism::IsaExt::ZBB));
  EXPECT_TRUE(default_res.Value().Has(prism::IsaExt::ZBC));
  EXPECT_TRUE(default_res.Value().Has(prism::IsaExt::ZBS));
  EXPECT_TRUE(default_res.Value().Has(prism::IsaExt::ZICOND));
  EXPECT_TRUE(default_res.Value().Has(prism::IsaExt::ZICBOZ));
  EXPECT_TRUE(default_res.Value().Has(prism::IsaExt::ZICBOM));
  EXPECT_TRUE(default_res.Value().Has(prism::IsaExt::SVNAPOT));
  EXPECT_TRUE(default_res.Value().Has(prism::IsaExt::SVPBMT));
  EXPECT_NE(default_res.Value().MisaValue() & (1ULL << ('B' - 'A')), 0ULL);

  // Ratified single-letter `B` expands to `Zba + Zbb + Zbs` (excluding `Zbc`)
  // and sets `misa.B` (bit 1) iff all three are enabled.
  const auto b_res = prism::IsaConfig::Parse("rv64gcb");
  ASSERT_TRUE(b_res.IsOk()) << b_res.GetStatus().Message();
  const prism::IsaConfig& b_cfg = b_res.Value();
  EXPECT_TRUE(b_cfg.Has(prism::IsaExt::ZBA));
  EXPECT_TRUE(b_cfg.Has(prism::IsaExt::ZBB));
  EXPECT_TRUE(b_cfg.Has(prism::IsaExt::ZBS));
  EXPECT_FALSE(b_cfg.Has(prism::IsaExt::ZBC));
  EXPECT_NE(b_cfg.MisaValue() & (1ULL << ('B' - 'A')), 0ULL);

  // Partial Bitmanip (`Zba + Zbb` without `Zbs`) must NOT set `misa.B`.
  const auto partial_b = prism::IsaConfig::Parse("rv64gc_zba_zbb");
  ASSERT_TRUE(partial_b.IsOk());
  EXPECT_EQ(partial_b.Value().MisaValue() & (1ULL << ('B' - 'A')), 0ULL);

  // Verify `FormatFdtIsa` emits canonical `zba/zbb/zbc/zbs/zicond/zicboz/zicbom/svnapot/svpbmt`
  // plus composite `b`.
  std::string fdt_isa;
  std::vector<std::string_view> fdt_exts;
  default_res.Value().FormatFdtIsa(fdt_isa, fdt_exts);
  EXPECT_EQ(
      fdt_isa,
      "rv64imafdc_zicsr_zifencei_zicntr_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_sstc_svnapot_svpbmt");
  EXPECT_EQ(fdt_exts.back(), "b");

  // Reserved extension `V` remains parseable for forward-compatibility but must
  // still be surfaced via `UnimplementedMask()` so `Machine::Create` rejects it.
  const auto reserved_res = prism::IsaConfig::Parse("rv64gcv_zbb");
  ASSERT_TRUE(reserved_res.IsOk()) << reserved_res.GetStatus().Message();
  EXPECT_NE(reserved_res.Value().UnimplementedMask(), 0ULL);

  const std::string missing = reserved_res.Value().FormatUnimplemented();
  EXPECT_NE(missing.find("v"), std::string::npos);
  EXPECT_EQ(missing.find("zbb"), std::string::npos);
}

TEST(TbSpecFlagsTest, RoundTripAndFrmStraddlePredicates) {
  // Valid rounding modes `0..4` return false; reserved `5..7` return true.
  for (uint32_t frm = 0U; frm < 8U; ++frm) {
    const uint32_t fcsr = frm << prism::csr::kFrmShift;
    EXPECT_EQ(prism::TbSpecFlags::IsFrmInvalid(fcsr), frm >= 5U);
  }

  // Only offset `0xFFE` within a 4 KiB page straddles a page boundary.
  EXPECT_FALSE(prism::TbSpecFlags::IsStraddlePc(0x8000'0FFCU));
  EXPECT_TRUE(prism::TbSpecFlags::IsStraddlePc(0x8000'0FFEU));
  EXPECT_FALSE(prism::TbSpecFlags::IsStraddlePc(0x8000'1000U));

  // Verify raw bit packing round-trips every field losslessly.
  const prism::TbSpecFlags flags{
      /*satp_active=*/true, /*straddle=*/false, /*fs_state=*/2U,
      /*frm_invalid=*/true, /*pcrel=*/true,     /*cboz_enabled=*/true};
  const uint32_t raw = flags.ToRaw();
  EXPECT_NE(raw & (1U << 6), 0U);
  const prism::TbSpecFlags decoded = prism::TbSpecFlags::FromRaw(raw);
  EXPECT_EQ(decoded.satp_active, flags.satp_active);
  EXPECT_EQ(decoded.straddle, flags.straddle);
  EXPECT_EQ(decoded.fs_state, flags.fs_state);
  EXPECT_EQ(decoded.frm_invalid, flags.frm_invalid);
  EXPECT_EQ(decoded.pcrel, flags.pcrel);
  EXPECT_EQ(decoded.cboz_enabled, flags.cboz_enabled);
  EXPECT_EQ(decoded, flags);
}

TEST(StatusTest, OkErrorAndResultOperations) {
  const prism::Status ok = prism::Status::Ok();
  EXPECT_TRUE(ok.IsOk());
  EXPECT_TRUE(static_cast<bool>(ok));
  EXPECT_EQ(ok.Code(), prism::ErrorCode::OK);
  EXPECT_TRUE(ok.Message().empty());

  const prism::Status err = prism::Status::Errorf(prism::ErrorCode::IO_ERROR, "bad fd {}", 7);
  EXPECT_FALSE(err.IsOk());
  EXPECT_FALSE(static_cast<bool>(err));
  EXPECT_EQ(err.Code(), prism::ErrorCode::IO_ERROR);
  EXPECT_EQ(err.Message(), "bad fd 7");

  prism::Result<int> r_ok(42);
  EXPECT_TRUE(r_ok.IsOk());
  EXPECT_TRUE(r_ok.GetStatus().IsOk());
  EXPECT_EQ(r_ok.Value(), 42);

  const prism::Result<int> r_err(err);
  EXPECT_FALSE(r_err.IsOk());
  EXPECT_EQ(r_err.GetStatus().Code(), prism::ErrorCode::IO_ERROR);
  EXPECT_EQ(r_err.GetStatus().Message(), "bad fd 7");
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
  EXPECT_EQ(offsetof(prism::CpuState, fpr) % 8, 0U);
  EXPECT_EQ(offsetof(prism::CpuState, fcsr) % 4, 0U);
  EXPECT_LT(sizeof(prism::CpuState), 4096U);

  prism::CpuState cpu{};
  EXPECT_EQ(cpu.fcsr, 0U);
  EXPECT_EQ(cpu.fpr[0], 0ULL);
  EXPECT_EQ(cpu.fpr[prism::kNumFprs - 1], 0ULL);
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

TEST(CoreUtilsTest, AccessSizeWidthMaskAndIalignMask) {
  EXPECT_TRUE(prism::IsValidAccessSize(1U));
  EXPECT_TRUE(prism::IsValidAccessSize(2U));
  EXPECT_TRUE(prism::IsValidAccessSize(4U));
  EXPECT_TRUE(prism::IsValidAccessSize(8U));

  for (const uint8_t bad : {0U, 3U, 5U, 6U, 7U, 16U, 255U}) {
    EXPECT_FALSE(prism::IsValidAccessSize(bad)) << "Unexpectedly accepted size=" << int{bad};
  }

  EXPECT_EQ(prism::WidthMask(0U), 0ULL);
  EXPECT_EQ(prism::WidthMask(1U), 0xFFULL);
  EXPECT_EQ(prism::WidthMask(2U), 0xFFFFULL);
  EXPECT_EQ(prism::WidthMask(3U), 0xFF'FFFFULL);
  EXPECT_EQ(prism::WidthMask(4U), 0xFFFF'FFFFULL);
  EXPECT_EQ(prism::WidthMask(8U), ~uint64_t{0});

  const prism::IsaConfig with_c = prism::IsaConfig::Parse("rv64gc").Value();
  const prism::IsaConfig no_c = prism::IsaConfig::Parse("rv64ima").Value();
  EXPECT_EQ(with_c.IalignMask(), ~uint64_t{1});
  EXPECT_EQ(no_c.IalignMask(), ~uint64_t{3});

  // `RangesOverlap`: half-open intervals, touching edges, zero lengths, and near-UINT64_MAX.
  EXPECT_TRUE(prism::RangesOverlap(0x1000ULL, 0x100ULL, 0x1080ULL, 0x100ULL));
  EXPECT_FALSE(prism::RangesOverlap(0x1000ULL, 0x100ULL, 0x1100ULL, 0x100ULL));
  EXPECT_FALSE(prism::RangesOverlap(0x1000ULL, 0ULL, 0x1000ULL, 0x100ULL));
  EXPECT_TRUE(
      prism::RangesOverlap(~uint64_t{0} - 0xFFULL, 0x100ULL, ~uint64_t{0} - 0x10ULL, 0x10ULL));
}

TEST(DisassemblerTest, RepeatedAndMultiThreadedReuseProducesIdenticalOutput) {
  // Empty and null buffers return empty strings without touching Capstone state.
  const auto empty_rv = prism::Disassembler::DisassembleRv64(nullptr, 0, 0x8000'0000ULL);
  ASSERT_TRUE(empty_rv.IsOk()) << empty_rv.GetStatus().Message();
  EXPECT_TRUE(empty_rv.Value().empty());

  const auto empty_arm = prism::Disassembler::DisassembleArm64(nullptr, 0, 0x1000ULL);
  ASSERT_TRUE(empty_arm.IsOk()) << empty_arm.GetStatus().Message();
  EXPECT_TRUE(empty_arm.Value().empty());

  // RV64 + RVC sample: `addi x1, x0, 1` (0x00100093), `c.nop` (0x0001),
  // invalid 16-bit word (0x0000 -> exercises `CS_OPT_SKIPDATA`), `ret` (0x00008067).
  const std::array<uint8_t, 12> rv_bytes{
      0x93, 0x00, 0x10, 0x00,  // addi ra, zero, 1
      0x01, 0x00,              // c.nop
      0x00, 0x00,              // invalid word (SKIPDATA)
      0x67, 0x80, 0x00, 0x00,  // ret
  };

  // ARM64 sample: `movz x0, #42` (0xD2800540), `nop` (0xD503201F), `ret` (0xD65F03C0).
  const std::array<uint8_t, 12> arm_bytes{
      0x40, 0x05, 0x80, 0xD2,  // mov x0, #0x2a
      0x1F, 0x20, 0x03, 0xD5,  // nop
      0xC0, 0x03, 0x5F, 0xD6,  // ret
  };

  // x86_64 sample: `mov eax, 42` (B8 2A 00 00 00), `nop` (90), `ret` (C3).
  const std::array<uint8_t, 7> x86_bytes{
      0xB8, 0x2A, 0x00, 0x00, 0x00,  // mov eax, 0x2a
      0x90,                          // nop
      0xC3,                          // ret
  };

  const auto baseline_rv =
      prism::Disassembler::DisassembleRv64(rv_bytes.data(), rv_bytes.size(), 0x8000'0000ULL);
  ASSERT_TRUE(baseline_rv.IsOk()) << baseline_rv.GetStatus().Message();
  EXPECT_FALSE(baseline_rv.Value().empty());
  EXPECT_NE(baseline_rv.Value().find("0x0000000080000000:"), std::string::npos);

  const auto baseline_arm =
      prism::Disassembler::DisassembleArm64(arm_bytes.data(), arm_bytes.size(), 0x1000'0000ULL);
  ASSERT_TRUE(baseline_arm.IsOk()) << baseline_arm.GetStatus().Message();
  EXPECT_FALSE(baseline_arm.Value().empty());
  EXPECT_NE(baseline_arm.Value().find("0x0000000010000000:"), std::string::npos);

  const auto baseline_x86 =
      prism::Disassembler::DisassembleX86_64(x86_bytes.data(), x86_bytes.size(), 0x2000'0000ULL);
  ASSERT_TRUE(baseline_x86.IsOk()) << baseline_x86.GetStatus().Message();
  EXPECT_FALSE(baseline_x86.Value().empty());
  EXPECT_NE(baseline_x86.Value().find("0x0000000020000000:"), std::string::npos);
  EXPECT_NE(baseline_x86.Value().find("ret"), std::string::npos);

  // `DisassembleHost` dispatches cleanly to the selected host architecture.
  const auto host_arm = prism::Disassembler::DisassembleHost(
      prism::HostArch::ARM64, arm_bytes.data(), arm_bytes.size(), 0x1000'0000ULL);
  ASSERT_TRUE(host_arm.IsOk());
  EXPECT_EQ(host_arm.Value(), baseline_arm.Value());

  const auto host_x86 = prism::Disassembler::DisassembleHost(
      prism::HostArch::X86_64, x86_bytes.data(), x86_bytes.size(), 0x2000'0000ULL);
  ASSERT_TRUE(host_x86.IsOk());
  EXPECT_EQ(host_x86.Value(), baseline_x86.Value());

  // Repeated single-thread invocations reuse the thread-local Capstone handles
  // without state drift across valid and SKIPDATA inputs.
  for (int i = 0; i < 32; ++i) {
    const auto rv_res =
        prism::Disassembler::DisassembleRv64(rv_bytes.data(), rv_bytes.size(), 0x8000'0000ULL);
    ASSERT_TRUE(rv_res.IsOk());
    EXPECT_EQ(rv_res.Value(), baseline_rv.Value());

    const auto arm_res =
        prism::Disassembler::DisassembleArm64(arm_bytes.data(), arm_bytes.size(), 0x1000'0000ULL);
    ASSERT_TRUE(arm_res.IsOk());
    EXPECT_EQ(arm_res.Value(), baseline_arm.Value());

    const auto x86_res =
        prism::Disassembler::DisassembleX86_64(x86_bytes.data(), x86_bytes.size(), 0x2000'0000ULL);
    ASSERT_TRUE(x86_res.IsOk());
    EXPECT_EQ(x86_res.Value(), baseline_x86.Value());
  }

  // Concurrent multi-threaded execution initializes independent thread-local
  // handles and closes them cleanly on thread exit.
  constexpr size_t kNumThreads = 4;
  std::array<bool, kNumThreads> thread_ok{};
  std::vector<std::thread> workers;
  workers.reserve(kNumThreads);

  for (size_t t = 0; t < kNumThreads; ++t) {
    workers.emplace_back([&, t]() {
      bool ok = true;
      for (int i = 0; i < 64; ++i) {
        const auto rv_res =
            prism::Disassembler::DisassembleRv64(rv_bytes.data(), rv_bytes.size(), 0x8000'0000ULL);
        const auto arm_res = prism::Disassembler::DisassembleArm64(
            arm_bytes.data(), arm_bytes.size(), 0x1000'0000ULL);
        const auto x86_res = prism::Disassembler::DisassembleX86_64(
            x86_bytes.data(), x86_bytes.size(), 0x2000'0000ULL);
        if (!rv_res.IsOk() || rv_res.Value() != baseline_rv.Value() || !arm_res.IsOk() ||
            arm_res.Value() != baseline_arm.Value() || !x86_res.IsOk() ||
            x86_res.Value() != baseline_x86.Value()) {
          ok = false;
          break;
        }
      }
      thread_ok[t] = ok;
    });
  }

  for (std::thread& worker : workers) {
    worker.join();
  }
  for (size_t t = 0; t < kNumThreads; ++t) {
    EXPECT_TRUE(thread_ok[t]) << "Worker thread " << t << " observed mismatched disassembly";
  }
}

TEST(WaitHelpersTest, WaitUntilAndAtomicLoadU16AcquireHandleNullAndUnaligned) {
  // 1. `WaitUntil` returns immediately when already satisfied and returns false on timeout.
  EXPECT_TRUE(prism::test::WaitUntil([]() { return true; }, std::chrono::milliseconds(50)));
  EXPECT_FALSE(prism::test::WaitUntil([]() { return false; }, std::chrono::milliseconds(5),
                                      std::chrono::milliseconds(1)));

  // 2. `AtomicLoadU16Acquire` handles nullptr safely without crashing.
  EXPECT_EQ(prism::test::AtomicLoadU16Acquire(nullptr), 0U);

  // 3. Both 2-byte aligned and odd-aligned buffers decode identical little-endian values cleanly.
  alignas(4) std::array<uint8_t, 4> buf{0x34U, 0x12U, 0x78U, 0x56U};
  EXPECT_EQ(prism::test::AtomicLoadU16Acquire(buf.data()), 0x1234U);
  EXPECT_EQ(prism::test::AtomicLoadU16Acquire(buf.data() + 1U), 0x7812U);
}

}  // namespace
