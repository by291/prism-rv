// =============================================================================
// tests/unit/test_fdt_boot.cpp — FDT v17 Builder & OpenSBI/Linux Boot Tests
// =============================================================================

#include <gtest/gtest.h>

#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "core/isa_config.hpp"
#include "core/status.hpp"
#include "loader/fdt_builder.hpp"

namespace {

using prism::BuildVirtFdt;
using prism::ErrorCode;
using prism::FdtBuilder;
using prism::IsaConfig;
using prism::VirtFdtConfig;

uint32_t ReadBe32(const std::vector<uint8_t>& buf, size_t offset) noexcept {
  return (static_cast<uint32_t>(buf[offset + 0U]) << 24) |
         (static_cast<uint32_t>(buf[offset + 1U]) << 16) |
         (static_cast<uint32_t>(buf[offset + 2U]) << 8) | static_cast<uint32_t>(buf[offset + 3U]);
}

// Invokes `/opt/homebrew/bin/dtc -I dtb -O dts` when available on the host to
// validate binary DTB conformance against the official Device Tree Compiler.
bool DecompileDtbWithDtc(const std::vector<uint8_t>& dtb, const std::string& tag,
                         std::string& dts_out) {
  constexpr const char* kDtcPath = "/opt/homebrew/bin/dtc";
  if (!std::filesystem::exists(kDtcPath)) {
    return false;
  }

  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto dtb_path =
      tmp_dir / ("prism_fdt_test_" + tag + "_" + std::to_string(::getpid()) + ".dtb");
  {
    std::ofstream out(dtb_path, std::ios::binary | std::ios::trunc);
    EXPECT_TRUE(out.is_open());
    out.write(reinterpret_cast<const char*>(dtb.data()), static_cast<std::streamsize>(dtb.size()));
    EXPECT_TRUE(out.good());
  }

  const std::string cmd =
      std::string(kDtcPath) + " -q -I dtb -O dts \"" + dtb_path.string() + "\" 2>&1";
  FILE* pipe = ::popen(cmd.c_str(), "r");
  EXPECT_NE(pipe, nullptr);
  dts_out.clear();
  if (pipe != nullptr) {
    std::array<char, 512> chunk{};
    while (std::fgets(chunk.data(), static_cast<int>(chunk.size()), pipe) != nullptr) {
      dts_out += chunk.data();
    }
    const int status = ::pclose(pipe);
    EXPECT_EQ(status, 0) << "dtc rejected generated DTB:\n" << dts_out;
  }

  std::error_code ec;
  std::filesystem::remove(dtb_path, ec);
  return true;
}

TEST(FdtBootTest, FdtBuilderHeaderDeduplicationAndErrorHandling) {
  FdtBuilder b;
  b.BeginNode("");
  b.PropU32("#address-cells", 2U);
  b.PropU32("#size-cells", 2U);
  b.BeginNode("child@0");
  // Re-using `#address-cells` must deduplicate inside the FDT strings block.
  b.PropU32("#address-cells", 1U);
  b.PropString("status", "okay");
  b.EndNode();
  b.EndNode();

  auto dtb_res = b.Finish();
  ASSERT_TRUE(dtb_res.IsOk()) << dtb_res.GetStatus().Message();
  const std::vector<uint8_t>& dtb = dtb_res.Value();

  ASSERT_GE(dtb.size(), 56U);
  EXPECT_EQ(ReadBe32(dtb, 0U), 0xD00DFEEDU);  // magic
  EXPECT_EQ(ReadBe32(dtb, 4U), dtb.size());   // totalsize
  EXPECT_EQ(ReadBe32(dtb, 16U), 40U);         // off_mem_rsvmap (8-byte aligned)
  EXPECT_EQ(ReadBe32(dtb, 20U), 17U);         // version
  EXPECT_EQ(ReadBe32(dtb, 24U), 16U);         // last_comp_version
  EXPECT_EQ(ReadBe32(dtb, 28U), 0U);          // boot_cpuid_phys
  const uint32_t size_dt_strings = ReadBe32(dtb, 32U);
  // Three unique strings: "#address-cells\0" (15) + "#size-cells\0" (12) + "status\0" (7) = 34.
  EXPECT_EQ(size_dt_strings, 34U);

  // Unclosed node must fail cleanly with `INVALID_ARGUMENT`.
  FdtBuilder unclosed;
  unclosed.BeginNode("");
  auto bad_res = unclosed.Finish();
  ASSERT_FALSE(bad_res.IsOk());
  EXPECT_EQ(bad_res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);

  // Extra `EndNode()` must also fail cleanly.
  FdtBuilder underflow;
  underflow.BeginNode("");
  underflow.EndNode();
  underflow.EndNode();
  auto underflow_res = underflow.Finish();
  ASSERT_FALSE(underflow_res.IsOk());
  EXPECT_EQ(underflow_res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
}

TEST(FdtBootTest, BuildVirtFdtSingleAndMultiHartValidatesWithDtc) {
  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();

  // 1. Single-hart config without initrd or VirtIO-blk.
  {
    VirtFdtConfig cfg{};
    cfg.dram_base = 0x8000'0000ULL;
    cfg.dram_size = 128ULL * 1024ULL * 1024ULL;
    cfg.num_harts = 1U;
    cfg.isa = isa;
    cfg.bootargs = "console=ttyS0";
    cfg.has_virtio_blk = false;

    auto res = BuildVirtFdt(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    const std::vector<uint8_t>& dtb = res.Value();
    EXPECT_EQ(ReadBe32(dtb, 0U), 0xD00DFEEDU);

    std::string dts;
    if (DecompileDtbWithDtc(dtb, "smp1", dts)) {
      EXPECT_NE(dts.find("compatible = \"riscv-virtio\""), std::string::npos);
      EXPECT_NE(dts.find("cpu@0"), std::string::npos);
      EXPECT_EQ(dts.find("cpu@1"), std::string::npos);
      EXPECT_NE(dts.find("mmu-type = \"riscv,sv39\""), std::string::npos);
      EXPECT_NE(dts.find("clint@2000000"), std::string::npos);
      EXPECT_NE(dts.find("interrupt-controller@c000000"), std::string::npos);
      EXPECT_NE(dts.find("serial@10000000"), std::string::npos);
      EXPECT_NE(dts.find("test@100000"), std::string::npos);
      EXPECT_NE(dts.find("syscon-poweroff"), std::string::npos);
      EXPECT_NE(dts.find("syscon-reboot"), std::string::npos);
      EXPECT_EQ(dts.find("virtio_mmio@10001000"), std::string::npos);
      EXPECT_EQ(dts.find("linux,initrd-start"), std::string::npos);
    }
  }

  // 2. Multi-hart (`--smp 3`) config with initrd and VirtIO-blk.
  {
    VirtFdtConfig cfg{};
    cfg.dram_base = 0x8000'0000ULL;
    cfg.dram_size = 256ULL * 1024ULL * 1024ULL;
    cfg.num_harts = 3U;
    cfg.isa = isa;
    cfg.bootargs = "console=ttyS0 earlycon=sbi";
    cfg.initrd_range = std::make_pair(0x8400'0000ULL, 0x8480'0000ULL);
    cfg.has_virtio_blk = true;

    auto res = BuildVirtFdt(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    const std::vector<uint8_t>& dtb = res.Value();
    EXPECT_EQ(ReadBe32(dtb, 0U), 0xD00DFEEDU);

    std::string dts;
    if (DecompileDtbWithDtc(dtb, "smp3", dts)) {
      EXPECT_NE(dts.find("cpu@0"), std::string::npos);
      EXPECT_NE(dts.find("cpu@1"), std::string::npos);
      EXPECT_NE(dts.find("cpu@2"), std::string::npos);
      EXPECT_NE(dts.find("riscv,isa-extensions"), std::string::npos);
      EXPECT_NE(dts.find("\"sstc\""), std::string::npos);
      EXPECT_NE(dts.find("virtio_mmio@10001000"), std::string::npos);
      EXPECT_NE(dts.find("linux,initrd-start"), std::string::npos);
      EXPECT_NE(dts.find("linux,initrd-end"), std::string::npos);
      EXPECT_NE(dts.find("console=ttyS0 earlycon=sbi"), std::string::npos);
      EXPECT_NE(dts.find("rng-seed"), std::string::npos);
    }
  }

  // 3. Invalid `num_harts == 0` must fail with `INVALID_ARGUMENT`.
  {
    VirtFdtConfig bad{};
    bad.num_harts = 0U;
    bad.isa = isa;
    auto res = BuildVirtFdt(bad);
    ASSERT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
  }
}

}  // namespace
