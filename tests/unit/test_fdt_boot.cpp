// =============================================================================
// tests/unit/test_fdt_boot.cpp — FDT v17 Builder & OpenSBI/Linux Boot Tests
// =============================================================================

#include <gtest/gtest.h>

#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include <elfio/elfio.hpp>

#include "core/cpu_state.hpp"
#include "core/isa_config.hpp"
#include "core/status.hpp"
#include "devices/sifive_test.hpp"
#include "jit/jit_target.hpp"
#include "loader/boot_loader.hpp"
#include "loader/fdt_builder.hpp"
#include "machine/machine.hpp"
#include "mmu/address_space.hpp"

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

bool IsExecutableRegularFile(const std::filesystem::path& candidate) {
  std::error_code ec;
  return std::filesystem::is_regular_file(candidate, ec) && !ec &&
         ::access(candidate.c_str(), X_OK) == 0;
}

// Locates an executable `dtc` binary respecting `$PATH` precedence first and
// then checking standard macOS/Linux install paths.
std::string FindDtcExecutable() {
  const char* path_env = std::getenv("PATH");
  if (path_env != nullptr) {
    std::string_view remaining(path_env);
    while (!remaining.empty()) {
      const size_t sep = remaining.find(':');
      const std::string_view dir =
          (sep == std::string_view::npos) ? remaining : remaining.substr(0, sep);
      if (!dir.empty()) {
        const std::filesystem::path candidate = std::filesystem::path(dir) / "dtc";
        if (IsExecutableRegularFile(candidate)) {
          return candidate.string();
        }
      }

      if (sep == std::string_view::npos) {
        break;
      }
      remaining.remove_prefix(sep + 1U);
    }
  }

  for (const char* candidate : {"/opt/homebrew/bin/dtc", "/usr/local/bin/dtc", "/usr/bin/dtc"}) {
    if (IsExecutableRegularFile(candidate)) {
      return candidate;
    }
  }
  return {};
}

// Invokes `dtc -q -I dtb -O dts <dtb_path>` directly via `fork` + `execv`
// (avoiding `/bin/sh` quoting hazards) to validate binary DTB conformance.
bool DecompileDtbWithDtc(const std::vector<uint8_t>& dtb, const std::string& tag,
                         std::string& dts_out) {
  const std::string dtc_path = FindDtcExecutable();
  if (dtc_path.empty()) {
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

  int pipe_fds[2] = {-1, -1};
  EXPECT_EQ(::pipe(pipe_fds), 0);
  dts_out.clear();

  if (pipe_fds[0] >= 0 && pipe_fds[1] >= 0) {
    const pid_t pid = ::fork();
    EXPECT_GE(pid, 0);
    if (pid == 0) {
      ::close(pipe_fds[0]);
      ::dup2(pipe_fds[1], STDOUT_FILENO);
      ::dup2(pipe_fds[1], STDERR_FILENO);
      ::close(pipe_fds[1]);

      std::string dtb_arg = dtb_path.string();
      char arg0[] = "dtc";
      char arg1[] = "-q";
      char arg2[] = "-I";
      char arg3[] = "dtb";
      char arg4[] = "-O";
      char arg5[] = "dts";
      char* const argv[] = {arg0, arg1, arg2, arg3, arg4, arg5, dtb_arg.data(), nullptr};
      ::execv(dtc_path.c_str(), argv);
      ::_exit(127);
    }

    ::close(pipe_fds[1]);
    if (pid > 0) {
      std::array<char, 512> chunk{};
      while (true) {
        const ssize_t n = ::read(pipe_fds[0], chunk.data(), chunk.size());
        if (n > 0) {
          dts_out.append(chunk.data(), static_cast<size_t>(n));
        } else if (n < 0 && errno == EINTR) {
          continue;
        } else {
          break;
        }
      }
      ::close(pipe_fds[0]);

      int status = 0;
      pid_t waited = -1;
      do {
        waited = ::waitpid(pid, &status, 0);
      } while (waited < 0 && errno == EINTR);
      EXPECT_EQ(waited, pid);
      EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << "dtc rejected generated DTB:\n"
                                                                 << dts_out;
    } else {
      ::close(pipe_fds[0]);
    }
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
  EXPECT_EQ(ReadBe32(dtb, 16U), 48U);         // off_mem_rsvmap (16-byte aligned by libfdt)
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

  // Duplicate root node, non-empty root name, and property outside a node must all fail cleanly.
  FdtBuilder dup_root;
  dup_root.BeginNode("");
  dup_root.EndNode();
  dup_root.BeginNode("");
  dup_root.EndNode();
  auto dup_root_res = dup_root.Finish();
  ASSERT_FALSE(dup_root_res.IsOk());
  EXPECT_EQ(dup_root_res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);

  FdtBuilder bad_root_name;
  bad_root_name.BeginNode("not-root");
  bad_root_name.EndNode();
  auto bad_root_res = bad_root_name.Finish();
  ASSERT_FALSE(bad_root_res.IsOk());
  EXPECT_EQ(bad_root_res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);

  FdtBuilder prop_outside_node;
  prop_outside_node.PropU32("orphan", 1U);
  auto orphan_res = prop_outside_node.Finish();
  ASSERT_FALSE(orphan_res.IsOk());
  EXPECT_EQ(orphan_res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
}

TEST(FdtBootTest, FdtBuilderDynamicGrowthExceedingInitialBuffer) {
  // Exceeds the 4 KiB initial sequential-write staging buffer by >3x so `fdt_resize`
  // must double the backing buffer at least twice (4 KiB -> 8 KiB -> 16 KiB).
  constexpr size_t kLargePayloadBytes = 12U * 1024U + 137U;
  std::vector<uint8_t> large_payload(kLargePayloadBytes);
  for (size_t i = 0U; i < large_payload.size(); ++i) {
    large_payload[i] = static_cast<uint8_t>((i * 31U + 7U) & 0xFFU);
  }

  FdtBuilder b;
  b.BeginNode("");
  b.PropU32("#address-cells", 2U);
  b.PropU32("#size-cells", 2U);
  b.PropString("model", "prism-growth-test");
  const std::array<std::string_view, 2> root_compat{"prism,test-a", "prism,test-b"};
  b.PropStringList("compatible", root_compat);
  b.PropEmpty("ranges");

  b.BeginNode("blob@0");
  const std::array<uint64_t, 2> reg_cells{0x8000'0000ULL, 0x0001'0000ULL};
  b.PropU64Array("reg", reg_cells);
  const std::array<uint32_t, 3> u32_cells{1U, 2U, 0x1234'5678U};
  b.PropU32Array("cells", u32_cells);
  b.PropU64("tag-u64", 0x0123'4567'89AB'CDEFULL);
  b.PropEmpty("flag");
  b.PropBytes("empty-bytes", {});
  b.PropBytes("large-payload", large_payload);
  b.EndNode();

  b.EndNode();

  // Calling `Finish()` twice on a `const FdtBuilder` must remain non-mutating and idempotent.
  const FdtBuilder& const_builder = b;
  auto first_res = const_builder.Finish();
  ASSERT_TRUE(first_res.IsOk()) << first_res.GetStatus().Message();
  auto second_res = const_builder.Finish();
  ASSERT_TRUE(second_res.IsOk()) << second_res.GetStatus().Message();

  const std::vector<uint8_t>& dtb = first_res.Value();
  EXPECT_EQ(dtb, second_res.Value());
  ASSERT_GT(dtb.size(), kLargePayloadBytes);
  EXPECT_EQ(ReadBe32(dtb, 0U), FdtBuilder::kFdtMagic);
  EXPECT_EQ(ReadBe32(dtb, 4U), dtb.size());
  EXPECT_EQ(ReadBe32(dtb, 16U), 48U);
  EXPECT_EQ(ReadBe32(dtb, 20U), FdtBuilder::kFdtVersion);
  EXPECT_EQ(ReadBe32(dtb, 24U), FdtBuilder::kFdtLastCompVersion);

  std::string dts;
  if (DecompileDtbWithDtc(dtb, "dynamic_growth", dts)) {
    EXPECT_NE(dts.find("model = \"prism-growth-test\""), std::string::npos);
    EXPECT_NE(dts.find("compatible = \"prism,test-a\", \"prism,test-b\""), std::string::npos);
    EXPECT_NE(dts.find("blob@0"), std::string::npos);
    EXPECT_NE(dts.find("flag;"), std::string::npos);
    EXPECT_NE(dts.find("empty-bytes;"), std::string::npos);
    EXPECT_NE(dts.find("large-payload = ["), std::string::npos);
    EXPECT_NE(dts.find("tag-u64 = <0x1234567 0x89abcdef>"), std::string::npos);
  }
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
    cfg.virtio_mmio_slots.clear();

    auto res = BuildVirtFdt(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    const std::vector<uint8_t>& dtb = res.Value();
    EXPECT_EQ(ReadBe32(dtb, 0U), 0xD00DFEEDU);

    std::string dts;
    if (DecompileDtbWithDtc(dtb, "smp1", dts)) {
      EXPECT_NE(dts.find("compatible = \"riscv-virtio\""), std::string::npos);
      EXPECT_NE(dts.find("cpu@0"), std::string::npos);
      EXPECT_EQ(dts.find("cpu@1"), std::string::npos);
      EXPECT_NE(dts.find("mmu-type = \"riscv,sv57\""), std::string::npos);
      EXPECT_NE(dts.find("clint@2000000"), std::string::npos);
      EXPECT_NE(dts.find("interrupt-controller@c000000"), std::string::npos);
      EXPECT_NE(dts.find("serial@10000000"), std::string::npos);
      EXPECT_NE(dts.find("test@100000"), std::string::npos);
      EXPECT_NE(dts.find("rtc@101000"), std::string::npos);
      EXPECT_NE(dts.find("google,goldfish-rtc"), std::string::npos);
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
    cfg.virtio_mmio_slots.push_back(prism::virt_map::MakeVirtioSlotDesc(0U));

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

  // 4. Multi-slot VirtIO-MMIO topology (slots 0, 1, 3) emits matching nodes and
  //    validates cleanly under `dtc`.
  {
    VirtFdtConfig cfg{};
    cfg.dram_base = 0x8000'0000ULL;
    cfg.dram_size = 128ULL * 1024ULL * 1024ULL;
    cfg.num_harts = 1U;
    cfg.isa = isa;
    cfg.virtio_mmio_slots = {
        prism::virt_map::MakeVirtioSlotDesc(0U),
        prism::virt_map::MakeVirtioSlotDesc(1U),
        prism::virt_map::MakeVirtioSlotDesc(3U),
    };

    auto res = BuildVirtFdt(cfg);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();

    std::string dts;
    if (DecompileDtbWithDtc(res.Value(), "multi_virtio", dts)) {
      EXPECT_NE(dts.find("virtio_mmio@10001000"), std::string::npos);
      EXPECT_NE(dts.find("virtio_mmio@10002000"), std::string::npos);
      EXPECT_EQ(dts.find("virtio_mmio@10003000"), std::string::npos);
      EXPECT_NE(dts.find("virtio_mmio@10004000"), std::string::npos);
    }
  }

  // 5. Invalid/duplicate VirtIO-MMIO slot descriptors are rejected cleanly.
  {
    VirtFdtConfig bad_irq{};
    bad_irq.isa = isa;
    bad_irq.virtio_mmio_slots.push_back(
        {.slot = 0U, .base = 0x1000'1000ULL, .size = 0x1000ULL, .irq = 0U});
    EXPECT_FALSE(BuildVirtFdt(bad_irq).IsOk());

    VirtFdtConfig dup_slot{};
    dup_slot.isa = isa;
    dup_slot.virtio_mmio_slots = {
        prism::virt_map::MakeVirtioSlotDesc(0U),
        prism::virt_map::MakeVirtioSlotDesc(0U),
    };
    EXPECT_FALSE(BuildVirtFdt(dup_slot).IsOk());
  }
}

TEST(FdtBootTest, LoadFirmwareBootImagesPlacesBiosKernelInitrdDtbAndFwDynamicInfo) {
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const std::string suffix = std::to_string(::getpid());
  const auto bios_path = tmp_dir / ("prism_bios_" + suffix + ".bin");
  const auto kernel_path = tmp_dir / ("prism_kernel_" + suffix + ".bin");
  const auto initrd_path = tmp_dir / ("prism_initrd_" + suffix + ".cpio");
  const auto dtb_dump_path = tmp_dir / ("prism_dump_" + suffix + ".dtb");

  struct CleanupGuard {
    std::vector<std::filesystem::path> paths;
    ~CleanupGuard() {
      std::error_code ec;
      for (const auto& p : paths) {
        std::filesystem::remove(p, ec);
      }
    }
  } cleanup{{bios_path, kernel_path, initrd_path, dtb_dump_path}};

  const std::vector<uint8_t> bios_bytes(1024U, 0xAAU);
  const std::vector<uint8_t> kernel_bytes(4096U, 0x55U);
  const std::vector<uint8_t> initrd_bytes{0x1FU, 0x8BU, 0x08U, 0x00U, 0xDEU, 0xADU, 0xBEU, 0xEFU};

  auto write_bin = [](const std::filesystem::path& p, const std::vector<uint8_t>& data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open());
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
    ASSERT_TRUE(out.good());
  };
  write_bin(bios_path, bios_bytes);
  write_bin(kernel_path, kernel_bytes);
  write_bin(initrd_path, initrd_bytes);

  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  constexpr size_t kDramSize = 16ULL * 1024ULL * 1024ULL;
  prism::AddressSpace bus(kDramBase, kDramSize);

  prism::BootLoadRequest req{};
  req.bios_path = bios_path.string();
  req.kernel_path = kernel_path.string();
  req.initrd_path = initrd_path.string();
  req.cmdline = "console=ttyS0 earlycon=sbi";
  req.dtb_dump_path = dtb_dump_path.string();
  req.num_harts = 3U;
  req.isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  req.virtio_mmio_slots.push_back(prism::virt_map::MakeVirtioSlotDesc(0U));

  auto res = prism::LoadFirmwareBootImages(req, bus);
  ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
  const prism::BootLoadResult& boot = res.Value();

  EXPECT_EQ(boot.entry_pc, kDramBase);
  EXPECT_EQ(boot.kernel_entry_pc, kDramBase + prism::kLinuxKernelOffset);
  EXPECT_EQ(boot.dtb_addr & ((2ULL * 1024ULL * 1024ULL) - 1ULL), 0ULL);  // 2 MiB aligned
  EXPECT_GT(boot.fw_dynamic_info_addr, boot.dtb_addr);
  ASSERT_TRUE(boot.initrd_range.has_value());
  EXPECT_EQ(boot.initrd_range->second - boot.initrd_range->first, initrd_bytes.size());
  EXPECT_LE(boot.initrd_range->second, boot.dtb_addr);

  // Verify BIOS, kernel, initrd, DTB magic, and 48-byte FwDynamicInfo in DRAM.
  const uint8_t* bios_dram = bus.DramHostPtr(kDramBase, bios_bytes.size());
  ASSERT_NE(bios_dram, nullptr);
  EXPECT_EQ(std::memcmp(bios_dram, bios_bytes.data(), bios_bytes.size()), 0);

  const uint8_t* kernel_dram = bus.DramHostPtr(boot.kernel_entry_pc, kernel_bytes.size());
  ASSERT_NE(kernel_dram, nullptr);
  EXPECT_EQ(std::memcmp(kernel_dram, kernel_bytes.data(), kernel_bytes.size()), 0);

  const uint8_t* initrd_dram = bus.DramHostPtr(boot.initrd_range->first, initrd_bytes.size());
  ASSERT_NE(initrd_dram, nullptr);
  EXPECT_EQ(std::memcmp(initrd_dram, initrd_bytes.data(), initrd_bytes.size()), 0);

  const uint8_t* dtb_dram = bus.DramHostPtr(boot.dtb_addr, 4U);
  ASSERT_NE(dtb_dram, nullptr);
  const std::vector<uint8_t> dtb_hdr(dtb_dram, dtb_dram + 4U);
  EXPECT_EQ(ReadBe32(dtb_hdr, 0U), FdtBuilder::kFdtMagic);
  EXPECT_TRUE(std::filesystem::exists(dtb_dump_path));

  prism::FwDynamicInfo info{};
  const uint8_t* info_dram = bus.DramHostPtr(boot.fw_dynamic_info_addr, sizeof(info));
  ASSERT_NE(info_dram, nullptr);
  std::memcpy(&info, info_dram, sizeof(info));
  EXPECT_EQ(info.magic, prism::kFwDynamicMagic);
  EXPECT_EQ(info.version, prism::kFwDynamicVersion);
  EXPECT_EQ(info.next_addr, boot.kernel_entry_pc);
  EXPECT_EQ(info.next_mode, prism::kFwDynamicNextModeS);
  EXPECT_EQ(info.options, 0ULL);
  EXPECT_EQ(info.boot_hart, prism::kFwDynamicBootHartAny);

  // Tiny DRAM (`2 MiB`) cannot fit BIOS + kernel at `+2 MiB` -> `INVALID_ARGUMENT`.
  prism::AddressSpace tiny_bus(kDramBase, 2ULL * 1024ULL * 1024ULL);
  auto tiny_res = prism::LoadFirmwareBootImages(req, tiny_bus);
  ASSERT_FALSE(tiny_res.IsOk());
  EXPECT_EQ(tiny_res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
}

TEST(FdtBootTest, MachineFirmwareBootHandsOffA0A1A2AndExecutesKernel) {
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const std::string suffix = std::to_string(::getpid());
  const auto bios_path = tmp_dir / ("prism_mach_bios_" + suffix + ".bin");
  const auto kernel_path = tmp_dir / ("prism_mach_kernel_" + suffix + ".bin");
  const auto initrd_path = tmp_dir / ("prism_mach_initrd_" + suffix + ".cpio");

  struct CleanupGuard {
    std::vector<std::filesystem::path> paths;
    ~CleanupGuard() {
      std::error_code ec;
      for (const auto& p : paths) {
        std::filesystem::remove(p, ec);
      }
    }
  } cleanup{{bios_path, kernel_path, initrd_path}};

  // Minimal RV64 mock BIOS at `0x8000'0000`:
  //   0x00: bne a0, x0, +12    (Hart 1+ jumps to `wfi; j -4` at +12)
  //   0x04: ld t0, 16(a2)      (Load `fw_dynamic_info.next_addr` == `0x8020'0000`)
  //   0x08: jalr x0, 0(t0)     (Jump into raw kernel Image)
  //   0x0C: wfi
  //   0x10: jal x0, -4
  const std::array<uint32_t, 5> mock_bios{
      0x00051663U,  // bne a0 (x10), x0, +12
      0x01063283U,  // ld t0 (x5), 16(a2/x12)
      0x00028067U,  // jalr x0, 0(t0)
      0x10500073U,  // wfi
      0xFFDFF06FU,  // jal x0, -4
  };

  // Minimal RV64 mock raw kernel Image at `0x8020'0000`:
  //   Writes `SifiveTest::kFinisherPass` (`0x5555`) to `0x0010'0000` and spins.
  const std::array<uint32_t, 5> mock_kernel{
      0x001002B7U,  // lui t0 (x5), 0x100   -> 0x0010'0000
      0x00005337U,  // lui t1 (x6), 0x5     -> 0x0000'5000
      0x55530313U,  // addi t1, t1, 0x555   -> 0x0000'5555
      0x0062A023U,  // sw t1, 0(t0)
      0x0000006FU,  // jal x0, 0
  };

  auto write_u32s = [](const std::filesystem::path& p, const auto& words) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open());
    out.write(reinterpret_cast<const char*>(words.data()),
              static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
    ASSERT_TRUE(out.good());
  };
  write_u32s(bios_path, mock_bios);
  write_u32s(kernel_path, mock_kernel);
  {
    std::ofstream out(initrd_path, std::ios::binary | std::ios::trunc);
    const std::string payload = "initramfs-payload";
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    ASSERT_TRUE(out.good());
  }

  // 1. `--initrd` or `--dtb-dump` without `--bios` must fail cleanly with `INVALID_ARGUMENT`.
  {
    prism::MachineConfig bad_cfg{};
    bad_cfg.boot.kernel_path = kernel_path.string();
    bad_cfg.boot.initrd_path = initrd_path.string();
    bad_cfg.platform.ram_mb = 16;
    bad_cfg.runtime.enable_stdin = false;
    auto bad_res = prism::Machine::Create(bad_cfg);
    ASSERT_FALSE(bad_res.IsOk());
    EXPECT_EQ(bad_res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
  }
  {
    prism::MachineConfig bad_cfg{};
    bad_cfg.boot.kernel_path = kernel_path.string();
    bad_cfg.boot.dtb_dump_path = (tmp_dir / ("prism_unused_dtb_" + suffix + ".dtb")).string();
    bad_cfg.platform.ram_mb = 16;
    bad_cfg.runtime.enable_stdin = false;
    auto bad_res = prism::Machine::Create(bad_cfg);
    ASSERT_FALSE(bad_res.IsOk());
    EXPECT_EQ(bad_res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
  }

  // 2. `--bios` + raw `--kernel` + `--initrd` + `--smp 2` boots with valid a0/a1/a2
  //    and hands off cleanly to the mock kernel.
  {
    prism::MachineConfig cfg{};
    cfg.boot.bios_path = bios_path.string();
    cfg.boot.kernel_path = kernel_path.string();
    cfg.boot.initrd_path = initrd_path.string();
    cfg.boot.cmdline = "console=ttyS0";
    cfg.platform.ram_mb = 16;
    cfg.platform.num_harts = 2U;
    cfg.platform.exec_mode = prism::HostHasJitBackend() ? prism::MachineConfig::ExecMode::JIT
                                                        : prism::MachineConfig::ExecMode::IR_INTERP;
    cfg.runtime.enable_stdin = false;

    auto mach_res = prism::Machine::Create(cfg);
    ASSERT_TRUE(mach_res.IsOk()) << mach_res.GetStatus().Message();
    auto machine = std::move(mach_res).Value();

    EXPECT_EQ(machine->Cpu(0U).pc, prism::Machine::kDramBase);
    EXPECT_EQ(machine->Cpu(0U).gpr[10], 0ULL);
    EXPECT_NE(machine->Cpu(0U).gpr[11], 0ULL);
    EXPECT_NE(machine->Cpu(0U).gpr[12], 0ULL);
    EXPECT_EQ(machine->Cpu(1U).gpr[10], 1ULL);
    EXPECT_EQ(machine->Cpu(1U).gpr[11], machine->Cpu(0U).gpr[11]);
    EXPECT_EQ(machine->Cpu(1U).gpr[12], machine->Cpu(0U).gpr[12]);

    auto rc = machine->Run();
    ASSERT_TRUE(rc.IsOk()) << rc.GetStatus().Message();
    EXPECT_EQ(rc.Value(), 0);
  }
}

TEST(FdtBootTest, ElfBiosAndKernelAutoDetectAndOverlapRejections) {
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const std::string suffix = std::to_string(::getpid());
  const auto elf_bios_path = tmp_dir / ("prism_elf_bios_" + suffix + ".elf");
  const auto elf_kernel_ok_path = tmp_dir / ("prism_elf_kernel_ok_" + suffix + ".elf");
  const auto elf_kernel_overlap_path = tmp_dir / ("prism_elf_kernel_ovl_" + suffix + ".elf");
  const auto huge_bios_path = tmp_dir / ("prism_huge_bios_" + suffix + ".bin");
  const auto huge_kernel_path = tmp_dir / ("prism_huge_kernel_" + suffix + ".bin");
  const auto initrd_path = tmp_dir / ("prism_ovl_initrd_" + suffix + ".cpio");

  struct CleanupGuard {
    std::vector<std::filesystem::path> paths;
    ~CleanupGuard() {
      std::error_code ec;
      for (const auto& p : paths) {
        std::filesystem::remove(p, ec);
      }
    }
  } cleanup{{elf_bios_path, elf_kernel_ok_path, elf_kernel_overlap_path, huge_bios_path,
             huge_kernel_path, initrd_path}};

  auto write_rv64_elf = [](const std::filesystem::path& path, uint64_t load_addr,
                           const std::vector<uint8_t>& payload) {
    ELFIO::elfio writer;
    writer.create(ELFIO::ELFCLASS64, ELFIO::ELFDATA2LSB);
    writer.set_os_abi(ELFIO::ELFOSABI_NONE);
    writer.set_type(ELFIO::ET_EXEC);
    writer.set_machine(ELFIO::EM_RISCV);

    ELFIO::section* text = writer.sections.add(".text");
    text->set_type(ELFIO::SHT_PROGBITS);
    text->set_flags(ELFIO::SHF_ALLOC | ELFIO::SHF_EXECINSTR);
    text->set_addr_align(4);
    text->set_data(reinterpret_cast<const char*>(payload.data()), payload.size());

    ELFIO::segment* seg = writer.segments.add();
    seg->set_type(ELFIO::PT_LOAD);
    seg->set_virtual_address(load_addr);
    seg->set_physical_address(load_addr);
    seg->set_flags(ELFIO::PF_R | ELFIO::PF_X);
    seg->set_align(0x1000);
    seg->add_section_index(text->get_index(), text->get_addr_align());

    writer.set_entry(load_addr);
    ASSERT_TRUE(writer.save(path.string()));
  };

  auto write_raw = [](const std::filesystem::path& path, size_t bytes, uint8_t fill) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> buf(bytes, fill);
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    ASSERT_TRUE(out.good());
  };

  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  constexpr size_t kDramSize = 8ULL * 1024ULL * 1024ULL;
  const std::vector<uint8_t> bios_payload(256, 0x13);
  const std::vector<uint8_t> kernel_payload(256, 0x33);

  write_rv64_elf(elf_bios_path, kDramBase, bios_payload);
  write_rv64_elf(elf_kernel_ok_path, kDramBase + prism::kLinuxKernelOffset, kernel_payload);
  // ELF kernel linked at `0x8000'0080` overlaps BIOS `[0x8000'0000, 0x8000'0100)`.
  write_rv64_elf(elf_kernel_overlap_path, kDramBase + 0x80ULL, kernel_payload);
  // Raw BIOS exceeding 2 MiB overlaps `kLinuxKernelOffset`.
  write_raw(huge_bios_path, static_cast<size_t>(prism::kLinuxKernelOffset) + 4096U, 0xAA);
  // Raw kernel of 5 MiB fits in 8 MiB DRAM but overlaps DTB / initrd near top of DRAM.
  write_raw(huge_kernel_path, 5ULL * 1024ULL * 1024ULL, 0xBB);
  write_raw(initrd_path, 2ULL * 1024ULL * 1024ULL, 0xCC);

  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicntr_sstc").Value();

  // 1. ELF64 BIOS + ELF64 kernel auto-detection succeeds and populates `FwDynamicInfo`.
  {
    prism::AddressSpace bus(kDramBase, kDramSize);
    prism::BootLoadRequest req{};
    req.bios_path = elf_bios_path.string();
    req.kernel_path = elf_kernel_ok_path.string();
    req.num_harts = 1U;
    req.isa = isa;

    auto res = prism::LoadFirmwareBootImages(req, bus);
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    EXPECT_EQ(res.Value().entry_pc, kDramBase);
    EXPECT_EQ(res.Value().kernel_entry_pc, kDramBase + prism::kLinuxKernelOffset);
  }

  // 2. ELF64 kernel overlapping BIOS DRAM must be rejected with `INVALID_ARGUMENT`.
  {
    prism::AddressSpace bus(kDramBase, kDramSize);
    prism::BootLoadRequest req{};
    req.bios_path = elf_bios_path.string();
    req.kernel_path = elf_kernel_overlap_path.string();
    req.num_harts = 1U;
    req.isa = isa;

    auto res = prism::LoadFirmwareBootImages(req, bus);
    ASSERT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
  }

  // 3. Raw BIOS overlapping `kLinuxKernelOffset` must be rejected with `INVALID_ARGUMENT`.
  {
    prism::AddressSpace bus(kDramBase, kDramSize);
    prism::BootLoadRequest req{};
    req.bios_path = huge_bios_path.string();
    req.kernel_path = elf_kernel_ok_path.string();
    req.num_harts = 1U;
    req.isa = isa;

    auto res = prism::LoadFirmwareBootImages(req, bus);
    ASSERT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
  }

  // 4. Kernel overlapping initrd and kernel overlapping DTB must both be rejected.
  {
    prism::AddressSpace bus(kDramBase, kDramSize);
    prism::BootLoadRequest req{};
    req.bios_path = elf_bios_path.string();
    req.kernel_path = huge_kernel_path.string();
    req.initrd_path = initrd_path.string();
    req.num_harts = 1U;
    req.isa = isa;

    auto res = prism::LoadFirmwareBootImages(req, bus);
    ASSERT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
  }
  {
    prism::AddressSpace bus(kDramBase, 6ULL * 1024ULL * 1024ULL);
    prism::BootLoadRequest req{};
    req.bios_path = elf_bios_path.string();
    req.kernel_path = huge_kernel_path.string();
    req.num_harts = 1U;
    req.isa = isa;

    auto res = prism::LoadFirmwareBootImages(req, bus);
    ASSERT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
  }
}

TEST(FdtBootTest, BuildVirtFdtOrdersZbbBeforeSstcInCanonicalIsaString) {
  VirtFdtConfig cfg{};
  cfg.dram_base = prism::virt_map::kDramBase;
  cfg.dram_size = 128ULL * 1024ULL * 1024ULL;
  cfg.num_harts = 1U;
  cfg.isa = IsaConfig::Parse("rv64gc_zicntr_zbb_sstc").Value();

  // Verify `IsaConfig::FormatFdtIsa` produces identical canonical properties.
  std::string isa_str;
  std::vector<std::string_view> exts;
  cfg.isa.FormatFdtIsa(isa_str, exts);
  EXPECT_EQ(isa_str, "rv64imafdc_zicsr_zifencei_zicntr_zbb_sstc");
  EXPECT_EQ(exts.size(), 11U);
  EXPECT_EQ(exts[9], "zbb");
  EXPECT_EQ(exts[10], "sstc");

  auto dtb_res = BuildVirtFdt(cfg);
  ASSERT_TRUE(dtb_res.IsOk()) << dtb_res.GetStatus().Message();
  const std::vector<uint8_t>& dtb = dtb_res.Value();

  const std::string_view raw(reinterpret_cast<const char*>(dtb.data()), dtb.size());
  EXPECT_NE(raw.find("rv64imafdc_zicsr_zifencei_zicntr_zbb_sstc"), std::string_view::npos);

  // Verify DTB PLIC `reg` size and `riscv,ndev` match `virt_map` and `Plic` identically.
  std::string dts;
  if (DecompileDtbWithDtc(dtb, "plic_parity", dts)) {
    EXPECT_NE(dts.find("riscv,ndev = <0x5f>"),
              std::string::npos);  // 95 == virt_map::kPlicNumSources
    EXPECT_NE(dts.find("0xc000000 0x00 0x600000"), std::string::npos);
    EXPECT_EQ(dts.find("riscv,cboz-block-size"), std::string::npos);
    EXPECT_EQ(dts.find("riscv,cbom-block-size"), std::string::npos);
  }

  // With `Zicboz`, `Zicbom`, `Svnapot`, & `Svpbmt` enabled, FDT advertises
  // 64-byte block sizes and both Sv* MMU extensions in `riscv,isa` / `riscv,isa-extensions`.
  cfg.isa = IsaConfig::Parse("rv64gc_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt").Value();
  auto cmo_dtb_res = BuildVirtFdt(cfg);
  ASSERT_TRUE(cmo_dtb_res.IsOk()) << cmo_dtb_res.GetStatus().Message();
  std::string cmo_dts;
  if (DecompileDtbWithDtc(cmo_dtb_res.Value(), "cmo_block_size", cmo_dts)) {
    EXPECT_NE(cmo_dts.find("riscv,cboz-block-size = <0x40>"), std::string::npos);
    EXPECT_NE(cmo_dts.find("riscv,cbom-block-size = <0x40>"), std::string::npos);
    EXPECT_NE(cmo_dts.find("zicond"), std::string::npos);
    EXPECT_NE(cmo_dts.find("svnapot"), std::string::npos);
    EXPECT_NE(cmo_dts.find("svpbmt"), std::string::npos);
  }
}

}  // namespace
