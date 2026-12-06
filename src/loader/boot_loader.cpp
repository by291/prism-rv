// =============================================================================
// loader/boot_loader.cpp — OpenSBI + Linux Kernel / Initrd / DTB Boot Loader
// =============================================================================

#include "loader/boot_loader.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "loader/elf_loader.hpp"
#include "loader/fdt_builder.hpp"

namespace prism {
namespace {

constexpr uint64_t kDtbMegaAlign = 2ULL * 1024ULL * 1024ULL;  // 2 MiB Sv39 megapage alignment.

constexpr uint64_t AlignUp(uint64_t value, uint64_t align) noexcept {
  return (value + (align - 1ULL)) & ~(align - 1ULL);
}

constexpr uint64_t AlignDown(uint64_t value, uint64_t align) noexcept {
  return value & ~(align - 1ULL);
}

}  // namespace

Result<bool> IsElfFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) {
    return Status::Errorf(ErrorCode::IO_ERROR, "IsElfFile: failed to open '{}'", path);
  }

  std::array<char, 4> magic{};
  file.read(magic.data(), static_cast<std::streamsize>(magic.size()));
  if (file.gcount() < 4) {
    return false;
  }

  return magic[0] == '\x7f' && magic[1] == 'E' && magic[2] == 'L' && magic[3] == 'F';
}

Result<size_t> GetFileSizeBytes(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    return Status::Errorf(ErrorCode::IO_ERROR, "GetFileSizeBytes: failed to open '{}'", path);
  }

  const std::streampos end_pos = file.tellg();
  if (end_pos < 0) {
    return Status::Errorf(ErrorCode::IO_ERROR, "GetFileSizeBytes: failed to query size of '{}'",
                          path);
  }

  return static_cast<size_t>(end_pos);
}

Result<size_t> LoadRawBinary(const std::string& path, AddressSpace& bus, Addr paddr) {
  auto size_res = GetFileSizeBytes(path);
  if (!size_res.IsOk()) {
    return size_res.GetStatus();
  }

  const size_t file_size = size_res.Value();
  if (file_size == 0U) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "LoadRawBinary: file '{}' is empty", path);
  }

  uint8_t* const dst = bus.DramHostPtr(paddr, file_size);
  if (dst == nullptr) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadRawBinary: '{}' ({} bytes) at 0x{:x} does not fit in DRAM "
                          "[0x{:x}, +0x{:x})",
                          path, file_size, paddr, bus.DramBase(), bus.DramSize());
  }

  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) {
    return Status::Errorf(ErrorCode::IO_ERROR, "LoadRawBinary: failed to open '{}'", path);
  }

  file.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(file_size));
  if (!file.good() || static_cast<size_t>(file.gcount()) != file_size) {
    return Status::Errorf(ErrorCode::IO_ERROR, "LoadRawBinary: short read from '{}'", path);
  }

  return file_size;
}

Result<BootLoadResult> LoadFirmwareBootImages(const BootLoadRequest& req, AddressSpace& bus) {
  if (req.bios_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: bios_path must not be empty");
  }
  if (req.kernel_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: kernel_path must not be empty");
  }

  const Addr dram_base = bus.DramBase();
  const uint64_t dram_size = static_cast<uint64_t>(bus.DramSize());
  const Addr dram_end = dram_base + dram_size;

  if (dram_size <= kLinuxKernelOffset) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadFirmwareBootImages: DRAM size ({} bytes) must exceed 2 MiB kernel "
                          "offset",
                          dram_size);
  }

  const Addr kernel_default_addr = dram_base + kLinuxKernelOffset;

  // 1. Load M-mode firmware (`--bios`) at `dram_base` (ELF64 or raw binary).
  auto bios_is_elf_res = IsElfFile(req.bios_path);
  if (!bios_is_elf_res.IsOk()) {
    return bios_is_elf_res.GetStatus();
  }

  Addr bios_entry = dram_base;
  Addr bios_end = dram_base;
  if (bios_is_elf_res.Value()) {
    auto elf_res = LoadElf64(req.bios_path, bus);
    if (!elf_res.IsOk()) {
      return elf_res.GetStatus();
    }
    bios_entry = elf_res.Value().entry_pc;
    bios_end = elf_res.Value().max_paddr;
  } else {
    auto bios_size_res = LoadRawBinary(req.bios_path, bus, dram_base);
    if (!bios_size_res.IsOk()) {
      return bios_size_res.GetStatus();
    }
    bios_entry = dram_base;
    bios_end = dram_base + static_cast<uint64_t>(bios_size_res.Value());
  }

  if (bios_end > kernel_default_addr) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadFirmwareBootImages: BIOS '{}' end (0x{:x}) overlaps kernel load "
                          "address (0x{:x})",
                          req.bios_path, bios_end, kernel_default_addr);
  }

  // 2. Load next-stage kernel (`--kernel`) at `0x8020'0000` (raw `Image`) or via ELF64.
  auto kernel_is_elf_res = IsElfFile(req.kernel_path);
  if (!kernel_is_elf_res.IsOk()) {
    return kernel_is_elf_res.GetStatus();
  }

  Addr kernel_entry = kernel_default_addr;
  Addr kernel_end = kernel_default_addr;
  if (kernel_is_elf_res.Value()) {
    auto elf_res = LoadElf64(req.kernel_path, bus);
    if (!elf_res.IsOk()) {
      return elf_res.GetStatus();
    }
    const LoadedElf& kernel_elf = elf_res.Value();
    // Reject any ELF64 kernel whose segments or entry point overlap the loaded
    // BIOS region `[dram_base, bios_end)`.
    if (kernel_elf.min_paddr < bios_end || kernel_elf.entry_pc < bios_end) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadFirmwareBootImages: ELF kernel '{}' (min_paddr=0x{:x}, "
                            "entry=0x{:x}) overlaps BIOS region [0x{:x}, 0x{:x})",
                            req.kernel_path, kernel_elf.min_paddr, kernel_elf.entry_pc, dram_base,
                            bios_end);
    }
    kernel_entry = kernel_elf.entry_pc;
    kernel_end = kernel_elf.max_paddr;
  } else {
    auto kernel_size_res = LoadRawBinary(req.kernel_path, bus, kernel_default_addr);
    if (!kernel_size_res.IsOk()) {
      return kernel_size_res.GetStatus();
    }
    kernel_entry = kernel_default_addr;
    kernel_end = kernel_default_addr + static_cast<uint64_t>(kernel_size_res.Value());
  }

  // 3. Measure optional initrd and synthesize a sizing DTB to compute exact
  //    high-DRAM placement without overlap.
  size_t initrd_size = 0U;
  if (!req.initrd_path.empty()) {
    auto initrd_size_res = GetFileSizeBytes(req.initrd_path);
    if (!initrd_size_res.IsOk()) {
      return initrd_size_res.GetStatus();
    }
    initrd_size = initrd_size_res.Value();
    if (initrd_size == 0U) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadFirmwareBootImages: initrd '{}' is empty", req.initrd_path);
    }
  }

  VirtFdtConfig fdt_cfg{};
  fdt_cfg.dram_base = dram_base;
  fdt_cfg.dram_size = dram_size;
  fdt_cfg.num_harts = req.num_harts;
  fdt_cfg.isa = req.isa;
  fdt_cfg.bootargs = req.cmdline;
  fdt_cfg.virtio_mmio_slots = req.virtio_mmio_slots;
  if (initrd_size > 0U) {
    // Fixed 64-bit placeholder keeps DTB byte size invariant across address calculation.
    fdt_cfg.initrd_range = std::make_pair(0ULL, 0ULL);
  }

  auto sizing_dtb_res = BuildVirtFdt(fdt_cfg);
  if (!sizing_dtb_res.IsOk()) {
    return sizing_dtb_res.GetStatus();
  }

  const uint64_t dtb_size = static_cast<uint64_t>(sizing_dtb_res.Value().size());
  const uint64_t dtb_pages = AlignUp(dtb_size, kPageSize);
  const uint64_t dtb_and_info_bytes = dtb_pages + kPageSize;
  if (dtb_and_info_bytes >= dram_size) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: DRAM too small for DTB and FwDynamicInfo");
  }

  // Align DTB to a 2 MiB boundary when RAM >= 4 MiB so Linux early fixmap maps
  // the entire DTB within a single Sv39 megapage.
  const uint64_t dtb_align = (dram_size >= 2ULL * kDtbMegaAlign) ? kDtbMegaAlign : kPageSize;
  const Addr dtb_addr = AlignDown(dram_end - dtb_and_info_bytes, dtb_align);
  const Addr fw_info_addr = dtb_addr + dtb_pages;
  if (dtb_addr < dram_base || fw_info_addr + sizeof(FwDynamicInfo) > dram_end) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: failed to place DTB inside DRAM");
  }

  // 4. Load optional initrd immediately below `dtb_addr` (4 KiB-aligned) and
  //    verify zero overlap with the kernel image.
  std::optional<std::pair<Addr, Addr>> initrd_range;
  Addr top_reserved_start = dtb_addr;
  if (initrd_size > 0U) {
    const uint64_t initrd_bytes = static_cast<uint64_t>(initrd_size);
    if (dtb_addr < dram_base || initrd_bytes > dtb_addr - dram_base) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadFirmwareBootImages: initrd '{}' ({} bytes) does not fit below DTB "
                            "at 0x{:x}",
                            req.initrd_path, initrd_size, dtb_addr);
    }

    const Addr initrd_start = AlignDown(dtb_addr - initrd_bytes, kPageSize);
    const Addr initrd_end = initrd_start + initrd_bytes;
    if (kernel_end > initrd_start) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "LoadFirmwareBootImages: kernel end (0x{:x}) overlaps initrd at "
                            "0x{:x}; increase --ram-mb",
                            kernel_end, initrd_start);
    }

    auto loaded_initrd = LoadRawBinary(req.initrd_path, bus, initrd_start);
    if (!loaded_initrd.IsOk()) {
      return loaded_initrd.GetStatus();
    }
    initrd_range = std::make_pair(initrd_start, initrd_end);
    fdt_cfg.initrd_range = initrd_range;
    top_reserved_start = initrd_start;
  }

  if (kernel_end > top_reserved_start) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "LoadFirmwareBootImages: kernel end (0x{:x}) overlaps DTB at 0x{:x}; "
                          "increase --ram-mb",
                          kernel_end, top_reserved_start);
  }

  // 5. Generate final DTB with exact initrd addresses and write DTB +
  //    `FwDynamicInfo` into DRAM.
  auto final_dtb_res = BuildVirtFdt(fdt_cfg);
  if (!final_dtb_res.IsOk()) {
    return final_dtb_res.GetStatus();
  }
  const std::vector<uint8_t>& dtb = final_dtb_res.Value();

  uint8_t* const dtb_dst = bus.DramHostPtr(dtb_addr, dtb.size());
  if (dtb_dst == nullptr || dtb.size() > dtb_pages) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: finalized DTB exceeds reserved DRAM slot");
  }
  std::memcpy(dtb_dst, dtb.data(), dtb.size());

  if (!req.dtb_dump_path.empty()) {
    std::ofstream dump(req.dtb_dump_path, std::ios::binary | std::ios::trunc);
    if (!dump.is_open()) {
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "LoadFirmwareBootImages: failed to open --dtb-dump '{}'",
                            req.dtb_dump_path);
    }
    dump.write(reinterpret_cast<const char*>(dtb.data()), static_cast<std::streamsize>(dtb.size()));
    dump.flush();
    if (!dump.good()) {
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "LoadFirmwareBootImages: failed to write --dtb-dump '{}'",
                            req.dtb_dump_path);
    }
  }

  FwDynamicInfo fw_info{};
  fw_info.next_addr = kernel_entry;
  uint8_t* const info_dst = bus.DramHostPtr(fw_info_addr, sizeof(fw_info));
  if (info_dst == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "LoadFirmwareBootImages: failed to map FwDynamicInfo in DRAM");
  }
  std::memcpy(info_dst, &fw_info, sizeof(fw_info));

  return BootLoadResult{
      .entry_pc = bios_entry,
      .dtb_addr = dtb_addr,
      .fw_dynamic_info_addr = fw_info_addr,
      .kernel_entry_pc = kernel_entry,
      .initrd_range = initrd_range,
  };
}

}  // namespace prism
