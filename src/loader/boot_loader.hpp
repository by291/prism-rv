#pragma once

// =============================================================================
// loader/boot_loader.hpp — OpenSBI + Linux Kernel / Initrd / DTB Boot Loader
// =============================================================================
//
// Coordinates QEMU `virt`-compatible firmware boot loading in guest DRAM:
//   - Auto-detects ELF64 (`\x7fELF`) vs flat raw binary for both `--bios`
//     (OpenSBI `fw_dynamic.bin` / `fw_jump.bin`) and `--kernel` (Linux `Image`
//     or ELF `vmlinux`).
//   - Generates the QEMU `virt` Flattened Device Tree (DTB v17) via
//     `BuildVirtFdt()`, places it at a 2 MiB-aligned address near the top of
//     DRAM (when RAM >= 4 MiB), places optional `--initrd` immediately below
//     the DTB (4 KiB-aligned), and writes the 48-byte OpenSBI `FwDynamicInfo`
//     struct right after the DTB.
//   - Returns exact reset register targets (`entry_pc`, `dtb_addr` for `a1`,
//     and `fw_dynamic_info_addr` for `a2`), with overflow-safe overlap checks
//     between BIOS, kernel, initrd, DTB, and `FwDynamicInfo`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/isa_config.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "devices/virt_map.hpp"
#include "mmu/address_space.hpp"

namespace prism {

// Standard QEMU `virt` RV64 Linux `Image` load offset above `dram_base` (2 MiB).
inline constexpr uint64_t kLinuxKernelOffset = 0x0020'0000ULL;

// OpenSBI `fw_dynamic` v2 protocol constants (`include/sbi/fw_dynamic.h`).
inline constexpr uint64_t kFwDynamicMagic = 0x4942534FULL;  // Little-endian "OSBI".
inline constexpr uint64_t kFwDynamicVersion = 2ULL;
inline constexpr uint64_t kFwDynamicNextModeS = 1ULL;       // Supervisor mode (`PRV_S`).
inline constexpr uint64_t kFwDynamicBootHartAny = ~uint64_t{0};

// OpenSBI `struct fw_dynamic_info` (v2, 48 bytes, little-endian in guest DRAM).
struct FwDynamicInfo {
  uint64_t magic = kFwDynamicMagic;
  uint64_t version = kFwDynamicVersion;
  uint64_t next_addr = 0ULL;
  uint64_t next_mode = kFwDynamicNextModeS;
  uint64_t options = 0ULL;
  uint64_t boot_hart = kFwDynamicBootHartAny;
};

static_assert(std::is_standard_layout_v<FwDynamicInfo>,
              "FwDynamicInfo must be standard-layout for guest DRAM serialization");
static_assert(std::is_trivially_copyable_v<FwDynamicInfo>,
              "FwDynamicInfo must be trivially copyable");
static_assert(sizeof(FwDynamicInfo) == 48U,
              "FwDynamicInfo must match OpenSBI v2 48-byte ABI layout");

// Input parameters describing a firmware-backed Linux/OS boot layout.
struct BootLoadRequest {
  std::string bios_path;
  std::string kernel_path;
  std::string initrd_path;
  std::string cmdline;
  std::string dtb_dump_path;
  uint32_t num_harts = 1U;
  IsaConfig isa;
  std::vector<virt_map::VirtioMmioSlotDesc> virtio_mmio_slots;
};

// Resolved physical addresses returned to `Machine::Create` for hart reset.
struct BootLoadResult {
  Addr entry_pc = 0;              // Firmware entry PC (`0x8000_0000` for raw OpenSBI).
  Addr dtb_addr = 0;              // Physical DTB address passed in `a1`.
  Addr fw_dynamic_info_addr = 0;  // Physical `FwDynamicInfo` address passed in `a2`.
  Addr kernel_entry_pc = 0;       // Next-stage kernel physical entry (`next_addr`).
  std::optional<std::pair<Addr, Addr>> initrd_range;
};

// Returns `true` if `path` begins with the 4-byte ELF magic (`\x7fELF`).
Result<bool> IsElfFile(const std::string& path);

// Returns the exact byte size of `path`, or `IO_ERROR` if unreadable.
Result<size_t> GetFileSizeBytes(const std::string& path);

// Loads a raw flat binary file at `path` directly into guest DRAM at `paddr`.
Result<size_t> LoadRawBinary(const std::string& path, AddressSpace& bus, Addr paddr);

// Loads BIOS, kernel, optional initrd, generated DTB, and `FwDynamicInfo` into
// `bus` with strict non-overlap validation.
Result<BootLoadResult> LoadFirmwareBootImages(const BootLoadRequest& req, AddressSpace& bus);

}  // namespace prism
