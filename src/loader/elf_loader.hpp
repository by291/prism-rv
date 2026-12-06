#pragma once

// =============================================================================
// loader/elf_loader.hpp — RV64 ELF64 Executable Loader (`elfio`)
// =============================================================================
//
// Loads RISC-V RV64 little-endian ELF64 binaries (`PT_LOAD` segments and `.bss`
// zero-fill) into guest physical DRAM (`AddressSpace`) and optionally extracts
// the `tohost` symbol address from `.symtab` for `riscv-tests` HTIF exit
// detection.
// =============================================================================

#include <optional>
#include <string>

#include "core/status.hpp"
#include "core/types.hpp"
#include "mmu/address_space.hpp"

namespace prism {

// Entry point, physical load bounds, and optional HTIF `tohost` address
// extracted from an RV64 ELF64 binary.
struct LoadedElf {
  Addr entry_pc = 0;
  Addr min_paddr = 0;  // Lowest `PT_LOAD` physical start address (`0` if none).
  Addr max_paddr = 0;  // Exclusive end address of the highest `PT_LOAD` segment.
  std::optional<Addr> tohost_addr;
};

// Validates and loads an RV64 little-endian ELF64 file at `path` into `bus`,
// returning `ErrorCode::IO_ERROR` or `ErrorCode::ELF_ERROR` on failure.
Result<LoadedElf> LoadElf64(const std::string& path, AddressSpace& bus);

}  // namespace prism
