// =============================================================================
// loader/elf_loader.hpp — RV64 ELF64 Executable Loader (`elfio`)
// =============================================================================
//
// Loads RISC-V RV64 little-endian ELF64 binaries (`PT_LOAD` segments and `.bss`
// zero-fill) into guest physical DRAM (`AddressSpace`) and optionally extracts
// the `tohost` symbol address from `.symtab` for `riscv-tests` HTIF exit
// detection.
// =============================================================================

#pragma once

#include <optional>
#include <string>

#include "core/types.hpp"
#include "mmu/address_space.hpp"

namespace prism {

// Entry point and optional HTIF `tohost` address extracted from an RV64 ELF64.
struct LoadedElf {
    Addr entry_pc = 0;
    std::optional<Addr> tohost_addr;
};

// Validates and loads an RV64 little-endian ELF64 file at `path` into `bus`,
// throwing `std::runtime_error` on I/O, format, architecture, or bounds errors.
LoadedElf load_elf64(const std::string& path, AddressSpace& bus);

}  // namespace prism
