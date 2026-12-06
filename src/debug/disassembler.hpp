// =============================================================================
// debug/disassembler.hpp — Capstone RV64 & ARM64 Disassembler Wrapper
// =============================================================================
//
// Provides lightweight, stateless disassembly helpers for `--dump-asm` and
// differential test diagnostics:
//   - `disassemble_rv64`: decodes little-endian RV64GC/RVC guest machine bytes.
//   - `disassemble_arm64`: decodes emitted AArch64 host JIT machine code.
// =============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "core/types.hpp"

namespace prism {

// Stateless `capstone`-backed disassembler for guest RV64 and host ARM64 code.
class Disassembler {
public:
    // Disassembles `size` bytes of RV64 + RVC guest machine code starting at `start_pc`.
    static std::string disassemble_rv64(const uint8_t* code, size_t size, Addr start_pc);

    // Disassembles `size` bytes of host ARM64 machine code starting at `start_addr`.
    static std::string disassemble_arm64(const uint8_t* code, size_t size, uint64_t start_addr);
};

}  // namespace prism
