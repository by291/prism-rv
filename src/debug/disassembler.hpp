#pragma once

// =============================================================================
// debug/disassembler.hpp — Capstone RV64 & ARM64 Disassembler Wrapper
// =============================================================================
//
// Provides lightweight, stateless disassembly helpers for `--dump-asm` and
// differential test diagnostics:
//   - `disassemble_rv64`: decodes little-endian RV64GC/RVC guest machine bytes.
//   - `disassemble_arm64`: decodes emitted AArch64 host JIT machine code.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string>

#include "core/status.hpp"
#include "core/types.hpp"

namespace prism {

// Stateless `capstone`-backed disassembler for guest RV64 and host ARM64 code.
class Disassembler {
  public:
    // Disassembles `size` bytes of RV64 + RVC guest machine code starting at `start_pc`.
    static Result<std::string> DisassembleRv64(const uint8_t* code, size_t size, Addr start_pc);

    // Disassembles `size` bytes of host ARM64 machine code starting at `start_addr`.
    static Result<std::string> DisassembleArm64(const uint8_t* code, size_t size,
                                                uint64_t start_addr);
};

}  // namespace prism
