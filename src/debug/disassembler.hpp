#pragma once

// =============================================================================
// debug/disassembler.hpp — Capstone RV64, ARM64, & x86_64 Disassembler Wrapper
// =============================================================================
//
// Provides lightweight, thread-safe disassembly helpers backed by lazily
// initialized `thread_local` Capstone handles for `--dump-asm` and diagnostic
// test output:
//   - `DisassembleRv64`:   decodes little-endian RV64GC/RVC guest machine bytes.
//   - `DisassembleArm64`:  decodes emitted AArch64 host JIT machine code.
//   - `DisassembleX86_64`: decodes emitted x86_64 host JIT machine code.
//   - `DisassembleHost`:   dispatches by `HostArch` without exposing host ISAs
//                          to callers such as `JitExecutionEngine`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string>

#include "core/status.hpp"
#include "core/types.hpp"

namespace prism {

// Thread-safe `capstone`-backed disassembler for guest RV64 and host JIT code.
class Disassembler {
 public:
  // Disassembles `size` bytes of RV64 + RVC guest machine code starting at `start_pc`.
  static Result<std::string> DisassembleRv64(const uint8_t* code, size_t size, Addr start_pc);

  // Disassembles `size` bytes of host ARM64 machine code starting at `start_addr`.
  static Result<std::string> DisassembleArm64(const uint8_t* code, size_t size,
                                              uint64_t start_addr);

  // Disassembles `size` bytes of host x86_64 machine code starting at `start_addr`.
  static Result<std::string> DisassembleX86_64(const uint8_t* code, size_t size,
                                               uint64_t start_addr);

  // Disassembles host JIT machine code according to `arch`.
  static Result<std::string> DisassembleHost(HostArch arch, const uint8_t* code, size_t size,
                                             uint64_t start_addr);
};

}  // namespace prism
