#pragma once

// =============================================================================
// debug/gdb_target_xml.hpp — Static-CSR-Driven GDB Target XML Description
// =============================================================================
//
// Generates the GDB Remote Serial Protocol `qXfer:features:read` XML annexes
// (`target.xml`, `riscv-64bit-cpu.xml`, optional `riscv-64bit-fpu.xml`,
// `riscv-64bit-virtual.xml`, and `riscv-64bit-csr.xml`) directly from
// `IsaConfig` and declarative `GdbCsrEntry` metadata.
//
// ARCHITECTURAL INVARIANTS:
// 1. Pure metadata path: `BuildDefaultGdbCsrList()` derives GDB-visible CSRs
//    strictly from `CsrBank::BuiltinCsrs()` and `CsrBank::IsImplementedForIsa()`
//    without instantiating a hart or invoking live CSR read callbacks.
// 2. Canonical GDB register numbering: GPRs `0..31`, `pc` at `32`, FPRs
//    `33..64` (64-bit `riscv_double` when `D` is enabled, 32-bit `ieee_single`
//    when only `F` is enabled, omitted otherwise), virtual `priv` at `65`, and
//    architectural CSRs at `65 + csr_addr`.
// 3. Header hygiene: exposes only standard library headers plus `core` and
//    `debug` contracts; third-party formatting headers stay confined to `.cpp`.
// =============================================================================

#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/isa_config.hpp"
#include "debug/gdb_target.hpp"

namespace prism {

// Builds the default list of GDB-visible architectural CSRs for `isa` directly
// from `CsrBank::BuiltinCsrs()` without instantiating a hart or invoking live
// CSR read callbacks.
std::vector<GdbCsrEntry> BuildDefaultGdbCsrList(const IsaConfig& isa);

// Generates the complete map of GDB Remote Serial Protocol `qXfer:features:read`
// XML annexes (`target.xml`, `riscv-64bit-cpu.xml`, optional
// `riscv-64bit-fpu.xml`, `riscv-64bit-virtual.xml`, and `riscv-64bit-csr.xml`).
std::unordered_map<std::string, std::string> BuildGdbTargetXmlMap(
    const IsaConfig& isa, std::span<const GdbCsrEntry> csrs);

}  // namespace prism
