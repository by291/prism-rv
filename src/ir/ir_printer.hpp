#pragma once

// =============================================================================
// ir/ir_printer.hpp — Deterministic Human-Readable IR Disassembly Printer
// =============================================================================
//
// Formats an `IrBlock` into a deterministic textual listing used by unit tests
// and the `--dump-ir` diagnostic flag. Gracefully handles invalid/unverified
// temporary IDs or enum values so callers can inspect broken IR during testing.
// =============================================================================

#include <string>

#include "ir/ir_block.hpp"

namespace prism {

// Returns a deterministic textual dump of `block` and all contained ops.
std::string PrintIr(const IrBlock& block);

}  // namespace prism
