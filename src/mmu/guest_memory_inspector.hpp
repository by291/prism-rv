#pragma once

// =============================================================================
// mmu/guest_memory_inspector.hpp — Side-Effect-Free Debugger Memory Inspector
// =============================================================================
//
// Isolates debugger-facing guest memory inspection (`TranslateDebug`,
// `DebugRead`, `DebugWrite`) from architectural `Mmu` execution:
//   - Never mutates `CpuState::trap_pending`, `CpuState::pending_trap`,
//     guest PTE `A`/`D` bits, or `SoftTlb` entries.
//   - Routes MMIO reads through side-effect-free `AddressSpace::PeekPhys` so
//     inspecting UART RBR / PLIC claim registers never consumes device state.
//   - Validates every page translation and physical mapping atomically before
//     committing any `DebugWrite` byte, firing `on_code_page_write` on touched
//     DRAM code pages so JIT translation-block caches stay coherent.
//
// LIFETIME INVARIANT:
//   Holds non-owning references to `AddressSpace`, `PageTableWalker`, and the
//   owning `Mmu`'s `on_code_page_write_` callback; all three MUST outlive the
//   `GuestMemoryInspector` instance.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/types.hpp"
#include "mmu/address_space.hpp"
#include "mmu/page_table_walker.hpp"

namespace prism {

// Side-effect-free guest virtual memory inspector for GDB stubs and tests.
class GuestMemoryInspector {
 public:
  GuestMemoryInspector(AddressSpace& bus, const PageTableWalker& walker,
                       const std::function<void(uint64_t paddr)>& on_code_page_write) noexcept;

  // Reject binding a temporary callback or walker to stored `const&` members.
  GuestMemoryInspector(AddressSpace&, const PageTableWalker&,
                       std::function<void(uint64_t paddr)>&&) = delete;
  GuestMemoryInspector(AddressSpace&, PageTableWalker&&,
                       const std::function<void(uint64_t paddr)>&) = delete;

  // Side-effect-free paged debugger translation: inspects `cpu.priv` directly
  // (ignoring `mstatus.MPRV`), bypasses `R/W/X/U/SUM/MXR` and PMP traps, never
  // mutates PTE `A`/`D` bits, never populates `SoftTlb`, and never sets
  // `cpu.trap_pending`.
  std::optional<Addr> TranslateDebug(const CpuState& cpu, const CsrBank& csrs,
                                     Addr vaddr) const noexcept;

  // Side-effect-free debugger memory read spanning arbitrary 4 KiB pages.
  // Dispatches DRAM reads via relaxed-atomic helpers and MMIO reads via
  // `AddressSpace::PeekPhys`. Returns `false` if any byte in
  // `[vaddr, vaddr + len)` fails translation or maps to an unmapped region.
  bool DebugRead(const CpuState& cpu, const CsrBank& csrs, Addr vaddr, size_t len,
                 uint8_t* dst) const;

  // Side-effect-free debugger memory write spanning arbitrary 4 KiB pages.
  // Validates every page translation and physical mapping atomically before
  // committing any byte, never mutates PTE `A`/`D` bits or `SoftTlb`, and
  // invokes `on_code_page_write_` for touched DRAM code pages.
  bool DebugWrite(const CpuState& cpu, const CsrBank& csrs, Addr vaddr, size_t len,
                  const uint8_t* src) const;

 private:
  bool PeekPhysBytes(uint64_t paddr, size_t len, uint8_t* dst) const;
  bool WritePhysBytes(uint64_t paddr, size_t len, const uint8_t* src) const;

  AddressSpace& bus_;
  const PageTableWalker& walker_;
  const std::function<void(uint64_t paddr)>& on_code_page_write_;
};

}  // namespace prism
