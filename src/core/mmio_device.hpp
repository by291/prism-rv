#pragma once

// =============================================================================
// core/mmio_device.hpp — Abstract Memory-Mapped I/O (MMIO) Device Interface
// =============================================================================
//
// Defines the uniform `Device` contract implemented by all platform peripherals
// (CLINT, PLIC, Goldfish RTC, 16550 UART, VirtIO-MMIO, and test finishers) and
// dispatched by physical `AddressSpace`:
//   - `Read(offset, size)`: performs an `8`/`16`/`32`/`64`-bit MMIO register
//     read relative to the device's registered base address.
//   - `Write(offset, size, value)`: performs a width-qualified MMIO register
//     write relative to the device's registered base address.
//
// Lives in `src/core/` (Layer 0) as a pure `<cstdint>` interface so `src/mmu/`
// (Layer 1) dispatches MMIO devices without depending back on `src/devices/`
// (Layer 2).
// =============================================================================

#include <cstdint>

namespace prism {

// Abstract interface for memory-mapped I/O peripherals attached to `AddressSpace`.
class Device {
 public:
  virtual ~Device() = default;

  // Reads `size` bytes (`1`, `2`, `4`, or `8`) at byte `offset` within the device.
  virtual uint64_t Read(uint64_t offset, uint8_t size) = 0;

  // Performs a side-effect-free debugger read of `size` bytes at byte `offset`.
  // Devices whose normal `Read` pops FIFOs, clears latched IRQ status, or claims
  // interrupts must override `Peek` so debugger inspection never perturbs guest
  // state; pure read devices inherit the default delegation to `Read`.
  virtual uint64_t Peek(uint64_t offset, uint8_t size) { return Read(offset, size); }

  // Writes the low `size` bytes (`1`, `2`, `4`, or `8`) of `value` at byte `offset`.
  virtual void Write(uint64_t offset, uint8_t size, uint64_t value) = 0;

  // Restores guest-visible device registers, FIFOs, and latched interrupt state
  // to power-on reset defaults while preserving static host wiring (PLIC/bus
  // references, callbacks, attached backing images, and clock mode).
  virtual void Reset() {}
};

}  // namespace prism
