#pragma once

// =============================================================================
// devices/virt_map.hpp — Single Source of Truth for the QEMU `virt` Board Map
// =============================================================================
//
// Centralizes every QEMU `virt`-compatible physical address, MMIO window size,
// PLIC interrupt line, clock frequency, hart cap, and SiFive finisher magic
// value shared across:
//   - Peripheral device models (`Clint`, `Plic`, `SifiveTest`, `Uart16550`,
//     `VirtioBlk`).
//   - Board assembly (`VirtBoard` / `Machine`).
//   - Flattened Device Tree generation (`FdtBuilder` / `BuildVirtFdt`).
//
// Keeping these definitions in one header-only module guarantees that guest-
// visible DTB nodes (`reg`, `interrupts`, `riscv,ndev`, `timebase-frequency`)
// can never silently drift from the hardware apertures registered on the bus.
// =============================================================================

#include <cstdint>

namespace prism::virt_map {

// Maximum supported SMP harts on the QEMU `virt` board.
inline constexpr uint32_t kMaxHarts = 8U;

// Main DRAM physical base address (`0x8000_0000`, matching OpenSBI & QEMU `virt`).
inline constexpr uint64_t kDramBase = 0x8000'0000ULL;

// Platform reference clocks advertised in the Devicetree and used by devices.
inline constexpr uint32_t kTimebaseHz = 10'000'000U;  // 10 MHz CLINT `mtime` timebase.
inline constexpr uint32_t kUartClockHz = 3'686'400U;  // Standard QEMU `virt` NS16550A clock.

// SiFive Test Finisher / syscon (`0x0010_0000`, 4 KiB) for OpenSBI SRST & poweroff.
inline constexpr uint64_t kSifiveTestBase = 0x0010'0000ULL;
inline constexpr uint64_t kSifiveTestSize = 0x1000ULL;
inline constexpr uint32_t kSifiveFinisherFail = 0x3333U;
inline constexpr uint32_t kSifiveFinisherPass = 0x5555U;
inline constexpr uint32_t kSifiveFinisherReset = 0x7777U;

// Core Local Interruptor (`0x0200_0000`, 64 KiB) for `msip`, `mtimecmp`, and `mtime`.
inline constexpr uint64_t kClintBase = 0x0200'0000ULL;
inline constexpr uint64_t kClintSize = 0x10000ULL;

// Platform-Level Interrupt Controller (`0x0C00_0000`, 6 MiB covering priorities,
// pending/enable bitmaps, and all `2 * kMaxHarts` M/S target contexts).
inline constexpr uint64_t kPlicBase = 0x0C00'0000ULL;
inline constexpr uint64_t kPlicSize = 0x0060'0000ULL;
inline constexpr uint32_t kPlicNumSources = 95U;

// NS16550A UART0 (`0x1000_0000`, 256 B, PLIC IRQ 10).
inline constexpr uint64_t kUartBase = 0x1000'0000ULL;
inline constexpr uint64_t kUartSize = 0x100ULL;
inline constexpr uint32_t kUartIrq = 10U;

// VirtIO-MMIO v2 block device (`0x1000_1000`, 4 KiB, PLIC IRQ 1).
inline constexpr uint64_t kVirtioBlkBase = 0x1000'1000ULL;
inline constexpr uint64_t kVirtioBlkSize = 0x1000ULL;
inline constexpr uint32_t kVirtioBlkIrq = 1U;

}  // namespace prism::virt_map
