#pragma once

// =============================================================================
// machine/virt_board.hpp — QEMU `virt` Hardware Platform & Boot Image Assembly
// =============================================================================
//
// Owns the physical address space (`AddressSpace`), shared `AsyncIoPool`, and
// QEMU `virt` MMIO peripherals, registering every aperture strictly from
// `prism::virt_map`:
//   - DRAM:           `virt_map::kDramBase` (`ram_mb` MiB)
//   - SiFive Test:    `virt_map::kSifiveTestBase` (`4 KiB`)
//   - Goldfish RTC:   `virt_map::kGoldfishRtcBase` (`4 KiB`, PLIC IRQ 11)
//   - CLINT:          `virt_map::kClintBase` (`64 KiB`, `num_harts` contexts)
//   - PLIC:           `virt_map::kPlicBase` (`6 MiB`, `95` IRQ sources, `2 * N` ctx)
//   - UART0:          `virt_map::kUartBase` (`256 B`, PLIC IRQ 10)
//   - VirtIO Slots:   `0..7` (`0x1000_1000..0x1000_8000`, PLIC IRQs `1..8`:
//                     blk, rng, console, net, and up to 4 virtio-fs shares)
//
// Also encapsulates bare-metal ELF64 vs. OpenSBI + Linux firmware/kernel/initrd
// loading (including CLINT wall-clock activation at `virt_map::kTimebaseHz`)
// and per-hart interrupt line routing (`SyncHartIrqLines`).
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/isa_config.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "core/virt_map.hpp"
#include "devices/clint.hpp"
#include "devices/goldfish_rtc.hpp"
#include "devices/plic.hpp"
#include "devices/sifive_test.hpp"
#include "devices/uart16550.hpp"
#include "fs/share_config.hpp"
#include "mmu/address_space.hpp"

namespace prism {

// Forward-declared to keep heavy VirtIO device headers and `AsyncIoPool` out of
// `virt_board.hpp`; only the 5 fixed QEMU `virt` peripherals + `AddressSpace`
// are stored inline by value, while optional VirtIO slots live behind pointers.
class AsyncIoPool;
class CsrBank;
class NetBackend;
class VirtioBlkBackend;
class VirtioConsoleBackend;
class VirtioDeviceBackend;
class VirtioMmioDevice;
class VirtioNetBackend;

// Configuration parameters consumed by `VirtBoard::Create`.
struct VirtBoardConfig {
  size_t ram_mb = 128;
  uint32_t num_harts = 1U;
  IsaConfig isa;

  std::string bios_path;
  std::string kernel_path;
  std::string initrd_path;
  std::string cmdline;
  std::string dtb_dump_path;
  std::string disk_path;
  bool enable_virtio_rng = false;
  bool enable_virtio_console = false;
  NetBackend* net_backend = nullptr;  // Non-null mounts `VirtioNetBackend` in Slot 3.
  std::vector<ShareConfig> shares;    // Up to 4 VirtIO-fs shares mounted in Slots 4..7.

  std::function<void(uint8_t)> uart_tx_callback;
  std::function<void(int)> on_poweroff;
  std::function<void()> on_reset;
  std::function<void(uint64_t paddr)> on_dma_code_page_write;
  std::function<void()> on_irq_wake;
};

// Resolved boot entry state produced by ELF64 or firmware+Linux image loading.
struct VirtBootInfo {
  Addr entry_pc = 0;
  Addr dtb_addr = 0;
  Addr fw_dynamic_info_addr = 0;
  std::optional<Addr> tohost_addr;
};

// QEMU `virt`-compatible hardware platform owning physical memory and MMIO devices.
class VirtBoard {
 public:
  // Builds a complete QEMU `virt` board, attaches optional VirtIO disk storage,
  // and loads the configured ELF64 or OpenSBI + Linux boot images into DRAM.
  static Result<std::unique_ptr<VirtBoard>> Create(const VirtBoardConfig& cfg);

  // Out-of-line destructor required because `io_pool_` (`AsyncIoPool`) and
  // `virtio_slots_` (`VirtioMmioDevice`) hold `std::unique_ptr` to forward-
  // declared types whose complete definitions live in `virt_board.cpp`.
  ~VirtBoard();

  VirtBoard(const VirtBoard&) = delete;
  VirtBoard& operator=(const VirtBoard&) = delete;

  // Synchronizes CLINT (`MTIP`/`MSIP`) and PLIC (`MEIP`/`SEIP`) hardware lines
  // into `csrs` for `hart_id`.
  void SyncHartIrqLines(uint32_t hart_id, CsrBank& csrs) const noexcept;

  AddressSpace& Bus() noexcept { return bus_; }
  const AddressSpace& Bus() const noexcept { return bus_; }

  Clint& ClintDev() noexcept { return clint_; }
  const Clint& ClintDev() const noexcept { return clint_; }

  Plic& PlicDev() noexcept { return plic_; }
  const Plic& PlicDev() const noexcept { return plic_; }

  Uart16550& Uart() noexcept { return uart_; }
  const Uart16550& Uart() const noexcept { return uart_; }

  GoldfishRtc& Rtc() noexcept { return rtc_; }
  const GoldfishRtc& Rtc() const noexcept { return rtc_; }

  // Attaches a `VirtioDeviceBackend` into QEMU `virt` MMIO slot `0..7`
  // (`VirtioSlotBase(slot)`, `VirtioSlotIrq(slot)`) and registers its MMIO window.
  Status AttachVirtioDevice(uint32_t slot, std::unique_ptr<VirtioDeviceBackend> backend);

  // Returns descriptors for every populated VirtIO-MMIO slot (`DeviceId() != 0`),
  // ordered by slot index, to feed directly into DTB generation.
  std::vector<virt_map::VirtioMmioSlotDesc> ActiveVirtioSlots() const;

  // Resets all board peripherals to power-on state in deterministic order
  // (leaf MMIO devices first -> PLIC -> CLINT) while preserving static wiring.
  void ResetDevices();

  // Returns `true` iff any async VirtIO disk or filesystem request is currently
  // reserved, queued, or executing on the board's shared `AsyncIoPool`.
  bool HasInFlightAsyncIo() const noexcept;

  // Non-destructively waits until all in-flight async VirtIO requests have
  // completed without resetting device state or discarding pending writes.
  void DrainAsyncIo();

  // Cancels & drains all VirtIO devices and joins the shared `AsyncIoPool`
  // worker threads. Safe to call multiple times (called from `~Machine()`).
  void ShutdownAsyncIo();

  // Zeroes guest DRAM and reloads the configured ELF64 or OpenSBI + Linux +
  // initrd + freshly generated DTB boot images for a clean warm reboot.
  Status ReloadBootImages();

  VirtioMmioDevice* VirtioSlot(uint32_t slot) noexcept {
    return (slot < virt_map::kVirtioSlotCount) ? virtio_slots_[slot].get() : nullptr;
  }
  const VirtioMmioDevice* VirtioSlot(uint32_t slot) const noexcept {
    return (slot < virt_map::kVirtioSlotCount) ? virtio_slots_[slot].get() : nullptr;
  }

  VirtioMmioDevice& VirtioBlkDev() noexcept { return *virtio_slots_[virt_map::kVirtioBlkSlot]; }
  const VirtioMmioDevice& VirtioBlkDev() const noexcept {
    return *virtio_slots_[virt_map::kVirtioBlkSlot];
  }

  VirtioBlkBackend& VirtioBlk() noexcept { return *virtio_blk_backend_; }
  const VirtioBlkBackend& VirtioBlk() const noexcept { return *virtio_blk_backend_; }

  VirtioMmioDevice* VirtioConsoleDev() noexcept { return VirtioSlot(virt_map::kVirtioConsoleSlot); }
  const VirtioMmioDevice* VirtioConsoleDev() const noexcept {
    return VirtioSlot(virt_map::kVirtioConsoleSlot);
  }
  VirtioConsoleBackend* VirtioConsole() noexcept { return virtio_console_backend_; }
  const VirtioConsoleBackend* VirtioConsole() const noexcept { return virtio_console_backend_; }

  VirtioMmioDevice* VirtioNetDev() noexcept { return VirtioSlot(virt_map::kVirtioNetSlot); }
  const VirtioMmioDevice* VirtioNetDev() const noexcept {
    return VirtioSlot(virt_map::kVirtioNetSlot);
  }
  VirtioNetBackend* VirtioNet() noexcept { return virtio_net_backend_; }
  const VirtioNetBackend* VirtioNet() const noexcept { return virtio_net_backend_; }

  const VirtBootInfo& BootInfo() const noexcept { return boot_info_; }

 private:
  VirtBoard(AddressSpace bus, const VirtBoardConfig& cfg);
  Status LoadConfiguredBootImages();

  AddressSpace bus_;
  Clint clint_;
  Plic plic_;
  SifiveTest sifive_test_;
  GoldfishRtc rtc_;
  Uart16550 uart_;
  std::function<void(uint64_t paddr)> on_dma_code_page_write_;
  // Declared BEFORE `virtio_slots_` so reverse member destruction tears down
  // every `VirtioMmioDevice` (draining async backends) before `io_pool_` joins
  // workers, and strictly before `plic_` / `bus_` are destroyed.
  std::unique_ptr<AsyncIoPool> io_pool_;
  std::array<std::unique_ptr<VirtioMmioDevice>, virt_map::kVirtioSlotCount> virtio_slots_{};
  VirtioBlkBackend* virtio_blk_backend_ = nullptr;
  VirtioConsoleBackend* virtio_console_backend_ = nullptr;
  VirtioNetBackend* virtio_net_backend_ = nullptr;

  // Immutable boot-image configuration retained so `ReloadBootImages()` can
  // reconstruct a clean DRAM image + fresh DTB on warm reboot (`0x7777`).
  uint32_t num_harts_ = 1U;
  IsaConfig isa_;
  std::string bios_path_;
  std::string kernel_path_;
  std::string initrd_path_;
  std::string cmdline_;
  std::string dtb_dump_path_;

  VirtBootInfo boot_info_{};
};

}  // namespace prism
