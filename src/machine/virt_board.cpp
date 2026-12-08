// =============================================================================
// machine/virt_board.cpp — QEMU `virt` Board Assembly & Boot Image Loading
// =============================================================================

#include "machine/virt_board.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "core/csr.hpp"
#include "devices/async_io_pool.hpp"
#include "devices/virtio_blk.hpp"
#include "devices/virtio_console.hpp"
#include "devices/virtio_fs.hpp"
#include "devices/virtio_mmio.hpp"
#include "devices/virtio_net.hpp"
#include "devices/virtio_rng.hpp"
#include "loader/boot_loader.hpp"
#include "loader/elf_loader.hpp"
#include "machine/host_console.hpp"

namespace prism {

static_assert(virt_map::kMaxHarts <= AddressSpace::kMaxHartBits,
              "virt_map::kMaxHarts exceeds AddressSpace per-hart code-page bit capacity");

namespace {

Result<size_t> ComputeDramBytes(size_t ram_mb) {
  if (ram_mb == 0U) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "VirtBoard: ram_mb must be greater than 0");
  }

  constexpr size_t kBytesPerMb = 1024ULL * 1024ULL;
  if (ram_mb > std::numeric_limits<size_t>::max() / kBytesPerMb) {
    return Status::Error(ErrorCode::OVERFLOW_ERROR,
                         "VirtBoard: ram_mb overflows host address space");
  }

  return ram_mb * kBytesPerMb;
}

}  // namespace

VirtBoard::VirtBoard(AddressSpace bus, const VirtBoardConfig& cfg)
    : bus_(std::move(bus)),
      clint_(cfg.num_harts),
      plic_(cfg.num_harts, {}, virt_map::kPlicNumSources),
      sifive_test_(cfg.on_poweroff, cfg.on_reset),
      rtc_(plic_, virt_map::kGoldfishRtcIrq),
      uart_(plic_, virt_map::kUartIrq),
      on_dma_code_page_write_(cfg.on_dma_code_page_write),
      num_harts_(cfg.num_harts),
      isa_(cfg.isa),
      bios_path_(cfg.bios_path),
      kernel_path_(cfg.kernel_path),
      initrd_path_(cfg.initrd_path),
      cmdline_(cfg.cmdline),
      dtb_dump_path_(cfg.dtb_dump_path) {}

// Defined out-of-line so `std::unique_ptr<AsyncIoPool>` and
// `std::unique_ptr<VirtioMmioDevice>` destroy complete types in reverse member
// declaration order (VirtIO slots drain before `io_pool_` joins workers).
VirtBoard::~VirtBoard() = default;

Status VirtBoard::AttachVirtioDevice(uint32_t slot, std::unique_ptr<VirtioDeviceBackend> backend) {
  if (slot >= virt_map::kVirtioSlotCount) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "VirtBoard: VirtIO slot {} out of range (0..{})", slot,
                          virt_map::kVirtioSlotCount - 1U);
  }
  if (backend == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "VirtBoard: VirtIO backend must not be null");
  }
  if (virtio_slots_[slot] != nullptr) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "VirtBoard: VirtIO slot {} already occupied",
                          slot);
  }

  const virt_map::VirtioMmioSlotDesc desc = virt_map::MakeVirtioSlotDesc(slot);
  auto dev = std::make_unique<VirtioMmioDevice>(bus_, plic_, desc.irq, std::move(backend),
                                                on_dma_code_page_write_);
  const Status st = bus_.RegisterMmio(desc.base, desc.size, dev.get());
  if (!st.IsOk()) {
    return st;
  }

  virtio_slots_[slot] = std::move(dev);
  return Status::Ok();
}

std::vector<virt_map::VirtioMmioSlotDesc> VirtBoard::ActiveVirtioSlots() const {
  std::vector<virt_map::VirtioMmioSlotDesc> active;
  for (uint32_t slot = 0U; slot < virt_map::kVirtioSlotCount; ++slot) {
    if (virtio_slots_[slot] != nullptr && virtio_slots_[slot]->DeviceId() != 0U) {
      active.push_back(virt_map::MakeVirtioSlotDesc(slot));
    }
  }
  return active;
}

void VirtBoard::ResetDevices() {
  // Reset leaf peripherals first so they lower their PLIC lines before the PLIC
  // itself is reset, then reset the PLIC and CLINT cleanly.
  for (auto& dev : virtio_slots_) {
    if (dev != nullptr) {
      dev->Reset();
    }
  }

  rtc_.Reset();
  uart_.Reset();
  sifive_test_.Reset();
  plic_.Reset();
  clint_.Reset();
}

bool VirtBoard::HasInFlightAsyncIo() const noexcept {
  return io_pool_ != nullptr && io_pool_->HasInFlight();
}

void VirtBoard::DrainAsyncIo() {
  for (auto& dev : virtio_slots_) {
    if (dev != nullptr && dev->Backend() != nullptr) {
      dev->Backend()->DrainAsync();
    }
  }
}

void VirtBoard::ShutdownAsyncIo() {
  ResetDevices();
  if (io_pool_ != nullptr) {
    io_pool_->Shutdown();
  }
}

Status VirtBoard::LoadConfiguredBootImages() {
  boot_info_ = VirtBootInfo{};

  // Load guest boot images when a kernel path is provided (standalone unit tests
  // may construct a blank board with `kernel_path_.empty()`).
  if (kernel_path_.empty()) {
    return Status::Ok();
  }

  if (bios_path_.empty()) {
    auto loaded_res = LoadElf64(kernel_path_, bus_);
    if (!loaded_res.IsOk()) {
      return loaded_res.GetStatus();
    }

    const LoadedElf& loaded = loaded_res.Value();
    boot_info_.entry_pc = loaded.entry_pc;
    boot_info_.tohost_addr = loaded.tohost_addr;
    return Status::Ok();
  }

  BootLoadRequest boot_req{};
  boot_req.bios_path = bios_path_;
  boot_req.kernel_path = kernel_path_;
  boot_req.initrd_path = initrd_path_;
  boot_req.cmdline = cmdline_.empty() ? "console=ttyS0 earlycon=sbi" : cmdline_;
  boot_req.dtb_dump_path = dtb_dump_path_;
  boot_req.num_harts = num_harts_;
  boot_req.isa = isa_;
  boot_req.virtio_mmio_slots = ActiveVirtioSlots();

  auto boot_res = LoadFirmwareBootImages(boot_req, bus_);
  if (!boot_res.IsOk()) {
    return boot_res.GetStatus();
  }

  boot_info_.entry_pc = boot_res.Value().entry_pc;
  boot_info_.dtb_addr = boot_res.Value().dtb_addr;
  boot_info_.fw_dynamic_info_addr = boot_res.Value().fw_dynamic_info_addr;

  // Drive CLINT `mtime` from the real host monotonic clock at 10 MHz to match
  // DTB `timebase-frequency`, preventing timer-interrupt storms and spurious
  // RCU stalls in Linux under fast JIT execution.
  clint_.EnableWallClock(virt_map::kTimebaseHz);
  return Status::Ok();
}

Status VirtBoard::ReloadBootImages() {
  bus_.ClearDram();
  return LoadConfiguredBootImages();
}

Result<std::unique_ptr<VirtBoard>> VirtBoard::Create(const VirtBoardConfig& cfg) {
  if (cfg.num_harts == 0U || cfg.num_harts > virt_map::kMaxHarts) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "VirtBoard: num_harts must be in range 1..{} (got {})",
                          virt_map::kMaxHarts, cfg.num_harts);
  }

  auto dram_bytes_res = ComputeDramBytes(cfg.ram_mb);
  if (!dram_bytes_res.IsOk()) {
    return dram_bytes_res.GetStatus();
  }

  auto bus_res = AddressSpace::Create(virt_map::kDramBase, dram_bytes_res.Value());
  if (!bus_res.IsOk()) {
    return bus_res.GetStatus();
  }

  std::unique_ptr<VirtBoard> board(new VirtBoard(std::move(bus_res).Value(), cfg));

  // Wire multi-hart WFI wakeup callbacks on CLINT IPIs and PLIC IRQs when requested.
  if (cfg.on_irq_wake) {
    board->clint_.SetIpiWakeCallback([cb = cfg.on_irq_wake](uint32_t /*target_hart*/) { cb(); });
    board->plic_.SetIrqWakeCallback(cfg.on_irq_wake);
  }

  // Create the shared bounded async I/O worker pool backing `VirtioBlkBackend`
  // and `VirtioFsBackend` slots. Passing `cfg.on_irq_wake` ensures a headless
  // hart parked in `WFI` re-evaluates its halt state when the last task drains.
  board->io_pool_ = std::make_unique<AsyncIoPool>(
      AsyncIoPool::DefaultWorkerCount(), AsyncIoPool::kDefaultMaxQueueDepth, cfg.on_irq_wake);

  // Register every core QEMU `virt` MMIO peripheral strictly from `virt_map`.
  const std::array<Status, 5> mmio_statuses = {
      board->bus_.RegisterMmio(virt_map::kSifiveTestBase, virt_map::kSifiveTestSize,
                               &board->sifive_test_),
      board->bus_.RegisterMmio(virt_map::kGoldfishRtcBase, virt_map::kGoldfishRtcSize,
                               &board->rtc_),
      board->bus_.RegisterMmio(virt_map::kClintBase, virt_map::kClintSize, &board->clint_),
      board->bus_.RegisterMmio(virt_map::kPlicBase, virt_map::kPlicSize, &board->plic_),
      board->bus_.RegisterMmio(virt_map::kUartBase, virt_map::kUartSize, &board->uart_),
  };
  for (const Status& st : mmio_statuses) {
    if (!st.IsOk()) {
      return st;
    }
  }

  // Install primary block backend into VirtIO-MMIO Slot 0 (`0x1000_1000`, IRQ 1).
  auto blk_backend = std::make_unique<VirtioBlkBackend>();
  board->virtio_blk_backend_ = blk_backend.get();
  if (const Status st = board->AttachVirtioDevice(virt_map::kVirtioBlkSlot, std::move(blk_backend));
      !st.IsOk()) {
    return st;
  }
  board->virtio_blk_backend_->AttachAsyncIo(board->io_pool_.get(),
                                            board->VirtioSlot(virt_map::kVirtioBlkSlot));

  // Optionally install VirtIO-RNG into Slot 1 (`0x1000_2000`, IRQ 2).
  if (cfg.enable_virtio_rng) {
    if (const Status st = board->AttachVirtioDevice(virt_map::kVirtioRngSlot,
                                                    std::make_unique<VirtioRngBackend>());
        !st.IsOk()) {
      return st;
    }
  }

  const std::function<void(uint8_t)> tx_sink =
      cfg.uart_tx_callback ? cfg.uart_tx_callback
                           : std::function<void(uint8_t)>(&HostConsole::WriteStdoutByte);
  board->uart_.SetTxCallback(tx_sink);

  // Optionally install single-port VirtIO-console into Slot 2 (`0x1000_3000`, IRQ 3).
  if (cfg.enable_virtio_console) {
    auto console_backend = std::make_unique<VirtioConsoleBackend>(tx_sink);
    board->virtio_console_backend_ = console_backend.get();
    if (const Status st =
            board->AttachVirtioDevice(virt_map::kVirtioConsoleSlot, std::move(console_backend));
        !st.IsOk()) {
      return st;
    }
  }

  // Optionally install VirtIO-net into Slot 3 (`0x1000_4000`, IRQ 4).
  if (cfg.net_backend != nullptr) {
    auto net_dev_backend = std::make_unique<VirtioNetBackend>(cfg.net_backend);
    board->virtio_net_backend_ = net_dev_backend.get();
    if (const Status st =
            board->AttachVirtioDevice(virt_map::kVirtioNetSlot, std::move(net_dev_backend));
        !st.IsOk()) {
      return st;
    }
  }

  // Optionally install up to 4 VirtIO-fs host shares into Slots 4..7 (`0x1000_5000..0x1000_8000`).
  if (!cfg.shares.empty()) {
    if (const Status st = ValidateShareConfigs(cfg.shares); !st.IsOk()) {
      return st;
    }

    for (size_t i = 0U; i < cfg.shares.size(); ++i) {
      auto srv_res = FuseServer::Create(cfg.shares[i]);
      if (!srv_res.IsOk()) {
        return srv_res.GetStatus();
      }

      const uint32_t slot = virt_map::kVirtioFsSlotBase + static_cast<uint32_t>(i);
      auto fs_backend = std::make_unique<VirtioFsBackend>(std::move(srv_res).Value());
      VirtioFsBackend* const fs_raw = fs_backend.get();
      if (const Status st = board->AttachVirtioDevice(slot, std::move(fs_backend)); !st.IsOk()) {
        return st;
      }
      fs_raw->AttachAsyncIo(board->io_pool_.get(), board->VirtioSlot(slot));
    }
  }

  if (!cfg.disk_path.empty() && !board->virtio_blk_backend_->AttachImage(cfg.disk_path)) {
    return Status::Errorf(ErrorCode::IO_ERROR, "VirtBoard: failed to attach VirtIO disk image '{}'",
                          cfg.disk_path);
  }

  if (const Status load_st = board->LoadConfiguredBootImages(); !load_st.IsOk()) {
    return load_st;
  }

  return board;
}

void VirtBoard::SyncHartIrqLines(uint32_t hart_id, CsrBank& csrs) const noexcept {
  csrs.SetIrqBits(csr::kIrqMtip, clint_.MtipPending(hart_id));
  csrs.SetIrqBits(csr::kIrqMsip, clint_.MsipPending(hart_id));
  csrs.SetIrqBits(csr::kIrqMeip, plic_.MeipPending(hart_id));
  csrs.SetIrqBits(csr::kIrqSeip, plic_.SeipPending(hart_id));
}

}  // namespace prism
