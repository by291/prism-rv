// =============================================================================
// tests/unit/test_devices.cpp — Unit Tests for CLINT, PLIC, UART16550, VirtIO
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/wait_helpers.hpp"
#include "core/types.hpp"
#include "devices/async_io_pool.hpp"
#include "devices/clint.hpp"
#include "devices/goldfish_rtc.hpp"
#include "devices/plic.hpp"
#include "devices/sifive_test.hpp"
#include "devices/uart16550.hpp"
#include "devices/virtio_async_dispatcher.hpp"
#include "devices/virtio_blk.hpp"
#include "devices/virtio_console.hpp"
#include "devices/virtio_mmio.hpp"
#include "devices/virtio_net.hpp"
#include "devices/virtio_rng.hpp"
#include "mmu/address_space.hpp"

namespace {

using prism::AddressSpace;
using prism::AsyncIoPool;
using prism::Clint;
using prism::kPageMask;
using prism::kPageSize;
using prism::Plic;
using prism::Uart16550;
using prism::VirtioAsyncDispatcher;
using prism::VirtioBlkBackend;
using prism::VirtioDeviceBackend;
using prism::VirtioMmioDevice;
using prism::VirtioTransportAccess;
using prism::VirtqChain;
using prism::VirtqDesc;
using prism::VirtqueueConfig;

// QEMU `virt` PLIC register offsets used by `xv6-riscv` (`kernel/plic.c`).
constexpr uint64_t kPlicPendingBase = 0x001000ULL;
constexpr uint64_t kPlicMEnableBase = 0x002000ULL;
constexpr uint64_t kPlicSEnableBase = 0x002080ULL;
constexpr uint64_t kPlicMThreshold = 0x200000ULL;
constexpr uint64_t kPlicMClaim = 0x200004ULL;
constexpr uint64_t kPlicSThreshold = 0x201000ULL;
constexpr uint64_t kPlicSClaim = 0x201004ULL;

// VirtIO-MMIO v2 offsets & constants (`xv6-riscv` `kernel/virtio.h`).
constexpr uint64_t kVirtioMagicValue = 0x000ULL;
constexpr uint64_t kVirtioVersion = 0x004ULL;
constexpr uint64_t kVirtioDeviceId = 0x008ULL;
constexpr uint64_t kVirtioVendorId = 0x00CULL;
constexpr uint64_t kVirtioDeviceFeatures = 0x010ULL;
constexpr uint64_t kVirtioDeviceFeaturesSel = 0x014ULL;
constexpr uint64_t kVirtioDriverFeatures = 0x020ULL;
constexpr uint64_t kVirtioDriverFeaturesSel = 0x024ULL;
constexpr uint64_t kVirtioQueueSel = 0x030ULL;
constexpr uint64_t kVirtioQueueNumMax = 0x034ULL;
constexpr uint64_t kVirtioQueueNum = 0x038ULL;
constexpr uint64_t kVirtioQueueReady = 0x044ULL;
constexpr uint64_t kVirtioQueueNotify = 0x050ULL;
constexpr uint64_t kVirtioInterruptStatus = 0x060ULL;
constexpr uint64_t kVirtioInterruptAck = 0x064ULL;
constexpr uint64_t kVirtioStatus = 0x070ULL;
constexpr uint64_t kVirtioQueueDescLow = 0x080ULL;
constexpr uint64_t kVirtioQueueDescHigh = 0x084ULL;
constexpr uint64_t kVirtioQueueDriverLow = 0x090ULL;
constexpr uint64_t kVirtioQueueDriverHigh = 0x094ULL;
constexpr uint64_t kVirtioQueueDeviceLow = 0x0A0ULL;
constexpr uint64_t kVirtioQueueDeviceHigh = 0x0A4ULL;
constexpr uint64_t kVirtioConfigGen = 0x0FCULL;
constexpr uint64_t kVirtioConfigCapacity = 0x100ULL;

constexpr uint32_t kVirtioStatusAcknowledge = 1U;
constexpr uint32_t kVirtioStatusDriver = 2U;
constexpr uint32_t kVirtioStatusDriverOk = 4U;
constexpr uint32_t kVirtioStatusFeaturesOk = 8U;

constexpr uint16_t kVirtqDescFlagNext = 1U;
constexpr uint16_t kVirtqDescFlagWrite = 2U;
constexpr uint16_t kVirtqDescFlagIndirect = 4U;

constexpr uint32_t kVirtioBlkTIn = 0U;
constexpr uint32_t kVirtioBlkTOut = 1U;
constexpr uint32_t kVirtioBlkTFlush = 4U;

constexpr uint8_t kVirtioBlkSOk = 0U;
constexpr uint8_t kVirtioBlkSIoErr = 1U;
constexpr uint8_t kVirtioBlkSUnsupp = 2U;

void WriteDramU16(AddressSpace& bus, uint64_t paddr, uint16_t v) {
  ASSERT_TRUE(bus.WritePhys(paddr, 2, v));
}

void WriteDramU32(AddressSpace& bus, uint64_t paddr, uint32_t v) {
  ASSERT_TRUE(bus.WritePhys(paddr, 4, v));
}

void WriteDramU64(AddressSpace& bus, uint64_t paddr, uint64_t v) {
  ASSERT_TRUE(bus.WritePhys(paddr, 8, v));
}

uint16_t ReadDramU16(AddressSpace& bus, uint64_t paddr) {
  uint64_t out = 0;
  EXPECT_TRUE(bus.ReadPhys(paddr, 2, out));
  return static_cast<uint16_t>(out);
}

uint32_t ReadDramU32(AddressSpace& bus, uint64_t paddr) {
  uint64_t out = 0;
  EXPECT_TRUE(bus.ReadPhys(paddr, 4, out));
  return static_cast<uint32_t>(out);
}

uint8_t ReadDramU8(AddressSpace& bus, uint64_t paddr) {
  uint64_t out = 0;
  EXPECT_TRUE(bus.ReadPhys(paddr, 1, out));
  return static_cast<uint8_t>(out);
}

void WriteVirtqDesc(AddressSpace& bus, uint64_t desc_table, uint16_t idx, uint64_t addr,
                    uint32_t len, uint16_t flags, uint16_t next) {
  const uint64_t base = desc_table + static_cast<uint64_t>(idx) * 16ULL;
  WriteDramU64(bus, base + 0ULL, addr);
  WriteDramU32(bus, base + 8ULL, len);
  WriteDramU16(bus, base + 12ULL, flags);
  WriteDramU16(bus, base + 14ULL, next);
}

void WriteVirtioBlkReq(AddressSpace& bus, uint64_t paddr, uint32_t type, uint64_t sector) {
  WriteDramU32(bus, paddr + 0ULL, type);
  WriteDramU32(bus, paddr + 4ULL, 0U);
  WriteDramU64(bus, paddr + 8ULL, sector);
}

struct VirtioBlkTestRig {
  VirtioBlkBackend* backend = nullptr;
  VirtioMmioDevice dev;

  VirtioBlkTestRig(AddressSpace& bus, Plic& plic, uint32_t irq = prism::virt_map::kVirtioBlkIrq,
                   std::function<void(uint64_t paddr)> on_code_page_write = {})
      : dev(bus, plic, irq, std::make_unique<VirtioBlkBackend>(), std::move(on_code_page_write)) {
    backend = static_cast<VirtioBlkBackend*>(dev.Backend());
  }
};

void SetupVirtioV2Queue(VirtioMmioDevice& dev, uint32_t queue_num, uint64_t desc_paddr,
                        uint64_t avail_paddr, uint64_t used_paddr, uint32_t queue_idx = 0U) {
  if (queue_idx == 0U) {
    dev.Write(kVirtioStatus, 4, 0U);
    uint32_t status = kVirtioStatusAcknowledge | kVirtioStatusDriver;
    dev.Write(kVirtioStatus, 4, status);

    dev.Write(kVirtioDeviceFeaturesSel, 4, 0U);
    const uint32_t feat_lo = static_cast<uint32_t>(dev.Read(kVirtioDeviceFeatures, 4));
    dev.Write(kVirtioDriverFeaturesSel, 4, 0U);
    dev.Write(kVirtioDriverFeatures, 4, feat_lo);

    dev.Write(kVirtioDeviceFeaturesSel, 4, 1U);
    const uint32_t feat_hi = static_cast<uint32_t>(dev.Read(kVirtioDeviceFeatures, 4));
    EXPECT_NE(feat_hi & 1U, 0U);
    dev.Write(kVirtioDriverFeaturesSel, 4, 1U);
    dev.Write(kVirtioDriverFeatures, 4, feat_hi & 1U);

    status |= kVirtioStatusFeaturesOk;
    dev.Write(kVirtioStatus, 4, status);
    ASSERT_NE(dev.Read(kVirtioStatus, 4) & kVirtioStatusFeaturesOk, 0ULL);
  }

  dev.Write(kVirtioQueueSel, 4, queue_idx);
  ASSERT_GE(dev.Read(kVirtioQueueNumMax, 4), queue_num);
  dev.Write(kVirtioQueueNum, 4, queue_num);

  dev.Write(kVirtioQueueDescLow, 4, static_cast<uint32_t>(desc_paddr));
  dev.Write(kVirtioQueueDescHigh, 4, static_cast<uint32_t>(desc_paddr >> 32));
  dev.Write(kVirtioQueueDriverLow, 4, static_cast<uint32_t>(avail_paddr));
  dev.Write(kVirtioQueueDriverHigh, 4, static_cast<uint32_t>(avail_paddr >> 32));
  dev.Write(kVirtioQueueDeviceLow, 4, static_cast<uint32_t>(used_paddr));
  dev.Write(kVirtioQueueDeviceHigh, 4, static_cast<uint32_t>(used_paddr >> 32));
  dev.Write(kVirtioQueueReady, 4, 1U);

  if (queue_idx == 0U) {
    const uint32_t cur_status = static_cast<uint32_t>(dev.Read(kVirtioStatus, 4));
    dev.Write(kVirtioStatus, 4, cur_status | kVirtioStatusDriverOk);
  }
}

TEST(DevicesTest, ClintTimerAndSoftwareInterrupts) {
  Clint clint;

  // On reset, `mtime == 0` and `mtimecmp == UINT64_MAX` so MTIP does not fire.
  EXPECT_EQ(clint.Mtime(), 0ULL);
  EXPECT_FALSE(clint.MtipPending());
  EXPECT_FALSE(clint.MsipPending());

  // `msip[0]` only uses bit 0.
  clint.Write(0x0000ULL, 4, 1ULL);
  EXPECT_TRUE(clint.MsipPending());
  EXPECT_EQ(clint.Read(0x0000ULL, 4), 1ULL);

  clint.Write(0x0000ULL, 4, 0xFFFF'FFFEULL);
  EXPECT_FALSE(clint.MsipPending());
  EXPECT_EQ(clint.Read(0x0000ULL, 4), 0ULL);

  clint.Write(0x0000ULL, 4, 0x3ULL);
  EXPECT_TRUE(clint.MsipPending());
  EXPECT_EQ(clint.Read(0x0000ULL, 4), 1ULL);
  clint.Write(0x0000ULL, 4, 0ULL);
  EXPECT_FALSE(clint.MsipPending());

  // 64-bit `mtimecmp[0]` and `advance_ticks`.
  clint.Write(0x4000ULL, 8, 100ULL);
  EXPECT_EQ(clint.Read(0x4000ULL, 8), 100ULL);

  clint.AdvanceTicks(99ULL);
  EXPECT_EQ(clint.Mtime(), 99ULL);
  EXPECT_FALSE(clint.MtipPending());

  clint.AdvanceTicks(1ULL);
  EXPECT_EQ(clint.Mtime(), 100ULL);
  EXPECT_TRUE(clint.MtipPending());

  // Writing a higher `mtimecmp` clears `mtip_pending()`.
  clint.Write(0x4000ULL, 8, 200ULL);
  EXPECT_FALSE(clint.MtipPending());

  // Split 32-bit lo/hi accesses for both `mtimecmp` and `mtime`.
  clint.Write(0x4004ULL, 4, 0x0000'0001ULL);
  clint.Write(0x4000ULL, 4, 0x0000'0010ULL);
  EXPECT_EQ(clint.Read(0x4000ULL, 8), 0x0000'0001'0000'0010ULL);
  EXPECT_EQ(clint.Read(0x4000ULL, 4), 0x0000'0010ULL);
  EXPECT_EQ(clint.Read(0x4004ULL, 4), 0x0000'0001ULL);

  clint.Write(0xBFF8ULL, 4, 0x0000'000FULL);
  clint.Write(0xBFFCULL, 4, 0x0000'0001ULL);
  EXPECT_EQ(clint.Mtime(), 0x0000'0001'0000'000FULL);
  EXPECT_EQ(clint.Read(0xBFF8ULL, 4), 0x0000'000FULL);
  EXPECT_EQ(clint.Read(0xBFFCULL, 4), 0x0000'0001ULL);
  EXPECT_FALSE(clint.MtipPending());

  clint.AdvanceTicks(1ULL);
  EXPECT_EQ(clint.Mtime(), 0x0000'0001'0000'0010ULL);
  EXPECT_TRUE(clint.MtipPending());
}

TEST(DevicesTest, PlicPriorityThresholdClaimCompleteAndLevelReassert) {
  Plic plic;

  // IRQ 0 priority is hardwired to 0.
  plic.Write(0x0000ULL, 4, 7ULL);
  EXPECT_EQ(plic.Read(0x0000ULL, 4), 0ULL);

  // Enable IRQ 10 in S-mode context 1 (`xv6` layout) with priority 1, threshold 0.
  plic.Write(10ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 10);
  plic.Write(kPlicSThreshold, 4, 0ULL);
  EXPECT_FALSE(plic.MeipPending());
  EXPECT_FALSE(plic.SeipPending());

  // Raise IRQ 10 -> `seip_pending() == true`.
  plic.SetIrq(10U, true);
  EXPECT_TRUE(plic.SeipPending());
  EXPECT_FALSE(plic.MeipPending());
  EXPECT_EQ(plic.Read(kPlicPendingBase, 4) & (1ULL << 10), 1ULL << 10);

  // Reading S-context `CLAIM` returns 10 and clears pending while in-flight.
  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 10ULL);
  EXPECT_EQ(plic.Read(kPlicPendingBase, 4) & (1ULL << 10), 0ULL);
  EXPECT_FALSE(plic.SeipPending());
  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 0ULL);

  // Writing `10` to `COMPLETE` while line is still asserted re-latches pending.
  plic.Write(kPlicSClaim, 4, 10ULL);
  EXPECT_TRUE(plic.SeipPending());
  EXPECT_EQ(plic.Read(kPlicPendingBase, 4) & (1ULL << 10), 1ULL << 10);

  // Claim, lower line, then complete -> stays de-asserted.
  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 10ULL);
  plic.SetIrq(10U, false);
  plic.Write(kPlicSClaim, 4, 10ULL);
  EXPECT_FALSE(plic.SeipPending());
  EXPECT_EQ(plic.Read(kPlicPendingBase, 4) & (1ULL << 10), 0ULL);

  // Priority ordering, lowest-IRQ tie-breaking, and threshold filtering in M-mode context 0.
  plic.Write(1ULL * 4ULL, 4, 3ULL);
  plic.Write(2ULL * 4ULL, 4, 5ULL);
  plic.Write(5ULL * 4ULL, 4, 5ULL);
  plic.Write(kPlicMEnableBase, 4, (1ULL << 1) | (1ULL << 2) | (1ULL << 5));
  plic.Write(kPlicMThreshold, 4, 0ULL);

  plic.SetIrq(1U, true);
  plic.SetIrq(2U, true);
  plic.SetIrq(5U, true);
  EXPECT_TRUE(plic.MeipPending());

  EXPECT_EQ(plic.Read(kPlicMClaim, 4), 2ULL);  // Priority 5, lowest ID between 2 and 5.
  EXPECT_EQ(plic.Read(kPlicMClaim, 4), 5ULL);  // Priority 5.

  // Threshold == 3 blocks priority 3 (IRQ 1).
  plic.Write(kPlicMThreshold, 4, 3ULL);
  EXPECT_FALSE(plic.MeipPending());
  EXPECT_EQ(plic.Read(kPlicMClaim, 4), 0ULL);

  plic.Write(kPlicMThreshold, 4, 2ULL);
  EXPECT_TRUE(plic.MeipPending());
  EXPECT_EQ(plic.Read(kPlicMClaim, 4), 1ULL);
  EXPECT_FALSE(plic.MeipPending());

  plic.SetIrq(1U, false);
  plic.SetIrq(2U, false);
  plic.SetIrq(5U, false);
  plic.Write(kPlicMClaim, 4, 2ULL);
  plic.Write(kPlicMClaim, 4, 5ULL);
  plic.Write(kPlicMClaim, 4, 1ULL);
  EXPECT_FALSE(plic.MeipPending());
}

TEST(DevicesTest, Uart16550TxCallbackThreIrqRxFifoAndDlab) {
  Plic plic;
  plic.Write(10ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 10);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  Uart16550 uart(plic, 10U);
  std::vector<uint8_t> tx_bytes;
  uart.SetTxCallback([&](uint8_t byte) { tx_bytes.push_back(byte); });

  // Initial LSR has THRE | TEMT (0x60) and DR == 0.
  EXPECT_EQ(uart.Read(5ULL, 1), 0x60ULL);
  EXPECT_EQ(uart.Read(2ULL, 1), 0x01ULL);

  // DLAB == 1 switches +0/+1 to DLL/DLM without affecting IER or THR.
  uart.Write(3ULL, 1, 0x80ULL);
  uart.Write(0ULL, 1, 0x03ULL);
  uart.Write(1ULL, 1, 0x00ULL);
  EXPECT_EQ(uart.Read(0ULL, 1), 0x03ULL);
  EXPECT_EQ(uart.Read(1ULL, 1), 0x00ULL);
  uart.Write(3ULL, 1, 0x03ULL);  // 8N1, DLAB = 0.

  // Scratchpad R/W.
  uart.Write(7ULL, 1, 0xA5ULL);
  EXPECT_EQ(uart.Read(7ULL, 1), 0xA5ULL);

  // Enable FIFO + RX/TX interrupts (mirrors `xv6` `uartinit()`).
  uart.Write(2ULL, 1, 0x07ULL);
  uart.Write(1ULL, 1, 0x03ULL);
  EXPECT_TRUE(plic.SeipPending());

  // Reading IIR reports THRE (0xC2 with FIFO enabled) and clears `thre_ip_`.
  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 10ULL);
  EXPECT_EQ(uart.Read(2ULL, 1), 0xC2ULL);
  EXPECT_EQ(uart.Read(2ULL, 1), 0xC1ULL);
  plic.Write(kPlicSClaim, 4, 10ULL);
  EXPECT_FALSE(plic.SeipPending());

  // Writing THR invokes TX callback and raises TX-empty interrupt.
  uart.Write(0ULL, 1, 'H');
  ASSERT_EQ(tx_bytes.size(), 1U);
  EXPECT_EQ(tx_bytes[0], static_cast<uint8_t>('H'));
  EXPECT_TRUE(plic.SeipPending());

  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 10ULL);
  EXPECT_EQ(uart.Read(2ULL, 1), 0xC2ULL);
  plic.Write(kPlicSClaim, 4, 10ULL);
  EXPECT_FALSE(plic.SeipPending());

  // `push_rx_byte` sets LSR.DR, raises IRQ 10, and reading RBR returns the byte.
  uart.PushRxByte('x');
  uart.PushRxByte('y');
  EXPECT_EQ(uart.Read(5ULL, 1) & 0x01ULL, 0x01ULL);
  EXPECT_TRUE(plic.SeipPending());
  EXPECT_EQ(uart.Read(2ULL, 1), 0xC4ULL);  // RX Data Available (0x04) | FIFO (0xC0).

  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 10ULL);
  EXPECT_EQ(uart.Read(0ULL, 1), static_cast<uint64_t>('x'));
  EXPECT_EQ(uart.Read(5ULL, 1) & 0x01ULL, 0x01ULL);

  // Complete while `'y'` is still in RX FIFO -> level-triggered re-assertion.
  plic.Write(kPlicSClaim, 4, 10ULL);
  EXPECT_TRUE(plic.SeipPending());

  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 10ULL);
  EXPECT_EQ(uart.Read(0ULL, 1), static_cast<uint64_t>('y'));
  EXPECT_EQ(uart.Read(5ULL, 1) & 0x01ULL, 0x00ULL);
  EXPECT_EQ(uart.Read(2ULL, 1), 0xC1ULL);
  plic.Write(kPlicSClaim, 4, 10ULL);
  EXPECT_FALSE(plic.SeipPending());
}

TEST(DevicesTest, VirtioBlkMmioV2HandshakeSectorRoundTripAndCodePageHook) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  constexpr size_t kDramSize = 128ULL * 1024ULL;
  AddressSpace bus(kDramBase, kDramSize);

  Plic plic;
  plic.Write(1ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 1);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  std::vector<uint64_t> invalidated_code_pages;
  VirtioBlkTestRig rig(bus, plic, 1U,
                       [&](uint64_t page_paddr) { invalidated_code_pages.push_back(page_paddr); });
  rig.backend->AttachMemoryImage(std::vector<uint8_t>(64ULL * 1024ULL, 0U));
  VirtioMmioDevice& blk = rig.dev;

  // Verify VirtIO-MMIO v2 identity and disk capacity registers.
  EXPECT_EQ(blk.Read(kVirtioMagicValue, 4), 0x74726976ULL);
  EXPECT_EQ(blk.Read(kVirtioVersion, 4), 2ULL);
  EXPECT_EQ(blk.Read(kVirtioDeviceId, 4), 2ULL);
  EXPECT_EQ(blk.Read(kVirtioVendorId, 4), 0x554D4551ULL);
  EXPECT_EQ(blk.Read(kVirtioConfigGen, 4), 0ULL);
  EXPECT_EQ(blk.Read(kVirtioConfigCapacity, 8), (64ULL * 1024ULL) / 512ULL);

  constexpr uint32_t kQueueNum = 8U;
  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqPaddr = kDramBase + 0x3000ULL;
  constexpr uint64_t kWriteBufPaddr = kDramBase + 0x4000ULL;
  constexpr uint64_t kReadBufPaddr = kDramBase + 0x5000ULL;
  constexpr uint64_t kStatusPaddr = kDramBase + 0x6000ULL;

  SetupVirtioV2Queue(blk, kQueueNum, kDescPaddr, kAvailPaddr, kUsedPaddr);

  // Prepare 1024-byte deterministic payload for sector 5 write.
  std::array<uint8_t, 1024> expected{};
  for (size_t i = 0; i < expected.size(); ++i) {
    expected[i] = static_cast<uint8_t>((i * 37U + 13U) & 0xFFU);
  }
  uint8_t* write_ptr = bus.DramHostPtr(kWriteBufPaddr, expected.size());
  ASSERT_NE(write_ptr, nullptr);
  std::memcpy(write_ptr, expected.data(), expected.size());

  // Submit 3-descriptor write request (VIRTIO_BLK_T_OUT = 1) at sector 5.
  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTOut, 5ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kWriteBufPaddr, 1024U, kVirtqDescFlagNext, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);

  WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);  // avail.ring[0] = head 0.
  WriteDramU16(bus, kAvailPaddr + 2ULL, 1U);  // avail.idx = 1.
  blk.Write(kVirtioQueueNotify, 4, 0U);

  EXPECT_EQ(blk.Read(kVirtioInterruptStatus, 4), 1ULL);
  EXPECT_TRUE(plic.SeipPending());
  EXPECT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), 1U);
  EXPECT_EQ(ReadDramU32(bus, kUsedPaddr + 4ULL), 0U);
  EXPECT_EQ(ReadDramU32(bus, kUsedPaddr + 8ULL), 1U);
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);
  EXPECT_TRUE(invalidated_code_pages.empty());

  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 1ULL);
  blk.Write(kVirtioInterruptAck, 4, 1ULL);
  EXPECT_EQ(blk.Read(kVirtioInterruptStatus, 4), 0ULL);
  plic.Write(kPlicSClaim, 4, 1ULL);
  EXPECT_FALSE(plic.SeipPending());

  // Mark destination buffer page as a compiled JIT code page before DMA read-in.
  bus.MarkCodePage(kReadBufPaddr);

  // Submit 3-descriptor read request (VIRTIO_BLK_T_IN = 0) at sector 5.
  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTIn, 5ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kReadBufPaddr, 1024U,
                 kVirtqDescFlagNext | kVirtqDescFlagWrite, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);

  WriteDramU16(bus, kAvailPaddr + 6ULL, 0U);  // avail.ring[1] = head 0.
  WriteDramU16(bus, kAvailPaddr + 2ULL, 2U);  // avail.idx = 2.
  blk.Write(kVirtioQueueNotify, 4, 0U);

  EXPECT_EQ(blk.Read(kVirtioInterruptStatus, 4), 1ULL);
  EXPECT_TRUE(plic.SeipPending());
  EXPECT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), 2U);
  EXPECT_EQ(ReadDramU32(bus, kUsedPaddr + 12ULL), 0U);
  EXPECT_EQ(ReadDramU32(bus, kUsedPaddr + 16ULL), 1025U);
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);

  const uint8_t* read_ptr = bus.DramHostPtr(kReadBufPaddr, expected.size());
  ASSERT_NE(read_ptr, nullptr);
  EXPECT_EQ(std::memcmp(read_ptr, expected.data(), expected.size()), 0);
  ASSERT_EQ(invalidated_code_pages.size(), 1U);
  EXPECT_EQ(invalidated_code_pages[0], kReadBufPaddr & ~kPageMask);

  // ACK + COMPLETE clears PLIC IRQ 1.
  EXPECT_EQ(plic.Read(kPlicSClaim, 4), 1ULL);
  blk.Write(kVirtioInterruptAck, 4, 1ULL);
  EXPECT_EQ(blk.Read(kVirtioInterruptStatus, 4), 0ULL);
  plic.Write(kPlicSClaim, 4, 1ULL);
  EXPECT_FALSE(plic.SeipPending());

  // Flush, out-of-range IOERR, unsupported op, and Status=0 device reset.
  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTFlush, 0ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 8ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 3U);
  blk.Write(kVirtioQueueNotify, 4, 0U);
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);

  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTIn, 128ULL);  // Beyond 128-sector disk.
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kReadBufPaddr + kPageSize, 512U,
                 kVirtqDescFlagNext | kVirtqDescFlagWrite, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 10ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 4U);
  blk.Write(kVirtioQueueNotify, 4, 0U);
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSIoErr);

  WriteVirtioBlkReq(bus, kReqPaddr, 99U, 0ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 12ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 5U);
  blk.Write(kVirtioQueueNotify, 4, 0U);
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSUnsupp);

  // Writing Status = 0 resets device state and clears PLIC IRQ line.
  blk.Write(kVirtioStatus, 4, 0U);
  EXPECT_EQ(blk.Read(kVirtioStatus, 4), 0ULL);
  EXPECT_EQ(blk.Read(kVirtioInterruptStatus, 4), 0ULL);
  EXPECT_FALSE(plic.SeipPending());
}

TEST(DevicesTest, VirtioBlkFileBackedImagePersistence) {
  namespace fs = std::filesystem;
  const fs::path temp_path = fs::temp_directory_path() / "prism_rv_test_virtio_blk_disk.img";
  std::error_code ec;
  fs::remove(temp_path, ec);

  {
    std::ofstream create_file(temp_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(create_file.is_open());
    std::vector<uint8_t> zeros(8192U, 0U);
    create_file.write(reinterpret_cast<const char*>(zeros.data()),
                      static_cast<std::streamsize>(zeros.size()));
    ASSERT_TRUE(create_file.good());
  }

  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 64ULL * 1024ULL);
  Plic plic;

  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqPaddr = kDramBase + 0x3000ULL;
  constexpr uint64_t kBufPaddr = kDramBase + 0x4000ULL;
  constexpr uint64_t kStatusPaddr = kDramBase + 0x5000ULL;

  // Phase 1: write 512 bytes to sector 3 on file-backed disk.
  {
    VirtioBlkTestRig rig(bus, plic);
    EXPECT_FALSE(rig.backend->AttachImage(
        (fs::temp_directory_path() / "nonexistent_prism_img.bin").string()));
    ASSERT_TRUE(rig.backend->AttachImage(temp_path.string()));
    VirtioMmioDevice& blk = rig.dev;
    EXPECT_EQ(blk.Read(kVirtioConfigCapacity, 8), 16ULL);

    SetupVirtioV2Queue(blk, 8U, kDescPaddr, kAvailPaddr, kUsedPaddr);
    uint8_t* buf = bus.DramHostPtr(kBufPaddr, 512U);
    ASSERT_NE(buf, nullptr);
    for (size_t i = 0; i < 512U; ++i) {
      buf[i] = static_cast<uint8_t>(0xE0U ^ (i & 0xFFU));
    }

    WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTOut, 3ULL);
    ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
    WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
    WriteVirtqDesc(bus, kDescPaddr, 1U, kBufPaddr, 512U, kVirtqDescFlagNext, 2U);
    WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);
    WriteDramU16(bus, kAvailPaddr + 2ULL, 1U);
    blk.Write(kVirtioQueueNotify, 4, 0U);
    EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);
  }

  // Phase 2: re-open the same file in a fresh VirtioBlkBackend and verify persisted bytes.
  {
    AddressSpace bus2(kDramBase, 64ULL * 1024ULL);
    Plic plic2;
    VirtioBlkTestRig rig2(bus2, plic2);
    ASSERT_TRUE(rig2.backend->AttachImage(temp_path.string()));
    VirtioMmioDevice& blk2 = rig2.dev;

    SetupVirtioV2Queue(blk2, 8U, kDescPaddr, kAvailPaddr, kUsedPaddr);
    WriteVirtioBlkReq(bus2, kReqPaddr, kVirtioBlkTIn, 3ULL);
    ASSERT_TRUE(bus2.WritePhys(kStatusPaddr, 1, 0xFFULL));
    WriteVirtqDesc(bus2, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
    WriteVirtqDesc(bus2, kDescPaddr, 1U, kBufPaddr, 512U, kVirtqDescFlagNext | kVirtqDescFlagWrite,
                   2U);
    WriteVirtqDesc(bus2, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus2, kAvailPaddr + 4ULL, 0U);
    WriteDramU16(bus2, kAvailPaddr + 2ULL, 1U);
    blk2.Write(kVirtioQueueNotify, 4, 0U);
    EXPECT_EQ(ReadDramU8(bus2, kStatusPaddr), kVirtioBlkSOk);

    const uint8_t* buf2 = bus2.DramHostPtr(kBufPaddr, 512U);
    ASSERT_NE(buf2, nullptr);
    for (size_t i = 0; i < 512U; ++i) {
      EXPECT_EQ(buf2[i], static_cast<uint8_t>(0xE0U ^ (i & 0xFFU)));
    }
  }

  fs::remove(temp_path, ec);
}

TEST(DevicesTest, CrossPageDmaCodePageInvalidationAndAddressSpaceMmioDispatch) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 64ULL * 1024ULL);
  Clint clint;
  Plic plic;
  Uart16550 uart(plic, Uart16550::kDefaultIrq);

  std::vector<uint64_t> invalidated_pages;
  VirtioBlkTestRig rig(bus, plic, prism::virt_map::kVirtioBlkIrq,
                       [&](uint64_t page) { invalidated_pages.push_back(page); });
  rig.backend->AttachMemoryImage(std::vector<uint8_t>(16ULL * 1024ULL, 0U));
  VirtioMmioDevice& blk = rig.dev;

  ASSERT_TRUE(bus.RegisterMmio(Clint::kBaseAddr, Clint::kSize, &clint).IsOk());
  ASSERT_TRUE(bus.RegisterMmio(Plic::kBaseAddr, Plic::kSize, &plic).IsOk());
  ASSERT_TRUE(bus.RegisterMmio(Uart16550::kBaseAddr, Uart16550::kSize, &uart).IsOk());
  ASSERT_TRUE(
      bus.RegisterMmio(prism::virt_map::kVirtioBlkBase, VirtioMmioDevice::kSize, &blk).IsOk());

  // Verify bus MMIO dispatch across all 4 QEMU `virt` devices.
  uint64_t val = 0;
  ASSERT_TRUE(bus.WritePhys(Clint::kBaseAddr + Clint::kMtimecmpOffset, 8, 50ULL));
  ASSERT_TRUE(bus.ReadPhys(Clint::kBaseAddr + Clint::kMtimecmpOffset, 8, val));
  EXPECT_EQ(val, 50ULL);

  ASSERT_TRUE(bus.WritePhys(Plic::kBaseAddr + 4ULL, 4, 2ULL));
  ASSERT_TRUE(bus.ReadPhys(Plic::kBaseAddr + 4ULL, 4, val));
  EXPECT_EQ(val, 2ULL);

  std::string uart_out;
  uart.SetTxCallback([&](uint8_t byte) { uart_out.push_back(static_cast<char>(byte)); });
  ASSERT_TRUE(bus.WritePhys(Uart16550::kBaseAddr + Uart16550::kRegRbrThrDll, 1, 'O'));
  ASSERT_TRUE(bus.WritePhys(Uart16550::kBaseAddr + Uart16550::kRegRbrThrDll, 1, 'K'));
  EXPECT_EQ(uart_out, "OK");

  ASSERT_TRUE(
      bus.ReadPhys(prism::virt_map::kVirtioBlkBase + VirtioMmioDevice::kRegMagicValue, 4, val));
  EXPECT_EQ(val, VirtioMmioDevice::kMagicValue);

  // Scatter-gather write (2 x 512 B) + cross-page DMA read spanning `[0x80005E00, 0x80006200)`.
  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqPaddr = kDramBase + 0x3000ULL;
  constexpr uint64_t kSgPart1Paddr = kDramBase + 0x4000ULL;
  constexpr uint64_t kSgPart2Paddr = kDramBase + 0x4800ULL;
  constexpr uint64_t kCrossPageReadPaddr = kDramBase + 0x5E00ULL;
  constexpr uint64_t kStatusPaddr = kDramBase + 0x7000ULL;

  SetupVirtioV2Queue(blk, 8U, kDescPaddr, kAvailPaddr, kUsedPaddr);

  uint8_t* part1 = bus.DramHostPtr(kSgPart1Paddr, 512U);
  uint8_t* part2 = bus.DramHostPtr(kSgPart2Paddr, 512U);
  ASSERT_NE(part1, nullptr);
  ASSERT_NE(part2, nullptr);
  for (size_t i = 0; i < 512U; ++i) {
    part1[i] = static_cast<uint8_t>((i + 0x11U) & 0xFFU);
    part2[i] = static_cast<uint8_t>((i + 0x77U) & 0xFFU);
  }

  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTOut, 2ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kSgPart1Paddr, 512U, kVirtqDescFlagNext, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kSgPart2Paddr, 512U, kVirtqDescFlagNext, 3U);
  WriteVirtqDesc(bus, kDescPaddr, 3U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 1U);
  ASSERT_TRUE(
      bus.WritePhys(prism::virt_map::kVirtioBlkBase + VirtioMmioDevice::kRegQueueNotify, 4, 0ULL));
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);

  // Mark only the second page (`0x8000_6000`) as a code page; first page (`0x8000_5000`) is data.
  bus.MarkCodePage(kDramBase + 0x6000ULL);
  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTIn, 2ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kCrossPageReadPaddr, 1024U,
                 kVirtqDescFlagNext | kVirtqDescFlagWrite, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 6ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 2U);
  ASSERT_TRUE(
      bus.WritePhys(prism::virt_map::kVirtioBlkBase + VirtioMmioDevice::kRegQueueNotify, 4, 0ULL));
  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);

  const uint8_t* read_back = bus.DramHostPtr(kCrossPageReadPaddr, 1024U);
  ASSERT_NE(read_back, nullptr);
  EXPECT_EQ(std::memcmp(read_back, part1, 512U), 0);
  EXPECT_EQ(std::memcmp(read_back + 512U, part2, 512U), 0);
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], kDramBase + 0x6000ULL);
}

TEST(DevicesTest, SifiveTestPoweroffPassFailResetAndRead) {
  std::vector<int> exit_codes;
  prism::SifiveTest finisher([&](int code) { exit_codes.push_back(code); });

  // Reads always return 0 (QEMU `sifive_test` behavior).
  EXPECT_EQ(finisher.Read(0, 4), 0ULL);
  EXPECT_EQ(finisher.Read(8, 4), 0ULL);

  // Non-zero offset writes are ignored.
  finisher.Write(4, 4, prism::SifiveTest::kFinisherPass);
  EXPECT_TRUE(exit_codes.empty());

  // PASS (`0x5555`) -> exit code 0.
  finisher.Write(0, 4, prism::SifiveTest::kFinisherPass);
  ASSERT_EQ(exit_codes.size(), 1U);
  EXPECT_EQ(exit_codes[0], 0);

  // FAIL (`(7 << 16) | 0x3333`) -> exit code 7.
  finisher.Write(0, 4, (7ULL << 16) | prism::SifiveTest::kFinisherFail);
  ASSERT_EQ(exit_codes.size(), 2U);
  EXPECT_EQ(exit_codes[1], 7);

  // FAIL with upper 16 bits zero (`0x3333`) -> non-zero exit code 1.
  finisher.Write(0, 4, prism::SifiveTest::kFinisherFail);
  ASSERT_EQ(exit_codes.size(), 3U);
  EXPECT_EQ(exit_codes[2], 1);

  // RESET (`0x7777`) -> exit code 0.
  finisher.Write(0, 4, prism::SifiveTest::kFinisherReset);
  ASSERT_EQ(exit_codes.size(), 4U);
  EXPECT_EQ(exit_codes[3], 0);
}

TEST(DevicesTest, MultiHartClintMsipMtimecmpAdvanceToAndIpiWake) {
  std::vector<uint32_t> woken_harts;
  Clint clint(/*num_harts=*/4U, [&](uint32_t hart_id) { woken_harts.push_back(hart_id); });

  // Each hart starts with `msip == 0` and `mtimecmp == UINT64_MAX`.
  for (uint32_t h = 0U; h < 4U; ++h) {
    EXPECT_FALSE(clint.MsipPending(h));
    EXPECT_FALSE(clint.MtipPending(h));
  }

  // Write `msip[2] = 1` at `kMsipOffset + 2 * 4` -> wakes hart 2 only.
  clint.Write(Clint::kMsipOffset + 8ULL, 4, 1ULL);
  EXPECT_FALSE(clint.MsipPending(0U));
  EXPECT_FALSE(clint.MsipPending(1U));
  EXPECT_TRUE(clint.MsipPending(2U));
  EXPECT_FALSE(clint.MsipPending(3U));
  ASSERT_EQ(woken_harts.size(), 1U);
  EXPECT_EQ(woken_harts[0], 2U);

  // Clearing `msip[2] = 0` must not fire a spurious IPI wake.
  clint.Write(Clint::kMsipOffset + 8ULL, 4, 0ULL);
  EXPECT_FALSE(clint.MsipPending(2U));
  EXPECT_EQ(woken_harts.size(), 1U);

  // Independent `mtimecmp[h]` registers at `0x4000 + 8 * h` and monotonic `AdvanceTo`.
  clint.Write(Clint::kMtimecmpOffset + 0ULL, 8, 100ULL);
  clint.Write(Clint::kMtimecmpOffset + 8ULL, 8, 50ULL);
  clint.Write(Clint::kMtimecmpOffset + 24ULL, 8, 200ULL);

  clint.AdvanceTo(60ULL);
  EXPECT_EQ(clint.Mtime(), 60ULL);
  EXPECT_FALSE(clint.MtipPending(0U));
  EXPECT_TRUE(clint.MtipPending(1U));
  EXPECT_FALSE(clint.MtipPending(3U));

  // `AdvanceTo` with a smaller timestamp must NEVER move `mtime` backwards.
  clint.AdvanceTo(10ULL);
  EXPECT_EQ(clint.Mtime(), 60ULL);

  clint.AdvanceTo(100ULL);
  EXPECT_TRUE(clint.MtipPending(0U));
  EXPECT_TRUE(clint.MtipPending(1U));
  EXPECT_FALSE(clint.MtipPending(3U));
}

TEST(DevicesTest, MultiHartPlicContextsClaimCompleteAndWakeCallback) {
  uint32_t wake_count = 0U;
  Plic plic(/*num_harts=*/4U, [&]() { ++wake_count; });

  // Configure IRQ 10 priority = 1; enable ONLY on Hart 2 S-mode context (`2*2 + 1 = 5`).
  constexpr uint32_t kHart2SCtx = 5U;
  plic.Write(10ULL * 4ULL, 4, 1ULL);
  plic.Write(Plic::kEnableBase + kHart2SCtx * Plic::kEnableStride, 4, 1ULL << 10);
  plic.Write(Plic::kContextBase + kHart2SCtx * Plic::kContextStride, 4, 0ULL);

  plic.SetIrq(10U, true);
  EXPECT_FALSE(plic.SeipPending(0U));
  EXPECT_FALSE(plic.SeipPending(1U));
  EXPECT_TRUE(plic.SeipPending(2U));
  EXPECT_FALSE(plic.MeipPending(2U));
  EXPECT_FALSE(plic.SeipPending(3U));
  EXPECT_GE(wake_count, 1U);

  // Hart 0 claiming returns 0; Hart 2 S-mode claiming returns IRQ 10.
  EXPECT_EQ(plic.Read(Plic::kContextBase + 1ULL * Plic::kContextStride + 4ULL, 4), 0ULL);
  EXPECT_EQ(plic.Read(Plic::kContextBase + kHart2SCtx * Plic::kContextStride + 4ULL, 4), 10ULL);
  EXPECT_FALSE(plic.SeipPending(2U));

  // Complete on Hart 2 S-mode while line is lowered clears cleanly.
  plic.SetIrq(10U, false);
  plic.Write(Plic::kContextBase + kHart2SCtx * Plic::kContextStride + 4ULL, 4, 10ULL);
  EXPECT_FALSE(plic.SeipPending(2U));
}

TEST(DevicesTest, Uart16550LoopbackModeAndMsrReflection) {
  Plic plic;
  Uart16550 uart(plic, Uart16550::kDefaultIrq);

  std::string host_tx;
  uart.SetTxCallback([&](uint8_t byte) { host_tx.push_back(static_cast<char>(byte)); });

  // Enable NS16550A loopback (`MCR_LOOP = 0x10`) with RTS|OUT1|OUT2 (`0x1E`), matching
  // Linux `serial8250` autoconfig probe: `MSR[7:4]` must reflect `DCD|RI|DSR|CTS`.
  uart.Write(Uart16550::kRegMcr, 1, 0x1EULL);
  EXPECT_EQ(uart.Read(Uart16550::kRegMsr, 1) & 0xF0ULL, 0xD0ULL);  // DCD|RI|CTS (DTR=0)
  uart.Write(Uart16550::kRegMcr, 1, 0x1FULL);
  EXPECT_EQ(uart.Read(Uart16550::kRegMsr, 1) & 0xF0ULL, 0xF0ULL);  // DCD|RI|DSR|CTS
  uart.Write(Uart16550::kRegMcr, 1, 0x10ULL);
  EXPECT_EQ(uart.Read(Uart16550::kRegMsr, 1) & 0xF0ULL, 0x00ULL);

  // Under `MCR_LOOP`, writing `THR` loops into `RBR` without invoking host `tx_callback_`.
  uart.Write(Uart16550::kRegRbrThrDll, 1, 'L');
  EXPECT_TRUE(host_tx.empty());
  EXPECT_EQ(uart.Read(Uart16550::kRegLsr, 1) & Uart16550::kLsrDataReady, Uart16550::kLsrDataReady);
  EXPECT_EQ(uart.Read(Uart16550::kRegRbrThrDll, 1), static_cast<uint64_t>('L'));

  // Disabling `MCR_LOOP` restores normal host TX delivery.
  uart.Write(Uart16550::kRegMcr, 1, 0x00ULL);
  uart.Write(Uart16550::kRegRbrThrDll, 1, 'N');
  EXPECT_EQ(host_tx, "N");
}

TEST(DevicesTest, VirtioBlkUnattachedDeviceIdZeroAndFlushFeatureBit) {
  AddressSpace bus(0x8000'0000ULL, 64ULL * 1024ULL);
  Plic plic;
  VirtioBlkTestRig rig(bus, plic);
  VirtioMmioDevice& blk = rig.dev;

  // Unattached VirtIO-MMIO slot must advertise `DeviceID == 0` per VirtIO 1.2 §4.2.2.
  EXPECT_FALSE(rig.backend->HasImage());
  EXPECT_EQ(blk.Read(VirtioMmioDevice::kRegDeviceId, 4), 0ULL);

  // Attaching an image restores `DeviceID == 2` and advertises `VIRTIO_BLK_F_FLUSH` (bit 9)
  // plus transport-level `VIRTIO_F_INDIRECT_DESC` (bit 28) and `VIRTIO_F_VERSION_1` (bit 32).
  rig.backend->AttachMemoryImage(std::vector<uint8_t>(4096U, 0U));
  EXPECT_TRUE(rig.backend->HasImage());
  EXPECT_EQ(blk.Read(VirtioMmioDevice::kRegDeviceId, 4), VirtioBlkBackend::kDeviceIdBlk);

  blk.Write(VirtioMmioDevice::kRegDeviceFeaturesSel, 4, 0U);
  const uint64_t feat0 = blk.Read(VirtioMmioDevice::kRegDeviceFeatures, 4);
  EXPECT_EQ(feat0 & (1ULL << 9), 1ULL << 9);    // VIRTIO_BLK_F_FLUSH
  EXPECT_EQ(feat0 & (1ULL << 28), 1ULL << 28);  // VIRTIO_F_INDIRECT_DESC
  blk.Write(VirtioMmioDevice::kRegDeviceFeaturesSel, 4, 1U);
  EXPECT_EQ(blk.Read(VirtioMmioDevice::kRegDeviceFeatures, 4) & 1ULL, 1ULL);  // VIRTIO_F_VERSION_1
}

TEST(DevicesTest, ClintWallClockModeTracksMonotonicTimebaseAndIgnoresManualAdvance) {
  Clint clint(/*num_harts=*/2U);
  clint.EnableWallClock(10'000'000ULL);
  EXPECT_TRUE(clint.WallClockEnabled());
  EXPECT_EQ(clint.WallClockHz(), 10'000'000ULL);

  const uint64_t t0 = clint.Mtime();
  // Manual `AdvanceTicks` and `AdvanceTo` must be no-ops in wall-clock mode.
  clint.AdvanceTicks(1'000'000'000ULL);
  clint.AdvanceTo(t0 + 500'000'000ULL);
  const uint64_t t1 = clint.Mtime();
  EXPECT_LT(t1 - t0, 50'000'000ULL);

  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  const uint64_t t2 = clint.Mtime();
  EXPECT_GT(t2, t1);
  // MMIO read of `mtime` (`+0xBFF8`) must match live wall-clock ticks.
  EXPECT_GE(clint.Read(Clint::kMtimeOffset, 8), t2);
}

TEST(DevicesTest, ClintConcurrentResetAndWallClockMtimeIsRaceFree) {
  Clint clint(/*num_harts=*/2U);
  clint.EnableWallClock(10'000'000ULL);

  std::promise<void> reader_started;
  auto reader_started_fut = reader_started.get_future();
  std::atomic<bool> stop_reader{false};

  std::thread reader([&]() {
    bool signaled = false;
    while (!stop_reader.load(std::memory_order_acquire)) {
      const uint64_t now = clint.Mtime();
      EXPECT_LT(now, 100'000'000'000ULL);
      EXPECT_FALSE(clint.MtipPending(0U));
      if (!signaled) {
        reader_started.set_value();
        signaled = true;
      }
    }
  });

  ASSERT_EQ(reader_started_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  for (int i = 0; i < 2000; ++i) {
    clint.Reset();
  }
  stop_reader.store(true, std::memory_order_release);
  reader.join();

  EXPECT_TRUE(clint.WallClockEnabled());
  EXPECT_EQ(clint.WallClockHz(), 10'000'000ULL);
  EXPECT_LT(clint.Mtime(), 100'000'000'000ULL);
}

TEST(DevicesTest, Uart16550PeekDoesNotPopRxFifoOrClearThre) {
  Plic plic;
  Uart16550 uart(plic, Uart16550::kDefaultIrq);

  // Configure PLIC for UART IRQ 10 on S-mode context 1 so we can observe live IRQ state.
  plic.Write(static_cast<uint64_t>(Uart16550::kDefaultIrq) * 4ULL, 4, 1ULL);
  plic.Write(Plic::kEnableBase + 1ULL * Plic::kEnableStride, 4, 1ULL << Uart16550::kDefaultIrq);
  plic.Write(Plic::kContextBase + 1ULL * Plic::kContextStride, 4, 0ULL);

  // 1. Peeking `RBR` must return the head byte without popping `rx_fifo_` or dropping RX IRQ.
  uart.Write(Uart16550::kRegIerDlm, 1, Uart16550::kIerRxEnable);
  uart.PushRxByte('A');
  EXPECT_TRUE(plic.SeipPending(0U));

  EXPECT_EQ(uart.Peek(Uart16550::kRegRbrThrDll, 1), static_cast<uint64_t>('A'));
  EXPECT_EQ(uart.Peek(Uart16550::kRegRbrThrDll, 1), static_cast<uint64_t>('A'));
  EXPECT_EQ(uart.Peek(Uart16550::kRegLsr, 1) & Uart16550::kLsrDataReady, Uart16550::kLsrDataReady);
  EXPECT_TRUE(plic.SeipPending(0U));

  // A real `Read` still receives `'A'` and drains the RX FIFO.
  EXPECT_EQ(uart.Read(Uart16550::kRegRbrThrDll, 1), static_cast<uint64_t>('A'));
  EXPECT_EQ(uart.Read(Uart16550::kRegLsr, 1) & Uart16550::kLsrDataReady, 0ULL);
  EXPECT_FALSE(plic.SeipPending(0U));

  // 2. Peeking `IIR` when `THRE` is pending must report `0x02` without clearing `thre_ip_`.
  uart.Write(Uart16550::kRegIerDlm, 1, Uart16550::kIerTxEnable);
  EXPECT_TRUE(plic.SeipPending(0U));

  EXPECT_EQ(uart.Peek(Uart16550::kRegIirFcr, 1) & 0x0FULL, 0x02ULL);
  EXPECT_EQ(uart.Peek(Uart16550::kRegIirFcr, 1) & 0x0FULL, 0x02ULL);
  EXPECT_TRUE(plic.SeipPending(0U));

  // A real `Read` of `IIR` clears `thre_ip_` and deasserts the PLIC IRQ line.
  EXPECT_EQ(uart.Read(Uart16550::kRegIirFcr, 1) & 0x0FULL, 0x02ULL);
  EXPECT_EQ(uart.Read(Uart16550::kRegIirFcr, 1) & 0x0FULL, 0x01ULL);
  EXPECT_FALSE(plic.SeipPending(0U));
}

TEST(DevicesTest, PlicPeekClaimDoesNotMutatePendingOrClaimed) {
  Plic plic(/*num_harts=*/1U);
  constexpr uint32_t kIrq = 10U;
  constexpr uint64_t kClaimOffset = Plic::kContextBase + 1ULL * Plic::kContextStride + 4ULL;

  plic.Write(static_cast<uint64_t>(kIrq) * 4ULL, 4, 2ULL);
  plic.Write(Plic::kEnableBase + 1ULL * Plic::kEnableStride, 4, 1ULL << kIrq);
  plic.Write(Plic::kContextBase + 1ULL * Plic::kContextStride, 4, 0ULL);
  plic.SetIrq(kIrq, true);
  EXPECT_TRUE(plic.SeipPending(0U));

  // Repeated `Peek` calls on the claim register must return `kIrq` without claiming it.
  EXPECT_EQ(plic.Peek(kClaimOffset, 4), static_cast<uint64_t>(kIrq));
  EXPECT_EQ(plic.Peek(kClaimOffset, 4), static_cast<uint64_t>(kIrq));
  EXPECT_TRUE(plic.SeipPending(0U));

  // A subsequent real `Read` still claims `kIrq` and lowers `SEIP`.
  EXPECT_EQ(plic.Read(kClaimOffset, 4), static_cast<uint64_t>(kIrq));
  EXPECT_FALSE(plic.SeipPending(0U));
}

TEST(DevicesTest, VirtioBlkUnalignedRingAddressesFallbackCleanly) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 64ULL * 1024ULL);
  Plic plic;
  VirtioBlkTestRig rig(bus, plic);
  VirtioMmioDevice& blk = rig.dev;

  std::vector<uint8_t> image(4096U, 0U);
  image[0] = 0x5AU;
  image[511] = 0xA5U;
  rig.backend->AttachMemoryImage(std::move(image));

  // Place `avail` and `used` rings at odd physical addresses to exercise the
  // non-`atomic_ref` unaligned fallback path without alignment UB.
  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1001ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2001ULL;
  constexpr uint64_t kReqPaddr = kDramBase + 0x3000ULL;
  constexpr uint64_t kDataPaddr = kDramBase + 0x4000ULL;
  constexpr uint64_t kStatusPaddr = kDramBase + 0x5000ULL;

  SetupVirtioV2Queue(blk, 4U, kDescPaddr, kAvailPaddr, kUsedPaddr);
  WriteVirtioBlkReq(bus, kReqPaddr, kVirtioBlkTIn, 0ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kDataPaddr, 512U, kVirtqDescFlagNext | kVirtqDescFlagWrite,
                 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);

  WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 1U);
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSOk);
  EXPECT_EQ(ReadDramU8(bus, kDataPaddr + 0ULL), 0x5AU);
  EXPECT_EQ(ReadDramU8(bus, kDataPaddr + 511ULL), 0xA5U);

  uint64_t used_idx = 0;
  ASSERT_TRUE(bus.ReadPhys(kUsedPaddr + 2ULL, 2, used_idx));
  EXPECT_EQ(used_idx, 1ULL);
}

TEST(DevicesTest, PlicMatchesVirtMapGeometryAndEnforcesNumSources) {
  // Default PLIC geometry must match the unified QEMU `virt` platform map.
  Plic default_plic(/*num_harts=*/1U);
  EXPECT_EQ(Plic::kBaseAddr, prism::virt_map::kPlicBase);
  EXPECT_EQ(Plic::kSize, prism::virt_map::kPlicSize);
  EXPECT_EQ(default_plic.NumSources(), prism::virt_map::kPlicNumSources);

  // Source at `num_sources` (`95`) is valid; source `96` (`> num_sources`) is ignored.
  default_plic.Write(95ULL * 4ULL, 4, 3ULL);
  default_plic.Write(96ULL * 4ULL, 4, 7ULL);
  EXPECT_EQ(default_plic.Read(95ULL * 4ULL, 4), 3ULL);
  EXPECT_EQ(default_plic.Read(96ULL * 4ULL, 4), 0ULL);

  // Enable word 2 (`IRQs 64..95`) accepts bit 31 (`IRQ 95`), while word 3 (`96..127`) is 0.
  default_plic.Write(kPlicMEnableBase + 2ULL * 4ULL, 4, 1ULL << 31);
  default_plic.Write(kPlicMEnableBase + 3ULL * 4ULL, 4, 0xFFFF'FFFFULL);
  EXPECT_EQ(default_plic.Read(kPlicMEnableBase + 2ULL * 4ULL, 4), 1ULL << 31);
  EXPECT_EQ(default_plic.Read(kPlicMEnableBase + 3ULL * 4ULL, 4), 0ULL);

  default_plic.SetIrq(96U, true);
  EXPECT_FALSE(default_plic.MeipPending());
  default_plic.SetIrq(95U, true);
  EXPECT_TRUE(default_plic.MeipPending());
  EXPECT_EQ(default_plic.Read(kPlicMClaim, 4), 95ULL);

  // Custom non-32-aligned `num_sources` (`34`) masks off bits above IRQ 34 in word 1.
  Plic small_plic(/*num_harts=*/1U, {}, /*num_sources=*/34U);
  EXPECT_EQ(small_plic.NumSources(), 34U);
  small_plic.Write(kPlicMEnableBase + 4ULL, 4, 0xFFFF'FFFFULL);
  EXPECT_EQ(small_plic.Read(kPlicMEnableBase + 4ULL, 4), 0x7ULL);  // Bits 0..2 = IRQs 32..34.
}

TEST(DevicesTest, PlatformPeripheralsResetClearsGuestStateAndIrqs) {
  // 1. CLINT reset clears MSIP/mtime and restores mtimecmp to UINT64_MAX while
  //    preserving wall-clock mode configuration.
  Clint clint(/*num_harts=*/2U);
  clint.Write(Clint::kMsipOffset, 4, 1ULL);
  clint.Write(Clint::kMsipOffset + 4ULL, 4, 1ULL);
  clint.Write(Clint::kMtimecmpOffset, 8, 50ULL);
  clint.AdvanceTicks(100ULL);
  EXPECT_TRUE(clint.MsipPending(0U));
  EXPECT_TRUE(clint.MsipPending(1U));
  EXPECT_TRUE(clint.MtipPending(0U));

  prism::Device& clint_dev = clint;
  clint_dev.Reset();
  EXPECT_FALSE(clint.MsipPending(0U));
  EXPECT_FALSE(clint.MsipPending(1U));
  EXPECT_FALSE(clint.MtipPending(0U));
  EXPECT_EQ(clint.Mtime(), 0ULL);
  EXPECT_EQ(clint.Mtimecmp(0U), std::numeric_limits<uint64_t>::max());
  EXPECT_EQ(clint.Mtimecmp(1U), std::numeric_limits<uint64_t>::max());

  clint.EnableWallClock(10'000'000ULL);
  clint.Write(Clint::kMtimeOffset, 8, 1'000'000'000ULL);
  EXPECT_GE(clint.Mtime(), 1'000'000'000ULL);
  clint_dev.Reset();
  EXPECT_TRUE(clint.WallClockEnabled());
  EXPECT_LT(clint.Mtime(), 100'000'000ULL);

  // 2. UART reset clears RX FIFO, registers, and deasserts its PLIC IRQ while
  //    preserving its registered TX callback.
  Plic plic(/*num_harts=*/1U);
  Uart16550 uart(plic, Uart16550::kDefaultIrq);
  std::string tx_out;
  uart.SetTxCallback([&](uint8_t b) { tx_out.push_back(static_cast<char>(b)); });

  plic.Write(Uart16550::kDefaultIrq * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << Uart16550::kDefaultIrq);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  uart.Write(Uart16550::kRegIerDlm, 1, Uart16550::kIerRxEnable | Uart16550::kIerTxEnable);
  uart.Write(Uart16550::kRegScr, 1, 0xA5ULL);
  uart.PushRxByte('Z');
  EXPECT_TRUE(plic.SeipPending(0U));

  prism::Device& uart_dev = uart;
  uart_dev.Reset();
  EXPECT_FALSE(plic.SeipPending(0U));
  EXPECT_EQ(uart.Read(Uart16550::kRegScr, 1), 0ULL);
  EXPECT_EQ(uart.Read(Uart16550::kRegLsr, 1) & Uart16550::kLsrDataReady, 0ULL);

  uart.Write(Uart16550::kRegRbrThrDll, 1, 'K');
  EXPECT_EQ(tx_out, "K");

  // 3. PLIC reset zeroes priorities, enables, pending/claimed state, and thresholds.
  plic.SetIrq(Uart16550::kDefaultIrq, true);
  EXPECT_TRUE(plic.SeipPending(0U));
  prism::Device& plic_dev = plic;
  plic_dev.Reset();
  EXPECT_FALSE(plic.SeipPending(0U));
  EXPECT_EQ(plic.Read(Uart16550::kDefaultIrq * 4ULL, 4), 0ULL);
  EXPECT_EQ(plic.Read(kPlicSEnableBase, 4), 0ULL);

  // 4. SiFive Test reset preserves its poweroff callback wiring.
  int poweroff_code = -1;
  prism::SifiveTest finisher([&](int code) { poweroff_code = code; });
  prism::Device& finisher_dev = finisher;
  finisher_dev.Reset();
  finisher.Write(0ULL, 4, prism::SifiveTest::kFinisherPass);
  EXPECT_EQ(poweroff_code, 0);
}

TEST(DevicesTest, VirtioMmioMultiQueueIndirectDescriptorsAsyncPushAndReset) {
  // Minimal 2-queue fake backend (Queue 0 = RX, Queue 1 = TX) exercising all
  // VirtioMmioDevice transport capabilities independently of VirtioBlkBackend.
  class FakeDualQueueBackend final : public VirtioDeviceBackend {
   public:
    uint32_t DeviceId() const noexcept override { return 99U; }
    uint64_t DeviceFeatures() const noexcept override { return 1ULL << 5; }
    std::span<const VirtqueueConfig> QueueConfigs() const noexcept override { return queues_; }

    uint64_t ReadConfig(uint64_t offset, uint8_t size) const override {
      if (offset == 0ULL && size == 4U) {
        return config_reg;
      }
      return 0ULL;
    }

    void WriteConfig(uint64_t offset, uint8_t size, uint64_t value) override {
      if (offset == 0ULL && size == 4U) {
        config_reg = static_cast<uint32_t>(value);
      }
    }

    void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override {
      if (queue_idx != 1U) {
        return;
      }

      VirtqChain chain;
      bool handled = false;
      while (transport.PopAvail(1U, chain)) {
        std::string payload;
        for (const VirtqDesc& d : chain.descs) {
          std::string chunk(d.len, '\0');
          if (transport.DmaRead(d.addr, chunk.data(), d.len)) {
            payload.append(chunk);
          }
        }
        tx_messages.push_back(std::move(payload));
        ASSERT_TRUE(transport.PushUsed(1U, chain.head_idx, 0U));
        handled = true;
      }

      if (handled) {
        transport.RaiseUsedIrq();
      }
    }

    void OnReset() override { ++reset_count; }

    std::array<VirtqueueConfig, 2> queues_ = {{
        VirtqueueConfig{.max_size = 64U},
        VirtqueueConfig{.max_size = 32U},
    }};
    uint32_t config_reg = 0x1234'5678U;
    std::vector<std::string> tx_messages;
    uint32_t reset_count = 0U;
  };

  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 128ULL * 1024ULL);
  Plic plic;
  plic.Write(2ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 2);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  std::vector<uint64_t> invalidated_pages;
  auto backend_ptr = std::make_unique<FakeDualQueueBackend>();
  FakeDualQueueBackend* backend = backend_ptr.get();
  VirtioMmioDevice dev(bus, plic, 2U, std::move(backend_ptr),
                       [&](uint64_t page) { invalidated_pages.push_back(page); });

  // 1. Multi-queue selection & out-of-range QueueSel behavior.
  dev.Write(kVirtioQueueSel, 4, 0U);
  EXPECT_EQ(dev.Read(kVirtioQueueNumMax, 4), 64ULL);
  dev.Write(kVirtioQueueSel, 4, 1U);
  EXPECT_EQ(dev.Read(kVirtioQueueNumMax, 4), 32ULL);
  dev.Write(kVirtioQueueSel, 4, 2U);
  EXPECT_EQ(dev.Read(kVirtioQueueNumMax, 4), 0ULL);

  // Config-space read/write + Peek parity.
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase, 4), 0x1234'5678ULL);
  dev.Write(VirtioMmioDevice::kRegConfigBase, 4, 0xCAFE'BABEULL);
  EXPECT_EQ(dev.Peek(VirtioMmioDevice::kRegConfigBase, 4), 0xCAFE'BABEULL);

  // Configure Queue 0 (RX) and Queue 1 (TX).
  constexpr uint64_t kRxDesc = kDramBase + 0x0000ULL;
  constexpr uint64_t kRxAvail = kDramBase + 0x1000ULL;
  constexpr uint64_t kRxUsed = kDramBase + 0x2000ULL;
  constexpr uint64_t kTxDesc = kDramBase + 0x3000ULL;
  constexpr uint64_t kTxAvail = kDramBase + 0x4000ULL;
  constexpr uint64_t kTxUsed = kDramBase + 0x5000ULL;
  constexpr uint64_t kIndirectTbl = kDramBase + 0x6000ULL;
  constexpr uint64_t kPayloadA = kDramBase + 0x7000ULL;
  constexpr uint64_t kPayloadB = kDramBase + 0x7100ULL;
  constexpr uint64_t kRxBuf = kDramBase + 0x8000ULL;

  SetupVirtioV2Queue(dev, 8U, kRxDesc, kRxAvail, kRxUsed, /*queue_idx=*/0U);
  SetupVirtioV2Queue(dev, 8U, kTxDesc, kTxAvail, kTxUsed, /*queue_idx=*/1U);

  // 2. Valid VIRTQ_DESC_F_INDIRECT chain on TX queue (2 chained indirect entries).
  std::memcpy(bus.DramHostPtr(kPayloadA, 5), "hello", 5);
  std::memcpy(bus.DramHostPtr(kPayloadB, 6), "_virt!", 6);
  WriteVirtqDesc(bus, kIndirectTbl, 0U, kPayloadA, 5U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kIndirectTbl, 1U, kPayloadB, 6U, 0U, 0U);
  WriteVirtqDesc(bus, kTxDesc, 0U, kIndirectTbl, 32U, kVirtqDescFlagIndirect, 0U);
  WriteDramU16(bus, kTxAvail + 4ULL, 0U);
  WriteDramU16(bus, kTxAvail + 2ULL, 1U);
  dev.Write(kVirtioQueueNotify, 4, 1U);

  ASSERT_EQ(backend->tx_messages.size(), 1U);
  EXPECT_EQ(backend->tx_messages[0], "hello_virt!");
  EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 1U);
  EXPECT_EQ(dev.Read(kVirtioInterruptStatus, 4), VirtioMmioDevice::kIrqUsedRing);
  dev.Write(kVirtioInterruptAck, 4, VirtioMmioDevice::kIrqUsedRing);

  // 3. Reject malformed indirect descriptors cleanly (unaligned len, NEXT|INDIRECT,
  //    nested INDIRECT, and cyclic indirect `next`).
  uint16_t tx_avail_idx = 1U;
  auto submit_bad_tx = [&](uint16_t slot, uint64_t addr, uint32_t len, uint16_t flags) {
    WriteVirtqDesc(bus, kTxDesc, slot, addr, len, flags, 0U);
    WriteDramU16(bus, kTxAvail + 4ULL + static_cast<uint64_t>(tx_avail_idx % 8U) * 2ULL, slot);
    ++tx_avail_idx;
    WriteDramU16(bus, kTxAvail + 2ULL, tx_avail_idx);
    dev.Write(kVirtioQueueNotify, 4, 1U);
  };

  submit_bad_tx(1U, kIndirectTbl, 10U, kVirtqDescFlagIndirect);                       // len % 16
  submit_bad_tx(2U, kIndirectTbl, 32U, kVirtqDescFlagIndirect | kVirtqDescFlagNext);  // NEXT+IND
  WriteVirtqDesc(bus, kIndirectTbl, 0U, kIndirectTbl, 16U, kVirtqDescFlagIndirect, 0U);
  submit_bad_tx(3U, kIndirectTbl, 16U, kVirtqDescFlagIndirect);                       // nested
  WriteVirtqDesc(bus, kIndirectTbl, 0U, kPayloadA, 4U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kIndirectTbl, 1U, kPayloadB, 4U, kVirtqDescFlagNext, 0U);
  submit_bad_tx(4U, kIndirectTbl, 32U, kVirtqDescFlagIndirect);  // cycle

  EXPECT_EQ(backend->tx_messages.size(), 1U);
  EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 1U);

  // 4. Async host RX push via `WithLockedAccess` + SMC code-page notification.
  bus.MarkCodePage(kRxBuf);
  WriteVirtqDesc(bus, kRxDesc, 0U, kRxBuf, 64U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kRxAvail + 4ULL, 0U);
  WriteDramU16(bus, kRxAvail + 2ULL, 1U);

  bool rx_pushed = false;
  dev.WithLockedAccess([&](VirtioTransportAccess& access) {
    VirtqChain rx_chain;
    ASSERT_TRUE(access.PopAvail(0U, rx_chain));
    ASSERT_EQ(rx_chain.descs.size(), 1U);
    const char msg[] = "async_rx";
    ASSERT_TRUE(access.DmaWrite(rx_chain.descs[0].addr, msg, sizeof(msg) - 1U));
    ASSERT_TRUE(access.PushUsed(0U, rx_chain.head_idx, sizeof(msg) - 1U));
    access.RaiseUsedIrq();
    rx_pushed = true;
  });

  EXPECT_TRUE(rx_pushed);
  EXPECT_EQ(std::memcmp(bus.DramHostPtr(kRxBuf, 8), "async_rx", 8), 0);
  EXPECT_EQ(ReadDramU16(bus, kRxUsed + 2ULL), 1U);
  EXPECT_EQ(ReadDramU32(bus, kRxUsed + 8ULL), 8U);
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], kRxBuf);
  EXPECT_TRUE(plic.SeipPending());
  dev.Write(kVirtioInterruptAck, 4, VirtioMmioDevice::kIrqUsedRing);

  // 5. Config-change IRQ increments `ConfigGeneration` and asserts bit 1.
  dev.WithLockedAccess([](VirtioTransportAccess& access) { access.NotifyConfigChange(); });
  EXPECT_EQ(dev.Read(kVirtioConfigGen, 4), 1ULL);
  EXPECT_EQ(dev.Read(kVirtioInterruptStatus, 4), VirtioMmioDevice::kIrqConfigChange);
  EXPECT_TRUE(plic.SeipPending());

  // 6. `Device::Reset()` clears all queues, generation, status, and PLIC IRQ.
  const uint32_t resets_before = backend->reset_count;
  prism::Device& dev_iface = dev;
  dev_iface.Reset();
  EXPECT_EQ(backend->reset_count, resets_before + 1U);
  EXPECT_EQ(dev.Read(kVirtioStatus, 4), 0ULL);
  EXPECT_EQ(dev.Read(kVirtioConfigGen, 4), 0ULL);
  EXPECT_EQ(dev.Read(kVirtioInterruptStatus, 4), 0ULL);
  EXPECT_FALSE(plic.SeipPending());
  dev.Write(kVirtioQueueSel, 4, 0U);
  EXPECT_EQ(dev.Read(kVirtioQueueReady, 4), 0ULL);
  dev.Write(kVirtioQueueSel, 4, 1U);
  EXPECT_EQ(dev.Read(kVirtioQueueReady, 4), 0ULL);
}

TEST(DevicesTest, VirtioRngFillsWritableChainsAndNotifiesCodePages) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 64ULL * 1024ULL);
  Plic plic;
  plic.Write(2ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 2);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  std::vector<uint64_t> invalidated_pages;
  VirtioMmioDevice dev(bus, plic, 2U, std::make_unique<prism::VirtioRngBackend>(),
                       [&](uint64_t page) { invalidated_pages.push_back(page); });

  EXPECT_EQ(dev.Read(kVirtioDeviceId, 4), prism::VirtioRngBackend::kDeviceIdRng);
  dev.Write(kVirtioQueueSel, 4, 0U);
  EXPECT_EQ(dev.Read(kVirtioQueueNumMax, 4), prism::VirtioRngBackend::kQueueNumMax);

  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kBuf1Paddr = kDramBase + 0x3000ULL;
  constexpr uint64_t kBuf2Paddr = kDramBase + 0x4000ULL;

  SetupVirtioV2Queue(dev, 8U, kDescPaddr, kAvailPaddr, kUsedPaddr);

  // Mark only page 2 (`kBuf2Paddr`) as a JIT code page and submit a 2-segment
  // writable chain totaling 64 random bytes.
  bus.MarkCodePage(kBuf2Paddr);
  WriteVirtqDesc(bus, kDescPaddr, 0U, kBuf1Paddr, 32U, kVirtqDescFlagNext | kVirtqDescFlagWrite,
                 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kBuf2Paddr, 32U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 1U);
  dev.Write(kVirtioQueueNotify, 4, 0U);

  EXPECT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), 1U);
  EXPECT_EQ(ReadDramU32(bus, kUsedPaddr + 8ULL), 64U);
  EXPECT_TRUE(plic.SeipPending());
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], kBuf2Paddr);

  // Verify the filled 64 bytes are not all zeros (probability 2^-512).
  uint8_t or_accum = 0U;
  const uint8_t* p1 = bus.DramHostPtr(kBuf1Paddr, 32U);
  const uint8_t* p2 = bus.DramHostPtr(kBuf2Paddr, 32U);
  ASSERT_NE(p1, nullptr);
  ASSERT_NE(p2, nullptr);
  for (size_t i = 0U; i < 32U; ++i) {
    or_accum |= p1[i] | p2[i];
  }
  EXPECT_NE(or_accum, 0U);
}

TEST(DevicesTest, GoldfishRtcAtomicLatchOffsetAlarmAndReset) {
  Plic plic;
  const uint32_t kRtcIrq = prism::GoldfishRtc::kDefaultIrq;
  plic.Write(static_cast<uint64_t>(kRtcIrq) * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << kRtcIrq);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  uint64_t mock_now_ns = 0x0000'0005'FFFF'FFF0ULL;
  prism::GoldfishRtc rtc(plic, kRtcIrq, [&]() { return mock_now_ns; });

  // 1. Atomic 64-bit `TIME_LOW` / `TIME_HIGH` latch survives a carry between reads.
  const uint64_t lo = rtc.Read(prism::GoldfishRtc::kRegTimeLow, 4);
  mock_now_ns = 0x0000'0006'0000'0010ULL;  // Crosses 32-bit boundary before TIME_HIGH read!
  const uint64_t hi = rtc.Read(prism::GoldfishRtc::kRegTimeHigh, 4);
  EXPECT_EQ((hi << 32) | lo, 0x0000'0005'FFFF'FFF0ULL);

  // `Peek(TIME_LOW)` must NOT mutate `time_high_latch_`.
  EXPECT_EQ(rtc.Peek(prism::GoldfishRtc::kRegTimeLow, 4), 0x0000'0010ULL);
  EXPECT_EQ(rtc.Peek(prism::GoldfishRtc::kRegTimeHigh, 4), 0x0000'0005ULL);

  // 2. Writing `TIME_HIGH` / `TIME_LOW` updates guest time offset cleanly.
  rtc.Write(prism::GoldfishRtc::kRegTimeHigh, 4, 0x0000'0010ULL);
  rtc.Write(prism::GoldfishRtc::kRegTimeLow, 4, 0x0000'1000ULL);
  EXPECT_EQ(rtc.CurrentTimeNs(), 0x0000'0010'0000'1000ULL);

  // 3. Scheduled future alarm fires via host scheduler callback and raises PLIC IRQ 11.
  uint64_t scheduled_delay_ms = 0ULL;
  uint64_t next_tid = 1ULL;
  uint64_t canceled_tid = 0ULL;
  std::function<void()> pending_fire;
  rtc.SetAlarmScheduler(
      [&](uint64_t delay_ms, std::function<void()> cb) {
        scheduled_delay_ms = delay_ms;
        pending_fire = std::move(cb);
        return next_tid++;
      },
      [&](uint64_t tid) { canceled_tid = tid; });

  rtc.Write(prism::GoldfishRtc::kRegIrqEnabled, 4, 1ULL);
  const uint64_t alarm_ts = rtc.CurrentTimeNs() + 25'000'000ULL;      // +25 ms
  rtc.Write(prism::GoldfishRtc::kRegAlarmHigh, 4, alarm_ts >> 32);
  EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 0ULL);  // Not armed until ALARM_LOW.
  rtc.Write(prism::GoldfishRtc::kRegAlarmLow, 4, alarm_ts & 0xFFFF'FFFFULL);
  EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 1ULL);
  EXPECT_EQ(scheduled_delay_ms, 25ULL);
  EXPECT_FALSE(plic.SeipPending());
  ASSERT_TRUE(static_cast<bool>(pending_fire));

  pending_fire();
  EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 0ULL);
  EXPECT_TRUE(plic.SeipPending());

  rtc.Write(prism::GoldfishRtc::kRegClearInterrupt, 4, 1ULL);
  EXPECT_FALSE(plic.SeipPending());

  // 4. Arming an already-expired alarm fires immediately, and `CLEAR_ALARM` / `Reset`
  //    cancel pending timers cleanly.
  const uint64_t past_ts = rtc.CurrentTimeNs() - 1000ULL;
  rtc.Write(prism::GoldfishRtc::kRegAlarmHigh, 4, past_ts >> 32);
  rtc.Write(prism::GoldfishRtc::kRegAlarmLow, 4, past_ts & 0xFFFF'FFFFULL);
  EXPECT_TRUE(plic.SeipPending());

  const uint64_t future_ts = rtc.CurrentTimeNs() + 50'000'000ULL;
  rtc.Write(prism::GoldfishRtc::kRegAlarmHigh, 4, future_ts >> 32);
  rtc.Write(prism::GoldfishRtc::kRegAlarmLow, 4, future_ts & 0xFFFF'FFFFULL);
  EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 1ULL);

  prism::Device& rtc_dev = rtc;
  rtc_dev.Reset();
  EXPECT_EQ(canceled_tid, 2ULL);
  EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 0ULL);
  EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegIrqEnabled, 4), 0ULL);
  EXPECT_FALSE(plic.SeipPending());
  EXPECT_EQ(rtc.CurrentTimeNs(), mock_now_ns);
}

TEST(DevicesTest, GoldfishRtcHandlesUint64MaxAlarmWithoutWrapAndCancelsStaleTimerOnDetach) {
  static_assert(prism::GoldfishRtc::kMaxTimerDelayMs == 24ULL * 60ULL * 60ULL * 1000ULL);
  constexpr uint64_t kMaxTimerDelayMs = prism::GoldfishRtc::kMaxTimerDelayMs;

  // 1. `TIME = 0`, `ALARM = UINT64_MAX` must clamp to `kMaxTimerDelayMs` without
  //    overflow wrapping to 1 ms, and invoking a clamped callback before
  //    `UINT64_MAX` must re-arm rather than raising a premature IRQ.
  {
    Plic plic;
    const uint32_t kRtcIrq = prism::GoldfishRtc::kDefaultIrq;
    plic.Write(static_cast<uint64_t>(kRtcIrq) * 4ULL, 4, 1ULL);
    plic.Write(kPlicSEnableBase, 4, 1ULL << kRtcIrq);
    plic.Write(kPlicSThreshold, 4, 0ULL);

    uint64_t mock_now_ns = 0ULL;
    prism::GoldfishRtc rtc(plic, kRtcIrq, [&]() { return mock_now_ns; });

    std::vector<uint64_t> scheduled_delays;
    uint64_t next_tid = 1ULL;
    std::function<void()> pending_fire;
    rtc.SetAlarmScheduler(
        [&](uint64_t delay_ms, std::function<void()> cb) {
          scheduled_delays.push_back(delay_ms);
          pending_fire = std::move(cb);
          return next_tid++;
        },
        [](uint64_t /*tid*/) {});

    rtc.Write(prism::GoldfishRtc::kRegIrqEnabled, 4, 1ULL);
    rtc.Write(prism::GoldfishRtc::kRegTimeHigh, 4, 0ULL);
    rtc.Write(prism::GoldfishRtc::kRegTimeLow, 4, 0ULL);
    rtc.Write(prism::GoldfishRtc::kRegAlarmHigh, 4, 0xFFFF'FFFFULL);
    rtc.Write(prism::GoldfishRtc::kRegAlarmLow, 4, 0xFFFF'FFFFULL);

    ASSERT_EQ(scheduled_delays.size(), 1U);
    EXPECT_EQ(scheduled_delays[0], kMaxTimerDelayMs);
    EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 1ULL);
    EXPECT_FALSE(plic.SeipPending());
    ASSERT_TRUE(static_cast<bool>(pending_fire));

    // Clamped fire before `UINT64_MAX`: must re-arm instead of firing IRQ early.
    mock_now_ns = kMaxTimerDelayMs * 1'000'000ULL;
    auto first_fire = std::move(pending_fire);
    first_fire();
    EXPECT_FALSE(plic.SeipPending());
    EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 1ULL);
    ASSERT_EQ(scheduled_delays.size(), 2U);
    EXPECT_EQ(scheduled_delays[1], kMaxTimerDelayMs);

    // Advance within 5 ms of `UINT64_MAX`, fire clamped callback -> re-arms with
    // exact remaining 5 ms (non-clamped), whose callback raises the IRQ.
    mock_now_ns = std::numeric_limits<uint64_t>::max() - 5'000'000ULL;
    auto second_fire = std::move(pending_fire);
    second_fire();
    EXPECT_FALSE(plic.SeipPending());
    ASSERT_EQ(scheduled_delays.size(), 3U);
    EXPECT_EQ(scheduled_delays[2], 5ULL);

    auto final_fire = std::move(pending_fire);
    final_fire();
    EXPECT_TRUE(plic.SeipPending());
    EXPECT_EQ(rtc.Read(prism::GoldfishRtc::kRegAlarmStatus, 4), 0ULL);
  }

  // 2. Concurrent `SetAlarmScheduler({}, {})` while a `schedule_cb` call is
  //    blocked in-flight must wait for `schedule_cb` and cancel the stale
  //    newly-returned timer ID via the paired `cancel_cb` (zero leaked timers).
  {
    Plic plic;
    uint64_t mock_now_ns = 0ULL;
    prism::GoldfishRtc rtc(plic, prism::GoldfishRtc::kDefaultIrq, [&]() { return mock_now_ns; });

    std::promise<void> schedule_entered;
    std::promise<void> allow_schedule_return;
    auto schedule_entered_fut = schedule_entered.get_future();
    auto allow_return_fut = allow_schedule_return.get_future();

    std::mutex cancel_mu;
    std::vector<uint64_t> canceled_ids;

    rtc.SetAlarmScheduler(
        [&](uint64_t /*delay_ms*/, std::function<void()> /*cb*/) -> uint64_t {
          schedule_entered.set_value();
          allow_return_fut.wait();
          return 42ULL;
        },
        [&](uint64_t tid) {
          std::lock_guard<std::mutex> lock(cancel_mu);
          canceled_ids.push_back(tid);
        });

    std::thread arm_thread([&]() {
      rtc.Write(prism::GoldfishRtc::kRegAlarmHigh, 4, 0ULL);
      rtc.Write(prism::GoldfishRtc::kRegAlarmLow, 4, 50'000'000ULL);
    });

    ASSERT_EQ(schedule_entered_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);

    std::atomic<bool> detach_finished{false};
    std::thread detach_thread([&]() {
      rtc.SetAlarmScheduler({}, {});
      detach_finished.store(true, std::memory_order_release);
    });

    prism::test::SleepMs(20);
    EXPECT_FALSE(detach_finished.load(std::memory_order_acquire));

    allow_schedule_return.set_value();
    arm_thread.join();
    detach_thread.join();

    EXPECT_TRUE(detach_finished.load(std::memory_order_acquire));
    std::lock_guard<std::mutex> lock(cancel_mu);
    EXPECT_EQ(canceled_ids, (std::vector<uint64_t>{42ULL}));
  }
}

TEST(DevicesTest, VirtioConsoleTxRxBufferingResizeConfigIrqAndReset) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 128ULL * 1024ULL);
  Plic plic;
  plic.Write(3ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 3);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  std::string tx_output;
  std::vector<uint64_t> invalidated_pages;
  auto backend_ptr = std::make_unique<prism::VirtioConsoleBackend>(
      [&](uint8_t b) { tx_output.push_back(static_cast<char>(b)); }, /*cols=*/100U, /*rows=*/30U);
  prism::VirtioConsoleBackend* backend = backend_ptr.get();
  VirtioMmioDevice dev(bus, plic, 3U, std::move(backend_ptr),
                       [&](uint64_t page) { invalidated_pages.push_back(page); });

  EXPECT_EQ(dev.Read(kVirtioDeviceId, 4), prism::VirtioConsoleBackend::kDeviceIdConsole);
  EXPECT_FALSE(dev.IsDriverOkAndQueueReady(prism::VirtioConsoleBackend::kQueueRx));

  // Verify `VIRTIO_CONSOLE_F_SIZE` and initial `cols`/`rows` config registers.
  dev.Write(kVirtioDeviceFeaturesSel, 4, 0U);
  EXPECT_NE(dev.Read(kVirtioDeviceFeatures, 4) & prism::VirtioConsoleBackend::kFeatureSize, 0ULL);
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 0ULL, 2), 100ULL);
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 2ULL, 2), 30ULL);

  constexpr uint64_t kRxDesc = kDramBase + 0x0000ULL;
  constexpr uint64_t kRxAvail = kDramBase + 0x1000ULL;
  constexpr uint64_t kRxUsed = kDramBase + 0x2000ULL;
  constexpr uint64_t kTxDesc = kDramBase + 0x3000ULL;
  constexpr uint64_t kTxAvail = kDramBase + 0x4000ULL;
  constexpr uint64_t kTxUsed = kDramBase + 0x5000ULL;
  constexpr uint64_t kRxBuf = kDramBase + 0x6000ULL;
  constexpr uint64_t kTxBuf = kDramBase + 0x7000ULL;

  SetupVirtioV2Queue(dev, 8U, kRxDesc, kRxAvail, kRxUsed, prism::VirtioConsoleBackend::kQueueRx);
  SetupVirtioV2Queue(dev, 8U, kTxDesc, kTxAvail, kTxUsed, prism::VirtioConsoleBackend::kQueueTx);
  EXPECT_TRUE(dev.IsDriverOkAndQueueReady(prism::VirtioConsoleBackend::kQueueRx));

  // Buffer bytes while RX queue is ready but has zero posted buffers yet
  // (must queue in `rx_buffer_` and drain on the guest's next Queue 0 notify).
  dev.WithLockedAccess([&](VirtioTransportAccess& access) {
    backend->PushRxByte('a', access);
    backend->PushRxByte('b', access);
  });

  // Post RX buffer and notify Queue 0 -> buffered `'a','b'` drain immediately + SMC hook.
  bus.MarkCodePage(kRxBuf);
  WriteVirtqDesc(bus, kRxDesc, 0U, kRxBuf, 16U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kRxAvail + 4ULL, 0U);
  WriteDramU16(bus, kRxAvail + 2ULL, 1U);
  dev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueRx);

  EXPECT_EQ(ReadDramU16(bus, kRxUsed + 2ULL), 1U);
  EXPECT_EQ(ReadDramU32(bus, kRxUsed + 8ULL), 2U);
  EXPECT_EQ(std::memcmp(bus.DramHostPtr(kRxBuf, 2), "ab", 2), 0);
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], kRxBuf);
  dev.Write(kVirtioInterruptAck, 4, VirtioMmioDevice::kIrqUsedRing);

  // TX queue delivers guest bytes to `tx_callback_`.
  std::memcpy(bus.DramHostPtr(kTxBuf, 4), "hi!\n", 4);
  WriteVirtqDesc(bus, kTxDesc, 0U, kTxBuf, 4U, 0U, 0U);
  WriteDramU16(bus, kTxAvail + 4ULL, 0U);
  WriteDramU16(bus, kTxAvail + 2ULL, 1U);
  dev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueTx);

  EXPECT_EQ(tx_output, "hi!\n");
  EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 1U);
  dev.Write(kVirtioInterruptAck, 4, VirtioMmioDevice::kIrqUsedRing);

  // Live resize updates `cols`/`rows`, bumps `ConfigGeneration`, and raises `kIrqConfigChange`.
  dev.WithLockedAccess(
      [&](VirtioTransportAccess& access) { backend->SetSize(132U, 43U, &access); });
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 0ULL, 2), 132ULL);
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 2ULL, 2), 43ULL);
  EXPECT_EQ(dev.Read(kVirtioConfigGen, 4), 1ULL);
  EXPECT_EQ(dev.Read(kVirtioInterruptStatus, 4), VirtioMmioDevice::kIrqConfigChange);
  EXPECT_TRUE(plic.SeipPending());

  // Reset clears queue readiness and IRQs while preserving current terminal dimensions.
  dev.Reset();
  EXPECT_FALSE(dev.IsDriverOkAndQueueReady(prism::VirtioConsoleBackend::kQueueRx));
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 0ULL, 2), 132ULL);
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 2ULL, 2), 43ULL);
}

TEST(DevicesTest, SifiveTestDistinctResetCallbackAndPoweroffFallback) {
  int poweroff_calls = 0;
  int last_exit_code = -1;
  int reset_calls = 0;

  prism::SifiveTest dev_with_reset(
      [&](int code) {
        ++poweroff_calls;
        last_exit_code = code;
      },
      [&]() { ++reset_calls; });

  // Reset (`0x7777`) invokes `on_reset` without firing `on_poweroff`.
  dev_with_reset.Write(0ULL, 4, prism::SifiveTest::kFinisherReset);
  EXPECT_EQ(reset_calls, 1);
  EXPECT_EQ(poweroff_calls, 0);

  // Pass (`0x5555`) and Fail (`(7 << 16) | 0x3333`) still invoke `on_poweroff`.
  dev_with_reset.Write(0ULL, 4, prism::SifiveTest::kFinisherPass);
  EXPECT_EQ(poweroff_calls, 1);
  EXPECT_EQ(last_exit_code, 0);

  dev_with_reset.Write(0ULL, 4, (7ULL << 16) | prism::SifiveTest::kFinisherFail);
  EXPECT_EQ(poweroff_calls, 2);
  EXPECT_EQ(last_exit_code, 7);

  // Without an explicit `on_reset`, `0x7777` falls back to `on_poweroff(0)`.
  int fallback_calls = 0;
  int fallback_code = -1;
  prism::SifiveTest dev_fallback([&](int code) {
    ++fallback_calls;
    fallback_code = code;
  });
  dev_fallback.Write(0ULL, 4, prism::SifiveTest::kFinisherReset);
  EXPECT_EQ(fallback_calls, 1);
  EXPECT_EQ(fallback_code, 0);
}

TEST(DevicesTest, VirtioNetConfigTxRxBufferingSmcAndReset) {
  class MockNetBackend final : public prism::NetBackend {
   public:
    void SetRxCallback(RxFrameCallback cb) override { rx_cb = std::move(cb); }
    void SendFrame(std::span<const uint8_t> frame) override {
      tx_frames.emplace_back(frame.begin(), frame.end());
    }
    void Reset() override { ++reset_calls; }

    RxFrameCallback rx_cb;
    std::vector<std::vector<uint8_t>> tx_frames;
    uint32_t reset_calls = 0U;
  };

  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 1024ULL * 1024ULL);
  Plic plic;
  plic.Write(0x000010ULL, 4, 1U);  // Source 4 priority = 1 (Slot 3 -> PLIC IRQ 4).
  plic.Write(kPlicSEnableBase, 4, 1U << 4);
  plic.Write(kPlicSThreshold, 4, 0U);

  std::vector<uint64_t> invalidated_pages;
  MockNetBackend mock_net;
  const std::array<uint8_t, 6> custom_mac = {0x52U, 0x54U, 0x00U, 0xABU, 0xCDU, 0xEFU};
  auto owned_backend = std::make_unique<prism::VirtioNetBackend>(&mock_net, custom_mac);
  prism::VirtioNetBackend* backend = owned_backend.get();
  VirtioMmioDevice dev(bus, plic, 4U, std::move(owned_backend),
                       [&](uint64_t paddr) { invalidated_pages.push_back(paddr); });

  // 1. Device ID, feature bits (`MAC` | `STATUS` | `VERSION_1`), MAC & LINK_UP config space.
  EXPECT_EQ(dev.Read(kVirtioDeviceId, 4), prism::VirtioNetBackend::kDeviceIdNet);
  dev.Write(kVirtioDeviceFeaturesSel, 4, 0U);
  const uint64_t feat_lo = dev.Read(kVirtioDeviceFeatures, 4);
  EXPECT_NE(feat_lo & prism::VirtioNetBackend::kFeatureMac, 0ULL);
  EXPECT_NE(feat_lo & prism::VirtioNetBackend::kFeatureStatus, 0ULL);

  for (size_t i = 0U; i < 6U; ++i) {
    EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + i, 1), custom_mac[i]);
  }
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 6ULL, 2),
            prism::VirtioNetBackend::kStatusLinkUp);

  // Inbound frames before queue setup are silently dropped (not buffered across probe).
  std::vector<uint8_t> eth_frame(20U, 0x42U);
  dev.WithLockedAccess(
      [&](VirtioTransportAccess& access) { backend->PushRxFrame(eth_frame, access); });

  // 2. Configure RX queue (0) and TX queue (1).
  constexpr uint64_t kRxDesc = kDramBase + 0x1000ULL;
  constexpr uint64_t kRxAvail = kDramBase + 0x2000ULL;
  constexpr uint64_t kRxUsed = kDramBase + 0x3000ULL;
  constexpr uint64_t kRxBuf1 = kDramBase + 0x4000ULL;
  constexpr uint64_t kRxBuf2 = kDramBase + 0x5000ULL;

  constexpr uint64_t kTxDesc = kDramBase + 0x6000ULL;
  constexpr uint64_t kTxAvail = kDramBase + 0x7000ULL;
  constexpr uint64_t kTxUsed = kDramBase + 0x8000ULL;
  constexpr uint64_t kTxHdrBuf = kDramBase + 0x9000ULL;
  constexpr uint64_t kTxPayloadBuf = kDramBase + 0xA000ULL;

  SetupVirtioV2Queue(dev, 8U, kRxDesc, kRxAvail, kRxUsed, prism::VirtioNetBackend::kQueueRx);
  SetupVirtioV2Queue(dev, 8U, kTxDesc, kTxAvail, kTxUsed, prism::VirtioNetBackend::kQueueTx);

  // 3. Push RX frame while Queue 0 is ready but has no descriptors -> buffered, then drained on
  //    refill across a 2-descriptor scatter-gather chain + SMC code-page notification.
  dev.WithLockedAccess(
      [&](VirtioTransportAccess& access) { backend->PushRxFrame(eth_frame, access); });

  bus.MarkCodePage(kRxBuf2);
  WriteVirtqDesc(bus, kRxDesc, 0U, kRxBuf1, prism::VirtioNetBackend::kVirtioNetHdrSize,
                 kVirtqDescFlagWrite | kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kRxDesc, 1U, kRxBuf2, 64U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kRxAvail + 4ULL, 0U);
  WriteDramU16(bus, kRxAvail + 2ULL, 1U);
  dev.Write(kVirtioQueueNotify, 4, prism::VirtioNetBackend::kQueueRx);

  EXPECT_EQ(ReadDramU16(bus, kRxUsed + 2ULL), 1U);
  EXPECT_EQ(ReadDramU32(bus, kRxUsed + 8ULL),
            prism::VirtioNetBackend::kVirtioNetHdrSize + eth_frame.size());
  EXPECT_EQ(ReadDramU16(bus, kRxBuf1 + 10ULL), 1U);  // `num_buffers = 1` in `virtio_net_hdr_v1`.
  EXPECT_EQ(
      std::memcmp(bus.DramHostPtr(kRxBuf2, eth_frame.size()), eth_frame.data(), eth_frame.size()),
      0);
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], kRxBuf2);
  EXPECT_TRUE(plic.SeipPending());
  dev.Write(kVirtioInterruptAck, 4, VirtioMmioDevice::kIrqUsedRing);

  // 4. TX scatter-gather chain (12-byte header in desc 0 + 18-byte L2 frame in desc 1) strips
  //    `virtio_net_hdr_v1` and forwards the raw Ethernet frame to `NetBackend::SendFrame`.
  std::vector<uint8_t> tx_payload(18U, 0x99U);
  std::memset(bus.DramHostPtr(kTxHdrBuf, prism::VirtioNetBackend::kVirtioNetHdrSize), 0,
              prism::VirtioNetBackend::kVirtioNetHdrSize);
  std::memcpy(bus.DramHostPtr(kTxPayloadBuf, tx_payload.size()), tx_payload.data(),
              tx_payload.size());
  WriteVirtqDesc(bus, kTxDesc, 0U, kTxHdrBuf, prism::VirtioNetBackend::kVirtioNetHdrSize,
                 kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kTxDesc, 1U, kTxPayloadBuf, static_cast<uint32_t>(tx_payload.size()), 0U, 0U);
  WriteDramU16(bus, kTxAvail + 4ULL, 0U);
  WriteDramU16(bus, kTxAvail + 2ULL, 1U);
  dev.Write(kVirtioQueueNotify, 4, prism::VirtioNetBackend::kQueueTx);

  ASSERT_EQ(mock_net.tx_frames.size(), 1U);
  EXPECT_EQ(mock_net.tx_frames[0], tx_payload);
  EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 1U);

  // 5. Guest `Status = 0` NIC reset clears NIC queues/RX buffer without calling
  // `NetBackend::Reset`.
  dev.Write(kVirtioStatus, 4, 0U);
  EXPECT_EQ(mock_net.reset_calls, 0U);
  EXPECT_FALSE(dev.IsDriverOkAndQueueReady(prism::VirtioNetBackend::kQueueRx));
}

TEST(AsyncIoPoolTest, FifoParallelBackpressureCapacityWatcherAndIdleWake) {
  EXPECT_GE(AsyncIoPool::DefaultWorkerCount(), 2U);
  EXPECT_LE(AsyncIoPool::DefaultWorkerCount(), 4U);

  // 1. Multi-worker parallelism: 2 workers must reach a shared rendezvous
  //    simultaneously without deadlocking.
  {
    std::atomic<int> arrived{0};
    std::promise<void> both_arrived;
    auto both_arrived_future = both_arrived.get_future().share();
    std::atomic<int> idle_wakes{0};

    AsyncIoPool pool(/*num_workers=*/2U, /*max_queue_depth=*/16U,
                     [&]() { idle_wakes.fetch_add(1, std::memory_order_relaxed); });
    EXPECT_EQ(pool.WorkerCount(), 2U);
    EXPECT_FALSE(pool.HasInFlight());

    for (int i = 0; i < 2; ++i) {
      ASSERT_TRUE(pool.TrySubmit([&]() {
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == 1) {
          both_arrived.set_value();
        }
        both_arrived_future.wait();
      }));
    }

    EXPECT_EQ(both_arrived_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    pool.Shutdown();
    pool.Shutdown();  // Must be idempotent.
    EXPECT_FALSE(pool.HasInFlight());
    EXPECT_GE(idle_wakes.load(std::memory_order_acquire), 1);
  }

  // 2. Bounded backpressure (`max_queue_depth = 1`, `num_workers = 1`),
  //    capacity watcher firing when a slot frees, and `CancelReservation` idle wake.
  {
    std::atomic<int> idle_wakes{0};
    std::atomic<int> watcher_calls{0};
    std::promise<void> task1_started;
    std::promise<void> release_task1;
    std::promise<void> watcher_fired;
    std::atomic<bool> watcher_signaled{false};
    std::vector<int> order;
    std::mutex order_mu;

    AsyncIoPool pool(/*num_workers=*/1U, /*max_queue_depth=*/1U,
                     [&]() { idle_wakes.fetch_add(1, std::memory_order_relaxed); });

    const uint64_t watcher_id = pool.RegisterCapacityWatcher([&]() {
      watcher_calls.fetch_add(1, std::memory_order_relaxed);
      if (!watcher_signaled.exchange(true, std::memory_order_acq_rel)) {
        watcher_fired.set_value();
      }
    });
    ASSERT_NE(watcher_id, 0ULL);

    // Task 1 occupies the single worker.
    ASSERT_TRUE(pool.TrySubmit([&]() {
      task1_started.set_value();
      release_task1.get_future().wait();
      std::lock_guard<std::mutex> lock(order_mu);
      order.push_back(1);
    }));
    ASSERT_EQ(task1_started.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);

    // Task 2 fills the 1-slot queue; a third reservation must fail and arm backpressure.
    ASSERT_TRUE(pool.TryReserve());
    EXPECT_TRUE(pool.HasInFlight());
    EXPECT_FALSE(pool.TryReserve());
    pool.SubmitReserved([&]() {
      std::lock_guard<std::mutex> lock(order_mu);
      order.push_back(2);
    });
    EXPECT_FALSE(pool.TryReserve());

    // Unblock Task 1 -> worker pops Task 2 -> capacity frees -> watcher fires.
    release_task1.set_value();
    ASSERT_EQ(watcher_fired.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    EXPECT_GE(watcher_calls.load(std::memory_order_acquire), 1);

    // Submit Task 3 after watcher signals; verify strict FIFO completion order.
    ASSERT_TRUE(pool.TrySubmit([&]() {
      std::lock_guard<std::mutex> lock(order_mu);
      order.push_back(3);
    }));

    pool.UnregisterCapacityWatcher(watcher_id);
    pool.Shutdown();
    EXPECT_EQ(order, (std::vector<int>{1, 2, 3}));
    EXPECT_FALSE(pool.HasInFlight());
    EXPECT_GE(idle_wakes.load(std::memory_order_acquire), 1);

    // Post-shutdown `TryReserve` must cleanly return `false`.
    EXPECT_FALSE(pool.TryReserve());
  }

  // 3. `CancelReservation` on the sole reserved slot must clear `HasInFlight()`
  //    and fire `on_idle_wake_` cleanly.
  {
    std::atomic<int> idle_wakes{0};
    AsyncIoPool pool(/*num_workers=*/1U, /*max_queue_depth=*/1U,
                     [&]() { idle_wakes.fetch_add(1, std::memory_order_relaxed); });
    ASSERT_TRUE(pool.TryReserve());
    EXPECT_TRUE(pool.HasInFlight());
    pool.CancelReservation();
    EXPECT_FALSE(pool.HasInFlight());
    EXPECT_EQ(idle_wakes.load(std::memory_order_acquire), 1);
  }
}

TEST(AsyncIoPoolTest, ShutdownWaitsForReservedTaskSubmissionAndCancellationWithoutDeadlock) {
  // Case A: `Shutdown()` must wait until an already-reserved slot is submitted
  // via `SubmitReserved()` and execute that task before returning.
  {
    AsyncIoPool pool(/*num_workers=*/2U, /*max_queue_depth=*/4U);
    ASSERT_TRUE(pool.TryReserve());
    EXPECT_TRUE(pool.HasInFlight());

    std::atomic<bool> shutdown_finished{false};
    std::atomic<bool> task_executed{false};
    std::thread shutdown_thread([&]() {
      pool.Shutdown();
      shutdown_finished.store(true, std::memory_order_release);
    });

    prism::test::SleepMs(20);
    EXPECT_FALSE(shutdown_finished.load(std::memory_order_acquire));

    pool.SubmitReserved([&]() { task_executed.store(true, std::memory_order_release); });
    shutdown_thread.join();

    EXPECT_TRUE(shutdown_finished.load(std::memory_order_acquire));
    EXPECT_TRUE(task_executed.load(std::memory_order_acquire));
    EXPECT_FALSE(pool.HasInFlight());
    EXPECT_FALSE(pool.TryReserve());
  }

  // Case B: `Shutdown()` must wait for an in-flight reservation and wake cleanly
  // when `CancelReservation()` releases it without deadlocking.
  {
    AsyncIoPool pool(/*num_workers=*/2U, /*max_queue_depth=*/4U);
    ASSERT_TRUE(pool.TryReserve());

    std::atomic<bool> shutdown_finished{false};
    std::thread shutdown_thread([&]() {
      pool.Shutdown();
      shutdown_finished.store(true, std::memory_order_release);
    });

    prism::test::SleepMs(20);
    EXPECT_FALSE(shutdown_finished.load(std::memory_order_acquire));

    pool.CancelReservation();
    shutdown_thread.join();

    EXPECT_TRUE(shutdown_finished.load(std::memory_order_acquire));
    EXPECT_FALSE(pool.HasInFlight());
  }
}

TEST(VirtioMmioTest, TwoPhaseResetGateBlocksGuestReinitUntilDrainCompletes) {
  class DrainBlockingBackend final : public VirtioDeviceBackend {
   public:
    uint32_t DeviceId() const noexcept override { return 42U; }
    uint64_t DeviceFeatures() const noexcept override { return 0ULL; }
    std::span<const VirtqueueConfig> QueueConfigs() const noexcept override { return queues_; }
    uint64_t ReadConfig(uint64_t, uint8_t) const override { return 0ULL; }
    void OnQueueNotify(uint32_t, VirtioTransportAccess&) override {}

    void OnReset() override { reset_gen.fetch_add(1U, std::memory_order_release); }

    void DrainAsync() override {
      if (drain_calls.fetch_add(1U, std::memory_order_acq_rel) == 0U) {
        drain_entered.set_value();
        release_drain.get_future().wait();
      }
    }

    std::array<VirtqueueConfig, 1> queues_ = {{VirtqueueConfig{.max_size = 16U}}};
    std::atomic<uint64_t> reset_gen{0ULL};
    std::atomic<uint32_t> drain_calls{0U};
    std::promise<void> drain_entered;
    std::promise<void> release_drain;
  };

  AddressSpace bus(0x8000'0000ULL, 64ULL * 1024ULL);
  Plic plic;
  auto backend_ptr = std::make_unique<DrainBlockingBackend>();
  DrainBlockingBackend* backend = backend_ptr.get();
  VirtioMmioDevice dev(bus, plic, 1U, std::move(backend_ptr));

  dev.Write(VirtioMmioDevice::kRegStatus, 4, VirtioMmioDevice::kStatusDriverOk);
  ASSERT_EQ(dev.Read(VirtioMmioDevice::kRegStatus, 4), VirtioMmioDevice::kStatusDriverOk);

  // Trigger guest `Status = 0` reset on a background thread; `DrainAsync()`
  // blocks outside `VirtioMmioDevice::mu_`.
  auto drain_entered_fut = backend->drain_entered.get_future();
  std::thread reset_thread([&]() { dev.Write(VirtioMmioDevice::kRegStatus, 4, 0U); });
  ASSERT_EQ(drain_entered_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);

  // 1. `WithLockedAccess` must NOT deadlock while `DrainAsync()` is running.
  bool worker_locked_ok = false;
  dev.WithLockedAccess([&](VirtioTransportAccess& /*access*/) { worker_locked_ok = true; });
  EXPECT_TRUE(worker_locked_ok);

  // 2. Per VirtIO 1.2 §4.2.2.1, `Status` must read non-zero until `DrainAsync()` finishes,
  //    and non-reset guest MMIO writes must be ignored while `resetting_` is active.
  EXPECT_NE(dev.Read(VirtioMmioDevice::kRegStatus, 4), 0ULL);
  dev.Write(VirtioMmioDevice::kRegStatus, 4, VirtioMmioDevice::kStatusDriverOk);
  dev.Write(VirtioMmioDevice::kRegQueueSel, 4, 0U);
  dev.Write(VirtioMmioDevice::kRegQueueNum, 4, 8U);
  dev.Write(VirtioMmioDevice::kRegQueueReady, 4, 1U);
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegQueueReady, 4), 0ULL);

  // 3. Releasing `DrainAsync()` completes the reset and clears `Status` to `0`.
  backend->release_drain.set_value();
  reset_thread.join();
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegStatus, 4), 0ULL);
  EXPECT_EQ(backend->reset_gen.load(std::memory_order_acquire), 1ULL);
}

TEST(VirtioMmioTest, RejectsNonPowerOfTwoQueueNumAndOverflowingRingAddresses) {
  class FakeRingBackend final : public VirtioDeviceBackend {
   public:
    uint32_t DeviceId() const noexcept override { return 77U; }
    uint64_t DeviceFeatures() const noexcept override { return 0ULL; }
    std::span<const VirtqueueConfig> QueueConfigs() const noexcept override { return queues_; }
    uint64_t ReadConfig(uint64_t, uint8_t) const override { return 0ULL; }
    void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override {
      ++notify_count;
      VirtqChain chain;
      if (transport.PopAvail(queue_idx, chain)) {
        ++pop_succeeded;
      }
      if (transport.PushUsed(queue_idx, 0U, 128U)) {
        ++push_succeeded;
      }
    }

    std::array<VirtqueueConfig, 2> queues_ = {{
        VirtqueueConfig{.max_size = 65536U},
        VirtqueueConfig{.max_size = 32U},
    }};
    uint32_t notify_count = 0U;
    uint32_t pop_succeeded = 0U;
    uint32_t push_succeeded = 0U;
  };

  // Map guest DRAM at physical address `0ULL` so 64-bit address wraparound past
  // `UINT64_MAX` would visibly alias `[0, 64)` if unchecked.
  AddressSpace bus(0ULL, 64ULL * 1024ULL);
  Plic plic;
  auto backend_ptr = std::make_unique<FakeRingBackend>();
  FakeRingBackend* backend = backend_ptr.get();
  VirtioMmioDevice dev(bus, plic, 1U, std::move(backend_ptr));

  auto queue_size = [&](uint32_t qidx) {
    uint32_t sz = 0U;
    dev.WithLockedAccess([&](VirtioTransportAccess& access) { sz = access.QueueSize(qidx); });
    return sz;
  };

  // 1. VirtIO 1.2 §2.6 power-of-two and `<= 32768` enforcement on `QueueNum`.
  dev.Write(kVirtioQueueSel, 4, 0U);
  for (uint32_t bad_qnum : {3U, 6U, 0U, 65536U}) {
    dev.Write(kVirtioQueueNum, 4, bad_qnum);
    EXPECT_EQ(queue_size(0U), 0U);
  }

  dev.Write(kVirtioQueueNum, 4, 4U);
  EXPECT_EQ(queue_size(0U), 4U);

  for (uint32_t bad_qnum : {3U, 6U, 0U, 65536U}) {
    dev.Write(kVirtioQueueNum, 4, bad_qnum);
    EXPECT_EQ(queue_size(0U), 4U);
  }

  dev.Write(kVirtioQueueNum, 4, 16U);
  EXPECT_EQ(queue_size(0U), 16U);

  dev.Write(kVirtioQueueSel, 4, 1U);
  dev.Write(kVirtioQueueNum, 4, 64U);  // Exceeds queue 1 `max_size == 32`.
  EXPECT_EQ(queue_size(1U), 0U);
  dev.Write(kVirtioQueueNum, 4, 32U);
  EXPECT_EQ(queue_size(1U), 32U);

  // 2. Overflowing `QueueDriver` / `QueueDevice` near `UINT64_MAX` must fail
  //    safely without wrapping into physical address 0.
  constexpr uint64_t kNearMax1 = std::numeric_limits<uint64_t>::max() - 1ULL;
  constexpr uint64_t kNearMax4 = std::numeric_limits<uint64_t>::max() - 4ULL;
  constexpr uint64_t kNearMax6 = std::numeric_limits<uint64_t>::max() - 6ULL;

  std::memset(bus.DramHostPtr(0ULL, 64ULL), 0xA5, 64ULL);
  SetupVirtioV2Queue(dev, 4U, 0x1000ULL, kNearMax1, kNearMax1, /*queue_idx=*/0U);
  dev.Write(kVirtioQueueNotify, 4, 0U);

  EXPECT_EQ(backend->notify_count, 1U);
  EXPECT_EQ(backend->pop_succeeded, 0U);
  EXPECT_EQ(backend->push_succeeded, 0U);

  dev.WithLockedAccess([&](VirtioTransportAccess& access) {
    VirtqChain chain;
    EXPECT_FALSE(access.PopAvail(0U, chain));
    EXPECT_FALSE(access.PushUsed(0U, 0U, 128U));
  });

  // Also verify overflow at `+4` (`avail.ring[0]` / `used.ring[0]`) and `+4+4`.
  SetupVirtioV2Queue(dev, 4U, 0x1000ULL, kNearMax4, kNearMax4, /*queue_idx=*/0U);
  dev.Write(kVirtioQueueNotify, 4, 0U);
  EXPECT_EQ(backend->pop_succeeded, 0U);
  EXPECT_EQ(backend->push_succeeded, 0U);

  SetupVirtioV2Queue(dev, 4U, 0x1000ULL, kNearMax4, kNearMax6, /*queue_idx=*/0U);
  dev.WithLockedAccess(
      [&](VirtioTransportAccess& access) { EXPECT_FALSE(access.PushUsed(0U, 0U, 128U)); });

  const uint8_t* low_dram = bus.DramHostPtr(0ULL, 64ULL);
  ASSERT_NE(low_dram, nullptr);
  for (size_t i = 0U; i < 64ULL; ++i) {
    EXPECT_EQ(low_dram[i], 0xA5U);
  }
}

TEST(VirtioBlkAsyncTest, ConcurrentReadWriteFlushBarrierSmcAndPersistence) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 256ULL * 1024ULL);
  Plic plic;
  plic.Write(1ULL * 4ULL, 4, 1ULL);
  plic.Write(kPlicSEnableBase, 4, 1ULL << 1);
  plic.Write(kPlicSThreshold, 4, 0ULL);

  std::mutex smc_mu;
  std::vector<uint64_t> smc_pages;
  auto backend_ptr = std::make_unique<VirtioBlkBackend>();
  VirtioBlkBackend* backend = backend_ptr.get();
  VirtioMmioDevice blk(bus, plic, 1U, std::move(backend_ptr), [&](uint64_t page) {
    std::lock_guard<std::mutex> lock(smc_mu);
    smc_pages.push_back(page);
  });

  // Prepare a 32-sector (16 KiB) backing disk image file on disk.
  const auto tmp_path =
      std::filesystem::temp_directory_path() / "prism_rv_async_blk_concurrent_test.img";
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> zeros(32U * 512U, 0U);
    out.write(reinterpret_cast<const char*>(zeros.data()),
              static_cast<std::streamsize>(zeros.size()));
  }
  ASSERT_TRUE(backend->AttachImage(tmp_path.string()));

  AsyncIoPool pool(/*num_workers=*/4U);
  backend->AttachAsyncIo(&pool, &blk);

  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqBase = kDramBase + 0x4000ULL;
  constexpr uint64_t kDataBase = kDramBase + 0x8000ULL;
  constexpr uint64_t kStatusBase = kDramBase + 0x18000ULL;

  SetupVirtioV2Queue(blk, 64U, kDescPaddr, kAvailPaddr, kUsedPaddr);

  auto wait_used_idx = [&](uint16_t expected) -> bool {
    return prism::test::WaitUntil([&]() {
      return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kUsedPaddr + 2ULL, 2U)) == expected;
    });
  };

  // 1. Submit 16 concurrent sector writes followed immediately by a `FLUSH`
  //    barrier in a single `QueueNotify`.
  constexpr uint16_t kNumWrites = 16U;
  for (uint16_t i = 0U; i < kNumWrites; ++i) {
    const uint64_t req_paddr = kReqBase + static_cast<uint64_t>(i) * 32ULL;
    const uint64_t data_paddr = kDataBase + static_cast<uint64_t>(i) * 512ULL;
    const uint64_t status_paddr = kStatusBase + static_cast<uint64_t>(i) * 16ULL;

    WriteVirtioBlkReq(bus, req_paddr, kVirtioBlkTOut, static_cast<uint64_t>(i));
    std::memset(bus.DramHostPtr(data_paddr, 512U), static_cast<int>(0x30U + i), 512U);
    ASSERT_TRUE(bus.WritePhys(status_paddr, 1, 0xFFULL));

    const uint16_t d0 = static_cast<uint16_t>(i * 3U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 0U, req_paddr, 16U, kVirtqDescFlagNext, d0 + 1U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 1U, data_paddr, 512U, kVirtqDescFlagNext, d0 + 2U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 2U, status_paddr, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(i) * 2ULL, d0);
  }

  // Chain #16: `VIRTIO_BLK_T_FLUSH` barrier.
  const uint64_t flush_req_paddr = kReqBase + static_cast<uint64_t>(kNumWrites) * 32ULL;
  const uint64_t flush_status_paddr = kStatusBase + static_cast<uint64_t>(kNumWrites) * 16ULL;
  WriteVirtioBlkReq(bus, flush_req_paddr, VirtioBlkBackend::kReqFlush, 0ULL);
  ASSERT_TRUE(bus.WritePhys(flush_status_paddr, 1, 0xFFULL));
  const uint16_t flush_d0 = static_cast<uint16_t>(kNumWrites * 3U);
  WriteVirtqDesc(bus, kDescPaddr, flush_d0 + 0U, flush_req_paddr, 16U, kVirtqDescFlagNext,
                 flush_d0 + 1U);
  WriteVirtqDesc(bus, kDescPaddr, flush_d0 + 1U, flush_status_paddr, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(kNumWrites) * 2ULL, flush_d0);

  WriteDramU16(bus, kAvailPaddr + 2ULL, static_cast<uint16_t>(kNumWrites + 1U));
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  ASSERT_TRUE(wait_used_idx(static_cast<uint16_t>(kNumWrites + 1U)));
  EXPECT_TRUE(plic.SeipPending());
  for (uint16_t i = 0U; i <= kNumWrites; ++i) {
    EXPECT_EQ(ReadDramU8(bus, kStatusBase + static_cast<uint64_t>(i) * 16ULL), kVirtioBlkSOk);
  }

  // Verify persistence directly from the host file immediately after FLUSH completes.
  {
    std::ifstream in(tmp_path, std::ios::binary);
    std::vector<uint8_t> persisted(kNumWrites * 512U, 0U);
    in.read(reinterpret_cast<char*>(persisted.data()),
            static_cast<std::streamsize>(persisted.size()));
    for (uint16_t i = 0U; i < kNumWrites; ++i) {
      EXPECT_EQ(persisted[static_cast<size_t>(i) * 512U], static_cast<uint8_t>(0x30U + i));
      EXPECT_EQ(persisted[static_cast<size_t>(i) * 512U + 511U], static_cast<uint8_t>(0x30U + i));
    }
  }

  // 2. Async read into a code-marked guest page must trigger SMC invalidation.
  constexpr uint64_t kReadBuf = kDramBase + 0x20000ULL;
  constexpr uint64_t kReadReq = kDramBase + 0x22000ULL;
  constexpr uint64_t kReadStatus = kDramBase + 0x22100ULL;
  bus.MarkCodePage(kReadBuf);
  WriteVirtioBlkReq(bus, kReadReq, kVirtioBlkTIn, 7ULL);
  ASSERT_TRUE(bus.WritePhys(kReadStatus, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReadReq, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kReadBuf, 512U, kVirtqDescFlagNext | kVirtqDescFlagWrite, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kReadStatus, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(kNumWrites + 1U) * 2ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, static_cast<uint16_t>(kNumWrites + 2U));
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  ASSERT_TRUE(wait_used_idx(static_cast<uint16_t>(kNumWrites + 2U)));
  EXPECT_EQ(ReadDramU8(bus, kReadStatus), kVirtioBlkSOk);
  EXPECT_EQ(ReadDramU8(bus, kReadBuf + 0ULL), 0x37U);
  EXPECT_EQ(ReadDramU8(bus, kReadBuf + 511ULL), 0x37U);

  {
    std::lock_guard<std::mutex> lock(smc_mu);
    ASSERT_FALSE(smc_pages.empty());
    EXPECT_EQ(smc_pages.front(), kReadBuf);
  }

  backend->AttachAsyncIo(nullptr, nullptr);
  pool.Shutdown();
  std::filesystem::remove(tmp_path);
}

TEST(VirtioBlkAsyncTest, BackpressureRedrainWithTinyQueueDepth) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 128ULL * 1024ULL);
  Plic plic;

  auto backend_ptr = std::make_unique<VirtioBlkBackend>();
  VirtioBlkBackend* backend = backend_ptr.get();
  std::vector<uint8_t> image(16U * 512U, 0U);
  for (size_t s = 0U; s < 16U; ++s) {
    std::memset(image.data() + s * 512U, static_cast<int>(0xA0U + s), 512U);
  }
  backend->AttachMemoryImage(std::move(image));

  VirtioMmioDevice blk(bus, plic, 1U, std::move(backend_ptr));
  AsyncIoPool pool(/*num_workers=*/1U, /*max_queue_depth=*/1U);
  backend->AttachAsyncIo(&pool, &blk);

  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqBase = kDramBase + 0x3000ULL;
  constexpr uint64_t kDataBase = kDramBase + 0x4000ULL;
  constexpr uint64_t kStatusBase = kDramBase + 0x8000ULL;

  SetupVirtioV2Queue(blk, 32U, kDescPaddr, kAvailPaddr, kUsedPaddr);

  // Push 8 read chains at once onto a 1-slot bounded pool; `TryReserve()`
  // backpressure must keep remaining chains in `avail` and re-drain them cleanly.
  constexpr uint16_t kCount = 8U;
  for (uint16_t i = 0U; i < kCount; ++i) {
    const uint64_t req_paddr = kReqBase + static_cast<uint64_t>(i) * 32ULL;
    const uint64_t data_paddr = kDataBase + static_cast<uint64_t>(i) * 512ULL;
    const uint64_t status_paddr = kStatusBase + static_cast<uint64_t>(i) * 16ULL;

    WriteVirtioBlkReq(bus, req_paddr, kVirtioBlkTIn, static_cast<uint64_t>(i));
    ASSERT_TRUE(bus.WritePhys(status_paddr, 1, 0xFFULL));

    const uint16_t d0 = static_cast<uint16_t>(i * 3U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 0U, req_paddr, 16U, kVirtqDescFlagNext, d0 + 1U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 1U, data_paddr, 512U,
                   kVirtqDescFlagNext | kVirtqDescFlagWrite, d0 + 2U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 2U, status_paddr, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(i) * 2ULL, d0);
  }

  WriteDramU16(bus, kAvailPaddr + 2ULL, kCount);
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  ASSERT_TRUE(prism::test::WaitUntil([&]() {
    return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kUsedPaddr + 2ULL, 2U)) >= kCount;
  }));

  ASSERT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), kCount);
  for (uint16_t i = 0U; i < kCount; ++i) {
    EXPECT_EQ(ReadDramU8(bus, kStatusBase + static_cast<uint64_t>(i) * 16ULL), kVirtioBlkSOk);
    EXPECT_EQ(ReadDramU8(bus, kDataBase + static_cast<uint64_t>(i) * 512ULL),
              static_cast<uint8_t>(0xA0U + i));
  }

  backend->AttachAsyncIo(nullptr, nullptr);
  pool.Shutdown();
}

TEST(VirtioBlkAsyncTest, ResetUnderLoadDropsStaleCompletionsWithoutDeadlock) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 128ULL * 1024ULL);
  Plic plic;

  auto backend_ptr = std::make_unique<VirtioBlkBackend>();
  VirtioBlkBackend* backend = backend_ptr.get();
  backend->AttachMemoryImage(std::vector<uint8_t>(32U * 512U, 0x5BU));

  VirtioMmioDevice blk(bus, plic, 1U, std::move(backend_ptr));
  AsyncIoPool pool(/*num_workers=*/4U);
  backend->AttachAsyncIo(&pool, &blk);

  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqBase = kDramBase + 0x3000ULL;
  constexpr uint64_t kDataBase = kDramBase + 0x4000ULL;
  constexpr uint64_t kStatusBase = kDramBase + 0xC000ULL;

  SetupVirtioV2Queue(blk, 64U, kDescPaddr, kAvailPaddr, kUsedPaddr);

  // Blast 16 reads + a flush barrier and immediately issue guest `Status = 0`
  // reset mid-flight; reset must drain cleanly with zero deadlock.
  for (uint16_t i = 0U; i < 16U; ++i) {
    const uint64_t req_paddr = kReqBase + static_cast<uint64_t>(i) * 32ULL;
    const uint64_t data_paddr = kDataBase + static_cast<uint64_t>(i) * 512ULL;
    const uint64_t status_paddr = kStatusBase + static_cast<uint64_t>(i) * 16ULL;

    WriteVirtioBlkReq(bus, req_paddr, kVirtioBlkTIn, static_cast<uint64_t>(i));
    const uint16_t d0 = static_cast<uint16_t>(i * 3U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 0U, req_paddr, 16U, kVirtqDescFlagNext, d0 + 1U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 1U, data_paddr, 512U,
                   kVirtqDescFlagNext | kVirtqDescFlagWrite, d0 + 2U);
    WriteVirtqDesc(bus, kDescPaddr, d0 + 2U, status_paddr, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(i) * 2ULL, d0);
  }
  WriteDramU16(bus, kAvailPaddr + 2ULL, 16U);
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  // Immediately reset while workers are active.
  blk.Write(VirtioMmioDevice::kRegStatus, 4, 0ULL);
  EXPECT_EQ(blk.Read(VirtioMmioDevice::kRegStatus, 4), 0ULL);

  // Poison guest read buffers after reset returns and verify no stale worker
  // touches guest DRAM afterward.
  std::memset(bus.DramHostPtr(kDataBase, 16U * 512U), 0xCC, 16U * 512U);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  for (size_t off = 0U; off < 16U * 512U; off += 512U) {
    EXPECT_EQ(ReadDramU8(bus, kDataBase + off), 0xCCU);
  }

  // Re-initialize the queue and verify fresh post-reset async I/O succeeds cleanly.
  WriteDramU16(bus, kAvailPaddr + 2ULL, 0U);
  WriteDramU16(bus, kUsedPaddr + 2ULL, 0U);
  SetupVirtioV2Queue(blk, 16U, kDescPaddr, kAvailPaddr, kUsedPaddr);
  WriteVirtioBlkReq(bus, kReqBase, kVirtioBlkTIn, 0ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusBase, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqBase, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kDataBase, 512U, kVirtqDescFlagNext | kVirtqDescFlagWrite,
                 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusBase, 1U, kVirtqDescFlagWrite, 0U);
  WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 1U);
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  ASSERT_TRUE(prism::test::WaitUntil([&]() {
    return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kUsedPaddr + 2ULL, 2U)) >= 1U;
  }));

  ASSERT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), 1U);
  EXPECT_EQ(ReadDramU8(bus, kStatusBase), kVirtioBlkSOk);
  EXPECT_EQ(ReadDramU8(bus, kDataBase), 0x5BU);

  backend->AttachAsyncIo(nullptr, nullptr);
  pool.Shutdown();
}

TEST(DevicesTest, GuestBufferCapsPreventHostOomInConsoleBlkAndUart) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;

  // 1. VirtioConsoleBackend: huge unmapped TX descriptor (`len = 0xFFFF'FFFFU`) completes
  //    cleanly without host OOM, and valid TX chains exceeding `kMaxTxBytesPerChain`
  //    emit at most `kMaxTxBytesPerChain` bytes.
  {
    AddressSpace bus(kDramBase, 128ULL * 1024ULL);
    Plic plic;
    std::string tx_output;
    auto backend_ptr = std::make_unique<prism::VirtioConsoleBackend>(
        [&](uint8_t b) { tx_output.push_back(static_cast<char>(b)); });
    VirtioMmioDevice dev(bus, plic, 3U, std::move(backend_ptr));

    constexpr uint64_t kRxDesc = kDramBase + 0x0000ULL;
    constexpr uint64_t kRxAvail = kDramBase + 0x1000ULL;
    constexpr uint64_t kRxUsed = kDramBase + 0x2000ULL;
    constexpr uint64_t kTxDesc = kDramBase + 0x3000ULL;
    constexpr uint64_t kTxAvail = kDramBase + 0x4000ULL;
    constexpr uint64_t kTxUsed = kDramBase + 0x5000ULL;
    constexpr uint64_t kTxBuf = kDramBase + 0x10000ULL;

    SetupVirtioV2Queue(dev, 8U, kRxDesc, kRxAvail, kRxUsed, prism::VirtioConsoleBackend::kQueueRx);
    SetupVirtioV2Queue(dev, 8U, kTxDesc, kTxAvail, kTxUsed, prism::VirtioConsoleBackend::kQueueTx);

    // Chain 0: unmapped TX descriptor claiming 4 GiB completes cleanly without emitting bytes.
    WriteVirtqDesc(bus, kTxDesc, 0U, kDramBase + 0x20000ULL, 0xFFFF'FFFFU, 0U, 0U);
    WriteDramU16(bus, kTxAvail + 4ULL, 0U);
    WriteDramU16(bus, kTxAvail + 2ULL, 1U);
    dev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueTx);
    EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 1U);
    EXPECT_TRUE(tx_output.empty());

    // Chain 1: descriptor near end of DRAM claiming 4 GiB also fails DmaRead cleanly without OOM.
    WriteVirtqDesc(bus, kTxDesc, 1U, kDramBase + 128ULL * 1024ULL - 16ULL, 0xFFFF'FFFFU, 0U, 0U);
    WriteDramU16(bus, kTxAvail + 6ULL, 1U);
    WriteDramU16(bus, kTxAvail + 2ULL, 2U);
    dev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueTx);
    EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 2U);
    EXPECT_TRUE(tx_output.empty());

    // Chain 2: two valid 40 KiB descriptors (80 KiB total > 64 KiB cap) aliasing `kTxBuf`.
    std::memset(bus.DramHostPtr(kTxBuf, 40960U), 'X', 40960U);
    WriteVirtqDesc(bus, kTxDesc, 2U, kTxBuf, 40960U, kVirtqDescFlagNext, 3U);
    WriteVirtqDesc(bus, kTxDesc, 3U, kTxBuf, 40960U, 0U, 0U);
    WriteDramU16(bus, kTxAvail + 8ULL, 2U);
    WriteDramU16(bus, kTxAvail + 2ULL, 3U);
    dev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueTx);
    EXPECT_EQ(ReadDramU16(bus, kTxUsed + 2ULL), 3U);
    EXPECT_EQ(tx_output.size(), prism::VirtioConsoleBackend::kMaxTxBytesPerChain);
  }

  // 2. VirtioBlkBackend (sync & async): multi-descriptor chain aliasing DRAM to exceed
  //    `kMaxRequestBytes` (4 MiB) returns `kVirtioBlkSIoErr` without allocating > 4 MiB.
  {
    AddressSpace bus(kDramBase, 128ULL * 1024ULL);
    Plic plic;
    VirtioBlkTestRig rig(bus, plic);
    VirtioMmioDevice& blk = rig.dev;

    // 5 MiB disk image so disk bounds do not mask the 4 MiB per-request cap.
    rig.backend->AttachMemoryImage(std::vector<uint8_t>(5U * 1024U * 1024U, 0xABU));

    constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
    constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
    constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
    constexpr uint64_t kReqPaddr = kDramBase + 0x3000ULL;
    constexpr uint64_t kStatusPaddr = kDramBase + 0x4000ULL;
    constexpr uint64_t kDataPaddr = kDramBase + 0x10000ULL;  // 64 KiB buffer in upper half.

    SetupVirtioV2Queue(blk, 128U, kDescPaddr, kAvailPaddr, kUsedPaddr);

    constexpr uint16_t kDataDescs = 65U;  // 65 * 64 KiB = 4 MiB + 64 KiB > kMaxRequestBytes.
    static_assert(65U * 65536U > VirtioBlkBackend::kMaxRequestBytes);

    auto submit_oversized_blk = [&](uint32_t req_type, uint16_t avail_slot, uint16_t avail_idx) {
      WriteVirtioBlkReq(bus, kReqPaddr, req_type, 0ULL);
      ASSERT_TRUE(bus.WritePhys(kStatusPaddr, 1, 0xFFULL));
      std::memset(bus.DramHostPtr(kDataPaddr, 65536U), 0x11, 65536U);

      WriteVirtqDesc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
      const uint16_t data_flags = (req_type == kVirtioBlkTIn)
                                      ? (kVirtqDescFlagNext | kVirtqDescFlagWrite)
                                      : kVirtqDescFlagNext;
      for (uint16_t i = 0U; i < kDataDescs; ++i) {
        const uint16_t idx = static_cast<uint16_t>(1U + i);
        WriteVirtqDesc(bus, kDescPaddr, idx, kDataPaddr, 65536U, data_flags,
                       static_cast<uint16_t>(idx + 1U));
      }
      WriteVirtqDesc(bus, kDescPaddr, static_cast<uint16_t>(1U + kDataDescs), kStatusPaddr, 1U,
                     kVirtqDescFlagWrite, 0U);
      WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(avail_slot) * 2ULL, 0U);
      WriteDramU16(bus, kAvailPaddr + 2ULL, avail_idx);
      blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);
    };

    // Sync read & write.
    submit_oversized_blk(kVirtioBlkTIn, 0U, 1U);
    EXPECT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), 1U);
    EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSIoErr);
    EXPECT_EQ(ReadDramU8(bus, kDataPaddr), 0x11U);

    submit_oversized_blk(kVirtioBlkTOut, 1U, 2U);
    EXPECT_EQ(ReadDramU16(bus, kUsedPaddr + 2ULL), 2U);
    EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSIoErr);

    // Async read & write.
    AsyncIoPool pool(/*num_workers=*/2U);
    rig.backend->AttachAsyncIo(&pool, &blk);

    submit_oversized_blk(kVirtioBlkTIn, 2U, 3U);
    ASSERT_TRUE(prism::test::WaitUntil([&]() {
      return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kUsedPaddr + 2ULL, 2U)) >= 3U;
    }));
    EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSIoErr);
    EXPECT_EQ(ReadDramU8(bus, kDataPaddr), 0x11U);

    submit_oversized_blk(kVirtioBlkTOut, 3U, 4U);
    ASSERT_TRUE(prism::test::WaitUntil([&]() {
      return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kUsedPaddr + 2ULL, 2U)) >= 4U;
    }));
    EXPECT_EQ(ReadDramU8(bus, kStatusPaddr), kVirtioBlkSIoErr);

    rig.backend->AttachAsyncIo(nullptr, nullptr);
    pool.Shutdown();
  }

  // 3. Uart16550: RX FIFO is bounded at `kMaxRxFifoBytes` across both `MCR_LOOP` and `PushRxByte`.
  {
    Plic plic;
    Uart16550 uart(plic, Uart16550::kDefaultIrq);

    auto drain_count = [&]() {
      size_t count = 0U;
      while ((uart.Read(Uart16550::kRegLsr, 1) & Uart16550::kLsrDataReady) != 0ULL) {
        (void)uart.Read(Uart16550::kRegRbrThrDll, 1);
        ++count;
      }
      return count;
    };

    uart.Write(Uart16550::kRegMcr, 1, Uart16550::kMcrLoop);
    for (size_t i = 0U; i < Uart16550::kMaxRxFifoBytes + 512U; ++i) {
      uart.Write(Uart16550::kRegRbrThrDll, 1, static_cast<uint64_t>(i & 0xFFU));
    }
    EXPECT_EQ(drain_count(), Uart16550::kMaxRxFifoBytes);

    uart.Write(Uart16550::kRegMcr, 1, 0ULL);
    for (size_t i = 0U; i < Uart16550::kMaxRxFifoBytes + 512U; ++i) {
      uart.PushRxByte(static_cast<uint8_t>(i & 0xFFU));
    }
    EXPECT_EQ(drain_count(), Uart16550::kMaxRxFifoBytes);
  }
}

TEST(DevicesTest, VirtqChainBoundedScatterGatherPartitionAndOverflowGuards) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  constexpr size_t kDramSize = 64ULL * 1024ULL;
  AddressSpace bus(kDramBase, kDramSize);
  Plic plic;
  VirtioMmioDevice dev(bus, plic, 1U, std::make_unique<VirtioBlkBackend>());

  // 1. `Partition`: valid split, VirtIO 1.2 §2.7.5 ordering rejection, readable
  //    cap rejection, and writable saturation on `UINT32_MAX` descriptors.
  {
    VirtqChain valid{};
    valid.descs = {
        VirtqDesc{.addr = kDramBase, .len = 16U, .flags = 0U},
        VirtqDesc{.addr = kDramBase + 16ULL, .len = 32U, .flags = 0U},
        VirtqDesc{.addr = kDramBase + 64ULL, .len = 128U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kDramBase + 256ULL, .len = 256U, .flags = VirtqDesc::kFlagWrite},
    };
    prism::VirtqDescriptorPartition part{};
    ASSERT_TRUE(valid.Partition(64U, 512U, part));
    EXPECT_EQ(part.write_start, 2U);
    EXPECT_EQ(part.total_readable, 48U);
    EXPECT_EQ(part.total_writable, 384U);

    // Readable descriptor following a writable descriptor must be rejected.
    VirtqChain bad_order = valid;
    bad_order.descs.push_back(VirtqDesc{.addr = kDramBase, .len = 4U, .flags = 0U});
    EXPECT_FALSE(bad_order.Partition(1024U, 1024U, part));

    // Readable sum exceeding `max_readable_bytes` must be rejected without overflow.
    VirtqChain huge_read{};
    huge_read.descs = {
        VirtqDesc{.addr = kDramBase, .len = 0xFFFF'FFFFU, .flags = 0U},
        VirtqDesc{.addr = kDramBase, .len = 0xFFFF'FFFFU, .flags = 0U},
    };
    EXPECT_FALSE(huge_read.Partition(1024U, 1024U, part));
    EXPECT_FALSE(valid.Partition(47U, 512U, part));

    // Huge writable descriptors saturate cleanly at `max_writable_bytes`.
    VirtqChain huge_write{};
    huge_write.descs = {
        VirtqDesc{.addr = kDramBase, .len = 24U, .flags = 0U},
        VirtqDesc{.addr = kDramBase, .len = 0xFFFF'FFFFU, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kDramBase, .len = 0xFFFF'FFFFU, .flags = VirtqDesc::kFlagWrite},
    };
    ASSERT_TRUE(huge_write.Partition(64U, 4096U, part));
    EXPECT_EQ(part.write_start, 1U);
    EXPECT_EQ(part.total_readable, 24U);
    EXPECT_EQ(part.total_writable, 4096U);
  }

  // 2. `SumBytes` and `TotalWritableBytes`: direction mismatch, bounds, cap
  //    overflow, and valid summation.
  {
    VirtqChain chain{};
    chain.descs = {
        VirtqDesc{.addr = kDramBase, .len = 16U, .flags = 0U},
        VirtqDesc{.addr = kDramBase, .len = 512U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kDramBase, .len = 1024U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kDramBase, .len = 1U, .flags = VirtqDesc::kFlagWrite},
    };
    size_t total = 0U;
    ASSERT_TRUE(chain.SumBytes(1U, 3U, /*expect_writable=*/true, 2048U, total));
    EXPECT_EQ(total, 1536U);
    EXPECT_FALSE(chain.SumBytes(1U, 3U, /*expect_writable=*/false, 2048U, total));
    EXPECT_FALSE(chain.SumBytes(0U, 3U, /*expect_writable=*/true, 4096U, total));
    EXPECT_FALSE(chain.SumBytes(1U, 3U, /*expect_writable=*/true, 1535U, total));
    EXPECT_FALSE(chain.SumBytes(3U, 2U, /*expect_writable=*/true, 4096U, total));
    EXPECT_FALSE(chain.SumBytes(1U, 5U, /*expect_writable=*/true, 4096U, total));

    EXPECT_EQ(chain.TotalWritableBytes(0U), 1537U);
    EXPECT_EQ(chain.TotalWritableBytes(2U), 1025U);
    EXPECT_EQ(chain.TotalWritableBytes(10U), 0U);
  }

  // 3. `GatherReadable`, `StreamReadable`, `ScatterWritable`,
  //    `ScatterWritableSpans`, and `ScatterToDescs` via `WithLockedAccess`.
  dev.WithLockedAccess([&](VirtioTransportAccess& access) {
    constexpr uint64_t kSrcA = kDramBase + 0x0000ULL;
    constexpr uint64_t kSrcB = kDramBase + 0x2000ULL;
    constexpr uint64_t kDstA = kDramBase + 0x8000ULL;
    constexpr uint64_t kDstB = kDramBase + 0x9000ULL;
    constexpr uint64_t kUnmapped = kDramBase + kDramSize + 0x1000ULL;

    // Seed two source buffers: 5000 bytes at `kSrcA` (> 4 KiB chunk) and 1500 bytes at `kSrcB`.
    std::vector<uint8_t> expected_stream(6500U);
    for (size_t i = 0U; i < expected_stream.size(); ++i) {
      expected_stream[i] = static_cast<uint8_t>((i * 29U + 7U) & 0xFFU);
    }
    ASSERT_TRUE(access.DmaWrite(kSrcA, expected_stream.data(), 5000U));
    ASSERT_TRUE(access.DmaWrite(kSrcB, expected_stream.data() + 5000U, 1500U));

    // `GatherReadable`: multi-descriptor gather skipping zero-len & writable descs.
    VirtqChain gather_chain{};
    gather_chain.descs = {
        VirtqDesc{.addr = kSrcA, .len = 100U, .flags = 0U},
        VirtqDesc{.addr = kUnmapped, .len = 0U, .flags = 0U},
        VirtqDesc{.addr = kDstA, .len = 50U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kSrcB, .len = 200U, .flags = 0U},
    };
    std::vector<uint8_t> gathered = {0xFFU};
    ASSERT_TRUE(gather_chain.GatherReadable(access, gathered, 300U));
    ASSERT_EQ(gathered.size(), 300U);
    EXPECT_EQ(std::memcmp(gathered.data(), expected_stream.data(), 100U), 0);
    EXPECT_EQ(std::memcmp(gathered.data() + 100U, expected_stream.data() + 5000U, 200U), 0);

    // Cap violation clears `dst` and returns `false`.
    EXPECT_FALSE(gather_chain.GatherReadable(access, gathered, 299U));
    EXPECT_TRUE(gathered.empty());

    // DMA error clears `dst` and returns `false`.
    VirtqChain bad_dma_gather{};
    bad_dma_gather.descs = {
        VirtqDesc{.addr = kSrcA, .len = 16U, .flags = 0U},
        VirtqDesc{.addr = kUnmapped, .len = 16U, .flags = 0U},
    };
    gathered = {0xAAU, 0xBBU};
    EXPECT_FALSE(bad_dma_gather.GatherReadable(access, gathered, 64U));
    EXPECT_TRUE(gathered.empty());

    // `StreamReadable`: multi-chunk (> 4 KiB) across 2 descriptors.
    VirtqChain stream_chain{};
    stream_chain.descs = {
        VirtqDesc{.addr = kSrcA, .len = 5000U, .flags = 0U},
        VirtqDesc{.addr = kSrcB, .len = 1500U, .flags = 0U},
    };
    std::vector<uint8_t> streamed;
    size_t chunk_calls = 0U;
    bool dma_ok = false;
    const size_t n_full = stream_chain.StreamReadable(
        access, 16384U,
        [&](std::span<const uint8_t> chunk) {
          ++chunk_calls;
          streamed.insert(streamed.end(), chunk.begin(), chunk.end());
        },
        dma_ok);
    EXPECT_TRUE(dma_ok);
    EXPECT_EQ(n_full, expected_stream.size());
    EXPECT_GE(chunk_calls, 3U);  // 4096 + 904 + 1500.
    EXPECT_EQ(streamed, expected_stream);

    // `StreamReadable`: clean truncation at `max_bytes` with `dma_ok == true`.
    streamed.clear();
    const size_t n_trunc = stream_chain.StreamReadable(
        access, 4500U,
        [&](std::span<const uint8_t> chunk) {
          streamed.insert(streamed.end(), chunk.begin(), chunk.end());
        },
        dma_ok);
    EXPECT_TRUE(dma_ok);
    EXPECT_EQ(n_trunc, 4500U);
    EXPECT_EQ(std::memcmp(streamed.data(), expected_stream.data(), 4500U), 0);

    // `StreamReadable`: `UINT64_MAX` address-offset overflow guard (`dma_ok == false`).
    VirtqChain overflow_stream{};
    overflow_stream.descs = {
        VirtqDesc{.addr = std::numeric_limits<uint64_t>::max() - 4ULL, .len = 16U, .flags = 0U},
    };
    streamed.clear();
    const size_t n_overflow = overflow_stream.StreamReadable(
        access, 64U,
        [&](std::span<const uint8_t> chunk) {
          streamed.insert(streamed.end(), chunk.begin(), chunk.end());
        },
        dma_ok);
    EXPECT_FALSE(dma_ok);
    EXPECT_EQ(n_overflow, 0U);
    EXPECT_TRUE(streamed.empty());

    // `ScatterWritableSpans`: multi-span scatter crossing descriptor boundaries.
    const std::array<uint8_t, 12> hdr = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 20> body = {21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                                          31, 32, 33, 34, 35, 36, 37, 38, 39, 40};
    const std::array<std::span<const uint8_t>, 2> spans = {hdr, body};

    VirtqChain scatter_chain{};
    scatter_chain.descs = {
        VirtqDesc{.addr = kSrcA, .len = 64U, .flags = 0U},  // Readable (skipped).
        VirtqDesc{.addr = kDstA, .len = 10U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kUnmapped, .len = 0U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kDstB, .len = 22U, .flags = VirtqDesc::kFlagWrite},
    };
    size_t written = 0U;
    ASSERT_TRUE(scatter_chain.ScatterWritableSpans(access, spans, written));
    EXPECT_EQ(written, 32U);

    std::array<uint8_t, 10> out_a{};
    std::array<uint8_t, 22> out_b{};
    ASSERT_TRUE(access.DmaRead(kDstA, out_a.data(), out_a.size()));
    ASSERT_TRUE(access.DmaRead(kDstB, out_b.data(), out_b.size()));
    EXPECT_EQ(std::memcmp(out_a.data(), hdr.data(), 10U), 0);
    EXPECT_EQ(std::memcmp(out_b.data(), hdr.data() + 10U, 2U), 0);
    EXPECT_EQ(std::memcmp(out_b.data() + 2U, body.data(), 20U), 0);

    // Partial DMA failure reports exact `out_written` committed before error.
    VirtqChain partial_fail{};
    partial_fail.descs = {
        VirtqDesc{.addr = kDstA, .len = 8U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kUnmapped, .len = 16U, .flags = VirtqDesc::kFlagWrite},
    };
    EXPECT_FALSE(partial_fail.ScatterWritable(access, body, written));
    EXPECT_EQ(written, 8U);

    // `UINT64_MAX` address-offset overflow guard in `ScatterToDescs`.
    const std::array<VirtqDesc, 1> wrap_desc = {
        VirtqDesc{.addr = std::numeric_limits<uint64_t>::max() - 2ULL,
                  .len = 16U,
                  .flags = VirtqDesc::kFlagWrite},
    };
    EXPECT_FALSE(VirtqChain::ScatterToDescs(access, wrap_desc, hdr, written));
    EXPECT_EQ(written, 0U);

    // Valid standalone `ScatterToDescs`.
    const std::array<VirtqDesc, 2> good_descs = {
        VirtqDesc{.addr = kDstA + 64ULL, .len = 5U, .flags = VirtqDesc::kFlagWrite},
        VirtqDesc{.addr = kDstB + 64ULL, .len = 16U, .flags = VirtqDesc::kFlagWrite},
    };
    ASSERT_TRUE(VirtqChain::ScatterToDescs(access, good_descs, hdr, written));
    EXPECT_EQ(written, hdr.size());
  });

  // 4. `VirtioConsoleBackend::DrainRx` partial-DMA rollback preserves unsent
  //    bytes in exact FIFO order for the subsequent valid RX descriptor.
  {
    AddressSpace cbus(kDramBase, kDramSize);
    Plic cplic;
    auto console_ptr = std::make_unique<prism::VirtioConsoleBackend>();
    prism::VirtioConsoleBackend* console = console_ptr.get();
    VirtioMmioDevice cdev(cbus, cplic, 3U, std::move(console_ptr));

    constexpr uint64_t kRxDesc = kDramBase + 0x0000ULL;
    constexpr uint64_t kRxAvail = kDramBase + 0x1000ULL;
    constexpr uint64_t kRxUsed = kDramBase + 0x2000ULL;
    constexpr uint64_t kRxBuf1 = kDramBase + 0x4000ULL;
    constexpr uint64_t kRxBuf2 = kDramBase + 0x5000ULL;
    constexpr uint64_t kBadAddr = kDramBase + kDramSize + 0x1000ULL;

    SetupVirtioV2Queue(cdev, 8U, kRxDesc, kRxAvail, kRxUsed, prism::VirtioConsoleBackend::kQueueRx);

    // Queue "ABCDEFGH" into the console RX FIFO while no RX buffers are posted.
    cdev.WithLockedAccess([&](VirtioTransportAccess& access) {
      for (const char ch : std::string_view("ABCDEFGH")) {
        console->PushRxByte(static_cast<uint8_t>(ch), access);
      }
    });

    // Chain 0: 3 valid writable bytes followed by 5 unmapped bytes -> commits
    // strictly "ABC" and retains "DEFGH" at the front of `rx_buffer_`.
    WriteVirtqDesc(cbus, kRxDesc, 0U, kRxBuf1, 3U, kVirtqDescFlagNext | kVirtqDescFlagWrite, 1U);
    WriteVirtqDesc(cbus, kRxDesc, 1U, kBadAddr, 5U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(cbus, kRxAvail + 4ULL, 0U);
    WriteDramU16(cbus, kRxAvail + 2ULL, 1U);
    cdev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueRx);

    EXPECT_EQ(ReadDramU16(cbus, kRxUsed + 2ULL), 1U);
    EXPECT_EQ(ReadDramU32(cbus, kRxUsed + 8ULL), 3U);
    EXPECT_EQ(std::memcmp(cbus.DramHostPtr(kRxBuf1, 3U), "ABC", 3U), 0);

    // Chain 1: valid 8-byte buffer receives the remaining "DEFGH" intact.
    WriteVirtqDesc(cbus, kRxDesc, 2U, kRxBuf2, 8U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(cbus, kRxAvail + 6ULL, 2U);
    WriteDramU16(cbus, kRxAvail + 2ULL, 2U);
    cdev.Write(kVirtioQueueNotify, 4, prism::VirtioConsoleBackend::kQueueRx);

    EXPECT_EQ(ReadDramU16(cbus, kRxUsed + 2ULL), 2U);
    EXPECT_EQ(ReadDramU32(cbus, kRxUsed + 16ULL), 5U);
    EXPECT_EQ(std::memcmp(cbus.DramHostPtr(kRxBuf2, 5U), "DEFGH", 5U), 0);
  }
}

TEST(VirtioAsyncDispatcherTest, CapacityWatcherRedrainAndStaleResetGenDrop) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  constexpr size_t kDramSize = 128ULL * 1024ULL;

  // Minimal 2-queue test backend composing `VirtioAsyncDispatcher` as its last member.
  class DispatcherTestBackend final : public VirtioDeviceBackend {
   public:
    using PrepareHook = std::function<VirtioAsyncDispatcher::PreparedWork(
        uint32_t, const VirtqChain&, VirtioTransportAccess&, uint64_t)>;

    explicit DispatcherTestBackend(PrepareHook prepare_hook)
        : prepare_hook_(std::move(prepare_hook)) {}

    ~DispatcherTestBackend() override {
      dispatcher_.Detach([this]() { on_drained_calls.fetch_add(1U, std::memory_order_acq_rel); });
    }

    void Attach(AsyncIoPool* pool, VirtioMmioDevice* transport) {
      dispatcher_.Attach(
          pool, transport,
          [this](uint32_t queue_idx, VirtioTransportAccess& access) {
            DrainQueue(queue_idx, access);
          },
          [this]() { on_drained_calls.fetch_add(1U, std::memory_order_acq_rel); });
    }

    VirtioAsyncDispatcher& Dispatcher() noexcept { return dispatcher_; }

    uint32_t DeviceId() const noexcept override { return 99U; }
    uint64_t DeviceFeatures() const noexcept override { return 0ULL; }
    std::span<const VirtqueueConfig> QueueConfigs() const noexcept override { return queues_; }
    uint64_t ReadConfig(uint64_t, uint8_t) const override { return 0ULL; }

    void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override {
      DrainQueue(queue_idx, transport);
    }

    void OnReset() override { (void)dispatcher_.BeginReset(); }

    void DrainAsync() override {
      dispatcher_.Drain([this]() { on_drained_calls.fetch_add(1U, std::memory_order_acq_rel); });
    }

    std::atomic<uint32_t> on_drained_calls{0U};

   private:
    void DrainQueue(uint32_t queue_idx, VirtioTransportAccess& transport) {
      dispatcher_.DrainQueue(
          queue_idx, transport,
          [this, queue_idx](const VirtqChain& chain, VirtioTransportAccess& access, uint64_t gen) {
            return prepare_hook_(queue_idx, chain, access, gen);
          });
    }

    std::array<VirtqueueConfig, 2> queues_ = {{
        VirtqueueConfig{.max_size = 16U},
        VirtqueueConfig{.max_size = 16U},
    }};
    PrepareHook prepare_hook_;
    VirtioAsyncDispatcher dispatcher_{2U};
  };

  // 1. Backpressure capacity-watcher re-drain across both queues when a sibling
  //    saturates the shared pool while this backend has `in_flight_ == 0`.
  {
    AddressSpace bus(kDramBase, kDramSize);
    Plic plic;
    plic.Write(1ULL * 4ULL, 4, 1ULL);
    plic.Write(kPlicSEnableBase, 4, 1ULL << 1);
    plic.Write(kPlicSThreshold, 4, 0ULL);

    DispatcherTestBackend* backend = nullptr;
    auto backend_ptr = std::make_unique<DispatcherTestBackend>(
        [&](uint32_t queue_idx, const VirtqChain& chain, VirtioTransportAccess& /*access*/,
            uint64_t gen) -> VirtioAsyncDispatcher::PreparedWork {
          const uint64_t dst_addr = chain.descs[0].addr;
          const uint16_t head_idx = chain.head_idx;
          const uint8_t marker = static_cast<uint8_t>(0x40U + queue_idx * 0x10U + head_idx);
          return VirtioAsyncDispatcher::PreparedWork{
              .outcome = VirtioAsyncDispatcher::PrepareOutcome::SUBMIT,
              .inline_bytes_written = 0U,
              .worker_task =
                  [backend, gen, queue_idx, head_idx, dst_addr, marker]() {
                    backend->Dispatcher().CompleteOnTransport(
                        gen, queue_idx, head_idx, [&](VirtioTransportAccess& access) -> uint32_t {
                          return access.DmaWrite(dst_addr, &marker, 1U) ? 1U : 0U;
                        });
                  },
          };
        });
    backend = backend_ptr.get();
    VirtioMmioDevice dev(bus, plic, 1U, std::move(backend_ptr));

    AsyncIoPool pool(/*num_workers=*/1U, /*max_queue_depth=*/1U);
    backend->Attach(&pool, &dev);
    EXPECT_TRUE(backend->Dispatcher().IsAttached());

    constexpr uint64_t kQ0Desc = kDramBase + 0x0000ULL;
    constexpr uint64_t kQ0Avail = kDramBase + 0x1000ULL;
    constexpr uint64_t kQ0Used = kDramBase + 0x2000ULL;
    constexpr uint64_t kQ1Desc = kDramBase + 0x3000ULL;
    constexpr uint64_t kQ1Avail = kDramBase + 0x4000ULL;
    constexpr uint64_t kQ1Used = kDramBase + 0x5000ULL;
    constexpr uint64_t kBufBase = kDramBase + 0x6000ULL;

    SetupVirtioV2Queue(dev, 8U, kQ0Desc, kQ0Avail, kQ0Used, 0U);
    SetupVirtioV2Queue(dev, 8U, kQ1Desc, kQ1Avail, kQ1Used, 1U);

    // Saturate the 1-worker, 1-slot pool externally so `TryReserve()` fails
    // while `backend` has zero in-flight jobs of its own.
    std::promise<void> blocker_started;
    std::promise<void> release_blocker;
    ASSERT_TRUE(pool.TrySubmit([&]() {
      blocker_started.set_value();
      release_blocker.get_future().wait();
    }));
    ASSERT_EQ(blocker_started.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);
    ASSERT_TRUE(pool.TrySubmit([]() {}));
    EXPECT_FALSE(pool.TryReserve());

    // Post 2 chains on queue 0 and 1 chain on queue 1; both arm `pending_redrain_`.
    WriteVirtqDesc(bus, kQ0Desc, 0U, kBufBase + 0ULL, 1U, kVirtqDescFlagWrite, 0U);
    WriteVirtqDesc(bus, kQ0Desc, 1U, kBufBase + 16ULL, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kQ0Avail + 4ULL, 0U);
    WriteDramU16(bus, kQ0Avail + 6ULL, 1U);
    WriteDramU16(bus, kQ0Avail + 2ULL, 2U);

    WriteVirtqDesc(bus, kQ1Desc, 0U, kBufBase + 32ULL, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kQ1Avail + 4ULL, 0U);
    WriteDramU16(bus, kQ1Avail + 2ULL, 1U);

    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);
    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4, 1ULL);
    EXPECT_EQ(ReadDramU16(bus, kQ0Used + 2ULL), 0U);
    EXPECT_EQ(ReadDramU16(bus, kQ1Used + 2ULL), 0U);

    // Release sibling blocker -> pool capacity watcher re-drains both queues.
    release_blocker.set_value();
    ASSERT_TRUE(prism::test::WaitUntil([&]() {
      return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kQ0Used + 2ULL, 2U)) == 2U &&
             prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kQ1Used + 2ULL, 2U)) == 1U;
    }));

    EXPECT_EQ(ReadDramU8(bus, kBufBase + 0ULL), 0x40U);
    EXPECT_EQ(ReadDramU8(bus, kBufBase + 16ULL), 0x41U);
    EXPECT_EQ(ReadDramU8(bus, kBufBase + 32ULL), 0x50U);
    EXPECT_TRUE(plic.SeipPending());

    backend->Attach(nullptr, nullptr);
    EXPECT_FALSE(backend->Dispatcher().IsAttached());
    pool.Shutdown();
  }

  // 2. Stale `reset_gen_` drops both an in-flight `CompleteOnTransport` writeback
  //    and a queued pre-reset task before it even executes.
  {
    AddressSpace bus(kDramBase, kDramSize);
    Plic plic;
    plic.Write(1ULL * 4ULL, 4, 1ULL);
    plic.Write(kPlicSEnableBase, 4, 1ULL << 1);
    plic.Write(kPlicSThreshold, 4, 0ULL);

    std::promise<void> chain0_started;
    std::promise<void> allow_chain0_finish;
    std::atomic<uint32_t> writeback_calls{0U};
    std::atomic<uint32_t> chain1_task_calls{0U};

    DispatcherTestBackend* backend = nullptr;
    auto backend_ptr = std::make_unique<DispatcherTestBackend>(
        [&](uint32_t queue_idx, const VirtqChain& chain, VirtioTransportAccess& /*access*/,
            uint64_t gen) -> VirtioAsyncDispatcher::PreparedWork {
          const uint64_t dst_addr = chain.descs[0].addr;
          const uint16_t head_idx = chain.head_idx;
          return VirtioAsyncDispatcher::PreparedWork{
              .outcome = VirtioAsyncDispatcher::PrepareOutcome::SUBMIT,
              .inline_bytes_written = 0U,
              .worker_task =
                  [&, backend, gen, queue_idx, head_idx, dst_addr]() {
                    if (head_idx == 0U) {
                      chain0_started.set_value();
                      allow_chain0_finish.get_future().wait();
                    } else {
                      chain1_task_calls.fetch_add(1U, std::memory_order_acq_rel);
                    }

                    backend->Dispatcher().CompleteOnTransport(
                        gen, queue_idx, head_idx, [&](VirtioTransportAccess& access) -> uint32_t {
                          writeback_calls.fetch_add(1U, std::memory_order_acq_rel);
                          const uint8_t bad_byte = 0xEEU;
                          return access.DmaWrite(dst_addr, &bad_byte, 1U) ? 1U : 0U;
                        });
                  },
          };
        });
    backend = backend_ptr.get();
    VirtioMmioDevice dev(bus, plic, 1U, std::move(backend_ptr));

    AsyncIoPool pool(/*num_workers=*/1U, /*max_queue_depth=*/4U);
    backend->Attach(&pool, &dev);

    constexpr uint64_t kQ0Desc = kDramBase + 0x0000ULL;
    constexpr uint64_t kQ0Avail = kDramBase + 0x1000ULL;
    constexpr uint64_t kQ0Used = kDramBase + 0x2000ULL;
    constexpr uint64_t kBuf0 = kDramBase + 0x3000ULL;
    constexpr uint64_t kBuf1 = kDramBase + 0x3010ULL;

    ASSERT_TRUE(bus.WritePhys(kBuf0, 1, 0xAAULL));
    ASSERT_TRUE(bus.WritePhys(kBuf1, 1, 0xBBULL));
    SetupVirtioV2Queue(dev, 8U, kQ0Desc, kQ0Avail, kQ0Used, 0U);

    WriteVirtqDesc(bus, kQ0Desc, 0U, kBuf0, 1U, kVirtqDescFlagWrite, 0U);
    WriteVirtqDesc(bus, kQ0Desc, 1U, kBuf1, 1U, kVirtqDescFlagWrite, 0U);
    WriteDramU16(bus, kQ0Avail + 4ULL, 0U);
    WriteDramU16(bus, kQ0Avail + 6ULL, 1U);
    WriteDramU16(bus, kQ0Avail + 2ULL, 2U);

    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);
    ASSERT_EQ(chain0_started.get_future().wait_for(std::chrono::seconds(5)),
              std::future_status::ready);

    // Issue guest `Status = 0` reset while chain 0 is in-flight and chain 1 is queued.
    const uint64_t gen_before_reset = backend->Dispatcher().ResetGen();
    const uint32_t drained_before_reset = backend->on_drained_calls.load(std::memory_order_acquire);
    std::promise<void> reset_done;
    auto reset_done_fut = reset_done.get_future();
    std::thread reset_thread([&]() {
      dev.Write(VirtioMmioDevice::kRegStatus, 4, 0ULL);
      reset_done.set_value();
    });

    ASSERT_TRUE(prism::test::WaitUntil(
        [&]() { return backend->Dispatcher().ResetGen() > gen_before_reset; }));

    // Unblock chain 0; both chain 0's `CompleteOnTransport` and queued chain 1 must drop cleanly.
    allow_chain0_finish.set_value();
    ASSERT_EQ(reset_done_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    reset_thread.join();

    EXPECT_EQ(writeback_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(chain1_task_calls.load(std::memory_order_acquire), 0U);
    EXPECT_EQ(ReadDramU16(bus, kQ0Used + 2ULL), 0U);
    EXPECT_EQ(ReadDramU8(bus, kBuf0), 0xAAU);
    EXPECT_EQ(ReadDramU8(bus, kBuf1), 0xBBU);
    EXPECT_FALSE(plic.SeipPending());
    EXPECT_EQ(backend->on_drained_calls.load(std::memory_order_acquire), drained_before_reset + 1U);

    backend->Attach(nullptr, nullptr);
    pool.Shutdown();
  }
}

TEST(VirtioBlkAsyncTest, FlushBarrierResetWithQueuedWritesWakesWithoutDeadlock) {
  constexpr uint64_t kDramBase = 0x8000'0000ULL;
  AddressSpace bus(kDramBase, 128ULL * 1024ULL);
  Plic plic;

  auto backend_ptr = std::make_unique<VirtioBlkBackend>();
  VirtioBlkBackend* backend = backend_ptr.get();
  backend->AttachMemoryImage(std::vector<uint8_t>(32U * 512U, 0x11U));

  VirtioMmioDevice blk(bus, plic, 1U, std::move(backend_ptr));
  AsyncIoPool pool(/*num_workers=*/4U, /*max_queue_depth=*/64U);
  backend->AttachAsyncIo(&pool, &blk);

  constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
  constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
  constexpr uint64_t kReqBase = kDramBase + 0x3000ULL;
  constexpr uint64_t kDataBase = kDramBase + 0x4000ULL;
  constexpr uint64_t kStatusBase = kDramBase + 0xC000ULL;

  // Repeatedly enqueue interleaved `kReqOut` writes and `VIRTIO_BLK_T_FLUSH`
  // barriers, then immediately reset mid-flight. Locking `flush_mu_` around
  // `flush_cv_.notify_all()` in `OnReset()` guarantees prompt wakeup with zero
  // deadlock even when queued writes take `VirtioAsyncDispatcher`'s early abort.
  constexpr uint32_t kRounds = 24U;
  for (uint32_t round = 0U; round < kRounds; ++round) {
    WriteDramU16(bus, kAvailPaddr + 2ULL, 0U);
    WriteDramU16(bus, kUsedPaddr + 2ULL, 0U);
    SetupVirtioV2Queue(blk, 64U, kDescPaddr, kAvailPaddr, kUsedPaddr);

    uint16_t avail_count = 0U;
    uint16_t next_desc = 0U;
    for (uint16_t i = 0U; i < 8U; ++i) {
      const uint64_t req_paddr = kReqBase + static_cast<uint64_t>(avail_count) * 32ULL;
      const uint64_t data_paddr = kDataBase + static_cast<uint64_t>(i) * 512ULL;
      const uint64_t status_paddr = kStatusBase + static_cast<uint64_t>(avail_count) * 16ULL;

      WriteVirtioBlkReq(bus, req_paddr, kVirtioBlkTOut, static_cast<uint64_t>(i));
      std::memset(bus.DramHostPtr(data_paddr, 512U), static_cast<int>(0x20U + round), 512U);
      WriteVirtqDesc(bus, kDescPaddr, next_desc + 0U, req_paddr, 16U, kVirtqDescFlagNext,
                     next_desc + 1U);
      WriteVirtqDesc(bus, kDescPaddr, next_desc + 1U, data_paddr, 512U, kVirtqDescFlagNext,
                     next_desc + 2U);
      WriteVirtqDesc(bus, kDescPaddr, next_desc + 2U, status_paddr, 1U, kVirtqDescFlagWrite, 0U);
      WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(avail_count) * 2ULL, next_desc);
      next_desc += 3U;
      ++avail_count;

      // Interleave a `VIRTIO_BLK_T_FLUSH` barrier after every 2 writes.
      if ((i & 1U) == 1U) {
        const uint64_t flush_req = kReqBase + static_cast<uint64_t>(avail_count) * 32ULL;
        const uint64_t flush_status = kStatusBase + static_cast<uint64_t>(avail_count) * 16ULL;
        WriteVirtioBlkReq(bus, flush_req, VirtioBlkBackend::kReqFlush, 0ULL);
        WriteVirtqDesc(bus, kDescPaddr, next_desc + 0U, flush_req, 16U, kVirtqDescFlagNext,
                       next_desc + 1U);
        WriteVirtqDesc(bus, kDescPaddr, next_desc + 1U, flush_status, 1U, kVirtqDescFlagWrite, 0U);
        WriteDramU16(bus, kAvailPaddr + 4ULL + static_cast<uint64_t>(avail_count) * 2ULL,
                     next_desc);
        next_desc += 2U;
        ++avail_count;
      }
    }

    WriteDramU16(bus, kAvailPaddr + 2ULL, avail_count);
    blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

    // Issue guest `Status = 0` reset and assert it returns promptly (no deadlock).
    std::promise<void> reset_done;
    auto reset_fut = reset_done.get_future();
    std::thread reset_thread([&]() {
      blk.Write(VirtioMmioDevice::kRegStatus, 4, 0ULL);
      reset_done.set_value();
    });
    ASSERT_EQ(reset_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    reset_thread.join();
    EXPECT_EQ(blk.Read(VirtioMmioDevice::kRegStatus, 4), 0ULL);
  }

  // Verify post-reset `kReqOut` + `VIRTIO_BLK_T_FLUSH` still completes cleanly
  // (confirming `active_write_seqs_` was properly cleared by `on_drained`).
  WriteDramU16(bus, kAvailPaddr + 2ULL, 0U);
  WriteDramU16(bus, kUsedPaddr + 2ULL, 0U);
  SetupVirtioV2Queue(blk, 16U, kDescPaddr, kAvailPaddr, kUsedPaddr);

  WriteVirtioBlkReq(bus, kReqBase, kVirtioBlkTOut, 0ULL);
  std::memset(bus.DramHostPtr(kDataBase, 512U), 0x7DU, 512U);
  ASSERT_TRUE(bus.WritePhys(kStatusBase, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 0U, kReqBase, 16U, kVirtqDescFlagNext, 1U);
  WriteVirtqDesc(bus, kDescPaddr, 1U, kDataBase, 512U, kVirtqDescFlagNext, 2U);
  WriteVirtqDesc(bus, kDescPaddr, 2U, kStatusBase, 1U, kVirtqDescFlagWrite, 0U);

  WriteVirtioBlkReq(bus, kReqBase + 32ULL, VirtioBlkBackend::kReqFlush, 0ULL);
  ASSERT_TRUE(bus.WritePhys(kStatusBase + 16ULL, 1, 0xFFULL));
  WriteVirtqDesc(bus, kDescPaddr, 3U, kReqBase + 32ULL, 16U, kVirtqDescFlagNext, 4U);
  WriteVirtqDesc(bus, kDescPaddr, 4U, kStatusBase + 16ULL, 1U, kVirtqDescFlagWrite, 0U);

  WriteDramU16(bus, kAvailPaddr + 4ULL, 0U);
  WriteDramU16(bus, kAvailPaddr + 6ULL, 3U);
  WriteDramU16(bus, kAvailPaddr + 2ULL, 2U);
  blk.Write(VirtioMmioDevice::kRegQueueNotify, 4, 0ULL);

  ASSERT_TRUE(prism::test::WaitUntil([&]() {
    return prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kUsedPaddr + 2ULL, 2U)) == 2U;
  }));
  EXPECT_EQ(ReadDramU8(bus, kStatusBase), kVirtioBlkSOk);
  EXPECT_EQ(ReadDramU8(bus, kStatusBase + 16ULL), kVirtioBlkSOk);

  backend->AttachAsyncIo(nullptr, nullptr);
  pool.Shutdown();
}

}  // namespace
