// =============================================================================
// tests/unit/test_devices.cpp — Unit Tests for CLINT, PLIC, UART16550, VirtIO
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "devices/clint.hpp"
#include "devices/plic.hpp"
#include "devices/uart16550.hpp"
#include "devices/virtio_blk.hpp"
#include "mmu/address_space.hpp"

namespace {

using prism::AddressSpace;
using prism::Clint;
using prism::kPageMask;
using prism::kPageSize;
using prism::Plic;
using prism::Uart16550;
using prism::VirtioBlk;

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

constexpr uint32_t kVirtioBlkTIn = 0U;
constexpr uint32_t kVirtioBlkTOut = 1U;
constexpr uint32_t kVirtioBlkTFlush = 4U;

constexpr uint8_t kVirtioBlkSOk = 0U;
constexpr uint8_t kVirtioBlkSIoErr = 1U;
constexpr uint8_t kVirtioBlkSUnsupp = 2U;

void write_dram_u16(AddressSpace& bus, uint64_t paddr, uint16_t v) {
    ASSERT_TRUE(bus.write_phys(paddr, 2, v));
}

void write_dram_u32(AddressSpace& bus, uint64_t paddr, uint32_t v) {
    ASSERT_TRUE(bus.write_phys(paddr, 4, v));
}

void write_dram_u64(AddressSpace& bus, uint64_t paddr, uint64_t v) {
    ASSERT_TRUE(bus.write_phys(paddr, 8, v));
}

uint16_t read_dram_u16(AddressSpace& bus, uint64_t paddr) {
    uint64_t out = 0;
    EXPECT_TRUE(bus.read_phys(paddr, 2, out));
    return static_cast<uint16_t>(out);
}

uint32_t read_dram_u32(AddressSpace& bus, uint64_t paddr) {
    uint64_t out = 0;
    EXPECT_TRUE(bus.read_phys(paddr, 4, out));
    return static_cast<uint32_t>(out);
}

uint8_t read_dram_u8(AddressSpace& bus, uint64_t paddr) {
    uint64_t out = 0;
    EXPECT_TRUE(bus.read_phys(paddr, 1, out));
    return static_cast<uint8_t>(out);
}

void write_virtq_desc(AddressSpace& bus, uint64_t desc_table, uint16_t idx, uint64_t addr,
                      uint32_t len, uint16_t flags, uint16_t next) {
    const uint64_t base = desc_table + static_cast<uint64_t>(idx) * 16ULL;
    write_dram_u64(bus, base + 0ULL, addr);
    write_dram_u32(bus, base + 8ULL, len);
    write_dram_u16(bus, base + 12ULL, flags);
    write_dram_u16(bus, base + 14ULL, next);
}

void write_virtio_blk_req(AddressSpace& bus, uint64_t paddr, uint32_t type, uint64_t sector) {
    write_dram_u32(bus, paddr + 0ULL, type);
    write_dram_u32(bus, paddr + 4ULL, 0U);
    write_dram_u64(bus, paddr + 8ULL, sector);
}

void setup_virtio_v2_queue(VirtioBlk& dev, uint32_t queue_num, uint64_t desc_paddr,
                           uint64_t avail_paddr, uint64_t used_paddr) {
    dev.write(kVirtioStatus, 4, 0U);
    uint32_t status = kVirtioStatusAcknowledge | kVirtioStatusDriver;
    dev.write(kVirtioStatus, 4, status);

    dev.write(kVirtioDeviceFeaturesSel, 4, 0U);
    const uint32_t feat_lo = static_cast<uint32_t>(dev.read(kVirtioDeviceFeatures, 4));
    dev.write(kVirtioDriverFeaturesSel, 4, 0U);
    dev.write(kVirtioDriverFeatures, 4, feat_lo);

    dev.write(kVirtioDeviceFeaturesSel, 4, 1U);
    const uint32_t feat_hi = static_cast<uint32_t>(dev.read(kVirtioDeviceFeatures, 4));
    EXPECT_NE(feat_hi & 1U, 0U);
    dev.write(kVirtioDriverFeaturesSel, 4, 1U);
    dev.write(kVirtioDriverFeatures, 4, feat_hi & 1U);

    status |= kVirtioStatusFeaturesOk;
    dev.write(kVirtioStatus, 4, status);
    ASSERT_NE(dev.read(kVirtioStatus, 4) & kVirtioStatusFeaturesOk, 0ULL);

    dev.write(kVirtioQueueSel, 4, 0U);
    ASSERT_GE(dev.read(kVirtioQueueNumMax, 4), queue_num);
    dev.write(kVirtioQueueNum, 4, queue_num);

    dev.write(kVirtioQueueDescLow, 4, static_cast<uint32_t>(desc_paddr));
    dev.write(kVirtioQueueDescHigh, 4, static_cast<uint32_t>(desc_paddr >> 32));
    dev.write(kVirtioQueueDriverLow, 4, static_cast<uint32_t>(avail_paddr));
    dev.write(kVirtioQueueDriverHigh, 4, static_cast<uint32_t>(avail_paddr >> 32));
    dev.write(kVirtioQueueDeviceLow, 4, static_cast<uint32_t>(used_paddr));
    dev.write(kVirtioQueueDeviceHigh, 4, static_cast<uint32_t>(used_paddr >> 32));
    dev.write(kVirtioQueueReady, 4, 1U);

    status |= kVirtioStatusDriverOk;
    dev.write(kVirtioStatus, 4, status);
}

TEST(DevicesTest, ClintTimerAndSoftwareInterrupts) {
    Clint clint;

    // On reset, `mtime == 0` and `mtimecmp == UINT64_MAX` so MTIP does not fire.
    EXPECT_EQ(clint.mtime(), 0ULL);
    EXPECT_FALSE(clint.mtip_pending());
    EXPECT_FALSE(clint.msip_pending());

    // `msip[0]` only uses bit 0.
    clint.write(0x0000ULL, 4, 1ULL);
    EXPECT_TRUE(clint.msip_pending());
    EXPECT_EQ(clint.read(0x0000ULL, 4), 1ULL);

    clint.write(0x0000ULL, 4, 0xFFFF'FFFEULL);
    EXPECT_FALSE(clint.msip_pending());
    EXPECT_EQ(clint.read(0x0000ULL, 4), 0ULL);

    clint.write(0x0000ULL, 4, 0x3ULL);
    EXPECT_TRUE(clint.msip_pending());
    EXPECT_EQ(clint.read(0x0000ULL, 4), 1ULL);
    clint.write(0x0000ULL, 4, 0ULL);
    EXPECT_FALSE(clint.msip_pending());

    // 64-bit `mtimecmp[0]` and `advance_ticks`.
    clint.write(0x4000ULL, 8, 100ULL);
    EXPECT_EQ(clint.read(0x4000ULL, 8), 100ULL);

    clint.advance_ticks(99ULL);
    EXPECT_EQ(clint.mtime(), 99ULL);
    EXPECT_FALSE(clint.mtip_pending());

    clint.advance_ticks(1ULL);
    EXPECT_EQ(clint.mtime(), 100ULL);
    EXPECT_TRUE(clint.mtip_pending());

    // Writing a higher `mtimecmp` clears `mtip_pending()`.
    clint.write(0x4000ULL, 8, 200ULL);
    EXPECT_FALSE(clint.mtip_pending());

    // Split 32-bit lo/hi accesses for both `mtimecmp` and `mtime`.
    clint.write(0x4004ULL, 4, 0x0000'0001ULL);
    clint.write(0x4000ULL, 4, 0x0000'0010ULL);
    EXPECT_EQ(clint.read(0x4000ULL, 8), 0x0000'0001'0000'0010ULL);
    EXPECT_EQ(clint.read(0x4000ULL, 4), 0x0000'0010ULL);
    EXPECT_EQ(clint.read(0x4004ULL, 4), 0x0000'0001ULL);

    clint.write(0xBFF8ULL, 4, 0x0000'000FULL);
    clint.write(0xBFFCULL, 4, 0x0000'0001ULL);
    EXPECT_EQ(clint.mtime(), 0x0000'0001'0000'000FULL);
    EXPECT_EQ(clint.read(0xBFF8ULL, 4), 0x0000'000FULL);
    EXPECT_EQ(clint.read(0xBFFCULL, 4), 0x0000'0001ULL);
    EXPECT_FALSE(clint.mtip_pending());

    clint.advance_ticks(1ULL);
    EXPECT_EQ(clint.mtime(), 0x0000'0001'0000'0010ULL);
    EXPECT_TRUE(clint.mtip_pending());
}

TEST(DevicesTest, PlicPriorityThresholdClaimCompleteAndLevelReassert) {
    Plic plic;

    // IRQ 0 priority is hardwired to 0.
    plic.write(0x0000ULL, 4, 7ULL);
    EXPECT_EQ(plic.read(0x0000ULL, 4), 0ULL);

    // Enable IRQ 10 in S-mode context 1 (`xv6` layout) with priority 1, threshold 0.
    plic.write(10ULL * 4ULL, 4, 1ULL);
    plic.write(kPlicSEnableBase, 4, 1ULL << 10);
    plic.write(kPlicSThreshold, 4, 0ULL);
    EXPECT_FALSE(plic.meip_pending());
    EXPECT_FALSE(plic.seip_pending());

    // Raise IRQ 10 -> `seip_pending() == true`.
    plic.set_irq(10U, true);
    EXPECT_TRUE(plic.seip_pending());
    EXPECT_FALSE(plic.meip_pending());
    EXPECT_EQ(plic.read(kPlicPendingBase, 4) & (1ULL << 10), 1ULL << 10);

    // Reading S-context `CLAIM` returns 10 and clears pending while in-flight.
    EXPECT_EQ(plic.read(kPlicSClaim, 4), 10ULL);
    EXPECT_EQ(plic.read(kPlicPendingBase, 4) & (1ULL << 10), 0ULL);
    EXPECT_FALSE(plic.seip_pending());
    EXPECT_EQ(plic.read(kPlicSClaim, 4), 0ULL);

    // Writing `10` to `COMPLETE` while line is still asserted re-latches pending.
    plic.write(kPlicSClaim, 4, 10ULL);
    EXPECT_TRUE(plic.seip_pending());
    EXPECT_EQ(plic.read(kPlicPendingBase, 4) & (1ULL << 10), 1ULL << 10);

    // Claim, lower line, then complete -> stays de-asserted.
    EXPECT_EQ(plic.read(kPlicSClaim, 4), 10ULL);
    plic.set_irq(10U, false);
    plic.write(kPlicSClaim, 4, 10ULL);
    EXPECT_FALSE(plic.seip_pending());
    EXPECT_EQ(plic.read(kPlicPendingBase, 4) & (1ULL << 10), 0ULL);

    // Priority ordering, lowest-IRQ tie-breaking, and threshold filtering in M-mode context 0.
    plic.write(1ULL * 4ULL, 4, 3ULL);
    plic.write(2ULL * 4ULL, 4, 5ULL);
    plic.write(5ULL * 4ULL, 4, 5ULL);
    plic.write(kPlicMEnableBase, 4, (1ULL << 1) | (1ULL << 2) | (1ULL << 5));
    plic.write(kPlicMThreshold, 4, 0ULL);

    plic.set_irq(1U, true);
    plic.set_irq(2U, true);
    plic.set_irq(5U, true);
    EXPECT_TRUE(plic.meip_pending());

    EXPECT_EQ(plic.read(kPlicMClaim, 4), 2ULL);  // Priority 5, lowest ID between 2 and 5.
    EXPECT_EQ(plic.read(kPlicMClaim, 4), 5ULL);  // Priority 5.

    // Threshold == 3 blocks priority 3 (IRQ 1).
    plic.write(kPlicMThreshold, 4, 3ULL);
    EXPECT_FALSE(plic.meip_pending());
    EXPECT_EQ(plic.read(kPlicMClaim, 4), 0ULL);

    plic.write(kPlicMThreshold, 4, 2ULL);
    EXPECT_TRUE(plic.meip_pending());
    EXPECT_EQ(plic.read(kPlicMClaim, 4), 1ULL);
    EXPECT_FALSE(plic.meip_pending());

    plic.set_irq(1U, false);
    plic.set_irq(2U, false);
    plic.set_irq(5U, false);
    plic.write(kPlicMClaim, 4, 2ULL);
    plic.write(kPlicMClaim, 4, 5ULL);
    plic.write(kPlicMClaim, 4, 1ULL);
    EXPECT_FALSE(plic.meip_pending());
}

TEST(DevicesTest, Uart16550TxCallbackThreIrqRxFifoAndDlab) {
    Plic plic;
    plic.write(10ULL * 4ULL, 4, 1ULL);
    plic.write(kPlicSEnableBase, 4, 1ULL << 10);
    plic.write(kPlicSThreshold, 4, 0ULL);

    Uart16550 uart(plic, 10U);
    std::vector<uint8_t> tx_bytes;
    uart.set_tx_callback([&](uint8_t byte) { tx_bytes.push_back(byte); });

    // Initial LSR has THRE | TEMT (0x60) and DR == 0.
    EXPECT_EQ(uart.read(5ULL, 1), 0x60ULL);
    EXPECT_EQ(uart.read(2ULL, 1), 0x01ULL);

    // DLAB == 1 switches +0/+1 to DLL/DLM without affecting IER or THR.
    uart.write(3ULL, 1, 0x80ULL);
    uart.write(0ULL, 1, 0x03ULL);
    uart.write(1ULL, 1, 0x00ULL);
    EXPECT_EQ(uart.read(0ULL, 1), 0x03ULL);
    EXPECT_EQ(uart.read(1ULL, 1), 0x00ULL);
    uart.write(3ULL, 1, 0x03ULL);  // 8N1, DLAB = 0.

    // Scratchpad R/W.
    uart.write(7ULL, 1, 0xA5ULL);
    EXPECT_EQ(uart.read(7ULL, 1), 0xA5ULL);

    // Enable FIFO + RX/TX interrupts (mirrors `xv6` `uartinit()`).
    uart.write(2ULL, 1, 0x07ULL);
    uart.write(1ULL, 1, 0x03ULL);
    EXPECT_TRUE(plic.seip_pending());

    // Reading IIR reports THRE (0xC2 with FIFO enabled) and clears `thre_ip_`.
    EXPECT_EQ(plic.read(kPlicSClaim, 4), 10ULL);
    EXPECT_EQ(uart.read(2ULL, 1), 0xC2ULL);
    EXPECT_EQ(uart.read(2ULL, 1), 0xC1ULL);
    plic.write(kPlicSClaim, 4, 10ULL);
    EXPECT_FALSE(plic.seip_pending());

    // Writing THR invokes TX callback and raises TX-empty interrupt.
    uart.write(0ULL, 1, 'H');
    ASSERT_EQ(tx_bytes.size(), 1U);
    EXPECT_EQ(tx_bytes[0], static_cast<uint8_t>('H'));
    EXPECT_TRUE(plic.seip_pending());

    EXPECT_EQ(plic.read(kPlicSClaim, 4), 10ULL);
    EXPECT_EQ(uart.read(2ULL, 1), 0xC2ULL);
    plic.write(kPlicSClaim, 4, 10ULL);
    EXPECT_FALSE(plic.seip_pending());

    // `push_rx_byte` sets LSR.DR, raises IRQ 10, and reading RBR returns the byte.
    uart.push_rx_byte('x');
    uart.push_rx_byte('y');
    EXPECT_EQ(uart.read(5ULL, 1) & 0x01ULL, 0x01ULL);
    EXPECT_TRUE(plic.seip_pending());
    EXPECT_EQ(uart.read(2ULL, 1), 0xC4ULL);  // RX Data Available (0x04) | FIFO (0xC0).

    EXPECT_EQ(plic.read(kPlicSClaim, 4), 10ULL);
    EXPECT_EQ(uart.read(0ULL, 1), static_cast<uint64_t>('x'));
    EXPECT_EQ(uart.read(5ULL, 1) & 0x01ULL, 0x01ULL);

    // Complete while `'y'` is still in RX FIFO -> level-triggered re-assertion.
    plic.write(kPlicSClaim, 4, 10ULL);
    EXPECT_TRUE(plic.seip_pending());

    EXPECT_EQ(plic.read(kPlicSClaim, 4), 10ULL);
    EXPECT_EQ(uart.read(0ULL, 1), static_cast<uint64_t>('y'));
    EXPECT_EQ(uart.read(5ULL, 1) & 0x01ULL, 0x00ULL);
    EXPECT_EQ(uart.read(2ULL, 1), 0xC1ULL);
    plic.write(kPlicSClaim, 4, 10ULL);
    EXPECT_FALSE(plic.seip_pending());
}

TEST(DevicesTest, VirtioBlkMmioV2HandshakeSectorRoundTripAndCodePageHook) {
    constexpr uint64_t kDramBase = 0x8000'0000ULL;
    constexpr size_t kDramSize = 128ULL * 1024ULL;
    AddressSpace bus(kDramBase, kDramSize);

    Plic plic;
    plic.write(1ULL * 4ULL, 4, 1ULL);
    plic.write(kPlicSEnableBase, 4, 1ULL << 1);
    plic.write(kPlicSThreshold, 4, 0ULL);

    std::vector<uint64_t> invalidated_code_pages;
    VirtioBlk blk(bus, plic, 1U,
                  [&](uint64_t page_paddr) { invalidated_code_pages.push_back(page_paddr); });
    blk.attach_memory_image(std::vector<uint8_t>(64ULL * 1024ULL, 0U));

    // Verify VirtIO-MMIO v2 identity and disk capacity registers.
    EXPECT_EQ(blk.read(kVirtioMagicValue, 4), 0x74726976ULL);
    EXPECT_EQ(blk.read(kVirtioVersion, 4), 2ULL);
    EXPECT_EQ(blk.read(kVirtioDeviceId, 4), 2ULL);
    EXPECT_EQ(blk.read(kVirtioVendorId, 4), 0x554D4551ULL);
    EXPECT_EQ(blk.read(kVirtioConfigGen, 4), 0ULL);
    EXPECT_EQ(blk.read(kVirtioConfigCapacity, 8), (64ULL * 1024ULL) / 512ULL);

    constexpr uint32_t kQueueNum = 8U;
    constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
    constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
    constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
    constexpr uint64_t kReqPaddr = kDramBase + 0x3000ULL;
    constexpr uint64_t kWriteBufPaddr = kDramBase + 0x4000ULL;
    constexpr uint64_t kReadBufPaddr = kDramBase + 0x5000ULL;
    constexpr uint64_t kStatusPaddr = kDramBase + 0x6000ULL;

    setup_virtio_v2_queue(blk, kQueueNum, kDescPaddr, kAvailPaddr, kUsedPaddr);

    // Prepare 1024-byte deterministic payload for sector 5 write.
    std::array<uint8_t, 1024> expected{};
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = static_cast<uint8_t>((i * 37U + 13U) & 0xFFU);
    }
    uint8_t* write_ptr = bus.dram_host_ptr(kWriteBufPaddr, expected.size());
    ASSERT_NE(write_ptr, nullptr);
    std::memcpy(write_ptr, expected.data(), expected.size());

    // Submit 3-descriptor write request (VIRTIO_BLK_T_OUT = 1) at sector 5.
    write_virtio_blk_req(bus, kReqPaddr, kVirtioBlkTOut, 5ULL);
    ASSERT_TRUE(bus.write_phys(kStatusPaddr, 1, 0xFFULL));
    write_virtq_desc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
    write_virtq_desc(bus, kDescPaddr, 1U, kWriteBufPaddr, 1024U, kVirtqDescFlagNext, 2U);
    write_virtq_desc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);

    write_dram_u16(bus, kAvailPaddr + 4ULL, 0U);  // avail.ring[0] = head 0.
    write_dram_u16(bus, kAvailPaddr + 2ULL, 1U);  // avail.idx = 1.
    blk.write(kVirtioQueueNotify, 4, 0U);

    EXPECT_EQ(blk.read(kVirtioInterruptStatus, 4), 1ULL);
    EXPECT_TRUE(plic.seip_pending());
    EXPECT_EQ(read_dram_u16(bus, kUsedPaddr + 2ULL), 1U);
    EXPECT_EQ(read_dram_u32(bus, kUsedPaddr + 4ULL), 0U);
    EXPECT_EQ(read_dram_u32(bus, kUsedPaddr + 8ULL), 1U);
    EXPECT_EQ(read_dram_u8(bus, kStatusPaddr), kVirtioBlkSOk);
    EXPECT_TRUE(invalidated_code_pages.empty());

    EXPECT_EQ(plic.read(kPlicSClaim, 4), 1ULL);
    blk.write(kVirtioInterruptAck, 4, 1ULL);
    EXPECT_EQ(blk.read(kVirtioInterruptStatus, 4), 0ULL);
    plic.write(kPlicSClaim, 4, 1ULL);
    EXPECT_FALSE(plic.seip_pending());

    // Mark destination buffer page as a compiled JIT code page before DMA read-in.
    bus.mark_code_page(kReadBufPaddr);

    // Submit 3-descriptor read request (VIRTIO_BLK_T_IN = 0) at sector 5.
    write_virtio_blk_req(bus, kReqPaddr, kVirtioBlkTIn, 5ULL);
    ASSERT_TRUE(bus.write_phys(kStatusPaddr, 1, 0xFFULL));
    write_virtq_desc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
    write_virtq_desc(bus, kDescPaddr, 1U, kReadBufPaddr, 1024U,
                     kVirtqDescFlagNext | kVirtqDescFlagWrite, 2U);
    write_virtq_desc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);

    write_dram_u16(bus, kAvailPaddr + 6ULL, 0U);  // avail.ring[1] = head 0.
    write_dram_u16(bus, kAvailPaddr + 2ULL, 2U);  // avail.idx = 2.
    blk.write(kVirtioQueueNotify, 4, 0U);

    EXPECT_EQ(blk.read(kVirtioInterruptStatus, 4), 1ULL);
    EXPECT_TRUE(plic.seip_pending());
    EXPECT_EQ(read_dram_u16(bus, kUsedPaddr + 2ULL), 2U);
    EXPECT_EQ(read_dram_u32(bus, kUsedPaddr + 12ULL), 0U);
    EXPECT_EQ(read_dram_u32(bus, kUsedPaddr + 16ULL), 1025U);
    EXPECT_EQ(read_dram_u8(bus, kStatusPaddr), kVirtioBlkSOk);

    const uint8_t* read_ptr = bus.dram_host_ptr(kReadBufPaddr, expected.size());
    ASSERT_NE(read_ptr, nullptr);
    EXPECT_EQ(std::memcmp(read_ptr, expected.data(), expected.size()), 0);
    ASSERT_EQ(invalidated_code_pages.size(), 1U);
    EXPECT_EQ(invalidated_code_pages[0], kReadBufPaddr & ~kPageMask);

    // ACK + COMPLETE clears PLIC IRQ 1.
    EXPECT_EQ(plic.read(kPlicSClaim, 4), 1ULL);
    blk.write(kVirtioInterruptAck, 4, 1ULL);
    EXPECT_EQ(blk.read(kVirtioInterruptStatus, 4), 0ULL);
    plic.write(kPlicSClaim, 4, 1ULL);
    EXPECT_FALSE(plic.seip_pending());

    // Flush, out-of-range IOERR, unsupported op, and Status=0 device reset.
    write_virtio_blk_req(bus, kReqPaddr, kVirtioBlkTFlush, 0ULL);
    ASSERT_TRUE(bus.write_phys(kStatusPaddr, 1, 0xFFULL));
    write_virtq_desc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
    write_virtq_desc(bus, kDescPaddr, 1U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
    write_dram_u16(bus, kAvailPaddr + 8ULL, 0U);
    write_dram_u16(bus, kAvailPaddr + 2ULL, 3U);
    blk.write(kVirtioQueueNotify, 4, 0U);
    EXPECT_EQ(read_dram_u8(bus, kStatusPaddr), kVirtioBlkSOk);

    write_virtio_blk_req(bus, kReqPaddr, kVirtioBlkTIn, 128ULL);  // Beyond 128-sector disk.
    ASSERT_TRUE(bus.write_phys(kStatusPaddr, 1, 0xFFULL));
    write_virtq_desc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
    write_virtq_desc(bus, kDescPaddr, 1U, kReadBufPaddr + kPageSize, 512U,
                     kVirtqDescFlagNext | kVirtqDescFlagWrite, 2U);
    write_virtq_desc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
    write_dram_u16(bus, kAvailPaddr + 10ULL, 0U);
    write_dram_u16(bus, kAvailPaddr + 2ULL, 4U);
    blk.write(kVirtioQueueNotify, 4, 0U);
    EXPECT_EQ(read_dram_u8(bus, kStatusPaddr), kVirtioBlkSIoErr);

    write_virtio_blk_req(bus, kReqPaddr, 99U, 0ULL);
    ASSERT_TRUE(bus.write_phys(kStatusPaddr, 1, 0xFFULL));
    write_virtq_desc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
    write_virtq_desc(bus, kDescPaddr, 1U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
    write_dram_u16(bus, kAvailPaddr + 12ULL, 0U);
    write_dram_u16(bus, kAvailPaddr + 2ULL, 5U);
    blk.write(kVirtioQueueNotify, 4, 0U);
    EXPECT_EQ(read_dram_u8(bus, kStatusPaddr), kVirtioBlkSUnsupp);

    // Writing Status = 0 resets device state and clears PLIC IRQ line.
    blk.write(kVirtioStatus, 4, 0U);
    EXPECT_EQ(blk.read(kVirtioStatus, 4), 0ULL);
    EXPECT_EQ(blk.read(kVirtioInterruptStatus, 4), 0ULL);
    EXPECT_FALSE(plic.seip_pending());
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
        VirtioBlk blk(bus, plic);
        EXPECT_FALSE(
            blk.attach_image((fs::temp_directory_path() / "nonexistent_prism_img.bin").string()));
        ASSERT_TRUE(blk.attach_image(temp_path.string()));
        EXPECT_EQ(blk.read(kVirtioConfigCapacity, 8), 16ULL);

        setup_virtio_v2_queue(blk, 8U, kDescPaddr, kAvailPaddr, kUsedPaddr);
        uint8_t* buf = bus.dram_host_ptr(kBufPaddr, 512U);
        ASSERT_NE(buf, nullptr);
        for (size_t i = 0; i < 512U; ++i) {
            buf[i] = static_cast<uint8_t>(0xE0U ^ (i & 0xFFU));
        }

        write_virtio_blk_req(bus, kReqPaddr, kVirtioBlkTOut, 3ULL);
        ASSERT_TRUE(bus.write_phys(kStatusPaddr, 1, 0xFFULL));
        write_virtq_desc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
        write_virtq_desc(bus, kDescPaddr, 1U, kBufPaddr, 512U, kVirtqDescFlagNext, 2U);
        write_virtq_desc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
        write_dram_u16(bus, kAvailPaddr + 4ULL, 0U);
        write_dram_u16(bus, kAvailPaddr + 2ULL, 1U);
        blk.write(kVirtioQueueNotify, 4, 0U);
        EXPECT_EQ(read_dram_u8(bus, kStatusPaddr), kVirtioBlkSOk);
    }

    // Phase 2: re-open the same file in a fresh VirtioBlk and verify persisted bytes.
    {
        AddressSpace bus2(kDramBase, 64ULL * 1024ULL);
        Plic plic2;
        VirtioBlk blk2(bus2, plic2);
        ASSERT_TRUE(blk2.attach_image(temp_path.string()));

        setup_virtio_v2_queue(blk2, 8U, kDescPaddr, kAvailPaddr, kUsedPaddr);
        write_virtio_blk_req(bus2, kReqPaddr, kVirtioBlkTIn, 3ULL);
        ASSERT_TRUE(bus2.write_phys(kStatusPaddr, 1, 0xFFULL));
        write_virtq_desc(bus2, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
        write_virtq_desc(bus2, kDescPaddr, 1U, kBufPaddr, 512U,
                         kVirtqDescFlagNext | kVirtqDescFlagWrite, 2U);
        write_virtq_desc(bus2, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
        write_dram_u16(bus2, kAvailPaddr + 4ULL, 0U);
        write_dram_u16(bus2, kAvailPaddr + 2ULL, 1U);
        blk2.write(kVirtioQueueNotify, 4, 0U);
        EXPECT_EQ(read_dram_u8(bus2, kStatusPaddr), kVirtioBlkSOk);

        const uint8_t* buf2 = bus2.dram_host_ptr(kBufPaddr, 512U);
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
    VirtioBlk blk(bus, plic, VirtioBlk::kDefaultIrq,
                  [&](uint64_t page) { invalidated_pages.push_back(page); });
    blk.attach_memory_image(std::vector<uint8_t>(16ULL * 1024ULL, 0U));

    bus.register_mmio(Clint::kBaseAddr, Clint::kSize, &clint);
    bus.register_mmio(Plic::kBaseAddr, Plic::kSize, &plic);
    bus.register_mmio(Uart16550::kBaseAddr, Uart16550::kSize, &uart);
    bus.register_mmio(VirtioBlk::kBaseAddr, VirtioBlk::kSize, &blk);

    // Verify bus MMIO dispatch across all 4 QEMU `virt` devices.
    uint64_t val = 0;
    ASSERT_TRUE(bus.write_phys(Clint::kBaseAddr + Clint::kMtimecmpOffset, 8, 50ULL));
    ASSERT_TRUE(bus.read_phys(Clint::kBaseAddr + Clint::kMtimecmpOffset, 8, val));
    EXPECT_EQ(val, 50ULL);

    ASSERT_TRUE(bus.write_phys(Plic::kBaseAddr + 4ULL, 4, 2ULL));
    ASSERT_TRUE(bus.read_phys(Plic::kBaseAddr + 4ULL, 4, val));
    EXPECT_EQ(val, 2ULL);

    std::string uart_out;
    uart.set_tx_callback([&](uint8_t byte) { uart_out.push_back(static_cast<char>(byte)); });
    ASSERT_TRUE(bus.write_phys(Uart16550::kBaseAddr + Uart16550::kRegRbrThrDll, 1, 'O'));
    ASSERT_TRUE(bus.write_phys(Uart16550::kBaseAddr + Uart16550::kRegRbrThrDll, 1, 'K'));
    EXPECT_EQ(uart_out, "OK");

    ASSERT_TRUE(bus.read_phys(VirtioBlk::kBaseAddr + VirtioBlk::kRegMagicValue, 4, val));
    EXPECT_EQ(val, VirtioBlk::kMagicValue);

    // Scatter-gather write (2 x 512 B) + cross-page DMA read spanning `[0x80005E00, 0x80006200)`.
    constexpr uint64_t kDescPaddr = kDramBase + 0x0000ULL;
    constexpr uint64_t kAvailPaddr = kDramBase + 0x1000ULL;
    constexpr uint64_t kUsedPaddr = kDramBase + 0x2000ULL;
    constexpr uint64_t kReqPaddr = kDramBase + 0x3000ULL;
    constexpr uint64_t kSgPart1Paddr = kDramBase + 0x4000ULL;
    constexpr uint64_t kSgPart2Paddr = kDramBase + 0x4800ULL;
    constexpr uint64_t kCrossPageReadPaddr = kDramBase + 0x5E00ULL;
    constexpr uint64_t kStatusPaddr = kDramBase + 0x7000ULL;

    setup_virtio_v2_queue(blk, 8U, kDescPaddr, kAvailPaddr, kUsedPaddr);

    uint8_t* part1 = bus.dram_host_ptr(kSgPart1Paddr, 512U);
    uint8_t* part2 = bus.dram_host_ptr(kSgPart2Paddr, 512U);
    ASSERT_NE(part1, nullptr);
    ASSERT_NE(part2, nullptr);
    for (size_t i = 0; i < 512U; ++i) {
        part1[i] = static_cast<uint8_t>((i + 0x11U) & 0xFFU);
        part2[i] = static_cast<uint8_t>((i + 0x77U) & 0xFFU);
    }

    write_virtio_blk_req(bus, kReqPaddr, kVirtioBlkTOut, 2ULL);
    ASSERT_TRUE(bus.write_phys(kStatusPaddr, 1, 0xFFULL));
    write_virtq_desc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
    write_virtq_desc(bus, kDescPaddr, 1U, kSgPart1Paddr, 512U, kVirtqDescFlagNext, 2U);
    write_virtq_desc(bus, kDescPaddr, 2U, kSgPart2Paddr, 512U, kVirtqDescFlagNext, 3U);
    write_virtq_desc(bus, kDescPaddr, 3U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
    write_dram_u16(bus, kAvailPaddr + 4ULL, 0U);
    write_dram_u16(bus, kAvailPaddr + 2ULL, 1U);
    ASSERT_TRUE(bus.write_phys(VirtioBlk::kBaseAddr + VirtioBlk::kRegQueueNotify, 4, 0ULL));
    EXPECT_EQ(read_dram_u8(bus, kStatusPaddr), kVirtioBlkSOk);

    // Mark only the second page (`0x8000_6000`) as a code page; first page (`0x8000_5000`) is data.
    bus.mark_code_page(kDramBase + 0x6000ULL);
    write_virtio_blk_req(bus, kReqPaddr, kVirtioBlkTIn, 2ULL);
    ASSERT_TRUE(bus.write_phys(kStatusPaddr, 1, 0xFFULL));
    write_virtq_desc(bus, kDescPaddr, 0U, kReqPaddr, 16U, kVirtqDescFlagNext, 1U);
    write_virtq_desc(bus, kDescPaddr, 1U, kCrossPageReadPaddr, 1024U,
                     kVirtqDescFlagNext | kVirtqDescFlagWrite, 2U);
    write_virtq_desc(bus, kDescPaddr, 2U, kStatusPaddr, 1U, kVirtqDescFlagWrite, 0U);
    write_dram_u16(bus, kAvailPaddr + 6ULL, 0U);
    write_dram_u16(bus, kAvailPaddr + 2ULL, 2U);
    ASSERT_TRUE(bus.write_phys(VirtioBlk::kBaseAddr + VirtioBlk::kRegQueueNotify, 4, 0ULL));
    EXPECT_EQ(read_dram_u8(bus, kStatusPaddr), kVirtioBlkSOk);

    const uint8_t* read_back = bus.dram_host_ptr(kCrossPageReadPaddr, 1024U);
    ASSERT_NE(read_back, nullptr);
    EXPECT_EQ(std::memcmp(read_back, part1, 512U), 0);
    EXPECT_EQ(std::memcmp(read_back + 512U, part2, 512U), 0);
    ASSERT_EQ(invalidated_pages.size(), 1U);
    EXPECT_EQ(invalidated_pages[0], kDramBase + 0x6000ULL);
}

}  // namespace
