#pragma once

// =============================================================================
// devices/virtio_mmio.hpp — Generic VirtIO-MMIO v2 Transport & Split Virtqueue
// =============================================================================
//
// Implements the VirtIO 1.2 §4.2 modern (non-legacy, version 2) MMIO transport
// shared across all VirtIO peripherals (`VirtioBlkBackend`, `VirtioRngBackend`,
// `VirtioConsoleBackend`, `VirtioNetBackend`, and `VirtioFsBackend`):
//   - Standard MMIO register file (`0x000..0x0FC`) and 1/2/4/8-byte device
//     config space (`0x100..0xFFF`) delegated to `VirtioDeviceBackend`.
//   - Multi-queue split virtqueues (`0..N-1`) with configurable per-queue
//     `QueueNumMax`, acquire/release atomic ring indices (with unaligned
//     fallback), and `VIRTQ_DESC_F_INDIRECT` descriptor table expansion.
//   - DMA read/write helpers with automatic 4 KiB SMC code-page notification so
//     JIT translation blocks stay coherent across disk/network/fs DMA writes.
//   - Thread-safe asynchronous completion hook (`WithLockedAccess`) allowing
//     host I/O callbacks to pop RX buffers, push used entries, or raise
//     configuration-change interrupts under the transport's single mutex.
//
// CONCURRENCY & LOCK HIERARCHY:
// 1. `VirtioMmioDevice::mu_` serializes all MMIO reads/writes, `Reset()`, and
//    async `WithLockedAccess()` operations.
// 2. Strict lock ordering: `VirtioMmioDevice::mu_` -> leaf locks (`Plic::mu_`,
//    `HartContext::smc_mu` via `on_code_page_write_`). Never reversed, and
//    backends must never execute blocking host syscalls while holding `mu_`.
// =============================================================================

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "core/mmio_device.hpp"
#include "core/virt_map.hpp"
#include "devices/plic.hpp"
#include "mmu/address_space.hpp"

namespace prism {

class VirtioMmioDevice;
class VirtioTransportAccess;

// Per-virtqueue static capabilities declared by a `VirtioDeviceBackend`.
struct VirtqueueConfig {
  uint32_t max_size = 256U;  // Maximum ring size advertised via `QueueNumMax`.
};

// Packed 16-byte split virtqueue descriptor (VirtIO 1.2 §2.7.5).
struct VirtqDesc {
  static constexpr uint16_t kFlagNext = 1U;
  static constexpr uint16_t kFlagWrite = 2U;
  static constexpr uint16_t kFlagIndirect = 4U;

  uint64_t addr = 0ULL;
  uint32_t len = 0U;
  uint16_t flags = 0U;
  uint16_t next = 0U;
};

// Result of partitioning a VirtIO descriptor chain into a device-readable
// prefix `descs[0..write_start-1]` and device-writable suffix
// `descs[write_start..size-1]` per VirtIO 1.2 §2.7.5.
struct VirtqDescriptorPartition {
  size_t write_start = 0U;
  size_t total_readable = 0U;
  size_t total_writable = 0U;
};

// Flattened descriptor chain popped from a virtqueue's available ring.
// Any `VIRTQ_DESC_F_INDIRECT` table referenced by the head chain has already
// been validated and expanded into `descs`.
struct VirtqChain {
  uint16_t head_idx = 0U;
  std::vector<VirtqDesc> descs;

  // Partitions `descs` into readable prefix `[0, write_start)` and writable
  // suffix `[write_start, size)`. Enforces VirtIO 1.2 §2.7.5 ordering (no
  // readable descriptor after a writable one), rejects readable byte sums
  // exceeding `max_readable_bytes` using overflow-safe arithmetic, and
  // saturates `out.total_writable` at `max_writable_bytes` to guard against
  // host OOM on huge or wrapping guest writable descriptors.
  bool Partition(size_t max_readable_bytes, size_t max_writable_bytes,
                 VirtqDescriptorPartition& out) const noexcept;

  // Computes the overflow-safe byte sum of `descs[start_idx..end_idx)`,
  // verifying `start_idx <= end_idx <= descs.size()`, every descriptor's
  // direction flag matching `expect_writable`, and total `<= max_bytes`.
  bool SumBytes(size_t start_idx, size_t end_idx, bool expect_writable, size_t max_bytes,
                size_t& out_total) const noexcept;

  // Overflow-safe saturating sum of writable descriptor lengths starting at
  // `start_idx` (saturating at `SIZE_MAX`).
  size_t TotalWritableBytes(size_t start_idx = 0U) const noexcept;

  // Gathers all non-empty readable descriptors in
  // `[start_idx, min(end_idx, descs.size()))` into `dst` via
  // `transport.DmaRead`, enforcing an overflow-safe `max_bytes` cap and
  // `uint64_t` address-range overflow guard. Clears `dst` and returns `false`
  // on cap violation or DMA error.
  bool GatherReadable(const VirtioTransportAccess& transport, std::vector<uint8_t>& dst,
                      size_t max_bytes, size_t start_idx = 0U,
                      size_t end_idx = std::numeric_limits<size_t>::max()) const;

  // Streams non-empty readable descriptors in 4 KiB stack chunks up to
  // `max_bytes` with zero heap allocation, invoking `sink(std::span<const uint8_t>)`
  // per chunk. Stops cleanly at `max_bytes` (`dma_ok == true`) or immediately on
  // address-offset overflow / DMA failure (`dma_ok == false`), returning exact
  // bytes delivered to `sink`.
  template <typename SinkFn>
  size_t StreamReadable(const VirtioTransportAccess& transport, size_t max_bytes, SinkFn&& sink,
                        bool& dma_ok) const;

  // Scatters `src` across non-empty writable descriptors in
  // `[start_idx, min(end_idx, descs.size()))` via `transport.DmaWrite` with
  // `uint64_t` address-offset overflow protection. Sets `out_written` to exact
  // bytes committed before completion, descriptor exhaustion, or DMA failure.
  bool ScatterWritable(VirtioTransportAccess& transport, std::span<const uint8_t> src,
                       size_t& out_written, size_t start_idx = 0U,
                       size_t end_idx = std::numeric_limits<size_t>::max()) const;

  // Scatters multiple contiguous `spans` sequentially across non-empty writable
  // descriptors in `[start_idx, min(end_idx, descs.size()))` without an
  // intermediate copy, guarding against `uint64_t` address-offset overflow and
  // reporting exact bytes committed in `out_written`.
  bool ScatterWritableSpans(VirtioTransportAccess& transport,
                            std::span<const std::span<const uint8_t>> spans, size_t& out_written,
                            size_t start_idx = 0U,
                            size_t end_idx = std::numeric_limits<size_t>::max()) const;

  // Scatters `src` across a standalone descriptor slice (shared by
  // `ScatterWritable` and async worker writebacks over pre-captured
  // `std::vector<VirtqDesc>`).
  static bool ScatterToDescs(VirtioTransportAccess& transport, std::span<const VirtqDesc> descs,
                             std::span<const uint8_t> src, size_t& out_written);
};

// Lock-scoped transport facade passed into `VirtioDeviceBackend::OnQueueNotify`
// and `VirtioMmioDevice::WithLockedAccess`. Valid strictly while the transport's
// mutex is held by the caller.
class VirtioTransportAccess {
 public:
  explicit VirtioTransportAccess(VirtioMmioDevice& dev) noexcept : dev_(dev) {}

  bool QueueReady(uint32_t queue_idx) const noexcept;
  uint32_t QueueSize(uint32_t queue_idx) const noexcept;
  uint64_t DriverFeatures() const noexcept;

  // Pops the next available descriptor chain from `queue_idx`, expanding any
  // indirect descriptor table. Returns `false` if the queue is not ready, has
  // no pending available entries, or the descriptor chain is malformed.
  bool PopAvail(uint32_t queue_idx, VirtqChain& out_chain);

  // Appends `{head_idx, bytes_written}` to `queue_idx`'s used ring and
  // publishes `used->idx` with release semantics plus SMC code-page checks.
  bool PushUsed(uint32_t queue_idx, uint16_t head_idx, uint32_t bytes_written);

  // Latches `kIrqUsedRing` and asserts the transport's PLIC IRQ line.
  void RaiseUsedIrq();

  // Increments `ConfigGeneration`, latches `kIrqConfigChange`, and asserts the
  // transport's PLIC IRQ line.
  void NotifyConfigChange();

  // Guest DRAM DMA helpers (writes automatically trigger SMC code-page hooks).
  bool DmaRead(uint64_t paddr, void* dst, size_t len) const;
  bool DmaWrite(uint64_t paddr, const void* src, size_t len);
  uint8_t* DramHostPtr(uint64_t paddr, size_t len) const;
  void NotifyCodePages(uint64_t paddr, size_t len) const;

 private:
  VirtioMmioDevice& dev_;
};

template <typename SinkFn>
size_t VirtqChain::StreamReadable(const VirtioTransportAccess& transport, size_t max_bytes,
                                  SinkFn&& sink, bool& dma_ok) const {
  dma_ok = true;
  std::array<uint8_t, 4096U> buf{};
  size_t total_streamed = 0U;

  for (const VirtqDesc& desc : descs) {
    if ((desc.flags & VirtqDesc::kFlagWrite) != 0U || desc.len == 0U) {
      continue;
    }
    if (total_streamed >= max_bytes) {
      break;
    }

    uint32_t offset = 0U;
    while (offset < desc.len && total_streamed < max_bytes) {
      const size_t remaining_desc = static_cast<size_t>(desc.len - offset);
      const size_t remaining_cap = max_bytes - total_streamed;
      const size_t chunk_len = std::min<size_t>({buf.size(), remaining_desc, remaining_cap});
      constexpr uint64_t kMaxAddr = std::numeric_limits<uint64_t>::max();
      const uint64_t off_u64 = static_cast<uint64_t>(offset);

      if (desc.addr > kMaxAddr - off_u64 ||
          desc.addr + off_u64 > kMaxAddr - static_cast<uint64_t>(chunk_len - 1U) ||
          !transport.DmaRead(desc.addr + off_u64, buf.data(), chunk_len)) {
        dma_ok = false;
        return total_streamed;
      }

      sink(std::span<const uint8_t>(buf.data(), chunk_len));
      offset += static_cast<uint32_t>(chunk_len);
      total_streamed += chunk_len;
    }
  }

  return total_streamed;
}

// Device-specific backend plugged into a `VirtioMmioDevice` slot.
class VirtioDeviceBackend {
 public:
  virtual ~VirtioDeviceBackend() = default;

  // VirtIO 1.2 device ID (`0` indicates an unpopulated slot per §4.2.2).
  virtual uint32_t DeviceId() const noexcept = 0;

  // Device-specific 64-bit feature mask. The transport automatically ORs in
  // `VIRTIO_F_VERSION_1` (bit 32) and `VIRTIO_F_INDIRECT_DESC` (bit 28).
  virtual uint64_t DeviceFeatures() const noexcept = 0;

  // Static list of virtqueues exposed by this backend (`0..size()-1`).
  virtual std::span<const VirtqueueConfig> QueueConfigs() const noexcept = 0;

  // Reads `size` (`1`, `2`, `4`, or `8`) bytes from device config space at
  // `offset` relative to `0x100`.
  virtual uint64_t ReadConfig(uint64_t offset, uint8_t size) const = 0;

  // Writes `size` (`1`, `2`, `4`, or `8`) bytes to device config space at
  // `offset` relative to `0x100`. Default ignores writes for read-only configs.
  virtual void WriteConfig(uint64_t offset, uint8_t size, uint64_t value) {
    (void)offset;
    (void)size;
    (void)value;
  }

  // Called synchronously under `VirtioMmioDevice::mu_` when the guest writes
  // `queue_idx` to `QueueNotify` on a ready queue.
  virtual void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) = 0;

  // Called under `VirtioMmioDevice::mu_` on guest `Status = 0` or `Device::Reset()`.
  // Backends must keep this non-blocking (e.g. bump a reset generation counter
  // and wake internal barriers); blocking waits belong in `DrainAsync()`.
  virtual void OnReset() {}

  // Called AFTER `VirtioMmioDevice::mu_` is released during the second phase of
  // a reset (`Status = 0`, `Device::Reset()`, or `~VirtioMmioDevice()`). Async
  // backends block here until all in-flight worker tasks have exited.
  virtual void DrainAsync() {}
};

// VirtIO-MMIO v2 (modern) transport peripheral hosting one `VirtioDeviceBackend`.
class VirtioMmioDevice final : public Device {
 public:
  static constexpr uint64_t kSize = virt_map::kVirtioMmioStride;

  // VirtIO-MMIO v2 register offsets (VirtIO 1.2 §4.2.2).
  static constexpr uint64_t kRegMagicValue = 0x000ULL;
  static constexpr uint64_t kRegVersion = 0x004ULL;
  static constexpr uint64_t kRegDeviceId = 0x008ULL;
  static constexpr uint64_t kRegVendorId = 0x00CULL;
  static constexpr uint64_t kRegDeviceFeatures = 0x010ULL;
  static constexpr uint64_t kRegDeviceFeaturesSel = 0x014ULL;
  static constexpr uint64_t kRegDriverFeatures = 0x020ULL;
  static constexpr uint64_t kRegDriverFeaturesSel = 0x024ULL;
  static constexpr uint64_t kRegQueueSel = 0x030ULL;
  static constexpr uint64_t kRegQueueNumMax = 0x034ULL;
  static constexpr uint64_t kRegQueueNum = 0x038ULL;
  static constexpr uint64_t kRegQueueReady = 0x044ULL;
  static constexpr uint64_t kRegQueueNotify = 0x050ULL;
  static constexpr uint64_t kRegInterruptStatus = 0x060ULL;
  static constexpr uint64_t kRegInterruptAck = 0x064ULL;
  static constexpr uint64_t kRegStatus = 0x070ULL;
  static constexpr uint64_t kRegQueueDescLow = 0x080ULL;
  static constexpr uint64_t kRegQueueDescHigh = 0x084ULL;
  static constexpr uint64_t kRegQueueDriverLow = 0x090ULL;
  static constexpr uint64_t kRegQueueDriverHigh = 0x094ULL;
  static constexpr uint64_t kRegQueueDeviceLow = 0x0A0ULL;
  static constexpr uint64_t kRegQueueDeviceHigh = 0x0A4ULL;
  static constexpr uint64_t kRegConfigGeneration = 0x0FCULL;
  static constexpr uint64_t kRegConfigBase = 0x100ULL;

  // Standard VirtIO-MMIO identity constants.
  static constexpr uint32_t kMagicValue = 0x74726976U;    // Little-endian "virt".
  static constexpr uint32_t kVersion = 2U;
  static constexpr uint32_t kVendorIdQemu = 0x554D4551U;  // Little-endian "QEMU".

  // Transport-level VirtIO 1.2 feature bits (VirtIO 1.2 §6).
  static constexpr uint64_t kFeatureIndirectDesc = uint64_t{1} << 28;  // `VIRTIO_F_INDIRECT_DESC`.
  static constexpr uint64_t kFeatureVersion1 = uint64_t{1} << 32;      // `VIRTIO_F_VERSION_1`.

  // Split virtqueue descriptor flags (VirtIO 1.2 §2.7.5).
  static constexpr uint16_t kDescFlagNext = VirtqDesc::kFlagNext;
  static constexpr uint16_t kDescFlagWrite = VirtqDesc::kFlagWrite;
  static constexpr uint16_t kDescFlagIndirect = VirtqDesc::kFlagIndirect;

  // Upper bound on entries inside a single indirect descriptor table.
  static constexpr uint32_t kMaxIndirectDescriptors = 1024U;

  // Interrupt status / ACK bitmasks (VirtIO 1.2 §4.2.2).
  static constexpr uint32_t kIrqUsedRing = 1U << 0;
  static constexpr uint32_t kIrqConfigChange = 1U << 1;

  // Device status flags (VirtIO 1.2 §2.1).
  static constexpr uint32_t kStatusDriverOk = 1U << 2;

  VirtioMmioDevice(AddressSpace& bus, Plic& plic, uint32_t irq,
                   std::unique_ptr<VirtioDeviceBackend> backend,
                   std::function<void(uint64_t paddr)> on_code_page_write = {});
  ~VirtioMmioDevice() override;

  uint32_t Irq() const noexcept { return irq_; }
  uint32_t DeviceId() const noexcept;

  // Returns `true` iff the guest has completed initialization (`DRIVER_OK`) and
  // marked `queue_idx` ready with a non-zero ring size.
  bool IsDriverOkAndQueueReady(uint32_t queue_idx) const noexcept;

  VirtioDeviceBackend* Backend() noexcept { return backend_.get(); }
  const VirtioDeviceBackend* Backend() const noexcept { return backend_.get(); }

  // Executes `fn(VirtioTransportAccess&)` while holding `mu_`, enabling
  // host I/O callbacks to safely push async RX completions or config changes.
  template <typename Fn>
  void WithLockedAccess(Fn&& fn) {
    std::lock_guard<std::mutex> lock(mu_);
    VirtioTransportAccess access(*this);
    fn(access);
  }

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  friend class VirtioTransportAccess;

  struct QueueState {
    uint32_t max_size = 0U;
    uint32_t num = 0U;
    bool ready = false;
    uint64_t desc = 0ULL;
    uint64_t driver = 0ULL;
    uint64_t device = 0ULL;
    uint16_t last_avail_idx = 0U;

    void Reset() noexcept {
      num = 0U;
      ready = false;
      desc = 0ULL;
      driver = 0ULL;
      device = 0ULL;
      last_avail_idx = 0U;
    }
  };

  uint64_t ReadLocked(uint64_t offset, uint8_t size) const;
  void ResetLocked();
  void ResetAndDrain(std::unique_lock<std::mutex>& lock);

  bool ReadDescAt(uint64_t table_paddr, uint16_t idx, VirtqDesc& out) const;
  bool ExpandIndirectTable(const VirtqDesc& indirect_desc, std::vector<VirtqDesc>& out_descs) const;
  bool CollectChainLocked(const QueueState& q, uint16_t head_idx,
                          std::vector<VirtqDesc>& out_descs) const;

  bool QueueReadyLocked(uint32_t queue_idx) const noexcept;
  uint32_t QueueSizeLocked(uint32_t queue_idx) const noexcept;
  bool PopAvailLocked(uint32_t queue_idx, VirtqChain& out_chain);
  bool PushUsedLocked(uint32_t queue_idx, uint16_t head_idx, uint32_t bytes_written);
  void RaiseUsedIrqLocked();
  void NotifyConfigChangeLocked();

  bool DmaReadLocked(uint64_t paddr, void* dst, size_t len) const;
  bool DmaWriteLocked(uint64_t paddr, const void* src, size_t len);
  void NotifyCodePagesLocked(uint64_t paddr, size_t len) const;

  AddressSpace& bus_;
  Plic& plic_;
  uint32_t irq_ = virt_map::kVirtioIrqBase;
  std::unique_ptr<VirtioDeviceBackend> backend_;
  std::function<void(uint64_t paddr)> on_code_page_write_;
  mutable std::mutex mu_;
  std::condition_variable reset_cv_;
  bool resetting_ = false;

  std::vector<QueueState> queues_;
  uint32_t status_ = 0U;
  uint32_t device_features_sel_ = 0U;
  uint32_t driver_features_sel_ = 0U;
  uint64_t driver_features_ = 0ULL;
  uint32_t queue_sel_ = 0U;
  uint32_t interrupt_status_ = 0U;
  uint32_t config_generation_ = 0U;
};

}  // namespace prism
