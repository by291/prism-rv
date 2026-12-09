// =============================================================================
// devices/virtio_mmio.cpp — Generic VirtIO-MMIO v2 Transport Implementation
// =============================================================================

#include "devices/virtio_mmio.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "core/types.hpp"

namespace prism {
namespace {

constexpr uint64_t kDescBytes = 16ULL;

bool CheckedAddU64(uint64_t base, uint64_t off, uint64_t& out) noexcept {
  if (base > std::numeric_limits<uint64_t>::max() - off) {
    return false;
  }
  out = base + off;
  return true;
}

void SetLowU32(uint64_t& reg, uint32_t lo) noexcept {
  reg = (reg & 0xFFFF'FFFF'0000'0000ULL) | static_cast<uint64_t>(lo);
}

void SetHighU32(uint64_t& reg, uint32_t hi) noexcept {
  reg = (reg & 0x0000'0000'FFFF'FFFFULL) | (static_cast<uint64_t>(hi) << 32);
}

// Atomically loads a 16-bit virtqueue ring index (`avail->idx`) with acquire
// semantics so subsequent descriptor and payload reads observe guest writes
// published before the index update (VirtIO 1.2 §2.7). Falls back to `memcpy`
// plus an acquire fence when a malformed guest passes an unaligned ring base.
bool AtomicLoadRingU16Acquire(const AddressSpace& bus, uint64_t paddr, uint16_t& out) noexcept {
  uint8_t* ptr = bus.DramHostPtr(paddr, sizeof(uint16_t));
  if (ptr == nullptr) {
    return false;
  }

  if ((reinterpret_cast<uintptr_t>(ptr) % alignof(uint16_t)) == 0U) {
    out = std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t*>(ptr))
              .load(std::memory_order_acquire);
    return true;
  }

  std::memcpy(&out, ptr, sizeof(out));
  std::atomic_thread_fence(std::memory_order_acquire);
  return true;
}

// Atomically publishes a 16-bit virtqueue ring index (`used->idx`) with release
// semantics so remote harts observing the new index are guaranteed to see the
// preceding DMA payload and `used.ring` entry writes.
bool AtomicStoreRingU16Release(AddressSpace& bus, uint64_t paddr, uint16_t val) noexcept {
  uint8_t* ptr = bus.DramHostPtr(paddr, sizeof(uint16_t));
  if (ptr == nullptr) {
    return false;
  }

  if ((reinterpret_cast<uintptr_t>(ptr) % alignof(uint16_t)) == 0U) {
    std::atomic_ref<uint16_t>(*reinterpret_cast<uint16_t*>(ptr))
        .store(val, std::memory_order_release);
    return true;
  }

  std::atomic_thread_fence(std::memory_order_release);
  std::memcpy(ptr, &val, sizeof(val));
  return true;
}

// Scatters multiple contiguous `spans` sequentially across writable descriptors
// in `descs` without an intermediate copy, guarding against `uint64_t` address
// wraparound and reporting exact committed bytes in `out_written`.
bool ScatterSpansToDescs(VirtioTransportAccess& transport, std::span<const VirtqDesc> descs,
                         std::span<const std::span<const uint8_t>> spans, size_t& out_written) {
  out_written = 0U;
  size_t desc_idx = 0U;
  size_t desc_off = 0U;

  for (const std::span<const uint8_t> src : spans) {
    size_t src_off = 0U;
    while (src_off < src.size()) {
      while (desc_idx < descs.size() && ((descs[desc_idx].flags & VirtqDesc::kFlagWrite) == 0U ||
                                         desc_off >= static_cast<size_t>(descs[desc_idx].len))) {
        ++desc_idx;
        desc_off = 0U;
      }

      if (desc_idx >= descs.size()) {
        return false;
      }

      const VirtqDesc& desc = descs[desc_idx];
      const size_t avail = static_cast<size_t>(desc.len) - desc_off;
      const size_t chunk = std::min(src.size() - src_off, avail);

      uint64_t write_addr = 0ULL;
      uint64_t end_addr = 0ULL;
      if (!CheckedAddU64(desc.addr, static_cast<uint64_t>(desc_off), write_addr) ||
          !CheckedAddU64(write_addr, static_cast<uint64_t>(chunk - 1U), end_addr) ||
          !transport.DmaWrite(write_addr, src.data() + src_off, chunk)) {
        return false;
      }

      src_off += chunk;
      desc_off += chunk;
      out_written += chunk;
    }
  }

  return true;
}

}  // namespace

// =============================================================================
// VirtqChain
// =============================================================================

bool VirtqChain::Partition(size_t max_readable_bytes, size_t max_writable_bytes,
                           VirtqDescriptorPartition& out) const noexcept {
  out = {};
  bool seen_writable = false;

  for (size_t i = 0U; i < descs.size(); ++i) {
    const VirtqDesc& desc = descs[i];
    const bool is_write = (desc.flags & VirtqDesc::kFlagWrite) != 0U;
    const size_t len = static_cast<size_t>(desc.len);

    if (!is_write) {
      if (seen_writable) {
        // VirtIO 1.2 §2.7.5 forbids device-readable descriptors after writable ones.
        out = {};
        return false;
      }
      if (out.total_readable > max_readable_bytes ||
          len > max_readable_bytes - out.total_readable) {
        out = {};
        return false;
      }
      out.total_readable += len;
      out.write_start = i + 1U;
    } else {
      seen_writable = true;
      // Saturate `total_writable` at `max_writable_bytes` via overflow-safe
      // subtraction so huge or wrapping writable descriptors never force OOM.
      if (out.total_writable >= max_writable_bytes ||
          len >= max_writable_bytes - out.total_writable) {
        out.total_writable = max_writable_bytes;
      } else {
        out.total_writable += len;
      }
    }
  }

  return true;
}

bool VirtqChain::SumBytes(size_t start_idx, size_t end_idx, bool expect_writable, size_t max_bytes,
                          size_t& out_total) const noexcept {
  out_total = 0U;
  if (start_idx > end_idx || end_idx > descs.size()) {
    return false;
  }

  for (size_t i = start_idx; i < end_idx; ++i) {
    const VirtqDesc& desc = descs[i];
    const bool is_write = (desc.flags & VirtqDesc::kFlagWrite) != 0U;
    if (is_write != expect_writable) {
      out_total = 0U;
      return false;
    }

    const size_t len = static_cast<size_t>(desc.len);
    if (out_total > max_bytes || len > max_bytes - out_total) {
      out_total = 0U;
      return false;
    }
    out_total += len;
  }

  return true;
}

size_t VirtqChain::TotalWritableBytes(size_t start_idx) const noexcept {
  if (start_idx >= descs.size()) {
    return 0U;
  }

  constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
  size_t total = 0U;

  for (size_t i = start_idx; i < descs.size(); ++i) {
    const VirtqDesc& desc = descs[i];
    if ((desc.flags & VirtqDesc::kFlagWrite) == 0U) {
      continue;
    }

    const size_t len = static_cast<size_t>(desc.len);
    if (len >= kMaxSize - total) {
      return kMaxSize;
    }
    total += len;
  }

  return total;
}

bool VirtqChain::GatherReadable(const VirtioTransportAccess& transport, std::vector<uint8_t>& dst,
                                size_t max_bytes, size_t start_idx, size_t end_idx) const {
  dst.clear();
  const size_t clamped_end = std::min(end_idx, descs.size());
  if (start_idx > clamped_end) {
    return false;
  }

  // First pass: validate total readable length against `max_bytes` before
  // allocating or resizing `dst`.
  size_t total = 0U;
  for (size_t i = start_idx; i < clamped_end; ++i) {
    const VirtqDesc& desc = descs[i];
    if ((desc.flags & VirtqDesc::kFlagWrite) != 0U || desc.len == 0U) {
      continue;
    }

    const size_t len = static_cast<size_t>(desc.len);
    if (total > max_bytes || len > max_bytes - total) {
      return false;
    }
    total += len;
  }

  dst.resize(total);
  size_t offset = 0U;
  for (size_t i = start_idx; i < clamped_end; ++i) {
    const VirtqDesc& desc = descs[i];
    if ((desc.flags & VirtqDesc::kFlagWrite) != 0U || desc.len == 0U) {
      continue;
    }

    const size_t len = static_cast<size_t>(desc.len);
    uint64_t end_addr = 0ULL;
    if (!CheckedAddU64(desc.addr, static_cast<uint64_t>(len - 1U), end_addr) ||
        !transport.DmaRead(desc.addr, dst.data() + offset, len)) {
      dst.clear();
      return false;
    }
    offset += len;
  }

  return true;
}

bool VirtqChain::ScatterWritable(VirtioTransportAccess& transport, std::span<const uint8_t> src,
                                 size_t& out_written, size_t start_idx, size_t end_idx) const {
  const std::array<std::span<const uint8_t>, 1> single = {src};
  return ScatterWritableSpans(transport, single, out_written, start_idx, end_idx);
}

bool VirtqChain::ScatterWritableSpans(VirtioTransportAccess& transport,
                                      std::span<const std::span<const uint8_t>> spans,
                                      size_t& out_written, size_t start_idx, size_t end_idx) const {
  out_written = 0U;
  const size_t clamped_end = std::min(end_idx, descs.size());
  if (start_idx > clamped_end) {
    return false;
  }

  const std::span<const VirtqDesc> slice =
      std::span<const VirtqDesc>(descs).subspan(start_idx, clamped_end - start_idx);
  return ScatterSpansToDescs(transport, slice, spans, out_written);
}

bool VirtqChain::ScatterToDescs(VirtioTransportAccess& transport, std::span<const VirtqDesc> descs,
                                std::span<const uint8_t> src, size_t& out_written) {
  const std::array<std::span<const uint8_t>, 1> single = {src};
  return ScatterSpansToDescs(transport, descs, single, out_written);
}

// =============================================================================
// VirtioTransportAccess
// =============================================================================

bool VirtioTransportAccess::QueueReady(uint32_t queue_idx) const noexcept {
  return dev_.QueueReadyLocked(queue_idx);
}

uint32_t VirtioTransportAccess::QueueSize(uint32_t queue_idx) const noexcept {
  return dev_.QueueSizeLocked(queue_idx);
}

uint64_t VirtioTransportAccess::DriverFeatures() const noexcept {
  return dev_.driver_features_;
}

bool VirtioTransportAccess::PopAvail(uint32_t queue_idx, VirtqChain& out_chain) {
  return dev_.PopAvailLocked(queue_idx, out_chain);
}

bool VirtioTransportAccess::PushUsed(uint32_t queue_idx, uint16_t head_idx,
                                     uint32_t bytes_written) {
  return dev_.PushUsedLocked(queue_idx, head_idx, bytes_written);
}

void VirtioTransportAccess::RaiseUsedIrq() {
  dev_.RaiseUsedIrqLocked();
}

void VirtioTransportAccess::NotifyConfigChange() {
  dev_.NotifyConfigChangeLocked();
}

bool VirtioTransportAccess::DmaRead(uint64_t paddr, void* dst, size_t len) const {
  return dev_.DmaReadLocked(paddr, dst, len);
}

bool VirtioTransportAccess::DmaWrite(uint64_t paddr, const void* src, size_t len) {
  return dev_.DmaWriteLocked(paddr, src, len);
}

uint8_t* VirtioTransportAccess::DramHostPtr(uint64_t paddr, size_t len) const {
  return dev_.bus_.DramHostPtr(paddr, len);
}

void VirtioTransportAccess::NotifyCodePages(uint64_t paddr, size_t len) const {
  dev_.NotifyCodePagesLocked(paddr, len);
}

// =============================================================================
// VirtioMmioDevice
// =============================================================================

VirtioMmioDevice::VirtioMmioDevice(AddressSpace& bus, Plic& plic, uint32_t irq,
                                   std::unique_ptr<VirtioDeviceBackend> backend,
                                   std::function<void(uint64_t paddr)> on_code_page_write)
    : bus_(bus),
      plic_(plic),
      irq_(irq),
      backend_(std::move(backend)),
      on_code_page_write_(std::move(on_code_page_write)) {
  if (backend_ != nullptr) {
    const auto configs = backend_->QueueConfigs();
    queues_.reserve(configs.size());
    for (const VirtqueueConfig& cfg : configs) {
      QueueState q{};
      q.max_size = cfg.max_size;
      queues_.push_back(q);
    }
  }
}

VirtioMmioDevice::~VirtioMmioDevice() {
  // Phase 1 & 2: cancel and drain all async backend workers while `mu_` and
  // `queues_` remain intact, then explicitly destroy `backend_` BEFORE `mu_`
  // is destroyed so any backend destructor unregistering pool callbacks cannot
  // race with `WithLockedAccess`.
  {
    std::unique_lock<std::mutex> lock(mu_);
    ResetAndDrain(lock);
  }
  backend_.reset();
}

uint32_t VirtioMmioDevice::DeviceId() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return (backend_ != nullptr) ? backend_->DeviceId() : 0U;
}

bool VirtioMmioDevice::IsDriverOkAndQueueReady(uint32_t queue_idx) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return (status_ & kStatusDriverOk) != 0U && QueueReadyLocked(queue_idx);
}

void VirtioMmioDevice::Reset() {
  std::unique_lock<std::mutex> lock(mu_);
  ResetAndDrain(lock);
}

void VirtioMmioDevice::ResetAndDrain(std::unique_lock<std::mutex>& lock) {
  // Serialize concurrent resets from sibling harts or teardown paths so only
  // one caller drives `DrainAsync()` at a time.
  reset_cv_.wait(lock, [this]() { return !resetting_; });

  resetting_ = true;
  ResetLocked();

  // Release `mu_` before blocking in `DrainAsync()` so stale async workers can
  // enter `WithLockedAccess`, observe the bumped reset generation, and exit
  // without AB-BA deadlocking against this reset caller.
  VirtioDeviceBackend* const backend = backend_.get();
  lock.unlock();
  if (backend != nullptr) {
    backend->DrainAsync();
  }
  lock.lock();

  resetting_ = false;
  reset_cv_.notify_all();
}

void VirtioMmioDevice::ResetLocked() {
  status_ = 0U;
  device_features_sel_ = 0U;
  driver_features_sel_ = 0U;
  driver_features_ = 0ULL;
  queue_sel_ = 0U;
  interrupt_status_ = 0U;
  config_generation_ = 0U;

  for (QueueState& q : queues_) {
    q.Reset();
  }

  if (backend_ != nullptr) {
    backend_->OnReset();
  }

  // Strict lock hierarchy: `VirtioMmioDevice::mu_` -> `Plic::mu_`.
  plic_.SetIrq(irq_, false);
}

void VirtioMmioDevice::NotifyCodePagesLocked(uint64_t paddr, size_t len) const {
  if (len == 0U || !on_code_page_write_) {
    return;
  }

  uint64_t end_paddr = 0ULL;
  if (!CheckedAddU64(paddr, static_cast<uint64_t>(len) - 1ULL, end_paddr)) {
    return;
  }

  uint64_t page = paddr & ~kPageMask;
  const uint64_t last_page = end_paddr & ~kPageMask;
  while (true) {
    if (bus_.IsCodePage(page)) {
      on_code_page_write_(page);
    }
    if (page == last_page) {
      break;
    }
    page += kPageSize;
  }
}

bool VirtioMmioDevice::DmaReadLocked(uint64_t paddr, void* dst, size_t len) const {
  if (len == 0U) {
    return true;
  }

  const uint8_t* src = bus_.DramHostPtr(paddr, len);
  if (src == nullptr) {
    return false;
  }

  std::memcpy(dst, src, len);
  return true;
}

bool VirtioMmioDevice::DmaWriteLocked(uint64_t paddr, const void* src, size_t len) {
  if (len == 0U) {
    return true;
  }

  uint8_t* dst = bus_.DramHostPtr(paddr, len);
  if (dst == nullptr) {
    return false;
  }

  std::memcpy(dst, src, len);
  NotifyCodePagesLocked(paddr, len);
  return true;
}

bool VirtioMmioDevice::ReadDescAt(uint64_t table_paddr, uint16_t idx, VirtqDesc& out) const {
  std::array<uint8_t, kDescBytes> raw{};
  const uint64_t offset = static_cast<uint64_t>(idx) * kDescBytes;
  uint64_t desc_paddr = 0ULL;
  if (!CheckedAddU64(table_paddr, offset, desc_paddr)) {
    return false;
  }

  if (!DmaReadLocked(desc_paddr, raw.data(), raw.size())) {
    return false;
  }

  std::memcpy(&out.addr, raw.data() + 0U, sizeof(out.addr));
  std::memcpy(&out.len, raw.data() + 8U, sizeof(out.len));
  std::memcpy(&out.flags, raw.data() + 12U, sizeof(out.flags));
  std::memcpy(&out.next, raw.data() + 14U, sizeof(out.next));
  return true;
}

bool VirtioMmioDevice::ExpandIndirectTable(const VirtqDesc& indirect_desc,
                                           std::vector<VirtqDesc>& out_descs) const {
  // VirtIO 1.2 §2.7.5.3: indirect descriptor must not chain further in the main
  // table and must size an exact, non-empty, bounded array of 16-byte descriptors.
  if ((indirect_desc.flags & kDescFlagNext) != 0U || indirect_desc.len == 0U ||
      (indirect_desc.len % kDescBytes) != 0U) {
    return false;
  }

  const uint32_t entry_count = static_cast<uint32_t>(indirect_desc.len / kDescBytes);
  if (entry_count == 0U || entry_count > kMaxIndirectDescriptors) {
    return false;
  }

  uint16_t cur = 0U;
  for (uint32_t step = 0U; step < entry_count; ++step) {
    VirtqDesc desc{};
    if (!ReadDescAt(indirect_desc.addr, cur, desc)) {
      return false;
    }

    // Nested indirect tables are explicitly forbidden by VirtIO 1.2 §2.7.5.3.
    if ((desc.flags & kDescFlagIndirect) != 0U) {
      return false;
    }

    out_descs.push_back(desc);
    if ((desc.flags & kDescFlagNext) == 0U) {
      return true;
    }

    // Reject out-of-range links and descriptor cycles inside the indirect table.
    if (desc.next >= entry_count || step + 1U == entry_count) {
      return false;
    }
    cur = desc.next;
  }

  return false;
}

bool VirtioMmioDevice::CollectChainLocked(const QueueState& q, uint16_t head_idx,
                                          std::vector<VirtqDesc>& out_descs) const {
  out_descs.clear();
  uint16_t cur = head_idx;

  for (uint32_t step = 0U; step < q.num; ++step) {
    if (cur >= q.num) {
      out_descs.clear();
      return false;
    }

    VirtqDesc desc{};
    if (!ReadDescAt(q.desc, cur, desc)) {
      out_descs.clear();
      return false;
    }

    if ((desc.flags & kDescFlagIndirect) != 0U) {
      if (!ExpandIndirectTable(desc, out_descs)) {
        out_descs.clear();
        return false;
      }
      return !out_descs.empty();
    }

    out_descs.push_back(desc);
    if ((desc.flags & kDescFlagNext) == 0U) {
      return !out_descs.empty();
    }

    if (step + 1U == q.num) {
      out_descs.clear();
      return false;
    }
    cur = desc.next;
  }

  out_descs.clear();
  return false;
}

bool VirtioMmioDevice::QueueReadyLocked(uint32_t queue_idx) const noexcept {
  return queue_idx < queues_.size() && queues_[queue_idx].ready && queues_[queue_idx].num > 0U;
}

uint32_t VirtioMmioDevice::QueueSizeLocked(uint32_t queue_idx) const noexcept {
  return (queue_idx < queues_.size()) ? queues_[queue_idx].num : 0U;
}

bool VirtioMmioDevice::PopAvailLocked(uint32_t queue_idx, VirtqChain& out_chain) {
  out_chain.descs.clear();
  if (!QueueReadyLocked(queue_idx)) {
    return false;
  }

  QueueState& q = queues_[queue_idx];

  // `avail->idx` lives at offset +2 in the Driver Area (`QueueDriver`).
  uint64_t avail_idx_paddr = 0ULL;
  if (!CheckedAddU64(q.driver, 2ULL, avail_idx_paddr)) {
    return false;
  }

  uint16_t avail_idx = 0U;
  if (!AtomicLoadRingU16Acquire(bus_, avail_idx_paddr, avail_idx)) {
    return false;
  }

  if (q.last_avail_idx == avail_idx) {
    return false;
  }

  const uint16_t avail_slot =
      static_cast<uint16_t>(q.last_avail_idx % static_cast<uint16_t>(q.num));
  uint64_t avail_elem_paddr = 0ULL;
  if (!CheckedAddU64(q.driver, 4ULL + static_cast<uint64_t>(avail_slot) * 2ULL, avail_elem_paddr)) {
    return false;
  }

  uint16_t head_idx = 0U;
  if (!DmaReadLocked(avail_elem_paddr, &head_idx, sizeof(head_idx))) {
    return false;
  }
  ++q.last_avail_idx;

  out_chain.head_idx = head_idx;
  if (!CollectChainLocked(q, head_idx, out_chain.descs)) {
    out_chain.descs.clear();
    return false;
  }

  return true;
}

bool VirtioMmioDevice::PushUsedLocked(uint32_t queue_idx, uint16_t head_idx,
                                      uint32_t bytes_written) {
  if (!QueueReadyLocked(queue_idx)) {
    return false;
  }

  const QueueState& q = queues_[queue_idx];
  uint64_t used_idx_paddr = 0ULL;
  if (!CheckedAddU64(q.device, 2ULL, used_idx_paddr)) {
    return false;
  }

  uint16_t used_idx = 0U;
  if (!DmaReadLocked(used_idx_paddr, &used_idx, sizeof(used_idx))) {
    return false;
  }

  const uint16_t used_slot = static_cast<uint16_t>(used_idx % static_cast<uint16_t>(q.num));
  uint64_t elem_paddr = 0ULL;
  uint64_t elem_len_paddr = 0ULL;
  if (!CheckedAddU64(q.device, 4ULL + static_cast<uint64_t>(used_slot) * 8ULL, elem_paddr) ||
      !CheckedAddU64(elem_paddr, 4ULL, elem_len_paddr)) {
    return false;
  }

  const uint32_t elem_id = static_cast<uint32_t>(head_idx);
  if (!DmaWriteLocked(elem_paddr, &elem_id, sizeof(elem_id)) ||
      !DmaWriteLocked(elem_len_paddr, &bytes_written, sizeof(bytes_written))) {
    return false;
  }

  // Publish `used->idx` with release semantics so DMA payload and `used.ring`
  // writes (plus any SMC invalidations) are visible before `used->idx` advances.
  const uint16_t next_used_idx = static_cast<uint16_t>(used_idx + 1U);
  if (!AtomicStoreRingU16Release(bus_, used_idx_paddr, next_used_idx)) {
    return false;
  }

  NotifyCodePagesLocked(used_idx_paddr, sizeof(next_used_idx));
  return true;
}

void VirtioMmioDevice::RaiseUsedIrqLocked() {
  interrupt_status_ |= kIrqUsedRing;
  plic_.SetIrq(irq_, true);
}

void VirtioMmioDevice::NotifyConfigChangeLocked() {
  ++config_generation_;
  interrupt_status_ |= kIrqConfigChange;
  plic_.SetIrq(irq_, true);
}

uint64_t VirtioMmioDevice::ReadLocked(uint64_t offset, uint8_t size) const {
  if (!IsValidAccessSize(size) || offset >= kSize) {
    return 0ULL;
  }

  // Device-specific config space (`0x100..0xFFF`) supports 1/2/4/8-byte reads.
  if (offset >= kRegConfigBase) {
    return (backend_ != nullptr) ? backend_->ReadConfig(offset - kRegConfigBase, size) : 0ULL;
  }

  // Standard VirtIO-MMIO v2 control registers require aligned 32-bit accesses.
  if (size != 4U || (offset & 3ULL) != 0ULL) {
    return 0ULL;
  }

  switch (offset) {
    case kRegMagicValue:
      return static_cast<uint64_t>(kMagicValue);

    case kRegVersion:
      return static_cast<uint64_t>(kVersion);

    case kRegDeviceId:
      return (backend_ != nullptr) ? static_cast<uint64_t>(backend_->DeviceId()) : 0ULL;

    case kRegVendorId:
      return static_cast<uint64_t>(kVendorIdQemu);

    case kRegDeviceFeatures: {
      if (backend_ == nullptr) {
        return 0ULL;
      }
      const uint64_t features =
          backend_->DeviceFeatures() | kFeatureVersion1 | kFeatureIndirectDesc;
      if (device_features_sel_ == 0U) {
        return static_cast<uint64_t>(static_cast<uint32_t>(features & 0xFFFF'FFFFULL));
      }
      if (device_features_sel_ == 1U) {
        return static_cast<uint64_t>(static_cast<uint32_t>(features >> 32));
      }
      return 0ULL;
    }

    case kRegQueueNumMax:
      return (queue_sel_ < queues_.size()) ? static_cast<uint64_t>(queues_[queue_sel_].max_size)
                                           : 0ULL;

    case kRegQueueReady:
      return (queue_sel_ < queues_.size() && queues_[queue_sel_].ready) ? 1ULL : 0ULL;

    case kRegInterruptStatus:
      return static_cast<uint64_t>(interrupt_status_);

    case kRegStatus:
      // Per VirtIO 1.2 §4.2.2.1, report non-zero status until the device has
      // finished resetting (`DrainAsync()` completed) so SMP drivers polling
      // `Status == 0` wait cleanly before re-initializing queues.
      return resetting_ ? 1ULL : static_cast<uint64_t>(status_);

    case kRegConfigGeneration:
      return static_cast<uint64_t>(config_generation_);

    default:
      return 0ULL;
  }
}

uint64_t VirtioMmioDevice::Read(uint64_t offset, uint8_t size) {
  std::lock_guard<std::mutex> lock(mu_);
  return ReadLocked(offset, size);
}

uint64_t VirtioMmioDevice::Peek(uint64_t offset, uint8_t size) {
  std::lock_guard<std::mutex> lock(mu_);
  return ReadLocked(offset, size);
}

void VirtioMmioDevice::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (!IsValidAccessSize(size) || offset >= kSize) {
    return;
  }

  std::unique_lock<std::mutex> lock(mu_);

  // Allow concurrent guest `Status = 0` writes to serialize through the two-phase
  // reset gate; ignore all other guest MMIO writes while a reset drain is active
  // so sibling harts cannot re-initialize queues or submit requests mid-drain.
  if (offset == kRegStatus && size == 4U && static_cast<uint32_t>(value) == 0U) {
    ResetAndDrain(lock);
    return;
  }
  if (resetting_) {
    return;
  }

  if (offset >= kRegConfigBase) {
    if (backend_ != nullptr) {
      backend_->WriteConfig(offset - kRegConfigBase, size, value);
    }
    return;
  }

  if (size != 4U || (offset & 3ULL) != 0ULL) {
    return;
  }

  const uint32_t val32 = static_cast<uint32_t>(value);

  switch (offset) {
    case kRegDeviceFeaturesSel:
      device_features_sel_ = val32;
      return;

    case kRegDriverFeatures:
      if (driver_features_sel_ == 0U) {
        SetLowU32(driver_features_, val32);
      } else if (driver_features_sel_ == 1U) {
        SetHighU32(driver_features_, val32);
      }
      return;

    case kRegDriverFeaturesSel:
      driver_features_sel_ = val32;
      return;

    case kRegQueueSel:
      queue_sel_ = val32;
      return;

    case kRegQueueNum:
      // VirtIO 1.2 §2.6 requires split virtqueue sizes to be a power of 2 and
      // at most 32768 (in addition to `QueueNumMax`).
      if (queue_sel_ < queues_.size() && std::has_single_bit(val32) && val32 <= 32768U &&
          val32 <= queues_[queue_sel_].max_size) {
        queues_[queue_sel_].num = val32;
      }
      return;

    case kRegQueueReady:
      if (queue_sel_ < queues_.size()) {
        queues_[queue_sel_].ready = (val32 & 1U) != 0U;
      }
      return;

    case kRegQueueNotify:
      if (backend_ != nullptr && QueueReadyLocked(val32)) {
        VirtioTransportAccess access(*this);
        backend_->OnQueueNotify(val32, access);
      }
      return;

    case kRegInterruptAck:
      interrupt_status_ &= ~val32;
      plic_.SetIrq(irq_, interrupt_status_ != 0U);
      return;

    case kRegStatus:
      status_ = val32 & 0xFFU;
      return;

    case kRegQueueDescLow:
      if (queue_sel_ < queues_.size()) {
        SetLowU32(queues_[queue_sel_].desc, val32);
      }
      return;

    case kRegQueueDescHigh:
      if (queue_sel_ < queues_.size()) {
        SetHighU32(queues_[queue_sel_].desc, val32);
      }
      return;

    case kRegQueueDriverLow:
      if (queue_sel_ < queues_.size()) {
        SetLowU32(queues_[queue_sel_].driver, val32);
      }
      return;

    case kRegQueueDriverHigh:
      if (queue_sel_ < queues_.size()) {
        SetHighU32(queues_[queue_sel_].driver, val32);
      }
      return;

    case kRegQueueDeviceLow:
      if (queue_sel_ < queues_.size()) {
        SetLowU32(queues_[queue_sel_].device, val32);
      }
      return;

    case kRegQueueDeviceHigh:
      if (queue_sel_ < queues_.size()) {
        SetHighU32(queues_[queue_sel_].device, val32);
      }
      return;

    default:
      return;
  }
}

}  // namespace prism
