// =============================================================================
// devices/virtio_fs.cpp — VirtIO-MMIO v2 Filesystem Device Backend (VirtIO 1.2)
// =============================================================================

#include "devices/virtio_fs.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <utility>

#include "devices/async_io_pool.hpp"
#include "fs/fuse_abi_translate.hpp"

namespace prism {

namespace {

constexpr std::array<VirtqueueConfig, 2> kFsQueues = {
    VirtqueueConfig{.max_size = VirtioFsBackend::kHiprioQueueMax},
    VirtqueueConfig{.max_size = VirtioFsBackend::kRequestQueueMax},
};

// Cap thread-local FUSE response buffer retention at 4 MiB per worker thread.
constexpr size_t kMaxRetainedScratchBytes = 4U * 1024U * 1024U;

// Partitions a VirtIO-FS descriptor chain into device-readable request prefix
// and device-writable response suffix, enforcing `kMaxRequestBytes` and
// saturating `out_total_out` at `kMaxResponseBytes` via overflow-safe math.
bool PartitionDescriptors(const std::vector<VirtqDesc>& descs, size_t& out_write_start,
                          size_t& out_total_in, size_t& out_total_out) noexcept {
  out_write_start = 0U;
  out_total_in = 0U;
  out_total_out = 0U;
  bool seen_writable = false;

  for (size_t i = 0U; i < descs.size(); ++i) {
    const VirtqDesc& desc = descs[i];
    const bool is_write = (desc.flags & VirtioMmioDevice::kDescFlagWrite) != 0U;

    if (!is_write) {
      if (seen_writable) {
        // VirtIO 1.2 §2.7.5 forbids device-readable descriptors after writable ones.
        return false;
      }
      if (out_total_in > VirtioFsBackend::kMaxRequestBytes ||
          desc.len > VirtioFsBackend::kMaxRequestBytes - out_total_in) {
        return false;
      }
      out_total_in += desc.len;
      out_write_start = i + 1U;
    } else {
      seen_writable = true;
      // Saturate `total_out` at `kMaxResponseBytes` via overflow-safe subtraction
      // so huge or wrapping writable descriptors never force unbounded allocation.
      if (out_total_out >= VirtioFsBackend::kMaxResponseBytes ||
          desc.len >= VirtioFsBackend::kMaxResponseBytes - out_total_out) {
        out_total_out = VirtioFsBackend::kMaxResponseBytes;
      } else {
        out_total_out += desc.len;
      }
    }
  }

  return out_total_in >= sizeof(fuse::FuseInHeader);
}

}  // namespace

VirtioFsBackend::VirtioFsBackend(std::unique_ptr<FuseServer> server) : server_(std::move(server)) {
  assert(server_ != nullptr);

  pending_redrain_[kQueueHiprio].store(false, std::memory_order_relaxed);
  pending_redrain_[kQueueRequest].store(false, std::memory_order_relaxed);

  // Populate VirtIO 1.2 §5.11.4 `struct virtio_fs_config`:
  //   [0..35]  UTF-8 mount tag (zero-padded when shorter than 36 bytes)
  //   [36..39] little-endian `num_request_queues = 1`
  config_bytes_.fill(0U);
  const std::string& tag = server_->Config().tag;
  const size_t copy_len = std::min(tag.size(), fuse::kMaxTagLength);
  std::memcpy(config_bytes_.data(), tag.data(), copy_len);

  const uint32_t num_queues = kNumRequestQueues;
  std::memcpy(config_bytes_.data() + fuse::kMaxTagLength, &num_queues, sizeof(num_queues));
}

VirtioFsBackend::~VirtioFsBackend() {
  DetachAsyncIo();
}

void VirtioFsBackend::DetachAsyncIo() {
  if (pool_ != nullptr && capacity_watcher_id_ != 0ULL) {
    pool_->UnregisterCapacityWatcher(capacity_watcher_id_);
    capacity_watcher_id_ = 0ULL;
  }

  DrainAsync();
  pool_ = nullptr;
  transport_ = nullptr;
}

void VirtioFsBackend::AttachAsyncIo(AsyncIoPool* pool, VirtioMmioDevice* transport) {
  DetachAsyncIo();

  if (pool == nullptr || transport == nullptr) {
    return;
  }

  pool_ = pool;
  transport_ = transport;

  // Register a capacity watcher so cross-device saturation on the shared
  // `AsyncIoPool` automatically wakes any waiting hiprio/request queues.
  capacity_watcher_id_ = pool_->RegisterCapacityWatcher([this]() {
    if (!pending_redrain_[kQueueHiprio].load(std::memory_order_acquire) &&
        !pending_redrain_[kQueueRequest].load(std::memory_order_acquire)) {
      return;
    }

    transport_->WithLockedAccess([this](VirtioTransportAccess& access) {
      if (pending_redrain_[kQueueHiprio].load(std::memory_order_acquire)) {
        OnQueueNotifyAsync(kQueueHiprio, access);
      }
      if (pending_redrain_[kQueueRequest].load(std::memory_order_acquire)) {
        OnQueueNotifyAsync(kQueueRequest, access);
      }
    });
  });
}

uint32_t VirtioFsBackend::DeviceId() const noexcept {
  return (server_ != nullptr) ? kDeviceIdFs : 0U;
}

uint64_t VirtioFsBackend::DeviceFeatures() const noexcept {
  // Transport automatically ORs in `VIRTIO_F_VERSION_1 | VIRTIO_F_INDIRECT_DESC`.
  // `VIRTIO_FS_F_NOTIFICATION` is intentionally omitted (no notification queue).
  return 0ULL;
}

std::span<const VirtqueueConfig> VirtioFsBackend::QueueConfigs() const noexcept {
  return kFsQueues;
}

uint64_t VirtioFsBackend::ReadConfig(uint64_t offset, uint8_t size) const {
  if (size == 0U || size > 8U) {
    return 0ULL;
  }

  uint64_t result = 0ULL;
  for (uint8_t i = 0U; i < size; ++i) {
    const uint64_t pos = offset + i;
    if (pos < config_bytes_.size()) {
      result |= static_cast<uint64_t>(config_bytes_[static_cast<size_t>(pos)]) << (i * 8U);
    }
  }

  return result;
}

void VirtioFsBackend::OnQueueNotifySync(uint32_t queue_idx, VirtioTransportAccess& transport) {
  bool completed_any = false;
  VirtqChain chain{};
  while (transport.PopAvail(queue_idx, chain)) {
    const uint32_t bytes_written = ProcessChainSync(chain, transport);
    (void)transport.PushUsed(queue_idx, chain.head_idx, bytes_written);
    completed_any = true;
  }

  if (completed_any) {
    transport.RaiseUsedIrq();
  }
}

void VirtioFsBackend::OnQueueNotifyAsync(uint32_t queue_idx, VirtioTransportAccess& transport) {
  VirtqChain chain{};
  chain.descs.reserve(8U);

  bool completed_inline = false;

  while (true) {
    // Reserve bounded queue capacity BEFORE popping from `avail` so backpressure
    // never drops descriptor chains and never executes FUSE syscalls under `mu_`.
    if (!pool_->TryReserve()) {
      pending_redrain_[queue_idx].store(true, std::memory_order_release);
      break;
    }

    if (!transport.PopAvail(queue_idx, chain)) {
      pool_->CancelReservation();
      pending_redrain_[queue_idx].store(false, std::memory_order_release);
      break;
    }

    auto complete_invalid_inline = [&]() {
      pool_->CancelReservation();
      if (transport.PushUsed(queue_idx, chain.head_idx, 0U)) {
        completed_inline = true;
      }
    };

    size_t write_start = 0U;
    size_t total_in = 0U;
    size_t total_out = 0U;
    if (!PartitionDescriptors(chain.descs, write_start, total_in, total_out)) {
      complete_invalid_inline();
      continue;
    }

    AsyncFsJob job{};
    job.gen = reset_gen_.load(std::memory_order_acquire);
    job.queue_idx = queue_idx;
    job.head_idx = chain.head_idx;
    job.total_out = total_out;
    job.in_buf.resize(total_in);

    size_t in_off = 0U;
    bool dma_ok = true;
    for (size_t i = 0U; i < write_start; ++i) {
      const VirtqDesc& desc = chain.descs[i];
      if (desc.len == 0U) {
        continue;
      }
      if (!transport.DmaRead(desc.addr, job.in_buf.data() + in_off, desc.len)) {
        dma_ok = false;
        break;
      }
      in_off += desc.len;
    }

    if (!dma_ok) {
      complete_invalid_inline();
      continue;
    }

    job.out_descs.reserve(chain.descs.size() - write_start);
    for (size_t i = write_start; i < chain.descs.size(); ++i) {
      const VirtqDesc& desc = chain.descs[i];
      if (desc.len > 0U) {
        job.out_descs.push_back(OutDesc{.addr = desc.addr, .len = desc.len});
      }
    }

    {
      // Strict lock order: `VirtioMmioDevice::mu_` -> `async_mu_`.
      std::lock_guard<std::mutex> lock(async_mu_);
      ++in_flight_;
    }

    pool_->SubmitReserved(
        [this, job = std::move(job)]() mutable { ExecuteAsyncJob(std::move(job)); });
  }

  if (completed_inline) {
    transport.RaiseUsedIrq();
  }
}

void VirtioFsBackend::ExecuteAsyncJob(AsyncFsJob job) {
  struct InFlightGuard {
    VirtioFsBackend& self;
    ~InFlightGuard() {
      std::lock_guard<std::mutex> lock(self.async_mu_);
      if (self.in_flight_ > 0U) {
        --self.in_flight_;
      }
      if (self.in_flight_ == 0U) {
        self.drain_cv_.notify_all();
      }
    }
  } guard{*this};

  // Drop stale jobs queued prior to a guest device reset before touching the host fs.
  if (reset_gen_.load(std::memory_order_acquire) != job.gen) {
    return;
  }

  thread_local std::vector<uint8_t> tls_out_buf;
  server_->HandleRequest(job.in_buf, tls_out_buf, job.total_out);

  transport_->WithLockedAccess([&](VirtioTransportAccess& access) {
    // Re-check reset generation under `VirtioMmioDevice::mu_` so a concurrent
    // reset never observes stale DMA writes, used entries, or IRQs.
    if (reset_gen_.load(std::memory_order_acquire) != job.gen) {
      return;
    }

    size_t out_off = 0U;
    if (!tls_out_buf.empty()) {
      for (const OutDesc& desc : job.out_descs) {
        if (out_off >= tls_out_buf.size()) {
          break;
        }
        const size_t chunk = std::min<size_t>(desc.len, tls_out_buf.size() - out_off);
        if (!access.DmaWrite(desc.addr, tls_out_buf.data() + out_off, chunk)) {
          break;
        }
        out_off += chunk;
      }
    }

    if (access.PushUsed(job.queue_idx, job.head_idx, static_cast<uint32_t>(out_off))) {
      access.RaiseUsedIrq();
    }

    if (pending_redrain_[job.queue_idx].load(std::memory_order_acquire)) {
      OnQueueNotifyAsync(job.queue_idx, access);
    }
  });

  if (tls_out_buf.capacity() > kMaxRetainedScratchBytes) {
    std::vector<uint8_t>().swap(tls_out_buf);
  }
}

void VirtioFsBackend::OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) {
  if (server_ == nullptr || (queue_idx != kQueueHiprio && queue_idx != kQueueRequest)) {
    return;
  }

  if (pool_ == nullptr || transport_ == nullptr) {
    OnQueueNotifySync(queue_idx, transport);
    return;
  }

  OnQueueNotifyAsync(queue_idx, transport);
}

void VirtioFsBackend::OnReset() {
  reset_gen_.fetch_add(1U, std::memory_order_acq_rel);
  pending_redrain_[kQueueHiprio].store(false, std::memory_order_release);
  pending_redrain_[kQueueRequest].store(false, std::memory_order_release);

  if (pool_ == nullptr || transport_ == nullptr) {
    if (server_ != nullptr) {
      server_->Reset();
    }
    return;
  }

  // Defer `FuseServer::Reset()` to `DrainAsync()` (outside `VirtioMmioDevice::mu_`)
  // so no worker still executing `HandleRequest()` races with handle teardown.
  needs_server_reset_.store(true, std::memory_order_release);
}

void VirtioFsBackend::DrainAsync() {
  {
    std::unique_lock<std::mutex> lock(async_mu_);
    drain_cv_.wait(lock, [this]() { return in_flight_ == 0U; });
  }

  if (needs_server_reset_.exchange(false, std::memory_order_acq_rel) && server_ != nullptr) {
    server_->Reset();
  }
}

uint32_t VirtioFsBackend::ProcessChainSync(const VirtqChain& chain,
                                           VirtioTransportAccess& transport) {
  size_t write_start = 0U;
  size_t total_in = 0U;
  size_t total_out = 0U;
  if (!PartitionDescriptors(chain.descs, write_start, total_in, total_out)) {
    return 0U;
  }

  // Gather all device-readable descriptors into `in_buf_`.
  in_buf_.resize(total_in);
  size_t in_off = 0U;
  for (size_t i = 0U; i < write_start; ++i) {
    const VirtqDesc& desc = chain.descs[i];
    if (desc.len == 0U) {
      continue;
    }
    if (!transport.DmaRead(desc.addr, in_buf_.data() + in_off, desc.len)) {
      return 0U;
    }
    in_off += desc.len;
  }

  // Execute the FUSE request synchronously against the sandboxed `FuseServer`.
  server_->HandleRequest(in_buf_, out_buf_, total_out);

  // No-reply opcodes (`FORGET` / `BATCH_FORGET`) leave `out_buf_` empty and
  // legitimately have zero device-writable descriptors.
  if (out_buf_.empty()) {
    return 0U;
  }

  // Scatter-write `out_buf_` into device-writable descriptors. `DmaWrite`
  // automatically notifies JIT SMC code pages for every modified guest page.
  size_t out_off = 0U;
  for (size_t i = write_start; i < chain.descs.size() && out_off < out_buf_.size(); ++i) {
    const VirtqDesc& desc = chain.descs[i];
    if (desc.len == 0U) {
      continue;
    }
    const size_t chunk = std::min<size_t>(desc.len, out_buf_.size() - out_off);
    if (!transport.DmaWrite(desc.addr, out_buf_.data() + out_off, chunk)) {
      return static_cast<uint32_t>(out_off);
    }
    out_off += chunk;
  }

  return static_cast<uint32_t>(out_off);
}

}  // namespace prism
