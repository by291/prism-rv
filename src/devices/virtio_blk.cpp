// =============================================================================
// devices/virtio_blk.cpp — VirtIO-MMIO v2 Block Device Backend Implementation
// =============================================================================

#include "devices/virtio_blk.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include "core/types.hpp"
#include "devices/async_io_pool.hpp"

namespace prism {
namespace {

constexpr std::array<VirtqueueConfig, 1> kBlkQueueConfigs = {{
    VirtqueueConfig{.max_size = VirtioBlkBackend::kQueueNumMax},
}};

// Cap thread-local read scratch buffer retention at 4 MiB so occasional huge
// scatter-gather reads do not permanently pin excessive memory per worker.
constexpr size_t kMaxRetainedScratchBytes = 4U * 1024U * 1024U;

}  // namespace

VirtioBlkBackend::~VirtioBlkBackend() {
  DetachAsyncIo();
  CloseFileLocked();
}

void VirtioBlkBackend::CloseFileLocked() noexcept {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

void VirtioBlkBackend::DetachAsyncIo() {
  if (pool_ != nullptr && capacity_watcher_id_ != 0ULL) {
    pool_->UnregisterCapacityWatcher(capacity_watcher_id_);
    capacity_watcher_id_ = 0ULL;
  }

  DrainAsync();
  pool_ = nullptr;
  transport_ = nullptr;
}

void VirtioBlkBackend::AttachAsyncIo(AsyncIoPool* pool, VirtioMmioDevice* transport) {
  DetachAsyncIo();

  if (pool == nullptr || transport == nullptr) {
    return;
  }

  pool_ = pool;
  transport_ = transport;

  // Register a capacity watcher so if a sibling device saturates the shared
  // `AsyncIoPool` while this backend has `in_flight_ == 0`, freeing any slot
  // wakes this backend to re-drain its pending `avail` ring.
  capacity_watcher_id_ = pool_->RegisterCapacityWatcher([this]() {
    if (!pending_redrain_.load(std::memory_order_acquire)) {
      return;
    }

    transport_->WithLockedAccess([this](VirtioTransportAccess& access) {
      if (pending_redrain_.load(std::memory_order_acquire)) {
        OnQueueNotifyAsync(access);
      }
    });
  });
}

bool VirtioBlkBackend::AttachImage(const std::string& path) {
  DrainAsync();

  const int new_fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
  if (new_fd < 0) {
    return false;
  }

  struct stat st{};
  uint64_t size_bytes = 0ULL;
  if (::fstat(new_fd, &st) == 0 && st.st_size > 0) {
    size_bytes = static_cast<uint64_t>(st.st_size);
  } else {
    const off_t end_off = ::lseek(new_fd, 0, SEEK_END);
    if (end_off < 0) {
      ::close(new_fd);
      return false;
    }
    size_bytes = static_cast<uint64_t>(end_off);
  }

  {
    std::unique_lock<std::shared_mutex> lock(mem_mu_);
    mem_image_.clear();
  }

  CloseFileLocked();
  fd_ = new_fd;
  disk_size_bytes_ = size_bytes;
  return true;
}

void VirtioBlkBackend::AttachMemoryImage(std::vector<uint8_t> data) {
  DrainAsync();
  CloseFileLocked();

  std::unique_lock<std::shared_mutex> lock(mem_mu_);
  disk_size_bytes_ = static_cast<uint64_t>(data.size());
  mem_image_ = std::move(data);
}

uint32_t VirtioBlkBackend::DeviceId() const noexcept {
  // Per VirtIO 1.2 §4.2.2, an unpopulated MMIO slot reports `DeviceID == 0`.
  return HasImage() ? kDeviceIdBlk : 0U;
}

uint64_t VirtioBlkBackend::DeviceFeatures() const noexcept {
  return kFeatureFlush;
}

std::span<const VirtqueueConfig> VirtioBlkBackend::QueueConfigs() const noexcept {
  return kBlkQueueConfigs;
}

uint64_t VirtioBlkBackend::ReadConfig(uint64_t offset, uint8_t size) const {
  if (offset >= 8ULL) {
    return 0ULL;
  }

  const uint8_t avail = static_cast<uint8_t>(std::min<uint64_t>(size, 8ULL - offset));
  const uint64_t cap = CapacitySectors();
  return (cap >> (offset * 8ULL)) & WidthMask(avail);
}

bool VirtioBlkBackend::ReadDisk(uint64_t offset, uint8_t* dst, size_t len) const {
  if (offset > disk_size_bytes_ || len > disk_size_bytes_ - offset) {
    return false;
  }
  if (len == 0U) {
    return true;
  }

  if (fd_ >= 0) {
    size_t done = 0U;
    while (done < len) {
      const ssize_t n = ::pread(fd_, dst + done, len - done, static_cast<off_t>(offset + done));
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return false;
      }
      if (n == 0) {
        return false;  // Unexpected short read before EOF.
      }
      done += static_cast<size_t>(n);
    }
    return true;
  }

  std::shared_lock<std::shared_mutex> lock(mem_mu_);
  if (!mem_image_.empty()) {
    std::memcpy(dst, mem_image_.data() + offset, len);
    return true;
  }

  return false;
}

bool VirtioBlkBackend::WriteDisk(uint64_t offset, const uint8_t* src, size_t len) {
  if (offset > disk_size_bytes_ || len > disk_size_bytes_ - offset) {
    return false;
  }
  if (len == 0U) {
    return true;
  }

  if (fd_ >= 0) {
    size_t done = 0U;
    while (done < len) {
      const ssize_t n = ::pwrite(fd_, src + done, len - done, static_cast<off_t>(offset + done));
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return false;
      }
      if (n == 0) {
        return false;
      }
      done += static_cast<size_t>(n);
    }
    return true;
  }

  std::unique_lock<std::shared_mutex> lock(mem_mu_);
  if (!mem_image_.empty()) {
    std::memcpy(mem_image_.data() + offset, src, len);
    return true;
  }

  return false;
}

void VirtioBlkBackend::FlushDisk() const {
  if (fd_ < 0) {
    return;
  }

  while (::fsync(fd_) != 0 && errno == EINTR) {
  }
}

uint8_t VirtioBlkBackend::ExecuteBlkIoSync(const BlkReqHeader& req,
                                           const std::vector<VirtqDesc>& chain,
                                           VirtioTransportAccess& transport,
                                           uint32_t& bytes_written) {
  if (req.type == kReqFlush) {
    FlushDisk();
    return kStatusOk;
  }

  if (req.type != kReqIn && req.type != kReqOut) {
    return kStatusUnsupp;
  }

  const bool is_read = (req.type == kReqIn);
  const uint64_t max_sectors = disk_size_bytes_ / kSectorSize;
  if (req.sector > max_sectors) {
    return kStatusIoErr;
  }

  // Validate total request bytes upfront using overflow-safe subtraction so
  // multi-descriptor chains aliasing DRAM cannot exceed `kMaxRequestBytes` or
  // partially mutate disk/DRAM before failing.
  size_t total_bytes = 0U;
  for (size_t i = 1U; i + 1U < chain.size(); ++i) {
    const VirtqDesc& data_desc = chain[i];
    if (total_bytes > kMaxRequestBytes || data_desc.len > kMaxRequestBytes - total_bytes) {
      return kStatusIoErr;
    }
    total_bytes += data_desc.len;
  }

  uint64_t disk_offset = req.sector * kSectorSize;
  for (size_t i = 1U; i + 1U < chain.size(); ++i) {
    const VirtqDesc& data_desc = chain[i];
    const bool desc_writable = (data_desc.flags & VirtioMmioDevice::kDescFlagWrite) != 0U;
    if (desc_writable != is_read) {
      return kStatusIoErr;
    }

    if (disk_offset > disk_size_bytes_ || data_desc.len > disk_size_bytes_ - disk_offset) {
      return kStatusIoErr;
    }

    uint8_t* dram_ptr = transport.DramHostPtr(data_desc.addr, data_desc.len);
    if (dram_ptr == nullptr) {
      return kStatusIoErr;
    }

    if (is_read) {
      if (!ReadDisk(disk_offset, dram_ptr, data_desc.len)) {
        return kStatusIoErr;
      }
      transport.NotifyCodePages(data_desc.addr, data_desc.len);
      bytes_written += data_desc.len;
    } else {
      if (!WriteDisk(disk_offset, dram_ptr, data_desc.len)) {
        return kStatusIoErr;
      }
    }

    disk_offset += data_desc.len;
  }

  return kStatusOk;
}

uint32_t VirtioBlkBackend::ProcessChainSync(const VirtqChain& chain,
                                            VirtioTransportAccess& transport) {
  if (chain.descs.size() < 2U) {
    return 0U;
  }

  // Final descriptor must be device-writable and carry the 1-byte status result.
  const VirtqDesc& status_desc = chain.descs.back();
  if ((status_desc.flags & VirtioMmioDevice::kDescFlagWrite) == 0U || status_desc.len < 1U) {
    return 0U;
  }

  uint8_t req_status = kStatusIoErr;
  uint32_t bytes_written = 0U;

  // Descriptor 0 must be device-readable and carry the 16-byte `virtio_blk_req`.
  const VirtqDesc& hdr_desc = chain.descs.front();
  BlkReqHeader req{};
  if ((hdr_desc.flags & VirtioMmioDevice::kDescFlagWrite) == 0U && hdr_desc.len >= 16U &&
      transport.DmaRead(hdr_desc.addr, &req, sizeof(req))) {
    req_status = ExecuteBlkIoSync(req, chain.descs, transport, bytes_written);
  }

  if (transport.DmaWrite(status_desc.addr, &req_status, 1U)) {
    bytes_written += 1U;
  }
  return bytes_written;
}

void VirtioBlkBackend::OnQueueNotifySync(VirtioTransportAccess& transport) {
  VirtqChain chain;
  chain.descs.reserve(4U);

  bool processed_any = false;
  while (transport.PopAvail(0U, chain)) {
    const uint32_t bytes_written = ProcessChainSync(chain, transport);
    if (!transport.PushUsed(0U, chain.head_idx, bytes_written)) {
      break;
    }
    processed_any = true;
  }

  if (processed_any) {
    transport.RaiseUsedIrq();
  }
}

void VirtioBlkBackend::OnQueueNotifyAsync(VirtioTransportAccess& transport) {
  VirtqChain chain;
  chain.descs.reserve(4U);

  bool completed_inline = false;

  while (true) {
    // Reserve bounded queue capacity BEFORE popping from the guest `avail`
    // ring so a full pool leaves unpopped chains intact for automatic re-drain
    // instead of ever executing blocking I/O or flush barriers under `mu_`.
    if (!pool_->TryReserve()) {
      pending_redrain_.store(true, std::memory_order_release);
      break;
    }

    if (!transport.PopAvail(0U, chain)) {
      pool_->CancelReservation();
      pending_redrain_.store(false, std::memory_order_release);
      break;
    }

    // Helper to complete malformed or unsupported chains immediately without
    // consuming a worker thread.
    auto complete_error_inline = [&](bool has_status_desc, uint64_t status_addr,
                                     uint8_t status_byte) {
      pool_->CancelReservation();
      uint32_t bytes_written = 0U;
      if (has_status_desc && transport.DmaWrite(status_addr, &status_byte, 1U)) {
        bytes_written = 1U;
      }
      if (transport.PushUsed(0U, chain.head_idx, bytes_written)) {
        completed_inline = true;
      }
    };

    if (chain.descs.size() < 2U) {
      complete_error_inline(/*has_status_desc=*/false, 0ULL, kStatusIoErr);
      continue;
    }

    const VirtqDesc& status_desc = chain.descs.back();
    if ((status_desc.flags & VirtioMmioDevice::kDescFlagWrite) == 0U || status_desc.len < 1U) {
      complete_error_inline(/*has_status_desc=*/false, 0ULL, kStatusIoErr);
      continue;
    }

    const VirtqDesc& hdr_desc = chain.descs.front();
    BlkReqHeader req{};
    if ((hdr_desc.flags & VirtioMmioDevice::kDescFlagWrite) != 0U || hdr_desc.len < 16U ||
        !transport.DmaRead(hdr_desc.addr, &req, sizeof(req))) {
      complete_error_inline(/*has_status_desc=*/true, status_desc.addr, kStatusIoErr);
      continue;
    }

    if (req.type != kReqIn && req.type != kReqOut && req.type != kReqFlush) {
      complete_error_inline(/*has_status_desc=*/true, status_desc.addr, kStatusUnsupp);
      continue;
    }

    AsyncBlkJob job{};
    job.gen = reset_gen_.load(std::memory_order_acquire);
    job.head_idx = chain.head_idx;
    job.type = req.type;
    job.status_addr = status_desc.addr;

    if (req.type == kReqIn || req.type == kReqOut) {
      const bool is_read = (req.type == kReqIn);
      const uint64_t max_sectors = disk_size_bytes_ / kSectorSize;
      if (!HasImage() || req.sector > max_sectors) {
        complete_error_inline(/*has_status_desc=*/true, status_desc.addr, kStatusIoErr);
        continue;
      }

      bool valid_slices = true;
      size_t total_bytes = 0U;
      uint64_t disk_offset = req.sector * kSectorSize;
      job.slices.reserve(chain.descs.size() - 2U);

      for (size_t i = 1U; i + 1U < chain.descs.size(); ++i) {
        const VirtqDesc& data_desc = chain.descs[i];
        const bool desc_writable = (data_desc.flags & VirtioMmioDevice::kDescFlagWrite) != 0U;
        if (desc_writable != is_read) {
          valid_slices = false;
          break;
        }

        // Enforce `kMaxRequestBytes` across both reads and writes with
        // overflow-safe subtraction before touching `tls_read_buf` or disk I/O.
        if (total_bytes > kMaxRequestBytes || data_desc.len > kMaxRequestBytes - total_bytes) {
          valid_slices = false;
          break;
        }
        total_bytes += data_desc.len;

        if (disk_offset > disk_size_bytes_ || data_desc.len > disk_size_bytes_ - disk_offset) {
          valid_slices = false;
          break;
        }

        uint8_t* const host_ptr = transport.DramHostPtr(data_desc.addr, data_desc.len);
        if (host_ptr == nullptr) {
          valid_slices = false;
          break;
        }

        job.slices.push_back(IoSlice{
            .disk_offset = disk_offset,
            .guest_paddr = data_desc.addr,
            .host_ptr = host_ptr,
            .len = data_desc.len,
        });
        if (is_read) {
          job.total_read_bytes += data_desc.len;
        }
        disk_offset += data_desc.len;
      }

      if (!valid_slices) {
        complete_error_inline(/*has_status_desc=*/true, status_desc.addr, kStatusIoErr);
        continue;
      }
    }

    {
      // Strict lock order: `VirtioMmioDevice::mu_` -> `async_mu_`.
      std::lock_guard<std::mutex> lock(async_mu_);
      ++in_flight_;
      if (job.type == kReqOut) {
        job.write_seq = ++next_write_seq_;
        active_write_seqs_.push_back(job.write_seq);
      } else if (job.type == kReqFlush) {
        job.barrier_seq = next_write_seq_;
      }
    }

    pool_->SubmitReserved(
        [this, job = std::move(job)]() mutable { ExecuteAsyncJob(std::move(job)); });
  }

  if (completed_inline) {
    transport.RaiseUsedIrq();
  }
}

void VirtioBlkBackend::ExecuteAsyncJob(AsyncBlkJob job) {
  bool write_seq_cleared = (job.type != kReqOut);

  auto clear_write_seq = [&]() {
    if (write_seq_cleared) {
      return;
    }
    std::lock_guard<std::mutex> lock(async_mu_);
    const auto it = std::find(active_write_seqs_.begin(), active_write_seqs_.end(), job.write_seq);
    if (it != active_write_seqs_.end()) {
      active_write_seqs_.erase(it);
    }
    write_seq_cleared = true;
    drain_cv_.notify_all();
  };

  struct InFlightGuard {
    VirtioBlkBackend& self;
    std::function<void()> cleanup_write_seq;
    ~InFlightGuard() {
      cleanup_write_seq();
      std::lock_guard<std::mutex> lock(self.async_mu_);
      if (self.in_flight_ > 0U) {
        --self.in_flight_;
      }
      if (self.in_flight_ == 0U) {
        self.drain_cv_.notify_all();
      }
    }
  } guard{*this, clear_write_seq};

  // Abort early if the device was already reset while this job sat in the queue.
  if (reset_gen_.load(std::memory_order_acquire) != job.gen) {
    return;
  }

  thread_local std::vector<uint8_t> tls_read_buf;
  uint8_t req_status = kStatusOk;

  if (job.type == kReqIn) {
    tls_read_buf.resize(job.total_read_bytes);
    size_t buf_off = 0U;
    for (const IoSlice& slice : job.slices) {
      if (!ReadDisk(slice.disk_offset, tls_read_buf.data() + buf_off, slice.len)) {
        req_status = kStatusIoErr;
        break;
      }
      buf_off += slice.len;
    }
  } else if (job.type == kReqOut) {
    for (const IoSlice& slice : job.slices) {
      if (!WriteDisk(slice.disk_offset, slice.host_ptr, slice.len)) {
        req_status = kStatusIoErr;
        break;
      }
    }
    // Release write-barrier waiters immediately after `::pwrite` finishes, before
    // acquiring `VirtioMmioDevice::mu_` for completion.
    clear_write_seq();
  } else if (job.type == kReqFlush) {
    // Wait until every `kReqOut` submitted prior to this flush (`seq <= barrier_seq`)
    // has finished `WriteDisk`, or until a device reset cancels this job.
    {
      std::unique_lock<std::mutex> lock(async_mu_);
      drain_cv_.wait(lock, [this, &job]() {
        if (reset_gen_.load(std::memory_order_acquire) != job.gen) {
          return true;
        }
        return std::none_of(active_write_seqs_.begin(), active_write_seqs_.end(),
                            [&](uint64_t seq) { return seq <= job.barrier_seq; });
      });
    }

    if (reset_gen_.load(std::memory_order_acquire) != job.gen) {
      return;
    }
    FlushDisk();
  }

  transport_->WithLockedAccess([&](VirtioTransportAccess& access) {
    // Re-check reset generation under `VirtioMmioDevice::mu_` so a concurrent
    // guest reset never observes stale DMA writes, used entries, or IRQs.
    if (reset_gen_.load(std::memory_order_acquire) != job.gen) {
      return;
    }

    uint32_t bytes_written = 0U;
    if (job.type == kReqIn && req_status == kStatusOk) {
      size_t buf_off = 0U;
      for (const IoSlice& slice : job.slices) {
        if (!access.DmaWrite(slice.guest_paddr, tls_read_buf.data() + buf_off, slice.len)) {
          req_status = kStatusIoErr;
          break;
        }
        buf_off += slice.len;
        bytes_written += slice.len;
      }
    }

    if (access.DmaWrite(job.status_addr, &req_status, 1U)) {
      bytes_written += 1U;
    }

    if (access.PushUsed(0U, job.head_idx, bytes_written)) {
      access.RaiseUsedIrq();
    }

    if (pending_redrain_.load(std::memory_order_acquire)) {
      OnQueueNotifyAsync(access);
    }
  });

  if (tls_read_buf.capacity() > kMaxRetainedScratchBytes) {
    std::vector<uint8_t>().swap(tls_read_buf);
  }
}

void VirtioBlkBackend::OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) {
  if (queue_idx != 0U) {
    return;
  }

  if (pool_ == nullptr || transport_ == nullptr) {
    OnQueueNotifySync(transport);
    return;
  }

  OnQueueNotifyAsync(transport);
}

void VirtioBlkBackend::OnReset() {
  reset_gen_.fetch_add(1U, std::memory_order_acq_rel);
  pending_redrain_.store(false, std::memory_order_release);

  // Wake any `kReqFlush` worker waiting on `drain_cv_` under `async_mu_` so
  // there is zero lost-wakeup window between checking `reset_gen_` and waiting.
  std::lock_guard<std::mutex> lock(async_mu_);
  drain_cv_.notify_all();
}

void VirtioBlkBackend::DrainAsync() {
  std::unique_lock<std::mutex> lock(async_mu_);
  drain_cv_.wait(lock, [this]() { return in_flight_ == 0U; });
  active_write_seqs_.clear();
}

}  // namespace prism
