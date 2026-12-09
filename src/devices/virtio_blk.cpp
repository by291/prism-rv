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
  // Drain and detach async workers strictly BEFORE closing `fd_`.
  dispatcher_.Detach([this]() {
    std::lock_guard<std::mutex> lock(flush_mu_);
    active_write_seqs_.clear();
  });
  CloseFileLocked();
}

void VirtioBlkBackend::CloseFileLocked() noexcept {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

void VirtioBlkBackend::AttachAsyncIo(AsyncIoPool* pool, VirtioMmioDevice* transport) {
  dispatcher_.Attach(
      pool, transport,
      [this](uint32_t /*queue_idx*/, VirtioTransportAccess& access) { OnQueueNotifyAsync(access); },
      [this]() {
        std::lock_guard<std::mutex> lock(flush_mu_);
        active_write_seqs_.clear();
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

uint8_t VirtioBlkBackend::ExecuteBlkIoSync(const BlkReqHeader& req, const VirtqChain& chain,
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

  // Validate descriptor directions and total request bytes upfront via
  // overflow-safe summation so multi-descriptor chains aliasing DRAM cannot
  // exceed `kMaxRequestBytes` or partially mutate disk/DRAM before failing.
  size_t total_bytes = 0U;
  if (!chain.SumBytes(1U, chain.descs.size() - 1U, is_read, kMaxRequestBytes, total_bytes)) {
    return kStatusIoErr;
  }

  uint64_t disk_offset = req.sector * kSectorSize;
  if (disk_offset > disk_size_bytes_ || total_bytes > disk_size_bytes_ - disk_offset) {
    return kStatusIoErr;
  }

  // Keep synchronous I/O zero-copy in-place directly against guest DRAM.
  for (size_t i = 1U; i + 1U < chain.descs.size(); ++i) {
    const VirtqDesc& data_desc = chain.descs[i];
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
    req_status = ExecuteBlkIoSync(req, chain, transport, bytes_written);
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
  dispatcher_.DrainQueue(
      0U, transport,
      [this](const VirtqChain& chain, VirtioTransportAccess& access,
             uint64_t gen) -> VirtioAsyncDispatcher::PreparedWork {
        // Helper to complete malformed or unsupported chains immediately without
        // consuming a worker thread.
        auto complete_error_inline = [&](bool has_status_desc, uint64_t status_addr,
                                         uint8_t status_byte) {
          uint32_t bytes_written = 0U;
          if (has_status_desc && access.DmaWrite(status_addr, &status_byte, 1U)) {
            bytes_written = 1U;
          }
          return VirtioAsyncDispatcher::PreparedWork{
              .outcome = VirtioAsyncDispatcher::PrepareOutcome::COMPLETED_INLINE,
              .inline_bytes_written = bytes_written,
              .worker_task = {},
          };
        };

        if (chain.descs.size() < 2U) {
          return complete_error_inline(/*has_status_desc=*/false, 0ULL, kStatusIoErr);
        }

        const VirtqDesc& status_desc = chain.descs.back();
        if ((status_desc.flags & VirtioMmioDevice::kDescFlagWrite) == 0U || status_desc.len < 1U) {
          return complete_error_inline(/*has_status_desc=*/false, 0ULL, kStatusIoErr);
        }

        const VirtqDesc& hdr_desc = chain.descs.front();
        BlkReqHeader req{};
        if ((hdr_desc.flags & VirtioMmioDevice::kDescFlagWrite) != 0U || hdr_desc.len < 16U ||
            !access.DmaRead(hdr_desc.addr, &req, sizeof(req))) {
          return complete_error_inline(/*has_status_desc=*/true, status_desc.addr, kStatusIoErr);
        }

        if (req.type != kReqIn && req.type != kReqOut && req.type != kReqFlush) {
          return complete_error_inline(/*has_status_desc=*/true, status_desc.addr, kStatusUnsupp);
        }

        AsyncBlkJob job{};
        job.gen = gen;
        job.head_idx = chain.head_idx;
        job.type = req.type;
        job.status_addr = status_desc.addr;

        if (req.type == kReqIn || req.type == kReqOut) {
          const bool is_read = (req.type == kReqIn);
          const uint64_t max_sectors = disk_size_bytes_ / kSectorSize;
          size_t total_bytes = 0U;
          if (!HasImage() || req.sector > max_sectors ||
              !chain.SumBytes(1U, chain.descs.size() - 1U, is_read, kMaxRequestBytes,
                              total_bytes)) {
            return complete_error_inline(/*has_status_desc=*/true, status_desc.addr, kStatusIoErr);
          }

          uint64_t disk_offset = req.sector * kSectorSize;
          if (disk_offset > disk_size_bytes_ || total_bytes > disk_size_bytes_ - disk_offset) {
            return complete_error_inline(/*has_status_desc=*/true, status_desc.addr, kStatusIoErr);
          }

          const size_t data_count = chain.descs.size() - 2U;
          if (is_read) {
            job.read_disk_offset = disk_offset;
            job.total_read_bytes = total_bytes;
            job.read_descs.reserve(data_count);
          } else {
            job.write_slices.reserve(data_count);
          }

          for (size_t i = 1U; i + 1U < chain.descs.size(); ++i) {
            const VirtqDesc& data_desc = chain.descs[i];
            uint8_t* const host_ptr = access.DramHostPtr(data_desc.addr, data_desc.len);
            if (host_ptr == nullptr) {
              return complete_error_inline(/*has_status_desc=*/true, status_desc.addr,
                                           kStatusIoErr);
            }

            if (is_read) {
              if (data_desc.len > 0U) {
                job.read_descs.push_back(data_desc);
              }
            } else {
              job.write_slices.push_back(WriteSlice{
                  .disk_offset = disk_offset,
                  .host_ptr = host_ptr,
                  .len = data_desc.len,
              });
            }
            disk_offset += data_desc.len;
          }
        }

        if (job.type == kReqOut || job.type == kReqFlush) {
          // Strict lock order: `VirtioMmioDevice::mu_` -> `flush_mu_` (never
          // nested with `VirtioAsyncDispatcher::mu_`).
          std::lock_guard<std::mutex> lock(flush_mu_);
          if (job.type == kReqOut) {
            job.write_seq = ++next_write_seq_;
            active_write_seqs_.push_back(job.write_seq);
          } else {
            job.barrier_seq = next_write_seq_;
          }
        }

        return VirtioAsyncDispatcher::PreparedWork{
            .outcome = VirtioAsyncDispatcher::PrepareOutcome::SUBMIT,
            .inline_bytes_written = 0U,
            .worker_task = [this,
                            job = std::move(job)]() mutable { ExecuteAsyncJob(std::move(job)); },
        };
      });
}

void VirtioBlkBackend::ExecuteAsyncJob(AsyncBlkJob job) {
  struct WriteSeqGuard {
    VirtioBlkBackend& self;
    uint64_t write_seq;
    bool active;

    void Clear() {
      if (!active) {
        return;
      }
      std::lock_guard<std::mutex> lock(self.flush_mu_);
      const auto it =
          std::find(self.active_write_seqs_.begin(), self.active_write_seqs_.end(), write_seq);
      if (it != self.active_write_seqs_.end()) {
        self.active_write_seqs_.erase(it);
      }
      active = false;
      self.flush_cv_.notify_all();
    }

    ~WriteSeqGuard() { Clear(); }
  } write_guard{*this, job.write_seq, job.type == kReqOut};

  thread_local std::vector<uint8_t> tls_read_buf;
  uint8_t req_status = kStatusOk;

  if (job.type == kReqIn) {
    tls_read_buf.resize(job.total_read_bytes);
    if (!ReadDisk(job.read_disk_offset, tls_read_buf.data(), job.total_read_bytes)) {
      req_status = kStatusIoErr;
    }
  } else if (job.type == kReqOut) {
    for (const WriteSlice& slice : job.write_slices) {
      if (!WriteDisk(slice.disk_offset, slice.host_ptr, slice.len)) {
        req_status = kStatusIoErr;
        break;
      }
    }
    // Release write-barrier waiters immediately after `::pwrite` finishes, before
    // acquiring `VirtioMmioDevice::mu_` for completion.
    write_guard.Clear();
  } else if (job.type == kReqFlush) {
    // Wait until every `kReqOut` submitted prior to this flush (`seq <= barrier_seq`)
    // has finished `WriteDisk`, or until a device reset cancels this job.
    {
      std::unique_lock<std::mutex> lock(flush_mu_);
      flush_cv_.wait(lock, [this, &job]() {
        if (dispatcher_.ResetGen() != job.gen) {
          return true;
        }
        return std::none_of(active_write_seqs_.begin(), active_write_seqs_.end(),
                            [&](uint64_t seq) { return seq <= job.barrier_seq; });
      });
    }

    if (dispatcher_.ResetGen() != job.gen) {
      return;
    }
    FlushDisk();
  }

  dispatcher_.CompleteOnTransport(job.gen, 0U, job.head_idx, [&](VirtioTransportAccess& access) {
    uint32_t bytes_written = 0U;
    if (job.type == kReqIn && req_status == kStatusOk) {
      size_t data_written = 0U;
      if (!VirtqChain::ScatterToDescs(access, job.read_descs, tls_read_buf, data_written)) {
        req_status = kStatusIoErr;
      }
      bytes_written = static_cast<uint32_t>(data_written);
    }

    if (access.DmaWrite(job.status_addr, &req_status, 1U)) {
      bytes_written += 1U;
    }
    return bytes_written;
  });

  if (tls_read_buf.capacity() > kMaxRetainedScratchBytes) {
    std::vector<uint8_t>().swap(tls_read_buf);
  }
}

void VirtioBlkBackend::OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) {
  if (queue_idx != 0U) {
    return;
  }

  if (!dispatcher_.IsAttached()) {
    OnQueueNotifySync(transport);
    return;
  }

  OnQueueNotifyAsync(transport);
}

void VirtioBlkBackend::OnReset() {
  (void)dispatcher_.BeginReset();

  // Acquire `flush_mu_` around `flush_cv_.notify_all()` (never nested with
  // `VirtioAsyncDispatcher::mu_`) so a `VIRTIO_BLK_T_FLUSH` worker entering
  // `flush_cv_.wait` cannot miss the reset wakeup even when a queued `kReqOut`
  // takes `VirtioAsyncDispatcher`'s early reset abort.
  std::lock_guard<std::mutex> lock(flush_mu_);
  flush_cv_.notify_all();
}

void VirtioBlkBackend::DrainAsync() {
  dispatcher_.Drain([this]() {
    std::lock_guard<std::mutex> lock(flush_mu_);
    active_write_seqs_.clear();
  });
}

}  // namespace prism
