// =============================================================================
// fs/fuse_handle_table.cpp — Lock-Split FUSE Open File & Directory Handle Table
// =============================================================================

#include "fs/fuse_handle_table.hpp"

#include <unistd.h>
#include <utility>

#include "fs/fuse_abi_translate.hpp"

namespace prism {

OwnedFd::~OwnedFd() {
  if (fd >= 0) {
    ::close(fd);
    fd = -1;
  }
}

void HandleSlotReservation::Release() noexcept {
  if (table_ != nullptr) {
    table_->ReleaseReservation();
    table_ = nullptr;
  }
}

FuseHandleTable::FuseHandleTable(FuseServerLimits limits) noexcept : limits_(limits) {}

uint64_t FuseHandleTable::ResetGen() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return reset_gen_;
}

int32_t FuseHandleTable::TryReserveSlot(HandleSlotReservation& out_slot,
                                        bool require_dir_snapshot_headroom) {
  out_slot.Release();

  std::lock_guard<std::mutex> lock(mu_);
  if (file_handles_.size() + dir_handles_.size() + reserved_handles_ >= limits_.max_open_handles) {
    return -fuse::kLinuxEmfile;
  }

  if (require_dir_snapshot_headroom &&
      total_dir_snapshot_bytes_ >= limits_.max_total_dir_snapshot_bytes) {
    return -fuse::kLinuxEnomem;
  }

  ++reserved_handles_;
  out_slot.table_ = this;
  return 0;
}

uint64_t FuseHandleTable::CommitFileHandle(HandleSlotReservation& slot, std::shared_ptr<OwnedFd> fd,
                                           uint64_t nodeid) {
  std::lock_guard<std::mutex> lock(mu_);
  if (slot.table_ == this) {
    if (reserved_handles_ > 0U) {
      --reserved_handles_;
    }
    slot.table_ = nullptr;
  }

  const uint64_t fh = next_fh_++;
  file_handles_.emplace(fh, FileHandle{std::move(fd), nodeid});
  return fh;
}

int32_t FuseHandleTable::CommitDirHandle(HandleSlotReservation& slot, uint64_t expected_reset_gen,
                                         std::shared_ptr<OwnedFd> keep_fd, uint64_t nodeid,
                                         std::vector<DirSnapEntry> entries, size_t snapshot_bytes,
                                         uint64_t& out_fh) {
  out_fh = 0ULL;
  auto shared_entries = std::make_shared<const std::vector<DirSnapEntry>>(std::move(entries));

  {
    std::lock_guard<std::mutex> lock(mu_);
    if (slot.table_ == this) {
      if (reserved_handles_ > 0U) {
        --reserved_handles_;
      }
      slot.table_ = nullptr;
    }

    if (reset_gen_ != expected_reset_gen) {
      return -fuse::kLinuxEstale;
    }

    if (snapshot_bytes > limits_.max_total_dir_snapshot_bytes ||
        total_dir_snapshot_bytes_ > limits_.max_total_dir_snapshot_bytes - snapshot_bytes) {
      return -fuse::kLinuxEnomem;
    }

    const uint64_t fh = next_fh_++;
    total_dir_snapshot_bytes_ += snapshot_bytes;
    dir_handles_.emplace(
        fh, DirHandle{std::move(keep_fd), nodeid, std::move(shared_entries), snapshot_bytes});
    out_fh = fh;
    return 0;
  }
}

std::shared_ptr<OwnedFd> FuseHandleTable::GetFileFd(uint64_t fh, uint64_t nodeid) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = file_handles_.find(fh);
  if (it == file_handles_.end() || it->second.nodeid != nodeid) {
    return nullptr;
  }
  return it->second.fd;
}

std::shared_ptr<OwnedFd> FuseHandleTable::GetDirFd(uint64_t fh, uint64_t nodeid) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = dir_handles_.find(fh);
  if (it == dir_handles_.end() || it->second.nodeid != nodeid) {
    return nullptr;
  }
  return it->second.dir_fd;
}

std::shared_ptr<OwnedFd> FuseHandleTable::FindOpenFdForNode(uint64_t nodeid) const {
  std::lock_guard<std::mutex> lock(mu_);
  for (const auto& [fh, handle] : file_handles_) {
    (void)fh;
    if (handle.nodeid == nodeid && handle.fd != nullptr && handle.fd->fd >= 0) {
      return handle.fd;
    }
  }
  return nullptr;
}

bool FuseHandleTable::HasFileHandle(uint64_t fh, uint64_t nodeid) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = file_handles_.find(fh);
  return it != file_handles_.end() && it->second.nodeid == nodeid;
}

std::shared_ptr<const std::vector<DirSnapEntry>> FuseHandleTable::GetDirSnapshot(
    uint64_t fh, uint64_t nodeid) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = dir_handles_.find(fh);
  if (it == dir_handles_.end() || it->second.nodeid != nodeid) {
    return nullptr;
  }
  return it->second.entries;
}

bool FuseHandleTable::ReleaseFile(uint64_t fh, uint64_t nodeid) {
  std::shared_ptr<OwnedFd> dropped_fd;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = file_handles_.find(fh);
    if (it == file_handles_.end() || it->second.nodeid != nodeid) {
      return false;
    }

    dropped_fd = std::move(it->second.fd);
    file_handles_.erase(it);
  }
  // `dropped_fd` closes strictly outside `mu_` if this was the final reference.
  return true;
}

bool FuseHandleTable::ReleaseDir(uint64_t fh, uint64_t nodeid) {
  std::shared_ptr<OwnedFd> dropped_fd;
  std::shared_ptr<const std::vector<DirSnapEntry>> dropped_entries;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = dir_handles_.find(fh);
    if (it == dir_handles_.end() || it->second.nodeid != nodeid) {
      return false;
    }

    const size_t snap_bytes = it->second.snapshot_bytes;
    total_dir_snapshot_bytes_ =
        (snap_bytes <= total_dir_snapshot_bytes_) ? (total_dir_snapshot_bytes_ - snap_bytes) : 0U;
    dropped_fd = std::move(it->second.dir_fd);
    dropped_entries = std::move(it->second.entries);
    dir_handles_.erase(it);
  }
  // `dropped_fd` and `dropped_entries` destroy strictly outside `mu_`.
  return true;
}

void FuseHandleTable::Reset() {
  ankerl::unordered_dense::map<uint64_t, FileHandle> old_files;
  ankerl::unordered_dense::map<uint64_t, DirHandle> old_dirs;
  {
    std::lock_guard<std::mutex> lock(mu_);
    ++reset_gen_;
    old_files.swap(file_handles_);
    old_dirs.swap(dir_handles_);
    total_dir_snapshot_bytes_ = 0U;
    next_fh_ = 1ULL;
    // Do NOT clobber `reserved_handles_`: any live `HandleSlotReservation`
    // held by an in-flight lock-free `OPENDIR` will decrement it via RAII or
    // `CommitDirHandle` (which rejects the stale `reset_gen_` with `-ESTALE`).
  }
  // Dropped file/dir fds and snapshot buffers destroy strictly outside `mu_`.
}

size_t FuseHandleTable::OpenFileHandleCount() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return file_handles_.size();
}

size_t FuseHandleTable::OpenDirHandleCount() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return dir_handles_.size();
}

size_t FuseHandleTable::TotalDirSnapshotBytes() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return total_dir_snapshot_bytes_;
}

size_t FuseHandleTable::ReservedHandleCount() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return reserved_handles_;
}

void FuseHandleTable::ReleaseReservation() noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  if (reserved_handles_ > 0U) {
    --reserved_handles_;
  }
}

}  // namespace prism
