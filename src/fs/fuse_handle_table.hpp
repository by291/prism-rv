#pragma once

// =============================================================================
// fs/fuse_handle_table.hpp — Lock-Split FUSE Open File & Directory Handle Table
// =============================================================================
//
// Thread-safe registry of guest-opened file handles (`file_handles_`) and
// directory snapshot handles (`dir_handles_`), synchronized by its own internal
// `mu_` completely decoupled from `FuseServer::inode_mu_`.
//
// LOCKING & LIFETIME INVARIANTS:
//   1. Strict global lock order: `FuseServer::inode_mu_` -> `FuseHandleTable::mu_`.
//      `FuseHandleTable` NEVER calls back into `SandboxInodeTable` or `FuseServer`.
//   2. Every lookup/release method takes `(fh, nodeid)` and rejects mismatches
//      without mutating or closing the handle.
//   3. File and directory descriptors are returned as `std::shared_ptr<OwnedFd>`
//      (never raw `int`), so concurrent `RELEASE`/`RELEASEDIR`/`Reset()` can
//      never close a descriptor still executing a lock-free POSIX syscall.
//   4. `ReleaseFile`, `ReleaseDir`, `CommitDirHandle` error paths, and `Reset`
//      always destroy `OwnedFd` and snapshot vectors strictly OUTSIDE `mu_` so
//      `::close(fd)` never runs while holding the table mutex.
//   5. `HandleSlotReservation` reserves a slot against `limits_.max_open_handles`
//      BEFORE host `openat` / directory scans, rolling back via RAII on error.
//   6. `Reset()` bumps `reset_gen_` without clobbering `reserved_handles_` held
//      by live in-flight `HandleSlotReservation` objects; any lock-free `OPENDIR`
//      scan started before `Reset()` is rejected at `CommitDirHandle` with
//      `-ESTALE`.
// =============================================================================

#include <ankerl/unordered_dense.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "fs/fuse_limits.hpp"

namespace prism {

class FuseHandleTable;

// Reference-counted POSIX file descriptor closed automatically when the last
// handle-table reference and every in-flight lock-free syscall finish with it.
struct OwnedFd {
  int fd = -1;

  explicit OwnedFd(int f) noexcept : fd(f) {}
  ~OwnedFd();

  OwnedFd(const OwnedFd&) = delete;
  OwnedFd& operator=(const OwnedFd&) = delete;
};

// One immutable directory entry captured during lock-free `FUSE_OPENDIR`.
struct DirSnapEntry {
  std::string name;
  uint64_t host_ino = 0ULL;
  uint32_t d_type = 0U;
};

// Guest-open regular file handle entry.
struct FileHandle {
  std::shared_ptr<OwnedFd> fd;
  uint64_t nodeid = 0ULL;
};

// Guest-open directory handle holding an immutable shared snapshot for
// lock-free `FUSE_READDIR` / `FUSE_READDIRPLUS` pagination and a duplicated
// directory descriptor for `FUSE_FSYNCDIR` / `FUSE_GETATTR` / `FUSE_SETATTR`.
struct DirHandle {
  std::shared_ptr<OwnedFd> dir_fd;
  uint64_t nodeid = 0ULL;
  std::shared_ptr<const std::vector<DirSnapEntry>> entries;
  size_t snapshot_bytes = 0U;
};

// RAII reservation for one slot in `FuseHandleTable`. Automatically decrements
// `reserved_handles_` on scope exit unless committed or explicitly released.
class HandleSlotReservation {
 public:
  HandleSlotReservation() noexcept = default;
  ~HandleSlotReservation() { Release(); }

  HandleSlotReservation(const HandleSlotReservation&) = delete;
  HandleSlotReservation& operator=(const HandleSlotReservation&) = delete;

  HandleSlotReservation(HandleSlotReservation&& other) noexcept : table_(other.table_) {
    other.table_ = nullptr;
  }

  HandleSlotReservation& operator=(HandleSlotReservation&& other) noexcept {
    if (this != &other) {
      Release();
      table_ = other.table_;
      other.table_ = nullptr;
    }
    return *this;
  }

  bool IsReserved() const noexcept { return table_ != nullptr; }
  void Release() noexcept;

 private:
  friend class FuseHandleTable;
  FuseHandleTable* table_ = nullptr;
};

// Self-synchronized open file and directory handle registry.
class FuseHandleTable {
 public:
  explicit FuseHandleTable(FuseServerLimits limits) noexcept;
  ~FuseHandleTable() = default;

  FuseHandleTable(const FuseHandleTable&) = delete;
  FuseHandleTable& operator=(const FuseHandleTable&) = delete;
  FuseHandleTable(FuseHandleTable&&) = delete;
  FuseHandleTable& operator=(FuseHandleTable&&) = delete;

  // Returns the current reset generation counter (incremented on `Reset()`).
  // Captured under `FuseServer::inode_mu_` before starting a lock-free
  // `OPENDIR` scan so stale scans racing with `Reset()` / `FUSE_DESTROY` are
  // rejected at commit time with `-ESTALE`.
  uint64_t ResetGen() const noexcept;

  // Atomically checks handle capacity (and optionally directory snapshot
  // headroom) and reserves one slot in `out_slot`. Returns `0`, `-EMFILE`, or
  // `-ENOMEM`.
  int32_t TryReserveSlot(HandleSlotReservation& out_slot,
                         bool require_dir_snapshot_headroom = false);

  // Commits a reserved slot as a new open file handle (`fh`). Cannot fail once
  // `slot` has been reserved via `TryReserveSlot`.
  uint64_t CommitFileHandle(HandleSlotReservation& slot, std::shared_ptr<OwnedFd> fd,
                            uint64_t nodeid);

  // Commits a reserved slot as a new directory snapshot handle (`out_fh`),
  // always consuming `slot` under `mu_`. Rejects stale post-reset scans
  // (`reset_gen_ != expected_reset_gen`) with `-ESTALE` and total snapshot
  // budget overflows with `-ENOMEM` (closing `keep_fd` outside `mu_`).
  int32_t CommitDirHandle(HandleSlotReservation& slot, uint64_t expected_reset_gen,
                          std::shared_ptr<OwnedFd> keep_fd, uint64_t nodeid,
                          std::vector<DirSnapEntry> entries, size_t snapshot_bytes,
                          uint64_t& out_fh);

  // Pins the `OwnedFd` for file handle `fh` iff it belongs to `nodeid`.
  std::shared_ptr<OwnedFd> GetFileFd(uint64_t fh, uint64_t nodeid) const;

  // Pins the `OwnedFd` for directory handle `fh` iff it belongs to `nodeid`.
  std::shared_ptr<OwnedFd> GetDirFd(uint64_t fh, uint64_t nodeid) const;

  // Pins any open file descriptor belonging to `nodeid` (for open-then-unlink
  // fallback `fstat`/`ftruncate`/`fchmod`/`futimens`), or returns `nullptr`.
  std::shared_ptr<OwnedFd> FindOpenFdForNode(uint64_t nodeid) const;

  // Returns `true` iff `fh` is a live file handle owned by `nodeid`.
  bool HasFileHandle(uint64_t fh, uint64_t nodeid) const;

  // Returns the immutable shared snapshot for directory handle `fh` iff it
  // belongs to `nodeid`, or `nullptr` on mismatch / unknown handle.
  std::shared_ptr<const std::vector<DirSnapEntry>> GetDirSnapshot(uint64_t fh,
                                                                  uint64_t nodeid) const;

  // Removes file handle `fh` iff it belongs to `nodeid`, closing its `OwnedFd`
  // strictly outside `mu_`. Returns `false` without mutating on mismatch.
  bool ReleaseFile(uint64_t fh, uint64_t nodeid);

  // Removes directory handle `fh` iff it belongs to `nodeid`, reclaiming its
  // snapshot byte budget and closing its `OwnedFd` strictly outside `mu_`.
  bool ReleaseDir(uint64_t fh, uint64_t nodeid);

  // Bumps `reset_gen_`, clears all open handles and snapshot byte accounting,
  // resets `next_fh_ = 1`, and closes dropped fds outside `mu_`. Leaves
  // `reserved_handles_` intact for live in-flight `HandleSlotReservation`s.
  void Reset();

  // Thread-safe inspection helpers.
  size_t OpenFileHandleCount() const noexcept;
  size_t OpenDirHandleCount() const noexcept;
  size_t TotalDirSnapshotBytes() const noexcept;
  size_t ReservedHandleCount() const noexcept;

 private:
  friend class HandleSlotReservation;
  void ReleaseReservation() noexcept;

  FuseServerLimits limits_{};

  mutable std::mutex mu_;
  ankerl::unordered_dense::map<uint64_t, FileHandle> file_handles_;
  ankerl::unordered_dense::map<uint64_t, DirHandle> dir_handles_;
  uint64_t next_fh_ = 1ULL;
  size_t reserved_handles_ = 0U;
  size_t total_dir_snapshot_bytes_ = 0U;
  uint64_t reset_gen_ = 0ULL;
};

}  // namespace prism
