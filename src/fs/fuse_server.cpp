// =============================================================================
// fs/fuse_server.cpp — Sandboxed Cross-Platform FUSE v7.31 Filesystem Server
// =============================================================================

// Ensure Linux glibc/musl expose `O_PATH` under strict `-std=c++20`
// (`CMAKE_CXX_EXTENSIONS OFF`) before any standard or POSIX header includes
// `<features.h>`.
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "fs/fuse_server.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>  // `renameat` (POSIX) and `renameatx_np` / `RENAME_EXCL` (macOS)
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include "fs/fuse_abi_translate.hpp"
#include "fs/fuse_codec.hpp"

namespace prism {

Result<std::unique_ptr<FuseServer>> FuseServer::Create(ShareConfig cfg, FuseServerLimits limits) {
  if (const Status st = ValidateShareConfigs({cfg}); !st.IsOk()) {
    return st;
  }

  const int root_fd = ::open(cfg.host_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (root_fd < 0) {
    return Status::Errorf(ErrorCode::IO_ERROR, "failed to open VirtIO-fs root directory '{}': {}",
                          cfg.host_path, std::strerror(errno));
  }

  struct stat root_st{};
  if (::fstat(root_fd, &root_st) != 0) {
    const int saved_errno = errno;
    ::close(root_fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "failed to stat VirtIO-fs root directory '{}': {}",
                          cfg.host_path, std::strerror(saved_errno));
  }

  const HostInoKey root_key{root_st.st_dev, root_st.st_ino};
  return std::unique_ptr<FuseServer>(new FuseServer(std::move(cfg), limits, root_fd, root_key));
}

FuseServer::FuseServer(ShareConfig cfg, FuseServerLimits limits, int root_fd, HostInoKey root_key)
    : cfg_(std::move(cfg)),
      limits_(limits),
      inodes_(root_fd, root_key, limits),
      handle_table_(limits) {}

FuseServer::~FuseServer() {
  Reset();
}

void FuseServer::Reset() {
  std::lock_guard<std::mutex> lock(inode_mu_);
  ResetLocked();
}

void FuseServer::ResetLocked() {
  // Always hold `inode_mu_` while calling `handle_table_.Reset()` (strict lock
  // order `inode_mu_` -> `handle_table_.mu_`) so any concurrent lock-free
  // `OPENDIR` that captured `expected_gen` under `inode_mu_` before `Reset()`
  // is guaranteed to observe the bumped `reset_gen_` and abort with `-ESTALE`.
  initialized_.store(false, std::memory_order_release);
  inodes_.Reset();
  handle_table_.Reset();
}

bool FuseServer::IsInitialized() const noexcept {
  return initialized_.load(std::memory_order_acquire);
}

size_t FuseServer::LiveInodeCount() const noexcept {
  std::lock_guard<std::mutex> lock(inode_mu_);
  return inodes_.LiveInodeCount();
}

size_t FuseServer::OpenFileHandleCount() const noexcept {
  return handle_table_.OpenFileHandleCount();
}

size_t FuseServer::OpenDirHandleCount() const noexcept {
  return handle_table_.OpenDirHandleCount();
}

int FuseServer::RenameNoReplaceAt(int old_dirfd, const char* old_name, int new_dirfd,
                                  const char* new_name) noexcept {
#if defined(__APPLE__)
  // APFS/HFS+ provide an atomic non-replacing rename via `RENAME_EXCL`,
  // avoiding TOCTOU races without a `fstatat + renameat` fallback.
  return ::renameatx_np(old_dirfd, old_name, new_dirfd, new_name, RENAME_EXCL);
#elif defined(__linux__)
  // Linux `renameat2(..., RENAME_NOREPLACE)` (`flags == 1U`) is atomic and
  // surfaces `-EOPNOTSUPP` / `-EINVAL` directly on unsupported filesystems.
  return static_cast<int>(::syscall(SYS_renameat2, old_dirfd, old_name, new_dirfd, new_name, 1U));
#else
  (void)old_dirfd;
  (void)old_name;
  (void)new_dirfd;
  (void)new_name;
  errno = ENOTSUP;
  return -1;
#endif
}

int32_t FuseServer::StatInode(const InodeEntry& inode, uint64_t fh, bool use_fh,
                              struct stat& out_st) const {
  // When `FUSE_GETATTR_FH` (or `FATTR_FH`) is set, require strict `fh -> nodeid`
  // ownership in the corresponding handle table (`dir_handles_` for directories
  // to preserve Linux `fstat(dir_fd)`, `file_handles_` for non-directories).
  if (use_fh) {
    if (inode.is_dir) {
      const auto dir_fh = handle_table_.GetDirFd(fh, inode.nodeid);
      if (dir_fh == nullptr) {
        return -fuse::kLinuxEbadf;
      }
      if (inode.dir_fd < 0) {
        return -fuse::kLinuxEstale;
      }
      if (::fstat(inode.dir_fd, &out_st) == 0) {
        return 0;
      }
      return fuse::HostErrnoToLinux(errno);
    }

    const auto file_fh = handle_table_.GetFileFd(fh, inode.nodeid);
    if (file_fh == nullptr || file_fh->fd < 0) {
      return -fuse::kLinuxEbadf;
    }
    if (::fstat(file_fh->fd, &out_st) == 0) {
      return 0;
    }
    return fuse::HostErrnoToLinux(errno);
  }

  if (inode.is_dir) {
    if (inode.dir_fd < 0) {
      return -fuse::kLinuxEstale;
    }
    if (::fstat(inode.dir_fd, &out_st) == 0) {
      return 0;
    }
    return fuse::HostErrnoToLinux(errno);
  }

  int parent_fd = -1;
  std::string name;
  if (inodes_.ResolveNonDirAnchor(inode, parent_fd, name)) {
    if (::fstatat(parent_fd, name.c_str(), &out_st, AT_SYMLINK_NOFOLLOW) == 0) {
      return 0;
    }
    const int saved_errno = errno;
    // If the file was unlinked on disk while still held open by a guest `fh`,
    // fall back to `fstat` on a pinned open descriptor for this inode.
    const auto open_fd = handle_table_.FindOpenFdForNode(inode.nodeid);
    if (open_fd != nullptr && open_fd->fd >= 0 && ::fstat(open_fd->fd, &out_st) == 0) {
      return 0;
    }
    return fuse::HostErrnoToLinux(saved_errno);
  }

  const auto open_fd = handle_table_.FindOpenFdForNode(inode.nodeid);
  if (open_fd != nullptr && open_fd->fd >= 0) {
    if (::fstat(open_fd->fd, &out_st) == 0) {
      return 0;
    }
    return fuse::HostErrnoToLinux(errno);
  }

  return -fuse::kLinuxEnoent;
}

void FuseServer::HandleRequest(std::span<const uint8_t> in_bytes, std::vector<uint8_t>& out_buf,
                               size_t max_out_bytes) {
  out_buf.clear();

  fuse::FuseInHeader hdr{};
  std::span<const uint8_t> body;
  if (!fuse_codec::ParseInHeader(in_bytes, hdr, body)) {
    if (max_out_bytes >= sizeof(fuse::FuseOutHeader)) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    }
    return;
  }

  // No-reply opcodes (`FORGET` / `BATCH_FORGET`) must leave `out_buf` empty.
  if (hdr.opcode == fuse::kOpForget) {
    std::lock_guard<std::mutex> lock(inode_mu_);
    HandleForget(hdr, body);
    return;
  }

  if (hdr.opcode == fuse::kOpBatchForget) {
    std::lock_guard<std::mutex> lock(inode_mu_);
    HandleBatchForget(body);
    return;
  }

  if (max_out_bytes < sizeof(fuse::FuseOutHeader)) {
    return;
  }

  // Handle-only and lock-free fast paths: these opcodes either touch only
  // `handle_table_` (never acquiring `inode_mu_`), run completely lock-free,
  // or coordinate `handle_table_` and `inode_mu_` internally without holding
  // `inode_mu_` across blocking I/O.
  switch (hdr.opcode) {
    case fuse::kOpRead:
      HandleRead(hdr, body, out_buf, max_out_bytes);
      break;
    case fuse::kOpWrite:
      HandleWrite(hdr, body, out_buf);
      break;
    case fuse::kOpFsync:
      HandleFsync(hdr, body, out_buf, /*is_dir=*/false);
      break;
    case fuse::kOpFsyncdir:
      HandleFsync(hdr, body, out_buf, /*is_dir=*/true);
      break;
    case fuse::kOpSyncfs:
      while (::fsync(inodes_.RootFd()) != 0 && errno == EINTR) {
      }
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
      break;
    case fuse::kOpInterrupt:
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
      break;
    case fuse::kOpFlush:
      HandleFlush(hdr, body, out_buf);
      break;
    case fuse::kOpRelease:
      HandleRelease(hdr, body, out_buf);
      break;
    case fuse::kOpReleasedir:
      HandleReleasedir(hdr, body, out_buf);
      break;
    case fuse::kOpOpendir:
      HandleOpendir(hdr, out_buf);
      break;
    case fuse::kOpReaddir:
      HandleReaddir(hdr, body, out_buf, max_out_bytes, /*plus=*/false);
      break;
    case fuse::kOpReaddirplus:
      HandleReaddir(hdr, body, out_buf, max_out_bytes, /*plus=*/true);
      break;
    default: {
      std::lock_guard<std::mutex> lock(inode_mu_);
      switch (hdr.opcode) {
        case fuse::kOpInit:
          HandleInit(hdr, body, out_buf);
          break;
        case fuse::kOpDestroy:
          ResetLocked();
          fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
          break;
        case fuse::kOpLookup:
          HandleLookup(hdr, body, out_buf);
          break;
        case fuse::kOpGetattr:
          HandleGetattr(hdr, body, out_buf);
          break;
        case fuse::kOpSetattr:
          HandleSetattr(hdr, body, out_buf);
          break;
        case fuse::kOpReadlink:
          HandleReadlink(hdr, out_buf, max_out_bytes);
          break;
        case fuse::kOpSymlink:
          HandleSymlink(hdr, body, out_buf);
          break;
        case fuse::kOpMknod:
          HandleMknod(hdr, body, out_buf);
          break;
        case fuse::kOpMkdir:
          HandleMkdir(hdr, body, out_buf);
          break;
        case fuse::kOpUnlink:
          HandleUnlink(hdr, body, out_buf, /*is_rmdir=*/false);
          break;
        case fuse::kOpRmdir:
          HandleUnlink(hdr, body, out_buf, /*is_rmdir=*/true);
          break;
        case fuse::kOpRename:
          HandleRename(hdr, body, out_buf, /*is_rename2=*/false);
          break;
        case fuse::kOpRename2:
          HandleRename(hdr, body, out_buf, /*is_rename2=*/true);
          break;
        case fuse::kOpLink:
          HandleLink(hdr, body, out_buf);
          break;
        case fuse::kOpOpen:
          HandleOpen(hdr, body, out_buf);
          break;
        case fuse::kOpCreate:
          HandleCreate(hdr, body, out_buf);
          break;
        case fuse::kOpStatfs:
          HandleStatfs(hdr, out_buf);
          break;
        case fuse::kOpAccess:
          HandleAccess(hdr, body, out_buf);
          break;
        default:
          // Unsupported opcodes (xattrs, POSIX locks, DAX mappings, etc.) cleanly
          // return `-ENOSYS` so the Linux FUSE client disables them permanently.
          fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnosys);
          break;
      }
      break;
    }
  }

  // Defensive guard: never exceed caller's writable virtqueue buffer capacity.
  if (out_buf.size() > max_out_bytes) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEio);
  }
}

void FuseServer::HandleInit(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                            std::vector<uint8_t>& out_buf) {
  fuse::FuseInitIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (in.major != fuse::kKernelVersion) {
    // Ask client to negotiate down to major version 7 if it sent a newer major.
    fuse::FuseInitOut out{};
    out.major = fuse::kKernelVersion;
    out.minor = fuse::kKernelMinorVersion;
    fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
    return;
  }

  constexpr uint32_t kSupportedFlags = fuse::kInitAtomicOTrunc | fuse::kInitBigWrites |
                                       fuse::kInitDoReaddirplus | fuse::kInitReaddirplusAuto |
                                       fuse::kInitMaxPages;

  fuse::FuseInitOut out{};
  out.major = fuse::kKernelVersion;
  out.minor = std::min(in.minor, fuse::kKernelMinorVersion);
  out.max_readahead = std::min(in.max_readahead, fuse::kMaxReadaheadBytes);
  out.flags = in.flags & kSupportedFlags;
  out.max_background = fuse::kMaxBackground;
  out.congestion_threshold = fuse::kCongestionThreshold;
  out.max_write = fuse::kMaxWriteBytes;
  out.time_gran = 1U;
  out.max_pages = fuse::kMaxPages;

  initialized_.store(true, std::memory_order_release);
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleLookup(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf) {
  size_t off = 0U;
  std::string_view name;
  if (!fuse_codec::ExtractCString(body, off, name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t err = inodes_.LookupOrInsertChild(hdr.nodeid, name, entry);
  if (err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse_codec::WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleForget(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body) {
  fuse::FuseForgetIn in{};
  if (fuse_codec::ReadPod(body, 0U, in)) {
    inodes_.DecrementLookup(hdr.nodeid, in.nlookup);
  }
}

void FuseServer::HandleBatchForget(std::span<const uint8_t> body) {
  fuse::FuseBatchForgetIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    return;
  }

  size_t off = sizeof(fuse::FuseBatchForgetIn);
  for (uint32_t i = 0U; i < in.count; ++i) {
    fuse::FuseForgetOne item{};
    if (!fuse_codec::ReadPod(body, off, item)) {
      break;
    }
    inodes_.DecrementLookup(item.nodeid, item.nlookup);
    off += sizeof(fuse::FuseForgetOne);
  }
}

void FuseServer::HandleGetattr(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf) {
  fuse::FuseGetattrIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const InodeEntry* const inode = inodes_.Find(hdr.nodeid);
  if (inode == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  struct stat st{};
  const bool use_fh = (in.getattr_flags & fuse::kGetattrFh) != 0U;
  const int32_t err = StatInode(*inode, in.fh, use_fh, st);
  if (err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse::FuseAttrOut out{};
  out.attr_valid = SandboxInodeTable::kDefaultCacheTtlSec;
  out.attr = fuse::HostStatToFuseAttr(st, inode->nodeid);
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleSetattr(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseSetattrIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const InodeEntry* const inode = inodes_.Find(hdr.nodeid);
  if (inode == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  // Validate and pin `FATTR_FH` once up front (`inode_mu_` -> `handle_table_.mu_`).
  // Keeping `pinned_fh` alive across all attribute updates and the final `fstat`
  // prevents any race with a concurrent lock-free `RELEASE`/`RELEASEDIR`.
  std::shared_ptr<OwnedFd> pinned_fh;
  int fh_fd = -1;
  const bool has_fh = (in.valid & fuse::kFattrFh) != 0U;
  if (has_fh) {
    if (inode->is_dir) {
      pinned_fh = handle_table_.GetDirFd(in.fh, inode->nodeid);
      if (pinned_fh == nullptr || pinned_fh->fd < 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
        return;
      }
    } else {
      pinned_fh = handle_table_.GetFileFd(in.fh, inode->nodeid);
      if (pinned_fh == nullptr || pinned_fh->fd < 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
        return;
      }
      fh_fd = pinned_fh->fd;
    }
  }

  int parent_fd = -1;
  std::string name;
  const bool has_anchor = !inode->is_dir && inodes_.ResolveNonDirAnchor(*inode, parent_fd, name);

  // 1. Truncate (`FATTR_SIZE`).
  if ((in.valid & fuse::kFattrSize) != 0U) {
    if (inode->is_dir) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEisdir);
      return;
    }

    if (fh_fd >= 0) {
      if (::ftruncate(fh_fd, static_cast<off_t>(in.size)) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
    } else if (has_anchor) {
      const int tmp_fd = ::openat(parent_fd, name.c_str(), O_WRONLY | O_NOFOLLOW | O_CLOEXEC);
      if (tmp_fd < 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
      const int rc = ::ftruncate(tmp_fd, static_cast<off_t>(in.size));
      const int saved_errno = errno;
      ::close(tmp_fd);
      if (rc != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
        return;
      }
    } else {
      const auto open_fd = handle_table_.FindOpenFdForNode(inode->nodeid);
      if (open_fd == nullptr || open_fd->fd < 0 ||
          ::ftruncate(open_fd->fd, static_cast<off_t>(in.size)) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique,
                                    (open_fd == nullptr || open_fd->fd < 0)
                                        ? -fuse::kLinuxEnoent
                                        : fuse::HostErrnoToLinux(errno));
        return;
      }
    }
  }

  // 2. Mode / permissions (`FATTR_MODE`).
  // On Linux, `fchmodat(..., AT_SYMLINK_NOFOLLOW)` returns `EOPNOTSUPP` even on
  // regular files, so we open with `O_NOFOLLOW` and call `fchmod` instead.
  if ((in.valid & fuse::kFattrMode) != 0U) {
    const auto mode = static_cast<mode_t>(in.mode & 07777U);
    if (fh_fd >= 0) {
      if (::fchmod(fh_fd, mode) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
    } else if (inode->is_dir) {
      if (::fchmod(inode->dir_fd, mode) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
    } else if (has_anchor) {
#if defined(__APPLE__)
      // On macOS, verify the anchor is not a symlink (Linux rejects symlink chmod
      // with `EOPNOTSUPP`) and call `fchmodat(..., AT_SYMLINK_NOFOLLOW)` so `0000`
      // files can be chmodded without opening them.
      struct stat link_st{};
      if (::fstatat(parent_fd, name.c_str(), &link_st, AT_SYMLINK_NOFOLLOW) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
      if (S_ISLNK(link_st.st_mode)) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEopnotsupp);
        return;
      }
      if (::fchmodat(parent_fd, name.c_str(), mode, AT_SYMLINK_NOFOLLOW) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
#elif defined(__linux__)
      // On Linux, `fchmodat(..., AT_SYMLINK_NOFOLLOW)` fails with `EOPNOTSUPP` on
      // regular files and `openat(..., O_RDONLY)` fails with `EACCES` on `0000`
      // files. Open an `O_PATH | O_NOFOLLOW` descriptor, reject symlinks, and
      // invoke `chmod` via `/proc/self/fd/<fd>`.
      const int path_fd = ::openat(parent_fd, name.c_str(), O_PATH | O_NOFOLLOW | O_CLOEXEC);
      if (path_fd < 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
      struct stat path_st{};
      if (::fstat(path_fd, &path_st) != 0) {
        const int saved_errno = errno;
        ::close(path_fd);
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
        return;
      }
      if (S_ISLNK(path_st.st_mode)) {
        ::close(path_fd);
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEopnotsupp);
        return;
      }
      const std::string proc_path = fmt::format("/proc/self/fd/{}", path_fd);
      int rc = ::chmod(proc_path.c_str(), mode);
      int saved_errno = errno;
      ::close(path_fd);
      if (rc != 0 && saved_errno == ENOENT) {
        // Fall back only when `/proc` is unavailable inside a stripped environment.
        const int tmp_fd = ::openat(parent_fd, name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (tmp_fd < 0) {
          fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
          return;
        }
        rc = ::fchmod(tmp_fd, mode);
        saved_errno = errno;
        ::close(tmp_fd);
      }
      if (rc != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
        return;
      }
#else
      const int tmp_fd = ::openat(parent_fd, name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
      if (tmp_fd < 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
      const int rc = ::fchmod(tmp_fd, mode);
      const int saved_errno = errno;
      ::close(tmp_fd);
      if (rc != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
        return;
      }
#endif
    } else {
      const auto open_fd = handle_table_.FindOpenFdForNode(inode->nodeid);
      if (open_fd == nullptr || open_fd->fd < 0 || ::fchmod(open_fd->fd, mode) != 0) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique,
                                    (open_fd == nullptr || open_fd->fd < 0)
                                        ? -fuse::kLinuxEnoent
                                        : fuse::HostErrnoToLinux(errno));
        return;
      }
    }
  }

  // 3. Timestamps (`FATTR_ATIME` / `FATTR_MTIME` / `*_NOW`).
  const uint32_t time_mask =
      fuse::kFattrAtime | fuse::kFattrMtime | fuse::kFattrAtimeNow | fuse::kFattrMtimeNow;
  if ((in.valid & time_mask) != 0U) {
    struct timespec ts[2] = {};

    if ((in.valid & fuse::kFattrAtimeNow) != 0U) {
      ts[0].tv_nsec = UTIME_NOW;
    } else if ((in.valid & fuse::kFattrAtime) != 0U) {
      ts[0].tv_sec = static_cast<time_t>(in.atime);
      ts[0].tv_nsec = static_cast<long>(in.atimensec);
    } else {
      ts[0].tv_nsec = UTIME_OMIT;
    }

    if ((in.valid & fuse::kFattrMtimeNow) != 0U) {
      ts[1].tv_nsec = UTIME_NOW;
    } else if ((in.valid & fuse::kFattrMtime) != 0U) {
      ts[1].tv_sec = static_cast<time_t>(in.mtime);
      ts[1].tv_nsec = static_cast<long>(in.mtimensec);
    } else {
      ts[1].tv_nsec = UTIME_OMIT;
    }

    int rc = -1;
    if (fh_fd >= 0) {
      rc = ::futimens(fh_fd, ts);
    } else if (inode->is_dir) {
      rc = ::futimens(inode->dir_fd, ts);
    } else if (has_anchor) {
      rc = ::utimensat(parent_fd, name.c_str(), ts, AT_SYMLINK_NOFOLLOW);
    } else {
      const auto open_fd = handle_table_.FindOpenFdForNode(inode->nodeid);
      if (open_fd != nullptr && open_fd->fd >= 0) {
        rc = ::futimens(open_fd->fd, ts);
      } else {
        errno = ENOENT;
      }
    }

    if (rc != 0) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
      return;
    }
  }

  // 4. Ownership (`FATTR_UID` / `FATTR_GID`): intentionally accepted as a no-op
  // for unprivileged hosts so guest `tar` / `cp -a` / `apk` succeed cleanly.

  struct stat st{};
  int32_t stat_err = 0;
  if (has_fh) {
    // Stat our already-pinned `OwnedFd` (or `inode->dir_fd` for directories)
    // directly instead of re-querying `handle_table_`.
    const int stat_fd = inode->is_dir ? inode->dir_fd : pinned_fh->fd;
    if (stat_fd < 0) {
      stat_err = inode->is_dir ? -fuse::kLinuxEstale : -fuse::kLinuxEbadf;
    } else if (::fstat(stat_fd, &st) != 0) {
      stat_err = fuse::HostErrnoToLinux(errno);
    }
  } else {
    stat_err = StatInode(*inode, 0ULL, /*use_fh=*/false, st);
  }

  if (stat_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, stat_err);
    return;
  }

  fuse::FuseAttrOut out{};
  out.attr_valid = SandboxInodeTable::kDefaultCacheTtlSec;
  out.attr = fuse::HostStatToFuseAttr(st, inode->nodeid);
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleReadlink(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf,
                                size_t max_out_bytes) {
  const InodeEntry* const inode = inodes_.Find(hdr.nodeid);
  if (inode == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  if (inode->is_dir) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int parent_fd = -1;
  std::string name;
  if (!inodes_.ResolveNonDirAnchor(*inode, parent_fd, name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  const size_t max_link = std::min<size_t>(4096U, max_out_bytes - sizeof(fuse::FuseOutHeader));
  std::vector<uint8_t> link_buf(max_link);
  const ssize_t n =
      ::readlinkat(parent_fd, name.c_str(), reinterpret_cast<char*>(link_buf.data()), max_link);
  if (n < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse_codec::WritePayloadReply(out_buf, hdr.unique,
                                std::span<const uint8_t>(link_buf.data(), static_cast<size_t>(n)));
}

void FuseServer::HandleSymlink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  size_t off = 0U;
  std::string_view name;
  std::string_view target;
  if (!fuse_codec::ExtractCString(body, off, name) ||
      !fuse_codec::ExtractCString(body, off, target) || target.empty()) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (!SandboxInodeTable::IsValidSingleComponent(name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t parent_err = 0;
  const InodeEntry* const parent = inodes_.FindDir(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }
  const int parent_dir_fd = parent->dir_fd;

  // Pre-check inode budget before creating on host so limit errors leave no orphan symlink.
  if (const int32_t cap_err = inodes_.CheckNewInodeCapacity(/*is_dir=*/false); cap_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, cap_err);
    return;
  }

  const std::string name_str(name);
  const std::string target_str(target);
  if (::symlinkat(target_str.c_str(), parent_dir_fd, name_str.c_str()) != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t err = inodes_.LookupOrInsertChild(hdr.nodeid, name, entry);
  if (err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse_codec::WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleMknod(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseMknodIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  size_t off = sizeof(fuse::FuseMknodIn);
  std::string_view name;
  if (!fuse_codec::ExtractCString(body, off, name) ||
      !SandboxInodeTable::IsValidSingleComponent(name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  // Only regular files are permitted via `MKNOD`; device nodes/FIFOs are refused.
  if ((in.mode & S_IFMT) != 0U && !S_ISREG(in.mode)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEperm);
    return;
  }

  int32_t parent_err = 0;
  const InodeEntry* const parent = inodes_.FindDir(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }
  const int parent_dir_fd = parent->dir_fd;

  // Pre-check inode budget before `openat(O_CREAT)` so limit errors leave no orphan file.
  if (const int32_t cap_err = inodes_.CheckNewInodeCapacity(/*is_dir=*/false); cap_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, cap_err);
    return;
  }

  const std::string name_str(name);
  const auto mode = static_cast<mode_t>((in.mode & 07777U) & ~in.umask);
  const int fd = ::openat(parent_dir_fd, name_str.c_str(),
                          O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, mode);
  if (fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }
  ::close(fd);

  fuse::FuseEntryOut entry{};
  const int32_t err = inodes_.LookupOrInsertChild(hdr.nodeid, name, entry);
  if (err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse_codec::WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleMkdir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseMkdirIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  size_t off = sizeof(fuse::FuseMkdirIn);
  std::string_view name;
  if (!fuse_codec::ExtractCString(body, off, name) ||
      !SandboxInodeTable::IsValidSingleComponent(name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t parent_err = 0;
  const InodeEntry* const parent = inodes_.FindDir(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }
  const int parent_dir_fd = parent->dir_fd;

  // Pre-check directory fd and inode caps before `mkdirat` so limit rejections
  // never leave an orphaned host directory.
  if (const int32_t cap_err = inodes_.CheckNewInodeCapacity(/*is_dir=*/true); cap_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, cap_err);
    return;
  }

  const std::string name_str(name);
  const auto mode = static_cast<mode_t>((in.mode & 07777U) & ~in.umask);
  if (::mkdirat(parent_dir_fd, name_str.c_str(), mode) != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t err = inodes_.LookupOrInsertChild(hdr.nodeid, name, entry);
  if (err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse_codec::WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleUnlink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf, bool is_rmdir) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  size_t off = 0U;
  std::string_view name;
  if (!fuse_codec::ExtractCString(body, off, name) ||
      !SandboxInodeTable::IsValidSingleComponent(name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t parent_err = 0;
  const InodeEntry* const parent = inodes_.FindDir(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }
  const int parent_dir_fd = parent->dir_fd;

  const std::string name_str(name);
  struct stat rmdir_st{};
  const bool have_rmdir_st =
      is_rmdir && (::fstatat(parent_dir_fd, name_str.c_str(), &rmdir_st, AT_SYMLINK_NOFOLLOW) == 0);

  const int flags = is_rmdir ? AT_REMOVEDIR : 0;
  if (::unlinkat(parent_dir_fd, name_str.c_str(), flags) != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  if (is_rmdir) {
    if (have_rmdir_st) {
      inodes_.EraseDirHostMapping(HostInoKey{rmdir_st.st_dev, rmdir_st.st_ino});
    }
  } else {
    inodes_.DetachChildLink(hdr.nodeid, name);
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleRename(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf, bool is_rename2) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  uint64_t newdir = 0ULL;
  uint32_t flags = 0U;
  size_t off = 0U;

  if (is_rename2) {
    fuse::FuseRename2In in{};
    if (!fuse_codec::ReadPod(body, 0U, in)) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
      return;
    }
    newdir = in.newdir;
    flags = in.flags;
    off = sizeof(fuse::FuseRename2In);

    if ((flags & ~fuse::kRenameNoReplace) != 0U) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
      return;
    }
  } else {
    fuse::FuseRenameIn in{};
    if (!fuse_codec::ReadPod(body, 0U, in)) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
      return;
    }
    newdir = in.newdir;
    off = sizeof(fuse::FuseRenameIn);
  }

  std::string_view oldname;
  std::string_view newname;
  if (!fuse_codec::ExtractCString(body, off, oldname) ||
      !fuse_codec::ExtractCString(body, off, newname) ||
      !SandboxInodeTable::IsValidSingleComponent(oldname) ||
      !SandboxInodeTable::IsValidSingleComponent(newname)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t old_err = 0;
  const InodeEntry* const old_parent = inodes_.FindDir(hdr.nodeid, old_err);
  if (old_parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, old_err);
    return;
  }
  const int old_dir_fd = old_parent->dir_fd;

  int32_t new_err = 0;
  const InodeEntry* const new_parent = inodes_.FindDir(newdir, new_err);
  if (new_parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, new_err);
    return;
  }
  const int new_dir_fd = new_parent->dir_fd;

  const std::string old_str(oldname);
  const std::string new_str(newname);

  struct stat src_st{};
  const bool src_exists =
      (::fstatat(old_dir_fd, old_str.c_str(), &src_st, AT_SYMLINK_NOFOLLOW) == 0);

  struct stat dst_st{};
  const bool dst_exists =
      (::fstatat(new_dir_fd, new_str.c_str(), &dst_st, AT_SYMLINK_NOFOLLOW) == 0);

  const bool same_path = (hdr.nodeid == newdir && oldname == newname);
  const bool same_inode = (src_exists && dst_exists && src_st.st_dev == dst_st.st_dev &&
                           src_st.st_ino == dst_st.st_ino);

#if defined(__APPLE__)
  // On Darwin, `renameatx_np(..., RENAME_EXCL)` returns `0` rather than `EEXIST`
  // when source and destination resolve to the same vnode (self-rename or
  // hardlink to the same file). Reject that case explicitly with `-EEXIST` to
  // match Linux `renameat2(..., RENAME_NOREPLACE)` semantics while still running
  // all cross-inode `RENAME_NOREPLACE` renames atomically in the kernel.
  if ((flags & fuse::kRenameNoReplace) != 0U && dst_exists && (same_path || same_inode)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEexist);
    return;
  }
#endif

  const int rc = ((flags & fuse::kRenameNoReplace) != 0U)
                     ? RenameNoReplaceAt(old_dir_fd, old_str.c_str(), new_dir_fd, new_str.c_str())
                     : ::renameat(old_dir_fd, old_str.c_str(), new_dir_fd, new_str.c_str());
  if (rc != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  // POSIX rename is a no-op when `old` and `new` identify the same directory entry
  // or two hard links to the same inode (`mv a a`, `mv dir dir`, `ln a b; mv a b`).
  // Skip cache erasure and link rewriting in both cases so anchors remain intact.
  if (!same_path && !same_inode) {
    if (dst_exists && S_ISDIR(dst_st.st_mode)) {
      inodes_.EraseDirHostMapping(HostInoKey{dst_st.st_dev, dst_st.st_ino});
    }
    inodes_.MoveChildLink(hdr.nodeid, oldname, newdir, newname);
  }
  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleLink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                            std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseLinkIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  size_t off = sizeof(fuse::FuseLinkIn);
  std::string_view newname;
  if (!fuse_codec::ExtractCString(body, off, newname) ||
      !SandboxInodeTable::IsValidSingleComponent(newname)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const InodeEntry* const src = inodes_.Find(in.oldnodeid);
  if (src == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  if (src->is_dir) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEperm);
    return;
  }

  int src_parent_fd = -1;
  std::string src_name;
  if (!inodes_.ResolveNonDirAnchor(*src, src_parent_fd, src_name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  int32_t dst_err = 0;
  const InodeEntry* const dst_parent = inodes_.FindDir(hdr.nodeid, dst_err);
  if (dst_parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, dst_err);
    return;
  }
  const int dst_dir_fd = dst_parent->dir_fd;

  // If the link target's host inode is not already live in `host_ino_to_nodeid_`,
  // `LookupOrInsertChild` would require a new inode slot; enforce the cap before
  // creating a host hard link.
  if (const int32_t cap_err = inodes_.CheckNewInodeCapacity(/*is_dir=*/false); cap_err != 0) {
    struct stat src_st{};
    if (::fstatat(src_parent_fd, src_name.c_str(), &src_st, AT_SYMLINK_NOFOLLOW) == 0 &&
        !inodes_.IsReusableCachedInode(src_st)) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, cap_err);
      return;
    }
  }

  const std::string new_str(newname);
  // `flags = 0` explicitly avoids `AT_SYMLINK_FOLLOW`.
  if (::linkat(src_parent_fd, src_name.c_str(), dst_dir_fd, new_str.c_str(), 0) != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t err = inodes_.LookupOrInsertChild(hdr.nodeid, newname, entry);
  if (err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse_codec::WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleOpen(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                            std::vector<uint8_t>& out_buf) {
  fuse::FuseOpenIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (cfg_.read_only && fuse::LinuxOpenRequestsWrite(in.flags)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  // Reserve a handle slot BEFORE invoking `::openat` (which may carry `O_TRUNC`)
  // so `-EMFILE` never truncates a host file or leaks a descriptor.
  HandleSlotReservation slot;
  if (const int32_t slot_err = handle_table_.TryReserveSlot(slot); slot_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, slot_err);
    return;
  }

  const InodeEntry* const inode = inodes_.Find(hdr.nodeid);
  if (inode == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  if (inode->is_dir) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEisdir);
    return;
  }

  int parent_fd = -1;
  std::string name;
  if (!inodes_.ResolveNonDirAnchor(*inode, parent_fd, name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  const int host_flags = fuse::LinuxOpenFlagsToHost(in.flags, /*allow_create=*/false);
  const int fd = ::openat(parent_fd, name.c_str(), host_flags);
  if (fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  const uint64_t fh =
      handle_table_.CommitFileHandle(slot, std::make_shared<OwnedFd>(fd), inode->nodeid);

  fuse::FuseOpenOut out{};
  out.fh = fh;
  out.open_flags = 0U;
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleCreate(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  // Reserve a handle slot BEFORE `::openat(O_CREAT)` or `LookupOrInsertChild`
  // so handle exhaustion never leaves an orphaned host file or leaked `nlookup`.
  HandleSlotReservation slot;
  if (const int32_t slot_err = handle_table_.TryReserveSlot(slot); slot_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, slot_err);
    return;
  }

  fuse::FuseCreateIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  size_t off = sizeof(fuse::FuseCreateIn);
  std::string_view name;
  if (!fuse_codec::ExtractCString(body, off, name) ||
      !SandboxInodeTable::IsValidSingleComponent(name)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t parent_err = 0;
  const InodeEntry* const parent = inodes_.FindDir(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }
  const int parent_dir_fd = parent->dir_fd;

  const std::string name_str(name);

  // Pre-check inode capacity when `FUSE_CREATE` would need a new inode slot
  // (target does not already exist as a live entry in `host_ino_to_nodeid_`).
  if (const int32_t cap_err = inodes_.CheckNewInodeCapacity(/*is_dir=*/false); cap_err != 0) {
    struct stat pre_st{};
    const bool exists_and_reusable =
        ((in.flags & fuse::kLinuxOExcl) == 0U) &&
        (::fstatat(parent_dir_fd, name_str.c_str(), &pre_st, AT_SYMLINK_NOFOLLOW) == 0) &&
        inodes_.IsReusableCachedInode(pre_st);
    if (!exists_and_reusable) {
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, cap_err);
      return;
    }
  }

  const int host_flags =
      fuse::LinuxOpenFlagsToHost(in.flags | fuse::kLinuxOCreat, /*allow_create=*/true);
  const auto mode = static_cast<mode_t>((in.mode & 07777U) & ~in.umask);
  const int fd = ::openat(parent_dir_fd, name_str.c_str(), host_flags, mode);
  if (fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t lookup_err = inodes_.LookupOrInsertChild(hdr.nodeid, name, entry);
  if (lookup_err != 0) {
    ::close(fd);
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, lookup_err);
    return;
  }

  const uint64_t fh =
      handle_table_.CommitFileHandle(slot, std::make_shared<OwnedFd>(fd), entry.nodeid);

  struct CreateReply {
    fuse::FuseEntryOut entry{};
    fuse::FuseOpenOut open{};
  };
  static_assert(sizeof(CreateReply) == sizeof(fuse::FuseEntryOut) + sizeof(fuse::FuseOpenOut));

  CreateReply reply{};
  reply.entry = entry;
  reply.open.fh = fh;
  reply.open.open_flags = 0U;
  fuse_codec::WriteStructReply(out_buf, hdr.unique, reply);
}

void FuseServer::HandleRead(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                            std::vector<uint8_t>& out_buf, size_t max_out_bytes) {
  fuse::FuseReadIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  // Pin `OwnedFd` via `handle_table_` without touching `inode_mu_`, then run
  // blocking `::pread` completely unlocked so concurrent workers scale freely.
  const auto owned_fd = handle_table_.GetFileFd(in.fh, hdr.nodeid);
  if (owned_fd == nullptr || owned_fd->fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  // Cap payload to `kMaxReadBytes` alongside caller's `max_out_bytes` so an
  // untrusted guest passing huge `in.size` + `max_out_bytes` cannot trigger OOM.
  const size_t max_payload =
      std::min<size_t>(kMaxReadBytes, max_out_bytes - sizeof(fuse::FuseOutHeader));
  const size_t req_size = std::min<size_t>(in.size, max_payload);

  out_buf.resize(sizeof(fuse::FuseOutHeader) + req_size);
  uint8_t* const dst = out_buf.data() + sizeof(fuse::FuseOutHeader);

  size_t total = 0U;
  while (total < req_size) {
    const ssize_t n =
        ::pread(owned_fd->fd, dst + total, req_size - total, static_cast<off_t>(in.offset + total));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
      return;
    }
    if (n == 0) {
      break;  // EOF.
    }
    total += static_cast<size_t>(n);
  }

  fuse::FuseOutHeader out{};
  out.len = static_cast<uint32_t>(sizeof(fuse::FuseOutHeader) + total);
  out.error = 0;
  out.unique = hdr.unique;
  std::memcpy(out_buf.data(), &out, sizeof(out));
  out_buf.resize(sizeof(fuse::FuseOutHeader) + total);
}

void FuseServer::HandleWrite(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseWriteIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (body.size() - sizeof(fuse::FuseWriteIn) < in.size) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const auto owned_fd = handle_table_.GetFileFd(in.fh, hdr.nodeid);
  if (owned_fd == nullptr || owned_fd->fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  // Guard `off_t` addition against signed overflow before passing `in.offset + total`
  // to POSIX `::pwrite`.
  constexpr auto kMaxOff = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  if (in.offset > kMaxOff || static_cast<uint64_t>(in.size) > kMaxOff - in.offset) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEfbig);
    return;
  }

  const uint8_t* const src = body.data() + sizeof(fuse::FuseWriteIn);
  size_t total = 0U;
  while (total < in.size) {
    const ssize_t n =
        ::pwrite(owned_fd->fd, src + total, in.size - total, static_cast<off_t>(in.offset + total));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
      return;
    }
    if (n == 0) {
      if (total == 0U) {
        fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEio);
        return;
      }
      break;
    }
    total += static_cast<size_t>(n);
  }

  fuse::FuseWriteOut out{};
  out.size = static_cast<uint32_t>(total);
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleFlush(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf) {
  fuse::FuseFlushIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (!handle_table_.HasFileHandle(in.fh, hdr.nodeid)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleRelease(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf) {
  fuse::FuseReleaseIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (!handle_table_.ReleaseFile(in.fh, hdr.nodeid)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleFsync(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf, bool is_dir) {
  fuse::FuseFsyncIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const auto owned_fd = is_dir ? handle_table_.GetDirFd(in.fh, hdr.nodeid)
                               : handle_table_.GetFileFd(in.fh, hdr.nodeid);
  if (owned_fd == nullptr || owned_fd->fd < 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  while (::fsync(owned_fd->fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleOpendir(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf) {
  // Step 1: Reserve a handle slot and check directory snapshot headroom before
  // touching `inode_mu_` or opening host fds.
  HandleSlotReservation slot;
  if (const int32_t slot_err =
          handle_table_.TryReserveSlot(slot, /*require_dir_snapshot_headroom=*/true);
      slot_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, slot_err);
    return;
  }

  // Step 2: Acquire `inode_mu_` ONLY long enough to validate `hdr.nodeid`,
  // capture `expected_gen` (strict lock order `inode_mu_` -> `handle_table_.mu_`),
  // open an independent open file description for scanning, and duplicate a
  // `keep_fd` retained for `fstatat` / `FUSE_FSYNCDIR`.
  uint64_t expected_gen = 0ULL;
  int scan_fd = -1;
  int keep_fd = -1;
  int32_t prep_err = 0;
  {
    std::lock_guard<std::mutex> lock(inode_mu_);
    int32_t dir_err = 0;
    const InodeEntry* const inode = inodes_.FindDir(hdr.nodeid, dir_err);
    if (inode == nullptr) {
      prep_err = dir_err;
    } else {
      expected_gen = handle_table_.ResetGen();

      // Open an independent kernel open file description (`openat(dir_fd, ".")`)
      // rather than `F_DUPFD_CLOEXEC` so concurrent `OPENDIR`s on the same
      // directory never share or race on a single kernel directory stream offset.
      scan_fd = ::openat(inode->dir_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
      if (scan_fd < 0) {
        prep_err = fuse::HostErrnoToLinux(errno);
      } else {
        keep_fd = ::fcntl(inode->dir_fd, F_DUPFD_CLOEXEC, 0);
        if (keep_fd < 0) {
          prep_err = fuse::HostErrnoToLinux(errno);
          ::close(scan_fd);
          scan_fd = -1;
        }
      }
    }
  }

  if (prep_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, prep_err);
    return;
  }

  // Step 3: Completely lock-free directory snapshot scan (`fdopendir` /
  // `readdir` / `fstatat(keep_fd, ...)` / `closedir`).
  auto owned_keep_fd = std::make_shared<OwnedFd>(keep_fd);
  DIR* const dir = ::fdopendir(scan_fd);
  if (dir == nullptr) {
    const int saved_errno = errno;
    ::close(scan_fd);
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
    return;
  }

  std::vector<DirSnapEntry> entries;
  size_t snapshot_bytes = 0U;
  const size_t max_snap_bytes = limits_.max_total_dir_snapshot_bytes;

  while (true) {
    errno = 0;
    struct dirent* const de = ::readdir(dir);
    if (de == nullptr) {
      break;
    }

    const std::string_view entry_name(de->d_name);
    const size_t entry_bytes = sizeof(DirSnapEntry) + entry_name.size();
    if (snapshot_bytes >= max_snap_bytes || entry_bytes > max_snap_bytes - snapshot_bytes) {
      ::closedir(dir);
      fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnomem);
      return;
    }

    const bool is_dot_entry = (entry_name == "." || entry_name == "..");
    uint32_t d_type = fuse::kLinuxDtUnknown;
    uint64_t host_ino = static_cast<uint64_t>(de->d_ino);

    if (is_dot_entry) {
      // Never call `fstatat` on `.` or `..` (which would escape `root_fd_` on
      // `DT_UNKNOWN` filesystems), and confine root `.`/`..` `ino` to `kRootNodeId`.
      d_type = fuse::kLinuxDtDir;
      if (hdr.nodeid == fuse::kRootNodeId) {
        host_ino = fuse::kRootNodeId;
      }
    } else {
      d_type = fuse_codec::HostDirentTypeToLinux(de->d_type);
      if (d_type == fuse::kLinuxDtUnknown) {
        struct stat st{};
        if (::fstatat(owned_keep_fd->fd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
          d_type = fuse::HostModeToLinuxDType(st.st_mode);
        }
      }
    }

    entries.push_back(DirSnapEntry{std::string(entry_name), host_ino, d_type});
    snapshot_bytes += entry_bytes;
  }
  ::closedir(dir);

  // Step 4: Commit under `handle_table_.mu_`, rejecting stale post-reset scans
  // (`-ESTALE`) and aggregate snapshot budget overflows (`-ENOMEM`).
  uint64_t fh = 0ULL;
  const int32_t commit_err =
      handle_table_.CommitDirHandle(slot, expected_gen, std::move(owned_keep_fd), hdr.nodeid,
                                    std::move(entries), snapshot_bytes, fh);
  if (commit_err != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, commit_err);
    return;
  }

  fuse::FuseOpenOut out{};
  out.fh = fh;
  out.open_flags = 0U;
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleReaddir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf, size_t max_out_bytes, bool plus) {
  fuse::FuseReadIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  // Fetch immutable shared snapshot outside `inode_mu_` so plain `READDIR`
  // runs completely free of `inode_mu_` and `READDIRPLUS` never nests
  // `handle_table_.mu_` around `inode_mu_`.
  const auto entries_ptr = handle_table_.GetDirSnapshot(in.fh, hdr.nodeid);
  if (entries_ptr == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  // Cap directory payload to `kMaxReadBytes` alongside `in.size` and `max_out_bytes`.
  const size_t max_payload = std::min<size_t>(
      {static_cast<size_t>(in.size), max_out_bytes - sizeof(fuse::FuseOutHeader), kMaxReadBytes});
  std::vector<uint8_t> payload;
  payload.reserve(std::min<size_t>(max_payload, 4096U));

  const auto& entries = *entries_ptr;
  if (!plus) {
    for (size_t idx = static_cast<size_t>(in.offset); idx < entries.size(); ++idx) {
      const DirSnapEntry& item = entries[idx];
      if (!fuse_codec::AppendDirent(payload, max_payload, item.host_ino,
                                    static_cast<uint64_t>(idx + 1U), item.d_type, item.name)) {
        break;
      }
    }
    fuse_codec::WritePayloadReply(out_buf, hdr.unique, payload);
    return;
  }

  {
    std::lock_guard<std::mutex> lock(inode_mu_);
    for (size_t idx = static_cast<size_t>(in.offset); idx < entries.size(); ++idx) {
      const DirSnapEntry& item = entries[idx];

      // Check buffer fit BEFORE `LookupOrInsertChild` so we never leak an
      // `nlookup` reference count for a truncated entry.
      if (fuse_codec::DirentplusRecordSize(item.name.size()) > max_payload - payload.size()) {
        break;
      }

      fuse::FuseEntryOut entry_out{};
      uint64_t dirent_ino = item.host_ino;

      if (item.name == "." || item.name == "..") {
        // Per Linux FUSE `READDIRPLUS` contract, `.` and `..` carry `nodeid = 0`
        // and must NOT increment `nlookup`.
        entry_out.nodeid = 0ULL;
        dirent_ino = item.host_ino;
      } else {
        const int32_t err = inodes_.LookupOrInsertChild(hdr.nodeid, item.name, entry_out);
        if (err == -fuse::kLinuxEmfile || err == -fuse::kLinuxEnomem) {
          // Standard Linux FUSE `READDIRPLUS` fallback when inode/dir_fd caps
          // saturate: emit `entry_out.nodeid = 0` so entries remain visible and
          // the kernel issues `FUSE_LOOKUP` on demand without inflating `nlookup`.
          entry_out = fuse::FuseEntryOut{};
          entry_out.nodeid = 0ULL;
          dirent_ino = item.host_ino;
        } else if (err != 0) {
          // Skip entries deleted concurrently since `OPENDIR`.
          continue;
        } else {
          dirent_ino = entry_out.nodeid;
        }
      }

      if (!fuse_codec::AppendDirentplus(payload, max_payload, entry_out, dirent_ino,
                                        static_cast<uint64_t>(idx + 1U), item.d_type, item.name)) {
        break;
      }
    }
  }

  fuse_codec::WritePayloadReply(out_buf, hdr.unique, payload);
}

void FuseServer::HandleReleasedir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                                  std::vector<uint8_t>& out_buf) {
  fuse::FuseReleaseIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (!handle_table_.ReleaseDir(in.fh, hdr.nodeid)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleStatfs(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf) {
  struct statvfs st{};
  if (::fstatvfs(inodes_.RootFd(), &st) != 0) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseStatfsOut out{};
  out.st.blocks = static_cast<uint64_t>(st.f_blocks);
  out.st.bfree = static_cast<uint64_t>(st.f_bfree);
  out.st.bavail = static_cast<uint64_t>(st.f_bavail);
  out.st.files = static_cast<uint64_t>(st.f_files);
  out.st.ffree = static_cast<uint64_t>(st.f_ffree);
  out.st.bsize = (st.f_bsize > 0) ? static_cast<uint32_t>(st.f_bsize) : 4096U;
  out.st.namelen = (st.f_namemax > 0) ? static_cast<uint32_t>(st.f_namemax) : 255U;
  out.st.frsize = (st.f_frsize > 0) ? static_cast<uint32_t>(st.f_frsize) : out.st.bsize;
  fuse_codec::WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleAccess(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf) {
  fuse::FuseAccessIn in{};
  if (!fuse_codec::ReadPod(body, 0U, in)) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (inodes_.Find(hdr.nodeid) == nullptr) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  // Linux `W_OK == 2`.
  if (cfg_.read_only && (in.mask & 2U) != 0U) {
    fuse_codec::WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse_codec::WriteErrorReply(out_buf, hdr.unique, 0);
}

}  // namespace prism
