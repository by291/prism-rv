#pragma once

// =============================================================================
// fs/fuse_abi_translate.hpp — Linux RISC-V <-> Host POSIX ABI Translation
// =============================================================================
//
// Translates between Linux RISC-V UAPI constants (what the guest kernel sends
// and expects inside FUSE v7.31 payloads) and host OS POSIX constants (which
// differ substantially between macOS Darwin and Linux):
//   - Host `errno`      -> Negative Linux `errno` (`HostErrnoToLinux`)
//   - Linux `O_*` flags -> Host `openat` flags (`LinuxOpenFlagsToHost`)
//   - Host `struct stat` -> `FuseAttr` with squashed guest root `uid/gid = 0`
//   - Host `st_mode`    -> Linux `DT_*` directory entry type
// =============================================================================

#include <fcntl.h>
#include <sys/stat.h>
#include <cerrno>
#include <cstdint>

#include "fs/fuse_protocol.hpp"

namespace prism::fuse {

// Canonical Linux RISC-V `errno` numbers (`include/uapi/asm-generic/errno*.h`).
inline constexpr int32_t kLinuxEperm = 1;
inline constexpr int32_t kLinuxEnoent = 2;
inline constexpr int32_t kLinuxEintr = 4;
inline constexpr int32_t kLinuxEio = 5;
inline constexpr int32_t kLinuxEnxio = 6;
inline constexpr int32_t kLinuxEbadf = 9;
inline constexpr int32_t kLinuxEagain = 11;
inline constexpr int32_t kLinuxEnomem = 12;
inline constexpr int32_t kLinuxEacces = 13;
inline constexpr int32_t kLinuxEfault = 14;
inline constexpr int32_t kLinuxEbusy = 16;
inline constexpr int32_t kLinuxEexist = 17;
inline constexpr int32_t kLinuxExdev = 18;
inline constexpr int32_t kLinuxEnodev = 19;
inline constexpr int32_t kLinuxEnotdir = 20;
inline constexpr int32_t kLinuxEisdir = 21;
inline constexpr int32_t kLinuxEinval = 22;
inline constexpr int32_t kLinuxEnfile = 23;
inline constexpr int32_t kLinuxEmfile = 24;
inline constexpr int32_t kLinuxEfbig = 27;
inline constexpr int32_t kLinuxEnospc = 28;
inline constexpr int32_t kLinuxEspipe = 29;
inline constexpr int32_t kLinuxErofs = 30;
inline constexpr int32_t kLinuxEmlink = 31;
inline constexpr int32_t kLinuxEpipe = 32;
inline constexpr int32_t kLinuxErange = 34;
inline constexpr int32_t kLinuxEnametoolong = 36;
inline constexpr int32_t kLinuxEnosys = 38;
inline constexpr int32_t kLinuxEnotempty = 39;
inline constexpr int32_t kLinuxEloop = 40;
inline constexpr int32_t kLinuxEnodata = 61;
inline constexpr int32_t kLinuxEoverflow = 75;
inline constexpr int32_t kLinuxEopnotsupp = 95;
inline constexpr int32_t kLinuxEstale = 116;

// Canonical Linux RISC-V `O_*` open flags (`include/uapi/asm-generic/fcntl.h`).
inline constexpr uint32_t kLinuxOAccMode = 0x3U;
inline constexpr uint32_t kLinuxORdOnly = 0x0U;
inline constexpr uint32_t kLinuxOWrOnly = 0x1U;
inline constexpr uint32_t kLinuxORdWr = 0x2U;
inline constexpr uint32_t kLinuxOCreat = 0100U;
inline constexpr uint32_t kLinuxOExcl = 0200U;
inline constexpr uint32_t kLinuxOTrunc = 01000U;
inline constexpr uint32_t kLinuxOAppend = 02000U;
inline constexpr uint32_t kLinuxONonblock = 04000U;
inline constexpr uint32_t kLinuxODirectory = 0200000U;
inline constexpr uint32_t kLinuxONoFollow = 0400000U;

// Canonical Linux `DT_*` directory entry types (`include/linux/fs.h`).
inline constexpr uint32_t kLinuxDtUnknown = 0U;
inline constexpr uint32_t kLinuxDtFifo = 1U;
inline constexpr uint32_t kLinuxDtChr = 2U;
inline constexpr uint32_t kLinuxDtDir = 4U;
inline constexpr uint32_t kLinuxDtBlk = 6U;
inline constexpr uint32_t kLinuxDtReg = 8U;
inline constexpr uint32_t kLinuxDtLnk = 10U;
inline constexpr uint32_t kLinuxDtSock = 12U;

// Converts a host POSIX `errno` value into the matching positive Linux `errno`.
inline int32_t HostErrnoToLinuxPositive(int host_errno) noexcept {
  switch (host_errno) {
    case 0:
      return 0;
    case EPERM:
      return kLinuxEperm;
    case ENOENT:
      return kLinuxEnoent;
    case EINTR:
      return kLinuxEintr;
    case EIO:
      return kLinuxEio;
    case ENXIO:
      return kLinuxEnxio;
    case EBADF:
      return kLinuxEbadf;
    case EAGAIN:
      return kLinuxEagain;
    case ENOMEM:
      return kLinuxEnomem;
    case EACCES:
      return kLinuxEacces;
    case EFAULT:
      return kLinuxEfault;
    case EBUSY:
      return kLinuxEbusy;
    case EEXIST:
      return kLinuxEexist;
    case EXDEV:
      return kLinuxExdev;
    case ENODEV:
      return kLinuxEnodev;
    case ENOTDIR:
      return kLinuxEnotdir;
    case EISDIR:
      return kLinuxEisdir;
    case EINVAL:
      return kLinuxEinval;
    case ENFILE:
      return kLinuxEnfile;
    case EMFILE:
      return kLinuxEmfile;
    case EFBIG:
      return kLinuxEfbig;
    case ENOSPC:
      return kLinuxEnospc;
    case ESPIPE:
      return kLinuxEspipe;
    case EROFS:
      return kLinuxErofs;
    case EMLINK:
      return kLinuxEmlink;
    case EPIPE:
      return kLinuxEpipe;
    case ERANGE:
      return kLinuxErange;
    case ENAMETOOLONG:
      return kLinuxEnametoolong;
    case ENOSYS:
      return kLinuxEnosys;
    case ENOTEMPTY:
      return kLinuxEnotempty;
    case ELOOP:
      return kLinuxEloop;
#ifdef ENODATA
    case ENODATA:
      return kLinuxEnodata;
#endif
    case EOVERFLOW:
      return kLinuxEoverflow;
    case EOPNOTSUPP:
#if defined(ENOTSUP) && (ENOTSUP != EOPNOTSUPP)
    case ENOTSUP:
#endif
      return kLinuxEopnotsupp;
    case ESTALE:
      return kLinuxEstale;
    default:
      return kLinuxEio;
  }
}

// Converts a host POSIX `errno` into the negative Linux error code carried in
// `FuseOutHeader::error`.
inline int32_t HostErrnoToLinux(int host_errno) noexcept {
  return -HostErrnoToLinuxPositive(host_errno);
}

// Returns `true` if Linux open flags request any write or truncation capability.
inline bool LinuxOpenRequestsWrite(uint32_t linux_flags) noexcept {
  const uint32_t acc = linux_flags & kLinuxOAccMode;
  if (acc == kLinuxOWrOnly || acc == kLinuxORdWr) {
    return true;
  }

  return (linux_flags & (kLinuxOCreat | kLinuxOTrunc | kLinuxOAppend)) != 0U;
}

// Translates Linux `O_*` flags into safe host `openat()` flags.
//
// Critical cross-platform invariants:
//   1. Always enforces `O_NOFOLLOW | O_CLOEXEC` so host symlinks are never
//      followed outside the sandbox and fds never leak across exec.
//   2. Strips `O_APPEND`: on macOS Darwin, `pwrite(fd, ..., offset)` on an
//      `O_APPEND` fd ignores `offset` and always appends at EOF, whereas the
//      guest Linux FUSE client already resolves append offsets before issuing
//      `FUSE_WRITE`.
//   3. Strips `O_NONBLOCK` and `O_CREAT`/`O_EXCL` unless `allow_create` is true
//      (for `FUSE_CREATE`).
inline int LinuxOpenFlagsToHost(uint32_t linux_flags, bool allow_create) noexcept {
  int host_flags = O_NOFOLLOW | O_CLOEXEC;

  switch (linux_flags & kLinuxOAccMode) {
    case kLinuxOWrOnly:
      host_flags |= O_WRONLY;
      break;
    case kLinuxORdWr:
      host_flags |= O_RDWR;
      break;
    case kLinuxORdOnly:
    default:
      host_flags |= O_RDONLY;
      break;
  }

  if (allow_create) {
    if ((linux_flags & kLinuxOCreat) != 0U) {
      host_flags |= O_CREAT;
    }
    if ((linux_flags & kLinuxOExcl) != 0U) {
      host_flags |= O_EXCL;
    }
  }

  if ((linux_flags & kLinuxOTrunc) != 0U) {
    host_flags |= O_TRUNC;
  }

  if ((linux_flags & kLinuxODirectory) != 0U) {
    host_flags |= O_DIRECTORY;
  }

  return host_flags;
}

// Converts a host `st_mode` value into a Linux `DT_*` directory entry type.
inline uint32_t HostModeToLinuxDType(mode_t mode) noexcept {
  switch (mode & S_IFMT) {
    case S_IFREG:
      return kLinuxDtReg;
    case S_IFDIR:
      return kLinuxDtDir;
    case S_IFLNK:
      return kLinuxDtLnk;
    case S_IFIFO:
      return kLinuxDtFifo;
    case S_IFCHR:
      return kLinuxDtChr;
    case S_IFBLK:
      return kLinuxDtBlk;
    case S_IFSOCK:
      return kLinuxDtSock;
    default:
      return kLinuxDtUnknown;
  }
}

// Populates a Linux `FuseAttr` from a host `struct stat`, using `guest_ino` as
// the reported inode number and squashing `uid`/`gid` to guest root (`0:0`) so
// unprivileged macOS/Linux host ownership does not interfere with guest `root`.
inline FuseAttr HostStatToFuseAttr(const struct stat& st, uint64_t guest_ino) noexcept {
  FuseAttr attr{};
  attr.ino = guest_ino;
  attr.size = (st.st_size >= 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
  attr.blocks = (st.st_blocks >= 0) ? static_cast<uint64_t>(st.st_blocks) : 0ULL;

#if defined(__APPLE__)
  attr.atime = static_cast<uint64_t>(st.st_atimespec.tv_sec);
  attr.atimensec = static_cast<uint32_t>(st.st_atimespec.tv_nsec);
  attr.mtime = static_cast<uint64_t>(st.st_mtimespec.tv_sec);
  attr.mtimensec = static_cast<uint32_t>(st.st_mtimespec.tv_nsec);
  attr.ctime = static_cast<uint64_t>(st.st_ctimespec.tv_sec);
  attr.ctimensec = static_cast<uint32_t>(st.st_ctimespec.tv_nsec);
#else
  attr.atime = static_cast<uint64_t>(st.st_atim.tv_sec);
  attr.atimensec = static_cast<uint32_t>(st.st_atim.tv_nsec);
  attr.mtime = static_cast<uint64_t>(st.st_mtim.tv_sec);
  attr.mtimensec = static_cast<uint32_t>(st.st_mtim.tv_nsec);
  attr.ctime = static_cast<uint64_t>(st.st_ctim.tv_sec);
  attr.ctimensec = static_cast<uint32_t>(st.st_ctim.tv_nsec);
#endif

  // POSIX `S_IFMT` and `07777` permission bits share identical numeric values on
  // Darwin and Linux.
  attr.mode = static_cast<uint32_t>(st.st_mode);
  attr.nlink = static_cast<uint32_t>(st.st_nlink);
  attr.uid = 0U;
  attr.gid = 0U;
  attr.rdev = static_cast<uint32_t>(st.st_rdev);
  attr.blksize = (st.st_blksize > 0) ? static_cast<uint32_t>(st.st_blksize) : 4096U;
  attr.flags = 0U;
  return attr;
}

}  // namespace prism::fuse
