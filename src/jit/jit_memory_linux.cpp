// =============================================================================
// jit/jit_memory_linux.cpp — Linux Dual-Mapped (RX + RW) W^X JIT Memory
// =============================================================================
//
// Implements strict W^X executable JIT memory on Linux (`x86_64` and `aarch64`)
// using dual virtual mappings over a single anonymous shared-memory file
// descriptor (`memfd_create`, with `shm_open` + immediate `shm_unlink` fallback):
//   - `exec_base_`  : `PROT_READ | PROT_EXEC` (`MAP_SHARED`) — never writable.
//   - `write_base_` : `PROT_READ | PROT_WRITE` (`MAP_SHARED`) — never executable.
//
// Because both views map the exact same physical pages, writes through
// `WritableBase()` become visible at `ExecBase()` without `mprotect` syscalls,
// TLB shootdowns, or RWX race windows, making `JitMemory::WriteScope` a
// zero-cost no-op.
// =============================================================================

// Expose `memfd_create` and `MFD_CLOEXEC` under strict `-std=c++20` (`CMAKE_CXX_EXTENSIONS OFF`)
// across glibc, Clang/libc++, and musl before `<features.h>` is first included.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "jit/jit_memory.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>

namespace prism {

namespace {

size_t HostPageSize() noexcept {
  const long raw_page = ::sysconf(_SC_PAGESIZE);
  return raw_page > 0 ? static_cast<size_t>(raw_page) : size_t{4096};
}

// Creates an unlinked anonymous shared-memory fd backed by RAM for dual RX/RW
// `mmap` views. Prefers `memfd_create` (Linux >= 3.17) and falls back to
// `shm_open` + immediate `shm_unlink` if `memfd_create` is blocked.
int CreateAnonymousShmFd(int& out_errno) noexcept {
  out_errno = 0;

#if defined(__linux__) && defined(MFD_CLOEXEC)
  const int mfd = ::memfd_create("prism-jit", MFD_CLOEXEC);
  if (mfd >= 0) {
    return mfd;
  }

  out_errno = errno;
  if (out_errno != ENOSYS && out_errno != EPERM && out_errno != EINVAL) {
    return -1;
  }
#endif

  // Fallback path for restricted kernels/containers lacking `memfd_create`:
  // create a uniquely named POSIX shm object and unlink it immediately.
  static std::atomic<uint64_t> g_shm_seq{0};
  const pid_t pid = ::getpid();

  for (int attempt = 0; attempt < 16; ++attempt) {
    const uint64_t seq = g_shm_seq.fetch_add(1U, std::memory_order_relaxed);
    char name[64];
    std::snprintf(name, sizeof(name), "/prism-jit-%lld-%llu", static_cast<long long>(pid),
                  static_cast<unsigned long long>(seq));

    const int fd = ::shm_open(name, O_RDWR | O_CREAT | O_EXCL, S_IRUSR | S_IWUSR);
    if (fd >= 0) {
      // Unlink immediately so no `/dev/shm` entry leaks even on abnormal exit,
      // and apply `FD_CLOEXEC` via POSIX `fcntl` rather than non-POSIX `O_CLOEXEC`.
      (void)::shm_unlink(name);
      (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);
      return fd;
    }

    out_errno = errno;
    if (out_errno != EEXIST) {
      return -1;
    }
  }

  return -1;
}

}  // namespace

// Dual-mapped Linux memory writes directly through `WritableBase()` (`RW`)
// while executing from `ExecBase()` (`RX`), so no W^X toggle is required.
JitMemory::WriteScope::WriteScope(JitMemory& /*mem*/) noexcept {}
JitMemory::WriteScope::~WriteScope() noexcept = default;

Result<JitMemory> JitMemory::Create(size_t size_bytes) {
  if (size_bytes == 0) {
    return JitMemory{};
  }

  // Round up to host OS page granularity and check `off_t` bounds for `ftruncate`.
  const size_t page_size = HostPageSize();
  if (size_bytes > std::numeric_limits<size_t>::max() - (page_size - 1)) {
    return Status::Error(ErrorCode::OVERFLOW_ERROR,
                         "JitMemory: requested allocation size overflows page alignment");
  }
  const size_t aligned_size = ((size_bytes + page_size - 1) / page_size) * page_size;
  if (aligned_size > static_cast<size_t>(std::numeric_limits<off_t>::max())) {
    return Status::Error(ErrorCode::OVERFLOW_ERROR,
                         "JitMemory: requested allocation size exceeds off_t range");
  }

  int fd_err = 0;
  const int fd = CreateAnonymousShmFd(fd_err);
  if (fd < 0) {
    return Status::Errorf(ErrorCode::IO_ERROR, "JitMemory: anonymous shm fd creation failed: {}",
                          std::strerror(fd_err));
  }

  if (::ftruncate(fd, static_cast<off_t>(aligned_size)) != 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "JitMemory: ftruncate({}) failed: {}", aligned_size,
                          std::strerror(err));
  }

  // Map the execute-only view (`PROT_READ | PROT_EXEC`) first.
  void* const rx_mem =
      ::mmap(nullptr, aligned_size, PROT_READ | PROT_EXEC, MAP_SHARED, fd, /*offset=*/0);
  if (rx_mem == MAP_FAILED) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "JitMemory: mmap(PROT_READ|PROT_EXEC) failed: {}",
                          std::strerror(err));
  }

  // Map the writable alias (`PROT_READ | PROT_WRITE`) onto the same backing pages.
  void* const rw_mem =
      ::mmap(nullptr, aligned_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, /*offset=*/0);
  if (rw_mem == MAP_FAILED) {
    const int err = errno;
    ::munmap(rx_mem, aligned_size);
    ::close(fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "JitMemory: mmap(PROT_READ|PROT_WRITE) failed: {}",
                          std::strerror(err));
  }

  // Both mappings hold kernel references to the anonymous inode; close fd now.
  ::close(fd);

  return JitMemory(static_cast<uint8_t*>(rx_mem), static_cast<uint8_t*>(rw_mem), aligned_size);
}

JitMemory::~JitMemory() {
  if (size_ == 0) {
    return;
  }

  if (write_base_ != nullptr && write_base_ != exec_base_) {
    ::munmap(write_base_, size_);
  }
  if (exec_base_ != nullptr) {
    ::munmap(exec_base_, size_);
  }
}

JitMemory::JitMemory(JitMemory&& other) noexcept
    : exec_base_(other.exec_base_), write_base_(other.write_base_), size_(other.size_) {
  other.exec_base_ = nullptr;
  other.write_base_ = nullptr;
  other.size_ = 0;
}

JitMemory& JitMemory::operator=(JitMemory&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  if (size_ > 0) {
    if (write_base_ != nullptr && write_base_ != exec_base_) {
      ::munmap(write_base_, size_);
    }
    if (exec_base_ != nullptr) {
      ::munmap(exec_base_, size_);
    }
  }

  exec_base_ = other.exec_base_;
  write_base_ = other.write_base_;
  size_ = other.size_;
  other.exec_base_ = nullptr;
  other.write_base_ = nullptr;
  other.size_ = 0;
  return *this;
}

uint8_t* JitMemory::ToWritable(void* exec_ptr) const noexcept {
  if (exec_base_ == nullptr || write_base_ == nullptr || exec_ptr == nullptr) {
    return nullptr;
  }

  const uintptr_t p = reinterpret_cast<uintptr_t>(exec_ptr);
  const uintptr_t base = reinterpret_cast<uintptr_t>(exec_base_);
  if (p < base || (p - base) >= size_) {
    return nullptr;
  }

  return write_base_ + static_cast<size_t>(p - base);
}

void JitMemory::InvalidateIcache(void* exec_ptr, size_t len) noexcept {
  if (exec_ptr != nullptr && len > 0) {
    // Compiler builtin lowers to a no-op on x86_64 and to `dc cvau` + `ic ivau`
    // cache maintenance on Linux AArch64.
    auto* const begin = static_cast<char*>(exec_ptr);
    __builtin___clear_cache(begin, begin + len);
  }
}

}  // namespace prism
