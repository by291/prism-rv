// =============================================================================
// jit/jit_memory_macos.cpp — macOS Apple Silicon MAP_JIT Memory Implementation
// =============================================================================
//
// Allocates a single `MAP_JIT` virtual region (`exec_base_ == write_base_`)
// and toggles per-thread W^X protection via `pthread_jit_write_protect_np`
// inside `JitMemory::WriteScope` with a `thread_local` nesting counter so
// batched patching coalesces to a single hardware W^X toggle.
// =============================================================================

#include "jit/jit_memory.hpp"

#include <libkern/OSCacheControl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cassert>
#include <cerrno>
#include <cstring>
#include <limits>

namespace prism {

namespace {

// Tracks nested `JitMemory::WriteScope` activations per thread so inner scopes
// never prematurely re-enable write protection before an outer batch finishes.
thread_local int g_write_scope_depth = 0;

bool JitWriteProtectSupported() noexcept {
  static const bool supported = (::pthread_jit_write_protect_supported_np() != 0);
  return supported;
}

size_t HostPageSize() noexcept {
  const long raw_page = ::sysconf(_SC_PAGESIZE);
  return raw_page > 0 ? static_cast<size_t>(raw_page) : size_t{16384};
}

}  // namespace

JitMemory::WriteScope::WriteScope(JitMemory& /*mem*/) noexcept {
  if (g_write_scope_depth == 0 && JitWriteProtectSupported()) {
    // Pass `0` (`false`) to make `MAP_JIT` pages writable on this thread.
    ::pthread_jit_write_protect_np(0);
  }
  ++g_write_scope_depth;
}

JitMemory::WriteScope::~WriteScope() noexcept {
  assert(g_write_scope_depth > 0);
  if (g_write_scope_depth > 0) {
    --g_write_scope_depth;
    if (g_write_scope_depth == 0 && JitWriteProtectSupported()) {
      // Pass `1` (`true`) to restore execute-only protection on this thread.
      ::pthread_jit_write_protect_np(1);
    }
  }
}

Result<JitMemory> JitMemory::Create(size_t size_bytes) {
  if (size_bytes == 0) {
    return JitMemory{};
  }

  // Round up to the host OS page granularity (16 KiB on Apple Silicon) while
  // guarding against `size_t` wrap-around.
  const size_t page_size = HostPageSize();
  if (size_bytes > std::numeric_limits<size_t>::max() - (page_size - 1)) {
    return Status::Error(ErrorCode::OVERFLOW_ERROR,
                         "JitMemory: requested allocation size overflows page alignment");
  }
  const size_t aligned_size = ((size_bytes + page_size - 1) / page_size) * page_size;

  void* const mem = ::mmap(nullptr, aligned_size, PROT_READ | PROT_WRITE | PROT_EXEC,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
  if (mem == MAP_FAILED) {
    return Status::Errorf(ErrorCode::IO_ERROR, "JitMemory: mmap(MAP_JIT) failed: {}",
                          std::strerror(errno));
  }

  // On macOS `MAP_JIT`, the same virtual address serves as both executable and
  // writable view, with hardware per-thread W^X gating access via `WriteScope`.
  auto* const base = static_cast<uint8_t*>(mem);
  return JitMemory(base, base, aligned_size);
}

JitMemory::~JitMemory() {
  if (exec_base_ != nullptr && size_ > 0) {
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

  if (exec_base_ != nullptr && size_ > 0) {
    ::munmap(exec_base_, size_);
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
    ::sys_icache_invalidate(exec_ptr, len);
  }
}

}  // namespace prism
