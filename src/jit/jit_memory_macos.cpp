// =============================================================================
// jit/jit_memory_macos.cpp — macOS Apple Silicon MAP_JIT Memory Implementation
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
#include <string>

namespace prism {

namespace {

// Tracks nested `JitMemory::WriteScope` activations per thread so inner scopes
// never prematurely re-enable write protection before an outer write finishes.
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

JitMemory::WriteScope::WriteScope() noexcept {
    if (g_write_scope_depth == 0 && JitWriteProtectSupported()) {
        // Pass `false` (`0`) to make `MAP_JIT` pages writable on this thread.
        ::pthread_jit_write_protect_np(0);
    }
    ++g_write_scope_depth;
}

JitMemory::WriteScope::~WriteScope() noexcept {
    assert(g_write_scope_depth > 0);
    if (g_write_scope_depth > 0) {
        --g_write_scope_depth;
        if (g_write_scope_depth == 0 && JitWriteProtectSupported()) {
            // Pass `true` (`1`) to restore execute-only protection on this thread.
            ::pthread_jit_write_protect_np(1);
        }
    }
}

Result<JitMemory> JitMemory::Create(size_t size_bytes) {
    if (size_bytes == 0) {
        return JitMemory{};
    }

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

    return JitMemory(static_cast<uint8_t*>(mem), aligned_size);
}

JitMemory::~JitMemory() {
    if (base_ != nullptr && size_ > 0) {
        ::munmap(base_, size_);
    }
}

JitMemory::JitMemory(JitMemory&& other) noexcept : base_(other.base_), size_(other.size_) {
    other.base_ = nullptr;
    other.size_ = 0;
}

JitMemory& JitMemory::operator=(JitMemory&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    if (base_ != nullptr && size_ > 0) {
        ::munmap(base_, size_);
    }
    base_ = other.base_;
    size_ = other.size_;
    other.base_ = nullptr;
    other.size_ = 0;
    return *this;
}

void JitMemory::InvalidateIcache(void* ptr, size_t len) noexcept {
    if (ptr != nullptr && len > 0) {
        ::sys_icache_invalidate(ptr, len);
    }
}

}  // namespace prism
