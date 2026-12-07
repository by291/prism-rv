// =============================================================================
// jit/code_cache.cpp — Bump-Allocated Executable JIT Code Cache Implementation
// =============================================================================

#include "jit/code_cache.hpp"

#include <atomic>
#include <cstring>
#include <utility>

namespace prism {

Result<CodeCache> CodeCache::Create(size_t capacity_bytes) {
  auto mem_res = JitMemory::Create(capacity_bytes);
  if (!mem_res.IsOk()) {
    return mem_res.GetStatus();
  }
  return CodeCache(std::move(mem_res).Value(), capacity_bytes);
}

CodeCache::CodeCache(CodeCache&& other) noexcept
    : memory_(std::move(other.memory_)), capacity_(other.capacity_), used_(other.used_) {
  other.capacity_ = 0;
  other.used_ = 0;
}

CodeCache& CodeCache::operator=(CodeCache&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  memory_ = std::move(other.memory_);
  capacity_ = other.capacity_;
  used_ = other.used_;
  other.capacity_ = 0;
  other.used_ = 0;
  return *this;
}

uint8_t* CodeCache::Emit(const uint8_t* bytes, size_t len, size_t align) {
  if (memory_.ExecBase() == nullptr || memory_.WritableBase() == nullptr ||
      (bytes == nullptr && len > 0)) {
    return nullptr;
  }

  // Compute alignment padding without integer overflow against `capacity_`.
  const size_t effective_align = (align == 0) ? 1 : align;
  const size_t rem = used_ % effective_align;
  const size_t padding = (rem == 0) ? 0 : (effective_align - rem);

  if (padding > capacity_ - used_) {
    return nullptr;
  }
  const size_t aligned_start = used_ + padding;

  if (len > capacity_ - aligned_start) {
    return nullptr;
  }

  // Write via the writable view (`WritableBase()`) while returning and flushing
  // I-cache against the executable view (`ExecBase()`).
  uint8_t* const exec_dst = memory_.ExecBase() + aligned_start;
  uint8_t* const write_dst = memory_.WritableBase() + aligned_start;

  if (len > 0) {
    {
      JitMemory::WriteScope write_scope(memory_);
      std::memcpy(write_dst, bytes, len);
    }
    JitMemory::InvalidateIcache(exec_dst, len);
  }

  used_ = aligned_start + len;
  return exec_dst;
}

Status CodeCache::PatchBytes(void* exec_addr, const void* data, size_t len) {
  if (exec_addr == nullptr || data == nullptr || len == 0) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "CodeCache::PatchBytes: exec_addr, data, and len must be valid");
  }

  if (!ContainsActiveSpan(exec_addr, len)) {
    return Status::Error(ErrorCode::OUT_OF_RANGE,
                         "CodeCache::PatchBytes: span lies outside active emitted range");
  }

  uint8_t* const write_dst = memory_.ToWritable(exec_addr);
  if (write_dst == nullptr) {
    return Status::Error(ErrorCode::OUT_OF_RANGE,
                         "CodeCache::PatchBytes: exec_addr has no writable alias");
  }

  {
    JitMemory::WriteScope write_scope(memory_);
    std::memcpy(write_dst, data, len);
  }
  JitMemory::InvalidateIcache(exec_addr, len);
  return Status::Ok();
}

Status CodeCache::PatchU32Atomic(void* exec_addr, uint32_t value) {
  if (exec_addr == nullptr || (reinterpret_cast<uintptr_t>(exec_addr) % sizeof(uint32_t)) != 0U) {
    return Status::Error(
        ErrorCode::INVALID_ARGUMENT,
        "CodeCache::PatchU32Atomic: exec_addr must be non-null and 4-byte aligned");
  }

  if (!ContainsActiveSpan(exec_addr, sizeof(uint32_t))) {
    return Status::Error(ErrorCode::OUT_OF_RANGE,
                         "CodeCache::PatchU32Atomic: span lies outside active emitted range");
  }

  uint8_t* const write_dst = memory_.ToWritable(exec_addr);
  if (write_dst == nullptr || (reinterpret_cast<uintptr_t>(write_dst) % sizeof(uint32_t)) != 0U) {
    return Status::Error(ErrorCode::OUT_OF_RANGE,
                         "CodeCache::PatchU32Atomic: exec_addr has no aligned writable alias");
  }

  {
    JitMemory::WriteScope write_scope(memory_);
    auto* const slot = reinterpret_cast<uint32_t*>(write_dst);
    std::atomic_ref<uint32_t>(*slot).store(value, std::memory_order_release);
  }
  JitMemory::InvalidateIcache(exec_addr, sizeof(uint32_t));
  return Status::Ok();
}

Status CodeCache::ReadBytes(const void* exec_addr, void* out, size_t len) const {
  if (exec_addr == nullptr || out == nullptr || len == 0) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "CodeCache::ReadBytes: exec_addr, out, and len must be valid");
  }

  if (!ContainsActiveSpan(exec_addr, len)) {
    return Status::Error(ErrorCode::OUT_OF_RANGE,
                         "CodeCache::ReadBytes: span lies outside active emitted range");
  }

  std::memcpy(out, exec_addr, len);
  return Status::Ok();
}

bool CodeCache::Contains(const void* exec_addr) const noexcept {
  if (memory_.ExecBase() == nullptr || exec_addr == nullptr) {
    return false;
  }

  const uintptr_t p = reinterpret_cast<uintptr_t>(exec_addr);
  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(memory_.ExecBase());
  return p >= base_addr && (p - base_addr) < capacity_;
}

bool CodeCache::ContainsActiveSpan(const void* exec_addr, size_t len) const noexcept {
  if (memory_.ExecBase() == nullptr || exec_addr == nullptr || len == 0) {
    return false;
  }

  const uintptr_t p = reinterpret_cast<uintptr_t>(exec_addr);
  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(memory_.ExecBase());
  if (p < base_addr) {
    return false;
  }

  const size_t offset = static_cast<size_t>(p - base_addr);
  return offset <= used_ && len <= (used_ - offset);
}

}  // namespace prism
