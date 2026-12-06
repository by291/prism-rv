// =============================================================================
// jit/code_cache.cpp — Bump-Allocated Executable JIT Code Cache Implementation
// =============================================================================

#include "jit/code_cache.hpp"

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
    if (memory_.Base() == nullptr || (bytes == nullptr && len > 0)) {
        return nullptr;
    }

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

    uint8_t* const dst = memory_.Base() + aligned_start;
    if (len > 0) {
        {
            JitMemory::WriteScope write_scope;
            std::memcpy(dst, bytes, len);
        }
        JitMemory::InvalidateIcache(dst, len);
    }

    used_ = aligned_start + len;
    return dst;
}

Status CodeCache::PatchU32(void* target_addr, uint32_t insn) {
    if (target_addr == nullptr) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "CodeCache::PatchU32: target_addr must not be null");
    }

    const uintptr_t addr = reinterpret_cast<uintptr_t>(target_addr);
    if (addr % sizeof(uint32_t) != 0) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "CodeCache::PatchU32: target_addr must be 4-byte aligned");
    }

    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(memory_.Base());
    if (memory_.Base() == nullptr || addr < base_addr) {
        return Status::Error(ErrorCode::OUT_OF_RANGE,
                             "CodeCache::PatchU32: target_addr lies outside CodeCache");
    }

    const size_t offset = static_cast<size_t>(addr - base_addr);
    if (offset > used_ || sizeof(uint32_t) > used_ - offset) {
        return Status::Error(ErrorCode::OUT_OF_RANGE,
                             "CodeCache::PatchU32: target_addr lies outside active emitted range");
    }

    {
        JitMemory::WriteScope write_scope;
        std::memcpy(target_addr, &insn, sizeof(insn));
    }
    JitMemory::InvalidateIcache(target_addr, sizeof(insn));
    return Status::Ok();
}

bool CodeCache::Contains(const void* addr) const noexcept {
    if (memory_.Base() == nullptr || addr == nullptr) {
        return false;
    }
    const uintptr_t p = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(memory_.Base());
    return p >= base_addr && (p - base_addr) < capacity_;
}

}  // namespace prism
