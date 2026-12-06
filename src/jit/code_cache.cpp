// =============================================================================
// jit/code_cache.cpp — Bump-Allocated Executable JIT Code Cache Implementation
// =============================================================================

#include "jit/code_cache.hpp"

#include <cstring>
#include <stdexcept>

namespace prism {

CodeCache::CodeCache(size_t capacity_bytes) : memory_(capacity_bytes), capacity_(capacity_bytes) {}

uint8_t* CodeCache::emit(const uint8_t* bytes, size_t len, size_t align) {
    if (memory_.base() == nullptr || (bytes == nullptr && len > 0)) {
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

    uint8_t* const dst = memory_.base() + aligned_start;
    if (len > 0) {
        {
            JitMemory::WriteScope write_scope;
            std::memcpy(dst, bytes, len);
        }
        JitMemory::invalidate_icache(dst, len);
    }

    used_ = aligned_start + len;
    return dst;
}

void CodeCache::patch_u32(void* target_addr, uint32_t insn) {
    if (target_addr == nullptr) {
        throw std::invalid_argument("CodeCache::patch_u32: target_addr must not be null");
    }

    const uintptr_t addr = reinterpret_cast<uintptr_t>(target_addr);
    if (addr % sizeof(uint32_t) != 0) {
        throw std::invalid_argument("CodeCache::patch_u32: target_addr must be 4-byte aligned");
    }

    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(memory_.base());
    if (memory_.base() == nullptr || addr < base_addr) {
        throw std::out_of_range("CodeCache::patch_u32: target_addr lies outside CodeCache");
    }

    const size_t offset = static_cast<size_t>(addr - base_addr);
    if (offset > used_ || sizeof(uint32_t) > used_ - offset) {
        throw std::out_of_range(
            "CodeCache::patch_u32: target_addr lies outside active emitted range");
    }

    {
        JitMemory::WriteScope write_scope;
        std::memcpy(target_addr, &insn, sizeof(insn));
    }
    JitMemory::invalidate_icache(target_addr, sizeof(insn));
}

bool CodeCache::contains(const void* addr) const noexcept {
    if (memory_.base() == nullptr || addr == nullptr) {
        return false;
    }
    const uintptr_t p = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(memory_.base());
    return p >= base_addr && (p - base_addr) < capacity_;
}

}  // namespace prism
