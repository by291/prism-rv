// =============================================================================
// jit/tb_cache.cpp — Translation Block Cache, Direct Chaining, & JumpCache
// =============================================================================

#include "jit/tb_cache.hpp"

#include <cassert>
#include <cstring>

#include "core/stats.hpp"
#include "jit/jit_memory.hpp"

namespace prism {
namespace {

constexpr size_t kInitialVaddrSlots = 4096;

size_t VaddrHash(uint64_t vaddr, size_t mask) noexcept {
    return static_cast<size_t>(((vaddr * 0x9e3779b97f4a7c15ULL) >> 32) & mask);
}

bool IsActiveCodeU32(const CodeCache& cache, const void* addr) noexcept {
    if (!cache.Contains(addr) || cache.Base() == nullptr) {
        return false;
    }
    const uintptr_t p = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t base = reinterpret_cast<uintptr_t>(cache.Base());
    if ((p % sizeof(uint32_t)) != 0U) {
        return false;
    }
    const size_t offset = static_cast<size_t>(p - base);
    return offset <= cache.UsedBytes() && sizeof(uint32_t) <= (cache.UsedBytes() - offset);
}

}  // namespace

TbCache::TbCache(CodeCache& code_cache, JitBackend& backend, ExecStats* stats)
    : code_cache_(code_cache), backend_(backend), stats_(stats), vaddr_slots_(kInitialVaddrSlots) {
    ClearJumpCache();
}

CompiledTb* TbCache::LookupVaddr(uint64_t vaddr) const {
    const size_t mask = vaddr_slots_.size() - 1U;
    size_t idx = VaddrHash(vaddr, mask);
    while (true) {
        const VaddrSlot& slot = vaddr_slots_[idx];
        if (slot.gen != vaddr_gen_) {
            return nullptr;
        }
        if (slot.vaddr == vaddr) {
            return slot.tb;
        }
        idx = (idx + 1U) & mask;
    }
}

CompiledTb* TbCache::LookupPhys(const TbKey& key) const {
    const auto it = phys_map_.find(key);
    return (it != phys_map_.end()) ? it->second : nullptr;
}

void TbCache::RehashVaddrSlots(size_t new_capacity) {
    std::vector<VaddrSlot> next(new_capacity);
    const size_t mask = new_capacity - 1U;
    for (const VaddrSlot& old : vaddr_slots_) {
        if (old.gen != vaddr_gen_) {
            continue;
        }
        size_t idx = VaddrHash(old.vaddr, mask);
        while (next[idx].gen == vaddr_gen_) {
            idx = (idx + 1U) & mask;
        }
        next[idx] = old;
    }
    vaddr_slots_ = std::move(next);
}

void TbCache::InvalidateVaddrSlots() noexcept {
    vaddr_count_ = 0;
    ++vaddr_gen_;
    if (vaddr_gen_ == 0ULL) {
        for (VaddrSlot& slot : vaddr_slots_) {
            slot.gen = 0;
        }
        vaddr_gen_ = 1ULL;
    }
}

void TbCache::BindVaddr(uint64_t vaddr, CompiledTb& tb) {
    if (tb.entry == nullptr) {
        return;
    }
    if ((vaddr_count_ + 1U) * 2U >= vaddr_slots_.size()) {
        RehashVaddrSlots(vaddr_slots_.size() * 2U);
    }
    const size_t mask = vaddr_slots_.size() - 1U;
    size_t idx = VaddrHash(vaddr, mask);
    while (true) {
        VaddrSlot& slot = vaddr_slots_[idx];
        if (slot.gen != vaddr_gen_) {
            slot.vaddr = vaddr;
            slot.gen = vaddr_gen_;
            slot.tb = &tb;
            ++vaddr_count_;
            break;
        }
        if (slot.vaddr == vaddr) {
            slot.tb = &tb;
            break;
        }
        idx = (idx + 1U) & mask;
    }
    jump_cache_[JumpCacheIndex(vaddr)] = JumpCacheEntry{vaddr, tb.entry};
    jump_cache_dirty_ = true;
}

CompiledTb* TbCache::Insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb) {
    if (tb.entry == nullptr) {
        return nullptr;
    }

    CompiledTb* stored = nullptr;
    const auto existing = phys_map_.find(key);
    if (existing != phys_map_.end() && existing->second != nullptr &&
        existing->second->entry == tb.entry) {
        stored = existing->second;
    } else {
        tbs_.push_back(tb);
        stored = &tbs_.back();
        phys_map_[key] = stored;
        if ((tb.start_pc & kPageMask) == (kPageSize - 2ULL)) {
            straddle_phys_keys_.push_back(key);
        }
    }

    BindVaddr(vaddr, *stored);
    return stored;
}

Status TbCache::Chain(CompiledTb& from_tb, uint8_t slot, const CompiledTb& to_tb) {
    if (slot >= 2U) {
        return Status::Error(ErrorCode::OUT_OF_RANGE, "TbCache::Chain: exit slot must be 0 or 1");
    }

    void* const patch_addr = from_tb.exit_patch_addrs[slot];
    if (patch_addr == nullptr || to_tb.entry == nullptr) {
        return Status::Ok();
    }

    const auto existing = active_patches_.find(patch_addr);
    if (existing != active_patches_.end() && existing->second.target_entry == to_tb.entry) {
        return Status::Ok();
    }

    // Capture the original unpatched `B direct_stub` word before overwriting so
    // `flush_vaddr_cache()` can restore cross-page exits without a full reset.
    uint32_t orig_insn = 0;
    bool have_orig = false;
    if (existing != active_patches_.end()) {
        orig_insn = existing->second.orig_insn;
        have_orig = true;
    } else if (IsActiveCodeU32(code_cache_, patch_addr)) {
        std::memcpy(&orig_insn, patch_addr, sizeof(orig_insn));
        have_orig = true;
    }

    const Status patch_status = backend_.PatchDirectJump(code_cache_, patch_addr, to_tb.entry);
    if (!patch_status.IsOk()) {
        return patch_status;
    }

    // Any cross-page target (or page-straddling 0x...FFE start PC on either side)
    // depends on the active Sv39 virtual-to-physical translation and must be
    // unchained on `satp` / `sfence.vma` flushes.
    const bool cross_page = ((from_tb.start_pc & ~kPageMask) != (to_tb.start_pc & ~kPageMask)) ||
                            ((from_tb.start_pc & kPageMask) == (kPageSize - 2ULL)) ||
                            ((to_tb.start_pc & kPageMask) == (kPageSize - 2ULL));
    if (have_orig) {
        if (existing != active_patches_.end()) {
            const bool was_cross_page = existing->second.cross_page;
            existing->second.target_entry = to_tb.entry;
            existing->second.cross_page = was_cross_page || cross_page;
            if (!was_cross_page && cross_page) {
                cross_page_addrs_.push_back(patch_addr);
            }
        } else {
            active_patches_.emplace(patch_addr, PatchedEdge{orig_insn, to_tb.entry, cross_page});
            if (cross_page) {
                cross_page_addrs_.push_back(patch_addr);
            }
        }
    }

    ++chain_count_;
    if (stats_ != nullptr) {
        ++stats_->direct_chain_hits;
    }
    return Status::Ok();
}

void TbCache::FlushVaddrCache() {
    InvalidateVaddrSlots();
    ClearJumpCache();

    // Page-straddling TBs starting at `0x...FFE` fetch their upper 16 bits from
    // the next virtual page (`P + 1`), so `phys_pc` of byte 0 alone cannot validate
    // them across Sv39 `satp` / `sfence.vma` switches.
    if (!straddle_phys_keys_.empty()) {
        for (const TbKey& key : straddle_phys_keys_) {
            phys_map_.erase(key);
        }
        straddle_phys_keys_.clear();
    }

    if (!cross_page_addrs_.empty()) {
        // Coalesce `MAP_JIT` write-protection toggles across all restored patches.
        JitMemory::WriteScope write_scope;
        for (void* const patch_addr : cross_page_addrs_) {
            const auto it = active_patches_.find(patch_addr);
            if (it == active_patches_.end()) {
                continue;
            }
            if (IsActiveCodeU32(code_cache_, patch_addr)) {
                const Status unchain_st = code_cache_.PatchU32(patch_addr, it->second.orig_insn);
                assert(unchain_st.IsOk());
                (void)unchain_st;
            }
            active_patches_.erase(it);
        }
        cross_page_addrs_.clear();
    }

    ++vaddr_flush_count_;
}

void TbCache::FlushAll() {
    code_cache_.Reset();
    phys_map_.clear();
    straddle_phys_keys_.clear();
    InvalidateVaddrSlots();
    tbs_.clear();
    active_patches_.clear();
    cross_page_addrs_.clear();
    ClearJumpCache();

    ++flush_count_;
    if (stats_ != nullptr) {
        ++stats_->code_cache_flushes;
    }
}

void TbCache::ClearJumpCache() noexcept {
    if (!jump_cache_dirty_) {
        return;
    }
    jump_cache_.fill(JumpCacheEntry{kInvalidJumpVaddr, nullptr});
    jump_cache_dirty_ = false;
}

}  // namespace prism
