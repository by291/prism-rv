// =============================================================================
// jit/tb_cache.cpp — Translation Block Cache, Direct Chaining, & JumpCache
// =============================================================================

#include "jit/tb_cache.hpp"

#include <algorithm>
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

CompiledTb* TbCache::Insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb,
                            uint64_t phys_page1) {
    if (tb.entry == nullptr) {
        return nullptr;
    }

    CompiledTb* stored = nullptr;
    const auto existing = phys_map_.find(key);
    if (existing != phys_map_.end() && existing->second != nullptr &&
        existing->second->entry == tb.entry) {
        stored = existing->second;
    } else {
        // Compute the 4 KiB physical page(s) covered by this TB so
        // `InvalidatePhysPage` can evict it precisely without a full flush.
        CompiledTb copy = tb;
        copy.phys_page0 = key.phys_pc & ~kPageMask;
        copy.phys_page1 =
            (phys_page1 != kInvalidPhysPage && (phys_page1 & ~kPageMask) != copy.phys_page0)
                ? (phys_page1 & ~kPageMask)
                : kInvalidPhysPage;
        copy.invalidated = false;

        tbs_.push_back(copy);
        stored = &tbs_.back();
        tb_keys_[stored] = key;
        phys_map_[key] = stored;

        page_tbs_[stored->phys_page0].push_back(stored);
        if (stored->phys_page1 != kInvalidPhysPage) {
            page_tbs_[stored->phys_page1].push_back(stored);
        }

        if ((tb.start_pc & kPageMask) == (kPageSize - 2ULL)) {
            straddle_phys_keys_.push_back(key);
        }
    }

    BindVaddr(vaddr, *stored);
    return stored;
}

void TbCache::DetachIncomingPatch(void* target_entry, void* patch_addr) {
    const auto it = incoming_patches_.find(target_entry);
    if (it == incoming_patches_.end()) {
        return;
    }

    auto& list = it->second;
    list.erase(std::remove(list.begin(), list.end(), patch_addr), list.end());
    if (list.empty()) {
        incoming_patches_.erase(it);
    }
}

void TbCache::DetachTbFromPage(uint64_t page_base, const CompiledTb* tb) {
    const auto it = page_tbs_.find(page_base);
    if (it == page_tbs_.end()) {
        return;
    }

    auto& list = it->second;
    list.erase(std::remove(list.begin(), list.end(), tb), list.end());
    if (list.empty()) {
        page_tbs_.erase(it);
    }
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
            void* const old_target = existing->second.target_entry;
            const bool was_cross_page = existing->second.cross_page;
            DetachIncomingPatch(old_target, patch_addr);

            existing->second.target_entry = to_tb.entry;
            existing->second.cross_page = was_cross_page || cross_page;
            incoming_patches_[to_tb.entry].push_back(patch_addr);
            if (!was_cross_page && cross_page) {
                cross_page_addrs_.push_back(patch_addr);
            }
        } else {
            active_patches_.emplace(patch_addr, PatchedEdge{orig_insn, to_tb.entry, cross_page});
            incoming_patches_[to_tb.entry].push_back(patch_addr);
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
            const auto pit = phys_map_.find(key);
            if (pit != phys_map_.end() && pit->second != nullptr) {
                CompiledTb* const tb = pit->second;
                tb->invalidated = true;
                DetachTbFromPage(tb->phys_page0, tb);
                if (tb->phys_page1 != kInvalidPhysPage) {
                    DetachTbFromPage(tb->phys_page1, tb);
                }
                tb_keys_.erase(tb);
                phys_map_.erase(pit);
            }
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
            DetachIncomingPatch(it->second.target_entry, patch_addr);
            active_patches_.erase(it);
        }
        cross_page_addrs_.clear();
    }

    ++vaddr_flush_count_;
}

size_t TbCache::InvalidatePhysPage(uint64_t paddr) {
    const uint64_t page = paddr & ~kPageMask;
    const auto page_it = page_tbs_.find(page);
    if (page_it == page_tbs_.end()) {
        return 0U;
    }

    // Move out the victim list before mutating `page_tbs_` so sibling-page
    // detaches for straddling TBs never invalidate our iterator.
    std::vector<CompiledTb*> victims = std::move(page_it->second);
    page_tbs_.erase(page_it);

    size_t invalidated_count = 0;

    {
        // Coalesce `MAP_JIT` write-protection toggles across all restored edges.
        JitMemory::WriteScope write_scope;

        for (CompiledTb* const tb : victims) {
            if (tb == nullptr || tb->invalidated) {
                continue;
            }

            tb->invalidated = true;
            ++invalidated_count;

            // Remove from physical lookup map and straddle tracking.
            if (const auto kit = tb_keys_.find(tb); kit != tb_keys_.end()) {
                const TbKey key = kit->second;
                if (const auto pit = phys_map_.find(key);
                    pit != phys_map_.end() && pit->second == tb) {
                    phys_map_.erase(pit);
                }
                if ((tb->start_pc & kPageMask) == (kPageSize - 2ULL)) {
                    straddle_phys_keys_.erase(
                        std::remove(straddle_phys_keys_.begin(), straddle_phys_keys_.end(), key),
                        straddle_phys_keys_.end());
                }
                tb_keys_.erase(kit);
            }

            // If this was a `0x...FFE` straddling TB, detach it from its sibling page.
            if (tb->phys_page0 != page && tb->phys_page0 != kInvalidPhysPage) {
                DetachTbFromPage(tb->phys_page0, tb);
            }
            if (tb->phys_page1 != page && tb->phys_page1 != kInvalidPhysPage) {
                DetachTbFromPage(tb->phys_page1, tb);
            }

            // Unchain every incoming direct branch targeting `tb->entry` so live
            // TBs on other pages fall back to their exit stub instead of jumping
            // into stale machine code.
            if (const auto inc_it = incoming_patches_.find(tb->entry);
                inc_it != incoming_patches_.end()) {
                std::vector<void*> incoming = std::move(inc_it->second);
                incoming_patches_.erase(inc_it);

                for (void* const patch_addr : incoming) {
                    const auto act_it = active_patches_.find(patch_addr);
                    if (act_it == active_patches_.end()) {
                        continue;
                    }
                    if (IsActiveCodeU32(code_cache_, patch_addr)) {
                        const Status st =
                            code_cache_.PatchU32(patch_addr, act_it->second.orig_insn);
                        assert(st.IsOk());
                        (void)st;
                    }
                    active_patches_.erase(act_it);
                }
            }

            // Restore and detach `tb`'s own outgoing patches so every invalidated
            // TB's exit slot returns to its unchained stub uniformly regardless
            // of victim iteration order, and target reverse lists stay clean.
            for (uint8_t slot = 0; slot < 2U; ++slot) {
                void* const out_patch = tb->exit_patch_addrs[slot];
                if (out_patch == nullptr) {
                    continue;
                }
                if (const auto act_it = active_patches_.find(out_patch);
                    act_it != active_patches_.end()) {
                    if (IsActiveCodeU32(code_cache_, out_patch)) {
                        const Status st = code_cache_.PatchU32(out_patch, act_it->second.orig_insn);
                        assert(st.IsOk());
                        (void)st;
                    }
                    DetachIncomingPatch(act_it->second.target_entry, out_patch);
                    active_patches_.erase(act_it);
                }
            }
        }
    }

    // Periodically prune dead entries from `cross_page_addrs_` so SMC-heavy
    // workloads without `sfence.vma` do not accumulate stale patch pointers.
    if (cross_page_addrs_.size() > active_patches_.size() * 2U + 64U) {
        cross_page_addrs_.erase(
            std::remove_if(
                cross_page_addrs_.begin(), cross_page_addrs_.end(),
                [this](void* addr) { return active_patches_.find(addr) == active_patches_.end(); }),
            cross_page_addrs_.end());
    }

    if (invalidated_count > 0U) {
        // O(1) generation bump for `vaddr_slots_` + 32 KiB `JumpCache` wipe
        // ensures no stale VA alias or indirect jump can reach an evicted TB.
        InvalidateVaddrSlots();
        ClearJumpCache();

        ++page_invalidation_count_;
        if (stats_ != nullptr) {
            ++stats_->page_invalidations;
        }
    }

    return invalidated_count;
}

void TbCache::FlushAll() {
    code_cache_.Reset();
    phys_map_.clear();
    tb_keys_.clear();
    page_tbs_.clear();
    straddle_phys_keys_.clear();
    InvalidateVaddrSlots();
    tbs_.clear();
    active_patches_.clear();
    incoming_patches_.clear();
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
