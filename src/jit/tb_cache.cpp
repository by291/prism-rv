// =============================================================================
// jit/tb_cache.cpp — Translation Block Cache, Direct Chaining, & JumpCache
// =============================================================================

#include "jit/tb_cache.hpp"

#include <cstring>
#include <stdexcept>

#include "core/stats.hpp"
#include "jit/jit_memory.hpp"

namespace prism {
namespace {

bool is_active_code_u32(const CodeCache& cache, const void* addr) noexcept {
  if (!cache.contains(addr) || cache.base() == nullptr) {
    return false;
  }
  const uintptr_t p = reinterpret_cast<uintptr_t>(addr);
  const uintptr_t base = reinterpret_cast<uintptr_t>(cache.base());
  if ((p % sizeof(uint32_t)) != 0U) {
    return false;
  }
  const size_t offset = static_cast<size_t>(p - base);
  return offset <= cache.used_bytes() && sizeof(uint32_t) <= (cache.used_bytes() - offset);
}

}  // namespace

TbCache::TbCache(CodeCache& code_cache, JitBackend& backend, ExecStats* stats)
    : code_cache_(code_cache), backend_(backend), stats_(stats) {
  clear_jump_cache();
}

CompiledTb* TbCache::lookup_vaddr(uint64_t vaddr) const {
  const auto it = vaddr_map_.find(vaddr);
  return (it != vaddr_map_.end()) ? it->second : nullptr;
}

CompiledTb* TbCache::lookup_phys(const TbKey& key) const {
  const auto it = phys_map_.find(key);
  return (it != phys_map_.end()) ? it->second : nullptr;
}

void TbCache::bind_vaddr(uint64_t vaddr, CompiledTb& tb) {
  if (tb.entry == nullptr) {
    return;
  }
  vaddr_map_[vaddr] = &tb;
  jump_cache_[jump_cache_index(vaddr)] = JumpCacheEntry{vaddr, tb.entry};
}

CompiledTb* TbCache::insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb) {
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
  }

  bind_vaddr(vaddr, *stored);
  return stored;
}

void TbCache::chain(CompiledTb& from_tb, uint8_t slot, const CompiledTb& to_tb) {
  if (slot >= 2U) {
    throw std::out_of_range("TbCache::chain: exit slot must be 0 or 1");
  }

  void* const patch_addr = from_tb.exit_patch_addrs[slot];
  if (patch_addr == nullptr || to_tb.entry == nullptr) {
    return;
  }

  const auto existing = active_patches_.find(patch_addr);
  if (existing != active_patches_.end() && existing->second.target_entry == to_tb.entry) {
    return;
  }

  // Capture the original unpatched `B direct_stub` word before overwriting so
  // `flush_vaddr_cache()` can restore cross-page exits without a full reset.
  uint32_t orig_insn = 0;
  bool have_orig = false;
  if (existing != active_patches_.end()) {
    orig_insn = existing->second.orig_insn;
    have_orig = true;
  } else if (is_active_code_u32(code_cache_, patch_addr)) {
    std::memcpy(&orig_insn, patch_addr, sizeof(orig_insn));
    have_orig = true;
  }

  backend_.patch_direct_jump(code_cache_, patch_addr, to_tb.entry);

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
}

void TbCache::flush_vaddr_cache() {
  vaddr_map_.clear();
  clear_jump_cache();

  // Page-straddling TBs starting at `0x...FFE` fetch their upper 16 bits from
  // the next virtual page (`P + 1`), so `phys_pc` of byte 0 alone cannot validate
  // them across Sv39 `satp` / `sfence.vma` switches.
  for (auto it = phys_map_.begin(); it != phys_map_.end();) {
    if (it->second != nullptr && (it->second->start_pc & kPageMask) == (kPageSize - 2ULL)) {
      it = phys_map_.erase(it);
    } else {
      ++it;
    }
  }

  if (!cross_page_addrs_.empty()) {
    // Coalesce `MAP_JIT` write-protection toggles across all restored patches.
    JitMemory::WriteScope write_scope;
    for (void* const patch_addr : cross_page_addrs_) {
      const auto it = active_patches_.find(patch_addr);
      if (it == active_patches_.end()) {
        continue;
      }
      if (is_active_code_u32(code_cache_, patch_addr)) {
        code_cache_.patch_u32(patch_addr, it->second.orig_insn);
      }
      active_patches_.erase(it);
    }
    cross_page_addrs_.clear();
  }

  ++vaddr_flush_count_;
}

void TbCache::flush_all() {
  code_cache_.reset();
  phys_map_.clear();
  vaddr_map_.clear();
  tbs_.clear();
  active_patches_.clear();
  cross_page_addrs_.clear();
  clear_jump_cache();

  ++flush_count_;
  if (stats_ != nullptr) {
    ++stats_->code_cache_flushes;
  }
}

void TbCache::clear_jump_cache() noexcept {
  jump_cache_.fill(JumpCacheEntry{kInvalidJumpVaddr, nullptr});
}

}  // namespace prism
