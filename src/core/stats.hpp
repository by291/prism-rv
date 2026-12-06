#pragma once

// =============================================================================
// core/stats.hpp — Execution, SoftTLB, and JIT Block-Chaining Counters
// =============================================================================
//
// Lightweight runtime counters exposed via `--stats` and used to benchmark
// `prism-rv` against `qemu-system-riscv64` and validate SoftTLB hit rate and
// direct/indirect block-chaining effectiveness.
// =============================================================================

#include <cstdint>

namespace prism {

// Runtime execution counters reported via `--stats` and used to verify
// SoftTLB hit rate and direct/indirect block-chaining behavior.
struct ExecStats {
    uint64_t guest_insns = 0;
    uint64_t tbs_compiled = 0;
    uint64_t tlb_hits = 0;
    uint64_t tlb_misses = 0;
    uint64_t direct_chain_hits = 0;
    uint64_t indirect_cache_hits = 0;
    uint64_t code_cache_flushes = 0;

    double tlb_hit_rate() const noexcept {
        const uint64_t total = tlb_hits + tlb_misses;
        if (total == 0) {
            return 0.0;
        }

        return static_cast<double>(tlb_hits) / static_cast<double>(total);
    }

    void reset() noexcept { *this = ExecStats{}; }
};

}  // namespace prism
