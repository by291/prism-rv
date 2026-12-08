#pragma once

// =============================================================================
// core/watchpoint.hpp — Shared Host GDB Hardware Watchpoint POD & Matching
// =============================================================================
//
// Defines the lightweight, dependency-free `Watchpoint` and `WatchpointHit`
// types shared across `core/runtime_helpers`, `mmu/mmu`, `debug/gdb_*`, and
// `machine/*` without introducing circular header dependencies:
//   - Supports GDB RSP write (`Z2`), read (`Z3`), and access (`Z4`) watchpoints
//     over arbitrary virtual byte ranges `[addr, addr + len)`.
//   - Provides overflow-safe 64-bit page-overlap (`WatchpointsCoverPage`) for
//     zero-overhead `SoftTlb` gating and exact byte-range overlap
//     (`MatchWatchpoint`) for pre-access slow-path interception.
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>

#include "core/types.hpp"

namespace prism {

// Host GDB watchpoint classification matching GDB RSP `Z2`/`Z3`/`Z4` types.
enum class WatchpointType : uint8_t {
  WRITE = 2,   // `Z2` write watchpoint (`T05watch:<hex>;thread:<tid>;`)
  READ = 3,    // `Z3` read watchpoint (`T05rwatch:<hex>;thread:<tid>;`)
  ACCESS = 4,  // `Z4` read/write access watchpoint (`T05awatch:<hex>;thread:<tid>;`)
};

// A single host-managed virtual address watchpoint `[addr, addr + len)`.
struct Watchpoint {
  Addr addr = 0;
  uint64_t len = 1;
  WatchpointType type = WatchpointType::WRITE;

  bool operator==(const Watchpoint&) const = default;
};

// Exact watchpoint match reported from a slow-path memory helper to the
// execution loop before the watched access commits.
struct WatchpointHit {
  WatchpointType type = WatchpointType::WRITE;
  Addr addr = 0;
};

namespace detail {

// Computes the inclusive 64-bit end address of `[start, start + len)`,
// saturating at `UINT64_MAX` so ranges near the top of the 64-bit address
// space never wrap around.
[[nodiscard]] inline constexpr Addr InclusiveRangeEnd(Addr start, uint64_t len) noexcept {
  if (len <= 1ULL) {
    return start;
  }
  const uint64_t span = len - 1ULL;
  return (start <= std::numeric_limits<Addr>::max() - span) ? (start + span)
                                                            : std::numeric_limits<Addr>::max();
}

}  // namespace detail

// Returns `true` if any watchpoint in `wps` watches `is_write` (store/cbo.zero)
// or `!is_write` (load) accesses and overlaps the 4 KiB virtual page
// `[page_vaddr, page_vaddr | 0xFFF]`. Used by `Mmu` to skip `SoftTlb` tag
// installation strictly on watched pages while leaving all other pages on the
// native JIT fast path.
[[nodiscard]] inline bool WatchpointsCoverPage(std::span<const Watchpoint> wps, Addr page_vaddr,
                                               bool is_write) noexcept {
  if (wps.empty()) {
    return false;
  }

  const Addr page_base = page_vaddr & ~kPageMask;
  const Addr page_end = page_base | kPageMask;

  for (const Watchpoint& wp : wps) {
    if (wp.len == 0ULL) {
      continue;
    }

    const bool type_matches =
        is_write ? (wp.type == WatchpointType::WRITE || wp.type == WatchpointType::ACCESS)
                 : (wp.type == WatchpointType::READ || wp.type == WatchpointType::ACCESS);
    if (!type_matches) {
      continue;
    }

    const Addr wp_end = detail::InclusiveRangeEnd(wp.addr, wp.len);
    if (wp.addr <= page_end && wp_end >= page_base) {
      return true;
    }
  }

  return false;
}

// Checks whether a memory access `[vaddr, vaddr + access_len)` performing read
// and/or write operations overlaps any active watchpoint in `wps`. On match,
// writes the matching watchpoint type and first overlapped byte address
// (`max(vaddr, wp.addr)`) to `out` and returns `true`.
[[nodiscard]] inline bool MatchWatchpoint(std::span<const Watchpoint> wps, Addr vaddr,
                                          uint64_t access_len, bool is_read, bool is_write,
                                          WatchpointHit& out) noexcept {
  if (wps.empty() || access_len == 0ULL || (!is_read && !is_write)) {
    return false;
  }

  const Addr access_end = detail::InclusiveRangeEnd(vaddr, access_len);

  for (const Watchpoint& wp : wps) {
    if (wp.len == 0ULL) {
      continue;
    }

    bool type_matches = false;
    switch (wp.type) {
      case WatchpointType::WRITE:
        type_matches = is_write;
        break;
      case WatchpointType::READ:
        type_matches = is_read;
        break;
      case WatchpointType::ACCESS:
        type_matches = is_read || is_write;
        break;
    }
    if (!type_matches) {
      continue;
    }

    const Addr wp_end = detail::InclusiveRangeEnd(wp.addr, wp.len);
    if (vaddr <= wp_end && access_end >= wp.addr) {
      out.type = wp.type;
      out.addr = std::max(vaddr, wp.addr);
      return true;
    }
  }

  return false;
}

}  // namespace prism
