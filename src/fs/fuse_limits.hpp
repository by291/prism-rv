#pragma once

// =============================================================================
// fs/fuse_limits.hpp — Resource Caps for Sandboxed FUSE v7.31 Server
// =============================================================================
//
// Shared configuration struct bounding guest-controlled inode, directory fd,
// open handle, and directory snapshot memory allocations across
// `SandboxInodeTable`, `FuseHandleTable`, and `FuseServer`.
// =============================================================================

#include <cstddef>

namespace prism {

// Configurable resource caps protecting the host against guest FUSE inode,
// descriptor, and directory-snapshot exhaustion.
struct FuseServerLimits {
  size_t max_open_handles = 1024U;
  size_t max_open_dir_inodes = 1024U;
  size_t max_live_inodes = 65536U;
  size_t max_total_dir_snapshot_bytes = 16U * 1024U * 1024U;
};

}  // namespace prism
