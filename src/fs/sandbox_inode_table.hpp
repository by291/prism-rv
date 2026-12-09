#pragma once

// =============================================================================
// fs/sandbox_inode_table.hpp — O(1) Sandboxed FUSE Inode & Anchor Table
// =============================================================================
//
// Manages the sandboxed mapping between guest FUSE `nodeid`s, host `(dev, ino)`
// identities, open directory descriptors (`dir_fd`), and non-directory
// `(parent_id, name)` anchors.
//
// CONFINEMENT & COMPLEXITY INVARIANTS:
//   1. `kRootNodeId` (`1`) permanently binds `root_fd_` across `Reset()` calls
//      and is closed only when `SandboxInodeTable` is destroyed.
//   2. Every child directory opens its `dir_fd` strictly via
//      `openat(parent.dir_fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`.
//   3. Non-directory links are indexed in `child_to_nodeid_` with transparent
//      `ParentChildKeyView` hashing so `DetachChildLink` and `MoveChildLink` run
//      in O(1) with zero heap allocation on lookup.
//   4. Because `ankerl::unordered_dense::map` invalidates element pointers on
//      `emplace`/`erase`, internal mutations always copy scalar fields (such as
//      `parent_dir_fd` or `nodeid`) before mutating `inodes_`.
//   5. Not internally synchronized: callers (e.g. `FuseServer`) must hold
//      `inode_mu_` for all mutating or concurrent operations (`RootFd()` is
//      immutable for the lifetime of the table).
// =============================================================================

#include <ankerl/unordered_dense.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "fs/fuse_limits.hpp"
#include "fs/fuse_protocol.hpp"

namespace prism {

// Host filesystem identity `(st_dev, st_ino)` used to deduplicate hard links
// and detect stale host inode-number recycling.
struct HostInoKey {
  dev_t dev = 0;
  ino_t ino = 0;

  bool operator==(const HostInoKey&) const noexcept = default;
};

// Full-avalanche hash functor for `HostInoKey` (`ankerl::unordered_dense::map`).
struct HostInoKeyHash {
  using is_avalanching = void;

  size_t operator()(const HostInoKey& key) const noexcept {
    uint64_t h = static_cast<uint64_t>(key.dev) * 0x9E3779B97F4A7C15ULL;
    h ^= static_cast<uint64_t>(key.ino) + 0x9E3779B97F4A7C15ULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return static_cast<size_t>(h);
  }
};

// Directory entry anchor `(parent_id, name)` pointing to a non-directory inode.
struct ParentLink {
  uint64_t parent_id = 0ULL;
  std::string name;

  bool operator==(const ParentLink&) const noexcept = default;
};

// Owned secondary-index key for O(1) `(parent_id, name) -> nodeid` resolution.
struct ParentChildKey {
  uint64_t parent_id = 0ULL;
  std::string name;

  bool operator==(const ParentChildKey&) const noexcept = default;
};

// Zero-allocation lookup view compatible with `ParentChildKey` via transparent
// `ParentChildKeyHash` and `ParentChildKeyEqual`.
struct ParentChildKeyView {
  uint64_t parent_id = 0ULL;
  std::string_view name;
};

struct ParentChildKeyHash {
  using is_transparent = void;
  using is_avalanching = void;

  static uint64_t HashParts(uint64_t parent_id, std::string_view name) noexcept {
    uint64_t h = parent_id * 0x9E3779B97F4A7C15ULL;
    h ^= ankerl::unordered_dense::hash<std::string_view>{}(name);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
  }

  size_t operator()(const ParentChildKey& key) const noexcept {
    return static_cast<size_t>(HashParts(key.parent_id, key.name));
  }

  size_t operator()(const ParentChildKeyView& key) const noexcept {
    return static_cast<size_t>(HashParts(key.parent_id, key.name));
  }
};

struct ParentChildKeyEqual {
  using is_transparent = void;

  bool operator()(const ParentChildKey& a, const ParentChildKey& b) const noexcept {
    return a.parent_id == b.parent_id && a.name == b.name;
  }

  bool operator()(const ParentChildKey& a, const ParentChildKeyView& b) const noexcept {
    return a.parent_id == b.parent_id && a.name == b.name;
  }

  bool operator()(const ParentChildKeyView& a, const ParentChildKey& b) const noexcept {
    return a.parent_id == b.parent_id && a.name == b.name;
  }

  bool operator()(const ParentChildKeyView& a, const ParentChildKeyView& b) const noexcept {
    return a.parent_id == b.parent_id && a.name == b.name;
  }
};

// Live cached inode entry tracked by `SandboxInodeTable`.
struct InodeEntry {
  uint64_t nodeid = 0ULL;
  HostInoKey host_key{};
  bool is_dir = false;
  int dir_fd = -1;                // Owned fd (`>= 0`) iff `is_dir == true`.
  std::vector<ParentLink> links;  // Live `(parent_id, name)` anchors for non-dir nodes.
  uint64_t nlookup = 0ULL;
};

// Sandboxed FUSE inode table with O(1) `(parent_id, name)` child lookup.
class SandboxInodeTable {
 public:
  // Default kernel dentry / attribute cache TTL (1 second) advertised in
  // `FUSE_LOOKUP` / `FUSE_GETATTR` / `FUSE_SETATTR`.
  static constexpr uint64_t kDefaultCacheTtlSec = 1ULL;

  // Takes ownership of `root_fd` (which remains open across `Reset()` and is
  // closed when `SandboxInodeTable` is destroyed).
  SandboxInodeTable(int root_fd, HostInoKey root_key, FuseServerLimits limits);
  ~SandboxInodeTable();

  SandboxInodeTable(const SandboxInodeTable&) = delete;
  SandboxInodeTable& operator=(const SandboxInodeTable&) = delete;
  SandboxInodeTable(SandboxInodeTable&&) = delete;
  SandboxInodeTable& operator=(SandboxInodeTable&&) = delete;

  // Immutable root directory file descriptor (safe to read without locks).
  int RootFd() const noexcept { return root_fd_; }

  // Closes all non-root directory descriptors, clears all index maps, and
  // re-seeds `kRootNodeId` anchored to `root_fd_`.
  void Reset();

  // Validates that `name` is a single non-empty path component (`<= 255` bytes,
  // neither `.` nor `..`, and containing no `/` or NUL bytes).
  static bool IsValidSingleComponent(std::string_view name) noexcept;

  // Pre-checks `max_open_dir_inodes` (`-EMFILE`) and `max_live_inodes`
  // (`-ENOMEM`) before host filesystem creation syscalls.
  int32_t CheckNewInodeCapacity(bool is_dir) const noexcept;

  // Returns `true` iff `st`'s `(dev, ino)` maps to an existing live cached
  // inode of the same file/directory kind that can be reused without allocating
  // a new inode slot.
  bool IsReusableCachedInode(const struct stat& st) const noexcept;

  // Looks up a live inode by guest `nodeid` (`nullptr` if absent).
  InodeEntry* Find(uint64_t nodeid) noexcept;
  const InodeEntry* Find(uint64_t nodeid) const noexcept;

  // Looks up a live directory inode with a valid `dir_fd`, setting `out_err`
  // to `0`, `-ENOENT`, or `-ENOTDIR`.
  InodeEntry* FindDir(uint64_t nodeid, int32_t& out_err) noexcept;

  // Resolves the first live `(parent_dir_fd, name)` anchor for a non-directory
  // inode. Returns `false` if all known links have been unlinked/evicted.
  bool ResolveNonDirAnchor(const InodeEntry& inode, int& out_parent_fd,
                           std::string& out_name) const;

  // Resolves `(parent_id, name)` via `fstatat(..., AT_SYMLINK_NOFOLLOW)` inside
  // the sandbox, reusing a live matching inode or allocating a new entry (and
  // opening `dir_fd` with `O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC` for dirs).
  //
  // If `(parent_id, name)` was previously indexed to a different inode (external
  // host replacement or file-to-dir swap), detaches the stale link first so no
  // orphaned entry remains in `child_to_nodeid_` or the old inode's `links`.
  int32_t LookupOrInsertChild(uint64_t parent_id, std::string_view name,
                              fuse::FuseEntryOut& out_entry);

  // Detaches `(parent_id, name)` in O(1) via `child_to_nodeid_`, removing the
  // anchor from the target inode's `links` and dropping its `(dev, ino)` cache
  // mapping once its last link disappears.
  void DetachChildLink(uint64_t parent_id, std::string_view name);

  // Moves `(old_parent_id, old_name)` to `(new_parent_id, new_name)` in O(1).
  // Preserves both links untouched when source and destination identify the
  // same path or two hard links to the same inode (POSIX rename no-op).
  void MoveChildLink(uint64_t old_parent_id, std::string_view old_name, uint64_t new_parent_id,
                     std::string_view new_name);

  // Removes a directory's `(dev, ino)` mapping after `rmdir` or overwrite rename.
  void EraseDirHostMapping(HostInoKey key) noexcept;

  // Decrements `nlookup` on `nodeid` (no-op for `kRootNodeId`). Evicts the
  // inode when `nlookup` reaches zero, closing its `dir_fd` and removing all
  // remaining `child_to_nodeid_` and `host_ino_to_nodeid_` entries pointing to it.
  void DecrementLookup(uint64_t nodeid, uint64_t nlookup);

  // Inspection helpers for unit testing and server diagnostics.
  size_t LiveInodeCount() const noexcept { return inodes_.size(); }
  size_t ChildIndexSize() const noexcept { return child_to_nodeid_.size(); }
  size_t OpenDirInodeCount() const noexcept { return open_dir_inodes_; }

 private:
  void CloseAllChildDirs() noexcept;

  int root_fd_ = -1;
  HostInoKey root_key_{};
  FuseServerLimits limits_{};

  uint64_t next_nodeid_ = 2ULL;
  size_t open_dir_inodes_ = 0U;

  ankerl::unordered_dense::map<uint64_t, InodeEntry> inodes_;
  ankerl::unordered_dense::map<HostInoKey, uint64_t, HostInoKeyHash> host_ino_to_nodeid_;
  ankerl::unordered_dense::map<ParentChildKey, uint64_t, ParentChildKeyHash, ParentChildKeyEqual>
      child_to_nodeid_;
};

}  // namespace prism
