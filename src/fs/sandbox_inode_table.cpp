// =============================================================================
// fs/sandbox_inode_table.cpp — O(1) Sandboxed FUSE Inode & Anchor Table
// =============================================================================

#include "fs/sandbox_inode_table.hpp"

#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>

#include "fs/fuse_abi_translate.hpp"

namespace prism {

SandboxInodeTable::SandboxInodeTable(int root_fd, HostInoKey root_key, FuseServerLimits limits)
    : root_fd_(root_fd), root_key_(root_key), limits_(limits) {
  Reset();
}

SandboxInodeTable::~SandboxInodeTable() {
  CloseAllChildDirs();

  if (root_fd_ >= 0) {
    ::close(root_fd_);
    root_fd_ = -1;
  }
}

void SandboxInodeTable::CloseAllChildDirs() noexcept {
  for (auto& [nodeid, entry] : inodes_) {
    if (nodeid != fuse::kRootNodeId && entry.dir_fd >= 0) {
      ::close(entry.dir_fd);
      entry.dir_fd = -1;
    }
  }
}

void SandboxInodeTable::Reset() {
  CloseAllChildDirs();

  inodes_.clear();
  host_ino_to_nodeid_.clear();
  child_to_nodeid_.clear();
  open_dir_inodes_ = 0U;
  next_nodeid_ = 2ULL;

  // Re-seed `kRootNodeId` (`1`) anchored to the persistent `root_fd_`.
  InodeEntry root{};
  root.nodeid = fuse::kRootNodeId;
  root.host_key = root_key_;
  root.is_dir = true;
  root.dir_fd = root_fd_;
  root.nlookup = 1ULL;
  inodes_.emplace(fuse::kRootNodeId, std::move(root));
  host_ino_to_nodeid_.emplace(root_key_, fuse::kRootNodeId);
}

bool SandboxInodeTable::IsValidSingleComponent(std::string_view name) noexcept {
  if (name.empty() || name.size() > 255U || name == "." || name == "..") {
    return false;
  }

  for (const char ch : name) {
    if (ch == '/' || ch == '\0') {
      return false;
    }
  }

  return true;
}

int32_t SandboxInodeTable::CheckNewInodeCapacity(bool is_dir) const noexcept {
  if (is_dir && open_dir_inodes_ >= limits_.max_open_dir_inodes) {
    return -fuse::kLinuxEmfile;
  }

  if (inodes_.size() >= limits_.max_live_inodes) {
    return -fuse::kLinuxEnomem;
  }

  return 0;
}

bool SandboxInodeTable::IsReusableCachedInode(const struct stat& st) const noexcept {
  const HostInoKey host_key{st.st_dev, st.st_ino};
  const auto existing = host_ino_to_nodeid_.find(host_key);
  if (existing == host_ino_to_nodeid_.end()) {
    return false;
  }

  const auto inode_it = inodes_.find(existing->second);
  if (inode_it == inodes_.end()) {
    return false;
  }

  const InodeEntry& entry = inode_it->second;
  const bool is_dir = S_ISDIR(st.st_mode);
  const bool stale_recycled = (entry.is_dir != is_dir) || (!entry.is_dir && entry.links.empty());
  return !stale_recycled;
}

InodeEntry* SandboxInodeTable::Find(uint64_t nodeid) noexcept {
  const auto it = inodes_.find(nodeid);
  return (it != inodes_.end()) ? &it->second : nullptr;
}

const InodeEntry* SandboxInodeTable::Find(uint64_t nodeid) const noexcept {
  const auto it = inodes_.find(nodeid);
  return (it != inodes_.end()) ? &it->second : nullptr;
}

InodeEntry* SandboxInodeTable::FindDir(uint64_t nodeid, int32_t& out_err) noexcept {
  InodeEntry* const inode = Find(nodeid);
  if (inode == nullptr) {
    out_err = -fuse::kLinuxEnoent;
    return nullptr;
  }

  if (!inode->is_dir || inode->dir_fd < 0) {
    out_err = -fuse::kLinuxEnotdir;
    return nullptr;
  }

  out_err = 0;
  return inode;
}

bool SandboxInodeTable::ResolveNonDirAnchor(const InodeEntry& inode, int& out_parent_fd,
                                            std::string& out_name) const {
  for (const ParentLink& link : inode.links) {
    const auto it = inodes_.find(link.parent_id);
    if (it != inodes_.end() && it->second.is_dir && it->second.dir_fd >= 0) {
      out_parent_fd = it->second.dir_fd;
      out_name = link.name;
      return true;
    }
  }

  return false;
}

int32_t SandboxInodeTable::LookupOrInsertChild(uint64_t parent_id, std::string_view name,
                                               fuse::FuseEntryOut& out_entry) {
  if (!IsValidSingleComponent(name)) {
    return -fuse::kLinuxEinval;
  }

  int32_t parent_err = 0;
  const InodeEntry* const parent = FindDir(parent_id, parent_err);
  if (parent == nullptr) {
    return parent_err;
  }

  // Copy `parent->dir_fd` before any mutation to `inodes_` because
  // `ankerl::unordered_dense::map` invalidates element pointers on emplace/erase.
  const int parent_dir_fd = parent->dir_fd;
  const std::string name_str(name);

  struct stat st{};
  if (::fstatat(parent_dir_fd, name_str.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
    return fuse::HostErrnoToLinux(errno);
  }

  const HostInoKey host_key{st.st_dev, st.st_ino};
  const bool is_dir = S_ISDIR(st.st_mode);

  uint64_t nodeid = 0ULL;
  bool reused = false;

  if (auto existing = host_ino_to_nodeid_.find(host_key); existing != host_ino_to_nodeid_.end()) {
    const uint64_t existing_nodeid = existing->second;
    const auto inode_it = inodes_.find(existing_nodeid);
    if (inode_it == inodes_.end()) {
      host_ino_to_nodeid_.erase(existing);
    } else {
      const InodeEntry& entry = inode_it->second;
      // Guard against host OS inode-number recycling (common on Linux `tmpfs` /
      // `ext4` after an unlinked file's last fd closes before FUSE `FORGET`).
      const bool stale_recycled =
          (entry.is_dir != is_dir) || (!entry.is_dir && entry.links.empty());
      if (stale_recycled) {
        host_ino_to_nodeid_.erase(existing);
      } else {
        nodeid = existing_nodeid;
        reused = true;
      }
    }
  }

  if (!reused) {
    if (const int32_t cap_err = CheckNewInodeCapacity(is_dir); cap_err != 0) {
      return cap_err;
    }

    int dir_fd = -1;
    if (is_dir) {
      dir_fd = ::openat(parent_dir_fd, name_str.c_str(),
                        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (dir_fd < 0) {
        return fuse::HostErrnoToLinux(errno);
      }
    }

    // If the host replaced `(parent_id, name)` externally with a new file or
    // directory, detach the stale `(parent_id, name)` link from its old inode
    // so neither `child_to_nodeid_` nor `old_inode.links` retains an orphan.
    if (child_to_nodeid_.find(ParentChildKeyView{parent_id, name}) != child_to_nodeid_.end()) {
      DetachChildLink(parent_id, name);
    }

    nodeid = next_nodeid_++;
    InodeEntry entry{};
    entry.nodeid = nodeid;
    entry.host_key = host_key;
    entry.is_dir = is_dir;
    entry.dir_fd = dir_fd;
    entry.nlookup = 1ULL;
    if (!is_dir) {
      entry.links.push_back(ParentLink{parent_id, name_str});
    }

    inodes_.emplace(nodeid, std::move(entry));
    host_ino_to_nodeid_.emplace(host_key, nodeid);
    if (is_dir) {
      ++open_dir_inodes_;
    } else {
      child_to_nodeid_.emplace(ParentChildKey{parent_id, name_str}, nodeid);
    }
  } else {
    // If `(parent_id, name)` previously belonged to a different cached file
    // (external host replacement / hardlink overwrite / file-to-dir swap),
    // detach that stale link before recording the reused target inode.
    if (const auto old_child = child_to_nodeid_.find(ParentChildKeyView{parent_id, name});
        old_child != child_to_nodeid_.end() && (is_dir || old_child->second != nodeid)) {
      DetachChildLink(parent_id, name);
    }

    InodeEntry& entry = inodes_.at(nodeid);
    ++entry.nlookup;

    // Record this `(parent_id, name)` anchor if not already present (e.g. hard link).
    if (!entry.is_dir) {
      const ParentLink link{parent_id, name_str};
      if (std::find(entry.links.begin(), entry.links.end(), link) == entry.links.end()) {
        entry.links.push_back(link);
      }
      child_to_nodeid_.insert_or_assign(ParentChildKey{parent_id, name_str}, nodeid);
    }
  }

  out_entry = fuse::FuseEntryOut{};
  out_entry.nodeid = nodeid;
  out_entry.generation = 0ULL;
  out_entry.entry_valid = kDefaultCacheTtlSec;
  out_entry.attr_valid = kDefaultCacheTtlSec;
  out_entry.attr = fuse::HostStatToFuseAttr(st, nodeid);
  return 0;
}

void SandboxInodeTable::DetachChildLink(uint64_t parent_id, std::string_view name) {
  const auto child_it = child_to_nodeid_.find(ParentChildKeyView{parent_id, name});
  if (child_it == child_to_nodeid_.end()) {
    return;
  }

  const uint64_t nodeid = child_it->second;
  child_to_nodeid_.erase(child_it);

  const auto inode_it = inodes_.find(nodeid);
  if (inode_it == inodes_.end() || inode_it->second.is_dir) {
    return;
  }

  auto& links = inode_it->second.links;
  const size_t before = links.size();
  links.erase(std::remove_if(links.begin(), links.end(),
                             [parent_id, name](const ParentLink& link) {
                               return link.parent_id == parent_id && link.name == name;
                             }),
              links.end());

  // Once the last known directory link to this unlinked file is removed,
  // detach its `(dev, ino)` lookup entry immediately so host inode-number
  // recycling cannot collide with this pending-FORGET node.
  if (before > 0U && links.empty()) {
    const auto map_it = host_ino_to_nodeid_.find(inode_it->second.host_key);
    if (map_it != host_ino_to_nodeid_.end() && map_it->second == nodeid) {
      host_ino_to_nodeid_.erase(map_it);
    }
  }
}

void SandboxInodeTable::MoveChildLink(uint64_t old_parent_id, std::string_view old_name,
                                      uint64_t new_parent_id, std::string_view new_name) {
  if (old_parent_id == new_parent_id && old_name == new_name) {
    return;
  }

  const auto old_it = child_to_nodeid_.find(ParentChildKeyView{old_parent_id, old_name});
  const auto new_it = child_to_nodeid_.find(ParentChildKeyView{new_parent_id, new_name});

  // POSIX `rename` is a no-op when both names resolve to the exact same inode
  // (two hard links to one file). Preserve both links without detaching either.
  if (old_it != child_to_nodeid_.end() && new_it != child_to_nodeid_.end() &&
      old_it->second == new_it->second) {
    return;
  }

  // Copy source `nodeid` before `DetachChildLink` mutates `child_to_nodeid_`.
  const bool has_src = (old_it != child_to_nodeid_.end());
  const uint64_t src_nodeid = has_src ? old_it->second : 0ULL;

  // First detach any overwritten destination link.
  DetachChildLink(new_parent_id, new_name);

  if (!has_src) {
    return;
  }

  if (const auto src_child_it = child_to_nodeid_.find(ParentChildKeyView{old_parent_id, old_name});
      src_child_it != child_to_nodeid_.end() && src_child_it->second == src_nodeid) {
    child_to_nodeid_.erase(src_child_it);
  }

  const auto inode_it = inodes_.find(src_nodeid);
  if (inode_it == inodes_.end() || inode_it->second.is_dir) {
    return;
  }

  for (ParentLink& link : inode_it->second.links) {
    if (link.parent_id == old_parent_id && link.name == old_name) {
      link.parent_id = new_parent_id;
      link.name.assign(new_name.data(), new_name.size());
    }
  }

  child_to_nodeid_.emplace(ParentChildKey{new_parent_id, std::string(new_name)}, src_nodeid);
}

void SandboxInodeTable::EraseDirHostMapping(HostInoKey key) noexcept {
  host_ino_to_nodeid_.erase(key);
}

void SandboxInodeTable::DecrementLookup(uint64_t nodeid, uint64_t nlookup) {
  if (nodeid == fuse::kRootNodeId) {
    return;
  }

  const auto it = inodes_.find(nodeid);
  if (it == inodes_.end()) {
    return;
  }

  if (nlookup >= it->second.nlookup) {
    it->second.nlookup = 0ULL;
  } else {
    it->second.nlookup -= nlookup;
  }

  if (it->second.nlookup == 0ULL) {
    // Evict every remaining `(parent_id, name)` entry in `child_to_nodeid_`
    // that still points to this inode.
    for (const ParentLink& link : it->second.links) {
      const auto child_it = child_to_nodeid_.find(ParentChildKeyView{link.parent_id, link.name});
      if (child_it != child_to_nodeid_.end() && child_it->second == nodeid) {
        child_to_nodeid_.erase(child_it);
      }
    }

    if (it->second.dir_fd >= 0) {
      ::close(it->second.dir_fd);
      it->second.dir_fd = -1;
      if (it->second.is_dir && open_dir_inodes_ > 0U) {
        --open_dir_inodes_;
      }
    }

    // Only erase the `(dev, ino)` mapping if it still points to `nodeid`
    // (a newer recycled inode may already own the same host inode number).
    const auto map_it = host_ino_to_nodeid_.find(it->second.host_key);
    if (map_it != host_ino_to_nodeid_.end() && map_it->second == nodeid) {
      host_ino_to_nodeid_.erase(map_it);
    }

    inodes_.erase(it);
  }
}

}  // namespace prism
