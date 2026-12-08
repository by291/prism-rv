// =============================================================================
// fs/fuse_server.cpp — Sandboxed Cross-Platform FUSE v7.31 Filesystem Server
// =============================================================================

// Ensure Linux glibc/musl expose `O_PATH` under strict `-std=c++20`
// (`CMAKE_CXX_EXTENSIONS OFF`) before any standard or POSIX header includes
// `<features.h>`.
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "fs/fuse_server.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>  // `renameat` (POSIX) and `renameatx_np` / `RENAME_EXCL` (macOS)
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>

#include <fmt/format.h>

#include "fs/fuse_abi_translate.hpp"

namespace prism {

namespace {

// Default kernel dentry / attribute cache TTL (1 second) advertised in
// `FUSE_LOOKUP` / `FUSE_GETATTR` / `FUSE_SETATTR`.
constexpr uint64_t kDefaultCacheTtlSec = 1ULL;

// Extracts a NUL-terminated string starting at `offset` inside `buf`.
// Updates `offset` to point immediately past the terminating NUL byte.
bool ExtractCString(std::span<const uint8_t> buf, size_t& offset, std::string_view& out) noexcept {
  if (offset >= buf.size()) {
    return false;
  }

  const size_t start = offset;
  while (offset < buf.size() && buf[offset] != 0U) {
    ++offset;
  }

  if (offset >= buf.size()) {
    return false;
  }

  out = std::string_view(reinterpret_cast<const char*>(buf.data() + start), offset - start);
  ++offset;  // Consume terminating NUL.
  return true;
}

// Safely copies a trivially-copyable FUSE struct from a byte span.
template <typename T>
bool ReadPod(std::span<const uint8_t> buf, size_t offset, T& out) noexcept {
  if (offset > buf.size() || buf.size() - offset < sizeof(T)) {
    return false;
  }

  std::memcpy(&out, buf.data() + offset, sizeof(T));
  return true;
}

// Converts a POSIX `dirent::d_type` into a Linux `DT_*` type constant.
uint32_t HostDirentTypeToLinux(unsigned char d_type) noexcept {
  switch (d_type) {
    case DT_FIFO:
      return fuse::kLinuxDtFifo;
    case DT_CHR:
      return fuse::kLinuxDtChr;
    case DT_DIR:
      return fuse::kLinuxDtDir;
    case DT_BLK:
      return fuse::kLinuxDtBlk;
    case DT_REG:
      return fuse::kLinuxDtReg;
    case DT_LNK:
      return fuse::kLinuxDtLnk;
    case DT_SOCK:
      return fuse::kLinuxDtSock;
    default:
      return fuse::kLinuxDtUnknown;
  }
}

}  // namespace

Result<std::unique_ptr<FuseServer>> FuseServer::Create(ShareConfig cfg, FuseServerLimits limits) {
  if (const Status st = ValidateShareConfigs({cfg}); !st.IsOk()) {
    return st;
  }

  const int root_fd = ::open(cfg.host_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (root_fd < 0) {
    return Status::Errorf(ErrorCode::IO_ERROR, "failed to open VirtIO-fs root directory '{}': {}",
                          cfg.host_path, std::strerror(errno));
  }

  struct stat root_st{};
  if (::fstat(root_fd, &root_st) != 0) {
    const int saved_errno = errno;
    ::close(root_fd);
    return Status::Errorf(ErrorCode::IO_ERROR, "failed to stat VirtIO-fs root directory '{}': {}",
                          cfg.host_path, std::strerror(saved_errno));
  }

  const HostInoKey root_key{root_st.st_dev, root_st.st_ino};
  return std::unique_ptr<FuseServer>(new FuseServer(std::move(cfg), limits, root_fd, root_key));
}

FuseServer::OwnedFd::~OwnedFd() {
  if (fd >= 0) {
    ::close(fd);
    fd = -1;
  }
}

FuseServer::FuseServer(ShareConfig cfg, FuseServerLimits limits, int root_fd, HostInoKey root_key)
    : cfg_(std::move(cfg)), limits_(limits), root_fd_(root_fd), root_key_(root_key) {
  Reset();
}

FuseServer::~FuseServer() {
  Reset();

  if (root_fd_ >= 0) {
    ::close(root_fd_);
    root_fd_ = -1;
  }
}

void FuseServer::Reset() {
  std::lock_guard<std::mutex> lock(state_mu_);
  ResetLocked();
}

void FuseServer::ResetLocked() {
  // Clearing the handle tables drops the server's `OwnedFd` references; any
  // fd still held by an active lock-free syscall closes safely when that call exits.
  file_handles_.clear();
  dir_handles_.clear();
  total_dir_snapshot_bytes_ = 0U;

  for (auto& [nodeid, entry] : inodes_) {
    if (nodeid != fuse::kRootNodeId && entry.dir_fd >= 0) {
      ::close(entry.dir_fd);
    }
  }
  inodes_.clear();
  host_ino_to_nodeid_.clear();
  open_dir_inodes_ = 0U;

  // Re-seed `kRootNodeId` (`1`) anchored to the persistent `root_fd_`.
  InodeEntry root{};
  root.nodeid = fuse::kRootNodeId;
  root.host_key = root_key_;
  root.is_dir = true;
  root.dir_fd = root_fd_;
  root.nlookup = 1ULL;
  inodes_.emplace(fuse::kRootNodeId, std::move(root));
  host_ino_to_nodeid_.emplace(root_key_, fuse::kRootNodeId);

  initialized_ = false;
  next_nodeid_ = 2ULL;
  next_fh_ = 1ULL;
}

bool FuseServer::IsInitialized() const noexcept {
  std::lock_guard<std::mutex> lock(state_mu_);
  return initialized_;
}

size_t FuseServer::LiveInodeCount() const noexcept {
  std::lock_guard<std::mutex> lock(state_mu_);
  return inodes_.size();
}

size_t FuseServer::OpenFileHandleCount() const noexcept {
  std::lock_guard<std::mutex> lock(state_mu_);
  return file_handles_.size();
}

size_t FuseServer::OpenDirHandleCount() const noexcept {
  std::lock_guard<std::mutex> lock(state_mu_);
  return dir_handles_.size();
}

bool FuseServer::IsValidSingleComponent(std::string_view name) noexcept {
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

FuseServer::InodeEntry* FuseServer::FindInode(uint64_t nodeid) noexcept {
  const auto it = inodes_.find(nodeid);
  return (it != inodes_.end()) ? &it->second : nullptr;
}

FuseServer::InodeEntry* FuseServer::FindDirInode(uint64_t nodeid, int32_t& out_err) noexcept {
  InodeEntry* const inode = FindInode(nodeid);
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

bool FuseServer::ResolveNonDirAnchor(const InodeEntry& inode, int& out_parent_fd,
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

int FuseServer::FindOpenFdForNode(uint64_t nodeid) const noexcept {
  for (const auto& [fh, handle] : file_handles_) {
    (void)fh;
    const int raw_fd = handle.RawFd();
    if (handle.nodeid == nodeid && raw_fd >= 0) {
      return raw_fd;
    }
  }

  return -1;
}

int32_t FuseServer::CheckNewInodeCapacity(bool is_dir) const noexcept {
  if (is_dir && open_dir_inodes_ >= limits_.max_open_dir_inodes) {
    return -fuse::kLinuxEmfile;
  }

  if (inodes_.size() >= limits_.max_live_inodes) {
    return -fuse::kLinuxEnomem;
  }

  return 0;
}

bool FuseServer::IsReusableCachedInode(const struct stat& st) const noexcept {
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

int FuseServer::RenameNoReplaceAt(int old_dirfd, const char* old_name, int new_dirfd,
                                  const char* new_name) noexcept {
#if defined(__APPLE__)
  // APFS/HFS+ provide an atomic non-replacing rename via `RENAME_EXCL`,
  // avoiding TOCTOU races without a `fstatat + renameat` fallback.
  return ::renameatx_np(old_dirfd, old_name, new_dirfd, new_name, RENAME_EXCL);
#elif defined(__linux__)
  // Linux `renameat2(..., RENAME_NOREPLACE)` (`flags == 1U`) is atomic and
  // surfaces `-EOPNOTSUPP` / `-EINVAL` directly on unsupported filesystems.
  return static_cast<int>(::syscall(SYS_renameat2, old_dirfd, old_name, new_dirfd, new_name, 1U));
#else
  (void)old_dirfd;
  (void)old_name;
  (void)new_dirfd;
  (void)new_name;
  errno = ENOTSUP;
  return -1;
#endif
}

int32_t FuseServer::StatInode(const InodeEntry& inode, uint64_t fh, bool use_fh,
                              struct stat& out_st) const {
  // When `FUSE_GETATTR_FH` (or `FATTR_FH`) is set, require strict `fh -> nodeid`
  // ownership in the corresponding handle table (`dir_handles_` for directories
  // to preserve Linux `fstat(dir_fd)`, `file_handles_` for non-directories).
  if (use_fh) {
    if (inode.is_dir) {
      const auto dir_it = dir_handles_.find(fh);
      if (dir_it == dir_handles_.end() || dir_it->second.nodeid != inode.nodeid) {
        return -fuse::kLinuxEbadf;
      }
      if (inode.dir_fd < 0) {
        return -fuse::kLinuxEstale;
      }
      if (::fstat(inode.dir_fd, &out_st) == 0) {
        return 0;
      }
      return fuse::HostErrnoToLinux(errno);
    }

    const auto fh_it = file_handles_.find(fh);
    if (fh_it == file_handles_.end() || fh_it->second.nodeid != inode.nodeid) {
      return -fuse::kLinuxEbadf;
    }
    const int raw_fd = fh_it->second.RawFd();
    if (raw_fd < 0) {
      return -fuse::kLinuxEbadf;
    }
    if (::fstat(raw_fd, &out_st) == 0) {
      return 0;
    }
    return fuse::HostErrnoToLinux(errno);
  }

  if (inode.is_dir) {
    if (inode.dir_fd < 0) {
      return -fuse::kLinuxEstale;
    }
    if (::fstat(inode.dir_fd, &out_st) == 0) {
      return 0;
    }
    return fuse::HostErrnoToLinux(errno);
  }

  int parent_fd = -1;
  std::string name;
  if (ResolveNonDirAnchor(inode, parent_fd, name)) {
    if (::fstatat(parent_fd, name.c_str(), &out_st, AT_SYMLINK_NOFOLLOW) == 0) {
      return 0;
    }
    const int saved_errno = errno;
    // If the file was unlinked on disk while still held open by a guest `fh`,
    // fall back to `fstat` on any open descriptor for this inode.
    const int open_fd = FindOpenFdForNode(inode.nodeid);
    if (open_fd >= 0 && ::fstat(open_fd, &out_st) == 0) {
      return 0;
    }
    return fuse::HostErrnoToLinux(saved_errno);
  }

  const int open_fd = FindOpenFdForNode(inode.nodeid);
  if (open_fd >= 0) {
    if (::fstat(open_fd, &out_st) == 0) {
      return 0;
    }
    return fuse::HostErrnoToLinux(errno);
  }

  return -fuse::kLinuxEnoent;
}

int32_t FuseServer::LookupOrInsertChild(uint64_t parent_id, std::string_view name,
                                        fuse::FuseEntryOut& out_entry) {
  if (!IsValidSingleComponent(name)) {
    return -fuse::kLinuxEinval;
  }

  int32_t parent_err = 0;
  InodeEntry* const parent = FindDirInode(parent_id, parent_err);
  if (parent == nullptr) {
    return parent_err;
  }

  const std::string name_str(name);
  struct stat st{};
  if (::fstatat(parent->dir_fd, name_str.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
    return fuse::HostErrnoToLinux(errno);
  }

  const HostInoKey host_key{st.st_dev, st.st_ino};
  const bool is_dir = S_ISDIR(st.st_mode);

  uint64_t nodeid = 0ULL;
  auto existing = host_ino_to_nodeid_.find(host_key);
  if (existing != host_ino_to_nodeid_.end()) {
    InodeEntry& entry = inodes_.at(existing->second);
    // Guard against host OS inode-number recycling (common on Linux `tmpfs` /
    // `ext4` after an unlinked file's last fd closes before FUSE `FORGET`).
    const bool stale_recycled = (entry.is_dir != is_dir) || (!entry.is_dir && entry.links.empty());
    if (stale_recycled) {
      host_ino_to_nodeid_.erase(existing);
      existing = host_ino_to_nodeid_.end();
    } else {
      nodeid = existing->second;
      ++entry.nlookup;

      // Record this `(parent_id, name)` anchor if not already present (e.g. hard link).
      if (!entry.is_dir) {
        const ParentLink link{parent_id, name_str};
        if (std::find(entry.links.begin(), entry.links.end(), link) == entry.links.end()) {
          entry.links.push_back(link);
        }
      }
    }
  }

  if (existing == host_ino_to_nodeid_.end()) {
    if (const int32_t cap_err = CheckNewInodeCapacity(is_dir); cap_err != 0) {
      return cap_err;
    }

    int dir_fd = -1;
    if (is_dir) {
      dir_fd = ::openat(parent->dir_fd, name_str.c_str(),
                        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (dir_fd < 0) {
        return fuse::HostErrnoToLinux(errno);
      }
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

void FuseServer::DetachChildLink(uint64_t parent_id, std::string_view name) {
  const ParentLink target{parent_id, std::string(name)};
  for (auto& [nodeid, entry] : inodes_) {
    if (entry.is_dir) {
      continue;
    }

    auto& links = entry.links;
    const size_t before = links.size();
    links.erase(std::remove(links.begin(), links.end(), target), links.end());

    // Once the last known directory link to this unlinked file is removed,
    // detach its `(dev, ino)` lookup entry immediately so Linux `tmpfs`/`ext4`
    // inode-number recycling cannot collide with this pending-FORGET node.
    if (before > 0U && links.empty()) {
      const auto map_it = host_ino_to_nodeid_.find(entry.host_key);
      if (map_it != host_ino_to_nodeid_.end() && map_it->second == nodeid) {
        host_ino_to_nodeid_.erase(map_it);
      }
    }
  }
}

void FuseServer::MoveChildLink(uint64_t old_parent_id, std::string_view old_name,
                               uint64_t new_parent_id, std::string_view new_name) {
  if (old_parent_id == new_parent_id && old_name == new_name) {
    return;
  }

  // First detach any overwritten destination link.
  DetachChildLink(new_parent_id, new_name);

  const ParentLink old_link{old_parent_id, std::string(old_name)};
  const ParentLink new_link{new_parent_id, std::string(new_name)};

  for (auto& [nodeid, entry] : inodes_) {
    (void)nodeid;
    if (entry.is_dir) {
      continue;
    }

    for (ParentLink& link : entry.links) {
      if (link == old_link) {
        link = new_link;
      }
    }
  }
}

void FuseServer::DecrementLookup(uint64_t nodeid, uint64_t nlookup) {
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

void FuseServer::WriteErrorReply(std::vector<uint8_t>& out_buf, uint64_t unique,
                                 int32_t linux_err) {
  fuse::FuseOutHeader out{};
  out.len = static_cast<uint32_t>(sizeof(fuse::FuseOutHeader));
  out.error = linux_err;
  out.unique = unique;

  out_buf.resize(sizeof(fuse::FuseOutHeader));
  std::memcpy(out_buf.data(), &out, sizeof(out));
}

void FuseServer::WritePayloadReply(std::vector<uint8_t>& out_buf, uint64_t unique,
                                   std::span<const uint8_t> payload) {
  fuse::FuseOutHeader out{};
  out.len = static_cast<uint32_t>(sizeof(fuse::FuseOutHeader) + payload.size());
  out.error = 0;
  out.unique = unique;

  out_buf.resize(sizeof(fuse::FuseOutHeader) + payload.size());
  std::memcpy(out_buf.data(), &out, sizeof(out));
  if (!payload.empty()) {
    std::memcpy(out_buf.data() + sizeof(fuse::FuseOutHeader), payload.data(), payload.size());
  }
}

template <typename T>
void FuseServer::WriteStructReply(std::vector<uint8_t>& out_buf, uint64_t unique, const T& body) {
  WritePayloadReply(out_buf, unique,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&body), sizeof(T)));
}

void FuseServer::HandleRequest(std::span<const uint8_t> in_bytes, std::vector<uint8_t>& out_buf,
                               size_t max_out_bytes) {
  out_buf.clear();

  fuse::FuseInHeader hdr{};
  if (!ReadPod(in_bytes, 0U, hdr) || hdr.len < sizeof(fuse::FuseInHeader) ||
      hdr.len > in_bytes.size()) {
    if (max_out_bytes >= sizeof(fuse::FuseOutHeader)) {
      WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    }
    return;
  }

  const std::span<const uint8_t> body =
      in_bytes.subspan(sizeof(fuse::FuseInHeader), hdr.len - sizeof(fuse::FuseInHeader));

  // No-reply opcodes (`FORGET` / `BATCH_FORGET`) must leave `out_buf` empty.
  if (hdr.opcode == fuse::kOpForget) {
    std::lock_guard<std::mutex> lock(state_mu_);
    HandleForget(hdr, body);
    return;
  }

  if (hdr.opcode == fuse::kOpBatchForget) {
    std::lock_guard<std::mutex> lock(state_mu_);
    HandleBatchForget(body);
    return;
  }

  if (max_out_bytes < sizeof(fuse::FuseOutHeader)) {
    return;
  }

  // Concurrent data-path fast path: `READ`, `WRITE`, `FSYNC`, `FSYNCDIR`, and
  // `SYNCFS` manage `state_mu_` internally (holding it only to copy a
  // `std::shared_ptr<OwnedFd>` and releasing it before blocking host syscalls).
  switch (hdr.opcode) {
    case fuse::kOpRead:
      HandleRead(hdr, body, out_buf, max_out_bytes);
      break;
    case fuse::kOpWrite:
      HandleWrite(hdr, body, out_buf);
      break;
    case fuse::kOpFsync:
      HandleFsync(hdr, body, out_buf, /*is_dir=*/false);
      break;
    case fuse::kOpFsyncdir:
      HandleFsync(hdr, body, out_buf, /*is_dir=*/true);
      break;
    case fuse::kOpSyncfs:
      while (::fsync(root_fd_) != 0 && errno == EINTR) {
      }
      WriteErrorReply(out_buf, hdr.unique, 0);
      break;
    case fuse::kOpInterrupt:
      WriteErrorReply(out_buf, hdr.unique, 0);
      break;
    default: {
      std::lock_guard<std::mutex> lock(state_mu_);
      switch (hdr.opcode) {
        case fuse::kOpInit:
          HandleInit(hdr, body, out_buf);
          break;
        case fuse::kOpDestroy:
          ResetLocked();
          WriteErrorReply(out_buf, hdr.unique, 0);
          break;
        case fuse::kOpLookup:
          HandleLookup(hdr, body, out_buf);
          break;
        case fuse::kOpGetattr:
          HandleGetattr(hdr, body, out_buf);
          break;
        case fuse::kOpSetattr:
          HandleSetattr(hdr, body, out_buf);
          break;
        case fuse::kOpReadlink:
          HandleReadlink(hdr, out_buf, max_out_bytes);
          break;
        case fuse::kOpSymlink:
          HandleSymlink(hdr, body, out_buf);
          break;
        case fuse::kOpMknod:
          HandleMknod(hdr, body, out_buf);
          break;
        case fuse::kOpMkdir:
          HandleMkdir(hdr, body, out_buf);
          break;
        case fuse::kOpUnlink:
          HandleUnlink(hdr, body, out_buf, /*is_rmdir=*/false);
          break;
        case fuse::kOpRmdir:
          HandleUnlink(hdr, body, out_buf, /*is_rmdir=*/true);
          break;
        case fuse::kOpRename:
          HandleRename(hdr, body, out_buf, /*is_rename2=*/false);
          break;
        case fuse::kOpRename2:
          HandleRename(hdr, body, out_buf, /*is_rename2=*/true);
          break;
        case fuse::kOpLink:
          HandleLink(hdr, body, out_buf);
          break;
        case fuse::kOpOpen:
          HandleOpen(hdr, body, out_buf);
          break;
        case fuse::kOpCreate:
          HandleCreate(hdr, body, out_buf);
          break;
        case fuse::kOpFlush:
          HandleFlush(hdr, body, out_buf);
          break;
        case fuse::kOpRelease:
          HandleRelease(hdr, body, out_buf);
          break;
        case fuse::kOpOpendir:
          HandleOpendir(hdr, out_buf);
          break;
        case fuse::kOpReaddir:
          HandleReaddir(hdr, body, out_buf, max_out_bytes, /*plus=*/false);
          break;
        case fuse::kOpReaddirplus:
          HandleReaddir(hdr, body, out_buf, max_out_bytes, /*plus=*/true);
          break;
        case fuse::kOpReleasedir:
          HandleReleasedir(hdr, body, out_buf);
          break;
        case fuse::kOpStatfs:
          HandleStatfs(hdr, out_buf);
          break;
        case fuse::kOpAccess:
          HandleAccess(hdr, body, out_buf);
          break;
        default:
          // Unsupported opcodes (xattrs, POSIX locks, DAX mappings, etc.) cleanly
          // return `-ENOSYS` so the Linux FUSE client disables them permanently.
          WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnosys);
          break;
      }
      break;
    }
  }

  // Defensive guard: never exceed caller's writable virtqueue buffer capacity.
  if (out_buf.size() > max_out_bytes) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEio);
  }
}

void FuseServer::HandleInit(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                            std::vector<uint8_t>& out_buf) {
  fuse::FuseInitIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (in.major != fuse::kKernelVersion) {
    // Ask client to negotiate down to major version 7 if it sent a newer major.
    fuse::FuseInitOut out{};
    out.major = fuse::kKernelVersion;
    out.minor = fuse::kKernelMinorVersion;
    WriteStructReply(out_buf, hdr.unique, out);
    return;
  }

  constexpr uint32_t kSupportedFlags = fuse::kInitAtomicOTrunc | fuse::kInitBigWrites |
                                       fuse::kInitDoReaddirplus | fuse::kInitReaddirplusAuto |
                                       fuse::kInitMaxPages;

  fuse::FuseInitOut out{};
  out.major = fuse::kKernelVersion;
  out.minor = std::min(in.minor, fuse::kKernelMinorVersion);
  out.max_readahead = std::min(in.max_readahead, fuse::kMaxReadaheadBytes);
  out.flags = in.flags & kSupportedFlags;
  out.max_background = fuse::kMaxBackground;
  out.congestion_threshold = fuse::kCongestionThreshold;
  out.max_write = fuse::kMaxWriteBytes;
  out.time_gran = 1U;
  out.max_pages = fuse::kMaxPages;

  initialized_ = true;
  WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleLookup(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf) {
  size_t off = 0U;
  std::string_view name;
  if (!ExtractCString(body, off, name)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t err = LookupOrInsertChild(hdr.nodeid, name, entry);
  if (err != 0) {
    WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleForget(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body) {
  fuse::FuseForgetIn in{};
  if (ReadPod(body, 0U, in)) {
    DecrementLookup(hdr.nodeid, in.nlookup);
  }
}

void FuseServer::HandleBatchForget(std::span<const uint8_t> body) {
  fuse::FuseBatchForgetIn in{};
  if (!ReadPod(body, 0U, in)) {
    return;
  }

  size_t off = sizeof(fuse::FuseBatchForgetIn);
  for (uint32_t i = 0U; i < in.count; ++i) {
    fuse::FuseForgetOne item{};
    if (!ReadPod(body, off, item)) {
      break;
    }
    DecrementLookup(item.nodeid, item.nlookup);
    off += sizeof(fuse::FuseForgetOne);
  }
}

void FuseServer::HandleGetattr(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf) {
  fuse::FuseGetattrIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const InodeEntry* const inode = FindInode(hdr.nodeid);
  if (inode == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  struct stat st{};
  const bool use_fh = (in.getattr_flags & fuse::kGetattrFh) != 0U;
  const int32_t err = StatInode(*inode, in.fh, use_fh, st);
  if (err != 0) {
    WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  fuse::FuseAttrOut out{};
  out.attr_valid = kDefaultCacheTtlSec;
  out.attr = fuse::HostStatToFuseAttr(st, inode->nodeid);
  WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleSetattr(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseSetattrIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const InodeEntry* const inode = FindInode(hdr.nodeid);
  if (inode == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  // Validate `FATTR_FH` strictly against `fh -> nodeid` ownership before mutating
  // anything; directory handles live in `dir_handles_`, file handles in `file_handles_`.
  int fh_fd = -1;
  const bool has_fh = (in.valid & fuse::kFattrFh) != 0U;
  if (has_fh) {
    if (inode->is_dir) {
      const auto it = dir_handles_.find(in.fh);
      if (it == dir_handles_.end() || it->second.nodeid != inode->nodeid) {
        WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
        return;
      }
    } else {
      const auto it = file_handles_.find(in.fh);
      if (it == file_handles_.end() || it->second.nodeid != inode->nodeid) {
        WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
        return;
      }
      fh_fd = it->second.RawFd();
      if (fh_fd < 0) {
        WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
        return;
      }
    }
  }

  int parent_fd = -1;
  std::string name;
  const bool has_anchor = !inode->is_dir && ResolveNonDirAnchor(*inode, parent_fd, name);

  // 1. Truncate (`FATTR_SIZE`).
  if ((in.valid & fuse::kFattrSize) != 0U) {
    if (inode->is_dir) {
      WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEisdir);
      return;
    }

    if (fh_fd >= 0) {
      if (::ftruncate(fh_fd, static_cast<off_t>(in.size)) != 0) {
        WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
    } else if (has_anchor) {
      const int tmp_fd = ::openat(parent_fd, name.c_str(), O_WRONLY | O_NOFOLLOW | O_CLOEXEC);
      if (tmp_fd < 0) {
        WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
      const int rc = ::ftruncate(tmp_fd, static_cast<off_t>(in.size));
      const int saved_errno = errno;
      ::close(tmp_fd);
      if (rc != 0) {
        WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
        return;
      }
    } else {
      const int open_fd = FindOpenFdForNode(inode->nodeid);
      if (open_fd < 0 || ::ftruncate(open_fd, static_cast<off_t>(in.size)) != 0) {
        WriteErrorReply(out_buf, hdr.unique,
                        open_fd < 0 ? -fuse::kLinuxEnoent : fuse::HostErrnoToLinux(errno));
        return;
      }
    }
  }

  // 2. Mode / permissions (`FATTR_MODE`).
  // On Linux, `fchmodat(..., AT_SYMLINK_NOFOLLOW)` returns `EOPNOTSUPP` even on
  // regular files, so we open with `O_NOFOLLOW` and call `fchmod` instead.
  if ((in.valid & fuse::kFattrMode) != 0U) {
    const auto mode = static_cast<mode_t>(in.mode & 07777U);
    if (fh_fd >= 0) {
      if (::fchmod(fh_fd, mode) != 0) {
        WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
    } else if (inode->is_dir) {
      if (::fchmod(inode->dir_fd, mode) != 0) {
        WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
    } else if (has_anchor) {
#if defined(__APPLE__)
      // On macOS, verify the anchor is not a symlink (Linux rejects symlink chmod
      // with `EOPNOTSUPP`) and call `fchmodat(..., AT_SYMLINK_NOFOLLOW)` so `0000`
      // files can be chmodded without opening them.
      struct stat link_st{};
      if (::fstatat(parent_fd, name.c_str(), &link_st, AT_SYMLINK_NOFOLLOW) != 0) {
        WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
      if (S_ISLNK(link_st.st_mode)) {
        WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEopnotsupp);
        return;
      }
      if (::fchmodat(parent_fd, name.c_str(), mode, AT_SYMLINK_NOFOLLOW) != 0) {
        WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
#elif defined(__linux__)
      // On Linux, `fchmodat(..., AT_SYMLINK_NOFOLLOW)` fails with `EOPNOTSUPP` on
      // regular files and `openat(..., O_RDONLY)` fails with `EACCES` on `0000`
      // files. Open an `O_PATH | O_NOFOLLOW` descriptor, reject symlinks, and
      // invoke `chmod` via `/proc/self/fd/<fd>`.
      const int path_fd = ::openat(parent_fd, name.c_str(), O_PATH | O_NOFOLLOW | O_CLOEXEC);
      if (path_fd < 0) {
        WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
      struct stat path_st{};
      if (::fstat(path_fd, &path_st) != 0) {
        const int saved_errno = errno;
        ::close(path_fd);
        WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
        return;
      }
      if (S_ISLNK(path_st.st_mode)) {
        ::close(path_fd);
        WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEopnotsupp);
        return;
      }
      const std::string proc_path = fmt::format("/proc/self/fd/{}", path_fd);
      int rc = ::chmod(proc_path.c_str(), mode);
      int saved_errno = errno;
      ::close(path_fd);
      if (rc != 0 && saved_errno == ENOENT) {
        // Fall back only when `/proc` is unavailable inside a stripped environment.
        const int tmp_fd = ::openat(parent_fd, name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (tmp_fd < 0) {
          WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
          return;
        }
        rc = ::fchmod(tmp_fd, mode);
        saved_errno = errno;
        ::close(tmp_fd);
      }
      if (rc != 0) {
        WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
        return;
      }
#else
      const int tmp_fd = ::openat(parent_fd, name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
      if (tmp_fd < 0) {
        WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
        return;
      }
      const int rc = ::fchmod(tmp_fd, mode);
      const int saved_errno = errno;
      ::close(tmp_fd);
      if (rc != 0) {
        WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
        return;
      }
#endif
    } else {
      const int open_fd = FindOpenFdForNode(inode->nodeid);
      if (open_fd < 0 || ::fchmod(open_fd, mode) != 0) {
        WriteErrorReply(out_buf, hdr.unique,
                        open_fd < 0 ? -fuse::kLinuxEnoent : fuse::HostErrnoToLinux(errno));
        return;
      }
    }
  }

  // 3. Timestamps (`FATTR_ATIME` / `FATTR_MTIME` / `*_NOW`).
  const uint32_t time_mask =
      fuse::kFattrAtime | fuse::kFattrMtime | fuse::kFattrAtimeNow | fuse::kFattrMtimeNow;
  if ((in.valid & time_mask) != 0U) {
    struct timespec ts[2] = {};

    if ((in.valid & fuse::kFattrAtimeNow) != 0U) {
      ts[0].tv_nsec = UTIME_NOW;
    } else if ((in.valid & fuse::kFattrAtime) != 0U) {
      ts[0].tv_sec = static_cast<time_t>(in.atime);
      ts[0].tv_nsec = static_cast<long>(in.atimensec);
    } else {
      ts[0].tv_nsec = UTIME_OMIT;
    }

    if ((in.valid & fuse::kFattrMtimeNow) != 0U) {
      ts[1].tv_nsec = UTIME_NOW;
    } else if ((in.valid & fuse::kFattrMtime) != 0U) {
      ts[1].tv_sec = static_cast<time_t>(in.mtime);
      ts[1].tv_nsec = static_cast<long>(in.mtimensec);
    } else {
      ts[1].tv_nsec = UTIME_OMIT;
    }

    int rc = -1;
    if (fh_fd >= 0) {
      rc = ::futimens(fh_fd, ts);
    } else if (inode->is_dir) {
      rc = ::futimens(inode->dir_fd, ts);
    } else if (has_anchor) {
      rc = ::utimensat(parent_fd, name.c_str(), ts, AT_SYMLINK_NOFOLLOW);
    } else {
      const int open_fd = FindOpenFdForNode(inode->nodeid);
      if (open_fd >= 0) {
        rc = ::futimens(open_fd, ts);
      } else {
        errno = ENOENT;
      }
    }

    if (rc != 0) {
      WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
      return;
    }
  }

  // 4. Ownership (`FATTR_UID` / `FATTR_GID`): intentionally accepted as a no-op
  // for unprivileged hosts so guest `tar` / `cp -a` / `apk` succeed cleanly.

  struct stat st{};
  const int32_t stat_err = StatInode(*inode, in.fh, has_fh, st);
  if (stat_err != 0) {
    WriteErrorReply(out_buf, hdr.unique, stat_err);
    return;
  }

  fuse::FuseAttrOut out{};
  out.attr_valid = kDefaultCacheTtlSec;
  out.attr = fuse::HostStatToFuseAttr(st, inode->nodeid);
  WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleReadlink(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf,
                                size_t max_out_bytes) {
  const InodeEntry* const inode = FindInode(hdr.nodeid);
  if (inode == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  if (inode->is_dir) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int parent_fd = -1;
  std::string name;
  if (!ResolveNonDirAnchor(*inode, parent_fd, name)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  const size_t max_link = std::min<size_t>(4096U, max_out_bytes - sizeof(fuse::FuseOutHeader));
  std::vector<uint8_t> link_buf(max_link);
  const ssize_t n =
      ::readlinkat(parent_fd, name.c_str(), reinterpret_cast<char*>(link_buf.data()), max_link);
  if (n < 0) {
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  WritePayloadReply(out_buf, hdr.unique,
                    std::span<const uint8_t>(link_buf.data(), static_cast<size_t>(n)));
}

void FuseServer::HandleSymlink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  size_t off = 0U;
  std::string_view name;
  std::string_view target;
  if (!ExtractCString(body, off, name) || !ExtractCString(body, off, target) || target.empty()) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (!IsValidSingleComponent(name)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t parent_err = 0;
  InodeEntry* const parent = FindDirInode(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }

  // Pre-check inode budget before creating on host so limit errors leave no orphan symlink.
  if (const int32_t cap_err = CheckNewInodeCapacity(/*is_dir=*/false); cap_err != 0) {
    WriteErrorReply(out_buf, hdr.unique, cap_err);
    return;
  }

  const std::string name_str(name);
  const std::string target_str(target);
  if (::symlinkat(target_str.c_str(), parent->dir_fd, name_str.c_str()) != 0) {
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t err = LookupOrInsertChild(hdr.nodeid, name, entry);
  if (err != 0) {
    WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleMknod(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseMknodIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  size_t off = sizeof(fuse::FuseMknodIn);
  std::string_view name;
  if (!ExtractCString(body, off, name) || !IsValidSingleComponent(name)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  // Only regular files are permitted via `MKNOD`; device nodes/FIFOs are refused.
  if ((in.mode & S_IFMT) != 0U && !S_ISREG(in.mode)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEperm);
    return;
  }

  int32_t parent_err = 0;
  InodeEntry* const parent = FindDirInode(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }

  // Pre-check inode budget before `openat(O_CREAT)` so limit errors leave no orphan file.
  if (const int32_t cap_err = CheckNewInodeCapacity(/*is_dir=*/false); cap_err != 0) {
    WriteErrorReply(out_buf, hdr.unique, cap_err);
    return;
  }

  const std::string name_str(name);
  const auto mode = static_cast<mode_t>((in.mode & 07777U) & ~in.umask);
  const int fd = ::openat(parent->dir_fd, name_str.c_str(),
                          O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, mode);
  if (fd < 0) {
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }
  ::close(fd);

  fuse::FuseEntryOut entry{};
  const int32_t err = LookupOrInsertChild(hdr.nodeid, name, entry);
  if (err != 0) {
    WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleMkdir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseMkdirIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  size_t off = sizeof(fuse::FuseMkdirIn);
  std::string_view name;
  if (!ExtractCString(body, off, name) || !IsValidSingleComponent(name)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t parent_err = 0;
  InodeEntry* const parent = FindDirInode(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }

  // Pre-check directory fd and inode caps before `mkdirat` so limit rejections
  // never leave an orphaned host directory.
  if (const int32_t cap_err = CheckNewInodeCapacity(/*is_dir=*/true); cap_err != 0) {
    WriteErrorReply(out_buf, hdr.unique, cap_err);
    return;
  }

  const std::string name_str(name);
  const auto mode = static_cast<mode_t>((in.mode & 07777U) & ~in.umask);
  if (::mkdirat(parent->dir_fd, name_str.c_str(), mode) != 0) {
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t err = LookupOrInsertChild(hdr.nodeid, name, entry);
  if (err != 0) {
    WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleUnlink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf, bool is_rmdir) {
  if (cfg_.read_only) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  size_t off = 0U;
  std::string_view name;
  if (!ExtractCString(body, off, name) || !IsValidSingleComponent(name)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t parent_err = 0;
  InodeEntry* const parent = FindDirInode(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }

  const std::string name_str(name);
  struct stat rmdir_st{};
  const bool have_rmdir_st = is_rmdir && (::fstatat(parent->dir_fd, name_str.c_str(), &rmdir_st,
                                                    AT_SYMLINK_NOFOLLOW) == 0);

  const int flags = is_rmdir ? AT_REMOVEDIR : 0;
  if (::unlinkat(parent->dir_fd, name_str.c_str(), flags) != 0) {
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  if (is_rmdir) {
    if (have_rmdir_st) {
      host_ino_to_nodeid_.erase(HostInoKey{rmdir_st.st_dev, rmdir_st.st_ino});
    }
  } else {
    DetachChildLink(hdr.nodeid, name);
  }

  WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleRename(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf, bool is_rename2) {
  if (cfg_.read_only) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  uint64_t newdir = 0ULL;
  uint32_t flags = 0U;
  size_t off = 0U;

  if (is_rename2) {
    fuse::FuseRename2In in{};
    if (!ReadPod(body, 0U, in)) {
      WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
      return;
    }
    newdir = in.newdir;
    flags = in.flags;
    off = sizeof(fuse::FuseRename2In);

    if ((flags & ~fuse::kRenameNoReplace) != 0U) {
      WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
      return;
    }
  } else {
    fuse::FuseRenameIn in{};
    if (!ReadPod(body, 0U, in)) {
      WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
      return;
    }
    newdir = in.newdir;
    off = sizeof(fuse::FuseRenameIn);
  }

  std::string_view oldname;
  std::string_view newname;
  if (!ExtractCString(body, off, oldname) || !ExtractCString(body, off, newname) ||
      !IsValidSingleComponent(oldname) || !IsValidSingleComponent(newname)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t old_err = 0;
  InodeEntry* const old_parent = FindDirInode(hdr.nodeid, old_err);
  if (old_parent == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, old_err);
    return;
  }

  int32_t new_err = 0;
  InodeEntry* const new_parent = FindDirInode(newdir, new_err);
  if (new_parent == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, new_err);
    return;
  }

  const std::string old_str(oldname);
  const std::string new_str(newname);

  struct stat src_st{};
  const bool src_exists =
      (::fstatat(old_parent->dir_fd, old_str.c_str(), &src_st, AT_SYMLINK_NOFOLLOW) == 0);

  struct stat dst_st{};
  const bool dst_exists =
      (::fstatat(new_parent->dir_fd, new_str.c_str(), &dst_st, AT_SYMLINK_NOFOLLOW) == 0);

  const bool same_path = (hdr.nodeid == newdir && oldname == newname);
  const bool same_inode = (src_exists && dst_exists && src_st.st_dev == dst_st.st_dev &&
                           src_st.st_ino == dst_st.st_ino);

#if defined(__APPLE__)
  // On Darwin, `renameatx_np(..., RENAME_EXCL)` returns `0` rather than `EEXIST`
  // when source and destination resolve to the same vnode (self-rename or
  // hardlink to the same file). Reject that case explicitly with `-EEXIST` to
  // match Linux `renameat2(..., RENAME_NOREPLACE)` semantics while still running
  // all cross-inode `RENAME_NOREPLACE` renames atomically in the kernel.
  if ((flags & fuse::kRenameNoReplace) != 0U && dst_exists && (same_path || same_inode)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEexist);
    return;
  }
#endif

  const int rc =
      ((flags & fuse::kRenameNoReplace) != 0U)
          ? RenameNoReplaceAt(old_parent->dir_fd, old_str.c_str(), new_parent->dir_fd,
                              new_str.c_str())
          : ::renameat(old_parent->dir_fd, old_str.c_str(), new_parent->dir_fd, new_str.c_str());
  if (rc != 0) {
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  // POSIX rename is a no-op when `old` and `new` identify the same directory entry
  // or two hard links to the same inode (`mv a a`, `mv dir dir`, `ln a b; mv a b`).
  // Skip cache erasure and link rewriting in both cases so anchors remain intact.
  if (!same_path && !same_inode) {
    if (dst_exists && S_ISDIR(dst_st.st_mode)) {
      host_ino_to_nodeid_.erase(HostInoKey{dst_st.st_dev, dst_st.st_ino});
    }
    MoveChildLink(hdr.nodeid, oldname, newdir, newname);
  }
  WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleLink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                            std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseLinkIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  size_t off = sizeof(fuse::FuseLinkIn);
  std::string_view newname;
  if (!ExtractCString(body, off, newname) || !IsValidSingleComponent(newname)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const InodeEntry* const src = FindInode(in.oldnodeid);
  if (src == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  if (src->is_dir) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEperm);
    return;
  }

  int src_parent_fd = -1;
  std::string src_name;
  if (!ResolveNonDirAnchor(*src, src_parent_fd, src_name)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  int32_t dst_err = 0;
  InodeEntry* const dst_parent = FindDirInode(hdr.nodeid, dst_err);
  if (dst_parent == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, dst_err);
    return;
  }

  // If the link target's host inode is not already live in `host_ino_to_nodeid_`,
  // `LookupOrInsertChild` would require a new inode slot; enforce the cap before
  // creating a host hard link.
  if (const int32_t cap_err = CheckNewInodeCapacity(/*is_dir=*/false); cap_err != 0) {
    struct stat src_st{};
    if (::fstatat(src_parent_fd, src_name.c_str(), &src_st, AT_SYMLINK_NOFOLLOW) == 0 &&
        !IsReusableCachedInode(src_st)) {
      WriteErrorReply(out_buf, hdr.unique, cap_err);
      return;
    }
  }

  const std::string new_str(newname);
  // `flags = 0` explicitly avoids `AT_SYMLINK_FOLLOW`.
  if (::linkat(src_parent_fd, src_name.c_str(), dst_parent->dir_fd, new_str.c_str(), 0) != 0) {
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t err = LookupOrInsertChild(hdr.nodeid, newname, entry);
  if (err != 0) {
    WriteErrorReply(out_buf, hdr.unique, err);
    return;
  }

  WriteStructReply(out_buf, hdr.unique, entry);
}

void FuseServer::HandleOpen(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                            std::vector<uint8_t>& out_buf) {
  fuse::FuseOpenIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (cfg_.read_only && fuse::LinuxOpenRequestsWrite(in.flags)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  if (file_handles_.size() + dir_handles_.size() >= limits_.max_open_handles) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEmfile);
    return;
  }

  const InodeEntry* const inode = FindInode(hdr.nodeid);
  if (inode == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  if (inode->is_dir) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEisdir);
    return;
  }

  int parent_fd = -1;
  std::string name;
  if (!ResolveNonDirAnchor(*inode, parent_fd, name)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  const int host_flags = fuse::LinuxOpenFlagsToHost(in.flags, /*allow_create=*/false);
  const int fd = ::openat(parent_fd, name.c_str(), host_flags);
  if (fd < 0) {
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  const uint64_t fh = next_fh_++;
  file_handles_.emplace(fh, FileHandle{std::make_shared<OwnedFd>(fd), inode->nodeid});

  fuse::FuseOpenOut out{};
  out.fh = fh;
  out.open_flags = 0U;
  WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleCreate(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  if (file_handles_.size() + dir_handles_.size() >= limits_.max_open_handles) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEmfile);
    return;
  }

  fuse::FuseCreateIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  size_t off = sizeof(fuse::FuseCreateIn);
  std::string_view name;
  if (!ExtractCString(body, off, name) || !IsValidSingleComponent(name)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  int32_t parent_err = 0;
  InodeEntry* const parent = FindDirInode(hdr.nodeid, parent_err);
  if (parent == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, parent_err);
    return;
  }

  const std::string name_str(name);

  // Pre-check inode capacity when `FUSE_CREATE` would need a new inode slot
  // (target does not already exist as a live entry in `host_ino_to_nodeid_`).
  if (const int32_t cap_err = CheckNewInodeCapacity(/*is_dir=*/false); cap_err != 0) {
    struct stat pre_st{};
    const bool exists_and_reusable =
        ((in.flags & fuse::kLinuxOExcl) == 0U) &&
        (::fstatat(parent->dir_fd, name_str.c_str(), &pre_st, AT_SYMLINK_NOFOLLOW) == 0) &&
        IsReusableCachedInode(pre_st);
    if (!exists_and_reusable) {
      WriteErrorReply(out_buf, hdr.unique, cap_err);
      return;
    }
  }
  const int host_flags =
      fuse::LinuxOpenFlagsToHost(in.flags | fuse::kLinuxOCreat, /*allow_create=*/true);
  const auto mode = static_cast<mode_t>((in.mode & 07777U) & ~in.umask);
  const int fd = ::openat(parent->dir_fd, name_str.c_str(), host_flags, mode);
  if (fd < 0) {
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseEntryOut entry{};
  const int32_t lookup_err = LookupOrInsertChild(hdr.nodeid, name, entry);
  if (lookup_err != 0) {
    ::close(fd);
    WriteErrorReply(out_buf, hdr.unique, lookup_err);
    return;
  }

  const uint64_t fh = next_fh_++;
  file_handles_.emplace(fh, FileHandle{std::make_shared<OwnedFd>(fd), entry.nodeid});

  struct CreateReply {
    fuse::FuseEntryOut entry{};
    fuse::FuseOpenOut open{};
  };
  static_assert(sizeof(CreateReply) == sizeof(fuse::FuseEntryOut) + sizeof(fuse::FuseOpenOut));

  CreateReply reply{};
  reply.entry = entry;
  reply.open.fh = fh;
  reply.open.open_flags = 0U;
  WriteStructReply(out_buf, hdr.unique, reply);
}

void FuseServer::HandleRead(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                            std::vector<uint8_t>& out_buf, size_t max_out_bytes) {
  fuse::FuseReadIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  // Acquire `state_mu_` only long enough to pin a reference to `OwnedFd`, then
  // run blocking `::pread` outside the lock so concurrent workers run in parallel
  // while `FUSE_RELEASE` cannot close the fd underneath us.
  std::shared_ptr<OwnedFd> owned_fd;
  {
    std::lock_guard<std::mutex> lock(state_mu_);
    const auto it = file_handles_.find(in.fh);
    if (it != file_handles_.end() && it->second.nodeid == hdr.nodeid) {
      owned_fd = it->second.fd;
    }
  }

  if (owned_fd == nullptr || owned_fd->fd < 0) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  // Cap payload to `kMaxReadBytes` alongside caller's `max_out_bytes` so an
  // untrusted guest passing huge `in.size` + `max_out_bytes` cannot trigger OOM.
  const size_t max_payload =
      std::min<size_t>(kMaxReadBytes, max_out_bytes - sizeof(fuse::FuseOutHeader));
  const size_t req_size = std::min<size_t>(in.size, max_payload);

  out_buf.resize(sizeof(fuse::FuseOutHeader) + req_size);
  uint8_t* const dst = out_buf.data() + sizeof(fuse::FuseOutHeader);

  size_t total = 0U;
  while (total < req_size) {
    const ssize_t n =
        ::pread(owned_fd->fd, dst + total, req_size - total, static_cast<off_t>(in.offset + total));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
      return;
    }
    if (n == 0) {
      break;  // EOF.
    }
    total += static_cast<size_t>(n);
  }

  fuse::FuseOutHeader out{};
  out.len = static_cast<uint32_t>(sizeof(fuse::FuseOutHeader) + total);
  out.error = 0;
  out.unique = hdr.unique;
  std::memcpy(out_buf.data(), &out, sizeof(out));
  out_buf.resize(sizeof(fuse::FuseOutHeader) + total);
}

void FuseServer::HandleWrite(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf) {
  if (cfg_.read_only) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  fuse::FuseWriteIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (body.size() - sizeof(fuse::FuseWriteIn) < in.size) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  // Acquire `state_mu_` solely to retain `OwnedFd`, releasing it before `::pwrite`.
  std::shared_ptr<OwnedFd> owned_fd;
  {
    std::lock_guard<std::mutex> lock(state_mu_);
    const auto it = file_handles_.find(in.fh);
    if (it != file_handles_.end() && it->second.nodeid == hdr.nodeid) {
      owned_fd = it->second.fd;
    }
  }

  if (owned_fd == nullptr || owned_fd->fd < 0) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  // Guard `off_t` addition against signed overflow before passing `in.offset + total`
  // to POSIX `::pwrite`.
  constexpr auto kMaxOff = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  if (in.offset > kMaxOff || static_cast<uint64_t>(in.size) > kMaxOff - in.offset) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEfbig);
    return;
  }

  const uint8_t* const src = body.data() + sizeof(fuse::FuseWriteIn);
  size_t total = 0U;
  while (total < in.size) {
    const ssize_t n =
        ::pwrite(owned_fd->fd, src + total, in.size - total, static_cast<off_t>(in.offset + total));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
      return;
    }
    if (n == 0) {
      if (total == 0U) {
        WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEio);
        return;
      }
      break;
    }
    total += static_cast<size_t>(n);
  }

  fuse::FuseWriteOut out{};
  out.size = static_cast<uint32_t>(total);
  WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleFlush(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf) {
  fuse::FuseFlushIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const auto it = file_handles_.find(in.fh);
  if (it == file_handles_.end() || it->second.nodeid != hdr.nodeid) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleRelease(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf) {
  fuse::FuseReleaseIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const auto it = file_handles_.find(in.fh);
  if (it == file_handles_.end() || it->second.nodeid != hdr.nodeid) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  // Erasing the map entry drops the server's reference to `OwnedFd`; the POSIX
  // fd closes automatically as soon as any concurrent `READ`/`WRITE`/`FSYNC`
  // releases its own `shared_ptr`.
  file_handles_.erase(it);
  WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleFsync(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                             std::vector<uint8_t>& out_buf, bool is_dir) {
  fuse::FuseFsyncIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  std::shared_ptr<OwnedFd> owned_fd;
  {
    std::lock_guard<std::mutex> lock(state_mu_);
    if (is_dir) {
      const auto it = dir_handles_.find(in.fh);
      if (it != dir_handles_.end() && it->second.nodeid == hdr.nodeid) {
        owned_fd = it->second.dir_fd;
      }
    } else {
      const auto it = file_handles_.find(in.fh);
      if (it != file_handles_.end() && it->second.nodeid == hdr.nodeid) {
        owned_fd = it->second.fd;
      }
    }
  }

  if (owned_fd == nullptr || owned_fd->fd < 0) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  while (::fsync(owned_fd->fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleOpendir(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf) {
  if (file_handles_.size() + dir_handles_.size() >= limits_.max_open_handles) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEmfile);
    return;
  }

  int32_t dir_err = 0;
  InodeEntry* const inode = FindDirInode(hdr.nodeid, dir_err);
  if (inode == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, dir_err);
    return;
  }

  if (total_dir_snapshot_bytes_ >= limits_.max_total_dir_snapshot_bytes) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnomem);
    return;
  }

  // Duplicate `dir_fd` twice: one consumed by `fdopendir` to snapshot entries
  // deterministically, and one retained for `FUSE_FSYNCDIR`.
  const int scan_fd = ::fcntl(inode->dir_fd, F_DUPFD_CLOEXEC, 0);
  if (scan_fd < 0) {
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  const int keep_fd = ::fcntl(inode->dir_fd, F_DUPFD_CLOEXEC, 0);
  if (keep_fd < 0) {
    const int saved_errno = errno;
    ::close(scan_fd);
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
    return;
  }

  ::lseek(scan_fd, 0, SEEK_SET);
  DIR* const dir = ::fdopendir(scan_fd);
  if (dir == nullptr) {
    const int saved_errno = errno;
    ::close(scan_fd);
    ::close(keep_fd);
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(saved_errno));
    return;
  }

  DirHandle handle{};
  handle.dir_fd = std::make_shared<OwnedFd>(keep_fd);
  handle.nodeid = inode->nodeid;

  while (true) {
    errno = 0;
    struct dirent* const de = ::readdir(dir);
    if (de == nullptr) {
      break;
    }

    const std::string_view entry_name(de->d_name);
    const size_t entry_bytes = sizeof(DirSnapEntry) + entry_name.size();
    const size_t used_bytes = total_dir_snapshot_bytes_ + handle.snapshot_bytes;
    if (used_bytes >= limits_.max_total_dir_snapshot_bytes ||
        entry_bytes > limits_.max_total_dir_snapshot_bytes - used_bytes) {
      ::closedir(dir);
      WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnomem);
      return;
    }

    const bool is_dot_entry = (entry_name == "." || entry_name == "..");
    uint32_t d_type = fuse::kLinuxDtUnknown;
    uint64_t host_ino = static_cast<uint64_t>(de->d_ino);

    if (is_dot_entry) {
      // Never call `fstatat` on `.` or `..` (which would escape `root_fd_` on
      // `DT_UNKNOWN` filesystems), and confine root `.`/`..` `ino` to `kRootNodeId`.
      d_type = fuse::kLinuxDtDir;
      if (inode->nodeid == fuse::kRootNodeId) {
        host_ino = fuse::kRootNodeId;
      }
    } else {
      d_type = HostDirentTypeToLinux(de->d_type);
      if (d_type == fuse::kLinuxDtUnknown) {
        struct stat st{};
        if (::fstatat(inode->dir_fd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
          d_type = fuse::HostModeToLinuxDType(st.st_mode);
        }
      }
    }

    handle.entries.push_back(DirSnapEntry{std::string(entry_name), host_ino, d_type});
    handle.snapshot_bytes += entry_bytes;
  }
  ::closedir(dir);

  total_dir_snapshot_bytes_ += handle.snapshot_bytes;
  const uint64_t fh = next_fh_++;
  dir_handles_.emplace(fh, std::move(handle));

  fuse::FuseOpenOut out{};
  out.fh = fh;
  out.open_flags = 0U;
  WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleReaddir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                               std::vector<uint8_t>& out_buf, size_t max_out_bytes, bool plus) {
  fuse::FuseReadIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const auto it = dir_handles_.find(in.fh);
  if (it == dir_handles_.end() || it->second.nodeid != hdr.nodeid) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  // Cap directory payload to `kMaxReadBytes` alongside `in.size` and `max_out_bytes`.
  const size_t max_payload = std::min<size_t>(
      {static_cast<size_t>(in.size), max_out_bytes - sizeof(fuse::FuseOutHeader), kMaxReadBytes});
  std::vector<uint8_t> payload;
  payload.reserve(std::min<size_t>(max_payload, 4096U));

  const auto& entries = it->second.entries;
  const uint64_t dir_nodeid = it->second.nodeid;

  for (size_t idx = static_cast<size_t>(in.offset); idx < entries.size(); ++idx) {
    const DirSnapEntry& item = entries[idx];
    const size_t hdr_size = plus ? sizeof(fuse::FuseDirentplus) : sizeof(fuse::FuseDirent);
    const size_t record_size = fuse::DirentAlign(hdr_size + item.name.size());

    // Check buffer fit BEFORE doing any `READDIRPLUS` lookup so we never leak
    // an `nlookup` reference count for a truncated entry.
    if (record_size > max_payload - payload.size()) {
      break;
    }

    if (plus) {
      fuse::FuseDirentplus dp{};
      dp.dirent.off = static_cast<uint64_t>(idx + 1U);
      dp.dirent.namelen = static_cast<uint32_t>(item.name.size());
      dp.dirent.type = item.d_type;

      if (item.name == "." || item.name == "..") {
        // Per Linux FUSE `READDIRPLUS` contract, `.` and `..` carry `nodeid = 0`
        // and must NOT increment `nlookup`.
        dp.entry_out.nodeid = 0ULL;
        dp.dirent.ino = item.host_ino;
      } else {
        const int32_t err = LookupOrInsertChild(dir_nodeid, item.name, dp.entry_out);
        if (err == -fuse::kLinuxEmfile || err == -fuse::kLinuxEnomem) {
          // Standard Linux FUSE `READDIRPLUS` fallback when inode/dir_fd caps
          // saturate: emit `entry_out.nodeid = 0` so entries remain visible and
          // the kernel issues `FUSE_LOOKUP` on demand without inflating `nlookup`.
          dp.entry_out = fuse::FuseEntryOut{};
          dp.entry_out.nodeid = 0ULL;
          dp.dirent.ino = item.host_ino;
        } else if (err != 0) {
          // Skip entries deleted concurrently since `OPENDIR`.
          continue;
        } else {
          dp.dirent.ino = dp.entry_out.nodeid;
        }
      }

      const size_t base = payload.size();
      payload.resize(base + record_size, 0U);
      std::memcpy(payload.data() + base, &dp, sizeof(dp));
      std::memcpy(payload.data() + base + sizeof(dp), item.name.data(), item.name.size());
    } else {
      fuse::FuseDirent de{};
      de.ino = item.host_ino;
      de.off = static_cast<uint64_t>(idx + 1U);
      de.namelen = static_cast<uint32_t>(item.name.size());
      de.type = item.d_type;

      const size_t base = payload.size();
      payload.resize(base + record_size, 0U);
      std::memcpy(payload.data() + base, &de, sizeof(de));
      std::memcpy(payload.data() + base + sizeof(de), item.name.data(), item.name.size());
    }
  }

  WritePayloadReply(out_buf, hdr.unique, payload);
}

void FuseServer::HandleReleasedir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                                  std::vector<uint8_t>& out_buf) {
  fuse::FuseReleaseIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  const auto it = dir_handles_.find(in.fh);
  if (it == dir_handles_.end() || it->second.nodeid != hdr.nodeid) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEbadf);
    return;
  }

  total_dir_snapshot_bytes_ = (it->second.snapshot_bytes <= total_dir_snapshot_bytes_)
                                  ? (total_dir_snapshot_bytes_ - it->second.snapshot_bytes)
                                  : 0U;
  dir_handles_.erase(it);
  WriteErrorReply(out_buf, hdr.unique, 0);
}

void FuseServer::HandleStatfs(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf) {
  struct statvfs st{};
  if (::fstatvfs(root_fd_, &st) != 0) {
    WriteErrorReply(out_buf, hdr.unique, fuse::HostErrnoToLinux(errno));
    return;
  }

  fuse::FuseStatfsOut out{};
  out.st.blocks = static_cast<uint64_t>(st.f_blocks);
  out.st.bfree = static_cast<uint64_t>(st.f_bfree);
  out.st.bavail = static_cast<uint64_t>(st.f_bavail);
  out.st.files = static_cast<uint64_t>(st.f_files);
  out.st.ffree = static_cast<uint64_t>(st.f_ffree);
  out.st.bsize = (st.f_bsize > 0) ? static_cast<uint32_t>(st.f_bsize) : 4096U;
  out.st.namelen = (st.f_namemax > 0) ? static_cast<uint32_t>(st.f_namemax) : 255U;
  out.st.frsize = (st.f_frsize > 0) ? static_cast<uint32_t>(st.f_frsize) : out.st.bsize;
  WriteStructReply(out_buf, hdr.unique, out);
}

void FuseServer::HandleAccess(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                              std::vector<uint8_t>& out_buf) {
  fuse::FuseAccessIn in{};
  if (!ReadPod(body, 0U, in)) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEinval);
    return;
  }

  if (FindInode(hdr.nodeid) == nullptr) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxEnoent);
    return;
  }

  // Linux `W_OK == 2`.
  if (cfg_.read_only && (in.mask & 2U) != 0U) {
    WriteErrorReply(out_buf, hdr.unique, -fuse::kLinuxErofs);
    return;
  }

  WriteErrorReply(out_buf, hdr.unique, 0);
}

}  // namespace prism
