#pragma once

// =============================================================================
// fs/fuse_server.hpp — Sandboxed Cross-Platform FUSE v7.31 Filesystem Server
// =============================================================================
//
// Implements a rootless, self-contained FUSE v7.31 protocol engine anchored to
// a single host directory (`root_fd_`) with zero external dependencies (no
// `libfuse`, `macFUSE`, or `vhost-user`).
//
// SECURITY & CONFINEMENT INVARIANTS:
//   1. `kRootNodeId` (`1`) holds an `O_RDONLY | O_DIRECTORY | O_CLOEXEC` fd for
//      the exported host directory.
//   2. Every child directory inode holds an open `dir_fd` obtained strictly via
//      `openat(parent.dir_fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`.
//   3. Every non-directory inode (regular file, symlink, etc.) is accessed only
//      by `{parent_dir_fd, validated_single_component_name}` with `O_NOFOLLOW` /
//      `AT_SYMLINK_NOFOLLOW`, rejecting empty names, `.`, `..`, NUL, and `/`.
//   4. Open file handles (`fh`) own independent POSIX fds so open-then-unlink
//      and `FORGET`-before-`RELEASE` follow standard POSIX semantics.
//   5. Read-only shares (`ShareConfig::read_only == true`) reject every mutating
//      request with `-EROFS` before touching the host filesystem.
//
// Decoupled from `VirtioFsBackend` so the transport layer can later move from
// synchronous `OnQueueNotify` dispatch to an async worker pool without changing
// FUSE protocol or sandbox code.
// =============================================================================

#include <sys/stat.h>
#include <sys/types.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/status.hpp"
#include "fs/fuse_protocol.hpp"
#include "fs/share_config.hpp"

namespace prism {

// Configurable resource caps protecting the host against guest FUSE inode,
// descriptor, and directory-snapshot exhaustion.
struct FuseServerLimits {
  size_t max_open_handles = 1024U;
  size_t max_open_dir_inodes = 1024U;
  size_t max_live_inodes = 65536U;
  size_t max_total_dir_snapshot_bytes = 16U * 1024U * 1024U;
};

// Stateful FUSE v7.31 request processor confined to one host directory.
class FuseServer {
 public:
  // Soft cap on simultaneously open guest file + directory handles.
  static constexpr size_t kMaxOpenHandles = 1024U;

  // Hard cap on a single `FUSE_READ` / `FUSE_READDIR` payload so an untrusted
  // guest cannot trigger a multi-gigabyte host allocation via `in.size` or
  // `max_out_bytes`.
  static constexpr size_t kMaxReadBytes = 256U * 1024U;

  // Opens `cfg.host_path` as the immutable sandbox root and constructs a server.
  static Result<std::unique_ptr<FuseServer>> Create(ShareConfig cfg, FuseServerLimits limits = {});

  ~FuseServer();

  FuseServer(const FuseServer&) = delete;
  FuseServer& operator=(const FuseServer&) = delete;

  // Processes one serialized FUSE request (`in_bytes`) and writes the binary
  // response (including `FuseOutHeader`) into `out_buf` (capped at `max_out_bytes`).
  //
  // Requests with no FUSE reply (`FUSE_FORGET`, `FUSE_BATCH_FORGET`) clear
  // `out_buf` so the caller completes the virtqueue chain with `bytes_written = 0`.
  void HandleRequest(std::span<const uint8_t> in_bytes, std::vector<uint8_t>& out_buf,
                     size_t max_out_bytes);

  // Closes all guest-opened file/dir handles and resets the inode table back to
  // only `kRootNodeId` (preserving `root_fd_` for post-reboot remounts).
  void Reset();

  const ShareConfig& Config() const noexcept { return cfg_; }
  const FuseServerLimits& Limits() const noexcept { return limits_; }
  bool IsInitialized() const noexcept;

  // Inspection helpers for deterministic unit testing (thread-safe).
  size_t LiveInodeCount() const noexcept;
  size_t OpenFileHandleCount() const noexcept;
  size_t OpenDirHandleCount() const noexcept;

 private:
  // Reference-counted POSIX file descriptor closed automatically when the last
  // handle-table reference and every in-flight lock-free `READ`/`WRITE`/`FSYNC`
  // operation finish with it.
  struct OwnedFd {
    int fd = -1;

    explicit OwnedFd(int f) noexcept : fd(f) {}
    ~OwnedFd();

    OwnedFd(const OwnedFd&) = delete;
    OwnedFd& operator=(const OwnedFd&) = delete;
  };
  struct HostInoKey {
    dev_t dev = 0;
    ino_t ino = 0;

    bool operator==(const HostInoKey&) const noexcept = default;
  };

  struct HostInoKeyHash {
    size_t operator()(const HostInoKey& key) const noexcept {
      const auto h1 = static_cast<uint64_t>(key.dev);
      const auto h2 = static_cast<uint64_t>(key.ino);
      return static_cast<size_t>(h1 * 0x9E3779B97F4A7C15ULL ^ (h2 + 0x9E3779B97F4A7C15ULL));
    }
  };

  struct ParentLink {
    uint64_t parent_id = 0ULL;
    std::string name;

    bool operator==(const ParentLink&) const noexcept = default;
  };

  struct InodeEntry {
    uint64_t nodeid = 0ULL;
    HostInoKey host_key{};
    bool is_dir = false;
    int dir_fd = -1;                // Owned fd (`>= 0`) iff `is_dir == true`.
    std::vector<ParentLink> links;  // Live `(parent_id, name)` anchors for non-dir nodes.
    uint64_t nlookup = 0ULL;
  };

  struct FileHandle {
    std::shared_ptr<OwnedFd> fd;
    uint64_t nodeid = 0ULL;

    int RawFd() const noexcept { return (fd != nullptr) ? fd->fd : -1; }
  };

  struct DirSnapEntry {
    std::string name;
    uint64_t host_ino = 0ULL;
    uint32_t d_type = 0U;
  };

  struct DirHandle {
    std::shared_ptr<OwnedFd> dir_fd;  // Duplicated dir fd used for `FUSE_FSYNCDIR`.
    uint64_t nodeid = 0ULL;
    std::vector<DirSnapEntry> entries;
    size_t snapshot_bytes = 0U;

    int RawFd() const noexcept { return (dir_fd != nullptr) ? dir_fd->fd : -1; }
  };

  FuseServer(ShareConfig cfg, FuseServerLimits limits, int root_fd, HostInoKey root_key);
  void ResetLocked();

  // Path, capacity & lookup helpers.
  static bool IsValidSingleComponent(std::string_view name) noexcept;
  int32_t CheckNewInodeCapacity(bool is_dir) const noexcept;
  bool IsReusableCachedInode(const struct stat& st) const noexcept;
  static int RenameNoReplaceAt(int old_dirfd, const char* old_name, int new_dirfd,
                               const char* new_name) noexcept;
  InodeEntry* FindInode(uint64_t nodeid) noexcept;
  InodeEntry* FindDirInode(uint64_t nodeid, int32_t& out_err) noexcept;
  bool ResolveNonDirAnchor(const InodeEntry& inode, int& out_parent_fd,
                           std::string& out_name) const;
  int FindOpenFdForNode(uint64_t nodeid) const noexcept;
  int32_t StatInode(const InodeEntry& inode, uint64_t fh, bool use_fh, struct stat& out_st) const;
  int32_t LookupOrInsertChild(uint64_t parent_id, std::string_view name,
                              fuse::FuseEntryOut& out_entry);
  void DetachChildLink(uint64_t parent_id, std::string_view name);
  void MoveChildLink(uint64_t old_parent_id, std::string_view old_name, uint64_t new_parent_id,
                     std::string_view new_name);
  void DecrementLookup(uint64_t nodeid, uint64_t nlookup);

  // Response builders.
  static void WriteErrorReply(std::vector<uint8_t>& out_buf, uint64_t unique, int32_t linux_err);
  static void WritePayloadReply(std::vector<uint8_t>& out_buf, uint64_t unique,
                                std::span<const uint8_t> payload);
  template <typename T>
  static void WriteStructReply(std::vector<uint8_t>& out_buf, uint64_t unique, const T& body);

  // Per-opcode handlers.
  void HandleInit(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                  std::vector<uint8_t>& out_buf);
  void HandleLookup(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                    std::vector<uint8_t>& out_buf);
  void HandleForget(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body);
  void HandleBatchForget(std::span<const uint8_t> body);
  void HandleGetattr(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                     std::vector<uint8_t>& out_buf);
  void HandleSetattr(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                     std::vector<uint8_t>& out_buf);
  void HandleReadlink(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf,
                      size_t max_out_bytes);
  void HandleSymlink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                     std::vector<uint8_t>& out_buf);
  void HandleMknod(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                   std::vector<uint8_t>& out_buf);
  void HandleMkdir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                   std::vector<uint8_t>& out_buf);
  void HandleUnlink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                    std::vector<uint8_t>& out_buf, bool is_rmdir);
  void HandleRename(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                    std::vector<uint8_t>& out_buf, bool is_rename2);
  void HandleLink(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                  std::vector<uint8_t>& out_buf);
  void HandleOpen(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                  std::vector<uint8_t>& out_buf);
  void HandleCreate(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                    std::vector<uint8_t>& out_buf);
  void HandleRead(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                  std::vector<uint8_t>& out_buf, size_t max_out_bytes);
  void HandleWrite(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                   std::vector<uint8_t>& out_buf);
  void HandleFlush(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                   std::vector<uint8_t>& out_buf);
  void HandleRelease(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                     std::vector<uint8_t>& out_buf);
  void HandleFsync(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                   std::vector<uint8_t>& out_buf, bool is_dir);
  void HandleOpendir(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf);
  void HandleReaddir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                     std::vector<uint8_t>& out_buf, size_t max_out_bytes, bool plus);
  void HandleReleasedir(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                        std::vector<uint8_t>& out_buf);
  void HandleStatfs(const fuse::FuseInHeader& hdr, std::vector<uint8_t>& out_buf);
  void HandleAccess(const fuse::FuseInHeader& hdr, std::span<const uint8_t> body,
                    std::vector<uint8_t>& out_buf);

  ShareConfig cfg_;
  FuseServerLimits limits_{};
  int root_fd_ = -1;
  HostInoKey root_key_{};

  // Protects inode/handle tables and metadata state. Data-path opcodes (`READ`,
  // `WRITE`, `FSYNC`, `FSYNCDIR`) acquire `state_mu_` solely to fetch a
  // `std::shared_ptr<OwnedFd>` and then release it before invoking blocking
  // POSIX I/O syscalls so multiple `AsyncIoPool` workers run in parallel.
  mutable std::mutex state_mu_;
  bool initialized_ = false;
  uint64_t next_nodeid_ = 2ULL;
  uint64_t next_fh_ = 1ULL;

  std::unordered_map<uint64_t, InodeEntry> inodes_;
  std::unordered_map<HostInoKey, uint64_t, HostInoKeyHash> host_ino_to_nodeid_;
  std::unordered_map<uint64_t, FileHandle> file_handles_;
  std::unordered_map<uint64_t, DirHandle> dir_handles_;
  size_t open_dir_inodes_ = 0U;
  size_t total_dir_snapshot_bytes_ = 0U;
};

}  // namespace prism
