#pragma once

// =============================================================================
// fs/fuse_protocol.hpp — Linux FUSE v7.31 Wire Protocol Structs & Constants
// =============================================================================
//
// Defines the exact little-endian binary ABI exchanged between the Linux 6.12
// `virtiofs` / `fuse` kernel driver and our embedded `FuseServer`, matching
// `include/uapi/linux/fuse.h` (protocol version 7.31).
//
// All structures carry compile-time `static_assert(sizeof(...))` checks to
// guarantee exact layout compatibility across macOS ARM64 and Linux hosts.
// =============================================================================

#include <cstddef>
#include <cstdint>

namespace prism::fuse {

// Negotiated FUSE protocol version (Linux 6.12 cleanly negotiates down to 7.31).
inline constexpr uint32_t kKernelVersion = 7U;
inline constexpr uint32_t kKernelMinorVersion = 31U;

// Root inode identifier permanently bound to the exported host directory.
inline constexpr uint64_t kRootNodeId = 1ULL;

// VirtIO-fs configuration space limits (VirtIO 1.2 §5.11.4).
inline constexpr size_t kMaxTagLength = 36U;

// Default data transfer ceilings advertised in `FUSE_INIT`.
inline constexpr uint32_t kMaxWriteBytes = 131'072U;      // 128 KiB per request.
inline constexpr uint32_t kMaxReadaheadBytes = 131'072U;  // 128 KiB readahead.
inline constexpr uint16_t kMaxPages = 32U;                // 32 * 4 KiB = 128 KiB.
inline constexpr uint16_t kMaxBackground = 16U;
inline constexpr uint16_t kCongestionThreshold = 12U;

// FUSE opcodes (`enum fuse_opcode` in `include/uapi/linux/fuse.h`).
inline constexpr uint32_t kOpLookup = 1U;
inline constexpr uint32_t kOpForget = 2U;
inline constexpr uint32_t kOpGetattr = 3U;
inline constexpr uint32_t kOpSetattr = 4U;
inline constexpr uint32_t kOpReadlink = 5U;
inline constexpr uint32_t kOpSymlink = 6U;
inline constexpr uint32_t kOpMknod = 8U;
inline constexpr uint32_t kOpMkdir = 9U;
inline constexpr uint32_t kOpUnlink = 10U;
inline constexpr uint32_t kOpRmdir = 11U;
inline constexpr uint32_t kOpRename = 12U;
inline constexpr uint32_t kOpLink = 13U;
inline constexpr uint32_t kOpOpen = 14U;
inline constexpr uint32_t kOpRead = 15U;
inline constexpr uint32_t kOpWrite = 16U;
inline constexpr uint32_t kOpStatfs = 17U;
inline constexpr uint32_t kOpRelease = 18U;
inline constexpr uint32_t kOpFsync = 20U;
inline constexpr uint32_t kOpSetxattr = 21U;
inline constexpr uint32_t kOpGetxattr = 22U;
inline constexpr uint32_t kOpListxattr = 23U;
inline constexpr uint32_t kOpRemovexattr = 24U;
inline constexpr uint32_t kOpFlush = 25U;
inline constexpr uint32_t kOpInit = 26U;
inline constexpr uint32_t kOpOpendir = 27U;
inline constexpr uint32_t kOpReaddir = 28U;
inline constexpr uint32_t kOpReleasedir = 29U;
inline constexpr uint32_t kOpFsyncdir = 30U;
inline constexpr uint32_t kOpGetlk = 31U;
inline constexpr uint32_t kOpSetlk = 32U;
inline constexpr uint32_t kOpSetlkw = 33U;
inline constexpr uint32_t kOpAccess = 34U;
inline constexpr uint32_t kOpCreate = 35U;
inline constexpr uint32_t kOpInterrupt = 36U;
inline constexpr uint32_t kOpBmap = 37U;
inline constexpr uint32_t kOpDestroy = 38U;
inline constexpr uint32_t kOpIoctl = 39U;
inline constexpr uint32_t kOpPoll = 40U;
inline constexpr uint32_t kOpBatchForget = 42U;
inline constexpr uint32_t kOpFallocate = 43U;
inline constexpr uint32_t kOpReaddirplus = 44U;
inline constexpr uint32_t kOpRename2 = 45U;
inline constexpr uint32_t kOpLseek = 46U;
inline constexpr uint32_t kOpCopyFileRange = 47U;
inline constexpr uint32_t kOpSetupMapping = 48U;
inline constexpr uint32_t kOpRemoveMapping = 49U;
inline constexpr uint32_t kOpSyncfs = 50U;

// `FUSE_INIT` capability flags.
inline constexpr uint32_t kInitAsyncRead = 1U << 0;
inline constexpr uint32_t kInitAtomicOTrunc = 1U << 3;
inline constexpr uint32_t kInitBigWrites = 1U << 5;
inline constexpr uint32_t kInitDoReaddirplus = 1U << 13;
inline constexpr uint32_t kInitReaddirplusAuto = 1U << 14;
inline constexpr uint32_t kInitMaxPages = 1U << 22;

// `FUSE_GETATTR` input flags.
inline constexpr uint32_t kGetattrFh = 1U << 0;

// `FUSE_SETATTR` validity bitmask (`FATTR_*`).
inline constexpr uint32_t kFattrMode = 1U << 0;
inline constexpr uint32_t kFattrUid = 1U << 1;
inline constexpr uint32_t kFattrGid = 1U << 2;
inline constexpr uint32_t kFattrSize = 1U << 3;
inline constexpr uint32_t kFattrAtime = 1U << 4;
inline constexpr uint32_t kFattrMtime = 1U << 5;
inline constexpr uint32_t kFattrFh = 1U << 6;
inline constexpr uint32_t kFattrAtimeNow = 1U << 7;
inline constexpr uint32_t kFattrMtimeNow = 1U << 8;
inline constexpr uint32_t kFattrCtime = 1U << 10;

// `FUSE_RENAME2` Linux flags (`include/uapi/linux/fs.h`).
inline constexpr uint32_t kRenameNoReplace = 1U << 0;

// 8-byte alignment helper required for `fuse_dirent` / `fuse_direntplus` records.
constexpr size_t DirentAlign(size_t bytes) noexcept {
  return (bytes + 7U) & ~size_t{7U};
}

// =============================================================================
// Common Request / Response Headers & Attribute Structures
// =============================================================================

struct FuseInHeader {
  uint32_t len = 0U;
  uint32_t opcode = 0U;
  uint64_t unique = 0ULL;
  uint64_t nodeid = 0ULL;
  uint32_t uid = 0U;
  uint32_t gid = 0U;
  uint32_t pid = 0U;
  uint16_t total_extlen = 0U;
  uint16_t padding = 0U;
};
static_assert(sizeof(FuseInHeader) == 40U);

struct FuseOutHeader {
  uint32_t len = 0U;
  int32_t error = 0;  // 0 on success, negative Linux errno on failure.
  uint64_t unique = 0ULL;
};
static_assert(sizeof(FuseOutHeader) == 16U);

struct FuseAttr {
  uint64_t ino = 0ULL;
  uint64_t size = 0ULL;
  uint64_t blocks = 0ULL;
  uint64_t atime = 0ULL;
  uint64_t mtime = 0ULL;
  uint64_t ctime = 0ULL;
  uint32_t atimensec = 0U;
  uint32_t mtimensec = 0U;
  uint32_t ctimensec = 0U;
  uint32_t mode = 0U;
  uint32_t nlink = 0U;
  uint32_t uid = 0U;
  uint32_t gid = 0U;
  uint32_t rdev = 0U;
  uint32_t blksize = 0U;
  uint32_t flags = 0U;
};
static_assert(sizeof(FuseAttr) == 88U);

struct FuseEntryOut {
  uint64_t nodeid = 0ULL;
  uint64_t generation = 0ULL;
  uint64_t entry_valid = 0ULL;
  uint64_t attr_valid = 0ULL;
  uint32_t entry_valid_nsec = 0U;
  uint32_t attr_valid_nsec = 0U;
  FuseAttr attr{};
};
static_assert(sizeof(FuseEntryOut) == 128U);

struct FuseAttrOut {
  uint64_t attr_valid = 0ULL;
  uint32_t attr_valid_nsec = 0U;
  uint32_t dummy = 0U;
  FuseAttr attr{};
};
static_assert(sizeof(FuseAttrOut) == 104U);

// =============================================================================
// Per-Opcode Input & Output Payloads
// =============================================================================

struct FuseInitIn {
  uint32_t major = 0U;
  uint32_t minor = 0U;
  uint32_t max_readahead = 0U;
  uint32_t flags = 0U;
};
static_assert(sizeof(FuseInitIn) == 16U);

struct FuseInitOut {
  uint32_t major = 0U;
  uint32_t minor = 0U;
  uint32_t max_readahead = 0U;
  uint32_t flags = 0U;
  uint16_t max_background = 0U;
  uint16_t congestion_threshold = 0U;
  uint32_t max_write = 0U;
  uint32_t time_gran = 0U;
  uint16_t max_pages = 0U;
  uint16_t map_alignment = 0U;
  uint32_t unused[8] = {};
};
static_assert(sizeof(FuseInitOut) == 64U);

struct FuseForgetIn {
  uint64_t nlookup = 0ULL;
};
static_assert(sizeof(FuseForgetIn) == 8U);

struct FuseBatchForgetIn {
  uint32_t count = 0U;
  uint32_t dummy = 0U;
};
static_assert(sizeof(FuseBatchForgetIn) == 8U);

struct FuseForgetOne {
  uint64_t nodeid = 0ULL;
  uint64_t nlookup = 0ULL;
};
static_assert(sizeof(FuseForgetOne) == 16U);

struct FuseGetattrIn {
  uint32_t getattr_flags = 0U;
  uint32_t dummy = 0U;
  uint64_t fh = 0ULL;
};
static_assert(sizeof(FuseGetattrIn) == 16U);

struct FuseSetattrIn {
  uint32_t valid = 0U;
  uint32_t padding = 0U;
  uint64_t fh = 0ULL;
  uint64_t size = 0ULL;
  uint64_t lock_owner = 0ULL;
  uint64_t atime = 0ULL;
  uint64_t mtime = 0ULL;
  uint64_t ctime = 0ULL;
  uint32_t atimensec = 0U;
  uint32_t mtimensec = 0U;
  uint32_t ctimensec = 0U;
  uint32_t mode = 0U;
  uint32_t unused4 = 0U;
  uint32_t uid = 0U;
  uint32_t gid = 0U;
  uint32_t unused5 = 0U;
};
static_assert(sizeof(FuseSetattrIn) == 88U);

struct FuseMknodIn {
  uint32_t mode = 0U;
  uint32_t rdev = 0U;
  uint32_t umask = 0U;
  uint32_t padding = 0U;
};
static_assert(sizeof(FuseMknodIn) == 16U);

struct FuseMkdirIn {
  uint32_t mode = 0U;
  uint32_t umask = 0U;
};
static_assert(sizeof(FuseMkdirIn) == 8U);

struct FuseRenameIn {
  uint64_t newdir = 0ULL;
};
static_assert(sizeof(FuseRenameIn) == 8U);

struct FuseRename2In {
  uint64_t newdir = 0ULL;
  uint32_t flags = 0U;
  uint32_t padding = 0U;
};
static_assert(sizeof(FuseRename2In) == 16U);

struct FuseLinkIn {
  uint64_t oldnodeid = 0ULL;
};
static_assert(sizeof(FuseLinkIn) == 8U);

struct FuseOpenIn {
  uint32_t flags = 0U;
  uint32_t open_flags = 0U;
};
static_assert(sizeof(FuseOpenIn) == 8U);

struct FuseOpenOut {
  uint64_t fh = 0ULL;
  uint32_t open_flags = 0U;
  uint32_t padding = 0U;
};
static_assert(sizeof(FuseOpenOut) == 16U);

struct FuseCreateIn {
  uint32_t flags = 0U;
  uint32_t mode = 0U;
  uint32_t umask = 0U;
  uint32_t open_flags = 0U;
};
static_assert(sizeof(FuseCreateIn) == 16U);

struct FuseReadIn {
  uint64_t fh = 0ULL;
  uint64_t offset = 0ULL;
  uint32_t size = 0U;
  uint32_t read_flags = 0U;
  uint64_t lock_owner = 0ULL;
  uint32_t flags = 0U;
  uint32_t padding = 0U;
};
static_assert(sizeof(FuseReadIn) == 40U);

struct FuseWriteIn {
  uint64_t fh = 0ULL;
  uint64_t offset = 0ULL;
  uint32_t size = 0U;
  uint32_t write_flags = 0U;
  uint64_t lock_owner = 0ULL;
  uint32_t flags = 0U;
  uint32_t padding = 0U;
};
static_assert(sizeof(FuseWriteIn) == 40U);

struct FuseWriteOut {
  uint32_t size = 0U;
  uint32_t padding = 0U;
};
static_assert(sizeof(FuseWriteOut) == 8U);

struct FuseReleaseIn {
  uint64_t fh = 0ULL;
  uint32_t flags = 0U;
  uint32_t release_flags = 0U;
  uint64_t lock_owner = 0ULL;
};
static_assert(sizeof(FuseReleaseIn) == 24U);

struct FuseFlushIn {
  uint64_t fh = 0ULL;
  uint32_t unused = 0U;
  uint32_t padding = 0U;
  uint64_t lock_owner = 0ULL;
};
static_assert(sizeof(FuseFlushIn) == 24U);

struct FuseFsyncIn {
  uint64_t fh = 0ULL;
  uint32_t fsync_flags = 0U;
  uint32_t padding = 0U;
};
static_assert(sizeof(FuseFsyncIn) == 16U);

struct FuseAccessIn {
  uint32_t mask = 0U;
  uint32_t padding = 0U;
};
static_assert(sizeof(FuseAccessIn) == 8U);

struct FuseDirent {
  uint64_t ino = 0ULL;
  uint64_t off = 0ULL;
  uint32_t namelen = 0U;
  uint32_t type = 0U;
};
static_assert(sizeof(FuseDirent) == 24U);

struct FuseDirentplus {
  FuseEntryOut entry_out{};
  FuseDirent dirent{};
};
static_assert(sizeof(FuseDirentplus) == 152U);

struct FuseKstatfs {
  uint64_t blocks = 0ULL;
  uint64_t bfree = 0ULL;
  uint64_t bavail = 0ULL;
  uint64_t files = 0ULL;
  uint64_t ffree = 0ULL;
  uint32_t bsize = 0U;
  uint32_t namelen = 0U;
  uint32_t frsize = 0U;
  uint32_t padding = 0U;
  uint32_t spare[6] = {};
};
static_assert(sizeof(FuseKstatfs) == 80U);

struct FuseStatfsOut {
  FuseKstatfs st{};
};
static_assert(sizeof(FuseStatfsOut) == 80U);

}  // namespace prism::fuse
