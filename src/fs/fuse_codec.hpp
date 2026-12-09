#pragma once

// =============================================================================
// fs/fuse_codec.hpp — Stateless FUSE v7.31 Wire Framing & Dirent Packing
// =============================================================================
//
// Encapsulates binary request parsing (`ParseInHeader`, `ReadPod`,
// `ExtractCString`), reply serialization (`WriteErrorReply`,
// `WritePayloadReply`, `WriteStructReply`), 8-byte aligned directory entry
// packing (`AppendDirent`, `AppendDirentplus`), and host `dirent::d_type`
// translation (`HostDirentTypeToLinux`, keeping `<dirent.h>` confined to the
// `.cpp` translation unit).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include "fs/fuse_protocol.hpp"

namespace prism::fuse_codec {

// Safely copies a trivially-copyable FUSE structure from `buf` starting at
// `offset`. Returns `false` if `offset` or `sizeof(T)` exceeds `buf.size()`.
template <typename T>
bool ReadPod(std::span<const uint8_t> buf, size_t offset, T& out) noexcept {
  static_assert(std::is_trivially_copyable_v<T>, "ReadPod requires a trivially-copyable type");
  if (offset > buf.size() || buf.size() - offset < sizeof(T)) {
    return false;
  }

  std::memcpy(&out, buf.data() + offset, sizeof(T));
  return true;
}

// Extracts a NUL-terminated string starting at `offset` inside `buf` and
// advances `offset` immediately past the terminating NUL byte.
bool ExtractCString(std::span<const uint8_t> buf, size_t& offset, std::string_view& out) noexcept;

// Parses the leading `FuseInHeader` from `in_bytes`, validates `hdr.len`, and
// returns the trailing request body span in `out_body`.
//
// Even when validation fails after `ReadPod` succeeds, `out_hdr` retains the
// decoded header fields (notably `unique`) so callers can emit `-EINVAL` with
// the matching request ID.
bool ParseInHeader(std::span<const uint8_t> in_bytes, fuse::FuseInHeader& out_hdr,
                   std::span<const uint8_t>& out_body) noexcept;

// Writes a header-only `FuseOutHeader` reply carrying `linux_err` (`0` for
// success or a negative Linux errno).
void WriteErrorReply(std::vector<uint8_t>& out_buf, uint64_t unique, int32_t linux_err);

// Writes a successful `FuseOutHeader` followed by raw `payload` bytes.
void WritePayloadReply(std::vector<uint8_t>& out_buf, uint64_t unique,
                       std::span<const uint8_t> payload);

// Writes a successful `FuseOutHeader` followed by a trivially-copyable reply struct.
template <typename T>
void WriteStructReply(std::vector<uint8_t>& out_buf, uint64_t unique, const T& body) {
  static_assert(std::is_trivially_copyable_v<T>,
                "WriteStructReply requires a trivially-copyable type");
  WritePayloadReply(out_buf, unique,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&body), sizeof(T)));
}

// Returns the 8-byte aligned wire size of a `FUSE_READDIR` record with `name_len` bytes.
constexpr size_t DirentRecordSize(size_t name_len) noexcept {
  return fuse::DirentAlign(sizeof(fuse::FuseDirent) + name_len);
}

// Returns the 8-byte aligned wire size of a `FUSE_READDIRPLUS` record with `name_len` bytes.
constexpr size_t DirentplusRecordSize(size_t name_len) noexcept {
  return fuse::DirentAlign(sizeof(fuse::FuseDirentplus) + name_len);
}

// Appends one 8-byte aligned `FuseDirent` + filename record into `payload` if
// it fits within `max_payload`. Returns `false` without mutating `payload` when
// insufficient space remains.
bool AppendDirent(std::vector<uint8_t>& payload, size_t max_payload, uint64_t ino,
                  uint64_t next_off, uint32_t d_type, std::string_view name);

// Appends one 8-byte aligned `FuseDirentplus` + filename record into `payload`
// if it fits within `max_payload`. Accepts an explicit `dirent_ino` separate
// from `entry.nodeid` so `.`/`..` confinement and cap-saturation fallbacks
// (where `entry == {}` with `entry.nodeid == 0`) still report `dirent.ino`.
bool AppendDirentplus(std::vector<uint8_t>& payload, size_t max_payload,
                      const fuse::FuseEntryOut& entry, uint64_t dirent_ino, uint64_t next_off,
                      uint32_t d_type, std::string_view name);

// Converts a host POSIX `dirent::d_type` byte into a canonical Linux `DT_*` constant.
uint32_t HostDirentTypeToLinux(unsigned char d_type) noexcept;

}  // namespace prism::fuse_codec
