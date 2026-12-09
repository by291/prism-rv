// =============================================================================
// fs/fuse_codec.cpp — Stateless FUSE v7.31 Wire Framing & Dirent Packing
// =============================================================================

#include "fs/fuse_codec.hpp"

#include <dirent.h>

#include <cstring>

#include "fs/fuse_abi_translate.hpp"

namespace prism::fuse_codec {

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

bool ParseInHeader(std::span<const uint8_t> in_bytes, fuse::FuseInHeader& out_hdr,
                   std::span<const uint8_t>& out_body) noexcept {
  out_hdr = fuse::FuseInHeader{};
  out_body = {};

  if (!ReadPod(in_bytes, 0U, out_hdr) || out_hdr.len < sizeof(fuse::FuseInHeader) ||
      out_hdr.len > in_bytes.size()) {
    return false;
  }

  out_body = in_bytes.subspan(sizeof(fuse::FuseInHeader), out_hdr.len - sizeof(fuse::FuseInHeader));
  return true;
}

void WriteErrorReply(std::vector<uint8_t>& out_buf, uint64_t unique, int32_t linux_err) {
  fuse::FuseOutHeader out{};
  out.len = static_cast<uint32_t>(sizeof(fuse::FuseOutHeader));
  out.error = linux_err;
  out.unique = unique;

  out_buf.resize(sizeof(fuse::FuseOutHeader));
  std::memcpy(out_buf.data(), &out, sizeof(out));
}

void WritePayloadReply(std::vector<uint8_t>& out_buf, uint64_t unique,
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

bool AppendDirent(std::vector<uint8_t>& payload, size_t max_payload, uint64_t ino,
                  uint64_t next_off, uint32_t d_type, std::string_view name) {
  const size_t record_size = DirentRecordSize(name.size());
  if (payload.size() > max_payload || record_size > max_payload - payload.size()) {
    return false;
  }

  fuse::FuseDirent de{};
  de.ino = ino;
  de.off = next_off;
  de.namelen = static_cast<uint32_t>(name.size());
  de.type = d_type;

  const size_t base = payload.size();
  payload.resize(base + record_size, 0U);
  std::memcpy(payload.data() + base, &de, sizeof(de));
  if (!name.empty()) {
    std::memcpy(payload.data() + base + sizeof(de), name.data(), name.size());
  }
  return true;
}

bool AppendDirentplus(std::vector<uint8_t>& payload, size_t max_payload,
                      const fuse::FuseEntryOut& entry, uint64_t dirent_ino, uint64_t next_off,
                      uint32_t d_type, std::string_view name) {
  const size_t record_size = DirentplusRecordSize(name.size());
  if (payload.size() > max_payload || record_size > max_payload - payload.size()) {
    return false;
  }

  fuse::FuseDirentplus dp{};
  dp.entry_out = entry;
  dp.dirent.ino = dirent_ino;
  dp.dirent.off = next_off;
  dp.dirent.namelen = static_cast<uint32_t>(name.size());
  dp.dirent.type = d_type;

  const size_t base = payload.size();
  payload.resize(base + record_size, 0U);
  std::memcpy(payload.data() + base, &dp, sizeof(dp));
  if (!name.empty()) {
    std::memcpy(payload.data() + base + sizeof(dp), name.data(), name.size());
  }
  return true;
}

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

}  // namespace prism::fuse_codec
