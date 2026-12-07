// =============================================================================
// fs/share_config.cpp — VirtIO-fs Host Share Option Parsing & Validation
// =============================================================================

#include "fs/share_config.hpp"

#include <sys/stat.h>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <unordered_set>

#include <fmt/format.h>

#include "fs/fuse_protocol.hpp"

namespace prism {

namespace {

// Validates a VirtIO-fs mount tag: non-empty, <= 36 bytes (VirtIO 1.2 §5.11.4),
// and free of NUL, '/', or ASCII control/whitespace characters.
Status ValidateShareTag(std::string_view tag) {
  if (tag.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "VirtIO-fs share tag must not be empty");
  }

  if (tag.size() > fuse::kMaxTagLength) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "VirtIO-fs share tag '{}' exceeds {} bytes",
                          tag, fuse::kMaxTagLength);
  }

  for (const char ch : tag) {
    const auto uch = static_cast<unsigned char>(ch);
    if (ch == '/' || ch == '\0' || std::isspace(uch) != 0 || std::iscntrl(uch) != 0) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "VirtIO-fs share tag '{}' contains invalid character", tag);
    }
  }

  return Status::Ok();
}

}  // namespace

Result<ShareConfig> ParseShareOption(std::string_view spec) {
  if (spec.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "empty --share specification (expected <host_dir>[:<tag>][:ro|:rw])");
  }

  // Split into colon-delimited segments (at most 3 segments: path, tag, mode).
  std::vector<std::string_view> parts;
  size_t pos = 0U;
  while (true) {
    const size_t colon = spec.find(':', pos);
    if (colon == std::string_view::npos) {
      parts.push_back(spec.substr(pos));
      break;
    }
    parts.push_back(spec.substr(pos, colon - pos));
    pos = colon + 1U;
  }

  if (parts.size() > 3U) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "invalid --share '{}': expected <host_dir>[:<tag>][:ro|:rw]", spec);
  }

  if (parts[0].empty()) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "invalid --share '{}': host directory path must not be empty", spec);
  }

  ShareConfig cfg;
  cfg.host_path = std::string(parts[0]);
  cfg.tag = "host";
  cfg.read_only = false;

  if (parts.size() == 2U) {
    if (parts[1] == "ro") {
      cfg.read_only = true;
    } else if (parts[1] == "rw") {
      cfg.read_only = false;
    } else {
      cfg.tag = std::string(parts[1]);
    }
  } else if (parts.size() == 3U) {
    cfg.tag = std::string(parts[1]);
    if (parts[2] == "ro") {
      cfg.read_only = true;
    } else if (parts[2] == "rw") {
      cfg.read_only = false;
    } else {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "invalid --share '{}': third field '{}' must be 'ro' or 'rw'", spec,
                            parts[2]);
    }
  }

  if (const Status tag_st = ValidateShareTag(cfg.tag); !tag_st.IsOk()) {
    return tag_st;
  }

  return cfg;
}

Status ValidateShareConfigs(const std::vector<ShareConfig>& shares) {
  if (shares.size() > kMaxVirtioFsShares) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "too many --share entries ({}): maximum supported is {}", shares.size(),
                          kMaxVirtioFsShares);
  }

  std::unordered_set<std::string> seen_tags;
  for (const ShareConfig& cfg : shares) {
    if (cfg.host_path.empty()) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "VirtIO-fs share host_path must not be empty");
    }

    if (const Status tag_st = ValidateShareTag(cfg.tag); !tag_st.IsOk()) {
      return tag_st;
    }

    if (!seen_tags.insert(cfg.tag).second) {
      return Status::Errorf(
          ErrorCode::INVALID_ARGUMENT,
          "duplicate VirtIO-fs share tag '{}' (each --share must use a unique tag)", cfg.tag);
    }

    struct stat st{};
    if (::stat(cfg.host_path.c_str(), &st) != 0) {
      return Status::Errorf(ErrorCode::IO_ERROR, "cannot access VirtIO-fs host directory '{}': {}",
                            cfg.host_path, std::strerror(errno));
    }

    if (!S_ISDIR(st.st_mode)) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "VirtIO-fs share path '{}' is not a directory", cfg.host_path);
    }
  }

  return Status::Ok();
}

}  // namespace prism
