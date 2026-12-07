#pragma once

// =============================================================================
// fs/share_config.hpp — VirtIO-fs Host Share Configuration & CLI Parser
// =============================================================================
//
// Parses and validates repeatable `--share <host_dir>[:<tag>][:ro|:rw]` specs:
//   - `<host_dir>`              -> tag = "host", read_only = false
//   - `<host_dir>:ro` / `:rw`   -> tag = "host", read_only = true / false
//   - `<host_dir>:<tag>`        -> tag = <tag>,  read_only = false
//   - `<host_dir>:<tag>:ro|rw`  -> tag = <tag>,  read_only = true / false
//
// Enforces VirtIO-fs tag constraints (`1..36` bytes, no NUL/slash/whitespace),
// duplicate tag rejection, maximum share count (`4`, Slots `4..7`), and host
// directory existence checks.
// =============================================================================

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.hpp"

namespace prism {

// Maximum number of concurrent VirtIO-fs shares (Slots 4..7 on QEMU `virt`).
inline constexpr size_t kMaxVirtioFsShares = 4U;

// Parsed configuration for a single VirtIO-fs host shared directory.
struct ShareConfig {
  std::string host_path;
  std::string tag = "host";
  bool read_only = false;
};

// Parses one `--share` CLI specification into a `ShareConfig` without touching
// the host filesystem yet (existence is validated in `ValidateShareConfigs`).
Result<ShareConfig> ParseShareOption(std::string_view spec);

// Validates a list of `ShareConfig` entries: checks count <= `kMaxVirtioFsShares`,
// tag validity and uniqueness, and that every `host_path` exists and is a directory.
Status ValidateShareConfigs(const std::vector<ShareConfig>& shares);

}  // namespace prism
