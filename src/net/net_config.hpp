#pragma once

// =============================================================================
// net/net_config.hpp — User-Mode Networking & Host Port Forwarding Configuration
// =============================================================================
//
// Defines the configuration types and QEMU-compatible CLI parsers shared by
// `UserNetBackend`, `MachineConfig`, and `src/main.cpp`:
//   - Virtual IPv4 subnet defaults matching QEMU `-netdev user`:
//       * Guest IP:   `10.0.2.15/24`
//       * Gateway IP: `10.0.2.2` (also aliases host `127.0.0.1`)
//       * DNS IP:     `10.0.2.3` (forwards UDP :53 to host upstream resolver)
//   - `HostFwdRule`: `tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>`
//     (supporting `host_port == 0` for ephemeral OS-assigned ports in tests).
//   - `ParseNetOption()`: supports `none`, `user`, and
//     `user,hostfwd=...,hostfwd=...` shorthand.
// =============================================================================

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.hpp"

namespace prism {

// Packs four IPv4 octets into host byte order (`a.b.c.d` -> `(a<<24)|...`).
constexpr uint32_t MakeIpv4(uint8_t a, uint8_t b, uint8_t c, uint8_t d) noexcept {
  return (static_cast<uint32_t>(a) << 24) | (static_cast<uint32_t>(b) << 16) |
         (static_cast<uint32_t>(c) << 8) | static_cast<uint32_t>(d);
}

// Parses a dotted-quad IPv4 string (`"10.0.2.15"`) into host byte order.
bool ParseIpv4(std::string_view text, uint32_t& out_ip) noexcept;

// Formats a host-byte-order IPv4 address as a dotted-quad string.
std::string FormatIpv4(uint32_t ip);

// Single host-to-guest port forwarding rule (`--hostfwd`).
struct HostFwdRule {
  std::string protocol = "tcp";
  std::string bind_addr = "127.0.0.1";
  uint16_t host_port = 0U;
  std::string guest_ip = "10.0.2.15";
  uint16_t guest_port = 0U;
};

// Complete configuration for `UserNetBackend`.
struct UserNetConfig {
  std::array<uint8_t, 6> guest_mac = {0x52U, 0x54U, 0x00U, 0x12U, 0x34U, 0x56U};
  std::array<uint8_t, 6> gateway_mac = {0x52U, 0x55U, 0x0AU, 0x00U, 0x02U, 0x02U};

  uint32_t guest_ip = MakeIpv4(10, 0, 2, 15);
  uint32_t gateway_ip = MakeIpv4(10, 0, 2, 2);
  uint32_t dns_ip = MakeIpv4(10, 0, 2, 3);
  uint32_t netmask = MakeIpv4(255, 255, 255, 0);

  // Optional upstream DNS override (primarily for deterministic offline tests).
  // When `dns_upstream_ip == 0`, `UserNetBackend` resolves the first IPv4
  // `nameserver` from `/etc/resolv.conf` (falling back to `1.1.1.1:53`).
  uint32_t dns_upstream_ip = 0U;
  uint16_t dns_upstream_port = 53U;

  std::vector<HostFwdRule> hostfwd_rules;
};

// Parses a QEMU-style port-forwarding specification:
// `tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>`.
Result<HostFwdRule> ParseHostFwdRule(std::string_view spec);

// Parses a `--net` CLI value (`none`, `user`, or `user,hostfwd=...,hostfwd=...`).
// Appends any inline `hostfwd=` rules onto `hostfwds_out`.
Status ParseNetOption(std::string_view spec, bool& enable_user_net_out,
                      std::vector<HostFwdRule>& hostfwds_out);

// Reads the first valid non-zero IPv4 `nameserver` entry from `resolv_conf_path`,
// falling back to `1.1.1.1` if unavailable.
uint32_t ResolveHostDnsServer(const char* resolv_conf_path = "/etc/resolv.conf");

}  // namespace prism
