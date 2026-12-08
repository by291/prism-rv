#pragma once

// =============================================================================
// debug/gdb_rsp.hpp — Pure GDB Remote Serial Protocol (RSP) Codec & Parser
// =============================================================================
//
// Provides socket-free, exception-free GDB Remote Serial Protocol wire helpers
// shared by `GdbStub` and unit tests:
//   - Packet framing & checksums (`ComputeChecksum`, `EncodePacket`): `$data#xx`
//     where `xx` is the lowercase hex sum of payload bytes modulo 256.
//   - Binary escaping (`EscapeBinary`, `UnescapeBinary`): escapes `#`, `$`, `}`,
//     and `*` as `}` followed by `(byte ^ 0x20)` per the GDB RSP specification.
//   - Hex & target-endian register codecs (`BytesToHex`, `HexToBytes`,
//     `ParseHexU64`, `EncodeRegLe64`, `DecodeRegLe64`, `EncodeRegLe32`,
//     `DecodeRegLe32`).
//   - Incremental byte-stream frame parser (`RspParser`) handling arbitrarily
//     fragmented TCP reads, `+` ACKs, `-` NACKs, asynchronous `0x03` (`Ctrl-C`)
//     interrupt bytes, stray garbage outside frames, and checksum mismatches.
// =============================================================================

#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace prism::gdb {

// Computes the 8-bit modulo-256 RSP checksum over raw packet payload bytes.
uint8_t ComputeChecksum(std::string_view payload) noexcept;

// Wraps `payload` into a complete RSP packet frame: `$<payload>#<xx>`.
std::string EncodePacket(std::string_view payload);

// Escapes RSP binary-protocol control bytes (`#`, `$`, `}`, `*`) using the
// `}` prefix (`byte ^ 0x20`) required by `qXfer` and `X` packets.
std::string EscapeBinary(std::string_view raw);

// Reverses RSP binary escaping (`}` + `(byte ^ 0x20)` -> `byte`) into `out`.
// Returns `false` if `escaped` ends with a dangling escape prefix `}`.
bool UnescapeBinary(std::string_view escaped, std::string& out);

// Encodes raw bytes into lowercase hexadecimal ASCII (`2 * bytes.size()` chars).
std::string BytesToHex(std::span<const uint8_t> bytes);

// Decodes an even-length hexadecimal ASCII string into `out` (replaces `out`).
// Returns `false` if `hex` has odd length or contains any non-hex character.
bool HexToBytes(std::string_view hex, std::vector<uint8_t>& out);

// Parses a non-empty big-endian hexadecimal unsigned 64-bit integer (up to 16
// hex digits). Returns `false` on empty input, invalid digit, or overflow.
bool ParseHexU64(std::string_view hex, uint64_t& out) noexcept;

// Encodes/decodes little-endian fixed-width RISC-V register values (`16` hex
// chars for 64-bit registers, `8` hex chars for 32-bit registers).
std::string EncodeRegLe64(uint64_t val);
std::string EncodeRegLe32(uint32_t val);
bool DecodeRegLe64(std::string_view hex, uint64_t& out) noexcept;
bool DecodeRegLe32(std::string_view hex, uint32_t& out) noexcept;

// Events yielded by `RspParser` as TCP stream bytes arrive.
enum class RspEventKind : uint8_t {
  PACKET,
  BAD_CHECKSUM,
  INTERRUPT,
  ACK,
  NACK,
};

// Single parsed RSP stream event (`payload` is populated only for `PACKET`).
struct RspEvent {
  RspEventKind kind = RspEventKind::PACKET;
  std::string payload;
};

// Incremental byte-stream parser for the GDB Remote Serial Protocol.
class RspParser {
 public:
  // Maximum buffered payload bytes accepted before discarding a runaway frame.
  static constexpr size_t kMaxPacketBytes = 65536;

  // Feeds an arbitrary chunk of bytes received from a client socket.
  void Feed(std::span<const uint8_t> bytes);

  // Pops the next completed event in FIFO order, or `std::nullopt` if none.
  std::optional<RspEvent> PopEvent();

  // Returns `true` iff at least one already-parsed event is queued (for example,
  // a pipelined `Ctrl-C` read alongside `$c#63` in the same `recv()`).
  bool HasPendingEvents() const noexcept { return !events_.empty(); }

  // Resets parser state and drops any buffered bytes/events (used on reconnect).
  void Reset();

 private:
  enum class State : uint8_t {
    IDLE,
    IN_BODY,
    CSUM_HI,
    CSUM_LO,
    DISCARD_OVERSIZED,
    DISCARD_CSUM_HI,
    DISCARD_CSUM_LO,
  };

  State state_ = State::IDLE;
  std::string body_;
  uint8_t running_sum_ = 0;
  uint8_t recv_hi_ = 0;
  std::deque<RspEvent> events_;
};

}  // namespace prism::gdb
