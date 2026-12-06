// =============================================================================
// debug/gdb_rsp.cpp — Pure GDB Remote Serial Protocol (RSP) Codec & Parser
// =============================================================================

#include "debug/gdb_rsp.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace prism::gdb {
namespace {

constexpr char kHexDigits[16] = {'0', '1', '2', '3', '4', '5', '6', '7',
                                 '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};

// Converts one ASCII hex digit to `0..15`, or `-1` on any non-hex character.
constexpr int HexNibble(char ch) noexcept {
  if (ch >= '0' && ch <= '9') {
    return ch - '0';
  }
  if (ch >= 'a' && ch <= 'f') {
    return 10 + (ch - 'a');
  }
  if (ch >= 'A' && ch <= 'F') {
    return 10 + (ch - 'A');
  }
  return -1;
}

}  // namespace

uint8_t ComputeChecksum(std::string_view payload) noexcept {
  uint8_t sum = 0;
  for (const char ch : payload) {
    sum = static_cast<uint8_t>(sum + static_cast<uint8_t>(ch));
  }
  return sum;
}

std::string EncodePacket(std::string_view payload) {
  const uint8_t sum = ComputeChecksum(payload);

  std::string frame;
  frame.reserve(payload.size() + 4U);
  frame.push_back('$');
  frame.append(payload);
  frame.push_back('#');
  frame.push_back(kHexDigits[(sum >> 4) & 0x0FU]);
  frame.push_back(kHexDigits[sum & 0x0FU]);
  return frame;
}

std::string EscapeBinary(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());

  for (const char ch : raw) {
    const auto b = static_cast<uint8_t>(ch);
    if (b == '#' || b == '$' || b == '}' || b == '*') {
      out.push_back('}');
      out.push_back(static_cast<char>(b ^ 0x20U));
    } else {
      out.push_back(ch);
    }
  }

  return out;
}

bool UnescapeBinary(std::string_view escaped, std::string& out) {
  std::string decoded;
  decoded.reserve(escaped.size());

  for (size_t i = 0; i < escaped.size(); ++i) {
    if (escaped[i] == '}') {
      if ((i + 1U) >= escaped.size()) {
        return false;  // Reject dangling escape prefix at end of buffer.
      }
      const auto b = static_cast<uint8_t>(escaped[++i]);
      decoded.push_back(static_cast<char>(b ^ 0x20U));
    } else {
      decoded.push_back(escaped[i]);
    }
  }

  out = std::move(decoded);
  return true;
}

std::string BytesToHex(std::span<const uint8_t> bytes) {
  std::string hex;
  hex.reserve(bytes.size() * 2U);

  for (const uint8_t b : bytes) {
    hex.push_back(kHexDigits[(b >> 4) & 0x0FU]);
    hex.push_back(kHexDigits[b & 0x0FU]);
  }

  return hex;
}

bool HexToBytes(std::string_view hex, std::vector<uint8_t>& out) {
  if ((hex.size() & 1U) != 0U) {
    return false;
  }

  std::vector<uint8_t> decoded;
  decoded.reserve(hex.size() / 2U);

  for (size_t i = 0; i < hex.size(); i += 2U) {
    const int hi = HexNibble(hex[i]);
    const int lo = HexNibble(hex[i + 1U]);
    if (hi < 0 || lo < 0) {
      return false;
    }
    decoded.push_back(static_cast<uint8_t>((hi << 4) | lo));
  }

  out = std::move(decoded);
  return true;
}

bool ParseHexU64(std::string_view hex, uint64_t& out) noexcept {
  if (hex.empty() || hex.size() > 16U) {
    return false;
  }

  uint64_t acc = 0;
  for (const char ch : hex) {
    const int nibble = HexNibble(ch);
    if (nibble < 0) {
      return false;
    }
    acc = (acc << 4) | static_cast<uint64_t>(nibble);
  }

  out = acc;
  return true;
}

std::string EncodeRegLe64(uint64_t val) {
  uint8_t bytes[8];
  for (size_t i = 0; i < 8U; ++i) {
    bytes[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFULL);
  }
  return BytesToHex(bytes);
}

std::string EncodeRegLe32(uint32_t val) {
  uint8_t bytes[4];
  for (size_t i = 0; i < 4U; ++i) {
    bytes[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFU);
  }
  return BytesToHex(bytes);
}

bool DecodeRegLe64(std::string_view hex, uint64_t& out) noexcept {
  if (hex.size() != 16U) {
    return false;
  }

  uint64_t val = 0;
  for (size_t i = 0; i < 8U; ++i) {
    const int hi = HexNibble(hex[i * 2U]);
    const int lo = HexNibble(hex[i * 2U + 1U]);
    if (hi < 0 || lo < 0) {
      return false;
    }
    const uint64_t byte = static_cast<uint64_t>((hi << 4) | lo);
    val |= (byte << (i * 8U));
  }

  out = val;
  return true;
}

bool DecodeRegLe32(std::string_view hex, uint32_t& out) noexcept {
  if (hex.size() != 8U) {
    return false;
  }

  uint32_t val = 0;
  for (size_t i = 0; i < 4U; ++i) {
    const int hi = HexNibble(hex[i * 2U]);
    const int lo = HexNibble(hex[i * 2U + 1U]);
    if (hi < 0 || lo < 0) {
      return false;
    }
    const uint32_t byte = static_cast<uint32_t>((hi << 4) | lo);
    val |= (byte << (i * 8U));
  }

  out = val;
  return true;
}

void RspParser::Feed(std::span<const uint8_t> bytes) {
  for (const uint8_t b : bytes) {
    switch (state_) {
      case State::IDLE:
        if (b == '$') {
          body_.clear();
          running_sum_ = 0;
          state_ = State::IN_BODY;
        } else if (b == 0x03U) {
          events_.push_back(RspEvent{RspEventKind::INTERRUPT, {}});
        } else if (b == '+') {
          events_.push_back(RspEvent{RspEventKind::ACK, {}});
        } else if (b == '-') {
          events_.push_back(RspEvent{RspEventKind::NACK, {}});
        }
        break;

      case State::IN_BODY:
        if (b == '#') {
          state_ = State::CSUM_HI;
        } else if (b == '$') {
          // A fresh `$` mid-frame indicates a truncated prior packet; restart cleanly.
          body_.clear();
          running_sum_ = 0;
        } else if (body_.size() < kMaxPacketBytes) {
          body_.push_back(static_cast<char>(b));
          running_sum_ = static_cast<uint8_t>(running_sum_ + b);
        } else {
          // Reject oversized frames with `BAD_CHECKSUM` and discard all remaining
          // payload/checksum bytes until `#xx` completes or a fresh `$` arrives,
          // preventing embedded `+`/`-`/`0x03` bytes from firing stray events.
          events_.push_back(RspEvent{RspEventKind::BAD_CHECKSUM, {}});
          body_.clear();
          running_sum_ = 0;
          state_ = State::DISCARD_OVERSIZED;
        }
        break;

      case State::DISCARD_OVERSIZED:
        if (b == '#') {
          state_ = State::DISCARD_CSUM_HI;
        } else if (b == '$') {
          body_.clear();
          running_sum_ = 0;
          state_ = State::IN_BODY;
        }
        break;

      case State::DISCARD_CSUM_HI:
        if (b == '$') {
          body_.clear();
          running_sum_ = 0;
          state_ = State::IN_BODY;
        } else if (HexNibble(static_cast<char>(b)) >= 0) {
          state_ = State::DISCARD_CSUM_LO;
        } else {
          state_ = State::IDLE;
        }
        break;

      case State::DISCARD_CSUM_LO:
        if (b == '$') {
          body_.clear();
          running_sum_ = 0;
          state_ = State::IN_BODY;
        } else {
          state_ = State::IDLE;
        }
        break;

      case State::CSUM_HI: {
        const int hi = HexNibble(static_cast<char>(b));
        if (hi < 0) {
          events_.push_back(RspEvent{RspEventKind::BAD_CHECKSUM, {}});
          body_.clear();
          running_sum_ = 0;
          // Preserve a stray `$` as the start of the next frame instead of dropping it.
          state_ = (b == '$') ? State::IN_BODY : State::IDLE;
        } else {
          recv_hi_ = static_cast<uint8_t>(hi);
          state_ = State::CSUM_LO;
        }
        break;
      }

      case State::CSUM_LO: {
        const int lo = HexNibble(static_cast<char>(b));
        if (lo < 0) {
          events_.push_back(RspEvent{RspEventKind::BAD_CHECKSUM, {}});
          body_.clear();
          running_sum_ = 0;
          state_ = (b == '$') ? State::IN_BODY : State::IDLE;
        } else {
          const uint8_t expected = static_cast<uint8_t>((recv_hi_ << 4) | static_cast<uint8_t>(lo));
          if (expected == running_sum_) {
            events_.push_back(RspEvent{RspEventKind::PACKET, std::move(body_)});
          } else {
            events_.push_back(RspEvent{RspEventKind::BAD_CHECKSUM, {}});
          }
          body_.clear();
          running_sum_ = 0;
          state_ = State::IDLE;
        }
        break;
      }
    }
  }
}

std::optional<RspEvent> RspParser::PopEvent() {
  if (events_.empty()) {
    return std::nullopt;
  }

  RspEvent ev = std::move(events_.front());
  events_.pop_front();
  return ev;
}

void RspParser::Reset() {
  state_ = State::IDLE;
  body_.clear();
  running_sum_ = 0;
  recv_hi_ = 0;
  events_.clear();
}

}  // namespace prism::gdb
