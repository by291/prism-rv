// =============================================================================
// tests/unit/test_gdb_stub.cpp — GDB RSP Codec, Protocol, & Machine Loop Tests
// =============================================================================

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "debug/gdb_rsp.hpp"

namespace {

using prism::gdb::BytesToHex;
using prism::gdb::ComputeChecksum;
using prism::gdb::DecodeRegLe32;
using prism::gdb::DecodeRegLe64;
using prism::gdb::EncodePacket;
using prism::gdb::EncodeRegLe32;
using prism::gdb::EncodeRegLe64;
using prism::gdb::EscapeBinary;
using prism::gdb::HexToBytes;
using prism::gdb::ParseHexU64;
using prism::gdb::RspEventKind;
using prism::gdb::RspParser;
using prism::gdb::UnescapeBinary;

std::span<const uint8_t> AsBytes(std::string_view text) noexcept {
  return {reinterpret_cast<const uint8_t*>(text.data()), text.size()};
}

TEST(GdbRspTest, EncodeDecodeHexAndEndianness) {
  // Checksum and packet framing.
  EXPECT_EQ(ComputeChecksum("OK"), 0x9AU);
  EXPECT_EQ(EncodePacket("OK"), "$OK#9a");
  EXPECT_EQ(EncodePacket(""), "$#00");

  // Binary escape / unescape round-trip over all 4 RSP special bytes (`#`, `$`, `}`, `*`).
  const std::string raw = std::string("A#B$C}D*E\x00Z", 11);
  const std::string escaped = EscapeBinary(raw);
  EXPECT_EQ(escaped.find('#'), std::string::npos);
  EXPECT_EQ(escaped.find('$'), std::string::npos);
  EXPECT_EQ(escaped.find('*'), std::string::npos);
  EXPECT_EQ(UnescapeBinary(escaped), raw);

  // Hex byte encoding & decoding (rejecting odd length or non-hex digits).
  const std::vector<uint8_t> sample{0x00U, 0x0AU, 0x7FU, 0xFFU};
  EXPECT_EQ(BytesToHex(sample), "000a7fff");

  std::vector<uint8_t> decoded;
  ASSERT_TRUE(HexToBytes("000A7fFF", decoded));
  EXPECT_EQ(decoded, sample);
  EXPECT_FALSE(HexToBytes("abc", decoded));
  EXPECT_FALSE(HexToBytes("0g", decoded));

  // Little-endian fixed-width register codecs.
  EXPECT_EQ(EncodeRegLe64(0x0102'0304'0506'0708ULL), "0807060504030201");
  EXPECT_EQ(EncodeRegLe32(0x1234'5678U), "78563412");

  uint64_t val64 = 0;
  ASSERT_TRUE(DecodeRegLe64("0807060504030201", val64));
  EXPECT_EQ(val64, 0x0102'0304'0506'0708ULL);
  EXPECT_FALSE(DecodeRegLe64("0807", val64));

  uint32_t val32 = 0;
  ASSERT_TRUE(DecodeRegLe32("78563412", val32));
  EXPECT_EQ(val32, 0x1234'5678U);
  EXPECT_FALSE(DecodeRegLe32("78", val32));

  // Big-endian hex integer parser with overflow rejection.
  uint64_t parsed = 0;
  ASSERT_TRUE(ParseHexU64("80000000", parsed));
  EXPECT_EQ(parsed, 0x8000'0000ULL);
  ASSERT_TRUE(ParseHexU64("ffffffffffffffff", parsed));
  EXPECT_EQ(parsed, ~uint64_t{0});
  EXPECT_FALSE(ParseHexU64("", parsed));
  EXPECT_FALSE(ParseHexU64("10000000000000000", parsed));
  EXPECT_FALSE(ParseHexU64("12xz", parsed));
}

TEST(GdbRspTest, IncrementalParserHandlesFragmentedPacketsInterruptsAndBadChecksums) {
  RspParser parser;

  // Feed fragmented bytes: ACK, split `$g#67`, standalone Ctrl-C (`0x03`),
  // stray noise + `$?#3f`, NACK, and a corrupted checksum packet `$OK#00`.
  parser.Feed(AsBytes("+$g"));
  parser.Feed(AsBytes("#67"));
  parser.Feed(AsBytes("\x03"));
  parser.Feed(AsBytes("noise$?#3f-$OK#00"));

  const auto e0 = parser.PopEvent();
  ASSERT_TRUE(e0.has_value());
  EXPECT_EQ(e0->kind, RspEventKind::ACK);

  const auto e1 = parser.PopEvent();
  ASSERT_TRUE(e1.has_value());
  EXPECT_EQ(e1->kind, RspEventKind::PACKET);
  EXPECT_EQ(e1->payload, "g");

  const auto e2 = parser.PopEvent();
  ASSERT_TRUE(e2.has_value());
  EXPECT_EQ(e2->kind, RspEventKind::INTERRUPT);

  const auto e3 = parser.PopEvent();
  ASSERT_TRUE(e3.has_value());
  EXPECT_EQ(e3->kind, RspEventKind::PACKET);
  EXPECT_EQ(e3->payload, "?");

  const auto e4 = parser.PopEvent();
  ASSERT_TRUE(e4.has_value());
  EXPECT_EQ(e4->kind, RspEventKind::NACK);

  const auto e5 = parser.PopEvent();
  ASSERT_TRUE(e5.has_value());
  EXPECT_EQ(e5->kind, RspEventKind::BAD_CHECKSUM);

  EXPECT_FALSE(parser.PopEvent().has_value());

  // Stray `$` mid-frame restarts parsing cleanly for the subsequent valid frame.
  parser.Feed(AsBytes("$partial$OK#9a"));
  const auto e6 = parser.PopEvent();
  ASSERT_TRUE(e6.has_value());
  EXPECT_EQ(e6->kind, RspEventKind::PACKET);
  EXPECT_EQ(e6->payload, "OK");
}

}  // namespace
