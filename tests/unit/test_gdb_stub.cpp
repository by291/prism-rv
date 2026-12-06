// =============================================================================
// tests/unit/test_gdb_stub.cpp — GDB RSP Codec, Protocol, & Machine Loop Tests
// =============================================================================

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <gtest/gtest.h>

#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "debug/gdb_rsp.hpp"
#include "debug/gdb_stub.hpp"
#include "debug/gdb_target.hpp"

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

class MockGdbTarget : public prism::GdbTarget {
 public:
  explicit MockGdbTarget(prism::IsaConfig isa) : isa_(isa) {
    csrs_ = {
        {prism::csr::kFflags, "fflags"},   {prism::csr::kFrm, "frm"},
        {prism::csr::kFcsr, "fcsr"},       {prism::csr::kSatp, "satp"},
        {prism::csr::kMstatus, "mstatus"},
    };
    csr_values_[prism::csr::kSatp] = 0x8000'0000'0008'0001ULL;
    csr_values_[prism::csr::kMstatus] = 0x0000'000A'0000'6000ULL;
    mem_.resize(256, 0x5AU);
  }

  const prism::IsaConfig& Isa() const noexcept override { return isa_; }

  std::span<const prism::GdbCsrEntry> CsrList() const noexcept override { return csrs_; }

  bool ReadReg(uint32_t regnum, std::vector<uint8_t>& out) const override {
    if (regnum < 32U) {
      return AppendLe64(gpr_[regnum], out);
    }
    if (regnum == prism::kGdbRegPc) {
      return AppendLe64(pc_, out);
    }
    if (regnum >= prism::kGdbRegFprBase && regnum < prism::kGdbRegFprBase + 32U &&
        isa_.Has(prism::IsaExt::F)) {
      const uint64_t val = fpr_[regnum - prism::kGdbRegFprBase];
      return isa_.Has(prism::IsaExt::D) ? AppendLe64(val, out)
                                        : AppendLe32(static_cast<uint32_t>(val), out);
    }
    if (regnum == prism::kGdbRegPriv) {
      return AppendLe64(priv_, out);
    }
    if (regnum > prism::kGdbRegCsrBase && regnum < prism::kGdbRegCsrBase + 4096U) {
      const auto it = csr_values_.find(static_cast<uint16_t>(regnum - prism::kGdbRegCsrBase));
      if (it == csr_values_.end()) {
        return false;
      }
      return AppendLe64(it->second, out);
    }
    return false;
  }

  bool WriteReg(uint32_t regnum, std::span<const uint8_t> data) override {
    if (regnum == 0U) {
      return data.size() == 8U;  // `x0` writes are architectural no-ops.
    }
    if (regnum < 32U && data.size() == 8U) {
      gpr_[regnum] = ReadLe64(data);
      return true;
    }
    if (regnum == prism::kGdbRegPc && data.size() == 8U) {
      pc_ = ReadLe64(data);
      return true;
    }
    if (regnum >= prism::kGdbRegFprBase && regnum < prism::kGdbRegFprBase + 32U &&
        isa_.Has(prism::IsaExt::F)) {
      if (isa_.Has(prism::IsaExt::D) && data.size() == 8U) {
        fpr_[regnum - prism::kGdbRegFprBase] = ReadLe64(data);
        return true;
      }
      if (!isa_.Has(prism::IsaExt::D) && data.size() == 4U) {
        fpr_[regnum - prism::kGdbRegFprBase] = 0xFFFF'FFFF'0000'0000ULL | ReadLe32(data);
        return true;
      }
      return false;
    }
    if (regnum == prism::kGdbRegPriv && data.size() == 8U) {
      priv_ = ReadLe64(data);
      return true;
    }
    if (regnum > prism::kGdbRegCsrBase && regnum < prism::kGdbRegCsrBase + 4096U &&
        data.size() == 8U) {
      const uint16_t addr = static_cast<uint16_t>(regnum - prism::kGdbRegCsrBase);
      if (!csr_values_.contains(addr)) {
        return false;
      }
      csr_values_[addr] = ReadLe64(data);
      return true;
    }
    return false;
  }

  bool ReadMemory(prism::Addr vaddr, size_t len, std::vector<uint8_t>& out) const override {
    if (vaddr < 0x1000ULL || (vaddr - 0x1000ULL) + len > mem_.size()) {
      return false;
    }
    const size_t off = static_cast<size_t>(vaddr - 0x1000ULL);
    out.assign(mem_.begin() + static_cast<std::ptrdiff_t>(off),
               mem_.begin() + static_cast<std::ptrdiff_t>(off + len));
    return true;
  }

  bool WriteMemory(prism::Addr vaddr, std::span<const uint8_t> data) override {
    if (vaddr < 0x1000ULL || (vaddr - 0x1000ULL) + data.size() > mem_.size()) {
      return false;
    }
    const size_t off = static_cast<size_t>(vaddr - 0x1000ULL);
    std::memcpy(mem_.data() + off, data.data(), data.size());
    return true;
  }

  bool AddBreakpoint(prism::Addr vaddr, bool is_hw) override {
    (is_hw ? hw_bps_ : sw_bps_).insert(vaddr);
    return true;
  }

  bool RemoveBreakpoint(prism::Addr vaddr, bool is_hw) override {
    (is_hw ? hw_bps_ : sw_bps_).erase(vaddr);
    return true;
  }

  void ClearAllBreakpoints() override {
    sw_bps_.clear();
    hw_bps_.clear();
  }

  std::array<uint64_t, 32> gpr_{};
  std::array<uint64_t, 32> fpr_{};
  uint64_t pc_ = 0x8000'0000ULL;
  uint64_t priv_ = 3ULL;
  std::unordered_map<uint16_t, uint64_t> csr_values_;
  std::vector<uint8_t> mem_;
  std::unordered_set<prism::Addr> sw_bps_;
  std::unordered_set<prism::Addr> hw_bps_;

 private:
  static bool AppendLe64(uint64_t v, std::vector<uint8_t>& out) {
    out.resize(8U);
    for (size_t i = 0; i < 8U; ++i) {
      out[i] = static_cast<uint8_t>((v >> (i * 8U)) & 0xFFULL);
    }
    return true;
  }

  static bool AppendLe32(uint32_t v, std::vector<uint8_t>& out) {
    out.resize(4U);
    for (size_t i = 0; i < 4U; ++i) {
      out[i] = static_cast<uint8_t>((v >> (i * 8U)) & 0xFFU);
    }
    return true;
  }

  static uint64_t ReadLe64(std::span<const uint8_t> d) {
    uint64_t v = 0;
    for (size_t i = 0; i < 8U; ++i) {
      v |= static_cast<uint64_t>(d[i]) << (i * 8U);
    }
    return v;
  }

  static uint32_t ReadLe32(std::span<const uint8_t> d) {
    uint32_t v = 0;
    for (size_t i = 0; i < 4U; ++i) {
      v |= static_cast<uint32_t>(d[i]) << (i * 8U);
    }
    return v;
  }

  prism::IsaConfig isa_;
  std::vector<prism::GdbCsrEntry> csrs_;
};

TEST(GdbStubTest, ProtocolDispatchCoversXmlRegsMemoryBreakpointsAndControl) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);
  target.gpr_[10] = 0x1122'3344'5566'7788ULL;
  target.fpr_[0] = 0x3FF0'0000'0000'0000ULL;

  // Create a stub without binding a socket (unit-test protocol mode).
  auto stub = prism::GdbStub::CreateForTest(target);
  ASSERT_NE(stub, nullptr);

  prism::GdbAction action = prism::GdbAction::NONE;

  // Handshake, thread queries, and no-ack mode.
  const std::string supported = stub->HandlePacketForTest(
      "qSupported:multiprocess+;swbreak+;hwbreak+", prism::GdbStopReason::TRAP, action);
  EXPECT_NE(supported.find("qXfer:features:read+"), std::string::npos);
  EXPECT_NE(supported.find("QStartNoAckMode+"), std::string::npos);
  EXPECT_NE(supported.find("vContSupported+"), std::string::npos);
  EXPECT_EQ(stub->HandlePacketForTest("QStartNoAckMode", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("qAttached", prism::GdbStopReason::TRAP, action), "1");
  EXPECT_EQ(stub->HandlePacketForTest("qC", prism::GdbStopReason::TRAP, action), "QC01");
  EXPECT_EQ(stub->HandlePacketForTest("qfThreadInfo", prism::GdbStopReason::TRAP, action), "m01");
  EXPECT_EQ(stub->HandlePacketForTest("qsThreadInfo", prism::GdbStopReason::TRAP, action), "l");
  EXPECT_EQ(stub->HandlePacketForTest("Hg0", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("Hc-1", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("?", prism::GdbStopReason::SW_BREAK, action),
            "T05swbreak:;thread:01;");

  // XML target description pagination (`m` -> `l`) and annex coverage.
  const std::string page0 = stub->HandlePacketForTest("qXfer:features:read:target.xml:0,40",
                                                      prism::GdbStopReason::TRAP, action);
  ASSERT_FALSE(page0.empty());
  EXPECT_EQ(page0[0], 'm');
  const std::string full_target = stub->HandlePacketForTest("qXfer:features:read:target.xml:0,1000",
                                                            prism::GdbStopReason::TRAP, action);
  ASSERT_FALSE(full_target.empty());
  EXPECT_EQ(full_target[0], 'l');
  EXPECT_NE(full_target.find("riscv:rv64"), std::string::npos);
  EXPECT_NE(full_target.find("riscv-64bit-fpu.xml"), std::string::npos);

  const std::string csr_xml = stub->HandlePacketForTest(
      "qXfer:features:read:riscv-64bit-csr.xml:0,2000", prism::GdbStopReason::TRAP, action);
  EXPECT_NE(csr_xml.find("name=\"satp\""), std::string::npos);
  EXPECT_EQ(stub->HandlePacketForTest("qXfer:features:read:unknown.xml:0,100",
                                      prism::GdbStopReason::TRAP, action),
            "E00");

  // `g` / `G` (33 * 8 = 264 bytes = 528 hex chars) and `p` / `P` (GPR, PC, FPR, priv, CSR).
  const std::string g_reply = stub->HandlePacketForTest("g", prism::GdbStopReason::TRAP, action);
  EXPECT_EQ(g_reply.size(), 33U * 16U);
  EXPECT_EQ(g_reply.substr(10U * 16U, 16U), EncodeRegLe64(0x1122'3344'5566'7788ULL));
  EXPECT_EQ(g_reply.substr(32U * 16U, 16U), EncodeRegLe64(0x8000'0000ULL));

  EXPECT_EQ(stub->HandlePacketForTest("p20", prism::GdbStopReason::TRAP, action),
            EncodeRegLe64(0x8000'0000ULL));
  EXPECT_EQ(stub->HandlePacketForTest("p21", prism::GdbStopReason::TRAP, action),
            EncodeRegLe64(0x3FF0'0000'0000'0000ULL));
  EXPECT_EQ(stub->HandlePacketForTest("p41", prism::GdbStopReason::TRAP, action),
            EncodeRegLe64(3ULL));
  EXPECT_EQ(stub->HandlePacketForTest("P20=" + EncodeRegLe64(0x8000'0100ULL),
                                      prism::GdbStopReason::TRAP, action),
            "OK");
  EXPECT_EQ(target.pc_, 0x8000'0100ULL);

  // CSR `satp` (`0x180`) sits at `65 + 0x180 = 0x1C1`.
  EXPECT_EQ(stub->HandlePacketForTest("p1c1", prism::GdbStopReason::TRAP, action),
            EncodeRegLe64(0x8000'0000'0008'0001ULL));
  EXPECT_EQ(stub->HandlePacketForTest("P1c1=" + EncodeRegLe64(0x8000'0000'0008'0009ULL),
                                      prism::GdbStopReason::TRAP, action),
            "OK");
  EXPECT_EQ(target.csr_values_[prism::csr::kSatp], 0x8000'0000'0008'0009ULL);

  // Memory read/write (`m`, `M`, `X`) and unmapped fault (`E14`).
  EXPECT_EQ(stub->HandlePacketForTest("M1000,4:deadbeef", prism::GdbStopReason::TRAP, action),
            "OK");
  EXPECT_EQ(stub->HandlePacketForTest("m1000,4", prism::GdbStopReason::TRAP, action), "deadbeef");
  EXPECT_EQ(stub->HandlePacketForTest("m5000,4", prism::GdbStopReason::TRAP, action), "E14");

  // Breakpoints (`Z0`/`z0`, `Z1`/`z1`) and unsupported watchpoints (`Z2` -> `""`).
  EXPECT_EQ(stub->HandlePacketForTest("Z0,80000040,4", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_TRUE(target.sw_bps_.contains(0x8000'0040ULL));
  EXPECT_EQ(stub->HandlePacketForTest("Z1,80000080,4", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_TRUE(target.hw_bps_.contains(0x8000'0080ULL));
  EXPECT_EQ(stub->HandlePacketForTest("Z2,80000080,4", prism::GdbStopReason::TRAP, action), "");
  EXPECT_EQ(stub->HandlePacketForTest("z0,80000040,4", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_FALSE(target.sw_bps_.contains(0x8000'0040ULL));

  // Execution control (`vCont?`, `vCont;s`, `c<addr>`, `D`, `k`) and unknown command.
  EXPECT_EQ(stub->HandlePacketForTest("vCont?", prism::GdbStopReason::TRAP, action),
            "vCont;c;C;s;S");
  action = prism::GdbAction::NONE;
  EXPECT_EQ(stub->HandlePacketForTest("vCont;s:01", prism::GdbStopReason::TRAP, action), "");
  EXPECT_EQ(action, prism::GdbAction::STEP);

  action = prism::GdbAction::NONE;
  EXPECT_EQ(stub->HandlePacketForTest("c80000200", prism::GdbStopReason::TRAP, action), "");
  EXPECT_EQ(action, prism::GdbAction::CONTINUE);
  EXPECT_EQ(target.pc_, 0x8000'0200ULL);

  action = prism::GdbAction::NONE;
  EXPECT_EQ(stub->HandlePacketForTest("D", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_EQ(action, prism::GdbAction::DETACH);
  EXPECT_TRUE(target.hw_bps_.empty());

  action = prism::GdbAction::NONE;
  EXPECT_EQ(stub->HandlePacketForTest("k", prism::GdbStopReason::TRAP, action), "");
  EXPECT_EQ(action, prism::GdbAction::KILL);

  EXPECT_EQ(stub->HandlePacketForTest("qUnknownVendorCmd", prism::GdbStopReason::TRAP, action), "");
}

TEST(GdbStubTest, TcpLoopbackHandlesNoAckCtrlCAndReconnect) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);
  auto stub_res = prism::GdbStub::Create("127.0.0.1:0", target);
  if (!stub_res.IsOk()) {
    GTEST_SKIP() << "Loopback socket bind unavailable in current environment: "
                 << stub_res.GetStatus().Message();
  }
  auto stub = std::move(stub_res).Value();
  ASSERT_GT(stub->BoundPort(), 0U);

  auto connect_client = [](uint16_t port) -> int {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
      return -1;
    }
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
      ::close(fd);
      return -1;
    }
    return fd;
  };

  // Client 1: connect, negotiate `QStartNoAckMode`, send `c`, then send async `0x03` (`Ctrl-C`).
  const int c1 = connect_client(stub->BoundPort());
  ASSERT_GE(c1, 0);

  const std::string req_noack = EncodePacket("QStartNoAckMode");
  const std::string req_cont = EncodePacket("c");
  ASSERT_EQ(::send(c1, req_noack.data(), req_noack.size(), 0),
            static_cast<ssize_t>(req_noack.size()));
  ASSERT_EQ(::send(c1, req_cont.data(), req_cont.size(), 0), static_cast<ssize_t>(req_cont.size()));

  const prism::GdbAction a1 =
      stub->ServeUntilResume(prism::GdbStopReason::TRAP, 0, []() { return false; });
  EXPECT_EQ(a1, prism::GdbAction::CONTINUE);
  EXPECT_TRUE(stub->HasClient());

  // Send async Ctrl-C (`0x03`) and verify `PollRunning()` detects it immediately.
  const uint8_t ctrl_c = 0x03U;
  ASSERT_EQ(::send(c1, &ctrl_c, 1, 0), 1);

  bool interrupted = false;
  for (int i = 0; i < 100 && !interrupted; ++i) {
    interrupted = stub->PollRunning();
    if (!interrupted) {
      ::usleep(1000);
    }
  }
  EXPECT_TRUE(interrupted);

  // Drop client 1 abruptly and verify a second client can reconnect cleanly.
  ::close(c1);
  for (int i = 0; i < 100 && stub->HasClient(); ++i) {
    (void)stub->PollRunning();
    ::usleep(1000);
  }
  EXPECT_FALSE(stub->HasClient());

  const int c2 = connect_client(stub->BoundPort());
  ASSERT_GE(c2, 0);
  const std::string req_kill = EncodePacket("k");
  ASSERT_EQ(::send(c2, req_kill.data(), req_kill.size(), 0), static_cast<ssize_t>(req_kill.size()));
  const prism::GdbAction a2 =
      stub->ServeUntilResume(prism::GdbStopReason::TRAP, 0, []() { return false; });
  EXPECT_EQ(a2, prism::GdbAction::KILL);
  ::close(c2);
}

}  // namespace
