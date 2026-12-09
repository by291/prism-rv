// =============================================================================
// tests/unit/test_gdb_stub.cpp — GDB RSP Codec, Protocol, & Machine Loop Tests
// =============================================================================

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <gtest/gtest.h>
#include <elfio/elfio.hpp>

#include "common/rv64_asm.hpp"
#include "common/wait_helpers.hpp"
#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "core/trap.hpp"
#include "debug/gdb_rsp.hpp"
#include "debug/gdb_stub.hpp"
#include "debug/gdb_target.hpp"
#include "debug/gdb_target_xml.hpp"
#include "ir/ir_builder.hpp"
#include "ir/ir_interpreter.hpp"
#include "jit/jit_target.hpp"
#include "machine/execution_engine.hpp"
#include "machine/gdb_adapter.hpp"
#include "machine/hart_context.hpp"
#include "machine/machine.hpp"
#include "mmu/address_space.hpp"

namespace {

using namespace prism::test_asm;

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
  std::string unescaped;
  ASSERT_TRUE(UnescapeBinary(escaped, unescaped));
  EXPECT_EQ(unescaped, raw);
  EXPECT_FALSE(UnescapeBinary("abc}", unescaped));  // Dangling escape prefix rejected.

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

  // Stray `$` mid-frame or during checksum restarts parsing cleanly for the subsequent valid frame.
  parser.Feed(AsBytes("$partial$OK#9a$bad#$OK#9a"));
  const auto e6 = parser.PopEvent();
  ASSERT_TRUE(e6.has_value());
  EXPECT_EQ(e6->kind, RspEventKind::PACKET);
  EXPECT_EQ(e6->payload, "OK");

  const auto e7 = parser.PopEvent();
  ASSERT_TRUE(e7.has_value());
  EXPECT_EQ(e7->kind, RspEventKind::BAD_CHECKSUM);

  const auto e8 = parser.PopEvent();
  ASSERT_TRUE(e8.has_value());
  EXPECT_EQ(e8->kind, RspEventKind::PACKET);
  EXPECT_EQ(e8->payload, "OK");
}

class MockGdbTarget : public prism::GdbTarget {
 public:
  struct HartRegs {
    std::array<uint64_t, 32> gpr{};
    std::array<uint64_t, 32> fpr{};
    uint64_t pc = 0x8000'0000ULL;
    uint64_t priv = 3ULL;
    std::unordered_map<uint16_t, uint64_t> csr_values;
    std::vector<uint8_t> mem;
    std::string extra_info;
  };

  explicit MockGdbTarget(prism::IsaConfig isa, uint32_t hart_count = 1U)
      : harts_(std::max<uint32_t>(1U, hart_count)), isa_(isa) {
    csrs_ = {
        {prism::csr::kFflags, "fflags"},   {prism::csr::kFrm, "frm"},
        {prism::csr::kFcsr, "fcsr"},       {prism::csr::kSatp, "satp"},
        {prism::csr::kMstatus, "mstatus"},
    };
    for (uint32_t h = 0U; h < harts_.size(); ++h) {
      harts_[h].csr_values[prism::csr::kSatp] = 0x8000'0000'0008'0001ULL + h;
      harts_[h].csr_values[prism::csr::kMstatus] = 0x0000'000A'0000'6000ULL;
      harts_[h].mem.resize(256, static_cast<uint8_t>(0x5AU + h));
      harts_[h].extra_info = "Hart " + std::to_string(h) + " (M)";
    }
  }

  const prism::IsaConfig& Isa() const noexcept override { return isa_; }

  std::span<const prism::GdbCsrEntry> CsrList() const noexcept override { return csrs_; }

  uint32_t HartCount() const noexcept override { return static_cast<uint32_t>(harts_.size()); }

  std::string ThreadExtraInfo(uint32_t hart_id) const override {
    return (hart_id < harts_.size()) ? harts_[hart_id].extra_info : "";
  }

  bool ReadReg(uint32_t hart_id, uint32_t regnum, std::vector<uint8_t>& out) const override {
    if (hart_id >= harts_.size()) {
      return false;
    }
    const HartRegs& h = harts_[hart_id];
    if (regnum < 32U) {
      return AppendLe64(h.gpr[regnum], out);
    }
    if (regnum == prism::kGdbRegPc) {
      return AppendLe64(h.pc, out);
    }
    if (regnum >= prism::kGdbRegFprBase && regnum < prism::kGdbRegFprBase + 32U &&
        isa_.Has(prism::IsaExt::F)) {
      const uint64_t val = h.fpr[regnum - prism::kGdbRegFprBase];
      return isa_.Has(prism::IsaExt::D) ? AppendLe64(val, out)
                                        : AppendLe32(static_cast<uint32_t>(val), out);
    }
    if (regnum == prism::kGdbRegPriv) {
      return AppendLe64(h.priv, out);
    }
    if (regnum > prism::kGdbRegCsrBase && regnum < prism::kGdbRegCsrBase + 4096U) {
      const auto it = h.csr_values.find(static_cast<uint16_t>(regnum - prism::kGdbRegCsrBase));
      if (it == h.csr_values.end()) {
        return false;
      }
      return AppendLe64(it->second, out);
    }
    return false;
  }

  bool WriteReg(uint32_t hart_id, uint32_t regnum, std::span<const uint8_t> data) override {
    if (hart_id >= harts_.size()) {
      return false;
    }
    if (fail_write_reg_.has_value() && regnum == *fail_write_reg_) {
      return false;
    }
    HartRegs& h = harts_[hart_id];
    if (regnum == 0U) {
      return data.size() == 8U;  // `x0` writes are architectural no-ops.
    }
    if (regnum < 32U && data.size() == 8U) {
      h.gpr[regnum] = ReadLe64(data);
      return true;
    }
    if (regnum == prism::kGdbRegPc && data.size() == 8U) {
      h.pc = ReadLe64(data);
      return true;
    }
    if (regnum >= prism::kGdbRegFprBase && regnum < prism::kGdbRegFprBase + 32U &&
        isa_.Has(prism::IsaExt::F)) {
      if (isa_.Has(prism::IsaExt::D) && data.size() == 8U) {
        h.fpr[regnum - prism::kGdbRegFprBase] = ReadLe64(data);
        return true;
      }
      if (!isa_.Has(prism::IsaExt::D) && data.size() == 4U) {
        h.fpr[regnum - prism::kGdbRegFprBase] = 0xFFFF'FFFF'0000'0000ULL | ReadLe32(data);
        return true;
      }
      return false;
    }
    if (regnum == prism::kGdbRegPriv && data.size() == 8U) {
      h.priv = ReadLe64(data);
      return true;
    }
    if (regnum > prism::kGdbRegCsrBase && regnum < prism::kGdbRegCsrBase + 4096U &&
        data.size() == 8U) {
      const uint16_t addr = static_cast<uint16_t>(regnum - prism::kGdbRegCsrBase);
      if (!h.csr_values.contains(addr)) {
        return false;
      }
      h.csr_values[addr] = ReadLe64(data);
      return true;
    }
    return false;
  }

  bool ReadMemory(uint32_t hart_id, prism::Addr vaddr, size_t len,
                  std::vector<uint8_t>& out) const override {
    if (hart_id >= harts_.size()) {
      return false;
    }
    const auto& mem = harts_[hart_id].mem;
    if (vaddr < 0x1000ULL || (vaddr - 0x1000ULL) + len > mem.size()) {
      return false;
    }
    const size_t off = static_cast<size_t>(vaddr - 0x1000ULL);
    out.assign(mem.begin() + static_cast<std::ptrdiff_t>(off),
               mem.begin() + static_cast<std::ptrdiff_t>(off + len));
    return true;
  }

  bool WriteMemory(uint32_t hart_id, prism::Addr vaddr, std::span<const uint8_t> data) override {
    if (hart_id >= harts_.size()) {
      return false;
    }
    auto& mem = harts_[hart_id].mem;
    if (vaddr < 0x1000ULL || (vaddr - 0x1000ULL) + data.size() > mem.size()) {
      return false;
    }
    const size_t off = static_cast<size_t>(vaddr - 0x1000ULL);
    std::memcpy(mem.data() + off, data.data(), data.size());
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

  bool AddWatchpoint(prism::Addr vaddr, uint64_t len, prism::WatchpointType type) override {
    const prism::Watchpoint wp{.addr = vaddr, .len = len, .type = type};
    if (std::find(watchpoints_.begin(), watchpoints_.end(), wp) == watchpoints_.end()) {
      watchpoints_.push_back(wp);
    }
    return true;
  }

  bool RemoveWatchpoint(prism::Addr vaddr, uint64_t len, prism::WatchpointType type) override {
    const prism::Watchpoint wp{.addr = vaddr, .len = len, .type = type};
    const auto it = std::find(watchpoints_.begin(), watchpoints_.end(), wp);
    if (it != watchpoints_.end()) {
      watchpoints_.erase(it);
    }
    return true;
  }

  void ClearAllBreakpoints() override {
    sw_bps_.clear();
    hw_bps_.clear();
    watchpoints_.clear();
  }

  std::vector<HartRegs> harts_;
  std::array<uint64_t, 32>& gpr_ = harts_[0].gpr;
  std::array<uint64_t, 32>& fpr_ = harts_[0].fpr;
  uint64_t& pc_ = harts_[0].pc;
  uint64_t& priv_ = harts_[0].priv;
  std::unordered_map<uint16_t, uint64_t>& csr_values_ = harts_[0].csr_values;
  std::vector<uint8_t>& mem_ = harts_[0].mem;
  std::unordered_set<prism::Addr> sw_bps_;
  std::unordered_set<prism::Addr> hw_bps_;
  std::vector<prism::Watchpoint> watchpoints_;
  std::optional<uint32_t> fail_write_reg_;

  void AddExtraCsr(uint16_t addr, const char* name) { csrs_.push_back({addr, name}); }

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
  EXPECT_EQ(stub->HandlePacketForTest("G" + g_reply + "00", prism::GdbStopReason::TRAP, action),
            "E01");  // Oversized `G` payload rejected.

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

  // Memory read/write (`m`, `M`, `X`), max packet size guard, and unmapped fault (`E14`).
  EXPECT_EQ(stub->HandlePacketForTest("M1000,4:deadbeef", prism::GdbStopReason::TRAP, action),
            "OK");
  EXPECT_EQ(stub->HandlePacketForTest("m1000,4", prism::GdbStopReason::TRAP, action), "deadbeef");
  EXPECT_EQ(stub->HandlePacketForTest("m1000,7ff", prism::GdbStopReason::TRAP, action), "E01");
  EXPECT_EQ(stub->HandlePacketForTest("m5000,4", prism::GdbStopReason::TRAP, action), "E14");

  // Breakpoints (`Z0`/`z0`, `Z1`/`z1`), watchpoints (`Z2`/`z2`), and unknown `Z5`.
  EXPECT_EQ(stub->HandlePacketForTest("Z0,80000040,4", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_TRUE(target.sw_bps_.contains(0x8000'0040ULL));
  EXPECT_EQ(stub->HandlePacketForTest("Z1,80000080,4", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_TRUE(target.hw_bps_.contains(0x8000'0080ULL));
  EXPECT_EQ(stub->HandlePacketForTest("Z2,80000080,4", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_EQ(target.watchpoints_.size(), 1U);
  EXPECT_EQ(stub->HandlePacketForTest("z2,80000080,4", prism::GdbStopReason::TRAP, action), "OK");
  EXPECT_TRUE(target.watchpoints_.empty());
  EXPECT_EQ(stub->HandlePacketForTest("Z5,80000080,4", prism::GdbStopReason::TRAP, action), "");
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
      stub->ServeUntilResume(prism::GdbStopReason::TRAP, 0U, 0, []() { return false; }).action;
  EXPECT_EQ(a1, prism::GdbAction::CONTINUE);
  EXPECT_TRUE(stub->HasClient());

  // Send async Ctrl-C (`0x03`) and verify `PollRunning()` detects it promptly.
  const uint8_t ctrl_c = 0x03U;
  ASSERT_EQ(::send(c1, &ctrl_c, 1, 0), 1);

  EXPECT_TRUE(prism::test::WaitUntil([&]() { return stub->PollRunning(); }));

  // Drop client 1 abruptly and verify a second client can reconnect cleanly.
  ::close(c1);
  EXPECT_TRUE(prism::test::WaitUntil([&]() {
    (void)stub->PollRunning();
    return !stub->HasClient();
  }));

  const int c2 = connect_client(stub->BoundPort());
  ASSERT_GE(c2, 0);
  const std::string req_kill = EncodePacket("k");
  ASSERT_EQ(::send(c2, req_kill.data(), req_kill.size(), 0), static_cast<ssize_t>(req_kill.size()));
  const prism::GdbAction a2 =
      stub->ServeUntilResume(prism::GdbStopReason::TRAP, 0U, 0, []() { return false; }).action;
  EXPECT_EQ(a2, prism::GdbAction::KILL);
  ::close(c2);
}

TEST(GdbStubTest, SocketsHaveCloseOnExecAndNonBlockingSet) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);
  auto stub_res = prism::GdbStub::Create("127.0.0.1:0", target);
  if (!stub_res.IsOk()) {
    GTEST_SKIP() << "Loopback socket bind unavailable in current environment: "
                 << stub_res.GetStatus().Message();
  }
  auto stub = std::move(stub_res).Value();

  // 1. Listening socket must carry both `FD_CLOEXEC` and `O_NONBLOCK`.
  const int listen_fd = stub->PollFd();
  ASSERT_GE(listen_fd, 0);
  const int listen_fd_flags = ::fcntl(listen_fd, F_GETFD, 0);
  ASSERT_GE(listen_fd_flags, 0);
  EXPECT_NE(listen_fd_flags & FD_CLOEXEC, 0);
  const int listen_fl_flags = ::fcntl(listen_fd, F_GETFL, 0);
  ASSERT_GE(listen_fl_flags, 0);
  EXPECT_NE(listen_fl_flags & O_NONBLOCK, 0);

  // 2. Accepted client socket must also carry both `FD_CLOEXEC` and `O_NONBLOCK`.
  const int client = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(client, 0);
  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(stub->BoundPort());
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::connect(client, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)), 0);

  ASSERT_TRUE(prism::test::WaitUntil([&]() {
    (void)stub->PollRunning();
    return stub->HasClient();
  }));

  const int accepted_fd = stub->PollFd();
  ASSERT_GE(accepted_fd, 0);
  ASSERT_NE(accepted_fd, listen_fd);
  const int accepted_fd_flags = ::fcntl(accepted_fd, F_GETFD, 0);
  ASSERT_GE(accepted_fd_flags, 0);
  EXPECT_NE(accepted_fd_flags & FD_CLOEXEC, 0);
  const int accepted_fl_flags = ::fcntl(accepted_fd, F_GETFL, 0);
  ASSERT_GE(accepted_fl_flags, 0);
  EXPECT_NE(accepted_fl_flags & O_NONBLOCK, 0);

  ::close(client);
}

TEST(GdbStubTest, PipelinedContinueAndCtrlCAndAckModeBadChecksumNack) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);
  auto stub_res = prism::GdbStub::Create("127.0.0.1:0", target);
  ASSERT_TRUE(stub_res.IsOk()) << stub_res.GetStatus().Message();
  auto stub = std::move(stub_res).Value();

  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(stub->BoundPort());
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)), 0);

  // 1. In default ACK mode, a bad checksum (`$?#00`) must receive `-`, then valid
  //    `$?#3f` receives `+` followed by `$T05thread:01;#...`, and pipelined `$c#63\x03`
  //    in the exact same buffer must still trigger `PollRunning() == true`.
  const std::string wire = "$?#00" + EncodePacket("?") + EncodePacket("c") + std::string("\x03", 1);
  ASSERT_EQ(::send(fd, wire.data(), wire.size(), 0), static_cast<ssize_t>(wire.size()));

  const prism::GdbAction act =
      stub->ServeUntilResume(prism::GdbStopReason::TRAP, 0U, 0, []() { return false; }).action;
  EXPECT_EQ(act, prism::GdbAction::CONTINUE);
  EXPECT_TRUE(stub->HasPendingEvents());

  // Read stub responses and verify `-` NACK preceded `+` ACK and stop reply.
  std::string recv_buf;
  struct pollfd pfd{};
  pfd.fd = fd;
  pfd.events = POLLIN;
  while (::poll(&pfd, 1, 50) > 0) {
    char tmp[256];
    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) {
      break;
    }
    recv_buf.append(tmp, static_cast<size_t>(n));
  }
  ASSERT_GE(recv_buf.size(), 2U);
  EXPECT_EQ(recv_buf[0], '-');
  EXPECT_EQ(recv_buf[1], '+');
  EXPECT_NE(recv_buf.find("$T05thread:01;#"), std::string::npos);

  // 2. Without sending any further bytes on the socket, `PollRunning()` must detect
  //    the already-buffered `0x03` from the pipelined `$c#63\x03` read!
  EXPECT_TRUE(stub->PollRunning());
  ::close(fd);
}

TEST(GdbStubTest, ConcurrentPollFdAndHasClientWithAcceptCloseIsRaceFree) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);
  auto stub_res = prism::GdbStub::Create("127.0.0.1:0", target);
  if (!stub_res.IsOk()) {
    GTEST_SKIP() << "Loopback socket bind unavailable in current environment: "
                 << stub_res.GetStatus().Message();
  }
  auto stub = std::move(stub_res).Value();
  const uint16_t port = stub->BoundPort();
  ASSERT_GT(port, 0U);

  std::atomic<bool> done{false};
  std::atomic<bool> saw_invalid_fd{false};
  std::thread reader([&]() {
    while (!done.load(std::memory_order_acquire)) {
      if (stub->PollFd() < 0) {
        saw_invalid_fd.store(true, std::memory_order_relaxed);
      }
      (void)stub->HasClient();
    }
  });

  for (int iter = 0; iter < 50; ++iter) {
    const int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_GE(cfd, 0);
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ASSERT_EQ(::connect(cfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)), 0);

    ASSERT_TRUE(prism::test::WaitUntil([&]() { return stub->PollRunning(); }));
    EXPECT_TRUE(stub->HasClient());

    ::close(cfd);
    ASSERT_TRUE(prism::test::WaitUntil([&]() {
      (void)stub->PollRunning();
      return !stub->HasClient();
    }));
  }

  done.store(true, std::memory_order_release);
  reader.join();
  EXPECT_FALSE(saw_invalid_fd.load(std::memory_order_relaxed));
}

// -----------------------------------------------------------------------------
// In-Process Machine + GdbStub Loopback Tests (JIT & IR_INTERP)
// -----------------------------------------------------------------------------

namespace {

std::string WriteTempRv64Elf(const std::string& name, uint64_t entry_pc,
                             const std::vector<uint32_t>& insns) {
  ELFIO::elfio writer;
  writer.create(ELFIO::ELFCLASS64, ELFIO::ELFDATA2LSB);
  writer.set_os_abi(ELFIO::ELFOSABI_NONE);
  writer.set_type(ELFIO::ET_EXEC);
  writer.set_machine(ELFIO::EM_RISCV);
  writer.set_entry(entry_pc);

  ELFIO::section* text = writer.sections.add(".text");
  text->set_type(ELFIO::SHT_PROGBITS);
  text->set_flags(ELFIO::SHF_ALLOC | ELFIO::SHF_EXECINSTR);
  text->set_addr_align(4);
  text->set_address(entry_pc);

  std::vector<char> bytes(insns.size() * 4U);
  for (size_t i = 0; i < insns.size(); ++i) {
    const uint32_t w = insns[i];
    bytes[i * 4U + 0U] = static_cast<char>(w & 0xFFU);
    bytes[i * 4U + 1U] = static_cast<char>((w >> 8) & 0xFFU);
    bytes[i * 4U + 2U] = static_cast<char>((w >> 16) & 0xFFU);
    bytes[i * 4U + 3U] = static_cast<char>((w >> 24) & 0xFFU);
  }
  text->set_data(bytes.data(), static_cast<ELFIO::Elf_Word>(bytes.size()));

  ELFIO::segment* seg = writer.segments.add();
  seg->set_type(ELFIO::PT_LOAD);
  seg->set_flags(ELFIO::PF_R | ELFIO::PF_X);
  seg->set_virtual_address(entry_pc);
  seg->set_physical_address(entry_pc);
  seg->set_align(0x1000);
  seg->add_section_index(text->get_index(), text->get_addr_align());

  const std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("prism_gdb_" + name + "_" + std::to_string(::getpid()) + ".elf");
  writer.save(path.string());
  return path.string();
}

// Tiny synchronous RSP test client talking over loopback TCP.
class TestRspClient {
 public:
  explicit TestRspClient(uint16_t port) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd_ < 0) {
      return;
    }
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  ~TestRspClient() {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }

  bool Connected() const noexcept { return fd_ >= 0; }

  bool SendRaw(std::string_view data) {
    size_t sent = 0;
    while (sent < data.size()) {
      const ssize_t n = ::send(fd_, data.data() + sent, data.size() - sent, 0);
      if (n <= 0) {
        return false;
      }
      sent += static_cast<size_t>(n);
    }
    return true;
  }

  bool SendPacket(std::string_view payload) { return SendRaw(EncodePacket(payload)); }

  // Generous 5-second default timeout preserves reliability under TSan/ASan runs.
  bool RecvPacket(std::string& out_payload, int timeout_ms = 5000) {
    for (;;) {
      while (const auto ev = parser_.PopEvent()) {
        if (ev->kind == RspEventKind::PACKET) {
          out_payload = ev->payload;
          return true;
        }
      }
      struct pollfd pfd{};
      pfd.fd = fd_;
      pfd.events = POLLIN;
      if (::poll(&pfd, 1, timeout_ms) <= 0) {
        return false;
      }
      uint8_t buf[512];
      const ssize_t n = ::recv(fd_, buf, sizeof(buf), 0);
      if (n <= 0) {
        return false;
      }
      parser_.Feed({buf, static_cast<size_t>(n)});
    }
  }

  bool Exchange(std::string_view payload, std::string& out_reply, int timeout_ms = 5000) {
    return SendPacket(payload) && RecvPacket(out_reply, timeout_ms);
  }

 private:
  int fd_ = -1;
  RspParser parser_;
};

}  // namespace

class GdbMachineTest : public ::testing::TestWithParam<prism::MachineConfig::ExecMode> {
 protected:
  void SetUp() override {
    if (GetParam() == prism::MachineConfig::ExecMode::JIT && !prism::HostHasJitBackend()) {
      GTEST_SKIP() << "Host JIT backend not yet implemented for this architecture";
    }
  }
};

TEST_P(GdbMachineTest, EntryPauseInspectStepBreakpointStepOverAndDetach) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  // Program:
  //   +0:  addi x10, x0, 0           (counter = 0)
  //   +4:  addi x11, x0, 3           (limit = 3)
  //   +8:  auipc x12, 0              (x12 = 0x8000_0008)
  //   +12: addi x12, x12, 24         (x12 = 0x8000_0020 = indirect callee)
  //   +16: addi x10, x10, 1          (loop head)
  //   +20: jalr x1, 0(x12)           (indirect call to +32; BP #1 here at +20)
  //   +24: blt  x10, x11, -8         (if x10 < 3 goto +16)
  //   +28: jal  x0, +12              (goto +40 poweroff)
  //   +32: addi x13, x13, 10         (indirect callee; BP #2 here at +32)
  //   +36: jalr x0, 0(x1)            (return to +24)
  //   +40: lui  x5, 0x100            (SifiveTest MMIO 0x100000)
  //   +44: lui  x6, 5                (0x5000)
  //   +48: addi x6, x6, 0x555        (0x5555 = SifiveTest PASS)
  //   +52: sw   x6, 0(x5)            (clean poweroff exit code 0)
  const std::vector<uint32_t> insns{
      Addi(10, 0, 0), Addi(11, 0, 3),  Auipc(12, 0U),     Addi(12, 12, 24), Addi(10, 10, 1),
      Jalr(1, 12, 0), Blt(10, 11, -8), Jal(0, 12),        Addi(13, 13, 10), Jalr(0, 1, 0),
      Lui(5, 0x100U), Lui(6, 5U),      Addi(6, 6, 0x555), Sw(6, 5, 0),
  };
  const std::string elf_path = WriteTempRv64Elf("bp_loop", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;

  auto machine_res = prism::Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const uint16_t port = machine->GdbBoundPort();
  ASSERT_GT(port, 0U);

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
  EXPECT_EQ(reply, "OK");

  // Entry pause at `0x8000_0000`.
  ASSERT_TRUE(client.Exchange("?", reply));
  EXPECT_EQ(reply, "T05thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry));

  // Single-step 1 instruction: `pc` moves to `0x8000_0004`.
  ASSERT_TRUE(client.Exchange("s", reply));
  EXPECT_EQ(reply, "T05thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 4ULL));

  // Set breakpoints at `+20` (mid-loop) and `+32` (indirect `jalr` target).
  ASSERT_TRUE(client.Exchange("Z0,80000014,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("Z0,80000020,4", reply));
  EXPECT_EQ(reply, "OK");

  // Continue -> hit `+20` (`x10 == 1`).
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 20ULL));
  ASSERT_TRUE(client.Exchange("pa", reply));
  EXPECT_EQ(reply, EncodeRegLe64(1ULL));

  // Continue directly from active BP at `+20` (step-over!) -> indirect `jalr` hits `+32`.
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 32ULL));

  // Continue directly from active BP at `+32` -> loops back and hits `+20` again (`x10 == 2`).
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 20ULL));
  ASSERT_TRUE(client.Exchange("pa", reply));
  EXPECT_EQ(reply, EncodeRegLe64(2ULL));

  // Detach clears breakpoints and lets guest finish cleanly via `SifiveTest`.
  ASSERT_TRUE(client.Exchange("D", reply));
  EXPECT_EQ(reply, "OK");

  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
  EXPECT_EQ(machine->Cpu().gpr[10], 3ULL);
  EXPECT_EQ(machine->Cpu().gpr[13], 30ULL);
}

TEST_P(GdbMachineTest, CtrlCInterruptsWfiAndSpinLoopAndKillExits) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  //   +0:  wfi
  //   +4:  jal x0, -4          (WFI loop)
  //   +8:  addi x10, x10, 1    (tight spin loop)
  //   +12: jal x0, -4
  const std::vector<uint32_t> insns{
      Wfi(),
      Jal(0, -4),
      Addi(10, 10, 1),
      Jal(0, -4),
  };
  const std::string elf_path = WriteTempRv64Elf("ctrlc_wfi", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;

  auto machine_res = prism::Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const uint16_t port = machine->GdbBoundPort();

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
  EXPECT_EQ(reply, "OK");

  // 1. Continue into `WFI` loop, wait briefly, interrupt with `Ctrl-C` (`0x03`).
  ASSERT_TRUE(client.SendPacket("c"));
  prism::test::SleepMs(20);
  ASSERT_TRUE(client.SendRaw("\x03"));
  ASSERT_TRUE(client.RecvPacket(reply));
  EXPECT_EQ(reply, "S02");

  // 2. Redirect `pc` to tight spin loop at `+8`, continue, interrupt with `Ctrl-C`.
  ASSERT_TRUE(client.Exchange("P20=" + EncodeRegLe64(kEntry + 8ULL), reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.SendPacket("c"));
  prism::test::SleepMs(20);
  ASSERT_TRUE(client.SendRaw("\x03"));
  ASSERT_TRUE(client.RecvPacket(reply));
  EXPECT_EQ(reply, "S02");

  ASSERT_TRUE(client.Exchange("pa", reply));
  uint64_t spin_count = 0;
  ASSERT_TRUE(DecodeRegLe64(reply, spin_count));
  EXPECT_GT(spin_count, 0ULL);

  // 3. Kill (`k`) terminates `Machine::Run()` cleanly with exit code 0.
  ASSERT_TRUE(client.SendPacket("k"));
  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
}

TEST_P(GdbMachineTest, SmpEntryFreezeSecondaryBreakpointCrossHartStepAndContinue) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  // Program for `--smp 2`:
  //   +0:  csrr x10, mhartid         (0xF1402573: x10 = hart_id)
  //   +4:  bne  x10, x0, +12         (Hart 1 -> +16; Hart 0 -> +8)
  //   +8:  addi x11, x11, 1          (Hart 0 spin loop)
  //   +12: jal  x0, -4               (Hart 0 -> +8)
  //   +16: addi x12, x0, 42          (Hart 1 unique path; BP set here)
  //   +20: addi x12, x12, 1          (x12 = 43)
  //   +24: lui  x5, 0x100            (SifiveTest 0x100000)
  //   +28: lui  x6, 5                (0x5000)
  //   +32: addi x6, x6, 0x555        (0x5555 PASS)
  //   +36: sw   x6, 0(x5)            (poweroff exit code 0)
  const std::vector<uint32_t> insns{
      Csrrs(10, prism::csr::kMhartid, 0),
      Bne(10, 0, 12),
      Addi(11, 11, 1),
      Jal(0, -4),
      Addi(12, 0, 42),
      Addi(12, 12, 1),
      Lui(5, 0x100U),
      Lui(6, 5U),
      Addi(6, 6, 0x555),
      Sw(6, 5, 0),
  };
  const std::string elf_path = WriteTempRv64Elf("smp_bp_step", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.num_harts = 2U;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;

  auto machine_res = prism::Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const uint16_t port = machine->GdbBoundPort();
  ASSERT_GT(port, 0U);

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
  EXPECT_EQ(reply, "OK");

  // 1. Entry pause freezes BOTH harts at `kEntry` before secondary threads spawn.
  ASSERT_TRUE(client.Exchange("?", reply));
  EXPECT_EQ(reply, "T05thread:01;");
  ASSERT_TRUE(client.Exchange("qfThreadInfo", reply));
  EXPECT_EQ(reply, "m01,02");

  ASSERT_TRUE(client.Exchange("Hg1", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry));

  ASSERT_TRUE(client.Exchange("Hg2", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry));

  // 2. `vCont;s:2;c` steps ONLY Hart 1 (`mhartid` -> `x10 == 1`, `pc == kEntry + 4`)
  //    while Hart 0 remains frozen at `kEntry`.
  ASSERT_TRUE(client.Exchange("vCont;s:2;c", reply));
  EXPECT_EQ(reply, "T05thread:02;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 4ULL));
  ASSERT_TRUE(client.Exchange("pa", reply));
  EXPECT_EQ(reply, EncodeRegLe64(1ULL));

  ASSERT_TRUE(client.Exchange("Hg1", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry));

  // 3. Set software breakpoint at `+16` (Hart 1's path) and continue -> Hart 1 stops.
  ASSERT_TRUE(client.Exchange("Z0,80000010,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:02;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 16ULL));

  // 4. Cross-hart step then continue WITHOUT removing the breakpoint:
  //    Step Hart 0 once (`vCont;s:1;c`), then send `c` -> Hart 1 must still step
  //    over its reported breakpoint at `+16` and power off the machine (`W00`).
  ASSERT_TRUE(client.Exchange("vCont;s:1;c", reply));
  EXPECT_EQ(reply, "T05thread:01;");
  ASSERT_TRUE(client.Exchange("Hg2", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 16ULL));

  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "W00");

  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
  EXPECT_EQ(machine->Cpu(1U).gpr[12], 43ULL);
}

TEST_P(GdbMachineTest, SmpCtrlCInterruptsWfiAndSpinningHartsAndAbruptDisconnectCleansUp) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  // Program for `--smp 2`:
  //   +0:  csrr x10, mhartid         (0xF1402573)
  //   +4:  bne  x10, x0, +12         (Hart 1 -> +16; Hart 0 -> +8)
  //   +8:  wfi                       (0x10500073: Hart 0 parks in WFI)
  //   +12: jal  x0, -4               (Hart 0 -> +8)
  //   +16: addi x11, x11, 1          (Hart 1 spins)
  //   +20: jal  x0, -4               (Hart 1 -> +16)
  const std::vector<uint32_t> insns{
      Csrrs(10, prism::csr::kMhartid, 0),
      Bne(10, 0, 12),
      Wfi(),
      Jal(0, -4),
      Addi(11, 11, 1),
      Jal(0, -4),
  };
  const std::string elf_path = WriteTempRv64Elf("smp_wfi_ctrlc", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.num_harts = 2U;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = false;  // Exercise `--gdb-nowait` late attach on SMP!

  auto machine_res = prism::Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const uint16_t port = machine->GdbBoundPort();
  ASSERT_GT(port, 0U);

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  // Wait briefly so Hart 0 enters WFI and Hart 1 spins before late-attaching.
  prism::test::SleepMs(15);

  {
    TestRspClient client1(port);
    ASSERT_TRUE(client1.Connected());

    std::string reply;
    ASSERT_TRUE(client1.Exchange("QStartNoAckMode", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client1.Exchange("?", reply));
    EXPECT_EQ(reply, "T02thread:01;");

    // Resume, let both harts run, then send async Ctrl-C (`0x03`).
    ASSERT_TRUE(client1.SendRaw(EncodePacket("c")));
    prism::test::SleepMs(15);
    ASSERT_TRUE(client1.SendRaw(std::string("\x03", 1)));
    ASSERT_TRUE(client1.RecvPacket(reply));
    EXPECT_EQ(reply, "T02thread:01;");

    // Insert a breakpoint on Hart 1's loop, resume, then drop the TCP socket
    // abruptly while harts are running to verify safepoint disconnect cleanup.
    ASSERT_TRUE(client1.Exchange("Z0,80000010,4", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client1.SendRaw(EncodePacket("c")));
    // Let client1's destructor close the socket abruptly mid-run.
  }

  // Allow the emulator's async poll loop to observe EOF and clear stale breakpoints.
  prism::test::SleepMs(20);

  // Reconnect a second client, verify `client1`'s stale breakpoint on Hart 1
  // was cleared (continuing does not hit `0x80000010`), and terminate via `k`.
  {
    TestRspClient client2(port);
    ASSERT_TRUE(client2.Connected());
    std::string reply;
    ASSERT_TRUE(client2.Exchange("QStartNoAckMode", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client2.Exchange("?", reply));
    EXPECT_EQ(reply, "T02thread:01;");

    ASSERT_TRUE(client2.SendRaw(EncodePacket("c")));
    prism::test::SleepMs(15);
    ASSERT_TRUE(client2.SendRaw(std::string("\x03", 1)));
    ASSERT_TRUE(client2.RecvPacket(reply));
    EXPECT_EQ(reply, "T02thread:01;");

    ASSERT_TRUE(client2.SendRaw(EncodePacket("k")));
  }

  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
}

TEST_P(GdbMachineTest, WatchpointsWriteReadAccessAmoCboZeroAndColocatedBreakpoint) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  constexpr uint64_t kDataAddr = 0x8000'1000ULL;

  // Program at `kEntry` (`0x8000'0000`):
  //   +0:  lui  x10, 0x80001         (sign-extended in RV64; clear upper 32 bits next)
  //   +4:  slli x10, x10, 32
  //   +8:  srli x10, x10, 32         (x10 = 0x8000'1000)
  //   +12: addi x11, x0, 0x11        (initial value = 0x11)
  //   +16: sd   x11, 0(x10)          (warmup store -> populates SoftTLB write_tag)
  //   +20: ld   x12, 0(x10)          (warmup load  -> populates SoftTLB read_tag)
  //   +24: addi x11, x0, 0x22        (Z0 breakpoint set here to arm watchpoints after warmup)
  //   +28: sd   x11, 0(x10)          (co-located Z0 BP + Z2 write watchpoint on 0x8000'1000)
  //   +32: ld   x13, 0(x10)          (Z3 read watchpoint on 0x8000'1000)
  //   +36: amoadd.d x14, x11, (x10)  (Z4 access watchpoint on 0x8000'1004..+4)
  //   +40: cbo.zero (x10)            (Z2 write watchpoint on 0x8000'1020)
  //   +44: lui  x5, 0x100            (SifiveTest 0x100000)
  //   +48: lui  x6, 5
  //   +52: addi x6, x6, 0x555
  //   +56: sw   x6, 0(x5)            (poweroff exit code 0)
  const std::vector<uint32_t> insns{
      Lui(10, 0x80001U), Slli(10, 10, 32U),   Srli(10, 10, 32U), Addi(11, 0, 0x11),
      Sd(11, 10, 0),     Ld(12, 10, 0),       Addi(11, 0, 0x22), Sd(11, 10, 0),
      Ld(13, 10, 0),     AmoaddD(14, 10, 11), CboZero(10),       Lui(5, 0x100U),
      Lui(6, 5U),        Addi(6, 6, 0x555),   Sw(6, 5, 0),
  };
  const std::string elf_path = WriteTempRv64Elf("gdb_watchpoints_all", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;

  auto machine_res = prism::Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const uint16_t port = machine->GdbBoundPort();

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
  EXPECT_EQ(reply, "OK");

  // 1. Run past SoftTLB warmup and pause at `+24` (`0x8000'0018`).
  ASSERT_TRUE(client.Exchange("Z0,80000018,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:01;");
  ASSERT_TRUE(client.Exchange("z0,80000018,4", reply));
  EXPECT_EQ(reply, "OK");

  // 2. Co-located `Z0` + `Z2` on `+28` (`sd x11, 0(x10)`):
  //    First `c` stops on `Z0` at `+28`; second `c` (WITHOUT removing either `Z0`
  //    or `Z2`) must report `T05watch:80001000;thread:01;` with memory still `0x11`,
  //    and third `c` (still with `Z2` armed!) must step over the watchpoint cleanly
  //    and commit `0x22`!
  ASSERT_TRUE(client.Exchange("Z0,8000001c,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("Z2,80001000,8", reply));
  EXPECT_EQ(reply, "OK");

  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 28ULL));

  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05watch:80001000;thread:01;");
  ASSERT_TRUE(client.Exchange("?", reply));
  EXPECT_EQ(reply, "T05watch:80001000;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 28ULL));
  // Pre-access guarantee: memory at `0x8000'1000` still holds `0x11`!
  ASSERT_TRUE(client.Exchange("m80001000,8", reply));
  EXPECT_EQ(reply, EncodeRegLe64(0x11ULL));

  // Remove `Z0`, keep `Z2` armed, add `Z3` on `0x8000'1000` -> `c` commits `sd`
  // (`0x22`) and stops on `+32` (`ld`) with `rwatch:80001000`.
  ASSERT_TRUE(client.Exchange("z0,8000001c,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("Z3,80001000,8", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05rwatch:80001000;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 32ULL));
  ASSERT_TRUE(client.Exchange("m80001000,8", reply));
  EXPECT_EQ(reply, EncodeRegLe64(0x22ULL));

  // 3. Remove `Z2`/`Z3`, add `Z4` access watchpoint on upper half `0x8000'1004` (len 4)
  //    and `Z2` write watchpoint on `0x8000'1020` (len 4, inside `cbo.zero` 64B block).
  ASSERT_TRUE(client.Exchange("z2,80001000,8", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("z3,80001000,8", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("Z4,80001004,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("Z2,80001020,4", reply));
  EXPECT_EQ(reply, "OK");

  // `amoadd.d` at `+36` overlaps `0x8000'1004` -> `T05awatch:80001004;thread:01;`.
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05awatch:80001004;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 36ULL));

  // Remove `Z4` (which also sits inside `cbo.zero`'s 64-byte block), then
  // continue: steps over `amoadd.d` (`0x22 + 0x22 == 0x44`) and hits `cbo.zero`
  // at `+40` via `Z2` on `0x8000'1020`.
  ASSERT_TRUE(client.Exchange("z4,80001004,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05watch:80001020;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 40ULL));
  ASSERT_TRUE(client.Exchange("m80001000,8", reply));
  EXPECT_EQ(reply, EncodeRegLe64(0x44ULL));

  // Final `c` steps over `cbo.zero` (zeroing `0x8000'1000`) and powers off (`W00`).
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "W00");

  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
  uint64_t final_word = 0xDEADULL;
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataAddr, 8, final_word));
  EXPECT_EQ(final_word, 0ULL);
  EXPECT_EQ(machine->Cpu().gpr[13], 0x22ULL);
  EXPECT_EQ(machine->Cpu().gpr[14], 0x22ULL);
}

TEST_P(GdbMachineTest, SmpSecondaryHartWatchpointLrScReservationAndAbruptDisconnect) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  constexpr uint64_t kSharedWord = 0x8000'1000ULL;

  // Program for `--smp 2`:
  //   +0:  csrr x10, mhartid
  //   +4:  bne  x10, x0, +12         (Hart 1 -> +16; Hart 0 -> +8)
  //   +8:  wfi                       (Hart 0 parks in WFI)
  //   +12: jal  x0, -4               (Hart 0 -> +8)
  //   +16: lui  x11, 0x80001
  //   +20: slli x11, x11, 32
  //   +24: srli x11, x11, 32         (x11 = 0x8000'1000)
  //   +28: addi x12, x0, 0x77
  //   +32: lr.d x13, (x11)           (Hart 1 reserves `kSharedWord`)
  //   +36: sc.d x14, x12, (x11)      (watched by `Z2`; reservation MUST survive GDB stop!)
  //   +40: addi x15, x15, 1          (post-SC spin loop on Hart 1; writes `kSharedWord+8`)
  //   +44: sd   x15, 8(x11)          (watched during abrupt-disconnect phase)
  //   +48: jal  x0, -8               (Hart 1 -> +40)
  const std::vector<uint32_t> insns{
      Csrrs(10, prism::csr::kMhartid, 0),
      Bne(10, 0, 12),
      Wfi(),
      Jal(0, -4),
      Lui(11, 0x80001U),
      Slli(11, 11, 32U),
      Srli(11, 11, 32U),
      Addi(12, 0, 0x77),
      LrD(13, 11),
      ScD(14, 11, 12),
      Addi(15, 15, 1),
      Sd(15, 11, 8),
      Jal(0, -8),
  };
  const std::string elf_path = WriteTempRv64Elf("smp_gdb_watchpoint", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.num_harts = 2U;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;

  auto machine_res = prism::Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const uint16_t port = machine->GdbBoundPort();

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  {
    TestRspClient client1(port);
    ASSERT_TRUE(client1.Connected());

    std::string reply;
    ASSERT_TRUE(client1.Exchange("QStartNoAckMode", reply));
    EXPECT_EQ(reply, "OK");

    // 1. Arm `Z2` write watchpoint on `kSharedWord` -> Hart 1 stops at `sc.d` (`+36`).
    ASSERT_TRUE(client1.Exchange("Z2,80001000,8", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client1.Exchange("c", reply));
    EXPECT_EQ(reply, "T05watch:80001000;thread:02;");
    ASSERT_TRUE(client1.Exchange("p20", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kEntry + 36ULL));
    ASSERT_TRUE(client1.Exchange("m80001000,8", reply));
    EXPECT_EQ(reply, EncodeRegLe64(0ULL));

    // Simulate GNU GDB `have_nonsteppable_watchpoint`: remove `z2`, `vCont;s:2;c`,
    // verify `sc.d` SUCCEEDED (`x14 == 0` AND `*[kSharedWord] == 0x77`!).
    ASSERT_TRUE(client1.Exchange("z2,80001000,8", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client1.Exchange("vCont;s:2;c", reply));
    EXPECT_EQ(reply, "T05thread:02;");
    ASSERT_TRUE(client1.Exchange("pe", reply));  // x14 = sc.d result (0 == success)
    EXPECT_EQ(reply, EncodeRegLe64(0ULL));
    ASSERT_TRUE(client1.Exchange("m80001000,8", reply));
    EXPECT_EQ(reply, EncodeRegLe64(0x77ULL));

    // 2. Arm `Z2` on `kSharedWord + 8`, resume, and abruptly drop `client1`!
    ASSERT_TRUE(client1.Exchange("Z2,80001008,8", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client1.SendRaw(EncodePacket("c")));
  }

  // Allow the emulator to detect EOF and clear `client1`'s watchpoints before reconnect.
  prism::test::SleepMs(20);

  // 3. Reconnect `client2`: verify stale watchpoint from `client1` was cleared
  //    (continuing for 15ms and sending Ctrl-C returns `T02thread:01;` without
  //    stopping on `80001008`), then terminate cleanly via `k`.
  {
    TestRspClient client2(port);
    ASSERT_TRUE(client2.Connected());
    std::string reply;
    ASSERT_TRUE(client2.Exchange("QStartNoAckMode", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client2.Exchange("?", reply));
    EXPECT_EQ(reply, "T02thread:01;");

    ASSERT_TRUE(client2.SendRaw(EncodePacket("c")));
    prism::test::SleepMs(15);
    ASSERT_TRUE(client2.SendRaw(std::string("\x03", 1)));
    ASSERT_TRUE(client2.RecvPacket(reply));
    EXPECT_EQ(reply, "T02thread:01;");

    ASSERT_TRUE(client2.SendRaw(EncodePacket("k")));
  }

  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);
  uint64_t written_val = 0;
  ASSERT_TRUE(machine->Bus().ReadPhys(kSharedWord, 8, written_val));
  EXPECT_EQ(written_val, 0x77ULL);
}

INSTANTIATE_TEST_SUITE_P(BothBackends, GdbMachineTest,
                         ::testing::Values(prism::MachineConfig::ExecMode::JIT,
                                           prism::MachineConfig::ExecMode::IR_INTERP));

TEST(GdbMachineReviewFixesTest, WarmedJumpCacheEvictedOnIndirectTargetBreakpoint) {
  if (!prism::HostHasJitBackend()) {
    GTEST_SKIP() << "Host JIT backend not yet implemented for this architecture";
  }

  constexpr uint64_t kEntry = 0x8000'0000ULL;
  // Loop that repeatedly invokes indirect callee at `+24` (`0x8000_0018`) to warm `JumpCache`:
  //   +0:  auipc x12, 0
  //   +4:  addi  x12, x12, 24        (x12 = 0x8000_0018)
  //   +8:  addi  x10, x10, 1         (loop head)
  //   +12: jalr  x1, 0(x12)          (indirect call -> warms JumpCache[+24])
  //   +16: jal   x0, -8              (loop forever -> +8)
  //   +20: addi  x0, x0, 0           (pad)
  //   +24: addi  x13, x13, 1         (indirect callee: BP will be inserted HERE after warmup!)
  //   +28: jalr  x0, 0(x1)           (return -> +16)
  const std::vector<uint32_t> insns{
      Auipc(12, 0U), Addi(12, 12, 24), Addi(10, 10, 1), Jalr(1, 12, 0), Jal(0, -8),
      Nop(),         Addi(13, 13, 1),  Jalr(0, 1, 0),
  };
  const std::string elf_path = WriteTempRv64Elf("warm_jumpcache_bp", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.exec_mode = prism::MachineConfig::ExecMode::JIT;
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;

  auto machine = prism::Machine::Create(cfg).Value();
  const uint16_t port = machine->GdbBoundPort();

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
  ASSERT_TRUE(client.SendPacket("c"));
  prism::test::SleepMs(20);  // Warm JumpCache on `+24` over thousands of iterations.
  ASSERT_TRUE(client.SendRaw("\x03"));
  ASSERT_TRUE(client.RecvPacket(reply));
  EXPECT_EQ(reply, "S02");

  // Insert `Z0` at indirect target `+24` (`0x8000_0018`) and continue under JIT.
  ASSERT_TRUE(client.Exchange("Z0,80000018,4", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("c", reply));
  EXPECT_EQ(reply, "T05swbreak:;thread:01;");
  ASSERT_TRUE(client.Exchange("p20", reply));
  EXPECT_EQ(reply, EncodeRegLe64(kEntry + 24ULL));

  ASSERT_TRUE(client.SendPacket("k"));
  runner.join();
  std::filesystem::remove(elf_path);
  ASSERT_TRUE(run_res.IsOk());
}

TEST(GdbMachineReviewFixesTest, NowaitLateAttachWakesWfiWithoutUnsolicitedStop) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  const std::vector<uint32_t> insns{
      Wfi(),       // wfi
      Jal(0, -4),  // j -4
  };
  const std::string elf_path = WriteTempRv64Elf("nowait_wfi", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.exec_mode = prism::HostHasJitBackend() ? prism::MachineConfig::ExecMode::JIT
                                                      : prism::MachineConfig::ExecMode::IR_INTERP;
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = false;  // `--gdb-nowait`: enter WFI immediately before client attaches.

  auto machine = prism::Machine::Create(cfg).Value();
  const uint16_t port = machine->GdbBoundPort();

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  prism::test::SleepMs(20);  // Let guest settle inside `HandleWfiIdle()`.

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  // Freshly attached client must NOT receive an unsolicited stop packet before `?`.
  std::string unsolicited;
  EXPECT_FALSE(client.RecvPacket(unsolicited, /*timeout_ms=*/60));

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
  EXPECT_EQ(reply, "OK");
  ASSERT_TRUE(client.Exchange("?", reply));
  EXPECT_EQ(reply, "S02");

  ASSERT_TRUE(client.SendPacket("k"));
  runner.join();
  std::filesystem::remove(elf_path);
  ASSERT_TRUE(run_res.IsOk());
}

TEST(GdbMachineReviewFixesTest, GdbWriteFrmInvalidFlushesVaddrCacheAndTrapsDynamicFp) {
  if (!prism::HostHasJitBackend()) {
    GTEST_SKIP() << "Host JIT backend not yet implemented for this architecture";
  }

  constexpr uint64_t kEntry = 0x8000'0000ULL;
  // Program in M-mode:
  //   +0:  auipc x5, 0
  //   +4:  addi  x5, x5, 40           (x5 = +40 = trap handler)
  //   +8:  csrrw x0, mtvec, x5        (0x305)
  //   +12: lui   x6, 6                (0x6000 = mstatus.FS Dirty)
  //   +16: csrrs x0, mstatus, x6      (0x300)
  //   +20: fadd.d f0, f0, f0, dyn     (loop head: dynamic `rm = 7` -> 0x02007053)
  //   +24: addi  x10, x10, 1
  //   +28: jal   x0, -8               (loop back to +20)
  //   +32: addi  x0, x0, 0
  //   +36: addi  x0, x0, 0
  //   +40: addi  x11, x0, 99          (trap handler: reached iff `fadd.d` trapped!)
  //   +44: lui   x5, 0x100            (SifiveTest 0x100000)
  //   +48: lui   x6, 5
  //   +52: addi  x6, x6, 0x555
  //   +56: sw    x6, 0(x5)            (clean poweroff exit code 0)
  const std::vector<uint32_t> insns{
      Auipc(5, 0U),
      Addi(5, 5, 40),
      Csrrw(0, prism::csr::kMtvec, 5),
      Lui(6, 6U),
      Csrrs(0, prism::csr::kMstatus, 6),
      FaddD(0, 0, 0, 7U),  // fadd.d f0, f0, f0, dyn (rm=7)
      Addi(10, 10, 1),
      Jal(0, -8),
      Nop(),
      Nop(),
      Addi(11, 0, 99),
      Lui(5, 0x100U),
      Lui(6, 5U),
      Addi(6, 6, 0x555),
      Sw(6, 5, 0),
  };
  const std::string elf_path = WriteTempRv64Elf("gdb_frm_flush", kEntry, insns);

  prism::MachineConfig cfg;
  cfg.boot.kernel_path = elf_path;
  cfg.platform.ram_mb = 8;
  cfg.platform.exec_mode = prism::MachineConfig::ExecMode::JIT;
  cfg.runtime.enable_stdin = false;
  cfg.debug.gdb_listen = "127.0.0.1:0";
  cfg.debug.gdb_wait = true;
  cfg.runtime.max_insns = 50'000'000ULL;  // Bounds test runtime if stale TB fails to trap.

  auto machine = prism::Machine::Create(cfg).Value();
  const uint16_t port = machine->GdbBoundPort();

  prism::Result<int> run_res = 1;
  std::thread runner([&]() { run_res = machine->Run(); });

  TestRspClient client(port);
  ASSERT_TRUE(client.Connected());

  std::string reply;
  ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));

  // Run the `fadd.d` loop under valid `frm = 0` so the TB at `+20` is compiled
  // and cached in `TbCache::vaddr_slots_` with `frm_invalid == 0`.
  ASSERT_TRUE(client.SendPacket("c"));
  prism::test::SleepMs(20);
  ASSERT_TRUE(client.SendRaw("\x03"));
  ASSERT_TRUE(client.RecvPacket(reply));
  EXPECT_EQ(reply, "S02");

  // Write reserved `frm = 5` via GDB `P` (`frm` CSR `0x002` -> regnum `65 + 2 = 67 = 0x43`).
  // Without `FlushVaddrJit()`, the stale `frm_invalid == 0` TB would keep spinning forever!
  ASSERT_TRUE(client.Exchange("P43=" + EncodeRegLe64(5ULL), reply));
  EXPECT_EQ(reply, "OK");

  // Detach -> `fadd.d` MUST immediately trap `ILLEGAL_INSTRUCTION` to `+40`,
  // setting `x11 = 99` and powering off cleanly via `SifiveTest`.
  ASSERT_TRUE(client.Exchange("D", reply));
  EXPECT_EQ(reply, "OK");

  runner.join();
  std::filesystem::remove(elf_path);

  ASSERT_TRUE(run_res.IsOk());
  EXPECT_EQ(run_res.Value(), 0);
  EXPECT_EQ(machine->Cpu().gpr[11], 99ULL);
}

TEST(GdbRspTest, OversizedPacketEmitsBadChecksumAndSwallowsRemainder) {
  RspParser parser;

  // Exceed `kMaxPacketBytes` and embed stray `+`, `0x03`, and `-` bytes in the tail
  // before the frame terminator `#00`, followed by a valid `$g#67` packet.
  std::string stream;
  stream.reserve(RspParser::kMaxPacketBytes + 64U);
  stream.push_back('$');
  stream.append(RspParser::kMaxPacketBytes + 16U, 'a');
  stream.append("+\x03-#00$g#67");

  parser.Feed(
      std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(stream.data()), stream.size()));

  // Must report a single `BAD_CHECKSUM` for the oversized frame without parsing
  // trailing body bytes (`+`, `0x03`, `-`) as stray events, then yield `"g"`.
  const auto e1 = parser.PopEvent();
  ASSERT_TRUE(e1.has_value());
  EXPECT_EQ(e1->kind, RspEventKind::BAD_CHECKSUM);

  const auto e2 = parser.PopEvent();
  ASSERT_TRUE(e2.has_value());
  EXPECT_EQ(e2->kind, RspEventKind::PACKET);
  EXPECT_EQ(e2->payload, "g");

  EXPECT_FALSE(parser.PopEvent().has_value());
}

TEST(GdbStubTest, XferFeaturesRespectsEscapedLengthBoundAndPacketSize) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);

  // Add enough CSR entries (including escapable `#`/`$` chars) to exceed the
  // 4096-byte advertised `PacketSize` and exercise binary-escape expansion.
  target.AddExtraCsr(0x101U, "csr#$special");
  for (uint16_t i = 0; i < 90U; ++i) {
    target.AddExtraCsr(static_cast<uint16_t>(0x800U + i), "long_csr_entry_name");
  }

  auto stub = prism::GdbStub::CreateForTest(target);
  prism::GdbAction action = prism::GdbAction::NONE;

  // Verify small chunk lengths (including `0`, `16`) and oversized requests
  // (`0x2000` > `PacketSize=4096`) never exceed the wire payload bound (`4092`).
  const std::string zero_len = stub->HandlePacketForTest("qXfer:features:read:target.xml:0,0",
                                                         prism::GdbStopReason::TRAP, action);
  EXPECT_EQ(zero_len, "m");

  const std::string big_req = stub->HandlePacketForTest(
      "qXfer:features:read:riscv-64bit-csr.xml:0,2000", prism::GdbStopReason::TRAP, action);
  ASSERT_FALSE(big_req.empty());
  EXPECT_LE(big_req.size(), 4092U);
  EXPECT_EQ(big_req[0], 'm');

  // Paginate the entire `riscv-64bit-csr.xml` in 16-byte slices and verify every
  // escaped chunk stays within `1 + 16` bytes and reassembles losslessly.
  std::string reassembled;
  uint64_t offset = 0;
  for (int iter = 0; iter < 2048; ++iter) {
    const std::string req = fmt::format("qXfer:features:read:riscv-64bit-csr.xml:{:x},10", offset);
    const std::string reply = stub->HandlePacketForTest(req, prism::GdbStopReason::TRAP, action);
    ASSERT_FALSE(reply.empty());
    ASSERT_TRUE(reply[0] == 'm' || reply[0] == 'l');
    EXPECT_LE(reply.size(), 1U + 16U);

    std::string unescaped;
    ASSERT_TRUE(prism::gdb::UnescapeBinary(std::string_view(reply).substr(1U), unescaped));
    ASSERT_FALSE(unescaped.empty());
    reassembled.append(unescaped);
    offset += unescaped.size();
    if (reply[0] == 'l') {
      break;
    }
  }

  EXPECT_NE(reassembled.find("csr#$special"), std::string::npos);
  EXPECT_NE(reassembled.find("</feature>"), std::string::npos);
}

TEST(GdbStubTest, WriteAllRegsRollsBackOnMidLoopFailure) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa);
  auto stub = prism::GdbStub::CreateForTest(target);

  // Seed distinctive initial values for `x1..x12` and `pc`.
  prism::GdbAction action = prism::GdbAction::NONE;
  for (uint32_t r = 1U; r <= 12U; ++r) {
    const std::string pkt = fmt::format("P{:x}={}", r, EncodeRegLe64(0x1000ULL + r));
    ASSERT_EQ(stub->HandlePacketForTest(pkt, prism::GdbStopReason::TRAP, action), "OK");
  }
  ASSERT_EQ(stub->HandlePacketForTest("P20=" + EncodeRegLe64(0x8000'1234ULL),
                                      prism::GdbStopReason::TRAP, action),
            "OK");

  // Inject a write failure at register 10 and send a `G` packet modifying all 33 regs.
  target.fail_write_reg_ = 10U;
  std::string g_write = "G";
  for (uint32_t r = 0U; r < 33U; ++r) {
    g_write.append(EncodeRegLe64(0xDEAD'0000ULL + r));
  }

  EXPECT_EQ(stub->HandlePacketForTest(g_write, prism::GdbStopReason::TRAP, action), "E01");

  // Registers `x1..x9` written before the failure at `x10` must be rolled back!
  for (uint32_t r = 1U; r <= 12U; ++r) {
    EXPECT_EQ(target.gpr_[r], 0x1000ULL + r) << "Register x" << r << " was not rolled back";
  }
  EXPECT_EQ(target.pc_, 0x8000'1234ULL);
}

TEST(GdbStubTest, MultiHartThreadQueriesSelectionVContAndStopReplies) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  MockGdbTarget target(isa, /*hart_count=*/3U);
  target.harts_[0].gpr[10] = 0x1000'0000'0000'0001ULL;
  target.harts_[1].gpr[10] = 0x2000'0000'0000'0002ULL;
  target.harts_[2].gpr[10] = 0x3000'0000'0000'0003ULL;
  target.harts_[1].pc = 0x8000'2222ULL;
  target.harts_[2].pc = 0x8000'3333ULL;
  target.harts_[1].extra_info = "Hart 1 (S, WFI)";

  auto stub = prism::GdbStub::CreateForTest(target);
  ASSERT_NE(stub, nullptr);

  prism::GdbResumeRequest req{};

  // 1. Thread enumeration, thread-alive queries, and `qThreadExtraInfo`.
  EXPECT_EQ(stub->HandlePacketForTest("qfThreadInfo", prism::GdbStopReason::TRAP, req, 0U),
            "m01,02,03");
  EXPECT_EQ(stub->HandlePacketForTest("qsThreadInfo", prism::GdbStopReason::TRAP, req, 0U), "l");
  EXPECT_EQ(stub->HandlePacketForTest("qC", prism::GdbStopReason::TRAP, req, 0U), "QC01");

  EXPECT_EQ(stub->HandlePacketForTest("T01", prism::GdbStopReason::TRAP, req, 0U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("T2", prism::GdbStopReason::TRAP, req, 0U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("T03", prism::GdbStopReason::TRAP, req, 0U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("T04", prism::GdbStopReason::TRAP, req, 0U), "E01");
  EXPECT_EQ(stub->HandlePacketForTest("T0", prism::GdbStopReason::TRAP, req, 0U), "E01");

  const std::string extra_hex =
      stub->HandlePacketForTest("qThreadExtraInfo,2", prism::GdbStopReason::TRAP, req, 0U);
  std::vector<uint8_t> extra_bytes;
  ASSERT_TRUE(HexToBytes(extra_hex, extra_bytes));
  EXPECT_EQ(std::string(extra_bytes.begin(), extra_bytes.end()), "Hart 1 (S, WFI)");
  EXPECT_EQ(stub->HandlePacketForTest("qThreadExtraInfo,9", prism::GdbStopReason::TRAP, req, 0U),
            "E01");

  // 2. Thread-tagged stop replies on multi-hart targets (including `T02thread:..;`).
  EXPECT_EQ(stub->HandlePacketForTest("?", prism::GdbStopReason::SW_BREAK, req, 1U),
            "T05swbreak:;thread:02;");
  EXPECT_EQ(stub->HandlePacketForTest("?", prism::GdbStopReason::HW_BREAK, req, 2U),
            "T05hwbreak:;thread:03;");
  EXPECT_EQ(stub->HandlePacketForTest("?", prism::GdbStopReason::INTERRUPT, req, 2U),
            "T02thread:03;");

  // 3. `Hg<tid>` routes register & memory reads/writes independently per hart.
  EXPECT_EQ(stub->HandlePacketForTest("Hg2", prism::GdbStopReason::TRAP, req, 1U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("qC", prism::GdbStopReason::TRAP, req, 1U), "QC02");
  EXPECT_EQ(stub->HandlePacketForTest("pa", prism::GdbStopReason::TRAP, req, 1U),
            EncodeRegLe64(0x2000'0000'0000'0002ULL));
  EXPECT_EQ(stub->HandlePacketForTest("p20", prism::GdbStopReason::TRAP, req, 1U),
            EncodeRegLe64(0x8000'2222ULL));
  EXPECT_EQ(stub->HandlePacketForTest("m1000,2", prism::GdbStopReason::TRAP, req, 1U), "5b5b");

  // Mutating Hart 2 (`tid = 3`) leaves Hart 0 and Hart 1 untouched.
  EXPECT_EQ(stub->HandlePacketForTest("Hg03", prism::GdbStopReason::TRAP, req, 1U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("Pa=" + EncodeRegLe64(0xCAFE'BABEULL),
                                      prism::GdbStopReason::TRAP, req, 1U),
            "OK");
  EXPECT_EQ(target.harts_[2].gpr[10], 0xCAFE'BABEULL);
  EXPECT_EQ(target.harts_[1].gpr[10], 0x2000'0000'0000'0002ULL);
  EXPECT_EQ(target.harts_[0].gpr[10], 0x1000'0000'0000'0001ULL);

  // Wildcard `Hg0` resets general selection back to `stop_hart`; out-of-range fails.
  EXPECT_EQ(stub->HandlePacketForTest("Hg0", prism::GdbStopReason::TRAP, req, 1U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("qC", prism::GdbStopReason::TRAP, req, 1U), "QC02");
  EXPECT_EQ(stub->HandlePacketForTest("Hg4", prism::GdbStopReason::TRAP, req, 1U), "E01");

  // 4. `Hc<tid>` + legacy `s` and multi-clause `vCont` target selection.
  EXPECT_EQ(stub->HandlePacketForTest("Hc3", prism::GdbStopReason::TRAP, req, 0U), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("s", prism::GdbStopReason::TRAP, req, 0U), "");
  EXPECT_EQ(req.action, prism::GdbAction::STEP);
  EXPECT_EQ(req.target_hart, 2U);

  // GNU GDB default `stepi` on Thread 2 sends `vCont;s:2;c` -> must step Hart 1.
  EXPECT_EQ(stub->HandlePacketForTest("vCont;s:2;c", prism::GdbStopReason::TRAP, req, 0U), "");
  EXPECT_EQ(req.action, prism::GdbAction::STEP);
  EXPECT_EQ(req.target_hart, 1U);

  EXPECT_EQ(stub->HandlePacketForTest("vCont;c:1;s:3", prism::GdbStopReason::TRAP, req, 0U), "");
  EXPECT_EQ(req.action, prism::GdbAction::STEP);
  EXPECT_EQ(req.target_hart, 2U);

  EXPECT_EQ(stub->HandlePacketForTest("vCont;c", prism::GdbStopReason::TRAP, req, 1U), "");
  EXPECT_EQ(req.action, prism::GdbAction::CONTINUE);
  EXPECT_EQ(req.target_hart, 1U);

  // Reject invalid `vCont` thread IDs and malformed signal clauses.
  EXPECT_EQ(stub->HandlePacketForTest("vCont;s:4;c", prism::GdbStopReason::TRAP, req, 0U), "E01");
  EXPECT_EQ(stub->HandlePacketForTest("vCont;Szz:1", prism::GdbStopReason::TRAP, req, 0U), "E01");
}

TEST(GdbStubTest, WatchpointProtocolDispatchAndStopReplies) {
  const auto isa = prism::IsaConfig::Parse("rv64gc").Value();
  MockGdbTarget target(isa, /*hart_count=*/2U);
  auto stub = prism::GdbStub::CreateForTest(target);

  prism::GdbResumeRequest req{};
  EXPECT_EQ(stub->HandlePacketForTest("Z2,80001000,8", prism::GdbStopReason::TRAP, req), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("Z3,80002000,4", prism::GdbStopReason::TRAP, req), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("Z4,80003000,10;X1,0", prism::GdbStopReason::TRAP, req),
            "OK");
  EXPECT_EQ(target.watchpoints_.size(), 3U);
  EXPECT_EQ(target.watchpoints_[0].type, prism::WatchpointType::WRITE);
  EXPECT_EQ(target.watchpoints_[1].type, prism::WatchpointType::READ);
  EXPECT_EQ(target.watchpoints_[2].type, prism::WatchpointType::ACCESS);
  EXPECT_EQ(target.watchpoints_[2].len, 0x10ULL);

  // Zero-length or malformed watchpoints are rejected with `E01`; unknown type returns `""`.
  EXPECT_EQ(stub->HandlePacketForTest("Z2,80001000,0", prism::GdbStopReason::TRAP, req), "E01");
  EXPECT_EQ(stub->HandlePacketForTest("Z2,zzzz,4", prism::GdbStopReason::TRAP, req), "E01");
  EXPECT_EQ(stub->HandlePacketForTest("Z5,80001000,4", prism::GdbStopReason::TRAP, req), "");

  // Stop-reply formatting for `WATCH_WRITE`, `WATCH_READ`, `WATCH_ACCESS` on Thread 2.
  EXPECT_EQ(
      stub->HandlePacketForTest("?", prism::GdbStopReason::WATCH_WRITE, req, 1U, 0x8000'1004ULL),
      "T05watch:80001004;thread:02;");
  EXPECT_EQ(
      stub->HandlePacketForTest("?", prism::GdbStopReason::WATCH_READ, req, 0U, 0x8000'2000ULL),
      "T05rwatch:80002000;thread:01;");
  EXPECT_EQ(
      stub->HandlePacketForTest("?", prism::GdbStopReason::WATCH_ACCESS, req, 1U, 0x8000'3008ULL),
      "T05awatch:80003008;thread:02;");

  EXPECT_EQ(stub->HandlePacketForTest("z2,80001000,8", prism::GdbStopReason::TRAP, req), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("z3,80002000,4", prism::GdbStopReason::TRAP, req), "OK");
  EXPECT_EQ(stub->HandlePacketForTest("z4,80003000,10", prism::GdbStopReason::TRAP, req), "OK");
  EXPECT_TRUE(target.watchpoints_.empty());
}

// Ensures GDB test runner threads are cleanly stopped/joined and temporary
// ELF files removed even if an early `ASSERT_*` aborts the test body.
struct ScopedGdbTestRunner {
  TestRspClient& client;
  std::thread& runner;
  const std::string& elf_path;
  bool joined = false;

  void Join() {
    if (!joined && runner.joinable()) {
      runner.join();
      joined = true;
    }
  }

  ~ScopedGdbTestRunner() {
    if (!joined) {
      if (client.Connected()) {
        (void)client.SendRaw("\x03");
        std::string drain;
        (void)client.RecvPacket(drain, 200);
        (void)client.SendPacket("k");
      }
      if (runner.joinable()) {
        runner.join();
      }
    }
    std::filesystem::remove(elf_path);
  }
};

TEST(GdbMachineReviewFixesTest, WatchpointFiresAcrossSubPagePmpExecuteBoundaryInJit) {
  if (!prism::HostHasJitBackend()) {
    GTEST_SKIP() << "Host JIT backend not yet implemented for this architecture";
  }

  constexpr uint64_t kEntry = 0x8000'0000ULL;
  constexpr uint64_t kTrapHandler = 0x8000'0400ULL;
  constexpr uint64_t kSFullCode = 0x8000'1000ULL;
  constexpr uint64_t kSSubCode = 0x8000'2000ULL;
  constexpr uint64_t kDataAddr = 0x8000'4000ULL;

  auto emit_li32 = [](std::vector<uint32_t>& code, prism::RegIdx rd, uint32_t val) {
    const int32_t lo = static_cast<int32_t>(val << 20) >> 20;
    const uint32_t hi = (val - static_cast<uint32_t>(lo)) >> 12;
    code.push_back(Lui(rd, hi));
    if (lo != 0) {
      code.push_back(Addi(rd, rd, lo));
    }
    if ((val & 0x8000'0000U) != 0U) {
      code.push_back(Slli(rd, rd, 32U));
      code.push_back(Srli(rd, rd, 32U));
    }
  };

  std::vector<uint32_t> insns(0x2100U / 4U, 0U);
  auto write_prog = [&](uint64_t addr, const std::vector<uint32_t>& prog) {
    const size_t base_idx = static_cast<size_t>((addr - kEntry) / 4ULL);
    ASSERT_LE(base_idx + prog.size(), insns.size());
    std::copy(prog.begin(), prog.end(), insns.begin() + static_cast<std::ptrdiff_t>(base_idx));
  };

  // M-mode startup (`0x8000'0000`): park secondary harts in `WFI`, configure
  // sub-page 32-byte NAPOT execute Entry 0 (`[0x8000'2000..0x8000'201F]`), full
  // 4 KiB R|W data Entry 1 (`0x8000'4000`), and full 4 KiB R|X Entry 2
  // (`0x8000'1000`), then `mret` to S-mode at `kSFullCode`.
  {
    std::vector<uint32_t> boot;
    boot.push_back(Csrrs(10, prism::csr::kMhartid, 0));  // csrr x10, mhartid
    const size_t bne_idx = boot.size();
    boot.push_back(0U);
    emit_li32(boot, 5, static_cast<uint32_t>(kTrapHandler));
    boot.push_back(Csrrw(0, prism::csr::kMtvec, 5));
    emit_li32(boot, 5, static_cast<uint32_t>((kSSubCode >> 2) | 0x3ULL));
    boot.push_back(Csrrw(0, prism::csr::kPmpaddr0, 5));
    emit_li32(boot, 5, static_cast<uint32_t>((kDataAddr >> 2) | 0x1FFULL));
    boot.push_back(Csrrw(0, static_cast<uint16_t>(prism::csr::kPmpaddr0 + 1U), 5));
    emit_li32(boot, 5, static_cast<uint32_t>((kSFullCode >> 2) | 0x1FFULL));
    boot.push_back(Csrrw(0, static_cast<uint16_t>(prism::csr::kPmpaddr0 + 2U), 5));
    const uint32_t cfg0 =
        static_cast<uint32_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpX) |
        (static_cast<uint32_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpW)
         << 8) |
        (static_cast<uint32_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpX)
         << 16);
    emit_li32(boot, 5, cfg0);
    boot.push_back(Csrrw(0, prism::csr::kPmpcfg0, 5));
    emit_li32(boot, 10, static_cast<uint32_t>(kDataAddr));
    boot.push_back(Addi(11, 0, 0x55));
    emit_li32(boot, 13, static_cast<uint32_t>(kSSubCode + 8ULL));
    boot.push_back(Lui(5, 1U));
    boot.push_back(Srli(5, 5, 1U));  // 0x800 (`MPP = S`)
    boot.push_back(Csrrw(0, prism::csr::kMstatus, 5));
    emit_li32(boot, 5, static_cast<uint32_t>(kSFullCode));
    boot.push_back(Csrrw(0, prism::csr::kMepc, 5));
    boot.push_back(Mret());
    const size_t park_idx = boot.size();
    boot[bne_idx] = Bne(10, 0, static_cast<int32_t>((park_idx - bne_idx) * 4U));
    boot.push_back(Wfi());
    boot.push_back(Jal(0, -4));
    write_prog(kEntry, boot);
  }

  // M-mode trap handler (`0x8000'0400`): record `mcause` in `x15` and power off.
  write_prog(kTrapHandler, {
                               Csrrs(15, prism::csr::kMcause, 0),
                               Lui(5, 0x100U),
                               Lui(6, 5U),
                               Addi(6, 6, 0x555),
                               Sw(6, 5, 0),
                               Jal(0, 0),
                           });

  // S-mode full-page code (`0x8000'1000`): exercises `DIRECT_UNCHAINED` and
  // `INDIRECT_MISS` `ResolveTb` transitions into the sub-page PMP region.
  write_prog(kSFullCode, {
                             Jal(0, 0x1000),     // -> `0x8000'2000`
                             Addi(12, 0, 0x66),  // x12 = 0x66
                             Jalr(0, 13, 0),     // jalr x0, 0(x13) -> `0x8000'2008`
                         });

  // S-mode sub-page PMP NAPOT code (`0x8000'2000..0x8000'201F`): forces
  // `!pmp_exec_uniform` IR fallback in `ResolveTb` across all 3 call sites.
  write_prog(kSSubCode, {
                            Sd(11, 10, 0),    // +0:  sd x11, 0(x10) (via DIRECT_UNCHAINED)
                            Jal(0, -0x1000),  // +4:  jal -> `0x8000'1004`
                            Sd(12, 10, 0),    // +8:  sd x12, 0(x10) (via INDIRECT_MISS)
                            Sd(11, 10, 0),    // +12: sd x11, 0(x10) (via top-of-loop ResolveTb)
                            Ecall(),          // +16: ecall -> M-mode poweroff
                        });

  for (const uint32_t num_harts : {1U, 2U}) {
    SCOPED_TRACE("num_harts=" + std::to_string(num_harts));
    const std::string elf_path =
        WriteTempRv64Elf("pmp_subpage_watch_" + std::to_string(num_harts), kEntry, insns);

    prism::MachineConfig cfg;
    cfg.boot.kernel_path = elf_path;
    cfg.platform.ram_mb = 8;
    cfg.platform.num_harts = num_harts;
    cfg.platform.exec_mode = prism::MachineConfig::ExecMode::JIT;
    cfg.runtime.enable_stdin = false;
    cfg.debug.gdb_listen = "127.0.0.1:0";
    cfg.debug.gdb_wait = true;

    auto machine_res = prism::Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    auto machine = std::move(machine_res).Value();
    const uint16_t port = machine->GdbBoundPort();
    ASSERT_GT(port, 0U);

    prism::Result<int> run_res = 1;
    std::thread runner([&]() { run_res = machine->Run(); });

    TestRspClient client(port);
    ScopedGdbTestRunner runner_guard{client, runner, elf_path};
    ASSERT_TRUE(client.Connected());

    std::string reply;
    ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
    EXPECT_EQ(reply, "OK");

    ASSERT_TRUE(client.Exchange("Z2,80004000,8", reply));
    EXPECT_EQ(reply, "OK");

    auto expect_watch_at = [&](uint64_t expected_pc, uint64_t expected_mem) {
      ASSERT_TRUE(client.SendPacket("c"));
      ASSERT_TRUE(client.RecvPacket(reply, /*timeout_ms=*/2000))
          << "Timed out waiting for watchpoint stop at pc=0x" << std::hex << expected_pc;
      ASSERT_EQ(reply, "T05watch:80004000;thread:01;");
      ASSERT_TRUE(client.Exchange("p20", reply));
      EXPECT_EQ(reply, EncodeRegLe64(expected_pc));
      ASSERT_TRUE(client.Exchange("m80004000,8", reply));
      EXPECT_EQ(reply, EncodeRegLe64(expected_mem));
    };

    ASSERT_NO_FATAL_FAILURE(expect_watch_at(kSSubCode, 0ULL));
    ASSERT_NO_FATAL_FAILURE(expect_watch_at(kSSubCode + 8ULL, 0x55ULL));
    ASSERT_NO_FATAL_FAILURE(expect_watch_at(kSSubCode + 12ULL, 0x66ULL));

    ASSERT_TRUE(client.Exchange("c", reply));
    EXPECT_EQ(reply, "W00");

    runner_guard.Join();

    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(machine->Cpu(0U).gpr[15],
              static_cast<uint64_t>(prism::ExceptionCode::ENVIRONMENT_CALL_FROM_S));
    uint64_t final_word = 0;
    ASSERT_TRUE(machine->Bus().ReadPhys(kDataAddr, 8, final_word));
    EXPECT_EQ(final_word, 0x55ULL);
  }
}

TEST(GdbMachineReviewFixesTest, MultiHartContinueStepsOverWatchpointOnNonCurrentSiblingHart) {
  constexpr uint64_t kEntry = 0x8000'0000ULL;
  constexpr uint64_t kDataAddr = 0x8000'1000ULL;
  // Program for `--smp 2`:
  //   +0:  csrr x10, mhartid
  //   +4:  bne  x10, x0, +12         (Hart 1 -> +16; Hart 0 -> +8)
  //   +8:  addi x11, x11, 1          (Hart 0 spin loop)
  //   +12: jal  x0, -4
  //   +16: lui  x12, 0x80001
  //   +20: slli x12, x12, 32
  //   +24: srli x12, x12, 32         (x12 = 0x8000'1000)
  //   +28: addi x13, x0, 0x42        (x13 = 0x42)
  //   +32: sd   x13, 0(x12)          (Hart 1 watched store executed once)
  //   +36: addi x14, x0, 99          (post-store sentinel)
  //   +40: lui  x5, 0x100            (SifiveTest 0x100000)
  //   +44: lui  x6, 5
  //   +48: addi x6, x6, 0x555
  //   +52: sw   x6, 0(x5)            (poweroff exit code 0)
  const std::vector<uint32_t> insns{
      Csrrs(10, prism::csr::kMhartid, 0),
      Bne(10, 0, 12),
      Addi(11, 11, 1),
      Jal(0, -4),
      Lui(12, 0x80001U),
      Slli(12, 12, 32U),
      Srli(12, 12, 32U),
      Addi(13, 0, 0x42),
      Sd(13, 12, 0),
      Addi(14, 0, 99),
      Lui(5, 0x100U),
      Lui(6, 5U),
      Addi(6, 6, 0x555),
      Sw(6, 5, 0),
  };

  std::vector<prism::MachineConfig::ExecMode> modes{prism::MachineConfig::ExecMode::IR_INTERP};
  if (prism::HostHasJitBackend()) {
    modes.push_back(prism::MachineConfig::ExecMode::JIT);
  }

  for (const auto mode : modes) {
    const std::string elf_path = WriteTempRv64Elf("smp_sibling_watch_stepover", kEntry, insns);

    prism::MachineConfig cfg;
    cfg.boot.kernel_path = elf_path;
    cfg.platform.ram_mb = 8;
    cfg.platform.num_harts = 2U;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_stdin = false;
    cfg.debug.gdb_listen = "127.0.0.1:0";
    cfg.debug.gdb_wait = true;

    auto machine_res = prism::Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    auto machine = std::move(machine_res).Value();
    const uint16_t port = machine->GdbBoundPort();

    prism::Result<int> run_res = 1;
    std::thread runner([&]() { run_res = machine->Run(); });

    TestRspClient client(port);
    ScopedGdbTestRunner runner_guard{client, runner, elf_path};
    ASSERT_TRUE(client.Connected());

    std::string reply;
    ASSERT_TRUE(client.Exchange("QStartNoAckMode", reply));
    EXPECT_EQ(reply, "OK");

    // Arm `Z2` write watchpoint on `0x8000'1000`.
    ASSERT_TRUE(client.Exchange("Z2,80001000,8", reply));
    EXPECT_EQ(reply, "OK");

    // Step Hart 1 (`vCont;s:2`) through `+0, +4, +16, +20, +24, +28` (6 instructions)
    // until it reaches `+32` (`sd x13, 0(x12)`), then one more `vCont;s:2` hits `watch:`.
    for (int step = 0; step < 6; ++step) {
      ASSERT_TRUE(client.Exchange("vCont;s:2", reply));
      EXPECT_EQ(reply, "T05thread:02;");
    }
    ASSERT_TRUE(client.Exchange("vCont;s:2", reply));
    EXPECT_EQ(reply, "T05watch:80001000;thread:02;");

    // Verify Hart 1 stopped pre-access at `+32`.
    ASSERT_TRUE(client.Exchange("Hg2", reply));
    EXPECT_EQ(reply, "OK");
    ASSERT_TRUE(client.Exchange("p20", reply));
    EXPECT_EQ(reply, EncodeRegLe64(kEntry + 32ULL));
    ASSERT_TRUE(client.Exchange("m80001000,8", reply));
    EXPECT_EQ(reply, EncodeRegLe64(0ULL));

    // Switch focus by stepping Hart 0 (`vCont;s:1`), changing `cur_hart` to `0`
    // while Hart 1 remains parked on its reported pre-access watchpoint at `+32`.
    ASSERT_TRUE(client.Exchange("vCont;s:1", reply));
    EXPECT_EQ(reply, "T05thread:01;");

    // Issue `c` WITHOUT removing `Z2`: Hart 1 MUST step over its reported
    // watchpoint, commit `0x42`, and power off cleanly (`W00`) rather than
    // re-triggering `T05watch:80001000;thread:02;`.
    ASSERT_TRUE(client.Exchange("c", reply));
    ASSERT_EQ(reply, "W00");

    runner_guard.Join();

    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    uint64_t stored_val = 0;
    ASSERT_TRUE(machine->Bus().ReadPhys(kDataAddr, 8, stored_val));
    EXPECT_EQ(stored_val, 0x42ULL);
    EXPECT_EQ(machine->Cpu(1U).gpr[14], 99ULL);
  }
}

TEST(GdbTargetXmlTest, DefaultCsrListFiltersByIsaExtensionsAndSupervisorMode) {
  auto contains_name = [](std::span<const prism::GdbCsrEntry> list, std::string_view name) -> bool {
    return std::any_of(list.begin(), list.end(), [&](const prism::GdbCsrEntry& entry) {
      return entry.name != nullptr && std::string_view(entry.name) == name;
    });
  };

  // 1. Full RV64GC + Zicntr + Sstc configuration publishes all 62 built-in CSRs.
  const auto full_isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const std::vector<prism::GdbCsrEntry> full_csrs = prism::BuildDefaultGdbCsrList(full_isa);
  EXPECT_EQ(full_csrs.size(), 62U);
  EXPECT_TRUE(contains_name(full_csrs, "fflags"));
  EXPECT_TRUE(contains_name(full_csrs, "satp"));
  EXPECT_TRUE(contains_name(full_csrs, "stimecmp"));
  EXPECT_TRUE(contains_name(full_csrs, "cycle"));
  EXPECT_TRUE(contains_name(full_csrs, "mstatus"));
  EXPECT_TRUE(contains_name(full_csrs, "pmpaddr15"));

  // 2. RV64IMAC (S-mode enabled, without F/Zicntr/Sstc) omits the 7 gated CSRs (55 total).
  const auto imac_isa = prism::IsaConfig::Parse("rv64imac").Value();
  const std::vector<prism::GdbCsrEntry> imac_csrs = prism::BuildDefaultGdbCsrList(imac_isa);
  EXPECT_EQ(imac_csrs.size(), 55U);
  EXPECT_TRUE(contains_name(imac_csrs, "satp"));
  EXPECT_TRUE(contains_name(imac_csrs, "mstatus"));
  EXPECT_FALSE(contains_name(imac_csrs, "fflags"));
  EXPECT_FALSE(contains_name(imac_csrs, "cycle"));
  EXPECT_FALSE(contains_name(imac_csrs, "stimecmp"));

  // 3. M/U-only RV64I with S-mode disabled omits all 12 S-mode CSRs plus FP/Zicntr (44 total).
  auto m_only_isa = prism::IsaConfig::Parse("rv64i").Value();
  m_only_isa.SetSupervisor(false);
  const std::vector<prism::GdbCsrEntry> m_only_csrs = prism::BuildDefaultGdbCsrList(m_only_isa);
  EXPECT_EQ(m_only_csrs.size(), 44U);
  EXPECT_TRUE(contains_name(m_only_csrs, "mstatus"));
  EXPECT_FALSE(contains_name(m_only_csrs, "satp"));
  EXPECT_FALSE(contains_name(m_only_csrs, "sstatus"));
  EXPECT_FALSE(contains_name(m_only_csrs, "stimecmp"));
  EXPECT_FALSE(contains_name(m_only_csrs, "fflags"));
  EXPECT_FALSE(contains_name(m_only_csrs, "cycle"));
}

TEST(GdbTargetXmlTest, BuildGdbTargetXmlMapCoversFpuVariantsAndCsrRegnums) {
  // 1. F+D configuration emits all 5 annexes, 64-bit `riscv_double` FPRs, and
  //    canonical `65 + csr_addr` CSR regnums (`satp`: 449, `mstatus`: 833).
  const auto fd_isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const std::vector<prism::GdbCsrEntry> fd_csrs = prism::BuildDefaultGdbCsrList(fd_isa);
  const auto fd_docs = prism::BuildGdbTargetXmlMap(fd_isa, fd_csrs);

  ASSERT_EQ(fd_docs.size(), 5U);
  ASSERT_TRUE(fd_docs.contains("target.xml"));
  ASSERT_TRUE(fd_docs.contains("riscv-64bit-cpu.xml"));
  ASSERT_TRUE(fd_docs.contains("riscv-64bit-fpu.xml"));
  ASSERT_TRUE(fd_docs.contains("riscv-64bit-virtual.xml"));
  ASSERT_TRUE(fd_docs.contains("riscv-64bit-csr.xml"));

  EXPECT_NE(fd_docs.at("target.xml").find("<xi:include href=\"riscv-64bit-fpu.xml\"/>"),
            std::string::npos);
  EXPECT_NE(fd_docs.at("riscv-64bit-fpu.xml").find("<union id=\"riscv_double\">"),
            std::string::npos);
  EXPECT_NE(fd_docs.at("riscv-64bit-fpu.xml")
                .find("<reg name=\"ft0\" bitsize=\"64\" type=\"riscv_double\" regnum=\"33\"/>"),
            std::string::npos);
  EXPECT_NE(fd_docs.at("riscv-64bit-virtual.xml")
                .find("<reg name=\"priv\" bitsize=\"64\" regnum=\"65\"/>"),
            std::string::npos);
  EXPECT_NE(
      fd_docs.at("riscv-64bit-csr.xml").find("<reg name=\"satp\" bitsize=\"64\" regnum=\"449\"/>"),
      std::string::npos);
  EXPECT_NE(fd_docs.at("riscv-64bit-csr.xml")
                .find("<reg name=\"mstatus\" bitsize=\"64\" regnum=\"833\"/>"),
            std::string::npos);

  // 2. F-only configuration emits 32-bit `ieee_single` FPRs without `riscv_double`.
  const auto f_only_isa = prism::IsaConfig::Parse("rv64imafc_zicsr").Value();
  const auto f_only_docs =
      prism::BuildGdbTargetXmlMap(f_only_isa, prism::BuildDefaultGdbCsrList(f_only_isa));

  ASSERT_EQ(f_only_docs.size(), 5U);
  ASSERT_TRUE(f_only_docs.contains("riscv-64bit-fpu.xml"));
  EXPECT_NE(f_only_docs.at("riscv-64bit-fpu.xml")
                .find("<reg name=\"ft0\" bitsize=\"32\" type=\"ieee_single\" regnum=\"33\"/>"),
            std::string::npos);
  EXPECT_EQ(f_only_docs.at("riscv-64bit-fpu.xml").find("riscv_double"), std::string::npos);

  // 3. No-F configuration omits `riscv-64bit-fpu.xml` and its `<xi:include>`.
  const auto no_f_isa = prism::IsaConfig::Parse("rv64imac").Value();
  const auto no_f_docs =
      prism::BuildGdbTargetXmlMap(no_f_isa, prism::BuildDefaultGdbCsrList(no_f_isa));

  ASSERT_EQ(no_f_docs.size(), 4U);
  EXPECT_FALSE(no_f_docs.contains("riscv-64bit-fpu.xml"));
  EXPECT_EQ(no_f_docs.at("target.xml").find("<xi:include href=\"riscv-64bit-fpu.xml\"/>"),
            std::string::npos);
}

TEST(GdbTargetXmlTest, MachineGdbAdapterInitCsrListAvoidsLiveDebugReadCallbacks) {
  const auto isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  prism::AddressSpace bus(0x8000'0000ULL, 4096U);
  prism::RuntimeHelperTable helpers{};

  std::vector<std::unique_ptr<prism::HartContext>> harts;
  harts.push_back(std::make_unique<prism::HartContext>(0U, isa, helpers, bus, nullptr,
                                                       /*smp_mode=*/false));

  uint64_t mtime_calls = 0ULL;
  harts[0]->csrs.SetMtimeSource([&]() -> uint64_t {
    ++mtime_calls;
    return 0x1234'5678ULL;
  });

  // Constructing `MachineGdbAdapter` runs `InitCsrList()` purely from static
  // CSR metadata and must not trigger any live `mtime` / `DebugRead` callbacks.
  prism::MachineGdbAdapter adapter(harts, isa, nullptr);
  EXPECT_EQ(mtime_calls, 0ULL);

  const std::span<const prism::GdbCsrEntry> csrs = adapter.CsrList();
  EXPECT_EQ(csrs.size(), 62U);

  auto contains_name = [&](std::string_view name) -> bool {
    return std::any_of(csrs.begin(), csrs.end(), [&](const prism::GdbCsrEntry& entry) {
      return entry.name != nullptr && std::string_view(entry.name) == name;
    });
  };
  EXPECT_TRUE(contains_name("time"));
  EXPECT_TRUE(contains_name("stimecmp"));
  EXPECT_TRUE(contains_name("satp"));
  EXPECT_TRUE(contains_name("mstatus"));

  // Sanity check: an explicit debugger read of `time` DOES invoke `mtime_source`.
  std::vector<uint8_t> time_bytes;
  ASSERT_TRUE(adapter.ReadReg(0U, prism::kGdbRegCsrBase + prism::csr::kTime, time_bytes));
  EXPECT_EQ(mtime_calls, 1ULL);
}

TEST(GdbWatchpointTest, WatchpointSetsDebugExitPendingWithoutTouchingTrapOrReservation) {
  constexpr prism::Addr kDramBase = 0x8000'0000ULL;
  constexpr size_t kDramSize = 64ULL * 1024ULL;
  constexpr prism::Addr kWatchedAddr = kDramBase + 0x2000ULL;
  constexpr prism::Addr kTestPc = kDramBase + 0x100ULL;
  const prism::TrapCause kSentinelTrap =
      prism::TrapCause::Exception(prism::ExceptionCode::ILLEGAL_INSTRUCTION, 0xCAFE'BABEULL);

  const auto isa = prism::IsaConfig::Parse("rv64gc_zicboz").Value();
  prism::AddressSpace bus(kDramBase, kDramSize);
  prism::SoftTlb tlb;
  prism::Mmu mmu(bus, tlb);
  prism::CsrBank csrs(isa);

  ASSERT_TRUE(bus.WritePhys(kWatchedAddr, 8U, 0x1122'3344'5566'7788ULL));

  const std::vector<prism::Watchpoint> watchpoints = {
      prism::Watchpoint{.addr = kWatchedAddr, .len = 8ULL, .type = prism::WatchpointType::ACCESS},
  };
  mmu.SetWatchpoints(&watchpoints);

  prism::RuntimeEnv env{};
  env.csrs = &csrs;
  env.mmu = &mmu;
  env.tlb = &tlb;
  env.bus = &bus;
  env.gdb_watchpoints = &watchpoints;

  auto reset_cpu = [&]() {
    prism::CpuState cpu{};
    cpu.priv = prism::PrivMode::MACHINE;
    cpu.pc = kTestPc;
    cpu.instret = 100ULL;
    cpu.machine_ptr = &env;
    cpu.tlb_ptr = tlb.Data();
    cpu.trap_pending = false;
    cpu.debug_exit_pending = false;
    cpu.pending_trap = kSentinelTrap;
    cpu.reservation_valid = true;
    cpu.reservation_paddr = kDramBase + 0x3000ULL;
    cpu.reservation_value = 0xABCDULL;
    cpu.reservation_size = 8U;
    return cpu;
  };

  auto expect_watch_state = [&](const prism::CpuState& cpu, uint64_t expected_instret) {
    EXPECT_TRUE(cpu.debug_exit_pending);
    EXPECT_TRUE(cpu.HasPendingExit());
    EXPECT_FALSE(cpu.trap_pending);
    EXPECT_EQ(cpu.pending_trap.is_interrupt, kSentinelTrap.is_interrupt);
    EXPECT_EQ(cpu.pending_trap.code, kSentinelTrap.code);
    EXPECT_EQ(cpu.pending_trap.tval, kSentinelTrap.tval);
    EXPECT_TRUE(cpu.reservation_valid);
    EXPECT_EQ(cpu.reservation_paddr, kDramBase + 0x3000ULL);
    EXPECT_EQ(cpu.reservation_value, 0xABCDULL);
    EXPECT_EQ(cpu.reservation_size, 8U);
    EXPECT_EQ(cpu.pc, kTestPc);
    EXPECT_EQ(cpu.instret, expected_instret);
    EXPECT_EQ(env.gdb_watch_info.type, prism::WatchpointType::ACCESS);
    EXPECT_EQ(env.gdb_watch_info.addr, kWatchedAddr);
  };

  // 1. Direct `HelperLoadSlow` watchpoint hit.
  {
    prism::CpuState cpu = reset_cpu();
    (void)prism::HelperLoadSlow(&cpu, kWatchedAddr, prism::PackMemArg(prism::MemWidth::U64, 3U),
                                kTestPc, 0ULL);
    expect_watch_state(cpu, 103ULL);
  }

  // 2. Direct `HelperStoreSlow` watchpoint hit (pre-access: DRAM untouched).
  {
    prism::CpuState cpu = reset_cpu();
    (void)prism::HelperStoreSlow(&cpu, kWatchedAddr, 0xDEAD'BEEF'0000'1111ULL,
                                 prism::PackMemArg(prism::MemWidth::U64, 5U), kTestPc);
    expect_watch_state(cpu, 105ULL);
    uint64_t mem_after = 0ULL;
    ASSERT_TRUE(bus.ReadPhys(kWatchedAddr, 8U, mem_after));
    EXPECT_EQ(mem_after, 0x1122'3344'5566'7788ULL);
  }

  // 3. `RunIrBlock` with `SharedIrRuntimeHooks`-equivalent hooks (`!cpu.HasPendingExit()`):
  //    verify BOTH outer and inner abort guards in `GUEST_LOAD`, `GUEST_STORE`,
  //    `CBO_ZERO`, and `CALL_HELPER` never re-set `cpu.trap_pending = true` and
  //    abort before any trailing `WRITE_GPR` / `EXIT_DIRECT` executes.
  prism::IrRuntimeHooks hooks{};
  hooks.guest_load = [](prism::CpuState& cpu, prism::Addr vaddr, prism::MemWidth width,
                        prism::Addr pc, uint16_t insns, uint64_t& out) -> bool {
    out = prism::HelperLoadSlow(&cpu, vaddr, prism::PackMemArg(width, insns), pc, 0ULL);
    return !cpu.HasPendingExit();
  };
  hooks.guest_store = [](prism::CpuState& cpu, prism::Addr vaddr, uint64_t val,
                         prism::MemWidth width, prism::Addr pc, uint16_t insns) -> bool {
    (void)prism::HelperStoreSlow(&cpu, vaddr, val, prism::PackMemArg(width, insns), pc);
    return !cpu.HasPendingExit();
  };
  hooks.cbo_zero = [](prism::CpuState& cpu, prism::Addr vaddr, uint16_t insns,
                      prism::Addr pc) -> bool {
    (void)prism::HelperCboZero(&cpu, vaddr, insns, pc, 0ULL);
    return !cpu.HasPendingExit();
  };

  // 3a. `GUEST_LOAD` watchpoint abort.
  {
    prism::IrBuilder b(kTestPc);
    b.SetCurrentGuestPc(kTestPc, 2U);
    const prism::IrTemp addr_t = b.EmitConst(kWatchedAddr);
    const prism::IrTemp loaded_t = b.EmitGuestLoad(prism::MemWidth::U64, addr_t);
    b.EmitWriteGpr(10U, loaded_t);
    b.EmitExitDirect(0U, kTestPc + 4ULL, 3U);

    prism::CpuState cpu = reset_cpu();
    cpu.gpr[10] = 0x9999ULL;
    prism::RunIrBlock(b.Block(), cpu, hooks);
    expect_watch_state(cpu, 102ULL);
    EXPECT_EQ(cpu.gpr[10], 0x9999ULL);
  }

  // 3b. `GUEST_STORE` watchpoint abort.
  {
    prism::IrBuilder b(kTestPc);
    b.SetCurrentGuestPc(kTestPc, 4U);
    const prism::IrTemp addr_t = b.EmitConst(kWatchedAddr);
    const prism::IrTemp val_t = b.EmitConst(0xAAAA'BBBB'CCCC'DDDDULL);
    b.EmitGuestStore(prism::MemWidth::U64, addr_t, val_t);
    const prism::IrTemp marker_t = b.EmitConst(1U);
    b.EmitWriteGpr(11U, marker_t);
    b.EmitExitDirect(0U, kTestPc + 4ULL, 5U);

    prism::CpuState cpu = reset_cpu();
    cpu.gpr[11] = 0ULL;
    prism::RunIrBlock(b.Block(), cpu, hooks);
    expect_watch_state(cpu, 104ULL);
    EXPECT_EQ(cpu.gpr[11], 0ULL);
  }

  // 3c. `CBO_ZERO` watchpoint abort.
  {
    prism::IrBuilder b(kTestPc);
    b.SetCurrentGuestPc(kTestPc, 6U);
    const prism::IrTemp addr_t = b.EmitConst(kWatchedAddr);
    b.EmitCboZero(addr_t);
    const prism::IrTemp marker_t = b.EmitConst(1U);
    b.EmitWriteGpr(12U, marker_t);
    b.EmitExitDirect(0U, kTestPc + 4ULL, 7U);

    prism::CpuState cpu = reset_cpu();
    cpu.gpr[12] = 0ULL;
    prism::RunIrBlock(b.Block(), cpu, hooks);
    expect_watch_state(cpu, 106ULL);
    EXPECT_EQ(cpu.gpr[12], 0ULL);
  }

  // 3d. `CALL_HELPER` (`HelperLoadSlow`) watchpoint abort.
  {
    prism::IrBuilder b(kTestPc);
    b.SetCurrentGuestPc(kTestPc, 7U);
    const prism::IrTemp a0 = b.EmitConst(kWatchedAddr);
    const prism::IrTemp a1 = b.EmitConst(prism::PackMemArg(prism::MemWidth::U64, 7U));
    const prism::IrTemp a2 = b.EmitConst(kTestPc);
    const prism::IrTemp a3 = b.EmitConst(0ULL);
    const prism::IrTemp ret =
        b.EmitCallHelper(reinterpret_cast<void*>(&prism::HelperLoadSlow), {a0, a1, a2, a3});
    b.EmitWriteGpr(13U, ret);
    b.EmitExitDirect(0U, kTestPc + 4ULL, 8U);

    prism::CpuState cpu = reset_cpu();
    cpu.gpr[13] = 0x7777ULL;
    prism::RunIrBlock(b.Block(), cpu, hooks);
    expect_watch_state(cpu, 107ULL);
    EXPECT_EQ(cpu.gpr[13], 0x7777ULL);
  }

  // 4. `ExecutionEngine` clear-on-exit invariant in BOTH `IR_INTERP` and `JIT`:
  //    `StepOne` and `RunSlice` report `hit_watchpoint == true`, unconditionally
  //    clear `cpu.debug_exit_pending == false`, and preserve `trap_pending == false`,
  //    `pending_trap == kSentinelTrap`, and `reservation_valid == true`.
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  const uint32_t ld_insn = Ld(10U, 11U, 0);  // `ld a0, 0(a1)`
  ASSERT_TRUE(bus.WritePhys(kTestPc, 4U, ld_insn));

  for (const bool use_jit : {false, true}) {
    prism::HartContext hart(0U, isa, helpers, bus, nullptr, /*smp_mode=*/false);
    hart.env.csrs = &hart.csrs;
    hart.env.mmu = &hart.mmu;
    hart.env.tlb = &hart.tlb;
    hart.env.bus = &bus;
    hart.mmu.SetWatchpoints(&watchpoints);
    hart.env.gdb_watchpoints = &watchpoints;

    if (use_jit) {
      auto eng_res = prism::CreateJitExecutionEngine(
          hart, isa, bus, helpers, prism::ExecutionOptions{}, prism::ExecutionCallbacks{});
      ASSERT_TRUE(eng_res.IsOk()) << eng_res.GetStatus().Message();
      hart.engine = std::move(eng_res).Value();
    } else {
      hart.engine = prism::CreateIrInterpExecutionEngine(prism::ExecutionOptions{});
    }

    auto init_hart = [&]() {
      hart.cpu.pc = kTestPc;
      hart.cpu.priv = prism::PrivMode::MACHINE;
      hart.cpu.gpr[10] = 0x5555ULL;
      hart.cpu.gpr[11] = kWatchedAddr;
      hart.cpu.tlb_ptr = hart.tlb.Data();
      hart.cpu.machine_ptr = &hart.env;
      hart.cpu.trap_pending = false;
      hart.cpu.debug_exit_pending = false;
      hart.cpu.pending_trap = kSentinelTrap;
      hart.cpu.reservation_valid = true;
      hart.cpu.reservation_paddr = kDramBase + 0x3000ULL;
    };

    init_hart();
    auto slice_res = hart.engine->RunSlice(hart, 64ULL, nullptr);
    ASSERT_TRUE(slice_res.IsOk()) << slice_res.GetStatus().Message();
    EXPECT_TRUE(slice_res.Value().hit_watchpoint);
    EXPECT_FALSE(hart.cpu.debug_exit_pending);
    EXPECT_FALSE(hart.cpu.trap_pending);
    EXPECT_EQ(hart.cpu.pending_trap.code, kSentinelTrap.code);
    EXPECT_EQ(hart.cpu.pending_trap.tval, kSentinelTrap.tval);
    EXPECT_TRUE(hart.cpu.reservation_valid);
    EXPECT_EQ(hart.cpu.pc, kTestPc);
    EXPECT_EQ(hart.cpu.gpr[10], 0x5555ULL);

    init_hart();
    EXPECT_TRUE(hart.engine->StepOne(hart, nullptr));
    EXPECT_FALSE(hart.cpu.debug_exit_pending);
    EXPECT_FALSE(hart.cpu.trap_pending);
    EXPECT_EQ(hart.cpu.pending_trap.code, kSentinelTrap.code);
    EXPECT_EQ(hart.cpu.pending_trap.tval, kSentinelTrap.tval);
    EXPECT_TRUE(hart.cpu.reservation_valid);
    EXPECT_EQ(hart.cpu.pc, kTestPc);
    EXPECT_EQ(hart.cpu.gpr[10], 0x5555ULL);
  }
}

}  // namespace
