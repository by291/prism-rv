// =============================================================================
// tests/unit/test_mmu_tlb.cpp — Unit Tests for AddressSpace, SoftTLB, and Sv39 MMU
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <type_traits>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/mmio_device.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "devices/plic.hpp"
#include "devices/uart16550.hpp"
#include "mmu/address_space.hpp"
#include "mmu/guest_memory_inspector.hpp"
#include "mmu/mmu.hpp"
#include "mmu/page_table_walker.hpp"
#include "mmu/soft_tlb.hpp"

namespace {

using prism::AccessType;
using prism::AddressSpace;
using prism::CpuState;
using prism::CsrBank;
using prism::Device;
using prism::ExceptionCode;
using prism::IsaConfig;
using prism::Mmu;
using prism::PrivMode;
using prism::SoftTlb;
using prism::SoftTlbEntry;

constexpr uint64_t kDramBase = 0x8000'0000ULL;
constexpr size_t kDramSize = 128ULL * 1024ULL;  // 128 KiB test DRAM.

// Sv39 PTE flag constants used to construct guest page tables in unit tests.
constexpr uint64_t kPteV = 1ULL << 0;
constexpr uint64_t kPteR = 1ULL << 1;
constexpr uint64_t kPteW = 1ULL << 2;
constexpr uint64_t kPteX = 1ULL << 3;
constexpr uint64_t kPteU = 1ULL << 4;
constexpr uint64_t kPteA = 1ULL << 6;
constexpr uint64_t kPteD = 1ULL << 7;

constexpr uint64_t MakePte(uint64_t paddr, uint64_t flags) noexcept {
  return ((paddr >> 12) << 10) | flags;
}

constexpr uint64_t MakeSv39Satp(uint64_t root_pt_paddr, uint16_t asid = 0) noexcept {
  return (prism::csr::kSatpModeSv39 << prism::csr::kSatpModeShift) |
         (static_cast<uint64_t>(asid) << 44) | (root_pt_paddr >> 12);
}

IsaConfig MakePhase1Isa() {
  return IsaConfig::Parse("rv64imac_zicsr_zifencei_zicntr_sstc").Value();
}

void WriteU64Dram(AddressSpace& bus, uint64_t paddr, uint64_t val) {
  ASSERT_TRUE(bus.WritePhys(paddr, 8, val));
}

uint64_t ReadU64Dram(AddressSpace& bus, uint64_t paddr) {
  uint64_t val = 0;
  EXPECT_TRUE(bus.ReadPhys(paddr, 8, val));
  return val;
}

// Installs a 3-level Sv39 4 KiB page mapping using three explicit page-table pages.
void MapSv394k(AddressSpace& bus, uint64_t l2_pt, uint64_t l1_pt, uint64_t l0_pt, uint64_t vaddr,
               uint64_t paddr, uint64_t leaf_flags) {
  const uint64_t vpn2 = (vaddr >> 30) & 0x1FFULL;
  const uint64_t vpn1 = (vaddr >> 21) & 0x1FFULL;
  const uint64_t vpn0 = (vaddr >> 12) & 0x1FFULL;

  WriteU64Dram(bus, l2_pt + vpn2 * 8, MakePte(l1_pt, kPteV));
  WriteU64Dram(bus, l1_pt + vpn1 * 8, MakePte(l0_pt, kPteV));
  WriteU64Dram(bus, l0_pt + vpn0 * 8, MakePte(paddr, leaf_flags));
}

// Simple mock MMIO device recording every access for verification.
class MockMmioDevice final : public Device {
 public:
  struct Access {
    bool is_write = false;
    uint64_t offset = 0;
    uint8_t size = 0;
    uint64_t value = 0;
  };

  uint64_t Read(uint64_t offset, uint8_t size) override {
    history.push_back(Access{false, offset, size, next_read_value});
    return next_read_value;
  }

  void Write(uint64_t offset, uint8_t size, uint64_t value) override {
    last_written = value;
    history.push_back(Access{true, offset, size, value});
  }

  uint64_t next_read_value = 0xCAFE'BABE'1234'5678ULL;
  uint64_t last_written = 0;
  std::vector<Access> history;
};

TEST(MmuTlbTest, SoftTlbLayoutAndTagInvalidation) {
  static_assert(std::is_standard_layout_v<SoftTlbEntry>);
  static_assert(std::is_trivially_copyable_v<SoftTlbEntry>);
  static_assert(sizeof(SoftTlbEntry) == 32);
  static_assert(alignof(SoftTlbEntry) == 32);
  static_assert(offsetof(SoftTlbEntry, read_tag) == 0);
  static_assert(offsetof(SoftTlbEntry, write_tag) == 8);
  static_assert(offsetof(SoftTlbEntry, exec_tag) == 16);
  static_assert(offsetof(SoftTlbEntry, host_addend) == 24);
  static_assert(SoftTlb::kSize == 1024);

  SoftTlb tlb;
  ASSERT_NE(tlb.Data(), nullptr);

  // Every entry starts invalid (`~0ULL`, low bit set so a 4 KiB page tag can never match).
  for (size_t i = 0; i < SoftTlb::kSize; ++i) {
    EXPECT_EQ(tlb.Data()[i].read_tag, prism::kInvalidTlbTag);
    EXPECT_EQ(tlb.Data()[i].write_tag, prism::kInvalidTlbTag);
    EXPECT_EQ(tlb.Data()[i].exec_tag, prism::kInvalidTlbTag);
  }

  AddressSpace bus(kDramBase, kDramSize);
  uint8_t* page_ptr = bus.DramHostPtr(kDramBase + 0x3000, prism::kPageSize);
  ASSERT_NE(page_ptr, nullptr);

  // Verify `host_addend = dram_page_ptr - page_vaddr` even for high-half canonical VAs.
  const uint64_t high_vaddr = 0xFFFF'FFFF'8000'1234ULL;
  const uint64_t high_page = high_vaddr & ~prism::kPageMask;
  tlb.InstallRead(high_vaddr, page_ptr);
  tlb.InstallWrite(high_vaddr, page_ptr);
  tlb.InstallExec(high_vaddr, page_ptr);

  const SoftTlbEntry& entry = tlb.EntryFor(high_vaddr);
  EXPECT_EQ(entry.read_tag, high_page);
  EXPECT_EQ(entry.write_tag, high_page);
  EXPECT_EQ(entry.exec_tag, high_page);

  const uintptr_t reconstructed = static_cast<uintptr_t>(high_vaddr) + entry.host_addend;
  EXPECT_EQ(reinterpret_cast<uint8_t*>(reconstructed), page_ptr + 0x234);

  // `ClearWriteTagAtomic` clears only `write_tag` while preserving `read_tag`/`exec_tag`.
  tlb.ClearWriteTagAtomic(high_vaddr);
  EXPECT_EQ(entry.read_tag, high_page);
  EXPECT_EQ(entry.write_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(entry.exec_tag, high_page);

  // Colliding index (`(vaddr >> 12) & 0x3FF`) must evict stale tags for the old mapping.
  const uint64_t colliding_vaddr = high_vaddr + (SoftTlb::kSize * prism::kPageSize);
  uint8_t* page_ptr_2 = bus.DramHostPtr(kDramBase + 0x4000, prism::kPageSize);
  ASSERT_NE(page_ptr_2, nullptr);
  tlb.InstallRead(colliding_vaddr, page_ptr_2);
  EXPECT_EQ(entry.read_tag, colliding_vaddr & ~prism::kPageMask);
  EXPECT_EQ(entry.write_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(entry.exec_tag, prism::kInvalidTlbTag);

  tlb.FlushVaddr(colliding_vaddr);
  EXPECT_EQ(entry.read_tag, prism::kInvalidTlbTag);

  tlb.InstallWrite(high_vaddr, page_ptr);
  tlb.InvalidateAllWriteTags();
  EXPECT_EQ(entry.write_tag, prism::kInvalidTlbTag);

  tlb.InstallRead(high_vaddr, page_ptr);
  tlb.FlushAll();
  EXPECT_EQ(entry.read_tag, prism::kInvalidTlbTag);
}

TEST(MmuTlbTest, Sv39FourKibMegapageAndGigapageWithHardwareAdBits) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  Mmu mmu(bus, tlb, {});
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  bool ctx_changed = false;

  const uint64_t l2_pt = kDramBase + 0x1000;
  const uint64_t l1_pt = kDramBase + 0x2000;
  const uint64_t l0_pt = kDramBase + 0x3000;
  const uint64_t data_paddr = kDramBase + 0x8000;

  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));

  // 1. 4 KiB page mapping with A=0, D=0 initially.
  const uint64_t va_4k = 0x0000'0000'0040'2108ULL;
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_4k, data_paddr, kPteV | kPteR | kPteW);
  WriteU64Dram(bus, data_paddr + 0x108, 0xDEAD'BEEF'0123'4567ULL);

  cpu.priv = PrivMode::SUPERVISOR;
  uint64_t loaded = 0;
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_4k, 8, loaded));
  EXPECT_EQ(loaded, 0xDEAD'BEEF'0123'4567ULL);

  // Load must set A=1 while leaving D=0, and install `read_tag` only.
  const uint64_t l0_pte_idx = (va_4k >> 12) & 0x1FFULL;
  uint64_t pte_after_load = ReadU64Dram(bus, l0_pt + l0_pte_idx * 8);
  EXPECT_NE(pte_after_load & kPteA, 0ULL);
  EXPECT_EQ(pte_after_load & kPteD, 0ULL);
  EXPECT_EQ(tlb.EntryFor(va_4k).read_tag, va_4k & ~prism::kPageMask);
  EXPECT_EQ(tlb.EntryFor(va_4k).write_tag, prism::kInvalidTlbTag);

  // Store must set D=1 in guest PTE and install `write_tag`.
  ASSERT_TRUE(mmu.Store(cpu, csrs, va_4k, 8, 0x1122'3344'5566'7788ULL));
  uint64_t pte_after_store = ReadU64Dram(bus, l0_pt + l0_pte_idx * 8);
  EXPECT_NE(pte_after_store & kPteA, 0ULL);
  EXPECT_NE(pte_after_store & kPteD, 0ULL);
  EXPECT_EQ(ReadU64Dram(bus, data_paddr + 0x108), 0x1122'3344'5566'7788ULL);
  EXPECT_EQ(tlb.EntryFor(va_4k).write_tag, va_4k & ~prism::kPageMask);

  // 2. 2 MiB megapage at level 1 (`ppn[0] == 0`, e.g., `0x8000_0000` is 2 MiB aligned).
  // `va_mega` has vpn2=1, vpn1=0, vpn0=5, offset=0x120 -> paddr = 0x8000_0000 + 0x5120.
  const uint64_t va_mega = (1ULL << 30) | (5ULL << 12) | 0x120ULL;
  WriteU64Dram(bus, l2_pt + 1 * 8, MakePte(l1_pt, kPteV));
  WriteU64Dram(bus, l1_pt + 0 * 8, MakePte(kDramBase, kPteV | kPteR | kPteW | kPteA | kPteD));
  WriteU64Dram(bus, kDramBase + 0x5120, 0xABCD'EF01'2345'6789ULL);

  const auto mega_res = mmu.Translate(cpu, csrs, va_mega, AccessType::LOAD);
  ASSERT_TRUE(mega_res.ok);
  EXPECT_EQ(mega_res.paddr, kDramBase + 0x5120ULL);
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_mega, 8, loaded));
  EXPECT_EQ(loaded, 0xABCD'EF01'2345'6789ULL);

  // Misaligned 2 MiB megapage (`ppn[0] != 0`) must raise a page fault without setting A.
  WriteU64Dram(bus, l1_pt + 1 * 8, MakePte(kDramBase + 0x1000, kPteV | kPteR));
  const uint64_t va_bad_mega = (1ULL << 30) | (1ULL << 21);
  const auto bad_mega_res = mmu.Translate(cpu, csrs, va_bad_mega, AccessType::LOAD);
  EXPECT_FALSE(bad_mega_res.ok);
  EXPECT_EQ(bad_mega_res.fault.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));
  EXPECT_EQ(bad_mega_res.fault.tval, va_bad_mega);
  EXPECT_EQ(ReadU64Dram(bus, l1_pt + 1 * 8) & kPteA, 0ULL);

  // 3. 1 GiB gigapage at level 2 (`ppn[1:0] == 0`, e.g., `0x8000_0000` is 2 GiB aligned!).
  // High canonical VA `0xFFFF_FFFF_8000_6040` has vpn2=0x1FE, vpn1=0, vpn0=6, offset=0x040.
  const uint64_t va_giga = 0xFFFF'FFFF'8000'6040ULL;
  const uint64_t giga_vpn2 = (va_giga >> 30) & 0x1FFULL;
  WriteU64Dram(bus, l2_pt + giga_vpn2 * 8, MakePte(kDramBase, kPteV | kPteR | kPteX | kPteA));
  WriteU64Dram(bus, kDramBase + 0x6040, 0x0F1E'2D3C'4B5A'6978ULL);

  const auto giga_res = mmu.Translate(cpu, csrs, va_giga, AccessType::FETCH);
  ASSERT_TRUE(giga_res.ok);
  EXPECT_EQ(giga_res.paddr, kDramBase + 0x6040ULL);
  const auto giga_fetch = mmu.FetchNoTrap(cpu, csrs, va_giga, 4);
  ASSERT_TRUE(giga_fetch.ok);
  EXPECT_EQ(giga_fetch.value, 0x4B5A'6978ULL);

  // Misaligned 1 GiB gigapage (`ppn[1:0] != 0`) must raise LoadPageFault.
  WriteU64Dram(bus, l2_pt + 2 * 8, MakePte(kDramBase + (1ULL << 21), kPteV | kPteR));
  const uint64_t va_bad_giga = 2ULL << 30;
  const auto bad_giga_res = mmu.Translate(cpu, csrs, va_bad_giga, AccessType::LOAD);
  EXPECT_FALSE(bad_giga_res.ok);
  EXPECT_EQ(bad_giga_res.fault.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));

  // 4. Non-canonical Sv39 virtual addresses (bits [63:39] != bit 38) must page-fault.
  const uint64_t non_canon_pos = 1ULL << 38;
  const uint64_t non_canon_neg = 0xFFFF'FF80'0000'0000ULL;
  EXPECT_FALSE(mmu.Load(cpu, csrs, non_canon_pos, 8, loaded));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, non_canon_pos);

  cpu.trap_pending = false;
  const auto bad_fetch = mmu.FetchNoTrap(cpu, csrs, non_canon_neg, 4);
  EXPECT_FALSE(bad_fetch.ok);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(bad_fetch.fault.code, static_cast<uint64_t>(ExceptionCode::INSTRUCTION_PAGE_FAULT));
  EXPECT_EQ(bad_fetch.fault.tval, non_canon_neg);

  // 5. Reserved PTE encodings (`R=0, W=1` and reserved bits [63:54] non-zero) must page-fault.
  WriteU64Dram(bus, l0_pt + 10 * 8, MakePte(data_paddr, kPteV | kPteW));
  const auto rw_bad = mmu.Translate(cpu, csrs, 0x0000'0000'0040'A000ULL, AccessType::STORE);
  EXPECT_FALSE(rw_bad.ok);
  EXPECT_EQ(rw_bad.fault.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_PAGE_FAULT));

  WriteU64Dram(bus, l0_pt + 11 * 8, MakePte(data_paddr, kPteV | kPteR) | (1ULL << 54));
  const auto rsv_bad = mmu.Translate(cpu, csrs, 0x0000'0000'0040'B000ULL, AccessType::LOAD);
  EXPECT_FALSE(rsv_bad.ok);
  EXPECT_EQ(rsv_bad.fault.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));
}

TEST(MmuTlbTest, Sv39PermissionsSumMxrAndMprv) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  Mmu mmu(bus, tlb, {});
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  bool ctx_changed = false;

  const uint64_t l2_pt = kDramBase + 0x1000;
  const uint64_t l1_pt = kDramBase + 0x2000;
  const uint64_t l0_pt = kDramBase + 0x3000;
  const uint64_t u_paddr = kDramBase + 0x6000;
  const uint64_t x_paddr = kDramBase + 0x7000;
  const uint64_t s_paddr = kDramBase + 0x8000;

  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));

  const uint64_t va_u = 0x1000ULL;
  const uint64_t va_x = 0x2000ULL;
  const uint64_t va_s = 0x3000ULL;

  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_u, u_paddr, kPteV | kPteR | kPteW | kPteX | kPteU);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_x, x_paddr, kPteV | kPteX);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_s, s_paddr, kPteV | kPteR | kPteW);

  WriteU64Dram(bus, u_paddr, 0xAAAA'BBBB'CCCC'DDDDULL);
  WriteU64Dram(bus, x_paddr, 0x1234'5678'0000'0013ULL);
  WriteU64Dram(bus, s_paddr, 0x5555'6666'7777'8888ULL);

  uint64_t val = 0;

  // U-page accessed from S-mode fails when `sstatus.SUM == 0`.
  cpu.priv = PrivMode::SUPERVISOR;
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_u, 8, val));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));

  // Enabling `sstatus.SUM == 1` allows S-mode load/store on U-page, NEVER instruction fetch!
  ASSERT_TRUE(csrs.Write(prism::csr::kSstatus, cpu, prism::csr::kSstatusSum, ctx_changed));
  cpu.trap_pending = false;
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_u, 8, val));
  EXPECT_EQ(val, 0xAAAA'BBBB'CCCC'DDDDULL);

  const auto sum_fetch = mmu.FetchNoTrap(cpu, csrs, va_u, 4);
  EXPECT_FALSE(sum_fetch.ok);
  EXPECT_EQ(sum_fetch.fault.code, static_cast<uint64_t>(ExceptionCode::INSTRUCTION_PAGE_FAULT));

  // Disabling `SUM` again must re-deny S-mode access (no stale SoftTLB hit!).
  ASSERT_TRUE(csrs.Write(prism::csr::kSstatus, cpu, 0ULL, ctx_changed));
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_u, 8, val));

  // X-only page: fetch works, load fails unless `sstatus.MXR == 1`, store always fails.
  cpu.trap_pending = false;
  const auto x_fetch = mmu.FetchNoTrap(cpu, csrs, va_x, 4);
  ASSERT_TRUE(x_fetch.ok);
  EXPECT_EQ(x_fetch.value, 0x0000'0013ULL);
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_x, 8, val));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));

  ASSERT_TRUE(csrs.Write(prism::csr::kSstatus, cpu, prism::csr::kSstatusMxr, ctx_changed));
  cpu.trap_pending = false;
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_x, 8, val));
  EXPECT_EQ(val, 0x1234'5678'0000'0013ULL);
  EXPECT_FALSE(mmu.Store(cpu, csrs, va_x, 8, 0ULL));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_PAGE_FAULT));

  // Disabling `MXR` must re-deny reading the X-only page.
  ASSERT_TRUE(csrs.Write(prism::csr::kSstatus, cpu, 0ULL, ctx_changed));
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_x, 8, val));

  // U-mode can read U-page, cannot read S-page.
  cpu.priv = PrivMode::USER;
  cpu.trap_pending = false;
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_u, 8, val));
  EXPECT_EQ(val, 0xAAAA'BBBB'CCCC'DDDDULL);
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_s, 8, val));

  // M-mode with `MPRV == 1` and `MPP == Supervisor`:
  // - Load/store translate as Supervisor (so `va_s` translates to `s_paddr`, while `va_u`
  // faults!).
  // - Instruction fetch ALWAYS uses M-mode Bare (`paddr == vaddr`), ignoring `MPRV`.
  cpu.priv = PrivMode::MACHINE;
  const uint64_t mprv_s = prism::csr::kMstatusMprv | (static_cast<uint64_t>(PrivMode::SUPERVISOR)
                                                      << prism::csr::kMstatusMppShift);
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, mprv_s, ctx_changed));

  cpu.trap_pending = false;
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_s, 8, val));
  EXPECT_EQ(val, 0x5555'6666'7777'8888ULL);

  EXPECT_FALSE(mmu.Load(cpu, csrs, va_u, 8, val));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));

  // Bare fetch at `kDramBase + 0x8000` still succeeds physically in M-mode despite `MPRV == 1`.
  cpu.trap_pending = false;
  const auto bare_fetch = mmu.FetchNoTrap(cpu, csrs, s_paddr, 4);
  ASSERT_TRUE(bare_fetch.ok);
  EXPECT_EQ(bare_fetch.value, 0x7777'8888ULL);
}

TEST(MmuTlbTest, MmioRoutesToDeviceWithoutInstallingSoftTlbTag) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  Mmu mmu(bus, tlb, {});
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  bool ctx_changed = false;

  MockMmioDevice uart;
  constexpr uint64_t kUartBase = 0x1000'0000ULL;
  ASSERT_TRUE(bus.RegisterMmio(kUartBase, 0x100, &uart).IsOk());

  const auto bad_dram = AddressSpace::Create(UINT64_MAX - 0xFFULL, 0x200ULL);
  EXPECT_FALSE(bad_dram.IsOk());
  EXPECT_EQ(bad_dram.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
  EXPECT_FALSE(bus.RegisterMmio(kUartBase, 0, &uart).IsOk());
  EXPECT_FALSE(bus.RegisterMmio(kUartBase, 0x100, nullptr).IsOk());
  EXPECT_FALSE(bus.RegisterMmio(UINT64_MAX - 0xFFULL, 0x200ULL, &uart).IsOk());

  const uint64_t l2_pt = kDramBase + 0x1000;
  const uint64_t l1_pt = kDramBase + 0x2000;
  const uint64_t l0_pt = kDramBase + 0x3000;
  const uint64_t va_mmio = 0x4000'0000ULL;

  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_mmio, kUartBase, kPteV | kPteR | kPteW | kPteA | kPteD);

  cpu.priv = PrivMode::SUPERVISOR;
  ASSERT_TRUE(mmu.Store(cpu, csrs, va_mmio + 0x05, 1, 0x41ULL));
  ASSERT_EQ(uart.history.size(), 1U);
  EXPECT_TRUE(uart.history[0].is_write);
  EXPECT_EQ(uart.history[0].offset, 0x05ULL);
  EXPECT_EQ(uart.history[0].size, 1U);
  EXPECT_EQ(uart.history[0].value, 0x41ULL);

  uart.next_read_value = 0x0000'0000'ABCD'1234ULL;
  uint64_t read_val = 0;
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_mmio + 0x10, 4, read_val));
  EXPECT_EQ(read_val, 0xABCD'1234ULL);
  ASSERT_EQ(uart.history.size(), 2U);
  EXPECT_FALSE(uart.history[1].is_write);
  EXPECT_EQ(uart.history[1].offset, 0x10ULL);
  EXPECT_EQ(uart.history[1].size, 4U);

  // 8-byte MMIO store and load must dispatch as a single atomic size-8 `Device`
  // transaction (never torn into two 4-byte accesses).
  ASSERT_TRUE(mmu.Store(cpu, csrs, va_mmio + 0x20, 8, 0x0102'0304'0506'0708ULL));
  ASSERT_EQ(uart.history.size(), 3U);
  EXPECT_TRUE(uart.history[2].is_write);
  EXPECT_EQ(uart.history[2].offset, 0x20ULL);
  EXPECT_EQ(uart.history[2].size, 8U);
  EXPECT_EQ(uart.history[2].value, 0x0102'0304'0506'0708ULL);

  uart.next_read_value = 0xDEAD'BEEF'CAFE'BABEULL;
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_mmio + 0x28, 8, read_val));
  EXPECT_EQ(read_val, 0xDEAD'BEEF'CAFE'BABEULL);
  ASSERT_EQ(uart.history.size(), 4U);
  EXPECT_FALSE(uart.history[3].is_write);
  EXPECT_EQ(uart.history[3].offset, 0x28ULL);
  EXPECT_EQ(uart.history[3].size, 8U);

  // MMIO accesses must NEVER populate SoftTLB tags.
  const SoftTlbEntry& slot = tlb.EntryFor(va_mmio);
  EXPECT_EQ(slot.read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(slot.write_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(slot.exec_tag, prism::kInvalidTlbTag);

  // Unmapped physical address raises LoadAccessFault with virtual address in `tval`.
  const uint64_t va_unmapped_phys = 0x4000'1000ULL;
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_unmapped_phys, 0x5000'0000ULL,
            kPteV | kPteR | kPteW | kPteA | kPteD);
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_unmapped_phys, 4, read_val));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_ACCESS_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, va_unmapped_phys);

  // AddressSpace edge cases: overflow-safe bounds, invalid widths, and partial MMIO overrun.
  EXPECT_EQ(bus.DramHostPtr(UINT64_MAX - 2ULL, 8), nullptr);
  EXPECT_FALSE(bus.ReadPhys(kDramBase, 3, read_val));
  EXPECT_FALSE(bus.WritePhys(kDramBase, 5, 0ULL));
  EXPECT_FALSE(bus.ReadPhys(kUartBase + 0xFCULL, 8, read_val));
}

// Review Focus #1: Cross-page unaligned load/store across discontiguous physical pages
// and exact second-page `tval` when page 2 faults.
TEST(MmuTlbTest, CrossPageUnalignedLoadStoreAndSecondPageFaultTval) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  Mmu mmu(bus, tlb, {});
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  bool ctx_changed = false;

  const uint64_t l2_pt = kDramBase + 0x1000;
  const uint64_t l1_pt = kDramBase + 0x4000;
  const uint64_t l0_pt = kDramBase + 0x6000;
  const uint64_t phys_page1 = kDramBase + 0x2000;
  const uint64_t phys_page2 = kDramBase + 0x5000;

  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));
  // Delegate LoadPageFault (13) and StoreAmoPageFault (15) to verify `stval` directly.
  ASSERT_TRUE(csrs.Write(prism::csr::kMedeleg, cpu, (1ULL << 13) | (1ULL << 15), ctx_changed));

  // Virtual 0x1000 -> Phys 0x8000_2000; Virtual 0x2000 -> Phys 0x8000_5000 (discontiguous!).
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, 0x1000ULL, phys_page1,
            kPteV | kPteR | kPteW | kPteX | kPteA | kPteD);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, 0x2000ULL, phys_page2,
            kPteV | kPteR | kPteW | kPteX | kPteA | kPteD);

  cpu.priv = PrivMode::SUPERVISOR;

  // 8-byte store at 0x1ffc splits into 4 bytes at 0x8000_2ffc and 4 bytes at 0x8000_5000.
  const uint64_t pattern = 0x1122'3344'5566'7788ULL;
  ASSERT_TRUE(mmu.Store(cpu, csrs, 0x1FFCULL, 8, pattern));

  uint64_t lo32 = 0;
  uint64_t hi32 = 0;
  ASSERT_TRUE(bus.ReadPhys(phys_page1 + 0xFFCULL, 4, lo32));
  ASSERT_TRUE(bus.ReadPhys(phys_page2 + 0x000ULL, 4, hi32));
  EXPECT_EQ(lo32, 0x5566'7788ULL);
  EXPECT_EQ(hi32, 0x1122'3344ULL);

  // 8-byte load at 0x1ffc reassembles all 8 bytes cleanly.
  uint64_t loaded = 0;
  ASSERT_TRUE(mmu.Load(cpu, csrs, 0x1FFCULL, 8, loaded));
  EXPECT_EQ(loaded, pattern);

  // Non-power-of-two byte split (5 bytes + 3 bytes at 0x1ffb) also works cleanly.
  const uint64_t odd_pattern = 0xA1B2'C3D4'E5F6'0718ULL;
  ASSERT_TRUE(mmu.Store(cpu, csrs, 0x1FFBULL, 8, odd_pattern));
  ASSERT_TRUE(mmu.Load(cpu, csrs, 0x1FFBULL, 8, loaded));
  EXPECT_EQ(loaded, odd_pattern);

  // Cross-page 4-byte fetch at 0x1ffe splits 2 bytes + 2 bytes across discontiguous pages.
  ASSERT_TRUE(bus.WritePhys(phys_page1 + 0xFFEULL, 2, 0xABCDULL));
  ASSERT_TRUE(bus.WritePhys(phys_page2 + 0x000ULL, 2, 0x1234ULL));
  const auto cross_fetch = mmu.FetchNoTrap(cpu, csrs, 0x1FFEULL, 4);
  ASSERT_TRUE(cross_fetch.ok);
  EXPECT_EQ(cross_fetch.value, 0x1234'ABCDULL);

  // Snapshot page 1 bytes before unmapping page 2 to verify precise-trap non-mutation on store
  // fault.
  uint64_t saved_page1_tail = 0;
  ASSERT_TRUE(bus.ReadPhys(phys_page1 + 0xFF8ULL, 8, saved_page1_tail));

  // Unmap page 0x2000 and flush TLB.
  WriteU64Dram(bus, l0_pt + 2 * 8, 0ULL);
  tlb.FlushVaddr(0x2000ULL);

  // Cross-page store that faults on page 2 must NOT modify page 1 and reports `tval == 0x2000`.
  EXPECT_FALSE(mmu.Store(cpu, csrs, 0x1FFCULL, 8, 0xFFFF'FFFF'FFFF'FFFFULL));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_PAGE_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, 0x2000ULL);
  uint64_t page1_tail_after = 0;
  ASSERT_TRUE(bus.ReadPhys(phys_page1 + 0xFF8ULL, 8, page1_tail_after));
  EXPECT_EQ(page1_tail_after, saved_page1_tail);

  // Cross-page load at 0x1ffc raises LoadPageFault with `stval == 0x2000` (the second page!).
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, csrs, 0x1FFCULL, 8, loaded));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, 0x2000ULL);

  prism::TakeTrap(cpu, csrs, cpu.pending_trap);
  EXPECT_EQ(csrs.Read(prism::csr::kStval, cpu).value, 0x2000ULL);
}

// Review Focus #2: Code-page write tracking never populates `write_tag` and fires callback.
TEST(MmuTlbTest, CodePageWriteTrackingNeverInstallsWriteTagAndFiresCallback) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  std::vector<uint64_t> invalidated_pages;
  Mmu mmu(bus, tlb, [&invalidated_pages](uint64_t paddr) { invalidated_pages.push_back(paddr); });
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  bool ctx_changed = false;

  const uint64_t l2_pt = kDramBase + 0x7000;
  const uint64_t l1_pt = kDramBase + 0x8000;
  const uint64_t l0_pt = kDramBase + 0x9000;
  const uint64_t code_paddr = kDramBase + 0x1000;
  const uint64_t code_vaddr = 0x10000ULL;

  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, code_vaddr, code_paddr,
            kPteV | kPteR | kPteW | kPteX | kPteA | kPteD);

  cpu.priv = PrivMode::SUPERVISOR;

  // Mark physical page `0x8000_1000` as a code page.
  bus.MarkCodePage(code_paddr);
  EXPECT_TRUE(bus.IsCodePage(code_paddr));
  EXPECT_TRUE(bus.IsCodePage(code_paddr + 0x124ULL));

  // Loads and fetches may install `read_tag`/`exec_tag`, while `write_tag` stays invalid.
  uint64_t tmp = 0;
  ASSERT_TRUE(mmu.Load(cpu, csrs, code_vaddr + 0x10, 4, tmp));
  EXPECT_EQ(tlb.EntryFor(code_vaddr).read_tag, code_vaddr);
  EXPECT_EQ(tlb.EntryFor(code_vaddr).write_tag, prism::kInvalidTlbTag);
  EXPECT_TRUE(invalidated_pages.empty());

  // First store into the code page writes DRAM, fires `on_code_page_write(0x8000_1000)`,
  // and MUST NOT populate `write_tag` in `SoftTlb`.
  ASSERT_TRUE(mmu.Store(cpu, csrs, code_vaddr + 0x20, 4, 0x0000'0013ULL));
  EXPECT_EQ(tlb.EntryFor(code_vaddr).write_tag, prism::kInvalidTlbTag);
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], code_paddr);

  uint64_t written = 0;
  ASSERT_TRUE(bus.ReadPhys(code_paddr + 0x20, 4, written));
  EXPECT_EQ(written, 0x0000'0013ULL);

  // Second store into the same code page also takes the slow path and fires again.
  ASSERT_TRUE(mmu.Store(cpu, csrs, code_vaddr + 0x24, 4, 0x0000'0073ULL));
  EXPECT_EQ(tlb.EntryFor(code_vaddr).write_tag, prism::kInvalidTlbTag);
  ASSERT_EQ(invalidated_pages.size(), 2U);
  EXPECT_EQ(invalidated_pages[1], code_paddr);

  // After clearing code-page tracking, stores may install `write_tag` and skip callback.
  bus.ClearAllCodePages();
  EXPECT_FALSE(bus.IsCodePage(code_paddr));
  ASSERT_TRUE(mmu.Store(cpu, csrs, code_vaddr + 0x28, 4, 0x1234'5678ULL));
  EXPECT_EQ(tlb.EntryFor(code_vaddr).write_tag, code_vaddr);
  EXPECT_EQ(invalidated_pages.size(), 2U);

  // Virtual alias test: map `alias_vaddr` to the same physical page `code_paddr`,
  // populate both `write_tag`s, then mark as code page + invalidate all write tags.
  const uint64_t alias_vaddr = 0x22000ULL;
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, alias_vaddr, code_paddr,
            kPteV | kPteR | kPteW | kPteX | kPteA | kPteD);
  ASSERT_TRUE(mmu.Store(cpu, csrs, alias_vaddr + 0x30, 4, 0xAAAA'BBBBULL));
  EXPECT_EQ(tlb.EntryFor(alias_vaddr).write_tag, alias_vaddr);

  bus.MarkCodePage(code_paddr);
  tlb.InvalidateAllWriteTags();
  EXPECT_EQ(tlb.EntryFor(code_vaddr).write_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(alias_vaddr).write_tag, prism::kInvalidTlbTag);

  ASSERT_TRUE(mmu.Store(cpu, csrs, alias_vaddr + 0x34, 4, 0xCCCC'DDDDULL));
  EXPECT_EQ(tlb.EntryFor(alias_vaddr).write_tag, prism::kInvalidTlbTag);
  ASSERT_EQ(invalidated_pages.size(), 3U);
  EXPECT_EQ(invalidated_pages[2], code_paddr);
}

TEST(MmuTlbTest, UnmarkCodePageClearsSinglePageAndRestoresWriteFastPath) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  std::vector<uint64_t> invalidated_pages;
  Mmu mmu(bus, tlb, [&invalidated_pages](uint64_t paddr) { invalidated_pages.push_back(paddr); });
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  const uint64_t page_a = kDramBase + 0x1000ULL;
  const uint64_t page_b = kDramBase + 0x2000ULL;

  bus.MarkCodePage(page_a);
  bus.MarkCodePage(page_b);
  EXPECT_TRUE(bus.IsCodePage(page_a));
  EXPECT_TRUE(bus.IsCodePage(page_b));

  // Unmarking `page_a` must leave `page_b` marked.
  bus.UnmarkCodePage(page_a + 0x120ULL);
  EXPECT_FALSE(bus.IsCodePage(page_a));
  EXPECT_TRUE(bus.IsCodePage(page_b));

  // Stores to unmarked `page_a` reinstall `SoftTlbEntry::write_tag` with no callback.
  ASSERT_TRUE(mmu.Store(cpu, csrs, page_a + 0x10ULL, 4, 0x1122'3344ULL));
  EXPECT_EQ(tlb.EntryFor(page_a).write_tag, page_a);
  EXPECT_TRUE(invalidated_pages.empty());

  // Stores to still-marked `page_b` continue taking the SMC invalidation path.
  ASSERT_TRUE(mmu.Store(cpu, csrs, page_b + 0x10ULL, 4, 0x5566'7788ULL));
  EXPECT_EQ(tlb.EntryFor(page_b).write_tag, prism::kInvalidTlbTag);
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], page_b);
}

TEST(MmuTlbTest, DebugReadWriteIsSideEffectFreeAndAtomicAcrossPages) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  std::vector<uint64_t> invalidated_pages;
  Mmu mmu(bus, tlb, [&invalidated_pages](uint64_t paddr) { invalidated_pages.push_back(paddr); });
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;
  bool ctx_changed = false;

  const uint64_t l2_pt = kDramBase + 0x1000;
  const uint64_t l1_pt = kDramBase + 0x2000;
  const uint64_t l0_pt = kDramBase + 0x3000;
  const uint64_t phys_p0 = kDramBase + 0x4000;
  const uint64_t phys_p1 = kDramBase + 0x6000;
  const uint64_t va_p0 = 0x1000ULL;
  const uint64_t va_p1 = 0x2000ULL;

  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));

  // Page 0: U-mode read/exec-only (`W=0, A=0, D=0, U=1`); Page 1: S-mode RW (`A=0, D=0, U=0`).
  const uint64_t pte0_flags = kPteV | kPteR | kPteX | kPteU;
  const uint64_t pte1_flags = kPteV | kPteR | kPteW;
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_p0, phys_p0, pte0_flags);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_p1, phys_p1, pte1_flags);

  // Seed discontiguous bytes across the page boundary (`0x1FFE..0x2003`).
  ASSERT_TRUE(bus.WritePhys(phys_p0 + 0xFFEULL, 2, 0x2211ULL));
  ASSERT_TRUE(bus.WritePhys(phys_p1 + 0x000ULL, 4, 0x6655'4433ULL));

  bus.MarkCodePage(phys_p0);
  cpu.priv = PrivMode::SUPERVISOR;  // `sstatus.SUM == 0`: normal load/store to `va_p0` would fault.

  // 1. `DebugRead` spans both pages without flipping `A`/`D`, populating `SoftTlb`, or trapping.
  uint8_t read_buf[6]{};
  ASSERT_TRUE(mmu.DebugRead(cpu, csrs, va_p0 + 0xFFEULL, sizeof(read_buf), read_buf));
  const uint8_t expected_init[6] = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66};
  EXPECT_EQ(std::memcmp(read_buf, expected_init, sizeof(read_buf)), 0);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(tlb.EntryFor(va_p0).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(va_p1).read_tag, prism::kInvalidTlbTag);

  uint64_t pte0_after = 0;
  uint64_t pte1_after = 0;
  ASSERT_TRUE(bus.ReadPhys(l0_pt + 1 * 8, 8, pte0_after));
  ASSERT_TRUE(bus.ReadPhys(l0_pt + 2 * 8, 8, pte1_after));
  EXPECT_EQ(pte0_after & (kPteA | kPteD), 0ULL);
  EXPECT_EQ(pte1_after & (kPteA | kPteD), 0ULL);

  // 2. `DebugWrite` writes across `W=0, U=1` page 0 and page 1, fires SMC callback on `phys_p0`,
  //    and still leaves PTE `A`/`D` untouched.
  const uint8_t new_bytes[6] = {0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF};
  ASSERT_TRUE(mmu.DebugWrite(cpu, csrs, va_p0 + 0xFFEULL, sizeof(new_bytes), new_bytes));
  ASSERT_TRUE(mmu.DebugRead(cpu, csrs, va_p0 + 0xFFEULL, sizeof(read_buf), read_buf));
  EXPECT_EQ(std::memcmp(read_buf, new_bytes, sizeof(read_buf)), 0);
  EXPECT_FALSE(cpu.trap_pending);
  ASSERT_EQ(invalidated_pages.size(), 1U);
  EXPECT_EQ(invalidated_pages[0], phys_p0);

  ASSERT_TRUE(bus.ReadPhys(l0_pt + 1 * 8, 8, pte0_after));
  ASSERT_TRUE(bus.ReadPhys(l0_pt + 2 * 8, 8, pte1_after));
  EXPECT_EQ(pte0_after & (kPteA | kPteD), 0ULL);
  EXPECT_EQ(pte1_after & (kPteA | kPteD), 0ULL);

  // 3. `DebugWrite` straddling into unmapped page 2 (`0x3000`) must fail atomically without
  //    clobbering page 1's tail bytes.
  ASSERT_TRUE(bus.WritePhys(phys_p1 + 0xFFEULL, 2, 0x9988ULL));
  const uint8_t sentinel[6] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06};
  EXPECT_FALSE(mmu.DebugWrite(cpu, csrs, va_p1 + 0xFFEULL, sizeof(sentinel), sentinel));
  EXPECT_FALSE(cpu.trap_pending);

  uint64_t p1_tail = 0;
  ASSERT_TRUE(bus.ReadPhys(phys_p1 + 0xFFEULL, 2, p1_tail));
  EXPECT_EQ(p1_tail, 0x9988ULL);

  // 4. 64-bit VA wraparound (`UINT64_MAX - 2` with length 8) must be rejected cleanly.
  EXPECT_FALSE(mmu.DebugRead(cpu, csrs, UINT64_MAX - 2ULL, sizeof(read_buf), read_buf));
  EXPECT_FALSE(mmu.DebugWrite(cpu, csrs, UINT64_MAX - 2ULL, sizeof(sentinel), sentinel));
}

TEST(MmuTlbTest, PerHartCodePageBitmaskTracksAndClearsHartsIndependently) {
  AddressSpace bus(kDramBase, kDramSize);
  const uint64_t page_a = kDramBase + 0x1000ULL;
  const uint64_t page_b = kDramBase + 0x2000ULL;

  // First hart marking `page_a` transitions `0 -> nonzero` (returns `true`).
  EXPECT_TRUE(bus.MarkCodePage(page_a, 0U));
  EXPECT_EQ(bus.CodePageHartMask(page_a), 0b0001U);
  EXPECT_TRUE(bus.IsCodePage(page_a));

  // Second hart marking the same page transitions `nonzero -> nonzero` (returns `false`).
  EXPECT_FALSE(bus.MarkCodePage(page_a, 2U));
  EXPECT_EQ(bus.CodePageHartMask(page_a), 0b0101U);
  EXPECT_TRUE(bus.IsCodePage(page_a));

  // Hart 2 also marks `page_b`.
  EXPECT_TRUE(bus.MarkCodePage(page_b, 2U));
  EXPECT_EQ(bus.CodePageHartMask(page_b), 0b0100U);

  // Unmarking Hart 0 on `page_a` must keep Hart 2's bit intact.
  bus.UnmarkCodePage(page_a + 0x40ULL, 0U);
  EXPECT_EQ(bus.CodePageHartMask(page_a), 0b0100U);
  EXPECT_TRUE(bus.IsCodePage(page_a));

  // Clearing all code pages for Hart 2 clears Hart 2 on both `page_a` and `page_b`.
  bus.ClearAllCodePages(2U);
  EXPECT_EQ(bus.CodePageHartMask(page_a), 0U);
  EXPECT_EQ(bus.CodePageHartMask(page_b), 0U);
  EXPECT_FALSE(bus.IsCodePage(page_a));

  // Dedicated `kSharedCodePageBit` (bit 31) is isolated from `MarkCodePage`
  // (`hart_id < kMaxHartBits`) and keeps `IsCodePage()` true via
  // `MarkSharedCodePage` even after per-hart bits (`0..30`) are unmarked.
  EXPECT_TRUE(bus.MarkCodePage(page_a, 0U));
  EXPECT_FALSE(bus.MarkCodePage(page_a, AddressSpace::kSharedCodePageBit));
  EXPECT_FALSE(bus.MarkSharedCodePage(page_a));
  bus.UnmarkCodePage(page_a, 0U);
  EXPECT_TRUE(bus.IsCodePage(page_a));
  EXPECT_EQ(bus.CodePageHartMask(page_a), uint32_t{1} << AddressSpace::kSharedCodePageBit);
  bus.ClearAllSharedCodePages();
  EXPECT_FALSE(bus.IsCodePage(page_a));
  EXPECT_FALSE(bus.IsCodePage(page_b));

  // Re-marking `page_a` from Hart 1 transitions `0 -> nonzero` again.
  EXPECT_TRUE(bus.MarkCodePage(page_a, 1U));
  EXPECT_EQ(bus.CodePageHartMask(page_a), 0b0010U);
}

TEST(MmuTlbTest, ConcurrentMultiThreadTranslateAtomicAdUpdatesNeverLoseBits) {
  AddressSpace bus(kDramBase, kDramSize);
  const uint64_t l2_pt = kDramBase + 0x1000ULL;
  const uint64_t l1_pt = kDramBase + 0x2000ULL;
  const uint64_t l0_pt = kDramBase + 0x3000ULL;
  const uint64_t data_base = kDramBase + 0x10000ULL;

  // Map 128 distinct 4 KiB pages with `A=0, D=0` initially.
  constexpr size_t kNumPages = 128U;
  for (size_t i = 0; i < kNumPages; ++i) {
    const uint64_t va = 0x10000ULL + (static_cast<uint64_t>(i) << 12);
    const uint64_t pa = data_base + (static_cast<uint64_t>(i) << 12);
    MapSv394k(bus, l2_pt, l1_pt, l0_pt, va, pa, kPteV | kPteR | kPteW | kPteX);
  }

  // Run 4 threads concurrently translating all 128 pages (2 threads LOAD, 2 threads STORE)
  // while asserting every translation succeeds and every PTE ends up with both `A` and `D` set.
  constexpr size_t kNumThreads = 4U;
  std::atomic<bool> start{false};
  std::atomic<bool> any_failed{false};
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);

  for (size_t t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([&, t]() {
      SoftTlb tlb;
      Mmu mmu(bus, tlb, {}, /*smp_mode=*/true);
      CsrBank csrs(MakePhase1Isa());
      CpuState cpu{};
      cpu.priv = PrivMode::MACHINE;
      bool ctx_changed = false;
      if (!csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed)) {
        any_failed.store(true);
        return;
      }
      cpu.priv = PrivMode::SUPERVISOR;

      while (!start.load(std::memory_order_acquire)) {
      }

      const AccessType access = (t % 2U == 0U) ? AccessType::LOAD : AccessType::STORE;
      for (size_t round = 0; round < 4U; ++round) {
        for (size_t i = 0; i < kNumPages; ++i) {
          const uint64_t va = 0x10000ULL + (static_cast<uint64_t>(i) << 12);
          const uint64_t expected_pa = data_base + (static_cast<uint64_t>(i) << 12);
          const prism::TranslateResult res = mmu.Translate(cpu, csrs, va, access);
          if (!res.ok || res.paddr != expected_pa) {
            any_failed.store(true);
            return;
          }
        }
      }
    });
  }

  start.store(true, std::memory_order_release);
  for (std::thread& th : threads) {
    th.join();
  }

  EXPECT_FALSE(any_failed.load());
  for (size_t i = 0; i < kNumPages; ++i) {
    const uint64_t va = 0x10000ULL + (static_cast<uint64_t>(i) << 12);
    const uint64_t vpn0 = (va >> 12) & 0x1FFULL;
    uint64_t pte = 0;
    ASSERT_TRUE(bus.ReadPhys(l0_pt + vpn0 * 8ULL, 8, pte));
    EXPECT_EQ(pte & (kPteA | kPteD), kPteA | kPteD) << "Lost A/D bit on page " << i;
  }
}

TEST(MmuTlbTest, FourBankSoftTlbPreservesEntriesAcrossPrivAndSumAndShootsDownWriteTags) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  Mmu mmu(bus, tlb, {});
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.tlb_ptr = tlb.Data();
  bool ctx_changed = false;

  const uint64_t l2_pt = kDramBase + 0x1000;
  const uint64_t l1_pt = kDramBase + 0x2000;
  const uint64_t l0_pt = kDramBase + 0x3000;
  const uint64_t s_pa = kDramBase + 0x8000;
  const uint64_t u_pa = kDramBase + 0x9000;
  const uint64_t m_pa = kDramBase + 0xA000;
  const uint64_t va_s = 0x10000ULL;
  const uint64_t va_u = 0x20000ULL;

  ASSERT_TRUE(bus.WritePhys(s_pa, 8, 0x1111'2222'3333'4444ULL));
  ASSERT_TRUE(bus.WritePhys(u_pa, 8, 0x5555'6666'7777'8888ULL));
  ASSERT_TRUE(bus.WritePhys(m_pa, 8, 0x9999'AAAA'BBBB'CCCCULL));

  cpu.priv = PrivMode::MACHINE;
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_s, s_pa, kPteV | kPteR | kPteW | kPteA | kPteD);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_u, u_pa, kPteV | kPteR | kPteW | kPteU | kPteA | kPteD);

  uint64_t val = 0;

  // 1. Populate all 4 banks (`MACHINE`, `USER`, `SUPERVISOR`, `SUPERVISOR_SUM`).
  ASSERT_TRUE(mmu.Store(cpu, csrs, m_pa, 8, 0x9999'AAAA'BBBB'CCCCULL));
  EXPECT_EQ(tlb.ActiveBank(), prism::TlbBank::MACHINE);
  EXPECT_EQ(cpu.tlb_ptr, tlb.Data(prism::TlbBank::MACHINE));

  cpu.priv = PrivMode::USER;
  ASSERT_TRUE(mmu.Store(cpu, csrs, va_u, 8, 0x5555'6666'7777'8888ULL));
  EXPECT_EQ(tlb.ActiveBank(), prism::TlbBank::USER);
  EXPECT_EQ(cpu.tlb_ptr, tlb.Data(prism::TlbBank::USER));

  cpu.priv = PrivMode::SUPERVISOR;
  ASSERT_TRUE(mmu.Store(cpu, csrs, va_s, 8, 0x1111'2222'3333'4444ULL));
  EXPECT_EQ(tlb.ActiveBank(), prism::TlbBank::SUPERVISOR);
  EXPECT_EQ(cpu.tlb_ptr, tlb.Data(prism::TlbBank::SUPERVISOR));

  ASSERT_TRUE(csrs.Write(prism::csr::kSstatus, cpu, prism::csr::kSstatusSum, ctx_changed));
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_u, 8, val));
  EXPECT_EQ(val, 0x5555'6666'7777'8888ULL);
  EXPECT_EQ(tlb.ActiveBank(), prism::TlbBank::SUPERVISOR_SUM);
  EXPECT_EQ(cpu.tlb_ptr, tlb.Data(prism::TlbBank::SUPERVISOR_SUM));

  // 2. Verify all 4 banks remained simultaneously warm without flushing one another!
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::MACHINE, m_pa).write_tag, m_pa);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::USER, va_u).write_tag, va_u);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_s).write_tag, va_s);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR_SUM, va_u).read_tag, va_u);

  // 3. Clearing `SUM` switches back to `SUPERVISOR` bank and still forbids `va_u`.
  ASSERT_TRUE(csrs.Write(prism::csr::kSstatus, cpu, 0ULL, ctx_changed));
  mmu.SyncActiveTlb(cpu, csrs);
  EXPECT_EQ(tlb.ActiveBank(), prism::TlbBank::SUPERVISOR);
  EXPECT_EQ(cpu.tlb_ptr, tlb.Data(prism::TlbBank::SUPERVISOR));
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_s).write_tag, va_s);
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_u, 8, val));
  cpu.trap_pending = false;

  // 4. `InvalidateAllWriteTags` clears `write_tag` across ALL 4 banks for SMP SMC.
  tlb.InvalidateAllWriteTags();
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::MACHINE, m_pa).write_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::USER, va_u).write_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_s).write_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR_SUM, va_u).read_tag, va_u);

  // 5. `FlushSv39Tlb` clears all 3 Sv39 banks while preserving the bare `MACHINE` bank.
  cpu.priv = PrivMode::MACHINE;
  ASSERT_TRUE(mmu.Load(cpu, csrs, m_pa, 8, val));
  mmu.FlushSv39Tlb();
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::USER, va_u).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_s).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR_SUM, va_u).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::MACHINE, m_pa).read_tag, m_pa);
}

TEST(MmuTlbTest, DebugReadMmioUsesSideEffectFreePeek) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  Mmu mmu(bus, tlb, {});
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  prism::Plic plic(/*num_harts=*/1U);
  prism::Uart16550 uart(plic, prism::Uart16550::kDefaultIrq);

  ASSERT_TRUE(bus.RegisterMmio(prism::Plic::kBaseAddr, prism::Plic::kSize, &plic).IsOk());
  ASSERT_TRUE(bus.RegisterMmio(prism::Uart16550::kBaseAddr, prism::Uart16550::kSize, &uart).IsOk());

  // Enable UART RX interrupt on PLIC S-mode context 1 and inject an incoming byte.
  plic.Write(static_cast<uint64_t>(prism::Uart16550::kDefaultIrq) * 4ULL, 4, 1ULL);
  plic.Write(prism::Plic::kEnableBase + 1ULL * prism::Plic::kEnableStride, 4,
             1ULL << prism::Uart16550::kDefaultIrq);
  plic.Write(prism::Plic::kContextBase + 1ULL * prism::Plic::kContextStride, 4, 0ULL);
  uart.Write(prism::Uart16550::kRegIerDlm, 1, prism::Uart16550::kIerRxEnable);
  uart.PushRxByte('Z');
  ASSERT_TRUE(plic.SeipPending(0U));

  // `Mmu::DebugRead` on UART RBR and PLIC claim must observe live values without side effects.
  uint8_t uart_byte = 0;
  ASSERT_TRUE(mmu.DebugRead(
      cpu, csrs, prism::Uart16550::kBaseAddr + prism::Uart16550::kRegRbrThrDll, 1U, &uart_byte));
  EXPECT_EQ(uart_byte, static_cast<uint8_t>('Z'));

  const uint64_t claim_paddr = prism::Plic::kBaseAddr + prism::Plic::kContextBase +
                               1ULL * prism::Plic::kContextStride + 4ULL;
  uint32_t claim_val = 0;
  ASSERT_TRUE(mmu.DebugRead(cpu, csrs, claim_paddr, sizeof(claim_val),
                            reinterpret_cast<uint8_t*>(&claim_val)));
  EXPECT_EQ(claim_val, prism::Uart16550::kDefaultIrq);

  // Neither the UART RX FIFO nor the PLIC pending IRQ should have been consumed.
  EXPECT_TRUE(plic.SeipPending(0U));
  EXPECT_EQ(uart.Read(prism::Uart16550::kRegRbrThrDll, 1), static_cast<uint64_t>('Z'));
}

TEST(MmuTlbTest, FetchNoTrapReturnsFaultWithoutMutatingCpuState) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  Mmu mmu(bus, tlb, {});
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::MACHINE;

  // Store a known 32-bit word in DRAM and verify 2-byte and 4-byte `FetchNoTrap`.
  const uint64_t code_pa = kDramBase + 0x1000ULL;
  ASSERT_TRUE(bus.WritePhys(code_pa, 4, 0x1234'5678ULL));

  const prism::FetchResult ok2 = mmu.FetchNoTrap(cpu, csrs, code_pa, 2);
  ASSERT_TRUE(ok2.ok);
  EXPECT_EQ(ok2.value, 0x5678ULL);
  EXPECT_FALSE(cpu.trap_pending);

  const prism::FetchResult ok4 = mmu.FetchNoTrap(cpu, csrs, code_pa, 4);
  ASSERT_TRUE(ok4.ok);
  EXPECT_EQ(ok4.value, 0x1234'5678ULL);
  EXPECT_FALSE(cpu.trap_pending);

  // Unmapped physical address -> INSTRUCTION_ACCESS_FAULT without mutating `cpu`.
  const uint64_t unmapped_pa = 0x9000'0000ULL;
  const prism::FetchResult access_fail = mmu.FetchNoTrap(cpu, csrs, unmapped_pa, 4);
  EXPECT_FALSE(access_fail.ok);
  EXPECT_FALSE(access_fail.fault.is_interrupt);
  EXPECT_EQ(access_fail.fault.code, static_cast<uint64_t>(ExceptionCode::INSTRUCTION_ACCESS_FAULT));
  EXPECT_EQ(access_fail.fault.tval, unmapped_pa);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.code, 0ULL);

  // Sv39 non-executable (`X = 0`) page -> INSTRUCTION_PAGE_FAULT without mutating `cpu`.
  const uint64_t l2_pt = kDramBase + 0x4000ULL;
  const uint64_t l1_pt = kDramBase + 0x5000ULL;
  const uint64_t l0_pt = kDramBase + 0x6000ULL;
  const uint64_t data_pa = kDramBase + 0x7000ULL;
  const uint64_t no_exec_va = 0x0000'0000'1000'2000ULL;
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, no_exec_va, data_pa, kPteV | kPteR | kPteW | kPteA | kPteD);

  bool ctx_changed = false;
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));
  cpu.priv = PrivMode::SUPERVISOR;

  const prism::FetchResult page_fail = mmu.FetchNoTrap(cpu, csrs, no_exec_va, 4);
  EXPECT_FALSE(page_fail.ok);
  EXPECT_FALSE(page_fail.fault.is_interrupt);
  EXPECT_EQ(page_fail.fault.code, static_cast<uint64_t>(ExceptionCode::INSTRUCTION_PAGE_FAULT));
  EXPECT_EQ(page_fail.fault.tval, no_exec_va);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.code, 0ULL);
}

TEST(MmuTlbTest, TranslateDebugMatchesWalkSv39GeometryAndBypassesPermissionsAndAd) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  Mmu mmu(bus, tlb, {});
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::SUPERVISOR;

  const uint64_t l2_pt = kDramBase + 0x4000ULL;
  const uint64_t l1_pt = kDramBase + 0x5000ULL;
  const uint64_t l0_pt = kDramBase + 0x6000ULL;

  // 1. 4 KiB user-only execute-only leaf (`U=1, X=1, R=0, W=0, A=0, D=0`) at `0x1000_2000`.
  const uint64_t va_4k = 0x0000'0000'1000'2000ULL;
  const uint64_t pa_4k = kDramBase + 0x7000ULL;
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_4k, pa_4k, kPteV | kPteX | kPteU);
  const uint64_t l0_pte_addr = l0_pt + (((va_4k >> 12) & 0x1FFULL) * 8ULL);
  const uint64_t initial_l0_pte = ReadU64Dram(bus, l0_pte_addr);

  // 2. 2 MiB megapage at `0x8000_0000` (`vpn2 = 2`) -> `0x8020_0000` (aligned PPN[0] == 0).
  const uint64_t va_2m = 0x0000'0000'8000'0000ULL;
  const uint64_t pa_2m = 0x0000'0000'8020'0000ULL;
  const uint64_t l1_2m_pt = kDramBase + 0x8000ULL;
  WriteU64Dram(bus, l2_pt + (((va_2m >> 30) & 0x1FFULL) * 8ULL), MakePte(l1_2m_pt, kPteV));
  WriteU64Dram(bus, l1_2m_pt + (((va_2m >> 21) & 0x1FFULL) * 8ULL), MakePte(pa_2m, kPteV | kPteR));

  // 3. 1 GiB gigapage at `0x4000_0000` (`vpn2 = 1`) -> `0x8000_0000` (aligned PPN[1:0] == 0).
  const uint64_t va_1g = 0x0000'0000'4000'0000ULL;
  const uint64_t pa_1g = 0x0000'0000'8000'0000ULL;
  WriteU64Dram(bus, l2_pt + (((va_1g >> 30) & 0x1FFULL) * 8ULL), MakePte(pa_1g, kPteV | kPteR));

  // 4. Misaligned 2 MiB megapage (`PPN[0] != 0`) and reserved-bit PTE (`bit 54 == 1`).
  const uint64_t va_bad_align = 0x0000'0000'8020'0000ULL;
  WriteU64Dram(bus, l1_2m_pt + (((va_bad_align >> 21) & 0x1FFULL) * 8ULL),
               MakePte(0x8020'1000ULL, kPteV | kPteR));
  const uint64_t va_bad_rsv = 0x0000'0000'8040'0000ULL;
  WriteU64Dram(bus, l1_2m_pt + (((va_bad_rsv >> 21) & 0x1FFULL) * 8ULL),
               MakePte(0x8040'0000ULL, kPteV | kPteR) | (uint64_t{1} << 54));

  bool ctx_changed = false;
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));

  // `TranslateDebug` resolves 4 KiB (`U=1, X=1, A=0`) in S-mode with `SUM=0`,
  // never mutating `A`/`D` bits on the PTE.
  EXPECT_EQ(mmu.TranslateDebug(cpu, csrs, va_4k + 0x345ULL), pa_4k + 0x345ULL);
  EXPECT_EQ(ReadU64Dram(bus, l0_pte_addr), initial_l0_pte);

  // Megapage & gigapage physical offsets match architectural Sv39 geometry.
  EXPECT_EQ(mmu.TranslateDebug(cpu, csrs, va_2m + 0x12'3456ULL), pa_2m + 0x12'3456ULL);
  EXPECT_EQ(mmu.TranslateDebug(cpu, csrs, va_1g + 0x0123'4567ULL), pa_1g + 0x0123'4567ULL);

  // Misaligned superpage, reserved bits, and non-canonical VA are rejected.
  EXPECT_EQ(mmu.TranslateDebug(cpu, csrs, va_bad_align), std::nullopt);
  EXPECT_EQ(mmu.TranslateDebug(cpu, csrs, va_bad_rsv), std::nullopt);
  EXPECT_EQ(mmu.TranslateDebug(cpu, csrs, 0x0000'0040'0000'0000ULL), std::nullopt);

  // In M-mode even with `mstatus.MPRV == 1` (`MPP = S`), `TranslateDebug`
  // uses `cpu.priv == MACHINE` (1:1 bare identity).
  cpu.priv = PrivMode::MACHINE;
  const uint64_t mprv_s = prism::csr::kMstatusMprv | (uint64_t{1} << prism::csr::kMstatusMppShift);
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, mprv_s, ctx_changed));
  EXPECT_EQ(mmu.TranslateDebug(cpu, csrs, va_4k), va_4k);
}

TEST(MmuTlbTest, StoreReportsTranslatedPhysicalSlicesAndTranslatedPhysHelpersHandleMmioAndSmc) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  std::vector<uint64_t> smc_pages;
  Mmu mmu(bus, tlb, [&](uint64_t page) { smc_pages.push_back(page); });
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::SUPERVISOR;

  MockMmioDevice mmio;
  const uint64_t mmio_base = 0x1000'0000ULL;
  ASSERT_TRUE(bus.RegisterMmio(mmio_base, 0x1000ULL, &mmio).IsOk());

  // Map two non-contiguous Sv39 4 KiB pages (`va0` -> `pa0`, `va1` -> `pa1`).
  const uint64_t l2_pt = kDramBase + 0x4000ULL;
  const uint64_t l1_pt = kDramBase + 0x5000ULL;
  const uint64_t l0_pt = kDramBase + 0x6000ULL;
  const uint64_t va0 = 0x0000'0000'1000'0000ULL;
  const uint64_t va1 = va0 + prism::kPageSize;
  const uint64_t pa0 = kDramBase + 0xA000ULL;
  const uint64_t pa1 = kDramBase + 0xC000ULL;
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va0, pa0, kPteV | kPteR | kPteW | kPteA | kPteD);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va1, pa1, kPteV | kPteR | kPteW | kPteA | kPteD);

  bool ctx_changed = false;
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));

  // 1. Single-page `Store` (cold TLB miss, then warm SoftTLB fast-path hit)
  //    both report exact `paddr1` / `len1` and `len2 == 0`.
  prism::StorePhysInfo info_miss{};
  ASSERT_TRUE(mmu.Store(cpu, csrs, va0 + 0x120ULL, 8, 0x1122'3344'5566'7788ULL, &info_miss));
  EXPECT_EQ(info_miss.paddr1, pa0 + 0x120ULL);
  EXPECT_EQ(info_miss.len1, 8U);
  EXPECT_EQ(info_miss.len2, 0U);

  prism::StorePhysInfo info_hit{};
  ASSERT_TRUE(mmu.Store(cpu, csrs, va0 + 0x128ULL, 4, 0xAABB'CCDDU, &info_hit));
  EXPECT_EQ(info_hit.paddr1, pa0 + 0x128ULL);
  EXPECT_EQ(info_hit.len1, 4U);
  EXPECT_EQ(info_hit.len2, 0U);

  // 2. Cross-page 8-byte `Store` straddling `va0 + 0xFFC` reports both slices.
  prism::StorePhysInfo info_cross{};
  ASSERT_TRUE(mmu.Store(cpu, csrs, va0 + 0xFFCULL, 8, 0xDEAD'BEEF'CAFE'BABEULL, &info_cross));
  EXPECT_EQ(info_cross.paddr1, pa0 + 0xFFCULL);
  EXPECT_EQ(info_cross.len1, 4U);
  EXPECT_EQ(info_cross.paddr2, pa1);
  EXPECT_EQ(info_cross.len2, 4U);

  // 3. `ReadTranslatedPhys` and `StoreTranslatedPhys` on MMIO + DRAM code page.
  mmio.next_read_value = 0x5566'7788ULL;
  uint64_t mmio_read = 0;
  ASSERT_TRUE(mmu.ReadTranslatedPhys(mmio_base + 0x10ULL, 4, mmio_read));
  EXPECT_EQ(mmio_read, 0x5566'7788ULL);

  ASSERT_TRUE(mmu.StoreTranslatedPhys(cpu, csrs, mmio_base + 0x10ULL, mmio_base + 0x10ULL, 4,
                                      0x99AA'BBCCULL));
  EXPECT_EQ(mmio.last_written, 0x99AA'BBCCULL);

  // Code-page write via `StoreTranslatedPhys` fires SMC callback and clears write_tag.
  bus.MarkCodePage(pa0);
  smc_pages.clear();
  ASSERT_TRUE(mmu.StoreTranslatedPhys(cpu, csrs, va0 + 0x20ULL, pa0 + 0x20ULL, 4, 0x1357'2468ULL));
  ASSERT_EQ(smc_pages.size(), 1U);
  EXPECT_EQ(smc_pages[0], pa0);
  EXPECT_EQ(tlb.EntryFor(va0).write_tag, prism::kInvalidTlbTag);

  // Unmapped physical address returns false without mutating `cpu.trap_pending`.
  EXPECT_FALSE(mmu.ReadTranslatedPhys(0x9000'0000ULL, 4, mmio_read));
  EXPECT_FALSE(mmu.StoreTranslatedPhys(cpu, csrs, 0x9000'0000ULL, 0x9000'0000ULL, 4, 0ULL));
  EXPECT_FALSE(cpu.trap_pending);
}

TEST(MmuTlbTest, AddressSpaceRejectsOverlappingMmioAndDispatchesSortedBinarySearch) {
  AddressSpace bus(kDramBase, kDramSize);
  MockMmioDevice dev_a;
  MockMmioDevice dev_b;
  MockMmioDevice dev_c;
  MockMmioDevice dev_adj;
  dev_a.next_read_value = 0x1111'1111ULL;
  dev_b.next_read_value = 0x2222'2222ULL;
  dev_c.next_read_value = 0x3333'3333ULL;
  dev_adj.next_read_value = 0x4444'4444ULL;

  // 1. Overlapping DRAM (start, interior, straddling start/end) must be rejected.
  EXPECT_EQ(bus.RegisterMmio(kDramBase, 0x1000ULL, &dev_a).Code(),
            prism::ErrorCode::INVALID_ARGUMENT);
  EXPECT_EQ(bus.RegisterMmio(kDramBase + 0x2000ULL, 0x1000ULL, &dev_a).Code(),
            prism::ErrorCode::INVALID_ARGUMENT);
  EXPECT_EQ(bus.RegisterMmio(kDramBase - 0x100ULL, 0x200ULL, &dev_a).Code(),
            prism::ErrorCode::INVALID_ARGUMENT);
  EXPECT_EQ(bus.RegisterMmio(kDramBase + kDramSize - 0x100ULL, 0x200ULL, &dev_a).Code(),
            prism::ErrorCode::INVALID_ARGUMENT);

  // 2. Register 3 MMIO windows in reverse address order plus an adjacent window
  //    touching the end of `dev_b` (touching boundaries do NOT overlap).
  ASSERT_TRUE(bus.RegisterMmio(0x3000'0000ULL, 0x1000ULL, &dev_c).IsOk());
  ASSERT_TRUE(bus.RegisterMmio(0x2000'0000ULL, 0x1000ULL, &dev_b).IsOk());
  ASSERT_TRUE(bus.RegisterMmio(0x1000'0000ULL, 0x1000ULL, &dev_a).IsOk());
  ASSERT_TRUE(bus.RegisterMmio(0x2000'1000ULL, 0x1000ULL, &dev_adj).IsOk());

  // 3. Any overlap with an existing MMIO window (exact, subset, superset, edge) fails.
  EXPECT_EQ(bus.RegisterMmio(0x2000'0000ULL, 0x1000ULL, &dev_a).Code(),
            prism::ErrorCode::INVALID_ARGUMENT);
  EXPECT_EQ(bus.RegisterMmio(0x2000'0800ULL, 0x100ULL, &dev_a).Code(),
            prism::ErrorCode::INVALID_ARGUMENT);
  EXPECT_EQ(bus.RegisterMmio(0x1FFF'F800ULL, 0x1000ULL, &dev_a).Code(),
            prism::ErrorCode::INVALID_ARGUMENT);
  EXPECT_EQ(bus.RegisterMmio(0x0FFF'0000ULL, 0x3000'0000ULL, &dev_a).Code(),
            prism::ErrorCode::INVALID_ARGUMENT);

  // 4. Sorted binary search dispatches every window, boundary byte, and gap cleanly.
  uint64_t val = 0;
  ASSERT_TRUE(bus.ReadPhys(0x1000'0000ULL, 4, val));
  EXPECT_EQ(val, 0x1111'1111ULL);
  ASSERT_TRUE(bus.PeekPhys(0x2000'0FFCULL, 4, val));
  EXPECT_EQ(val, 0x2222'2222ULL);
  ASSERT_TRUE(bus.ReadPhys(0x2000'1000ULL, 4, val));
  EXPECT_EQ(val, 0x4444'4444ULL);
  ASSERT_TRUE(bus.ReadPhys(0x3000'0FFCULL, 4, val));
  EXPECT_EQ(val, 0x3333'3333ULL);

  // Cross-window access spanning `dev_b` into `dev_adj` or unmapped gaps must fail.
  EXPECT_FALSE(bus.ReadPhys(0x2000'0FFEULL, 4, val));
  EXPECT_FALSE(bus.ReadPhys(0x0FFF'FFF0ULL, 4, val));
  EXPECT_FALSE(bus.ReadPhys(0x1000'1000ULL, 4, val));
  EXPECT_FALSE(bus.ReadPhys(0x4000'0000ULL, 4, val));
}

TEST(MmuTlbTest, Sv48AndSv57MultiLevelWalkSuperpagesCanonicalAndMprv) {
  auto make_satp = [](uint64_t mode, uint64_t root_pt_paddr) noexcept -> uint64_t {
    return (mode << prism::csr::kSatpModeShift) | (root_pt_paddr >> 12);
  };

  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  Mmu mmu(bus, tlb);
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::SUPERVISOR;
  bool ctx_changed = false;

  // Allocate 5 distinct page-table pages for Sv48 (L3..L0) and Sv57 (L4..L0).
  const uint64_t l4_pt = kDramBase + 0x10000ULL;
  const uint64_t l3_pt = kDramBase + 0x11000ULL;
  const uint64_t l2_pt = kDramBase + 0x12000ULL;
  const uint64_t l1_pt = kDramBase + 0x13000ULL;
  const uint64_t l0_pt = kDramBase + 0x14000ULL;
  const uint64_t data_pa = kDramBase + 0x18000ULL;
  WriteU64Dram(bus, data_pa + 0x40ULL, 0xCAFE'BABE'1234'5678ULL);

  // 1. Sv48 (4-level walk): negative canonical VA (bits [63:48] == 0xFFFF, bit 47 == 1).
  const uint64_t va_sv48 = 0xFFFF'8001'0020'3040ULL;
  const uint64_t vpn3_48 = (va_sv48 >> 39) & 0x1FFULL;
  const uint64_t vpn2_48 = (va_sv48 >> 30) & 0x1FFULL;
  const uint64_t vpn1_48 = (va_sv48 >> 21) & 0x1FFULL;
  const uint64_t vpn0_48 = (va_sv48 >> 12) & 0x1FFULL;
  WriteU64Dram(bus, l3_pt + vpn3_48 * 8, MakePte(l2_pt, kPteV));
  WriteU64Dram(bus, l2_pt + vpn2_48 * 8, MakePte(l1_pt, kPteV));
  WriteU64Dram(bus, l1_pt + vpn1_48 * 8, MakePte(l0_pt, kPteV));
  WriteU64Dram(bus, l0_pt + vpn0_48 * 8, MakePte(data_pa, kPteV | kPteR | kPteW));

  ASSERT_TRUE(
      csrs.Write(prism::csr::kSatp, cpu, make_satp(prism::csr::kSatpModeSv48, l3_pt), ctx_changed));

  uint64_t loaded = 0;
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_sv48, 8, loaded));
  EXPECT_EQ(loaded, 0xCAFE'BABE'1234'5678ULL);
  // Hardware A bit must be set (D still 0 after Load).
  const uint64_t pte_after_load = ReadU64Dram(bus, l0_pt + vpn0_48 * 8);
  EXPECT_NE(pte_after_load & kPteA, 0ULL);
  EXPECT_EQ(pte_after_load & kPteD, 0ULL);

  // Debug translation matches without touching D bit.
  const auto dbg_sv48 = mmu.TranslateDebug(cpu, csrs, va_sv48);
  ASSERT_TRUE(dbg_sv48.has_value());
  EXPECT_EQ(*dbg_sv48, data_pa + 0x40ULL);

  // Non-canonical Sv48 VA (bit 47 == 1, bit 48 == 0) must page-fault.
  const auto bad_sv48 = mmu.Translate(cpu, csrs, 0x0000'8001'0020'3040ULL, prism::AccessType::LOAD);
  EXPECT_FALSE(bad_sv48.ok);
  EXPECT_EQ(bad_sv48.fault.code, static_cast<uint64_t>(prism::ExceptionCode::LOAD_PAGE_FAULT));

  // Sv48 512 GiB superpage (level 3 leaf) & misaligned 512 GiB superpage fault.
  const uint64_t va_512g = 0x0000'0080'1234'5678ULL;  // vpn3 = 1
  const uint64_t pa_512g_base = uint64_t{1} << 39;    // 512 GiB aligned
  WriteU64Dram(bus, l3_pt + 1ULL * 8, MakePte(pa_512g_base, kPteV | kPteR | kPteA));
  const auto tr_512g = mmu.Translate(cpu, csrs, va_512g, prism::AccessType::LOAD);
  ASSERT_TRUE(tr_512g.ok);
  EXPECT_EQ(tr_512g.paddr, pa_512g_base | (va_512g & ((uint64_t{1} << 39) - 1ULL)));

  // Misaligned 512 GiB superpage (`ppn[2:0] != 0`) must page-fault.
  WriteU64Dram(bus, l3_pt + 2ULL * 8, MakePte(pa_512g_base + 0x1000ULL, kPteV | kPteR | kPteA));
  const auto tr_512g_bad =
      mmu.Translate(cpu, csrs, 0x0000'0100'0000'0000ULL, prism::AccessType::LOAD);
  EXPECT_FALSE(tr_512g_bad.ok);
  EXPECT_EQ(tr_512g_bad.fault.code, static_cast<uint64_t>(prism::ExceptionCode::LOAD_PAGE_FAULT));

  // `MPRV == 1` in M-mode with `MPP == S` under Sv48: data loads translate via Sv48,
  // while instruction fetches remain Bare (not polluted by `SoftTlb`'s Sv48 bank).
  const uint64_t bare_code_pa = kDramBase + 0x1C000ULL;
  WriteU64Dram(bus, bare_code_pa, 0x0000'0013'0000'0013ULL);
  cpu.priv = PrivMode::MACHINE;
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu,
                         prism::csr::kMstatusMprv | (static_cast<uint64_t>(PrivMode::SUPERVISOR)
                                                     << prism::csr::kMstatusMppShift),
                         ctx_changed));
  uint64_t mprv_data = 0;
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_sv48, 8, mprv_data));
  EXPECT_EQ(mprv_data, 0xCAFE'BABE'1234'5678ULL);
  const auto mprv_insn = mmu.FetchNoTrap(cpu, csrs, bare_code_pa, 4);
  ASSERT_TRUE(mprv_insn.ok);
  EXPECT_EQ(mprv_insn.value, 0x0000'0013ULL);

  // 2. Sv57 (5-level walk): negative canonical VA (bits [63:57] == 0x7F, bit 56 == 1).
  ASSERT_TRUE(csrs.Write(prism::csr::kMstatus, cpu, 0ULL, ctx_changed));
  cpu.priv = PrivMode::SUPERVISOR;
  const uint64_t va_sv57 = 0xFF00'8001'0020'3040ULL;  // bit 56 == 1, bits [63:57] == 0x7F
  const uint64_t vpn4_57 = (va_sv57 >> 48) & 0x1FFULL;
  WriteU64Dram(bus, l4_pt + vpn4_57 * 8, MakePte(l3_pt, kPteV));
  ASSERT_TRUE(
      csrs.Write(prism::csr::kSatp, cpu, make_satp(prism::csr::kSatpModeSv57, l4_pt), ctx_changed));

  loaded = 0;
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_sv57, 8, loaded));
  EXPECT_EQ(loaded, 0xCAFE'BABE'1234'5678ULL);

  // Non-canonical Sv57 VA (bit 56 == 1, bit 57 == 0) must page-fault.
  const auto bad_sv57 = mmu.Translate(cpu, csrs, 0x0100'8001'0020'3040ULL, prism::AccessType::LOAD);
  EXPECT_FALSE(bad_sv57.ok);
  EXPECT_EQ(bad_sv57.fault.code, static_cast<uint64_t>(prism::ExceptionCode::LOAD_PAGE_FAULT));

  // Sv57 256 TiB superpage (level 4 leaf, `level = 4`, `low_ppn_bits = 36`, offset bits `[47:0]`).
  const uint64_t va_256t = (uint64_t{3} << 48) | 0x0000'1234'5678'9ABCULL;
  const uint64_t pa_256t_base = uint64_t{1} << 48;  // 256 TiB aligned (`ppn[3:0] == 0`)
  WriteU64Dram(bus, l4_pt + 3ULL * 8, MakePte(pa_256t_base, kPteV | kPteR | kPteA));
  const auto tr_256t = mmu.Translate(cpu, csrs, va_256t, prism::AccessType::LOAD);
  ASSERT_TRUE(tr_256t.ok);
  EXPECT_EQ(tr_256t.paddr, pa_256t_base | (va_256t & ((uint64_t{1} << 48) - 1ULL)));

  // Misaligned 256 TiB superpage (`ppn[3:0] != 0`) must page-fault.
  WriteU64Dram(bus, l4_pt + 4ULL * 8, MakePte(pa_256t_base + (uint64_t{1} << 39), kPteV | kPteR));
  const auto tr_256t_bad = mmu.Translate(cpu, csrs, uint64_t{4} << 48, prism::AccessType::LOAD);
  EXPECT_FALSE(tr_256t_bad.ok);
  EXPECT_EQ(tr_256t_bad.fault.code, static_cast<uint64_t>(prism::ExceptionCode::LOAD_PAGE_FAULT));

  // Switching `satp.MODE` from Sv57 -> Sv39 invalidates SoftTLB so `va_sv57` faults
  // under Sv39 canonical rules rather than hitting a stale Sv57 SoftTLB entry.
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));
  uint64_t stale_out = 0;
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_sv57, 8, stale_out));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(prism::ExceptionCode::LOAD_PAGE_FAULT));
}

TEST(MmuTlbTest, CboZeroAndCheckCboMPermissionsSmcAndMmioFaults) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  std::vector<uint64_t> smc_pages;
  Mmu mmu(bus, tlb, [&](uint64_t page) { smc_pages.push_back(page); });
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};
  cpu.priv = PrivMode::SUPERVISOR;
  bool ctx_changed = false;

  MockMmioDevice mmio;
  const uint64_t mmio_base = 0x1000'0000ULL;
  ASSERT_TRUE(bus.RegisterMmio(mmio_base, 0x1000ULL, &mmio).IsOk());

  // Set up Sv39 pages: RW DRAM, RO DRAM, X-only DRAM, and RW MMIO.
  const uint64_t l2_pt = kDramBase + 0x4000ULL;
  const uint64_t l1_pt = kDramBase + 0x5000ULL;
  const uint64_t l0_pt = kDramBase + 0x6000ULL;
  const uint64_t rw_pa = kDramBase + 0x8000ULL;
  const uint64_t ro_pa = kDramBase + 0x9000ULL;
  const uint64_t xo_pa = kDramBase + 0xA000ULL;

  const uint64_t va_rw = 0x0000'0000'2000'0000ULL;
  const uint64_t va_ro = 0x0000'0000'2000'1000ULL;
  const uint64_t va_xo = 0x0000'0000'2000'2000ULL;
  const uint64_t va_mmio = 0x0000'0000'2000'3000ULL;

  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_rw, rw_pa, kPteV | kPteR | kPteW | kPteA | kPteD);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_ro, ro_pa, kPteV | kPteR | kPteA);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_xo, xo_pa, kPteV | kPteX | kPteA);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_mmio, mmio_base, kPteV | kPteR | kPteW | kPteA | kPteD);
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));

  // Fill `[rw_pa + 0x00 .. rw_pa + 0xC0)` with sentinel 0xA5, then `cbo.zero`
  // with an unaligned offset (`+0x5B`, inside `[0x40, 0x80)`).
  uint8_t* rw_host = bus.DramHostPtr(rw_pa, 0x100U);
  ASSERT_NE(rw_host, nullptr);
  std::memset(rw_host, 0xA5, 0x100U);

  uint64_t zeroed_pa = 0;
  ASSERT_TRUE(mmu.CboZero(cpu, csrs, va_rw + 0x5BULL, &zeroed_pa));
  EXPECT_EQ(zeroed_pa, rw_pa + 0x40ULL);
  for (size_t i = 0; i < 0xC0U; ++i) {
    const uint8_t expected = (i >= 0x40U && i < 0x80U) ? 0x00U : 0xA5U;
    EXPECT_EQ(rw_host[i], expected) << "byte offset 0x" << std::hex << i;
  }

  // Second `cbo.zero` on the same page hits the warm SoftTLB `write_tag` fast path.
  ASSERT_TRUE(mmu.CboZero(cpu, csrs, va_rw + 0x83ULL, &zeroed_pa));
  EXPECT_EQ(zeroed_pa, rw_pa + 0x80ULL);
  EXPECT_EQ(rw_host[0x80], 0x00U);
  EXPECT_EQ(rw_host[0xBF], 0x00U);
  EXPECT_EQ(rw_host[0xC0], 0xA5U);

  // Code page SMC: `CboZero` fires `on_code_page_write` and leaves `write_tag` invalid.
  bus.MarkCodePage(rw_pa);
  tlb.ClearWriteTagAtomic(va_rw);
  smc_pages.clear();
  ASSERT_TRUE(mmu.CboZero(cpu, csrs, va_rw + 0x08ULL, &zeroed_pa));
  ASSERT_EQ(smc_pages.size(), 1U);
  EXPECT_EQ(smc_pages[0], rw_pa);
  EXPECT_EQ(tlb.EntryFor(va_rw).write_tag, prism::kInvalidTlbTag);

  // `CboZero` on RO page raises `STORE_AMO_PAGE_FAULT` with exact `tval == rs1`.
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.CboZero(cpu, csrs, va_ro + 0x17ULL));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.code,
            static_cast<uint64_t>(prism::ExceptionCode::STORE_AMO_PAGE_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, va_ro + 0x17ULL);

  // `CboZero` on MMIO raises `STORE_AMO_ACCESS_FAULT` with exact `tval == rs1`.
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.CboZero(cpu, csrs, va_mmio + 0x0CULL));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.code,
            static_cast<uint64_t>(prism::ExceptionCode::STORE_AMO_ACCESS_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, va_mmio + 0x0CULL);

  // `CheckCboM`: RO page passes when `require_write == false` (`clean`/`flush`/`CBIE=01`),
  // but fails with `STORE_AMO_PAGE_FAULT` when `require_write == true` (`CBIE=11`).
  cpu.trap_pending = false;
  EXPECT_TRUE(mmu.CheckCboM(cpu, csrs, va_ro + 0x13ULL, /*require_write=*/false));
  EXPECT_FALSE(mmu.CheckCboM(cpu, csrs, va_ro + 0x13ULL, /*require_write=*/true));
  EXPECT_EQ(cpu.pending_trap.code,
            static_cast<uint64_t>(prism::ExceptionCode::STORE_AMO_PAGE_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, va_ro + 0x13ULL);

  // Execute-only page fails when `MXR == 0` and passes when `MXR == 1` (`require_write == false`).
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.CheckCboM(cpu, csrs, va_xo + 0x04ULL, /*require_write=*/false));
  EXPECT_EQ(cpu.pending_trap.code,
            static_cast<uint64_t>(prism::ExceptionCode::STORE_AMO_PAGE_FAULT));
  ASSERT_TRUE(csrs.Write(prism::csr::kSstatus, cpu, prism::csr::kSstatusMxr, ctx_changed));
  EXPECT_TRUE(mmu.CheckCboM(cpu, csrs, va_xo + 0x04ULL, /*require_write=*/false));

  // Mapped MMIO passes `CheckCboM`, while unmapped Bare PA raises `STORE_AMO_ACCESS_FAULT`.
  EXPECT_TRUE(mmu.CheckCboM(cpu, csrs, va_mmio + 0x04ULL, /*require_write=*/true));
  cpu.priv = PrivMode::MACHINE;
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.CheckCboM(cpu, csrs, 0x5000'0024ULL, /*require_write=*/false));
  EXPECT_EQ(cpu.pending_trap.code,
            static_cast<uint64_t>(prism::ExceptionCode::STORE_AMO_ACCESS_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, 0x5000'0024ULL);
}

TEST(MmuTlbTest, PmpEnforcementAndSubPageSoftTlbGating) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  Mmu mmu(bus, tlb);

  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt").Value();
  CsrBank csrs(isa);
  CpuState cpu{};
  cpu.tlb_ptr = tlb.Data();

  constexpr uint16_t kPmpaddr1 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 1U);
  constexpr uint16_t kPmpaddr2 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 2U);
  constexpr uint16_t kPmpaddr3 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 3U);

  const uint64_t page0_pa = kDramBase + 0x0000ULL;  // Denied to S-mode once PMP configured.
  const uint64_t page1_pa = kDramBase + 0x1000ULL;  // Full 4 KiB NAPOT R|W for S-mode.
  const uint64_t page2_pa = kDramBase + 0x2000ULL;  // Sub-page NA4 R|W at `+0x100..+0x103`.
  const uint64_t page3_pa = kDramBase + 0x3000ULL;  // Read-only 4 KiB NAPOT for S-mode.
  const uint64_t l2_pt = kDramBase + 0x4000ULL;
  const uint64_t l1_pt = kDramBase + 0x5000ULL;
  const uint64_t l0_pt = kDramBase + 0x6000ULL;

  WriteU64Dram(bus, page0_pa, 0x1111'2222'3333'4444ULL);
  WriteU64Dram(bus, page1_pa + 0xFF8ULL, 0xAAAA'BBBB'CCCC'DDDDULL);
  WriteU64Dram(bus, page2_pa + 0x100ULL, 0xDEAD'BEEF'CAFE'BABEULL);

  // 1. M-mode populates `TlbBank::MACHINE` for `page0_pa`, then configures PMP
  //    that does NOT permit `page0_pa` in S-mode (`satp == Bare`). S-mode MUST
  //    use `TlbBank::SUPERVISOR` (not `MACHINE`) and fault on `page0_pa`.
  cpu.priv = PrivMode::MACHINE;
  uint64_t val = 0;
  ASSERT_TRUE(mmu.Load(cpu, csrs, page0_pa, 8, val));
  EXPECT_EQ(val, 0x1111'2222'3333'4444ULL);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::MACHINE, page0_pa).read_tag, page0_pa);

  // PMP layout:
  //   Entry 0: 4 KiB NAPOT `page1_pa`, R|W
  //   Entry 1: NA4 `page2_pa + 0x100`, R|W (sub-page split!)
  //   Entry 2: 4 KiB NAPOT `page3_pa`, R only
  //   Entry 3: 16 KiB NAPOT `l2_pt .. l0_pt + 0xFFF` (`0x8000'4000..0x8000'7FFF`), R|W (page
  //   tables)
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpaddr0, cpu, (page1_pa >> 2) | 0x1FFULL).ok);
  ASSERT_TRUE(csrs.WriteWithChanges(kPmpaddr1, cpu, (page2_pa + 0x100ULL) >> 2).ok);
  ASSERT_TRUE(csrs.WriteWithChanges(kPmpaddr2, cpu, (page3_pa >> 2) | 0x1FFULL).ok);
  ASSERT_TRUE(csrs.WriteWithChanges(kPmpaddr3, cpu, (l2_pt >> 2) | 0x7FFULL).ok);
  const uint64_t pmpcfg0 =
      (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpW)
       << 0) |
      (static_cast<uint64_t>(prism::csr::kPmpModeNa4 | prism::csr::kPmpR | prism::csr::kPmpW)
       << 8) |
      (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR) << 16) |
      (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpW)
       << 24);
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpcfg0, cpu, pmpcfg0).ok);

  // Drop to S-mode Bare WITHOUT flushing `TlbBank::MACHINE` manually: bank
  // isolation alone must prevent S-mode from hitting M-mode's cached `page0_pa`.
  cpu.priv = PrivMode::SUPERVISOR;
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, csrs, page0_pa, 8, val));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_ACCESS_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, page0_pa);

  // 2. Full 4 KiB NAPOT (`page1_pa`) succeeds and DOES install into SoftTLB.
  cpu.trap_pending = false;
  ASSERT_TRUE(mmu.Load(cpu, csrs, page1_pa + 0xFF8ULL, 8, val));
  EXPECT_EQ(val, 0xAAAA'BBBB'CCCC'DDDDULL);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, page1_pa).read_tag, page1_pa);

  // 3. Sub-page NA4 (`page2_pa + 0x100..0x103`) succeeds via slow path WITHOUT
  //    installing into SoftTLB; adjacent byte `+0x104` and straddling `+0x102` fault.
  ASSERT_TRUE(mmu.Load(cpu, csrs, page2_pa + 0x100ULL, 4, val));
  EXPECT_EQ(val, 0xCAFE'BABEULL);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, page2_pa).read_tag, prism::kInvalidTlbTag);

  ASSERT_TRUE(mmu.Store(cpu, csrs, page2_pa + 0x100ULL, 4, 0x1234'5678ULL));
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, page2_pa).write_tag, prism::kInvalidTlbTag);
  ASSERT_TRUE(mmu.Load(cpu, csrs, page2_pa + 0x100ULL, 4, val));
  EXPECT_EQ(val, 0x1234'5678ULL);

  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, csrs, page2_pa + 0x104ULL, 4, val));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_ACCESS_FAULT));

  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Store(cpu, csrs, page2_pa + 0x102ULL, 4, 0x9999'9999ULL));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT));
  EXPECT_EQ(ReadU64Dram(bus, page2_pa + 0x100ULL) & 0xFFFF'FFFFULL, 0x1234'5678ULL);

  // 4. Cross-page store atomicity: `[page1_pa + 0xFFC .. page2_pa + 0x003]`
  //    passes page 1 (`R|W`) but fails page 2 (`+0x000` denied by PMP) -> page 1 untouched.
  WriteU64Dram(bus, page1_pa + 0xFF8ULL, 0x1122'3344'5566'7788ULL);
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Store(cpu, csrs, page1_pa + 0xFFCULL, 8, 0xDEAD'DEAD'DEAD'DEADULL));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, page2_pa);
  EXPECT_EQ(ReadU64Dram(bus, page1_pa + 0xFF8ULL), 0x1122'3344'5566'7788ULL);

  // 5. `CboZero` & `CheckCboM` PMP checks on read-only `page3_pa` (`R` only, no `W`):
  //    - `CboZero` fails with `STORE_AMO_ACCESS_FAULT` and exact `tval == rs1`.
  //    - `CheckCboM(require_write=false)` passes (`R` suffices for clean/flush).
  //    - `CheckCboM(require_write=true)` fails (`W` required for true inval).
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.CboZero(cpu, csrs, page3_pa + 0x17ULL));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, page3_pa + 0x17ULL);
  EXPECT_TRUE(mmu.CheckCboM(cpu, csrs, page3_pa + 0x17ULL, /*require_write=*/false));
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.CheckCboM(cpu, csrs, page3_pa + 0x17ULL, /*require_write=*/true));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, page3_pa + 0x17ULL);

  // 6. Sv39 paged PMP checks:
  //    Map `va_denied = 0x1000` -> `page0_pa` (PTE has `V|R|W` with `A=0, D=0`).
  //    Because final PMP denies `page0_pa`, `Store` MUST raise `STORE_AMO_ACCESS_FAULT`
  //    and MUST NOT mutate the PTE's `A`/`D` bits!
  const uint64_t va_denied = 0x1000ULL;
  const uint64_t va_ok = 0x2000ULL;
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_denied, page0_pa, kPteV | kPteR | kPteW);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_ok, page1_pa, kPteV | kPteR | kPteW);

  bool ctx_changed = false;
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));
  mmu.FlushAllTlb();

  const uint64_t pte_denied_addr = l0_pt + (((va_denied >> 12) & 0x1FFULL) * 8ULL);
  const uint64_t pte_before = ReadU64Dram(bus, pte_denied_addr);
  EXPECT_EQ(pte_before & (kPteA | kPteD), 0ULL);

  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Store(cpu, csrs, va_denied, 8, 0x5555ULL));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT));
  EXPECT_EQ(ReadU64Dram(bus, pte_denied_addr), pte_before);

  // 7. Implicit PTE hardware `A`/`D` writeback PMP failure:
  //    Downgrade Entry 3 (`l2_pt..l0_pt`) from `R|W` to `R` only -> PTE read
  //    succeeds, final `page1_pa` PMP succeeds, but `CommitAdUpdate` write to
  //    `l0_pt` fails PMP with `STORE_AMO_ACCESS_FAULT` (not Page Fault!).
  cpu.priv = PrivMode::MACHINE;
  const uint64_t pmpcfg0_pt_ro =
      (pmpcfg0 & ~(0xFFULL << 24)) |
      (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR) << 24);
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpcfg0, cpu, pmpcfg0_pt_ro).ok);
  mmu.FlushAllTlb();

  cpu.priv = PrivMode::SUPERVISOR;
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Store(cpu, csrs, va_ok, 8, 0x7777ULL));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT));

  // Revoke even `R` on Entry 3 (`l2_pt..l0_pt`) -> implicit PTE read fails PMP
  // with `LOAD_ACCESS_FAULT` (not `LOAD_PAGE_FAULT`!).
  cpu.priv = PrivMode::MACHINE;
  const uint64_t pmpcfg0_pt_none =
      (pmpcfg0 & ~(0xFFULL << 24)) | (static_cast<uint64_t>(prism::csr::kPmpModeNapot) << 24);
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpcfg0, cpu, pmpcfg0_pt_none).ok);
  mmu.FlushAllTlb();

  cpu.priv = PrivMode::SUPERVISOR;
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_ok, 8, val));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_ACCESS_FAULT));

  // 8. Debugger access (`TranslateDebug`/`DebugRead`/`DebugWrite`) bypasses PMP cleanly.
  const auto dbg_pa = mmu.TranslateDebug(cpu, csrs, va_denied);
  ASSERT_TRUE(dbg_pa.has_value());
  EXPECT_EQ(*dbg_pa, page0_pa);
  uint64_t dbg_val = 0;
  ASSERT_TRUE(mmu.DebugRead(cpu, csrs, va_denied, 8, reinterpret_cast<uint8_t*>(&dbg_val)));
  EXPECT_EQ(dbg_val, 0x1111'2222'3333'4444ULL);
  const uint64_t dbg_new = 0xFEED'FACE'CAFE'F00DULL;
  ASSERT_TRUE(mmu.DebugWrite(cpu, csrs, va_denied, 8, reinterpret_cast<const uint8_t*>(&dbg_new)));
  EXPECT_EQ(ReadU64Dram(bus, page0_pa), dbg_new);
}

TEST(MmuTlbTest, SvpbmtAndSvnapotTranslationValidationAndSfence) {
  constexpr size_t kLargeDramSize = 256ULL * 1024ULL;
  AddressSpace bus(kDramBase, kLargeDramSize);
  SoftTlb tlb;
  Mmu mmu(bus, tlb);

  const IsaConfig full_isa =
      IsaConfig::Parse("rv64gc_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt").Value();
  CsrBank csrs(full_isa);
  CpuState cpu{};
  cpu.tlb_ptr = tlb.Data();

  constexpr uint64_t kPtePbmtNc = uint64_t{1} << 61;
  constexpr uint64_t kPtePbmtIo = uint64_t{2} << 61;
  constexpr uint64_t kPtePbmtReserved = uint64_t{3} << 61;
  constexpr uint64_t kPteNapot = uint64_t{1} << 63;

  // Page tables at `+0x0000..+0x2FFF`, regular 4 KiB pages at `+0x4000..+0x7FFF`,
  // and a 64 KiB-aligned NAPOT block at `kDramBase + 0x10000 .. +0x1FFFF`.
  const uint64_t l2_pt = kDramBase + 0x0000ULL;
  const uint64_t l1_pt = kDramBase + 0x1000ULL;
  const uint64_t l0_pt = kDramBase + 0x2000ULL;
  const uint64_t data_pa = kDramBase + 0x4000ULL;
  const uint64_t other_pa = kDramBase + 0x5000ULL;
  const uint64_t napot_pa_base = kDramBase + 0x10000ULL;  // 64 KiB aligned (`PPN[3:0] == 0`).

  WriteU64Dram(bus, data_pa, 0xAAAA'1111'2222'3333ULL);
  WriteU64Dram(bus, other_pa, 0xBBBB'4444'5555'6666ULL);
  for (uint64_t pg = 0; pg < 16ULL; ++pg) {
    WriteU64Dram(bus, napot_pa_base + (pg * 0x1000ULL) + 0x10ULL, 0x1000'0000ULL + pg);
  }

  const uint64_t va_nc = 0x0000'1000ULL;
  const uint64_t va_io = 0x0000'2000ULL;
  const uint64_t va_pbmt3 = 0x0000'3000ULL;
  const uint64_t va_other = 0x0000'4000ULL;
  const uint64_t va_napot_base = 0x0001'0000ULL;  // 64 KiB aligned VA (`0x10000..0x1FFFF`).
  const uint64_t va_napot_bad_ppn = 0x0002'0000ULL;

  const uint64_t rw_ad = kPteV | kPteR | kPteW | kPteA | kPteD;
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_nc, data_pa, rw_ad | kPtePbmtNc);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_io, data_pa, rw_ad | kPtePbmtIo);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_pbmt3, data_pa, rw_ad | kPtePbmtReserved);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_other, other_pa, rw_ad);

  // Install 16 contiguous `Svnapot` 64 KiB leaf PTEs (`N=1`, `PPN[3:0] == 0b1000`).
  const uint64_t napot_pte = (((napot_pa_base >> 12) | 0x8ULL) << 10) | rw_ad | kPteNapot;
  for (uint64_t pg = 0; pg < 16ULL; ++pg) {
    const uint64_t va = va_napot_base + (pg * 0x1000ULL);
    const uint64_t vpn0 = (va >> 12) & 0x1FFULL;
    WriteU64Dram(bus, l0_pt + (vpn0 * 8ULL), napot_pte);
  }

  // Invalid `Svnapot`: `N=1` with `PPN[3:0] == 0b0000` (must be `0b1000`).
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_napot_bad_ppn, napot_pa_base, rw_ad | kPteNapot);

  cpu.priv = PrivMode::SUPERVISOR;
  bool ctx_changed = false;
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));

  // 1. `Svpbmt` gated by `menvcfg.PBMTE == 0`: `PBMT=NC` and `PBMT=IO` fault.
  uint64_t val = 0;
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_nc, 8, val));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.CheckCboM(cpu, csrs, va_nc, /*require_write=*/false));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_PAGE_FAULT));

  // Enable `menvcfg.PBMTE = 1`: `PBMT=NC` and `PBMT=IO` succeed; `PBMT=3` still faults!
  cpu.priv = PrivMode::MACHINE;
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kMenvcfg, cpu, prism::csr::kMenvcfgPbmte).ok);
  mmu.FlushSv39Tlb();
  cpu.priv = PrivMode::SUPERVISOR;

  ASSERT_TRUE(mmu.Load(cpu, csrs, va_nc, 8, val));
  EXPECT_EQ(val, 0xAAAA'1111'2222'3333ULL);
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_io, 8, val));
  EXPECT_EQ(val, 0xAAAA'1111'2222'3333ULL);
  EXPECT_TRUE(mmu.CheckCboM(cpu, csrs, va_nc, /*require_write=*/true));

  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_pbmt3, 8, val));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.CheckCboM(cpu, csrs, va_pbmt3, /*require_write=*/false));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_PAGE_FAULT));

  // 2. `Svnapot` 64 KiB contiguous translation: every sub-page `0..15` resolves
  //    to `napot_pa_base + (pg << 12) + offset`, and `CheckCboM` matches.
  for (uint64_t pg = 0; pg < 16ULL; ++pg) {
    const uint64_t va = va_napot_base + (pg * 0x1000ULL) + 0x10ULL;
    ASSERT_TRUE(mmu.Load(cpu, csrs, va, 8, val));
    EXPECT_EQ(val, 0x1000'0000ULL + pg);
  }
  EXPECT_TRUE(mmu.CheckCboM(cpu, csrs, va_napot_base + 0x7040ULL, /*require_write=*/true));

  // Invalid `PPN[3:0] != 0b1000` with `N=1` raises `LOAD_PAGE_FAULT`.
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_napot_bad_ppn, 8, val));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));

  // 3. `FlushTlbVaddr` on any address inside the 64 KiB `Svnapot` block must
  //    invalidate ALL 16 constituent 4 KiB SoftTLB slots while preserving
  //    unrelated page `va_other` outside the 64 KiB block!
  ASSERT_TRUE(mmu.Load(cpu, csrs, va_other, 8, val));
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_other).read_tag, va_other);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_napot_base).read_tag, va_napot_base);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_napot_base + 0xF000ULL).read_tag,
            va_napot_base + 0xF000ULL);

  mmu.FlushTlbVaddr(va_napot_base + 0x5000ULL);
  for (uint64_t pg = 0; pg < 16ULL; ++pg) {
    const uint64_t sub_va = va_napot_base + (pg * 0x1000ULL);
    EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, sub_va).read_tag, prism::kInvalidTlbTag)
        << "sub-page " << pg;
  }
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_other).read_tag, va_other);

  // 4. Non-leaf PTE with `PBMT != 0` or `N == 1`, and level-1 superpage with `N == 1`,
  //    all raise Page Fault.
  const uint64_t l1_vpn1 = (va_other >> 21) & 0x1FFULL;
  const uint64_t orig_l1_pte = ReadU64Dram(bus, l1_pt + (l1_vpn1 * 8ULL));
  WriteU64Dram(bus, l1_pt + (l1_vpn1 * 8ULL), orig_l1_pte | kPtePbmtNc);
  mmu.FlushSv39Tlb();
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_other, 8, val));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));

  WriteU64Dram(bus, l1_pt + (l1_vpn1 * 8ULL), orig_l1_pte | kPteNapot);
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_other, 8, val));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));

  // Level-1 (2 MiB) leaf superpage with `N=1` is illegal even with `PPN[3:0] == 0b1000`.
  const uint64_t bad_super_pte = (((0x8000'0000ULL >> 12) | 0x8ULL) << 10) | rw_ad | kPteNapot;
  WriteU64Dram(bus, l1_pt + (l1_vpn1 * 8ULL), bad_super_pte);
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, csrs, va_other, 8, val));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));

  // Restore L1 PTE and verify `Svnapot` faults when `IsaExt::SVNAPOT` is disabled.
  WriteU64Dram(bus, l1_pt + (l1_vpn1 * 8ULL), orig_l1_pte);
  CsrBank no_napot_csrs(MakePhase1Isa());
  ASSERT_TRUE(no_napot_csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));
  mmu.FlushSv39Tlb();
  cpu.trap_pending = false;
  EXPECT_FALSE(mmu.Load(cpu, no_napot_csrs, va_napot_base, 8, val));
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT));
}

TEST(MmuTlbTest, DramBufferIsPageAlignedAndSharedCodePageBitIsIsolated) {
  AddressSpace bus(kDramBase, kDramSize);
  const uint8_t* base_ptr = bus.DramHostPtr(kDramBase, 1U);
  ASSERT_NE(base_ptr, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(base_ptr) % prism::kPageSize, 0U);

  // Non-page-multiple DRAM size must still be 4 KiB page-aligned and keep
  // exact end-of-DRAM bounds across move construction/assignment.
  constexpr size_t kOddDramSize = prism::kPageSize + 17U;
  AddressSpace odd_bus(kDramBase, kOddDramSize);
  const uint8_t* odd_ptr = odd_bus.DramHostPtr(kDramBase, 1U);
  ASSERT_NE(odd_ptr, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(odd_ptr) % prism::kPageSize, 0U);
  EXPECT_NE(odd_bus.DramHostPtr(kDramBase + kOddDramSize - 1U, 1U), nullptr);
  EXPECT_EQ(odd_bus.DramHostPtr(kDramBase + kOddDramSize, 1U), nullptr);

  AddressSpace moved_bus = std::move(odd_bus);
  EXPECT_EQ(moved_bus.DramHostPtr(kDramBase, 1U), odd_ptr);
  EXPECT_EQ(moved_bus.DramSize(), kOddDramSize);
  EXPECT_EQ(odd_bus.DramSize(), 0U);
  EXPECT_EQ(odd_bus.DramHostPtr(kDramBase, 1U), nullptr);

  // Shared bit 31 is isolated from per-hart code-page helpers (`hart_id < 31`).
  const uint64_t page_a = kDramBase;
  const uint64_t page_b = kDramBase + prism::kPageSize;
  EXPECT_FALSE(bus.MarkCodePage(page_a, 31U));
  EXPECT_EQ(bus.CodePageHartMask(page_a), 0U);
  EXPECT_FALSE(bus.IsCodePage(page_a));

  EXPECT_TRUE(bus.MarkCodePage(page_a, 0U));
  EXPECT_FALSE(bus.MarkSharedCodePage(page_a));
  EXPECT_TRUE(bus.MarkSharedCodePage(page_b));
  EXPECT_EQ(bus.CodePageHartMask(page_a),
            uint32_t{1} | (uint32_t{1} << AddressSpace::kSharedCodePageBit));
  EXPECT_EQ(bus.CodePageHartMask(page_b), uint32_t{1} << AddressSpace::kSharedCodePageBit);

  bus.ClearAllSharedCodePages();
  EXPECT_EQ(bus.CodePageHartMask(page_a), uint32_t{1});
  EXPECT_EQ(bus.CodePageHartMask(page_b), 0U);
  EXPECT_TRUE(bus.IsCodePage(page_a));
  EXPECT_FALSE(bus.IsCodePage(page_b));

  // Unaligned DRAM accesses exercise byte-wise relaxed-atomic fallback cleanly.
  const uint64_t unaligned_pa = kDramBase + 131ULL;
  ASSERT_TRUE(bus.WritePhys(unaligned_pa, 4U, 0xA1B2'C3D4ULL));
  uint64_t unaligned_val = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(unaligned_pa, 4U, unaligned_val));
  EXPECT_EQ(unaligned_val, 0xA1B2'C3D4ULL);

  // Concurrent `WritePhys`/`ReadPhys` paired against `std::atomic_ref<uint64_t>`
  // must remain TSan race-free.
  const uint64_t addr1 = kDramBase + 64ULL;
  const uint64_t addr2 = kDramBase + 72ULL;
  uint8_t* const ptr1 = bus.DramHostPtr(addr1, 8U);
  uint8_t* const ptr2 = bus.DramHostPtr(addr2, 8U);
  ASSERT_NE(ptr1, nullptr);
  ASSERT_NE(ptr2, nullptr);
  ASSERT_EQ(reinterpret_cast<uintptr_t>(ptr1) % 8U, 0U);
  ASSERT_EQ(reinterpret_cast<uintptr_t>(ptr2) % 8U, 0U);

  constexpr uint64_t kIters = 5000ULL;
  std::atomic<bool> start{false};
  std::atomic<bool> io_ok{true};

  std::thread bus_thread([&]() {
    while (!start.load(std::memory_order_acquire)) {
    }
    for (uint64_t i = 0; i < kIters; ++i) {
      uint64_t tmp = 0;
      if (!bus.WritePhys(addr1, 8U, i) || !bus.ReadPhys(addr2, 8U, tmp)) {
        io_ok.store(false, std::memory_order_relaxed);
      }
    }
  });

  std::thread atomic_thread([&]() {
    while (!start.load(std::memory_order_acquire)) {
    }
    std::atomic_ref<uint64_t> ref1(*reinterpret_cast<uint64_t*>(ptr1));
    std::atomic_ref<uint64_t> ref2(*reinterpret_cast<uint64_t*>(ptr2));
    for (uint64_t i = 0; i < kIters; ++i) {
      (void)ref1.load(std::memory_order_relaxed);
      ref2.store(i, std::memory_order_relaxed);
    }
  });

  start.store(true, std::memory_order_release);
  bus_thread.join();
  atomic_thread.join();

  EXPECT_TRUE(io_ok.load());
  uint64_t final1 = 0;
  uint64_t final2 = 0;
  ASSERT_TRUE(bus.ReadPhys(addr1, 8U, final1));
  ASSERT_TRUE(bus.ReadPhys(addr2, 8U, final2));
  EXPECT_EQ(final1, kIters - 1ULL);
  EXPECT_EQ(final2, kIters - 1ULL);
}

TEST(MmuTlbTest, CrossPageStorePrechecksSecondPtePmpAndDeduplicatesSuperpageSmc) {
  // Part (a): Cross-page store where page 2's PTE is PMP read-only must fault
  // with `STORE_AMO_ACCESS_FAULT` and `tval == vaddr2` without mutating page 1's
  // PTE `A|D` bits.
  {
    AddressSpace bus(kDramBase, kDramSize);
    SoftTlb tlb;
    Mmu mmu(bus, tlb, {});
    CsrBank csrs(MakePhase1Isa());
    CpuState cpu{};
    cpu.priv = PrivMode::MACHINE;
    bool ctx_changed = false;

    const uint64_t l2_pt = kDramBase + 0x1000ULL;
    const uint64_t l1_pt = kDramBase + 0x2000ULL;
    const uint64_t l0_pt_1 = kDramBase + 0x3000ULL;
    const uint64_t l0_pt_2 = kDramBase + 0x4000ULL;
    const uint64_t data_p1 = kDramBase + 0x5000ULL;
    const uint64_t data_p2 = kDramBase + 0x6000ULL;

    const uint64_t va1 = 0x001F'F000ULL;  // vpn2=0, vpn1=0, vpn0=511
    const uint64_t va2 = 0x0020'0000ULL;  // vpn2=0, vpn1=1, vpn0=0
    MapSv394k(bus, l2_pt, l1_pt, l0_pt_1, va1, data_p1, kPteV | kPteR | kPteW);
    MapSv394k(bus, l2_pt, l1_pt, l0_pt_2, va2, data_p2, kPteV | kPteR | kPteW);
    WriteU64Dram(bus, data_p1 + 0xFF8ULL, 0xDEAD'BEEF'CAFE'BABEULL);
    WriteU64Dram(bus, data_p2, 0x0102'0304'0506'0708ULL);

    ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));

    // PMP Entry 0: 4 KiB NAPOT `l0_pt_2` read-only (`R`).
    // PMP Entry 1: 128 KiB NAPOT covering `[kDramBase, kDramBase + 128 KiB)` (`R|W|X`).
    constexpr uint16_t kPmpaddr1 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 1U);
    ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpaddr0, cpu, (l0_pt_2 >> 2) | 0x1FFULL).ok);
    ASSERT_TRUE(csrs.WriteWithChanges(kPmpaddr1, cpu, (kDramBase >> 2) | 0x3FFFULL).ok);
    const uint64_t pmpcfg0 =
        (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR) << 0) |
        (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpW |
                               prism::csr::kPmpX)
         << 8);
    ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpcfg0, cpu, pmpcfg0).ok);

    cpu.priv = PrivMode::SUPERVISOR;
    cpu.trap_pending = false;
    EXPECT_FALSE(mmu.Store(cpu, csrs, va1 + 0xFFCULL, 8U, 0x1122'3344'5566'7788ULL));
    EXPECT_TRUE(cpu.trap_pending);
    EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT));
    EXPECT_EQ(cpu.pending_trap.tval, va2);

    const uint64_t pte1_addr = l0_pt_1 + (((va1 >> 12) & 0x1FFULL) * 8ULL);
    EXPECT_EQ(ReadU64Dram(bus, pte1_addr) & (kPteA | kPteD), 0ULL);
    EXPECT_EQ(ReadU64Dram(bus, data_p1 + 0xFF8ULL), 0xDEAD'BEEF'CAFE'BABEULL);
    EXPECT_EQ(ReadU64Dram(bus, data_p2), 0x0102'0304'0506'0708ULL);
  }

  // Part (b): Cross-4KiB store inside a single 2 MiB superpage whose PTE sits on
  // a marked code page must trigger `on_code_page_write_` exactly once.
  {
    AddressSpace bus(kDramBase, kDramSize);
    SoftTlb tlb;
    std::vector<uint64_t> smc_pages;
    Mmu mmu(bus, tlb, [&](uint64_t page) { smc_pages.push_back(page); }, /*smp_mode=*/true);
    CsrBank csrs(MakePhase1Isa());
    CpuState cpu{};
    cpu.priv = PrivMode::SUPERVISOR;
    bool ctx_changed = false;

    const uint64_t l2_pt = kDramBase + 0x1000ULL;
    const uint64_t l1_pt = kDramBase + 0x2000ULL;
    const uint64_t va_mega = 1ULL << 30;  // vpn2 = 1, vpn1 = 0
    WriteU64Dram(bus, l2_pt + 1ULL * 8ULL, MakePte(l1_pt, kPteV));
    WriteU64Dram(bus, l1_pt + 0ULL * 8ULL, MakePte(kDramBase, kPteV | kPteR | kPteW));
    ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));

    bus.MarkCodePage(l1_pt);
    ASSERT_TRUE(mmu.Store(cpu, csrs, va_mega + 0xFFCULL, 8U, 0xCAFE'BABE'1234'5678ULL));
    ASSERT_EQ(smc_pages.size(), 1U);
    EXPECT_EQ(smc_pages[0], l1_pt);
    EXPECT_EQ(ReadU64Dram(bus, l1_pt) & (kPteA | kPteD), kPteA | kPteD);
    EXPECT_EQ(ReadU64Dram(bus, kDramBase + 0xFFCULL), 0xCAFE'BABE'1234'5678ULL);
  }
}

TEST(MmuTlbTest, StoreTranslatedPhysPropagatesSvnapotFlagForVaddrFlush) {
  constexpr size_t kLargeDramSize = 256ULL * 1024ULL;
  AddressSpace bus(kDramBase, kLargeDramSize);
  SoftTlb tlb;
  Mmu mmu(bus, tlb);

  const IsaConfig isa = IsaConfig::Parse("rv64gc_svnapot").Value();
  CsrBank csrs(isa);
  CpuState cpu{};
  cpu.priv = PrivMode::SUPERVISOR;

  const uint64_t l2_pt = kDramBase + 0x0000ULL;
  const uint64_t l1_pt = kDramBase + 0x1000ULL;
  const uint64_t l0_pt = kDramBase + 0x2000ULL;
  const uint64_t napot_pa_base = kDramBase + 0x10000ULL;
  const uint64_t other_pa = kDramBase + 0x5000ULL;
  const uint64_t va_napot_base = 0x0001'0000ULL;
  const uint64_t va_other = 0x0000'4000ULL;

  constexpr uint64_t kPteNapot = uint64_t{1} << 63;
  const uint64_t rw_ad = kPteV | kPteR | kPteW | kPteA | kPteD;
  const uint64_t napot_pte = (((napot_pa_base >> 12) | 0x8ULL) << 10) | rw_ad | kPteNapot;
  for (uint64_t pg = 0; pg < 16ULL; ++pg) {
    const uint64_t va = va_napot_base + (pg * prism::kPageSize);
    MapSv394k(bus, l2_pt, l1_pt, l0_pt, va, napot_pa_base, rw_ad);
    const uint64_t vpn0 = (va >> 12) & 0x1FFULL;
    WriteU64Dram(bus, l0_pt + (vpn0 * 8ULL), napot_pte);
  }
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_other, other_pa, rw_ad);

  bool ctx_changed = false;
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));

  const uint64_t target_va = va_napot_base + 0x1000ULL;
  const prism::TranslateResult tr = mmu.Translate(cpu, csrs, target_va, AccessType::STORE, 4U);
  ASSERT_TRUE(tr.ok);
  EXPECT_EQ(tr.paddr, napot_pa_base + 0x1000ULL);
  EXPECT_TRUE(tr.is_napot);

  ASSERT_TRUE(
      mmu.StoreTranslatedPhys(cpu, csrs, target_va, tr.paddr, 4U, 0xABCD'1234ULL, tr.is_napot));
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, target_va).write_tag, target_va);

  // Install a second 4 KiB slot in the same 64 KiB `Svnapot` region (plus an
  // unrelated slot outside the region) directly in `SoftTlb` so only
  // `StoreTranslatedPhys` could have flagged `Svnapot` tracking on `Mmu`.
  const uint64_t second_va = va_napot_base + 0x2000ULL;
  tlb.InstallWrite(second_va, bus.DramHostPtr(napot_pa_base + 0x2000ULL, prism::kPageSize));
  tlb.InstallRead(va_other, bus.DramHostPtr(other_pa, prism::kPageSize));
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, second_va).write_tag, second_va);

  mmu.FlushTlbVaddr(va_napot_base + 0x9000ULL);
  for (uint64_t pg = 0; pg < 16ULL; ++pg) {
    const uint64_t sub_va = va_napot_base + (pg * prism::kPageSize);
    EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, sub_va).read_tag, prism::kInvalidTlbTag)
        << "sub-page " << pg;
    EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, sub_va).write_tag, prism::kInvalidTlbTag)
        << "sub-page " << pg;
    EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, sub_va).exec_tag, prism::kInvalidTlbTag)
        << "sub-page " << pg;
  }
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_other).read_tag, va_other);
}

TEST(MmuTlbTest, PageTableWalkerCheckCboMPoliciesAndPmpPermissions) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  const std::function<void(uint64_t)> no_smc_cb;
  prism::PageTableWalker walker(bus, no_smc_cb);

  const IsaConfig isa = IsaConfig::Parse("rv64gc_zicboz_zicbom").Value();
  CsrBank csrs(isa);
  CpuState cpu{};

  const uint64_t l2_pt = kDramBase + 0x1000ULL;
  const uint64_t l1_pt = kDramBase + 0x2000ULL;
  const uint64_t l0_pt = kDramBase + 0x3000ULL;
  const uint64_t ro_pa = kDramBase + 0x4000ULL;
  const uint64_t rw_pa = kDramBase + 0x5000ULL;
  const uint64_t xo_pa = kDramBase + 0x6000ULL;
  const uint64_t ro_pmp_pa = kDramBase + 0x7000ULL;
  const uint64_t xo_pmp_pa = kDramBase + 0x8000ULL;
  const uint64_t unmapped_pa = 0x5000'0000ULL;

  const uint64_t va_ro = 0x1000ULL;
  const uint64_t va_rw = 0x2000ULL;
  const uint64_t va_xo = 0x3000ULL;
  const uint64_t va_unmapped = 0x4000ULL;

  // Map pages with `A=0, D=0` to verify `CheckCboM` never mutates PTE `A`/`D`.
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_ro, ro_pa, kPteV | kPteR);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_rw, rw_pa, kPteV | kPteR | kPteW);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_xo, xo_pa, kPteV | kPteX);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_unmapped, unmapped_pa, kPteV | kPteR | kPteW);

  const uint64_t pte_ro_addr = l0_pt + (((va_ro >> 12) & 0x1FFULL) * 8ULL);
  const uint64_t pte_rw_addr = l0_pt + (((va_rw >> 12) & 0x1FFULL) * 8ULL);
  const uint64_t pte_ro_before = ReadU64Dram(bus, pte_ro_addr);
  const uint64_t pte_rw_before = ReadU64Dram(bus, pte_rw_addr);

  // Configure PMP in S-mode:
  //   - Entry 0: `ro_pmp_pa` is `R`-only (`kPmpR`).
  //   - Entry 1: `xo_pmp_pa` is `X`-only (`kPmpX`).
  //   - Entry 2: rest of DRAM (`[kDramBase, kDramBase + 128 KiB)`) is `R|W|X`.
  cpu.priv = PrivMode::MACHINE;
  constexpr uint16_t kPmpaddr1 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 1U);
  constexpr uint16_t kPmpaddr2 = static_cast<uint16_t>(prism::csr::kPmpaddr0 + 2U);
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpaddr0, cpu, (ro_pmp_pa >> 2) | 0x1FFULL).ok);
  ASSERT_TRUE(csrs.WriteWithChanges(kPmpaddr1, cpu, (xo_pmp_pa >> 2) | 0x1FFULL).ok);
  ASSERT_TRUE(csrs.WriteWithChanges(kPmpaddr2, cpu, (kDramBase >> 2) | 0x3FFFULL).ok);
  const uint64_t pmpcfg0 =
      (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR) << 0) |
      (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpX) << 8) |
      (static_cast<uint64_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpW |
                             prism::csr::kPmpX)
       << 16);
  ASSERT_TRUE(csrs.WriteWithChanges(prism::csr::kPmpcfg0, cpu, pmpcfg0).ok);

  // 1. S-mode Bare:
  //    - `R`-only PMP region passes `!require_write` and faults `require_write`.
  //    - `X`-only PMP region faults both `!require_write` and `require_write`.
  //    - `R|W|X` PMP region (`rw_pa`) passes both.
  //    - Unmapped PA faults with `STORE_AMO_ACCESS_FAULT` and exact `tval`.
  cpu.priv = PrivMode::SUPERVISOR;
  EXPECT_FALSE(
      walker.CheckCboM(cpu, csrs, ro_pmp_pa + 0x2BULL, /*require_write=*/false).has_value());
  const auto bare_ro_write =
      walker.CheckCboM(cpu, csrs, ro_pmp_pa + 0x2BULL, /*require_write=*/true);
  ASSERT_TRUE(bare_ro_write.has_value());
  EXPECT_EQ(bare_ro_write->code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT));
  EXPECT_EQ(bare_ro_write->tval, ro_pmp_pa + 0x2BULL);

  const auto bare_xo = walker.CheckCboM(cpu, csrs, xo_pmp_pa + 0x11ULL, /*require_write=*/false);
  ASSERT_TRUE(bare_xo.has_value());
  EXPECT_EQ(bare_xo->code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT));
  EXPECT_EQ(bare_xo->tval, xo_pmp_pa + 0x11ULL);

  EXPECT_FALSE(walker.CheckCboM(cpu, csrs, rw_pa + 0x07ULL, /*require_write=*/true).has_value());

  const auto bare_unmapped =
      walker.CheckCboM(cpu, csrs, unmapped_pa + 0x19ULL, /*require_write=*/false);
  ASSERT_TRUE(bare_unmapped.has_value());
  EXPECT_EQ(bare_unmapped->code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT));
  EXPECT_EQ(bare_unmapped->tval, unmapped_pa + 0x19ULL);

  // 2. Sv39 paged mode:
  //    - `R`-only page passes `!require_write`, faults on `require_write` with
  //      `STORE_AMO_PAGE_FAULT` and exact unmasked `tval`.
  //    - `X`-only page fails when `MXR=0`, passes `!require_write` when `MXR=1`,
  //      and still faults on `require_write` when `MXR=1`.
  //    - `R|W` page passes both without setting PTE `A`/`D` bits.
  //    - Mapped VA pointing to unmapped PA raises `STORE_AMO_ACCESS_FAULT`.
  bool ctx_changed = false;
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));

  EXPECT_FALSE(walker.CheckCboM(cpu, csrs, va_ro + 0x17ULL, /*require_write=*/false).has_value());
  const auto ro_write_fault = walker.CheckCboM(cpu, csrs, va_ro + 0x17ULL, /*require_write=*/true);
  ASSERT_TRUE(ro_write_fault.has_value());
  EXPECT_EQ(ro_write_fault->code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_PAGE_FAULT));
  EXPECT_EQ(ro_write_fault->tval, va_ro + 0x17ULL);

  const auto xo_fault = walker.CheckCboM(cpu, csrs, va_xo + 0x05ULL, /*require_write=*/false);
  ASSERT_TRUE(xo_fault.has_value());
  EXPECT_EQ(xo_fault->code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_PAGE_FAULT));
  EXPECT_EQ(xo_fault->tval, va_xo + 0x05ULL);

  ASSERT_TRUE(csrs.Write(prism::csr::kSstatus, cpu, prism::csr::kSstatusMxr, ctx_changed));
  EXPECT_FALSE(walker.CheckCboM(cpu, csrs, va_xo + 0x05ULL, /*require_write=*/false).has_value());
  const auto xo_write_fault = walker.CheckCboM(cpu, csrs, va_xo + 0x05ULL, /*require_write=*/true);
  ASSERT_TRUE(xo_write_fault.has_value());
  EXPECT_EQ(xo_write_fault->code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_PAGE_FAULT));

  EXPECT_FALSE(walker.CheckCboM(cpu, csrs, va_rw + 0x3FULL, /*require_write=*/true).has_value());

  const auto paged_unmapped =
      walker.CheckCboM(cpu, csrs, va_unmapped + 0x0CULL, /*require_write=*/false);
  ASSERT_TRUE(paged_unmapped.has_value());
  EXPECT_EQ(paged_unmapped->code, static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT));
  EXPECT_EQ(paged_unmapped->tval, va_unmapped + 0x0CULL);

  // Verify zero side effects on PTE `A`/`D` bits, `CpuState`, and `SoftTlb`.
  EXPECT_EQ(ReadU64Dram(bus, pte_ro_addr), pte_ro_before);
  EXPECT_EQ(ReadU64Dram(bus, pte_rw_addr), pte_rw_before);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_rw).read_tag, prism::kInvalidTlbTag);
}

TEST(MmuTlbTest, GuestMemoryInspectorIsSideEffectFreeAndNotifiesCodePageWrites) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  std::vector<uint64_t> smc_pages;
  Mmu mmu(bus, tlb, [&](uint64_t page) { smc_pages.push_back(page); });

  const prism::GuestMemoryInspector& inspector = mmu.Inspector();
  CsrBank csrs(MakePhase1Isa());
  CpuState cpu{};

  const uint64_t l2_pt = kDramBase + 0x1000ULL;
  const uint64_t l1_pt = kDramBase + 0x2000ULL;
  const uint64_t l0_pt = kDramBase + 0x3000ULL;
  const uint64_t code_pa = kDramBase + 0x4000ULL;
  const uint64_t data_pa = kDramBase + 0x5000ULL;

  const uint64_t va_code = 0x1000ULL;
  const uint64_t va_data = 0x2000ULL;

  // Map `va_code` as `U=1, X=1` (`R=0, W=0, A=0, D=0`) and `va_data` as `R=1` (`W=0, A=0, D=0`).
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_code, code_pa, kPteV | kPteU | kPteX);
  MapSv394k(bus, l2_pt, l1_pt, l0_pt, va_data, data_pa, kPteV | kPteR);
  WriteU64Dram(bus, code_pa + 0xFF8ULL, 0x1122'3344'5566'7788ULL);
  WriteU64Dram(bus, data_pa, 0x99AA'BBCC'DDEE'FF00ULL);
  bus.MarkCodePage(code_pa);

  const uint64_t pte_code_addr = l0_pt + (((va_code >> 12) & 0x1FFULL) * 8ULL);
  const uint64_t pte_data_addr = l0_pt + (((va_data >> 12) & 0x1FFULL) * 8ULL);
  const uint64_t pte_code_before = ReadU64Dram(bus, pte_code_addr);
  const uint64_t pte_data_before = ReadU64Dram(bus, pte_data_addr);

  cpu.priv = PrivMode::SUPERVISOR;
  bool ctx_changed = false;
  ASSERT_TRUE(csrs.Write(prism::csr::kSatp, cpu, MakeSv39Satp(l2_pt), ctx_changed));

  // 1. `TranslateDebug` resolves `U=1, X=1` page in S-mode (`SUM=0`) without
  //    touching PTE `A`/`D`, `trap_pending`, or `SoftTlb`.
  const auto translated = inspector.TranslateDebug(cpu, csrs, va_code + 0xFFCU);
  ASSERT_TRUE(translated.has_value());
  EXPECT_EQ(*translated, code_pa + 0xFFCU);

  // 2. `DebugRead` spans `va_code + 0xFFE .. va_data + 0x001` cleanly.
  uint8_t read_buf[4] = {};
  ASSERT_TRUE(inspector.DebugRead(cpu, csrs, va_code + 0xFFEULL, sizeof(read_buf), read_buf));
  EXPECT_EQ(read_buf[0], 0x22U);
  EXPECT_EQ(read_buf[1], 0x11U);
  EXPECT_EQ(read_buf[2], 0x00U);
  EXPECT_EQ(read_buf[3], 0xFFU);

  // 3. `DebugWrite` writes across both pages (bypassing `W=0` and `U=1`),
  //    fires `on_code_page_write` for `code_pa` ONLY, and leaves PTE `A`/`D`,
  //    `trap_pending`, and `SoftTlb` untouched.
  const uint8_t patch[4] = {0xAAU, 0xBBU, 0xCCU, 0xDDU};
  ASSERT_TRUE(inspector.DebugWrite(cpu, csrs, va_code + 0xFFEULL, sizeof(patch), patch));

  uint8_t verify_buf[4] = {};
  ASSERT_TRUE(inspector.DebugRead(cpu, csrs, va_code + 0xFFEULL, sizeof(verify_buf), verify_buf));
  EXPECT_EQ(std::memcmp(verify_buf, patch, sizeof(patch)), 0);

  ASSERT_EQ(smc_pages.size(), 1U);
  EXPECT_EQ(smc_pages[0], code_pa);
  EXPECT_EQ(ReadU64Dram(bus, pte_code_addr), pte_code_before);
  EXPECT_EQ(ReadU64Dram(bus, pte_data_addr), pte_data_before);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_code).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_code).write_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_data).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::SUPERVISOR, va_data).write_tag, prism::kInvalidTlbTag);
}

}  // namespace
