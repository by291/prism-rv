// =============================================================================
// machine/execution_engine.cpp — ARM64 JIT & Reference IR Execution Engines
// =============================================================================

#include "machine/execution_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

#include <spdlog/logger.h>

#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "core/tb_spec_flags.hpp"
#include "core/trap.hpp"
#include "debug/disassembler.hpp"
#include "ir/ir_interpreter.hpp"
#include "ir/ir_printer.hpp"
#include "jit/arm64/arm64_backend.hpp"
#include "jit/arm64/trampoline.hpp"
#include "jit/code_cache.hpp"
#include "jit/tb_cache.hpp"
#include "machine/hart_context.hpp"
#include "mmu/address_space.hpp"

namespace prism {

HartContext::~HartContext() = default;

namespace {

constexpr uint32_t kMaxJitHopsPerSlice = 256U;

const IrRuntimeHooks& SharedIrRuntimeHooks() {
  static const IrRuntimeHooks kHooks = []() {
    IrRuntimeHooks h{};
    h.guest_load = [](CpuState& cpu, Addr vaddr, MemWidth width, Addr pc, uint16_t insns,
                      uint64_t& out) -> bool {
      out = HelperLoadSlow(&cpu, vaddr, PackMemArg(width, insns), pc, 0);
      return !cpu.trap_pending;
    };
    h.guest_store = [](CpuState& cpu, Addr vaddr, uint64_t val, MemWidth width, Addr pc,
                       uint16_t insns) -> bool {
      (void)HelperStoreSlow(&cpu, vaddr, val, PackMemArg(width, insns), pc);
      return !cpu.trap_pending;
    };
    return h;
  }();
  return kHooks;
}

// Translates and executes one flat-IR block on `hart`, delivering any pending
// synchronous trap immediately via `DeliverTrapToHart`.
void RunIrInterpBlock(HartContext& hart, const ExecutionOptions& opts,
                      const std::unordered_set<Addr>* breakpoints, uint32_t max_insns_override) {
  const auto* active_bps =
      (breakpoints != nullptr && !breakpoints->empty()) ? breakpoints : nullptr;
  const IrBlock block = hart.translator.TranslateBlock(hart.cpu, hart.csrs, hart.mmu, hart.cpu.pc,
                                                       active_bps, max_insns_override);

  if (opts.dump_ir && opts.logger != nullptr) {
    opts.logger->info("[ir] hart={} pc=0x{:x}\n{}", hart.hart_id, block.start_pc, PrintIr(block));
  }
  if (opts.trace_tb && opts.logger != nullptr) {
    opts.logger->info("[tb] hart={} ir-interp pc=0x{:x} priv={} insns={}", hart.hart_id,
                      block.start_pc, PrivModeName(hart.cpu.priv), block.guest_insn_count);
  }

  hart.cpu.pc_page_base = hart.cpu.pc & ~kPageMask;
  RunIrBlock(block, hart.cpu, SharedIrRuntimeHooks());

  if (hart.cpu.trap_pending) {
    const TrapCause trap = hart.cpu.pending_trap;
    hart.cpu.trap_pending = false;
    hart.cpu.pending_trap = {};
    DeliverTrapToHart(hart, trap, opts.trace_trap, opts.logger.get());
  }
}

// Reference flat-IR interpreter execution engine (`--exec ir-interp`).
class IrInterpExecutionEngine final : public ExecutionEngine {
 public:
  explicit IrInterpExecutionEngine(ExecutionOptions opts) : opts_(std::move(opts)) {}

  Result<SliceOutcome> RunSlice(HartContext& hart, uint64_t /*slice_budget*/,
                                const std::unordered_set<Addr>* breakpoints) override {
    RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/0U);
    return SliceOutcome{
        .hit_breakpoint = false,
        .max_expected_insns = hart.translator.MaxTbInsns(),
    };
  }

  void StepOne(HartContext& hart, const std::unordered_set<Addr>* breakpoints) override {
    RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U);
  }

  void InvalidatePhysPage(HartContext& /*hart*/, Addr /*page_base*/) override {}
  void FlushAll(HartContext& /*hart*/) override {}
  void FlushVaddr(HartContext& /*hart*/) override {}
  void SyncPriv(HartContext& /*hart*/, PrivMode /*priv*/) override {}

 private:
  ExecutionOptions opts_;
};

// ARM64 JIT execution engine owning per-hart `Arm64Trampoline`, `CodeCache`,
// `Arm64Backend`, `TbCache`, and the `edge_hot` direct-chaining heuristic table.
class JitExecutionEngine final : public ExecutionEngine {
 public:
  struct EdgeHotEntry {
    uintptr_t slot_addr = 0;
    uint64_t flush_gen = 0;
    uint64_t vflush_gen = 0;
    uint32_t hits = 0;
  };
  static constexpr size_t kEdgeHotSize = 4096;
  static constexpr size_t kEdgeHotMask = kEdgeHotSize - 1U;

  JitExecutionEngine(Arm64Trampoline tramp, CodeCache cache, const IsaConfig& isa,
                     AddressSpace& bus, const RuntimeHelperTable& helpers, ExecStats* stats,
                     Arm64BackendConfig backend_cfg, ExecutionOptions opts,
                     ExecutionCallbacks callbacks)
      : isa_(isa),
        bus_(bus),
        opts_(std::move(opts)),
        callbacks_(std::move(callbacks)),
        trampoline_(std::move(tramp)),
        code_cache_(std::move(cache)),
        backend_(trampoline_, helpers, backend_cfg),
        tb_cache_(code_cache_, backend_, stats) {}

  void BindInitialContext(HartContext& hart) noexcept {
    tb_cache_.SetActivePriv(PrivMode::MACHINE);
    hart.cpu.jump_cache_ptr = tb_cache_.JumpCacheData();
  }

  Result<SliceOutcome> RunSlice(HartContext& hart, uint64_t slice_budget,
                                const std::unordered_set<Addr>* breakpoints) override {
    const uint64_t capped_budget = std::min<uint64_t>(
        slice_budget, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
    hart.cpu.exec_budget = static_cast<int64_t>(capped_budget);

    const bool has_bps = (breakpoints != nullptr && !breakpoints->empty());
    bool hit_bp = false;
    CompiledTb* next_tb = nullptr;

    for (uint32_t hop = 0; hop < kMaxJitHopsPerSlice; ++hop) {
      if (callbacks_.should_stop && callbacks_.should_stop()) {
        break;
      }

      if (hart.has_pending_smc.load(std::memory_order_acquire)) {
        if (callbacks_.drain_pending_smc) {
          callbacks_.drain_pending_smc(hart);
        }
        next_tb = nullptr;
        if (hart.cpu.exec_budget <= 0) {
          break;
        }
      }

      if (has_bps && breakpoints->contains(hart.cpu.pc)) {
        hit_bp = true;
        break;
      }

      CompiledTb* tb = next_tb;
      next_tb = nullptr;
      if (tb == nullptr) {
        auto tb_res = ResolveTb(hart, hart.cpu.pc, breakpoints);
        if (!tb_res.IsOk()) {
          return tb_res.GetStatus();
        }
        tb = tb_res.Value();
      }
      if (tb == nullptr) {
        break;
      }

      if (opts_.trace_tb && opts_.logger != nullptr) {
        opts_.logger->info("[tb] hart={} jit pc=0x{:x} priv={} insns={}", hart.hart_id, hart.cpu.pc,
                           PrivModeName(hart.cpu.priv), tb->guest_insns);
      }

      const uint64_t flush_gen = tb_cache_.FlushCount();
      const uint64_t vflush_gen = tb_cache_.VaddrFlushCount();
      const uint64_t page_inv_gen = tb_cache_.PageInvalidationCount();

      // Anchor PC-relative TBs on the current 4 KiB virtual page base before entry.
      hart.cpu.pc_page_base = hart.cpu.pc & ~kPageMask;
      const Status enter_st = trampoline_.Enter(hart.cpu, tb->entry);
      if (!enter_st.IsOk()) {
        return enter_st;
      }

      if (hart.cpu.trap_pending) {
        const TrapCause trap = hart.cpu.pending_trap;
        hart.cpu.trap_pending = false;
        hart.cpu.pending_trap = {};
        DeliverTrapToHart(hart, trap, opts_.trace_trap, opts_.logger.get());
        break;
      }

      if (hart.cpu.exit_reason == static_cast<uint64_t>(JitExitReason::DIRECT_UNCHAINED) &&
          hart.cpu.exit_slot_addr != 0ULL) {
        // Stop before fetching/translating `next_pc` when the slice budget is
        // already exhausted so `max_insns`, `tohost`, and pending interrupts run
        // before any speculative fault can fire on `next_pc`.
        if (hart.cpu.exec_budget <= 0) {
          break;
        }

        if (has_bps && breakpoints->contains(hart.cpu.next_pc)) {
          // Never compile, cache, or direct-chain a TB starting at a breakpoint PC;
          // return cleanly to the dispatcher so the breakpoint fires before execution.
          hit_bp = true;
          break;
        }

        void* const exit_slot = reinterpret_cast<void*>(hart.cpu.exit_slot_addr);
        CompiledTb* owner_tb = nullptr;
        uint8_t owner_slot = 0;

        if (tb_cache_.FlushCount() == flush_gen && tb_cache_.VaddrFlushCount() == vflush_gen &&
            tb_cache_.PageInvalidationCount() == page_inv_gen) {
          const auto owner = tb_cache_.LookupPatchOwner(exit_slot);
          owner_tb = owner.first;
          owner_slot = owner.second;
        }

        auto target_res = ResolveTb(hart, hart.cpu.next_pc, breakpoints);
        if (!target_res.IsOk()) {
          return target_res.GetStatus();
        }
        CompiledTb* const target_tb = target_res.Value();
        if (target_tb == nullptr) {
          break;
        }

        // Guard against stale `owner_tb` if `trampoline_.Enter` or `ResolveTb`
        // triggered a `CodeCache` / `TbCache` flush or page invalidation.
        // Never direct-chain between a PC-relative TB and a non-PC-relative TB
        // (e.g., a `0x...FFE` straddle TB) or across distinct physical pages for
        // PC-relative TBs so same-page chains stay valid across ASLR mappings.
        if (owner_tb != nullptr && !owner_tb->invalidated && !target_tb->invalidated &&
            owner_tb->pcrel == target_tb->pcrel &&
            (!owner_tb->pcrel || owner_tb->phys_page0 == target_tb->phys_page0) &&
            tb_cache_.FlushCount() == flush_gen && tb_cache_.VaddrFlushCount() == vflush_gen &&
            tb_cache_.PageInvalidationCount() == page_inv_gen) {
          // Since `owner_tb->pcrel` already implies `phys_page0 == target->phys_page0`,
          // only non-`pcrel` edges can be cross-page or touch a `0xFFE` straddle TB.
          const bool cross_page =
              !owner_tb->pcrel &&
              (((owner_tb->start_pc & ~kPageMask) != (target_tb->start_pc & ~kPageMask)) ||
               ((owner_tb->start_pc & kPageMask) == kStraddlePageOffset) ||
               ((target_tb->start_pc & kPageMask) == kStraddlePageOffset));

          // Defer direct-branch patching so one-shot cold edges during Linux boot
          // never pay `MAP_JIT` W^X toggles, `sys_icache_invalidate`, and patch
          // tracking overhead. Same-page edges chain on hit >= 2; cross-page edges
          // chain on hit >= 4 within the same vaddr epoch.
          const uintptr_t slot_val = reinterpret_cast<uintptr_t>(exit_slot);
          const size_t hot_idx =
              static_cast<size_t>((((slot_val >> 2) * 0x9e3779b97f4a7c15ULL) >> 52) & kEdgeHotMask);
          auto& hot = edge_hot_[hot_idx];
          const bool epoch_match = (hot.slot_addr == slot_val && hot.flush_gen == flush_gen &&
                                    (!cross_page || hot.vflush_gen == vflush_gen));
          if (epoch_match) {
            ++hot.hits;
          } else {
            hot = {slot_val, flush_gen, vflush_gen, 1U};
          }

          const uint32_t threshold = cross_page ? 4U : 2U;
          if (hot.hits >= threshold) {
            const Status chain_st = tb_cache_.Chain(*owner_tb, owner_slot, *target_tb);
            if (!chain_st.IsOk()) {
              return chain_st;
            }
          }
        }

        if (hart.cpu.exec_budget <= 0) {
          break;
        }
        if (tb_cache_.FlushCount() == flush_gen && tb_cache_.VaddrFlushCount() == vflush_gen &&
            tb_cache_.PageInvalidationCount() == page_inv_gen && !target_tb->invalidated &&
            hart.cpu.pc == hart.cpu.next_pc) {
          next_tb = target_tb;
        }
        continue;
      }

      if (hart.cpu.exit_reason == static_cast<uint64_t>(JitExitReason::INDIRECT_MISS) &&
          hart.cpu.exec_budget > 0) {
        if (has_bps && breakpoints->contains(hart.cpu.pc)) {
          hit_bp = true;
          break;
        }

        auto target_res = ResolveTb(hart, hart.cpu.pc, breakpoints);
        if (!target_res.IsOk()) {
          return target_res.GetStatus();
        }
        CompiledTb* const target_tb = target_res.Value();
        if (target_tb == nullptr) {
          break;
        }

        // Refresh the inline `JumpCache` slot even when `ResolveTb` hit
        // `vaddr_slots` after a prior direct-mapped `JumpCache` collision.
        tb_cache_.UpdateJumpCache(hart.cpu.pc, *target_tb);
        if (hart.cpu.exec_budget > 0 && !target_tb->invalidated) {
          next_tb = target_tb;
        }
        continue;
      }

      // `BudgetExpired` (including serializing helpers that set `exec_budget = 0`).
      break;
    }

    // One JIT slice may execute up to `slice_budget + max_tb_insns` instructions
    // before the target TB's entry `cmp x20, #0; b.le` check fires.
    return SliceOutcome{
        .hit_breakpoint = hit_bp,
        .max_expected_insns = slice_budget + hart.translator.MaxTbInsns(),
    };
  }

  void StepOne(HartContext& hart, const std::unordered_set<Addr>* breakpoints) override {
    RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U);
  }

  void InvalidatePhysPage(HartContext& /*hart*/, Addr page_base) override {
    (void)tb_cache_.InvalidatePhysPage(page_base);
  }

  void FlushAll(HartContext& /*hart*/) override { tb_cache_.FlushAll(); }

  void FlushVaddr(HartContext& /*hart*/) override { tb_cache_.FlushVaddrCache(); }

  void SyncPriv(HartContext& hart, PrivMode priv) override {
    tb_cache_.SetActivePriv(priv);
    hart.cpu.jump_cache_ptr = tb_cache_.JumpCacheData();
  }

 private:
  Result<CompiledTb*> ResolveTb(HartContext& hart, Addr pc,
                                const std::unordered_set<Addr>* breakpoints) {
    if (CompiledTb* hit = tb_cache_.LookupVaddr(pc)) {
      return hit;
    }

    if ((pc & ~isa_.IalignMask()) != 0ULL) {
      DeliverTrapToHart(hart,
                        TrapCause::Exception(ExceptionCode::INSTRUCTION_ADDRESS_MISALIGNED, pc),
                        opts_.trace_trap, opts_.logger.get());
      return static_cast<CompiledTb*>(nullptr);
    }

    const TranslateResult tr = hart.mmu.Translate(hart.cpu, hart.csrs, pc, AccessType::FETCH);
    if (!tr.ok) {
      DeliverTrapToHart(hart, tr.fault, opts_.trace_trap, opts_.logger.get());
      return static_cast<CompiledTb*>(nullptr);
    }

    if (!bus_.IsPhysMapped(tr.paddr, 2)) {
      DeliverTrapToHart(hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc),
                        opts_.trace_trap, opts_.logger.get());
      return static_cast<CompiledTb*>(nullptr);
    }

    // CRITICAL SMP ORDERING: mark `tr.paddr` (and shoot down remote `write_tag`s)
    // BEFORE inspecting `lo16` at `0xFFE` or calling `TranslateBlock()`, so a
    // remote hart cannot concurrently turn a 16-bit RVC at `0xFFE` into a 32-bit
    // page-straddling instruction whose second page escapes SMC tracking.
    std::optional<Addr> straddle_paddr2;
    auto mark_and_check_straddle = [&]() -> bool {
      straddle_paddr2.reset();
      if (callbacks_.mark_code_page) {
        callbacks_.mark_code_page(hart, tr.paddr);
      }
      if ((pc & kPageMask) == kStraddlePageOffset) {
        uint64_t lo16 = 0;
        if (!bus_.ReadPhys(tr.paddr, 2, lo16)) {
          DeliverTrapToHart(hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc),
                            opts_.trace_trap, opts_.logger.get());
          return false;
        }
        if ((lo16 & 0x3ULL) == 0x3ULL) {
          const TranslateResult tr2 =
              hart.mmu.Translate(hart.cpu, hart.csrs, pc + 2ULL, AccessType::FETCH);
          if (!tr2.ok) {
            DeliverTrapToHart(hart, tr2.fault, opts_.trace_trap, opts_.logger.get());
            return false;
          }
          if (!bus_.IsPhysMapped(tr2.paddr, 2)) {
            DeliverTrapToHart(
                hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc + 2ULL),
                opts_.trace_trap, opts_.logger.get());
            return false;
          }
          straddle_paddr2 = tr2.paddr;
          if (callbacks_.mark_code_page) {
            callbacks_.mark_code_page(hart, *straddle_paddr2);
          }
        }
      }
      return true;
    };

    if ((pc & kPageMask) == kStraddlePageOffset) {
      if (!mark_and_check_straddle()) {
        return static_cast<CompiledTb*>(nullptr);
      }
    }

    const bool has_bps = (breakpoints != nullptr && !breakpoints->empty());
    const bool allow_pcrel = !has_bps && (hart.cpu.priv == PrivMode::USER) &&
                             ((hart.csrs.Satp() >> csr::kSatpModeShift) != 0ULL);
    const TbSpecFlags spec = TbSpecFlags::Capture(hart.csrs, hart.cpu, pc, allow_pcrel);

    const TbKey key{tr.paddr, hart.cpu.priv, spec.ToRaw()};
    if (CompiledTb* phys_hit = tb_cache_.LookupPhys(key)) {
      if (spec.pcrel || phys_hit->start_pc == pc) {
        tb_cache_.BindVaddr(pc, *phys_hit);
        return phys_hit;
      }
    }

    if (!spec.straddle && callbacks_.mark_code_page) {
      callbacks_.mark_code_page(hart, tr.paddr);
    }

    const auto* bps = has_bps ? breakpoints : nullptr;
    IrBlock block =
        hart.translator.TranslateBlock(hart.cpu, hart.csrs, hart.mmu, pc, bps, 0U, spec);
    if (opts_.dump_ir && opts_.logger != nullptr) {
      opts_.logger->info("[ir] hart={} pc=0x{:x}\n{}", hart.hart_id, pc, PrintIr(block));
    }

    auto compiled_res = backend_.Compile(block, code_cache_);
    if (!compiled_res.IsOk()) {
      return compiled_res.GetStatus();
    }
    CompiledTb compiled = compiled_res.Value();

    if (compiled.entry == nullptr) {
      // `CodeCache` is full: flushing clears this hart's code-page bits, so we
      // MUST re-mark the page(s) and re-translate fresh IR after the flush rather
      // than compiling stale pre-flush guest bytes.
      tb_cache_.FlushAll();
      if (callbacks_.clear_all_code_pages) {
        callbacks_.clear_all_code_pages(hart);
      }
      if (!mark_and_check_straddle()) {
        return static_cast<CompiledTb*>(nullptr);
      }
      block = hart.translator.TranslateBlock(hart.cpu, hart.csrs, hart.mmu, pc, bps, 0U, spec);
      compiled_res = backend_.Compile(block, code_cache_);
      if (!compiled_res.IsOk()) {
        return compiled_res.GetStatus();
      }
      compiled = compiled_res.Value();
      if (compiled.entry == nullptr) {
        return Status::Error(
            ErrorCode::JIT_ERROR,
            "JitExecutionEngine::ResolveTb: ARM64 CodeCache too small for single TB");
      }
    }

    ++hart.stats.tbs_compiled;
    if (opts_.dump_asm && opts_.logger != nullptr) {
      auto asm_res = Disassembler::DisassembleArm64(static_cast<const uint8_t*>(compiled.entry),
                                                    compiled.code_size,
                                                    reinterpret_cast<uint64_t>(compiled.entry));
      if (!asm_res.IsOk()) {
        return asm_res.GetStatus();
      }
      opts_.logger->info("[asm] hart={} pc=0x{:x}\n{}", hart.hart_id, pc, asm_res.Value());
    }

    return tb_cache_.Insert(key, pc, compiled, straddle_paddr2.value_or(kInvalidPhysPage));
  }

  const IsaConfig& isa_;
  AddressSpace& bus_;
  ExecutionOptions opts_;
  ExecutionCallbacks callbacks_;

  Arm64Trampoline trampoline_;
  CodeCache code_cache_;
  Arm64Backend backend_;
  TbCache tb_cache_;
  std::array<EdgeHotEntry, kEdgeHotSize> edge_hot_{};
};

}  // namespace

void DeliverTrapToHart(HartContext& hart, const TrapCause& trap, bool trace_trap,
                       spdlog::logger* logger) {
  if (trace_trap && logger != nullptr && !trap.is_interrupt) {
    logger->info("[trap] hart={} is_irq={} code={} tval=0x{:x} pc=0x{:x} priv={}", hart.hart_id,
                 trap.is_interrupt, trap.code, trap.tval, hart.cpu.pc, PrivModeName(hart.cpu.priv));
  }

  const PrivMode old_priv = hart.cpu.priv;
  const uint64_t old_trans = hart.csrs.Mstatus() & csr::kMstatusTranslationMask;
  TakeTrap(hart.cpu, hart.csrs, trap);
  const uint64_t new_trans = hart.csrs.Mstatus() & csr::kMstatusTranslationMask;

  if (hart.cpu.priv != old_priv || new_trans != old_trans) {
    hart.mmu.SyncActiveTlb(hart.cpu, hart.csrs);
    if (hart.cpu.priv != old_priv && hart.engine != nullptr) {
      hart.engine->SyncPriv(hart, hart.cpu.priv);
    }
  }
}

Result<std::unique_ptr<ExecutionEngine>> CreateJitExecutionEngine(
    HartContext& hart, const IsaConfig& isa, AddressSpace& bus, const RuntimeHelperTable& helpers,
    ExecutionOptions opts, ExecutionCallbacks callbacks) {
  auto trampoline_res = Arm64Trampoline::Create();
  if (!trampoline_res.IsOk()) {
    return trampoline_res.GetStatus();
  }

  const size_t cache_bytes =
      (opts.code_cache_bytes > 0U) ? opts.code_cache_bytes : CodeCache::kDefaultCapacityBytes;
  auto cache_res = CodeCache::Create(cache_bytes);
  if (!cache_res.IsOk()) {
    return cache_res.GetStatus();
  }

  const Arm64BackendConfig backend_cfg{
      .enable_inline_stats = opts.enable_inline_stats,
      .verify_ir = false,
  };

  auto engine = std::make_unique<JitExecutionEngine>(
      std::move(trampoline_res).Value(), std::move(cache_res).Value(), isa, bus, helpers,
      &hart.stats, backend_cfg, std::move(opts), std::move(callbacks));
  engine->BindInitialContext(hart);
  return std::unique_ptr<ExecutionEngine>(std::move(engine));
}

std::unique_ptr<ExecutionEngine> CreateIrInterpExecutionEngine(ExecutionOptions opts) {
  return std::make_unique<IrInterpExecutionEngine>(std::move(opts));
}

}  // namespace prism
