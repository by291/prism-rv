// =============================================================================
// machine/execution_engine.cpp — Host JIT & Reference IR Execution Engines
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
#include "jit/code_cache.hpp"
#include "jit/jit_backend.hpp"
#include "jit/jit_target.hpp"
#include "jit/jit_trampoline.hpp"
#include "jit/local_vaddr_cache.hpp"
#include "jit/shared_tb_store.hpp"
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
    h.cbo_zero = [](CpuState& cpu, Addr vaddr, uint16_t insns, Addr pc) -> bool {
      (void)HelperCboZero(&cpu, vaddr, insns, pc, 0);
      return !cpu.trap_pending;
    };
    return h;
  }();
  return kHooks;
}

// Translates and executes one flat-IR block on `hart`, checking any armed
// `Sdtrig` `execute=1` trigger BEFORE fetching/translating `pc` (RISC-V
// Privileged Spec Table 3.7 priority) and delivering any pending architectural
// trap via `DeliverTrapToHart`. Returns `true` if a host GDB watchpoint stopped
// the block (leaving `hart.env.gdb_watch_hit == true` without delivering a
// guest trap).
bool RunIrInterpBlock(HartContext& hart, const ExecutionOptions& opts,
                      const std::unordered_set<Addr>* breakpoints, uint32_t max_insns_override) {
  Addr trigger_tval = 0;
  if (hart.csrs.MatchExecTrigger(hart.cpu.pc, hart.cpu.priv, trigger_tval)) {
    DeliverTrapToHart(hart, TrapCause::Exception(ExceptionCode::BREAKPOINT, trigger_tval),
                      opts.trace_trap, opts.logger.get());
    return false;
  }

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
    if (hart.env.gdb_watch_hit) {
      // Host GDB watchpoint fired pre-access: clear `trap_pending` cleanly and
      // return control to the debugger without raising a guest trap.
      hart.cpu.trap_pending = false;
      hart.cpu.pending_trap = {};
      return true;
    }

    const TrapCause trap = hart.cpu.pending_trap;
    hart.cpu.trap_pending = false;
    hart.cpu.pending_trap = {};
    DeliverTrapToHart(hart, trap, opts.trace_trap, opts.logger.get());
  }

  return false;
}

// Reference flat-IR interpreter execution engine (`--exec ir-interp`).
class IrInterpExecutionEngine final : public ExecutionEngine {
 public:
  explicit IrInterpExecutionEngine(ExecutionOptions opts) : opts_(std::move(opts)) {}

  Result<SliceOutcome> RunSlice(HartContext& hart, uint64_t /*slice_budget*/,
                                const std::unordered_set<Addr>* breakpoints) override {
    // When an `Sdtrig` `execute=1` trigger covers the current 4 KiB page on
    // this hart, single-step instructions so every PC on the page is checked
    // against `MatchExecTrigger` before executing.
    const uint32_t max_insns = hart.csrs.HasExecTriggerOnPage(hart.cpu.pc, hart.cpu.priv) ? 1U : 0U;
    const bool hit_watch = RunIrInterpBlock(hart, opts_, breakpoints, max_insns);
    return SliceOutcome{
        .hit_breakpoint = false,
        .hit_watchpoint = hit_watch,
        .max_expected_insns = hart.translator.MaxTbInsns(),
    };
  }

  void StepOne(HartContext& hart, const std::unordered_set<Addr>* breakpoints) override {
    (void)RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U);
  }

  void InvalidatePhysPage(HartContext& /*hart*/, Addr /*page_base*/) override {}
  void FlushAll(HartContext& /*hart*/) override {}
  void FlushVaddr(HartContext& /*hart*/) override {}
  void SyncPriv(HartContext& /*hart*/, PrivMode /*priv*/) override {}

 private:
  ExecutionOptions opts_;
};

struct EdgeHotEntry {
  uintptr_t slot_addr = 0;
  uint64_t flush_gen = 0;
  uint64_t vflush_gen = 0;
  uint32_t hits = 0;
};
constexpr size_t kEdgeHotSize = 4096;
constexpr size_t kEdgeHotMask = kEdgeHotSize - 1U;

// Host-agnostic JIT execution engine borrowing the process-wide shared
// `JitTrampoline` while owning per-hart `CodeCache`, `JitBackend`, `TbCache`,
// and the `edge_hot` direct-chaining heuristic table.
class JitExecutionEngine final : public ExecutionEngine {
 public:
  JitExecutionEngine(const JitTrampoline& trampoline, CodeCache cache,
                     std::unique_ptr<JitBackend> backend, const IsaConfig& isa, AddressSpace& bus,
                     ExecStats* stats, ExecutionOptions opts, ExecutionCallbacks callbacks)
      : isa_(isa),
        bus_(bus),
        opts_(std::move(opts)),
        callbacks_(std::move(callbacks)),
        trampoline_(trampoline),
        code_cache_(std::move(cache)),
        backend_(std::move(backend)),
        tb_cache_(code_cache_, *backend_, stats) {}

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
    bool hit_watch = false;
    CachedTb* next_tb = nullptr;

    for (uint32_t hop = 0; hop < kMaxJitHopsPerSlice; ++hop) {
      if ((callbacks_.should_stop && callbacks_.should_stop()) ||
          (callbacks_.safepoint_requested && callbacks_.safepoint_requested())) {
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

      // Page-scoped single-step fallback for active `Sdtrig` `execute=1`
      // triggers: guarantees exact pre-fetch Breakpoint Exception matching
      // (including NAPOT ranges) without polluting `TbCache` or `JumpCache`.
      if (hart.csrs.HasExecTriggerOnPage(hart.cpu.pc, hart.cpu.priv)) {
        next_tb = nullptr;
        const uint64_t instret_before = hart.cpu.instret;
        if (RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U)) {
          hit_watch = true;
          break;
        }
        if (hart.cpu.instret == instret_before || hart.env.wfi_requested) {
          // A synchronous trap (including `Sdtrig` Breakpoint) or `WFI` fired.
          break;
        }
        --hart.cpu.exec_budget;
        if (hart.cpu.exec_budget <= 0) {
          break;
        }
        continue;
      }

      CachedTb* tb = next_tb;
      next_tb = nullptr;
      if (tb == nullptr) {
        auto tb_res = ResolveTb(hart, hart.cpu.pc, breakpoints, hit_watch);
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
                           PrivModeName(hart.cpu.priv), tb->code.guest_insns);
      }

      const uint64_t flush_gen = tb_cache_.FlushCount();
      const uint64_t vflush_gen = tb_cache_.VaddrFlushCount();
      const uint64_t page_inv_gen = tb_cache_.PageInvalidationCount();

      // Anchor PC-relative TBs on the current 4 KiB virtual page base before entry.
      hart.cpu.pc_page_base = hart.cpu.pc & ~kPageMask;
      const Status enter_st = trampoline_.Enter(hart.cpu, tb->code.entry);
      if (!enter_st.IsOk()) {
        return enter_st;
      }

      if (hart.cpu.trap_pending) {
        if (hart.env.gdb_watch_hit) {
          hart.cpu.trap_pending = false;
          hart.cpu.pending_trap = {};
          hit_watch = true;
          break;
        }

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

        if (hart.csrs.HasExecTriggerOnPage(hart.cpu.next_pc, hart.cpu.priv)) {
          // Never compile or direct-chain into an `Sdtrig` execute-trigger page;
          // loop back so the page-scoped single-step path handles `next_pc`.
          continue;
        }

        void* const exit_slot = reinterpret_cast<void*>(hart.cpu.exit_slot_addr);
        CachedTb* owner_tb = nullptr;
        uint8_t owner_slot = 0;

        if (tb_cache_.FlushCount() == flush_gen && tb_cache_.VaddrFlushCount() == vflush_gen &&
            tb_cache_.PageInvalidationCount() == page_inv_gen) {
          const auto owner = tb_cache_.LookupPatchOwner(exit_slot);
          owner_tb = owner.first;
          owner_slot = owner.second;
        }

        auto target_res = ResolveTb(hart, hart.cpu.next_pc, breakpoints, hit_watch);
        if (!target_res.IsOk()) {
          return target_res.GetStatus();
        }
        CachedTb* const target_tb = target_res.Value();
        if (target_tb == nullptr) {
          break;
        }

        // Guard against stale `owner_tb` if `trampoline_.Enter` or `ResolveTb`
        // triggered a `CodeCache` / `TbCache` flush or page invalidation, and
        // delegate chaining eligibility & cross-page classification to `TbCache`.
        const TbCache::ChainKind chain_kind =
            (owner_tb != nullptr && tb_cache_.FlushCount() == flush_gen &&
             tb_cache_.VaddrFlushCount() == vflush_gen &&
             tb_cache_.PageInvalidationCount() == page_inv_gen)
                ? TbCache::ClassifyChain(*owner_tb, *target_tb)
                : TbCache::ChainKind::DISALLOWED;
        if (chain_kind != TbCache::ChainKind::DISALLOWED) {
          const bool cross_page = (chain_kind == TbCache::ChainKind::CROSS_PAGE);

          // Defer direct-branch patching so one-shot cold edges during Linux boot
          // never pay W^X toggles, I-cache invalidation, and patch tracking
          // overhead. Same-page edges chain on hit >= 2; cross-page edges chain
          // on hit >= 4 within the same vaddr epoch. Use a byte-granular avalanche
          // hash so 1-byte aligned x86_64 patch slots hash uniformly too.
          const uintptr_t slot_val = reinterpret_cast<uintptr_t>(exit_slot);
          const uint64_t slot_mixed =
              static_cast<uint64_t>(slot_val) ^ (static_cast<uint64_t>(slot_val) >> 16);
          const size_t hot_idx =
              static_cast<size_t>(((slot_mixed * 0x9e3779b97f4a7c15ULL) >> 52) & kEdgeHotMask);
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
            tb_cache_.PageInvalidationCount() == page_inv_gen && !target_tb->IsInvalidated() &&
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

        if (hart.csrs.HasExecTriggerOnPage(hart.cpu.pc, hart.cpu.priv)) {
          // Do not install an `Sdtrig` execute-trigger page into `JumpCache`.
          continue;
        }

        auto target_res = ResolveTb(hart, hart.cpu.pc, breakpoints, hit_watch);
        if (!target_res.IsOk()) {
          return target_res.GetStatus();
        }
        CachedTb* const target_tb = target_res.Value();
        if (target_tb == nullptr) {
          break;
        }

        // Refresh the inline `JumpCache` slot even when `ResolveTb` hit
        // `vaddr_slots` after a prior direct-mapped `JumpCache` collision.
        tb_cache_.UpdateJumpCache(hart.cpu.pc, *target_tb);
        if (hart.cpu.exec_budget > 0 && !target_tb->IsInvalidated()) {
          next_tb = target_tb;
        }
        continue;
      }

      // `BudgetExpired` (including serializing helpers that set `exec_budget = 0`).
      break;
    }

    // One JIT slice may execute up to `slice_budget + max_tb_insns` instructions
    // before the target TB's entry budget-expired check fires.
    return SliceOutcome{
        .hit_breakpoint = hit_bp,
        .hit_watchpoint = hit_watch,
        .max_expected_insns = slice_budget + hart.translator.MaxTbInsns(),
    };
  }

  void StepOne(HartContext& hart, const std::unordered_set<Addr>* breakpoints) override {
    (void)RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U);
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
  Result<CachedTb*> ResolveTb(HartContext& hart, Addr pc,
                              const std::unordered_set<Addr>* breakpoints, bool& hit_watch_out) {
    hit_watch_out = false;

    if (CachedTb* hit = tb_cache_.LookupVaddr(pc)) {
      return hit;
    }

    if ((pc & ~isa_.IalignMask()) != 0ULL) {
      DeliverTrapToHart(hart,
                        TrapCause::Exception(ExceptionCode::INSTRUCTION_ADDRESS_MISALIGNED, pc),
                        opts_.trace_trap, opts_.logger.get());
      return static_cast<CachedTb*>(nullptr);
    }

    const TranslateResult tr = hart.mmu.Translate(hart.cpu, hart.csrs, pc, AccessType::FETCH, 2U);
    if (!tr.ok) {
      DeliverTrapToHart(hart, tr.fault, opts_.trace_trap, opts_.logger.get());
      return static_cast<CachedTb*>(nullptr);
    }

    if (!bus_.IsPhysMapped(tr.paddr, 2)) {
      DeliverTrapToHart(hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc),
                        opts_.trace_trap, opts_.logger.get());
      return static_cast<CachedTb*>(nullptr);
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
              hart.mmu.Translate(hart.cpu, hart.csrs, pc + 2ULL, AccessType::FETCH, 2U);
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
        return static_cast<CachedTb*>(nullptr);
      }
    }

    // Sub-page PMP execute boundary: if a PMP boundary splits this 4 KiB code
    // page (or the second page of a `0xFFE` straddle), execute a single
    // instruction via the IR interpreter (which validates every 2-byte parcel
    // via `FetchNoTrap`) without caching or chaining TBs.
    const bool pmp_exec_uniform =
        hart.csrs.CheckPmpPageUniform(tr.paddr, hart.cpu.priv, csr::kPmpX) &&
        (!straddle_paddr2.has_value() ||
         hart.csrs.CheckPmpPageUniform(*straddle_paddr2, hart.cpu.priv, csr::kPmpX));
    if (!pmp_exec_uniform) {
      hart.cpu.pc = pc;
      // Propagate any pre-access watchpoint hit out to `RunSlice` so sub-page
      // PMP fallback blocks never silently drop watchpoints or livelock.
      hit_watch_out = RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U);
      return static_cast<CachedTb*>(nullptr);
    }

    const bool has_bps = (breakpoints != nullptr && !breakpoints->empty());
    const bool allow_pcrel = !has_bps && (hart.cpu.priv == PrivMode::USER) &&
                             ((hart.csrs.Satp() >> csr::kSatpModeShift) != 0ULL);
    const TbSpecFlags spec = TbSpecFlags::Capture(hart.csrs, hart.cpu, pc, allow_pcrel);

    TbKey key{tr.paddr, hart.cpu.priv, spec.ToRaw(), straddle_paddr2.value_or(kInvalidPhysPage)};
    if (CachedTb* phys_hit = tb_cache_.LookupPhys(key)) {
      if (spec.pcrel || phys_hit->code.start_pc == pc) {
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

    auto compiled_res = backend_->Compile(block, code_cache_);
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
        return static_cast<CachedTb*>(nullptr);
      }
      key.phys_page1 = straddle_paddr2.value_or(kInvalidPhysPage);
      block = hart.translator.TranslateBlock(hart.cpu, hart.csrs, hart.mmu, pc, bps, 0U, spec);
      compiled_res = backend_->Compile(block, code_cache_);
      if (!compiled_res.IsOk()) {
        return compiled_res.GetStatus();
      }
      compiled = compiled_res.Value();
      if (compiled.entry == nullptr) {
        return Status::Error(ErrorCode::JIT_ERROR,
                             "JitExecutionEngine::ResolveTb: CodeCache too small for single TB");
      }
    }

    ++hart.stats.tbs_compiled;
    if (opts_.dump_asm && opts_.logger != nullptr) {
      auto asm_res = Disassembler::DisassembleHost(
          backend_->Arch(), static_cast<const uint8_t*>(compiled.entry), compiled.code_size,
          reinterpret_cast<uint64_t>(compiled.entry));
      if (!asm_res.IsOk()) {
        return asm_res.GetStatus();
      }
      opts_.logger->info("[asm] hart={} pc=0x{:x}\n{}", hart.hart_id, pc, asm_res.Value());
    }

    return tb_cache_.Insert(key, pc, compiled);
  }

  const IsaConfig& isa_;
  AddressSpace& bus_;
  ExecutionOptions opts_;
  ExecutionCallbacks callbacks_;

  const JitTrampoline& trampoline_;
  CodeCache code_cache_;
  std::unique_ptr<JitBackend> backend_;
  TbCache tb_cache_;
  std::array<EdgeHotEntry, kEdgeHotSize> edge_hot_{};
};

// Multi-hart (`--smp > 1`) JIT execution engine backed by a machine-wide
// `SharedTbStore` and a hart-private lock-free 3-bank `LocalVaddrCache`.
// Compiles new TBs into thread-private scratch outside shared locks, permits
// atomic `SAME_PAGE` direct chaining only, and cooperates with global safepoint
// flushes on `CodeCache` exhaustion.
class SharedJitExecutionEngine final : public ExecutionEngine {
 public:
  SharedJitExecutionEngine(const JitTrampoline& trampoline, SharedTbStore& shared_store,
                           std::unique_ptr<JitBackend> backend, const IsaConfig& isa,
                           AddressSpace& bus, ExecutionOptions opts, ExecutionCallbacks callbacks)
      : isa_(isa),
        bus_(bus),
        opts_(std::move(opts)),
        callbacks_(std::move(callbacks)),
        trampoline_(trampoline),
        shared_store_(shared_store),
        backend_(std::move(backend)),
        seen_flush_gen_(shared_store.FlushGen()) {}

  void BindInitialContext(HartContext& hart) noexcept {
    local_vaddr_.SetActivePriv(PrivMode::MACHINE);
    hart.cpu.jump_cache_ptr = local_vaddr_.JumpCacheData();
  }

  Result<SliceOutcome> RunSlice(HartContext& hart, uint64_t slice_budget,
                                const std::unordered_set<Addr>* breakpoints) override {
    const uint64_t capped_budget = std::min<uint64_t>(
        slice_budget, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
    hart.cpu.exec_budget = static_cast<int64_t>(capped_budget);

    const bool has_bps = (breakpoints != nullptr && !breakpoints->empty());
    bool hit_bp = false;
    bool hit_watch = false;
    CachedTb* next_tb = nullptr;

    for (uint32_t hop = 0; hop < kMaxJitHopsPerSlice; ++hop) {
      if ((callbacks_.should_stop && callbacks_.should_stop()) ||
          (callbacks_.safepoint_requested && callbacks_.safepoint_requested())) {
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

      if (SyncSharedFlushGen()) {
        next_tb = nullptr;
      }

      if (has_bps && breakpoints->contains(hart.cpu.pc)) {
        hit_bp = true;
        break;
      }

      // Per-hart page-scoped single-step fallback for `Sdtrig` `execute=1`
      // triggers: isolates this hart cleanly without polluting or flushing the
      // machine-wide `SharedTbStore` used by sibling harts.
      if (hart.csrs.HasExecTriggerOnPage(hart.cpu.pc, hart.cpu.priv)) {
        next_tb = nullptr;
        const uint64_t instret_before = hart.cpu.instret;
        if (RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U)) {
          hit_watch = true;
          break;
        }
        if (hart.cpu.instret == instret_before || hart.env.wfi_requested) {
          break;
        }
        --hart.cpu.exec_budget;
        if (hart.cpu.exec_budget <= 0) {
          break;
        }
        continue;
      }

      if (next_tb != nullptr && next_tb->IsInvalidated()) {
        next_tb = nullptr;
      }

      CachedTb* tb = next_tb;
      next_tb = nullptr;
      if (tb == nullptr) {
        auto tb_res = ResolveTb(hart, hart.cpu.pc, breakpoints, hit_watch);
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
                           PrivModeName(hart.cpu.priv), tb->code.guest_insns);
      }

      const uint64_t flush_gen = shared_store_.FlushGen();
      const uint64_t vflush_gen = local_vaddr_.VaddrFlushCount();
      const uint64_t page_inv_gen = shared_store_.PageInvalidationGen();

      // Anchor PC-relative TBs on the current 4 KiB virtual page base before entry.
      hart.cpu.pc_page_base = hart.cpu.pc & ~kPageMask;
      const Status enter_st = trampoline_.Enter(hart.cpu, tb->code.entry);
      if (!enter_st.IsOk()) {
        return enter_st;
      }

      if (hart.cpu.trap_pending) {
        if (hart.env.gdb_watch_hit) {
          hart.cpu.trap_pending = false;
          hart.cpu.pending_trap = {};
          hit_watch = true;
          break;
        }

        const TrapCause trap = hart.cpu.pending_trap;
        hart.cpu.trap_pending = false;
        hart.cpu.pending_trap = {};
        DeliverTrapToHart(hart, trap, opts_.trace_trap, opts_.logger.get());
        break;
      }

      if (hart.cpu.exit_reason == static_cast<uint64_t>(JitExitReason::DIRECT_UNCHAINED) &&
          hart.cpu.exit_slot_addr != 0ULL) {
        if (hart.cpu.exec_budget <= 0 ||
            (callbacks_.safepoint_requested && callbacks_.safepoint_requested())) {
          break;
        }

        if (has_bps && breakpoints->contains(hart.cpu.next_pc)) {
          hit_bp = true;
          break;
        }

        if (hart.csrs.HasExecTriggerOnPage(hart.cpu.next_pc, hart.cpu.priv)) {
          continue;
        }

        void* const exit_slot = reinterpret_cast<void*>(hart.cpu.exit_slot_addr);

        auto target_res = ResolveTb(hart, hart.cpu.next_pc, breakpoints, hit_watch);
        if (!target_res.IsOk()) {
          return target_res.GetStatus();
        }
        CachedTb* const target_tb = target_res.Value();
        if (target_tb == nullptr) {
          break;
        }

        // Only `SAME_PAGE` direct chaining is allowed in shared SMP mode so
        // `FlushVaddr()` stays 100% lock-free per hart with zero cross-process
        // `satp` aliasing hazards. Probe the hart-private `edge_hot_` table
        // FIRST so cold edges and already-classified cross-page edges never
        // acquire `SharedTbStore::mu_` via `LookupPatchOwner()`.
        if (shared_store_.FlushGen() == flush_gen && local_vaddr_.VaddrFlushCount() == vflush_gen &&
            shared_store_.PageInvalidationGen() == page_inv_gen) {
          constexpr uint32_t kEdgeNotChainable = ~uint32_t{0};
          const uintptr_t slot_val = reinterpret_cast<uintptr_t>(exit_slot);
          const uint64_t slot_mixed =
              static_cast<uint64_t>(slot_val) ^ (static_cast<uint64_t>(slot_val) >> 16);
          const size_t hot_idx =
              static_cast<size_t>(((slot_mixed * 0x9e3779b97f4a7c15ULL) >> 52) & kEdgeHotMask);
          auto& hot = edge_hot_[hot_idx];
          if (hot.slot_addr != slot_val || hot.flush_gen != flush_gen) {
            hot = {slot_val, flush_gen, vflush_gen, 1U};
          } else if (hot.hits != kEdgeNotChainable) {
            ++hot.hits;
            if (hot.hits >= 2U) {
              const auto [owner_tb, owner_slot] = shared_store_.LookupPatchOwner(exit_slot);
              if (owner_tb != nullptr &&
                  TbCache::ClassifyChain(*owner_tb, *target_tb) == TbCache::ChainKind::SAME_PAGE) {
                const Status chain_st =
                    shared_store_.ChainSamePage(*owner_tb, owner_slot, *target_tb, flush_gen);
                if (!chain_st.IsOk()) {
                  return chain_st;
                }
              } else {
                // Cross-page or disallowed edge: cache classification in this
                // flush epoch so subsequent executions stay 100% lock-free.
                hot.hits = kEdgeNotChainable;
              }
            }
          }
        }

        if (hart.cpu.exec_budget <= 0) {
          break;
        }
        if (shared_store_.FlushGen() == flush_gen && local_vaddr_.VaddrFlushCount() == vflush_gen &&
            shared_store_.PageInvalidationGen() == page_inv_gen && !target_tb->IsInvalidated() &&
            hart.cpu.pc == hart.cpu.next_pc) {
          next_tb = target_tb;
        }
        continue;
      }

      if (hart.cpu.exit_reason == static_cast<uint64_t>(JitExitReason::INDIRECT_MISS) &&
          hart.cpu.exec_budget > 0) {
        if (callbacks_.safepoint_requested && callbacks_.safepoint_requested()) {
          break;
        }
        if (has_bps && breakpoints->contains(hart.cpu.pc)) {
          hit_bp = true;
          break;
        }
        if (hart.csrs.HasExecTriggerOnPage(hart.cpu.pc, hart.cpu.priv)) {
          continue;
        }

        auto target_res = ResolveTb(hart, hart.cpu.pc, breakpoints, hit_watch);
        if (!target_res.IsOk()) {
          return target_res.GetStatus();
        }
        CachedTb* const target_tb = target_res.Value();
        if (target_tb == nullptr) {
          break;
        }

        local_vaddr_.UpdateJumpCache(hart.cpu.pc, *target_tb);
        if (hart.cpu.exec_budget > 0 && !target_tb->IsInvalidated()) {
          next_tb = target_tb;
        }
        continue;
      }

      // `BudgetExpired` (including serializing helpers that set `exec_budget = 0`).
      break;
    }

    return SliceOutcome{
        .hit_breakpoint = hit_bp,
        .hit_watchpoint = hit_watch,
        .max_expected_insns = slice_budget + hart.translator.MaxTbInsns(),
    };
  }

  void StepOne(HartContext& hart, const std::unordered_set<Addr>* breakpoints) override {
    (void)RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U);
  }

  void InvalidatePhysPage(HartContext& /*hart*/, Addr /*page_base*/) override {
    // `SharedTbStore::InvalidatePhysPage()` already ran once globally inside
    // `SmpCoordinator::BroadcastCodePageWrite()`; each hart only needs to flush
    // its private lock-free `LocalVaddrCache`.
    local_vaddr_.FlushAll();
  }

  void FlushAll(HartContext& /*hart*/) override {
    local_vaddr_.FlushAll();
    seen_flush_gen_ = shared_store_.FlushGen();
  }

  void FlushVaddr(HartContext& /*hart*/) override { local_vaddr_.FlushAll(); }

  void SyncPriv(HartContext& hart, PrivMode priv) override {
    local_vaddr_.SetActivePriv(priv);
    hart.cpu.jump_cache_ptr = local_vaddr_.JumpCacheData();
  }

 private:
  bool SyncSharedFlushGen() noexcept {
    const uint64_t current = shared_store_.FlushGen();
    if (seen_flush_gen_ != current) {
      local_vaddr_.FlushAll();
      seen_flush_gen_ = current;
      return true;
    }
    return false;
  }

  Result<CachedTb*> ResolveTb(HartContext& hart, Addr pc,
                              const std::unordered_set<Addr>* breakpoints, bool& hit_watch_out) {
    hit_watch_out = false;

    if (hart.has_pending_smc.load(std::memory_order_acquire) && callbacks_.drain_pending_smc) {
      callbacks_.drain_pending_smc(hart);
    }
    (void)SyncSharedFlushGen();

    if (CachedTb* hit = local_vaddr_.LookupVaddr(pc)) {
      return hit;
    }

    if ((pc & ~isa_.IalignMask()) != 0ULL) {
      DeliverTrapToHart(hart,
                        TrapCause::Exception(ExceptionCode::INSTRUCTION_ADDRESS_MISALIGNED, pc),
                        opts_.trace_trap, opts_.logger.get());
      return static_cast<CachedTb*>(nullptr);
    }

    const bool has_bps = (breakpoints != nullptr && !breakpoints->empty());
    const auto* bps = has_bps ? breakpoints : nullptr;

    for (;;) {
      if (callbacks_.should_stop && callbacks_.should_stop()) {
        return static_cast<CachedTb*>(nullptr);
      }

      if (hart.has_pending_smc.load(std::memory_order_acquire) && callbacks_.drain_pending_smc) {
        callbacks_.drain_pending_smc(hart);
      }
      (void)SyncSharedFlushGen();

      const TranslateResult tr = hart.mmu.Translate(hart.cpu, hart.csrs, pc, AccessType::FETCH, 2U);
      if (!tr.ok) {
        DeliverTrapToHart(hart, tr.fault, opts_.trace_trap, opts_.logger.get());
        return static_cast<CachedTb*>(nullptr);
      }

      if (!bus_.IsPhysMapped(tr.paddr, 2)) {
        DeliverTrapToHart(hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc),
                          opts_.trace_trap, opts_.logger.get());
        return static_cast<CachedTb*>(nullptr);
      }

      // CRITICAL SMP ORDERING: mark this hart's own code-page bit on `tr.paddr`
      // (and `straddle_paddr2` for `0x...FFE` 32-bit straddles) BEFORE probing
      // `SharedTbStore::LookupPhys` or snapshotting `(FlushGen, SmcWriteSeq)`.
      // This guarantees that even on a shared `LookupPhys` hit (compiled by a
      // sibling hart), a future SMC write will see this hart's bit in
      // `CodePageHartMask()` and flush this hart's `LocalVaddrCache`.
      if (callbacks_.mark_code_page) {
        callbacks_.mark_code_page(hart, tr.paddr);
      }

      std::optional<Addr> straddle_paddr2;
      if ((pc & kPageMask) == kStraddlePageOffset) {
        uint64_t lo16 = 0;
        if (!bus_.ReadPhys(tr.paddr, 2, lo16)) {
          DeliverTrapToHart(hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc),
                            opts_.trace_trap, opts_.logger.get());
          return static_cast<CachedTb*>(nullptr);
        }
        if ((lo16 & 0x3ULL) == 0x3ULL) {
          const TranslateResult tr2 =
              hart.mmu.Translate(hart.cpu, hart.csrs, pc + 2ULL, AccessType::FETCH, 2U);
          if (!tr2.ok) {
            DeliverTrapToHart(hart, tr2.fault, opts_.trace_trap, opts_.logger.get());
            return static_cast<CachedTb*>(nullptr);
          }
          if (!bus_.IsPhysMapped(tr2.paddr, 2)) {
            DeliverTrapToHart(
                hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc + 2ULL),
                opts_.trace_trap, opts_.logger.get());
            return static_cast<CachedTb*>(nullptr);
          }
          straddle_paddr2 = tr2.paddr;
          if (callbacks_.mark_code_page) {
            callbacks_.mark_code_page(hart, *straddle_paddr2);
          }
        }
      }

      // Sub-page PMP execute boundary: never look up or insert into the shared
      // TB store (PMP is per-hart and `SAME_PAGE` chains assume uniform page
      // execute rights). Fall back to single-instruction IR interpretation.
      const bool pmp_exec_uniform =
          hart.csrs.CheckPmpPageUniform(tr.paddr, hart.cpu.priv, csr::kPmpX) &&
          (!straddle_paddr2.has_value() ||
           hart.csrs.CheckPmpPageUniform(*straddle_paddr2, hart.cpu.priv, csr::kPmpX));
      if (!pmp_exec_uniform) {
        hart.cpu.pc = pc;
        // Propagate any pre-access watchpoint hit out to `RunSlice` so sub-page
        // PMP fallback blocks never silently drop watchpoints or livelock.
        hit_watch_out = RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U);
        return static_cast<CachedTb*>(nullptr);
      }

      // Capture `(FlushGen, SmcWriteSeq)` BEFORE inspecting guest bytes or
      // probing `SharedTbStore` so any concurrent SMC write or `FlushAll()`
      // rejects stale code in `EmitAndInsert()`.
      const uint64_t expected_flush_gen = shared_store_.FlushGen();
      const uint64_t expected_smc_seq = shared_store_.SmcWriteSeq();

      const bool allow_pcrel = !has_bps && (hart.cpu.priv == PrivMode::USER) &&
                               ((hart.csrs.Satp() >> csr::kSatpModeShift) != 0ULL);
      const TbSpecFlags spec = TbSpecFlags::Capture(hart.csrs, hart.cpu, pc, allow_pcrel);
      const SharedTbKey shared_key{TbKey{tr.paddr, hart.cpu.priv, spec.ToRaw()},
                                   straddle_paddr2.value_or(kInvalidPhysPage)};

      // Fast shared hit: reuse code compiled by any hart with zero translation
      // or codegen overhead.
      if (CachedTb* const phys_hit = shared_store_.LookupPhys(shared_key, pc, spec.pcrel)) {
        local_vaddr_.BindVaddr(pc, *phys_hit);
        return phys_hit;
      }

      // Lock-free parallel compilation into this hart's private backend buffer.
      IrBlock block =
          hart.translator.TranslateBlock(hart.cpu, hart.csrs, hart.mmu, pc, bps, 0U, spec);
      if (opts_.dump_ir && opts_.logger != nullptr) {
        opts_.logger->info("[ir] hart={} pc=0x{:x}\n{}", hart.hart_id, pc, PrintIr(block));
      }

      auto prep_res = backend_->CompileToBuffer(block);
      if (!prep_res.IsOk()) {
        return prep_res.GetStatus();
      }
      const PreparedTb& prepared = prep_res.Value();

      const EmitResult emit_res =
          shared_store_.EmitAndInsert(shared_key, prepared, expected_flush_gen, expected_smc_seq);

      if (emit_res.status == EmitStatus::INSERTED) {
        ++hart.stats.tbs_compiled;
        if (opts_.dump_asm && opts_.logger != nullptr) {
          auto asm_res = Disassembler::DisassembleHost(
              backend_->Arch(), static_cast<const uint8_t*>(emit_res.tb->code.entry),
              emit_res.tb->code.code_size, reinterpret_cast<uint64_t>(emit_res.tb->code.entry));
          if (!asm_res.IsOk()) {
            return asm_res.GetStatus();
          }
          opts_.logger->info("[asm] hart={} pc=0x{:x}\n{}", hart.hart_id, pc, asm_res.Value());
        }
        local_vaddr_.BindVaddr(pc, *emit_res.tb);
        return emit_res.tb;
      }

      if (emit_res.status == EmitStatus::HIT_EXISTING) {
        local_vaddr_.BindVaddr(pc, *emit_res.tb);
        return emit_res.tb;
      }

      if (emit_res.status == EmitStatus::RETRY_STALE) {
        continue;
      }

      // `EmitStatus::CACHE_FULL`: fail fast if even an empty shared `CodeCache`
      // cannot fit this single TB; otherwise coordinate a global safepoint reset
      // and retry with freshly marked code pages.
      if (prepared.bytes.size() > shared_store_.CodeCacheCapacity() ||
          shared_store_.CodeCacheUsed() == 0U) {
        return Status::Error(
            ErrorCode::JIT_ERROR,
            "SharedJitExecutionEngine::ResolveTb: shared CodeCache too small for single TB");
      }

      if (callbacks_.request_shared_flush) {
        callbacks_.request_shared_flush(hart);
      }
      local_vaddr_.FlushAll();
      seen_flush_gen_ = shared_store_.FlushGen();
    }
  }

  const IsaConfig& isa_;
  AddressSpace& bus_;
  ExecutionOptions opts_;
  ExecutionCallbacks callbacks_;

  const JitTrampoline& trampoline_;
  SharedTbStore& shared_store_;
  std::unique_ptr<JitBackend> backend_;
  LocalVaddrCache local_vaddr_;
  std::array<EdgeHotEntry, kEdgeHotSize> edge_hot_{};
  uint64_t seen_flush_gen_ = 0;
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

Result<std::unique_ptr<SharedTbStore>> CreateSharedTbStore(size_t capacity_bytes, AddressSpace& bus,
                                                           const RuntimeHelperTable& helpers,
                                                           bool enable_inline_stats) {
  auto trampoline_res = GetSharedHostTrampoline();
  if (!trampoline_res.IsOk()) {
    return trampoline_res.GetStatus();
  }

  const size_t cache_bytes =
      (capacity_bytes > 0U) ? capacity_bytes : SharedTbStore::kDefaultCapacityBytes;
  auto cache_res = CodeCache::Create(cache_bytes);
  if (!cache_res.IsOk()) {
    return cache_res.GetStatus();
  }

  const JitBackendOptions backend_opts{
      .enable_inline_stats = enable_inline_stats,
      .verify_ir = false,
  };
  auto patch_backend_res = CreateHostJitBackend(*trampoline_res.Value(), helpers, backend_opts);
  if (!patch_backend_res.IsOk()) {
    return patch_backend_res.GetStatus();
  }

  return std::make_unique<SharedTbStore>(std::move(cache_res).Value(),
                                         std::move(patch_backend_res).Value(), bus);
}

Result<std::unique_ptr<ExecutionEngine>> CreateJitExecutionEngine(
    HartContext& hart, const IsaConfig& isa, AddressSpace& bus, const RuntimeHelperTable& helpers,
    ExecutionOptions opts, ExecutionCallbacks callbacks, SharedTbStore* shared_store) {
  auto trampoline_res = GetSharedHostTrampoline();
  if (!trampoline_res.IsOk()) {
    return trampoline_res.GetStatus();
  }
  const JitTrampoline& shared_trampoline = *trampoline_res.Value();

  const JitBackendOptions backend_opts{
      .enable_inline_stats = opts.enable_inline_stats,
      .verify_ir = false,
  };
  auto backend_res = CreateHostJitBackend(shared_trampoline, helpers, backend_opts);
  if (!backend_res.IsOk()) {
    return backend_res.GetStatus();
  }

  if (shared_store != nullptr) {
    auto engine = std::make_unique<SharedJitExecutionEngine>(
        shared_trampoline, *shared_store, std::move(backend_res).Value(), isa, bus, std::move(opts),
        std::move(callbacks));
    engine->BindInitialContext(hart);
    return std::unique_ptr<ExecutionEngine>(std::move(engine));
  }

  const size_t cache_bytes =
      (opts.code_cache_bytes > 0U) ? opts.code_cache_bytes : CodeCache::kDefaultCapacityBytes;
  auto cache_res = CodeCache::Create(cache_bytes);
  if (!cache_res.IsOk()) {
    return cache_res.GetStatus();
  }

  auto engine = std::make_unique<JitExecutionEngine>(
      shared_trampoline, std::move(cache_res).Value(), std::move(backend_res).Value(), isa, bus,
      &hart.stats, std::move(opts), std::move(callbacks));
  engine->BindInitialContext(hart);
  return std::unique_ptr<ExecutionEngine>(std::move(engine));
}

std::unique_ptr<ExecutionEngine> CreateIrInterpExecutionEngine(ExecutionOptions opts) {
  return std::make_unique<IrInterpExecutionEngine>(std::move(opts));
}

}  // namespace prism
