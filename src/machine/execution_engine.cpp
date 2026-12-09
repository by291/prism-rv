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
#include "jit/tb_types.hpp"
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
      return !cpu.HasPendingExit();
    };
    h.guest_store = [](CpuState& cpu, Addr vaddr, uint64_t val, MemWidth width, Addr pc,
                       uint16_t insns) -> bool {
      (void)HelperStoreSlow(&cpu, vaddr, val, PackMemArg(width, insns), pc);
      return !cpu.HasPendingExit();
    };
    h.cbo_zero = [](CpuState& cpu, Addr vaddr, uint16_t insns, Addr pc) -> bool {
      (void)HelperCboZero(&cpu, vaddr, insns, pc, 0);
      return !cpu.HasPendingExit();
    };
    return h;
  }();
  return kHooks;
}

// Translates and executes one flat-IR block on `hart`, checking any armed
// `Sdtrig` `execute=1` trigger BEFORE fetching/translating `pc` (RISC-V
// Privileged Spec Table 3.7 priority) and delivering any pending architectural
// trap via `DeliverTrapToHart`. Returns `true` if a host GDB watchpoint stopped
// the block (consuming `cpu.debug_exit_pending` without touching `trap_pending`
// or delivering a guest trap).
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

  if (hart.cpu.debug_exit_pending) {
    // Host GDB watchpoint fired pre-access: consume `debug_exit_pending`
    // cleanly so no caller observes an armed abort flag, leaving architectural
    // `trap_pending` and `pending_trap` untouched.
    hart.cpu.debug_exit_pending = false;
    return true;
  }

  if (hart.cpu.trap_pending) {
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

  Result<SliceOutcome> RunSlice(HartContext& hart, uint64_t slice_budget,
                                const std::unordered_set<Addr>* breakpoints) override {
    // Clamp single-block translation to `slice_budget` when bounded so
    // `--max-insns` never overshoots in `ir-interp` mode while keeping single-TB
    // responsiveness for timers, WFI, and debugger stops unchanged.
    uint32_t max_insns = hart.translator.MaxTbInsns();
    if (slice_budget > 0ULL && slice_budget < static_cast<uint64_t>(max_insns)) {
      max_insns = static_cast<uint32_t>(slice_budget);
    }

    // When an `Sdtrig` `execute=1` trigger covers the current 4 KiB page on
    // this hart, single-step instructions so every PC on the page is checked
    // against `MatchExecTrigger` before executing.
    if (hart.csrs.HasExecTriggerOnPage(hart.cpu.pc, hart.cpu.priv)) {
      max_insns = 1U;
    }

    const bool hit_watch = RunIrInterpBlock(hart, opts_, breakpoints, max_insns);
    return SliceOutcome{
        .hit_breakpoint = false,
        .hit_watchpoint = hit_watch,
        .max_expected_insns = max_insns,
    };
  }

  bool StepOne(HartContext& hart, const std::unordered_set<Addr>* breakpoints) override {
    return RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U);
  }

  void InvalidatePhysPage(HartContext& /*hart*/, Addr /*page_base*/) override {}
  void FlushAll(HartContext& /*hart*/) override {}
  void FlushVaddr(HartContext& /*hart*/) override {}
  void SyncPriv(HartContext& /*hart*/, PrivMode /*priv*/) override {}

 private:
  ExecutionOptions opts_;
};

// Direct-branch hotness filter entry shared by both single-hart and SMP JIT
// policies so cold one-shot edges never pay W^X toggles or lock contention.
struct EdgeHotEntry {
  uintptr_t slot_addr = 0;
  uint64_t flush_gen = 0;
  uint64_t vflush_gen = 0;
  uint32_t hits = 0;
};

constexpr size_t kEdgeHotSize = 4096;
constexpr size_t kEdgeHotMask = kEdgeHotSize - 1U;

// Byte-granular avalanche hash so 1-byte aligned x86_64 patch slots distribute
// uniformly across `edge_hot_`.
size_t EdgeHotIndex(uintptr_t slot_val) noexcept {
  const uint64_t slot_mixed =
      static_cast<uint64_t>(slot_val) ^ (static_cast<uint64_t>(slot_val) >> 16);
  return static_cast<size_t>(((slot_mixed * 0x9e3779b97f4a7c15ULL) >> 52) & kEdgeHotMask);
}

// Coherent snapshot of cache invalidation epochs captured around
// `trampoline_.Enter(...)` so direct chaining and `next_tb` handoff never act
// on stale `CachedTb*` pointers after a flush, `sfence.vma`, or SMC shootdown.
struct EpochSnapshot {
  uint64_t flush_gen = 0;
  uint64_t vflush_gen = 0;
  uint64_t page_inv_gen = 0;

  bool operator==(const EpochSnapshot&) const noexcept = default;
};

// Immutable bundle of per-call resolution dependencies passed to
// `ResolveTbFrontend(...)` and `StorePolicy::ResolveMiss(...)`.
struct TbResolveContext {
  HartContext& hart;
  JitBackend& backend;
  const IsaConfig& isa;
  AddressSpace& bus;
  const ExecutionOptions& opts;
  const ExecutionCallbacks& callbacks;
  const std::unordered_set<Addr>* breakpoints;

  [[nodiscard]] const std::unordered_set<Addr>* ActiveBreakpoints() const noexcept {
    return (breakpoints != nullptr && !breakpoints->empty()) ? breakpoints : nullptr;
  }
};

// Optionally disassembles and logs a newly materialized host TB when
// `--dump-asm` is enabled.
Status MaybeDumpHostAsm(const TbResolveContext& ctx, Addr pc, const CompiledTb& compiled) {
  if (!ctx.opts.dump_asm || ctx.opts.logger == nullptr) {
    return Status::Ok();
  }

  auto asm_res =
      Disassembler::DisassembleHost(ctx.backend.Arch(), static_cast<const uint8_t*>(compiled.entry),
                                    compiled.code_size, reinterpret_cast<uint64_t>(compiled.entry));
  if (!asm_res.IsOk()) {
    return asm_res.GetStatus();
  }

  ctx.opts.logger->info("[asm] hart={} pc=0x{:x}\n{}", ctx.hart.hart_id, pc, asm_res.Value());
  return Status::Ok();
}

// Output of `ResolveTbFrontend(...)` shared by both private and shared JIT
// policies on a virtual-address cache miss.
struct ResolvedTbFrontend {
  enum class Outcome : uint8_t {
    READY = 0,                 // Physical address(es), `TbKey`, and `spec` ready.
    TRAP_DELIVERED = 1,        // Alignment or fetch fault already delivered to `hart`.
    PMP_SUBPAGE_FALLBACK = 2,  // Sub-page PMP execute boundary; single-step via IR.
  };

  Outcome outcome = Outcome::TRAP_DELIVERED;
  Addr paddr = 0;
  std::optional<Addr> straddle_paddr2;
  TbSpecFlags spec{};
  TbKey key{};
  bool is_straddle = false;
};

// Runs the shared architectural TB-resolution frontend for a vaddr-cache miss:
//   1. Checks IALIGN and translates `pc` via `hart.mmu.Translate(..., FETCH)`.
//   2. Validates `bus.IsPhysMapped(tr.paddr, 2)`.
//   3. Marks code page(s) in strict SMP order before inspecting `lo16` at
//      `0x...FFE` (or unconditionally before lookup when `mark_before_lookup`
//      is true for `SharedTbPolicy` / post-flush re-marking).
//   4. Detects 32-bit `0x...FFE` page-straddling instructions, validates
//      `pc + 2`, and marks the second physical page.
//   5. Checks uniform 4 KiB PMP execute permissions (`PMP_SUBPAGE_FALLBACK` on
//      sub-page granularity).
//   6. Captures `TbSpecFlags` with `allow_pcrel` gated to non-breakpoint paged
//      U-mode (preserving cross-page direct chaining in S/M and bare mode) and
//      builds the unified `TbKey` including `phys_page1`.
ResolvedTbFrontend ResolveTbFrontend(const TbResolveContext& ctx, Addr pc,
                                     bool mark_before_lookup) {
  HartContext& hart = ctx.hart;
  if ((pc & ~ctx.isa.IalignMask()) != 0ULL) {
    DeliverTrapToHart(hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ADDRESS_MISALIGNED, pc),
                      ctx.opts.trace_trap, ctx.opts.logger.get());
    return {};
  }

  const TranslateResult tr = hart.mmu.Translate(hart.cpu, hart.csrs, pc, AccessType::FETCH, 2U);
  if (!tr.ok) {
    DeliverTrapToHart(hart, tr.fault, ctx.opts.trace_trap, ctx.opts.logger.get());
    return {};
  }

  if (!ctx.bus.IsPhysMapped(tr.paddr, 2)) {
    DeliverTrapToHart(hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc),
                      ctx.opts.trace_trap, ctx.opts.logger.get());
    return {};
  }

  const bool at_straddle_offset = TbSpecFlags::IsStraddlePc(pc);

  // CRITICAL SMP ORDERING:
  // - For `0x...FFE` starts, mark `tr.paddr` (and shoot down remote
  //   `write_tag`s) BEFORE reading `lo16` so a remote hart cannot concurrently
  //   turn a 16-bit RVC at `0x...FFE` into a 32-bit straddling instruction whose
  //   second page escapes SMC tracking.
  // - When `mark_before_lookup` is true (`SharedTbPolicy` and post-flush
  //   re-resolution), mark `tr.paddr` unconditionally BEFORE probing
  //   `SharedTbStore::LookupPhys` or snapshotting `(FlushGen, SmcWriteSeq)` so
  //   even a shared physical-cache hit records this hart's bit in
  //   `CodePageHartMask()`.
  if ((mark_before_lookup || at_straddle_offset) && ctx.callbacks.mark_code_page) {
    ctx.callbacks.mark_code_page(hart, tr.paddr);
  }

  std::optional<Addr> straddle_paddr2;
  if (at_straddle_offset) {
    uint64_t lo16 = 0;
    if (!ctx.bus.ReadPhys(tr.paddr, 2, lo16)) {
      DeliverTrapToHart(hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc),
                        ctx.opts.trace_trap, ctx.opts.logger.get());
      return {};
    }

    if ((lo16 & 0x3ULL) == 0x3ULL) {
      const TranslateResult tr2 =
          hart.mmu.Translate(hart.cpu, hart.csrs, pc + 2ULL, AccessType::FETCH, 2U);
      if (!tr2.ok) {
        DeliverTrapToHart(hart, tr2.fault, ctx.opts.trace_trap, ctx.opts.logger.get());
        return {};
      }
      if (!ctx.bus.IsPhysMapped(tr2.paddr, 2)) {
        DeliverTrapToHart(hart,
                          TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc + 2ULL),
                          ctx.opts.trace_trap, ctx.opts.logger.get());
        return {};
      }

      straddle_paddr2 = tr2.paddr;
      if (ctx.callbacks.mark_code_page) {
        ctx.callbacks.mark_code_page(hart, *straddle_paddr2);
      }
    }
  }

  // Sub-page PMP execute boundary: if a PMP boundary splits this 4 KiB code
  // page (or the second page of a `0x...FFE` straddle), execute a single
  // instruction via the IR interpreter (which validates every 2-byte parcel
  // via `FetchNoTrap`) without caching or chaining TBs.
  const bool pmp_exec_uniform =
      hart.csrs.CheckPmpPageUniform(tr.paddr, hart.cpu.priv, csr::kPmpX) &&
      (!straddle_paddr2.has_value() ||
       hart.csrs.CheckPmpPageUniform(*straddle_paddr2, hart.cpu.priv, csr::kPmpX));
  if (!pmp_exec_uniform) {
    return ResolvedTbFrontend{.outcome = ResolvedTbFrontend::Outcome::PMP_SUBPAGE_FALLBACK};
  }

  // Enable VA-page-independent `pcrel` TBs only in paged user mode with no
  // active breakpoints so kernel/supervisor/machine and bare-metal code retain
  // full cross-page direct chaining.
  const bool has_bps = (ctx.ActiveBreakpoints() != nullptr);
  const bool allow_pcrel = !has_bps && (hart.cpu.priv == PrivMode::USER) &&
                           ((hart.csrs.Satp() >> csr::kSatpModeShift) != 0ULL);
  const TbSpecFlags spec = TbSpecFlags::Capture(hart.csrs, hart.cpu, pc, allow_pcrel);
  const TbKey key{tr.paddr, hart.cpu.priv, spec.ToRaw(),
                  straddle_paddr2.value_or(kInvalidPhysPage)};

  return ResolvedTbFrontend{
      .outcome = ResolvedTbFrontend::Outcome::READY,
      .paddr = tr.paddr,
      .straddle_paddr2 = straddle_paddr2,
      .spec = spec,
      .key = key,
      .is_straddle = at_straddle_offset,
  };
}

// Executes a single instruction via the IR interpreter when `ResolveTbFrontend`
// reports a sub-page PMP execute boundary, propagating any pre-access GDB
// watchpoint hit back to `RunSlice`.
void HandlePmpSubpageFallback(const TbResolveContext& ctx, Addr pc, bool& hit_watch_out) {
  ctx.hart.cpu.pc = pc;
  hit_watch_out = RunIrInterpBlock(ctx.hart, ctx.opts, ctx.breakpoints, /*max_insns_override=*/1U);
}

// Single-hart (private `CodeCache` + `TbCache`) store policy for
// `JitExecutionEngine<PrivateTbPolicy>`. Zero locks, zero virtual dispatch,
// supports both `SAME_PAGE` (threshold 2) and `CROSS_PAGE` (threshold 4)
// direct chaining.
class PrivateTbPolicy {
 public:
  static constexpr bool kAbortOnSafepoint = false;

  PrivateTbPolicy(JitBackend& backend, CodeCache cache, ExecStats* stats)
      : code_cache_(std::move(cache)), tb_cache_(code_cache_, backend, stats) {}

  bool SyncBeforeHop() noexcept { return false; }
  void SyncBeforeResolve(HartContext& /*hart*/, const ExecutionCallbacks& /*callbacks*/) noexcept {}
  CachedTb* LookupVaddr(Addr pc) noexcept { return tb_cache_.LookupVaddr(pc); }
  void UpdateJumpCache(Addr pc, const CachedTb& tb) noexcept { tb_cache_.UpdateJumpCache(pc, tb); }
  void SetActivePriv(PrivMode priv) noexcept { tb_cache_.SetActivePriv(priv); }
  JumpCacheEntry* JumpCacheData() noexcept { return tb_cache_.JumpCacheData(); }
  void OnInvalidatePhysPage(Addr page_base) { (void)tb_cache_.InvalidatePhysPage(page_base); }
  void OnFlushAll() { tb_cache_.FlushAll(); }
  void OnFlushVaddr() { tb_cache_.FlushVaddrCache(); }

  EpochSnapshot CaptureEpoch() const noexcept {
    return EpochSnapshot{
        .flush_gen = tb_cache_.FlushCount(),
        .vflush_gen = tb_cache_.VaddrFlushCount(),
        .page_inv_gen = tb_cache_.PageInvalidationCount(),
    };
  }

  Result<CachedTb*> ResolveMiss(const TbResolveContext& ctx, Addr pc, bool& hit_watch_out) {
    HartContext& hart = ctx.hart;
    const auto* bps = ctx.ActiveBreakpoints();

    ResolvedTbFrontend fe = ResolveTbFrontend(ctx, pc, /*mark_before_lookup=*/false);
    if (fe.outcome == ResolvedTbFrontend::Outcome::TRAP_DELIVERED) {
      return static_cast<CachedTb*>(nullptr);
    }
    if (fe.outcome == ResolvedTbFrontend::Outcome::PMP_SUBPAGE_FALLBACK) {
      HandlePmpSubpageFallback(ctx, pc, hit_watch_out);
      return static_cast<CachedTb*>(nullptr);
    }

    if (CachedTb* phys_hit = tb_cache_.LookupPhys(fe.key)) {
      if (fe.spec.pcrel || phys_hit->code.start_pc == pc) {
        tb_cache_.BindVaddr(pc, *phys_hit);
        return phys_hit;
      }
    }

    // Non-straddle starts defer `mark_code_page` until a physical-cache miss
    // (`0x...FFE` straddles were already marked inside `ResolveTbFrontend`).
    if (!fe.is_straddle && ctx.callbacks.mark_code_page) {
      ctx.callbacks.mark_code_page(hart, fe.paddr);
    }

    IrBlock block =
        hart.translator.TranslateBlock(hart.cpu, hart.csrs, hart.mmu, pc, bps, 0U, fe.spec);
    if (ctx.opts.dump_ir && ctx.opts.logger != nullptr) {
      ctx.opts.logger->info("[ir] hart={} pc=0x{:x}\n{}", hart.hart_id, pc, PrintIr(block));
    }

    auto compiled_res = ctx.backend.Compile(block, code_cache_);
    if (!compiled_res.IsOk()) {
      return compiled_res.GetStatus();
    }
    CompiledTb compiled = compiled_res.Value();

    if (compiled.entry == nullptr) {
      // `CodeCache` is full: flushing clears this hart's code-page bits, so we
      // MUST re-run `ResolveTbFrontend(..., mark_before_lookup=true)` to
      // re-mark the page(s) (and refresh any `0x...FFE` straddle `phys_page1`)
      // and re-translate fresh IR rather than compiling stale pre-flush bytes.
      tb_cache_.FlushAll();
      if (ctx.callbacks.clear_all_code_pages) {
        ctx.callbacks.clear_all_code_pages(hart);
      }

      fe = ResolveTbFrontend(ctx, pc, /*mark_before_lookup=*/true);
      if (fe.outcome == ResolvedTbFrontend::Outcome::TRAP_DELIVERED) {
        return static_cast<CachedTb*>(nullptr);
      }
      if (fe.outcome == ResolvedTbFrontend::Outcome::PMP_SUBPAGE_FALLBACK) {
        HandlePmpSubpageFallback(ctx, pc, hit_watch_out);
        return static_cast<CachedTb*>(nullptr);
      }

      block = hart.translator.TranslateBlock(hart.cpu, hart.csrs, hart.mmu, pc, bps, 0U, fe.spec);
      compiled_res = ctx.backend.Compile(block, code_cache_);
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
    const Status asm_st = MaybeDumpHostAsm(ctx, pc, compiled);
    if (!asm_st.IsOk()) {
      return asm_st;
    }

    return tb_cache_.Insert(fe.key, pc, compiled);
  }

  Status TryChainEdge(void* exit_slot, const CachedTb& target_tb, const EpochSnapshot& saved_epoch,
                      std::array<EdgeHotEntry, kEdgeHotSize>& edge_hot) {
    const auto [owner_tb, owner_slot] = tb_cache_.LookupPatchOwner(exit_slot);
    if (owner_tb == nullptr) {
      return Status::Ok();
    }

    const TbChainKind chain_kind = ClassifyTbChain(*owner_tb, target_tb);
    if (chain_kind == TbChainKind::DISALLOWED) {
      return Status::Ok();
    }

    // Defer direct-branch patching so one-shot cold edges during boot never pay
    // W^X toggles, I-cache invalidation, and patch-graph bookkeeping overhead.
    // Same-page edges chain on hit >= 2; cross-page edges chain on hit >= 4
    // within the same vaddr epoch.
    const bool cross_page = (chain_kind == TbChainKind::CROSS_PAGE);
    const uintptr_t slot_val = reinterpret_cast<uintptr_t>(exit_slot);
    auto& hot = edge_hot[EdgeHotIndex(slot_val)];
    const bool epoch_match = (hot.slot_addr == slot_val && hot.flush_gen == saved_epoch.flush_gen &&
                              (!cross_page || hot.vflush_gen == saved_epoch.vflush_gen));
    if (epoch_match) {
      ++hot.hits;
    } else {
      hot = {slot_val, saved_epoch.flush_gen, saved_epoch.vflush_gen, 1U};
    }

    const uint32_t threshold = cross_page ? 4U : 2U;
    if (hot.hits >= threshold) {
      return tb_cache_.Chain(*owner_tb, owner_slot, target_tb);
    }
    return Status::Ok();
  }

 private:
  CodeCache code_cache_;
  TbCache tb_cache_;
};

// Multi-hart (`--smp > 1`) store policy backed by a machine-wide thread-safe
// `SharedTbStore` and a hart-private lock-free 3-bank `LocalVaddrCache`.
// Compiles new TBs into thread-private scratch outside shared locks, permits
// atomic `SAME_PAGE` direct chaining only, and cooperates with global safepoint
// flushes on `CodeCache` exhaustion.
class SharedTbPolicy {
 public:
  static constexpr bool kAbortOnSafepoint = true;

  SharedTbPolicy(JitBackend& /*backend*/, SharedTbStore& shared_store)
      : shared_store_(shared_store), seen_flush_gen_(shared_store.FlushGen()) {}

  // Synchronizes this hart's private `LocalVaddrCache` whenever a global
  // `SharedTbStore::FlushAll()` advanced `FlushGen()`.
  bool SyncBeforeHop() noexcept {
    const uint64_t current = shared_store_.FlushGen();
    if (seen_flush_gen_ != current) {
      local_vaddr_.FlushAll();
      seen_flush_gen_ = current;
      return true;
    }
    return false;
  }

  void SyncBeforeResolve(HartContext& hart, const ExecutionCallbacks& callbacks) {
    if (hart.has_pending_smc.load(std::memory_order_acquire) && callbacks.drain_pending_smc) {
      callbacks.drain_pending_smc(hart);
    }
    (void)SyncBeforeHop();
  }

  CachedTb* LookupVaddr(Addr pc) noexcept { return local_vaddr_.LookupVaddr(pc); }
  void UpdateJumpCache(Addr pc, const CachedTb& tb) noexcept {
    local_vaddr_.UpdateJumpCache(pc, tb);
  }
  void SetActivePriv(PrivMode priv) noexcept { local_vaddr_.SetActivePriv(priv); }
  JumpCacheEntry* JumpCacheData() noexcept { return local_vaddr_.JumpCacheData(); }
  void OnFlushVaddr() { local_vaddr_.FlushAll(); }

  void OnInvalidatePhysPage(Addr /*page_base*/) {
    // `SharedTbStore::InvalidatePhysPage()` already ran once globally inside
    // `SmpCoordinator::BroadcastCodePageWrite()`; each hart only needs to flush
    // its private lock-free `LocalVaddrCache`.
    local_vaddr_.FlushAll();
  }

  void OnFlushAll() {
    local_vaddr_.FlushAll();
    seen_flush_gen_ = shared_store_.FlushGen();
  }

  EpochSnapshot CaptureEpoch() const noexcept {
    return EpochSnapshot{
        .flush_gen = shared_store_.FlushGen(),
        .vflush_gen = local_vaddr_.VaddrFlushCount(),
        .page_inv_gen = shared_store_.PageInvalidationGen(),
    };
  }

  Result<CachedTb*> ResolveMiss(const TbResolveContext& ctx, Addr pc, bool& hit_watch_out) {
    HartContext& hart = ctx.hart;
    const auto* bps = ctx.ActiveBreakpoints();

    for (;;) {
      if (ctx.callbacks.should_stop && ctx.callbacks.should_stop()) {
        return static_cast<CachedTb*>(nullptr);
      }

      SyncBeforeResolve(hart, ctx.callbacks);

      const ResolvedTbFrontend fe = ResolveTbFrontend(ctx, pc, /*mark_before_lookup=*/true);
      if (fe.outcome == ResolvedTbFrontend::Outcome::TRAP_DELIVERED) {
        return static_cast<CachedTb*>(nullptr);
      }
      if (fe.outcome == ResolvedTbFrontend::Outcome::PMP_SUBPAGE_FALLBACK) {
        HandlePmpSubpageFallback(ctx, pc, hit_watch_out);
        return static_cast<CachedTb*>(nullptr);
      }

      // Capture `(FlushGen, SmcWriteSeq)` AFTER marking this hart's code-page
      // bit(s) inside `ResolveTbFrontend` and BEFORE probing `SharedTbStore` or
      // translating guest bytes so any concurrent SMC write or `FlushAll()`
      // rejects stale code in `EmitAndInsert()`.
      const uint64_t expected_flush_gen = shared_store_.FlushGen();
      const uint64_t expected_smc_seq = shared_store_.SmcWriteSeq();

      // Fast shared hit: reuse code compiled by any hart with zero translation
      // or codegen overhead.
      if (CachedTb* const phys_hit = shared_store_.LookupPhys(fe.key, pc, fe.spec.pcrel)) {
        local_vaddr_.BindVaddr(pc, *phys_hit);
        return phys_hit;
      }

      // Lock-free parallel compilation into this hart's private backend buffer.
      IrBlock block =
          hart.translator.TranslateBlock(hart.cpu, hart.csrs, hart.mmu, pc, bps, 0U, fe.spec);
      if (ctx.opts.dump_ir && ctx.opts.logger != nullptr) {
        ctx.opts.logger->info("[ir] hart={} pc=0x{:x}\n{}", hart.hart_id, pc, PrintIr(block));
      }

      auto prep_res = ctx.backend.CompileToBuffer(block);
      if (!prep_res.IsOk()) {
        return prep_res.GetStatus();
      }
      const PreparedTb& prepared = prep_res.Value();

      const EmitResult emit_res =
          shared_store_.EmitAndInsert(fe.key, prepared, expected_flush_gen, expected_smc_seq);

      if (emit_res.status == EmitStatus::INSERTED) {
        ++hart.stats.tbs_compiled;
        const Status asm_st = MaybeDumpHostAsm(ctx, pc, emit_res.tb->code);
        if (!asm_st.IsOk()) {
          return asm_st;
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

      if (ctx.callbacks.request_shared_flush) {
        ctx.callbacks.request_shared_flush(hart);
      }
      local_vaddr_.FlushAll();
      seen_flush_gen_ = shared_store_.FlushGen();
    }
  }

  Status TryChainEdge(void* exit_slot, const CachedTb& target_tb, const EpochSnapshot& saved_epoch,
                      std::array<EdgeHotEntry, kEdgeHotSize>& edge_hot) {
    // Only `SAME_PAGE` direct chaining is allowed in shared SMP mode so
    // `FlushVaddr()` stays 100% lock-free per hart with zero cross-process
    // `satp` aliasing hazards. Probe the hart-private `edge_hot_` table FIRST
    // so cold edges and already-classified cross-page edges never acquire
    // `SharedTbStore::mu_` via `LookupPatchOwner()`.
    constexpr uint32_t kEdgeNotChainable = ~uint32_t{0};
    const uintptr_t slot_val = reinterpret_cast<uintptr_t>(exit_slot);
    auto& hot = edge_hot[EdgeHotIndex(slot_val)];
    if (hot.slot_addr != slot_val || hot.flush_gen != saved_epoch.flush_gen) {
      hot = {slot_val, saved_epoch.flush_gen, saved_epoch.vflush_gen, 1U};
      return Status::Ok();
    }

    if (hot.hits == kEdgeNotChainable) {
      return Status::Ok();
    }

    ++hot.hits;
    if (hot.hits < 2U) {
      return Status::Ok();
    }

    const auto [owner_tb, owner_slot] = shared_store_.LookupPatchOwner(exit_slot);
    if (owner_tb != nullptr && ClassifyTbChain(*owner_tb, target_tb) == TbChainKind::SAME_PAGE) {
      return shared_store_.ChainSamePage(*owner_tb, owner_slot, target_tb, saved_epoch.flush_gen);
    }

    // Cross-page or disallowed edge: cache classification in this flush epoch
    // so subsequent executions stay 100% lock-free.
    hot.hits = kEdgeNotChainable;
    return Status::Ok();
  }

 private:
  SharedTbStore& shared_store_;
  LocalVaddrCache local_vaddr_;
  uint64_t seen_flush_gen_ = 0;
};

// Host-agnostic compile-time policy-parameterized JIT execution engine.
// Instantiated with `PrivateTbPolicy` (single-hart) or `SharedTbPolicy`
// (`--smp > 1`) with zero virtual dispatch and zero runtime mode branching
// inside the 256-hop `RunSlice` hot loop.
template <typename StorePolicy>
class JitExecutionEngine final : public ExecutionEngine {
 public:
  template <typename... PolicyArgs>
  JitExecutionEngine(const JitTrampoline& trampoline, std::unique_ptr<JitBackend> backend,
                     const IsaConfig& isa, AddressSpace& bus, ExecutionOptions opts,
                     ExecutionCallbacks callbacks, PolicyArgs&&... policy_args)
      : isa_(isa),
        bus_(bus),
        opts_(std::move(opts)),
        callbacks_(std::move(callbacks)),
        trampoline_(trampoline),
        backend_(std::move(backend)),
        policy_(*backend_, std::forward<PolicyArgs>(policy_args)...) {}

  void BindInitialContext(HartContext& hart) noexcept {
    policy_.SetActivePriv(PrivMode::MACHINE);
    hart.cpu.jump_cache_ptr = policy_.JumpCacheData();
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

      if (policy_.SyncBeforeHop()) {
        next_tb = nullptr;
      }

      if (has_bps && breakpoints->contains(hart.cpu.pc)) {
        hit_bp = true;
        break;
      }

      // Per-hart page-scoped single-step fallback for active `Sdtrig`
      // `execute=1` triggers: guarantees exact pre-fetch Breakpoint Exception
      // matching (including NAPOT ranges) without polluting TB/Jump caches.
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

      const EpochSnapshot saved_epoch = policy_.CaptureEpoch();

      // Anchor PC-relative TBs on the current 4 KiB virtual page base before entry.
      hart.cpu.pc_page_base = hart.cpu.pc & ~kPageMask;
      const Status enter_st = trampoline_.Enter(hart.cpu, tb->code.entry);
      if (!enter_st.IsOk()) {
        return enter_st;
      }

      if (hart.cpu.debug_exit_pending) {
        hart.cpu.debug_exit_pending = false;
        hit_watch = true;
        break;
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
        // already exhausted (or a shared-store safepoint was requested) so
        // `max_insns`, `tohost`, and pending interrupts run before any
        // speculative fault can fire on `next_pc`.
        if (hart.cpu.exec_budget <= 0) {
          break;
        }
        if constexpr (StorePolicy::kAbortOnSafepoint) {
          if (callbacks_.safepoint_requested && callbacks_.safepoint_requested()) {
            break;
          }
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

        auto target_res = ResolveTb(hart, hart.cpu.next_pc, breakpoints, hit_watch);
        if (!target_res.IsOk()) {
          return target_res.GetStatus();
        }
        CachedTb* const target_tb = target_res.Value();
        if (target_tb == nullptr) {
          break;
        }

        // Guard against stale patch-owner addresses if `trampoline_.Enter` or
        // `ResolveTb` triggered a cache flush, vaddr flush, or page invalidation.
        if (policy_.CaptureEpoch() == saved_epoch) {
          const Status chain_st =
              policy_.TryChainEdge(exit_slot, *target_tb, saved_epoch, edge_hot_);
          if (!chain_st.IsOk()) {
            return chain_st;
          }
        }

        if (hart.cpu.exec_budget <= 0) {
          break;
        }
        if (policy_.CaptureEpoch() == saved_epoch && !target_tb->IsInvalidated() &&
            hart.cpu.pc == hart.cpu.next_pc) {
          next_tb = target_tb;
        }
        continue;
      }

      if (hart.cpu.exit_reason == static_cast<uint64_t>(JitExitReason::INDIRECT_MISS) &&
          hart.cpu.exec_budget > 0) {
        if constexpr (StorePolicy::kAbortOnSafepoint) {
          if (callbacks_.safepoint_requested && callbacks_.safepoint_requested()) {
            break;
          }
        }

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
        policy_.UpdateJumpCache(hart.cpu.pc, *target_tb);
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

  bool StepOne(HartContext& hart, const std::unordered_set<Addr>* breakpoints) override {
    return RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U);
  }

  void InvalidatePhysPage(HartContext& /*hart*/, Addr page_base) override {
    policy_.OnInvalidatePhysPage(page_base);
  }

  void FlushAll(HartContext& /*hart*/) override { policy_.OnFlushAll(); }

  void FlushVaddr(HartContext& /*hart*/) override { policy_.OnFlushVaddr(); }

  void SyncPriv(HartContext& hart, PrivMode priv) override {
    policy_.SetActivePriv(priv);
    hart.cpu.jump_cache_ptr = policy_.JumpCacheData();
  }

 private:
  Result<CachedTb*> ResolveTb(HartContext& hart, Addr pc,
                              const std::unordered_set<Addr>* breakpoints, bool& hit_watch_out) {
    hit_watch_out = false;

    policy_.SyncBeforeResolve(hart, callbacks_);

    if (CachedTb* hit = policy_.LookupVaddr(pc)) {
      return hit;
    }

    const TbResolveContext ctx{
        .hart = hart,
        .backend = *backend_,
        .isa = isa_,
        .bus = bus_,
        .opts = opts_,
        .callbacks = callbacks_,
        .breakpoints = breakpoints,
    };
    return policy_.ResolveMiss(ctx, pc, hit_watch_out);
  }

  const IsaConfig& isa_;
  AddressSpace& bus_;
  ExecutionOptions opts_;
  ExecutionCallbacks callbacks_;

  const JitTrampoline& trampoline_;
  std::unique_ptr<JitBackend> backend_;
  StorePolicy policy_;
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
    auto engine = std::make_unique<JitExecutionEngine<SharedTbPolicy>>(
        shared_trampoline, std::move(backend_res).Value(), isa, bus, std::move(opts),
        std::move(callbacks), *shared_store);
    engine->BindInitialContext(hart);
    return std::unique_ptr<ExecutionEngine>(std::move(engine));
  }

  const size_t cache_bytes =
      (opts.code_cache_bytes > 0U) ? opts.code_cache_bytes : CodeCache::kDefaultCapacityBytes;
  auto cache_res = CodeCache::Create(cache_bytes);
  if (!cache_res.IsOk()) {
    return cache_res.GetStatus();
  }

  auto engine = std::make_unique<JitExecutionEngine<PrivateTbPolicy>>(
      shared_trampoline, std::move(backend_res).Value(), isa, bus, std::move(opts),
      std::move(callbacks), std::move(cache_res).Value(), &hart.stats);
  engine->BindInitialContext(hart);
  return std::unique_ptr<ExecutionEngine>(std::move(engine));
}

std::unique_ptr<ExecutionEngine> CreateIrInterpExecutionEngine(ExecutionOptions opts) {
  return std::make_unique<IrInterpExecutionEngine>(std::move(opts));
}

}  // namespace prism
