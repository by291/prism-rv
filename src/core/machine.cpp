// =============================================================================
// core/machine.cpp — Full-System RISC-V Machine & Dispatcher Implementation
// =============================================================================

#include "core/machine.hpp"

#include <poll.h>
#include <signal.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include <fmt/format.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "core/trap.hpp"
#include "debug/disassembler.hpp"
#include "ir/ir_interpreter.hpp"
#include "ir/ir_printer.hpp"
#include "loader/elf_loader.hpp"

namespace prism {
namespace {

constexpr uint64_t kDefaultSliceBudget = 4096ULL;
constexpr uint64_t kHtifSliceBudget = 256ULL;
constexpr uint64_t kStdinPollInsnInterval = 65536ULL;
constexpr uint32_t kMaxJitHopsPerSlice = 256U;
constexpr uint64_t kStraddlePageOffset = kPageSize - 2ULL;

volatile std::sig_atomic_t g_sigint_received = 0;

void handle_sigint(int /*signum*/) noexcept {
    g_sigint_received = 1;
}

// RAII terminal guard disabling canonical line buffering & host echo ONLY when
// stdin is an interactive TTY, ensuring piped headless runs never fail ioctls.
class RawTerminalGuard {
public:
    explicit RawTerminalGuard(bool enable_stdin) {
        if (!enable_stdin || ::isatty(STDIN_FILENO) != 1) {
            return;
        }
        if (::tcgetattr(STDIN_FILENO, &orig_termios_) != 0) {
            return;
        }

        struct termios raw = orig_termios_;
        raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);
        raw.c_iflag &= ~static_cast<tcflag_t>(IXON);
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0) {
            return;
        }

        active_ = true;
        g_sigint_received = 0;

        struct sigaction sa{};
        sa.sa_handler = &handle_sigint;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        if (::sigaction(SIGINT, &sa, &prev_sigint_) == 0) {
            sigaction_installed_ = true;
        }
    }

    ~RawTerminalGuard() {
        if (sigaction_installed_) {
            ::sigaction(SIGINT, &prev_sigint_, nullptr);
        }
        if (active_) {
            ::tcsetattr(STDIN_FILENO, TCSANOW, &orig_termios_);
        }
    }

    RawTerminalGuard(const RawTerminalGuard&) = delete;
    RawTerminalGuard& operator=(const RawTerminalGuard&) = delete;

    bool active() const noexcept { return active_; }

private:
    struct termios orig_termios_{};
    struct sigaction prev_sigint_{};
    bool active_ = false;
    bool sigaction_installed_ = false;
};

void write_stdout_byte(uint8_t byte) {
    for (;;) {
        const ssize_t n = ::write(STDOUT_FILENO, &byte, 1);
        if (n >= 0 || errno != EINTR) {
            return;
        }
    }
}

size_t compute_dram_bytes(size_t ram_mb) {
    if (ram_mb == 0U) {
        throw std::invalid_argument("MachineConfig::ram_mb must be greater than 0");
    }
    constexpr size_t kBytesPerMb = 1024ULL * 1024ULL;
    if (ram_mb > std::numeric_limits<size_t>::max() / kBytesPerMb) {
        throw std::overflow_error("MachineConfig::ram_mb overflows host address space");
    }
    return ram_mb * kBytesPerMb;
}

uint32_t build_tb_flags(const CsrBank& csrs, Addr pc) noexcept {
    const uint32_t satp_active = ((csrs.satp() >> csr::kSatpModeShift) != 0ULL) ? 1U : 0U;
    const uint32_t straddle = ((pc & kPageMask) == kStraddlePageOffset) ? 2U : 0U;
    return satp_active | straddle;
}

}  // namespace

Machine::JitState::JitState(const RuntimeHelperTable& helpers, ExecStats* stats)
    : trampoline(),
      code_cache(),
      backend(trampoline, helpers),
      tb_cache(code_cache, backend, stats) {}

Machine::Machine(const MachineConfig& cfg)
    : cfg_(cfg),
      logger_(std::make_shared<spdlog::logger>(
          "prism-rv", std::make_shared<spdlog::sinks::stderr_color_sink_mt>())),
      isa_(IsaConfig::parse(cfg_.isa_str)),
      bus_(kDramBase, compute_dram_bytes(cfg_.ram_mb)),
      tlb_(),
      csrs_(isa_),
      helpers_(make_default_runtime_helpers()),
      translator_(isa_, helpers_),
      uart_(plic_, Uart16550::kDefaultIrq),
      virtio_blk_(bus_, plic_, VirtioBlk::kDefaultIrq,
                  [this](uint64_t /*paddr*/) {
                      flush_all_jit();
                      cpu_.exec_budget = 0;
                  }),
      mmu_(bus_, tlb_,
           [this](uint64_t /*paddr*/) {
               flush_all_jit();
               cpu_.exec_budget = 0;
           }),
      insns_per_tick_(std::max<uint64_t>(1ULL, cfg_.insns_per_tick)) {
    if (cfg_.kernel_path.empty()) {
        throw std::invalid_argument("MachineConfig::kernel_path must not be empty");
    }

    logger_->set_pattern("%v");
    configure_tracing();

    // Wire QEMU `virt` MMIO topology.
    bus_.register_mmio(Clint::kBaseAddr, Clint::kSize, &clint_);
    bus_.register_mmio(Plic::kBaseAddr, Plic::kSize, &plic_);
    bus_.register_mmio(Uart16550::kBaseAddr, Uart16550::kSize, &uart_);
    bus_.register_mmio(VirtioBlk::kBaseAddr, VirtioBlk::kSize, &virtio_blk_);

    if (cfg_.uart_tx_callback) {
        uart_.set_tx_callback(cfg_.uart_tx_callback);
    } else {
        uart_.set_tx_callback(&write_stdout_byte);
    }

    if (!cfg_.disk_path.empty() && !virtio_blk_.attach_image(cfg_.disk_path)) {
        throw std::runtime_error(
            fmt::format("Machine: failed to attach VirtIO disk image '{}'", cfg_.disk_path));
    }

    const LoadedElf loaded = load_elf64(cfg_.kernel_path, bus_);
    tohost_addr_ = loaded.tohost_addr;

    if (cfg_.exec_mode == MachineConfig::ExecMode::Jit) {
        jit_ = std::make_unique<JitState>(helpers_, &stats_);
        cpu_.jump_cache_ptr = jit_->tb_cache.jump_cache_data();
    }

    csrs_.set_mtime_source([this]() { return clint_.mtime(); });

    env_.csrs = &csrs_;
    env_.mmu = &mmu_;
    env_.tlb = &tlb_;
    env_.stats = &stats_;
    env_.on_flush_vaddr_cache = [this]() { flush_vaddr_jit(); };
    // All guest DRAM writes and VirtIO DMA touching compiled code pages eagerly
    // invalidate JIT caches via `on_code_page_write_`, so `fence.i` serializes
    // the TB (`exec_budget = 0`) without flushing `CodeCache` on every `userret`.

    cpu_.pc = loaded.entry_pc;
    cpu_.priv = PrivMode::Machine;
    cpu_.mhartid = 0;
    cpu_.tlb_ptr = tlb_.data();
    cpu_.machine_ptr = &env_;
}

Machine::~Machine() = default;

void Machine::configure_tracing() {
    if (cfg_.trace_channels.empty()) {
        return;
    }
    std::stringstream ss(cfg_.trace_channels);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token == "all") {
            trace_tb_ = true;
            trace_trap_ = true;
            trace_irq_ = true;
        } else if (token == "tb") {
            trace_tb_ = true;
        } else if (token == "trap") {
            trace_trap_ = true;
        } else if (token == "irq") {
            trace_irq_ = true;
        }
    }
}

void Machine::flush_all_jit() {
    if (jit_) {
        jit_->tb_cache.flush_all();
        jit_->patch_slot_owners.clear();
    }
    bus_.clear_all_code_pages();
}

void Machine::flush_vaddr_jit() {
    if (jit_) {
        jit_->tb_cache.flush_vaddr_cache();
    }
}

void Machine::advance_clint_from_retired(uint64_t max_expected_delta) {
    uint64_t delta = 0;
    if (cpu_.instret >= last_instret_ && (cpu_.instret - last_instret_) <= max_expected_delta) {
        delta = cpu_.instret - last_instret_;
    } else {
        // Guest wrote `minstret` explicitly during the previous slice; count the
        // instruction itself without letting `clint_` jump or underflow.
        delta = 1ULL;
    }
    last_instret_ = cpu_.instret;
    stats_.guest_insns += delta;

    const uint64_t total = tick_remainder_ + delta;
    const uint64_t ticks = total / insns_per_tick_;
    tick_remainder_ = total % insns_per_tick_;
    if (ticks > 0ULL) {
        clint_.advance_ticks(ticks);
    }
}

void Machine::sync_irq_lines() {
    csrs_.set_irq_bits(csr::kIrqMtip, clint_.mtip_pending());
    csrs_.set_irq_bits(csr::kIrqMsip, clint_.msip_pending());
    csrs_.set_irq_bits(csr::kIrqMeip, plic_.meip_pending());
    csrs_.set_irq_bits(csr::kIrqSeip, plic_.seip_pending());
}

bool Machine::deliver_pending_irq() {
    const auto irq = check_pending_interrupt(cpu_, csrs_);
    if (!irq.has_value()) {
        return false;
    }

    env_.wfi_requested = false;
    if (trace_irq_) {
        logger_->info("[irq] deliver code={} priv={} pc=0x{:x}", irq->code,
                      priv_mode_name(cpu_.priv), cpu_.pc);
    }
    take_trap(cpu_, csrs_, *irq);
    tlb_.flush_all();
    flush_vaddr_jit();
    return true;
}

bool Machine::poll_stdin(int timeout_ms, bool tty_active) {
    if (!cfg_.enable_stdin || stdin_eof_) {
        return false;
    }

    struct pollfd pfd{};
    pfd.fd = STDIN_FILENO;
    pfd.events = POLLIN;

    const int ready = ::poll(&pfd, 1, timeout_ms);
    if (ready <= 0) {
        return false;
    }

    if ((pfd.revents & (POLLERR | POLLNVAL)) != 0 && (pfd.revents & POLLIN) == 0) {
        stdin_eof_ = true;
        return false;
    }

    if ((pfd.revents & (POLLIN | POLLHUP)) == 0) {
        return false;
    }

    uint8_t buf[64];
    const ssize_t n = ::read(STDIN_FILENO, buf, sizeof(buf));
    if (n == 0) {
        stdin_eof_ = true;
        return false;
    }
    if (n < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
            return false;
        }
        stdin_eof_ = true;
        return false;
    }

    for (ssize_t i = 0; i < n; ++i) {
        const uint8_t b = buf[i];
        if (tty_active) {
            if (ctrl_a_pending_) {
                ctrl_a_pending_ = false;
                if (b == 'x' || b == 'X') {
                    return true;  // QEMU-style Ctrl-A x exits cleanly.
                }
                if (b == 0x01U) {
                    uart_.push_rx_byte(0x01U);
                    continue;
                }
                uart_.push_rx_byte(0x01U);
                uart_.push_rx_byte(b);
                continue;
            }
            if (b == 0x01U) {
                ctrl_a_pending_ = true;
                continue;
            }
        }
        uart_.push_rx_byte(b);
    }
    return false;
}

bool Machine::handle_wfi_idle(bool tty_active) {
    // Per RISC-V Privileged Spec §3.3.3, any locally-enabled interrupt wakes WFI
    // even when global `mstatus.MIE` / `sstatus.SIE` is cleared.
    if ((csrs_.effective_mip() & csrs_.mie()) != 0ULL) {
        env_.wfi_requested = false;
        return true;
    }

    uint64_t next_timer = std::numeric_limits<uint64_t>::max();
    const uint64_t now = clint_.mtime();
    if ((csrs_.mie() & csr::kIrqMtip) != 0ULL && clint_.mtimecmp() > now) {
        next_timer = std::min(next_timer, clint_.mtimecmp());
    }
    if (isa_.has(IsaExt::Sstc) && (csrs_.menvcfg() & csr::kMenvcfgStce) != 0ULL &&
        (csrs_.mie() & csr::kIrqStip) != 0ULL && csrs_.stimecmp() > now) {
        next_timer = std::min(next_timer, csrs_.stimecmp());
    }

    const bool can_poll_stdin = cfg_.enable_stdin && !stdin_eof_;
    if (!can_poll_stdin && next_timer == std::numeric_limits<uint64_t>::max()) {
        logger_->warn("WFI executed with no enabled timers or stdin source; halting");
        return false;
    }

    if (can_poll_stdin) {
        const int timeout_ms = (next_timer == std::numeric_limits<uint64_t>::max()) ? 20 : 2;
        if (poll_stdin(timeout_ms, tty_active)) {
            return false;
        }
        sync_irq_lines();
        if ((csrs_.effective_mip() & csrs_.mie()) != 0ULL) {
            env_.wfi_requested = false;
            return true;
        }
    }

    if (next_timer != std::numeric_limits<uint64_t>::max()) {
        const uint64_t cur = clint_.mtime();
        if (next_timer > cur) {
            clint_.advance_ticks(next_timer - cur);
        }
        env_.wfi_requested = false;
    }

    return true;
}

void Machine::raise_immediate_trap(const TrapCause& trap) {
    if (trace_trap_) {
        logger_->info("[trap] is_irq={} code={} tval=0x{:x} pc=0x{:x} priv={}", trap.is_interrupt,
                      trap.code, trap.tval, cpu_.pc, priv_mode_name(cpu_.priv));
    }
    take_trap(cpu_, csrs_, trap);
    tlb_.flush_all();
    flush_vaddr_jit();
}

void Machine::run_ir_interp_step() {
    const IrBlock block = translator_.translate_block(cpu_, csrs_, mmu_, cpu_.pc);
    if (cfg_.dump_ir) {
        logger_->info("[ir] pc=0x{:x}\n{}", block.start_pc, print_ir(block));
    }
    if (trace_tb_) {
        logger_->info("[tb] ir-interp pc=0x{:x} priv={} insns={}", block.start_pc,
                      priv_mode_name(cpu_.priv), block.guest_insn_count);
    }

    static const IrRuntimeHooks kHooks = []() {
        IrRuntimeHooks h{};
        h.guest_load = [](CpuState& cpu, Addr vaddr, MemWidth width, Addr pc, uint16_t insns,
                          uint64_t& out) -> bool {
            out = helper_load_slow(&cpu, vaddr, pack_mem_arg(width, insns), pc, 0);
            return !cpu.trap_pending;
        };
        h.guest_store = [](CpuState& cpu, Addr vaddr, uint64_t val, MemWidth width, Addr pc,
                           uint16_t insns) -> bool {
            (void)helper_store_slow(&cpu, vaddr, val, pack_mem_arg(width, insns), pc);
            return !cpu.trap_pending;
        };
        return h;
    }();

    run_ir_block(block, cpu_, kHooks);

    if (cpu_.trap_pending) {
        const TrapCause trap = cpu_.pending_trap;
        cpu_.trap_pending = false;
        cpu_.pending_trap = {};
        raise_immediate_trap(trap);
    }
}

CompiledTb* Machine::resolve_tb(Addr pc) {
    if (CompiledTb* hit = jit_->tb_cache.lookup_vaddr(pc)) {
        return hit;
    }

    const uint64_t align_mask = isa_.has(IsaExt::C) ? 1ULL : 3ULL;
    if ((pc & align_mask) != 0ULL) {
        raise_immediate_trap(TrapCause::exception(ExceptionCode::InstructionAddressMisaligned, pc));
        return nullptr;
    }

    const TranslateResult tr = mmu_.translate(cpu_, csrs_, pc, AccessType::Fetch);
    if (!tr.ok) {
        raise_immediate_trap(tr.fault);
        return nullptr;
    }

    std::optional<Addr> straddle_paddr2;
    if ((pc & kPageMask) == kStraddlePageOffset) {
        uint64_t lo16 = 0;
        if (!bus_.read_phys(tr.paddr, 2, lo16)) {
            raise_immediate_trap(TrapCause::exception(ExceptionCode::InstructionAccessFault, pc));
            return nullptr;
        }
        if ((lo16 & 0x3ULL) == 0x3ULL) {
            const TranslateResult tr2 = mmu_.translate(cpu_, csrs_, pc + 2ULL, AccessType::Fetch);
            if (!tr2.ok) {
                raise_immediate_trap(tr2.fault);
                return nullptr;
            }
            if (!bus_.is_phys_mapped(tr2.paddr, 2)) {
                raise_immediate_trap(
                    TrapCause::exception(ExceptionCode::InstructionAccessFault, pc + 2ULL));
                return nullptr;
            }
            straddle_paddr2 = tr2.paddr;
        }
    } else if (!bus_.is_phys_mapped(tr.paddr, 2)) {
        raise_immediate_trap(TrapCause::exception(ExceptionCode::InstructionAccessFault, pc));
        return nullptr;
    }

    const TbKey key{tr.paddr, cpu_.priv, build_tb_flags(csrs_, pc)};
    if (CompiledTb* phys_hit = jit_->tb_cache.lookup_phys(key)) {
        if (phys_hit->start_pc == pc) {
            jit_->tb_cache.bind_vaddr(pc, *phys_hit);
            return phys_hit;
        }
    }

    const IrBlock block = translator_.translate_block(cpu_, csrs_, mmu_, pc);
    if (cfg_.dump_ir) {
        logger_->info("[ir] pc=0x{:x}\n{}", pc, print_ir(block));
    }

    auto mark_code_page = [this](Addr paddr) {
        if (!bus_.is_code_page(paddr)) {
            bus_.mark_code_page(paddr);
            tlb_.invalidate_all_write_tags();
        }
    };
    mark_code_page(tr.paddr);
    if (straddle_paddr2.has_value()) {
        mark_code_page(*straddle_paddr2);
    }

    CompiledTb compiled = jit_->backend.compile(block, jit_->code_cache);
    if (compiled.entry == nullptr) {
        flush_all_jit();
        mark_code_page(tr.paddr);
        if (straddle_paddr2.has_value()) {
            mark_code_page(*straddle_paddr2);
        }
        compiled = jit_->backend.compile(block, jit_->code_cache);
        if (compiled.entry == nullptr) {
            throw std::runtime_error(
                "Machine::resolve_tb: ARM64 CodeCache too small for single TB");
        }
    }

    ++stats_.tbs_compiled;
    if (cfg_.dump_asm) {
        logger_->info("[asm] pc=0x{:x}\n{}", pc,
                      Disassembler::disassemble_arm64(static_cast<const uint8_t*>(compiled.entry),
                                                      compiled.code_size,
                                                      reinterpret_cast<uint64_t>(compiled.entry)));
    }

    CompiledTb* const stored = jit_->tb_cache.insert(key, pc, compiled);
    if (stored != nullptr) {
        for (uint8_t slot = 0; slot < 2U; ++slot) {
            if (stored->exit_patch_addrs[slot] != nullptr) {
                jit_->patch_slot_owners[stored->exit_patch_addrs[slot]] = {stored, slot};
            }
        }
    }
    return stored;
}

void Machine::run_jit_slice(uint64_t slice_budget) {
    cpu_.exec_budget = slice_budget;
    CompiledTb* next_tb = nullptr;

    for (uint32_t hop = 0; hop < kMaxJitHopsPerSlice; ++hop) {
        if (g_sigint_received != 0) {
            break;
        }

        CompiledTb* const tb = (next_tb != nullptr) ? next_tb : resolve_tb(cpu_.pc);
        next_tb = nullptr;
        if (tb == nullptr) {
            break;
        }

        if (trace_tb_) {
            logger_->info("[tb] jit pc=0x{:x} priv={} insns={}", cpu_.pc, priv_mode_name(cpu_.priv),
                          tb->guest_insns);
        }

        const uint64_t flush_gen = jit_->tb_cache.flush_count();
        const uint64_t vflush_gen = jit_->tb_cache.vaddr_flush_count();
        jit_->trampoline.enter(cpu_, tb->entry);

        if (cpu_.trap_pending) {
            const TrapCause trap = cpu_.pending_trap;
            cpu_.trap_pending = false;
            cpu_.pending_trap = {};
            raise_immediate_trap(trap);
            break;
        }

        if (cpu_.exit_reason == static_cast<uint64_t>(JitExitReason::DirectUnchained) &&
            cpu_.exit_slot_addr != 0ULL) {
            // Stop before fetching/translating `next_pc` when the slice budget is
            // already exhausted so `max_insns`, `tohost`, and pending interrupts run
            // before any speculative fault can fire on `next_pc`.
            if (cpu_.exec_budget == 0ULL) {
                break;
            }

            void* const exit_slot = reinterpret_cast<void*>(cpu_.exit_slot_addr);
            CompiledTb* owner_tb = nullptr;
            uint8_t owner_slot = 0;

            if (jit_->tb_cache.flush_count() == flush_gen &&
                jit_->tb_cache.vaddr_flush_count() == vflush_gen) {
                if (const auto it = jit_->patch_slot_owners.find(exit_slot);
                    it != jit_->patch_slot_owners.end()) {
                    owner_tb = it->second.first;
                    owner_slot = it->second.second;
                }
            }

            CompiledTb* const target_tb = resolve_tb(cpu_.next_pc);
            if (target_tb == nullptr) {
                break;
            }

            // Guard against stale `owner_tb` if `trampoline.enter` or `resolve_tb`
            // triggered a `CodeCache` / `TbCache` flush.
            if (owner_tb != nullptr && jit_->tb_cache.flush_count() == flush_gen &&
                jit_->tb_cache.vaddr_flush_count() == vflush_gen) {
                const bool cross_page =
                    ((owner_tb->start_pc & ~kPageMask) != (target_tb->start_pc & ~kPageMask)) ||
                    ((owner_tb->start_pc & kPageMask) == kStraddlePageOffset) ||
                    ((target_tb->start_pc & kPageMask) == kStraddlePageOffset);
                bool should_chain = !cross_page;
                if (cross_page) {
                    // Defer cross-page patching until an edge executes multiple times
                    // within the same vaddr epoch so single-pass syscalls do not thrash
                    // W^X permissions and I-cache invalidation across `sfence.vma`.
                    const uintptr_t slot_val = reinterpret_cast<uintptr_t>(exit_slot);
                    auto& hot = jit_->cross_page_hot[(slot_val >> 2) & JitState::kCrossPageHotMask];
                    if (hot.slot_addr == slot_val && hot.flush_gen == flush_gen &&
                        hot.vflush_gen == vflush_gen) {
                        ++hot.hits;
                    } else {
                        hot = {slot_val, flush_gen, vflush_gen, 1U};
                    }
                    should_chain = (hot.hits >= 4U);
                }
                if (should_chain) {
                    jit_->tb_cache.chain(*owner_tb, owner_slot, *target_tb);
                }
            }

            if (cpu_.exec_budget == 0ULL) {
                break;
            }
            if (jit_->tb_cache.flush_count() == flush_gen &&
                jit_->tb_cache.vaddr_flush_count() == vflush_gen && cpu_.pc == cpu_.next_pc) {
                next_tb = target_tb;
            }
            continue;
        }

        if (cpu_.exit_reason == static_cast<uint64_t>(JitExitReason::IndirectMiss) &&
            cpu_.exec_budget > 0ULL) {
            continue;
        }

        // `BudgetExpired` (including serializing helpers that set `exec_budget = 0`).
        break;
    }
}

bool Machine::sync_after_slice(uint64_t max_expected_delta, int& exit_code) {
    stats_.tlb_hits = cpu_.tlb_hits;
    stats_.indirect_cache_hits = cpu_.indirect_cache_hits;
    advance_clint_from_retired(max_expected_delta);

    if (cfg_.enable_htif && tohost_addr_.has_value()) {
        if (const uint8_t* ptr = bus_.dram_host_ptr(*tohost_addr_, sizeof(uint64_t))) {
            uint64_t tohost = 0;
            std::memcpy(&tohost, ptr, sizeof(tohost));
            if (tohost != 0ULL) {
                if (tohost == 1ULL) {
                    exit_code = 0;
                } else {
                    const int code = static_cast<int>(tohost >> 1);
                    exit_code = (code != 0) ? code : 1;
                }
                return true;
            }
        }
    }

    if (cfg_.max_insns > 0ULL && stats_.guest_insns >= cfg_.max_insns) {
        exit_code = 0;
        return true;
    }

    return false;
}

void Machine::print_stats_summary() const {
    const double mips = (wall_seconds_ > 0.0)
                            ? (static_cast<double>(stats_.guest_insns) / (wall_seconds_ * 1.0e6))
                            : 0.0;
    fmt::print(stderr,
               "\n--- prism-rv stats ---\n"
               "guest_insns={}\n"
               "wall_sec={:.6f}\n"
               "mips={:.2f}\n"
               "tbs_compiled={}\n"
               "tlb_hits={}\n"
               "tlb_misses={}\n"
               "direct_chain_hits={}\n"
               "indirect_cache_hits={}\n"
               "code_cache_flushes={}\n",
               stats_.guest_insns, wall_seconds_, mips, stats_.tbs_compiled, stats_.tlb_hits,
               stats_.tlb_misses, stats_.direct_chain_hits, stats_.indirect_cache_hits,
               stats_.code_cache_flushes);
}

int Machine::run() {
    g_sigint_received = 0;
    RawTerminalGuard tty_guard(cfg_.enable_stdin);
    const auto t_start = std::chrono::steady_clock::now();

    int exit_code = 0;
    const uint64_t base_slice_budget =
        (cfg_.enable_htif && tohost_addr_.has_value()) ? kHtifSliceBudget : kDefaultSliceBudget;

    for (;;) {
        if (g_sigint_received != 0) {
            break;
        }

        if (cfg_.enable_stdin && !stdin_eof_ && stats_.guest_insns >= next_stdin_poll_insns_) {
            next_stdin_poll_insns_ = stats_.guest_insns + kStdinPollInsnInterval;
            if (poll_stdin(/*timeout_ms=*/0, tty_guard.active())) {
                break;
            }
        }

        sync_irq_lines();
        (void)deliver_pending_irq();

        if (env_.wfi_requested) {
            if (!handle_wfi_idle(tty_guard.active())) {
                break;
            }
            continue;
        }

        uint64_t slice_budget = base_slice_budget;
        if (cfg_.max_insns > 0ULL) {
            if (stats_.guest_insns >= cfg_.max_insns) {
                break;
            }
            slice_budget = std::min(slice_budget, cfg_.max_insns - stats_.guest_insns);
        }

        if (cfg_.exec_mode == MachineConfig::ExecMode::Jit) {
            run_jit_slice(slice_budget);
            // One JIT slice may execute up to `slice_budget + max_tb_insns` instructions
            // before the target TB's entry `cbz x20` check fires.
            if (sync_after_slice(slice_budget + translator_.max_tb_insns(), exit_code)) {
                break;
            }
        } else {
            run_ir_interp_step();
            if (sync_after_slice(translator_.max_tb_insns(), exit_code)) {
                break;
            }
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    wall_seconds_ = std::chrono::duration<double>(t_end - t_start).count();

    if (cfg_.print_stats) {
        print_stats_summary();
    }

    return exit_code;
}

}  // namespace prism
