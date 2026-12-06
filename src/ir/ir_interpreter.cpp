// =============================================================================
// ir/ir_interpreter.cpp — Reference Flat IR Interpreter Implementation
// =============================================================================

#include "ir/ir_interpreter.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prism {

namespace {

uint64_t invoke_helper_default(void* fn, CpuState& cpu, const uint64_t args[4],
                               const IrRuntimeHooks& hooks) {
    if (hooks.invoke_helper) {
        return hooks.invoke_helper(fn, cpu, args);
    }
    if (fn == nullptr) {
        return 0;
    }
    return reinterpret_cast<IrHelperFn>(fn)(&cpu, args[0], args[1], args[2], args[3]);
}

}  // namespace

void run_ir_block(const IrBlock& block, CpuState& cpu, const IrRuntimeHooks& hooks) {
    if (block.insts.empty()) {
        return;
    }

    // Keep a stack-resident temporary file for typical TBs to avoid per-block
    // heap allocation during `--exec=ir-interp` execution.
    std::array<uint64_t, 512> inline_temps{};
    std::vector<uint64_t> heap_temps;
    uint64_t* temps = inline_temps.data();
    if (block.temp_count > inline_temps.size()) {
        heap_temps.assign(block.temp_count, 0);
        temps = heap_temps.data();
    }

    size_t ip = 0;
    while (ip < block.insts.size()) {
        const IrInst& inst = block.insts[ip];

        switch (inst.op) {
            case IrOp::ConstI64:
                temps[inst.dst] = inst.imm;
                break;

            case IrOp::ReadGpr:
                temps[inst.dst] = (inst.subop == 0) ? 0ULL : cpu.gpr[inst.subop];
                break;

            case IrOp::WriteGpr:
                if (inst.subop != 0) {
                    cpu.gpr[inst.subop] = temps[inst.src1];
                }
                break;

            case IrOp::Mov:
            case IrOp::Sext32:
            case IrOp::Zext32:
                temps[inst.dst] = eval_ir_alu(inst.op, temps[inst.src1], 0ULL);
                break;

            case IrOp::Add:
            case IrOp::Sub:
            case IrOp::Mul:
            case IrOp::MulH:
            case IrOp::MulHU:
            case IrOp::MulHSU:
            case IrOp::Div:
            case IrOp::DivU:
            case IrOp::Rem:
            case IrOp::RemU:
            case IrOp::And:
            case IrOp::Or:
            case IrOp::Xor:
            case IrOp::Shl:
            case IrOp::ShrU:
            case IrOp::ShrS:
            case IrOp::AddW:
            case IrOp::SubW:
            case IrOp::MulW:
            case IrOp::DivW:
            case IrOp::DivUW:
            case IrOp::RemW:
            case IrOp::RemUW:
            case IrOp::ShlW:
            case IrOp::ShrUW:
            case IrOp::ShrSW:
                temps[inst.dst] = eval_ir_alu(inst.op, temps[inst.src1], temps[inst.src2]);
                break;

            case IrOp::SetCond:
                temps[inst.dst] = eval_ir_cond(static_cast<CondCode>(inst.subop), temps[inst.src1],
                                               temps[inst.src2])
                                      ? 1ULL
                                      : 0ULL;
                break;

            case IrOp::GuestLoad: {
                const Addr vaddr = temps[inst.src1];
                const MemWidth width = static_cast<MemWidth>(inst.subop);
                if (!hooks.guest_load) {
                    cpu.trap_pending = true;
                    cpu.pending_trap = TrapCause::exception(ExceptionCode::LoadAccessFault, vaddr);
                    cpu.pc = inst.guest_pc;
                    cpu.instret += inst.insns_so_far;
                    return;
                }

                uint64_t loaded = 0;
                const bool ok =
                    hooks.guest_load(cpu, vaddr, width, inst.guest_pc, inst.insns_so_far, loaded);
                if (!ok || cpu.trap_pending) {
                    if (!cpu.trap_pending) {
                        cpu.trap_pending = true;
                    }
                    return;
                }
                temps[inst.dst] = normalize_load_value(width, loaded);
                break;
            }

            case IrOp::GuestStore: {
                const Addr vaddr = temps[inst.src1];
                const uint64_t val = temps[inst.src2];
                const MemWidth width = static_cast<MemWidth>(inst.subop);
                if (!hooks.guest_store) {
                    cpu.trap_pending = true;
                    cpu.pending_trap =
                        TrapCause::exception(ExceptionCode::StoreAmoAccessFault, vaddr);
                    cpu.pc = inst.guest_pc;
                    cpu.instret += inst.insns_so_far;
                    return;
                }

                const bool ok =
                    hooks.guest_store(cpu, vaddr, val, width, inst.guest_pc, inst.insns_so_far);
                if (!ok || cpu.trap_pending) {
                    if (!cpu.trap_pending) {
                        cpu.trap_pending = true;
                    }
                    return;
                }
                break;
            }

            case IrOp::BranchCond:
                if (eval_ir_cond(static_cast<CondCode>(inst.subop), temps[inst.src1],
                                 temps[inst.src2])) {
                    ip = static_cast<size_t>(inst.imm);
                    continue;
                }
                break;

            case IrOp::ExitDirect:
                cpu.pc = inst.imm;
                cpu.next_pc = inst.imm;
                cpu.instret += inst.insns_so_far;
                return;

            case IrOp::ExitIndirect: {
                const Addr target_pc = temps[inst.src1];
                cpu.pc = target_pc;
                cpu.next_pc = target_pc;
                cpu.instret += inst.insns_so_far;
                return;
            }

            case IrOp::CallHelper: {
                uint64_t args[4] = {0, 0, 0, 0};
                for (uint8_t i = 0; i < inst.helper_argc && i < 4; ++i) {
                    args[i] = temps[inst.helper_args[i]];
                }

                void* fn = reinterpret_cast<void*>(inst.imm);
                const uint64_t ret = invoke_helper_default(fn, cpu, args, hooks);
                if (cpu.trap_pending) {
                    return;
                }
                if (inst.dst != kInvalidTemp) {
                    temps[inst.dst] = ret;
                }
                break;
            }
        }

        ++ip;
    }
}

}  // namespace prism