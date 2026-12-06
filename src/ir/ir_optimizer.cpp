// =============================================================================
// ir/ir_optimizer.cpp — Intra-TB Flat IR Optimizer Implementation
// =============================================================================

#include "ir/ir_optimizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace prism {

namespace {

// Counts how many times each `IrTemp` is assigned so copy/constant propagation
// operates strictly on SSA (single-definition) temporaries.
std::vector<uint32_t> count_temp_defs(const IrBlock& block) {
    std::vector<uint32_t> defs(block.temp_count, 0);
    for (const IrInst& inst : block.insts) {
        if (inst.dst != kInvalidTemp && inst.dst < block.temp_count) {
            ++defs[inst.dst];
        }
    }
    return defs;
}

// Marks all instruction indices targeted by any `BranchCond` inside `block`.
std::vector<bool> find_branch_targets(const IrBlock& block) {
    const size_t n = block.insts.size();
    std::vector<bool> targets(n, false);
    for (const IrInst& inst : block.insts) {
        if (inst.op == IrOp::BranchCond && inst.imm < n) {
            targets[static_cast<size_t>(inst.imm)] = true;
        }
    }
    return targets;
}

void make_const_inst(IrInst& inst, uint64_t val) noexcept {
    inst.op = IrOp::ConstI64;
    inst.src1 = kInvalidTemp;
    inst.src2 = kInvalidTemp;
    inst.subop = 0;
    inst.imm = val;
}

void make_unary_inst(IrInst& inst, IrOp op, IrTemp src) noexcept {
    inst.op = op;
    inst.src1 = src;
    inst.src2 = kInvalidTemp;
    inst.subop = 0;
    inst.imm = 0;
}

// Attempts algebraic simplification on a single pure ALU / `SetCond` op.
// Returns true if `inst` was rewritten to `ConstI64`, `Mov`, or `Sext32`.
bool try_algebraic_simplify(IrInst& inst, const std::vector<std::optional<uint64_t>>& const_val,
                            const std::vector<bool>& is_sext32,
                            const std::vector<bool>& is_zext32) noexcept {
    const std::optional<uint64_t> c1 =
        inst.src1 < const_val.size() ? const_val[inst.src1] : std::nullopt;
    const std::optional<uint64_t> c2 =
        inst.src2 < const_val.size() ? const_val[inst.src2] : std::nullopt;
    auto has_sext32 = [&](IrTemp t) noexcept { return t < is_sext32.size() && is_sext32[t]; };
    auto has_zext32 = [&](IrTemp t) noexcept { return t < is_zext32.size() && is_zext32[t]; };
    auto simplify_to_sext32 = [&](IrTemp src) noexcept {
        make_unary_inst(inst, has_sext32(src) ? IrOp::Mov : IrOp::Sext32, src);
        return true;
    };

    switch (inst.op) {
        case IrOp::Add:
            if (c2 == 0ULL) {
                make_unary_inst(inst, IrOp::Mov, inst.src1);
                return true;
            }
            if (c1 == 0ULL) {
                make_unary_inst(inst, IrOp::Mov, inst.src2);
                return true;
            }
            return false;

        case IrOp::Sub:
            if (c2 == 0ULL) {
                make_unary_inst(inst, IrOp::Mov, inst.src1);
                return true;
            }
            if (inst.src1 == inst.src2) {
                make_const_inst(inst, 0ULL);
                return true;
            }
            return false;

        case IrOp::Mul:
            if (c1 == 0ULL || c2 == 0ULL) {
                make_const_inst(inst, 0ULL);
                return true;
            }
            if (c2 == 1ULL) {
                make_unary_inst(inst, IrOp::Mov, inst.src1);
                return true;
            }
            if (c1 == 1ULL) {
                make_unary_inst(inst, IrOp::Mov, inst.src2);
                return true;
            }
            return false;

        case IrOp::And:
            if (c1 == 0ULL || c2 == 0ULL) {
                make_const_inst(inst, 0ULL);
                return true;
            }
            if (c2 == ~uint64_t{0} || inst.src1 == inst.src2) {
                make_unary_inst(inst, IrOp::Mov, inst.src1);
                return true;
            }
            if (c1 == ~uint64_t{0}) {
                make_unary_inst(inst, IrOp::Mov, inst.src2);
                return true;
            }
            return false;

        case IrOp::Or:
            if (c1 == ~uint64_t{0} || c2 == ~uint64_t{0}) {
                make_const_inst(inst, ~uint64_t{0});
                return true;
            }
            if (c2 == 0ULL || inst.src1 == inst.src2) {
                make_unary_inst(inst, IrOp::Mov, inst.src1);
                return true;
            }
            if (c1 == 0ULL) {
                make_unary_inst(inst, IrOp::Mov, inst.src2);
                return true;
            }
            return false;

        case IrOp::Xor:
            if (c2 == 0ULL) {
                make_unary_inst(inst, IrOp::Mov, inst.src1);
                return true;
            }
            if (c1 == 0ULL) {
                make_unary_inst(inst, IrOp::Mov, inst.src2);
                return true;
            }
            if (inst.src1 == inst.src2) {
                make_const_inst(inst, 0ULL);
                return true;
            }
            return false;

        case IrOp::Shl:
        case IrOp::ShrU:
        case IrOp::ShrS:
            if (c2.has_value() && (*c2 & 63ULL) == 0ULL) {
                make_unary_inst(inst, IrOp::Mov, inst.src1);
                return true;
            }
            return false;

        case IrOp::AddW:
            // 32-bit identity must preserve sign extension from bit 31 into [63:32].
            if (c2.has_value() && static_cast<uint32_t>(*c2) == 0U) {
                return simplify_to_sext32(inst.src1);
            }
            if (c1.has_value() && static_cast<uint32_t>(*c1) == 0U) {
                return simplify_to_sext32(inst.src2);
            }
            return false;

        case IrOp::SubW:
            if (c2.has_value() && static_cast<uint32_t>(*c2) == 0U) {
                return simplify_to_sext32(inst.src1);
            }
            if (inst.src1 == inst.src2) {
                make_const_inst(inst, 0ULL);
                return true;
            }
            return false;

        case IrOp::MulW:
            if ((c1.has_value() && static_cast<uint32_t>(*c1) == 0U) ||
                (c2.has_value() && static_cast<uint32_t>(*c2) == 0U)) {
                make_const_inst(inst, 0ULL);
                return true;
            }
            if (c2.has_value() && static_cast<uint32_t>(*c2) == 1U) {
                return simplify_to_sext32(inst.src1);
            }
            if (c1.has_value() && static_cast<uint32_t>(*c1) == 1U) {
                return simplify_to_sext32(inst.src2);
            }
            return false;

        case IrOp::ShlW:
        case IrOp::ShrUW:
        case IrOp::ShrSW:
            if (c2.has_value() && (*c2 & 31ULL) == 0ULL) {
                return simplify_to_sext32(inst.src1);
            }
            return false;

        case IrOp::Sext32:
            if (has_sext32(inst.src1)) {
                make_unary_inst(inst, IrOp::Mov, inst.src1);
                return true;
            }
            return false;

        case IrOp::Zext32:
            if (has_zext32(inst.src1)) {
                make_unary_inst(inst, IrOp::Mov, inst.src1);
                return true;
            }
            return false;

        case IrOp::SetCond:
            if (inst.src1 == inst.src2) {
                const CondCode cc = static_cast<CondCode>(inst.subop);
                const bool always_true =
                    (cc == CondCode::Eq || cc == CondCode::Ge || cc == CondCode::GeU);
                make_const_inst(inst, always_true ? 1ULL : 0ULL);
                return true;
            }
            return false;

        default:
            return false;
    }
}

// Pass 1/3: Copy propagation, constant folding, and algebraic simplification.
void fold_and_simplify_pass(IrBlock& block) {
    const std::vector<uint32_t> def_count = count_temp_defs(block);
    std::vector<IrTemp> copy_of(block.temp_count);
    for (uint16_t t = 0; t < block.temp_count; ++t) {
        copy_of[t] = t;
    }
    std::vector<std::optional<uint64_t>> const_val(block.temp_count, std::nullopt);
    std::vector<bool> is_sext32(block.temp_count, false);
    std::vector<bool> is_zext32(block.temp_count, false);

    auto rewrite_src = [&](IrTemp& temp) {
        if (temp != kInvalidTemp && temp < block.temp_count && def_count[temp] == 1) {
            temp = copy_of[temp];
        }
    };

    for (IrInst& inst : block.insts) {
        rewrite_src(inst.src1);
        rewrite_src(inst.src2);
        for (uint8_t i = 0; i < inst.helper_argc && i < 4; ++i) {
            rewrite_src(inst.helper_args[i]);
        }

        const bool is_ssa =
            inst.dst != kInvalidTemp && inst.dst < block.temp_count && def_count[inst.dst] == 1;

        if (inst.op == IrOp::ConstI64 && is_ssa) {
            const_val[inst.dst] = inst.imm;
            is_sext32[inst.dst] = (inst.imm == sext32(static_cast<uint32_t>(inst.imm)));
            is_zext32[inst.dst] = (inst.imm <= 0xFFFFFFFFULL);
            continue;
        }

        // Fold unary, binary ALU, or SetCond ops when all operands are constant or
        // simplify algebraically; repeat propagation if reduced to Mov/ConstI64.
        if (ir_op_is_binary_alu(inst.op) || ir_op_is_unary_alu(inst.op) ||
            inst.op == IrOp::SetCond) {
            const std::optional<uint64_t> c1 =
                (inst.src1 < block.temp_count) ? const_val[inst.src1] : std::nullopt;
            const std::optional<uint64_t> c2 =
                (inst.src2 < block.temp_count) ? const_val[inst.src2] : std::nullopt;

            if (ir_op_is_unary_alu(inst.op) && c1.has_value()) {
                make_const_inst(inst, eval_ir_alu(inst.op, *c1, 0));
            } else if (ir_op_is_binary_alu(inst.op) && c1.has_value() && c2.has_value()) {
                make_const_inst(inst, eval_ir_alu(inst.op, *c1, *c2));
            } else if (inst.op == IrOp::SetCond && c1.has_value() && c2.has_value()) {
                const uint64_t res =
                    eval_ir_cond(static_cast<CondCode>(inst.subop), *c1, *c2) ? 1ULL : 0ULL;
                make_const_inst(inst, res);
            } else {
                (void)try_algebraic_simplify(inst, const_val, is_sext32, is_zext32);
            }
        }

        if (!is_ssa) {
            continue;
        }

        if (inst.op == IrOp::ConstI64) {
            const_val[inst.dst] = inst.imm;
            is_sext32[inst.dst] = (inst.imm == sext32(static_cast<uint32_t>(inst.imm)));
            is_zext32[inst.dst] = (inst.imm <= 0xFFFFFFFFULL);
        } else if (inst.op == IrOp::Mov && inst.src1 < block.temp_count &&
                   def_count[inst.src1] == 1) {
            copy_of[inst.dst] = copy_of[inst.src1];
            const_val[inst.dst] = const_val[inst.src1];
            is_sext32[inst.dst] = is_sext32[inst.src1];
            is_zext32[inst.dst] = is_zext32[inst.src1];
        } else if ((inst.op >= IrOp::AddW && inst.op <= IrOp::ShrSW) || inst.op == IrOp::Sext32) {
            is_sext32[inst.dst] = true;
        } else if (inst.op == IrOp::Zext32) {
            is_zext32[inst.dst] = true;
        }
    }
}

// Pass 2: Intra-TB guest GPR read/write caching with strict trap-precision
// flush barriers before `GuestLoad`, `GuestStore`, `CallHelper`, `BranchCond`,
// and block exits, plus cache invalidation after `CallHelper`.
void coalesce_gprs_and_insert_barriers(IrBlock& block) {
    const size_t n = block.insts.size();
    const std::vector<bool> is_branch_target = find_branch_targets(block);

    std::array<IrTemp, kNumGprs> cached_temp{};
    cached_temp.fill(kInvalidTemp);
    std::array<bool, kNumGprs> dirty{};
    std::array<Addr, kNumGprs> dirty_pc{};
    std::array<uint16_t, kNumGprs> dirty_insns{};

    std::vector<IrInst> out;
    out.reserve(n);
    std::vector<size_t> old_to_new(n + 1, 0);

    auto flush_reg = [&](RegIdx reg) {
        if (!dirty[reg]) {
            return;
        }
        IrInst wr{};
        wr.op = IrOp::WriteGpr;
        wr.src1 = cached_temp[reg];
        wr.subop = reg;
        wr.guest_pc = dirty_pc[reg];
        wr.insns_so_far = dirty_insns[reg];
        out.push_back(wr);
        dirty[reg] = false;
    };

    auto flush_dirty = [&]() {
        for (RegIdx reg = 1; reg < kNumGprs; ++reg) {
            flush_reg(reg);
        }
    };

    auto invalidate_cache = [&]() {
        cached_temp.fill(kInvalidTemp);
        dirty.fill(false);
    };

    // For hand-built non-SSA blocks, redefining an `IrTemp` overwrites the value
    // held in any matching `cached_temp[reg]`. Flush dirty entries using the
    // prior value and drop stale read-cache entries before emitting `inst`.
    auto flush_and_invalidate_temp = [&](IrTemp temp) {
        if (temp == kInvalidTemp) {
            return;
        }
        for (RegIdx reg = 1; reg < kNumGprs; ++reg) {
            if (cached_temp[reg] == temp) {
                flush_reg(reg);
                cached_temp[reg] = kInvalidTemp;
            }
        }
    };

    for (size_t i = 0; i < n; ++i) {
        // At any branch-target label, flush fallthrough writes BEFORE the label and
        // reset the GPR cache so the taken control-flow path observes a clean slate.
        if (is_branch_target[i]) {
            flush_dirty();
            invalidate_cache();
        }

        old_to_new[i] = out.size();
        IrInst inst = block.insts[i];
        flush_and_invalidate_temp(inst.dst);

        switch (inst.op) {
            case IrOp::ReadGpr:
                if (inst.subop == 0) {
                    make_const_inst(inst, 0ULL);
                    out.push_back(inst);
                } else if (inst.subop < kNumGprs && cached_temp[inst.subop] != kInvalidTemp) {
                    make_unary_inst(inst, IrOp::Mov, cached_temp[inst.subop]);
                    out.push_back(inst);
                } else {
                    out.push_back(inst);
                    if (inst.subop < kNumGprs) {
                        cached_temp[inst.subop] = inst.dst;
                        dirty[inst.subop] = false;
                    }
                }
                break;

            case IrOp::WriteGpr:
                if (inst.subop == 0 || inst.subop >= kNumGprs) {
                    break;
                }
                // Writing back the exact temp already resident in `cpu.gpr[reg]` is a no-op.
                if (!dirty[inst.subop] && cached_temp[inst.subop] == inst.src1) {
                    break;
                }
                cached_temp[inst.subop] = inst.src1;
                dirty[inst.subop] = true;
                dirty_pc[inst.subop] = inst.guest_pc;
                dirty_insns[inst.subop] = inst.insns_so_far;
                break;

            case IrOp::GuestLoad:
            case IrOp::GuestStore:
                // Review Focus #3: Flush all modified GPRs before potentially trapping
                // memory ops; cached read values remain valid if no trap occurs.
                flush_dirty();
                out.push_back(inst);
                break;

            case IrOp::CallHelper:
                // Helpers can both inspect and mutate arbitrary `CpuState::gpr` slots.
                flush_dirty();
                out.push_back(inst);
                invalidate_cache();
                break;

            case IrOp::BranchCond:
            case IrOp::ExitDirect:
            case IrOp::ExitIndirect:
                flush_dirty();
                invalidate_cache();
                out.push_back(inst);
                break;

            default:
                out.push_back(inst);
                break;
        }
    }
    old_to_new[n] = out.size();

    for (IrInst& inst : out) {
        if (inst.op == IrOp::BranchCond && inst.imm <= n) {
            inst.imm = old_to_new[static_cast<size_t>(inst.imm)];
        }
    }

    block.insts = std::move(out);
}

// Pass 4: Backward dead code elimination (preserving all side-effecting ops)
// followed by dense virtual temporary compaction.
void eliminate_dead_code_and_compact_temps(IrBlock& block) {
    const size_t n = block.insts.size();
    const std::vector<uint32_t> def_count = count_temp_defs(block);
    std::vector<bool> keep(n, false);
    std::vector<bool> live_temp(block.temp_count, false);

    auto mark_live = [&](IrTemp temp) {
        if (temp != kInvalidTemp && temp < block.temp_count) {
            live_temp[temp] = true;
        }
    };

    for (size_t idx = n; idx-- > 0;) {
        const IrInst& inst = block.insts[idx];
        const bool dst_live =
            (inst.dst != kInvalidTemp && inst.dst < block.temp_count && live_temp[inst.dst]);
        if (!ir_op_has_side_effects(inst.op) && !dst_live) {
            continue;
        }

        keep[idx] = true;
        if (inst.dst != kInvalidTemp && inst.dst < block.temp_count && def_count[inst.dst] == 1) {
            live_temp[inst.dst] = false;
        }

        mark_live(inst.src1);
        mark_live(inst.src2);
        for (uint8_t a = 0; a < inst.helper_argc && a < 4; ++a) {
            mark_live(inst.helper_args[a]);
        }
    }

    // Compute old -> compacted instruction index mapping so `BranchCond` targets
    // land on the first surviving instruction at or after their original target.
    std::vector<size_t> old_to_new(n + 1, 0);
    size_t write_pos = 0;
    for (size_t i = 0; i < n; ++i) {
        old_to_new[i] = write_pos;
        if (keep[i]) {
            ++write_pos;
        }
    }
    old_to_new[n] = write_pos;

    std::vector<IrInst> compacted;
    compacted.reserve(write_pos);
    for (size_t i = 0; i < n; ++i) {
        if (!keep[i]) {
            continue;
        }
        IrInst inst = block.insts[i];
        if (inst.op == IrOp::BranchCond && inst.imm <= n) {
            inst.imm = old_to_new[static_cast<size_t>(inst.imm)];
        }
        compacted.push_back(inst);
    }

    // Compact surviving `IrTemp` IDs into dense `[0..next_temp - 1]`.
    std::vector<IrTemp> temp_remap(block.temp_count, kInvalidTemp);
    uint16_t next_temp = 0;
    auto map_temp = [&](IrTemp& temp) {
        if (temp != kInvalidTemp && temp < block.temp_count) {
            if (temp_remap[temp] == kInvalidTemp) {
                temp_remap[temp] = next_temp++;
            }
            temp = temp_remap[temp];
        }
    };

    for (IrInst& inst : compacted) {
        map_temp(inst.src1);
        map_temp(inst.src2);
        for (uint8_t a = 0; a < inst.helper_argc && a < 4; ++a) {
            map_temp(inst.helper_args[a]);
        }
        map_temp(inst.dst);
    }

    block.insts = std::move(compacted);
    block.temp_count = next_temp;
}

}  // namespace

void optimize_ir(IrBlock& block) {
    if (block.insts.empty()) {
        return;
    }

    fold_and_simplify_pass(block);
    coalesce_gprs_and_insert_barriers(block);
    fold_and_simplify_pass(block);
    coalesce_gprs_and_insert_barriers(block);
    eliminate_dead_code_and_compact_temps(block);
}

}  // namespace prism