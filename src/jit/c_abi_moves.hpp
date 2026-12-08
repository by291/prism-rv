#pragma once

// =============================================================================
// jit/c_abi_moves.hpp — Arch-Neutral Parallel-Move C-ABI Argument Resolver
// =============================================================================
//
// Resolves up to 4 guest helper arguments `(a0..a3)` from arbitrary allocated
// host registers or stack spill slots into target C-ABI argument registers
// without clobbering any unread source operand:
//   1. Register-to-register parallel moves: repeatedly emits moves whose target
//      register is not currently needed as a source by another pending move.
//      If a permutation cycle (e.g., `r1 <-> r2`) blocks progress, stages one
//      cycle member into `spec.cycle_scratch` and rewrites all pending reads
//      of that register to `spec.cycle_scratch`.
//   2. Spilled argument loads: loads each spilled operand directly into its
//      target C-ABI register once all register-to-register moves complete.
//   3. Unused slot zeroing & `CpuState*` pinning: optionally zeroes unused
//      argument slots `[count..3]`, and ALWAYS copies `spec.cpu_base_reg` into
//      `spec.cpu_arg_reg` LAST so any guest operand initially residing in
//      `spec.cpu_arg_reg` (`x0` on ARM64, `rdi` on x86_64) is safely moved
//      before `CpuState*` overwrites it.
// =============================================================================

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

#include "ir/ir_op.hpp"
#include "jit/reg_alloc.hpp"

namespace prism {

// Target C-ABI register layout for `ResolveCAbiMoves`.
struct CAbiMoveSpec {
  std::array<PhysReg, 4> arg_regs{};   // ARM64: {1, 2, 3, 4}; x86_64: {6, 2, 1, 8}
  PhysReg cycle_scratch = kNoPhysReg;  // ARM64: 16 (x16);     x86_64: 10 (r10)
  PhysReg cpu_arg_reg = kNoPhysReg;    // ARM64: 0 (x0);       x86_64: 7 (rdi)
  PhysReg cpu_base_reg = kNoPhysReg;   // ARM64: 19 (x19);     x86_64: 12 (r12)
};

// Emits a clobber-free sequence populating `spec.arg_regs[0..count-1]` from
// `args[0..count-1]` (up to 4 arguments), optionally zeroing unused slots
// `[count..3]`, and finally placing `CpuState*` into `spec.cpu_arg_reg`.
//
// Callbacks:
//   - `emit_mov(PhysReg dst, PhysReg src, const char* op)`
//   - `emit_load_spill(PhysReg dst, int32_t spill_offset)`
//   - `emit_zero(PhysReg dst)`
template <typename EmitMov, typename EmitLoadSpill, typename EmitZero>
void ResolveCAbiMoves(std::span<const TempLocation> locations, const IrTemp* args, uint8_t argc,
                      bool zero_unused, const CAbiMoveSpec& spec, EmitMov&& emit_mov,
                      EmitLoadSpill&& emit_load_spill, EmitZero&& emit_zero) {
  const uint8_t count = std::min<uint8_t>(argc, 4U);
  std::array<PhysReg, 4> cur_reg{};
  std::array<bool, 4> is_reg{};
  std::array<bool, 4> done{};

  for (uint8_t i = 0; i < count; ++i) {
    const TempLocation& loc = locations[args[i]];
    if (!loc.is_spilled) {
      is_reg[i] = true;
      cur_reg[i] = loc.reg;
    } else {
      // Spilled arguments are loaded only after all register-to-register moves
      // finish so loading a spill never overwrites an unread source register.
      done[i] = true;
    }
  }

  // Stage 1: Resolve all register-to-register parallel moves into `spec.arg_regs`.
  while (true) {
    bool any_pending = false;
    bool progressed = false;

    for (uint8_t i = 0; i < count; ++i) {
      if (!is_reg[i] || done[i]) {
        continue;
      }
      any_pending = true;

      const PhysReg target = spec.arg_regs[i];
      if (cur_reg[i] == target) {
        done[i] = true;
        progressed = true;
        continue;
      }

      bool target_still_needed = false;
      for (uint8_t j = 0; j < count; ++j) {
        if (j != i && is_reg[j] && !done[j] && cur_reg[j] == target) {
          target_still_needed = true;
          break;
        }
      }

      if (!target_still_needed) {
        emit_mov(target, cur_reg[i], "mov c_arg");
        done[i] = true;
        progressed = true;
      }
    }

    if (!any_pending) {
      break;
    }

    if (!progressed) {
      // Break a register permutation cycle by staging one pending source into
      // `spec.cycle_scratch` and updating every pending operand reading it.
      for (uint8_t i = 0; i < count; ++i) {
        if (is_reg[i] && !done[i]) {
          const PhysReg broken_reg = cur_reg[i];
          emit_mov(spec.cycle_scratch, broken_reg, "mov cycle break");
          for (uint8_t j = 0; j < count; ++j) {
            if (is_reg[j] && !done[j] && cur_reg[j] == broken_reg) {
              cur_reg[j] = spec.cycle_scratch;
            }
          }
          break;
        }
      }
    }
  }

  // Stage 2: Load spilled arguments directly into their target C-ABI registers.
  for (uint8_t i = 0; i < count; ++i) {
    if (!is_reg[i]) {
      emit_load_spill(spec.arg_regs[i], locations[args[i]].spill_offset);
    }
  }

  // Stage 3: Optionally zero unused argument slots and pin `CpuState*` LAST
  // so any guest operand initially in `spec.cpu_arg_reg` has already been moved.
  if (zero_unused) {
    for (uint8_t i = count; i < 4U; ++i) {
      emit_zero(spec.arg_regs[i]);
    }
  }
  emit_mov(spec.cpu_arg_reg, spec.cpu_base_reg, "mov c-abi cpu");
}

}  // namespace prism
